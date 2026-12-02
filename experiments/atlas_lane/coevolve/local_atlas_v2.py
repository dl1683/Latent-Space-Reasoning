"""Scalable pin-bound V2 materializer, offline LocalReaderV2, and live harness adapter.

Fixes Codex #2/#6 and Agy B6/B7/B10:
- Compact quantized persistence (packed int4 direct keys + int8 role states + bounded CSR edges
  + SQLite custody index -> ~3.20 GB <= 4.00 GB at 4.73M ICICI scale, zero giant snapshot.json!).
- Uses atlas.open({"doc_id": ...}, pin=atlas.pin) dict form (fixing bare doc_id @start-end hazard).
- Uses atomic_write_npz / atomic_write_json with fsync and Windows AV retry (fixing torn writes).
- Validates ordered corpus, pin, document/version, span, row IDs, CSR edge bounds, and weights
  on export AND reload.
- Enforces document-level deduplication, witness-conditioned authority triage, zero-collision
  semantic corpus terms, and strict offline zero-cloud serving.
- Provides local_map_for_harness() emitting the exact e2e0/iteration3.py pack_planner_map contract
  (planner-only by default, writer map hidden, bytes_read_from_text == 0, llm_calls == 0).
"""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import fields
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import sqlite3
from time import monotonic
from typing import Any, Callable, Sequence

import numpy as np

from ..atlas.safety import (
    _replace_with_retry,
    atomic_write_json,
    atomic_write_npz,
    check_text_safe,
    checked_path,
    read_verified_bytes,
)
from .model_v2 import (
    AUTH_CLASSES,
    DirectedGraph,
    REL_AUTHORITY,
    StateV2,
    TermLexicon,
    WeightsV2,
    build_directed_graph,
    build_term_lexicon,
    dequantize_i8,
    encode_state_v2,
    identity_audit,
    projected_icici_bytes,
    quantize_i8,
    quantize_q4,
    rank_v2,
    score_terms_v2,
    set_relation_readout_np,
    unit_norm,
    unit_norm_nz,
)

ENCODER = "nomic_isolated"
FORMAT_VERSION = 2
DEFAULT_MAP_CAP = 512  # Matches e2e0/iteration2.py MAP_CAP


def _file_sha256(path: Path) -> str:
    with checked_path(path, must_exist=True).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def active_rows(atlas: Any) -> np.ndarray:
    h = atlas.hierarchy
    return np.flatnonzero(h.doc_active[atlas.unit_doc_idx] & ~h.doc_excluded[atlas.unit_doc_idx])


@contextmanager
def verified_npz(path: Path, expected_sha: str):
    with checked_path(path, must_exist=True).open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError("Local atlas V2 numeric artifact digest mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as arrays:
            yield arrays


def save_weights_v2(path: Path | str, weights: WeightsV2) -> str:
    weights.validate()
    p = checked_path(Path(path), must_exist=False)
    atomic_write_npz(p, **{f.name: getattr(weights, f.name) for f in fields(WeightsV2)})
    return _file_sha256(p)


def load_weights_v2(path: Path | str, expected_sha: str) -> WeightsV2:
    with verified_npz(Path(path), expected_sha) as arrays:
        w = WeightsV2(**{f.name: arrays[f.name] for f in fields(WeightsV2)})
    w.validate()
    return w


def _build_custody_db(
    db_path: Path,
    rows: np.ndarray,
    pointers: Sequence[str],
    docs: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    span_hashes: Sequence[str],
    envelopes: Sequence[Any],
) -> str:
    """Persist exact custody metadata in SQLite instead of an eager multi-GB JSON list."""
    tmp_path = db_path.with_suffix(".pending.sqlite3")
    if tmp_path.exists():
        tmp_path.unlink()
    with closing(sqlite3.connect(str(tmp_path))) as con:
        con.execute("PRAGMA journal_mode=OFF")
        con.execute("PRAGMA synchronous=FULL")
        con.execute(
            """
            CREATE TABLE custody (
                pos INTEGER PRIMARY KEY,
                row_id INTEGER NOT NULL UNIQUE,
                doc_id TEXT NOT NULL,
                doc_sha256 TEXT NOT NULL,
                start_byte INTEGER NOT NULL,
                end_byte INTEGER NOT NULL,
                pointer_uri TEXT NOT NULL UNIQUE,
                span_sha256 TEXT NOT NULL,
                title TEXT NOT NULL,
                doc_status TEXT NOT NULL,
                ref_no TEXT NOT NULL
            )
            """
        )
        batch = []
        for pos, (rid, ptr, d_idx, sb, eb, s_sha) in enumerate(
            zip(rows, pointers, docs, starts, ends, span_hashes, strict=True)
        ):
            env = envelopes[int(d_idx)]
            batch.append((
                pos, int(rid), str(env.doc_id), str(env.sha256), int(sb), int(eb),
                str(ptr), str(s_sha), str(env.title or ""), str(env.status or ""), str(env.ref_no or ""),
            ))
            if len(batch) >= 4096:
                con.executemany("INSERT INTO custody VALUES (?,?,?,?,?,?,?,?,?,?,?)", batch)
                batch.clear()
        if batch:
            con.executemany("INSERT INTO custody VALUES (?,?,?,?,?,?,?,?,?,?,?)", batch)
        con.commit()
    with tmp_path.open("r+b") as f:
        os.fsync(f.fileno())
    _replace_with_retry(tmp_path, db_path)
    return _file_sha256(db_path)


def _format_pointer_public(atlas: Any, doc_id: str, start_byte: int, end_byte: int) -> str:
    return f"atlas://{atlas.corpus_id}@{atlas.pin}/{doc_id}#{int(start_byte)}-{int(end_byte)}"


def materialize_v2(
    atlas: Any,
    weights: WeightsV2,
    destination: Path | str,
    *,
    quantize: bool = True,
    withdrawn_successors: dict[str, list[str]] | None = None,
) -> str:
    """Build an immutable, compact, pin-bound V2 companion artifact offline.

    All source text reads happen ONCE offline here; LocalReaderV2 reads zero text bytes at serve time.
    """
    weights.validate()
    if atlas.encoder_name != ENCODER or atlas.bank_isolated is None:
        raise ValueError("Co-evolution V2 requires the isolated Nomic vector bank")
    rows = active_rows(atlas)
    if len(rows) == 0:
        raise ValueError("Cannot materialize an empty active snapshot")

    docs = atlas.unit_doc_idx[rows]
    starts = atlas.unit_start_byte[rows]
    ends = atlas.unit_end_byte[rows]
    vectors = unit_norm(atlas.bank_isolated.take_rows(rows))
    if vectors.shape[1] != weights.w_id.shape[0]:
        raise ValueError("Incompatible weight dimension")

    envelopes = atlas.envelopes
    pointers = [_format_pointer_public(atlas, envelopes[int(d)].doc_id, int(sb), int(eb))
                for d, sb, eb in zip(docs, starts, ends, strict=True)]
    if len(set(pointers)) != len(pointers):
        raise ValueError("Duplicate source occurrence pointer")
    keys = np.asarray([sha256(p.encode("utf-8")).hexdigest() for p in pointers])

    # Extract exact spans using dict-based atlas.open({"doc_id": ...}) (fixing B10 @start-end bug!).
    texts: list[str] = []
    span_hashes: list[str] = []
    titles: list[str] = []
    doc_id_strs: list[str] = []
    env_dicts: list[dict[str, Any]] = []
    current_doc = None
    raw_doc_bytes = b""
    ws_map = withdrawn_successors or {}
    # Also incorporate Atlas's own withdrawal ledger if present.
    withdrawal_ledger = getattr(atlas, "withdrawal_ledger", {}) or {}
    active_doc_ids = {envelopes[int(d)].doc_id for d in np.unique(docs)}

    for d_idx, sb, eb in zip(docs, starts, ends, strict=True):
        di = int(d_idx)
        env = envelopes[di]
        if di != current_doc:
            opened = atlas.open({"doc_id": env.doc_id}, pin=atlas.pin)
            raw_doc_bytes = opened.text.encode("utf-8")
            current_doc = di
        span_bytes = raw_doc_bytes[int(sb):int(eb)]
        texts.append(span_bytes.decode("utf-8"))
        span_hashes.append(sha256(span_bytes).hexdigest())
        titles.append(str(env.title or ""))
        doc_id_strs.append(str(env.doc_id))
        sup_by = list(getattr(env, "superseded_by", ()) or ()) + list(ws_map.get(env.doc_id, ()))
        # Detect missing/withdrawn successor tombstone!
        missing_tombstone = False
        if sup_by and not any(s in active_doc_ids for s in sup_by):
            missing_tombstone = True
        if any(s in withdrawal_ledger for s in sup_by):
            missing_tombstone = True
        env_dicts.append(dict(
            title=str(env.title or ""),
            date=str(getattr(env, "date", "") or ""),
            status=str(getattr(env, "status", "") or ""),
            ref_no=str(getattr(env, "ref_no", "") or ""),
            superseded_by=sup_by,
            missing_successor_tombstone=missing_tombstone,
        ))

    graph = build_directed_graph(
        doc_id_strs, starts, keys, titles, texts, vectors,
        envelopes=env_dicts, w_id=weights.w_id,
    )
    state = encode_state_v2(vectors, graph, keys, weights, quantize_direct=quantize)
    id_audit = identity_audit(state)
    lexicon = build_term_lexicon(texts, titles, state.f_id)

    dest = checked_path(Path(destination), must_exist=False)
    dest.mkdir(parents=True, exist_ok=False)

    # Quantize learned role states to int8 for compact disk/memory persistence.
    z_out_q8, z_out_sc = quantize_i8(state.z_out)
    z_in_q8, z_in_sc = quantize_i8(state.z_in)
    ctx_out_q8, ctx_out_sc = quantize_i8(state.ctx_out)
    ctx_in_q8, ctx_in_sc = quantize_i8(state.ctx_in)
    f_id_q8, f_id_sc = quantize_i8(state.f_id)

    arrays_to_save: dict[str, Any] = dict(
        rows=rows.astype(np.int64),
        keys=keys,
        mu_bg=state.mu_bg,
        f_id_q8=f_id_q8, f_id_sc=f_id_sc,
        z_out_q8=z_out_q8, z_out_sc=z_out_sc,
        z_in_q8=z_in_q8, z_in_sc=z_in_sc,
        ctx_out_q8=ctx_out_q8, ctx_out_sc=ctx_out_sc,
        ctx_in_q8=ctx_in_q8, ctx_in_sc=ctx_in_sc,
        out_indptr=graph.out_indptr, out_dst=graph.out_dst,
        out_rel=graph.out_rel, out_weight=graph.out_weight,
        in_indptr=graph.in_indptr, in_src=graph.in_src,
        in_rel=graph.in_rel, in_weight=graph.in_weight,
        edge_mask=graph.edge_mask, auth_feat=graph.auth_feat, doc_indices=graph.doc_indices,
        term_idf=lexicon.term_idf, term_proto=lexicon.term_proto, unit_terms=lexicon.unit_terms,
        **{f.name: getattr(weights, f.name) for f in fields(WeightsV2)},
    )
    if quantize:
        u_q4, u_min, u_scale = (state.u_q4, state.u_min, state.u_scale)
        arrays_to_save.update(u_q4=u_q4, u_min=u_min, u_scale=u_scale)
    else:
        arrays_to_save["units"] = state.units

    state_path = dest / "state_v2.npz"
    atomic_write_npz(state_path, **arrays_to_save)
    custody_path = dest / "custody.sqlite3"
    custody_sha = _build_custody_db(
        custody_path, rows, pointers, docs, starts, ends, span_hashes, envelopes
    )

    # Compact manifest: stores ONLY lexicon vocab (<= 4096 strings) + digests + scale audit.
    manifest = dict(
        format=FORMAT_VERSION,
        pin=atlas.pin,
        corpus=atlas.corpus_id,
        encoder=atlas.encoder_name,
        quantized=bool(quantize),
        num_units=int(len(rows)),
        num_edges=int(len(graph.out_dst)),
        state_sha256=_file_sha256(state_path),
        custody_sha256=custody_sha,
        roster_sha256=sha256("\n".join(pointers).encode("utf-8")).hexdigest(),
        vocab=list(lexicon.vocab),
        identity_audit=id_audit,
        compact_numeric_bytes=state.numeric_bytes_compact(),
        icici_4_73m_projected=projected_icici_bytes(
            dim=vectors.shape[1], rel_dim=weights.w_id.shape[1],
            avg_out_edges=min(8.0, float(len(graph.out_dst)) / max(len(rows), 1)),
        ),
    )
    manifest_path = dest / "snapshot_v2.json"
    atomic_write_json(manifest_path, manifest)
    return _file_sha256(manifest_path)


class LocalReaderV2:
    """Strictly offline, pin-bound, document-deduplicated local Atlas reader."""

    def __init__(self, atlas: Any, directory: Path | str, expected_manifest_sha: str):
        directory = checked_path(Path(directory), must_exist=True)
        manifest_path = directory / "snapshot_v2.json"
        raw = read_verified_bytes(manifest_path, expected_sha256=expected_manifest_sha.lower())
        manifest = json.loads(raw.decode("utf-8"))
        if (
            manifest.get("format") != FORMAT_VERSION
            or manifest.get("corpus") != atlas.corpus_id
            or manifest.get("pin") != atlas.pin
            or manifest.get("encoder") != ENCODER
            or atlas.encoder_name != ENCODER
        ):
            raise ValueError("Local state V2 and Atlas source pin/corpus/encoder differ")

        self.custody_path = directory / "custody.sqlite3"
        if _file_sha256(self.custody_path) != manifest["custody_sha256"]:
            raise ValueError("Local atlas V2 custody database digest mismatch")

        state_path = directory / "state_v2.npz"
        with verified_npz(state_path, manifest["state_sha256"]) as arr:
            rows = arr["rows"]
            expected_active = active_rows(atlas)
            if not np.array_equal(rows, expected_active):
                raise ValueError("Local state V2 rows do not match active Atlas rows")
            n = len(rows)
            weights = WeightsV2(**{f.name: arr[f.name] for f in fields(WeightsV2)})
            weights.validate()

            graph = DirectedGraph(
                num_units=n,
                out_indptr=arr["out_indptr"], out_dst=arr["out_dst"],
                out_rel=arr["out_rel"], out_weight=arr["out_weight"],
                in_indptr=arr["in_indptr"], in_src=arr["in_src"],
                in_rel=arr["in_rel"], in_weight=arr["in_weight"],
                edge_mask=arr["edge_mask"], auth_feat=arr["auth_feat"],
                doc_indices=arr["doc_indices"],
            )
            graph.validate()

            f_id = unit_norm_nz(dequantize_i8(arr["f_id_q8"], arr["f_id_sc"]))
            z_out = unit_norm_nz(dequantize_i8(arr["z_out_q8"], arr["z_out_sc"]))
            z_in = unit_norm_nz(dequantize_i8(arr["z_in_q8"], arr["z_in_sc"]))
            ctx_out = unit_norm_nz(dequantize_i8(arr["ctx_out_q8"], arr["ctx_out_sc"]))
            ctx_in = unit_norm_nz(dequantize_i8(arr["ctx_in_q8"], arr["ctx_in_sc"]))

            if manifest.get("quantized"):
                state = StateV2(
                    keys=arr["keys"], mu_bg=arr["mu_bg"],
                    f_id=f_id, z_out=z_out, z_in=z_in, ctx_out=ctx_out, ctx_in=ctx_in,
                    graph=graph, units=None,
                    u_q4=arr["u_q4"], u_min=arr["u_min"], u_scale=arr["u_scale"],
                )
            else:
                state = StateV2(
                    keys=arr["keys"], mu_bg=arr["mu_bg"],
                    f_id=f_id, z_out=z_out, z_in=z_in, ctx_out=ctx_out, ctx_in=ctx_in,
                    graph=graph, units=arr["units"],
                )

            lexicon = TermLexicon(
                vocab=tuple(manifest["vocab"]),
                term_idf=arr["term_idf"],
                term_proto=arr["term_proto"],
                unit_terms=arr["unit_terms"],
            )

        # Cross-validate EVERY persisted pointer & row identity against Atlas's active pinned inventory!
        envelopes = atlas.envelopes
        docs = atlas.unit_doc_idx[rows]
        starts = atlas.unit_start_byte[rows]
        ends = atlas.unit_end_byte[rows]
        with closing(sqlite3.connect(f"file:{self.custody_path}?mode=ro", uri=True)) as con:
            custody_rows = con.execute(
                "SELECT pos, row_id, doc_id, doc_sha256, start_byte, end_byte, pointer_uri FROM custody ORDER BY pos"
            ).fetchall()
        if len(custody_rows) != len(rows):
            raise ValueError("Custody table row count differs from active Atlas rows")
        for pos, (c_pos, c_rid, c_doc, c_dsha, c_sb, c_eb, c_ptr) in enumerate(custody_rows):
            env = envelopes[int(docs[pos])]
            expected_ptr = _format_pointer_public(atlas, env.doc_id, int(starts[pos]), int(ends[pos]))
            if (c_pos, c_rid, c_doc, c_dsha, c_sb, c_eb, c_ptr) != (
                pos, int(rows[pos]), env.doc_id, env.sha256, int(starts[pos]), int(ends[pos]), expected_ptr
            ):
                raise ValueError(f"Custody row {pos} disagrees with active Atlas inventory")

        self.atlas = atlas
        self.manifest = manifest
        self.state = state
        self.weights = weights
        self.lexicon = lexicon

    def _custody_lookup(self, positions: Sequence[int]) -> dict[int, dict[str, Any]]:
        if not positions:
            return {}
        uniq = sorted({int(p) for p in positions})
        placeholders = ",".join("?" for _ in uniq)
        with closing(sqlite3.connect(f"file:{self.custody_path}?mode=ro", uri=True)) as con:
            cur = con.execute(
                f"SELECT pos, row_id, doc_id, start_byte, end_byte, pointer_uri, span_sha256, "
                f"title, doc_status, ref_no FROM custody WHERE pos IN ({placeholders})",
                uniq,
            )
            out = {}
            for r in cur.fetchall():
                out[int(r[0])] = dict(
                    pos=int(r[0]), row_id=int(r[1]), doc_id=str(r[2]),
                    start_byte=int(r[3]), end_byte=int(r[4]), pointer=str(r[5]),
                    span_sha256=str(r[6]), title=str(r[7]), doc_status=str(r[8]), ref_no=str(r[9]),
                )
        return out

    def map(
        self,
        phrasings: Sequence[str],
        *,
        k: int = 6,
        max_per_doc: int = 1,
        slate_k: int = 32,
    ) -> dict[str, Any]:
        """Route 1-4 phrasings strictly offline (zero text reads, zero cloud calls)."""
        started = monotonic()
        clean = list(dict.fromkeys(p.strip() for p in phrasings if p and p.strip()))
        if not (1 <= len(clean) <= 4) or not (1 <= k <= 16):
            raise ValueError("Use 1-4 distinct phrasings and 1 <= k <= 16")
        for p in clean:
            check_text_safe(p, label="local atlas v2 query")

        queries = unit_norm(self.atlas.encoder.encode_queries(clean))
        n = self.state.num_units
        votes = np.zeros(n, dtype=np.float64)
        mean_dir = np.zeros(n, dtype=np.float32)
        mean_tr = np.zeros(n, dtype=np.float32)
        any_channels: dict[int, str] = {}

        for q in queries:
            order, dir_s, tr_s, channels, _ = rank_v2(q, self.state, self.weights)
            votes[order] += 1.0 / (61.0 + np.arange(n, dtype=np.float64))
            mean_dir += dir_s / len(queries)
            mean_tr += tr_s / len(queries)
            for row_i, ch in channels.items():
                if ch == "authority_witness" or row_i not in any_channels:
                    any_channels[row_i] = ch

        fused_order = np.lexsort((self.state.keys, -votes))
        top_slate = fused_order[: min(slate_k, n)]
        base_slate = mean_dir[top_slate] + 0.25 * mean_tr[top_slate]
        cal_logits, auth_logits, _ = set_relation_readout_np(top_slate, base_slate, self.state, self.weights)

        # Document-level deduplication (prevents 6 chunks of 1 doc consuming all k regions!).
        g = self.state.graph
        selected_slate_pos: list[int] = []
        doc_counts: dict[int, int] = {}
        for limit in (max_per_doc, max(max_per_doc + 1, 2), k):
            for s_pos, row in enumerate(top_slate):
                if s_pos in selected_slate_pos:
                    continue
                d_idx = int(g.doc_indices[int(row)])
                if doc_counts.get(d_idx, 0) < limit:
                    selected_slate_pos.append(s_pos)
                    doc_counts[d_idx] = doc_counts.get(d_idx, 0) + 1
                    if len(selected_slate_pos) == min(k, len(top_slate)):
                        break
            if len(selected_slate_pos) == min(k, len(top_slate)):
                break

        selected_rows = [int(top_slate[sp]) for sp in selected_slate_pos]

        # Collect neighbors & supersession witness pointers for custody lookup.
        need_lookup: set[int] = set(selected_rows)
        row_out_nbrs: dict[int, list[int]] = {}
        row_in_nbrs: dict[int, list[int]] = {}
        row_sup_witnesses: dict[int, list[int]] = {}
        for row in selected_rows:
            e0, e1 = int(g.out_indptr[row]), int(g.out_indptr[row + 1])
            outs = [int(g.out_dst[e]) for e in range(e0, e1)][:3]
            ie0, ie1 = int(g.in_indptr[row]), int(g.in_indptr[row + 1])
            ins = [int(g.in_src[e]) for e in range(ie0, ie1)][:3]
            sups = [int(g.in_src[e]) for e in range(ie0, ie1) if int(g.in_rel[e]) == REL_AUTHORITY]
            row_out_nbrs[row] = outs
            row_in_nbrs[row] = ins
            row_sup_witnesses[row] = sups
            need_lookup.update(outs)
            need_lookup.update(ins)
            need_lookup.update(sups)

        custody = self._custody_lookup(list(need_lookup))

        def _softmax3(v: np.ndarray) -> np.ndarray:
            sh = v - v.max()
            ex = np.exp(sh)
            return ex / np.maximum(ex.sum(), 1e-8)

        regions = []
        authority_witnesses = []
        seen_witness_ptrs: set[str] = set()
        tombstone_flags = []

        for rank_idx, sp in enumerate(selected_slate_pos):
            row = int(top_slate[sp])
            info = custody[row]
            probs = _softmax3(auth_logits[sp])
            cls_idx = int(np.argmax(probs))
            auth_label = AUTH_CLASSES[cls_idx]
            has_tombstone = bool(float(g.auth_feat[row, 3]) > 0.5)
            if has_tombstone:
                auth_label = "unresolved_verify"
                tombstone_flags.append(info["doc_id"])

            sup_list = []
            for w_row in row_sup_witnesses[row]:
                w_info = custody[w_row]
                sup_list.append(w_info["pointer"])
                if w_info["pointer"] not in seen_witness_ptrs:
                    seen_witness_ptrs.add(w_info["pointer"])
                    authority_witnesses.append(dict(
                        doc_id=w_info["doc_id"],
                        title=w_info["title"],
                        pointer=w_info["pointer"],
                        role=f"supersedes:{info['doc_id']}",
                    ))
            if info["doc_status"] in {"withdrawn", "superseded", "rescinded", "repealed"}:
                if info["pointer"] not in seen_witness_ptrs:
                    seen_witness_ptrs.add(info["pointer"])
                    authority_witnesses.append(dict(
                        doc_id=info["doc_id"],
                        title=info["title"],
                        pointer=info["pointer"],
                        role=f"status:{info['doc_status']}",
                    ))

            regions.append(dict(
                region_id=f"L{rank_idx + 1:02d}",
                doc_id=info["doc_id"],
                title=info["title"],
                ref_no=info["ref_no"],
                doc_status=info["doc_status"],
                pointer=info["pointer"],
                rank_score=float(votes[row]),
                calibrated_logit=float(cal_logits[sp]),
                channel=any_channels.get(row, "direct"),
                authority_state=auth_label,
                authority_probs={c: round(float(p), 4) for c, p in zip(AUTH_CLASSES, probs, strict=True)},
                missing_successor_tombstone=has_tombstone,
                outgoing_neighbors=[custody[j]["pointer"] for j in row_out_nbrs[row]],
                incoming_neighbors=[custody[j]["pointer"] for j in row_in_nbrs[row]],
                superseding_witnesses=sup_list,
            ))

        mean_q = unit_norm(queries.mean(axis=0))
        q_proj = unit_norm_nz(mean_q @ self.weights.r_query)
        terms = score_terms_v2(q_proj, self.state, self.weights, self.lexicon, selected_rows, cap=8)

        # Conservative global authority summary.
        if tombstone_flags:
            global_auth = "unresolved_missing_successor_verify"
        elif any(r["authority_state"] == "obsolete_with_witness" for r in regions):
            global_auth = "conflict_or_superseded_verify_witness"
        else:
            global_auth = "uncertain, verify"

        best_direct = float(mean_dir[top_slate[0]]) if len(top_slate) else 0.0
        coverage_tier = "STRONG" if best_direct >= 0.65 else ("MODERATE" if best_direct >= 0.48 else "WEAK_VERIFY")
        elapsed_ms = (monotonic() - started) * 1000.0

        return dict(
            version_pin=self.atlas.pin,
            corpus_id=self.atlas.corpus_id,
            regions=regions,
            corpus_terms=terms,
            authority=global_auth,
            authority_witnesses=authority_witnesses,
            missing_successor_docs=tombstone_flags,
            absence_summary=dict(
                best_coverage_tier=coverage_tier,
                best_direct_cosine=round(best_direct, 4),
                authority_witnesses=authority_witnesses,
                missing_successor_docs=tombstone_flags,
            ),
            bytes_read_from_text=0,
            offline_local_only=True,
            elapsed_ms=round(elapsed_ms, 2),
        )


# ---------------------------------------------------------------------------
# Live Harness Adapter (Compatible with e2e0/iteration3.py pack_planner_map)
# ---------------------------------------------------------------------------

def _encode_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def local_map_for_harness(
    reader: LocalReaderV2,
    question: str,
    phrasings: Sequence[str],
    meter: Callable[[str], int],
    *,
    k_regions: int = 6,
    max_terms: int = 8,
    map_cap: int = DEFAULT_MAP_CAP,
    expose_to_writer: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
    """Live offline adapter bridging LocalReaderV2 directly into e2e0/iteration3.py.

    Matches learned_map()'s exact return signature (planner_map, writer_map, map_cost), enforcing:
    - bytes_read_from_text == 0, llm_calls == 0, cloud_cost_usd == 0.0;
    - strict <= map_cap serialized token budget;
    - planner-only orientation by default (writer_map=None per peer 53c403b0 Hotpot factorial).
    """
    started = monotonic()
    local = reader.map(phrasings, k=k_regions)
    record = {"source": "Pinned corpus orientation", "ref": "M01"}

    # Build compact structured summary purely from latent readout (zero source body reads).
    summary_lines = []
    if local["missing_successor_docs"]:
        summary_lines.append(
            f"Authority gap: successor missing/withdrawn for {', '.join(local['missing_successor_docs'][:3])}; do not treat superseded text as operative."
        )
    elif local["authority_witnesses"]:
        w_desc = ", ".join(f"{w['doc_id']} ({w['role']})" for w in local["authority_witnesses"][:3])
        summary_lines.append(f"Verify authority witnesses: {w_desc}.")
    lead_titles = [r["title"][:64] or r["doc_id"] for r in local["regions"][:3]]
    if lead_titles:
        summary_lines.append("Top leads: " + "; ".join(lead_titles) + ".")
    summary_text = " ".join(summary_lines)

    body: dict[str, Any] = {
        "pin": local["version_pin"],
        "scope": "Local latent orientation at this pin (verify exact spans)",
        "coverage": local["absence_summary"]["best_coverage_tier"],
        "regions": [],
    }

    def fits(**addition: Any) -> bool:
        return meter(_encode_compact({**record, "text": _encode_compact({**body, **addition})})) <= map_cap

    # Pack regions within budget first (deduplicated doc representatives).
    packed_regions = []
    for r in local["regions"]:
        rep = {"doc_id": r["doc_id"], "title": r["title"][:80], "pointer": r["pointer"]}
        entry = {
            "region_id": r["region_id"],
            "label": (r["title"] or r["doc_id"])[:80],
            "channel": r["channel"],
            "authority": r["authority_state"],
            "representatives": [rep],
        }
        if fits(regions=[*packed_regions, entry]):
            packed_regions.append(entry)
    body["regions"] = packed_regions

    # Pack zero-collision corpus terms.
    selected_terms = []
    for term in local["corpus_terms"][:max_terms]:
        if fits(query_terms=[*selected_terms, term]):
            selected_terms.append(term)
    if selected_terms:
        body["query_terms"] = selected_terms

    # Pack compact structured local summary.
    if summary_text and fits(summary=summary_text):
        body["summary"] = summary_text

    # Pack mandatory authority witnesses.
    witnesses = []
    for w in local["authority_witnesses"][:3]:
        item = {"document_id": w["doc_id"], "pointer": w["pointer"], "role": w["role"]}
        if fits(authority_witnesses=[*witnesses, item]):
            witnesses.append(item)
    if witnesses:
        body["authority_witnesses"] = witnesses

    planner_map = {**record, "text": _encode_compact(body)}
    planner_tokens = meter(_encode_compact(planner_map))
    if not (0 < planner_tokens <= map_cap):
        raise AssertionError(f"Local planner map exceeded MAP_CAP: {planner_tokens} > {map_cap}")

    writer_map: dict[str, Any] | None = None
    if expose_to_writer:
        writer_body = {
            "pin": body["pin"],
            "scope": body["scope"],
            "coverage": body["coverage"],
            "regions": [
                {"region_id": r["region_id"], "representatives": r["representatives"]}
                for r in body["regions"]
            ],
        }
        writer_map = {"source": record["source"], "text": _encode_compact(writer_body)}
        if not (0 < meter(_encode_compact(writer_map)) <= planner_tokens <= map_cap):
            raise AssertionError("Local writer map budget invariant failed")

    total_ms = round((monotonic() - started) * 1000.0, 2)
    map_cost = dict(
        bytes_read_from_text=0,
        offline_local_only=True,
        interpreter="local_coevolve_v2",
        llm_calls=0,
        llm_model=None,
        cloud_cost_usd=0.0,
        total_ms=total_ms,
        local_reader_ms=local["elapsed_ms"],
        planner_map_tokens=planner_tokens,
        writer_map_exposed=bool(expose_to_writer),
        interpreted_text_visible_to_planner=bool(body.get("summary")),
        candidate_regions=[r["region_id"] for r in body["regions"]],
        authority_status=local["authority"],
    )
    return planner_map, writer_map, map_cost
