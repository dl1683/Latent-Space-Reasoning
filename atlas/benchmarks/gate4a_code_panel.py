"""Corpus-First Multi-File Code Gate 4a Panel (203 held-out dev tasks, 177 pinned files).

Follows the exact Gate 4a scientific & custody contract (DESIGN.md & Issue #6 #7339903395):
  - Corpus-first frozen manifest: loads all 177 pinned files from `data_local/tasks_code/snapshot.json`
    independently of any task query, verifying every file's SHA-256 against `MANIFEST.json`.
  - Held-out `dev` split only (203 tasks; 47 multi-doc tasks with true `lexical_miss_docs`).
  - Strict equal open budget (`K` distinct verified source spans opened per task) and actual
    SHA-256 byte verification on EVERY opened span in EVERY arm (rejecting any digest mismatch).
  - Compares 7 arms on the exact same frozen corpus and open budget:
      1. blind_bm25            (equal K verified opens)
      2. flat_dense            (equal K verified opens, epoch-centered unit dense)
      3. iter_hybrid_reseed    (2-step: open K/2 dense+BM25 -> read raw text -> reseed -> open K/2)
      4. atlas_seed_only       (Atlas.orient with steps=0 — isolates graph transport)
      5. atlas_shuffled_graph  (Atlas.orient over degree-matched shuffled topology)
      6. atlas_real_graph      (Atlas.orient 1-shot, zero raw reads)
      7. atlas_then_search     (Atlas.orient -> open K/2 verified spans -> reseed -> open K/2)
  - Reports paired 95% bootstrap CIs (1,000 resamples) for Complete Supporting-File Set Recall,
    Zero-Lexical-Overlap Evidence Recall, Mean Evidence-Doc Recall, SHA-256 failure count,
    and warm orient() p50/p95 ms.
"""
from __future__ import annotations

import argparse
import contextlib
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import tempfile
import sys
import time
import uuid
from typing import Any

import numpy as np

if not __package__:  # direct `python atlas/benchmarks/<file>.py`: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.benchmarks._output_guard import fresh_untracked_output_path, write_text_exclusive
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.chunk import tokenize_generic
from atlas.embed import (
    Encoder,
    HashingEncoder,
    LocalTransformerEncoder,
    discover_default_bge_snapshot,
    discover_default_nomic_snapshot,
)
from atlas.engine import Atlas
from atlas.gpu_guard import GpuThermalGuard, cuda_admission
from atlas.snapshot import AtlasSnapshot


class _CachedQueryEncoder:
    """Wraps an Encoder to cache query embeddings by exact text (zero redundant GPU forwards!)."""

    def __init__(self, inner: Encoder, guard: GpuThermalGuard | None = None) -> None:
        self._inner = inner
        self._guard = guard
        self._cache: dict[str, np.ndarray] = {}
        self.dim = inner.dim
        self.model_id = inner.model_id

    def encode_units(self, texts: list[str], *, max_subspans: int = 4) -> tuple[np.ndarray, list[np.ndarray]]:
        if self._guard is not None:
            self._guard.checkpoint("encode_units")
        return self._inner.encode_units(texts, max_subspans=max_subspans)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            if self._guard is not None:
                self._guard.checkpoint("encode_queries")
            vecs = self._inner.encode_queries(missing)
            for t, v in zip(missing, vecs):
                self._cache[t] = np.asarray(v, dtype=np.float32)
        return np.stack([self._cache[t] for t in texts], axis=0)

    def close(self) -> None:
        if hasattr(self._inner, "close"):
            self._inner.close()

ROOT = Path(__file__).resolve().parents[2]
TASKS_CODE_DIR = ROOT / "data_local/tasks_code"


def _paired_bootstrap_ci(
    a: np.ndarray, b: np.ndarray, *, n_boot: int = 1000, seed: int = 20261202
) -> dict[str, float]:
    diff = a.astype(np.float64) - b.astype(np.float64)
    n = len(diff)
    if n == 0:
        return {"delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "delta": round(float(diff.mean()), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
    }


def _build_shuffled_atlas(base: Atlas, seed: int = 20261202) -> Atlas:
    """Degree-matched shuffled graph control over the exact same active units & embeddings."""
    snap = base.snapshot.freeze()
    rng = np.random.default_rng(seed)
    active = list(snap.active_ids)
    n_act = len(active)
    shuf_dst = snap._adj_dst.copy()
    shuf_w = snap._adj_w.copy()
    shuf_len = snap._adj_len.copy()
    for uid in active:
        deg = int(shuf_len[uid])
        if deg <= 0:
            continue
        picks = rng.choice(n_act, size=min(deg + 1, n_act), replace=False)
        targets = [active[int(i)] for i in picks if active[int(i)] != uid][:deg]
        shuf_dst[uid, : len(targets)] = targets
        shuf_len[uid] = len(targets)
    # Build a fresh writable snapshot copy carrying the shuffled adjacency
    import copy

    s2 = copy.copy(snap)
    s2._frozen = False
    s2._adj_dst = shuf_dst
    s2._adj_w = shuf_w
    s2._adj_len = shuf_len
    s2._delta_adj = {}
    # A replaced graph is a new in-memory generation (as in maintain()): never accept the base's receipts.
    s2._loaded_manifest_sha256 = ""
    s2.generation_instance_id = uuid.uuid4().hex
    return Atlas(s2, base.encoder)


class _UnitBm25:
    """Simple, transparent BM25 index over the exact same Atlas unit spans (no domain parsers)."""

    def __init__(self, unit_texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.n = len(unit_texts)
        self.k1 = k1
        self.b = b
        self.tfs: list[Counter[str]] = []
        self.lens = np.zeros(self.n, dtype=np.float32)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for uid, txt in enumerate(unit_texts):
            toks = tokenize_generic(txt)
            self.lens[uid] = float(len(toks))
            c = Counter(toks)
            self.tfs.append(c)
            for term, tf in c.items():
                self.postings[term].append((uid, tf))
        self.avgdl = float(self.lens.mean()) if self.n else 1.0
        self.idf = {
            t: math.log((self.n - len(pl) + 0.5) / (len(pl) + 0.5) + 1.0)
            for t, pl in self.postings.items()
        }

    def search(self, query_text: str, top_k: int) -> list[int]:
        q_toks = set(tokenize_generic(query_text))
        scores: dict[int, float] = defaultdict(float)
        for t in q_toks:
            pl = self.postings.get(t)
            if not pl:
                continue
            idf = self.idf[t]
            for uid, tf in pl:
                dl = float(self.lens[uid])
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-6))
                scores[uid] += idf * (tf * (self.k1 + 1.0) / max(denom, 1e-6))
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [uid for uid, _ in ranked[:top_k]]


def run_code_panel(
    *,
    encoder_kind: str = "hash",
    dim: int = 256,
    open_budget: int = 10,
    split: str = "dev",
    whiten: bool = False,
    device: str = "cpu",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    manifest = json.loads((TASKS_CODE_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    snapshot_json = json.loads((TASKS_CODE_DIR / "snapshot.json").read_text(encoding="utf-8"))
    manifest_hashes: dict[str, str] = manifest["file_sha256"]

    # 1. Corpus-first frozen manifest: verify SHA-256 of ALL 177 pinned files before loading tasks!
    raw_files: dict[str, bytes] = {}
    sources: list[tuple[str, bytes]] = []
    for src_id in sorted(snapshot_json["files"].keys()):
        rec = snapshot_json["files"][src_id]
        raw = rec["text"].encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        if manifest_hashes.get(src_id) != digest:
            raise RuntimeError(f"Corpus manifest SHA-256 mismatch on {src_id}")
        raw_files[src_id] = raw
        sources.append((src_id, raw))

    # 2. Load held-out split tasks
    all_tasks = [
        json.loads(line)
        for line in (TASKS_CODE_DIR / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tasks = [t for t in all_tasks if t.get("split") == split]
    if not tasks:
        raise RuntimeError(f"No tasks found for split={split!r}")

    # 3. Build frozen Atlas snapshot over all 177 files (zero domain parsers)
    guard: GpuThermalGuard | None = None
    raw_enc: Encoder | None = None
    enc: _CachedQueryEncoder | None = None
    completed = clean_exit = False
    admission = contextlib.ExitStack()  # exclusive GPU lease on CUDA, released only after encoder teardown
    try:
        if encoder_kind == "hash":
            raw_enc = HashingEncoder(dim=dim, seed=20261202)
        elif encoder_kind in ("nomic", "bge"):
            snap_path = (
                discover_default_nomic_snapshot()
                if encoder_kind == "nomic"
                else discover_default_bge_snapshot()
            )
            if snap_path is None:
                raise RuntimeError(f"Local {encoder_kind} snapshot not found.")
            smi_idx = admission.enter_context(cuda_admission(device))  # requested ordinal, not 0
            if smi_idx is not None:
                guard = GpuThermalGuard(
                    gpu_index=smi_idx,
                    max_temp_c=74.0,
                    soft_temp_c=70.0,
                    resume_temp_c=65.0,
                    max_burst_seconds=180.0,
                    require_ac=True,
                )
                guard.admit()
            raw_enc = LocalTransformerEncoder(
                snap_path,
                dim=dim,
                matryoshka=(encoder_kind == "nomic"),
                pooling=("cls" if encoder_kind == "bge" else "mean"),
                doc_prefix=("search_document: " if encoder_kind == "nomic" else ""),
                query_prefix=(
                    "search_query: "
                    if encoder_kind == "nomic"
                    else "Represent this sentence for searching relevant passages: "
                ),
                trust_remote_code=(encoder_kind == "nomic"),
                batch_size=6,
                device=device,
                checkpoint_fn=(
                    (lambda lbl: (guard.pace(soft_temp_c=70.0, sleep_s=1.0, duty_sleep_s=0.03), guard.checkpoint(lbl)))
                    if guard is not None
                    else None
                ),
            )
        else:
            raise ValueError(f"Unsupported encoder_kind={encoder_kind!r}")
        enc = _CachedQueryEncoder(raw_enc, guard=guard)

        t_build0 = time.perf_counter()
        snap = AtlasSnapshot.build_from_sources(
            sources,
            enc,
            min_bytes=400,
            max_bytes=1200,
            max_subspans=2,
            max_degree=16,
            enable_moments=True,
            whiten=whiten,
        )
        atlas = Atlas(snap, enc)
        atlas_shuf = _build_shuffled_atlas(atlas, seed=20261202)
        t_build = time.perf_counter() - t_build0

        # Precompute unit texts strictly for BM25/raw-open harness verification (Atlas orient NEVER reads raw_files!)
        n_units = int(snap._n)
        unit_ptrs = [snap._pointer_at(u) for u in range(n_units)]
        unit_texts: list[str] = []
        for p in unit_ptrs:
            span_bytes = raw_files[p.source_id][p.byte_start : p.byte_end]
            if hashlib.sha256(span_bytes).hexdigest() != p.sha256:
                raise RuntimeError(f"Unit pointer SHA-256 verification failed on {p.source_id}")
            unit_texts.append(span_bytes.decode("utf-8", errors="replace"))

        bm25 = _UnitBm25(unit_texts)
        pin_state = atlas.head().payload
        Z = pin_state.z_matrix
        active_ids = pin_state.active_ids

        # Encode all task queries ONCE (cached inside _CachedQueryEncoder -> zero redundant GPU calls!)
        q_texts = [t["question"] for t in tasks]
        Q_raw = enc.encode_queries(q_texts)

        # Materialize the 177 frozen corpus files onto disk so EVERY arm uses peer's OpenLedger
        # for real disk seeks + SHA-256 verification BEFORE any byte may enter step-2 reseeding!
        with tempfile.TemporaryDirectory(prefix="atlas_code_frozen_") as disk_root_str:
            disk_root = Path(disk_root_str)
            disk_paths: dict[str, Path] = {}
            for src_id, raw_bytes in raw_files.items():
                p_disk = disk_root / src_id
                p_disk.parent.mkdir(parents=True, exist_ok=True)
                p_disk.write_bytes(raw_bytes)
                disk_paths[src_id] = p_disk

            def dense_topk(q_raw: np.ndarray, k: int) -> list[int]:
                qc = pin_state.center_vector(q_raw)
                sc = Z @ qc
                top = np.argpartition(-sc, min(k, len(sc)) - 1)[: min(k, len(sc))]
                top = top[np.argsort(-sc[top])]
                return [int(active_ids[i]) for i in top]

            def hybrid_rrf(q_text: str, q_raw: np.ndarray, k: int) -> list[int]:
                b_ids = bm25.search(q_text, top_k=max(k * 3, 32))
                d_ids = dense_topk(q_raw, max(k * 3, 32))
                rrf: dict[int, float] = defaultdict(float)
                for r, uid in enumerate(b_ids):
                    rrf[uid] += 1.0 / (20.0 + r)
                for r, uid in enumerate(d_ids):
                    rrf[uid] += 1.0 / (20.0 + r)
                return [uid for uid, _ in sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]

            def _open_batch_with_ledger(
                ledger: OpenLedger,
                uids: list[int],
                *,
                limit: int,
                seen_uids: set[int],
            ) -> tuple[list[str], list[str]]:
                """Perform actual disk opens via OpenLedger; return ONLY verified docs & decoded snippets."""
                docs: list[str] = []
                snippets: list[str] = []
                opened_here = 0
                for uid in uids:
                    if opened_here >= limit or ledger.calls >= ledger.max_calls:
                        break
                    if uid in seen_uids or uid < 0 or uid >= n_units:
                        continue
                    seen_uids.add(uid)
                    p = unit_ptrs[uid]
                    data = ledger.open(p.source_id, p.byte_start, p.byte_end, p.sha256)
                    if data is None:
                        continue
                    opened_here += 1
                    docs.append(p.source_id)
                    snippets.append(data[:350].decode("utf-8", errors="replace"))
                return docs, snippets

            def eval_arm(arm_name: str) -> dict[str, Any]:
                complete_arr = np.zeros(len(tasks), dtype=np.float64)
                recall_arr = np.zeros(len(tasks), dtype=np.float64)
                lexmiss_mask = np.zeros(len(tasks), dtype=bool)
                lexmiss_complete = []
                lexmiss_recall = []
                total_calls = 0
                total_verified = 0
                total_rejected = 0
                total_denied = 0
                total_bytes = 0
                lat_ms: list[float] = []
                half_k = max(1, open_budget // 2)
                max_bytes_budget = open_budget * 2048
                arm_reseed_cache: dict[str, np.ndarray] = {}

                def _encode_reseed(q_orig: str, q_orig_vec: np.ndarray, snips: list[str]) -> tuple[str, np.ndarray]:
                    if not snips:
                        return q_orig, q_orig_vec
                    txt = q_orig + "\n" + "\n".join(snips)
                    vec = arm_reseed_cache.get(txt)
                    if vec is None:
                        if guard is not None:
                            guard.checkpoint("reseed_encode")
                        vec = np.asarray(raw_enc.encode_queries([txt])[0], dtype=np.float32)
                        arm_reseed_cache[txt] = vec
                    return txt, vec

                for i, task in enumerate(tasks):
                    q = task["question"]
                    q_raw = Q_raw[i]
                    ledger = OpenLedger(disk_paths, max_calls=open_budget, max_bytes=max_bytes_budget)
                    seen_uids: set[int] = set()
                    opened_docs: list[str] = []
                    t_q = time.perf_counter()

                    if arm_name == "blind_bm25":
                        cands = bm25.search(q, top_k=open_budget)
                        d1, _ = _open_batch_with_ledger(ledger, cands, limit=open_budget, seen_uids=seen_uids)
                        opened_docs.extend(d1)
                    elif arm_name == "flat_dense":
                        cands = dense_topk(q_raw, open_budget)
                        d1, _ = _open_batch_with_ledger(ledger, cands, limit=open_budget, seen_uids=seen_uids)
                        opened_docs.extend(d1)
                    elif arm_name == "iter_hybrid_reseed":
                        step1 = hybrid_rrf(q, q_raw, half_k)
                        d1, snips = _open_batch_with_ledger(ledger, step1, limit=half_k, seen_uids=seen_uids)
                        opened_docs.extend(d1)
                        reseed_txt, reseed_q = _encode_reseed(q, q_raw, snips)
                        step2 = [u for u in hybrid_rrf(reseed_txt, reseed_q, open_budget * 2) if u not in seen_uids]
                        d2, _ = _open_batch_with_ledger(ledger, step2, limit=open_budget - ledger.calls, seen_uids=seen_uids)
                        opened_docs.extend(d2)
                    elif arm_name == "atlas_seed_only":
                        res = atlas.orient(
                            q, k=open_budget, n_seeds=open_budget, steps=0, transport_quota=0, empty_seed_floor=0.0
                        )
                        d1, _ = _open_batch_with_ledger(ledger, [p.unit_id for p in res.pointers], limit=open_budget, seen_uids=seen_uids)
                        opened_docs.extend(d1)
                    elif arm_name == "atlas_seed_then_search":
                        # Strong 100% graph-free comparator: calibrated seed scorer (full k seeds, steps=0) + verified-byte reseed
                        res = atlas.orient(
                            q, k=open_budget, n_seeds=open_budget, steps=0, transport_quota=0, empty_seed_floor=0.0
                        )
                        d1, snips = _open_batch_with_ledger(ledger, [p.unit_id for p in res.pointers[:half_k]], limit=half_k, seen_uids=seen_uids)
                        opened_docs.extend(d1)
                        reseed_txt, reseed_q = _encode_reseed(q, q_raw, snips)
                        rem_seed = [p.unit_id for p in res.pointers[half_k:] if p.unit_id not in seen_uids]
                        step2_h = [u for u in hybrid_rrf(reseed_txt, reseed_q, open_budget * 2) if u not in seen_uids and u not in rem_seed]
                        merged = []
                        for a_u, h_u in zip(rem_seed + [None] * open_budget, step2_h + [None] * open_budget):
                            if a_u is not None and a_u not in merged:
                                merged.append(a_u)
                            if h_u is not None and h_u not in merged:
                                merged.append(h_u)
                        d2, _ = _open_batch_with_ledger(ledger, merged, limit=open_budget - ledger.calls, seen_uids=seen_uids)
                        opened_docs.extend(d2)
                    elif arm_name == "atlas_shuffled_graph":
                        res = atlas_shuf.orient(q, k=open_budget, steps=3, transport_quota=max(2, open_budget // 3), empty_seed_floor=0.0)
                        d1, _ = _open_batch_with_ledger(ledger, [p.unit_id for p in res.pointers], limit=open_budget, seen_uids=seen_uids)
                        opened_docs.extend(d1)
                    elif arm_name == "atlas_real_graph":
                        res = atlas.orient(q, k=open_budget, steps=3, transport_quota=max(2, open_budget // 3), empty_seed_floor=0.0)
                        d1, _ = _open_batch_with_ledger(ledger, [p.unit_id for p in res.pointers], limit=open_budget, seen_uids=seen_uids)
                        opened_docs.extend(d1)
                    elif arm_name == "atlas_then_search":
                        res = atlas.orient(q, k=open_budget, steps=3, transport_quota=max(2, open_budget // 3), empty_seed_floor=0.0)
                        d1, snips = _open_batch_with_ledger(ledger, [p.unit_id for p in res.pointers[:half_k]], limit=half_k, seen_uids=seen_uids)
                        opened_docs.extend(d1)
                        reseed_txt, reseed_q = _encode_reseed(q, q_raw, snips)
                        rem_atlas = [p.unit_id for p in res.pointers[half_k:] if p.unit_id not in seen_uids]
                        step2_h = [u for u in hybrid_rrf(reseed_txt, reseed_q, open_budget * 2) if u not in seen_uids and u not in rem_atlas]
                        merged = []
                        for a_u, h_u in zip(rem_atlas + [None] * open_budget, step2_h + [None] * open_budget):
                            if a_u is not None and a_u not in merged:
                                merged.append(a_u)
                            if h_u is not None and h_u not in merged:
                                merged.append(h_u)
                        d2, _ = _open_batch_with_ledger(ledger, merged, limit=open_budget - ledger.calls, seen_uids=seen_uids)
                        opened_docs.extend(d2)
                    else:
                        raise ValueError(arm_name)

                    lat_ms.append((time.perf_counter() - t_q) * 1000.0)
                    total_calls += ledger.calls
                    total_verified += ledger.verified
                    total_rejected += ledger.rejected
                    total_denied += ledger.budget_denied
                    total_bytes += ledger.bytes_read

                    opened_set = set(opened_docs)
                    gold_docs = set(task.get("evidence_docs", []))
                    if gold_docs:
                        hit_n = len(gold_docs & opened_set)
                        recall_arr[i] = hit_n / len(gold_docs)
                        complete_arr[i] = 1.0 if hit_n == len(gold_docs) else 0.0
                    lm_docs = set(task.get("lexical_miss_docs", []))
                    if lm_docs:
                        lexmiss_mask[i] = True
                        lm_hit = len(lm_docs & opened_set)
                        lexmiss_recall.append(lm_hit / len(lm_docs))
                        lexmiss_complete.append(1.0 if lm_hit == len(lm_docs) else 0.0)

                return {
                    "complete_rate": round(float(complete_arr.mean()), 4),
                    "complete_count": int(complete_arr.sum()),
                    "n_tasks": len(tasks),
                    "mean_doc_recall": round(float(recall_arr.mean()), 4),
                    "lexmiss_n": int(lexmiss_mask.sum()),
                    "lexmiss_complete_rate": round(float(np.mean(lexmiss_complete)), 4) if lexmiss_complete else 0.0,
                    "lexmiss_mean_recall": round(float(np.mean(lexmiss_recall)), 4) if lexmiss_recall else 0.0,
                    "open_calls_total": int(total_calls),
                    "open_verified_total": int(total_verified),
                    "open_rejections": int(total_rejected),
                    "budget_denied_total": int(total_denied),
                    "mean_opened_bytes": int(round(total_bytes / max(len(tasks), 1))),
                    "latency_p50_ms": round(float(np.percentile(lat_ms, 50)), 2),
                    "latency_p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
                    "_complete_vec": complete_arr,
                    "_recall_vec": recall_arr,
                    "_lm_mask": lexmiss_mask,
                }

            arm_order = [
                "blind_bm25",
                "flat_dense",
                "iter_hybrid_reseed",
                "atlas_seed_only",
                "atlas_seed_then_search",
                "atlas_shuffled_graph",
                "atlas_real_graph",
                "atlas_then_search",
            ]
            raw_arms = {a: eval_arm(a) for a in arm_order}

        paired_deltas: dict[str, Any] = {}
        for target in ("atlas_real_graph", "atlas_then_search"):
            for base_arm in ("blind_bm25", "flat_dense", "iter_hybrid_reseed", "atlas_seed_only", "atlas_seed_then_search", "atlas_shuffled_graph"):
                key = f"{target}_vs_{base_arm}"
                paired_deltas[key] = {
                    "complete": _paired_bootstrap_ci(raw_arms[target]["_complete_vec"], raw_arms[base_arm]["_complete_vec"]),
                    "doc_recall": _paired_bootstrap_ci(raw_arms[target]["_recall_vec"], raw_arms[base_arm]["_recall_vec"]),
                }

        clean_arms = {
            a: {k: v for k, v in d.items() if not k.startswith("_")}
            for a, d in raw_arms.items()
        }
        out = {
            "benchmark": "gate4a_code_corpus_first_equal_budget",
            "split": split,
            "encoder_id": snap.encoder_id,
            "dim": dim,
            "whiten": whiten,
            "open_budget_k": open_budget,
            "n_corpus_files": len(sources),
            "n_atlas_units": n_units,
            "n_tasks": len(tasks),
            "build_seconds": round(t_build, 2),
            "arms": clean_arms,
            "paired_bootstrap_ci95": paired_deltas,
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }
        if guard is not None:
            guard.checkpoint("after_final_arm", force_poll=True)
            out["hardware_telemetry"] = guard.summary()
        completed = True
        return out
    finally:
        try:
            try:  # encoder teardown stays under the watchdog and always precedes the lease release
                if enc is not None:
                    enc.close()
                elif raw_enc is not None and hasattr(raw_enc, "close"):
                    raw_enc.close()
                clean_exit = completed
            finally:  # a late trip fails an otherwise clean run; it never masks a run or teardown error
                if guard is not None:
                    guard.stop(raise_on_trip=clean_exit)
        finally:
            admission.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=("hash", "nomic", "bge"), default="hash")
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--split", type=str, default="dev")
    parser.add_argument("--whiten", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Fresh receipt path (must not exist; never under tracked atlas/benchmarks/results/)",
    )
    args = parser.parse_args()
    out_path = fresh_untracked_output_path(args.output)

    res = run_code_panel(
        encoder_kind=args.encoder,
        dim=args.dim,
        open_budget=args.k,
        split=args.split,
        whiten=args.whiten,
        device=args.device,
    )
    write_text_exclusive(out_path, json.dumps(res, indent=2))

    print(f"\n=== GATE 4A CODE PANEL ({args.encoder}, K={args.k}, N={res['n_tasks']} {args.split} tasks, {res['wall_seconds']}s) ===")
    for a, d in res["arms"].items():
        print(
            f"  {a:22s} | complete={d['complete_count']:3d}/{d['n_tasks']} ({d['complete_rate']*100:5.1f}%) "
            f"| doc_rec={d['mean_doc_recall']*100:5.1f}% | lexmiss_rec={d['lexmiss_mean_recall']*100:5.1f}% "
            f"| rejects={d['open_rejections']} | p50={d['latency_p50_ms']:5.2f}ms"
        )
    print("\nPaired 95% Bootstrap CIs (atlas_then_search):")
    for k, v in res["paired_bootstrap_ci95"].items():
        if k.startswith("atlas_then_search"):
            c = v["complete"]
            r = v["doc_recall"]
            print(f"  {k:44s} | comp={c['delta']*100:+5.2f}pp [{c['ci95_low']*100:+5.2f}, {c['ci95_high']*100:+5.2f}] | rec={r['delta']*100:+5.2f}pp [{r['ci95_low']*100:+5.2f}, {r['ci95_high']*100:+5.2f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
