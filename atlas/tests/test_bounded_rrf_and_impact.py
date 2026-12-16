"""Minimum practical verification for Deliverable B (including all Astra Tier-1 R1 regressions):
  1. Opt-in `fusion_mode="bounded_rrf"` (frozen Phase 2A.0 `A5_plain` reference vectors + scalar oracle,
     P1-01 subclass compatibility, P1-02 CLI/MCP/engine fail-closed guards, P1-03 frozen vectors)
  2. Minimal Impact Orientation API (`opened` complete-receipt custody, P1-04 universal suppression/refill
     incl. Hop-2/signature/lexical-only alias, P1-05 dense-blind follow, P1-06 final pointer fact rebuild,
     P1-07 bounded whole-source follow, P1-08 strict follow_id bindings & scrubbed errors)
  3. Wave-1C `source_delta_record.v1` strict adapter & Arm-4 isolation (P1-09 trusted pin/commit bindings,
     P1-10 strict edit coordinates / null rejection / gold v3 custody / duplicate JSON keys, P1-11
     metadata-independent offline judge).
"""
from __future__ import annotations

from collections import Counter
import contextlib
import copy
import dataclasses
import hashlib
import inspect
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from atlas import cli, engine as engine_mod, mcp_orient
from atlas.embed import HashingEncoder
from atlas.engine import Atlas
from atlas.snapshot import AtlasSnapshot
from atlas.wave1c import (
    evaluate_wave1c_partitions,
    extract_D_from_record,
    extract_R_from_record,
    extract_edited_from_record,
    load_source_delta_gold,
    load_source_delta_record,
    make_delta_binding,
    orient_arm4_isolated,
    strip_arm4_triggers,
    validate_arm4_isolated_record,
    validate_source_delta_gold,
    validate_source_delta_record,
)

GOLDEN_DIR = Path("C:/Users/devan/Projects/_agent_bridge/wave1c_source_delta/golden_fixture")

# P1-03: Immutable frozen expected vectors captured directly from the UNMODIFIED original
# Phase 2A.0 `run_phase_2a0_ablation.py` `A5_plain` implementation (`Lexical` + `a5`) on
# `_BOUNDED_RRF_FIXTURE_SOURCES` with `HashingEncoder(dim=64)`, `tokenizer_version=3`,
# `k=6`, `max_per_source=2`.
_FROZEN_PHASE2A0_A5_PLAIN: dict[str, tuple[list[tuple[int, str]], list[str], list[float]]] = {
    "single_facet": (
        [
            (0, "alpha/limiter.py"),
            (2, "beta/mirror_copy.py"),
            (6, "gamma/metrics.py"),
            (4, "beta/scheduler.py"),
            (9, "epsilon/storage.py"),
            (8, "delta/session.py"),
        ],
        ["rrf", "rrf", "rrf", "rrf", "rrf", "rrf"],
        [1.0, 0.825, 0.45, 0.4090909090909091, 0.34615384615384615, 0.32142857142857145],
    ),
    "auto_semicolon_multifacet": (
        [
            (0, "alpha/limiter.py"),
            (5, "gamma/cache.py"),
            (2, "beta/mirror_copy.py"),
            (6, "gamma/metrics.py"),
            (4, "beta/scheduler.py"),
            (9, "epsilon/storage.py"),
        ],
        ["rrf", "rrf", "rrf", "rrf", "rrf", "rrf"],
        [0.7999999999999999, 0.7953125, 0.6311079545454545, 0.4107954545454546, 0.37631118881118886, 0.3618881118881119],
    ),
    "natural_comparison_multifacet": (
        [
            (9, "epsilon/storage.py"),
            (0, "alpha/limiter.py"),
            (2, "beta/mirror_copy.py"),
            (6, "gamma/metrics.py"),
            (5, "gamma/cache.py"),
            (4, "beta/scheduler.py"),
        ],
        ["rrf", "rrf", "rrf", "rrf", "rrf", "rrf"],
        [0.8303571428571429, 0.7803571428571429, 0.6217329545454546, 0.4193181818181818, 0.36778846153846156, 0.3605769230769231],
    ),
    "empty_lexical_dense_only": (
        [
            (0, "alpha/limiter.py"),
            (8, "delta/session.py"),
            (7, "delta/auth.py"),
            (9, "epsilon/storage.py"),
            (1, "alpha/limiter_copy.py"),
            (4, "beta/scheduler.py"),
        ],
        ["rrf", "rrf", "rrf", "rrf", "rrf", "rrf"],
        [0.5, 0.45, 0.4090909090909091, 0.375, 0.34615384615384615, 0.32142857142857145],
    ),
    "folder_diversity_off": (
        [
            (0, "alpha/limiter.py"),
            (5, "gamma/cache.py"),
            (2, "beta/mirror_copy.py"),
            (6, "gamma/metrics.py"),
            (4, "beta/scheduler.py"),
            (9, "epsilon/storage.py"),
        ],
        ["rrf", "rrf", "rrf", "rrf", "rrf", "rrf"],
        [0.7999999999999999, 0.7953125, 0.6311079545454545, 0.4107954545454546, 0.37631118881118886, 0.3618881118881119],
    ),
}


def _reference_a5_plain(
    atlas: Atlas,
    query: str,
    *,
    k: int,
    max_per_source: int | None,
    folder_diversity: bool,
    subqueries: list[str] | None = None,
) -> tuple[list[int], list[str], list[float]]:
    """Complementary independent scalar reference implementation of Phase 2A.0 `A5_plain`."""
    state = atlas.head().payload
    bm = atlas._bm25_for(state)
    engine_mod._ensure_cartography(state)
    bm._ensure_path_index(state)

    if subqueries is not None and any(s.strip() for s in subqueries):
        clauses = []
        for s in subqueries:
            st = s.strip()
            if st and st != query and st not in clauses:
                clauses.append(st)
        clauses = clauses[:6]
    else:
        clauses = engine_mod._split_auto_facets(query) or engine_mod._split_natural_subqueries(query)
    texts = [query, *dict.fromkeys(t for t in clauses if t != query)]
    vecs = np.asarray(atlas.encoder.encode_queries(texts), dtype=np.float32)

    safe_positions = [j for j in range(state.n_active) if bool(state._pos_safe_mask[j])]
    groups = [int(bm.sha_group[j]) for j in range(state.n_active)]
    ids = [int(state.active_ids[j]) for j in range(state.n_active)]

    def bm25f_ordinary_rsj(text: str) -> np.ndarray:
        out = np.zeros(state.n_active, dtype=np.float64)
        terms = bm._bm25f_query_terms(text)
        if not terms or state.n_active == 0:
            return out
        b_norm, p_norm = bm._bm25f_field_norms(0.75)
        rsj_scale = max(math.log(float(bm.n) + 1.0), 1.0)
        src_scale = max(math.log(float(bm.n_distinct_sources) + 1.0), 1.0)
        for term in terms:
            tid = bm.lookup.get(term)
            b_idx = bm.post_pos[bm.off[tid]: bm.off[tid + 1]] if tid is not None else np.zeros(0, dtype=np.int64)
            p_idx = bm.path_postings.get(term, np.zeros(0, dtype=np.int64))
            if b_idx.size:
                wb = math.log(1.0 + (bm.n - int(b_idx.size) + 0.5) / (int(b_idx.size) + 0.5))
                out[b_idx] += bm._bm25f_field_contrib(wb, b_norm[b_idx], 1.0, 1.2, 0.0)
            if p_idx.size:
                sdf = bm.path_src_df[term]
                wp = math.log(1.0 + (bm.n_distinct_sources - sdf + 0.5) / (sdf + 0.5)) * (rsj_scale / src_scale)
                out[p_idx] += bm._bm25f_field_contrib(wp, p_norm[p_idx], 2.0, 1.2, 0.0)
        return out

    def rank_channel(values: np.ndarray, positive_only: bool) -> list[tuple[int, int]]:
        best_by_g: dict[int, int] = {}
        for j in sorted(safe_positions, key=lambda idx: (-float(values[idx]), idx)):
            if positive_only and not (float(values[j]) > 0.0):
                continue
            best_by_g.setdefault(groups[j], j)
        return list(best_by_g.items())

    reps_by_group: dict[int, int] = {}
    facet_scores: list[dict[int, float]] = []
    m = len(texts) - 1
    weights = [1.0] if m == 0 else [0.5] + [0.5 / m] * m
    for i, (text_i, w_i) in enumerate(zip(texts, weights, strict=True)):
        lex = bm25f_ordinary_rsj(text_i)
        dense = state.score_dense(state.center_vector(vecs[i]))
        d_order = rank_channel(dense, False)
        l_order = rank_channel(lex, True)
        if i == 0:
            reps_by_group = dict(d_order)
        d_rank = {g: r for r, (g, _) in enumerate(d_order, start=1)}
        l_rank = {g: r for r, (g, _) in enumerate(l_order, start=1)}
        f_map: dict[int, float] = {}
        for g, rep_pos in reps_by_group.items():
            uid = ids[rep_pos]
            sc = 0.5 * 9.0 / (8.0 + d_rank[g])
            if g in l_rank:
                sc += 0.5 * 9.0 / (8.0 + l_rank[g])
            f_map[uid] = w_i * sc
        facet_scores.append(f_map)

    totals: dict[int, float] = {}
    for u in facet_scores[0]:
        acc = 0.0
        for f in facet_scores:
            acc += f[u]
        totals[u] = acc
    order = sorted(totals, key=lambda u: (-totals[u], u))
    folders = {u: engine_mod._folder_of(state.pointers[u].source_id) for u in order}
    qualified = {
        folders[u]
        for f in facet_scores
        for u in sorted(f, key=lambda uid: (-f[uid], uid))[:k]
    }
    target = min(len(qualified), k, max(2, k // 2))
    selected: list[int] = []
    seen_folders: set[str] = set()
    seen_hashes: set[str] = set()
    counts: Counter[str] = Counter()
    while len(selected) < k:
        reserve = folder_diversity and (k - len(selected) <= max(0, target - len(seen_folders)))
        pick = None
        for u in order:
            ptr = state.pointers[u]
            if ptr.sha256 in seen_hashes or (max_per_source is not None and counts[ptr.source_id] >= max_per_source):
                continue
            if pick is None:
                pick = u
            if not reserve or (folders[u] in qualified and folders[u] not in seen_folders):
                pick = u
                break
        if pick is None:
            break
        ptr = state.pointers[pick]
        selected.append(pick)
        seen_folders.add(folders[pick])
        seen_hashes.add(ptr.sha256)
        counts[ptr.source_id] += 1

    return selected, ["rrf"] * len(selected), [totals[u] for u in selected]


class TestBoundedRrfParityAndGuards(unittest.TestCase):
    def _build_atlas(self) -> Atlas:
        enc = HashingEncoder(dim=64)
        dup_body = b"shared throttle limiter configuration token bucket burst window\n"
        sources = [
            ("alpha/limiter.py", b"def enforce_rate_limit(rps):\n    return token_bucket_check(rps)\n"),
            ("alpha/limiter_copy.py", dup_body),
            ("beta/mirror_copy.py", dup_body),
            ("private_sk-live-secret/secret_mirror.py", dup_body),
            ("beta/scheduler.py", b"class CronScheduler:\n    def dispatch_backoff(self, retry_ms): pass\n"),
            ("gamma/cache.py", b"def evict_lru_cache(entries):\n    return prune_stale_keys(entries)\n"),
            ("gamma/metrics.py", b"def emit_prometheus_histogram(latency_ms):\n    record_p99(latency_ms)\n"),
            ("delta/auth.py", b"def verify_bearer_signature(header, nonce):\n    return hmac_digest_ok\n"),
            ("delta/session.py", b"def rotate_session_cookie(user_id):\n    return issue_cookie(user_id)\n"),
            ("epsilon/storage.py", b"def compact_wal_segment(segment_id):\n    return fsync_manifest(segment_id)\n"),
        ]
        snap = AtlasSnapshot.build_from_sources(sources, enc, tokenizer_version=3)
        return Atlas(snap, enc)

    def test_p1_01_binary_bm25_subclass_one_arg_term_weights_compatibility(self) -> None:
        atlas = self._build_atlas()
        state = atlas.head().payload

        class OneArgSubclass(engine_mod._BinaryBM25):
            def _bm25f_term_weights(self, term: str):  # type: ignore[override]
                return super()._bm25f_term_weights(term)

        bm = OneArgSubclass(state)
        scores = bm.scores_bm25f("enforce_rate_limit token bucket", coord_weight=0.0)
        self.assertGreater(float(scores.max()), 0.0)

    def test_frozen_phase2a0_reference_vectors_and_scalar_oracle_parity(self) -> None:
        atlas = self._build_atlas()
        cases = [
            ("single_facet", "enforce_rate_limit token bucket", None, 6, 2, True),
            ("auto_semicolon_multifacet", "enforce_rate_limit token bucket; evict_lru_cache prune_stale_keys", None, 6, 2, True),
            ("natural_comparison_multifacet", "how does enforce_rate_limit token bucket behave vs compact_wal_segment fsync_manifest", None, 6, 2, True),
            ("explicit_subqueries_dedup", "enforce_rate_limit", ["evict_lru_cache", "evict_lru_cache", "enforce_rate_limit"], 6, 2, True),
            ("empty_lexical_dense_only", "zzzznonexistentterm12345 qqqqabsentword67890", None, 6, 2, True),
            ("folder_diversity_off", "enforce_rate_limit token bucket; evict_lru_cache prune_stale_keys", None, 6, 2, False),
            ("uncapped_sources", "token bucket limiter", None, 8, None, True),
        ]
        for name, q, subs, k, cap, fdiv in cases:
            with self.subTest(case=name):
                res = atlas.orient(
                    q, k=k, evidence_set=True, hybrid_bm25=True, folder_diversity=fdiv,
                    max_per_source=cap, fusion_mode="bounded_rrf", subqueries=subs,
                )
                # P1-03: Compare against frozen immutable Phase 2A.0 A5_plain vectors
                if name in _FROZEN_PHASE2A0_A5_PLAIN:
                    exp_ptrs, exp_roles, exp_scores = _FROZEN_PHASE2A0_A5_PLAIN[name]
                    self.assertEqual([(p.unit_id, p.source_id) for p in res.pointers], exp_ptrs)
                    self.assertEqual(list(res.pointer_roles), exp_roles)
                    self.assertEqual(list(res.pointer_scores), exp_scores)
                # Complementary independent scalar oracle
                ref_ids, ref_roles, ref_scores = _reference_a5_plain(
                    atlas, q, k=k, max_per_source=cap, folder_diversity=fdiv, subqueries=subs,
                )
                self.assertEqual([p.unit_id for p in res.pointers], ref_ids)
                self.assertEqual(list(res.pointer_roles), ref_roles)
                self.assertEqual(list(res.pointer_scores), ref_scores)
                # Custody & SHA dedup invariants
                for p in res.pointers:
                    self.assertNotIn("sk-live", p.source_id)
                shas = [p.sha256 for p in res.pointers]
                self.assertEqual(len(shas), len(set(shas)))

    def test_bounded_rrf_fail_closed_preconditions_engine_cli_mcp(self) -> None:
        atlas = self._build_atlas()
        state = atlas.head().payload
        vecs = atlas.encoder.encode_queries(["enforce_rate_limit"])
        orient_kw = dict(
            n_seeds=8, steps=0, alpha=0.45, frontier_cap=512, edge_budget=16384,
            transport_quota=6, empty_seed_floor=0.05, drop_warn_threshold=0.35, center_multivec=False,
        )
        # Engine orient() fail-closed checks
        for kw in (
            dict(evidence_set=False, hybrid_bm25=True, fusion_mode="bounded_rrf"),
            dict(evidence_set=True, hybrid_bm25=False, fusion_mode="bounded_rrf"),
            dict(evidence_set=True, hybrid_bm25=True, lexical_only=True, fusion_mode="bounded_rrf"),
            dict(evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf", dense_weight=1.0),
            dict(evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf", dense_weight=0.5),
            dict(evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf", dense_weight=0.0),
            dict(evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf", sig_2hop=True),
            dict(evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf", tail_sources=2, csr_tail=True),
        ):
            with self.subTest(engine_kw=kw), self.assertRaises(ValueError):
                atlas.orient("enforce_rate_limit", k=4, **kw)

        # Direct _evidence_once() fail-closed checks (including P1-02 csr_tail=True and dense_weight=1.0)
        for bad_ev in (
            dict(hybrid_bm25=False, lexical_only=False, sig_2hop=False, dense_weight=None, csr_tail=False),
            dict(hybrid_bm25=True, lexical_only=True, sig_2hop=False, dense_weight=None, csr_tail=False),
            dict(hybrid_bm25=True, lexical_only=False, sig_2hop=True, dense_weight=None, csr_tail=False),
            dict(hybrid_bm25=True, lexical_only=False, sig_2hop=False, dense_weight=1.0, csr_tail=False),
            dict(hybrid_bm25=True, lexical_only=False, sig_2hop=False, dense_weight=None, csr_tail=True),
        ):
            with self.subTest(evidence_once=bad_ev), self.assertRaises(ValueError):
                atlas._evidence_once(
                    "enforce_rate_limit", [], vecs, state, k=4, folder_diversity=True,
                    max_per_source=2, residual=True, orient_kw=orient_kw,
                    fusion_mode="bounded_rrf", **bad_ev,
                )

        # CLI conflict rejections (incl. P1-02 repeated --fusion-mode bypass probes)
        with tempfile.TemporaryDirectory() as tmp:
            idx_dir = Path(tmp) / "idx"
            atlas.save(idx_dir)
            bad_cli_argvs = [
                ["orient", "q", "--index", str(idx_dir), "--bounded-rrf", "--tail-lift"],
                ["orient", "q", "--index", str(idx_dir), "--bounded-rrf", "--fusion-mode", "rrf"],
                ["orient", "q", "--index", str(idx_dir), "--bounded-rrf", "--fusion-mode", "tail_lift"],
                ["orient", "q", "--index", str(idx_dir), "--tail-lift", "--fusion-mode", "bounded_rrf"],
                ["orient", "q", "--index", str(idx_dir), "--bounded-rrf", "--fusion-mode", "rrf", "--fusion-mode", "bounded_rrf"],
                ["orient", "q", "--index", str(idx_dir), "--tail-lift", "--fusion-mode", "bounded_rrf", "--fusion-mode", "tail_lift"],
                ["orient", "q", "--index", str(idx_dir), "--bounded-rrf", "--sig-2hop"],
                ["orient", "q", "--index", str(idx_dir), "--fusion-mode", "bounded_rrf"],
                ["orient", "q", "--index", str(idx_dir), "--evidence-set", "--fusion-mode", "bounded_rrf"],
                ["orient", "q", "--index", str(idx_dir), "--bounded-rrf", "--salient"],
            ]
            for argv in bad_cli_argvs:
                with self.subTest(cli_argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    cli.main(argv)

            for ok_argv in (
                ["orient", "enforce_rate_limit", "--index", str(idx_dir), "--encoder", "hashing", "--bounded-rrf", "--json"],
                ["orient", "enforce_rate_limit", "--index", str(idx_dir), "--encoder", "hashing",
                 "--evidence-set", "--hybrid-bm25", "--folder-diversity", "--fusion-mode", "bounded_rrf", "--json"],
            ):
                with self.subTest(ok_cli=ok_argv):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = cli.main(ok_argv)
                    self.assertEqual(rc, 0)
                    ap_res = json.loads(buf.getvalue())
                    self.assertEqual(ap_res["pointer_roles"], ["rrf"] * len(ap_res["pointers"]))

        # MCP OrientServer & CLI fail-closed (incl. P1-02 repeated --fusion-mode) + lane-free "tier0"
        for bad_mcp in (
            dict(evidence_set=False, hybrid_bm25=True, fusion_mode="bounded_rrf"),
            dict(evidence_set=True, hybrid_bm25=False, fusion_mode="bounded_rrf"),
            dict(evidence_set=True, hybrid_bm25=True, lexical_only=True, fusion_mode="bounded_rrf"),
            dict(evidence_set=True, hybrid_bm25=True, sig_2hop=True, fusion_mode="bounded_rrf"),
        ):
            with self.subTest(mcp_bad=bad_mcp), self.assertRaises(ValueError):
                mcp_orient.OrientServer(atlas, **bad_mcp)

        for bad_mcp_cli in (
            ["--index", "unused", "--bounded-rrf", "--fusion-mode", "rrf"],
            ["--index", "unused", "--bounded-rrf", "--fusion-mode", "tail_lift"],
            ["--index", "unused", "--bounded-rrf", "--fusion-mode", "rrf", "--fusion-mode", "bounded_rrf"],
            ["--index", "unused", "--fusion-mode", "rrf", "--fusion-mode", "tail_lift"],
            ["--index", "unused", "--bounded-rrf", "--bm25-only"],
            ["--index", "unused", "--bounded-rrf", "--sig-2hop"],
            ["--index", "unused", "--fusion-mode", "bounded_rrf", "--evidence-set"],
        ):
            with self.subTest(mcp_cli=bad_mcp_cli), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                mcp_orient.main(bad_mcp_cli)

        srv = mcp_orient.OrientServer(
            atlas, default_k=4, max_per_source=2, evidence_set=True, hybrid_bm25=True,
            folder_diversity=True, fusion_mode="bounded_rrf", lean_mcp=True,
        )
        self.assertEqual(srv.backend.name, "tier0_bounded_rrf")
        init_reply = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init_reply["result"]["serverInfo"]["backend"], "tier0")
        list_reply = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        self.assertNotIn("lane, ", list_reply["result"]["tools"][0]["description"])
        call_reply = srv.call_orient({"query": "enforce_rate_limit token bucket", "k": 4})
        wire = json.loads(call_reply["content"][0]["text"])
        self.assertGreater(len(wire["pointers"]), 0)
        for item in wire["pointers"]:
            self.assertNotIn("lane", item)
            self.assertNotIn("latent_only", item)

        legacy_srv = mcp_orient.OrientServer(
            atlas, default_k=4, max_per_source=2, evidence_set=True, hybrid_bm25=True,
            folder_diversity=True, fusion_mode="bounded_rrf", lean_mcp=False,
        )
        legacy_out = legacy_srv.call_orient({"query": "enforce_rate_limit", "k": 4})
        self.assertEqual(legacy_out["structuredContent"]["backend"], "tier0")
        self.assertEqual(
            legacy_out["structuredContent"]["pointer_roles"],
            ["rrf"] * len(legacy_out["structuredContent"]["pointers"]),
        )


class TestImpactApiOpenedAndFollow(unittest.TestCase):
    def _build_multispan_atlas(self) -> tuple[Atlas, dict[str, bytes]]:
        enc = HashingEncoder(dim=64)
        span0 = ("# header section\n" + "alpha_anchor throttle_budget ingress_cap\n" * 18).encode("utf-8")
        span1 = ("# tail section\n" + "secondary_unread_handler alpha_anchor fallback_drain_queue\n" * 18).encode("utf-8")
        multi_bytes = span0 + span1
        sources = [
            ("svc/multi.py", multi_bytes),
            ("svc/neighbor.py", b"def follow_bridge_consumer():\n    return throttle_budget_downstream_sync(ingress_cap)\n"),
            ("svc/unrelated.py", b"def render_svg_chart(points):\n    return polyline_coords(points)\n"),
            ("ops/alert.py", b"def trigger_pager_alert(queue_depth):\n    return notify_oncall(queue_depth)\n"),
            ("private_sk-live-abc/hidden.py", b"alpha_anchor secret_material_do_not_expose\n"),
        ]
        snap = AtlasSnapshot.build_from_sources(sources, enc, max_bytes=450, tokenizer_version=3)
        return Atlas(snap, enc), dict(sources)

    def test_orient_signature_has_minimal_impact_params_and_no_edited_sources(self) -> None:
        params = set(inspect.signature(Atlas.orient).parameters.keys())
        self.assertTrue({"opened", "follow_id", "delta_record", "delta_binding"} <= params)
        self.assertNotIn("edited_sources", params)

    def test_opened_receipt_custody_and_p1_08_scrubbed_unsafe_errors(self) -> None:
        atlas, _ = self._build_multispan_atlas()
        res = atlas.orient(
            "alpha_anchor throttle_budget", k=4, evidence_set=True, hybrid_bm25=True,
            fusion_mode="bounded_rrf", max_per_source=2,
        )
        p0 = res.pointers[0]
        good_dict = {
            "source_id": p0.source_id, "byte_start": p0.byte_start, "byte_end": p0.byte_end,
            "sha256": p0.sha256, "epoch_id": p0.epoch_id, "data_version": p0.data_version,
        }
        good_tuple = (p0.source_id, p0.byte_start, p0.byte_end, p0.sha256, p0.epoch_id, p0.data_version)

        for ok_receipt in (p0, good_dict, good_tuple):
            out = atlas.orient(
                "alpha_anchor throttle_budget", k=4, evidence_set=True, hybrid_bm25=True,
                fusion_mode="bounded_rrf", opened=[ok_receipt],
            )
            self.assertNotIn(p0.unit_id, {p.unit_id for p in out.pointers})

        state = atlas.head().payload
        secret_uid = next(
            int(u) for u in state.active_ids if "sk-live" in state.pointers[int(u)].source_id
        )
        sp = state.pointers[secret_uid]
        # P1-08: Rejecting an unsafe receipt must NOT leak the secret path in exception text
        with self.assertRaises(ValueError) as ctx:
            atlas.orient(
                "alpha_anchor", k=4, evidence_set=True, hybrid_bm25=True,
                fusion_mode="bounded_rrf", opened=[sp],
            )
        self.assertNotIn("sk-live", str(ctx.exception))
        self.assertNotIn("hidden.py", str(ctx.exception))

        for bad in (
            "svc/multi.py",
            ["svc/multi.py"],
            [(p0.source_id, p0.byte_start, p0.byte_end)],
            [{k: v for k, v in good_dict.items() if k != "epoch_id"}],
            [{**good_dict, "epoch_id": p0.epoch_id + 1}],
            [{**good_dict, "data_version": p0.data_version + 1}],
            [{**good_dict, "source_id": "svc/nonexistent.py"}],
            [{**good_dict, "byte_end": p0.byte_end - 1}],
            [{**good_dict, "sha256": "0" * 64}],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                atlas.orient(
                    "alpha_anchor", k=4, evidence_set=True, hybrid_bm25=True,
                    fusion_mode="bounded_rrf", opened=bad,
                )

        # P1-08: follow_id mapping / Pointer with mismatched epoch_id, data_version, OR extra pointer fields
        # (Astra R2 counterexamples: unit_id=-999/999, source_version=False/"wrong", line_start="x") fail closed!
        for bad_follow in (
            {**good_dict, "epoch_id": 9999},
            {**good_dict, "data_version": 9999},
            {"sha256": p0.sha256, "unit_id": -999, "source_version": False, "line_start": "x"},
            {"sha256": p0.sha256, "unit_id": p0.unit_id + 1},
            {"sha256": p0.sha256, "unit_id": None},
            {"sha256": p0.sha256, "unit_id": False},
            {"sha256": p0.sha256, "source_version": "wrong"},
            {"sha256": p0.sha256, "line_start": p0.line_start + 100},
            {"sha256": p0.sha256, "line_end": True},
            dataclasses.replace(p0, epoch_id=9999),
            dataclasses.replace(p0, data_version=9999),
            dataclasses.replace(p0, unit_id=999, source_version="wrong"),
            dataclasses.replace(p0, unit_id=False),
            dataclasses.replace(p0, line_start=True),
            (p0.source_id, p0.byte_start, p0.byte_end, p0.sha256, 9999, p0.data_version),
        ):
            with self.subTest(bad_follow=bad_follow), self.assertRaises(ValueError):
                atlas.orient(
                    "alpha_anchor", k=4, evidence_set=True, hybrid_bm25=True,
                    fusion_mode="bounded_rrf", opened=[p0], follow_id=bad_follow,
                )

        # Legitimate Pointer and full Pointer.to_dict() still succeed as follow_id!
        for ok_follow in (p0, p0.to_dict()):
            res_ok = atlas.orient(
                "alpha_anchor", k=3, evidence_set=True, hybrid_bm25=True,
                fusion_mode="bounded_rrf", opened=[p0], follow_id=ok_follow,
            )
            self.assertNotIn(p0.unit_id, {p.unit_id for p in res_ok.pointers})

        atlas.maintain(withdraw_sources=["ops/alert.py"])
        with self.assertRaises(ValueError):
            atlas.orient(
                "alpha_anchor", k=4, evidence_set=True, hybrid_bm25=True,
                fusion_mode="bounded_rrf", opened=[good_dict],
            )

    def test_p1_04_universal_suppression_and_refill_across_all_routes(self) -> None:
        enc = HashingEncoder(dim=64)
        dup_body = b"shared_dup_anchor common_token_beta\n"
        sources = [
            ("alpha/dup_a.py", dup_body),
            ("zeta/dup_z.py", dup_body),  # reverse-lexicographic canonical copy in RRF!
            ("beta/bridge_seed.py", b"seed_query_term shared_rare_bridge_tok\n"),
            ("gamma/bridge_target.py", b"shared_rare_bridge_tok secondary_hop2_payload\n"),
            ("delta/other_one.py", b"shared_dup_anchor extra_fallback_one\n"),
            ("epsilon/other_two.py", b"seed_query_term extra_fallback_two\n"),
        ]
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc, tokenizer_version=3), enc)
        state = atlas.head().payload
        by_src = {state.pointers[int(u)].source_id: state.pointers[int(u)] for u in state.active_ids}

        # 1. Evidence RRF + sig_2hop: opening hop-2 target must NEVER allow it back through Hop-2!
        target_ptr = by_src["gamma/bridge_target.py"]
        res_h2 = atlas.orient(
            "seed_query_term", k=4, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
            hop2_quota=2, fusion_mode="rrf", empty_seed_floor=0.0, opened=[target_ptr],
        )
        self.assertNotIn(target_ptr.unit_id, {p.unit_id for p in res_h2.pointers})

        # 2. Non-evidence signature route (k=1, hop2_quota=0): opening top-1 refills with next eligible unit!
        sig_base = atlas.orient("seed_query_term", k=1, sig_2hop=True, hop2_quota=0, empty_seed_floor=0.0)
        self.assertEqual(len(sig_base.pointers), 1)
        sig_sup = atlas.orient(
            "seed_query_term", k=1, sig_2hop=True, hop2_quota=0, empty_seed_floor=0.0,
            opened=[sig_base.pointers[0]],
        )
        self.assertEqual(len(sig_sup.pointers), 1)
        self.assertNotEqual(sig_sup.pointers[0].unit_id, sig_base.pointers[0].unit_id)

        # 3. Lexical-only RRF: opening canonical duplicate (`zeta/dup_z.py`) substitutes unread alias (`alpha/dup_a.py`)!
        lex_sup = atlas.orient(
            "common_token_beta", k=2, evidence_set=True, lexical_only=True, fusion_mode="rrf",
            opened=[by_src["zeta/dup_z.py"]],
        )
        got_srcs = [p.source_id for p in lex_sup.pointers]
        self.assertNotIn("zeta/dup_z.py", got_srcs)
        self.assertIn("alpha/dup_a.py", got_srcs)

        # 4. P1-04 R2: _fuse_hybrid BM25 pre-truncation eligibility (41 matching docs, 40 opened, k=1 -> returns 41st!)
        many_sources = [(f"pool/doc_{i:02d}.txt", f"common_pool_token item_{i:02d}\n".encode()) for i in range(41)]
        many_atlas = Atlas(AtlasSnapshot.build_from_sources(many_sources, enc, tokenizer_version=3), enc)
        many_state = many_atlas.head().payload
        all_ptrs = [many_state.pointers[int(u)] for u in many_state.active_ids]
        res_41 = many_atlas.orient(
            "common_pool_token", k=1, hybrid_bm25=True, empty_seed_floor=99.0, opened=all_ptrs[:40],
        )
        self.assertEqual(len(res_41.pointers), 1)
        self.assertEqual(res_41.pointers[0].unit_id, all_ptrs[40].unit_id)

        # 5. P1-04 R2: fully opened source must NEVER appear in candidate_tail (evidence RRF and tail_lift)!
        parity_atlas = TestBoundedRrfParityAndGuards()._build_atlas()
        p_state = parity_atlas.head().payload
        limiter_ptr = next(
            p_state.pointers[int(u)] for u in p_state.active_ids
            if p_state.pointers[int(u)].source_id == "alpha/limiter.py"
        )
        for mode in ("rrf", "tail_lift"):
            for use_csr in (False, True):
                with self.subTest(tail_mode=mode, csr_tail=use_csr):
                    out_tail = parity_atlas.orient(
                        "enforce_rate_limit token bucket", k=2, evidence_set=True, hybrid_bm25=True,
                        fusion_mode=mode, tail_sources=6, csr_tail=use_csr, opened=[limiter_ptr],
                    )
                    self.assertNotIn("alpha/limiter.py", [p.source_id for p in out_tail.pointers])
                    self.assertNotIn("alpha/limiter.py", list(out_tail.candidate_tail))

        # 6. P1-06 R2: follow promotion displacing Hop-2 pointers reconciles funnel.hop2_added and prose
        # across BOTH evidence and non-evidence sig_2hop routes!
        for k_val in (3, 4, 5, 6):
            with self.subTest(p1_06_r2_evidence_k=k_val):
                res_before = parity_atlas.orient(
                    "token bucket", k=k_val, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
                    fusion_mode="rrf", opened=[limiter_ptr],
                )
                self.assertGreaterEqual(res_before.funnel.hop2_added or 0, 1)
                res_fh = parity_atlas.orient(
                    "token bucket", k=k_val, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
                    fusion_mode="rrf", opened=[limiter_ptr], follow_id=limiter_ptr.sha256,
                )
                actual_hop2 = sum(r == "hop2" for r in res_fh.pointer_roles)
                self.assertEqual(actual_hop2, 0)
                self.assertEqual(res_fh.funnel.hop2_added, 0)
                self.assertIn("added 0 new hop-2 span(s)", res_fh.orientation_text)
        for k_val in (3, 4):
            with self.subTest(p1_06_r2_nonevidence_k=k_val):
                res_ne_before = parity_atlas.orient(
                    "token bucket", k=k_val, sig_2hop=True, hop2_quota=1, empty_seed_floor=0.0,
                    opened=[limiter_ptr],
                )
                self.assertGreaterEqual(res_ne_before.funnel.hop2_added or 0, 1)
                res_ne_after = parity_atlas.orient(
                    "token bucket", k=k_val, sig_2hop=True, hop2_quota=1, empty_seed_floor=0.0,
                    opened=[limiter_ptr], follow_id=limiter_ptr.sha256,
                )
                self.assertEqual(sum(r == "hop2" for r in res_ne_after.pointer_roles), 0)
                self.assertEqual(res_ne_after.funnel.hop2_added, 0)
                self.assertIn("0 hop-2", res_ne_after.orientation_text)

    def test_span_level_suppression_preserves_unread_spans_of_same_source(self) -> None:
        atlas, _ = self._build_multispan_atlas()
        state = atlas.head().payload
        multi_ptrs = sorted(
            [state.pointers[int(u)] for u in state.active_ids if state.pointers[int(u)].source_id == "svc/multi.py"],
            key=lambda p: p.byte_start,
        )
        self.assertGreaterEqual(len(multi_ptrs), 2)
        first_span = multi_ptrs[0]
        unread_ids = {p.unit_id for p in multi_ptrs[1:]}

        for kw in (
            dict(evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf", max_per_source=2),
            dict(evidence_set=False, max_per_source=2, empty_seed_floor=0.0),
        ):
            with self.subTest(route=kw):
                out = atlas.orient("alpha_anchor secondary_unread_handler", k=3, opened=[first_span], **kw)
                got_ids = {p.unit_id for p in out.pointers}
                self.assertNotIn(first_span.unit_id, got_ids)
                self.assertTrue(got_ids & unread_ids)
                self.assertLessEqual(len(out.pointers), 3)

    def test_p1_05_p1_06_p1_07_follow_dense_blind_consistent_facts_and_bounded_whole_source(self) -> None:
        enc = HashingEncoder(dim=64)
        big_file = "".join(f"chunk_{i} alpha_anchor_big shared_sig_bridge_tok payload_{i}\n" * 10 for i in range(6)).encode("utf-8")
        sources = [
            ("src/big_multi.py", big_file),
            ("src/neighbor_a.py", b"shared_sig_bridge_tok alpha_anchor_big downstream_one\n"),
            ("src/neighbor_b.py", b"shared_sig_bridge_tok downstream_two_unique\n"),
            ("src/other.py", b"completely unrelated widget layout padding\n"),
        ]
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc, max_bytes=350, tokenizer_version=3), enc)
        state = atlas.head().payload
        big_units = [state.pointers[int(u)] for u in state.active_ids if state.pointers[int(u)].source_id == "src/big_multi.py"]
        self.assertGreaterEqual(len(big_units), 5)
        whole_receipt = {
            "source_id": "src/big_multi.py",
            "byte_start": 0,
            "byte_end": len(big_file),
            "sha256": hashlib.sha256(big_file).hexdigest(),
            "epoch_id": state.epoch_id,
            "data_version": state.data_version,
        }

        # P1-05: Dense-blind tail_lift (dense_weight=0.0) and lexical_only with follow_id NEVER touch score_dense!
        for kw in (
            dict(evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift", dense_weight=0.0),
            dict(evidence_set=True, lexical_only=True, fusion_mode="rrf"),
        ):
            with self.subTest(dense_blind_kw=kw):
                with mock.patch.object(
                    type(state), "score_dense", side_effect=AssertionError("dense_blind called score_dense!"),
                ):
                    res = atlas.orient(
                        "unrelated query", k=2, opened=[big_units[0]], follow_id=big_units[0].sha256, **kw,
                    )
                self.assertLessEqual(len(res.pointers), 2)
                self.assertNotIn(big_units[0].unit_id, {p.unit_id for p in res.pointers})

        # P1-06: Follow promotion at k=1 rebuilds orientation_text, roles, lanes, signatures consistently!
        for mode in ("rrf", "tail_lift"):
            with self.subTest(p1_06_mode=mode):
                res_k1 = atlas.orient(
                    "completely unrelated widget layout", k=1, evidence_set=True, hybrid_bm25=True,
                    fusion_mode=mode, opened=[big_units[0]], follow_id=big_units[0].sha256,
                )
                self.assertEqual(len(res_k1.pointers), 1)
                self.assertEqual(res_k1.pointer_roles, ("follow",))
                self.assertEqual(res_k1.pointer_lanes, ("hop2",))
                self.assertIn(res_k1.pointers[0].source_id, res_k1.orientation_text)
                self.assertNotIn("src/other.py", res_k1.orientation_text)

        # P1-07: Whole-source follow on a >= 5-unit file performs at most 1 follow dense scan (<= 2 total)!
        orig_score_dense = type(state).score_dense
        call_count = 0

        def counting_score_dense(st_self, *a, **kw):
            nonlocal call_count
            call_count += 1
            return orig_score_dense(st_self, *a, **kw)

        with mock.patch.object(type(state), "score_dense", autospec=True, side_effect=counting_score_dense):
            res_whole = atlas.orient(
                "unrelated query", k=1, evidence_set=True, hybrid_bm25=True,
                fusion_mode="bounded_rrf", opened=[whole_receipt], follow_id=whole_receipt["sha256"],
            )
        self.assertLessEqual(call_count, 2, f"whole-source follow did {call_count} dense scans (unbounded)")
        self.assertEqual(len(res_whole.pointers), 1)
        self.assertNotEqual(res_whole.pointers[0].source_id, "src/big_multi.py")

        # P1-08: Whole-source receipt follow_id with span-level fields omitted or explicitly None succeeds;
        # supplying a concrete unit_id on a whole-source receipt fails closed!
        whole_follow_none = {**whole_receipt, "unit_id": None, "line_start": None, "line_end": None}
        res_whole_none = atlas.orient(
            "unrelated query", k=1, evidence_set=True, hybrid_bm25=True,
            fusion_mode="bounded_rrf", opened=[whole_receipt], follow_id=whole_follow_none,
        )
        self.assertEqual(len(res_whole_none.pointers), 1)
        self.assertNotEqual(res_whole_none.pointers[0].source_id, "src/big_multi.py")
        with self.assertRaises(ValueError):
            atlas.orient(
                "unrelated query", k=1, evidence_set=True, hybrid_bm25=True,
                fusion_mode="bounded_rrf", opened=[whole_receipt],
                follow_id={**whole_receipt, "unit_id": big_units[0].unit_id},
            )

    def test_explicit_follow_id_uniqueness_and_zero_persistent_state(self) -> None:
        enc = HashingEncoder(dim=64)
        dup_text = b"shared_seed_anchor bridge_token_alpha\n"
        sources = [
            ("a/seed_one.py", dup_text),
            ("b/seed_two.py", dup_text),
            ("c/bridge_target.py", b"bridge_token_alpha unique_downstream_mechanism_xyz\n"),
            ("d/noise1.py", b"completely unrelated widget layout padding one\n"),
            ("e/noise2.py", b"completely unrelated widget layout padding two\n"),
            ("f/noise3.py", b"completely unrelated widget layout padding three\n"),
        ]
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc, tokenizer_version=3), enc)
        state = atlas.head().payload
        by_src = {state.pointers[int(u)].source_id: state.pointers[int(u)] for u in state.active_ids}
        p_one, p_two = by_src["a/seed_one.py"], by_src["b/seed_two.py"]
        self.assertEqual(p_one.sha256, p_two.sha256)

        with self.assertRaises(ValueError):
            atlas.orient("shared_seed_anchor", k=3, evidence_set=True, hybrid_bm25=True,
                         fusion_mode="bounded_rrf", follow_id=p_one.sha256)
        with self.assertRaises(ValueError):
            atlas.orient("shared_seed_anchor", k=3, evidence_set=True, hybrid_bm25=True,
                         fusion_mode="bounded_rrf", opened=[p_one], follow_id="0" * 64)
        with self.assertRaises(ValueError):
            atlas.orient("shared_seed_anchor", k=3, evidence_set=True, hybrid_bm25=True,
                         fusion_mode="bounded_rrf", opened=[p_one, p_two], follow_id=p_one.sha256)

        res_follow = atlas.orient(
            "unrelated query phrase", k=2, evidence_set=True, hybrid_bm25=True,
            fusion_mode="bounded_rrf", opened=[p_one, p_two],
            follow_id=(p_one.source_id, p_one.byte_start, p_one.byte_end),
        )
        self.assertLessEqual(len(res_follow.pointers), 2)
        self.assertIn("c/bridge_target.py", [p.source_id for p in res_follow.pointers])
        self.assertNotIn(p_one.unit_id, {p.unit_id for p in res_follow.pointers})
        self.assertNotIn(p_two.unit_id, {p.unit_id for p in res_follow.pointers})

        base1 = atlas.orient("unrelated query phrase", k=2, evidence_set=True, hybrid_bm25=True,
                             fusion_mode="bounded_rrf")
        base2 = atlas.orient("unrelated query phrase", k=2, evidence_set=True, hybrid_bm25=True,
                             fusion_mode="bounded_rrf")
        self.assertEqual([p.unit_id for p in base1.pointers], [p.unit_id for p in base2.pointers])
        self.assertEqual(base1.pointer_scores, base2.pointer_scores)


class TestWave1cAdapterArm4IsolationAndJudge(unittest.TestCase):
    def test_p1_10_golden_fixture_strict_ranges_nulls_dups_and_gold_custody(self) -> None:
        rec_path = GOLDEN_DIR / "source_delta_record.v1.json"
        gold_path = GOLDEN_DIR / "source_delta_gold.v1.json"
        rec = load_source_delta_record(
            rec_path,
            expected_snapshot_id="golden_fixture_v1",
            expected_commit_before="synth_before_0001",
            expected_commit_after="synth_after_0002",
        )
        gold = load_source_delta_gold(gold_path, expected_record_id=rec["record_id"])
        self.assertEqual(rec["record_id"], "golden_synth_rl_cap_001")
        self.assertEqual(gold["record_id"], rec["record_id"])

        # Valid Batch 62 extensions pass
        ext = copy.deepcopy(rec)
        ext["exact_triggers"][0]["candidate_span_refs"] = [
            {"doc_id": "doc_a", "span_id": "s1", "order_idx": 0},
        ]
        ext["artifacts"][0]["source_origin"] = "post_edit_source"
        self.assertEqual(validate_source_delta_record(ext)["artifacts"][0]["source_origin"], "post_edit_source")

        # P1-10: Exact Astra counterexamples & strict validation rejections
        bad_mutations = [
            lambda r: r["exact_triggers"][0].pop("extractor_version"),
            lambda r: r["exact_triggers"][0].__setitem__("extractor_version", "   "),
            lambda r: r["artifacts"][0].__setitem__("text_sha256", "0" * 64),
            lambda r: r["delta_ops"][0].__setitem__("byte_range", [999, 1019]),  # Astra P1-10 counterexample!
            lambda r: r["delta_ops"][0].__setitem__("byte_range", [5, 2]),
            lambda r: r["delta_ops"][0].__setitem__("old_text", ""),  # replace with empty old_text
            lambda r: r["exact_triggers"][0].__setitem__("candidate_span_refs", None),  # explicit null!
            lambda r: r["artifacts"][0].__setitem__("source_origin", None),  # explicit null!
            lambda r: r["delta_ops"][0].__setitem__("mutation_kind", None),  # explicit null!
            lambda r: r.__setitem__("exact_triggers", None),  # explicit null!
            lambda r: r["observed_provenance"][0].__setitem__("evidence_level", "guessed"),
            lambda r: r.__setitem__("must_refresh", True),  # judge leak
            lambda r: r["artifacts"][0].update({
                "text": "token = sk-live-1234567890abcdefghijklmnop",
                "text_sha256": hashlib.sha256(b"token = sk-live-1234567890abcdefghijklmnop").hexdigest(),
            }),
        ]
        for idx, mutate in enumerate(bad_mutations):
            broken = copy.deepcopy(rec)
            mutate(broken)
            with self.subTest(mutation=idx), self.assertRaises(ValueError):
                validate_source_delta_record(broken)

        # P1-10 R2: Strict deletion validation (Astra counterexamples A & B + post-edit pre_edit_texts contract)
        del_overlong = copy.deepcopy(rec)
        del_overlong["delta_ops"][0].update(
            op="delete", mutation_kind="delete", old_text="word " * 200, new_text="",
            char_range=[0, 1000], byte_range=[0, 1000],
        )
        with self.assertRaises(ValueError):
            validate_source_delta_record(del_overlong)

        del_utf8 = copy.deepcopy(rec)
        del_utf8["artifacts"][0].update(
            text="éx", text_sha256=hashlib.sha256("éx".encode("utf-8")).hexdigest(),
        )
        del_utf8["delta_ops"][0].update(
            op="delete", mutation_kind="delete", old_text="a", new_text="",
            char_range=[0, 1], byte_range=[0, 1],
        )
        with self.assertRaises(ValueError):
            validate_source_delta_record(del_utf8)

        # P1-10 R3: Origin-free deletion MUST fail closed even when pre_edit_texts is supplied!
        del_utf8_origin_free = copy.deepcopy(rec)
        del_utf8_origin_free["artifacts"][0].pop("source_origin", None)
        del_utf8_origin_free["artifacts"][0].update(
            text="éx", text_sha256=hashlib.sha256("éx".encode("utf-8")).hexdigest(),
        )
        del_utf8_origin_free["delta_ops"][0].update(
            op="delete", mutation_kind="delete", old_text="a", new_text="",
            char_range=[1, 2], byte_range=[2, 3],
        )
        with self.assertRaises(ValueError):
            validate_source_delta_record(del_utf8_origin_free, pre_edit_texts={("doc_src", "s0"): "éax"})

        # Post-edit deletion without trusted pre_edit_texts fails closed; with matching pre_edit_texts passes!
        del_post = copy.deepcopy(rec)
        pre_str = "RATE_LIMIT_RPS = 120\nKEEP_LINE = 1"
        post_str = "KEEP_LINE = 1"
        del_post["artifacts"][0].update(
            text=post_str,
            text_sha256=hashlib.sha256(post_str.encode("utf-8")).hexdigest(),
            source_origin="post_edit_source",
        )
        del_post["delta_ops"][0].update(
            op="delete", mutation_kind="delete", old_text="RATE_LIMIT_RPS = 120\n", new_text="",
            char_range=[0, 21], byte_range=[0, 21],
        )
        with self.assertRaises(ValueError):
            validate_source_delta_record(del_post)
        with self.assertRaises(ValueError):
            validate_source_delta_record(del_post, pre_edit_texts={("doc_src", "s0"): "WRONG_PRE_TEXT"})
        self.assertEqual(
            validate_source_delta_record(del_post, pre_edit_texts={("doc_src", "s0"): pre_str})["record_id"],
            rec["record_id"],
        )

        # Valid pre-edit deletion (origin absent or published_pre_edit) passes verbatim check!
        del_pre = copy.deepcopy(rec)
        del_pre["artifacts"][0].update(
            text=pre_str, text_sha256=hashlib.sha256(pre_str.encode("utf-8")).hexdigest(),
        )
        del_pre["delta_ops"][0].update(
            op="delete", mutation_kind="delete", old_text="RATE_LIMIT_RPS = 120\n", new_text="",
            char_range=[0, 21], byte_range=[0, 21],
        )
        self.assertEqual(validate_source_delta_record(del_pre)["record_id"], rec["record_id"])

        # P1-10: Gold validator v3 path & rationale custody + explicit null rejection
        bad_gold_mutations = [
            lambda g: g["spans"][0].__setitem__("doc_id", "private_sk-live-secret/a.py"),
            lambda g: g["spans"][0].__setitem__("rationale", "leaked sk-live-1234567890abcdefghijklmnop"),
            lambda g: g["spans"][0].__setitem__("structural_category", None),
            lambda g: g["spans"][0].__setitem__("rationale", None),
        ]
        for idx, mutate in enumerate(bad_gold_mutations):
            broken_g = copy.deepcopy(gold)
            mutate(broken_g)
            with self.subTest(gold_mutation=idx), self.assertRaises(ValueError):
                validate_source_delta_gold(broken_g, expected_record_id=rec["record_id"])

        # P1-10: Reject UTF-8 BOM and duplicate JSON object keys
        with tempfile.TemporaryDirectory() as tmp:
            bom_file = Path(tmp) / "bom.json"
            bom_file.write_bytes(b"\xef\xbb\xbf" + rec_path.read_bytes())
            with self.assertRaises(ValueError):
                load_source_delta_record(bom_file)

            dup_file = Path(tmp) / "dup.json"
            dup_file.write_text('{"schema": "a", "schema": "b"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_source_delta_record(dup_file)

    def test_p1_09_trusted_bindings_and_arm4_trigger_mutation_invariance(self) -> None:
        rec = load_source_delta_record(GOLDEN_DIR / "source_delta_record.v1.json")
        enc = HashingEncoder(dim=64)
        sources = [(art["doc_id"], art["text"].encode("utf-8")) for art in rec["artifacts"]]
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc, tokenizer_version=3), enc)
        unrelated_atlas = Atlas(AtlasSnapshot.build_from_sources([("other.txt", b"unrelated corpus\n")], enc, tokenizer_version=3), enc)
        binding = make_delta_binding(
            atlas,
            corpus_snapshot_id=rec["corpus_snapshot_id"],
            source_commit_before=rec["source_commit_before"],
            source_commit_after=rec["source_commit_after"],
        )
        unrelated_binding = make_delta_binding(
            unrelated_atlas,
            corpus_snapshot_id=rec["corpus_snapshot_id"],
            source_commit_before=rec["source_commit_before"],
            source_commit_after=rec["source_commit_after"],
        )

        # P1-09: Missing, wrong-pin, or mismatched snapshot/commit bindings MUST fail closed BEFORE encoding!
        with mock.patch.object(atlas.encoder, "encode_queries", side_effect=AssertionError("encoded before binding check")):
            with self.assertRaises(ValueError):
                atlas.orient("q", k=4, evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf", delta_record=rec)
            with self.assertRaises(ValueError):
                atlas.orient(
                    "q", k=4, evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf",
                    delta_record=rec, delta_binding=unrelated_binding,
                )
            with self.assertRaises(ValueError):
                atlas.orient(
                    "q", k=4, evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf",
                    delta_record=rec, delta_binding={**binding, "corpus_snapshot_id": "wrong_snap"},
                )
            with self.assertRaises(ValueError):
                atlas.orient(
                    "q", k=4, evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf",
                    delta_record=rec, delta_binding={**binding, "source_commit_after": "wrong_commit"},
                )

        # Isolated Arm-4 rejects non-empty exact_triggers and opened/follow_id fail-closed
        with self.assertRaises(ValueError):
            validate_arm4_isolated_record(rec)
        with self.assertRaises(ValueError):
            atlas.orient(
                "ingress throughput impact", k=4, evidence_set=True, hybrid_bm25=True,
                fusion_mode="bounded_rrf", delta_record=rec, delta_binding=binding, arm4_isolated=True,
            )
        stripped = strip_arm4_triggers(rec)
        first_ptr = atlas.head().payload.pointers[int(atlas.head().payload.active_ids[0])]
        with self.assertRaises(ValueError):
            atlas.orient(
                "ingress throughput impact", k=4, evidence_set=True, hybrid_bm25=True,
                fusion_mode="bounded_rrf", delta_record=stripped, delta_binding=binding,
                arm4_isolated=True, opened=[first_ptr],
            )

        # Arbitrary exact_triggers + observed_provenance mutation -> BIT-IDENTICAL Arm-4 deterministic outputs
        mutated = copy.deepcopy(rec)
        mutated["exact_triggers"] = [
            {
                "trigger_id": "trig_mutated_99",
                "extractor_version": "mutated_v9",
                "trigger_kind": "config_key",
                "symbol_or_key": "COMPLETELY_DIFFERENT_SYMBOL",
                "candidate_doc_ids": ["doc_d", "doc_hist"],
                "query_terms": ["pager", "runbook", "burst", "queue", "7200"],
            }
        ]
        mutated["observed_provenance"] = [
            {"from_doc_id": "doc_src", "to_doc_id": "doc_d", "evidence_level": "discriminated"}
        ]
        empty_trig = copy.deepcopy(rec)
        empty_trig["exact_triggers"] = []

        r_orig = orient_arm4_isolated(
            atlas, "ingress ceiling change", rec, delta_binding=binding, k=4,
            evidence_set=True, hybrid_bm25=True, folder_diversity=True, fusion_mode="bounded_rrf",
        )
        r_mut = orient_arm4_isolated(
            atlas, "ingress ceiling change", mutated, delta_binding=binding, k=4,
            evidence_set=True, hybrid_bm25=True, folder_diversity=True, fusion_mode="bounded_rrf",
        )
        r_empty = orient_arm4_isolated(
            atlas, "ingress ceiling change", empty_trig, delta_binding=binding, k=4,
            evidence_set=True, hybrid_bm25=True, folder_diversity=True, fusion_mode="bounded_rrf",
        )
        for other in (r_mut, r_empty):
            self.assertEqual([p.to_dict() for p in r_orig.pointers], [p.to_dict() for p in other.pointers])
            self.assertEqual(r_orig.pointer_scores, other.pointer_scores)
            self.assertEqual(r_orig.pointer_roles, other.pointer_roles)
            self.assertEqual(r_orig.orientation_text, other.orientation_text)

    def test_p1_11_metadata_independent_offline_judge_partitions_na_and_collateral(self) -> None:
        rec = load_source_delta_record(GOLDEN_DIR / "source_delta_record.v1.json")
        gold = load_source_delta_gold(GOLDEN_DIR / "source_delta_gold.v1.json", expected_record_id=rec["record_id"])
        d_set = extract_D_from_record(rec)
        r_set = extract_R_from_record(rec)
        edited = extract_edited_from_record(rec)
        self.assertEqual(edited, [("doc_src", "s0")])

        # Fail-closed if edited_spans omitted when exclude_edited_source=True or record_id mismatched
        with self.assertRaises(ValueError):
            evaluate_wave1c_partitions(gold, expected_record_id=rec["record_id"], D=d_set, R=r_set, P=["doc_a", "doc_c"])
        with self.assertRaises(ValueError):
            evaluate_wave1c_partitions(gold, expected_record_id="wrong_id", D=d_set, R=r_set, P=["doc_a"], edited_spans=edited)

        ev = evaluate_wave1c_partitions(
            gold, expected_record_id=rec["record_id"], D=d_set, R=r_set, P=["doc_a", "doc_c"], edited_spans=edited,
        )
        self.assertEqual(ev["G1"], [("doc_a", "s1")])
        self.assertEqual(ev["G2"], [("doc_b", "s2")])
        self.assertEqual(ev["G3"], [("doc_c", "s3")])
        self.assertEqual(ev["G4"], [("doc_d", "s4")])
        self.assertEqual(ev["delta_recall_numerator"], 1)
        self.assertEqual(ev["delta_recall_denominator"], 2)
        self.assertEqual(ev["delta_recall_beyond_D"], 0.5)
        self.assertEqual(ev["collateral_false_invalidation_rate"], 0.0)

        # P1-11: Removing optional structural_category from EVERY span yields 100% IDENTICAL evaluation!
        gold_no_cat = copy.deepcopy(gold)
        for sp in gold_no_cat["spans"]:
            sp.pop("structural_category", None)
        ev_no_cat = evaluate_wave1c_partitions(
            gold_no_cat, expected_record_id=rec["record_id"], D=d_set, R=r_set, P=["doc_a", "doc_c"], edited_spans=edited,
        )
        self.assertEqual(ev, ev_no_cat)

        # Empty denominator -> "N/A"
        ev_na = evaluate_wave1c_partitions(
            gold, expected_record_id=rec["record_id"], D=["doc_a", "doc_b", "doc_c", "doc_d"],
            R=r_set, P=["doc_c"], edited_spans=edited,
        )
        self.assertEqual(ev_na["delta_recall_numerator"], 0)
        self.assertEqual(ev_na["delta_recall_denominator"], 0)
        self.assertEqual(ev_na["delta_recall_beyond_D"], "N/A")

        # Collateral false invalidation
        ev_col = evaluate_wave1c_partitions(
            gold, expected_record_id=rec["record_id"], D=d_set, R=r_set, P=["doc_c", "doc_hist"], edited_spans=edited,
        )
        self.assertEqual(ev_col["collateral_false_invalidations"], [("doc_hist", "s5")])
        self.assertEqual(ev_col["collateral_false_invalidation_numerator"], 1)
        self.assertEqual(ev_col["collateral_false_invalidation_denominator"], 1)
        self.assertEqual(ev_col["collateral_false_invalidation_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
