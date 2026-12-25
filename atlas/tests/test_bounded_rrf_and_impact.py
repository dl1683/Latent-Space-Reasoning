"""Minimum practical verification for Deliverable B (including all independent-review Tier-1 R1 regressions):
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
import os
from pathlib import Path
import sys
import threading
import time
import tempfile
import unittest
from unittest import mock

import numpy as np

from atlas import cli, engine as engine_mod, mcp_orient, wave1c as wave1c_mod
from atlas.embed import HashingEncoder
from atlas.engine import Atlas
from atlas.snapshot import AtlasSnapshot
from atlas.wave1c import (
    build_delta_impact_query,
    orient_wave1c_with_provenance,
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

# The cross-repo contract's golden fixture lives in a sibling directory beside this repository; set
# ATLAS_WAVE1C_GOLDEN_DIR to point elsewhere. Tests that need it skip only when it is absent.
GOLDEN_DIR = Path(os.environ.get("ATLAS_WAVE1C_GOLDEN_DIR") or (
    Path(__file__).resolve().parents[3] / "_agent_bridge" / "wave1c_source_delta" / "golden_fixture"))
_needs_golden = unittest.skipUnless(
    (GOLDEN_DIR / "source_delta_record.v1.json").is_file(), "wave1c golden fixture not available")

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

    def test_incremental_total_and_lazy_follow_exact_parity(self) -> None:
        """R26 10.1: in-place facet accumulation + lazy `follow_arr` keep legacy `sum()` / zero-follow outputs."""
        top_k = engine_mod._top_k_deterministic

        def run(atlas, query, follow=None, **kw):
            seen: list[np.ndarray] = []
            refs: list[np.ndarray] = []
            follow_mock = None

            def spy(pos, scores, ids, k):
                refs.append(scores)
                seen.append(scores.copy())
                return top_k(pos, scores, ids, k)

            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(engine_mod, "_top_k_deterministic", side_effect=spy))
                if follow is not None:
                    follow_mock = stack.enter_context(
                        mock.patch.object(atlas, "_follow_neighbor_scores", return_value=follow)
                    )
                    kw["follow_id"] = 0
                res = atlas.orient(query, evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf", **kw)
            # Confirm no late post-qualification mutation of any facet/follow score array.
            for ref, snap in zip(refs, seen, strict=True):
                self.assertTrue(np.array_equal(ref, snap))
            return res, seen, follow_mock

        def fields(res):
            return ([p.unit_id for p in res.pointers], res.pointer_scores, res.pointer_roles, res.pointer_lanes,
                    res.sufficiency_score, res.warnings, res.sibling_sources)

        def assert_legacy(res, state, facets, follow_arr):
            base = sum(facets)  # legacy left-to-right `sum()` reference
            total = base + follow_arr if follow_arr is not None else base
            final_pos = [int(state.id_to_pos[p.unit_id]) for p in res.pointers]
            self.assertEqual(res.pointer_scores, tuple(float(total[p]) for p in final_pos))
            self.assertEqual(res.sufficiency_score, max((float(base[p]) for p in final_pos), default=0.0))
            self.assertEqual(res.pointer_roles, tuple(
                "follow" if follow_arr is not None and follow_arr[p] > 0 and follow_arr[p] >= base[p] else "rrf"
                for p in final_pos))

        atlas = self._build_atlas()  # includes a 3-way identical-content (duplicate) group
        state = atlas.head().payload
        opened = [state.pointers[int(state.active_ids[-1])]]
        follow = np.zeros(state.n_active)
        follow[::2] = np.linspace(2.0, 0.1, follow[::2].size)
        for query, n_texts in (
            ("enforce_rate_limit token bucket", 1),
            ("enforce_rate_limit token bucket; evict_lru_cache prune_stale_keys", 3),
            ("shared throttle limiter configuration token bucket burst window", 1),
        ):
            with self.subTest(query=query):
                kw = dict(k=6, max_per_source=2, opened=opened)
                plain, plain_seen, _ = run(atlas, query, **kw)
                zero, zero_seen, _ = run(atlas, query, follow=np.zeros(state.n_active), **kw)
                boosted, boosted_seen, _ = run(atlas, query, follow=follow, **kw)
                self.assertEqual((len(plain_seen), len(zero_seen), len(boosted_seen)), (n_texts, n_texts + 1, n_texts + 1))
                # Lazy (None) follow path == legacy allocated all-zero follow path, field for field.
                self.assertEqual(fields(plain), fields(zero))
                assert_legacy(plain, state, plain_seen[:n_texts], None)
                assert_legacy(boosted, state, boosted_seen[:n_texts], boosted_seen[n_texts])
                self.assertIn("follow", boosted.pointer_roles)
                # Facet arrays (incl. aliased facet 0 when n_texts == 1) are never mutated by follow.
                for got, ref in zip(boosted_seen[:n_texts], plain_seen[:n_texts], strict=True):
                    self.assertTrue(np.array_equal(got, ref))

        # Empty-safe (every unit opened/suppressed) with follow_id: the follow branch is skipped entirely.
        enc = HashingEncoder(dim=64)
        a16 = Atlas(AtlasSnapshot.build_from_sources([(f"doc{i}", f"unique{i} content".encode())
                                                      for i in range(16)], enc), enc)
        s16 = a16.head().payload
        res, seen, follow_mock = run(a16, "unique3 content", follow=np.ones(s16.n_active), k=4,
                                     opened=[s16.pointers[int(u)] for u in s16.active_ids])
        self.assertEqual(fields(res), ([], (), (), (), 0.0, ("UNCOVERED_FACET", "LOW_CONFIDENCE"), ()))
        self.assertEqual(len(seen), 1)
        self.assertFalse(seen[0].any())
        follow_mock.assert_not_called()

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
            dict(evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf", dedup_revisions=True),
            dict(evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf", tail_sources=2),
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
            dict(hybrid_bm25=True, lexical_only=False, sig_2hop=False, dense_weight=None, csr_tail=False,
                 dedup_revisions=True),
            dict(hybrid_bm25=True, lexical_only=False, sig_2hop=False, dense_weight=None, csr_tail=False,
                 tail_sources=2),
            dict(hybrid_bm25=True, lexical_only=False, sig_2hop=False, dense_weight=None, csr_tail=True),
        ):
            with self.subTest(evidence_once=bad_ev), self.assertRaises(ValueError):
                atlas._evidence_once(
                    "enforce_rate_limit", [], vecs, state, k=4, folder_diversity=True,
                    max_per_source=2, residual=True, orient_kw=orient_kw,
                    fusion_mode="bounded_rrf", **bad_ev,
                )

        # orient() and _evidence_once() share one validator: identical fail-closed messages.
        base_ev = dict(hybrid_bm25=True, lexical_only=False, sig_2hop=False, dense_weight=None, csr_tail=False)
        for bad, msg in (
            (dict(lexical_only=True), "fusion_mode='bounded_rrf' is incompatible with lexical_only=True"),
            (dict(hybrid_bm25=False), "fusion_mode='bounded_rrf' requires hybrid_bm25=True"),
            (dict(dense_weight=1.0), "dense_weight is not supported with fusion_mode='bounded_rrf'"),
            (dict(sig_2hop=True), "fusion_mode='bounded_rrf' is incompatible with sig_2hop=True"),
            (dict(dedup_revisions=True), "fusion_mode='bounded_rrf' is incompatible with dedup_revisions=True"),
            (dict(tail_sources=2), "fusion_mode='bounded_rrf' is incompatible with tail_sources > 0"),
        ):
            with self.subTest(parity=bad):
                with self.assertRaises(ValueError) as via_orient:
                    atlas.orient("enforce_rate_limit", k=4, evidence_set=True, fusion_mode="bounded_rrf",
                                 **{"hybrid_bm25": True, **bad})
                with self.assertRaises(ValueError) as via_once:
                    atlas._evidence_once(
                        "enforce_rate_limit", [], vecs, state, k=4, folder_diversity=True,
                        max_per_source=2, residual=True, orient_kw=orient_kw,
                        fusion_mode="bounded_rrf", **{**base_ev, **bad},
                    )
                self.assertEqual(str(via_orient.exception), msg)
                self.assertEqual(str(via_once.exception), msg)

        # Precedence preserved: deep beats csr_tail even when NaN tail_sources bypasses numeric comparisons.
        with self.assertRaises(ValueError) as nan_deep:
            atlas.orient(
                "enforce_rate_limit", k=4, evidence_set=True, hybrid_bm25=True,
                fusion_mode="bounded_rrf", tail_sources=float("nan"), deep=True, csr_tail=True,
            )
        self.assertEqual(str(nan_deep.exception), "orient: evidence_set/subqueries cannot combine with deep")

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
            dict(evidence_set=True, hybrid_bm25=True, dedup_revisions=True, fusion_mode="bounded_rrf"),
            dict(evidence_set=True, hybrid_bm25=True, tail_sources=2, fusion_mode="bounded_rrf"),
        ):
            with self.subTest(mcp_bad=bad_mcp), self.assertRaises(ValueError):
                mcp_orient.OrientServer(atlas, **bad_mcp)

        for bad_custom in (dict(dedup_revisions=True), dict(tail_sources=1)):
            with self.subTest(custom_backend=bad_custom), self.assertRaises(ValueError):
                mcp_orient.OrientServer(
                    atlas, backend=object(), fusion_mode="bounded_rrf", **bad_custom,
                )

        for bad_mcp_cli in (
            ["--index", "unused", "--bounded-rrf", "--fusion-mode", "rrf"],
            ["--index", "unused", "--bounded-rrf", "--fusion-mode", "tail_lift"],
            ["--index", "unused", "--bounded-rrf", "--fusion-mode", "rrf", "--fusion-mode", "bounded_rrf"],
            ["--index", "unused", "--fusion-mode", "rrf", "--fusion-mode", "tail_lift"],
            ["--index", "unused", "--bounded-rrf", "--bm25-only"],
            ["--index", "unused", "--bounded-rrf", "--sig-2hop"],
            ["--index", "unused", "--bounded-rrf", "--dedup-revisions"],
            ["--index", "unused", "--bounded-rrf", "--tail-sources", "2"],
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

    def test_shared_option_normalizer_and_cross_entry_point_parity(self) -> None:
        norm = engine_mod._normalize_orient_options
        ev = dict(evidence_set=True, hybrid_bm25=True)
        for kw, want in (
            (dict(encoder="hashing", fusion_mode=None), ("hash", "rrf", False, False, False)),
            (dict(encoder=None, fusion_mode=[]), (None, "rrf", False, False, False)),
            (dict(encoder="auto", fusion_mode="rrf"), ("auto", "rrf", False, False, False)),
            (dict(encoder=None, fusion_mode=["tail_lift"], **ev), (None, "tail_lift", True, True, False)),
            (dict(encoder=None, fusion_mode=None, bounded_rrf=True), (None, "bounded_rrf", True, True, True)),
            (dict(encoder=None, fusion_mode=["bounded_rrf"], bounded_rrf=True), (None, "bounded_rrf", True, True, True)),
            (dict(encoder=None, fusion_mode="tail_lift", tail_lift=True), (None, "tail_lift", True, True, True)),
            (dict(encoder=None, fusion_mode="tail_lift", evidence_set=True, lexical_only=True, sig_2hop=True),
             (None, "tail_lift", True, False, False)),
        ):
            with self.subTest(accept=kw):
                self.assertEqual(norm(**kw), want)
        from collections import UserString
        import types
        import numpy as np
        for kw in (
            dict(fusion_mode=["rrf", "rrf"]), dict(fusion_mode="bogus"),
            dict(fusion_mode=[None]), dict(fusion_mode=[None], bounded_rrf=True),
            dict(fusion_mode=UserString("rrf")), dict(fusion_mode=np.array(["rrf"])),
            dict(fusion_mode=None, bounded_rrf=True, tail_lift=True),
            dict(fusion_mode="rrf", bounded_rrf=True), dict(fusion_mode=["bounded_rrf"], tail_lift=True),
            dict(fusion_mode="bounded_rrf"), dict(fusion_mode="bounded_rrf", hybrid_bm25=True),  # never self-enables
            dict(fusion_mode="tail_lift", hybrid_bm25=True), dict(fusion_mode="tail_lift", evidence_set=True),
            *(dict(fusion_mode=None, bounded_rrf=True, **bad) for bad in (
                dict(lexical_only=True), dict(sig_2hop=True), dict(dedup_revisions=True),
                dict(tail_sources=1), dict(csr_tail=True))),
            dict(fusion_mode=None, lexical_only=True),
            dict(fusion_mode=None, evidence_set=True, lexical_only=True, sig_2hop=True),
            dict(fusion_mode=None, dedup_revisions=True), dict(fusion_mode=None, evidence_set=True, tail_sources=-1),
        ):
            with self.subTest(reject=kw), self.assertRaises(ValueError):
                norm(encoder=None, **kw)
        with self.assertRaises(ValueError):
            norm(encoder=UserString("hash"), fusion_mode=None)

        # Direct MCP backend construction keeps its broader safeguards (dedup without evidence still builds).
        atlas = self._build_atlas()
        with self.assertRaisesRegex(ValueError, "^" + engine_mod._TAIL_LIFT_NEEDS_BM25F.replace("(", r"\(").replace(")", r"\)") + "$"):
            mcp_orient.AtlasBackend(atlas, evidence_set=True, fusion_mode="tail_lift")
        mcp_orient.AtlasBackend(atlas, evidence_set=True, fusion_mode="tail_lift", lexical_only=True)
        mcp_orient.OrientServer(atlas, dedup_revisions=True)
        # Custom Tier-1 backend with an `evidence_set=True` attr must not trigger built-in BM25 warmup.
        custom_srv = mcp_orient.OrientServer(atlas, backend=types.SimpleNamespace(name="custom", evidence_set=True))
        with mock.patch.object(atlas, "_bm25_for", side_effect=AssertionError("unexpected BM25 warmup")):
            mcp_orient._warmup_server(custom_srv, atlas, atlas.encoder, types.SimpleNamespace(bm25_only=True))

        from atlas import __main__ as std_cli

        real_orient = Atlas.orient
        calls: list[dict] = []

        def spy(self_, query, **kw):
            calls.append(kw)
            return real_orient(self_, query, **kw)

        q = "enforce_rate_limit token bucket"
        with tempfile.TemporaryDirectory() as tmp:
            idx = str(Path(tmp) / "idx")
            atlas.save(idx)
            long_form = ["--evidence-set", "--hybrid-bm25", "--folder-diversity", "--fusion-mode"]
            for mode, short in (("bounded_rrf", "--bounded-rrf"), ("tail_lift", "--tail-lift")):
                seen = []
                for decl in ([short], [short, "--fusion-mode", mode], [*long_form, mode]):
                    calls.clear()
                    buf = io.StringIO()
                    with mock.patch.object(Atlas, "orient", spy), contextlib.redirect_stdout(buf):
                        self.assertEqual(cli.main(["orient", q, "--index", idx, "--encoder", "hashing", *decl, "--json"]), 0)
                    out = json.loads(buf.getvalue())
                    seen.append((calls[0], out["pointers"], out["pointer_roles"]))
                with self.subTest(dogfood=mode):
                    self.assertEqual(seen[0][0]["fusion_mode"], mode)
                    self.assertTrue(seen[0][0]["evidence_set"] and seen[0][0]["hybrid_bm25"] and seen[0][0]["folder_diversity"])
                    self.assertTrue(seen[0][1])
                    self.assertTrue(all(s == seen[0] for s in seen), seen)

            def mcp_server(argv: list[str]) -> mcp_orient.OrientServer:
                got: list = []
                saved_fd1 = os.dup(1)  # main() moves fd 1 to stderr for the protocol: restore it after
                try:
                    with mock.patch.object(sys, "stdout", sys.stdout), \
                            mock.patch.object(mcp_orient, "serve", side_effect=lambda *a: got.extend(a)):
                        self.assertEqual(mcp_orient.main(["--index", idx, *argv]), 0)
                finally:
                    os.dup2(saved_fd1, 1)
                    os.close(saved_fd1)
                    if len(got) == 3:
                        got[2].close()  # the private protocol dup
                return got[0]

            seen = []
            for decl in (["--bounded-rrf"], ["--bounded-rrf", "--fusion-mode", "bounded_rrf"],
                         [*long_form, "bounded_rrf"]):
                for enc_name in ("hash", "hashing"):
                    b = mcp_server(["--encoder", enc_name, *decl]).backend
                    calls.clear()
                    with mock.patch.object(Atlas, "orient", spy):
                        res, _ = b.orient(q, k=4, hop2_quota=3, max_per_source=1)
                    seen.append((b.name, b.fusion_mode, b.evidence_set, b.hybrid_bm25, b.folder_diversity,
                                 b.diversify_cad21, calls[0], res.pointers))
            self.assertEqual(seen[0][:6], ("tier0_bounded_rrf", "bounded_rrf", True, True, True, False))
            self.assertEqual(
                (seen[0][6]["k"], seen[0][6]["max_per_source"], seen[0][6]["fusion_mode"],
                 seen[0][6]["evidence_set"], seen[0][6]["hybrid_bm25"], seen[0][6]["folder_diversity"]),
                (4, 1, "bounded_rrf", True, True, True),
            )
            self.assertTrue(seen[0][7])
            self.assertTrue(all(s == seen[0] for s in seen))

            # Cross-entry-point success parity (std CLI, dogfood CLI, MCP) at matched budget (k=4, max_per_source=1).
            def ptr_id(p):
                return (p["source_id"], p["byte_start"], p["byte_end"], p["sha256"]) if isinstance(p, dict) else (p.source_id, p.byte_start, p.byte_end, p.sha256)

            tl_flags = ["--evidence-set", "--hybrid-bm25", "--fusion-mode", "tail_lift"]
            calls.clear(); buf_std = io.StringIO()
            with mock.patch.object(Atlas, "orient", spy), contextlib.redirect_stdout(buf_std):
                self.assertEqual(std_cli.main(["orient", idx, q, "--k", "4", "--max-per-source", "1", *tl_flags, "--json"]), 0)
            std_kw, std_ptrs = calls[0], [ptr_id(p) for p in json.loads(buf_std.getvalue())["pointers"]]
            calls.clear(); buf_df = io.StringIO()
            with mock.patch.object(Atlas, "orient", spy), contextlib.redirect_stdout(buf_df):
                self.assertEqual(cli.main(["orient", q, "--index", idx, "--encoder", "hashing", "--k", "4", "--max-per-source", "1", *tl_flags, "--json"]), 0)
            df_kw, df_ptrs = calls[0], [ptr_id(p) for p in json.loads(buf_df.getvalue())["pointers"]]
            b_tl = mcp_server(["--encoder", "hash", *tl_flags]).backend
            calls.clear()
            with mock.patch.object(Atlas, "orient", spy):
                mcp_res, _ = b_tl.orient(q, k=4, hop2_quota=0, max_per_source=1)
            mcp_kw, mcp_ptrs = calls[0], [ptr_id(p) for p in mcp_res.pointers]
            self.assertTrue(std_ptrs)
            self.assertEqual(std_ptrs, df_ptrs)
            self.assertEqual(std_ptrs, mcp_ptrs)
            for kw in (std_kw, df_kw, mcp_kw):
                self.assertEqual(
                    (kw["k"], kw["max_per_source"], kw["fusion_mode"], kw["evidence_set"],
                     kw["hybrid_bm25"], kw.get("folder_diversity", False)),
                    (4, 1, "tail_lift", True, True, False),
                )

            # One rejection grammar at all three startup parsers, asserting exact diagnostic text and exit code.
            for bad, exact_msg in (
                (["--fusion-mode", "tail_lift"], "fusion_mode='tail_lift' requires evidence_set=True"),
                (["--evidence-set", "--fusion-mode", "tail_lift"], engine_mod._TAIL_LIFT_NEEDS_BM25F),
                (["--bm25-only"], "lexical_only=True (--bm25-only) requires evidence_set=True"),
                (["--bm25-only", "--evidence-set", "--sig-2hop"],
                 "lexical_only=True (--bm25-only) cannot combine with sig_2hop outside fusion_mode='tail_lift'"),
                (["--dedup-revisions"], "dedup_revisions=True requires evidence_set=True"),
            ):
                for name, run in (
                    ("std", lambda a: std_cli.main(["orient", idx, q, *a])),
                    ("mcp", lambda a: mcp_orient.main(["--index", idx, *a])),
                    ("dogfood", lambda a: cli.main(["orient", q, "--index", idx, *a])),
                ):
                    if name == "dogfood" and ("--bm25-only" in bad or "--dedup-revisions" in bad):
                        continue  # not in the dogfood grammar
                    err_buf = io.StringIO()
                    with self.subTest(entry=name, argv=bad), contextlib.redirect_stderr(err_buf), \
                            self.assertRaises(SystemExit) as cm:
                        run(bad)
                    if name == "dogfood":
                        self.assertEqual(cm.exception.code, f"{exact_msg} (fail-closed)")
                        self.assertEqual(err_buf.getvalue(), "")
                    else:
                        self.assertEqual(cm.exception.code, 2)
                        self.assertEqual(err_buf.getvalue().splitlines()[-1].partition(": error: ")[2], exact_msg)

    def test_tail_lift_without_revision_dedup_skips_revision_match_facts(self) -> None:
        atlas = self._build_atlas()
        kw = dict(
            k=4, evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift", dedup_revisions=False,
        )
        expected = atlas.orient("enforce_rate_limit token bucket", **kw)
        bm25 = atlas._bm25_for(atlas.head().payload)
        original = bm25.query_match_facts

        def final_facts_only(*args, **call_kw):
            if not call_kw.get("safe_only", False):
                raise AssertionError("revision prep called query_match_facts with dedup_revisions=False")
            return original(*args, **call_kw)

        with mock.patch.object(bm25, "query_match_facts", side_effect=final_facts_only):
            actual = atlas.orient("enforce_rate_limit token bucket", **kw)

        def stable(result):
            return dataclasses.replace(
                result, encode_ms=0.0, funnel=dataclasses.replace(result.funnel, route_ms=0.0),
            )

        self.assertEqual(stable(actual), stable(expected))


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

    def test_read_session_manifest_and_follow_resolution(self):
        from atlas.benchmarks.portable_read_session import ReadSession

        atlas, sources = self._build_multispan_atlas()
        state = atlas.head().payload
        src = "svc/multi.py"
        raw = sources[src]
        spans = [state.pointers[u] for u in state.active_ids if state.pointers[u].source_id == src]
        host = ReadSession("pin", lambda pin, key, version, a, b: sources[key][a:b])
        candidate = dict(id=src, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        start, data = host.read(candidate, spans, max_range=spans[1].byte_end)
        hashes = [p.sha256 for p in spans if start <= p.byte_start and p.byte_end <= start + len(data)]
        digest = hashlib.sha256("\0".join(hashes).encode("ascii")).hexdigest()
        r = dict(source_id=src, byte_start=start, byte_end=start + len(data), sha256=digest,
                 epoch_id=state.epoch_id, data_version=state.data_version, chunk_sha256s=hashes)

        def verify(items, follow=None):
            return engine_mod._verify_opened_and_follow(state, engine_mod._parse_opened_receipts(items), follow)

        self.assertEqual(engine_mod._parse_opened_receipts([r])[0].chunk_sha256s, tuple(hashes))
        for follow in (0, src, digest, r, (src, start, start + len(data))):
            mask, suppressed, seeds = verify([r], follow)
            self.assertEqual(seeds, tuple(p.unit_id for p in spans[:2]))
            self.assertEqual(suppressed, set(seeds))
            self.assertEqual(set(state.active_ids[mask]), suppressed)
        self.assertEqual(verify([r, spans[2]], 1)[2], (spans[2].unit_id,))
        for follow in (True, False, -1, 2, 0.0, "", "absent", src, {**r, "chunk_sha256s": hashes[::-1]}):
            with self.subTest(follow=follow), self.assertRaises(ValueError):
                verify([r, spans[2]], follow)
        with self.assertRaisesRegex(ValueError, "stale"):
            verify([r, {**r, "epoch_id": state.epoch_id + 1}], False)
        for bad in ([], (), None, digest, digest.encode(), ["A" * 64], [1], hashes[::-1], hashes[:1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify([{**r, "chunk_sha256s": bad}])
        single = {**r, "byte_end": spans[0].byte_end, "sha256": hashes[0], "chunk_sha256s": hashes[:1]}
        self.assertEqual(verify([single], single)[2], (spans[0].unit_id,))
        all_hashes = [p.sha256 for p in spans]
        full = {**r, "byte_end": len(raw), "chunk_sha256s": all_hashes,
                "sha256": hashlib.sha256("\0".join(all_hashes).encode("ascii")).hexdigest()}
        content = {k: v for k, v in full.items() if k != "chunk_sha256s"}
        content["sha256"] = candidate["sha256"]
        self.assertEqual(verify([full, content], full)[2], tuple(p.unit_id for p in spans))
        with self.assertRaises(ValueError):
            verify([full], {**full, "unit_id": None})
        whole = {**full, "sha256": candidate["sha256"]}
        for bad in ({**single, "chunk_sha256s": hashes}, whole, {**r, "sha256": "0" * 64},
                    {**r, "byte_start": 1}, {**r, "byte_end": r["byte_end"] + 1},
                    {**r, "byte_end": len(raw) + 1}):
            with self.assertRaises(ValueError):
                verify([bad])
        # Simulate holes at either endpoint, a gap, overlap, duplicate and mixed versions.
        for i, patch in ((0, dict(byte_start=1)), (1, dict(byte_end=r["byte_end"] - 1)),
                         (1, dict(byte_start=spans[1].byte_start + 1)),
                         (1, dict(byte_start=spans[1].byte_start - 1)),
                         (1, dict(byte_start=0, byte_end=spans[0].byte_end)),
                         (1, dict(source_version="other"))):
            ptrs = {p.unit_id: p for p in spans}
            ptrs[spans[i].unit_id] = dataclasses.replace(spans[i], **patch)
            with self.assertRaises(ValueError):
                engine_mod._verify_manifest(dataclasses.replace(state, pointers=ptrs),
                                            engine_mod._parse_opened_receipts([r])[0], np.arange(len(spans)))

    def test_collision_and_typed_cli_selectors(self):
        enc = HashingEncoder(dim=64)
        digest = hashlib.sha256(b"alpha").hexdigest()
        sources = [("123", b"alpha"), (digest, b"other")]
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc), enc)
        state = atlas.head().payload
        opened = [{key: getattr(state.pointers[u], key) for key in engine_mod._OPENED_REQUIRED_KEYS}
                  for u in state.active_ids]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            atlas.orient("q", opened=opened, follow_id=digest)
        with mock.patch.object(Path, "read_text", return_value=json.dumps(opened)):
            for value, expected in (("123", "123"), ("source:123", 0), ("source:" + digest, 1),
                                    ("sha:" + digest, 0), ("index:1", 1)):
                self.assertEqual(cli._impact_options("receipts", value, False)["follow_id"], expected)

    def test_opened_receipt_parity_matrix_core_cli_mcp(self):
        from atlas.core_read_session import normalize_json_opened_receipts as norm

        h = "a" * 64
        raw = dict(source_id="s.py", byte_start=0, byte_end=4, sha256=h, epoch_id=0, data_version=1,
                   chunk_sha256s=[h])
        der = dict(source_id="d.pdf", file_sha256=h, extractor_spec_sha256="b" * 64, locator="pdf:page=3",
                   utf8_start=0, utf8_end=5, derived_span_sha256="c" * 64, epoch_id=0, data_version=1,
                   unit_id=2, kind="derived")
        bare = {k: v for k, v in raw.items() if k != "chunk_sha256s"}

        def cli_opened(text: str) -> list:
            with mock.patch.object(Path, "read_text", return_value=text):
                return cli._impact_options("receipts", None, False)["opened"]

        def mcp_opened(opened: object) -> list:
            return mcp_orient._impact_kwargs(opened, None)["opened"]

        bare_der = {k: v for k, v in der.items() if k not in ("unit_id", "kind")}
        # (opened, accepted by core-strict == CLI, accepted by core-coerce/max16 == MCP)
        cases = [([raw], True, True), ([der], True, True), ([bare_der], True, True),
                 ([bare, {**der, "locator": "docx:para=0"}], True, True),
                 ([{**bare_der, "unit_id": None}], True, False),
                 ([{**raw, "byte_end": 4.0}], False, True), ([{**der, "unit_id": 1.0}], False, True),
                 ([bare] * 16, True, True), ([bare] * 17, True, False), ({"opened": [raw]}, False, False)]
        cases += [([bad], False, False) for bad in (
            "receipt", {**raw, "locator": "pdf:page=3"}, {**der, "sha256": h}, {**raw, "kind": "derived"},
            {**raw, "kind": "raw"}, {**der, "kind": "raw"}, {**bare, "extra": 1}, {**der, "extra": 1},
            {k: v for k, v in bare.items() if k != "sha256"}, {k: v for k, v in der.items() if k != "locator"},
            {**raw, "sha256": "A" * 64}, {**der, "file_sha256": "g" * 64}, {**raw, "chunk_sha256s": []},
            {**raw, "chunk_sha256s": [h[:-1]]}, {**raw, "chunk_sha256s": h},
            {**der, "locator": "pdf:page=03"}, {**der, "locator": "pdf:page=3\n"}, {**der, "locator": "xls:page=1"},
            {**der, "locator": "pdf:page=\u0663"}, {**der, "locator": "pdf:page=" + "1" * 4301},
            {**raw, "epoch_id": True}, {**der, "unit_id": False},
            {**raw, "byte_start": -1}, {**raw, "byte_end": 0}, {**der, "utf8_end": 0}, {**raw, "byte_end": 4.5},
            {**raw, "byte_end": float("nan")}, {**raw, "byte_end": float("inf")}, {**raw, "byte_end": "4"},
            {**raw, "source_id": " "}, {**der, "source_id": 7},
        )]
        for opened, cli_ok, mcp_ok in cases:
            with self.subTest(opened=opened):
                for ok, core, surface, err in (
                        (cli_ok, lambda o: norm(o, allow_null_unit_id=True), lambda o: cli_opened(json.dumps(o)),
                         SystemExit),
                        (mcp_ok, lambda o: norm(o, max_items=16, coerce_whole_floats=True), mcp_opened,
                         mcp_orient.RpcError)):
                    if not ok:
                        self.assertRaises(ValueError, core, opened)
                        self.assertRaises(err, surface, opened)
                        continue
                    snapshot = repr(opened)  # repr, not ==: 4.0 == 4 would hide in-place coercion
                    out = core(opened)
                    surf_out = surface(opened)
                    self.assertEqual(surf_out, out)
                    self.assertEqual(repr(opened), snapshot)
                    for candidate in (out, surf_out):
                        for src, r in zip(opened, candidate):
                            self.assertIsNot(r, src)
                            self.assertTrue(all(
                                (type(v) is int or (k == "unit_id" and v is None))
                                for k, v in r.items()
                                if k in ("byte_start", "byte_end", "utf8_start", "utf8_end",
                                         "epoch_id", "data_version", "unit_id")
                            ))
                            if "chunk_sha256s" in src:
                                self.assertIsNot(r["chunk_sha256s"], src["chunk_sha256s"])
        class _IntSub(int):
            pass
        for bad_sub in ([{**raw, "byte_end": _IntSub(4)}], [{**der, "unit_id": _IntSub(1)}]):
            self.assertRaises(ValueError, norm, bad_sub)
            self.assertRaises(ValueError, norm, bad_sub, max_items=16, coerce_whole_floats=True)
            self.assertRaises(mcp_orient.RpcError, mcp_opened, bad_sub)
        dup = json.dumps([bare])[:-2] + f', "sha256": "{h}"}}]'
        self.assertEqual(json.loads(dup), [bare])  # the duplicate is otherwise a valid receipt
        with self.assertRaises(SystemExit):
            cli_opened(dup)

    def test_soft_cap_ties_and_follow_attribution(self):
        top = engine_mod._top_k_deterministic
        ids = np.array([9, 8, 2, 4, 1])
        scores = np.array([1., 2., 1., 1., 1.])
        for k in (0, 1, 3, 5, 7):
            self.assertEqual(ids[top(np.arange(5), scores, ids, k)].tolist(), [8, 1, 2, 4, 9][:k])
        atlas, _ = self._build_multispan_atlas()
        kw = dict(evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf", k=7)
        raw = atlas.orient("alpha_anchor", max_per_source=None, **kw)
        capped = atlas.orient("alpha_anchor", max_per_source=1, **kw)
        first = {}
        for p in raw.pointers:
            first.setdefault(p.source_id, p)
        self.assertEqual(capped.pointers, (*first.values(), *(p for p in raw.pointers if p not in first.values())))
        self.assertEqual(len(capped.pointers), 7)
        enc = HashingEncoder(dim=64)
        sources = [(f"doc{i}", f"unique{i} content".encode()) for i in range(16)]
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc), enc)
        state = atlas.head().payload
        base = atlas.orient("nomatchesxyz", k=15, opened=[state.pointers[0]], evidence_set=True,
                            hybrid_bm25=True, fusion_mode="bounded_rrf")
        follow = np.zeros(state.n_active)
        follow[state.id_to_pos[base.pointers[-1].unit_id]] = 1
        with mock.patch.object(atlas, "_follow_neighbor_scores", return_value=follow):
            result = atlas.orient("nomatchesxyz", k=1, opened=[state.pointers[0]], follow_id=0,
                                  evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf")
        self.assertEqual(result.pointer_roles, ("follow",))
        self.assertEqual(result.sufficiency_score, base.pointer_scores[-1])
        self.assertTrue({"LOW_CONFIDENCE", "UNCOVERED_FACET"} <= set(result.warnings))

    def test_requested_vs_inferred_facets_and_seed_weights(self):
        enc = HashingEncoder(dim=64)
        left, right = "apricot orchard", "quantum circuit"
        sources = [("a", left.encode()), ("b", right.encode()), ("c", b"unrelated")]
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc), enc)
        kw = dict(k=1, evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf")
        explicit = atlas.orient(left, subqueries=[right], **kw)
        self.assertIn("UNCOVERED_FACET", explicit.warnings)
        inferred = atlas.orient(left + "; " + right, **kw)
        self.assertNotIn("UNCOVERED_FACET", inferred.warnings)

        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        texts = [left, right, "unrelated"]
        expected = np.zeros(state.n_active)
        for weight, text, raw in zip((0.5, 0.25, 0.25), texts, enc.encode_queries(texts)):
            lex = bm25.scores_bm25f(text, coord_weight=0.0, convex_idf=False)
            dense = state.score_dense(state.center_vector(raw))
            expected += weight * (2 * lex.astype(float) / math.log(bm25.n + 1) + np.maximum(0, dense))
        with mock.patch.object(atlas, "_follow_neighbor_scores", wraps=atlas._follow_neighbor_scores) as spy:
            atlas.orient(left, subqueries=texts[1:], opened=[state.pointers[0]], follow_id=0, **kw)
        np.testing.assert_allclose(spy.call_args.kwargs["seed_query_scores"], expected)

    def test_follow_alias_guard(self):
        atlas, sources = self._build_multispan_atlas()
        state = atlas.head().payload
        p = state.pointers[1]
        alias = sources[p.source_id][p.byte_start:p.byte_end]
        enc = HashingEncoder(dim=64)
        snap = AtlasSnapshot.build_from_sources([(p.source_id, sources[p.source_id]), ("copy", alias)],
                                                 enc, max_bytes=450, tokenizer_version=3)
        atlas = Atlas(snap, enc)
        state = atlas.head().payload
        kw = dict(k=6, evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf", opened=[state.pointers[0]])
        # Force the unread original to win the dense SHA tie independently of path encoding.
        dense = np.zeros(state.n_active)
        dense[1] = 1
        self.enterContext(mock.patch.object(type(state), "score_dense", return_value=dense))
        before = atlas.orient("alpha_anchor", **kw)
        self.assertIn(p.unit_id, [x.unit_id for x in before.pointers])
        follow = np.zeros(state.n_active)
        follow[-1] = 1
        with mock.patch.object(atlas, "_follow_neighbor_scores", return_value=follow):
            after = atlas.orient("alpha_anchor", follow_id=0, **kw)
        self.assertEqual(before.pointer_scores, after.pointer_scores)
        self.assertEqual(before.pointers, after.pointers)

    def test_deep_seed_across_routes(self):
        enc = HashingEncoder(dim=64)
        raw = b"".join((f"section{i} common filler " * 8 + "\n").encode() for i in range(8))
        sources = [("long", raw), ("external", b"section7 common external"), ("other", b"common filler")]
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc, min_bytes=100, max_bytes=210), enc)
        state = atlas.head().payload
        receipt = dict(source_id="long", byte_start=0, byte_end=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                       epoch_id=state.epoch_id, data_version=state.data_version)
        query = "section7"
        for opts in ({}, dict(sig_2hop=True), dict(evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf"),
                     dict(evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift", dense_weight=0.0),
                     dict(evidence_set=True, lexical_only=True), dict(evidence_set=True, hybrid_bm25=True)):
            with self.subTest(opts=opts), mock.patch.object(
                atlas, "_follow_neighbor_scores", wraps=atlas._follow_neighbor_scores,
            ) as neighbors, mock.patch.object(
                atlas, "_signature_terms", wraps=atlas._signature_terms,
            ) as signatures, mock.patch.object(type(state), "score_dense", autospec=True,
                                              side_effect=type(state).score_dense) as scans:
                atlas.orient(query, opened=[receipt], follow_id=0, k=2, hop2_quota=1, **opts)
                seeds = neighbors.call_args.args[2]
                self.assertGreater(len(seeds), 4)
                scores = neighbors.call_args.kwargs["seed_query_scores"]
                self.assertEqual(max(seeds, key=lambda u: scores[state.id_to_pos[u]]), seeds[-1])
                calls = [c.args[2] for c in signatures.call_args_list if c.kwargs.get("top") == 12]
                self.assertCountEqual(calls, seeds)
                if opts.get("lexical_only") or opts.get("dense_weight") == 0:
                    scans.assert_not_called()
                if not opts or opts.get("fusion_mode") == "bounded_rrf":
                    self.assertLessEqual(scans.call_count, 2)

        # Exercise the merge helper directly in dense-blind mode, including a non-null raw vector.
        base = atlas.orient(query, k=2)
        mask, _, seeds = engine_mod._verify_opened_and_follow(
            state, engine_mod._parse_opened_receipts([receipt]), 0,
        )
        with mock.patch.object(type(state), "score_dense", side_effect=AssertionError), \
                mock.patch.object(type(state), "center_vector", side_effect=AssertionError), \
                mock.patch.object(type(state), "z_for", side_effect=AssertionError), \
                mock.patch.object(atlas, "_follow_neighbor_scores", wraps=atlas._follow_neighbor_scores) as spy:
            atlas._merge_follow_expansion(base, state, atlas._bm25_for(state), seeds, mask, k=2,
                                          max_per_source=None, query=query, q_raw=np.ones(64), allow_dense=False)
        scores = spy.call_args.kwargs["seed_query_scores"]
        self.assertEqual(max(seeds, key=lambda u: scores[state.id_to_pos[u]]), seeds[-1])

    def test_follow_reuses_witnesses_and_expands_global_top_four(self):
        enc = HashingEncoder(dim=64)
        sources = [("long", b"gateway budget localword\n" * 80), ("other", b"gateway budget external")]
        atlas = Atlas(AtlasSnapshot.build_from_sources(
            sources, enc, tokenizer_version=3, min_bytes=100, max_bytes=200,
        ), enc)
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        engine_mod._ensure_cartography(state)
        seeds = list(map(int, state.active_ids[:-1]))
        self.assertGreater(len(seeds), 5)
        scores = np.zeros(state.n_active)
        scores[state.id_to_pos[seeds[-1]]] = 1

        def priority(u):
            terms = atlas._signature_terms(state, bm25, u, top=12)
            mean = sum(bm25.idf(bm25.lookup[t]) for t in terms) / len(terms) if terms else 0
            return scores[state.id_to_pos[u]], mean, -u

        expected = sorted(seeds, key=priority, reverse=True)[:4]
        rows = mock.MagicMock()
        rows.__getitem__.return_value = {}
        with mock.patch.object(engine_mod, "_independent_witnesses",
                               wraps=engine_mod._independent_witnesses) as checks:
            atlas._follow_neighbor_scores(
                dataclasses.replace(state, rows=rows), bm25, seeds, np.zeros(state.n_active, dtype=bool),
                2, allow_dense=False, seed_query_scores=scores,
            )
        self.assertEqual([c.args[0] for c in rows.__getitem__.call_args_list], expected)
        self.assertGreater(checks.call_count, 0)
        self.assertLessEqual(checks.call_count, len({t for u in seeds for t in state.sparse_signatures[u]}))

    def test_follow_excludes_sources_outside_seed_cap(self):
        enc = HashingEncoder(dim=64)
        sources = [(str(i), f"file{i}".encode()) for i in range(4)]
        sources.extend([("multi", b"alpha payload line\n" * 40), ("external", b"extra")])
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc, max_bytes=400), enc)
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        # Four preferred seeds point at an unread sibling of the fifth seed and an external source.
        external = int(state.active_ids[-1])
        rows = {u: {5: 1., external: 1.} for u in range(4)}
        scores = np.ones(state.n_active)
        scores[4] = 0
        with mock.patch.object(atlas, "_signature_terms", return_value=()):
            result = atlas._follow_neighbor_scores(
                dataclasses.replace(state, rows=rows), bm25, (0, 1, 2, 3, 4),
                np.zeros(state.n_active, dtype=bool), 2, allow_dense=False, seed_query_scores=scores,
            )
        self.assertEqual(np.flatnonzero(result).tolist(), [external])

    def test_cli_impact_receipts(self):
        atlas, _ = self._build_multispan_atlas()
        ptr = atlas.head().payload.pointers[0]
        r = {key: getattr(ptr, key) for key in engine_mod._OPENED_REQUIRED_KEYS}
        with tempfile.TemporaryDirectory() as tmp:
            idx = Path(tmp) / "idx"
            atlas.save(idx)
            path = Path(tmp) / "opened.json"
            base = ["orient", "alpha_anchor", "--index", str(idx), "--encoder", "hashing", "--json"]
            args = [*base, "--opened-json", str(path)]
            for bad in (base + ["--follow-id", "index:0"], args, args + ["--salient"]):
                with self.assertRaises(SystemExit):
                    cli.main(bad)
            for data in (b"\xff", b"[", b"{}", b"[{}]", b'[{"a":1,"a":2}]'):
                path.write_bytes(data)
                with self.assertRaises(SystemExit):
                    cli.main(args)
            path.write_text(json.dumps([r]), encoding="utf-8")
            for value in ("index:0", "source:" + ptr.source_id, "sha:" + ptr.sha256, ptr.source_id):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(cli.main([*args, "--follow-id", value]), 0)
                self.assertNotIn(ptr.unit_id, [p["unit_id"] for p in json.loads(out.getvalue())["pointers"]])
            for value in ("index:1", "index:-1", "index:0.0", "sha:bad", "source:missing", "missing"):
                with self.assertRaises(SystemExit):
                    cli.main([*args, "--follow-id", value])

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
        # (independent review R2 counterexamples: unit_id=-999/999, source_version=False/"wrong", line_start="x") fail closed!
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

        # 3a. Lexical-only RRF, ordinary query: opening the canonical duplicate (`zeta/dup_z.py`) also
        # retires its unread exact-content twin (`alpha/dup_a.py`) from ranking (only the twins match).
        lex_sup = atlas.orient(
            "common_token_beta", k=2, evidence_set=True, lexical_only=True, fusion_mode="rrf",
            opened=[by_src["zeta/dup_z.py"]],
        )
        got_srcs = [p.source_id for p in lex_sup.pointers]
        self.assertNotIn("zeta/dup_z.py", got_srcs)
        self.assertNotIn("alpha/dup_a.py", got_srcs)
        # 3b. Explicit comparison intent keeps occurrences apart: the unread alias substitutes.
        cmp_sup = atlas.orient(
            "compare common_token_beta", k=2, evidence_set=True, lexical_only=True, fusion_mode="rrf",
            opened=[by_src["zeta/dup_z.py"]],
        )
        got_srcs = [p.source_id for p in cmp_sup.pointers]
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


_TWIN_BODY = b"def twin_gate():\n    return twin_anchor_token(shared_body_payload)\n"
_TWIN_QUERY = "twin_anchor_token shared_body_payload"
_TWIN_ROUTES = {
    "bounded_rrf": dict(evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf"),
    "evidence_rrf": dict(evidence_set=True, hybrid_bm25=True, fusion_mode="rrf"),
    "evidence_rrf_hop2_tail": dict(evidence_set=True, hybrid_bm25=True, fusion_mode="rrf", sig_2hop=True,
                                   tail_sources=6),
    "tail_lift_hop2_tail": dict(evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift", sig_2hop=True,
                                tail_sources=6),
    "lexical_only": dict(evidence_set=True, lexical_only=True),
    "orient_hybrid": dict(hybrid_bm25=True, empty_seed_floor=0.0),
    "orient_plain": dict(empty_seed_floor=0.0),
    "signature_hop2": dict(sig_2hop=True, hop2_quota=1, empty_seed_floor=0.0),
}
# Non-vacuity: unopened baselines where a twin DOES arrive through the candidate tail or a Hop-2 slot.
_TWIN_PREMISES = {
    ("evidence_rrf_hop2_tail", 1): "tail", ("tail_lift_hop2_tail", 1): "tail",
    ("signature_hop2", 1): "hop2", ("signature_hop2", 3): "hop2",
}


class TestExactContentTwinEligibility(unittest.TestCase):
    """R30 §9.3: verified opens retire unread exact-content RAW twins from ranking (one shared owner,
    `Atlas._ranking_eligibility`) without ever minting custody for the unread occurrence."""

    def _twin_atlas(self) -> tuple[Atlas, dict, dict[str, bytes]]:
        # 41 byte-identical copies exceed every pre-truncation pool (`max(4k, 40)`).
        sources = [(f"pool/copy_{i:02d}.py", _TWIN_BODY) for i in range(41)] + [
            ("m/variant.py", b"def twin_gate():\n    return twin_anchor_token(shared_body_payload, variant_tail)\n"),
            ("x/filler_one.py", b"def render_chart(points):\n    return polyline(points)\n"),
            ("y/filler_two.py", b"def notify_oncall(depth):\n    return page(depth)\n"),
        ]
        enc = HashingEncoder(dim=64)
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc, tokenizer_version=3), enc)
        state = atlas.head().payload
        by_src = {state.pointers[int(u)].source_id: state.pointers[int(u)] for u in state.active_ids}
        return atlas, by_src, dict(sources)

    @staticmethod
    def _is_twin(source_id: str) -> bool:
        return source_id.startswith("pool/")

    def test_route_matrix_twin_exclusion_distinct_sha_refill_and_no_resurrection(self) -> None:
        atlas, by_src, _ = self._twin_atlas()
        opened = by_src["pool/copy_00.py"]
        for route, kw in _TWIN_ROUTES.items():
            for k in (1, 3):
                with self.subTest(route=route, k=k):
                    base = atlas.orient(_TWIN_QUERY, k=k, **kw)
                    self.assertTrue(base.pointers)
                    premise = _TWIN_PREMISES.get((route, k))
                    if premise == "tail":
                        self.assertTrue([s for s in base.candidate_tail if self._is_twin(s)])
                    elif premise == "hop2":
                        self.assertIn("hop2", [r for p, r in zip(base.pointers, base.pointer_roles)
                                               if self._is_twin(p.source_id)])
                    out = atlas.orient(_TWIN_QUERY, k=k, opened=[opened], **kw)
                    got = [p.source_id for p in out.pointers]
                    # No twin survives anywhere: pointers, Hop-2, follow or candidate tail.
                    self.assertFalse([s for s in got if self._is_twin(s)], got)
                    self.assertFalse([s for s in out.candidate_tail if self._is_twin(s)])
                    # Pre-truncation refill: 40 unread twins never starve the k=1 slot.
                    self.assertEqual(len(out.pointers), 1) if k == 1 else self.assertTrue(out.pointers)
                    if k == 3:  # the distinct-sha near-duplicate is never collapsed into the opened group
                        self.assertIn("m/variant.py", got)

    def test_occurrence_sensitive_intent_and_explicit_opt_out(self) -> None:
        occ = engine_mod._occurrence_sensitive
        for q, subs in (
            ("At index 2 in loop_ti, how does loop.previous fetch its value?", ()),
            ("gate.until is None in airflow 3.4.0", ()),
            ("v3.4.0 runtime and 3.4.0 docs", ()),  # one version after `v` normalization
            (_TWIN_QUERY, ("loop.previous accessor",)),
        ):
            with self.subTest(expands=q, subs=subs):
                self.assertFalse(occ(q, subs))
        for q, subs in (
            ("compare 3.4.0 vs 3.4.1 gate.until is None", ()),
            ("airflow 3.4.0 and 3.4.1 gate.until", ()),  # two versions, no comparison word
            ("what did the previous version return", ()),
            ("gate behavior in 2025", ()),
            (_TWIN_QUERY, ("compare 3.4.0 vs 3.4.1",)),  # explicit subquery-only intent
            (_TWIN_QUERY, ("3.4.0 runtime", "v3.4.1 runtime")),
        ):
            with self.subTest(opts_out=q, subs=subs):
                self.assertTrue(occ(q, subs))

        atlas, by_src, _ = self._twin_atlas()
        state = atlas.head().payload
        receipts = engine_mod._parse_opened_receipts([by_src["pool/copy_00.py"]])
        twin_uid = by_src["pool/copy_01.py"].unit_id
        variant_uid = by_src["m/variant.py"].unit_id

        def suppressed(query: str, subqueries=(), **kw) -> set[int]:
            return atlas._ranking_eligibility(state, receipts, None, query=query, subqueries=subqueries, **kw)[1]

        self.assertIn(twin_uid, suppressed(_TWIN_QUERY + " loop.previous"))
        self.assertNotIn(variant_uid, suppressed(_TWIN_QUERY))
        for kw in (
            dict(query="compare 3.4.0 vs 3.4.1 " + _TWIN_QUERY),
            dict(query="previous version " + _TWIN_QUERY),
            dict(query=_TWIN_QUERY, subqueries=("compare 3.4.0 vs 3.4.1",)),
            dict(query=_TWIN_QUERY, expand_exact_raw=False),
        ):
            with self.subTest(opt_out=kw):
                self.assertEqual(suppressed(**kw), {by_src["pool/copy_00.py"].unit_id})
        # Opt-out keeps within-turn exact-sha grouping: one representative of the 40 unread copies.
        cmp = atlas.orient("compare " + _TWIN_QUERY, k=3, evidence_set=True, hybrid_bm25=True,
                           fusion_mode="bounded_rrf", opened=[by_src["pool/copy_00.py"]])
        self.assertEqual(sum(self._is_twin(p.source_id) for p in cmp.pointers), 1)
        # Inferred (auto-split) facets never reach the intent check: only explicit subqueries do.
        with mock.patch.object(Atlas, "_ranking_eligibility", autospec=True,
                               side_effect=Atlas._ranking_eligibility) as spy:
            atlas.orient(_TWIN_QUERY + "; previous version", k=3, evidence_set=True, hybrid_bm25=True,
                         fusion_mode="bounded_rrf", opened=[by_src["pool/copy_00.py"]])
            atlas.orient(_TWIN_QUERY, k=3, evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf",
                         subqueries=["compare 3.4.0 vs 3.4.1"], opened=[by_src["pool/copy_00.py"]])
        self.assertEqual(tuple(spy.call_args_list[0].kwargs["subqueries"]), ())
        self.assertEqual(list(spy.call_args_list[1].kwargs["subqueries"]), ["compare 3.4.0 vs 3.4.1"])
        # Delta-enriched effective_query (e.g. "0.05 0.10") MUST NOT disable twin suppression, AND an explicit
        # caller subquery equal to effective_query MUST STILL preserve occurrence-sensitive opt-out on both routes!
        delta_enr = _TWIN_QUERY + " 0.05 0.10"
        with (mock.patch("atlas.engine.validate_delta_binding", return_value={
                "corpus_snapshot_id": "s", "source_commit_before": "a", "source_commit_after": "b"}),
              mock.patch("atlas.engine.validate_source_delta_record"),
              mock.patch("atlas.engine.build_delta_impact_query", return_value=delta_enr)):
            for kw in (
                dict(evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf"),
                dict(evidence_set=False, hybrid_bm25=True),
            ):
                with self.subTest(delta_route=kw):
                    r_delta = atlas.orient(_TWIN_QUERY, k=3, opened=[by_src["pool/copy_00.py"]],
                                           delta_record={"id": "d"}, delta_binding={"id": "b"}, **kw)
                    self.assertFalse(any(self._is_twin(p.source_id) for p in r_delta.pointers))
                    r_explicit = atlas.orient(_TWIN_QUERY, subqueries=[delta_enr], k=3,
                                              opened=[by_src["pool/copy_00.py"]],
                                              delta_record={"id": "d"}, delta_binding={"id": "b"}, **kw)
                    self.assertTrue(any(self._is_twin(p.source_id) for p in r_explicit.pointers))
        # Bounded RRF routing latency includes _ranking_eligibility preparation time.
        real_elig = Atlas._ranking_eligibility

        def slow_elig(self_a, *args, **kwargs):
            time.sleep(0.03)
            return real_elig(self_a, *args, **kwargs)

        with mock.patch.object(Atlas, "_ranking_eligibility", slow_elig):
            r_lat = atlas.orient(_TWIN_QUERY, k=3, evidence_set=True, hybrid_bm25=True,
                                 fusion_mode="bounded_rrf", opened=[by_src["pool/copy_00.py"]])
        self.assertGreaterEqual(r_lat.funnel.route_ms, 20.0)

    def test_follow_identity_and_receipts_unchanged_twin_selector_rejected_real_receipts_ambiguous(self) -> None:
        from atlas.core_read_session import CoreReadSession

        atlas, by_src, raw = self._twin_atlas()
        state = atlas.head().payload
        a, b = by_src["pool/copy_00.py"], by_src["pool/copy_01.py"]
        receipts = engine_mod._parse_opened_receipts([a])
        base_mask, base_uids, base_follow = engine_mod._verify_opened_and_follow(state, receipts, 0)
        mask, uids, follow, elig = atlas._ranking_eligibility(state, receipts, 0, query=_TWIN_QUERY)
        self.assertEqual(follow, base_follow)
        self.assertEqual(follow, (a.unit_id,))
        self.assertEqual(base_uids, {a.unit_id})
        self.assertEqual(uids, {by_src[f"pool/copy_{i:02d}.py"].unit_id for i in range(41)})
        self.assertTrue(np.array_equal(elig, state._pos_safe_mask & ~mask))
        self.assertIsNot(elig, state._pos_safe_mask)  # pin-owned arrays are never handed out mutated
        # No receipt: the no-receipt fast path hands back the pin-owned mask untouched.
        _, none_uids, none_follow, none_elig = atlas._ranking_eligibility(state, (), None, query=_TWIN_QUERY)
        self.assertEqual((none_uids, none_follow), (set(), ()))
        self.assertIs(none_elig, state._pos_safe_mask)

        r1 = atlas.orient(_TWIN_QUERY, k=3, evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf")
        sess = CoreReadSession(atlas, r1, lambda s, v, x, y: raw[s][x:y], calls=4, max_bytes=32768)
        first_twin = next(p for p in r1.pointers if self._is_twin(p.source_id))
        self.assertIsNotNone(sess.read(first_twin))
        after = sess.orient(_TWIN_QUERY, follow_id=0, k=3, evidence_set=True, hybrid_bm25=True,
                            fusion_mode="bounded_rrf")
        self.assertEqual(len(sess.core_opened), 1)  # ranking never mints a receipt for a twin
        self.assertEqual(sess.core_opened[0]["source_id"], first_twin.source_id)
        self.assertFalse([p for p in after.pointers if self._is_twin(p.source_id)])

        # An unread twin is never a follow selector, even though its bytes are identical.
        for selector in (b, b.to_dict()):
            with self.subTest(selector=type(selector).__name__), self.assertRaisesRegex(ValueError, "does not match"):
                atlas.orient(_TWIN_QUERY, k=3, evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf",
                             opened=[a], follow_id=selector)
        # Two REAL identical receipts stay two occurrences: a digest selector is ambiguous.
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            atlas.orient(_TWIN_QUERY, k=3, evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf",
                         opened=[a, b], follow_id=a.sha256)
        two = engine_mod._parse_opened_receipts([a, b])
        self.assertEqual(atlas._ranking_eligibility(state, two, 1, query=_TWIN_QUERY)[2], (b.unit_id,))

    def test_raw_derived_collision_duplicate_pages_manifest_and_partial_source(self) -> None:
        from atlas.snapshot import pointer_to_wire_dict
        from atlas.tests.test_container_custody import _docx

        para = "Same repeated paragraph text"
        enc = HashingEncoder(dim=64)
        snap = AtlasSnapshot.build_from_sources(
            [("notes.txt", b"unrelated notes about llamas\n"), ("memo.docx", _docx("Alpha intro", para, para)),
             ("raw_a.txt", para.encode()), ("raw_b.txt", para.encode())],
            enc, include_containers=True,
        )
        atlas = Atlas(snap, enc)
        state = atlas.head().payload
        ptrs = [state.pointers[int(u)] for u in state.active_ids]
        derived = sorted((p for p in ptrs if isinstance(p, engine_mod.DerivedPointer)
                          and p.derived_span_sha256 == hashlib.sha256(para.encode()).hexdigest()),
                         key=lambda p: p.unit_id)
        raw_a, raw_b = (next(p for p in ptrs if p.source_id == s) for s in ("raw_a.txt", "raw_b.txt"))
        self.assertEqual(len(derived), 2)
        bm25 = atlas._bm25_for(state)
        group = {int(bm25.sha_group[int(state.id_to_pos[p.unit_id])]) for p in (*derived, raw_a, raw_b)}
        self.assertEqual(len(group), 1)  # non-vacuous: raw and derived digests collide in ONE group

        def suppressed(opened) -> set[int]:
            return atlas._ranking_eligibility(state, engine_mod._parse_opened_receipts(opened), None,
                                              query=para)[1]

        self.assertEqual(suppressed([raw_a]), {raw_a.unit_id, raw_b.unit_id})  # raw twin only
        d_wire = pointer_to_wire_dict(derived[0])
        self.assertEqual(suppressed([d_wire]), {derived[0].unit_id})  # derived: its verified unit only
        res = atlas.orient(para, k=8, max_per_source=None, opened=[raw_a])
        self.assertTrue({d.unit_id for d in derived} <= {p.unit_id for p in res.pointers})

        # Manifest + partially opened source: version files share only their first chunk.
        head = ("# shared header section\n" + "twin_anchor_token shared_gate_payload\n" * 11).encode()
        old = head + ("# old tail section\n" + "old_tail_handler legacy_drain_queue\n" * 10).encode()
        new = head + ("# new tail section\n" + "new_tail_handler modern_drain_queue\n" * 10).encode()
        atlas2 = Atlas(AtlasSnapshot.build_from_sources(
            [("v340/runtime.py", old), ("v341/runtime.py", new)], enc, max_bytes=450, tokenizer_version=3), enc)
        st2 = atlas2.head().payload
        chunks = {(p.source_id, p.byte_start): p for p in (st2.pointers[int(u)] for u in st2.active_ids)}
        o0, o1 = chunks[("v340/runtime.py", 0)], chunks[("v340/runtime.py", len(head))]
        n0, n1 = chunks[("v341/runtime.py", 0)], chunks[("v341/runtime.py", len(head))]
        self.assertEqual(o0.sha256, n0.sha256)
        self.assertNotEqual(o1.sha256, n1.sha256)
        single = {**{k: getattr(o0, k) for k in ("source_id", "byte_start", "byte_end", "sha256", "epoch_id",
                                                 "data_version")}, "chunk_sha256s": [o0.sha256]}
        joint = {**single, "byte_end": o1.byte_end, "chunk_sha256s": [o0.sha256, o1.sha256],
                 "sha256": hashlib.sha256(f"{o0.sha256}\0{o1.sha256}".encode("ascii")).hexdigest()}
        for opened, want in (
            ([o0], {o0.unit_id, n0.unit_id}),  # partially opened source: o1 / n1 stay eligible
            ([single], {o0.unit_id, n0.unit_id}),
            ([joint], {o0.unit_id, o1.unit_id, n0.unit_id}),  # expands from constituents, never the digest
        ):
            with self.subTest(opened=opened):
                got = atlas2._ranking_eligibility(st2, engine_mod._parse_opened_receipts(opened), None,
                                                  query=_TWIN_QUERY)[1]
                self.assertEqual(got, want)

    def test_withdrawal_stale_receipts_fresh_pin_survivor_and_include_opened(self) -> None:
        from atlas.core_read_session import CoreReadSession

        atlas, by_src, raw = self._twin_atlas()
        kw = dict(k=3, evidence_set=True, hybrid_bm25=True, fusion_mode="bounded_rrf")
        r1 = atlas.orient(_TWIN_QUERY, **kw)
        opened = next(p for p in r1.pointers if self._is_twin(p.source_id))
        sess = CoreReadSession(atlas, r1, lambda s, v, x, y: raw[s][x:y], calls=4, max_bytes=32768)
        self.assertIsNotNone(sess.read(opened))
        self.assertFalse([p for p in sess.orient(_TWIN_QUERY, **kw).pointers if self._is_twin(p.source_id)])
        restored = sess.orient(_TWIN_QUERY, include_opened=True, **kw)  # fresh answer: ordinary eligibility
        self.assertTrue([p for p in restored.pointers if self._is_twin(p.source_id)])

        atlas.maintain(withdraw_sources=[opened.source_id])
        with self.assertRaisesRegex(ValueError, "stale"):
            atlas.orient(_TWIN_QUERY, opened=[opened], **kw)
        st = atlas.head().payload
        rebound = {"source_id": opened.source_id, "byte_start": opened.byte_start, "byte_end": opened.byte_end,
                   "sha256": opened.sha256, "epoch_id": int(st.epoch_id), "data_version": int(st.data_version)}
        with self.assertRaisesRegex(ValueError, "withdrawn"):
            atlas.orient(_TWIN_QUERY, opened=[rebound], **kw)
        fresh = atlas.orient(_TWIN_QUERY, **kw)  # a surviving twin is ordinary evidence on the fresh pin
        survivors = [p for p in fresh.pointers if self._is_twin(p.source_id)]
        self.assertTrue(survivors)
        self.assertNotIn(opened.source_id, [p.source_id for p in survivors])


class TestWave1cAdapterArm4IsolationAndJudge(unittest.TestCase):
    @_needs_golden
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

        # P1-10: Exact independent-review counterexamples & strict validation rejections
        bad_mutations = [
            lambda r: r["exact_triggers"][0].pop("extractor_version"),
            lambda r: r["exact_triggers"][0].__setitem__("extractor_version", "   "),
            lambda r: r["artifacts"][0].__setitem__("text_sha256", "0" * 64),
            lambda r: r["delta_ops"][0].__setitem__("byte_range", [999, 1019]),  # independent review P1-10 counterexample!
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

        # P1-10 R2: Strict deletion validation (independent-review counterexamples A & B + post-edit pre_edit_texts contract)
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

    def test_edit_context_preserves_base_facets(self):
        op = dict(doc_id="settings", old_text="120",
                  new_text="service gateway throttle budget deployment region traffic policy limits")
        with mock.patch("atlas.wave1c.validate_source_delta_record", return_value={"delta_ops": [op]}):
            for base in ("Which clients depend on gateway limits?", "check deployment;", "compare rate vs",
                         "compare gateway rate vs", "compare gateway rate vs.", "compare gateway rate versus",
                         "rate limit; queue depth", "rate limit\nqueue depth"):
                with self.subTest(base=base):
                    query = build_delta_impact_query({}, base)
                    self.assertIn("settings", query.split())
                    for split in (engine_mod._split_auto_facets, engine_mod._split_natural_subqueries):
                        self.assertEqual(len(split(query)), len(split(base)))

    def test_numeric_document_context_survives_numeric_edit(self):
        op = dict(doc_id="123", old_text="120", new_text="180")
        with mock.patch("atlas.wave1c.validate_source_delta_record", return_value={"delta_ops": [op]}):
            self.assertEqual(build_delta_impact_query({}, "check"), "check 123")

    def test_edit_query_terms_and_splitters(self):
        for old, new, expected in (
            ("120", "180", ""),
            ("RATE_LIMIT_RPS = 120", "RATE_LIMIT_RPS = 180", "RATE_LIMIT_RPS"),
            ("ordinary stale text fooBar", "current limit", "fooBar current limit"),
            ("discard ordinary deleted English prose", "", "discard ordinary deleted"),
            ("discard THRESHOLD prose", "", "THRESHOLD"),
            ("stale prose", "one two three; VS.\nfour five six versus seven? eight!\rnine vs ten",
             "one two three four five six seven eight nine ten"),
        ):
            op = dict(doc_id="settings", old_text=old, new_text=new)
            with self.subTest(old=old), mock.patch("atlas.wave1c.validate_source_delta_record",
                                                    return_value={"delta_ops": [op]}):
                query = build_delta_impact_query({}, "  check   impact ")
                self.assertEqual(query, ("check impact settings " + expected).strip())
                self.assertFalse(engine_mod._split_auto_facets(query))
                self.assertFalse(engine_mod._split_natural_subqueries(query))

    def test_value_edit_numerics_and_numeric_secret_guard(self):
        def query(*ops, base="check"):
            with mock.patch("atlas.wave1c.validate_source_delta_record", return_value={"delta_ops": list(ops)}):
                return build_delta_impact_query({}, base)

        def value_edit(old, new, doc_id="settings"):
            return dict(doc_id=doc_id, old_text=old, new_text=new, mutation_kind="value_edit")

        # value_edit: old identifiers + only the NEW value; decimals stay whole.
        self.assertEqual(query(value_edit("rate = 0.05", "rate = 0.10")), "check settings rate 0.10")
        self.assertEqual(query(value_edit("TIMEOUT = 30", "TIMEOUT = 60")), "check settings TIMEOUT 60")
        self.assertEqual(query(value_edit("120", "180", doc_id="cfg")), "check cfg 180")
        self.assertEqual(query(value_edit("120", "180", doc_id="123")), "check 123 180")
        # Golden-shaped op (portable copy of the fixture's value_edit): `120` never enters the query.
        golden = query(value_edit("RATE_LIMIT_RPS = 120", "RATE_LIMIT_RPS = 180", doc_id="doc_src"), base="ingress")
        self.assertEqual(golden, "ingress doc_src RATE_LIMIT_RPS 180")
        self.assertNotIn("120", golden.split())
        # Old numerics are a fallback ONLY with zero identifiers and zero new numerics.
        self.assertEqual(query(value_edit("120", "")), "check settings 120")
        self.assertEqual(query(value_edit("LIMIT = 120", "")), "check settings LIMIT")
        # Benign multi-number edits survive whole (ordinary decimals are values, not run fragments).
        self.assertEqual(query(value_edit("rates", "0.05 0.10 30 60")), "check settings 0.05 0.10 30 60")
        # Numeric admission is scoped strictly to value_edit.
        for kind in (None, "delete", "negation"):
            op = dict(value_edit("TIMEOUT = 30", "TIMEOUT = 60"))
            op.pop("mutation_kind") if kind is None else op.update(mutation_kind=kind)
            with self.subTest(kind=kind):
                self.assertEqual(query(op), "check settings TIMEOUT")
        secret_shape = r"(?<!\d)\d{3}[-_ ]\d{2}[-_ ]\d{4}(?!\d)|\d{9,}|6789|4111"
        # SSN / card / long / dotted digit runs: the field contributes no digit-bearing token.
        for secret in ("123-45-6789", "123_45_6789", "123 45 6789", "123.45 6789", "123456789", "12.345.678.9",
                       "x_123456789", "4111 1111 1111 1111", "4111-1111-1111-1111", "4111.1111 1111 1111",
                       "123456.789", "123 - 45 - 6789", "123  45  6789", "1234.56-789", "1234.56 - 789"):
            with self.subTest(secret=secret):
                q = query(value_edit("owner = 1", f"owner = {secret} 42"))
                self.assertNotRegex(q, secret_shape)
                # The failing new field yields no digits; with no identifier and no new value the
                # old value is the permitted fallback.
                self.assertEqual(q, "check settings owner 1")
                self.assertIn("42", query(value_edit(f"owner = {secret}", "owner = 42")).split())
        # A failing field drops digit-bearing identifiers for every mutation kind.
        self.assertEqual(query(dict(doc_id="settings", old_text="x_123456789 = 1", new_text="KEEP_ME = 1")),
                         "check settings KEEP_ME")
        # doc_id and base_query are custody-checked whole too (every path, incl. the fallback).
        for doc_id in ("123-45-6789", "x_123456789", "4111-1111-1111-1111"):
            with self.subTest(doc_id=doc_id):
                q = query(value_edit("A_KEY = 1", "A_KEY = 2", doc_id=doc_id))
                self.assertNotRegex(q, secret_shape)
                self.assertTrue(q.startswith("check") and "A_KEY" in q.split())
        self.assertEqual(query(value_edit("A_KEY = 1", "A_KEY = 2"), base="owner 123-45-6789 policy"),
                         "owner policy settings A_KEY 2")
        self.assertEqual(query(dict(doc_id="123-45-6789", old_text="owner 123456789 removed", new_text=""),
                               base="find 123456789"), "find owner removed")
        # The composed string is re-checked: values that only form a >= 9-digit run once joined are
        # withdrawn together (base, doc_id and identifier context survive).
        joined = query(value_edit("A_LIMIT = 1", "A_LIMIT = 1234"), value_edit("B = 1", "B = 56789"))
        self.assertEqual(joined, "check settings A_LIMIT")  # `1234 56789` = 9 joined digits
        for text in ("0.05 0.10 30 60", "0.05  0.10  30  60", "rate 0.05 0.10 timeout 30 60", "v1.2.3",
                     "12.5 3.25 0.001 60", "rate 0.05.", "0.05 - 0.10"):
            self.assertFalse(wave1c_mod._has_numeric_secret(text), text)
        for text in ("123-45-6789", "123 45 6789", "123.45 6789", "123.45.6789", "id 123456789", "x_123456789",
                     "12.345.678.9", "4111 1111 1111 1111", "4111.1111 1111 1111", "3782-822463-10005",
                     "1234 5678 9", "192.168.100.200", "123456.789", "12345.6789", "123456.789012",
                     # multi-char separator runs and decimals joined to a further digit run
                     "123 - 45 - 6789", "123  45  6789", "123 _ 45 . 6789", "4111 - 1111 - 1111 - 1111",
                     "1234.56-789", "1234.56_789", "1234.56.789", "123-1234.56", "1234.56 - 789"):
            self.assertTrue(wave1c_mod._has_numeric_secret(text), text)
        # Benign spaced multi-number edits still survive whole after separator canonicalization.
        self.assertEqual(query(value_edit("rates", "0.05  0.10  30  60")), "check settings 0.05 0.10 30 60")

    def test_custody_safe_query_empty_fallback_is_checked(self):
        compose = wave1c_mod._custody_safe_query
        with mock.patch("atlas.wave1c._query_custody_safe", side_effect=lambda q: q == "") as guard:
            self.assertEqual(compose("check 123-45-6789", [("42", True)]), "")
        self.assertEqual(guard.call_args_list[-1], mock.call(""))  # the empty fallback is guarded too
        with mock.patch("atlas.wave1c._query_custody_safe", return_value=False):
            with self.assertRaises(RuntimeError):
                compose("check", [("42", True)])

    def test_pin_digest_cache_never_survives_replace(self):
        enc = HashingEncoder(dim=32)
        atlas = Atlas(AtlasSnapshot.build_from_sources(
            [("a.txt", b"alpha ledger\n"), ("b.txt", b"beta ledger\n")], enc, tokenizer_version=3), enc)
        state = atlas.head().payload
        self.assertIsNone(state._pin_digest_cache)
        digest = wave1c_mod.pin_state_digest(state)
        self.assertEqual(state._pin_digest_cache, digest)
        self.assertEqual(digest, wave1c_mod._compute_pin_digest(state))
        with mock.patch.object(wave1c_mod, "_compute_pin_digest", side_effect=AssertionError("recomputed")):
            self.assertEqual(wave1c_mod.pin_state_digest(state), digest)  # cached once
        bumped = dataclasses.replace(state, data_version=state.data_version + 1)
        self.assertIsNone(bumped._pin_digest_cache)  # init=False: never copied by replace()
        self.assertNotEqual(wave1c_mod.pin_state_digest(bumped), digest)
        uid = int(state.active_ids[0])
        moved = dataclasses.replace(state, pointers={**state.pointers, uid: dataclasses.replace(
            state.pointers[uid], byte_end=state.pointers[uid].byte_end + 1)})
        self.assertNotEqual(wave1c_mod.pin_state_digest(moved), digest)
        self.assertNotIn("_pin_digest_cache", repr(state))
        cache_field = next(f for f in dataclasses.fields(state) if f.name == "_pin_digest_cache")
        self.assertEqual((cache_field.init, cache_field.compare, cache_field.repr), (False, False, False))
        # Arbitrary duck-typed states are hashed afresh, never cached.
        duck = mock.Mock(epoch_id=state.epoch_id, data_version=state.data_version,
                         active_ids=state.active_ids, pointers=state.pointers)
        self.assertEqual(wave1c_mod.pin_state_digest(duck), digest)

    def test_pin_digest_cold_cache_computed_once_under_concurrency(self):
        enc = HashingEncoder(dim=32)
        state = Atlas(AtlasSnapshot.build_from_sources(
            [("a.txt", b"alpha ledger\n")], enc, tokenizer_version=3), enc).head().payload
        real, calls, barrier = wave1c_mod._compute_pin_digest, [], threading.Barrier(2)

        def slow(st):
            calls.append(threading.get_ident())
            time.sleep(0.2)  # both threads are past the lock-free fast path before the cache is set
            return real(st)

        def call(out):
            barrier.wait()
            out.append(wave1c_mod.pin_state_digest(state))

        results: list[str] = []
        with mock.patch.object(wave1c_mod, "_compute_pin_digest", side_effect=slow):
            threads = [threading.Thread(target=call, args=(results,)) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(len(calls), 1)
        self.assertEqual(results, [real(state)] * 2)

    @_needs_golden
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

        result, observed = orient_wave1c_with_provenance(atlas, "ingress", rec, delta_binding=binding)
        self.assertEqual(observed, [p["to_doc_id"] for p in rec["observed_provenance"]])
        # The golden op is a value_edit: the old identifier and only the NEW value are admitted.
        self.assertTrue({"RATE_LIMIT_RPS", "180"} <= set(result.query.split()))
        self.assertNotIn("120", result.query.split())
        ranked, _ = orient_wave1c_with_provenance(
            atlas, "ingress", rec, delta_binding=binding, k=8, evidence_set=True, hybrid_bm25=True,
            folder_diversity=True, fusion_mode="bounded_rrf")
        self.assertEqual([p.source_id for p in ranked.pointers].index("doc_hist") + 1, 5)  # old value withheld
        with self.assertRaises(ValueError):
            orient_wave1c_with_provenance(atlas, "ingress", rec, delta_binding=unrelated_binding)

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

    @_needs_golden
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
