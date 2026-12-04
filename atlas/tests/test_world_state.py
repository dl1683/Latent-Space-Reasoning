"""CPU verification of the (G, P) world-state compiler, set-witness router, and artifact custody."""
from __future__ import annotations

import copy
import dataclasses
import math
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from atlas import HashingEncoder
from atlas.snapshot import AtlasSnapshot
from atlas import world_state
from atlas.world_state import (
    BoundLatentBank,
    LatentWitnessRouter,
    SetWitnessRouter,
    StaleWorldStateError,
    WorldStateArtifact,
    WorldStateCompiler,
    WorldStateIntegrityError,
    assign_witnesses,
    export_numpy_latent_router,
    export_numpy_router,
    grouped_latent_d_gradients,
    grouped_step_gradients,
    hungarian_set_loss,
    module_digest,
    snapshot_input_digest,
)


def _dense_reference(comp: WorldStateCompiler, D: np.ndarray):
    """Dense (non-streaming) FP64 Pass 1 -> interact -> Pass 2 with the same weights."""
    c = copy.deepcopy(comp).double()
    with torch.no_grad():
        x = torch.as_tensor(D, dtype=torch.float64)
        scale = 1.0 / (math.sqrt(c.dim) * c.tau)
        G0 = torch.softmax(c.slot_queries @ c.W_k(x).T * scale, dim=1) @ c.W_v(x)
        logits = c.W_q2(c.interact(G0)) @ c.W_k2(x).T * scale
        G = torch.softmax(logits, dim=1) @ c.W_v2(x)
        aff = logits.T.numpy()
        P_idx = np.argsort(-aff, axis=1, kind="stable")[:, : c.link_budget]
        v = np.take_along_axis(aff, P_idx, axis=1)
        e = np.exp(v - v.max(axis=1, keepdims=True))
        P_val = e / e.sum(axis=1, keepdims=True)
        if c.p_norm == "slot":
            col = np.zeros(c.n_slots)
            np.add.at(col, P_idx.ravel(), P_val.ravel())
            P_val = P_val / col[P_idx]
    return G0.numpy(), G.numpy(), P_idx, P_val


def _dense_differentiable(c: WorldStateCompiler, x: torch.Tensor):
    """Naive dense per-row-projection compile (autograd-enabled): the pre-folding formulation."""
    scale = 1.0 / (math.sqrt(c.dim) * c.tau)
    G0 = torch.softmax(c.slot_queries @ c.W_k(x).T * scale, dim=1) @ c.W_v(x)
    logits = c.W_q2(c.interact(G0)) @ c.W_k2(x).T * scale
    G = torch.softmax(logits, dim=1) @ c.W_v2(x)
    aff = logits.T
    P_idx = torch.sort(aff.detach(), dim=1, descending=True, stable=True).indices[:, : c.link_budget]
    P_val = torch.softmax(aff.gather(1, P_idx), dim=1)
    if c.p_norm == "slot":
        col = P_val.new_zeros(c.n_slots).scatter_add(0, P_idx.reshape(-1), P_val.reshape(-1))
        P_val = P_val / col[P_idx]
    return G, P_idx, P_val


def _dense_assign(scores: np.ndarray, null: np.ndarray):
    B = scores.shape[0]
    nulls = np.full((B, B), -np.inf)
    np.fill_diagonal(nulls, null)
    cost = np.hstack([scores, nulls])
    r, c = linear_sum_assignment(cost, maximize=True)
    real = c < scores.shape[1]
    return float(cost[r, c].sum()), set(c[real].tolist()), int((~real).sum())


class _CountingCorpus:
    """Sliceable stand-in for D that counts reads and can be locked to forbid any further read."""

    def __init__(self, D: np.ndarray) -> None:
        self.D, self.reads, self.locked = D, 0, False

    def __len__(self) -> int:
        return len(self.D)

    def __getitem__(self, s):
        if self.locked:
            raise AssertionError("D read after compile")
        self.reads += 1
        return self.D[s]


def _stub_snapshot(X: np.ndarray, encoder_id: str = "stub-enc"):
    ptr = lambda u: SimpleNamespace(source_id=f"s{u % 97}", byte_start=u, byte_end=u + 1, sha256="0" * 64)
    return SimpleNamespace(epoch_id=1, data_version=1, encoder_id=encoder_id, dim=X.shape[1],
                           active_ids=set(range(len(X))), _pointer_at=ptr, _raw_x=X)


class TestCompilerStreaming(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.D = np.random.default_rng(0).standard_normal((257, 16)).astype(np.float32)

    def test_dense_fp64_parity_permutation_and_chunk_invariance(self):
        for interact in (True, False):
            for p_norm in ("window", "slot"):
                with self.subTest(slot_interact=interact, p_norm=p_norm):
                    torch.manual_seed(1)
                    comp = WorldStateCompiler(dim=16, n_slots=8, link_budget=3, n_heads=4,
                                              slot_interact=interact, p_norm=p_norm)
                    G0_ref, G_ref, Pi_ref, Pv_ref = _dense_reference(comp, self.D)
                    perm = np.random.default_rng(2).permutation(len(self.D))
                    with torch.no_grad():
                        for cs in (1, 7, 64, 1000):
                            for rows in (np.arange(len(self.D)), perm):
                                G0 = comp.pass1(self.D[rows], cs).numpy()
                                G, Pi, Pv = (t.numpy() for t in comp.compile(self.D[rows], cs))
                                self.assertLess(np.abs(G0 - G0_ref).max(), 1e-5)
                                self.assertLess(np.abs(G - G_ref).max(), 1e-5)
                                np.testing.assert_array_equal(Pi, Pi_ref[rows])
                                self.assertLess(np.abs(Pv - Pv_ref[rows]).max(), 1e-5)

    def test_folded_stream_gradients_match_naive_dense_fp64(self):
        # Every compiler parameter AND input gradient of the folded (q_k = Q W_k, W_v after the
        # reduction) streaming compile equals the naive dense per-row-projection reference.
        for interact, p_norm in ((True, "window"), (True, "slot"), (False, "window")):
            torch.manual_seed(21)
            comp = WorldStateCompiler(dim=16, n_slots=8, link_budget=3, n_heads=4,
                                      slot_interact=interact, p_norm=p_norm).double()
            D = torch.randn(45, 16, dtype=torch.float64)
            wG, wP = torch.randn(8, 16, dtype=torch.float64), torch.randn(45, 3, dtype=torch.float64)
            ref_mod = copy.deepcopy(comp)
            x_ref = D.clone().requires_grad_(True)
            G_r, Pi_r, Pv_r = _dense_differentiable(ref_mod, x_ref)
            ((G_r * wG).sum() + (Pv_r * wP).sum()).backward()
            ref = {n: p.grad for n, p in ref_mod.named_parameters()}
            for ck in (False, True):
                with self.subTest(slot_interact=interact, p_norm=p_norm, checkpoint_chunks=ck):
                    comp.zero_grad(set_to_none=True)
                    x = D.clone().requires_grad_(True)
                    G, Pi, Pv = comp.compile(x, 7, checkpoint_chunks=ck)
                    ((G * wG).sum() + (Pv * wP).sum()).backward()
                    torch.testing.assert_close(G.detach(), G_r.detach(), rtol=1e-11, atol=1e-12)
                    self.assertTrue(torch.equal(Pi, Pi_r))
                    torch.testing.assert_close(Pv.detach(), Pv_r.detach(), rtol=1e-11, atol=1e-12)
                    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-9, atol=1e-11)
                    self.assertTrue(torch.any(x.grad != 0))
                    for n, p in comp.named_parameters():
                        if ref[n] is None:
                            self.assertTrue(p.grad is None or not torch.any(p.grad != 0), n)
                            continue
                        torch.testing.assert_close(p.grad, ref[n], rtol=1e-9, atol=1e-11, msg=n)
                    for n in ("slot_queries", "W_k.weight", "W_v.weight", "log_tau", "W_q2.weight",
                              "W_k2.weight", "W_v2.weight"):
                        self.assertTrue(torch.any(dict(comp.named_parameters())[n].grad != 0), n)

    def test_near_tie_postings_follow_dense_order(self):
        # Slot affinities separated by 1e-9 relative (plus one EXACT duplicate slot pair) must post
        # in the dense FP64 order: folding q_k = Q W_k never flips a near tie, exact ties keep the
        # lowest slot, and the result is chunk-size invariant.
        torch.manual_seed(22)
        K, d, L, delta = 6, 8, 4, 1e-9
        comp = WorldStateCompiler(dim=d, n_slots=K, link_budget=L, n_heads=2, slot_interact=False).double()
        u = torch.randn(d, dtype=torch.float64)
        # score_j = mult_j * (u . W_k x): slots 2 and 3 are bit-identical (exact tie)
        mult = torch.tensor([1.0, 1.0 + delta, 1.0 + 2 * delta, 1.0 + 2 * delta, 1.0 + 3 * delta, 1.0 - delta],
                            dtype=torch.float64)
        with torch.no_grad():
            comp.slot_queries.copy_(mult[:, None] * u[None, :])
        D = np.random.default_rng(22).standard_normal((31, d))
        x = torch.as_tensor(D)
        with torch.no_grad():
            base = x @ comp.W_k.weight.T @ u  # [N] per-row sign decides the order
            naive = (comp.slot_queries @ comp.W_k(x).T).T  # [N, K] dense per-row-projection affinity
        self.assertGreater(float(base.abs().min()), 1e-3)  # no row is itself a near-zero cancellation
        dense_order = np.argsort(-naive.numpy(), axis=1, kind="stable")[:, :L]
        expect = np.array([[4, 2, 3, 1] if b > 0 else [5, 0, 1, 2] for b in base.tolist()])
        self.assertTrue(np.any(base.numpy() > 0) and np.any(base.numpy() < 0))
        np.testing.assert_array_equal(dense_order, expect)
        for cs in (1, 3, 31):  # folded keys inside _stream, postings over the slot queries themselves
            with torch.no_grad():
                _, Pi, _ = comp._stream(D, comp.slot_queries, comp.W_k, comp.W_v, cs, L)
            np.testing.assert_array_equal(Pi.numpy(), expect)

    def test_pass1_state_projected_coordinates_survive_value_cancellation(self):
        # Codex counterexample: rows (A, -A) and (A, -A + 128) under W_v = [1, 1] project to values
        # 0 and 128. Withdrawing (A, -A) must leave exactly 128. Unprojected accumulation rounds the
        # 128 away (|x| mass stays ~2A, so no guard could notice); projected accumulation is exact.
        A = 2.0**60
        self.assertEqual((-A + 128.0) + A, 128.0)  # -A + 128 is exactly representable in float64
        comp = WorldStateCompiler(dim=2, n_slots=1, link_budget=1, n_heads=1, slot_interact=False).double()
        with torch.no_grad():
            comp.slot_queries.zero_()  # even attention weights
            comp.W_k.weight.copy_(torch.eye(2, dtype=torch.float64))
            comp.W_v.weight.fill_(1.0)  # each output coordinate is x0 + x1
        D = np.array([[A, -A], [A, -A + 128.0]])
        st = comp.pass1_state(D, 1)
        self.assertTrue(st.update_additive(drop_D=D[:1]))
        self.assertFalse(st.needs_recompute)
        np.testing.assert_array_equal(st.G0().numpy(), [[128.0, 128.0]])
        np.testing.assert_array_equal(comp.pass1_state(D[1:], 1).G0().numpy(), [[128.0, 128.0]])
        # The same withdrawal in unprojected coordinates silently returns 0, not 128.
        unproj = (D[0] + D[1]) - D[0]
        self.assertEqual(float(unproj.sum()), 0.0)

    def test_pooled_control_has_no_slot_interaction(self):
        comp = WorldStateCompiler(dim=16, n_slots=8, link_budget=2, n_heads=4, slot_interact=False)
        G0 = torch.randn(8, 16)
        self.assertTrue(torch.equal(comp.interact(G0), G0))
        self.assertFalse(any("mixer" in n for n, _ in comp.named_parameters()))

    def test_tied_affinities_pick_lowest_slots(self):
        comp = WorldStateCompiler(dim=16, n_slots=8, link_budget=3, n_heads=4)
        with torch.no_grad():
            _, Pi, Pv = comp.compile(np.zeros((5, 16), np.float32), 2)
        np.testing.assert_array_equal(Pi.numpy(), np.tile([0, 1, 2], (5, 1)))
        np.testing.assert_allclose(Pv.numpy(), 1 / 3, atol=1e-7)

    def test_update_additive_parity(self):
        comp = WorldStateCompiler(dim=16, n_slots=8, link_budget=3, n_heads=4)
        D = self.D
        st = comp.pass1_state(D[:200], 33)
        self.assertTrue(st.update_additive(add_D=D[200:], drop_D=D[10:40]))
        keep = np.concatenate([D[:10], D[40:]])
        fresh64 = comp.pass1_state(keep, 1000).G0()
        np.testing.assert_allclose(st.G0().numpy(), fresh64.numpy(), atol=1e-10)
        with torch.no_grad():
            self.assertLess(np.abs(st.G0().numpy() - comp.pass1(keep, 50).numpy()).max(), 1e-5)
            G_inc = comp.compile(keep, 50, g0=st.G0()).G.numpy()
            self.assertLess(np.abs(G_inc - comp.compile(keep, 50).G.numpy()).max(), 1e-5)

    def test_dominant_row_removal_flags_recompute(self):
        comp = WorldStateCompiler(dim=16, n_slots=8, link_budget=3, n_heads=4)
        D = self.D.copy()
        D[3] *= 400.0  # dominates the softmax of every slot it aligns with
        st = comp.pass1_state(D, 64)
        before = st.G0().clone()
        self.assertFalse(st.update_additive(drop_D=D[3:4]))
        self.assertTrue(st.needs_recompute)
        with self.assertRaises(RuntimeError):
            st.G0()
        self.assertFalse(st.update_additive(add_D=D[:1]))
        st2 = comp.pass1_state(np.delete(D, 3, axis=0), 64)  # clean fallback
        self.assertTrue(torch.all(torch.isfinite(st2.G0())))
        self.assertFalse(torch.allclose(st2.G0(), before))

    def test_numerator_cancellation_flags_recompute(self):
        # Even attention weights (q = 0), values [2**60, 1]: 2**60 + 1 rounds to 2**60 in float64,
        # so subtracting the dropped row silently leaves num = 0 although the true G0 is 1.
        comp = WorldStateCompiler(dim=1, n_slots=1, link_budget=1, n_heads=1, slot_interact=False).double()
        with torch.no_grad():
            comp.slot_queries.zero_()
            comp.W_k.weight.fill_(1.0)
            comp.W_v.weight.fill_(1.0)
        D = np.array([[2.0**60], [1.0]])
        st = comp.pass1_state(D, 1)
        den_before, num_before = st.den.clone(), st.num.clone()
        self.assertFalse(st.update_additive(drop_D=D[:1]))
        self.assertTrue(st.needs_recompute)
        with self.assertRaises(RuntimeError):  # never a silent G0 = 0
            st.G0()
        self.assertTrue(torch.equal(st.den, den_before) and torch.equal(st.num, num_before))  # rolled back
        self.assertGreater(float(den_before[0] - st._logits_values(D[:1])[0].exp().sum()), 0.4 * float(den_before[0]))
        np.testing.assert_allclose(comp.pass1_state(D[1:], 1).G0().numpy(), [[1.0]])  # recompute is exact
        # Staged drops: each step alone keeps ~2.4e-4 of the PRE-DROP mass, but the 1 was already
        # rounded away at absorb; the high-water mark must catch it before G0 goes wrong.
        D6 = np.array([[2.0**e] for e in (60, 48, 36, 24, 12, 0)])
        st6 = comp.pass1_state(D6, 2)
        ok = [st6.update_additive(drop_D=D6[i : i + 1]) for i in range(5)]
        self.assertIn(False, ok)
        self.assertTrue(st6.needs_recompute)
        with self.assertRaises(RuntimeError):
            st6.G0()

    def test_pass1_state_isolated_from_live_weight_edits(self):
        comp = WorldStateCompiler(dim=16, n_slots=8, link_budget=3, n_heads=4).double()  # .to(f64) is a no-op
        frozen = copy.deepcopy(comp)
        D = self.D.astype(np.float64)
        st = comp.pass1_state(D[:150], 33)
        for t, live in ((st.q, comp.slot_queries), (st.w_k, comp.W_k.weight), (st.w_v, comp.W_v.weight)):
            self.assertNotEqual(t.data_ptr(), live.data_ptr())
        with torch.no_grad():
            comp.slot_queries.mul_(3.0).add_(1.0)
            comp.W_k.weight.mul_(-2.0)
            comp.W_v.weight.add_(5.0)
            comp.log_tau.fill_(2.0)
        self.assertTrue(st.update_additive(add_D=D[150:], drop_D=D[:20]))
        ref = frozen.pass1_state(D[20:], 1000).G0()
        np.testing.assert_allclose(st.G0().numpy(), ref.numpy(), atol=1e-10)
        self.assertFalse(torch.allclose(comp.pass1_state(D[20:], 1000).G0(), ref))


class TestSetAssignment(unittest.TestCase):
    def test_single_mixture_counterexample(self):
        # Slot rows over handles (A, B, C): slot0 = (5/8, 0, 3/8), slot1 = (0, 5/8, 3/8).
        art = WorldStateArtifact(
            G=np.zeros((2, 4), np.float16), P_idx=np.array([[0, 1], [1, 0], [0, 1]], np.uint16),
            P_val=np.array([[5 / 8, 0], [5 / 8, 0], [3 / 8, 3 / 8]], np.float16),
            unit_ids=np.array([10, 11, 12], np.int64), active_mask=np.ones(3, np.bool_), meta={})
        P = art.posting_matrix().toarray()  # [handles, slots]
        for a in np.linspace(0, 1, 401):  # every single mixture ranks C above A or B
            s = P @ np.array([a, 1 - a])
            self.assertGreaterEqual(s[2], min(s[0], s[1]))
        alpha = np.eye(2)
        torch_router = SetWitnessRouter(dim=4, n_witness=2, n_heads=1, single_mixture=True)
        with torch.no_grad():
            pooled, _ = torch_router(torch.randn(4), torch.randn(2, 4))
        self.assertTrue(torch.allclose(pooled[0], pooled[1]))
        single = (P @ alpha.mean(axis=0)).reshape(-1)
        top2 = np.lexsort((np.arange(3), -single))[:2]
        self.assertEqual(set(art.unit_ids[top2].tolist()), {10, 12})  # C=3/8 beats B=5/16
        pooled_got = assign_witnesses(np.tile(single, (2, 1)), np.full(2, -1e9), art.unit_ids)
        self.assertEqual(set(pooled_got.unit_ids.tolist()), {10, 12})
        self.assertAlmostEqual(pooled_got.total, 3 / 8 + 5 / 16)  # 11/16 < 5/4
        got = assign_witnesses((P @ alpha.T).T, np.full(2, -1e9), art.unit_ids)
        self.assertEqual(set(got.unit_ids.tolist()), {10, 11})
        self.assertAlmostEqual(got.total, 5 / 4)
        self.assertEqual(got.n_abstain, 0)

    def test_top_b_union_matches_dense_hungarian(self):
        rng = np.random.default_rng(7)
        for trial in range(300):
            B = int(rng.integers(1, 7))
            N = int(rng.integers(1, 40))
            tied = trial % 2 == 0
            scores = rng.integers(0, 4, (B, N)).astype(float) if tied else rng.standard_normal((B, N))
            active = rng.random(N) > 0.3
            if trial % 5 == 0:
                active[:] = False
                active[: max(0, B - 1)] = True  # n_active < B
            scores[:, ~active] = -np.inf
            null = rng.integers(0, 4, B).astype(float) if tied else rng.standard_normal(B)
            got = assign_witnesses(scores, null)
            total, rows, n_null = _dense_assign(scores, null)
            with self.subTest(trial=trial):
                self.assertAlmostEqual(got.total, total, places=9)
                self.assertTrue(np.all(active[got.rows]))
                self.assertEqual(len(set(got.rows.tolist())), got.rows.size)
                self.assertEqual(got.rows.size + got.n_abstain, B)
                if not tied:
                    self.assertEqual(set(got.rows.tolist()), rows)
                    self.assertEqual(got.n_abstain, n_null)

    def test_witness_tie_break_lowest_handle(self):
        scores = np.zeros((3, 10))
        scores[:, [0, 1]] = -np.inf
        got = assign_witnesses(scores, np.full(3, -1.0))
        self.assertEqual(got.rows.tolist(), [2, 3, 4])

    def test_private_nulls_only_for_their_own_witness(self):
        scores = np.array([[5.0, 1.0], [4.0, 0.5], [3.0, 0.2]])
        got = assign_witnesses(scores, np.array([-9.0, 2.0, 2.5]))
        self.assertEqual(got.abstained, (1, 2))
        self.assertEqual(got.rows.tolist(), [0])
        self.assertAlmostEqual(got.total, 5.0 + 2.0 + 2.5)


class TestProvenanceAndCustody(unittest.TestCase):
    def _snap(self):
        enc = HashingEncoder(dim=32)
        span = b"identical shared span body\n"
        return AtlasSnapshot.build_from_sources(
            [("a.txt", span), ("b.txt", span), ("c.txt", b"other content about gateways\n"),
             ("d.txt", b"ledger reconciliation notes\n")], enc, min_bytes=1)

    def _artifact(self, snap):
        torch.manual_seed(3)
        comp = WorldStateCompiler(dim=32, n_slots=6, link_budget=2, n_heads=4)
        ids = sorted(snap.active_ids)
        with torch.no_grad():
            compiled = comp.compile(snap._raw_x[ids], 2)
        return WorldStateArtifact.bind(snap, compiled, ids, comp)

    def test_identical_spans_stay_distinct_and_withdraw_independently(self):
        snap = self._snap()
        p0, p1 = snap._pointer_at(0), snap._pointer_at(1)
        self.assertEqual(p0.sha256, p1.sha256)
        self.assertNotEqual(p0.source_id, p1.source_id)
        art = self._artifact(snap)
        self.assertEqual(art.unit_ids.tolist(), [0, 1, 2, 3])
        router = SetWitnessRouter(dim=32, n_witness=4, n_heads=4).eval()
        both = router.route(np.ones(32, np.float32), art)
        self.assertEqual(both.rows.size + both.n_abstain, 4)
        with torch.no_grad():
            a0, _ = router(torch.zeros(32), torch.from_numpy(art.G.astype(np.float32)))
            s0 = router.handle_logits(a0, torch.from_numpy(art.P_idx.astype(np.int64)),
                                      torch.from_numpy(art.P_val.astype(np.float32)), torch.from_numpy(art.active_mask))
        self.assertTrue(torch.all(torch.isfinite(s0[:, [0, 1]])))  # both aliases live before withdrawal
        self.assertEqual(art.withdraw_units([1]), 1)
        self.assertEqual(art.withdraw_units([1]), 0)
        self.assertEqual(art.active_mask.tolist(), [True, False, True, True])
        for seed in range(5):
            got = router.route(np.random.default_rng(seed).standard_normal(32).astype(np.float32), art)
            self.assertNotIn(1, got.unit_ids.tolist())
        alpha, _ = router(torch.zeros(32), torch.from_numpy(art.G.astype(np.float32)))
        s = router.handle_logits(alpha, torch.from_numpy(art.P_idx.astype(np.int64)),
                                 torch.from_numpy(art.P_val.astype(np.float32)), torch.from_numpy(art.active_mask))
        self.assertTrue(torch.all(torch.isinf(s[:, 1])) and torch.all(torch.isfinite(s[:, [0, 2, 3]])))
        with self.assertRaises(KeyError):
            art.withdraw_units([99])

    def test_stale_artifact_rejected_after_snapshot_update(self):
        snap = self._snap()
        art = self._artifact(snap)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ws.npz"
            art.save(path)
            WorldStateArtifact.load(path, snapshot=snap)  # current generation loads
            snap.maintain(withdraw_sources=["b.txt"])
            self.assertEqual(sorted(snap.active_ids), [0, 2, 3])
            with self.assertRaises(StaleWorldStateError):
                WorldStateArtifact.load(path, snapshot=snap)
            with self.assertRaises(StaleWorldStateError):
                art.validate_against_snapshot(snap)
        # Doctored: metadata re-pointed at the new generation, retired unit 1 still live.
        from atlas.mcp_orient import snapshot_content_digest
        art.meta.update(data_version=int(snap.data_version), snapshot_sha256=snapshot_content_digest(snap),
                        snapshot_input_sha256=snapshot_input_digest(snap))
        with self.assertRaisesRegex(StaleWorldStateError, "retired units still active: \\[1\\]"):
            art.validate_against_snapshot(snap)
        # Tombstoning masks unit 1 at once, but G still carries its content: relabeling the
        # tombstoned artifact for the post-withdrawal generation must be rejected, also after a
        # save/load round trip.
        art.withdraw_units([1])
        self.assertTrue(art.tombstoned_dirty)
        self.assertEqual(art.retired_unit_ids.tolist(), [1])
        router = SetWitnessRouter(dim=32, n_witness=4, n_heads=4).eval()
        for seed in range(5):
            got = router.route(np.random.default_rng(seed).standard_normal(32).astype(np.float32), art)
            self.assertNotIn(1, got.unit_ids.tolist())
        with self.assertRaisesRegex(StaleWorldStateError, "tombstoned units \\[1\\]"):
            art.validate_against_snapshot(snap)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "relabeled.npz"
            art.save(path)
            self.assertTrue(WorldStateArtifact.load(path).tombstoned_dirty)
            with self.assertRaisesRegex(StaleWorldStateError, "tombstoned"):
                WorldStateArtifact.load(path, snapshot=snap)
        # A fresh compile over the surviving units binds and validates.
        fresh = self._artifact(snap)
        self.assertEqual(fresh.unit_ids.tolist(), [0, 2, 3])
        self.assertFalse(fresh.tombstoned_dirty)
        fresh.validate_against_snapshot(snap)
        with self.assertRaises(StaleWorldStateError):
            WorldStateArtifact.bind(snap, (art.G, art.P_idx, art.P_val), [0, 1, 2, 3], "x")
        with self.assertRaisesRegex(ValueError, "compiled rows"):  # extra (retired) compiled row
            WorldStateArtifact.bind(snap, (art.G, art.P_idx, art.P_val), [0, 2, 3], "x")

    def test_tampering_fails_closed(self):
        snap = self._snap()
        art = self._artifact(snap)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ws.npz"
            art.save(path)
            raw = bytearray(path.read_bytes())
            raw[len(raw) // 2] ^= 0xFF
            bad = Path(td) / "flip.npz"
            bad.write_bytes(bytes(raw))
            with self.assertRaises(WorldStateIntegrityError):
                WorldStateArtifact.load(bad)
            with open(path, "rb") as f, np.load(f, allow_pickle=False) as z:
                arrays = {k: z[k].copy() for k in z.files}
            arrays["P_val"][0, 0] = np.float16(0.123)
            sem = Path(td) / "semantic.npz"
            with open(sem, "wb") as f:
                np.savez(f, **arrays)
            with self.assertRaisesRegex(WorldStateIntegrityError, "SHA-256"):
                WorldStateArtifact.load(sem)
            self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["flip.npz", "semantic.npz", "ws.npz"])

    def test_compiler_digest_covers_config(self):
        torch.manual_seed(4)
        a = WorldStateCompiler(dim=32, n_slots=6, link_budget=2, n_heads=4)
        b = WorldStateCompiler(dim=32, n_slots=6, link_budget=2, n_heads=8)
        b.load_state_dict(a.state_dict())  # n_heads leaves every weight shape unchanged
        sa, sb = a.state_dict(), b.state_dict()
        self.assertEqual(sa.keys(), sb.keys())
        self.assertTrue(all(torch.equal(sa[k], sb[k]) for k in sa))
        self.assertNotEqual(module_digest(a), module_digest(b))
        c = WorldStateCompiler(dim=32, n_slots=6, link_budget=2, n_heads=4)
        c.load_state_dict(a.state_dict())
        self.assertEqual(module_digest(a), module_digest(c))
        for kw in ({"link_budget": 3}, {"p_norm": "slot"}):
            d = WorldStateCompiler(**{**a.config, **kw})
            d.load_state_dict(a.state_dict())
            self.assertNotEqual(module_digest(a), module_digest(d), kw)

    def test_snapshot_embedding_change_invalidates_artifact(self):
        snap = self._snap()
        art = self._artifact(snap)
        art.validate_against_snapshot(snap)
        from atlas.mcp_orient import snapshot_content_digest
        pointer_digest, dv = snapshot_content_digest(snap), int(snap.data_version)
        snap._X[2] += np.float32(0.25)  # in place: pointers and data_version unchanged
        self.assertEqual((snapshot_content_digest(snap), int(snap.data_version)), (pointer_digest, dv))
        with self.assertRaisesRegex(StaleWorldStateError, "snapshot_input_sha256"):
            art.validate_against_snapshot(snap)

    def test_save_retries_transient_permission_error(self):
        snap = self._snap()
        art = self._artifact(snap)
        real_replace = os.replace
        calls = []

        def flaky(src, dst):
            calls.append(Path(dst).name)
            if len(calls) <= 2:
                raise PermissionError("simulated concurrent Windows reader")
            return real_replace(src, dst)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ws.npz"
            with mock.patch.object(world_state.os, "replace", side_effect=flaky), \
                    mock.patch.object(world_state.time, "sleep") as sleep:
                art.save(path)
            self.assertEqual(calls, ["ws.npz"] * 3)
            self.assertEqual(sleep.call_count, 2)
            self.assertEqual([p.name for p in Path(td).iterdir()], ["ws.npz"])
            WorldStateArtifact.load(path, snapshot=snap)
            with mock.patch.object(world_state.os, "replace", side_effect=PermissionError("held")), \
                    mock.patch.object(world_state.time, "sleep"):
                with self.assertRaises(PermissionError):
                    art.save(Path(td) / "never.npz")
            self.assertEqual([p.name for p in Path(td).iterdir()], ["ws.npz"])  # staged file cleaned


class TestGradients(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(5)
        self.comp = WorldStateCompiler(dim=16, n_slots=8, link_budget=3, n_heads=4).double()
        self.router = SetWitnessRouter(dim=16, n_witness=4, n_heads=4).double()
        self.D = torch.randn(60, 16, dtype=torch.float64)
        self.active = torch.ones(60, dtype=torch.bool)
        self.active[[7, 30]] = False
        self.questions = [
            (torch.randn(16, dtype=torch.float64), [[0, 1], [5]]),
            (torch.randn(16, dtype=torch.float64), [[12]]),
            (torch.randn(16, dtype=torch.float64), [[20, 21, 22], [40], [59]]),
            (torch.randn(16, dtype=torch.float64), []),
        ]

    def _grads(self):
        out = {}
        for tag, mod in (("c", self.comp), ("r", self.router)):
            for n, p in mod.named_parameters():
                out[f"{tag}.{n}"] = None if p.grad is None else p.grad.clone()
        return out

    def _zero(self):
        self.comp.zero_grad(set_to_none=True)
        self.router.zero_grad(set_to_none=True)

    def test_grouped_cotangents_match_summed_loss(self):
        self._zero()
        losses = grouped_step_gradients(self.comp, self.router, self.D, self.questions,
                                        chunk_size=17, active_mask=self.active)
        grouped = self._grads()
        self._zero()
        G, Pi, Pv = self.comp.compile(self.D, 17)
        ref = []
        for q, groups in self.questions:
            a, nl = self.router(q, G)
            ref.append(hungarian_set_loss(self.router.handle_logits(a, Pi, Pv, self.active), nl, groups))
        torch.stack(ref).sum().backward()
        summed = self._grads()
        np.testing.assert_allclose(losses, [float(x.detach()) for x in ref], rtol=1e-12)
        nonzero = 0
        for k, g in summed.items():
            if g is None:
                self.assertIsNone(grouped[k], k)
                continue
            torch.testing.assert_close(grouped[k], g, rtol=1e-9, atol=1e-12, msg=k)
            nonzero += int(bool(torch.any(g != 0)))
        self.assertGreater(nonzero, 20)
        self.assertTrue(torch.any(grouped["c.slot_queries"] != 0))
        self.assertTrue(torch.any(grouped["c.W_v2.weight"] != 0))

    def test_compiler_gradients_flow_through_p_val_when_g_detached(self):
        self._zero()
        G, Pi, Pv = self.comp.compile(self.D, 17)
        total = 0
        for q, groups in self.questions:
            a, nl = self.router(q, G.detach())
            total = total + hungarian_set_loss(self.router.handle_logits(a, Pi, Pv, self.active), nl, groups)
        total.backward()
        g = self._grads()
        for k in ("c.W_q2.weight", "c.W_k2.weight", "c.slot_queries", "c.W_k.weight", "c.log_tau"):
            self.assertTrue(g[k] is not None and torch.any(g[k] != 0), k)
        self.assertTrue(g["c.W_v2.weight"] is None or not torch.any(g["c.W_v2.weight"] != 0))

    def test_hungarian_loss_values_by_hand(self):
        def ref(sc, nl, targets):
            logits = torch.cat([sc, nl[:, None]], dim=1)
            lp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
            return -lp[torch.arange(len(targets)), torch.tensor(targets)].mean()

        s = torch.tensor([[2.0, 1.5, 0.0], [3.0, -5.0, 0.0]])
        nl = torch.tensor([-10.0, -10.0])
        # Greedy-by-witness would give w0->0, w1->1; the optimum is w0->1, w1->0.
        loss = hungarian_set_loss(s, nl, [[0], [1]])
        torch.testing.assert_close(loss, ref(s, nl, [1, 0]))
        self.assertLess(float(loss), float(ref(s, nl, [0, 1])))
        # One group, two witnesses: the unused witness targets its OWN null (column N).
        loss1 = hungarian_set_loss(s, nl, [[0]])
        torch.testing.assert_close(loss1, ref(s, nl, [3, 0]))
        # Inactive handles leave the loss unchanged; an active distractor raises it.
        pad = torch.full((2, 1), -math.inf)
        torch.testing.assert_close(hungarian_set_loss(torch.cat([s, pad], 1), nl, [[0], [1]]), loss)
        self.assertGreater(float(hungarian_set_loss(torch.cat([s, torch.ones(2, 1)], 1), nl, [[0], [1]])),
                           float(loss))

    def test_every_gold_group_matched_even_when_nulls_dominate(self):
        # Codex failure case: private nulls (5) outscore both gold columns (1, 2). Matching must
        # still assign both gold groups to distinct witnesses and push both gold logits UP.
        s = torch.tensor([[1.0, 2.0], [1.0, 2.0]], requires_grad=True)
        nl = torch.tensor([5.0, 5.0], requires_grad=True)
        loss = hungarian_set_loss(s, nl, [[0], [1]])
        logp = torch.log_softmax(torch.cat([s, nl[:, None]], 1), 1).detach()
        candidates = {(0, 1): -(logp[0, 0] + logp[1, 1]) / 2, (1, 0): -(logp[0, 1] + logp[1, 0]) / 2}
        self.assertTrue(any(torch.allclose(loss.detach(), v) for v in candidates.values()))
        self.assertGreater(float(loss.detach()), float(-logp[:, 2].mean()))  # NOT the all-null target
        loss.backward()
        self.assertTrue(torch.all(s.grad.sum(dim=0) < 0), s.grad)  # descent raises both gold logits
        self.assertTrue(torch.all(nl.grad > 0), nl.grad)  # and lowers the nulls
        # Surplus witnesses (B - M) still target their own null; M = 0 -> all nulls.
        s3 = torch.tensor([[1.0, 2.0], [1.0, 2.0], [0.0, 0.0]])
        nl3 = torch.tensor([5.0, 5.0, 9.0])
        lp3 = torch.log_softmax(torch.cat([s3, nl3[:, None]], 1), 1)
        torch.testing.assert_close(hungarian_set_loss(s3, nl3, [[1]]), -(lp3[0, 1] + lp3[1, 2] + lp3[2, 2]) / 3)
        torch.testing.assert_close(hungarian_set_loss(s3, nl3, []), -lp3[:, 2].mean())

    def test_checkpoint_chunks_matches_plain_gradients(self):
        D = torch.randn(45, 16, dtype=torch.float64)
        wG, wP = torch.randn(8, 16, dtype=torch.float64), torch.randn(45, 3, dtype=torch.float64)
        out = {}
        for ck in (False, True):
            self._zero()
            with mock.patch.object(world_state, "checkpoint", wraps=world_state.checkpoint) as spy:
                G, Pi, Pv = self.comp.compile(D, 7, checkpoint_chunks=ck)
            self.assertEqual(spy.call_count, 2 * math.ceil(45 / 7) if ck else 0)  # both passes, every chunk
            ((G * wG).sum() + (Pv * wP).sum()).backward()
            out[ck] = (G.detach(), Pi, Pv.detach(), self._grads())
        G0, Pi0, Pv0, g0 = out[False]
        G1, Pi1, Pv1, g1 = out[True]
        torch.testing.assert_close(G1, G0, rtol=0, atol=0)
        self.assertTrue(torch.equal(Pi1, Pi0))
        torch.testing.assert_close(Pv1, Pv0, rtol=0, atol=0)
        for k in g0:
            if not k.startswith("c."):
                continue
            torch.testing.assert_close(g1[k], g0[k], rtol=1e-12, atol=1e-14, msg=k)
        for k in ("c.slot_queries", "c.W_k.weight", "c.W_v.weight", "c.log_tau", "c.W_q2.weight", "c.W_v2.weight"):
            self.assertTrue(torch.any(g0[k] != 0), k)
        # Grouped training path accepts the flag and matches too.
        losses = {}
        for ck in (False, True):
            self._zero()
            losses[ck] = grouped_step_gradients(self.comp, self.router, self.D, self.questions, chunk_size=17,
                                                active_mask=self.active, checkpoint_chunks=ck)
            out[ck] = self._grads()
        np.testing.assert_allclose(losses[True], losses[False], rtol=1e-12)
        for k, g in out[False].items():
            if g is not None:
                torch.testing.assert_close(out[True][k], g, rtol=1e-10, atol=1e-13, msg=k)

    def test_loss_includes_gold_and_rejects_bad_groups(self):
        s = torch.zeros(2, 5)
        s[:, 4] = -math.inf
        nl = torch.zeros(2)
        with self.assertRaises(ValueError):
            hungarian_set_loss(s, nl, [[4]])  # inactive gold
        with self.assertRaises(ValueError):
            hungarian_set_loss(s, nl, [[0, 1], [1]])  # overlapping
        with self.assertRaises(ValueError):
            hungarian_set_loss(s, nl, [[0], [1], [2]])  # more groups than witnesses
        self.assertTrue(torch.isfinite(hungarian_set_loss(s, nl, [[0], [3]])))


class TestNumpyParityAndScale(unittest.TestCase):
    def test_torch_eval_matches_numpy_router(self):
        # Well-conditioned synthetic (G, P): distinct slots and peaked postings, as after training.
        # (An untrained compiler gives near-identical slots and P_val ~ 1/L, i.e. ~1e-5 score gaps.)
        rng = np.random.default_rng(11)
        n, K, L = 500, 16, 4
        art = WorldStateArtifact(
            G=rng.standard_normal((K, 32)).astype(np.float16),
            P_idx=np.argsort(rng.random((n, K)), axis=1)[:, :L].astype(np.uint16),
            P_val=rng.dirichlet(np.full(L, 0.3), n).astype(np.float16),
            unit_ids=np.arange(n, dtype=np.int64), active_mask=np.ones(n, np.bool_), meta={})
        art.withdraw_units([3, 17, 250])
        assigned = abstained = 0
        for single in (False, True):
            torch.manual_seed(11)
            router = SetWitnessRouter(dim=32, n_witness=6, n_heads=4, single_mixture=single).eval()
            with torch.no_grad():
                router.a_proj.weight.mul_(8.0)  # sharpen slot mixtures
                router.null_head.bias.fill_(float(router.scale) * 0.5)  # exercise null decisions
            npr = export_numpy_router(router)
            for seed in range(30):
                q = np.random.default_rng(seed).standard_normal(32).astype(np.float32)
                a, b = router.route(q, art), npr.route(q, art)
                with self.subTest(single=single, seed=seed):
                    np.testing.assert_array_equal(a.unit_ids, b.unit_ids)
                    np.testing.assert_array_equal(a.witness_idx, b.witness_idx)
                    self.assertEqual(a.abstained, b.abstained)
                    np.testing.assert_allclose(a.scores, b.scores, rtol=1e-5, atol=1e-5)
                    self.assertFalse({3, 17, 250} & set(a.unit_ids.tolist()))
                assigned += a.rows.size
                abstained += a.n_abstain
        self.assertGreater(assigned, 50)
        self.assertGreater(abstained, 50)

    def test_scale_footprint_and_route_latency(self):
        n, d, K, L = 47_671, 512, 128, 4
        torch.manual_seed(13)
        comp = WorldStateCompiler(dim=d, n_slots=K, link_budget=L, n_heads=8)
        corpus = _CountingCorpus(np.random.default_rng(13).standard_normal((n, d), dtype=np.float32))
        with torch.no_grad():
            compiled = comp.compile(corpus, 4096)
        self.assertEqual(corpus.reads, 2 * math.ceil(n / 4096))
        corpus.locked = True
        art = WorldStateArtifact.bind(_stub_snapshot(corpus.D), compiled, range(n), comp)
        gp_bytes = art.G.nbytes + art.P_idx.nbytes + art.P_val.nbytes
        self.assertLess(gp_bytes, 2 * 1024 * 1024)
        self.assertLess(art.nbytes, 2 * 1024 * 1024)
        router = export_numpy_router(SetWitnessRouter(dim=d, n_witness=10, n_heads=8).eval())
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ws.npz"
            art.save(path)
            file_bytes = path.stat().st_size
            self.assertLess(file_bytes, 2 * 1024 * 1024)
            loaded = WorldStateArtifact.load(path)
        loaded.posting_matrix()
        qs = np.random.default_rng(14).standard_normal((25, d)).astype(np.float32)
        for q in qs[:5]:
            loaded.withdraw_units([int(q[0] > 0)])
            router.route(q, loaded)
        times = []
        for q in qs[5:]:
            t = time.perf_counter()
            got = router.route(q, loaded)
            times.append(time.perf_counter() - t)
            self.assertEqual(got.rows.size + got.n_abstain, 10)
        med = float(np.median(times)) * 1e3
        print(f"\n[world_state scale] N={n} K={K} L={L} d={d}: (G,P) bytes={gp_bytes} "
              f"artifact arrays={art.nbytes} file={file_bytes} "
              f"route median={med:.2f} ms max={max(times) * 1e3:.2f} ms D reads after compile=0")
        self.assertLess(med, 50.0)
        self.assertEqual(corpus.reads, 2 * math.ceil(n / 4096))


# ----------------------------------------------------------------------
# Latent-D witness router + bound detail bank
# ----------------------------------------------------------------------


def _synthetic_bound(snap, K: int = 8, L: int = 2, seed: int = 0, P_idx=None, P_val=None) -> WorldStateArtifact:
    """Snapshot-bound artifact over synthetic (G, P): bind_detail_bank needs a real binding."""
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(int(u) for u in snap.active_ids), np.int64)
    n, d = ids.size, snap._raw_x.shape[1]
    G = rng.standard_normal((K, d)).astype(np.float32)
    P_idx = rng.integers(0, K, (n, L)) if P_idx is None else P_idx
    P_val = rng.dirichlet(np.ones(L), n) if P_val is None else P_val
    return WorldStateArtifact.bind(snap, (G, P_idx, P_val), ids, "synthetic")


def _sparse_stub(X: np.ndarray, active) -> SimpleNamespace:
    snap = _stub_snapshot(X)
    snap.active_ids = {int(u) for u in active}
    return snap


def _real_snap() -> AtlasSnapshot:
    return TestProvenanceAndCustody._snap(None)


class TestLatentWitnessRouter(unittest.TestCase):
    def test_collision_separation_gold_outside_p_tie_winners(self):
        # 20 handles share one identical (P_idx, P_val) row: P-only scores tie exactly, so the
        # P router's lowest-row tie-break returns rows 0, 1 and misses gold rows 15 and 18.
        d, n = 32, 20
        rng = np.random.default_rng(31)
        active = [3 * i + 1 for i in range(n)]  # sparse unit ids
        X = rng.standard_normal((3 * n + 1, d)).astype(np.float32)
        q = rng.standard_normal(d).astype(np.float32)
        gold_rows = [15, 18]
        for r in gold_rows:
            X[active[r]] = q + 0.05 * rng.standard_normal(d).astype(np.float32)
        snap = _sparse_stub(X, active)
        art = _synthetic_bound(snap, K=4, L=2, P_idx=np.tile([0, 1], (n, 1)), P_val=np.full((n, 2), 0.5))
        self.assertEqual(len({tuple(r) for r in art.P_idx.tolist()}), 1)
        self.assertEqual(len({tuple(r) for r in art.P_val.tolist()}), 1)
        torch.manual_seed(31)
        p_router = SetWitnessRouter(dim=d, n_witness=2, n_heads=4).eval()
        latent = LatentWitnessRouter(dim=d, n_witness=2, n_heads=4).eval()
        with torch.no_grad():
            p_router.null_head.bias.fill_(-1e3)
            latent.null_head.bias.fill_(-1e3)
        p_got = p_router.route(q, art)
        self.assertEqual(sorted(p_got.rows.tolist()), [0, 1])
        self.assertFalse(set(gold_rows) & set(p_got.rows.tolist()))
        bank = art.bind_detail_bank(snap)
        expect_ids = sorted(active[r] for r in gold_rows)
        for got in (latent.route(q, art, bank, snapshot=snap),
                    export_numpy_latent_router(latent).route(q, art, bank, snapshot=snap)):
            self.assertEqual(sorted(got.rows.tolist()), gold_rows)
            self.assertEqual(sorted(got.unit_ids.tolist()), expect_ids)
            self.assertEqual(len(set(got.witness_idx.tolist())), 2)  # distinct witnesses
            self.assertEqual(got.n_abstain, 0)
            srcs = {snap._pointer_at(int(u)).source_id for u in got.unit_ids}
            self.assertEqual(len(srcs), 2)  # distinct provenance

    def test_use_G_false_is_literal_causal_control(self):
        torch.manual_seed(32)
        d = 16
        router = LatentWitnessRouter(dim=d, n_witness=4, n_heads=4, use_G=False).eval()
        self.assertIsNone(router.ln_g)
        self.assertIsNone(router.ln_c)
        self.assertIsNone(router.cross)
        self.assertFalse(any(n.split(".")[0] in ("ln_g", "ln_c", "cross") for n in router.state_dict()))
        q, G, D_norm = torch.randn(d), torch.randn(6, d), F.normalize(torch.randn(40, d), dim=-1)
        with torch.no_grad():
            W0, n0 = router(q, None)
            s0 = router.handle_logits(W0, D_norm)
            for Gp in (G * 100.0, -G, torch.randn(6, d), torch.randn(3, d) * 1e6):
                W, nl = router(q, Gp)
                self.assertEqual(float((W - W0).abs().max()), 0.0)
                self.assertEqual(float((nl - n0).abs().max()), 0.0)
                self.assertEqual(float((router.handle_logits(W, D_norm) - s0).abs().max()), 0.0)
        Gg = torch.randn(6, d, requires_grad=True)
        W, nl = router(q, Gg)
        hungarian_set_loss(router.handle_logits(W, D_norm), nl, [[0], [5]]).backward()
        self.assertIsNone(Gg.grad)  # absent from the backward graph
        self.assertTrue(torch.any(router.w_proj.weight.grad != 0))
        npr = export_numpy_latent_router(router)
        Wn0, nn0 = npr.forward(q.numpy(), None)
        Wn1, nn1 = npr.forward(q.numpy(), (G * 100.0).numpy())
        np.testing.assert_array_equal(Wn0, Wn1)
        np.testing.assert_array_equal(nn0, nn1)
        # The use_G=True arm does read G (so the control is a real ablation), and requires it.
        with_g = LatentWitnessRouter(dim=d, n_witness=4, n_heads=4, use_G=True).eval()
        with torch.no_grad():
            self.assertGreater(float((with_g(q, G)[0] - with_g(q, -G)[0]).abs().max()), 1e-6)
        with self.assertRaises(ValueError):
            with_g(q, None)
        for bad in ({"init_scale": 1.0}, {"init_res_scale": 0.0}, {"init_res_scale": math.nan}):
            with self.assertRaises(ValueError):
                LatentWitnessRouter(dim=d, n_heads=4, **bad)

    def _grad_fixture(self):
        torch.manual_seed(33)
        comp = WorldStateCompiler(dim=16, n_slots=8, link_budget=3, n_heads=4).double()
        router = LatentWitnessRouter(dim=16, n_witness=4, n_heads=4).double()
        D = torch.randn(60, 16, dtype=torch.float64)
        active = torch.ones(60, dtype=torch.bool)
        active[[7, 30]] = False
        questions = [(torch.randn(16, dtype=torch.float64), [[0, 1], [5]]),
                     (torch.randn(16, dtype=torch.float64), [[20, 21, 22], [40], [59]])]
        return comp, router, D, active, questions

    @staticmethod
    def _grads(*mods):
        return {f"{i}.{n}": (None if p.grad is None else p.grad.clone())
                for i, m in enumerate(mods) for n, p in m.named_parameters()}

    def test_grouped_latent_gradients_match_summed_backward(self):
        comp, router, D, active, questions = self._grad_fixture()
        losses = grouped_latent_d_gradients(comp, router, D, questions, chunk_size=17,
                                            active_mask=active, detach_null=True)
        grouped = self._grads(comp, router)
        comp.zero_grad(set_to_none=True)
        router.zero_grad(set_to_none=True)
        G, _, _ = comp.compile(D, 17)
        D_norm = F.normalize(D, dim=-1, eps=1e-8)
        ref = []
        for q, groups in questions:
            W, nl = router(q, G)
            ref.append(hungarian_set_loss(router.handle_logits(W, D_norm, active), nl.detach(), groups))
        torch.stack(ref).sum().backward()
        summed = self._grads(comp, router)
        np.testing.assert_allclose(losses, [float(x.detach()) for x in ref], rtol=1e-10)
        for k, g in summed.items():
            if g is None:
                self.assertIsNone(grouped[k], k)
                continue
            torch.testing.assert_close(grouped[k], g, rtol=1e-9, atol=1e-12, msg=k)  # well within 1e-5
        comp_grads = [g for k, g in grouped.items() if k.startswith("0.") and g is not None]
        self.assertTrue(comp_grads and all(bool(torch.all(torch.isfinite(g))) for g in comp_grads))
        for k in ("0.slot_queries", "0.W_k.weight", "0.W_v2.weight", "0.W_q2.weight"):
            self.assertTrue(grouped[k] is not None and torch.any(grouped[k] != 0), k)
        self.assertIsNone(grouped["1.null_head.weight"])  # detached nulls: no null-head gradient
        self.assertTrue(torch.any(grouped["1.res_scale"] != 0))

    def test_grouped_latent_edge_cases(self):
        comp, router, D, active, questions = self._grad_fixture()
        self.assertEqual(grouped_latent_d_gradients(comp, router, D, []), [])
        self.assertEqual(grouped_latent_d_gradients(None, router, D, []), [])
        self.assertTrue(all(p.grad is None for m in (comp, router) for p in m.parameters()))
        with self.assertRaises(ValueError):
            grouped_latent_d_gradients(None, router, D, questions)
        # use_G=True with D requiring grad: the scored D_norm is detached (D.grad comes only via G).
        Dg = D.clone().requires_grad_(True)
        with mock.patch.object(router, "handle_logits", wraps=router.handle_logits) as spy:
            grouped_latent_d_gradients(comp, router, Dg, questions, chunk_size=17, active_mask=active)
        self.assertEqual(spy.call_count, len(questions))
        self.assertTrue(all(not c.args[1].requires_grad for c in spy.call_args_list))
        # use_G=False: the compiler is never touched and D gets no gradient at all.
        torch.manual_seed(34)
        no_g = LatentWitnessRouter(dim=16, n_witness=4, n_heads=4, use_G=False).double()
        fake = mock.Mock()
        Dg2 = D.clone().requires_grad_(True)
        losses = grouped_latent_d_gradients(fake, no_g, Dg2, questions, active_mask=active)
        self.assertEqual(len(losses), 2)
        self.assertEqual(fake.mock_calls, [])
        self.assertIsNone(Dg2.grad)
        self.assertTrue(torch.any(no_g.w_proj.weight.grad != 0))

    def test_frozen_compiler_still_trains_router(self):
        comp, router, D, active, questions = self._grad_fixture()
        comp.requires_grad_(False)
        losses = grouped_latent_d_gradients(comp, router, D, questions, chunk_size=17, active_mask=active)
        self.assertEqual(len(losses), len(questions))
        self.assertTrue(all(math.isfinite(x) for x in losses))
        self.assertTrue(all(p.grad is None for p in comp.parameters()))
        self.assertTrue(torch.any(router.w_proj.weight.grad != 0))
        cross = [p.grad for n, p in router.named_parameters() if n.startswith("cross.")]
        self.assertTrue(cross and any(g is not None and torch.any(g != 0) for g in cross))  # G path trains

    # Designed handle logits [B=4, N=12] (null logits are exactly 0). Witness 0: top-B cutoff
    # between rows 3 (1.5) and 4 (0.0); witness 1 takes row 4 (5.0); witness 2 takes row 5 at
    # +2.0 (just above its null); witness 3's best is row 6 at -1.0 (just below: abstains).
    # Every other entry is distinct and <= -2.5, so no ties anywhere.
    @staticmethod
    def _designed_logits() -> np.ndarray:
        L = np.stack([-2.5 - 0.5 * ((np.arange(12) + 3 * b) % 12) for b in range(4)])
        L[0, :5] = [6.0, 4.5, 3.0, 1.5, 0.0]
        L[1, 4], L[2, 5], L[3, 6] = 5.0, 2.0, -1.0
        return L

    def _clear_margin_fixture(self, use_G: bool):
        """Bank vectors solved from the router's own W so its logits equal _designed_logits()."""
        d, B, K, L_slots = 32, 4, 8, 2
        L = self._designed_logits()
        n = L.shape[1]
        torch.manual_seed(39)
        router = LatentWitnessRouter(dim=d, n_witness=B, n_heads=4, use_G=use_G, init_res_scale=2.0).eval()
        G = np.random.default_rng(39).standard_normal((K, d)).astype(np.float32)
        q = np.random.default_rng(40).standard_normal(d).astype(np.float32)
        G16 = G.astype(np.float16).astype(np.float32)  # what the artifact stores and both routers read
        with torch.no_grad():
            router.seeds.copy_(torch.randn(B, d) * 3.0)  # well-separated witnesses
            router.null_head.weight.zero_()
            router.null_head.bias.zero_()
            W = router(torch.from_numpy(q), torch.from_numpy(G16) if use_G else None)[0].double().numpy()
        pinv = np.linalg.pinv(W)  # [d, B]: min-norm x with W x = c
        scale = max(2.0, float(np.linalg.norm(pinv @ L, axis=0).max()) / 0.6)
        with torch.no_grad():
            router.log_scale.fill_(math.log(math.expm1(scale - 1.0)))
        s = float(router.scale.detach())
        x0 = pinv @ (L / s)  # [d, N]
        perp = np.eye(d) - W.T @ pinv.T  # projector onto the orthogonal complement of span(W)
        u = perp @ np.random.default_rng(41).standard_normal((d, n))
        u /= np.linalg.norm(u, axis=0, keepdims=True)
        X = (x0 + np.sqrt(1.0 - (x0 ** 2).sum(0, keepdims=True)) * u).T.astype(np.float32)
        snap = _stub_snapshot(X)
        art = WorldStateArtifact.bind(snap, (G, np.tile([0, 1], (n, 1)), np.full((n, L_slots), 0.5)),
                                      np.arange(n), "synthetic")
        return router, art, art.bind_detail_bank(snap), q, s

    def test_torch_numpy_parity_both_arms(self):
        L = self._designed_logits()
        for use_G in (True, False):
            router, art, bank, q, s = self._clear_margin_fixture(use_G)
            npr = export_numpy_latent_router(router)
            G = art.G.astype(np.float32) if use_G else None
            with torch.no_grad():
                Wt, nt = router(torch.from_numpy(q), torch.from_numpy(G) if use_G else None)
                st = router.handle_logits(Wt, torch.from_numpy(bank.D_norm.copy())).numpy()
            Wn, nn_ = npr.forward(q, G)
            sn = npr.handle_logits(Wn, bank)
            tol = 1e-5 * s  # float32 cosine error is relative to the logit scale
            with self.subTest(use_G=use_G, part="fixture"):
                np.testing.assert_array_equal(nt.numpy(), 0.0)
                np.testing.assert_array_equal(nn_, 0.0)
                np.testing.assert_allclose(st, L, atol=1e-3)  # realized margins: >= 0.5 - 1e-3
                self.assertLess(tol, 0.05)  # tolerance far below every designed margin (>= 0.5)
                self.assertLess(np.abs(sn - st).max(), tol)
            for b in range(L.shape[0]):
                with self.subTest(use_G=use_G, witness=b, part="top-B cutoff"):
                    top_t, top_n = world_state._top_b(st[b], 4), world_state._top_b(sn[b], 4)
                    np.testing.assert_array_equal(top_t, top_n)
                    np.testing.assert_array_equal(top_t, np.argsort(-L[b], kind="stable")[:4])
            np.testing.assert_array_equal(world_state._top_b(st[0], 4), [0, 1, 2, 3])  # row 4 just cut
            a, b_ = router.route(q, art, bank), npr.route(q, art, bank)
            for got in (a, b_):
                with self.subTest(use_G=use_G, part="assignment"):
                    self.assertEqual(got.rows.tolist(), [0, 4, 5])
                    self.assertEqual(got.witness_idx.tolist(), [0, 1, 2])
                    self.assertEqual(got.abstained, (3,))  # -1.0 < null 0.0 abstains; +2.0 selects
            np.testing.assert_array_equal(a.rows, b_.rows)
            np.testing.assert_array_equal(a.unit_ids, b_.unit_ids)
            np.testing.assert_array_equal(a.witness_idx, b_.witness_idx)
            self.assertEqual(a.abstained, b_.abstained)
            np.testing.assert_allclose(a.scores, b_.scores, atol=tol)
            self.assertAlmostEqual(a.total, b_.total, delta=4 * tol)
        # Random (unstructured) queries: the same exact parity holds across both arms.
        rng = np.random.default_rng(35)
        n, d = 300, 32
        snap = _stub_snapshot(rng.standard_normal((n, d)).astype(np.float32))
        art = _synthetic_bound(snap, K=8, L=3, seed=35)
        bank = art.bind_detail_bank(snap)
        for use_G in (True, False):
            torch.manual_seed(35)
            router = LatentWitnessRouter(dim=d, n_witness=6, n_heads=4, use_G=use_G, init_res_scale=2.0).eval()
            with torch.no_grad():
                router.null_head.bias.fill_(3.5)  # exercise null decisions
            npr = export_numpy_latent_router(router)
            G = art.G.astype(np.float32)
            assigned = abstained = 0
            for seed in range(30):
                q = np.random.default_rng(seed).standard_normal(d).astype(np.float32)
                a, b = router.route(q, art, bank), npr.route(q, art, bank)
                with self.subTest(use_G=use_G, seed=seed):
                    np.testing.assert_array_equal(a.rows, b.rows)
                    np.testing.assert_array_equal(a.unit_ids, b.unit_ids)
                    np.testing.assert_array_equal(a.witness_idx, b.witness_idx)
                    self.assertEqual(a.abstained, b.abstained)
                    with torch.no_grad():
                        Wt, nt = router(torch.from_numpy(q), torch.from_numpy(G) if use_G else None)
                        st = router.handle_logits(Wt, torch.from_numpy(bank.D_norm.copy())).numpy()
                    Wn, nn_ = npr.forward(q, G if use_G else None)
                    self.assertLess(np.abs(npr.handle_logits(Wn, bank) - st).max(), 1e-4)
                    self.assertLess(np.abs(nn_ - nt.numpy()).max(), 1e-4)
                assigned += a.rows.size
                abstained += a.n_abstain
            self.assertGreater(assigned, 30)
            self.assertGreater(abstained, 30)

    def test_warm_route_latency_at_scale(self):
        n, d, K, L, B = 47_671, 512, 128, 4, 10
        rng = np.random.default_rng(36)
        snap = _stub_snapshot(rng.standard_normal((n, d), dtype=np.float32))
        art = _synthetic_bound(snap, K=K, L=L, seed=36)
        t = time.perf_counter()
        bank = art.bind_detail_bank(snap)
        bind_ms = (time.perf_counter() - t) * 1e3
        torch.manual_seed(36)
        npr = export_numpy_latent_router(LatentWitnessRouter(dim=d, n_witness=B, n_heads=8).eval())
        qs = rng.standard_normal((25, d)).astype(np.float32)
        for q in qs[:5]:
            npr.route(q, art, bank)
        times, vtimes = [], []
        for q in qs[5:]:
            t = time.perf_counter()
            got = npr.route(q, art, bank)
            times.append(time.perf_counter() - t)
            self.assertEqual(got.rows.size + got.n_abstain, B)
            t = time.perf_counter()
            bank.validate(art)
            vtimes.append(time.perf_counter() - t)
        with mock.patch.object(world_state, "_compute_bank_sha256", wraps=world_state._compute_bank_sha256) as sha:
            npr.route(qs[0], art, bank)
        self.assertEqual(sha.call_count, 0)  # warm route never re-hashes the 97.6 MB bank
        t = time.perf_counter()
        bank.verify_integrity()
        full_ms = (time.perf_counter() - t) * 1e3
        med = float(np.median(times)) * 1e3
        print(f"\n[latent bank scale] N={n} d={d} B={B}: D_norm={bank.D_norm.nbytes / 1e6:.1f} MB "
              f"bind={bind_ms:.0f} ms route median={med:.2f} ms max={max(times) * 1e3:.2f} ms "
              f"hot validate median={float(np.median(vtimes)) * 1e3:.2f} ms full SHA-256 verify={full_ms:.1f} ms")
        self.assertLess(med, 150.0)


class TestBoundLatentBank(unittest.TestCase):
    def _bank(self, snap=None):
        snap = _real_snap() if snap is None else snap
        art = _synthetic_bound(snap, K=4, L=2)
        return snap, art, art.bind_detail_bank(snap)

    def test_factory_only_frozen_and_read_only(self):
        snap, art, bank = self._bank()
        kw = {f.name: getattr(bank, f.name) for f in dataclasses.fields(bank) if f.init and f.name != "_token"}
        with self.assertRaisesRegex(TypeError, "_token"):  # required InitVar
            BoundLatentBank(**kw)
        with self.assertRaisesRegex(TypeError, "bind_detail_bank"):
            BoundLatentBank(**kw, _token=object())
        with self.assertRaises(ValueError):
            bank.D_norm[0, 0] = 0.0
        with self.assertRaises(ValueError):
            bank.unit_ids[0] = 99
        with self.assertRaises(dataclasses.FrozenInstanceError):
            bank.D_norm = bank.D_norm.copy()
        self.assertNotIn("_token", vars(bank))  # InitVar: checked, never stored
        bank.validate(art)
        bank.validate(art, snapshot=snap, verify_bytes=True)
        bank.verify_integrity()
        np.testing.assert_allclose(np.linalg.norm(bank.D_norm, axis=1), 1.0, atol=1e-6)

    def test_row_shuffle_and_byte_tamper_fail_closed(self):
        snap, art, bank = self._bank()
        perm = np.array([1, 0, 3, 2])
        shuffled = bank.D_norm[perm]
        shuffled.setflags(write=False)
        self.assertEqual(shuffled.shape, bank.D_norm.shape)
        forged_sha = world_state._compute_bank_sha256(bank.artifact_sha256, bank.snapshot_input_sha256,
                                                      bank.fp16_quantized, bank.unit_ids, shuffled)
        for changes in ({}, {"D_norm": shuffled}, {"D_norm": shuffled, "bank_sha256": forged_sha}):
            with self.assertRaisesRegex(TypeError, "InitVar '_token'"):  # token cannot be copied
                dataclasses.replace(bank, **changes)
        object.__setattr__(bank, "D_norm", shuffled)  # same shape, unit_ids unchanged
        with self.assertRaisesRegex(StaleWorldStateError, "replaced"):
            bank.validate(art)
        with self.assertRaisesRegex(StaleWorldStateError, "SHA-256"):
            bank.verify_integrity()
        # Even with every hot-path guard field forged, the full byte check still catches it.
        for k, v in (("_d_ref", shuffled), ("_d_ptr", shuffled.__array_interface__["data"][0]),
                     ("_d_shape", shuffled.shape), ("_d_strides", shuffled.strides)):
            object.__setattr__(bank, k, v)
        bank.validate(art)
        with self.assertRaisesRegex(StaleWorldStateError, "SHA-256"):
            bank.validate(art, verify_bytes=True)
        # Bytes-backed arrays can never be made writable again; in-place dtype edits fail hot.
        _, art2, bank2 = self._bank(snap)
        for a in (bank2.D_norm, bank2.unit_ids):
            with self.assertRaisesRegex(ValueError, "WRITEABLE"):
                a.setflags(write=True)
        bank2.validate(art2, verify_bytes=True)
        bank2.D_norm.dtype = np.int32  # reinterpreting metadata is allowed by NumPy...
        with self.assertRaisesRegex(StaleWorldStateError, "dtypes"):  # ...and caught by validate
            bank2.validate(art2)

    def test_snapshot_vector_mutation_fails_closed(self):
        snap, art, bank = self._bank()
        router = LatentWitnessRouter(dim=32, n_witness=2, n_heads=4).eval()
        q = np.ones(32, np.float32)
        router.route(q, art, bank, snapshot=snap)
        snap._X[2] += np.float32(0.25)  # pointers / data_version unchanged
        with self.assertRaises(StaleWorldStateError):
            bank.validate(art, snapshot=snap)
        with self.assertRaises(StaleWorldStateError):
            router.route(q, art, bank, snapshot=snap)
        with self.assertRaises(StaleWorldStateError):
            export_numpy_latent_router(router).route(q, art, bank, snapshot=snap)
        with self.assertRaises(StaleWorldStateError):
            art.bind_detail_bank(snap)

    def test_mutation_between_validation_and_extraction_fails_closed(self):
        snap = _real_snap()
        art = _synthetic_bound(snap, K=4, L=2)
        real = WorldStateArtifact.validate_against_snapshot
        calls = []

        def racing(self_, s):
            calls.append(1)
            out = real(self_, s)
            if len(calls) == 1:
                s._X[2] += np.float32(0.25)  # lands after validation, before extraction
            return out

        with mock.patch.object(WorldStateArtifact, "validate_against_snapshot", racing):
            with self.assertRaisesRegex(StaleWorldStateError, "do not match bound snapshot_input_sha256"):
                art.bind_detail_bank(snap)
        self.assertEqual(len(calls), 1)  # the extracted-row digest catches it before the re-check

    def test_aba_row_swap_during_extraction_fails_closed(self):
        X = np.random.default_rng(44).standard_normal((6, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        art = _synthetic_bound(snap, K=4, L=2)
        real = WorldStateArtifact.validate_against_snapshot
        before = real(art, snap)
        calls = []

        class _SwapOnce:  # serves swapped rows to the extraction, then restores _raw_x (ABA)
            shape = X.shape

            def __getitem__(self, idx):
                snap._raw_x = X
                rows = X[idx].copy()
                rows[[0, 1]] = rows[[1, 0]]
                return rows

        def racing(self_, s):
            calls.append(1)
            out = real(self_, s)
            if len(calls) == 1:
                s._raw_x = _SwapOnce()  # after pre-validation, before extraction
            return out

        with mock.patch.object(WorldStateArtifact, "validate_against_snapshot", racing):
            with self.assertRaisesRegex(StaleWorldStateError, "do not match bound snapshot_input_sha256"):
                art.bind_detail_bank(snap)
        self.assertEqual(len(calls), 1)  # caught by the row digest, before the re-check runs
        self.assertIs(snap._raw_x, X)  # restored: the post-extraction re-check alone would pass
        self.assertEqual(real(art, snap), before)

    def test_artifact_mutation_mid_bind_fails_closed(self):
        X = np.random.default_rng(42).standard_normal((6, 16)).astype(np.float32)

        def swap_ids(a):
            a.unit_ids[[0, 1]] = a.unit_ids[[1, 0]]  # same id set: the snapshot check alone misses it

        def bump_p_val(a):
            a.P_val[0, 0] = np.float16(float(a.P_val[0, 0]) + 0.25)

        def bump_g(a):
            a.G[0, 0] = np.float16(float(a.G[0, 0]) + 1.0)

        for mutate in (swap_ids, bump_p_val, bump_g):
            with self.subTest(mutation=mutate.__name__):
                snap = _stub_snapshot(X)
                art = _synthetic_bound(snap, K=4, L=2)
                seen = []

                class _Racing:  # the extraction read itself mutates the artifact
                    shape = X.shape

                    def __getitem__(self, idx, _art=art, _mutate=mutate):
                        seen.append(np.array(idx, copy=True))
                        _mutate(_art)
                        return X[idx]

                snap._raw_x = _Racing()
                with mock.patch.object(world_state, "snapshot_input_digest", return_value="pinned"), \
                        mock.patch.object(world_state, "_snapshot_input_digest_from_rows", return_value="pinned"):
                    art.meta["snapshot_input_sha256"] = "pinned"  # isolate the artifact-side checks
                    with self.assertRaisesRegex(StaleWorldStateError, "changed while binding"):
                        art.bind_detail_bank(snap)
                self.assertEqual(len(seen), 1)
                np.testing.assert_array_equal(seen[0], np.arange(6))  # read with the pre-mutation copy

    def test_empty_bank_binds_and_validates(self):
        X = np.random.default_rng(43).standard_normal((5, 16)).astype(np.float32)
        snap = _sparse_stub(X, [])
        art = _synthetic_bound(snap, K=4, L=2)
        self.assertEqual(art.unit_ids.size, 0)
        bank = art.bind_detail_bank(snap)
        self.assertEqual(bank.n, 0)
        self.assertEqual(bank.D_norm.shape, (0, 16))
        self.assertEqual((bank.D_norm.dtype, bank.unit_ids.dtype), (np.float32, np.int64))
        self.assertFalse(bank.D_norm.flags.writeable or bank.unit_ids.flags.writeable)
        bank.validate(art, snapshot=snap, verify_bytes=True)
        bank.verify_integrity()
        self.assertEqual(art.bind_detail_bank(snap, fp16_quantize=True).D_norm.shape, (0, 16))

    def test_stale_generation_pair_fails_closed(self):
        snap, old_art, old_bank = self._bank()
        router = LatentWitnessRouter(dim=32, n_witness=2, n_heads=4).eval()
        npr = export_numpy_latent_router(router)
        q = np.ones(32, np.float32)
        snap.maintain(withdraw_sources=["b.txt"])  # new generation publishes
        old_bank.validate(old_art)  # self-consistent pair...
        with self.assertRaises(StaleWorldStateError):  # ...but not for the new generation
            old_bank.validate(old_art, snapshot=snap)
        for r in (router, npr):
            with self.assertRaises(StaleWorldStateError):
                r.route(q, old_art, old_bank, snapshot=snap)
        new_art = _synthetic_bound(snap, K=4, L=2)
        new_bank = new_art.bind_detail_bank(snap)
        self.assertEqual(new_bank.unit_ids.tolist(), [0, 2, 3])
        got = router.route(q, new_art, new_bank, snapshot=snap)
        self.assertNotIn(1, got.unit_ids.tolist())
        for bank, art in ((old_bank, new_art), (new_bank, old_art)):
            with self.assertRaises(StaleWorldStateError):
                bank.validate(art)

    def test_withdrawal_after_binding_and_mid_route(self):
        router = LatentWitnessRouter(dim=32, n_witness=2, n_heads=4).eval()
        q = np.ones(32, np.float32)
        snap, art, bank = self._bank()
        art.withdraw_units([2])
        with self.assertRaisesRegex(StaleWorldStateError, "tombstoned"):
            bank.validate(art)
        for r in (router, export_numpy_latent_router(router)):
            with self.assertRaises(StaleWorldStateError):
                r.route(q, art, bank)
        real_assign = world_state.assign_witnesses
        for r in (router, export_numpy_latent_router(router)):
            _, art, bank = self._bank(snap)

            def withdraw_mid_route(*a, _art=art, **k):
                _art.withdraw_units([3])  # concurrent withdrawal while scoring is in flight
                return real_assign(*a, **k)

            with mock.patch.object(world_state, "assign_witnesses", side_effect=withdraw_mid_route) as spy:
                with self.assertRaisesRegex(StaleWorldStateError, "tombstoned"):
                    r.route(q, art, bank)
            self.assertEqual(spy.call_count, 1)

    def test_sparse_unit_ids_map_exact_vectors(self):
        rng = np.random.default_rng(37)
        X = rng.standard_normal((50, 16)).astype(np.float32)
        active = [2, 5, 11, 30, 47]
        snap = _sparse_stub(X, active)
        _, art, bank = self._bank(snap)
        self.assertEqual(bank.unit_ids.tolist(), active)
        for row, u in enumerate(bank.unit_ids.tolist()):
            np.testing.assert_allclose(bank.D_norm[row], X[u] / np.linalg.norm(X[u]), rtol=1e-6, atol=1e-7)
        router = LatentWitnessRouter(dim=16, n_witness=1, n_heads=4, init_res_scale=1e-3).eval()
        with torch.no_grad():
            router.null_head.bias.fill_(-1e3)
        for u in active:
            for r in (router, export_numpy_latent_router(router)):
                self.assertEqual(r.route(X[u], art, bank, snapshot=snap).unit_ids.tolist(), [u])

    def test_fp16_quantize_deterministic_round_trip(self):
        rng = np.random.default_rng(38)
        X = rng.standard_normal((40, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        art = _synthetic_bound(snap, K=4, L=2)
        b1, b2 = art.bind_detail_bank(snap, fp16_quantize=True), art.bind_detail_bank(snap, fp16_quantize=True)
        b0 = art.bind_detail_bank(snap)
        self.assertTrue(b1.fp16_quantized and not b0.fp16_quantized)
        np.testing.assert_array_equal(b1.D_norm, b2.D_norm)
        self.assertEqual(b1.bank_sha256, b2.bank_sha256)
        self.assertNotEqual(b1.bank_sha256, b0.bank_sha256)
        raw = X.astype(np.float16).astype(np.float32)
        expect = (raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), np.float32(1e-8))).astype(np.float32)
        np.testing.assert_array_equal(b1.D_norm, expect)
        self.assertFalse(np.array_equal(b1.D_norm, b0.D_norm))
        self.assertLess(np.abs(b1.D_norm - b0.D_norm).max(), 1e-3)
        b1.validate(art, snapshot=snap, verify_bytes=True)


if __name__ == "__main__":
    unittest.main()
