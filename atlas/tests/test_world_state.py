"""CPU verification of the (G, P) world-state compiler, set-witness router, and artifact custody."""
from __future__ import annotations

import copy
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
from scipy.optimize import linear_sum_assignment

from atlas import HashingEncoder
from atlas.snapshot import AtlasSnapshot
from atlas import world_state
from atlas.world_state import (
    SetWitnessRouter,
    StaleWorldStateError,
    WorldStateArtifact,
    WorldStateCompiler,
    WorldStateIntegrityError,
    assign_witnesses,
    export_numpy_router,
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


if __name__ == "__main__":
    unittest.main()
