"""CPU verification of the (G, P) world-state compiler, artifact custody, and bound latent banks."""
from __future__ import annotations

import copy
import dataclasses
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from atlas import HashingEncoder
from atlas.snapshot import AtlasSnapshot
from atlas import world_state
from atlas.world_state import (
    BoundLatentBank,
    StaleWorldStateError,
    WorldStateArtifact,
    WorldStateCompiler,
    WorldStateIntegrityError,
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

    def test_half_precision_compile_keeps_mass_at_65536_identical_rows(self):
        comp = WorldStateCompiler(dim=4, n_slots=1, link_budget=1, n_heads=1, slot_interact=False, p_norm="slot")
        with torch.no_grad():
            for lin in (comp.W_k, comp.W_v, comp.W_q2, comp.W_k2, comp.W_v2):
                lin.weight.copy_(torch.eye(4))
            G, _, Pv = comp.half().compile(np.full((65_536, 4), 0.5, np.float32))
        self.assertEqual((G.dtype, Pv.dtype), (torch.float16, torch.float16))
        np.testing.assert_allclose(G.double().numpy(), 0.5, atol=1e-3)  # not 0 from an overflowed denominator
        self.assertAlmostEqual(float(Pv.double().sum()), 1.0, places=3)  # slot-normalized mass, not 0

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
        self.assertEqual(art.withdraw_units([1]), 1)
        self.assertEqual(art.withdraw_units([1]), 0)
        self.assertEqual(art.active_mask.tolist(), [True, False, True, True])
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

    def test_bind_rejects_rows_changed_after_compile_and_unverified_g0(self):
        X = np.random.default_rng(7).standard_normal((9, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        comp = WorldStateCompiler(dim=16, n_slots=4, link_budget=2, n_heads=4)
        with torch.no_grad():
            compiled = comp.compile(X.copy(), 4)
            overridden = comp.compile(X.copy(), 4, g0=comp.pass1(X, 4))
        WorldStateArtifact.bind(snap, compiled, range(9), comp)  # unchanged rows bind
        with self.assertRaisesRegex(StaleWorldStateError, "g0 override"):
            WorldStateArtifact.bind(snap, overridden, range(9), comp)
        with self.assertRaisesRegex(StaleWorldStateError, "no compile-time custody"):  # provenance stripped
            WorldStateArtifact.bind(snap, tuple(compiled), range(9), comp)
        class _Drifting(_CountingCorpus):  # Pass 2 (reads 4..6) sees rows Pass 1 (reads 1..3) did not
            def __getitem__(self, s):
                return super().__getitem__(s) + (0.25 if self.reads > 3 else 0.0)

        with torch.no_grad(), self.assertRaisesRegex(ValueError, "changed between the two compile passes"):
            comp.compile(_Drifting(X.copy()), 4)
        X[4] += 0.25  # embeddings change between compile and bind; pointers are untouched
        with self.assertRaisesRegex(ValueError, "snapshot rows differ"):
            WorldStateArtifact.bind(snap, compiled, range(9), comp)

    def _fixture(self, seed: int = 11):
        X = np.random.default_rng(seed).standard_normal((9, 16)).astype(np.float32)
        torch.manual_seed(seed)
        return X, _stub_snapshot(X), WorldStateCompiler(dim=16, n_slots=4, link_budget=2, n_heads=4)

    def test_string_digest_cannot_bypass_custody(self):
        X, snap, comp = self._fixture()
        with torch.no_grad():
            compiled = comp.compile(X.copy(), 4)
        digest = module_digest(comp)
        for unverified in (tuple(compiled), world_state.CompiledWorldState(*compiled)):
            with self.assertRaisesRegex(StaleWorldStateError, "no compile-time custody"):
                WorldStateArtifact.bind(snap, unverified, range(9), digest)
        with self.assertRaisesRegex(StaleWorldStateError, "compiler changed"):
            WorldStateArtifact.bind(snap, compiled, range(9), "0" * 64)
        self.assertEqual(WorldStateArtifact.bind(snap, compiled, range(9), digest).meta["compiler_digest"], digest)
        X[2] += 0.5  # the string form re-checks the rows too
        with self.assertRaisesRegex(StaleWorldStateError, "snapshot rows differ"):
            WorldStateArtifact.bind(snap, compiled, range(9), digest)

    def test_compiler_weight_drift_between_passes_rejected(self):
        X, _, comp = self._fixture()

        class _Mutating(_CountingCorpus):  # first Pass-2 read (read 4 of 3 + 3) edits the compiler
            def __getitem__(self, s):
                if self.reads == 3:
                    with torch.no_grad():
                        comp.W_k2.weight.add_(0.1)
                return super().__getitem__(s)

        with torch.no_grad(), self.assertRaisesRegex(ValueError, "compiler weights or buffers changed"):
            comp.compile(_Mutating(X), 4)

    def test_float64_input_below_float32_precision_rejected(self):
        X, snap, comp = self._fixture()
        exact64 = X.astype(np.float64)
        nudged64 = exact64.copy()
        nudged64[3, 0] += 1e-12
        self.assertTrue(np.array_equal(nudged64.astype(np.float32), X))  # identical as float32
        with torch.no_grad():
            exact, nudged = comp.compile(exact64, 4), comp.compile(nudged64, 4)
        self.assertNotEqual(exact.provenance.input_sha256, nudged.provenance.input_sha256)
        WorldStateArtifact.bind(snap, exact, range(9), comp)  # the snapshot's exact rows, read as float64
        with self.assertRaisesRegex(StaleWorldStateError, "snapshot rows differ"):
            WorldStateArtifact.bind(snap, nudged, range(9), comp)

    def test_input_rows_mutated_after_hashing_never_reach_compute(self):
        X, snap, comp = self._fixture()
        with torch.no_grad():
            clean = comp.compile(X.copy(), 4)
        D = X.copy()
        real_update = world_state._InputDigest.update
        hashed, undo = [], []

        def racing_update(self_, x):  # after each block is hashed, edit the caller rows behind it until the next hash
            while undo:
                undo.pop()()
            real_update(self_, x)
            s = 4 * (len(hashed) % 3)
            hashed.append(s)
            saved = D[s : s + 4].copy()
            D[s : s + 4] = saved + 1.0
            undo.append(lambda s=s, saved=saved: D.__setitem__(slice(s, s + 4), saved))

        with torch.no_grad(), mock.patch.object(world_state._InputDigest, "update", racing_update):
            raced = comp.compile(D, 4)
        while undo:
            undo.pop()()
        self.assertEqual(len(hashed), 6)  # every block of both passes was edited right after hashing
        np.testing.assert_array_equal(D, X)
        self.assertEqual(raced.provenance.input_sha256, clean.provenance.input_sha256)
        for got, want in zip(raced, clean):
            self.assertTrue(torch.equal(got, want))
        WorldStateArtifact.bind(snap, raced, range(9), comp)

    def test_compiler_weights_changed_and_restored_mid_compile_never_reach_outputs(self):
        X, snap, comp = self._fixture()
        with torch.no_grad():
            clean = comp.compile(X.copy(), 4)
        saved: dict[str, torch.Tensor] = {}

        class _Swapping(_CountingCorpus):  # edit on the last first-pass read, restore on the first second-pass read
            def __getitem__(self, s):
                with torch.no_grad():
                    if self.reads == 2:
                        for n, p in comp.named_parameters():
                            saved[n] = p.clone()
                            p.add_(0.1)
                    elif self.reads == 3:
                        for n, p in comp.named_parameters():
                            p.copy_(saved[n])
                return super().__getitem__(s)

        with torch.no_grad():
            raced = comp.compile(_Swapping(X.copy()), 4)
        self.assertIn("W_q2.weight", saved)
        self.assertEqual(raced.provenance.compiler_digest, module_digest(comp))
        for got, want in zip(raced, clean):
            self.assertTrue(torch.equal(got, want))
        WorldStateArtifact.bind(snap, raced, range(9), comp)

    def test_caller_unit_ids_mutated_during_bind_are_ignored(self):
        X, snap, comp = self._fixture()
        perm = np.random.default_rng(5).permutation(9)
        with torch.no_grad():
            compiled = comp.compile(X[perm], 4)
        ref = WorldStateArtifact.bind(snap, compiled, perm.tolist(), comp)
        real_read = world_state._bind_read
        for caller_ids in (perm.astype(np.int64), perm.tolist()):
            with self.subTest(kind=type(caller_ids).__name__):
                def racing_read(*a, _ids=caller_ids, **kw):
                    out = real_read(*a, **kw)
                    _ids[:] = list(range(9))  # rows already verified: same id set, different order
                    return out

                with mock.patch.object(world_state, "_bind_read", racing_read):
                    art = WorldStateArtifact.bind(snap, compiled, caller_ids, comp)
                self.assertEqual(list(caller_ids), list(range(9)))
                for name in ("unit_ids", "P_idx", "P_val", "G"):
                    np.testing.assert_array_equal(getattr(art, name), getattr(ref, name))
                art.validate_against_snapshot(snap)

    def test_float64_snapshot_change_below_float32_precision_invalidates_bound_artifact(self):
        X, _, comp = self._fixture()
        for with_decoder in (False, True):
            with self.subTest(with_decoder=with_decoder):
                X64 = X.astype(np.float64)
                snap = _stub_snapshot(X64)
                if with_decoder:  # float64 row storage behind a row decoder
                    snap._X = X64
                    snap._decode_x_rows = lambda idx, *, dtype, _X=X64: _X[np.asarray(idx)].astype(dtype)
                with torch.no_grad():
                    compiled = comp.compile(X64.copy(), 4)
                art = WorldStateArtifact.bind(snap, compiled, range(9), comp)
                self.assertEqual(art.validate_against_snapshot(snap)["snapshot_input_sha256"],
                                 snapshot_input_digest(snap))
                bank = art.bind_detail_bank(snap)
                bank.validate(art, snapshot=snap, verify_bytes=True)
                X64[3, 0] += 1e-12
                self.assertTrue(np.array_equal(X64.astype(np.float32), X))  # identical as float32
                with self.assertRaisesRegex(StaleWorldStateError, "snapshot_input_sha256"):
                    art.validate_against_snapshot(snap)
                with self.assertRaises(StaleWorldStateError):
                    bank.validate(art, snapshot=snap)
                with self.assertRaisesRegex(StaleWorldStateError, "snapshot rows differ"):
                    WorldStateArtifact.bind(snap, compiled, range(9), comp)

    def test_int8_scale_change_below_float32_decode_invalidates_artifact_and_bank(self):
        from atlas.quant import dequantize_unit_int8

        Q = np.zeros((9, 16), np.int8)
        Q[np.arange(9), np.arange(9)] = 127
        scale = np.float32(1 / 127)  # a scale whose next float32 leaves the FP32 decode of code 127 unchanged
        for _ in range(256):
            if np.float32(127) * scale == np.float32(127) * np.nextafter(scale, np.float32(np.inf)):
                break
            scale = np.nextafter(scale, np.float32(np.inf))
        else:
            self.fail("no float32 scale with an FP32-invisible next value")
        inv = np.full(9, scale, np.float32)
        decode = lambda idx, *, dtype: dequantize_unit_int8(Q[np.asarray(idx)], inv[np.asarray(idx)], dtype=dtype)
        snap = _stub_snapshot(decode(range(9), dtype=np.float32))  # _raw_x: the FP32 compatibility decode
        snap._is_q8, snap._X, snap._X_inv, snap._decode_x_rows = True, Q, inv, decode
        comp = self._fixture()[2]
        with torch.no_grad():
            compiled = comp.compile(decode(range(9), dtype=np.float64), 4)  # the exact decode compile consumes
        art = WorldStateArtifact.bind(snap, compiled, range(9), comp)
        art.validate_against_snapshot(snap)
        bank = art.bind_detail_bank(snap)
        bank.validate(art, snapshot=snap, verify_bytes=True)
        f32, f64 = decode(range(9), dtype=np.float32), decode(range(9), dtype=np.float64)
        inv[3] = np.nextafter(inv[3], np.float32(np.inf))  # one-ULP scale change
        self.assertTrue(np.array_equal(decode(range(9), dtype=np.float32), f32))  # identical FP32 decode
        self.assertFalse(np.array_equal(decode(range(9), dtype=np.float64), f64))
        with torch.no_grad():
            recompiled = comp.compile(decode(range(9), dtype=np.float64), 4)
        self.assertNotEqual(recompiled.provenance.input_sha256, compiled.provenance.input_sha256)
        with self.assertRaisesRegex(StaleWorldStateError, "snapshot_input_sha256"):
            art.validate_against_snapshot(snap)
        with self.assertRaises(StaleWorldStateError):
            bank.validate(art, snapshot=snap)
        with self.assertRaisesRegex(StaleWorldStateError, "snapshot rows differ"):
            WorldStateArtifact.bind(snap, compiled, range(9), comp)

    def test_shared_view_decoder_mutation_after_snapshot_hash_rejected_at_bind(self):
        X, _, comp = self._fixture()
        edited = X.copy()
        edited[3] += 1.0
        perm = np.random.default_rng(6).permutation(9)
        with torch.no_grad():
            states = {"ascending": (comp.compile(edited, 4), np.arange(9)),
                      "permuted": (comp.compile(edited[perm], 4), perm)}
        for name, (compiled, ids) in states.items():
            with self.subTest(order=name):
                S = X.copy()  # decoder storage: contiguous ascending reads return views onto it
                snap = _stub_snapshot(S)
                snap._X = S
                views = []

                def decode(idx, *, dtype, _S=S):
                    idx = np.asarray(idx)
                    if dtype == _S.dtype and np.array_equal(idx, np.arange(idx[0], idx[0] + idx.size)):
                        views.append(_S[idx[0] : idx[0] + idx.size])
                        return views[-1]
                    return _S[idx].astype(dtype)

                snap._decode_x_rows = decode
                real_update = world_state._SnapshotInputDigest.update

                def racing_update(self_, rows, _S=S):  # storage edited right after the snapshot rows are hashed
                    real_update(self_, rows)
                    _S[3] = edited[3]

                with mock.patch.object(world_state._SnapshotInputDigest, "update", racing_update), \
                        self.assertRaisesRegex(StaleWorldStateError, "snapshot rows (differ|changed)"):
                    WorldStateArtifact.bind(snap, compiled, ids, comp)
                self.assertTrue(views and np.shares_memory(views[0], S))

    def test_bind_decodes_active_rows_in_bounded_blocks(self):
        n = 4097
        X = np.random.default_rng(9).standard_normal((n, 4)).astype(np.float32)
        snap = _stub_snapshot(X)
        decoded: list[int] = []

        def decode(idx, *, dtype):
            decoded.append(len(idx))
            return X[np.asarray(idx)].astype(dtype)

        snap._decode_x_rows = decode
        torch.manual_seed(9)
        comp = WorldStateCompiler(dim=4, n_slots=2, link_budget=1, n_heads=1, slot_interact=False)
        perm = np.random.default_rng(10).permutation(n)
        with torch.no_grad():
            ascending, permuted = comp.compile(X, 4096), comp.compile(X[perm], 4096)
        for compiled, ids, total in ((ascending, np.arange(n), n), (permuted, perm, 2 * n)):
            with self.subTest(ascending=total == n):
                decoded.clear()
                art = WorldStateArtifact.bind(snap, compiled, ids, comp)
                self.assertLessEqual(max(decoded), 4096)
                self.assertEqual(sum(decoded), total)
                art.validate_against_snapshot(snap)
        calls: list[int] = []

        def aba(idx, *, dtype):  # the first read serves one edited row; later reads are clean
            rows = X[np.asarray(idx)].astype(dtype)
            if not calls:
                rows[0, 0] += 1.0
            calls.append(len(idx))
            return rows

        snap._decode_x_rows = aba
        with self.assertRaisesRegex(StaleWorldStateError, "changed while binding"):
            WorldStateArtifact.bind(snap, permuted, perm, comp)

    def test_output_mutation_and_provenance_tamper_rejected(self):
        X, snap, comp = self._fixture()
        with torch.no_grad():
            clean, overridden = comp.compile(X.copy(), 4), comp.compile(X.copy(), 4, g0=comp.pass1(X, 4) + 1.0)
        with self.assertRaises(AttributeError):
            clean.provenance = None
        with self.assertRaises(dataclasses.FrozenInstanceError):
            overridden.provenance.g0_override = False
        with self.assertRaises(TypeError):  # the construction sentinel cannot be copied
            dataclasses.replace(overridden.provenance, g0_override=False)
        object.__setattr__(overridden.provenance, "g0_override", False)  # forced edit breaks the seal
        with self.assertRaisesRegex(StaleWorldStateError, "no compile-time custody"):
            WorldStateArtifact.bind(snap, overridden, range(9), comp)
        transplanted = world_state.CompiledWorldState(*overridden, provenance=clean.provenance)
        with self.assertRaisesRegex(StaleWorldStateError, "changed after compile"):
            WorldStateArtifact.bind(snap, transplanted, range(9), comp)
        for field_name, bump in (("G", 0.5), ("P_val", 0.25), ("P_idx", 1)):
            with self.subTest(field=field_name):
                with torch.no_grad():
                    compiled = comp.compile(X.copy(), 4)
                    getattr(compiled, field_name).add_(bump)  # in place, after compile
                with self.assertRaisesRegex(StaleWorldStateError, "changed after compile"):
                    WorldStateArtifact.bind(snap, compiled, range(9), comp)

    def test_bf16_no_grad_compile_binds(self):
        X, snap, comp = self._fixture()
        comp = comp.to(torch.bfloat16)
        with torch.no_grad():
            compiled = comp.compile(X.copy(), 4)
        self.assertEqual(compiled.G.dtype, torch.bfloat16)
        art = WorldStateArtifact.bind(snap, compiled, range(9), comp)
        self.assertTrue(np.all(np.isfinite(art.G)))
        np.testing.assert_array_equal(art.G, compiled.G.float().numpy().astype(np.float16))
        art.validate_against_snapshot(snap)
        with torch.no_grad():  # BF16 input rows (not only BF16 weights) bind as well
            bf16_rows = comp.compile(torch.from_numpy(X).to(torch.bfloat16), 4)
        self.assertEqual(bf16_rows.provenance.input_dtype, "torch.bfloat16")
        WorldStateArtifact.bind(snap, bf16_rows, range(9), comp).validate_against_snapshot(snap)

    def test_bind_reads_snapshot_rows_once(self):
        X, snap, comp = self._fixture()
        with torch.no_grad():
            compiled = comp.compile(X.copy(), 4)
        reads = []

        class _MutateAfterRead:  # rows change right after bind's read: binding must reflect that one read
            shape = X.shape

            def __getitem__(self, idx):
                reads.append(1)
                out = X[idx].copy()
                X[2] += 0.5
                return out

        snap._raw_x = _MutateAfterRead()
        art = WorldStateArtifact.bind(snap, compiled, range(9), comp)
        self.assertEqual(len(reads), 1)
        snap._raw_x = X
        with self.assertRaisesRegex(StaleWorldStateError, "snapshot_input_sha256"):
            art.validate_against_snapshot(snap)  # bound to the rows read, which are now stale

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

    def test_input_digest_decodes_active_rows_blockwise_without_full_materialization(self):
        import hashlib

        enc = HashingEncoder(dim=32)
        docs = [(f"s{i}.txt", f"distinct body {i} about topic {i * 7}\n".encode()) for i in range(9)]
        for storage in ("fp32", "int8"):
            with self.subTest(storage=storage):
                snap = AtlasSnapshot.build_from_sources(docs, enc, min_bytes=1, dense_storage=storage)
                snap.maintain(withdraw_sources=["s1.txt", "s4.txt"])  # retired rows stay in the columns
                ids = np.fromiter(sorted(int(u) for u in snap.active_ids), np.int64)
                self.assertLess(ids.size, snap._n)
                row_dt = np.dtype(np.float64 if storage == "int8" else np.float32)  # INT8: exact decode
                X = snap._decode_x_rows(np.arange(snap._n), dtype=row_dt)  # full-materialization reference
                from atlas.mcp_orient import snapshot_content_digest
                h = hashlib.sha256(
                    f"{world_state.FORMAT}:snapshot-input\n{snapshot_content_digest(snap)}\n".encode("utf-8"))
                h.update(f"rows={ids.size}:dim={X.shape[1]}:{row_dt.str}\n".encode("utf-8"))
                for s in range(0, ids.size, 2):
                    h.update(np.ascontiguousarray(X[ids[s : s + 2]], dtype=row_dt).tobytes())
                expected = h.hexdigest()
                art = self._artifact(snap)
                decoded: list[int] = []
                real = snap._decode_x_rows

                def spy(idx, **kw):
                    decoded.append(len(idx))
                    return real(idx, **kw)

                with mock.patch.object(type(snap), "_raw_x", new_callable=mock.PropertyMock,
                                       side_effect=AssertionError("full _raw_x materialized")), \
                        mock.patch.object(snap, "_decode_x_rows", side_effect=spy):
                    self.assertEqual(snapshot_input_digest(snap, block_rows=2), expected)
                    art.validate_against_snapshot(snap)
                self.assertTrue(decoded and max(decoded) <= 4096)
                self.assertEqual(sum(decoded[: (ids.size + 1) // 2]), ids.size)  # active rows only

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

    def test_legacy_persisted_artifacts_without_custody_recipe_fail_validation(self):
        """Pre-sealed-compile v1 files (FP32 digest unchanged, INT8 with the old FP32-decode digest) must recompile."""
        from atlas.mcp_orient import snapshot_content_digest

        enc = HashingEncoder(dim=32)
        docs = [(f"s{i}.txt", f"distinct body {i} about topic {i * 7}\n".encode()) for i in range(6)]
        with tempfile.TemporaryDirectory() as td:
            for storage in ("fp32", "int8"):
                with self.subTest(storage=storage):
                    snap = AtlasSnapshot.build_from_sources(docs, enc, min_bytes=1, dense_storage=storage)
                    fresh = self._artifact(snap)
                    self.assertEqual(fresh.meta["custody_recipe"], "sealed_compile_v1")
                    fresh_path = Path(td) / f"fresh-{storage}.npz"
                    fresh.save(fresh_path)
                    WorldStateArtifact.load(fresh_path).validate_against_snapshot(snap)
                    WorldStateArtifact.load(fresh_path, snapshot=snap)

                    legacy = WorldStateArtifact.load(fresh_path)
                    del legacy.meta["custody_recipe"]
                    if storage == "int8":  # the parent recipe hashed INT8 rows through their FP32 decode
                        ids = np.fromiter(sorted(int(u) for u in snap.active_ids), np.int64)
                        legacy.meta["snapshot_input_sha256"] = world_state._snapshot_input_digest_from_rows(
                            snapshot_content_digest(snap), snap._decode_x_rows(ids, dtype=np.float32), int(snap.dim))
                    legacy_path = Path(td) / f"legacy-{storage}.npz"
                    legacy.save(legacy_path)
                    reloaded = WorldStateArtifact.load(legacy_path)  # integrity intact: rejection is at validation
                    with self.assertRaisesRegex(StaleWorldStateError, "custody_recipe") as ctx:
                        reloaded.validate_against_snapshot(snap)
                    if storage == "fp32":  # binding digest still matches: only the recipe boundary rejects it
                        self.assertNotIn("snapshot_input_sha256", str(ctx.exception))
                    else:
                        self.assertIn("snapshot_input_sha256", str(ctx.exception))
                    with self.assertRaises(StaleWorldStateError):
                        WorldStateArtifact.load(legacy_path, snapshot=snap)
                    with self.assertRaises(StaleWorldStateError):
                        reloaded.bind_detail_bank(snap)

                    reloaded.meta["custody_recipe"] = "sealed_compile_v0"  # mismatched recipe fails the same way
                    with self.assertRaisesRegex(StaleWorldStateError, "custody_recipe"):
                        reloaded.validate_against_snapshot(snap)


class TestCompilerCheckpointGradients(unittest.TestCase):
    def test_checkpoint_chunks_matches_plain_gradients(self):
        torch.manual_seed(5)
        comp = WorldStateCompiler(dim=16, n_slots=8, link_budget=3, n_heads=4).double()
        D = torch.randn(45, 16, dtype=torch.float64)
        wG, wP = torch.randn(8, 16, dtype=torch.float64), torch.randn(45, 3, dtype=torch.float64)
        out = {}
        for ck in (False, True):
            comp.zero_grad(set_to_none=True)
            with mock.patch.object(world_state, "checkpoint", wraps=world_state.checkpoint) as spy:
                G, Pi, Pv = comp.compile(D, 7, checkpoint_chunks=ck)
            self.assertEqual(spy.call_count, 2 * math.ceil(45 / 7) if ck else 0)  # both passes, every chunk
            ((G * wG).sum() + (Pv * wP).sum()).backward()
            grads = {n: p.grad.clone() for n, p in comp.named_parameters()}
            out[ck] = (G.detach(), Pi, Pv.detach(), grads)
        G0, Pi0, Pv0, g0 = out[False]
        G1, Pi1, Pv1, g1 = out[True]
        torch.testing.assert_close(G1, G0, rtol=0, atol=0)
        self.assertTrue(torch.equal(Pi1, Pi0))
        torch.testing.assert_close(Pv1, Pv0, rtol=0, atol=0)
        for k in g0:
            torch.testing.assert_close(g1[k], g0[k], rtol=1e-12, atol=1e-14, msg=k)
        for k in ("slot_queries", "W_k.weight", "W_v.weight", "log_tau", "W_q2.weight", "W_v2.weight"):
            self.assertTrue(torch.any(g0[k] != 0), k)


class TestArtifactScale(unittest.TestCase):
    def test_scale_footprint_and_artifact_round_trip(self):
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
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ws.npz"
            art.save(path)
            file_bytes = path.stat().st_size
            self.assertLess(file_bytes, 2 * 1024 * 1024)
            loaded = WorldStateArtifact.load(path)
        loaded.posting_matrix()
        self.assertEqual(corpus.reads, 2 * math.ceil(n / 4096))


# ----------------------------------------------------------------------
# Bound detail bank fixtures
# ----------------------------------------------------------------------


def _synthetic_bound(snap, K: int = 8, L: int = 2, seed: int = 0) -> WorldStateArtifact:
    """Snapshot-bound artifact compiled from the snapshot's own rows (bind accepts only verified compiles)."""
    ids = np.array(sorted(int(u) for u in snap.active_ids), np.int64)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        comp = WorldStateCompiler(dim=snap._raw_x.shape[1], n_slots=K, link_budget=L, n_heads=1, slot_interact=False)
    with torch.no_grad():
        compiled = comp.compile(snap._raw_x[ids])
    return WorldStateArtifact.bind(snap, compiled, ids, comp)


def _sparse_stub(X: np.ndarray, active) -> SimpleNamespace:
    snap = _stub_snapshot(X)
    snap.active_ids = {int(u) for u in active}
    return snap


def _real_snap() -> AtlasSnapshot:
    return TestProvenanceAndCustody._snap(None)


class TestBoundLatentBank(unittest.TestCase):
    def _bank(self, snap=None):
        snap = _real_snap() if snap is None else snap
        art = _synthetic_bound(snap, K=4, L=2)
        return snap, art, art.bind_detail_bank(snap)

    def test_scale_warm_validation_integrity_and_withdrawal(self):
        n, d, K, L = 47_671, 512, 128, 4
        rng = np.random.default_rng(36)
        snap = _stub_snapshot(rng.standard_normal((n, d), dtype=np.float32))
        art = _synthetic_bound(snap, K=K, L=L, seed=36)
        bank = art.bind_detail_bank(snap)
        self.assertEqual(bank.D_norm.shape, (n, d))
        self.assertEqual(bank.unit_ids.shape, (n,))
        with mock.patch.object(world_state, "_compute_bank_sha256", wraps=world_state._compute_bank_sha256) as sha:
            for _ in range(20):
                bank.validate(art)
        self.assertEqual(sha.call_count, 0)  # warm validation never re-hashes the 97.6 MB bank
        bank.verify_integrity()
        art.withdraw_units([2])
        with self.assertRaisesRegex(StaleWorldStateError, "tombstoned"):
            bank.validate(art)

    def test_warm_validation_skips_full_hash(self):
        _, art, bank = self._bank()
        with mock.patch.object(world_state, "_compute_bank_sha256", wraps=world_state._compute_bank_sha256) as sha:
            bank.validate(art)
        self.assertEqual(sha.call_count, 0)  # hot custody checks never re-hash the bound bank
        bank.verify_integrity()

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
        snap._X[2] += np.float32(0.25)  # pointers / data_version unchanged
        with self.assertRaises(StaleWorldStateError):
            bank.validate(art, snapshot=snap)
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
        # A zero-row compile is undefined, so bind() cannot produce this; construct it like load() does.
        art = WorldStateArtifact(
            G=np.zeros((4, 16), np.float16), P_idx=np.zeros((0, 2), np.uint16), P_val=np.zeros((0, 2), np.float16),
            unit_ids=np.zeros(0, np.int64), active_mask=np.zeros(0, np.bool_),
            meta={"format": world_state.FORMAT, "custody_recipe": world_state._CUSTODY_RECIPE,
                  **world_state._snapshot_binding(snap), "compiler_digest": "empty"})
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
        snap.maintain(withdraw_sources=["b.txt"])  # new generation publishes
        old_bank.validate(old_art)  # self-consistent pair...
        with self.assertRaises(StaleWorldStateError):  # ...but not for the new generation
            old_bank.validate(old_art, snapshot=snap)
        new_art = _synthetic_bound(snap, K=4, L=2)
        new_bank = new_art.bind_detail_bank(snap)
        self.assertEqual(new_bank.unit_ids.tolist(), [0, 2, 3])
        for bank, art in ((old_bank, new_art), (new_bank, old_art)):
            with self.assertRaises(StaleWorldStateError):
                bank.validate(art)

    def test_withdrawal_after_binding_fails_closed(self):
        _, art, bank = self._bank()
        art.withdraw_units([2])
        with self.assertRaisesRegex(StaleWorldStateError, "tombstoned"):
            bank.validate(art)

    def test_sparse_unit_ids_map_exact_vectors(self):
        rng = np.random.default_rng(37)
        X = rng.standard_normal((50, 16)).astype(np.float32)
        active = [2, 5, 11, 30, 47]
        snap = _sparse_stub(X, active)
        _, art, bank = self._bank(snap)
        self.assertEqual(bank.unit_ids.tolist(), active)
        for row, u in enumerate(bank.unit_ids.tolist()):
            np.testing.assert_allclose(bank.D_norm[row], X[u] / np.linalg.norm(X[u]), rtol=1e-6, atol=1e-7)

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
