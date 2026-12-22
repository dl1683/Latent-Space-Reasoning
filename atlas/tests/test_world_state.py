"""CPU verification of the (G, P) world-state compiler, artifact custody, and bound latent banks."""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import math
import os
import tempfile
import threading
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


GiB = 1024 ** 3
_REAL_HOST_RAM = world_state._host_ram_bytes  # the real probe, exercised explicitly where telemetry itself is tested
_STEADY_RAM = (8 * GiB, 64 * GiB)  # (used, available): far below the 52 GiB used-RAM ceiling
_MODULE_PATCHES: list = []


def setUpModule() -> None:
    """Every detail-bank admission in this file reads fixed host-RAM telemetry (never the machine's real load,
    e.g. a workstation already at 52 GiB used) and no RAM env overrides; tests that probe admission patch
    _host_ram_bytes themselves."""
    _MODULE_PATCHES[:] = [mock.patch.object(world_state, "_host_ram_bytes", lambda: _STEADY_RAM),
                          mock.patch.dict(os.environ)]
    for p in _MODULE_PATCHES:
        p.start()
    for k in (world_state._BANK_MAX_BYTES_ENV, world_state._BANK_RAM_CEILING_ENV):
        os.environ.pop(k, None)


def tearDownModule() -> None:
    while _MODULE_PATCHES:
        _MODULE_PATCHES.pop().stop()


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
                           active_ids=set(range(len(X))), _pointer_at=ptr, _raw_x=X, _lock=threading.RLock())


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
        relabel = dict(data_version=int(snap.data_version), snapshot_sha256=snapshot_content_digest(snap),
                       snapshot_input_sha256=snapshot_input_digest(snap))
        with self.assertRaisesRegex(StaleWorldStateError, "retired units still active: \\[1\\]"):
            _resealed(art, **relabel).validate_against_snapshot(snap)  # a validly sealed relabel: row check rejects
        art.meta.update(relabel)  # in place: the pin rejects it before any snapshot read
        with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
            art.validate_against_snapshot(snap)
        # The in-place relabel is unrecorded drift from the pinned bound state: no withdrawal, save or bank.
        for blocked in (lambda: art.withdraw_units([1]), lambda: art.save(Path(tempfile.gettempdir()) / "never.npz"),
                        lambda: art.bind_detail_bank(snap)):
            with self.assertRaises(StaleWorldStateError):
                blocked()
        self.assertFalse(art.tombstoned_dirty)
        from dataclasses import replace as dc_replace
        with self.assertRaisesRegex(StaleWorldStateError, "seal"):  # reassembly from doctored sealed meta
            dc_replace(art)
        with self.assertRaisesRegex(StaleWorldStateError, "custody seal"):  # stripping the seal fails construction too
            dc_replace(art, meta=world_state._seal_body(art.meta))
        art = _resealed(art)  # test-only re-mint of the relabeled meta (a deliberate in-process forgery)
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

                    loaded = WorldStateArtifact.load(fresh_path)
                    # pre-recipe files carried neither the recipe nor the seal
                    legacy_meta = {k: v for k, v in loaded.meta.items()
                                   if k not in ("custody_recipe", world_state._SEAL_KEY)}
                    if storage == "int8":  # the parent recipe hashed INT8 rows through their FP32 decode
                        ids = np.fromiter(sorted(int(u) for u in snap.active_ids), np.int64)
                        legacy_meta["snapshot_input_sha256"] = world_state._snapshot_input_digest_from_rows(
                            snapshot_content_digest(snap), snap._decode_x_rows(ids, dtype=np.float32), int(snap.dim))
                    del loaded.meta["custody_recipe"]  # editing a loaded artifact in place is drift, not a re-save
                    with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
                        loaded.save(Path(td) / "never.npz")
                    legacy = WorldStateArtifact(G=loaded.G, P_idx=loaded.P_idx, P_val=loaded.P_val,
                                                unit_ids=loaded.unit_ids, active_mask=loaded.active_mask,
                                                meta=legacy_meta)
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

                    v0 = WorldStateArtifact(G=loaded.G, P_idx=loaded.P_idx, P_val=loaded.P_val,
                                            unit_ids=loaded.unit_ids, active_mask=loaded.active_mask,
                                            meta={**legacy_meta, "custody_recipe": "sealed_compile_v0"})
                    with self.assertRaisesRegex(StaleWorldStateError, "custody_recipe"):
                        v0.validate_against_snapshot(snap)  # mismatched recipe fails the same way
                    reloaded.meta["custody_recipe"] = "sealed_compile_v0"  # in place: unrecorded drift
                    with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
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


def _sealed_artifact(meta: dict, **arrays) -> WorldStateArtifact:
    """Direct construction the way bind() mints it: `meta` sealed over exactly these arrays (custody needs the seal)."""
    arrays = {k: world_state._bytes_backed(a, world_state._ARRAYS[k][0]) for k, a in arrays.items()}
    return WorldStateArtifact(meta=world_state._sealed_meta(meta, arrays), **arrays)


def _resealed(art: WorldStateArtifact, **meta_changes) -> WorldStateArtifact:
    """Test-only re-mint of a bound artifact with edited meta (a plain dataclasses.replace now fails its seal)."""
    return _sealed_artifact({**art.meta, **meta_changes}, **{k: getattr(art, k) for k in world_state._ARRAYS})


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
        real_header = WorldStateArtifact._snapshot_problems  # bind_detail_bank's header-only snapshot check
        calls = []

        def racing(self_, s, **kw):
            calls.append(1)
            out = real_header(self_, s, **kw)
            if len(calls) == 1:
                s._X[2] += np.float32(0.25)  # lands after validation, before extraction
            return out

        with mock.patch.object(WorldStateArtifact, "_snapshot_problems", racing):
            with self.assertRaisesRegex(StaleWorldStateError, "do not match bound snapshot_input_sha256"):
                art.bind_detail_bank(snap)
        self.assertEqual(len(calls), 1)  # the extracted-row digest catches it before the re-check

    def test_aba_row_swap_during_extraction_fails_closed(self):
        X = np.random.default_rng(44).standard_normal((6, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        art = _synthetic_bound(snap, K=4, L=2)
        real = WorldStateArtifact.validate_against_snapshot
        real_header = WorldStateArtifact._snapshot_problems  # bind_detail_bank's header-only snapshot check
        before = real(art, snap)
        calls = []

        class _SwapOnce:  # serves swapped rows to the extraction, then restores _raw_x (ABA)
            shape = X.shape

            def __getitem__(self, idx):
                snap._raw_x = X
                rows = X[idx].copy()
                rows[[0, 1]] = rows[[1, 0]]
                return rows

        def racing(self_, s, **kw):
            calls.append(1)
            out = real_header(self_, s, **kw)
            if len(calls) == 1:
                s._raw_x = _SwapOnce()  # after pre-validation, before extraction
            return out

        with mock.patch.object(WorldStateArtifact, "_snapshot_problems", racing):
            with self.assertRaisesRegex(StaleWorldStateError, "do not match bound snapshot_input_sha256"):
                art.bind_detail_bank(snap)
        self.assertEqual(len(calls), 1)  # caught by the row digest, before the re-check runs
        self.assertIs(snap._raw_x, X)  # restored: the post-extraction re-check alone would pass
        self.assertEqual(real(art, snap), before)

    def test_artifact_mutation_mid_bind_fails_closed(self):
        X = np.random.default_rng(42).standard_normal((6, 16)).astype(np.float32)

        def bumped(a, name, delta):  # arrays are frozen: a mutation must rebind a modified copy
            x = np.array(getattr(a, name), copy=True)
            x[0, 0] = x.dtype.type(float(x[0, 0]) + delta)
            setattr(a, name, x)

        def swap_ids(a):
            a.unit_ids = a.unit_ids[[1, 0, 2, 3, 4, 5]]  # same id set: the snapshot check alone misses it

        def bump_p_val(a):
            bumped(a, "P_val", 0.25)

        def bump_g(a):
            bumped(a, "G", 1.0)

        for mutate in (swap_ids, bump_p_val, bump_g):
            with self.subTest(mutation=mutate.__name__):
                snap = _stub_snapshot(X)
                art = _synthetic_bound(snap, K=4, L=2)
                for name in ("unit_ids", "P_val", "G", "active_mask"):  # in-place writes are impossible
                    arr = getattr(art, name)
                    self.assertFalse(arr.flags.writeable)
                    with self.assertRaises(ValueError):
                        arr.setflags(write=True)
                with self.assertRaises(ValueError):
                    art.G[0, 0] = 0
                # Isolate the artifact-side checks: bind the stand-in digest at construction (re-pinned).
                art = _resealed(art, snapshot_input_sha256="pinned")
                seen = []

                class _Racing:  # the extraction read itself mutates the artifact
                    shape = X.shape

                    def __getitem__(self, idx, _art=art, _mutate=mutate):
                        if not seen:  # the first extraction read mutates once (swap_ids is self-inverse)
                            _mutate(_art)
                        seen.append(np.array(idx, copy=True))
                        return X[idx]

                snap._raw_x = _Racing()
                with mock.patch.object(world_state, "snapshot_input_digest", return_value="pinned"), \
                        mock.patch.object(world_state._SnapshotInputDigest, "hexdigest", return_value="pinned"):
                    with self.assertRaisesRegex(StaleWorldStateError, "changed while binding"):
                        art.bind_detail_bank(snap)
                self.assertEqual(len(seen), 2)  # decode + post-extraction verification pass
                for s in seen:
                    np.testing.assert_array_equal(s, np.arange(6))  # both read with the pre-mutation copy

    def test_empty_bank_binds_and_validates(self):
        X = np.random.default_rng(43).standard_normal((5, 16)).astype(np.float32)
        snap = _sparse_stub(X, [])
        # A zero-row compile is undefined, so bind() cannot produce this; construct it like load() does.
        art = _sealed_artifact(
            {"format": world_state.FORMAT, "custody_recipe": world_state._CUSTODY_RECIPE,
             **world_state._snapshot_binding(snap), "compiler_digest": "empty"},
            G=np.zeros((4, 16), np.float16), P_idx=np.zeros((0, 2), np.uint16), P_val=np.zeros((0, 2), np.float16),
            unit_ids=np.zeros(0, np.int64), active_mask=np.zeros(0, np.bool_))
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



class TestBoundStatePinAndBoundedBank(unittest.TestCase):
    """P1a: bound_state_sha256 pin + frozen arrays; P1b: blockwise detail-bank decode with RAM admission."""

    def test_pin_set_at_bind_and_load_and_arrays_frozen(self):
        snap = _stub_snapshot(np.random.default_rng(7).standard_normal((6, 16)).astype(np.float32))
        art = _synthetic_bound(snap, K=4, L=2)
        self.assertEqual(art.bound_state_sha256, art.content_sha256())
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ws.npz"
            art.save(path)
            loaded = WorldStateArtifact.load(path)
        self.assertEqual(loaded.bound_state_sha256, art.bound_state_sha256)
        for a in (art, loaded):
            for name in world_state._ARRAYS:
                arr = getattr(a, name)
                self.assertFalse(arr.flags.writeable, name)
                with self.assertRaises(ValueError):
                    arr.setflags(write=True)  # bytes-backed: can never be made writeable again
        with self.assertRaises(AttributeError):
            art._bound_state_sha256 = "0" * 64
        caller_meta = dict(art.meta)  # the constructor keeps a private meta copy
        fresh = WorldStateArtifact(G=art.G, P_idx=art.P_idx, P_val=art.P_val, unit_ids=art.unit_ids,
                                   active_mask=art.active_mask, meta=caller_meta)
        caller_meta["epoch_id"] = 999
        fresh.verify_bound_state()

    def test_tamper_fails_closed_before_extraction_and_save(self):
        X = np.random.default_rng(8).standard_normal((6, 16)).astype(np.float32)

        def rebind_g(a):
            a.G = (a.G + np.float16(0.5)).astype(np.float16)

        def edit_meta(a):
            a.meta["compiler_digest"] = "forged"

        def unrecorded_withdrawal(a):
            mask = np.array(a.active_mask, copy=True)
            mask[1] = False
            a.active_mask = mask  # bypasses withdraw_units: drift, not a recorded withdrawal

        def reorder_ids(a):
            a.unit_ids = a.unit_ids[::-1].copy()

        for tamper in (rebind_g, edit_meta, unrecorded_withdrawal, reorder_ids):
            with self.subTest(tamper=tamper.__name__):
                snap = _stub_snapshot(X)
                art = _synthetic_bound(snap, K=4, L=2)
                tamper(art)
                reads = []
                real_read = world_state._read_rows
                with mock.patch.object(world_state, "_read_rows", lambda *a: reads.append(1) or real_read(*a)):
                    with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
                        art.bind_detail_bank(snap)
                    with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
                        art.validate_against_snapshot(snap)  # standalone validation pins first, too
                self.assertEqual(reads, [])  # refused before any row is read
                with tempfile.TemporaryDirectory() as td, \
                        self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
                    art.save(Path(td) / "ws.npz")
                with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
                    art.withdraw_units([0])  # a withdrawal never launders earlier tampering
                with self.assertRaises(StaleWorldStateError):
                    art.verify_bound_state()

    def test_recorded_withdrawal_repins_and_persists(self):
        snap = _stub_snapshot(np.random.default_rng(9).standard_normal((6, 16)).astype(np.float32))
        art = _synthetic_bound(snap, K=4, L=2)
        before = art.bound_state_sha256
        self.assertEqual(art.withdraw_units([2, 4]), 2)
        self.assertNotEqual(art.bound_state_sha256, before)
        self.assertEqual(art.verify_bound_state(), art.bound_state_sha256)
        self.assertFalse(art.active_mask.flags.writeable)
        self.assertEqual(art.retired_unit_ids.tolist(), [2, 4])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ws.npz"
            art.save(path)
            loaded = WorldStateArtifact.load(path)
        self.assertEqual(loaded.bound_state_sha256, art.bound_state_sha256)
        self.assertEqual(loaded.retired_unit_ids.tolist(), [2, 4])

    @staticmethod
    def _reference_bank(rows: np.ndarray, fp16: bool) -> np.ndarray:
        """The pre-blockwise whole-bank recipe: cast once, optional fp16 round trip, normalize."""
        raw = np.ascontiguousarray(rows, dtype=np.float32)
        if fp16:
            raw = raw.astype(np.float16).astype(np.float32)
        return raw / np.maximum(np.linalg.norm(raw, axis=-1, keepdims=True), np.float32(1e-8))

    def test_blockwise_bank_is_byte_identical_across_block_sizes(self):
        X = np.random.default_rng(10).standard_normal((11, 16)).astype(np.float32)
        X[3] = 0.0  # zero row exercises the norm floor
        stub = _stub_snapshot(X)
        stub_art = _synthetic_bound(stub, K=4, L=2)
        int8 = AtlasSnapshot.build_from_sources(
            [(f"s{i}.txt", f"distinct body {i} about topic {i * 7}\n".encode()) for i in range(9)],
            HashingEncoder(dim=32), min_bytes=1, dense_storage="int8")
        int8_art = TestProvenanceAndCustody._artifact(None, int8)
        for snap, art in ((stub, stub_art), (int8, int8_art)):
            ids = np.array(art.unit_ids, copy=True)
            rows = world_state._snapshot_rows(snap, world_state._read_rows(snap, ids, world_state._snapshot_row_dtype(snap)))
            for fp16 in (False, True):
                ref = self._reference_bank(rows, fp16)
                for block in (1, 2, 4, 4096):
                    with self.subTest(snap=type(snap).__name__, fp16=fp16, block=block):
                        bank = art.bind_detail_bank(snap, fp16_quantize=fp16, block_rows=block)
                        self.assertEqual(bank.D_norm.tobytes(), ref.tobytes())
                        self.assertFalse(bank.D_norm.flags.writeable)
                        bank.validate(art, snapshot=snap, verify_bytes=True)
        with self.assertRaises(ValueError):
            stub_art.bind_detail_bank(stub, block_rows=0)

    def test_blockwise_reads_are_bounded_and_digest_checked(self):
        X = np.random.default_rng(11).standard_normal((10, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        art = _synthetic_bound(snap, K=4, L=2)
        sizes = []

        class _Counting:
            shape = X.shape

            def __getitem__(self, idx):
                sizes.append(len(np.atleast_1d(idx)))
                return X[idx]

        snap._raw_x = _Counting()
        with mock.patch.object(world_state, "snapshot_input_digest", return_value=art.meta["snapshot_input_sha256"]):
            art.bind_detail_bank(snap, block_rows=4)
        self.assertEqual(sizes, [4, 4, 2] * 2)  # decode + post-extraction verify, never the whole bank at once

        flips = {"n": 0}

        class _SwapThird:  # third block returns different rows: the incremental digest must catch it
            shape = X.shape

            def __getitem__(self, idx):
                flips["n"] += 1
                return X[idx] + (1.0 if flips["n"] == 3 else 0.0)

        snap._raw_x = _SwapThird()
        with mock.patch.object(world_state, "snapshot_input_digest", return_value=art.meta["snapshot_input_sha256"]):
            with self.assertRaisesRegex(StaleWorldStateError, "do not match bound snapshot_input_sha256"):
                art.bind_detail_bank(snap, block_rows=4)

    def test_ram_admission_fails_closed_before_any_row_read(self):
        """Only _host_ram_bytes is mocked (never the snapshot validation): every refusal reads zero rows."""
        X = np.random.default_rng(12).standard_normal((6, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        art = _synthetic_bound(snap, K=4, L=2)
        itemsize = world_state._snapshot_row_dtype(snap).itemsize  # float64 decode for a stand-in
        steady = lambda: _STEADY_RAM
        with mock.patch.object(world_state, "_host_ram_bytes", steady):
            need = world_state._admit_bank_ram(6, 16, itemsize, 4096, None)
        self.assertEqual(need, 2 * 6 * 16 * 4 + 6 * 16 * (2 * itemsize + 12))
        reserve, ceiling = world_state._BANK_RAM_RESERVE_BYTES, world_state._BANK_RAM_USED_CEILING_BYTES
        reads = []
        real_read = world_state._read_rows
        cases = [({"max_bank_bytes": need - 1}, steady, "cap"),
                 ({}, lambda: (8 * GiB, reserve + need - 1), "available"),
                 ({}, lambda: (ceiling - need + 1, 64 * GiB), "used-RAM ceiling"),
                 ({}, mock.Mock(side_effect=OSError("no telemetry")), "telemetry unavailable")]
        for kwargs, probe, msg in cases:
            with self.subTest(msg=msg), \
                    mock.patch.object(world_state, "_read_rows", lambda *a: reads.append(1) or real_read(*a)), \
                    mock.patch.object(world_state, "_host_ram_bytes", probe):
                with self.assertRaisesRegex(MemoryError, msg):
                    art.bind_detail_bank(snap, **kwargs)
        self.assertEqual(reads, [])
        with mock.patch.dict(os.environ, {world_state._BANK_MAX_BYTES_ENV: str(need - 1)}):
            with self.assertRaisesRegex(MemoryError, "cap"):
                art.bind_detail_bank(snap)
        with mock.patch.object(world_state, "_host_ram_bytes", lambda: (ceiling - need, reserve + need)):
            self.assertEqual(art.bind_detail_bank(snap, max_bank_bytes=need).n, 6)  # exactly fits all three limits
        self.assertGreater(_REAL_HOST_RAM()[1], 0)  # the real probe (patched out for admission above)
        with mock.patch.dict("sys.modules", {"psutil": None}):  # stdlib fallback (Win32 / /proc / sysconf)
            used, avail = _REAL_HOST_RAM()
            self.assertGreater(avail, 0)
            self.assertGreaterEqual(used, 0)
        empty = _sealed_artifact(
            {"format": world_state.FORMAT, "custody_recipe": world_state._CUSTODY_RECIPE,
             **world_state._snapshot_binding(_sparse_stub(X, [])), "compiler_digest": "empty"},
            G=np.zeros((4, 16), np.float16), P_idx=np.zeros((0, 2), np.uint16), P_val=np.zeros((0, 2), np.float16),
            unit_ids=np.zeros(0, np.int64), active_mask=np.zeros(0, np.bool_))
        self.assertEqual(empty.bind_detail_bank(_sparse_stub(X, []), max_bank_bytes=0).n, 0)  # N=0 still binds

    def test_zero_byte_cap_decodes_zero_rows_on_a_real_snapshot(self):
        """P1-4: no unguarded decode. On a real (unmocked) AtlasSnapshot, max_bank_bytes=0 with block_rows=1 refuses
        with ZERO rows decoded; an admitted bind makes exactly two guarded streaming passes (decode + post-extraction
        verification), each decoding every active row once, block by block."""
        snap = _real_snap()
        art = _synthetic_bound(snap, K=4, L=2)
        decoded: list[int] = []
        real_decode = snap._decode_x_rows
        snap._decode_x_rows = lambda idx, **kw: decoded.append(len(idx)) or real_decode(idx, **kw)
        with self.assertRaisesRegex(MemoryError, "cap"):
            art.bind_detail_bank(snap, max_bank_bytes=0, block_rows=1)
        self.assertEqual(decoded, [])
        bank = art.bind_detail_bank(snap, block_rows=1)
        self.assertEqual(decoded, [1] * (2 * art.unit_ids.size))
        del snap._decode_x_rows
        bank.validate(art, snapshot=snap, verify_bytes=True)

    def test_withdrawal_rollback_fails_bank_validation(self):
        """P1-1: restoring the pre-withdrawal active_mask (and even meta) hashes back to the bank's binding digest,
        but no longer to the pin withdraw_units() moved: bank validation checks the live pin first."""
        X = np.random.default_rng(15).standard_normal((6, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        art = _synthetic_bound(snap, K=4, L=2)
        bank = art.bind_detail_bank(snap)
        old_mask, old_meta = art.active_mask, copy.deepcopy(art.meta)
        art.withdraw_units([0])
        art.active_mask = old_mask  # the reviewer's counterexample
        self.assertNotEqual(art.content_sha256(), art.bound_state_sha256)
        for check in (lambda: bank.validate(art, snapshot=snap), lambda: bank.validate(art),
                      lambda: bank.extract_rows([0], art)):
            with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
                check()
        art.meta = old_meta  # full rollback: content now equals the digest the bank captured at binding
        self.assertEqual(art.content_sha256(), bank.artifact_sha256)
        self.assertFalse(art.tombstoned_dirty)
        with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
            bank.validate(art, snapshot=snap)
        with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
            art.validate_against_snapshot(snap)  # standalone: the rolled-back artifact matches the snapshot, not its pin

    def test_withdrawal_during_extract_rows_hash_fails_closed(self):
        """TOCTOU: withdrawing the requested unit while extract_rows hashes/copies the bank must not leak its row."""
        X = np.random.default_rng(16).standard_normal((6, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        real_sha = world_state._compute_bank_sha256
        for kw in ({}, {"snapshot": snap}):
            with self.subTest(with_snapshot=bool(kw)):
                art = _synthetic_bound(snap, K=4, L=2)
                bank = art.bind_detail_bank(snap)
                unit = int(bank.unit_ids[0])  # the requested row's unit

                def withdraw_mid_hash(*a, _art=art, _unit=unit, **k):
                    if not _art.tombstoned_dirty:
                        _art.withdraw_units([_unit])
                    return real_sha(*a, **k)

                with mock.patch.object(world_state, "_compute_bank_sha256", side_effect=withdraw_mid_hash):
                    with self.assertRaisesRegex(StaleWorldStateError, "tombstoned|changed"):
                        bank.extract_rows([0], art, **kw)
                self.assertTrue(art.tombstoned_dirty)  # the withdrawal really landed mid-call

    def test_withdrawal_during_final_array_equal_fails_closed_without_snapshot(self):
        """The requested unit withdrawn inside the post-copy validate's np.array_equal (after its tombstone check
        already passed) must not release the row: the final fence under the withdrawal lock catches it."""
        X = np.random.default_rng(18).standard_normal((6, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        art = _synthetic_bound(snap, K=4, L=2)
        bank = art.bind_detail_bank(snap)
        unit, real_eq, bank_eqs = int(bank.unit_ids[0]), np.array_equal, []

        def withdraw_on_final_eq(a, b, *args, **kw):
            if b is bank.unit_ids:  # validate's unit_ids comparison: 1st = fail-fast, 2nd = post-copy
                bank_eqs.append(1)
                if len(bank_eqs) == 2:
                    art.withdraw_units([unit])
            return real_eq(a, b, *args, **kw)

        with mock.patch.object(world_state.np, "array_equal", side_effect=withdraw_on_final_eq):
            with self.assertRaisesRegex(StaleWorldStateError, "changed during extract_rows"):
                bank.extract_rows([0], art)
        self.assertEqual(len(bank_eqs), 2)
        self.assertTrue(art.tombstoned_dirty)  # the withdrawal really landed inside the final validation

    def test_generation_advance_or_retirement_during_fence_lock_wait_fails_closed(self):
        """The snapshot generation and requested-unit liveness are read INSIDE the release fence: a data_version
        advance (or the requested unit retired) while extract_rows waits on the withdrawal lock must not release."""
        X = np.random.default_rng(19).standard_normal((6, 16)).astype(np.float32)

        def advance(s, _u):
            s.data_version += 1

        def retire(s, u):
            s.active_ids.discard(u)

        def same_version_replacement(s, _u):
            # A refresh can replace content without advancing epoch/data_version in a stubbed or
            # malformed publication. The final fence must use snapshot identity, not just counters.
            s._pointer_at = lambda uid: SimpleNamespace(
                source_id=f"replacement-{uid}", byte_start=uid, byte_end=uid + 1, sha256="1" * 64
            )

        for race in (advance, retire, same_version_replacement):
            with self.subTest(race=race.__name__):
                snap = _stub_snapshot(X)
                art = _synthetic_bound(snap, K=4, L=2)
                bank = art.bind_detail_bank(snap)
                unit, real_lock, waiting = int(bank.unit_ids[0]), threading.RLock(), threading.Event()

                class _SignalingLock:  # signals when a caller starts waiting, then blocks on the real lock
                    def __enter__(self):
                        waiting.set()
                        return real_lock.__enter__()

                    def __exit__(self, *exc):
                        return real_lock.__exit__(*exc)

                result: dict = {}

                def worker():
                    try:
                        result["out"] = bank.extract_rows([0], art, snapshot=snap)
                    except BaseException as e:  # noqa: BLE001 - surfaced to the main thread below
                        result["err"] = e

                with real_lock:
                    object.__setattr__(art, "_withdraw_lock", _SignalingLock())
                    t = threading.Thread(target=worker)
                    t.start()
                    self.assertTrue(waiting.wait(30))  # worker passed validation and now contends on the fence
                    race(snap, unit)
                t.join(30)
                self.assertFalse(t.is_alive())
                self.assertNotIn("out", result)
                self.assertIsInstance(result.get("err"), StaleWorldStateError)
                self.assertIn("changed during extract_rows", str(result["err"]))

    def test_withdrawal_or_rollback_during_snapshot_read_fails_standalone_validation(self):
        """validate_against_snapshot re-pins AFTER the snapshot read: a withdrawal (pin moves, tombstoned) or a
        withdrawal rolled back (content no longer matches the pin) racing the row decode fails closed."""
        X = np.random.default_rng(17).standard_normal((6, 16)).astype(np.float32)

        def withdraw(a):
            a.withdraw_units([0])

        def withdraw_and_roll_back(a):
            old_mask, old_meta = a.active_mask, copy.deepcopy(a.meta)
            a.withdraw_units([0])
            a.active_mask, a.meta = old_mask, old_meta

        for race in (withdraw, withdraw_and_roll_back):
            with self.subTest(race=race.__name__):
                snap = _stub_snapshot(X)
                art = _synthetic_bound(snap, K=4, L=2)
                art.validate_against_snapshot(snap)  # clean baseline
                fired: list[int] = []
                real_read = world_state._read_rows

                def racing_read(*a, _art=art, _race=race):
                    if not fired:
                        fired.append(1)
                        _race(_art)
                    return real_read(*a)

                with mock.patch.object(world_state, "_read_rows", racing_read):
                    with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256|changed during"):
                        art.validate_against_snapshot(snap)
                self.assertEqual(fired, [1])  # the race really landed inside the snapshot read

    def test_epoch_rotation_during_decode_fails_standalone_validation(self):
        """P1: a real AtlasSnapshot.maintain(rotate_epoch=True) landing while validate_against_snapshot decodes rows
        (epoch 1 -> 2) must fail closed, never return the epoch-1 binding as verified."""
        snap = _real_snap()
        art = _synthetic_bound(snap, K=4, L=2)
        epoch0 = int(snap.epoch_id)
        self.assertEqual(art.validate_against_snapshot(snap)["epoch_id"], epoch0)  # clean baseline
        fired: list[int] = []
        real_read = world_state._read_rows

        def rotating_read(*a):
            if not fired:
                fired.append(1)
                snap.maintain(rotate_epoch=True, encoder=HashingEncoder(dim=32))
            return real_read(*a)

        with mock.patch.object(world_state, "_read_rows", rotating_read):
            with self.assertRaisesRegex(StaleWorldStateError, "snapshot changed during validation"):
                art.validate_against_snapshot(snap)
        self.assertEqual(fired, [1])  # the rotation really landed inside the decode
        self.assertEqual(int(snap.epoch_id), epoch0 + 1)
        with self.assertRaises(StaleWorldStateError):  # and the new generation is (still) rejected afterwards
            art.validate_against_snapshot(snap)

    def test_tombstoned_artifact_decodes_zero_rows(self):
        """P2: an already-tombstoned artifact is rejected before any snapshot row is decoded."""
        snap = _real_snap()
        art = _synthetic_bound(snap, K=4, L=2)
        art.withdraw_units([int(art.unit_ids[0])])
        self.assertTrue(art.tombstoned_dirty)
        reads: list[int] = []
        real_read = world_state._read_rows
        with mock.patch.object(world_state, "_read_rows", lambda *a: reads.append(1) or real_read(*a)), \
                mock.patch.object(world_state, "snapshot_input_digest",
                                  side_effect=AssertionError("snapshot rows decoded")):
            with self.assertRaisesRegex(StaleWorldStateError, "tombstoned units"):
                art.validate_against_snapshot(snap)
        self.assertEqual(reads, [])  # 0 decoded rows

    def test_reassembly_from_sealed_meta_fails_closed(self):
        """P1-2: dataclasses.replace() with forged arrays (or a rolled-back mask) cannot mint a fresh trusted pin."""
        X = np.random.default_rng(16).standard_normal((6, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        art = _synthetic_bound(snap, K=4, L=2)
        self.assertIsInstance(art.meta[world_state._SEAL_KEY], str)
        forged_G = (art.G + np.float16(0.5)).astype(np.float16)
        for changes in ({"G": forged_G}, {"P_val": np.zeros_like(art.P_val)},
                        {"meta": {**art.meta, "compiler_digest": "forged"}}):
            with self.subTest(changed=sorted(changes)), self.assertRaisesRegex(StaleWorldStateError, "seal"):
                dataclasses.replace(art, **changes)
        same = dataclasses.replace(art)  # unchanged reassembly keeps the same sealed content and pin
        self.assertEqual(same.bound_state_sha256, art.bound_state_sha256)
        same.bind_detail_bank(snap)
        art.withdraw_units([1])  # withdraw_units re-mints the seal over the new mask...
        WorldStateArtifact(**{k: getattr(art, k) for k in world_state._ARRAYS}, meta=art.meta)
        with self.assertRaisesRegex(StaleWorldStateError, "seal"):  # ...so the old mask cannot be reassembled
            dataclasses.replace(art, active_mask=np.ones(art.unit_ids.size, np.bool_))
        with self.assertRaisesRegex(StaleWorldStateError, "custody seal"):  # an unsealed forgery never constructs
            dataclasses.replace(art, G=forged_G, meta=world_state._seal_body(art.meta))
        with tempfile.TemporaryDirectory() as td:  # the seal persists and is enforced on load
            path = Path(td) / "ws.npz"
            art.save(path)
            self.assertEqual(WorldStateArtifact.load(path).meta[world_state._SEAL_KEY], art.meta[world_state._SEAL_KEY])

    def test_withdraw_is_atomic_under_mid_withdrawal_meta_mutation(self):
        """P1-3a: a meta edit while unit_ids is read or rows are looked up is never folded into the new pin, even
        for an empty withdrawal: nothing commits and the drift stays detectable."""
        X = np.random.default_rng(17).standard_normal((6, 16)).astype(np.float32)
        real_rows = WorldStateArtifact._rows

        class _MutatingIds:
            def __init__(self, art, ids):
                self.art, self.ids = art, ids

            def __array__(self, dtype=None, copy=None):
                self.art.meta["compiler_digest"] = "forged-mid-withdrawal"
                return np.array(self.ids, dtype=dtype)

        for ids in ([], [1]):
            for where in ("unit_ids", "_rows"):
                with self.subTest(ids=ids, where=where):
                    art = _synthetic_bound(_stub_snapshot(X), K=4, L=2)
                    pin, mask, meta = art.bound_state_sha256, art.active_mask, copy.deepcopy(art.meta)
                    if where == "unit_ids":
                        ctx, arg = contextlib.nullcontext(), _MutatingIds(art, ids)
                    else:
                        def racing_rows(table, unit_ids, _art=art):
                            _art.meta["compiler_digest"] = "forged-mid-withdrawal"
                            return real_rows(table, unit_ids)
                        ctx, arg = mock.patch.object(WorldStateArtifact, "_rows", staticmethod(racing_rows)), ids
                    with ctx, self.assertRaisesRegex(StaleWorldStateError, "during withdraw_units"):
                        art.withdraw_units(arg)
                    self.assertEqual(art.bound_state_sha256, pin)  # pin not moved
                    self.assertIs(art.active_mask, mask)  # mask not committed
                    with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
                        art.verify_bound_state()  # the mutation stays visible as drift, never laundered
                    art.meta = meta
                    art.verify_bound_state()

    def test_withdrawal_during_final_snapshot_validation_returns_no_bank(self):
        """P1-3b: a withdrawal racing the final header check is caught by the artifact fence that runs after it."""
        X = np.random.default_rng(18).standard_normal((6, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        art = _synthetic_bound(snap, K=4, L=2)
        real = WorldStateArtifact._snapshot_problems
        calls = []

        def racing(self_, s, **kw):
            out = real(self_, s, **kw)  # every snapshot read of this check has happened
            calls.append(1)
            if len(calls) == 2:  # the final (post-extraction) header check
                self_.withdraw_units([0])
            return out

        with mock.patch.object(WorldStateArtifact, "_snapshot_problems", racing):
            with self.assertRaisesRegex(StaleWorldStateError, "changed while binding"):
                art.bind_detail_bank(snap)
        self.assertEqual(len(calls), 2)
        self.assertTrue(art.tombstoned_dirty)

    def test_meta_forged_inside_snapshot_reads_cannot_steer_the_bank_digest(self):
        """The digest target and row ids are captured from the verified state before any snapshot code runs: rows
        altered with meta re-pointed at their digest inside the first header check (a forger would restore it in
        the final one) fail at the extracted-row digest, and no bank is returned."""
        X = np.random.default_rng(20).standard_normal((6, 16)).astype(np.float32)
        snap = _stub_snapshot(X.copy())
        art = _synthetic_bound(snap, K=4, L=2)
        real = WorldStateArtifact._snapshot_problems
        calls, saved = [], {}

        def racing(self_, s, **kw):
            out = real(self_, s, **kw)
            calls.append(1)
            if len(calls) == 1:
                s._raw_x = X + np.float32(0.5)  # altered rows...
                saved["sha"] = self_.meta["snapshot_input_sha256"]
                self_.meta["snapshot_input_sha256"] = snapshot_input_digest(s)  # ...and meta re-pointed at them
            else:
                self_.meta["snapshot_input_sha256"] = saved["sha"]  # restored before the final fence
            return out

        with mock.patch.object(WorldStateArtifact, "_snapshot_problems", racing):
            with self.assertRaisesRegex(StaleWorldStateError, "do not match bound snapshot_input_sha256"):
                art.bind_detail_bank(snap)
        self.assertEqual(len(calls), 1)  # refused at the row digest, before the final header check
        art.meta["snapshot_input_sha256"] = saved["sha"]
        art.verify_bound_state()  # restored: the artifact itself is intact

    def test_save_writes_exactly_the_hashed_bytes(self):
        """P2-3: an equal-content writable replacement array is copied into immutable bytes before hashing, so a
        concurrent write between the pin check and np.savez cannot reach the published file."""
        X = np.random.default_rng(19).standard_normal((6, 16)).astype(np.float32)
        art = _synthetic_bound(_stub_snapshot(X), K=4, L=2)
        pin = art.bound_state_sha256
        writable = np.array(art.G, copy=True)
        art.G = writable  # equal content: still pinned, but mutable
        self.assertTrue(art.G.flags.writeable)
        real_digest = world_state._content_digest

        def racing_digest(meta, arrays):
            out = real_digest(meta, arrays)
            self.assertIsNotNone(world_state._backing_bytes(arrays["G"]))  # hashed a private immutable copy
            writable[0, 0] = np.float16(float(writable[0, 0]) + 1.0)  # lands after hashing, before np.savez
            return out

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "ws.npz"
            with mock.patch.object(world_state, "_content_digest", racing_digest):
                art.save(path)
            loaded = WorldStateArtifact.load(path)  # integrity intact: what was hashed is what was written
            self.assertEqual(loaded.bound_state_sha256, pin)

    def test_ram_admission_enforces_host_used_ceiling(self):
        GiB = 1024 ** 3
        X = np.random.default_rng(13).standard_normal((6, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        art = _synthetic_bound(snap, K=4, L=2)
        self.assertEqual(world_state._BANK_RAM_USED_CEILING_BYTES, 52 * GiB)
        # 128 GiB host, 51 GiB used, 77 GiB available: the reserve check alone passes, the ceiling must not
        with mock.patch.object(world_state, "_host_ram_bytes", lambda: (51 * GiB, 77 * GiB)):
            self.assertEqual(world_state._available_ram_bytes(), 77 * GiB)  # thin wrapper
            with self.assertRaisesRegex(MemoryError, "used-RAM ceiling"):
                world_state._admit_bank_ram(2 * GiB // (2 * 16 * 4), 16, 4, 4096, None)  # ~2 GiB projected
            self.assertEqual(world_state._admit_bank_ram(1024, 16, 4, 4096, None), 1024 * 16 * 2 * 4 + 1024 * 16 * 20)
            reads = []
            real_read = world_state._read_rows
            with mock.patch.dict(os.environ, {world_state._BANK_RAM_CEILING_ENV: str(51 * GiB)}), \
                    mock.patch.object(world_state, "_read_rows", lambda *a: reads.append(1) or real_read(*a)):
                with self.assertRaisesRegex(MemoryError, "used-RAM ceiling"):
                    art.bind_detail_bank(snap)  # env override lowers the ceiling below used + projected
            self.assertEqual(reads, [])
        with mock.patch.object(world_state, "_host_ram_bytes", mock.Mock(side_effect=OSError("no used"))):
            with self.assertRaisesRegex(MemoryError, "telemetry unavailable"):
                world_state._admit_bank_ram(6, 16, 4, 4096, None)

    def test_ram_ceiling_env_override_is_downward_only(self):
        GiB = 1024 ** 3
        env = world_state._BANK_RAM_CEILING_ENV
        with mock.patch.object(world_state, "_host_ram_bytes", lambda: (50 * GiB, 77 * GiB)):
            world_state._check_bank_ram_headroom(GiB, "default")  # 51 GiB <= 52 GiB hardcoded cap
            with self.assertRaisesRegex(MemoryError, "used-RAM ceiling"):
                world_state._check_bank_ram_headroom(3 * GiB, "default")  # 53 GiB > 52 GiB
            with mock.patch.dict(os.environ, {env: str(1024 * GiB)}):  # upward override is clamped
                with self.assertRaisesRegex(MemoryError, f"used-RAM ceiling {52 * GiB} "):
                    world_state._check_bank_ram_headroom(3 * GiB, "raised")
            with mock.patch.dict(os.environ, {env: str(50 * GiB + GiB // 2)}):  # downward override is respected
                with self.assertRaisesRegex(MemoryError, f"used-RAM ceiling {50 * GiB + GiB // 2} "):
                    world_state._check_bank_ram_headroom(GiB, "lowered")
            with mock.patch.dict(os.environ, {env: "52GiB"}):  # malformed override fails closed as MemoryError
                with self.assertRaisesRegex(MemoryError, "not an integer byte count"):
                    world_state._check_bank_ram_headroom(GiB, "malformed")
            with mock.patch.dict(os.environ, {env: ""}):  # set-but-empty is not "unset": fails closed
                with self.assertRaisesRegex(MemoryError, "not an integer byte count"):
                    world_state._check_bank_ram_headroom(GiB, "empty")

    def test_ram_recheck_fails_closed_mid_decode(self):
        GiB = 1024 ** 3
        X = np.random.default_rng(14).standard_normal((10, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        art = _synthetic_bound(snap, K=4, L=2)
        reads = []
        real_read = world_state._read_rows
        # admission sees 10 GiB used; once block 0 has been read, host RAM spikes to the 52 GiB ceiling
        with mock.patch.object(world_state, "_read_rows", lambda *a: reads.append(1) or real_read(*a)), \
                mock.patch.object(world_state, "_host_ram_bytes", lambda: (52 * GiB if reads else 10 * GiB, 10 * GiB)):
            with self.assertRaisesRegex(MemoryError, "used-RAM ceiling .*block at row 4"):
                art.bind_detail_bank(snap, block_rows=4)
        self.assertEqual(len(reads), 1)  # block 0 decoded, block 1 refused before any read
        with mock.patch.object(world_state, "_host_ram_bytes", lambda: (10 * GiB, 10 * GiB)):
            self.assertEqual(art.bind_detail_bank(snap, block_rows=4).n, 10)  # steady RAM: all 3 blocks pass

    def test_rollback_inside_final_snapshot_read_fails_bank_validation(self):
        """Pass-2 P1-1: withdraw + restore the old active_mask INSIDE bank.validate's final snapshot read; the pin is
        re-verified after that read, so validation fails closed."""
        X = np.random.default_rng(21).standard_normal((6, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        art = _synthetic_bound(snap, K=4, L=2)
        bank = art.bind_detail_bank(snap)
        real = WorldStateArtifact._snapshot_problems
        fired = []

        def racing(self_, s, **kw):
            out = real(self_, s, **kw)  # the snapshot read has completed
            if not fired:
                fired.append(1)
                old_mask = self_.active_mask
                self_.withdraw_units([0])
                self_.active_mask = old_mask
            return out

        with mock.patch.object(WorldStateArtifact, "_snapshot_problems", racing):
            with self.assertRaises(StaleWorldStateError):
                bank.validate(art, snapshot=snap)
        self.assertEqual(fired, [1])
        self.assertFalse(art.tombstoned_dirty)  # rolled back mask: only the moved pin exposes it

    def test_null_or_missing_seal_cannot_mint_a_forged_seal(self):
        """Pass-2/3 P1-2: compiled_content_sha256=None (or missing) under sealed_compile_v1 fails construction and
        snapshot-free load(); the downstream checks stay fail-closed and withdraw_units() never mints a seal."""
        X = np.random.default_rng(22).standard_normal((6, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        art = _synthetic_bound(snap, K=4, L=2)
        forged = (art.G + np.float16(0.5)).astype(np.float16)
        for bad in (None, "", "f" * 63, "F" * 64, "z" * 64, 0):
            with self.subTest(seal=bad), self.assertRaises(ValueError):  # StaleWorldStateError is a ValueError
                forgery = dataclasses.replace(art, G=forged, meta={**art.meta, world_state._SEAL_KEY: bad})
                forgery.withdraw_units([])
        with self.assertRaisesRegex(StaleWorldStateError, "seal"):  # the reviewer's exact repro dies at construction
            dataclasses.replace(art, G=forged, meta={**art.meta, world_state._SEAL_KEY: None})
        body = world_state._seal_body(art.meta)  # seal key missing
        for G in (art.G, forged):  # with genuine or forged content, construction (direct or replace) fails closed
            with self.subTest(forged=G is forged):
                with self.assertRaisesRegex(StaleWorldStateError, "custody seal"):
                    dataclasses.replace(art, G=G, meta=body)
                with self.assertRaisesRegex(StaleWorldStateError, "custody seal"):
                    WorldStateArtifact(**{k: getattr(art, k) for k in world_state._ARRAYS if k != "G"}, G=G, meta=body)
        with tempfile.TemporaryDirectory() as td:  # snapshot-free load() of a hand-written unsealed file fails too
            for G in (art.G, forged):
                arrays = {**{k: getattr(art, k) for k in world_state._ARRAYS}, "G": G}
                meta = {**body, "content_sha256": world_state._content_digest(body, arrays)}  # integrity hash valid
                path = Path(td) / f"unsealed-{G is forged}.npz"
                np.savez(path, meta_json=np.frombuffer(json.dumps(meta, sort_keys=True).encode(), np.uint8), **arrays)
                with self.subTest(forged=G is forged), self.assertRaises(ValueError) as ctx:
                    WorldStateArtifact.load(path)
                self.assertIsInstance(ctx.exception.__cause__, StaleWorldStateError)
                self.assertIn("custody seal", str(ctx.exception))
        # Defense in depth: an unsealed artifact that bypassed construction still fails every downstream check.
        with mock.patch.object(world_state, "_seal_problem", return_value=None):
            stripped = dataclasses.replace(art, G=forged, meta=body)
        checks = {"withdraw_units": lambda: stripped.withdraw_units([]),
                  "verify_bound_state": stripped.verify_bound_state,
                  "bind_detail_bank": lambda: stripped.bind_detail_bank(snap),
                  "validate_against_snapshot": lambda: stripped.validate_against_snapshot(snap),
                  "validate_custody_recipe": stripped.validate_custody_recipe}
        for name, check in checks.items():
            with self.subTest(check=name), self.assertRaisesRegex(StaleWorldStateError, "custody seal"):
                check()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "forged.npz"
            with self.assertRaisesRegex(StaleWorldStateError, "custody seal"):
                stripped.save(path)
            self.assertFalse(path.exists())
        self.assertNotIn(world_state._SEAL_KEY, stripped.meta)  # nothing minted
        self.assertTrue(stripped.active_mask.all())

    def test_concurrent_withdrawals_serialize_without_lost_retirement(self):
        """Pass-2 P1-3: two threads withdrawing different units both commit (no lost retirement). Each first entrant
        into _rows waits (bounded) for the other: unlocked, both would snapshot before either commits."""
        X = np.random.default_rng(23).standard_normal((6, 16)).astype(np.float32)
        snap = _stub_snapshot(X)
        art = _synthetic_bound(snap, K=4, L=2)
        real_rows = WorldStateArtifact._rows
        barrier, inside, peak = threading.Barrier(2), [0], [0]
        guard = threading.Lock()

        def racing_rows(table, unit_ids):
            with guard:
                inside[0] += 1
                peak[0] = max(peak[0], inside[0])
            try:
                barrier.wait(timeout=0.5)  # unlocked: both meet here with stale snapshots
            except threading.BrokenBarrierError:
                pass  # locked: the other thread cannot enter until this withdrawal commits
            out = real_rows(table, unit_ids)
            with guard:
                inside[0] -= 1
            return out

        results, errors = {}, []

        def run(u):
            try:
                results[u] = art.withdraw_units([u])
            except BaseException as e:  # noqa: BLE001 - surfaced by the assertion below
                errors.append(e)

        with mock.patch.object(WorldStateArtifact, "_rows", staticmethod(racing_rows)):
            threads = [threading.Thread(target=run, args=(u,)) for u in (1, 4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=30)
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertEqual(errors, [])
        self.assertEqual(results, {1: 1, 4: 1})
        self.assertEqual(peak[0], 1)  # the critical sections never overlapped
        self.assertEqual(art.retired_unit_ids.tolist(), [1, 4])
        self.assertEqual(art.verify_bound_state(), art.bound_state_sha256)
        WorldStateArtifact(**{k: getattr(art, k) for k in world_state._ARRAYS}, meta=art.meta)  # seal is valid

    def test_row_mutated_after_decode_fails_bank_extraction(self):
        """Pass-2 P1-4: an already-decoded snapshot row mutated while a later block is read passes the decode digest
        but fails the post-extraction verification pass: no bank is returned."""
        X = np.random.default_rng(24).standard_normal((6, 16)).astype(np.float32)
        snap = _stub_snapshot(X.copy())
        art = _synthetic_bound(snap, K=4, L=2)
        real_read = world_state._read_rows
        reads = []

        def racing_read(s, block, dtype):
            out = real_read(s, block, dtype)
            reads.append(len(block))
            if len(reads) == 2:  # block 1 of the decode: row 0 (block 0) was already decoded
                s._raw_x[0] += np.float32(1.0)
            return out

        with mock.patch.object(world_state, "_read_rows", racing_read):
            with self.assertRaisesRegex(StaleWorldStateError, "changed during detail-bank extraction"):
                art.bind_detail_bank(snap, block_rows=2)
        self.assertEqual(reads, [2, 2, 2] * 2)  # 3 decode blocks + 3 verify blocks, refused at the verify digest
        snap._raw_x[0] = X[0]  # exact restore: the same artifact binds cleanly
        art.bind_detail_bank(snap, block_rows=2).validate(art, snapshot=snap, verify_bytes=True)


if __name__ == "__main__":
    unittest.main()
