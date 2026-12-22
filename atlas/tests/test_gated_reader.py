"""CPU checks for the donor-reused gated latent reader on a tiny synthetic Qwen3ForCausalLM."""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import inspect
import json
import math
import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM, StaticCache

import atlas.gated_reader as GR
import atlas.world_state as WS
from atlas.gated_reader import (
    DonorCrossAttentionAdapter,
    GatedLatentReader,
    LatentMemoryInput,
    PreparedMemoryCache,
    capture_kv_inputs,
    default_attach_layers,
    extract_attached_prerope_kv,
    fit_wsp_bridge,
)
from atlas.world_state import BoundLatentBank, StaleWorldStateError, WorldStateArtifact, WorldStateCompiler

D_ATLAS, V, PROMPT, NEW = 32, 256, 10, 6


_MODULE_PATCHES: list = []


def setUpModule() -> None:
    """Detail-bank admission (every _custody() bind) reads fixed host-RAM telemetry, never the machine's real load
    (e.g. a workstation already at 52 GiB used), with no RAM env overrides."""
    _MODULE_PATCHES[:] = [mock.patch.object(WS, "_host_ram_bytes", lambda: (8 * 1024 ** 3, 64 * 1024 ** 3)),
                          mock.patch.dict(os.environ)]
    for p in _MODULE_PATCHES:
        p.start()
    for k in (WS._BANK_MAX_BYTES_ENV, WS._BANK_RAM_CEILING_ENV):
        os.environ.pop(k, None)


def tearDownModule() -> None:
    while _MODULE_PATCHES:
        _MODULE_PATCHES.pop().stop()


def _config() -> Qwen3Config:
    return Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=16, vocab_size=V, max_position_embeddings=128,
                       pad_token_id=0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False)


def _gen(model, ids, **kw):
    return model.generate(ids, max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False, pad_token_id=0, **kw)


def _maxdiff(a, b) -> float:
    return float((a - b).abs().max())


def _stub_snapshot(X: np.ndarray):
    ptr = lambda u: SimpleNamespace(source_id=f"s{u}", byte_start=u, byte_end=u + 1, sha256="0" * 64)
    return SimpleNamespace(epoch_id=1, data_version=1, encoder_id="stub-enc", dim=X.shape[1],
                           active_ids=set(range(len(X))), _pointer_at=ptr, _raw_x=X, _lock=threading.RLock())


def _custody(seed: int = 0, n: int = 6, K: int = 4):
    rng = np.random.default_rng(seed)
    snap = _stub_snapshot(rng.standard_normal((n, D_ATLAS)).astype(np.float32))
    ids = np.arange(n, dtype=np.int64)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        comp = WorldStateCompiler(dim=D_ATLAS, n_slots=K, link_budget=2, n_heads=1, slot_interact=False)
    with torch.no_grad():
        compiled = comp.compile(snap._raw_x[ids])
    art = WorldStateArtifact.bind(snap, compiled, ids, comp)
    return snap, art, art.bind_detail_bank(snap)


def _publish(snap, drop: int) -> None:
    """Publish a newer generation in place: data_version bump + one unit withdrawn."""
    snap.data_version += 1
    snap.active_ids = set(snap.active_ids) - {drop}


@contextlib.contextmanager
def _during_forward(model, after_calls: int, action):
    """Run `action` once, mid-request, after `after_calls` decoder-layer forwards."""
    calls = []

    def hook(*_a):
        calls.append(1)
        if len(calls) == after_calls:
            action()

    hs = [layer.register_forward_hook(hook) for layer in model.model.layers]
    try:
        yield calls
    finally:
        for h in hs:
            h.remove()


class _Recorder:
    def __init__(self) -> None:
        self.puts, self.ends = [], 0

    def put(self, value) -> None:
        self.puts.append(value.clone())

    def end(self) -> None:
        self.ends += 1


def _positional(fn, first, name: str, value) -> list:
    """Positional args [first, None, ..., value] placing `value` at `name`'s slot in fn's signature."""
    params = list(inspect.signature(fn).parameters)
    return [first] + [None] * (params.index(name) - 1) + [value]


def _exact_type(test: unittest.TestCase, exc_type, fn) -> None:
    with test.assertRaises(exc_type) as cm:
        fn()
    test.assertIs(type(cm.exception), exc_type)


class GatedReaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(0)
        cls.ref = Qwen3ForCausalLM(_config()).eval()
        cls.ref.generation_config.eos_token_id = None
        cls.ids = torch.randint(3, V, (2, PROMPT), generator=torch.Generator().manual_seed(1))
        g = torch.Generator().manual_seed(2)
        cls.M_A = LatentMemoryInput(global_slots=torch.randn(4, D_ATLAS, generator=g),
                                    witness_slots=torch.randn(3, D_ATLAS, generator=g))
        cls.M_B = LatentMemoryInput(global_slots=torch.randn(4, D_ATLAS, generator=g),
                                    witness_slots=torch.randn(3, D_ATLAS, generator=g))

    def _reader(self, gate: float = 0.0, donor: torch.nn.Module | None = None) -> GatedLatentReader:
        """`donor`: wrap this existing donor object (shared donor identity) instead of a fresh copy."""
        torch.manual_seed(5)
        r = GatedLatentReader(copy.deepcopy(self.ref) if donor is None else donor, d_atlas=D_ATLAS).eval()
        with torch.no_grad():
            for a in r.adapters.values():
                a.gate.fill_(gate)
        return r

    # ------------------------------------------------------------- structure
    def test_default_layers_and_freezing(self):
        self.assertEqual(default_attach_layers(28), (7, 11, 15, 19, 23))
        self.assertEqual(default_attach_layers(36), (11, 15, 19, 23, 27, 31))
        self.assertEqual(default_attach_layers(8), (2, 4, 6))
        r = self._reader()
        self.assertEqual(r.attach_layers, (2, 4, 6))
        self.assertTrue(all(not p.requires_grad for p in r.base_model.parameters()))
        self.assertTrue(all(p.requires_grad for p in r.trainable_parameters()))
        for a in r.adapters.values():
            self.assertTrue(torch.all(a.gate == 0) and torch.all(a.role_embed == 0))
        for bad in ((), (4, 2), (2, 2), (8,), (-1,)):
            with self.assertRaises(ValueError):
                GatedLatentReader(copy.deepcopy(self.ref), D_ATLAS, attach_layers=bad)

    # ------------------------------------------------------------- exact identity
    def _teacher_forced(self, model, full, **kw):
        out = model(input_ids=full[:, :PROMPT], use_cache=True, past_key_values=DynamicCache(), **kw)
        logits, past = [out.logits[:, -1]], out.past_key_values
        for t in range(PROMPT, full.shape[1]):
            out = model(input_ids=full[:, t:t + 1], past_key_values=past, use_cache=True, **kw)
            logits.append(out.logits[:, -1])
            past = out.past_key_values
        return torch.stack(logits, 1)

    def test_memory_none_bit_identical(self):
        r = self._reader(gate=1.5)  # nonzero gates: memory=None must still be the donor exactly
        with torch.no_grad():
            self.assertEqual(_maxdiff(r(input_ids=self.ids).logits, self.ref(input_ids=self.ids).logits), 0.0)
            g_ref = _gen(self.ref, self.ids)
            self.assertTrue(torch.equal(r.generate(self.ids, max_new_tokens=NEW, min_new_tokens=NEW,
                                                   do_sample=False, pad_token_id=0), g_ref))
            self.assertEqual(_maxdiff(self._teacher_forced(r, g_ref), self._teacher_forced(self.ref, g_ref)), 0.0)

    def test_zero_gate_with_memory_bit_identical_and_shortcut(self):
        r = self._reader(gate=0.0)
        with torch.no_grad(), mock.patch.object(DonorCrossAttentionAdapter, "attend") as attend, \
                mock.patch.object(DonorCrossAttentionAdapter, "project_memory_kv") as proj:
            self.assertEqual(_maxdiff(r(input_ids=self.ids, memory=self.M_A).logits,
                                      self.ref(input_ids=self.ids).logits), 0.0)
            self.assertTrue(torch.equal(_gen(r, self.ids, memory=self.M_A), _gen(self.ref, self.ids)))
        self.assertEqual((attend.call_count, proj.call_count), (0, 0))  # exact shortcut, nothing projected

    # ------------------------------------------------------------- nonzero gate
    def test_nonzero_gate_sensitivity_and_decode_parity(self):
        r = self._reader(gate=2.0)
        with torch.no_grad():
            base = self.ref(input_ids=self.ids).logits
            la, lb = r(input_ids=self.ids, memory=self.M_A).logits, r(input_ids=self.ids, memory=self.M_B).logits
            self.assertGreater(_maxdiff(la, base), 1e-2)
            self.assertGreater(_maxdiff(la, lb), 1e-2)
            ga, gb = _gen(r, self.ids, memory=self.M_A), _gen(r, self.ids, memory=self.M_B)
            self.assertFalse(torch.equal(ga, gb))
            self.assertFalse(torch.equal(ga, _gen(self.ref, self.ids)))
            # Teacher-forced DynamicCache decode with one PreparedMemoryCache == full recompute.
            cache = r.prepare_memory(self.M_A)
            self.assertIsInstance(cache, PreparedMemoryCache)
            self.assertEqual(sorted(cache.kv), list(r.attach_layers))
            H = r.base_model.config.num_attention_heads
            self.assertEqual(tuple(cache.kv[2][0].shape), (1, H, 7, 16))
            step = self._teacher_forced(r, ga, memory=cache)
            full = r(input_ids=ga, memory=cache).logits[:, PROMPT - 1:]
            self.assertLess(_maxdiff(step, full), 1e-5)
            # Batch-matched memory ([B, S, d]) equals broadcast memory row-for-row.
            Mb = LatentMemoryInput(global_slots=self.M_A.global_slots.expand(2, -1, -1).clone(),
                                   witness_slots=self.M_A.witness_slots.expand(2, -1, -1).clone())
            self.assertLess(_maxdiff(r(input_ids=self.ids, memory=Mb).logits, la), 1e-6)

    def test_interleaved_and_threaded_requests_do_not_leak(self):
        r = self._reader(gate=2.0)
        with torch.no_grad():
            want = {"A": r(input_ids=self.ids, memory=self.M_A).logits,
                    "B": r(input_ids=self.ids, memory=self.M_B).logits,
                    None: self.ref(input_ids=self.ids).logits}
            mems = {"A": r.prepare_memory(self.M_A), "B": r.prepare_memory(self.M_B), None: None}
            for k in ("A", None, "B", "A", None, "B", "B", None):
                self.assertEqual(_maxdiff(r(input_ids=self.ids, memory=mems[k]).logits, want[k]), 0.0, k)
            # Nested request inside an active memory scope sees only its own memory.
            with r.memory_scope(mems["A"]):
                self.assertEqual(_maxdiff(r(input_ids=self.ids, memory=None).logits, want[None]), 0.0)
                self.assertEqual(_maxdiff(r(input_ids=self.ids, memory=mems["B"]).logits, want["B"]), 0.0)
                self.assertEqual(_maxdiff(r.base_model(input_ids=self.ids).logits, want["A"]), 0.0)
            self.assertEqual(_maxdiff(r.base_model(input_ids=self.ids).logits, want[None]), 0.0)  # scope reset
        errors, results = [], {}

        def run(k):
            try:
                with torch.no_grad():
                    results[k] = [r(input_ids=self.ids, memory=mems[k]).logits for _ in range(3)]
            except Exception as e:  # surfaced below
                errors.append(e)

        threads = [threading.Thread(target=run, args=(k,)) for k in ("A", "B", None)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        for k, outs in results.items():
            for o in outs:
                self.assertLess(_maxdiff(o, want[k]), 1e-6, k)

    # ------------------------------------------------------------- autograd
    def _loss(self, r, mem):
        logits = r(input_ids=self.ids, memory=mem).logits
        return F.cross_entropy(logits[:, :-1].reshape(-1, V), self.ids[:, 1:].reshape(-1))

    def _leaf_memory(self):
        g = self.M_A.global_slots.clone().requires_grad_(True)
        w = self.M_A.witness_slots.clone().requires_grad_(True)
        return g, w, LatentMemoryInput(global_slots=g, witness_slots=w)

    def test_autograd_zero_gate_step0(self):
        r = self._reader(gate=0.0).train()
        g, w, mem = self._leaf_memory()
        self._loss(r, mem).backward()
        self.assertTrue(all(p.grad is None for p in r.base_model.parameters()))
        for a in r.adapters.values():
            self.assertTrue(torch.isfinite(a.gate.grad).all())
            self.assertGreater(float(a.gate.grad.abs().min()), 0.0)  # every head moves at step 1
            for p in (a.bridge.weight, a.bridge.bias, a.role_embed):
                self.assertEqual(float(p.grad.abs().max()), 0.0)  # tanh(0) = 0 blocks these at step 0
        self.assertEqual(float(g.grad.abs().max()), 0.0)
        self.assertEqual(float(w.grad.abs().max()), 0.0)

    def test_autograd_nonzero_gate_reaches_bridge_roles_and_memory(self):
        r = self._reader(gate=0.5).train()
        g, w, mem = self._leaf_memory()
        self._loss(r, mem).backward()
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in r.base_model.parameters()))
        for a in r.adapters.values():
            for p in (a.gate, a.bridge.weight, a.bridge.bias, a.role_embed):
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(float(p.grad.abs().max()), 0.0)
            self.assertGreater(float(a.role_embed.grad[0].abs().max()), 0.0)  # global role
            self.assertGreater(float(a.role_embed.grad[1].abs().max()), 0.0)  # witness role
        for t in (g, w):
            self.assertTrue(torch.isfinite(t.grad).all())
            self.assertGreater(float(t.grad.abs().max()), 0.0)

    def test_prepared_cache_refreshes_after_in_place_bridge_update(self):
        r = self._reader(gate=2.0)
        with torch.no_grad():
            cache = r.prepare_memory(self.M_A)
            before = r(input_ids=self.ids, memory=cache).logits
            r.adapters["4"].bridge.weight.mul_(3.0)  # like optimizer.step(): stale K/V must not be reused
            after = r(input_ids=self.ids, memory=cache).logits
            fresh = r(input_ids=self.ids, memory=self.M_A).logits
        self.assertGreater(_maxdiff(before, after), 1e-3)
        self.assertEqual(_maxdiff(after, fresh), 0.0)

    # ------------------------------------------------------------- WSP ridge bridge
    def test_fit_wsp_bridge_beats_scale_matched_random(self):
        r = self._reader()
        # Correlated pairs: D = rotated histogram of each sequence's (unmasked) tokens over a
        # 32-token sub-vocabulary, so D determines the bag of tokens but not their order.
        rng = np.random.default_rng(7)
        N, T, n_tok = 240, 16, 32
        vocab = rng.choice(np.arange(3, V), n_tok, replace=False)
        tok = np.stack([rng.choice(n_tok, T, p=p) for p in rng.dirichlet(np.full(n_tok, 0.2), N)])
        mask = np.ones((N, T), dtype=np.int64)
        mask[::5, -3:] = 0  # masked means must ignore padding positions
        hist = np.stack([np.bincount(tok[i][mask[i] == 1], minlength=n_tok) / mask[i].sum() for i in range(N)])
        Q, _ = np.linalg.qr(rng.standard_normal((n_tok, D_ATLAS)))
        D = torch.as_tensor(hist @ Q * np.sqrt(D_ATLAS), dtype=torch.float32)
        ids, mask = torch.as_tensor(vocab[tok], dtype=torch.long), torch.as_tensor(mask)
        tr, te = slice(0, 180), slice(180, N)
        diags = fit_wsp_bridge(r, D[tr], ids[tr], mask[tr], ridge_lambda=1e-2)
        self.assertEqual(sorted(diags), list(r.attach_layers))
        H_tr, H_te = capture_kv_inputs(r, ids[tr], mask[tr]), capture_kv_inputs(r, ids[te], mask[te])
        for l, d in diags.items():
            self.assertTrue(0.5 < d["train_r2"] <= 1.0, d)
            self.assertTrue(all(np.isfinite(v) for v in d.values()), d)
            bridge = r.adapters[str(l)].bridge
            with torch.no_grad():
                fit = bridge(D[te]).double()
                rnd = torch.randn(bridge.weight.shape, generator=torch.Generator().manual_seed(l)).double()
                raw = D[te].double() @ rnd.T
                rnd_pred = raw * (H_te[l].norm(dim=-1).mean() / raw.norm(dim=-1).mean())
            mse_fit = float(((fit - H_te[l]) ** 2).mean())
            mse_rnd = float(((rnd_pred - H_te[l]) ** 2).mean())
            mse_mean = float(((H_tr[l].mean(0) - H_te[l]) ** 2).mean())  # train-mean predictor
            self.assertLess(mse_fit, 0.35 * mse_rnd, (l, mse_fit, mse_rnd))
            self.assertLess(mse_fit, 0.75 * mse_mean, (l, mse_fit, mse_mean))  # uses D, not just the mean

    def test_random_bridge_preserves_fitted_mean_and_centered_scale(self):
        from atlas.benchmarks.eval_gated_reader_swap import install_random_bridge, restore_bridge

        reader = self._reader()
        rng = np.random.default_rng(123)
        D = torch.as_tensor(rng.normal(loc=0.7, scale=1.3, size=(48, D_ATLAS)), dtype=torch.float32)
        before = {}
        with torch.no_grad():
            for layer in reader.attach_layers:
                bridge = reader.adapters[str(layer)].bridge
                bridge.bias.copy_(torch.linspace(-0.4, 0.6, bridge.bias.numel()))
                predicted = bridge(D).double()
                before[layer] = (predicted.mean(0), (predicted - predicted.mean(0)).norm(dim=-1).mean(),
                                 bridge.weight.detach().clone(), bridge.bias.detach().clone())
            saved = install_random_bridge(reader, D, seed=712)
            for layer in reader.attach_layers:
                bridge = reader.adapters[str(layer)].bridge
                predicted = bridge(D).double()
                mean, centered_norm, _, _ = before[layer]
                self.assertTrue(torch.allclose(predicted.mean(0), mean, rtol=1e-6, atol=1e-6))
                self.assertTrue(torch.allclose((predicted - predicted.mean(0)).norm(dim=-1).mean(),
                                               centered_norm, rtol=1e-6, atol=1e-6))
            restore_bridge(reader, saved)
            for layer in reader.attach_layers:
                bridge = reader.adapters[str(layer)].bridge
                _, _, weight, bias = before[layer]
                self.assertTrue(torch.equal(bridge.weight, weight))
                self.assertTrue(torch.equal(bridge.bias, bias))

    # ------------------------------------------------------------- custody
    def test_from_world_state_extracts_G_and_D_norm_rows(self):
        snap, art, bank = _custody()
        mem = LatentMemoryInput.from_world_state(art, bank, witness_rows=[4, 1], snapshot=snap)
        np.testing.assert_array_equal(mem.global_slots.numpy(), art.G.astype(np.float32))
        np.testing.assert_array_equal(mem.witness_slots.numpy(), bank.D_norm[[4, 1]])
        with self.assertRaises(IndexError):
            LatentMemoryInput.from_world_state(art, bank, witness_rows=[6], snapshot=snap)
        with self.assertRaises(ValueError):
            LatentMemoryInput.from_world_state(art, None, witness_rows=[0])
        r = self._reader(gate=2.0)
        with torch.no_grad():
            self.assertGreater(_maxdiff(r(input_ids=self.ids, memory=mem).logits, self.ref(input_ids=self.ids).logits), 1e-3)

    def test_rejects_tombstoned_artifact(self):
        r = self._reader()  # zero gate: custody must hold even under the exact shortcut
        snap, art, bank = _custody()
        mem = LatentMemoryInput.from_world_state(art, bank, witness_rows=[0, 2], snapshot=snap)
        art.withdraw_units([2])
        self.assertTrue(art.tombstoned_dirty)
        with self.assertRaises(StaleWorldStateError):
            LatentMemoryInput.from_world_state(art, bank, witness_rows=[0], snapshot=snap)
        with self.assertRaises(StaleWorldStateError):
            LatentMemoryInput.from_world_state(art)
        with self.assertRaises(StaleWorldStateError), torch.no_grad():
            r.prepare_memory(mem)
        with self.assertRaises(StaleWorldStateError), torch.no_grad():
            r(input_ids=self.ids, memory=mem)

    def test_rejects_legacy_custody_recipe_without_snapshot(self):
        snap, art, _ = _custody()
        with tempfile.TemporaryDirectory() as d:
            for label, edit in (("missing", lambda m: m.pop("custody_recipe")),
                                ("mismatched", lambda m: m.__setitem__("custody_recipe", "legacy_v0"))):
                with self.subTest(label):
                    meta = copy.deepcopy(art.meta)
                    meta.pop("compiled_content_sha256")  # legacy files predate the seal
                    edit(meta)
                    legacy = dataclasses.replace(art, meta=meta)  # constructed (and pinned) with legacy meta
                    path = os.path.join(d, f"{label}.npz")
                    legacy.save(path)
                    loaded = WorldStateArtifact.load(path)  # inspection without a snapshot stays allowed
                    with self.assertRaisesRegex(StaleWorldStateError, "custody_recipe"):
                        WorldStateArtifact.load(path, snapshot=snap)
                    with self.assertRaisesRegex(StaleWorldStateError, "custody_recipe"):
                        LatentMemoryInput.from_world_state(loaded)
        # Recipe rewritten after extraction: the live custody check rejects it during inference (the in-place meta
        # edit is drift from the pin, which the live check verifies first).
        mem = LatentMemoryInput.from_world_state(art)
        art.meta["custody_recipe"] = "legacy_v0"
        r = self._reader(gate=2.0)
        with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"), torch.no_grad():
            r(input_ids=self.ids, memory=mem)

    def test_from_world_state_rejects_content_drift_from_pinned_bound_state(self):
        """A G rebound (or meta edited) after bind() hashes self-consistently, so only the pinned
        bound_state_sha256 catches it: extraction fails closed instead of reading the forged slots."""
        _, art, _ = _custody()
        live_G = art.G
        self.assertFalse(live_G.flags.writeable)
        with self.assertRaises(ValueError):
            live_G[0, 0] = 1.0  # frozen at bind(): in-place edits are impossible
        art.G = (live_G + np.float16(0.5)).astype(np.float16)
        with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
            LatentMemoryInput.from_world_state(art)
        with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):  # direct construction too
            LatentMemoryInput(global_slots=torch.from_numpy(art.G.astype(np.float32)), artifact=art)
        art.G = live_G
        art.meta["compiler_digest"] = "forged"
        with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
            LatentMemoryInput.from_world_state(art)

    def test_withdrawal_rollback_fails_live_custody_validator(self):
        """P1-1: the reviewer's counterexample (withdraw, then restore the old active_mask) and a full rollback
        (mask + meta, hashing back to the extraction digest) both fail the bank AND the memory custody validator."""
        snap, art, bank = _custody()
        mem = LatentMemoryInput.from_world_state(art, bank, witness_rows=[0, 2], snapshot=snap)
        check = mem.custody_validator()
        check()
        old_mask, old_meta = art.active_mask, copy.deepcopy(art.meta)
        art.withdraw_units([0])
        art.active_mask = old_mask
        self.assertFalse(art.tombstoned_dirty)
        for validate in (lambda: bank.validate(art, snapshot=snap), check):
            with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
                validate()
        art.meta = old_meta
        self.assertEqual(art.content_sha256(), mem._artifact_sha256)  # hashes back to the extraction digest
        for validate in (lambda: bank.validate(art, snapshot=snap), check):
            with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
                validate()

    def test_custody_fence_catches_rollback_inside_bank_validation(self):
        """A withdrawal rolled back (mask + meta) inside bank.validate's snapshot read hashes back to the extraction
        digest; the fence after it checks the current pin, so the live custody check still fails closed."""
        snap, art, bank = _custody()
        mem = LatentMemoryInput.from_world_state(art, bank, witness_rows=[0], snapshot=snap)
        check = mem.custody_validator()
        real = WorldStateArtifact.validate_against_snapshot
        fired = []

        def racing(self_, s):
            out = real(self_, s)
            if not fired:
                fired.append(1)
                mask, meta = self_.active_mask, copy.deepcopy(self_.meta)
                self_.withdraw_units([1])
                self_.active_mask, self_.meta = mask, meta  # rolled back: content == extraction digest again
            return out

        with mock.patch.object(WorldStateArtifact, "validate_against_snapshot", racing):
            with self.assertRaisesRegex(StaleWorldStateError, "bound_state_sha256"):
                check()
        self.assertEqual((fired, art.content_sha256()), ([1], mem._artifact_sha256))

    def test_rollback_inside_final_snapshot_read_fails_both_validators(self):
        """Pass-2 P1-1: withdraw + restore the old active_mask INSIDE the FINAL snapshot read (bank.validate's only read;
        the custody check's last art.validate_against_snapshot). Both re-verify the pin after it and fail closed."""
        for name, final_call in (("bank.validate", 1), ("custody_validator", 2)):
            with self.subTest(validator=name):
                snap, art, bank = _custody()  # fresh: a rolled-back artifact stays off-pin for good
                mem = LatentMemoryInput.from_world_state(art, bank, witness_rows=[0, 2], snapshot=snap)
                validate = (lambda: bank.validate(art, snapshot=snap)) if final_call == 1 else mem.custody_validator()
                real = WorldStateArtifact.validate_against_snapshot
                calls = []

                def racing(self_, s, _calls=calls, _final=final_call):
                    out = real(self_, s)  # the snapshot read has completed
                    _calls.append(1)
                    if len(_calls) == _final:
                        old_mask = self_.active_mask
                        self_.withdraw_units([0])
                        self_.active_mask = old_mask
                    return out

                with mock.patch.object(WorldStateArtifact, "validate_against_snapshot", racing):
                    with self.assertRaises(StaleWorldStateError):
                        validate()
                self.assertEqual(len(calls), final_call)  # the rollback fired in the final snapshot read
                self.assertFalse(art.tombstoned_dirty)

    def test_custody_memory_rejects_reassembled_artifact_and_unrelated_slots(self):
        """P1-2: replace() with a forged G fails its seal; direct LatentMemoryInput construction must carry the
        artifact's own G (and bank rows), never unrelated slots under a valid artifact's custody."""
        snap, art, bank = _custody()
        with self.assertRaisesRegex(StaleWorldStateError, "seal"):
            dataclasses.replace(art, G=(art.G + np.float16(0.5)).astype(np.float16))
        G = torch.from_numpy(art.G.astype(np.float32))
        LatentMemoryInput(global_slots=G.clone(), artifact=art)  # the artifact's own G is accepted
        LatentMemoryInput(global_slots=G.clone().unsqueeze(0).expand(2, -1, -1), artifact=art)  # batched copies too
        unrelated = (G + 1.0, torch.randn_like(G), G[:-1].clone(), G.to(torch.float64), G.clone().unsqueeze(0).repeat(2, 1, 1))
        unrelated[4][1, 0, 0] += 1.0  # one batch row differs
        for slots in unrelated:
            with self.assertRaisesRegex(StaleWorldStateError, "global_slots"):
                LatentMemoryInput(global_slots=slots, artifact=art)
        W = torch.from_numpy(bank.extract_rows([0, 2], art))
        with self.assertRaisesRegex(StaleWorldStateError, "witness"):  # witness slots need the bank + pinned rows
            LatentMemoryInput(global_slots=G.clone(), witness_slots=W, artifact=art)
        with self.assertRaisesRegex(StaleWorldStateError, "witness"):
            LatentMemoryInput(global_slots=G.clone(), witness_slots=W + 1.0, artifact=art, bank=bank,
                              _witness_rows=(0, 2))
        mem = LatentMemoryInput(global_slots=G.clone(), witness_slots=W.clone(), artifact=art, bank=bank,
                                _witness_rows=(0, 2))
        mem.custody_validator()()

    def test_rejects_extraction_time_aba_swap_of_G(self):
        """Legacy G + recipe swapped in right after the digest and restored before the post-extraction re-hash."""
        _, art, _ = _custody()
        real_sha, live_G, live_meta = art.content_sha256, art.G, art.meta
        legacy_G = (live_G + np.float16(0.5)).astype(np.float16)
        legacy_meta = {**live_meta, "custody_recipe": "legacy_v0"}
        calls = []

        def racing_sha(**kw):
            calls.append(1)
            if len(calls) > 1:  # restore the validated state before every later re-hash
                art.G, art.meta = live_G, live_meta
            out = real_sha(**kw)
            if len(calls) == 1:
                art.G, art.meta = legacy_G, legacy_meta
            return out

        with mock.patch.object(art, "content_sha256", side_effect=racing_sha):
            with self.assertRaisesRegex(StaleWorldStateError, "changed while extracting"):
                LatentMemoryInput.from_world_state(art)
        self.assertGreater(len(calls), 1)
        self.assertIs(art.G, live_G)
        LatentMemoryInput.from_world_state(art)  # the restored artifact itself still extracts cleanly

    def test_bank_dtype_reinterpretation_during_extraction_never_pins_wrong_W(self):
        """D_norm metadata flipped to int32 mid-extraction and restored before the post-extraction re-checks."""
        snap, art, bank = _custody()
        want = np.array(bank.D_norm[[4, 1]], copy=True)
        real_validate, real_sha, real_bank_sha = BoundLatentBank.validate, art.content_sha256, WS._compute_bank_sha256

        def flip():
            bank.D_norm.dtype = np.int32

        def restoring_sha(**kw):  # G_override marks the first post-extraction re-hash
            if "G_override" in kw:
                bank.D_norm.dtype = np.float32
            return real_sha(**kw)

        def flip_after_first_validate(self_, *a, **kw):
            real_validate(self_, *a, **kw)
            if not flip_after_first_validate.done:
                flip_after_first_validate.done = True
                flip()

        def flip_inside_bank_hash(*a):  # after every pre-extraction check has passed
            flip()
            return real_bank_sha(*a)

        try:
            # Flipped before extraction reads the bank: fails closed instead of pinning reinterpreted values.
            flip_after_first_validate.done = False
            with mock.patch.object(art, "content_sha256", side_effect=restoring_sha), \
                    mock.patch.object(BoundLatentBank, "validate", autospec=True,
                                      side_effect=flip_after_first_validate):
                with self.assertRaisesRegex(StaleWorldStateError, "dtypes"):
                    LatentMemoryInput.from_world_state(art, bank, witness_rows=[4, 1], snapshot=snap)
            bank.D_norm.dtype = np.float32
            # Flipped inside the bank hash and left flipped: extract_rows' post-copy validation fails closed.
            with mock.patch.object(art, "content_sha256", side_effect=restoring_sha), \
                    mock.patch.object(WS, "_compute_bank_sha256", side_effect=flip_inside_bank_hash):
                with self.assertRaisesRegex(StaleWorldStateError, "dtypes"):
                    LatentMemoryInput.from_world_state(art, bank, witness_rows=[4, 1], snapshot=snap)
            self.assertEqual(bank.D_norm.dtype, np.int32)  # the flip really landed mid-extraction
            bank.D_norm.dtype = np.float32

            def restore_then_validate(self_, *a, **kw):
                bank.D_norm.dtype = np.float32
                return real_validate(self_, *a, **kw)

            # Flipped inside the hash, restored before every later check: rows still come from the canonical
            # float32 bytes, never from the int32 reinterpretation live during the copy.
            with mock.patch.object(art, "content_sha256", side_effect=restoring_sha), \
                    mock.patch.object(WS, "_compute_bank_sha256", side_effect=flip_inside_bank_hash), \
                    mock.patch.object(BoundLatentBank, "validate", autospec=True, side_effect=restore_then_validate):
                mem = LatentMemoryInput.from_world_state(art, bank, witness_rows=[4, 1], snapshot=snap)
            np.testing.assert_array_equal(mem.witness_slots.numpy(), want)
        finally:
            bank.D_norm.dtype = np.float32
        mem.custody_validator()()

    def test_caller_witness_rows_mutation_during_extraction_cannot_drift(self):
        snap, art, bank = _custody()
        want = np.array(bank.D_norm[[4, 1]], copy=True)
        real_extract = BoundLatentBank.extract_rows
        for label, caller_rows in (("ndarray", np.array([4, 1], dtype=np.int64)),
                                   ("tensor", torch.tensor([4, 1], dtype=torch.int64))):
            with self.subTest(label):
                def racing_extract(self_, *a, **kw):
                    out = real_extract(self_, *a, **kw)
                    caller_rows[0], caller_rows[1] = 0, 2  # between extraction and the row tuple capture
                    return out

                with mock.patch.object(BoundLatentBank, "extract_rows", autospec=True, side_effect=racing_extract):
                    mem = LatentMemoryInput.from_world_state(art, bank, witness_rows=caller_rows, snapshot=snap)
                self.assertEqual(int(caller_rows[0]), 0)  # the race really happened
                self.assertEqual(mem._witness_rows, (4, 1))
                np.testing.assert_array_equal(mem.witness_slots.numpy(), want)
                mem.custody_validator()()

    def test_rejects_stale_pair_against_newer_snapshot(self):
        r = self._reader(gate=2.0)
        snap, old_art, old_bank = _custody()
        prepared = r.prepare_memory(LatentMemoryInput.from_world_state(old_art, old_bank, [1], snapshot=snap))
        _publish(snap, drop=3)
        old_bank.validate(old_art)  # self-consistent pair, but not for the new generation
        with self.assertRaises(StaleWorldStateError):
            LatentMemoryInput.from_world_state(old_art, old_bank, [1], snapshot=snap)
        with self.assertRaises(StaleWorldStateError), torch.no_grad():
            r(input_ids=self.ids, memory=prepared)
        with self.assertRaises(StaleWorldStateError):
            r.generate(self.ids, memory=prepared, max_new_tokens=2)

    def test_rejects_mid_request_withdrawal_and_publication(self):
        for gate in (0.0, 2.0):
            for mutate in ("withdraw", "publish"):
                for entry in ("forward", "generate"):
                    with self.subTest(gate=gate, mutate=mutate, entry=entry):
                        r = self._reader(gate=gate)
                        snap, art, bank = _custody()
                        prepared = r.prepare_memory(LatentMemoryInput.from_world_state(art, bank, [0, 5], snapshot=snap))
                        calls = []

                        def hook(*_a, _art=art, _snap=snap, _mutate=mutate):
                            calls.append(1)
                            if len(calls) == 2 * r.base_model.config.num_hidden_layers - 1:  # in flight
                                _art.withdraw_units([1]) if _mutate == "withdraw" else _publish(_snap, drop=1)

                        hs = [layer.register_forward_hook(hook) for layer in r.base_model.model.layers]
                        released = []
                        try:
                            with self.assertRaises(StaleWorldStateError), torch.no_grad():
                                if entry == "forward":
                                    released.append(r(input_ids=self.ids, memory=prepared))
                                    released.append(r(input_ids=self.ids, memory=prepared))
                                else:
                                    released.append(_gen(r, self.ids, memory=prepared))
                        finally:
                            for h in hs:
                                h.remove()
                        self.assertGreater(len(calls), 2 * r.base_model.config.num_hidden_layers - 2)
                        self.assertEqual(len(released), 1 if entry == "forward" else 0)  # 2nd never released
                        with torch.no_grad():  # reader left clean: memory=None still exact
                            self.assertEqual(_maxdiff(r(input_ids=self.ids).logits, self.ref(input_ids=self.ids).logits), 0.0)

    # ------------------------------------------------------------- slot integrity + custody fence
    def test_slot_mutation_after_extraction_fails_closed(self):
        mutators = {"neg": lambda t: t.neg_(), "nudge": lambda t: t.view(-1)[0].add_(1e-3)}
        # Rebinding the prepared cache's slot field (not in place) must fail closed too.
        r = self._reader(gate=2.0)
        snap, art, bank = _custody()
        for which in ("global_slots", "witness_slots"):
            prepared = r.prepare_memory(LatentMemoryInput.from_world_state(art, bank, [4, 1], snapshot=snap))
            setattr(prepared, which, -getattr(prepared, which))
            with self.subTest(rebind=which), self.assertRaises(StaleWorldStateError), torch.no_grad():
                r(input_ids=self.ids, memory=prepared)
        for which in ("global_slots", "witness_slots"):
            for name, mutate in mutators.items():
                for gate in (0.0, 2.0):
                    with self.subTest(which=which, mutate=name, gate=gate):
                        r = self._reader(gate=gate)
                        snap, art, bank = _custody()
                        mem = LatentMemoryInput.from_world_state(art, bank, witness_rows=[4, 1], snapshot=snap)
                        prepared = r.prepare_memory(mem)
                        with torch.no_grad():
                            r(input_ids=self.ids, memory=prepared)  # custody holds before the edit
                        mutate(getattr(prepared, which))  # batched view shares the extracted storage
                        with self.assertRaises(StaleWorldStateError), torch.no_grad():
                            r(input_ids=self.ids, memory=prepared)
                        with self.assertRaises(StaleWorldStateError):
                            r.prepare_memory(mem)
                        with self.assertRaises(StaleWorldStateError):
                            r.generate(self.ids, memory=mem, max_new_tokens=2)
                        fresh = LatentMemoryInput.from_world_state(art, bank, witness_rows=[4, 1], snapshot=snap)
                        mutate(getattr(fresh, which))
                        with self.assertRaises(StaleWorldStateError), torch.no_grad():
                            r(input_ids=self.ids, memory=fresh)

    def test_withdrawal_inside_final_bank_validation_fails_closed(self):
        real = BoundLatentBank.validate
        for race, with_snap in (("withdraw", False), ("withdraw", True), ("publish", True)):
            for entry in ("forward", "generate"):
                with self.subTest(race=race, with_snapshot=with_snap, entry=entry):
                    r = self._reader(gate=2.0)
                    snap, art, bank = _custody()
                    mem = LatentMemoryInput.from_world_state(art, bank, [0, 5], snapshot=snap if with_snap else None)
                    prepared = r.prepare_memory(mem)
                    calls, released = [], []

                    def racing(self_bank, artifact, *a, _snap=snap, _race=race, **kw):
                        real(self_bank, artifact, *a, **kw)  # bank-level checks pass ...
                        calls.append(1)
                        if len(calls) == 2:  # ... then the final check is raced (1 = entry check)
                            artifact.withdraw_units([1]) if _race == "withdraw" else _publish(_snap, drop=1)

                    with mock.patch.object(BoundLatentBank, "validate", racing), \
                            self.assertRaises(StaleWorldStateError), torch.no_grad():
                        if entry == "forward":
                            released.append(r(input_ids=self.ids, memory=prepared))
                        else:
                            released.append(_gen(r, self.ids, memory=prepared))
                    self.assertEqual((len(calls), released), (2, []))

    # ------------------------------------------------------------- streamer buffering
    def test_streamer_events_buffered_until_final_custody(self):
        r = self._reader(gate=2.0)
        snap, art, bank = _custody()
        mem = LatentMemoryInput.from_world_state(art, bank, [0, 5], snapshot=snap)
        plain = LatentMemoryInput(global_slots=mem.global_slots, witness_slots=mem.witness_slots)
        n_layers = r.base_model.config.num_hidden_layers
        # Positive control: after custody passes the caller sees exactly the unbuffered stream.
        rec_plain, rec_live, seen_mid = _Recorder(), _Recorder(), []
        out_plain = _gen(r, self.ids, memory=plain, streamer=rec_plain)
        with _during_forward(r.base_model, 2 * n_layers + 3, lambda: seen_mid.append(len(rec_live.puts))):
            out_live = _gen(r, self.ids, memory=mem, streamer=rec_live)
        self.assertTrue(torch.equal(out_plain, out_live))
        self.assertEqual(seen_mid, [0])  # nothing reached the caller while generation was in flight
        self.assertEqual((len(rec_live.puts), rec_live.ends), (1 + NEW, 1))
        self.assertEqual((len(rec_plain.puts), rec_plain.ends), (1 + NEW, 1))
        for a, b in zip(rec_plain.puts, rec_live.puts):
            self.assertTrue(torch.equal(a, b))
        # Mid-generate withdrawal: zero events leak to the caller's streamer.
        rec = _Recorder()
        prepared = r.prepare_memory(mem)
        with _during_forward(r.base_model, 2 * n_layers + 3, lambda: art.withdraw_units([1])), \
                self.assertRaises(StaleWorldStateError):
            _gen(r, self.ids, memory=prepared, streamer=rec)
        self.assertEqual((len(rec.puts), rec.ends), (0, 0))

    # ------------------------------------------------------------- KV-cache staging + binding
    def test_rejected_forward_rolls_back_past_key_values(self):
        r = self._reader(gate=2.0)
        n_layers = r.base_model.config.num_hidden_layers
        # Prefilled cache: a rejected decode step adds zero tokens and leaves every layer identical.
        snap, art, bank = _custody()
        prepared = r.prepare_memory(LatentMemoryInput.from_world_state(art, bank, [0, 5], snapshot=snap))
        cache = DynamicCache()
        with torch.no_grad():
            out = r(input_ids=self.ids, past_key_values=cache, use_cache=True, memory=prepared)
        self.assertEqual(cache.get_seq_length(), PROMPT)
        before = [(l.keys.clone(), l.values.clone()) for l in cache.layers]
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        with _during_forward(r.base_model, n_layers // 2, lambda: art.withdraw_units([1])), \
                self.assertRaises(StaleWorldStateError), torch.no_grad():
            r(input_ids=nxt, past_key_values=cache, use_cache=True, memory=prepared)
        self.assertEqual(cache.get_seq_length(), PROMPT)
        self.assertEqual(len(cache.layers), len(before))
        for layer, (k, v) in zip(cache.layers, before):
            self.assertTrue(torch.equal(layer.keys, k) and torch.equal(layer.values, v))
        # Empty cache: a rejected prefill leaves it exactly empty.
        snap, art, bank = _custody(seed=1)
        prepared = r.prepare_memory(LatentMemoryInput.from_world_state(art, bank, [2], snapshot=snap))
        empty = DynamicCache()
        with _during_forward(r.base_model, n_layers // 2, lambda: art.withdraw_units([0])), \
                self.assertRaises(StaleWorldStateError), torch.no_grad():
            r(input_ids=self.ids, past_key_values=empty, use_cache=True, memory=prepared)
        self.assertEqual((empty.get_seq_length(), len(empty.layers)), (0, 0))

    def test_latent_conditioned_cache_rejects_other_memory(self):
        r = self._reader(gate=2.0)
        nxt = self.ids[:, -1:]
        with torch.no_grad():
            cache = DynamicCache()
            r(input_ids=self.ids, past_key_values=cache, use_cache=True, memory=self.M_A)
            returned = r(input_ids=self.ids, use_cache=True, memory=self.M_A).past_key_values  # model-created
            step = lambda c, m: r(input_ids=nxt, past_key_values=c, use_cache=True, memory=m)
            for c in (cache, returned):
                _exact_type(self, ValueError, lambda c=c: step(c, None))
                _exact_type(self, ValueError, lambda c=c: step(c, self.M_B))
                _exact_type(self, ValueError, lambda c=c: r.generate(nxt, past_key_values=c, max_new_tokens=1))
            same = LatentMemoryInput(global_slots=self.M_A.global_slots.clone(),
                                     witness_slots=self.M_A.witness_slots.clone())
            step(cache, same)  # identical slot content: decode continues
            self.assertEqual(cache.get_seq_length(), PROMPT + 1)
            # Same slot tensors but no custody refs: stale custody, not a memory mismatch.
            snap, art, bank = _custody()
            mem = LatentMemoryInput.from_world_state(art, bank, [0, 5], snapshot=snap)
            live = DynamicCache()
            r(input_ids=self.ids, past_key_values=live, use_cache=True, memory=mem)
            stripped = LatentMemoryInput(global_slots=mem.global_slots, witness_slots=mem.witness_slots)
            _exact_type(self, StaleWorldStateError, lambda: step(live, stripped))
            _exact_type(self, ValueError, lambda: step(live, None))
            step(live, mem)
            self.assertEqual(live.get_seq_length(), PROMPT + 1)

    # ------------------------------------------------------------- K/V rebuild safety
    def test_prepared_cache_two_forward_backward_passes(self):
        r = self._reader(gate=0.5).train()
        g, w, mem = self._leaf_memory()
        cache = r.prepare_memory(mem)  # grad enabled: K/V are projected per request, never stored
        grads = []
        for _ in range(2):  # no optimizer step between the passes
            for t in (*r.trainable_parameters(), g, w):
                t.grad = None
            self._loss(r, cache).backward()
            grads.append([t.grad.clone() for t in (*r.trainable_parameters(), g, w)])
        self.assertEqual(cache.kv, {})
        for a, b in zip(*grads):
            self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
            self.assertLess(_maxdiff(a, b), 1e-6)
        self.assertGreater(max(float(t.abs().max()) for t in grads[1]), 0.0)

    def test_prepared_cache_reuse_under_autocast_exact(self):
        r = self._reader(gate=2.0)
        with torch.no_grad():
            fp32_cache = r.prepare_memory(self.M_A)
            want32 = r(input_ids=self.ids, memory=self.M_A).logits
            with torch.autocast("cpu", dtype=torch.bfloat16):
                want16 = r(input_ids=self.ids, memory=self.M_A).logits
                got16 = r(input_ids=self.ids, memory=fp32_cache).logits
                bf16_cache = r.prepare_memory(self.M_A)
                self.assertEqual(bf16_cache.kv[2][1].dtype, torch.bfloat16)  # V_mem (k_norm upcasts K)
            self.assertEqual(_maxdiff(got16, want16), 0.0)
            self.assertEqual(_maxdiff(r(input_ids=self.ids, memory=fp32_cache).logits, want32), 0.0)
            self.assertEqual(_maxdiff(r(input_ids=self.ids, memory=bf16_cache).logits, want32), 0.0)
            self.assertEqual(bf16_cache.kv[2][1].dtype, torch.float32)  # rebuilt, not reused stale

    def test_prepared_cache_inference_mode_tensors(self):
        r = self._reader(gate=2.0)
        with torch.no_grad():
            want = r(input_ids=self.ids, memory=self.M_A).logits
            want2 = r(input_ids=self.ids, memory=LatentMemoryInput(global_slots=self.M_A.global_slots * 2,
                                                                   witness_slots=self.M_A.witness_slots)).logits
        with torch.inference_mode():
            g, w = self.M_A.global_slots.clone(), self.M_A.witness_slots.clone()
            self.assertTrue(g.is_inference())
            cache = r.prepare_memory(LatentMemoryInput(global_slots=g, witness_slots=w))
            o1 = r(input_ids=self.ids, memory=cache).logits
            o2 = r(input_ids=self.ids, memory=cache).logits
            self.assertIsNotNone(r._fingerprint(cache))  # versioned private snapshot: K/V memoized
            with mock.patch.object(r, "_project", wraps=r._project) as proj:
                r(input_ids=self.ids, memory=LatentMemoryInput(global_slots=g, witness_slots=w))
            self.assertEqual(proj.call_count, 1)  # raw request: projected once, not again in memory_scope
            g.mul_(2)  # snapshot-at-prepare: the caller edit never reaches the prepared cache
            o3 = r(input_ids=self.ids, memory=cache).logits
            o5 = r(input_ids=self.ids, memory=r.prepare_memory(LatentMemoryInput(global_slots=g, witness_slots=w))).logits
        with torch.no_grad():
            o4 = r(input_ids=self.ids, memory=cache).logits
        for got, ref in ((o1, want), (o2, want), (o3, want), (o4, want), (o5, want2)):
            self.assertEqual(_maxdiff(got, ref), 0.0)

    # ------------------------------------------------------------- positional args, cache types, ABA
    def test_positional_past_key_values_bound_to_memory(self):
        r = self._reader(gate=2.0)
        nxt = self.ids[:, -1:]
        with torch.no_grad():
            cache = DynamicCache()
            r(input_ids=self.ids, past_key_values=cache, use_cache=True, memory=self.M_A)
            args = _positional(r.base_model.forward, nxt, "past_key_values", cache)
            _exact_type(self, ValueError, lambda: r(*args, use_cache=True))  # memory=None after latent prefill
            _exact_type(self, ValueError, lambda: r(*args, use_cache=True, memory=self.M_B))
            self.assertEqual(cache.get_seq_length(), PROMPT)
            r(*args, use_cache=True, memory=self.M_A)  # same memory: positional decode continues
            self.assertEqual(cache.get_seq_length(), PROMPT + 1)
            # The caller's call shape reaches base_model unchanged: keyword input_ids stays a keyword.
            seen: list[bool] = []
            h = r.base_model.register_forward_pre_hook(lambda m, a, kw: seen.append("input_ids" in kw),
                                                       with_kwargs=True)
            try:
                r(input_ids=self.ids)
                r(input_ids=self.ids, memory=self.M_A)
            finally:
                h.remove()
            self.assertEqual(seen, [True, True])

    def test_adapter_or_gate_update_invalidates_bound_kv_cache(self):
        """A8: K/V prefilled under one set of adapter/gate values is never continued under another, whatever
        the mutation path (including `.data` edits that bypass autograd version counters)."""
        nxt = self.ids[:, -1:]

        def set_gate(a, v):
            with torch.no_grad():
                a.gate.fill_(v)

        def swap_bridge(a, v):
            a.bridge.weight.data = a.bridge.weight.data + v

        mutations = {
            "no_grad_fill": lambda a: set_gate(a, 3.0),
            "data_fill": lambda a: a.gate.data.fill_(3.0),  # no _version bump
            "data_add_bridge": lambda a: a.bridge.weight.data.add_(1e-3),
            "data_swap_bridge": lambda a: swap_bridge(a, 1e-3),
            "load_state_dict": lambda a: a.load_state_dict({**a.state_dict(), "gate": torch.full_like(a.gate, 3.0)}),
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                r = self._reader(gate=2.0)
                with torch.no_grad():
                    cache = DynamicCache()
                    r(input_ids=self.ids, past_key_values=cache, use_cache=True, memory=self.M_A)
                    r(input_ids=nxt, past_key_values=cache, use_cache=True, memory=self.M_A)  # unchanged: continues
                    self.assertEqual(cache.get_seq_length(), PROMPT + 1)
                    mutate(r.adapters[str(r.attach_layers[-1])])
                    with self.assertRaisesRegex(ValueError, "adapter/gate parameter values"):
                        r(input_ids=nxt, past_key_values=cache, use_cache=True, memory=self.M_A)
                    self.assertEqual(cache.get_seq_length(), PROMPT + 1)  # rejected before any cache mutation
                    fresh = DynamicCache()  # a fresh prefill under the new values is accepted
                    r(input_ids=self.ids, past_key_values=fresh, use_cache=True, memory=self.M_A)
                    r(input_ids=nxt, past_key_values=fresh, use_cache=True, memory=self.M_A)
        # Restoring identical values restores the identical digest (content-addressed, not a counter).
        r = self._reader(gate=2.0)
        d0 = r._adapter_state_digest()
        a = r.adapters[str(r.attach_layers[0])]
        a.gate.data.fill_(5.0)
        self.assertNotEqual(r._adapter_state_digest(), d0)
        a.gate.data.fill_(2.0)
        self.assertEqual(r._adapter_state_digest(), d0)

    def test_data_edit_invalidates_prepared_kv_on_fresh_forward(self):
        """A8: a `.data` edit to a bridge weight (no autograd version bump) re-projects the SAME
        PreparedMemoryCache on the next fresh forward (past_key_values=None) instead of serving stale K/V."""
        r = self._reader(gate=2.0)  # non-zero gates: the zero-gate shortcut would hide the bridge weights
        with torch.no_grad():
            cache = r.prepare_memory(self.M_A)
            before = r(input_ids=self.ids, memory=cache).logits
            self.assertTrue(cache.kv)  # no-grad: K/V cached on the prepared memory
            kv0 = {l: tuple(t.clone() for t in kv) for l, kv in cache.kv.items()}
            for a in r.adapters.values():
                a.bridge.weight.data.add_(0.05)
            after = r(input_ids=self.ids, memory=cache).logits  # same cache, fresh forward
            fresh = r(input_ids=self.ids, memory=r.prepare_memory(self.M_A)).logits
        self.assertGreater(_maxdiff(after, before), 1e-4)
        self.assertLess(_maxdiff(after, fresh), 1e-6)
        self.assertTrue(any(not torch.equal(cache.kv[l][0], kv0[l][0]) for l in kv0))  # projection refreshed

    def test_run_scans_adapter_state_once_per_call(self):
        """#1069: a warm no-grad request scans the adapter state once (raw memory, prepared memory, and a callee
        cache produced despite use_cache=False), while `.data` edits between calls are still rejected."""
        r = self._reader(gate=2.0)  # non-zero gates: the zero-gate shortcut would skip the K/V path
        nxt = self.ids[:, -1:]
        with torch.no_grad():
            prepared = r.prepare_memory(self.M_A)
            cache = DynamicCache()
            r(input_ids=self.ids, past_key_values=cache, use_cache=True, memory=self.M_A)  # warm
            fake = SimpleNamespace(past_key_values=DynamicCache())
            run = lambda fn: r._run(fn, r.base_model.forward, (), {"input_ids": self.ids, "use_cache": False},
                                    prepared, False)
            calls = {  # name -> (call, expected scans): one per request, a nested request takes its own
                "raw": (lambda: r(input_ids=nxt, past_key_values=cache, use_cache=True, memory=self.M_A), 1),
                "prepared": (lambda: r(input_ids=self.ids, use_cache=True, memory=prepared), 1),
                "unexpected_new_past": (lambda: run(lambda **kw: fake), 1),
                "nested": (lambda: run(lambda **kw: r(input_ids=self.ids, use_cache=False, memory=prepared)), 2),
            }
            for name, (fn, n) in calls.items():
                with self.subTest(call=name), \
                        mock.patch.object(r, "_adapter_state_digest", wraps=r._adapter_state_digest) as dig:
                    fn()
                    self.assertEqual(dig.call_count, n)
            self.assertEqual(GR._kv_provenance(fake.past_key_values)[r._owner][2],
                             r._adapter_state_digest())  # fallback bound
            before = r(input_ids=self.ids, use_cache=False, memory=prepared).logits
            r.adapters[str(r.attach_layers[-1])].bridge.weight.data.add_(0.05)  # no autograd version bump
            with self.assertRaisesRegex(ValueError, "adapter/gate parameter values"):
                r(input_ids=nxt, past_key_values=cache, use_cache=True, memory=self.M_A)
            after = r(input_ids=self.ids, use_cache=False, memory=prepared).logits
            fresh = r(input_ids=self.ids, use_cache=False, memory=r.prepare_memory(self.M_A)).logits
        self.assertGreater(_maxdiff(before, after), 1e-4)
        self.assertLess(_maxdiff(after, fresh), 1e-6)

    def test_positional_streamer_buffered_and_dropped_on_withdrawal(self):
        r = self._reader(gate=2.0)
        snap, art, bank = _custody()
        mem = LatentMemoryInput.from_world_state(art, bank, [0, 5], snapshot=snap)
        n_layers = r.base_model.config.num_hidden_layers
        kw = dict(max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False, pad_token_id=0)
        pos = lambda s: _positional(r.base_model.generate, self.ids, "streamer", s)
        # Positive control: a positional streamer is buffered in flight, then replayed in full.
        ok, seen_mid = _Recorder(), []
        with _during_forward(r.base_model, 2 * n_layers + 3, lambda: seen_mid.append(len(ok.puts))):
            out = r.generate(*pos(ok), memory=mem, **kw)
        self.assertTrue(torch.equal(out, _gen(r, self.ids, memory=mem)))
        self.assertEqual(seen_mid, [0])
        self.assertEqual((len(ok.puts), ok.ends), (1 + NEW, 1))
        # Mid-generate withdrawal: zero events reach the positional streamer.
        rec = _Recorder()
        prepared = r.prepare_memory(mem)
        with _during_forward(r.base_model, 2 * n_layers + 3, lambda: art.withdraw_units([1])), \
                self.assertRaises(StaleWorldStateError):
            r.generate(*pos(rec), memory=prepared, **kw)
        self.assertEqual((len(rec.puts), rec.ends), (0, 0))

    def test_live_custody_rejects_non_dynamic_cache_before_running(self):
        class _InPlaceCache:  # minimal non-DynamicCache cache object
            def __init__(self) -> None:
                self.layers: list = []

        for gate in (0.0, 2.0):
            r = self._reader(gate=gate)
            snap, art, bank = _custody()
            mem = LatentMemoryInput.from_world_state(art, bank, [0, 5], snapshot=snap)
            calls_fwd = {
                "forward": lambda p: r(input_ids=self.ids, past_key_values=p, use_cache=True, memory=mem),
                "forward_positional": lambda p: r(*_positional(r.base_model.forward, self.ids, "past_key_values", p),
                                                  use_cache=True, memory=mem),
                "generate": lambda p: r.generate(self.ids, past_key_values=p, max_new_tokens=2, memory=mem),
            }
            for kind in ("static", "minimal"):
                for entry, fn in calls_fwd.items():
                    with self.subTest(gate=gate, kind=kind, entry=entry):
                        past = (StaticCache(config=r.base_model.config, max_cache_len=32) if kind == "static"
                                else _InPlaceCache())
                        with _during_forward(r.base_model, 0, lambda: None) as calls, torch.no_grad():
                            _exact_type(self, TypeError, lambda: fn(past))
                        self.assertEqual(calls, [])  # base model never ran: cache untouched
                        if kind == "static":
                            self.assertEqual(past.get_seq_length(), 0)
                        else:
                            self.assertEqual(past.layers, [])
            # A StaticCache already bound without custody still hits the type guard, not the binding check.
            bound = StaticCache(config=r.base_model.config, max_cache_len=32)
            with torch.no_grad():
                r(input_ids=self.ids, past_key_values=bound, use_cache=True, memory=self.M_A)
                _exact_type(self, TypeError, lambda: calls_fwd["forward"](bound))
            self.assertEqual(bound.get_seq_length(), PROMPT)

    def test_aba_edit_and_revert_around_projection_cannot_change_logits(self):
        r = self._reader(gate=2.0)
        snap, art, bank = _custody()
        with torch.no_grad():
            want = r(input_ids=self.ids,
                     memory=LatentMemoryInput.from_world_state(art, bank, [4, 1], snapshot=snap)).logits
        real = DonorCrossAttentionAdapter.project_memory_kv
        for which in ("global_slots", "witness_slots"):
            with self.subTest(which=which):
                mem = LatentMemoryInput.from_world_state(art, bank, [4, 1], snapshot=snap)
                src, seen = getattr(mem, which), []

                def aba(adapter, attn, Mg, Mw, _src=src, _seen=seen):
                    _seen.append((Mg, Mw))
                    _src.neg_()  # edit the caller-held tensor ...
                    try:
                        return real(adapter, attn, Mg, Mw)
                    finally:
                        _src.neg_()  # ... and revert before the final custody check

                with mock.patch.object(DonorCrossAttentionAdapter, "project_memory_kv", aba), torch.no_grad():
                    got = r(input_ids=self.ids, memory=mem).logits
                # prepare + a version-bump-triggered rebuild in the scope: both from verified clones
                self.assertTrue(len(seen) >= len(r.attach_layers) and len(seen) % len(r.attach_layers) == 0)
                ptr = src.untyped_storage().data_ptr()
                for Mg, Mw in seen:  # projection only ever saw private clones
                    self.assertTrue(all(t.untyped_storage().data_ptr() != ptr for t in (Mg, Mw)))
                self.assertEqual(_maxdiff(got, want), 0.0)

    def test_fit_wsp_bridge_never_runs_lm_head(self):
        r = self._reader()
        g = torch.Generator().manual_seed(11)
        ids, D = torch.randint(3, V, (6, 8), generator=g), torch.randn(6, D_ATLAS, generator=g)
        calls = []
        h = r.base_model.lm_head.register_forward_hook(lambda *_a: calls.append(1))
        try:
            diags = fit_wsp_bridge(r, D, ids)
            H = capture_kv_inputs(r, ids)
            self.assertEqual(calls, [])
            with torch.no_grad():
                r(input_ids=ids)  # positive control: the hook does fire on a full LM forward
            self.assertEqual(calls, [1])
        finally:
            h.remove()
        self.assertEqual(sorted(diags), list(r.attach_layers))
        for l in r.attach_layers:
            self.assertEqual((H[l].dtype, H[l].device.type, tuple(H[l].shape)), (torch.float64, "cpu", (6, 64)))

    # ------------------------------------------------------------- null slot
    def _null_reader(self, gate: float = 2.0, null: float = 0.0) -> GatedLatentReader:
        torch.manual_seed(5)
        r = GatedLatentReader(copy.deepcopy(self.ref), d_atlas=D_ATLAS, use_null_slot=True).eval()
        with torch.no_grad():
            for a in r.adapters.values():
                a.gate.fill_(gate)
                a.null_logit.fill_(null)
        return r

    def test_null_slot_contract(self):
        self.assertTrue(all(a.null_logit is None and not a.use_null_slot for a in self._reader().adapters.values()))
        r = self._null_reader(gate=2.0)
        a, attn = r.adapters["4"], r.base_model.model.layers[4].self_attn
        self.assertEqual(tuple(a.null_logit.shape), (r.base_model.config.num_attention_heads,))
        x = torch.randn(2, 5, 64, generator=torch.Generator().manual_seed(3))
        with torch.no_grad():
            K, Vm = a.project_memory_kv(attn, self.M_A.global_slots, self.M_A.witness_slots)
            open_delta = a.attend(attn, x, K, Vm)
            self.assertGreater(float(open_delta.abs().max()), 1e-3)
            a.null_logit.fill_(50.0)  # |q.k| * scale <= sqrt(head_dim) = 4 after q_norm/k_norm, so p_mem ~ e^-46
            self.assertLess(float(a.attend(attn, x, K, Vm).abs().max()), 1e-6)
            a.null_logit.fill_(float("-inf"))  # sink weight exactly 0: equals the SDPA path
            with_null = a.attend(attn, x, K, Vm)
            a.use_null_slot = False
            sdpa = a.attend(attn, x, K, Vm)
            a.use_null_slot = True
            self.assertLess(_maxdiff(with_null, sdpa), 1e-5)
            base = self.ref(input_ids=self.ids).logits
            self.assertEqual(_maxdiff(r(input_ids=self.ids).logits, base), 0.0)  # memory=None exact
        r0 = self._null_reader(gate=0.0, null=1.0)
        with torch.no_grad():
            self.assertEqual(_maxdiff(r0(input_ids=self.ids, memory=self.M_A).logits, base), 0.0)
        r0.train()  # grad path (no shortcut): tanh(0) = 0 keeps the donor exact
        self.assertEqual(_maxdiff(r0(input_ids=self.ids, memory=self.M_A).logits.detach(), base), 0.0)

    def test_null_slot_neg_inf_matches_sdpa_fp32_and_bf16(self):
        r = self._null_reader(gate=2.0)
        for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 1e-4)):
            a = copy.deepcopy(r.adapters["4"]).to(dtype)
            attn = copy.deepcopy(r.base_model.model.layers[4].self_attn).to(dtype)
            with torch.no_grad():
                a.null_logit.fill_(float("-inf"))
                K, Vm = a.project_memory_kv(attn, self.M_A.global_slots, self.M_A.witness_slots)
                for seed in range(8):
                    with self.subTest(dtype=str(dtype), seed=seed):
                        x = torch.randn(2, 5, 64, generator=torch.Generator().manual_seed(seed)).to(dtype)
                        a.use_null_slot = True
                        with_null = a.attend(attn, x, K, Vm)
                        a.use_null_slot = False
                        sdpa = a.attend(attn, x, K, Vm)
                        self.assertEqual(with_null.dtype, dtype)
                        self.assertGreater(float(sdpa.abs().max()), 1e-3)
                        self.assertLess(_maxdiff(with_null.float(), sdpa.float()), tol)
            a.use_null_slot = True

    # ------------------------------------------------------------- native pre-RoPE KV
    def _mem_ids(self, seed: int, B: int = 1, T: int = 9):
        return torch.randint(3, V, (B, T), generator=torch.Generator().manual_seed(seed))

    def _native(self, r, seed: int, keep: int | None = None):
        kv, _ = extract_attached_prerope_kv(r, self._mem_ids(seed), keep_slots=keep)
        return kv

    def test_extract_prerope_kv_exact_parity_and_padding(self):
        r = self._reader()
        ids = self._mem_ids(20, B=2, T=9)
        mask = torch.ones_like(ids)
        mask[1, -3:] = 0
        calls = []
        h = r.base_model.lm_head.register_forward_hook(lambda *_a: calls.append(1))
        try:
            pos = [0, 2, 5]
            kv, sel = extract_attached_prerope_kv(r, ids, mask, pinned_positions=pos)
            single, sel1 = extract_attached_prerope_kv(r, ids[1], mask[1], keep_slots=None)
            topk, selk = extract_attached_prerope_kv(r, ids[1], mask[1], keep_slots=4, sink_tokens=1)
        finally:
            h.remove()
        self.assertEqual(calls, [])  # lm_head never invoked
        self.assertEqual(sel.tolist(), [pos, pos])
        self.assertEqual(sel1.tolist(), [list(range(6))])  # padding excluded
        self.assertEqual(selk.shape, (1, 4))
        self.assertEqual(int(selk[0, 0]), 0)  # sink kept
        self.assertTrue(bool((selk[0, 1:] > selk[0, :-1]).all()) and int(selk.max()) < 6)
        hkv, hd = r.base_model.config.num_key_value_heads, 16

        @torch.no_grad()
        def manual(x_ids, x_mask):  # k_norm(k_proj(input_layernorm(x))) and v_proj(input_layernorm(x))
            hs = r.base_model.model(input_ids=x_ids, attention_mask=x_mask, output_hidden_states=True).hidden_states
            out = {}
            for l in r.attach_layers:
                layer = r.base_model.model.layers[l]
                attn, (b, t) = layer.self_attn, x_ids.shape
                x = layer.input_layernorm(hs[l])  # hidden_states[l] is layer l's input
                out[l] = (attn.k_norm(attn.k_proj(x).view(b, t, -1, hd)).transpose(1, 2),
                          attn.v_proj(x).view(b, t, -1, hd).transpose(1, 2))
            return out

        ref2, ref1 = manual(ids, mask), manual(ids[1:], mask[1:])
        for l in r.attach_layers:
            self.assertEqual(tuple(kv[l][0].shape), (2, hkv, 3, hd))
            self.assertEqual(_maxdiff(kv[l][0], ref2[l][0][:, :, pos]), 0.0)
            self.assertEqual(_maxdiff(kv[l][1], ref2[l][1][:, :, pos]), 0.0)
            self.assertEqual(_maxdiff(single[l][0], ref1[l][0][:, :, :6]), 0.0)
            self.assertEqual(_maxdiff(topk[l][1], ref1[l][1][:, :, selk[0]]), 0.0)
        with self.assertRaises(ValueError):
            extract_attached_prerope_kv(r, ids, mask, pinned_positions=[0, 7])  # row 1 pads position 7
        with self.assertRaises(ValueError):
            extract_attached_prerope_kv(r, ids, mask, keep_slots=None)  # unequal valid counts

    def test_pinned_positions_identical_across_sequences(self):
        r = self._reader()
        ids = torch.cat([self._mem_ids(30), self._mem_ids(31)])
        kv, sel = extract_attached_prerope_kv(r, ids, pinned_positions=torch.tensor([7, 1, 3, 3]))
        self.assertEqual(sel.tolist(), [[1, 3, 7], [1, 3, 7]])
        k = kv[r.attach_layers[0]][0]
        self.assertGreater(_maxdiff(k[0], k[1]), 1e-3)  # same positions, different content

    def test_extract_unmasked_passes_no_mask_and_matches_explicit_ones(self):
        r = self._reader()
        ids = self._mem_ids(40, B=2, T=9)
        trunk, seen = r.base_model.model, []
        real_fwd = trunk.forward

        def spy(*a, **kw):
            seen.append(kw.get("attention_mask", "absent"))
            return real_fwd(*a, **kw)

        cases = (dict(keep_slots=4, sink_tokens=1), dict(pinned_positions=[0, 4, 8]),
                 dict(keep_slots=None, with_prefix_len=True), dict(keep_slots=16))
        with mock.patch.object(trunk, "forward", spy):
            for kw in cases:
                with self.subTest(**{k: str(v) for k, v in kw.items()}):
                    got = extract_attached_prerope_kv(r, ids, **kw)
                    self.assertIsNone(seen[-1])  # unmasked: the trunk sees no mask tensor at all
                    want = extract_attached_prerope_kv(r, ids, torch.ones_like(ids), **kw)
                    self.assertIsNotNone(seen[-1])
                    self.assertEqual([x for x in got[1:] if not torch.is_tensor(x)],
                                     [x for x in want[1:] if not torch.is_tensor(x)])  # prefix_len
                    self.assertTrue(torch.equal(got[-1], want[-1]))  # positions
                    for l in r.attach_layers:
                        for a, b in zip(got[0][l], want[0][l]):
                            self.assertLess(_maxdiff(a, b), 1e-6)
        with self.assertRaisesRegex(ValueError, "non-pad"):
            extract_attached_prerope_kv(r, ids[:, :0])  # T == 0 rejected from the shape alone

    def test_native_kv_standalone_and_combined(self):
        r0, r2 = self._reader(gate=0.0), self._reader(gate=2.0)
        kvA, kvB = self._native(r2, 40), self._native(r2, 41, keep=5)
        mems = {
            "native": (LatentMemoryInput(native_kv=kvA), LatentMemoryInput(native_kv=kvB)),
            "combined": (LatentMemoryInput(global_slots=self.M_A.global_slots, native_kv=kvA),
                         LatentMemoryInput(global_slots=self.M_A.global_slots, native_kv=kvB)),
        }
        with torch.no_grad():
            base = self.ref(input_ids=self.ids).logits
            bridged_only = r2(input_ids=self.ids, memory=LatentMemoryInput(global_slots=self.M_A.global_slots)).logits
            self.assertEqual(_maxdiff(r2(input_ids=self.ids).logits, base), 0.0)
            for name, (mA, mB) in mems.items():
                with self.subTest(name=name):
                    self.assertEqual(_maxdiff(r0(input_ids=self.ids, memory=mA).logits, base), 0.0)
                    la, lb = r2(input_ids=self.ids, memory=mA).logits, r2(input_ids=self.ids, memory=mB).logits
                    self.assertGreater(_maxdiff(la, base), 1e-3)
                    self.assertGreater(_maxdiff(la, lb), 1e-3)  # only native_kv differs
                    cache = r2.prepare_memory(mA)
                    S = (4 if name == "combined" else 0) + 9
                    self.assertEqual(tuple(cache.kv[2][0].shape), (1, 4, S, 16))
                    ga = _gen(r2, self.ids, memory=cache)
                    step = self._teacher_forced(r2, ga, memory=cache)
                    full = r2(input_ids=ga, memory=cache).logits[:, PROMPT - 1:]
                    self.assertLess(_maxdiff(step, full), 1e-5)
            self.assertGreater(_maxdiff(r2(input_ids=self.ids, memory=mems["combined"][0]).logits, bridged_only), 1e-3)
        with mock.patch.object(DonorCrossAttentionAdapter, "project_memory_kv") as proj, torch.no_grad():
            r2(input_ids=self.ids, memory=mems["native"][0])
        self.assertEqual(proj.call_count, 0)  # standalone native_kv bypasses the bridge
        k, v = kvA[2]
        for bad in ({3: (k, v)}, {2: (k[:, :1], v[:, :1])}, {2: (k[..., :8], v[..., :8])}):
            with self.assertRaises(ValueError):
                r2.prepare_memory(LatentMemoryInput(native_kv=bad))
        for bad in ({2: (k, v[:, :, :2])}, {2: (k * float("nan"), v)}, {}):
            with self.assertRaises(ValueError):
                LatentMemoryInput(native_kv=bad)

    def test_native_kv_autograd_reaches_gate_null_and_kv(self):
        r = self._null_reader(gate=0.5, null=0.3).train()
        kv = {l: (k.clone().requires_grad_(True), v.clone().requires_grad_(True))
              for l, (k, v) in self._native(r, 50).items()}
        g = self.M_A.global_slots.clone().requires_grad_(True)
        self._loss(r, LatentMemoryInput(global_slots=g, native_kv=kv)).backward()
        self.assertTrue(all(p.grad is None for p in r.base_model.parameters()))
        for a in r.adapters.values():
            for p in (a.gate, a.null_logit, a.bridge.weight):
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(float(p.grad.abs().max()), 0.0)
        for t in (g, *[t for pair in kv.values() for t in pair]):
            self.assertTrue(torch.isfinite(t.grad).all())
            self.assertGreater(float(t.grad.abs().max()), 0.0)

    def test_native_kv_swap_rejects_dynamic_cache_and_refreshes(self):
        r = self._reader(gate=2.0)
        kvA, kvB = self._native(r, 60), self._native(r, 61)
        nxt = self.ids[:, -1:]
        step = lambda c, m: r(input_ids=nxt, past_key_values=c, use_cache=True, memory=m)
        with torch.no_grad():
            for G in (None, self.M_A.global_slots):  # native-only and combined: only native_kv swaps
                with self.subTest(with_global=G is not None):
                    cache = DynamicCache()
                    r(input_ids=self.ids, past_key_values=cache, use_cache=True,
                      memory=LatentMemoryInput(global_slots=G, native_kv=kvA))
                    _exact_type(self, ValueError, lambda: step(cache, LatentMemoryInput(global_slots=G, native_kv=kvB)))
                    _exact_type(self, ValueError, lambda: step(cache, None))
                    self.assertEqual(cache.get_seq_length(), PROMPT)
                    same = {l: (k.clone(), v.clone()) for l, (k, v) in kvA.items()}
                    step(cache, LatentMemoryInput(global_slots=G, native_kv=same))  # identical content continues
                    self.assertEqual(cache.get_seq_length(), PROMPT + 1)
            # #1064 snapshot-at-prepare: caller edits after an unpinned no-grad prepare_memory, in place or via
            # `.data` (no version bump), never reach its K/V or memory digest; re-preparing picks them up.
            own, G = {l: (k.clone(), v.clone()) for l, (k, v) in kvA.items()}, self.M_A.global_slots.clone()
            prepared = r.prepare_memory(LatentMemoryInput(global_slots=G, native_kv=own))
            before, digest = r(input_ids=self.ids, memory=prepared).logits, prepared._memory_digest()
            own[4][1].mul_(3.0)
            own[2][0].data.mul_(2.0)
            G.data.copy_(-G)
            after = r(input_ids=self.ids, memory=prepared).logits
            fresh = r(input_ids=self.ids, memory=LatentMemoryInput(global_slots=G, native_kv=own)).logits
            again = r(input_ids=self.ids, memory=r.prepare_memory(LatentMemoryInput(global_slots=G, native_kv=own)))
        self.assertEqual((_maxdiff(before, after), prepared._memory_digest()), (0.0, digest))
        self.assertGreater(_maxdiff(before, fresh), 1e-3)
        self.assertEqual(_maxdiff(again.logits, fresh), 0.0)
        # A cache prepared under grad keeps the live leaves and is never K/V-memoized when served under no-grad.
        G2 = self.M_A.global_slots.clone()
        live = r.prepare_memory(LatentMemoryInput(global_slots=G2, native_kv=kvA))
        with torch.no_grad():
            self.assertTrue(live._prepared_under_grad and r._fingerprint(live) is None)
            kvc = DynamicCache()
            r(input_ids=self.ids, past_key_values=kvc, use_cache=True, memory=live)  # binds the pre-edit digest
            G2.data.copy_(-G2)  # no version bump: a memoized projection or memory digest would be stale
            with self.assertRaisesRegex(ValueError, "different latent memory"):
                step(kvc, live)  # the live-leaf digest is re-hashed: continuation fails closed
            self.assertEqual(kvc.get_seq_length(), PROMPT)
            got = r(input_ids=self.ids, memory=live).logits
            want = r(input_ids=self.ids, memory=LatentMemoryInput(global_slots=G2, native_kv=kvA)).logits
        self.assertEqual(_maxdiff(got, want), 0.0)

    def test_native_kv_under_live_custody(self):
        r = self._reader(gate=2.0)
        snap, art, bank = _custody()
        kv = {l: (k.clone(), v.clone()) for l, (k, v) in self._native(r, 70).items()}
        mem = LatentMemoryInput.from_world_state(art, bank, [4, 1], snapshot=snap, native_kv=kv)
        plain = LatentMemoryInput.from_world_state(art, bank, [4, 1], snapshot=snap)
        self.assertNotEqual(mem._slots_sha256, plain._slots_sha256)
        with torch.no_grad():
            ok = r(input_ids=self.ids, memory=mem).logits
            self.assertGreater(_maxdiff(ok, r(input_ids=self.ids, memory=plain).logits), 1e-3)
        kv[6][0].view(-1)[0].add_(1e-3)
        with self.assertRaises(StaleWorldStateError), torch.no_grad():
            r(input_ids=self.ids, memory=mem)

    def test_fp64_native_kv_original_dtype_digest_fails_closed(self):
        r = self._reader(gate=2.0)
        kv64 = {l: (k.double(), v.double()) for l, (k, v) in self._native(r, 80).items()}
        near = {l: (k.clone(), v.clone()) for l, (k, v) in kv64.items()}
        k0 = near[6][0].view(-1)
        k0[0] += abs(float(k0[0])) * 1e-12 + 1e-30  # distinct in FP64, identical after FP32 rounding
        self.assertFalse(torch.equal(near[6][0], kv64[6][0]))
        self.assertTrue(torch.equal(near[6][0].float(), kv64[6][0].float()))
        dig = lambda kv: GR._slots_digest(None, None, None, None, kv)
        self.assertNotEqual(dig(kv64), dig(near))
        cast_dig = lambda kv: dig({l: (k.float(), v.float()) for l, (k, v) in kv.items()})
        self.assertEqual(cast_dig(kv64), cast_dig(near))  # the collision an FP32-cast hash would have
        with torch.no_grad():
            cache = DynamicCache()
            r(input_ids=self.ids, past_key_values=cache, use_cache=True, memory=LatentMemoryInput(native_kv=kv64))
            _exact_type(self, ValueError, lambda: r(input_ids=self.ids[:, -1:], past_key_values=cache, use_cache=True,
                                                    memory=LatentMemoryInput(native_kv=near)))
            self.assertEqual(cache.get_seq_length(), PROMPT)
        snap, art, bank = _custody()
        own = {l: (k.clone(), v.clone()) for l, (k, v) in kv64.items()}
        mem = LatentMemoryInput.from_world_state(art, bank, [4, 1], snapshot=snap, native_kv=own)
        with torch.no_grad():
            r(input_ids=self.ids, memory=mem)
        own[6][0].copy_(near[6][0])  # in-place edit invisible to an FP32-cast hash
        with self.assertRaises(StaleWorldStateError), torch.no_grad():
            r(input_ids=self.ids, memory=mem)

    def test_cache_disabled_forward_skips_memory_digest(self):
        r = self._reader(gate=2.0)
        mem = LatentMemoryInput(native_kv=self._native(r, 90))
        real = PreparedMemoryCache._memory_digest
        with mock.patch.object(PreparedMemoryCache, "_memory_digest", autospec=True, side_effect=real) as md, \
                mock.patch.object(GR, "_slots_digest", wraps=GR._slots_digest) as sd, torch.no_grad():
            r(input_ids=self.ids, memory=mem, use_cache=False)
            self.assertEqual((md.call_count, sd.call_count), (0, 0))
            r(input_ids=self.ids, memory=mem, use_cache=True)  # positive control: a cache is produced
            self.assertEqual(md.call_count, 1)

    # ------------------------------------------------------------- joint attention (shared softmax)
    def _joint_reader(self, rope: str = "negative", layers=None, bias: float = 0.0) -> GatedLatentReader:
        torch.manual_seed(5)
        L = self.ref.config.num_hidden_layers
        return GatedLatentReader(copy.deepcopy(self.ref), d_atlas=D_ATLAS,
                                 attach_layers=tuple(range(L)) if layers is None else layers,
                                 attachment_mode="joint", memory_rope_mode=rope, joint_bias_init=bias).eval()

    def _prefix(self, r, seed: int = 100, B: int = 2, M: int = 9):
        pre = self._mem_ids(seed, B=B, T=M)
        kv, plen, sel = extract_attached_prerope_kv(r, pre, keep_slots=None, with_prefix_len=True)
        self.assertEqual((plen, sel.tolist()), (M, [list(range(M))] * B))
        return pre, kv, sel, plen

    def test_joint_memory_none_bit_identical(self):
        r = self._joint_reader(layers=(2, 4, 6), bias=1.5)  # nonzero bias: memory=None must stay the donor
        self.assertEqual(r._hooks, [])  # no additive hooks in joint mode
        attns = [r.base_model.model.layers[l].self_attn for l in r.attach_layers]
        self.assertTrue(all("forward" in vars(a) for a in attns))
        self.assertTrue(all(torch.all(a.g_bias == 1.5) and a.null_logit is None for a in r.adapters.values()))
        self.assertTrue(all(a.g_bias is None for a in self._reader().adapters.values()))  # additive keys unchanged
        with torch.no_grad():
            self.assertEqual(_maxdiff(r(input_ids=self.ids).logits, self.ref(input_ids=self.ids).logits), 0.0)
            g_ref = _gen(self.ref, self.ids)
            self.assertTrue(torch.equal(r.generate(self.ids, max_new_tokens=NEW, min_new_tokens=NEW,
                                                   do_sample=False, pad_token_id=0), g_ref))
            self.assertEqual(_maxdiff(self._teacher_forced(r, g_ref), self._teacher_forced(self.ref, g_ref)), 0.0)
        for bad in (dict(attachment_mode="cross"), dict(attachment_mode="joint", memory_rope_mode="pos"),
                    dict(attachment_mode="joint", use_null_slot=True),
                    dict(attachment_mode="joint", joint_bias_init=float("nan"))):
            with self.assertRaises(ValueError):
                GatedLatentReader(copy.deepcopy(self.ref), D_ATLAS, **bad)

    def test_joint_full_prefix_equals_concatenated_context(self):
        r = self._joint_reader()
        pre, kv, sel, M = self._prefix(r)
        cat = torch.cat([pre, self.ids], 1)
        mem = LatentMemoryInput(native_kv=kv, slot_positions=sel, prefix_len=M)  # [B, M] positions
        mem1 = LatentMemoryInput(native_kv=kv, slot_positions=sel[0], prefix_len=M)  # [M] positions
        with torch.no_grad():
            want = self.ref(input_ids=cat).logits[:, M:]
            for m in (mem, mem1, LatentMemoryInput(native_kv=kv)):  # default arange(M) / prefix_len = M
                self.assertLess(_maxdiff(r(input_ids=self.ids, memory=m).logits, want), 1e-4)
            # g_bias = 0 still reads memory (no gate shortcut in joint mode).
            self.assertGreater(_maxdiff(r(input_ids=self.ids, memory=mem).logits, self.ref(input_ids=self.ids).logits), 1e-3)
            # Teacher-forced DynamicCache decode: the cache grows by prompt tokens only, never memory slots.
            g_ref = _gen(self.ref, cat)
            cont = g_ref[:, M:]
            cache = DynamicCache()
            out = r(input_ids=cont[:, :PROMPT], past_key_values=cache, use_cache=True, memory=mem)
            self.assertEqual(cache.get_seq_length(), PROMPT)
            got = [out.logits[:, -1]]
            for t in range(PROMPT, cont.shape[1]):
                out = r(input_ids=cont[:, t:t + 1], past_key_values=cache, use_cache=True, memory=mem)
                self.assertEqual(cache.get_seq_length(), t + 1)
                got.append(out.logits[:, -1])
            ref_logits = self.ref(input_ids=g_ref).logits[:, M + PROMPT - 1:]
            self.assertLess(_maxdiff(torch.stack(got, 1), ref_logits), 1e-4)
            # Multi-token decode chunk (explicit 4D bool mask path) against the same reference.
            cache2 = DynamicCache()
            r(input_ids=cont[:, :PROMPT], past_key_values=cache2, use_cache=True, memory=mem)
            chunk = r(input_ids=cont[:, PROMPT:PROMPT + 3], past_key_values=cache2, use_cache=True, memory=mem).logits
            self.assertEqual(cache2.get_seq_length(), PROMPT + 3)
            self.assertLess(_maxdiff(chunk, self.ref(input_ids=g_ref).logits[:, M + PROMPT:M + PROMPT + 3]), 1e-4)
            # StaticCache (in-place, no exact rollback) fails closed with TypeError before any mutation, whether
            # passed by the caller or created inside generate(); memory=None with it stays the donor path.
            sc = StaticCache(config=r.base_model.config, max_cache_len=32)
            for fn in (lambda: r(input_ids=cont[:, :PROMPT], past_key_values=sc, use_cache=True, memory=mem),
                       lambda: r.generate(self.ids, past_key_values=sc, memory=mem, max_new_tokens=2, pad_token_id=0)):
                _exact_type(self, TypeError, fn)
                self.assertEqual(int(sc.get_seq_length()), 0)
            with self.assertRaises(TypeError):
                r.generate(self.ids, memory=mem, max_new_tokens=2, pad_token_id=0, cache_implementation="static")
            self.assertLess(_maxdiff(r(input_ids=self.ids, past_key_values=sc, use_cache=True, memory=None).logits,
                                     self.ref(input_ids=self.ids).logits), 1e-5)
            with r.memory_scope(mem):
                self.assertEqual(_maxdiff(r(input_ids=self.ids, memory=None).logits, self.ref(input_ids=self.ids).logits), 0.0)
            # Greedy generate: identical new tokens.
            new = r.generate(self.ids, memory=mem, max_new_tokens=4, min_new_tokens=4, do_sample=False, pad_token_id=0)
            ref_new = self.ref.generate(cat, max_new_tokens=4, min_new_tokens=4, do_sample=False, pad_token_id=0)
            self.assertTrue(torch.equal(new[:, PROMPT:], ref_new[:, M + PROMPT:]))
            # Ablations move the logits: unrotated K_mem and a nonzero memory bias.
            r_none = self._joint_reader(rope="none")
            self.assertGreater(_maxdiff(r_none(input_ids=self.ids, memory=mem).logits, want), 1e-3)
            for a in r.adapters.values():
                a.g_bias.fill_(-2.0)
            self.assertGreater(_maxdiff(r(input_ids=self.ids, memory=mem).logits, want), 1e-3)

    def test_joint_compressed_slots_use_full_prefix_len(self):
        r = self._joint_reader()
        pre, kv, _sel, M = self._prefix(r, B=1)
        keep = torch.tensor([0, 3, 8])
        sl = {l: (k[:, :, keep].contiguous(), v[:, :, keep].contiguous()) for l, (k, v) in kv.items()}
        L = M + PROMPT
        vis = torch.tril(torch.ones(L, L, dtype=torch.bool))
        drop = torch.ones(M, dtype=torch.bool)
        drop[keep] = False
        vis[M:, :M] &= ~drop  # prompt rows see only the kept prefix tokens
        with torch.no_grad():
            want = self.ref(input_ids=torch.cat([pre, self.ids[:1]], 1), attention_mask=vis[None, None]).logits[:, M:]
            mem = LatentMemoryInput(native_kv=sl, slot_positions=keep, prefix_len=M)
            self.assertLess(_maxdiff(r(input_ids=self.ids[:1], memory=mem).logits, want), 1e-4)
            far = LatentMemoryInput(native_kv=sl, slot_positions=keep, prefix_len=M + 4)
            self.assertGreater(_maxdiff(r(input_ids=self.ids[:1], memory=far).logits, want), 1e-3)
            # The placed K_mem is the donor RoPE of K at (slot_positions - M); V untouched.
            cache = r.prepare_memory(mem)
            k, v = sl[3]
            cos, sin = r.base_model.model.rotary_emb(k, (keep - M).view(1, -1))
            manual = k * cos.unsqueeze(1) + GR.rotate_half(k) * sin.unsqueeze(1)
            self.assertEqual(_maxdiff(cache.kv[3][0], manual), 0.0)
            self.assertEqual(_maxdiff(cache.kv[3][1], v), 0.0)
            self.assertEqual(tuple(cache.kv[3][0].shape), (1, self.ref.config.num_key_value_heads, 3, 16))
        with self.assertRaises(ValueError):
            LatentMemoryInput(native_kv=sl, slot_positions=keep, prefix_len=3)  # retained count k, not M
        with self.assertRaises(ValueError):
            LatentMemoryInput(native_kv=sl, slot_positions=keep, prefix_len=8)  # <= max(slot_positions)
        with self.assertRaises(ValueError):
            LatentMemoryInput(native_kv=sl, slot_positions=torch.tensor([-1, 3, 8]), prefix_len=M)
        with self.assertRaises(ValueError):
            LatentMemoryInput(native_kv=sl, slot_positions=keep)  # prefix_len must accompany positions
        with self.assertRaises(ValueError):
            LatentMemoryInput(native_kv=sl, prefix_len=M)
        with self.assertRaises(TypeError):
            LatentMemoryInput(native_kv=sl, slot_positions=keep.float(), prefix_len=M)
        with self.assertRaises(ValueError):
            LatentMemoryInput(native_kv=sl, slot_positions=keep.view(1, 1, 3), prefix_len=M)
        with self.assertRaises(ValueError), torch.no_grad():  # 4 positions for 3 slots
            r.prepare_memory(LatentMemoryInput(native_kv=sl, slot_positions=torch.tensor([0, 1, 3, 8]), prefix_len=M))
        with self.assertRaises(ValueError), torch.no_grad():  # additive mode ignores positions: fail closed
            self._reader(gate=2.0).prepare_memory(LatentMemoryInput(native_kv={l: sl[l] for l in (2, 4, 6)},
                                                                    slot_positions=keep, prefix_len=M))
        # The memory holds a private clone: editing the caller's tensor cannot move the slots.
        caller = keep.clone()
        m2 = LatentMemoryInput(native_kv=sl, slot_positions=caller, prefix_len=M)
        caller.fill_(0)
        self.assertEqual(m2.slot_positions.tolist(), [0, 3, 8])

    def test_joint_cache_binding_custody_rollback_and_remove(self):
        r = self._joint_reader()
        pre, kv, sel, M = self._prefix(r, B=1)
        ids = self.ids[:1]
        nxt = ids[:, -1:]
        mk = lambda **kw: LatentMemoryInput(**{"native_kv": kv, "slot_positions": sel[0], "prefix_len": M, **kw})
        step = lambda c, m: r(input_ids=nxt, past_key_values=c, use_cache=True, memory=m)
        with torch.no_grad():
            cache = DynamicCache()
            r(input_ids=ids, past_key_values=cache, use_cache=True, memory=mk())
            other_kv = {l: (k.clone(), v * 2) for l, (k, v) in kv.items()}
            for bad in (mk(slot_positions=sel[0] + 1, prefix_len=M + 1), mk(prefix_len=M + 3), mk(native_kv=other_kv),
                        LatentMemoryInput(native_kv=kv)):  # default positions: a different binding
                _exact_type(self, ValueError, lambda bad=bad: step(cache, bad))
            _exact_type(self, ValueError, lambda: step(cache, None))
            self.assertEqual(cache.get_seq_length(), PROMPT)
            step(cache, mk(native_kv={l: (k.clone(), v.clone()) for l, (k, v) in kv.items()}))  # same content
            self.assertEqual(cache.get_seq_length(), PROMPT + 1)
            # A cache prefilled by the unrotated-K reader is a different memory for the rotated one (and back).
            r_none = self._joint_reader(rope="none")
            pre_none = DynamicCache()
            r_none(input_ids=ids, past_key_values=pre_none, use_cache=True, memory=mk())
            self.assertNotEqual(r._binding_digest(r.prepare_memory(mk())),
                                r_none._binding_digest(r_none.prepare_memory(mk())))
        # Live custody: positions are pinned in the slot digest; in-place edits fail closed.
        snap, art, bank = _custody()
        S = 4 + M  # 4 bridged G slots + M native slots per layer
        pos = torch.arange(S)
        live = LatentMemoryInput.from_world_state(art, bank, snapshot=snap, native_kv=kv, slot_positions=pos, prefix_len=S)
        plain = LatentMemoryInput.from_world_state(art, bank, snapshot=snap, native_kv=kv)
        self.assertNotEqual(live._slots_sha256, plain._slots_sha256)
        with torch.no_grad():
            r(input_ids=ids, memory=live)
        live.slot_positions[0] = 1
        with self.assertRaises(StaleWorldStateError), torch.no_grad():
            r(input_ids=ids, memory=live)
        # Withdrawal mid-request rolls back a prefilled and an empty DynamicCache exactly.
        n_layers = r.base_model.config.num_hidden_layers
        mem = LatentMemoryInput.from_world_state(art, bank, snapshot=snap, native_kv=kv,
                                                 slot_positions=torch.arange(S), prefix_len=S)
        prepared = r.prepare_memory(mem)
        filled = DynamicCache()
        with torch.no_grad():
            out = r(input_ids=ids, past_key_values=filled, use_cache=True, memory=prepared)
        before = [(l.keys.clone(), l.values.clone()) for l in filled.layers]
        with _during_forward(r.base_model, n_layers // 2, lambda: art.withdraw_units([1])), \
                self.assertRaises(StaleWorldStateError), torch.no_grad():
            r(input_ids=out.logits[:, -1].argmax(-1, keepdim=True), past_key_values=filled, use_cache=True,
              memory=prepared)
        self.assertEqual(filled.get_seq_length(), PROMPT)
        for layer, (k, v) in zip(filled.layers, before):
            self.assertTrue(torch.equal(layer.keys, k) and torch.equal(layer.values, v))
        snap, art, bank = _custody(seed=1)
        prepared = r.prepare_memory(LatentMemoryInput.from_world_state(art, bank, snapshot=snap, native_kv=kv))
        empty = DynamicCache()
        with _during_forward(r.base_model, n_layers // 2, lambda: art.withdraw_units([0])), \
                self.assertRaises(StaleWorldStateError), torch.no_grad():
            r(input_ids=ids, past_key_values=empty, use_cache=True, memory=prepared)
        self.assertEqual((empty.get_seq_length(), len(empty.layers)), (0, 0))
        # remove_hooks restores every self_attn.forward: the module is pristine and memory no longer applies.
        r.remove_hooks()
        for layer in r.base_model.model.layers:
            self.assertNotIn("forward", vars(layer.self_attn))
            self.assertIs(layer.self_attn.forward.__func__, type(layer.self_attn).forward)
        with torch.no_grad():
            self.assertEqual(_maxdiff(r(input_ids=ids, memory=mk()).logits, self.ref(input_ids=ids).logits), 0.0)

    def test_joint_rejects_unbound_nonempty_dynamic_cache(self):
        r, other = self._joint_reader(), self._joint_reader()
        _pre, kv, sel, M = self._prefix(r, B=1)
        ids, nxt = self.ids[:1], self.ids[:1, -1:]
        mem = LatentMemoryInput(native_kv=kv, slot_positions=sel[0], prefix_len=M)
        with torch.no_grad():
            donor = DynamicCache()
            r.base_model(input_ids=ids, past_key_values=donor, use_cache=True)  # donor-prefilled, never bound
            via_none = DynamicCache()
            r(input_ids=ids, past_key_values=via_none, use_cache=True, memory=None)  # donor path through r
            foreign = DynamicCache()
            other(input_ids=ids, past_key_values=foreign, use_cache=True, memory=mem)  # bound to another reader
            for name, c in (("donor", donor), ("memory_none", via_none), ("other_reader", foreign)):
                with self.subTest(cache=name):
                    n = c.get_seq_length()
                    self.assertEqual(n, PROMPT)
                    with _during_forward(r.base_model, 0, lambda: None) as calls:
                        _exact_type(self, ValueError,
                                    lambda: r(input_ids=nxt, past_key_values=c, use_cache=True, memory=mem))
                        _exact_type(self, ValueError,
                                    lambda: r.generate(ids, past_key_values=c, memory=mem, max_new_tokens=1,
                                                       pad_token_id=0))
                    self.assertEqual(calls, [])  # rejected before the base model ran
                    self.assertEqual(c.get_seq_length(), n)
            # The donor cache stays usable on the donor path; the other reader still continues its own cache.
            r(input_ids=nxt, past_key_values=donor, use_cache=True, memory=None)
            self.assertEqual(donor.get_seq_length(), PROMPT + 1)
            other(input_ids=nxt, past_key_values=foreign, use_cache=True, memory=mem)
            self.assertEqual(foreign.get_seq_length(), PROMPT + 1)
            # Empty caches and this reader's own memory-bound cache are still accepted.
            own = DynamicCache()
            r(input_ids=ids, past_key_values=own, use_cache=True, memory=mem)
            r(input_ids=nxt, past_key_values=own, use_cache=True, memory=mem)
            self.assertEqual(own.get_seq_length(), PROMPT + 1)

    def test_memory_off_rejects_latent_kv_across_readers_and_tuple_outputs(self):
        r, other = self._joint_reader(), self._joint_reader()
        _pre, kv, sel, M = self._prefix(r, B=1)
        ids, nxt = self.ids[:1], self.ids[:1, -1:]
        mem = LatentMemoryInput(native_kv=kv, slot_positions=sel[0], prefix_len=M)
        with torch.no_grad():
            foreign = DynamicCache()
            other(input_ids=ids, past_key_values=foreign, use_cache=True, memory=mem)
            out = other(input_ids=ids, use_cache=True, return_dict=False, memory=mem)  # tuple output, fresh cache
            self.assertIsInstance(out, tuple)
            (returned,) = [x for x in out if isinstance(x, DynamicCache)]
            for name, c in (("passed_in", foreign), ("tuple_returned", returned)):
                n = c.get_seq_length()
                for who, reader in (("any_reader", r), ("producer", other)):
                    with self.subTest(cache=name, reader=who):
                        _exact_type(self, ValueError, lambda: reader(input_ids=nxt, past_key_values=c,
                                                                     use_cache=True, memory=None))
                        self.assertEqual(c.get_seq_length(), n)  # rejected before any cache mutation
            other(input_ids=nxt, past_key_values=returned, use_cache=True, memory=mem)  # producer still continues
            self.assertEqual(returned.get_seq_length(), PROMPT + 1)
            # A second reader continuing a shared cache never erases the first reader's own binding.
            a = self._reader(gate=2.0)
            b = self._reader(gate=2.0, donor=a.base_model)  # same donor object: K/V are interchangeable
            shared, step = DynamicCache(), self.ids[:, -1:]
            a(input_ids=self.ids, past_key_values=shared, use_cache=True, memory=self.M_A)
            b(input_ids=step, past_key_values=shared, use_cache=True, memory=self.M_A)
            n = shared.get_seq_length()
            _exact_type(self, ValueError, lambda: a(input_ids=step, past_key_values=shared, use_cache=True,
                                                    memory=self.M_B))
            self.assertEqual(shared.get_seq_length(), n)

    def test_memory_off_reader_cannot_extend_cache_during_latent_forward(self):
        r = self._reader(gate=2.0)
        nxt, n_layers = self.ids[:, -1:], len(r.base_model.model.layers)
        for who, plain in (("other_reader", self._reader(gate=2.0)), ("same_reader", r)):
            with self.subTest(reader=who):
                cache, seen = DynamicCache(), []

                def plain_step_from_another_thread():  # every layer has written its K/V; the call has not returned
                    def run():
                        try:
                            with torch.no_grad():
                                plain(input_ids=nxt, past_key_values=cache, use_cache=True, memory=None)
                            seen.append(None)
                        except BaseException as exc:  # recorded here: never escapes into the latent forward
                            seen.append(exc)
                    t = threading.Thread(target=run)
                    t.start()
                    t.join(timeout=120)
                    self.assertFalse(t.is_alive())

                with torch.no_grad(), _during_forward(r.base_model, n_layers, plain_step_from_another_thread):
                    r(input_ids=self.ids, past_key_values=cache, use_cache=True, memory=self.M_A)
                self.assertEqual(len(seen), 1)
                self.assertIs(type(seen[0]), ValueError)
                self.assertEqual(cache.get_seq_length(), PROMPT)  # never extended by the memory=None reader
                with torch.no_grad():
                    _exact_type(self, ValueError, lambda: plain(input_ids=nxt, past_key_values=cache,
                                                                use_cache=True, memory=None))
        with torch.no_grad():
            # Raised before any K/V write: the reservation is rolled back and the cache stays plain.
            clean = DynamicCache()

            def boom(*_a):
                raise RuntimeError("embedding failed")
            h = r.base_model.model.embed_tokens.register_forward_pre_hook(boom)
            try:
                with self.assertRaisesRegex(RuntimeError, "embedding failed"):
                    r(input_ids=self.ids, past_key_values=clean, use_cache=True, memory=self.M_A)
            finally:
                h.remove()
            self.assertIsNone(GR._kv_provenance(clean))
            r(input_ids=self.ids, past_key_values=clean, use_cache=True, memory=None)
            self.assertEqual(clean.get_seq_length(), PROMPT)
            # Raised after K/V writes began: the tokens roll back but the cache stays bound to its latent memory.
            tainted = DynamicCache()
            with _during_forward(r.base_model, n_layers // 2, lambda: boom()), \
                    self.assertRaisesRegex(RuntimeError, "embedding failed"):
                r(input_ids=self.ids, past_key_values=tainted, use_cache=True, memory=self.M_A)
            self.assertEqual(tainted.get_seq_length(), 0)
            self.assertIn(r._owner, GR._kv_provenance(tainted))
            _exact_type(self, ValueError, lambda: r(input_ids=nxt, past_key_values=tainted, use_cache=True,
                                                    memory=None))

    def test_additive_reader_rejects_cache_bound_under_other_memory(self):
        a, b = self._reader(gate=2.0), self._reader(gate=2.0)
        step = self.ids[:, -1:]
        with torch.no_grad():
            shared = DynamicCache()
            a(input_ids=self.ids, past_key_values=shared, use_cache=True, memory=self.M_A)
            n = shared.get_seq_length()
            _exact_type(self, ValueError, lambda: b(input_ids=step, past_key_values=shared, use_cache=True,
                                                    memory=self.M_B))
            self.assertEqual(shared.get_seq_length(), n)  # rejected before any cache mutation
            self.assertNotIn(b._owner, GR._kv_provenance(shared))  # no reservation left behind
            a(input_ids=step, past_key_values=shared, use_cache=True, memory=self.M_A)  # the producer continues
            self.assertEqual(shared.get_seq_length(), n + 1)

    def _concurrent_call_on(self, call):
        """Run `call()` (under no-grad) on another thread; return its outcome (None or the raised exception)."""
        seen = []

        def run():
            try:
                with torch.no_grad():
                    call()
                seen.append(None)
            except BaseException as exc:  # recorded here: never escapes into the in-flight call
                seen.append(exc)
        t = threading.Thread(target=run)
        t.start()
        t.join(timeout=120)
        self.assertFalse(t.is_alive())
        self.assertEqual(len(seen), 1)
        return seen[0]

    def _assert_in_use(self, exc) -> None:
        self.assertIs(type(exc), ValueError)
        self.assertIn("already in use by another in-flight call", str(exc))

    def test_inflight_plain_and_latent_calls_exclude_each_other(self):
        r, other = self._reader(gate=2.0), self._reader(gate=2.0)
        nxt, n_layers = self.ids[:, -1:], len(r.base_model.model.layers)
        for who, latent in (("same_reader", r), ("other_reader", other)):
            with self.subTest(direction="plain_in_flight", reader=who), torch.no_grad():
                # Reverse order: an admitted memory=None call blocks a later latent reservation on its cache.
                cache, got = DynamicCache(), []
                late = lambda: latent(input_ids=nxt, past_key_values=cache, use_cache=True, memory=self.M_A)
                with _during_forward(r.base_model, n_layers, lambda: got.append(self._concurrent_call_on(late))):
                    r(input_ids=self.ids, past_key_values=cache, use_cache=True, memory=None)
                self._assert_in_use(got[0])
                self.assertEqual(cache.get_seq_length(), PROMPT)  # the plain prefill alone
                self.assertIsNone(GR._kv_provenance(cache))  # no latent reservation was taken
                self.assertNotIn(id(cache), GR._KV_INFLIGHT)
                r(input_ids=nxt, past_key_values=cache, use_cache=True, memory=None)  # the plain owner continues
                self.assertEqual(cache.get_seq_length(), PROMPT + 1)
            with self.subTest(direction="latent_in_flight", reader=who), torch.no_grad():
                cache, got = DynamicCache(), []
                late = lambda: latent(input_ids=nxt, past_key_values=cache, use_cache=True, memory=None)
                with _during_forward(r.base_model, n_layers, lambda: got.append(self._concurrent_call_on(late))):
                    r(input_ids=self.ids, past_key_values=cache, use_cache=True, memory=self.M_A)
                self._assert_in_use(got[0])
                self.assertEqual(cache.get_seq_length(), PROMPT)
                self.assertIn(r._owner, GR._kv_provenance(cache))
                self.assertNotIn(id(cache), GR._KV_INFLIGHT)

    def test_rejected_concurrent_call_never_rolls_back_the_owner(self):
        a = self._reader(gate=2.0)
        twin = self._reader(gate=2.0, donor=a.base_model)  # binding-compatible: only in-flight ownership excludes it
        nxt, n_layers = self.ids[:, -1:], len(a.base_model.model.layers)
        for who, second in (("same_reader", a), ("other_reader", twin)):
            for memory in (self.M_A, self.M_B):  # compatible and incompatible memory both fail as "in use"
                with self.subTest(reader=who, memory="A" if memory is self.M_A else "B"), torch.no_grad():
                    cache, got = DynamicCache(), []
                    late = lambda: second(input_ids=nxt, past_key_values=cache, use_cache=True, memory=memory)
                    with _during_forward(a.base_model, n_layers,
                                         lambda: got.append(self._concurrent_call_on(late))):
                        a(input_ids=self.ids, past_key_values=cache, use_cache=True, memory=self.M_A)
                    self._assert_in_use(got[0])
                    self.assertEqual(cache.get_seq_length(), PROMPT)  # the owner's tokens survive, none added
                    self.assertIn(a._owner, GR._kv_provenance(cache))  # the owner's reservation survives
                    self.assertNotIn(id(cache), GR._KV_INFLIGHT)
                    a(input_ids=nxt, past_key_values=cache, use_cache=True, memory=self.M_A)  # the owner continues
                    self.assertEqual(cache.get_seq_length(), PROMPT + 1)
        with torch.no_grad():
            # A failing owner rolls back alone and releases ownership; the cache is reusable afterwards.
            cache = DynamicCache()

            def boom():
                raise RuntimeError("layer failed")
            with _during_forward(a.base_model, n_layers // 2, boom), \
                    self.assertRaisesRegex(RuntimeError, "layer failed"):
                a(input_ids=self.ids, past_key_values=cache, use_cache=True, memory=self.M_A)
            self.assertEqual(cache.get_seq_length(), 0)
            self.assertNotIn(id(cache), GR._KV_INFLIGHT)
            twin(input_ids=self.ids, past_key_values=cache, use_cache=True, memory=self.M_A)
            self.assertEqual(cache.get_seq_length(), PROMPT)

    def test_cache_is_bound_to_its_donor_object(self):
        a, b = self._reader(gate=2.0), self._reader(gate=2.0)  # distinct donor objects, identical weights
        self.assertNotEqual(GR._donor_identity(a.base_model), GR._donor_identity(b.base_model))
        self.assertEqual(GR._donor_identity(a.base_model), GR._donor_identity(a.base_model))
        self.assertEqual(a._adapter_state_digest(), b._adapter_state_digest())  # only the donor differs
        step = self.ids[:, -1:]
        with torch.no_grad():
            for producer, consumer in ((a, b), (b, a)):
                with self.subTest(producer="a" if producer is a else "b"):
                    cache = DynamicCache()
                    producer(input_ids=self.ids, past_key_values=cache, use_cache=True, memory=self.M_A)
                    with self.assertRaisesRegex(ValueError, "different donor model"):
                        consumer(input_ids=step, past_key_values=cache, use_cache=True, memory=self.M_A)
                    self.assertEqual(cache.get_seq_length(), PROMPT)  # rejected before any cache mutation
                    self.assertNotIn(consumer._owner, GR._kv_provenance(cache))
                    producer(input_ids=step, past_key_values=cache, use_cache=True, memory=self.M_A)
                    self.assertEqual(cache.get_seq_length(), PROMPT + 1)

    def test_equal_comparing_donors_keep_distinct_identity(self):
        class _EqualDonor(type(self.ref)):  # every instance compares and hashes equal to every other
            def __eq__(self, other):
                return isinstance(other, _EqualDonor)

            def __hash__(self):
                return 0

        donors = []
        for _ in range(2):
            d = copy.deepcopy(self.ref)
            d.__class__ = _EqualDonor
            donors.append(d)
        self.assertEqual(donors[0], donors[1])
        self.assertEqual(hash(donors[0]), hash(donors[1]))
        a, b = (self._reader(gate=2.0, donor=d) for d in donors)
        self.assertNotEqual(GR._donor_identity(a.base_model), GR._donor_identity(b.base_model))
        self.assertEqual(GR._donor_identity(a.base_model), GR._donor_identity(a.base_model))
        self.assertEqual(a._adapter_state_digest(), b._adapter_state_digest())  # only the donor object differs
        step = self.ids[:, -1:]
        with torch.no_grad():
            for producer, consumer in ((a, b), (b, a)):
                with self.subTest(producer="a" if producer is a else "b"):
                    cache = DynamicCache()
                    producer(input_ids=self.ids, past_key_values=cache, use_cache=True, memory=self.M_A)
                    with self.assertRaisesRegex(ValueError, "different donor model"):
                        consumer(input_ids=step, past_key_values=cache, use_cache=True, memory=self.M_A)
                    self.assertEqual(cache.get_seq_length(), PROMPT)  # rejected before any cache mutation

    def test_native_kv_finiteness_batched_memoized_and_fail_closed(self):
        r = self._joint_reader()
        _pre, kv, sel, M = self._prefix(r, B=1)
        L = r.base_model.config.num_hidden_layers
        with mock.patch.object(GR.torch, "isfinite", wraps=torch.isfinite) as fin, \
                mock.patch.object(GR.torch, "stack", wraps=torch.stack) as stack, torch.no_grad():
            mem = LatentMemoryInput(native_kv=kv, slot_positions=sel[0], prefix_len=M)
            self.assertEqual((fin.call_count, stack.call_count), (2 * L, 1))  # one batched reduction, one sync
            fin.reset_mock()
            stack.reset_mock()
            cache = r.prepare_memory(mem)  # one batched proof on the private snapshot itself
            self.assertEqual((fin.call_count, stack.call_count), (2 * L, 1))
            fin.reset_mock()
            stack.reset_mock()
            LatentMemoryInput(native_kv=kv, slot_positions=sel[0], prefix_len=M)  # reused capture: no re-check
            r(input_ids=self.ids[:1], memory=cache)
            r(input_ids=self.ids[:1], memory=cache)  # same private snapshot: no re-check
            self.assertEqual((fin.call_count, stack.call_count), (0, 0))
        self.assertTrue(cache.kv)
        # A `.data` NaN write keeps the caller's version (its old proof is stale): the snapshot is re-proven, not trusted.
        kv[3][1].data[0, 0, 0, 1] = float("nan")
        with self.assertRaisesRegex(ValueError, r"native_kv\[3\] must be finite"), torch.no_grad():
            r.prepare_memory(mem)
        # An in-place NaN after validation bumps _version: the no-grad prepared cache is an immutable snapshot
        # (still finite, still served), while a fresh prepare_memory / LatentMemoryInput re-check and fail closed.
        kv[3][1][0, 0, 0, 0] = float("nan")
        with torch.no_grad():
            self.assertTrue(torch.isfinite(r(input_ids=self.ids[:1], memory=cache).logits).all())
        with self.assertRaisesRegex(ValueError, r"native_kv\[3\] must be finite"), torch.no_grad():
            r.prepare_memory(mem)
        with self.assertRaisesRegex(ValueError, r"native_kv\[3\] must be finite"):
            LatentMemoryInput(native_kv=kv)
        # Grad mode keeps live leaves: a `.data` NaN keeps _version, so the cached proof is never trusted (fail closed).
        mem2 = LatentMemoryInput(native_kv=self._prefix(r, seed=101, B=1)[1])  # proven + memoized at these versions
        with torch.enable_grad():
            live = r.prepare_memory(mem2)
            r(input_ids=self.ids[:1], memory=live)
            mem2.native_kv[3][1].data[0, 0, 0, 1] = float("nan")
            for call in (lambda: r.prepare_memory(mem2), lambda: r._project(live)):
                with self.assertRaisesRegex(ValueError, r"native_kv\[3\] must be finite"):
                    call()

    def test_joint_stacked_readers_remove_in_any_order(self):
        torch.manual_seed(5)
        base = copy.deepcopy(self.ref)
        L = base.config.num_hidden_layers
        attns = [layer.self_attn for layer in base.model.layers]
        orig = type(attns[0]).forward
        mk = lambda: GatedLatentReader(base, D_ATLAS, attach_layers=tuple(range(L)), attachment_mode="joint").eval()
        ra, rb = mk(), mk()
        for a in attns:
            self.assertEqual(len(a._atlas_joint_readers), 2)
        ids = self.ids[:1]
        pre, kv, _sel, M = self._prefix(ra, B=1)
        mem = LatentMemoryInput(native_kv=kv)
        with torch.no_grad():
            donor = self.ref(input_ids=ids).logits
            want = self.ref(input_ids=torch.cat([pre, ids], 1)).logits[:, M:]
            for r in (ra, rb):
                self.assertLess(_maxdiff(r(input_ids=ids, memory=mem).logits, want), 1e-4)
                self.assertEqual(_maxdiff(r(input_ids=ids, memory=None).logits, donor), 0.0)
            ra.remove_hooks()  # A first (it sits UNDER B on the stack)
            ra.remove_hooks()  # idempotent
            for a in attns:
                self.assertEqual([e[0] for e in a._atlas_joint_readers], [rb._owner])
                self.assertIs(vars(a)["forward"], a._atlas_orig_forward[2])  # still the one dispatcher
            self.assertEqual(_maxdiff(ra(input_ids=ids, memory=mem).logits, donor), 0.0)  # A gone: exact donor
            self.assertLess(_maxdiff(rb(input_ids=ids, memory=mem).logits, want), 1e-4)  # B still reads memory
            rb.remove_hooks()
            for a in attns:  # original method back, A never re-installed, stack attributes cleaned up
                self.assertNotIn("forward", vars(a))
                self.assertIs(a.forward.__func__, orig)
                self.assertFalse(hasattr(a, "_atlas_joint_readers") or hasattr(a, "_atlas_orig_forward"))
            for r in (ra, rb):
                self.assertEqual(_maxdiff(r(input_ids=ids, memory=mem).logits, donor), 0.0)
            # Reverse order (B then A) also restores cleanly.
            rc, rd = mk(), mk()
            rd.remove_hooks()
            self.assertLess(_maxdiff(rc(input_ids=ids, memory=mem).logits, want), 1e-4)
            rc.remove_hooks()
            self.assertTrue(all("forward" not in vars(a) and not hasattr(a, "_atlas_joint_readers") for a in attns))

    def test_joint_gqa_fixed_bias_fast_paths_match_donor(self):
        torch.manual_seed(5)
        cfg = self.ref.config
        L, Hq, Hkv = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads
        r = GatedLatentReader(copy.deepcopy(self.ref), D_ATLAS, attach_layers=tuple(range(L)), attachment_mode="joint",
                              fixed_joint_bias=0.0).eval()
        self.assertTrue(all(a.g_bias is None for a in r.adapters.values()))  # no dead trainable bias
        pre, kv, sel, M = self._prefix(r, B=1)
        ids = self.ids[:1]
        cat = torch.cat([pre, ids], 1)
        mem = LatentMemoryInput(native_kv=kv, slot_positions=sel[0], prefix_len=M)
        real = F.scaled_dot_product_attention
        calls: list[tuple] = []

        def spy(q, k, v, attn_mask=None, **kw):
            calls.append((k.shape[1], None if attn_mask is None else tuple(attn_mask.shape), kw.get("enable_gqa")))
            return real(q, k, v, attn_mask=attn_mask, **kw)

        with torch.no_grad():  # references first: the spy would also see the donor's own SDPA calls
            want = self.ref(input_ids=cat).logits[:, M:]
            g_ref = _gen(self.ref, cat)
            ref_dec = self.ref(input_ids=g_ref).logits
        cont = g_ref[:, M:]
        with mock.patch.object(GR.F, "scaled_dot_product_attention", spy), torch.no_grad():
            # Multi-token prefill: native H_kv keys + head-broadcast [1, 1, T_q, M + T_k] mask, never H_q-expanded.
            self.assertLess(_maxdiff(r(input_ids=ids, memory=mem).logits, want), 1e-4)
            self.assertEqual(calls, [(Hkv, (1, 1, PROMPT, M + PROMPT), True)] * L)
            calls.clear()
            cache = DynamicCache()
            got = [r(input_ids=cont[:, :PROMPT], past_key_values=cache, use_cache=True, memory=mem).logits[:, -1]]
            calls.clear()
            for t in range(PROMPT, cont.shape[1]):  # multi-step single-token unpadded decode: attn_mask=None
                got.append(r(input_ids=cont[:, t:t + 1], past_key_values=cache, use_cache=True, memory=mem).logits[:, -1])
            self.assertEqual(calls, [(Hkv, None, True)] * (L * (cont.shape[1] - PROMPT)))
            self.assertLess(_maxdiff(torch.stack(got, 1), ref_dec[:, M + PROMPT - 1:]), 1e-4)
            # Multi-token chunk with the donor's [1, 1, T_q, T_k] bool mask: still head-broadcast.
            calls.clear()
            c2 = DynamicCache()
            r(input_ids=cont[:, :PROMPT], past_key_values=c2, use_cache=True, memory=mem)
            calls.clear()
            chunk = r(input_ids=cont[:, PROMPT:PROMPT + 3], past_key_values=c2, use_cache=True, memory=mem).logits
            self.assertEqual(calls, [(Hkv, (1, 1, 3, M + PROMPT + 3), True)] * L)
            self.assertLess(_maxdiff(chunk, ref_dec[:, M + PROMPT:M + PROMPT + 3]), 1e-4)
            # A multi-head donor mask keeps all H_q heads; matches the trainable zero-bias path exactly.
            attn = r.base_model.model.layers[2].self_attn
            h = torch.randn(1, 5, cfg.hidden_size, generator=torch.Generator().manual_seed(9))
            pe = r.base_model.model.rotary_emb(h, torch.arange(M, M + 5).view(1, -1))
            mh = torch.zeros(1, Hq, 5, 5).masked_fill(~torch.tril(torch.ones(5, 5, dtype=torch.bool)), float("-inf"))
            km, vm = r.prepare_memory(mem).kv[2]
            calls.clear()
            o_fixed = GR._joint_attention(attn, h, pe, mh, None, km, vm, 0.0)[0]
            self.assertEqual(calls, [(Hkv, (1, Hq, 5, M + 5), True)])
            o_train = GR._joint_attention(attn, h, pe, mh, None, km, vm, torch.zeros(Hq))[0]
            self.assertLess(_maxdiff(o_fixed, o_train), 1e-6)
        r_tr = self._joint_reader()  # same memory, trainable bias: a different cache binding
        self.assertNotEqual(r._binding_digest(r.prepare_memory(mem)), r_tr._binding_digest(r_tr.prepare_memory(mem)))
        for bad in (dict(fixed_joint_bias=0.0), dict(attachment_mode="joint", fixed_joint_bias=float("inf")),
                    dict(attachment_mode="joint", fixed_joint_bias=float("nan")),
                    dict(attachment_mode="joint", fixed_joint_bias=0.0, joint_bias_init=1.0)):
            with self.assertRaises(ValueError):
                GatedLatentReader(copy.deepcopy(self.ref), D_ATLAS, **bad)
        with self.assertRaises(TypeError):
            GatedLatentReader(copy.deepcopy(self.ref), D_ATLAS, attachment_mode="joint", fixed_joint_bias=True)
        # Read-only: attention and the cache-binding digest share one immutable source.
        d_before = r._binding_digest(r.prepare_memory(mem))
        with self.assertRaises(AttributeError):
            r.fixed_joint_bias = 1.0
        self.assertEqual((r.fixed_joint_bias, r._binding_digest(r.prepare_memory(mem))), (0.0, d_before))
        # Trainable bias (fixed_joint_bias=None): exact g_bias gradients at zero init vs an explicit repeat_kv reference.
        def grads(ref_impl: bool) -> list[torch.Tensor]:
            rt = self._joint_reader()
            def repeat_ref(q, k, v, attn_mask=None, enable_gqa=False, **kw):
                n = q.shape[1] // k.shape[1]
                return real(q, k.repeat_interleave(n, 1), v.repeat_interleave(n, 1), attn_mask=attn_mask, **kw)
            ctx = mock.patch.object(GR.F, "scaled_dot_product_attention", repeat_ref) if ref_impl else contextlib.nullcontext()
            with ctx:
                rt(input_ids=ids, memory=mem).logits.float().pow(2).mean().backward()
            return [rt.adapters[str(l)].g_bias.grad.clone() for l in rt.attach_layers]
        g_new, g_ref = grads(False), grads(True)
        self.assertTrue(all(float(g.abs().max()) > 0 for g in g_new))  # zero init still receives gradient
        self.assertLess(max(_maxdiff(a, b) for a, b in zip(g_new, g_ref)), 1e-6)

    def test_joint_rope_single_fp32_geometry_and_full_capture_skip(self):
        r = GatedLatentReader(copy.deepcopy(self.ref), D_ATLAS, attach_layers=(1, 3, 5, 7), attachment_mode="joint").eval()
        pre, kv, sel, M = self._prefix(r, B=1)
        rot = r.base_model.model.rotary_emb
        mem = LatentMemoryInput(native_kv=kv, slot_positions=sel[0], prefix_len=M)
        with mock.patch.object(rot, "forward", wraps=rot.forward) as fwd, torch.no_grad():
            cache = r.prepare_memory(mem)
        self.assertEqual(len(cache.kv), 4)
        self.assertEqual(fwd.call_count, 1)  # one (cos, sin) for all 4 layers, not 4
        self.assertEqual(fwd.call_args.args[0].dtype, torch.float32)
        # BF16 K: rotation runs in FP32 and casts once (exactly the FP32 formula rounded to BF16).
        k, v = kv[3][0].bfloat16(), kv[3][1].bfloat16()
        p = (sel[0] - M).view(1, -1)
        with torch.no_grad():
            placed = r._place_memory({3: (k, v)}, sel[0], M)[3]
            cos, sin = rot(torch.empty(1), p)
            manual = (k.float() * cos.unsqueeze(1) + GR.rotate_half(k.float()) * sin.unsqueeze(1)).bfloat16()
        self.assertEqual(placed[0].dtype, torch.bfloat16)
        self.assertTrue(torch.equal(placed[0], manual) and placed[1] is v)
        # Unmasked full capture skips the salience/gather path but returns the same contiguous K/V and positions.
        orig_gather, n_gather = torch.Tensor.gather, []

        def gather(t, *a, **kw):
            n_gather.append(1)
            return orig_gather(t, *a, **kw)

        with mock.patch.object(torch.Tensor, "gather", gather):
            kv2, M2, sel2 = extract_attached_prerope_kv(r, pre, keep_slots=None, with_prefix_len=True)
            self.assertEqual(n_gather, [])  # unmasked, keep everything: no index build, no gather
            kv3, M3, sel3 = extract_attached_prerope_kv(r, pre, torch.ones_like(pre), keep_slots=None,
                                                        with_prefix_len=True)  # explicit mask: gather path
            self.assertTrue(n_gather)
        self.assertEqual((M2, M3, sel2.tolist(), sel3.tolist()), (M, M, sel.tolist(), sel.tolist()))
        for l in r.attach_layers:
            for a, b in zip(kv2[l], kv3[l]):
                self.assertTrue(a.is_contiguous() and torch.equal(a, b))

    def test_joint_ladder_smoke_tiny(self):
        from atlas.benchmarks import eval_gated_reader_swap as S
        tok = S.WordHashTokenizer(4096)
        for p in S.PAIRS:  # token-exact slicing invariants on the synthetic tokenizer
            (pa, sa), (pb, sb) = S.split_prefix_suffix(tok.encode, p, "A"), S.split_prefix_suffix(tok.encode, p, "B")
            self.assertEqual(pa + sa, tok.encode(p.oracle_prompt("A")))
            self.assertEqual(pb + sb, tok.encode(p.oracle_prompt("B")))
            self.assertEqual((sa, len(pa)), (sb, len(pb)))
        with self.assertRaises(ValueError):  # a tokenizer that merges across the boundary has no exact split
            S.split_prefix_suffix(lambda t: [len(t)], S.PAIRS[0], "A")
        for L in (1, 3, 4, 8, 28, 36):
            for s in S._layer_bands(L).values():
                self.assertTrue(s and list(s) == sorted(set(s)) and 0 <= s[0] and s[-1] < L, (L, s))
        res = S.run_ladder_smoke_tiny()
        json.dumps(res)
        self.assertEqual((res["slicing_all_pairs"]["n_exact"], res["slicing_all_pairs"]["n"]), (48, 48))
        qs = res["qwen_tokenizer_slicing"]
        if qs is not None and "error" not in qs:
            self.assertEqual((qs["n_exact"], qs["n"], qs["problems"]), (48, 48, []))
        eq = res["equivalence"]
        self.assertTrue(eq["gate"]["passed"])
        for split in ("calib", "heldout"):
            self.assertLess(eq[split]["max_abs_logit_diff"], 1e-4)
            self.assertLess(eq[split]["max_abs_margin_diff"], 1e-4)
            self.assertTrue(eq[split]["delta_signs_identical"])
        bands = ["half", "xi4", "mid5", "late5", "late10", "late14"]
        want = ["oracle_text", "joint_all_full_rope", "joint_all_full_unrotated_mem_k", "joint_all_drop_pos0_only",
                "joint_all_drop_one_nonsink", "joint_all_k8_sink1_rope", "joint_all_k8_nosink_rope",
                "joint_all_k8_zeroV_sink_rope", "joint_all_k4_sink1_rope"] + [f"joint_{b}_k8_sink1_rope" for b in bands]
        self.assertEqual(list(res["rungs"]), want)
        r0, r1 = res["rungs"]["oracle_text"], res["rungs"]["joint_all_full_rope"]
        self.assertEqual(r0["oracle_two_choice_solvability"]["n"], 18)
        self.assertEqual((r0["heldout"]["n"], r0["calib"]["n"]), (18, 6))
        self.assertEqual(r1["heldout"]["flips"], r0["heldout"]["flips"])
        for name in want[1:]:
            rung = res["rungs"][name]
            self.assertGreaterEqual(rung["kv_compression_ratio"], 1.0)
            self.assertEqual(rung["heldout_swapped"]["flips"], rung["heldout"]["anti_flips"])
            self.assertIn("p_value_nontie", rung["heldout"])
        self.assertEqual(res["rungs"]["joint_all_k8_zeroV_sink_rope"]["zero_v_sink"], True)
        self.assertEqual(res["rungs"]["joint_late14_k8_sink1_rope"]["attach_layers"], [0, 1, 2, 3])  # L = 4
        for fam, pos in res["positions"].items():
            M = pos["prefix_len"]
            for w in ("A", "B"):  # standalone per-world selections + per-world coverage
                p = pos[w]
                self.assertEqual(len(p["k8_sink1"]), min(8, M))
                self.assertEqual(len(p["k8_nosink"]), min(8, M))
                self.assertEqual(len(p["k4_sink1"]), min(4, M))
                self.assertEqual((p["k8_sink1"][0], p["k4_sink1"][0]), (0, 0))  # sink kept inside the budget
                self.assertTrue(all(0 <= q < M for q in p["k8_sink1"] + p["k8_nosink"]))
                self.assertTrue(1 <= p["drop_one_nonsink_dropped"] < M)
                self.assertIn("diff_covered_k8_sink1", p)
        self.assertEqual(set(res["heldout_diff_coverage"]),
                         {"drop_pos0", "drop_one_nonsink", "k8_sink1", "k8_nosink", "k4_sink1"})
        self.assertTrue(all(set(v) == {"A", "B"} for v in res["heldout_diff_coverage"].values()))
        tel = res["telemetry"]
        self.assertTrue({"active_s", "idle_s", "peak_vram_allocated_mb", "peak_vram_reserved_mb",
                         "peak_host_ram_used_gb", "guard"} <= set(tel))
        self.assertGreater(tel["active_s"], 0.0)
        self.assertGreater(tel["peak_host_ram_used_gb"], 0.0)
        self.assertIsNone(tel["peak_vram_allocated_mb"])  # CPU: CUDA never touched
        self.assertEqual(res["verdict"]["overall"], "LADDER_COMPLETE")
        self.assertEqual((res["verdict"]["promote"], res["verdict"]["swap_rule_is_directional_only"]), (False, True))
        # Forced rung-1 failure (positive tol below the ~1e-7 FP32 diff): rungs 0 + 1 still cover both splits,
        # rungs 2-4 are skipped, forwards restored.
        base = S._tiny_donor()
        sub = [p for p in S.PAIRS if p.split == "calib"][:2] + [p for p in S.PAIRS if p.split == "heldout"][:2]
        bad = S.run_ladder(base, tok.encode, sub, ks=(8, 4), equiv_tol=1e-300)
        json.dumps(bad)
        S._ladder_summary(bad)
        self.assertEqual(bad["verdict"]["overall"], "EQUIVALENCE_FAILED")
        self.assertEqual(list(bad["rungs"]), ["oracle_text", "joint_all_full_rope"])
        self.assertFalse(bad["equivalence"]["calib"]["passed"] or bad["equivalence"]["heldout"]["passed"])
        self.assertEqual(len(bad["equivalence"]["frame_diagnostic"]), 4)  # 2 calib pairs x 2 worlds
        self.assertEqual((bad["rungs"]["oracle_text"]["heldout"]["n"],
                          bad["rungs"]["oracle_text"]["oracle_two_choice_solvability"]["n"]), (2, 2))
        self.assertIn("telemetry", bad)
        self.assertTrue(all("forward" not in vars(layer.self_attn) for layer in base.model.layers))

    def test_ladder_rung1_gate_fails_closed_on_nonfinite_tol_and_sign(self):
        from atlas.benchmarks import eval_gated_reader_swap as S
        tok = S.WordHashTokenizer(4096)
        sub = [p for p in S.PAIRS if p.split == "calib"][:1]
        for t in (float("inf"), float("-inf"), float("nan"), 0.0, -1.0):
            with self.subTest(tol=t):
                with self.assertRaises(ValueError):
                    S.run_ladder(S._tiny_donor(), tok.encode, sub, equiv_tol=t)
                with self.assertRaises(ValueError):  # CLI fails closed before the smoke / any model load
                    S.main(["--mode", "ladder", "--smoke-tiny", f"--equiv-tol={t}"])
        ok = lambda **kw: {"d0": 1.0, "d1": 1.0, "logit_err": 1e-6, "finite": True, **kw}
        self.assertTrue(S._rung1_gate([ok(), ok()], 1e-3, 1)["passed"])
        # NaN logit tensors: the row is non-finite even when the deltas themselves look fine.
        ref = torch.zeros(8)
        ref[1] = 1.0
        got = ref.clone()
        got[5] = float("nan")
        row = S._rung1_row(ref, got, 1, 0)
        self.assertFalse(row["finite"])
        g = S._rung1_gate([ok(), row], 1e-3, 1)
        self.assertFalse(g["passed"] or g["all_finite"])
        # A trailing NaN margin / logit diff (Python max() would return the first element and hide it).
        self.assertEqual(max([1e-6, float("nan")]), 1e-6)
        for bad in (ok(d1=float("nan")), ok(d0=float("inf")), ok(logit_err=float("nan")), ok(finite=False)):
            g = S._rung1_gate([ok(), bad], 1e-3, 1)
            self.assertFalse(g["passed"] or g["all_finite"], bad)
        self.assertTrue(math.isnan(S._rung1_gate([ok(), ok(logit_err=float("nan"))], 1e-3, 1)["max_abs_logit_diff"]))
        # 3-way sign: zero vs negative is a mismatch (the old `> 0` test called both "non-positive").
        self.assertEqual([S._sign(x) for x in (-2.0, -0.0, 0.0, 3.0)], [-1, 0, 0, 1])
        zero = torch.zeros(8)  # d0 == 0 exactly
        neg = zero.clone()
        neg[0] += 1e-6  # d1 = lp[1] - lp[0] < 0, diff 1e-6 within tol
        row = S._rung1_row(zero, neg, 1, 0)
        self.assertEqual((row["d0"], row["d1"] < 0, row["finite"]), (0.0, True, True))
        g = S._rung1_gate([row], 1e-3, 1)
        self.assertLessEqual(g["max_abs_logit_diff"], 1e-3)
        self.assertFalse(g["passed"] or g["delta_signs_identical"])
        with self.assertRaises(ValueError):
            S._rung1_gate([ok()], float("inf"), 1)

    def test_ladder_standalone_world_selection_bands_and_fp32_delta(self):
        from atlas.benchmarks import eval_gated_reader_swap as S
        g = torch.Generator().manual_seed(3)
        world = lambda: {l: (torch.randn(1, 2, 9, 16, generator=g), torch.randn(1, 2, 9, 16, generator=g))
                         for l in range(4)}
        A, B = world(), world()
        pa = S._select_world_positions(A, 9, 4, sink_tokens=1)
        self.assertEqual((pa.dtype, pa.tolist(), pa.tolist()[0]), (torch.long, sorted(pa.tolist()), 0))
        self.assertEqual(len(pa), 4)
        sal = S._world_salience(A)
        top3 = torch.argsort(sal[1:], descending=True, stable=True)[:3] + 1
        self.assertEqual(pa.tolist(), sorted([0] + top3.tolist()))  # sink + top non-sink by A's own V-norm
        self.assertNotEqual(S._select_world_positions(B, 9, 4, sink_tokens=1).tolist(), [])
        self.assertEqual(len(S._select_world_positions(A, 9, 4, sink_tokens=0)), 4)
        # Deterministic tie-breaking (earlier wins), budget clamps, sink inside the budget.
        flat = {l: (torch.ones(1, 2, 9, 16), torch.ones(1, 2, 9, 16)) for l in range(2)}
        self.assertEqual(S._select_world_positions(flat, 9, 4, sink_tokens=1).tolist(), [0, 1, 2, 3])
        self.assertEqual(S._select_world_positions(flat, 9, 4, sink_tokens=0).tolist(), [0, 1, 2, 3])
        self.assertEqual(S._select_world_positions(A, 9, 2, sink_tokens=5).tolist(), [0, 1])
        self.assertEqual(S._select_world_positions(A, 1, 4, sink_tokens=1).tolist(), [0])
        self.assertEqual(len(S._select_world_positions(A, 9, 20, sink_tokens=1)), 9)
        # zeroV_sink: V at the retained pos-0 slot is zero on a private copy; K and the shared capture are intact.
        v0 = A[2][1][:, :, 0].clone()
        mem = S._joint_memory(A, 9, (0, 2), pa, zero_v_sink=True)
        plain = S._joint_memory(A, 9, (0, 2), pa)
        for l in (0, 2):
            (k, v), (kp, vp) = mem.native_kv[l], plain.native_kv[l]
            self.assertTrue(torch.all(v[:, :, 0] == 0) and torch.equal(v[:, :, 1:], vp[:, :, 1:]))
            self.assertTrue(torch.equal(k, kp) and torch.equal(k[:, :, 0], A[l][0][:, :, 0]))
        self.assertTrue(torch.equal(A[2][1][:, :, 0], v0))
        full_zero = S._joint_memory(A, 9, (2,), None, zero_v_sink=True)  # full prefix: shared capture still untouched
        self.assertTrue(torch.all(full_zero.native_kv[2][1][:, :, 0] == 0) and torch.equal(A[2][1][:, :, 0], v0))
        with self.assertRaises(ValueError):
            S._joint_memory(A, 9, (0,), torch.tensor([1, 3]), zero_v_sink=True)  # pos 0 not retained
        # Layer bands: exact geometry at L = 28 and L = 36.
        self.assertEqual(S._layer_bands(28), {
            "half": tuple(range(0, 28, 2)), "xi4": (3, 7, 11, 15, 19, 23, 27), "mid5": (7, 11, 15, 19, 23),
            "late5": tuple(range(23, 28)), "late10": tuple(range(18, 28)), "late14": tuple(range(14, 28))})
        self.assertEqual(S._layer_bands(36), {
            "half": tuple(range(0, 36, 2)), "xi4": (3, 7, 11, 15, 19, 23, 27, 31, 35), "mid5": (9, 14, 19, 24, 29),
            "late5": tuple(range(31, 36)), "late10": tuple(range(26, 36)), "late14": tuple(range(22, 36))})
        self.assertEqual(S._layer_bands(3)["xi4"], (0,))
        # Direct FP32 logit subtraction: exact on a BF16 near tie (no full-vocab log_softmax).
        logits = torch.zeros(151936, dtype=torch.bfloat16)
        logits[5], logits[7] = 30.0, 30.125
        self.assertEqual(S._delta_of(logits, 7, 5), 0.125)
        self.assertEqual(S._delta_of(logits, 5, 7), -0.125)
        lp = logits.double().log_softmax(-1)
        self.assertAlmostEqual(S._delta_of(logits, 7, 5), float(lp[7] - lp[5]), places=9)
        self.assertEqual(S._sign(S._delta_of(logits, 5, 5)), 0)

    def test_ladder_streams_one_pair_at_a_time_and_restores_hooks(self):
        from atlas.benchmarks import eval_gated_reader_swap as S
        import weakref
        tok = S.WordHashTokenizer(4096)
        sub = [p for p in S.PAIRS if p.split == "calib"][:2] + [p for p in S.PAIRS if p.split == "heldout"][:2]
        real = S.extract_attached_prerope_kv
        refs: list[weakref.ref] = []
        alive_at_capture: list[int] = []

        def tracked(*a, **kw):
            alive_at_capture.append(sum(r() is not None for r in refs))
            out = real(*a, **kw)
            refs.append(weakref.ref(next(iter(out[0].values()))[1]))
            return out

        base = S._tiny_donor()
        with mock.patch.object(S, "extract_attached_prerope_kv", tracked):
            res = S.run_ladder(base, tok.encode, sub, ks=(8, 4))
        self.assertEqual(res["verdict"]["overall"], "LADDER_COMPLETE")
        self.assertEqual(len(refs), 2 * 2 * len(sub))  # Pass 1 + Pass 2 re-capture, both worlds of every pair
        self.assertLessEqual(max(alive_at_capture), 1)  # only the same pair's other world can still be alive
        self.assertTrue(all(r() is None for r in refs))
        # Standalone per-world positions: world A's k_hi selection is reproducible from world A's capture alone.
        r = GatedLatentReader(base, d_atlas=8, attach_layers=tuple(range(base.config.num_hidden_layers)),
                              attachment_mode="joint", fixed_joint_bias=0.0).eval()
        try:
            for p in sub:
                pre = torch.tensor([S.split_prefix_suffix(tok.encode, p, "A")[0]])
                kv, M, _sel = real(r, pre, keep_slots=None, with_prefix_len=True)
                self.assertEqual(res["positions"][p.family]["A"]["k8_sink1"],
                                 S._select_world_positions(kv, M, 8, sink_tokens=1).tolist())
        finally:
            r.remove_hooks()
        # Changing ONLY world B's content (its slot word) never moves world A's selected positions in run_ladder.
        import dataclasses
        p0 = sub[2]
        alt = dataclasses.replace(p0, slot_b=" purple")
        self.assertNotEqual(tok.encode(alt.world_text("B")), tok.encode(p0.world_text("B")))
        res2 = S.run_ladder(S._tiny_donor(), tok.encode, sub[:2] + [alt] + sub[3:], ks=(8, 4))
        self.assertEqual(res2["positions"][p0.family]["A"], res["positions"][p0.family]["A"])
        self.assertNotEqual(res2["rungs"]["joint_all_k8_sink1_rope"]["heldout"]["delta_b"],
                            res["rungs"]["joint_all_k8_sink1_rope"]["heldout"]["delta_b"])  # B really changed
        # Every reader's hooks are restored on EQUIVALENCE_FAILED and on a watchdog abort in either pass.
        class _Trip:
            def __init__(self, prefix: str) -> None:
                self.prefix = prefix

            def __enter__(self):
                return self

            def __exit__(self, *exc) -> None:
                return None

            def checkpoint(self, label: str = "", **_kw) -> None:
                if label.startswith(self.prefix):
                    raise RuntimeError(f"Watchdog tripped before {label!r}")

            def pace(self, **_kw) -> None:
                return None

        for prefix in ("rung1_", "joint_all_full_unrotated_mem_k", "joint_late14_k8_sink1_rope"):
            with self.subTest(trip=prefix):
                base = S._tiny_donor()
                rt = S._Runtime("cpu")
                rt.guard = _Trip(prefix)
                with self.assertRaisesRegex(RuntimeError, "Watchdog tripped"):
                    S.run_ladder(base, tok.encode, sub, ks=(8, 4), runtime=rt)
                self.assertTrue(all("forward" not in vars(layer.self_attn) and
                                    not hasattr(layer.self_attn, "_atlas_joint_readers") for layer in base.model.layers))
        base = S._tiny_donor()
        bad = S.run_ladder(base, tok.encode, sub, ks=(8, 4), equiv_tol=1e-300)
        self.assertEqual(bad["verdict"]["overall"], "EQUIVALENCE_FAILED")
        self.assertTrue(all("forward" not in vars(layer.self_attn) for layer in base.model.layers))
        with self.assertRaises(ValueError):
            S.run_ladder(base, tok.encode, sub, ks=(8, 8))
        # Host RAM guard fails closed; the runtime tracks the peak.
        with mock.patch.object(S, "_host_ram_gb", return_value=(60.0, 3.0)), self.assertRaises(RuntimeError):
            S._check_host_ram()
        with mock.patch.object(S, "_host_ram_gb", return_value=(50.0, 30.0)), self.assertRaises(RuntimeError):
            S._check_host_ram()  # strict: exactly 50.0 GiB used fails closed
        with mock.patch.object(S, "_host_ram_gb", return_value=(49.99, 30.0)):
            self.assertEqual(S._check_host_ram(), 49.99)
        with mock.patch.object(S, "_host_ram_gb", return_value=(10.0, 30.0)):
            rt = S._Runtime("cpu")
            self.assertEqual(rt.check_ram(), 10.0)
            self.assertEqual(rt.telemetry()["peak_host_ram_used_gb"], 10.0)
        used, avail = S._host_ram_gb()
        self.assertTrue(used > 0 and avail > 0)

    def test_ladder_and_protocol_checkpoint_before_every_forward(self):
        from atlas.benchmarks import eval_gated_reader_swap as S
        events: list[tuple[str, str]] = []

        class _FakeGuard:  # in-memory watchdog: trips at the first checkpoint whose label starts with `trip`
            def __init__(self, trip: str | None) -> None:
                self.trip = trip

            def __enter__(self):
                return self

            def __exit__(self, *exc) -> None:
                return None

            def checkpoint(self, label: str = "", **_kw) -> None:
                events.append(("ckpt", label))
                if self.trip is not None and label.startswith(self.trip):
                    raise RuntimeError(f"Watchdog tripped before {label!r}")

            def pace(self, **_kw) -> None:
                return None

        def counted(real):
            def fn(*a, **kw):
                events.append(("fwd", ""))
                return real(*a, **kw)
            return fn

        def runtime(trip):
            rt = S._Runtime("cpu")
            rt.guard = _FakeGuard(trip)
            return rt

        tok = S.WordHashTokenizer(4096)
        sub = [p for p in S.PAIRS if p.split == "calib"][:1] + [p for p in S.PAIRS if p.split == "heldout"][:1]
        with mock.patch.object(S, "_last_logits", counted(S._last_logits)):
            res = S.run_ladder(S._tiny_donor(), tok.encode, sub, ks=(8, 4), runtime=runtime(None))
            self.assertEqual(res["verdict"]["overall"], "LADDER_COMPLETE")
            fwd = [i for i, e in enumerate(events) if e[0] == "fwd"]
            self.assertTrue(fwd and all(events[i - 1][0] == "ckpt" for i in fwd))  # every forward is checkpointed
            # A trip inside the compressed/layer sweep halts immediately: no forward after the tripping checkpoint.
            events.clear()
            base = S._tiny_donor()
            with self.assertRaisesRegex(RuntimeError, "Watchdog tripped"):
                S.run_ladder(base, tok.encode, sub, ks=(8, 4), runtime=runtime("joint_all_k4_sink1_rope"))
            self.assertEqual(events[-1][0], "ckpt")
            self.assertTrue(events[-1][1].startswith("joint_all_k4_sink1_rope"))
            self.assertTrue(all("forward" not in vars(layer.self_attn) for layer in base.model.layers))
        # Swap protocol: every trunk forward (ridge capture, native_memories capture, oracle/deltas/memory_none)
        # is preceded by a watchdog checkpoint.
        events.clear()
        from atlas.embed import HashingEncoder
        torch.manual_seed(0)
        reader = GatedLatentReader(S._tiny_donor(), d_atlas=32, attach_layers=(1, 2), use_null_slot=True).eval()
        enc = HashingEncoder(dim=32)
        vecs, _n = S.precompute_text_vectors(lambda texts: enc.encode_queries(list(texts)), sub)
        trunk = reader.base_model.model
        with mock.patch.object(trunk, "forward", counted(trunk.forward)):
            S.run_protocol(reader, tok.encode, vecs, sub, keep_slots=8, gate_grid=(0.5,), null_grid=(0.0,),
                           runtime=runtime(None), check_schema=False)
        fwd = [i for i, e in enumerate(events) if e[0] == "fwd"]
        self.assertTrue(fwd and all(events[i - 1][0] == "ckpt" for i in fwd))

    # ------------------------------------------------------------- Gate-3 swap benchmark smoke
    def test_swap_benchmark_smoke_tiny(self):
        from atlas.benchmarks import eval_gated_reader_swap as S
        self.assertAlmostEqual(S.sign_test_p(14, 18), 2 * 4048 / 2 ** 18, places=12)
        self.assertAlmostEqual(S.sign_test_p(14, 18), 0.031, places=3)
        self.assertEqual(S.min_significant_flips(18), 14)
        s = S.score_arm([1.0, 2.0, -1.0, 0.5], [-1.0, 3.0, -2.0, 0.5])
        self.assertEqual((s["flips"], s["ties"], s["n"]), (2, 1, 4))
        self.assertAlmostEqual(s["paired_acc"], 0.25)
        self.assertAlmostEqual(s["mean_margin_shift"], (2.0 - 1.0 + 1.0 + 0.0) / 4)
        tok = S.WordHashTokenizer(4096)
        rep = S.validate_pairs(S.PAIRS, tok.encode)
        self.assertEqual((rep["n_calib"], rep["n_heldout"], rep["token_problems"]), (6, 18, []))
        calib, held = [p for p in S.PAIRS if p.split == "calib"], [p for p in S.PAIRS if p.split == "heldout"]
        leak = list(S.PAIRS[:-1]) + [S.SwapPair(**{**held[-1].__dict__, "slot_a": calib[0].slot_a})]
        with self.assertRaises(ValueError):
            S.validate_pairs(leak)  # held-out slot word reused from calibration
        arm = lambda f, n=18: S.score_arm([1.0] * f + [-1.0] * (n - f), [-1.0] * n)  # f flips, f/n paired
        arms = {"memory_none": S.score_arm([0.0] * 18, [0.0] * 18), "random_bridge_control": arm(9),
                "native_kv_matched": arm(14), "ridge_512d_matched": arm(14)}
        self.assertEqual(S.verdict(arms, 15, 18)["overall"], "INVALID_PAIRS")  # oracle gate: >= 16/18 held-out
        self.assertEqual(S.verdict(arms, 16, 18)["per_arm"], {"native_kv_matched": "ADVANCE",
                                                              "ridge_512d_matched": "ADVANCE"})
        v = S.verdict({**arms, "native_kv_matched": arm(13), "random_bridge_control": arm(15)}, 18, 18)
        self.assertEqual((v["overall"], v["per_arm"]["ridge_512d_matched"]), ("KILL", "KILL"))  # 13/18; ridge <= random
        self.assertFalse(v["promote"])
        res = S.run_smoke_tiny()
        # Wall time is scheduler-sensitive under parallel CPU load: assert a finite positive duration only, with a
        # generous ceiling that still catches a runaway protocol.
        self.assertTrue(math.isfinite(res["seconds"]) and 0.0 < res["seconds"] < 10.0)
        json.dumps(res)  # the full report serializes (main() writes it after the expensive part)
        self.assertIn(res["verdict"]["overall"], ("ADVANCE", "KILL", "INVALID_PAIRS"))
        want = {"memory_none", "native_kv_matched", "native_kv_swapped", "ridge_512d_matched", "ridge_512d_swapped",
                "random_bridge_control", "native_kv_joint_ab_rope4_diag", "native_kv_shuffled_memory",
                "ridge_512d_shuffled_memory", "native_kv_fixed_position_control", "native_kv_joint_ab_diag"}
        self.assertEqual(set(res["arms"]), want)
        indep, fixed, joint = (S.NATIVE_SELECTION_LABEL[k] for k in ("independent", "fixed", "joint_ab"))
        for name in ("native_kv_matched", "native_kv_swapped", "native_kv_shuffled_memory"):
            self.assertEqual(res["arms"][name]["selection"], indep)
        self.assertEqual(res["arms"]["native_kv_fixed_position_control"]["selection"], fixed)
        for name in ("native_kv_joint_ab_diag", "native_kv_joint_ab_rope4_diag"):
            self.assertEqual((res["arms"][name]["selection"], res["arms"][name]["diagnostic_only"]), (joint, True))
        self.assertEqual(res["tuned"]["native_kv"]["selection"], indep)
        self.assertEqual(set(res["heldout_diff_coverage"]), {"independent", "fixed", "joint_ab"})
        held_fams = [p.family for p in S.PAIRS if p.split == "heldout"][:3]
        for arm_name in ("native_kv_shuffled_memory", "ridge_512d_shuffled_memory"):
            shuf = res["arms"][arm_name]
            self.assertEqual(shuf["n"], 3)
            self.assertEqual(sorted(shuf["shuffle_map"]), sorted(held_fams))
            self.assertEqual(sorted(shuf["shuffle_map"].values()), sorted(held_fams))  # a permutation...
            self.assertTrue(all(k != v for k, v in shuf["shuffle_map"].items()))  # ...with no fixed point
            self.assertTrue(S.derangement_ok(shuf["shuffle_map"], 3, held_fams))
        v = res["verdict"]
        if v["overall"] != "INVALID_PAIRS":
            self.assertEqual(v["promote"], any(v["qualification_pass"].values()))
            self.assertTrue(all(v["directional_pass"][k] or not v["qualification_pass"][k] for k in v["per_arm"]))
        none = res["arms"]["memory_none"]
        self.assertEqual((none["flips"], none["mean_margin_shift"], none["p_value_nontie"]), (0, 0.0, 1.0))
        gate = res["oracle_text"]["oracle_two_choice_solvability"]
        self.assertEqual((gate["n"], gate["required"]), (3, "16/18"))  # held-out pairs only, not calib + held
        m, w = res["arms"]["native_kv_matched"], res["arms"]["native_kv_swapped"]
        self.assertEqual(w["flips"], m["n"] - m["flips"] - m["ties"])  # derived label-crossed control
        for v in res["native_positions"].values():
            self.assertEqual(set(v["selections"]), {"independent", "fixed", "joint_ab"})
            for sel in v["selections"].values():
                self.assertTrue(all(len(sel["positions"][w]) == 8 for w in ("A", "B")))
            for sel in ("fixed", "joint_ab"):  # symmetric selections: identical positions in both worlds
                self.assertEqual(v["selections"][sel]["positions"]["A"], v["selections"][sel]["positions"]["B"])

    def test_swap_sign_tests_and_oracle_gate(self):
        from atlas.benchmarks import eval_gated_reader_swap as S
        none = S.score_arm([0.0] * 18, [0.0] * 18)  # memory_none: delta_A == delta_B by construction
        self.assertEqual((none["ties"], none["n_nontie"], none["p_value_nontie"], none["p_fixed18"]), (18, 0, 1.0, None))
        s14 = S.score_arm([1.0] * 14 + [-1.0] * 4, [-1.0] * 14 + [1.0] * 4)
        self.assertEqual((s14["flips"], s14["anti_flips"], s14["ties"], s14["n_nontie"]), (14, 4, 0, 18))
        self.assertAlmostEqual(s14["p_fixed18"], 0.0309, places=4)
        self.assertAlmostEqual(s14["p_value_nontie"], s14["p_fixed18"], places=12)
        mixed = S.score_arm([1.0] * 3 + [0.0] * 15, [0.0] * 18)  # 3 flips, 15 ties
        self.assertEqual((mixed["n_nontie"], mixed["p_fixed18"]), (3, None))
        self.assertAlmostEqual(mixed["p_value_nontie"], 0.25)
        self.assertEqual([S.oracle_gate_ok(k, 18) for k in (15, 16, 18)], [False, True, True])
        self.assertFalse(S.oracle_gate_ok(0, 0))
        for bad_solved, bad_n in ((19, 18), (-1, 18), (True, 18), (16.5, 18), (16, True), (16, 0)):
            self.assertFalse(S.oracle_gate_ok(bad_solved, bad_n), (bad_solved, bad_n))
        self.assertFalse(S.oracle_gate_ok(np.int8(2), np.int8(18)))  # Python widening avoids NumPy integer overflow
        arms = {"memory_none": none, "random_bridge_control": S.score_arm([1.0] * 9 + [-1.0] * 9, [-1.0] * 18),
                "native_kv_matched": s14, "ridge_512d_matched": s14}
        self.assertEqual(S.verdict(arms, 15, 18)["overall"], "INVALID_PAIRS")
        self.assertEqual(S.verdict(arms, 16, 18)["k_star"], 14)
        for bad in (float("nan"), float("inf"), float("-inf")):  # NaN would silently count as neither flip nor tie
            with self.assertRaisesRegex(ValueError, "non-finite"):
                S.score_arm([1.0] * 17 + [bad], [-1.0] * 18)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                S.score_arm([1.0] * 18, [bad] + [-1.0] * 17)

    def test_swap_promotion_requires_paired_floor_and_shuffled_memory_control(self):
        """Directional sensitivity (14 flips) never promotes alone: 1/18 paired accuracy built from 13 tiny margin
        nudges passes the swap rule but fails the 0.50 floor; a missing or matching shuffled control blocks too."""
        from atlas.benchmarks import eval_gated_reader_swap as S
        arm = lambda f, n=18: S.score_arm([1.0] * f + [-1.0] * (n - f), [-1.0] * n)  # f flips, f/n paired
        nudged = S.score_arm([1.0] + [-0.50] * 13 + [0.0] * 4, [-1.0] + [-0.51] * 13 + [0.001] * 4)
        self.assertEqual((nudged["flips"], nudged["anti_flips"]), (14, 4))
        self.assertAlmostEqual(nudged["paired_acc"], 1 / 18)
        self.assertGreater(nudged["mean_margin_shift"], 0.0)
        fams = [f"f{i}" for i in range(18)]
        smap = S.shuffled_memory_map(fams)
        indep = {"selection": S.NATIVE_SELECTION_LABEL["independent"]}
        ctrl = lambda f=0, m=smap: {**arm(f), "shuffle_map": dict(m), **indep}  # control with derangement provenance
        base = {"memory_none": S.score_arm([0.0] * 18, [0.0] * 18), "random_bridge_control": arm(9),
                "native_kv_shuffled_memory": ctrl(), "ridge_512d_shuffled_memory": ctrl(),
                "native_kv_fixed_position_control": {**arm(0), "selection": S.NATIVE_SELECTION_LABEL["fixed"]}}
        nudged = {**nudged, **indep}

        v = S.verdict({**base, "native_kv_matched": nudged, "ridge_512d_matched": arm(13)}, 18, 18)
        self.assertEqual((v["overall"], v["per_arm"]["native_kv_matched"]), ("ADVANCE", "ADVANCE"))  # directional
        self.assertTrue(v["directional_pass"]["native_kv_matched"])
        self.assertFalse(v["qualification"]["native_kv_matched"]["paired_floor_pass"])
        self.assertFalse(v["qualification_pass"]["native_kv_matched"])
        self.assertFalse(v["promote"])

        good = {**base, "native_kv_matched": {**arm(14), **indep}, "ridge_512d_matched": arm(13)}
        v = S.verdict(good, 18, 18)
        self.assertEqual((v["qualification_pass"]["native_kv_matched"], v["promote"]), (True, True))
        self.assertEqual(v["min_paired_accuracy"], 0.5)
        self.assertFalse(S.verdict(good, 18, 18, min_paired_accuracy=0.9)["promote"])  # 14/18 < 0.9
        no_ctrl = {k: a for k, a in good.items() if not k.endswith("_shuffled_memory")}
        v = S.verdict(no_ctrl, 18, 18)
        self.assertEqual((v["per_arm"]["native_kv_matched"], v["promote"]), ("ADVANCE", False))  # missing control
        self.assertFalse(S.verdict({**good, "native_kv_shuffled_memory": ctrl(14)}, 18, 18)["promote"])  # not above
        self.assertFalse(S.verdict(good, 15, 18)["promote"])  # INVALID_PAIRS never promotes
        self.assertTrue(S.verdict(good, 18, 18, heldout_families=fams)["promote"])
        for bad_floor in (0.0, 0.05, 0.49, 1.01):  # the preregistered 0.50 floor can only be raised
            with self.assertRaisesRegex(ValueError, "min_paired_accuracy"):
                S.verdict(good, 18, 18, min_paired_accuracy=bad_floor)
        # Reviewer bypass 1: 1/18 paired accuracy with a weakened floor never promotes (the floor is rejected).
        one = {**base, "native_kv_matched": nudged, "ridge_512d_matched": arm(13)}
        with self.assertRaisesRegex(ValueError, "min_paired_accuracy"):
            S.verdict(one, 18, 18, min_paired_accuracy=0.05)
        self.assertFalse(S.verdict(one, 18, 18, min_paired_accuracy=0.5)["promote"])
        # Reviewer bypass 2: a control without valid derangement provenance never promotes.
        fixed = dict(smap)
        a = fams[0]
        pre = next(k for k, v in smap.items() if v == a)
        fixed[a], fixed[pre] = a, smap[a]  # still a permutation, but f0 -> f0 is a fixed point
        self.assertEqual(sorted(fixed.values()), sorted(fams))
        rest = {k: v for k, v in smap.items() if k != fams[0]}
        invalid = {"missing": {**arm(0), **indep}, "empty": ctrl(m={}), "fixed_point": ctrl(m=fixed),
                   "short": ctrl(m=rest), "not_permutation": ctrl(m={k: fams[1] if k != fams[1] else fams[2]
                                                                       for k in fams})}
        for label, bad in invalid.items():
            with self.subTest(provenance=label):
                v = S.verdict({**good, "native_kv_shuffled_memory": bad}, 18, 18)
                self.assertFalse(v["qualification"]["native_kv_matched"]["shuffle_provenance_pass"])
                self.assertEqual((v["qualification_pass"]["native_kv_matched"], v["promote"]), (False, False))
        other = {f"g{i}": f"g{(i + 1) % 18}" for i in range(18)}  # a valid derangement of the WRONG families
        v = S.verdict({**good, "native_kv_shuffled_memory": ctrl(m=other)}, 18, 18, heldout_families=fams)
        self.assertFalse(v["promote"])
        m = S.shuffled_memory_map([f"f{i}" for i in range(18)])
        self.assertEqual(sorted(m.values()), sorted(m))
        self.assertTrue(all(k != v for k, v in m.items()))
        self.assertEqual(m, S.shuffled_memory_map([f"f{i}" for i in range(18)]))  # seeded, reproducible
        self.assertEqual(S.shuffled_memory_map(["only"]), {})

    def test_ridge_never_qualifies_below_the_random_bridge_paired_accuracy(self):
        """A ridge bridge solving 9/18 never qualifies over a random bridge solving 17/18, even when it beats the
        random control on flips (18 > 17) and margin shift and clears the 0.50 floor and the shuffled control."""
        from atlas.benchmarks import eval_gated_reader_swap as S
        # 18 flips, only 9 paired hits: 9 pairs (+1, -1) and 9 pairs (-0.5, -1) (a > b, but both prefer B).
        ridge = S.score_arm([1.0] * 9 + [-0.5] * 9, [-1.0] * 18)
        rnd = S.score_arm([0.01] * 17 + [-0.01], [-0.01] * 17 + [0.01])  # 17 tiny paired hits, 1 anti-flip
        self.assertEqual((ridge["flips"], rnd["flips"]), (18, 17))
        self.assertAlmostEqual(ridge["paired_acc"], 9 / 18)
        self.assertAlmostEqual(rnd["paired_acc"], 17 / 18)
        self.assertGreater(ridge["mean_margin_shift"], rnd["mean_margin_shift"])
        fams = [f"f{i}" for i in range(18)]
        smap = S.shuffled_memory_map(fams)
        ctrl = {**S.score_arm([-1.0] * 18, [-1.0] * 18), "shuffle_map": dict(smap)}  # 0/18 shuffled control
        none = S.score_arm([0.0] * 18, [0.0] * 18)
        arms = {"memory_none": none, "random_bridge_control": rnd, "native_kv_matched": none,
                "native_kv_shuffled_memory": ctrl, "ridge_512d_matched": ridge, "ridge_512d_shuffled_memory": ctrl}
        v = S.verdict(arms, 18, 18, heldout_families=fams)
        q = v["qualification"]["ridge_512d_matched"]
        self.assertTrue(v["directional_pass"]["ridge_512d_matched"])  # every pre-existing gate passes...
        self.assertTrue(q["paired_floor_pass"] and q["shuffled_control_pass"])
        self.assertFalse(q["random_bridge_control_pass"])  # ...but 9/18 <= 17/18 random
        self.assertAlmostEqual(q["random_bridge_paired_acc"], 17 / 18)
        self.assertEqual((v["qualification_pass"]["ridge_512d_matched"], v["promote"]), (False, False))
        # The same ridge arm promotes once it beats the random bridge's paired accuracy.
        weak_rnd = S.score_arm([0.01] * 8 + [-0.01] * 10, [-0.01] * 8 + [0.01] * 10)  # 8/18 paired
        v = S.verdict({**arms, "random_bridge_control": weak_rnd}, 18, 18, heldout_families=fams)
        self.assertEqual((v["qualification_pass"]["ridge_512d_matched"], v["promote"]), (True, True))

    def test_native_selection_is_independent_per_world_and_joint_ab_never_promotes(self):
        """Promoted native memory never peeks at the counterfactual world: perturbing ONLY world B's captured
        activations leaves world A's independent positions and K/V bit-identical (the joint A+B diagnostic's do
        change), and a verdict whose native arms carry joint A+B (or no) selection provenance, or that lacks the
        fixed-position control, never promotes however strong its numbers."""
        from atlas.benchmarks import eval_gated_reader_swap as S
        pair = next(p for p in S.PAIRS if p.split == "heldout")
        enc = S.WordHashTokenizer(4096).encode
        T, keep, H, D = len(enc(pair.world_text("A"))), 4, 2, 3
        self.assertEqual(T, len(enc(pair.world_text("B"))))
        self.assertGreater(T, keep + 2)
        g = torch.Generator().manual_seed(0)
        cap = {w: {l: (torch.randn(1, H, T, D, generator=g), torch.rand(1, H, T, D, generator=g) + 0.5)
                   for l in (1, 2)} for w in ("A", "B")}
        rev = {w: {} for w in ("A", "B")}
        reader = SimpleNamespace(base_model=torch.nn.Linear(1, 1))

        def run(capture):
            worlds = iter(("A", "B"))  # native_memories captures world A, then world B
            with mock.patch.object(S, "extract_attached_prerope_kv", lambda r, ids, keep_slots=None: (
                    {l: (k.clone(), v.clone()) for l, (k, v) in capture[next(worlds)].items()},)):
                return S.native_memories(reader, enc, pair, keep)

        mems0, info0 = run(cap)
        # World B: boost the V-norm of the positions world A ranks LOWEST, so B's own top-k (and the joint) move.
        sal_a = S._world_salience(cap["A"])
        low = torch.argsort(sal_a)[:keep]
        capB = {l: (k.clone(), v.clone()) for l, (k, v) in cap["B"].items()}
        for _k, v in capB.values():
            v[:, :, low] *= 50.0
        mems1, info1 = run({"A": cap["A"], "B": capB})
        sel0, sel1 = info0["selections"], info1["selections"]
        self.assertEqual(sel0["independent"]["positions"]["A"], sel1["independent"]["positions"]["A"])
        self.assertEqual(sel0["independent"]["positions"]["A"],
                         S._select_world_positions(cap["A"], T, keep, sink_tokens=0).tolist())
        for l in (1, 2):
            for i in (0, 1):
                self.assertTrue(torch.equal(mems0["independent"]["A"].native_kv[l][i],
                                            mems1["independent"]["A"].native_kv[l][i]))
        self.assertNotEqual(sel1["independent"]["positions"]["B"], sel0["independent"]["positions"]["B"])
        self.assertNotEqual(sel0["joint_ab"]["positions"]["A"], sel1["joint_ab"]["positions"]["A"])  # peeks at B
        self.assertEqual(sel0["fixed"]["positions"], sel1["fixed"]["positions"])  # content-blind
        self.assertEqual(sel0["fixed"]["positions"]["A"], sel0["fixed"]["positions"]["B"])

        arm = lambda f, n=18: S.score_arm([1.0] * f + [-1.0] * (n - f), [-1.0] * n)
        fams = [f"f{i}" for i in range(18)]
        smap = S.shuffled_memory_map(fams)
        lab = S.NATIVE_SELECTION_LABEL
        strong = {**arm(18), "selection": lab["independent"]}
        arms = {"memory_none": S.score_arm([0.0] * 18, [0.0] * 18), "random_bridge_control": arm(9),
                "ridge_512d_matched": arm(13), "ridge_512d_shuffled_memory": {**arm(0), "shuffle_map": dict(smap)},
                "native_kv_matched": strong,
                "native_kv_shuffled_memory": {**arm(0), "shuffle_map": dict(smap), "selection": lab["independent"]},
                "native_kv_fixed_position_control": {**arm(18), "selection": lab["fixed"]},
                "native_kv_joint_ab_diag": {**arm(18), "selection": lab["joint_ab"], "diagnostic_only": True}}
        v = S.verdict(arms, 18, 18, heldout_families=fams)
        self.assertEqual((v["qualification_pass"]["native_kv_matched"], v["promote"]), (True, True))
        self.assertNotIn("native_kv_joint_ab_diag", v["qualification_pass"])  # never a promotion candidate
        self.assertEqual(v["qualification"]["native_kv_matched"]["fixed_position_paired_acc"], 1.0)
        joint_as_matched = {**arms, "native_kv_matched": {**strong, "selection": lab["joint_ab"]}}
        joint_shuffled = {**arms, "native_kv_shuffled_memory": {**arms["native_kv_shuffled_memory"],
                                                                 "selection": lab["joint_ab"]}}
        unlabeled = {**arms, "native_kv_matched": arm(18)}
        no_fixed = {k: a for k, a in arms.items() if k != "native_kv_fixed_position_control"}
        bad_fixed = {**arms, "native_kv_fixed_position_control": {**arm(18), "selection": lab["joint_ab"]}}
        short_fixed = {**arms, "native_kv_fixed_position_control": {**arm(17, 17), "selection": lab["fixed"]}}
        scalar_only = {k: value for k, value in arm(18).items() if k not in {"delta_a", "delta_b"}}
        bare = {**scalar_only, "selection": lab["fixed"]}  # valid-looking aggregate, no raw margin evidence
        unscored = {f"fixed_acc_{t}": {**arms, "native_kv_fixed_position_control": {**bare, **x}}
                    for t, x in (("missing", {}), ("none", {"paired_acc": None}), ("bool", {"paired_acc": True}),
                                 ("nan", {"paired_acc": float("nan")}), ("inf", {"paired_acc": float("inf")}),
                                 ("neg", {"paired_acc": -0.1}), ("over", {"paired_acc": 1.5}),
                                 ("inconsistent_raw", {**arm(18), "paired_acc": 0.5}))}
        bad_shuffle_scores = {
            f"shuffle_acc_{label}": {**arms, "native_kv_shuffled_memory":
                                     {**arms["native_kv_shuffled_memory"], "paired_acc": bad}}
            for label, bad in (("negative", -1.0), ("boolean", False), ("nan", float("nan")), ("over", 1.1))}
        bad_baseline = {**arms, "memory_none": {**arms["memory_none"], "paired_acc": float("nan")}}
        short_none = {**arms, "memory_none": S.score_arm([0.0], [0.0])}
        impossible_hits = {**arms, "native_kv_matched": {**strong, "flips": 14, "paired_acc": 1.0}}
        only_joint = {k: a for k, a in arms.items() if k != "native_kv_matched"}
        for label, bad in (("joint_as_matched", joint_as_matched), ("joint_shuffled", joint_shuffled),
                           ("unlabeled", unlabeled), ("no_fixed", no_fixed), ("bad_fixed", bad_fixed),
                           ("short_fixed", short_fixed), *unscored.items(), *bad_shuffle_scores.items(),
                           ):
            with self.subTest(case=label):
                v = S.verdict(bad, 18, 18, heldout_families=fams)
                self.assertTrue(v["directional_pass"]["native_kv_matched"])  # the numbers alone would pass
                self.assertEqual((v["qualification_pass"]["native_kv_matched"], v["promote"]), (False, False))
        bad = S.verdict(bad_baseline, 18, 18, heldout_families=fams)
        self.assertEqual((bad["directional_pass"]["native_kv_matched"], bad["promote"]), (False, False))
        for label, bad in (("short_none", short_none), ("impossible_hits", impossible_hits)):
            with self.subTest(case=label):
                v = S.verdict(bad, 18, 18, heldout_families=fams)
                self.assertEqual((v["directional_pass"]["native_kv_matched"], v["promote"]), (False, False))
        weak_random = {**arms, "random_bridge_control": S.score_arm([0.0], [0.0])}
        weak_random["ridge_512d_matched"] = S.score_arm([1.0] * 14 + [-1.0] * 4, [-1.0] * 18)
        v = S.verdict(weak_random, 18, 18, heldout_families=fams)
        self.assertFalse(v["qualification_pass"]["ridge_512d_matched"])
        bad_ridge = {**arms, "ridge_512d_matched": {**arms["ridge_512d_matched"], "n": 1}}
        v = S.verdict(bad_ridge, 18, 18, heldout_families=fams)
        self.assertEqual((v["directional_pass"]["ridge_512d_matched"],
                          v["qualification_pass"]["ridge_512d_matched"]), (False, False))
        malformed_native = {**arms, "native_kv_matched": {k: v for k, v in arms["native_kv_matched"].items()
                                                           if k != "n"}}
        v = S.verdict(malformed_native, 18, 18, heldout_families=fams)
        self.assertEqual((v["directional_pass"]["native_kv_matched"],
                          v["qualification_pass"]["native_kv_matched"]), (False, False))
        near_tie = {**arms, "native_kv_shuffled_memory":
                    {**S.score_arm([1.0] * 18, [-1.0] * 18), "shuffle_map": dict(smap),
                     "selection": lab["independent"], "paired_acc": 1.0 - 5e-13}}
        v = S.verdict(near_tie, 18, 18, heldout_families=fams)
        self.assertTrue(v["directional_pass"]["native_kv_matched"])
        self.assertFalse(v["qualification_pass"]["native_kv_matched"])  # 18 hits do not beat 18 hits by float noise
        with self.assertRaises(KeyError):  # a joint A+B diagnostic alone is not a native arm at all
            S.verdict(only_joint, 18, 18, heldout_families=fams)

    def test_donor_load_refuses_without_host_ram_headroom(self):
        """Both donor loads go through load_donor_with_headroom: at 49 GB used + an 8.5 GB BF16 donor estimate the
        loader is never called; a post-load reading over the ceiling drops the donor and fails closed."""
        from atlas.benchmarks import eval_gated_reader_swap as S
        from atlas.benchmarks import eval_neighbor_ctx_kv as N
        calls: list[str] = []

        def load():
            calls.append("load")
            return torch.nn.Linear(2, 2)

        with tempfile.TemporaryDirectory() as d:  # no weight files: HOST_LOAD_FALLBACK_GB (8.5 GB) on CUDA
            with mock.patch.object(N, "_host_ram_gb", return_value=(49.0, 10.0)):
                with self.assertRaisesRegex(RuntimeError, "fail-closed before from_pretrained"):
                    S.load_donor_with_headroom(load, d, "cuda", torch.bfloat16)
            self.assertEqual(calls, [])  # refused BEFORE the load
            # Preserve the free-RAM floor after the estimated load, even when the total-used ceiling passes.
            with mock.patch.object(N, "_host_ram_gb", return_value=(32.0, 6.0)):
                with self.assertRaisesRegex(RuntimeError, "projected used <"):
                    S.load_donor_with_headroom(load, d, "cuda", torch.bfloat16)
            self.assertEqual(calls, [])
            readings = iter([(10.0, 40.0), (50.5, 4.0)])  # admitted before, over the ceiling right after
            with mock.patch.object(N, "_host_ram_gb", return_value=next(readings)):
                with mock.patch.object(S, "_host_ram_gb", side_effect=lambda: next(readings)):
                    with self.assertRaisesRegex(RuntimeError, "host RAM 50.5 GB used"):
                        S.load_donor_with_headroom(load, d, "cuda", torch.bfloat16)
            self.assertEqual(calls, ["load"])
            with mock.patch.object(N, "_host_ram_gb", return_value=(10.0, 40.0)):
                with mock.patch.object(S, "_host_ram_gb", return_value=(12.0, 38.0)):
                    base, ram = S.load_donor_with_headroom(load, d, "cuda", torch.bfloat16)
            self.assertIsInstance(base, torch.nn.Linear)
            self.assertEqual((ram["host_ram_before_load_gb"], ram["host_ram_after_load_gb"]), (10.0, 12.0))
        src = inspect.getsource(S.main) + inspect.getsource(S._main_ladder)
        self.assertEqual(src.count("load_donor_with_headroom("), 2)  # both donor loads are RAM-admitted
        self.assertEqual(src.count("from_pretrained(str(model_dir), dtype="), 2)  # ...and no other donor load

    def test_ladder_pass2_non_finite_margin_fails_closed(self):
        from atlas.benchmarks import eval_gated_reader_swap as S
        tok = S.WordHashTokenizer(4096)
        sub = [p for p in S.PAIRS if p.split == "calib"][:1] + [p for p in S.PAIRS if p.split == "heldout"][:1]
        phase = {"pass2": False}

        class _Guard:  # flags Pass 2 by its rung-name checkpoint labels; never trips
            def __enter__(self):
                return self

            def __exit__(self, *exc) -> None:
                return None

            def checkpoint(self, label: str = "", **_kw) -> None:
                phase["pass2"] = phase["pass2"] or label.startswith("joint_")

            def pace(self, **_kw) -> None:
                return None

        real_delta = S._delta_of
        rt = S._Runtime("cpu")
        rt.guard = _Guard()
        with mock.patch.object(S, "_delta_of", lambda *a: float("nan") if phase["pass2"] else real_delta(*a)):
            with self.assertRaisesRegex(RuntimeError, r"non-finite margin in rung=joint_\S+ family=\S+ world=A: nan"):
                S.run_ladder(S._tiny_donor(), tok.encode, sub, ks=(8, 4), equiv_tol=1e3, runtime=rt)
        self.assertTrue(phase["pass2"])

    def test_fused_sdpa_preflight_shapes_on_cpu(self):
        from atlas.benchmarks import eval_gated_reader_swap as S
        S._fused_sdpa_preflight(S._tiny_donor().config, device="cpu")  # GQA shapes + mask build; math backend

    def test_swap_outputs_are_guarded_before_model_or_gpu_work(self):
        from atlas.benchmarks import eval_gated_reader_swap as S
        for mode in ("swap", "ladder"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                out = os.path.join(directory, "already-existing.json")
                with open(out, "x", encoding="utf-8") as fh:
                    fh.write("keep")
                with self.assertRaisesRegex(ValueError, "already exists"):
                    S.main(["--mode", mode, "--device", "cuda", "--out", out])
                with open(out, encoding="utf-8") as fh:
                    self.assertEqual(fh.read(), "keep")

    def test_swap_gpu_session_uses_canonical_cuda_admission(self):
        from atlas import gpu_guard
        from atlas.benchmarks import eval_gated_reader_swap as S
        src = inspect.getsource(S)
        for gone in ("O_EXCL", "LOCAL_GPU_LOCK", "OUR_LEASE", "_set_our_lease", "_check_peer_leases",
                     "_bridge_lease_mutex", "_acquire_local_gpu_lock"):
            self.assertNotIn(gone, src)  # no bespoke lease or lock creation remains
        events: list[tuple] = []

        @contextlib.contextmanager
        def admission(device, **kw):
            events.append(("enter", device))
            try:
                yield 3  # GPU telemetry index of the admitted device
            finally:
                events.append(("exit",))

        tel = {"temp_c": 60.0, "used": 0}
        telemetry = lambda gpu_index: SimpleNamespace(vram_total_mib=16384, vram_used_mib=tel["used"],
                                                      ac_online=True, temp_c=tel["temp_c"], gpu_index=gpu_index)
        with mock.patch.object(gpu_guard, "cuda_admission", admission), \
                mock.patch.object(gpu_guard, "query_gpu_telemetry", side_effect=telemetry) as q:
            with S.gpu_session("t") as admit:
                self.assertEqual(events, [("enter", "cuda")])  # held from entry, before any donor load
                self.assertEqual(admit(1), 3)
            self.assertEqual(q.call_args.kwargs, {"gpu_index": 3})
            self.assertEqual(events[-1], ("exit",))
            for temp, used, pat in ((90.0, 0, "C > 70"), (60.0, 16000, "free VRAM")):
                tel.update(temp_c=temp, used=used)
                with self.subTest(pat=pat), self.assertRaisesRegex(RuntimeError, pat):
                    with S.gpu_session("t") as admit:
                        admit(1)
                self.assertEqual(events[-1], ("exit",))  # released on any startup failure

    def test_swap_clear_exc_chain_frees_cause_and_context_frames(self):
        import gc
        import weakref

        from atlas.benchmarks import eval_gated_reader_swap as S
        Buf, refs = type("Buf", (), {}), []

        def inner():  # buffer pinned only by this frame, reachable via __cause__ -> __context__ tracebacks
            buf = Buf(); refs.append(weakref.ref(buf)); raise ValueError("inner")

        def middle():
            buf = Buf(); refs.append(weakref.ref(buf))
            try:
                inner()
            except ValueError:
                raise KeyError("middle")  # __context__ = ValueError

        try:
            try:
                middle()
            except KeyError as e:
                raise RuntimeError("top") from e  # __cause__ = KeyError
        except RuntimeError as exc:
            top = exc
        gc.collect()
        self.assertTrue(all(r() is not None for r in refs))  # pinned before clearing
        S._clear_exc_chain(top)
        gc.collect()
        self.assertEqual([r() for r in refs], [None, None])


class Gemma4JointTest(unittest.TestCase):
    """Tiny Gemma-4 donors (PLE, proportional partial RoPE 0.25, sliding_window 8, KV sharing): globals [1, 4, 6, 8],
    producers [1, 4] (only 4 stores full-length KV) and KV-shared consumers 6, 8 -> 4."""

    PRE, SUF, SW = 40, 10, 8  # prefix and suffix both longer than sliding_window

    @classmethod
    def setUpClass(cls) -> None:
        import atlas.benchmarks.probe_gemma4_oracle_and_sdpa as P4

        cls.P4 = P4
        cls.lm = P4.tiny_gemma4_stage0(sliding_window=cls.SW)
        g = torch.Generator().manual_seed(1)
        cls.pre = torch.randint(3, 4096, (1, cls.PRE), generator=g)
        cls.suf = torch.randint(3, 4096, (1, cls.SUF), generator=g)

    def _reader(self, model=None, layers=None, **kw):
        m = copy.deepcopy(self.lm) if model is None else model
        kw.setdefault("attachment_mode", "joint")
        kw.setdefault("fixed_joint_bias", 0.0)
        return GatedLatentReader(m, D_ATLAS, attach_layers=layers or self.P4.global_layers(m), **kw).eval()

    def _mem(self, r, pre=None, **kw):
        kv, M, sel = extract_attached_prerope_kv(r, self.pre if pre is None else pre, keep_slots=None,
                                                 with_prefix_len=True)
        return kv, LatentMemoryInput(native_kv=kv, slot_positions=sel[0], prefix_len=M, **kw)

    def _cache(self, r):
        return DynamicCache(config=GR._text_config(r.base_model))

    def _parity(self, r, mem, steps=4):
        """Suffix-only injection vs masked stock [prefix + suffix] teacher-forced on the injected greedy tokens, at
        (a) the last suffix position + `steps` DynamicCache(config) decodes and (b) every suffix + decode position
        (cache-free) -> (max |logit diff| over both, greedy match on both)."""
        cache, x, got, toks = self._cache(r), self.suf, [], []
        n_all = self.SUF + steps
        with torch.no_grad():
            for _ in range(steps + 1):
                lg = r(input_ids=x, past_key_values=cache, use_cache=True, memory=mem).logits[0, -1]
                got.append(lg)
                toks.append(lg.argmax())
                x = toks[-1].view(1, 1)
            tail = torch.cat([self.suf, torch.stack(toks[:steps]).view(1, -1)], 1)
            seq = torch.cat([self.pre, tail], 1)
            with self.P4.sliding_suffix_blocked(r.base_model, self.PRE):
                ref = r.base_model(input_ids=seq, use_cache=False, logits_to_keep=n_all).logits[0]
            every = r(input_ids=tail, use_cache=False, logits_to_keep=n_all, memory=mem).logits[0]
        dec = ref[self.SUF - 1:]
        d = max(_maxdiff(torch.stack(got), dec), _maxdiff(every, ref))
        return d, bool(torch.equal(torch.stack(toks), dec.argmax(-1)) and torch.equal(every.argmax(-1), ref.argmax(-1)))

    def test_gemma4_wrappers_attach_memory_none_exact_and_scope_guards(self):
        from transformers.models.gemma4 import Gemma4Config, Gemma4ForConditionalGeneration

        tc = self.P4.tiny_gemma4_config(layer_types=self.P4.TINY_STAGE0_LAYERS, num_kv_shared_layers=4,
                                        sliding_window=self.SW)
        torch.manual_seed(0)
        cg = Gemma4ForConditionalGeneration(Gemma4Config(text_config=tc.to_dict(), vision_config=None,
                                                         audio_config=None)).eval()
        cat = torch.cat([self.pre, self.suf], 1)
        for model in (copy.deepcopy(self.lm), cg):
            with torch.no_grad():
                want = model(input_ids=cat, use_cache=False).logits  # untouched donor
            r = self._reader(model)
            self.assertIs(GR._decoder_layers(model), GR._text_trunk(model).layers)
            self.assertEqual((r.attach_layers, r.kv_producers), ((1, 4, 6, 8), (1, 4)))
            self.assertEqual(dict(r.kv_producer_for), {1: 1, 4: 4, 6: 4, 8: 4})
            with self.assertRaises(TypeError):
                r.kv_producer_for[6] = 6  # read-only
            with torch.no_grad():
                self.assertEqual(_maxdiff(r(input_ids=cat, memory=None, use_cache=False).logits, want), 0.0)
                cache = self._cache(r)
                self.assertEqual(_maxdiff(r(input_ids=cat, past_key_values=cache, use_cache=True).logits, want), 0.0)
            d, greedy = self._parity(r, self._mem(r)[1])
            self.assertLessEqual(d, 1e-4)
            self.assertTrue(greedy)
        self.assertIs(GR._text_trunk(cg), cg.model.language_model)
        # Scope guards (fail closed).
        for kw in (dict(attachment_mode="additive", fixed_joint_bias=None), dict(fixed_joint_bias=None),
                   dict(layers=(6, 8)), dict(layers=(0, 1, 4))):  # additive, trainable bias, orphan consumer, sliding
            with self.assertRaises(ValueError):
                self._reader(**kw)
        r = self._reader()
        kv, _ = self._mem(r)
        bad = (LatentMemoryInput(global_slots=torch.randn(3, D_ATLAS)),                   # bridged slots
               LatentMemoryInput(native_kv={6: kv[4]}),                                    # consumer key
               LatentMemoryInput(native_kv={4: (kv[4][0][..., :16], kv[4][1][..., :16])}))  # wrong head_dim
        for mem in bad:
            with self.assertRaises(ValueError):
                r.prepare_memory(mem)
        q = GatedLatentReader(Qwen3ForCausalLM(_config()).eval(), D_ATLAS, attach_layers=(2, 4), attachment_mode="joint")
        self.assertEqual((q.kv_producers, dict(q.kv_producer_for)), ((2, 4), {2: 2, 4: 4}))  # Qwen3: identity

    def test_gemma4_masked_stock_parity_controls_and_consumer_aliasing(self):
        r = self._reader()
        kv, mem = self._mem(r)
        d, greedy = self._parity(r, mem)
        self.assertLessEqual(d, 1e-4)
        self.assertTrue(greedy)
        cat = torch.cat([self.pre, self.suf], 1)
        with torch.no_grad():
            with self.P4.sliding_suffix_blocked(r.base_model, self.PRE):
                masked = r.base_model(input_ids=cat, use_cache=False).logits[:, self.PRE:]
            stock = r.base_model(input_ids=cat, use_cache=False).logits[:, self.PRE:]
            self.assertGreater(_maxdiff(masked, stock), 1e-3)  # the intervention is not a no-op
            self.assertGreater(_maxdiff(r(input_ids=self.suf, use_cache=False).logits, masked), 1e-3)
        # Would-fail controls: producers-only attach (consumers skip memory) and unrotated memory break parity.
        rp = self._reader(layers=(1, 4))
        self.assertGreater(self._parity(rp, self._mem(rp)[1])[0], 1e-3)
        rn = self._reader(memory_rope_mode="none")
        self.assertGreater(self._parity(rn, self._mem(rn)[1])[0], 1e-3)
        # One rotation per geometry with the producer's layer_type; consumers alias the SAME rotated tensors.
        rot = GR._text_trunk(r.base_model).rotary_emb
        with mock.patch.object(rot, "forward", wraps=rot.forward) as fwd, torch.no_grad():
            cache = r.prepare_memory(mem)
        self.assertEqual(fwd.call_count, 1)
        self.assertEqual(fwd.call_args.kwargs, {"layer_type": "full_attention"})
        self.assertEqual(sorted(cache.kv), [1, 4, 6, 8])
        self.assertIs(cache.kv[6], cache.kv[4])
        self.assertTrue(cache.kv[8][0] is cache.kv[4][0] and cache.kv[8][1] is cache.kv[4][1])
        self.assertIsNot(cache.kv[4][0], cache.kv[1][0])

    def test_gemma4_gradient_flows_through_shared_consumers_into_producer_leaves(self):
        def grads(layers):
            r = self._reader(layers=layers)
            kv, mem = self._mem(r)
            leaves = {l: (k.clone().requires_grad_(True), v.clone().requires_grad_(True)) for l, (k, v) in kv.items()}
            m = LatentMemoryInput(native_kv=leaves, slot_positions=mem.slot_positions, prefix_len=mem.prefix_len)
            loss = r(input_ids=self.suf, memory=m, use_cache=False).logits.float().pow(2).mean()
            loss.backward()
            return {l: (k.grad, v.grad) for l, (k, v) in leaves.items()}

        full, prod_only = grads(None), grads((1, 4))
        for l in (1, 4):
            for g in full[l]:
                self.assertTrue(g is not None and bool(torch.isfinite(g).all()) and float(g.abs().max()) > 0)
        # Layer 4's leaves also receive consumer (6, 8) gradient; layer 1 has no consumers but sees their downstream.
        self.assertGreater(_maxdiff(full[4][0], prod_only[4][0]), 1e-6)
        self.assertGreater(_maxdiff(full[4][1], prod_only[4][1]), 1e-6)

    def test_gemma4_tied_kv_extraction_and_joint_parity(self):
        m = self.P4.tiny_gemma4(0, layer_types=self.P4.TINY_STAGE0_LAYERS, num_kv_shared_layers=4,
                                attention_k_eq_v=True, num_global_key_value_heads=2, sliding_window=self.SW)
        attn = m.model.layers[4].self_attn
        self.assertIsNone(attn.v_proj)
        raw = {}
        h = attn.k_proj.register_forward_hook(lambda _m, _a, out: raw.__setitem__("k", out.detach()))
        with torch.no_grad():
            m(input_ids=self.pre, use_cache=False)
        h.remove()
        r = self._reader(m)
        kv, mem = self._mem(r)
        k_raw = raw["k"].view(1, self.PRE, -1, attn.head_dim)
        self.assertEqual(tuple(kv[4][0].shape), (1, 2, self.PRE, 32))  # H_kv = num_global_key_value_heads
        with torch.no_grad():
            self.assertEqual(_maxdiff(kv[4][0], attn.k_norm(k_raw).transpose(1, 2)), 0.0)
            self.assertEqual(_maxdiff(kv[4][1], attn.v_norm(k_raw).transpose(1, 2)), 0.0)  # V = v_norm(raw K)
        d, greedy = self._parity(r, mem)
        self.assertLessEqual(d, 1e-4)
        self.assertTrue(greedy)

    def test_gemma4_chunked_vs_one_shot_extraction(self):
        r = self._reader()
        one, sel = extract_attached_prerope_kv(r, self.pre, keep_slots=None)
        self.assertEqual(sorted(one), [1, 4])  # producers only, never consumers
        for cs in (7, 8, 9):  # chunk boundaries below / at / above sliding_window
            chunk, sel2 = extract_attached_prerope_kv(r, self.pre, keep_slots=None, chunk_size=cs)
            self.assertTrue(torch.equal(sel, sel2))
            for l in one:
                for a, b in zip(one[l], chunk[l]):
                    self.assertEqual(a.shape, b.shape)
                    self.assertLessEqual(_maxdiff(a, b), 1e-4)  # same capture path; SDPA blocking differs (~1e-5)
        with self.assertRaises(ValueError):
            extract_attached_prerope_kv(r, self.pre, keep_slots=8)  # v_norm makes V-norm salience constant
        with self.assertRaises(ValueError):
            extract_attached_prerope_kv(r, self.pre, torch.cat([torch.zeros(1, 2), torch.ones(1, self.PRE - 2)], 1)
                                        .long(), keep_slots=None, chunk_size=7)  # padded rows: one-shot only
        kv7, _ = extract_attached_prerope_kv(r, self.pre, keep_slots=None, chunk_size=7)
        mem = LatentMemoryInput(native_kv=kv7, slot_positions=sel[0], prefix_len=self.PRE)
        d, greedy = self._parity(r, mem)
        self.assertLessEqual(d, 1e-4)
        self.assertTrue(greedy)

    def test_gemma4_hybrid_cache_rollback_after_eviction_binding_and_guards(self):
        r = self._reader()
        kv, mem = self._mem(r)
        g = torch.Generator().manual_seed(5)
        long, tok = torch.randint(3, 4096, (1, 20), generator=g), torch.randint(3, 4096, (1, 1), generator=g)
        with torch.no_grad():
            ref_cache = self._cache(r)
            r(input_ids=long, past_key_values=ref_cache, use_cache=True, memory=mem)
            want = r(input_ids=tok, past_key_values=ref_cache, use_cache=True, memory=mem).logits
            cache = self._cache(r)
            r(input_ids=long, past_key_values=cache, use_cache=True, memory=mem)
        sw = int(GR._text_config(r.base_model).sliding_window)
        sliding = [l for l in cache.layers if type(l).__name__ == "DynamicSlidingWindowLayer"]
        self.assertTrue(sliding and all(l.keys.shape[-2] == sw - 1 for l in sliding))  # evicted past the window
        self.assertEqual(cache.get_seq_length(), 20)  # logical length survives eviction
        snap = [(l, l.keys, l.values, getattr(l, "cumulative_length", None), l.get_mask_sizes(1)) for l in cache.layers]

        def boom(*_a):
            raise RuntimeError("late failure")

        h = r.base_model.model.layers[8].register_forward_hook(boom)  # after every producer updated the cache
        with self.assertRaises(RuntimeError), torch.no_grad():
            r(input_ids=tok, past_key_values=cache, use_cache=True, memory=mem)
        h.remove()
        for l, k, v, cum, sizes in snap:
            self.assertTrue(l.keys is k and l.values is v)
            self.assertEqual((getattr(l, "cumulative_length", None), l.get_mask_sizes(1)), (cum, sizes))
        self.assertEqual(cache.get_seq_length(), 20)
        with torch.no_grad():
            self.assertEqual(_maxdiff(r(input_ids=tok, past_key_values=cache, use_cache=True, memory=mem).logits,
                                      want), 0.0)  # retry parity
        # Binding: memory=None, different memory, and a donor-prefilled cache past the window all fail closed.
        other = self._mem(r, pre=torch.randint(3, 4096, (1, self.PRE), generator=g))[1]
        donor = self._cache(r)
        with torch.no_grad():
            r(input_ids=long, past_key_values=donor, use_cache=True)
        self.assertEqual(donor.get_seq_length(), 20)
        for kw in (dict(past_key_values=cache, memory=None), dict(past_key_values=cache, memory=other),
                   dict(past_key_values=donor, memory=mem)):
            with self.assertRaises(ValueError), torch.no_grad():
                r(input_ids=tok, use_cache=True, **kw)
        # Stale custody: a cache bound under one custody generation rejects another.
        snap_a, art_a, _ = _custody(0)
        _snap_b, art_b, _ = _custody(1)
        mem_a = LatentMemoryInput(native_kv=kv, artifact=art_a, snapshot=snap_a,
                                  slot_positions=mem.slot_positions, prefix_len=mem.prefix_len)
        mem_b = LatentMemoryInput(native_kv=kv, artifact=art_b, slot_positions=mem.slot_positions,
                                  prefix_len=mem.prefix_len)
        c2 = self._cache(r)
        with torch.no_grad():
            r(input_ids=self.suf, past_key_values=c2, use_cache=True, memory=mem_a)
            with self.assertRaises(StaleWorldStateError):
                r(input_ids=tok, past_key_values=c2, use_cache=True, memory=mem_b)
            _publish(snap_a, drop=0)
            with self.assertRaises(StaleWorldStateError):
                r(input_ids=tok, past_key_values=c2, use_cache=True, memory=mem_a)
        self.assertEqual(c2.get_seq_length(), self.SUF)
        # Offloaded / static caches fail closed.
        off = self._cache(r)
        off.offloading = True
        with self.assertRaises(TypeError), torch.no_grad():
            r(input_ids=self.suf, past_key_values=off, use_cache=True, memory=mem)

    def test_refractory_handoff_core_primitive_qwen3_and_gemma4(self):
        """batch_39 in core: capture -> compute_refractory_bias -> with_refractory_bias. Capture matches the exact SDPA
        softmax and leaves logits untouched; gamma=0 is bit-exact (slot_bias stays None); gamma>0 lowers Hop-2 mass on
        Hop-1's peak slot on both joint paths; rejected requests release nothing; pinned custody is re-pinned."""
        torch.manual_seed(5)
        qwen = GatedLatentReader(Qwen3ForCausalLM(_config()).eval(), D_ATLAS, attach_layers=(2, 4, 6),
                                 attachment_mode="joint").eval()
        g = torch.Generator().manual_seed(7)
        qkv, qM, qsel = extract_attached_prerope_kv(qwen, torch.randint(3, V, (1, 9), generator=g), keep_slots=None,
                                                    with_prefix_len=True)
        hop1, hop2 = torch.randint(3, V, (1, 6), generator=g), torch.randint(3, V, (1, 4), generator=g)
        gem = self._reader()
        real_sdpa = F.scaled_dot_product_attention
        for name, r, mem in (("qwen3", qwen, LatentMemoryInput(native_kv=qkv, slot_positions=qsel[0], prefix_len=qM)),
                             ("gemma4", gem, self._mem(gem)[1])):
            with self.subTest(donor=name), torch.no_grad():
                M, ref = int(mem.slot_positions.shape[-1]), []

                def sdpa(q, k, v, attn_mask=None, scale=None, **kw):  # independent last-row softmax from SDPA's args
                    if k.shape[-2] == M + q.shape[-2]:  # memory-joined layers only (donor layers also call SDPA)
                        lg = q.float() @ k.repeat_interleave(q.shape[1] // k.shape[1], 1).float().transpose(-2, -1)
                        lg = lg * scale if attn_mask is None else lg * scale + attn_mask.float()
                        ref.append(lg.softmax(-1)[0, :, -1, :M].mean(0))
                    return real_sdpa(q, k, v, attn_mask=attn_mask, scale=scale, **kw)

                with GR.capture_memory_attention_mass(r) as m1, mock.patch.object(GR.F, "scaled_dot_product_attention",
                                                                                   sdpa):
                    plain = r(input_ids=hop1, use_cache=False, memory=mem).logits
                self.assertEqual((len(m1), len(ref)), (len(r.attach_layers),) * 2)
                self.assertTrue(all(m.shape == (M,) for m in m1))
                self.assertLess(max(_maxdiff(a, b) for a, b in zip(m1, ref)), 1e-5)
                self.assertTrue(torch.equal(plain, r(input_ids=hop1, use_cache=False, memory=mem).logits))
                zero = GR.with_refractory_bias(mem, GR.compute_refractory_bias(m1, 0.0))
                self.assertIsNone(zero.slot_bias)
                self.assertTrue(torch.equal(r(input_ids=hop2, use_cache=False, memory=zero).logits,
                                            r(input_ids=hop2, use_cache=False, memory=mem).logits))
                bias, peak = GR.compute_refractory_bias(m1, 2.0), int(torch.stack(m1).mean(0).argmax())
                self.assertEqual(float(bias[peak]), -2.0)
                pb = GR.compute_refractory_bias(m1, 2.0, protected_slots=[peak])  # e.g. a BOS / sink slot
                self.assertEqual((float(pb[peak]), math.copysign(1.0, float(pb[peak]))), (0.0, 1.0))  # exact +0.0
                self.assertEqual(float(pb.min()), -2.0)  # re-peaked over the unprotected slots
                hop2_mass = []
                for m in (mem, GR.with_refractory_bias(mem, bias)):
                    with GR.capture_memory_attention_mass(r) as m2:
                        r(input_ids=hop2, use_cache=False, memory=m)
                    hop2_mass.append(float(torch.stack(m2).mean(0)[peak]))
                self.assertLess(hop2_mass[1], hop2_mass[0])
        # Custody: a request rejected at final custody releases no masses; pinned memory is verified and re-pinned.
        own = lambda: {l: (k.clone(), v.clone()) for l, (k, v) in qkv.items()}
        snap, art, bank = _custody()
        live = LatentMemoryInput.from_world_state(art, bank, snapshot=snap, native_kv=own())
        with GR.capture_memory_attention_mass(qwen) as got, torch.no_grad():
            with _during_forward(qwen.base_model, 4, lambda: art.withdraw_units([1])), \
                    self.assertRaises(StaleWorldStateError):
                qwen(input_ids=hop1, use_cache=False, memory=live)
        self.assertEqual(got, [])
        snap, art, bank = _custody(seed=1)
        live = LatentMemoryInput.from_world_state(art, bank, snapshot=snap, native_kv=own())
        with GR.capture_memory_attention_mass(qwen) as got, torch.no_grad():
            qwen(input_ids=hop1, use_cache=False, memory=live)
        self.assertEqual([tuple(m.shape) for m in got], [(4 + qM,)] * 3)  # 4 bridged G slots + native slots
        zero = GR.with_refractory_bias(live, GR.compute_refractory_bias(got, 0.0))
        self.assertEqual((zero.slot_bias, zero._slots_sha256), (None, live._slots_sha256))
        biased = GR.with_refractory_bias(live, GR.compute_refractory_bias(got, 2.0))
        biased.custody_validator()()
        self.assertEqual(biased._custody_key, live._custody_key)
        self.assertNotEqual(biased._slots_sha256, live._slots_sha256)
        with torch.no_grad():
            qwen.prepare_memory(biased)
            self.assertTrue(torch.isfinite(qwen(input_ids=hop2, use_cache=False, memory=biased).logits).all())
            kvc = DynamicCache()  # a Hop-1 cache prefilled under the original memory never continues under the bias
            qwen(input_ids=hop1, past_key_values=kvc, use_cache=True, memory=live)
            with self.assertRaisesRegex(ValueError, "different latent memory"):
                qwen(input_ids=hop2[:, :1], past_key_values=kvc, use_cache=True, memory=biased)
            self.assertEqual(kvc.get_seq_length(), hop1.shape[1])
        live.native_kv[2][0].view(-1)[0] += 1.0  # tamper after pinning
        with self.assertRaises(StaleWorldStateError):
            GR.with_refractory_bias(live, GR.compute_refractory_bias(got, 2.0))

    def test_gradient_checkpointing_guard_rejects_only_active_training_checkpointing(self):
        """GradientCheckpointingLayer checkpoints only when `gradient_checkpointing and training`: a grad-enabled
        memory forward with checkpointing enabled succeeds in .eval() and raises in .train()."""
        r = self._reader()
        _kv, mem = self._mem(r)
        r.base_model.gradient_checkpointing_enable()
        self.assertTrue(any(getattr(m_, "gradient_checkpointing", False) for m_ in r.base_model.modules()))
        self.assertTrue(torch.is_grad_enabled() and not r.base_model.training)
        out = r(input_ids=self.suf, use_cache=False, memory=mem)  # eval: no backward recompute replay
        self.assertTrue(torch.isfinite(out.logits).all())
        r.train()
        self.assertTrue(r.base_model.training)
        with self.assertRaises(ValueError):
            r(input_ids=self.suf, use_cache=False, memory=mem)
        with torch.no_grad():  # no backward replay possible: allowed even in training mode
            r(input_ids=self.suf, use_cache=False, memory=mem)
        r(input_ids=self.suf, use_cache=False, memory=None)  # donor path unaffected
        r.eval()
        r.base_model.gradient_checkpointing_disable()


if __name__ == "__main__":
    unittest.main()
