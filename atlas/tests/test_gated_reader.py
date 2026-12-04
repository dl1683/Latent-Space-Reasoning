"""CPU checks for the donor-reused gated latent reader on a tiny synthetic Qwen3ForCausalLM."""
from __future__ import annotations

import contextlib
import copy
import inspect
import json
import os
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
from atlas.world_state import BoundLatentBank, StaleWorldStateError, WorldStateArtifact

D_ATLAS, V, PROMPT, NEW = 32, 256, 10, 6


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
                           active_ids=set(range(len(X))), _pointer_at=ptr, _raw_x=X)


def _custody(seed: int = 0, n: int = 6, K: int = 4):
    rng = np.random.default_rng(seed)
    snap = _stub_snapshot(rng.standard_normal((n, D_ATLAS)).astype(np.float32))
    ids = np.arange(n, dtype=np.int64)
    G = rng.standard_normal((K, D_ATLAS)).astype(np.float32)
    art = WorldStateArtifact.bind(snap, (G, rng.integers(0, K, (n, 2)), rng.dirichlet(np.ones(2), n)), ids, "synthetic")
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

    def _reader(self, gate: float = 0.0) -> GatedLatentReader:
        torch.manual_seed(5)
        r = GatedLatentReader(copy.deepcopy(self.ref), d_atlas=D_ATLAS).eval()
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
            g.mul_(2)  # no version counter: the reader must rebuild, not reuse stale K/V
            o3 = r(input_ids=self.ids, memory=cache).logits
        with torch.no_grad():
            o4 = r(input_ids=self.ids, memory=cache).logits
        for got, ref in ((o1, want), (o2, want), (o3, want2), (o4, want2)):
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
            # In-place edit of a native K invalidates the prepared no-grad K/V.
            own = {l: (k.clone(), v.clone()) for l, (k, v) in kvA.items()}
            prepared = r.prepare_memory(LatentMemoryInput(native_kv=own))
            before = r(input_ids=self.ids, memory=prepared).logits
            own[4][1].mul_(3.0)
            after = r(input_ids=self.ids, memory=prepared).logits
            fresh = r(input_ids=self.ids, memory=LatentMemoryInput(native_kv=own)).logits
        self.assertGreater(_maxdiff(before, after), 1e-3)
        self.assertEqual(_maxdiff(after, fresh), 0.0)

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
        res = S.run_smoke_tiny()
        self.assertLess(res["seconds"], 2.0)
        json.dumps(res)  # the full report serializes (main() writes it after the expensive part)
        self.assertIn(res["verdict"]["overall"], ("ADVANCE", "KILL", "INVALID_PAIRS"))
        want = {"memory_none", "native_kv_matched", "native_kv_swapped", "ridge_512d_matched", "ridge_512d_swapped",
                "random_bridge_control", "native_kv_matched_rope4_diag"}
        self.assertEqual(set(res["arms"]), want)
        none = res["arms"]["memory_none"]
        self.assertEqual((none["flips"], none["mean_margin_shift"], none["p_value_nontie"]), (0, 0.0, 1.0))
        gate = res["oracle_text"]["oracle_two_choice_solvability"]
        self.assertEqual((gate["n"], gate["required"]), (3, "16/18"))  # held-out pairs only, not calib + held
        m, w = res["arms"]["native_kv_matched"], res["arms"]["native_kv_swapped"]
        self.assertEqual(w["flips"], m["n"] - m["flips"] - m["ties"])  # derived label-crossed control
        self.assertTrue(all(len(v["positions"]) == 8 for v in res["native_positions"].values()))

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
        arms = {"memory_none": none, "random_bridge_control": S.score_arm([1.0] * 9 + [-1.0] * 9, [-1.0] * 18),
                "native_kv_matched": s14, "ridge_512d_matched": s14}
        self.assertEqual(S.verdict(arms, 15, 18)["overall"], "INVALID_PAIRS")
        self.assertEqual(S.verdict(arms, 16, 18)["k_star"], 14)

    def test_swap_lease_admission_reverifies_and_rolls_back(self):
        import tempfile
        from pathlib import Path

        from atlas.benchmarks import eval_gated_reader_swap as S
        with tempfile.TemporaryDirectory() as td:
            leases, ours = Path(td), Path(td) / S.OUR_LEASE.name
            peer = leases / "peer_gpu.json"
            peer.write_text(json.dumps({"state": "idle"}), encoding="utf-8")
            real_set = S._set_our_lease

            def racing_set(state, **kw):  # a peer that ignores the mutex publishes right after we do
                real_set(state, **kw)
                if state == "running":
                    peer.write_text(json.dumps({"state": "running", "task": "peer"}), encoding="utf-8")

            with mock.patch.multiple(S, BRIDGE_LEASES=leases, OUR_LEASE=ours, BRIDGE_LEASE_MUTEX=leases / ".gpu_lease.lock",
                                     LOCAL_GPU_LOCK=leases / ".gpu_job.lock"), \
                    mock.patch.object(S, "_set_our_lease", racing_set):
                with self.assertRaisesRegex(RuntimeError, "peer_gpu.json is running"):
                    with S.gpu_session("t") as admit:
                        admit(1)
                self.assertEqual(json.loads(ours.read_text(encoding="utf-8"))["state"], "idle")  # rolled back
                self.assertFalse((leases / ".gpu_job.lock").exists())
                with S._bridge_lease_mutex():  # mutex released after admission, re-acquirable
                    pass
                peer.write_text(json.dumps({"state": "idle"}), encoding="utf-8")
                real_set("running", owner_token="me")
                S._check_peer_leases(owner_token="me")  # our own running lease passes re-verification
                with self.assertRaisesRegex(RuntimeError, "is running"):
                    S._check_peer_leases(owner_token="other")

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


if __name__ == "__main__":
    unittest.main()
