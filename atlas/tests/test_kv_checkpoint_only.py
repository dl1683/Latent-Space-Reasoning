"""CPU tests for checkpoint-only KV persistence (layers [0, l0) K/V + hidden[l0]).

Hermetic: an in-memory 4-layer Qwen3 (real transformers modules, seeded weights, no
from_pretrained / downloads) plus a byte-level stub tokenizer, wired into `NativeKvReader`
via `__new__`. CUDA is hidden. Covers early-stop encode exactness, validation, block-local
isolation, `KvBankStore` checkpoint custody with real on-disk NPZ sizes, and the hardening
invariants (canonical hidden keys, CPU finiteness, batch hidden_size, compose token cap and
pacing, early-stop hook cleanup, pilot grading/stat helpers).
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import dataclasses
import gc
import hashlib
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import numpy as np
import torch

from atlas import kv_reader
from atlas.kv_reader import (
    BankEntry,
    BankIntegrityError,
    BankRevokedError,
    KvBankStore,
    NativeKvReader,
    PackedUnitKV,
    value_norm_salience,
)

N_LAYERS, N_KV, N_Q, HEAD_DIM, HIDDEN = 4, 2, 4, 8, 32
L0 = 2
BOS = 256
VOCAB = 258
SINK = "Mem:\n"
TEXTS = ("Oren works in Lisbon.", "The ledger is kept by Oren.", "Nobody likes Mondays.")
FP = hashlib.sha256(b"synthetic-qwen3-checkpoint-tests").hexdigest()
READER: NativeKvReader | None = None
CALLS: list[int] = [0] * N_LAYERS


class _ByteTokenizer:
    """Byte-level ids with an optional BOS; enough for `_unit_ids` and `_last_logits`."""

    def __call__(self, text, *, add_special_tokens=True, truncation=False, max_length=None, return_tensors=None):
        ids = ([BOS] if add_special_tokens else []) + list(text.encode("utf-8"))
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def _build_reader() -> NativeKvReader:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=N_LAYERS,
        num_attention_heads=N_Q, num_key_value_heads=N_KV, head_dim=HEAD_DIM, max_position_embeddings=512,
        use_sliding_window=False, tie_word_embeddings=False,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg)
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():  # deterministic, well-scaled weights so cross-unit effects survive bf16
        for _name, p in model.named_parameters():
            if p.ndim == 1:
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) * (p.shape[1] ** -0.5 if p.shape[0] != VOCAB else 1.0))
    model = model.to(torch.bfloat16).eval()
    assert model.config.model_type == "qwen3"
    for i, layer in enumerate(model.model.layers):
        layer.self_attn.register_forward_pre_hook(lambda _m, _a, i=i: CALLS.__setitem__(i, CALLS[i] + 1))

    r = NativeKvReader.__new__(NativeKvReader)
    r.snapshot_path = Path("synthetic")
    r.device = "cpu"
    r.sink_prefix = SINK
    r.dtype = torch.bfloat16
    r.tokenizer = _ByteTokenizer()
    r.model = model
    r.stop_ids = ()
    r._stop_ids_t = None
    r.n_layers, r.n_kv_heads, r.head_dim, r.hidden_size = N_LAYERS, N_KV, HEAD_DIM, HIDDEN
    r.bytes_per_slot_bf16 = N_LAYERS * N_KV * HEAD_DIM * 2 * 2
    r.bytes_per_slot_int8_packed = N_LAYERS * N_KV * (HEAD_DIM + 2) * 2
    r.sink_ids = r.tokenizer(SINK)["input_ids"]
    r.sink_len = int(r.sink_ids.shape[1])
    with torch.inference_mode():
        pkv = model.model(input_ids=r.sink_ids, use_cache=True).past_key_values
    r._sink_k, r._sink_v = (x.clone() for x in r._stack_cache(pkv))
    return r


def setUpModule() -> None:
    global READER
    READER = _build_reader()


def tearDownModule() -> None:
    global READER
    READER = None
    gc.collect()


def _reset_calls() -> None:
    CALLS[:] = [0] * N_LAYERS


def _encode(texts=TEXTS, **kw) -> list[PackedUnitKV]:
    return [READER.encode_unit(t, unit_key=f"u{i}", **kw) for i, t in enumerate(texts)]


def _reference_compose_bank(reader, units, *, max_slots_per_unit=None, use_packed_int8=True):
    """Exact pre-change implementation: per-unit lists, torch.cat, and vectorized RoPE."""
    if not units:
        return reader._sink_k.clone(), reader._sink_v.clone(), reader.sink_len
    partial = [u.unit_key for u in units if u.checkpoint_l0 is not None or int(u.k_q.shape[0]) != reader.n_layers]
    if partial:
        raise ValueError(
            f"compose_bank needs full-depth units; {partial[:5]} are checkpoint-only "
            "(use compose_bank_from_checkpoint)"
        )

    if isinstance(max_slots_per_unit, (list, tuple)):
        if len(max_slots_per_unit) != len(units):
            raise ValueError("max_slots_per_unit sequence length must match units length")
        caps = list(max_slots_per_unit)
    else:
        caps = [max_slots_per_unit] * len(units)

    with torch.inference_mode():
        k_parts = []
        v_parts = []
        for u, cap in zip(units, caps):
            idx = u.select_indices(cap)
            if use_packed_int8:
                kq = u.k_q[:, :, idx, :] if idx is not None else u.k_q
                ks = u.k_s[:, :, idx, :] if idx is not None else u.k_s
                vq = u.v_q[:, :, idx, :] if idx is not None else u.v_q
                vs = u.v_s[:, :, idx, :] if idx is not None else u.v_s
                k_parts.append(kv_reader._unpack_int8(kq, ks, reader.dtype))
                v_parts.append(kv_reader._unpack_int8(vq, vs, reader.dtype))
            else:
                if u.k_bf16 is None or u.v_bf16 is None:
                    raise ValueError(f"unit {u.unit_key!r} has no BF16 reference K/V")
                k_parts.append(u.k_bf16[:, :, idx, :] if idx is not None else u.k_bf16)
                v_parts.append(u.v_bf16[:, :, idx, :] if idx is not None else u.v_bf16)

        k_pre = torch.cat(k_parts, dim=2)
        v_u = torch.cat(v_parts, dim=2)
        m_u = int(k_pre.shape[2])
        new_pos = torch.arange(reader.sink_len, reader.sink_len + m_u, dtype=torch.long, device=reader.device).unsqueeze(0)
        cos_n, sin_n = reader.model.model.rotary_emb(k_pre[0:1], new_pos)
        kf = k_pre.float()
        c = cos_n.float()
        s = sin_n.float()
        k_rot = ((kf * c.unsqueeze(1)) + (kv_reader._rotate_half(kf) * s.unsqueeze(1))).to(reader.dtype)
        out_k = torch.cat([reader._sink_k, k_rot], dim=2).contiguous()
        out_v = torch.cat([reader._sink_v, v_u], dim=2).contiguous()
    return out_k, out_v, int(out_k.shape[2])


def _reference_compose_bank_from_checkpoint(
    reader, units, *, l0=None, block_local=False, use_packed_int8=True, max_composed_tokens=2048,
    checkpoint_fn=None, pace_every_layers=6,
):
    """Exact pre-change checkpoint composition, including its original BF16 trig-table path."""
    t0 = time.perf_counter()
    if not units:
        info = {"l0": None if l0 is None else int(l0), "block_local": bool(block_local), "n_units": 0, "n_slots": 0,
                "seconds": round(time.perf_counter() - t0, 4)}
        return (reader._sink_k.clone(), reader._sink_v.clone(), reader.sink_len), info
    if l0 is None:
        found = {u.checkpoint_l0 for u in units}
        if len(found) != 1 or None in found:
            raise ValueError(f"cannot infer l0 from unit checkpoint_l0 values {sorted(map(str, found))}")
        l0 = found.pop()
    l0 = int(l0)
    if not 1 <= l0 <= reader.n_layers - 2:
        raise ValueError(f"l0 must be in [1, {reader.n_layers - 2}], got {l0}")
    reader._check_refresh_arch()
    for u in units:
        if u.checkpoint_l0 is not None and int(u.checkpoint_l0) != l0:
            raise ValueError(f"unit {u.unit_key!r} is a layer-{u.checkpoint_l0} checkpoint, not layer {l0}")
        if u.full_n_layers is not None and int(u.full_n_layers) != reader.n_layers:
            raise ValueError(f"unit {u.unit_key!r} was encoded for {u.full_n_layers} layers, reader has {reader.n_layers}")
        if l0 not in u.hidden:
            raise ValueError(f"unit {u.unit_key!r} lacks layer-{l0} hidden capture")
        if int(u.k_q.shape[0]) < l0:
            raise ValueError(f"unit {u.unit_key!r} stores {int(u.k_q.shape[0])} K/V layers < l0={l0}")
        if int(u.hidden[l0].shape[0]) != u.n_slots:
            raise ValueError(f"unit {u.unit_key!r} hidden rows {int(u.hidden[l0].shape[0])} != n_slots {u.n_slots}")
    layers = reader.model.model.layers
    sink = reader.sink_len
    planned = sink + sum(int(u.n_slots) for u in units)
    if planned > int(max_composed_tokens):
        raise ValueError(f"composed bank of {planned} tokens exceeds max_composed_tokens={int(max_composed_tokens)}")
    pace_every = max(1, int(pace_every_layers))

    with torch.inference_mode():
        k_parts, v_parts = [], []
        for u in units:
            if use_packed_int8:
                k_parts.append(kv_reader._unpack_int8(u.k_q[:l0], u.k_s[:l0], reader.dtype))
                v_parts.append(kv_reader._unpack_int8(u.v_q[:l0], u.v_s[:l0], reader.dtype))
            else:
                if u.k_bf16 is None or u.v_bf16 is None:
                    raise ValueError(f"unit {u.unit_key!r} has no BF16 reference K/V")
                k_parts.append(u.k_bf16[:l0])
                v_parts.append(u.v_bf16[:l0])
        k_pre = torch.cat(k_parts, dim=2).to(reader.device)
        v_low = torch.cat(v_parts, dim=2).to(reader.device)
        m_u = int(k_pre.shape[2])
        mem_len = sink + m_u
        if mem_len != planned:
            raise ValueError(f"stored K/V slots {m_u} != declared unit slots {planned - sink}")
        pos = torch.arange(sink, mem_len, dtype=torch.long, device=reader.device)
        cos_n, sin_n = reader.model.model.rotary_emb(k_pre[0:1], pos.unsqueeze(0))
        kf = k_pre.float()
        c, s = cos_n.float().unsqueeze(1), sin_n.float().unsqueeze(1)
        k_rot = ((kf * c) + (kv_reader._rotate_half(kf) * s)).to(reader.dtype)

        shape = (reader.n_layers, reader.n_kv_heads, mem_len, reader.head_dim)
        k_out = torch.empty(shape, dtype=reader.dtype, device=reader.device)
        v_out = torch.empty(shape, dtype=reader.dtype, device=reader.device)
        k_out[:, :, :sink] = reader._sink_k
        v_out[:, :, :sink] = reader._sink_v
        k_out[:l0, :, sink:] = k_rot
        v_out[:l0, :, sink:] = v_low

        key_pos = torch.arange(mem_len, device=reader.device)
        causal = key_pos.unsqueeze(0) <= pos.unsqueeze(1)
        if block_local:
            q_uid = torch.cat(
                [torch.full((u.n_slots,), i, dtype=torch.long, device=reader.device) for i, u in enumerate(units)]
            )
            k_uid = torch.cat([torch.full((sink,), -1, dtype=torch.long, device=reader.device), q_uid])
            key_is_sink = key_pos < sink
            attn_mask = (causal & (key_is_sink.unsqueeze(0) | (k_uid.unsqueeze(0) == q_uid.unsqueeze(1)))).view(
                1, 1, m_u, -1
            )
        else:
            attn_mask = causal.view(1, 1, m_u, -1)

        h = torch.cat([u.hidden[l0] for u in units], dim=0).to(reader.device, reader.dtype).unsqueeze(0)
        cos_sin = (cos_n, sin_n)
        for j in range(l0, reader.n_layers):
            if checkpoint_fn is not None and (j - l0) % pace_every == 0:
                checkpoint_fn(f"ckpt_compose_l{j}")
            q, k_new, v_new = reader._qkv(layers[j], h, pos, cos_sin=cos_sin, need_q=j < reader.n_layers - 1)
            k_out[j, :, sink:] = k_new
            v_out[j, :, sink:] = v_new
            if j < reader.n_layers - 1:
                h = reader._attend_mlp(layers[j], h, q, pos, k_out[j], v_out[j], mask=attn_mask)
    info = {"l0": l0, "block_local": bool(block_local), "n_units": len(units), "n_slots": m_u,
            "seconds": round(time.perf_counter() - t0, 4)}
    return (k_out.contiguous(), v_out.contiguous(), mem_len), info


def _perturb_unit0(units: list[PackedUnitKV]) -> list[PackedUnitKV]:
    out = [dataclasses.replace(u, hidden=dict(u.hidden)) for u in units]
    u0 = out[0]
    noise = torch.randn(tuple(u0.hidden[L0].shape), generator=torch.Generator().manual_seed(5)).to(torch.bfloat16)
    out[0] = dataclasses.replace(u0, k_q=-u0.k_q, v_q=-u0.v_q, hidden={**u0.hidden, L0: u0.hidden[L0] + noise})
    return out


class CheckpointEncodeTests(unittest.TestCase):
    def test_early_stop_skips_deep_layers_and_is_bit_identical(self) -> None:
        _reset_calls()
        full = READER.encode_unit(TEXTS[0], keep_bf16=True, capture_layers=(L0,))
        self.assertEqual(CALLS, [1] * N_LAYERS)
        _reset_calls()
        ckpt = READER.encode_unit(TEXTS[0], keep_bf16=True, checkpoint_l0=L0)
        self.assertEqual(CALLS[:L0], [1] * L0)
        self.assertEqual(CALLS[2], 0)
        self.assertEqual(CALLS[3], 0)
        self.assertEqual((ckpt.checkpoint_l0, ckpt.full_n_layers), (L0, N_LAYERS))
        self.assertEqual(tuple(ckpt.k_q.shape), (L0, N_KV, ckpt.n_slots, HEAD_DIM))
        for name in ("k_q", "k_s", "v_q", "v_s", "k_bf16", "v_bf16"):
            self.assertTrue(torch.equal(getattr(ckpt, name), getattr(full, name)[:L0]), name)
        self.assertEqual(set(ckpt.hidden), {L0})
        self.assertTrue(torch.equal(ckpt.hidden[L0], full.hidden[L0]))
        self.assertEqual(ckpt.n_slots, full.n_slots)
        self.assertLess(ckpt.packed_bytes, full.packed_bytes)
        self.assertEqual(
            ckpt.total_bytes,
            ckpt.packed_bytes + ckpt.hidden_bytes + ckpt.salience.numel() * ckpt.salience.element_size(),
        )
        # Lower capture layers are allowed alongside the checkpoint.
        both = READER.encode_unit(TEXTS[0], checkpoint_l0=L0, capture_layers=(1,))
        self.assertEqual(set(both.hidden), {1, L0})

    def test_validation_errors(self) -> None:
        for bad in (0, N_LAYERS - 1, -1):
            with self.assertRaises(ValueError):
                READER.encode_unit(TEXTS[0], checkpoint_l0=bad)
        with self.assertRaises(ValueError):
            READER.encode_unit(TEXTS[0], checkpoint_l0=L0, salience="attn_received")
        with self.assertRaises(ValueError):
            READER.encode_unit(TEXTS[0], checkpoint_l0=L0, capture_layers=(3,))
        ckpt = _encode(checkpoint_l0=L0)
        with self.assertRaises(ValueError):
            READER.compose_bank(ckpt)
        with self.assertRaises(ValueError):  # mixed full + checkpoint units in compose_bank
            READER.compose_bank([READER.encode_unit(TEXTS[0])] + ckpt[:1])
        with self.assertRaises(ValueError):  # l0 cannot be inferred from full units
            READER.compose_bank_from_checkpoint(_encode(capture_layers=(L0,)))
        with self.assertRaises(ValueError):  # unit checkpointed at a different layer
            READER.compose_bank_from_checkpoint(ckpt, l0=1)
        with self.assertRaises(ValueError):
            READER.compose_bank_from_checkpoint(_encode(capture_layers=(1,)), l0=L0)  # no hidden[l0]
        with self.assertRaises(ValueError):
            READER.compose_bank_from_checkpoint(ckpt, l0=0)

    def test_value_norm_salience_shallow_slices(self) -> None:
        v1 = torch.randn(1, N_KV, 5, HEAD_DIM)
        s1 = value_norm_salience(v1)
        self.assertTrue(torch.isfinite(s1).all() and (s1 > 0).all())
        self.assertTrue(torch.allclose(s1, v1.float().norm(dim=-1).mean(dim=(0, 1))))
        u = READER.encode_unit(TEXTS[1], checkpoint_l0=1)
        self.assertEqual(int(u.k_q.shape[0]), 1)
        self.assertEqual(tuple(u.salience.shape), (u.n_slots,))
        self.assertTrue(torch.isfinite(u.salience).all() and (u.salience > 0).all())


class CheckpointComposeTests(unittest.TestCase):
    def test_full_units_with_hidden_compose_identically_to_checkpoint_units(self) -> None:
        full = _encode(capture_layers=(L0,))
        ckpt = _encode(checkpoint_l0=L0)
        for block_local in (False, True):
            a, ia = READER.compose_bank_from_checkpoint(full, l0=L0, block_local=block_local)
            b, ib = READER.compose_bank_from_checkpoint(ckpt, block_local=block_local)
            self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
            self.assertEqual(a[2], READER.sink_len + sum(u.n_slots for u in ckpt))
            self.assertEqual(tuple(a[0].shape), (N_LAYERS, N_KV, a[2], HEAD_DIM))
            self.assertEqual((ia["l0"], ib["l0"], ib["n_units"], ib["block_local"]), (L0, L0, 3, block_local))
            self.assertTrue(torch.equal(b[0][:, :, : READER.sink_len], READER._sink_k))
        # Layers [0, l0) are exactly the independent composition.
        indep = READER.compose_bank(full)
        self.assertTrue(torch.equal(b[0][:L0], indep[0][:L0]) and torch.equal(b[1][:L0], indep[1][:L0]))
        (ek, ev, em), info = READER.compose_bank_from_checkpoint([])
        self.assertEqual((em, info["n_units"]), (READER.sink_len, 0))
        self.assertTrue(torch.equal(ek, READER._sink_k) and torch.equal(ev, READER._sink_v))

    def test_single_unit_block_local_equals_global(self) -> None:
        ckpt = _encode(checkpoint_l0=L0)[:1]
        a, _ = READER.compose_bank_from_checkpoint(ckpt, block_local=True)
        b, _ = READER.compose_bank_from_checkpoint(ckpt, block_local=False)
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))

    def test_block_local_isolation_is_bit_identical(self) -> None:
        clean = _encode(checkpoint_l0=L0)
        noisy = _perturb_unit0(clean)
        s = READER.sink_len
        lo0, hi0 = s, s + clean[0].n_slots
        lo1, hi1 = hi0, hi0 + clean[1].n_slots
        banks = {
            (bl, tag): READER.compose_bank_from_checkpoint(units, block_local=bl)[0]
            for bl in (True, False)
            for tag, units in (("clean", clean), ("noisy", noisy))
        }

        def sl(bank, lo, hi):
            return bank[0][L0:, :, lo:hi], bank[1][L0:, :, lo:hi]

        # Unit 1 under block-local: bit-identical despite unit 0's perturbation.
        (k_c, v_c), (k_n, v_n) = sl(banks[True, "clean"], lo1, hi1), sl(banks[True, "noisy"], lo1, hi1)
        self.assertTrue(torch.equal(k_c, k_n) and torch.equal(v_c, v_n))
        # Unit 1 under global attention: unit 0's perturbation flows in.
        (k_c, v_c), (k_n, v_n) = sl(banks[False, "clean"], lo1, hi1), sl(banks[False, "noisy"], lo1, hi1)
        diff = max((k_c.float() - k_n.float()).abs().max().item(), (v_c.float() - v_n.float()).abs().max().item())
        self.assertGreater(diff, 0.0)
        # Unit 0 sees only sink + itself in both modes.
        for tag in ("clean", "noisy"):
            a, b = sl(banks[True, tag], lo0, hi0), sl(banks[False, tag], lo0, hi0)
            self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
        # The perturbation really changed unit 0 (layers below l0 via K/V, above via hidden).
        self.assertFalse(torch.equal(banks[True, "clean"][0][:, :, lo0:hi0], banks[True, "noisy"][0][:, :, lo0:hi0]))

    def test_verify_checkpoint_parity_gate(self) -> None:
        labels: list[str] = []
        res = READER.verify_checkpoint_parity(list(TEXTS), "where?", l0=L0, checkpoint_fn=labels.append)
        self.assertTrue(res["passed"], res)
        self.assertTrue(res["early_stop_kv_exact"])
        self.assertTrue(res["early_stop_bf16_exact"])
        self.assertEqual(labels, ["ckpt_gate_encode", "ckpt_gate_compose_global_refreshed", "ckpt_gate_isolation",
                                  "ckpt_gate_done"])
        self.assertEqual(res["block_local_unit1_kv_max_abs_diff"], 0.0)
        self.assertGreater(res["global_unit1_kv_max_abs_diff"], 0.0)
        self.assertGreater(res["compression_ratio"], 1.0)
        self.assertTrue(res["all_finite"])
        with self.assertRaises(ValueError):
            READER.verify_checkpoint_parity(TEXTS[:1], "where?")


class ComposeReferenceParityTests(unittest.TestCase):
    """The in-place implementation must be bit-identical to the embedded pre-change references."""

    def _assert_bank_bit_exact(self, got, expected) -> None:
        self.assertEqual(got[2], expected[2])
        self.assertTrue(torch.equal(got[0], expected[0]), "K differs from pre-change reference")
        self.assertTrue(torch.equal(got[1], expected[1]), "V differs from pre-change reference")

    def _assert_checkpoint_bit_exact(self, units, **kwargs) -> None:
        # Fix both timers so even the informational metadata is compared identically.
        with mock.patch.object(kv_reader.time, "perf_counter", side_effect=[1.0, 1.25, 2.0, 2.25]):
            got, got_info = READER.compose_bank_from_checkpoint(units, **kwargs)
            expected, expected_info = _reference_compose_bank_from_checkpoint(READER, units, **kwargs)
        self._assert_bank_bit_exact(got, expected)
        self.assertEqual(got_info, expected_info)

    def test_compose_bank_packed_bf16_and_slot_caps_are_bit_exact(self) -> None:
        units = _encode(keep_bf16=True)
        cap_cases = (
            ("uncapped", None),
            ("scalar_cap", 1),
            ("zero_cap", 0),
            ("per_unit_zero_cap", [0, 1, None]),
        )
        for packed in (True, False):
            for label, caps in cap_cases:
                with self.subTest(packed=packed, cap=label):
                    got = READER.compose_bank(units, max_slots_per_unit=caps, use_packed_int8=packed)
                    expected = _reference_compose_bank(
                        READER, units, max_slots_per_unit=caps, use_packed_int8=packed
                    )
                    self._assert_bank_bit_exact(got, expected)
        for packed in (True, False):
            with self.subTest(packed=packed, empty=True):
                self._assert_bank_bit_exact(
                    READER.compose_bank([], use_packed_int8=packed),
                    _reference_compose_bank(READER, [], use_packed_int8=packed),
                )

    def test_checkpoint_all_legal_l0_dtypes_and_attention_modes_are_bit_exact(self) -> None:
        for l0 in sorted({1, N_LAYERS // 2, N_LAYERS - 2}):
            units = _encode(checkpoint_l0=l0, keep_bf16=True)
            for u in units:
                self.assertTrue(all(
                    t.device.type == "cpu"
                    for t in (u.k_q, u.k_s, u.v_q, u.v_s, u.k_bf16, u.v_bf16, u.hidden[l0])
                ))
            for packed in (True, False):
                for block_local in (False, True):
                    with self.subTest(l0=l0, packed=packed, block_local=block_local):
                        self._assert_checkpoint_bit_exact(
                            units, l0=l0, block_local=block_local, use_packed_int8=packed
                        )

    def test_checkpoint_inferred_l0_and_empty_input_are_bit_exact(self) -> None:
        units = _encode(checkpoint_l0=L0, keep_bf16=True)
        for packed in (True, False):
            for block_local in (False, True):
                with self.subTest(packed=packed, block_local=block_local, inferred=True):
                    self._assert_checkpoint_bit_exact(
                        units, l0=None, block_local=block_local, use_packed_int8=packed
                    )
                with self.subTest(packed=packed, block_local=block_local, empty=True):
                    self._assert_checkpoint_bit_exact(
                        [], l0=None, block_local=block_local, use_packed_int8=packed
                    )

    def test_checkpoint_cap_fails_before_allocation_in_both_implementations(self) -> None:
        units = _encode(checkpoint_l0=L0)
        planned = READER.sink_len + sum(u.n_slots for u in units)
        calls = (
            ("in_place", lambda: READER.compose_bank_from_checkpoint(units, max_composed_tokens=planned - 1)),
            ("reference", lambda: _reference_compose_bank_from_checkpoint(
                READER, units, max_composed_tokens=planned - 1
            )),
        )
        from atlas import kv_reader as _kr

        _reset_calls()
        with (
            mock.patch.object(torch, "empty", side_effect=AssertionError("allocated")),
            mock.patch.object(torch, "cat", side_effect=AssertionError("allocated")),
            mock.patch.object(_kr, "_unpack_int8", side_effect=AssertionError("unpacked")),
        ):
            for label, call in calls:
                with self.subTest(implementation=label):
                    with self.assertRaisesRegex(ValueError, "max_composed_tokens"):
                        call()
        self.assertEqual(CALLS, [0] * N_LAYERS)

    def test_copy_shape_guard_rejects_singleton_value_broadcast(self) -> None:
        for checkpoint in (False, True):
            units = _encode(keep_bf16=True, checkpoint_l0=L0 if checkpoint else None)[:1]
            u = units[0]
            for packed in (True, False):
                if packed:
                    bad = dataclasses.replace(u, v_q=u.v_q[:, :, :1], v_s=u.v_s[:, :, :1])
                else:
                    bad = dataclasses.replace(u, v_bf16=u.v_bf16[:, :, :1])
                with self.subTest(checkpoint=checkpoint, packed=packed):
                    with self.assertRaisesRegex(ValueError, "copy shape mismatch"):
                        if checkpoint:
                            READER.compose_bank_from_checkpoint([bad], use_packed_int8=packed)
                        else:
                            READER.compose_bank([bad], use_packed_int8=packed)

        ckpt_units = _encode(keep_bf16=True, checkpoint_l0=L0)[:1]
        real_qkv = READER._qkv
        for bad_target in ("k", "v"):
            def _bad_qkv(*args, _bad=bad_target, **kwargs):
                q, k_new, v_new = real_qkv(*args, **kwargs)
                if _bad == "k":
                    return q, k_new[:1], v_new
                return q, k_new, v_new[:1]

            with self.subTest(recomputed_target=bad_target):
                with mock.patch.object(READER, "_qkv", side_effect=_bad_qkv):
                    with self.assertRaisesRegex(ValueError, "copy shape mismatch"):
                        READER.compose_bank_from_checkpoint(ckpt_units, use_packed_int8=True)


# --------------------------------------------------------------------------- store custody


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _synthetic(tag: int, n_layers: int, heads: int, head_dim: int, hidden: int, slots: int,
               *, l0: int | None = None) -> PackedUnitKV:
    g = torch.Generator().manual_seed(tag)
    kv_layers = n_layers if l0 is None else l0

    def i8():
        return torch.randint(-127, 128, (kv_layers, heads, slots, head_dim), generator=g, dtype=torch.int8)

    def sc():
        return (0.001 + torch.rand(kv_layers, heads, slots, 1, generator=g)).to(torch.float16)

    return PackedUnitKV(
        unit_key=f"t{tag}", n_slots=slots, k_q=i8(), k_s=sc(), v_q=i8(), v_s=sc(),
        salience=torch.rand(slots, generator=g),
        hidden={} if l0 is None else {l0: torch.randn(slots, hidden, generator=g).to(torch.bfloat16)},
        checkpoint_l0=l0, full_n_layers=None if l0 is None else n_layers,
    )


class CheckpointStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="kv_ckpt_store_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        gc.collect()
        self._tmp.cleanup()

    def _store(self, name: str) -> KvBankStore:
        return KvBankStore(self.tmp / name, fingerprint=FP)

    def _inject(self, store: KvBankStore, arrays: dict, src: str) -> None:
        """Write a crafted (correctly addressed) NPZ object and try to publish it."""
        data = kv_reader._serialize_npz(arrays)
        sha = hashlib.sha256(data).hexdigest()
        (store.objects_dir / f"{sha}.npz").write_bytes(data)
        store.publish(store.head(), upserts={"bad": BankEntry("bad", src, f"objects/{sha}.npz", sha)})

    def test_realistic_disk_compression_and_roundtrip(self) -> None:
        for n_layers, hidden, min_ratio in ((28, 2048, 6.5), (36, 2560, 7.5)):
            with self.subTest(n_layers=n_layers):
                heads, head_dim, slots = 8, 128, 24
                sizes = {}
                for kind, l0 in (("full", None), ("ckpt", L0)):
                    store = self._store(f"{kind}_{n_layers}")
                    units = {f"u{i}": _synthetic(i, n_layers, heads, head_dim, hidden, slots, l0=l0) for i in range(2)}
                    entries = {uid: store.put(u, source_id=uid, source_sha256=_sha(f"{kind}{n_layers}{uid}"))
                               for uid, u in units.items()}
                    pin = store.publish(store.head(), upserts=entries)
                    sizes[kind] = sum((store.root / e.npz_file).stat().st_size for e in entries.values())
                    read = store.read(lambda bp: bp.load(list(units), geometry=(n_layers, heads, head_dim)))
                    self.assertFalse(read.partial)
                    for (uid, src), got in zip(units.items(), read.value):
                        for name in ("k_q", "k_s", "v_q", "v_s", "salience"):
                            self.assertTrue(torch.equal(getattr(got, name), getattr(src, name)), name)
                        self.assertEqual(set(got.hidden), set(src.hidden))
                        for layer in src.hidden:
                            self.assertTrue(torch.equal(got.hidden[layer], src.hidden[layer]))
                        self.assertEqual((got.checkpoint_l0, got.full_n_layers), (src.checkpoint_l0, src.full_n_layers))
                    with self.assertRaises(BankIntegrityError):
                        pin.load(list(units), geometry=(n_layers - 1, heads, head_dim))
                ratio = sizes["full"] / sizes["ckpt"]
                self.assertGreaterEqual(ratio, min_ratio, (n_layers, sizes, ratio))

    def test_full_units_keep_legacy_npz_keys(self) -> None:
        u = _synthetic(1, 6, 2, 8, 16, 4)
        u.hidden = {1: torch.randn(4, 16).to(torch.bfloat16)}
        arrays = kv_reader._unit_to_arrays(u, max_slots=None, fingerprint=FP, source_sha256=_sha("x"))
        self.assertEqual(set(arrays), set(kv_reader._REQUIRED_KEYS) | {"h1"})
        c = kv_reader._unit_to_arrays(_synthetic(1, 6, 2, 8, 16, 4, l0=L0), max_slots=None, fingerprint=FP,
                                      source_sha256=_sha("x"))
        self.assertEqual(set(c) - set(kv_reader._REQUIRED_KEYS), {"h2", "checkpoint_l0", "full_n_layers"})
        self.assertEqual((c["checkpoint_l0"].dtype, c["checkpoint_l0"].shape), (np.dtype(np.int32), ()))

    def test_fail_closed_checkpoint_custody(self) -> None:
        store = self._store("bad")
        src = _sha("bad-source")
        good = kv_reader._unit_to_arrays(_synthetic(3, 6, 2, 8, 16, 4, l0=L0), max_slots=None, fingerprint=FP,
                                         source_sha256=src)
        kv_reader._validate_arrays(good, fingerprint=FP, source_sha256=src)

        def variant(**changes):
            a = dict(good)
            for k, v in changes.items():
                if v is None:
                    del a[k]
                else:
                    a[k] = v
            return a

        bad_cases = {
            "checkpoint_l0=0": variant(checkpoint_l0=np.array(0, dtype=np.int32)),
            "checkpoint_l0=L-1": variant(checkpoint_l0=np.array(5, dtype=np.int32)),
            "missing h{l0}": variant(h2=None),
            "half-present (no full_n_layers)": variant(full_n_layers=None),
            "half-present (no checkpoint_l0)": variant(checkpoint_l0=None),
            "k_q layers != checkpoint_l0": variant(checkpoint_l0=np.array(3, dtype=np.int32)),
            "int64 scalar": variant(checkpoint_l0=np.array(2, dtype=np.int64)),
            "1-d scalar": variant(full_n_layers=np.array([6], dtype=np.int32)),
            "hidden above l0": variant(h3=good["h2"]),
        }
        for label, arrays in bad_cases.items():
            with self.subTest(label):
                with self.assertRaises(BankIntegrityError):
                    self._inject(store, arrays, src)
        self.assertEqual(store.head().unit_ids, ())  # nothing malformed was ever published
        bad_unit = _synthetic(4, 6, 2, 8, 16, 4, l0=L0)
        bad_unit.k_q = torch.zeros((3, 2, 4, 8), dtype=torch.int8)  # 3 stored layers != checkpoint_l0
        with self.assertRaises(BankIntegrityError):
            store.put(bad_unit, source_id="x", source_sha256=src)
        no_full = _synthetic(5, 6, 2, 8, 16, 4, l0=L0)
        no_full.full_n_layers = None
        with self.assertRaises(BankIntegrityError):
            store.put(no_full, source_id="x", source_sha256=src)

    def test_mixed_full_and_checkpoint_batch_rejected(self) -> None:
        store = self._store("mixed")
        units = {"full": _synthetic(1, 6, 2, 8, 16, 4), "ckpt": _synthetic(2, 6, 2, 8, 16, 4, l0=L0)}
        entries = {uid: store.put(u, source_id=uid, source_sha256=_sha(uid)) for uid, u in units.items()}
        pin = store.publish(store.head(), upserts=entries)
        with self.assertRaises(BankIntegrityError):
            pin.load(["full", "ckpt"], geometry=(6, 2, 8))
        self.assertIsNone(pin.load(["full"], geometry=(6, 2, 8))[0].checkpoint_l0)
        self.assertEqual(pin.load(["ckpt"], geometry=(6, 2, 8))[0].checkpoint_l0, L0)

    def test_withdraw_revokes_old_pin_and_keeps_others_readable(self) -> None:
        store = self._store("withdraw")
        units = {f"u{i}": _synthetic(10 + i, 6, 2, 8, 16, 4, l0=L0) for i in range(3)}
        entries = {uid: store.put(u, source_id=uid, source_sha256=_sha(uid)) for uid, u in units.items()}
        pin1 = store.publish(store.head(), upserts=entries)
        pin2 = store.withdraw(pin1, ["u0"], reason="test withdrawal")
        self.assertEqual(pin2.generation, pin1.generation + 1)
        with self.assertRaises(BankRevokedError):
            pin1.load(["u0"])
        with self.assertRaises(KeyError):
            pin2.load(["u0"])
        reopened = self._store("withdraw")  # restart: revocation and HEAD persist
        read = reopened.read(lambda bp: (bp.generation, bp.load(["u1", "u2"], geometry=(6, 2, 8))))
        self.assertFalse(read.partial)
        gen, loaded = read.value
        self.assertEqual(gen, pin2.generation)
        for uid, got in zip(("u1", "u2"), loaded):
            self.assertTrue(torch.equal(got.k_q, units[uid].k_q))
            self.assertTrue(torch.equal(got.hidden[L0], units[uid].hidden[L0]))
            self.assertEqual(got.checkpoint_l0, L0)
        with self.assertRaises(BankRevokedError):
            reopened.put(units["u0"], source_id="u0", source_sha256=_sha("u0"))

    def test_reader_checkpoint_units_roundtrip_through_store(self) -> None:
        store = self._store("reader")
        units = _encode(checkpoint_l0=L0, keep_bf16=False)
        entries = {u.unit_key: store.put(u, source_id=u.unit_key, source_sha256=_sha(u.unit_key)) for u in units}
        pin = store.publish(store.head(), upserts=entries)
        loaded = pin.load([u.unit_key for u in units], geometry=READER.geometry)
        a, _ = READER.compose_bank_from_checkpoint(units, block_local=True)
        b, _ = READER.compose_bank_from_checkpoint(loaded, block_local=True)
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))


class PilotHelperTests(unittest.TestCase):
    """Pure-Python helpers of the GPU pilot (no model, no GPU)."""

    def test_cluster_sign_flip_exact_enumeration(self) -> None:
        from atlas.benchmarks.wsp_checkpoint_joint_pilot import cluster_sign_flip

        n = 10
        same = [True, False] * n
        self.assertEqual(cluster_sign_flip(same, same, n)["p"], 1.0)
        a, b = [True] * (2 * n), [False] * (2 * n)  # d_i = 2 for every case: only the 2 all-same flips tie
        res = cluster_sign_flip(a, b, n)
        self.assertEqual((res["sum_diff"], res["p"]), (2 * n, round(2 / 2**n, 4)))
        self.assertEqual((res["extreme"], res["total"], res["p_exact"]), (2, 2**n, 2 / 2**n))
        self.assertIsInstance(res["extreme"], int)
        self.assertEqual((res["per_case_diff"], res["n_clusters"]), ([2] * n, n))
        self.assertEqual(cluster_sign_flip(same, same, n)["extreme"], 2**n)
        one = [i == 0 for i in range(2 * n)]  # a single +1 cluster: every flip ties |sum| = 1
        self.assertEqual(cluster_sign_flip(one, [False] * (2 * n), n)["p"], 1.0)
        with self.assertRaises(ValueError):
            cluster_sign_flip(a[:-1], b, n)

    def test_phase_layouts(self) -> None:
        from atlas.benchmarks.wsp_checkpoint_joint_pilot import G2_WITHDRAWN, arm_names, phase_layout

        n = 10
        g1 = phase_layout("corpus", n, "0", 0)
        g2 = phase_layout("corpus", n, "g2", 3)
        g3 = phase_layout("corpus", n, "g3", 0)
        self.assertEqual(g2, [u for u in g1 if u not in G2_WITHDRAWN])
        self.assertEqual(len(g1) - len(g2), 1)
        self.assertFalse(any(u.startswith("y") for u in g3))
        self.assertEqual(phase_layout("oracle", n, "g2", 0), ["x0"])
        self.assertEqual(phase_layout("oracle", n, "g2", 4), phase_layout("oracle", n, "0", 4))
        self.assertEqual(arm_names(3)[4:], ("ckpt_l3_block_local", "ckpt_l3_global"))
        with self.assertRaises(ValueError):
            phase_layout("corpus", n, "w", 0)


class HardeningTests(unittest.TestCase):
    """Fail-closed invariants of the Sprint E hardening pass."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="kv_ckpt_harden_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        gc.collect()
        self._tmp.cleanup()

    @staticmethod
    def _arrays(unit: PackedUnitKV, src: str) -> dict:
        return kv_reader._unit_to_arrays(unit, max_slots=None, fingerprint=FP, source_sha256=src)

    @staticmethod
    def _inject(store: KvBankStore, arrays: dict, src: str) -> None:
        data = kv_reader._serialize_npz(arrays)
        sha = hashlib.sha256(data).hexdigest()
        (store.objects_dir / f"{sha}.npz").write_bytes(data)
        store.publish(store.head(), upserts={"bad": BankEntry("bad", src, f"objects/{sha}.npz", sha)})

    def test_non_canonical_hidden_key_rejected(self) -> None:
        src = _sha("canon")
        good = self._arrays(_synthetic(20, 6, 2, 8, 16, 4, l0=L0), src)
        kv_reader._validate_arrays({**good, "h1": good["h2"]}, fingerprint=FP, source_sha256=src)  # control
        store = KvBankStore(self.tmp / "canon", fingerprint=FP)
        for key in ("h02", "h01", "h002"):  # each would alias a valid layer (2 / 1 / 2)
            bad = {**good, key: good["h2"]}
            with self.subTest(key):
                with self.assertRaisesRegex(BankIntegrityError, "non-canonical"):
                    kv_reader._validate_arrays(bad, fingerprint=FP, source_sha256=src)
                with self.assertRaises(BankIntegrityError):
                    self._inject(store, bad, src)
        self.assertEqual(store.head().unit_ids, ())

    def test_non_finite_bf16_hidden_rejected_on_cpu(self) -> None:
        all_bits = np.arange(-(2**15), 2**15, dtype=np.int32).astype(np.int16)  # every bf16 bit pattern
        torch_finite = torch.isfinite(torch.from_numpy(all_bits.copy()).view(torch.bfloat16)).numpy()
        numpy_finite = np.array([kv_reader._bf16_bits_finite(all_bits[i : i + 1]) for i in range(all_bits.size)])
        self.assertTrue(np.array_equal(torch_finite, numpy_finite))  # bit-exact with torch.isfinite
        store = KvBankStore(self.tmp / "nan", fingerprint=FP)
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_val):
                unit = _synthetic(21, 6, 2, 8, 16, 4, l0=L0)
                h = unit.hidden[L0].clone()
                h[1, 3] = bad_val
                unit.hidden = {L0: h}
                src = _sha(f"nan{bad_val}")
                arrays = self._arrays(unit, src)
                with self.assertRaisesRegex(BankIntegrityError, "non-finite"):
                    kv_reader._validate_arrays(arrays, fingerprint=FP, source_sha256=src)
                with mock.patch.object(kv_reader, "_arrays_to_unit", side_effect=AssertionError("reached device")):
                    with self.assertRaises(BankIntegrityError):
                        store.put(unit, source_id="x", source_sha256=src)
                    with self.assertRaises(BankIntegrityError):
                        self._inject(store, arrays, src)
        self.assertEqual(store.head().unit_ids, ())

    def test_mixed_hidden_size_batch_rejected(self) -> None:
        store = KvBankStore(self.tmp / "hsize", fingerprint=FP)
        a, b = _synthetic(22, 6, 2, 8, 16, 4), _synthetic(23, 6, 2, 8, 16, 4)
        a.hidden = {1: torch.randn(4, 16).to(torch.bfloat16)}
        b.hidden = {1: torch.randn(4, 24).to(torch.bfloat16)}
        entries = {uid: store.put(u, source_id=uid, source_sha256=_sha(uid)) for uid, u in (("a", a), ("b", b))}
        pin = store.publish(store.head(), upserts=entries)
        with mock.patch.object(kv_reader, "_arrays_to_unit", side_effect=AssertionError("reached device")):
            with self.assertRaisesRegex(BankIntegrityError, "hidden_size"):
                pin.load(["a", "b"], geometry=(6, 2, 8))
        self.assertEqual(int(pin.load(["a"])[0].hidden[1].shape[1]), 16)
        self.assertEqual(int(pin.load(["b"])[0].hidden[1].shape[1]), 24)
        c1, c2 = _synthetic(24, 6, 2, 8, 16, 4, l0=L0), _synthetic(25, 6, 2, 8, 32, 4, l0=L0)
        more = {uid: store.put(u, source_id=uid, source_sha256=_sha(uid)) for uid, u in (("c1", c1), ("c2", c2))}
        pin2 = store.publish(store.head(), upserts=more)
        with self.assertRaisesRegex(BankIntegrityError, "hidden_size"):
            pin2.load(["c1", "c2"], geometry=(6, 2, 8))

    def test_max_composed_tokens_fails_before_allocation(self) -> None:
        ckpt = _encode(checkpoint_l0=L0)
        planned = READER.sink_len + sum(u.n_slots for u in ckpt)
        _reset_calls()
        with mock.patch.object(torch, "empty", side_effect=AssertionError("allocated")), \
                mock.patch.object(torch, "cat", side_effect=AssertionError("allocated")):
            with self.assertRaisesRegex(ValueError, "max_composed_tokens"):
                READER.compose_bank_from_checkpoint(ckpt, max_composed_tokens=planned - 1)
        self.assertEqual(CALLS, [0] * N_LAYERS)
        bank, info = READER.compose_bank_from_checkpoint(ckpt, max_composed_tokens=planned)  # exact limit is fine
        self.assertEqual(bank[2], planned)
        self.assertEqual(info["n_slots"], planned - READER.sink_len)

    def test_checkpoint_fn_paces_compose_layers(self) -> None:
        ckpt = _encode(checkpoint_l0=L0)
        ref, _ = READER.compose_bank_from_checkpoint(ckpt)
        for every, expected in ((1, ["ckpt_compose_l2", "ckpt_compose_l3"]), (6, ["ckpt_compose_l2"]),
                                (0, ["ckpt_compose_l2", "ckpt_compose_l3"])):  # <= 0 clamps to every layer
            with self.subTest(every=every):
                labels: list[str] = []
                bank, _ = READER.compose_bank_from_checkpoint(ckpt, checkpoint_fn=labels.append,
                                                              pace_every_layers=every)
                self.assertEqual(labels, expected)
                self.assertTrue(torch.equal(bank[0], ref[0]) and torch.equal(bank[1], ref[1]))

    def test_qkv_reused_rope_and_skipped_q_are_exact(self) -> None:
        layer = READER.model.model.layers[L0]
        h = torch.randn(1, 7, HIDDEN, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16)
        pos = torch.arange(5, 12, dtype=torch.long)
        with torch.inference_mode():
            q, k, v = READER._qkv(layer, h, pos)
            cos_sin = READER.model.model.rotary_emb(torch.zeros(1, N_KV, 7, HEAD_DIM, dtype=torch.bfloat16),
                                                    pos.unsqueeze(0))
            q2, k2, v2 = READER._qkv(layer, h, pos, cos_sin=cos_sin)
            q3, k3, v3 = READER._qkv(layer, h, pos, cos_sin=cos_sin, need_q=False)
        self.assertTrue(torch.equal(q, q2) and torch.equal(k, k2) and torch.equal(v, v2))
        self.assertIsNone(q3)
        self.assertTrue(torch.equal(k, k3) and torch.equal(v, v3))

    def test_early_stop_hooks_removed_after_unexpected_exception(self) -> None:
        layers = READER.model.model.layers
        ref_full = READER.encode_unit(TEXTS[2], keep_bf16=True, capture_layers=(L0,))
        ref_ckpt = READER.encode_unit(TEXTS[2], keep_bf16=True, checkpoint_l0=L0)
        before = [len(layer._forward_pre_hooks) for layer in layers]

        def boom(_m, _a):
            raise RuntimeError("injected failure")

        handle = layers[0].register_forward_pre_hook(boom)  # fails mid-forward, before the l0 early stop
        try:
            with self.assertRaisesRegex(RuntimeError, "injected failure"):
                READER.encode_unit(TEXTS[2], checkpoint_l0=L0)
        finally:
            handle.remove()
        with mock.patch.object(kv_reader, "_extract_cache_layer_kv", side_effect=RuntimeError("post-forward failure")):
            with self.assertRaisesRegex(RuntimeError, "post-forward failure"):
                READER.encode_unit(TEXTS[2], checkpoint_l0=L0)
        self.assertEqual([len(layer._forward_pre_hooks) for layer in layers], before)
        _reset_calls()
        full = READER.encode_unit(TEXTS[2], keep_bf16=True, capture_layers=(L0,))
        self.assertEqual(CALLS, [1] * N_LAYERS)  # no stale early-stop hook truncates a full encode
        ckpt = READER.encode_unit(TEXTS[2], keep_bf16=True, checkpoint_l0=L0)
        for got, ref in ((full, ref_full), (ckpt, ref_ckpt)):
            for name in ("k_q", "k_s", "v_q", "v_s", "k_bf16", "v_bf16"):
                self.assertTrue(torch.equal(getattr(got, name), getattr(ref, name)), name)
            self.assertTrue(torch.equal(got.hidden[L0], ref.hidden[L0]))


class PilotGradingTests(unittest.TestCase):
    """Pilot grading/data helpers (pure Python, no model, no GPU)."""

    def test_clean_factual_match(self) -> None:
        from atlas.benchmarks.wsp_checkpoint_joint_pilot import clean_factual_match as m

        sent = "The departure port is closed on **Friday**."
        self.assertTrue(m(sent, " Fridays", " Mondays"))
        self.assertFalse(m(sent, " Mondays", " Fridays"))
        self.assertFalse(m("It is closed on Friday, not Monday.", " Fridays", " Mondays"))  # both answers
        self.assertFalse(m("Friday (unknown)", " Fridays", " Mondays"))
        self.assertTrue(m("It is in the LISBON office!", " Lisbon", " Nairobi"))
        self.assertFalse(m("Lisbonne", " Lisbon", " Nairobi"))  # word boundary
        self.assertFalse(m("Fridayish", " Fridays", " Mondays"))
        self.assertTrue(m("Brightwater-Tolle", " Brightwater Tolle", " Other"))
        self.assertTrue(m("K-217", " K-217", " K-218"))
        self.assertFalse(m("K-218", " K-217", " K-218"))
        self.assertFalse(m("", " Lisbon", " Nairobi"))

    def test_clean_factual_summary(self) -> None:
        from atlas.benchmarks.wsp_checkpoint_joint_pilot import clean_factual_summary

        hits = [True, True, False, True, False, False]  # n=3: case 0 both, case 1 v0 only, case 2 none
        self.assertEqual(clean_factual_summary(hits, 3), {"correct": 3, "denominator": 6, "both_variants_correct": 1,
                                                          "pair_denominator": 3, "per_case_hits": [2, 1, 0]})
        with self.assertRaises(ValueError):
            clean_factual_summary(hits[:-1], 3)

    def test_fresh_cases_are_held_out_and_deterministic(self) -> None:
        from atlas.benchmarks.wsp_checkpoint_joint_pilot import CASES, DISTRACTORS, fresh_cases
        from atlas.benchmarks.wsp_retrieval_head_pilot import _TEMPLATES, _words

        a = fresh_cases()
        self.assertEqual(a, fresh_cases())
        self.assertEqual(len(a), 10)
        template = {w.strip(".,?{}").lower() for tpl in _TEMPLATES for t in tpl for w in t.split()}
        self.assertFalse((_words(a) - template) & (_words(CASES) | _words([DISTRACTORS])))
        self.assertTrue(all(len(c) == 6 and c[4] != c[5] for c in a))

    def test_run_pilot_rejects_unsafe_config_before_gpu(self) -> None:
        from atlas.benchmarks.wsp_checkpoint_joint_pilot import run_pilot

        with self.assertRaisesRegex(ValueError, "arms_per_burst must be 1"):
            run_pilot("qwen3_0.6b", arms_per_burst=2)
        with self.assertRaisesRegex(ValueError, "unknown dataset"):
            run_pilot("qwen3_0.6b", dataset="nope")


if __name__ == "__main__":
    unittest.main()
