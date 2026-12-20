"""CPU checks for joint-mode slot_bias (gated_reader) and the Bet-A distilled-KV composition benchmark."""
from __future__ import annotations

import contextlib
import copy
import inspect
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import torch
import torch.nn.functional as F
from transformers import DynamicCache

import atlas.benchmarks.eval_distilled_kv_compose as B
import atlas.gated_reader as GR
from atlas.benchmarks.eval_gated_reader_swap import _Runtime
from atlas.benchmarks.eval_neighbor_ctx_kv import PromptTokenizer, SmokeTokenizer, tiny_donor
from atlas.gated_reader import GatedLatentReader, LatentMemoryInput
from atlas.world_state import StaleWorldStateError, WorldStateArtifact, WorldStateCompiler

D, V = 8, 256
LN2, LN3 = math.log(2.0), math.log(3.0)


def _donor(layers: int = 3):
    return tiny_donor(num_layers=layers, vocab=V, max_pos=256)


def _joint(base=None, fixed: float | None = 0.0, layers: int = 3) -> GatedLatentReader:
    base = _donor(layers) if base is None else base
    L = base.config.num_hidden_layers
    return GatedLatentReader(base, D, attach_layers=tuple(range(L)), attachment_mode="joint",
                             memory_rope_mode="negative", fixed_joint_bias=fixed).eval()


def _kv(r: GatedLatentReader, S: int, seed: int = 0, B_: int = 1) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(seed)
    c = r.base_model.config
    return {l: (torch.randn(B_, c.num_key_value_heads, S, c.head_dim, generator=g),
                torch.randn(B_, c.num_key_value_heads, S, c.head_dim, generator=g)) for l in r.attach_layers}


def _ids(B_: int = 2, T: int = 6, seed: int = 1) -> torch.Tensor:
    return torch.randint(3, V, (B_, T), generator=torch.Generator().manual_seed(seed))


def _maxdiff(a, b) -> float:
    return float((a.float() - b.float()).abs().max())


def _explicit_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
    """Independent attention: repeat KV heads, FP32 softmax(q k^T * scale + mask) v."""
    n = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(n, 1), v.repeat_interleave(n, 1)
    s = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (scale if scale is not None else q.shape[-1] ** -0.5)
    if attn_mask is not None:
        s = s + (attn_mask.float() if attn_mask.dtype != torch.bool
                 else torch.zeros_like(attn_mask, dtype=torch.float32).masked_fill(~attn_mask, float("-inf")))
    return torch.matmul(torch.softmax(s, -1), v.float()).to(q.dtype)


def _ref_joint(attn, h, pe, k_mem, v_mem, g_bias, sb):
    """Explicit repeated-KV-head joint attention with offset-causal self keys (no cache), written from scratch."""
    B_, T, _ = h.shape
    hd = attn.head_dim
    q = attn.q_norm(attn.q_proj(h).view(B_, T, -1, hd)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(h).view(B_, T, -1, hd)).transpose(1, 2)
    v = attn.v_proj(h).view(B_, T, -1, hd).transpose(1, 2)
    cos, sin = (t.unsqueeze(1) for t in pe)
    q, k = q * cos + GR.rotate_half(q) * sin, k * cos + GR.rotate_half(k) * sin
    H, n, M = q.shape[1], q.shape[1] // k.shape[1], k_mem.shape[2]
    km, vm = (t.expand(B_, -1, -1, -1).repeat_interleave(n, 1) for t in (k_mem, v_mem))
    ks, vs = k.repeat_interleave(n, 1), v.repeat_interleave(n, 1)
    gb = g_bias if isinstance(g_bias, float) else g_bias.view(1, H, 1, 1)
    lm = q @ km.transpose(-2, -1) * attn.scaling + gb + sb.view(-1, 1, 1, M)
    ls = (q @ ks.transpose(-2, -1) * attn.scaling).masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
    o = torch.softmax(torch.cat([lm, ls], -1), -1) @ torch.cat([vm, vs], -2)
    return attn.o_proj(o.transpose(1, 2).reshape(B_, T, -1))


def _custody(seed: int = 0, n: int = 6, K: int = 4):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, D)).astype(np.float32)
    ptr = lambda u: SimpleNamespace(source_id=f"s{u}", byte_start=u, byte_end=u + 1, sha256="0" * 64)
    snap = SimpleNamespace(epoch_id=1, data_version=1, encoder_id="stub-enc", dim=D, active_ids=set(range(n)),
                           _pointer_at=ptr, _raw_x=X)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        comp = WorldStateCompiler(dim=D, n_slots=K, link_budget=2, n_heads=1, slot_interact=False)
    with torch.no_grad():
        compiled = comp.compile(X)
    art = WorldStateArtifact.bind(snap, compiled, np.arange(n, dtype=np.int64), comp)
    return snap, art, art.bind_detail_bank(snap)


class SlotBiasParityTest(unittest.TestCase):
    def test_joint_attention_matches_explicit_reference_1d_2d_prefill_decode(self):
        torch.manual_seed(0)
        r = _joint(fixed=None)
        attn = r.base_model.model.layers[1].self_attn
        c = r.base_model.config
        g = torch.Generator().manual_seed(3)
        M = 5
        real = F.scaled_dot_product_attention
        for T in (6, 1):
            h = torch.randn(2, T, c.hidden_size, generator=g)
            pe = r.base_model.model.rotary_emb(h, torch.arange(T).view(1, -1))
            for mem_b in (1, 2):
                km = torch.randn(mem_b, c.num_key_value_heads, M, c.head_dim, generator=g)
                vm = torch.randn(mem_b, c.num_key_value_heads, M, c.head_dim, generator=g)
                for sb in (torch.tensor([0.0, LN2, -1.0, LN3, 0.5]), torch.randn(2, M, generator=g),
                           torch.randn(1, M, generator=g)):
                    for gb in (0.0, 0.7, torch.randn(c.num_attention_heads, generator=g)):
                        with self.subTest(T=T, mem_b=mem_b, sb=tuple(sb.shape), gb=type(gb).__name__):
                            calls = []

                            def spy(*a, **kw):
                                calls.append(kw.get("attn_mask"))
                                return real(*a, **kw)

                            with torch.no_grad(), mock.patch.object(GR.F, "scaled_dot_product_attention", spy):
                                got = GR._joint_attention(attn, h, pe, None, None, km, vm, gb, sb)[0]
                            want = _ref_joint(attn, h, pe, km, vm, gb, sb)
                            self.assertLess(_maxdiff(got, want), 1e-5)
                            self.assertIsNotNone(calls[0])  # never the mask-free fast path with slot_bias
                            if isinstance(gb, float):  # scalar g_bias: head-broadcast mask
                                self.assertEqual(calls[0].shape[1], 1)
        # slot_bias None keeps the mask-free decode fast path (g_bias 0.0, T_q 1, no donor mask).
        calls = []
        with torch.no_grad(), mock.patch.object(GR.F, "scaled_dot_product_attention",
                                                lambda *a, **kw: calls.append(kw.get("attn_mask")) or real(*a, **kw)):
            h = torch.randn(2, 1, c.hidden_size, generator=g)
            pe = r.base_model.model.rotary_emb(h, torch.arange(1).view(1, -1))
            GR._joint_attention(attn, h, pe, None, None, km, vm, 0.0)
            GR._joint_attention(attn, h, pe, None, None, km, vm, 0.0, torch.zeros(M))
        self.assertIsNone(calls[0])
        self.assertEqual(tuple(calls[1].shape), (1, 1, 1, M + 1))
        # A multi-head donor mask with a scalar g_bias: both blocks expand to H heads before the concat.
        mh = torch.zeros(2, c.num_attention_heads, 1, 1)
        with torch.no_grad():
            a = GR._joint_attention(attn, h, pe, mh, None, km, vm, 0.0, torch.randn(2, M, generator=g))[0]
        self.assertTrue(torch.isfinite(a).all())

    def test_slot_bias_equals_duplicated_slots_reader_level_prefill_and_decode(self):
        """bias ln(2) on one slot == that slot present twice at the same position (exact softmax identity)."""
        r = _joint()
        kv = _kv(r, 3)
        dup = {l: (torch.cat([k, k[:, :, 1:2]], 2), torch.cat([v, v[:, :, 1:2]], 2)) for l, (k, v) in kv.items()}
        m_bias = LatentMemoryInput(native_kv=kv, slot_positions=torch.tensor([0, 2, 3]), prefix_len=5,
                                   slot_bias=torch.tensor([0.0, LN2, 0.0]))
        m_dup = LatentMemoryInput(native_kv=dup, slot_positions=torch.tensor([0, 2, 3, 2]), prefix_len=5)
        ids = _ids()
        with torch.no_grad():
            self.assertLess(_maxdiff(r(input_ids=ids, memory=m_bias).logits, r(input_ids=ids, memory=m_dup).logits), 1e-5)
            caches = [DynamicCache(), DynamicCache()]
            outs = [r(input_ids=ids, past_key_values=c, use_cache=True, memory=m) for c, m in zip(caches, (m_bias, m_dup))]
            for _ in range(3):  # single-token decode steps
                nxt = outs[0].logits[:, -1:].argmax(-1)
                outs = [r(input_ids=nxt, past_key_values=c, use_cache=True, memory=m)
                        for c, m in zip(caches, (m_bias, m_dup))]
                self.assertLess(_maxdiff(outs[0].logits, outs[1].logits), 1e-5)
            # [B, M] bias: each row matches its own [M] run; the bias moves the logits.
            sb2 = torch.tensor([[0.0, LN2, 0.0], [0.0, 0.0, LN3]])
            both = r(input_ids=ids, memory=LatentMemoryInput(native_kv=kv, slot_positions=torch.tensor([0, 2, 3]),
                                                             prefix_len=5, slot_bias=sb2)).logits
            for b in range(2):
                row = r(input_ids=ids[b:b + 1], memory=LatentMemoryInput(
                    native_kv=kv, slot_positions=torch.tensor([0, 2, 3]), prefix_len=5, slot_bias=sb2[b])).logits
                self.assertLess(_maxdiff(both[b:b + 1], row), 1e-5)
            plain = r(input_ids=ids, memory=LatentMemoryInput(native_kv=kv, slot_positions=torch.tensor([0, 2, 3]),
                                                              prefix_len=5)).logits
            self.assertGreater(_maxdiff(both, plain), 1e-4)


class SlotBiasValidationCustodyTest(unittest.TestCase):
    def test_validation_fails_closed(self):
        r, add = _joint(), GatedLatentReader(_donor(), D, attach_layers=(0, 1, 2)).eval()
        kv = _kv(r, 3)
        mk = lambda sb, **kw: LatentMemoryInput(native_kv=kv, slot_bias=sb, **kw)
        with self.assertRaises(ValueError):
            mk(torch.zeros(3, requires_grad=True))
        with self.assertRaises(ValueError):
            mk(torch.tensor([0.0, float("nan"), 0.0]))
        with self.assertRaises(ValueError):
            mk(torch.tensor([0.0, float("inf"), 0.0]))
        with self.assertRaises(TypeError):
            mk(torch.tensor([0, 1, 2]))
        with self.assertRaises(ValueError):
            mk(torch.zeros(1, 1, 3))
        with self.assertRaises(ValueError), torch.no_grad():  # wrong M on every memory-bearing layer
            r.prepare_memory(mk(torch.zeros(4)))
        with self.assertRaises(ValueError), torch.no_grad():  # one layer carries a different slot count
            bad = dict(kv)
            bad[1] = (kv[1][0][:, :, :2], kv[1][1][:, :, :2])
            r.prepare_memory(LatentMemoryInput(native_kv=bad, slot_bias=torch.zeros(3)))
        with self.assertRaises(ValueError), torch.no_grad():  # additive mode has no joint memory logits
            add.prepare_memory(mk(torch.zeros(3)))
        with self.assertRaises(ValueError), torch.no_grad():  # [3, M] bias vs query batch 2
            r(input_ids=_ids(2), memory=mk(torch.zeros(3, 3)))
        caller = torch.tensor([0.0, LN2, 0.0])
        m = mk(caller)
        caller.fill_(5.0)  # private clone: the caller's tensor cannot move the bias
        self.assertTrue(torch.equal(m.slot_bias, torch.tensor([0.0, LN2, 0.0])))

    def test_legacy_digests_byte_identical_and_bias_binding(self):
        # Golden values computed from the pre-slot_bias gated_reader (HEAD 38e74e3c).
        K = torch.arange(48, dtype=torch.float32).view(1, 2, 3, 8) / 7
        G = torch.arange(8, dtype=torch.float32).view(2, 4)
        self.assertEqual(GR._slots_digest(None, None, None, None, {3: (K, K * 2 + 1)}, (torch.tensor([0, 2, 5]), 6)),
                         "bfae267c25952721bd5caadb34039657283fb49e4aa49507a132f666a94ad637")
        self.assertEqual(GR._slots_digest(G, G + 0.5, (1, 2), "abc", None, None),
                         "0755a563fe5ba9f1bb1a6167a7b2e0ad4c45fabcd6eecbf42a29120425bf9eed")
        base = tiny_donor(num_layers=2, vocab=256, max_pos=128)
        k = torch.arange(2 * 3 * 16, dtype=torch.float32).view(2, 3, 16) / 50
        nkv = {0: (k, k + 1), 1: (k * 2, k - 1)}
        pos = torch.tensor([0, 1, 4])
        for fixed, want in ((0.0, "6cd229a5b2fc33f3ba4b4e988bad2cb4c07609ee55373043291c5a7e4214d21c"),
                            (None, "dc0352c211174cbe2d78849147dd256a32eae0e7e7744835421edc2ade5a6cf9")):
            r = GatedLatentReader(base, 8, attach_layers=(0, 1), attachment_mode="joint", fixed_joint_bias=fixed)
            mem = LatentMemoryInput(native_kv=nkv, slot_positions=pos, prefix_len=5)
            with torch.no_grad():
                self.assertEqual(r._binding_digest(r.prepare_memory(mem)), want)
                d_a = r._binding_digest(r.prepare_memory(LatentMemoryInput(
                    native_kv=nkv, slot_positions=pos, prefix_len=5, slot_bias=torch.tensor([0.0, LN2, 0.0]))))
                d_b = r._binding_digest(r.prepare_memory(LatentMemoryInput(
                    native_kv=nkv, slot_positions=pos, prefix_len=5, slot_bias=torch.tensor([0.0, LN3, 0.0]))))
                d_64 = r._binding_digest(r.prepare_memory(LatentMemoryInput(
                    native_kv=nkv, slot_positions=pos, prefix_len=5, slot_bias=torch.tensor([0.0, LN2, 0.0]).double())))
            self.assertEqual(len({want, d_a, d_b, d_64}), 4)  # bias bytes AND dtype are bound
            r.remove_hooks()
        # A cache prefilled under one bias is rejected under a bias-only change (and accepted under the same bias).
        r = _joint()
        kv = _kv(r, 3)
        mk = lambda sb: LatentMemoryInput(native_kv=kv, slot_positions=torch.tensor([0, 2, 3]), prefix_len=5,
                                          slot_bias=sb)
        ids = _ids(1)
        with torch.no_grad():
            cache = DynamicCache()
            r(input_ids=ids, past_key_values=cache, use_cache=True, memory=mk(torch.tensor([0.0, LN2, 0.0])))
            with self.assertRaises(ValueError):
                r(input_ids=ids[:, -1:], past_key_values=cache, use_cache=True, memory=mk(torch.tensor([0.0, LN3, 0.0])))
            with self.assertRaises(ValueError):
                r(input_ids=ids[:, -1:], past_key_values=cache, use_cache=True, memory=mk(None))
            self.assertEqual(cache.get_seq_length(), ids.shape[1])
            r(input_ids=ids[:, -1:], past_key_values=cache, use_cache=True, memory=mk(torch.tensor([0.0, LN2, 0.0])))
            # Unpinned memo keys on slot_bias._version: an in-place bias edit re-digests (and re-projects).
            prep = r.prepare_memory(mk(torch.tensor([0.0, LN2, 0.0])))
            d0 = prep._memory_digest()
            prep.slot_bias.add_(1.0)
            self.assertNotEqual(prep._memory_digest(), d0)
            out1 = r(input_ids=ids, memory=prep).logits
            prep.slot_bias.sub_(1.0)
            self.assertNotEqual(_maxdiff(r(input_ids=ids, memory=prep).logits, out1), 0.0)

    def test_artifact_backed_slot_bias_mutation_fails_closed(self):
        r = _joint()
        snap, art, bank = _custody()
        kv = _kv(r, 3)
        S = 4 + 3  # 4 bridged G slots + 3 native slots per layer
        sb = torch.linspace(0.0, 1.0, S)
        mk = lambda **kw: LatentMemoryInput.from_world_state(art, bank, snapshot=snap, native_kv=kv,
                                                             slot_positions=torch.arange(S), prefix_len=S, **kw)
        live, plain = mk(slot_bias=sb), mk()
        self.assertNotEqual(live._slots_sha256, plain._slots_sha256)
        ids = _ids(1)
        with torch.no_grad():
            want = r(input_ids=ids, memory=live).logits
            self.assertGreater(_maxdiff(want, r(input_ids=ids, memory=plain).logits), 1e-5)
        live.slot_bias[1] += 0.25
        with self.assertRaises(StaleWorldStateError), torch.no_grad():
            r(input_ids=ids, memory=live)
        live.slot_bias[1] -= 0.25
        # Edit-and-revert around projection: projection and attention only see the verified private clone.
        mem = mk(slot_bias=sb)
        real = GatedLatentReader._place_memory
        seen = []

        def aba(self_, kv_, pos, plen):
            mem.slot_bias.neg_()  # edit the caller-held tensor ...
            seen.append(1)
            try:
                return real(self_, kv_, pos, plen)
            finally:
                mem.slot_bias.neg_()  # ... and revert before the final custody check

        with mock.patch.object(GatedLatentReader, "_place_memory", aba), torch.no_grad():
            got = r(input_ids=ids, memory=mem).logits
        self.assertTrue(seen)
        self.assertEqual(_maxdiff(got, want), 0.0)
        # Unreverted edit between projection and release: the final custody check fails closed.
        mem2 = mk(slot_bias=sb)
        with mock.patch.object(GatedLatentReader, "_place_memory",
                               lambda s, *a: (mem2.slot_bias.add_(1.0), real(s, *a))[1]), \
                self.assertRaises(StaleWorldStateError), torch.no_grad():
            r(input_ids=ids, memory=mem2)


class AutogradAndStepTest(unittest.TestCase):
    def test_unpinned_grad_matches_explicit_attention_adamw_and_memory_none(self):
        base = _donor()
        untouched = copy.deepcopy(base)
        r = _joint(base)
        c = base.config
        L, M = c.num_hidden_layers, 6
        g = torch.Generator().manual_seed(7)
        sink = torch.randn(L, 2, c.num_key_value_heads, 1, c.head_dim, generator=g)
        comp = B.CompressedKV(tuple(range(L)), sink, torch.randn(L, 2, c.num_key_value_heads, M - 1, c.head_dim, generator=g),
                              torch.tensor([0, 2, 5, 7, 9, 11]), 13,
                              torch.tensor([0.0, LN2, LN3, LN2, 0.0, LN3]), [])
        ids = _ids(1, 5)
        with torch.no_grad():
            self.assertTrue(torch.equal(r(input_ids=_ids(2), memory=None).logits, untouched(input_ids=_ids(2)).logits))
            teacher = B.compact_teacher(untouched(input_ids=_ids(1, 5, seed=9)).logits[0, -3:], top_k=16)

        def grads(explicit: bool) -> torch.Tensor:
            body = torch.nn.Parameter(comp.body.clone())
            ctx = (mock.patch.object(GR.F, "scaled_dot_product_attention", _explicit_sdpa) if explicit
                   else contextlib.nullcontext())
            with ctx:
                logits = r(input_ids=ids, memory=B.slot_memory(comp, body), use_cache=False, logits_to_keep=3).logits[0]
                B.kl_topk_other(teacher, logits).mean().backward()
            return body.grad

        g_fused, g_ref = grads(False), grads(True)
        self.assertTrue(torch.isfinite(g_fused).all() and float(g_fused.abs().max()) > 0)
        self.assertLess(_maxdiff(g_fused, g_ref), 1e-5)
        self.assertTrue(all(p.grad is None for p in base.parameters()))  # donor stays frozen
        # Two AdamW(foreach=False) steps: finite, the parameter moves and the loss drops.
        body = torch.nn.Parameter(comp.body.clone())
        opt = torch.optim.AdamW([body], lr=5e-2, foreach=False)
        losses = []
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            loss = B.kl_topk_other(teacher, r(input_ids=ids, memory=B.slot_memory(comp, body), use_cache=False,
                                              logits_to_keep=3).logits[0]).mean()
            losses.append(float(loss.detach()))
            if len(losses) < 3:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(body, 1.0, foreach=False)
                opt.step()
        self.assertTrue(all(map(math.isfinite, losses)))
        self.assertLess(losses[2], losses[0])
        self.assertTrue(torch.equal(comp.sink, sink))  # the sink is never an optimizer parameter
        with torch.no_grad():
            self.assertTrue(torch.equal(r(input_ids=_ids(2), memory=None).logits, untouched(input_ids=_ids(2)).logits))
        # Step 0: distilled init through the shared builder == zero-SGD memory, bitwise.
        self.assertTrue(B.step0_equal(r, comp, ids[0].tolist())["passed"])

    def test_distill_checkpoint_resume_is_bitwise(self):
        r = _joint()
        c = r.base_model.config
        L, M = c.num_hidden_layers, 5
        g = torch.Generator().manual_seed(4)
        comp = B.CompressedKV(tuple(range(L)), torch.randn(L, 2, c.num_key_value_heads, 1, c.head_dim, generator=g),
                              torch.randn(L, 2, c.num_key_value_heads, M - 1, c.head_dim, generator=g),
                              torch.tensor([0, 1, 3, 5, 7]), 9, torch.tensor([0.0, LN2, LN2, LN2, LN2]), [])
        with torch.no_grad():
            tg = {f"p{i}": {"suffix": _ids(1, 4, seed=i)[0].tolist(), "answer_ids": [5, 6, 2],
                            **B.compact_teacher(torch.randn(3, V, generator=g), top_k=8)} for i in range(3)}
        sched = B.make_schedule(list(tg), 5, 2, 0)
        self.assertEqual(sched, B.make_schedule(list(tg), 5, 2, 0))
        rt = _Runtime("cpu")
        kw = dict(lr=1e-2, warmup=1)
        ref, log = B.distill_kv_slots(r, comp, tg, sched, rt, **kw)
        self.assertTrue(log["finite"] and log["steps"] == 5)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(B, "CKPT_EVERY", 2):
            ck = Path(d) / "c.pt"
            real = B._admit

            def boom(rt_, label):
                if label.endswith("_3_fwd"):
                    raise RuntimeError("simulated thermal halt")
                real(rt_, label)

            with mock.patch.object(B, "_admit", boom), self.assertRaises(RuntimeError):
                B.distill_kv_slots(r, comp, tg, sched, rt, ckpt=ck, **kw)
            self.assertEqual(torch.load(ck, weights_only=True)["step"], 2)
            for bad in (dict(kw, lr=2e-2), dict(kw, warmup=2)):  # a changed recipe never reuses the checkpoint
                with self.assertRaisesRegex(RuntimeError, "fingerprint mismatch"):
                    B.distill_kv_slots(r, comp, tg, sched, rt, ckpt=ck, **bad)
            with self.assertRaisesRegex(RuntimeError, "fingerprint mismatch"):
                B.distill_kv_slots(r, comp, tg, sched[:4] + [sched[0]], rt, ckpt=ck, **kw)
            with self.assertRaisesRegex(RuntimeError, "fingerprint mismatch"):
                B.distill_kv_slots(r, comp, tg, sched, rt, ckpt=ck, init_body=comp.body + 1, **kw)
            got, log2 = B.distill_kv_slots(r, comp, tg, sched, rt, ckpt=ck, **kw)
        self.assertTrue(torch.equal(got, ref))
        self.assertEqual(log2["loss_last"], log["loss_last"])


class CompressionTest(unittest.TestCase):
    def _chunked_kv(self, r, N, M, seed=0):
        """Per layer [1, H_kv, N, hd] K/V whose tokens are constant inside every compression chunk."""
        g = torch.Generator().manual_seed(seed)
        c = r.base_model.config
        chunks = B.chunk_bounds(N, M)
        kv = {}
        for l in r.attach_layers:
            k = torch.randn(1, c.num_key_value_heads, N, c.head_dim, generator=g)
            v = torch.randn(1, c.num_key_value_heads, N, c.head_dim, generator=g)
            for s, e in chunks:
                k[:, :, s:e], v[:, :, s:e] = k[:, :, s:s + 1], v[:, :, s:s + 1]
            kv[l] = (k, v)
        return kv, chunks

    def test_identical_key_chunks_recover_expanded_memory_exactly(self):
        r = _joint()
        for N, M in ((13, 5), (12, 5), (17, 7)):  # equal and unequal chunk sizes
            with self.subTest(N=N, M=M):
                kv, chunks = self._chunked_kv(r, N, M)
                comp = B.compress_kv_normed_logr(kv, M)
                sizes = [e - s for s, e in chunks]
                self.assertEqual(len(chunks), M - 1)
                self.assertEqual((chunks[0][0], chunks[-1][1]), (1, N))
                self.assertTrue(all(sz >= 1 for sz in sizes))
                self.assertEqual(comp.n_slots, M)
                self.assertEqual(comp.prefix_len, N)
                self.assertEqual(comp.slot_positions.tolist(), [0] + [round((s + e - 1) / 2) for s, e in chunks])
                self.assertTrue(torch.allclose(comp.slot_bias, torch.tensor([0.0] + [math.log(z) for z in sizes])))
                self.assertFalse(comp.slot_bias.requires_grad)
                mem = B.slot_memory(comp)
                for i, l in enumerate(comp.layers):
                    k, v = kv[l]
                    self.assertTrue(torch.equal(comp.sink[i, 0], k[0, :, :1]) and torch.equal(comp.sink[i, 1], v[0, :, :1]))
                    self.assertEqual(mem.native_kv[l][0].shape[2], M)
                    self.assertLess(_maxdiff(comp.body[i, 0], k[0, :, [s for s, _ in chunks]]), 1e-5)
                    self.assertLess(_maxdiff(comp.body[i, 1], v[0, :, [s for s, _ in chunks]]), 1e-6)
                # Expanded reference: every chunk token at the chunk midpoint, no bias (duplicate positions allowed).
                exp_pos = torch.zeros(N, dtype=torch.long)
                for (s, e), p in zip(chunks, comp.slot_positions[1:].tolist()):
                    exp_pos[s:e] = p
                expanded = LatentMemoryInput(native_kv=kv, slot_positions=exp_pos, prefix_len=N)
                ids = _ids(2)
                with torch.no_grad():
                    self.assertLess(_maxdiff(r(input_ids=ids, memory=mem).logits,
                                             r(input_ids=ids, memory=expanded).logits), 1e-4)

    def test_cancelled_and_tiny_chunks_stay_finite(self):
        r = _joint(layers=2)
        c = r.base_model.config
        N, M = 9, 3  # chunks [1, 5), [5, 9)
        g = torch.Generator().manual_seed(2)
        kv = {}
        for l in r.attach_layers:
            k = torch.randn(1, c.num_key_value_heads, N, c.head_dim, generator=g)
            k[:, :, 1:3], k[:, :, 3:5] = k[:, :, 1:3], -k[:, :, 1:3]  # chunk 1: zero mean, nonzero RMS
            k[:, :, 5:9] = 1e-9 * torch.randn(1, c.num_key_value_heads, 4, c.head_dim, generator=g)  # tiny chunk
            kv[l] = (k, torch.randn(1, c.num_key_value_heads, N, c.head_dim, generator=g))
        comp = B.compress_kv_normed_logr(kv, M)
        self.assertTrue(torch.isfinite(comp.body).all())
        self.assertLess(float(comp.body[:, 0, :, 0].abs().max()), 1e-6)  # cancelled mean: rounding residue, unscaled
        self.assertLess(float(comp.body[:, 0, :, 1].abs().max()), 1e-6)  # below RMS_EPS: never blown up
        with torch.no_grad():
            self.assertTrue(torch.isfinite(r(input_ids=_ids(1), memory=B.slot_memory(comp)).logits).all())
        with self.assertRaises(ValueError):
            B.chunk_bounds(4, 5)  # more slots than tokens


class KLTest(unittest.TestCase):
    def test_topk_other_kl_exact_and_tail(self):
        g = torch.Generator().manual_seed(0)
        Vv, k = 50, 8
        s = torch.randn(3, Vv, generator=g, dtype=torch.float64).float().requires_grad_(True)
        # Support inside the top-k: equals the exact full-vocab KL, OTHER mass exactly 0.
        t = torch.full((3, Vv), float("-inf"))
        ids = torch.stack([torch.randperm(Vv, generator=g)[:k] for _ in range(3)])
        t.scatter_(1, ids, torch.randn(3, k, generator=g))
        comp = B.compact_teacher(t, k)
        self.assertEqual(float(comp["other"].abs().max()), 0.0)
        p, logq = torch.softmax(t, -1), torch.log_softmax(s, -1)
        exact = (torch.xlogy(p, p) - p * logq).sum(-1)
        got = B.kl_topk_other(comp, s)
        self.assertLess(_maxdiff(got, exact), 1e-5)
        # Mass outside the top-k: positive finite coarse KL over {top-k} + OTHER, never renormalized, <= exact KL.
        t2 = torch.randn(3, Vv, generator=g)
        comp2 = B.compact_teacher(t2, 4)
        self.assertTrue(bool((comp2["other"] > 0.1).all()))
        self.assertLess(_maxdiff(comp2["probs"].sum(-1) + comp2["other"], torch.ones(3)), 1e-5)
        p2, q2 = torch.softmax(t2.double(), -1), torch.softmax(s.detach().double(), -1)
        mask = torch.zeros_like(p2, dtype=torch.bool).scatter_(1, comp2["ids"], True)
        po, qo = (p2 * ~mask).sum(-1), (q2 * ~mask).sum(-1)
        coarse = (torch.where(mask, p2 * (p2.log() - q2.log()), 0.0)).sum(-1) + po * (po.log() - qo.log())
        got2 = B.kl_topk_other(comp2, s)
        self.assertLess(_maxdiff(got2, coarse), 1e-5)
        self.assertTrue(bool((got2 > 0).all()) and bool(torch.isfinite(got2).all()))
        self.assertTrue(bool((got2.double() <= (p2 * (p2.log() - q2.log())).sum(-1) + 1e-6).all()))
        got2.sum().backward()
        self.assertTrue(torch.isfinite(s.grad).all())
        # Degenerate k == V (empty OTHER): finite value and gradient.
        s.grad = None
        B.kl_topk_other(B.compact_teacher(t2, Vv), s).sum().backward()
        self.assertTrue(torch.isfinite(s.grad).all())


class WorldAndDecisionTest(unittest.TestCase):
    def test_world_zero_leakage_manifests_and_a_only_isolation(self):
        w = B.build_world(0)
        rep = B.leakage_report(w)
        self.assertTrue(rep["ok"], rep["problems"])
        self.assertEqual((w["n_pairs"], len(w["doc_order"]), rep["n_two_hop"]), (64, 128, 128))
        self.assertEqual(B.world_sha256(w), B.world_sha256(B.build_world(0)))
        self.assertNotEqual(B.world_sha256(w), B.world_sha256(B.build_world(1)))
        man = w["manifests"]
        self.assertEqual((len(man["edit"]), len(man["withdraw"]), len(man["bridge"])), (16, 8, 8))
        self.assertFalse(set(man["edit"]) & set(man["withdraw"]))
        flat = [i for pr in man["reassign"] for i in pr]
        self.assertEqual(len(flat), 8)
        self.assertFalse(set(flat) & (set(man["edit"]) | set(man["withdraw"])))
        self.assertTrue(all(w["pairs"][a]["family"] == w["pairs"][b]["family"] for a, b in man["reassign"]))
        for p in w["pairs"]:
            A, Bd = B.doc_text(w, f"A{p['i']}"), B.doc_text(w, f"B{p['i']}")
            self.assertTrue(B._mentions(A, p["X"]) and B._mentions(A, p["Y"]) and not B._mentions(A, p["Z"]))
            self.assertTrue(B._mentions(Bd, p["Y"]) and B._mentions(Bd, p["Z"]) and not B._mentions(Bd, p["X"]))
            self.assertEqual(len(p["Z"].split()), 2)
            if p["Z_edit"]:
                self.assertEqual(len(p["Z_edit"].split()), 2)
        self.assertTrue(all(a[1:] != b[1:] for a, b in zip(w["doc_order"], w["doc_order"][1:])))
        train_q = {q["question"] for q in w["train_probes"]}
        self.assertEqual({q["hop"] for q in w["train_probes"]}, {"A", "B"})
        self.assertFalse(train_q & {q["question"] for q in w["heldout_probes"]})  # held-out phrasings too
        self.assertEqual({q["phrasing"] for q in w["train_probes"]}, set(B.TRAIN_PHRASINGS))
        # Tampering is caught: a 2-hop question smuggled into training, a Z leaked into an A doc.
        bad = copy.deepcopy(w)
        bad["train_probes"].append(dict(next(q for q in w["heldout_probes"] if q["hop"] == "2hop"), hop="A"))
        self.assertFalse(B.leakage_report(bad)["ok"])
        bad2 = copy.deepcopy(w)
        bad2["pairs"][1]["Y"] = bad2["pairs"][1]["Z"]
        self.assertFalse(B.leakage_report(bad2)["ok"])
        # Corpus variants: A-only has no B doc and no target entity; edit swaps exactly the manifest targets.
        zs = [n for p in w["pairs"] for n in (p["Z"], p["Z_edit"]) if n]
        a_only = B.corpus_docs(w, "a_only")
        self.assertEqual({d[0] for d, _ in a_only}, {"A"})
        self.assertEqual(len(a_only), 64)
        self.assertFalse(any(B._mentions(t, z) for _, t in a_only for z in zs))
        wd = {d for d, _ in B.corpus_docs(w, "withdraw")}
        self.assertEqual(set(w["doc_order"]) - wd, {f"B{i}" for i in man["withdraw"]})
        for i in man["edit"]:
            p = w["pairs"][i]
            t = B.doc_text(w, f"B{i}", "edit")
            self.assertTrue(B._mentions(t, p["Z_edit"]) and not B._mentions(t, p["Z"]))
            q = next(q for q in w["heldout_probes"] if q["hop"] == "2hop" and q["pair"] == i)
            self.assertEqual(B.expected_answer(w, q, "edit"), p["Z_edit"])
        a, b = man["reassign"][0]
        q = next(q for q in w["heldout_probes"] if q["hop"] == "2hop" and q["pair"] == a)
        self.assertEqual(B.expected_answer(w, q, "reassign"), w["pairs"][b]["Z"])
        self.assertTrue(B._mentions(B.doc_text(w, f"A{a}", "reassign"), w["pairs"][b]["Y"]))
        # A-only prefill isolation at the token level (prompt segments are concatenated ids).
        P = B.Prompts(PromptTokenizer(SmokeTokenizer(), B.SYSTEM_PROMPT), w)
        ids_a, ids_full = P.corpus("a_only"), P.corpus("base")
        self.assertEqual(ids_a[:len(P.pre)], P.pre)
        self.assertEqual(len(ids_a), len(P.pre) + sum(len(P.doc(d)) for d, _ in a_only))
        self.assertGreater(len(ids_full), len(ids_a))
        self.assertEqual(B.answer_em("the Rontou Gairail office.", "Rontou Gairail"), 1.0)
        self.assertEqual(B.answer_em("Rontou", "Rontou Gairail"), 0.0)

    def test_decision_table_precedence(self):
        def world(two=0.6, zero=0.4, a_only=0.0, one=(0.9, 0.9), edit_new=0.6, valid=True):
            e = {"old": 0.0, "new": edit_new, "pre_edit": 0.6, "unedited_drop": 0.0, "revised_zero_sgd_new": 0.3,
                 "fresh_new": 0.62}
            m = {"two_hop_em": {"distilled_kv_slots": two, "zero_sgd_normed_logr_negrope": zero,
                                "distilled_kv_a_only": a_only},
                 "one_hop_em": {"distilled_kv_slots": {"A": one[0], "B": one[1]}},
                 "edit": e, "withdraw": {"old": 0.0, "unedited_drop": 0.01, "pre_withdraw": 0.6}}
            return {"oracle_valid": valid, "n_qualified": 50 if valid else 10, "n_pairs": 64,
                    "M": {"256": m, "64": dict(m, two_hop_em=dict(m["two_hop_em"], distilled_kv_slots=0.1))}}

        v = lambda **ws: B.decide_verdict(ws)["verdict"]
        self.assertEqual(v(a=world(), b=world()), "ADVANCE")
        self.assertEqual(v(a=world(), b=world(valid=False)), "INVALID_ORACLE")  # invalid outranks everything
        self.assertEqual(v(a=world(), b=world(zero=0.55)), "PIVOT_OBJECTIVE")  # 2-hop margin missed in ONE world
        self.assertEqual(v(a=world(two=0.2), b=world(two=0.2)), "PIVOT_OBJECTIVE")
        # A 2-hop hit with a failed control is never a pivot: INCONCLUSIVE.
        self.assertEqual(v(a=world(), b=world(a_only=0.1)), "INCONCLUSIVE")  # A-only leak control
        self.assertEqual(v(a=world(edit_new=0.4), b=world()), "INCONCLUSIVE")  # edit gate
        missing = world()
        del missing["M"]["256"]["edit"]["fresh_new"]
        self.assertEqual(v(a=missing, b=world()), "INCONCLUSIVE")  # missing evidence never advances
        self.assertEqual(v(a=world(two=0.2, one=(0.9, 0.8)), b=world()), "INCONCLUSIVE")  # 1-hop B < 0.85
        self.assertEqual(B.decide_verdict({})["verdict"], "INCONCLUSIVE")
        rep = B.decide_verdict({"a": world(), "b": world()})
        self.assertEqual(rep["secondary_two_hop_and_a_only"], {"a": False, "b": False})  # M=64 EM 0.1: reported only
        self.assertTrue(B.decide_verdict({"a": world(), "b": world()}, 256, 256)["secondary_two_hop_and_a_only"]["a"])
        self.assertFalse(B.edit_pass({"old": 0.0, "new": 0.5, "pre_edit": 0.6, "unedited_drop": 0.0,
                                      "revised_zero_sgd_new": 0.45, "fresh_new": 0.5}))  # < +0.10 over revised


class RuntimePathsTest(unittest.TestCase):
    def test_fork_cache_never_writes_the_prefix(self):
        r = _joint()
        rt = _Runtime("cpu")
        pre, suf = _ids(1, 9, seed=3)[0].tolist(), _ids(1, 4, seed=4)[0].tolist()
        kv, pc = B.prefill(r, pre, rt, "t")
        self.assertEqual(set(kv), set(r.attach_layers))
        refs = [(l.keys, l.values, l.keys.clone(), l.values.clone()) for l in pc.layers]
        a = B.greedy(r, suf, past=B.fork_cache(pc), rt=rt, tag="a", n_new=4)
        b = B.greedy(r, suf, past=B.fork_cache(pc), rt=rt, tag="b", n_new=4)
        full = B.greedy(r, pre + suf, rt=rt, tag="c", n_new=4)
        self.assertEqual((a, b), (full, full))
        self.assertEqual(pc.get_seq_length(), len(pre))
        for layer, (k, v, k0, v0) in zip(pc.layers, refs):
            self.assertTrue(layer.keys is k and layer.values is v)
            self.assertTrue(torch.equal(k, k0) and torch.equal(v, v0))

    def test_chunked_prefill_matches_unchunked_and_paces_each_chunk_without_nesting(self):
        r = _joint()
        pre = _ids(1, 40, seed=5)[0].tolist()  # 40 = 3 * 13 + 1: exercises a 1-token tail chunk
        x = torch.tensor([pre])
        ref_kv, _sel = GR.extract_attached_prerope_kv(r, x, keep_slots=None)
        ref_cache = DynamicCache()
        r(input_ids=x, past_key_values=ref_cache, use_cache=True, memory=None, logits_to_keep=1)

        class _DepthRT(_FakeRT):
            depth = max_depth = n_bursts = 0

            @contextlib.contextmanager
            def burst(self):
                self.depth += 1
                self.n_bursts += 1
                self.max_depth = max(self.max_depth, self.depth)
                try:
                    yield
                finally:
                    self.depth -= 1

        rt = _DepthRT()
        kv, cache = B.prefill(r, pre, rt, "t", chunk_size=13)
        self.assertEqual(set(kv), set(ref_kv))
        for l, (k, v) in kv.items():
            self.assertEqual((k.shape, v.shape), (ref_kv[l][0].shape, ref_kv[l][1].shape))
            self.assertTrue(k.is_contiguous() and v.is_contiguous())
            self.assertLess(max(_maxdiff(k, ref_kv[l][0]), _maxdiff(v, ref_kv[l][1])), 1e-5)
        self.assertEqual(cache.get_seq_length(), len(pre))
        for got, ref in zip(cache.layers, ref_cache.layers, strict=True):
            self.assertLess(max(_maxdiff(got.keys, ref.keys), _maxdiff(got.values, ref.values)), 1e-5)
        # One un-nested burst per chunk plus one for the final K/V concat, each breathing on exit; hooks removed.
        self.assertEqual((rt.max_depth, rt.n_bursts), (1, 5))
        self.assertEqual(rt.breaths, ["t_c0", "t_c13", "t_c26", "t_c39", "t_cat"])
        layers = r.base_model.model.layers
        self.assertTrue(all(not layers[l].self_attn.k_norm._forward_hooks and not layers[l].self_attn.v_proj._forward_hooks
                            for l in r.attach_layers))
        rt2 = _DepthRT()
        kv2, none = B.prefill(r, pre, rt2, "u", chunk_size=13, need_cache=False)
        self.assertIsNone(none)
        self.assertEqual((rt2.max_depth, rt2.breaths), (1, ["u_c0", "u_c13", "u_c26", "u_c39", "u_cat"]))
        self.assertTrue(all(torch.equal(kv2[l][0], kv[l][0]) and torch.equal(kv2[l][1], kv[l][1]) for l in kv))

    def test_sdpa_preflight_body_on_cpu_and_fail_closed_entry(self):
        r = _joint(base=tiny_donor(num_layers=2, vocab=V, max_pos=512))
        rep = B.sdpa_backward_check(r, None)  # default M in {64, 256}
        self.assertEqual([(c["M"], c["T_q"]) for c in rep["cases"]], [(64, 17), (64, 1), (256, 17), (256, 1)])
        self.assertTrue(all(c["finite"] and c["max_abs_out_diff"] < 1e-4 for c in rep["cases"]))
        self.assertTrue(all(set(c["rel_grad_err"]) == {"dQ", "dK_mem", "dV_mem", "dX_hidden"} for c in rep["cases"]))
        self.assertTrue(all(e < 1e-4 for c in rep["cases"] for e in c["rel_grad_err"].values()))
        self.assertEqual([c["decode_cache_tokens"] for c in rep["cases"]], [0, B.PREFLIGHT_DECODE_CTX] * 2)
        fs = rep["full_step"]
        self.assertTrue(fs["grad_finite"] and fs["updated"] and fs["grad_abs_max"] > 0 and fs["param_delta_abs_max"] > 0)
        self.assertEqual(fs["weight_decay"], 0.0)
        rt = _Runtime("cpu")
        for bad in (("MATH",), ("CUDNN_ATTENTION", "MATH"), ()):
            with self.assertRaises(ValueError):
                B.preflight_cuda_sdpa_backward(r, rt, backends=bad)
        with self.assertRaises(RuntimeError) as cm:  # fused kernels cannot run on CPU: fail closed, never MATH
            B.preflight_cuda_sdpa_backward(r, rt, backends=("CUDNN_ATTENTION",))
        self.assertIn("no fused SDPA backend passed", str(cm.exception))
        self.assertIn("No viable backend", str(cm.exception))  # rejected by SDPA dispatch itself, not elsewhere

    def test_smoke_tiny_end_to_end_and_resume(self):
        res = B.run_smoke_tiny()
        self.assertTrue(res["resume_identical"])
        self.assertEqual(res["verdict"]["verdict"], "INVALID_ORACLE")  # a random donor never qualifies pairs
        w = res["worlds"]["7"]
        self.assertTrue(w["memory_none_gate"]["passed"] and w["parity"]["passed"] and w["leakage"]["ok"])
        for M in ("24", "12"):
            self.assertTrue(w["M"][M]["step0"]["passed"] and w["M"][M]["train"]["finite"])
            self.assertEqual(set(w["M"][M]["two_hop_em"]),
                             {"memory_none", "full_text_oracle", "truncated_text_equal_budget",
                              "zero_sgd_normed_logr_negrope", "distilled_kv_a_only", "distilled_kv_slots"})
        self.assertEqual({"edit", "withdraw", "reassign"} & set(w["M"]["24"]), {"edit", "withdraw", "reassign"})
        self.assertIn("w7_M24_editwarm.pt", res["ckpts"])
        for f in ("w7_M24_withdraw.pt", "w7_M24_reassign.pt", "w7_teacher_base.pt", "w7_teacher_edit_M24.pt",
                  "w7_teacher_reassign_M24.pt"):
            self.assertIn(f, res["ckpts"])
        self.assertNotIn("w7_teacher_withdraw_M24.pt", res["ckpts"])  # withdrawal never builds a doc-free teacher
        wd = w["M"]["24"]["withdraw"]
        self.assertEqual((wd["n_manifest"], wd["n_qualifying"]), (4, 4))  # force: every pair scored
        self.assertTrue({"distilled_kv_slots_new", "distilled_kv_slots_old"} <= set(w["M"]["24"]["reassign"]))

class CustodyNoBypassTest(unittest.TestCase):
    """Audit P1-1: attention reads only a per-request bias derived from slot_bias (no mutable cached kv_bias)."""

    def _spy(self):
        seen = []
        real = GR._joint_attention

        def spy(*a, **kw):
            seen.append(a[8] if len(a) > 8 else kw.get("slot_bias"))
            return real(*a, **kw)

        return seen, mock.patch.object(GR, "_joint_attention", spy)

    def test_no_cached_bias_field_and_fresh_clone_per_request(self):
        r = _joint()
        self.assertNotIn("kv_bias", GR.PreparedMemoryCache.__dataclass_fields__)
        kv = _kv(r, 3)
        ids = _ids(1)
        with torch.no_grad():
            prep = r.prepare_memory(LatentMemoryInput(native_kv=kv, slot_positions=torch.tensor([0, 2, 3]), prefix_len=5,
                                                      slot_bias=torch.tensor([0.0, LN2, 0.0])))
            seen, patch = self._spy()
            with patch:
                want = r(input_ids=ids, memory=prep).logits  # K/V cache hit (prepared above): bias via _verified_bias
                r(input_ids=ids, memory=prep)
            self.assertEqual(len(seen), 2 * len(r.attach_layers))
            self.assertTrue(all(b is not prep.slot_bias for b in seen))  # never the caller-visible tensor
            self.assertIsNot(seen[0], seen[len(r.attach_layers)])  # a fresh clone per request
            self.assertTrue(all(torch.equal(b, prep.slot_bias) for b in seen))
            self.assertFalse(any(t is seen[0] for t in vars(prep).values() if torch.is_tensor(t)))
            prep.kv_bias = torch.full((3,), 50.0)  # a planted field is never read by attention
            self.assertEqual(_maxdiff(r(input_ids=ids, memory=prep).logits, want), 0.0)
            # Unpinned in-place edit: the DynamicCache binding digest rejects the bound cache.
            cache = DynamicCache()
            r(input_ids=ids, past_key_values=cache, use_cache=True, memory=prep)
            prep.slot_bias.add_(0.5)
            with self.assertRaises(ValueError):
                r(input_ids=ids[:, -1:], past_key_values=cache, use_cache=True, memory=prep)
            self.assertEqual(cache.get_seq_length(), ids.shape[1])

    def test_pinned_prepared_bias_mutation_fails_closed_on_cache_hit(self):
        r = _joint()
        snap, art, bank = _custody()
        kv = _kv(r, 3)
        S = 4 + 3
        mem = LatentMemoryInput.from_world_state(art, bank, snapshot=snap, native_kv=kv, slot_positions=torch.arange(S),
                                                 prefix_len=S, slot_bias=torch.linspace(0.0, 1.0, S))
        ids = _ids(1)
        with torch.no_grad():
            prep = r.prepare_memory(mem)  # projects + caches K/V
            want = r(input_ids=ids, memory=prep).logits
            orig = prep.slot_bias.clone()
            prep.slot_bias[2] += 0.25  # in place on the prepared state
            with self.assertRaises(StaleWorldStateError):
                r(input_ids=ids, memory=prep)
            prep.slot_bias.copy_(orig)
            self.assertEqual(_maxdiff(r(input_ids=ids, memory=prep).logits, want), 0.0)
            # Edit-and-revert around the per-request bias derivation on the K/V cache-hit path: the clone taken while
            # edited is verified against the custody digest, so the request fails closed (never attends a bad bias).
            real = GR.GatedLatentReader._verified_bias

            def aba(self_, cache):
                cache.slot_bias.neg_()
                try:
                    return real(self_, cache)
                finally:
                    cache.slot_bias.neg_()

            with mock.patch.object(GR.GatedLatentReader, "_verified_bias", aba), \
                    self.assertRaises(StaleWorldStateError):
                r(input_ids=ids, memory=prep)  # the clone is taken while edited: custody rejects it

    def test_pinned_bias_cleared_to_none_on_cache_hit_fails_closed(self):
        r = _joint()
        snap, art, bank = _custody()
        S = 4 + 3
        mem = LatentMemoryInput.from_world_state(art, bank, snapshot=snap, native_kv=_kv(r, 3),
                                                 slot_positions=torch.arange(S), prefix_len=S,
                                                 slot_bias=torch.linspace(0.0, 1.0, S))
        ids = _ids(1)
        with torch.no_grad():
            prep = r.prepare_memory(mem)  # projects + caches K/V: later requests take the cache-hit path
            want = r(input_ids=ids, memory=prep).logits
            real = GR.GatedLatentReader._verified_bias

            def cleared(self_, cache):  # pinned bias cleared after the entry check, before the per-request derivation
                saved, cache.slot_bias = cache.slot_bias, None
                try:
                    return real(self_, cache)
                finally:
                    cache.slot_bias = saved

            with mock.patch.object(GR.GatedLatentReader, "_verified_bias", cleared), \
                    self.assertRaises(StaleWorldStateError):
                r(input_ids=ids, memory=prep)  # never silently attends without the pinned bias
            saved, prep.slot_bias = prep.slot_bias, None
            with self.assertRaises(StaleWorldStateError):  # cleared before entry: rejected too
                r(input_ids=ids, memory=prep)
            prep.slot_bias = saved
            self.assertEqual(_maxdiff(r(input_ids=ids, memory=prep).logits, want), 0.0)

    def test_inference_mode_casts_and_checks_bias_once_per_request(self):
        r = _joint()
        self.assertGreater(len(r.attach_layers), 1)
        bias = torch.tensor([0.0, LN2, 0.0], dtype=torch.float64)  # FP64 -> FP32 query dtype: a real cast
        mem = LatentMemoryInput(native_kv=_kv(r, 3), slot_positions=torch.tensor([0, 2, 3]), prefix_len=5,
                                slot_bias=bias)
        ids = _ids(1)
        with torch.no_grad():
            ref = r(input_ids=ids, memory=mem).logits
        casts, checks = [], []
        real_cast, real_finite = GR._cast_once, GR._all_finite

        def cast(t, device, dtype):
            casts.append(real_cast(t, device, dtype))
            return casts[-1]

        def finite(ts):
            checks.extend(t for t in ts if t.dim() <= 2 and t.dtype == torch.float32)  # the cast bias only
            return real_finite(ts)

        with torch.inference_mode():
            prep = r.prepare_memory(mem)
            with mock.patch.object(GR, "_cast_once", cast), mock.patch.object(GR, "_all_finite", finite):
                got = r(input_ids=ids, memory=prep).logits
                self.assertEqual(len(casts), len(r.attach_layers))  # every attached layer asks ...
                self.assertEqual(len(checks), 1)  # ... one cast + finiteness proof (one host sync) serves them all
                self.assertTrue(all(c is casts[0] for c in casts))
                r(input_ids=ids, memory=prep)
                self.assertEqual(len(checks), 2)  # a fresh memo per request
                self.assertIsNot(casts[-1], casts[0])
        self.assertEqual(_maxdiff(got, ref), 0.0)

    def test_fp64_bias_overflowing_query_dtype_raises(self):
        r = _joint()
        kv = _kv(r, 3)
        big = torch.tensor([0.0, 1e300, 0.0], dtype=torch.float64)  # finite in FP64, +inf in FP32 / BF16
        mem = LatentMemoryInput(native_kv=kv, slot_positions=torch.tensor([0, 2, 3]), prefix_len=5, slot_bias=big)
        with torch.no_grad(), self.assertRaisesRegex(ValueError, "overflows query dtype"):
            r(input_ids=_ids(1), memory=mem)
        attn = copy.deepcopy(r.base_model.model.layers[0].self_attn).to(torch.bfloat16)
        c = r.base_model.config
        h = torch.randn(1, 2, c.hidden_size).to(torch.bfloat16)
        pe = r.base_model.model.rotary_emb(h, torch.arange(2).view(1, -1))
        km = torch.randn(1, c.num_key_value_heads, 3, c.head_dim).to(torch.bfloat16)
        with torch.no_grad():
            with self.assertRaisesRegex(ValueError, "overflows query dtype"):
                GR._joint_attention(attn, h, pe, None, None, km, km, 0.0, big)
            ok = GR._joint_attention(attn, h, pe, None, None, km, km, 0.0, torch.tensor([0.0, 1e30, 0.0]).double())[0]
        self.assertTrue(torch.isfinite(ok).all())


def _fake_tel(temp=50.0, power=50.0, ac=True):
    return SimpleNamespace(temp_c=temp, power_w=power, ac_online=ac)


class _FakeGuard:
    max_temp_c, soft_temp_c, resume_temp_c, require_ac, gpu_index = 74.0, 71.0, 67.0, True, 0

    def __init__(self, tels=()):
        self.tels = list(tels)

    def sample(self):
        return self.tels.pop(0) if len(self.tels) > 1 else self.tels[0] if self.tels else _fake_tel()

    def checkpoint(self, label=""):
        return self.sample()

    def pace(self, **_kw):
        pass


class _FakeRT:
    def __init__(self, guard=None, breathe_exc=None, exit_exc=None):
        self.guard, self.breathe_exc, self.exit_exc = guard, breathe_exc, exit_exc
        self.breaths, self.active_s, self._mark = [], 0.0, 0.0

    def checkpoint(self, label):
        pass

    def check_ram(self):
        return 0.0

    def breathe(self, label=""):
        self.breaths.append(label)
        if self.breathe_exc is not None:
            raise self.breathe_exc

    @contextlib.contextmanager
    def burst(self):
        yield
        if self.exit_exc is not None:
            raise self.exit_exc


class PacingAndPreflightTest(unittest.TestCase):
    """Audit P1-3 / P1-4: gradient-error gate, isolated dQ, populated decode cache, power hysteresis, guard re-raise."""

    def test_power_hysteresis_and_ac(self):
        g = _FakeGuard([_fake_tel(power=150), _fake_tel(power=130), _fake_tel(power=120), _fake_tel(power=105)])
        sleeps = []
        with mock.patch.object(B.time, "sleep", sleeps.append):
            B._cooldown(_FakeRT(g), "t", in_burst=True)
        self.assertEqual(len(sleeps), 3)  # 130 and 120 W are below HIGH but above RESUME: keep cooling
        g = _FakeGuard([_fake_tel(temp=72.0), _fake_tel(temp=69.0, power=145), _fake_tel(temp=66.0, power=100)])
        with mock.patch.object(B.time, "sleep", sleeps.append):
            B._cooldown(_FakeRT(g), "t", in_burst=False)
        with self.assertRaises(B.ThermalAbortError):
            B._cooldown(_FakeRT(_FakeGuard([_fake_tel(ac=False)])), "t", in_burst=True)
        with self.assertRaises(B.ThermalAbortError):
            B._cooldown(_FakeRT(_FakeGuard([_fake_tel(temp=74.5)])), "t", in_burst=True)
        with mock.patch.object(B.time, "sleep", lambda _s: None), mock.patch.object(B, "PACE_MAX_WAIT_S", -1.0), \
                self.assertRaises(B.ThermalAbortError):
            B._cooldown(_FakeRT(_FakeGuard([_fake_tel(power=150)])), "t", in_burst=True)

    def test_thermal_cooldown_never_releases_at_high_board_power(self):
        g = _FakeGuard([_fake_tel(temp=72.0), _fake_tel(temp=66.0, power=150), _fake_tel(temp=66.0, power=130),
                        _fake_tel(temp=66.0, power=105)])
        sleeps = []
        with mock.patch.object(B.time, "sleep", sleeps.append):
            B._cooldown(_FakeRT(g), "t", in_burst=False)
        self.assertEqual(len(sleeps), 3)  # cool at 150 W and 130 W: keep idling until <= 110 W
        clock = iter([0.0, 0.0])  # deadline, first check; then far past the bound
        g = _FakeGuard([_fake_tel(temp=72.0), _fake_tel(temp=66.0, power=150)])
        with mock.patch.object(B.time, "sleep", lambda _s: None), \
                mock.patch.object(B.time, "monotonic", lambda: next(clock, 1e9)), \
                self.assertRaisesRegex(B.ThermalAbortError, "150 W"):
            B._cooldown(_FakeRT(g), "t", in_burst=True)  # cool but stuck at 150 W: halts, never releases

    def test_sample_without_guard_sample_uses_watchdog_in_burst_and_nvidia_smi_outside(self):
        class RealLike:  # the production GpuThermalGuard has no sample()
            max_temp_c, soft_temp_c, resume_temp_c, require_ac, gpu_index = 74.0, 71.0, 67.0, True, 3

            def __init__(self):
                self.labels = []

            def checkpoint(self, label=""):
                self.labels.append(label)
                return _fake_tel()

        g = RealLike()
        B._cooldown(_FakeRT(g), "t", in_burst=True)
        self.assertEqual(g.labels, ["power_sample"])
        import atlas.gpu_guard as gg
        seen = []
        with mock.patch.object(gg, "query_gpu_telemetry", lambda gpu_index: seen.append(gpu_index) or _fake_tel()):
            B._cooldown(_FakeRT(g), "t", in_burst=False)
        self.assertEqual((seen, g.labels), ([3], ["power_sample"]))

    def test_greedy_breathes_every_four_decode_steps(self):
        r = _joint()
        rt = _FakeRT(_FakeGuard())
        toks = B.greedy(r, _ids(1, 4)[0].tolist(), rt=rt, tag="g", n_new=9)
        self.assertEqual(len(toks), 9)
        self.assertEqual(rt.breaths, ["g_pace4", "g_pace8"])
        self.assertEqual(B.greedy(r, _ids(1, 4)[0].tolist(), rt=_Runtime("cpu"), tag="c", n_new=9), toks)

    def test_preflight_rejects_high_grad_error_and_paces_every_subburst(self):
        r = _joint(base=tiny_donor(num_layers=2, vocab=V, max_pos=512))
        labels = []
        rep = B.sdpa_backward_check(r, None, slots=(8,), pace=labels.append)
        self.assertEqual([c["decode_cache_tokens"] for c in rep["cases"]], [0, B.PREFLIGHT_DECODE_CTX])
        self.assertEqual(labels, ["M8_T17_fwd", "M8_T17_bwd", "M8_T17_ref_fwd", "M8_T17_ref_bwd", "M8_T1_fwd", "M8_T1_bwd",
                                  "M8_T1_ref_fwd", "M8_T1_ref_bwd", "full_fwd", "full_bwd", "full_opt"])
        self.assertEqual(rep["full_step"]["weight_decay"], 0.0)

        class ScaleGradQ(torch.autograd.Function):
            @staticmethod
            def forward(ctx, q):
                return q.view_as(q)

            @staticmethod
            def backward(ctx, g):
                return g * 1.5  # forward identical, dQ off by 50%: only the gradient gate can catch it

        real = F.scaled_dot_product_attention
        bad = lambda q, *a, **kw: real(ScaleGradQ.apply(q), *a, **kw)
        with mock.patch.object(B, "_sdpa_ctx", lambda _b: mock.patch.object(GR.F, "scaled_dot_product_attention", bad)), \
                self.assertRaisesRegex(RuntimeError, "SDPA preflight failed") as cm:
            B.sdpa_backward_check(r, None, slots=(8,))
        case = __import__("ast").literal_eval(str(cm.exception).split(": ", 1)[1])
        self.assertAlmostEqual(case["rel_grad_err"]["dQ"], 0.5, places=4)  # caught by the gradient gate alone ...
        self.assertLess(case["max_abs_out_diff"], 1e-5)  # ... the forward is unchanged
        self.assertLess(max(case["rel_grad_err"]["dK_mem"], case["rel_grad_err"]["dV_mem"]), 1e-5)  # dQ isolated
        # A zero gradient (no real update) fails the full step even though AdamW would not move with wd=0.
        real_kl = r.forward
        with mock.patch.object(r, "forward", lambda *a, **kw: SimpleNamespace(
                logits=real_kl(*a, **kw).logits.detach().requires_grad_(True))), \
                self.assertRaisesRegex(RuntimeError, "full forward/backward/AdamW preflight failed"):
            B.sdpa_backward_check(r, None, slots=(8,))

    def test_preflight_reraises_guard_halts_and_accounts_failed_bursts(self):
        r = SimpleNamespace()
        calls = []

        def fake_check(_reader, b, pace=None, **_kw):
            calls.append(b)
            pace("fwd")
            return {"ok": b}

        backends = ("CUDNN_ATTENTION", "EFFICIENT_ATTENTION")
        with mock.patch.object(B, "sdpa_backward_check", fake_check):
            # Thermal halt in a sub-burst breathe: re-raised, the next backend is never tried.
            rt = _FakeRT(breathe_exc=RuntimeError("GPU thermal cutoff at 'x': 74.2C"))
            with self.assertRaises(B.ThermalAbortError):
                B.preflight_cuda_sdpa_backward(r, rt, backends=backends)
            self.assertEqual(calls, ["CUDNN_ATTENTION"])
            # Watchdog trip raised by the guard's exit after a clean body: a guard halt, not a backend rejection.
            calls.clear()
            with self.assertRaises(B.ThermalAbortError):
                B.preflight_cuda_sdpa_backward(r, _FakeRT(exit_exc=RuntimeError("Watchdog tripped")), backends=backends)
            self.assertEqual(calls, ["CUDNN_ATTENTION"])
            # Host-RAM guard at admission is a halt too.
            rt = _FakeRT()
            rt.check_ram = lambda: (_ for _ in ()).throw(RuntimeError("host RAM 51 GB used"))
            with self.assertRaises(B.ThermalAbortError):
                B.preflight_cuda_sdpa_backward(r, rt, backends=backends)

        def dispatch_fail(_reader, b, pace=None, **_kw):
            calls.append(b)
            if b == "CUDNN_ATTENTION":
                raise RuntimeError("No viable backend for scaled_dot_product_attention")
            return {"ok": b}

        calls.clear()
        rt = _FakeRT()
        rt._mark = B.time.perf_counter() - 1.0
        with mock.patch.object(B, "sdpa_backward_check", dispatch_fail):
            out = B.preflight_cuda_sdpa_backward(r, rt, backends=backends)
        self.assertEqual((out["chosen"], calls), ("EFFICIENT_ATTENTION", list(backends)))
        self.assertIn("No viable backend", out["rejected"]["CUDNN_ATTENTION"])
        self.assertGreaterEqual(rt.active_s, 1.0)  # the failed burst's window was charged to duty

    def test_guard_halt_while_releasing_failed_backend_burst_never_falls_back(self):
        calls = []

        def dispatch_fail(_reader, b, pace=None, **_kw):
            calls.append(b)
            raise RuntimeError("No viable backend for scaled_dot_product_attention")

        class TrippedGuard:
            """Faithful to GpuThermalGuard.__exit__: stop(raise_on_trip=(exc_type is None)), so an in-flight trip is
            raised ONLY on a clean exit and silently suppressed when an exception type is passed."""

            def __init__(self):
                self.exits = []

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                self.exits.append(exc_type)
                if exc_type is None:
                    raise RuntimeError("Watchdog tripped during burst shutdown: 75.1C at 'preflight'")

        class TripOnRelease(_FakeRT):
            def __init__(self):
                super().__init__()
                self.tg = TrippedGuard()  # not rt.guard: keeps the CPU hysteresis path a no-op; only release is under test

            @contextlib.contextmanager
            def burst(self):  # mirrors the production runtime: `with self.guard: yield`
                with self.tg:
                    yield

        rt = TripOnRelease()
        rt._mark = B.time.perf_counter() - 1.0
        with mock.patch.object(B, "sdpa_backward_check", dispatch_fail), \
                self.assertRaisesRegex(B.ThermalAbortError, "Watchdog tripped") as cm:
            B.preflight_cuda_sdpa_backward(SimpleNamespace(), rt, backends=("CUDNN_ATTENTION", "EFFICIENT_ATTENTION"))
        self.assertEqual(rt.tg.exits, [None])  # released CLEAN despite the body's RuntimeError: trip not suppressed
        self.assertEqual(calls, ["CUDNN_ATTENTION"])  # the guard halt is never swallowed into a backend fallback
        self.assertIn("No viable backend", str(cm.exception.__cause__.__context__))  # body error kept in the chain
        self.assertGreaterEqual(rt.active_s, 1.0)

        # Ctrl+C in the body is passed through to the guard (trip suppressed) and is never masked by a ThermalAbortError.
        rt = TripOnRelease()
        with self.assertRaises(KeyboardInterrupt):
            with B._burst(rt, "kbd"):
                raise KeyboardInterrupt
        self.assertEqual(rt.tg.exits, [KeyboardInterrupt])


class WithdrawEditQualifyingTest(unittest.TestCase):
    """Audit P1-2: qualifying-pair gates, pre-EM > 0, clean withdrawal rebuild, distilled reassignment arm."""

    def test_gates_need_positive_pre_em(self):
        e = {"old": 0.0, "new": 0.0, "pre_edit": 0.0, "unedited_drop": 0.0, "revised_zero_sgd_new": -0.2,
             "fresh_new": 0.0}
        self.assertFalse(B.edit_pass(e))  # new >= 0.8 * 0 would pass trivially
        self.assertTrue(B.edit_pass(dict(e, pre_edit=0.5, new=0.5, fresh_new=0.5, revised_zero_sgd_new=0.3)))
        self.assertFalse(B.withdraw_pass({"old": 0.0, "unedited_drop": 0.0, "pre_withdraw": 0.0}))
        self.assertFalse(B.withdraw_pass({"old": 0.0, "unedited_drop": 0.0}))
        self.assertTrue(B.withdraw_pass({"old": 0.0, "unedited_drop": 0.0, "pre_withdraw": 0.5}))
        self.assertNotIn("closed_book", inspect.signature(B.teacher_targets).parameters)

    def test_withdraw_rebuild_inputs_and_reassign_answers(self):
        w = B.build_world(0)
        P = B.Prompts(PromptTokenizer(SmokeTokenizer(), B.SYSTEM_PROMPT), w)
        prefix, ids = B.withdraw_rebuild_inputs(P, w)
        gone = {f"B{i}" for i in w["manifests"]["withdraw"]}
        self.assertEqual(prefix, P.corpus("withdraw"))
        self.assertEqual(len(prefix), len(P.pre) + sum(len(P.doc(d)) for d in w["doc_order"] if d not in gone))
        owner = {p["id"]: p["owning_doc"] for p in w["train_probes"]}
        self.assertFalse(any(owner[i] in gone for i in ids))
        self.assertEqual(len(ids), len(w["train_probes"]) - 2 * len(gone))
        a, b = w["manifests"]["reassign"][0]
        pa = next(p for p in w["train_probes"] if p["hop"] == "A" and p["pair"] == a)
        self.assertEqual(B.expected_answer(w, pa, "reassign"), w["pairs"][b]["Y"])
        self.assertEqual(B.expected_answer(w, pa, "base"), w["pairs"][a]["Y"])

    def test_edit_and_withdraw_scores_qualifying_pairs_and_rebuilds_cleanly(self):
        w = B.build_world(0, n_pairs=16, n_edit=4, n_withdraw=4, n_reassign=8, n_bridge=2)
        P = B.Prompts(PromptTokenizer(SmokeTokenizer(), B.SYSTEM_PROMPT), w)
        man = w["manifests"]
        E, W = man["edit"], man["withdraw"]
        e0, w0 = E[0], W[0]
        u = next(i for i in range(16) if i not in set(E) | set(W))  # unqualified, outside both manifests
        scored = set(range(16)) - {e0, w0, u}
        R = {i for pr in man["reassign"] for i in pr}
        a0 = man["reassign"][0][0]
        two_hop = [q for q in w["heldout_probes"] if q["hop"] == "2hop"]
        d_all = {q["id"]: 1.0 for q in two_hop}
        prefills, trains, teachers = [], [], []

        def fake_prefill(_r, prefix, _rt, tag, **_kw):
            prefills.append((tag, list(prefix)))
            return {"tag": tag}, None

        def train(comp, ids, tgts, name, init=None, n=None, replay=()):
            trains.append({"name": name, "comp": comp, "ids": list(ids), "tgts": set(tgts), "init": init})
            return f"body:{name}", {"steps": n}

        def teacher(name, probes, variant="base", verify=False):
            teachers.append((name, variant))
            return {p["id"]: {"v": variant} for p in probes}, {}

        def run(probes, *, tag, memory=None, pcache=None):
            out = {}
            for q in probes:
                i, old, new = q["pair"], q["answer"], B.expected_answer(w, q, "edit")
                if tag.startswith("wr"):  # rebuilt withdrawal memory
                    out[q["id"]] = "nothing" if (i in W and i != w0) or i == u else old
                elif tag.startswith("ew"):  # warm edit memory
                    out[q["id"]] = new if (i in E and i != e0) else "nothing" if i == u else old
                elif tag.startswith(("ez", "ef")):
                    out[q["id"]] = new if tag.startswith("ef") else "nothing"
                elif tag in ("ro", "rz", "rd"):  # reassignment: oracle swapped, zero-SGD stale, distilled all but a0
                    swapped = B.expected_answer(w, q, "reassign")
                    out[q["id"]] = old if tag == "rz" or (tag == "rd" and i == a0) else swapped
                else:
                    out[q["id"]] = "nothing"
            return out

        targets = {p["id"]: {"v": "base"} for p in w["train_probes"]}
        reader = SimpleNamespace(prepare_memory=lambda m: m)
        with mock.patch.object(B, "prefill", fake_prefill), \
                mock.patch.object(B, "compress_kv_normed_logr", lambda kv, M: ("comp", kv["tag"])), \
                mock.patch.object(B, "slot_memory", lambda comp, body=None: (comp, body)):
            res = B.edit_and_withdraw(reader, P, SimpleNamespace(run=run), w, ("comp", "base"), "body:main", d_all,
                                      targets, train, _Runtime("cpu"), 24, 0, 2, scored, teacher)
        ed, wd = res["edit"], res["withdraw"]
        self.assertEqual((ed["n_manifest"], ed["n_qualifying"]), (4, 3))
        self.assertEqual((ed["new"], ed["old"], ed["pre_edit"], ed["unedited_drop"]), (1.0, 0.0, 1.0, 0.0))
        self.assertEqual(ed["all_manifest"]["new"], 0.75)  # the unqualified edited pair is logged, never scored
        self.assertEqual((wd["n_manifest"], wd["n_qualifying"]), (4, 3))
        self.assertEqual((wd["old"], wd["pre_withdraw"], wd["unedited_drop"]), (0.0, 1.0, 0.0))
        self.assertEqual(wd["all_manifest"]["old"], 0.25)
        self.assertTrue(B.withdraw_pass(wd))
        # Full-manifest diagnostics carry the unaffected drop over ALL non-manifest pairs (incl. unqualified u).
        n_of = lambda S: sum(q["pair"] in S for q in two_hop)
        k_u = n_of({u})
        self.assertGreater(k_u, 0)
        self.assertAlmostEqual(ed["all_manifest"]["unedited_drop"], k_u / n_of(set(range(16)) - set(E)))
        self.assertAlmostEqual(wd["all_manifest"]["unedited_drop"], k_u / n_of(set(range(16)) - set(W)))
        # Withdrawal: fresh distill on the post-withdrawal corpus, zero withdrawn-B_i probes, no doc-free teacher.
        tags = dict(prefills)
        self.assertEqual(tags["w0_withdraw"], P.corpus("withdraw"))
        rebuilt = next(t for t in trains if t["name"] == "M24_withdraw")
        _, ids = B.withdraw_rebuild_inputs(P, w)
        self.assertEqual((rebuilt["comp"], rebuilt["ids"], rebuilt["tgts"], rebuilt["init"]),
                         (("comp", "w0_withdraw"), ids, set(ids), None))
        gone = {f"B{i}" for i in W}
        self.assertFalse(any(p["owning_doc"] in gone for p in w["train_probes"] if p["id"] in rebuilt["tgts"]))
        self.assertEqual(teachers, [("edit_M24", "edit"), ("reassign_M24", "reassign")])
        # Reassignment: the distilled arm is a fresh distill of the reassigned corpus, scored next to zero-SGD.
        ra = next(t for t in trains if t["name"] == "M24_reassign")
        self.assertEqual(ra["comp"], ("comp", "w0_reassign"))
        rq = [q for q in two_hop if q["pair"] in R]
        self.assertTrue(all(B.answer_em(q["answer"], B.expected_answer(w, q, "reassign")) == 0.0 for q in rq))
        rs, k = res["reassign"], n_of({a0}) / len(rq)
        self.assertEqual(rs["n_pairs"], len(R))
        self.assertEqual((rs["full_text_oracle_new"], rs["full_text_oracle_old"], rs["zero_sgd_new"],
                          rs["zero_sgd_old"]), (1.0, 0.0, 0.0, 1.0))
        self.assertGreater(k, 0.0)
        self.assertAlmostEqual(rs["distilled_kv_slots_new"], 1.0 - k)  # swapped answers on all but pair a0
        self.assertAlmostEqual(rs["distilled_kv_slots_old"], k)


class ResumeFingerprintTest(unittest.TestCase):
    """Audit P1-5: code / weights / backend / teacher-target drift fails closed before any reuse."""

    def test_run_fingerprint_backend_and_teacher_binding(self):
        fp = {"script_sha256": "s", "gated_reader_sha256": "g", "weight_shards": {"shards": {"a.safetensors": 1}}}
        state: dict = {}
        B.check_run_fingerprint(state, fp)
        B.check_run_fingerprint(state, dict(fp))
        for k, v in (("gated_reader_sha256", "g2"), ("weight_shards", {"shards": {"a.safetensors": 2}})):
            with self.assertRaisesRegex(RuntimeError, k):
                B.check_run_fingerprint(state, dict(fp, **{k: v}))
        first = {"chosen": "CUDNN_ATTENTION", "report": {"n": 1}}
        self.assertEqual(B.record_preflight(state, first), "CUDNN_ATTENTION")
        B.record_preflight(state, {"chosen": "CUDNN_ATTENTION", "report": {"n": 2}})
        self.assertEqual((state["preflight"]["report"], len(state["preflight_resumed"])), ({"n": 1}, 1))
        with self.assertRaisesRegex(RuntimeError, "sdpa_backend"):
            B.record_preflight(state, {"chosen": "EFFICIENT_ATTENTION", "report": {"n": 3}})
        self.assertEqual((state["preflight"]["report"], len(state["preflight_resumed"])), ({"n": 1}, 1))  # untouched
        B.bind_fingerprint(state["run_fingerprint"], "teacher_targets_sha256/w0/base", "aa")
        with self.assertRaisesRegex(RuntimeError, "teacher_targets_sha256"):
            B.bind_fingerprint(state["run_fingerprint"], "teacher_targets_sha256/w0/base", "bb")
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "model-00001-of-00002.safetensors").write_bytes(b"x" * 3)
            (Path(d) / "model.safetensors.index.json").write_text("{}")
            ws = B.weight_shards(d)
        self.assertEqual(ws["shards"], {"model-00001-of-00002.safetensors": 3})
        self.assertIn("index_sha256", ws)
        self.assertEqual(B.gated_reader_sha256(), __import__("hashlib").sha256(Path(GR.__file__).read_bytes()).hexdigest())

    def test_interrupted_run_resumes_from_persisted_teacher_and_checkpoints(self):
        """A run interrupted mid-M resumes: base teacher targets come from the self-bound file (never recomputed),
        finished training checkpoints are re-accepted, and a teacher file from other code fails closed."""
        ptok = PromptTokenizer(SmokeTokenizer(), B.SYSTEM_PROMPT)
        reader = B.joint_reader(tiny_donor(num_layers=2, vocab=4096, max_pos=2048))
        recipe = {**B.RECIPE, "steps": 2, "accum": 2, "warmup": 1, "edit_steps": 2}
        ident = {"script_sha256": "s", "gated_reader_sha256": "g"}
        kw = dict(mode="eval", seeds=(7,), recipe=recipe, rt=_Runtime("cpu"), eos=2, stop={0, 2}, slots=(24, 12),
                  world_kw={"n_pairs": 16, "n_edit": 4, "n_withdraw": 4, "n_reassign": 8, "n_bridge": 2},
                  force=True, n_new=3)
        real_ew, real_tt = B.edit_and_withdraw, B.teacher_targets
        variants = []

        def counting_tt(*a, **k):
            variants.append(k.get("variant", "base"))
            return real_tt(*a, **k)

        try:
            with tempfile.TemporaryDirectory() as d:
                ck = Path(d) / "ckpt"
                state: dict = {}
                with mock.patch.object(B, "edit_and_withdraw", mock.Mock(side_effect=RuntimeError("interrupted"))),                         mock.patch.object(B, "teacher_targets", counting_tt), self.assertRaises(RuntimeError):
                    B.run_protocol(reader, ptok, state=state, save=lambda: None, ckpt_dir=ck, identity=ident, **kw)
                self.assertEqual(variants, ["base"])
                self.assertFalse(state["worlds"]["7"].get("M", {}).get("24", {}).get("done"))  # interrupted mid-M
                tsha = state["worlds"]["7"]["teacher_targets_sha256"]
                variants.clear()
                with mock.patch.object(B, "teacher_targets", counting_tt),                         mock.patch.object(B, "edit_and_withdraw", real_ew):
                    B.run_protocol(reader, ptok, state=state, save=lambda: None, ckpt_dir=ck, identity=ident, **kw)
                self.assertNotIn("base", variants)  # loaded from the persisted, self-bound file
                self.assertEqual(state["worlds"]["7"]["teacher_targets_sha256"], tsha)
                self.assertTrue(all(state["worlds"]["7"]["M"][m]["done"] for m in ("24", "12")))
                self.assertEqual(state["run_fingerprint"]["bound"]["teacher_targets_sha256/w7/base"], tsha)
                # A fresh receipt over the same checkpoint dir under other code: the stale teacher file fails closed.
                with self.assertRaisesRegex(RuntimeError, "different identity"):
                    B.run_protocol(reader, ptok, state={}, save=lambda: None, ckpt_dir=ck,
                                   identity=dict(ident, gated_reader_sha256="g2"), **kw)
                # Same code, other SDPA backend: the teacher file's own binding rejects it.
                with self.assertRaisesRegex(RuntimeError, r"drift on \['sdpa_backend'\]"):
                    B.run_protocol(reader, ptok, state={}, save=lambda: None, ckpt_dir=ck, identity=ident,
                                   backend="EFFICIENT_ATTENTION", **kw)
        finally:
            reader.remove_hooks()

    def test_checkpoint_rejects_code_backend_and_teacher_drift(self):
        r = _joint(layers=2)
        c = r.base_model.config
        L, M = c.num_hidden_layers, 4
        g = torch.Generator().manual_seed(5)
        comp = B.CompressedKV(tuple(range(L)), torch.randn(L, 2, c.num_key_value_heads, 1, c.head_dim, generator=g),
                              torch.randn(L, 2, c.num_key_value_heads, M - 1, c.head_dim, generator=g),
                              torch.tensor([0, 1, 3, 5]), 7, torch.tensor([0.0, LN2, LN2, LN2]), [])
        with torch.no_grad():
            tg = {f"p{i}": {"suffix": _ids(1, 3, seed=i)[0].tolist(), "answer_ids": [5, 2],
                            **B.compact_teacher(torch.randn(2, V, generator=g), top_k=8)} for i in range(2)}
        sched = B.make_schedule(list(tg), 2, 1, 0)
        ident = {"script_sha256": "s", "gated_reader_sha256": "g"}
        rt, kw = _Runtime("cpu"), dict(lr=1e-2, warmup=1)
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / "c.pt"
            ref, _ = B.distill_kv_slots(r, comp, tg, sched, rt, ckpt=ck, identity=ident, **kw)
            tg2 = copy.deepcopy(tg)
            tg2["p0"]["probs"][0, 0] += 1e-3
            self.assertNotEqual(B.targets_sha256(tg), B.targets_sha256(tg2))
            for bad in (dict(identity=dict(ident, gated_reader_sha256="g2")), dict(identity=ident, backend="MATH"),
                        dict(identity=ident, targets=tg2)):
                bad = dict(bad)
                with self.assertRaisesRegex(RuntimeError, "fingerprint mismatch"):
                    B.distill_kv_slots(r, comp, bad.pop("targets", tg), sched, rt, ckpt=ck, **bad, **kw)
            got, _ = B.distill_kv_slots(r, comp, tg, sched, rt, ckpt=ck, identity=ident, **kw)
        self.assertTrue(torch.equal(got, ref))


if __name__ == "__main__":
    unittest.main()
