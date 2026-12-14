"""CPU checks for kv_bias, Pre-RoPE block composition, attention matching and pointer attribution
(tiny random Qwen3 + char tokenizer; no downloads)."""
import contextlib
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from atlas.benchmarks import pilot_block_compose_musique as BC
from atlas.kv_reader import (
    _KV_ATTN_SCORE,
    _KV_MASK,
    _KvAttnScoreState,
    _am_merge_layer,
    _apply_rope_k_fp32,
    _masked_sdpa_forward,
    _record_kv_attention,
    _rotate_half,
    compact_kv_bank_ragged_int8,
    serialize_exact_prefix_units,
    unpack_ragged_kv_bank,
)
from atlas.native_generate import generate_from_bank
from atlas.tests.test_kv_prune import masked_reader

UNITS = [(0, "Project A is run by Mara."), (1, "Mara holds code KX-1234."), (2, "Cap is $40,100."),
         (3, "Mara lives in Ostend."), (4, "Ostend has a red lighthouse.")]


def block_reader():
    r = masked_reader()
    r.head_dim = 8
    sink = r.exact_corpus_bank([], max_total_tokens=64)
    r._sink_k, r._sink_v = sink[0], sink[1]
    return r


def _rope_inv(r, k, start):
    cos, sin = r._rotary_cos_sin(torch.arange(start, start + int(k.shape[2])))
    return _apply_rope_k_fp32(k.float(), cos, sin, inverse=True)


class TestBlockCompose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = block_reader()

    def test_kv_bias_matches_manual_additive_attention(self):
        r = self.r
        g = torch.Generator().manual_seed(7)
        h_q, h_kv, t_q, mem, d = 4, 2, 5, 9, 8
        n_rep, t_k = h_q // h_kv, mem + t_q
        q = torch.randn(1, h_q, t_q, d, generator=g)
        k, v = torch.randn(1, h_kv, t_k, d, generator=g), torch.randn(1, h_kv, t_k, d, generator=g)
        mod = SimpleNamespace(config=r.model.config, layer_idx=1)
        vis = torch.ones(2, h_kv, mem, dtype=torch.bool)
        vis[1, 0, r.sink_len + 1] = False  # hidden for kv head 0 only
        bias = torch.rand(2, h_kv, mem, generator=g) * 2.0
        bias[1, 1, r.sink_len + 2] = float("nan")  # visible-slot NaN must be rejected ...
        with self.assertRaisesRegex(ValueError, "finite"):
            with r.kv_bias(vis, bias):
                pass
        bias[1, 1, r.sink_len + 2] = 1.5
        bias[1, 0, r.sink_len + 1] = float("inf")  # ... but a hidden slot's value is ignored
        # Manual fp32 reference: softmax(QK^T/sqrt(d) + bias) with -inf on hidden and future slots.
        add = torch.zeros(h_q, t_k)
        b_l = bias[1].clone()
        b_l[:, : r.sink_len] = 0.0
        add[:, :mem] = b_l.masked_fill(~vis[1], float("-inf")).repeat_interleave(n_rep, 0)
        causal = torch.ones(t_q, t_k, dtype=torch.bool).tril(diagonal=t_k - t_q)
        logits = (q[0] @ k[0].repeat_interleave(n_rep, 0).transpose(-1, -2)) * d ** -0.5 + add.unsqueeze(1)
        probs = torch.softmax(logits.masked_fill(~causal, float("-inf")), -1)
        ref = (probs @ v[0].repeat_interleave(n_rep, 0)).transpose(0, 1)  # [t_q, H_q, d]
        for mask in (None, causal.view(1, 1, t_q, t_k),
                     torch.zeros(1, 1, t_q, t_k).masked_fill(~causal, float("-inf"))):
            with r.kv_bias(vis, bias):
                out, _ = _masked_sdpa_forward(mod, q, k, v, mask)
            self.assertLess(float((out[0] - ref).abs().max()), 1e-5)
            with r.kv_bias(vis, bias):  # bf16 queries: the float mask is built in the query dtype (SDPA requires it)
                out16, _ = _masked_sdpa_forward(mod, q.bfloat16(), k.bfloat16(), v.bfloat16(),
                                                mask if mask is None or mask.dtype == torch.bool else mask.bfloat16())
            self.assertEqual(out16.dtype, torch.bfloat16)
            self.assertLess(float((out16[0].float() - ref).abs().max()), 5e-2)
        with self.assertRaises(KeyError):
            with r.kv_bias(vis, bias):
                raise KeyError("boom")
        self.assertIsNone(_KV_MASK.get())
        # Zero bias == plain kv_mask, end to end through the model.
        c = r.exact_corpus_bank([t for _, t in UNITS[:3]], max_total_tokens=256)
        vis_c = torch.ones(2, 2, c[2], dtype=torch.bool)
        vis_c[0, 1, r.sink_len + 3 : r.sink_len + 9] = False
        ids = r.tokenizer("Q: code?", add_special_tokens=False, return_tensors="pt")["input_ids"]
        n_q = int(ids.shape[1])
        outs = []
        for ctx in (r.kv_mask(vis_c), r.kv_bias(vis_c, torch.zeros(2, 2, c[2])), contextlib.nullcontext()):
            with torch.inference_mode(), ctx:
                outs.append(r.model.model(input_ids=ids, attention_mask=torch.ones((1, c[2] + n_q), dtype=torch.long),
                                          position_ids=torch.arange(c[2], c[2] + n_q).unsqueeze(0),
                                          past_key_values=r._build_dynamic_cache(c[0], c[1])).last_hidden_state)
        self.assertLess(float((outs[0] - outs[1]).abs().max()), 1e-5)
        self.assertGreater(float((outs[0] - outs[2]).abs().max()), 1e-4)  # the mask itself matters
        # The recorder respects kv_mask / kv_bias when asked (hidden slots 0.0, bias shifts mass) ...
        rec_ref = probs[..., :mem].amax(dim=1).view(h_kv, n_rep, mem).amax(dim=1)
        with r.kv_bias(vis, bias), r.record_kv_attention(mem, respect_kv_mask=True) as acc:
            _masked_sdpa_forward(mod, q, k, v, None)
        self.assertTrue(torch.allclose(acc[1], rec_ref, atol=1e-6))
        self.assertEqual(float(acc[1][0, r.sink_len + 1]), 0.0)
        with r.kv_bias(vis), r.record_kv_attention(mem, respect_kv_mask=True) as acc0:
            _masked_sdpa_forward(mod, q, k, v, None)
        self.assertEqual(float(acc0[1][0, r.sink_len + 1]), 0.0)
        top = r.sink_len + int(bias[1, 1, r.sink_len :].argmax())
        self.assertGreater(float(acc[1][1, top]), float(acc0[1][1, top]))
        self.assertIsNone(_KV_ATTN_SCORE.get())
        # ... and still fails closed by default.
        with r.kv_bias(vis, bias), self.assertRaisesRegex(RuntimeError, "kv_mask is active"):
            _record_kv_attention(_KvAttnScoreState(r.model.config, mem, [None, None], 3), mod, q, k, None, None)

    def test_kv_bias_bf16_shared_mask_parity_and_overflow(self):
        r = self.r
        g = torch.Generator().manual_seed(5)
        h_q, h_kv, t_q, mem, d = 4, 2, 5, 9, 8
        t_k = mem + t_q
        q = torch.randn(1, h_q, t_q, d, generator=g).bfloat16()
        k, v = torch.randn(1, h_kv, t_k, d, generator=g).bfloat16(), torch.randn(1, h_kv, t_k, d, generator=g).bfloat16()
        mod = SimpleNamespace(config=r.model.config, layer_idx=0)
        vis = torch.ones(2, h_kv, mem, dtype=torch.bool)
        vis[0, 1, r.sink_len] = False
        bias = torch.rand(2, h_kv, mem, generator=g) * 3.0 + 0.001  # not representable in bf16
        causal = torch.ones(t_q, t_k, dtype=torch.bool).tril(diagonal=t_k - t_q)
        for caller in (None, causal.view(1, 1, t_q, t_k),
                       torch.zeros(1, 1, t_q, t_k).masked_fill(~causal, float("-inf")).bfloat16()):
            seen = {}
            real_sdpa, real_rec = torch.nn.functional.scaled_dot_product_attention, _record_kv_attention

            def _sdpa(*a, **kw):
                seen["sdpa"] = kw["attn_mask"]
                return real_sdpa(*a, **kw)

            def _rec(st, m, qq, kk, mask, sc, **kw):
                seen["rec"] = mask
                return real_rec(st, m, qq, kk, mask, sc, **kw)

            with mock.patch("torch.nn.functional.scaled_dot_product_attention", _sdpa), \
                    mock.patch("atlas.kv_reader._record_kv_attention", _rec), \
                    r.kv_bias(vis, bias), r.record_kv_attention(mem, respect_kv_mask=True) as acc:
                _masked_sdpa_forward(mod, q, k, v, caller)
            self.assertEqual(seen["rec"].dtype, torch.bfloat16)  # one effective mask, in the query dtype ...
            self.assertTrue(torch.equal(seen["rec"].expand_as(seen["sdpa"]), seen["sdpa"]))  # ... shared verbatim
            b0 = bias[0].clone()
            b0[:, : r.sink_len] = 0.0
            add = torch.zeros(h_q, t_k)
            add[:, :mem] = b0.repeat_interleave(2, 0).bfloat16().float()  # bias rounded to bf16 like SDPA sees it
            add[:, :mem] = add[:, :mem].masked_fill(~vis[0].repeat_interleave(2, 0), float("-inf"))
            logits = (q[0].float() @ k[0].float().repeat_interleave(2, 0).transpose(-1, -2)) * d ** -0.5
            probs = torch.softmax((logits + add.unsqueeze(1)).masked_fill(~causal, float("-inf")), -1)
            ref = probs[..., :mem].amax(dim=1).view(h_kv, 2, mem).amax(dim=1)
            self.assertLess(float((acc[0] - ref).abs().max()), 1e-6)
            self.assertEqual(float(acc[0][1, r.sink_len]), 0.0)
        big = bias.clone()
        big[1, 0, r.sink_len + 1] = 3.4e38  # finite in fp32, inf in bf16
        with r.kv_bias(vis, big):
            pass
        with mock.patch.object(type(r.model), "dtype", new_callable=mock.PropertyMock, return_value=torch.bfloat16):
            with self.assertRaisesRegex(ValueError, "finite"):
                with r.kv_bias(vis, big):
                    pass
        self.assertIsNone(_KV_MASK.get())

    def test_am_merge_same_unit_only_and_strict_block_schema(self):
        r = self.r
        sink = r.sink_len
        # Evicted slot 1 (unit 8) has the SAME Pre-RoPE key as kept slot 0 (unit 7): it must never merge there.
        k_pre = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.6, 0.8], [0.0, 1.0]]])
        v = torch.tensor([[[1.0, 2.0], [10.0, 20.0], [3.0, 4.0], [5.0, 6.0]]])
        keep = torch.tensor([[True, False, True, False]])
        v_m, b_m = _am_merge_layer(k_pre, v, keep, -1.0, torch.tensor([7, 8, 8, 9]))
        self.assertTrue(torch.equal(v_m[0, 0], v[0, 0]) and float(b_m[0, 0]) == 0.0)
        self.assertLess(float((v_m[0, 2] - (v[0, 2] + 0.6 * v[0, 1]) / 1.6).abs().max()), 1e-6)
        self.assertAlmostEqual(float(b_m[0, 2]), torch.log(torch.tensor(1.6)).item(), places=6)  # unit 9: no kept slot
        # End to end: identical text in two units of one block; AM only ever merges within a unit.
        bank, _, slots = r.exact_block_bank([(7, "Mara holds code KX-1234."), (8, "Mara holds code KX-1234.")],
                                            max_total_tokens=512)
        sc = torch.zeros(bank[2])
        sc[slots == 7] = 1.0  # unit 8 fully pruned: nothing to merge into in its own unit
        am = r.compress_block_prerope_int8(bank, sc, slots, mean_keep_slots=int((slots == 7).sum()), am_merge=True,
                                           am_sim_thresh=-1.0)
        plain = r.compress_block_prerope_int8(bank, sc, slots, mean_keep_slots=int((slots == 7).sum()))
        self.assertEqual(set(am["unit_ids"].tolist()), {7})
        self.assertEqual(am["source_unit_ids"], (7, 8))
        self.assertTrue(torch.equal(am["v_q"], plain["v_q"]))
        self.assertFalse(bool((am["beta"].float() > 0).any()))
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaisesRegex(ValueError, "am_sim_thresh"):
                r.compress_block_prerope_int8(bank, sc, slots, mean_keep_slots=2, am_merge=True, am_sim_thresh=bad)
        with self.assertRaisesRegex(ValueError, "2\\*\\*31"):
            r.compress_block_prerope_int8(bank, None, torch.where(slots == 8, 2**31, slots.long()), mean_keep_slots=10**6)
        # source_unit_ids overlap is rejected even though unit 8 survives in no row of the pruned block.
        other, _, s_o = r.exact_block_bank([(8, "Ostend has a red lighthouse."), (9, "Cap is $40,100.")],
                                           max_total_tokens=512)
        blk_o = r.compress_block_prerope_int8(other, None, s_o, mean_keep_slots=10**6)
        with self.assertRaisesRegex(ValueError, "more than one block"):
            r.compose_prerope_blocks([plain, blk_o])
        for bad in (dict(plain, source_unit_ids=(8,)), dict(plain, source_unit_ids=[7, 8]),
                    dict(plain, source_unit_ids=(8, 7)), {n: x for n, x in plain.items() if n != "source_unit_ids"},
                    dict(blk_o, k_s=blk_o["k_s"].float()), dict(blk_o, v_s=blk_o["v_s"].bfloat16()),
                    dict(blk_o, k_q=blk_o["k_q"].to("meta")), dict(blk_o, unit_ids=blk_o["unit_ids"].to("meta")),
                    dict(blk_o, beta=torch.zeros(blk_o["unit_ids"].shape, device="meta"))):
            with self.assertRaises(ValueError):
                r.compose_prerope_blocks([bad])
        # unpack_ragged_kv_bank: FP16 scales, CPU residency, positive geometry, supported dtype.
        exact = r.exact_corpus_bank([t for _, t in UNITS], max_total_tokens=512)
        good = compact_kv_bank_ragged_int8(exact, torch.rand(exact[2]), sink_len=sink, mean_keep_slots=4)
        unpack_ragged_kv_bank(good, "cpu")
        for bad in (dict(good, k_s=good["k_s"].float()), dict(good, v_s=good["v_s"].double()),
                    dict(good, v_q=good["v_q"].to("meta")), dict(good, lengths=good["lengths"].to("meta")),
                    dict(good, head_dim=0), dict(good, dtype=torch.float64), dict(good, dtype=torch.int8)):
            with self.assertRaises(ValueError):
                unpack_ragged_kv_bank(bad, "cpu")

    def test_compress_and_compose_prerope_blocks_cap_and_am(self):
        r = self.r
        sink = r.sink_len
        exact = r.exact_corpus_bank([t for _, t in UNITS], max_total_tokens=512)
        bank, ids, slots = r.exact_block_bank(UNITS, max_total_tokens=512)
        self.assertTrue(torch.equal(bank[0], exact[0]) and torch.equal(ids, r.strict_exact_prefix_ids(
            [t for _, t in UNITS], max_total_tokens=512)))
        self.assertEqual(int((slots == -1).sum()), sink)
        self.assertEqual([int((slots == u).sum()) for u, _ in UNITS],
                         [len(serialize_exact_prefix_units([t])) for _, t in UNITS])  # byte-level vocab
        with self.assertRaises(ValueError):
            r.exact_block_bank([(0, "a"), (0, "b")])
        # Uncompressed raw block composed alone == the exact prefill (same positions, FP32 RoPE roundtrip).
        raw = r.compress_block_prerope_int8(bank, None, slots, mean_keep_slots=bank[2], int8=False)
        (kp, vp, pad), vis, bias, uidp = r.compose_prerope_blocks([raw])
        self.assertEqual((pad, bias), (exact[2], None))
        self.assertTrue(bool(vis.all()) and torch.equal(uidp[0, 0], slots))
        self.assertLess(float((kp - exact[0]).abs().max()), 1e-3)
        self.assertLess(float((vp - exact[1]).abs().max()), 1e-6)
        # INT8 codec of the same block: bounded by the INT8 step of each pre-RoPE row (RoPE is orthogonal).
        i8 = r.compress_block_prerope_int8(bank, None, slots, mean_keep_slots=10**6)
        (kq, _, _), _, _, _ = r.compose_prerope_blocks([i8])
        step = i8["k_s"].float().max()
        self.assertLess(float((kq - exact[0]).abs().max()), float(step) * 1.5)
        # Two independent blocks: block B's composed keys are its own pre-RoPE keys at shifted positions.
        bank_a, _, s_a = r.exact_block_bank(UNITS[:2], max_total_tokens=512)
        bank_b, _, s_b = r.exact_block_bank(UNITS[2:], max_total_tokens=512)
        blk_a = r.compress_block_prerope_int8(bank_a, None, s_a, mean_keep_slots=10**6, int8=False)
        blk_b = r.compress_block_prerope_int8(bank_b, None, s_b, mean_keep_slots=10**6, int8=False)
        (k2, v2, pad2), _, _, uid2 = r.compose_prerope_blocks([blk_a, blk_b])
        len_a, len_b = bank_a[2] - sink, bank_b[2] - sink
        self.assertEqual(pad2, sink + len_a + len_b)
        back = _rope_inv(r, k2[:, :, sink + len_a :], sink + len_a)
        self.assertLess(float((back - _rope_inv(r, bank_b[0][:, :, sink:], sink)).abs().max()), 1e-4)
        self.assertTrue(torch.equal(v2[:, :, sink + len_a :], bank_b[1][:, :, sink:]))
        self.assertTrue(torch.equal(uid2[1, 1, sink:], torch.cat([s_a[sink:], s_b[sink:]])))
        with self.assertRaisesRegex(ValueError, "more than one block"):
            r.compose_prerope_blocks([blk_a, blk_a])
        # Hard per-head cap + global budget (one head dominates the scores).
        g = torch.Generator().manual_seed(11)
        sc = torch.rand(2, 2, bank[2], generator=g)
        sc[1, 0, sink:] += 10.0
        body = bank[2] - sink
        capped = r.compress_block_prerope_int8(bank, sc, slots, mean_keep_slots=6, max_per_head=9)
        free = r.compress_block_prerope_int8(bank, sc, slots, mean_keep_slots=6)
        self.assertEqual(int(free["lengths"][1, 0]), min(24, body))  # uncapped: the dominant head takes it all
        self.assertLessEqual(int(capped["lengths"].max()), 9)
        self.assertEqual(int(capped["lengths"].sum()), 2 * 2 * 6)
        self.assertEqual(int(r.compress_block_prerope_int8(bank, sc, slots, mean_keep_slots=10**6, max_per_head=9)[
            "lengths"].sum()), 2 * 2 * 9)  # budget clamps to the finite capped slots, never picks -inf
        for blk in (capped, free):
            off = 0
            for l_i in range(2):
                for h_i in range(2):
                    n = int(blk["lengths"][l_i, h_i])
                    u = blk["unit_ids"][off : off + n]
                    self.assertTrue(bool((u[1:] >= u[:-1]).all()))  # ascending causal order per head
                    off += n
        bank2, _, s2 = r.exact_block_bank([(10, "Kofi audits vault 7."), (11, "Vault 7 is in Calder.")], max_total_tokens=512)
        sc2 = torch.rand(2, 2, bank2[2], generator=g)
        c2 = r.compress_block_prerope_int8(bank2, sc2, s2, mean_keep_slots=6, max_per_head=9)
        (kc, _, padc), visc, _, _ = r.compose_prerope_blocks([capped, c2])
        self.assertLessEqual(padc, sink + 2 * 9)
        self.assertTrue(torch.equal(visc.sum(-1) - sink, (capped["lengths"] + c2["lengths"]).long()))
        self.assertLess(padc * 2, exact[2] + bank2[2])  # real live-KV compaction
        # Preserved rel_pos RoPE: keeps compact pad_len while rotating each kept slot at orig_off + rel_pos.
        capped_raw = r.compress_block_prerope_int8(bank, sc, slots, mean_keep_slots=6, max_per_head=9, int8=False)
        c2_raw = r.compress_block_prerope_int8(bank2, sc2, s2, mean_keep_slots=6, max_per_head=9, int8=False)
        (krp, _, padrp), visrp, _, _ = r.compose_prerope_blocks([capped_raw, c2_raw], preserve_positions=True)
        self.assertEqual(padrp, padc)
        self.assertTrue(torch.equal(visrp, visc))
        k_pre_1 = _rope_inv(r, bank[0][:, :, sink:], sink)
        k_pre_2 = _rope_inv(r, bank2[0][:, :, sink:], sink)
        orig_len_1 = int(capped_raw["orig_body_len"])
        cos_all, sin_all = r._rotary_cos_sin(torch.arange(sink + orig_len_1 + int(c2_raw["orig_body_len"])))
        off1 = off2 = 0
        for l_i in range(2):
            for h_i in range(2):
                n1 = int(capped_raw["lengths"][l_i, h_i])
                n2 = int(c2_raw["lengths"][l_i, h_i])
                rp1 = capped_raw["rel_pos"][off1 : off1 + n1].long()
                rp2 = c2_raw["rel_pos"][off2 : off2 + n2].long()
                off1 += n1
                off2 += n2
                if n1:
                    k_got1 = krp[l_i, h_i, sink : sink + n1].float()
                    c1, s1 = cos_all[0, sink + rp1].float(), sin_all[0, sink + rp1].float()
                    k_back1 = (k_got1 * c1) - (_rotate_half(k_got1) * s1)
                    self.assertLess(float((k_back1 - k_pre_1[l_i, h_i, rp1]).abs().max()), 1e-4)
                if n2:
                    k_got2 = krp[l_i, h_i, sink + n1 : sink + n1 + n2].float()
                    p2 = sink + orig_len_1 + rp2
                    c2t, s2t = cos_all[0, p2].float(), sin_all[0, p2].float()
                    k_back2 = (k_got2 * c2t) - (_rotate_half(k_got2) * s2t)
                    self.assertLess(float((k_back2 - k_pre_2[l_i, h_i, rp2]).abs().max()), 1e-4)
        for bad_rp in (
            {k: v for k, v in c2.items() if k != "rel_pos"},
            dict(c2, rel_pos=c2["rel_pos"].float()),
            dict(c2, rel_pos=c2["rel_pos"].to_sparse()),
            dict(c2, rel_pos=torch.full_like(c2["rel_pos"], int(c2["orig_body_len"]))),
        ):
            with self.assertRaises(ValueError):
                r.compose_prerope_blocks([capped, bad_rp], preserve_positions=True)
        # Attention matching: finite beta >= 0, values change exactly where mass was merged.
        am = r.compress_block_prerope_int8(bank, sc, slots, mean_keep_slots=6, max_per_head=9, am_merge=True,
                                           am_sim_thresh=0.0)
        self.assertTrue(torch.equal(am["lengths"], capped["lengths"]) and torch.equal(am["k_q"], capped["k_q"]))
        beta = am["beta"].float()
        self.assertTrue(bool(torch.isfinite(beta).all() and (beta >= 0).all() and (beta > 0).any()))
        changed = (am["v_q"] != capped["v_q"]).any(-1)
        self.assertTrue(bool(changed.any()) and not bool(changed[beta == 0].any()))
        # Independent per-head reference of the closed-form merge on one layer.
        k_pre = _rope_inv(r, bank[0][:, :, sink:], sink)
        keep = r.compress_block_prerope_int8(bank, sc, slots, mean_keep_slots=6, max_per_head=9, int8=False)
        vb = bank[1][:, :, sink:].float()
        kept_mask = torch.zeros(2, 2, body, dtype=torch.bool)
        off = 0
        for l_i in range(2):
            for h_i in range(2):
                n = int(keep["lengths"][l_i, h_i])
                rows = keep["k_q"][off : off + n].float()
                kept_mask[l_i, h_i] = (torch.cdist(k_pre[l_i, h_i], rows).min(dim=-1).values < 1e-5)
                off += n
        body_uid = slots[sink:]
        v_m, b_m = _am_merge_layer(k_pre[1], vb[1], kept_mask[1], 0.0, body_uid)
        for h_i in range(2):
            kn = torch.nn.functional.normalize(k_pre[1, h_i], dim=-1)
            mass, acc = torch.ones(body), vb[1, h_i].clone()
            for e in (~kept_mask[1, h_i]).nonzero().view(-1).tolist():
                kept = (kept_mask[1, h_i] & (body_uid == body_uid[e])).nonzero().view(-1)  # same unit only
                if not kept.numel():
                    continue
                sims = kn[e] @ kn[kept].T
                j = int(sims.argmax())
                w = max(float(sims[j]), 0.0)
                mass[kept[j]] += w
                acc[kept[j]] += w * vb[1, h_i, e]
            kept = kept_mask[1, h_i].nonzero().view(-1)
            self.assertLess(float((v_m[h_i, kept] - (acc / mass.unsqueeze(-1))[kept]).abs().max()), 1e-5)
            self.assertLess(float((b_m[h_i, kept] - mass[kept].log()).abs().max()), 1e-5)
        # AM block answers under kv_bias with its composed log-mass bias.
        (ka, va, pada), visa, biasa, _ = r.compose_prerope_blocks([am, c2])
        self.assertTrue(biasa is not None and bool((biasa[~visa] == 0).all()) and bool((biasa[:, :, :sink] == 0).all()))
        with r.kv_bias(visa, biasa):
            self.assertTrue(generate_from_bank(r, (ka, va, pada), "Q: code?", max_new_tokens=3)["text"] is not None)
        # unpack_ragged_kv_bank CPU schema gate.
        good = compact_kv_bank_ragged_int8(exact, sc, sink_len=sink, mean_keep_slots=4)
        unpack_ragged_kv_bank(good, "cpu")
        n_rows = int(good["k_q"].shape[0])
        bads = [dict(good, lengths=good["lengths"].clone().index_put_((torch.tensor([0]), torch.tensor([0])),
                                                                     torch.tensor(exact[2] + 1, dtype=torch.int32))),
                dict(good, k_q=good["k_q"][:, :-1]), dict(good, v_q=good["v_q"].float()),
                dict(good, k_s=good["k_s"].clone().index_fill_(0, torch.tensor([0]), 0.0)),
                dict(good, v_s=good["v_s"].clone().index_fill_(0, torch.tensor([n_rows - 1]), float("nan"))),
                dict(good, v_s=good["v_s"][:-1]), dict(good, k_s=None)]
        for bad in bads:
            with self.assertRaises(ValueError):
                unpack_ragged_kv_bank(bad, "cpu")
        with self.assertRaises(ValueError):
            r.compose_prerope_blocks([dict(capped, k_s=capped["k_s"].clone().fill_(-1.0))])

    def test_pointer_attribution_and_withdrawal_zero_leak(self):
        r = self.r
        sink = r.sink_len
        a_items, b_items = UNITS[:2], UNITS[2:]
        blocks = []
        for items in (a_items, b_items):
            bank, ids, slots = r.exact_block_bank(items, max_total_tokens=512)
            sc = r.score_kvzip_attention(bank, corpus_ids=ids, repeat_chunk=32)
            blocks.append(r.compress_block_prerope_int8(bank, sc, slots, mean_keep_slots=12, max_per_head=20))
        (k, v, pad), vis, _, uid = r.compose_prerope_blocks(blocks)
        # Synthetic attention concentrated on unit 4 ranks it first; zero-weight heads are ignored.
        att = torch.full((2, 2, pad), 0.01)
        att[uid == 4] = 0.5
        att[0, 0][uid[0, 0] == 1] = 9.0
        hw = torch.ones(2, 2)
        hw[0, 0] = 0.0
        for red in ("sum", "max"):
            got = r.attribute_units_from_attention(att, uid, hw, reduce=red)
            self.assertEqual(next(iter(got)), 4)
            self.assertEqual(list(got.values()), sorted(got.values(), reverse=True))
            self.assertTrue(set(got) <= {u for u, _ in UNITS})
        self.assertAlmostEqual(r.attribute_units_from_attention(att, uid, reduce="max")[1], 9.0 + 3 * 0.01, places=5)
        with self.assertRaises(ValueError):
            r.attribute_units_from_attention(att[:, :, :-1], uid)
        # Recorded end to end in the answer call itself (zero extra pass).
        with r.kv_bias(vis), r.record_kv_attention(pad, respect_kv_mask=True) as acc:
            generate_from_bank(r, (k, v, pad), "Q: code?", max_new_tokens=3)
        real = r.attribute_units_from_attention(acc, uid, (vis.sum(-1) - sink).float())
        self.assertTrue(set(real) <= {u for u, _ in UNITS} and all(s >= 0 for s in real.values()))
        self.assertEqual(float(torch.stack(acc)[~vis].abs().max()), 0.0)  # padded / hidden slots get no mass
        # Withdraw unit 3: re-encode ONLY block B, reuse block A's dict untouched.
        a_before = {n: x.clone() for n, x in blocks[0].items() if torch.is_tensor(x)}
        bank, ids, slots = r.exact_block_bank([u for u in b_items if u[0] != 3], max_total_tokens=512)
        sc = r.score_kvzip_attention(bank, corpus_ids=ids, repeat_chunk=32)
        b_new = r.compress_block_prerope_int8(bank, sc, slots, mean_keep_slots=12, max_per_head=20)
        (k, v, pad), vis, _, uid = r.compose_prerope_blocks([blocks[0], b_new])
        self.assertFalse(bool((uid == 3).any()))
        self.assertTrue(all(torch.equal(a_before[n], blocks[0][n]) for n in a_before))
        with r.kv_bias(vis), r.record_kv_attention(pad, respect_kv_mask=True) as acc:
            generate_from_bank(r, (k, v, pad), "Q: code?", max_new_tokens=3)
        for red in ("sum", "max"):
            self.assertEqual(r.attribute_units_from_attention(acc, uid, reduce=red).get(3, 0.0), 0.0)

    def test_musique_f1_and_bm25_helpers(self):
        self.assertEqual(BC.normalize_answer("The  Eiffel Tower!"), "eiffel tower")
        self.assertEqual(BC.answer_f1_em("the Eiffel tower.", ["Eiffel Tower"]), (1.0, 1.0))
        f1, em = BC.answer_f1_em("Paris France", ["Lyon", "Paris"])
        self.assertAlmostEqual(f1, 2 / 3)
        self.assertEqual(em, 0.0)
        self.assertEqual(BC.answer_f1_em("", ["Paris"]), (0.0, 0.0))
        paras = ["Mara runs the harbor office in Ostend.", "Lighthouses are red.", "The vault code is KX-1234.",
                 "Ostend lighthouse is red and tall.", "Unrelated filler text about weather."]
        ranked = BC.bm25_rank("Which vault code does Mara hold?", paras)
        self.assertEqual(sorted(ranked), list(range(5)))
        self.assertEqual(set(ranked[:2]), {0, 2})
        self.assertEqual(BC.support_metrics(ranked, [2, 0]), {"recall@2": 1.0, "recall@4": 1.0, "complete@4": 1.0})
        self.assertEqual(BC.support_metrics([4, 1, 3, 0], [2, 0])["complete@4"], 0.0)
        self.assertEqual(BC._ranked_units({7: 1.0, 2: 0.5, 4: 0.0}, range(9)), [7, 2])
        self.assertEqual(BC.support_metrics(BC._ranked_units({7: 1.0}, range(9)), [7, 0])["complete@4"], 0.0)
        # Deterministic cross-block selection + one mini end-to-end example through every arm.
        recs = []
        for i in range(12):
            hops = 2 if i % 3 else 3
            sup = [1, 6] if hops == 2 else [2, 3, 11]
            if i == 0:
                sup = [0, 1]  # same block: must be filtered out
            paras_i = [{"idx": j, "title": f"T{i}.{j}", "paragraph_text": f"code{i}{j}", "is_supporting": j in sup}
                       for j in range(20)]
            recs.append({"id": f"r{i}", "question": f"Which code {i}?", "answer": f"code{i}{sup[-1]}",
                         "answer_aliases": [], "answerable": True, "paragraphs": paras_i,
                         "question_decomposition": [{"paragraph_support_idx": s} for s in sup][:hops]})
        sel, skipped = BC.select_examples(recs, 3)
        self.assertEqual([len(r["question_decomposition"]) for r in sel], [2, 2, 3])
        self.assertNotIn("r0", [r["id"] for r in sel])
        self.assertEqual(sel, BC.select_examples(list(reversed(recs)), 3)[0])
        with self.assertRaises(ValueError):
            BC.select_examples(recs, 3, count_tokens=lambda _r: 10**6, max_joint_tokens=100)
        cfg = {**BC.DEFAULT_CFG, "mean_keep": 4, "max_per_head": 8, "max_block_tokens": 512, "max_joint_tokens": 1024,
               "repeat_chunk": 64}
        burst = lambda _label: contextlib.nullcontext()  # noqa: E731
        with mock.patch.dict(BC.GEN, {"max_new_tokens": 2}):
            rows = [BC.eval_example(self.r, rec, cfg, None, burst, measure_disk=i == 0) for i, rec in enumerate(sel[:2])]
            for i, row in enumerate(rows):
                row["preds"]["swapped_blocks_int8"] = BC.eval_swapped(self.r, sel[i], rows[(i + 1) % 2]["donor_blocks"],
                                                                      None, cfg)
        for row in rows:
            t = row["telemetry"]
            self.assertTrue(t["withdrawn_absent_from_bank"] and t["withdrawn_attr_max"] == 0.0)
            self.assertTrue(t["reused_blocks_bit_identical"])
            self.assertLessEqual(t["kvzip_max_head_len"], 8)
            self.assertLess(t["kvzip_live_kv_bytes"], t["joint_kv_bytes"])
        s = BC.summarize(sel[:2], rows)
        self.assertEqual(set(s["arms"]), set(BC.ARMS))
        self.assertEqual(s["withdrawn_zero_leak"], 2)
        self.assertGreater(s["systems"]["kvzip_live_kv_tensor_ratio"], 1.0)
        self.assertGreater(s["systems"]["kvzip_disk_pt_ratio"], 1.0)  # real torch.save bytes, example 0
        self.assertIn("joint_pt_bytes", rows[0]["telemetry"])
        self.assertNotIn("joint_pt_bytes", rows[1]["telemetry"])
        bad = dict(sel[0], question_decomposition=[{"paragraph_support_idx": 20}])
        with self.assertRaisesRegex(ValueError, "out of range"):
            BC.withdrawn_paragraph(bad)
        with self.assertRaises(ValueError):  # the real answer prompt + max_new_tokens must fit the joint budget
            BC.eval_example(self.r, sel[0], {**cfg, "max_joint_tokens": rows[0]["telemetry"]["joint_len"] + 1}, None, burst)
        self.assertEqual(len(s["support_retrieval"]), 1 + len(BC.ATTR_ARMS) * len(BC.ATTR_VARIANTS))
        # --skip-am: no AM pack/answer; the report carries only executed arms.
        AM = "indep_blocks_capped_am_int8"
        with mock.patch.dict(BC.GEN, {"max_new_tokens": 2}):
            rows2 = [BC.eval_example(self.r, rec, cfg, None, burst, measure_disk=i == 0, skip_am=True)
                     for i, rec in enumerate(sel[:2])]
            for i, row in enumerate(rows2):
                row["preds"]["swapped_blocks_int8"] = BC.eval_swapped(self.r, sel[i], rows2[(i + 1) % 2]["donor_blocks"],
                                                                      None, cfg)
        for row in rows2:
            self.assertNotIn(AM, row["preds"])
            self.assertNotIn(AM, row["attrs"])
            self.assertFalse(any(k.startswith("am_") for k in row["telemetry"]))
            self.assertTrue(row["telemetry"]["reused_blocks_bit_identical"])
        s2 = BC.summarize(sel[:2], rows2, skip_am=True)
        self.assertEqual(set(s2["arms"]), set(BC.ARMS) - {AM})
        self.assertFalse(any(AM in k for k in s2["paired_bootstrap_f1"]))
        self.assertFalse(any(AM in k for k in s2["support_retrieval"]))
        self.assertFalse(any("am" in k.split("_") for k in s2["systems"]))
        self.assertEqual(len(s2["paired_bootstrap_f1"]), len(BC.BOOT_PAIRS) - 1)
        self.assertEqual(s2["arms"]["joint_exact_C"], s["arms"]["joint_exact_C"])
        s_default = BC.summarize(sel[:2], rows, skip_am=False)  # default path unchanged
        self.assertEqual(set(s_default["arms"]), set(BC.ARMS))
        self.assertEqual(set(s_default["paired_bootstrap_f1"]), {f"{a}-{b}" for a, b in BC.BOOT_PAIRS})


if __name__ == "__main__":
    unittest.main()
