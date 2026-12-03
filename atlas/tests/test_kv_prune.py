"""CPU checks for physically compact query-blind KV pruning (tiny random Qwen3 + char tokenizer; no downloads)."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from atlas import kv_reader as KR
from atlas.benchmarks import pilot_kv_prune as KP
from atlas.benchmarks.pilot_native_cg import _norm, grade, make_worlds
from atlas.kv_reader import (
    _KV_ATTN_SCORE,
    CHAT_SINK_PREFIX,
    NativeKvReader,
    _KvAttnScoreState,
    _record_kv_attention,
    _masked_sdpa_forward,
    compact_kv_bank,
    register_masked_sdpa,
)
from atlas.native_generate import generate_from_bank
from atlas.tests.test_native_cg import MODEL_VOCAB, CharTok

DOCS = ["Project A is run by Mara.", "Mara holds code KX-1234.", "Cap is $40,100."]


def masked_reader() -> NativeKvReader:
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=MODEL_VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=8192,
                      tie_word_embeddings=False, attn_implementation=register_masked_sdpa())
    model = Qwen3ForCausalLM(cfg).eval()
    r = NativeKvReader.__new__(NativeKvReader)
    r.tokenizer, r.model, r.device, r.dtype = CharTok(), model, "cpu", torch.float32
    r.sink_prefix = CHAT_SINK_PREFIX
    r.sink_ids = r.tokenizer(CHAT_SINK_PREFIX, return_tensors="pt")["input_ids"]
    r.sink_len, r.n_layers, r.n_kv_heads, r.hidden_size, r.stop_ids = int(r.sink_ids.shape[1]), 2, 2, 32, (0, 2)
    return r


def _storages(*tensors):
    return {t.untyped_storage().data_ptr() for t in tensors}


class TestKvPrune(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = masked_reader()
        cls.c, cls.surp, cls.ids = cls.r.exact_corpus_bank_with_surprisal(DOCS, max_total_tokens=256)

    def test_compact_kv_bank_shapes_order_and_roundtrip(self):
        g = torch.Generator().manual_seed(3)
        L, H, T, D, sink, m = 3, 2, 64, 16, 4, 5
        k, v = torch.randn(L, H, T, D, generator=g), torch.randn(L, H, T, D, generator=g)
        s3 = torch.randn(L, H, T, generator=g)
        s3[..., :sink] = -1e9  # sink is kept regardless of its score
        for scores in (torch.randn(T, generator=g), s3):
            (kc, vc, n), orig = compact_kv_bank((k, v, T), scores, sink_len=sink, keep_corpus_slots=m)
            self.assertEqual((tuple(kc.shape), tuple(vc.shape), n, orig), ((L, H, sink + m, D),) * 2 + (sink + m, T))
            self.assertTrue(kc.is_contiguous() and vc.is_contiguous())
            full = scores.view(1, 1, -1).expand(L, H, -1) if scores.ndim == 1 else scores
            for l_i in range(L):
                for h_i in range(H):
                    want = (torch.topk(full[l_i, h_i, sink:], m).indices + sink).sort().values
                    idx = torch.cat([torch.arange(sink), want])
                    self.assertTrue(bool((idx[1:] > idx[:-1]).all()))  # ascending causal order
                    self.assertTrue(torch.equal(kc[l_i, h_i], k[l_i, h_i, idx]))
                    self.assertTrue(torch.equal(vc[l_i, h_i], v[l_i, h_i, idx]))
            self.assertTrue(torch.equal(kc[:, :, :sink], k[:, :, :sink]))
            if scores.ndim == 1:  # shared scores -> identical slot choice in every head
                self.assertTrue(torch.equal(kc[0, 0], k[0, 0, torch.cat([torch.arange(sink), (torch.topk(scores[sink:], m).indices + sink).sort().values])]))
        self.assertEqual(compact_kv_bank((k, v, T), s3, sink_len=sink, keep_corpus_slots=10**6)[0][2], T)
        self.assertEqual(compact_kv_bank((k, v, T), s3, sink_len=sink, keep_corpus_slots=-3)[0][2], sink)
        with self.assertRaises(ValueError):
            compact_kv_bank((k, v, T), torch.zeros(L, H, T - 1), sink_len=sink, keep_corpus_slots=m)
        bufs = []
        for bank in ((k, v, T), (kc, vc, n)):
            b = io.BytesIO()
            torch.save({"k": bank[0], "v": bank[1], "seq_len": bank[2]}, b)
            bufs.append(b)
        payload = 2 * k.numel() * k.element_size()  # gathered tensors serialize only their own slots
        self.assertLess(len(bufs[1].getvalue()), payload * (sink + m) / T + 4096)
        self.assertGreater(len(bufs[0].getvalue()), payload)
        bufs[1].seek(0)
        back = torch.load(bufs[1], weights_only=True)
        self.assertTrue(torch.equal(back["k"], kc) and torch.equal(back["v"], vc) and back["seq_len"] == n)

    def test_compact_kv_bank_recent_window(self):
        g = torch.Generator().manual_seed(4)
        L, H, T, D, sink, rec = 2, 3, 40, 8, 4, 4
        k, v = torch.randn(L, H, T, D, generator=g), torch.randn(L, H, T, D, generator=g)
        s3 = torch.randn(L, H, T, generator=g)
        s3[..., -rec:] = -1e9  # recent window is kept regardless of its score
        for m in (4, 9, 20, T - sink):
            (kc, vc, n), orig = compact_kv_bank((k, v, T), s3, sink_len=sink, keep_corpus_slots=m, recent_len=rec)
            self.assertEqual((tuple(kc.shape), tuple(vc.shape), n, orig), ((L, H, sink + m, D),) * 2 + (sink + m, T))
            for l_i in range(L):
                for h_i in range(H):
                    mid = (torch.topk(s3[l_i, h_i, sink : T - rec], m - rec).indices + sink).sort().values
                    idx = torch.cat([torch.arange(sink), mid, torch.arange(T - rec, T)])
                    self.assertTrue(bool((idx[1:] > idx[:-1]).all()))  # strictly ascending
                    self.assertTrue(torch.equal(kc[l_i, h_i], k[l_i, h_i, idx]))
                    self.assertTrue(torch.equal(vc[l_i, h_i], v[l_i, h_i, idx]))
            self.assertTrue(torch.equal(kc[:, :, :sink], k[:, :, :sink]))
            self.assertTrue(torch.equal(kc[:, :, -rec:], k[:, :, T - rec :]))
        # recent_len is capped by the keep budget; recent_len=0 matches the default exactly.
        (kc, _, n), _ = compact_kv_bank((k, v, T), s3, sink_len=sink, keep_corpus_slots=2, recent_len=rec)
        self.assertEqual(n, sink + 2)
        self.assertTrue(torch.equal(kc[:, :, sink:], k[:, :, T - 2 :]))
        a = compact_kv_bank((k, v, T), s3, sink_len=sink, keep_corpus_slots=7)[0]
        b = compact_kv_bank((k, v, T), s3, sink_len=sink, keep_corpus_slots=7, recent_len=0)[0]
        self.assertTrue(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
        with self.assertRaises(ValueError):
            compact_kv_bank((k, v, T), s3, sink_len=sink, keep_corpus_slots=7, recent_len=-1)

    def test_generate_from_bank_position_offset(self):
        r, c = self.r, self.c
        orig = c[2]
        scores = torch.rand(orig, generator=torch.Generator().manual_seed(0))
        (kc, vc, n), orig_len = compact_kv_bank(c, scores, sink_len=r.sink_len, keep_corpus_slots=12)
        self.assertEqual(orig_len, orig)
        q = len("Q: code?")
        for latent in (0, 2):  # decode_chunk >= max_new_tokens: every step runs before any stop check
            seen = []
            hook = r.model.model.register_forward_pre_hook(
                lambda _m, _a, kw: seen.append((kw["position_ids"][0].tolist(), kw["cache_position"].tolist())),
                with_kwargs=True)
            try:
                compact_out = generate_from_bank(r, (kc, vc, n), "Q: code?", max_new_tokens=5, decode_chunk=8,
                                                 latent_steps=latent, position_offset=orig_len)
            finally:
                hook.remove()
            self.assertEqual(len(seen), 1 + latent + 4)  # prefill + latent steps + 4 decode forwards
            self.assertEqual(seen[0], (list(range(orig_len, orig_len + q)), list(range(n, n + q))))
            self.assertEqual(seen[1:], [([orig_len + q + i], [n + q + i]) for i in range(latent + 4)])
        # Physical compaction at original positions == full bank with dropped slots masked out.
        keep = torch.zeros(2, 2, orig, dtype=torch.bool)
        top = (torch.topk(scores[r.sink_len:], 12).indices + r.sink_len)
        keep[:, :, : r.sink_len] = True
        keep[:, :, top] = True
        ids = r.tokenizer("Q: code?", add_special_tokens=False, return_tensors="pt")["input_ids"]
        with torch.inference_mode():
            a = r.model.model(input_ids=ids, attention_mask=torch.ones((1, n + q), dtype=torch.long),
                              position_ids=torch.arange(orig, orig + q).unsqueeze(0),
                              cache_position=torch.arange(n, n + q), past_key_values=r._build_dynamic_cache(kc, vc))
            with r.kv_mask(keep):
                b = r.model.model(input_ids=ids, attention_mask=torch.ones((1, orig + q), dtype=torch.long),
                                  position_ids=torch.arange(orig, orig + q).unsqueeze(0),
                                  past_key_values=r._build_dynamic_cache(c[0], c[1]))
        self.assertLess(float((a.last_hidden_state - b.last_hidden_state).abs().max()), 1e-4)
        with r.kv_mask(keep):
            masked_out = generate_from_bank(r, c, "Q: code?", max_new_tokens=5, decode_chunk=8, latent_steps=2)
        self.assertEqual(compact_out["text"], masked_out["text"])
        self.assertEqual(generate_from_bank(r, c, "Q: code?", max_new_tokens=4), generate_from_bank(r, c, "Q: code?", max_new_tokens=4, position_offset=orig))
        with self.assertRaisesRegex(ValueError, "position_offset"):
            generate_from_bank(r, (kc, vc, n), "Q: code?", position_offset=n - 1)

    def test_record_kv_attention_exact_gqa_and_cleanup(self):
        r = self.r
        g = torch.Generator().manual_seed(1)
        h_q, h_kv, t_q, mem, d = 4, 2, 70, 9, 8
        t_k = mem + t_q
        q, k = torch.randn(1, h_q, t_q, d, generator=g), torch.randn(1, h_kv, t_k, d, generator=g)
        v = torch.randn(1, h_kv, t_k, d, generator=g)
        mod = SimpleNamespace(config=r.model.config, layer_idx=1, num_key_value_groups=h_q // h_kv, is_causal=True,
                              training=False)
        kf = k.repeat_interleave(h_q // h_kv, dim=1)
        logits = (q @ kf.transpose(-1, -2)) * d ** -0.5
        causal = torch.ones(t_q, t_k, dtype=torch.bool).tril(diagonal=t_k - t_q)
        ref = torch.softmax(logits.masked_fill(~causal, float("-inf")), -1)[0, :, :, :mem]
        ref = ref.amax(dim=1).view(h_kv, h_q // h_kv, mem).amax(dim=1)
        for q_block in (64, 7, 128):
            with r.record_kv_attention(mem, q_block=q_block) as acc:
                _masked_sdpa_forward(mod, q, k, v, None, is_causal=True)
            self.assertIsNone(acc[0])
            self.assertTrue(torch.allclose(acc[1], ref, atol=1e-5), q_block)
            self.assertIsNone(_KV_ATTN_SCORE.get())
        with self.assertRaises(KeyError):
            with r.record_kv_attention(mem):
                raise KeyError("boom")
        self.assertIsNone(_KV_ATTN_SCORE.get())
        other = SimpleNamespace(config=object(), layer_idx=0)
        with self.assertRaises(RuntimeError), r.record_kv_attention(mem):
            _masked_sdpa_forward(other, q, k, v, None)
        self.assertIsNone(_KV_ATTN_SCORE.get())
        # End to end: query-blind KVzip scores cover every layer/head/slot, leave the bank untouched.
        k0 = self.c[0].clone()
        s = r.score_kvzip_attention(self.c, corpus_ids=self.ids, repeat_chunk=16)
        self.assertEqual(tuple(s.shape), (2, 2, self.c[2]))
        self.assertTrue(bool(((s >= 0) & (s <= 1)).all()) and torch.equal(self.c[0], k0))
        with mock.patch.object(NativeKvReader, "_build_dynamic_cache", side_effect=AssertionError("cloned")):
            with self.assertRaises(ValueError):
                r.score_kvzip_attention(self.c, corpus_ids=self.ids, max_total_tokens=self.c[2] + 10)

    def test_record_kv_attention_mask_no_grad_and_kv_mask_guard(self):
        r = self.r
        g = torch.Generator().manual_seed(2)
        h_q, h_kv, t_q, mem, d = 4, 2, 10, 6, 8
        t_k, n_rep = mem + t_q, h_q // h_kv
        q = torch.randn(1, h_q, t_q, d, generator=g).requires_grad_()
        k = torch.randn(1, h_kv, t_k, d, generator=g).requires_grad_()
        mod = SimpleNamespace(config=r.model.config, layer_idx=0)
        causal = torch.ones(t_q, t_k, dtype=torch.bool).tril(diagonal=t_k - t_q)
        per_head = causal.view(1, 1, t_q, t_k).repeat(1, h_q, 1, 1)
        per_head[:, :, :, 2] = False  # slot 2 masked for every head
        per_head[:, :n_rep, :, 4] = False  # slot 4 masked only for kv group 0's query heads
        with torch.no_grad():
            logits = (q @ k.repeat_interleave(n_rep, dim=1).transpose(-1, -2)) * d ** -0.5
            ref = torch.softmax(logits.masked_fill(~per_head, float("-inf")), -1)[0, :, :, :mem]
            ref = ref.amax(dim=1).view(h_kv, n_rep, mem).amax(dim=1)
        additive = torch.zeros(per_head.shape).masked_fill(~per_head, float("-inf"))
        for mask in (per_head, additive, per_head[:, :1].clone()):
            acc = [None, None]
            _record_kv_attention(_KvAttnScoreState(r.model.config, mem, acc, 3), mod, q, k, mask, None)
            self.assertFalse(acc[0].requires_grad)  # grad-free even outside no_grad
            self.assertTrue(bool((acc[0][:, 2] == 0.0).all()))
            if mask.shape[1] == h_q:
                self.assertTrue(torch.allclose(acc[0], ref, atol=1e-6))
                self.assertEqual(float(acc[0][0, 4]), 0.0)
                self.assertGreater(float(acc[0][1, 4]), 0.0)
        with r.kv_mask(torch.ones(2, 2, mem, dtype=torch.bool)):
            with self.assertRaisesRegex(RuntimeError, "kv_mask is active"):
                _record_kv_attention(_KvAttnScoreState(r.model.config, mem, [None, None], 3), mod, q, k, None, None)
        # Fully masked query row (all False / all -inf) must yield 0.0, never poison running max with NaN.
        for bad_mask in (torch.zeros((1, 1, q.shape[2], k.shape[2]), dtype=torch.bool),
                         torch.full((1, 1, q.shape[2], k.shape[2]), float("-inf"))):
            st = _KvAttnScoreState(r.model.config, mem, [None, None], 3)
            _record_kv_attention(st, mod, q, k, bad_mask, None)
            self.assertTrue(torch.isfinite(st.max_attn[0]).all() and float(st.max_attn[0].abs().max()) == 0.0)

    def test_score_kvzip_attention_chunk_parity(self):
        small = self.r.score_kvzip_attention(self.c, corpus_ids=self.ids, repeat_chunk=4)
        big = self.r.score_kvzip_attention(self.c, corpus_ids=self.ids, repeat_chunk=64)
        self.assertEqual(tuple(small.shape), (2, 2, self.c[2]))
        self.assertLess(float((small - big).abs().max()), 1e-5)

    def test_info_kvzip_surprisal_weighting_exact(self):
        r, c, surp, ids = self.r, self.c, self.surp, self.ids
        mem, sink = c[2], r.sink_len
        prompt = "Repeat all records above verbatim:\n"
        p_ids = r.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
        p_len, body = len(p_ids), mem - sink
        probe = torch.cat([p_ids, ids[0, sink:]])
        w = torch.zeros(len(probe))
        for k in range(body):  # query p_len - 1 + k predicts probe token p_len + k == corpus token sink + k
            self.assertEqual(int(probe[p_len + k]), int(ids[0, sink + k]))
            w[p_len - 1 + k] = max(float(surp[sink + k]), 0.0)
        seen = {}
        orig = KR._record_kv_attention

        def spy(state, module, query, key, mask, scaling):
            seen[module.layer_idx] = (query.detach().clone(), key.detach().clone(), mask, scaling)
            return orig(state, module, query, key, mask, scaling)

        with mock.patch.object(KR, "_record_kv_attention", spy):
            un1, wt1 = r.score_kvzip_attention(c, corpus_ids=ids, surprisal=surp, repeat_chunk=4096)
        self.assertEqual(sorted(seen), [0, 1])
        for layer, (q, k, mask, scaling) in seen.items():  # independent dense fp32 reference, one chunk
            h_q, t_q, d = q.shape[1:]
            h_kv, t_k = k.shape[1], k.shape[2]
            n_rep = h_q // h_kv
            self.assertEqual((t_q, t_k), (len(probe), mem + len(probe)))
            logits = (q[0].float() @ k[0].float().repeat_interleave(n_rep, 0).transpose(-1, -2))
            logits = logits * (scaling if scaling is not None else d ** -0.5)
            causal = torch.ones(t_q, t_k, dtype=torch.bool).tril(diagonal=t_k - t_q)
            if mask is not None:  # HF may pass its own causal mask: it must be exactly bottom-right causal
                self.assertTrue(mask.dtype == torch.bool and torch.equal(mask[0, 0, :, :t_k], causal))
            probs = torch.softmax(logits.masked_fill(~causal, float("-inf")), -1)[..., :mem]  # [H_q, T_q, mem]
            ref_w = (probs * w.view(1, -1, 1)).amax(dim=1).view(h_kv, n_rep, mem).amax(dim=1)
            ref_u = probs.amax(dim=1).view(h_kv, n_rep, mem).amax(dim=1)
            self.assertLess(float((wt1[layer] - ref_w).abs().max()), 1e-5, layer)
            self.assertLess(float((un1[layer] - ref_u).abs().max()), 1e-5, layer)
        self.assertGreater(float((wt1 - un1).abs().max()), 1e-3)
        # Verify non-uniform surprisal changes actual top-k slot selection (not just uniform rescaling).
        top_u = torch.topk(un1[..., r.sink_len :], k=4, dim=-1).indices.sort(dim=-1).values
        top_w = torch.topk(wt1[..., r.sink_len :], k=4, dim=-1).indices.sort(dim=-1).values
        self.assertFalse(torch.equal(top_u, top_w))
        for chunk in (4, 64):
            un, wt = r.score_kvzip_attention(c, corpus_ids=ids, surprisal=surp, repeat_chunk=chunk)
            plain = r.score_kvzip_attention(c, corpus_ids=ids, repeat_chunk=chunk)
            self.assertEqual((tuple(un.shape), tuple(wt.shape), wt.dtype, wt.device.type),
                             ((2, 2, mem), (2, 2, mem), torch.float32, "cpu"))
            self.assertTrue(torch.equal(un, plain), chunk)  # unweighted output bit-identical to surprisal=None
            self.assertLess(float((wt - wt1).abs().max()), 1e-5, chunk)
            self.assertIsNone(_KV_ATTN_SCORE.get())
        with self.assertRaisesRegex(ValueError, "corpus_ids"):
            r.score_kvzip_attention(c, surprisal=surp)
        with self.assertRaises(ValueError):
            r.score_kvzip_attention(c, corpus_ids=ids, surprisal=surp[:-1])
        with self.assertRaises(ValueError):
            r.score_kvzip_attention(c, corpus_ids=ids[0], surprisal=surp)  # rank-1 corpus_ids rejected
        bad_surp = surp.clone()
        bad_surp[r.sink_len] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            r.score_kvzip_attention(c, corpus_ids=ids, surprisal=bad_surp)
        with r.record_kv_attention(mem, track_weighted=True) as (acc, wacc, state):
            self.assertIs(state.max_wattn, wacc)
            self.assertIs(state.max_attn, acc)
            self.assertIsNone(state.q_weights)

    def test_chunked_surprisal_matches_full_cross_entropy(self):
        r = self.r
        ref_bank = r.exact_corpus_bank(DOCS, max_total_tokens=256)
        ids = r.strict_exact_prefix_ids(DOCS, max_total_tokens=256)
        with torch.inference_mode():
            full = r.model(input_ids=ids).logits[0].float()
        ref = torch.cat([torch.zeros(1), F.cross_entropy(full[:-1], ids[0, 1:], reduction="none")])
        for chunk in (1, 7, 128, 4096):
            (k, v, n), surp, cpu_ids = r.exact_corpus_bank_with_surprisal(DOCS, max_total_tokens=256, lm_head_chunk=chunk)
            self.assertEqual((surp.dtype, surp.device.type, tuple(surp.shape), n), (torch.float32, "cpu", (n,), ref_bank[2]))
            self.assertTrue(torch.allclose(surp, ref, atol=1e-5), chunk)
            self.assertTrue(torch.equal(cpu_ids, ids) and torch.equal(k, ref_bank[0]) and torch.equal(v, ref_bank[1]))
        with self.assertRaises(ValueError):
            r.exact_corpus_bank_with_surprisal(DOCS, lm_head_chunk=0)

    def test_constituent_questions_and_donor_isolation(self):
        for w in make_worlds(4):  # parser also holds on a differently seeded world set
            self.assertEqual(len(KP._constituent_questions(w)), 2)
        ws = KP.make_prune_worlds()  # all 12 pilot worlds (= make_worlds()[:n], as in pilot_native_cg)
        base = make_worlds()
        hop1 = []
        for w, b in zip(ws, base):
            self.assertEqual(w["questions"][:3], b["questions"])
            self.assertEqual([q["kind"] for q in w["questions"]], list(KP.ALL_KINDS))
            h1, h2 = w["questions"][3:]
            self.assertIn(h1["gold"], w["docs"][1])
            self.assertIn(h1["gold"], w["docs"][4])
            self.assertIn(h2["gold"], w["docs"][4])
            for q in (h1, h2):
                vals = [_norm(x) for x in (q["gold"], *q["distractors"])]
                self.assertEqual(len(set(vals)), len(vals))
                self.assertFalse(any(a != b and a in b for a in vals for b in vals))
                self.assertTrue(grade(f" {q['gold']}.", q))
                self.assertFalse(grade(q["distractors"][0], q))
                self.assertFalse(grade(f"{q['gold']} or {q['distractors'][0]}", q))
            hop1.append(_norm(h1["gold"]))
        self.assertEqual(len(set(hop1)), len(hop1))
        # Mini end-to-end arm loop (short docs, 1-token answers) incl. the save/reload gate and swap.
        mini = [{**w, "docs": [d[:30] for d in w["docs"]]} for w in ws[:2]]
        r = self.r
        with mock.patch.dict(KP.GEN, {"max_new_tokens": 1}), mock.patch.object(KP, "REPEAT_CHUNK", 64), \
                tempfile.TemporaryDirectory() as tmp:
            burst = lambda _label: contextlib.nullcontext()  # noqa: E731
            res = [KP.eval_world(r, w, 8, 2048, None, burst, save_dir=Path(tmp) if i == 0 else None)
                   for i, w in enumerate(mini)]
            recipient_c = r.exact_corpus_bank(mini[0]["docs"], max_total_tokens=2048)
            donor = res[1]["donor"]
            self.assertFalse(_storages(*donor[0][:2]) & _storages(*recipient_c[:2]))
            self.assertEqual(donor[1], res[1]["c_tokens"])
            self.assertEqual(donor[0][2], r.sink_len + 8)
            swapped = [KP.eval_swapped(r, w, res[(i + 1) % 2]["donor"], None) for i, w in enumerate(mini)]
        gate = res[0]["save_gate"]
        self.assertTrue(gate["passed"], gate)
        self.assertGreater(gate["disk_ratio"], 1.5)
        self.assertTrue(gate["int8_passed"], gate)
        self.assertGreater(gate["int8_disk_ratio"], gate["disk_ratio"])
        for arm in (KP.INT8_ARM, "prune_info_kvzip", "prune_info_kvzip_int8"):
            self.assertTrue(all(len(x["preds"][arm]) == len(mini[0]["questions"]) for x in res), arm)
        self.assertEqual(set(res[0]["preds"]), set(KP.ARMS) - {"swapped_kvzip_repeat"})
        preds = {a: [x["preds"][a] for x in res] for a in res[0]["preds"]} | {"swapped_kvzip_repeat": swapped}
        s = KP.summarize(mini, preds)
        self.assertEqual(set(s["arms"]), set(KP.ARMS))
        self.assertTrue({"prune_info_kvzip", "prune_info_kvzip_int8"} <= set(s["arms"]))
        self.assertEqual(
            {a: set(v) for a, v in s["paired_bootstrap_info_kvzip_vs"].items()},
            {"prune_info_kvzip": set(KP.INFO_VS),
             "prune_info_kvzip_int8": set(KP.INFO_VS) | {KP.INT8_ARM, "prune_info_kvzip"}},
        )
        self.assertTrue(0.0 <= s["donor_pull_rate"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
