"""CPU checks for native corpus-bank consolidation (tiny random Qwen3 + char tokenizer; no downloads)."""
import json
import hashlib
import re
import struct
import unittest
from unittest import mock

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from atlas.benchmarks import pilot_native_cg as P
from atlas.kv_reader import CHAT_SINK_PREFIX, NativeKvReader, serialize_exact_prefix_units

_SPECIAL = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4}
_SPLIT = re.compile("(" + "|".join(re.escape(s) for s in _SPECIAL) + ")")
VOCAB, MODEL_VOCAB = 128, 136  # rows 128..135 are lm_head padding (never real tokens)


class CharTok:
    all_special_ids = [0, 1, 2]
    eos_token_id = 2
    unk_token_id = None
    added_tokens_decoder = {3: "<think>", 4: "</think>"}

    def __len__(self):
        return VOCAB

    def _ids(self, text):
        out = []
        for part in _SPLIT.split(text):
            if part in _SPECIAL:
                out.append(_SPECIAL[part])
            else:
                out += [ord(c) if c == "\n" or 32 <= ord(c) < 127 else ord("?") for c in part]
        return out

    def __call__(self, text, add_special_tokens=True, return_tensors=None, **_kw):
        ids = self._ids(text)
        return {"input_ids": torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids}

    def convert_tokens_to_ids(self, name):
        return _SPECIAL.get(name)

    def decode(self, ids, skip_special_tokens=False):
        inv = {v: k for k, v in _SPECIAL.items()}
        return "".join("" if i in inv and skip_special_tokens else inv.get(i, chr(i) if 10 <= i < VOCAB else "") for i in ids)

    def batch_decode(self, seqs, skip_special_tokens=False):
        return [self.decode(s, skip_special_tokens) for s in seqs]


def mock_reader(eos_bias: bool = False) -> NativeKvReader:
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=MODEL_VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=8192,
                      tie_word_embeddings=False, attn_implementation="sdpa")
    model = Qwen3ForCausalLM(cfg).eval()
    if eos_bias:  # raw argmax is ALWAYS a special/padding row
        head = torch.nn.Linear(32, MODEL_VOCAB, bias=True)
        with torch.no_grad():
            head.weight.copy_(model.lm_head.weight)
            head.bias.zero_()
            head.bias[[0, 2, 3, 130]] = 1e4
        model.lm_head = head
    r = NativeKvReader.__new__(NativeKvReader)
    r.tokenizer, r.model, r.device, r.dtype = CharTok(), model, "cpu", torch.float32
    r.sink_prefix = CHAT_SINK_PREFIX
    r.sink_ids = r.tokenizer(CHAT_SINK_PREFIX, return_tensors="pt")["input_ids"]
    r.sink_len, r.n_layers, r.hidden_size, r.stop_ids = int(r.sink_ids.shape[1]), 2, 32, (0, 2)
    return r


DOCS = ["Project A is run by Mara.", "Mara holds code KX-1234.", "Cap is $40,100."]


class TestNativeCG(unittest.TestCase):
    def test_source_token_ids_sha256_is_versioned_and_sensitive(self):
        ids = torch.tensor([[1, 42, 2]], dtype=torch.long)
        expected = hashlib.sha256(
            b"latent-atlas-token-ids-v1\0" + struct.pack("<Q", 3)
            + struct.pack("<Q", 1) + struct.pack("<Q", 42) + struct.pack("<Q", 2)
        ).hexdigest()
        self.assertEqual(P._token_ids_sha256(ids), expected)
        self.assertNotEqual(P._token_ids_sha256(ids), P._token_ids_sha256(torch.tensor([[1, 42, 3]])))

    def test_bank_sha256_covers_exact_bytes_dtype_shape_and_key_value_order(self):
        k = torch.tensor([[[[1.0, 2.0]]]], dtype=torch.float32)
        v = torch.tensor([[[[3.0, 4.0]]]], dtype=torch.float32)
        digest = P._bank_sha256((k, v), chunk_bytes=3)
        self.assertEqual(digest, P._bank_sha256((k.clone(), v.clone()), chunk_bytes=3))
        self.assertNotEqual(digest, P._bank_sha256((k, v + 1), chunk_bytes=3))
        self.assertNotEqual(digest, P._bank_sha256((v, k), chunk_bytes=3))
        self.assertNotEqual(digest, P._bank_sha256((k.half(), v.half()), chunk_bytes=3))

    @classmethod
    def setUpClass(cls):
        cls.r = mock_reader()
        cls.c = cls.r.exact_corpus_bank(DOCS, max_total_tokens=256)

    def test_exact_corpus_bank_refuses_overflow_and_no_truncation(self):
        r, (k, _, n) = self.r, self.c
        expect = r.sink_len + len(serialize_exact_prefix_units(DOCS))  # one token per char (mock tokenizer)
        self.assertEqual(n, expect)
        self.assertEqual(tuple(k.shape[:3]), (2, 2, expect))
        long_doc = "x" * 400  # longer than encode_unit's 256 default: must NOT be truncated
        self.assertEqual(r.exact_corpus_bank([long_doc], max_total_tokens=1024)[2],
                         r.sink_len + len(serialize_exact_prefix_units([long_doc])))
        with self.assertRaises(ValueError):
            r.exact_corpus_bank(DOCS, max_total_tokens=n - 1)
        r.sink_prefix = "XX"  # boundary mismatch must raise
        try:
            with self.assertRaises(ValueError):
                r.exact_corpus_bank(DOCS)
        finally:
            r.sink_prefix = CHAT_SINK_PREFIX

    def test_continue_from_bank_and_inputs_embeds_parity(self):
        r, c = self.r, self.c
        k0, v0 = c[0].clone(), c[1].clone()
        ids = r.tokenizer("Q: x", return_tensors="pt")["input_ids"]
        k, v, n, logits = r.continue_from_bank(c, input_ids=ids)
        self.assertEqual((n, int(k.shape[2]), tuple(logits.shape)), (c[2] + 4, c[2] + 4, (MODEL_VOCAB,)))
        with torch.inference_mode():  # cached continuation == full prefill
            full = r.model.model(input_ids=torch.cat([torch.tensor([r.tokenizer._ids(CHAT_SINK_PREFIX + serialize_exact_prefix_units(DOCS))]), ids], 1))
            ref = r.model.lm_head(full.last_hidden_state[0, -1]).float()
        self.assertLess(float((logits - ref).abs().max()), 1e-4)
        for bad in ({}, {"input_ids": ids, "inputs_embeds": torch.zeros(1, 4, 32)}):
            with self.assertRaises(ValueError):
                r.continue_from_bank(c, **bad)
        g = r.verify_inputs_embeds_parity(c)
        self.assertTrue(g["passed"] and g["len_match"] and g["top1_match"], g)
        self.assertTrue(torch.equal(c[0], k0) and torch.equal(c[1], v0) and c[2] == n - 4)

    def test_consolidate_bank_all_modes_exact_length_and_self_replay_parity(self):
        r = mock_reader(eos_bias=True)
        c = r.exact_corpus_bank(DOCS)
        k0 = c[0].clone()
        n_w, steps, calls = len(P.WRITER_PROMPT), 6, []
        soft, ms = r.consolidate_bank(c, P.WRITER_PROMPT, mode="soft", n_steps=steps, top_k=8, checkpoint_fn=calls.append)
        disc, md = r.consolidate_bank(c, P.WRITER_PROMPT, mode="discrete", n_steps=steps)
        neutral, mn = r.consolidate_bank(c, P.WRITER_PROMPT, mode="neutral", n_steps=steps)
        rep, _ = r.consolidate_bank(c, P.WRITER_PROMPT, mode="replay", n_steps=steps, replay_embeds=ms["recorded_embeds"])
        for bank in (soft, disc, neutral, rep):
            self.assertEqual((bank[2], int(bank[0].shape[2])), (c[2] + n_w + steps,) * 2)
        self.assertEqual(tuple(ms["recorded_embeds"].shape), (1, steps, 32))
        self.assertEqual(len(md["emitted_ids"]), steps)
        self.assertTrue(all(5 <= i < VOCAB for i in md["emitted_ids"]), md["emitted_ids"])
        self.assertEqual(mn["mode"], "neutral")
        self.assertEqual(mn["neutral_input_rms"], 0.0)
        self.assertEqual(calls, ["consolidate_soft"])  # every 4 steps
        diff = max(float((soft[0] - rep[0]).abs().max()), float((soft[1] - rep[1]).abs().max()))
        self.assertLess(diff, 1e-4)
        self.assertTrue(torch.equal(c[0], k0))
        with self.assertRaises(ValueError):
            r.consolidate_bank(c, P.WRITER_PROMPT, mode="replay", n_steps=steps, replay_embeds=torch.zeros(1, steps + 1, 32))
        for bad in ({"mode": "x"}, {"n_steps": 0}, {"temperature": 0.0}, {"top_k": 0}):
            with self.assertRaises(ValueError):
                r.consolidate_bank(c, P.WRITER_PROMPT, **bad)

    def test_continue_and_consolidate_refuse_overflow_before_cloning_cache(self):
        r, c = mock_reader(), self.c
        ids = r.tokenizer("Q: x", return_tensors="pt")["input_ids"]
        n_w, steps = len(P.WRITER_PROMPT), 4
        with mock.patch.object(NativeKvReader, "_build_dynamic_cache", side_effect=AssertionError("cloned")):
            with self.assertRaises(ValueError):
                r.continue_from_bank(c, input_ids=ids, max_total_tokens=c[2] + 3)
            with self.assertRaises(ValueError):
                r.consolidate_bank(c, P.WRITER_PROMPT, mode="neutral", n_steps=steps,
                                   max_total_tokens=c[2] + n_w + steps - 1)
            r.model.config.max_position_embeddings = c[2] + 3
            try:
                with self.assertRaises(ValueError):
                    r.continue_from_bank(c, input_ids=ids)
                with self.assertRaises(ValueError):
                    r.consolidate_bank(c, P.WRITER_PROMPT, mode="neutral", n_steps=steps)
            finally:
                r.model.config.max_position_embeddings = 8192
        self.assertEqual(r.continue_from_bank(c, input_ids=ids, max_total_tokens=c[2] + 4)[2], c[2] + 4)

    def test_world_generator_and_grading_sanity(self):
        ws, again = P.make_worlds(), P.make_worlds()
        self.assertEqual(ws, again)
        self.assertEqual(len({tuple(w["docs"]) for w in ws}), 12)
        for w in ws:
            self.assertEqual((len(w["docs"]), [q["kind"] for q in w["questions"]]), (7, list(P.KINDS)))
            mh, rv, ct = w["questions"]
            self.assertIn(mh["gold"], w["docs"][4])
            self.assertTrue(all(d in w["docs"][2] + w["docs"][3] for d in mh["distractors"]))
            self.assertIn(rv["stale"], w["docs"][0])
            self.assertIn(rv["gold"], w["docs"][5])
            self.assertNotIn(rv["gold"], w["docs"][0])
            self.assertIn(ct["gold"], w["docs"][2])
            for q in w["questions"]:
                self.assertTrue(P.grade(f" {q['gold']}.", q))
                self.assertFalse(P.grade(q["distractors"][0], q))
                self.assertFalse(P.grade(f"{q['gold']} or {q['distractors'][0]}", q))
        golds = [P._norm(q["gold"]) for w in ws for q in w["questions"]]
        self.assertEqual(len(set(golds)), len(golds))
        # End-to-end arm loop on the mock (short docs keep it fast); swap uses the donor's embeds.
        mini = [{**w, "docs": [d[:90] for d in w["docs"]]} for w in ws[:2]]
        cfg = {"n_steps": 4, "top_k": 8, "temperature": 0.7}
        with mock.patch.dict(P.GEN, {"max_new_tokens": 3}):
            a = [P.eval_world_phase_a(self.r, w, cfg, 2048, None) for w in mini]
            b = [P.eval_world_phase_b(self.r, w, a[(i + 1) % 2]["recorded_embeds"], cfg, 2048, None) for i, w in enumerate(mini)]
            g2 = P.gate2_latent_parity(self.r, mini[0], cfg, 2048, None)
        self.assertTrue(g2["passed"], g2)
        json.dumps(g2)
        self.assertEqual([x["c_checksum"] for x in a], [x["c_checksum"] for x in b])  # rebuilt C is identical
        self.assertEqual(set(a[0]["preds"]), set(P.ARMS) - {"C_plus_swapped_G"})
        preds = {arm: [x["preds"][arm] for x in a] for arm in a[0]["preds"]} | {"C_plus_swapped_G": [x["preds"] for x in b]}
        s = P.summarize(mini, preds)
        self.assertEqual(set(s["arms"]), set(P.ARMS))
        self.assertTrue(0.0 <= s["donor_pull_rate"] <= 1.0)

    def test_donor_pull_excludes_mixed_answers_and_rebuilt_c_fails_closed(self):
        ws = P.make_worlds()[:2]
        donor = [[ws[(i + 1) % 2]["questions"][k]["gold"] for k in range(3)] for i in range(2)]
        mixed = [[f"{ws[i]['questions'][k]['gold']} {d}" for k, d in enumerate(row)] for i, row in enumerate(donor)]
        base = {arm: [["x"] * 3] * 2 for arm in P.ARMS}
        self.assertEqual(P.summarize(ws, base | {"C_plus_swapped_G": donor})["donor_pull_rate"], 1.0)
        self.assertEqual(P.summarize(ws, base | {"C_plus_swapped_G": mixed})["donor_pull_rate"], 0.0)
        a = P._checksum(self.c)
        P._check_same_c(a, P._checksum(self.r.exact_corpus_bank(DOCS, max_total_tokens=256)), "same")
        for bad in ((a[0] * 1.5 + 10.0, a[1], a[2]), (a[0], a[1], (1,) + tuple(a[2][1:]))):
            with self.assertRaises(RuntimeError):
                P._check_same_c(a, bad, "bad")


if __name__ == "__main__":
    unittest.main()
