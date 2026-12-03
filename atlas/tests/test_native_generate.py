"""CPU wiring checks; no pretrained weights or task-quality claims."""
import unittest
from types import SimpleNamespace

import torch

from atlas.native_generate import generate_from_bank


class FakeReader:
    device = "cpu"

    def __init__(self):
        self.calls = []
        self.decoded = []
        self.head_calls = 0
        self.tokenizer = self.Tokenizer(self)
        self.model = SimpleNamespace(model=self.forward, lm_head=self.head,
                                     get_input_embeddings=lambda: lambda ids: ids.float().unsqueeze(-1))

    class Tokenizer:
        def __init__(self, reader):
            self.reader = reader

        def __call__(self, text, **kw):
            self.reader.prompt = (text, kw)
            return {"input_ids": torch.tensor([[1, 2]])}

        def decode(self, ids, **kw):
            self.reader.decoded.append(list(ids))
            return str(ids[0]) if ids else ""

    def _build_dynamic_cache(self, k, v):
        return (k, v)

    def forward(self, **kw):
        self.calls.append(kw)
        if "input_ids" in kw:
            cache = kw["past_key_values"]
            h = 1.0 if cache is None else float(cache[0])
        else:
            h = float(kw["inputs_embeds"].item()) + 1.0
        return SimpleNamespace(last_hidden_state=torch.tensor([[[h]]]), past_key_values=(h, 0))

    def head(self, h):
        self.head_calls += 1
        return torch.nn.functional.one_hot(h.long().flatten(), 16).float()

    def _greedy_decode(self, cache, first, base_len, max_new_tokens, decode_chunk, checkpoint_fn, label):
        self.decode_args = (cache, base_len, max_new_tokens)
        if checkpoint_fn:
            checkpoint_fn(label)
        return [int(first.item())] * max_new_tokens


class TestNativeGenerate(unittest.TestCase):
    def test_feedback_updates_without_decoding(self):
        r = FakeReader()
        checks = []
        result = generate_from_bank(r, (3, 0, 8), "q", latent_steps=2, checkpoint_fn=checks.append)
        self.assertEqual(result["text"], "5")
        self.assertEqual(r.head_calls, 1)
        self.assertEqual(len(r.decoded), 1)
        self.assertEqual([x["position_ids"].tolist() for x in r.calls], [[[8, 9]], [[10]], [[11]]])
        self.assertEqual(r.calls[0]["attention_mask"].shape[-1], 10)
        self.assertIsNone(r.calls[1]["attention_mask"])
        self.assertIsNone(r.calls[2]["attention_mask"])
        self.assertNotIn("input_ids", r.calls[1])
        self.assertNotIn("input_ids", r.calls[2])
        self.assertEqual(r.decode_args[1], 12)
        self.assertEqual(checks, ["native_query_prefill", "native_latent_step", "native_latent_step", "native_free_decode"])

    def test_pause_has_same_forward_count_and_positions(self):
        a, b = FakeReader(), FakeReader()
        x = generate_from_bank(a, (3, 0, 8), "q", latent_steps=2)
        y = generate_from_bank(b, (3, 0, 8), "q", latent_steps=2, update="pause")
        self.assertEqual(y["text"], "3")
        self.assertNotEqual(x["text"], y["text"])
        self.assertEqual([c["position_ids"].tolist() for c in a.calls], [c["position_ids"].tolist() for c in b.calls])
        self.assertEqual(a.head_calls, b.head_calls)

    def test_bank_intervention_and_memory_off(self):
        a, b, c = FakeReader(), FakeReader(), FakeReader()
        x = generate_from_bank(a, (3, 0, 8), "q")
        y = generate_from_bank(b, (4, 0, 8), "q")
        z = generate_from_bank(c, None, "q")
        self.assertEqual((x["text"], y["text"], z["text"]), ("3", "4", "1"))
        self.assertEqual(z["memory_tokens"], 0)
        self.assertFalse(a.prompt[1]["add_special_tokens"])
        self.assertTrue(c.prompt[1]["add_special_tokens"])
        self.assertEqual(x["stop_reason"], "token_limit")
        self.assertEqual(len(a.calls), 1)

    def test_early_stop_and_invalid_arguments(self):
        r = FakeReader()
        r._greedy_decode = lambda *a: []
        self.assertEqual(generate_from_bank(r, None, "q")["stop_reason"], "stop_id")
        for args in ({"latent_steps": -1}, {"update": "bad"}, {"max_new_tokens": 0}, {"decode_chunk": 0}):
            with self.assertRaises(ValueError):
                generate_from_bank(r, None, "q", **args)
        with self.assertRaises(ValueError):
            generate_from_bank(r, None, " ")


if __name__ == "__main__":
    unittest.main()
