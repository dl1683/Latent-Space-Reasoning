from __future__ import annotations

import unittest

import torch
from transformers import Qwen3Config, Qwen3Model

from atlas.kv_reader import NativeKvReader


SINK = "Mem:\n"
TEXTS = ("alpha", "beta")


class _ByteTokenizer:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        truncation: bool = False,
        max_length: int | None = None,
        return_tensors: str | None = None,
    ) -> dict[str, torch.Tensor]:
        self.calls.append(
            {
                "text": text,
                "add_special_tokens": add_special_tokens,
                "truncation": truncation,
                "max_length": max_length,
                "return_tensors": return_tensors,
            }
        )
        ids = ([257] if add_special_tokens else []) + list(text.encode("utf-8"))
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def _reader() -> NativeKvReader:
    config = Qwen3Config(
        vocab_size=258,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        use_sliding_window=False,
    )
    config._attn_implementation = "eager"
    model = Qwen3Model(config).eval()
    reader = NativeKvReader.__new__(NativeKvReader)
    reader.device = "cpu"
    reader.sink_prefix = SINK
    reader.tokenizer = _ByteTokenizer()
    reader.model = type("ModelWrapper", (), {"model": model, "config": config})()
    reader.sink_ids = reader.tokenizer(SINK, return_tensors="pt")["input_ids"]
    reader.sink_len = int(reader.sink_ids.shape[1])
    reader.n_layers = config.num_hidden_layers
    return reader


class StrictExactPrefixTests(unittest.TestCase):
    def test_bank_uses_one_full_serialization_and_matches_direct_prefill(self) -> None:
        reader = _reader()
        expected_text = SINK + "".join(f"- {text}\n" for text in TEXTS)
        ids = reader.strict_exact_prefix_ids(TEXTS, max_total_tokens=128)

        self.assertEqual(reader.tokenizer.calls[-1]["text"], expected_text)
        self.assertFalse(reader.tokenizer.calls[-1]["truncation"])
        self.assertIsNone(reader.tokenizer.calls[-1]["max_length"])
        self.assertEqual(ids.device.type, "cpu")

        k, v, length = reader.strict_exact_prefix_bank(TEXTS, max_total_tokens=128)
        positions = torch.arange(length, dtype=torch.long).unsqueeze(0)
        with torch.inference_mode():
            out = reader.model.model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                position_ids=positions,
                cache_position=positions[0],
                use_cache=True,
            )
            expected_k, expected_v = reader._stack_cache(out.past_key_values)

        self.assertEqual(length, int(ids.shape[1]))
        self.assertTrue(torch.equal(k, expected_k))
        self.assertTrue(torch.equal(v, expected_v))

    def test_total_overflow_refuses_before_model_prefill(self) -> None:
        reader = _reader()
        calls = 0

        def count_forward(_module, _args) -> None:
            nonlocal calls
            calls += 1

        hook = reader.model.model.register_forward_pre_hook(count_forward)
        try:
            with self.assertRaisesRegex(ValueError, "refusing truncation"):
                reader.strict_exact_prefix_bank(TEXTS, max_total_tokens=10)
        finally:
            hook.remove()

        self.assertEqual(calls, 0)
        self.assertFalse(reader.tokenizer.calls[-1]["truncation"])
        self.assertIsNone(reader.tokenizer.calls[-1]["max_length"])


if __name__ == "__main__":
    unittest.main()
