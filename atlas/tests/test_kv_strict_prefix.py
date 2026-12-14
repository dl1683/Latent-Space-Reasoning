from __future__ import annotations

import unittest

import torch
from transformers import Qwen3Config, Qwen3Model

from atlas.kv_reader import NativeKvReader, serialize_exact_prefix_units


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

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        """Lossless inverse of __call__ (257 is the only special id)."""
        special = b"" if skip_special_tokens else b"<s>"
        return b"".join(special if i == 257 else bytes([i]) for i in ids).decode("utf-8")


class _LowercasingTokenizer(_ByteTokenizer):
    """Lossy: case is dropped before encoding, so distinct texts can share token IDs."""

    def __call__(self, text: str, **kw: object) -> dict[str, torch.Tensor]:
        return super().__call__(text.lower(), **kw)  # type: ignore[arg-type]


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


def _parse_frames(body: str) -> list[str]:
    """Independent left-to-right decoder of the length-framed stream (the injectivity witness)."""
    raw, out, i = body.encode("utf-8"), [], 0
    while i < len(raw):
        head = b"<doc bytes="
        assert raw[i : i + len(head)] == head
        j = raw.index(b">", i)
        n = int(raw[i + len(head) : j])
        assert raw[j + 1 : j + 2] == b"\n"
        out.append(raw[j + 2 : j + 2 + n].decode("utf-8"))
        tail = b"\n</doc>\n"
        assert raw[j + 2 + n : j + 2 + n + len(tail)] == tail
        i = j + 2 + n + len(tail)
    return out


class StrictExactPrefixTests(unittest.TestCase):
    def test_bank_uses_one_full_serialization_and_matches_direct_prefill(self) -> None:
        reader = _reader()
        expected_text = SINK + serialize_exact_prefix_units(TEXTS)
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

    def test_serialization_is_injective(self) -> None:
        reader = _reader()
        ids = lambda texts: reader.strict_exact_prefix_ids(texts, max_total_tokens=256)[0].tolist()  # noqa: E731
        # The old bullet stream `- {text}\n` made these two collide (both "- a\n- b\n").
        self.assertNotEqual(ids(["a\n- b"]), ids(["a", "b"]))
        self.assertNotEqual(serialize_exact_prefix_units(["a\n- b"]), serialize_exact_prefix_units(["a", "b"]))
        # Frames are length-delimited in UTF-8 bytes, so frame-like or multi-byte text cannot forge a boundary.
        e_acute = "caf\u00e9"
        self.assertEqual(serialize_exact_prefix_units([e_acute]), "<doc bytes=5>\ncaf\u00e9\n</doc>\n")
        forged = "a\n</doc>\n<doc bytes=1>\nb"
        groups = [[], [""], ["", ""], ["a", "b"], ["ab"], ["a\n- b"], ["a\n", "b"], ["a", "\nb"], [forged],
                  ["a", "b", ""], [e_acute], ["cafe"], ["- a"], ["<doc bytes=1>\na\n</doc>\n"]]
        bodies = [serialize_exact_prefix_units(g) for g in groups]
        self.assertEqual(len(set(bodies)), len(groups))
        self.assertEqual(len({tuple(ids(g)) for g in groups}), len(groups))  # distinct token IDs too
        for g, body in zip(groups, bodies):  # and the body decodes back to exactly the unit sequence
            self.assertEqual(_parse_frames(body), g)
        with self.assertRaises(ValueError):
            serialize_exact_prefix_units(["\ud800"])  # a lone surrogate has no UTF-8 encoding

    def test_lossy_tokenizer_fails_closed(self) -> None:
        reader = _reader()
        self.assertEqual(int(reader.strict_exact_prefix_ids(["A"], max_total_tokens=64).shape[0]), 1)  # control
        reader.tokenizer = _LowercasingTokenizer()
        reader.sink_ids = reader.tokenizer(SINK, return_tensors="pt")["input_ids"]
        reader.sink_len = int(reader.sink_ids.shape[1])
        reader._sink_ids_cpu = None
        with self.assertRaisesRegex(ValueError, "not lossless"):
            reader.strict_exact_prefix_ids(["A"], max_total_tokens=64)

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
