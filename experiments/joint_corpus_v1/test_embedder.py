"""Stable encoder fingerprint tests."""
from __future__ import annotations

import json
import unittest

from experiments.joint_corpus_v1.embedder import fingerprint_tokenizer


class _Backend:
    def __init__(self) -> None:
        self.state = {"version": "1.0", "padding": None, "truncation": None}

    def to_str(self) -> str:
        return json.dumps(self.state, sort_keys=True)


class _Tokenizer:
    def __init__(self) -> None:
        self.backend_tokenizer = _Backend()
        self.vocabulary = {"<pad>": 0, "hello": 1}
        self.special_tokens_map = {"pad_token": "<pad>"}
        self.model_max_length = 384
        self.padding_side = "right"
        self.truncation_side = "right"

    def get_vocab(self) -> dict[str, int]:
        return dict(self.vocabulary)


class TokenizerFingerprintTests(unittest.TestCase):
    def test_fingerprint_ignores_mutable_per_call_padding_and_truncation(self) -> None:
        tokenizer = _Tokenizer()
        before = fingerprint_tokenizer(tokenizer)
        tokenizer.backend_tokenizer.state["padding"] = {
            "strategy": "BatchLongest", "direction": "Right", "pad_id": 0,
        }
        tokenizer.backend_tokenizer.state["truncation"] = {
            "direction": "Right", "max_length": 384, "strategy": "LongestFirst",
        }
        after = fingerprint_tokenizer(tokenizer)
        self.assertEqual(before, after)

    def test_fingerprint_changes_when_vocabulary_changes(self) -> None:
        tokenizer = _Tokenizer()
        before = fingerprint_tokenizer(tokenizer)
        tokenizer.vocabulary["world"] = 2
        self.assertNotEqual(before, fingerprint_tokenizer(tokenizer))


if __name__ == "__main__":
    unittest.main()
