"""Versioned cache identity and legacy-compatibility checks."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from experiments.joint_corpus_v1.atlas_eval import _load_cached_embeddings
from experiments.joint_corpus_v1.orientation_screen import _document_vector_cache_receipt
from experiments.joint_corpus_v1.train_eval import (
    CorpusDataset,
    _embedding_cache_key_v1,
    _embedding_cache_key_v2,
    _embedding_manifest_json,
    build_embedding_execution_manifest,
    embed_dataset,
)


class _BackendTokenizer:
    def to_str(self):
        return '{"type":"test","vocab":{"token":0},"padding":null,"truncation":null}'


class _Tokenizer:
    backend_tokenizer = _BackendTokenizer()
    special_tokens_map = {}
    model_max_length = 128
    padding_side = "right"
    truncation_side = "right"

    def get_vocab(self):
        return {"token": 0}


def _dataset() -> CorpusDataset:
    return CorpusDataset(
        name="demo",
        revision="revision-1",
        chunks=(
            SimpleNamespace(chunk_id="doc-1", text="first document"),
            SimpleNamespace(chunk_id="doc-2", text="second document"),
        ),
        queries={"q-1": "query one", "q-2": "query two"},
        qrels={},
        splits={"train": (), "test": ()},
        source_files={"corpus.jsonl": "a" * 64},
    )


def _manifest(data: CorpusDataset, *, batch_size=4, shard_size=8, files=None) -> dict:
    with tempfile.TemporaryDirectory() as temporary:
        model_path = Path(temporary) / "snapshot-abc"
        model_path.mkdir()
        (model_path / "config.json").write_text('{"hidden_size":3}', encoding="utf-8")
        return build_embedding_execution_manifest(
            data,
            model_path=model_path,
            tokenizer=_Tokenizer(),
            device="cpu",
            batch_size=batch_size,
            max_length=64,
            shard_size=shard_size,
            model_file_hashes=files or {"model.safetensors": "b" * 64},
        )


class EmbeddingCacheIdentityTests(unittest.TestCase):
    def test_legacy_v1_key_remains_the_frozen_digest(self):
        data = SimpleNamespace(
            name="demo", source_files={"z.jsonl": "b" * 64, "a.jsonl": "a" * 64},
        )
        self.assertEqual(
            _embedding_cache_key_v1(data, Path("snapshot-abc"), 384),
            "326c3aed48dbcac0bc29b743c0cf09b38dfe71a9c6b274f1866a4ad91725b36b",
        )

    def test_legacy_receipt_requires_opt_in_and_labels_unknown_builder(self):
        data = _dataset()
        model_path = Path("snapshot-abc")
        key = _embedding_cache_key_v1(data, model_path, 384)
        with tempfile.TemporaryDirectory() as temporary:
            cache_dir = Path(temporary)
            cache_bytes = b"pinned legacy fixture bytes"
            (cache_dir / f"demo-{key}.npz").write_bytes(cache_bytes)
            with patch("experiments.joint_corpus_v1.orientation_screen.DATASET_ORDER", ("demo",)):
                with self.assertRaisesRegex(ValueError, "explicit legacy-v1 mode"):
                    _document_vector_cache_receipt({"demo": data}, cache_dir, model_path)
                receipt = _document_vector_cache_receipt(
                    {"demo": data}, cache_dir, model_path, legacy_v1_cache=True,
                )
        self.assertEqual(receipt["demo"]["cache_format"], "legacy-v1")
        self.assertIsNone(receipt["demo"]["builder_batch_size"])
        self.assertEqual(receipt["demo"]["cache_key"], key)
        self.assertEqual(
            receipt["demo"]["cache_sha256"],
            hashlib.sha256(cache_bytes).hexdigest(),
        )
    def test_v2_key_changes_with_batch_model_dtype_instruction_and_shard(self):
        data = _dataset()
        original = _manifest(data)
        original_key = _embedding_cache_key_v2(data, original)
        self.assertEqual(original_key, _embedding_cache_key_v2(data, copy.deepcopy(original)))

        variants = []
        changed_batch = copy.deepcopy(original)
        changed_batch["internal_batch_size"] = 5
        variants.append(changed_batch)
        changed_model = copy.deepcopy(original)
        changed_model["model"]["files_sha256"]["model.safetensors"] = "c" * 64
        variants.append(changed_model)
        changed_dtype = copy.deepcopy(original)
        changed_dtype["model_dtype"] = "float64"
        variants.append(changed_dtype)
        changed_instruction = copy.deepcopy(original)
        changed_instruction["instructions"]["query"] += " extra"
        variants.append(changed_instruction)
        changed_shard = copy.deepcopy(original)
        changed_shard["outer_shard_size"] = 9
        variants.append(changed_shard)
        for variant in variants:
            self.assertNotEqual(original_key, _embedding_cache_key_v2(data, variant))

    def test_v2_manifest_is_bound_to_dataset_revision_and_order(self):
        data = _dataset()
        manifest = _manifest(data)
        changed = _dataset()
        changed.revision = "revision-2"
        with self.assertRaisesRegex(ValueError, "another dataset"):
            _embedding_cache_key_v2(changed, manifest)
        reordered = _dataset()
        reordered.chunks = tuple(reversed(reordered.chunks))
        with self.assertRaisesRegex(ValueError, "another dataset"):
            _embedding_cache_key_v2(reordered, manifest)

    def test_v2_loader_checks_manifest_and_ids_before_reuse(self):
        data = _dataset()
        manifest = _manifest(data)
        key = _embedding_cache_key_v2(data, manifest)
        with tempfile.TemporaryDirectory() as temporary:
            cache_dir = Path(temporary)
            path = cache_dir / f"demo-v2-{key}.npz"
            documents = np.ones((2, 3), dtype=np.float32)
            queries = np.zeros((2, 3), dtype=np.float32)
            np.savez_compressed(
                path,
                cache_key=np.asarray(key),
                execution_manifest_json=np.asarray(_embedding_manifest_json(manifest)),
                document_ids=np.asarray(data.document_ids, dtype=np.str_),
                query_ids=np.asarray(sorted(data.queries), dtype=np.str_),
                document_vectors=documents,
                query_vectors=queries,
            )
            self.assertTrue(_load_cached_embeddings(
                data, cache_dir=cache_dir, execution_manifest=manifest,
            ))
            np.testing.assert_array_equal(data.document_vectors, documents)

            np.savez_compressed(
                path,
                cache_key=np.asarray(key),
                execution_manifest_json=np.asarray("{}"),
                document_ids=np.asarray(data.document_ids, dtype=np.str_),
                query_ids=np.asarray(sorted(data.queries), dtype=np.str_),
                document_vectors=documents,
                query_vectors=queries,
            )
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                _load_cached_embeddings(data, cache_dir=cache_dir, execution_manifest=manifest)

    def test_embed_dataset_rejects_a_different_max_length(self):
        data = _dataset()
        fake_embedder = SimpleNamespace(max_length=128)
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "max_length differs"):
                embed_dataset(
                    data, fake_embedder, cache_dir=Path(temporary),
                    max_length=64, shard_size=8,
                )

    def test_embed_dataset_rejects_a_manifest_from_another_model_snapshot(self):
        data = _dataset()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first_model = root / "snapshot-a"
            second_model = root / "snapshot-b"
            first_model.mkdir()
            second_model.mkdir()
            for path, weight in ((first_model, b"weights-a"), (second_model, b"weights-b")):
                (path / "config.json").write_text('{"hidden_size":3}', encoding="utf-8")
                (path / "model.safetensors").write_bytes(weight)
            stale_manifest = build_embedding_execution_manifest(
                data,
                model_path=first_model,
                tokenizer=_Tokenizer(),
                device="cpu",
                batch_size=4,
                max_length=64,
                shard_size=8,
            )
            live_embedder = SimpleNamespace(
                model_path=str(second_model), tokenizer=_Tokenizer(),
                device=torch.device("cpu"), batch_size=4, max_length=64, width=3,
            )
            with self.assertRaisesRegex(ValueError, "live model/tokenizer/runtime"):
                embed_dataset(
                    data, live_embedder, cache_dir=root / "cache",
                    max_length=64, shard_size=8, execution_manifest=stale_manifest,
                )

    def test_embed_dataset_writes_and_reuses_only_the_v2_namespace(self):
        class FakeEmbedder:
            batch_size = 2
            max_length = 64
            width = 3
            device = torch.device("cpu")
            tokenizer = _Tokenizer()
            token_positions_processed = 0

            def __init__(self, model_path):
                self.model_path = str(model_path)
                self.calls = 0

            def encode(self, texts, *, query):
                self.calls += 1
                self.token_positions_processed += len(texts) * 3
                return np.tile(np.asarray([[1.0, 2.0, 3.0]], dtype=np.float32), (len(texts), 1))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_path = root / "snapshot"
            model_path.mkdir()
            (model_path / "model.safetensors").write_bytes(b"fixture weights")
            (model_path / "config.json").write_text('{"hidden_size":3}', encoding="utf-8")
            cache_dir = root / "cache"
            first_embedder = FakeEmbedder(model_path)
            first = embed_dataset(
                _dataset(), first_embedder, cache_dir=cache_dir,
                max_length=64, shard_size=1, pause_seconds=0,
            )
            self.assertEqual(first["cache_format"], "v2")
            self.assertIn("-v2-", Path(first["cache"]).name)
            self.assertEqual(first_embedder.calls, 4)

            second_embedder = FakeEmbedder(model_path)
            second = embed_dataset(
                _dataset(), second_embedder, cache_dir=cache_dir,
                max_length=64, shard_size=1, pause_seconds=20,
            )
            self.assertTrue(second["reused"])
            self.assertEqual(first["cache_key"], second["cache_key"])
            self.assertEqual(second_embedder.calls, 0)


if __name__ == "__main__":
    unittest.main()
