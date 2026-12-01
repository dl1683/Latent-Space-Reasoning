from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
import torch
import torch

from experiments.joint_corpus_v1.orientation_screen import (
    _encode_cached,
    _map_view,
    _new_arm_state,
    _select_search_reference,
    _validate_embedding_space,
)


class OrientationScreenTests(unittest.TestCase):
    def test_comparison_arms_have_disjoint_mutable_state(self):
        search = _new_arm_state("search_only")
        atlas = _new_arm_state("atlas_then_search")
        search["seen_sources"].add("collection:source-1")
        search["opened_source_ids"].append("collection:source-1")
        search["opened_text_by_source"]["collection:source-1"] = "only search opened this"

        self.assertEqual(atlas["seen_sources"], set())
        self.assertEqual(atlas["opened_source_ids"], [])
        self.assertEqual(atlas["opened_text_by_source"], {})
        self.assertIsNot(search["seen_sources"], atlas["seen_sources"])
        self.assertIsNot(search["opened_source_ids"], atlas["opened_source_ids"])
        self.assertIsNot(search["opened_text_by_source"], atlas["opened_text_by_source"])

    def test_embedding_space_guard_rejects_a_different_snapshot(self):
        fields = {
            "model": "Qwen/Qwen3-Embedding-0.6B",
            "snapshot": "fixture-snapshot",
            "model_config_sha256": "config-hash",
            "tokenizer_fingerprint": "tokenizer-hash",
            "query_instruction": "query:{text}",
            "max_length": 384,
            "width": 1024,
        }
        self.assertEqual(
            _validate_embedding_space(
                {"embedding_space": fields},
                snapshot="fixture-snapshot",
                model_config_sha256="config-hash",
                tokenizer_fingerprint="tokenizer-hash",
                query_instruction="query:{text}",
                max_length=384,
                width=1024,
            )["status"],
            "matched",
        )
        with self.assertRaisesRegex(ValueError, "differs from the pinned atlas"):
            _validate_embedding_space(
                {"embedding_space": fields},
                snapshot="different-snapshot",
                model_config_sha256="config-hash",
                tokenizer_fingerprint="tokenizer-hash",
                query_instruction="query:{text}",
                max_length=384,
                width=1024,
            )

    def test_query_vector_cache_resumes_from_completed_chunks(self):
        class FakeEmbedder:
            model_path = Path("fixture-snapshot")
            max_length = 128
            width = 2
            batch_size = 4
            device = torch.device("cpu")
            tokenizer = object()

            def __init__(self, *, fail_on_second_call=False):
                self.calls = 0
                self.fail_on_second_call = fail_on_second_call

            @staticmethod
            def query_text(text):
                return f"query:{text}"

            def encode(self, batch, *, query):
                self.calls += 1
                if self.fail_on_second_call and self.calls == 2:
                    raise RuntimeError("simulate process interruption after one saved block")
                values = np.asarray([int(text) for text in batch], dtype=np.float32)
                return np.column_stack((values, values + 1.0)).astype(np.float32)

        texts = [str(index) for index in range(513)]
        with tempfile.TemporaryDirectory() as temporary, patch(
            "experiments.joint_corpus_v1.orientation_screen.fingerprint_tokenizer",
            return_value="fixture-tokenizer",
        ):
            cache_root = Path(temporary)
            first_embedder = FakeEmbedder(fail_on_second_call=True)
            with self.assertRaisesRegex(RuntimeError, "simulate process interruption"):
                _encode_cached(texts, first_embedder, cache_root, "test", "fixture-model")
            self.assertEqual(first_embedder.calls, 2)

            resumed_embedder = FakeEmbedder()
            actual = _encode_cached(texts, resumed_embedder, cache_root, "test", "fixture-model")
            expected_values = np.arange(513, dtype=np.float32)
            expected = np.column_stack((expected_values, expected_values + 1.0))
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(resumed_embedder.calls, 1)

            aggregate = next(cache_root.glob("test-*.npy"))
            corrupted_aggregate = np.load(aggregate, allow_pickle=False)
            corrupted_aggregate[0, 0] = 123.0
            np.save(aggregate, corrupted_aggregate, allow_pickle=False)
            repaired_from_parts = _encode_cached(
                texts, resumed_embedder, cache_root, "test", "fixture-model",
            )
            np.testing.assert_array_equal(repaired_from_parts, expected)
            self.assertEqual(resumed_embedder.calls, 1)

            aggregate.unlink()
            aggregate.with_suffix(".json").unlink()
            chunk_dir = next(cache_root.glob("test-*.chunks"))
            damaged_part_path = chunk_dir / "block-00000.npy"
            damaged_part = np.load(damaged_part_path, allow_pickle=False)
            damaged_part[0, 0] = np.nan
            np.save(damaged_part_path, damaged_part, allow_pickle=False)
            repair_embedder = FakeEmbedder()
            repaired_from_chunks = _encode_cached(
                texts, repair_embedder, cache_root, "test", "fixture-model",
            )
            np.testing.assert_array_equal(repaired_from_chunks, expected)
            self.assertTrue(np.isfinite(repaired_from_chunks).all())
            self.assertEqual(repair_embedder.calls, 1)

            different_batch = FakeEmbedder()
            different_batch.batch_size = 5
            _encode_cached(texts, different_batch, cache_root, "test", "fixture-model")
            self.assertEqual(different_batch.calls, 2)
            self.assertEqual(len(list(cache_root.glob("test-*.npy"))), 2)

    def test_unread_map_representatives_are_not_reserved(self):
        references = {
            slot: [
                {
                    "collection": "fixture",
                    "chunk_id": f"chunk-{source_id}",
                    "source_id": source_id,
                }
                for source_id in candidates
            ]
            for slot, candidates in {
                0: ("source-1", "source-4"),
                1: ("source-2", "source-5"),
                2: ("source-3", "source-6"),
            }.items()
        }
        records = [
            {
                "collection": "fixture",
                "chunk_id": f"chunk-source-{index}",
                "source_id": f"source-{index}",
            }
            for index in range(1, 7)
        ]
        atlas = SimpleNamespace(
            metadata={
                "source_count": 6,
                "collection_counts": {"fixture": 6},
                "model": {"rank": 2},
                "slot_count": 3,
                "generation_id": "fixture-generation",
            },
            assignments=torch.tensor([0, 1, 2, 0, 1, 2]),
            records=records,
        )
        sources = SimpleNamespace(
            snapshot_sha256="fixture-snapshot",
            locators={
                ("fixture", f"chunk-source-{index}"): {"span_sha256": f"sha-{index}"}
                for index in range(1, 7)
            }
        )
        selected_seed_sources: set[str] = set()

        first, first_refs, _ = _map_view(
            atlas,
            "question",
            [0, 1, 2],
            [0.9, 0.8, 0.7],
            sources,
            references,
            selected_seed_sources,
            task_id="fixture/q1",
            view_id="v1",
            relation="rewrite",
            parent_view_id=None,
            scan_round=0,
            token_count=lambda text: len(text.split()),
        )
        self.assertEqual([item["source_id"] for item in first_refs], ["source-1", "source-2", "source-3"])
        # The harness opens only the first area representative in this view.
        selected_seed_sources.add(first_refs[0]["source_id"])

        second, second_refs, _ = _map_view(
            atlas,
            "question rewrite",
            [0, 1, 2],
            [0.9, 0.8, 0.7],
            sources,
            references,
            selected_seed_sources,
            task_id="fixture/q1",
            view_id="v2",
            relation="disambiguation",
            parent_view_id="v1",
            scan_round=1,
            token_count=lambda text: len(text.split()),
        )
        second_sources = [item["source_id"] for item in second_refs]
        self.assertNotIn("source-1", second_sources)
        self.assertIn("source-2", second_sources)
        self.assertIn("source-3", second_sources)
        self.assertEqual(first["source_reference_count"], 3)
        self.assertEqual(second["source_reference_count"], 3)

    def test_search_seed_must_be_in_returned_result_handles(self):
        records = [{"source_id": f"source-{index}"} for index in range(13)]
        order = list(range(13))
        all_visible_seen = {f"source-{index}" for index in range(12)}
        self.assertIsNone(_select_search_reference(order, records, all_visible_seen))

        visible_unseen = {f"source-{index}" for index in range(12) if index != 7}
        selected = _select_search_reference(order, records, visible_unseen)
        self.assertEqual(selected, records[7])


if __name__ == "__main__":
    unittest.main()
