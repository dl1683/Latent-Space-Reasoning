"""Scale-sensitive and code-linkage checks for the cache verifier."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from experiments.joint_corpus_v1.verify_document_cache import (
    _atlas_code_parity_vectors,
    _validate_orientation_binding,
    _vector_parity_metrics,
)
from experiments.joint_corpus_v1.harness_loop import PinnedCorpusSources


class _Projection:
    input_width = 4
    rank = 2

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        return values[:, :2] * 0.5


class _Atlas:
    records = ({"chunk_id": "a"}, {"chunk_id": "b"}, {"chunk_id": "c"})
    model = _Projection()

    def __init__(self, vectors: np.ndarray) -> None:
        projected = torch.as_tensor(vectors[:, :2] * 0.5, dtype=torch.float32)
        self.codes = projected.to(torch.float16)


class DocumentCacheVerifierTests(unittest.TestCase):
    @staticmethod
    def _source_fixture(duplicate: bool = False):
        chunk = SimpleNamespace(
            source_id="c1", chunk_id="c1", revision="rev1", start_char=0,
            end_char=None, source_uri=None, text="pinned body",
        )
        dataset = SimpleNamespace(
            name="demo", revision="rev1", source_files={"source.jsonl": "a" * 64},
            chunks=[chunk, chunk] if duplicate else [chunk],
        )
        manifests = {"demo": {"revision": "rev1", "files_sha256": dataset.source_files}}
        record = {
            "chunk_id": "demo:c1", "source_id": "demo:c1", "collection": "demo",
            "source_uri": None, "revision": "rev1", "start_char": 0, "end_char": None,
        }
        return dataset, manifests, record

    def test_source_roster_validation_rejects_duplicate_dataset_locators(self) -> None:
        dataset, manifests, record = self._source_fixture(duplicate=True)
        with self.assertRaisesRegex(ValueError, "duplicate full-source row"):
            PinnedCorpusSources.from_datasets([dataset], manifests, [record])

    def test_source_roster_validation_rejects_missing_atlas_rows(self) -> None:
        dataset, manifests, _ = self._source_fixture()
        with self.assertRaisesRegex(ValueError, "missing indexed locator"):
            PinnedCorpusSources.from_datasets([dataset], manifests, [])

    def test_matching_unit_vectors_pass_all_scale_sensitive_checks(self) -> None:
        vectors = np.eye(4, dtype=np.float32)[:2]
        metrics = _vector_parity_metrics(vectors, vectors.copy())
        self.assertEqual(metrics["failed_rows"], 0)
        self.assertEqual(metrics["minimum_cosine"], 1.0)
        self.assertEqual(metrics["maximum_row_l2_error"], 0.0)

    def test_same_direction_mis_scaled_vector_fails(self) -> None:
        cached = np.asarray([[100.0, 0.0]], dtype=np.float32)
        encoded = np.asarray([[1.0, 0.0]], dtype=np.float32)
        metrics = _vector_parity_metrics(cached, encoded)
        self.assertEqual(metrics["minimum_cosine"], 1.0)
        self.assertEqual(metrics["rows_outside_norm_tolerance"], 1)
        self.assertEqual(metrics["failed_rows"], 1)

    def test_small_norm_preserving_component_error_is_bounded(self) -> None:
        angle = 0.02
        cached = np.asarray([[1.0, 0.0]], dtype=np.float32)
        encoded = np.asarray([[np.cos(angle), np.sin(angle)]], dtype=np.float32)
        metrics = _vector_parity_metrics(cached, encoded)
        self.assertEqual(metrics["rows_above_component_error_bound"], 1)
        self.assertEqual(metrics["failed_rows"], 1)

    def test_non_finite_cached_vector_fails_closed(self) -> None:
        cached = np.asarray([[np.nan, 0.0]], dtype=np.float32)
        encoded = np.asarray([[1.0, 0.0]], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "must be finite"):
            _vector_parity_metrics(cached, encoded)

    def test_cached_rows_reproduce_exact_persisted_fp16_codes(self) -> None:
        vectors = np.asarray(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float32
        )
        atlas = _Atlas(vectors)
        result = _atlas_code_parity_vectors(
            atlas, vectors, device=torch.device("cpu"), batch_rows=2
        )
        self.assertEqual(result["rows_checked"], 3)
        self.assertEqual(result["rows_with_any_fp16_code_delta"], 0)
        self.assertEqual(result["status"], "passed")

    def test_changed_cached_row_breaks_atlas_code_parity(self) -> None:
        vectors = np.asarray(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float32
        )
        atlas = _Atlas(vectors)
        atlas.codes[1, 0] += 0.125
        result = _atlas_code_parity_vectors(
            atlas, vectors, device=torch.device("cpu"), batch_rows=2
        )
        self.assertEqual(result["rows_over_one_fp16_ulp"], 1)
        self.assertEqual(result["status"], "failed")

    def test_one_fp16_ulp_rounding_boundary_is_tolerated(self) -> None:
        vectors = np.asarray(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float32
        )
        atlas = _Atlas(vectors)
        next_code = np.nextafter(atlas.codes[1, 0].numpy(), np.float16(np.inf))
        atlas.codes[1, 0] = torch.tensor(next_code, dtype=torch.float16)
        result = _atlas_code_parity_vectors(
            atlas, vectors, device=torch.device("cpu"), batch_rows=2
        )
        self.assertEqual(result["rows_with_any_fp16_code_delta"], 1)
        self.assertEqual(result["rows_over_one_fp16_ulp"], 0)
        self.assertEqual(result["status"], "passed")

    def test_two_fp16_steps_down_at_one_are_not_mistaken_for_one_ulp(self) -> None:
        vectors = np.asarray(
            [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0]], dtype=np.float32
        )
        atlas = _Atlas(vectors)
        one_step_down = np.nextafter(np.float16(1.0), np.float16(-np.inf))
        two_steps_down = np.nextafter(one_step_down, np.float16(-np.inf))
        atlas.codes[0, 0] = torch.tensor(two_steps_down, dtype=torch.float16)
        result = _atlas_code_parity_vectors(
            atlas, vectors, device=torch.device("cpu"), batch_rows=2
        )
        self.assertEqual(result["rows_over_one_fp16_ulp"], 1)
        self.assertEqual(result["status"], "failed")

    def test_orientation_receipt_must_pin_cache_atlas_and_encoder(self) -> None:
        atlas = SimpleNamespace(metadata={"generation_id": "gen-1"})
        receipt = {"dataset": {"sha256": "cache-digest"}}
        orientation = {
            "atlas_generation_id": "gen-1",
            "atlas_manifest_sha256": "manifest-digest",
            "document_vector_caches": receipt,
            "query_encoder": {"model_fingerprint_sha256": "model-digest"},
        }
        result = _validate_orientation_binding(
            orientation,
            atlas=atlas,
            atlas_manifest_sha256="manifest-digest",
            cache_receipt=receipt,
            model_fingerprint="model-digest",
        )
        self.assertEqual(result["status"], "matched")
        orientation["document_vector_caches"] = {"dataset": {"sha256": "changed"}}
        with self.assertRaisesRegex(ValueError, "scored orientation receipt"):
            _validate_orientation_binding(
                orientation,
                atlas=atlas,
                atlas_manifest_sha256="manifest-digest",
                cache_receipt=receipt,
                model_fingerprint="model-digest",
            )

    def test_legacy_cache_receipt_can_add_explicit_unknown_builder_marker(self) -> None:
        atlas = SimpleNamespace(metadata={"generation_id": "gen-1"})
        legacy_fields = {
            "dataset_revision": "rev-1",
            "model_snapshot": "model-1",
            "cache_key": "legacy-key",
            "cache_sha256": "cache-sha",
            "dataset_file_count": 3,
        }
        orientation = {
            "atlas_generation_id": "gen-1",
            "atlas_manifest_sha256": "manifest-digest",
            "document_vector_caches": {"demo": legacy_fields},
            "query_encoder": {"model_fingerprint_sha256": "model-digest"},
        }
        current_receipt = {"demo": {
            **legacy_fields,
            "cache_format": "legacy-v1",
            "builder_batch_size": None,
        }}
        result = _validate_orientation_binding(
            orientation,
            atlas=atlas,
            atlas_manifest_sha256="manifest-digest",
            cache_receipt=current_receipt,
            model_fingerprint="model-digest",
        )
        self.assertTrue(result["legacy_cache_receipt_normalized"])
        self.assertTrue(result["checks"]["document_vector_cache_receipts"])
        current_receipt["demo"]["cache_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "scored orientation receipt"):
            _validate_orientation_binding(
                orientation,
                atlas=atlas,
                atlas_manifest_sha256="manifest-digest",
                cache_receipt=current_receipt,
                model_fingerprint="model-digest",
            )


if __name__ == "__main__":
    unittest.main()
