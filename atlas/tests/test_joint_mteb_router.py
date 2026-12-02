"""Source pointer checks for the joint MTEB router harness."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from atlas.benchmarks.joint_mteb_router import (
    Query,
    VerifiedSourceOpen,
    _stratified_bootstrap_delta,
    _read_jsonl,
    _sha256,
    _spherical_kmeans,
)


class VerifiedSourceOpenTests(unittest.TestCase):
    def test_pointer_reads_and_verifies_exact_jsonl_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            path.write_bytes(b'{"_id":"a","text":"one"}\n{"_id":"b"}\n')
            record, line, offset, byte_length = _read_jsonl(path)[0]
            self.assertEqual(record["_id"], "a")
            pointers = {
                "arguana/a": (
                    "arguana",
                    offset,
                    byte_length,
                    hashlib.sha256(line).hexdigest(),
                )
            }
            with VerifiedSourceOpen(
                {"arguana": path},
                {"arguana": _sha256(path)},
                pointers,
            ) as source:
                self.assertEqual(source.open("arguana/a"), line)
                source.verify_source_heads()

    def test_changed_pinned_generation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            path.write_bytes(b'{"_id":"a","text":"one"}\n')
            expected_hash = _sha256(path)
            path.write_bytes(b'{"_id":"a","text":"changed"}\n')
            with self.assertRaisesRegex(ValueError, "generation changed"):
                with VerifiedSourceOpen(
                    {"arguana": path},
                    {"arguana": expected_hash},
                    {},
                ):
                    pass

    def test_changed_record_is_rejected_even_under_open_handle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.jsonl"
            line = b'{"_id":"a","text":"one"}'
            path.write_bytes(line + b"\n")
            _, observed, offset, byte_length = _read_jsonl(path)[0]
            pointers = {
                "arguana/a": (
                    "arguana",
                    offset,
                    byte_length,
                    hashlib.sha256(observed).hexdigest(),
                )
            }
            with VerifiedSourceOpen(
                {"arguana": path},
                {"arguana": _sha256(path)},
                pointers,
            ) as source:
                with path.open("r+b") as writer:
                    writer.seek(offset)
                    writer.write(b'{"_id":"a","text":"two"}')
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    source.open("arguana/a")


class SphericalKMeansTests(unittest.TestCase):
    def test_layout_is_deterministic_and_has_no_empty_output_clusters(self) -> None:
        vectors = np.asarray(
            [[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0], [-0.9, -0.1], [0.0, 1.0]],
            dtype=np.float32,
        )
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        first_assign, first_centers = _spherical_kmeans(vectors, 3, seed=9)
        second_assign, second_centers = _spherical_kmeans(vectors, 3, seed=9)
        np.testing.assert_array_equal(first_assign, second_assign)
        np.testing.assert_array_equal(first_centers, second_centers)
        self.assertEqual(set(first_assign.tolist()), set(range(first_centers.shape[0])))
        self.assertTrue(np.allclose(np.linalg.norm(first_centers, axis=1), 1.0))

    def test_stratified_paired_bootstrap_recovers_constant_delta(self) -> None:
        queries = [
            Query("a/1", "a", np.ones(2), {0: 1.0}),
            Query("a/2", "a", np.ones(2), {0: 1.0}),
            Query("b/1", "b", np.ones(2), {0: 1.0}),
        ]
        result = _stratified_bootstrap_delta(
            np.asarray([0.2, 0.4, 0.7]),
            np.asarray([0.1, 0.3, 0.6]),
            queries,
            seed=17,
            replicates=50,
        )
        self.assertAlmostEqual(result["mean_delta"], 0.1)
        for bound in result["stratified_bootstrap_95pct_ci"]:
            self.assertAlmostEqual(bound, 0.1)


if __name__ == "__main__":
    unittest.main()
