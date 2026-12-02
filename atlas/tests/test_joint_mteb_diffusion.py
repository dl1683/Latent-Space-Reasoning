"""Small deterministic checks for the joint-corpus diffusion controls."""

from __future__ import annotations

import unittest

import numpy as np

from atlas.benchmarks.joint_mteb_diffusion import (
    BM25Index,
    _build_knn_graph,
    _deterministic_topk,
    _rrf,
)


class DeterministicTopKTests(unittest.TestCase):
    def test_cutoff_ties_choose_lower_ids(self) -> None:
        values = np.asarray([0.3, 0.8, 0.8, 0.2, 0.8], dtype=np.float32)
        np.testing.assert_array_equal(_deterministic_topk(values, 2), [1, 2])


class KNNGraphTests(unittest.TestCase):
    def test_exact_degree_positive_weights_no_self_edges_and_stable_ties(self) -> None:
        vectors = np.asarray(
            [[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [-1, 0, 0]],
            dtype=np.float32,
        )
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        domains = np.asarray(["a", "a", "b", "b"])
        first, receipt = _build_knn_graph(vectors, domains, degree=2, block_rows=2)
        second, _ = _build_knn_graph(vectors, domains, degree=2, block_rows=3)
        self.assertEqual(receipt["edges"], 8)
        self.assertEqual(receipt["degree_max"], 2)
        self.assertEqual(first, second)
        for source, row in first.items():
            self.assertNotIn(source, row)
            self.assertEqual(len(row), 2)
            self.assertTrue(all(weight > 0 for weight in row.values()))


class RetrievalControlTests(unittest.TestCase):
    def test_bm25_and_feedback_terms_are_query_blind_index_operations(self) -> None:
        index = BM25Index.build(
            ["neural latent corpus index", "latent world memory", "dense corpus retrieval"]
        )
        base, touched = index.score(["latent", "corpus"])
        expanded, _ = index.score(["latent", "corpus"], extra_terms=["memory"])
        self.assertGreater(touched, 0)
        self.assertGreater(base[1], 0.0)
        self.assertGreater(expanded[1], base[1])
        self.assertEqual(np.argmax(expanded), 1)

    def test_rrf_is_rank_fusion_and_breaks_ties_by_document_id(self) -> None:
        order, scores = _rrf(([4, 1], [1, 4]))
        self.assertEqual(order[:2], [1, 4])
        self.assertEqual(scores[4], scores[1])


if __name__ == "__main__":
    unittest.main()
