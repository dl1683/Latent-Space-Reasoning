from __future__ import annotations

import unittest

import numpy as np

from experiments.joint_corpus_v1.random_projection_sensitivity import (
    _seed_distribution,
    _summarize_collection,
)


class RandomProjectionSensitivityTests(unittest.TestCase):
    def test_seed_range_summary_is_not_mislabeled_as_a_confidence_interval(self) -> None:
        result = _seed_distribution([0.1, 0.2, 0.3], pca_reference=0.2)
        self.assertAlmostEqual(result["mean"], 0.2)
        self.assertAlmostEqual(result["population_std"], (2 / 300) ** 0.5)
        self.assertAlmostEqual(result["median"], 0.2)
        self.assertAlmostEqual(result["p05_p95_seed_range"][0], 0.11)
        self.assertAlmostEqual(result["p05_p95_seed_range"][1], 0.29)
        self.assertEqual(result["random_seeds_at_least_pca"], 2)
        self.assertAlmostEqual(result["observed_random_seed_fraction_at_least_pca"], 2 / 3)

    def test_collection_metrics_mark_zero_support_as_undefined(self) -> None:
        row = {
            "candidate_hits": np.asarray([5, 10]),
            "gold_total": np.asarray([2, 1]),
            "gold_hits": np.asarray([1, 1]),
            "dense_gold_hits": np.asarray([2, 1]),
            "zero_total": np.asarray([0, 0]),
            "zero_hits": np.asarray([0, 0]),
            "dense_zero_hits": np.asarray([0, 0]),
        }
        result = _summarize_collection(row)
        self.assertAlmostEqual(result["dense_top10_candidate_recall_at_100"], 0.75)
        self.assertAlmostEqual(result["gold_micro_recall_at_100"], 2 / 3)
        self.assertIsNone(result["zero_overlap_gold_recall_at_100"])


if __name__ == "__main__":
    unittest.main()
