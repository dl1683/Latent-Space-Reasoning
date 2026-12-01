from __future__ import annotations

import unittest

from experiments.joint_corpus_v1.random_projection_sensitivity import _seed_distribution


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


if __name__ == "__main__":
    unittest.main()
