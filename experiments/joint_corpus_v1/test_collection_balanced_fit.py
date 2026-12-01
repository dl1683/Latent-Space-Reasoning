from __future__ import annotations

import unittest

import numpy as np
import torch

from experiments.joint_corpus_v1.atlas import LowRankCorpusMap
from experiments.joint_corpus_v1.collection_balanced_fit import (
    fit_equal_collection_pca,
    paired_query_bootstrap,
)


class CollectionBalancedFitTests(unittest.TestCase):
    def test_equal_collection_covariance_can_reverse_pooled_principal_axis(self) -> None:
        small = np.asarray([[-10.0, 0.0], [10.0, 0.0]], dtype=np.float32)
        large = np.zeros((10, 2), dtype=np.float32)
        large[0, 1] = np.sqrt(250.0)
        large[1, 1] = -np.sqrt(250.0)

        balanced, receipt = fit_equal_collection_pca(
            {"small": small, "large": large}, rank=1
        )
        pooled = LowRankCorpusMap(input_width=2, rank=1)
        pooled.fit(torch.as_tensor(np.concatenate([small, large], axis=0)))

        balanced_axis = int(balanced.components[0].abs().argmax().item())
        pooled_axis = int(pooled.components[0].abs().argmax().item())
        self.assertEqual(balanced_axis, 0)
        self.assertEqual(pooled_axis, 1)
        self.assertEqual(receipt["collection_weights"], {"large": 0.5, "small": 0.5})
        self.assertEqual(receipt["collection_rows"], {"large": 10, "small": 2})
        torch.testing.assert_close(balanced.mean, torch.tensor([0.0, 0.0]))

    def test_equal_collection_fit_rejects_incompatible_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two"):
            fit_equal_collection_pca({"one": np.ones((3, 2), dtype=np.float32)}, rank=1)
        with self.assertRaisesRegex(ValueError, "widths differ"):
            fit_equal_collection_pca(
                {"a": np.ones((3, 2), dtype=np.float32), "b": np.ones((3, 3), dtype=np.float32)},
                rank=1,
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            fit_equal_collection_pca(
                {
                    "a": np.asarray([[np.nan, 0.0]], dtype=np.float32),
                    "b": np.zeros((2, 2), dtype=np.float32),
                },
                rank=1,
            )

    def test_paired_bootstrap_is_zero_for_identical_fit_arms(self) -> None:
        stats = {}
        for collection_index, name in enumerate(("scifact", "nfcorpus", "nano_hotpotqa", "arguana")):
            totals = np.asarray([1, 2, 1, 1], dtype=np.int64)
            hits = np.asarray([0, 1, 0, 1], dtype=np.int64)
            retention = np.asarray([0.2, 0.4, 0.6, 0.8], dtype=np.float64) + collection_index * 0.01
            stats[name] = {
                "gold_total": totals,
                "gold_pooled": hits,
                "gold_balanced": hits.copy(),
                "gold_dense": totals.copy(),
                "candidate_retention_pooled": retention,
                "candidate_retention_balanced": retention.copy(),
            }
        result = paired_query_bootstrap(
            {128: stats}, replicates=31, seed=7, chunk_size=8
        )
        for interval in result["ranks"]["128"]["balanced_minus_pooled"].values():
            self.assertEqual(interval["estimate"], 0.0)
            self.assertEqual(interval["ci95_percentile"], [0.0, 0.0])

    def test_paired_bootstrap_rejects_undefined_zero_support_query_strata(self) -> None:
        stats = {}
        for name in ("scifact", "nfcorpus", "nano_hotpotqa", "arguana"):
            stats[name] = {
                "gold_total": np.asarray([1, 0]),
                "gold_pooled": np.asarray([1, 0]),
                "gold_balanced": np.asarray([1, 0]),
                "gold_dense": np.asarray([1, 0]),
                "candidate_retention_pooled": np.asarray([1.0, 1.0]),
                "candidate_retention_balanced": np.asarray([1.0, 1.0]),
            }
        with self.assertRaisesRegex(ValueError, "no positive qrel support"):
            paired_query_bootstrap({128: stats}, replicates=31, seed=7)

    def test_collection_mean_keeps_each_fixed_collection_at_equal_weight(self) -> None:
        stats = {}
        for name, hits, total in zip(
            ("scifact", "nfcorpus", "nano_hotpotqa", "arguana"),
            (np.asarray([1]), np.asarray([0]), np.asarray([1]), np.asarray([0])),
            (np.asarray([1]), np.asarray([100]), np.asarray([1]), np.asarray([100])),
            strict=True,
        ):
            stats[name] = {
                "gold_total": total,
                "gold_pooled": hits,
                "gold_balanced": hits,
                "gold_dense": hits,
                "candidate_retention_pooled": np.asarray([0.0]),
                "candidate_retention_balanced": np.asarray([0.0]),
            }
        from experiments.joint_corpus_v1.collection_balanced_fit import _summarize_arm

        summary = _summarize_arm(stats, arm="pooled_pca")
        self.assertAlmostEqual(summary["pooled_gold_micro_recall_at_100"], 2 / 202)
        self.assertAlmostEqual(summary["mean_collection_micro_qrel_recall_at_100"], 0.5)


if __name__ == "__main__":
    unittest.main()
