from __future__ import annotations

import unittest

import numpy as np

from experiments.joint_corpus_v1.rank_sweep_bootstrap import (
    _bootstrap,
    _mean_collection_micro_qrel,
    _point_metrics,
)


def _row(
    *,
    candidate: list[int],
    gold_total: list[int],
    gold_hits: list[int],
    zero_total: list[int],
    zero_hits: list[int],
    dense_gold_hits: list[int],
    dense_zero_hits: list[int],
) -> dict[str, np.ndarray]:
    return {
        "candidate_hits": np.asarray(candidate, dtype=np.int32),
        "gold_total": np.asarray(gold_total, dtype=np.int32),
        "gold_hits": np.asarray(gold_hits, dtype=np.int32),
        "zero_total": np.asarray(zero_total, dtype=np.int32),
        "zero_hits": np.asarray(zero_hits, dtype=np.int32),
        "dense_gold_hits": np.asarray(dense_gold_hits, dtype=np.int32),
        "dense_zero_hits": np.asarray(dense_zero_hits, dtype=np.int32),
    }


class RankSweepBootstrapTests(unittest.TestCase):
    def test_point_metrics_pool_positive_rows_instead_of_averaging_queries(self) -> None:
        first = _row(
            candidate=[5, 10], gold_total=[10, 1], gold_hits=[5, 1],
            zero_total=[8, 0], zero_hits=[4, 0], dense_gold_hits=[6, 1],
            dense_zero_hits=[5, 0],
        )
        second = _row(
            candidate=[0], gold_total=[1], gold_hits=[0], zero_total=[2],
            zero_hits=[0], dense_gold_hits=[1], dense_zero_hits=[1],
        )
        result = _point_metrics({"pca": {"a": first, "b": second}})
        self.assertEqual(result["query_count"], 3)
        self.assertAlmostEqual(result["pca"]["gold_micro_recall_at_100"], 6 / 12)
        self.assertAlmostEqual(result["pca"]["zero_overlap_gold_recall_at_100"], 4 / 10)

    def test_mean_collection_micro_qrel_gives_each_collection_equal_weight(self) -> None:
        first = _row(
            candidate=[0], gold_total=[10], gold_hits=[6], zero_total=[0], zero_hits=[0],
            dense_gold_hits=[7], dense_zero_hits=[0],
        )
        second = _row(
            candidate=[0], gold_total=[1], gold_hits=[0], zero_total=[0], zero_hits=[0],
            dense_gold_hits=[1], dense_zero_hits=[0],
        )
        result = _mean_collection_micro_qrel({"large": first, "small": second})
        self.assertAlmostEqual(result, ((6 / 10) + 0) / 2)
        self.assertNotAlmostEqual(result, 6 / 11)

    def test_shared_draws_make_identical_paired_arms_have_zero_delta(self) -> None:
        rows = {
            "scifact": _row(
                candidate=[2, 7, 10], gold_total=[2, 3, 1], gold_hits=[1, 2, 1],
                zero_total=[1, 2, 0], zero_hits=[1, 1, 0], dense_gold_hits=[1, 2, 0],
                dense_zero_hits=[0, 1, 0],
            ),
            "nano_hotpotqa": _row(
                candidate=[4, 9], gold_total=[4, 2], gold_hits=[1, 2],
                zero_total=[2, 1], zero_hits=[0, 1], dense_gold_hits=[2, 2],
                dense_zero_hits=[1, 1],
            ),
        }
        result = _bootstrap(
            {32: {"pca": rows, "random_orthogonal": rows}},
            replicates=2_000,
            seed=44,
            chunk_size=137,
        )
        np.testing.assert_array_equal(result["rank32.pca_minus_random.gold"], 0)
        np.testing.assert_array_equal(result["rank32.pca_minus_random.zero"], 0)
        np.testing.assert_array_equal(
            result["rank32.mean_collection_micro_qrel.pca_minus_random"], 0
        )
        np.testing.assert_array_equal(result["rank32.pca.candidate"], result["rank32.random_orthogonal.candidate"])

        repeat = _bootstrap(
            {32: {"pca": rows, "random_orthogonal": rows}},
            replicates=2_000,
            seed=44,
            chunk_size=137,
        )
        for key in result:
            np.testing.assert_array_equal(result[key], repeat[key])


if __name__ == "__main__":
    unittest.main()
