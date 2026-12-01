from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from experiments.joint_corpus_v1.query_augmented_fit import (
    _training_query_pool,
    fit_document_query_mixture_pca,
)
from experiments.joint_corpus_v1.rank_sweep_bootstrap import FIT_COLLECTIONS


class QueryAugmentedFitTests(unittest.TestCase):
    def test_query_covariance_can_enter_the_retained_subspace(self) -> None:
        documents = np.asarray([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        train_queries = np.asarray([[0.0, -5.0], [0.0, 5.0]], dtype=np.float32)

        low_mass, low_receipt = fit_document_query_mixture_pca(
            documents, train_queries, rank=1, query_mass=0.01
        )
        higher_mass, higher_receipt = fit_document_query_mixture_pca(
            documents, train_queries, rank=1, query_mass=0.10
        )

        self.assertEqual(int(low_mass.components[0].abs().argmax().item()), 0)
        self.assertEqual(int(higher_mass.components[0].abs().argmax().item()), 1)
        self.assertEqual(low_receipt["document_mass"], 0.99)
        self.assertEqual(low_receipt["training_query_rows"], 2)
        self.assertEqual(higher_receipt["query_mass"], 0.10)
        self.assertNotEqual(low_receipt["components_sha256"], higher_receipt["components_sha256"])

    def test_query_mass_mixture_mean_includes_between_view_shift(self) -> None:
        documents = np.asarray([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
        train_queries = np.asarray([[10.0, 0.0], [10.0, 0.0]], dtype=np.float32)
        model, _ = fit_document_query_mixture_pca(
            documents, train_queries, rank=1, query_mass=0.25
        )
        torch.testing.assert_close(model.mean, torch.tensor([2.5, 0.0]))

    def test_pooled_and_equal_query_collection_weights_are_distinct(self) -> None:
        documents = np.zeros((2, 2), dtype=np.float32)
        large_group = np.tile(
            np.asarray([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32), (50, 1)
        )
        query_groups = {
            "large": large_group,
            "small": np.asarray([[0.0, 6.0]], dtype=np.float32),
        }

        pooled, pooled_receipt = fit_document_query_mixture_pca(
            documents, query_groups, rank=1, query_mass=0.5
        )
        equal, equal_receipt = fit_document_query_mixture_pca(
            documents,
            query_groups,
            rank=1,
            query_mass=0.5,
            query_collection_weights={"large": 0.5, "small": 0.5},
        )

        self.assertEqual(pooled_receipt["query_collection_weights"], {"large": 100 / 101, "small": 1 / 101})
        self.assertEqual(equal_receipt["query_collection_weights"], {"large": 0.5, "small": 0.5})
        self.assertEqual(int(pooled.components[0].abs().argmax().item()), 0)
        self.assertEqual(int(equal.components[0].abs().argmax().item()), 1)

    def test_pooled_grouped_fit_matches_flat_query_pool(self) -> None:
        documents = np.asarray(
            [[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        query_groups = {
            "a": np.asarray([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
            "b": np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        }
        flat_queries = np.concatenate([query_groups[name] for name in ("a", "b")])

        grouped, _ = fit_document_query_mixture_pca(
            documents, query_groups, rank=2, query_mass=0.2
        )
        flat, _ = fit_document_query_mixture_pca(
            documents, flat_queries, rank=2, query_mass=0.2
        )

        torch.testing.assert_close(grouped.mean, flat.mean, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(
            grouped.components @ grouped.components.T,
            flat.components @ flat.components.T,
            rtol=1e-5,
            atol=1e-5,
        )

    def test_training_query_pool_hashes_train_and_test_ids_and_rejects_overlap(self) -> None:
        def fixture(overlap: bool = False) -> dict[str, SimpleNamespace]:
            datasets = {}
            for name in FIT_COLLECTIONS:
                train_id = f"{name}-train"
                test_id = train_id if overlap and name == FIT_COLLECTIONS[0] else f"{name}-test"
                ids = (train_id, test_id)
                datasets[name] = SimpleNamespace(
                    queries={query_id: query_id for query_id in ids},
                    splits={"train": (train_id,), "test": (test_id,)},
                    query_vectors=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
                    query_ids=lambda split, splits={"train": (train_id,), "test": (test_id,)}: splits[split],
                )
            return datasets

        groups, receipt = _training_query_pool(fixture())
        self.assertEqual(tuple(groups), FIT_COLLECTIONS)
        for name in FIT_COLLECTIONS:
            self.assertEqual(receipt[name]["training_query_count"], 1)
            self.assertEqual(receipt[name]["test_query_count"], 1)
            self.assertEqual(receipt[name]["train_test_query_id_overlap"], 0)
            self.assertNotEqual(
                receipt[name]["training_query_ids_sha256"],
                receipt[name]["test_query_ids_sha256"],
            )
        with self.assertRaisesRegex(ValueError, "train/test query IDs overlap"):
            _training_query_pool(fixture(overlap=True))

    def test_mixture_fit_rejects_invalid_mass_shapes_and_values(self) -> None:
        documents = np.asarray([[-1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        queries = np.asarray([[0.0, -1.0], [0.0, 1.0]], dtype=np.float32)
        for mass in (0.0, 1.0, -0.1, 1.1):
            with self.subTest(mass=mass), self.assertRaisesRegex(ValueError, "query_mass"):
                fit_document_query_mixture_pca(
                    documents, queries, rank=1, query_mass=mass
                )
        with self.assertRaisesRegex(ValueError, "widths differ"):
            fit_document_query_mixture_pca(
                documents,
                np.ones((2, 3), dtype=np.float32),
                rank=1,
                query_mass=0.1,
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            fit_document_query_mixture_pca(
                documents,
                np.asarray([[np.nan, 0.0]], dtype=np.float32),
                rank=1,
                query_mass=0.1,
            )


if __name__ == "__main__":
    unittest.main()
