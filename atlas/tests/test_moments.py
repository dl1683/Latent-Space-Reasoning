"""CPU tests for the Milestone 1 additive-moment primitive."""

from __future__ import annotations

import unittest
import warnings

import numpy as np

from atlas.moments import FixedPositiveRbfMap, MomentForest, mean_multivector_value


class FixedPositiveRbfMapTests(unittest.TestCase):
    def test_anchor_fit_is_stable_under_input_reordering(self) -> None:
        vectors = np.asarray(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]], dtype=np.float64
        )
        ids = ["a", "b", "c", "d"]
        first = FixedPositiveRbfMap.fit(vectors, unit_ids=ids, n_features=3, seed=7)
        order = [2, 0, 3, 1]
        second = FixedPositiveRbfMap.fit(
            vectors[order],
            unit_ids=[ids[index] for index in order],
            n_features=3,
            seed=7,
        )
        np.testing.assert_array_equal(first.anchors, second.anchors)
        self.assertEqual(first.bandwidth, second.bandwidth)

    def test_features_are_strictly_positive_and_shape_preserving(self) -> None:
        feature_map = FixedPositiveRbfMap(
            anchors=np.asarray([[0.0, 0.0], [1.0, 1.0]]), bandwidth=0.5
        )
        features = feature_map(np.asarray([[0.0, 0.0], [1e6, -1e6]]))
        self.assertEqual(features.shape, (2, 2))
        self.assertTrue(np.all(features > 0.0))

    def test_fit_float32_parity_and_chunked_finite_validation(self) -> None:
        rng = np.random.default_rng(19)
        vectors = rng.standard_normal((37, 5), dtype=np.float32)
        ids = [f"unit-{index}" for index in range(vectors.shape[0])]
        from_float32 = FixedPositiveRbfMap.fit(
            vectors, unit_ids=ids, n_features=7, seed=13
        )
        from_float64 = FixedPositiveRbfMap.fit(
            vectors.astype(np.float64), unit_ids=ids, n_features=7, seed=13
        )
        np.testing.assert_array_equal(from_float32.anchors, from_float64.anchors)
        self.assertEqual(from_float32.bandwidth, from_float64.bandwidth)

        for row in (0, 4096):
            with self.subTest(nonfinite_row=row):
                invalid = np.zeros((4097, 2), dtype=np.float32)
                invalid[row, 1] = np.nan
                with self.assertRaisesRegex(ValueError, "vectors must be finite"):
                    FixedPositiveRbfMap.fit(invalid)

    def test_fit_chunk_conversion_preserves_float64_validation(self) -> None:
        vectors = np.asarray(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]], dtype=np.float64
        )
        ids = ["a", "b", "c", "d"]
        expected = FixedPositiveRbfMap.fit(vectors, unit_ids=ids, n_features=3, seed=7)
        for label, converted in (
            ("strings", vectors.astype(str)),
            ("objects", vectors.astype(object)),
        ):
            with self.subTest(convertible=label):
                actual = FixedPositiveRbfMap.fit(
                    converted, unit_ids=ids, n_features=3, seed=7
                )
                np.testing.assert_array_equal(actual.anchors, expected.anchors)
                self.assertEqual(actual.bandwidth, expected.bandwidth)

        with self.assertRaises(ValueError):
            FixedPositiveRbfMap.fit(np.asarray([["not-a-number", "0"]], dtype=object))
        mixed = FixedPositiveRbfMap.fit([[True, "2"], [False, "3"]], n_features=2, seed=5)
        np.testing.assert_array_equal(
            np.sort(mixed.anchors, axis=0),
            np.asarray([[0.0, 2.0], [1.0, 3.0]], dtype=np.float64),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            overflow = np.asarray([[np.longdouble("1e4000"), 0]], dtype=np.longdouble)
            with self.assertRaisesRegex(ValueError, "vectors must be finite"):
                FixedPositiveRbfMap.fit(overflow)


class MomentForestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.key_map = FixedPositiveRbfMap.fit(
            np.asarray(
                [[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, -1.0]],
                dtype=np.float64,
            ),
            unit_ids=["a", "b", "c", "d"],
            n_features=4,
        )
        self.forest = MomentForest(self.key_map, value_dim=2, mass_epsilon=1e-15)
        self.units = [
            ("u1", ("root", "left", "leaf-1"), [-0.8, 0.1], [1.0, 0.0]),
            ("u2", ("root", "left", "leaf-1"), [-0.6, 0.2], [0.5, 0.5]),
            ("u3", ("root", "right", "leaf-2"), [0.7, -0.1], [0.0, 1.0]),
        ]
        for unit_id, path, key, value in self.units:
            self.forest.add(unit_id, path, key, value)

    def test_query_summary_is_positive_weighted_value_average(self) -> None:
        query = np.asarray([-0.4, 0.3])
        result = self.forest.summary("root", query)
        self.assertFalse(result.abstain)
        self.assertEqual(result.count, 3)

        query_features = self.key_map(query)
        keys = np.stack([self.key_map(np.asarray(unit[2])) for unit in self.units])
        values = np.stack([np.asarray(unit[3], dtype=np.float64) for unit in self.units])
        weights = keys @ query_features
        expected = np.sum(weights[:, None] * values, axis=0) / np.sum(weights)
        np.testing.assert_allclose(result.value, expected, rtol=1e-12, atol=1e-12)
        self.assertGreater(result.mass, 0.0)
        self.assertTrue(np.all(result.value >= values.min(axis=0) - 1e-12))
        self.assertTrue(np.all(result.value <= values.max(axis=0) + 1e-12))

        reused = self.forest.summary_from_features("root", query_features)
        np.testing.assert_array_equal(reused.value, result.value)
        self.assertEqual(reused.mass, result.mass)
        with self.assertRaisesRegex(ValueError, "strictly positive"):
            self.forest.summary_from_features("root", np.zeros_like(query_features))

    def test_add_then_remove_restores_all_ancestor_moments(self) -> None:
        before = {
            block_id: self.forest.block_state(block_id)
            for block_id in self.forest.block_ids
        }
        self.forest.add("temporary", ("root", "right", "leaf-2"), [0.1, 0.9], [3.0, -2.0])
        self.forest.remove("temporary", [0.1, 0.9], [3.0, -2.0])

        for block_id, expected in before.items():
            actual = self.forest.block_state(block_id)
            assert expected is not None and actual is not None
            np.testing.assert_allclose(actual[0], expected[0], rtol=0, atol=1e-12)
            np.testing.assert_allclose(actual[1], expected[1], rtol=0, atol=1e-12)
            self.assertEqual(actual[2], expected[2])

    def test_delete_matches_full_rebuild_and_clears_retired_leaf(self) -> None:
        # Remove both units in leaf-1 so the test exercises retirement of the
        # final member, rather than accidentally expecting an empty leaf after
        # deleting just one of its two active units.
        for retired in self.units[:2]:
            self.forest.remove(retired[0], retired[2], retired[3])

        rebuilt = MomentForest(self.key_map, value_dim=2, mass_epsilon=1e-15)
        for unit in self.units[2:]:
            rebuilt.add(unit[0], unit[1], unit[2], unit[3])

        for block_id in set(self.forest.block_ids) | set(rebuilt.block_ids):
            left = self.forest.block_state(block_id)
            right = rebuilt.block_state(block_id)
            self.assertIsNotNone(left)
            self.assertIsNotNone(right)
            assert left is not None and right is not None
            np.testing.assert_allclose(left[0], right[0], rtol=0, atol=1e-12)
            np.testing.assert_allclose(left[1], right[1], rtol=0, atol=1e-12)
            self.assertEqual(left[2], right[2])
        self.assertTrue(self.forest.summary("leaf-1", [0.0, 0.0]).abstain)

    def test_missing_blocks_and_double_deletion_fail_closed(self) -> None:
        empty = self.forest.summary("missing", [0.0, 0.0])
        self.assertTrue(empty.abstain)
        self.assertEqual(empty.mass, 0.0)
        unit = self.units[0]
        self.forest.remove(unit[0], unit[2], unit[3])
        with self.assertRaises(KeyError):
            self.forest.remove(unit[0], unit[2], unit[3])

    def test_mismatched_removal_is_rejected_without_mutating_moments(self) -> None:
        unit = self.units[0]
        before = self.forest.block_state("root")
        self.assertIsNotNone(before)

        with self.assertRaisesRegex(ValueError, "do not match"):
            self.forest.remove(unit[0], unit[2], [0.0, 1.0])

        after = self.forest.block_state("root")
        assert before is not None and after is not None
        np.testing.assert_array_equal(after[0], before[0])
        np.testing.assert_array_equal(after[1], before[1])
        self.assertEqual(after[2], before[2])

    def test_forked_forest_detaches_touched_blocks_and_membership(self) -> None:
        parent = self.forest
        fork = parent.fork()
        parent_before = {
            block_id: parent.block_state(block_id) for block_id in parent.block_ids
        }
        self.assertIs(parent._blocks["root"], fork._blocks["root"])

        fork.remove(self.units[0][0], self.units[0][2], self.units[0][3])
        fork.add("u4", ("root", "right", "leaf-2"), [0.2, 0.8], [2.0, 1.0])

        self.assertEqual(parent.active_count, 3)
        self.assertEqual(fork.active_count, 3)
        self.assertNotIn("u4", parent._unit_paths)
        self.assertIn("u4", fork._unit_paths)
        self.assertIsNot(parent._blocks["root"], fork._blocks["root"])
        for block_id, expected in parent_before.items():
            actual = parent.block_state(block_id)
            assert expected is not None and actual is not None
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])
            self.assertEqual(actual[2], expected[2])

    def test_multivector_value_transform(self) -> None:
        vectors = np.asarray([[1.0, 3.0], [3.0, 5.0]])
        np.testing.assert_array_equal(mean_multivector_value(vectors), [2.0, 4.0])


if __name__ == "__main__":
    unittest.main()
