import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np

from atlas.custody import Pin, Publication
from atlas.snapshot import _sum_rows_f64, _topk_dot_indices


class CustodyTests(unittest.TestCase):
    def test_reuse(self):
        p = Publication(Pin(0, 0, ("a", "b")))
        first = p.read(lambda s: s.payload[0])
        second = p.read(lambda s: s.payload[1])
        self.assertEqual(first.value, "a")
        self.assertEqual(second.value, "b")
        self.assertIs(first.pin, second.pin)
        self.assertEqual(p.head().version, 0)

    def test_hidden_bridge_withdrawal_retries(self):
        old = Pin(0, 0, ("bridge", "target"))
        p = Publication(old)
        calls = []

        def route(pin):
            calls.append(pin.version)
            if pin is old:
                self.assertTrue(p.publish(pin, Pin(0, 1, ("target",))))
                return ("target", "via bridge")
            return ("target", "direct only")

        r = p.read(route)
        self.assertEqual(calls, [0, 1])
        self.assertEqual(r.value, ("target", "direct only"))
        self.assertEqual((r.version, r.attempts, r.partial), (1, 2, False))
        self.assertEqual(old.payload, ("bridge", "target"))

    def test_churn_abstains(self):
        p = Publication(Pin(0, 0, ("a",)))

        def route(pin):
            self.assertTrue(p.publish(pin, Pin(0, pin.version + 1, ())))
            return "must not escape"

        r = p.read(route)
        self.assertEqual((r.version, r.value, r.partial, r.attempts),
                         (2, None, True, 2))
        self.assertEqual(r.pin.version, 2)

    def test_stale_writer_and_identity(self):
        old = Pin(0, 0, ())
        p = Publication(old)
        self.assertFalse(p.publish(Pin(0, 0, ()), Pin(0, 1, ("x",))))
        self.assertTrue(p.publish(old, Pin(1, 1, ("a",))))
        self.assertFalse(p.publish(old, Pin(0, 1, ("b",))))
        for replacement in (Pin(1, 1, ()), Pin(0, 2, ()), Pin(3, 2, ())):
            with self.assertRaises(ValueError):
                p.publish(p.head(), replacement)
        self.assertEqual(p.head().payload, ("a",))

    def test_snapshot_row_sums_are_float64_and_bounded(self):
        class Rows:
            def __init__(self, array):
                self.array = array
                self.shape = array.shape
                self.read_sizes = []

            def __getitem__(self, row_ids):
                selected = self.array[row_ids]
                self.read_sizes.append(selected.shape[0])
                return selected

        X = np.ones((4097, 2), dtype=np.float32)
        X[0] = [2**24, -3.5]
        rows = Rows(X)
        got = _sum_rows_f64(rows)
        expected = np.array([sum(float(row[col]) for row in X) for col in range(2)])
        self.assertEqual(got.dtype, np.float64)
        np.testing.assert_array_equal(got, expected)
        self.assertEqual(rows.read_sizes, [4096, 1])

        row_ids = np.array([0, 1, 4096], dtype=np.int64)
        rows = Rows(X)
        got = _sum_rows_f64(rows, row_ids, chunk_size=2)
        expected = np.array([sum(float(X[uid, col]) for uid in row_ids) for col in range(2)])
        np.testing.assert_array_equal(got, expected)
        self.assertEqual(rows.read_sizes, [2, 1])
        np.testing.assert_array_equal(_sum_rows_f64(X[:0]), np.zeros(2, dtype=np.float64))
        np.testing.assert_array_equal(_sum_rows_f64(X, []), np.zeros(2, dtype=np.float64))

    def test_topk_dot_indices_tiled_parity_and_compact_storage(self):
        rng = np.random.default_rng(23)
        Q = rng.standard_normal((5, 9), dtype=np.float32)
        Z = rng.standard_normal((43, 9), dtype=np.float32)
        k_d = 4
        scores = Q @ Z.T
        expected = np.argpartition(-scores, k_d - 1, axis=1)[:, :k_d]

        full_idx, full_scores = _topk_dot_indices(Q, Z, k_d, col_block=64)
        tiled_idx, tiled_scores = _topk_dot_indices(Q, Z, k_d, col_block=7)
        np.testing.assert_array_equal(full_idx, expected)
        np.testing.assert_array_equal(
            full_scores, np.take_along_axis(scores, full_idx, axis=1)
        )
        expected_tiled_scores = np.empty_like(tiled_scores)
        for c0 in range(0, Z.shape[0], 7):
            c1 = min(c0 + 7, Z.shape[0])
            block_scores = Q @ Z[c0:c1].T
            for row in range(Q.shape[0]):
                for j, col in enumerate(tiled_idx[row]):
                    if c0 <= col < c1:
                        expected_tiled_scores[row, j] = block_scores[row, col - c0]
        np.testing.assert_array_equal(tiled_scores, expected_tiled_scores)
        for actual_idx, actual_scores in (
            (full_idx, full_scores),
            (tiled_idx, tiled_scores),
        ):
            self.assertEqual(actual_idx.shape, (Q.shape[0], k_d))
            self.assertEqual(actual_idx.dtype, np.int64)
            self.assertIsNone(actual_idx.base)
            self.assertIsNone(actual_scores.base)
            for row in actual_idx:
                self.assertEqual(len(set(row.tolist())), k_d)
                self.assertTrue(np.all((row >= 0) & (row < Z.shape[0])))

        def deterministic_order(indices):
            return [
                sorted(row.tolist(), key=lambda col: (-float(scores[i, col]), col))
                for i, row in enumerate(indices)
            ]

        self.assertEqual(deterministic_order(tiled_idx), deterministic_order(expected))

    def test_topk_dot_indices_block_smaller_than_k_and_edge_sizes(self):
        rng = np.random.default_rng(29)
        Q = rng.standard_normal((4, 6), dtype=np.float64)
        Z = rng.standard_normal((11, 6), dtype=np.float64)
        scores = Q @ Z.T
        k_d = 5

        full_idx, full_scores = _topk_dot_indices(Q, Z, k_d, col_block=64)
        tiled_idx, tiled_scores = _topk_dot_indices(Q, Z, k_d, col_block=3)
        np.testing.assert_array_equal(
            full_scores, np.take_along_axis(scores, full_idx, axis=1)
        )
        expected_tiled_scores = np.empty_like(tiled_scores)
        for c0 in range(0, Z.shape[0], 3):
            c1 = min(c0 + 3, Z.shape[0])
            block_scores = Q @ Z[c0:c1].T
            for row in range(Q.shape[0]):
                for j, col in enumerate(tiled_idx[row]):
                    if c0 <= col < c1:
                        expected_tiled_scores[row, j] = block_scores[row, col - c0]
        np.testing.assert_array_equal(tiled_scores, expected_tiled_scores)

        def sorted_pairs(indices, values):
            return [
                sorted(zip(row_idx.tolist(), row_values.tolist()))
                for row_idx, row_values in zip(indices, values)
            ]

        self.assertEqual(
            sorted_pairs(tiled_idx, tiled_scores), sorted_pairs(full_idx, full_scores)
        )

        for empty_k in (0, -2):
            empty_idx, empty_scores = _topk_dot_indices(
                Q, Z, empty_k, col_block=3
            )
            self.assertEqual(empty_idx.shape, (Q.shape[0], 0))
            self.assertEqual(empty_scores.shape, (Q.shape[0], 0))
        all_idx, all_scores = _topk_dot_indices(Q, Z, Z.shape[0], col_block=3)
        np.testing.assert_array_equal(
            all_idx,
            np.broadcast_to(np.arange(Z.shape[0])[None, :], (Q.shape[0], Z.shape[0])),
        )
        np.testing.assert_array_equal(all_scores, scores)

    def test_topk_dot_indices_cutoff_ties_are_block_invariant(self):
        Q = np.ones((2, 1), dtype=np.float64)
        Z = np.asarray(
            [[5.0], [4.0], [4.0], [4.0], [3.0], [2.0], [4.0], [1.0], [4.0], [0.0], [4.0]]
        )
        scores = Q @ Z.T
        expected_idx = np.asarray([[0, 1, 2, 3, 6], [0, 1, 2, 3, 6]])

        for col_block in (2, 3, 4, 6, 7, 11, 64):
            with self.subTest(col_block=col_block):
                actual_idx, actual_scores = _topk_dot_indices(
                    Q, Z, 5, col_block=col_block
                )
                np.testing.assert_array_equal(actual_idx, expected_idx)
                np.testing.assert_array_equal(
                    actual_scores, np.take_along_axis(scores, actual_idx, axis=1)
                )

    def test_topk_detail_profile_counts_cutoff_ties_without_changing_fp32_or_int8(self):
        from atlas.quant import Int8UnitRows, quantize_unit_int8

        Q = np.ones((2, 1), dtype=np.float32)
        fp32 = np.ones((11, 1), dtype=np.float32)
        codes, inv = quantize_unit_int8(fp32)
        cases = (("fp32", fp32), ("int8", Int8UnitRows(codes, inv)))
        expected = np.broadcast_to(np.arange(5, dtype=np.int64), (Q.shape[0], 5))

        for name, rows in cases:
            with self.subTest(storage=name):
                plain_idx, plain_scores = _topk_dot_indices(Q, rows, 5, col_block=6)
                stats = {}
                profiled_idx, profiled_scores = _topk_dot_indices(
                    Q, rows, 5, col_block=6, _phase_stats=stats
                )
                np.testing.assert_array_equal(profiled_idx, plain_idx)
                np.testing.assert_array_equal(profiled_scores, plain_scores)
                np.testing.assert_array_equal(profiled_idx, expected)
                self.assertEqual(stats["block_cutoff_tied_rows"], 2)
                self.assertEqual(stats["merge_cutoff_tied_rows"], 2)
                self.assertEqual(stats["block_cutoff_tie_size_histogram"], {6: 2})
                self.assertEqual(stats["merge_cutoff_tie_size_histogram"], {10: 2})
                self.assertEqual(stats["block_cutoff_tie_extra_entries"], 2)
                self.assertEqual(stats["merge_cutoff_tie_extra_entries"], 10)
                self.assertEqual(stats["final_output_cutoff_tied_rows"], 2)
                self.assertEqual(stats["final_output_cutoff_tie_size_histogram"], {10: 2})
                self.assertEqual(stats["dot_blocks"], 2)

    def test_two_writers(self):
        old = Pin(0, 0, ())
        p = Publication(old)
        barrier = Barrier(2)

        def write(value):
            barrier.wait(timeout=5)
            return p.publish(old, Pin(0, 1, (value,)))

        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.submit(write, "a"), pool.submit(write, "b")
            self.assertEqual(sorted([a.result(), b.result()]), [False, True])
        self.assertEqual(p.head().version, 1)

    def test_threaded_read_withdraw(self):
        old = Pin(0, 0, ("retired",))
        p = Publication(old)
        start, finish = Barrier(2), Barrier(2)

        def route(pin):
            if pin is old:
                start.wait(timeout=5)
                finish.wait(timeout=5)
            return pin.payload

        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(p.read, route)
            start.wait(timeout=5)
            self.assertTrue(p.publish(old, Pin(0, 1, ())))
            finish.wait(timeout=5)
            self.assertEqual(pending.result().value, ())


if __name__ == "__main__":
    unittest.main()
