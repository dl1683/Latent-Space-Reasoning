import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np

from atlas.custody import Pin, Publication
from atlas.snapshot import _sum_rows_f64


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
