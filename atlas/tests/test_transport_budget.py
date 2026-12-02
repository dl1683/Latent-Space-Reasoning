import random
import unittest

from atlas.transport import diffuse


class TransportBudgetTest(unittest.TestCase):
    def test_oversized_row_rejected_before_iteration(self):
        class Oversized(dict):
            def items(self):
                raise AssertionError("oversized row was scanned")
        with self.assertRaisesRegex(ValueError, 'row degree'):
            diffuse({0: 1}, {0: Oversized({i: 1 for i in range(17)})}, {0})

    def test_budget_does_not_publish_incomplete_step(self):
        rows = {0: {1: 1}, 1: {2: 1, 3: 0}}
        active = {0, 1, 2}
        first = diffuse({0: 1}, rows, active, steps=1)
        partial = diffuse({0: 1}, rows, active, steps=3, edge_budget=3)
        self.assertTrue(partial.partial)
        self.assertEqual(partial.frontier, first.frontier)
        self.assertEqual(partial.dropped_mass, first.dropped_mass)
        self.assertEqual(partial.reached, first.reached)
        self.assertEqual(partial.edges_examined, 3)
        self.assertEqual(partial.expanded_rows, 3)

    def test_budget_counts_retired_and_zero_entries(self):
        rows = {0: {1: 1, 2: 0, 3: 1}}
        r = diffuse({0: 1}, rows, {0, 1, 2}, steps=1, edge_budget=3)
        self.assertEqual(r.edges_examined, 3)
        self.assertFalse(r.partial)
        self.assertEqual(r.reached, {0, 1})
        r = diffuse({0: 1}, rows, {0, 1, 2}, steps=1, edge_budget=2)
        self.assertEqual(r.edges_examined, 0)
        self.assertTrue(r.partial)
        self.assertEqual(r.frontier, ((0, 1.0),))

    def test_work_bound_and_complete_step_prefix(self):
        rng = random.Random(82)
        for _ in range(100):
            n, cap, degree, steps = 60, 7, 5, 4
            rows = {i: {j: rng.random() for j in rng.sample(range(n), degree)}
                    for i in range(n)}
            active = set(range(n)) - {10, 20}
            budget = rng.randrange(0, steps * cap * degree + 1)
            r = diffuse({0: 1}, rows, active, steps=steps, cap=cap,
                        max_degree=degree, edge_budget=budget)
            ref = diffuse({0: 1}, rows, active, steps=len(r.dropped_mass),
                          cap=cap, max_degree=degree)
            self.assertEqual(r.frontier, ref.frontier)
            self.assertEqual(r.reached, ref.reached)
            self.assertEqual(r.dropped_mass, ref.dropped_mass)
            self.assertEqual(r.partial, len(r.dropped_mass) < steps)
            self.assertLessEqual(r.edges_examined, budget)
            self.assertLessEqual(r.expanded_rows, steps * cap)
            self.assertLessEqual(len(r.reached), cap + steps * cap * degree)


if __name__ == '__main__':
    unittest.main()
