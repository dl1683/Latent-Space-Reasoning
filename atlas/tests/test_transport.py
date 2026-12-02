import random
import unittest

from atlas.transport import diffuse, select_candidates


class TransportTest(unittest.TestCase):
    def test_two_hop_low_similarity_survives_with_quota(self):
        rows = {0: {1: 1}, 1: {2: 1}}
        r = diffuse({0: 1}, rows, {0, 1, 2}, alpha=0.35, steps=2)
        self.assertEqual(r.reached, {0, 1, 2})
        direct = {0: 1.0, 1: 0.1, 2: 0.0}
        self.assertEqual(select_candidates(r, direct, {0}, budget=2), (0, 1))
        self.assertEqual(select_candidates(r, direct, {0}, budget=2, transport_quota=1), (0, 2))

    def test_deleted_intermediate_and_dangling_restart(self):
        rows = {0: {1: 1}, 1: {2: 1}}
        r = diffuse({0: 1, 1: 1}, rows, {0, 2}, steps=4)
        self.assertEqual(r.frontier, ((0, 1.0),))
        self.assertEqual(r.reached, {0})
        self.assertEqual(r.expanded_rows, 4)
        self.assertEqual(diffuse({1: 1}, rows, {0}).frontier, ())

    def test_prune_ties_and_mass(self):
        r = diffuse({0: 1}, {0: {3: 1, 2: 1, 1: 1}}, set(range(4)),
                    alpha=0.25, steps=1, cap=2)
        self.assertEqual(r.frontier, ((0, 0.5), (1, 0.5)))
        self.assertEqual(r.dropped_mass, (0.5,))
        self.assertEqual(r.reached, set(range(4)))

    def test_matches_independent_dense_reference_without_pruning(self):
        rng = random.Random(7)
        for _ in range(100):
            n = 9
            active = {i for i in range(n) if rng.random() > 0.2} | {0}
            rows = {i: {j: rng.random() for j in range(n) if rng.random() < 0.3}
                    for i in range(n)}
            p0 = [float(i == 0) for i in range(n)]
            p = p0[:]
            alpha = 0.45
            for _ in range(4):
                q = [alpha * x for x in p0]
                for i in active:
                    total = sum(rows[i].get(j, 0) for j in active)
                    for j in active:
                        rate = rows[i].get(j, 0) / total if total else p0[j]
                        q[j] += (1 - alpha) * p[i] * rate
                p = q
            r = diffuse({0: 1}, rows, active, steps=4, cap=n)
            got = dict(r.frontier)
            for j in range(n):
                self.assertAlmostEqual(got.get(j, 0), p[j], places=12)
            self.assertTrue(set(got) <= active)
            self.assertTrue(all(x == 0 for x in r.dropped_mass))

    def test_no_full_graph_iteration(self):
        class LazyRows(dict):
            def __iter__(self):
                raise AssertionError("full graph scan")
            def items(self):
                raise AssertionError("full graph scan")
        r = diffuse({0: 1}, LazyRows({0: {1: 1}}), {0, 1}, steps=3, cap=1)
        self.assertLessEqual(r.expanded_rows, 3)

    def test_partial_selection_requires_explicit_opt_in(self):
        r = diffuse({0: 1}, {0: {1: 1}}, {0, 1}, steps=2, edge_budget=0)
        self.assertTrue(r.partial)
        with self.assertRaisesRegex(ValueError, "partial transport"):
            select_candidates(r, {0: 1.0}, {0}, budget=1)
        self.assertEqual(
            select_candidates(r, {0: 1.0}, {0}, budget=1, allow_partial=True),
            (0,),
        )

    def test_reject_invalid_inputs(self):
        for bad in [-1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                diffuse({0: bad}, {}, {0})
            with self.assertRaises(ValueError):
                diffuse({0: 1}, {0: {1: bad}}, {0, 1})
        with self.assertRaises(ValueError):
            diffuse({0: 1, 1: 1}, {}, {0, 1}, cap=1)


if __name__ == '__main__':
    unittest.main()
