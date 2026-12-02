"""Focused source-boundary regressions for snapshot row/callback isolation."""
import unittest
from copy import copy

import numpy as np

from atlas.snapshot import AtlasSnapshot, default_edge_scorer


class Fixture:
    def __init__(self):
        self._n_active = 2
        self._active = np.array([True, True])
        self._Zb = np.array([[1., 0.], [.5, .5]], dtype=np.float32)
        self._vocab = []
        self._sig_off = np.zeros(3, dtype=np.int64)
        self.dense_candidates = self.max_degree = 1
        self._src_names = ['a', 'b']
        self._p_src = np.arange(2)
        self.source_to_units = {'a': [0], 'b': [1]}
        self._delta_adj = {0: {1: .75}}
        self._adj_len = np.array([1, 1])
        self._adj_dst = np.array([[1], [0]])
        self._adj_w = np.array([[.5], [.5]])
        self.edge_scorer = default_edge_scorer
        self.rows = {}

    def _is_active(self, uid):
        return 0 <= uid < 2 and bool(self._active[uid])

    def _z_views(self):
        return 1, 2, np.arange(2), self._Zb.copy(), np.arange(2)

    def _set_row(self, uid, row, *, to_base=False):
        self.rows[uid] = row


class TestAliasBoundaries(unittest.TestCase):
    def test_delta_and_base_rows_are_detached(self):
        live = Fixture(); frozen = copy(live)
        for uid, expected in [(0, {1: .75}), (1, {0: .5})]:
            AtlasSnapshot.get_row(frozen, uid).clear()
            self.assertEqual(AtlasSnapshot.get_row(live, uid), expected)
            self.assertEqual(AtlasSnapshot.get_row(frozen, uid), expected)

    def test_custom_scorer_cannot_modify_shared_rows(self):
        for raises in (False, True):
            with self.subTest(raises=raises):
                live = Fixture(); candidate = copy(live); frozen = copy(live)
                before = live._Zb.copy()
                retained = []

                def scorer(u, v, zu, zv, *args):
                    retained.extend([zu, zv]); zu[:] = 11; zv[:] = -7
                    if raises:
                        raise RuntimeError('injected after mutation')
                    return .6

                candidate.edge_scorer = scorer
                if raises:
                    with self.assertRaisesRegex(RuntimeError, 'injected'):
                        AtlasSnapshot._build_edges_for_units(candidate, [0])
                else:
                    AtlasSnapshot._build_edges_for_units(candidate, [0])
                    self.assertEqual(candidate.rows[0], {1: .6})
                self.assertTrue(retained)
                for arr in retained:
                    arr[:] = 42
                for snap in (live, candidate, frozen):
                    np.testing.assert_array_equal(snap._Zb, before)

    def test_default_scorer_unchanged(self):
        live = Fixture()
        AtlasSnapshot._build_edges_for_units(live, [0])
        self.assertEqual(live.rows[0], {1: .25})


if __name__ == '__main__':
    unittest.main()
