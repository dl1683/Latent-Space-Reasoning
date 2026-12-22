"""Focused source-boundary regressions for snapshot row/callback isolation."""
import time
import unittest
from copy import copy
from unittest import mock

import numpy as np

from atlas.chunk import RawUnit
from atlas.snapshot import AtlasSnapshot, default_edge_scorer, effective_df_cap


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

    def test_active_dense_gather_is_admitted_before_allocation(self):
        snap = _corpus_snapshot(["alpha", "beta"], dim=8, dense_candidates=2, max_degree=0)
        self.assertIsNone(snap._zcache)
        active = int(np.count_nonzero(snap._active[:snap._n]))
        old_estimate = active * 4 + snap._n * 4 + active * snap.dim * 4
        correct_peak = old_estimate + active * 8  # simultaneous int64 flatnonzero + int32 cast
        between_estimates_gib = 52.0 - (old_estimate + correct_peak) / 2 / 2**30
        with mock.patch("atlas.gpu_guard._host_ram_used_gib", return_value=between_estimates_gib):
            with self.assertRaisesRegex(RuntimeError, "active-row serving view gather"):
                snap._z_views_full()
        # The rejection occurs before the active-row cache is published.
        self.assertIsNone(snap._zcache)


def _corpus_snapshot(texts, *, seed=0, dim=16, **kw):
    """Real snapshot over one-unit sources (identical texts get identical routing vectors)."""
    rng = np.random.default_rng(seed)
    units, vecs, by_text = [], [], {}
    for i, text in enumerate(texts):
        units.append(RawUnit(f's{i:05d}', 'v1', 0, len(text), f'{i:064x}', text))
        if text not in by_text:
            by_text[text] = rng.standard_normal(dim).astype(np.float32)
        vecs.append(by_text[text])
    mvs = [v[None, :] for v in vecs]
    return AtlasSnapshot.build_from_precomputed(units, np.stack(vecs), mvs, enable_moments=False, **kw)


def _record_build(snap, targets, *, to_base, force):
    """Run one edge build with row writes captured (no snapshot mutation)."""
    rows, calls = [], []

    def scorer(u, v, zu, zv, dsim, lsim, adj):
        calls.append((u, v, dsim, lsim, adj))
        return 1.0 + lsim + 1e-3 * dsim + (0.5 if adj else 0.0)

    snap.edge_scorer = scorer
    with mock.patch.object(snap, '_set_row', lambda uid, row, *, to_base=False: rows.append(
            (uid, list(row.keys()), list(row.values()), to_base))):
        snap._build_edges_for_units(targets, to_base=to_base, _force_lexical_csr=force)
    snap.edge_scorer = default_edge_scorer
    return rows, calls


class TestLexicalCsrParity(unittest.TestCase):
    K = 4

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        vocab = [f'tok{i:04d}' for i in range(400)]
        texts = [' '.join(rng.choice(vocab, size=30, replace=False)) for _ in range(200)]
        tie = ' '.join(f'tieword{i}' for i in range(6)) + ' tok0001 tok0002'
        near = ' '.join(f'nearword{i}' for i in range(6)) + ' tok0003'
        trio = ' '.join(f'trioword{i}' for i in range(5))
        texts += [tie] * 10 + [near] * 8 + [trio] * 3
        snap = _corpus_snapshot(texts, dense_candidates=2, lex_candidates=cls.K, max_degree=64)
        n = snap._n
        cls.tie_ids = list(range(200, 210))
        cls.near_ids = list(range(210, 218))
        cls.trio_ids = list(range(218, 221))
        # Non-positive weights on pairs that certainly reach the top-K (must be skipped).
        snap.postings['trioword0'][219] = -0.25
        snap.postings['trioword1'][220] = 0.0

        # Near ties: scale each near-dup's posting weights by (1 + j*1e-15), highest uid largest.
        for j, v in enumerate(cls.near_ids):
            for term, w in snap._sig_items(v):
                if v in snap.postings.get(term, {}):
                    snap.postings[term][v] = w * (1.0 + (j + 1) * 1e-15)

        # Retire units WITHOUT removing their postings (stale entries must be filtered).
        cls.retired = [3, 17, 41, 88, 150, 199]
        for u in cls.retired:
            snap._active[u] = False
            snap._n_active -= 1
        snap._zcache = None
        df_cap = effective_df_cap(snap._n_active, snap.posting_df_cap)
        active = [u for u in range(n) if snap._is_active(u)]
        terms0 = [t for t, _ in snap._sig_items(0)]
        # Over the cap before filtering, under it after dropping the 6 retired units: skipped.
        over = active[: df_cap - len(cls.retired) + 3] + cls.retired
        assert len(over) > df_cap and len(over) - len(cls.retired) <= df_cap
        snap.postings[terms0[0]] = {v: float(rng.uniform(0.1, 1.0)) for v in over}
        # Exactly at the cap: kept.
        snap.postings[terms0[1]] = {v: float(rng.uniform(0.1, 1.0)) for v in active[-df_cap:]}
        # Non-positive posting weights are ignored.
        n_nonpos = 0
        for t in terms0[2:6]:
            plist = snap.postings.get(t)
            if plist:
                for i, v in enumerate(list(plist)[:3]):
                    plist[v] = 0.0 if i % 2 else -0.25
                    n_nonpos += 1
        assert n_nonpos >= 4
        cls.snap, cls.active, cls.df_cap = snap, active, df_cap

    def _assert_parity(self, targets, to_base):
        rows_d, calls_d = _record_build(self.snap, targets, to_base=to_base, force=False)
        rows_c, calls_c = _record_build(self.snap, targets, to_base=to_base, force=True)
        self.assertEqual(len(rows_d), len(rows_c))
        self.assertGreater(len(rows_d), 0)
        for (ud, kd, wd, bd), (uc, kc, wc, bc) in zip(rows_d, rows_c):
            self.assertEqual((ud, kd, bd), (uc, kc, bc))
            np.testing.assert_allclose(wc, wd, rtol=0, atol=1e-12)
        # Same candidates, offered to the scorer in the same order, with the same inputs.
        self.assertEqual(len(calls_d), len(calls_c))
        for (ud, vd, dd, ld, ad), (uc, vc, dc, lc, ac) in zip(calls_d, calls_c):
            self.assertEqual((ud, vd, ad), (uc, vc, ac))
            np.testing.assert_allclose((dc, lc), (dd, ld), rtol=0, atol=1e-12)
        return calls_c

    def test_forced_paths_match_full_base_build(self):
        self.assertGreaterEqual(self.snap._n, 200)
        calls = self._assert_parity(list(range(self.snap._n)), to_base=True)
        retired = set(self.retired)
        self.assertFalse(any(v in retired for _, v, *_ in calls))
        # Exact tie at the cutoff (9 identical peers > K): lowest unit ids win.
        u = self.tie_ids[0]
        lex = sorted(v for uu, v, _, l, _ in calls if uu == u and l > 0)
        self.assertEqual(lex, self.tie_ids[1:1 + self.K])
        # Near ties (< 1e-12 apart, distinct): value order beats unit-id order.
        u = self.near_ids[0]
        near = [(l, v) for uu, v, _, l, _ in calls if uu == u and l > 0 and v in self.near_ids]
        vals = sorted(l for l, _ in near)
        self.assertEqual(len(near), self.K)
        self.assertGreater(len(set(vals)), 1)
        self.assertLess(vals[-1] - vals[0], 1e-12)
        self.assertEqual(sorted(v for _, v in near), self.near_ids[-self.K:])
        # Skipped non-positive postings: each peer loses exactly one term's contribution.
        u = self.trio_ids[0]
        trio = {v: l for uu, v, _, l, _ in calls if uu == u and l > 0}
        sig_u = dict(self.snap._sig_items(u))
        drop = sig_u['trioword0'] ** 2 - sig_u['trioword1'] ** 2
        self.assertAlmostEqual(trio[220] - trio[219], drop, delta=1e-12)

    def test_forced_paths_match_on_repair_subset(self):
        rng = np.random.default_rng(3)
        sub = sorted(set(rng.choice(self.active, size=70, replace=False).tolist()) | {200, 201})
        self._assert_parity(sub, to_base=False)
        self._assert_parity(sub[:10], to_base=True)

    def test_auto_gating(self):
        for targets, to_base, expect in [
            (self.active[:64], True, True),
            (self.active[:63], True, False),
            (self.active, False, False),
        ]:
            with self.subTest(n=len(targets), to_base=to_base):
                with mock.patch.object(self.snap, '_build_lexical_csr',
                                       wraps=self.snap._build_lexical_csr) as spy:
                    _record_build(self.snap, targets, to_base=to_base, force=None)
                self.assertEqual(spy.called, expect)
        # A non-positive signature weight would make the paths diverge: auto mode stays on dicts.
        a = int(self.snap._sig_off[0])
        w0 = float(self.snap._sig_w[a])
        self.snap._sig_w[a] = 0.0
        try:
            with mock.patch.object(self.snap, '_build_lexical_csr',
                                   wraps=self.snap._build_lexical_csr) as spy:
                _record_build(self.snap, self.active, to_base=True, force=None)
            self.assertFalse(spy.called)
        finally:
            self.snap._sig_w[a] = w0


class TestLexicalCsrNegativeK(unittest.TestCase):
    def test_negative_lex_candidates_parity(self):
        # k < 0 must follow Python's [:k] slice (drop the last k) on every path.
        rng = np.random.default_rng(5)
        vocab = [f'v{i:03d}' for i in range(120)]
        texts = [' '.join(rng.choice(vocab, size=20, replace=False)) for _ in range(80)]
        snap = _corpus_snapshot(texts, seed=2, dense_candidates=2, lex_candidates=-1, max_degree=64)
        targets = list(range(snap._n))
        out = {}
        for force in (False, True, None):
            with mock.patch.object(snap, '_build_lexical_csr', wraps=snap._build_lexical_csr) as spy:
                out[force] = _record_build(snap, targets, to_base=True, force=force)
            if force is None:
                self.assertFalse(spy.called)
        (rows_d, calls_d) = out[False]
        self.assertTrue(any(l > 0 for *_, l, _ in calls_d))
        for force in (True, None):
            rows, calls = out[force]
            self.assertEqual(len(rows), len(rows_d))
            for (ud, kd, wd, bd), (u, k, w, b) in zip(rows_d, rows):
                self.assertEqual((ud, kd, bd), (u, k, b))
                np.testing.assert_allclose(w, wd, rtol=0, atol=1e-12)
            self.assertEqual([(u, v, a) for u, v, _, _, a in calls],
                             [(u, v, a) for u, v, _, _, a in calls_d])


class TestLexicalCsrSpeed(unittest.TestCase):
    def test_smoke_speedup_n1000(self):
        rng = np.random.default_rng(11)
        vocab = [f'w{i:04d}' for i in range(500)]
        texts = [' '.join(rng.choice(vocab, size=60, replace=False)) for _ in range(1000)]
        snap = _corpus_snapshot(texts, seed=1)
        targets = list(range(1000))
        t = time.perf_counter()
        rows_d, _ = _record_build(snap, targets, to_base=True, force=False)
        dt_dict = time.perf_counter() - t
        t = time.perf_counter()
        rows_c, _ = _record_build(snap, targets, to_base=True, force=True)
        dt_csr = time.perf_counter() - t
        for (ud, kd, wd, _), (uc, kc, wc, _) in zip(rows_d, rows_c, strict=True):
            self.assertEqual((ud, kd), (uc, kc))
            np.testing.assert_allclose(wc, wd, rtol=0, atol=1e-12)
        ratio = dt_dict / max(dt_csr, 1e-9)
        print(f'\n[lexical csr smoke] N=1000 dict={dt_dict:.3f}s csr={dt_csr:.3f}s speedup={ratio:.1f}x')
        self.assertGreater(ratio, 2.0)


if __name__ == '__main__':
    unittest.main()
