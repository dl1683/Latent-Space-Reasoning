"""Focused source-boundary regressions for snapshot row/callback isolation."""
import time
import unittest
import tracemalloc
import weakref
from copy import copy
from unittest import mock

import numpy as np

import atlas.snapshot as snapshot_module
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


_DENSE_COLUMNS = ('_X', '_X_inv', '_Zb', '_Zb_inv')
_STORAGES = ('fp32', 'int8')


def _dense_snapshot(n, *, dim=16, moments=True, same=False, zero=False, words=True, retire=(), max_degree=0, **kw):
    """Real snapshot of `n` units (graph-free by default; identical rows when `same`, all-zero ones when
    `zero`, no tokens unless `words`), with `retire` withdrawn."""
    vecs = np.random.default_rng(1).standard_normal((n, dim)).astype(np.float32)
    if same:
        vecs[:] = vecs[0]
    if zero:
        vecs[:] = 0.0
    units = [RawUnit(f's{i:03d}', 'v1', 0, 9, f'{i:064x}', f'word{i % 7} tok{i % 5}' if words else '.')
             for i in range(n)]
    snap = AtlasSnapshot.build_from_precomputed(
        units, vecs, [v[None, :] for v in vecs], enable_moments=moments, max_degree=max_degree, **kw)
    if retire:
        snap.maintain(withdraw_sources=[f's{i:03d}' for i in retire])
    return snap


def _append(snap, i):
    row = np.zeros(snap.dim, dtype=np.float32)
    row[i % snap.dim] = 1.0
    return snap._append_unit(
        RawUnit(f'new{i}', 'v1', 0, 9, f'{i:064x}', 'fresh'), x=row, z=row,
        mv_q=np.zeros((0, snap.dim), dtype=np.int8), mv_s=np.zeros(0, dtype=np.float32),
        tok_tids=np.zeros(0, dtype=np.int32), sig={}, data_version=snap.data_version)


def _state(snap):
    """Value copies of everything a rejected append / rotation must leave alone."""
    n, out = snap._n, {}
    for name in (*_DENSE_COLUMNS, '_active', '_p_epoch', '_p_dv', '_adj_dst', '_adj_w', '_adj_len'):
        arr = getattr(snap, name)
        out[name] = None if arr is None else np.array(arr[:n])
    for name in ('mu_epoch', '_live_x_sum', 'whiten_w0'):
        out[name] = copy_of = getattr(snap, name)
        if copy_of is not None:
            out[name] = np.array(copy_of)
    for name in ('_n', '_n_active', 'epoch_id', 'data_version', 'generation_instance_id', 'whiten'):
        out[name] = getattr(snap, name)
    out['postings'] = {t: dict(p) for t, p in snap.postings.items()}
    out['idf'], out['shared'] = dict(snap.idf_epoch), set(snap._shared)
    return out


def _forest_cow(forest):
    """Internal copy-on-write bookkeeping and storage identities of a live moment forest."""
    return (set(forest._shared_blocks), forest._unit_paths_shared, forest._unit_contributions_shared,
            id(forest._blocks), id(forest._unit_paths), id(forest._unit_contributions),
            {b: (id(m), id(m.total), id(m.mass), m.count, m.total.tobytes(), m.mass.tobytes())
             for b, m in forest._blocks.items()})


class TestDenseRamAdmission(unittest.TestCase):
    def _assert_state(self, snap, before):
        after = _state(snap)
        for name, want in before.items():
            with self.subTest(field=name):
                if isinstance(want, np.ndarray):
                    np.testing.assert_array_equal(after[name], want)
                else:
                    self.assertEqual(after[name], want)

    @staticmethod
    def _ram_cap():
        return mock.patch('atlas.gpu_guard._host_ram_used_gib', return_value=52.0)

    @staticmethod
    def _admissions():
        return mock.patch.object(snapshot_module, '_admit_dense_host_bytes')

    def test_append_admits_the_exact_aggregate_and_reallocates_each_column_once(self):
        for storage in _STORAGES:
            # Spare capacity (detach only) and a full table (growth, which already detaches).
            for spare in (True, False):
                with self.subTest(storage=storage, spare=spare):
                    snap = _dense_snapshot(20, dense_storage=storage)
                    if spare:
                        _append(snap, 0)
                    frozen = snap.freeze()
                    before = _state(frozen)
                    names = [c for c in _DENSE_COLUMNS if getattr(snap, c) is not None]
                    old = {c: getattr(snap, c) for c in names}
                    with self._admissions() as admit, \
                            mock.patch.object(snapshot_module, '_grow', wraps=snapshot_module._grow) as grow:
                        uid = _append(snap, 1)
                    self.assertEqual(admit.call_count, 1)
                    self.assertEqual(admit.call_args.args[0], sum(getattr(snap, c).nbytes for c in names))
                    for c in names:
                        self.assertFalse(np.shares_memory(getattr(snap, c), old[c]))
                        self.assertNotIn(c, snap._shared)
                        self.assertEqual(getattr(snap, c).shape[0] > old[c].shape[0], not spare)
                        # A growing column goes straight from the shared array to its final one.
                        self.assertEqual(sum(call.args[0] is old[c] for call in grow.call_args_list), int(not spare))
                    self.assertEqual(uid, frozen._n)
                    self._assert_state(frozen, before)
                    with self._admissions() as admit:  # owned columns with capacity: no telemetry read
                        _append(snap, 2)
                    admit.assert_not_called()

    def test_rejected_append_leaves_live_and_frozen_views_intact(self):
        for storage in _STORAGES:
            for spare in (True, False):
                with self.subTest(storage=storage, spare=spare):
                    snap = _dense_snapshot(20, dense_storage=storage)
                    if spare:
                        _append(snap, 0)
                    frozen = snap.freeze()
                    live0, frozen0 = _state(snap), _state(frozen)
                    old = {c: getattr(snap, c) for c in (*_DENSE_COLUMNS, '_active')}
                    with self._ram_cap(), self.assertRaisesRegex(MemoryError, 'dense row append'):
                        _append(snap, 1)
                    for c, arr in old.items():
                        self.assertIs(getattr(snap, c), arr)
                    self._assert_state(snap, live0)
                    self._assert_state(frozen, frozen0)
                    self.assertEqual(_append(snap, 1), live0['_n'])  # still usable once RAM frees up
                    self._assert_state(frozen, frozen0)

    def test_rejected_rotation_leaves_live_and_frozen_views_intact(self):
        for storage in _STORAGES:
            with self.subTest(storage=storage):
                snap = _dense_snapshot(20, dense_storage=storage, retire=(3, 11))
                frozen = snap.freeze()
                live0, frozen0 = _state(snap), _state(frozen)
                # Direct call (admission precedes every mutation) and both transactional callers.
                with self._ram_cap():
                    with self.assertRaisesRegex(MemoryError, 'epoch rotation'):
                        snap._rotate_epoch_locked()
                    self._assert_state(snap, live0)
                    with self.assertRaisesRegex(MemoryError, 'epoch rotation'):
                        snap.apply_whitening()
                    self._assert_state(snap, live0)
                    with self.assertRaisesRegex(MemoryError, 'epoch rotation'):
                        snap.maintain(withdraw_sources=['s005'], rotate_epoch=True)
                    self._assert_state(snap, live0)
                self._assert_state(frozen, frozen0)
                snap.maintain(rotate_epoch=True)
                self.assertEqual(snap.epoch_id, live0['epoch_id'] + 1)
                self._assert_state(frozen, frozen0)

    def test_rotation_is_refused_before_the_active_row_ids_are_materialized(self):
        for storage in _STORAGES:
            with self.subTest(storage=storage):
                snap = _dense_snapshot(20, dense_storage=storage, retire=(3, 11))
                frozen = snap.freeze()
                live0, frozen0 = _state(snap), _state(frozen)
                with mock.patch.object(snapshot_module, '_admit_dense_host_bytes',
                                       side_effect=MemoryError('insufficient headroom')) as admit, \
                        mock.patch.object(np, 'flatnonzero', side_effect=AssertionError(
                            'flatnonzero entered before RAM admission')) as ids, \
                        self.assertRaisesRegex(MemoryError, 'insufficient headroom'):
                    snap._rotate_epoch_locked()
                ids.assert_not_called()
                self.assertEqual(admit.call_count, 1)
                self.assertEqual(admit.call_args.args[1], 'epoch rotation')
                self._assert_state(snap, live0)
                self._assert_state(frozen, frozen0)

    def test_active_and_moment_block_counts_match_the_materialized_ids(self):
        rng = np.random.default_rng(3)
        for leaf in (1, 2, 7, 128):
            parent = 16 * leaf
            n = 5 * parent + 2 * leaf + leaf // 2 + 1  # partial parent and, for leaf > 1, a partial leaf
            masks = {
                'empty': [], 'first row': [0], 'last row': [n - 1], 'tail': range(5 * parent, n),
                'parent edges': [parent - 1, parent, 3 * parent - 1, 3 * parent],
                'sparse': rng.choice(n, 9, replace=False), 'full': range(n),
            }
            for scan_rows in (1, 2 * parent, snapshot_module._ACTIVE_SCAN_ROWS):  # one / two / many parents
                for name, rows in masks.items():
                    for size in (n, 0) if name == 'empty' else (n,):
                        with self.subTest(leaf=leaf, scan_rows=scan_rows, mask=name, n=size):
                            snap = AtlasSnapshot.__new__(AtlasSnapshot)
                            snap._n, snap.moment_leaf_size, snap.enable_moments = size, leaf, True
                            snap._active = np.zeros(n + 50, dtype=bool)
                            snap._active[list(rows)] = True
                            snap._active[n:] = True  # spare capacity past `_n` is never counted
                            if size == 0:
                                snap._active[:] = True
                            act = np.flatnonzero(snap._active[:size])
                            leaves = np.unique(act // leaf)
                            want = 1 + leaves.size + np.unique(leaves // 16).size if act.size else 0
                            with mock.patch.object(snapshot_module, '_ACTIVE_SCAN_ROWS', scan_rows):
                                self.assertEqual(snap._count_active_and_moment_blocks(), (act.size, want))
                                snap.enable_moments = False
                                self.assertEqual(snap._count_active_and_moment_blocks(), (act.size, 0))

    def test_nonpositive_moment_leaf_size_is_refused_before_sizing(self):
        for leaf in (0, -1):
            with self.subTest(leaf=leaf):
                snap = _dense_snapshot(20)
                snap.enable_moments, snap.moment_leaf_size = True, leaf
                live0 = _state(snap)
                with mock.patch.object(snapshot_module, '_admit_dense_host_bytes') as admit, \
                        self.assertRaisesRegex(ValueError, 'moment_leaf_size must be positive'):
                    snap._rotate_epoch_locked()
                admit.assert_not_called()
                self._assert_state(snap, live0)
                snap.enable_moments = False  # the leaf size is irrelevant without moments
                self.assertEqual(snap._count_active_and_moment_blocks(), (20, 0))

    def test_oversized_moment_leaf_size_counts_one_leaf(self):
        snap = AtlasSnapshot.__new__(AtlasSnapshot)
        snap._n, snap.moment_leaf_size, snap.enable_moments = 1, 2**63, True
        snap._active = np.ones(1, dtype=bool)
        self.assertEqual(snap._count_active_and_moment_blocks(), (1, 3))  # root + parent + leaf

    def test_late_graph_view_rejection_leaves_a_direct_rotation_unapplied(self):
        for storage in _STORAGES:
            with self.subTest(storage=storage):
                snap = _dense_snapshot(20, dense_storage=storage, retire=(3, 11), max_degree=3)
                snap._rotate_epoch_locked()
                snap._own(*_DENSE_COLUMNS, '_p_epoch', '_p_dv')  # privately owned: in-place writes would leak
                snap._zcache = None
                self.assertGreater(int(snap._adj_len[:snap._n].sum()), 0)
                live0, attrs0 = _state(snap), dict(snap.__dict__)
                forest0 = _forest_cow(snap.moments)
                self.assertEqual(forest0[:3], (set(), False, False))  # privately owned as well
                self.assertTrue(forest0[-1])
                reached = []

                def reject(nbytes, label, **_):
                    reached.append(label)
                    raise RuntimeError('late RAM rejection')

                calls = (snap._rotate_epoch_locked, snap.apply_whitening,
                         lambda: snap.maintain(withdraw_sources=['s005'], rotate_epoch=True))
                for call in calls:
                    with self._admissions() as admit, \
                            mock.patch('atlas.gpu_guard.admit_host_ram_allocation', side_effect=reject), \
                            self.assertRaisesRegex(RuntimeError, 'late RAM rejection'):
                        call()
                    self.assertEqual(admit.call_args.args[1], 'epoch rotation')  # the first gate had passed
                    self._assert_state(snap, live0)
                    self.assertEqual(snap.__dict__.keys(), attrs0.keys())
                    for name, value in attrs0.items():
                        self.assertIs(snap.__dict__[name], value, name)
                    # maintain() edits moments before rotating, so its candidate must fork them: there only the
                    # share flags may flip, never the live forest's storage, counts or bytes.
                    skip = 3 if call is calls[-1] else 0
                    self.assertEqual(_forest_cow(snap.moments)[skip:], forest0[skip:])
                self.assertEqual(reached, ['active-row serving view gather'] * 3)
                snap._rotate_epoch_locked()  # still usable once RAM frees up
                self.assertEqual(snap.epoch_id, live0['epoch_id'] + 1)

    def _measured_rotation(self, snap):
        """(traced peak bytes, admitted bytes, projection arguments) of one real rotation: nothing is stubbed
        but the RAM telemetry gates."""
        real = snapshot_module._rotation_dense_peak_bytes
        with self._admissions() as admit, mock.patch('atlas.gpu_guard.admit_host_ram_allocation'), \
                mock.patch.object(snapshot_module, '_rotation_dense_peak_bytes', wraps=real) as project:
            tracemalloc.start()
            try:
                base = tracemalloc.get_traced_memory()[0]
                snap._rotate_epoch_locked()
                peak = tracemalloc.get_traced_memory()[1] - base
            finally:
                tracemalloc.stop()
        self.assertEqual(admit.call_count, 1)
        return peak, admit.call_args.args[0], project.call_args

    def test_admitted_rotation_peak_covers_the_measured_peak(self):
        _dense_snapshot(20, max_degree=2)._rotate_epoch_locked()  # one-time lazy imports are not workspace
        for storage in _STORAGES:
            for whiten in (None, 'median_ridge', 'oas'):
                for moments in (False, True):
                    with self.subTest(storage=storage, whiten=whiten, moments=moments):
                        snap = _dense_snapshot(600, dim=128, dense_storage=storage, moments=False, words=False)
                        snap.freeze()
                        snap.whiten, snap.whiten_shrinkage = whiten is not None, whiten or 'median_ridge'
                        snap.enable_moments = moments
                        with mock.patch.object(snapshot_module, '_DECODE_CHUNK_ROWS', 128):
                            peak, admitted, _ = self._measured_rotation(snap)
                        self.assertEqual(snap.moments is not None, moments)
                        self.assertEqual(snap.whiten_w0 is not None, whiten is not None)
                        self.assertLessEqual(peak, admitted)

    def test_admitted_peak_covers_the_real_moment_graph_and_zero_row_phases(self):
        _dense_snapshot(20, max_degree=2)._rotate_epoch_locked()  # one-time lazy imports are not workspace
        project = snapshot_module._rotation_dense_peak_bytes
        # Each case is dominated by one phase: dropping that phase from the projection must under-admit.
        cases = (
            ('moment fit', dict(n=128, dim=128, moment_features=128), {'moment_features': 0}),
            ('moment forest', dict(n=600, dim=64, moment_features=64, moment_leaf_size=2), {'moment_blocks': 0}),
            ('graph', dict(n=2000, dim=32, moments=False, max_degree=4), {'graph_topk': 0}),
        )
        for storage in _STORAGES:
            for name, kw, dropped in cases:
                with self.subTest(storage=storage, phase=name):
                    snap = _dense_snapshot(kw['n'], dense_storage=storage, words=False,
                                           **{k: v for k, v in kw.items() if k != 'n'})
                    snap.freeze()
                    peak, admitted, call = self._measured_rotation(snap)
                    self.assertLessEqual(peak, admitted)
                    self.assertGreater(peak, project(*call.args, **{**call.kwargs, **dropped}))
                    if name == 'graph':
                        self.assertGreater(int(snap._adj_len[:snap._n].sum()), 0)
                    else:
                        self.assertEqual(snap.moments.active_count, kw['n'])
        for graph in (False, True):
            with self.subTest(phase='zero-row fallback', graph=graph):
                n, dim = 1024, 256
                snap = _dense_snapshot(n, dim=dim, dense_storage='int8', zero=True, words=False, moments=graph,
                                       max_degree=2 if graph else 0)
                snap.freeze()
                peak, admitted, _ = self._measured_rotation(snap)
                self.assertFalse(snap._Zb[:n].any() or snap._Zb_inv[:n].any() or snap.mu_epoch.any())
                self.assertGreater(peak, n * dim * 40)  # the fallback normalization really ran
                self.assertLessEqual(peak, admitted)

    def test_admitted_int8_peak_covers_multi_block_and_high_dim_moment_rotations(self):
        _dense_snapshot(20, max_degree=2)._rotate_epoch_locked()  # one-time lazy imports are not workspace
        # (rows, dim, moment features, all-zero rows): codes kept past their block exceed each admission.
        for n, dim, features, zero in ((8192, 2048, 0, True), (1024, 2048, 48, False), (4096, 1536, 96, False)):
            with self.subTest(n=n, dim=dim, features=features):
                snap = _dense_snapshot(n, dim=dim, dense_storage='int8', zero=zero, words=False, moments=False)
                snap.enable_moments, snap.moment_features = features > 0, features
                snap.freeze()
                peak, admitted, _ = self._measured_rotation(snap)
                self.assertEqual(snap.moments is not None, features > 0)
                self.assertLessEqual(peak, admitted)

    def test_quantized_blocks_die_before_the_next_block_and_the_moment_fit(self):
        snap = _dense_snapshot(30, dense_storage='int8')
        refs, alive = [], []
        quantize, center = snapshot_module.quantize_unit_int8, AtlasSnapshot.center_matrix
        fit = snapshot_module.FixedPositiveRbfMap.fit

        def note():
            alive.append(sum(ref() is not None for ref in refs))

        def quantize_spy(z):
            out = quantize(z)
            refs.extend(weakref.ref(a) for a in out)
            return out

        def center_spy(self_, x):
            note()
            return center(self_, x)

        def fit_spy(*args, **kw):
            note()
            return fit(*args, **kw)

        with mock.patch.object(snapshot_module, '_DECODE_CHUNK_ROWS', 7), \
                mock.patch.object(snapshot_module, 'quantize_unit_int8', quantize_spy), \
                mock.patch.object(AtlasSnapshot, 'center_matrix', center_spy), \
                mock.patch.object(snapshot_module.FixedPositiveRbfMap, 'fit', fit_spy):
            snap._rotate_epoch_locked()
        self.assertEqual(len(refs), 10)  # codes + inverse norms of five blocks
        self.assertEqual(alive, [0] * 6)  # five centering blocks, then the moment fit


class TestChunkedRotationParity(unittest.TestCase):
    @staticmethod
    def _reference(snap):
        """The epoch parameters and centered rows computed from ONE materialized active matrix."""
        ref = snap._fork_mutable()
        act = np.flatnonzero(ref._active[:ref._n])
        X = ref._decode_x_rows(act, dtype=np.float64 if ref._is_q8 else np.float32)
        ref._fit_epoch_center(X)
        Z = ref.center_matrix(X)
        if ref._is_q8:
            Z = snapshot_module.dequantize_unit_int8(*snapshot_module.quantize_unit_int8(Z))
        return ref, act, X.sum(axis=0, dtype=np.float64), Z

    def test_multi_chunk_rotation_matches_the_materialized_fit(self):
        for storage in _STORAGES:
            for whiten in (None, 'median_ridge', 'oas'):
                for same in (False, True):
                    with self.subTest(storage=storage, whiten=whiten, same=same):
                        snap = _dense_snapshot(60, dense_storage=storage, same=same, retire=range(0, 60, 9))
                        snap.whiten, snap.whiten_shrinkage = whiten is not None, whiten or 'median_ridge'
                        with mock.patch.object(snapshot_module, '_WHITEN_FIT_CHUNK_ROWS', 11):
                            ref, act, live_sum, Z = self._reference(snap)
                        retired = np.flatnonzero(~snap._active[:snap._n])
                        self.assertGreater(retired.size, 0)
                        old_rows = np.array(snap._z_epoch[retired])
                        chunks, fit_chunks, sink = [], [], []
                        decode = AtlasSnapshot._decode_x_rows
                        fit = snapshot_module.fit_shrinkage_whitener
                        sink.append(chunks)

                        def spy(self_, idx, **kw):
                            sink[-1].append(len(idx))
                            return decode(self_, idx, **kw)

                        def fit_spy(X, **kw):
                            sink.append(fit_chunks)
                            try:
                                return fit(X, **kw)
                            finally:
                                sink.pop()

                        with mock.patch.object(snapshot_module, '_DECODE_CHUNK_ROWS', 7), \
                                mock.patch.object(snapshot_module, '_WHITEN_FIT_CHUNK_ROWS', 11), \
                                mock.patch.object(snapshot_module, 'fit_shrinkage_whitener', fit_spy), \
                                mock.patch.object(AtlasSnapshot, '_decode_x_rows', spy):
                            snap._rotate_epoch_locked()
                        self.assertEqual(max(chunks), 7)
                        # The whitener's two passes (mean, scatter) stream exactly the admitted row chunk.
                        fitted = whiten is not None and not (same and storage == 'int8')
                        self.assertEqual(act.size, 53)
                        self.assertEqual(fit_chunks, [11, 11, 11, 11, 9] * 2 if fitted else [])
                        # Row-order folding keeps the epoch mean, whitener and live sum bit-identical.
                        np.testing.assert_array_equal(snap.mu_epoch, ref.mu_epoch)
                        np.testing.assert_array_equal(snap._live_x_sum, live_sum)
                        self.assertEqual(snap.whiten_w0 is None, ref.whiten_w0 is None)
                        if ref.whiten_w0 is not None:
                            np.testing.assert_array_equal(snap.whiten_w0, ref.whiten_w0)
                        if same and storage == 'int8':  # degenerate epoch: no centering direction
                            self.assertFalse(snap.mu_epoch.any())
                            self.assertIsNone(snap.whiten_w0)
                        if whiten is None:
                            np.testing.assert_array_equal(snap._z_epoch[act], Z)
                        else:  # gemm rounding may depend on the block's row count
                            np.testing.assert_allclose(snap._z_epoch[act], Z, rtol=0, atol=1e-2 if (
                                storage == 'int8') else 1e-5)
                        np.testing.assert_array_equal(snap._z_epoch[retired], old_rows)  # frozen rows kept

    def test_z_matrix_is_materialized_only_for_moments(self):
        for storage in _STORAGES:
            for moments in (False, True):
                with self.subTest(storage=storage, moments=moments):
                    snap = _dense_snapshot(30, dense_storage=storage, moments=moments, retire=(4,))
                    # A direct rotation works on a copy-on-write fork: these columns are copied or rebuilt.
                    detach = sum(getattr(snap, c).nbytes for c in (
                        '_Zb', '_Zb_inv', '_p_epoch', '_p_dv', '_adj_dst', '_adj_w', '_adj_len')
                        if getattr(snap, c) is not None)
                    with mock.patch.object(snapshot_module, '_admit_dense_host_bytes') as admit, \
                            mock.patch.object(snapshot_module.FixedPositiveRbfMap, 'fit',
                                              wraps=snapshot_module.FixedPositiveRbfMap.fit) as fit:
                        snap._rotate_epoch_locked()
                    self.assertEqual(fit.call_count, int(moments))
                    self.assertEqual(admit.call_args_list[0].args[0], snapshot_module._rotation_dense_peak_bytes(
                        29, snap.dim, detach=detach, whiten=False, n_total=30, q8=storage == 'int8',
                        moment_features=snap.moment_features if moments else 0,
                        moment_blocks=3 if moments else 0))  # root + one parent + one leaf
                    if moments:
                        np.testing.assert_array_equal(
                            fit.call_args.args[0], snap._z_epoch[np.flatnonzero(snap._active[:snap._n])])


if __name__ == '__main__':
    unittest.main()
