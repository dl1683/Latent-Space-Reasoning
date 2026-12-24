"""Focused source-boundary regressions for snapshot row/callback isolation."""
import contextlib
import gc
import hashlib
import itertools
import json
import tempfile
import time
import unittest
import tracemalloc
import weakref
import zlib
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import atlas.quant as quant_module
import atlas.snapshot as snapshot_module
from atlas.chunk import RawUnit
from atlas.embed import HashingEncoder
from atlas.engine import Atlas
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
    def _assert_state(self, snap, before, *, state=_state):
        after = state(snap)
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
                        snap.maintain(rotate_epoch=True)
                    self._assert_state(snap, live0)
                    with self.assertRaisesRegex(MemoryError, 'maintenance commit'):  # retires a unit first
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



class _TableEncoder:
    """Batch-invariant encoder without workspace of its own: each text maps to rows of a fixed table, with
    non-unit norms. `alias` returns `routing[i:i+1]` views as multivectors; `zero` returns all-zero rows."""

    def __init__(self, dim=16, *, spans=4, alias=False, zero=False, same=False):
        self.dim, self.model_id, self.spans, self.alias = dim, f'table:{dim}', spans, alias
        self.table = np.random.default_rng(5).standard_normal((67, dim)).astype(np.float32) * 3.0
        if same:
            self.table[:] = self.table[0]
        if zero:
            self.table[:] = 0.0
        self.calls = []

    def encode_units(self, texts, *, max_subspans=4):
        self.calls.append(len(texts))
        routing, mvs = np.empty((len(texts), self.dim), dtype=np.float32), []
        for i, t in enumerate(texts):
            h = zlib.crc32(t.encode())
            routing[i] = self.table[h % 67]
            if self.alias:
                mvs.append(routing[i:i + 1])
                continue
            m = 1 + h % min(self.spans, max_subspans) if self.spans > 1 else 1
            if self.spans == max_subspans > 4:  # peak tests: every unit carries the admitted maximum
                m = max_subspans
            mv = np.empty((m, self.dim), dtype=np.float32)
            for k in range(m):
                mv[k] = self.table[(h + k) % 67]
            mvs.append(mv)
        return routing, mvs


class _CopyingEncoder(_TableEncoder):
    """The unaliased twin of an aliasing encoder."""

    def encode_units(self, texts, *, max_subspans=4):
        routing, mvs = super().encode_units(texts, max_subspans=max_subspans)
        return routing, [mv.copy() for mv in mvs]


def _dots(ids, body=b'.'):
    """Token-free one-unit sources."""
    return [(f's{i:04d}', body) for i in ids]


def _staged_state(snap):
    """`_state` plus multivectors, offsets and moments; without the per-instance uuid."""
    out, n = _state(snap), snap._n
    del out['generation_instance_id'], out['shared']
    out['_mv_off'] = np.array(snap._mv_off[:n + 1])
    out['_mvq'], out['_mvs'] = (np.array(a[:int(snap._mv_off[n])]) for a in (snap._mvq, snap._mvs))
    if snap.moments is not None:
        for b, m in snap.moments._blocks.items():
            out[f'moment {b}'] = np.concatenate([m.total.ravel(), m.mass, [m.count]])
    return out


def _committed_state(snap):
    """`_state` plus the multivector, reuse-key and provenance tables a rolled-back maintain must not touch."""
    out, n = _state(snap), snap._n
    out['_mv_off'] = np.array(snap._mv_off[:n + 1])
    out['_mvq'], out['_mvs'] = (np.array(a[:int(snap._mv_off[n])]) for a in (snap._mvq, snap._mvs))
    out['reuse_keys'] = None if snap._reuse_keys is None else np.array(snap._reuse_keys)
    out['census'] = {sid: dict(e) for sid, e in snap.source_census.items()}
    out['line_hashes'] = dict(snap._active_line_hashes)
    out['retired'] = [list(row) for row in snap.retired_occurrences]
    out['next_occurrence_id'] = snap.next_occurrence_id
    out['source_to_units'] = {sid: list(uids) for sid, uids in snap.source_to_units.items()}
    return out


class TestUnitStaging(unittest.TestCase):
    _assert_state = TestDenseRamAdmission._assert_state

    @staticmethod
    def _chunks(rows):
        return mock.patch.object(snapshot_module, '_DECODE_CHUNK_ROWS', rows)

    @staticmethod
    def _refuse(gate=None):
        """Refuse every admission, or only the one labelled `gate`."""
        def admit(nbytes, label):
            if gate in (None, label):
                raise MemoryError('insufficient headroom')

        return mock.patch.object(snapshot_module, '_admit_dense_host_bytes', side_effect=admit)

    @staticmethod
    def _build(enc, n, body=b'.', **kw):
        return AtlasSnapshot.build_from_sources(_dots(range(n), body), enc, **kw)

    @staticmethod
    def _spy(enc):
        """Record batch sizes on the instance: its exact type, hence its reuse eligibility, is kept."""
        return mock.patch.object(enc, 'encode_units', wraps=enc.encode_units)

    # -- admission before encoding -----------------------------------------------------------------

    def _assert_refused(self, admit, encode, gates=('unit staging',)):
        encode.assert_not_called()
        self.assertEqual([c.args[1] for c in admit.call_args_list], list(gates))
        self.assertGreater(admit.call_args.args[0], 0)

    def test_refused_build_never_encodes(self):
        for storage in _STORAGES:
            with self.subTest(storage=storage):
                enc = HashingEncoder(dim=16)
                with self._refuse() as admit, self._spy(enc) as encode, \
                        self.assertRaisesRegex(MemoryError, 'insufficient headroom'):
                    self._build(enc, 20, dense_storage=storage)
                self._assert_refused(admit, encode)

    def test_refused_maintain_never_encodes_or_stages(self):
        # Reuse needs FP32 keys, so INT8 storage only ever has the all-miss case.
        cases = (('fp32', 'all-miss', range(20, 30), 10), ('fp32', 'mixed-hit', range(15, 25), 5),
                 ('fp32', 'all-hit', range(5, 15), 0), ('int8', 'all-miss', range(15, 25), 10))
        for storage, name, ids, misses in cases:
            with self.subTest(storage=storage, case=name):
                enc = HashingEncoder(dim=16)
                snap = self._build(enc, 20, dense_storage=storage)
                frozen = snap.freeze()
                live0, frozen0 = _state(snap), _state(frozen)
                project = mock.patch.object(snapshot_module, '_staging_encode_peak_bytes',
                                            wraps=snapshot_module._staging_encode_peak_bytes)
                with self._refuse('unit staging') as admit, self._spy(enc) as encode, project as sized, \
                        mock.patch.object(np, 'empty', side_effect=AssertionError('staged before admission')), \
                        self.assertRaisesRegex(MemoryError, 'insufficient headroom'):
                    snap.maintain(add_or_edit_sources=_dots(ids), encoder=enc)
                self._assert_refused(admit, encode, ('reuse lookup',) * (storage == 'fp32') + ('unit staging',))
                self.assertEqual(sized.call_args.args[:2], (10, misses))
                self._assert_state(snap, live0)
                self._assert_state(frozen, frozen0)
                with self._spy(enc) as encode:  # still usable once RAM frees up
                    snap.maintain(add_or_edit_sources=_dots(ids), encoder=enc)
                self.assertEqual([len(c.args[0]) for c in encode.call_args_list], [misses] if misses else [])
                self._assert_state(frozen, frozen0)

    def test_withdraw_only_maintain_is_a_commit_and_not_a_staging_admission(self):
        for storage in _STORAGES:
            with self.subTest(storage=storage):
                snap = self._build(HashingEncoder(dim=16), 5, dense_storage=storage)
                live0 = _committed_state(snap)
                with mock.patch.object(snapshot_module, '_staging_encode_peak_bytes',
                                       side_effect=AssertionError('encoding was sized')):
                    with self._refuse() as admit, self.assertRaisesRegex(MemoryError, 'insufficient headroom'):
                        snap.maintain(withdraw_sources=['s0001'])
                    self.assertEqual([c.args[1] for c in admit.call_args_list], ['maintenance commit'])
                    self._assert_state(snap, live0, state=_committed_state)
                    self.assertEqual(snap.maintain(withdraw_sources=['s0001']).retired_units, 1)
                    with self._refuse() as admit:  # nothing observed or withdrawn: nothing to admit
                        snap.maintain()
                    admit.assert_not_called()

    def test_commit_without_new_units_never_charges_untouched_columns(self):
        for storage in _STORAGES:
            with self.subTest(storage=storage):
                snap = self._build(_TableEncoder(2048), 600, dense_storage=storage, enable_moments=False, max_degree=0)
                view = snap.freeze()  # shares, and write-protects, every dense column
                for edit in ({'empty_sources': ['e']}, {'withdraw_sources': ['s0001']}):
                    with TestDenseRamAdmission._admissions() as admit:
                        snap.maintain(**edit)
                    self.assertEqual(admit.call_count, 1)
                    self.assertLess(admit.call_args.args[0], snap._X.nbytes)
                    self.assertIs(snap._X, view._X)

    # -- reuse lookup ------------------------------------------------------------------------------

    def test_reuse_lookup_is_refused_before_any_index_is_built(self):
        for name, ids in (('mixed-hit', range(15, 25)), ('all-hit', range(5, 15)), ('all-miss', range(20, 30))):
            with self.subTest(case=name):
                enc = HashingEncoder(dim=16)
                snap = self._build(enc, 20)
                self.assertTrue(snap._reuse_keys.any(axis=1).all())
                frozen = snap.freeze()
                live0, frozen0 = _committed_state(snap), _committed_state(frozen)
                need = snapshot_module._reuse_lookup_peak_bytes(20, 10)
                built = AssertionError('indexed before admission')
                with self._headroom(need - 4096), self._spy(enc) as encode, \
                        mock.patch.object(np, 'flatnonzero', side_effect=built) as ids_built, \
                        mock.patch.object(snapshot_module, '_reuse_hits', side_effect=built) as lookup, \
                        mock.patch.object(snapshot_module, '_unit_reuse_keys', side_effect=built) as keyed, \
                        self.assertRaisesRegex(MemoryError, 'reuse lookup needs'):
                    snap.maintain(add_or_edit_sources=_dots(ids), encoder=enc)
                for spy in (encode, ids_built, lookup, keyed):
                    spy.assert_not_called()
                self._assert_state(snap, live0, state=_committed_state)
                self._assert_state(frozen, frozen0, state=_committed_state)
                # Just enough headroom for the lookup alone reaches the next gate, still before any encoding.
                with self._headroom(need + 4096), self._spy(enc) as encode, \
                        self.assertRaisesRegex(MemoryError, 'unit staging needs'):
                    snap.maintain(add_or_edit_sources=_dots(ids), encoder=enc)
                encode.assert_not_called()
                self._assert_state(snap, live0, state=_committed_state)

    def test_calls_without_eligible_reuse_never_index_the_active_rows(self):
        edits = (('no-op', {}, 0), ('withdraw-only', {'withdraw_sources': ['s0003', 's0011']}, 0),
                 ('empty-only', {'empty_sources': ['s0003']}, 0), ('add', {'add_or_edit_sources': _dots(range(15, 25))}, 10))
        for storage in _STORAGES:
            for name, edit, staged in edits:
                if storage == 'fp32' and staged:
                    continue  # eligible
                with self.subTest(storage=storage, edit=name):
                    enc = HashingEncoder(dim=16)
                    snap = self._build(enc, 20, dense_storage=storage, max_degree=0)
                    self.assertEqual(snap._reuse_keys is not None, storage == 'fp32')
                    keys = {} if storage == 'int8' else {
                        uid: k.tobytes() for uid, k in zip(sorted(snap.active_ids), snap._reuse_keys)}
                    with mock.patch.object(np, 'flatnonzero', wraps=np.flatnonzero) as ids_built, \
                            mock.patch.object(snapshot_module, '_reuse_hits') as lookup, \
                            TestDenseRamAdmission._admissions() as admit:
                        report = snap.maintain(encoder=enc, **edit)
                    if staged:  # quantizing the admitted staged chunk scans its own row mask, never the table's
                        self.assertLessEqual({c.args[0].shape for c in ids_built.call_args_list}, {(staged,)})
                        with mock.patch.object(np, 'flatnonzero', side_effect=AssertionError('indexed')), \
                                self._refuse('unit staging'), self.assertRaisesRegex(MemoryError, 'headroom'):
                            snap.maintain(encoder=enc, **edit)
                    else:
                        ids_built.assert_not_called()
                    lookup.assert_not_called()
                    self.assertNotIn('reuse lookup', [c.args[1] for c in admit.call_args_list])
                    self.assertEqual(report.added_units, staged)
                    if storage == 'fp32':  # the surviving rows keep their own keys
                        self.assertEqual([k.tobytes() for k in snap._reuse_keys],
                                         [keys[uid] for uid in sorted(snap.active_ids)])
        for name, enc in (('unkeyed table', _TableEncoder()), ('empty table', HashingEncoder(dim=16))):
            with self.subTest(case=name):
                snap = self._build(enc, 20 if name == 'unkeyed table' else 0, max_degree=0)
                with mock.patch.object(np, 'flatnonzero', wraps=np.flatnonzero) as ids_built:
                    snap.maintain(add_or_edit_sources=_dots(range(5)), encoder=enc)
                ids_built.assert_not_called()

    def test_block_scans_match_the_materialized_index(self):
        rng = np.random.default_rng(3)
        for step in (1, 7, 64, 4096):
            with self.subTest(step=step), mock.patch.object(snapshot_module, '_ACTIVE_SCAN_ROWS', step):
                active = rng.random(300) < 0.6
                active[64:128] = False  # whole blocks without an active row
                uids = np.flatnonzero(active)
                keys = rng.integers(0, 256, (uids.size, 32), dtype=np.uint8)
                keys[5], keys[40], keys[60] = 0, keys[20], keys[20]  # unkeyed; duplicates
                staged = np.concatenate([keys[[20, 5, 0, 20, -1]], rng.integers(0, 256, (3, 32), dtype=np.uint8)])
                staged[5, :8] = keys[7, :8]  # an equal prefix is not an equal key
                index = {k.tobytes(): int(uid) for k, uid in zip(keys, uids) if k.any()}
                want = {i: index[k.tobytes()] for i, k in enumerate(staged) if k.tobytes() in index}
                self.assertEqual(sorted(want), [0, 2, 3, 4])
                self.assertEqual(snapshot_module._reuse_hits(active, keys, staged), want)
                self.assertEqual(snapshot_module._reuse_hits(active, keys, np.zeros((2, 32), dtype=np.uint8)), {})
                retired = rng.permutation(uids)[:50].tolist()
                after = active.copy()
                after[retired] = False
                np.testing.assert_array_equal(
                    snapshot_module._surviving_reuse_keys(active, after, keys), keys[after[uids]])

    def test_mixed_hit_maintain_matches_a_full_re_encode(self):
        for degree in (0, 3):
            with self.subTest(max_degree=degree):
                snaps, encoded = [], []
                for lookup in (True, False):
                    enc = HashingEncoder(dim=16)
                    snap = self._build(enc, 40, b'w1 x', max_degree=degree)
                    snap.maintain(withdraw_sources=['s0002', 's0017'])  # table rows no longer equal unit ids
                    edits = _dots(range(10, 30), b'w1 x') + _dots(range(30, 35), b'w2 y') + _dots(range(40, 45), b'w1 x')
                    with mock.patch.object(snapshot_module, '_REUSE_LOOKUP', lookup), \
                            mock.patch.object(snapshot_module, '_ACTIVE_SCAN_ROWS', 7), self._spy(enc) as encode:
                        snap.maintain(add_or_edit_sources=edits, encoder=enc)
                    encoded.append(sum(len(c.args[0]) for c in encode.call_args_list))
                    snaps.append(snap)
                # 19 of 20 unchanged sources are still active; five are edited, five and the withdrawn one are new.
                self.assertEqual(encoded, [11, 30])
                reused, fresh = snaps
                for state in (_staged_state, _committed_state):
                    a, b = state(reused), state(fresh)
                    for out in (a, b):
                        out.pop('generation_instance_id', None)
                        out.pop('shared', None)
                    self._assert_same(a, b)
                for uid in sorted(fresh.active_ids):
                    self.assertEqual(reused.get_row(uid), fresh.get_row(uid))
                    self.assertEqual(reused._pointer_at(uid), fresh._pointer_at(uid))
                for query in ('w1 x', 'w2 y'):
                    got, want = (Atlas(snap, enc).orient(query, k=5) for snap in snaps)
                    self.assertTrue(want.pointers)
                    self.assertEqual(got.pointers, want.pointers)
                    self.assertEqual(list(got.pointer_scores), list(want.pointer_scores))

    # -- chunked encoding --------------------------------------------------------------------------

    def test_later_chunk_failure_leaves_live_and_frozen_snapshots_untouched(self):
        def fail(routing, mvs):
            raise RuntimeError('chunk two failed')

        wide = np.ones((5, 16), dtype=np.float32)
        faults = {
            'encoder error': (fail, RuntimeError, 'chunk two failed'),
            'missing row': (lambda r, m: (r[:-1], m), ValueError, 'mismatched unit vector counts'),
            'missing multivector': (lambda r, m: (r, m[:-1]), ValueError, 'mismatched unit vector counts'),
            'routing dim': (lambda r, m: (r[:, :-1], m), ValueError, 'routing vectors of shape'),
            'no sub-span': (lambda r, m: (r, [m[0][:0], *m[1:]]), ValueError, 'multivector of shape'),
            'extra sub-spans': (lambda r, m: (r, [wide, *m[1:]]), ValueError, 'multivector of shape'),
            'sub-span dim': (lambda r, m: (r, [m[0][:, :-1], *m[1:]]), ValueError, 'multivector of shape'),
        }
        for storage in _STORAGES:
            for name, (fault, error, message) in faults.items():
                with self.subTest(storage=storage, fault=name), self._chunks(4):
                    enc = _TableEncoder()
                    snap = self._build(enc, 10, dense_storage=storage)
                    self.assertIsNotNone(snap.moments)
                    frozen = snap.freeze()
                    live0, frozen0, forest0 = _committed_state(snap), _committed_state(frozen), _forest_cow(snap.moments)
                    self.assertEqual(forest0[:3], (set(), False, False))
                    real, calls = enc.encode_units, []

                    def second_fails(texts, **kw):
                        calls.append(len(texts))
                        out = real(texts, **kw)
                        return fault(*out) if len(calls) == 2 else out

                    with mock.patch.object(enc, 'encode_units', second_fails):
                        with self.assertRaisesRegex(error, message):
                            snap.maintain(add_or_edit_sources=_dots(range(5, 17)), encoder=enc)
                        self.assertEqual(calls, [4, 4])  # of three chunks
                        self._assert_state(snap, live0, state=_committed_state)
                        self._assert_state(frozen, frozen0, state=_committed_state)
                        self.assertEqual(_forest_cow(snap.moments), forest0)
                        calls.clear()
                        with self.assertRaisesRegex(error, message):
                            self._build(enc, 12, dense_storage=storage)

    def test_failure_after_the_moment_writes_leaves_the_live_moments_intact(self):
        for storage in _STORAGES:
            for edit in ({'add_or_edit_sources': _dots(range(5, 12), b'!')}, {'withdraw_sources': ['s0003']}):
                with self.subTest(storage=storage, edit=next(iter(edit))):
                    enc = _TableEncoder()
                    snap = self._build(enc, 10, dense_storage=storage)
                    live0, forest0 = _committed_state(snap), _forest_cow(snap.moments)
                    with mock.patch.object(AtlasSnapshot, '_apply_provenance', side_effect=RuntimeError('late')), \
                            self.assertRaisesRegex(RuntimeError, 'late'):
                        snap.maintain(encoder=enc, **edit)
                    self._assert_state(snap, live0, state=_committed_state)
                    self.assertEqual(_forest_cow(snap.moments)[3:], forest0[3:])  # storage and values

    def test_built_multivectors_are_staged_in_the_adopted_columns(self):
        for storage in _STORAGES:
            for spans in (1, 4):
                with self.subTest(storage=storage, spans=spans), self._chunks(7):
                    staged, grown = [], []
                    cls, grow = snapshot_module._StagedMultivecs, snapshot_module._grow

                    def stage(*args):
                        staged.append(cls(*args))
                        return staged[-1]

                    def grow_spy(arr, need, fill=0):
                        out = grow(arr, need, fill)
                        if out is not arr:
                            grown.append(id(arr))
                        return out

                    enc = _TableEncoder(spans=spans)
                    with mock.patch.object(snapshot_module, '_StagedMultivecs', stage), \
                            mock.patch.object(snapshot_module, '_grow', grow_spy):
                        snap = self._build(enc, 30, dense_storage=storage)
                    (mv,) = staged
                    for column, source in ((snap._mvq, mv.q), (snap._mvs, mv.s), (snap._mv_off, mv.off)):
                        self.assertIs(column, source)
                        self.assertNotIn(id(column), grown)
                    self.assertEqual(snap._mvq.shape[0], int(snap._mv_off[30]))  # no spare rows kept
                    _, mvs = enc.encode_units([f's{i:04d}\n.' for i in range(30)])
                    for uid, rows in enumerate(mvs):
                        q, scale = snapshot_module.quantize_multivec(rows)
                        np.testing.assert_array_equal(snap._mv_q[uid], q)
                        np.testing.assert_array_equal(snap._mv_s[uid], scale)

    def test_each_decoded_block_dies_before_the_next_is_fetched(self):
        refs, alive = [], []

        class Rows:
            shape = (30, 16)

            def __getitem__(self, rows):
                alive.append(sum(ref() is not None for ref in refs))
                block = np.random.default_rng(rows.start).standard_normal((len(range(30)[rows]), 16))
                refs.append(weakref.ref(block))
                return block

        self.assertEqual(snapshot_module._sum_rows_f64(Rows(), chunk_size=7).shape, (16,))
        self.assertEqual(alive, [0] * 5)
        # The epoch fit derives a centered FP64 block from each one: none may survive into the next decode.
        snap = self._build(_TableEncoder(), 30, dense_storage='int8')
        rows, norm, decode = snapshot_module._ActiveRawRows(snap, np.arange(30)), np.linalg.norm, snap._decode_x_rows
        refs.clear()
        alive.clear()

        def norm_spy(block, *args, **kw):
            refs.append(weakref.ref(block))
            return norm(block, *args, **kw)

        def decode_spy(idx, **kw):
            alive.append(sum(ref() is not None for ref in refs))
            block = decode(idx, **kw)
            refs.append(weakref.ref(block))
            return block

        with self._chunks(7), mock.patch.object(np.linalg, 'norm', norm_spy), \
                mock.patch.object(snap, '_decode_x_rows', decode_spy):
            snap._fit_epoch_center(rows)
        self.assertEqual(alive, [0] * 10)  # five blocks summed, then five measured

    def test_batch_size_flip_between_chunks_aborts_the_whole_transaction(self):
        for storage in _STORAGES:
            with self.subTest(storage=storage), self._chunks(4):
                enc, gen = _TableEncoder(), [0]
                snap = self._build(enc, 10, dense_storage=storage)
                live0, real = _state(snap), enc.encode_units

                def flip(texts, **kw):
                    calls.append(len(texts))
                    gen[0] += len(calls) == 2  # only while the second chunk runs
                    return real(texts, **kw)

                state = lambda e, fingerprint: (fingerprint(e), gen[0])  # noqa: E731
                with mock.patch.object(snapshot_module, '_encoder_batch_gen', lambda e: gen[0]), \
                        mock.patch.object(snapshot_module, '_encoder_tx_state', state), \
                        mock.patch.object(enc, 'encode_units', flip):
                    calls = []
                    with self.assertRaisesRegex(ValueError, 'ambient precision drift'):
                        snap.maintain(add_or_edit_sources=_dots(range(5, 17)), encoder=enc)
                    self.assertEqual(calls, [4, 4, 4])
                    self._assert_state(snap, live0)
                    calls = []
                    with self.assertRaisesRegex(ValueError, 'ambient precision drift'):
                        self._build(enc, 12, dense_storage=storage)
                    self.assertEqual(calls, [4, 4, 4])

    def test_aliased_multivectors_are_quantized_before_normalization(self):
        for storage in _STORAGES:
            with self.subTest(storage=storage), self._chunks(4):
                snaps = []
                for cls in (_TableEncoder, _CopyingEncoder):
                    enc = cls(alias=True)
                    snap = self._build(enc, 10, dense_storage=storage)
                    snap.maintain(add_or_edit_sources=_dots(range(8, 18)), encoder=enc)
                    snaps.append(snap)
                got, want = map(_staged_state, snaps)
                self._assert_same(got, want)
                # Against the encoder's own rows: codes of the UNnormalized view, normalized X.
                ids = [*range(10), *range(8, 18)]
                routing, _ = enc.encode_units([f's{i:04d}\n.' for i in ids])
                unit = routing / np.linalg.norm(routing, axis=1, keepdims=True)
                for uid, row in enumerate(routing):
                    q, scale = snapshot_module.quantize_multivec(row)
                    np.testing.assert_array_equal(snaps[0]._mv_q[uid], q)
                    np.testing.assert_array_equal(snaps[0]._mv_s[uid], scale)
                want_x = unit if storage == 'fp32' else snapshot_module.quantize_unit_int8(unit)[0]
                np.testing.assert_array_equal(snaps[0]._X[:20], want_x)

    def _assert_same(self, got, want, *, atol=None):
        self.assertEqual(got.keys(), want.keys())
        for name, value in want.items():
            with self.subTest(field=name):
                if not isinstance(value, np.ndarray):
                    self.assertEqual(got[name], value)
                elif atol is None or value.dtype.kind != 'f':
                    np.testing.assert_array_equal(got[name], value)
                else:
                    np.testing.assert_allclose(got[name], value, rtol=0, atol=atol)

    # -- parity ------------------------------------------------------------------------------------

    def test_chunked_build_matches_the_materialized_precomputed_build(self):
        n = 30
        for storage in _STORAGES:
            for variant in ({}, {'zero': True}, {'same': True}):
                for whiten in (False, True):
                    with self.subTest(storage=storage, whiten=whiten, **variant):
                        enc = _TableEncoder(**variant)
                        # INT8 graph scoring already takes its column block from the chunk size, so only its
                        # dot-product rounding would differ: compare that graph at equal chunks below.
                        kw = dict(dense_storage=storage, whiten=whiten, max_degree=3 if storage == 'fp32' else 0)
                        units = [snapshot_module.chunk_bytes(sid, data)[0] for sid, data in _dots(range(n), b'w1 x')]
                        routing, mvs = enc.encode_units([f'{u.source_id}\n{u.text}' for u in units])
                        want = AtlasSnapshot.build_from_precomputed(
                            units, routing, mvs, tokenizer_version=3, redacted_text_provenance=True,
                            encoder_id=enc.model_id, include_source_context=True, **kw)
                        enc.calls.clear()
                        with self._chunks(7):
                            got = self._build(enc, n, b'w1 x', **kw)
                        self.assertEqual(enc.calls, [7, 7, 7, 7, 2])
                        self.assertEqual(got.whiten_w0 is None, want.whiten_w0 is None)
                        if not whiten:
                            self._assert_same(_staged_state(got), _staged_state(want))
                            continue
                        # Everything before the whitened centering is bit-identical; gemm rounding may depend on
                        # the block's row count (the rotation parity tolerance).
                        for name in ('_X', '_X_inv', 'mu_epoch', '_live_x_sum', 'whiten_w0', '_mvq', '_mvs'):
                            if getattr(want, name) is not None:
                                np.testing.assert_array_equal(getattr(got, name)[:n], getattr(want, name)[:n])
                        np.testing.assert_allclose(got._z_epoch, want._z_epoch, rtol=0,
                                                   atol=1e-2 if storage == 'int8' else 1e-5)

    def test_int8_build_graph_matches_the_precomputed_build(self):
        enc = _TableEncoder()
        units = [snapshot_module.chunk_bytes(sid, data)[0] for sid, data in _dots(range(30), b'w1 x')]
        routing, mvs = enc.encode_units([f'{u.source_id}\n{u.text}' for u in units])
        kw = dict(dense_storage='int8', max_degree=3)
        want = AtlasSnapshot.build_from_precomputed(
            units, routing, mvs, tokenizer_version=3, redacted_text_provenance=True, encoder_id=enc.model_id,
            include_source_context=True, **kw)
        self.assertGreater(int(want._adj_len.sum()), 0)
        self._assert_same(_staged_state(self._build(enc, 30, b'w1 x', **kw)), _staged_state(want))

    def test_live_sum_matches_past_one_partial_sum_block(self):
        codes, inv = snapshot_module.quantize_unit_int8(
            np.random.default_rng(2).standard_normal((9000, 3)).astype(np.float32))
        snap = AtlasSnapshot(dim=3, dense_storage='int8')
        snap._X, snap._X_inv = codes, inv
        rows = snapshot_module._ActiveRawRows(snap, np.arange(9000))
        want = snapshot_module._sum_rows_f64(snapshot_module.dequantize_unit_int8(codes, inv, dtype=np.float64))
        for step in (4096, 1000, 7000):
            with self.subTest(step=step), self._chunks(step):
                np.testing.assert_array_equal(snapshot_module._sum_rows_f64_streamed(rows), want)

    def test_chunked_maintain_matches_one_chunk_and_the_direct_formulas(self):
        cases = (('all-miss', range(20, 40), 20), ('mixed-hit', range(10, 30), 10), ('all-hit', range(20), 0))
        for storage in _STORAGES:
            for whiten in (False, True):
                for name, ids, misses in cases:
                    for zero in (False, True) if misses == 20 else (False,):
                        with self.subTest(storage=storage, whiten=whiten, case=name, zero=zero):
                            snaps = []
                            for step in (4096, 7):
                                # Reuse needs the built-in class and FP32; INT8 re-encodes every unit.
                                enc = _TableEncoder(zero=True) if zero else HashingEncoder(dim=16)
                                snap = self._build(enc, 20, b'w1 x', dense_storage=storage, whiten=whiten,
                                                   max_degree=3 if storage == 'fp32' else 0)
                                with self._chunks(step), self._spy(enc) as encode:
                                    snap.maintain(add_or_edit_sources=_dots(ids, b'w1 x'), encoder=enc)
                                want = 20 if storage == 'int8' else misses
                                sizes = [len(c.args[0]) for c in encode.call_args_list]
                                self.assertEqual(sizes, [min(step, want - a) for a in range(0, want, step)])
                                snaps.append(snap)
                            one, many = snaps
                            if whiten:
                                np.testing.assert_array_equal(many._X[:40], one._X[:40])
                                np.testing.assert_allclose(many._z_epoch, one._z_epoch, rtol=0,
                                                           atol=1e-2 if storage == 'int8' else 1e-5)
                                continue
                            self._assert_same(_staged_state(many), _staged_state(one))
                            routing, mvs = enc.encode_units([f's{i:04d}\nw1 x' for i in ids])
                            x = routing / np.maximum(np.linalg.norm(routing, axis=1, keepdims=True), 1e-12)
                            if storage == 'int8':
                                q, inv = snapshot_module.quantize_unit_int8(x)
                                np.testing.assert_array_equal(many._X_inv[20:40], inv)
                                x_hat = snapshot_module.dequantize_unit_int8(q, inv, dtype=np.float64)
                                z, z_inv = snapshot_module.quantize_unit_int8(many.center_matrix(x_hat))
                                np.testing.assert_array_equal(many._Zb_inv[20:40], z_inv)
                            else:
                                q, z = x, many.center_matrix(x)
                            np.testing.assert_array_equal(many._X[20:40], q)
                            np.testing.assert_array_equal(many._Zb[20:40], z)
                            for j, mv in enumerate(mvs):
                                np.testing.assert_array_equal(many._mv_q[20 + j], snapshot_module.quantize_multivec(mv)[0])

    # -- measured peak -----------------------------------------------------------------------------

    def _measured(self, call, *, whole=False, gate='unit staging'):
        """(traced peak bytes from the `gate` admission to the end of `call`, bytes that one admission covered).

        Nothing is stubbed but the RAM telemetry gates; later admissions are not credited. `whole` measures
        from the start of `call` instead."""
        seen = {}

        def admit(nbytes, label):
            if label == gate:
                self.assertNotIn('admitted', seen)
                seen['admitted'] = nbytes
                if not whole:
                    tracemalloc.reset_peak()
                    seen['base'] = tracemalloc.get_traced_memory()[0]

        with mock.patch.object(snapshot_module, '_admit_dense_host_bytes', side_effect=admit), \
                mock.patch('atlas.gpu_guard.admit_host_ram_allocation'):
            tracemalloc.start()
            seen['base'] = tracemalloc.get_traced_memory()[0]
            try:
                result = call()
                peak = tracemalloc.get_traced_memory()[1] - seen['base']
            finally:
                tracemalloc.stop()
        del result
        return peak, seen['admitted']

    def _assert_covered(self, peak, admitted, *, tight=True):
        self.assertLessEqual(peak, admitted)
        if tight:
            self.assertGreater(peak, admitted * self.MIN_FILL)  # an inflated projection would refuse healthy builds

    MIN_FILL = 0.3
    # (chunk rows, max_subspans, snapshot settings): encode, centering, whitening, moment and graph phases.
    PEAK_CASES = (
        ('chunked', 128, 4, dict(enable_moments=False, max_degree=0)),
        ('one chunk, many sub-spans', 4096, 12, dict(enable_moments=False, max_degree=0)),
        ('whitened', 128, 4, dict(enable_moments=False, max_degree=0, whiten=True)),
        ('moments', 128, 4, dict(moment_features=48, moment_leaf_size=8, max_degree=0)),
        ('graph', 128, 4, dict(enable_moments=False, max_degree=4)),
    )

    def _warm(self, storage):
        enc = _TableEncoder()  # one-time lazy imports (SciPy from 64 graph rows on) are not workspace
        self._build(enc, 80, dense_storage=storage, max_degree=2, whiten=True).maintain(
            add_or_edit_sources=_dots(range(10, 30)), encoder=enc)

    def test_admitted_build_peak_covers_the_measured_peak(self):
        for storage in _STORAGES:
            self._warm(storage)
            for name, step, spans, kw in self.PEAK_CASES:
                for zero in (False, True):
                    with self.subTest(storage=storage, case=name, zero=zero), self._chunks(step):
                        enc = _TableEncoder(256, spans=spans, zero=zero)
                        peak, admitted = self._measured(
                            lambda: self._build(enc, 600, dense_storage=storage, max_subspans=spans, **kw))
                        # A degenerate INT8 epoch skips its admitted whitener fit.
                        self._assert_covered(peak, admitted, tight=not zero)

    def test_admitted_maintain_peak_covers_the_measured_peak(self):
        for storage in _STORAGES:
            self._warm(storage)
            for name, step, spans, kw in self.PEAK_CASES:
                for frozen in (False, True):
                    with self.subTest(storage=storage, case=name, frozen=frozen), self._chunks(step):
                        enc = _TableEncoder(256, spans=spans)
                        snap = self._build(enc, 600, dense_storage=storage, max_subspans=spans, **kw)
                        view = snap.freeze() if frozen else None
                        peak, admitted = self._measured(  # 200 edits, 300 additions
                            lambda: snap.maintain(add_or_edit_sources=_dots(range(400, 900)), encoder=enc))
                        self._assert_covered(peak, admitted)
                        del view

    def test_admitted_reuse_peak_covers_the_measured_peak(self):
        self._warm('fp32')
        for name, ids, misses in (('all-hit', range(600), 0), ('mixed-hit', range(300, 900), 300)):
            for step in (128, 4096):
                with self.subTest(case=name, step=step), self._chunks(step):
                    enc = HashingEncoder(dim=256)
                    snap = self._build(enc, 600, enable_moments=False, max_degree=0)
                    with self._spy(enc) as encode:
                        peak, admitted = self._measured(
                            lambda: snap.maintain(add_or_edit_sources=_dots(ids), encoder=enc))
                    self.assertEqual(sum(len(c.args[0]) for c in encode.call_args_list), misses)
                    self._assert_covered(peak, admitted)

    @staticmethod
    def _gated_peaks(call):
        """[label, admitted bytes, traced bytes at the gate, traced peak until the next gate] per admission."""
        gates = []

        def admit(nbytes, label):
            if label == 'dense row append':
                return  # nested: the staging admission covers it
            now, peak = tracemalloc.get_traced_memory()
            if gates:
                gates[-1].append(peak)
            gates.append([label, nbytes, now])
            tracemalloc.reset_peak()

        with mock.patch.object(snapshot_module, '_admit_dense_host_bytes', side_effect=admit):
            tracemalloc.start()
            try:
                call()
                gates[-1].append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
        return gates

    @staticmethod
    def _traced_peak(call):
        """(result, traced peak bytes of `call` beyond its start)."""
        tracemalloc.start()
        try:
            base = tracemalloc.get_traced_memory()[0]
            result = call()
            return result, tracemalloc.get_traced_memory()[1] - base
        finally:
            tracemalloc.stop()

    @staticmethod
    def _one_shot_key(*fields):
        """The key formula over whole-field encodings: `(source_id, sha256, text, fingerprint, tv, ctx, spans)`."""
        sid, sha, text, fp, tv, ctx, spans = fields
        h = hashlib.sha256()
        for field in (str(snapshot_module._REUSE_SCHEMA_VERSION), sid, sha,
                      hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest(), fp, str(tv),
                      '1' if ctx else '0', str(spans), str(snapshot_module._SUBSPAN_ALGORITHM_VERSION)):
            raw = field.encode('utf-8', 'surrogatepass')
            h.update(len(raw).to_bytes(8, 'big') + raw)
        return h.digest()

    def test_long_texts_and_source_ids_are_keyed_within_the_lookup_admission(self):
        self._warm('fp32')
        kib = 1024
        cases = (
            ('256 KiB ASCII chunk', 'long.txt', b'ab c' * (64 * kib)),
            ('192 KiB UTF-8 chunk', 'long.txt', '\u8a9e'.encode() * (64 * kib)),
            ('long Unicode source id', '\u8a9e' * (32 * kib), b'.'),
            ('long astral source id', '\U0001f600' * (32 * kib), b'.'),
            ('fragmented source id', '\u8a9e\u00fc/' * (32 * kib // 3) + '\u8a9e\u00fc', b'.'),
        )
        for name, sid, body in cases:
            with self.subTest(case=name):
                enc = HashingEncoder(dim=16)
                snap = self._build(enc, 1, enable_moments=False, max_degree=0)
                edit = dict(add_or_edit_sources=[(sid, body)], encoder=enc, min_bytes=256 * kib, max_bytes=256 * kib)
                with mock.patch.object(snapshot_module, '_unit_reuse_keys',
                                       wraps=snapshot_module._unit_reuse_keys) as keyed:
                    gates = self._gated_peaks(lambda: snap.maintain(**edit))
                self.assertEqual([g[0] for g in gates], ['reuse lookup', 'unit staging'])
                _, admitted, start, peak = gates[0]
                self.assertLessEqual(peak - start, admitted)
                units, texts, fp, tv, ctx, spans, public = keyed.call_args.args
                self.assertEqual((len(units), len(snap._reuse_keys)), (1, 2))
                self.assertGreaterEqual(len(texts[0].encode()), len(body))
                self.assertGreaterEqual(max(len(texts[0]), len(sid)), 32 * kib)
                self.assertIn(sid, public)
                self.assertEqual(snap._reuse_keys[1].tobytes(),
                                 self._one_shot_key(sid, units[0].sha256, texts[0], fp, tv, ctx, spans))
                with self._spy(enc) as encode:  # and the key is found again
                    snap.maintain(**edit)
                encode.assert_not_called()

    def test_withheld_sources_are_never_keyed_or_reused(self):
        withheld = 'ghp_x/notes.txt'
        self.assertTrue(snapshot_module.is_withheld_path(withheld))
        sources = _dots(range(3)) + [(withheld, b'.')]
        enc = HashingEncoder(dim=16)
        snap = AtlasSnapshot.build_from_sources(sources, enc, max_degree=0)
        self.assertEqual(snap._reuse_keys.any(axis=1).tolist(), [True, True, True, False])
        with self._spy(enc) as encode:
            snap.maintain(add_or_edit_sources=sources[2:], encoder=enc)
        self.assertEqual(sum(len(c.args[0]) for c in encode.call_args_list), 1)  # only the withheld one
        self.assertEqual({snap._pointer_at(uid).source_id: bool(k.any())
                          for uid, k in zip(sorted(snap.active_ids), snap._reuse_keys)},
                         {sid: sid != withheld for sid, _ in sources})

    def test_streamed_keys_match_one_shot_keys_at_slice_boundaries(self):
        step = snapshot_module._KEY_TEXT_CHARS
        for n in (0, 1, step - 1, step, step + 1, 2 * step, 2 * step + 7):
            for unit in ('a', '\u00fc', '\u8a9e', '\U0001f600', '\ud83d\ude00', 'a\u8a9e\U0001f600'):
                text = (unit * n)[:n]
                for fields in ((text, 'ab' * 32, 'x', 'fp', 3, True, 4), ('s', 'ab' * 32, text, 'fp', 3, False, 4)):
                    self.assertEqual(snapshot_module._reuse_key(*fields), self._one_shot_key(*fields), (n, unit))

    def test_fortran_order_key_tables_are_scanned_within_the_lookup_admission(self):
        rng = np.random.default_rng(5)
        for n, duplicate in ((65536, True), (131073, False)):
            with self.subTest(rows=n, duplicate=duplicate), tempfile.TemporaryDirectory() as tmp:
                keys = rng.integers(0, 256, (n, 32), dtype=np.uint8)
                staged = rng.integers(0, 256, (1, 32), dtype=np.uint8)
                if duplicate:
                    keys[:] = staged
                np.save(Path(tmp) / 'reuse_keys.npy', np.asfortranarray(keys))
                self.assertTrue(np.load(Path(tmp) / 'reuse_keys.npy').flags.f_contiguous)
                meta = {'reuse_keys': {'schema': snapshot_module._REUSE_SCHEMA_VERSION, 'rows': n,
                                       'sha256': hashlib.sha256(keys.tobytes()).hexdigest()}}
                table = AtlasSnapshot._load_reuse_keys(SimpleNamespace(_n_active=n), Path(tmp), meta)
                self.assertTrue(table.flags.c_contiguous and not table.flags.writeable)
                np.testing.assert_array_equal(table, keys)
                active = np.ones(n, dtype=bool)
                snapshot_module._reuse_hits(active, table, staged)
                hits, peak = self._traced_peak(lambda: snapshot_module._reuse_hits(active, table, staged))
                self.assertEqual(hits, {0: n - 1} if duplicate else {})
                self._assert_covered(peak, snapshot_module._reuse_lookup_peak_bytes(n, 1))

    def test_withdrawal_rewrites_the_key_table_in_a_bounded_workspace(self):
        rng = np.random.default_rng(7)
        block = snapshot_module._ACTIVE_SCAN_ROWS
        peaks = {}
        for n in (block, 4 * block + 1):
            before = np.ones(n + 100, dtype=bool)
            before[rng.permutation(n)[:100]] = False  # rows retired earlier hold no key
            keys = rng.integers(0, 256, (n, 32), dtype=np.uint8)
            for name, survives in (('all', np.zeros(n, dtype=bool)), ('most', rng.random(n) < 0.05),
                                   ('first block', np.arange(n) >= block), ('none', np.ones(n, dtype=bool))):
                with self.subTest(rows=n, withdrawn=name):
                    after = before.copy()
                    after[np.flatnonzero(before)[~survives]] = False
                    kept, peak = self._traced_peak(
                        lambda: snapshot_module._surviving_reuse_keys(before, after, keys))
                    np.testing.assert_array_equal(kept, keys[survives])
                    peaks[n, name] = peak - kept.nbytes
                    self.assertLess(peaks[n, name], block * 48)  # one block of rows, row ids and mask bytes
        self.assertLess(peaks[4 * block + 1, 'all'], peaks[block, 'all'] + 4096)
        with self.assertRaisesRegex(RuntimeError, 'line up'):
            snapshot_module._surviving_reuse_keys(before, after, keys[:-1])

    def test_withdrawal_hands_the_rewrite_masks_and_never_an_id_array(self):
        for private in (False, True):
            with self.subTest(private_mask=private):
                snap = self._build(HashingEncoder(dim=16), 40, max_degree=0)
                live, before = snap._active, snap._active[:40].copy()
                want = {uid: k.tobytes() for uid, k in zip(sorted(snap.active_ids), snap._reuse_keys)}
                gone = [f's{i:04d}' for i in range(0, 40, 3)]
                target = snap
                if private:  # a candidate that already owns its mask clears it in place
                    target = snap._fork_mutable()
                    target._own('_active')
                run = target._maintain_in_place if private else target.maintain
                with mock.patch.object(snapshot_module, '_ACTIVE_SCAN_ROWS', 7), \
                        mock.patch.object(np, 'fromiter', wraps=np.fromiter) as ids, \
                        mock.patch.object(snapshot_module, '_surviving_reuse_keys',
                                          wraps=snapshot_module._surviving_reuse_keys) as rewrite:
                    run(withdraw_sources=gone)
                self.assertNotIn(len(gone), [c.kwargs.get('count') for c in ids.call_args_list])
                np.testing.assert_array_equal(rewrite.call_args.args[0], before)
                # A shared mask is read through the live snapshot, without another copy.
                self.assertEqual(np.shares_memory(rewrite.call_args.args[0], live), not private)
                self.assertEqual(target._n_active, 40 - len(gone))
                self.assertEqual([k.tobytes() for k in target._reuse_keys],
                                 [want[uid] for uid in sorted(target.active_ids)])

    def test_reuse_lookup_and_staging_peaks_stay_within_their_own_admissions(self):
        self._warm('fp32')
        # Hit indexes just past a dict resize (5,462) are the widest per unit; the last table spans several blocks.
        for name, n, ids, scan in (('mixed-hit', 600, range(300, 900), 65536), ('all-hit', 5462, range(5462), 65536),
                                   ('few edits', 6000, range(5990, 6010), 65536),
                                   ('blocks', 6000, range(5990, 6010), 512)):
            with self.subTest(case=name), mock.patch.object(snapshot_module, '_ACTIVE_SCAN_ROWS', scan):
                enc = HashingEncoder(dim=64)
                snap = self._build(enc, n, enable_moments=False, max_degree=0)
                with self._spy(enc) as encode:
                    gates = self._gated_peaks(lambda: snap.maintain(add_or_edit_sources=_dots(ids), encoder=enc))
                hits = len(set(ids) & set(range(n)))
                self.assertEqual(sum(len(c.args[0]) for c in encode.call_args_list), len(ids) - hits)
                self.assertEqual([g[0] for g in gates], ['reuse lookup', 'unit staging'])
                (_, reuse, start, reuse_peak), (_, staging, resident, staging_peak) = gates
                self._assert_covered(reuse_peak - start, reuse, tight=len(ids) > 100)
                self._assert_covered(staging_peak - resident, staging)
                # Only the staged keys and hits outlive the lookup, never its scan scratch or key index.
                self.assertLess(resident - start, len(ids) * 224 + 16384)
                self.assertLessEqual(max(reuse_peak, staging_peak) - start, max(reuse, resident - start + staging))

    def test_admitted_peak_covers_retiring_a_unit_wider_than_the_call_limit(self):
        for storage in _STORAGES:
            self._warm(storage)
            for rotate in (False, True):
                with self.subTest(storage=storage, rotate=rotate):
                    enc = _TableEncoder(256, spans=256)
                    snap = self._build(enc, 2, dense_storage=storage, max_subspans=256, moment_features=2, max_degree=0)
                    self.assertEqual(np.diff(snap._mv_off[:3]).tolist(), [256, 256])
                    if rotate:  # the surviving 256-row unit re-enters the new epoch's moments
                        peak, admitted, _ = TestDenseRamAdmission._measured_rotation(self, snap)
                    else:
                        peak, admitted = self._measured(lambda: snap.maintain(
                            add_or_edit_sources=_dots([1], b'!'), encoder=enc, max_subspans=1), whole=True)
                        self.assertEqual(np.diff(snap._mv_off[:4]).tolist(), [256, 256, 1])
                    self._assert_covered(peak, admitted)

    _admissions = staticmethod(TestDenseRamAdmission._admissions)

    def test_admitted_peak_covers_the_census_and_the_retirement_history(self):
        kw = dict(enable_moments=False, max_degree=0)
        # 5,460 fill an 8,192-slot dict: one more entry resizes the copy beside its predecessor.
        for storage in _STORAGES:
            self._warm(storage)
            for n in (5000, 5460):
                empties = [f'e{i:05d}' for i in range(n)]
                enc = _TableEncoder(256)
                with self.subTest(storage=storage, case='fresh build', empties=n):
                    peak, admitted = self._measured(
                        lambda: self._build(enc, 1, dense_storage=storage, empty_sources=empties, **kw), whole=True)
                    self._assert_covered(peak, admitted)
                for retired in (True, False):
                    with self.subTest(storage=storage, case='append', empties=n, retired=retired):
                        snap = self._build(enc, 1, dense_storage=storage, empty_sources=empties, **kw)
                        if retired:
                            snap.maintain(withdraw_sources=empties)
                        self.assertEqual((len(snap.source_census), len(snap.retired_occurrences)),
                                         (1, n) if retired else (n + 1, 0))
                        peak, admitted = self._measured(
                            lambda: snap.maintain(add_or_edit_sources=_dots([1]), encoder=enc), whole=True)
                        self.assertEqual(snap._n, 2)
                        self._assert_covered(peak, admitted)
                with self.subTest(storage=storage, case='append beside new empties', empties=n):
                    snap = self._build(enc, 1, dense_storage=storage, **kw)
                    peak, admitted = self._measured(lambda: snap.maintain(
                        add_or_edit_sources=_dots([1]), empty_sources=empties, encoder=enc), whole=True)
                    self._assert_covered(peak, admitted)

    def test_zero_unit_build_is_admitted_and_never_encodes(self):
        for storage in _STORAGES:
            self._warm(storage)
            for dim, n_empty, whiten in ((16, 0, False), (2048, 0, True), (256, 5000, False)):
                with self.subTest(storage=storage, dim=dim, empties=n_empty):
                    enc, empties = _TableEncoder(dim), [f'e{i:05d}' for i in range(n_empty)]
                    kw = dict(dense_storage=storage, empty_sources=empties, whiten=whiten)
                    peak, admitted = self._measured(lambda: self._build(enc, 0, **kw), whole=True)
                    self.assertGreater(admitted, 0)
                    self._assert_covered(peak, admitted, tight=n_empty > 0)
                    self.assertLess(admitted, 2 ** 23)  # no fit, moment or graph phase is charged
                    snap = self._build(enc, 0, **kw)
                    self.assertEqual((snap._n, len(snap.source_census), enc.calls), (0, n_empty, []))
                    # Telemetry is really consulted: unreadable, it refuses even an empty build.
                    with mock.patch('atlas.gpu_guard._host_ram_used_gib', side_effect=OSError('no telemetry')), \
                            self.assertRaisesRegex(MemoryError, 'telemetry unavailable'):
                        self._build(enc, 0, **kw)

    @staticmethod
    @contextlib.contextmanager
    def _headroom(nbytes):
        """Host RAM telemetry leaving `nbytes` above the free-RAM reserve."""
        free = (snapshot_module._DENSE_RAM_RESERVE_BYTES + nbytes) / 2 ** 30
        with mock.patch('atlas.gpu_guard._host_ram_used_gib', return_value=1.0), \
                mock.patch('atlas.gpu_guard._host_ram_available_gib', return_value=free):
            yield

    def _assert_commit_admitted(self, make, edit, *, stats):
        """`snap.maintain(**edit)` has no new units: its commit admission covers the measured peak, and unreadable
        RAM telemetry refuses it with nothing changed."""
        for whole in (True, False):
            snap = make()
            peak, admitted = self._measured(lambda: snap.maintain(**edit), whole=whole, gate='maintenance commit')
            self.assertEqual((snap._n_active, len(snap.source_census)), stats)
            self._assert_covered(peak, admitted, tight=whole)
        snap = make()
        live0, forest0 = _committed_state(snap), None if snap.moments is None else _forest_cow(snap.moments)
        with mock.patch('atlas.gpu_guard._host_ram_used_gib', side_effect=OSError('no telemetry')) as telemetry, \
                self.assertRaisesRegex(MemoryError, 'telemetry unavailable before maintenance commit'):
            snap.maintain(**edit)
        self.assertEqual(telemetry.call_count, 1)
        self._assert_state(snap, live0, state=_committed_state)
        if forest0 is not None:
            self.assertEqual(_forest_cow(snap.moments), forest0)  # refused before the forest is even forked

    def test_zero_byte_edit_retiring_a_wide_unit_is_admitted(self):
        for storage in _STORAGES:
            self._warm(storage)
            enc = _TableEncoder(256, spans=256)

            def make():
                snap = self._build(enc, 2, dense_storage=storage, max_subspans=256, moment_features=2, max_degree=0)
                self.assertEqual(np.diff(snap._mv_off[:3]).tolist(), [256, 256])
                return snap

            for name, edit in (('zero-byte edit', dict(add_or_edit_sources=[('s0001', b'')], encoder=enc)),
                               ('emptied source', dict(empty_sources=['s0001']))):
                with self.subTest(storage=storage, case=name):
                    self._assert_commit_admitted(make, edit, stats=(1, 2))

    def test_census_only_update_is_admitted(self):
        empties = [f'e{i:05d}' for i in range(5000)]
        for storage in _STORAGES:
            self._warm(storage)
            enc = _TableEncoder(256)
            with self.subTest(storage=storage):
                self._assert_commit_admitted(
                    lambda: self._build(enc, 1, dense_storage=storage, enable_moments=False, max_degree=0),
                    dict(empty_sources=empties), stats=(1, 5001))

    def test_full_graph_rebuild_without_new_units_is_admitted(self):
        def scorer(u, v, zu, zv, dsim, lsim, adj):
            return 2.0 + dsim

        def make():
            return self._build(HashingEncoder(dim=8192), 32, dense_storage=storage, enable_moments=False, max_degree=3)

        def state(snap):
            return _committed_state(snap) | {'delta': {u: dict(r) for u, r in snap._delta_adj.items()},
                                             'edge_scorer': snap.edge_scorer}

        census = dict(empty_sources=['e'])
        for storage in _STORAGES:
            self._warm(storage)
            for rebuild in (dict(enrich=True), dict(new_edge_scorer=scorer)):
                make().maintain(**census, **rebuild)
                for sources, n_census in ((census, 33), ({}, 32), (dict(withdraw_sources=['s0001']), 31)):
                    edit = {**sources, **rebuild}
                    with self.subTest(storage=storage, edit=sorted(edit)):
                        n_active = 31 if 'withdraw_sources' in edit else 32
                        self._assert_commit_admitted(make, edit, stats=(n_active, n_census))
                        snap = make()
                        frozen = snap.freeze()
                        live0, frozen0 = state(snap), _state(frozen)
                        with self._headroom(1_500_000):
                            with self.assertRaisesRegex(MemoryError, 'maintenance commit'):
                                snap.maintain(**edit)
                            self._assert_state(snap, live0, state=state)
                            self._assert_state(frozen, frozen0)
                            snap.maintain(**census)  # without a rebuild the same census update still fits
                        self.assertIn('e', snap.source_census)
                        with TestDenseRamAdmission._admissions() as admit:  # a rotation admits its own graph
                            snap.maintain(**rebuild, rotate_epoch=True)
                        self.assertEqual([c.args[1] for c in admit.call_args_list], ['epoch rotation'])

    def test_full_graph_rebuild_over_a_delta_overlay_is_admitted(self):
        def make():
            enc = HashingEncoder(dim=8192)
            snap = self._build(enc, 32, dense_storage=storage, enable_moments=False, max_degree=3)
            snap.maintain(add_or_edit_sources=_dots([32]), encoder=enc)
            self.assertTrue(snap._delta_adj)
            return snap

        for storage in _STORAGES:
            self._warm(storage)
            make().maintain(enrich=True)
            with self.subTest(storage=storage):
                self._assert_commit_admitted(make, dict(enrich=True), stats=(33, 33))

    def test_rebuild_request_without_a_graph_stays_a_census_commit(self):
        for storage in _STORAGES:
            with self.subTest(storage=storage):
                snap = self._build(HashingEncoder(dim=8192), 32, dense_storage=storage, enable_moments=False,
                                   max_degree=0)
                with TestDenseRamAdmission._admissions() as admit:
                    snap.maintain(empty_sources=['e'])
                    snap.maintain(empty_sources=['f'], enrich=True)
                plain, enriched = (c.args[0] for c in admit.call_args_list)
                self.assertEqual(enriched - plain, snapshot_module._CENSUS_SLOT_BYTES)  # one more census entry
                with TestDenseRamAdmission._admissions() as admit:
                    snap.maintain(enrich=True)
                admit.assert_not_called()

    def test_admitted_build_peak_covers_high_dimensional_epoch_vectors(self):
        kw = dict(enable_moments=False, max_degree=0, max_subspans=1)
        for storage in _STORAGES:
            self._warm(storage)
            for n, dim in ((0, 8192), (0, 65536), (1, 32768), (1, 65536), (2, 65536)):
                enc = HashingEncoder(dim=dim)
                for whole in (True, False):
                    with self.subTest(storage=storage, n=n, dim=dim, whole=whole):
                        peak, admitted = self._measured(
                            lambda: self._build(enc, n, dense_storage=storage, **kw), whole=whole)
                        self._assert_covered(peak, admitted)

    def test_sizing_snapshot_dies_before_the_build_is_admitted(self):
        init, refs, alive = AtlasSnapshot.__init__, [], []

        def init_spy(snap, *args, **kw):
            refs.append(weakref.ref(snap))
            init(snap, *args, **kw)

        with mock.patch.object(AtlasSnapshot, '__init__', init_spy), \
                mock.patch.object(snapshot_module, '_admit_dense_host_bytes',
                                  side_effect=lambda *_: alive.append([ref() is not None for ref in refs])):
            self._build(HashingEncoder(dim=16), 0)
        self.assertEqual(alive, [[False]])


class _VectorEncoder:
    """Each text names its routing vector: the `v<i>x` token selects row `i` of `table`."""

    def __init__(self, table):
        self.table = np.asarray(table, dtype=np.float32)
        self.dim, self.model_id = self.table.shape[1], f'vectors:{self.table.shape}'

    def encode_units(self, texts, *, max_subspans=4):
        rows = np.stack([self.table[int(t.split('x', 1)[0][1:])] for t in texts])
        return rows, [row[None, :] for row in rows]


def _flipped_scorer(u, v, zu, zv, dsim, lsim, adj):
    """Prefers the LEAST similar candidate, so a row depends on candidates that never entered it."""
    return 2.0 - dsim + 0.1 * lsim


class TestIncrementalRepairParity(unittest.TestCase):
    """Incremental graph repair leaves exactly the rows an `enrich=True` rebuild of the same epoch does."""

    @staticmethod
    def _source(i, words=''):
        return f's{i:03d}', f'v{i}x {words}'.strip().encode()

    def _assert_enriched(self, snap, note=''):
        """Every active effective row equals an independent twin's, rebuilt whole under the frozen epoch."""
        twin = snap._fork_mutable()
        epoch = twin.epoch_id
        twin.maintain(enrich=True)
        self.assertEqual(twin.epoch_id, epoch)
        self.assertEqual(snap.active_ids, twin.active_ids)
        for uid in sorted(snap.active_ids):
            got, want = snap.get_row(uid), twin.get_row(uid)
            self.assertEqual(list(got), list(want), (note, uid))  # destinations, direction and order
            np.testing.assert_allclose(list(got.values()), list(want.values()), rtol=1e-5, atol=1e-6)

    def _build(self, enc, sources, **kw):
        return AtlasSnapshot.build_from_sources(
            sources, enc, enable_moments=False, max_subspans=1, include_source_context=False, **kw)

    def test_incremental_reverse_dense_churn_matches_enrich(self):
        enc = _VectorEncoder([(1, 0), (.6, .8), (-1, 0), (-.6, -.8), (.96, .28)])
        words = ['alpha', 'bravo', 'charlie', 'delta', 'echo']  # disjoint: no lexical edge at all
        sources = [self._source(i, w) for i, w in enumerate(words)]
        for storage in _STORAGES:
            with self.subTest(storage=storage):
                snap = self._build(enc, sources[:4], max_degree=1, dense_candidates=1, lex_candidates=0,
                                   dense_storage=storage)
                np.testing.assert_allclose(snap.mu_epoch, 0.0, atol=1e-3)
                self.assertEqual(list(snap.get_row(0)), [1])
                neighbours = []
                for step in ('insert', 'withdraw', 'reinsert'):
                    if step == 'withdraw':
                        snap.maintain(withdraw_sources=[sources[4][0]])
                    else:
                        snap.maintain(add_or_edit_sources=[sources[4]], encoder=enc)
                    self._assert_enriched(snap, step)
                    neighbours.extend(snap.get_row(0))
                self.assertEqual(neighbours, [4, 1, 5])  # the addition, the old neighbour, the new unit id
                self.assertEqual(snap.epoch_id, 1)

    def test_incremental_posting_threshold_churn_matches_enrich(self):
        enc = _VectorEncoder(np.random.default_rng(3).standard_normal((420, 24)))
        kw = dict(max_degree=3, dense_candidates=1, posting_df_cap=2)

        # A posting crosses its own threshold: 2 members (eligible) -> 3 (suppressed) -> 2 -> 3.
        snap = self._build(enc, [self._source(i, 'shared' if i < 2 else f'only{i}') for i in range(8)], **kw)
        self.assertIn(1, snap.get_row(0))
        third = self._source(8, 'shared')
        linked = []
        for step in ('suppress', 'restore', 'suppress again'):
            if step == 'restore':
                snap.maintain(withdraw_sources=[third[0]])
            else:
                snap.maintain(add_or_edit_sources=[third], encoder=enc)
            self.assertEqual(len(snap.postings['shared']), 2 if step == 'restore' else 3)
            self._assert_enriched(snap, step)
            linked.append(1 in snap.get_row(0))
        self.assertEqual(linked, [False, True, False])

        # The cap itself moves (19 units: 2, 20 units: 3) under an unchanged three-member posting.
        self.assertEqual([effective_df_cap(n, 2) for n in (19, 20)], [2, 3])
        snap = self._build(enc, [self._source(i, 'trio' if i < 3 else f'only{i}') for i in range(20)], **kw)
        self.assertLessEqual({1, 2}, set(snap.get_row(0)))
        spare, linked = self._source(19, 'only19'), []
        for step in ('shrink', 'grow', 'shrink again'):
            if step == 'grow':
                snap.maintain(add_or_edit_sources=[spare], encoder=enc)
            else:
                snap.maintain(withdraw_sources=[spare[0]])
            self.assertEqual(sorted(snap.postings['trio']), [0, 1, 2])
            self._assert_enriched(snap, step)
            linked.append({1, 2} <= set(snap.get_row(0)))
        self.assertEqual(linked, [False, True, False])

        # One added member of a wide posting changes every owner's row, far past 256 of them; owners the
        # per-source posting cap keeps out of the posting are still owners.
        wide = [self._source(i, f'common v410x p{i // 2}') for i in range(400)]  # v410x: not novel later
        wide.append(('s_many', b'\n'.join(b'v%dx common a%d' % (i, i) for i in (401, 402, 403))))
        snap = self._build(enc, wide, max_degree=3, dense_candidates=1, lex_candidates=2, posting_df_cap=500,
                           posting_source_cap=1, min_bytes=1, max_bytes=24)
        capped = [u for u in snap.source_to_units['s_many'] if u not in snap.postings['common']]
        self.assertTrue(capped)
        snap.maintain(add_or_edit_sources=[self._source(410, 'common')], encoder=enc)
        new = snap.source_to_units['s410'][0]
        for uid in (0, 255, 256, 257, 399, capped[-1]):
            self.assertIn(new, snap.get_row(uid))
        self._assert_enriched(snap, 'wide')

    def test_incremental_random_churn_matches_enrich(self):
        enc = _VectorEncoder(np.random.default_rng(11).standard_normal((400, 12)))
        for storage in _STORAGES:
            for scorer in (None, _flipped_scorer):
                with self.subTest(storage=storage, scorer=scorer):
                    rng = np.random.default_rng(7)

                    def source(i):
                        return self._source(i, ' '.join(f't{t}' for t in rng.integers(0, 40, size=5)))

                    live = list(range(60))
                    snap = self._build(enc, [source(i) for i in live], max_degree=3, dense_candidates=5,
                                       lex_candidates=3, posting_df_cap=6, posting_source_cap=2,
                                       dense_storage=storage, edge_scorer=scorer)
                    fresh = iter(range(60, 400))
                    for step in range(8):
                        gone = rng.choice(live, size=int(rng.integers(0, 4)), replace=False).tolist()
                        live = [i for i in live if i not in gone]
                        edited = rng.choice(live, size=int(rng.integers(0, 3)), replace=False).tolist()
                        added = [next(fresh) for _ in range(int(rng.integers(0, 5)))]
                        live += added
                        snap.maintain(add_or_edit_sources=[source(i) for i in edited + added],
                                      withdraw_sources=[f's{i:03d}' for i in gone], encoder=enc)
                        self._assert_enriched(snap, step)

    def _tie_steps(self, storage, table, extra, **kw):
        """Insert row `extra` of `table`, withdraw it, reinsert it; every step matches a full rebuild made before
        AND after it, so the incumbents were ordered under three different matrix shapes."""
        enc = _VectorEncoder(table)
        snap = self._build(enc, [self._source(i) for i in range(extra)], lex_candidates=0, dense_storage=storage, **kw)
        rows = [list(snap.get_row(0))]
        for step in ('insert', 'withdraw', 'reinsert'):
            for enriched_first in (False, True):
                case = snap._fork_mutable()
                if enriched_first:
                    case.maintain(enrich=True)
                if step == 'withdraw':
                    case.maintain(withdraw_sources=[f's{extra:03d}'])
                else:
                    case.maintain(add_or_edit_sources=[self._source(extra)], encoder=enc)
                self._assert_enriched(case, (storage, step, enriched_first))
                rows.append(list(case.get_row(0)))
            snap = case
        return rows

    def test_incumbent_ties_are_matrix_shape_independent(self):
        # Two identical incumbents and an unrelated, negatively correlated addition: FP32 matrix scores of the
        # incumbents differ by one rounding step whose sign follows the matrix shape.
        for storage, seed, dim in (('fp32', 32, 8), ('int8', 43, 17)):
            with self.subTest(storage=storage):
                table = np.random.default_rng(seed).standard_normal((32, dim))
                table[1] = table[0] + 0.1 * table[2]
                table[30] = table[1]
                table[31] = -table[0]
                rows = self._tie_steps(storage, table, 31, max_degree=1, dense_candidates=1)
                self.assertEqual(rows, [[1]] * 7)  # an exact tie always goes to the lower unit id

    @staticmethod
    def _fp32_ranking():
        """The graph builder that wrote every manifest without a graph-order marker: candidates ranked by the FP32
        matrix scores themselves, the others scored by single FP32 dot products."""
        def topk(Q, Z, k, col_block, *, _phase_stats=None):
            return list(zip(*snapshot_module._topk_dot_indices(Q, Z, k, col_block=col_block)))

        def dots(q, Z, cols, block):
            return np.array([float(q @ Z[int(col)]) for col in cols], dtype=np.float64)

        return mock.patch.multiple(snapshot_module, _topk_exact=topk, _exact_dots=dots)

    def test_legacy_adjacency_is_normalized_once(self):
        for storage, seed, dim in (('fp32', 32, 8), ('int8', 43, 17)):
            table = np.random.default_rng(seed).standard_normal((34, dim))
            table[1] = table[0] + 0.1 * table[2]
            table[30] = table[1]
            table[31] = -table[0]
            enc = _VectorEncoder(table)
            with self._fp32_ranking():
                legacy = self._build(enc, [self._source(i) for i in range(31)], lex_candidates=0, max_degree=1,
                                     dense_candidates=1, dense_storage=storage)
            legacy._graph_order_exact = False  # that writer knew no marker
            self.assertEqual(list(legacy.get_row(0)), [30])  # premise: the exact tie went to the higher unit id
            commits = {'insert': dict(add_or_edit_sources=[self._source(31)], encoder=enc),
                       'withdraw': dict(withdraw_sources=['s005']), 'rotate': dict(rotate_epoch=True),
                       'enrich': dict(enrich=True)}
            for name, commit in commits.items():
                for mmap in (False, True)[:2 if name == 'insert' else 1]:
                    with self.subTest(storage=storage, mmap=mmap, commit=name), tempfile.TemporaryDirectory() as tmp:
                        self._normalize_once(legacy, enc, commit, Path(tmp), mmap)
                        gc.collect()  # releases the mapped columns before the directory goes
            self.assertEqual(list(legacy.get_row(0)), [30])

    def _normalize_once(self, legacy, enc, commit, root, mmap):
        def order_marker(directory):
            return json.loads((directory / 'manifest.json').read_bytes()).get('graph_order')

        legacy.save(root / 'old')
        self.assertIsNone(order_marker(root / 'old'))
        snap = AtlasSnapshot.load(root / 'old', mmap=mmap)
        self.assertEqual(list(snap.get_row(0)), [30])  # loading alone rewrites nothing

        # Neither a re-export nor a commit without graph work normalizes, or claims to have.
        with mock.patch.object(AtlasSnapshot, '_build_edges_for_units', side_effect=AssertionError('rebuilt')):
            snap.maintain(empty_sources=['blank'])
        snap.save(root / 'copy')
        self.assertIsNone(order_marker(root / 'copy'))

        # A discarded candidate leaves the live graph as it was loaded.
        snap._fork_mutable().maintain(**commit)
        self.assertEqual((list(snap.get_row(0)), snap._graph_order_exact), ([30], False))

        real_build, built = AtlasSnapshot._build_edges_for_units, []

        def build(self_, targets, **okw):
            built.extend(map(int, targets))
            return real_build(self_, targets, **okw)

        with mock.patch.object(AtlasSnapshot, '_build_edges_for_units', autospec=True, side_effect=build):
            snap.maintain(**commit)
            self.assertEqual(sorted(built), sorted(snap.active_ids))  # every active row, once
            self.assertEqual(list(snap.get_row(0)), [1])
            self._assert_enriched(snap)

            # From here on, across a round trip too, repair is strictly incremental.
            snap.save(root / 'new')
            self.assertEqual(order_marker(root / 'new'), snapshot_module._GRAPH_ORDER_EXACT)
            for later in (snap, AtlasSnapshot.load(root / 'new', mmap=mmap)):
                built.clear()
                later.maintain(add_or_edit_sources=[self._source(32)], encoder=enc)
                self.assertIn(later._n - 1, built)
                self.assertLess(len(built), len(later.active_ids))
                self._assert_enriched(later)

    def test_unknown_graph_order_marker_is_normalized(self):
        enc = _VectorEncoder(np.random.default_rng(1).standard_normal((12, 8)))
        snap = self._build(enc, [self._source(i) for i in range(10)], max_degree=2, dense_candidates=2)
        with tempfile.TemporaryDirectory() as tmp:
            snap.save(tmp)
            path = Path(tmp) / 'manifest.json'
            meta = json.loads(path.read_bytes())
            self.assertTrue(AtlasSnapshot.load(tmp)._graph_order_exact)
            for marker in (True, 1, None, 'fp64-exact-2', ['fp64-exact-1']):
                path.write_text(json.dumps({**meta, 'graph_order': marker}), encoding='utf-8')
                self.assertFalse(AtlasSnapshot.load(tmp)._graph_order_exact)

    def _reload_then_insert(self, snap, enc, source, *, certified, **load_kw):
        """Save and reload `snap`, check whether its graph is certified, insert `source`: every row matches enrich."""
        with tempfile.TemporaryDirectory() as tmp:
            snap.save(tmp)
            marker = json.loads((Path(tmp) / 'manifest.json').read_bytes()).get('graph_order')
            self.assertEqual(marker, snapshot_module._GRAPH_ORDER_EXACT if certified else None)
            loaded = AtlasSnapshot.load(tmp, **load_kw)
        self.assertEqual(loaded._graph_order_exact, certified and not load_kw)
        loaded.maintain(add_or_edit_sources=[source], encoder=enc)
        self.assertEqual(loaded._graph_order_exact, loaded.edge_scorer is default_edge_scorer)
        self._assert_enriched(loaded)
        return loaded

    def test_graph_cleared_without_a_rebuild_is_never_certified(self):
        enc = _VectorEncoder(np.random.default_rng(21).standard_normal((62, 8)))
        for storage in _STORAGES:
            for rebuild in (False, True):
                with self.subTest(storage=storage, rebuild_graph=rebuild):
                    snap = self._build(enc, [self._source(i, f'pair{i // 2}') for i in range(60)], max_degree=3,
                                       dense_candidates=2, posting_df_cap=6, dense_storage=storage)
                    self.assertTrue(snap._graph_order_exact)
                    snap.apply_whitening(rebuild_graph=rebuild)
                    self.assertEqual((snap._graph_order_exact, bool(snap.get_row(0))), (rebuild, rebuild))
                    loaded = self._reload_then_insert(snap, enc, self._source(60), certified=rebuild)
                    self.assertTrue(all(loaded.get_row(u) for u in loaded.active_ids))
                    snap.maintain(add_or_edit_sources=[self._source(60)], encoder=enc)  # in memory alike
                    self._assert_enriched(snap)
                    self._reload_then_insert(snap, enc, self._source(61), certified=True)  # rebuilt once, now exact

    def test_custom_scored_graph_is_never_certified(self):
        enc = _VectorEncoder(np.random.default_rng(22).standard_normal((62, 8)))
        kw = dict(max_degree=3, dense_candidates=5, lex_candidates=0)
        for storage in _STORAGES:
            sources = [self._source(i) for i in range(60)]
            plain = self._build(enc, sources, dense_storage=storage, **kw)
            built = self._build(enc, sources, dense_storage=storage, edge_scorer=_flipped_scorer, **kw)
            rescored = plain._fork_mutable()
            rescored.maintain(new_edge_scorer=_flipped_scorer)
            for name, snap in (('built', built), ('rescored', rescored)):
                with self.subTest(storage=storage, scored=name):
                    self.assertNotEqual(list(snap.get_row(0)), list(plain.get_row(0)))  # premise
                    loaded = self._reload_then_insert(snap, enc, self._source(60), certified=False)
                    self.assertIs(loaded.edge_scorer, snapshot_module.default_edge_scorer)
                    self._reload_then_insert(loaded, enc, self._source(61), certified=True)  # default-scored by now
                    self._reload_then_insert(snap, enc, self._source(60), certified=False, edge_scorer=_flipped_scorer)
            with self.subTest(storage=storage, scored='default, loaded under a custom scorer'):
                self._reload_then_insert(plain, enc, self._source(60), certified=True, edge_scorer=_flipped_scorer)

    def test_scorer_assignment_invalidates_the_certificate(self):
        enc = _VectorEncoder(np.random.default_rng(22).standard_normal((62, 8)))
        kw = dict(max_degree=3, dense_candidates=5, lex_candidates=0)
        for storage in _STORAGES:
            sources = [self._source(i) for i in range(60)]
            snap = self._build(enc, sources, dense_storage=storage, edge_scorer=_flipped_scorer, **kw)
            plain = self._build(enc, sources, dense_storage=storage, **kw)
            self.assertEqual((snap._graph_order_exact, plain._graph_order_exact), (False, True))
            for name, case in (('custom rows, default scorer assigned', snap), ('default rows, reassigned', plain)):
                with self.subTest(storage=storage, case=name):
                    rows = {u: case.get_row(u) for u in case.active_ids}
                    frozen = case.freeze()
                    certified = case._graph_order_exact
                    case.edge_scorer = default_edge_scorer
                    self.assertFalse(case._graph_order_exact)
                    self.assertFalse(case._fork_mutable()._graph_order_exact)
                    self.assertEqual(frozen._graph_order_exact, certified)  # an earlier view keeps its own state
                    self.assertEqual({u: case.get_row(u) for u in case.active_ids}, rows)  # assigning rebuilds nothing
                    loaded = self._reload_then_insert(case, enc, self._source(60), certified=False)
                    self._reload_then_insert(loaded, enc, self._source(61), certified=True)
                    case.maintain(enrich=True)
                    self.assertTrue(case._graph_order_exact)

    def test_graph_parameter_changes_invalidate_the_certificate(self):
        enc = _VectorEncoder(np.random.default_rng(22).standard_normal((62, 8)))
        kw = dict(max_degree=3, dense_candidates=5, lex_candidates=0)
        for storage in _STORAGES:
            built = self._build(enc, [self._source(i) for i in range(60)], dense_storage=storage, **kw)
            for name, value in (('dense_candidates', 1), ('max_degree', 1), ('lex_candidates', 4),
                                ('posting_df_cap', 2), ('posting_source_cap', 1)):
                with self.subTest(storage=storage, parameter=name):
                    snap, original = built._fork_mutable(), getattr(built, name)
                    setattr(snap, name, value)
                    self.assertEqual((built._graph_order_exact, snap._graph_order_exact), (True, False))
                    setattr(snap, name, original)
                    self.assertTrue(snap._graph_order_exact)  # the stored rows are that configuration's again
                    setattr(snap, name, value)
                    loaded = self._reload_then_insert(snap, enc, self._source(60), certified=False)
                    self._reload_then_insert(loaded, enc, self._source(61), certified=True)  # rebuilt under it
                    snap.maintain(add_or_edit_sources=[self._source(60)], encoder=enc)  # in memory alike
                    self._assert_enriched(snap)
            with self.subTest(storage=storage, parameter='edited manifest'), tempfile.TemporaryDirectory() as tmp:
                built.save(tmp)
                path = Path(tmp) / 'manifest.json'
                meta = json.loads(path.read_bytes())
                self.assertTrue(AtlasSnapshot.load(tmp)._graph_order_exact)
                path.write_text(json.dumps({**meta, 'dense_candidates': 1}), encoding='utf-8')
                self.assertFalse(AtlasSnapshot.load(tmp)._graph_order_exact)

    def _check_raised_degree(self, source, mmap, before, change, out):
        """One maintenance call on a snapshot persisted with `max_degree=3` over `before`-wide rows."""
        snap = AtlasSnapshot.load(source, mmap=mmap)
        self.assertEqual((snap.max_degree, snap._adj_dst.shape[1]), (3, before))  # premise
        rows, stored, state = {u: snap.get_row(u) for u in snap.active_ids}, snap._adj_dst, snap.__dict__
        view = snap.freeze()

        def run():
            snap.apply_whitening() if change is None else snap.maintain(**change)

        # Refused before anything changes, and still as savable as it was.
        with mock.patch.object(snapshot_module, '_admit_dense_host_bytes', side_effect=MemoryError('no RAM')) as admit, \
                self.assertRaises(MemoryError):
            run()
        self.assertEqual(admit.call_args_list, [mock.call(stored.shape[0] * 3 * (4 + 8), 'graph row widening')])
        self.assertIs(snap.__dict__, state)
        self.assertIs(snap._adj_dst, stored)
        snap.save(out / 'refused')

        run()
        self.assertEqual((snap._adj_dst.shape[1], snap._adj_w.shape[1]), (3, 3))
        self.assertEqual({u: view.get_row(u) for u in view.active_ids}, rows)
        after = {u: snap.get_row(u) for u in snap.active_ids}
        if 'empty_sources' in (change or {}):  # a census-only commit rebuilds no row
            self.assertEqual(after, rows)
        else:
            self.assertTrue(snap._graph_order_exact)
            self.assertEqual(max(map(len, after.values())), 3)
            self._assert_enriched(snap)
        snap.save(out / 'saved')
        loaded = AtlasSnapshot.load(out / 'saved')
        self.assertEqual(loaded._graph_order_exact, snap._graph_order_exact)
        self.assertEqual({u: loaded.get_row(u) for u in loaded.active_ids}, after)

    def test_raised_degree_bound_widens_the_stored_rows(self):
        enc = _VectorEncoder(np.random.default_rng(22).standard_normal((13, 8)))
        changes = {
            'withdraw': dict(withdraw_sources=['s000']),
            'add': dict(add_or_edit_sources=[self._source(12)], encoder=enc),
            'enrich': dict(enrich=True),
            'rescore': dict(new_edge_scorer=default_edge_scorer),
            'withdraw and rotate': dict(withdraw_sources=['s000'], rotate_epoch=True),
            'census only': dict(empty_sources=['void']),
            'whiten': None,
        }
        for storage in _STORAGES:
            for before, mmap in ((1, False), (1, True), (0, True)):
                with tempfile.TemporaryDirectory() as tmp:
                    narrow = self._build(enc, [self._source(i) for i in range(12)], max_degree=before,
                                         dense_storage=storage, dense_candidates=5, lex_candidates=0)
                    narrow.max_degree = 3
                    narrow.save(Path(tmp) / 'narrow')
                    for name, change in changes.items():
                        with self.subTest(storage=storage, before=before, mmap=mmap, change=name):
                            self._check_raised_degree(Path(tmp) / 'narrow', mmap, before, change, Path(tmp) / name)
                    gc.collect()  # Windows deletes no file that is still mapped

    def test_disabled_graph_is_never_certified_by_whitening(self):
        enc = _VectorEncoder(np.random.default_rng(21).standard_normal((9, 8)))
        for storage in _STORAGES:
            for rebuild in (False, True):
                with self.subTest(storage=storage, rebuild_graph=rebuild), tempfile.TemporaryDirectory() as tmp:
                    snap = self._build(enc, [self._source(i) for i in range(8)], max_degree=0, dense_storage=storage)
                    snap._graph_order_exact = True  # as if certified: whitening constructs no graph, so it must go
                    snap.apply_whitening(rebuild_graph=rebuild)
                    self.assertFalse(snap._graph_order_exact)
                    snap.save(tmp)
                    self.assertNotIn('graph_order', json.loads((Path(tmp) / 'manifest.json').read_bytes()))
                    self.assertFalse(AtlasSnapshot.load(tmp)._graph_order_exact)

    def test_signature_owner_discovery_skips_retired_rows(self):
        enc = _VectorEncoder(np.random.default_rng(23).standard_normal((9, 8)))
        snap = self._build(enc, [self._source(i, f'pair{i // 2}') for i in range(8)], max_degree=3,
                           dense_candidates=1, posting_df_cap=6)
        real, seen = AtlasSnapshot._mark_signature_owners, []

        def mark(self_, terms, n_prev, repair):
            alone = np.zeros_like(repair)
            real(self_, terms, n_prev, alone)
            seen.append(np.flatnonzero(alone).tolist())
            repair |= alone

        with mock.patch.object(AtlasSnapshot, '_mark_signature_owners', autospec=True, side_effect=mark):
            for batch in (256, 2):  # one mixed block; then blocks of retired history only are skipped whole
                with mock.patch.object(snapshot_module, '_EDGE_BATCH_ROWS', batch):
                    case = snap._fork_mutable()
                    case.maintain(withdraw_sources=['s000'])
                    case.maintain(withdraw_sources=['s001'])
                    case.maintain(add_or_edit_sources=[self._source(8, 'pair0 pair1')], encoder=enc)
                    self._assert_enriched(case)
        self.assertEqual(seen, [[1], [], [2, 3]] * 2)  # never the retired units 0 and 1

    def test_nonpositive_dense_candidates_select_nothing(self):
        table = np.random.default_rng(2).standard_normal((42, 8))
        enc = _VectorEncoder(table)
        rows = (table / np.linalg.norm(table, axis=1, keepdims=True)).astype(np.float32)
        for k in (0, -1, -17, -100):
            for view in (rows, quant_module.Int8UnitRows(*quant_module.quantize_unit_int8(rows))):
                got = snapshot_module._topk_exact(rows[:3], view, k, 16)
                self.assertEqual([(cols.size, scores.size) for cols, scores in got], [(0, 0)] * 3)
        for storage in _STORAGES:
            for candidates in (-1, -2, -18):
                with self.subTest(storage=storage, dense_candidates=candidates):
                    snap = self._build(enc, [self._source(i) for i in range(40)], lex_candidates=0,
                                       dense_candidates=candidates, dense_storage=storage)
                    snap.maintain(add_or_edit_sources=[self._source(40)], withdraw_sources=['s003'], encoder=enc)
                    self.assertEqual(sum(len(snap.get_row(u)) for u in snap.active_ids), 0)
                    self._assert_enriched(snap)

    def test_near_tied_incumbents_match_enrich(self):
        for storage in _STORAGES:
            for noise in (0.0, 3e-8, 1e-6):
                for dim, per_cluster in ((7, 3), (33, 30)):  # 30 near-ties outgrow the FP32 shortlist
                    with self.subTest(storage=storage, noise=noise, dim=dim):
                        rng = np.random.default_rng(dim)
                        n = 2 * per_cluster + 9
                        table = rng.standard_normal((n + 1, dim))
                        for c in range(2):
                            members = slice(c * per_cluster, (c + 1) * per_cluster)
                            table[members] = table[c] + noise * rng.standard_normal((per_cluster, dim))
                        table[n] = -table[0]
                        self._tie_steps(storage, table, n, max_degree=2, dense_candidates=3)

    def test_exact_topk_matches_a_full_fp64_ranking(self):
        rng = np.random.default_rng(5)
        for trial in range(40):
            n, dim = int(rng.integers(3, 90)), int(rng.integers(2, 40))
            centres = rng.standard_normal((3, dim))
            rows = centres[rng.integers(0, 3, n)] + rng.choice([0, 1e-7, 1.0]) * rng.standard_normal((n, dim))
            rows = (rows / np.linalg.norm(rows, axis=1, keepdims=True)).astype(np.float32)
            view = rows
            if trial % 2:
                view = quant_module.Int8UnitRows(*quant_module.quantize_unit_int8(rows))
                rows = view[0:n]
            k = int(rng.integers(1, min(n, 9) + 1))
            scores = [snapshot_module._exact_dots(row, rows, np.arange(n), 11) for row in rows]
            for col_block in (4, 32, 4096):
                for batch in (1, n):  # one query at a time, or all of them
                    got = [pair for a in range(0, n, batch)
                           for pair in snapshot_module._topk_exact(rows[a:a + batch], view, k, col_block)]
                    for row, (cols, exact) in zip(scores, got):
                        want = np.lexsort((np.arange(n), -row))[:k]
                        np.testing.assert_array_equal(cols, want)
                        np.testing.assert_array_equal(exact, row[want])  # bit for bit

    def test_discovery_state_exists_only_for_moved_units(self):
        enc = _VectorEncoder(np.random.default_rng(9).standard_normal((40, 8)))
        snap = self._build(enc, [self._source(i, f'pair{i // 2} only{i}') for i in range(30)], max_degree=3,
                           dense_candidates=2, posting_df_cap=6)
        n, vocab = snap._n, len(snap._vocab)
        self.assertNotEqual(n, vocab)
        real_zeros, real_full, sized = np.zeros, np.full, []

        def spy(real, sizes):
            def call(shape, *args, **kw):
                out = real(shape, *args, **kw)
                if out.ndim == 1 and out.size in sizes and out.dtype in (np.bool_, np.int32):
                    sized.append((out.size, out.dtype))
                return out
            return call

        def patched():
            sized.clear()
            return mock.patch.multiple(snapshot_module.np, zeros=spy(real_zeros, (n, n + 1)),
                                       full=spy(real_full, (vocab,)))

        for name, call in (('no-op', {}), ('0-byte census', dict(empty_sources=['blank'])),
                           ('unknown withdrawal', dict(withdraw_sources=['never-seen']))):
            with self.subTest(call=name), patched(), \
                    mock.patch.object(AtlasSnapshot, '_repair_workspace', side_effect=AssertionError('allocated')), \
                    mock.patch.object(AtlasSnapshot, '_build_edges_for_units', side_effect=AssertionError('built')):
                snap.maintain(**call)
            self.assertEqual(sized, [])
        with patched():  # premise: the spy sees both arrays of a real commit
            snap.maintain(add_or_edit_sources=[self._source(30, 'pair1')], encoder=enc)
        self.assertIn((n + 1, np.dtype(np.bool_)), sized)
        self.assertIn((vocab, np.dtype(np.int32)), sized)
        self._assert_enriched(snap)

    def test_changed_terms_are_scanned_in_bounded_admitted_blocks(self):
        enc = _VectorEncoder(np.random.default_rng(9).standard_normal((60, 8)))
        snap = self._build(enc, [self._source(i, f'pair{i // 2} trio{i // 3} only{i}') for i in range(50)],
                           max_degree=3, dense_candidates=2, posting_df_cap=6)
        vocab = len(snap._vocab)
        before = np.full(vocab, -1, dtype=np.int32)
        before[:] = [len(snap.postings.get(term, ())) for term in snap._vocab]  # every known term changed
        whole = snap._changed_terms(before, 6)
        real, blocks = np.flatnonzero, []

        def flatnonzero(mask):
            blocks.append(mask.size)
            return real(mask)

        with mock.patch.object(snapshot_module, '_TERM_SCAN_ROWS', 7), \
                mock.patch.object(snapshot_module.np, 'flatnonzero', side_effect=flatnonzero):
            blocked = snap._changed_terms(before, 6)
        np.testing.assert_array_equal(blocked, whole)
        self.assertTrue(whole.any())
        self.assertEqual((sum(blocks), max(blocks)), (vocab, 7))

        # The projection charges the per-term arrays and, when it is the largest phase, the scanned block.
        with mock.patch.object(snapshot_module, '_TERM_SCAN_BYTES', 1 << 30):
            self.assertGreaterEqual(snap._commit_peak_bytes(1, 1, 1, rebuild_graph=False), vocab << 30)
        base = snap._commit_peak_bytes(1, 1, 1, rebuild_graph=False)
        with mock.patch.object(snapshot_module, '_CHANGED_TERM_BYTES', snapshot_module._CHANGED_TERM_BYTES + 100):
            self.assertEqual(snap._commit_peak_bytes(1, 1, 1, rebuild_graph=False) - base, 100 * vocab)

    def test_vocabulary_growth_stays_inside_the_admitted_discovery(self):
        enc = _VectorEncoder(np.random.default_rng(9).standard_normal((12, 8)))
        words = 100_000
        huge = (self._source(10)[0], b'v10x pair1 ' + ' '.join(
            'w' + ''.join(t) for t in itertools.islice(itertools.product('bcdfghjklm', repeat=5), words)).encode())
        snap = self._build(enc, [self._source(i, f'pair{i // 2}') for i in range(10)], max_degree=3,
                           dense_candidates=1, posting_df_cap=6)
        vocab, n_prev = len(snap._vocab), snap._n
        allowance = vocab * snapshot_module._CHANGED_TERM_BYTES
        real_terms, real_owners, real_admit = (
            AtlasSnapshot._changed_terms, AtlasSnapshot._mark_signature_owners, snapshot_module._admit_dense_host_bytes)
        found, owners, admitted = [], [], {}

        def admit(nbytes, label):
            admitted[label] = nbytes
            return real_admit(nbytes, label)

        def changed(self_, before, old_cap):
            self.assertEqual(before.size, vocab)
            tracemalloc.start()
            try:
                mask = real_terms(self_, before, old_cap)
                found.append((mask.size, mask.nbytes + before.nbytes, tracemalloc.get_traced_memory()[1], int(mask.sum())))
            finally:
                tracemalloc.stop()
            return mask

        def mark(self_, terms, stop, repair):
            alone = np.zeros_like(repair)
            real_owners(self_, terms, stop, alone)
            owners.append((stop, np.flatnonzero(alone).tolist()))
            repair |= alone

        with mock.patch.object(snapshot_module, '_admit_dense_host_bytes', side_effect=admit), \
                mock.patch.object(AtlasSnapshot, '_changed_terms', autospec=True, side_effect=changed), \
                mock.patch.object(AtlasSnapshot, '_mark_signature_owners', autospec=True, side_effect=mark):
            snap.maintain(add_or_edit_sources=[huge], withdraw_sources=['s000'], encoder=enc, max_bytes=1 << 21)
        self.assertEqual(snap._n, n_prev + 1)  # one unit holds every new token
        self.assertGreaterEqual(len(snap._vocab), vocab + words)
        ((size, held, peak, n_changed),) = found
        self.assertEqual(size, vocab)  # the mask covers the vocabulary the commit was admitted for, nothing newer
        self.assertLessEqual(held, allowance)
        self.assertLess(peak, words // 10)
        self.assertLess(peak, admitted['unit staging'])
        self.assertGreater(n_changed, 0)
        ((stop, marked),) = owners
        self.assertEqual(stop, n_prev)
        self.assertIn(1, marked)  # the surviving owner of the withdrawn unit's term
        self._assert_enriched(snap)

        # The cap moves across postings of old and brand-new terms alike: only the old ones have a slot.
        snap = self._build(enc, [self._source(i, f'pair{i // 2}') for i in range(10)], max_degree=3, posting_df_cap=6)
        before = np.full(len(snap._vocab), -1, dtype=np.int32)
        novel = snap._term_id('brandnew')
        snap.postings['brandnew'] = dict(snap.postings['pair1'])
        mask = snap._changed_terms(before, 1)  # the cap grew over the two-member postings
        self.assertEqual((mask.size, novel), (before.size, before.size))
        self.assertTrue(mask[snap._vocab_lookup['pair1']])

    def test_repair_batches_carry_only_the_unfinished_tail(self):
        enc = _VectorEncoder(np.random.default_rng(13).standard_normal((60, 8)))
        for scan in (3, 8, 64):
            with self.subTest(scan=scan):
                snap = self._build(enc, [self._source(i, 'common') for i in range(40)], max_degree=2,
                                   dense_candidates=2, lex_candidates=2, posting_df_cap=100)
                real, batches = AtlasSnapshot._build_edges_for_units, []

                def build(self_, targets, **okw):
                    batches.append(list(targets))
                    return real(self_, targets, **okw)

                with mock.patch.object(snapshot_module, '_EDGE_BATCH_ROWS', 5), \
                        mock.patch.object(snapshot_module, '_ACTIVE_SCAN_ROWS', scan), \
                        mock.patch.object(AtlasSnapshot, '_build_edges_for_units', autospec=True, side_effect=build):
                    snap.maintain(add_or_edit_sources=[self._source(40, 'common')], withdraw_sources=['s007'],
                                  encoder=enc)
                repaired = [u for batch in batches for u in batch]
                self.assertEqual(repaired, sorted(snap.active_ids))  # every owner of `common`, once, in id order
                self.assertEqual([len(b) for b in batches], [5] * 8)
                self._assert_enriched(snap)

    def test_reverse_repair_is_blocked_and_admitted(self):
        enc = _VectorEncoder(np.random.default_rng(5).standard_normal((90, 8)))
        sources = [self._source(i, f'pair{i // 2} trio{i // 3}') for i in range(80)]
        kw = dict(max_degree=3, dense_candidates=2, posting_df_cap=6)
        edit = dict(add_or_edit_sources=[self._source(80, 'pair3 trio1'), self._source(81, 'pair9'),
                                         self._source(5, 'pair7')], withdraw_sources=['s010', 's011'], encoder=enc)
        real_score, real_build = snapshot_module._score_block, AtlasSnapshot._build_edges_for_units
        real_decode = quant_module.dequantize_unit_int8
        for storage in _STORAGES:
            with self.subTest(storage=storage):
                snap = self._build(enc, sources, dense_storage=storage, **kw)
                view = snap.freeze()
                before = {u: view.get_row(u) for u in range(80)}
                version = snap.data_version

                # Refused before any discovery, allocation or mutation.
                for label, call in (('unit staging', edit), ('maintenance commit', dict(withdraw_sources=['s010']))):
                    def refuse(nbytes, name, label=label):
                        if name == label:
                            raise MemoryError('insufficient headroom')

                    with mock.patch.object(snapshot_module, '_admit_dense_host_bytes', side_effect=refuse), \
                            mock.patch.object(AtlasSnapshot, '_incoming_rows') as incoming, \
                            mock.patch.object(snapshot_module, '_score_block') as score, \
                            self.assertRaises(MemoryError):
                        snap.maintain(**call)
                    incoming.assert_not_called(), score.assert_not_called()
                    self.assertEqual((snap.data_version, len(snap.active_ids)), (version, 80))

                shapes, decoded, batches = [], [], []

                def score(q, c):
                    shapes.append((q.shape[0], c.shape[0]))
                    return real_score(q, c)

                def decode(q, inv, *args, **okw):
                    decoded.append(1 if np.ndim(q) == 1 else len(q))
                    return real_decode(q, inv, *args, **okw)

                def build(self_, targets, **okw):
                    self.assertFalse(okw.get('to_base', False))
                    batches.append(list(targets))
                    return real_build(self_, targets, **okw)

                with mock.patch.object(snapshot_module, '_EDGE_BATCH_ROWS', 4), \
                        mock.patch.object(snapshot_module, '_EDGE_COL_BLOCK', 8), \
                        mock.patch.object(snapshot_module, '_DECODE_CHUNK_ROWS', 8), \
                        mock.patch.object(snapshot_module, '_ACTIVE_SCAN_ROWS', 8), \
                        mock.patch.object(snapshot_module, '_score_block', side_effect=score), \
                        mock.patch.object(quant_module, 'dequantize_unit_int8', side_effect=decode), \
                        mock.patch.object(AtlasSnapshot, '_build_edges_for_units', autospec=True, side_effect=build):
                    snap.maintain(**edit)
                self.assertTrue(shapes)
                self.assertLessEqual(max(r for r, _ in shapes), 4)
                self.assertLessEqual(max(c for _, c in shapes), 8)
                self.assertEqual(bool(decoded), storage == 'int8')
                self.assertLessEqual(max(decoded, default=0), 8)
                self.assertLessEqual(max(map(len, batches)), 4)
                repaired = [u for batch in batches for u in batch]
                self.assertEqual(len(repaired), len(set(repaired)))  # every changed row exactly once
                self.assertLessEqual({80, 81, 82}, set(repaired))
                self.assertLess(len(repaired), len(snap.active_ids))  # never an unconditional full rebuild
                self._assert_enriched(snap)
                self.assertEqual({u: view.get_row(u) for u in range(80)}, before)

        # Full rebuilds and graph-free snapshots run no incremental discovery at all.
        disabled = self._build(enc, sources, **{**kw, 'max_degree': 0})
        for snap, extra in ((snap, dict(enrich=True)), (snap, dict(rotate_epoch=True)),
                            (snap, dict(new_edge_scorer=_flipped_scorer)), (disabled, {})):
            with self.subTest(extra=extra), \
                    mock.patch.object(snapshot_module, '_score_block', side_effect=AssertionError('dense screen')), \
                    mock.patch.object(AtlasSnapshot, '_incoming_rows', side_effect=AssertionError('reverse scan')), \
                    mock.patch.object(AtlasSnapshot, '_mark_signature_owners', side_effect=AssertionError('owners')):
                snap.maintain(add_or_edit_sources=[self._source(82 + len(extra), 'pair2')],
                              withdraw_sources=['s020' if extra else 's021'], encoder=enc, **extra)


if __name__ == '__main__':
    unittest.main()
