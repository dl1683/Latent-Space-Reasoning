"""Correctness and regression tests for graph-build scalability (PR A)."""
from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from atlas.chunk import RawUnit, TOKENIZER_VERSION_V3
from atlas.embed import HashingEncoder
from atlas.snapshot import AtlasSnapshot, _select_topk_row_tiebreak


def _make_units_and_vecs(
    n_units: int = 160, dim: int = 32, seed: int = 12345, units_per_source: int = 4,
) -> tuple[list[RawUnit], np.ndarray, list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((n_units, dim)).astype(np.float32)
    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    multivecs = [vecs[i : i + 1] for i in range(n_units)]
    vocab = [f"term{i:03d}" for i in range(300)]
    units: list[RawUnit] = []
    for i in range(n_units):
        sid = i // units_per_source
        toks = [vocab[int(t)] for t in rng.integers(0, len(vocab), size=12)]
        text = " ".join(toks)
        units.append(
            RawUnit(
                source_id=f"doc_{sid:04d}.txt",
                source_version=f"v{sid:04d}",
                byte_start=0,
                byte_end=len(text.encode("utf-8")),
                line_start=1,
                line_end=1,
                sha256=f"{i:064x}",
                text=text,
            )
        )
    return units, vecs, multivecs


def _build(max_degree: int, n_units: int = 160, seed: int = 12345) -> AtlasSnapshot:
    units, vecs, mvs = _make_units_and_vecs(n_units=n_units, seed=seed)
    return AtlasSnapshot.build_from_precomputed(
        units,
        vecs,
        mvs,
        encoder_id=f"test-hash:d=32:s={seed}",
        max_degree=max_degree,
        tokenizer_version=TOKENIZER_VERSION_V3,
        redacted_text_provenance=True,
    )


def _all_rows(snap: AtlasSnapshot) -> dict[int, dict[int, float]]:
    return {uid: snap.get_row(uid) for uid in sorted(snap.active_ids)}


def test_select_topk_row_tiebreak_exact_and_edge_cases():
    rng = np.random.default_rng(7)
    # Random continuous scores + heavy discrete ties + k=1 and k=n
    cases = [
        (rng.standard_normal((12, 50)).astype(np.float32), 7),
        (rng.integers(-2, 3, size=(10, 40)).astype(np.float32), 8),
        (rng.integers(0, 2, size=(6, 15)).astype(np.float32), 1),
        (rng.standard_normal((5, 9)).astype(np.float32), 9),
        (np.zeros((4, 12), dtype=np.float32), 5),
    ]
    for scores, k in cases:
        col_ids = np.broadcast_to(np.arange(scores.shape[1], dtype=np.int64)[None, :], scores.shape)
        got_cols, got_vals = _select_topk_row_tiebreak(scores, col_ids, k)
        assert got_cols.shape == (scores.shape[0], k)
        assert got_vals.shape == (scores.shape[0], k)
        for r in range(scores.shape[0]):
            expected_order = np.lexsort((col_ids[r], -scores[r]))[:k]
            got_order = np.lexsort((got_cols[r], -got_vals[r]))
            np.testing.assert_array_equal(got_cols[r, got_order], col_ids[r, expected_order])
            np.testing.assert_array_equal(got_vals[r, got_order], scores[r, expected_order])


def test_graph_free_mode_and_reload(tmp_path):
    snap = _build(max_degree=0, n_units=80)
    assert snap._graph_storage_is_disabled()
    assert all(row == {} for row in _all_rows(snap).values())
    snap.save(tmp_path)
    reloaded = AtlasSnapshot.load(tmp_path)
    assert reloaded._graph_storage_is_disabled()
    assert all(row == {} for row in _all_rows(reloaded).values())


def test_degree_bound_determinism_and_reload(tmp_path):
    snap1 = _build(max_degree=16, n_units=120, seed=99)
    snap2 = _build(max_degree=16, n_units=120, seed=99)
    rows1, rows2 = _all_rows(snap1), _all_rows(snap2)
    assert rows1 == rows2
    for uid, row in rows1.items():
        assert len(row) <= 16
        assert uid not in row
        assert all(dst in snap1.active_ids for dst in row)
    snap1.save(tmp_path)
    reloaded = AtlasSnapshot.load(tmp_path)
    assert _all_rows(reloaded) == rows1


def test_csr_enabled_for_incremental_repair_batches_with_exact_parity():
    snap_csr = _build(max_degree=16, n_units=160, seed=42)
    snap_dict = _build(max_degree=16, n_units=160, seed=42)
    targets = list(range(0, 160, 2))  # 80 targets (>= 64), to_base=False

    seen_use_csr: list[bool] = []
    orig_iter = AtlasSnapshot._iter_exact_rows

    def spy_iter(self, valid_targets, degree, *, use_csr=False, _dense_phase_stats=None):
        seen_use_csr.append(bool(use_csr))
        return orig_iter(self, valid_targets, degree, use_csr=use_csr, _dense_phase_stats=_dense_phase_stats)

    with patch.object(AtlasSnapshot, "_iter_exact_rows", spy_iter):
        snap_csr._build_edges_for_units(targets, to_base=False)
    assert seen_use_csr == [True]

    snap_dict._build_edges_for_units(targets, to_base=False, _force_lexical_csr=False)
    assert _all_rows(snap_csr) == _all_rows(snap_dict)

    # Small batch (< 64) still uses dict path.
    seen_use_csr.clear()
    with patch.object(AtlasSnapshot, "_iter_exact_rows", spy_iter):
        snap_csr._build_edges_for_units(targets[:16], to_base=False)
    assert seen_use_csr == [False]


def test_non_positive_sig_weight_falls_back_to_dict_on_to_base_false():
    snap = _build(max_degree=16, n_units=128, seed=77)
    n_sig = int(snap._sig_off[snap._n])
    assert n_sig > 0
    snap._sig_w[0] = np.float32(0.0)

    seen_use_csr: list[bool] = []
    orig_iter = AtlasSnapshot._iter_exact_rows

    def spy_iter(self, valid_targets, degree, *, use_csr=False, _dense_phase_stats=None):
        seen_use_csr.append(bool(use_csr))
        return orig_iter(self, valid_targets, degree, use_csr=use_csr, _dense_phase_stats=_dense_phase_stats)

    with patch.object(AtlasSnapshot, "_iter_exact_rows", spy_iter):
        snap._build_edges_for_units(list(range(80)), to_base=False)
    assert seen_use_csr == [False]


def test_lazy_readonly_rows_match_eager_and_do_not_mutate():
    eager = _build(max_degree=16, n_units=120, seed=55)
    lazy = _build(max_degree=0, n_units=120, seed=55)
    anchors = [0, 37, 119]
    # Patch RAM admission only in case the test host has < 2 GiB free RAM.
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        ro_rows = lazy.build_exact_rows_readonly(anchors, degree=16)
    for a in anchors:
        assert ro_rows[a] == eager.get_row(a)
    assert lazy._graph_storage_is_disabled()
    assert all(lazy.get_row(a) == {} for a in anchors)


def test_incremental_withdraw_and_edit_no_stale_edges():
    enc = HashingEncoder(dim=64, seed=101, version=2)
    sources = [
        (f"s_{i:02d}.txt", f"Topic alpha beta gamma document number {i} with shared keyword_{i % 5} and unique_{i}.\n".encode())
        for i in range(40)
    ]
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            sources, enc, max_degree=16, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3
        )
        # Withdraw 10 sources and edit 10 sources.
        withdrawn = [f"s_{i:02d}.txt" for i in range(10)]
        edited = [
            (f"s_{i:02d}.txt", f"Updated replacement document {i} mentioning delta omega keyword_{i % 5}.\n".encode())
            for i in range(10, 20)
        ]
        snap.maintain(add_or_edit_sources=edited, withdraw_sources=withdrawn, encoder=enc)

        active = set(snap.active_ids)
        for sid in withdrawn:
            assert sid not in snap.source_to_units
        for uid in active:
            row = snap.get_row(uid)
            assert uid not in row
            assert len(row) <= 16
            assert set(row.keys()).issubset(active)
            # No duplicate edges (dict guarantees unique keys; verify base array row matches).
            if uid not in snap._delta_adj:
                k = int(snap._adj_len[uid])
                dsts = snap._adj_dst[uid, :k].tolist()
                assert len(dsts) == len(set(dsts))
                assert all(d in active for d in dsts)
        # Exact parity against a full enrich rebuild.
        inc_rows = _all_rows(snap)
        snap.maintain(enrich=True, encoder=enc)
        assert inc_rows == _all_rows(snap)
