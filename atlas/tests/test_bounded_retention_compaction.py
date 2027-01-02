"""Correctness, custody, withdrawal, and crash-safety tests for bounded-retention compaction (PR B)."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from atlas.chunk import TOKENIZER_VERSION_V3
from atlas.embed import HashingEncoder
from atlas.snapshot import AtlasSnapshot


def _enc(dim: int = 64, seed: int = 2026) -> HashingEncoder:
    return HashingEncoder(dim=dim, seed=seed, version=2)


def _docs(prefix: str, start: int, count: int, rev: int = 0) -> list[tuple[str, bytes]]:
    return [
        (
            f"{prefix}_{i:03d}.txt",
            f"Document {prefix} {i} revision {rev} about solar panel turbine grid_{i % 4} unique_{prefix}_{i}_r{rev}.\n".encode(),
        )
        for i in range(start, start + count)
    ]


def _arrays_dirs(root: Path) -> list[str]:
    return sorted(
        p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("arrays_")
    )


def _read_manifest(root: Path) -> dict:
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def _dir_bytes(root: Path) -> int:
    total = 0
    for p in root.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def _live_unit_map(snap: AtlasSnapshot) -> dict[tuple[str, int, int, str], np.ndarray]:
    """Map logical pointer identity -> raw vector for semantic equality checks across compaction."""
    out: dict[tuple[str, int, int, str], np.ndarray] = {}
    for uid in sorted(snap.active_ids):
        p = snap.pointers[uid]
        key = (p.source_id, p.byte_start, p.byte_end, p.sha256)
        out[key] = snap._x_row64(uid)
    return out


def test_retention_policy_validation(tmp_path):
    enc = _enc()
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            _docs("d", 0, 4), enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3
        )
        for bad_k in (-1, True, 1.5, "2"):
            with pytest.raises(ValueError, match="max_retained_generations"):
                snap.save(tmp_path, max_retained_generations=bad_k)  # type: ignore[arg-type]
        for bad_g in (-0.1, True, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="retention_grace_s"):
                snap.save(tmp_path, retention_grace_s=bad_g)  # type: ignore[arg-type]


def test_bounded_retention_caps_generation_dirs_and_keeps_window_readable(tmp_path):
    enc = _enc()
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            _docs("d", 0, 12), enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3
        )
        snap.save(tmp_path, max_retained_generations=2)
        seen_dirs = [_read_manifest(tmp_path)["arrays_dir"]]

        for step in range(1, 7):
            snap.maintain(
                add_or_edit_sources=_docs("d", 0, 3, rev=step),
                withdraw_sources=[f"d_{step + 3:03d}.txt"] if step <= 3 else [],
                encoder=enc,
            )
            snap.save(tmp_path, max_retained_generations=2)
            seen_dirs.append(_read_manifest(tmp_path)["arrays_dir"])

        # Current + at most 2 superseded = 3 arrays dirs total.
        dirs = _arrays_dirs(tmp_path)
        assert len(dirs) == 3
        assert set(dirs) == set(seen_dirs[-3:])
        # All 3 generations inside the retention window remain structurally intact.
        for d in dirs:
            assert (tmp_path / d / "active.npy").is_file()
            assert (tmp_path / d / "raw_x.npy").is_file()
        # Reload current generation succeeds cleanly.
        reloaded = AtlasSnapshot.load(tmp_path)
        assert reloaded._n_active == snap._n_active
        assert reloaded.lineage_id == snap.lineage_id


def test_pinned_generation_survives_compaction_and_retention_cap(tmp_path):
    enc = _enc()
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            _docs("d", 0, 10), enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3
        )
        snap.save(tmp_path, max_retained_generations=1)
        pinned_gen = _read_manifest(tmp_path)["arrays_dir"]

        for step in range(1, 6):
            snap.maintain(
                add_or_edit_sources=_docs("d", 0, 2, rev=step),
                withdraw_sources=[f"d_{step + 4:03d}.txt"] if step <= 2 else [],
                encoder=enc,
            )
            snap.save(tmp_path, max_retained_generations=1, pinned_generations={pinned_gen})

        # Pinned generation must remain on disk even though 5 newer generations passed.
        dirs = _arrays_dirs(tmp_path)
        assert pinned_gen in dirs
        assert len(dirs) == 3  # current + 1 unpinned retained + 1 pinned

        # Unpinning and collecting reclaims the pinned generation safely.
        stats = snap.collect_expired_generations(
            tmp_path, max_retained_generations=1, pinned_generations=()
        )
        assert stats["removed_generations"] == 1
        assert pinned_gen not in _arrays_dirs(tmp_path)


def test_collect_expired_generations_skips_pinned(tmp_path):
    enc = _enc()
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            _docs("d", 0, 6), enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3
        )
        snap.save(tmp_path)
        gen0 = _read_manifest(tmp_path)["arrays_dir"]
        snap.maintain(add_or_edit_sources=_docs("d", 0, 2, rev=1), encoder=enc)
        snap.save(tmp_path)
        stats = snap.collect_expired_generations(
            tmp_path, max_retained_generations=0, pinned_generations={gen0}
        )
        assert stats["skipped_pinned"] == 1
        assert stats["removed_generations"] == 0
        assert gen0 in _arrays_dirs(tmp_path)


def test_edit_withdraw_compact_restart_query_no_resurrection(tmp_path):
    enc = _enc()
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None), \
         patch("atlas.ram_guard.admit_host_ram_allocation", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            _docs("s", 0, 20), enc, max_degree=16, max_subspans=2, tokenizer_version=TOKENIZER_VERSION_V3
        )
        snap.save(tmp_path, max_retained_generations=2)
        orig_lineage = snap.lineage_id
        orig_epoch = snap.epoch_id
        orig_mu = snap.mu_epoch.copy()

        # Multiple edit + withdraw cycles with a secret-like unique marker.
        withdrawn_all = []
        for step in range(1, 5):
            edits = _docs("s", 0, 4, rev=step)
            edits.append((f"new_{step}.txt", f"Fresh added document {step} sentinel_{step}.\n".encode()))
            wd = [f"s_{step * 2 + 4:03d}.txt", f"s_{step * 2 + 5:03d}.txt"]
            withdrawn_all.extend(wd)
            snap.maintain(add_or_edit_sources=edits, withdraw_sources=wd, encoder=enc)
            snap.save(tmp_path, max_retained_generations=2)

        assert snap._n > snap._n_active
        before_dv = snap.data_version
        before_map = _live_unit_map(snap)
        before_census = dict(snap.source_census)
        before_retired = [list(x) for x in snap.retired_occurrences]
        before_live_sum = snap._live_x_sum.copy()

        compacted = snap.compact_retired_rows(tmp_path, max_retained_generations=1)
        assert compacted._n == compacted._n_active
        assert compacted.data_version == before_dv + 1
        assert compacted.lineage_id == orig_lineage
        assert compacted.epoch_id == orig_epoch
        np.testing.assert_array_equal(compacted.mu_epoch, orig_mu)
        np.testing.assert_allclose(compacted._live_x_sum, before_live_sum, atol=1e-12)
        assert compacted.source_census == before_census
        assert compacted.retired_occurrences == before_retired

        # Restart/reload from disk and verify zero withdrawn sources or names survive.
        reloaded = AtlasSnapshot.load(tmp_path)
        assert reloaded._n == reloaded._n_active
        for sid in withdrawn_all:
            assert sid not in reloaded.source_to_units
            assert sid not in reloaded.source_census
            assert sid not in reloaded._src_names
        # Active vectors and pointers match identically.
        after_map = _live_unit_map(reloaded)
        assert set(after_map.keys()) == set(before_map.keys())
        for k, v in before_map.items():
            np.testing.assert_allclose(after_map[k], v, atol=0.0)
        # Graph integrity: degree bound, no self loops, no dangling edges.
        active = set(reloaded.active_ids)
        for uid in active:
            row = reloaded.get_row(uid)
            assert uid not in row
            assert len(row) <= 16
            assert set(row.keys()).issubset(active)
        # Postings contain only active unit IDs.
        for term, plist in reloaded.postings.items():
            assert set(plist.keys()).issubset(active)
        # Further maintenance works cleanly after compaction.
        reloaded.maintain(add_or_edit_sources=_docs("s", 0, 1, rev=99), encoder=enc)
        reloaded.save(tmp_path, max_retained_generations=1)
        final = AtlasSnapshot.load(tmp_path)
        for sid in withdrawn_all:
            assert sid not in final.source_to_units


def test_compaction_interrupted_before_publish_preserves_old_generation(tmp_path):
    enc = _enc()
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            _docs("d", 0, 10), enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3
        )
        snap.save(tmp_path, max_retained_generations=2)
        snap.maintain(withdraw_sources=["d_000.txt", "d_001.txt"], encoder=enc)
        snap.save(tmp_path, max_retained_generations=2)

        old_manifest_bytes = (tmp_path / "manifest.json").read_bytes()
        old_dirs = _arrays_dirs(tmp_path)

        def boom(_token: str) -> None:
            raise RuntimeError("simulated crash before manifest swap")

        with pytest.raises(RuntimeError, match="simulated crash"):
            snap.compact_retired_rows(tmp_path, max_retained_generations=1, before_replace=boom)

        assert (tmp_path / "manifest.json").read_bytes() == old_manifest_bytes
        assert _arrays_dirs(tmp_path) == old_dirs
        reloaded = AtlasSnapshot.load(tmp_path)
        assert reloaded._n_active == 8
        assert "d_000.txt" not in reloaded.source_to_units


def test_compaction_interrupted_after_publish_recovers_and_is_idempotent(tmp_path):
    enc = _enc()
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            _docs("d", 0, 12), enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3
        )
        snap.save(tmp_path, max_retained_generations=0)
        snap.maintain(withdraw_sources=["d_000.txt", "d_001.txt", "d_002.txt"], encoder=enc)
        snap.save(tmp_path, max_retained_generations=0)

        # Simulate crash immediately after manifest swap (before trash cleanup finishes).
        with patch("atlas.snapshot._remove_owned_trash", return_value=False):
            compacted = snap.compact_retired_rows(tmp_path, max_retained_generations=0)

        # New generation must already be valid and queryable on restart.
        reloaded = AtlasSnapshot.load(tmp_path)
        assert reloaded._n == reloaded._n_active == 9
        assert "d_000.txt" not in reloaded.source_to_units

        # Retry collection finishes deleting leftover owned trash.
        stats = reloaded.collect_expired_generations(tmp_path, max_retained_generations=0)
        assert stats["removed_retry_trash"] >= 1
        assert not [p for p in tmp_path.iterdir() if p.name.startswith(".trash_")]

        # Repeated compaction on an already-compact snapshot is idempotent (no version bump, no growth).
        size_before = _dir_bytes(tmp_path)
        dv_before = compacted.data_version
        again = compacted.compact_retired_rows(tmp_path, max_retained_generations=0)
        assert again is compacted
        assert again.data_version == dv_before
        assert _dir_bytes(tmp_path) == size_before


def test_compaction_preserves_int8_storage_and_bounds_storage_over_churn(tmp_path):
    enc = _enc(dim=64)
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            _docs("q", 0, 20), enc, max_degree=0, max_subspans=1,
            dense_storage="int8", tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(tmp_path, max_retained_generations=1)
        sizes_after_cycle: list[int] = []
        for cycle in range(4):
            for step in range(3):
                rev = cycle * 3 + step + 1
                snap.maintain(
                    add_or_edit_sources=_docs("q", 0, 5, rev=rev),
                    encoder=enc,
                )
                snap.save(tmp_path, max_retained_generations=1)
            snap = snap.compact_retired_rows(tmp_path, max_retained_generations=1)
            sizes_after_cycle.append(_dir_bytes(tmp_path))

        # Storage must stay strictly bounded across repeated churn+compaction cycles.
        assert len(_arrays_dirs(tmp_path)) <= 2
        assert max(sizes_after_cycle) <= sizes_after_cycle[0] * 1.25
        reloaded = AtlasSnapshot.load(tmp_path)
        assert reloaded.dense_storage == "int8"
        assert reloaded._n == reloaded._n_active
        np.testing.assert_allclose(reloaded._live_x_sum, snap._live_x_sum, atol=1e-10)


def test_concurrent_reader_loading_old_gen_not_broken(tmp_path):
    enc = _enc()
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            _docs("c", 0, 12), enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3
        )
        snap.save(tmp_path, max_retained_generations=2)
        pinned_dir = _read_manifest(tmp_path)["arrays_dir"]
        old_snap = AtlasSnapshot.load(tmp_path)
        errors: list[Exception] = []

        def writer() -> None:
            try:
                cur = snap
                for step in range(1, 5):
                    cur.maintain(add_or_edit_sources=_docs("c", 0, 3, rev=step), encoder=enc)
                    cur.save(tmp_path, max_retained_generations=2, pinned_generations={pinned_dir})
                cur.compact_retired_rows(
                    tmp_path, max_retained_generations=1, pinned_generations={pinned_dir}
                )
            except Exception as exc:
                errors.append(exc)

        def reader() -> None:
            try:
                for _ in range(10):
                    # Verify pinned gen stays intact while writer compacts.
                    assert (tmp_path / pinned_dir / "raw_x.npy").is_file()
                    assert old_snap._n_active == 12
                    time.sleep(0.01)
            except Exception as exc:
                errors.append(exc)

        t_w = threading.Thread(target=writer)
        t_r = threading.Thread(target=reader)
        t_w.start()
        t_r.start()
        t_w.join(timeout=30)
        t_r.join(timeout=30)
        assert not errors
        assert pinned_dir in _arrays_dirs(tmp_path)


def test_compaction_refusal_happens_before_first_large_allocation_and_preserves_state(tmp_path):
    enc = _enc(dim=64)
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None), \
         patch("atlas.ram_guard.admit_host_ram_allocation", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            _docs("r", 0, 16), enc, max_degree=8, max_subspans=2, tokenizer_version=TOKENIZER_VERSION_V3
        )
        snap.save(tmp_path, max_retained_generations=2)
        snap.maintain(
            add_or_edit_sources=_docs("r", 0, 4, rev=1),
            withdraw_sources=["r_008.txt", "r_009.txt"],
            encoder=enc,
        )
        snap.save(tmp_path, max_retained_generations=2)

    assert snap._n > snap._n_active
    old_manifest_bytes = (tmp_path / "manifest.json").read_bytes()
    old_dirs = _arrays_dirs(tmp_path)
    old_map = _live_unit_map(snap)
    old_sources = set(snap.source_to_units.keys())
    old_dv = snap.data_version

    events: list[tuple[str, int | str]] = []
    orig_flatnonzero = np.flatnonzero
    orig_save = AtlasSnapshot.save

    def spy_admit(nbytes: int, label: str) -> None:
        events.append(("admit", nbytes))
        raise MemoryError(f"forced refusal before {label} ({nbytes} bytes)")

    def spy_flatnonzero(arr):
        events.append(("flatnonzero", int(np.asarray(arr).size)))
        return orig_flatnonzero(arr)

    def spy_save(self, *a, **kw):
        events.append(("save", self.data_version))
        return orig_save(self, *a, **kw)

    expected_peak = snap._compaction_peak_bytes(tmp_path)
    with patch("atlas.snapshot._admit_dense_host_bytes", side_effect=spy_admit), \
         patch("atlas.snapshot.np.flatnonzero", side_effect=spy_flatnonzero), \
         patch.object(AtlasSnapshot, "save", spy_save):
        with pytest.raises(MemoryError, match="full-row snapshot compaction"):
            snap.compact_retired_rows(tmp_path, max_retained_generations=1)

    # Admission MUST run and refuse before flatnonzero/old_uids/old_to_new/candidate/save.
    assert events == [("admit", expected_peak)]
    assert expected_peak > 0

    # Disk state and manifest bytes are completely untouched.
    assert (tmp_path / "manifest.json").read_bytes() == old_manifest_bytes
    assert _arrays_dirs(tmp_path) == old_dirs

    # Original snapshot remains intact and readable; reload also succeeds.
    assert snap.data_version == old_dv
    assert set(snap.source_to_units.keys()) == old_sources
    after_refusal_map = _live_unit_map(snap)
    assert set(after_refusal_map.keys()) == set(old_map.keys())
    for k, v in old_map.items():
        np.testing.assert_array_equal(after_refusal_map[k], v)
    reloaded = AtlasSnapshot.load(tmp_path)
    assert set(reloaded.source_to_units.keys()) == old_sources
    assert "r_008.txt" not in reloaded.source_to_units

    # Retry with sufficient headroom succeeds cleanly.
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        compacted = snap.compact_retired_rows(tmp_path, max_retained_generations=1)
    assert compacted._n == compacted._n_active
    assert compacted.data_version == old_dv + 1


def test_compaction_peak_estimator_accounts_for_storage_graph_and_total_rows():
    enc = _enc(dim=128)
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None), \
         patch("atlas.ram_guard.admit_host_ram_allocation", return_value=None):
        s_fp32_g0 = AtlasSnapshot.build_from_sources(
            _docs("e", 0, 12), enc, max_degree=0, max_subspans=2,
            dense_storage="fp32", tokenizer_version=TOKENIZER_VERSION_V3,
        )
        s_int8_g0 = AtlasSnapshot.build_from_sources(
            _docs("e", 0, 12), enc, max_degree=0, max_subspans=2,
            dense_storage="int8", tokenizer_version=TOKENIZER_VERSION_V3,
        )
        s_fp32_g16 = AtlasSnapshot.build_from_sources(
            _docs("e", 0, 12), enc, max_degree=16, max_subspans=2,
            dense_storage="fp32", tokenizer_version=TOKENIZER_VERSION_V3,
        )
        p_fp32_g0 = s_fp32_g0._compaction_peak_bytes()
        p_int8_g0 = s_int8_g0._compaction_peak_bytes()
        p_fp32_g16 = s_fp32_g16._compaction_peak_bytes()

        # FP32 dense payload exceeds INT8 + inv norms for matched active rows.
        assert p_fp32_g0 > p_int8_g0
        # Graph-enabled snapshot accounts for candidate + save() merged adjacency arrays.
        n_act = s_fp32_g16._n_active
        assert p_fp32_g16 - p_fp32_g0 >= 2 * n_act * 16 * 12

        # Withdrawing and replacing grows _n (and thus old_to_new / CSR bounds) even at fixed n_act.
        s_fp32_g0.maintain(add_or_edit_sources=_docs("e", 0, 6, rev=1), encoder=enc)
        assert s_fp32_g0._compaction_peak_bytes() > p_fp32_g0


@pytest.mark.parametrize("storage", ("fp32", "int8"))
def test_compaction_dense_arrays_are_independent_with_no_shared_backing(tmp_path, storage):
    enc = _enc(dim=64)
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            _docs("m", 0, 12), enc, max_degree=0, max_subspans=1,
            dense_storage=storage, tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(tmp_path, max_retained_generations=1)
        snap.maintain(withdraw_sources=["m_000.txt", "m_001.txt"], encoder=enc)
        snap.save(tmp_path, max_retained_generations=1)

        orig_x_before = snap._X.copy()
        orig_z_before = snap._Zb.copy()
        orig_xi_before = snap._X_inv.copy() if storage == "int8" else None
        orig_zi_before = snap._Zb_inv.copy() if storage == "int8" else None

        compacted = snap.compact_retired_rows(tmp_path, max_retained_generations=1)
        assert compacted._X.dtype == snap._X.dtype
        assert compacted._Zb.dtype == snap._Zb.dtype
        assert compacted._X.base is None
        assert compacted._Zb.base is None
        assert not np.shares_memory(compacted._X, snap._X)
        assert not np.shares_memory(compacted._Zb, snap._Zb)

        # Mutate candidate dense arrays and confirm predecessor is untouched.
        compacted._X[0, 0] = 0 if storage == "int8" else 999.0
        compacted._Zb[0, 0] = 0 if storage == "int8" else -999.0
        if storage == "int8":
            assert compacted._X_inv.base is None
            assert compacted._Zb_inv.base is None
            assert not np.shares_memory(compacted._X_inv, snap._X_inv)
            assert not np.shares_memory(compacted._Zb_inv, snap._Zb_inv)
            compacted._X_inv[0] = 123.0
            compacted._Zb_inv[0] = 456.0
            np.testing.assert_array_equal(snap._X_inv, orig_xi_before)
            np.testing.assert_array_equal(snap._Zb_inv, orig_zi_before)
        np.testing.assert_array_equal(snap._X, orig_x_before)
        np.testing.assert_array_equal(snap._Zb, orig_z_before)


def _trace_ref(snap: AtlasSnapshot, uid: int):
    from atlas.traces import UnitRef
    from atlas.snapshot import pointer_content_sha256

    ptr = snap.pointers[uid]
    entry = snap.source_census[ptr.source_id]
    return UnitRef(
        ptr.source_id,
        int(uid),
        int(entry["occurrence_id"]),
        pointer_content_sha256(ptr),
        entry["content_sha256"],
        entry.get("extractor_spec_sha256", ""),
    )


def test_compaction_migrates_traces_journal_tensions_and_blocks_old_ptrs(tmp_path):
    """Exact reproduction of dl1683's [retired, A, B] -> [A, B] UID-reuse hazard, fixed end to end."""
    from atlas.snapshot import pointer_content_sha256, pointer_location_identity
    from atlas.tensions import TensionStore
    from atlas.traces import ChangeJournal, Generation, TraceStore, make_ptr_id

    enc = _enc(dim=64)
    digest = "a" * 64
    docs = [
        ("00_retired.txt", b"Retired filler source placed at uid zero so A and B shift down.\n"),
        ("01_alpha.txt", b"Alpha solar array voltage spec 48V unique alpha passage.\n"),
        ("02_beta.txt", b"Beta turbine controller torque spec 90Nm unique beta passage.\n"),
    ]
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            docs, enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3
        )
        snap.save(tmp_path, max_retained_generations=2)
        gen0 = Generation.of(snap)
        census0 = {k: dict(v) for k, v in snap.source_census.items()}

        # Retire slot 0 so active layout is [retired, A, B].
        snap.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        snap.save(tmp_path, max_retained_generations=2)
        old_gen = Generation.of(snap)
        old_uid_a = snap.source_to_units["01_alpha.txt"][0]
        old_uid_b = snap.source_to_units["02_beta.txt"][0]
        assert old_uid_a > 0 and old_uid_b > old_uid_a
        old_fsha_a = snap.source_census["01_alpha.txt"]["content_sha256"]
        old_fsha_b = snap.source_census["02_beta.txt"]["content_sha256"]
        old_loc_a = pointer_location_identity(snap.pointers[old_uid_a], file_sha256=old_fsha_a)
        old_loc_b = pointer_location_identity(snap.pointers[old_uid_b], file_sha256=old_fsha_b)
        old_ptr_a = make_ptr_id(old_gen.cursor, old_uid_a)
        old_ptr_b = make_ptr_id(old_gen.cursor, old_uid_b)

        # Populate TraceStore (notes, conflict, unit signals, coaccess, churn), ChangeJournal, TensionStore.
        traces = TraceStore(old_gen, policy_digest=digest)
        ref_a, ref_b = _trace_ref(snap, old_uid_a), _trace_ref(snap, old_uid_b)
        traces.buffer_coaccess(old_gen, "01_alpha.txt", session="s1")
        traces.buffer_coaccess(old_gen, "02_beta.txt", session="s1")
        traces.flush_coaccess(old_gen, snap.source_census)
        traces.record("note", [ref_a], event_id="n-a", gen_cursor=old_gen.cursor, summary="alpha note")
        traces.record("note", [ref_b], event_id="n-b", gen_cursor=old_gen.cursor, summary="beta note")
        traces.record(
            "conflict", [ref_a, ref_b], event_id="c-ab", gen_cursor=old_gen.cursor, summary="alpha vs beta"
        )
        traces.record("access", [ref_a], event_id="a-a", gen_cursor=old_gen.cursor)
        traces.record("dead_end", [ref_b], event_id="d-b", gen_cursor=old_gen.cursor)
        before_sig_a = traces.channels(ref_a[:4])
        before_sig_b = traces.channels(ref_b[:4])
        traces.save(tmp_path)

        journal = ChangeJournal(gen0)
        journal.record_transition(old_gen, census0, snap.source_census)
        journal.save(tmp_path)

        tensions = TensionStore(old_gen)
        tensions.save(tmp_path)

        # Compact: [retired, A, B] -> [A, B]; A shifts into uid 0, B shifts into old uid of A.
        compacted = snap.compact_retired_rows(tmp_path, max_retained_generations=2)
        new_uid_a = compacted.source_to_units["01_alpha.txt"][0]
        new_uid_b = compacted.source_to_units["02_beta.txt"][0]
        assert compacted._n == compacted._n_active
        assert compacted.uid_epoch == 1
        assert new_uid_a == 0 and new_uid_a != old_uid_a
        assert new_uid_b == old_uid_a  # exact collision slot where naive UID reuse would alias A -> B
        assert compacted._last_compaction_trace_report == {
            "reset": None,
            "affected_notes": [],
            "affected_conflicts": [],
            "affected_sources": {},
        }

        # Simulate full restart: reload snapshot + all generation-bound sidecars from disk.
        reloaded = AtlasSnapshot.load(tmp_path)
        assert reloaded.uid_epoch == 1
        assert _read_manifest(tmp_path)["uid_epoch"] == 1
        new_gen = Generation.of(reloaded)

        # Old ptr_ids use a completely different cursor hash prefix and cannot match new pointers.
        new_ptr_a = make_ptr_id(new_gen.cursor, new_uid_a)
        new_ptr_b = make_ptr_id(new_gen.cursor, new_uid_b)
        assert old_ptr_a.rsplit("_", 1)[0] != new_ptr_a.rsplit("_", 1)[0]
        assert old_ptr_b.rsplit("_", 1)[0] != new_ptr_b.rsplit("_", 1)[0]

        r_traces = TraceStore.load(tmp_path, new_gen, policy_digest=digest)
        assert r_traces.load_status == "ok"
        assert len(r_traces.agent_notes) == 2
        notes_by_sum = {r["summary"]: r["units"] for r in r_traces.agent_notes}
        assert notes_by_sum["alpha note"] == [
            ["01_alpha.txt", new_uid_a, ref_a.occurrence, pointer_content_sha256(reloaded.pointers[new_uid_a])]
        ]
        assert notes_by_sum["beta note"] == [
            ["02_beta.txt", new_uid_b, ref_b.occurrence, pointer_content_sha256(reloaded.pointers[new_uid_b])]
        ]
        # Verify migrated notes dereference to exact original native locations (never swapped).
        na_uid = notes_by_sum["alpha note"][0][1]
        nb_uid = notes_by_sum["beta note"][0][1]
        assert pointer_location_identity(reloaded.pointers[na_uid], file_sha256=old_fsha_a) == old_loc_a
        assert pointer_location_identity(reloaded.pointers[nb_uid], file_sha256=old_fsha_b) == old_loc_b

        # Conflict links migrated (A, B) endpoints.
        assert len(r_traces.conflict_trails) == 1
        assert {tuple(u) for u in r_traces.conflict_trails[0]["units"]} == {
            ("01_alpha.txt", new_uid_a, ref_a.occurrence, ref_a.span_digest),
            ("02_beta.txt", new_uid_b, ref_b.occurrence, ref_b.span_digest),
        }

        # Unit signals moved exactly to new UIDs; old numeric keys do not linger.
        assert ("01_alpha.txt", old_uid_a, ref_a.occurrence, ref_a.span_digest) not in r_traces.units
        assert ("02_beta.txt", old_uid_b, ref_b.occurrence, ref_b.span_digest) not in r_traces.units
        after_sig_a = r_traces.channels(("01_alpha.txt", new_uid_a, ref_a.occurrence, ref_a.span_digest))
        after_sig_b = r_traces.channels(("02_beta.txt", new_uid_b, ref_b.occurrence, ref_b.span_digest))
        assert after_sig_a["access_fast"] == pytest.approx(before_sig_a["access_fast"])
        assert after_sig_a["access_slow"] == pytest.approx(before_sig_a["access_slow"])
        assert after_sig_b["inhibit_fast"] == pytest.approx(before_sig_b["inhibit_fast"])

        # Coaccess edges preserved across compaction.
        assert "01_alpha.txt\x0002_beta.txt" in r_traces.coaccess_edges

        # ChangeJournal and TensionStore advanced cleanly to the compacted generation.
        r_journal = ChangeJournal.load(tmp_path, new_gen)
        assert r_journal.load_status == "ok"
        assert r_journal.query_since(old_gen.cursor)["history_status"] == "ok"
        assert r_journal.query_since(gen0.cursor)["history_status"] == "ok"
        r_tensions = TensionStore.load(tmp_path, new_gen)
        assert r_tensions.load_status == "ok"


def test_trace_rebind_fails_closed_without_remap_or_with_invalid_remap(tmp_path):
    from atlas.traces import Generation, TraceError, TraceStore

    enc = _enc(dim=64)
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            [("a.txt", b"Alpha doc content.\n"), ("b.txt", b"Beta doc content.\n")],
            enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(tmp_path)
        old_gen = Generation.of(snap)
        new_gen = Generation(old_gen.lineage, old_gen.epoch_id, old_gen.data_version + 1, "b" * 64)
        ua = snap.source_to_units["a.txt"][0]
        ub = snap.source_to_units["b.txt"][0]
        ra, rb = _trace_ref(snap, ua), _trace_ref(snap, ub)

        traces = TraceStore(old_gen)
        traces.buffer_coaccess(old_gen, "a.txt", session="s")
        traces.buffer_coaccess(old_gen, "b.txt", session="s")
        traces.flush_coaccess(old_gen, snap.source_census)
        r_n1 = traces.record("note", [ra], event_id="n1", gen_cursor=old_gen.cursor, summary="note a")
        r_c1 = traces.record("conflict", [ra, rb], event_id="c1", gen_cursor=old_gen.cursor, summary="a vs b")
        traces.record("access", [ra], event_id="u1", gen_cursor=old_gen.cursor)

        # Duplicate target UID or bool key/value rejected before mutating state.
        with pytest.raises(TraceError, match="invalid_uid_remap"):
            traces.on_corpus_delta(new_gen, snap.source_census, uid_remap={ua: 0, ub: 0}, uid_renumbered=True)
        with pytest.raises(TraceError, match="invalid_uid_remap"):
            traces.on_corpus_delta(new_gen, snap.source_census, uid_remap={True: 0}, uid_renumbered=True)  # type: ignore[dict-item]
        assert traces.generation == old_gen
        assert len(traces.agent_notes) == 1

        # Missing remap when uid_renumbered=True fails closed: retire 4-tuple records and report loss.
        report = traces.on_corpus_delta(
            new_gen, snap.source_census, active_unit_ids={0, 1}, uid_renumbered=True
        )
        assert report["reset"] is None
        assert report["affected_notes"] == [r_n1["record_id"]]
        assert report["affected_conflicts"] == [r_c1["record_id"]]
        assert report["affected_sources"] == {
            r_n1["record_id"]: ["a.txt"],
            r_c1["record_id"]: ["a.txt", "b.txt"],
        }
        assert traces.agent_notes == []
        assert traces.conflict_trails == []
        assert traces.units == {}
        assert "a.txt\x00b.txt" in traces.coaccess_edges


def test_same_source_identical_passages_distinct_locators_never_alias(tmp_path):
    from atlas.snapshot import (
        DerivedPointer,
        pointer_content_sha256,
        pointer_location_identity,
    )
    from atlas.traces import Generation, TraceStore

    # 1. Raw identical spans at two distinct byte offsets inside the same file.
    block = ("alpha beta gamma delta epsilon " * 12).strip() + "\n"
    sep = "\n\n" + ("separator line " * 10).strip() + "\n\n"
    same_text = (block + sep + block).encode("utf-8")
    enc = _enc(dim=64)
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            [("00_retired.txt", b"Retired filler ahead of dup source.\n"), ("dup.txt", same_text)],
            enc, max_degree=0, max_subspans=8, min_bytes=64, max_bytes=400, overlap_bytes=0,
            tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(tmp_path)
        snap.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        snap.save(tmp_path)
        old_gen = Generation.of(snap)
        dup_uids = snap.source_to_units["dup.txt"]
        assert len(dup_uids) >= 2
        fsha = snap.source_census["dup.txt"]["content_sha256"]
        # Find two units with identical content digest (or construct two DerivedPointers below too).
        p1, p2 = snap.pointers[dup_uids[0]], snap.pointers[dup_uids[-1]]
        assert pointer_location_identity(p1, file_sha256=fsha) != pointer_location_identity(p2, file_sha256=fsha)

        # Save notes on both distinct units, then compact and verify each stays bound to its own offset.
        old_loc_1 = pointer_location_identity(p1, file_sha256=fsha)
        old_loc_2 = pointer_location_identity(p2, file_sha256=fsha)
        traces = TraceStore(old_gen)
        r1, r2 = _trace_ref(snap, dup_uids[0]), _trace_ref(snap, dup_uids[-1])
        traces.record("note", [r1], event_id="p1", gen_cursor=old_gen.cursor, summary="first span")
        traces.record("note", [r2], event_id="p2", gen_cursor=old_gen.cursor, summary="last span")
        traces.save(tmp_path)

        compacted = snap.compact_retired_rows(tmp_path, max_retained_generations=2)
        r_traces = TraceStore.load(tmp_path, Generation.of(compacted))
        assert r_traces.load_status == "ok"
        by_sum = {r["summary"]: r["units"][0] for r in r_traces.agent_notes}
        assert pointer_location_identity(compacted.pointers[by_sum["first span"][1]], file_sha256=fsha) == old_loc_1
        assert pointer_location_identity(compacted.pointers[by_sum["last span"][1]], file_sha256=fsha) == old_loc_2

    # 2. Identical text at distinct DerivedPointer locators (pdf:page=1 vs pdf:page=2):
    #    pointer_content_sha256 collides, pointer_location_identity distinguishes them,
    #    and verify_unit rejects a swapped remap instead of aliasing page 1 -> page 2.
    same_fsha = "1" * 64
    spec_sha = "2" * 64
    span_sha = "3" * 64
    d1 = DerivedPointer(10, "doc.pdf", same_fsha[:16], same_fsha, spec_sha, "pdf:page=1", 0, 20, span_sha, 0, 1)
    d2 = DerivedPointer(11, "doc.pdf", same_fsha[:16], same_fsha, spec_sha, "pdf:page=2", 0, 20, span_sha, 0, 2)
    assert pointer_content_sha256(d1) == pointer_content_sha256(d2)
    assert pointer_location_identity(d1, file_sha256=same_fsha) != pointer_location_identity(d2, file_sha256=same_fsha)

    from atlas.traces import UnitRef
    g1 = Generation("a" * 32, 0, 1, "4" * 64)
    g2 = Generation("a" * 32, 0, 2, "5" * 64)
    ts = TraceStore(g1)
    r_dp1 = ts.record("note", [UnitRef("doc.pdf", 10, 1, span_sha, same_fsha, spec_sha)],
                      event_id="dp1", gen_cursor=g1.cursor, summary="page one")
    census = {"doc.pdf": {"content_sha256": same_fsha, "extractor_spec_sha256": spec_sha, "occurrence_id": 1}}
    rep = ts.on_corpus_delta(
        g2, census,
        active_unit_ids={0},
        uid_remap={10: 0},
        verify_unit=lambda _k, _nu: (
            pointer_location_identity(d1, file_sha256=same_fsha)
            == pointer_location_identity(d2, file_sha256=same_fsha)
        ),
        uid_renumbered=True,
    )
    assert ts.agent_notes == []
    assert rep["affected_notes"] == [r_dp1["record_id"]]


def test_compaction_crash_before_trace_migrate_fails_closed_on_reload(tmp_path):
    from atlas.traces import Generation, TraceStore

    enc = _enc(dim=64)
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            [("00_retired.txt", b"Retired row.\n"), ("01_keep.txt", b"Keep row.\n")],
            enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(tmp_path)
        snap.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        snap.save(tmp_path)
        old_gen = Generation.of(snap)

        traces = TraceStore(old_gen)
        keep_uid = snap.source_to_units["01_keep.txt"][0]
        traces.record("note", [_trace_ref(snap, keep_uid)], event_id="k1", gen_cursor=old_gen.cursor, summary="keep")
        traces.save(tmp_path)

        with patch.object(TraceStore, "save", side_effect=OSError("simulated post-commit crash")):
            with pytest.raises(OSError, match="simulated post-commit crash"):
                snap.compact_retired_rows(tmp_path, max_retained_generations=2)

        # Snapshot committed, old traces stayed bound to old_gen -> reload fails closed (never silent rebind).
        reloaded = AtlasSnapshot.load(tmp_path)
        assert reloaded._n == reloaded._n_active
        r_traces = TraceStore.load(tmp_path, Generation.of(reloaded))
        assert r_traces.load_status == "generation_mismatch"
        assert r_traces.agent_notes == []

        # Explicit recovery using the durable migration record restores the note without the old snapshot.
        rec = AtlasSnapshot.recover_compaction_migration(tmp_path)
        assert rec["status"] == "migrated"
        assert rec["sidecars"]["traces"] == "migrated"
        r_after = TraceStore.load(tmp_path, Generation.of(reloaded))
        assert r_after.load_status == "ok"
        assert [r["summary"] for r in r_after.agent_notes] == ["keep"]


def test_compaction_rebinds_media_sidecars_and_preserves_media_notes(tmp_path):
    from atlas.media_obs import MediaCensus, MediaObservationStore
    from atlas.traces import Generation, TraceError, TraceStore

    enc = _enc(dim=64)
    img_sha = "c" * 64
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            [("00_retired.txt", b"Retired filler.\n"), ("01_keep.txt", b"Keep text.\n")],
            enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(tmp_path)
        snap.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        snap.save(tmp_path)
        old_gen = Generation.of(snap)

        media = MediaCensus(old_gen)
        media.update(old_gen, {"photo.png": (img_sha, 123)})
        media.save(tmp_path)
        obs = MediaObservationStore(old_gen)
        obs.save(tmp_path)

        # rebind rejects lineage mismatch or regressing generation.
        with pytest.raises(TraceError, match="generation_mismatch"):
            media.rebind(Generation("f" * 32, old_gen.epoch_id, old_gen.data_version + 1, "d" * 64))
        with pytest.raises(TraceError, match="generation_mismatch"):
            media.rebind(Generation(old_gen.lineage, old_gen.epoch_id, max(0, old_gen.data_version - 1), "d" * 64))

        src = media.sources["photo.png"]
        from atlas.media_obs import resolve_endpoint
        mref = resolve_endpoint(media, obs, src.pointer)[0]
        keep_uid = snap.source_to_units["01_keep.txt"][0]
        traces = TraceStore(old_gen)
        traces.record("note", [mref], event_id="m1", gen_cursor=old_gen.cursor, summary="photo note")
        traces.record("note", [_trace_ref(snap, keep_uid)], event_id="t1", gen_cursor=old_gen.cursor, summary="text note")
        traces.save(tmp_path)

        compacted = snap.compact_retired_rows(tmp_path, max_retained_generations=2)
        new_gen = Generation.of(compacted)
        r_media = MediaCensus.load(tmp_path, new_gen)
        r_obs = MediaObservationStore.load(tmp_path, new_gen)
        r_traces = TraceStore.load(tmp_path, new_gen)
        assert r_media.load_status == "ok" and "photo.png" in r_media.sources
        assert r_obs.load_status == "ok"
        assert r_traces.load_status == "ok"
        summaries = {r["summary"] for r in r_traces.agent_notes}
        assert summaries == {"photo note", "text note"}
        assert compacted._last_compaction_trace_report == {
            "reset": None,
            "affected_notes": [],
            "affected_conflicts": [],
            "affected_sources": {},
        }


def test_compaction_preserves_lazy_line_hashes_across_load_save_reload(tmp_path):
    """Load -> compact -> save -> reload must preserve serialized redacted line hashes and exact deltas."""
    from atlas.snapshot import (
        _LINE_HASH_FILES_REDACTED,
        _LINE_HASH_KEY_REDACTED,
    )

    enc = _enc(dim=64)
    docs = [
        ("00_retired.txt", b"ret line 1\nret line 2\nret line 3\n"),
        ("01_keep.txt", b"keep alpha 1\nkeep beta 2\nkeep gamma 3\nkeep delta 4\n"),
    ]
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            docs, enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3
        )
        snap.save(tmp_path, max_retained_generations=2)
        snap.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        snap.save(tmp_path, max_retained_generations=2)
        expected_lh = dict(snap._active_line_hashes)
        assert list(expected_lh.keys()) == ["01_keep.txt"]

        # Fresh load keeps line hashes lazy.
        reloaded = AtlasSnapshot.load(tmp_path)
        assert reloaded.__dict__.get("_line_hash_store") is None
        assert reloaded.__dict__.get("_line_hashes_file") is not None
        assert reloaded.__dict__.get("_line_hashes_sources") == ("01_keep.txt",)

        # Refused compaction must NOT mutate the predecessor's lazy state.
        with patch("atlas.snapshot._admit_dense_host_bytes", side_effect=MemoryError("refused")):
            with pytest.raises(MemoryError, match="refused"):
                reloaded.compact_retired_rows(tmp_path, max_retained_generations=2)
        assert reloaded.__dict__.get("_line_hash_store") is None
        assert reloaded.__dict__.get("_line_hashes_file") is not None

        # Successful compaction materializes and persists the redacted sidecar cleanly.
        compacted = reloaded.compact_retired_rows(tmp_path, max_retained_generations=2)
        assert reloaded.__dict__.get("_line_hash_store") is None  # predecessor still unmutated
        assert compacted._active_line_hashes == expected_lh

        manifest = _read_manifest(tmp_path)
        adir = tmp_path / manifest["arrays_dir"]
        assert manifest[_LINE_HASH_KEY_REDACTED] == ["01_keep.txt"]
        off = np.load(adir / _LINE_HASH_FILES_REDACTED[0], allow_pickle=False)
        digests = np.load(adir / _LINE_HASH_FILES_REDACTED[1], allow_pickle=False)
        assert off.tolist() == [0, len(expected_lh["01_keep.txt"])]
        assert digests.shape[0] == len(expected_lh["01_keep.txt"])

        # Reload and edit line 2: must classify exact delta, never "unknown".
        r2 = AtlasSnapshot.load(tmp_path)
        assert r2._active_line_hashes == expected_lh
        r2.maintain(
            add_or_edit_sources=[("01_keep.txt", b"keep alpha 1\nkeep BETA EDITED 2\nkeep gamma 3\nkeep delta 4\n")],
            encoder=enc,
        )
        entry = r2.source_census["01_keep.txt"]
        assert entry["delta_status"] == "exact"
        assert entry["changed_line_intervals"] == ((2, 2),)


def test_compaction_refused_while_daemon_lock_held_and_released_on_exit(tmp_path):
    """Cross-process and in-process `daemon.lock` exclusion, plus release on success/exception/kill."""
    import subprocess
    import sys
    from atlas.snapshot import SnapshotConflict, _exclusive_maintenance_lock

    enc = _enc(dim=64)
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            [("00_retired.txt", b"Retired filler.\n"), ("01_keep.txt", b"Keep row.\n")],
            enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(tmp_path, max_retained_generations=2)
        snap.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        snap.save(tmp_path, max_retained_generations=2)
        manifest_before = (tmp_path / "manifest.json").read_bytes()
        dirs_before = _arrays_dirs(tmp_path)

        # 1. Cross-process lock holder (simulates live daemon).
        holder_code = (
            "import os, sys, time\n"
            "from atlas.snapshot import _try_os_lock, _os_unlock\n"
            "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)\n"
            "assert _try_os_lock(fd)\n"
            "print('LOCKED', flush=True)\n"
            "sys.stdin.readline()\n"
            "_os_unlock(fd)\n"
            "os.close(fd)\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", holder_code, str(tmp_path / "daemon.lock")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            assert proc.stdout.readline().strip() == "LOCKED"
            with pytest.raises(SnapshotConflict, match="daemon.lock busy"):
                snap.compact_retired_rows(tmp_path, max_retained_generations=2)
            assert (tmp_path / "manifest.json").read_bytes() == manifest_before
            assert _arrays_dirs(tmp_path) == dirs_before
            # Force-terminate process: OS must release daemon.lock with no stale lock.
            proc.kill()
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)

        # 2. In-process lock holder (same-process threaded daemon).
        # With aligned order (os_lock -> tlock), Windows rejects at daemon.lock first;
        # holding only tlock explicitly tests the second lock stage and OS unlock on failure.
        with _exclusive_maintenance_lock(tmp_path, action="simulated_daemon"):
            with pytest.raises(SnapshotConflict, match="daemon.lock busy|currently held in-process"):
                snap.compact_retired_rows(tmp_path, max_retained_generations=2)
        from atlas.snapshot import _process_daemon_lock
        tlock = _process_daemon_lock(tmp_path)
        assert tlock.acquire(blocking=False)
        try:
            with pytest.raises(SnapshotConflict, match="currently held in-process"):
                snap.compact_retired_rows(tmp_path, max_retained_generations=2)
        finally:
            tlock.release()
        # OS lock must have been unlocked when tlock acquisition failed.
        with _exclusive_maintenance_lock(tmp_path, action="verify_os_unlocked"):
            pass

        # 3. Exception inside compaction releases lock cleanly.
        with patch("atlas.snapshot._admit_dense_host_bytes", side_effect=MemoryError("boom")):
            with pytest.raises(MemoryError, match="boom"):
                snap.compact_retired_rows(tmp_path, max_retained_generations=2)

        # 4. Lock is free; compaction succeeds and releases lock cleanly afterward.
        compacted = snap.compact_retired_rows(tmp_path, max_retained_generations=2)
        assert compacted._n == compacted._n_active
        with _exclusive_maintenance_lock(tmp_path, action="post_compaction_check"):
            pass


def test_compaction_crash_before_manifest_replace_aborts_intent_cleanly(tmp_path):
    from atlas.snapshot import COMPACTION_MIGRATION_FILENAME
    from atlas.traces import Generation, TraceStore

    enc = _enc(dim=64)
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            [("00_retired.txt", b"Retired filler.\n"), ("01_keep.txt", b"Keep row.\n")],
            enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(tmp_path, max_retained_generations=2)
        snap.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        snap.save(tmp_path, max_retained_generations=2)
        old_gen = Generation.of(snap)
        old_manifest = (tmp_path / "manifest.json").read_bytes()

        traces = TraceStore(old_gen)
        uid = snap.source_to_units["01_keep.txt"][0]
        traces.record("note", [_trace_ref(snap, uid)], event_id="k1", gen_cursor=old_gen.cursor, summary="keep note")
        traces.save(tmp_path)

        def _crash(_tok):
            # Intent record must already be persisted before manifest replacement.
            assert (tmp_path / COMPACTION_MIGRATION_FILENAME).is_file()
            raise RuntimeError("crash before manifest replace")

        with pytest.raises(RuntimeError, match="crash before manifest replace"):
            snap.compact_retired_rows(tmp_path, max_retained_generations=2, before_replace=_crash)

        # Intent cleaned up, manifest untouched, old traces intact.
        assert not (tmp_path / COMPACTION_MIGRATION_FILENAME).exists()
        assert (tmp_path / "manifest.json").read_bytes() == old_manifest
        assert TraceStore.load(tmp_path, old_gen).load_status == "ok"

        # If a pre-commit intent record survived a hard kill, recovery aborts it cleanly.
        intent = snap._prepare_compaction_migration_record(
            tmp_path, snap, np.array([-1, 0], dtype=np.int64), old_gen=old_gen,
        )
        from atlas.snapshot import _write_compaction_migration
        _write_compaction_migration(tmp_path, intent)
        rec = AtlasSnapshot.recover_compaction_migration(tmp_path)
        assert rec["status"] == "aborted_pre_commit"
        assert not (tmp_path / COMPACTION_MIGRATION_FILENAME).exists()
        assert TraceStore.load(tmp_path, old_gen).load_status == "ok"


def test_compaction_crash_immediately_after_manifest_commit_recovers_without_old_snapshot(tmp_path):
    """Simulate hard kill immediately after manifest swap (to_generation=None); recover from disk only."""
    from atlas.snapshot import COMPACTION_MIGRATION_FILENAME, pointer_location_identity
    from atlas.tensions import TensionStore
    from atlas.traces import ChangeJournal, Generation, TraceStore

    enc = _enc(dim=64)
    digest = "a" * 64
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            [("00_retired.txt", b"Retired slot.\n"), ("01_alpha.txt", b"Alpha content.\n"), ("02_beta.txt", b"Beta content.\n")],
            enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(tmp_path, max_retained_generations=2)
        gen0 = Generation.of(snap)
        c0 = {k: dict(v) for k, v in snap.source_census.items()}
        snap.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        snap.save(tmp_path, max_retained_generations=2)
        old_gen = Generation.of(snap)

        ua = snap.source_to_units["01_alpha.txt"][0]
        ub = snap.source_to_units["02_beta.txt"][0]
        fsha_a = snap.source_census["01_alpha.txt"]["content_sha256"]
        fsha_b = snap.source_census["02_beta.txt"]["content_sha256"]
        loc_a = pointer_location_identity(snap.pointers[ua], file_sha256=fsha_a)
        loc_b = pointer_location_identity(snap.pointers[ub], file_sha256=fsha_b)

        traces = TraceStore(old_gen, policy_digest=digest)
        traces.record("note", [_trace_ref(snap, ua)], event_id="na", gen_cursor=old_gen.cursor, summary="alpha note")
        traces.record("note", [_trace_ref(snap, ub)], event_id="nb", gen_cursor=old_gen.cursor, summary="beta note")
        traces.save(tmp_path)
        journal = ChangeJournal(gen0)
        journal.record_transition(old_gen, c0, snap.source_census)
        journal.save(tmp_path)
        TensionStore(old_gen).save(tmp_path)

        # Simulate crash right after cand.save() replaced manifest.json (before to_generation stamped).
        class _HardCrash(BaseException):
            pass

        real_write = __import__("atlas.snapshot", fromlist=["_write_compaction_migration"])._write_compaction_migration
        calls = {"n": 0}

        def _write_once(d, p):
            calls["n"] += 1
            if calls["n"] == 2:
                raise _HardCrash("killed immediately after manifest swap")
            return real_write(d, p)

        with patch("atlas.snapshot._write_compaction_migration", side_effect=_write_once):
            with pytest.raises(_HardCrash):
                snap.compact_retired_rows(tmp_path, max_retained_generations=2)

        assert (tmp_path / COMPACTION_MIGRATION_FILENAME).is_file()
        # Drop old snapshot completely; reload compacted snapshot from disk.
        del snap
        reloaded = AtlasSnapshot.load(tmp_path)
        assert reloaded._n == reloaded._n_active
        new_gen = Generation.of(reloaded)
        # Before recovery, TraceStore fails closed with generation_mismatch.
        assert TraceStore.load(tmp_path, new_gen, policy_digest=digest).load_status == "generation_mismatch"

        # Calling compact_retired_rows() on the compacted snapshot runs recovery BEFORE no-op!
        out_snap = reloaded.compact_retired_rows(tmp_path, max_retained_generations=2)
        assert out_snap is reloaded
        assert not (tmp_path / COMPACTION_MIGRATION_FILENAME).exists()

        r_traces = TraceStore.load(tmp_path, new_gen, policy_digest=digest)
        assert r_traces.load_status == "ok"
        by_sum = {r["summary"]: r["units"][0][1] for r in r_traces.agent_notes}
        assert pointer_location_identity(reloaded.pointers[by_sum["alpha note"]], file_sha256=fsha_a) == loc_a
        assert pointer_location_identity(reloaded.pointers[by_sum["beta note"]], file_sha256=fsha_b) == loc_b
        assert ChangeJournal.load(tmp_path, new_gen).load_status == "ok"
        assert TensionStore.load(tmp_path, new_gen).load_status == "ok"

        # Repeated recovery is idempotent.
        assert AtlasSnapshot.recover_compaction_migration(tmp_path)["status"] == "none"


def test_compaction_crash_during_journal_migration_resumes_idempotently(tmp_path):
    from atlas.snapshot import COMPACTION_MIGRATION_FILENAME
    from atlas.traces import ChangeJournal, Generation, TraceStore

    enc = _enc(dim=64)
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            [("00_retired.txt", b"Retired slot.\n"), ("01_keep.txt", b"Keep row.\n")],
            enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(tmp_path, max_retained_generations=2)
        gen0 = Generation.of(snap)
        c0 = {k: dict(v) for k, v in snap.source_census.items()}
        snap.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        snap.save(tmp_path, max_retained_generations=2)
        old_gen = Generation.of(snap)

        uid = snap.source_to_units["01_keep.txt"][0]
        traces = TraceStore(old_gen)
        traces.record("note", [_trace_ref(snap, uid)], event_id="k1", gen_cursor=old_gen.cursor, summary="keep")
        traces.save(tmp_path)
        journal = ChangeJournal(gen0)
        journal.record_transition(old_gen, c0, snap.source_census)
        journal.save(tmp_path)

        with patch.object(ChangeJournal, "save", side_effect=OSError("journal disk hiccup")):
            with pytest.raises(OSError, match="journal disk hiccup"):
                snap.compact_retired_rows(tmp_path, max_retained_generations=2)

        assert (tmp_path / COMPACTION_MIGRATION_FILENAME).is_file()
        traces_bytes_before = (tmp_path / TraceStore.FILENAME).read_bytes()

        rec = AtlasSnapshot.recover_compaction_migration(tmp_path)
        assert rec["status"] == "migrated"
        assert rec["sidecars"]["traces"] == "already_current"
        assert rec["sidecars"]["journal"] == "migrated"
        assert (tmp_path / TraceStore.FILENAME).read_bytes() == traces_bytes_before
        assert not (tmp_path / COMPACTION_MIGRATION_FILENAME).exists()


def test_compaction_corrupt_migration_record_fails_closed(tmp_path):
    from atlas.snapshot import COMPACTION_MIGRATION_FILENAME, SnapshotConflict
    from atlas.traces import Generation, TraceStore

    enc = _enc(dim=64)
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            [("00_retired.txt", b"Retired slot.\n"), ("01_keep.txt", b"Keep row.\n")],
            enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(tmp_path, max_retained_generations=2)
        snap.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        snap.save(tmp_path, max_retained_generations=2)
        old_gen = Generation.of(snap)

        uid = snap.source_to_units["01_keep.txt"][0]
        traces = TraceStore(old_gen)
        traces.record("note", [_trace_ref(snap, uid)], event_id="k1", gen_cursor=old_gen.cursor, summary="keep")
        traces.save(tmp_path)
        traces_before = (tmp_path / TraceStore.FILENAME).read_bytes()

        (tmp_path / COMPACTION_MIGRATION_FILENAME).write_bytes(b'{"payload":{"schema":"tampered"},"sha256":"bad"}\n')
        rec = AtlasSnapshot.recover_compaction_migration(tmp_path)
        assert rec["status"] == "failed_closed"
        assert rec["reason"] == "corrupt_migration_record"
        assert (tmp_path / TraceStore.FILENAME).read_bytes() == traces_before
        with pytest.raises(SnapshotConflict, match="corrupt_migration_record"):
            snap.compact_retired_rows(tmp_path, max_retained_generations=2)


def test_daemon_publish_after_uid_epoch_jump_adopts_migrated_sidecars_and_never_overwrites_stale(tmp_path):
    """Realistic daemon refresh + _publish across an external uid_epoch jump with identical text at distinct offsets."""
    import hashlib
    from atlas.daemon import Daemon
    from atlas.engine import Atlas
    from atlas.snapshot import pointer_location_identity
    from atlas.traces import Generation, TraceStore

    corpus = tmp_path / "corpus"
    index = tmp_path / "index"
    corpus.mkdir()
    index.mkdir()
    block = ("alpha beta gamma delta epsilon " * 10).strip() + "\n"
    sep = "\n\n" + ("middle separator text " * 8).strip() + "\n\n"
    (corpus / "00_retired.txt").write_bytes(b"retired leading doc\n")
    (corpus / "same.txt").write_bytes((block + sep + block).encode("utf-8"))
    enc = _enc(dim=64)

    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None), \
         patch("atlas.ram_guard.admit_host_ram_allocation", return_value=None):
        s0 = AtlasSnapshot.build_from_sources(
            [
                ("00_retired.txt", (corpus / "00_retired.txt").read_bytes()),
                ("same.txt", (corpus / "same.txt").read_bytes()),
            ],
            enc, max_degree=0, max_subspans=8, min_bytes=64, max_bytes=360, overlap_bytes=0,
            tokenizer_version=TOKENIZER_VERSION_V3,
        )
        s0.save(index, max_retained_generations=2)
        s0.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        s0.save(index, max_retained_generations=2)
        old_gen = Generation.of(s0)
        fsha = s0.source_census["same.txt"]["content_sha256"]
        uids = s0.source_to_units["same.txt"]
        assert len(uids) >= 2
        old_loc_0 = pointer_location_identity(s0.pointers[uids[0]], file_sha256=fsha)
        old_loc_1 = pointer_location_identity(s0.pointers[uids[-1]], file_sha256=fsha)

        # Build a Daemon holding the pre-compaction Atlas and traces in memory.
        d = Daemon((corpus, index), {"poll_s": 5.0, "reconcile_every": 100})
        d.encoder = enc
        d.encoder_mode = "hash"
        d.policy = False
        d.atlas = Atlas.load(index, encoder=enc)
        digest = hashlib.sha256(f"containers={d.policy}".encode()).hexdigest()
        t_old = TraceStore(old_gen, policy_digest=digest)
        t_old.record("note", [_trace_ref(s0, uids[0])], event_id="s0", gen_cursor=old_gen.cursor, summary="first")
        t_old.record("note", [_trace_ref(s0, uids[-1])], event_id="s1", gen_cursor=old_gen.cursor, summary="last")
        t_old.save(index)
        stats = {
            "same.txt": (int((corpus / "same.txt").stat().st_mtime_ns), (corpus / "same.txt").stat().st_size),
        }
        d._note()
        assert d.steps[-1].uid_epoch == 0
        d._publish(stats)
        assert len(d.bundle.traces.agent_notes) == 2

        # External process commits compacted snapshot (uid_epoch=1) and migrated traces.v1.json.
        compacted = s0.compact_retired_rows(index, max_retained_generations=2)
        new_gen = Generation.of(compacted)
        assert compacted.uid_epoch == 1
        migrated_bytes = (index / TraceStore.FILENAME).read_bytes()

        # Daemon refreshes and publishes: must NOT overwrite migrated disk traces with stale in-memory traces.
        assert d.atlas.refresh(index, allow_epoch_jump=True, allow_lineage_reset=True)
        d._note()
        assert d.steps[-1].uid_epoch == 1
        d._publish(stats)

        assert (index / TraceStore.FILENAME).read_bytes() == migrated_bytes
        r_traces = TraceStore.load(index, new_gen, policy_digest=digest)
        assert r_traces.load_status == "ok"
        by_sum = {r["summary"]: r["units"][0][1] for r in d.bundle.traces.agent_notes}
        pin = d.atlas.head().payload
        assert pointer_location_identity(pin.pointers[by_sum["first"]], file_sha256=fsha) == old_loc_0
        assert pointer_location_identity(pin.pointers[by_sum["last"]], file_sha256=fsha) == old_loc_1

        # Unmigrated case: if disk traces are stale (old_gen) after a uid_epoch jump, daemon fails closed
        # AND does NOT overwrite the old disk file.
        stale_bytes = t_old._encode()
        d.bundle = d.bundle._replace(traces=t_old)  # simulate stale in-memory traces
        # Bump to a simulated uid_epoch=2 step via a second fresh external compaction.
        # Bump to uid_epoch=2 cleanly (clearing daemon-written sidecars from uid_epoch=1 first),
        # then plant stale old_gen traces on disk to simulate an unmigrated sidecar after a lock bypass.
        from atlas.media_obs import MediaCensus, MediaObservationStore
        from atlas.tensions import TensionStore
        from atlas.traces import ChangeJournal
        for fname in (
            TraceStore.FILENAME,
            ChangeJournal.FILENAME,
            TensionStore.FILENAME,
            MediaCensus.FILENAME,
            MediaObservationStore.FILENAME,
        ):
            (index / fname).unlink(missing_ok=True)
        s2 = AtlasSnapshot.load(index)
        s2.maintain(withdraw_sources=["same.txt"], encoder=enc)
        s2.save(index, max_retained_generations=2)
        s2.maintain(add_or_edit_sources=[("same.txt", (corpus / "same.txt").read_bytes())], encoder=enc)
        s2.save(index, max_retained_generations=2)
        s3 = s2.compact_retired_rows(index, max_retained_generations=2)
        assert s3.uid_epoch == 2
        # Overwrite disk traces with stale old_gen bytes to simulate unmigrated sidecar after bypass.
        (index / TraceStore.FILENAME).write_bytes(stale_bytes)
        assert d.atlas.refresh(index, allow_epoch_jump=True, allow_lineage_reset=True)
        d._note()
        assert d.steps[-1].uid_epoch == 2
        d._publish(stats)
        assert d.sidecars["traces"] == "generation_mismatch"
        assert d.bundle.traces.agent_notes == []
        assert (index / TraceStore.FILENAME).read_bytes() == stale_bytes


def test_daemon_startup_recovers_pending_compaction_migration(tmp_path):
    """Daemon initial publish recovers a pending compaction migration before loading sidecars."""
    import hashlib
    from atlas.daemon import Daemon
    from atlas.engine import Atlas
    from atlas.snapshot import COMPACTION_MIGRATION_FILENAME, pointer_location_identity
    from atlas.traces import Generation, TraceStore

    corpus = tmp_path / "corpus"
    index = tmp_path / "index"
    corpus.mkdir()
    index.mkdir()
    (corpus / "00_retired.txt").write_bytes(b"retired row\n")
    (corpus / "keep.txt").write_bytes(b"kept alpha beta content\n")
    enc = _enc(dim=64)

    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None), \
         patch("atlas.ram_guard.admit_host_ram_allocation", return_value=None):
        s0 = AtlasSnapshot.build_from_sources(
            [
                ("00_retired.txt", (corpus / "00_retired.txt").read_bytes()),
                ("keep.txt", (corpus / "keep.txt").read_bytes()),
            ],
            enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3,
        )
        s0.save(index, max_retained_generations=2)
        s0.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        s0.save(index, max_retained_generations=2)
        old_gen = Generation.of(s0)
        uid = s0.source_to_units["keep.txt"][0]
        fsha = s0.source_census["keep.txt"]["content_sha256"]
        old_loc = pointer_location_identity(s0.pointers[uid], file_sha256=fsha)

        d = Daemon((corpus, index), {"poll_s": 5.0, "reconcile_every": 100})
        d.encoder = enc
        d.encoder_mode = "hash"
        d.policy = False
        digest = hashlib.sha256(f"containers={d.policy}".encode()).hexdigest()

        t_old = TraceStore(old_gen, policy_digest=digest)
        t_old.record("note", [_trace_ref(s0, uid)], event_id="n1", gen_cursor=old_gen.cursor, summary="survives crash")
        t_old.save(index)

        with patch.object(TraceStore, "save", side_effect=OSError("crash during trace migrate")):
            with pytest.raises(OSError, match="crash during trace migrate"):
                s0.compact_retired_rows(index, max_retained_generations=2)
        assert (index / COMPACTION_MIGRATION_FILENAME).is_file()

        d.atlas = Atlas.load(index, encoder=enc)
        stats = {"keep.txt": (int((corpus / "keep.txt").stat().st_mtime_ns), (corpus / "keep.txt").stat().st_size)}
        d._note()
        d._publish(stats)

        assert not (index / COMPACTION_MIGRATION_FILENAME).exists()
        assert d.sidecars["compaction_migration"] == "migrated"
        assert d.sidecars["traces"] == "ok"
        assert [r["summary"] for r in d.bundle.traces.agent_notes] == ["survives crash"]
        migrated_uid = d.bundle.traces.agent_notes[0]["units"][0][1]
        pin = d.atlas.head().payload
        assert pointer_location_identity(pin.pointers[migrated_uid], file_sha256=fsha) == old_loc


def test_compaction_refused_against_live_tcp_daemon_process(tmp_path):
    """End-to-end exclusion against a real live TCP `Daemon.run()` subprocess holding `daemon.lock`."""
    import os
    import socket
    import subprocess
    import sys
    from atlas.snapshot import SnapshotConflict

    corpus = tmp_path / "corpus"
    index = tmp_path / "index"
    corpus.mkdir()
    index.mkdir()
    (corpus / "01_keep.txt").write_bytes(b"kept alpha beta gamma content\n")
    enc = _enc(dim=64)

    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None), \
         patch("atlas.ram_guard.admit_host_ram_allocation", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            [("00_retired.txt", b"retired leading row\n"), ("01_keep.txt", b"kept alpha beta gamma content\n")],
            enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(index, max_retained_generations=2)
        snap.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        snap.save(index, max_retained_generations=2)
        manifest_before = (index / "manifest.json").read_bytes()
        dirs_before = _arrays_dirs(index)

        daemon_code = (
            "from pathlib import Path\n"
            "from atlas.daemon import Daemon\n"
            "import sys\n"
            "d = Daemon((Path(sys.argv[1]), Path(sys.argv[2])), {\n"
            "    'poll_s': 0.5, 'reconcile_every': 100,\n"
            "    'containers': 'off', 'encoder': 'hash', 'onnx_model': None,\n"
            "})\n"
            "raise SystemExit(d.run())\n"
        )
        env = {**os.environ, "ATLAS_RAM_RESERVE_GIB": "0.1"}
        proc = subprocess.Popen(
            [sys.executable, "-c", daemon_code, str(corpus), str(index)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
        )
        try:
            desc_path = index / "daemon.json"
            deadline = time.monotonic() + 20.0
            while not desc_path.is_file():
                assert proc.poll() is None, f"daemon exited early: {proc.stderr.read()}"
                assert time.monotonic() < deadline, "timed out waiting for daemon.json"
                time.sleep(0.05)
            desc = json.loads(desc_path.read_text(encoding="utf-8"))
            with socket.create_connection((desc["host"], desc["port"]), timeout=2.0):
                pass

            # While the live TCP daemon is serving, compaction MUST refuse immediately.
            with pytest.raises(SnapshotConflict, match="daemon.lock busy"):
                snap.compact_retired_rows(index, max_retained_generations=2)
            assert (index / "manifest.json").read_bytes() == manifest_before
            assert _arrays_dirs(index) == dirs_before
            with socket.create_connection((desc["host"], desc["port"]), timeout=2.0):
                pass

            # Stop the daemon process and wait until the OS releases daemon.lock.
            proc.terminate()
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)

        # Once the daemon exits, compaction succeeds cleanly.
        compacted = snap.compact_retired_rows(index, max_retained_generations=2)
        assert compacted._n == compacted._n_active


def test_compaction_peak_estimator_includes_materialized_line_hashes_and_sidecars(tmp_path):
    """Peak estimator reads `_line_hash_store` (never lazy property) and budgets sidecar/migration buffers."""
    from atlas.snapshot import COMPACTION_MIGRATION_FILENAME
    from atlas.traces import Generation, TraceStore

    enc = _enc(dim=64)
    lines = "\n".join(f"line {i} unique content token_{i}" for i in range(60)).encode()
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            [("00_retired.txt", b"retired\n"), ("big.txt", lines)],
            enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(tmp_path, max_retained_generations=2)
        snap.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        snap.save(tmp_path, max_retained_generations=2)

        # 1. Lazy snapshot: estimator MUST NOT materialize `_line_hash_store`.
        reloaded = AtlasSnapshot.load(tmp_path)
        assert reloaded.__dict__.get("_line_hash_store") is None
        est_lazy = reloaded._compaction_peak_bytes(tmp_path)
        assert reloaded.__dict__.get("_line_hash_store") is None

        # 2. Materialized in-memory store (no `_line_hashes_file`): estimate MUST include `_line_hash_store`.
        base_est = snap._compaction_peak_bytes()
        snap._active_line_hashes = {}
        empty_lh_est = snap._compaction_peak_bytes()
        assert base_est > empty_lh_est
        # Verify delta reflects the 60 line digests + dict entry (not zero!).
        assert base_est - empty_lh_est >= 60 * 72

        # 3. Sidecar/migration buffer increases estimate when traces.v1.json is present.
        est_no_traces = reloaded._compaction_peak_bytes(tmp_path)
        gen = Generation.of(reloaded)
        ts = TraceStore(gen)
        uid = reloaded.source_to_units["big.txt"][0]
        ts.record("note", [_trace_ref(reloaded, uid)], event_id="n1", gen_cursor=gen.cursor, summary="ordinary sample note text " * 6)
        ts.save(tmp_path)
        est_with_traces = reloaded._compaction_peak_bytes(tmp_path)
        assert est_with_traces > est_no_traces

        # 4. recover_compaction_migration() admits BEFORE reading migration JSON.
        (tmp_path / COMPACTION_MIGRATION_FILENAME).write_bytes(b"{}")
        with patch("atlas.snapshot._admit_dense_host_bytes", side_effect=MemoryError("recovery refused")) as adm:
            with pytest.raises(MemoryError, match="recovery refused"):
                AtlasSnapshot.recover_compaction_migration(tmp_path, snapshot=reloaded)
        assert adm.call_count == 1
        assert est_lazy > 0


def test_compaction_crash_between_media_census_and_obs_saves_recovers_idempotently(tmp_path):
    """Crash after `MediaCensus.save()` but before `MediaObservationStore.save()` resumes cleanly."""
    from atlas.media_obs import MediaCensus, MediaObservationStore, resolve_endpoint
    from atlas.snapshot import COMPACTION_MIGRATION_FILENAME
    from atlas.traces import Generation, TraceStore

    enc = _enc(dim=64)
    img_sha = "c" * 64
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            [("00_retired.txt", b"Retired slot.\n"), ("01_keep.txt", b"Keep row.\n")],
            enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(tmp_path, max_retained_generations=2)
        snap.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        snap.save(tmp_path, max_retained_generations=2)
        old_gen = Generation.of(snap)

        media = MediaCensus(old_gen)
        media.update(old_gen, {"photo.png": (img_sha, 123)})
        media.save(tmp_path)
        obs = MediaObservationStore(old_gen)
        obs.save(tmp_path)
        mref = resolve_endpoint(media, obs, media.sources["photo.png"].pointer)[0]

        uid = snap.source_to_units["01_keep.txt"][0]
        traces = TraceStore(old_gen)
        traces.record("note", [mref], event_id="m1", gen_cursor=old_gen.cursor, summary="photo note")
        traces.record("note", [_trace_ref(snap, uid)], event_id="t1", gen_cursor=old_gen.cursor, summary="text note")
        traces.save(tmp_path)

        with patch.object(MediaObservationStore, "save", side_effect=OSError("crash before obs save")):
            with pytest.raises(OSError, match="crash before obs save"):
                snap.compact_retired_rows(tmp_path, max_retained_generations=2)

        assert (tmp_path / COMPACTION_MIGRATION_FILENAME).is_file()
        reloaded = AtlasSnapshot.load(tmp_path)
        new_gen = Generation.of(reloaded)
        assert MediaCensus.load(tmp_path, new_gen).load_status == "ok"
        assert MediaObservationStore.load(tmp_path, new_gen).load_status == "generation_mismatch"
        media_bytes_before = (tmp_path / MediaCensus.FILENAME).read_bytes()

        rec = AtlasSnapshot.recover_compaction_migration(tmp_path)
        assert rec["status"] == "migrated"
        assert rec["sidecars"]["media_census"] == "already_current"
        assert rec["sidecars"]["media_obs"] == "migrated"
        assert rec["sidecars"]["media"] == "migrated"
        assert rec["sidecars"]["traces"] == "migrated"
        assert (tmp_path / MediaCensus.FILENAME).read_bytes() == media_bytes_before
        assert not (tmp_path / COMPACTION_MIGRATION_FILENAME).exists()

        r_traces = TraceStore.load(tmp_path, new_gen)
        assert r_traces.load_status == "ok"
        assert {r["summary"] for r in r_traces.agent_notes} == {"photo note", "text note"}
        assert AtlasSnapshot.recover_compaction_migration(tmp_path)["status"] == "none"


def test_compaction_crash_during_journal_preserves_trace_report_affected_ids(tmp_path):
    """When traces migrate (dropping an unrecoverable note) and journal crashes, retry preserves `affected_*`."""
    from atlas.snapshot import COMPACTION_MIGRATION_FILENAME, _read_compaction_migration
    from atlas.traces import ChangeJournal, Generation, TraceStore, UnitRef

    enc = _enc(dim=64)
    with patch("atlas.snapshot._admit_dense_host_bytes", return_value=None):
        snap = AtlasSnapshot.build_from_sources(
            [("00_retired.txt", b"Retired slot.\n"), ("01_keep.txt", b"Keep row.\n")],
            enc, max_degree=0, max_subspans=1, tokenizer_version=TOKENIZER_VERSION_V3,
        )
        snap.save(tmp_path, max_retained_generations=2)
        gen0 = Generation.of(snap)
        c0 = {k: dict(v) for k, v in snap.source_census.items()}
        snap.maintain(withdraw_sources=["00_retired.txt"], encoder=enc)
        snap.save(tmp_path, max_retained_generations=2)
        old_gen = Generation.of(snap)

        keep_uid = snap.source_to_units["01_keep.txt"][0]
        traces = TraceStore(old_gen)
        traces.record("note", [_trace_ref(snap, keep_uid)], event_id="k1", gen_cursor=old_gen.cursor, summary="keep")
        # Add a note referencing a source absent from the compacted census so migration drops & reports it.
        ghost_ref = UnitRef("gone.txt", 999, 1, "a" * 64, "b" * 64, "")
        dropped = traces.record("note", [ghost_ref], event_id="g1", gen_cursor=old_gen.cursor, summary="dropped")
        dropped_id = dropped["record_id"]
        traces.save(tmp_path)

        journal = ChangeJournal(gen0)
        journal.record_transition(old_gen, c0, snap.source_census)
        journal.save(tmp_path)

        with patch.object(ChangeJournal, "save", side_effect=OSError("journal crash")):
            with pytest.raises(OSError, match="journal crash"):
                snap.compact_retired_rows(tmp_path, max_retained_generations=2)

        # Persisted migration record must carry the exact trace_report before retry.
        mig, status = _read_compaction_migration(tmp_path)
        assert status == "ok" and mig is not None
        assert mig["sidecars"]["traces"] == "migrated"
        assert mig["trace_report"]["affected_notes"] == [dropped_id]

        # Recover from disk: traces skipped (already_current), journal receives persisted trace_report.
        rec = AtlasSnapshot.recover_compaction_migration(tmp_path)
        assert rec["status"] == "migrated"
        assert rec["sidecars"]["traces"] == "already_current"
        assert rec["sidecars"]["journal"] == "migrated"
        assert rec["trace_report"]["affected_notes"] == [dropped_id]
        assert not (tmp_path / COMPACTION_MIGRATION_FILENAME).exists()

        reloaded = AtlasSnapshot.load(tmp_path)
        r_journal = ChangeJournal.load(tmp_path, Generation.of(reloaded))
        assert r_journal.load_status == "ok"
        last_step = r_journal.transitions[-1]
        assert last_step["affected_notes"] == [dropped_id]
        assert last_step["affected_sources"] == {dropped_id: ["gone.txt"]}
