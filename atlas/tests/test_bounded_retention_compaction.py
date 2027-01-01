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
