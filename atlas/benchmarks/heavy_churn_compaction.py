"""Measure generation-retention compaction under a deterministic 30-batch churn.

This is a synthetic storage/custody screen, not the historical G4 quality benchmark.
The old G4 corpus and task panel are intentionally not loaded. The runner preserves
the 120-second reader grace using real wall-clock time and never edits mtimes.

Run from the repository root:

    python atlas/benchmarks/heavy_churn_compaction.py --self-test-only
    python atlas/benchmarks/heavy_churn_compaction.py \
        --output-json atlas/benchmarks/results/heavy_churn_compaction_2026-12-20.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from time import perf_counter
import uuid

# This file is also run directly (not with python -m), so cap numerical libraries
# before importing atlas/numpy.
os.environ.update({
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "CUDA_VISIBLE_DEVICES": "-1",
})

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from atlas import Atlas, AtlasSnapshot, HashingEncoder  # noqa: E402
from atlas.chunk import redact_path_v3  # noqa: E402
from atlas.snapshot import _ARRAYS_GRACE_S  # noqa: E402


SOURCE_COUNT = 1536
BATCH_COUNT = 30
REPLACEMENT_TOTAL = 708
SHIFT_INITIAL = 123
EDIT_TOTAL = 30
RENAME_TOTAL = 30
ENCODER_DIM = 256
ENCODER_SEED = 20261220
SNAPSHOT_KW = {
    "max_subspans": 1,
    "min_bytes": 64,
    "max_bytes": 256,
    "overlap_bytes": 0,
    "max_degree": 16,
    "dense_candidates": 32,
    "lex_candidates": 32,
    "include_source_context": False,
    "enable_moments": False,
}


def _batch_replacement_counts() -> list[int]:
    return [24] * 18 + [23] * 12


def _source_bytes(source_id: str, topic: str, revision: int = 0) -> bytes:
    marker = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:12]
    lines = [
        f"Fixture source {source_id}; topic {topic}; revision {revision}; marker {marker}.",
        *(
            f"case_{marker}_{line:02d} topic_{topic} relation_{(line * 7) % 31:02d} "
            f"evidence_{(line * 13 + revision) % 47:02d} queue_{(line + revision) % 19:02d}."
            for line in range(8)
        ),
    ]
    return ("\n".join(lines) + "\n").encode("ascii")


def _initial_sources() -> dict[str, bytes]:
    sources: dict[str, bytes] = {}
    for i in range(SOURCE_COUNT):
        topic = "shift" if i < SHIFT_INITIAL else "base"
        source_id = f"docs/source-{i:04d}.md"
        sources[source_id] = _source_bytes(source_id, topic)
    return sources


def _mutation_plan() -> list[dict[str, object]]:
    counts = _batch_replacement_counts()
    if len(counts) != BATCH_COUNT or sum(counts) != REPLACEMENT_TOTAL:
        raise AssertionError("replacement schedule must be 18x24 + 12x23 = 708")
    base_ids = [
        f"docs/source-{i:04d}.md"
        for i in range(SOURCE_COUNT)
        if i >= SHIFT_INITIAL
    ]
    replacement_ids = base_ids[:REPLACEMENT_TOTAL]
    edit_ids = base_ids[REPLACEMENT_TOTAL:REPLACEMENT_TOTAL + EDIT_TOTAL]
    rename_ids = base_ids[
        REPLACEMENT_TOTAL + EDIT_TOTAL:
        REPLACEMENT_TOTAL + EDIT_TOTAL + RENAME_TOTAL
    ]
    if len(rename_ids) != RENAME_TOTAL:
        raise AssertionError("mutation plan does not have enough disjoint source IDs")
    if len(set(replacement_ids) | set(edit_ids) | set(rename_ids)) != (
        REPLACEMENT_TOTAL + EDIT_TOTAL + RENAME_TOTAL
    ):
        raise AssertionError("replacement, edit, and rename source IDs must be disjoint")
    plan: list[dict[str, object]] = []
    offset = 0
    for batch, count in enumerate(counts):
        replacements = replacement_ids[offset:offset + count]
        offset += count
        old_rename = rename_ids[batch]
        new_rename = f"renamed/batch-{batch:02d}-source.md"
        plan.append({
            "batch": batch,
            "replacement_ids": replacements,
            "edit_id": edit_ids[batch],
            "rename_old_id": old_rename,
            "rename_new_id": new_rename,
        })
    if offset != REPLACEMENT_TOTAL:
        raise AssertionError("replacement plan did not consume the full target set")
    return plan


def _sources_sha256(sources: dict[str, bytes]) -> str:
    h = hashlib.sha256()
    for source_id, content in sorted(sources.items()):
        h.update(source_id.encode("utf-8"))
        h.update(b"\0")
        h.update(content)
        h.update(b"\0")
    return h.hexdigest()


def _tree_bytes(directory: Path) -> tuple[int, int]:
    total = 0
    files = 0
    for path in directory.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        total += path.stat().st_size
        files += 1
    return total, files


def _inventory(index: Path) -> dict[str, int]:
    meta = json.loads((index / "manifest.json").read_text(encoding="utf-8"))
    current = meta["arrays_dir"]
    current_bytes = old_bytes = trash_bytes = other_bytes = 0
    current_files = old_files = trash_files = other_files = 0
    old_dirs = trash_dirs = 0
    for item in index.iterdir():
        if item.is_symlink():
            continue
        if item.is_dir():
            nbytes, nfiles = _tree_bytes(item)
            if item.name == current:
                current_bytes += nbytes
                current_files += nfiles
            elif item.name.startswith("arrays_"):
                old_bytes += nbytes
                old_files += nfiles
                old_dirs += 1
            elif item.name.startswith(".trash_arrays_"):
                trash_bytes += nbytes
                trash_files += nfiles
                trash_dirs += 1
            else:
                other_bytes += nbytes
                other_files += nfiles
        elif item.is_file():
            other_bytes += item.stat().st_size
            other_files += 1
    return {
        "total_bytes": current_bytes + old_bytes + trash_bytes + other_bytes,
        "current_arrays_bytes": current_bytes,
        "superseded_arrays_bytes": old_bytes,
        "trash_bytes": trash_bytes,
        "other_bytes": other_bytes,
        "current_arrays_files": current_files,
        "superseded_arrays_files": old_files,
        "trash_files": trash_files,
        "other_files": other_files,
        "superseded_array_directories": old_dirs,
        "trash_directories": trash_dirs,
    }


def _directory_sha256(directory: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(p for p in directory.rglob("*") if p.is_file() and not p.is_symlink()):
        h.update(path.relative_to(directory).as_posix().encode("utf-8"))
        h.update(b"\0")
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                h.update(block)
        h.update(b"\0")
    return h.hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def _verify_logical_state(index: Path, expected: dict[str, bytes]) -> dict[str, int | str]:
    snap = AtlasSnapshot.load(index)
    active_sources = snap.active_source_ids()
    expected_ids = set(expected)
    if active_sources != expected_ids:
        raise AssertionError(
            f"active source set mismatch: active={len(active_sources)} expected={len(expected_ids)}"
        )
    expected_hashes = {
        source_id: hashlib.sha256(content).hexdigest()
        for source_id, content in expected.items()
    }
    census = snap.source_census
    if set(census) != expected_ids:
        raise AssertionError("source census does not exactly match the final live source IDs")
    for source_id, sha in expected_hashes.items():
        if census[source_id].get("content_sha256") != sha:
            raise AssertionError(f"source census digest mismatch for {source_id}")
    active_rows = 0
    stale_active_rows = 0
    pointer_rows: list[tuple[str, int, int, str]] = []
    for uid in snap.active_ids:
        pointer = snap._pointer_at(int(uid))
        active_rows += 1
        raw = expected.get(pointer.source_id)
        if raw is None:
            stale_active_rows += 1
            continue
        start, end = int(pointer.byte_start), int(pointer.byte_end)
        if (start < 0 or end <= start or end > len(raw)
                or hashlib.sha256(raw[start:end]).hexdigest() != pointer.sha256):
            stale_active_rows += 1
        pointer_rows.append((pointer.source_id, start, end, pointer.sha256))
    if stale_active_rows:
        raise AssertionError(f"{stale_active_rows} active pointers do not bind to current sources")
    pointer_hash = hashlib.sha256(
        json.dumps(sorted(pointer_rows), separators=(",", ":"), ensure_ascii=True).encode("ascii")
    ).hexdigest()
    current = str(json.loads((index / "manifest.json").read_text(encoding="utf-8"))["arrays_dir"])
    return {
        "active_sources": len(active_sources),
        "active_rows": active_rows,
        "historical_rows": int(snap._n),
        "retired_rows": int(snap._n) - active_rows,
        "logical_source_sha256": _sources_sha256(expected),
        "active_pointer_multiset_sha256": pointer_hash,
        "current_generation_sha256": _directory_sha256(index / current),
    }


def _dense_payload_bytes(index: Path, names: tuple[str, ...]) -> int:
    current = str(json.loads((index / "manifest.json").read_text(encoding="utf-8"))["arrays_dir"])
    return sum((index / current / f"{name}.npy").stat().st_size for name in names)


def _maintenance_compaction_totals(
    *,
    maintain_s: float,
    packed_save_s: float,
    immediate_collection_s: float,
    grace_collection_s: float,
    fresh_build_s: float,
    fresh_save_s: float,
) -> tuple[float, float]:
    """Return measured maintain+pack+primary-collection work, excluding waits/reload/repeat."""
    elapsed = maintain_s + packed_save_s + immediate_collection_s + grace_collection_s
    fresh = fresh_build_s + fresh_save_s
    return elapsed, elapsed / max(fresh, 1e-12)


def _record_post_save_peak(peak_bytes: int, inventory: dict[str, int]) -> int:
    """Include a stable post-save inventory in the persistent index byte maximum."""
    return max(peak_bytes, inventory["total_bytes"])


def _build(sources: dict[str, bytes], index: Path, encoder: HashingEncoder) -> tuple[Atlas, float, float]:
    redact_path_v3.cache_clear()
    started = perf_counter()
    snap = AtlasSnapshot.build_from_sources(
        sorted(sources.items()),
        encoder,
        **SNAPSHOT_KW,
    )
    build_seconds = perf_counter() - started
    atlas = Atlas(snap, encoder)
    started = perf_counter()
    atlas.save(index)
    save_seconds = perf_counter() - started
    return atlas, build_seconds, save_seconds


def _self_test() -> dict[str, object]:
    lifecycle_s, lifecycle_ratio = _maintenance_compaction_totals(
        maintain_s=10.0,
        packed_save_s=2.0,
        immediate_collection_s=0.5,
        grace_collection_s=1.5,
        fresh_build_s=4.0,
        fresh_save_s=1.0,
    )
    if lifecycle_s != 14.0 or lifecycle_ratio != 2.8:
        raise AssertionError("maintain+pack+primary-collection subtotal is incorrect")
    post_save_peak = _record_post_save_peak(500_921_895, {"total_bytes": 515_694_870})
    if post_save_peak != 515_694_870:
        raise AssertionError("active-dense packing save was omitted from the persistent byte peak")
    plan = _mutation_plan()
    replacements = sum(len(batch["replacement_ids"]) for batch in plan)
    edits = len({str(batch["edit_id"]) for batch in plan})
    renames = len({str(batch["rename_old_id"]) for batch in plan})
    if (replacements, edits, renames) != (REPLACEMENT_TOTAL, EDIT_TOTAL, RENAME_TOTAL):
        raise AssertionError("disjoint mutation schedule has incorrect counts")
    if len({str(batch["rename_new_id"]) for batch in plan}) != RENAME_TOTAL:
        raise AssertionError("rename targets are not unique")
    initial = _initial_sources()
    final = dict(initial)
    replacement_i = 0
    for batch in plan:
        b = int(batch["batch"])
        for old_id in batch["replacement_ids"]:
            final.pop(str(old_id))
            new_id = f"shift/replacement-b{b:02d}-{replacement_i:04d}.md"
            replacement_i += 1
            final[new_id] = _source_bytes(new_id, "shift", revision=b + 1)
        edit_id = str(batch["edit_id"])
        final[edit_id] = _source_bytes(edit_id, "base", revision=b + 1)
        old_id = str(batch["rename_old_id"])
        new_id = str(batch["rename_new_id"])
        final[new_id] = final.pop(old_id)
    if len(final) != SOURCE_COUNT:
        raise AssertionError("synthetic corpus size changed under the mutation schedule")
    shift_count = sum(b"topic shift" in value for value in final.values())
    if shift_count != SHIFT_INITIAL + REPLACEMENT_TOTAL:
        raise AssertionError("topic-shift fixture does not end at the intended 54% share")
    return {
        "self_test": "passed",
        "initial_sources": len(initial),
        "final_sources": len(final),
        "replacement_sources": replacements,
        "same_id_edits": edits,
        "byte_identical_renames": renames,
        "initial_shift_share": SHIFT_INITIAL / SOURCE_COUNT,
        "final_shift_share": shift_count / SOURCE_COUNT,
        "input_sha256": _sources_sha256(final),
        "grace_seconds": _ARRAYS_GRACE_S,
    }


def run_benchmark(output_json: Path) -> dict[str, object]:
    if output_json.exists():
        raise FileExistsError(f"refusing to overwrite existing receipt: {output_json}")
    starting_commit = _git_head()
    starting_script_sha = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()
    snapshot_path = REPO / "atlas" / "snapshot.py"
    starting_snapshot_sha = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    plan = _mutation_plan()
    encoder = HashingEncoder(dim=ENCODER_DIM, seed=ENCODER_SEED)
    initial = _initial_sources()
    final = dict(initial)
    batch_rows: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="lsr_heavy_churn_compaction_") as temp:
        root = Path(temp)
        maintained_dir = root / "maintained"
        maintained, initial_build_s, initial_save_s = _build(initial, maintained_dir, encoder)
        initial_bytes = _inventory(maintained_dir)
        replacement_i = 0
        cumulative_maintain_s = 0.0
        peak_bytes = initial_bytes["total_bytes"]
        for batch in plan:
            b = int(batch["batch"])
            replacements: list[tuple[str, bytes]] = []
            withdrawals = [str(x) for x in batch["replacement_ids"]]
            for old_id in batch["replacement_ids"]:
                new_id = f"shift/replacement-b{b:02d}-{replacement_i:04d}.md"
                replacement_i += 1
                body = _source_bytes(new_id, "shift", revision=b + 1)
                replacements.append((new_id, body))
                final.pop(str(old_id))
                final[new_id] = body

            edit_id = str(batch["edit_id"])
            edit_body = _source_bytes(edit_id, "base", revision=b + 1)
            replacements.append((edit_id, edit_body))
            final[edit_id] = edit_body

            old_rename = str(batch["rename_old_id"])
            new_rename = str(batch["rename_new_id"])
            rename_body = final.pop(old_rename)
            replacements.append((new_rename, rename_body))
            withdrawals.append(old_rename)
            final[new_rename] = rename_body

            started = perf_counter()
            report = maintained.maintain(
                add_or_edit_sources=replacements,
                withdraw_sources=withdrawals,
                persist_dir=maintained_dir,
            )
            elapsed = perf_counter() - started
            cumulative_maintain_s += elapsed
            inventory = _inventory(maintained_dir)
            peak_bytes = _record_post_save_peak(peak_bytes, inventory)
            batch_rows.append({
                "batch": b,
                "replacement_withdrawals": len(batch["replacement_ids"]),
                "same_id_edit": edit_id,
                "rename_old": old_rename,
                "rename_new": new_rename,
                "maintain_and_save_seconds": round(elapsed, 6),
                "retired_units": report.retired_units,
                "added_units": report.added_units,
                "active_units": report.active_units,
                "disk_bytes_after_save": inventory["total_bytes"],
                "physical_old_array_directories": inventory["superseded_array_directories"],
                "physical_trash_directories": inventory["trash_directories"],
            })

        maintained_logic = _verify_logical_state(maintained_dir, final)
        # Compare a versioned active-only FP32 generation against the full-row generation. The
        # same-index save uses the normal CAS/reader-grace path; a loaded full snapshot is pinned
        # in memory as the exact parity baseline before the layout transition.
        full_reference = Atlas(AtlasSnapshot.load(maintained_dir), encoder)
        full_current_arrays = _inventory(maintained_dir)["current_arrays_bytes"]
        full_dense_bytes = _dense_payload_bytes(maintained_dir, ("raw_x", "z_epoch"))
        packed_save_started = perf_counter()
        maintained.compact_retired_dense_rows(maintained_dir)
        packed_save_s = perf_counter() - packed_save_started
        packed_load_started = perf_counter()
        packed_loaded = AtlasSnapshot.load(maintained_dir)
        packed_load_s = perf_counter() - packed_load_started
        packed_logic = _verify_logical_state(maintained_dir, final)
        for key in (
            "active_sources", "active_rows", "historical_rows", "retired_rows",
            "logical_source_sha256", "active_pointer_multiset_sha256",
        ):
            if packed_logic[key] != maintained_logic[key]:
                raise AssertionError(f"active-only dense roundtrip changed logical field {key}")
        if packed_loaded._n != full_reference.snapshot._n:
            raise AssertionError("active-only dense roundtrip changed the UID high-water")
        active_uids = np.flatnonzero(full_reference.snapshot._active)
        if not np.array_equal(active_uids, np.flatnonzero(packed_loaded._active)):
            raise AssertionError("active-only dense roundtrip changed active unit IDs")
        full_active_raw = np.ascontiguousarray(full_reference.snapshot._X[active_uids])
        packed_active_raw = np.ascontiguousarray(packed_loaded._X[active_uids])
        if not np.array_equal(full_active_raw.view(np.uint32), packed_active_raw.view(np.uint32)):
            raise AssertionError("active-only dense roundtrip changed active raw vectors")
        full_active_z = np.ascontiguousarray(full_reference.snapshot._Zb[active_uids])
        packed_active_z = np.ascontiguousarray(packed_loaded._Zb[active_uids])
        if not np.array_equal(full_active_z.view(np.uint32), packed_active_z.view(np.uint32)):
            raise AssertionError("active-only dense roundtrip changed active epoch vectors")
        if [full_reference.snapshot._pointer_at(uid) for uid in range(full_reference.snapshot._n)] != [
            packed_loaded._pointer_at(uid) for uid in range(packed_loaded._n)
        ]:
            raise AssertionError("active-only dense roundtrip changed pointer identity or stable UIDs")
        packed_atlas = Atlas(packed_loaded, encoder)
        parity_queries = ("topic shift relation evidence queue", "topic base source manifest")
        for query in parity_queries:
            full_result = full_reference.orient(query, k=8, n_seeds=16, steps=0)
            packed_result = packed_atlas.orient(query, k=8, n_seeds=16, steps=0)
            if (full_result.pointers != packed_result.pointers
                    or full_result.pointer_scores != packed_result.pointer_scores):
                raise AssertionError("active-only dense roundtrip changed retrieval output")
        packed_inventory = _inventory(maintained_dir)
        # Dense packing is itself a publication save and retains the previous immutable
        # generation until reader-grace collection. Include that stable post-save inventory
        # in the maximum instead of reporting only the preceding maintenance saves.
        peak_bytes = _record_post_save_peak(peak_bytes, packed_inventory)
        packed_dense_bytes = _dense_payload_bytes(maintained_dir, ("raw_x", "z_epoch", "dense_uid"))
        if packed_dense_bytes >= full_dense_bytes:
            raise AssertionError("active-only dense layout did not reduce dense payload bytes")
        active_dense_compaction = {
            "layout": "active-uid-ordered FP32 raw_x/z_epoch plus int64 dense_uid",
            "scope": (
                "Versioned disk-only dense-row packing. It preserves stable unit IDs and active retrieval, "
                "but leaves other append-only row/CSR columns unchanged and restores an n_units-by-dim "
                "in-memory dense matrix with zero placeholders for retired rows."
            ),
            "save_seconds": round(packed_save_s, 6),
            "packed_reload_seconds": round(packed_load_s, 6),
            "active_dense_rows": int(active_uids.shape[0]),
            "historical_unit_ids": int(packed_loaded._n),
            "retired_dense_rows_omitted": int(packed_loaded._n - active_uids.shape[0]),
            "full_current_array_bytes": int(full_current_arrays),
            "packed_current_array_bytes": int(packed_inventory["current_arrays_bytes"]),
            "full_dense_payload_bytes": int(full_dense_bytes),
            "packed_dense_payload_bytes_including_uid_map": int(packed_dense_bytes),
            "dense_payload_bytes_saved": int(full_dense_bytes - packed_dense_bytes),
            "dense_payload_savings_fraction": round(
                (full_dense_bytes - packed_dense_bytes) / max(full_dense_bytes, 1), 8
            ),
            "logical_custody_fields_match": True,
            "stable_uid_and_pointer_parity": True,
            "active_vector_bitwise_parity": True,
            "retrieval_parity_queries": len(parity_queries),
            "retrieval_parity_exact": True,
        }
        meta_path = maintained_dir / "manifest.json"
        before_manifest = meta_path.read_bytes()
        meta = json.loads(before_manifest.decode("utf-8"))
        current = str(meta["arrays_dir"])
        predecessor = str(meta.get("superseded_dir", ""))
        if not predecessor or predecessor == current or not (maintained_dir / predecessor).is_dir():
            raise AssertionError("the immediate predecessor was not retained after the final save")
        immediate_before = _inventory(maintained_dir)
        immediate_started = perf_counter()
        immediate_stats = maintained.snapshot.collect_expired_generations(maintained_dir)
        immediate_collection_s = perf_counter() - immediate_started
        immediate_after = _inventory(maintained_dir)
        if not (maintained_dir / predecessor).is_dir():
            raise AssertionError("the immediate predecessor did not survive the immediate collection")
        if meta_path.read_bytes() != before_manifest:
            raise AssertionError("immediate collection changed manifest bytes")
        if _verify_logical_state(maintained_dir, final) != packed_logic:
            raise AssertionError("logical source/pointer state changed during immediate collection")

        # Wait for the latest real retention anchor. No mtime is changed and no grace is patched.
        retained = meta.get("retained_arrays", {})
        manifest_mtime = meta_path.stat().st_mtime
        anchors: list[float] = []
        for name, raw_stamp in retained.items():
            if name == current or not isinstance(raw_stamp, (int, float)):
                continue
            old_dir = maintained_dir / str(name)
            if not old_dir.is_dir():
                continue
            effective = max(float(raw_stamp), old_dir.stat().st_mtime)
            if name == predecessor:
                effective = max(effective, manifest_mtime)
            anchors.append(effective)
        if not anchors:
            raise AssertionError("no retained generation anchor found after the immediate sweep")
        wait_target = max(anchors) + float(_ARRAYS_GRACE_S) + 2.0
        wait_started = perf_counter()
        wait_seconds = max(0.0, wait_target - time.time())
        if wait_seconds:
            time.sleep(wait_seconds)
        actual_wait_seconds = perf_counter() - wait_started
        pre_sweep = _inventory(maintained_dir)
        before_grace_manifest = meta_path.read_bytes()
        grace_started = perf_counter()
        grace_stats = maintained.snapshot.collect_expired_generations(maintained_dir)
        grace_collection_s = perf_counter() - grace_started
        post_sweep = _inventory(maintained_dir)
        if meta_path.read_bytes() != before_grace_manifest:
            raise AssertionError("grace collection changed manifest bytes")
        if not (maintained_dir / current).is_dir():
            raise AssertionError("grace collection removed the published generation")
        if _verify_logical_state(maintained_dir, final) != packed_logic:
            raise AssertionError("logical source/pointer state changed after grace collection")
        if immediate_after != pre_sweep:
            raise AssertionError("index bytes changed while waiting through the reader grace")
        if post_sweep["superseded_array_directories"] or post_sweep["trash_directories"]:
            raise AssertionError("generation/trash directories remain after grace collection")
        if grace_stats["failed_moves_or_deletes"] or grace_stats["skipped_unowned_trash"]:
            raise AssertionError("grace collection reported failed or unowned cleanup work")
        if grace_stats["expired_without_ticket"] or grace_stats["source_identity_mismatches"]:
            raise AssertionError("grace collection left expired generations without valid tickets")
        if (post_sweep["current_arrays_bytes"] != immediate_after["current_arrays_bytes"]
                or _directory_sha256(maintained_dir / current)
                != str(packed_logic["current_generation_sha256"])):
            raise AssertionError("the published generation bytes changed during collection")
        repeat_started = perf_counter()
        idempotent_stats = maintained.snapshot.collect_expired_generations(maintained_dir)
        repeat_collection_s = perf_counter() - repeat_started
        idempotent = _inventory(maintained_dir)
        if (meta_path.read_bytes() != before_grace_manifest or idempotent != post_sweep
                or idempotent_stats["removed_retry_trash"]
                or idempotent_stats["removed_generations"]
                or idempotent_stats["failed_moves_or_deletes"]
                or idempotent_stats["skipped_unowned_trash"]
                or idempotent_stats["expired_without_ticket"]
                or idempotent_stats["source_identity_mismatches"]):
            raise AssertionError("a repeated collection was not idempotent")

        fresh_dir = root / "fresh-final"
        fresh, fresh_build_s, fresh_save_s = _build(final, fresh_dir, encoder)
        fresh_logic = _verify_logical_state(fresh_dir, final)
        if fresh_logic["logical_source_sha256"] != maintained_logic["logical_source_sha256"]:
            raise AssertionError("fresh rebuild and maintained final source states differ")
        if (fresh_logic["active_sources"], fresh_logic["active_rows"]) != (
            maintained_logic["active_sources"], maintained_logic["active_rows"]
        ):
            raise AssertionError("fresh rebuild and maintained active logical counts differ")
        if fresh_logic["active_pointer_multiset_sha256"] != maintained_logic["active_pointer_multiset_sha256"]:
            raise AssertionError("fresh rebuild and maintained active pointer spans differ")
        fresh_bytes = _inventory(fresh_dir)
        del fresh

        script_path = Path(__file__).resolve()
        script_sha256 = hashlib.sha256(script_path.read_bytes()).hexdigest()
        final_snapshot_sha = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
        final_commit = _git_head()
        source_integrity = (
            final_commit == starting_commit
            and script_sha256 == starting_script_sha
            and final_snapshot_sha == starting_snapshot_sha
        )
        if not source_integrity:
            raise AssertionError("tracked runner/snapshot source or HEAD changed during benchmark")
        # Charge every collector invocation but keep the mandatory wall-clock wait separate.
        collection_seconds = immediate_collection_s + grace_collection_s + repeat_collection_s
        primary_maintenance_plus_collection_s = (
            cumulative_maintain_s + immediate_collection_s + grace_collection_s
        )
        maintenance_pack_primary_s, maintenance_pack_primary_ratio = (
            _maintenance_compaction_totals(
                maintain_s=cumulative_maintain_s,
                packed_save_s=packed_save_s,
                immediate_collection_s=immediate_collection_s,
                grace_collection_s=grace_collection_s,
                fresh_build_s=fresh_build_s,
                fresh_save_s=fresh_save_s,
            )
        )
        receipt: dict[str, object] = {
            "schema": "atlas_heavy_churn_generation_compaction.v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "branch_commit": starting_commit,
            "script_path": "atlas/benchmarks/heavy_churn_compaction.py",
            "script_sha256": script_sha256,
            "snapshot_source_sha256": starting_snapshot_sha,
            "snapshot_source_sha256_at_end": final_snapshot_sha,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "thread_environment": {
                key: os.environ.get(key)
                for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                            "NUMEXPR_NUM_THREADS", "CUDA_VISIBLE_DEVICES")
            },
            "scope": (
                "Synthetic HashingEncoder storage/custody screen. No G4 private corpus, QA panel, "
                "semantic retrieval or answer-quality claim. Source byte reads are supplied in memory."
            ),
            "fixture": {
                "initial_sources": SOURCE_COUNT,
                "final_sources": len(final),
                "initial_topic_shift_sources": SHIFT_INITIAL,
                "replacement_sources": REPLACEMENT_TOTAL,
                "same_id_edits": EDIT_TOTAL,
                "byte_identical_renames": RENAME_TOTAL,
                "final_topic_shift_share": (SHIFT_INITIAL + REPLACEMENT_TOTAL) / SOURCE_COUNT,
                "input_sha256": _sources_sha256(final),
                "encoder": "HashingEncoder",
                "encoder_dim": ENCODER_DIM,
                "encoder_seed": ENCODER_SEED,
                "snapshot_settings": SNAPSHOT_KW,
            },
            "timing_seconds": {
                "initial_build": round(initial_build_s, 6),
                "initial_save": round(initial_save_s, 6),
                "cumulative_30_maintain_and_save": round(cumulative_maintain_s, 6),
                "fresh_final_build": round(fresh_build_s, 6),
                "fresh_final_save": round(fresh_save_s, 6),
                "maintain_over_one_fresh_build_and_save": round(
                    cumulative_maintain_s / max(fresh_build_s + fresh_save_s, 1e-12), 6
                ),
                "immediate_collection": round(immediate_collection_s, 6),
                "grace_collection": round(grace_collection_s, 6),
                "repeat_collection": round(repeat_collection_s, 6),
                "cumulative_maintain_plus_collection": round(
                    cumulative_maintain_s + collection_seconds, 6
                ),
                "maintain_plus_collection_over_one_fresh_build_and_save": round(
                    (cumulative_maintain_s + collection_seconds)
                    / max(fresh_build_s + fresh_save_s, 1e-12), 6
                ),
                "maintain_plus_primary_collection": round(
                    primary_maintenance_plus_collection_s, 6
                ),
                "maintain_plus_primary_collection_over_one_fresh_build_and_save": round(
                    primary_maintenance_plus_collection_s
                    / max(fresh_build_s + fresh_save_s, 1e-12), 6
                ),
                "maintain_plus_pack_plus_primary_collection": round(
                    maintenance_pack_primary_s, 6
                ),
                "maintain_plus_pack_plus_primary_collection_over_one_fresh_build_and_save": round(
                    maintenance_pack_primary_ratio, 6
                ),
                "real_reader_grace_wait_seconds": round(actual_wait_seconds, 6),
            },
            "storage_bytes": {
                "initial_index": initial_bytes,
                "max_index_bytes_after_any_save": peak_bytes,
                "immediately_before_collection": immediate_before,
                "immediately_after_collection": immediate_after,
                "after_real_grace_before_collection": pre_sweep,
                "after_real_grace_collection": post_sweep,
                "fresh_final_rebuild": fresh_bytes,
                "reclaimed_during_grace_collection": pre_sweep["total_bytes"] - post_sweep["total_bytes"],
                "active_dense_compaction": active_dense_compaction,
            },
            "collection": {
                "grace_seconds": _ARRAYS_GRACE_S,
                "immediate_predecessor": predecessor,
                "immediate_predecessor_survived": True,
                "source_integrity_through_run": source_integrity,
                "immediate_pass": immediate_stats,
                "after_real_grace": grace_stats,
                "repeat_idempotence": idempotent_stats,
                "manifest_byte_identical_through_sweeps": True,
                "old_and_trash_directories_zero_after_grace": (
                    post_sweep["superseded_array_directories"] == 0
                    and post_sweep["trash_directories"] == 0
                ),
                "reclamation_complete": (
                    post_sweep["superseded_array_directories"] == 0
                    and post_sweep["trash_directories"] == 0
                    and not grace_stats["failed_moves_or_deletes"]
                    and not grace_stats["skipped_unowned_trash"]
                    and not grace_stats["expired_without_ticket"]
                    and not grace_stats["source_identity_mismatches"]
                ),
            },
            "logical_custody": packed_logic,
            "batches": batch_rows,
            "interpretation": (
                "Generation collection may reduce retained on-disk copies after the real reader grace. "
                "The v6 active-only dense generation shows whether versioned FP32 row packing can reclaim retired "
                "raw_x/z_epoch payload while preserving stable IDs and active retrieval. It does not pack "
                "other row/CSR stores, reduce the n_units-by-dim in-memory allocation, or reduce already "
                "completed foreground update time. This synthetic ratio is not comparable to the historical "
                "G4 0.57x/138MB result."
            ),
        }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    if output_json.exists():
        raise FileExistsError(f"refusing to overwrite existing receipt: {output_json}")
    output_json.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test-only", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()
    if args.self_test_only:
        print(json.dumps(_self_test(), indent=2, sort_keys=True))
        return 0
    if args.output_json is None:
        parser.error("--output-json is required for a measured run")
    receipt = run_benchmark(args.output_json.expanduser().resolve())
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
