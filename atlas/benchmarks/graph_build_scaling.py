"""Measure the bounded graph-build cost with graph rows enabled and disabled.

The corpus is synthetic and intentionally repeats a small vocabulary so the
candidate graph has both shared-term and dense-neighbor work. No model weights
or external data are used. Full positive-degree builds scan all active dense
candidates per target in bounded blocks, so this measures a quadratic pairwise
path with bounded temporary storage. The zero-degree arm also records the cost
of calling the old empty-row builder directly, which isolates the Python row-loop
removed by the structural zero-width fast path.

Run with::

    python -m atlas.benchmarks.graph_build_scaling --repeats 2

Use ``--self-test-only`` for the small instrumentation/control check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np

from atlas import AtlasSnapshot, HashingEncoder
import atlas.snapshot as snapshot_module
from atlas.chunk import redact_path_v3


def _sources(n: int) -> list[tuple[str, bytes]]:
    topics = ("ledger", "vault", "routing", "telemetry", "refund", "quota", "index", "policy")
    teams = ("north", "south", "east", "west", "core", "edge", "ops", "research")
    out: list[tuple[str, bytes]] = []
    for i in range(n):
        body = (
            f"Record {i} covers {topics[i % len(topics)]} subsystem "
            f"team_{teams[(i // 3) % len(teams)]} queue_{i % 97} "
            f"shared_index marker_{i % 31} source_{i % 211}.\n"
        ).encode("utf-8")
        out.append((f"docs/unit-{i:06d}.txt", body))
    return out


def _input_digest(sources: list[tuple[str, bytes]]) -> str:
    h = hashlib.sha256()
    for source_id, body in sources:
        h.update(source_id.encode("utf-8"))
        h.update(b"\0")
        h.update(body)
        h.update(b"\0")
    return h.hexdigest()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _build(
    sources: list[tuple[str, bytes]],
    degree: int,
    *,
    self_test: bool,
    dense_storage: str = "fp32",
    profile_dense: bool = False,
) -> dict[str, object]:
    redact_path_v3.cache_clear()
    cache_at_build_start = redact_path_v3.cache_info()
    cache_empty_at_build_start = (
        cache_at_build_start.hits == 0
        and cache_at_build_start.misses == 0
        and cache_at_build_start.currsize == 0
    )
    encoder = HashingEncoder(dim=64, seed=20261220)
    edge_seconds: list[float] = []
    edge_calls = 0
    phase_seconds = {
        "lexical_csr_build": 0.0,
        "dense_topk": 0.0,
        "lexical_topk": 0.0,
    }
    dense_profile: dict[str, Any] | None = {} if profile_dense else None
    original = AtlasSnapshot._build_edges_for_units
    original_lexical_csr = AtlasSnapshot._build_lexical_csr
    original_lexical_top = AtlasSnapshot._lexical_top_csr
    original_dense_topk = snapshot_module._topk_dot_indices

    def timed_lexical_csr(snapshot: AtlasSnapshot, *args, **kwargs):
        started = perf_counter()
        try:
            return original_lexical_csr(snapshot, *args, **kwargs)
        finally:
            phase_seconds["lexical_csr_build"] += perf_counter() - started

    def timed_lexical_top(snapshot: AtlasSnapshot, *args, **kwargs):
        started = perf_counter()
        try:
            return original_lexical_top(snapshot, *args, **kwargs)
        finally:
            phase_seconds["lexical_topk"] += perf_counter() - started

    def timed_dense_topk(*args, **kwargs):
        started = perf_counter()
        try:
            if dense_profile is None:
                return original_dense_topk(*args, **kwargs)
            kwargs["_phase_stats"] = dense_profile
            return original_dense_topk(*args, **kwargs)
        finally:
            phase_seconds["dense_topk"] += perf_counter() - started

    def timed_builder(snapshot: AtlasSnapshot, target_uids, *, to_base=False, _force_lexical_csr=None):
        nonlocal edge_calls
        edge_calls += 1
        start = perf_counter()
        with patch.object(AtlasSnapshot, "_build_lexical_csr", new=timed_lexical_csr), \
             patch.object(AtlasSnapshot, "_lexical_top_csr", new=timed_lexical_top), \
             patch.object(snapshot_module, "_topk_dot_indices", new=timed_dense_topk):
            if dense_profile is None:
                result = original(
                    snapshot,
                    target_uids,
                    to_base=to_base,
                    _force_lexical_csr=_force_lexical_csr,
                )
            else:
                result = original(
                    snapshot,
                    target_uids,
                    to_base=to_base,
                    _force_lexical_csr=_force_lexical_csr,
                    _dense_phase_stats=dense_profile,
                )
        edge_seconds.append(perf_counter() - start)
        return result

    start = perf_counter()
    with patch.object(AtlasSnapshot, "_build_edges_for_units", new=timed_builder):
        snapshot = AtlasSnapshot.build_from_sources(
            sources,
            encoder,
            max_degree=degree,
            dense_candidates=32,
            lex_candidates=32,
            enable_moments=False,
            dense_storage=dense_storage,
            min_bytes=1,
            max_bytes=256,
            max_subspans=1,
            overlap_bytes=0,
        )
    wall_seconds = perf_counter() - start

    edge_rows_digest = hashlib.sha256()
    row_lengths: list[int] = []
    for uid in snapshot.active_ids:
        row = snapshot.get_row(uid)
        row_lengths.append(len(row))
        edge_rows_digest.update(np.asarray([uid, len(row)], dtype="<i8").tobytes())
        for neighbor, weight in sorted(row.items()):
            edge_rows_digest.update(np.asarray([neighbor], dtype="<i8").tobytes())
            edge_rows_digest.update(np.asarray([weight], dtype="<f8").tobytes())
    nonempty_rows = sum(length > 0 for length in row_lengths)
    edge_count = sum(row_lengths)
    max_row_degree = max(row_lengths, default=0)
    if snapshot._n_active != len(sources) or snapshot._n != len(sources):
        raise RuntimeError("active-unit count differs from the synthetic input count")
    if degree == 0:
        if edge_calls != 0 or edge_count != 0 or snapshot._delta_adj:
            raise RuntimeError("zero-degree graph control retained work or edges")
    elif edge_calls != 1 or max_row_degree > degree or snapshot._delta_adj:
        raise RuntimeError("positive-degree graph control violated its bounded-row invariants")
    legacy_zero_seconds = (
        _legacy_zero_builder_seconds(snapshot) if degree == 0 else None
    )
    path_cache = redact_path_v3.cache_info()
    edge_total = sum(edge_seconds)
    residual_seconds = edge_total - sum(phase_seconds.values())
    if residual_seconds < -1e-6:
        raise RuntimeError("instrumented graph phases exceed edge-builder wall time")
    edge_phases = {
        "lexical_csr_build": round(phase_seconds["lexical_csr_build"], 9),
        "dense_topk": round(phase_seconds["dense_topk"], 9),
        "lexical_topk": round(phase_seconds["lexical_topk"], 9),
        "residual_candidate_assembly_scoring_row_write_and_loop": round(max(0.0, residual_seconds), 9),
    }
    phase_reconciliation_error = edge_total - sum(edge_phases.values())
    if abs(phase_reconciliation_error) > 1e-6:
        raise RuntimeError("instrumented graph phases do not reconcile to edge-builder wall time")
    dense_detail_record = None
    if dense_profile is not None:
        detail_keys = (
            "query_block_access_decode_seconds",
            "candidate_block_access_decode_seconds",
            "dot_product_seconds",
            "block_selection_seconds",
            "merge_assembly_seconds",
            "merge_selection_seconds",
        )
        detail_seconds = {key: float(dense_profile.get(key, 0.0)) for key in detail_keys}
        topk_internal = sum(detail_seconds[key] for key in detail_keys[1:])
        topk_residual = phase_seconds["dense_topk"] - topk_internal
        if topk_residual < -1e-6:
            raise RuntimeError("dense top-k internal phases exceed the measured function wall time")
        dense_detail_record = {
            "enabled": True,
            "timing_scope": {
                "candidate_block_access_decode_seconds": (
                    "wall time for Z[c0:c1]; bounded FP32 view/slice access, or INT8 row decoding on access"
                ),
                "query_block_access_decode_seconds": (
                    "wall time for Zf[chunk]; FP32 advanced-index copy or INT8 query-row decoding"
                ),
                "dot_product_seconds": "wall time for Q @ z_block.T, not measured DRAM traffic",
                "selection_seconds": (
                    "wall time for exact argpartition, cutoff detection, optional tie instrumentation, and tie-row ordering"
                ),
                "cutoff_tie_lexsort_seconds": "nested time spent in full-row lexsort for cutoff-tied rows",
            },
            "query_block_decode_is_in_edge_level_residual": True,
            "selector_stat_semantics": (
                "block/merge counters count selector events, so a query can recur; final_output counters count only the final selector"
            ),
            "phase_seconds": {
                **{key: round(value, 9) for key, value in detail_seconds.items()},
                "dense_topk_unclassified_and_instrumentation_seconds": round(max(0.0, topk_residual), 9),
                "dense_topk_outer_wall_seconds": round(phase_seconds["dense_topk"], 9),
            },
            "selector_stats": {
                key: value
                for key, value in dense_profile.items()
                if key.endswith("selector_calls")
                or key.endswith("selector_rows")
                or key.endswith("cutoff_tied_rows")
                or key.endswith("cutoff_tie_size_histogram")
                or key.endswith("cutoff_tie_extra_entries")
            },
            "selection_subphase_seconds": {
                "tie_stats_instrumentation_seconds": round(
                    float(dense_profile.get("tie_stats_instrumentation_seconds", 0.0)), 9
                ),
                "cutoff_tie_lexsort_seconds": round(
                    float(dense_profile.get("cutoff_tie_lexsort_seconds", 0.0)), 9
                ),
            },
            "dot_blocks": int(dense_profile.get("dot_blocks", 0)),
            "dense_topk_phase_reconciliation_error_seconds": round(
                phase_seconds["dense_topk"] - (topk_internal + max(0.0, topk_residual)), 9
            ),
        }
    return {
        "max_degree": degree,
        "dense_storage": dense_storage,
        "wall_seconds": wall_seconds,
        "edge_builder_calls": edge_calls,
        "edge_builder_seconds": edge_total,
        "edge_phase_seconds": edge_phases,
        "edge_phase_reconciliation_error_seconds": phase_reconciliation_error,
        "dense_topk_detail": dense_detail_record,
        "active_units": snapshot._n_active,
        "nonempty_rows": nonempty_rows,
        "edge_count": edge_count,
        "edge_rows_sha256": edge_rows_digest.hexdigest(),
        "max_row_degree": max_row_degree,
        "graph_array_bytes": int(snapshot._adj_dst.nbytes + snapshot._adj_w.nbytes + snapshot._adj_len.nbytes),
        "delta_row_count": len(snapshot._delta_adj),
        "structurally_graph_disabled": snapshot._graph_storage_is_disabled(),
        "path_cache": {
            "empty_at_build_start": cache_empty_at_build_start,
            "hits": path_cache.hits,
            "misses": path_cache.misses,
            "current_size": path_cache.currsize,
        },
        "legacy_zero_builder_seconds": legacy_zero_seconds,
        "self_test": self_test,
    }


def _legacy_zero_builder_seconds(snapshot: AtlasSnapshot) -> float:
    """Time the previous zero-degree call-site work without changing semantics."""
    started = perf_counter()
    snapshot._build_edges_for_units(list(range(snapshot._n)), to_base=True)
    return perf_counter() - started


def run(
    sizes: list[int],
    repeats: int,
    *,
    self_test: bool,
    dense_storage: str = "fp32",
    profile_dense: bool = False,
) -> dict[str, object]:
    if repeats < 1:
        raise ValueError("repeats must be at least one")
    import scipy
    from scipy.sparse import csr_matrix as _csr_matrix  # preload lazy graph dependency before timings

    cases: list[dict[str, object]] = []
    for n in sizes:
        sources = _sources(n)
        by_degree: dict[str, list[dict[str, object]]] = {"0": [], "16": []}
        profile_overhead_control: list[dict[str, object]] = []
        for repetition in range(repeats):
            order = (0, 16) if repetition % 2 == 0 else (16, 0)
            for degree in order:
                if degree == 16 and profile_dense:
                    # The detail hook adds tie histograms and fine-grained phase timers
                    # only to the positive-degree build. Pair it against a detail-disabled
                    # build of the same source list, alternating order to reduce cache/order bias.
                    profiled_first = repetition % 2 == 1
                    build_modes = (True, False) if profiled_first else (False, True)
                    pair: dict[bool, dict[str, object]] = {}
                    for with_profile in build_modes:
                        pair[with_profile] = _build(
                            sources,
                            degree,
                            self_test=self_test,
                            dense_storage=dense_storage,
                            profile_dense=with_profile,
                        )
                    profiled = pair[True]
                    unprofiled = pair[False]
                    edge_rows_match = (
                        profiled["edge_rows_sha256"] == unprofiled["edge_rows_sha256"]
                    )
                    if not edge_rows_match:
                        raise RuntimeError("profiled and unprofiled graph rows differ")
                    profiled_dense = profiled.get("edge_phase_seconds", {}).get("dense_topk")
                    unprofiled_dense = unprofiled.get("edge_phase_seconds", {}).get("dense_topk")
                    profile_overhead_control.append({
                        "repetition": repetition,
                        "profiled_first": profiled_first,
                        "input_sha256": _input_digest(sources),
                        "edge_rows_sha256_match": True,
                        "edge_rows_sha256": profiled["edge_rows_sha256"],
                        "profiled_wall_seconds": profiled["wall_seconds"],
                        "unprofiled_wall_seconds": unprofiled["wall_seconds"],
                        "profiled_edge_builder_seconds": profiled["edge_builder_seconds"],
                        "unprofiled_edge_builder_seconds": unprofiled["edge_builder_seconds"],
                        "profiled_dense_topk_outer_seconds": profiled_dense,
                        "unprofiled_dense_topk_outer_seconds": unprofiled_dense,
                        "dense_topk_outer_delta_seconds": float(profiled_dense)
                        - float(unprofiled_dense),
                        "wall_delta_seconds": float(profiled["wall_seconds"])
                        - float(unprofiled["wall_seconds"]),
                        "edge_builder_delta_seconds": float(profiled["edge_builder_seconds"])
                        - float(unprofiled["edge_builder_seconds"]),
                        "unprofiled_path_cache": unprofiled["path_cache"],
                    })
                    by_degree[str(degree)].append(profiled)
                    continue
                result = _build(
                    sources,
                    degree,
                    self_test=self_test,
                    dense_storage=dense_storage,
                    profile_dense=profile_dense,
                )
                by_degree[str(degree)].append(result)
        cases.append({
            "units": n,
            "input_sha256": _input_digest(sources),
            "by_degree": by_degree,
            "profile_overhead_control": profile_overhead_control,
        })
    script_path = Path(__file__).resolve()
    atlas_dir = script_path.parents[1]
    cache_checks = [
        (case["units"], build["path_cache"])
        for case in cases
        for builds in case["by_degree"].values()
        for build in builds
    ] + [
        (case["units"], control["unprofiled_path_cache"])
        for case in cases
        for control in case["profile_overhead_control"]
    ]
    cache_clear_verified = all(
        cache["empty_at_build_start"] and cache["misses"] >= units
        for units, cache in cache_checks
    )
    return {
        "schema": "lsr-graph-build-scaling-v3",
        "git_head": os.environ.get("LSR_GIT_HEAD", "not-pinned"),
        "source_sha256": {
            "atlas/snapshot.py": _file_digest(atlas_dir / "snapshot.py"),
            "atlas/benchmarks/graph_build_scaling.py": _file_digest(script_path),
        },
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "thread_environment": {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        },
        "path_cache_cleared_before_every_build": cache_clear_verified,
        "preloaded_scipy_sparse_before_timings": True,
        "repeats": repeats,
        "dense_storage": dense_storage,
        "dense_detail_enabled": profile_dense,
        "profile_overhead_control_scope": (
            "When dense detail is enabled, every positive-degree detail-enabled build is paired with a detail-disabled build "
            "on the same source list; pair order alternates across repetitions and exact edge-row parity is required. "
            "Both paths retain outer benchmark timing wrappers, so deltas estimate only incremental dense-detail-hook cost. "
            "Use detail-disabled wall times for build comparisons and detail-enabled times for phase attribution."
        ) if profile_dense else None,
        "sizes": sizes,
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[25_000, 50_000, 100_000])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--dense-storage", choices=("fp32", "int8"), default="fp32")
    parser.add_argument("--dense-detail", action="store_true")
    parser.add_argument("--self-test-only", action="store_true")
    parser.add_argument("--output", type=Path, help="write the compact JSON receipt to this path")
    args = parser.parse_args()
    # Keep the control small while crossing the >=64 full-base threshold so the
    # lexical-CSR instrumentation is exercised alongside dense top-k timing.
    sizes = [64] if args.self_test_only else args.sizes
    started_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = perf_counter()
    result = run(
        sizes,
        2 if args.self_test_only else args.repeats,
        self_test=args.self_test_only,
        dense_storage=args.dense_storage,
        profile_dense=args.dense_detail or args.self_test_only,
    )
    result["run_capture"] = {
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_seconds": round(perf_counter() - started, 3),
        "pid": os.getpid(),
    }
    if args.self_test_only:
        arms = result["cases"][0]["by_degree"]
        zero = arms["0"][0]
        full = arms["16"][0]
        overhead_control = result["cases"][0]["profile_overhead_control"]
        if len(overhead_control) != 2 or any(
            not control["edge_rows_sha256_match"] for control in overhead_control
        ):
            raise SystemExit("profiled/unprofiled positive-degree controls failed parity")
        if [control["profiled_first"] for control in overhead_control] != [False, True]:
            raise SystemExit("profiled/unprofiled control order did not alternate")
        if any(
            float(control["profiled_wall_seconds"]) <= 0
            or float(control["unprofiled_wall_seconds"]) <= 0
            or float(control["profiled_dense_topk_outer_seconds"]) <= 0
            or float(control["unprofiled_dense_topk_outer_seconds"]) <= 0
            for control in overhead_control
        ):
            raise SystemExit("profiled/unprofiled control missed a build timing")
        for control in overhead_control:
            for delta_name, left_name, right_name in (
                ("wall_delta_seconds", "profiled_wall_seconds", "unprofiled_wall_seconds"),
                ("edge_builder_delta_seconds", "profiled_edge_builder_seconds", "unprofiled_edge_builder_seconds"),
                (
                    "dense_topk_outer_delta_seconds",
                    "profiled_dense_topk_outer_seconds",
                    "unprofiled_dense_topk_outer_seconds",
                ),
            ):
                expected_delta = float(control[left_name]) - float(control[right_name])
                if abs(float(control[delta_name]) - expected_delta) > 1e-12:
                    raise SystemExit(f"profiled/unprofiled {delta_name} is inconsistent")
            cache = control["unprofiled_path_cache"]
            if not cache["empty_at_build_start"] or cache["misses"] < sizes[0]:
                raise SystemExit("unprofiled profile-control path-cache isolation failed")
        if not result["path_cache_cleared_before_every_build"] or not result["preloaded_scipy_sparse_before_timings"]:
            raise SystemExit("timing-control metadata failed")
        if not zero["path_cache"]["empty_at_build_start"] or not full["path_cache"]["empty_at_build_start"]:
            raise SystemExit("path-cache isolation failed")
        if zero["path_cache"]["misses"] < len(_sources(sizes[0])) or full["path_cache"]["misses"] < len(_sources(sizes[0])):
            raise SystemExit("path-cache did not produce cold misses for both arms")
        if (zero["path_cache"]["hits"], zero["path_cache"]["misses"]) != (
            full["path_cache"]["hits"], full["path_cache"]["misses"]
        ):
            raise SystemExit("path-cache counters differ across arms")
        if zero["edge_builder_calls"] != 0 or not zero["structurally_graph_disabled"] or zero["max_row_degree"] != 0:
            raise SystemExit("zero-degree control failed: graph builder was called")
        if full["edge_builder_calls"] != 1 or full["edge_count"] <= 0 or full["max_row_degree"] > 16:
            raise SystemExit("positive-degree control failed: graph edges were not built")
        if any(
            full["edge_phase_seconds"][name] <= 0
            for name in ("dense_topk", "lexical_csr_build", "lexical_topk")
        ):
            raise SystemExit("positive-degree phase instrumentation missed a required stage")
        if any(value < 0 for value in full["edge_phase_seconds"].values()):
            raise SystemExit("positive-degree phase instrumentation returned a negative duration")
        if abs(full["edge_phase_reconciliation_error_seconds"]) > 1e-6:
            raise SystemExit("positive-degree phase instrumentation did not reconcile")
        dense_detail = full["dense_topk_detail"]
        if dense_detail is None or not dense_detail["enabled"]:
            raise SystemExit("detailed dense-top-k instrumentation did not run")
        if dense_detail["phase_seconds"]["dot_product_seconds"] <= 0:
            raise SystemExit("dense-top-k dot-product phase was not measured")
        if dense_detail["phase_seconds"]["candidate_block_access_decode_seconds"] < 0:
            raise SystemExit("dense-top-k candidate access/decode time was negative")
        if abs(dense_detail["dense_topk_phase_reconciliation_error_seconds"]) > 1e-6:
            raise SystemExit("detailed dense-top-k phases did not reconcile")
        print("graph-build-scaling self-test: PASS")
        return 0
    output = json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
