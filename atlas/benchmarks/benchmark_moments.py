"""Reproducible CPU scaling/control benchmark for the M1 moment primitive.

This measures numeric accumulation only. It is not an encoder, corpus-recall,
or end-to-end Atlas benchmark. Run with ``python -m atlas.benchmarks.benchmark_moments``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time

import numpy as np

from atlas.moments import FixedPositiveRbfMap, MomentForest


def _unit_rows(rng: np.random.Generator, count: int, dim: int) -> np.ndarray:
    rows = rng.normal(size=(count, dim))
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def _path(index: int, leaf_size: int, fanout: int) -> tuple[str, str, str]:
    leaf = index // leaf_size
    parent = leaf // fanout
    return "root", f"parent:{parent}", f"leaf:{leaf}"


def _build(
    feature_map: FixedPositiveRbfMap,
    ids: list[str],
    paths: list[tuple[str, str, str]],
    keys: np.ndarray,
    values: np.ndarray,
) -> MomentForest:
    forest = MomentForest(feature_map, value_dim=values.shape[1])
    for unit_id, path, key, value in zip(ids, paths, keys, values):
        forest.add(unit_id, path, key, value)
    return forest


def _max_summary_error(
    forest: MomentForest,
    block: str,
    queries: np.ndarray,
    key_features: np.ndarray,
    values: np.ndarray,
) -> float:
    errors = []
    for query, query_features in zip(queries, forest.query_map(queries)):
        weights = key_features @ query_features
        expected = (weights @ values) / weights.sum()
        actual = forest.summary(block, query)
        if actual.abstain or actual.value is None:
            raise AssertionError("non-empty root unexpectedly abstained")
        errors.append(float(np.max(np.abs(actual.value - expected))))
    return max(errors, default=0.0)


def run(units: int, seed: int) -> dict[str, object]:
    if units < 1000:
        raise ValueError("use at least 1,000 units for a useful scaling run")

    rng = np.random.default_rng(seed)
    input_dim = 128
    feature_dim = 48
    leaf_size = 128
    parent_fanout = 16
    update_count = max(1, units // 100)

    keys = _unit_rows(rng, units, input_dim)
    noise = _unit_rows(rng, units, input_dim)
    values = 0.75 * keys + 0.25 * noise
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    ids = [f"unit:{i}" for i in range(units)]
    paths = [_path(i, leaf_size, parent_fanout) for i in range(units)]
    feature_map = FixedPositiveRbfMap.fit(
        keys, unit_ids=ids, n_features=feature_dim, seed=seed
    )

    start_wall = time.perf_counter()
    start_cpu = time.process_time()
    forest = _build(feature_map, ids, paths, keys, values)
    initial_wall = time.perf_counter() - start_wall
    initial_cpu = time.process_time() - start_cpu

    query_count = 16
    queries = _unit_rows(rng, query_count, input_dim)
    key_features = feature_map(keys)
    max_error_before = _max_summary_error(
        forest, "root", queries, key_features, values
    )

    retired = np.sort(rng.choice(units, size=update_count, replace=False))
    retired_set = set(int(i) for i in retired)
    replacement_keys = _unit_rows(rng, update_count, input_dim)
    replacement_noise = _unit_rows(rng, update_count, input_dim)
    replacement_values = 0.75 * replacement_keys + 0.25 * replacement_noise
    replacement_values /= np.linalg.norm(
        replacement_values, axis=1, keepdims=True
    )

    start_wall = time.perf_counter()
    start_cpu = time.process_time()
    for index in retired:
        i = int(index)
        forest.remove(ids[i], keys[i], values[i])
    replacement_ids = [f"replacement:{i}" for i in range(update_count)]
    replacement_paths = [paths[int(i)] for i in retired]
    for unit_id, path, key, value in zip(
        replacement_ids, replacement_paths, replacement_keys, replacement_values
    ):
        forest.add(unit_id, path, key, value)
    update_wall = time.perf_counter() - start_wall
    update_cpu = time.process_time() - start_cpu

    keep = np.asarray([i for i in range(units) if i not in retired_set])
    rebuilt_ids = [ids[int(i)] for i in keep] + replacement_ids
    rebuilt_paths = [paths[int(i)] for i in keep] + replacement_paths
    rebuilt_keys = np.concatenate((keys[keep], replacement_keys), axis=0)
    rebuilt_values = np.concatenate((values[keep], replacement_values), axis=0)
    start_wall = time.perf_counter()
    rebuilt = _build(
        feature_map,
        rebuilt_ids,
        rebuilt_paths,
        rebuilt_keys,
        rebuilt_values,
    )
    rebuild_wall = time.perf_counter() - start_wall

    all_blocks = set(forest.block_ids) | set(rebuilt.block_ids)
    max_state_error = 0.0
    for block_id in all_blocks:
        left = forest.block_state(block_id)
        right = rebuilt.block_state(block_id)
        if left is None or right is None:
            raise AssertionError(f"active block mismatch at {block_id!r}")
        if left[2] != right[2]:
            raise AssertionError(f"count mismatch at {block_id!r}")
        max_state_error = max(
            max_state_error,
            float(np.max(np.abs(left[0] - right[0]))),
            float(np.max(np.abs(left[1] - right[1]))),
        )

    key_features_after = feature_map(rebuilt_keys)
    max_error_after = _max_summary_error(
        forest, "root", queries, key_features_after, rebuilt_values
    )
    moment_bytes = sum(
        total.nbytes + mass.nbytes
        for block_id in forest.block_ids
        for total, mass, _ in [forest.block_state(block_id)]
        if total is not None and mass is not None
    )

    return {
        "scope": "numeric primitive only; no encoder, graph, pointer store, or search baseline",
        "seed": seed,
        "units": units,
        "input_dim": input_dim,
        "feature_dim": feature_dim,
        "value_dim": input_dim,
        "leaf_size": leaf_size,
        "parent_fanout": parent_fanout,
        "query_count": query_count,
        "updated_units": update_count,
        "active_blocks_after_update": len(forest.block_ids),
        "moment_accumulator_bytes_fp64": moment_bytes,
        "moment_accumulator_bytes_per_active_unit": moment_bytes / units,
        "initial_build_wall_seconds": initial_wall,
        "initial_build_cpu_seconds": initial_cpu,
        "incremental_delete_insert_wall_seconds": update_wall,
        "incremental_delete_insert_cpu_seconds": update_cpu,
        "full_rebuild_wall_seconds": rebuild_wall,
        "full_rebuild_wall_speedup_for_this_update_fraction": (
            rebuild_wall / update_wall if update_wall else None
        ),
        "max_abs_query_error_vs_direct_pre_update": max_error_before,
        "max_abs_query_error_vs_direct_post_update": max_error_after,
        "max_abs_incremental_vs_rebuild_state_error": max_state_error,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    print(json.dumps(run(args.units, args.seed), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
