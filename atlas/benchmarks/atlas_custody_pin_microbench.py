"""Small synthetic CPU pilot for Atlas immutable-pin and maintenance costs.

This is a data-structure microbenchmark, not a retrieval-quality gate. It uses
HashingEncoder and synthetic records so it never downloads a model or corpus.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import numpy as np

from atlas import Atlas, AtlasSnapshot, HashingEncoder


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(np.ceil(percentile * len(ordered))) - 1))
    return float(ordered[index])


def _pin_array_bytes(state) -> int:
    arrays = (
        state.active_ids,
        state.id_to_pos,
        state.z_matrix,
        state.center,
        state.mv_off,
        state.mv_q,
        state.mv_s,
        state.rows._dst,
        state.rows._weights,
        state.rows._lengths,
    )
    return int(sum(arr.nbytes for arr in arrays))


def run(*, units: int, repeats: int, dim: int, seed: int) -> dict[str, object]:
    encoder = HashingEncoder(dim=dim, seed=seed)
    sources = []
    for uid in range(units):
        body = (
            f"record {uid} latent atlas planning bridge token_{uid % 97} shared_context "
            * 8
        ).encode("utf-8")
        sources.append((f"synthetic_{uid:07d}.txt", body))

    start = time.perf_counter()
    snapshot = AtlasSnapshot.build_from_sources(
        sources,
        encoder,
        max_subspans=2,
        min_bytes=256,
        max_bytes=512,
        max_degree=8,
        enable_moments=False,
    )
    build_seconds = time.perf_counter() - start

    start = time.perf_counter()
    atlas = Atlas(snapshot, encoder)
    initial_pin_seconds = time.perf_counter() - start
    first_pin = atlas._publication.head().payload

    query_times_ms = []
    for _ in range(repeats):
        start = time.perf_counter()
        atlas.orient(
            "Which planning record contains the latent atlas bridge context?",
            k=8,
            n_seeds=8,
            frontier_cap=256,
            empty_seed_floor=0.0,
        )
        query_times_ms.append((time.perf_counter() - start) * 1000.0)

    start = time.perf_counter()
    report = atlas.maintain(withdraw_sources=["synthetic_0000000.txt"])
    withdraw_republish_seconds = time.perf_counter() - start
    current_pin = atlas._publication.head().payload

    return {
        "benchmark": "atlas-immutable-pin-cpu-microbench-v1",
        "scope": "synthetic data-structure timing; not retrieval quality or scale proof",
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "encoder": encoder.model_id,
        },
        "config": {
            "requested_sources": units,
            "dim": dim,
            "max_subspans": 2,
            "max_degree": 8,
            "query_repeats": repeats,
        },
        "corpus": {
            "source_count": len(sources),
            "unit_count": int(snapshot._n),
            "active_before": first_pin.n_active,
            "active_after": current_pin.n_active,
        },
        "seconds": {
            "snapshot_build": build_seconds,
            "initial_pin_capture": initial_pin_seconds,
            "withdraw_and_republish": withdraw_republish_seconds,
        },
        "orientation_ms": {
            "p50": statistics.median(query_times_ms),
            "p95": _percentile(query_times_ms, 0.95),
            "samples": query_times_ms,
        },
        "pin": {
            "array_bytes_before": _pin_array_bytes(first_pin),
            "array_bytes_after": _pin_array_bytes(current_pin),
            "posting_entries_before": sum(len(v) for v in first_pin.postings.values()),
            "sparse_signature_entries_before": sum(
                len(v) for v in first_pin.sparse_signatures.values()
            ),
            "withdraw_report": {
                "epoch_id": report.epoch_id,
                "data_version": report.data_version,
                "retired_units": report.retired_units,
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.units < 2 or args.repeats < 2 or args.dim < 1:
        parser.error("units must be >=2, repeats >=2, and dim >=1")
    result = run(units=args.units, repeats=args.repeats, dim=args.dim, seed=args.seed)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
