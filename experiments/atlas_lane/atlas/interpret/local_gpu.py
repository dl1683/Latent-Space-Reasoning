"""GPU-queue runner for local small Qwen3 interpreters (Phase A, zero SGD).

Runs strictly through `astra/tools/gpu_queue.py` on the `main` worker, using per-arm
`gpu_guard` scopes, verified single-read freeze hashing, RAM admission preflight, and
`thermal_pace(target_c=82)` after load/warmup, between batches, and in `finally`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

SUTRA_ROOT = Path("C:/Users/devan/Projects/AI Moonshots/moonshot-sutra")
LSR_ROOT = Path("C:/Users/devan/Projects/Latent-Space-Reasoning-rr")
for _p in (str(LSR_ROOT), str(SUTRA_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.atlas_lane.atlas.safety import (
    atomic_write_json,
    bytes_sha256,
    check_ram_guard,
    checked_path,
    file_sha256,
    read_verified_bytes,
    utc_now,
)
from experiments.atlas_lane.atlas.interpret.backends import LOCAL_QWEN_SPECS, LocalQwenInterpreter
from experiments.atlas_lane.atlas.interpret.records import RegionEvidenceBundle


def load_verified_freeze_and_bundles(freeze_path: Path) -> tuple[str, dict[str, Any], str, dict[str, Any]]:
    """Read & hash FREEZE.json and bundles.json from the exact bytes consumed (no TOCTOU)."""
    freeze_raw = read_verified_bytes(freeze_path)
    freeze_sha = bytes_sha256(freeze_raw)
    freeze = json.loads(freeze_raw.decode("utf-8"))
    files = freeze.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("FREEZE.json must contain a non-empty 'files' manifest")
    bundles_path = checked_path(Path(freeze["bundles_path"]), must_exist=True)
    bundles_key = str(bundles_path.resolve())
    if bundles_key not in files:
        raise ValueError(f"bundles_path {bundles_key} is not pinned in FREEZE.json['files']")

    bundles_raw: bytes | None = None
    for raw_path, expected_sha in files.items():
        p = checked_path(Path(raw_path), must_exist=True)
        if str(p.resolve()) == bundles_key:
            bundles_raw = read_verified_bytes(p, expected_sha)
        else:
            actual = file_sha256(p)
            if actual != expected_sha:
                raise ValueError(f"Frozen asset changed since freeze: {raw_path} ({actual[:12]} != {expected_sha[:12]})")
    if bundles_raw is None:
        raise ValueError("Failed to read verified bundles bytes")
    bundles_sha = bytes_sha256(bundles_raw)
    bundles_doc = json.loads(bundles_raw.decode("utf-8"))
    return freeze_sha, freeze, bundles_sha, bundles_doc


def run_local_models(
    *,
    freeze_path: Path,
    models: list[str],
    out_dir: Path,
    pace_every: int = 4,
    target_c: int = 82,
    vram_gb: float = 6.0,
    host_gb: float = 12.0,
    require_queue: bool = True,
) -> dict[str, Any]:
    if not (math.isfinite(vram_gb) and 0 < vram_gb <= 8.0):
        raise ValueError(f"vram_gb must be finite in (0, 8.0], got {vram_gb}")
    if not (math.isfinite(host_gb) and 0 < host_gb <= 32.0):
        raise ValueError(f"host_gb must be finite in (0, 32.0], got {host_gb}")
    if pace_every < 1:
        raise ValueError(f"pace_every must be >= 1, got {pace_every}")
    if not models:
        raise ValueError("At least one local model must be specified")
    for backend in models:
        if backend not in LOCAL_QWEN_SPECS:
            raise ValueError(f"Unsupported local model backend: {backend!r}")
        if vram_gb < float(LOCAL_QWEN_SPECS[backend]["declared_vram_gb"]):
            raise ValueError(
                f"vram_gb={vram_gb} is below declared_vram_gb={LOCAL_QWEN_SPECS[backend]['declared_vram_gb']} for {backend}"
            )

    if require_queue:
        outcome = os.environ.get("ASTRA_QUEUE_OUTCOME", "").strip()
        if not outcome or not outcome.endswith(".main"):
            raise RuntimeError("local_gpu.py must run on astra/tools/gpu_queue.py main worker (ASTRA_QUEUE_OUTCOME=*.main)")

    # Host RAM admission check BEFORE bulk bundle reads or model loading.
    check_ram_guard(declared_additional_gb=host_gb, admission=True)

    freeze_sha, _freeze, bundles_sha, bundles_doc = load_verified_freeze_and_bundles(freeze_path)
    tasks = list(bundles_doc["tasks"])
    if not tasks:
        raise ValueError("bundles.json contains zero tasks")

    from astra.tools.gpu_guard import gpu_guard
    from astra.tools.thermal_guard import thermal_pace
    import torch

    out_dir = checked_path(out_dir, must_exist=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipts: dict[str, Any] = {}

    thermal_pace(target_c=target_c, sync_cuda=False)
    try:
        for idx_m, backend in enumerate(models):
            if idx_m > 0:
                thermal_pace(target_c=target_c, sync_cuda=True)

            # Separate per-arm gpu_guard scope so each arm reports its own true peak VRAM & RSS,
            # and publish the arm output JSON strictly AFTER guard exit succeeds!
            arm_payload: dict[str, Any] | None = None
            with gpu_guard(vram_gb, f"atlas_interpret_{backend}", host_gb=host_gb) as guard:
                torch.cuda.reset_peak_memory_stats(0)
                t_arm0 = time.monotonic()
                rows: list[dict[str, Any]] = []
                with LocalQwenInterpreter(backend=backend, device="cuda:0", require_queue_guard=require_queue) as interp:
                    interp.load()
                    warmup_ms = interp.warmup()
                    thermal_pace(target_c=target_c, sync_cuda=True)
                    print(
                        f"[local_gpu] loaded {backend} ({interp.model_id}) in {interp.load_ms:.1f} ms; "
                        f"warmup={warmup_ms:.1f} ms",
                        flush=True,
                    )
                    for i, item in enumerate(tasks, 1):
                        bundle = RegionEvidenceBundle.from_dict(item["bundle"])
                        res = interp.interpret(bundle)
                        rows.append(
                            {
                                "task_id": item["task_id"],
                                "stage": item["stage"],
                                "corpus_id": item["corpus_id"],
                                "result": res.to_dict(),
                            }
                        )
                        print(
                            f"  [{backend}] {i:02d}/{len(tasks)} {item['task_id']}: "
                            f"{res.latency_ms:.0f} ms, {res.word_count}w, "
                            f"mech_pass={res.audit['mechanical_pass']}, "
                            f"ptrs={res.audit['pointers_valid_count']}/{res.audit['pointers_cited_count']}",
                            flush=True,
                        )
                        if i % pace_every == 0 and i < len(tasks):
                            thermal_pace(target_c=target_c, sync_cuda=True)
                    load_ms = interp.load_ms
                    model_id = interp.model_id

                peak_alloc_gb = round(torch.cuda.max_memory_allocated(0) / 1e9, 3)
                peak_res_gb = round(torch.cuda.max_memory_reserved(0) / 1e9, 3)
                arm_wall_s = round(time.monotonic() - t_arm0, 2)
                latencies = [r["result"]["latency_ms"] for r in rows]
                word_counts = [r["result"]["word_count"] for r in rows]
                arm_payload = {
                    "backend": backend,
                    "model": model_id,
                    "spec": LOCAL_QWEN_SPECS[backend],
                    "freeze_sha256": freeze_sha,
                    "bundles_sha256": bundles_sha,
                    "completed_utc": utc_now(),
                    "training_tokens": 0,
                    "load_ms": load_ms,
                    "warmup_ms": warmup_ms,
                    "arm_wall_s": arm_wall_s,
                    "peak_cuda_allocated_gb": peak_alloc_gb,
                    "peak_cuda_reserved_gb": peak_res_gb,
                    "guard_peak_global_gpu_gb": round(guard.peak_gpu / 1e9, 3),
                    "guard_peak_host_rss_gb": round(guard.peak_host / 1e9, 3),
                    "latency_ms_mean": round(statistics.mean(latencies), 2),
                    "latency_ms_median": round(statistics.median(latencies), 2),
                    "latency_ms_p95": round(sorted(latencies)[min(len(latencies) - 1, int(0.95 * len(latencies)))], 2),
                    "word_count_mean": round(statistics.mean(word_counts), 1),
                    "mechanical_pass_count": sum(1 for r in rows if r["result"]["audit"]["mechanical_pass"]),
                    "task_count": len(rows),
                    "tasks": rows,
                }

            # Publish strictly AFTER guard cleanly released.
            assert arm_payload is not None
            out_path = out_dir / f"{backend}.json"
            atomic_write_json(out_path, arm_payload)
            receipts[backend] = {
                "path": str(out_path),
                "latency_ms_median": arm_payload["latency_ms_median"],
                "peak_cuda_reserved_gb": arm_payload["peak_cuda_reserved_gb"],
                "guard_peak_global_gpu_gb": arm_payload["guard_peak_global_gpu_gb"],
                "mechanical_pass_count": arm_payload["mechanical_pass_count"],
            }
            print(
                f"[local_gpu] DONE {backend}: median={arm_payload['latency_ms_median']:.0f} ms, "
                f"peak_res={arm_payload['peak_cuda_reserved_gb']:.2f} GB, "
                f"mech_pass={arm_payload['mechanical_pass_count']}/{len(arm_payload['tasks'])}",
                flush=True,
            )
    finally:
        try:
            thermal_pace(target_c=target_c, sync_cuda=False)
        except Exception:
            pass

    summary_path = out_dir / "local_gpu_receipt.json"
    atomic_write_json(
        summary_path,
        {
            "freeze_sha256": freeze_sha,
            "bundles_sha256": bundles_sha,
            "completed_utc": utc_now(),
            "training_tokens": 0,
            "models": receipts,
        },
    )
    if os.environ.get("ASTRA_QUEUE_OUTCOME"):
        Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text(f"ran {summary_path}\n", encoding="utf-8")
    return receipts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run local Qwen3 Phase-A interpreters on GPU via gpu_queue.")
    ap.add_argument("--freeze", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["qwen3_1.7b", "qwen3_4b"], choices=sorted(LOCAL_QWEN_SPECS))
    ap.add_argument("--vram-gb", type=float, default=6.0)
    ap.add_argument("--host-gb", type=float, default=12.0)
    ap.add_argument("--pace-every", type=int, default=4)
    ap.add_argument("--target-c", type=int, default=82)
    args = ap.parse_args(argv)
    run_local_models(
        freeze_path=args.freeze,
        models=args.models,
        out_dir=args.out_dir,
        pace_every=args.pace_every,
        target_c=args.target_c,
        vram_gb=args.vram_gb,
        host_gb=args.host_gb,
        require_queue=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
