"""Immutable WSP amendment supplying the omitted namespace on the scorer path."""
from __future__ import annotations

import argparse
import os
import threading
from pathlib import Path
import time

import numpy as np
import torch

import r2_contract as c
from r2_model import Affines
import reader
import score_round2 as ev
import smoke
import wsp_round2 as core

DEFAULT = c.ROOT / "WSP_D2_V4_R2_RETRY_FREEZE.json"
AMENDMENT = c.ROOT / "WSP_R2_SCORER_AMENDMENT.md"
EXPECTED_ERROR = "NameError: name 'unit_order' is not defined"

# The predecessor is frozen. Its paired probe resolves this name in its module.
core.unit_order = ev.unit_order


def freeze(path, previous_manifest, previous_hash):
    previous = c.verify(previous_manifest, previous_hash)
    receipt_path = c.attempt_result("wsp", previous_hash)
    receipt = smoke.read_json(receipt_path)
    if (previous["stage"] != "wsp" or receipt["freeze_sha256"] != previous_hash or receipt["passed"]
            or receipt["error"] != EXPECTED_ERROR or receipt["optimizer_steps"] != 0):
        raise ValueError("Retry requires the specific scoring-only failure after the frozen fit")
    for name in ("bank", "coefficients"):
        smoke.check_hash(Path(receipt[name]), receipt[f"{name}_sha256"])
    c.freeze(path, (Path(__file__), AMENDMENT, receipt_path, Path(receipt["bank"]), Path(receipt["coefficients"])),
             parents=(previous_manifest,), stage="wsp", previous_hash=previous_hash,
             s1_hash=previous["s1_hash"], s1_manifest=previous["s1_manifest"],
             wall_seconds=previous["wall_seconds"]-receipt["wall_s"])


def run(manifest, digest):
    cfg = c.verify(manifest, digest)
    if cfg["stage"] != "wsp" or not cfg.get("previous_hash") or cfg["wall_seconds"] <= 0:
        raise ValueError("Wrong scorer retry stage or exhausted construction envelope")
    receipt = smoke.read_json(c.attempt_result("wsp", cfg["previous_hash"]))
    if receipt["error"] != EXPECTED_ERROR:
        raise ValueError("Unexpected predecessor outcome")
    s1 = c.require_result("s1", cfg["s1_manifest"], cfg["s1_hash"])
    output = c.attempt_result("wsp", digest)
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    deadline = started + cfg["wall_seconds"]
    result = {k:v for k,v in receipt.items() if k not in ("error", "wall_s", "fitted_canaries")}
    result.update(freeze_sha256=digest, prior_attempt=dict(freeze_sha256=cfg["previous_hash"],
                  wall_s=receipt["wall_s"], error=receipt["error"]))
    watchdog = threading.Timer(cfg["wall_seconds"], lambda: os._exit(86))
    watchdog.daemon = True
    watchdog.start()
    try:
        from threadpoolctl import threadpool_limits
        with c.gpu_environment("atlas_wsp_r2_scoring"), torch.inference_mode(), threadpool_limits(limits=4):
            tok, encoder = reader.load_laya()
            width = encoder.config.hidden_size
            with np.load(receipt["coefficients"], allow_pickle=False) as arrays:
                models = {arm: Affines(width, "cuda").use(arrays, arm) for arm in core.METHODS}
            native = core.legacy.native_head(width)
            gate = core.evaluate(encoder, tok, models, native, s1["by_corpus"], deadline, result)
            result.update(gate=gate, passed=gate["passed"], peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        watchdog.cancel()
        result["wall_s"] = time.monotonic()-started
        result["combined_executor_wall_s"] = result["wall_s"]+receipt["wall_s"]
        smoke.write_json(output, result)
    c.announce(output)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("freeze", "verify", "run"))
    ap.add_argument("--manifest", type=Path, default=DEFAULT)
    ap.add_argument("--freeze-sha")
    ap.add_argument("--previous-manifest", type=Path, default=core.DEFAULT)
    ap.add_argument("--previous-sha")
    args = ap.parse_args()
    if args.stage == "freeze":
        freeze(args.manifest, args.previous_manifest, args.previous_sha)
    elif args.stage == "verify":
        c.verify(args.manifest, args.freeze_sha)
    else:
        run(args.manifest, args.freeze_sha)


if __name__ == "__main__":
    main()

