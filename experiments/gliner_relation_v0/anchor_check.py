"""Check a complete Relex word anchor without repeating semantic selection.

Rebuilds the unchanged frozen source/schema, checks exact equality with the
already evaluated legacy relation component, and verifies a source-denied
restart. It does not change thresholds, schema, annotations or the quality gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from . import relex, relex_runtime
from .smoke import FIXTURE_HASHES, HERE, _compose_all


def run(args):
    if args.output.exists():
        raise FileExistsError("Preserve the existing anchor receipt")
    fixtures, hashes = {}, {}
    for name, expected in FIXTURE_HASHES.items():
        raw = (HERE / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        if hashes[name] != expected:
            raise ValueError("Frozen input changed")
        fixtures[name] = json.loads(raw)
    docs = fixtures["corpus.json"]["documents"]
    contract = fixtures["tasks.json"]
    requests = [{k: task[k] for k in ("id", "seed", "path")} for task in contract["tasks"]]
    started = time.perf_counter()
    model = relex_runtime.load_model(args.model, threads=args.threads)
    model_seconds = time.perf_counter() - started
    manifest = relex.build_world(model, docs, contract["relations"], args.world, relex_runtime.MODEL_PIN)
    new = relex.ResidentRelations.load(model, args.world, expected_world_pin=manifest["world_pin"])
    new_readout = new.infer()
    new_logits = new.last_logits.copy()
    old = relex.ResidentRelations.load(model, args.legacy, expected_model_pin=relex_runtime.MODEL_PIN)
    if old.manifest["format"] != relex.LEGACY_FORMAT:
        raise ValueError("The comparison archive must be the original endpoint-only format")
    old_readout = old.infer()
    same_shape = old.last_logits.shape == new_logits.shape
    error = float(np.max(np.abs(old.last_logits-new_logits))) if same_shape and new_logits.size else 0.0
    if not same_shape or not np.array_equal(old.last_logits, new_logits):
        raise AssertionError("Adding contextual word retention changed native relation logits")
    if old_readout["relations"] != new_readout["relations"]:
        raise AssertionError("Adding contextual word retention changed relation rows")
    old_candidates = [{k:v for k,v in row.items() if k!="world_pin"} for row in old_readout["candidates"]]
    new_candidates = [{k:v for k,v in row.items() if k!="world_pin"} for row in new_readout["candidates"]]
    if old_candidates != new_candidates:
        raise AssertionError("Adding contextual word retention changed candidate locators")
    old_answers = _compose_all(old_readout, requests)
    new_answers = _compose_all(new_readout, requests)
    same_answers = all(old_answers[key]["answers"] == new_answers[key]["answers"] for key in old_answers)
    if not same_answers:
        raise AssertionError("Adding contextual word retention changed a frozen query answer")
    payload = {"requests": requests, "world_pin": manifest["world_pin"],
               "denied_paths": [str(HERE/name) for name in FIXTURE_HASHES]}
    worker_output = args.world / "anchor_worker.json"
    command = [sys.executable, "-m", "experiments.gliner_relation_v0.smoke", "--worker",
               "--backend", "relex", "--model", str(args.model), "--world", str(args.world),
               "--threads", str(args.threads), "--worker-output", str(worker_output)]
    tick = time.perf_counter()
    process = subprocess.run(command, input=json.dumps(payload), text=True, capture_output=True, timeout=180)
    restart_seconds = time.perf_counter()-tick
    if process.returncode:
        raise RuntimeError(f"Fresh-process word-anchor check failed: {process.stderr[-3000:]}")
    worker = json.loads(worker_output.read_text())
    if worker["readout"]["relations"] != new_readout["relations"]:
        raise AssertionError("Fresh-process relation output changed")
    if any(worker["replay_counters"].values()) or any(worker["file_counters"].values()):
        raise AssertionError("Fresh-process source/encoder guard was violated")
    if worker["readout"]["stats"]["word_rows_retained"] != manifest["build_stats"]["words"]:
        raise AssertionError("Fresh-process contextual word inventory is incomplete")
    for key in new_answers:
        if worker["arms"]["retained"][key]["answers"] != new_answers[key]["answers"]:
            raise AssertionError("Fresh-process query answer changed")
    code_files = ("anchor_check.py", "relex.py", "relex_runtime.py", "native.py", "smoke.py", "composition.py")
    receipt = {
        "format": "relex-context-anchor-qualification-v1", "status": "pass",
        "model_pin": relex_runtime.MODEL_PIN, "fixture_sha256": hashes,
        "source_code_sha256": {name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in code_files},
        "legacy_world_pin": old.world_pin, "anchor_world_pin": new.world_pin,
        "legacy_format": old.manifest["format"], "anchor_format": manifest["format"],
        "model_load_seconds": model_seconds, "build": manifest["build_stats"],
        "word_state_shape": list(new.arrays["word_states"].shape),
        "entity_prompt_state_shape": list(new.arrays["entity_prompt_states"].shape),
        "all_word_masks_true": bool(new.arrays["word_mask"].all()),
        "all_prompt_masks_true": bool(new.arrays["entity_prompt_mask"].all()),
        "compared_raw_logits": int(new_logits.size), "max_abs_logit_error": error,
        "identical_source_locators": True, "identical_relation_rows": True,
        "identical_queries": len(requests), "exact_answer_equality": same_answers,
        "fresh_process": worker["fresh_process"], "parent_pid": os.getpid(), "worker_pid": worker["pid"],
        "restart_wall_seconds": restart_seconds, "replay_counters": worker["replay_counters"],
        "file_counters": worker["file_counters"], "warm_native_stats": worker["readout"]["stats"],
        "claim": "Complete contextual word retention and unchanged native readout; the earlier failed task-quality gate is unchanged.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"status":receipt["status"],"retained_words":manifest["build_stats"]["words"],
                      "unchanged_queries":len(requests),"raw_logit_error":error,
                      "receipt":str(args.output)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--legacy", required=True, type=Path)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())
