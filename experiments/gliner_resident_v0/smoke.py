"""Reproduce the frozen real-document CPU/restart check, without training."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from .native import ResidentWorld, build_world, candidate_signature, cold_reference
from .runtime import MODEL_PIN, load_model

HERE = Path(__file__).resolve().parent
CORPUS_SHA = "32825ee9d420bc0ef424e92fbeac926586194bd64b777cdb568b47454aeeb9be"
TASK_SHA = "51fb4873962c6a97793d3e4869dcd2677f4f89f848a3dda70fc6e12d14f23e6a"


def read_frozen(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Frozen input changed: {path}")
    return json.loads(data)


def quality(predictions, expected):
    actual, gold = set(candidate_signature(predictions)), set(candidate_signature(expected))
    tp, fp, fn = len(actual & gold), len(actual - gold), len(gold - actual)
    return {"tp": tp, "fp": fp, "fn": fn, "gold_count": len(gold),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "missed": sorted(gold - actual), "extra": sorted(actual - gold)}


def warm_worker(args):
    request = json.load(sys.stdin)
    source_attempts = []

    def deny_fixtures(event, values):
        if event == "open" and values and isinstance(values[0], (str, bytes, os.PathLike)):
            name = Path(os.fsdecode(values[0])).name
            if name in {"corpus.json", "tasks.json"}:
                source_attempts.append(name)
                raise PermissionError("Warm worker cannot open source/task fixtures")

    sys.addaudithook(deny_fixtures)
    started = time.perf_counter()
    model = load_model(args.model, args.threads)
    load_seconds = time.perf_counter() - started
    world = ResidentWorld.load(model, args.world, request["world_pin"], MODEL_PIN)
    rows, arrays = [], {}
    for schema in request["schemas"]:
        result = world.query(schema["labels"], request["threshold"])
        result["id"] = schema["id"]
        arrays[schema["id"]] = world.last_logits.copy()
        rows.append(result)
    original = world.bank
    world.bank = replace(original, vectors=np.zeros_like(original.vectors))
    off = []
    for schema in request["schemas"]:
        row = world.query(schema["labels"], request["threshold"])
        row["id"] = schema["id"]
        off.append(row)
    world.bank = original
    restored = world.query(request["schemas"][0]["labels"], request["threshold"])
    np.savez(args.output / "warm_logits.npz", **arrays)
    payload = {"queries": rows, "memory_off": off,
               "restored_signature_equal": candidate_signature(restored["candidates"]) == candidate_signature(rows[0]["candidates"]),
               "source_fixture_open_attempts": source_attempts,
               "model_load_seconds": load_seconds, "pid": os.getpid()}
    (args.output / "warm.json").write_text(json.dumps(payload, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--warm-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.warm_worker:
        warm_worker(args)
        return
    corpus = read_frozen(HERE / "corpus.json", CORPUS_SHA)
    tasks = read_frozen(HERE / "tasks.json", TASK_SHA)
    for doc in corpus["documents"]:
        if hashlib.sha256(doc["text"].encode()).hexdigest() != doc["sha256"]:
            raise ValueError("Source text hash changed")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    model = load_model(args.model, args.threads)
    load_seconds = time.perf_counter() - started
    manifest = build_world(model, corpus["documents"], args.world, MODEL_PIN)
    cold = {}
    for schema in tasks["schemas"]:
        began = time.perf_counter()
        reference = cold_reference(model, corpus["documents"], schema["labels"], tasks["threshold"])
        reference["stats"]["reference_total_seconds"] = time.perf_counter() - began
        cold[schema["id"]] = reference
    request = {"world_pin": manifest["world_pin"], "threshold": tasks["threshold"],
               "schemas": [{"id": x["id"], "labels": x["labels"]} for x in tasks["schemas"]]}
    command = [sys.executable, "-m", "experiments.gliner_resident_v0.smoke", "--warm-worker",
               "--model", str(args.model.resolve()), "--world", str(args.world.resolve()),
               "--output", str(args.output.resolve()), "--threads", str(args.threads)]
    child = subprocess.run(command, input=json.dumps(request), text=True, capture_output=True,
                           env={**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
    (args.output / "worker.stderr.txt").write_text(child.stderr)
    if child.returncode:
        raise RuntimeError(f"Fresh warm worker failed:\n{child.stderr}")
    warm = json.loads((args.output / "warm.json").read_text())
    logits = np.load(args.output / "warm_logits.npz", allow_pickle=False)
    audit = ResidentWorld.load(model, args.world, manifest["world_pin"], MODEL_PIN)
    rows = []
    all_qualities, all_off, audit_count = [], [], 0
    audit_seconds = 0.0
    for schema, result, off in zip(tasks["schemas"], warm["queries"], warm["memory_off"]):
        reference = cold[schema["id"]]
        err = float(np.max(np.abs(reference["logits"] - logits[schema["id"]])))
        same = candidate_signature(reference["candidates"]) == candidate_signature(result["candidates"])
        q = quality(result["candidates"], schema["expected"])
        qo = quality(off["candidates"], schema["expected"])
        surfaces = []
        for candidate in result["candidates"]:
            began = time.perf_counter()
            text = audit.read_exact(candidate, corpus["documents"])
            audit_seconds += time.perf_counter() - began
            audit_count += 1
            surfaces.append({**candidate, "text": text})
        if "permutation_of" not in schema:
            all_qualities.append(q)
            all_off.append(qo)
        rows.append({"id": schema["id"], "labels": schema["labels"],
                     "is_permutation_control": "permutation_of" in schema,
                     "max_logit_abs_error": err, "decoded_equal": same,
                     "quality": q, "memory_off_quality": qo,
                     "cold_stats": reference["stats"], "warm_stats": result["stats"],
                     "audited_predictions": surfaces})
    # Exact source read is a separate operation; changed/missing source evidence refuses.
    candidate = next(c for q in warm["queries"] for c in q["candidates"])
    changed = {doc["source_id"]: doc["text"] + " changed" for doc in corpus["documents"]}
    refusals = {}
    for name, sources in (("edited_source", changed), ("missing_source", {})):
        try:
            audit.read_exact(candidate, sources)
        except ValueError:
            refusals[name] = True
        else:
            refusals[name] = False
    base = warm["queries"][1]
    permutation = warm["queries"][2]
    order = [permutation["labels"].index(label) for label in base["labels"]]
    permutation_error = float(np.max(np.abs(logits[base["id"]] - logits[permutation["id"]][:, order])))
    source_hits = {x[0] for row in rows for x in set(candidate_signature(row["audited_predictions"])) &
                   set(candidate_signature(next(s for s in tasks["schemas"] if s["id"] == row["id"])["expected"]))}
    passed = (all(x["max_logit_abs_error"] <= 1e-5 and x["decoded_equal"] for x in rows)
              and not warm["source_fixture_open_attempts"] and all(refusals.values())
              and warm["restored_signature_equal"] and permutation_error <= 1e-5
              and len(source_hits) == len(corpus["documents"])
              and all(x["warm_stats"]["warm_text_encoder_calls"] == 0 for x in rows))
    report = {"scope": "CPU resident typed-span component on a frozen public development fixture",
              "passed": passed, "model_pin": MODEL_PIN, "world_pin": manifest["world_pin"],
              "input_hashes": {"corpus": CORPUS_SHA, "tasks": TASK_SHA},
              "distinct_gold_count": sum(x["gold_count"] for x in all_qualities),
              "quality_total": {k: sum(x[k] for x in all_qualities) for k in ("tp", "fp", "fn")},
              "memory_off_total": {k: sum(x[k] for x in all_off) for k in ("tp", "fp", "fn")},
              "build": manifest["build_stats"], "model_load_seconds": load_seconds,
              "warm_model_load_seconds": warm["model_load_seconds"],
              "fresh_process": os.getpid() != warm["pid"],
              "source_fixture_open_attempts": warm["source_fixture_open_attempts"],
              "permutation_max_abs_error": permutation_error,
              "memory_restore_equal": warm["restored_signature_equal"],
              "audit": {"verified_predictions_including_permutation": audit_count,
                        "seconds": audit_seconds, "refusals": refusals},
              "runtime": {"python": platform.python_version(), "threads": args.threads,
                          **{name: importlib.metadata.version(name) for name in ("torch", "gliner", "transformers", "numpy", "tokenizers")}},
              "schemas": rows,
              "limitations": ["Manually annotated public development fixture, not independent held evaluation.",
                              "Typed spans only; no relation binding, latent iterations or maintenance claim.",
                              "Full model is loaded for label reading; no edge-efficiency claim.",
                              "Source text is reopened only after numerical candidate selection for audit."]}
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("passed", "distinct_gold_count", "quality_total", "memory_off_total", "fresh_process")}))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
