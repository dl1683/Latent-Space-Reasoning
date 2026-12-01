"""Frozen CPU relation readout experiment, including a source-denied restart.

Run as a module. The worker receives only query IDs, seeds and relation paths;
gold answers and source prose remain in the scoring process.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import traceback

import numpy as np

from .composition import compose, identity_hash, witness_candidates

HERE = Path(__file__).resolve().parent
FIXTURE_HASHES = {
    "corpus.json": "96533605fb6924a914014422a28c3f677174ef376795b3b1cb4ed18bef15072d",
    "tasks.json": "d3a3cb54afefb1323d47f135d4b7ebcc2b9663f91f7369b8ab950a1cde6fd889",
}


def _backend(name):
    if name not in ("gliner2", "relex"):
        raise ValueError("Unknown native backend")
    prefix = "experiments.gliner_relation_v0."
    native = importlib.import_module(prefix + ("native" if name == "gliner2" else "relex"))
    runtime = importlib.import_module(prefix + ("runtime" if name == "gliner2" else "relex_runtime"))
    return native, runtime


def _environment(backend):
    packages = {}
    for name in ("numpy", "torch", "transformers", "gliner", "gliner2"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    files = ["smoke.py", "composition.py", "native.py", "runtime.py"]
    if backend == "relex":
        files += ["relex.py", "relex_runtime.py"]
    return {"python": sys.version, "platform": platform.platform(), "packages": packages,
            "adapter_sha256_before_execution": {
                name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in files}}


def _json(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                      default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x))


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(_json(value) + "\n", encoding="utf-8")
    temporary.replace(path)


def _rss():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def _compose_all(readout, requests, **kwargs):
    rows = {}
    for query in requests:
        start = time.perf_counter()
        value = compose(readout, query["seed"], query["path"], minimum_score=0.25, **kwargs)
        value["composition_seconds"] = time.perf_counter() - start
        rows[query["id"]] = value
    return rows


def _identities(result):
    return sorted(row["identity_sha256"] for row in result["answers"])


def _worker(args):
    payload = json.load(sys.stdin)
    denied = {str(Path(p).resolve()) for p in payload["denied_paths"]}
    file_counters = {"source_or_gold_open_attempts": 0}

    def audit(event, arguments):
        if event != "open" or not isinstance(arguments[0], (str, bytes, os.PathLike)):
            return
        path = str(Path(os.fsdecode(arguments[0])).resolve())
        if path in denied:
            file_counters["source_or_gold_open_attempts"] += 1
            raise PermissionError("The resident worker may not open source or gold fixtures")

    sys.addaudithook(audit)
    native, runtime = _backend(args.backend)
    started = time.perf_counter()
    model = runtime.load_model(args.model, threads=args.threads)
    model_seconds = time.perf_counter() - started
    started = time.perf_counter()
    world = native.ResidentRelations.load(model, args.world, expected_model_pin=runtime.MODEL_PIN,
                                          expected_world_pin=payload["world_pin"])
    load_seconds = time.perf_counter() - started
    requests = payload["requests"]
    if any(set(q) != {"id", "seed", "path"} for q in requests):
        raise ValueError("Worker requests must not contain answers, source text or gold witnesses")
    output = {"arms": {"retained": {}, "discrete": {}, "one_update": {}},
              "model_load_seconds": model_seconds, "world_load_seconds": load_seconds,
              "fresh_process": True, "pid": os.getpid(), "backend": args.backend,
              "source_and_gold_audit_guard": True, "head_calls": 0}
    first = None
    maximum_query_difference = 0.0
    for query in requests:
        readout = world.infer()
        output["head_calls"] += 1
        if first is None:
            first = readout
        else:
            a = np.asarray([r["logit"] for r in first["relations"]])
            b = np.asarray([r["logit"] for r in readout["relations"]])
            maximum_query_difference = max(maximum_query_difference,
                                           float(np.max(np.abs(a - b))) if a.size else 0.0)
        for arm, kwargs in (("retained", {}),
                            ("discrete", {"edge_threshold": 0.5, "binary_edges": True}),
                            ("one_update", {"max_updates": 1})):
            output["arms"][arm].update(_compose_all(readout, [query], **kwargs))
        output["arms"]["retained"][query["id"]]["native_stats"] = readout["stats"]
    output["readout"] = first
    output["per_query_max_abs_logit_difference"] = maximum_query_difference
    for intervention in ("zero_states", "swap_roles"):
        readout = world.infer(intervention=intervention)
        output["head_calls"] += 1
        output["arms"][intervention] = _compose_all(readout, requests)
        output[intervention + "_native_stats"] = readout["stats"]
        a = np.asarray([r["logit"] for r in first["relations"]])
        b = np.asarray([r["logit"] for r in readout["relations"]])
        output[intervention + "_max_abs_logit_difference"] = float(np.max(np.abs(a - b))) if a.size else 0.0
    restored = world.infer()
    output["head_calls"] += 1
    a = np.asarray([r["logit"] for r in first["relations"]])
    b = np.asarray([r["logit"] for r in restored["relations"]])
    output["restored_max_abs_logit_difference"] = float(np.max(np.abs(a - b))) if a.size else 0.0
    output["replay_counters"] = dict(world.counters)
    output["file_counters"] = file_counters
    output["warm_source_file_reads"] = 0
    output["warm_corpus_replays"] = 0
    output["text_fallbacks"] = 0
    output["peak_rss_bytes"] = _rss()
    _save(args.worker_output, output)


def _audit(candidate, manifest, sources):
    admitted = next(c for c in manifest["candidates"] if c["id"] == candidate["id"])
    if any(candidate.get(k) != v for k, v in admitted.items()):
        raise ValueError("Source audit candidate differs from its retained locator")
    text = sources[candidate["source_id"]]
    if hashlib.sha256(text.encode()).hexdigest() != candidate["source_sha256"]:
        raise ValueError("Source version mismatch during answer audit")
    surface = text[candidate["start"]:candidate["end"]]
    if identity_hash(surface) != candidate["identity_sha256"]:
        raise ValueError("Surface identity differs from the selected numeric identity")
    return {"candidate_id": candidate["id"], "source_id": candidate["source_id"],
            "start": candidate["start"], "end": candidate["end"], "text": surface,
            "source_sha256": candidate["source_sha256"]}


def _score(answers, tasks, readout, manifest, sources):
    cases = []
    audit_count, audit_seconds = 0, 0.0
    for query in tasks:
        result = answers[query["id"]]
        started = time.perf_counter()
        audits = [_audit(c, manifest, sources) for c in witness_candidates(readout, result)]
        audit_seconds += time.perf_counter() - started
        audit_count += len(audits)
        surfaces = {row["candidate_id"]: row["text"] for row in audits}
        predicted = [surfaces[row["candidate_id"]] for row in result["answers"]]
        expected = query["answers"]
        pred_ids, gold_ids = set(map(identity_hash, predicted)), set(map(identity_hash, expected))
        cases.append({"id": query["id"], "question": query["question"], "seed": query["seed"],
                      "path": query["path"], "primary": query["primary"],
                      "category": query["category"], "expected": expected, "predicted": predicted,
                      "correct": pred_ids == gold_ids,
                      "missing": [x for x in expected if identity_hash(x) not in pred_ids],
                      "extra": [x for x in predicted if identity_hash(x) not in gold_ids],
                      "numerical_result": result, "source_audits": audits})
    primary = [row for row in cases if row["primary"]]
    controls = [row for row in cases if not row["primary"]]
    families = {}
    for row in cases:
        family = " -> ".join(row["path"]) if row["primary"] else row["category"]
        item = families.setdefault(family, {"correct": 0, "total": 0})
        item["total"] += 1
        item["correct"] += int(row["correct"])
    return {"primary_correct": sum(row["correct"] for row in primary), "primary_total": len(primary),
            "control_correct": sum(row["correct"] for row in controls), "control_total": len(controls),
            "by_family": families, "cases": cases, "audit_slices": audit_count,
            "parent_audit_seconds": audit_seconds}


def _edge_diagnostics(readout, gold, manifest, sources):
    candidates = {c["id"]: c for c in readout["candidates"]}
    rows = []
    for target in gold:
        endpoints = {}
        strict = {}
        for role in ("head", "tail"):
            endpoints[role] = {c["id"] for c in candidates.values()
                               if c["source_id"] == target["source_id"]
                               and c["identity_sha256"] == identity_hash(target[role])}
            strict[role] = {identifier for identifier in endpoints[role]
                            if candidates[identifier]["start"] == target[role + "_start"]
                            and candidates[identifier]["end"] == target[role + "_end"]}
        matches = [r for r in readout["relations"] if r["relation"] == target["relation"]
                   and r["head_id"] in endpoints["head"] and r["tail_id"] in endpoints["tail"]]
        strict_matches = [r for r in matches if r["head_id"] in strict["head"]
                          and r["tail_id"] in strict["tail"]]
        rows.append({"gold": target, "head_in_pool": bool(endpoints["head"]),
                     "tail_in_pool": bool(endpoints["tail"]), "directed_pair_admitted": bool(matches),
                     "strict_locator_pair_admitted": bool(strict_matches),
                     "max_probability": max((r["score"] for r in matches), default=None),
                     "max_logit": max((r["logit"] for r in matches), default=None),
                     "recovered_at_0_5": any(r["score"] >= 0.5 for r in matches),
                     "strict_locator_recovered_at_0_5": any(r["score"] >= 0.5 for r in strict_matches),
                     "matching_native_rows": matches})
    def semantic(source, head, relation, tail):
        return source, identity_hash(head), relation, identity_hash(tail)
    gold_set = {semantic(x["source_id"], x["head"], x["relation"], x["tail"]) for x in gold}
    predicted = {}
    for row in readout["relations"]:
        if row["score"] < 0.5:
            continue
        h, t = candidates[row["head_id"]], candidates[row["tail_id"]]
        key = h["source_id"], h["identity_sha256"], row["relation"], t["identity_sha256"]
        if key not in predicted or predicted[key]["score"] < row["score"]:
            predicted[key] = {"source_id": h["source_id"], "head": _audit(h, manifest, sources)["text"],
                              "relation": row["relation"], "tail": _audit(t, manifest, sources)["text"],
                              "score": row["score"], "matches_gold": key in gold_set}
    pred_set = set(predicted)
    return {"gold_relations": len(gold),
            "head_pool_survival": sum(r["head_in_pool"] for r in rows),
            "tail_pool_survival": sum(r["tail_in_pool"] for r in rows),
            "pair_survival": sum(r["directed_pair_admitted"] for r in rows),
            "recovered_at_0_5": sum(r["recovered_at_0_5"] for r in rows),
            "strict_locator_recovered_at_0_5": sum(r["strict_locator_recovered_at_0_5"] for r in rows),
            "semantic_deduplicated_precision_recall_counts": {
                "true_positive": len(pred_set & gold_set), "false_positive": len(pred_set - gold_set),
                "false_negative": len(gold_set - pred_set)},
            "gold_diagnostics": rows, "predicted_semantic_triples_at_0_5": list(predicted.values())}


def _targeted(readout, tasks, scored):
    """Post-score dependence diagnostic; never selects or tunes benchmark answers."""
    requests = [{k: q[k] for k in ("id", "seed", "path")} for q in tasks]
    baseline = _compose_all(readout, requests)
    correct = {r["id"] for r in scored["cases"] if r["primary"] and r["correct"]}
    attempts = []
    for q in tasks:
        if q["id"] not in correct:
            continue
        original = baseline[q["id"]]
        for relation_id in dict.fromkeys(r for a in original["answers"] for r in a["relation_ids"]):
            removed = compose(readout, q["seed"], q["path"], minimum_score=0.25,
                              disabled_relation_ids=[relation_id])
            changed = _identities(removed) != _identities(original)
            attempts.append({"task_id": q["id"], "relation_id": relation_id,
                             "answer_identity_changed": changed})
            if not changed:
                continue
            all_removed = _compose_all(readout, requests, disabled_relation_ids=[relation_id])
            restored = compose(readout, q["seed"], q["path"], minimum_score=0.25)
            unrelated = next((r for r in readout["relations"] if r["relation"] not in q["path"]), None)
            other = compose(readout, q["seed"], q["path"], minimum_score=0.25,
                            disabled_relation_ids=[unrelated["id"]]) if unrelated else None
            return {"available": True, "selection": "first decisive row on an actually correct positive answer",
                    "task_id": q["id"], "disabled_relation_id": relation_id,
                    "before": original, "after": removed, "restored": restored,
                    "restore_exact": original["answers"] == restored["answers"],
                    "unrelated_disabled_relation_id": unrelated["id"] if unrelated else None,
                    "unrelated_result": other,
                    "unrelated_answer_unchanged": other is not None and other["answers"] == original["answers"],
                    "changed_task_ids": [identifier for identifier in baseline
                                         if _identities(baseline[identifier]) != _identities(all_removed[identifier])],
                    "attempts": attempts}
    return {"available": False, "correct_positive_tasks": len(correct), "attempts": attempts,
            "reason": "No correct positive answer with a decisive individual winning relation row was found."}


def run(args):
    if args.output.exists():
        raise FileExistsError("Preserve the existing receipt; select a new output path for another run")
    started = time.perf_counter()
    report = {"format": "gliner-relation-cpu-smoke-v1", "status": "started", "backend": args.backend,
              "fixture_sha256": {}, "parent_pid": os.getpid(), "threads": args.threads,
              "quality_contract": "13 answerable; >=10 correct; zero paired regressions; 3 controls separate",
              "claims": "Fixed-schema pretrained relation readout and supplied numerical composition only."}
    try:
        native, runtime = _backend(args.backend)
        report["model_pin"] = runtime.MODEL_PIN
        report["environment"] = _environment(args.backend)
        fixture = {}
        for name, expected in FIXTURE_HASHES.items():
            raw = (HERE / name).read_bytes()
            actual = hashlib.sha256(raw).hexdigest()
            report["fixture_sha256"][name] = actual
            if actual != expected:
                raise ValueError(f"Frozen fixture changed: {name}")
            fixture[name] = json.loads(raw)
        docs = fixture["corpus.json"]["documents"]
        contract = fixture["tasks.json"]
        tasks, relations = contract["tasks"], contract["relations"]
        sources = {d["source_id"]: d["text"] for d in docs}
        requests = [{k: q[k] for k in ("id", "seed", "path")} for q in tasks]
        tick = time.perf_counter()
        model = runtime.load_model(args.model, threads=args.threads)
        report["model_load_seconds"] = time.perf_counter() - tick
        manifest = native.build_world(model, docs, relations, args.world, runtime.MODEL_PIN)
        report["world_pin"], report["build"] = manifest["world_pin"], manifest["build_stats"]
        report["manifest_bytes"] = (args.world / "manifest.json").stat().st_size
        tick = time.perf_counter()
        cold = native.cold_reference(model, docs, relations, threshold=0.5)
        report["cold_reference_seconds"] = time.perf_counter() - tick
        cold["world_pin"], cold["model_pin"] = manifest["world_pin"], runtime.MODEL_PIN
        for candidate in cold["candidates"]:
            candidate["world_pin"] = manifest["world_pin"]
        cold_answers = _compose_all(cold, requests)
        report["arms"] = {"full_text_native": _score(cold_answers, tasks, cold, manifest, sources)}
        report["cold_native_stats"] = cold["stats"]
        report["ordinary_public_native_decoded"] = cold["native_decoded"]
        report["edge_diagnostics"] = _edge_diagnostics(cold, contract["gold_source_relations"], manifest, sources)
        report["status"] = "cold_scored_restart_pending"
        _save(args.output, report)
        print(json.dumps({"phase": "cold_quality", "correct": report["arms"]["full_text_native"]["primary_correct"],
                          "total": 13, "controls": report["arms"]["full_text_native"]["control_correct"],
                          "edges_at_0_5": report["edge_diagnostics"]["recovered_at_0_5"]}), flush=True)
        del model
        gc.collect()
        payload = {"requests": requests, "world_pin": manifest["world_pin"],
                   "denied_paths": [str(HERE / name) for name in FIXTURE_HASHES]}
        worker_output = args.world / "worker.json"
        tick = time.perf_counter()
        command = [sys.executable, "-m", "experiments.gliner_relation_v0.smoke", "--worker",
                   "--backend", args.backend,
                   "--model", str(args.model), "--world", str(args.world),
                   "--threads", str(args.threads), "--worker-output", str(worker_output)]
        process = subprocess.run(command, input=json.dumps(payload), text=True, capture_output=True, timeout=300)
        report["restart_wall_seconds"] = time.perf_counter() - tick
        report["worker_stdout"], report["worker_stderr"] = process.stdout[-8000:], process.stderr[-8000:]
        if process.returncode:
            raise RuntimeError(f"Restart worker failed ({process.returncode}): {process.stderr[-2000:]}")
        worker = json.loads(worker_output.read_text())
        warm = worker.pop("readout")
        arms = worker.pop("arms")
        report["worker"] = worker
        for name, values in arms.items():
            report["arms"][name] = _score(values, tasks, warm, manifest, sources)
        cold_by_id = {r["id"]: r for r in cold["relations"]}
        warm_by_id = {r["id"]: r for r in warm["relations"]}
        same_rows = cold_by_id.keys() == warm_by_id.keys()
        max_error = max((abs(cold_by_id[k]["logit"] - warm_by_id[k]["logit"])
                         for k in cold_by_id.keys() & warm_by_id.keys()), default=0.0)
        same_candidates = {c["id"] for c in cold["candidates"]} == {c["id"] for c in warm["candidates"]}
        regressions = [a["id"] for a, b in zip(report["arms"]["full_text_native"]["cases"],
                                              report["arms"]["retained"]["cases"])
                       if a["correct"] and not b["correct"]]
        # Numerical tolerance belongs to the score comparison; answer equality
        # concerns the complete selected identity/occurrence set, not bitwise
        # equality of floating-point probabilities or output ranking.
        def answer_set(result):
            return {(r["identity_sha256"], r["candidate_id"]) for r in result["answers"]}
        exact_answers = all(answer_set(cold_answers[q["id"]]) == answer_set(arms["retained"][q["id"]])
                            for q in tasks)
        report["mechanical"] = {"same_candidate_ids": same_candidates, "same_relation_ids": same_rows,
                                "cold_warm_max_abs_logit_error": max_error,
                                "all_16_complete_numerical_answer_sets_equal": exact_answers,
                                "independent_ordinary_native_max_abs_error": cold["stats"]["independent_native_max_abs_error"]}
        mechanical_pass = (same_rows and same_candidates and max_error <= 1e-5 and exact_answers
                           and cold["stats"]["independent_native_max_abs_error"] <= 1e-5
                           and not any(worker["replay_counters"].values())
                           and not any(worker["file_counters"].values()))
        primary = report["arms"]["retained"]["primary_correct"]
        baseline = report["arms"]["full_text_native"]["primary_correct"]
        report["gate"] = {"mechanical_pass": mechanical_pass, "full_text_primary": baseline,
                          "retained_primary": primary, "primary_denominator": 13,
                          "competence_floor": 10, "paired_regressions": regressions,
                          "quality_pass": baseline >= 10 and primary >= max(10, baseline) and not regressions}
        report["targeted_intervention"] = _targeted(warm, tasks, report["arms"]["retained"])
        report["status"] = "complete"
        report["elapsed_seconds"] = time.perf_counter() - started
        report["parent_peak_rss_bytes"] = _rss()
        report["cost_notes"] = {
            "cold_reference_encoder_calls": 2,
            "cold_reference_encoder_calls_explanation": "One untruncated instrumented reference plus one ordinary public extraction for independent parity.",
            "world_build_encoder_calls": 1, "warm_query_encoder_calls": 0,
            "parent_fixture_file_opens": 2, "warm_worker_source_or_gold_file_reads": 0,
            "audits": "Exact source slices verified in the parent only after each numeric answer selection; source prose was already loaded for ingestion.",
            "cold_batch_scope": "One cold relation inventory reused for all 16 structured paths. This is not a measured per-query replay baseline or a search harness."}
        _save(args.output, report)
        print(json.dumps({"phase": "complete", "gate": report["gate"], "output": str(args.output)}), flush=True)
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(),
                      elapsed_seconds=time.perf_counter() - started, parent_peak_rss_bytes=_rss())
        _save(args.output, report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=("gliner2", "relex"), default="gliner2")
    parser.add_argument("--world", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        args.output = HERE / "results" / f"cpu_{args.backend}.json"
    if args.worker:
        if args.worker_output is None:
            parser.error("--worker-output is required in worker mode")
        _worker(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
