"""Freeze and run the CPU-only, zero-SGD atlas co-evolution SMOKE."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace, fields
from hashlib import sha256
import os
from pathlib import Path
import sys
from threading import Event, Thread
import time

for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "4"

import numpy as np
import psutil

from .model import (State, contextual_inputs, encode, fit_wsp, neighbors, score,
                    search_terms, terms_for_spans)

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
sys.path.insert(0, str(LANE / "reader"))

import smoke
import reader
import score_round2 as evaluation
from astra.tools.cpu_lock import release_cpu_lock, try_acquire_cpu_lock

FIT = "loong_paper"
PROTOCOL = HERE / "PROTOCOL.md"
FREEZE = HERE / "FREEZE.json"
DATA = smoke.DATA / "coevolve"
PRIMARY = "local_wsp"
ARM_NAMES = (*evaluation.FLAT, "plain_adjacency", "wrong_binding", PRIMARY)
PEAK = 6_000_000_000


def inputs():
    closure = [PROTOCOL, HERE / "__init__.py", HERE / "model.py", Path(__file__), smoke.SMOKE,
               Path(smoke.__file__), Path(reader.__file__), Path(evaluation.__file__),
               LANE / "bench/schema.py", LANE / "bench/lexical.py", smoke.SPACE / "score.py",
               LANE / "atlas/learn/wsp.py", *evaluation.LABEL_FILES.values()]
    closure += list((reader.LAYA / "tokenizer").glob("*.json"))
    for name in (FIT, *smoke.PANELS):
        closure += [smoke.D2 / f"{name}.json", smoke.D2_V3 / f"{name}.json",
                    smoke.D2_V3 / f"pointer-nomic-{name}.json", *smoke.vector_paths(name)]
        if name != FIT:
            closure.append(smoke.RUN / f"{name}.npz")
    return closure


def family_audit(fit, tests):
    def signatures(panel):
        sources = {value["version"] for value in panel["sources"].values()}
        origins = {value["origin_sha256"] for value in panel["sources"].values()}
        prompts = {tuple(task["question"].lower().split()) for task in panel["tasks"]}
        snippets = {tuple(u["text"].lower().split()) for u in panel["units"]}
        return sources, origins, prompts, {s for s in snippets if len(s) >= 8}

    def shingles(snippets):
        return {snippet[i:i + 12] for snippet in snippets for i in range(len(snippet) - 11)}

    fit_signatures = signatures(fit)
    fit_shingles = shingles(fit_signatures[-1])
    audit = {}
    for name, test in tests.items():
        test_signatures = signatures(test)
        overlap = [len(x & y) for x, y in zip(fit_signatures, test_signatures, strict=True)]
        near = len(fit_shingles & shingles(test_signatures[-1]))
        audit[name] = dict(exact_versions=overlap[0], exact_origins=overlap[1],
                           exact_prompts=overlap[2], exact_snippets=overlap[3], exact_12grams=near)
        if any(overlap) or near:
            raise ValueError(f"Fit/evaluation source overlap: {name}: {audit[name]}")
    return audit


def occurrence_metadata(panel, keys):
    documents = np.array([row["document_id"] for row in panel["units"]])
    starts = np.array([row["start_byte"] for row in panel["units"]])
    return documents, neighbors(documents, starts, keys)


def wrong_binding(rows, documents, keys):
    """Move whole latent rows by a deterministic cross-document rotation."""
    stable = np.lexsort((keys, documents))
    _, counts = np.unique(documents, return_counts=True)
    shift = int(max(counts))
    if 2 * shift > len(rows):
        raise ValueError("A majority document prevents a cross-document derangement")
    source = np.roll(stable, shift)
    if np.any(documents[stable] == documents[source]):
        raise ValueError("Invalid cross-document derangement")
    result = np.empty_like(rows)
    result[stable] = rows[source]
    return result


def aggregate(results):
    pooled = {}
    for arm in ARM_NAMES:
        rows = [row for world in results.values() for row in world[arm]["per_task"]]
        pooled[arm] = evaluation.summarize(rows)
    return pooled


def run(freeze_hash):
    began = time.monotonic()
    process = psutil.Process()
    if os.name == "nt":
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    while not try_acquire_cpu_lock("atlas-coevolve-wsp", allow_gpu_overlap=True,
                                   reap_stale=False, timeout=5):
        print("Waiting for the shared CPU lock", flush=True)
        time.sleep(15)
    stop = Event()

    def guard():
        while not stop.wait(0.5):
            if psutil.virtual_memory().used >= 57_500_000_000 or process.memory_info().rss >= PEAK:
                print("Co-evolution RAM guard aborted this process", flush=True)
                os._exit(75)

    try:
        used = psutil.virtual_memory().used
        if used + PEAK > 50_000_000_000:
            raise RuntimeError(f"RAM admission rejected: {used:,} used plus {PEAK:,} declared bytes")
        Thread(target=guard, daemon=True).start()
        result_path = DATA / f"smoke-{freeze_hash}.json"
        weight_path = DATA / f"wsp-{freeze_hash}.npz"
        if result_path.exists() or weight_path.exists():
            raise FileExistsError(f"An output for {freeze_hash} already exists")
        smoke.verify_freeze(FREEZE, freeze_hash)
        fit_panel, fit_vectors, _ = smoke.input_panel(FIT)
        raw_tests = {name: smoke.read_json(smoke.D2 / f"{name}.json") for name in smoke.PANELS}
        audit = family_audit(fit_panel, raw_tests)
        fit_keys = evaluation.unit_keys(fit_panel)
        fit_docs, fit_adjacent = occurrence_metadata(fit_panel, fit_keys)
        fit_registry = terms_for_spans(row["text"] for row in fit_panel["units"])
        fit_start = time.monotonic()
        weights, contrasts = fit_wsp(fit_vectors, fit_docs, fit_adjacent, fit_keys, fit_registry)
        fit_seconds = time.monotonic() - fit_start
        print(f"Fitted {len(fit_vectors)} source occurrences and {contrasts} masked contrasts", flush=True)
        result = {}
        tokenizer = reader.load_tokenizer()
        for name in smoke.PANELS:
            panel, vectors, queries, _, _, entries, keys = evaluation.load_panel(name)
            documents, adjacent = occurrence_metadata(panel, keys)
            map_started = time.monotonic()
            context = contextual_inputs(vectors, adjacent)
            state = State(vectors, encode(context, weights), keys)
            registry = terms_for_spans(row["text"] for row in panel["units"])
            state_seconds = time.monotonic() - map_started
            plain = replace(state, related=context / np.maximum(
                np.linalg.norm(context, axis=1, keepdims=True), 1e-8))
            wrong = replace(state, related=wrong_binding(state.related, documents, keys))
            evaluator = evaluation.EvidenceEvaluator(panel, tokenizer)
            by_arm = defaultdict(list)
            lex_scores = smoke.lexical_scores(panel, entries)
            mapping = []
            for entry, bm25 in zip(entries, lex_scores, strict=True):
                q = queries[entry["index"]]
                dense = vectors @ q
                orders = evaluation.flat_orders(dense, bm25, keys)
                then = time.monotonic()
                order = evaluation.stable_rank(score(q, state, weights), keys)
                terms = search_terms(q, state, weights, registry, order[:6])
                map_ms = (time.monotonic() - then) * 1000
                region = [panel["units"][i]["id"] for i in order[:6]]
                ordinary = set(orders["flat_dense"][:100])
                additions = set(order[:100]) - ordinary
                mapping.append(dict(id=entry["id"], regions=region, terms=terms,
                                    authority="uncertain, verify", local_map_ms=map_ms,
                                    changed_admissions_at_100=len(additions)))
                orders[PRIMARY] = order
                orders["plain_adjacency"] = evaluation.stable_rank(score(q, plain, weights), keys)
                orders["wrong_binding"] = evaluation.stable_rank(score(q, wrong, weights), keys)
                for arm, ranks in orders.items():
                    by_arm[arm].append(evaluator.rank_cases(ranks, entry))
            result[name] = {arm: dict(summary=evaluation.summarize(rows), per_task=rows)
                            for arm, rows in by_arm.items()}
            result[name]["maps"] = mapping
            result[name]["state_build_s"] = state_seconds
            result[name]["numeric_state_bytes"] = state.units.nbytes + state.related.nbytes
            print(name, {a: result[name][a]["summary"]["100"]["complete"] for a in ARM_NAMES},
                  flush=True)
        pooled = aggregate(result)
        wp = pooled[PRIMARY]["100"]
        gates = dict(
            complete=wp["complete"] > max(pooled[a]["100"]["complete"] for a in evaluation.FLAT),
            zero_overlap=wp["zero_overlap"] >= max(pooled[a]["100"]["zero_overlap"] for a in evaluation.FLAT),
            authority=result["icici_rehearsal"][PRIMARY]["summary"]["100"]["authority"] >= max(
                result["icici_rehearsal"][a]["summary"]["100"]["authority"] for a in evaluation.FLAT),
        )
        smoke.verify_freeze(FREEZE, freeze_hash)
        DATA.mkdir(parents=True, exist_ok=True)
        with weight_path.open("xb") as stream:
            np.savez(stream, **{field.name: getattr(weights, field.name) for field in fields(weights)})
        receipt = dict(freeze_sha256=freeze_hash, passed=all(gates.values()), gates=gates,
                       fit_panel=FIT, fit_sources=len(fit_panel["sources"]), fit_occurrences=len(fit_vectors),
                       fit_contrasts=contrasts, fit_seconds=fit_seconds, wall_seconds=time.monotonic() - began,
                       process_peak_wss_bytes=getattr(process.memory_info(), "peak_wset", None),
                       gpu_overlap_allowed=True, time_is_descriptive=True,
                       ram_admit_bytes=used, training_tokens=0, optimizer_updates=0, gpu_seconds=0,
                       weights_path=str(weight_path), weights_sha256=smoke.digest(weight_path),
                       source_audit=audit, pooled=pooled, by_corpus=result)
        smoke.write_json(result_path, receipt)
        print(result_path, smoke.digest(result_path), gates, flush=True)
    finally:
        stop.set()
        release_cpu_lock()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "run"))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if args.stage == "freeze":
        smoke.write_freeze(FREEZE, inputs(), stage="offline SMOKE", fit=FIT,
                           evaluation=list(smoke.PANELS), arms=list(ARM_NAMES),
                           budgets=list(smoke.BUDGETS), equal_tokens=evaluation.TOKEN_CAP,
                           threads=4, declared_peak_bytes=PEAK)
    elif not args.sha256:
        parser.error("run requires the pre-recorded freeze SHA-256")
    else:
        run(args.sha256)


if __name__ == "__main__":
    main()
