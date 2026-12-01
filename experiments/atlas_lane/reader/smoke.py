"""Prepare frozen Atlas Reader SMOKE and score matched zero-SGD controls."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
SUTRA = Path("C:/Users/devan/Projects/AI Moonshots/moonshot-sutra")
DATA = Path("C:/Users/devan/lsr_atlas_data")
D2_V3 = DATA / "probes/space/d2-v3"
D2 = DATA / "probes/space/d2-v4"
RUN = DATA / "reader/smoke-d2-v4"
PANELS = ("dolphin_alex", "musique_eval80", "icici_rehearsal")
BUDGETS = (20, 50, 100, 250, 500)
GATE_U = 100
CONTROL_ROWS = ("flat_dense", "bm25", "dense_bm25_union", "dense_bm25_rrf")
SMOKE = HERE / "SMOKE_D2_V4.json"
FREEZE = HERE / "FREEZE_D2_V4.json"
S0_RESULT = HERE / "s0_d2_v4_results.json"
S1_RESULT = HERE / "s1_d2_v4_results.json"
BENCH = HERE.parent / "bench"
SPACE = HERE.parent / "probes/space"
PANEL_FREEZE = D2 / "FREEZE.json"

sys.path[:0] = [str(path) for path in (BENCH, SPACE, SUTRA)]
from lexical import words, zero_overlap
from schema import checked
from score import bm25

sys.path.insert(0, str(HERE.parents[2]))
from experiments.memory.verified_source_tool import SourceSpan, VerifiedSourceTool


def digest(path):
    with checked(Path(path)).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(checked(Path(path)).read_text(encoding="utf-8-sig"))


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def identity(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def check_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def verify_freeze(path, expected):
    check_hash(path, expected)
    freeze = read_json(path)
    for name, value in freeze["sha256"].items():
        check_hash(HERE / name, value)
    return freeze


def write_freeze(path, files, **fields):
    hashes = {}
    for file in files:
        file = Path(file).resolve()
        key = file.relative_to(HERE).as_posix() if file.is_relative_to(HERE) else file.as_posix()
        hashes[key] = digest(file)
    write_json(path, dict(fields, sha256=hashes))
    print(path.name, digest(path), flush=True)


def vector_paths(name):
    root = Path(read_json(D2_V3 / f"pointer-nomic-{name}.json")["path"])
    checked(root, DATA / "enc" / name / "nomic")
    return root / "meta.json", root / "doc-mean.npy", root / "query-mean.npy"


def normalized(array):
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid vector norm")
    return array / norms


def input_panel(name):
    path = D2 / (name + ".json")
    panel = read_json(path)
    meta_path, docs_path, queries_path = vector_paths(name)
    meta = read_json(meta_path)
    previous = read_json(D2_V3 / (name + ".json"))
    text = [row["text"] for row in previous["units"]]
    questions = [row["question"] for row in previous["tasks"]]
    if [identity(text), identity(questions)] != meta["input_ids"]:
        raise ValueError(f"{name}: cache order/content differs from D2 panel")
    for file in (docs_path, queries_path):
        check_hash(file, meta["vector_sha256"][file.name])
    vectors = np.load(docs_path, allow_pickle=False).astype(np.float32)
    queries = np.load(queries_path, allow_pickle=False).astype(np.float32)
    if vectors.shape != (len(text), 768) or queries.shape != (len(questions), 768):
        raise ValueError(f"{name}: cache dimensions differ from D2 panel")
    # Exact ID and text join: ICICI v4 is explicitly permuted, and row count alone is insufficient.
    old_units = {row["id"]: (i, row["text"]) for i, row in enumerate(previous["units"])}
    old_tasks = {row["id"]: (i, row["question"]) for i, row in enumerate(previous["tasks"])}
    def remap(rows, old, field):
        if len(old) != len(rows) or {row["id"] for row in rows} != old.keys():
            raise ValueError(f"{name}: cache ID set drift")
        if any(old[row["id"]][1] != row[field] for row in rows):
            raise ValueError(f"{name}: cache content drift")
        return [old[row["id"]][0] for row in rows]
    return (panel, normalized(vectors[remap(panel["units"], old_units, "text")]),
            normalized(queries[remap(panel["tasks"], old_tasks, "question")]))


def choose_tasks(name, panel):
    fit = set(panel["notes"].get("fit", ()))
    eligible = ((i, task) for i, task in enumerate(panel["tasks"]) if task["id"] not in fit)
    return sorted(eligible, key=lambda pair: (
        name == "icici_rehearsal" and pair[1]["id"] not in {"21", "23", "24", "26", "27", "30"},
        sha256(f"atlas-reader-smoke-v1:{name}:{pair[1]['id']}".encode()).digest()))[:24]


def build_one(name):
    from sklearn.cluster import MiniBatchKMeans

    start = time.monotonic()
    panel, vectors, _ = input_panel(name)
    requested = math.ceil(len(vectors) / 16)
    model = MiniBatchKMeans(n_clusters=requested, random_state=371, n_init=1,
                            batch_size=1024, max_iter=5, max_no_improvement=None,
                            reassignment_ratio=0)
    _, assignments = np.unique(model.fit_predict(vectors), return_inverse=True)
    count = int(assignments.max()) + 1
    sizes = np.bincount(assignments)
    sums = np.zeros((count, vectors.shape[1]), dtype=np.float32)
    np.add.at(sums, assignments, vectors)
    means = sums / sizes[:, None].astype(np.float32)
    unit_index = {unit["id"]: i for i, unit in enumerate(panel["units"])}
    source_index = defaultdict(list)
    for i, unit in enumerate(panel["units"]):
        source_index[unit["document_id"]].append(i)
    unit_words = [words(row["text"]) for row in panel["units"]]
    tasks = []
    for index, task in choose_tasks(name, panel):
        query_words = words(task["question"])
        groups = defaultdict(list)
        for evidence in task["groups"]:
            source = [i for doc in evidence["docs"] for i in source_index[doc]]
            local = [unit_index[uid] for uid in evidence["units"]]
            if not source or not set(local) <= set(source):
                raise ValueError(f"{name}/{task['id']}: inconsistent source label")
            groups["source"].append(source)
            groups["localized"].append(local)
            if zero_overlap(query_words, (unit_words[i] for i in local)):
                groups["zero_overlap"].append(local)
            if evidence.get("authority"):
                groups["authority"].append(local)
        tasks.append(dict(index=index, id=task["id"], question_sha256=identity(task["question"]),
                          groups=dict(groups)))
    if len(tasks) != 24:
        raise ValueError(f"{name}: incomplete SMOKE task count")
    with (RUN / (name + ".npz")).open("xb") as stream:
        np.savez(stream, means=means, assignments=assignments.astype(np.int32))
    elapsed = time.monotonic() - start
    print(name, len(vectors), count, round(elapsed, 2), flush=True)
    return dict(id=panel["id"], units=len(vectors), source_objects=len(source_index),
                requested_regions=requested, regions=count, region_size_min=int(sizes.min()),
                region_size_median=float(np.median(sizes)), region_size_max=int(sizes.max()),
                tasks=tasks, build_wall_s=elapsed)


def prepare():
    from importlib.metadata import version

    RUN.mkdir(parents=True, exist_ok=True)
    manifest = {name: build_one(name) for name in PANELS}
    write_json(SMOKE, manifest)
    paths = [HERE / "smoke.py", HERE / "PROTOCOL_D2_V4.md", SMOKE, PANEL_FREEZE,
             HERE / "ASSERTION_AUDIT.md", BENCH / "loaders.py", BENCH / "schema.py",
             BENCH / "lexical.py", SPACE / "build_panels.py", SPACE / "score.py",
             HERE.parents[2] / "experiments/memory/verified_source_tool.py"]
    for name in PANELS:
        paths.extend((D2 / (name + ".json"), D2_V3 / (name + ".json"),
                      D2_V3 / f"pointer-nomic-{name}.json", *vector_paths(name),
                      RUN / (name + ".npz")))
    write_freeze(FREEZE, paths, stage="SMOKE/S1", seed=371, budgets=BUDGETS,
                 gate_u=GATE_U, libraries={name: version(name) for name in ("numpy", "scikit-learn")})


def whiten(vectors, queries, means):
    center = vectors.mean(axis=0, dtype=np.float64)
    residual = vectors.astype(np.float64) - center
    eigenvalues, basis = np.linalg.eigh(residual.T @ residual / len(residual))
    ridge = 0.1 * eigenvalues.mean()
    transform = basis * (1 / np.sqrt(np.maximum(eigenvalues, 0) + ridge))
    return normalized((queries - center) @ transform), normalized((means - center) @ transform)


def source_tool(panel, root=D2 / "sources"):
    return VerifiedSourceTool(root, {key: row["version"] for key, row in panel["sources"].items()})


def open_unit(tool, unit):
    pointer = SourceSpan(unit["document_id"], unit["version"], unit["start_byte"],
                         unit["end_byte"], unit["span_sha256"], unit["start"], unit["end"])
    receipt = tool.verify(pointer)
    if receipt["status"] != "VERIFIED_SOURCE_BYTES":
        raise ValueError(f"{unit['id']}: {receipt['status']}")
    return receipt


def verify_candidates(panel, indices, tokenizer, accounting=None):
    tool, units = source_tool(panel), panel["units"]
    observed = [] if accounting is None else accounting
    for i in indices:
        unit = units[i]
        row = open_unit(tool, dict(unit, version=panel["sources"][unit["document_id"]]["version"]))
        if row["text"] != unit["text"]:
            raise ValueError(f"Verified span differs from the embedding input: {unit['id']}")
        observed.append((row["source_bytes_read"], row["returned_utf8_bytes"],
                         len(tokenizer.encode(row["text"], add_special_tokens=False, verbose=False))))
    return observed


def stable_rank(scores):
    return np.argsort(-scores, kind="stable")


def union_prefix(dense, lexical):
    # Balanced alternating union, deduplicated before opening. Prefixes give exact U.
    return list(dict.fromkeys(int(i) for pair in zip(dense, lexical, strict=True) for i in pair))


def flat_orders(dense_score, lexical_score):
    dense, lexical = stable_rank(dense_score), stable_rank(lexical_score)
    rank_dense, rank_lexical = dense.argsort() + 1, lexical.argsort() + 1
    return dict(flat_dense=dense, bm25=lexical, dense_bm25_union=union_prefix(dense, lexical),
                dense_bm25_rrf=stable_rank(1 / (60 + rank_dense) + 1 / (60 + rank_lexical)))


def region_order(scores, assignments, dense_score):
    # Rank regions first. Within an admitted region order its members by the
    # same flat cosine. A large region may resume after the budget frontier.
    rank = stable_rank(scores).argsort()
    return np.lexsort((np.arange(len(assignments)), -dense_score, rank[assignments]))


def complete_valid(groups, found):
    return bool(groups) and all(not found.isdisjoint(group) for group in groups)


def rank_cases(order, entry, panel, tokenizer):
    max_units = min(max(BUDGETS), len(panel["units"]))
    order = [int(i) for i in order[:max_units]]
    if len(order) != max_units or len(set(order)) != max_units:
        raise ValueError("Budgeted order must open unique units")
    costs = np.asarray(verify_candidates(panel, order, tokenizer), dtype=np.int64).cumsum(axis=0)
    members = {i: rank for rank, i in enumerate(order, 1)}
    group_ranks = {kind: [min((members.get(i, max_units + 1) for i in g), default=None) for g in groups]
                   for kind, groups in entry["groups"].items()}
    budgets = {}
    for cap in BUDGETS:
        count = min(cap, max_units)
        source_bytes, span_bytes, tokens = map(int, costs[count - 1])
        budgets[str(cap)] = dict(opened_units=count, source_bytes_read=source_bytes,
                                 returned_bytes=span_bytes, returned_tokens=tokens)
    return dict(id=entry["id"], group_ranks=group_ranks, budgets=budgets)


def summarize(rows):
    def measure(kind, cap):
        groups = [r["group_ranks"].get(kind, []) for r in rows]
        localized = [[rank for rank in rr if rank is not None] for rr in groups]
        complete = [bool(rr) and all(rank <= cap for rank in rr) for rr in localized]
        flat = [rank for rr in localized for rank in rr]
        return dict(hits=sum(rank <= cap for rank in flat), total=len(flat),
                    complete=sum(complete), tasks=sum(bool(rr) for rr in localized),
                    complete_all=sum(ok and len(rr) == len(avail)
                                     for ok, rr, avail in zip(complete, groups, localized, strict=True)),
                    all_tasks=sum(bool(rr) for rr in groups),
                    unlocalized=sum(len(rr) - len(avail)
                                    for rr, avail in zip(groups, localized, strict=True)))
    return {str(cap): dict(metrics={kind: measure(kind, cap)
                     for kind in ("source", "localized", "zero_overlap", "authority")},
                     cost={k: sum(row["budgets"][str(cap)][k] for row in rows)
                           for k in rows[0]["budgets"][str(cap)]}) for cap in BUDGETS}


def paired(rows, controls):
    def hits(row, kind, cap):
        return {i for i, r in enumerate(row["group_ranks"].get(kind, []))
                if r is not None and r <= cap}
    def complete(row, cap):
        ranks = [r for r in row["group_ranks"]["localized"] if r is not None]
        return bool(ranks) and all(r <= cap for r in ranks)
    result = {}
    for name, reference in controls.items():
        pairs = list(zip(rows, reference, strict=True))
        if any(a["id"] != b["id"] for a, b in pairs):
            raise ValueError("Paired tasks differ")
        result[name] = {str(cap): [
            dict(id=a["id"], complete_delta=int(complete(a, cap)) - int(complete(b, cap)),
                 evidence={kind: dict(gained=sorted(hits(a, kind, cap) - hits(b, kind, cap)),
                                      lost=sorted(hits(b, kind, cap) - hits(a, kind, cap)))
                           for kind in ("localized", "zero_overlap", "authority")})
            for a, b in pairs] for cap in BUDGETS}
    return result


def lexical_scores(panel, tasks):
    return bm25([row["text"] for row in panel["units"]],
                [panel["tasks"][entry["index"]]["question"] for entry in tasks])


def score(expected):
    verify_freeze(FREEZE, expected)
    manifest = read_json(SMOKE)
    s0 = read_json(S0_RESULT)
    if not s0["passed"] or s0["smoke_freeze_sha256"] != expected:
        raise ValueError("S1 requires a passing S0 receipt on this SMOKE freeze")
    from reader import load_tokenizer

    tokenizer = load_tokenizer()
    results = {}
    start = time.monotonic()
    for name in PANELS:
        panel, vectors, queries = input_panel(name)
        tasks = manifest[name]["tasks"]
        with np.load(RUN / (name + ".npz"), allow_pickle=False) as atlas:
            means, assignments = atlas["means"], atlas["assignments"]
        query = queries[[task["index"] for task in tasks]]
        white_query, white_means = whiten(vectors, query, means)
        dense, lexical = query @ vectors.T, lexical_scores(panel, tasks)
        arms = defaultdict(list)
        for task, d, b, raw, white in zip(tasks, dense, lexical, query @ normalized(means).T,
                                         white_query @ white_means.T, strict=True):
            orders = flat_orders(d, b)
            orders["region_cosine"] = region_order(raw, assignments, d)
            orders["region_white_cosine"] = region_order(white, assignments, d)
            for method, order in orders.items():
                arms[method].append(rank_cases(order, task, panel, tokenizer))
        results[name] = {method: dict(summary=summarize(rows), per_task=rows,
                                     paired=paired(rows, {key: arms[key] for key in CONTROL_ROWS
                                                          if key != method}))
                         for method, rows in arms.items()}
        print(name, {key: arm["summary"][str(GATE_U)]["metrics"]["localized"]
                     for key, arm in results[name].items()}, flush=True)
    write_json(S1_RESULT, dict(passed=True, freeze_sha256=expected, s0_sha256=digest(S0_RESULT),
                               wall_s=time.monotonic()-start, gpu_s=0, training_tokens=0,
                               by_corpus=results))


def cpu_guard(action, *, allow_gpu_overlap=False):
    import threading
    import psutil
    from astra.tools import cpu_lock

    def used():
        vm = psutil.virtual_memory()
        return vm.total - vm.available

    while used() + 8e9 > 50e9 or not cpu_lock.try_acquire_cpu_lock(
            "atlas-reader", allow_gpu_overlap=allow_gpu_overlap, reap_stale=False, timeout=2):
        print("Waiting for CPU lock and <=50 GB RAM admission", flush=True)
        time.sleep(10)
    stop = threading.Event()

    def monitor():
        while not stop.wait(0.5):
            if used() >= 57.5e9:
                print("Host RAM hard guard: ending owned CPU run", flush=True)
                cpu_lock.release_cpu_lock()
                os._exit(87)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[key] = "4"
        global np
        import numpy as np
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):
            action()
    finally:
        stop.set()
        thread.join()
        cpu_lock.release_cpu_lock()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "score"))
    parser.add_argument("--freeze-sha")
    options = parser.parse_args()
    if options.stage == "prepare":
        cpu_guard(prepare)
    elif not options.freeze_sha:
        parser.error("score needs --freeze-sha")
    else:
        cpu_guard(lambda: score(options.freeze_sha))


if __name__ == "__main__":
    main()
