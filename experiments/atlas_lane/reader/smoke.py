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
D2 = DATA / "probes/space/d2-v3"
RUN = DATA / "reader/smoke-v1"
PANELS = ("dolphin_alex", "musique_eval80", "icici_rehearsal")
PERCENTS = (1, 3, 5, 10)
BENCH = HERE.parent / "bench"
SPACE = HERE.parent / "probes/space"
PANEL_FREEZE = SPACE / "FREEZE.json"

sys.path[:0] = [str(path) for path in (BENCH, SPACE, SUTRA)]
from build_panels import words
from schema import checked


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
    root = Path(read_json(D2 / f"pointer-nomic-{name}.json")["path"])
    checked(root, DATA / "enc" / name / "nomic")
    return root / "meta.json", root / "doc-mean.npy", root / "query-mean.npy"


def normalized(array):
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid vector norm")
    return array / norms


def input_panel(name):
    path = D2 / (name + ".json")
    hashes = read_json(PANEL_FREEZE)["sha256"]
    check_hash(path, hashes[path.as_posix()])
    for source in (BENCH / "loaders.py", BENCH / "schema.py", SPACE / "build_panels.py"):
        check_hash(source, hashes[source.as_posix()])
    panel = read_json(path)
    meta_path, docs_path, queries_path = vector_paths(name)
    meta = read_json(meta_path)
    text = [row["text"] for row in panel["units"]]
    questions = [row["question"] for row in panel["tasks"]]
    if [identity(text), identity(questions)] != meta["input_ids"]:
        raise ValueError(f"{name}: cache order/content differs from D2 panel")
    for file in (docs_path, queries_path):
        check_hash(file, meta["vector_sha256"][file.name])
    vectors = np.load(docs_path, allow_pickle=False).astype(np.float32)
    queries = np.load(queries_path, allow_pickle=False).astype(np.float32)
    if vectors.shape != (len(text), 768) or queries.shape != (len(questions), 768):
        raise ValueError(f"{name}: cache dimensions differ from D2 panel")
    return panel, normalized(vectors), normalized(queries)


def choose_tasks(name, panel):
    fit = set(panel["notes"].get("fit", ()))
    eligible = ((i, task) for i, task in enumerate(panel["tasks"]) if task["id"] not in fit)
    return sorted(eligible, key=lambda pair: sha256(
        f"atlas-reader-smoke-v1:{name}:{pair[1]['id']}".encode()).digest())[:24]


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
    unit_index, source_index = {}, defaultdict(list)
    for i, unit in enumerate(panel["units"]):
        if unit["id"] in unit_index:
            raise ValueError("Duplicate evidence unit")
        unit_index[unit["id"]] = i
        source_index[unit["document_id"]].append(i)

    def regions(indices):
        return sorted({int(assignments[i]) for i in indices})

    tasks = []
    for index, task in choose_tasks(name, panel):
        query_words = words(task["question"])
        groups = defaultdict(list)
        for evidence in task["groups"]:
            source = [i for doc in evidence["docs"] for i in source_index[doc]]
            local = [unit_index[uid] for uid in evidence["units"]]
            if not source or not set(local) <= set(source):
                raise ValueError(f"{name}/{task['id']}: inconsistent source label")
            groups["source"].append(regions(source))
            groups["localized"].append(regions(local))
            if zero := [i for i in local if not query_words & words(panel["units"][i]["text"])]:
                groups["zero_overlap"].append(regions(zero))
            if shared := [i for i in local if query_words & words(panel["units"][i]["text"])]:
                groups["overlap"].append(regions(shared))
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
    write_json(HERE / "SMOKE.json", manifest)
    paths = [HERE / "smoke.py", HERE / "PROTOCOL.md", HERE / "SMOKE.json", PANEL_FREEZE,
             BENCH / "loaders.py", BENCH / "schema.py", SPACE / "build_panels.py"]
    for name in PANELS:
        paths.extend((D2 / (name + ".json"), D2 / f"pointer-nomic-{name}.json", *vector_paths(name),
                      RUN / (name + ".npz")))
    write_freeze(HERE / "FREEZE.json", paths, stage="SMOKE/S1", seed=371,
                 libraries={name: version(name) for name in ("numpy", "scikit-learn")})


def whiten(vectors, queries, means):
    center = vectors.mean(axis=0, dtype=np.float64)
    residual = vectors.astype(np.float64) - center
    eigenvalues, basis = np.linalg.eigh(residual.T @ residual / len(residual))
    ridge = 0.1 * eigenvalues.mean()
    transform = basis * (1 / np.sqrt(np.maximum(eigenvalues, 0) + ridge))
    return normalized((queries - center) @ transform), normalized((means - center) @ transform)


def rank_cases(scores, entry, assignments):
    ranks = np.empty(len(scores), dtype=np.int32)
    order = np.argsort(-scores, kind="stable")
    ranks[order] = np.arange(1, len(scores) + 1)
    sizes = np.bincount(assignments)
    group_ranks = {kind: [int(ranks[g].min()) if g else None for g in groups]
                   for kind, groups in entry["groups"].items()}
    k_for_complete = {}
    for kind, ranks_for_group in group_ranks.items():
        valid = [rank for rank in ranks_for_group if rank is not None]
        k_for_complete[kind] = dict(all=max(valid) if len(valid) == len(ranks_for_group) else None,
                                    attainable=max(valid, default=None))
    return dict(id=entry["id"], group_ranks=group_ranks, k_for_complete=k_for_complete,
                opened_units={p: int(sizes[order[:math.ceil(p * len(scores) / 100)]].sum())
                              for p in PERCENTS})


def summarize(rows, regions, units):
    def groups_at(kind, k):
        lists = [row["group_ranks"].get(kind, []) for row in rows]
        nonempty = [ranks for ranks in lists if ranks]
        flat = [rank for ranks in nonempty for rank in ranks]
        hit = sum(rank is not None and rank <= k for rank in flat)
        complete = sum(all(rank is not None and rank <= k for rank in ranks)
                       for ranks in nonempty)
        return dict(hits=hit, total=len(flat), complete=complete, tasks=len(nonempty))

    results = {}
    for percent in (*PERCENTS, 100):
        k = math.ceil(percent * regions / 100)
        results[str(percent)] = dict(regions=k, metrics={
            kind: groups_at(kind, k) for kind in ("source", "localized", "zero_overlap", "overlap")},
            mean_unit_fraction=(float(np.mean([row["opened_units"][percent] for row in rows])) / units
                                if percent != 100 else 1.0))
    return results


def score(expected):
    verify_freeze(HERE / "FREEZE.json", expected)
    manifest = read_json(HERE / "SMOKE.json")
    s0 = read_json(HERE / "s0_results.json")
    if not s0["passed"] or s0["smoke_freeze_sha256"] != expected:
        raise ValueError("S1 requires a passing S0 receipt on this SMOKE freeze")
    results = {}
    start = time.monotonic()
    for name in PANELS:
        _, vectors, queries = input_panel(name)
        entry = manifest[name]
        with np.load(RUN / (name + ".npz"), allow_pickle=False) as atlas:
            means, assignments = atlas["means"], atlas["assignments"]
        query = queries[[task["index"] for task in entry["tasks"]]]
        white_query, white_means = whiten(vectors, query, means)
        methods = {"cosine": (query, normalized(means)), "white_cosine": (white_query, white_means)}
        results[name] = {}
        for method, (left, right) in methods.items():
            rows = [rank_cases(s, task, assignments)
                    for s, task in zip(left @ right.T, entry["tasks"], strict=True)]
            summary = summarize(rows, len(means), len(vectors))
            source = summary["100"]["metrics"]["source"]
            if source["hits"] != source["total"] or source["complete"] != 24:
                raise ValueError(f"{name}: exhaustive region oracle missed a source obligation")
            results[name][method] = dict(summary=summary, per_task=rows)
            print(name, method, summary["5"], flush=True)
    write_json(HERE / "s1_results.json", dict(freeze_sha256=expected, s0_sha256=digest(
        HERE / "s0_results.json"), wall_s=time.monotonic()-start, gpu_s=0, training_tokens=0,
        by_corpus=results))


def cpu_guard(action):
    import threading
    import psutil
    from astra.tools import cpu_lock

    def used():
        vm = psutil.virtual_memory()
        return vm.total - vm.available

    while used() + 8e9 > 50e9 or not cpu_lock.try_acquire_cpu_lock(
            "atlas-reader", reap_stale=False, timeout=2):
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
