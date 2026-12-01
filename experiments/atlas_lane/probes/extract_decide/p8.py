"""P8: typed decisions versus a matched dense region bound."""
from __future__ import annotations

import argparse
from hashlib import sha256
import itertools
import os
from pathlib import Path
import sys
import time

from common import HERE, NAMES, WORK, dense, guard_ram, hard_ram, keep_all_threshold, np, partitions, put, require_main_queue, source, verify, verify_models

BATCH = 24
REGION_SIZE = 64
QUESTION = {"open": {"type": "noul", "instructions":
    "Could this representative excerpt indicate that opening this region may reveal at least one source of evidence needed to answer the task? Include indirect supporting facts, cross-document relations, and policy revisions."}}


def split(task):
    return int(sha256(task["id"].encode()).hexdigest()[:8], 16) % 2


# P3 clustering and bound constructors, isolated for the P8 replay.
def kmeans(X, k, seed=0):
    import faiss
    km = faiss.Kmeans(X.shape[1], k, niter=20, seed=seed, verbose=False, spherical=False)
    km.train(np.ascontiguousarray(X, dtype=np.float32))
    _, a = km.index.search(np.ascontiguousarray(X, dtype=np.float32), 1)
    return a.ravel()


def region_bounds(ZM, assign, rank):
    regions = []
    for r in np.unique(assign):
        ids = np.where(assign == r)[0]
        X = ZM[ids]
        c = X.mean(0)
        D = X - c
        R = float(np.linalg.norm(D, axis=1).max())
        reg = dict(ids=ids, c=c, R=R)
        if rank:
            rr = min(rank, len(ids))
            _, _, Vt = np.linalg.svd(D, full_matrices=False)
            U = Vt[:rr].T
            Y = D @ U
            res = D - Y @ U.T
            reg.update(U=U, lo=Y.min(0), hi=Y.max(0), Rres=float(np.linalg.norm(res, axis=1).max()))
        regions.append(reg)
    return regions


def setup(name):
    import faiss

    panel = source(name)
    z, q = dense(name, panel)
    faiss.omp_set_num_threads(4)
    assigned = kmeans(z, max(2, len(z) // REGION_SIZE))
    regions = region_bounds(z, assigned, 0)
    ids = [r["ids"] for r in regions]
    medoids = [int(rows[np.argmax(z[rows] @ region["c"])]) for rows, region in zip(ids, regions)]
    unit_region = np.empty(len(z), int)
    for j, rows in enumerate(ids):
        unit_region[rows] = j
    s = q @ z.T
    margin = s.max(axis=1, keepdims=True)
    bounds = q @ np.stack([r["c"] for r in regions]).T + np.linalg.norm(q, axis=1, keepdims=True) * [r["R"] for r in regions]
    maxima = np.stack([s[:, rows].max(axis=1) for rows in ids], axis=1)
    if np.max(maxima - bounds) > 1e-5:
        raise RuntimeError("Dense bound underestimates exact score")
    return panel, unit_region, medoids, {"sphere": bounds + 1e-6 - margin, "exact_max": maxima - margin}


def assess(panel, unit_region, matrices):
    part = partitions(panel)
    n_regions = next(iter(matrices.values())).shape[1]
    region_sizes = np.bincount(unit_region, minlength=n_regions)
    y = np.zeros((len(part), n_regions), bool)
    groups = []
    for i, (localized, _, _) in enumerate(part):
        region_groups = [np.unique(unit_region[uu]) for uu in localized if uu]
        for rs in region_groups:
            y[i, rs] = True
        groups.append(region_groups)
    fit = [i for i, t in enumerate(panel["tasks"]) if split(t) == 0 and groups[i]]
    test = [i for i, t in enumerate(panel["tasks"]) if split(t) == 1]
    all_fit = {d for i in fit for g in panel["tasks"][i]["groups"] for d in g["docs"]}
    shared = sum(any(d in all_fit for g in panel["tasks"][i]["groups"] for d in g["docs"]) for i in test)

    def measure(keep):
        hits = [sum(bool(keep[i, r].any()) for r in groups[t]) for i, t in enumerate(test)]
        count = sum(len(groups[t]) for t in test)
        observed = [t for t in test if groups[t]]
        return dict(hits=sum(hits), labels=count, recall=sum(hits) / count if count else None,
                    complete_localized=sum(h == len(groups[t]) for h, t in zip(hits, test) if groups[t]),
                    tasks_localized=len(observed),
                    complete_all_labels=sum(bool(groups[t]) and h == len(panel["tasks"][t]["groups"])
                                            for h, t in zip(hits, test)),
                    tasks=len(test), regions_skipped=float(1 - keep.mean()),
                    units_skipped=float(1 - (keep @ region_sizes).mean() / len(unit_region)))

    result = dict(tasks=len(part), calibration_tasks=len(fit), evaluation_tasks=len(test),
                  evaluation_tasks_sharing_fit_gold_source=shared, regions=n_regions,
                  missing_eval_localizations=sum(len(panel["tasks"][i]["groups"]) - len(groups[i]) for i in test),
                  finite_sample_resolution=1 / (len(fit) + 1), arms={})
    for arm, matrix in matrices.items():
        if not np.isfinite(matrix).all():
            raise ValueError(f"Nonfinite scores for {arm}")
        calibration = [min(float(matrix[i, r].max()) for r in groups[i]) for i in fit]
        rows = {}
        for label, threshold in [
            ("conformal_99", keep_all_threshold(calibration, .99)),
            ("conformal_100", None),
            ("observed_calibration_min", min(calibration, default=None)),
            *([(f"p_ge_{cut}", cut) for cut in (.1, .25, .5, .75, .9)] if arm == "laya" else [])
        ]:
            keep = np.ones_like(matrix[test], dtype=bool) if threshold is None else matrix[test] >= threshold
            rows[label] = dict(threshold=threshold, **measure(keep))
        for skip in (.10, .25, .50, .75, .90):
            n = max(1, int(np.ceil((1 - skip) * n_regions)))
            order = np.argsort(-matrix[test], axis=1, kind="stable")
            keep = np.zeros_like(matrix[test], dtype=bool)
            np.put_along_axis(keep, order[:, :n], True, axis=1)
            rows[f"rank_skip_{skip:.2f}"] = measure(keep)
        result["arms"][arm] = rows
    if "laya" in matrices:
        p, labels = matrices["laya"][test].ravel(), y[test].ravel()
        buckets = np.minimum((10 * p).astype(int), 9)
        bins = []
        for k in range(10):
            sel = buckets == k
            if sel.any():
                bins.append(dict(bin=k, n=int(sel.sum()), mean_p=float(p[sel].mean()), rate=float(labels[sel].mean())))
        result["calibration"] = dict(pairs=len(p), positives=int(labels.sum()), bins=bins,
                                     brier=float(np.mean((p - labels) ** 2)),
                                     ece=sum(b["n"] / len(p) * abs(b["mean_p"] - b["rate"]) for b in bins))
    return result


def run(args):
    guard_ram(8)
    if args.dense_only:
        for name in args.corpus or NAMES:
            panel, membership, _, scores = setup(name)
            put(HERE / f"p8_dense_{name}.json", assess(panel, membership, scores))
        return
    require_main_queue()
    verify_models(args.manifest, "laya")
    sys.path.insert(0, str(WORK / "deps"))
    import laya
    import torch
    from astra.tools.gpu_guard import gpu_guard
    from astra.tools.thermal_guard import thermal_pace

    torch.set_num_threads(4)
    with gpu_guard(5, "atlas-aof-p8", timeout=30, host_gb=8) as guard:
        agent = laya.load(str(WORK / "models/laya"), device="cuda", backend="eager", vegaml=False)
        for name in args.corpus or NAMES:
            panel, membership, medoids, scores = setup(name)
            texts = [panel["units"][m]["text"] for m in medoids]
            states = ({"task": t["question"], "representative_excerpt": body}
                      for t in panel["tasks"] for body in texts)
            values = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            active = 0.0
            input_tokens = truncated = 0
            while batch := list(itertools.islice(states, BATCH)):
                hard_ram()
                thermal_pace(target_c=82)
                t0 = time.monotonic()
                out = agent.predict_batch(batch, QUESTION, batch_size=BATCH, max_len=256)
                torch.cuda.synchronize()
                active += time.monotonic() - t0
                values.extend(row["answers"]["open"]["noul"] for row in out)
                input_tokens += sum(row["usage"]["input_tokens"] for row in out)
                truncated += sum(bool(row["usage"].get("truncated")) for row in out)
                if len(values) % (BATCH * 100) == 0:
                    print(name, len(values), flush=True)
            wall = time.monotonic() - start
            matrix = np.asarray(values).reshape(len(panel["tasks"]), len(medoids))
            if np.any((matrix < 0) | (matrix > 1)):
                raise RuntimeError("Invalid probability")
            scores["laya"] = matrix
            result = assess(panel, membership, scores)
            result["cost"] = dict(decisions=len(values), input_tokens=input_tokens, truncated=truncated, wall_s=wall, batch_call_s=active,
                                  wall_decisions_per_s=len(values) / wall, batch_call_decisions_per_s=len(values) / active,
                                  peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
            out_dir = WORK / args.output
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez(out_dir / f"p8_{name}.npz", laya=matrix, membership=membership, medoids=medoids)
            put(HERE / f"p8_{name}.json", result)
            print(name, result["cost"], flush=True)
        print(guard.report(), flush=True)
    Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text(f"ran {WORK / args.output}\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("freeze")
    parser.add_argument("--dense-only", action="store_true")
    parser.add_argument("--output", default="run1")
    parser.add_argument("--corpus", action="append", choices=NAMES)
    args = parser.parse_args()
    args.manifest = verify(args.freeze, "FREEZE_P8_REPLAY.json")
    run(args)

