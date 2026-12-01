"""Score P1 ranks and P5 membership under the frozen development protocol."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import blake2s, sha256
import json
import os
from pathlib import Path
import re
import sys
from time import monotonic, sleep
import unicodedata

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "4"

import numpy as np
import psutil
from build_panels import HERE, OUT, TOKEN, json_write, words

SUTRA = Path("C:/Users/devan/Projects/AI Moonshots/moonshot-sutra")
sys.path.insert(0, str(SUTRA))
from astra.tools.cpu_lock import release_cpu_lock, try_acquire_cpu_lock

KS = (5, 20, 100)
MASK = (1 << 18) - 1
PANELS = ("musique_eval80", "dolphin_alex", "loong_paper", "icici_rehearsal")
ARMS = ("bge", "snowflake", "nomic", "sonar", "qwen06", "qwen17", "qwenembed", "heads")
NUM = re.compile(r"(?<!\w)[+-]?\d+(?:[,.]\d+)*(?!\w)")
ID = re.compile(r"(?<!\w)(?:[A-Z]{2,12}(?:/[A-Z0-9][A-Z0-9-]*)+|[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)+|[A-Za-z]{1,8}\d+[A-Za-z0-9]*)(?!\w)")
NAME = re.compile(r"\b(?:(?:[A-Z][a-z]+)(?:[ \t]+[A-Z][a-z]+){1,4}|[A-Z]{2,12})\b")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_cache(arm, panel):
    ptr = OUT / f"pointer-{arm}-{panel}.json"
    if ptr.exists():
        folder = Path(load(ptr)["path"])
        meta = load(folder / "meta.json")
        for name, expected in meta["vector_sha256"].items():
            if sha256((folder / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Cache integrity error: {name}")
        return folder, meta


def bm25(unit_texts, task_texts):
    terms = [Counter(token.group().casefold() for token in TOKEN.finditer(text)) for text in unit_texts]
    lengths = np.array([sum(row.values()) for row in terms], dtype=np.float32)
    index = defaultdict(list)
    for i, bag in enumerate(terms):
        for key, count in bag.items():
            index[key].append((i, count))
    scale = 1.2 * (0.25 + 0.75 * lengths / max(1.0, lengths.mean()))
    scores = np.zeros((len(task_texts), len(unit_texts)), dtype=np.float32)
    for i, text in enumerate(task_texts):
        for key in sorted(words(text)):
            hits = index.get(key)
            if not hits:
                continue
            found, count = np.array(hits).T
            weight = np.log1p((len(terms) - len(found) + 0.5) / (len(found) + 0.5))
            scores[i, found] += weight * 2.2 * count / (count + scale[found])
    return scores


def ranks(values):
    return np.argsort(np.argsort(-values, axis=1, kind="stable"), axis=1) + 1


def p1_metrics(panel, ranking, known):
    units, by_doc, bags = known
    results = []
    for task, row in zip(panel["tasks"], ranking, strict=True):
        qw = words(task["question"])
        hits = {"localized": [], "overlap": [], "zero": [], "source": []}
        label_ranks = []
        for group in task["groups"]:
            doc_ids = [i for d in group["docs"] for i in by_doc[d]]
            hits["source"].append(int(row[doc_ids].min()))
            alternatives = [units[k] for k in group["units"]]
            if not alternatives:
                label_ranks.append(dict(source=hits["source"][-1], kind=group["kind"]))
                continue
            group_values = {"localized": int(row[alternatives].min()), "source": hits["source"][-1],
                            "kind": group["kind"]}
            hits["localized"].append(group_values["localized"])
            for label, present in (("overlap", True), ("zero", False)):
                subset = [i for i in alternatives if bool(bags[i] & qw) == present]
                if subset:
                    group_values[label] = int(row[subset].min())
                    hits[label].append(group_values[label])
            label_ranks.append(group_values)
        row_out = dict(id=task["id"], labels=label_ranks, strata={})
        for kind, rr in hits.items():
            row_out["strata"][kind] = dict(n=len(rr), hits=[sum(r <= k for r in rr) for k in KS],
                                          k100=max(rr, default=None))
        row_out["head_fit_or_source_overlap"] = (
            task["id"] in panel["notes"].get("fit", []) or task["id"] in panel["notes"].get("overlap", []))
        row_out["calibration"] = task["id"] in panel["notes"].get("fit", [])
        results.append(row_out)
    return results


def keys(text, rare=None):
    text = unicodedata.normalize("NFKC", text)
    terms = words(text)
    if rare is not None:
        terms &= rare
    out = {"rare:" + w for w in terms if len(w) >= 4 and not w.isdecimal()}
    out.update("number:" + m.group().replace(",", "").lstrip("+") for m in NUM.finditer(text))
    out.update("id:" + m.group().casefold() for m in ID.finditer(text))
    out.update("entity:" + " ".join(m.group().casefold().split()) for m in NAME.finditer(text))
    return out


def code(key):
    return int.from_bytes(blake2s(key.encode(), digest_size=4, person=b"atlasP5").digest(), "little") & MASK


def memberships(panel, known):
    unit_ids, _, bags = known
    freq = Counter(w for unit in panel["units"]
                   for w in words(unicodedata.normalize("NFKC", unit["text"])))
    rare_ceiling = max(3, len(bags) // 1000)
    rare = {w for w, n in freq.items() if n <= rare_ceiling and len(w) >= 4 and not w.isdecimal()}
    exact, hashed = defaultdict(set), defaultdict(set)
    nnz = instances = exact_utf8 = 0
    started = monotonic()
    for i, unit in enumerate(panel["units"]):
        unit_keys = keys(unit["text"], rare)
        bins = set()
        for key in unit_keys:
            exact[key].add(i)
            bins.add(code(key))
        for bin_id in bins:
            hashed[bin_id].add(i)
        nnz += len(bins)
        instances += len(unit_keys)
        exact_utf8 += sum(len(k.encode()) for k in unit_keys)
    seconds = monotonic() - started
    all_ids = set(range(len(bags)))
    tasks = []
    for task in panel["tasks"]:
        if task["id"] in panel["notes"].get("fit", []):
            continue
        gold = {unit_ids[k] for g in task["groups"] for k in g["units"]}
        q_keys = keys(task["question"])
        exact_hits, hash_hits = set(), set()
        key_tp = key_fp = key_tn = 0
        for key in q_keys:
            a, b = exact[key], hashed[code(key)]
            assert a <= b
            exact_hits.update(a)
            hash_hits.update(b)
            key_tp += len(a)
            key_fp += len(b - a)
            key_tn += len(bags) - len(a | b)
        expected = gold & exact_hits
        tp, fp, fn = hash_hits & exact_hits, hash_hits - exact_hits, exact_hits - hash_hits
        missing = expected - hash_hits
        tasks.append(dict(id=task["id"], gold=len(gold), query_keys=len(q_keys),
                          gold_keyed=len(expected), exact_gold=len(expected),
                          hash_exact_gold=len(expected & hash_hits), hash_gold_total=len(gold & hash_hits),
                          exact_candidates=len(exact_hits), hashed_candidates=len(hash_hits),
                          tp=len(tp), fp=len(fp), fn=len(fn), tn=len(all_ids - (hash_hits | exact_hits)),
                          key_tp=key_tp, key_fp=key_fp, key_tn=key_tn, gold_fn=len(missing)))
    return dict(tasks=tasks, index_seconds=seconds, units_per_s=len(bags) / seconds,
                rare_df_max=rare_ceiling, units=len(bags), occupied_dimensions=len(hashed),
                nnz=nnz, exact_key_occurrences=instances, exact_key_utf8_bytes=exact_utf8,
                hashed_csr_bytes=4 * (nnz + len(bags) + 1), training_tokens=0)


def matrices(panel, allowed_arms):
    meta = {}
    scores = {}
    for arm in allowed_arms:
        data = read_cache(arm, panel["id"].replace("/", "_"))
        if not data:
            continue
        folder, info = data
        for path in sorted(folder.glob("doc-*.npy")):
            pool = path.stem.split("-", 1)[1]
            docs = np.load(path, allow_pickle=False).astype(np.float32)
            queries = np.load(folder / f"query-{pool}.npy", allow_pickle=False).astype(np.float32)
            if docs.shape[0] != len(panel["units"]) or queries.shape[0] != len(panel["tasks"]):
                raise ValueError("Cache length mismatch")
            if pool == "head":
                key_order = info["model_identity"]["key_order"]
                keys = docs[:, 0, key_order, :]
                for i, name in enumerate(("heads-pre", "heads-offset128")):
                    scores[name] = np.einsum("qhd,nhd->qn", queries[:, i], keys, optimize=True) / len(key_order)
                    meta[name] = dict(doc_dims=int(np.prod(docs.shape[1:])), **info["doc"])
            else:
                name = f"{arm}-{pool}"
                scores[name] = queries @ docs.T
                meta[name] = dict(doc_dims=docs.shape[1], **info["doc"])
    return scores, meta


def run(mode, arms):
    if psutil.virtual_memory().used + 5e9 > 50e9:
        raise MemoryError("Host RAM admission refused")
    while not try_acquire_cpu_lock(f"atlas-space-{mode}", reap_stale=False):
        sleep(5)
    try:
        output = {}
        for filename in PANELS:
            if psutil.virtual_memory().used >= 57.5e9:
                raise MemoryError("Host RAM guard")
            panel = load(OUT / (filename + ".json"))
            units, tasks = panel["units"], panel["tasks"]
            by_doc = defaultdict(list)
            for i, unit in enumerate(units):
                by_doc[unit["document_id"]].append(i)
            known = {u["id"]: i for i, u in enumerate(units)}, by_doc, [words(u["text"]) for u in units]
            notes = panel["notes"]
            row = output[filename] = dict(notes=notes, units=len(units), documents=len(by_doc), tasks=len(tasks))
            if mode == "p5":
                row["sparse"] = memberships(panel, known)
                continue

            score_maps, row["encoding"] = matrices(panel, arms)
            if mode == "p1":
                score_maps["bm25-reference"] = bm25([u["text"] for u in units], [t["question"] for t in tasks])
            rr = {key: ranks(value) for key, value in score_maps.items()}
            for left, right in (("bge-cls", "qwenembed-last"), ("bge-cls", "heads-pre")):
                if left in rr and right in rr:
                    rr[f"rrf-{left}+{right}"] = ranks(1 / (60 + rr[left]) + 1 / (60 + rr[right]))
            row["rank_metrics"] = {}
            for name, val in rr.items():
                uses_heads = "heads-" in name
                row["rank_metrics"][name] = [
                    measurement for measurement in p1_metrics(panel, val, known)
                    if not measurement["calibration"] and
                    not (uses_heads and measurement["head_fit_or_source_overlap"])
                ]
        return output
    finally:
        if not release_cpu_lock():
            raise RuntimeError("Unable to release owned CPU lock")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["p1", "p5", "extra"])
    p.add_argument("freeze_sha256")
    p.add_argument("output", type=Path)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    a = p.parse_args()
    freeze = HERE / "FREEZE.json"
    if sha256(freeze.read_bytes()).hexdigest() != a.freeze_sha256:
        raise ValueError("Probe freeze digest does not match")
    for path, expected in load(freeze)["sha256"].items():
        if sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed protocol input: {path}")
    json_write(a.output, run(a.mode, a.arms))

