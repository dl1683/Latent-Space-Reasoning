"""Stage S1 and the common D2-v4 evidence evaluator for round 2."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
import time

import numpy as np

import r2_contract as c
import reader
import smoke
from s0_round2 import DEFAULT as S0_MANIFEST
from schema import checked

DEFAULT = c.ROOT / "S1_D2_V4_R2_FREEZE.json"
LABEL_FILES = {name: c.ROOT / f"round2_{key}_labels.json" for name, key in
               zip(smoke.PANELS, ("dolphin", "musique", "icici"), strict=True)}
FLAT = smoke.CONTROL_ROWS
GRANULARITY = ("region_centroid_cosine", "region_max_witness", "unit_max_witness")
TOKEN_CAP = 2048
ALPHA = 0.05


def unit_keys(panel):
    ids = [row["id"] for row in panel["units"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate unit identity")
    return np.array([sha256(uid.encode("utf-8")).hexdigest() for uid in ids])


def stable_rank(score, keys):
    if score.shape != keys.shape or not np.isfinite(score).all():
        raise ValueError("Score roster or finiteness failed")
    return np.lexsort((keys, -score))


def flat_orders(dense, lexical, keys):
    if (lexical < 0).any():
        raise ValueError("BM25 must be nonnegative")
    d, b = stable_rank(dense, keys), stable_rank(lexical, keys)
    positive = b[lexical[b] > 0]
    union = list(dict.fromkeys(i for pair in zip_longest(d, positive) for i in pair if i is not None))
    fusion = 1 / (61 + d.argsort())
    fusion[positive] += 1 / (61 + np.arange(len(positive)))
    return dict(flat_dense=d, bm25=b, dense_bm25_union=np.array(union),
                dense_bm25_rrf=stable_rank(fusion, keys))


def witnesses(dense, assign, keys, count):
    ranked = stable_rank(dense, keys)
    bins, first = np.unique(assign[ranked], return_index=True)
    if not np.array_equal(bins, np.arange(count)):
        raise ValueError("Atlas has missing region IDs")
    return ranked[first]


def unit_order(region_scores, assign, dense, keys, alpha=ALPHA):
    region_scores = np.asarray(region_scores)
    if region_scores.shape != (int(assign.max()) + 1,) or not np.isfinite(region_scores).all():
        raise ValueError("Invalid region score vector")
    if alpha == 0 or region_scores.std() == 0:
        return stable_rank(dense, keys)
    z = (region_scores - region_scores.mean()) / region_scores.std()
    return stable_rank(dense + alpha * np.clip(z[assign], -3., 3.), keys)


def exhaustive_order(scores, assign, dense, keys, witness):
    region_rank = stable_rank(scores, keys[witness]).argsort()
    return np.lexsort((keys, -dense, region_rank[assign]))


def sufficient_needs(name, entries, panel):
    audited = smoke.read_json(LABEL_FILES[name])
    actual = {entry["id"] for entry in entries}
    if set(audited) != actual:
        raise ValueError(f"Adjudicated roster drift: {name}")
    index = {u["id"]: i for i, u in enumerate(panel["units"])}
    bags = [smoke.words(row["text"]) for row in panel["units"]]
    for entry in entries:
        current = panel["tasks"][entry["index"]]
        if current["id"] != entry["id"] or smoke.identity(current["question"]) != entry["question_sha256"]:
            raise ValueError("Task/question roster drift")
        query = smoke.words(current["question"])
        needs = audited[entry["id"]]
        if not needs or len({need["label"] for need in needs}) != len(needs):
            raise ValueError(f"Missing or repeated needs for {entry['id']}")
        result = []
        for need in needs:
            alternatives = [[index[uid] for uid in suff] for suff in need["alternatives"]]
            if any(not suff or len(set(suff)) != len(suff) for suff in alternatives):
                raise ValueError("Sufficient sets must contain distinct source spans")
            result.append(dict(label=need["label"], alternatives=alternatives, authority=need["authority"],
                zero_overlap=bool(alternatives) and all(not (query & bags[i])
                    for suff in alternatives for i in suff)))
        yield dict(entry, needs=result)


def load_panel(name):
    manifest = smoke.read_json(smoke.SMOKE)
    panel, vectors, queries = smoke.input_panel(name)
    with np.load(smoke.RUN / f"{name}.npz", allow_pickle=False) as atlas:
        means, assign = smoke.normalized(atlas["means"]), atlas["assignments"]
    entries = list(sufficient_needs(name, manifest[name]["tasks"], panel))
    keys = unit_keys(panel)
    leaves = {(panel["sources"][u["document_id"]]["version"], u["start_byte"], u["end_byte"])
              for u in panel["units"]}
    if (len(leaves) != len(panel["units"]) or assign.shape != (len(keys),)
            or len(means) != manifest[name]["regions"]):
        raise ValueError("Duplicate/unaligned evidence inventory")
    return panel, vectors, queries, means, assign, entries, keys


class EvidenceEvaluator:
    """Check pinned sources on first access and charge every arm the same logical opens."""

    def __init__(self, panel, tokenizer):
        self.panel, self.tokenizer, self.costs = panel, tokenizer, {}
        self.tool = smoke.source_tool(panel)

    def cost(self, index):
        if index not in self.costs:
            unit = self.panel["units"][index]
            source = self.panel["sources"][unit["document_id"]]
            span = smoke.open_unit(self.tool, dict(unit, version=source["version"]))
            if span["text"] != unit["text"]:
                raise ValueError("Opened text disagrees with the numerical world")
            envelope = f"Source {unit['document_id']} | {source['title']} | revision {source['version']}\n"
            delivered = envelope + span["text"]
            self.costs[index] = (span["source_bytes_read"], len(delivered.encode("utf-8")),
                                 len(self.tokenizer.encode(delivered, add_special_tokens=False, verbose=False)))
        return self.costs[index]

    def rank_cases(self, order, entry):
        order = np.asarray(order)
        if order.shape != (len(self.panel["units"]),) or not np.array_equal(np.sort(order), np.arange(len(order))):
            raise ValueError("Order must be a complete permutation of source units")
        limit = min(max(smoke.BUDGETS), len(order))
        leading = order[:limit]
        costs = np.array([self.cost(int(i)) for i in leading], dtype=np.int64).cumsum(axis=0)
        if costs[-1, 2] <= TOKEN_CAP and limit != len(order):
            raise ValueError("Extend the scored prefix to measure the equal-token frontier")
        ranks = np.empty(len(order), dtype=np.int64)
        ranks[order] = np.arange(1, len(order) + 1)
        needs = [dict(label=n["label"], authority=n["authority"], zero_overlap=n["zero_overlap"],
                      rank=min((int(ranks[suff].max()) for suff in n["alternatives"]), default=None))
                 for n in entry["needs"]]
        caps = {str(cap): min(cap, len(order)) for cap in smoke.BUDGETS}
        caps["equal_tokens"] = int(np.searchsorted(costs[:, 2], TOKEN_CAP, side="right"))
        budgets = {}
        for name, count in caps.items():
            source, returned, tokens = (map(int, costs[count-1]) if count else (0, 0, 0))
            budgets[name] = dict(opened_units=count, logical_source_bytes=source,
                                 delivered_bytes=returned, delivered_tokens=tokens)
        return dict(id=entry["id"], needs=needs, budgets=budgets)


def outcome(row, cap):
    n = row["budgets"][cap]["opened_units"]
    return {need["label"] for need in row["needs"] if need["rank"] is not None and need["rank"] <= n}


def complete(row, cap):
    return len(outcome(row, cap)) == len(row["needs"])


def summarize(rows):
    summary = {}
    for cap in (*map(str, smoke.BUDGETS), "equal_tokens"):
        hits = [outcome(row, cap) for row in rows]
        summary[cap] = dict(tasks=len(rows), complete=sum(complete(row, cap) for row in rows),
                            unresolved=sum(need["rank"] is None for row in rows for need in row["needs"]),
                            hits=sum(map(len, hits)))
        for field in ("zero_overlap", "authority"):
            summary[cap][field] = sum(n[field] and n["label"] in h
                                      for row, h in zip(rows, hits, strict=True) for n in row["needs"])
        for metric in rows[0]["budgets"][cap]:
            summary[cap][metric] = sum(row["budgets"][cap][metric] for row in rows)
    return summary


def paired(candidate, comparator, cap="100"):
    pairs = list(zip(candidate, comparator, strict=True))
    if any(a["id"] != b["id"] for a, b in pairs):
        raise ValueError("Paired evaluator received a different task roster")
    deltas = [int(complete(a, cap)) - int(complete(b, cap)) for a, b in pairs]
    rng = np.random.default_rng(c.SEED)
    samples = rng.choice(deltas, size=(2000, len(deltas)), replace=True).mean(1)
    return dict(delta=sum(deltas), wins=deltas.count(1), losses=deltas.count(-1),
                task_bootstrap_95=np.quantile(samples, [.025, .975]).tolist(),
                tasks=[dict(id=a["id"], complete=d, gained=sorted(outcome(a, cap) - outcome(b, cap)),
                            lost=sorted(outcome(b, cap) - outcome(a, cap)))
                       for (a, b), d in zip(pairs, deltas, strict=True)])


def oracle_order(entry, keys):
    picked = {i for need in entry["needs"] if need["alternatives"] for i in
              min(need["alternatives"], key=lambda group: (len(group), sorted(keys[group])))}
    return np.array(sorted(range(len(keys)), key=lambda i: (i not in picked, keys[i])))


def score(s0_hash, output, digest):
    began = time.monotonic()
    rows = {}
    tokenizer = reader.load_tokenizer()
    for name in smoke.PANELS:
        panel, vectors, queries, means, assign, entries, keys = load_panel(name)
        evaluator = EvidenceEvaluator(panel, tokenizer)
        lexical = smoke.lexical_scores(panel, entries)
        orders_by_arm = defaultdict(list)
        reverse = np.arange(len(keys))[::-1]
        for entry, bm25 in zip(entries, lexical, strict=True):
            q = queries[entry["index"]]
            dense = vectors @ q
            orders = flat_orders(dense, bm25, keys)
            replay = flat_orders(dense[reverse], bm25[reverse], keys[reverse])
            if any(not np.array_equal(order, reverse[replay[arm]]) for arm, order in orders.items()):
                raise ValueError("Flat rankings depend on physical row order")
            witness = witnesses(dense, assign, keys, len(means))
            centroid = means @ q
            orders.update(region_centroid_cosine=exhaustive_order(centroid, assign, dense, keys, witness),
                          region_max_witness=exhaustive_order(dense[witness], assign, dense, keys, witness),
                          unit_max_witness=unit_order(dense[witness], assign, dense, keys),
                          unit_centroid_cosine=unit_order(centroid, assign, dense, keys),
                          positive_unit_oracle=oracle_order(entry, keys))
            if not np.array_equal(orders["flat_dense"], unit_order(centroid, assign, dense, keys, 0)):
                raise ValueError("Alpha zero must replay flat dense")
            for arm, order in orders.items():
                orders_by_arm[arm].append(evaluator.rank_cases(order, entry))
        rows[name] = {arm: dict(summary=summarize(task_rows), per_task=task_rows)
                      for arm, task_rows in orders_by_arm.items()}
        print(name, {arm: result["summary"]["100"]["complete"] for arm, result in rows[name].items()}, flush=True)
    oracle = [r for world in rows.values() for r in world["positive_unit_oracle"]["per_task"]]
    if any((need["rank"] is not None and need["rank"] > 100) for row in oracle for need in row["needs"]):
        raise ValueError("Positive-unit oracle exceeds U=100")
    best_flat = max(sum(world[arm]["summary"]["100"]["complete"] for world in rows.values()) for arm in FLAT)
    ceiling = sum(complete(row, "100") for row in oracle)
    smoke.write_json(output, dict(passed=ceiling - best_flat >= 3, freeze_sha256=digest, s0_freeze_sha256=s0_hash,
                                  training_tokens=0, wall_s=time.monotonic()-began,
                                  oracle_complete_ceiling=ceiling, best_flat=best_flat,
                                  by_corpus=rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("freeze", "verify", "run"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    parser.add_argument("--freeze-sha")
    parser.add_argument("--s0-hash")
    parser.add_argument("--s0-manifest", type=Path, default=S0_MANIFEST)
    args = parser.parse_args()
    if args.stage == "freeze":
        c.require_result("s0", args.s0_manifest, args.s0_hash)
        c.freeze(args.manifest, (Path(__file__), *LABEL_FILES.values(), c.attempt_result("s0", args.s0_hash)),
                 parents=(args.s0_manifest,), stage="s1", s0_hash=args.s0_hash, s0_manifest=str(args.s0_manifest),
                 equal_token_cap=TOKEN_CAP, alpha=ALPHA)
        return
    frozen = c.verify(args.manifest, args.freeze_sha)
    if frozen["stage"] != "s1":
        raise ValueError("S1 stage mismatch")
    if args.stage == "run":
        reader.claim_ok()
        c.require_result("s0", frozen["s0_manifest"], frozen["s0_hash"])
        output = c.attempt_result("s1", args.freeze_sha)
        start = time.monotonic()
        smoke.cpu_guard(lambda: score(frozen["s0_hash"], output, args.freeze_sha), allow_gpu_overlap=True)
        print(f"S1 wall {time.monotonic()-start:.2f}s", flush=True)
        c.announce(output)


if __name__ == "__main__":
    main()

