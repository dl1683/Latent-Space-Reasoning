"""Score a normalized sum for each linked source pair without storing dense pair rows."""
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import triu

from atlas.benchmarks.embedding_anchor_navigation import pooled, prepare_corpus
from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.verified_opens import OpenLedger


class PairRows:
    """The caller supplies unit rows. Only endpoint indices and one scale per pair persist."""

    def __init__(self, rows, links, *, shuffle=False):
        graph = triu(links.maximum(links.T), k=1, format="coo")
        a, b = graph.row, graph.col
        if shuffle:
            b = np.random.default_rng(27).permutation(b)
        self.a, self.b = a, b
        scale = np.empty(len(a), dtype=np.float32)
        for start in range(0, len(a), 256):
            s = slice(start, start+256)
            scale[s] = np.linalg.norm(rows[a[s]] + rows[b[s]], axis=1)
        if not np.isfinite(scale).all() or (scale < 1e-6).any():
            raise ValueError("invalid pair norm")
        self.inverse = 1 / scale

    def rank(self, scores, order, *, endpoint=False):
        """Preserve the question lead and break pair ties by original question order."""
        augmented = scores.copy()
        paired = (np.maximum(scores[self.a], scores[self.b]) if endpoint else
                  (scores[self.a] + scores[self.b]) * self.inverse)
        np.maximum.at(augmented, self.a, paired)
        np.maximum.at(augmented, self.b, paired)
        tail = order[1:]
        return np.r_[order[0], tail[np.argsort(-augmented[tail], kind="stable")]]


def read(ledger, receipts, order):
    selected = set()
    for i in order:
        if ledger.calls >= ledger.max_calls or ledger.bytes_read == ledger.max_bytes:
            break
        size, digest = receipts[i]
        if size > ledger.max_bytes - ledger.bytes_read or i in selected:
            continue
        if ledger.open(int(i), 0, size, digest) is None:
            raise RuntimeError("unverified source")
        selected.add(int(i))
    return selected


def diagnose(sizes, rows, links, questions, targets):
    """Post-hoc eight-call diagnostics. Gold selects the analysis slice only.

    For missed sets outside the graph frontier, compare extra candidate
    coverage at equal count. Neither expansion is a deployed read policy.
    """
    rows, questions = unit(rows), unit(questions)
    graph = links.maximum(links.T).tocsr()
    pairs = PairRows(rows, graph)
    if len(sizes) != len(rows) or min(sizes) <= 0 or min(sizes) > 4096:
        raise ValueError("expected aligned positive sizes and an affordable lead")
    total_bytes = sum(map(int, sizes))

    def pick(order, cap):
        chosen = set()
        for i in order:
            if len(chosen) == 8 or not cap:
                break
            if i not in chosen and sizes[i] <= cap:
                chosen.add(i)
                cap -= int(sizes[i])
        return chosen

    for q, target in zip(questions, targets, strict=True):
        scores = rows @ q
        order = np.argsort(-scores, kind="stable")
        lead = next(i for i in order if sizes[i] <= 4096)
        base = pick(order, 4096)
        spend = sum(int(sizes[i]) for i in base)
        plan = [lead, *pairs.rank(scores, order, endpoint=True)]
        actual = pick(plan, spend)
        relaxed = pick(plan, 4096)
        unlimited = pick(plan, total_bytes)
        neighbors = {j for i in base for j in graph.getrow(i).indices}
        missing = target - base
        extras = actual - base
        # Diagnostic only. Build proposals without the target. Count only
        # novel IDs and give question continuation the same number of slots.
        latent = set()
        excluded = base | neighbors
        if missing and not missing <= neighbors:
            for i in sorted(base):
                nearest = np.argsort(-(rows @ rows[i]), kind="stable")
                latent.update(islice((j for j in nearest if j not in excluded), 8))
        continuation = set(islice((i for i in order if i not in excluded), len(latent)))
        yield dict(question=int(not missing), endpoint=int(target <= actual),
                   at_cap=int(target <= relaxed), calls_only=int(target <= unlimited),
                   linked_support=int(any(target.intersection(graph.getrow(i).indices)
                                          for i in target)),
                   missing_linked=int(missing <= neighbors),
                   latent_count=len(latent),
                   latent_reach=int(bool(latent) and missing <= neighbors | latent),
                   question_reach=int(bool(continuation) and missing <= neighbors | continuation),
                   within_eight=int(target <= set(order[:8])),
                   fits=int(sum(sizes[i] for i in target | {lead}) <= spend
                            and len(target | {lead}) <= 8),
                   promoted_hits=len(extras & target), promoted_misses=len(extras - target),
                   displaced_hits=len((base - actual) & target))


def replay(wiki, musique, docs, queries, *, budgets=((2, 1024), (8, 4096)), matched=False):
    return evaluate(*pooled(wiki, musique, docs, queries), budgets=budgets, matched=matched)


def transfer(musique, docs, queries):
    from atlas.benchmarks.native_musique_navigation import _panel
    data, cases, _ = _panel(musique, 0, development=True)
    return evaluate(*prepare_corpus(data, cases, docs, queries), matched=True)


def evaluate(bodies, rows, links, questions, targets, *, budgets=((2, 1024), (8, 4096)), matched=False):
    """With matched=True enforce the question arm's actual byte spend per task."""
    if len(bodies) != len(rows) or links.shape != (len(rows), len(rows)):
        raise ValueError("inconsistent bank")
    rows, questions = unit(rows), unit(questions)
    graph = links.maximum(links.T).tocsr()
    pairs = PairRows(rows, graph)
    shuffled = PairRows(rows, graph, shuffle=True)
    receipts = [(len(b), sha256(b).hexdigest()) for b in bodies]
    results = []
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(bodies))}
        for i, path in paths.items():
            path.write_bytes(bodies[i])
        for question, target in zip(questions, targets, strict=True):
            scores = rows @ question
            order = np.argsort(-scores, kind="stable")
            plans = dict(question=order, pairs=pairs.rank(scores, order),
                         endpoint=pairs.rank(scores, order, endpoint=True),
                         shuffled=shuffled.rank(scores, order))
            for calls, cap in budgets:
                lead = next((i for i in order if receipts[i][0] <= cap), None)
                related = set() if lead is None else set(graph.getrow(lead).indices)
                plans["mentions"] = sorted(order, key=lambda i: 0 if i == lead else 1 if i in related else 2)
                result = dict(limit=calls, cap=cap, affordable=sum(receipts[i][0] for i in target) <= cap
                              and len(target) <= calls)
                for name, plan in plans.items():
                    allowed = result["question_bytes"] if matched and name != "question" else cap
                    ledger = OpenLedger(paths, calls, allowed)
                    if lead is not None and lead != order[0]:
                        plan = [lead, *plan]
                    selected = read(ledger, receipts, plan)
                    result[name] = int(target <= selected)
                    result[name+"_opens"] = ledger.verified
                    result[name+"_bytes"] = ledger.bytes_read
                    result[name+"_irrelevant"] = len(selected - target)
                results.append(result)
    return results, len(pairs.a), pairs.a.nbytes + pairs.b.nbytes + pairs.inverse.nbytes
