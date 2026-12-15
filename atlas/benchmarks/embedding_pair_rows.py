"""Score a normalized sum for each linked source pair without storing dense pair rows."""
from hashlib import sha256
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
