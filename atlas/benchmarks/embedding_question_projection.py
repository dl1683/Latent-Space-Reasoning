"""Learn reusable full-width source maps from public TRAIN support assignments.

Predict a residual from each support to its question. Freeze the fit before
building a new corpus. Neither test prompts nor labels enter that build.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import solve

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_pair_rows import PairRows, read
from atlas.benchmarks.verified_opens import OpenLedger


def context(rows, links):
    """Normalized sum of adjacent sources, zero for isolated nodes."""
    graph = links.maximum(links.T).tocsr(copy=True)
    graph.eliminate_zeros()
    graph.data[:] = 1
    graph.setdiag(0)
    pooled = graph.astype(np.float32) @ rows
    scale = np.linalg.norm(pooled, axis=1, keepdims=True)
    return pooled / np.maximum(scale, 1e-8)


@dataclass
class Projection:
    center: np.ndarray
    keys: np.ndarray
    weights: np.ndarray
    joint: bool

    @classmethod
    def fit(cls, rows, links, queries, targets, *, joint):
        """Dual ridge, fixed penalty 1. Each support contributes one training row."""
        rows = unit(rows)
        center = rows.mean(axis=0)
        x = unit(rows - center)
        q = unit(unit(queries) - center)
        if len(q) != len(targets) or not len(q) or any(not t for t in targets):
            raise ValueError("missing support assignments")
        doc, question = zip(*((i, j) for j, target in enumerate(targets) for i in sorted(target)))
        if min(doc) < 0 or max(doc) >= len(x):
            raise ValueError("support outside corpus")
        keys = x[list(doc)]
        residuals = q[list(question)] - keys
        if joint:
            keys = np.hstack((keys, context(x, links)[list(doc)]))
        gram = keys @ keys.T
        gram.flat[::len(keys)+1] += 1
        return cls(center, keys, solve(gram, residuals, assume_a="pos"), joint)

    def build(self, rows, links):
        x = unit(unit(rows) - self.center)
        features = np.hstack((x, context(x, links))) if self.joint else x
        return unit(x + (features @ self.keys.T) @ self.weights)


def evaluate(models, test):
    """Compare matched verified reads with one shared question lead."""
    plain, joint = models
    bodies, rows, links, questions, targets = test
    shuffled = np.random.default_rng(27).permutation(len(rows))
    maps = dict(centered=unit(unit(rows) - plain.center), plain=plain.build(rows, links),
                joint=joint.build(rows, links),
                permuted=joint.build(rows, links[shuffled][:, shuffled]))
    rows = unit(rows)
    pairs = PairRows(rows, links)
    receipts = [(len(b), sha256(b).hexdigest()) for b in bodies]
    results = []
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(bodies))}
        for i, path in paths.items():
            path.write_bytes(bodies[i])
        for query, target in zip(unit(questions), targets, strict=True):
            scores = rows @ query
            order = np.argsort(-scores, kind="stable")
            lead = next(i for i in order if receipts[i][0] <= 4096)
            plans = dict(question=order, endpoint=pairs.rank(scores, order, endpoint=True))
            vector = unit(query - plain.center)
            for name, matrix in maps.items():
                plans[name] = np.argsort(-(matrix @ vector), kind="stable")
            result = {}
            for name, plan in plans.items():
                ledger = OpenLedger(paths, 8, result.get("question_bytes", 4096))
                selected = read(ledger, receipts, [lead, *plan])
                result[name] = int(target <= selected)
                result[name+"_bytes"] = ledger.bytes_read
                result[name+"_opens"] = ledger.verified
                result[name+"_irrelevant"] = len(selected - target)
            results.append(result)
    return results


def corpora(wiki, musique, wiki_docs, wiki_query, mu_docs, mu_query):
    """Yield the fit corpus first, then the disjoint evaluation corpora."""
    from atlas.benchmarks.embedding_2wiki import _training_panels
    from atlas.benchmarks.embedding_anchor_navigation import prepare_corpus
    from atlas.benchmarks.native_musique_navigation import _panel

    panels = _training_panels(wiki, musique, tuple(range(0, 480, 80)), candidate_count=4096)
    data = {k: v for group, _, _ in panels[:5] for k, v in group.items()}
    cases = [case for _, group, _ in panels[:5] for case in group]
    bodies, rows, links, questions, targets = prepare_corpus(data, cases, wiki_docs, wiki_query)
    if len(bodies) != 4000 or len(cases) != 400 or sum(map(len, targets)) != 958:
        raise ValueError("unexpected fit panel")
    yield "fit", (bodies, rows, links, questions, targets), None
    seen = set(bodies)
    prompts = {q for q, _ in cases}
    for name, (data, cases, changed), docs, query in (
            ("sixth", panels[5], wiki_docs, wiki_query),
            ("mu80", _panel(musique, 0, development=True), mu_docs, mu_query)):
        if len(cases) != 80 or seen.intersection(data.values()) or prompts.intersection(q for q, _ in cases):
            raise ValueError("overlapping or incomplete panel")
        seen.update(data.values())
        prompts.update(q for q, _ in cases)
        yield name, prepare_corpus(data, cases, docs, query), [
            bool(changed.intersection(supports)) for _, supports in cases]


def replay(wiki, musique, wiki_docs, wiki_query, mu_docs, mu_query):
    """Fit once on groups one through five. Rebuild each evaluation map separately."""
    banks = corpora(wiki, musique, wiki_docs, wiki_query, mu_docs, mu_query)
    _, (_, rows, links, questions, targets), _ = next(banks)
    models = [Projection.fit(rows, links, questions, targets, joint=flag) for flag in (False, True)]
    results = {}
    for name, test, altered in banks:
        results[name] = evaluate(models, test)
        for result, flag in zip(results[name], altered, strict=True):
            result["altered"] = flag
    return results
