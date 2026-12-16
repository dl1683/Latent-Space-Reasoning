"""Route frozen source scores through a sparse cross-source phrase table."""
from hashlib import sha256
from types import SimpleNamespace

import numpy as np

from atlas.benchmarks.native_follow import PhraseGraph
from atlas.snapshot import Pointer


def title_order(scores, titles):
    """Rank destinations from fused scores and an aligned symmetric CSR title graph.

    No I/O. Caller filters already-open and unaffordable positions before
    taking one proposal. Zero-mass destinations fall back to fused order.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all() or titles.shape != (scores.size, scores.size):
        raise ValueError("expected aligned finite scores and square title graph")
    order = np.argsort(-scores, kind="stable")
    seeds = order[:8]
    mass = 1.0 / np.arange(1, len(seeds) + 1)
    edges = titles[seeds].astype(bool).astype(float)
    degree = np.asarray(edges.sum(axis=1)).ravel()
    values = (mass / np.maximum(1, degree)) @ edges
    return order[np.argsort(-values[order], kind="stable")]


class PhraseRoute:
    """Build once in source order. No text, labels or query vectors persist."""

    def __init__(self, bodies):
        sources = {str(i): b for i, b in enumerate(bodies)}
        pointers = tuple(Pointer(i, str(i), "1", 0, len(b), sha256(b).hexdigest(), 1, 1)
                         for i, b in enumerate(bodies))
        self.digests = tuple(p.sha256 for p in pointers)
        index = SimpleNamespace(pointers=pointers, sources=np.arange(len(bodies)))
        self.links = PhraseGraph(index, sources).links
        self.permutation = np.random.default_rng(27).permutation(len(bodies))

    def priorities(self, scores, lead, titles):
        """Propagate reciprocal rank mass. Break ties by fused score then source order."""
        if not 0 <= lead < self.links.shape[0]:
            raise ValueError("invalid lead")
        if scores.shape != (self.links.shape[0],) or not np.isfinite(scores).all():
            raise ValueError("expected one finite score per source")
        order = np.argsort(-scores, kind="stable")
        seeds = order[:8]
        mass = 1.0 / np.arange(1, len(seeds) + 1)

        def priority(values):
            ranking = order[np.argsort(-values[order], kind="stable")]
            return -np.argsort(ranking)

        edges = titles[seeds].astype(bool).astype(float)
        routes = self.links[seeds]
        masked = routes - routes.multiply(edges)
        return dict(route=priority(mass @ routes),
                    multi_title=-np.argsort(title_order(scores, titles)),
                    masked=priority(mass @ masked),
                    lead_only=priority(self.links.getrow(lead).toarray().ravel()),
                    permuted=priority(mass @ self.links[self.permutation[seeds]]))


def expansion(lists, missing):
    """Post-hoc comparison of eight extra proposals outside two independent lists."""
    pool = set(lists["early_titles"][:8]) | set(lists["direct"][:8])
    result = dict(pool_size=len(pool), outside=len(missing - pool))
    for name, order in lists.items():
        extra = [i for i in order if i not in pool][:8]
        result[name] = len(missing - pool - set(extra))
    return result


def audit_routes(panel, records):
    """Join to embedding_verified_frontier.csv by panel and ordinal."""
    for i, record in enumerate(records):
        if record is None:
            continue
        row = dict(panel=panel, ordinal=i)
        extra = record.get("expansion", {})
        for key in ("pool_size", "outside", "title_reachable"):
            row[key] = extra.get(key, "")
        for name in ("route", "lead_only", "permuted", "multi_title", "masked"):
            for key in ("full", "calls", "spent", "off_support"):
                row[name + "_" + key] = int(record[name][key])
        for name in ("route", "lead_only", "permuted", "multi_title", "masked",
                     "early_titles", "direct", "question_first", "follow_first"):
            row[name + "_left"] = extra.get(name, "")
        yield row
