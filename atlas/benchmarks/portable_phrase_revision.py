"""Private in-memory builder for fixed-bank whole-source phrase updates."""
from hashlib import sha256

import numpy as np
from scipy.sparse import csr_matrix

from atlas.benchmarks.native_follow import PhraseGraph
from atlas.chunk import tokenize_generic


def _affected(x, edits):
    """Include even currently inactive phrases that could cross the frequency cutoff."""
    columns = np.unique(x[edits].indices)
    freq = x.getnnz(axis=0)[columns]
    limit = max(4, x.shape[0] // 20)
    touched = columns[(freq > 1) & (freq <= limit + len(edits))]
    return np.flatnonzero(x[:, touched].getnnz(axis=1))


class PhraseState:
    """Keep only in a trusted builder. Token streams and postings are sensitive."""

    def __init__(self, digests, added, *, prior=None):
        self.digests = tuple(digests)
        n = len(self.digests)
        if not n or len(set(self.digests)) != n:
            raise ValueError("expected unique source digests")
        previous = {} if prior is None else prior._tokens
        if set(added) != set(self.digests).difference(previous):
            raise ValueError("supply exactly the new source bodies")
        self._tokens = {}
        for key in self.digests:
            if key in previous:
                self._tokens[key] = previous[key]
            else:
                body = added[key]
                if sha256(body).hexdigest() != key:
                    raise ValueError("source digest mismatch")
                self._tokens[key] = tuple(tokenize_generic(body.decode()))
        self._x = PhraseGraph.features(self._tokens.values(), n)
        active = PhraseGraph.active(self._x)
        kept = [k for k in self.digests if k in previous]
        if (len(previous) != n or kept != [k for k in previous if k in self._tokens]):
            self.links = PhraseGraph.score_rows(active, np.arange(n))
            self.rescored = n
            return
        old = {k: i for i, k in enumerate(previous)}
        new = {k: i for i, k in enumerate(self.digests)}
        removed = [old[k] for k in previous if k not in new]
        fresh = [new[k] for k in added]
        if not fresh:
            self.links, self.rescored = prior.links, 0
            return
        dirty = set(fresh)
        dirty.update(_affected(self._x, fresh))
        dirty.update(new[k] for i in _affected(prior._x, removed)
                     if (k := prior.digests[i]) in new)
        selected = sorted(dirty)
        self.rescored = len(selected)
        changed = PhraseGraph.score_rows(active, np.arange(n), selected)
        replacement = {j: i for i, j in enumerate(selected)}
        remap = np.array([new.get(k, -1) for k in previous])
        columns, values, offsets = [], [], [0]
        for j, key in enumerate(self.digests):
            if j in replacement:
                graph, row = changed, replacement[j]
            else:
                graph, row = prior.links, old[key]
            sl = slice(*graph.indptr[row:row+2])
            ids = graph.indices[sl]
            if j not in replacement:
                ids = remap[ids]
                if np.any(ids < 0):
                    raise RuntimeError("retired target survived invalidation")
            columns.extend(ids)
            values.extend(graph.data[sl])
            offsets.append(len(columns))
        self.links = csr_matrix((values, columns, offsets), shape=(n, n))
