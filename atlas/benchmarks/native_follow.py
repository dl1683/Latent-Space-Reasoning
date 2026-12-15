"""Optional in-process follow-up for a verified public Atlas generation.

Compile during ingestion, then rank other sources from an active pointer.
Token membership and weighted postings are retained, not original byte spans.
Focus is a bag of words, not a claim about their position or adjacency.
"""
from collections import Counter
from hashlib import sha256

import numpy as np
from scipy import sparse

from atlas.chunk import tokenize_generic
from atlas.snapshot import Pointer


def _destinations(streams, cross, idf, *, controls=False):
    """Weight occurrences by their left context across the entire corpus.

    Reward predecessors followed once each by many rare terms. Normalize by
    sqrt(frequency + 1) so an isolated bigram has little support. Store the
    strongest occurrence per term per span. No labels, queries or syntax rules.
    """
    pairs = Counter((a, b) for seq in streams for a, b in zip(seq, seq[1:]))
    totals, distinct = Counter(), Counter()
    for (a, b), count in pairs.items():
        totals[a] += count
        if count == 1:
            distinct[a] += idf[b] ** 2
    strength = np.array([distinct[i] / np.sqrt(totals[i] + 1) for i in range(len(idf))])
    top = int(strength.argmax())
    dest = sparse.lil_matrix((len(streams), len(idf)))
    if controls:
        without = sparse.lil_matrix(dest.shape)
        only = sparse.lil_matrix(dest.shape)
    for i, seq in enumerate(streams):
        for a, b in zip(seq, seq[1:]):
            if cross[b]:
                value = strength[a] ** 2 * idf[b] / pairs[a, b]
                dest[i, b] = max(dest[i, b], value)
                if not controls:
                    continue
                if a == top:
                    only[i, b] = idf[b]
                else:
                    without[i, b] = max(without[i, b], value)
    if not controls:
        return dest.tocsr()
    return {"roles": dest.tocsr(), "drop_top": without.tocsr(), "top_only": only.tocsr()}, top


class FollowIndex:
    """Private, read-only companion to NativeSession. Call via session.follow."""

    def __init__(self, pointers, sources):
        self.pointers = tuple(pointers)
        self.positions = {p.unit_id: i for i, p in enumerate(self.pointers)}
        self.vocab = {}
        streams, rows, cols, values = [], [], [], []
        owner, shared = {}, set()
        for i, p in enumerate(self.pointers):
            span = sources[p.source_id][p.byte_start:p.byte_end]
            if sha256(span).hexdigest() != p.sha256:
                raise ValueError("span does not match the active pointer")
            seq = [self.vocab.setdefault(t, len(self.vocab)) for t in tokenize_generic(span.decode())]
            streams.append(seq)
            for term, count in Counter(seq).items():
                if owner.setdefault(term, p.source_id) != p.source_id:
                    shared.add(term)
                rows.append(i)
                cols.append(term)
                values.append(float(count))
        n, width = len(streams), len(self.vocab)
        if not n or not width:
            raise ValueError("expected active spans containing indexable terms")
        cross = np.zeros(width, dtype=bool)
        cross[list(shared)] = True
        bm = sparse.csr_matrix((values, (rows, cols)), shape=(n, width))
        idf = np.log((n + 1) / (bm.getnnz(axis=0) + .5))
        lengths = bm.sum(axis=1).A1
        norm = np.repeat(.25 + .75 * lengths / lengths.mean(), np.diff(bm.indptr))
        bm.data = idf[bm.indices] * 2.2 * bm.data / (bm.data + 1.2 * norm)
        self.lexical = bm
        self.directional = _destinations(streams, cross, idf)

    def rank(self, pointer: Pointer, focus: str | None, method: str, k: int):
        if type(k) is not int or k < 1 or method not in ("lexical", "directional"):
            raise ValueError("expected a positive k and lexical or directional method")
        if not isinstance(pointer, Pointer):
            raise TypeError("expected an Atlas pointer")
        pos = self.positions.get(pointer.unit_id)
        if pos is None or pointer != self.pointers[pos]:
            raise ValueError("pointer does not match this generation")
        terms = self.lexical.getrow(pos).indices
        if focus is not None:
            selected = {self.vocab.get(t) for t in tokenize_generic(focus)}
            if not selected or not selected.issubset(set(terms)):
                raise ValueError("focus must contain only terms from this span")
            terms = sorted(selected)
        matrix = self.lexical if method == "lexical" else self.directional
        scores = matrix[:, terms].sum(axis=1).A1
        result = []
        for i in np.argsort(-scores, kind="stable"):
            if scores[i] <= 0 or len(result) == k:
                break
            candidate = self.pointers[i]
            if candidate.source_id != pointer.source_id:
                result.append(candidate)
        return tuple(result)
