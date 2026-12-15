"""Private corpus vocabulary for a bound 8B map and lexical companion."""
import numpy as np
from scipy import sparse

from atlas.chunk import tokenize_generic


class Associations:
    """Find terms shared by distinct proposed sources and unseen destinations."""

    def __init__(self, bank, search):
        if bank._binding is not search._binding:
            raise ValueError("expected matching map and search")
        self._binding = bank._binding
        self._binding.validate()
        index = search._index
        self._pointers = index.pointers
        self._source = bank._source_pos
        self._owners = np.array([self._source[p.source_id] for p in index.pointers])
        self._terms = tuple(sorted(index.vocab, key=index.vocab.get))
        self._vocab = index.vocab
        self._spans = index.lexical
        rows = np.arange(len(self._owners))
        pool = sparse.csr_matrix((np.ones(len(rows)), (self._owners, rows)),
                                 shape=(len(self._source), len(rows)))
        self._incidence = (pool @ self._spans).sign()
        self._df = self._incidence.getnnz(axis=0)
        self._idf = np.log((len(self._source) + 1) / (self._df + 1))
        self._binding.validate()

    def rank(self, request, *, terms=8, limit=8, weighting="map"):
        """Outside pointers for a harness to consider in Request.record's replan."""
        return self._project(request, terms, limit, weighting)[1]

    def suggest(self, request, *, terms=8, limit=8, weighting="map"):
        """Return a JSON-ready local vocabulary and distinct outside span pointers.

        Map and search weight the same source set by reciprocal raw and lexical
        rank respectively, with zero for missing ranks. Uniform uses every
        source. Each shared term must extend beyond the entire initial plan.
        """
        return self._project(request, terms, limit, weighting)[0]

    def _project(self, request, terms, limit, weighting):
        self._binding.validate()
        if request.preview._binding is not self._binding:
            raise ValueError("expected a request from this map")
        if weighting not in ("map", "search", "uniform"):
            raise ValueError("unknown weighting")
        if any(type(k) is not int or k < 1 for k in (terms, limit)):
            raise ValueError("expected positive limits")
        weights = {}
        for p, raw, _, lexical, *_ in request.preview._details:
            i = self._source[p.source_id]
            rank = {"map": raw, "search": lexical, "uniform": 1}[weighting]
            weights[i] = max(weights.get(i, 0.), 1. / rank if rank else 0.)
        ids = list(weights)
        x = self._incidence[ids]
        w = np.array(list(weights.values()))
        witnesses = x[w > 0].getnnz(axis=0)
        outside = self._df - x.getnnz(axis=0)
        scores = (x.T @ w) * self._idf
        scores[(witnesses < 2) | (outside == 0)] = 0.
        for token in tokenize_generic(request.question):
            if token in self._vocab:
                scores[self._vocab[token]] = 0.
        active = np.flatnonzero(scores > 0)
        selected = sorted(active, key=lambda j: (-scores[j], self._terms[j]))[:terms]
        summary = [dict(term=self._terms[j], witnesses=int(witnesses[j]),
                        outside=int(outside[j]), weight=float(scores[j])) for j in selected]
        suggestions, order = [], []
        if selected:
            spans = self._spans[:, selected]
            postings = spans.tocsc()
            for j, entry in enumerate(summary):
                evidence = {}
                for i in postings.indices[postings.indptr[j]:postings.indptr[j + 1]]:
                    owner = self._owners[i]
                    if weights.get(owner, 0.) > 0:
                        evidence.setdefault(owner, self._pointers[i])
                best = sorted(evidence, key=lambda key: -weights[key])[:2]
                entry["examples"] = [evidence[key].to_dict() for key in best]
            relevance = spans @ scores[selected]
            seen = set(ids)
            for i in np.argsort(-relevance, kind="stable"):
                if relevance[i] <= 0 or len(suggestions) == limit:
                    break
                if self._owners[i] in seen:
                    continue
                seen.add(self._owners[i])
                order.append(self._pointers[i])
                matched = [self._terms[selected[j]] for j in sorted(spans.getrow(i).indices)]
                suggestions.append(dict(pointer=self._pointers[i].to_dict(), terms=matched,
                                        score=float(relevance[i])))
        self._binding.validate()
        report = dict(snapshot=self._binding.digest, weighting=weighting, terms=summary,
                      suggestions=suggestions)
        return report, tuple(order)


def assess_terms(data, questions, labels, changed, reports):
    """Offline only. Look for unasked terms in annotated bytes across sources."""
    from collections import Counter

    totals = Counter()
    scores = {}
    for q, label, row in zip(questions, labels, reports, strict=True):
        if not label or not row or (scores and row.keys() != scores.keys()):
            raise ValueError("expected matched reports and labels")
        totals["questions"] += 1
        shared = Counter()
        if not changed.intersection(label):
            for s, spans in label.items():
                tokens = set()
                for a, b in spans:
                    tokens.update(tokenize_generic(data[s][a:b].decode()))
                shared.update(tokens)
        targets = {t for t, count in shared.items() if count >= 2} - set(tokenize_generic(q))
        totals["eligible"] += bool(targets)
        totals["terms"] += len(targets)
        hits = {}
        for name, report in row.items():
            counts = scores.setdefault(name, Counter())
            terms = [item["term"] for item in report["terms"]]
            hits[name] = bool(targets.intersection(terms))
            counts["hit"] += hits[name]
            counts["first"] += bool(terms and terms[0] in targets)
            counts["recovered"] += len(targets.intersection(terms))
            counts["suggested"] += len(terms)
        for name, hit in hits.items():
            for other, rival in hits.items():
                if name != other:
                    scores[name]["win_" + other] += hit and not rival
    return totals, scores
