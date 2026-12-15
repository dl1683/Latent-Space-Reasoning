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

    def connections(self, left, right, *, question="", exclude=(), limit=8):
        """Find third sources linking two source IDs via different indexed terms.

        Each term occurs in only one endpoint and is absent from the question.
        Pointers identify spans to verify, possibly two different spans within
        the middle source. A lexical path does not establish a factual relation.
        """
        self._binding.validate()
        if left == right or left not in self._source or right not in self._source:
            raise ValueError("expected two distinct indexed source IDs")
        if type(limit) is not int or limit < 1 or isinstance(exclude, str):
            raise ValueError("expected positive limit and a collection of exclusions")
        blocked = {self._source[s] for s in exclude}
        sides = [self._source[left], self._source[right]]
        blocked.update(sides)
        ignore = {self._vocab[t] for t in tokenize_generic(question) if t in self._vocab}
        x = self._incidence
        a, b = (set(x.getrow(i).indices) for i in sides)
        columns = [sorted(a - b - ignore), sorted(b - a - ignore)]
        weights = np.zeros((x.shape[1], 2))
        for side, ids in enumerate(columns):
            weights[ids, side] = self._idf[ids] ** 2
        scores = x @ weights
        strength = scores.min(axis=1)
        strength[list(blocked)] = 0
        order = np.flatnonzero(strength > 0)
        order = order[np.argsort(-strength[order], kind="stable")[:limit]]

        def witness(owner, term):
            for i in np.flatnonzero(self._owners == owner):
                if self._spans[i, term]:
                    return self._pointers[i].to_dict()
            raise RuntimeError("missing indexed term")

        paths = []
        for mid in order:
            present = set(x.getrow(mid).indices)
            edges = []
            for side, owner in enumerate(sides):
                term = max((j for j in columns[side] if j in present),
                           key=lambda j: self._idf[j])
                edges.append(dict(term=self._terms[term], endpoint=witness(owner, term),
                                  middle=witness(mid, term), score=float(scores[mid, side])))
            paths.append(dict(source_id=edges[0]["middle"]["source_id"],
                              edges=edges, score=float(strength[mid])))
        self._binding.validate()
        return dict(snapshot=self._binding.digest, paths=paths)

    def rank(self, request, *, terms=8, limit=8, weighting="map"):
        """Outside pointers for a harness to consider in Request.record's replan."""
        return self._project(request, terms, limit, weighting)[1]

    def hints(self, request, *, terms=8, weighting="map"):
        """Return only the local planning vocabulary. Skip outside span ranking."""
        selected, *_ = self._selection(request, terms, weighting)
        return tuple(self._terms[j] for j in selected)

    def suggest(self, request, *, terms=8, limit=8, weighting="map"):
        """Return a JSON-ready local vocabulary and distinct outside span pointers.

        Map and search weight the same source set by reciprocal raw and lexical
        rank respectively, with zero for missing ranks. Uniform uses every
        source. Each shared term must extend beyond the entire initial plan.
        """
        return self._project(request, terms, limit, weighting)[0]

    def _selection(self, request, terms, weighting):
        self._binding.validate()
        if request.preview._binding is not self._binding:
            raise ValueError("expected a request from this map")
        if weighting not in ("map", "search", "uniform"):
            raise ValueError("unknown weighting")
        if type(terms) is not int or terms < 1:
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
        self._binding.validate()
        return selected, weights, witnesses, outside, scores

    def _project(self, request, terms, limit, weighting):
        if type(limit) is not int or limit < 1:
            raise ValueError("expected positive limits")
        selected, weights, witnesses, outside, scores = self._selection(request, terms, weighting)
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
            seen = set(weights)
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


def compare_search(bank, search, associations, question, vector, paths):
    """Offline term-only intervention with one LocalSearch per arm.

    Use a cached 8B vector for the original question. No dense pointers,
    heading expansion from the map or model calls enter the search callback.
    The blind control ignores the vector. Return private traces for
    paired attribution against the blind proposal list.
    """
    from atlas.benchmarks.embedding_map_session import MapSession, Request
    from atlas.benchmarks.verified_opens import OpenLedger

    if bank._binding is not search._binding or bank._binding is not associations._binding:
        raise ValueError("expected one generation")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("expected nonempty question")
    session = MapSession(bank, lambda _: vector, search=search)
    blind = session.plan(question, search_only=True)
    _, base = blind.record(OpenLedger(paths, 8, 3072))
    traces = {"blind": base}
    rows = bank.preview(vector, max_calls=8, max_bytes=3072, expand=False)
    donor = Request(question, rows)
    for name in ("map", "uniform"):
        hints = associations.hints(donor, weighting=name)
        prompt = " ".join([question, *hints])
        request = session.plan(prompt, search_only=True)
        _, traces[name] = request.record(OpenLedger(paths, 8, 3072))
    return traces


def grade_search(labels, traces, changed):
    """Grade full coverage and newly verified support beyond blind search."""
    from dataclasses import replace

    from atlas.benchmarks.adaptive_discovery import diagnose
    from atlas.benchmarks.embedding_hybrid_controls import assess

    traces = list(traces)
    labels = list(labels)
    rows = [{name: t.opened for name, t in row.items()} for row in traces]
    _, counts = assess(labels, rows, changed)
    for label, row in zip(labels, traces, strict=True):
        blind = row["blind"]
        for name, t in row.items():
            if (t.calls, t.budget) != (blind.calls, blind.budget):
                raise ValueError("expected matching budgets")
            result = diagnose(label, replace(t, initial=blind.initial), changed)
            counts[name].update(new_sources=result["new_sources"], new_spans=result["new_spans"],
                                calls=len(t.opened),
                                new_complete=int(result["complete"] and result["new_sources"] > 0))
    return counts
