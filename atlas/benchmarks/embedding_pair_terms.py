"""Query a corpus-wide term index for pairs of potentially related spans."""
import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_source_map import BinaryRows
from atlas.chunk import tokenize_generic


class PairIndex:
    """Factorized pair weights over source-term incidence, without a pair table."""

    def __init__(self, bank, associations):
        if not isinstance(bank.table, BinaryRows) or bank._binding is not associations._binding:
            raise ValueError("expected one binary map generation")
        bank._binding.validate()
        self._bank = bank
        self._terms = associations

    def _weights(self, vector):
        bank = self._bank
        bank._binding.validate()
        if np.shape(vector) != bank.center.shape:
            raise ValueError("expected a single query vector")
        scores = bank.table.scores(unit(unit(vector) - bank.center))
        order = np.argsort(-scores, kind="stable")
        weights = np.empty(len(order))
        weights[order] = 1. / np.arange(1, len(order) + 1)
        return weights

    def _report(self, question, weights, limit, mode):
        index = self._terms
        x = index._incidence
        if mode in ("pairs", "average", "sum"):
            mass = x.T @ weights
        if mode in ("pairs", "average", "self"):
            squares = x.T @ (weights ** 2)
        if mode in ("pairs", "average"):
            # Twice the sum of products over distinct unordered source pairs.
            signal = np.sqrt(np.maximum(mass ** 2 - squares, 0))
            if mode == "average":
                n = index._df.astype(float)
                signal /= np.sqrt(np.maximum(n * (n - 1), 1))
        elif mode == "best":
            # Keep just the largest distinct-source product for each term.
            ordered = x[np.argsort(-weights, kind="stable")].tocsc()
            ordered.sort_indices()
            ids = np.flatnonzero(index._df >= 2)
            positions = ordered.indptr[ids]
            a, b = ordered.indices[positions], ordered.indices[positions + 1]
            signal = np.zeros_like(index._idf)
            signal[ids] = 1. / np.sqrt((a + 1.) * (b + 1.))
        elif mode == "uniform":
            signal = index._df
        elif mode == "sum":
            signal = mass
        elif mode == "self":
            signal = np.sqrt(squares)
        else:
            raise ValueError("unknown voting rule")
        scores = signal * index._idf
        scores[index._df < 2] = 0
        for token in tokenize_generic(question):
            if token in index._vocab:
                scores[index._vocab[token]] = 0
        # Stable alphabetical ties, independent of insertion into the vocabulary.
        ids = np.flatnonzero(scores > 0)
        if len(ids) > limit:
            cutoff = np.partition(scores[ids], -limit)[-limit]
            ids = ids[scores[ids] >= cutoff]
        ids = sorted(ids, key=lambda j: (-scores[j], index._terms[j]))[:limit]
        postings = index._spans[:, ids].tocsc()
        terms = []
        for k, j in enumerate(ids):
            witnesses = {}
            for i in postings.indices[postings.indptr[k]:postings.indptr[k + 1]]:
                witnesses.setdefault(index._owners[i], index._pointers[i])
            best = sorted(witnesses, key=lambda i: -weights[i])[:2]
            terms.append(dict(term=index._terms[j], score=float(scores[j]),
                              sources=int(index._df[j]),
                              examples=[witnesses[i].to_dict() for i in best]))
        index._binding.validate()
        return dict(snapshot=index._binding.digest, terms=terms)

    def suggest(self, question, vector, *, limit=8, mode="pairs"):
        """Return private planning hints and paired pointers. No file opens."""
        if type(limit) is not int or limit < 1 or not isinstance(question, str) or not question.strip():
            raise ValueError("expected a question and positive limit")
        return self._report(question, self._weights(vector), limit, mode)

    def compare(self, question, vector):
        """Offline controls with identical vocabulary and pointer selection."""
        weights = self._weights(vector)
        reports = {mode: self._report(question, weights, 8, mode)
                   for mode in ("pairs", "sum", "self", "average", "best", "uniform")}
        reports["wrong"] = self._report(question, np.roll(weights, len(weights) // 2), 8, "pairs")
        return reports

    def read(self, ledger, report, *, rank=1):
        """Check one reported term in both spans with a fresh caller-owned ledger."""
        from atlas.benchmarks.verified_opens import read_ranked
        from atlas.snapshot import Pointer

        binding = self._bank._binding
        binding.validate()
        if report["snapshot"] != binding.digest or type(rank) is not int or rank < 1:
            raise ValueError("expected a current report and positive rank")
        entry = report["terms"][rank - 1]
        a, b = (Pointer(**row) for row in entry["examples"])
        snapshot = binding.pin.payload
        if a.source_id == b.source_id or any(
                p.unit_id not in snapshot.active_ids or snapshot.pointers[p.unit_id] != p
                for p in (a, b)):
            raise ValueError("expected two distinct current sources")
        size = sum(p.byte_end - p.byte_start for p in (a, b))
        order = (a, b) if ledger.max_calls >= 2 and ledger.max_bytes >= size else ()
        pairs = read_ranked(ledger, entry["term"], lambda _: order, validate=binding.validate)
        if any(entry["term"] not in tokenize_generic(raw.decode()) for _, raw in pairs):
            raise ValueError("term missing from reported span")
        return pairs


def grade(data, questions, labels, changed, reports):
    """Offline only. Require the term in both pointed annotated byte overlaps."""
    from collections import Counter, defaultdict
    from atlas.benchmarks.embedding_associations import assess_terms

    totals, terms = assess_terms(data, questions, labels, changed, reports)
    results = defaultdict(Counter)
    for label, row in zip(labels, reports, strict=True):
        def supported(p, term):
            source = p["source_id"]
            for start, end in label.get(source, ()):
                lo, hi = max(start, p["byte_start"]), min(end, p["byte_end"])
                if lo < hi and term in tokenize_generic(data[source][lo:hi].decode()):
                    return True
            return False

        hits = {}
        for mode, report in row.items():
            ranks = []
            for rank, entry in enumerate(report["terms"], 1):
                a, b = entry["examples"]
                if a["source_id"] == b["source_id"]:
                    raise ValueError("expected two distinct sources")
                if changed.intersection(label):
                    continue
                if supported(a, entry["term"]) and supported(b, entry["term"]):
                    ranks.append(rank)
            hits[mode] = bool(ranks)
            counts = results[mode]
            counts["first"] += 1 in ranks
            counts["paired"] += bool(ranks)
            counts["terms"] += len(ranks)
        for mode, hit in hits.items():
            for other, rival in hits.items():
                results[mode]["win_" + other] += hit and not rival
    return totals, {m: dict(c, vocabulary=terms[m]["hit"]) for m, c in results.items()}
