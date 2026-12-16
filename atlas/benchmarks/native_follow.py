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
    counts = [Counter(zip(seq, seq[1:])) for seq in streams]
    return _pair_destinations(counts, cross, idf, controls=controls)


def _pair_destinations(counts, cross, idf, *, controls=False):
    pairs = Counter()
    for row in counts:
        pairs.update(row)
    totals, distinct = Counter(), Counter()
    for (a, b), count in pairs.items():
        totals[a] += count
        if count == 1:
            distinct[a] += idf[b] ** 2
    strength = np.array([distinct[i] / np.sqrt(totals[i] + 1) for i in range(len(idf))])
    top = int(strength.argmax())
    dest = sparse.lil_matrix((len(counts), len(idf)))
    if controls:
        without = sparse.lil_matrix(dest.shape)
        only = sparse.lil_matrix(dest.shape)
    for i, row in enumerate(counts):
        for a, b in row:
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


def span_stats(span):
    """Term counts, first positions and pair counts in span-local coordinates."""
    words = tokenize_generic(span.decode())
    first = {}
    for position, word in enumerate(words, 1):
        first.setdefault(word, position)
    ids = {word: i for i, word in enumerate(first)}
    seq = [ids[word] for word in words]
    terms = [(word, count, first[word]) for word, count in Counter(words).items()]
    pairs = [(a, b, count) for (a, b), count in Counter(zip(seq, seq[1:])).items()]
    return terms, pairs


class FollowIndex:
    """Private, read-only companion to NativeSession. Call via session.follow."""

    def __init__(self, pointers, sources):
        def read(p):
            span = sources[p.source_id][p.byte_start:p.byte_end]
            if sha256(span).hexdigest() != p.sha256:
                raise ValueError("span does not match the active pointer")
            return span_stats(span)

        self._compile(tuple(pointers), read)

    @classmethod
    def from_stats(cls, pointers, lookup):
        obj = cls.__new__(cls)
        obj._compile(tuple(pointers), lookup)
        return obj

    def _compile(self, pointers, lookup):
        self.pointers = pointers
        self.positions = {p.unit_id: i for i, p in enumerate(self.pointers)}
        self.vocab = {}
        firsts, counts, rows, cols, values = [], [], [], [], []
        owner, shared = {}, set()
        for i, p in enumerate(self.pointers):
            terms, pairs = lookup(p)
            ids = [self.vocab.setdefault(word, len(self.vocab)) for word, _, _ in terms]
            counts.append({(ids[a], ids[b]): count for a, b, count in pairs})
            first = {}
            for term, (_, count, position) in zip(ids, terms, strict=True):
                first[term] = position
                if owner.setdefault(term, p.source_id) != p.source_id:
                    shared.add(term)
                rows.append(i)
                cols.append(term)
                values.append(float(count))
            firsts.append(first)
        n, width = len(pointers), len(self.vocab)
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
        self.early = bm.copy()
        for i, first in enumerate(firsts):
            start, end = bm.indptr[i:i + 2]
            self.early.data[start:end] /= np.sqrt([first[t] for t in bm.indices[start:end]])
        self.directional = _pair_destinations(counts, cross, idf)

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


def _features(x, vocab, *, grams):
    """Build a sparse entry representation from the scrubbed vocabulary."""
    def parts(word):
        for part in word.casefold().split("_"):
            if not part:
                continue
            if grams:
                padded = "^" + part + "$"
                yield from (padded[i:i + 3] for i in range(len(part)))
            else:
                yield part

    features, rows, cols = {}, [], []
    for word, j in vocab.items():
        for item in parts(word):
            rows.append(j)
            cols.append(features.setdefault(item, len(features)))
    transform = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                  shape=(len(vocab), len(features)))
    counts = x @ transform
    weights = np.log((x.shape[0] + 1) / (counts.getnnz(axis=0) + .5))
    counts.data = (1 + np.log(counts.data)) * weights[counts.indices]
    lengths = np.sqrt(counts.multiply(counts).sum(1).A1)
    matrix = sparse.diags(1 / np.maximum(lengths, 1e-9)) @ counts

    def score(query):
        q = np.zeros(len(features))
        for word in tokenize_generic(query):
            for item in parts(word):
                if item in features:
                    q[features[item]] = 1
        return matrix @ (q * weights)

    return score


class PhraseGraph:
    """Sparse cross-source routing table, built once from authorized spans.

    Score a link by shared uncommon token sequences, favoring phrases early
    in the destination. Retain at most 32 outgoing weights per span. No
    phrases, raw text or question-specific pools persist in the graph.
    """

    def __init__(self, index, sources, *, unigrams=False):
        self.index = index

        def streams():
            for p in index.pointers:
                span = sources[p.source_id][p.byte_start:p.byte_end]
                if sha256(span).hexdigest() != p.sha256:
                    raise ValueError("phrase graph source changed")
                yield tokenize_generic(span.decode())

        x = self.active(self.features(streams(), len(index.pointers), unigrams=unigrams))
        self.links = self.score_rows(x, index.sources)

    @staticmethod
    def features(streams, n, *, unigrams=False):
        """Compile phrase occurrences in source order."""
        vocab, columns, values, offsets = {}, [], [], [0]
        for tokens in streams:
            seen = set()
            for j in range(len(tokens)):
                for width in range(1, min(1 if unigrams else 4, len(tokens) - j) + 1):
                    phrase = tuple(tokens[j:j + width])
                    if phrase not in seen:
                        seen.add(phrase)
                        columns.append(vocab.setdefault(phrase, len(vocab)))
                        values.append((1 + j) ** -.75)
            offsets.append(len(columns))
        return sparse.csr_matrix((values, columns, offsets), shape=(n, len(vocab)))

    @staticmethod
    def active(x):
        n = x.shape[0]
        df = x.getnnz(axis=0)
        keep = (df > 1) & (df <= max(4, n // 20))
        return x[:, keep]

    @staticmethod
    def score_rows(x, sources, selected=None):
        """Use global frequencies even when refreshing only some outgoing rows."""
        n = x.shape[0]
        selected = np.arange(n) if selected is None else selected
        targets = x.multiply(np.log((n + 1) / x.getnnz(axis=0)) ** 2).T.tocsr()
        columns, values, offsets = [], [], [0]
        for start in range(0, len(selected), 64):
            block = x[selected[start:start + 64]].sign() @ targets
            block.sort_indices()
            for row in range(block.shape[0]):
                sl = slice(*block.indptr[row:row + 2])
                dest, scores = block.indices[sl], block.data[sl]
                valid = sources[dest] != sources[selected[start + row]]
                dest, scores = dest[valid], scores[valid]
                order = np.argsort(-scores, kind="stable")[:32]
                weights = scores[order] ** 2
                columns.extend(dest[order])
                values.extend(weights / max(1., weights.sum()))
                offsets.append(len(columns))
        return sparse.csr_matrix((values, columns, offsets), shape=(len(selected), n))

    def rank(self, question, *, shuffled=False):
        """Pool up to eight lexical seeds. Return proposals for verified reads."""
        direct = self.index._scores(question, "bm25")
        seeds = np.argsort(-direct, kind="stable")[:8]
        seeds = seeds[direct[seeds] > 0]
        if not len(seeds):
            return ()
        weights = direct[seeds] ** 3
        if shuffled:
            seeds = np.random.default_rng(42).permutation(len(direct))[seeds]
        scores = (weights / weights.sum()) @ self.links[seeds]
        order = np.argsort(-scores, kind="stable")[:24]
        return tuple(self.index.pointers[i] for i in order if scores[i] > 0)


class NavigationIndex:
    """Public development index. Use bind_navigation for generation checks."""

    def __init__(self, index):
        order = sorted(range(len(index.pointers)), key=lambda i: (
            index.pointers[i].source_id, index.pointers[i].byte_start))
        self._attach(tuple(index.pointers[i] for i in order), index.vocab,
                     index.lexical[order], index.early[order])
        incidence = self.lexical.sign()
        n = len(order)
        sources = self.sources
        # Retain only the strongest cross-source destination per span.
        # Bound the intermediate product even if shared terms are ubiquitous.
        postings = index.directional[order].T.tocsr()
        self.dest = np.full(n, n)
        for start in range(0, n, 64):
            edges = incidence[start:start + 64] @ postings
            edges.sort_indices()
            for offset in range(edges.shape[0]):
                i = start + offset
                left, right = edges.indptr[offset:offset + 2]
                targets = edges.indices[left:right]
                valid = sources[targets] != sources[i]
                if valid.any():
                    self.dest[i] = targets[valid][np.argmax(edges.data[left:right][valid])]

    def _attach(self, pointers, vocab, lexical, early):
        """Reconstruct derived features from the ordered span postings."""
        self.pointers = pointers
        self.positions = {p.unit_id: i for i, p in enumerate(self.pointers)}
        self.sizes = [p.byte_end - p.byte_start for p in self.pointers]
        self.minimum = min(self.sizes)
        self.lexical = lexical
        self.early = early
        self.vocab = vocab
        sources = np.array([p.source_id for p in self.pointers])
        self.sources = sources
        n = len(pointers)
        incidence = self.lexical.sign()
        self.local = _features(incidence, self.vocab, grams=True)
        # Pool the four neighboring spans on either side, within source.
        rows, cols = [], []
        for i in range(n):
            for j in range(max(0, i - 4), min(n, i + 5)):
                if sources[i] == sources[j]:
                    rows.append(i)
                    cols.append(j)
        pool = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        self.region = _features(pool @ incidence, self.vocab, grams=True)

    @classmethod
    def from_compiled(cls, pointers, vocab, lexical, early, dest):
        obj = cls.__new__(cls)
        obj._attach(pointers, vocab, lexical, early)
        obj.dest = dest
        return obj

    def shortlist(self, question, max_bytes, method, linked, *, max_opens=None, ranked=None, _control=None):
        if type(max_bytes) is not int or max_bytes < 1 or type(linked) is not bool:
            raise ValueError("expected a positive byte budget and boolean linked")
        if max_opens is not None and (type(max_opens) is not int or max_opens < 1):
            raise ValueError("expected a positive open limit")
        external = None
        if ranked is not None:
            # Check every candidate, including the tail beyond the read cap.
            unique = {}
            for p in ranked:
                if not isinstance(p, Pointer):
                    raise TypeError("expected Atlas pointers")
                i = self.positions.get(p.unit_id)
                if i is None or self.pointers[i] != p:
                    raise ValueError("pointer does not match this generation")
                unique[i] = None
            external = np.fromiter(unique, dtype=np.intp)
        if method in ("paired", "two_pass"):
            if linked:
                raise ValueError("paired search takes a question without additional directional links")
            order = self._pair_order(question, max_opens, two_pass=method == "two_pass", external=external)
        elif ranked is None:
            scores = self._scores(question, "local" if method is None else method)
            order = np.argsort(-scores, kind="stable")
            order = order[scores[order] > 0]
        else:
            if question is not None or method is not None:
                raise ValueError("use either a ranked pointer sequence or a question and method")
            order = external
        dest = self.dest if _control is None else _control
        chosen = {}
        for i in order:
            for j in (i, dest[i]) if linked else (i,):
                if max_bytes < self.minimum or len(chosen) == max_opens:
                    return tuple(chosen.values())
                if j < len(self.pointers) and j not in chosen and self.sizes[j] <= max_bytes:
                    chosen[j] = self.pointers[j]
                    max_bytes -= self.sizes[j]
        return tuple(chosen.values())

    def _pair_order(self, question, max_opens, *, two_pass=False, control=None, external=None):
        """Find complementary passages for up to eight external or BM25 seeds.

        Reward rare seed terms outside the question and question terms
        missing from the seed. Keep an additive floor on the second factor
        so a bridge can reach a passage with no indexed query words.
        """
        direct = self._scores(question, "bm25")
        if external is None:
            order = np.argsort(-direct, kind="stable")
            order = order[direct[order] > 0]
        else:
            # Keep a latent seed even without a single shared query word.
            # Empty input is an abstention. Never substitute lexical seeds.
            order = external
        if not len(order) or max_opens == 1:
            return order
        seeds = order[:8 if max_opens is None else min(8, max_opens // 2)]
        terms = sorted({self.vocab[w] for w in tokenize_generic(question) if w in self.vocab})
        x = self.lexical
        seed_terms = x[seeds].sign()
        shared = (x[:, terms] @ seed_terms[:, terms].T).toarray()
        residual = np.maximum(direct[:, None] - shared, 0.)
        affinity = (x @ seed_terms.T).toarray() - shared
        affinity[affinity < 1e-8] = 0
        if control == "permuted":
            affinity = affinity[np.random.default_rng(42).permutation(len(direct))]
        scores = affinity * (1 + residual)
        if control == "novel":
            scores = affinity
        elif control == "residual":
            scores = residual
        elif control not in (None, "permuted"):
            raise ValueError("unknown paired control")
        if two_pass:
            # Split the follow-up slots between two distinct objectives for
            # the highest-ranked seeds. No query overlap needed on pass two.
            early = (self.early @ seed_terms.T).toarray() - (self.early[:, terms] @ seed_terms[:, terms].T).toarray()
            early[early < 1e-8] = 0
            first = (len(seeds) + 1) // 2
            second = len(seeds) - first
            scores = np.column_stack((scores[:, :first], early[:, :second]))
            seeds_for_columns = np.concatenate((seeds[:first], seeds[:second]))
        else:
            seeds_for_columns = seeds
        scores[self.sources[:, None] == self.sources[seeds_for_columns]] = 0
        chosen = list(seeds)
        for column in scores.T:
            column[chosen] = 0
            best = int(column.argmax())
            if column[best] > 0:
                chosen.append(best)
        return (*chosen, *order[len(seeds):])

    def _scores(self, question, method):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("expected a nonempty question")
        if method == "bm25":
            terms = sorted({self.vocab[t] for t in tokenize_generic(question) if t in self.vocab})
            scores = self.lexical[:, terms].sum(axis=1).A1
        elif method in ("local", "region"):
            scores = (self.local if method == "local" else self.region)(question)
        else:
            raise ValueError("expected bm25, local or region")
        return scores
