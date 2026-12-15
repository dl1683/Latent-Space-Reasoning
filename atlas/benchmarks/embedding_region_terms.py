"""Query-sensitive region cues without scanning individual source scores."""
import numpy as np
from scipy import sparse

from atlas.chunk import tokenize_generic


class RegionTerms:
    """Attach a sparse region-by-term table to a fitted Regions overview."""

    def __init__(self, regions, associations):
        bank = regions._bank
        if bank._binding is not associations._binding:
            raise ValueError("expected a shared map")
        bank._binding.validate()
        self._regions = regions
        self._vocab = associations._vocab
        self._terms = associations._terms
        self._idf = associations._idf
        self._sizes = np.array([len(g) for g in regions._groups])
        members = np.concatenate(regions._groups)
        pool = sparse.csr_matrix((np.ones(len(members), dtype=np.int32),
                                  (np.repeat(np.arange(len(self._sizes)), self._sizes), members)))
        self._counts = (pool @ associations._incidence.astype(np.int32)).tocsc()
        bank._binding.validate()

    @property
    def array_bytes(self):
        c = self._counts
        return c.data.nbytes + c.indices.nbytes + c.indptr.nbytes + self._sizes.nbytes

    def _signals(self, question):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("expected a nonempty question")
        tokens = list(dict.fromkeys(t for t in tokenize_generic(question) if t in self._vocab))
        ids = [self._vocab[t] for t in tokens]
        counts = self._counts[:, ids].toarray()
        # Expected counts condition on region size. Common words contribute
        # only when unusually concentrated in a particular region.
        expected = np.outer(self._sizes / self._sizes.sum(), counts.sum(axis=0))
        gain = np.maximum(counts - expected, 0) / np.sqrt(1. + expected)
        return tokens, counts, gain * self._idf[ids]

    @staticmethod
    def _mix(dense, lexical):
        # Add standardized scores. A constant signal casts no vote.
        def standardized(values):
            spread = values.std()
            return (values - values.mean()) / spread if np.ptp(values) and spread else np.zeros_like(values)
        return standardized(dense) + standardized(lexical)

    def describe(self, question, vector, *, limit=8):
        """Relative region order and matching term counts for local planning."""
        if type(limit) is not int or limit < 1:
            raise ValueError("expected a positive limit")
        regions = self._regions
        binding = regions._bank._binding
        binding.validate()
        dense = regions._scores(vector)
        tokens, counts, _ = self._signals(question)
        scores = self._mix(dense, (counts > 0).sum(axis=1))
        order = np.argsort(-scores, kind="stable") if np.ptp(scores) else ()
        rows = []
        for i in order[:limit]:
            matches = [dict(term=t, sources=int(counts[i, j]),
                            regions=int(np.count_nonzero(counts[:, j])))
                       for j, t in enumerate(tokens) if counts[i, j]]
            rows.append(dict(region=int(i), sources=int(self._sizes[i]),
                             matches=matches, cosine=float(dense[i]), score=float(scores[i])))
        binding.validate()
        return dict(snapshot=binding.digest, regions=rows)

    def connections(self, left, right, *, question="", limit=6):
        """Shared terms enriched in both regions, excluding the query vocabulary."""
        binding = self._regions._bank._binding
        binding.validate()
        if (left == right or type(limit) is not int or limit < 1
                or any(type(i) is not int or not 0 <= i < len(self._sizes) for i in (left, right))):
            raise ValueError("expected two different regions and a positive limit")
        excluded = set(tokenize_generic(question))
        counts = self._counts[[left, right]].toarray().astype(float)
        total = np.asarray(self._counts.sum(axis=0)).ravel()
        expected = np.outer(self._sizes[[left, right]] / self._sizes.sum(), total)
        scores = ((counts - expected) / np.sqrt(1 + expected)).min(axis=0) * self._idf
        candidates = [j for j in np.flatnonzero(scores > 0) if self._terms[j] not in excluded]
        order = sorted(candidates, key=lambda j: (-scores[j], self._terms[j]))[:limit]
        shared = [dict(term=self._terms[j], left=int(counts[0, j]), right=int(counts[1, j]),
                       total=int(total[j])) for j in order]
        binding.validate()
        return dict(snapshot=binding.digest, regions=[left, right], shared=shared)

    def controls(self, question, vector):
        """Offline comparison with the same membership and query in every arm."""
        regions = self._regions
        regions._bank._binding.validate()
        dense = regions._scores(vector)
        _, counts, gains = self._signals(question)
        lexical = gains.sum(axis=1)
        presence = (counts > 0).sum(axis=1)
        scores = dict(dense=dense, lexical=lexical, mixed=self._mix(dense, lexical),
                      presence=presence, union=self._mix(dense, presence),
                      wrong_presence=self._mix(dense, np.roll(presence, len(dense) // 2)),
                      wrong=self._mix(dense, np.roll(lexical, len(dense) // 2)))
        regions._bank._binding.validate()
        return {k: tuple(np.argsort(-v, kind="stable").tolist()) if np.ptp(v) else ()
                for k, v in scores.items()}
