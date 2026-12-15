"""A query-independent, balanced overview of an entire binary 8B map."""
import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_source_map import BinaryRows, rotate


def _split(rows, ids):
    """Six balanced two-means updates with deterministic initial seeds."""
    x = rows[ids]
    a = x[np.argmin(x @ x.mean(axis=0))]
    direction = a - x[np.argmin(x @ a)]
    for _ in range(6):
        order = np.argsort(-(x @ direction), kind="stable")
        left, right = np.array_split(order, 2)
        direction = x[left].mean(axis=0) - x[right].mean(axis=0)
    return ids[left], ids[right]


class Regions:
    """Build once per snapshot. Membership is exclusive and is not evidence."""

    def __init__(self, bank, associations, *, depth=5):
        if not isinstance(bank.table, BinaryRows) or bank._binding is not associations._binding:
            raise ValueError("expected a shared binary map")
        bank._binding.validate()
        n = len(bank.pointers)
        if type(depth) is not int or not 0 <= depth < n.bit_length():
            raise ValueError("expected a depth with at least one source per leaf")
        rows = np.unpackbits(bank.table.codes, axis=1).astype(np.float32)
        rows *= 2
        rows -= 1
        self._bank = bank
        groups = [np.arange(n)]
        for _ in range(depth):
            groups = [child for group in groups for child in _split(rows, group)]
        self._centers = np.stack([rows[g].mean(axis=0) for g in groups])
        self._centers /= np.maximum(np.linalg.norm(self._centers, axis=1, keepdims=True), 1e-12)
        self._groups = []
        self._cues = []
        for group, center in zip(groups, self._centers, strict=True):
            order = np.argsort(-(rows[group] @ center), kind="stable")
            self._groups.append(group[order].astype(np.int32))
            seen = associations._incidence[group].getnnz(axis=0)
            expected = associations._df * (len(group) / n)
            score = (seen - expected) / np.sqrt(1. + expected)
            ids = np.flatnonzero((seen >= 2) & (score > 0))
            cues = sorted(ids, key=lambda j: (-score[j], associations._terms[j]))[:6]
            self._cues.append(tuple((associations._terms[j], int(seen[j])) for j in cues))
        bank._binding.validate()

    @property
    def array_bytes(self):
        return self._centers.nbytes + sum(g.nbytes for g in self._groups)

    def members(self, region):
        """Opening pointers ranked by similarity to the region center."""
        self._bank._binding.validate()
        if type(region) is not int or not 0 <= region < len(self._groups):
            raise ValueError("unknown region")
        return tuple(self._bank.pointers[i] for i in self._groups[region])

    def read(self, region, ledger, *, stop=None, stream=False):
        """Verify examples from one region with a fresh ledger."""
        from atlas.benchmarks.verified_opens import read_ranked

        order = self.members(region)
        return read_ranked(ledger, "region examples", lambda _: order,
                           validate=self._bank._binding.validate, stop=stop, stream=stream)

    def _scores(self, vector):
        if np.shape(vector) != self._bank.center.shape:
            raise ValueError("expected one query vector")
        q = rotate(unit(unit(vector) - self._bank.center), self._bank.table.signs)
        return self._centers @ q

    def route(self, vector):
        """Region IDs in descending relative similarity, empty on a flat result."""
        self._bank._binding.validate()
        scores = self._scores(vector)
        if np.ptp(scores) == 0:
            return ()
        return tuple(np.argsort(-scores, kind="stable").tolist())

    def rank(self, vector, *, visit, limit=16):
        """Score only the selected regions. A flat routing signal scans all rows."""
        from copy import copy

        if (type(visit) is not int or not 1 <= visit <= len(self._groups)
                or type(limit) is not int or limit < 1):
            raise ValueError("expected a valid region count and positive limit")
        bank = self._bank
        order = self.route(vector)
        if not order or visit == len(order):
            return tuple(bank.rank(vector, k=limit))
        ids = np.sort(np.concatenate([self._groups[i] for i in order[:visit]]))
        table = copy(bank.table)
        table.codes = table.codes[ids]
        scores = table.scores(unit(unit(vector) - bank.center))
        selected = ids[np.argsort(-scores, kind="stable")[:limit]]
        bank._binding.validate()
        return tuple(bank.pointers[j] for j in selected)

    def describe(self, vector=None, *, limit=None, examples=2):
        """JSON-ready region list. An encoded question changes the order only."""
        binding = self._bank._binding
        binding.validate()
        if limit is None:
            limit = len(self._groups)
        if type(limit) is not int or limit < 1 or type(examples) is not int or examples < 0:
            raise ValueError("expected positive limit and nonnegative example count")
        scores = None if vector is None else self._scores(vector)
        order = range(len(self._groups)) if scores is None else np.argsort(-scores, kind="stable")
        flat = scores is not None and np.ptp(scores) == 0
        if flat:
            order = ()
        regions = []
        for i in order[:limit]:
            ids = self._groups[i]
            terms = [dict(term=t, sources=count) for t, count in self._cues[i]]
            pointers = [self._bank.pointers[j].to_dict() for j in ids[:examples]]
            regions.append(dict(region=int(i), sources=len(ids), terms=terms, examples=pointers,
                                cosine=None if scores is None else float(scores[i])))
        binding.validate()
        return dict(snapshot=binding.digest, sources=len(self._bank.pointers),
                    total_regions=len(self._groups), flat=bool(flat), regions=regions)
