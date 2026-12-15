"""In-memory two-order joint 8B reader for one live Atlas generation."""
import numpy as np

from atlas.benchmarks.embedding_map_session import MapSession
from atlas.benchmarks.embedding_two_leads import linked_order
from atlas.benchmarks.native_facet_framing import frame
from atlas.benchmarks.native_facet_navigation import facets
from atlas.benchmarks.native_facet_panel import QUERY
from atlas.benchmarks.native_facet_reads import acquire, promotion
from atlas.benchmarks.native_session import _embedding_pointers


class JointSession:
    """Caller supplies admitted framed callbacks. Refit after any corpus change."""

    def __init__(self, atlas, directory, data, tokenizer, independent, capture, *, boundary_limit):
        if boundary_limit is None:
            raise ValueError("predeclare the boundary limit")
        bank, search, pointers, views, _, errors, drift = acquire(
            atlas, directory, data, tokenizer, independent, capture,
            framed=True, boundary_limit=boundary_limit)
        self._bank, self._search, self._pointers = bank, search, pointers
        self._tokenizer, self._encode = tokenizer, independent
        self._orders = tuple(tuple(x.detach().float().cpu().numpy().copy() for x in arm)
                             for arm in (views.joint_forward, views.joint_reverse))
        self.row_bytes = sum(x.nbytes for order in self._orders for x in order)
        self.errors, self.drift = tuple(errors), drift
        bank._binding.validate()

    def plan(self, question, *, max_calls=4, max_bytes=2048):
        """Encode just the question. No file opens or earlier query state."""
        self._bank._binding.validate()
        if (type(max_calls) is not int or type(max_bytes) is not int
                or max_calls < 0 or max_bytes < 0):
            raise ValueError("invalid read limits")
        ids, pos = frame(self._tokenizer, question, system=QUERY)
        if len(ids) > 128:
            raise ValueError("question exceeds query cap")
        pooled, content = self._encode(((ids, pos),), True)
        vector, = pooled
        rows, = content
        if rows.shape != (len(pos), 4096):
            raise ValueError("inconsistent query content alignment")
        session = MapSession(self._bank, lambda _: vector, search=self._search)
        request = session.plan(question, max_calls=max_calls, max_bytes=max_bytes)
        linked = linked_order(self._bank, request, vector)
        forward, reverse = (facets(rows, order) for order in self._orders)
        self._bank._binding.validate()
        return JointRequest(linked, self._pointers, (forward + reverse) / 2)


class JointRequest:
    """The original plan is available for an explicit same-budget control."""

    def __init__(self, linked, pointers, scores):
        pointers = tuple(pointers)
        binding = linked.preview._binding
        binding.validate()
        if pointers != _embedding_pointers(binding):
            raise ValueError("expected all canonical active pointers")
        scores = np.array(scores, dtype=np.float64, copy=True)
        if (scores.ndim != 2 or scores.shape[0] != len(pointers) or not scores.shape[1]
                or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()):
            raise ValueError("expected aligned facet affinities")
        self.linked, self._pointers, self._scores = linked, pointers, scores

    def describe(self, *, limit=8):
        """Advisory affinities and additional coverage beyond scheduled reads."""
        if type(limit) is not int or limit < 1:
            raise ValueError("expected positive limit")
        report = self.linked.describe()
        candidates = {detail[0]: row for detail, row in zip(
            self.linked.preview._details, report["candidates"], strict=True)}
        scheduled = [i for i, p in enumerate(self._pointers)
                     if p in candidates and candidates[p]["read"] is not None]
        covered = self._scores[scheduled].max(axis=0, initial=0.)
        gain = np.maximum(self._scores - covered, 0.).mean(axis=1)
        values = self._scores.mean(axis=1)

        def describe_row(i):
            p = self._pointers[i]
            candidate = candidates.get(p, {})
            return dict(pointer=p.to_dict(), affinity=float(values[i]), additional_affinity=float(gain[i]),
                        planned_read=candidate.get("read"), skip=candidate.get("skip", "not_ranked"),
                        outside_plan=candidate.get("read") is None)

        report["joint"] = [describe_row(i) for i in np.argsort(-values, kind="stable")[:limit]]
        order = np.argsort(-gain, kind="stable")
        report["joint_alternatives"] = [describe_row(i) for i in order[:limit] if gain[i] > 0]
        self.linked.preview._binding.validate()
        return report

    def record(self, ledger, *, stop=None, experimental_promotion=False):
        """Keep the linked plan by default. Opt in only to reproduce the pilot."""
        if type(experimental_promotion) is not bool:
            raise TypeError("expected boolean experimental_promotion")
        replan = promotion(self.linked, self._pointers, self._scores) if experimental_promotion else None
        return self.linked.record(ledger, replan=replan, stop=stop)
