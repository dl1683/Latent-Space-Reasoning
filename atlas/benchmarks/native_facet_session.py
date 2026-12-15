"""In-memory two-order joint 8B reader for one live Atlas generation."""
import numpy as np

from atlas.benchmarks.embedding_map_session import MapSession
from atlas.benchmarks.embedding_two_leads import linked_order
from atlas.benchmarks.native_facet_framing import frame
from atlas.benchmarks.native_facet_navigation import facets
from atlas.benchmarks.native_facet_panel import QUERY
from atlas.benchmarks.native_facet_reads import acquire, promotion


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
        self.linked, self._pointers, self._scores = linked, pointers, scores

    def describe(self, *, limit=8):
        """Static affinities before any read. These can reflect other sources."""
        if type(limit) is not int or limit < 1:
            raise ValueError("expected positive limit")
        report = self.linked.describe()
        initial = {row[0] for row in self.linked.preview._details}
        values = self._scores.mean(axis=1)
        order = np.argsort(-values, kind="stable")[:limit]
        report["joint"] = [dict(pointer=self._pointers[i].to_dict(), affinity=float(values[i]),
                                outside_plan=self._pointers[i] not in initial) for i in order]
        self.linked.preview._binding.validate()
        return report

    def record(self, ledger, *, stop=None):
        """Use the matched replay's single adaptive promotion after two verified opens."""
        return self.linked.record(ledger, replan=promotion(self.linked, self._pointers, self._scores),
                                  stop=stop)
