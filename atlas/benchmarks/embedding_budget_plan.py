"""Fixed-lead budget planning for a frozen hybrid request.

See embedding_map_session.md for the opt-in Request.allocate API. Solve
the additive problem exactly by keeping nondominated byte/utility pairs
at each call count. The first affordable span is mandatory. Remaining
candidates include original budget skips. Keep each span at most once.
Utility is per pointer, so multiple spans of a source can receive credit.
More short passages may outscore one long but indispensable passage.

Run compare(bank, request, vector, paths) on the same restored 8B hybrid
requests as embedding_map_reach. Save traces privately. Pass dictionaries
of {arm: trace.opened} to embedding_hybrid_controls.assess with prefixes
2, 4 and 8. All 720 base sequences matched the previous session. These
are reused TRAIN questions. No extra query encoding or candidate search.

Pack uses final hybrid scores including link votes. The other experimental
arms add 1/(4 + one-based rank) among non-lead spans by query alignment
or residual alignment on compressed source codes. For residual subtract
the projection of the rotated centered query onto the unit lead code.
Shifted moves lead affinities by half the tail length. All arms retain
the lead and use the original eight-call, 3072-byte caps. Independent is
the earlier raw_linked comparator on its own original ranking.

                    Prose /560                           Code /160
               Two  Four  Full  W/L vs base  Calls  Bytes      Two  Full
    Base       237   402   466       -       4197  1465330     123   151
    Pack       235   392   454     4/16      4436  1445818     123   150
    Query      228   373   447     7/26      4449  1460087     134   154
    Residual   263   392   454    11/23      4458  1461927     133   154
    Shifted    223   373   451    13/28      4454  1455741     132   152
    Independent 241   400   470     9/5       4213  1454448     119   148

Pack changed 199 prose sets. It used 239 more calls while dropping 12
net completions. Residual improved the first two reads but lost full
sets on 2Wiki (404 vs 417), gaining one on MuSiQue (50 vs 49). On code
query won three and lost zero vs base, using 353304 vs 362088 bytes.
That is weak evidence for transfer. Exact optimization of the additive
score does not guarantee a complete evidence set. Keep the original
session default. These controls can test reader-supplied utilities
separately from discovery or answer generation.
"""
from dataclasses import dataclass, field

import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_source_map import BinaryRows, rotate
from atlas.benchmarks.verified_opens import OpenLedger, read_ranked


def pack(sizes, values, calls, budget):
    """Exact additive knapsack with a separate frontier per number of reads."""
    if (type(calls) is not int or type(budget) is not int or min(calls, budget) < 0
            or len(sizes) != len(values) or any(n <= 0 for n in sizes)
            or any(not np.isfinite(v) or v <= 0 for v in values)):
        raise ValueError("expected positive costs and values and nonnegative limits")
    front = [{} for _ in range(min(calls, len(sizes)) + 1)]
    front[0][0] = (0., ())
    for i, (size, value) in enumerate(zip(sizes, values)):
        for n in range(min(i + 1, len(front) - 1), 0, -1):
            table = front[n]
            for used, (score, chosen) in front[n - 1].items():
                cost = used + size
                if cost <= budget and (cost not in table or table[cost][0] < score + value):
                    table[cost] = score + value, (*chosen, i)
            best = -1.
            for cost in sorted(table):
                if table[cost][0] <= best:
                    del table[cost]
                else:
                    best = table[cost][0]
    return max((score, -cost, chosen) for table in front
               for cost, (score, chosen) in table.items())[2]


def _select(first, tail, costs, weights, calls, budget):
    keep = [i for i, w in enumerate(weights) if w > 0]
    chosen = pack([costs[i] for i in keep], [weights[i] for i in keep], calls, budget)
    ids = sorted((keep[i] for i in chosen), key=lambda i: -weights[i])
    return (first, *(tail[i] for i in ids))


@dataclass(frozen=True)
class BudgetPlan:
    """A fixed subset of one frozen request. Values are utilities supplied by the reader."""
    _request: object = field(repr=False)
    _order: tuple = field(repr=False)
    _values: tuple = field(repr=False)

    def describe(self):
        report = self._request.describe()
        schedule = {p: i for i, p in enumerate(self._order, 1)}
        for detail, meta, value in zip(self._request.preview._details, report["candidates"],
                                       self._values, strict=True):
            meta["original_read"] = meta["read"]
            meta["original_skip"] = meta["skip"]
            meta["utility"] = value
            meta["read"] = schedule.get(detail[0])
            meta["skip"] = None if meta["read"] else "not_selected"
        report["planned_calls"] = len(self._order)
        report["planned_bytes"] = sum(p.byte_end - p.byte_start for p in self._order)
        return report

    def read(self, ledger, *, stream=False, stop=None):
        validate = self._request.preview._validator(ledger)
        return read_ranked(ledger, self._request.question, lambda _: self._order,
                           validate=validate, stream=stream, stop=stop)

    def record(self, ledger, *, stop=None):
        return self._request.record(ledger, replan=lambda *_: self._order[1:], stop=stop)


def allocate(request, score):
    """Call a local reader once with question and candidate metadata. Always keep the lead."""
    report = request.describe()
    rows = report["candidates"]
    lead = next((i for i, r in enumerate(rows) if r["read"] == 1), None)
    if lead is None:
        return BudgetPlan(request, (), (0.,) * len(rows))
    values = tuple(float(v) for v in score(request.question, tuple(rows)))
    request.preview._binding.validate()
    if len(values) != len(rows) or any(not np.isfinite(v) or v < 0 for v in values):
        raise ValueError("expected a finite nonnegative utility per candidate")
    pointers = tuple(row[0] for row in request.preview._details)
    first = pointers[lead]
    tail = pointers[:lead] + pointers[lead+1:]
    order = _select(first, tail, [p.byte_end - p.byte_start for p in tail],
                    values[:lead] + values[lead+1:], report["max_calls"] - 1,
                    report["max_bytes"] - (first.byte_end - first.byte_start))
    request.preview._binding.validate()
    return BudgetPlan(request, order, values)


def plans(bank, request, vector):
    """Keep the original first read and consider every other proposed span."""
    if bank._binding is not request.preview._binding or not isinstance(bank.table, BinaryRows):
        raise ValueError("expected a bound binary map")
    report = request.describe()
    rows = report["candidates"]
    if any(r["final_score"] is None for r in rows):
        raise ValueError("expected hybrid scores")
    initial = tuple(row[0] for row in request.preview._details)
    base = tuple(p for p, r in zip(initial, rows, strict=True) if r["read"] is not None)
    result = dict.fromkeys(("base", "pack", "query", "residual", "shifted"), base)
    if len(initial) < 2 or not base or report["max_calls"] < 2:
        return result
    first = base[0]
    tail = tuple(p for p in initial if p != first)
    costs = [p.byte_end - p.byte_start for p in tail]
    values = np.array([r["final_score"] for p, r in zip(initial, rows, strict=True) if p != first])
    calls = report["max_calls"] - 1
    budget = report["max_bytes"] - (first.byte_end - first.byte_start)
    ids = [bank._source_pos[p.source_id] for p in (first, *tail)]
    x = np.unpackbits(bank.table.codes[ids], axis=1).astype(np.float32) * 2 - 1
    x /= np.sqrt(x.shape[1])
    q = rotate(unit(unit(vector) - bank.center), bank.table.signs)
    scores = x @ q
    similarity = x[1:] @ x[0]
    for name, semantic in (("pack", None), ("query", scores[1:]),
                           ("residual", scores[1:] - scores[0] * similarity),
                           ("shifted", scores[1:] - scores[0] * np.roll(similarity, len(tail) // 2))):
        weights = values.copy()
        if semantic is not None:
            order = np.argsort(-semantic, kind="stable")
            weights[order] += 1 / (5 + np.arange(len(tail)))
        result[name] = _select(first, tail, costs, weights, calls, budget)
    bank._binding.validate()
    return result


def compare(bank, request, vector, paths):
    traces = {}
    for name, order in plans(bank, request, vector).items():
        ledger = OpenLedger(paths, request.preview.max_calls, request.preview.max_bytes)
        pairs, trace = request.record(ledger, replan=None if name == "base" else lambda *_: order[1:])
        if tuple(p for p, _ in pairs) != order or ledger.verified != len(order):
            raise RuntimeError("verified reads differ from budget plan")
        traces[name] = trace
    return traces
