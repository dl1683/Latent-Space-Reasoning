"""Budgeted read comparison for the 8B map's cross-source suggestions."""
from atlas.benchmarks.embedding_hybrid_second import selector
from atlas.benchmarks.verified_opens import OpenLedger, read_ranked
from atlas.snapshot import Pointer


def _partner(report, lead, remaining):
    for hint in report["terms"]:
        a, b = (Pointer(**item) for item in hint["examples"])
        if lead == b:
            a, b = b, a
        if lead == a and b.byte_end - b.byte_start <= remaining:
            return b
    return None


def _follow(bank, request, fallback, scheduled, report):
    def choose(opened, initial):
        lead, raw = opened[0]
        if len(scheduled) < 2:
            return initial
        source, dest = (bank._source_pos[p.source_id] for p in scheduled[:2])
        links = bank.mentions.links
        if links[source, dest] or links[dest, source]:
            return initial
        remaining = request.preview.max_bytes - len(raw)
        if report is not None:
            partner = _partner(report, lead, remaining)
            if partner is not None:
                return (partner, *initial)
        selected = fallback(request.question, opened[0], scheduled[1:])
        return initial if selected is None else (selected, *scheduled)
    return choose


def compare(index, request, vector, paths):
    """One frozen request. Each policy gets an independent verified ledger."""
    bank = index._bank
    plan = request.preview
    fallback = selector(bank, vector, request)
    scheduled = tuple(row[0] for row, meta in zip(plan._details, request.describe()["candidates"],
                      strict=True) if meta["read"] is not None)
    weights = index._weights(vector)
    reports = {mode: index._report(request.question, weights, 8, mode)
               for mode in ("pairs", "sum", "uniform")}
    plans = {"base": None, "linked": None, **reports}
    results = {}
    for mode, report in plans.items():
        ledger = OpenLedger(paths, plan.max_calls, plan.max_bytes)
        replan = None if mode == "base" else _follow(bank, request, fallback, scheduled, report)
        _, trace = request.record(ledger, replan=replan)
        results[mode] = trace.opened

    # Promote the highest-ranked affordable pair before either original read.
    initial = tuple(row[0] for row in plan._details)
    for mode in ("pairs", "sum"):
        order = initial
        for hint in reports[mode]["terms"]:
            a, b = (Pointer(**item) for item in hint["examples"])
            size = a.byte_end - a.byte_start + b.byte_end - b.byte_start
            if plan.max_calls >= 2 and size <= plan.max_bytes:
                order = (a, b, *initial)
                break
        ledger = OpenLedger(paths, plan.max_calls, plan.max_bytes)
        opened = read_ranked(ledger, request.question, lambda _: order,
                             validate=bank._binding.validate)
        if ledger.calls != ledger.verified or ledger.calls != len(opened):
            raise RuntimeError("unverified pair read")
        results["first_" + mode] = tuple((p.source_id, p.byte_start, p.byte_end) for p, _ in opened)
    return results
