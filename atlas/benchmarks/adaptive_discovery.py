"""Private offline attribution of a single evidence-conditioned replan.

No labels enter ranking. Keep traces local; source IDs and offsets are sensitive.
This is a diagnostic for the existing verified reader, not a serving policy.
"""
from collections import defaultdict
from dataclasses import dataclass

from atlas.benchmarks.discovery_audit import _covers, _intervals
from atlas.benchmarks.embedding_plan_audit import _fits
from atlas.benchmarks.verified_opens import read_ranked


def _span(p):
    return p.source_id, p.byte_start, p.byte_end


@dataclass(frozen=True)
class Trace:
    initial: tuple
    replacement: tuple | None
    prefix_count: int
    opened: tuple
    calls: int
    budget: int


def record(ledger, question, rank, *, replan=None, stop=None, validate=None):
    """Run the existing eager reader once; return verified pairs and private trace.

    A replacement is recorded only when the callback actually supplies it,
    after the verified prefix, including an intentionally empty replacement.
    Materialize each finite ranking once; no additional opens or model calls.
    The caller pins the same authorized revision for all arms.
    """
    initial, replacement, prefix_count = (), None, 0

    def first(q):
        nonlocal initial
        pointers = tuple(rank(q))
        initial = tuple(map(_span, pointers))
        return pointers

    def next_plan(opened):
        nonlocal replacement, prefix_count
        result = replan(opened)
        if result is None:
            return None
        pointers = tuple(result)
        replacement = tuple(map(_span, pointers))
        prefix_count = len(opened)
        return pointers

    pairs = read_ranked(ledger, question, first, replan=next_plan if replan is not None else None,
                        stop=stop, validate=validate)
    opened = tuple(_span(p) for p, _ in pairs)
    if ledger.calls != len(opened) or ledger.bytes_read != sum(b-a for _, a, b in opened):
        raise RuntimeError("trace requires successful verified opens only")
    return pairs, Trace(initial, replacement, prefix_count, opened,
                        ledger.max_calls, ledger.max_bytes)


def _group(spans):
    out = defaultdict(list)
    for s, a, b in spans:
        _intervals([(a, b)])
        out[s].append((a, b))
    return {s: tuple(sorted(v)) for s, v in out.items()}


def _remaining(gold, read):
    result = {}
    for s, targets in gold.items():
        missing = []
        for a, b in targets:
            cursor = a
            for start, end in read.get(s, ()):
                if start >= b:
                    break
                if end <= cursor:
                    continue
                if start > cursor:
                    missing.append((cursor, start))
                cursor = max(cursor, end)
                if cursor >= b:
                    break
            if cursor < b:
                missing.append((cursor, b))
        if missing:
            result[s] = tuple(missing)
    return result


def diagnose(gold, trace, changed=()):
    """Separate actual novel evidence from hindsight candidate-pool ceilings.

    `new_sources` and `new_spans` count fully verified required source pairs
    absent or incomplete in the INITIAL proposal pool, not merely unread.
    `initial_feasible` asks whether some initial subset fits the original caps.
    `after_prefix_feasible` charges sunk prefix calls/bytes, excludes abandoned
    initial candidates, and covers only still-missing labeled intervals. It is
    None if no replacement occurred. These ceilings are label-aware, not runnable
    policies, and cannot identify causal G benefit without matched arm controls.
    Changed support is a miss; do not interpret stale coordinates as discovery.
    """
    target = {s: _intervals(v) for s, v in gold.items()}
    if not target or not all(target.values()):
        raise ValueError("empty labels")
    if set(target).intersection(changed):
        return dict(changed=True, complete=False, new_sources=0, new_spans=0,
                    initial_feasible=None, after_prefix_feasible=None)
    initial = _group(trace.initial)
    actual = _group(trace.opened)
    hit = {s for s, v in target.items() if _covers(actual.get(s, ()), v)}
    prefix = trace.opened[:trace.prefix_count]
    after = None
    if trace.replacement is not None:
        pending = _remaining(target, _group(prefix))
        remaining = _group(p for p in trace.replacement if p not in prefix)
        after = _fits(pending, defaultdict(tuple, remaining),
                      trace.calls-len(prefix), trace.budget-sum(b-a for _, a, b in prefix))
    return dict(changed=False, complete=hit == set(target),
                new_sources=sum(s not in initial for s in hit),
                new_spans=sum(s in initial and not _covers(initial[s], target[s]) for s in hit),
                initial_feasible=_fits(target, defaultdict(tuple, initial), trace.calls, trace.budget),
                after_prefix_feasible=after)
