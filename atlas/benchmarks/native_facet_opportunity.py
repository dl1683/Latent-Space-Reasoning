"""Offline upper bounds for one adaptive span promotion. Never serve labels."""
from collections import Counter, defaultdict

from atlas.benchmarks.discovery_audit import _covers, _intervals


def _take(order, calls, budget):
    reads = []
    for span in order:
        if len(reads) == calls:
            break
        _, start, end = span
        if span not in reads and end - start <= budget:
            reads.append(span)
            budget -= end - start
    return tuple(reads)


def _complete(target, reads):
    by_source = defaultdict(list)
    for s, a, b in reads:
        by_source[s].append((a, b))
    return all(_covers(sorted(by_source[s]), ranges) for s, ranges in target.items())


def opportunity(label, active, trace, *, prefix=2):
    """Exact bounds for keeping a verified prefix and resuming after one insertion.

    Use an unmodified baseline trace, not a candidate's realized order.
    active is the full sequence of (source ID, start, end) in this snapshot.
    For equal-size non-target spans outside the plan, one representative
    suffices since promotion consumes identical budget and skips no proposal.
    """
    if type(prefix) is not int or prefix < 0 or trace.replacement is not None:
        raise ValueError("expected a nonnegative prefix and unchanged baseline")
    target = {s: _intervals(v) for s, v in label.items()}
    if not target or not all(target.values()):
        raise ValueError("expected nonempty annotations")
    order = tuple(trace.initial)
    calls, budget = trace.calls, trace.budget
    reads = _take(order, calls, budget)
    active = set(active)
    if not set(order) <= active or reads != tuple(trace.opened):
        raise ValueError("baseline does not match active plan and verified reads")
    outcome = Counter(questions=1)
    full = _complete(target, reads)
    outcome["complete"] = int(full)
    fixed = reads[:prefix]
    left = calls - len(fixed)
    room = budget - sum(b - a for _, a, b in fixed)
    if len(fixed) < prefix or not left or not room:
        outcome["one"] = outcome["free"] = int(full)
        return outcome

    # Price a free suffix after paying for the exact prefix. Atlas spans
    # partition each source, so every remaining intersecting span is mandatory.
    needed = []
    ranges = defaultdict(list)
    for s, a, b in active:
        if s in target:
            ranges[s].append((a, b))
            if (s, a, b) not in fixed and any(a < end and b > start for start, end in target[s]):
                needed.append((s, a, b))
    for spans in ranges.values():
        spans.sort()
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError("expected disjoint active spans within each source")
    free = (len(needed) <= left and sum(b - a for _, a, b in needed) <= room
            and _complete(target, (*fixed, *needed)))
    outcome["free"] = int(free)
    if not free:
        return outcome
    candidates = set(order) | set(needed)
    sizes = {}
    for span in active - candidates:
        sizes.setdefault(span[2] - span[1], span)
    candidates.update(sizes.values())
    one = full
    for span in candidates.difference(fixed):
        if span[2] - span[1] > room:
            continue
        promoted = _take((*fixed, span, *order), calls, budget)
        ok = _complete(target, promoted)
        if full and not ok:
            outcome["at_risk"] = 1
            break
        if not full and ok:
            one = True
            if span in order:
                outcome["can_reorder"] = 1
            else:
                outcome["can_insert"] = 1
            if outcome["can_reorder"] and outcome["can_insert"]:
                break
    outcome["one"] = int(one)
    return outcome
