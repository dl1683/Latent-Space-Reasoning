"""Offline diagnosis of missed evidence. Never expose labels to a serving reader."""
from collections import Counter, defaultdict
from functools import lru_cache

from atlas.benchmarks.discovery_audit import _covers, _intervals


def _fits(target, spans, calls, budget):
    """Exact minimum cost under a call cap, including overlapping proposals."""
    goals = [(s, a, b) for s, ranges in target.items() for a, b in ranges]

    @lru_cache(None)
    def cost(i, offset, left):
        while i < len(goals):
            s, a, b = goals[i]
            x = max(a, offset)
            if x < b:
                break
            i += 1
            if i < len(goals) and s != goals[i][0]:
                offset = 0
        else:
            return 0
        if not left:
            return budget + 1
        # Any successful subset must include a span crossing the first
        # uncovered byte. Reordering it first cannot change total cost.
        return min((end - start + cost(i, end, left - 1)
                    for start, end in spans[s] if start <= x < end), default=budget + 1)

    return cost(0, 0, calls) <= budget


def diagnose(labels, plans, receipts, changed, *, calls=8, budget=3072):
    """Partition fixed-plan outcomes using (source, start, end) proposals.

    Require exact reproduction of verified, greedy skip-to-fit reads.
    Only 'complete' is achieved. 'selection' is hindsight feasibility.
    """
    if any(type(n) is not int or n < 1 for n in (calls, budget)):
        raise ValueError("invalid limits")
    changed = set(changed)
    counts = Counter()
    for gold, plan, reads in zip(labels, plans, receipts, strict=True):
        target = {s: _intervals(v) for s, v in gold.items()}
        if not target or not all(target.values()):
            raise ValueError("empty labels")
        spans, opened = defaultdict(list), defaultdict(list)
        room, left = budget, calls
        for s, a, b in plan:
            _intervals([(a, b)])
            if (a, b) in spans[s]:
                continue
            spans[s].append((a, b))
            if left and b - a <= room:
                opened[s].append((a, b))
                left -= 1
                room -= b - a
        if opened != {s: [tuple(pair) for pair in v] for s, v in reads.items()}:
            raise ValueError("verified intervals disagree with plan")
        if changed.intersection(target):
            reason = "changed"
        elif all(_covers(sorted(opened.get(s, ())), v) for s, v in target.items()):
            reason = "complete"
        elif target.keys() - spans.keys():
            reason = "missing_source"
        elif not all(_covers(sorted(spans[s]), v) for s, v in target.items()):
            reason = "missing_span"
        elif _fits(target, spans, calls, budget):
            reason = "selection"
        else:
            reason = "budget"
        counts[reason] += 1
    return counts
