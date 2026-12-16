"""Combine two proposed read orders on one frozen vector shortlist."""
from itertools import zip_longest

import numpy as np


def expand(order, links):
    """Protect four leads, then add up to two unambiguous heading destinations."""
    votes = {}
    for i in order[:4]:
        start, end = links.indptr[i:i+2]
        for j, weight in zip(links.indices[start:end], links.data[start:end], strict=True):
            if j not in order[:4]:
                votes[int(j)] = max(votes.get(j, 0.), float(weight))
    return list(dict.fromkeys(order[:4]+sorted(votes, key=votes.get, reverse=True)[:2]+order[4:]))


def _pack(order, weights, sizes, calls, budget):
    """Maximize additive rank utility under both caps. Earlier ranks win ties."""
    values = np.zeros((calls+1, budget+1), dtype=np.float64)
    choices = []
    for i in order:
        size = sizes[i]
        if size > budget:
            continue
        take = values[:-1, :budget+1-size] + weights[i]
        old = values[1:, size:]
        better = take > old
        old[better] = take[better]
        choices.append((i, better))
    result = []
    for i, better in reversed(choices):
        size = sizes[i]
        if calls and budget >= size and better[calls-1, budget-size]:
            result.append(i)
            budget -= size
            calls -= 1
    return result[::-1]


def select(primary, secondary, sizes, *, calls, budget, compare=False):
    """Return plans from ranks and lengths alone. Secondary cannot expand primary."""
    primary, secondary = list(primary), list(secondary)
    if (not 0 <= calls <= 8 or not 0 <= budget <= 4096 or len(primary) > 128
            or any(len(set(r)) != len(r) for r in (primary, secondary))
            or any(not 0 <= i < len(sizes) or sizes[i] <= 0 for i in primary)):
        raise ValueError("invalid shortlist or read budget")
    pool = set(primary)
    secondary = [i for i in secondary if i in pool]
    woven = list(dict.fromkeys(i for pair in zip_longest(primary, secondary) for i in pair
                               if i is not None))

    def greedy(order):
        remaining = budget
        plan = []
        for i in order:
            if len(plan) == calls:
                break
            if sizes[i] <= remaining:
                plan.append(i)
                remaining -= sizes[i]
        return plan

    ranks = [{i: r for r, i in enumerate(ids, 1)} for ids in (primary, secondary)]
    fusion = {i: sum(1/(8+r[i]) for r in ranks if i in r) for i in primary}
    utility = {i: sum(1/r[i]**2 for r in ranks if i in r) for i in primary}
    single = {i: 1/ranks[0][i]**2 for i in primary}
    ordered = sorted(primary, key=utility.get, reverse=True)
    steep = greedy(ordered)
    if not compare:
        return steep
    return dict(weave=greedy(woven), fusion=greedy(sorted(primary, key=fusion.get, reverse=True)),
                steep=steep, packed=_pack(ordered, utility, sizes, calls, budget),
                single=_pack(primary, single, sizes, calls, budget))


def replan(primary, secondary, sizes, baseline):
    """Replace an unexecuted read plan without increasing either of its costs."""
    primary, baseline = list(primary), list(baseline)
    if len(set(baseline)) != len(baseline) or not set(baseline) <= set(primary):
        raise ValueError("expected a distinct baseline from the same shortlist")
    return select(primary, secondary, sizes, calls=len(baseline),
                  budget=sum(sizes[i] for i in baseline))


def controls(primary, secondary, sizes, baseline, calls, budget):
    """Isolate call and byte constraints, then remove secondary rank information."""
    count, cost = len(baseline), sum(sizes[i] for i in baseline)
    if count > calls or cost > budget:
        raise ValueError("baseline exceeds host caps")
    members = set(secondary)
    membership = [i for i in primary if i in members]
    yield "nominal", select(primary, secondary, sizes, calls=calls, budget=budget)
    yield "count", select(primary, secondary, sizes, calls=count, budget=budget)
    yield "bytes", select(primary, secondary, sizes, calls=calls, budget=cost)
    yield "strict", replan(primary, secondary, sizes, baseline)
    yield "membership", replan(primary, membership, sizes, baseline)
    yield "primary", replan(primary, (), sizes, baseline)
