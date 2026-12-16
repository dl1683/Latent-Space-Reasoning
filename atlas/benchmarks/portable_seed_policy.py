"""Select a pair of expansion anchors using only the cached rank and packed pointers."""
from collections import defaultdict
from itertools import permutations
from math import fsum

from atlas.benchmarks.portable_pointers import _extend


def alternatives(plan, sizes, table, base):
    """Return plans in stable prefix order under the original actual spending caps."""
    if len(base) <= 4:
        return [base]
    budget = sum(sizes[i] for i in base)
    rows = {i: tuple(table.neighbors(i)) for i in plan[:4]}
    return [_extend(plan, sizes, rows.__getitem__, pair, 4, budget, len(base))
            for pair in permutations(plan[:4], 2)]


def votes(order, table):
    """Each source allocates inverse-rank mass over destinations by reciprocal link rank."""
    support = defaultdict(float)
    for rank, i in enumerate(order, 1):
        for position, j in enumerate(table.neighbors(i), 1):
            support[j] += 1 / (rank * position)
    return support


def _prepare(order, plan, sizes, table):
    order = tuple(order)
    if len(order) != len(set(order)) or not set(plan).issubset(order):
        raise ValueError("expected a distinct ranking covering the plan")
    base = table.extend(plan, sizes)
    options = alternatives(plan, sizes, table, base)
    if options[0] != base:
        raise ValueError("original seed plan changed under matched limits")
    dense = {i: 1 / rank for rank, i in enumerate(order, 1)}
    flow = votes(order, table)
    return options, dense, flow


def _best(options, *signals):
    return max(options, key=lambda p: fsum(sum(s.get(i, 0.) for s in signals) for i in p[4:]))


def _preserve(options, dense):
    outside = set(options[0]).difference(dense)
    return [p for p in options if outside.issubset(p)]


def select(order, plan, sizes, table, *, preserve=True):
    """Select a complete plan from an existing 8B ranking and its pinned pointer table."""
    options, dense, flow = _prepare(order, plan, sizes, table)
    return _best(_preserve(options, dense) if preserve else options, dense, flow)


def policies(order, plan, sizes, table):
    """Replay controls without labels, raw text or additional vector gathers."""
    options, dense, flow = _prepare(order, plan, sizes, table)
    prefix = votes(plan[:4], table)
    reversed_flow = votes(reversed(dense), table)
    protected = _preserve(options, dense)
    return dict(base=options[0], dense=_best(options, dense), prefix=_best(options, prefix),
                flow=_best(options, flow), fused=_best(options, dense, flow),
                reversed=_best(options, dense, reversed_flow),
                protected=_best(protected, dense, flow), protected_dense=_best(protected, dense)), options
