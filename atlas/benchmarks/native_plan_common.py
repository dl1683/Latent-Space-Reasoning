"""Compare retained branch scores only on seconds legal under both first choices."""
from dataclasses import dataclass
from itertools import combinations
from math import isfinite

from atlas.benchmarks.native_plan_packet import Packet
from atlas.benchmarks.native_plan_schedule import schedule


@dataclass(frozen=True)
class Comparison:
    left: int
    right: int
    left_order: tuple
    right_order: tuple


def compare(sub, scores):
    """Supply scores[first][second] for every scheduled transition, with no labels.

    Scores must depend only on the retained donor state and second destination.
    Reuse both score rows. Ties always follow ascending source position.
    """
    active = {x: ys for x, _, ys in sub.transitions()}
    if set(scores) != set(active) or any(
            set(scores[x]) != set(ys) or not all(isfinite(v) for v in scores[x].values())
            for x, ys in active.items()):
        raise ValueError("expected finite scores for exactly the legal transitions")
    result = []
    for x, z in combinations(active, 2):
        common = set(active[x]).intersection(active[z]) - {x, z}
        if len(common) < 2:
            continue

        def rank(donor):
            return tuple(sorted(common, key=lambda y: (-float(scores[donor][y]), y)))

        result.append(Comparison(x, z, rank(x), rank(z)))
    return tuple(result)


def grade(sub, comparisons, target, *, selected=None):
    """Grade all reversals plus an optional fixed first, offline.

    selected is a label-blind deployed first-position policy. Report its
    forward outcome separately from the reversed assignment.
    """
    n = len(sub.prefix)
    tails = {}
    for plan in sub.plans:
        if len(plan) >= n+2:
            pair = plan[n:n+2]
            if tails.setdefault(pair, plan) != plan:
                raise ValueError("ambiguous tail for ordered pair")
    states = sum(bool(ys) for ys in sub.successors)
    row = dict(states=states, possible=states*(states-1)//2, eligible=len(comparisons),
               changed_order=0, changed_top=0, target_present=0, informative=0,
               contrast_possible=0, own_only=0, swap_only=0,
               selected=0, selected_own=0, selected_swap=0)
    for pair in comparisons:
        x, z = pair.left, pair.right
        a, b = pair.left_order, pair.right_order
        row["changed_order"] += int(a != b)
        row["changed_top"] += int(a[0] != b[0])
        row["target_present"] += int(not target.isdisjoint(a))
        successes = []
        for first, own, swap in ((x, a, b), (z, b, a)):
            hits = {y for y in a if target.issubset(tails[first, y])}
            successes.append(hits)
            row["informative"] += int(0 < len(hits) < len(a))
            row["own_only"] += int(own[0] in hits and swap[0] not in hits)
            row["swap_only"] += int(swap[0] in hits and own[0] not in hits)
            if selected == first:
                row["selected"] += 1
                row["selected_own"] += int(own[0] in hits)
                row["selected_swap"] += int(swap[0] in hits)
        # Paired effect is d(top_x) - d(top_z). If d is constant the two
        # directions must cancel, regardless of the quality of either state.
        left, right = successes
        row["contrast_possible"] += int(len({int(y in left)-int(y in right) for y in a}) > 1)
    return row


def measure(menu, original, sizes, table, target, *, rows, query, selected):
    """Diagnostic control using cached 8B residual scores at the eight-first limit."""
    from atlas.benchmarks.portable_directory import _unit

    packet = Packet.build(original, menu.plans[0], sizes, table.neighbors)
    sub = schedule(packet, menu, limit=8)
    ids = sorted({i for x, _, ys in sub.transitions() for i in (x, *ys)})
    scores = {}
    if ids:
        vectors = _unit(rows[ids])
        positions = {i: j for j, i in enumerate(ids)}
        q = _unit(query)
        first = vectors @ q
        for x, _, ys in sub.transitions():
            j = positions[x]
            state = q - first[j]*vectors[j]
            values = vectors[[positions[y] for y in ys]] @ state
            scores[x] = dict(zip(ys, values, strict=True))
    chosen_first = selected(sub)
    return grade(sub, compare(sub, scores), target, selected=chosen_first)
