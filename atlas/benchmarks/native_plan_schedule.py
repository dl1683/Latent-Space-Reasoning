"""Schedule ordered, hypothetical next-read states without opening sources."""
from dataclasses import dataclass
from itertools import zip_longest

from atlas.benchmarks.native_plan_packet import Packet


@dataclass(frozen=True)
class Schedule:
    prefix: tuple
    plans: tuple
    first: tuple
    successors: tuple

    def transitions(self, *, swap=False):
        """Yield (actual first, state donor, legal seconds). Never swap first scores."""
        active = [(x, ys) for x, ys in zip(self.first, self.successors, strict=True) if ys]
        if swap and len(active) < 2:
            raise ValueError("no within-question swap")
        for i, (x, ys) in enumerate(active):
            yield x, active[(i+int(swap)) % len(active)][0], ys


def schedule(packet, menu, *, limit=None):
    """Use a full trusted Packet.expand menu. Limit first positions only."""
    if limit is not None and (type(limit) is not int or limit < 2):
        raise ValueError("reserve slots for base and empty")
    prefix = packet.prefix
    n = len(prefix)
    empty = packet.resolve([])
    if (menu.prefix != prefix or menu.plans[0] != packet.baseline or empty not in menu.plans
            or any(plan[:n] != prefix for plan in menu.plans)):
        raise ValueError("unaligned menu")
    legal = {p[n] for p in menu.plans if len(p) > n}
    # Preserve both fallbacks, then interleave the four ordered neighbor lists.
    candidates = [p[n] for p in (packet.baseline, empty) if len(p) > n]
    candidates.extend(i for row in zip_longest(*packet.branches) for i in row if i in legal)
    candidates.extend(packet.original[n:])
    first = tuple(dict.fromkeys(i for i in candidates if i in legal))
    if set(first) != legal:
        raise ValueError("unexpected first destination")
    first = first[:limit]
    seconds = {i: {} for i in first}
    plans = []
    for plan in menu.plans:
        if len(plan) > n and plan[n] not in seconds:
            continue
        plans.append(plan)
        if len(plan) > n+1:
            seconds[plan[n]][plan[n+1]] = None
    return Schedule(prefix, tuple(plans), first, tuple(tuple(ys) for ys in seconds.values()))


def measure(menu, original, sizes, table, target):
    packet = Packet.build(original, menu.plans[0], sizes, table.neighbors)
    full = schedule(packet, menu)
    if full.plans != menu.plans:
        raise RuntimeError("ordered plan loss")
    n = len(full.prefix)
    winners = {p[n] if len(p) > n else None for p in full.plans if target.issubset(p)}
    row = dict(plans=len(full.plans), first=len(full.first),
               states=sum(bool(ys) for ys in full.successors),
               ordered=sum(map(len, full.successors)), bound=int(bool(winners)))
    for k in (2, 4, 8, 16, 32, 64):
        sub = schedule(packet, menu, limit=k)
        row[f"k{k}_states"] = sum(bool(ys) for ys in sub.successors)
        row[f"k{k}_plans"] = len(sub.plans)
        row[f"k{k}_bound"] = int(None in winners or not winners.isdisjoint(sub.first))
    return row
