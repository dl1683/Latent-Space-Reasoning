"""Restrict branch scoring to an explicit number of additional source rows."""
from itertools import zip_longest

from atlas.benchmarks.native_plan_packet import Packet
from atlas.benchmarks.native_plan_schedule import Schedule, schedule
from atlas.benchmarks.native_plan_residual import choose
from atlas.benchmarks.native_plan_session import PlanSession


def restrict(packet, sub, cached, *, cap):
    """Keep base and empty, then spend extra rows in interleaved branch order."""
    if type(cap) is not int or cap < 0:
        raise ValueError("invalid vector cap")
    n = len(packet.prefix)
    empty = packet.resolve([])
    if sub.prefix != packet.prefix or sub.plans[0] != packet.baseline or empty not in sub.plans:
        raise ValueError("unaligned schedule")
    cached = set(cached)
    needed = {i for p in sub.plans for i in p[n:n+2]} - cached
    required = dict.fromkeys(i for p in (packet.baseline, empty) for i in p[n:n+2] if i in needed)
    if len(required) > cap:
        raise ValueError("cap cannot cover both fallback scores")
    for row in zip_longest(*packet.branches):
        for i in row:
            if i in needed and len(required) < cap:
                required[i] = None
    for i in packet.original[n:]:
        if i in needed and len(required) < cap:
            required[i] = None
    available = cached.union(required)
    plans = tuple(p for p in sub.plans if all(i in available for i in p[n:n+2]))
    kept = {p[n] for p in plans if len(p) > n}
    first = tuple(i for i in sub.first if i in kept)
    successors = {i: {} for i in first}
    for p in plans:
        if len(p) > n+1:
            successors[p[n]][p[n+1]] = None
    used = {i for p in plans for i in p[n:n+2]} - cached
    return (Schedule(sub.prefix, plans, first, tuple(tuple(ys) for ys in successors.values())),
            tuple(i for i in required if i in used))


def select(packet, original, cached, query, gather, *, cap):
    """Use a pinned position-to-vector cache. Request only missing rows once."""
    sub, extra = restrict(packet, original, cached, cap=cap)
    bank = dict(cached)
    if extra:
        bank.update(zip(extra, gather(list(extra)), strict=True))
    choices, ids = choose(sub, query, lambda indices: [bank[i] for i in indices])
    if set(ids)-cached.keys() != set(extra):
        raise RuntimeError("inconsistent vector charge")
    return sub, extra, choices


def measure(menu, plan, sizes, table, target, *, rows, cached, query, data, pin):
    packet = Packet.build(plan, menu.plans[0], sizes, table.neighbors)
    original = schedule(packet, menu, limit=8)

    def fetch(snapshot, key, version, start, end):
        if snapshot != pin or version != "1":
            raise ValueError("snapshot drift")
        return data[key][start:end]

    result = {}
    for cap in (2, 4, 8, 16, 32, 64):
        requested = []

        def gather(ids):
            requested.extend(ids)
            return rows[ids]

        sub, extra, choices = select(packet, original, cached, query, gather, cap=cap)
        if tuple(requested) != extra or len(requested) > cap:
            raise RuntimeError("unexpected vector fetches")
        key = f"v{cap}_"
        result[key+"extra"] = len(extra)
        result[key+"states"] = sum(bool(ys) for ys in sub.successors)
        result[key+"plans"] = len(sub.plans)
        result[key+"bound"] = int(any(target.issubset(p) for p in sub.plans))
        for arm, chosen in choices.items():
            host = PlanSession(packet, menu.pointers, pin, fetch)
            request, _, prefix = host.start()
            suffix = host.finish(request, packet.action_for(chosen))
            actual = tuple(i for i, _ in prefix + suffix)
            if actual != chosen:
                raise RuntimeError("changed plan")
            result[key+arm] = int(target.issubset(actual))
            if arm == "residual":
                result[key+"calls"], result[key+"bytes"] = host.costs
    return result
