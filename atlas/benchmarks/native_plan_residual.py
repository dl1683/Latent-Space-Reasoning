"""Cached 8B embedding control for ordered hypothetical branches."""
import numpy as np

from atlas.benchmarks.native_plan_packet import Packet
from atlas.benchmarks.native_plan_schedule import schedule
from atlas.benchmarks.native_plan_session import PlanSession
from atlas.benchmarks.portable_directory import _unit


def choose(sub, query, gather):
    """Use the same legal continuations, anchor scores and stable tie order."""
    n = len(sub.prefix)
    pairs = [plan[n:n+2] for plan in sub.plans]
    ids = sorted({i for pair in pairs for i in pair})
    if not ids:
        return dict.fromkeys(("fixed", "residual", "swap"), sub.plans[0]), ids
    x = _unit(gather(ids))
    q = _unit(query)
    if x.shape != (len(ids), 4096) or q.shape != (4096,):
        raise ValueError("expected aligned 8B vectors")
    pos = {i: j for j, i in enumerate(ids)}
    scores = x @ q
    first = np.array([scores[pos[p[0]]] if p else 0. for p in pairs])
    active = list(sub.transitions())
    swapped = list(sub.transitions(swap=True)) if len(active) >= 2 else active
    states = {i: q - scores[pos[i]]*x[pos[i]] for i, _, _ in active}
    choices = {}
    for arm, transitions in (("fixed", active), ("residual", active), ("swap", swapped)):
        second = {}
        for i, donor, ys in transitions:
            indices = [pos[j] for j in ys]
            values = scores[indices] if arm == "fixed" else x[indices] @ states[donor]
            second.update(((i, j), value) for j, value in zip(ys, values, strict=True))
        total = first + [second[p] if len(p) == 2 else 0. for p in pairs]
        choices[arm] = sub.plans[int(np.argmax(total))]
    return choices, ids


def measure(menu, plan, sizes, table, target, *, rows, order, query, data, pin):
    packet = Packet.build(plan, menu.plans[0], sizes, table.neighbors)
    sub = schedule(packet, menu, limit=8)
    choices, ids = choose(sub, query, lambda indices: rows[indices])
    result = dict(states=sum(bool(ys) for ys in sub.successors), vectors=len(ids),
                  extra=len(set(ids).difference(order)),
                  swap_changed=int(choices["residual"] != choices["swap"]))

    def fetch(snapshot, key, version, start, end):
        if snapshot != pin or version != "1":
            raise ValueError("snapshot drift")
        return data[key][start:end]

    for arm, chosen in choices.items():
        host = PlanSession(packet, menu.pointers, pin, fetch)
        request, _, prefix = host.start()
        suffix = host.finish(request, packet.action_for(chosen))
        actual = tuple(i for i, _ in prefix + suffix)
        if actual != chosen:
            raise RuntimeError("changed plan")
        result[arm+"_full"] = int(target.issubset(actual))
        result[arm+"_calls"], result[arm+"_bytes"] = host.costs
    return result
