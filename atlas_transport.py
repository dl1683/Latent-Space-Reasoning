"""Bounded, latent-only sparse transport for the Atlas M1 router.

Rows and live membership are supplied by one pinned manifest. This module
never opens sources or scans all units. It does not publish or verify pins.
"""
from dataclasses import dataclass
from math import fsum, isfinite
from typing import AbstractSet, Mapping


@dataclass(frozen=True)
class Transport:
    frontier: tuple[tuple[int, float], ...]
    dropped_mass: tuple[float, ...]
    expanded_rows: int
    reached: frozenset[int]


def _rank(weights):
    return sorted(weights, key=lambda i: (-weights[i], i))


def diffuse(
    seeds: Mapping[int, float],
    rows: Mapping[int, Mapping[int, float]],
    active: AbstractSet[int],
    *, alpha: float = 0.45, steps: int = 3, cap: int = 512,
) -> Transport:
    """Restart to p0, filter retired endpoints, prune and renormalize each step.

    `rows` can be a lazy mapping; only live frontier rows are accessed.
    `reached` includes pre-prune positive destinations for funnel diagnostics.
    Dropped mass is per-step, not a coverage or sufficiency certificate.
    """
    if not 0 < alpha < 1 or steps < 0 or cap < 1:
        raise ValueError("invalid transport parameters")
    if any(not isfinite(w) or w < 0 for w in seeds.values()):
        raise ValueError("invalid seed weight")
    live = {i: w for i, w in seeds.items() if i in active and w > 0}
    if not live:
        return Transport((), (), 0, frozenset())
    if len(live) > cap:
        raise ValueError("seed count exceeds frontier cap")
    total = fsum(live.values())
    p0 = {i: live[i] / total for i in sorted(live)}
    p = p0.copy()
    drops, reached, expanded = [], set(p0), 0
    for _ in range(steps):
        nxt = {i: alpha * w for i, w in p0.items()}
        dangling = 0.0
        for i in _rank(p):
            expanded += 1
            raw = rows.get(i, {})
            if any(not isfinite(w) or w < 0 for w in raw.values()):
                raise ValueError("invalid edge weight")
            edges = {j: w for j, w in raw.items() if j in active and w > 0}
            mass = fsum(edges.values())
            flow = (1 - alpha) * p[i]
            if not mass:
                dangling += flow
                continue
            for j in sorted(edges):
                nxt[j] = nxt.get(j, 0.0) + flow * (edges[j] / mass)
        if dangling:
            for j, w in p0.items():
                nxt[j] = nxt.get(j, 0.0) + dangling * w
        reached.update(j for j, w in nxt.items() if w > 0)
        rank = _rank(nxt)
        keep = rank[:cap]
        kept_mass = fsum(nxt[j] for j in keep)
        all_mass = fsum(nxt.values())
        drops.append(fsum(nxt[j] for j in rank[cap:]) / all_mass)
        p = {j: nxt[j] / kept_mass for j in keep}
    return Transport(tuple((i, p[i]) for i in _rank(p)), tuple(drops), expanded, frozenset(reached))


def select_candidates(
    result: Transport, direct: Mapping[int, float], seeds: AbstractSet[int],
    *, budget: int, transport_quota: int = 0,
) -> tuple[int, ...]:
    """M1 MaxSim control; optional non-seed transport quota for a matched ablation.

    Both policies use only final-frontier IDs and exactly the same candidate
    budget. Quota is not a learned policy or a claim of better evidence.
    """
    if budget < 0 or not 0 <= transport_quota <= budget:
        raise ValueError("invalid candidate budget")
    ids = [i for i, _ in result.frontier]
    if any(not isfinite(direct[i]) for i in ids):
        raise ValueError("invalid direct score")
    reserved = [i for i in ids if i not in seeds][:transport_quota]
    chosen = set(reserved)
    order = sorted(ids, key=lambda i: (-direct[i], i))
    for i in order:
        if len(chosen) >= budget:
            break
        chosen.add(i)
    return tuple(i for i in order if i in chosen)
