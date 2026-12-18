"""Bounded, latent-only sparse transport for the Atlas M1 router.

Rows and live membership are supplied by one pinned manifest. This module
never opens sources or scans all units. It does not publish or verify pins.
"""
from dataclasses import dataclass
from math import fsum, isfinite
from typing import AbstractSet, Container, Mapping


@dataclass(frozen=True)
class Transport:
    frontier: tuple[tuple[int, float], ...]
    dropped_mass: tuple[float, ...]
    expanded_rows: int
    reached: frozenset[int]
    edges_examined: int = 0
    partial: bool = False


def _rank(weights):
    return sorted(weights, key=lambda i: (-weights[i], i))


def diffuse(
    seeds: Mapping[int, float],
    rows: Mapping[int, Mapping[int, float]],
    active: Container[int],
    *, alpha: float = 0.45, steps: int = 3, cap: int = 512,
    max_degree: int = 16, edge_budget: int | None = None,
) -> Transport:
    """Restart to p0, filter retired endpoints, prune and renormalize each step.

    Row providers must return bounded, sized mappings without scanning the
    corpus. Oversized rows violate the snapshot contract and fail closed.
    An edge budget stops before inspecting a row that would exceed it, returning
    the last complete step (partial=True), never a biased partial transition.
    Expanded rows counts lookups, including an aborted step; edges_examined
    counts all inspected entries, including retired and zero-weight edges.
    Reached includes pre-prune positive destinations of completed steps only.
    At most steps*cap row lookups and steps*cap*max_degree edge inspections;
    reached has at most cap + steps*cap*max_degree entries. Provider work,
    seed construction and ranking costs are separate. Dropped mass is per-step,
    not a coverage or sufficiency certificate.
    """
    if (not 0 < alpha < 1 or steps < 0 or cap < 1 or max_degree < 0
            or (edge_budget is not None and edge_budget < 0)):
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
    drops, reached, expanded, examined = [], set(p0), 0, 0

    def finish(partial=False):
        return Transport(tuple((i, p[i]) for i in _rank(p)), tuple(drops),
                         expanded, frozenset(reached), examined, partial)

    for _ in range(steps):
        nxt = {i: alpha * w for i, w in p0.items()}
        dangling = 0.0
        for i in _rank(p):
            expanded += 1
            raw = rows.get(i, {})
            degree = len(raw)
            if degree > max_degree:
                raise ValueError("row degree exceeds snapshot contract")
            if edge_budget is not None and examined + degree > edge_budget:
                return finish(partial=True)
            examined += degree
            edges = {}
            for j, w in raw.items():
                if not isfinite(w) or w < 0:
                    raise ValueError("invalid edge weight")
                if j in active and w > 0:
                    edges[j] = w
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
    return finish()


def select_candidates(
    result: Transport, direct: Mapping[int, float], seeds: AbstractSet[int],
    *, budget: int, transport_quota: int = 0, allow_partial: bool = False,
) -> tuple[int, ...]:
    """M1 MaxSim control; optional non-seed transport quota for a matched ablation.

    Both policies use only final-frontier IDs and exactly the same candidate
    budget. Partial transport is rejected unless the caller explicitly opts in;
    an opting-in caller must propagate the partial status. Quota is not a
    learned policy or a claim of better evidence.
    """
    if budget < 0 or not 0 <= transport_quota <= budget:
        raise ValueError("invalid candidate budget")
    if result.partial and not allow_partial:
        raise ValueError("partial transport requires explicit caller opt-in")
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
