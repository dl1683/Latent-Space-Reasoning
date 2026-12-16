"""Offline two-update readout on a common, label-free menu of verified-source plans."""
from dataclasses import dataclass
from itertools import permutations, product

import torch
from torch.nn.functional import normalize

from atlas.benchmarks.portable_pointers import _extend


@dataclass(frozen=True)
class Menu:
    pointers: tuple
    prefix: tuple
    plans: tuple

    def representatives(self):
        """Keep the earliest legal continuation per unordered pair, including ties."""
        first = {}
        start = len(self.prefix)
        for plan in self.plans:
            first.setdefault(tuple(sorted(plan[start:start+2])), plan)
        return Menu(self.pointers, self.prefix, tuple(first.values()))


def build_menu(pointers, original, baseline, neighbors):
    """Freeze delayed FOLLOW costs, enumerate branches and resume the original tail.

    Positions in both plans and the neighbor lists index the same pointer inventory.
    Each source is represented exactly once. No answer labels or query vectors enter.
    """
    pointers = tuple(pointers)
    original, baseline = tuple(original), tuple(baseline)
    n = len(pointers)
    sizes = [p.byte_end - p.byte_start for p in pointers]
    if len({p.source_id for p in pointers}) != n or any(s <= 0 for s in sizes):
        raise ValueError("expected distinct nonempty sources")
    for plan in (original, baseline):
        if (not 1 <= len(plan) <= 8 or len(set(plan)) != len(plan)
                or any(type(i) is not int or not 0 <= i < n for i in plan)):
            raise ValueError("invalid plan")
    prefix = original[:4]
    budget = sum(sizes[i] for i in baseline)
    if baseline[:4] != prefix or budget > 4096:
        raise ValueError("changed prefix or exceeded source budget")
    if len(baseline) <= 4:
        return Menu(pointers, prefix, (baseline,))
    branches = {}
    for i in prefix:
        ids = tuple(neighbors(i))
        if (len(ids) > 32 or len(set(ids)) != len(ids)
                or any(type(j) is not int or not 0 <= j < n or j == i for j in ids)):
            raise ValueError("invalid destinations")
        branches[i] = (None, *(j for j in ids if j not in prefix))
    plans = {baseline: None}
    for a, b in permutations(prefix, 2):
        for x, y in product(branches[a], branches[b]):
            choices = {a: () if x is None else (x,), b: () if y is None else (y,)}
            plan = _extend(original, sizes, choices.__getitem__, (a, b), 4, budget, len(baseline))
            plans[tuple(plan)] = None
    return Menu(pointers, prefix, tuple(plans))


@torch.no_grad()
def score_menu(menu, table, values):
    """Return aligned CPU scores. Use argmax for stable, baseline-first plan IDs."""
    if (tuple(table.pointers) != menu.pointers or table.rows.shape != (len(menu.pointers), 1024)
            or table.center.shape != (1024,) or values.shape != (1, 8, 2, 128)
            or not values.is_floating_point()):
        raise ValueError("expected aligned native Qwen3-8B table and private rows")
    raw = values.detach().cpu().float()[0]
    center = table.center.detach().cpu().float()
    queries = raw.transpose(0, 1).reshape(2, 1024) - center
    pooled = raw.mean(1).flatten() - center
    pairs = [plan[len(menu.prefix):len(menu.prefix)+2] for plan in menu.plans]
    ids = sorted({i for pair in pairs for i in pair})
    positions = {i: j+1 for j, i in enumerate(ids)}
    rows = table.rows[ids].detach().cpu().float()
    # Row zero is a zero-utility unused slot. Both arms use the same padding.
    lookup = torch.tensor([[positions[i] for i in pair] + [0]*(2-len(pair)) for pair in pairs])
    bank = torch.cat((torch.zeros(1, 1024), rows))
    step = normalize(queries, dim=1) @ bank.T
    one = bank @ normalize(pooled, dim=0)
    left, right = lookup.T
    scores = dict(pooled=one[left] + one[right],
                  assigned=torch.maximum(step[0, left] + step[1, right],
                                         step[1, left] + step[0, right]))
    free = step.amax(dim=0)
    scores["reuse"] = free[left] + free[right]
    if not all(torch.isfinite(v).all() for v in scores.values()):
        raise ValueError("nonfinite plan scores")
    return scores


def audit(banks, *, packets=False, schedules=False, residual=False, budgets=False, common=False):
    """Offline inventory and cached embedding diagnostics. No native model launch."""
    if sum((packets, schedules, residual, budgets, common)) > 1:
        raise ValueError("choose a single diagnostic")
    from atlas.benchmarks.embedding_phrase_route import PhraseRoute
    from atlas.benchmarks.portable_corpus_basis import follow_pair
    from atlas.benchmarks.portable_directory_replay import _inventory
    from atlas.benchmarks.portable_pair_audit import orient
    from atlas.benchmarks.portable_pointers import Pointers, build
    directory, rows, positions, pointers, data, _ = _inventory(banks, "fixed")
    sizes = [p.byte_end for p in pointers]
    graph = PhraseRoute([data[p.source_id] for p in pointers])
    blob, pin = build(graph, bank_digest=directory.bank_digest, source_digests=[p.sha256 for p in pointers])
    table = Pointers(blob, digest=pin, bank_digest=directory.bank_digest, count=len(rows))
    offset = 0
    for panel, (sources, _, _, queries, targets) in banks.items():
        for ordinal, (query, gold) in enumerate(zip(queries, targets, strict=True)):
            cached = {}

            def gather(ids):
                values = rows[ids]
                if budgets:
                    if cached.keys() & set(ids) or len(set(ids)) != len(ids):
                        raise RuntimeError("duplicate orientation vectors")
                    cached.update(zip(ids, values, strict=True))
                return values

            order, scores = orient(directory, query, gather)
            plan = follow_pair(directory, order, sizes, scores["partner_rank"])
            base = table.extend(plan, sizes)
            menu = build_menu(pointers, plan, base, table.neighbors)
            budget = sum(sizes[i] for i in base)
            compact = menu.representatives()
            for p in menu.plans:
                if (p[:4] != menu.prefix or len(p) > len(base) or len(set(p)) != len(p)
                        or sum(sizes[i] for i in p) > budget):
                    raise ValueError("illegal menu plan")
            target = {int(positions[offset+i]) for i in gold}
            if common:
                from atlas.benchmarks.native_plan_common import measure
                metrics = measure(menu, plan, sizes, table, target, rows=rows, query=query,
                                  selected=lambda sub: sub.first[0] if sub.first else None)
                yield dict(panel=panel, ordinal=ordinal, **metrics)
                continue
            if residual or budgets:
                if budgets:
                    from atlas.benchmarks.native_plan_budget import measure
                    if len(cached) != 128 or set(cached) != set(order):
                        raise RuntimeError("unexpected orientation pool")
                    source = dict(cached=cached)
                else:
                    from atlas.benchmarks.native_plan_residual import measure
                    source = dict(order=order)
                metrics = measure(menu, plan, sizes, table, target, rows=rows, **source,
                                  query=query, data=data, pin=directory.bank_digest)
                yield dict(panel=panel, ordinal=ordinal, **metrics)
                continue
            if packets or schedules:
                if schedules:
                    from atlas.benchmarks.native_plan_schedule import measure
                else:
                    from atlas.benchmarks.native_plan_packet import measure
                yield dict(panel=panel, ordinal=ordinal, **measure(menu, plan, sizes, table, target))
                continue
            yield dict(panel=panel, ordinal=ordinal, plans=len(menu.plans), pairs=len(compact.plans),
                       vectors=len({i for p in menu.plans for i in p[4:6]}),
                       base_calls=len(base), base_bytes=budget, base_full=int(target.issubset(base)),
                       reachable=int(any(target.issubset(p) for p in menu.plans)),
                       pair_bound=int(any(target.issubset(p) for p in compact.plans)))
        offset += len(sources)
