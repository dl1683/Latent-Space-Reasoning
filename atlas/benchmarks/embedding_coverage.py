"""Choose a reading plan from a single cached question vector.

Use CoverageSelector(rank) with a shared-basis joint_then_centered snapshot
or a paired full-width ContextRanker. Supply a mapping from plan names to
ranked Atlas pointers. The first plan wins exact ties. A session with a
fresh exclusive ledger can call selector.read(ledger, question, vector,
proposals). The ledger verifies only the selected plan. No source material,
question labels, training or second encoder call enters the decision.

For unit document rows X score the query q by b.T (I + X X.T)^-1 b,
where b = X q. This is the reduction in squared error from reconstructing
q with a unit ridge penalty on coefficients. Negative coefficients are
allowed. The score measures representation, not evidence correctness.
The solve grows cubically in the number of planned opens. Keep plans short.
"""
from collections import Counter
import math

import torch

from atlas.benchmarks.embedding_routes import RouteTable
from atlas.benchmarks.embedding_search_seeds import fuse
from atlas.benchmarks.embedding_decision import walk
from atlas.benchmarks.verified_opens import read_ranked
from atlas.benchmarks.native_follow import PhraseGraph
from atlas.benchmarks.native_musique_navigation import _complete, _read


def coverage(rows, q):
    """Ridge explained energy. Unit penalty for unit-length rows."""
    x = torch.nn.functional.normalize(rows.double(), dim=1)
    b = x @ q.double()
    return float(b @ torch.linalg.solve(x @ x.T + torch.eye(len(x), dtype=x.dtype), b))


class CoverageSelector:
    def __init__(self, rank):
        rank._binding.validate()
        if rank._follow is None:
            raise ValueError("expected paired packed views")
        self.rank = rank
        self.pos = {p: i for i, p in enumerate(rank._pointers)}

    def choose(self, vector, plans, *, joint=True):
        """Return the winning key among already affordable distinct-pointer plans."""
        if not plans:
            raise ValueError("expected at least one plan")
        rank = self.rank
        q = rank._query(vector)
        view = getattr(rank, "joint", rank) if joint else rank._follow
        codes = view._rows.documents.codes

        def utility(name):
            indices = []
            for pointer in plans[name]:
                if pointer not in self.pos:
                    raise ValueError("unknown snapshot pointer")
                indices.append(self.pos[pointer])
            if len(set(indices)) != len(indices):
                raise ValueError("duplicate pointer in plan")
            value = coverage(codes[indices], q) if indices else 0.
            if not math.isfinite(value):
                raise ValueError("invalid coverage")
            return value

        best = max(plans, key=utility)
        rank._binding.validate()
        return best

    def plan(self, vector, proposals, *, max_opens, max_bytes, joint=True):
        """Skip duplicate or unaffordable spans before comparing candidate sets."""
        if any(type(n) is not int or n < 0 for n in (max_opens, max_bytes)):
            raise ValueError("expected nonnegative integer caps")
        self.rank._binding.validate()
        plans = {}
        for key, order in proposals.items():
            chosen = {}
            remaining = max_bytes
            for p in order:
                if p not in self.pos:
                    raise ValueError("unknown snapshot pointer")
                if p in chosen or len(chosen) >= max_opens:
                    continue
                length = p.byte_end - p.byte_start
                if length <= remaining:
                    chosen[p] = None
                    remaining -= length
            plans[key] = tuple(chosen)
        winner = self.choose(vector, plans, joint=joint)
        return winner, plans[winner]

    def read(self, ledger, question, vector, proposals, *, joint=True):
        """Return the chosen name and verified pairs using a fresh ledger."""
        name, order = self.plan(vector, proposals, max_opens=ledger.max_calls,
                                max_bytes=ledger.max_bytes, joint=joint)
        pairs = read_ranked(ledger, question, lambda _: order, validate=self.rank._binding.validate)
        return name, pairs


def diagnose(index, rank, paths, data, cases, changed, encode_query):
    graph = PhraseGraph(index, data)
    table = RouteTable.__new__(RouteTable)
    table._compile(rank, graph, "weighted")
    pointers = rank._pointers
    edges = {p: tuple(pointers[int(i)] for i in row if i < len(pointers))
             for p, row in zip(pointers, table._ids, strict=True)}
    gate = CoverageSelector(rank)
    results = {}
    for question, gold in cases:
        vector = encode_query(question)
        lexical = index.shortlist(question, 16384, "bm25", False, max_opens=16)
        pool = fuse(lexical, rank._follow(vector, k=16))
        for k in (3, 8):
            search = index.shortlist(question, k * 1024, "two_pass", False, max_opens=k)
            _, size, calls = _read(paths, search, k * 1024)
            base = index.shortlist(question, k * 1024, "two_pass", False, max_opens=k, ranked=pool)
            lead = base[0]
            proposals = {"base": base, "one": (lead, *edges[lead][:1], *base[1:]),
                         "walk": (lead, *walk(edges, lead, 2), *base[1:])}
            if k == 8:
                extra = table.propose(vector, base[:4])
                proposals["weighted"] = (*base[:4], *extra, *base[4:])
            plans = {}
            for name, plan in proposals.items():
                ranked = tuple(dict.fromkeys((*plan, *pool)))
                plans[name] = index.shortlist(None, size, None, False, max_opens=calls, ranked=ranked)
            chosen = {name: gate.choose(vector, plans, joint=name == "joint")
                      for name in ("center", "joint")}
            outcomes = {name: _read(paths, plan, size) for name, plan in plans.items()}
            hits = {name: {s for s in gold.intersection(intervals) - changed
                           if _complete(intervals[s], len(data[s]))}
                    for name, (intervals, _, _) in outcomes.items()}
            for name, actual in {**{n: n for n in plans}, **chosen}.items():
                _, used, opens = outcomes[actual]
                full = hits[actual] == gold
                counts = results.setdefault((k, name), Counter())
                counts.update(full=int(full), multi=int(full and len(gold) > 2), size=used, opens=opens,
                              gain=len(hits[actual] - hits["base"]), loss=len(hits["base"] - hits[actual]))
                if name in chosen:
                    counts["pick_" + actual] += 1
                for other in ("base", "weighted" if k == 8 else "walk", "center"):
                    ref = hits[chosen.get(other, other)] == gold
                    counts["w_" + other] += full and not ref
                    counts["l_" + other] += ref and not full
            results[k, "joint"]["oracle"] += any(h == gold for h in hits.values())
    for k in (3, 8):
        for name in ("center", "joint"):
            counts = results[k, name]
            picks = [(key[5:], number) for key, number in counts.items() if key.startswith("pick_")]
            counts["random_mean"] = (sum(results[k, key]["full"] * number for key, number in picks)
                                     / sum(number for _, number in picks))
    return results
