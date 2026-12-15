"""Offline diagnostic only. Never use these annotated choices in the harness.

Use the embedding_search_seeds TRAIN recipe with capacity=True. Try abstention,
then up to two distinct annotated insertions after the first four proposals,
in both orders. Resume ordinary search and verify every attempted plan under
the per-question lexical budget. Count a question once if any plan succeeds.
These are attainable outcomes with label access, not model scores or bounds
on policies that can also remove proposals or insert unrelated spans.

                             2Wiki   MuSiQue   total   >=3 sources
    plain                       211       44     255
    actual weighted             215       52     267
    actual delta                216       52     268
    weighted                      226       57     283       34
    delta                         225       58     283       33
    weighted from four seeds      234       60     294       41
    delta from four seeds         232       59     291       39
    weighted two hops             231       62     293       37
    delta two hops                230       61     291       36
    graph from two seeds          233       68     301       37
    graph from four seeds         248       69     317       46
    any annotated spans           271       75     346       53

Each compact row has five slots. Two hops includes both direct and
second-hop destinations from the first two seeds. Graph uses up to
32 outgoing edges per seed before compression. Weighted and delta
each uniquely reach two completions on the default two-seed test.
"""
from collections import Counter, defaultdict
from itertools import permutations

from atlas.benchmarks.embedding_routes import RouteTable
from atlas.benchmarks.embedding_search_seeds import fuse
from atlas.benchmarks.native_follow import PhraseGraph
from atlas.benchmarks.native_musique_navigation import _complete, _read


def _destinations(table, positions, seeds):
    pointers = table._rank._pointers
    return {pointers[int(i)] for p in seeds for i in table._ids[positions[p]] if i < len(pointers)}


def _capacity(seeds, pools, gold, verify):
    """Offline only. Test one or two annotated insertions, allowing abstention."""
    result = {}
    plain = verify(())
    for name, targets in pools.items():
        eligible = [p for p in targets if p not in seeds and p.source_id in gold]
        result[name] = plain or any(verify(pair) for k in (1, 2) for pair in permutations(eligible, k))
    return result


def diagnose(index, rank, paths, data, cases, changed, encode_query):
    graph = PhraseGraph(index, data)
    tables = {}
    for mode in ("weighted", "delta"):
        table = RouteTable.__new__(RouteTable)
        table._compile(rank, graph, mode)
        tables[mode] = table
    sources = defaultdict(set)
    for p in rank._pointers:
        sources[p.source_id].add(p)
    positions = {p: i for i, p in enumerate(rank._pointers)}
    counts = Counter()
    for question, gold in cases:
        vector = encode_query(question)
        lexical = index.shortlist(question, 16384, "bm25", False, max_opens=16)
        baseline = index.shortlist(question, 8192, "two_pass", False, max_opens=8)
        _, budget, calls = _read(paths, baseline, 8192)
        pool = fuse(lexical, rank._follow(vector, k=16))
        order = index.shortlist(question, 8192, "two_pass", False, max_opens=8, ranked=pool)
        seeds = order[:4]
        if calls != 8 or len(order) != 8:
            raise ValueError("expected eight search proposals")
        proposals = {n: t.propose(vector, seeds) for n, t in tables.items()}
        pools = {}
        for name, t in tables.items():
            first = _destinations(t, positions, seeds[:2])
            pools[name] = first
            pools[name + "_four"] = _destinations(t, positions, seeds)
            pools[name + "_twohop"] = first | _destinations(t, positions, first)
        for k in (2, 4):
            rows = [index.positions[p.unit_id] for p in seeds[:k]]
            pools[f"graph{k}"] = {index.pointers[j] for j in graph.links[rows].indices}
        pools["any"] = set().union(*(sources[n] for n in gold))
        seen = {}

        def verify(extra):
            ranked = tuple(dict.fromkeys((*seeds, *extra, *order[4:], *pool)))
            picked = index.shortlist(None, budget, None, False, max_opens=calls, ranked=ranked)
            if picked not in seen:
                intervals, _, _ = _read(paths, picked, budget)
                seen[picked] = all(n in intervals and n not in changed and _complete(intervals[n], len(data[n]))
                                   for n in gold)
            return seen[picked]

        plain = verify(())
        counts["plain"] += plain
        for name, pointers in proposals.items():
            counts[name + "_actual"] += verify(pointers)
        result = _capacity(seeds, pools, gold, verify)
        for name, success in result.items():
            counts[name] += success
            counts[name + "_multi"] += success and len(gold) > 2
        counts["delta_only"] += result["delta"] and not result["weighted"]
        counts["weighted_only"] += result["weighted"] and not result["delta"]
    return counts
