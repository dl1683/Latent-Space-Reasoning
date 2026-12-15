"""Offline walk replay using the 8B TRAIN recipe from embedding_search_seeds.

Use replay(..., sequential=True). Encode the question once. All embedding
arms use the same centered fusion lead. At both budgets resume the original
eight-proposal plan, then fill from the fused pool if proposals do not fit.
Replan separately runs two-pass selection with the actual open cap. The
lexical two-pass receipt sets both caps per question. Grade full unchanged
sources only. The lead is proposed before affordability filtering. With a
tight byte cap it may be skipped. These are precomputed proposals, with
no additional evidence supplied to the router.

Observed on the previous 320 pooled 2Wiki and 80 MuSiQue TRAIN cases.
All rows use the existing compact five-slot tables where applicable.
The numbers measure verified coverage, not generated answers. A column
heading denotes a maximum number of opens, not actual spend.

                 2Wiki     MuSiQue    Combined     Actual opens    Actual bytes
                 3    8     3   8      3    8        3     8        3        8
    search     133  202    25  40    158  242     1200  3200   474900  1182857
    center     134  211    28  44    162  255     1186  3070   416237  1114198
    replan     140  211    28  44    168  255     1190  3070   452418  1114198
    one        118  211    23  49    141  260     1181  3055   412545  1112312
    siblings    59  205    15  50     74  255     1177  3044   384563  1105812
    walk        54  197    16  49     70  246     1178  2990   387517  1107727
    joint       54  192    19  49     73  241     1181  2987   384346  1104636
    weighted   135  215    28  52    163  267     1185  3039   415373  1106877

One inserts the lead's strongest phrase neighbor. Siblings inserts its
two strongest neighbors. Walk follows the first neighbor to a new span.
Joint walks the joint change table instead. Weighted inserts two votes
after four protected proposals, so its early effect is limited to skipped
spans. The walk vs one comparison had 1 win and 72 losses at three opens,
6 wins and 20 losses at eight. Walk vs siblings had 12/16 and 8/17.
Among 77 cases needing at least three sources, none completed at three
opens. At eight, walk completed 12, weighted 27, search 26. Do not infer
general utility from perfect coverage on the synthetic shipping networks.
In returned counters wins/losses compare to center except joint vs walk.
Gain, loss and novel are supporting sources relative to center, with
novel restricted to those absent from the initial fused proposal pool.
"""
from collections import Counter

from atlas.benchmarks.embedding_decision import walk
from atlas.benchmarks.embedding_routes import RouteTable
from atlas.benchmarks.embedding_search_seeds import fuse
from atlas.benchmarks.native_follow import PhraseGraph
from atlas.benchmarks.native_musique_navigation import _complete, _read


def _plans(order, phrase, joint, weighted):
    first = order[0]
    return {
        "center": order,
        "one": (first, *phrase[first][:1], *order[1:]),
        "siblings": (first, *phrase[first][:2], *order[1:]),
        "walk": (first, *walk(phrase, first, 2), *order[1:]),
        "joint": (first, *walk(joint, first, 2), *order[1:]),
        "weighted": (*order[:4], *weighted, *order[4:]),
    }


def diagnose(index, rank, paths, data, cases, changed, encode_query):
    graph = PhraseGraph(index, data)
    tables = {}
    for mode in ("weighted", "delta"):
        table = RouteTable.__new__(RouteTable)
        table._compile(rank, graph, mode)
        tables[mode] = table
    edges = {}
    pointers = rank._pointers
    for name, table in tables.items():
        edges[name] = {p: tuple(pointers[int(i)] for i in row if i < len(pointers))
                       for p, row in zip(pointers, table._ids, strict=True)}
    del graph
    results = {}
    for question, gold in cases:
        vector = encode_query(question)
        lexical = index.shortlist(question, 16384, "bm25", False, max_opens=16)
        pool = fuse(lexical, rank._follow(vector, k=16))
        base = index.shortlist(question, 8192, "two_pass", False, max_opens=8, ranked=pool)
        if len(base) != 8:
            raise ValueError("expected eight base proposals")
        plans = _plans(base, edges["weighted"], edges["delta"],
                       tables["weighted"].propose(vector, base[:4]))
        for k in (3, 8):
            search = index.shortlist(question, k * 1024, "two_pass", False, max_opens=k)
            receipt = _read(paths, search, k * 1024)
            _, size, calls = receipt
            if not calls or not size:
                raise ValueError("expected a nonempty search receipt")
            plans["replan"] = index.shortlist(question, k * 1024, "two_pass", False,
                                               max_opens=k, ranked=pool)
            outcomes = {}
            for name, plan in plans.items():
                ranked = tuple(dict.fromkeys((*plan, *pool)))
                picked = index.shortlist(None, size, None, False, max_opens=calls, ranked=ranked)
                outcomes[name] = _read(paths, picked, size)
            outcomes["search"] = receipt
            hits = {name: {s for s in gold.intersection(intervals) - changed
                           if _complete(intervals[s], len(data[s]))}
                    for name, (intervals, _, _) in outcomes.items()}
            for name, (_, used, opens) in outcomes.items():
                counts = results.setdefault((k, name), Counter())
                counts.update(full=int(hits[name] == gold), multi=int(hits[name] == gold and len(gold) > 2),
                              opens=opens, size=used, gain=len(hits[name] - hits["center"]),
                              loss=len(hits["center"] - hits[name]),
                              novel=len(hits[name] - hits["center"] - {p.source_id for p in pool}))
                ref = "walk" if name == "joint" else "center"
                counts["wins"] += hits[name] == gold and hits[ref] != gold
                counts["losses"] += hits[name] != gold and hits[ref] == gold
                if name == "walk":
                    for other in ("one", "siblings", "weighted", "replan", "search"):
                        counts["w_" + other] += hits[name] == gold and hits[other] != gold
                        counts["l_" + other] += hits[name] != gold and hits[other] == gold
    return results
