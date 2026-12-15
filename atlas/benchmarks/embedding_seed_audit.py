"""Attribute source-level changes after fusion under matched search budgets.

Run embedding_search_seeds.replay with attribution=True. A pool contains
the union of the top 16 lexical and 16 latent proposals. Count changed
rankings by span, then grade full verified sources. Seed means a source
represented among the first four proposals, even if a later read was
needed to finish it. Outside means absent from the entire proposal pool
and thus brought in by downstream search. Decisive counts sources on
questions that became complete, which may exceed the question count.

The restored arm holds shared candidates in their joint positions and
replaces joint-only candidates with the displaced centered ones in their
original relative order before fusion. This is one explicit intervention,
not a unique decomposition of the ranking change.

On the 400 TRAIN questions in embedding_search_seeds, joint vs centered
changed top-16 membership 350 times, the ordered four fused seeds 158
times and their membership 98 times. Counts below are question-source
pairs gained/lost after verified reads, not unique paragraphs.

                seed    other candidate    outside    complete wins/losses
    2Wiki       3/4           0/1             3/1              4/4
    MuSiQue     3/2           0/0             0/0              1/0

Joint completed 256 vs restored 254 (two wins and zero losses). Only
three of nine gained sources were absent from the centered + lexical
pool. The outside column uses the winning source's own arm for gains
and the displaced source's original arm for losses. These are different
comparisons, so their counts must not be added.
"""
from collections import Counter

from atlas.benchmarks.embedding_search_seeds import fuse
from atlas.benchmarks.native_musique_navigation import _complete, _read


def restore_candidates(center, joint):
    """Replace entrants in joint order with displaced spans in centered order."""
    if len(center) != len(joint) or len(set(center) | set(joint)) == 0:
        raise ValueError("expected equally sized nonempty rankings")
    if len(set(center)) != len(center) or len(set(joint)) != len(joint):
        raise ValueError("expected unique spans")
    displaced = iter(p for p in center if p not in joint)
    return tuple(p if p in center else next(displaced) for p in joint)


def diagnose(index, rank, paths, data, cases, changed, encode_query):
    counts = Counter()
    for question, gold in cases:
        vector = encode_query(question)
        center = rank._follow(vector, k=16)
        joint = rank(vector, k=16)
        lexical = index.shortlist(question, 16384, "bm25", False, max_opens=16)
        baseline = index.shortlist(question, 8192, "two_pass", False, max_opens=8)
        _, budget, calls = _read(paths, baseline, 8192)
        if calls != 8:
            raise ValueError("audit assumes four seeds and four follow-up slots")
        seeds = {"center": fuse(lexical, center), "joint": fuse(lexical, joint),
                 "restored": fuse(lexical, restore_candidates(center, joint))}
        counts["questions"] += 1
        counts["changed_candidates"] += set(center) != set(joint)
        counts["changed_seeds"] += seeds["center"][:4] != seeds["joint"][:4]
        counts["changed_seed_set"] += set(seeds["center"][:4]) != set(seeds["joint"][:4])
        hits = {}
        for name, candidates in seeds.items():
            order = index.shortlist(question, budget, "two_pass", False,
                                    max_opens=calls, ranked=candidates)
            intervals, _, _ = _read(paths, order, budget)
            hits[name] = {s for s in gold.intersection(intervals) - changed
                          if _complete(intervals[s], len(data[s]))}
            counts[name] += hits[name] == gold
        for ref in ("center", "restored"):
            counts["wins_" + ref] += hits["joint"] == gold and hits[ref] != gold
            counts["losses_" + ref] += hits[ref] == gold and hits["joint"] != gold
        for a, b, label in (("joint", "center", "gain"), ("center", "joint", "loss")):
            for source in hits[a] - hits[b]:
                counts[label] += 1
                if source in {p.source_id for p in seeds[a][:4]}:
                    kind = "seed"
                elif source in {p.source_id for p in seeds[a]}:
                    kind = "other_candidate"
                else:
                    kind = "outside_candidates"
                counts[label + "_" + kind] += 1
                if source not in {p.source_id for p in seeds[b]}:
                    counts[label + "_absent_other_pool"] += 1
                if hits[a] == gold:
                    counts[label + "_decisive_" + kind] += 1
    return counts
