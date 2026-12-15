"""Spread a single query's 8B scores over the phrase graph before reads.

Use the two TRAIN panels and 8B vector callbacks from embedding_sentence_audit.
Run separately per panel. Use the same graph order when reusing scores.

    receipts = []
    costs = embedding_search_seeds.replay(*panel, docs, query, incoming_receipts=receipts)
    data, cases, changed = panel
    labels = embedding_sentence_audit.annotations(wiki, cases)
    totals, scores = assess(labels, receipts, changed, data)

All arms protect the first four proposed pointers, insert up to two, and
resume two-pass search order then the fused pool under the lexical receipt's
actual calls and bytes. Base inserts nothing. Plain is the maximum weighted
phrase vote in embedding_conditional_routes. Both replayed exactly the same
verified intervals as the prior audit. Direct inserts by latent score only.
The incoming variants take positive projected query scores to the fourth
power to emphasize strong matches. Sum via transposed phrase links and
divide by sqrt(max(1, incoming link mass)) to discount popular destinations.
Local restricts votes to the four leads. All uses every span. Shuffle
reassigns all scores across spans with a single fixed permutation, preserving
the graph. Center and joint share the int8 rank-512 basis. Even local
computes every score here to isolate the voting effect.

Exploratory results on the same 320 + 80 questions. Count all annotated
sentences verified per question. Later requires at least one annotation
after sentence zero, excluding three changed-support questions. Of the
131 later questions 120 still fit within the opening spans of the supports
and only 11 need evidence beyond them. Outside counts question-source
pairs with all their labeled sentences recovered despite no pointer from
that source in the initial lexical + centered top-16 union. Extra/lost
compares these pairs with base. Missing counts complete questions among
the 97 with at least one such source. All rates use fixed denominators.

                     Full  Later  Outside  Extra/lost  Missing  Opens   Bytes
                      400    131      138                   97
    base              316     90       94        0/0       52   3088 1073283
    plain             327    100      103      19/10       62   3046 1065892
    center_direct     292     75       41       1/54       19   3036 1052330
    center_shuffle    265     63       45       0/49       17   3033 1042013
    center_all        323     99      101      18/11       59   3051 1063775
    center_local      329    103      104      20/10       61   3043 1064902
    joint_direct      291     76       45       4/53       19   3051 1052314
    joint_shuffle     267     63       47       0/47       19   3029 1041471
    joint_all         323    100      102      18/10       59   3057 1065181
    joint_local       329    104      105      21/10       61   3050 1063841

Joint local wins/loses 23/10 vs base, 5/3 vs plain, 6/0 vs joint all
and 1/1 vs center local. Joint and centered local each complete 261 + 68.
Expansion helps over direct suggestions, but the evidence favors neither
joint rows over centered rows nor global voting over local. The fixed
first four may already exclude useful leads. No answer or latency claim.
"""
from collections import Counter

import numpy as np
import torch

from atlas.benchmarks.embedding_conditional_routes import ConditionalRoutes
from atlas.benchmarks.embedding_search_seeds import fuse
from atlas.benchmarks.native_follow import PhraseGraph
from atlas.benchmarks.native_musique_navigation import _read


class Incoming:
    """Accumulate votes from all spans, normalized for destination popularity."""

    def __init__(self, rank, graph):
        rank._binding.validate()
        self.rank = rank
        self.pointers = tuple(graph.index.pointers)
        self.pos = {p: i for i, p in enumerate(self.pointers)}
        if (rank._follow is None or len(self.pos) != len(self.pointers)
                or set(rank._pointers) != self.pos.keys()):
            raise ValueError("expected paired rows and matching graph")
        self.order = np.array([self.pos[p] for p in rank._pointers])
        self.links = graph.links.T.tocsr()
        self.scale = np.sqrt(np.maximum(1., self.links.sum(axis=1).A1))
        self.shuffle = np.random.default_rng(27).permutation(len(self.pos))

    def scores(self, vector, *, joint):
        q = self.rank._query(vector)
        view = getattr(self.rank, "joint", self.rank) if joint else self.rank._follow
        values = view._rows.documents.project(q)
        scores = np.empty(len(self.pos))
        scores[self.order] = torch.clamp_min(values, 0).numpy()
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite query scores")
        self.rank._binding.validate()
        return scores

    def propose(self, scores, seeds, *, mode="all"):
        self.rank._binding.validate()
        if len(set(seeds)) != 4 or len(seeds) != 4 or not all(p in self.pos for p in seeds):
            raise ValueError("expected four snapshot leads")
        if mode not in ("all", "local", "shuffle", "direct"):
            raise ValueError("unknown vote mode")
        if scores.shape != (len(self.pos),) or not np.isfinite(scores).all() or (scores < 0).any():
            raise ValueError("expected finite nonnegative scores in graph order")
        ids = [self.pos[p] for p in seeds]
        if mode == "local":
            weights = np.zeros_like(scores)
            weights[ids] = scores[ids]
        else:
            weights = scores[self.shuffle] if mode == "shuffle" else scores
        result = scores.copy() if mode == "direct" else (self.links @ (weights ** 4)) / self.scale
        result[ids] = 0
        self.rank._binding.validate()
        return tuple(self.pointers[i] for i in np.argsort(-result, kind="stable")[:2] if result[i] > 0)


def diagnose(index, rank, paths, data, cases, encode_query, receipts, *, mentions=False):
    graph = PhraseGraph(index, data)
    bank = Incoming(rank, graph)
    if mentions:
        from atlas.benchmarks.embedding_mentions import MentionIndex, proposals as mention_proposals

        mention_index = MentionIndex(bank, data)
    control = ConditionalRoutes(rank, graph)
    counts = {}
    for q, _ in cases:
        v = encode_query(q)
        lexical = index.shortlist(q, 16384, "bm25", False, max_opens=16)
        search = index.shortlist(q, 8192, "two_pass", False, max_opens=8)
        _, size, calls = _read(paths, search, 8192)
        pool = fuse(lexical, rank._follow(v, k=16))
        base = index.shortlist(q, 8192, "two_pass", False, max_opens=8, ranked=pool)
        seeds = base[:4]
        proposals = {"base": (), "plain": control.propose(v, seeds, mode="plain")}
        views = {}
        for label in ("center", "joint"):
            scores = bank.scores(v, joint=label == "joint")
            views[label] = scores
            for mode in (("local",) if mentions else ("local", "all", "shuffle", "direct")):
                proposals[label + "_" + mode] = bank.propose(scores, seeds, mode=mode)
        if mentions:
            proposals.update(mention_proposals(mention_index, seeds, views))
        row = {}
        for name, extra in proposals.items():
            order = tuple(dict.fromkeys((*seeds, *extra, *base[4:], *pool)))
            plan = index.shortlist(None, size, None, False, max_opens=calls, ranked=order)
            intervals, used, opens = _read(paths, plan, size)
            row[name] = intervals
            counts.setdefault(name, Counter()).update(used=used, opens=opens)
        if mentions:
            for label, candidates in (("lex", lexical), ("fusion", fuse(lexical, rank(v, k=16)))):
                alt = index.shortlist(q, 8192, "two_pass", False, max_opens=8, ranked=candidates)
                for suffix, extra in (("_base", ()), ("_mention", mention_index.propose(alt[:4]))):
                    name = label + suffix
                    order = tuple(dict.fromkeys((*alt[:4], *extra, *alt[4:], *candidates)))
                    plan = index.shortlist(None, size, None, False, max_opens=calls, ranked=order)
                    intervals, used, opens = _read(paths, plan, size)
                    row[name] = intervals
                    counts.setdefault(name, Counter()).update(used=used, opens=opens)
        receipts.append((row, {p.source_id for p in pool}))
    if mentions:
        counts["index"] = {"bytes": mention_index.nbytes, "links": mention_index.links.nnz}
    return counts


def assess(labels, receipts, changed, data):
    """Offline only. Count complete sets and required sources outside the fused pool."""
    from atlas.benchmarks.embedding_sentence_audit import covered, grade

    totals, scores = grade(labels, [arms for arms, _ in receipts], changed)
    for target, (arms, pool) in zip(labels, receipts, strict=True):
        outside = target.keys() - set(pool)
        totals["outside"] += len(outside)
        totals["missing"] += bool(outside)
        later = not changed.intersection(target) and any(
            a > data[s].index(b"\n") + 1 for s, spans in target.items() for a, _ in spans)
        totals["later"] += later
        found = {}
        for name, reads in arms.items():
            hits = {s for s, spans in target.items() if s not in changed
                    and all(covered(reads.get(s, ()), a, b) for a, b in spans)}
            scores[name]["outside"] += len(hits & outside)
            scores[name]["recovered"] += bool(outside) and hits == target.keys()
            scores[name]["later"] += later and hits == target.keys()
            found[name] = hits & outside
        for name, hits in found.items():
            scores[name]["extra"] += len(hits - found["base"])
            scores[name]["lost"] += len(found["base"] - hits)
    return totals, scores
