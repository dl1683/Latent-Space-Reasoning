"""Does conditioning on each lead improve discovery of its missing partner?

Use embedding_search_seeds.replay(..., conditional=True) separately on the
three public TRAIN panels and cached 8B inputs in embedding_coverage.md.
All 480 questions have been examined. This is an exploratory comparison
on the shared rank-512 int8 snapshot. No second encoder call or decoder.

Keep the same four centered fusion leads. The plain control uses all four
as voters over up to 32 phrase destinations per lead. For each destination
take the maximum over voters of positive centered query/lead cosine times
the square root of the graph weight. The existing weighted arm uses two
voters over compact five-slot rows. Both favor strong links.

The conditional arms multiply the plain vote by the positive alignment
of the destination with the query after projecting out the lead direction.
Use either centered rows or joint rows for both directions in this step.
The permutation control cyclically shifts joint alignments by one within
each lead's sorted neighbor list, including candidates later excluded.
It is a deterministic misalignment control, not a randomization test.

After up to two insertions, resume the original two-pass order then the
fused pool. Each arm gets at most the actual lexical calls and bytes per
question, graded on complete verified source sets. W/L against base.

             2Wiki  MuSiQue  Fifth  Total   W/L    Opens    Bytes
    base       211       44     54    309     -     3693   1335693
    weighted   215       52     55    322   24/11   3650   1325963
    plain      217       52     56    325   25/9    3642   1326071
    center     191       54     52    297   21/33   3650   1314887
    joint      192       54     50    296   20/33   3646   1317428
    permuted   190       41     50    281    8/36   3656   1313270

Joint beats the shifted scores 26/11 but loses to plain 10/39 and goes
4/5 against centered. Plain vs weighted is only 7/4. No default change.
Among 98 two-source questions missing exactly one source under base,
joint fixes 17, centered 16, plain 12 and weighted 13. Among the 12
whose missing source had no span in the top-16 lexical + top-16 centered
pool, the same arms fix 1, 1, 4 and 4 respectively. Looking only at the
98 baseline failures would hide the regressions on complete sets.

In those 98 cases the base read part of the missing source 50 times.
All spans of the missing source were in the pool 63 times, all spans of
both sources 61 times. For diagnosis only, put every annotated span
first, or after one or four protected leads, and verify the resulting
reads at the same limits. This completes 91, 90 and 71 cases respectively.
Restricting those successes to cases with both full sources already in
the fused pool leaves 59, 58 and 47. Two of the 98 have altered supports.
These are label-assisted checks and never enter the proposed read order.

This motivated a post-hoc test of grouping on the same questions. In
first-hit order, look up every span of the source in the snapshot and
read all of them if they fit. Otherwise skip the entire source. All
spans consume calls and bytes, including siblings outside the original
pool. This can change which of the first four leads actually get read.
The whole-source grader directly rewards this behavior. It need not
help generated answers or tasks requiring one fact from a long file.
On the 400 2Wiki cases, embedding_sentence_audit found plain grouping
reduced complete sentence evidence from 327 to 320 despite improving
complete paragraphs from 273 to 320. Keep the grouped reader opt-in.

Grouped results. W/L compares each row with its own ungrouped ranking.

             2Wiki  MuSiQue  Fifth  Total   W/L    Opens    Bytes
    base       237       44     64    345   41/5    3699   1300314
    weighted   248       54     67    369   49/2    3677   1303819
    plain      252       53     68    373   50/2    3666   1301421
    center     217       56     63    336   43/4    3669   1287356
    joint      217       55     62    334   42/4    3666   1294239
    permuted   213       43     61    317   42/6    3676   1290552

To reuse just the grouping step, bind reader = WholeSourceReader(rank)
on a complete paragraph snapshot. Call reader.read(ledger, question, order)
with a fresh OpenLedger and any ordered snapshot pointers. The returned
pairs include the verified siblings of each affordable source in byte
order. This does not require the experimental route scorer.
"""
from collections import Counter, defaultdict

import torch

from atlas.benchmarks.embedding_routes import RouteTable
from atlas.benchmarks.embedding_search_seeds import fuse
from atlas.benchmarks.native_follow import PhraseGraph
from atlas.benchmarks.native_musique_navigation import _complete, _read
from atlas.benchmarks.verified_opens import read_ranked


class ConditionalRoutes:
    """Compare a destination's query alignment after removing the seed direction."""

    def __init__(self, rank, graph):
        rank._binding.validate()
        if rank._follow is None:
            raise ValueError("expected a paired snapshot")
        self.rank = rank
        self.positions = {p: i for i, p in enumerate(rank._pointers)}
        if set(graph.index.pointers) != self.positions.keys():
            raise ValueError("graph and rank must cover the same snapshot")
        self.edges = {}
        for i, p in enumerate(graph.index.pointers):
            row = graph.links.getrow(i)
            self.edges[self.positions[p]] = (
                [self.positions[graph.index.pointers[j]] for j in row.indices],
                torch.tensor(row.data).float().sqrt())

    def propose(self, vector, seeds, *, mode="joint"):
        rank = self.rank
        q = rank._query(vector)
        if mode not in ("joint", "center", "plain", "permuted"):
            raise ValueError("unknown routing mode")
        if len(seeds) != 4 or len(set(seeds)) != 4:
            raise ValueError("expected four distinct leads")
        if not all(p in self.positions for p in seeds):
            raise ValueError("unknown lead")
        ids = [self.positions[p] for p in seeds]
        center = rank._follow._rows.documents.codes
        joint = getattr(rank, "joint", rank)._rows.documents.codes
        votes = {}
        for seed in ids:
            targets, weights = self.edges[seed]
            if not targets:
                continue
            s = torch.nn.functional.normalize(center[seed].float(), dim=0)
            strength = (q @ s).clamp_min(0)
            if mode != "plain":
                rows = center if mode == "center" else joint
                direction = torch.nn.functional.normalize(rows[seed].float(), dim=0)
                remaining = q - direction * (q @ direction)
                candidates = torch.nn.functional.normalize(rows[targets].float(), dim=1)
                affinity = candidates @ remaining
                if mode == "permuted":
                    affinity = affinity.roll(1)
                weights = weights * affinity.clamp_min(0)
            for dest, score in zip(targets, (strength * weights).tolist(), strict=True):
                if dest not in ids and score > 0:
                    votes[dest] = max(votes.get(dest, 0.), score)
        rank._binding.validate()
        return tuple(rank._pointers[i] for i in sorted(votes, key=votes.get, reverse=True)[:2])


class WholeSourceReader:
    """Group snapshot pointers once. Supply ranked pointers and a fresh ledger per query."""

    def __init__(self, rank):
        self.validate = rank._binding.validate
        self.validate()
        self.sources = {}
        for p in rank._pointers:
            self.sources.setdefault(p.source_id, []).append(p)
        self.validate()

    def read(self, ledger, question, ranked):
        self.validate()
        plan = whole_plan(ranked, self.sources, calls=ledger.max_calls, budget=ledger.max_bytes)
        return read_ranked(ledger, question, lambda _: plan, validate=self.validate)


def whole_plan(ranked, sources, *, calls, budget):
    """Greedily plan complete sources in first-hit order from a full snapshot map.

    The caller supplies every pointer per source, then verifies the returned
    order with the snapshot's usual ledger. Intended for paragraph sources.
    """
    if any(type(n) is not int or n < 0 for n in (calls, budget)):
        raise ValueError("invalid limits")
    seen, plan = set(), []
    for pointer in ranked:
        key = pointer.source_id
        if key not in sources or pointer not in sources[key]:
            raise ValueError("unknown snapshot pointer")
        if key in seen:
            continue
        seen.add(key)
        group = sorted(sources[key], key=lambda p: p.byte_start)
        if any(p.source_id != key for p in group):
            raise ValueError("inconsistent source map")
        size = sum(p.byte_end - p.byte_start for p in group)
        if len(group) <= calls and size <= budget:
            plan.extend(group)
            calls -= len(group)
            budget -= size
    return tuple(plan)


def diagnose(index, rank, paths, data, cases, changed, encode_query, *, sentence_receipts=None):
    graph = PhraseGraph(index, data)
    routes = ConditionalRoutes(rank, graph)
    weighted = RouteTable.__new__(RouteTable)
    weighted._compile(rank, graph, "weighted")
    sources = defaultdict(list)
    for p in rank._pointers:
        sources[p.source_id].append(p)
    results = {}
    for question, gold in cases:
        vector = encode_query(question)
        lexical = index.shortlist(question, 16384, "bm25", False, max_opens=16)
        search = index.shortlist(question, 8192, "two_pass", False, max_opens=8)
        _, size, calls = _read(paths, search, 8192)
        pool = fuse(lexical, rank._follow(vector, k=16))
        base = index.shortlist(question, 8192, "two_pass", False, max_opens=8, ranked=pool)
        seeds = base[:4]
        proposals = {"base": (), "weighted": weighted.propose(vector, seeds)}
        for mode in ("plain", "center", "joint", "permuted"):
            proposals[mode] = routes.propose(vector, seeds, mode=mode)
        if sentence_receipts is not None:
            proposals.update({name + "_first": extra for name, extra in proposals.items()})
            receipts = {}
        proposals.update({name + "_whole": extra for name, extra in proposals.items()
                          if not name.endswith("_first")})
        outcomes = {}
        for name, extra in proposals.items():
            order = tuple(dict.fromkeys((*seeds, *extra, *base[4:], *pool)))
            if name.endswith("_whole"):
                order = whole_plan(order, sources, calls=calls, budget=size)
            elif name.endswith("_first"):
                order = tuple(dict.fromkeys(min(sources[p.source_id], key=lambda s: s.byte_start)
                                            for p in order))
            plan = index.shortlist(None, size, None, False, max_opens=calls, ranked=order)
            intervals, used, opens = _read(paths, plan, size)
            if sentence_receipts is not None:
                receipts[name] = intervals
            hits = {s for s in gold.intersection(intervals) - changed
                    if _complete(intervals[s], len(data[s]))}
            outcomes[name] = hits
            results.setdefault(name, Counter()).update(full=int(hits == gold), used=used, opens=opens)
            if name == "base" and len(gold) == 2 and len(hits) == 1:
                counts = results[name]
                target, = gold - hits
                counts["partial_read"] += target in intervals
                counts["changed"] += bool(changed.intersection(gold))
                complete = tuple(p for p in rank._pointers if p.source_id in gold)
                counts["target_in_pool"] += set(sources[target]).issubset(pool)
                counts["both_in_pool"] += set(complete).issubset(pool)
                for label, prefix in (("free", ()), ("keep_one", seeds[:1]), ("keep_four", seeds)):
                    ranked = tuple(dict.fromkeys((*prefix, *complete)))
                    picked = index.shortlist(None, size, None, False, max_opens=calls, ranked=ranked)
                    verified, _, _ = _read(paths, picked, size)
                    if all(s in verified and s not in changed and _complete(verified[s], len(data[s]))
                           for s in gold):
                        counts[label] += 1
                        counts[label + "_pool"] += set(complete).issubset(pool)
        if sentence_receipts is not None:
            sentence_receipts.append(receipts)
        for name, hits in outcomes.items():
            counts = results[name]
            for ref in outcomes:
                counts["win_" + ref] += hits == gold and outcomes[ref] != gold
                counts["loss_" + ref] += hits != gold and outcomes[ref] == gold
            missing = gold - outcomes["base"]
            if len(gold) == 2 and len(missing) == 1:
                outside = missing.isdisjoint(p.source_id for p in pool)
                counts["one_missing"] += 1
                counts["outside"] += outside
                counts["fixed"] += hits == gold
                counts["fixed_outside"] += outside and hits == gold
    return results
