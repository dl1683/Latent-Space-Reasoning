"""Heading mentions as a sparse cross-source index for paragraph corpora.

Given a paired rank and a PhraseGraph from the same snapshot, construct
bank = embedding_corpus_votes.Incoming(rank, graph) once. Bind
links = MentionIndex(bank, data). For an ordinary two-pass base order
of at least four proposals and its fused candidate pool, call
links.read(fresh_ledger, question, base, pool). It protects four proposals
and inserts up to two pointers before resuming the existing order. The
ledger verifies every read. Rebuild on corpus changes.

Compile headings from first lines, matching unique sequences of two or
more Atlas tokens anywhere in another paragraph's body, including across
span boundaries. Every span in the referring source inherits the links.
The weight is 1/sqrt(1 + first matching token position). Take the strongest
vote per destination, skipping lead sources. The graph stores pointers by
position and weights. Its CSR arrays alone use 20032 bytes for 780 edges
on pooled 2Wiki, 5104 for 206 on fifth, 6300 for 116 on MuSiQue. The
surrounding snapshot, vectors, maps and build workspace cost extra.

Use the embedding_corpus_votes replay and assess recipe with mentions=True.
For unique_hits pass labels, receipts from the previous replay without
mentions, new receipts and changed. MuSiQue uses the 80 development TRAIN
cases from embedding_coverage, graded by calling embedding_sentence_audit.grade
with the entire byte range of each required source as its single label.
All questions were previously examined. Lex uses the lexical shortlist.
Base uses centered 8B fusion, fusion_base uses joint 8B fusion. All
variants spend within the same actual lexical calls and bytes per case.

                      2Wiki sentences     Calls   Bytes     MuSiQue paragraphs
                      320   80   400                             80
    lex_base          247   67   314      3200   1138681         40
    lex_mention       262   71   333      3165   1125852         43
    base              249   67   316      3088   1073283         44
    center_local      261   68   329      3043   1064902         52
    mention           268   73   341      3069   1075437         47
    shuffled          217   62   279      3083   1054166         40
    fusion_base       248   68   316      3082   1079362         45
    fusion_mention    268   73   341      3064   1080325         47

On 2Wiki, mention wins/loses 30/5 vs base, 23/11 vs center_local and
23/15 vs lex_mention. Joint vs centered fusion with mentions trades 3/3.
Weighting each link by its lead's positive centered or joint score also
gets 341. Multiplying additionally by the destination score gets 336 or
337. Shuffled permutes destination indices with the bank's fixed seed.
It can target non-opening spans, so this is a coarse corruption check.

Of 138 required question-source pairs outside the original centered fusion
pool, mention recovers 118 vs 94 base (27 gained, 3 lost). Nine are absent
from the union of five previous controls. Only one remains unique after
including both lexical runs. Joint fusion with mentions gets 119, nine
and zero respectively. The earlier joint_local gets zero unique against
the five controls. This is a useful title-specific option, with no clear
joint-specific advantage. On MuSiQue center_local beats mention 5/0.
No answer quality or general corpus claim.
"""
from collections import defaultdict
from hashlib import sha256

import numpy as np
from scipy.sparse import csr_matrix

from atlas.chunk import tokenize_generic
from atlas.benchmarks.verified_opens import read_ranked


def heading_body(raw):
    """A single line is body text. Preserve original byte positions for all sources."""
    title, sep, body = raw.decode().partition("\n")
    return (title, body) if sep else ("", title)


def compile_mentions(pointers, data):
    """Match unambiguous multi-token headings anywhere in other source bodies."""
    groups = defaultdict(list)
    for i, p in enumerate(pointers):
        groups[p.source_id].append(i)
    parts, starts = {}, {}
    for key, ids in groups.items():
        raw = data[key]
        end = 0
        for i in sorted(ids, key=lambda j: pointers[j].byte_start):
            p = pointers[i]
            if p.byte_start != end or sha256(raw[end:p.byte_end]).hexdigest() != p.sha256:
                raise ValueError("expected a contiguous verified snapshot")
            end = p.byte_end
            if not p.byte_start:
                starts[key] = i
        if end != len(raw):
            raise ValueError("expected complete source")
        parts[key] = mention_tokens(raw)
    return match_mentions([p.source_id for p in pointers], groups, starts, parts)


def mention_tokens(raw):
    title, body = heading_body(raw)
    return tuple(tokenize_generic(title)), tuple(tokenize_generic(body))


def match_mentions(sources, groups, starts, parts):
    """Recompute ambiguity and destinations across all verified sources."""
    heads = defaultdict(list)
    for key, (tokens, _) in parts.items():
        if len(tokens) >= 2:
            heads[tokens].append(starts[key])
    trie = {}
    for tokens, ids in heads.items():
        if len(ids) != 1:
            continue
        node = trie
        for word in tokens:
            node = node.setdefault(word, {})
        node[None] = ids[0]
    src, dst, weights = [], [], []
    for key, (_, tokens) in parts.items():
        matches = {}
        for start in range(len(tokens)):
            node = trie
            for j in range(start, len(tokens)):
                node = node.get(tokens[j])
                if node is None:
                    break
                if None in node and sources[node[None]] != key:
                    matches.setdefault(node[None], 1 / (start + 1) ** .5)
        for i in groups[key]:
            for target, weight in matches.items():
                src.append(i)
                dst.append(target)
                weights.append(weight)
    return csr_matrix((np.asarray(weights, dtype=np.float32), (src, dst)),
                      shape=(len(sources), len(sources)))


class MentionIndex:
    """Bind once to a paired snapshot. No source text retained by this table."""

    def __init__(self, bank, data):
        self.bank = bank
        bank.rank._binding.validate()
        self.links = compile_mentions(bank.pointers, data)
        bank.rank._binding.validate()

    @classmethod
    def from_compiled(cls, bank, links):
        """Bind precomputed links in the exact pointer order supplied by the caller."""
        bank.rank._binding.validate()
        if links.shape != (len(bank.pointers), len(bank.pointers)):
            raise ValueError("inconsistent link shape")
        obj = cls.__new__(cls)
        obj.bank, obj.links = bank, links
        return obj

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.links.data, self.links.indices, self.links.indptr))

    def read(self, ledger, question, base, pool=()):
        """Use the unweighted mention policy on an existing search plan and fresh ledger."""
        base = tuple(base)
        extra = self.propose(base[:4])
        order = tuple(dict.fromkeys((*base[:4], *extra, *base[4:], *pool)))
        if any(p not in self.bank.pos for p in order):
            raise ValueError("unknown snapshot pointer")
        return read_ranked(ledger, question, lambda _: order, validate=self.bank.rank._binding.validate)

    def propose(self, seeds, scores=None, *, destination=False, rotate=False):
        """Scores from Incoming.scores in graph order. No scores means position only."""
        bank = self.bank
        bank.rank._binding.validate()
        if len(seeds) != 4 or len(set(seeds)) != 4 or not all(p in bank.pos for p in seeds):
            raise ValueError("expected four snapshot leads")
        if scores is not None and (scores.shape != (len(bank.pos),)
                                   or not np.isfinite(scores).all() or (scores < 0).any()):
            raise ValueError("invalid scores")
        if scores is None and destination:
            raise ValueError("destination requires scores")
        blocked = {p.source_id for p in seeds}
        votes = {}
        for p in seeds:
            i = bank.pos[p]
            row = self.links.getrow(i)
            for j, weight in zip(row.indices, row.data, strict=True):
                if rotate:
                    j = bank.shuffle[j]
                target = bank.pointers[j]
                if target.source_id in blocked:
                    continue
                value = float(weight)
                if scores is not None:
                    value *= scores[i]
                    if destination:
                        value *= scores[j]
                if value > 0:
                    votes[target] = max(votes.get(target, 0.), value)
        bank.rank._binding.validate()
        return tuple(sorted(votes, key=votes.get, reverse=True)[:2])


def proposals(index, seeds, scores):
    out = {"mention": index.propose(seeds), "shuffled": index.propose(seeds, rotate=True)}
    for label, values in scores.items():
        out[label + "_lead"] = index.propose(seeds, values)
        out[label + "_both"] = index.propose(seeds, values, destination=True)
    return out


def unique_hits(labels, prior, current, changed):
    """Offline source-level differences against the earlier corpus vote controls."""
    from collections import Counter
    from atlas.benchmarks.embedding_sentence_audit import covered

    counts = Counter()
    for target, (old, pool), (arms, other_pool) in zip(labels, prior, current, strict=True):
        if set(pool) != set(other_pool) or any(old[k] != arms[k] for k in
                                              ("base", "plain", "center_local", "joint_local")):
            raise ValueError("unmatched controls")

        def hits(reads):
            return {s for s in target.keys() - set(pool) - changed
                    if all(covered(reads.get(s, ()), a, b) for a, b in target[s])}

        controls = ("base", "plain", "center_local", "center_all", "center_direct")
        previous = set().union(*(hits(old[k]) for k in controls))
        lexical = hits(arms["lex_base"]) | hits(arms["lex_mention"])
        for name in ("joint_local", "mention", "fusion_mention"):
            new = hits(arms[name]) - previous
            counts[name] += len(new)
            counts[name + "_beyond_lexical"] += len(new - lexical)
    return counts
