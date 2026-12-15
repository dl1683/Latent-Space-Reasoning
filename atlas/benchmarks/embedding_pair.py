"""One-query pair proposals on a shared packed joint and centered basis.

Construct PairPlanner(rank) on a joint_then_centered snapshot. Call
plan(encode_query(question)) before any opens. Pass the returned pointers
to a verified reader on the same generation. No graph, source text or
follow-up encoder is used to propose either span.

The first span is chosen from the centered rows. Let a be the projection
of the question onto that span's direction and r the remaining question.
Rank the second span by C r + (J - C) a. C and J are the centered and
joint document matrices. This uses the part of the question already
covered by the lead only to measure the change in destination affinity.

Exploratory public TRAIN results on the frozen 8B caches, rank 512.
All arms made two verified opens per question with a 2048 byte cap.
Wins and losses compare context to residual. Null means average simulated
completion after 1000 independent shuffles of eligible boosts per query.

    Panel (80 each)    plan  residual  context  wins/losses  null mean
    2Wiki first          30        30       33          3/0     29.415
    2Wiki next           32        36       37          2/1     35.571
    MuSiQue dev          20        21       23          4/2     20.089

All panels were previously inspected. No independent confirmation.
On embedding_switch seeds 17, 43, 91 the context arm had zero paired
two-read successes at ranks 512 and 128. Do not rely on it for edits.

Frozen third-group check (issue 6 comment 7732179281). Run replay on
each tuple from embedding_2wiki.pair_corpora. Same 80 new questions,
51 feasible and still reachable after the centered first read in both.

    Corpus           plan  residual  context  wins/losses  null >= context
    Expanded 2400      34        43       45          2/0        64/1000
    Isolated  800      38        44       46          2/0         4/1000

Only two discordant completions in each comparison. These are repeated
questions across two corpus sizes, not two independent replications.
"""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from atlas.benchmarks.native_session import bind_embeddings
from atlas.benchmarks.verified_opens import OpenLedger, read_ranked
from atlas.engine import Atlas


class PairPlanner:
    def __init__(self, rank):
        rank._binding.validate()
        if rank._follow is None:
            raise ValueError("expected a joint_then_centered ranker")
        self.rank = rank
        self.lengths = torch.tensor([p.byte_end - p.byte_start for p in rank._pointers])

    def _parts(self, vector, max_bytes):
        rank = self.rank
        rank._binding.validate()
        base = rank._follow.plan(vector, max_opens=2, max_bytes=max_bytes, candidate_limit=128)
        if not base:
            return base, None
        q = rank._query(vector)
        centered = rank._follow._rows.documents
        joint = rank._rows.documents
        i = rank._pointers.index(base[0])
        direction = torch.nn.functional.normalize(centered.codes[i].float(), dim=0)
        along = torch.dot(q, direction) * direction
        residual = q - along
        standalone = centered.project(residual)
        context = joint.project(along) - centered.project(along)
        allowed = self.lengths <= max_bytes - self.lengths[i]
        allowed[i] = False
        return base, (standalone, context, residual, allowed)

    def _select(self, base, scores, allowed):
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite routing scores")
        if not allowed.any() or scores.max() == scores.min():
            return base
        j = int(scores.masked_fill(~allowed, -torch.inf).argmax())
        return base[0], self.rank._pointers[j]

    def plan(self, vector, *, max_bytes=2048):
        """Return at most two distinct pointers, in read order."""
        base, parts = self._parts(vector, max_bytes)
        if parts is not None:
            standalone, context, _, allowed = parts
            base = self._select(base, standalone + context, allowed)
        self.rank._binding.validate()
        return base

    def _controls(self, vector, max_bytes, rng, draws):
        base, parts = self._parts(vector, max_bytes)
        if parts is None:
            raise ValueError("audit needs an affordable lead")
        standalone, context, residual, allowed = parts
        joint = self.rank._rows.documents.project(residual)
        plans = {"plan": base}
        for name, scores in (("residual", standalone), ("context", standalone + context),
                             ("joint_residual", joint), ("full", joint + context)):
            plans[name] = self._select(base, scores, allowed)
        # Offline null. Shuffle only eligible destination boosts for this
        # question. Preserve the first read, affordable set and base scores.
        ids = torch.where(allowed)[0].numpy()
        if not len(ids):
            raise ValueError("audit needs an affordable second span")
        boosts = np.broadcast_to(context.numpy()[ids], (draws, len(ids)))
        shuffled = rng.permuted(boosts, axis=1)
        shuffled += standalone.numpy()[ids]
        selected = ids[shuffled.argmax(axis=1)]
        self.rank._binding.validate()
        return plans, selected


def replay(data, cases, changed, encode_documents, encode_query, *, draws=1000):
    """Use the frozen embedding_2wiki conventions on public TRAIN development data.

    Real arms verify both reads independently. Null counts are simulated from
    source identities and lengths. They are not verified harness successes.
    Each question must require at least two distinct source paragraphs.
    """
    rng = np.random.default_rng(42)
    null = np.zeros(draws, dtype=int)
    counts = {}
    atlas = Atlas()
    with TemporaryDirectory() as tmp:
        directory = Path(tmp) / "index"
        paths = {name: Path(tmp) / name for name in data}
        for name, path in paths.items():
            path.write_bytes(data[name])
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
        rank = bind_embeddings(atlas, directory, data, encode_documents, mode="joint_then_centered",
                               int8=True, projection_rank=512)
        planner = PairPlanner(rank)
        whole = {p.source_id: i for i, p in enumerate(rank._pointers)
                 if p.byte_start == 0 and p.byte_end == len(data[p.source_id])}
        for question, gold in cases:
            vector = encode_query(question)
            orders, shuffled = planner._controls(vector, 2048, rng, draws)
            if orders["context"] != planner.plan(vector):
                raise ValueError("audit and harness plan disagree")
            if len(gold) < 2:
                raise ValueError("expected multi-source questions")
            lead = orders["plan"][0]
            feasible = (len(gold) == 2 and not gold & changed and gold <= whole.keys()
                        and sum(len(data[n]) for n in gold) <= 2048)
            reachable = feasible and lead.source_id in gold and rank._pointers[whole[lead.source_id]] == lead
            if reachable:
                target, = gold - {lead.source_id}
                null += shuffled == whole[target]
            successes = {}
            for name, order in orders.items():
                ledger = OpenLedger(paths, 2, 2048)
                pairs = read_ranked(ledger, question, lambda _: order, validate=rank._binding.validate)
                hits = {p.source_id for p, raw in pairs if raw == data[p.source_id]} & (gold - changed)
                successes[name] = hits == gold
                row = counts.setdefault(name, Counter())
                row.update(questions=1, complete=int(hits == gold), supports=len(hits),
                           feasible=int(feasible), reachable=int(reachable),
                           calls=ledger.calls, bytes=ledger.bytes_read)
            for name, success in successes.items():
                counts[name].update(wins=int(success and not successes["residual"]),
                                    losses=int(not success and successes["residual"]),
                                    changes=int(orders[name] != orders["residual"]))
    return counts, null
