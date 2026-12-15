"""Measure candidate competition on separate MuSiQue TRAIN questions only.

Run python -m atlas.benchmarks.native_evidence_competition TRAIN_JSONL.
Freeze the full-panel BM25 order, then independently admit each unjudged
source with probability p. All its spans enter together. This isolates
competition at a fixed score, without refitting IDF or labeling new negatives.
These are proposal ceilings for that order, never verified answer scores.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from atlas.benchmarks.native_musique_navigation import FollowIndex, NavigationIndex, training_panel
from atlas.benchmarks.verified_opens import follow_prompt


def completion_curve(ranked, positives, negatives, k=16):
    """Expected complete sets at 0, 25, 50, 75 and 100% unjudged source inclusion.

    Pass a unique pointer order before top-k truncation. Omit any already
    opened seed from both the order and labels. Absent positives always miss.
    """
    remaining, rivals = set(positives), set(negatives)
    if not remaining or remaining & rivals or k < 1:
        raise ValueError("expected disjoint labels, required spans and a positive cutoff")
    room = k
    extra = Counter()
    for p in ranked:
        if p in remaining or p in rivals:
            room -= 1
            remaining.discard(p)
            if not remaining or room < 0:
                break
        else:
            extra[p.source_id] += 1
    if remaining or room < 0:
        return np.zeros(5)
    # A set completes iff at most room extra spans precede the last required
    # one. Truncate the distribution since excess counts can never recover.
    prob = np.arange(5)[:, None] / 4
    mass = np.zeros((5, room + 1))
    mass[:, 0] = 1
    for size in extra.values():
        kept = mass * (1 - prob)
        if size <= room:
            kept[:, size:] += mass[:, :-size] * prob
        mass = kept
    return mass.sum(axis=1)


def _paired_follow(question, follow, passage, blend, positives, negatives):
    """Compare unread proposals. All four orders already exclude the opened seed."""
    before, after, alone, mixed = (set(row[:16]) for row in (question, follow, passage, blend))
    pos, neg = set(positives), set(negatives)
    judged = [p for p in follow if p in pos or p in neg][:16]
    crowded = pos.issubset(judged) and not pos <= after
    gained = (after - before) & pos
    unjudged = after - before - pos - neg
    return Counter(questions=1, before=int(pos <= before), after=int(pos <= after),
                   blended=int(pos <= mixed), blend_gains=int(pos <= mixed and not pos <= after),
                   blend_losses=int(pos <= after and not pos <= mixed),
                   new_required=len(gained), required_in_passage_rank=len(gained & alone),
                   new_unjudged=len(unjudged), unjudged_in_passage_rank=len(unjudged & alone),
                   crowded=int(crowded), crowded_new_unjudged=len(unjudged) if crowded else 0,
                   crowded_in_passage_rank=len(unjudged & alone) if crowded else 0)


def run(path):
    totals = defaultdict(Counter)
    paired = defaultdict(Counter)
    for panel in range(2):
        docs, _, plan = training_panel(path, panel, temperature=.1, weight=1., separate=True, follow=True)
        data = {n: doc.encode() for n, doc in zip(plan.names, docs, strict=True)}
        index = NavigationIndex(FollowIndex(plan.pointers, data))

        def order(scores, exclude=None):
            return [index.pointers[j] for j in np.argsort(-scores, kind="stable")
                    if scores[j] > 0 and index.pointers[j] != exclude]

        prompts = iter(plan.labels)
        for question in prompts:
            initial = index._scores(question, "bm25")
            base = order(initial)
            pos, neg = plan.labels[question]
            seed = base[0] if base else None
            group = "support" if seed in pos else "distractor" if seed in neg else "other"
            rows = [("question", base, pos, neg)]
            if seed is not None:
                raw = data[seed.source_id][seed.byte_start:seed.byte_end]
                prompt = follow_prompt(question, raw)
                if next(prompts, None) != prompt:
                    raise ValueError("unexpected training prompt order")
                updated = index._scores(prompt, "bm25")
                follow = order(updated, seed)
                rows.append(("follow", follow, *plan.labels[prompt]))
                # Fixed equal contribution in score space. No label-dependent
                # choice of interpolation or change to the serving policy.
                blend = initial / np.linalg.norm(initial) + updated / np.linalg.norm(updated)
                passage = order(index._scores(raw.decode(), "bm25"), seed)
                counts = _paired_follow(base[1:], follow, passage, order(blend, seed), *plan.labels[prompt])
                for key in (group, "all", f"panel_{panel}"):
                    paired[key].update(counts)
            for mode, ranked, required, rivals in rows:
                curve = completion_curve(ranked, required, rivals)
                for name in (group, "all"):
                    c = totals[mode + "_" + name]
                    c.update(questions=1, missing_score=int(not set(required).issubset(ranked)))
                    c.update({str(i * 25): float(v) for i, v in enumerate(curve)})
    return dict(expected_complete_at_16=dict(totals), paired_unread_at_16=dict(paired))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(json.dumps(run(parser.parse_args().path), indent=2))
