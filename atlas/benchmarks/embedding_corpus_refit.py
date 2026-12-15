"""Measure the effect of a corpus refit on a fixed set of candidates.

Run with the same public TRAIN inputs and cached 8B encoder as
embedding_hybrid_controls. Supply the 20 survey prompts in the order
in embedding_map_session.md, groups A through D, focal prompt first.
"""
import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_source_map import BinaryRows


def _scores(rows, queries, center, binary):
    docs = unit(rows - center) if center is not None else rows
    q = unit(queries - center) if center is not None else queries
    if binary:
        table = BinaryRows(docs)
        return np.stack([table.scores(v) for v in q]) / np.sqrt(rows.shape[1])
    return q @ docs.T


def _overview(scores):
    groups = [(0, 2), (2, 4), (4, 16), (16, 20)]
    winners, cuts = [], []
    for a, b in groups:
        block = scores[a:b]
        best = block.max(axis=0)
        winners.append(np.where((block == best).sum(axis=0) == 1, block.argmax(axis=0), -1))
        cuts.append(block[1:].max(axis=0))
    grid = scores[[0, 2, 4, 16], None, :] > np.stack(cuts)
    return np.stack(winners), grid


def _compare(before, after, gold, k):
    old, left = _overview(before[:20])
    new, right = _overview(after[:20])
    a, b = (np.argsort(-s[20:], axis=1, kind="stable")[:, :k] for s in (before, after))
    hits = [np.array([bool(g) and g.issubset(row) for g, row in zip(gold, ranks, strict=True)])
            for ranks in (a, b)]
    x, y = hits
    return dict(group_changes=(old != new).sum(axis=1).tolist(),
                any_group=int((old != new).any(axis=0).sum()),
                any_cross=int((left != right).any(axis=(0, 1)).sum()),
                lost=(left & ~right).sum(axis=2).tolist(),
                gained=(~left & right).sum(axis=2).tolist(),
                first=int((a[:, 0] != b[:, 0]).sum()),
                set_changes=int((np.sort(a) != np.sort(b)).any(axis=1).sum()),
                before=int(x.sum()), after=int(y.sum()),
                wins=int((y & ~x).sum()), losses=int((x & ~y).sum()))


def compare(prepared, removed, topics, questions, labels, changed, query, *, k=8):
    """Drop a collection from the mean only. Keep candidates and their order fixed."""
    binding, pointers, rows, _ = prepared
    binding.validate()
    ids = [p.source_id for p in pointers]
    removed = set(removed)
    if not removed or not removed.issubset(ids) or len(set(ids)) != len(ids):
        raise ValueError("expected distinct sources and a known removal set")
    retained = [i for i, s in enumerate(ids) if s not in removed]
    index = {ids[i]: j for j, i in enumerate(retained)}
    if type(k) is not int or not 1 <= k <= len(index):
        raise ValueError("invalid shortlist size")
    if len(topics) != 20 or len(set(topics)) != 20 or not len(questions) or len(questions) != len(labels):
        raise ValueError("expected 20 survey topics and matched questions")
    gold = []
    for label in labels:
        if not label or not set(label).issubset(index):
            raise ValueError("expected support in retained sources")
        gold.append(set() if set(label).intersection(changed) else {index[s] for s in label})
    q = unit(np.stack([query(t) for t in (*topics, *questions)]))
    subset = rows[retained]
    result = {}
    for binary, name in [(False, "float"), (True, "bits")]:
        independent = _scores(subset, q, None, binary)
        mixed = _scores(subset, q, rows.mean(0), binary)
        refit = _scores(subset, q, subset.mean(0), binary)
        result[name] = dict(refit=_compare(mixed, refit, gold, k),
                            centering=_compare(independent, mixed, gold, k))
    binding.validate()
    return result
