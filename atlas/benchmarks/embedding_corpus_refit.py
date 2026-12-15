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


def verified_replay(prepared, removed, questions, query, search, paths):
    """Compare three means under identical candidate, graph and lexical controls.

    Supply LocalSearch for the complete bound snapshot. Filter excluded
    sources from all proposals. Return private verified interval traces in
    embedding_hybrid_controls.assess format. No labels enter the planner.
    """
    from atlas.benchmarks.embedding_search_seeds import fusion_scores
    from atlas.benchmarks.embedding_source_map import SourceMap
    from atlas.benchmarks.verified_opens import OpenLedger, read_ranked

    binding, pointers, rows, _ = prepared
    binding.validate()
    if search._binding is not binding:
        raise ValueError("expected search for this generation")
    removed = set(removed)
    ids = [p.source_id for p in pointers]
    if not removed or not removed < set(ids):
        raise ValueError("expected a nonempty proper subset")
    retained = [i for i, s in enumerate(ids) if s not in removed]
    subset = rows[retained]
    graph = SourceMap(prepared)
    questions = tuple(questions)
    q = unit(np.stack([query(t) for t in questions]))
    binding.validate()
    lexical = [tuple(dict.fromkeys(p for p in search(t) if p.source_id not in removed))[:16]
               for t in questions]
    results = [{} for _ in questions]
    for binary, mode in [(False, "float"), (True, "bits")]:
        for fit, center in [("independent", None), ("mixed", rows.mean(0)), ("refit", subset.mean(0))]:
            scores = _scores(subset, q, center, binary)
            for j, question in enumerate(questions):
                binding.validate()
                top = np.argsort(-scores[j], kind="stable")[:16]
                bare = tuple(pointers[retained[i]] for i in top)
                expanded = tuple(p for p in graph.expand(bare) if p.source_id not in removed)
                weights = fusion_scores(expanded[:16], lexical[j])
                order = tuple(sorted(weights, key=weights.get, reverse=True))
                hybrid = graph._rerank_links(order, weights)
                for policy, plan in [("bare", bare), ("hybrid", hybrid)]:
                    ledger = OpenLedger(paths, 8, 3072)
                    pairs = read_ranked(ledger, question, lambda _: plan, validate=binding.validate)
                    results[j][f"{mode}_{fit}_{policy}"] = [
                        (p.source_id, p.byte_start, p.byte_end) for p, _ in pairs]
    binding.validate()
    return results
