"""Offline anchor navigation on pooled public 2Wiki TRAIN 8B passage vectors."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.embedding_2wiki import _training_panels
from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_source_map import prepare
from atlas.engine import Atlas


def orders(rows, links, query):
    """Same first proposal for every policy. No labels or panel identities."""
    scores = rows @ query
    ranked = np.argsort(-scores, kind="stable").tolist()
    anchor = ranked[0]
    neighbors = np.argsort(-(rows @ rows[anchor]), kind="stable").tolist()
    related = set(links.getrow(anchor).indices)
    return dict(question=ranked, anchor=[anchor]+[i for i in neighbors if i != anchor],
                mentions=[anchor]+sorted(ranked[1:], key=lambda i: i not in related))


def evaluate(rows, links, questions, gold, *, limits=(2, 8), permutations=0):
    """Compare equal shortlist sizes. No claim of verified reads."""
    rows, questions = unit(rows), unit(questions)
    links = links.maximum(links.T).tocsr()
    results = []
    rng = np.random.default_rng(27)
    # One shared relabeling of all destinations per trial. Preserve source
    # degrees and label co-occurrence but destroy the destination identity.
    shuffled = [rng.permutation(len(rows)) for _ in range(permutations)]
    totals = {limit: np.zeros(permutations, dtype=int) for limit in limits}
    for q, target in zip(questions, gold, strict=True):
        plans = orders(rows, links, q)
        first = plans["question"][0]
        related = links.getrow(first).indices
        if permutations:
            ranking = plans["question"]
            positions = np.argsort(ranking)
            for trial, mapping in enumerate(shuffled):
                candidates = sorted(mapping[related], key=positions.__getitem__)
                prefix = list(dict.fromkeys([first, *candidates, *ranking[1:max(limits)]]))
                for limit in limits:
                    totals[limit][trial] += target.issubset(prefix[:limit])
        for limit in limits:
            result = dict(limit=limit, first=int(first in target),
                          linked=int(bool(links.getrow(first).nnz)), supports=len(target))
            for name, plan in plans.items():
                hits = target.intersection(plan[:limit])
                result[name] = int(hits == target)
                result[name+"_extra"] = int(bool(hits - {first}))
            results.append(result)
    return results, totals


def pooled(wiki, musique, docs, queries):
    """Use the six consecutive 80-question groups with the original span cache."""
    panels = _training_panels(wiki, musique, tuple(range(0, 480, 80)), candidate_count=4096)
    data = {key: raw for group, _, _ in panels for key, raw in group.items()}
    cases = [case for _, group, _ in panels for case in group]
    if len(data) != 4800 or len(cases) != 480:
        raise ValueError("unexpected panel size")
    return prepare_corpus(data, cases, docs, queries)


def prepare_corpus(data, cases, docs, queries):
    """Pool each source's normalized span vectors and align whole-source evidence."""
    with TemporaryDirectory() as tmp:
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=sorted(data.items()), persist_dir=Path(tmp))
        binding, heads, rows, links = prepare(atlas, tmp, data, docs)
        positions = {p.source_id: i for i, p in enumerate(heads)}
        targets = [{positions[key] for key in target} for _, target in cases]
        vectors = np.stack([queries(q) for q, _ in cases])
        binding.validate()
        return [data[p.source_id] for p in heads], rows, links, vectors, targets


def replay(wiki, musique, docs, queries, *, permutations=100):
    _, rows, links, vectors, targets = pooled(wiki, musique, docs, queries)
    return evaluate(rows, links, vectors, targets, permutations=permutations)
