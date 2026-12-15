"""Rotate the six prior TRAIN groups through the frozen portable retrieval comparison."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from atlas.benchmarks.embedding_2wiki import _training_panels
from atlas.benchmarks.embedding_anchor_navigation import prepare_corpus
from atlas.benchmarks.embedding_mentions import compile_mentions
from atlas.benchmarks.embedding_remaining import fit
from atlas.benchmarks.embedding_remaining_replay import evaluate
from atlas.benchmarks.embedding_pair_rows import read
from atlas.benchmarks.verified_opens import OpenLedger


def _combine(groups):
    """Rebuild links using just this split. Independent source encodings are reusable."""
    bodies, vectors, prompts, targets = [], [], [], []
    for texts, rows, questions, gold in groups:
        start = len(bodies)
        targets.extend({start+i for i in case} for case in gold)
        bodies.extend(texts)
        vectors.append(rows)
        prompts.append(questions)
    if len(set(bodies)) != len(bodies):
        raise ValueError("duplicate passage payload")
    pointers = [SimpleNamespace(source_id=i, byte_start=0, byte_end=len(b),
                                sha256=sha256(b).hexdigest()) for i, b in enumerate(bodies)]
    links = compile_mentions(pointers, dict(enumerate(bodies)))
    return bodies, np.vstack(vectors), links, np.vstack(prompts), targets


def _split(panels, docs, queries):
    data = {k: raw for group, _, _ in panels for k, raw in group.items()}
    cases = [case for _, group, _ in panels for case in group]
    if (len(panels) != 6 or len(data) != 4800 or len(set(data.values())) != 4800
            or len(set(q for q, _ in cases)) != 480):
        raise ValueError("incomplete or overlapping groups")
    # Discard pooled links. Recompute every graph with its own title vocabulary.
    bodies, rows, _, vectors, _ = prepare_corpus(data, cases, docs, queries)
    positions = {body: i for i, body in enumerate(bodies)}
    groups = []
    for i, (texts, group, _) in enumerate(panels):
        if len(texts) != 800 or len(group) != 80:
            raise ValueError("unexpected fold size")
        indices = sorted(positions[b] for b in texts.values())
        local = {bodies[j]: k for k, j in enumerate(indices)}
        labels = [{local[texts[key]] for key in target} for _, target in group]
        groups.append(([bodies[j] for j in indices], rows[indices], vectors[80*i:80*(i+1)], labels))
    return groups


def lexical_control(data, cases, results):
    """Give BM25 the original dense byte spend, with its own independent first read."""
    from atlas.benchmarks.joint_mteb_diffusion import BM25Index, _tokens

    ids = sorted(data)
    index = BM25Index.build([data[k].decode() for k in ids])
    positions = {k: i for i, k in enumerate(ids)}
    receipts = [(len(data[k]), sha256(data[k]).hexdigest()) for k in ids]
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(ids))}
        for i, path in paths.items():
            path.write_bytes(data[ids[i]])
        for (question, support), result in zip(cases, results, strict=True):
            tokens = _tokens(question)
            scores, _ = index.score(tokens)
            order = np.argsort(-scores, kind="stable")
            ledger = OpenLedger(paths, 8, result["question_bytes"])
            selected = read(ledger, receipts, order)
            gold = {positions[k] for k in support}
            result.update(bm25=int(gold <= selected), bm25_opens=ledger.verified,
                          bm25_bytes=ledger.bytes_read, bm25_irrelevant=len(selected-gold),
                          zero_overlap=any(set(tokens).isdisjoint(index.tokens_by_document[i])
                                           for i in gold))


def replay(wiki, musique, docs, queries):
    """Yield one fully graded 80-question group after each independent refit."""
    panels = _training_panels(wiki, musique, tuple(range(0, 480, 80)), candidate_count=4096)
    groups = _split(panels, docs, queries)
    for i, group in enumerate(groups):
        weights = fit(_combine(groups[:i] + groups[i+1:]))[-1]
        results, _ = evaluate(weights, _combine([group]))
        data, cases, changed = panels[i]
        lexical_control(data, cases, results)
        for result, (_, targets) in zip(results, cases, strict=True):
            result["altered"] = bool(changed.intersection(targets))
        yield results
