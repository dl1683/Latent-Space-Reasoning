"""Measure marginal 8B value over external retrieval at matched source-read caps."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.joint_mteb_diffusion import BM25Index, _tokens
from atlas.benchmarks.portable_directory_replay import _inventory
from atlas.benchmarks.portable_prefix import _score
from atlas.benchmarks.portable_residual import Refinement, export


def plans(directory, gather, sizes, query, lexical, positive):
    """Control shares the heading graph and planner, without vector scoring."""
    base = directory.plan(lexical[:128], sizes)
    if not base:
        raise ValueError("empty control plan")
    yield "search", base
    caps = dict(limit=len(base), max_bytes=sum(sizes[i] for i in base))
    for arm in ("rerank", "expand", "index", "hybrid"):
        fetched = []

        def capture(ids):
            fetched.extend(ids)
            return gather(ids)

        if arm in ("rerank", "expand"):
            policy = "plain" if arm == "rerank" else "links"
            order = directory.rerank(query, capture, lexical, policy=policy)
        else:
            order = directory.route(query, capture, search=positive if arm == "hybrid" else ())
        if len(fetched) != 128 or len(set(fetched)) != 128 or set(fetched) != set(order):
            raise RuntimeError("wrong vector budget")
        if arm == "rerank" and set(order) != set(lexical[:128]):
            raise RuntimeError("changed search pool")
        yield arm, directory.plan(order, sizes, **caps)


def replay(banks, code, changed_bodies, questions):
    if any(not isinstance(b, bytes) for b in changed_bodies):
        raise ValueError("expected changed code bytes")
    inventory = {**banks, "cosqa": code}
    directory, rows, positions, pointers, data, _ = _inventory(inventory, "fixed")
    blob, digest = export(directory, rows, bank_digest=directory.bank_digest, residual=False)
    store = Refinement(directory, blob, digest=digest)
    sizes = [p.byte_end for p in pointers]
    bm25 = BM25Index.build([data[p.source_id].decode() for p in pointers])
    results = []
    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(rows))}
        for i, p in enumerate(pointers):
            paths[i].write_bytes(data[p.source_id])
        offset = 0
        for panel, (sources, _, _, queries, targets) in inventory.items():
            cases = zip(questions[panel], queries, targets, strict=True)
            for ordinal, (text, query, gold) in enumerate(cases):
                scores, touched = bm25.score(_tokens(text))
                lexical = np.argsort(-scores, kind="stable")
                positive = lexical[scores[lexical] > 0]
                target = {int(positions[offset+i]) for i in gold}
                altered = panel == "cosqa" and any(sources[i] in changed_bodies for i in gold)
                row = dict(panel=panel, ordinal=ordinal, changed_target=int(altered),
                           positive=len(positive), postings=touched)
                for name, plan in plans(directory, store.gather, sizes, query, lexical, positive):
                    first, _, calls, cost = _score(plan, sizes, pointers, paths, target, altered)
                    row[name+"_first"] = first
                    row[name+"_calls"] = calls
                    row[name+"_bytes"] = cost
                results.append(row)
            offset += len(sources)
    return results
