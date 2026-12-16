"""Plan linked span reads using only index edges, sizes and query affinities."""
from collections import Counter, defaultdict
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.native_code_banks import TASKS, grade, question, targets
from atlas.benchmarks.native_code_group_route import grams
from atlas.benchmarks.native_code_reverse import symbols
from atlas.benchmarks.verified_opens import OpenLedger


def symbol_edges(texts, owners):
    """Return call-to-definition span positions, including ambiguous destinations."""
    if len(texts) != len(owners):
        raise ValueError("misaligned span owners")
    definitions = defaultdict(list)
    entries = [symbols(t) for t in texts]
    for i, (defs, _) in enumerate(entries):
        for name in defs:
            definitions[name].append(i)
    return sorted({(i, j) for i, (_, calls) in enumerate(entries)
                   for name in calls for j in definitions[name] if owners[i] != owners[j]})


def rank_pairs(table, edges, sizes, *, budget, policy="joint", features=None, owners=None):
    """Rank affordable pairs by joint coverage or a single endpoint control."""
    scores = np.asarray(table, dtype=np.float64)
    if (scores.ndim != 2 or not all(scores.shape) or scores.shape[0] != len(sizes)
            or not np.isfinite(scores).all() or any(s <= 0 for s in sizes)
            or (features is not None and len(features) != len(sizes))):
        raise ValueError("invalid span table")
    if policy not in ("joint", "first", "second", "sum", "context"):
        raise ValueError("unknown pair policy")
    if policy == "context":
        if owners is None or len(owners) != len(sizes):
            raise ValueError("expected aligned span owners")
        positions = defaultdict(list)
        for i, owner in enumerate(owners):
            positions[owner].append(i)
        files = {k: scores[ids].max(axis=0) for k, ids in positions.items()}
        if features is not None:
            vocab = {k: set().union(*(features[i] for i in ids)) for k, ids in positions.items()}
        context = {}
    ranked = []
    for i, j in edges:
        if not (0 <= i < len(sizes) and 0 <= j < len(sizes) and i != j):
            raise ValueError("invalid edge")
        if sizes[i]+sizes[j] > budget:
            continue
        if policy == "first":
            value = scores[i].sum()
        elif policy == "second":
            value = scores[j].sum()
        elif policy in ("sum", "context"):
            value = scores[i].sum()+scores[j].sum()
        else:
            value = np.maximum(scores[i], scores[j]).sum()
        if features is not None:
            if policy in ("first", "second"):
                count = len(features[i if policy == "first" else j])
            else:
                count = len(features[i] | features[j])
            value /= max(1, count)**.5
        key = (value, -i, -j)
        if policy == "context":
            a, b = owners[i], owners[j]
            if (a, b) not in context:
                affinity = np.maximum(files[a], files[b]).sum()
                if features is not None:
                    affinity /= max(1, len(vocab[a] | vocab[b]))**.5
                context[a, b] = affinity
            key = (context[a, b], *key)
        ranked.append((key, (i, j)))
    return [edge for _, edge in sorted(ranked, reverse=True)]


def verified(pair, pointers, ledger):
    trace = []
    for i in pair or ():
        p = pointers[i]
        if ledger.open(p.source_id, p.byte_start, p.byte_end, p.sha256) is None:
            raise RuntimeError("unverified pair")
        trace.append((p.source_id, p.byte_start, p.byte_end))
    return trace


def replay(panel, *, facets=None):
    """Supply optional global per-query MaxSim tables for the two visibility arms."""
    from atlas.benchmarks.native_code_global import tasks

    data, pointers, _, _ = panel
    texts = [data[p.source_id][p.byte_start:p.byte_end] for p in pointers]
    owners = [p.source_id for p in pointers]
    sizes = list(map(len, texts))
    edges = symbol_edges(texts, owners)
    features = [grams(t) for t in texts]
    df = Counter(t for row in features for t in row)
    names = tasks()
    if facets is not None and (set(facets) != {"joint", "separate"}
                               or any(len(x) != len(names) for x in facets.values())):
        raise ValueError("expected aligned joint and isolated scores")
    results = []
    with TemporaryDirectory() as tmp:
        paths = {k: Path(tmp)/str(i) for i, k in enumerate(data)}
        for k, raw in data.items():
            paths[k].write_bytes(raw)
        for j, name in enumerate(names):
            tables = {}
            if facets is None:
                for kind, q in (("full", question(name)), ("short", TASKS[name][1]),
                                ("rotated", TASKS[names[j-1]][1])):
                    terms = sorted(grams(q.encode()))
                    weights = [log((len(texts)+1)/(1+df[t])) for t in terms]
                    tables[kind] = np.array([[t in fs for t in terms] for fs in features]) * weights
            else:
                for key, values in facets.items():
                    tables[key], tables["rotated_"+key] = values[j], values[j-1]
            traces = {}
            for kind, table in tables.items():
                for policy in ("first", "second", "sum", "joint", "context"):
                    ranking = rank_pairs(table, edges, sizes, budget=2048, policy=policy,
                                         features=features if facets is None else None, owners=owners)
                    ledger = OpenLedger(paths, 2, 2048)
                    trace = verified(ranking[0] if ranking else None, pointers, ledger)
                    traces[kind, policy] = trace, ranking
            pairs = targets(data, name)
            valid = {edge for edge in edges if grade([
                (owners[i], pointers[i].byte_start, pointers[i].byte_end) for i in edge], pairs)[2]}
            for (kind, policy), (trace, ranking) in traces.items():
                rank = next((i for i, edge in enumerate(ranking, 1) if edge in valid), 0)
                caller, definition, matched = grade(trace, pairs)
                results.append(dict(task=name, query=kind, policy=policy, reachable=int(bool(rank)),
                                    rank=rank, affordable=len(ranking),
                                    caller=int(caller), definition=int(definition), matched=int(matched),
                                    calls=len(trace), bytes=sum(b-a for _, a, b in trace)))
    return len(edges), results
