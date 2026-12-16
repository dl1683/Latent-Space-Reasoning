"""Test group selection separately from the encoder on global code navigation."""
from collections import Counter
from math import log
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.native_code_banks import TASKS, grade, question, targets, test_names
from atlas.benchmarks.native_code_global import tasks
from atlas.benchmarks.native_code_packing import pack
from atlas.benchmarks.native_code_reverse import follow, symbols
from atlas.benchmarks.verified_opens import OpenLedger


def route(facets, owners, layout, preference, *, features=None):
    """Pool per-query-feature maxima across a group, then select its preferred span.

    facets has one row per span and one column per query feature.
    Return the preferred span, all winning span positions, and the score
    increase over the best individual file within that group.
    """
    table = np.asarray(facets)
    if (table.ndim != 2 or not all(table.shape) or len(owners) != len(table)
            or not np.isfinite(table).all() or sorted(preference) != list(range(len(table)))):
        raise ValueError("misaligned query facets or preference")
    positions = {}
    for i, owner in enumerate(owners):
        positions.setdefault(owner, []).append(i)
    flat = [k for group in layout for k in group]
    if len(flat) != len(set(flat)) or set(flat) != set(positions) or not all(layout):
        raise ValueError("expected a partition of all files")
    files = {k: table[ids].max(axis=0) for k, ids in positions.items()}
    if features is not None and len(features) != len(owners):
        raise ValueError("misaligned feature inventory")
    best = None
    for group in layout:
        ids = sorted(i for k in group for i in positions[k])
        score = float(np.maximum.reduce([files[k] for k in group]).sum())
        value = score
        if features is not None:
            value /= max(1, len(set().union(*(features[i] for i in ids))))**.5
        if best is None or (value, -ids[0]) > best[:2]:
            best = value, -ids[0], ids, group, score
    _, _, ids, group, score = best
    members = set(ids)
    first = next(i for i in preference if i in members)
    return first, ids, score - max(float(files[k].sum()) for k in group)


def grams(text):
    return {word[j:j+4] for word in re.findall(rb"[a-z0-9]+", text.lower())
            for j in range(len(word)-3)}


def replay(panel):
    data, pointers, frames, greedy = panel
    keys = list(data)
    owners = [keys.index(p.source_id) for p in pointers]
    lengths = [0]*len(keys)
    for owner, (tokens, _) in zip(owners, frames, strict=True):
        lengths[owner] += len(tokens)
    fixed = [g[0] for g in greedy if len(g) == 1]
    layouts = dict(single=[(i,) for i in range(len(keys))], greedy=greedy)
    for method, locked in (("symbols", fixed), ("combined", ())):
        layouts[method] = pack(list(data.values()), lengths, pairs=34, method=method, singletons=locked)
    texts = [data[p.source_id][p.byte_start:p.byte_end] for p in pointers]
    index = [symbols(t) for t in texts]
    features = [grams(t) for t in texts]
    df = Counter(t for row in features for t in row)
    results = []
    with TemporaryDirectory() as tmp:
        paths = {k: Path(tmp)/str(i) for i, k in enumerate(data)}
        for k, raw in data.items():
            paths[k].write_bytes(raw)
        for j, name in enumerate(tasks()):
            order = test_names(texts, question(name))
            for query, text in (("full", question(name)), ("short", TASKS[name][1]),
                                ("rotated", TASKS[tasks()[j-1]][1])):
                terms = sorted(grams(text.encode()))
                weights = [log((len(texts)+1)/(1+df[t])) for t in terms]
                table = np.array([[t in fs for t in terms] for fs in features]) * weights
                choices = {arm: route(table, owners, layout, order) for arm, layout in layouts.items()}
                choices.update({arm+"_norm": route(table, owners, layout, order, features=features)
                                for arm, layout in layouts.items()})
                traces = {}
                for arm, (first, _, _) in choices.items():
                    ledger = OpenLedger(paths, 2, 2048)
                    traces[arm] = follow(first, pointers, index, order, ledger, mode="both")
                pairs = targets(data, name)
                relevant = {s for pair in pairs for s, _, _ in pair}
                for arm, trace in traces.items():
                    first, ids, extra = choices[arm]
                    files = {pointers[i].source_id for i in ids}
                    results.append(dict(task=name, query=query, arm=arm, first=first,
                                        files_hit=len(files & relevant), extra=int(extra > 1e-8),
                                        endpoint=int(any(grade(trace[:1], pairs)[:2])),
                                        matched=int(grade(trace, pairs)[2]), calls=len(trace),
                                        bytes=sum(b-a for _, a, b in trace)))
    return results
