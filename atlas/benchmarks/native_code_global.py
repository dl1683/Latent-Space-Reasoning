"""Global first proposals over the public 70-file 8B panel. No model loader."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from atlas.benchmarks.native_code_banks import TASKS, grade, question, targets, test_names
from atlas.benchmarks.native_code_joint import file_records, span_views
from atlas.benchmarks.native_code_reverse import follow, inventory, symbols
from atlas.benchmarks.native_facet_capture import TokenViews, paired_facets
from atlas.benchmarks.native_facet_framing import frame
from atlas.benchmarks.native_facet_panel import QUERY
from atlas.benchmarks.native_facet_pilot import REVISION, checked_language
from atlas.benchmarks.native_facet_reads import boundary_drift
from atlas.benchmarks.native_facet_sdpa import checked_capture, checked_independent
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.chunk import tokenize_generic


def groups(files, costs):
    """Greedy content pairing. File indices are in digest order."""
    terms = [set(tokenize_generic(raw.decode())) for raw in files]
    df = Counter(t for row in terms for t in row)
    weights = {t: math.log((len(files)+1)/(n+1))**2 for t, n in df.items()}

    def mass(row):
        return sum(weights[t] for t in sorted(row))

    norm = [mass(row) for row in terms]
    edges = []
    for i, j in combinations(range(len(files)), 2):
        shared = mass(terms[i] & terms[j])
        if shared and costs[i]+costs[j] <= 2900:
            edges.append((-shared/math.sqrt(norm[i]*norm[j]), i, j))
    used = set()
    for _, i, j in sorted(edges):
        if i not in used and j not in used:
            yield (i, j)
            used.update((i, j))
    for i in range(len(files)):
        if i not in used:
            yield (i,)


def prepare(tokenizer):
    """Tokenizer only. Exact development selection precedes content grouping."""
    if Path(tokenizer.name_or_path).name != REVISION:
        raise ValueError("expected pinned 8B tokenizer")
    data, pointers = inventory()
    frames, costs = {}, Counter()
    excluded = "atlas/tests/test_native_facet_framing.py"
    for p in pointers:
        if p.source_id == excluded:
            continue
        raw = data[p.source_id][p.byte_start:p.byte_end]
        item = frame(tokenizer, raw.decode())
        frames[p.unit_id] = item
        costs[p.source_id] += len(item[0])
    selected = set()
    for path in costs:
        test = "atlas/tests/test_"+Path(path).name
        if test in costs and costs[path]+costs[test] <= 2900:
            selected.update((path, test))
    data = {k: data[k] for k in sorted(selected, key=lambda k: sha256(data[k]).digest())}
    pointers = [p for p in pointers if p.source_id in data]
    frames = [frames[p.unit_id] for p in pointers]
    layout = list(groups(list(data.values()), [costs[k] for k in data]))
    if (len(data), len(pointers), sum(map(len, data.values())), sum(len(x) for x, _ in frames),
            len(layout), sum(len(g) == 2 for g in layout)) != (70, 343, 262438, 73494, 36, 34):
        raise ValueError("unexpected global inventory")
    return data, pointers, frames, layout


def batches(panel):
    data, pointers, frames, layout = panel
    keys = list(data)
    for group in layout:
        files = [data[keys[i]] for i in group]
        ids = [j for j, p in enumerate(pointers) if p.source_id in {keys[i] for i in group}]
        texts = [data[pointers[j].source_id][pointers[j].byte_start:pointers[j].byte_end] for j in ids]
        records, offsets = zip(*(frames[j] for j in ids))
        records, offsets, splits = file_records(files, texts, records, offsets, allow_single=True)
        yield ids, records, offsets, splits


def tasks():
    return tuple(k for k in TASKS if k not in ("embedding_region_reads", "native_facet_pilot"))


def _capture(language, batch, before):
    ids, records, offsets, splits = batch
    if len(records) == 1:
        _, rows = checked_independent(language, tuple(zip(records, offsets)), False, before=before)
        shared = (torch.from_numpy(rows[0]),)
        views = TokenViews(shared, shared, shared, shared)
        errors = ()
    else:
        views, errors = checked_capture(language, records, offsets, before=before,
                                        max_tokens=2900, tolerance=.05)
        if len(errors) != 4 or not all(np.isfinite(e) and 0 <= e <= .05 for e in errors):
            raise RuntimeError("attention check failed")
    drift = boundary_drift(views)
    if not all(np.isfinite(x) and 0 <= x <= .001 for x in drift):
        raise RuntimeError("boundary drift")
    return span_views(views, splits), (errors, drift)


def _score_batch(language, batch, before, queries, scores, *, facets=None):
    """Release each group's token rows before acquiring another group."""
    views, audit = _capture(language, batch, before)
    for i, query in enumerate(queries):
        for arm, table in paired_facets(query, views).items():
            scores[arm][i, batch[0]] = table.mean(axis=1)
            if facets is not None and arm in facets:
                facets[arm][i][batch[0]] = table
    return audit


def evaluate(panel, scores, *, facets=None):
    """The supplied matrices must span the full inventory for every query."""
    data, pointers, _, layout = panel
    names = tasks()
    for table in scores.values():
        if table.shape != (len(names), len(pointers)) or not np.isfinite(table).all():
            raise ValueError("incomplete global scores")
    texts = [data[p.source_id][p.byte_start:p.byte_end] for p in pointers]
    index = [symbols(t) for t in texts]
    owner = {key: j for j, group in enumerate(layout) for i, key in enumerate(data) if i in group}
    if facets is not None:
        from atlas.benchmarks.native_code_group_route import route
        positions = {k: i for i, k in enumerate(data)}
        owners = [positions[p.source_id] for p in pointers]
        if set(facets) != {"joint", "separate"} or any(len(x) != len(names) for x in facets.values()):
            raise ValueError("expected both global facet tables")
    results = []
    with TemporaryDirectory() as tmp:
        paths = {k: Path(tmp)/str(i) for i, k in enumerate(data)}
        for key, raw in data.items():
            paths[key].write_bytes(raw)
        for i, name in enumerate(names):
            order = test_names(texts, question(name))
            proposals = {"lexical": order[0]}
            for arm, table in scores.items():
                proposals[arm] = int(np.argmax(table[i]))
                if arm in ("joint", "separate"):
                    proposals["rotated_"+arm] = int(np.argmax(table[i-1]))
            pooled = {}
            if facets is not None:
                for arm, tables in facets.items():
                    for scope, groups_ in (("file", [(j,) for j in range(len(data))]), ("group", layout)):
                        for prefix, query in (("", i), ("rotated_", i-1)):
                            key = prefix+scope+"_"+arm
                            lead, ids, _ = route(tables[query], owners, groups_, order)
                            proposals[key] = lead
                            pooled[key] = {pointers[pos].source_id for pos in ids}
            traces = {}
            for arm, first in proposals.items():
                for mode in ("forward", "reverse", "both"):
                    ledger = OpenLedger(paths, 2, 2048)
                    traces[arm, mode] = follow(first, pointers, index, order, ledger, mode=mode)
            pairs = targets(data, name)
            (caller, _, _), (definition, _, _) = pairs[0]
            for (arm, mode), trace in traces.items():
                a, b, _ = grade(trace[:1], pairs)
                row = dict(task=name, grouped=int(owner[caller] == owner[definition]),
                           arm=arm, mode=mode, first=proposals[arm],
                           caller_first=int(a), definition_first=int(b),
                           matched=int(grade(trace, pairs)[2]), calls=len(trace),
                           bytes=sum(y-x for _, x, y in trace))
                if facets is not None:
                    row["files_hit"] = len(pooled.get(arm, {trace[0][0]}) & {caller, definition})
                    row["layout_files_hit"] = sum(owner[k] == owner[trace[0][0]]
                                                  for k in (caller, definition))
                results.append(row)
    return results


def run(tokenizer, model, *, before, compare_groups=False, pair_report=None):
    """Only inside an admitted 8B runtime with the host's per-forward watchdog."""
    if pair_report is not None and (not compare_groups or not callable(pair_report)):
        raise ValueError("pair diagnostics require group comparison and a report callback")
    panel = prepare(tokenizer)
    language = checked_language(model, tokenizer, before, .001)
    calls = 0

    def guard():
        nonlocal calls
        if calls >= 155:
            raise RuntimeError("unexpected extra forward")
        before()
        calls += 1

    queries = []
    for task in tasks():
        item = frame(tokenizer, question(task), system=QUERY)
        _, rows = checked_independent(language, (item,), True, before=guard)
        queries.append(rows[0])
    scores = {arm: np.full((len(queries), len(panel[1])), np.nan)
              for arm in (*TokenViews._fields, "joint", "separate")}
    facets = None
    if compare_groups:
        facets = {arm: [np.full((len(panel[1]), len(q)), np.nan) for q in queries]
                  for arm in ("joint", "separate")}
    audit = [_score_batch(language, batch, guard, queries, scores, facets=facets)
             for batch in batches(panel)]
    if calls != 155:
        raise RuntimeError("unexpected forward count")
    results = evaluate(panel, scores, facets=facets)
    if pair_report is not None:
        from atlas.benchmarks.native_code_pair_route import replay
        pair_report(*replay(panel, facets=facets))
    return results, audit
