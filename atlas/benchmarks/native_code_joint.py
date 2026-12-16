"""Matched first-open selection on native_code_banks. No model loader.

Use only inside an admitted runtime. Each bank uses four corpus forwards
and one per question. Reuse those scores for the swapped-question control.
The original span control blocks all other spans, even those from the
same file. The optional file control retains all earlier spans of the
same file in both arms. Choose one control before admission. Never pool
the two experiments since reversing files differs from reversing spans.

Use isolation="file" to test cross-file visibility directly. The pinned
23 banks contain 279 spans, 59605 framed tokens, and 54304 content rows.
The same-visible-context checks cover 18123 content rows across both
orders. For the 43 eligible placements, the implementation precedes
the caller in 17 forward and 26 reverse layouts. All 18 checkpoint
placements are reverse. Report both layouts and task means. Even when
the correct caller cannot see its implementation, other candidates may
change rank. A change in verified success cannot establish information
flow along any specific edge.

Protocol for review. After separate admission use banks(tokenizer) from
native_code_banks. For each data, names, tokens triple collect

    traces, stats = run(data, names, tokens, tokenizer, model, before=before)

After all verified reads, grade each eligible task with

    edges = targets(data, name)
    caller, definition, both = grade(traces[name]["joint", 2, True], edges)

Hold out no misses. Report three unsupported placements separately.
Primary outcome is both intervals after two calls and 2048 bytes with
identifier follow-up. Average within task then across 17 tasks. Repeat
without embedding_map_checkpoint. Compare joint to separate, test,
swapped_joint and swapped_separate. Check both orders against their
isolated controls. Secondary all_joint and all_separate permit any span
as lead with four calls and 2048 bytes. Subsequent ranking keeps the
same true-question lexical order in every matched model comparison.
Only the first proposed span changes. Scores average MaxSim over query
tokens and the two orders. No learned weights or tuning.

Preflight on the 23 pinned banks tried every test-declaration span as
lead (122 choices across 43 eligible placements). With the identical
follow-up, only 31/43 placements, 12/17 distinct tasks, admit a complete
edge. Five tasks have no qualifying call inside a test-declaration span.
All remain scored. Uniform first choice gives 28.10% expected task mean,
the test-name baseline 36.93%, and the hindsight ceiling 70.59%.
Reject promotion if joint falls below the test-name control or swapping
questions preserves the score. A contextual benefit also needs gains
against isolation and evidence beyond the repeated checkpoint task.

Additional pre-launch criterion proposed after CPU controls. Run
paired_report(selected, runs, "joint", reference) for each comparison
using the trace dictionaries alone. Require gains on both questions
solved per bank versus file isolation, test-name and swapped joint.
A task mean alone rewards blind file preferences. Keep all 20 eligible
banks, including nine where the restricted lead cannot solve both.

Secondary question. Can the harness locate BOTH ends using the latent
rows alone? Reuse the same forwards. At two verified reads compare

    paired_report(selected, runs, "latent_joint", "latent_separate", identifiers=False)

Also compare to "swapped_latent_joint", "bm25" and ("test", True).
Unlike all_joint, every rank comes from the same query's score table.
No declaration filter, identifier index or true-query lexical tail.
Ties use canonical order. The swapped ranking must reproduce the other
question's exact trace. Keep this diagnostic separate from the primary
hybrid. A win over isolation alone does not justify replacing search.
"""
from hashlib import sha256
from time import perf_counter

import numpy as np

from atlas.benchmarks.native_code_banks import (
    TASKS, candidates, grade, lead, replay, source_pair, test_names,
)
from atlas.benchmarks.native_facet_capture import TokenViews, paired_facets
from atlas.benchmarks.native_facet_framing import frame
from atlas.benchmarks.native_facet_panel import QUERY
from atlas.benchmarks.native_facet_pilot import checked_language
from atlas.benchmarks.native_facet_reads import boundary_drift
from atlas.benchmarks.native_facet_sdpa import checked_capture, checked_independent


def latent_order(table):
    """MaxSim over the whole bank, with no inputs beyond query/span affinities."""
    if table.ndim != 2 or not all(table.shape) or not np.isfinite(table).all():
        raise ValueError("inconsistent code score table")
    return tuple(np.argsort(-table.mean(axis=1), kind="stable").tolist())


def alternatives(texts, queries, tables):
    """Keep the first-choice intervention separate from full latent rankings."""
    eligible = candidates(texts)
    if len(queries) != 2 or len(tables) != 2 or not eligible:
        raise ValueError("expected two queries and at least one test declaration")
    results = []
    for q, current, swapped in zip(queries, tables, reversed(tables), strict=True):
        order = test_names(texts, q)
        rankings = {}
        for prefix, scores in (("", current), ("swapped_", swapped)):
            for arm, table in scores.items():
                ranked = latent_order(table)
                if len(ranked) != len(texts):
                    raise ValueError("inconsistent code score table")
                if arm in ("joint", "separate"):
                    rankings[prefix + "latent_" + arm] = ranked
                for scope, ids in (("", eligible), ("all_", range(len(texts)))):
                    first = next(i for i in ranked if i in ids)
                    rankings[prefix + scope + arm] = lead(order, first)
        results.append(rankings)
    return results


def file_records(files, texts, records, offsets, *, allow_single=False):
    """Group complete framed spans without changing a single token.

    The existing four-pass capture reverses the record sequence but
    preserves order inside each record. Return one record per file.
    Boundary checks then cover every content row in the first visible
    file. Restore exact span boundaries only after checking drift.
    """
    if not len(texts) == len(records) == len(offsets) or len(files) < (1 if allow_single else 2):
        raise ValueError("unaligned files and span frames")
    ids, positions, splits = [], [], []
    index = 0
    for raw in sorted(files, key=lambda x: sha256(x).digest()):
        tokens, local, lengths = [], [], []
        cursor = 0
        while cursor < len(raw):
            if index >= len(texts) or not texts[index] or not raw.startswith(texts[index], cursor):
                raise ValueError("spans do not reconstruct the pinned file")
            record, pos = records[index], offsets[index]
            if not pos or not 0 <= min(pos) <= max(pos) < len(record):
                raise ValueError("invalid span content positions")
            local.extend(len(tokens) + p for p in pos)
            tokens.extend(record)
            lengths.append(len(pos))
            cursor += len(texts[index])
            index += 1
        if not lengths:
            raise ValueError("empty file")
        ids.append(tuple(tokens))
        positions.append(tuple(local))
        splits.append(tuple(lengths))
    if index != len(texts):
        raise ValueError("unused spans")
    return tuple(ids), tuple(positions), tuple(splits)


def span_views(views, splits):
    """Split retained file content rows into canonical pointer order."""
    return TokenViews(*(tuple(span for file, sizes in zip(arm, splits, strict=True)
                              for span in file.split(sizes, dim=0)) for arm in views))


def direction_results(data, edges, traces, stats):
    """After replay only. Keep both orders paired within the same task."""
    if stats["isolation"] != "file" or not edges:
        raise ValueError("expected file isolation and at least one edge")
    files = sorted(data, key=lambda k: sha256(data[k]).digest())
    endpoints = {(a[0], b[0]) for a, b in edges}
    if len(endpoints) != 1:
        raise ValueError("expected one caller and implementation file")
    caller, implementation = next(iter(endpoints))
    if caller == implementation:
        raise ValueError("expected cross-file labels")
    forward = files.index(implementation) < files.index(caller)
    results = {}
    for order in ("forward", "reverse"):
        visible = forward == (order == "forward")
        row = {}
        for arm in ("joint", "separate"):
            trace = traces[arm+"_"+order, 2, True]
            row[arm] = dict(first=grade(trace[:1], edges)[0], both=grade(trace, edges)[2])
        results["visible" if visible else "hidden"] = row
    return results


def run(data, names, expected_tokens, tokenizer, model, *, before, isolation="span"):
    """Run replay on one pinned bank. The caller keeps the lease and watchdog."""
    if isolation not in ("span", "file"):
        raise ValueError("choose span or file isolation")
    left, right = names
    if (left == right or data != (source_pair(left) | source_pair(right))
            or expected_tokens != TASKS[left][0] + TASKS[right][0]):
        raise ValueError("expected pinned whole files")
    language = checked_language(model, tokenizer, before, .001)
    stats = dict(isolation=isolation)
    start = perf_counter()
    calls = 0

    def guard():
        nonlocal calls
        if calls >= 6:
            raise RuntimeError("unexpected extra forward")
        before()
        calls += 1

    def rank(texts, queries):
        records, offsets = zip(*(frame(tokenizer, t.decode()) for t in texts))
        questions = tuple(frame(tokenizer, q, system=QUERY) for q in queries)
        if (len(questions) != 2 or max(len(ids) for ids, _ in questions) > 128
                or sum(map(len, records)) != expected_tokens or expected_tokens > 2900
                or not candidates(texts)):
            raise ValueError("unexpected code bank")
        if isolation == "file":
            records, offsets, splits = file_records(data.values(), texts, records, offsets)
        views, errors = checked_capture(language, records, offsets, before=guard,
                                        max_tokens=2900, tolerance=.05)
        drift = boundary_drift(views)
        if (max(drift) > .001 or len(errors) != 4
                or not all(np.isfinite(e) and 0 <= e <= .05 for e in errors)):
            raise RuntimeError("code capture audit failed")
        stats.update(sdpa=errors, drift=drift, candidates=len(candidates(texts)),
                     tokens=expected_tokens, joint_bytes=2 * sum(map(len, offsets)) * 4096 * 4)
        if isolation == "file":
            views = span_views(views, splits)
        _, rows = checked_independent(language, questions, True, before=guard)
        tables = [paired_facets(row, views) for row in rows]
        return alternatives(texts, queries, tables)

    traces = replay(data, names, extra=rank)
    for arm in ("joint", "separate"):
        for cap in (2, 4):
            for name, other in ((left, right), (right, left)):
                if (traces[name]["latent_"+arm, cap, False]
                        != traces[other]["swapped_latent_"+arm, cap, False]):
                    raise RuntimeError("latent ranking changed with the lexical query")
    if calls != 6:
        raise RuntimeError("unexpected forward count")
    stats.update(forwards=calls, seconds=perf_counter()-start)
    return traces, stats
