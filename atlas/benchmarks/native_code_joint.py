"""Matched first-open selection on native_code_banks. No model loader.

Use only inside an admitted runtime. Each bank uses four corpus forwards
and one per question. Reuse those scores for the swapped-question control.
Isolated masks block *all* other spans, even those from the same file.
This contrast cannot by itself attribute a gain to cross-file attention.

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
"""
import re
from time import perf_counter

import numpy as np

from atlas.benchmarks.native_code_banks import TASKS, replay, source_pair, test_names
from atlas.benchmarks.native_facet_capture import paired_facets
from atlas.benchmarks.native_facet_framing import frame
from atlas.benchmarks.native_facet_panel import QUERY
from atlas.benchmarks.native_facet_pilot import checked_language
from atlas.benchmarks.native_facet_reads import boundary_drift
from atlas.benchmarks.native_facet_sdpa import checked_capture, checked_independent


def candidates(texts):
    return tuple(i for i, raw in enumerate(texts) if re.search(rb"\bdef\s+test_\w+", raw))


def lead(order, first):
    """Hold all subsequent priorities fixed, including identifier tie breaks."""
    return (first, *(i for i in order if i != first))


def alternatives(texts, queries, tables):
    """Intervene only on the first proposed span. No access to source names."""
    eligible = candidates(texts)
    if len(queries) != 2 or len(tables) != 2 or not eligible:
        raise ValueError("expected two queries and at least one test declaration")
    results = []
    for q, current, swapped in zip(queries, tables, reversed(tables), strict=True):
        order = test_names(texts, q)
        rankings = {}
        for prefix, scores in (("", current), ("swapped_", swapped)):
            for arm, table in scores.items():
                if (table.ndim != 2 or table.shape[0] != len(texts) or not table.shape[1]
                        or not np.isfinite(table).all()):
                    raise ValueError("inconsistent code score table")
                mean = table.mean(axis=1)
                for scope, ids in (("", eligible), ("all_", range(len(texts)))):
                    first = max(ids, key=lambda i: mean[i])
                    rankings[prefix + scope + arm] = lead(order, first)
        results.append(rankings)
    return results


def run(data, names, expected_tokens, tokenizer, model, *, before):
    """Run replay on one pinned bank. The caller keeps the lease and watchdog."""
    left, right = names
    if (left == right or data != (source_pair(left) | source_pair(right))
            or expected_tokens != TASKS[left][0] + TASKS[right][0]):
        raise ValueError("expected pinned whole files")
    language = checked_language(model, tokenizer, before, .001)
    stats = {}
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
        views, errors = checked_capture(language, records, offsets, before=guard,
                                        max_tokens=2900, tolerance=.05)
        drift = boundary_drift(views)
        if (max(drift) > .001 or len(errors) != 4
                or not all(np.isfinite(e) and 0 <= e <= .05 for e in errors)):
            raise RuntimeError("code capture audit failed")
        stats.update(sdpa=errors, drift=drift, candidates=len(candidates(texts)),
                     tokens=expected_tokens, joint_bytes=2 * sum(map(len, offsets)) * 4096 * 4)
        _, rows = checked_independent(language, questions, True, before=guard)
        tables = [paired_facets(row, views) for row in rows]
        return alternatives(texts, queries, tables)

    traces = replay(data, names, extra=rank)
    if calls != 6:
        raise RuntimeError("unexpected forward count")
    stats.update(forwards=calls, seconds=perf_counter()-start)
    return traces, stats
