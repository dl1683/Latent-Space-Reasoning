"""Frozen external embedding comparison on the public MuSiQue TRAIN development split.

Run replay(path, encode_documents, encode_query) with trusted local encoders.
The document encoder receives an ordered tuple of strings and returns a matrix.
The query encoder receives a single question and returns one vector. Neither
receives gold labels. Use one frozen model and report its revision, prompts,
pooling, precision and batching with the metrics. No native donor required.
The _capped rows fit the same top 16 proposals within each question's actual
two-pass spend at eight opens or phrase-reserved spend at sixteen. Skip spans
that do not fit. The cap comes from the baseline receipt. No passage content
from that receipt is provided to the embedding ranker.

Set plan_discount=.125 to rerank after each proposed read. Compare
_plan with _static and _plan_capped with _static_capped. Both search
the entire affordable table, including beyond the original top 16.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex, PhraseGraph
from atlas.benchmarks.native_musique_navigation import (
    _completion_cost, _grade, _panel, _read, _reserved_follow_row, _short_budget_rows,
    _support_components, _support_sensitivity,
)
from atlas.benchmarks.native_session import bind_embeddings
from atlas.engine import Atlas


def replay(path, encode_documents, encode_query, *, title_last=False, int8=False, projection_rank=None,
           plan_discount=None):
    data, cases, changed = _panel(path, 0, title_last, development=True)
    atlas = Atlas()
    short, full = {}, {}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        paths = {name: root / name for name in data}
        for name, f in paths.items():
            f.write_bytes(data[name])
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=root / "index")
        index = NavigationIndex(FollowIndex(atlas.snapshot.pointers, data))
        graph = PhraseGraph(index, data)
        spans = tuple(data[p.source_id][p.byte_start:p.byte_end].decode() for p in index.pointers)
        matrix = encode_documents(spans)

        def reuse(ordered):
            if ordered != spans:
                raise RuntimeError("embedding order changed")
            return matrix

        ranks = {mode: bind_embeddings(atlas, root / "index", data, reuse, mode=mode,
                                       int8=int8, projection_rank=projection_rank)
                 for mode in ("raw", "centered", "joint")}

        def capped(results, baseline, external):
            _, budget, opens = results[baseline][-1]
            for arm, pointers in external.items():
                row = index.shortlist(None, budget, None, False, max_opens=opens,
                                      ranked=pointers) if opens and budget else ()
                receipt = _read(paths, row, budget or 1)
                results.setdefault(arm + "_capped", []).append(receipt)

        def planned(results, baseline, query, limit):
            _, budget, opens = results[baseline][-1]
            for suffix, n, size in (("", limit, 1024 * limit), ("_capped", opens, budget)):
                for mode, rank in ranks.items():
                    for policy, weight in (("_static", 0), ("_plan", plan_discount)):
                        row = rank.plan(query, max_opens=n, max_bytes=size, discount=weight) if n and size else ()
                        results.setdefault(mode + policy + suffix, []).append(_read(paths, row, size or 1))

        for question, _ in cases:
            query = encode_query(question)
            external = {mode: rank(query) for mode, rank in ranks.items()}
            for arm, receipt in _short_budget_rows(paths, index, question, external).items():
                short.setdefault(arm, []).append(receipt)
            capped(short, "two_pass", external)

            def record(arm, row):
                full.setdefault(arm, []).append(_read(paths, row))

            base = index.shortlist(question, 16384, "two_pass", False, max_opens=16)
            record("two_pass", base)
            record("phrase_reserved", _reserved_follow_row(index, base, graph.rank(question)))
            capped(full, "phrase_reserved", external)
            if plan_discount is not None:
                planned(short, "two_pass", query, 8)
                planned(full, "phrase_reserved", query, 16)
            for arm, pointers in external.items():
                record(arm, index.shortlist(None, 16384, None, False, ranked=pointers, max_opens=16))
                record(arm + "_two_pass", index.shortlist(
                    question, 16384, "two_pass", False, ranked=pointers, max_opens=16))
                record(arm + "_reserved", _reserved_follow_row(index, base, pointers))
    groups = _support_components(cases)
    reports = {}
    for budget, results in (("8/8192", short), ("16/16384", full)):
        report = _grade(results, data, cases, changed)
        hits = {arm: [_completion_cost(row, support, data, changed) is not None
                      for row, (_, support) in zip(rows, cases, strict=True)]
                for arm, rows in results.items()}
        comparisons = {}
        for arm, left in hits.items():
            if not arm.startswith("joint"):
                continue
            suffix = arm[len("joint"):]
            comparisons[arm] = {}
            controls = ["raw" + suffix, "centered" + suffix, "two_pass", "phrase_reserved"]
            if suffix.startswith("_plan"):
                controls.append(arm.replace("_plan", "_static"))
            for ref in controls:
                if ref not in hits:
                    continue
                right = hits[ref]
                wins = sum(a and not b for a, b in zip(left, right, strict=True))
                losses = sum(b and not a for a, b in zip(left, right, strict=True))
                comparisons[arm][ref] = dict(wins=wins, losses=losses,
                                             **_support_sensitivity(groups, left, right))
        reports[budget] = dict(report, joint_comparisons=comparisons,
                               tensor_bytes={name: rank.tensor_bytes for name, rank in ranks.items()})
        if plan_discount is not None:
            reports[budget]["plan_discount"] = plan_discount
    return reports
