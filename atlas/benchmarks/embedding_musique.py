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
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from atlas.benchmarks.embedding_bridge import BridgeIndex
from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex, PhraseGraph
from atlas.benchmarks.native_musique_navigation import (
    _ReadReceipt, _completion_cost, _disjoint_supports, _grade, _panel, _read, _reserved_follow_row, _short_budget_rows,
    _support_components, _support_sensitivity,
)
from atlas.benchmarks.native_session import bind_embeddings
from atlas.benchmarks.verified_opens import OpenLedger, follow_prompt
from atlas.engine import Atlas


def _feedback_policy(choice):
    def refine(question, opened):
        if choice != "immediate" and len(opened) < 2:
            return None
        raw = opened[1 if choice == "second" else 0][1]
        if choice == "both":
            raw += b"\n\n" + opened[1][1]
        return follow_prompt(question, raw)
    return refine


def replay_refinement(path, encode_documents, encode_query, encode_followup, *, projection_rank=512,
                      policies=("immediate", "deferred", "second", "both"), budgets=(8, 16)):
    """Compare first and second verified reads on the TRAIN development split.

    Pass frozen local encoders. The follow-up encoder receives follow_prompt
    text with either one passage or two separated by a blank line. Immediate
    uses the first passage after one read. Deferred uses the same passage
    after two reads, controlling for the cost and timing of the second read.
    Second and both use the same delay. Each arm gets its own ledger capped
    by actual two_pass spend at 6/8 or phrase_reserved at 16. Never use
    annotated sources for steering. Cache vectors separately by prompt role.
    For each paired comparison, support_sensitivity reports the range of
    net wins after dropping one group of questions linked by shared support.
    Grouping happens only after retrieval.
    For the optional two-lead comparison pass
    policies=("immediate", *BridgeIndex.policies).
    """
    first = []
    data, cases, changed = _panel(path, 0, development=True, first_hops=first)
    return _replay_panel(data, cases, changed, first, encode_documents, encode_query, encode_followup,
                         projection_rank, policies, budgets)


def _replay_panel(data, cases, changed, first, encode_documents, encode_query, encode_followup,
                  projection_rank, policies, budgets, *, attribution=False):
    if not budgets or any(type(k) is not int or k not in (6, 8, 16) for k in budgets) or len(set(budgets)) != len(budgets):
        raise ValueError("expected distinct budgets from 6, 8, 16")
    if (not policies or not set(policies) <= {"immediate", "deferred", "second", "both", *BridgeIndex.policies}
            or len(set(policies)) != len(policies)):
        raise ValueError("expected distinct refinement policies")
    callbacks = {p: _feedback_policy(p) for p in policies if p not in BridgeIndex.policies}
    atlas = Atlas()
    results = {k: {} for k in budgets}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        paths = {name: root / name for name in data}
        for name, f in paths.items():
            f.write_bytes(data[name])
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=root / "index")
        index = NavigationIndex(FollowIndex(atlas.snapshot.pointers, data))
        graph = PhraseGraph(index, data) if 16 in budgets else None
        spans = tuple(data[p.source_id][p.byte_start:p.byte_end].decode() for p in index.pointers)
        matrix = encode_documents(spans)

        def reuse(ordered):
            if ordered != spans:
                raise RuntimeError("embedding order changed")
            return matrix

        modes = ("joint_then_centered",) if attribution else ("centered", "joint_then_centered")
        ranks = {mode: bind_embeddings(atlas, root / "index", data, reuse, mode=mode,
                                       int8=True, projection_rank=projection_rank)
                 for mode in modes}
        bridges = {mode: BridgeIndex(rank, data) for mode, rank in ranks.items()
                   if attribution or len(callbacks) < len(policies)}
        views = tuple(map("".join, product("CJ", repeat=3))) if attribution else ()
        for question, _ in cases:
            vector = encode_query(question)
            followups = {}

            def encode(text):
                if text == question:
                    return vector
                if text not in followups:
                    followups[text] = encode_followup(text)
                return followups[text]

            for k, arms in results.items():
                base = index.shortlist(question, k * 1024, "two_pass", False, max_opens=k)
                if k == 16:
                    base = _reserved_follow_row(index, base, graph.rank(question))
                receipt = _read(paths, base, k * 1024)
                arms.setdefault("phrase_reserved" if k == 16 else "two_pass", []).append(receipt)
                _, size, calls = receipt
                for mode, rank in ranks.items():
                    read = rank.evidence_reader(encode, candidate_limit=128)
                    for policy in views or policies:
                        ledger = OpenLedger(paths, calls, size)
                        if attribution:
                            pairs = bridges[mode]._read(question, ledger, encode, encode, "mixed_bridge",
                                                        False, None, views=policy)
                        elif policy in callbacks:
                            pairs = read(question, ledger, refine=callbacks[policy], interleave=True)
                        else:
                            pairs = bridges[mode].read(question, ledger, encode, encode, policy=policy)
                        intervals, trace = {}, []
                        for p, _ in pairs:
                            intervals.setdefault(p.source_id, []).append((p.byte_start, p.byte_end))
                            trace.append((p.source_id, p.byte_start, p.byte_end))
                        row = _ReadReceipt(intervals, ledger.bytes_read, ledger.verified, trace)
                        name = policy if attribution else mode + "_" + policy
                        arms.setdefault(name, []).append(row)
    gaps = [i for i, (zero, (_, gold)) in enumerate(zip(_disjoint_supports(data, cases), cases, strict=True))
            if zero and not gold & changed]
    groups = _support_components(cases)
    reports = {}
    for k, arms in results.items():
        report = _grade(arms, data, cases, changed, first_hops=first)
        hits = {name: [_completion_cost(row, gold, data, changed) is not None
                       for row, (_, gold) in zip(rows, cases, strict=True)]
                for name, rows in arms.items()}
        report["gap_questions"] = len(gaps)
        report["support_groups"] = len(groups)
        report["support_sensitivity"] = {}
        for name, flags in hits.items():
            report["arms"][name]["gap_questions_complete"] = sum(flags[i] for i in gaps)
        if attribution:
            for name in views:
                comparisons = report["support_sensitivity"][name] = {}
                for ref in views:
                    if name != ref:
                        comparisons[ref] = _support_sensitivity(groups, hits[name], hits[ref])
                        wins = sum(a and not b for a, b in zip(hits[name], hits[ref], strict=True))
                        losses = wins - sum(hits[name]) + sum(hits[ref])
                        report["arms"][name][ref + "_wins_losses"] = [wins, losses]
            reports[k] = report
            continue
        for mode in ranks:
            for policy in policies:
                name = mode + "_" + policy
                comparisons = report["support_sensitivity"][name] = {}
                for ref in (mode + "_immediate", mode + "_deferred", mode + "_probe", "centered_" + policy):
                    if ref in hits and ref != name:
                        comparisons[ref] = _support_sensitivity(groups, hits[name], hits[ref])
                        report["arms"][name][ref + "_wins_losses"] = [
                            sum(a and not b for a, b in zip(left, right, strict=True))
                            for left, right in ((hits[name], hits[ref]), (hits[ref], hits[name]))]
        reports[k] = report
    return reports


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
