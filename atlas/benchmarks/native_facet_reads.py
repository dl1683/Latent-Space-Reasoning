"""Adaptive matched-token replay. No model execution. Private intervals only."""
import numpy as np

from atlas.benchmarks.embedding_two_leads import linked_order
from atlas.benchmarks.native_facet_capture import paired_facets
from atlas.benchmarks.native_facet_navigation import facets
from atlas.benchmarks.native_session import _embedding_pointers
from atlas.benchmarks.verified_opens import OpenLedger, read_ranked


def _suffix(plan, ledger, pointers, scores, once):
    """Hold the first two affordable reads fixed, then rescore after every open."""
    validate = plan.preview._validator(ledger)
    positions = {p: i for i, p in enumerate(pointers)}
    initial = tuple(row[0] for row in plan.preview._details)
    opened = ()

    def observe(pairs):
        nonlocal opened
        opened = tuple(positions[p] for p, _ in pairs)
        return False

    def rank(_):
        while ledger.calls < ledger.max_calls and ledger.bytes_read < ledger.max_bytes:
            remaining = ledger.max_bytes - ledger.bytes_read
            choice = None
            if len(opened) >= 2:
                covered = scores[list(opened[:1] if once else opened)].max(axis=0)
                gain = np.maximum(scores - covered, 0).sum(axis=1)
                for i in np.argsort(-gain, kind="stable"):
                    if gain[i] <= 0:
                        break
                    p = pointers[i]
                    if i not in opened and p.byte_end - p.byte_start <= remaining:
                        choice = p
                        break
            if choice is None:
                choice = next((p for p in initial if positions[p] not in opened
                               and p.byte_end - p.byte_start <= remaining), None)
            if choice is None:
                return
            yield choice

    return read_ranked(ledger, plan.question, rank, validate=validate, stop=observe)


def compare(bank, request, vector, paths, pointers, query_rows, views, independent, *,
            include_suffix=False):
    """Hold two verified reads fixed, then allow one new active span.

    All arrays must follow the supplied snapshot's canonical pointer order.
    Once uses only lead coverage. Repeat also subtracts the second read's
    coverage. After that single promotion resume the original linked order.
    """
    binding = bank._binding
    binding.validate()
    pointers = tuple(pointers)
    if pointers != _embedding_pointers(binding):
        raise ValueError("expected all canonical active pointers")
    tables = paired_facets(query_rows, views)
    tables["independent"] = facets(query_rows, independent)
    shape = tables["joint"].shape
    if shape[0] != len(pointers) or any(x.shape != shape for x in tables.values()):
        raise ValueError("unmatched span score tables")
    positions = {p: i for i, p in enumerate(pointers)}
    plan = linked_order(bank, request, vector)
    policies = {"base": None, "linked": None, **tables,
                "once": tables["joint"], "wrong": np.roll(tables["joint"], len(pointers)//2, axis=0)}
    results = {}
    for name, scores in policies.items():
        def choose(opened, initial):
            if len(opened) < 2:
                return None
            seen = [positions[p] for p, _ in opened]
            remaining = plan.preview.max_bytes - sum(len(raw) for _, raw in opened)
            covered = scores[seen[:1] if name == "once" else seen].max(axis=0)
            gain = np.maximum(scores - covered, 0).sum(axis=1)
            for i in np.argsort(-gain, kind="stable"):
                p = pointers[i]
                if gain[i] <= 0:
                    break
                if i not in seen and p.byte_end - p.byte_start <= remaining:
                    return (p, *initial)
            return initial

        ledger = OpenLedger(paths, plan.preview.max_calls, plan.preview.max_bytes)
        active = request if name == "base" else plan
        _, trace = active.record(ledger, replan=None if scores is None else choose)
        if ledger.calls != ledger.verified or len(trace.opened) != ledger.calls:
            raise RuntimeError("unverified facet read")
        if scores is not None and trace.opened[:2] != results["linked"][:2]:
            raise RuntimeError("changed verified prefix")
        results[name] = trace.opened
        if include_suffix and scores is not None:
            ledger = OpenLedger(paths, plan.preview.max_calls, plan.preview.max_bytes)
            pairs = _suffix(plan, ledger, pointers, scores, name == "once")
            order = tuple((p.source_id, p.byte_start, p.byte_end) for p, _ in pairs)
            if order[:3] != trace.opened[:3] or ledger.verified != len(order):
                raise RuntimeError("suffix changed first promotion or verification")
            results["suffix_" + name] = order
    return results


def evaluate(data, questions, tokenizer, independent, capture, *, include_suffix=False):
    """Use caller-admitted callbacks only. No labels enter this routine.

    independent(texts, is_query) returns (pooled numpy rows, content numpy
    matrices) in input order. capture(records, positions) returns views and
    four SDPA errors. Keep each panel separate and release it before the next.
    """
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from atlas.benchmarks.embedding_map_session import LocalSearch, MapSession
    from atlas.benchmarks.embedding_source_map import SourceMap, prepare
    from atlas.benchmarks.native_facet_framing import frame
    from atlas.benchmarks.native_facet_panel import QUERY
    from atlas.engine import Atlas

    with TemporaryDirectory() as directory:
        root = Path(directory)
        paths = {}
        for i, (key, raw) in enumerate(data.items()):
            paths[key] = root / f"source-{i}"
            paths[key].write_bytes(raw)
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=root / "index")
        frames = []
        cached = []

        def document_rows(texts):
            frames.extend(frame(tokenizer, text) for text in texts)
            if sum(len(ids) for ids, _ in frames) > 2900:
                raise ValueError("panel exceeds corpus cap")
            pooled, content = independent(texts, False)
            cached.extend(content)
            return pooled

        bank = SourceMap(prepare(atlas, root / "index", data, document_rows))
        pointers = _embedding_pointers(bank._binding)
        records, positions = zip(*frames)
        views, errors = capture(records, positions)
        for arm in (*views, cached):
            if len(arm) != len(pointers) or any(
                    row.shape != (len(pos), 4096) for row, pos in zip(arm, positions, strict=True)):
                raise ValueError("inconsistent document content alignment")
        search = LocalSearch(bank, data)
        results = {3: [], 4: []}
        for question in questions:
            ids, pos = frame(tokenizer, question, system=QUERY)
            if len(ids) > 128:
                raise ValueError("question exceeds query cap")
            pooled, content = independent([question], True)
            vector, = pooled
            rows, = content
            if rows.shape != (len(pos), 4096):
                raise ValueError("inconsistent query content alignment")
            session = MapSession(bank, lambda _: vector, search=search)
            for cap in results:
                request = session.plan(question, max_calls=cap, max_bytes=512 * cap)
                results[cap].append(compare(bank, request, vector, paths, pointers, rows, views,
                                            cached, include_suffix=include_suffix))
        return results, errors
