"""Adaptive matched-token replay. No model execution. Private intervals only."""
import numpy as np

from atlas.benchmarks.embedding_two_leads import linked_order
from atlas.benchmarks.native_facet_capture import paired_facets
from atlas.benchmarks.native_facet_navigation import facets
from atlas.benchmarks.native_session import _embedding_pointers
from atlas.benchmarks.verified_opens import OpenLedger, read_ranked


def _facet_gain(scores, opened, mode):
    """Static, lead-only and updated coverage on the identical read prefix."""
    if mode not in ('static', 'once', 'repeat'):
        raise ValueError('unknown facet mode')
    if mode == 'static' or not opened:
        return scores.sum(axis=1)
    covered = scores[list(opened[:1] if mode == 'once' else opened)].max(axis=0)
    return np.maximum(scores - covered, 0).sum(axis=1)


def boundary_drift(views):
    """Max tokenwise relative L2 drift on the same-visible-context records.

    The first record in either causal order cannot see other records. This
    checks a necessary invariant, not sufficiency of cross-record masking.
    Caller must predeclare its tolerance for the retained dtype/backend.
    """
    result = []
    for joint, separate, i in ((views[0], views[1], 0), (views[2], views[3], -1)):
        a, b = (x[i].detach().float().cpu().numpy().astype(np.float64) for x in (joint, separate))
        if (a.ndim != 2 or a.shape != b.shape or not all(a.shape)
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError('invalid boundary rows')
        norm = np.maximum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
        if (norm == 0).any():
            raise ValueError('zero boundary row pair')
        result.append(float((np.linalg.norm(a - b, axis=1) / norm).max()))
    return tuple(result)


def _suffix(plan, ledger, pointers, scores, once, *, static=False):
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
                gain = _facet_gain(scores, opened, "static" if static else "once" if once else "repeat")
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


def promotion(plan, pointers, scores, mode="repeat"):
    """One verified-prefix promotion shared by the resident reader and replay."""
    positions = {p: i for i, p in enumerate(pointers)}

    def choose(opened, initial):
        if len(opened) < 2:
            return None
        seen = [positions[p] for p, _ in opened]
        remaining = plan.preview.max_bytes - sum(len(raw) for _, raw in opened)
        gain = _facet_gain(scores, seen, mode)
        for i in np.argsort(-gain, kind="stable"):
            p = pointers[i]
            if gain[i] <= 0:
                break
            if i not in seen and p.byte_end - p.byte_start <= remaining:
                return (p, *initial)
        return initial

    return choose


def compare(bank, request, vector, paths, pointers, query_rows, views, independent, *,
            include_suffix=False, include_factorial=False, audit=None):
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
    plan = linked_order(bank, request, vector)
    policies = {"base": None, "linked": None, **tables,
                "once": tables["joint"], "wrong": np.roll(tables["joint"], len(pointers)//2, axis=0)}
    # Optional controls reuse the exact captures; existing primary arms unchanged.
    if include_factorial:
        for arm in ("joint", "separate", "independent"):
            policies["static_" + arm] = tables[arm]
            if arm != "joint":
                policies["once_" + arm] = tables[arm]
    results = {}
    for name, scores in policies.items():
        mode = ("static" if name.startswith("static_") else
                "once" if name == "once" or name.startswith("once_") else "repeat")
        choose = None if scores is None else promotion(plan, pointers, scores, mode)

        ledger = OpenLedger(paths, plan.preview.max_calls, plan.preview.max_bytes)
        active = request if name == "base" else plan
        _, trace = active.record(ledger, replan=choose)
        if ledger.calls != ledger.verified or len(trace.opened) != ledger.calls:
            raise RuntimeError("unverified facet read")
        if scores is not None and trace.opened[:2] != results["linked"][:2]:
            raise RuntimeError("changed verified prefix")
        results[name] = trace.opened
        if name == "linked":
            baseline = trace
        if include_suffix and scores is not None:
            ledger = OpenLedger(paths, plan.preview.max_calls, plan.preview.max_bytes)
            pairs = _suffix(plan, ledger, pointers, scores, mode == "once", static=mode == "static")
            order = tuple((p.source_id, p.byte_start, p.byte_end) for p, _ in pairs)
            if order[:3] != trace.opened[:3] or ledger.verified != len(order):
                raise RuntimeError("suffix changed first promotion or verification")
            results["suffix_" + name] = order
    if audit is not None:
        from atlas.benchmarks.adaptive_discovery import _span
        from atlas.benchmarks.embedding_fourth import read

        ledger = OpenLedger(paths, plan.preview.max_calls, plan.preview.max_bytes)
        pairs = read(bank, request, vector, ledger)
        order = tuple(_span(p) for p, _ in pairs)
        if order[:2] != baseline.opened[:2] or ledger.calls != ledger.verified:
            raise RuntimeError("unmatched heading control")
        results["heading"] = order
        audit.append(baseline)
    return results


def acquire(atlas, directory, data, tokenizer, independent, capture, *, framed, boundary_limit):
    """Build the shared span map and matched views against one live generation."""
    from atlas.benchmarks.embedding_map_session import LocalSearch
    from atlas.benchmarks.embedding_source_map import SourceMap, prepare
    from atlas.benchmarks.native_facet_framing import frame

    if boundary_limit is not None and (type(boundary_limit) not in (int, float)
                                       or not np.isfinite(boundary_limit) or boundary_limit < 0):
        raise ValueError("expected nonnegative finite boundary limit")
    drift = None
    frames = []
    cached = []

    def document_rows(texts):
        batch = tuple(frame(tokenizer, text) for text in texts)
        frames.extend(batch)
        if sum(len(ids) for ids, _ in frames) > 2900:
            raise ValueError("panel exceeds corpus cap")
        pooled, content = independent(batch if framed else texts, False)
        cached.extend(content)
        return pooled

    bank = SourceMap(prepare(atlas, directory, data, document_rows))
    pointers = _embedding_pointers(bank._binding)
    records, positions = zip(*frames)
    views, errors = capture(records, positions)
    if boundary_limit is not None:
        if len(errors) != 4 or any(not np.isfinite(e) or not 0 <= e <= .05 for e in errors):
            raise RuntimeError("invalid SDPA audit")
        if len(views) != 4 or any(len(arm) != len(pointers) for arm in views):
            raise ValueError("inconsistent document content alignment")
        drift = boundary_drift(views)
        if max(drift) > boundary_limit:
            raise RuntimeError(f"boundary drift {drift} exceeds {boundary_limit}")
    for arm in (*views, cached):
        if len(arm) != len(pointers) or any(
                row.shape != (len(pos), 4096) for row, pos in zip(arm, positions, strict=True)):
            raise ValueError("inconsistent document content alignment")
    search = LocalSearch(bank, data)
    bank._binding.validate()
    return bank, search, pointers, views, cached, errors, drift


def evaluate(data, questions, tokenizer, independent, capture, *, include_suffix=False,
             include_factorial=False, framed=False, boundary_limit=None):
    """Use caller-admitted callbacks only. No labels enter this routine.

    independent(texts, is_query) returns (pooled numpy rows, content numpy
    matrices) in input order. capture(records, positions) returns views and
    four SDPA errors. With framed=True independent receives the exact
    (ids, offsets) pairs used here instead of raw texts. Use that mode for
    acquisition. Keep each panel separate and release it before the next.
    A predeclared boundary_limit enables the drift gate, heading control
    and a third return value with private traces for post-hoc reach checks.
    """
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from atlas.benchmarks.embedding_map_session import MapSession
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
        bank, search, pointers, views, cached, errors, drift = acquire(
            atlas, root / "index", data, tokenizer, independent, capture,
            framed=framed, boundary_limit=boundary_limit)
        results = {3: [], 4: []}
        traces = {cap: [] if boundary_limit is not None else None for cap in results}
        for question in questions:
            ids, pos = frame(tokenizer, question, system=QUERY)
            if len(ids) > 128:
                raise ValueError("question exceeds query cap")
            pooled, content = independent(((ids, pos),) if framed else [question], True)
            vector, = pooled
            rows, = content
            if rows.shape != (len(pos), 4096):
                raise ValueError("inconsistent query content alignment")
            session = MapSession(bank, lambda _: vector, search=search)
            for cap in results:
                request = session.plan(question, max_calls=cap, max_bytes=512 * cap)
                results[cap].append(compare(bank, request, vector, paths, pointers, rows, views,
                                            cached, include_suffix=include_suffix,
                                            include_factorial=include_factorial, audit=traces[cap]))
        if boundary_limit is not None:
            from atlas.benchmarks.adaptive_discovery import _span

            return results, errors, dict(drift=drift, active=tuple(map(_span, pointers)),
                                         traces=traces)
        return results, errors
