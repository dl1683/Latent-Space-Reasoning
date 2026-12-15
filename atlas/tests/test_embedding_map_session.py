import json
from dataclasses import replace

import numpy as np
import pytest

from atlas.benchmarks.embedding_heading_postings import HeadingPostings
from atlas.benchmarks.embedding_map_session import LocalSearch, MapSession
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def test_session_bound_reads_and_search(tmp_path):
    data = {"a": b"Silver Town is on the river", "b": b"Silver Town\nMining settlement",
            "c": b"Spring Street\nMain thoroughfare"}
    directory = tmp_path / "index"
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(1).normal(size=(3, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, directory, data, lambda texts: rows))
    with pytest.raises(ValueError, match="census"):
        LocalSearch(bank, {"a": data["a"]})
    search = LocalSearch(bank, data)
    calls = []

    def encode(q):
        calls.append(q)
        return rows[0]

    q = "Where is Silver Town?"
    session = MapSession(bank, encode, search=search)
    with pytest.raises(ValueError, match="question"):
        session.plan(" ")
    with pytest.raises(ValueError, match="limits"):
        session.plan(q, max_calls=True)
    request = session.plan(q)
    info = json.loads(json.dumps(request.describe()))
    assert calls == [q] and info["planned_calls"] == 3
    paths = {s: tmp_path / s for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    ledger = OpenLedger(paths, 8, 3072)
    stream = request.read(ledger, stream=True)
    assert ledger.calls == 0
    first = next(stream)
    assert ledger.verified == 1
    pairs, trace = request.record(OpenLedger(paths, 8, 3072), stop=lambda opened: len(opened) == 1)
    assert list(pairs) == [first]
    assert trace.initial[0] == (first[0].source_id, first[0].byte_start, first[0].byte_end)
    assert calls == [q]
    pointer = first[0]
    external = MapSession(bank, encode, search=lambda text: iter([pointer, pointer]))
    assert external.plan(q).describe()["planned_calls"] == 3
    assert MapSession(bank, encode).plan(q).describe()["planned_calls"] == 3
    stale = replace(pointer, sha256="a" * 64)
    with pytest.raises(ValueError, match="generation"):
        MapSession(bank, encode, search=lambda text: [stale]).plan(q)
    atlas.maintain(add_or_edit_sources=[("a", b"new text")], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation"):
        session.plan(q)
    with pytest.raises(RuntimeError, match="generation"):
        search(q)
    with pytest.raises(RuntimeError, match="generation"):
        next(stream)
    assert ledger.calls == 1 and calls == [q] * 4


def test_search_only_uses_full_search_order_without_dense_access(tmp_path, monkeypatch):
    data = {str(i): b"Lake " + b"a " * i for i in range(18)}
    directory = tmp_path / "index"
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(33).normal(size=(18, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, directory, data, lambda _: rows))

    def forbidden(*args, **kwargs):
        pytest.fail("search control accessed the encoder or map")

    monkeypatch.setattr(bank, "rank", forbidden)
    monkeypatch.setattr(bank, "expand", forbidden)
    monkeypatch.setattr(bank, "_hybrid", forbidden)
    order = sorted(bank.pointers, key=lambda p: -p.byte_end)
    calls = []

    def search(q):
        calls.append(q)
        yield order[0]
        yield from order

    session = MapSession(bank, forbidden, search=search)
    request = session.plan("q", max_calls=2, max_bytes=9, search_only=True)
    report = request.describe()
    assert calls == ["q"]
    assert [r["search_rank"] for r in report["candidates"]] == list(range(1, 19))
    assert all(r["map_rank"] is r["raw_rank"] is r["final_score"] is None
               and not r["link_votes"] for r in report["candidates"])
    paths = {s: tmp_path / s for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    ledger = OpenLedger(paths, 2, 9)
    pairs, trace = request.record(ledger)
    assert [p for p, _ in pairs] == [order[-3]]
    assert ledger.bytes_read == report["planned_bytes"] == 9 and len(trace.initial) == 18
    with pytest.raises(ValueError, match="limits"):
        request.read(OpenLedger(paths, 2, 4))
    with pytest.raises(ValueError, match="callback"):
        MapSession(bank, forbidden).plan("q", search_only=True)
    bad = replace(order[-1], sha256="f" * 64)
    with pytest.raises(ValueError, match="generation"):
        MapSession(bank, forbidden, search=lambda _: [*order, bad]).plan("q", search_only=True)
    atlas.maintain(withdraw_sources=["0"], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation"):
        request.read(OpenLedger(paths, 2, 9))


def test_facet_selector_on_verified_session_matches_first_two_reads(tmp_path):
    from atlas.benchmarks.native_facet_navigation import facets, selector

    data = {str(i): f"Place {i}\nLocal history".encode() for i in range(6)}
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(7).normal(size=(6, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, directory, data, lambda _: rows))
    session = MapSession(bank, lambda _: rows[0], search=LocalSearch(bank, data))
    request = session.plan("Local history", max_calls=4, max_bytes=128)
    paths = {s: tmp_path / s for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    scheduled = [p for p, _ in request.read(OpenLedger(paths, 4, 128))]
    # Synthetic content rows test update timing only. No relevance judgments.
    query = np.eye(4)[:3]
    spans = [[[1, 0, 0, 0]], [[0, 1, 0, 0]], [[0, .8, 0, .6]], [[0, 0, .6, .8]]]
    scores = facets(query, spans)
    for mode, expected in [("static", [0, 1, 2, 3]), ("once", [0, 1, 2, 3]),
                           ("repeat", [0, 1, 3, 2])]:
        choose = selector(request, scheduled[::-1], scores[::-1], mode=mode)
        ledger = OpenLedger(paths, 4, 128)
        stream = request.navigate(ledger, choose, stream=True)
        assert ledger.calls == 0
        for i, j in enumerate(expected, 1):
            p, raw = next(stream)
            assert p == scheduled[j] and raw == data[p.source_id]
            assert ledger.verified == ledger.calls == i
        assert not list(stream) and ledger.bytes_read == request.describe()["planned_bytes"]
    with pytest.raises(ValueError, match="incomplete"):
        selector(request, scheduled[:-1], scores[:-1])
    calls = []

    def second(question, lead, choices):
        assert question == request.question and lead == (scheduled[0], data[scheduled[0].source_id])
        calls.append(lead[0])
        return choices[1]

    for mode, order in (("once", [0, 2, 1, 3]), ("repeat", [0, 2, 3, 1])):
        choose = selector(request, scheduled, scores, mode=mode, second=second)
        pairs = request.navigate(OpenLedger(paths, 4, 128), choose)
        assert [p for p, _ in pairs] == [scheduled[i] for i in order]
    assert calls == [scheduled[0]] * 2
    choose = selector(request, scheduled, scores, second=lambda *_: scheduled[0])
    with pytest.raises(ValueError, match="outside scheduled"):
        request.navigate(OpenLedger(paths, 4, 128), choose)
    from atlas.benchmarks.embedding_hybrid_second import selector as linked

    control = linked(bank, rows[0], request)
    expected = control(request.question, (scheduled[0], data[scheduled[0].source_id]),
                       tuple(scheduled[1:])) or scheduled[1]
    for mode in ("static", "once", "repeat"):
        choose = selector(request, scheduled, scores, mode=mode, second=control)
        pairs = request.navigate(OpenLedger(paths, 4, 128), choose)
        assert [p for p, _ in pairs][:2] == [scheduled[0], expected]
    choose = selector(request, scheduled, scores)
    stream = request.navigate(OpenLedger(paths, 4, 128), choose, stream=True)
    next(stream)
    atlas.maintain(withdraw_sources=["0"], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation"):
        next(stream)


def test_single_line_body_discovers_heading_after_update():
    data = {"a": b"Silver Town", "b": b"Silver Town\nMining settlement"}
    postings = HeadingPostings().update(data, data)
    assert postings.links(data)[0, 1] == 1
    data["a"] = b"A different place"
    assert postings.update({"a": data["a"]}, data).links(data).nnz == 0


def test_hybrid_restart_without_source_files_or_document_encoder(tmp_path, monkeypatch):
    from atlas.benchmarks.embedding_associations import Associations

    data = {"a": b"Copper Hills\nSilver Lake across the river. " * 34,
            "b": "Silver Lake\nBlue Ridge and café mineral deposits.".encode(),
            "c": b"Blue Ridge\nCopper Hills and amber deposits.",
            "d": b"Amber Valley\nSilver Lake near the town.",
            "e": b"Silver Canyon\nRocks and streams."}
    directory = tmp_path / "index"
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rng = np.random.default_rng(777)
    bank = SourceMap(prepare(atlas, directory, data, lambda t: rng.normal(size=(len(t), 4096))))
    search = LocalSearch(bank, data)
    vector = rng.normal(size=4096)
    question = "Which hills are near Silver Lake?"
    original = MapSession(bank, lambda _: vector, search=search).plan(question)
    expected = Associations(bank, search).suggest(original)
    runtime = "a" * 64
    blob, receipt = bank.export(runtime_sha256=runtime)
    companion, proof = search.export(runtime_sha256=runtime)
    loaded = Atlas.load(directory, atlas.encoder)
    fresh = SourceMap.restore(loaded, directory, blob, receipt=receipt, runtime_sha256=runtime)
    monkeypatch.setattr(LocalSearch, "__init__", lambda *_: pytest.fail("rebuilt from sources"))
    restored = LocalSearch.restore(fresh, companion, receipt=proof, runtime_sha256=runtime)
    assert restored.export(runtime_sha256=runtime) == (companion, proof)
    assert restored.rankings(question) == search.rankings(question)
    assert restored.two_pass(question) == search.two_pass(question)
    for method in ("local", "region", "bm25"):
        assert restored._index.shortlist(question, 4096, method, True) == (
            search._index.shortlist(question, 4096, method, True))
    calls = []
    request = MapSession(fresh, lambda q: calls.append(q) or vector, search=restored).plan(question)
    assert calls == [question] and request.describe() == original.describe()
    assert Associations(fresh, restored).suggest(request) == expected
    for invalid, token, recipe in [(companion[:-1], proof, runtime), (companion, receipt, runtime),
                                   (blob, proof, runtime), (companion, proof, "b" * 64)]:
        with pytest.raises(ValueError, match="receipt"):
            LocalSearch.restore(fresh, invalid, receipt=token, runtime_sha256=recipe)

    paths = {s: tmp_path / s for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    pairs = request.read(OpenLedger(paths, 8, 3072))
    assert pairs and pairs == original.read(OpenLedger(paths, 8, 3072))
    loaded.maintain(withdraw_sources=["e"], persist_dir=directory)
    for op in (lambda: restored(question), lambda: restored.export(runtime_sha256=runtime)):
        with pytest.raises(RuntimeError, match="generation"):
            op()
    del data["e"]
    updated = SourceMap(prepare(loaded, directory, data, lambda t: rng.normal(size=(len(t), 4096))))
    with pytest.raises(ValueError, match="receipt"):
        LocalSearch.restore(updated, companion, receipt=proof, runtime_sha256=runtime)


def test_persistent_hybrid_delta_matches_rebuild_after_heading_changes(tmp_path, monkeypatch):
    from hashlib import sha256
    from atlas.benchmarks import embedding_map_session as sessions
    from atlas.benchmarks.embedding_associations import Associations
    from atlas.benchmarks.embedding_source_update import SourceMapUpdater

    def docs(texts):
        return np.stack([np.random.default_rng(int(sha256(t.encode()).hexdigest(), 16))
                         .normal(size=4096) for t in texts])

    data = {"a": b"Lake View\n" + b"Red Valley copper and amber. " * 56,
            "b": b"Red Valley\nObsolete mineral landscape.",
            "c": b"River Town\nLake View has a stream.",
            "d": b"Silver Point\nNear Red Valley."}
    runtime = "b" * 64
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    bank, writer = SourceMapUpdater.centered(prepare(atlas, tmp_path, data, docs),
                                             docs, index_sources=data)
    search = LocalSearch(bank, data, retain_stats=True)
    with pytest.raises(TypeError, match="boolean"):
        LocalSearch(bank, data, retain_stats="false")
    with pytest.raises(TypeError, match="boolean"):
        search.export(runtime_sha256=runtime, include_stats="false")
    ordinary, proof = search.export(runtime_sha256=runtime)
    serving = LocalSearch.restore(bank, ordinary, receipt=proof, runtime_sha256=runtime)
    with pytest.raises(ValueError, match="retain_stats"):
        serving.refresh_delta(bank, {})
    with pytest.raises(ValueError, match="statistics"):
        serving.export(runtime_sha256=runtime, include_stats=True)

    for delta, removed in [({"0": b"Red Valley\nDuplicate title."}, []),
                           ({}, ["b"]), ({"0": b"Amber Hills\nLake View."}, [])]:
        blob, receipt = search.export(runtime_sha256=runtime, include_stats=True)
        cache, token = writer.export_cache(runtime_sha256=runtime)
        atlas = Atlas.load(tmp_path, atlas.encoder)
        bank, writer = SourceMapUpdater.restore_cache(
            atlas, tmp_path, docs, cache, receipt=token, runtime_sha256=runtime)
        search = LocalSearch.restore(bank, blob, receipt=receipt, runtime_sha256=runtime)
        atlas.maintain(add_or_edit_sources=list(delta.items()), withdraw_sources=removed,
                       persist_dir=tmp_path)
        with pytest.raises(RuntimeError, match="generation"):
            search("Red Valley")
        for key in removed:
            del data[key]
        data.update(delta)
        bank, _ = writer.refresh_delta(atlas, delta)
        with pytest.raises(ValueError, match="changed sources"):
            search.refresh_delta(bank, data)
        if delta:
            with pytest.raises(ValueError, match="unverified"):
                search.refresh_delta(bank, {"0": b"wrong"})
        observed = []
        original = sessions.span_stats
        with monkeypatch.context() as m:
            m.setattr(sessions, "span_stats", lambda raw: observed.append(raw) or original(raw))
            search = search.refresh_delta(bank, delta)
        assert observed == list(delta.values())
        clean = LocalSearch(bank, data, retain_stats=True)
        assert search.export(runtime_sha256=runtime, include_stats=True) == clean.export(
            runtime_sha256=runtime, include_stats=True)
        if "b" not in data:
            assert "obsolete" not in search._index.vocab
        q = "What is near Red Valley?"
        plans = [MapSession(bank, lambda _: docs([q])[0], search=s).plan(q) for s in (search, clean)]
        assert plans[0].describe() == plans[1].describe()
        assert Associations(bank, search).suggest(plans[0]) == Associations(bank, clean).suggest(plans[1])
