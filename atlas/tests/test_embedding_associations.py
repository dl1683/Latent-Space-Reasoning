import json

import numpy as np
import pytest

from atlas.benchmarks.embedding_associations import Associations, assess_terms, compare_search, grade_search
from atlas.benchmarks.embedding_map_session import LocalSearch, MapSession
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def test_protect_next_affordable_heading_target_after_two_verified_reads(tmp_path):
    from atlas.benchmarks.embedding_two_leads import after_two, compare_reads

    data = {"a": b"alpha", "b": b"see Copper Bridge today",
            "c": b"Copper Bridge\nmaterial", "d": b"other", "e": b"long paragraph " * 10}
    paths = {s: tmp_path / s for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    directory = tmp_path / "index"
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(238).normal(size=(5, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, directory, data, lambda _: rows))
    a, b, c, d, e = bank.pointers
    session = MapSession(bank, lambda _: rows[3], search=lambda _: [a, b, e, c, d])
    request = session.plan("probe", search_only=True, max_calls=3, max_bytes=60)
    policies = ("base", "discount", "protected", "protected_wrong")
    reads = compare_reads(bank, request, rows[3], paths, policies=policies)
    assert reads["protected"] == reads["protected_wrong"] == reads["base"]
    assert reads["base"][2][0] == "c" and reads["discount"][2][0] == "d"
    callback = after_two(bank, request, rows[3])
    assert callback(((a, data["a"]),), (a, b, c)) is None
    # Enough room for e before c. The later link cannot veto promotion.
    roomy = session.plan("probe", search_only=True, max_calls=3, max_bytes=512)
    reads = compare_reads(bank, roomy, rows[3], paths, policies=policies)
    assert reads["protected"] == reads["discount"] != reads["base"]
    calls = []
    live = MapSession(bank, lambda q: calls.append(q) or rows[3], search=lambda _: bank.pointers)
    ledger = OpenLedger(paths, 4, 512)
    pairs, trace = live.record_after_two("probe", ledger)
    assert calls == ["probe"] and len(pairs) == ledger.verified == 4
    assert trace.prefix_count == 2
    expected = compare_reads(bank, live.plan("probe", max_calls=4, max_bytes=512),
                             rows[3], paths, policies=("protected",))
    assert list(trace.opened) == expected["protected"]
    pairs, trace = live.record_after_two("probe", OpenLedger(paths, 3, 512),
                                         stop=lambda opened: len(opened) == 1)
    assert len(pairs) == 1 and not trace.replacement
    with pytest.raises(ValueError):
        after_two(bank, request, rows)
    with pytest.raises(ValueError):
        after_two(bank, request, rows[3], policy="other")
    atlas.maintain(withdraw_sources=["c"], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation"):
        callback(((a, data["a"]), (b, data["b"])), (a, b, c))


def test_verified_third_read_preserves_prefix_and_resumes(tmp_path):
    from atlas.benchmarks.embedding_two_leads import compare_reads

    data = {s: s.encode() for s in "abcd"}
    paths = {s: tmp_path / s for s in data}
    for s, p in paths.items():
        p.write_bytes(data[s])
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(319).normal(size=(4, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, directory, data, lambda _: rows))
    session = MapSession(bank, lambda _: rows[3], search=lambda _: bank.pointers)
    request = session.plan("probe", search_only=True, max_calls=4, max_bytes=4)
    reads = compare_reads(bank, request, rows[3], paths)
    assert reads["base"][2][0] == "c" and reads["question"][2][0] == "d"
    for order in reads.values():
        assert order[:2] == reads["base"][:2]
        assert len(order) == 4 and set(order) == set(reads["base"])


def test_two_lead_replay_blocks_all_proposals_and_skips_changed(tmp_path):
    from atlas.benchmarks.embedding_two_leads import assess, orders

    data = {"a": b"apricot", "b": b"copper", "c": b"apricot copper", "d": b"other"}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    rows = np.random.default_rng(93).normal(size=(4, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, tmp_path, data, lambda _: rows))
    terms = Associations(bank, LocalSearch(bank, data))
    result = orders(bank, terms, "fruit", rows[0], ["a", "b"], ["d"])
    assert all(order == ["c"] for order in result.values())
    trace = dict(opened=[("a",), ("a",), ("b",)], initial=[("a",), ("b",), ("d",)])
    args = (bank, terms, ["fruit"], [rows[0]], [trace], [{"a", "b", "c"}])
    stats = assess(*args, set(), "outside")
    assert stats["trials"] == stats["path", 1] == stats["contrast", 1] == 1
    assert not assess(*args, {"c"}, "live")
    assert assess(*args, set(), "oracle")["trials"] == 3


def test_connections_require_distinct_terms_and_locate_both_spans(tmp_path):
    data = {"a": b"common apricot", "b": b"common copper",
            "c": b"apricot " + b"filler. " * 180 + b"copper",
            "d": b"common copper", "e": b"common apricot"}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    rng = np.random.default_rng(57)
    bank = SourceMap(prepare(atlas, tmp_path, data,
                             lambda texts: rng.normal(size=(len(texts), 4096)).astype(np.float32)))
    terms = Associations(bank, LocalSearch(bank, data))
    path, = json.loads(json.dumps(terms.connections("a", "b")))["paths"]
    assert path["source_id"] == "c"
    first, second = path["edges"]
    assert first["middle"] != second["middle"]
    for edge, term, owner in [(first, "apricot", "a"), (second, "copper", "b")]:
        assert edge["term"] == term and edge["endpoint"]["source_id"] == owner
        for p in (edge["middle"], edge["endpoint"]):
            assert term.encode() in data[p["source_id"]][p["byte_start"]:p["byte_end"]]
    assert not terms.connections("a", "b", question="Copper?")["paths"]
    assert not terms.connections("b", "a", exclude=["c"])["paths"]
    with pytest.raises(ValueError):
        terms.connections("a", "a")
    atlas.maintain(withdraw_sources=["c"], persist_dir=tmp_path)
    with pytest.raises(RuntimeError, match="generation"):
        terms.connections("a", "b")


def test_suggest_witnesses_and_read_outside_the_original_plan(tmp_path):
    data = {"a": b"orchard amber iris cider", "b": b"orchard amber iris",
            "c": b"amber cider orchard", "d": b"other material"}
    directory = tmp_path / "index"
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(42).normal(size=(4, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, directory, data, lambda _: rows))
    terms = Associations(bank, LocalSearch(bank, data))
    a, b, c, _ = bank.pointers
    session = MapSession(bank, lambda _: pytest.fail("unexpected query encoding"),
                         search=lambda _: [a, a, b])
    request = session.plan("orchard", max_calls=2, max_bytes=256, search_only=True)
    assert terms.rank(request) == ()
    report = json.loads(json.dumps(terms.suggest(request, weighting="search")))
    assert terms.hints(request, weighting="search") == ("amber",)
    item, = report["terms"]
    assert item["term"] == "amber" and item["witnesses"] == 2 and item["outside"] == 1
    assert item["examples"] == [a.to_dict(), b.to_dict()]
    assert report["suggestions"][0]["pointer"] == c.to_dict()
    order = terms.rank(request, weighting="search")
    assert order == (c,)
    paths = {key: tmp_path / key for key in data}
    for key, path in paths.items():
        path.write_bytes(data[key])
    pairs, trace = request.record(OpenLedger(paths, 2, 256), replan=lambda *_: order)
    assert [p for p, _ in pairs] == [a, c] and trace.prefix_count == 1
    for args in ({"weighting": "unknown"}, {"limit": False}, {"terms": 0}):
        with pytest.raises(ValueError):
            terms.suggest(request, **args)
    atlas.maintain(withdraw_sources=["b"], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation"):
        terms.suggest(request)


def test_map_associations_reuse_dense_rank_and_exclude_every_proposal(tmp_path):
    data = {str(i): f"orchard amber variety {i}".encode() for i in range(20)}
    data["0"] = b"unrelated"
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    rows = np.random.default_rng(49).normal(size=(20, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, tmp_path, data, lambda _: rows))
    terms = Associations(bank, LocalSearch(bank, data))
    calls = []
    session = MapSession(bank, lambda q: calls.append(q) or rows[1])
    request = session.plan("orchard variety", max_calls=0)
    blocked = {p.source_id for p in bank.rank(rows[1])}
    report = terms.suggest(request, limit=2)
    assert report["terms"][0]["term"] == "amber"
    assert report["terms"][0]["witnesses"] == len(blocked - {"0"})
    outside = terms.rank(request, limit=2)
    assert len(outside) == 2 and all(p.source_id not in blocked for p in outside)
    assert calls == ["orchard variety"]


def test_term_targets_require_two_distinct_annotated_sources_and_exclude_question():
    data = {"a": b"orchard amber amber iris", "b": b"orchard amber iris"}
    label = {"a": {(0, 13), (14, 24)}, "b": {(0, 13)}}
    reports = {"x": {"terms": [{"term": "iris"}, {"term": "amber"}]},
               "y": {"terms": [{"term": "orchard"}]}}
    totals, scores = assess_terms(data, ["orchard"], [label], set(), [reports])
    assert totals == {"questions": 1, "eligible": 1, "terms": 1}
    assert scores["x"]["hit"] == scores["x"]["win_y"] == 1
    assert scores["x"]["first"] == scores["y"]["hit"] == 0
    for subset, changed in [({"a": label["a"]}, set()), (label, {"a"})]:
        totals, scores = assess_terms(data, ["orchard"], [subset], changed, [reports])
        assert totals["questions"] == 1 and not totals["eligible"] and not scores["x"]["hit"]


def test_repeated_spans_from_one_source_are_one_witness(tmp_path):
    data = {"a": b"orchard amber. " * 96, "b": b"amber fruit", "c": b"unrelated"}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    rng = np.random.default_rng(44)
    bank = SourceMap(prepare(atlas, tmp_path, data, lambda t: rng.normal(size=(len(t), 4096))))
    search = LocalSearch(bank, data)
    leads = [p for p in search._index.pointers if p.source_id == "a"]
    assert len(leads) > 1
    request = MapSession(bank, lambda _: None, search=lambda _: leads).plan(
        "orchard", search_only=True)
    assert not Associations(bank, search).suggest(request, weighting="search")["terms"]


def test_term_only_handoff_executes_one_search_per_arm(tmp_path, monkeypatch):
    class ObservedSearch(LocalSearch):
        def __call__(self, text):
            prompts.append(text)
            return super().__call__(text)

    data = {str(i): f"orchard amber fruit crop {i}".encode() for i in range(24)}
    data["0"] = b"outside"
    index = tmp_path / "index"
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=index)
    rows = np.random.default_rng(9).normal(size=(24, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, index, data, lambda _: rows))
    search = ObservedSearch(bank, data)
    terms = Associations(bank, search)
    paths = {s: tmp_path / s for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    question = "orchard"
    prompts = []
    donor = MapSession(bank, lambda _: rows[1]).plan(question)
    for mode in ("map", "uniform"):
        expected = tuple(r["term"] for r in terms.suggest(donor, weighting=mode)["terms"])
        assert terms.hints(donor, weighting=mode) == expected
    monkeypatch.setattr(terms, "_project", lambda *_: pytest.fail("ranked outside spans"))
    traces = compare_search(bank, search, terms, question, rows[1], paths)
    assert len(prompts) == 3 and prompts[0] == question
    assert all(set(q.split()) == {"orchard", "amber", "fruit", "crop"} for q in prompts[1:])
    for trace in traces.values():
        assert len(trace.opened) <= 8 and sum(b - a for _, a, b in trace.opened) <= 3072
        assert trace.replacement is None
    paths[traces["blind"].opened[0][0]].write_bytes(b"wrong")
    with pytest.raises(RuntimeError, match="unverified"):
        compare_search(bank, search, terms, question, rows[1], paths)


def test_term_grading_separates_new_source_from_reordered_evidence():
    from dataclasses import replace

    from atlas.benchmarks.adaptive_discovery import Trace

    a, b, c = [(key, 0, 3) for key in "abc"]
    blind = Trace((a, b), None, 0, (a,), 1, 3)
    row = dict(blind=blind, map=replace(blind, initial=(c,), opened=(c,)),
               uniform=replace(blind, initial=(b,), opened=(b,)))
    labels = [{key: {(0, 3)}} for key in "abc"]
    stats = grade_search(iter(labels), iter([row] * 3), set())
    assert stats["map"]["win_blind"] == stats["map"]["loss_blind"] == 1
    assert stats["map"]["new_complete"] == stats["map"]["new_sources"] == 1
    assert stats["uniform"]["win_blind"] == 1 and stats["uniform"]["new_sources"] == 0
    with pytest.raises(ValueError, match="budgets"):
        grade_search(labels[:1], [dict(row, map=replace(blind, calls=2))], set())
