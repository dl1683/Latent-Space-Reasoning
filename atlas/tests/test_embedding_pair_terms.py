import json

import numpy as np
import pytest

from atlas.benchmarks.embedding_associations import Associations
from atlas.benchmarks.embedding_map_session import LocalSearch, MapSession
from atlas.benchmarks.embedding_pair_reads import compare
from atlas.benchmarks.embedding_pair_terms import PairIndex, grade
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def test_combined_reader_matches_native_second_and_retains_skipped_spans(tmp_path):
    from atlas.benchmarks.embedding_hybrid_second import selector
    from atlas.benchmarks.embedding_two_leads import compare_reads, linked_order
    from atlas.benchmarks.native_second import read

    data = {"a": b"short", "b": b"body", "c": b"also", "d": b"extra",
            "e": b"long paragraph " * 15}
    paths = {s: tmp_path / (s + ".txt") for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    rows = np.random.default_rng(621).normal(size=(5, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, tmp_path, data, lambda _: rows))
    a, b, c, d, e = bank.pointers
    session = MapSession(bank, lambda _: rows[2], search=lambda _: [e, a, b, c, d])
    request = session.plan("probe", max_calls=3, max_bytes=30, search_only=True)
    adjusted = linked_order(bank, request, rows[2])
    assert [r[0] for r in adjusted.preview._details] == [e, a, c, b, d]
    assert [r[0] for r in request.preview._details] == [e, a, b, c, d]
    _, trace = read(request, OpenLedger(paths, 3, 30), selector(bank, rows[2], request))
    result = compare_reads(bank, request, rows[2], paths,
                           policies=("base", "linked", "combined", "combined_wrong"))
    assert tuple(result["linked"]) == trace.opened
    assert sorted(result["linked"]) == sorted(result["base"])
    assert result["combined"][:2] == result["combined_wrong"][:2] == result["linked"][:2]
    actual = session.plan("probe", max_calls=3, max_bytes=30)
    expected = compare_reads(bank, actual, rows[2], paths, policies=("combined",))
    _, trace = session.record_after_two("probe", OpenLedger(paths, 3, 30), linked_second=True)
    assert list(trace.opened) == expected["combined"]


def test_pair_navigation_obeys_link_protection_and_charges_displacement(tmp_path):
    data = {"a": b"see Copper Bridge amber", "b": b"Copper Bridge\nother",
            "c": b"third", "d": b"amber"}
    paths = {s: tmp_path / (s + ".txt") for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    rows = np.random.default_rng(88).normal(size=(4, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, tmp_path, data, lambda _: rows))
    index = PairIndex(bank, Associations(bank, LocalSearch(bank, data)))
    a, b, c, d = bank.pointers

    def replay(order, max_bytes=128):
        session = MapSession(bank, lambda _: rows[3], search=lambda _: order)
        request = session.plan("Copper Bridge", search_only=True, max_calls=3, max_bytes=max_bytes)
        results = compare(index, request, rows[3], paths)
        for intervals in results.values():
            assert len(set(intervals)) == len(intervals) <= 3
            assert sum(end - start for _, start, end in intervals) <= max_bytes
        return {m: [s for s, *_ in v] for m, v in results.items()}

    linked = replay([a, b, c])
    assert linked["pairs"] == linked["sum"] == linked["base"] == ["a", "b", "c"]
    assert set(linked["first_pairs"][:2]) == {"a", "d"}
    free = replay([a, c, b])
    assert free["pairs"] == free["sum"] == ["a", "d", "c"]
    assert "d" not in free["linked"]
    tight = replay([a, c, b], len(data["a"]) + 4)
    assert tight["first_pairs"] == tight["pairs"] == ["a"]


def test_factorized_scores_equal_explicit_distinct_pairs(tmp_path):
    data = {"a": b"orchard amber amber", "b": b"orchard amber copper",
            "c": b"copper amber", "d": b"silver"}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    rows = np.random.default_rng(481).normal(size=(4, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, tmp_path, data, lambda _: rows))
    index = PairIndex(bank, Associations(bank, LocalSearch(bank, data)))
    weights = index._weights(rows[1])
    report = json.loads(json.dumps(index.suggest("orchard", rows[1])))
    comparison = index.compare("orchard", rows[1])
    assert report == comparison["pairs"]
    assert {t["term"] for t in report["terms"]} == {"amber", "copper"}
    for entry in report["terms"]:
        ids = [i for i, text in enumerate(data.values()) if entry["term"].encode() in text]
        energy = sum(weights[i] * weights[j] for i in ids for j in ids if i != j)
        assert entry["score"] == pytest.approx(np.sqrt(energy) * np.log(5 / (1 + len(ids))))
        expected = sorted(ids, key=lambda i: -weights[i])[:2]
        assert entry["examples"] == [bank.pointers[i].to_dict() for i in expected]
        for mode, signal in (("best", np.sqrt(weights[expected].prod())),
                             ("average", np.sqrt(energy / (len(ids) * (len(ids) - 1)))),
                             ("sum", weights[ids].sum())):
            item = next(t for t in comparison[mode]["terms"] if t["term"] == entry["term"])
            assert item["score"] == pytest.approx(signal * np.log(5 / (1 + len(ids))))
    assert not index.suggest("amber copper orchard", rows[1])["terms"]
    paths = {s: tmp_path / (s + ".txt") for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    ledger = OpenLedger(paths, 2, 128)
    assert len(index.read(ledger, report)) == ledger.verified == 2
    short = OpenLedger(paths, 2, 1)
    assert not index.read(short, report) and short.calls == 0
    tampered = json.loads(json.dumps(report))
    tampered["terms"][0]["examples"][0]["byte_end"] += 1
    with pytest.raises(ValueError, match="current sources"):
        index.read(OpenLedger(paths, 2, 128), tampered)
    with pytest.raises(ValueError):
        index.suggest("orchard", rows[1], limit=False)
    with pytest.raises(ValueError):
        index.suggest("orchard", rows)
    atlas.maintain(withdraw_sources=["a"], persist_dir=tmp_path)
    with pytest.raises(RuntimeError, match="generation"):
        index.suggest("orchard", rows[1])


def test_term_in_both_labels_must_also_be_in_both_suggested_spans():
    data = {"a": b"amber", "b": b"amber other amber"}
    label = {"a": {(0, 5)}, "b": {(12, 17)}}
    def report(start):
        return {"terms": [{"term": "amber", "examples": [
            dict(source_id="a", byte_start=0, byte_end=5),
            dict(source_id="b", byte_start=start, byte_end=start + 5)]}]}

    rows = [{"right": report(12), "wrong": report(0)}]
    totals, stats = grade(data, ["orchard"], [label], set(), rows)
    assert totals["eligible"] == stats["wrong"]["vocabulary"] == 1
    assert stats["right"]["first"] == stats["right"]["win_wrong"] == 1
    assert stats["wrong"]["paired"] == 0
    assert grade(data, ["orchard"], [label], {"a"}, rows)[1]["right"]["paired"] == 0
