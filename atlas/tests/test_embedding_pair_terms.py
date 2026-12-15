import json

import numpy as np
import pytest

from atlas.benchmarks.embedding_associations import Associations
from atlas.benchmarks.embedding_map_session import LocalSearch
from atlas.benchmarks.embedding_pair_terms import PairIndex, grade
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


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
