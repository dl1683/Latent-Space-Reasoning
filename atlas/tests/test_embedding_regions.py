import json

import numpy as np
import pytest

from atlas.benchmarks.embedding_associations import Associations
from atlas.benchmarks.embedding_map_session import LocalSearch
from atlas.benchmarks.embedding_regions import Regions
from atlas.benchmarks.embedding_region_audit import evaluate
from atlas.benchmarks.embedding_region_terms import RegionTerms
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def test_region_term_votes_and_cross_region_counts(tmp_path):
    data = {str(i): (b"apple shared" if i < 4 else b"copper") for i in range(8)}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    axis = np.random.default_rng(110).normal(size=4096).astype(np.float32)
    rows = np.stack([axis if i < 4 else -axis for i in range(8)])
    bank = SourceMap(prepare(atlas, tmp_path, data, lambda _: rows))
    terms = Associations(bank, LocalSearch(bank, data))
    regions = Regions(bank, terms, depth=2)
    view = RegionTerms(regions, terms)
    report = json.loads(json.dumps(view.describe("apple apple", axis, limit=2)))
    left, right = [r["region"] for r in report["regions"]]
    assert report["regions"][0]["matches"] == [dict(term="apple", sources=2, regions=2)]
    link = view.connections(left, right, question="apple")
    assert link["shared"] == [dict(term="shared", left=2, right=2, total=4)]
    assert not view.connections(left, right, question="apple shared")["shared"]
    assert view.controls("unlisted", axis)["mixed"] == regions.route(axis)
    with pytest.raises(ValueError):
        view.connections(left, left)
    with pytest.raises(ValueError):
        view.describe("", axis)
    atlas.maintain(withdraw_sources=["1"], persist_dir=tmp_path)
    with pytest.raises(RuntimeError, match="generation"):
        view.describe("apple", axis)
    with pytest.raises(RuntimeError, match="generation"):
        view.connections(left, right)


def test_whole_map_regions_are_balanced_and_bound(tmp_path):
    data = {str(i): ("apple fruit" if i < 4 else "copper metal").encode() for i in range(9)}
    paths = {s: tmp_path / s for s in data}
    for s, p in paths.items():
        p.write_bytes(data[s])
    root = tmp_path / "index"
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=root)
    rng = np.random.default_rng(124)
    axis = rng.normal(size=4096).astype(np.float32)
    rows = np.stack([axis if i < 4 else -axis for i in range(9)])
    bank = SourceMap(prepare(atlas, root, data, lambda _: rows))
    terms = Associations(bank, LocalSearch(bank, data))
    regions = Regions(bank, terms, depth=1)
    overview = json.loads(json.dumps(regions.describe()))
    assert overview["sources"] == 9 and overview["total_regions"] == 2
    ids = [p.source_id for r in overview["regions"] for p in regions.members(r["region"])]
    assert sorted(ids) == list(data)
    assert sorted(r["sources"] for r in overview["regions"]) == [4, 5]
    assert regions.array_bytes == 4096 * 4 * 2 + 9 * 4
    first, = regions.describe(axis, limit=1)["regions"]
    assert first["cosine"] > 0
    assert "apple" in {x["term"] for x in first["terms"]}
    assert first["region"] != regions.describe(-axis, limit=1)["regions"][0]["region"]
    assert regions.route(axis)[0] == first["region"]
    scoped = regions.rank(axis, visit=1)
    allowed = set(regions.members(first["region"]))
    assert scoped == tuple(p for p in bank.rank(axis) if p in allowed)
    assert regions.rank(axis, visit=2) == tuple(bank.rank(axis))
    counts, times = evaluate(regions, [axis, -axis], [{"0"}, {"8"}], set(), visit=1)
    assert counts["all"] == counts["routed"] == counts["full"] == len(times) == 2
    assert counts["wrong"] == 0 and counts["sources_scored"] == 9
    ledger = OpenLedger(paths, 1, 32)
    pairs = regions.read(first["region"], ledger)
    assert ledger.verified == len(pairs) == 1
    assert first["examples"][0] == pairs[0][0].to_dict()
    pending = regions.read(first["region"], OpenLedger(paths, 2, 64), stream=True)
    next(pending)
    with pytest.raises(ValueError):
        Regions(bank, terms, depth=4)
    with pytest.raises(ValueError):
        regions.members(-1)
    with pytest.raises(ValueError):
        regions.rank(axis, visit=0)
    with pytest.raises(ValueError):
        regions.describe(rows)
    with pytest.raises(ValueError):
        regions.describe(limit=False)
    atlas.maintain(withdraw_sources=["2"], persist_dir=root)
    with pytest.raises(RuntimeError, match="generation"):
        next(pending)
    with pytest.raises(RuntimeError, match="generation"):
        regions.describe()


def test_identical_codes_do_not_claim_topic_preference(tmp_path):
    data = {str(i): b"identical" for i in range(4)}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    rows = np.ones((4, 4096), np.float32)
    bank = SourceMap(prepare(atlas, tmp_path, data, lambda _: rows), mode="live")
    regions = Regions(bank, Associations(bank, LocalSearch(bank, data)), depth=1)
    assert regions.describe(rows[0])["flat"]
    assert not regions.describe(rows[0])["regions"]
    assert regions.rank(rows[0], visit=1) == tuple(bank.rank(rows[0]))
    assert all(not r["terms"] for r in regions.describe()["regions"])
