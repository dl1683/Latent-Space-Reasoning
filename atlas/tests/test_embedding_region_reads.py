import json

import numpy as np
import pytest

from atlas.benchmarks.embedding_associations import Associations
from atlas.benchmarks.embedding_map_session import LocalSearch, MapSession
from atlas.benchmarks.embedding_region_reads import RegionReplay
from atlas.benchmarks.embedding_region_terms import RegionTerms
from atlas.benchmarks.embedding_regions import Regions
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.engine import Atlas


def test_region_replay_uses_indexed_nonquery_cues_and_verified_prefix(tmp_path):
    data = {str(i): (b"apple shared" if i < 4 else b"copper") for i in range(8)}
    paths = {s: tmp_path / s for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    atlas = Atlas()
    root = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=root)
    axis = np.random.default_rng(110).normal(size=4096).astype(np.float32)
    rows = np.stack([axis if i < 4 else -axis for i in range(8)])
    bank = SourceMap(prepare(atlas, root, data, lambda _: rows))
    search = LocalSearch(bank, data)
    terms = Associations(bank, search)
    replay = RegionReplay(RegionTerms(Regions(bank, terms, depth=2), terms), terms)
    prefix, fallback = bank.pointers[4:7], bank.pointers[7]
    actual, shifted = replay._choices("apple", axis, prefix, 12, fallback)
    assert actual.source_id in "0123" and shifted == fallback
    assert replay._choices("apple shared", axis, prefix, 12, fallback) == (fallback, fallback)
    assert replay._choices("apple", axis, prefix, 11, fallback) == (fallback, fallback)
    calls = []
    session = MapSession(bank, lambda q: calls.append(q) or axis, search=search)
    before, overview = session.plan_with_overview("apple", replay.view, limit=1,
                                                  max_calls=4, max_bytes=48)
    assert calls == ["apple"]
    region, = json.loads(json.dumps(overview))["regions"]
    assert sorted(region["planned_reads"] + overview["outside_reads"]) == [1, 2, 3, 4]
    assert region["planned_reads"] and overview["outside_reads"]
    assert region["example"]["source_id"] in "0123"
    request = session.plan("apple", max_calls=4, max_bytes=48)
    assert before.describe() == request.describe()
    outputs = replay.compare(request, axis, paths)
    for order in outputs.values():
        assert order[:3] == outputs["heading"][:3] and len(order) == 4
        assert sum(b-a for _, a, b in order) <= 48
    paths[outputs["heading"][0][0]].write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="unverified"):
        replay.compare(request, axis, paths)
