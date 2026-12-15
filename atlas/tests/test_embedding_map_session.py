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


def test_single_line_body_discovers_heading_after_update():
    data = {"a": b"Silver Town", "b": b"Silver Town\nMining settlement"}
    postings = HeadingPostings().update(data, data)
    assert postings.links(data)[0, 1] == 1
    data["a"] = b"A different place"
    assert postings.update({"a": data["a"]}, data).links(data).nnz == 0
