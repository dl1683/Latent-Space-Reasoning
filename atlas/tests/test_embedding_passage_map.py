from dataclasses import replace

import numpy as np
import pytest

from atlas.benchmarks.embedding_map_session import MapSession
from atlas.benchmarks.embedding_passage_map import PassageMap, assess, first_missing, opportunity
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.engine import Atlas


def test_recover_unproposed_passage_with_existing_vectors(tmp_path):
    data = {str(i): f"River {i}\nSmall town.".encode() for i in range(10)}
    data["0"] = b"Long Valley\n" + b"River valley and canals in the hills. " * 100
    paths = {key: tmp_path / key for key in data}
    for key, path in paths.items():
        path.write_bytes(data[key])
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rng = np.random.default_rng(123)
    vectors = []

    def encode(texts):
        rows = rng.normal(size=(len(texts), 4096)).astype(np.float32)
        rows[:len(rows)-9] = rows[0]
        vectors.append(rows)
        return rows

    prepared = prepare(atlas, directory, data, encode)
    bank = SourceMap(prepared)
    side = PassageMap(bank, vectors[0])
    assert list(side.parts) == ["0"] and len(side.parts["0"]) > 1
    assert side.codes.nbytes == 512 * len(side.parts["0"])
    with pytest.raises(ValueError, match="span order"):
        PassageMap(bank, vectors[0][1:])
    q = vectors[0][0]
    request = MapSession(bank, lambda _: q).plan("valley", max_bytes=8192)
    traces = side.compare(request, q, paths)
    read = first_missing(bank)
    _, trace = read(request, OpenLedger(paths, 8, 8192))
    assert trace == traces["first"]
    _, trace = read(request, OpenLedger(paths, 8, 8192), stop=lambda pairs: len(pairs) == 4)
    assert trace.replacement is None
    base, query = traces["base"], traces["query"]
    assert query.prefix_count == 4 and query.opened[:4] == base.opened[:4]
    new = query.opened[4]
    assert new[0] == "0" and new not in base.initial
    label = {"0": {new[1:]}}
    stats = assess([label], [traces], set())
    assert opportunity(label, base, side.parts, set())
    assert not opportunity(label, base, side.parts, {"0"})
    assert not opportunity(label, base, {}, set())
    assert stats["query"]["recovered"] == stats["query"]["win"] == 1
    assert assess([label], [traces], {"0"})["query"]["new"] == 0
    with pytest.raises(ValueError, match="matched"):
        assess([label], [dict(traces, query=replace(query, budget=5))], set())
    assert len(vectors) == 1
    atlas.maintain(withdraw_sources=["0"], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation"):
        side.proposals(request, q)


def test_no_extra_rows_for_single_span_sources(tmp_path):
    data = {"a": b"one", "b": b"two"}
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=tmp_path)
    vectors = np.random.default_rng(17).normal(size=(2, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, tmp_path, data, lambda _: vectors))
    side = PassageMap(bank, vectors)
    request = MapSession(bank, lambda _: vectors[0]).plan("one")
    assert side.codes.nbytes == 0 and not any(side.proposals(request, vectors[0]).values())
