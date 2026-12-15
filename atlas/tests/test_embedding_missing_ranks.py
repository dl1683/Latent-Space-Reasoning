import numpy as np
import pytest

from atlas.benchmarks.embedding_map_session import LocalSearch, MapSession
from atlas.benchmarks.embedding_missing_ranks import audit, compare, feasible, positions
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.engine import Atlas


def test_outside_ranks_exclude_whole_pool():
    assert positions("abcde", {"a", "c"}, "d") == (4, 2)
    assert positions("abc", {"a", "c"}, "d") == (None, None)
    with pytest.raises(ValueError, match="missing"):
        positions("abc", {"b"}, "b")


def test_real_prefix_and_outside_audit(tmp_path):
    data = {str(i): f"Town {i}\nRiver valley windmill and meadow".encode() for i in range(40)}
    paths = {s: tmp_path / s for s in data}
    for key, path in paths.items():
        path.write_bytes(data[key])
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(14).normal(size=(40, 4096)).astype(np.float32)
    prepared = prepare(atlas, directory, data, lambda _: rows)
    bank = SourceMap(prepared)
    search = LocalSearch(bank, data)
    q = "river"
    request = MapSession(bank, lambda _: rows[0], search=search).plan(q)
    traces = compare(bank, search, request, paths)
    base = traces["base"]
    selected = traces["overlap"]
    assert selected.prefix_count == 4 and selected.opened[:4] == base.opened[:4]
    s = selected.opened[4][0]
    assert s not in {p[0] for p in base.initial}
    target = bank.pointers[bank._source_pos[s]]
    label = {s: {(0, len(data[s]))}}
    assert feasible(base, label, [target], 4)
    assert not feasible(base, label, [target], 8)
    assert not feasible(base, label, [], 0)
    with pytest.raises(ValueError, match="prefix"):
        feasible(base, label, [target], 9)

    def run(changed):
        return list(audit(bank, search, prepared[2], [q], lambda _: rows[0], paths,
                          [label], changed, [base]))

    i, ranks = run(set())[0]
    assert i == 0 and ranks["aff"][1] == 1
    assert ranks["link"] == (None, None)
    assert run({s}) == []
    paths[base.opened[0][0]].write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="unverified"):
        run(set())
