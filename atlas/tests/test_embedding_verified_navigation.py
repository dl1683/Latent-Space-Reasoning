import numpy as np
import pytest

from atlas.benchmarks.embedding_map_session import LocalSearch, MapSession
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.embedding_verified_navigation import compare
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


@pytest.fixture
def corpus(tmp_path):
    data = {str(i): f"Lake Park {i}\nRiver crossing at Silver Town.".encode() for i in range(9)}
    paths = {k: tmp_path / k for k in data}
    for k, path in paths.items():
        path.write_bytes(data[k])
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    vectors = np.random.default_rng(3).normal(size=(9, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, directory, data, lambda _: vectors))
    search = LocalSearch(bank, data)
    request = MapSession(bank, lambda _: vectors[0], search=search).plan("Lake crossing", max_calls=5)
    return request, search, paths, atlas, directory


def test_on_demand_selection_matches_verified_prefix(corpus):
    request, search, paths, _, _ = corpus
    base = request.read(OpenLedger(paths, 5, 3072))
    ledger = OpenLedger(paths, 5, 3072)
    seen = []

    def choose(question, opened, choices):
        assert request.question == question and len(opened) == ledger.verified
        assert opened == tuple(seen)
        assert not set(choices).intersection(p for p, _ in opened)
        return choices[-1]

    stream = request.navigate(ledger, choose, stream=True)
    assert ledger.calls == 0
    for pair in stream:
        seen.append(pair)
        assert ledger.verified == len(seen)
    assert tuple(seen) == (base[0], *reversed(base[1:]))
    assert request.navigate(OpenLedger(paths, 5, 3072), lambda *_: None) == base
    results = compare(search, request, paths)
    assert results["once"][:2] == results["repeat"][:2]
    assert set(results["repeat"]) == set(results["base"])


def test_stop_invalid_choice_and_exclusive_ledger(corpus):
    request, _, paths, _, _ = corpus
    pairs = request.navigate(OpenLedger(paths, 5, 3072), lambda *_: pytest.fail("selected after stop"),
                             stop=lambda opened: len(opened) == 1)
    assert len(pairs) == 1
    for bad in (pairs[0][0], request.preview._details[-1][0]):
        ledger = OpenLedger(paths, 5, 3072)
        with pytest.raises(ValueError, match="remaining"):
            request.navigate(ledger, lambda *_: bad)
        assert ledger.calls == 1
    ledger = OpenLedger(paths, 5, 3072)

    def spend(*_):
        ledger.calls += 1

    with pytest.raises(RuntimeError, match="ledger"):
        request.navigate(ledger, spend)
    assert ledger.verified == 1
    ledger = OpenLedger(paths, 5, 3072)
    with pytest.raises(RuntimeError, match="ledger"):
        request.navigate(ledger, lambda *_: None, stop=spend)
    assert ledger.verified == 1


def test_generation_change_inside_reader(corpus):
    request, _, paths, atlas, directory = corpus
    ledger = OpenLedger(paths, 5, 3072)

    def change(q, opened, choices):
        atlas.maintain(withdraw_sources=[choices[0].source_id], persist_dir=directory)
        return choices[0]

    with pytest.raises(RuntimeError, match="generation"):
        request.navigate(ledger, change)
    assert ledger.calls == 1
