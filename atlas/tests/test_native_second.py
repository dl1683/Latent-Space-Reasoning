import numpy as np
import pytest

from atlas.benchmarks.embedding_hybrid_second import _orders, selector
from atlas.benchmarks.embedding_map_session import MapSession
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.embedding_support_groups import compare_second
from atlas.benchmarks.native_second import read
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


@pytest.mark.parametrize("linked", [True, False])
def test_real_request_fixed_lead(tmp_path, linked):
    data = {str(i): f"Lake Place {i}\nText.".encode() for i in range(9)}
    if linked:
        for s in data:
            data[s] += b" " + b" ".join(f"Lake Place {k}".encode() for k in data if k != s)
    paths = {s: tmp_path / s for s in data}
    for key, raw in data.items():
        paths[key].write_bytes(raw)
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(123).normal(size=(9, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, directory, data, lambda _: rows))
    vector = rows[0]
    request = MapSession(bank, lambda _: vector).plan("lake", max_calls=5)
    orders = _orders(bank, vector, request.preview)
    base = orders["base"]
    assert len(base) == 5
    results, timings = compare_second(bank, vector, request, paths)
    assert len(results) == 5 and timings.keys() == results.keys()
    assert results["linked_residual"] == results["base" if linked else "residual"]
    empty = MapSession(bank, lambda _: vector).plan("lake", max_calls=0)
    rows_out, timings = compare_second(bank, vector, empty, paths)
    assert not timings and not any(rows_out.values())

    def ledger():
        return OpenLedger(paths, 5, 3072)

    for policy in (*orders, "linked_residual"):
        expected = ("base" if linked else "residual") if policy == "linked_residual" else policy
        pairs, trace = read(request, ledger(), selector(bank, vector, request, policy=policy))
        assert tuple(p for p, _ in pairs) == orders[expected]
        assert trace.prefix_count == 1 and len(trace.opened) == 5
        assert pairs[0] == (base[0], data[base[0].source_id])

    calls = []

    def choose(question, lead, choices):
        calls.append((question, lead, choices))
        return choices[-1]

    pairs, trace = read(request, ledger(), choose, stop=lambda opened: len(opened) == 1)
    assert not calls and len(pairs) == 1 and trace.replacement is None
    pairs, _ = read(request, ledger(), choose)
    assert calls == [("lake", pairs[0], base[1:])]
    assert tuple(p for p, _ in pairs) == (base[0], base[-1], *base[1:-1])
    spent = ledger()
    with pytest.raises(ValueError, match="outside"):
        read(request, spent, lambda *_: request.preview._details[-1][0])
    assert spent.calls == spent.verified == 1

    def withdraw(*args):
        atlas.maintain(withdraw_sources=["0"], persist_dir=directory)
        return None

    spent = ledger()
    with pytest.raises(RuntimeError, match="generation"):
        read(request, spent, withdraw)
    assert spent.calls == spent.verified == 1
