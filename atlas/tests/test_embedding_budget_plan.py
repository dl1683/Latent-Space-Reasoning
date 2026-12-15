from itertools import combinations

import numpy as np
import pytest

from atlas.benchmarks.embedding_budget_plan import compare, pack, plans
from atlas.benchmarks.embedding_map_session import MapSession
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def test_frontier_matches_exhaustive_subsets():
    rng = np.random.default_rng(28)
    for n in range(11):
        for _ in range(8):
            sizes = rng.integers(1, 10, size=n).tolist()
            values = rng.integers(1, 10, size=n).tolist()
            calls, budget = int(rng.integers(0, n + 2)), int(rng.integers(0, 40))
            chosen = pack(sizes, values, calls, budget)

            def objective(ids):
                return sum(values[i] for i in ids), -sum(sizes[i] for i in ids)

            oracle = max(objective(ids) for k in range(calls + 1)
                         for ids in combinations(range(n), k) if -objective(ids)[1] <= budget)
            assert tuple(sorted(set(chosen))) == chosen
            assert len(chosen) <= calls and objective(chosen) == oracle
    assert pack([9, 5, 5], [6, 4, 4], 2, 10) == (1, 2)
    with pytest.raises(ValueError, match="positive"):
        pack([1], [np.nan], 1, 10)


def test_exact_verified_subset_and_stale_request(tmp_path):
    data = {str(i): f"Town {i}\n".encode() + b"river " * (i+1) for i in range(12)}
    paths = {s: tmp_path / s for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(0).normal(size=(12, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, directory, data, lambda texts: rows))
    v = rows[0]
    session = MapSession(bank, lambda _: v, search=lambda _: bank.pointers)
    for calls, budget in [(0, 0), (1, 100), (4, 120), (7, 200)]:
        request = session.plan("river", max_calls=calls, max_bytes=budget)
        traces = compare(bank, request, v, paths)
        packed = request.allocate(lambda q, rows: (r["final_score"] for r in rows))
        _, trace = packed.record(OpenLedger(paths, calls, budget))
        assert trace.opened == traces["pack"].opened
        assert packed.describe()["planned_calls"] == len(trace.opened)
        base = traces["base"]
        for trace in traces.values():
            assert trace.opened[:1] == base.opened[:1]
            assert set(trace.opened) <= set(base.initial)
            assert len(set(trace.opened)) == len(trace.opened) <= calls
            assert sum(b - a for _, a, b in trace.opened) <= budget
    with pytest.raises(ValueError, match="hybrid"):
        plans(bank, MapSession(bank, lambda _: v).plan("river"), v)
    for values in ([], [-1] * len(rows), [np.inf] * len(rows)):
        with pytest.raises(ValueError, match="utility"):
            request.allocate(lambda *_: values)

    scored = []

    def reader(q, candidates):
        scored.append(q)
        candidates[0]["pointer"]["source_id"] = "edited"
        return [0] * (len(candidates) - 1) + [1]

    chosen = request.allocate(reader)
    info = chosen.describe()
    assert info["planned_calls"] == 2
    assert info["candidates"][-1]["read"] == 2
    assert all(r["pointer"]["source_id"] != "edited" for r in info["candidates"])
    ledger = OpenLedger(paths, 7, 200)
    stream = chosen.read(ledger, stream=True)
    assert ledger.calls == 0
    assert list(stream) == list(chosen.record(OpenLedger(paths, 7, 200))[0])
    assert ledger.verified == 2 and ledger.bytes_read == info["planned_bytes"]
    assert scored == ["river"]
    with pytest.raises(ValueError, match="limits"):
        chosen.read(OpenLedger(paths, 4, 200))
    atlas.maintain(withdraw_sources=["0"], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation"):
        chosen.describe()
    with pytest.raises(RuntimeError, match="generation"):
        plans(bank, request, v)
