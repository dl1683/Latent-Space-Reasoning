import numpy as np
import pytest

from atlas.benchmarks.embedding_map_session import MapSession
from atlas.benchmarks.embedding_set_plan import EvidenceState, compare, plan
from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def test_exact_marginal_values_with_correlated_and_duplicate_rows():
    rng = np.random.default_rng(23)
    x = rng.normal(size=(10, 12))
    x[4] = x[1]
    values = rng.uniform(size=len(x))
    kernel = np.eye(len(x)) + x @ x.T
    signal = np.sqrt(values * np.diag(kernel))
    state = EvidenceState(x, values)
    chosen = []

    def objective(ids):
        if not ids:
            return 0.
        return signal[ids] @ np.linalg.solve(kernel[np.ix_(ids, ids)], signal[ids])

    for i in (1, 4, 6, 2, 0, 7):
        expected = [0. if j in chosen else objective([*chosen, j]) - objective(chosen)
                    for j in range(len(x))]
        np.testing.assert_allclose(state.gains(), expected, atol=1e-12)
        state.include(i)
        chosen.append(i)
    for bad in (7, -1, True, len(x)):
        with pytest.raises(ValueError, match="index"):
            state.include(bad)


def test_joint_plan_reuses_scores_and_keeps_verified_ledger(tmp_path):
    data = {str(i): f"Lake {i}\nWaterway".encode() for i in range(8)}
    paths = {s: tmp_path / s for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    directory = tmp_path / "index"
    atlas = Atlas()
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    vectors = np.random.default_rng(2).normal(size=(8, 4096)).astype(np.float32)
    vectors[1] = vectors[0]
    prepared = prepare(atlas, directory, data, lambda _: vectors)
    bank = SourceMap(prepared)
    session = MapSession(bank, lambda _: vectors[0], search=lambda _: bank.pointers)
    request = session.plan("water", max_calls=4)
    traces = compare(bank, request, paths)
    chosen = request.allocate_joint(bank)
    pairs = chosen.read(OpenLedger(paths, 4, 3072))
    assert tuple((p.source_id, p.byte_start, p.byte_end) for p, _ in pairs) == traces["joint"].opened
    assert chosen.describe()["planned_bytes"] == sum(len(b) for _, b in pairs)
    assert traces["base"].opened == traces["static"].opened
    assert traces["joint"].opened[0] == traces["base"].opened[0]
    calls = []

    def reader(q, rows):
        calls.append(q)
        return [int(i == 7) for i in range(len(rows))]

    sparse = request.allocate_joint(bank, reader)
    assert sparse.describe()["planned_calls"] == 2
    assert sparse.describe()["candidates"][7]["read"] == 2
    assert session.plan("empty", max_calls=0).allocate_joint(bank, reader).describe()["planned_calls"] == 0
    assert calls == ["water"]
    for values in ([1], [np.nan]*8, [-1]*8):
        with pytest.raises(ValueError, match="utilities"):
            plan(bank, request, values=values)
    with pytest.raises(ValueError, match="binary"):
        plan(SourceMap(prepared, "float"), request)
    atlas.maintain(withdraw_sources=["0"], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation"):
        chosen.describe()
