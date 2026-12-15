from dataclasses import replace

import numpy as np
import pytest

from atlas.benchmarks.adaptive_discovery import Trace
from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_map_reach import compare, score
from atlas.benchmarks.embedding_map_session import LocalSearch, MapSession
from atlas.benchmarks.embedding_source_map import SourceMap, prepare, rotate
from atlas.engine import Atlas


def test_count_only_actual_new_sources_and_charge_displacement():
    a, b, c = ("a", 0, 3), ("b", 0, 3), ("c", 0, 3)
    base = Trace((a, b), None, 0, (a, b), 2, 6)
    new = replace(base, replacement=(a, c, b), prefix_count=1, opened=(a, c))
    row = {"base": base, "residual": new, "query": base}
    labels = [{s: {(0, 3)} for s in ids} for ids in ("ac", "ab", "bc")]
    reasons, stats = score(labels, [row] * 3, set())
    assert reasons == {"missing_source": 2, "complete": 1}
    assert stats["residual"] == dict(missing_pairs=2, proposed_hits=2,
                                     opened_outside=3, found=2, unique=2, complete=1,
                                     new_complete=1, new_feasible=1, win=1, loss=1,
                                     calls=6, size=18)
    _, overlap = score(labels, [dict(row, query=new)] * 3, {"b"})
    assert overlap["residual"]["found"] == 1 and overlap["residual"]["unique"] == 0
    with pytest.raises(ValueError, match="matched"):
        score(labels[:1], [dict(row, query=replace(new, budget=7))], set())


def test_discovery_excludes_even_unscheduled_candidates(tmp_path):
    data = {str(i): f"Lake Place {i}\nRiver bank and canal".encode() for i in range(40)}
    paths = {s: tmp_path / s for s in data}
    for s, raw in data.items():
        paths[s].write_bytes(raw)
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(35).normal(size=(40, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, directory, data, lambda _: rows))
    search = LocalSearch(bank, data)
    session = MapSession(bank, lambda _: rows[0], search=search)
    request = session.plan("Lake canal")
    traces = compare(bank, search, request, rows[0], paths)
    base = traces["base"]
    assert len(base.initial) > len(base.opened) == 8
    blocked = {s for s, _, _ in base.initial}
    # Cross-check the optimized lookup against direct, once-rotated dot products.
    x = np.unpackbits(bank.table.codes, axis=1).astype(np.float32) * 2 - 1
    x /= np.sqrt(x.shape[1])
    q = rotate(unit(unit(rows[0]) - bank.center), bank.table.signs)
    lead = bank._source_pos[base.opened[0][0]]
    expected = next(p for p in bank.rank(rows[0], k=40) if p.source_id not in blocked)
    assert traces["query"].opened[4][0] == expected.source_id
    for name, i in (("residual", lead), ("wrong", (lead + 20) % 40)):
        scores = x @ (q - (q @ x[i]) * x[i])
        ids = np.argsort(-scores, kind="stable")
        expected = next(bank.pointers[j] for j in ids if bank.pointers[j].source_id not in blocked)
        assert traces[name].opened[4][0] == expected.source_id
    for name, t in traces.items():
        if name == "base":
            continue
        assert t.prefix_count == 1
        assert t.opened[:4] == base.opened[:4] and t.opened[4][0] not in blocked
        assert t.opened[5:] == base.opened[4:7]
    short = compare(bank, search, session.plan("Lake canal", max_calls=1), rows[0], paths)
    assert all(t.replacement is None for t in short.values())
