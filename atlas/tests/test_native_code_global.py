import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from atlas.benchmarks import native_code_global as global_code
from atlas.benchmarks.native_facet_capture import TokenViews


def test_grouping_respects_limits_and_retains_singletons():
    files = [b"orange tiger", b"orange tiger", b"orange tiger", b"silver fox"]
    assert list(global_code.groups(files, [1450, 1450, 1800, 500])) == [(0, 1), (2,), (3,)]


def test_scatter_global_positions_and_identical_singleton(monkeypatch):
    rows = torch.eye(3, 4096)
    views = TokenViews(*[(rows[:1], rows[1:2]) for _ in range(4)])
    monkeypatch.setattr(global_code, "checked_capture", lambda *a, **kw: (views, (0.,)*4))
    monkeypatch.setattr(global_code, "checked_independent", lambda *a, **kw: (None, [rows[2:].numpy()]))
    scores = {arm: np.full((1, 3), np.nan) for arm in (*TokenViews._fields, "joint", "separate")}
    facets = {arm: [np.full((3, 1), np.nan)] for arm in ("joint", "separate")}
    for indices in ([2, 0], [1]):
        records = ((1,),)*len(indices)
        offsets = ((0,),)*len(indices)
        batch = (indices, records, offsets, records)
        global_code._score_batch(None, batch, None, [rows[0:1]], scores, facets=facets)
    for tables in facets.values():
        np.testing.assert_allclose(tables[0], [[0.], [0.], [1.]])
    for table in scores.values():
        np.testing.assert_allclose(table, [[0., 0., 1.]])
    scores["joint"][0, 0] = np.nan
    with pytest.raises(ValueError, match="incomplete"):
        global_code.evaluate(({}, range(3), (), ()), {"joint": np.tile(scores["joint"], (17, 1))})


def test_global_control():
    path = Path(__file__).resolve().parents[1]/"benchmarks"/"native_code_global_control.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for mode in ("both", "forward", "reverse"):
        arm = [r for r in rows if r["mode"] == mode]
        assert tuple(r["task"] for r in arm) == global_code.tasks()
        assert sum(int(r["grouped"]) for r in arm) == 11
        assert all(int(r["calls"]) <= 2 and int(r["bytes"]) <= 2048 for r in arm)
        assert sum(int(r["matched"]) for r in arm) == (0 if mode == "reverse" else 2)
