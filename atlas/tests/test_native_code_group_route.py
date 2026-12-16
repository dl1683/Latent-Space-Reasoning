import csv
from pathlib import Path

import pytest

from atlas.benchmarks.native_code_group_route import route


def test_complementary_files_beat_strong_single_span():
    table = [[1., 0.], [0., 1.], [.8, .8]]
    owners, groups, order = [0, 1, 2], [(0, 1), (2,)], [2, 1, 0]
    assert route(table, owners, groups, order) == (1, [0, 1], 1.)
    assert route(table, owners, groups, order, features=[{1}, {2}, {3}]) == (2, [2], 0.)
    with pytest.raises(ValueError, match="partition"):
        route(table, owners, [(0, 1), (1, 2)], order)
    with pytest.raises(ValueError, match="misaligned"):
        route([[float("nan")]], [0], [(0,)], [0])


def test_group_read_costs_and_endpoint_grading():
    path = Path(__file__).resolve().parents[1]/"benchmarks"/"native_code_group_route.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len({(r["task"], r["query"], r["arm"]) for r in rows}) == len(rows) == 17*3*8
    for r in rows:
        assert 0 < int(r["calls"]) <= 2 and 0 < int(r["bytes"]) <= 2048
        assert 0 <= int(r["matched"]) <= int(r["endpoint"]) <= int(r["files_hit"]) <= 2
        if r["arm"].startswith("single"):
            assert int(r["files_hit"]) <= 1 and r["extra"] == "0"
