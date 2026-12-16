import csv
from pathlib import Path

import pytest

from atlas.benchmarks.native_code_pair_route import rank_pairs, symbol_edges


def test_ordered_pairs_ambiguity_and_cost():
    edges = symbol_edges([b"check()", b"def check():", b"def check():"], [0, 1, 2])
    assert edges == [(0, 1), (0, 2)]
    scores = [[1, 0], [1, 0], [0, .5]]
    assert rank_pairs(scores, edges, [4, 3, 4], budget=8) == [(0, 2), (0, 1)]
    assert rank_pairs(scores, edges, [4, 3, 4], budget=8, policy="sum")[0] == (0, 1)
    assert rank_pairs(scores, edges, [4, 3, 4], budget=7) == [(0, 1)]
    assert rank_pairs(scores, edges, [4, 3, 4], budget=6) == []
    with pytest.raises(ValueError, match="invalid edge"):
        rank_pairs(scores, [(0, -1)], [4, 3, 4], budget=8)


def test_context_can_move_first_read():
    scores = [[1, 0], [.9, 0], [0, 0], [0, 1]]
    edges = [(0, 1), (0, 2)]
    assert rank_pairs(scores, edges, [1]*4, budget=2, policy="context",
                      owners=[0, 1, 2, 2])[0] == (0, 2)


def test_pair_rank_is_separate_from_verified_hit():
    path = Path(__file__).resolve().parents[1]/"benchmarks"/"native_code_pair_route.csv"
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len({(r["task"], r["query"], r["policy"]) for r in rows}) == len(rows) == 255
    for r in rows:
        assert 0 < int(r["rank"]) <= int(r["affordable"]) == 635
        assert int(r["matched"]) == (int(r["rank"]) == 1)
        assert int(r["matched"]) <= min(int(r["caller"]), int(r["definition"]))
        assert int(r["calls"]) == 2 and 0 < int(r["bytes"]) <= 2048
