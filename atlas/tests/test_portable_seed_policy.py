import csv
from pathlib import Path

import pytest

from atlas.benchmarks.portable_pointers import Pointers
from atlas.benchmarks.portable_seed_policy import policies, select, votes


class Table:
    count = 9
    extend = Pointers.extend

    def neighbors(self, i):
        return iter({0: [8], 1: [7], 2: [4], 3: [5]}.get(i, []))


def test_adaptive_pair_preserves_external_candidates():
    order = [4, 5, 2, 3, 0, 1, 6, 7]
    plan = list(range(6))
    sizes = [1]*9
    table = Table()
    plans, options = policies(order, plan, sizes, table)
    assert len(options) == 12
    assert plans["base"] == [0, 1, 2, 3, 8, 7]
    assert select(order, plan, sizes, table) == plans["protected"] == [0, 1, 2, 3, 8, 4]
    assert select(order, plan, sizes, table, preserve=False) == plans["fused"] == plan
    assert votes(order, table)[8] == 1/5
    assert select(order, plan[:3], sizes, table) == plan[:3]
    with pytest.raises(ValueError):
        select(order + [0], plan, sizes, table)
    with pytest.raises(ValueError):
        select(order[1:], plan, sizes, table)


def test_seed_replay_spends_within_original_plan():
    root = Path(__file__).resolve().parents[1]/"benchmarks"
    with (root/"portable_seed_policy.csv").open() as new, (root/"portable_neighbors.csv").open() as old:
        for r, p in zip(csv.DictReader(new), csv.DictReader(old), strict=True):
            assert (r["panel"], r["ordinal"]) == (p["panel"], p["ordinal"])
            assert r["switch"] == p["raw_seed_switch"]
            for k in ("full", "calls", "bytes", "new_hits"):
                assert r["base8_"+k] == p["raw8_"+k]
            for name in ("dense", "prefix", "flow", "fused", "reversed", "protected", "protected_dense"):
                assert 0 <= int(r[name+"_pair"]) < 12
                assert int(r[name+"8_full"]) <= int(r["switch"])
                for k in ("calls", "bytes"):
                    assert int(r[name+"8_"+k]) <= int(r["base8_"+k])
                for k in ("full", "calls", "bytes", "new_hits"):
                    assert r[name+"4_"+k] == r["base4_"+k]
                if name.startswith("protected"):
                    assert int(r[name+"8_new_hits"]) >= int(r["base8_new_hits"])
