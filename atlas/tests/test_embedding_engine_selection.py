import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from atlas.benchmarks.embedding_engine_selection import _pack, replan, select


def test_packed_cost_and_rank_tradeoff_against_exhaustive():
    rng = np.random.default_rng(93)
    for _ in range(100):
        sizes = rng.integers(1, 20, size=8).tolist()
        weights = rng.random(8)
        calls, budget = int(rng.integers(0, 6)), int(rng.integers(0, 60))
        plans = (p for n in range(calls+1) for p in combinations(range(8), n)
                 if sum(sizes[i] for i in p) <= budget)
        best = max(sum(weights[i] for i in p) for p in plans)
        picked = _pack(range(8), weights, sizes, calls, budget)
        assert len(picked) == len(set(picked)) <= calls
        assert sum(sizes[i] for i in picked) <= budget
        assert sum(weights[i] for i in picked) == pytest.approx(best)


def test_secondary_does_not_enlarge_primary_or_repeat_reads():
    args = [1, 2, 3], [0, 3, 2], [2, 1, 1, 1]
    plans = select(*args, calls=2, budget=2, compare=True)
    assert plans["steep"] == select(*args, calls=2, budget=2)
    assert plans["weave"] == [1, 3]
    assert plans["packed"] == [3, 1]
    for order in plans.values():
        assert set(order) <= {1, 2, 3} and len(set(order)) == len(order) == 2
    with pytest.raises(ValueError):
        select([1, 1], [], [1, 2], calls=2, budget=2)


def test_fixed_pool_and_individual_caps():
    root = Path(__file__).resolve().parents[1]/"benchmarks"

    def load(name):
        with (root/f"embedding_engine_{name}.csv").open() as f:
            return list(csv.DictReader(f))

    rows = load("selection")
    assert len(rows) == 720
    for r, old in zip(rows, load("matched"), strict=True):
        for key in ("panel", "ordinal", "changed_target"):
            assert r[key] == old[key]
        for arm in ("weave", "fusion", "steep", "packed", "single"):
            assert r[arm+"_pool"] == old["hybrid_pool"]
            assert int(r[arm+"_full"]) <= int(r[arm+"_pool"]) <= 1-int(r["changed_target"])
            for cost in ("calls", "bytes"):
                assert int(r[arm+"_"+cost]) <= int(old["base_"+cost])


def test_replan_preserves_both_limits_including_empty_plan():
    args = [1, 2, 3, 4], [0, 4, 3], [10, 10, 10, 1, 19]
    assert replan(*args, []) == []
    assert replan(*args, [1, 2]) == [4, 3]
    assert replan(*args, [2]) == [1]
    for invalid in ([0], [2, 2]):
        with pytest.raises(ValueError, match="baseline"):
            replan(*args, invalid)


def test_common_caps_against_prior_verified_receipts():
    root = Path(__file__).resolve().parents[1]/"benchmarks"

    def load(name):
        with (root/f"embedding_engine_{name}.csv").open() as f:
            return list(csv.DictReader(f))

    actual = load("costs")
    assert len(actual) == 720
    for r, base, earlier in zip(actual, load("matched"), load("selection"), strict=True):
        for key in ("panel", "ordinal", "changed_target"):
            assert r[key] == base[key] == earlier[key]
        for field in ("calls", "bytes", "pool", "full"):
            assert r["nominal_"+field] == earlier["steep_"+field]
        for arm in ("count", "bytes", "strict", "membership", "primary"):
            assert r[arm+"_pool"] == base["hybrid_pool"]
            assert int(r[arm+"_full"]) <= int(r[arm+"_pool"])
            for cost in ("calls", "bytes"):
                cap = "base" if (arm, cost) in (("count", "bytes"), ("bytes", "calls")) else "hybrid"
                assert int(r[arm+"_"+cost]) <= int(base[cap+"_"+cost])
