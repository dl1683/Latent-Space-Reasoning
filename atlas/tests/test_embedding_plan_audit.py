from itertools import combinations
from random import Random

import pytest

from atlas.benchmarks.embedding_plan_audit import diagnose, _fits


def test_partition_and_receipt_alignment():
    gold = {"a": [(1, 3)], "b": [(0, 2)]}
    hit = [("a", 0, 3), ("b", 0, 2)]
    plans = [hit, hit[:1], [hit[0], ("b", 0, 1)],
             [("x", 0, 1), *hit], [("a", 0, 4), hit[1]], [("c", 0, 1)]]
    reads = [{"a": [(0, 3)], "b": [(0, 2)]}, {"a": [(0, 3)]},
             {"a": [(0, 3)], "b": [(0, 1)]}, {"x": [(0, 1)], "a": [(0, 3)]},
             {"a": [(0, 4)]}, {"c": [(0, 1)]}]
    assert diagnose([gold] * 5 + [{"c": [(0, 1)]}], plans, reads, {"c"},
                    calls=2, budget=5) == dict(complete=1, missing_source=1, missing_span=1,
                                               selection=1, budget=1, changed=1)
    with pytest.raises(ValueError, match="disagree"):
        diagnose([gold], [hit], [{}], set())


def test_exact_cost_against_exhaustive_subsets():
    rng = Random(83)
    target = {"a": [(1, 3), (2, 4), (6, 7)], "b": [(1, 2)]}
    needed = {(s, i) for s, v in target.items() for a, b in v for i in range(a, b)}
    for _ in range(200):
        spans = {s: [tuple(sorted(rng.sample(range(9), 2))) for _ in range(4)] for s in target}
        calls, budget = rng.randint(1, 5), rng.randint(4, 15)
        pool = [(s, a, b) for s, v in spans.items() for a, b in v]
        possible = any(sum(b - a for s, a, b in subset) <= budget and
                       needed <= {(s, i) for s, a, b in subset for i in range(a, b)}
                       for n in range(1, calls + 1) for subset in combinations(pool, n))
        assert _fits(target, spans, calls, budget) == possible
