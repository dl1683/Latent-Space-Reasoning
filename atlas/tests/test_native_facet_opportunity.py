from itertools import combinations
from random import Random

import pytest

from atlas.benchmarks.adaptive_discovery import Trace
from atlas.benchmarks.native_facet_opportunity import opportunity, sentence_opportunity


def test_partial_reach_with_split_sentences_and_no_complete_set():
    a, b, c, d = [(s, 0, 4) for s in "abcd"]
    extra = ("a", 4, 8)
    labels = {"a": [(0, 2), (2, 6)], "c": [(0, 2), (2, 4)], "d": [(0, 4)]}
    active = (a, b, c, d, extra)
    trace = Trace((a, b, d), None, 0, (a, b, d), 4, 16)
    r = sentence_opportunity(labels, active, trace)
    assert r["sentences"] == 5 and r["observed"] == 2
    assert r["one_sentences"] == r["free_sentences"] == 4
    assert r["one_improvable"] == 1 and r["free"] == 0
    trace = Trace((a, b, c), None, 0, (a, b, c), 3, 12)
    r = sentence_opportunity(labels, active, trace)
    assert r["observed"] == r["one_sentences"] == 3
    assert r["sentence_risk"] and not r["one_improvable"]


def test_one_promotion_against_exhaustive_suffixes():
    rng = Random(541)
    for _ in range(160):
        active = [(str(i), 0, rng.randrange(1, 7)) for i in range(7)]
        plan = rng.sample(active, rng.randrange(1, 8))
        calls, budget = rng.randrange(2, 5), rng.randrange(3, 14)
        gold = rng.sample(active, rng.randrange(1, 4))
        labels = {s: [(a, b)] for s, a, b in gold}

        def run(order):
            out = []
            for p in order:
                if (len(out) < calls and p not in out and
                        sum(x[2] for x in out) + p[2] <= budget):
                    out.append(p)
            return tuple(out)

        reads = run(plan)
        trace = Trace(tuple(plan), None, 0, reads, calls, budget)
        for prefix in (0, 1, 2):
            fixed = reads[:prefix]
            options = [reads]
            free = [reads]
            if len(fixed) == prefix:
                options.extend(run((*fixed, p, *plan)) for p in active)
                for n in range(1, calls - prefix + 1):
                    free.extend(run((*fixed, *suffix)) for suffix in combinations(active, n))
            got = opportunity(labels, active, trace, prefix=prefix)
            assert got["one"] == any(set(gold) <= set(x) for x in options)
            assert got["free"] == any(set(gold) <= set(x) for x in free)
            assert got["at_risk"] == (set(gold) <= set(reads) and
                                     any(not set(gold) <= set(x) for x in options))


def test_split_support_requires_two_spans_and_valid_baseline():
    a, b, c, d = ("x", 0, 4), ("x", 4, 8), ("c", 0, 4), ("d", 0, 4)
    label = {"x": [(3, 6)]}
    active = (a, b, c, d)
    trace = Trace((a, c, d), None, 0, (a, c), 2, 8)
    result = opportunity(label, active, trace, prefix=1)
    assert result["can_insert"] == result["one"] == 1
    assert not result["can_reorder"]
    with pytest.raises(ValueError, match="baseline"):
        opportunity(label, active, Trace((a, c), None, 0, (c, a), 2, 8))
    with pytest.raises(ValueError, match="disjoint"):
        opportunity(label, (*active, ("x", 2, 7)), trace, prefix=1)
