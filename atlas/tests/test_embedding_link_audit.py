from typing import NamedTuple

import pytest

from atlas.benchmarks.embedding_link_audit import _ceilings


class Span(NamedTuple):
    source_id: str
    end: int


def test_budget_and_lead_limits_are_distinct():
    whole = {n: Span(n, 100) for n in "abc"}
    sizes = dict.fromkeys(whole, 100)

    def grade(lead, gold={"a", "b"}, changed=frozenset(), budget=200):
        return _ceilings(whole, sizes, gold, changed, lead, (whole["b"],), (), budget)

    assert grade(whole["a"])["pool3"] == 1
    assert grade(whole["a"], budget=199)["possible"] == 0
    assert grade(whole["a"], changed={"b"})["possible"] == 0
    assert grade(whole["a"], gold=set("abc"))["possible"] == 0
    for lead in (Span("a", 50), whole["c"]):
        row = grade(lead)
        assert row["possible"] == 1
        assert row["lead"] == row["pool32"] == 0
    with pytest.raises(ValueError):
        grade(whole["a"], gold={"a"})


def test_pool_counts_only_full_spans_in_the_allowed_prefix():
    a, b = Span("a", 50), Span("b", 50)
    links = (Span("b", 10), Span("c", 20), Span("d", 25), b)
    row = _ceilings({"a": a, "b": b}, {"a": 50, "b": 50}, {"a", "b"}, set(), a, (), links, 100)
    assert row["pool3"] == 0
    assert row["pool8"] == row["pool32"] == 1
