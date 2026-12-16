import csv
from pathlib import Path

import pytest

from atlas.benchmarks.native_plan_common import compare, grade
from atlas.benchmarks.native_plan_schedule import Schedule


def test_exclude_donors_and_reverse_assignments_on_identical_seconds():
    sub = Schedule((), ((0, 2), (0, 3), (1, 3), (1, 2)), (0, 1), ((2, 3), (3, 2)))
    scores = {0: {2: 1., 3: 0.}, 1: {3: 1., 2: 0.}}
    pairs = compare(sub, scores)
    assert pairs[0].left_order == (2, 3)
    assert pairs[0].right_order == (3, 2)
    # Either first succeeds with 2. Reversing the comparison always cancels.
    shared = grade(sub, pairs, {2})
    assert shared["informative"] == 2
    assert shared["own_only"] == shared["swap_only"] == 1
    assert shared["contrast_possible"] == 0
    distinct = grade(sub, pairs, {0, 2})
    assert distinct["own_only"] == distinct["contrast_possible"] == 1
    assert distinct["swap_only"] == 0
    scores[1][2] = 1.
    assert grade(sub, compare(sub, scores), {2})["changed_order"] == 0
    scores[1][2] = float("nan")
    with pytest.raises(ValueError):
        compare(sub, scores)


def test_ignore_ineligible_pairs_and_never_rank_other_first():
    sub = Schedule((), (), (0, 1, 4), ((1, 2, 3), (0, 3, 2), (2,)))
    scores = {0: {1: 10, 2: 2, 3: 1}, 1: {0: 10, 3: 1, 2: 2}, 4: {2: 5}}
    pair, = compare(sub, scores)
    assert pair.left_order == pair.right_order == (2, 3)
    del scores[0][1]
    with pytest.raises(ValueError):
        compare(sub, scores)


def test_fixed_first_and_reverse_reported_separately():
    sub = Schedule((), ((0, 2), (0, 3), (1, 3), (1, 2)), (0, 1), ((2, 3), (3, 2)))
    scores = {0: {2: 1., 3: 0.}, 1: {3: 1., 2: 0.}}
    row = grade(sub, compare(sub, scores), {0, 2}, selected=0)
    assert row["selected"] == 1
    assert row["selected_own"] == 1 and row["selected_swap"] == 0
    reverse = grade(sub, compare(sub, scores), {1, 3}, selected=1)
    assert reverse["selected_own"] == 1 and reverse["selected_swap"] == 0


def test_question_level_bounds_and_schedule_alignment():
    root = Path(__file__).resolve().parents[1]/"benchmarks"
    with (root/"native_plan_common.csv").open() as f, (root/"native_plan_schedule.csv").open() as g:
        rows = list(zip(csv.DictReader(f), csv.DictReader(g), strict=True))
    assert len(rows) == len({(r["panel"], r["ordinal"]) for r, _ in rows}) == 560
    for row, schedule in rows:
        assert all(row[k] == schedule[k] for k in ("panel", "ordinal"))
        assert row["states"] == schedule["k8_states"]
        r = {k: int(v) for k, v in row.items() if k != "panel"}
        assert r["possible"] == r["states"]*(r["states"]-1)//2
        assert 0 <= r["changed_top"] <= r["changed_order"] <= r["eligible"] <= r["possible"]
        assert 0 <= r["target_present"] <= r["eligible"]
        assert 0 <= r["contrast_possible"] <= r["informative"] <= 2*r["eligible"]
        assert r["own_only"]+r["swap_only"] <= r["informative"]
        assert abs(r["own_only"]-r["swap_only"]) <= 2*r["contrast_possible"]
        assert r["selected"] <= 2*r["eligible"]
        assert r["selected_own"] <= r["selected"] and r["selected_swap"] <= r["selected"]
