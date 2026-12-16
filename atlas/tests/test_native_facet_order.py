import csv
from pathlib import Path

import pytest

from atlas.benchmarks.native_facet_order import compare, summarize


def test_third_read_position_and_recovery_are_separate():
    active = [(str(i), 0, 10) for i in range(5)]
    prefix = active[1:3]
    row = {name: prefix + [active[0], active[4]] for name in (
        "linked", "joint", "separate", "joint_forward", "joint_reverse",
        "separate_forward", "separate_reverse")}
    row["joint_reverse"] = prefix + [active[4], active[0]]
    result = compare(active, row, {"4": [(0, 10)]}, 4)
    report = summarize([dict(bank=1, cap=4, **result)], 4)
    assert report["joint"]["displacement"] == 1
    assert report["joint"]["changed_third"] == 1
    assert report["joint"]["changed_full"] == 0
    assert report["separate"]["same"] == 1
    with pytest.raises(ValueError, match="canonical"):
        compare(active[::-1], row, {}, 4)
    row["joint_forward"] = active[:4]
    with pytest.raises(ValueError, match="prefix"):
        compare(active, row, {}, 4)


def test_published_order_rows_match_independent_bank_totals():
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    with (root / "native_facet_order.csv").open() as stream:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(stream)]
    assert len(rows) == 64
    with (root / "native_facet_measurements.csv").open() as stream:
        for bank in csv.DictReader(stream):
            pair = [r for r in rows if r["cap"] == int(bank["calls"]) and r["bank"] == int(bank["bank"])]
            assert sorted(r["question"] for r in pair) == [0, 1]
            for arm, old in (("joint", "joint"), ("separate", "isolated"), ("linked", "linked")):
                for field in ("sentences", "full"):
                    assert sum(r[arm+"_"+field] for r in pair) == int(bank[old+"_"+field])
    report = summarize(rows, 4)
    assert report["eligible"] == report["separate"]["same"] == 31
    assert report["joint"]["earlier"] == 21 and report["joint"]["later"] == 2
    assert report["joint"]["changed_full"] == 1
