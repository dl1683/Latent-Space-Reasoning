import csv
from collections import defaultdict
from pathlib import Path

import pytest

from atlas.benchmarks.native_code_packing import pack


def test_content_only_matching_keeps_files_and_respects_budget():
    files = [b"def amber(): pass", b"def blue(): pass", b"blue()", b"amber()"]
    costs = [1500, 1500, 1300, 1300]
    assert pack(files, costs, pairs=2, method="symbols") == [(0, 3), (1, 2)]
    assert pack(files, costs, pairs=1, method="combined", singletons=[0]) == [(0,), (1, 2), (3,)]
    with pytest.raises(ValueError, match="infeasible"):
        pack(files, costs, pairs=2, method="terms", cap=2700)
    with pytest.raises(ValueError, match="infeasible"):
        pack(files, costs, pairs=2, method="symbols", singletons=[3])


def test_global_layout_receipts():
    folder = Path(__file__).resolve().parents[1]/"benchmarks"
    layouts = defaultdict(list)
    with (folder/"native_code_packing.csv").open() as f:
        for row in csv.DictReader(f):
            layouts[row["method"]].append(row)
    assert len(layouts) == 9
    with (folder/"native_code_global_control.csv").open() as f:
        tasks = {r["task"] for r in csv.DictReader(f) if r["grouped"] == "1"}
    assert {r["task"] for r in layouts["greedy"] if r["task"]} == tasks
    fixed = {r["first"] for r in layouts["greedy"] if r["second"] == "-1"}
    for method, rows in layouts.items():
        assert len(rows) == 36
        assert sorted(int(r[k]) for r in rows for k in ("first", "second")
                      if r[k] != "-1") == list(range(70))
        assert sum(int(r["tokens"]) for r in rows) == 73494
        assert max(int(r["tokens"]) for r in rows) <= 2900
        if method.endswith("_fixed"):
            assert {r["first"] for r in rows if r["second"] == "-1"} == fixed
            assert sum(int(r["tokens"])*(1 if r["second"] == "-1" else 4) for r in rows) == 281301
