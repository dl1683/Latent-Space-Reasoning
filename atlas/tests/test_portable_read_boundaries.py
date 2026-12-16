import csv
from pathlib import Path

import pytest

from atlas.benchmarks.portable_read_boundaries import _needed, _read
from atlas.chunk import chunk_bytes


def test_verified_prefixes_and_split_sentence(tmp_path):
    data = {"a": b"x"*1100, **{str(i): b"y"*10 for i in range(7)}}
    paths = {k: tmp_path/k for k in data}
    for key, body in data.items():
        paths[key].write_bytes(body)
    groups = [chunk_bytes(k, raw, max_bytes=1024) for k, raw in data.items()]
    label = {"a": [(1000, 1050)], "2": [(0, 1)]}
    assert _needed(groups, label) == 5
    assert _needed(groups, {"missing": [(0, 1)]}) == -1
    early, full, calls, spent = _read(paths, groups)
    assert calls == 8 and spent == 1160 and "2" not in early
    assert full["a"] == 1100 and "6" not in full
    early, full, calls, spent = _read(paths, groups, breadth=True)
    assert calls == 8 and spent == 1094 and "2" in early
    assert full["a"] == 1024 and "6" in full
    paths["a"].write_bytes(data["a"][:-1] + b"Z")
    with pytest.raises(RuntimeError, match="unverified"):
        _read(paths, groups)


def test_published_prefix_costs_and_whole_plan_parity():
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    with (root/"portable_read_boundaries.csv").open() as new, (root/"portable_pointer_prose.csv").open() as old:
        for row, prior in zip(csv.DictReader(new), csv.DictReader(old), strict=True):
            for k in ("panel", "ordinal"):
                assert row[k] == prior[k]
            for k, before in (("bytes", "bytes"), ("calls", "calls"), ("sources", "full")):
                assert row["whole_"+k] == prior["matched8_"+before]
            for arm in ("whole", "old", "serial"):
                for n, suffix in ((4, "_early"), (8, "_evidence")):
                    assert int(row[arm+suffix]) == int(0 < int(row[arm+"_needed"]) <= n)
