import csv
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas.benchmarks.portable_prefix import _dense, _score
from atlas.benchmarks.portable_directory import Directory


def test_promotion_stays_within_planned_sources():
    class Example:
        def plan(self, ranking, sizes, *, limit, max_bytes):
            return [3, 4, 2, 1][:limit]

    for limit in range(5):
        plan = Directory.promote_second(Example(), [3, 0, 1, 2, 4], [1]*5, limit=limit)
        assert plan == [[], [3], [3, 4], [3, 2, 4], [3, 1, 4, 2]][limit]


def test_completion_keeps_charging_and_checks_later_reads(tmp_path):
    paths = {i: tmp_path/str(i) for i in range(4)}
    sizes = [3000, 1500, 500, 400]
    pointers = []
    for i, size in enumerate(sizes):
        body = b"x"*size
        paths[i].write_bytes(body)
        pointers.append(SimpleNamespace(sha256=sha256(body).hexdigest()))
    plan = _dense(range(4), sizes)
    assert plan == [0, 2, 3]
    args = plan, sizes, pointers, paths, {0, 2}
    assert _score(*args, False) == (2, 3500, 3, 3900)
    assert _score(*args, True) == (0, 0, 3, 3900)
    paths[3].write_bytes(b"wrong")
    with pytest.raises(RuntimeError, match="unverified"):
        _score(*args, False)


def test_prefix_receipts_match_previous_block_replay():
    folder = Path(__file__).resolve().parents[1]/"benchmarks"

    def read(file):
        with (folder/file).open() as f:
            return list(csv.DictReader(f))

    rows = read("portable_prefix.csv")
    assert len(rows) == 720
    assert sum(int(r["changed_target"]) for r in rows) == 2
    for r, old in zip(rows, read("portable_residual.csv"), strict=True):
        for key in ("panel", "ordinal", "changed_target"):
            assert r[key] == old[key]
        for policy in ("links", "plain"):
            for order in (("dense", "plan", "promote") if policy == "links" else ("dense", "plan")):
                arm = policy+"_"+order+"_"
                first, cost, calls, total = (int(r[arm+k]) for k in ("first", "first_bytes", "calls", "bytes"))
                assert 0 <= first <= calls <= 8
                assert 0 <= cost <= total <= 4096
                assert bool(first) == bool(cost)
                if first:
                    assert first >= int(r["required"])
                    assert r[policy+"_pool"] == "1" and r["changed_target"] == "0"
        assert r["links_pool"] == old["fixed_block_pool"]
        assert bool(int(r["links_promote_first"])) == bool(int(r["links_plan_first"]))
        assert bool(int(r["links_plan_first"])) == bool(int(old["fixed_block_full"]))
        for key in ("calls", "bytes"):
            assert r["links_plan_"+key] == old["fixed_block_"+key]
            assert r["links_promote_"+key] == r["links_plan_"+key]
