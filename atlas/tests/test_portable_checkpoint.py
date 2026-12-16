import csv
from pathlib import Path

import pytest

from atlas.benchmarks.portable_checkpoint import expected_losses


def test_matching_preserves_panel_and_call_count():
    rows = [dict(panel=p, full_calls=n, full_hit=1, four_hit=hit, gap_calls=stop)
            for p, n, hit, stop in (("a", 8, 0, 8), ("a", 8, 1, 4),
                                    ("a", 7, 0, 4), ("b", 8, 1, 4))]
    assert expected_losses(rows, "gap") == pytest.approx(1.5)


def test_stop_decisions_match_verified_prefixes():
    def load(name):
        with (Path(__file__).resolve().parents[1]/"benchmarks"/name).open() as f:
            return list(csv.DictReader(f))

    rows = load("portable_checkpoint.csv")
    assert len(rows) == 720
    for r, old in zip(rows, load("portable_prefix.csv"), strict=True):
        for key in ("panel", "ordinal", "changed_target"):
            assert r[key] == old[key]
        for key in ("calls", "bytes"):
            assert r["full_"+key] == old["links_promote_"+key]
        assert int(r["four_calls"]) == min(4, int(r["full_calls"]))
        assert int(r["four_bytes"]) <= int(r["full_bytes"])
        first = int(old["links_promote_first"])
        for arm in ("four", "full", "links", "gap", "both", "pair", "strict"):
            calls = int(r[arm+"_calls"])
            assert int(r[arm+"_hit"]) == (0 < first <= calls)
            assert (str(calls), r[arm+"_bytes"]) in {
                (r[a+"_calls"], r[a+"_bytes"]) for a in ("four", "full")}
        assert int(r["both_calls"]) == max(int(r[a+"_calls"]) for a in ("gap", "links"))
        assert int(r["strict_calls"]) == max(int(r[a+"_calls"]) for a in ("pair", "both"))
