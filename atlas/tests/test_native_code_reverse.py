import csv
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from atlas.benchmarks.native_code_reverse import banks, follow, symbols
from atlas.benchmarks.verified_opens import OpenLedger


def test_verified_definition_can_find_an_external_caller(tmp_path):
    texts = [b"def apple(): pear()", b"def pear(): pass", b"apple()"]
    paths = {str(i): tmp_path/str(i) for i in range(3)}
    pointers = []
    for i, text in enumerate(texts):
        paths[str(i)].write_bytes(text)
        pointers.append(SimpleNamespace(source_id=str(i), byte_start=0, byte_end=len(text),
                                        sha256=sha256(text).hexdigest()))
    index = list(map(symbols, texts))

    def run(mode):
        return follow(0, pointers, index, range(3), OpenLedger(paths, 2, 2048), mode=mode)

    assert run("forward")[1][0] == "1"
    assert run("reverse")[1][0] == "2"
    paths["0"].write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="unverified"):
        run("reverse")


def test_paired_leads_and_replay_receipts():
    def load(name):
        with (Path(__file__).resolve().parents[1]/"benchmarks"/name).open() as f:
            return list(csv.DictReader(f))

    leads = load("native_code_leads.csv")
    assert [(int(r["bank"]), r["task"]) for r in leads] == [
        (i, k) for i, pair in enumerate(banks(), 1) for k in pair]
    for i, r in enumerate(leads):
        for arm in ("joint", "separate"):
            assert r["swapped_"+arm] == leads[i ^ 1][arm]
    rows = load("native_code_reverse.csv")
    assert len(rows) == 43
    for row, ref in zip(rows, load("native_code_measurements.csv"), strict=True):
        assert (row["bank"], row["task"]) == (ref["bank"], ref["task"])
        for arm in ("joint", "separate", "swapped_joint", "swapped_separate", "test", "global"):
            for mode in ("forward", "reverse", "both"):
                name = arm+"_"+mode
                assert 0 < int(row[name+"_bytes"]) <= 2048
                assert 0 <= int(row[name]) <= int(row[arm+"_endpoint"]) <= 1
