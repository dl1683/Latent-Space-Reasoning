import csv
from pathlib import Path

import numpy as np

from atlas.benchmarks.portable_search_value import plans


def test_search_comparison_uses_actual_control_cost():
    class Directory:
        def plan(self, ranking, sizes, **caps):
            if not caps:
                assert list(ranking) == list(range(128))
                return [0, 1]
            assert caps == dict(limit=2, max_bytes=9)
            return [2]

        def rerank(self, query, gather, lexical, *, policy):
            ids = lexical[:128] if policy == "plain" else lexical[1:129]
            gather(ids)
            return ids[::-1]

        def route(self, query, gather, *, search):
            assert tuple(search) in ((), (0, 1))
            ids = np.arange(128)
            gather(ids[:96])
            gather(ids[96:])
            return ids

    arms = dict(plans(Directory(), lambda ids: ids, [4, 5]+[1]*128, None,
                      np.arange(130), np.arange(2)))
    assert arms == dict(search=[0, 1], rerank=[2], expand=[2], index=[2], hybrid=[2])


def test_all_search_value_receipts_match_caps():
    folder = Path(__file__).resolve().parents[1]/"benchmarks"

    def load(name):
        with (folder/name).open() as f:
            return list(csv.DictReader(f))

    rows = load("portable_search_value.csv")
    assert len(rows) == 720
    for r, ref in zip(rows, load("portable_prefix.csv"), strict=True):
        for key in ("panel", "ordinal", "changed_target"):
            assert r[key] == ref[key]
        for arm in ("search", "rerank", "expand", "index", "hybrid"):
            first = int(r[arm+"_first"])
            assert 0 <= first <= int(r[arm+"_calls"]) <= int(r["search_calls"]) <= 8
            assert 0 <= int(r[arm+"_bytes"]) <= int(r["search_bytes"]) <= 4096
            if first:
                assert first >= int(ref["required"]) and r["changed_target"] == "0"
