from pathlib import Path

import pytest

from atlas.benchmarks.native_code_banks import banks, feasible, grade, replay, targets
from atlas.benchmarks.native_facet_pilot import REVISION


def test_match_requires_same_dependency_and_complete_utf8_intervals():
    data = {"atlas/tests/test_unit.py": (
        "from atlas.benchmarks.unit import left as l, right\n"
        "def test_work():\n    s='é'; l(); right()\n").encode(),
        "atlas/benchmarks/unit.py": b"def left(): pass\ndef right(): pass\n"}
    (a, b), (c, d) = targets(data, "unit")
    assert data[a[0]][a[1]:a[2]] == b"l("
    assert grade([a, d], [(a, b), (c, d)]) == (True, True, False)
    assert grade([a, (b[0], b[1], b[2]-1)], [(a, b)]) == (True, False, False)
    assert grade([a, b], [(a, b), (c, d)]) == (True, True, True)
    assert feasible(data, [(a, b)], 2)
    assert not feasible(data, [(a, b)], 1)


def test_pinned_whole_files_and_identifier_control():
    path = (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-VL-Embedding-8B"
            / "snapshots" / REVISION)
    if not (path / "tokenizer.json").exists():
        pytest.skip("requires pinned tokenizer")
    tok = pytest.importorskip("transformers").AutoTokenizer.from_pretrained(path, local_files_only=True)
    selected = list(banks(tok))
    assert len(selected) == 23 and sum(n for _, _, n in selected) == 59605
    totals = []
    unsupported = []
    for data, names, tokens in selected:
        assert len(data) == 4 and tokens <= 2900
        traces = replay(data, names)
        for name in names:
            edges = targets(data, name)
            if not edges:
                unsupported.append(name)
                continue
            rows = traces[name]
            for (_, cap, _), trace in rows.items():
                assert len(trace) <= cap and sum(b-a for _, a, b in trace) <= 2048
            totals.append([grade(rows[method, 4, True], edges)[2]
                           for method in ("bm25", "test", "swapped")])
    assert sorted(unsupported) == ["embedding_region_reads"]*2 + ["native_facet_pilot"]
    assert len(totals) == 43 and list(map(sum, zip(*totals))) == [1, 23, 8]
