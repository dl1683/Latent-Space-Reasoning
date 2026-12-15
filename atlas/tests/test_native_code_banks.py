from pathlib import Path

import numpy as np
import pytest

from atlas.benchmarks.native_code_banks import banks, feasible, grade, replay, targets
from atlas.benchmarks.native_facet_pilot import REVISION
from atlas.benchmarks.native_code_joint import alternatives, candidates, lead


def test_contextual_ranking_changes_only_first_choice_and_swaps_only_scores():
    texts = (b"def test_words():", b"def helper():", b"def test_numbers():")
    queries = ("words", "numbers")
    a, b = np.array([[0.], [1.], [.5]]), np.array([[.8], [.6], [0.]])
    first, second = alternatives(texts, queries, [dict(joint=a), dict(joint=b)])
    assert first["joint"] == (2, 0, 1)
    assert first["all_joint"] == (1, 0, 2)
    assert first["swapped_joint"] == (0, 2, 1)
    assert second["swapped_all_joint"] == (1, 2, 0)
    with pytest.raises(ValueError, match="score table"):
        alternatives(texts, queries, [dict(joint=a[:2]), dict(joint=b)])


def test_code_driver_reuses_one_bank_and_fails_on_drift(monkeypatch):
    import torch
    from atlas.benchmarks import native_code_joint as joint
    from atlas.benchmarks.native_facet_capture import TokenViews

    path = (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-VL-Embedding-8B"
            / "snapshots" / REVISION)
    if not (path / "tokenizer.json").exists():
        pytest.skip("requires pinned tokenizer")
    tok = pytest.importorskip("transformers").AutoTokenizer.from_pretrained(path, local_files_only=True)
    data, names, tokens = next(banks(tok))
    calls = []
    drift = False

    def capture(language, records, offsets, *, before, max_tokens, tolerance):
        assert sum(map(len, records)) == tokens <= max_tokens == 2900 and tolerance == .05
        for _ in range(4):
            before()
        rows = tuple(torch.ones((len(p), 4096)) for p in offsets)
        return TokenViews((2*rows[0], *rows[1:]) if drift else rows, rows, rows, rows), (0.,)*4

    def independent(language, questions, is_query, *, before):
        assert is_query and len(questions) == 2
        for _ in questions:
            before()
        return None, [np.ones((len(pos), 4096), np.float32) for _, pos in questions]

    monkeypatch.setattr(joint, "checked_language", lambda *args: None)
    monkeypatch.setattr(joint, "checked_capture", capture)
    monkeypatch.setattr(joint, "checked_independent", independent)
    args = (data, names, tokens, tok, None)
    traces, stats = joint.run(*args, before=lambda: calls.append(1))
    assert len(calls) == stats["forwards"] == 6
    for name in names:
        assert traces[name]["joint", 2, True] == traces[name]["separate", 2, True]
    calls.clear()
    drift = True
    with pytest.raises(RuntimeError, match="audit failed"):
        joint.run(*args, before=lambda: calls.append(1))
    assert len(calls) == 4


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
    reachable = []

    def choices(texts, queries):
        from atlas.benchmarks.native_code_banks import test_names
        return [{str(i): lead(test_names(texts, q), i) for i in candidates(texts)} for q in queries]

    for data, names, tokens in selected:
        assert len(data) == 4 and tokens <= 2900
        traces = replay(data, names, extra=choices)
        for name in names:
            edges = targets(data, name)
            if not edges:
                unsupported.append(name)
                continue
            rows = traces[name]
            reachable.append(any(grade(v, edges)[2] for (key, cap, follow), v in rows.items()
                                 if key.isdigit() and cap == 2 and follow))
            for (_, cap, _), trace in rows.items():
                assert len(trace) <= cap and sum(b-a for _, a, b in trace) <= 2048
            totals.append([grade(rows[method, 4, True], edges)[2]
                           for method in ("bm25", "test", "swapped")])
    assert sorted(unsupported) == ["embedding_region_reads"]*2 + ["native_facet_pilot"]
    assert len(totals) == 43 and list(map(sum, zip(*totals))) == [1, 23, 8]
    assert sum(reachable) == 31
