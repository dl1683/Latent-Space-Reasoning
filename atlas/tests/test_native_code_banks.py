from pathlib import Path

import numpy as np
import pytest

from atlas.benchmarks.native_code_banks import banks, feasible, grade, paired_report, replay, targets
from atlas.benchmarks.native_facet_pilot import REVISION
from atlas.benchmarks.native_code_joint import alternatives, candidates, file_records, lead, span_views


def test_file_control_preserves_all_tokens_and_orders_and_changes_only_cross_file_visibility():
    from hashlib import sha256
    import torch
    from atlas.benchmarks.native_facet_capture import capture
    from atlas.benchmarks.native_facet_reads import boundary_drift

    files = [b"abcd", b"efgh"]
    a, b = sorted(files, key=lambda x: sha256(x).digest())
    texts = [a[:1], a[1:], b[:2], b[2:]]
    records = [(1, 2), (3, 4, 5), (6, 7, 8), (9, 10)]
    offsets = [(1,), (0, 2), (1,), (0,)]
    ids, pos, splits = file_records(files, texts, records, offsets)
    assert ids == ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10))
    assert pos == ((1, 2, 4), (1, 3))
    calls = []

    def probe(input_ids, attention_mask):
        calls.append((input_ids[0].tolist(), attention_mask[0, 0].clone()))
        return input_ids.float().unsqueeze(-1)

    views = capture(ids, pos, probe, before=lambda: None, max_tokens=10)
    assert boundary_drift(views) == (0., 0.)
    for i in (0, 2):
        assert calls[i][0] == calls[i+1][0] == list(ids[i//2] + ids[1-i//2])
        joint, separate = calls[i][1], calls[i+1][1]
        expected = torch.ones(10, 10, dtype=torch.bool).tril()
        assert torch.equal(joint, expected)
        expected[5:, :5] = False
        assert torch.equal(separate, expected)
    for arm in span_views(views, splits):
        assert [x[:, 0].tolist() for x in arm] == [[2], [3, 5], [7], [9]]
    with pytest.raises(ValueError, match="reconstruct"):
        file_records(files, texts[::-1], records, offsets)


def test_contextual_ranking_changes_only_first_choice_and_swaps_only_scores():
    texts = (b"def test_words():", b"def helper():", b"def test_numbers():")
    queries = ("words", "numbers")
    a, b = np.array([[0.], [1.], [.5]]), np.array([[.8], [.6], [0.]])
    first, second = alternatives(texts, queries, [dict(joint=a), dict(joint=b)])
    assert first["joint"] == (2, 0, 1)
    assert first["all_joint"] == (1, 0, 2)
    assert first["latent_joint"] == second["swapped_latent_joint"] == (1, 2, 0)
    assert second["latent_joint"] == first["swapped_latent_joint"] == (0, 1, 2)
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
    counts = []

    def capture(language, records, offsets, *, before, max_tokens, tolerance):
        counts.append(len(records))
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
    grouped, stats = joint.run(*args, before=lambda: calls.append(1), isolation="file")
    assert counts[0] > counts[1] == 4 and grouped == traces
    for arm in ("joint", "separate"):
        for cap in (2, 4):
            assert (grouped[names[0]]["latent_"+arm, cap, False]
                    == grouped[names[1]]["swapped_latent_"+arm, cap, False])
    assert stats["isolation"] == "file" and len(calls) == 6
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


def test_direction_is_relative_to_digest_order_and_requires_file_control():
    from hashlib import sha256
    from atlas.benchmarks.native_code_joint import direction_results

    data = {"x": b"foo", "y": b"bar"}
    first, last = sorted(data, key=lambda k: sha256(data[k]).digest())
    call, definition = (last, 0, 1), (first, 0, 1)
    traces = {(name+"_"+order, 2, True): (call, definition) if order == "forward" else (definition,)
              for name in ("joint", "separate") for order in ("forward", "reverse")}
    metrics = direction_results(data, [(call, definition)], traces, {"isolation": "file"})
    assert metrics["visible"]["joint"] == dict(first=True, both=True)
    assert metrics["hidden"]["separate"] == dict(first=False, both=False)
    with pytest.raises(ValueError, match="file isolation"):
        direction_results(data, [(call, definition)], traces, {"isolation": "span"})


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
    runs = []
    possible = 0

    def choices(texts, queries):
        from atlas.benchmarks.native_code_banks import test_names
        return [{str(i): lead(test_names(texts, q), i) for i in candidates(texts)} for q in queries]

    for data, names, tokens in selected:
        assert len(data) == 4 and tokens <= 2900
        traces = replay(data, names, extra=choices)
        runs.append(traces)
        for method in ("longest", "shortest", "canonical", "next"):
            assert len({v[method, 2, True] for v in traces.values()}) == 1
        start = len(reachable)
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
        possible += reachable[start:] == [True, True]
    assert possible == 11
    assert sorted(unsupported) == ["embedding_region_reads"]*2 + ["native_facet_pilot"]
    assert len(totals) == 43 and list(map(sum, zip(*totals))) == [1, 23, 8]
    assert sum(reachable) == 31

    for arm, count, mean, solved in (("test", 23, .36928, 4), ("swapped", 8, .08170, 0),
                                     ("longest", 10, .54902, 0), ("shortest", 20, .09804, 0),
                                     ("canonical", 18, .05882, 0), ("next", 12, .58824, 0)):
        result = paired_report(selected, runs, arm)
        assert result == dict(placements=43, matched=count, tasks=17,
                              task_mean=pytest.approx(mean, abs=.00001), banks=20, solved=solved,
                              reference_solved=4, wins=0, losses=4-solved)
    with pytest.raises(ValueError):
        paired_report(selected, runs[:-1], "test")
    with pytest.raises(ValueError, match="both questions"):
        paired_report(selected, [{}], "test")

    mixed = paired_report(selected, runs, "bm25", ("test", True), identifiers=False)
    assert mixed["matched"] == mixed["solved"] == 0 and mixed["losses"] == 4


def test_static_rank_reads_only_affordable_verified_pointers(tmp_path):
    from hashlib import sha256
    from typing import NamedTuple
    from atlas.benchmarks.native_code_banks import follow
    from atlas.benchmarks.verified_opens import OpenLedger

    class Pointer(NamedTuple):
        source_id: str
        byte_start: int
        byte_end: int
        sha256: str

    raw = b"abcde"
    path = tmp_path / "file"
    path.write_bytes(raw)
    pointers = [Pointer("src", i, j, sha256(raw[i:j]).hexdigest())
                for i, j in ((0, 3), (3, 4), (4, 5))]
    ledger = OpenLedger({"src": path}, 2, 2)
    trace = follow(pointers, [None]*3, (2, 0, 1), ledger, "q", identifiers=False)
    assert trace == (("src", 4, 5), ("src", 3, 4))
    assert ledger.verified == ledger.calls == ledger.bytes_read == 2
    path.write_bytes(b"xxxxx")
    with pytest.raises(RuntimeError, match="unverified"):
        follow(pointers, [None]*3, (2, 0, 1), OpenLedger({"src": path}, 2, 2),
               "q", identifiers=False)
