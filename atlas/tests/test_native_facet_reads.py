"""Integration checks with explicit arrays, no model inference."""
from pathlib import Path

import numpy as np
import pytest
import torch

from atlas.benchmarks.native_facet_capture import TokenViews
from atlas.benchmarks.native_facet_framing import frame
from atlas.benchmarks.native_facet_panel import QUERY
from atlas.benchmarks.native_facet_reads import boundary_drift, evaluate


def test_independent_boundary_rejects_equal_length_token_substitution():
    from types import SimpleNamespace
    from atlas.benchmarks.native_facet_sdpa import checked_independent

    class Probe:
        training = False
        config = SimpleNamespace(hidden_size=4096, _attn_implementation="sdpa")
        embed_tokens = torch.nn.Identity()
        embed_tokens.weight = torch.empty(0)
        swap = False

        def __call__(self, *, input_ids, position_ids, use_cache, return_dict):
            assert not use_cache and return_dict and position_ids.tolist() == [[0, 1, 2]]
            ids = self.embed_tokens(input_ids.flip(1) if self.swap else input_ids)
            return SimpleNamespace(last_hidden_state=ids[..., None].float().expand(-1, -1, 4096))

    probe = Probe()
    frames = [((5, 8, 7), (0, 1))]
    calls = []
    pooled, rows = checked_independent(probe, frames, False, before=lambda: calls.append(1))
    assert calls == [1] and rows[0][:, 0].tolist() == [5., 8.]
    assert pooled.shape == (1, 4096) and pooled[0, 0] == 1/64
    probe.swap = True
    with pytest.raises(RuntimeError, match="token mismatch"):
        checked_independent(probe, frames, True, before=lambda: calls.append(1))
    assert calls == [1, 1] and not probe.embed_tokens._forward_pre_hooks


def test_boundary_drift_tracks_first_visible_record_in_each_order():
    a = torch.ones(2, 4096, dtype=torch.bfloat16)
    b = a.clone()
    b[1] *= 2
    views = TokenViews((a, a), (b, b), (a, a), (b, 4*a))
    assert boundary_drift(views) == (.5, .75)
    assert boundary_drift(TokenViews((a, b), (a, a), (b, a), (a, a))) == (0., 0.)


def test_fourth_read_accounts_for_verified_third_even_outside_initial_plan(tmp_path):
    from atlas.benchmarks.embedding_map_session import MapSession
    from atlas.benchmarks.embedding_source_map import SourceMap, prepare
    from atlas.benchmarks.native_facet_reads import _suffix
    from atlas.benchmarks.verified_opens import OpenLedger
    from atlas.engine import Atlas

    data = {s: s.encode() for s in "abcdef"}
    paths = {s: tmp_path / s for s in data}
    for s, path in paths.items():
        path.write_bytes(data[s])
    atlas = Atlas()
    root = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=root)
    rows = np.random.default_rng(47).normal(size=(6, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, root, data, lambda _: rows))
    session = MapSession(bank, lambda _: rows[0], search=lambda _: bank.pointers[:3])
    plan = session.plan("question", search_only=True, max_calls=4, max_bytes=4)
    scores = np.array([[0, 0], [0, 0], [0, 0], [1, 0], [.9, 0], [0, .8]])
    for once, expected in ((True, "abde"), (False, "abdf")):
        ledger = OpenLedger(paths, 4, 4)
        reads = _suffix(plan, ledger, bank.pointers, scores, once)
        assert "".join(p.source_id for p, _ in reads) == expected
        assert ledger.calls == ledger.verified == ledger.bytes_read == 4


def test_adaptive_facet_reader_reuses_state_and_checks_exact_alignment(tmp_path):
    path = (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-VL-Embedding-8B"
            / "snapshots/2c4565515e0f265c6511776e7193b22c0968ddc7")
    if not (path / "tokenizer.json").exists():
        pytest.skip("requires cached Qwen3-VL-Embedding-8B tokenizer")
    tok = pytest.importorskip("transformers").AutoTokenizer.from_pretrained(path, local_files_only=True)
    data = {str(i): f"record {i} text".encode() for i in range(9)}
    rng = np.random.default_rng(48)
    calls = []

    def independent(texts, query):
        calls.append("query" if query else "docs")
        rows = []
        for text in texts:
            pos = frame(tok, text, **({"system": QUERY} if query else {}))[1]
            rows.append(rng.normal(size=(len(pos), 4096)).astype(np.float32))
        return np.stack([r[-1] for r in rows]), rows

    def capture(records, positions):
        calls.append("capture")
        content = tuple(torch.from_numpy(rng.normal(size=(len(p), 4096)).astype(np.float32))
                        for p in positions)
        return TokenViews(*(content for _ in range(4))), (0.,) * 4

    questions = ["first question", "second question"]
    batches = iter([[raw.decode() for raw in data.values()], *([q] for q in questions)])

    def exact(batch, query):
        texts = next(batches)
        assert batch == tuple(frame(tok, t, **({"system": QUERY} if query else {})) for t in texts)
        return independent(texts, query)

    results, errors, audit = evaluate(data, questions, tok, exact, capture, include_suffix=True,
                                      include_factorial=True, framed=True, boundary_limit=0.)
    assert audit["drift"] == (0., 0.) and len(audit["active"]) == len(data)
    from atlas.benchmarks.native_facet_opportunity import paired_report

    report = paired_report([{"1": [(0, 2)]}, {"2": [(0, 2)]}], results, audit)
    for cap in (3, 4):
        assert report[cap]["reach"]["questions"] == 2
        assert report[cap]["deltas"]["joint_minus_isolated"] == [0, 0]
        assert report[cap]["deltas"]["suffix_interaction"] == [0, 0]
        assert report[cap]["deltas"]["reverse"] == [0, 0]
    assert calls == ["docs", "capture", "query", "query"] and errors == (0.,) * 4
    for cap, rows in results.items():
        assert len(rows) == 2
        for row, trace in zip(rows, audit["traces"][cap], strict=True):
            assert trace.opened == row["linked"] and trace.replacement is None
            assert row["heading"][:2] == trace.opened[:2]
            assert row["joint"] == row["separate"] == row["joint_reverse"]
            assert row["suffix_joint"] == row["suffix_separate"]
            assert row["joint"][:3] == row["suffix_joint"][:3]
            for prefix in ("", "suffix_"):
                assert row[prefix+"static_joint"] == row[prefix+"static_separate"]
                assert row[prefix+"once"] == row[prefix+"once_separate"]
                assert {prefix+"static_independent", prefix+"once_independent"} <= row.keys()
            for mode, reads in row.items():
                assert len(reads) == len(set(reads)) == cap
                if mode != "base":
                    assert reads[:2] == row["linked"][:2]
    with pytest.raises(ValueError, match="document content"):
        evaluate(data, ["one"], tok, independent,
                 lambda ids, pos: capture(ids, pos[:-1]))

    def drifted(ids, pos):
        views, errors = capture(ids, pos)
        return views._replace(joint_forward=tuple(2*x for x in views[0])), errors

    calls.clear()
    with pytest.raises(RuntimeError, match="boundary drift"):
        evaluate(data, ["one"], tok, independent, drifted, boundary_limit=0.)
    assert calls == ["docs", "capture"]

    import json
    from atlas.benchmarks.native_facet_session import JointSession
    from atlas.benchmarks.verified_opens import OpenLedger
    from atlas.engine import Atlas

    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    paths = {key: tmp_path / key for key in data}
    for key, file in paths.items():
        file.write_bytes(data[key])
    calls.clear()
    rng = np.random.default_rng(48)
    batches = iter([[raw.decode() for raw in data.values()], *([q] for q in questions)])
    session = JointSession(atlas, directory, data, tok, exact, capture, boundary_limit=0.)
    assert session.row_bytes == 2 * 4096 * 4 * sum(len(frame(tok, x.decode())[1]) for x in data.values())
    for q, expected in zip(questions, results[4], strict=True):
        request = session.plan(q)
        assert len(json.loads(json.dumps(request.describe(limit=3)))["joint"]) == 3
        ledger = OpenLedger(paths, 4, 2048)
        pairs, trace = request.record(ledger)
        assert ledger.verified == len(pairs) == 4
        assert trace.opened == expected["linked"]
        replay = request.record(OpenLedger(paths, 4, 2048), experimental_promotion=True)
        assert replay[1].opened == expected["joint"]
        assert request.linked.record(OpenLedger(paths, 4, 2048))[1].opened == expected["linked"]
    atlas.maintain(withdraw_sources=["1"], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation"):
        session.plan("third question")
    with pytest.raises(RuntimeError, match="generation"):
        request.describe()
    assert calls == ["docs", "capture", "query", "query"]


def test_joint_signal_changes_only_post_prefix_choice(tmp_path):
    from atlas.benchmarks.embedding_map_session import MapSession
    from atlas.benchmarks.embedding_source_map import SourceMap, prepare
    from atlas.benchmarks.native_facet_session import JointRequest
    from atlas.benchmarks.verified_opens import OpenLedger
    from atlas.engine import Atlas

    data = {s: s.encode() for s in "abcdef"}
    paths = {s: tmp_path / s for s in data}
    for s, file in paths.items():
        file.write_bytes(data[s])
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(49).normal(size=(6, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, directory, data, lambda _: rows))
    session = MapSession(bank, lambda _: rows[0], search=lambda _: bank.pointers[:4])
    plan = session.plan("question", search_only=True, max_calls=4, max_bytes=4)
    for target, expected in ((4, "abec"), (5, "abfc")):
        scores = np.zeros((6, 2))
        scores[0, 0] = scores[target, 1] = 1
        request = JointRequest(plan, bank.pointers, scores)
        assert request.describe()["joint"][1]["outside_plan"]
        pairs, _ = request.record(OpenLedger(paths, 4, 4))
        assert "".join(p.source_id for p, _ in pairs) == "abcd"
        pairs, _ = request.record(OpenLedger(paths, 4, 4), experimental_promotion=True)
        assert "".join(p.source_id for p, _ in pairs) == expected
        pairs, _ = request.record(OpenLedger(paths, 4, 4), experimental_promotion=True,
                                  stop=lambda opened: len(opened) == 2)
        assert "".join(p.source_id for p, _ in pairs) == "ab"

    # Distinguish ranked but over budget from absent and redundant suggestions.
    for calls, size, reason in ((2, 4, "call_limit"), (4, 2, "byte_limit")):
        short = session.plan("question", search_only=True, max_calls=calls, max_bytes=size)
        scores = np.array([[1., 0.], [.5, 0.], [.9, 0.], [0., .7], [0., .8], [.8, 0.]])
        request = JointRequest(short, bank.pointers, scores)
        scores.fill(0.)
        guide = request.describe()
        assert guide["joint"][0]["planned_read"] == 1
        assert not guide["joint"][0]["outside_plan"]
        assert [(r["pointer"]["source_id"], r["skip"], r["additional_affinity"])
                for r in guide["joint_alternatives"]] == [("e", "not_ranked", .4), ("d", reason, .35)]
        assert all(r["outside_plan"] for r in guide["joint_alternatives"])
        assert request.describe(limit=1)["joint_alternatives"] == guide["joint_alternatives"][:1]
        ledger = OpenLedger(paths, calls, size)
        with pytest.raises(TypeError):
            request.record(ledger, experimental_promotion="false")
        assert ledger.calls == 0
        assert request.record(ledger)[1].opened == short.record(OpenLedger(paths, calls, size))[1].opened
    with pytest.raises(ValueError, match="canonical"):
        JointRequest(short, bank.pointers[::-1], scores)
    with pytest.raises(ValueError, match="affinities"):
        JointRequest(short, bank.pointers, scores[:-1])
