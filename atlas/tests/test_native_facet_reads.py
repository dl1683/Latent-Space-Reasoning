"""Integration checks with explicit arrays, no model inference."""
from pathlib import Path

import numpy as np
import pytest
import torch

from atlas.benchmarks.native_facet_capture import TokenViews
from atlas.benchmarks.native_facet_framing import frame
from atlas.benchmarks.native_facet_panel import QUERY
from atlas.benchmarks.native_facet_reads import evaluate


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


def test_adaptive_facet_reader_reuses_state_and_checks_exact_alignment():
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

    results, errors = evaluate(data, ["first question", "second question"], tok, independent,
                               capture, include_suffix=True)
    assert calls == ["docs", "capture", "query", "query"] and errors == (0.,) * 4
    for cap, rows in results.items():
        assert len(rows) == 2
        for row in rows:
            assert row["joint"] == row["separate"] == row["joint_reverse"]
            assert row["suffix_joint"] == row["suffix_separate"]
            assert row["joint"][:3] == row["suffix_joint"][:3]
            for mode, reads in row.items():
                assert len(reads) == len(set(reads)) == cap
                if mode != "base":
                    assert reads[:2] == row["linked"][:2]
    with pytest.raises(ValueError, match="document content"):
        evaluate(data, ["one"], tok, independent,
                 lambda ids, pos: capture(ids, pos[:-1]))
