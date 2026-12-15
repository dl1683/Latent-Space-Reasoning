"""Integration checks with explicit arrays, no model inference."""
from pathlib import Path

import numpy as np
import pytest
import torch

from atlas.benchmarks.native_facet_capture import TokenViews
from atlas.benchmarks.native_facet_framing import frame
from atlas.benchmarks.native_facet_panel import QUERY
from atlas.benchmarks.native_facet_reads import evaluate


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

    results, errors = evaluate(data, ["first question", "second question"], tok, independent, capture)
    assert calls == ["docs", "capture", "query", "query"] and errors == (0.,) * 4
    for cap, rows in results.items():
        assert len(rows) == 2
        for row in rows:
            assert row["joint"] == row["separate"] == row["joint_reverse"]
            for mode, reads in row.items():
                assert len(reads) == len(set(reads)) == cap
                if mode != "base":
                    assert reads[:2] == row["linked"][:2]
    with pytest.raises(ValueError, match="document content"):
        evaluate(data, ["one"], tok, independent,
                 lambda ids, pos: capture(ids, pos[:-1]))
