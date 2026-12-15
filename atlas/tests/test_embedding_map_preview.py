import json
from dataclasses import replace

import numpy as np
import pytest

from atlas.benchmarks.embedding_source_map import SourceMap, prepare
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.engine import Atlas


def test_preview_budget_provenance_and_generation(tmp_path, monkeypatch):
    data = {str(i): f"Mountain Lake {i}\nMountain Lake 5.".encode() for i in range(6)}
    data["0"] += b" more text" * 12
    paths = {s: tmp_path / s for s in data}
    atlas = Atlas()
    directory = tmp_path / "index"
    atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=directory)
    rows = np.random.default_rng(1).normal(size=(6, 4096)).astype(np.float32)
    bank = SourceMap(prepare(atlas, directory, data, lambda texts: rows))
    # Source files do not exist yet. The long lead cannot fit.
    plan = bank.preview(rows[0], max_calls=1, max_bytes=60)
    info = json.loads(json.dumps(plan.describe()))
    assert info["candidates"][0]["skip"] == "byte_limit"
    assert info["candidates"][1]["read"] == 1
    assert info["candidates"][2]["skip"] == "call_limit"
    assert info["planned_calls"] == 1 and info["planned_bytes"] == len(data["1"])
    assert all(r["fusion_score"] is None for r in info["candidates"])
    assert bank.preview(rows[0], max_calls=0, max_bytes=60).describe()["planned_calls"] == 0
    with pytest.raises(ValueError, match="limits"):
        bank.preview(rows[0], max_calls=-1, max_bytes=60)
    order = bank.rank(rows[0])
    mixed = bank.preview(rows[0], max_calls=3, max_bytes=512, search_order=iter(order),
                         rerank_links=True)
    meta = mixed.describe()
    lead = meta["candidates"][0]
    assert lead["pointer"]["source_id"] == "5"
    assert len(lead["link_votes"]) == 5
    assert lead["final_score"] == lead["fusion_score"] + sum(x["bonus"] for x in lead["link_votes"])
    assert lead["search_rank"] == lead["raw_rank"]
    lead["pointer"]["source_id"] = "changed"
    assert mixed.describe()["candidates"][0]["pointer"]["source_id"] == "5"
    for s, raw in data.items():
        paths[s].write_bytes(raw)
    monkeypatch.setattr(bank, "rank", lambda *args, **kwargs: pytest.fail("reranked"))
    recorded, trace = mixed.record(OpenLedger(paths, 3, 512), "question",
                                   replan=lambda opened, initial: None if len(opened) < 2 else iter(initial))
    assert trace.replacement == trace.initial and trace.prefix_count == 2
    assert recorded == mixed.read(OpenLedger(paths, 3, 512), "question")
    ledger = OpenLedger(paths, 3, 512)
    with pytest.raises(ValueError, match="generation"):
        mixed.record(ledger, "question",
                     replan=lambda opened, initial: (*initial, replace(order[0], sha256="a" * 64)))
    assert ledger.calls == 1
    assert plan.read(OpenLedger(paths, 1, 60), "question")[0][0].to_dict() == info["candidates"][1]["pointer"]
    with pytest.raises(ValueError, match="limits"):
        mixed.read(OpenLedger(paths, 4, 512), "question")
    ledger = OpenLedger(paths, 3, 512)
    stream = mixed.read(ledger, "question", stream=True)
    assert next(stream)[0].source_id == "5"
    atlas.maintain(add_or_edit_sources=[("0", b"changed")], persist_dir=directory)
    with pytest.raises(RuntimeError, match="generation"):
        next(stream)
    with pytest.raises(RuntimeError, match="generation"):
        mixed.describe()
    with pytest.raises(RuntimeError, match="generation"):
        mixed.read(OpenLedger(paths, 3, 512), "question")
    assert ledger.calls == 1
