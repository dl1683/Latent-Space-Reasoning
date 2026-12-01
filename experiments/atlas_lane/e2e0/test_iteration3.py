"""Iteration 3 transport and ingestion regressions using local fake transports."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import iteration3
from experiments.atlas_lane.atlas.learn.dataset import _discover_iter2_run_episodes
from test_iteration2 import make_meter, search_world
from judge import encode, write


def test_guided_search_keeps_protected_evidence(tmp_path, monkeypatch):
    world = search_world()
    meter = make_meter()
    first = ["initial 1", "initial 2", "initial 3"]
    task = {"id": "q", "question": "Which authority applies?"}
    model = "fake"
    atlas = SimpleNamespace(atlas_dir=Path("pinned-atlas"), corpus_id="fixture", pin="a" * 64)

    def invoke(stage, prompt, schema):
        assert stage == "followup_blind" and "orientation" not in json.loads(prompt.splitlines()[-1])
        return {"queries": ["blind 1", "blind 2", "blind 3"]}

    prefix = iteration3.prepare_pair(world, meter, task, first, invoke)
    planner = {"ref": "M01", "text": "learned term"}
    writer = {"source": "navigation", "text": "locator"}
    monkeypatch.setattr(iteration3, "learned_map", lambda *_: (planner, writer, {}))
    seen = {}

    def transport(model, prompt, receipt, **_):
        request = json.loads(prompt.splitlines()[-1])
        seen[(receipt.parent.name, receipt.stem)] = request.get("orientation")
        if receipt.stem == "followup_atlas":
            return {"queries": ["INITIAL 1", "blind 2", "blind 1"]}
        return {"answer": "The cited witness is relevant. [E01]"}

    search, learned = [iteration3.run_episode(
        arm, world, atlas, meter, task, first, tmp_path / arm, transport=transport,
        writer_model=model, summarizer="hydrogen", improver=None, **prefix,
    ) for arm in iteration3.ARMS]
    assert search["tool_trace"][:8] == learned["tool_trace"][:8]
    assert len(prefix["prefix"].seen) == 9
    assert search["followup"] == learned["followup"] == ["blind 1", "blind 2", "blind 3"]
    assert learned["followup_origin"] == ["protected", "atlas", "blind"]
    assert search["calls"] == learned["calls"] == 12
    assert seen[("search", "final")] is None
    assert seen[("atlas_then_search", "followup_atlas")] == planner
    assert seen[("atlas_then_search", "final")] == writer
    assert learned["writer_visible_map_sha256"] == sha256(encode(writer).encode()).hexdigest()


def test_refit_joins_typed_actual_exposures_and_checks_map_hash(tmp_path):
    panel = tmp_path / "stage0"
    panel.mkdir()
    snapshot = {"corpus_id": "synthetic", "path": "unused-in-parser", "pin": "a" * 64}
    writer = {"source": "orientation", "text": encode({"pin": snapshot["pin"], "regions": [{"region_id": "R003"}]})}
    planner = {"ref": "M01", "text": encode({"pin": snapshot["pin"], "regions": [{"region_id": "R101"}]})}
    row = {"key": "pair", "answer": "answer", "question": "question", "map": writer, "planner_map": planner,
           "atlas_snapshot": snapshot, "request_receipts": {"final": {"map_sha256": sha256(encode(writer).encode()).hexdigest()}}}
    write(tmp_path / "graded.json", {"grades": [{"id": "iter3:stage0:pair", "score": 8, "grounded": 8}]})
    receipt = panel / "result.json"
    write(receipt, {"results": [row]})
    rows, paths = _discover_iter2_run_episodes(tmp_path)
    assert len(paths) == 2 and len(rows) == 1
    assert rows[0]["atlas_snapshot"] == snapshot
    assert rows[0]["shown_region_ids_explicit"] == [3]
    row["request_receipts"]["followup_atlas"] = {"map_sha256": "wrong"}
    receipt.write_text(encode({"results": [row]}), encoding="utf-8")
    with pytest.raises(ValueError, match="map hash mismatch"):
        _discover_iter2_run_episodes(tmp_path)

def test_planner_packs_interpretation_before_optional_pointers():
    summary = "Where to Look:\n- Open the selected edition and verify the main operative clause."
    long_text = '"quoted phrases" and \\ paths ' * 25
    regions = [
        {"region_id": f"R{i:03d}", "label": long_text,
         "representatives": [{"doc_id": f"d{i}", "title": long_text, "pointer": f"d{i}@0-999"}] * 2}
        for i in range(3)
    ]
    multi = SimpleNamespace(version_pin="a" * 64, consensus_regions=regions, absence_summary={})
    meter = make_meter()
    record = iteration3.pack_planner_map(multi, ["corpus-native term"], summary, meter)
    body = json.loads(record["text"])
    assert meter(encode(record)) <= iteration3.MAP_CAP
    assert body["summary"] == summary
    assert body["query_terms"] == ["corpus-native term"]
    assert [region["region_id"] for region in body["regions"]] == ["R000", "R001", "R002"]
