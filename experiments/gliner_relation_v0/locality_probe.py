"""Post-failure locality diagnostic on the unchanged frozen development panel.

This is failure localization, not a new held-out result or a change to the
registered acceptance rule. It first runs the ordinary public GLiNER2.5 API on
each complete original source with the exact frozen relation schema and 0.5
threshold. If that outperforms the failed joint pass, source-local head
computation over the retained joint encoder state is the next diagnostic.
No labels, source paragraphs, caps, model weights, or thresholds are tuned.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import torch

from .composition import identity_hash
from .runtime import MODEL_PIN, load_model

HERE = Path(__file__).resolve().parent
FIXTURE_SHA256 = {
    "corpus.json": "96533605fb6924a914014422a28c3f677174ef376795b3b1cb4ed18bef15072d",
    "tasks.json": "d3a3cb54afefb1323d47f135d4b7ebcc2b9663f91f7369b8ab950a1cde6fd889",
}


def read_frozen(name):
    data = (HERE / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != FIXTURE_SHA256[name]:
        raise ValueError(f"Frozen fixture changed: {name}")
    return json.loads(data)


def write_result(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def edge_key(row, strict=False):
    if strict:
        return (row["source_id"], row["head_start"], row["head_end"], row["relation"],
                row["tail_start"], row["tail_end"])
    return (row["source_id"], identity_hash(row["head"]), row["relation"], identity_hash(row["tail"]))


def edge_quality(predicted, gold):
    expected = {edge_key(row) for row in gold}
    found = {edge_key(row) for row in predicted}
    strict_expected = {edge_key(row, True) for row in gold}
    strict_found = {edge_key(row, True) for row in predicted}
    return {
        "gold_edges": len(expected), "predicted_edges": len(found),
        "tp": len(found & expected), "fp": len(found - expected), "fn": len(expected - found),
        "strict_locator_tp": len(strict_found & strict_expected),
        "missing_gold": [row for row in gold if edge_key(row) not in found],
        "extra_predictions": [row for row in predicted if edge_key(row) not in expected],
    }


def isolated_public(model, doc, relations, gold):
    count = [0]
    handle = model.encoder.register_forward_pre_hook(lambda *_: count.__setitem__(0, count[0] + 1))
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            output = model.extract_relations(
                doc["text"], relations, threshold=0.5,
                include_spans=True, include_confidence=True, max_len=None,
            )
    finally:
        handle.remove()
    seconds = time.perf_counter() - started
    if count[0] != 1:
        raise RuntimeError(f"Expected one encoder call for complete source, observed {count[0]}")
    predicted = []
    for relation, edges in output.get("relation_extraction", {}).items():
        for edge in edges:
            head, tail = edge["head"], edge["tail"]
            for endpoint in (head, tail):
                if doc["text"][endpoint["start"]:endpoint["end"]] != endpoint["text"]:
                    raise ValueError("Ordinary decoder returned an inexact source locator")
            predicted.append({
                "source_id": doc["source_id"], "head": head["text"], "relation": relation,
                "tail": tail["text"], "head_start": head["start"], "head_end": head["end"],
                "tail_start": tail["start"], "tail_end": tail["end"], "score": edge["confidence"],
            })
    return {"source_id": doc["source_id"], "encoder_calls": count[0], "seconds": seconds,
            "threshold": 0.5, "predictions": predicted,
            "quality": edge_quality(predicted, [x for x in gold if x["source_id"] == doc["source_id"]])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refuse to overwrite an existing diagnostic receipt")
    corpus, tasks = read_frozen("corpus.json"), read_frozen("tasks.json")
    started = time.perf_counter()
    model = load_model(args.model, args.threads)
    result = {"format": "gliner-relation-locality-diagnostic-v1",
              "created_at": datetime.now(timezone.utc).isoformat(), "model_pin": MODEL_PIN,
              "fixture_sha256": FIXTURE_SHA256, "threads": args.threads,
              "model_load_seconds": time.perf_counter() - started,
              "scope": "Post-failure diagnosis on the original development panel; no acceptance-rule change",
              "status": "isolated_running", "isolated_sources": []}
    for doc in corpus["documents"]:
        row = isolated_public(model, doc, tasks["relations"], tasks["gold_source_relations"])
        result["isolated_sources"].append(row)
        write_result(args.output, result)
        print(json.dumps({"source_id": doc["source_id"],
                          **{key: row["quality"][key] for key in ("tp", "fp", "fn")}}), flush=True)
    predicted = [edge for row in result["isolated_sources"] for edge in row["predictions"]]
    result["isolated_quality"] = edge_quality(predicted, tasks["gold_source_relations"])
    result["status"] = "isolated_complete"
    result["source_local_joint_head_required"] = result["isolated_quality"]["tp"] > 0
    write_result(args.output, result)
    print(json.dumps({"isolated_quality": {key: result["isolated_quality"][key]
                                          for key in ("gold_edges", "tp", "fp", "fn")}}), flush=True)


if __name__ == "__main__":
    main()
