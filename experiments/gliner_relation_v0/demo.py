"""Exercise the JSON-lines resident harness in a separate process.

This is an integration example, not another quality benchmark. The one-hop
Apollo pilot request illustrates a recovered relation. The frozen two-hop
request remains in the example even when the reader cannot answer it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def run(model: Path, world: Path, sources: Path, backend="relex", threads=2):
    requests = [
        {"id": "one-hop-numeric", "op": "query", "seed": "Apollo 11",
         "path": ["piloted by"], "minimum_score": 0.5},
        {"id": "two-hop-numeric", "op": "query", "seed": "Columbia",
         "path": ["spacecraft used by", "piloted by"]},
        {"id": "before-audit", "op": "status"},
        {"id": "one-hop-audited", "op": "answer", "seed": "Apollo 11",
         "path": ["piloted by"], "minimum_score": 0.5},
        {"id": "two-hop-audited", "op": "answer", "seed": "Columbia",
         "path": ["spacecraft used by", "piloted by"]},
        {"id": "after-audit", "op": "status"},
    ]
    command = [sys.executable, "-m", "experiments.gliner_relation_v0.cli", "serve",
               "--backend", backend, "--model", str(model), "--world", str(world),
               "--sources", str(sources), "--threads", str(threads)]
    started = time.perf_counter()
    process = subprocess.run(command, input="".join(json.dumps(row) + "\n" for row in requests),
                             text=True, capture_output=True, check=True, timeout=120)
    elapsed = time.perf_counter() - started
    replies = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
    if len(replies) != len(requests) or any(not row.get("ok") for row in replies):
        raise RuntimeError(f"Incomplete or failed harness response: {replies}")
    if [row.get("id") for row in replies] != [row["id"] for row in requests]:
        raise RuntimeError("Harness request/response IDs changed")
    by_id = {row["id"]: row["result"] for row in replies}
    before, after = by_id["before-audit"], by_id["after-audit"]
    if before["source_opens"] != 0 or after["source_opens"] != 2:
        raise RuntimeError("Source audit was not isolated from numerical requests")
    if any(after[name] for name in ("encoder_attempts", "tokenizer_attempts")):
        raise RuntimeError("Resident request attempted corpus replay")
    for prefix in ("one-hop", "two-hop"):
        numeric = by_id[prefix + "-numeric"]
        audited = by_id[prefix + "-audited"]
        stripped = [{key: value for key, value in row.items() if key != "text"}
                    for row in audited["answers"]]
        if numeric["answers"] != stripped or numeric["updates"] != audited["updates"]:
            raise RuntimeError("Opening audit text changed the numerical answer")
    if len(by_id["two-hop-numeric"]["updates"]) != 2:
        raise RuntimeError("The two-hop request did not execute two numerical updates")
    return {
        "format": "resident-relation-cli-demo-v1", "backend": backend,
        "scope": "Integration example selected after the frozen benchmark; not a new quality result.",
        "wall_seconds_including_process_and_model_load": elapsed,
        "source_sha256": hashlib.sha256(sources.read_bytes()).hexdigest(),
        "requests": requests, "responses": replies,
        "numeric_queries_before_audit": 2,
        "source_opens_before_audit": before["source_opens"],
        "source_opens_after_audit": after["source_opens"],
        "encoder_attempts": after["encoder_attempts"],
        "tokenizer_attempts": after["tokenizer_attempts"],
        "audit_did_not_change_numeric_answers": True,
        "two_numeric_updates_observed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--sources", type=Path, default=Path(__file__).with_name("corpus.json"))
    parser.add_argument("--backend", choices=("gliner2", "relex"), default="relex")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve the previous integration receipt")
    result = run(args.model, args.world, args.sources, args.backend, args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for response in result["responses"]:
        if "answer_text" in response["result"]:
            print(json.dumps({"id": response["id"], "answer": response["result"]["answer_text"]}))


if __name__ == "__main__":
    main()
