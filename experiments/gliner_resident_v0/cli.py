"""JSON harness interface for a persistent native typed-span reader."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

from .native import ResidentWorld, build_world
from .runtime import MODEL_PIN, load_model


def documents(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload["documents"] if isinstance(payload, dict) else payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "query", "serve"))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--world-pin")
    parser.add_argument("--sources", type=Path, help="Only build/read operations open this file")
    parser.add_argument("--labels", help='JSON label list, e.g. ["person"]')
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    started = time.perf_counter()
    model = load_model(args.model, args.threads)
    load_seconds = time.perf_counter() - started
    if args.command == "build":
        if args.sources is None:
            parser.error("build requires --sources")
        manifest = build_world(model, documents(args.sources), args.world, MODEL_PIN)
        print(json.dumps({"world_pin": manifest["world_pin"], "model_pin": MODEL_PIN,
                          "model_load_seconds": load_seconds, "build": manifest["build_stats"]}))
        return
    world = ResidentWorld.load(model, args.world, args.world_pin, MODEL_PIN)
    if args.command == "query":
        if args.labels is None:
            parser.error("query requires --labels")
        result = world.query(json.loads(args.labels), args.threshold)
        result["model_load_seconds"] = load_seconds
        print(json.dumps(result))
        return
    # One model load; every line is a separate harness call. Source bytes are
    # loaded only on an explicit read operation, never by query preparation.
    counters = {"queries": 0, "source_opens": 0, "returned_characters": 0}

    def read_candidate(candidate):
        if args.sources is None:
            raise ValueError("No audit source store supplied; numerical query remains available")
        with args.sources.open(encoding="utf-8") as stream:
            counters["source_opens"] += 1
            payload = json.load(stream)
        sources = payload["documents"] if isinstance(payload, dict) else payload
        text = world.read_exact(candidate, sources)
        counters["returned_characters"] += len(text)
        return {"text": text, "candidate": candidate}

    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("Each request must be a JSON object")
            op = request.get("op", "query")
            if op == "query":
                result = world.query(request["labels"], request.get("threshold", args.threshold))
                counters["queries"] += 1
            elif op == "read":
                result = read_candidate(request["candidate"])
            elif op == "orient":
                orient_started = time.perf_counter()
                limit = request.get("max_candidates", 16)
                if type(limit) is not int or limit < 1:
                    raise ValueError("max_candidates must be a positive integer")
                selected = world.query(request["labels"], request.get("threshold", args.threshold))
                counters["queries"] += 1
                ranked = sorted(selected["candidates"], key=lambda c: (-c["score"], c["candidate_id"], c["label"]))
                evidence = [read_candidate(candidate) for candidate in ranked[:limit]]
                lines = [f"Candidate corpus terms for {', '.join(selected['labels'])}:"]
                lines += [f"- {row['text']} ({row['candidate']['label']}); "
                          f"{row['candidate']['source_id']} characters "
                          f"{row['candidate']['start']}:{row['candidate']['end']}"
                          for row in evidence]
                if not evidence:
                    lines.append("No candidates exceeded the threshold; this does not establish absence.")
                result = {"summary": "\n".join(lines), "evidence": evidence,
                          "world_pin": selected["world_pin"], "query_stats": selected["stats"],
                          "omitted_candidates": max(0, len(ranked) - limit),
                          "orientation_source_opens": len(evidence),
                          "orientation_total_seconds": time.perf_counter() - orient_started}
            elif op == "status":
                result = {"world_pin": world.manifest["world_pin"], "model_pin": MODEL_PIN,
                          "model_load_seconds": load_seconds, "counters": dict(counters)}
            else:
                raise ValueError(f"Unknown operation: {op}")
            print(json.dumps({"id": request.get("id"), "ok": True, "result": result}), flush=True)
        except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
            print(json.dumps({"id": request.get("id") if isinstance(request, dict) else None,
                              "ok": False, "error": str(error)}), flush=True)


if __name__ == "__main__":
    main()
