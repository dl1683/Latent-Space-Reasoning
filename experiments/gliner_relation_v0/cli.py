"""JSON-lines harness interface for a resident native relation world."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
import time

from .composition import compose, witness_candidates


def load_sources(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = value.get("sources", value.get("documents")) if isinstance(value, dict) else value
    if not isinstance(rows, list):
        raise ValueError("Source file must contain a sources list")
    return [{**row, "source_id": row.get("source_id", row.get("id"))} for row in rows]


class Harness:
    def __init__(self, world, sources_path=None):
        self.world = world
        self.sources_path = sources_path
        self.calls = 0
        self.source_opens = 0
        self.source_bytes = 0
        self.last_readout = None

    def _sources(self):
        if self.sources_path is None:
            raise ValueError("An explicit source store is required for audit")
        self.source_opens += 1
        data = Path(self.sources_path).read_bytes()
        self.source_bytes += len(data)
        value = json.loads(data)
        rows = value.get("sources", value.get("documents")) if isinstance(value, dict) else value
        if not isinstance(rows, list):
            raise ValueError("Source file must contain a sources list")
        return [{**row, "source_id": row.get("source_id", row.get("id"))} for row in rows]

    def dispatch(self, request):
        if not isinstance(request, dict):
            raise ValueError("Each request must be a JSON object")
        self.calls += 1
        op = request.get("op", "query")
        if op == "status":
            return {"world_pin": self.world.world_pin, "model_pin": self.world.model_pin,
                    "schema": self.world.manifest["relations"], "calls": self.calls,
                    "source_opens": self.source_opens, "source_bytes": self.source_bytes,
                    **self.world.counters}
        if op == "read":
            candidate = request["candidate"]
            if not isinstance(candidate, dict):
                raise ValueError("candidate must be a source locator object")
            sources = self._sources()
            text = self.world.read_exact(candidate, sources)
            return {"candidate": candidate, "text": text, "source_opens": 1}
        if op not in ("query", "answer", "relations"):
            raise ValueError("op must be query, answer, relations, read, or status")
        start = time.perf_counter()
        # Scoring remains an actual neural call on the persisted contextual
        # states for each request; no decoded graph is secretly substituted.
        readout = self.world.infer()
        readout["schema"] = list(self.world.manifest["relations"])
        self.last_readout = readout
        if op == "relations":
            return readout
        for name in ("seed", "path"):
            if name not in request:
                raise ValueError(f"Missing {name}")
        result = compose(readout, request["seed"], request["path"],
                         minimum_score=request.get("minimum_score", 0.25))
        result["numeric_seconds"] = time.perf_counter() - start
        result["native_stats"] = readout["stats"]
        if op == "answer":
            audit_start = time.perf_counter()
            sources = self._sources()
            audits = [{"candidate": candidate,
                       "text": self.world.read_exact(candidate, sources)}
                      for candidate in witness_candidates(readout, result)]
            surfaces = {row["candidate"]["id"]: row["text"] for row in audits}
            result["answers"] = [{**answer, "text": surfaces[answer["candidate_id"]]}
                                 for answer in result["answers"]]
            result["audits"] = audits
            result["audit_source_opens"] = 1
            result["audit_seconds"] = time.perf_counter() - audit_start
            result["answer_text"] = (
                "; ".join(answer["text"] for answer in result["answers"])
                if result["answers"] else "No supported answer passed the fixed relation path."
            )
        return result


def serve(harness, source=sys.stdin, target=sys.stdout):
    for line in source:
        request = None
        try:
            request = json.loads(line)
            result = {"ok": True, "result": harness.dispatch(request)}
        except (KeyError, TypeError, ValueError, RuntimeError, OSError) as error:
            result = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        if isinstance(request, dict) and "id" in request:
            result["id"] = request["id"]
        target.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
        target.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "serve"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--model", type=Path, required=True)
        sub.add_argument("--backend", choices=("gliner2", "relex"), default="gliner2")
        sub.add_argument("--world", type=Path, required=True)
        sub.add_argument("--sources", type=Path, required=name == "build")
        sub.add_argument("--threads", type=int, default=2)
        if name == "build":
            sub.add_argument("--schema", type=Path, required=True,
                             help="JSON containing a relations list (tasks file is accepted)")
        else:
            sub.add_argument("--world-pin")
    args = parser.parse_args()
    prefix = "experiments.gliner_relation_v0."
    native = importlib.import_module(prefix + ("native" if args.backend == "gliner2" else "relex"))
    runtime = importlib.import_module(prefix + ("runtime" if args.backend == "gliner2" else "relex_runtime"))
    model = runtime.load_model(args.model, threads=args.threads)
    if args.command == "build":
        relations = json.loads(args.schema.read_text())["relations"]
        manifest = native.build_world(model, load_sources(args.sources), relations, args.world, runtime.MODEL_PIN)
        print(json.dumps({"world_pin": manifest["world_pin"], "model_pin": runtime.MODEL_PIN,
                          "build_stats": manifest["build_stats"]}))
    else:
        world = native.ResidentRelations.load(model, args.world, expected_model_pin=runtime.MODEL_PIN,
                                       expected_world_pin=args.world_pin)
        serve(Harness(world, args.sources))


if __name__ == "__main__":
    main()
