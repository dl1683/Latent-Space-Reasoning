"""Exercise the actual JSON-lines resident harness: query, follow up, audit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--sources", required=True, type=Path)
    args = parser.parse_args()
    command = [sys.executable, "-m", "experiments.gliner_resident_v0.cli", "serve",
               "--model", str(args.model), "--world", str(args.world), "--sources", str(args.sources)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})

    def call(request):
        process.stdin.write(json.dumps(request) + "\n")
        process.stdin.flush()
        response = json.loads(process.stdout.readline())
        if not response["ok"]:
            raise RuntimeError(response["error"])
        return response["result"]

    try:
        people = call({"id": "people", "op": "query", "labels": ["person"]})
        missions = call({"id": "mission_vehicle_date", "op": "query",
                         "labels": ["space mission", "spacecraft", "rocket", "date"]})
        audited = []
        for interpretation, result in (("people", people), ("mission_vehicle_date", missions)):
            for candidate in result["candidates"]:
                opened = call({"op": "read", "candidate": candidate})
                audited.append({"interpretation": interpretation, "text": opened["text"],
                                "source_id": candidate["source_id"], "start": candidate["start"],
                                "end": candidate["end"], "label": candidate["label"],
                                "source_sha256": candidate["source_sha256"]})
        status = call({"op": "status"})
        print(json.dumps({"task": "Audit named people, missions, vehicles and dates across these sources",
                          "scope": "Typed-span inventory; model misses remain possible",
                          "world_pin": status["world_pin"], "audited_mentions": audited,
                          "counters": status["counters"],
                          "query_stats": [people["stats"], missions["stats"]]}, indent=2))
    finally:
        process.stdin.close()
        process.wait(timeout=30)


if __name__ == "__main__":
    main()
