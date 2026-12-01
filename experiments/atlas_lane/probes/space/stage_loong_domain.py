"""Stage the full Loong paper-domain source pool for follow-on recall stress."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import psutil

from build_panels import OUT, PROJECTS, json_write, loong
from schema import KEY_MATERIAL, evidence_units


def stage():
    if psutil.virtual_memory().used + 5e9 > 50e9:
        raise MemoryError("Host RAM admission refused")
    target = OUT / "loong-paper-domain"
    target.mkdir(exist_ok=True)
    corpus = next(loong(PROJECTS / "agent-bench/benchmarks/data/loong",
                       select=lambda r: r["type"] == "paper" and r["language"] == "en"))
    panel = json.loads((OUT / "loong_paper.json").read_text(encoding="utf-8"))
    needed = {uid for task in panel["tasks"] for group in task["groups"] for uid in group["units"]}
    observed = set()
    rows = 0
    digest = sha256()
    with (target / "units.jsonl").open("xb") as stream:
        for source in corpus.documents.values():
            if KEY_MATERIAL.search(source.text):
                raise ValueError("Source rejected by the private-material filter")
            if psutil.virtual_memory().used >= 57.5e9:
                raise MemoryError("Host RAM guard")
            for unit in evidence_units(source):
                if source.text[unit.start:unit.end] != unit.text:
                    raise ValueError(f"Span mismatch: {unit.id}")
                line = (json.dumps(asdict(unit), ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                stream.write(line)
                digest.update(line)
                rows += 1
                if unit.id in needed:
                    observed.add(unit.id)
    if observed != needed:
        raise ValueError("Full domain lost a registered development span")
    coverage = dict(documents=len(corpus.documents), units=rows, source_instances=len(corpus.tasks),
                    dev_tasks=len(panel["tasks"]), dev_labelled_units=len(observed),
                    units_sha256=digest.hexdigest())
    json_write(target / "receipt.json", coverage)
    json_write(target / "tasks.json", panel["tasks"])
    print(coverage)


if __name__ == "__main__":
    stage()

