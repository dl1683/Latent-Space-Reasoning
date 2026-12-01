"""Unscored host checks with the real prepared bank, sources and token meter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from harness import ARMS, EVIDENCE_CAP, SOURCE_BYTE_CAP, Episode, run_episode
from judge import STORE, encode, write
from stage0 import TOKENIZER, LatentBank, Tokenizer, World, blind_item, cpu_lock, envelope_rows, read, smoke, verify


def fixture_transport(model, prompt, receipt, *, max_cost, schema):
    _, serialized = prompt.split("\n{", 1)
    context = json.loads("{" + serialized)
    if receipt.stem == "initial":
        return {"queries": ["original report canonical incident identifier",
                            "security incident record status",
                            "event reference in the original report"]}
    if receipt.stem == "followup":
        evidence = context["available_evidence"]
        subject = evidence[0]["text"][:75].strip() if evidence else "incident identifier"
        return {"queries": [f"{subject} corroborating source", f"{subject} revision and scope"]}
    if "opened_evidence" not in context or set(context) != {"question", "opened_evidence"}:
        raise ValueError("Writer received unexpected data")
    refs = context["opened_evidence"]
    return {"answer": "Dry transport receipt" + (f" [{refs[0]['ref']}]" if refs else "") + "."}


def check_prepared(directory, freeze, output):
    verify(directory, freeze)
    output.mkdir()
    task = next(t for t in read(directory / "assessor.json") if t["id"] == "alex/015")
    name = task["panel"]
    tokenizer = Tokenizer.from_file(str(TOKENIZER))

    def meter(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    with cpu_lock():
        panel, _, queries = smoke.input_panel(name)
        bank = LatentBank(directory / f"{name}.npz")
        world = World(name, panel, bank, flat=True, expanded=envelope_rows(name, panel))
        vector = queries[task["index"]]

        def fixed_vector(query):
            if not query.strip():
                raise ValueError("Empty query")
            return vector

        results = {}
        replay = task["needs"][0]["alternatives"][0]
        for arm in ARMS:
            row = run_episode(arm, world, fixed_vector, meter, task["question"],
                              output / arm, fixture_transport, replay=replay)
            calls = 0 if arm in {"none", "packet_replay"} else 10
            assert row["calls"] == calls, (arm, row["calls"])
            assert row["verified_bytes"] <= SOURCE_BYTE_CAP
            assert row["delivered_tokens"] <= EVIDENCE_CAP
            if row["opened"]:
                assert row["delivered_tokens"] == meter(encode(row["opened"]))
            assert len(row["citations"]) == int(arm != "none")
            packet = blind_item("case-00", task, row)
            assert set(packet) == {"key", "question", "answer", "citations", "packet"}
            results[arm] = {key: row[key] for key in ("calls", "delivered_tokens", "verified_bytes")}
        custody = Episode("atlas", world, fixed_vector, meter)
        custody.deliver(replay[0])
        for invalid in ("Unseen [E99].", "Grouped [E01, E02].", "Range [E01-E02]."):
            try:
                custody.reopen(invalid)
            except ValueError:
                pass
            else:
                raise ValueError("Malformed or undelivered citation passed")
    try:
        blind_item("case-00", task, {"answer": "packet_replay was enabled", "citations": []})
    except ValueError:
        pass
    else:
        raise ValueError("Leaked arm marker passed")
    write(output / "CHECKS.json", {"fixture": "scripted transport and fixed query vector",
                                   "freeze": freeze, "arms": results, "citation_refusals": 3,
                                   "scored_episodes": 0})
    print(results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("freeze")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not all(path.resolve().is_relative_to(STORE.resolve()) for path in (args.directory, args.output)):
        raise ValueError("E2E-0 data must stay in the designated store")
    check_prepared(args.directory, args.freeze, args.output)
