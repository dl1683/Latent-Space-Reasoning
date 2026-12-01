"""Execute the owner-approved, two-arm E2E-0 protocol."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import random
import re
import secrets
import subprocess
import time

from latent import LatentBank
from harness import ANSWER_SCHEMA, CALL_CAP, EVIDENCE_CAP, FINAL, HANDLE, PLAN, PLAN_SCHEMA, SOURCE_BYTE_CAP, Episode
from judge import STORE, WRITER, claude, encode, write
from orientation import NEIGHBOURS, REGIONS, describe, regions
from stage0 import (
    TASK_IDS, TOKENIZER, QueryEncoder, World, admit, digest,
    guard, provider_usage, read, smoke, verify,
)
import psutil
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ARMS = ("search", "atlas_then_search")
SEED = 12012026
MAP_TOKEN_CAP = 768
WRITER_WORKERS = 4
HOST_GB = 6
MAP_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["labels", "gaps"],
    "properties": {key: {"type": "array", "items": {"type": "string"}} for key in ("labels", "gaps")},
}
MAP_PROMPT = """The notes below describe possible corpus regions and terminology. Use them to
choose three concrete queries for the regular search tool. The notes are leads; only the
verified evidence opened by regular search will be available for supporting the final answer."""
MAP_SUMMARY = """Describe the supplied latent neighbourhoods using only their facts and quoted
representative cues. For each supplied region key, return a topic label of up to 5 words.
For each supplied gap key, return one possible gap of up to 10 words. Name requested evidence that
these sampled regions did not surface. A neighbourhood cannot establish corpus-wide absence.
If nothing specific is missing from the map, say 'No specific gap identified'. Do not answer
the task, write queries, create citations, or repeat metadata already present in the facts."""
BLIND_SUMMARY = """Identify short search leads and missing facts from the exact evidence already
opened. Use only the provided text. Give up to six labels and up to three gaps, each at most
12 words. Do not answer the task, create citations or write search queries."""
CITATION_GROUP = re.compile(r"\[(E\d{2})(?:\s*[-–—]\s*(E\d{2})|((?:\s*[,;]\s*E\d{2})+))\]")


def normalize_answer(raw, state):
    if type(raw) is not str or not raw.strip():
        raise ValueError("Writer returned an empty or invalid answer")

    def expand(match):
        first, last, rest = match.groups()
        if last:
            begin, end = int(first[1:]), int(last[1:])
            if begin > end:
                return match[0]
            handles = [f"E{i:02d}" for i in range(begin, end + 1)]
        else:
            handles = [first, *re.findall(r"E\d{2}", rest)]
        if any(handle not in state.opened for handle in handles):
            return match[0]
        return "".join(f"[{handle}]" for handle in handles)

    answer = CITATION_GROUP.sub(expand, raw.strip())
    invalid = [tag for tag in re.findall(r"\[E\d[^\]\n]*\]", answer)
               if (match := HANDLE.fullmatch(tag)) is None or match[1] not in state.opened]
    verifiable = "".join(match[0] for match in HANDLE.finditer(answer) if match[1] in state.opened)
    return answer, state.reopen(verifiable), invalid


def document_type(panel, doc_id):
    if panel == "dolphin_alex":
        return "diary entry"
    if panel == "musique_eval80":
        return "reference passage"
    for prefix, kind in (("rbi-md-", "RBI direction"), ("rbi-notif-", "RBI notification"),
                         ("int-sop-", "bank SOP"), ("int-add-", "bank addendum"),
                         ("int-pol-", "bank policy"), ("int-bc-", "branch circular"),
                         ("fiu-", "FIU document")):
        if doc_id.startswith(prefix):
            return kind
    return "document"


class StageWorld(World):
    def __init__(self, name, panel, bank):
        import sys
        sys.path.insert(0, str(HERE.parent / "probes/envelope"))
        from p10 import provenance, verified_documents

        expanded = [None] * len(panel["units"])
        self.metadata = {}
        for doc_id, source, body, units in verified_documents(name, panel):
            for row, fields in provenance(name, doc_id, source, body, units):
                unit = panel["units"][row]
                expanded[row] = " ".join(v for v in fields.values() if v) + "\n" + unit["text"]
                self.metadata.setdefault(doc_id, {
                    "id": doc_id, "title": fields["title"], "date": fields["date"],
                    "status": fields["status"], "type": document_type(name, doc_id),
                })
        if any(text is None for text in expanded):
            raise ValueError("Incomplete lexical index roster")
        super().__init__(name, panel, bank, flat=True, expanded=expanded)

    def location(self, row):
        unit = self.units[row]
        doc_id = unit["document_id"]
        return dict(self.metadata[doc_id],
                    pointer=f"{doc_id[:24]}@{unit['start_byte']}–{unit['end_byte']}")

    def neighbourhood(self, query, vector):
        rows = self.bank.isolated(vector)[:NEIGHBOURS]
        return rows, self.bank.rows[rows]


def orientation(world, embed, meter, question, first, state, invoke):
    facts = []
    for query in first:
        rows, vectors = world.neighbourhood(query, embed(query))
        state.call({"tool": "atlas_query", "query": query, "candidate_rows": rows.tolist()})
        neighbourhood = regions(rows, vectors, world.location)
        for region in neighbourhood:
            # Lexicalize a representative only after latent membership is fixed.
            for item in region["representatives"][:1]:
                available = SOURCE_BYTE_CAP - state.verified_bytes
                witness, cost = world.open(item["row"], "map", max_source_bytes=available)
                state.verified_bytes += cost
                if witness is not None:
                    item["cue"] = " ".join(witness["text"].split())[:170]
        facts.append(neighbourhood)
        state.call({"tool": "atlas_readout", "query": query, "regions": neighbourhood})

    neighbourhoods, keys = [], []
    for i, (query, group) in enumerate(zip(first, facts, strict=True), 1):
        keyed = {f"q{i}_region{j}": region for j, region in enumerate(group, 1)}
        gap_key = f"q{i}_gap"
        neighbourhoods.append({"phrase": query, "regions": keyed, "gap_key": gap_key})
        keys.extend([*keyed, gap_key])
    schema = {"type": "object", "additionalProperties": False, "required": keys,
              "properties": {key: {"type": "string"} for key in keys}}
    summary = invoke("summary", MAP_SUMMARY + "\n" + encode({
        "question": question, "neighbourhoods": neighbourhoods,
    }), schema)
    for examples, title_cap, concise in ((2, 100, False), (1, 75, False), (1, 50, False),
                                         (1, 40, True), (1, 24, True)):
        maps = []
        for group in neighbourhoods:
            lines = [describe(region, " ".join(summary[key].split()[:5])[:44], title_cap=title_cap,
                              examples=examples, concise=concise) for key, region in group["regions"].items()]
            gap = " ".join(summary[group["gap_key"]].split()[:10])[:70]
            lines.append("Sampled gap: " + gap)
            maps.append("\n".join(lines))
        map_tokens = meter(encode(maps))
        if map_tokens <= MAP_TOKEN_CAP:
            return maps, map_tokens
    raise ValueError("Orientation cannot fit the map token cap")


def queries(stage, question, prior, context, invoke):
    prompt = PLAN.format(count=3) + "\n" + encode({"question": question, "previous_queries": prior, **context})
    result = invoke(stage, prompt, PLAN_SCHEMA)["queries"]
    if (type(result) is not list or len(result) != 3
            or any(type(q) is not str or not 1 <= len(q.strip()) <= 240 for q in result)
            or len({q.strip().casefold() for q in result}) != 3):
        raise ValueError("Invalid query roster")
    return [q.strip() for q in result]


def episode(arm, world, embed, meter, question, directory, *, transport=claude):
    start = time.monotonic()
    directory.mkdir()
    state = Episode("search", world, embed, meter)
    maps, map_tokens, lead_tokens = [], 0, 0

    def invoke(stage, prompt, schema):
        guard()
        return transport(WRITER, prompt, directory / f"{stage}.json", max_cost=.15, schema=schema)

    first = queries("initial", question, [], {}, invoke)
    if arm == "atlas_then_search":
        maps, map_tokens = orientation(world, embed, meter, question, first, state, invoke)
        state.count_tokens = lambda text: meter(text) + map_tokens
        context = {"orientation_instructions": MAP_PROMPT, "orientation": maps}
    else:
        for query in first:
            state.search_and_read(query, 2)
        leads = invoke("summary", BLIND_SUMMARY + "\n" + encode({
            "question": question, "opened_evidence": state.evidence(),
        }), MAP_SCHEMA)
        leads = {
            key: [" ".join(value.split()[:12])[:100] for value in leads[key][:limit]]
            for key, limit in (("labels", 6), ("gaps", 3))
        }
        vacant = EVIDENCE_CAP - state.spent
        while meter(encode(leads)) > vacant and any(leads.values()):
            max(leads.values(), key=len).pop()
        context = {"available_evidence": state.evidence()}
        if any(leads.values()):
            lead_tokens = meter(encode(leads))
            state.count_tokens = lambda text: meter(text) + lead_tokens
            state.spent += lead_tokens
            context["search_leads"] = leads

    followup = queries("followup", question, first, context, invoke)
    for query in followup:
        state.search_and_read(query, 3)
    raw = invoke("final", FINAL + "\n" + encode({
        "question": question, "opened_evidence": state.evidence(),
    }), ANSWER_SCHEMA)["answer"]
    answer, citations, invalid = normalize_answer(raw, state)
    return {"answer": answer, "initial": first, "followup": followup, "citations": citations,
            "writer_answer_chars": len(raw.strip()), "answer_above_requested_chars": len(raw.strip()) > 2000,
            "citation_issues": invalid, "citation_format_normalized": answer != raw.strip(),
            "opened": state.evidence(), "rows": sorted(state.seen), "maps": maps,
            "map_tokens": map_tokens, "blind_lead_tokens": lead_tokens, "tool_trace": state.trace, "calls": state.calls,
            "verified_bytes": state.verified_bytes, "delivered_tokens": state.spent or map_tokens,
            "wall_seconds": time.monotonic() - start}


def execute(directory, stage, tasks, worlds, encoder, prior=None):
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    meter = lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)
    order = [(task, arm) for task in tasks for arm in ARMS]
    random.Random(SEED).shuffle(order)
    episodes = directory / "episodes"
    episodes.mkdir()
    started = time.monotonic()
    start_counts = (encoder.queries, encoder.tokens, encoder.seconds)
    previous = {} if prior is None else {
        (row["panel"], row["task"], row["arm"]): row for row in read(prior / "result.json")["results"]}

    def one(task, arm):
        key = secrets.token_hex(7)
        world = worlds[task["panel"]]
        prior_row = previous.get((task["panel"], task["id"], arm), {})
        try:
            if "answer" in prior_row:
                return prior_row
            receipts = {}
            if prior_row:
                original = prior / "episodes" / prior_row["key"]
                for phase in ("initial", "summary", "followup", "final"):
                    path = original / f"{phase}.json"
                    if path.is_file():
                        receipts[phase] = read(path)

            replayed, retries = [], []

            def resume(model, prompt, receipt, *, max_cost, schema):
                saved = receipts.get(receipt.stem, {})
                if saved.get("structured_output") and saved.get("exit_code") == 0 and not saved.get("is_error"):
                    write(receipt, saved)
                    replayed.append(receipt.stem)
                    return saved["structured_output"]
                try:
                    return claude(model, prompt, receipt, max_cost=max_cost, schema=schema)
                except subprocess.TimeoutExpired:
                    retries.append(receipt.stem)
                    return claude(model, prompt, receipt, max_cost=max_cost, schema=schema)

            result = episode(arm, world, encoder, meter, task["question"], episodes / key,
                             transport=resume if prior is not None else claude)
            if replayed:
                result["replayed_writer_key"] = prior_row["key"]
                result["replayed_writer_stages"] = replayed
            if retries:
                result["writer_timeout_retries"] = retries
            delivered = set(result["rows"])
            result.update({"arm": arm, "panel": task["panel"], "task": task["id"], "key": key,
                           "writer_usage": provider_usage(episodes / key),
                           "evidence_needs": {need["label"]: any(set(a) <= delivered for a in need["alternatives"])
                                              if need["alternatives"] else None for need in task["needs"]}})
            write(episodes / f"{key}.json", result)
            print(f"{stage} {task['panel']}/{task['id']} {arm}: {len(result['rows'])} evidence rows", flush=True)
            return result
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
            failure = {"arm": arm, "panel": task["panel"], "task": task["id"], "key": key,
                       "error": type(error).__name__, "message": str(error)}
            write(episodes / f"{key}.failure.json", failure)
            print(f"{stage} {task['panel']}/{task['id']} {arm}: {type(error).__name__}: {error}", flush=True)
            return failure

    results = []
    with ThreadPoolExecutor(max_workers=WRITER_WORKERS) as pool:
        for start in range(0, len(order), WRITER_WORKERS):
            wave = [pool.submit(one, task, arm) for task, arm in order[start:start + WRITER_WORKERS]]
            results.extend(future.result() for future in as_completed(wave))
    write(directory / "judge-items.json", {
        row["key"]: {"key": row["key"], "question": task["question"], "answer": row["answer"],
                     "citations": row["citations"], "source_evidence": task["packet"]}
        for task in tasks for row in results
        if "answer" in row and (task["panel"], task["id"]) == (row["panel"], row["task"])
    })
    write(directory / "result.json", {"stage": stage, "results": results,
          "complete": len(results) == len(order) and all("error" not in row for row in results),
          "expected_episodes": len(order), "stage_wall_seconds": time.monotonic() - started,
          "query_encodes": encoder.queries - start_counts[0],
          "query_encoder_tokens": encoder.tokens - start_counts[1],
          "query_encode_wall_seconds": encoder.seconds - start_counts[2],
          "peak_cuda_bytes": encoder.torch.cuda.max_memory_reserved(), "training_tokens": 0})
    return len(results) == len(order) and all("error" not in row for row in results)


def prepare(directory, prepared, fixture, icici=None, prior=None):
    from hydrogen import MODEL as JUDGE_MODEL

    old = read(prepared / "prepare.json")
    inherited = verify(prepared, old["freeze_sha256"])
    files = {name: expected for name, expected in inherited["files"].items()
             if "nomic-late.npy" not in name and "/probes/envelope/" not in name.replace("\\", "/").lower()
             and Path(name).name != "PROTOCOL.md"}
    assets = [HERE / name for name in ("live.py", "live_rfc.py", "orientation.py", "hydrogen.py", "harness.py",
              "revision.py", "OWNER_ADDENDUM.md", "LIVE_PROTOCOL.md")]
    assets += [HERE.parent / "probes/envelope/p10.py", prepared / "prepare.json", prepared / "FREEZE.json",
               fixture / "FREEZE.json", fixture / "receipt.json", fixture / "publications.sqlite3",
               fixture / "LIFECYCLE_CHECKS.json", fixture / "CHECK_FREEZE.json", fixture / "sources/SOURCES.json"]
    if icici:
        from live_icici import frozen_assets
        assets.extend(frozen_assets(icici))
    if prior:
        assets.extend([prior / "result.json", prior.parent / "FREEZE.json"])
        for row in read(prior / "result.json")["results"]:
            if "error" in row:
                assets.extend((prior / "episodes" / row["key"]).glob("*.json"))
    files.update({str(path.resolve()): digest(path) for path in assets})
    directory.mkdir()
    write(directory / "FREEZE.json", {"files": files, "prepared": str(prepared), "fixture": str(fixture),
          "icici": str(icici) if icici else None, "prior_stage": str(prior) if prior else None,
          "inherited_freeze": old["freeze_sha256"],
          "tasks": TASK_IDS, "arms": ARMS, "seed": SEED, "orientation_neighbours": NEIGHBOURS,
          "orientation_regions": REGIONS, "tool_call_cap": CALL_CAP, "map_token_cap": MAP_TOKEN_CAP,
          "total_evidence_tokens": EVIDENCE_CAP, "threads": 4, "writer_concurrency": WRITER_WORKERS,
          "declared_peak_ram_gb": HOST_GB, "vram_gb": 6, "training_tokens": 0,
          "writer": WRITER, "judge": {"transport": "Antigravity agy CLI", "model": JUDGE_MODEL}})
    print(digest(directory / "FREEZE.json"), flush=True)


def run(directory, frozen, stage):
    from astra.tools.gpu_guard import gpu_guard
    from live_rfc import rfc_tasks, rfc_worlds

    spec = verify(directory, frozen)
    output = directory / stage
    output.mkdir()
    encoder = QueryEncoder()
    own_gb = psutil.Process().memory_full_info().uss / 1e9
    admit(max(0, HOST_GB - own_gb))
    with gpu_guard(6, "atlas_e2e0", host_gb=HOST_GB):
        if stage == "icici":
            if not spec["icici"]:
                raise ValueError("Missing complete ICICI bank in the freeze")
            from live_icici import ICICIEncoder, ICICIWorld, icici_tasks
            encoder = ICICIEncoder(encoder)
            world = ICICIWorld(Path(spec["icici"]))
            worlds, tasks = {"icici_full": world}, icici_tasks(world)
        else:
            encoder.load()
            if stage == "stage0":
                prepared = Path(spec["prepared"])
                worlds = {}
                for name in TASK_IDS:
                    panel = read(smoke.D2 / f"{name}.json")
                    worlds[name] = StageWorld(name, panel, LatentBank(prepared / f"{name}.npz"))
                tasks = read(prepared / "assessor.json")
            else:
                worlds = rfc_worlds(Path(spec["fixture"]), encoder, output)
                tasks = rfc_tasks(worlds)
        inherited = spec.get("prior_stage") or spec.get("prior_stage0")
        prior = Path(inherited) if inherited and Path(inherited).name == stage else None
        success = execute(output, stage, tasks, worlds, encoder, prior)
        encoder.thermal_pace(target_c=82, sync_cuda=False)
    Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text(f"ran {output / 'result.json'}\\n")
    if not success:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run", "grade", "recover"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--icici", type=Path)
    parser.add_argument("--prior-stage", "--prior-stage0", type=Path)
    parser.add_argument("--stage", choices=("stage0", "stage1", "icici"), default="stage0")
    parser.add_argument("--freeze-sha")
    args = parser.parse_args()
    for path in (args.prepared, args.fixture, args.icici, args.prior_stage):
        if path is not None:
            smoke.checked(path, STORE.parent)
    if args.phase == "prepare":
        from schema import allowed

        if not allowed(args.directory):
            parser.error("Output directory is excluded")
        parent = smoke.checked(args.directory.parent, STORE)
        if args.prepared is None or args.fixture is None:
            parser.error("prepare requires --prepared and --fixture")
        prepare(parent / args.directory.name, args.prepared, args.fixture, args.icici, args.prior_stage)
    elif args.phase == "recover":
        from schema import allowed

        prior = args.prior_stage
        if prior is None or prior.name != args.stage or not allowed(args.directory):
            parser.error("recover requires the prior receipt directory for this stage and an admissible output")
        if not os.environ.get("ASTRA_QUEUE_OUTCOME"):
            parser.error("recover must run on the GPU queue")
        if read(prior / "result.json")["complete"]:
            Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text(f"cached {prior / 'result.json'}\n")
            return
        original = read(prior.parent / "FREEZE.json")
        directory = smoke.checked(args.directory.parent, STORE) / args.directory.name
        prepare(directory, Path(original["prepared"]), Path(original["fixture"]),
                Path(original["icici"]) if original.get("icici") else None, prior)
        run(directory, digest(directory / "FREEZE.json"), args.stage)
    elif args.phase == "grade":
        from hydrogen import grade_stage
        directory = smoke.checked(args.directory, STORE)
        verify(directory, args.freeze_sha)
        grade_stage(directory / args.stage)
    else:
        run(smoke.checked(args.directory, STORE), args.freeze_sha, args.stage)


if __name__ == "__main__":
    main()
