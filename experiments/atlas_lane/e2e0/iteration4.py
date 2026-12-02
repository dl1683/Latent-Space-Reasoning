"""Iteration 4: local Atlas orientation before any arm-specific search."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import subprocess
from time import monotonic

from iteration2 import (
    ARMS, AUTHORITY_QUERY, CALL_CAP, EVIDENCE_CAP, FINAL, LANE, MAP_CAP, PANEL_NAMES,
    SEED, SOURCE_BYTE_CAP, STORE, TOKENIZER, WRITER, MatchedEpisode, Tokenizer,
    checked_path, claude, digest, encode, grader, guard, neon_writer, normalize_answer,
    queries, read, verify, write,
)
import iteration2_worlds as worlds
from iteration3 import MAP_PLANNER, MAP_WRITER, READ_CAPS, WRITER_CHECK, evaluation_resources, pack_planner_map

from experiments.atlas_lane.atlas.interpret.records import extract_bundle_from_multi
from experiments.atlas_lane.atlas.interpret.render import deterministic_interpret
from experiments.atlas_lane.atlas.safety import check_text_safe
from harness import ANSWER_SCHEMA

HERE = Path(__file__).resolve().parent
PRIOR = STORE / "atlas-iter3-20261201f"
PANELS = tuple(panel for panel in PANEL_NAMES if panel != "icici")
OPEN_DEPTHS = (2, 2, 2, 3, 3, 3)
CHECKPOINT_OPEN_FRACTION = .9
MISSING_POLICY = (
    "Substantive conclusions require verified evidence. Credit an explicit and warranted scoped "
    "abstention. A source header or cross-reference cannot prove an unquoted rule."
)
FIRST_PLAN = (
    "Aim the first three queries at distinct needs. Use orientation leads where supplied. "
    "A region, title or header is a navigation lead. Seek exact passages for substantive claims."
)
FOLLOWUP_PLAN = (
    "Do not repeat any previous query. Target unmet evidence needs using the opened passages "
    "and the orientation leads where supplied."
)
RETRYABLE = (ValueError, OSError, RuntimeError, subprocess.SubprocessError)


def freeze(directory):
    prior_file = PRIOR / "FREEZE.json"
    base = read(prior_file)
    if base["device"] != "cpu" or set(base["stage0_corpora"]) != {"dolphin_alex", "musique_eval80"}:
        raise ValueError("Expected the public CPU predecessor")
    # Only reuse public generation assets. The roster is frozen directly from iteration 3.
    files = {}
    for raw, old_hash in base["files"].items():
        path = Path(raw)
        if any("icici" in part.casefold() for part in path.parts):
            continue
        if ("learn" in path.parts or "atlas_learn" in path.parts
                or path.name in {"gpu_guard.py", "thermal_guard.py", "ITER3_PROTOCOL.md"}
                or path.name == "result.json"
                or any(part.startswith("owner-hydrogen-atlas-") for part in path.parts)):
            continue
        new_hash = worlds.checked_digest(path)
        if new_hash != old_hash:
            raise ValueError(f"Predecessor asset changed: {path}")
        files[str(path)] = new_hash

    assets = [prior_file, Path(__file__), HERE / "ITER4_PROTOCOL.md"]
    roster = {}
    for panel in PANELS:
        path = PRIOR / panel / "result.json"
        assets.append(path)
        roster[panel] = sorted({(row["world"], row["task"]) for row in read(path)["results"]})
        if len(roster[panel]) != base["panel_counts"][panel]:
            raise ValueError(f"Incomplete predecessor roster: {panel}")
    files.update({str(path): worlds.checked_digest(path) for path in assets})
    spec = {key: base[key] for key in (
        "prepared", "fixture", "rfc_search_cache", "dolphin", "irys", "code_panel", "code_per_family",
        "host_gb", "device", "stage0_corpora", "threads",
    )}
    spec.update(
        files=files, iteration=4, roster=roster, evidence_stage_caps=READ_CAPS,
        source_bytes=SOURCE_BYTE_CAP, evidence_tokens=EVIDENCE_CAP, map_tokens=MAP_CAP,
        open_depths=OPEN_DEPTHS, followup_open_fraction=CHECKPOINT_OPEN_FRACTION,
        writers={panel: base["writers"][panel] for panel in PANELS},
        persisted_atlases={name: pin for name, pin in base["persisted_atlases"].items() if not name.startswith("icici")},
        reuse_builds={name: value for name, value in base["reuse_builds"].items() if not name.startswith("icici")},
        map_formatter="deterministic", map_ranking="plain", training_tokens=0,
        excluded={"icici": 33, "stage0_icici_rehearsal": 4}, grader=grader.MODEL,
    )
    directory.mkdir()
    write(directory / "FREEZE.json", spec)
    print(digest(directory / "FREEZE.json"), flush=True)


def digest_text(text):
    return sha256(text.encode("utf-8")).hexdigest()


def local_map(atlas, question, phrasings, meter):
    started = monotonic()
    multi = atlas.map_many(phrasings, k_regions=3, max_representatives=2, summarizer="none")
    if multi.map_cost["bytes_read_from_text"] != 0 or len(multi.queries) not in (3, 4):
        raise ValueError("The batched map violated local orientation constraints")
    bundle = extract_bundle_from_multi(multi, task=question, atlas=atlas,
                                       max_regions=3, max_members_per_region=2)
    card = pack_planner_map(multi, bundle.corpus_terms, deterministic_interpret(bundle), meter)
    if not 0 < meter(encode(card)) <= MAP_CAP or not json.loads(card["text"]).get("summary"):
        raise ValueError("The serialized map could not carry a deterministic orientation")
    check_text_safe(encode(card), label="rendered orientation")
    return card, {**multi.map_cost, "interpreter": "deterministic", "ranking": "plain",
                  "llm_calls": 0, "elapsed_ms": (monotonic() - started) * 1000}


def all_needs(groups, observed):
    marks = [any(set(option) <= observed for option in group["alternatives"])
             for group in groups if group["alternatives"]]
    return sum(marks) / len(marks) if marks else None


def recall(panel, task, state, citations, code_roster):
    cited_rows = {state.opened[item["ref"]][0] for item in citations}
    if panel in {"stage0", "rfc"}:
        return {name: all_needs(task["needs"], rows)
                for name, rows in (("opened", state.seen), ("cited", cited_rows))}
    if panel == "dolphin":
        evidence = task["measure"](state, citations)["dolphin_evidence"]
        cited_sessions = {item["session_id"] for item in citations}
        facts = [fact for fact in evidence["per_fact"] if fact["required_sessions"]]
        if not facts:
            return {"opened": None, "cited": None}
        return {
            "opened": sum(fact["all_opened"] for fact in facts) / len(facts),
            "cited": sum(set(fact["required_sessions"]) <= cited_sessions for fact in facts) / len(facts),
        }
    if panel == "code":
        return {name: worlds.code.score_spans(code_roster[task["id"]],
                                            [item["source"] for item in items])["group_recall"]
                for name, items in (("opened", state.evidence()), ("cited", citations))}
    groups = [group for group in task["packet"] if group["document_ids"] and "unresolved" not in group]

    def score(items):
        observed = {item["document_id"] for item in items}
        hits = [set(group["document_ids"]) <= observed if group["mode"] == "all"
                else bool(observed.intersection(group["document_ids"])) for group in groups]
        return sum(hits) / len(hits) if hits else None

    return {"opened": score(state.evidence()), "cited": score(citations)}


def plan(stage, question, prior, context, invoke):
    for attempt in range(1, 4):
        try:
            result = queries(stage, question, prior, context,
                             lambda name, prompt, schema: invoke(name, prompt, schema, attempt))
            if set(q.casefold() for q in prior).intersection(q.casefold() for q in result):
                raise ValueError("Planner repeated an earlier search")
            return result
        except RETRYABLE:
            if attempt == 3:
                raise


def run_episode(arm, panel, world, at, meter, task, directory, *, transport, model, code_roster=None):
    started = monotonic()
    if panel not in PANELS or task["panel"] == "icici_rehearsal" or task.get("external") is False:
        raise ValueError("No hosted transport for a local-only task")
    directory.mkdir()
    state = MatchedEpisode("search", world, world.embed, meter)
    question = task["question"]
    card, map_cost, phrasings = None, {}, []
    events, requests = [], []

    def invoke(stage, prompt, schema, attempt=1):
        guard()
        payload = json.loads(prompt.rsplit("\n", 1)[-1])
        visible_map = payload.get("orientation")
        if visible_map != card:
            raise AssertionError(f"Incorrect orientation in {stage} request")
        requests.append({"stage": stage, "attempt": attempt, "prompt_sha256": digest_text(prompt),
                         "map_sha256": digest_text(encode(visible_map)) if visible_map else None,
                         "map_tokens": meter(encode(visible_map)) if visible_map else 0,
                         "prompt_tokens": meter(prompt), "tool_calls_before": state.calls})
        events.append(stage)
        check_text_safe(prompt, label="harness prompt")
        filename = f"{stage}.json" if attempt == 1 else f"{stage}-{attempt}.json"
        return transport(model, prompt, directory / filename, max_cost=.15, schema=schema)

    if arm == "atlas_then_search":
        proposed = plan("map_phrasings", question, [], {
            "guidance": "Provide three distinct corpus-independent paraphrases of the research needs. "
                        "Use only the question and preserve its entity, scope and chronology.",
        }, invoke)
        unique = {phrase.casefold(): phrase for phrase in [*proposed, question.strip()] if phrase}
        phrasings = list(unique.values())
        card, map_cost = local_map(at, question, phrasings, meter)
        events.append("map_many")

    context = {"orientation": card} if card else {}
    initial = plan("initial", question, [], {"guidance": FIRST_PLAN, **context}, invoke)
    authority = (None,) if AUTHORITY_QUERY.search(question) else ()

    def open_queries(queries_, offset):
        for index, query in enumerate(queries_, offset):
            guard()
            state.evidence_cap = READ_CAPS[index]
            state.search_and_read(query, OPEN_DEPTHS[index], authority if index == 0 else ())
            events.extend(("search", "open"))

    open_queries(initial, 0)
    followup = plan("followup", question, initial, {
        "guidance": FOLLOWUP_PLAN + (" " + MAP_PLANNER if card else ""),
        "available_evidence": state.evidence(), **context,
    }, invoke)
    assert state.spent <= READ_CAPS[2]
    open_queries(followup, 3)
    request = {"question": question, "opened_evidence": state.evidence(), **context}
    final = f"{FINAL}\n{WRITER_CHECK}" + (f"\n{MAP_WRITER}" if card else "")

    def finish_invoke(stage, prompt, schema):
        for attempt in range(1, 4):
            try:
                result = invoke(stage, prompt, schema, attempt)
                if not isinstance(result.get("answer"), str) or not result["answer"].strip():
                    raise ValueError("Writer returned an empty answer")
                return result
            except RETRYABLE:
                if attempt == 3:
                    raise

    if finish := task.get("finish"):
        raw, extra = finish(finish_invoke, final, request, state)
    else:
        raw = finish_invoke("final", final + "\n" + encode(request), ANSWER_SCHEMA)["answer"]
        extra = {}
    answer, citations, issues = normalize_answer(raw, state)
    if re.search(r"\bM01\b", answer):
        issues.append("M01")
    per_search = [len(step["delivered"]) for step in state.trace if step["tool"] == "open"]
    return {
        "answer": answer, "citations": citations, "citation_issues": issues,
        "opened": state.evidence(), "rows": sorted(state.seen),
        "initial": initial, "followup": followup, "map_phrasings": phrasings, "map": card,
        "map_cost": map_cost, "map_tokens": meter(encode(card)) if card else 0,
        "prompt_replay_map_tokens": sum(r["map_tokens"] for r in requests),
        "calls": state.calls, "events": events, "request_receipts": requests,
        "tool_trace": state.trace, "opens_per_search": per_search, "followup_opens": sum(per_search[3:]),
        "delivered_tokens": state.spent, "verified_bytes": state.verified_bytes,
        "group_recall": recall(panel, task, state, citations, code_roster), **extra,
        "wall_seconds": monotonic() - started,
    }


def usage(directory):
    totals = {"input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "usd": 0.0}
    calls = []
    for path in sorted(directory.glob("*.json")):
        receipt = read(path)
        counts = receipt.get("usage") or {}
        totals["input_tokens"] += sum(counts.get(k, 0) or 0 for k in (
            "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        totals["output_tokens"] += counts.get("output_tokens", 0) or 0
        totals["thinking_tokens"] += counts.get("thinking_tokens", 0) or 0
        totals["usd"] += receipt.get("total_cost_usd") or 0
        calls.append(path.stem)
    return {**totals, "receipts": calls}


def generate(directory, panel, spec):
    model = spec["writers"][panel]
    transport = claude if model == WRITER else neon_writer
    tokenizer = Tokenizer.from_file(str(TOKENIZER))

    def meter(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    out = directory / panel
    out.mkdir()
    receipts = out / "episodes"
    receipts.mkdir()
    code_roster = None
    if panel == "code":
        code_roster = {row["id"]: row for row in worlds.code.load(spec["code_panel"], split="dev").tasks}

    def one(arm, world, at, task):
        key = digest_text(encode([panel, task["panel"], task["id"], arm]))[:14]
        episode = receipts / key
        row = {"task": task["id"], "arm": arm, "world": task["panel"], "key": key}
        try:
            row.update(run_episode(arm, panel, world, at, meter, task, episode, transport=transport,
                                   model=model, code_roster=code_roster))
            row.update(question=task["question"], packet=task["packet"], rubric=task.get("rubric"))
        except (*RETRYABLE, AssertionError, KeyError) as error:
            row.update(error=type(error).__name__, message=str(error))
        if episode.is_dir():
            row["writer_usage"] = usage(episode)
        write(receipts / f"{key}.json", row)
        print(f"{panel} {task['id']} {arm}: {row.get('error', 'ok')} {row.get('message', '')}", flush=True)
        return row

    rows = []
    started = monotonic()
    for world, at, tasks in worlds.groups(panel, directory, spec):
        order = list(tasks)
        random.Random(SEED).shuffle(order)
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                jobs = [pool.submit(one, arm, world, at, task) for task in order for arm in ARMS]
                rows.extend(job.result() for job in jobs)
        finally:
            at.close()
    write(out / "result.json", {"panel": panel, "writer": model, "results": rows,
                               "training_tokens": 0, "wall_seconds": monotonic() - started})


def validate_panel(rows, panel, spec):
    wanted = {(world, task, arm) for world, task in spec["roster"][panel] for arm in ARMS}
    seen = {(row["world"], row["task"], row["arm"]) for row in rows}
    if wanted != seen or len(rows) != len(wanted) or any("answer" not in row for row in rows):
        raise ValueError(f"{panel}: frozen roster, completeness or writer transport failed")
    guided, atlas_count = 0, 0
    for row in rows:
        atlas = row["arm"] == "atlas_then_search"
        request_stages = {receipt["stage"] for receipt in row["request_receipts"]}
        map_hash = digest_text(encode(row["map"])) if atlas else None
        expected = {"initial", "followup", "final"} | ({"map_phrasings"} if atlas else set())
        before = {"map_phrasings": 0, "initial": 0, "followup": 6, "final": 12}
        if request_stages != expected or any(
            request["map_sha256"] != (None if request["stage"] == "map_phrasings" else map_hash)
            or request["tool_calls_before"] != before[request["stage"]] for request in row["request_receipts"]
        ):
            raise ValueError(f"{panel}/{row['task']}: planner or writer exposure is invalid")
        if atlas:
            atlas_count += 1
            guided += row["followup_opens"] > 0
            events = row["events"]
            if (events.count("map_many") != 1 or events.index("map_many") >= events.index("initial")
                    or "search" in events[:events.index("map_many")] or not 3 <= len(row["map_phrasings"]) <= 4
                    or not 0 < row["map_tokens"] <= MAP_CAP or row["map_cost"]["llm_calls"] != 0
                    or row["map_cost"]["bytes_read_from_text"] != 0):
                raise ValueError(f"{panel}/{row['task']}: map-first constraint failed")
        elif row["map"] or row["map_cost"] or row["map_tokens"] or "map_many" in row["events"]:
            raise ValueError(f"{panel}/{row['task']}: Search received Atlas data")
        opened = [step for step in row["tool_trace"] if step["tool"] == "open"]
        if (row["calls"] != CALL_CAP or row["verified_bytes"] > SOURCE_BYTE_CAP
                or row["delivered_tokens"] > EVIDENCE_CAP
                or len(opened) != len(OPEN_DEPTHS)
                or any(step["used_evidence_tokens"] > cap or len(step["delivered"]) > depth
                       for step, cap, depth in zip(opened, READ_CAPS, OPEN_DEPTHS, strict=True))
                or [step["query"] for step in opened] != row["initial"] + row["followup"]
                or sum(len(step["delivered"]) for step in opened[3:]) != row["followup_opens"]):
            raise ValueError(f"{panel}/{row['task']}: matched search allowance failed")
    if guided / atlas_count < spec["followup_open_fraction"]:
        raise ValueError(f"{panel}: only {guided}/{atlas_count} Atlas tasks delivered follow-up evidence")


def grade(directory, panel, workers, spec):
    result = directory / panel / "result.json"
    rows = read(result)["results"]
    validate_panel(rows, panel, spec)
    items, metadata = [], {}
    for row in rows:
        key = f"iter4:{panel}:{row['key']}"
        answer = re.sub(r"\[?\bM01\b\]?", "[unverified source]", row["answer"])
        items.append({"id": key, "arm": row["arm"], "question": row["question"], "answer": answer,
                      "citations": row["citations"], "source_evidence": row["packet"],
                      "rubric": MISSING_POLICY + ("\n" + row["rubric"] if row.get("rubric") else "")})
        metadata[key] = {k: row[k] for k in ("arm", "world", "task")}
    output = directory / f"grade-{panel}"
    output.mkdir()
    write(output / "FREEZE.json", {"files": {str(path): digest(path) for path in
          (Path(__file__), Path(grader.__file__), result, directory / "FREEZE.json")},
          "grader": grader.MODEL, "rubric": MISSING_POLICY, "batch_size": 6, "count": len(items),
          "items_sha256": digest_text(encode(items))})
    grades = grader.grade_answers(items, batch_size=6, max_workers=workers, receipts_dir=output / "receipts")
    for row in grades["grades"]:
        row.update(metadata[row["id"]])
    write(output / "graded.json", grades)
    if {g["id"] for g in grades["grades"]} != metadata.keys() or len(grades["grades"]) != len(items):
        raise ValueError(f"{panel}: missing Hydrogen grades")
    return output / "graded.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--freeze-sha")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    directory = checked_path(args.directory, STORE, must_exist=args.phase == "run")
    if args.phase == "freeze":
        freeze(directory)
        return

    spec = verify(directory, args.freeze_sha)
    for panel in PANELS:
        with evaluation_resources(spec):
            generate(directory, panel, spec)
        graded = grade(directory, panel, args.workers, spec)
        result = directory / panel / "result.json"
        write(directory / panel / "CHECKPOINT.json", {
            "stage": panel, "passed": True, "freeze": args.freeze_sha,
            "result_sha256": digest(result), "graded_sha256": digest(graded),
        })
        print(f"{panel}: checkpoint passed", flush=True)


if __name__ == "__main__":
    main()
