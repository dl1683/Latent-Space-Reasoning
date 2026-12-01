"""Atlas loop iteration 3: learned navigation and a protected search prefix."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from hashlib import sha256
import json
import os
import re
from pathlib import Path
import subprocess
from time import monotonic, sleep

from iteration2 import (
    ARMS, AUTHORITY_QUERY, CALL_CAP, EVIDENCE_CAP, FINAL, LANE, MAP_CAP, NEON_WRITER,
    PANEL_NAMES, SOURCE_BYTE_CAP, STORE, WRITER, MatchedEpisode, checked_path, digest,
    encode, execute, grader, guard, normalize_answer, queries, read, verify, write,
)
import iteration2_worlds as worlds

from experiments.atlas_lane.atlas.core import _read_manifest
from experiments.atlas_lane.atlas.interpret.backends import interpret_bundle
from experiments.atlas_lane.atlas.interpret.records import extract_bundle_from_multi
from experiments.atlas_lane.atlas.learn.apply import MapImprover
from harness import ANSWER_SCHEMA
from stage0 import SUTRA, admit

HERE = Path(__file__).resolve().parent
PANEL_COUNTS = dict(zip(PANEL_NAMES, (8, 11, 33, 8, 10, 17), strict=True))
WRITERS = {panel: NEON_WRITER if panel in {"irys", "code"} else WRITER for panel in PANEL_NAMES}
READ_CAPS = (512, 768, 1024, 1152, 1600, EVIDENCE_CAP)
ITER2 = STORE / "atlas-iter2-20261201g"
CONFIG = LANE / "atlas/learn/map_config.json"
WRITER_CHECK = (
    "A source title, index entry, case header or cross-reference establishes only what it explicitly "
    "says. Give an exact supporting [E##] cite for every substantive date, rule, number and required "
    "step. Omit an unverifiable detail and name the exact missing provision. Apply a rule only to "
    "its stated scope. Use separate bracketed citations for each source. "
    "If you can only draft an external action, label it as a draft."
)
MAP_WRITER = (
    "The orientation is a navigation aid. Keep its identifiers and claims out of the answer. "
    "The opened evidence is the authority for the answer."
)
MAP_PLANNER = (
    "The orientation contains sampled leads. Target a missing clause or witness using specific "
    "corpus terms where useful. Use the task's jurisdiction, entity and scope. A header, broad "
    "authority witness or adjacent region does not by itself resolve the task. Do not repeat "
    "previous searches. If the map supplies no suitable lead, propose a reasonable ordinary query."
)


def freeze(directory, config_path, *, allow_icici_cloud=False, device="cuda"):
    config_path = checked_path(config_path)
    cfg = read(config_path)
    weights = Path(cfg["weights_path"])
    if not weights.is_absolute():
        weights = config_path.parent / weights
    assets = [config_path, weights, HERE / "iteration3.py", HERE / "ITER3_PROTOCOL.md",
              LANE / "atlas/safety.py",
              *(LANE / "atlas/learn" / name for name in ("__init__.py", "apply.py", "features.py", "wsp.py")),
              *(LANE / "reader" / name for name in ("smoke.py", "score_round2.py")),
              *(SUTRA / "astra/tools" / name for name in ("gpu_guard.py", "thermal_guard.py")),
              *(ITER2 / panel / "result.json" for panel in PANEL_NAMES[:4]),
              *(STORE / "atlas-iter2-20261201j" / panel / "result.json" for panel in PANEL_NAMES[4:])]

    def finalize(spec):
        for name in ("dolphin_alex", "icici_rehearsal", "musique_eval80",
                     *(f"rfc_{label}" for label in ("G0", "G1", "G2", "G3", "G4", "G4a", "G5", "G6", "G7", "G8"))):
            atlas_dir = ITER2 / "atlases" / name
            ledger = atlas_dir / "atlas.sqlite3"
            pin, _ = _read_manifest(checked_path(ledger))
            spec["reuse_builds"][name] = {"directory": str(atlas_dir), "pin": pin}
            assets.append(ledger)
        if device == "cpu":
            cache = ITER2 / "rfc-search-bank"
            spec["rfc_search_cache"] = str(cache)
            assets.extend(cache / name for name in ("rfc_bank.json", "rfc_vectors.npy"))
        spec["files"].update({str(path): worlds.checked_digest(path) for path in assets})
        stage0_corpora = [name for name in worlds.TASK_IDS if name != "icici_rehearsal" or allow_icici_cloud]
        panel_counts = {**PANEL_COUNTS, "stage0": sum(len(worlds.TASK_IDS[name]) for name in stage0_corpora)}
        spec.update(iteration=3, writers=WRITERS, config=str(config_path), panel_counts=panel_counts,
                    protected_queries=4, evidence_stage_caps=READ_CAPS,
                    interpreter="hydrogen", configuration_sha256=digest(config_path),
                    allow_icici_cloud=allow_icici_cloud, stage0_corpora=stage0_corpora, device=device)

    worlds.freeze(directory, WRITER, finalize=finalize)


def pack_planner_map(multi, terms, summary, meter):
    record = {"source": "Pinned corpus orientation", "ref": "M01"}
    body = {"pin": multi.version_pin, "scope": "Sampled regions at this pin",
            "coverage": multi.absence_summary.get("best_coverage_tier"), "regions": [
                {"region_id": region["region_id"], "label": region["label"][:120], "representatives": []}
                for region in multi.consensus_regions
            ]}

    def fits(**addition):
        return meter(encode({**record, "text": encode({**body, **addition})})) <= MAP_CAP

    selected = []
    for term in terms:
        if fits(query_terms=[*selected, term]):
            selected.append(term)
    if selected:
        body["query_terms"] = selected

    # Fit the interpreter before optional metadata so it actually reaches the planner.
    if summary and fits(summary=summary):
        body["summary"] = summary
    elif summary:
        paragraphs = re.split(r"\n\s*\n", summary)
        paragraphs.sort(key=lambda text: "where to look" not in text.casefold())
        kept = []
        for part in paragraphs:
            if fits(summary="\n\n".join([*kept, part])):
                kept.append(part)
        if not kept:
            for line in summary.splitlines():
                if len(line.split()) > 4 and fits(summary=line):
                    kept.append(line)
                    break
        if kept:
            body["summary"] = "\n\n".join(kept)

    for rank in range(2):
        for row, region in zip(body["regions"], multi.consensus_regions, strict=True):
            reps = region.get("representatives", [])
            if rank >= len(reps):
                continue
            rep = {key: reps[rank][key] for key in ("doc_id", "title", "pointer") if key in reps[rank]}
            row["representatives"].append(rep)
            if not fits():
                row["representatives"].pop()

    witnesses = []
    for witness in multi.absence_summary.get("authority_witnesses", [])[:3]:
        lead = {"document_id": witness["doc_id"], "pointer": witness["pointer"]}
        if fits(authority_witnesses=[*witnesses, lead]):
            witnesses.append(lead)
    if witnesses:
        body["authority_witnesses"] = witnesses
    return {**record, "text": encode(body)}


def learned_map(atlas, question, first, improver, meter):
    raw = atlas.map_many(first, k_regions=6, max_representatives=2, summarizer="none")
    multi = improver.improve_multi(atlas, raw, task=question, k_regions=3, max_terms=8)
    bundle = extract_bundle_from_multi(multi, task=question, atlas=atlas, max_regions=3, max_members_per_region=2)
    bundle = improver.improve_bundle(atlas, bundle, multi=multi, max_terms=8)
    start = monotonic()
    summary = interpret_bundle(bundle, backend="hydrogen", fallback_on_error=True)
    learned = multi.stats["map_improvement"]
    elapsed_ms = (monotonic() - start) * 1000
    planner = pack_planner_map(multi, bundle.corpus_terms, summary.map_text, meter)
    body = json.loads(planner["text"])
    writer = {"source": planner["source"], "text": encode({
        "pin": body["pin"], "scope": body["scope"], "coverage": body["coverage"],
        "regions": [{"region_id": region["region_id"], "representatives": [
            {key: rep[key] for key in ("doc_id", "title", "pointer") if key in rep}
            for rep in region["representatives"]
        ]} for region in body.get("regions", [])],
    })}
    if not 0 < meter(encode(writer)) <= meter(encode(planner)) <= MAP_CAP:
        raise AssertionError("Serialized map budget failed")
    return planner, writer, {
        **multi.map_cost, "wsp": learned, "interpreter": summary.backend, "interpreter_ms": round(elapsed_ms, 2),
        "total_ms": round(multi.map_cost["total_ms"] + learned["elapsed_ms"] + elapsed_ms, 2),
        "llm_calls": summary.usage.get("attempts", 1), "llm_model": summary.model,
        "usage": summary.usage, "fallback_used": summary.fallback_used, "llm_error": summary.error,
        "candidate_regions": [r["region_id"] for r in raw.consensus_regions],
        "interpreted_text_visible_to_planner": bool(body.get("summary")),
    }


def prepare_pair(world, meter, task, first, invoke):
    state = MatchedEpisode("search", world, world.embed, meter)
    authority = (None,) if AUTHORITY_QUERY.search(task["question"]) else ()
    for index, query in enumerate(first):
        guard()
        state.evidence_cap = READ_CAPS[index]
        state.search_and_read(query, 2, authority if index == 0 else ())
    blind = queries("followup_blind", task["question"], first, {"available_evidence": state.evidence()}, invoke)
    guard()
    state.evidence_cap = READ_CAPS[3]
    state.search_and_read(blind[0], 3)
    return {"prefix": state, "blind": blind}


def select_followups(blind, guided, initial):
    occupied = {q.casefold() for q in (*initial, blind[0])}
    picked = [(blind[0], "protected")]
    for query in guided:
        key = query.casefold()
        if key not in occupied:
            picked.append((query, "atlas"))
            occupied.add(key)
        if len(picked) == 3:
            return picked
    for query in blind[1:]:
        if query.casefold() not in {q.casefold() for q, _ in picked}:
            picked.append((query, "blind"))
        if len(picked) == 3:
            return picked
    raise AssertionError("The blind planner did not provide three follow-ups")


def run_episode(arm, world, atlas, meter, task, first, directory, *, transport,
                writer_model, summarizer, prefix, blind, improver):
    started = monotonic()
    directory.mkdir()
    state = replace(prefix, opened=prefix.opened.copy(), trace=prefix.trace.copy(), seen=prefix.seen.copy())
    planner = writer_map = None
    map_cost = {}
    requests = {}

    def invoke(stage, prompt, schema):
        guard()
        expected = {"followup_atlas": planner, "final": writer_map}[stage]
        payload = json.loads(prompt[prompt.rindex("\n") + 1:])
        if payload.get("orientation") != expected:
            raise AssertionError(f"Serialized {stage} map exposure mismatch")
        requests[stage] = {"prompt_sha256": sha256(prompt.encode()).hexdigest(),
                           "map_sha256": sha256(encode(expected).encode()).hexdigest() if expected else None,
                           "prompt_tokens": meter(prompt)}
        return transport(writer_model, prompt, directory / f"{stage}.json", max_cost=.15, schema=schema)

    guided = []
    if arm == "atlas_then_search":
        planner, writer_map, map_cost = learned_map(atlas, task["question"], first, improver, meter)
        try:
            guided = queries("followup_atlas", task["question"], [*first, blind[0]], {
                "available_evidence": state.evidence(), "orientation": planner, "guidance": MAP_PLANNER,
            }, invoke)
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
            map_cost["planner_fallback"] = type(error).__name__
    steps = select_followups(blind, guided, first)
    for (query, _), cap in zip(steps[1:], READ_CAPS[4:], strict=True):
        guard()
        state.evidence_cap = cap
        state.search_and_read(query, 3)

    final = f"{FINAL}\n{WRITER_CHECK}"
    request = {"question": task["question"], "opened_evidence": state.evidence()}
    if writer_map:
        final = f"{final}\n{MAP_WRITER}"
        request["orientation"] = writer_map
    if finish := task.get("finish"):
        raw, extra = finish(invoke, final, request, state)
    else:
        raw = invoke("final", final + "\n" + encode(request), ANSWER_SCHEMA)["answer"]
        extra = {}
    answer, citations, issues = normalize_answer(raw, state)
    if "M01" in answer:
        issues.append("M01")
    if state.calls != CALL_CAP or state.spent > EVIDENCE_CAP or state.verified_bytes > SOURCE_BYTE_CAP:
        raise AssertionError("Matched search contract failed")
    delivered = state.seen
    return {
        "answer": answer, "initial": first, "followup": [query for query, _ in steps],
        "followup_origin": [origin for _, origin in steps], "blind_followup": blind, "guided_candidates": guided,
        "citations": citations, "citation_issues": issues, "opened": state.evidence(), "rows": sorted(delivered),
        "map": writer_map, "planner_map": planner, "map_cost": map_cost, "request_receipts": requests,
        "atlas_snapshot": {"path": str(atlas.atlas_dir), "corpus_id": atlas.corpus_id, "pin": atlas.pin},
        "map_tokens": meter(encode(writer_map)) if writer_map else 0,
        "prompt_replay_map_tokens": sum(meter(encode(item)) for item in (planner, writer_map) if item),
        "tool_trace": state.trace, "calls": state.calls, "verified_bytes": state.verified_bytes,
        "delivered_tokens": state.spent, "wall_seconds": monotonic() - started,
        "writer_visible_map_sha256": requests["final"]["map_sha256"],
        "needs": {
            need["label"]: any(set(option) <= delivered for option in need["alternatives"])
            if need["alternatives"] else None for need in task.get("needs", [])
        },
        **(task["measure"](state, citations) if "measure" in task else {}),
        **extra,
    }


def validate_panel(rows, panel, spec):
    historical = ITER2 if panel in PANEL_NAMES[:4] else STORE / "atlas-iter2-20261201j"
    expected = {(row["world"], row["task"]) for row in read(historical / panel / "result.json")["results"]
                if panel != "stage0" or row["world"] in spec["stage0_corpora"]}
    pairs = {}
    for row in rows:
        key = row["world"], row["task"]
        if row["arm"] in pairs.setdefault(key, {}):
            raise AssertionError(f"Duplicate episode {key}")
        pairs[key][row["arm"]] = row
    if len(pairs) != spec["panel_counts"][panel] or pairs.keys() != expected:
        raise AssertionError(f"Roster diverged from iteration 2 for {panel}: {pairs.keys() ^ expected}")
    guided_opens = 0
    for key, pair in pairs.items():
        if set(pair) != set(ARMS) or any("answer" not in row for row in pair.values()):
            raise AssertionError(f"Incomplete episode pair {key}")
        blind, atlas = (pair[arm] for arm in ARMS)
        for row in (blind, atlas):
            spent = [step["used_evidence_tokens"] for step in row["tool_trace"] if step["tool"] == "open"]
            if any(total > cap for total, cap in zip(spent, spec["evidence_stage_caps"], strict=True)):
                raise AssertionError(f"Evidence was not reserved for the guided tail at {key}")
        if blind["tool_trace"][:8] != atlas["tool_trace"][:8]:
            raise AssertionError(f"Protected search diverged at {key}")
        if blind["writer_visible_map_sha256"] or not atlas["writer_visible_map_sha256"]:
            raise AssertionError(f"Writer map exposure violated at {key}")
        if atlas["map_cost"]["bytes_read_from_text"] or not atlas["map_cost"]["wsp"]["region_scorer_applied"]:
            raise AssertionError(f"WSP feasibility failed at {key}")
        if not atlas["map_cost"]["interpreted_text_visible_to_planner"]:
            raise AssertionError(f"Clean interpretation was not delivered to the planner at {key}")
        if not atlas["request_receipts"].get("followup_atlas", {}).get("map_sha256"):
            raise AssertionError(f"Planner map exposure failed at {key}")
        if not any(origin == "atlas" for origin in atlas["followup_origin"]):
            raise AssertionError(f"Atlas provided no guided query at {key}")
        guided_opens += sum(len(open_step["delivered"]) for origin, open_step in
                            zip(atlas["followup_origin"], atlas["tool_trace"][7::2], strict=True)
                            if origin == "atlas")
    if guided_opens == 0:
        raise AssertionError(f"No Atlas-guided query delivered evidence on {panel}")


def grade(directory, panel, workers, spec):
    result_path = directory / panel / "result.json"
    data = read(result_path)
    validate_panel(data["results"], panel, spec)
    rule = (
        "Substantive conclusions require verified evidence. Credit an explicit and warranted scoped "
        "abstention. A source header or cross-reference cannot prove an unquoted rule."
    )
    items, meta = [], {}
    for row in data["results"]:
        key = f"iter3:{panel}:{row['key']}"
        answer = re.sub(r"\[?\bM01\b\]?", "[unverified source]", row["answer"])
        items.append({"id": key, "arm": f"iter3-{row['arm']}", "question": row["question"],
                      "answer": answer, "citations": row["citations"], "source_evidence": row["packet"],
                      "rubric": rule + ("\n" + row["rubric"] if row.get("rubric") else "")})
        meta[key] = {"iteration": 3, "panel": panel, **{k: row[k] for k in
                     ("task", "world", "arm", "delivered_tokens", "map_tokens", "citation_issues")}}
    output = directory / f"grade-{panel}"
    output.mkdir()
    write(output / "FREEZE.json", {"files": {str(path): digest(path) for path in
          (Path(__file__), Path(grader.__file__), result_path, directory / "FREEZE.json")},
          "grader": grader.MODEL, "rubric": rule, "batch_size": 6, "count": len(items)})
    grades = grader.grade_answers(items, batch_size=6, max_workers=workers, receipts_dir=output / "receipts")
    for row in grades["grades"]:
        row.update(meta[row["id"]])
    write(output / "graded.json", grades)
    return len(grades["grades"]) == len(items)


@contextmanager
def evaluation_resources(spec):
    if spec["device"] == "cpu":
        from astra.tools.cpu_lock import release_cpu_lock, try_acquire_cpu_lock

        deadline = monotonic() + 300
        # This path measures answer quality, not CPU-vs-GPU timing.
        while not try_acquire_cpu_lock("atlas_iter3_cpu_development", allow_gpu_overlap=True,
                                       reap_stale=False, timeout=5):
            if monotonic() >= deadline:
                raise TimeoutError("CPU lock was unavailable")
            sleep(5)
        try:
            admit(spec["host_gb"])
            yield
        finally:
            release_cpu_lock()
        return

    if not os.environ.get("ASTRA_QUEUE_OUTCOME"):
        raise ValueError("CUDA runs require the Astra main GPU queue")
    from astra.tools.gpu_guard import gpu_guard
    from astra.tools.thermal_guard import thermal_pace

    admit(spec["host_gb"])
    thermal_pace(target_c=82, sync_cuda=False)
    with gpu_guard(spec["vram_gb"], "atlas_iter3", host_gb=spec["host_gb"]):
        yield
    thermal_pace(target_c=82, sync_cuda=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run", "grade"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--config", default=CONFIG, type=Path)
    parser.add_argument("--panel", choices=PANEL_NAMES)
    parser.add_argument("--freeze-sha")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="Choose search and Atlas encoders before freezing.")
    parser.add_argument("--allow-icici-cloud", action="store_true",
                        help="Freeze a one-run owner-authorized exception for the two ICICI slices.")
    args = parser.parse_args()
    directory = checked_path(args.directory, STORE, must_exist=args.phase != "freeze")
    if args.phase == "freeze":
        if args.device == "cpu" and args.allow_icici_cloud:
            parser.error("The full ICICI backend needs a CUDA freeze")
        freeze(directory, args.config, allow_icici_cloud=args.allow_icici_cloud, device=args.device)
        return
    if not args.panel or not args.freeze_sha:
        parser.error("A panel and its generation freeze are required")
    spec = verify(directory, args.freeze_sha)
    if args.panel == "icici" and not spec["allow_icici_cloud"]:
        parser.error("The ICICI benchmark is local-only for this freeze")
    if args.phase == "grade":
        raise SystemExit(0 if grade(directory, args.panel, args.workers, spec) else 1)

    if args.panel != "stage0" and not (directory / "stage0" / "CHECKPOINT.json").is_file():
        raise ValueError("Stage 0 feasibility must pass before development generation")
    out = directory / args.panel
    with evaluation_resources(spec):
        improver = MapImprover.from_config(spec["config"])
        if not improver.projectors or not improver.region_scorer or not improver.term_scorer:
            raise ValueError("Arm 1 must load its promoted projectors, usefulness scorer and term selector")
        execute(out, args.panel, worlds.groups(args.panel, directory, spec), "hydrogen",
                spec["writers"][args.panel], episode_runner=partial(run_episode, improver=improver),
                prepare_pair=prepare_pair)
    if spec["device"] == "cuda":
        Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text(f"ran {out / 'result.json'}\n", encoding="utf-8")
    rows = read(out / "result.json")["results"]
    validate_panel(rows, args.panel, spec)
    write(out / "CHECKPOINT.json", {"stage": args.panel, "rows": len(rows), "passed": True,
                                   "freeze": args.freeze_sha, "result_sha256": digest(out / "result.json")})


if __name__ == "__main__":
    main()
