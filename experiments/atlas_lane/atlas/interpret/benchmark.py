"""Frozen 20-task Phase-A benchmark across Stage 0, RFC, and ICICI for A/atlas/interpret/.

Subcommands:
  prepare   - Verify prebuilt persisted atlases, extract all 20 latent RegionEvidenceBundles
              (strictly 0 raw text bytes read), write bundles.json under
              C:/Users/devan/lsr_atlas_data/atlas_interpret_v1/, and freeze
              A/atlas/interpret/FREEZE.json with SHA-256 digests.
  run-cloud - Verify FREEZE.json and run `deterministic`, `hydrogen`, and `neon` interpreters.
  grade     - Verify FREEZE.json and every arm's completeness/provenance, run blind shuffled
              Hydrogen map grading (distinct tasks per batch), and write summary.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

LSR_ROOT = Path("C:/Users/devan/Projects/Latent-Space-Reasoning-rr")
if str(LSR_ROOT) not in sys.path:
    sys.path.insert(0, str(LSR_ROOT))

from experiments.atlas_lane import atlas as atlas_mod
from experiments.atlas_lane.atlas.safety import (
    atomic_write_json,
    bytes_sha256,
    checked_path,
    file_sha256,
    read_json,
    read_verified_bytes,
    utc_now,
)
from experiments.atlas_lane.atlas.interpret.backends import (
    AgyInterpreter,
    DeterministicInterpreter,
    HYDROGEN_MODEL,
    LOCAL_QWEN_SPECS,
    NEON_MODEL,
)
from experiments.atlas_lane.atlas.interpret.grade_maps import grade_maps
from experiments.atlas_lane.atlas.interpret.local_gpu import load_verified_freeze_and_bundles
from experiments.atlas_lane.atlas.interpret.records import RegionEvidenceBundle, extract_bundle_from_atlas

HERE = Path(__file__).resolve().parent
DATA_ROOT = Path("C:/Users/devan/lsr_atlas_data/atlas_interpret_v1")
ATLAS_V1 = Path("C:/Users/devan/lsr_atlas_data/atlas_v1")
E2E0_FINAL = Path("C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-final-20261201")
FREEZE_PATH = HERE / "FREEZE.json"

# Exactly 20 distinct development tasks across Stage 0 (5), RFC (5), and ICICI (10), zero overlap.
BENCHMARK_ROSTER: list[dict[str, Any]] = [
    # --- Stage 0 (5 tasks) ---
    {"task_id": "stage0/dolphin_alex/alex/015", "stage": "stage0", "e2e_stage": "stage0", "e2e_panel": "dolphin_alex", "e2e_task": "alex/015", "atlas_key": "dolphin_alex", "pin": None},
    {"task_id": "stage0/dolphin_alex/alex/032", "stage": "stage0", "e2e_stage": "stage0", "e2e_panel": "dolphin_alex", "e2e_task": "alex/032", "atlas_key": "dolphin_alex", "pin": None},
    {"task_id": "stage0/musique_eval80/2hop__647996_551681", "stage": "stage0", "e2e_stage": "stage0", "e2e_panel": "musique_eval80", "e2e_task": "2hop__647996_551681", "atlas_key": "musique_dev_full", "pin": None},
    {"task_id": "stage0/musique_eval80/2hop__776377_857193", "stage": "stage0", "e2e_stage": "stage0", "e2e_panel": "musique_eval80", "e2e_task": "2hop__776377_857193", "atlas_key": "musique_dev_full", "pin": None},
    {"task_id": "stage0/icici_rehearsal/24", "stage": "stage0", "e2e_stage": "stage0", "e2e_panel": "icici_rehearsal", "e2e_task": "24", "atlas_key": "icici_full", "pin": None},
    # --- RFC revision lifecycle (5 tasks) ---
    {"task_id": "rfc/G0", "stage": "rfc", "e2e_stage": "stage1", "e2e_panel": "G0", "e2e_task": "G0", "atlas_key": "rfc_g0", "pin": None},
    {"task_id": "rfc/historical-G0", "stage": "rfc", "e2e_stage": "stage1", "e2e_panel": "G0", "e2e_task": "historical-G0", "atlas_key": "rfc_g0", "pin": None},
    {"task_id": "rfc/G2-role", "stage": "rfc", "e2e_stage": "stage1", "e2e_panel": "G2", "e2e_task": "G2-role", "atlas_key": "rfc_http_cache", "pin": "360a30fba98f"},
    {"task_id": "rfc/G4", "stage": "rfc", "e2e_stage": "stage1", "e2e_panel": "G4", "e2e_task": "G4", "atlas_key": "rfc_http_cache", "pin": "9d8999a0a5a3"},
    {"task_id": "rfc/G5", "stage": "rfc", "e2e_stage": "stage1", "e2e_panel": "G5", "e2e_task": "G5", "atlas_key": "rfc_http_cache", "pin": "8cadc8a4197a"},
    # --- Full ICICI (10 tasks; strictly disjoint from stage0/icici_rehearsal/24) ---
    {"task_id": "icici/q01", "stage": "icici", "e2e_stage": "icici", "e2e_panel": "icici_full", "e2e_task": "icici/q01", "atlas_key": "icici_full", "pin": None},
    {"task_id": "icici/q03", "stage": "icici", "e2e_stage": "icici", "e2e_panel": "icici_full", "e2e_task": "icici/q03", "atlas_key": "icici_full", "pin": None},
    {"task_id": "icici/q06", "stage": "icici", "e2e_stage": "icici", "e2e_panel": "icici_full", "e2e_task": "icici/q06", "atlas_key": "icici_full", "pin": None},
    {"task_id": "icici/q07", "stage": "icici", "e2e_stage": "icici", "e2e_panel": "icici_full", "e2e_task": "icici/q07", "atlas_key": "icici_full", "pin": None},
    {"task_id": "icici/q08", "stage": "icici", "e2e_stage": "icici", "e2e_panel": "icici_full", "e2e_task": "icici/q08", "atlas_key": "icici_full", "pin": None},
    {"task_id": "icici/q11", "stage": "icici", "e2e_stage": "icici", "e2e_panel": "icici_full", "e2e_task": "icici/q11", "atlas_key": "icici_full", "pin": None},
    {"task_id": "icici/q16", "stage": "icici", "e2e_stage": "icici", "e2e_panel": "icici_full", "e2e_task": "icici/q16", "atlas_key": "icici_full", "pin": None},
    {"task_id": "icici/q19", "stage": "icici", "e2e_stage": "icici", "e2e_panel": "icici_full", "e2e_task": "icici/q19", "atlas_key": "icici_full", "pin": None},
    {"task_id": "icici/q23", "stage": "icici", "e2e_stage": "icici", "e2e_panel": "icici_full", "e2e_task": "icici/q23", "atlas_key": "icici_full", "pin": None},
    {"task_id": "icici/q33", "stage": "icici", "e2e_stage": "icici", "e2e_panel": "icici_full", "e2e_task": "icici/q33", "atlas_key": "icici_full", "pin": None},
]


def _load_e2e_phrasings() -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[str, str]]:
    """Extract ONLY question + initial 3-4 task phrasings from pinned E2E-0 receipts (no answers/evidence)."""
    lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    source_hashes: dict[str, str] = {}
    for st in ("stage0", "stage1", "icici"):
        res_p = checked_path(E2E0_FINAL / st / "result.json", must_exist=True)
        ji_p = checked_path(E2E0_FINAL / st / "judge-items.json", must_exist=True)
        res_raw = read_verified_bytes(res_p)
        ji_raw = read_verified_bytes(ji_p)
        source_hashes[str(res_p.resolve())] = bytes_sha256(res_raw)
        source_hashes[str(ji_p.resolve())] = bytes_sha256(ji_raw)
        res = json.loads(res_raw.decode("utf-8"))
        ji = json.loads(ji_raw.decode("utf-8"))
        for r in res["results"]:
            if r.get("arm") != "atlas_then_search":
                continue
            q = str((ji.get(r["key"]) or {}).get("question") or "").strip()
            init = [str(p).strip() for p in (r.get("initial") or ()) if str(p).strip()]
            lookup[(st, str(r["panel"]), str(r["task"]))] = {
                "question": q,
                "phrasings": init,
                "source_episode_key": str(r.get("key", "")),
            }
    return lookup, source_hashes


def _require_prebuilt_atlases() -> dict[str, Path]:
    """Require all 5 persisted atlases to exist BEFORE latent-only extraction starts."""
    atlas_dirs: dict[str, Path] = {
        "musique_dev_full": ATLAS_V1 / "musique_dev_full",
        "icici_full": ATLAS_V1 / "icici_full",
        "rfc_http_cache": ATLAS_V1 / "rfc_http_cache",
        "dolphin_alex": DATA_ROOT / "atlases" / "dolphin_alex",
        "rfc_g0": DATA_ROOT / "atlases" / "rfc_g0",
    }
    missing = [k for k, p in atlas_dirs.items() if not (p / "atlas.sqlite3").is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing prebuilt persisted atlases: {missing}. Build them before running prepare()."
        )
    return atlas_dirs


def prepare() -> Path:
    t0 = time.monotonic()
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    atlas_dirs = _require_prebuilt_atlases()
    e2e_lookup, e2e_hashes = _load_e2e_phrasings()

    loaded_atlases: dict[str, atlas_mod.Atlas] = {}
    atlas_pins: dict[str, str] = {}
    tasks_out: list[dict[str, Any]] = []
    seen_tids: set[str] = set()
    try:
        for key, path in atlas_dirs.items():
            a = atlas_mod.load(path, verify_hashes=True, verify_vectors=False, device="cpu")
            loaded_atlases[key] = a
            atlas_pins[key] = a.pin

        for i, spec in enumerate(BENCHMARK_ROSTER, 1):
            tid = spec["task_id"]
            if tid in seen_tids:
                raise ValueError(f"Duplicate task_id in BENCHMARK_ROSTER: {tid}")
            seen_tids.add(tid)
            meta = e2e_lookup[(spec["e2e_stage"], spec["e2e_panel"], spec["e2e_task"])]
            question = meta["question"]
            phrasings = list(meta["phrasings"])
            if not question:
                raise ValueError(f"Missing non-empty question for {tid}")
            if len(phrasings) < 3:
                raise ValueError(f"Expected >= 3 initial phrasings for {tid}, got {len(phrasings)}")
            a = loaded_atlases[spec["atlas_key"]]
            bundle = extract_bundle_from_atlas(
                a,
                phrasings,
                task=question,
                k_regions=4,
                max_representatives=3,
                pin=spec["pin"],
            )
            if bundle.bytes_read_from_text != 0:
                raise AssertionError(f"Non-zero text bytes read on {tid}")
            tasks_out.append(
                {
                    "task_id": tid,
                    "stage": spec["stage"],
                    "corpus_id": bundle.corpus_id,
                    "atlas_key": spec["atlas_key"],
                    "requested_pin": spec["pin"],
                    "resolved_pin": bundle.version_pin,
                    "source_episode_key": meta["source_episode_key"],
                    "question": question,
                    "phrasings": phrasings,
                    "bundle": bundle.to_dict(),
                }
            )
            print(
                f"  [prepare] {i:02d}/20 {tid}: regions={len(bundle.regions)}, "
                f"ptrs={len(bundle.valid_pointers)}, terms={len(bundle.corpus_terms)}, "
                f"encode={bundle.map_cost.get('encode_ms', 0):.0f}ms, scan={bundle.map_cost.get('scan_ms', 0):.0f}ms",
                flush=True,
            )
    finally:
        for a in loaded_atlases.values():
            a.close()

    bundles_path = DATA_ROOT / "bundles.json"
    atomic_write_json(
        bundles_path,
        {
            "created_utc": utc_now(),
            "task_count": len(tasks_out),
            "stage_counts": {
                "stage0": sum(1 for t in tasks_out if t["stage"] == "stage0"),
                "rfc": sum(1 for t in tasks_out if t["stage"] == "rfc"),
                "icici": sum(1 for t in tasks_out if t["stage"] == "icici"),
            },
            "atlas_pins": atlas_pins,
            "phrasing_source_hashes": e2e_hashes,
            "prepare_wall_s": round(time.monotonic() - t0, 2),
            "training_tokens": 0,
            "tasks": tasks_out,
        },
    )

    pinned_files = [
        HERE / "records.py",
        HERE / "prompts.py",
        HERE / "render.py",
        HERE / "backends.py",
        HERE / "local_gpu.py",
        HERE / "grade_maps.py",
        HERE / "benchmark.py",
        bundles_path,
    ]
    freeze_obj = {
        "created_utc": utc_now(),
        "protocol": "atlas_interpret_phase_a_v1",
        "task_count": len(tasks_out),
        "task_ids": [t["task_id"] for t in tasks_out],
        "arms": ["deterministic", "hydrogen", "neon", "qwen3_1.7b", "qwen3_4b"],
        "grader_model": HYDROGEN_MODEL,
        "strong_models": {"hydrogen": HYDROGEN_MODEL, "neon": NEON_MODEL},
        "local_models": {k: f"{v['repo']}@{v['revision'][:8]} ({v['quantization']})" for k, v in LOCAL_QWEN_SPECS.items()},
        "bundles_path": str(bundles_path),
        "atlas_pins": atlas_pins,
        "phrasing_source_hashes": e2e_hashes,
        "training_tokens": 0,
        "notes": (
            "20 distinct development tasks (5 Stage 0, 5 RFC lifecycle G0/hist-G0/G2-role/G4/G5, "
            "10 ICICI). stage0/icici_rehearsal/24 uses Stage 0's exact question and 3 initial phrasings "
            "against the verified canonical A/atlas icici_full build and is disjoint from the 10 ICICI tasks. "
            "Strictly 0 raw text bytes read during bundle extraction; all 5 atlases prebuilt & verified."
        ),
        "files": {str(p.resolve()): file_sha256(p) for p in pinned_files},
    }
    atomic_write_json(FREEZE_PATH, freeze_obj)
    print(f"[prepare] froze {FREEZE_PATH} sha256={file_sha256(FREEZE_PATH)[:16]}", flush=True)
    return FREEZE_PATH


def run_cloud(arms: list[str], *, workers: int = 2) -> None:
    freeze_sha, _freeze, bundles_sha, bundles_doc = load_verified_freeze_and_bundles(FREEZE_PATH)
    tasks = list(bundles_doc["tasks"])
    runs_dir = DATA_ROOT / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    for arm in arms:
        t0 = time.monotonic()
        if arm == "deterministic":
            engine: Any = DeterministicInterpreter()
            w_eff = 1
        elif arm == "hydrogen":
            engine = AgyInterpreter(backend="hydrogen", model=HYDROGEN_MODEL, max_retries=3, transport="stream_json")
            w_eff = workers
        elif arm == "neon":
            engine = AgyInterpreter(backend="neon", model=NEON_MODEL, max_retries=3, transport="stream_json")
            w_eff = workers
        else:
            raise ValueError(f"run-cloud does not run {arm!r}")

        print(f"[run-cloud] running arm={arm} ({engine.model}) across {len(tasks)} tasks (workers={w_eff})...", flush=True)

        def _one(pair: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            idx, item = pair
            bundle = RegionEvidenceBundle.from_dict(item["bundle"])
            res = engine.interpret(bundle)
            print(
                f"  [{arm}] {idx:02d}/{len(tasks)} {item['task_id']}: {res.latency_ms:.0f} ms, "
                f"{res.word_count}w, mech_pass={res.audit['mechanical_pass']}, "
                f"ptrs={res.audit['pointers_valid_count']}/{res.audit['pointers_cited_count']}",
                flush=True,
            )
            return {
                "task_id": item["task_id"],
                "stage": item["stage"],
                "corpus_id": item["corpus_id"],
                "result": res.to_dict(),
            }

        if w_eff <= 1:
            rows = [_one((i, it)) for i, it in enumerate(tasks, 1)]
        else:
            with ThreadPoolExecutor(max_workers=w_eff) as pool:
                rows = list(pool.map(_one, enumerate(tasks, 1)))

        latencies = [r["result"]["latency_ms"] for r in rows]
        wcs = [r["result"]["word_count"] for r in rows]
        payload = {
            "backend": arm,
            "model": engine.model,
            "freeze_sha256": freeze_sha,
            "bundles_sha256": bundles_sha,
            "completed_utc": utc_now(),
            "training_tokens": 0,
            "arm_wall_s": round(time.monotonic() - t0, 2),
            "latency_ms_mean": round(statistics.mean(latencies), 2),
            "latency_ms_median": round(statistics.median(latencies), 2),
            "latency_ms_p95": round(sorted(latencies)[min(len(latencies) - 1, int(0.95 * len(latencies)))], 2),
            "word_count_mean": round(statistics.mean(wcs), 1),
            "mechanical_pass_count": sum(1 for r in rows if r["result"]["audit"]["mechanical_pass"]),
            "task_count": len(rows),
            "tasks": rows,
        }
        out_path = runs_dir / f"{arm}.json"
        atomic_write_json(out_path, payload)
        print(
            f"[run-cloud] DONE {arm}: median={payload['latency_ms_median']:.0f} ms, "
            f"mech_pass={payload['mechanical_pass_count']}/{len(rows)}",
            flush=True,
        )


def _validate_arm_run(
    arm: str,
    run_doc: dict[str, Any],
    *,
    expected_freeze_sha: str,
    expected_bundles_sha: str,
    expected_stage_by_tid: dict[str, str],
) -> None:
    if run_doc.get("backend") != arm:
        raise ValueError(f"Arm {arm!r} backend mismatch: {run_doc.get('backend')!r}")
    if run_doc.get("freeze_sha256") != expected_freeze_sha:
        raise ValueError(f"Arm {arm!r} freeze_sha256 mismatch")
    if run_doc.get("bundles_sha256") != expected_bundles_sha:
        raise ValueError(f"Arm {arm!r} bundles_sha256 mismatch")
    rows = run_doc.get("tasks")
    if not isinstance(rows, list) or len(rows) != len(expected_stage_by_tid):
        raise ValueError(f"Arm {arm!r} task count mismatch: {len(rows) if isinstance(rows, list) else 'invalid'}")
    seen: set[str] = set()
    for r in rows:
        tid = str(r.get("task_id", ""))
        if tid not in expected_stage_by_tid or tid in seen:
            raise ValueError(f"Arm {arm!r} unexpected or duplicate task_id: {tid!r}")
        if r.get("stage") != expected_stage_by_tid[tid]:
            raise ValueError(f"Arm {arm!r} stage mismatch on {tid}: {r.get('stage')!r} != {expected_stage_by_tid[tid]!r}")
        res = r.get("result") or {}
        if res.get("fallback_used"):
            raise ValueError(f"Arm {arm!r} used deterministic fallback on {tid}; refusing silent fallback in scored run")
        seen.add(tid)
    if seen != set(expected_stage_by_tid.keys()):
        raise ValueError(f"Arm {arm!r} missing tasks: {sorted(set(expected_stage_by_tid) - seen)}")


def grade_all(arms: list[str], *, batch_size: int = 5, workers: int = 2, seed: int = 20261201) -> Path:
    freeze_sha, _freeze, bundles_sha, bundles_doc = load_verified_freeze_and_bundles(FREEZE_PATH)
    expected_stage_by_tid = {t["task_id"]: t["stage"] for t in bundles_doc["tasks"]}
    bundle_by_tid = {
        t["task_id"]: RegionEvidenceBundle.from_dict(t["bundle"]).to_llm_payload()
        for t in bundles_doc["tasks"]
    }
    runs_dir = DATA_ROOT / "runs"

    grade_inputs: list[dict[str, Any]] = []
    arm_runs: dict[str, dict[str, Any]] = {}
    for arm in arms:
        run_path = runs_dir / f"{arm}.json"
        if not run_path.is_file():
            raise FileNotFoundError(f"Missing run file for arm {arm!r}: {run_path}")
        run_doc = read_json(run_path)
        _validate_arm_run(
            arm,
            run_doc,
            expected_freeze_sha=freeze_sha,
            expected_bundles_sha=bundles_sha,
            expected_stage_by_tid=expected_stage_by_tid,
        )
        arm_runs[arm] = run_doc
        for row in run_doc["tasks"]:
            tid = row["task_id"]
            grade_inputs.append(
                {
                    "task_id": tid,
                    "stage": row["stage"],
                    "arm": arm,
                    "model": run_doc["model"],
                    "records": bundle_by_tid[tid],
                    "candidate_map": row["result"]["map_text"],
                }
            )

    print(f"[grade] blind-grading {len(grade_inputs)} maps ({len(arms)} arms x 20 tasks, distinct tasks/batch)...", flush=True)
    graded = grade_maps(
        grade_inputs,
        model=HYDROGEN_MODEL,
        batch_size=batch_size,
        max_workers=workers,
        seed=seed,
        receipts_dir=DATA_ROOT / "grade_receipts",
    )

    grade_lookup = {(g["arm"], g["task_id"]): g for g in graded["grades"]}
    combined_arms: dict[str, dict[str, Any]] = {}
    for arm in arms:
        run_doc = arm_runs[arm]
        rows = run_doc["tasks"]
        audits = [r["result"]["audit"] for r in rows]
        g_rows = [grade_lookup[(arm, r["task_id"])] for r in rows]
        auth_applicable = [a for a in audits if a["requires_authority_surface"]]

        by_stage: dict[str, dict[str, Any]] = {}
        for st in ("stage0", "rfc", "icici"):
            st_rows = [r for r in rows if r["stage"] == st]
            st_g = [grade_lookup[(arm, r["task_id"])] for r in st_rows]
            by_stage[st] = {
                "count": len(st_rows),
                "mean_clean": round(statistics.mean(x["clean"] for x in st_g), 2),
                "mean_accurate": round(statistics.mean(x["accurate"] for x in st_g), 2),
                "mean_useful": round(statistics.mean(x["useful"] for x in st_g), 2),
                "mean_overall": round(statistics.mean(x["overall"] for x in st_g), 2),
                "latency_ms_median": round(statistics.median(r["result"]["latency_ms"] for r in st_rows), 1),
            }

        combined_arms[arm] = {
            "model": run_doc["model"],
            "count": len(rows),
            "mean_clean": round(statistics.mean(x["clean"] for x in g_rows), 2),
            "mean_accurate": round(statistics.mean(x["accurate"] for x in g_rows), 2),
            "mean_useful": round(statistics.mean(x["useful"] for x in g_rows), 2),
            "mean_overall": round(statistics.mean(x["overall"] for x in g_rows), 2),
            "pointers_accurate_rate": round(sum(1 for x in g_rows if x["pointers_accurate"]) / len(g_rows), 3),
            "hedging_ok_rate": round(sum(1 for x in g_rows if x["hedging_ok"]) / len(g_rows), 3),
            "zero_hallucinations_rate": round(sum(1 for x in g_rows if not x["hallucinated_facts"]) / len(g_rows), 3),
            "rubric_cap_inconsistencies": sum(1 for x in g_rows if x["rubric_cap_inconsistency"]),
            "latency_ms_mean": run_doc["latency_ms_mean"],
            "latency_ms_median": run_doc["latency_ms_median"],
            "latency_ms_p95": run_doc["latency_ms_p95"],
            "word_count_mean": run_doc["word_count_mean"],
            "word_count_max": max(r["result"]["word_count"] for r in rows),
            "within_300_words_rate": round(sum(1 for a in audits if a["within_300_words"]) / len(audits), 3),
            "ends_cleanly_rate": round(sum(1 for a in audits if a["ends_cleanly"]) / len(audits), 3),
            "sections_in_order_rate": round(sum(1 for a in audits if a["sections_in_order"]) / len(audits), 3),
            "zero_hallucinated_ptrs_rate": round(sum(1 for a in audits if a["zero_hallucinated_pointers"]) / len(audits), 3),
            "authority_surfaced_rate": (
                round(sum(1 for a in auth_applicable if a["authority_surfaced_ok"]) / len(auth_applicable), 3)
                if auth_applicable
                else None
            ),
            "authority_applicable_count": len(auth_applicable),
            "mechanical_pass_rate": round(sum(1 for a in audits if a["mechanical_pass"]) / len(audits), 3),
            "peak_cuda_reserved_gb": run_doc.get("peak_cuda_reserved_gb"),
            "guard_peak_global_gpu_gb": run_doc.get("guard_peak_global_gpu_gb"),
            "load_ms": run_doc.get("load_ms"),
            "by_stage": by_stage,
        }

    paired: dict[str, dict[str, dict[str, int]]] = {}
    task_ids = [t["task_id"] for t in bundles_doc["tasks"]]
    for ref_arm in [a for a in ("hydrogen", "neon", "deterministic") if a in combined_arms]:
        paired[ref_arm] = {}
        for arm in arms:
            if arm == ref_arm:
                continue
            w = t_cnt = l = 0
            for tid in task_ids:
                da = grade_lookup[(arm, tid)]["overall"] - grade_lookup[(ref_arm, tid)]["overall"]
                if da > 0:
                    w += 1
                elif da < 0:
                    l += 1
                else:
                    t_cnt += 1
            paired[ref_arm][arm] = {"wins": w, "ties": t_cnt, "losses": l}

    summary_path = DATA_ROOT / "summary.json"
    atomic_write_json(
        summary_path,
        {
            "created_utc": utc_now(),
            "freeze_sha256": freeze_sha,
            "bundles_sha256": bundles_sha,
            "grader_model": HYDROGEN_MODEL,
            "grading_wall_seconds": graded["wall_seconds"],
            "training_tokens": 0,
            "arms": combined_arms,
            "paired_vs_ref": paired,
            "grades": graded["grades"],
        },
    )
    print(f"[grade] wrote {summary_path}", flush=True)
    for arm, st in combined_arms.items():
        print(
            f"  {arm:14s} | clean={st['mean_clean']:4.2f} acc={st['mean_accurate']:4.2f} "
            f"use={st['mean_useful']:4.2f} overall={st['mean_overall']:4.2f} | "
            f"med={st['latency_ms_median']:7.1f}ms | wc={st['word_count_mean']:5.1f} (max {st['word_count_max']}) | "
            f"mech={st['mechanical_pass_rate']*100:5.1f}%",
            flush=True,
        )
    return summary_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Frozen 20-task Phase-A benchmark for A/atlas/interpret/")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    p_cloud = sub.add_parser("run-cloud")
    p_cloud.add_argument("--arms", nargs="+", default=["deterministic", "hydrogen", "neon"])
    p_cloud.add_argument("--workers", type=int, default=2)
    p_grade = sub.add_parser("grade")
    p_grade.add_argument("--arms", nargs="+", default=["deterministic", "hydrogen", "neon", "qwen3_1.7b", "qwen3_4b"])
    p_grade.add_argument("--batch-size", type=int, default=5)
    p_grade.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        prepare()
    elif args.cmd == "run-cloud":
        run_cloud(args.arms, workers=args.workers)
    elif args.cmd == "grade":
        grade_all(args.arms, batch_size=args.batch_size, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
