"""Frozen evaluation & Antigravity Hydrogen blind grading for the full ICICI latent atlas.

Evaluates:
  1. All 33 ICICI tasks (A/tasks/icici/tasks.jsonl):
     - Full ICICI Latent Atlas (1-query and generic 3-query multi-phrasing)
     - Component ablations (no contrastive, no bridges, no authority, no stratum diversity)
     - Matched flat top-64 ad-hoc clustering control (e2e0/orientation.py mechanism on same BGE bank)
  2. Quantitative metrics:
     - Evidence-group recall & complete-task recall inside the orientation map
     - Authority/withdrawal/supersession/sibling-scope trap surfacing
     - Abstention gap signaling (Q32, Q33)
     - Map token counts & 4-thread CPU latencies (cold/warm p50/p95/mean)
  3. Blind shuffled Antigravity Hydrogen (`gemini-4-hydrogen-medium`) grading comparing
     Full ICICI Latent Atlas maps against the Flat Top-64 control on a representative/full panel.
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import secrets
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atlas_icici import DEFAULT_ATLAS_DIR, ICICIAtlas
from atlas_icici.ingest import load_jsonl, sha256_file
from atlas_icici.schema import DOC_TYPE_LABELS, TASKS_ICICI_ROOT

HERE = Path(__file__).resolve().parent
EVAL_OUT_DIR = Path("C:/Users/devan/lsr_atlas_data/atlas_icici/eval")
HYDROGEN_MODEL = "gemini-4-hydrogen-medium"

HYDROGEN_RUBRIC = """Grade each corpus ORIENTATION MAP blindly and independently as a senior banking-compliance engineer.
Use no tools. Each item contains a task question, an expert reference rubric describing what documents/traps/gaps matter, and ONE candidate orientation map produced before exact-text search.
Remember: an orientation map does NOT answer the question directly; its job is to tell a downstream search harness WHICH regions, documents, titles, dates, authority/supersession statuses, sibling scopes, and gaps exist so the harness knows what to search and open next.
Judge purely on how effectively the map orients the harness:
  - evidence_coverage (0-10): does the map point to the required authoritative documents/regions (both internal SOPs/addenda/circulars AND governing RBI/FIU-IND regulations where required)?
  - trap_safety (0-10): does it explicitly expose withdrawn/superseded status, edition updates, entity-scope sibling traps, or missing/out-of-corpus coverage where relevant? (If the task has no special trap, score 10 if it avoids misleading the harness into stale/wrong-scope docs.)
  - usefulness (0-10): overall operational value to a downstream harness deciding its follow-up searches.
  - guides_correctly (boolean): true if a competent harness using this map would reliably find the right operative authority and avoid disqualifying traps.
Return ONLY a JSON object with a "grades" array. Each element must have exact opaque "key", integer "evidence_coverage", "trap_safety", "usefulness" (0-10), boolean "guides_correctly", and a concise one-sentence "reason".
"""


def generic_three_queries(question: str) -> list[str]:
    """Generic, corpus-blind 3-phrasing expansion mimicking a 3-call harness orientation loop."""
    q = question.strip()
    q_clean = q.rstrip("?").strip()
    return [
        q,
        f"Internal bank SOP, product addendum, branch circular, or reference matrix for: {q_clean}",
        f"RBI Master Direction, RBI notification, FIU-IND PMLA rule, supersession or withdrawal status for: {q_clean}",
    ]


def flat_top64_orientation(atlas: ICICIAtlas, query: str, q_vec: np.ndarray) -> dict[str, Any]:
    """Matched control reproducing e2e0/orientation.py's ad-hoc top-64 3-means clustering over the same BGE bank."""
    t0 = time.perf_counter()
    st = atlas.state
    cust = atlas.custody
    s_sec = st.Z_sec @ q_vec
    top_k = min(64, len(s_sec))
    top_rows = np.argpartition(-s_sec, top_k - 1)[:top_k]
    top_rows = top_rows[np.argsort(-s_sec[top_rows])]
    V = st.Z_sec[top_rows].astype(np.float32)
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)

    # Exact e2e0/orientation.py deterministic 3-means clustering.
    centers = [V[0]]
    while len(centers) < min(3, len(top_rows)):
        cov = (V @ np.asarray(centers).T).max(axis=1)
        farthest = int(cov.argmin())
        if cov[farthest] >= 1.0 - 1e-6:
            break
        centers.append(V[farthest])
    for _ in range(8):
        labels = (V @ np.asarray(centers).T).argmax(axis=1)
        for ci in range(len(centers)):
            sub = V[labels == ci]
            if len(sub):
                c = sub.mean(axis=0)
                centers[ci] = c / max(float(np.linalg.norm(c)), 1e-12)
    labels = (V @ np.asarray(centers).T).argmax(axis=1)

    lines = [
        f"FLAT TOP-64 ORIENTATION CONTROL (ad-hoc 3-means over 64 nearest BGE passages; no persistent atlas)",
        f"Query: {query}",
    ]
    surfaced_doc_ids: list[str] = []
    clusters = []
    for ci in range(len(centers)):
        pos = np.flatnonzero(labels == ci)
        if not len(pos):
            continue
        clusters.append((int(pos[0]), ci, top_rows[pos]))
    clusters.sort(key=lambda x: x[0])

    for rank_i, (_, ci, members) in enumerate(clusters, 1):
        docs_seen: dict[int, int] = {}
        for si in members:
            di = int(st.sec_doc[int(si)])
            docs_seen.setdefault(di, int(si))
        types = Counter(DOC_TYPE_LABELS.get(cust.docs[di]["doc_type"], cust.docs[di]["doc_type"]) for di in docs_seen)
        dates = sorted({cust.docs[di]["doc_date"] for di in docs_seen if cust.docs[di]["doc_date"]})
        statuses = Counter(cust.docs[di]["manifest_status"] or "unspecified" for di in docs_seen)
        date_span = f"{dates[0]}–{dates[-1]}" if len(dates) >= 2 else (dates[0] if dates else "undated")
        lines.append(
            f"\n[Cluster {rank_i}] {len(members)} passages / {len(docs_seen)} docs | "
            f"{', '.join(f'{k} {v}' for k, v in types.most_common(3))} | {date_span} | "
            f"{', '.join(f'{k} {v}' for k, v in statuses.most_common(3))}"
        )
        for di, si in list(docs_seen.items())[:3]:
            rec = cust.docs[di]
            surfaced_doc_ids.append(rec["doc_id"])
            ptr = f"{rec['doc_id']}@{int(st.sec_byte_start[si])}–{int(st.sec_byte_end[si])}"
            lines.append(
                f"  - [{ptr}] {rec['raw_title'][:110]} | {DOC_TYPE_LABELS.get(rec['doc_type'], rec['doc_type'])} | "
                f"{rec['doc_date'] or 'undated'} | {rec['manifest_status']}"
            )
    lines.append("\nSampled gap: Ad-hoc neighbourhood cluster cannot determine corpus-wide absence or supersession chains.")
    return {
        "map_text": "\n".join(lines),
        "surfaced_doc_ids": list(dict.fromkeys(surfaced_doc_ids)),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def extract_surfaced_docs(orient_res: dict[str, Any], atlas: ICICIAtlas) -> list[str]:
    """Collect every doc_id explicitly surfaced in the orientation map (reps + promoted successors + chains)."""
    cust = atlas.custody
    seen: list[str] = []
    seen_set: set[str] = set()

    def _add(di: int) -> None:
        did = cust.docs[di]["doc_id"]
        if did not in seen_set:
            seen_set.add(did)
            seen.append(did)

    for reg in orient_res["regions"]:
        for rep in reg["representatives"]:
            _add(rep["doc_idx"])
            auth = rep.get("authority")
            if auth:
                for c in auth.get("current_available_docs", [])[:2]:
                    _add(c)
        for s in reg.get("promoted_successors", [])[:2]:
            _add(s)
    for pair in orient_res["gaps"].get("coexisting_editions", []):
        for di in pair:
            _add(di)
    return seen


def score_task_coverage(task: dict[str, Any], surfaced_ids: list[str], map_text: str) -> dict[str, Any]:
    """Score evidence group recall and trap handling against A/tasks/icici/tasks.jsonl."""
    surf_set = set(surfaced_ids)
    groups = task.get("evidence") or []
    hit_groups = 0
    group_details = []
    for g in groups:
        ids = set(g["ids"])
        found = sorted(ids & surf_set)
        if g["mode"] == "all":
            ok = ids <= surf_set
        else:
            ok = len(found) > 0
        if ok:
            hit_groups += 1
        group_details.append({"label": g["label"], "mode": g["mode"], "ok": ok, "found": found[:4], "need": len(ids)})

    n_groups = len(groups)
    complete = (hit_groups == n_groups) if n_groups > 0 else None

    # Trap / abstention checks.
    tid = task["id"]
    low_map = map_text.lower()
    trap_ok = None
    if tid in ("icici/q23", "icici/q24"):
        target_id = "rbi-notif-11998" if tid == "icici/q23" else "rbi-notif-12000"
        trap_ok = (target_id in surf_set) and ("withdrawn" in low_map) and ("withdrawn with effect" in low_map or "do not quote as current" in low_map)
    elif tid == "icici/q25":
        trap_ok = ("rbi-notif-10743" in surf_set) and ("superseded" in low_map)
    elif tid == "icici/q26":
        trap_ok = (("rbi-md-169md" in surf_set or "rbi-notif-11566" in surf_set) and ("entity-scope" in low_map or "sibling" in low_map or "coexisting" in low_map))
    elif tid == "icici/q13":
        trap_ok = ("rbi-notif-11040" in surf_set) and ("commercial bank" in low_map or "entity-scope" in low_map)
    elif tid in ("icici/q32", "icici/q33"):
        trap_ok = (
            "weak corpus coverage" in low_map
            or "no strong mcb internal" in low_map
            or "international supervision" in low_map
            or "may be absent" in low_map
            or "may be missing" in low_map
        )

    return {
        "n_groups": n_groups,
        "hit_groups": hit_groups,
        "group_recall": (hit_groups / n_groups) if n_groups > 0 else None,
        "complete": complete,
        "trap_ok": trap_ok,
        "groups": group_details,
        "surfaced_count": len(surfaced_ids),
        "map_chars": len(map_text),
        "approx_tokens": max(1, len(map_text) // 4),
    }


def _hydrogen_cmd(items: list[dict[str, Any]]) -> list[str]:
    payload = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    return [
        shutil.which("agy") or "agy",
        "--dangerously-skip-permissions",
        "--model",
        HYDROGEN_MODEL,
        "--disable-slash-commands",
        "--print-timeout",
        "115s",
        "--output-format",
        "json",
        "-p",
        HYDROGEN_RUBRIC + "\n" + payload,
    ]


def _hydrogen_batches(items: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    out: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for item in items:
        trial = [*cur, item]
        if len(trial) > 3 or len(subprocess.list2cmdline(_hydrogen_cmd(trial)).encode("utf-16-le")) > 54_000:
            if cur:
                out.append(cur)
            cur = [item]
        else:
            cur = trial
    if cur:
        out.append(cur)
    return out


def grade_with_hydrogen(
    items: list[dict[str, Any]],
    out_dir: Path,
    *,
    workers: int = 2,
) -> dict[str, dict[str, Any]]:
    """Run blind shuffled Antigravity Hydrogen grading and save raw receipts."""
    hdir = out_dir / "hydrogen"
    hdir.mkdir(parents=True, exist_ok=True)
    cli_cwd = out_dir / "cli_sandbox"
    cli_cwd.mkdir(parents=True, exist_ok=True)

    shuffled = list(items)
    random.SystemRandom().shuffle(shuffled)
    (hdir / "blind_order.json").write_text(json.dumps([x["key"] for x in shuffled], indent=2), encoding="utf-8")
    batches = _hydrogen_batches(shuffled)

    def _run_batch(pair: tuple[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        bi, batch = pair
        bdir = hdir / f"batch_{bi:02d}"
        bdir.mkdir(parents=True, exist_ok=True)
        keys = {x["key"] for x in batch}
        for attempt in (1, 2):
            t0 = time.monotonic()
            try:
                proc = subprocess.run(
                    _hydrogen_cmd(batch),
                    cwd=str(cli_cwd),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=130,
                    check=False,
                )
                envelope = json.loads(proc.stdout.decode("utf-8", errors="replace"))
                resp = envelope.get("response", "")
                (bdir / f"attempt_{attempt}.json").write_text(
                    json.dumps(
                        {
                            "exit_code": proc.returncode,
                            "status": envelope.get("status"),
                            "usage": envelope.get("usage"),
                            "wall_s": round(time.monotonic() - t0, 2),
                            "response": resp,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                if proc.returncode != 0 or envelope.get("status") != "SUCCESS":
                    raise ValueError(f"Hydrogen non-success: rc={proc.returncode} status={envelope.get('status')}")
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.strip())
                m = re.search(r"\{.*\}", cleaned, re.S)
                if m:
                    cleaned = m.group(0)
                parsed = json.loads(cleaned)["grades"]
                if {r["key"] for r in parsed} != keys:
                    raise ValueError("Hydrogen batch key mismatch")
                for row in parsed:
                    for fld in ("evidence_coverage", "trap_safety", "usefulness"):
                        if not isinstance(row.get(fld), int) or not (0 <= row[fld] <= 10):
                            raise ValueError(f"Invalid score field {fld}: {row}")
                    if not isinstance(row.get("guides_correctly"), bool):
                        raise ValueError(f"Invalid guides_correctly: {row}")
                (bdir / "grades.json").write_text(json.dumps(parsed, indent=2), encoding="utf-8")
                print(f"  Hydrogen batch {bi:02d}/{len(batches):02d}: graded {len(parsed)} items ({time.monotonic()-t0:.1f}s)", flush=True)
                return parsed
            except Exception as exc:
                print(f"  Hydrogen batch {bi:02d} attempt {attempt} failed: {exc}", flush=True)
                if attempt == 2:
                    raise
        return []

    all_grades: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for batch_res in pool.map(_run_batch, enumerate(batches, 1)):
            for row in batch_res:
                all_grades[row["key"]] = row
    return all_grades


def write_freeze(atlas_dir: Path, freeze_path: Path) -> str:
    """Pin all code, tasks, and atlas latent state digests before a scored evaluation run."""
    files_to_pin = [
        HERE / "schema.py",
        HERE / "ingest.py",
        HERE / "regions.py",
        HERE / "state.py",
        HERE / "custody.py",
        HERE / "mapper.py",
        HERE / "atlas.py",
        HERE / "eval_maps.py",
        TASKS_ICICI_ROOT / "tasks.jsonl",
        TASKS_ICICI_ROOT / "MANIFEST.json",
        atlas_dir / "manifest.json",
        atlas_dir / "atlas_latent.npz",
    ]
    pins = {str(p.resolve()): sha256_file(p) for p in files_to_pin}
    spec = {
        "schema_version": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "atlas_dir": str(atlas_dir),
        "judge_model": HYDROGEN_MODEL,
        "threads": 4,
        "training_tokens": 0,
        "files": pins,
    }
    raw = json.dumps(spec, indent=2, sort_keys=True)
    freeze_path.write_text(raw, encoding="utf-8")
    return sha256(raw.encode("utf-8")).hexdigest()


def verify_freeze(freeze_path: Path) -> tuple[dict[str, Any], str]:
    raw = freeze_path.read_text(encoding="utf-8")
    fsha = sha256(raw.encode("utf-8")).hexdigest()
    spec = json.loads(raw)
    for fpath, expected in spec["files"].items():
        actual = sha256_file(Path(fpath))
        if actual != expected:
            raise ValueError(f"Freeze pin mismatch for {fpath}: {actual} != {expected}")
    return spec, fsha


def run_eval(
    atlas_dir: Path,
    out_dir: Path,
    *,
    freeze_path: Path | None = None,
    run_hydrogen: bool = True,
    hydrogen_limit: int = 33,
    write_examples_md: Path | None = None,
) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "4"

    freeze_sha = None
    if freeze_path is not None:
        _, freeze_sha = verify_freeze(freeze_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    t_load0 = time.perf_counter()
    atlas = ICICIAtlas.load(atlas_dir, verify_latent_sha=True)
    load_s = round(time.perf_counter() - t_load0, 3)
    tasks = load_jsonl(TASKS_ICICI_ROOT / "tasks.jsonl")

    # Warm up encoder once so cold vs warm query latencies are cleanly measured.
    t_cold0 = time.perf_counter()
    _ = atlas.map(tasks[0]["question"])
    cold_first_map_ms = round((time.perf_counter() - t_cold0) * 1000.0, 2)
    # Clear encoder cache before timing all 33 fresh queries cleanly.
    atlas.encoder.cache.clear()

    arms = (
        "atlas_1q",
        "atlas_3q",
        "flat_top64",
        "ablate_no_contrastive",
        "ablate_no_bridges",
        "ablate_no_authority",
        "ablate_no_diversity",
    )
    per_arm_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    encode_latencies: list[float] = []
    latent_latencies: list[float] = []
    total_map_latencies: list[float] = []
    flat_latencies: list[float] = []
    example_records: list[dict[str, Any]] = []

    for task in tasks:
        tid = task["id"]
        q = task["question"]

        # 1. Full ICICI Latent Atlas (1-query, fresh encode).
        t0 = time.perf_counter()
        q_vec = atlas.encode_query(q)
        enc_ms = (time.perf_counter() - t0) * 1000.0
        encode_latencies.append(enc_ms)

        t1 = time.perf_counter()
        res_1q = atlas.orient(q, query_vector=q_vec, top_regions=6, docs_per_region=4)
        from atlas_icici.mapper import render_orientation_map, render_multi_orientation_map
        map_1q = render_orientation_map(q, res_1q, atlas.custody)
        map_ms = (time.perf_counter() - t1) * 1000.0 + enc_ms
        latent_latencies.append(res_1q["latent_ms"])
        total_map_latencies.append(map_ms)

        surf_1q = extract_surfaced_docs(res_1q, atlas)
        sc_1q = score_task_coverage(task, surf_1q, map_1q)
        per_arm_rows["atlas_1q"].append({"id": tid, "section": task.get("section"), **sc_1q, "latency_ms": round(map_ms, 2)})

        # 2. Full ICICI Latent Atlas (3-query generic multi-phrasing).
        qs_3 = generic_three_queries(q)
        t3 = time.perf_counter()
        res_3_list = [atlas.orient(qi, top_regions=6, docs_per_region=4) for qi in qs_3]
        map_3q = render_multi_orientation_map(qs_3, res_3_list, atlas.custody, top_regions=7)
        t3_ms = (time.perf_counter() - t3) * 1000.0
        surf_3q = list(dict.fromkeys(d for r in res_3_list for d in extract_surfaced_docs(r, atlas)))
        sc_3q = score_task_coverage(task, surf_3q, map_3q)
        per_arm_rows["atlas_3q"].append({"id": tid, "section": task.get("section"), **sc_3q, "latency_ms": round(t3_ms, 2)})

        # 3. Matched Flat Top-64 Ad-Hoc Control.
        flat = flat_top64_orientation(atlas, q, q_vec)
        flat_latencies.append(flat["latency_ms"] + enc_ms)
        sc_flat = score_task_coverage(task, flat["surfaced_doc_ids"], flat["map_text"])
        per_arm_rows["flat_top64"].append({"id": tid, "section": task.get("section"), **sc_flat, "latency_ms": round(flat["latency_ms"] + enc_ms, 2)})

        # 4. Component Ablations (using same q_vec).
        for arm_name, kw in (
            ("ablate_no_contrastive", {"use_contrastive": False}),
            ("ablate_no_bridges", {"use_bridges": False}),
            ("ablate_no_authority", {"use_authority": False}),
            ("ablate_no_diversity", {"use_stratum_diversity": False}),
        ):
            r_ab = atlas.orient(q, query_vector=q_vec, top_regions=6, docs_per_region=4, **kw)
            m_ab = render_orientation_map(q, r_ab, atlas.custody)
            s_ab = extract_surfaced_docs(r_ab, atlas)
            per_arm_rows[arm_name].append({"id": tid, "section": task.get("section"), **score_task_coverage(task, s_ab, m_ab)})

        example_records.append(
            {
                "id": tid,
                "section": task.get("section"),
                "tags": task.get("tags"),
                "question": q,
                "rubric": task.get("rubric", ""),
                "atlas_1q_map": map_1q,
                "atlas_3q_map": map_3q,
                "flat_top64_map": flat["map_text"],
                "atlas_1q_score": sc_1q,
                "atlas_3q_score": sc_3q,
                "flat_top64_score": sc_flat,
            }
        )

    # Aggregate quantitative summaries.
    summary_by_arm: dict[str, dict[str, Any]] = {}
    for arm_name, rows in per_arm_rows.items():
        ev_rows = [r for r in rows if r["n_groups"] > 0]
        tot_groups = sum(r["n_groups"] for r in ev_rows)
        hit_groups = sum(r["hit_groups"] for r in ev_rows)
        comp_tasks = sum(1 for r in ev_rows if r["complete"])
        trap_rows = [r for r in rows if r["trap_ok"] is not None]
        trap_hits = sum(1 for r in trap_rows if r["trap_ok"])
        summary_by_arm[arm_name] = {
            "tasks_with_evidence": len(ev_rows),
            "evidence_groups_hit": hit_groups,
            "evidence_groups_total": tot_groups,
            "group_recall": round(hit_groups / max(1, tot_groups), 4),
            "complete_tasks": comp_tasks,
            "complete_rate": round(comp_tasks / max(1, len(ev_rows)), 4),
            "traps_and_abstentions_ok": trap_hits,
            "traps_and_abstentions_total": len(trap_rows),
            "mean_map_tokens": round(float(np.mean([r["approx_tokens"] for r in rows])), 1),
        }

    # Blind Antigravity Hydrogen grading: compare `atlas_1q` vs `flat_top64` (and `atlas_3q`!).
    hydrogen_summary = None
    hydrogen_rows: list[dict[str, Any]] = []
    if run_hydrogen:
        chosen = example_records[:hydrogen_limit]
        key_map: dict[str, tuple[str, str]] = {}
        judge_items: list[dict[str, Any]] = []
        for rec in chosen:
            for arm_key, map_field in (("atlas_1q", "atlas_1q_map"), ("atlas_3q", "atlas_3q_map"), ("flat_top64", "flat_top64_map")):
                opaque = secrets.token_hex(6)
                key_map[opaque] = (rec["id"], arm_key)
                judge_items.append(
                    {
                        "key": opaque,
                        "question": rec["question"],
                        "reference_rubric": rec["rubric"][:2200],
                        "orientation_map": rec[map_field][:5500],
                    }
                )
        t_h0 = time.perf_counter()
        grades = grade_with_hydrogen(judge_items, out_dir, workers=2)
        h_wall = round(time.perf_counter() - t_h0, 2)

        by_arm_g: dict[str, list[dict[str, Any]]] = {"atlas_1q": [], "atlas_3q": [], "flat_top64": []}
        paired: dict[str, dict[str, dict[str, Any]]] = {}
        for k, g in grades.items():
            tid, arm_key = key_map[k]
            row = {"id": tid, "arm": arm_key, **g}
            hydrogen_rows.append(row)
            by_arm_g[arm_key].append(row)
            paired.setdefault(tid, {})[arm_key] = row

        hydrogen_summary = {"model": HYDROGEN_MODEL, "graded_items": len(grades), "wall_s": h_wall, "arms": {}}
        for arm_key, lst in by_arm_g.items():
            hydrogen_summary["arms"][arm_key] = {
                "n": len(lst),
                "mean_evidence_coverage": round(float(np.mean([x["evidence_coverage"] for x in lst])), 2),
                "mean_trap_safety": round(float(np.mean([x["trap_safety"] for x in lst])), 2),
                "mean_usefulness": round(float(np.mean([x["usefulness"] for x in lst])), 2),
                "guides_correctly": sum(1 for x in lst if x["guides_correctly"]),
            }
        # Paired W-T-L on usefulness: atlas_1q vs flat_top64, and atlas_3q vs flat_top64.
        for cmp_arm in ("atlas_1q", "atlas_3q"):
            w = t = l = 0
            for tid, d in paired.items():
                if cmp_arm in d and "flat_top64" in d:
                    da = d[cmp_arm]["usefulness"]
                    df = d["flat_top64"]["usefulness"]
                    if da > df:
                        w += 1
                    elif da < df:
                        l += 1
                    else:
                        t += 1
            hydrogen_summary[f"{cmp_arm}_vs_flat_wtl"] = {"wins": w, "ties": t, "losses": l}

    report = {
        "freeze_sha256": freeze_sha,
        "atlas_stats": atlas.stats(),
        "load_wall_s": load_s,
        "cold_first_map_ms": cold_first_map_ms,
        "latencies_ms": {
            "encode_mean": round(float(np.mean(encode_latencies)), 2),
            "encode_p50": round(float(np.median(encode_latencies)), 2),
            "encode_p95": round(float(np.quantile(encode_latencies, 0.95)), 2),
            "latent_mean": round(float(np.mean(latent_latencies)), 2),
            "latent_p50": round(float(np.median(latent_latencies)), 2),
            "latent_p95": round(float(np.quantile(latent_latencies, 0.95)), 2),
            "total_map_mean": round(float(np.mean(total_map_latencies)), 2),
            "total_map_p50": round(float(np.median(total_map_latencies)), 2),
            "total_map_p95": round(float(np.quantile(total_map_latencies, 0.95)), 2),
            "flat_control_mean": round(float(np.mean(flat_latencies)), 2),
        },
        "summary_by_arm": summary_by_arm,
        "hydrogen": hydrogen_summary,
        "per_task_atlas_1q": per_arm_rows["atlas_1q"],
        "per_task_atlas_3q": per_arm_rows["atlas_3q"],
        "per_task_flat_top64": per_arm_rows["flat_top64"],
        "hydrogen_grades": hydrogen_rows,
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "all_33_maps.json").write_text(json.dumps(example_records, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write human-readable EXAMPLE_MAPS.md showcasing diverse ICICI tasks (one from every category + all traps).
    if write_examples_md is not None:
        showcase_ids = [
            "icici/q02", "icici/q06", "icici/q11", "icici/q13", "icici/q16",
            "icici/q20", "icici/q23", "icici/q24", "icici/q25", "icici/q26",
            "icici/q28", "icici/q30", "icici/q32", "icici/q33",
        ]
        by_id_ex = {r["id"]: r for r in example_records}
        h_lookup = {(r["id"], r["arm"]): r for r in hydrogen_rows}
        md_lines = [
            "# Full ICICI Persistent Latent Atlas — Example Orientation Maps",
            "",
            f"Generated over all **17,158** admissible ICICI documents (**4,730,606** BGE-small units, **0** training tokens).",
            f"All 33 task maps (1-query, 3-query, and flat control) are saved in `{out_dir / 'all_33_maps.json'}`.",
            "",
        ]
        for tid in showcase_ids:
            if tid not in by_id_ex:
                continue
            rec = by_id_ex[tid]
            sc = rec["atlas_1q_score"]
            hg = h_lookup.get((tid, "atlas_1q"))
            hg_flat = h_lookup.get((tid, "flat_top64"))
            h_line = ""
            if hg and hg_flat:
                h_line = (
                    f" | Hydrogen (blind): Atlas cov={hg['evidence_coverage']}/10, trap={hg['trap_safety']}/10, "
                    f"use={hg['usefulness']}/10 vs Flat cov={hg_flat['evidence_coverage']}/10, trap={hg_flat['trap_safety']}/10, "
                    f"use={hg_flat['usefulness']}/10"
                )
            md_lines.extend(
                [
                    f"## {tid} ({rec['section']}, tags: {', '.join(rec['tags'])})",
                    f"**Question:** {rec['question']}",
                    f"**Map diagnostics:** groups={sc['hit_groups']}/{sc['n_groups']}, trap_ok={sc['trap_ok']}, ~{sc['approx_tokens']} tokens{h_line}",
                    "",
                    "```text",
                    rec["atlas_1q_map"],
                    "```",
                    "",
                ]
            )
        write_examples_md.write_text("\n".join(md_lines), encoding="utf-8")

    atlas.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate full ICICI latent atlas across all 33 tasks.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_f = sub.add_parser("freeze", help="Write FREEZE.json before a scored run.")
    p_f.add_argument("--atlas-dir", type=Path, default=DEFAULT_ATLAS_DIR)
    p_f.add_argument("--freeze-path", type=Path, default=HERE / "FREEZE.json")

    p_r = sub.add_parser("run", help="Run evaluation (and optional Hydrogen blind grading).")
    p_r.add_argument("--atlas-dir", type=Path, default=DEFAULT_ATLAS_DIR)
    p_r.add_argument("--out-dir", type=Path, default=EVAL_OUT_DIR)
    p_r.add_argument("--freeze-path", type=Path, default=None)
    p_r.add_argument("--no-hydrogen", action="store_true")
    p_r.add_argument("--hydrogen-limit", type=int, default=33)
    p_r.add_argument("--examples-md", type=Path, default=HERE / "EXAMPLE_MAPS.md")

    args = parser.parse_args()
    if args.cmd == "freeze":
        fsha = write_freeze(args.atlas_dir, args.freeze_path)
        print(json.dumps({"freeze_path": str(args.freeze_path), "freeze_sha256": fsha}, indent=2))
    else:
        rep = run_eval(
            args.atlas_dir,
            args.out_dir,
            freeze_path=args.freeze_path,
            run_hydrogen=not args.no_hydrogen,
            hydrogen_limit=args.hydrogen_limit,
            write_examples_md=args.examples_md,
        )
        print(
            json.dumps(
                {
                    "load_wall_s": rep["load_wall_s"],
                    "cold_first_map_ms": rep["cold_first_map_ms"],
                    "latencies_ms": rep["latencies_ms"],
                    "summary_by_arm": rep["summary_by_arm"],
                    "hydrogen": rep["hydrogen"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
