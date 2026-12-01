"""Supervision dataset builder over Atlas loop iteration logs (Iter-1 & Iter-2+).

Extracts strictly loop-logged supervision (task, shown map regions/terms, follow-up queries,
opened/cited units, final grades — ZERO gold labels leaked), aligns every citation and shown
map region onto canonical persistent Atlas regions, extracts strictly zero-raw-text-read
candidate region & term features, and constructs verified zero-leakage splits by task,
cited-document cluster, and corpus family (LOCO).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from time import monotonic
from typing import Any, Iterable, Mapping, Sequence
import unicodedata

import numpy as np

from ..core import Atlas, MultiOrientationMap, load as load_atlas
from ..encoders import l2_normalize_np
from ..safety import (
    allowed_path,
    atomic_write_json,
    atomic_write_npz,
    check_ram_guard,
    check_text_safe,
    checked_path,
    file_sha256,
    read_json,
    utc_now,
)
from .features import (
    REGION_FEATURE_NAMES,
    TERM_FEATURE_NAMES,
    extract_candidate_terms,
    extract_region_features,
    normalize_term_key,
    tokenize_alnum,
)

DEFAULT_E2E_ROOT = Path("C:/Users/devan/lsr_atlas_data/e2e0")
DEFAULT_ATLAS_V1 = Path("C:/Users/devan/lsr_atlas_data/atlas_v1")
DEFAULT_INTERP_ATLAS = Path("C:/Users/devan/lsr_atlas_data/atlas_interpret_v1/atlases")
DEFAULT_LEARN_DATA = Path("C:/Users/devan/lsr_atlas_data/atlas_learn")

_PTR_SPAN_RE = re.compile(r"^(.+?)@(\d+)[–-](\d+)$")
_LOOP_GRADE_ID_RE = re.compile(r"^iter(?P<iteration>[2-9]\d*|1\d+):(?P<key>.+)$")
_REGION_ID_RE = re.compile(r"\bR(\d{3})\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

# Default canonical Iteration-1 log root when auto-discovering (skips partial pilot copies of the same tasks).
CANONICAL_ITER1_DIRNAME = "owner-hydrogen-atlas-final-20261201"


def question_signature(text: str) -> str:
    """Punctuation- and case-insensitive canonical task signature (catches em-dash vs colon twins)."""
    norm = unicodedata.normalize("NFKC", str(text or "")).casefold()
    norm = _NON_ALNUM_RE.sub(" ", norm).strip()
    return sha256(norm.encode("utf-8")).hexdigest()


def corpus_family_for_panel(panel: str) -> str:
    low = str(panel or "").casefold()
    if "icici" in low:
        return "icici"
    if "dolphin" in low or low in {"alex", "morgan", "riley"}:
        return "dolphin"
    if "musique" in low:
        return "musique"
    if "rfc" in low or re.fullmatch(r"g\d+[a-z]?", low) or low == "historical-g0":
        return "rfc"
    if "code" in low or "lsr_exp" in low or "sutra" in low:
        return "code"
    if "irys" in low or low in {"datadog", "servicenow", "mapu", "gemini-cli", "latent-space", "animations"}:
        return "irys"
    return low or "unknown"


def resolve_atlas_spec(panel: str, *, run_dir: Path | None = None) -> tuple[str, Path, str | None] | None:
    """Map an episode's panel/world name to (atlas_key, atlas_dir, optional_pin)."""
    p = str(panel or "").strip()
    low = p.casefold()

    # Check if the run directory itself persisted a corpus-specific atlas (e.g. iter-2 irys/code/rfc).
    if run_dir is not None:
        run_cands = [p, f"irys_{p}", f"rfc_{p}"]
        if "code" in low or low == "lsr_exp":
            run_cands.append("code_public_lsr")
        for cand_name in run_cands:
            cand = run_dir / "atlases" / cand_name
            if (cand / "atlas.sqlite3").is_file():
                # Include run_dir name in key so distinct run-local Atlases never collide.
                return f"{run_dir.name}__{cand_name}", cand, None

    if low in {"icici_full", "icici_rehearsal", "icici"}:
        d = DEFAULT_ATLAS_V1 / "icici_full"
        return ("icici_full", d, None) if (d / "atlas.sqlite3").is_file() else None
    if low in {"dolphin_alex", "alex"}:
        d = DEFAULT_INTERP_ATLAS / "dolphin_alex"
        return ("dolphin_alex", d, None) if (d / "atlas.sqlite3").is_file() else None
    if low in {"dolphin_morgan", "morgan"}:
        d = DEFAULT_ATLAS_V1 / "dolphin_morgan"
        return ("dolphin_morgan", d, None) if (d / "atlas.sqlite3").is_file() else None
    if low in {"dolphin_riley", "riley"}:
        d = DEFAULT_ATLAS_V1 / "dolphin_riley"
        return ("dolphin_riley", d, None) if (d / "atlas.sqlite3").is_file() else None
    if low in {"musique_eval80", "musique_dev_full", "musique"}:
        d = DEFAULT_ATLAS_V1 / "musique_dev_full"
        return ("musique_dev_full", d, None) if (d / "atlas.sqlite3").is_file() else None
    if re.fullmatch(r"g\d+[a-z]?", low) or "rfc" in low:
        if low == "g0" and (DEFAULT_INTERP_ATLAS / "rfc_g0" / "atlas.sqlite3").is_file():
            return "rfc_g0", DEFAULT_INTERP_ATLAS / "rfc_g0", None
        d = DEFAULT_ATLAS_V1 / "rfc_http_cache"
        if (d / "atlas.sqlite3").is_file():
            # Map RFC lifecycle pins when present in rfc_http_cache history.
            pin = None
            if low in {"g4", "g4a"}:
                pin = "9d8999a0a5a3"
            elif low in {"g1", "g2", "g3"}:
                pin = "360a30fba98f"
            elif low in {"g5", "g6", "g7", "g8"}:
                pin = "8cadc8a4197a"
            return "rfc_http_cache", d, pin
        return None
    if "code" in low or low == "lsr_exp":
        d = DEFAULT_ATLAS_V1 / "code_lsr_experiments"
        return ("code_lsr_experiments", d, None) if (d / "atlas.sqlite3").is_file() else None
    return None


def _parse_grade(grade: Mapping[str, Any] | None, *, schema: str) -> dict[str, Any]:
    """Normalize Iteration-1 and Iteration-2+ grades into a uniform quality record."""
    if not isinstance(grade, Mapping):
        return {"graded": False, "score": 0.0, "grounded": 0.0, "correctness": 0.0, "usefulness": 0.0, "high_grade": False, "weight": 0.0}
    if schema == "iter2":
        score = float(grade.get("score", grade.get("grounded", 0.0)))
        grounded = float(grade.get("grounded", score))
        reasonable = float(grade.get("reasonable", score))
        expert = float(grade.get("expert_quality", score))
        cits_ok = grade.get("citations_check_out", True) is not False and not grade.get("citation_issues")
        high = bool(score >= 7.0 and grounded >= 7.0 and cits_ok)
        q_norm = max(0.0, min(1.0, (0.5 * score + 0.3 * grounded + 0.2 * expert - 5.0) / 5.0))
        return {
            "graded": True,
            "score": score,
            "grounded": grounded,
            "correctness": reasonable,
            "usefulness": expert,
            "high_grade": high,
            "weight": q_norm if high else 0.0,
        }
    grounded = float(grade.get("grounded", 0.0))
    correctness = float(grade.get("correctness", grounded))
    usefulness = float(grade.get("usefulness", grounded))
    composite = 0.50 * grounded + 0.25 * correctness + 0.25 * usefulness
    high = bool(grounded >= 7.0 and correctness >= 6.0)
    q_norm = max(0.0, min(1.0, (composite - 5.0) / 5.0))
    return {
        "graded": True,
        "score": round(composite, 3),
        "grounded": grounded,
        "correctness": correctness,
        "usefulness": usefulness,
        "high_grade": high,
        "weight": q_norm if high else 0.0,
    }


def _discover_iter1_stage_episodes(run_dir: Path, stage_dir: Path) -> tuple[list[dict[str, Any]], list[Path]]:
    """Parse one Iteration-1 stage folder (`stage0`, `stage1`, `icici`)."""
    graded_path = stage_dir / "graded-complete.json"
    if not graded_path.is_file():
        graded_path = stage_dir / "graded.json"
    if not graded_path.is_file():
        return [], []
    if not allowed_path(graded_path):
        return [], []

    pinned: list[Path] = [graded_path]
    graded_doc = read_json(graded_path)
    ji: dict[str, Any] = {}
    ji_path = stage_dir / "judge-items.json"
    if ji_path.is_file() and allowed_path(ji_path):
        ji.update(read_json(ji_path))
        pinned.append(ji_path)
    if stage_dir.name == "icici":
        rec_ji = run_dir.parent / "owner-hydrogen-atlas-icici-recovery-20261201" / "icici" / "judge-items.json"
        if rec_ji.is_file() and allowed_path(rec_ji):
            ji.update(read_json(rec_ji))
            pinned.append(rec_ji)

    episodes: list[dict[str, Any]] = []
    for row in graded_doc.get("results") or ():
        if "answer" not in row or "error" in row:
            continue
        key = str(row.get("key") or "")
        panel = str(row.get("panel") or "")
        task_id = str(row.get("task") or "")
        arm = str(row.get("arm") or "")
        question = str(row.get("question") or (ji.get(key) or {}).get("question") or "").strip()
        if not question:
            continue
        check_text_safe(question, label=f"iter1:{stage_dir.name}:{task_id}")

        # Extract shown map representatives from tool_trace atlas_readout
        shown_reps: list[dict[str, Any]] = []
        shown_region_ids_explicit: list[int] = []
        ref_to_row: dict[str, int] = {}
        for step in row.get("tool_trace") or ():
            tool = step.get("tool")
            if tool == "open":
                for d in step.get("delivered") or ():
                    if d.get("ref") is not None and d.get("row") is not None:
                        ref_to_row[str(d["ref"])] = int(d["row"])
            elif tool == "atlas_readout":
                for reg in step.get("regions") or ():
                    for rep in reg.get("representatives") or ():
                        shown_reps.append(dict(rep))

        # Parse any explicit R### IDs if present in map strings
        map_texts = list(row.get("maps") or ())
        for mtxt in map_texts:
            for m in _REGION_ID_RE.finditer(str(mtxt)):
                shown_region_ids_explicit.append(int(m.group(1)))

        episodes.append(
            {
                "schema": "iter1",
                "run_id": f"{run_dir.name}/{stage_dir.name}",
                "run_dir": str(run_dir),
                "episode_key": key,
                "panel": panel,
                "corpus_family": corpus_family_for_panel(panel),
                "task_id": task_id,
                "question": question,
                "question_sig": question_signature(question),
                "arm": arm,
                "initial": [str(q) for q in (row.get("initial") or ()) if str(q).strip()],
                "followup": [str(q) for q in (row.get("followup") or ()) if str(q).strip()],
                "citations": [dict(c) for c in (row.get("citations") or ()) if isinstance(c, Mapping)],
                "opened": [dict(o) for o in (row.get("opened") or ()) if isinstance(o, Mapping)],
                "ref_to_row": ref_to_row,
                "shown_reps": shown_reps,
                "shown_region_ids_explicit": sorted(set(shown_region_ids_explicit)),
                "map_texts": [str(m) for m in map_texts],
                "grade": _parse_grade(row.get("grade"), schema="iter1"),
                "answer_sha256": sha256(str(row.get("answer") or "").encode("utf-8")).hexdigest()[:16],
            }
        )
    return episodes, pinned


def _iter2_graded_files(run_dir: Path) -> list[Path]:
    """Locate Iteration-2+ graded.json files (both top-level `graded.json` and `grade-*/graded.json`)."""
    out: list[Path] = []
    top = run_dir / "graded.json"
    if top.is_file() and allowed_path(top):
        out.append(top)
    for sub in sorted(run_dir.iterdir()):
        if sub.is_dir() and sub.name.startswith("grade-") and allowed_path(sub):
            gp = sub / "graded.json"
            if gp.is_file() and allowed_path(gp):
                out.append(gp)
    return out


def _discover_iter2_run_episodes(run_dir: Path) -> tuple[list[dict[str, Any]], list[Path]]:
    """Parse one Iteration-2+ run folder (`graded.json` or `grade-*/graded.json` + `<panel>/result.json`)."""
    graded_paths = _iter2_graded_files(run_dir)
    if not graded_paths:
        return [], []
    grades_by_id: dict[str, dict[str, Any]] = {}
    pinned: list[Path] = []
    for gp in graded_paths:
        graded_doc = read_json(gp)
        added_any = False
        for g in graded_doc.get("grades") or ():
            gid = str(g.get("id") or "")
            if match := _LOOP_GRADE_ID_RE.fullmatch(gid):
                key = match["key"]
                if key in grades_by_id:
                    raise ValueError(f"Duplicate grade ID in {run_dir}: {gid}")
                grades_by_id[key] = {**g, "iteration": int(match["iteration"])}
                added_any = True
        if added_any:
            pinned.append(gp)
    if not grades_by_id:
        return [], []
    episodes: list[dict[str, Any]] = []
    for sub in sorted(run_dir.iterdir()):
        if not sub.is_dir() or not allowed_path(sub):
            continue
        res_path = sub / "result.json"
        if not res_path.is_file():
            continue
        panel_name = sub.name
        res_doc = read_json(res_path)
        pinned.append(res_path)
        for row in res_doc.get("results") or ():
            if "answer" not in row or "error" in row:
                continue
            key = str(row.get("key") or "")
            grade_row = grades_by_id.get(f"{panel_name}:{key}")
            if grade_row is None:
                continue
            world = str(row.get("world") or panel_name)
            task_id = str(row.get("task") or "")
            question = str(row.get("question") or "").strip()
            if not question:
                continue
            iteration = grade_row["iteration"]
            check_text_safe(question, label=f"iter{iteration}:{panel_name}:{task_id}")
            snapshot = row.get("atlas_snapshot")
            if iteration >= 3 and not isinstance(snapshot, Mapping):
                raise ValueError(f"Missing fitted Atlas provenance for {run_dir}/{panel_name}/{key}")

            ref_to_row: dict[str, int] = {}
            for step in row.get("tool_trace") or ():
                if step.get("tool") == "open":
                    for d in step.get("delivered") or ():
                        if d.get("ref") is not None and d.get("row") is not None:
                            ref_to_row[str(d["ref"])] = int(d["row"])

            shown_reps: list[dict[str, Any]] = []
            shown_region_ids_explicit: list[int] = []
            map_texts: list[str] = []
            for field, stage in (("map", "final"), ("planner_map", "followup_atlas")):
                map_obj = row.get(field)
                if not isinstance(map_obj, Mapping) or not map_obj.get("text"):
                    continue
                if iteration >= 3:
                    serialized = json.dumps(map_obj, ensure_ascii=False, sort_keys=True,
                                            separators=(",", ":"), allow_nan=False).encode("utf-8")
                    actual = (row.get("request_receipts") or {}).get(stage, {}).get("map_sha256")
                    if not actual:
                        continue
                    if sha256(serialized).hexdigest() != actual:
                        raise ValueError(f"Serialized {stage} map hash mismatch for {key}")
                mtxt = str(map_obj["text"])
                map_texts.append(mtxt)
                if iteration == 2:
                    for m in _REGION_ID_RE.finditer(mtxt):
                        shown_region_ids_explicit.append(int(m.group(1)))
                try:
                    parsed_map = json.loads(mtxt)
                    if iteration >= 3 and parsed_map.get("pin") != snapshot["pin"]:
                        raise ValueError(f"Atlas map and recorded snapshot pin diverged for {key}")
                    for reg in parsed_map.get("regions") or ():
                        rid_s = str(reg.get("region_id") or "")
                        mm = re.fullmatch(r"R(\d+)", rid_s)
                        if mm:
                            shown_region_ids_explicit.append(int(mm.group(1)))
                        for rep in reg.get("representatives") or ():
                            shown_reps.append(dict(rep))
                    for aw in parsed_map.get("authority_witnesses") or ():
                        shown_reps.append(dict(aw))
                except json.JSONDecodeError:
                    if iteration >= 3:
                        raise

            episodes.append(
                {
                    "schema": "iter2",
                    "iteration": iteration,
                    "atlas_snapshot": snapshot,
                    "run_id": f"{run_dir.name}/{panel_name}",
                    "run_dir": str(run_dir),
                    "episode_key": key,
                    "panel": world,
                    "corpus_family": corpus_family_for_panel(world),
                    "task_id": task_id,
                    "question": question,
                    "question_sig": question_signature(question),
                    "arm": str(row.get("arm") or ""),
                    "initial": [str(q) for q in (row.get("initial") or ()) if str(q).strip()],
                    "followup": [str(q) for q in (row.get("followup") or ()) if str(q).strip()],
                    "citations": [
                        dict(c) for c in (row.get("citations") or ())
                        if isinstance(c, Mapping) and str(c.get("ref") or "") != "M01"
                    ],
                    "opened": [dict(o) for o in (row.get("opened") or ()) if isinstance(o, Mapping)],
                    "ref_to_row": ref_to_row,
                    "shown_reps": shown_reps,
                    "shown_region_ids_explicit": sorted(set(shown_region_ids_explicit)),
                    "map_texts": map_texts,
                    "grade": _parse_grade(grade_row, schema="iter2"),
                    "answer_sha256": sha256(str(row.get("answer") or "").encode("utf-8")).hexdigest()[:16],
                }
            )
    return episodes, pinned


def discover_episodes(
    log_roots: Sequence[Path | str] = (DEFAULT_E2E_ROOT,),
    *,
    include_pilots: bool = False,
) -> tuple[list[dict[str, Any]], list[Path]]:
    """Discover all completed graded episodes across Iteration-1 and Iteration-2+ log roots."""
    all_eps: list[dict[str, Any]] = []
    all_files: list[Path] = []
    seen_ep_dedup: set[tuple[str, str, str, str]] = set()

    for raw_root in log_roots:
        root = checked_path(Path(raw_root), must_exist=True)
        # Support passing either the e2e0 parent directory or a specific run directory directly.
        is_direct_run = bool(
            _iter2_graded_files(root)
            or any((root / st).is_dir() for st in ("stage0", "stage1", "icici"))
        )
        candidates = [root] if is_direct_run else sorted(
            d for d in root.iterdir() if d.is_dir() and allowed_path(d)
        )
        for run_dir in candidates:
            name = run_dir.name
            if not include_pilots and name in {"owner-hydrogen-atlas-20261201", "owner-hydrogen-map-20261201"}:
                continue
            # Iteration-2+ format (`graded.json` or `grade-*/graded.json`)
            if _iter2_graded_files(run_dir):
                eps, files = _discover_iter2_run_episodes(run_dir)
                all_files.extend(files)
                for ep in eps:
                    dk = (ep["run_id"], ep["episode_key"], ep["arm"], ep["answer_sha256"])
                    if dk not in seen_ep_dedup:
                        seen_ep_dedup.add(dk)
                        all_eps.append(ep)
                continue
            # Iteration-1 format (`stage0`, `stage1`, `icici`)
            for st_name in ("stage0", "stage1", "icici"):
                st_dir = run_dir / st_name
                if st_dir.is_dir() and allowed_path(st_dir):
                    eps, files = _discover_iter1_stage_episodes(run_dir, st_dir)
                    all_files.extend(files)
                    for ep in eps:
                        dk = (ep["run_id"], ep["episode_key"], ep["arm"], ep["answer_sha256"])
                        if dk not in seen_ep_dedup:
                            seen_ep_dedup.add(dk)
                            all_eps.append(ep)

    unique_files = sorted(dict.fromkeys(p.resolve() for p in all_files))
    return all_eps, unique_files


class _AtlasLookup:
    """Fast exact lookup from logged citation/opened/rep items to persisted Atlas envelopes & units."""

    def __init__(self, atlas: Atlas) -> None:
        self.atlas = atlas
        self.by_id: dict[str, Any] = {}
        self.by_sha: dict[str, Any] = {}
        self.by_title: dict[str, list[Any]] = defaultdict(list)
        for env in atlas.envelopes:
            if atlas.hierarchy.doc_active[env.doc_idx]:
                self.by_id[env.doc_id] = env
                self.by_sha[env.sha256] = env
                if env.title:
                    self.by_title[env.title.strip().casefold()].append(env)

    def resolve_env(self, item: Mapping[str, Any]) -> Any | None:
        did = str(item.get("document_id") or item.get("doc_id") or item.get("id") or "").strip()
        if did and did in self.by_id:
            return self.by_id[did]
        ptr = str(item.get("pointer") or "")
        m = _PTR_SPAN_RE.fullmatch(ptr)
        if m and m.group(1) in self.by_id:
            return self.by_id[m.group(1)]
        ver = str(item.get("version") or "").strip()
        if ver and ver in self.by_sha:
            return self.by_sha[ver]
        src = str(item.get("source") or item.get("title") or "").strip().casefold()
        if src and src in self.by_title:
            return self.by_title[src][0]
        return None

    def resolve_unit_and_region(
        self, item: Mapping[str, Any], *, trace_row: int | None = None
    ) -> tuple[Any | None, int, int]:
        """Return (DocumentEnvelope | None, unit_idx | -1, fine_region_id | -1)."""
        env = self.resolve_env(item)
        if env is None:
            return None, -1, -1
        a = self.atlas
        offset = item.get("offset")
        if not offset and item.get("pointer"):
            m = _PTR_SPAN_RE.fullmatch(str(item["pointer"]))
            if m:
                offset = [int(m.group(2)), int(m.group(3))]
        sb, eb = (int(offset[0]), int(offset[1])) if (offset and len(offset) == 2) else (0, env.bytes)

        # 1. Exact trace_row match (100% pinpoint on icici_full, dolphin_alex, musique, iter-2 AtlasFlat)
        row_cand = trace_row if trace_row is not None else item.get("row")
        if row_cand is not None:
            r_int = int(row_cand)
            if 0 <= r_int < len(a.unit_doc_idx) and int(a.unit_doc_idx[r_int]) == env.doc_idx:
                usb, ueb = int(a.unit_start_byte[r_int]), int(a.unit_end_byte[r_int])
                if usb < eb and ueb > sb:
                    reg = int(a.hierarchy.unit_fine_id[r_int])
                    return env, r_int, (reg if reg >= 0 else int(env.primary_region))

        us, ue = env.unit_start, env.unit_end
        if ue <= us:
            return env, -1, int(env.primary_region)
        if ue - us == 1:
            reg = int(a.hierarchy.unit_fine_id[us])
            return env, us, (reg if reg >= 0 else int(env.primary_region))

        starts = a.unit_start_byte[us:ue]
        ends = a.unit_end_byte[us:ue]
        # 2. Exact byte-span match
        exact = np.flatnonzero((starts == sb) & (ends == eb))
        if exact.size:
            uid = us + int(exact[0])
            reg = int(a.hierarchy.unit_fine_id[uid])
            return env, uid, (reg if reg >= 0 else int(env.primary_region))

        # 3. Midpoint / overlap unit match
        ov = np.minimum(ends, eb) - np.maximum(starts, sb)
        valid = np.flatnonzero(ov > 0)
        if valid.size:
            mid = (sb + eb) / 2.0
            centers = (starts[valid] + ends[valid]) / 2.0
            best = valid[int(np.argmin(np.abs(centers - mid)))]
            uid = us + int(best)
            reg = int(a.hierarchy.unit_fine_id[uid])
            return env, uid, (reg if reg >= 0 else int(env.primary_region))

        return env, us, int(env.primary_region)


def _term_matches_corpus_texts(term: str, texts: Sequence[str], token_sets: Sequence[set[str]]) -> bool:
    """True if a corpus-native term appears cleanly in any cited evidence or successful follow-up."""
    low = normalize_term_key(term)
    if not low or len(low) < 2:
        return False
    # Exact substring match with word-like boundary for short acronyms
    if len(low) <= 4:
        pat = re.compile(r"(?<![a-z0-9])" + re.escape(low) + r"(?![a-z0-9])")
        for t in texts:
            if pat.search(t):
                return True
        return False
    for t in texts:
        if low in t:
            return True
    # Multi-word phrase: require all content tokens present in the SAME cited item
    t_toks = tokenize_alnum(low)
    if len(t_toks) >= 2:
        for ts in token_sets:
            if t_toks <= ts:
                return True
    return False


def _assign_group_kfold(groups: Sequence[str], n_folds: int, seed: int = 20261201) -> dict[str, int]:
    """Deterministic balanced GroupKFold assigning identical group keys to the same fold."""
    counts = Counter(groups)
    uniq = sorted(counts.keys(), key=lambda g: (-counts[g], sha256(f"{seed}:{g}".encode()).hexdigest()))
    k = max(2, min(int(n_folds), len(uniq))) if len(uniq) >= 2 else 1
    fold_sizes = [0] * k
    mapping: dict[str, int] = {}
    for g in uniq:
        best_f = min(range(k), key=lambda f: (fold_sizes[f], f))
        mapping[g] = best_f
        fold_sizes[best_f] += counts[g]
    return mapping


def _build_doc_clusters(tasks: Sequence[Mapping[str, Any]]) -> list[str]:
    """Connected components of tasks within each corpus family sharing any high-graded cited doc_id."""
    parent = list(range(len(tasks)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    doc_to_tasks: dict[tuple[str, str], list[int]] = defaultdict(list)
    qsig_to_tasks: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, t in enumerate(tasks):
        fam = str(t["corpus_family"])
        qsig_to_tasks[(fam, str(t["question_sig"]))].append(idx)
        for did in t.get("pos_doc_ids") or ():
            doc_to_tasks[(fam, str(did))].append(idx)

    for idxs in qsig_to_tasks.values():
        for j in idxs[1:]:
            union(idxs[0], j)
    for idxs in doc_to_tasks.values():
        for j in idxs[1:]:
            union(idxs[0], j)

    return [f"{tasks[i]['corpus_family']}:cc{find(i)}" for i in range(len(tasks))]


def build_dataset(
    log_roots: Sequence[Path | str] = (DEFAULT_E2E_ROOT,),
    *,
    out_dir: Path | str = DEFAULT_LEARN_DATA / "datasets" / "latest",
    k_candidates: int = 24,
    max_term_candidates: int = 64,
    include_pilots: bool = False,
    device: str = "cpu",
    n_folds: int = 5,
) -> dict[str, Any]:
    """Build the complete leak-free supervision dataset from loop logs & persisted Atlases.

    Writes:
      - `<out_dir>/dataset_tasks.json`: task metadata, supervision labels, splits, overlap audit
      - `<out_dir>/dataset_arrays.npz`: task vectors, region feature tensors, fine centroids, term features
      - `<out_dir>/manifest.json`: SHA-256 provenance of all ingested log files and Atlas pins
    """
    check_ram_guard(declared_additional_gb=4.0, admission=True)
    t0 = monotonic()
    out_path = checked_path(Path(out_dir), must_exist=False)
    out_path.mkdir(parents=True, exist_ok=True)

    episodes, source_files = discover_episodes(log_roots, include_pilots=include_pilots)
    if not episodes:
        raise ValueError(f"No completed graded episodes discovered under {log_roots}")

    # Group episodes by canonical task (corpus_family, atlas_key, resolved_pin, question_sig).
    # Note: Stage 0 icici_rehearsal twins (q08, q23, q24, q26) share the EXACT SAME (icici, icici_full, None, question_sig)
    # as full ICICI q08/q23/q24/q26, so they merge cleanly into one canonical task with zero train/test duplication!
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    skipped_unmapped = 0
    atlas_dirs_needed: dict[tuple[str, str | None], Path] = {}

    for ep in episodes:
        if snapshot := ep.get("atlas_snapshot"):
            pin = str(snapshot["pin"])
            if not re.fullmatch(r"[a-f0-9]{64}", pin):
                raise ValueError(f"Invalid recorded Atlas pin for {ep['task_id']}")
            atlas_path = checked_path(Path(snapshot["path"]), DEFAULT_E2E_ROOT.parent, must_exist=True)
            spec = (str(snapshot["corpus_id"]), atlas_path, pin)
        else:
            spec = resolve_atlas_spec(ep["panel"], run_dir=Path(ep["run_dir"]))
        if spec is None:
            skipped_unmapped += 1
            continue
        atlas_key, atlas_dir, pin = spec
        atlas_dirs_needed[(atlas_key, pin)] = atlas_dir
        gkey = (ep["corpus_family"], atlas_key, pin or "", ep["question_sig"])
        grouped[gkey].append(ep)

    # Load each needed persisted Atlas ONCE (verify_hashes=True, verify_vectors=False for speed).
    loaded_atlases: dict[tuple[str, str | None], tuple[Atlas, _AtlasLookup]] = {}
    atlas_pins: dict[str, str] = {}
    try:
        for (atlas_key, pin), adir in sorted(atlas_dirs_needed.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
            a = load_atlas(adir, pin=pin, verify_hashes=True, verify_vectors=False, device=device)
            loaded_atlases[(atlas_key, pin)] = (a, _AtlasLookup(a))
            atlas_pins[f"{atlas_key}@{pin or 'head'}"] = a.pin

        task_records: list[dict[str, Any]] = []
        arrays: dict[str, np.ndarray] = {}
        encoder_dims: dict[str, int] = {}

        for t_idx, ((fam, atlas_key, pin_str, qsig), eps) in enumerate(sorted(grouped.items())):
            pin = pin_str or None
            a, lookup = loaded_atlases[(atlas_key, pin)]
            encoder_dims[a.encoder_name] = a.dim

            # Pick deterministic representative task_id & question & phrasings (prefer iter2/icici_full over rehearsal).
            eps_sorted = sorted(
                eps,
                key=lambda e: (
                    0 if e["schema"] == "iter2" else 1,
                    0 if e["panel"] == atlas_key else 1,
                    e["task_id"],
                    e["arm"],
                ),
            )
            question = eps_sorted[0]["question"]
            canonical_tid = f"{fam}/{eps_sorted[0]['task_id']}"
            phrasings: list[str] = []
            for e in eps_sorted:
                for p in e["initial"]:
                    if p not in phrasings:
                        phrasings.append(p)
                if len(phrasings) >= 3:
                    break
            if not phrasings:
                phrasings = [question]
            phrasings = phrasings[:4]

            # Aggregate loop-logged supervision strictly across all episodes of this canonical task.
            pos_region_weights: Counter[int] = Counter()
            pos_doc_ids: set[str] = set()
            pos_unit_ids: set[int] = set()
            opened_region_ids: set[int] = set()
            legacy_shown_region_ids: set[int] = set()
            high_cited_texts_low: list[str] = []
            high_cited_tok_sets: list[set[str]] = []
            high_followup_texts_low: list[str] = []
            high_followup_tok_sets: list[set[str]] = []
            high_ep_count = 0
            max_grade = 0.0
            ep_summaries: list[dict[str, Any]] = []

            for e in eps_sorted:
                gr = e["grade"]
                max_grade = max(max_grade, float(gr["score"]))
                is_high = bool(gr["high_grade"])
                w_ep = max(0.2, float(gr["weight"])) if is_high else 0.0
                if is_high:
                    high_ep_count += 1
                    for fq in e["followup"]:
                        fq_low = fq.casefold()
                        high_followup_texts_low.append(fq_low)
                        high_followup_tok_sets.append(tokenize_alnum(fq_low))

                ep_pos_regs: set[int] = set()
                for cit in e["citations"]:
                    env, uid, rid = lookup.resolve_unit_and_region(
                        cit, trace_row=e["ref_to_row"].get(str(cit.get("ref") or ""))
                    )
                    if is_high and env is not None:
                        pos_doc_ids.add(env.doc_id)
                        if uid >= 0:
                            pos_unit_ids.add(uid)
                        if rid >= 0:
                            pos_region_weights[rid] += w_ep
                            ep_pos_regs.add(rid)
                        cit_blob = " ".join(
                            str(x) for x in (env.title, env.ref_no, env.doc_id, env.issuer, cit.get("text") or "") if x
                        ).casefold()
                        high_cited_texts_low.append(cit_blob)
                        high_cited_tok_sets.append(tokenize_alnum(cit_blob))

                for op in e["opened"]:
                    env, _uid, rid = lookup.resolve_unit_and_region(
                        op, trace_row=e["ref_to_row"].get(str(op.get("ref") or ""))
                    )
                    if rid >= 0:
                        opened_region_ids.add(rid)

                episode_shown = {sr for sr in e["shown_region_ids_explicit"] if 0 <= sr < a.hierarchy.k_fine}
                for rep in e["shown_reps"]:
                    _env, _uid, rid = lookup.resolve_unit_and_region(rep)
                    if rid >= 0:
                        episode_shown.add(rid)
                if e.get("iteration", 1) < 3:
                    legacy_shown_region_ids.update(episode_shown)

                ep_summaries.append(
                    {
                        "run_id": e["run_id"],
                        "iteration": e.get("iteration", 1),
                        "shown_region_ids": sorted(episode_shown),
                        "panel": e["panel"],
                        "task_id": e["task_id"],
                        "arm": e["arm"],
                        "score": gr["score"],
                        "grounded": gr["grounded"],
                        "high_grade": is_high,
                        "n_citations": len(e["citations"]),
                        "n_opened": len(e["opened"]),
                    }
                )

            pos_region_ids = sorted(pos_region_weights.keys())
            shown_neg_region_ids = sorted(legacy_shown_region_ids - set(pos_region_ids))
            opened_uncited_region_ids = sorted(opened_region_ids - set(pos_region_ids))

            # Query-derived Atlas map_many (ZERO raw text reads, ZERO oracle peeking!).
            k_req = min(int(k_candidates), max(1, int((a.hierarchy.fine_counts > 0).sum())))
            multi: MultiOrientationMap = a.map_many(
                phrasings,
                k_regions=k_req,
                max_representatives=4,
                candidate_regions=max(32, k_req * 2),
                summarizer="none",
            )
            if "bytes_read_from_text" not in multi.map_cost or int(multi.map_cost["bytes_read_from_text"]) != 0:
                raise AssertionError(f"Missing or non-zero bytes_read_from_text during dataset map_many on {canonical_tid}")

            # Ensure consensus_regions is NOT artificially capped at 6 (core.py slices [:max(k_regions, 6)],
            # so with k_regions=k_req we get up to k_req consensus regions directly!).
            cand_regions = list(multi.consensus_regions)

            # Encode task question + initial phrasings with the pinned Atlas encoder.
            q_all_vecs = l2_normalize_np(a.encoder.encode_queries([question, *phrasings]))
            q_question_vec = q_all_vecs[0]
            q_phrasing_vecs = q_all_vecs[1:]
            q_mean_vec = l2_normalize_np(q_phrasing_vecs.mean(axis=0))

            # Extract strictly zero-raw-text-read region features for candidate pool.
            X_reg, cand_r_ids, cand_centroids = extract_region_features(
                a,
                cand_regions,
                query_text=question,
                q_vec=q_mean_vec,
                n_phrasings=len(phrasings),
            )
            y_reg_pos = np.asarray([1.0 if r in pos_region_weights else 0.0 for r in cand_r_ids], dtype=np.float32)
            y_reg_weight = np.asarray([float(pos_region_weights.get(r, 0.0)) for r in cand_r_ids], dtype=np.float32)
            y_reg_shown_neg = np.asarray([1.0 if r in shown_neg_region_ids else 0.0 for r in cand_r_ids], dtype=np.float32)
            base_reg_scores = np.asarray(
                [float(cr.get("best_score", cr.get("score", 0.0))) for cr in cand_regions], dtype=np.float32
            )
            base_phrasing_hits = np.asarray([int(cr.get("phrasing_hits", 1)) for cr in cand_regions], dtype=np.int32)

            # Extract strictly zero-raw-text-read candidate corpus terms from top-8 baseline regions + coarse/absence.
            terms_list, X_terms, term_protos, heur_scores = extract_candidate_terms(
                a,
                cand_regions[:8],
                multi.coarse_overview,
                multi.absence_summary,
                query_text=question,
                q_vec=q_mean_vec,
                n_phrasings=len(phrasings),
                max_candidates=max_term_candidates,
            )
            q_toks = tokenize_alnum(question)
            y_term_cited = np.zeros(len(terms_list), dtype=np.float32)
            y_term_followup = np.zeros(len(terms_list), dtype=np.float32)
            y_term_useful = np.zeros(len(terms_list), dtype=np.float32)
            y_term_novel_useful = np.zeros(len(terms_list), dtype=np.float32)
            heur_term_arr = np.zeros(len(terms_list), dtype=np.float32)

            for j, term in enumerate(terms_list):
                tk = normalize_term_key(term)
                heur_term_arr[j] = float(heur_scores.get(tk, 0.0))
                hit_cit = _term_matches_corpus_texts(term, high_cited_texts_low, high_cited_tok_sets)
                hit_fq = _term_matches_corpus_texts(term, high_followup_texts_low, high_followup_tok_sets)
                y_term_cited[j] = 1.0 if hit_cit else 0.0
                y_term_followup[j] = 1.0 if hit_fq else 0.0
                if hit_cit and hit_fq:
                    y_term_useful[j] = 1.5
                elif hit_cit:
                    y_term_useful[j] = 1.0
                else:
                    y_term_useful[j] = 0.0
                t_toks = tokenize_alnum(term)
                novelty = 1.0 - (len(t_toks & q_toks) / max(1, len(t_toks)))
                if y_term_useful[j] > 0.0 and novelty >= 0.5:
                    y_term_novel_useful[j] = 1.0

            # Also store positive & hard-negative centroids from the FULL Atlas hierarchy for Arm 1(a) projection!
            h = a.hierarchy
            pos_centroids = (
                h.fine_centroids[np.asarray(pos_region_ids, dtype=np.int32)].astype(np.float32)
                if pos_region_ids
                else np.zeros((0, a.dim), dtype=np.float32)
            )
            pos_weights_arr = (
                np.asarray([float(pos_region_weights[r]) for r in pos_region_ids], dtype=np.float32)
                if pos_region_ids
                else np.zeros((0,), dtype=np.float32)
            )
            neg_centroids = (
                h.fine_centroids[np.asarray(shown_neg_region_ids, dtype=np.int32)].astype(np.float32)
                if shown_neg_region_ids
                else np.zeros((0, a.dim), dtype=np.float32)
            )

            prefix = f"t{t_idx:04d}"
            arrays[f"{prefix}_q_question"] = q_question_vec.astype(np.float32)
            arrays[f"{prefix}_q_mean"] = q_mean_vec.astype(np.float32)
            arrays[f"{prefix}_q_phrasings"] = q_phrasing_vecs.astype(np.float32)
            arrays[f"{prefix}_X_reg"] = X_reg.astype(np.float32)
            arrays[f"{prefix}_cand_r_ids"] = np.asarray(cand_r_ids, dtype=np.int32)
            arrays[f"{prefix}_cand_centroids"] = cand_centroids.astype(np.float32)
            arrays[f"{prefix}_y_reg_pos"] = y_reg_pos
            arrays[f"{prefix}_y_reg_weight"] = y_reg_weight
            arrays[f"{prefix}_y_reg_shown_neg"] = y_reg_shown_neg
            arrays[f"{prefix}_base_reg_scores"] = base_reg_scores
            arrays[f"{prefix}_base_phrasing_hits"] = base_phrasing_hits
            arrays[f"{prefix}_pos_r_ids"] = np.asarray(pos_region_ids, dtype=np.int32)
            arrays[f"{prefix}_pos_centroids"] = pos_centroids
            arrays[f"{prefix}_pos_weights"] = pos_weights_arr
            arrays[f"{prefix}_neg_r_ids"] = np.asarray(shown_neg_region_ids, dtype=np.int32)
            arrays[f"{prefix}_neg_centroids"] = neg_centroids
            arrays[f"{prefix}_X_terms"] = X_terms.astype(np.float32)
            arrays[f"{prefix}_term_protos"] = term_protos.astype(np.float32)
            arrays[f"{prefix}_y_term_cited"] = y_term_cited
            arrays[f"{prefix}_y_term_followup"] = y_term_followup
            arrays[f"{prefix}_y_term_useful"] = y_term_useful
            arrays[f"{prefix}_y_term_novel_useful"] = y_term_novel_useful
            arrays[f"{prefix}_heur_term_scores"] = heur_term_arr

            task_records.append(
                {
                    "task_idx": t_idx,
                    "prefix": prefix,
                    "canonical_task_id": canonical_tid,
                    "corpus_family": fam,
                    "atlas_key": atlas_key,
                    "atlas_array_key": f"{atlas_key}_{pin or 'head'}",
                    "atlas_pin": a.pin,
                    "requested_pin": pin,
                    "encoder": a.encoder_name,
                    "dim": a.dim,
                    "k_fine_total": int(h.k_fine),
                    "question": question,
                    "question_sig": qsig,
                    "phrasings": phrasings,
                    "episodes": ep_summaries,
                    "high_grade_episodes": high_ep_count,
                    "max_grade": round(max_grade, 3),
                    "has_supervision": bool(high_ep_count > 0 and len(pos_region_ids) > 0),
                    "pos_region_ids": pos_region_ids,
                    "pos_region_weights": {str(k): round(float(v), 4) for k, v in pos_region_weights.items()},
                    "shown_neg_region_ids": shown_neg_region_ids,
                    "opened_uncited_region_ids": opened_uncited_region_ids,
                    "pos_doc_ids": sorted(pos_doc_ids),
                    "pos_unit_ids": sorted(pos_unit_ids),
                    "cand_region_ids": cand_r_ids,
                    "pos_in_cand_count": int(y_reg_pos.sum()),
                    "pos_total_count": len(pos_region_ids),
                    "cand_terms": terms_list,
                    "term_useful_count": int((y_term_useful > 0).sum()),
                    "term_novel_useful_count": int((y_term_novel_useful > 0).sum()),
                }
            )

        # Also store full active fine centroids per loaded Atlas key so Arm 1(a) can score ALL K_fine regions!
        for (atlas_key, pin), (a, _lookup) in sorted(loaded_atlases.items(), key=lambda kv: (kv[0][0], kv[0][1] or "")):
            akey_safe = f"{atlas_key}_{pin or 'head'}"
            arrays[f"atlas_{akey_safe}_centroids"] = a.hierarchy.fine_centroids.astype(np.float32)
            arrays[f"atlas_{akey_safe}_counts"] = a.hierarchy.fine_counts.astype(np.int64)
    finally:
        for a, _lookup in loaded_atlases.values():
            a.close()

    # Construct verified ZERO-LEAKAGE splits over supervised tasks!
    # 1. Task-disjoint GroupKFold (per corpus family & pooled, grouped by question_sig)
    supervised_indices = [i for i, t in enumerate(task_records) if t["has_supervision"]]
    sup_tasks = [task_records[i] for i in supervised_indices]

    # Per-family stratified task folds so every fold has balanced representation of every family.
    task_fold_by_idx: dict[int, int] = {}
    fam_groups: dict[str, list[int]] = defaultdict(list)
    for idx in supervised_indices:
        fam_groups[task_records[idx]["corpus_family"]].append(idx)
    for fam, idxs in sorted(fam_groups.items()):
        qsigs = [f"{fam}:{task_records[i]['question_sig']}" for i in idxs]
        fmap = _assign_group_kfold(qsigs, n_folds=n_folds, seed=20261201)
        for i, qk in zip(idxs, qsigs, strict=True):
            task_fold_by_idx[i] = fmap[qk]

    # 2. Cited-document-cluster disjoint GroupKFold (connected components sharing any cited doc_id stay together!)
    doc_clusters_all = _build_doc_clusters(sup_tasks)
    doc_cluster_fold_by_idx: dict[int, int] = {}
    dc_by_fam: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for idx, cl in zip(supervised_indices, doc_clusters_all, strict=True):
        dc_by_fam[task_records[idx]["corpus_family"]].append((idx, cl))
    for fam, pairs in sorted(dc_by_fam.items()):
        fmap = _assign_group_kfold([cl for _, cl in pairs], n_folds=n_folds, seed=20261209)
        for idx, cl in pairs:
            doc_cluster_fold_by_idx[idx] = fmap[cl]

    # Attach split assignments + doc cluster IDs to task_records.
    sup_pos_map = {idx: cl for idx, cl in zip(supervised_indices, doc_clusters_all, strict=True)}
    for t in task_records:
        i = t["task_idx"]
        t["task_fold"] = task_fold_by_idx.get(i, -1)
        t["doc_cluster_id"] = sup_pos_map.get(i)
        t["doc_cluster_fold"] = doc_cluster_fold_by_idx.get(i, -1)
        t["loco_fold"] = t["corpus_family"]

    # Hard zero-leakage assertions!
    leakage_audit = verify_split_leakage(task_records)
    if not leakage_audit["all_clean"]:
        raise AssertionError(f"Split leakage detected: {leakage_audit}")

    arrays_path = out_path / "dataset_arrays.npz"
    tasks_path = out_path / "dataset_tasks.json"
    manifest_path = out_path / "manifest.json"

    atomic_write_npz(arrays_path, **arrays)
    atomic_write_json(
        tasks_path,
        {
            "created_utc": utc_now(),
            "region_feature_names": list(REGION_FEATURE_NAMES),
            "term_feature_names": list(TERM_FEATURE_NAMES),
            "task_count_total": len(task_records),
            "task_count_supervised": len(supervised_indices),
            "episodes_ingested": len(episodes),
            "episodes_skipped_unmapped": skipped_unmapped,
            "by_corpus_family": dict(Counter(t["corpus_family"] for t in task_records)),
            "supervised_by_corpus_family": dict(Counter(t["corpus_family"] for t in sup_tasks)),
            "supervised_by_encoder": dict(Counter(t["encoder"] for t in sup_tasks)),
            "atlas_pins": atlas_pins,
            "leakage_audit": leakage_audit,
            "tasks": task_records,
        },
    )
    manifest = {
        "created_utc": utc_now(),
        "build_wall_s": round(monotonic() - t0, 3),
        "training_tokens": 0,
        "log_roots": [str(Path(r).resolve()) for r in log_roots],
        "source_files": {str(p): file_sha256(p) for p in source_files},
        "atlas_pins": atlas_pins,
        "dataset_tasks_path": str(tasks_path.resolve()),
        "dataset_tasks_sha256": file_sha256(tasks_path),
        "dataset_arrays_path": str(arrays_path.resolve()),
        "dataset_arrays_sha256": file_sha256(arrays_path),
        "task_count_total": len(task_records),
        "task_count_supervised": len(supervised_indices),
        "leakage_audit": leakage_audit,
    }
    atomic_write_json(manifest_path, manifest)
    return manifest


def verify_split_leakage(task_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify strictly zero overlap of question_sigs across task_folds, cited docs across doc_cluster_folds, and families across loco_folds."""
    sup = [t for t in task_records if t.get("has_supervision")]

    # 1. Task fold: no question_sig (globally or within family) appears in > 1 fold.
    qsig_folds: dict[str, set[int]] = defaultdict(set)
    for t in sup:
        qsig_folds[str(t["question_sig"])].add(int(t["task_fold"]))
    task_fold_qsig_leaks = sum(1 for fs in qsig_folds.values() if len(fs) > 1)

    # 2. Doc cluster fold: no cited doc_id AND no question_sig appears in > 1 fold.
    doc_folds: dict[tuple[str, str], set[int]] = defaultdict(set)
    dc_qsig_folds: dict[str, set[int]] = defaultdict(set)
    for t in sup:
        f = int(t["doc_cluster_fold"])
        fam = str(t["corpus_family"])
        dc_qsig_folds[str(t["question_sig"])].add(f)
        for did in t.get("pos_doc_ids") or ():
            doc_folds[(fam, str(did))].add(f)
    doc_cluster_doc_leaks = sum(1 for fs in doc_folds.values() if len(fs) > 1)
    doc_cluster_qsig_leaks = sum(1 for fs in dc_qsig_folds.values() if len(fs) > 1)

    # 3. LOCO fold: validate actual loco_fold == corpus_family with 1-to-1 correspondence.
    fam_to_loco: dict[str, set[str]] = defaultdict(set)
    for t in sup:
        fam = str(t["corpus_family"])
        lf = str(t.get("loco_fold", fam))
        fam_to_loco[fam].add(lf)
    loco_fold_leaks = sum(1 for fs in fam_to_loco.values() if len(fs) > 1)
    loco_families = sorted(fam_to_loco.keys())

    return {
        "supervised_tasks": len(sup),
        "task_fold_qsig_leaks": task_fold_qsig_leaks,
        "doc_cluster_doc_leaks": doc_cluster_doc_leaks,
        "doc_cluster_qsig_leaks": doc_cluster_qsig_leaks,
        "loco_fold_leaks": loco_fold_leaks,
        "loco_families": loco_families,
        "all_clean": (
            task_fold_qsig_leaks == 0
            and doc_cluster_doc_leaks == 0
            and doc_cluster_qsig_leaks == 0
            and loco_fold_leaks == 0
        ),
    }


def load_dataset(dataset_dir: Path | str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load persisted dataset_tasks.json + dataset_arrays.npz from SHA-256 verified in-memory bytes (no TOCTOU)."""
    d = checked_path(Path(dataset_dir), must_exist=True)
    manifest = read_json(d / "manifest.json")
    tasks_raw = (d / "dataset_tasks.json").read_bytes()
    arrays_raw = (d / "dataset_arrays.npz").read_bytes()
    if sha256(tasks_raw).hexdigest() != manifest["dataset_tasks_sha256"]:
        raise ValueError(f"dataset_tasks.json SHA-256 mismatch in {d}")
    if sha256(arrays_raw).hexdigest() != manifest["dataset_arrays_sha256"]:
        raise ValueError(f"dataset_arrays.npz SHA-256 mismatch in {d}")
    meta = json.loads(tasks_raw.decode("utf-8"))
    with np.load(io.BytesIO(arrays_raw), allow_pickle=False) as z:
        arrs = {k: z[k] for k in z.files}
    return meta, arrs
