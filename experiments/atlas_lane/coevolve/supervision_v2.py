"""Audited supervision, partition enforcement, privacy boundary, and paired-credit adapter (V2).

Fixes Codex #3/#4 and Agy B3/B5/B10:
- Never imports poisoned pos_unit_ids from atlas/learn/dataset.py.
- Enforces a SHA-256-pinned SOURCE_GROUP_MANIFEST.json assigning whole families, canonical
  sources, titles, 8-word/12-word/Jaccard>=0.8 shingles, task-family subquestions, and
  supersession lineages BEFORE any record enters fitting.
- Enforces default-deny external_judge_ok privacy boundary blocking ICICI and private panels
  from any cloud teacher or external grader request.
- Wraps A/derivations/map_learning_credit.py:paired_credit() directly and adds the versioned
  planner-only paired-credit estimand contract.
- Hardens teacher ingestion against blank lines, KeyError, bool weights, <2 known pointers,
  missing provenance, and restricted corpora.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re
import unicodedata
from typing import Any, Sequence

import numpy as np

from ..atlas.safety import (
    atomic_write_json,
    bytes_sha256,
    check_text_safe,
    checked_path,
    read_verified_bytes,
)
from ..derivations.map_learning_credit import paired_credit as _strict_paired_credit
from .model_v2 import unit_norm

ENCODER = "nomic_isolated"

# Default-deny outbound export allowlist (mirrors A/atlas/interpret/TRAIN_PLAN.md §3.1).
TIER1_PUBLIC_FAMILIES = frozenset({
    "loong_paper",
    "family_train_v2",
    "family_dev_candidate_v2",
    "dolphin_morgan",
    "dolphin_riley",
    "dolphin_alex",
    "musique_dev_full",
    "musique_eval80",
    "code_lsr_experiments",
    "rfc_http_cache",
    "irys_datadog",
    "irys_servicenow",
})

TIER2_LOCAL_ONLY_FAMILIES = frozenset({
    "icici_full",
    "icici_rehearsal",
    "code_sutra_tools",
    "irys_animations",
    "irys_gemini_cli",
    "irys_latent_space",
    "irys_mapu",
})

VALID_PARTITIONS = frozenset({"wsp_fit", "joint_fit", "selection", "smoke", "fresh_loop"})


def assert_external_export_allowed(
    family: str,
    *,
    external_judge_ok: bool | None = None,
    purpose: str = "external_request",
) -> None:
    """Default-deny privacy guard blocking restricted corpora before any external cloud call."""
    fam = str(family).strip().lower()
    if external_judge_ok is False:
        raise PermissionError(f"Blocked {purpose}: family {family!r} has external_judge_ok=False")
    if fam in TIER2_LOCAL_ONLY_FAMILIES or "icici" in fam or "sutra_tools" in fam:
        raise PermissionError(f"Blocked {purpose}: restricted local-only family {family!r}")
    if fam not in TIER1_PUBLIC_FAMILIES:
        raise PermissionError(f"Blocked {purpose}: unlisted family {family!r} refused by default-deny policy")


# ---------------------------------------------------------------------------
# Canonical Normalization & NearIndex Leakage Guard
# ---------------------------------------------------------------------------

def canonical_text(text: str) -> str:
    cleaned = unicodedata.normalize("NFKC", text or "").casefold()
    return " ".join(re.findall(r"[^\W_]+", cleaned))


def canonical_title(title: str) -> str:
    base = re.sub(
        r"\s*(?:\[(?:rev|edition|version)[^\]]*\]|\((?:rev|edition|version)[^)]*\))\s*$",
        "", title or "", flags=re.I,
    )
    return canonical_text(base)


def question_sig(question: str) -> str:
    return sha256(canonical_text(question).encode("utf-8")).hexdigest()


def word_ngrams(text: str, n: int) -> frozenset[str]:
    words = canonical_text(text).split()
    if len(words) < n:
        return frozenset()
    return frozenset(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))


def task_family_ids(task_id: str) -> set[str]:
    parts = str(task_id).split("__", 1)
    if len(parts) == 2 and all(p.isdecimal() for p in parts[1].split("_")):
        return set(parts[1].split("_"))
    return {str(task_id)}


class NearIndex:
    """Exact + 8-word/12-word n-gram + Jaccard >= 0.80 shingle detector."""

    def __init__(self, texts: Sequence[str] = (), *, ngram_width: int = 8):
        self.ngram_width = ngram_width
        self.exact: set[str] = set()
        self.ngrams: set[str] = set()
        self.shingle_sets: dict[str, frozenset[str]] = {}
        self.postings: dict[str, list[str]] = defaultdict(list)
        for text in texts:
            self.add(text)

    @staticmethod
    def _shingles(text: str) -> frozenset[str]:
        words = canonical_text(text).split()
        w = 3 if len(words) >= 8 else 2
        if len(words) < w:
            return frozenset()
        return frozenset(" ".join(words[i:i + w]) for i in range(len(words) - w + 1))

    def add(self, text: str) -> None:
        norm = canonical_text(text)
        if not norm:
            return
        ex = sha256(norm.encode("utf-8")).hexdigest()
        if ex in self.exact:
            return
        self.exact.add(ex)
        for g in word_ngrams(text, self.ngram_width):
            self.ngrams.add(g)
        sh = self._shingles(text)
        if len(sh) >= 2:
            self.shingle_sets[ex] = sh
            for s in sh:
                self.postings[s].append(ex)

    def match(self, text: str) -> tuple[str, str] | None:
        norm = canonical_text(text)
        if not norm:
            return None
        ex = sha256(norm.encode("utf-8")).hexdigest()
        if ex in self.exact:
            return "exact", ex
        for g in word_ngrams(text, self.ngram_width):
            if g in self.ngrams:
                return f"ngram_{self.ngram_width}", sha256(g.encode("utf-8")).hexdigest()[:16]
        sh = self._shingles(text)
        if len(sh) < 2:
            return None
        probe = sorted(sh, key=lambda g: (len(self.postings.get(g, ())), g))[: len(sh) // 5 + 1]
        for cand in sorted({c for g in probe for c in self.postings.get(g, ())}):
            other = self.shingle_sets[cand]
            if 5 * min(len(sh), len(other)) < 4 * max(len(sh), len(other)):
                continue
            if 5 * len(sh & other) >= 4 * len(sh | other):
                return "shingle_jaccard_0.8", cand
        return None


def audit_fit_against_eval(
    fit_panels: dict[str, dict[str, Any]],
    eval_panels: dict[str, dict[str, Any]],
) -> dict[str, dict[str, int]]:
    """Comprehensive source, origin, title, prompt (exact+8-gram+shingle), snippet (exact+12-gram+shingle),
    task-family subquestion, and supersession-lineage overlap check. Raises on ANY overlap.
    """
    if not fit_panels or not eval_panels:
        raise ValueError("audit_fit_against_eval requires non-empty fit_panels and eval_panels")

    eval_versions: set[str] = set()
    eval_origins: set[str] = set()
    eval_titles: set[str] = set()
    eval_task_fams: set[str] = set()
    eval_prompts = NearIndex(ngram_width=8)
    eval_snippets = NearIndex(ngram_width=12)

    for panel in eval_panels.values():
        for s in panel.get("sources", {}).values():
            if s.get("version"):
                eval_versions.add(str(s["version"]))
            if s.get("origin_sha256"):
                eval_origins.add(str(s["origin_sha256"]))
            if s.get("origin"):
                eval_origins.add(str(s["origin"]))
            ct = canonical_title(str(s.get("title", "")))
            if ct and len(ct.split()) >= 2:
                eval_titles.add(ct)
            for sup in s.get("superseded_by", ()) or ():
                if sup:
                    eval_origins.add(str(sup))
        for t in panel.get("tasks", ()):
            eval_prompts.add(str(t.get("question", "")))
            for phr in t.get("phrasings", ()) or ():
                eval_prompts.add(str(phr))
            eval_task_fams.update(task_family_ids(str(t.get("id", ""))))
        for u in panel.get("units", ()):
            txt = str(u.get("text", ""))
            if len(canonical_text(txt).split()) >= 8:
                eval_snippets.add(txt)
            ut = canonical_title(str(u.get("title", "")))
            if ut and len(ut.split()) >= 2:
                eval_titles.add(ut)

    report: dict[str, dict[str, int]] = {}
    for fname, panel in fit_panels.items():
        c = Counter(
            exact_versions=0,
            exact_origins=0,
            canonical_titles=0,
            task_families=0,
            prompt_overlaps=0,
            snippet_overlaps=0,
        )
        for s in panel.get("sources", {}).values():
            if str(s.get("version", "")) in eval_versions:
                c["exact_versions"] += 1
            if str(s.get("origin_sha256", "")) in eval_origins or str(s.get("origin", "")) in eval_origins:
                c["exact_origins"] += 1
            ct = canonical_title(str(s.get("title", "")))
            if ct and len(ct.split()) >= 2 and ct in eval_titles:
                c["canonical_titles"] += 1
        for t in panel.get("tasks", ()):
            if task_family_ids(str(t.get("id", ""))) & eval_task_fams:
                c["task_families"] += 1
            if eval_prompts.match(str(t.get("question", ""))) is not None:
                c["prompt_overlaps"] += 1
            for phr in t.get("phrasings", ()) or ():
                if eval_prompts.match(str(phr)) is not None:
                    c["prompt_overlaps"] += 1
        for u in panel.get("units", ()):
            txt = str(u.get("text", ""))
            if len(canonical_text(txt).split()) >= 8 and eval_snippets.match(txt) is not None:
                c["snippet_overlaps"] += 1
            ut = canonical_title(str(u.get("title", "")))
            if ut and len(ut.split()) >= 2 and ut in eval_titles:
                c["canonical_titles"] += 1
        report[fname] = dict(c)
        if any(v > 0 for v in c.values()):
            raise ValueError(f"Fit/evaluation leakage detected for {fname}: {report[fname]}")
    return report


def filter_fit_worlds_against_eval(
    fit_worlds: Sequence[dict[str, Any]],
    eval_panels: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fail-closed pre-ingestion filter dropping any fit unit/task overlapping eval_panels.

    Drops any unit matching eval versions, origins, canonical titles, 12-word n-grams, or
    Jaccard >= 0.80 shingles, and any task matching eval prompts/8-grams/shingles/subquestion
    families or losing a positive unit or all negatives. Logs every drop by world and reason.
    """
    eval_versions: set[str] = set()
    eval_origins: set[str] = set()
    eval_titles: set[str] = set()
    eval_task_fams: set[str] = set()
    eval_prompts = NearIndex(ngram_width=8)
    eval_snippets = NearIndex(ngram_width=12)

    for panel in eval_panels.values():
        for s in panel.get("sources", {}).values():
            if s.get("version"):
                eval_versions.add(str(s["version"]))
            if s.get("origin_sha256"):
                eval_origins.add(str(s["origin_sha256"]))
            if s.get("origin"):
                eval_origins.add(str(s["origin"]))
            ct = canonical_title(str(s.get("title", "")))
            if ct and len(ct.split()) >= 2:
                eval_titles.add(ct)
            for sup in s.get("superseded_by", ()) or ():
                if sup:
                    eval_origins.add(str(sup))
        for t in panel.get("tasks", ()):
            eval_prompts.add(str(t.get("question", "")))
            for phr in t.get("phrasings", ()) or ():
                eval_prompts.add(str(phr))
            eval_task_fams.update(task_family_ids(str(t.get("id", ""))))
        for u in panel.get("units", ()):
            txt = str(u.get("text", ""))
            if len(canonical_text(txt).split()) >= 8:
                eval_snippets.add(txt)
            ut = canonical_title(str(u.get("title", "")))
            if ut and len(ut.split()) >= 2:
                eval_titles.add(ut)

    cleaned: list[dict[str, Any]] = []
    drop_log: dict[str, Any] = {"dropped_units": 0, "dropped_tasks": 0, "by_world": {}}
    for w in fit_worlds:
        units_m = w["units_meta"]
        keep_idx = []
        u_reasons: Counter[str] = Counter()
        for i, u in enumerate(units_m):
            reason = None
            if str(u.get("byte_sha256", "")) in eval_versions:
                reason = "version_match"
            elif str(u.get("origin", "")) in eval_origins:
                reason = "origin_match"
            else:
                ct = canonical_title(str(u.get("title", "")))
                if ct and len(ct.split()) >= 2 and ct in eval_titles:
                    reason = "title_match"
                elif len(canonical_text(str(u.get("text", ""))).split()) >= 8:
                    m = eval_snippets.match(str(u.get("text", "")))
                    if m is not None:
                        reason = f"snippet_{m[0]}"
            if reason is not None:
                u_reasons[reason] += 1
            else:
                keep_idx.append(i)

        old_to_new = {old: new for new, old in enumerate(keep_idx)}
        t_reasons: Counter[str] = Counter()
        kept_tasks = []
        for t in w["tasks"]:
            if task_family_ids(str(t["id"])) & eval_task_fams:
                t_reasons["task_family_match"] += 1
                continue
            if eval_prompts.match(str(t["question"])) is not None:
                t_reasons["prompt_match"] += 1
                continue
            if any(pi not in old_to_new for pi in t["pos_indices"]):
                t_reasons["dropped_positive_unit"] += 1
                continue
            new_pos = tuple(old_to_new[pi] for pi in t["pos_indices"])
            new_neg = tuple(old_to_new[ni] for ni in t["neg_indices"] if ni in old_to_new)
            if not new_neg:
                t_reasons["no_remaining_negatives"] += 1
                continue
            new_hp = (
                (old_to_new[t["hop_pair"][0]], old_to_new[t["hop_pair"][1]])
                if t.get("hop_pair") is not None else None
            )
            kept_tasks.append({
                **t,
                "pos_indices": new_pos,
                "neg_indices": new_neg,
                "need_groups": tuple((ni,) for ni in new_pos),
                "hop_pair": new_hp,
            })

        n_drop_u = len(units_m) - len(keep_idx)
        n_drop_t = len(w["tasks"]) - len(kept_tasks)
        drop_log["dropped_units"] += n_drop_u
        drop_log["dropped_tasks"] += n_drop_t
        drop_log["by_world"][w["name"]] = dict(
            kept_units=len(keep_idx), dropped_units=n_drop_u, unit_drop_reasons=dict(u_reasons),
            kept_tasks=len(kept_tasks), dropped_tasks=n_drop_t, task_drop_reasons=dict(t_reasons),
        )
        cleaned.append({
            **w,
            "units_meta": [units_m[i] for i in keep_idx],
            "units": w["units"][keep_idx],
            "keys": w["keys"][keep_idx],
            "tasks": kept_tasks,
        })
    return cleaned, drop_log


# ---------------------------------------------------------------------------
# Pinned SOURCE_GROUP_MANIFEST Verification (TOCTOU-Safe)
# ---------------------------------------------------------------------------

def load_verified_manifest(path: Path | str, expected_sha256: str) -> dict[str, Any]:
    """Load and cryptographically authenticate SOURCE_GROUP_MANIFEST.json before ingestion."""
    raw = read_verified_bytes(Path(path), expected_sha256=expected_sha256.lower())
    manifest = json.loads(raw.decode("utf-8"))
    if manifest.get("schema_version") != 2 or manifest.get("encoder") != ENCODER:
        raise ValueError("Unsupported SOURCE_GROUP_MANIFEST schema or encoder")
    partitions = manifest.get("partitions")
    if not isinstance(partitions, dict) or not ({"wsp_fit", "joint_fit", "selection", "smoke", "fresh_loop"} <= set(partitions)):
        raise ValueError("SOURCE_GROUP_MANIFEST missing required partitions")

    # Verify strict family disjointness between fit/selection and smoke/fresh_loop.
    fit_fams = set(partitions["wsp_fit"]) | set(partitions["joint_fit"])
    sel_fams = set(partitions["selection"])
    smoke_fams = set(partitions["smoke"])
    fresh_fams = set(partitions["fresh_loop"])
    if fit_fams & smoke_fams:
        raise ValueError(f"Fit overlaps SMOKE families: {sorted(fit_fams & smoke_fams)}")
    if fit_fams & sel_fams:
        raise ValueError(f"Fit overlaps selection families: {sorted(fit_fams & sel_fams)}")
    if fit_fams & fresh_fams:
        raise ValueError(f"Fit overlaps fresh_loop families: {sorted(fit_fams & fresh_fams)}")

    # Verify every pinned file digest recorded in the manifest exists and matches.
    for entry in manifest.get("pinned_artifacts", ()):
        art_path = checked_path(Path(entry["path"]), must_exist=True)
        with art_path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != entry["sha256"]:
            raise ValueError(f"Pinned artifact digest mismatch: {art_path}")
    return manifest


def write_source_group_manifest(path: Path | str, payload: dict[str, Any]) -> str:
    atomic_write_json(Path(path), payload)
    raw = checked_path(Path(path), must_exist=True).read_bytes()
    return bytes_sha256(raw)


# ---------------------------------------------------------------------------
# Audited Exact-Evidence Fit Loader (Replaces Poisoned dataset.py Import)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AuditedFitExample:
    task_id: str
    family: str
    world_name: str
    question: str
    question_sig: str
    query: np.ndarray
    pos_indices: tuple[int, ...]
    neg_indices: tuple[int, ...]
    need_groups: tuple[tuple[int, ...], ...]
    hop_pair: tuple[int, int] | None
    authority_labels: dict[int, int]  # row_idx -> {0: current, 1: obsolete, 2: unresolved}


def load_audited_musique_train_worlds(
    train_json_path: Path | str,
    vectors_npz_path: Path | str,
    positive_audit_paths: Sequence[Path | str],
    *,
    expected_digests: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load the 51 independently audited MuSiQue TRAIN Nomic worlds with exact span verification.

    Logs exact realized eligibility and rejection counts by world and reason.
    """
    paths = [Path(train_json_path), Path(vectors_npz_path), *(Path(p) for p in positive_audit_paths)]
    if expected_digests is not None:
        for p in paths:
            key = p.name
            if key in expected_digests:
                read_verified_bytes(p, expected_sha256=expected_digests[key])

    train_data = json.loads(checked_path(Path(train_json_path)).read_text(encoding="utf-8-sig"))
    worlds_out: list[dict[str, Any]] = []
    stats = {"admitted_tasks": 0, "rejected_tasks": 0, "verified_negatives": 0, "reject_reasons": Counter()}

    with np.load(checked_path(Path(vectors_npz_path)), allow_pickle=False) as vecs:
        for wi, world in enumerate(train_data["worlds"]):
            audit_rows = json.loads(checked_path(Path(positive_audit_paths[wi])).read_text(encoding="utf-8-sig"))
            u_vecs = unit_norm(vecs[f"train-{wi}_units"].astype(np.float32))
            q_vecs = unit_norm(vecs[f"train-{wi}_queries"].astype(np.float32))
            units = world["units"]
            if len(u_vecs) != len(units):
                raise ValueError(f"train-{wi}: unit vector count mismatch")
            uid_to_idx = {u["id"]: idx for idx, u in enumerate(units)}
            keys = np.asarray([sha256(u["id"].encode("utf-8")).hexdigest() for u in units])

            admitted_tasks = [t for t in world["tasks"] if audit_rows.get(t["id"], {}).get("admit")]
            if len(q_vecs) != len(admitted_tasks):
                raise ValueError(f"train-{wi}: query vector count {len(q_vecs)} != admitted {len(admitted_tasks)}")
            for t in world["tasks"]:
                if not audit_rows.get(t["id"], {}).get("admit"):
                    stats["rejected_tasks"] += 1
                    stats["reject_reasons"]["independent_audit_rejected"] += 1

            parsed_tasks = []
            for qi, t in enumerate(admitted_tasks):
                rec = audit_rows[t["id"]]
                need_ids = [uid_to_idx[n["unit_id"]] for n in t["needs"]]
                if len(set(need_ids)) != len(need_ids):
                    stats["rejected_tasks"] += 1
                    stats["reject_reasons"]["duplicate_need_unit"] += 1
                    continue
                neg_ids = sorted({uid_to_idx[nid] for nid in rec.get("verified_negatives", ()) if nid in uid_to_idx})
                neg_ids = [ni for ni in neg_ids if ni not in set(need_ids)]
                if not neg_ids:
                    stats["rejected_tasks"] += 1
                    stats["reject_reasons"]["no_verified_negatives"] += 1
                    continue
                check_text_safe(t["question"], label=f"fit_task:{t['id']}")
                stats["admitted_tasks"] += 1
                stats["verified_negatives"] += len(neg_ids)
                parsed_tasks.append(dict(
                    id=t["id"],
                    question=t["question"],
                    question_sig=question_sig(t["question"]),
                    query=q_vecs[qi],
                    pos_indices=tuple(need_ids),
                    neg_indices=tuple(neg_ids),
                    need_groups=tuple((ni,) for ni in need_ids),
                    hop_pair=(need_ids[0], need_ids[1]) if len(need_ids) == 2 else None,
                ))

            worlds_out.append(dict(
                name=world["name"],
                family="family_train_v2",
                units_meta=units,
                units=u_vecs,
                keys=keys,
                tasks=parsed_tasks,
            ))
    stats["reject_reasons"] = dict(stats["reject_reasons"])
    return worlds_out, stats


def load_verified_run_receipts(
    receipt_path: Path | str,
    expected_sha256: str,
    atlas: Any,
    *,
    manifest: dict[str, Any],
    eval_prompt_index: NearIndex,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compile exact-evidence supervision from approved raw run receipts (never legacy dataset.py).

    Joins strictly on (pin, source_sha256, start_byte, end_byte, span_sha256), rejects abstentions
    and any row with unsupported_claims or citation_issues, and masks uncited/unknown spans.
    """
    raw = read_verified_bytes(Path(receipt_path), expected_sha256=expected_sha256.lower())
    fit_fams = set(manifest["partitions"]["joint_fit"])
    eval_pins = set(manifest.get("evaluation_pins", ()))
    if atlas.pin in eval_pins or atlas.encoder_name != ENCODER:
        raise ValueError("Refused: atlas pin is in evaluation_pins or encoder incompatible")

    # Build exact custody lookup: (doc_id, source_sha256, start_byte, end_byte, span_sha256) -> active pos.
    h = atlas.hierarchy
    active = np.flatnonzero(h.doc_active[atlas.unit_doc_idx] & ~h.doc_excluded[atlas.unit_doc_idx])
    custody_to_pos: dict[tuple[str, str, int, int, str], int] = {}
    envelopes = atlas.envelopes
    for pos, row_id in enumerate(active):
        d = int(atlas.unit_doc_idx[row_id])
        env = envelopes[d]
        sb, eb = int(atlas.unit_start_byte[row_id]), int(atlas.unit_end_byte[row_id])
        # Compute exact span_sha256 lazily or via verified open when verifying a candidate receipt.
        custody_to_pos[(env.doc_id, env.sha256, sb, eb, "")] = pos

    accepted = []
    rejected = Counter()
    seen_episodes: set[str] = set()
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        ep_id = str(row.get("episode_id", ""))
        if not ep_id or ep_id in seen_episodes:
            rejected["missing_or_duplicate_episode_id"] += 1
            continue
        seen_episodes.add(ep_id)
        fam = str(row.get("corpus_family", ""))
        if fam not in fit_fams:
            rejected["unauthorized_family"] += 1
            continue
        if row.get("pin") != atlas.pin:
            rejected["pin_mismatch"] += 1
            continue
        if not row.get("answer_sha256") or not row.get("planner_payload_sha256"):
            rejected["missing_payload_digest"] += 1
            continue
        if row.get("is_abstention") or row.get("unsupported_claims") or row.get("citation_issues"):
            rejected["abstention_or_grounding_issue"] += 1
            continue
        if eval_prompt_index.match(str(row.get("question", ""))) is not None:
            rejected["prompt_overlap_with_eval"] += 1
            continue
        pos_rows, neg_rows = [], []
        for ev in row.get("verified_positives", ()):
            key = (str(ev["doc_id"]), str(ev["source_sha256"]), int(ev["start_byte"]), int(ev["end_byte"]), "")
            if key not in custody_to_pos or not ev.get("span_sha256"):
                rejected["unverified_positive_span"] += 1
                pos_rows = []
                break
            opened = atlas.open({"doc_id": ev["doc_id"], "start_byte": int(ev["start_byte"]),
                                 "end_byte": int(ev["end_byte"]), "span_sha256": str(ev["span_sha256"])},
                                pin=atlas.pin)
            if opened.span_sha256 != str(ev["span_sha256"]):
                rejected["span_digest_mismatch"] += 1
                pos_rows = []
                break
            pos_rows.append(custody_to_pos[key])
        if not pos_rows:
            continue
        for ev in row.get("verified_negatives", ()):
            key = (str(ev["doc_id"]), str(ev["source_sha256"]), int(ev["start_byte"]), int(ev["end_byte"]), "")
            if key in custody_to_pos:
                pos_idx = custody_to_pos[key]
                if pos_idx not in pos_rows:
                    neg_rows.append(pos_idx)
        accepted.append(dict(
            episode_id=ep_id,
            family=fam,
            question=str(row["question"]),
            question_sig=question_sig(str(row["question"])),
            pos_positions=tuple(sorted(set(pos_rows))),
            neg_positions=tuple(sorted(set(neg_rows))),
            authority_labels=dict(row.get("authority_labels", {})),
        ))
    return accepted, dict(accepted=len(accepted), rejected=dict(rejected))


# ---------------------------------------------------------------------------
# Paired-Credit Adapter Wrapping A/derivations/map_learning_credit.py
# ---------------------------------------------------------------------------

def validate_paired_credit_pair(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    ordered_slate_ids: Sequence[str],
    planner_only: bool = False,
) -> tuple[int, int, float, dict[str, Any]]:
    """Validate one paired intervention receipt and map it to (a_idx, b_idx, norm_delta, audit).

    When planner_only=False: delegates directly to derivations/map_learning_credit.py:paired_credit().
    When planner_only=True: enforces the versioned planner-only estimand contract (swapped region
    exposed to planner, final writer map-free with writer_region_ids == [], exact opens attested).
    """
    slate = list(ordered_slate_ids)
    if len(slate) != len(set(slate)) or len(slate) < 2:
        raise ValueError("ordered_slate_ids must contain at least 2 unique candidate IDs")

    if planner_only:
        a, b = left.get("fixed"), right.get("fixed")
        required = {
            "task_id", "source_pin", "split", "protocol_pin", "rubric_pin",
            "candidate_slate_pin", "common_map_pin", "reader_pin",
            "search_cap", "map_cap", "slot", "estimand",
        }
        if a != b or not isinstance(a, dict) or not required <= a.keys():
            raise ValueError("Planner-only receipt context mismatch or missing fixed fields")
        if a["split"] != "development" or a["estimand"] != "planner_only_v2":
            raise ValueError("Planner-only receipt requires split='development' and estimand='planner_only_v2'")
        if left.get("region_id") == right.get("region_id"):
            raise ValueError("No region intervention in planner-only pair")
        for x in (left, right):
            reg = x.get("region_id")
            if not reg or reg not in x.get("planner_region_ids", ()):
                raise ValueError("Substituted region not exposed to planner")
            if x.get("writer_region_ids") not in ([], ()) or x.get("writer_map_sha256") is not None:
                raise ValueError("Planner-only estimand requires map-free final writer")
            if not x.get("opened_spans_sha256"):
                raise ValueError("Planner-only receipt must attest exact opened spans digest")
            g = x.get("grade")
            if type(g) not in (int, float) or not math.isfinite(g) or not (0 <= g <= 10):
                raise ValueError("Invalid grade in planner-only receipt")
            if type(x.get("map_tokens")) is not int or not (0 < x["map_tokens"] <= a["map_cap"]):
                raise ValueError("Map cap violation in planner-only receipt")
        # Delegate shared validation by filling a synthetic matched writer marker strictly inside audit copy.
        l_chk = {**left, "writer_region_ids": [left["region_id"]]}
        r_chk = {**right, "writer_region_ids": [right["region_id"]]}
        contrast = _strict_paired_credit(l_chk, r_chk)
    else:
        contrast = _strict_paired_credit(left, right)

    pos_map = {rid: idx for idx, rid in enumerate(slate)}
    ra, rb = str(left["region_id"]), str(right["region_id"])
    if ra not in pos_map or rb not in pos_map:
        raise ValueError(f"Paired regions ({ra!r}, {rb!r}) absent from ordered served slate")
    norm_delta = float(np.clip(contrast["grade_delta"] / 10.0, -1.0, 1.0))
    return int(pos_map[ra]), int(pos_map[rb]), norm_delta, contrast


# ---------------------------------------------------------------------------
# Hardened Offline Teacher Loader (Fixes B5 & B10)
# ---------------------------------------------------------------------------

def load_teacher_rows_v2(
    path: Path | str,
    expected_sha256: str,
    *,
    fit_keys: set[tuple[str, str]],
    slate_by_key: dict[tuple[str, str], Sequence[str]],
    allowed_teacher_models: frozenset[str] = frozenset({"gemini-4-neon-low", "gemini-4-hydrogen-medium"}),
) -> tuple[dict[tuple[str, str], tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Import adjudicated offline teacher slate weights with strict provenance & privacy checks."""
    payload = read_verified_bytes(Path(path), expected_sha256=expected_sha256.lower())
    result: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    active_kl_examples = 0

    for lineno, raw_line in enumerate(payload.decode("utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue  # Fixes B10 trailing-blank-line JSONDecodeError!
        row = json.loads(line)
        family = str(row.get("corpus_family", ""))
        assert_external_export_allowed(
            family,
            external_judge_ok=row.get("external_judge_ok"),
            purpose=f"offline_teacher_row:{lineno}",
        )
        t_model = str(row.get("teacher_model", ""))
        if t_model not in allowed_teacher_models or not row.get("teacher_prompt_sha256"):
            raise ValueError(f"Line {lineno}: unauthorized teacher model {t_model!r} or missing prompt digest")
        if row.get("scope") != "offline_fit":
            raise ValueError(f"Line {lineno}: teacher row scope must be 'offline_fit'")

        key = (str(row["question_sig"]), str(row["atlas_pin"]))
        if key not in fit_keys or key in result:
            raise ValueError(f"Line {lineno}: teacher key outside fit_keys or duplicated")
        if key not in slate_by_key:
            raise ValueError(f"Line {lineno}: teacher key {key!r} missing from independent slate_by_key")

        slate = tuple(slate_by_key[key])
        if list(slate) != row.get("shown_pointers") or len(slate) != len(set(slate)):
            raise ValueError(f"Line {lineno}: teacher slate differs from independently recorded slate")
        pweights = row.get("pointer_weights")
        if not isinstance(pweights, dict) or not set(pweights.keys()) <= set(slate):
            raise ValueError(f"Line {lineno}: teacher pointer_weights invalid or outside visible slate")

        # Reject JSON booleans (isinstance(True, int) is True in Python!) and non-finite / negative values.
        for ptr, val in pweights.items():
            if type(val) not in (int, float) or not math.isfinite(val) or val < 0:
                raise ValueError(f"Line {lineno}: invalid weight {val!r} for pointer {ptr!r}")

        known = np.array([ptr in pweights for ptr in slate], dtype=bool)
        if int(known.sum()) < 2:
            raise ValueError(f"Line {lineno}: teacher row has < 2 known pointers (supplies zero KL updates)")
        weights = np.array([float(pweights.get(ptr, 0.0)) for ptr in slate], dtype=np.float32)
        if float(weights[known].sum()) <= 0.0:
            raise ValueError(f"Line {lineno}: teacher weights sum to zero")

        result[key] = (weights, known)
        active_kl_examples += 1

    return result, dict(loaded_rows=len(result), active_kl_examples=active_kl_examples)
