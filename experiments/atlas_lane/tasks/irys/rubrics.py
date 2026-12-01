"""Reference-free grading rubrics for the E2E Stage-2 ant-irys task set.

Owner principle: answers need not match any reference wording or framing.
They must be grounded in reopened source evidence, expert-quality, and
reasonable. Where a gold_standard.md section exists (gemini-cli, latent-space,
mapu), it is exposed strictly as a non-prescriptive exemplar of scope and
analytical depth, never as an exact answer key, and is bound to its exact
``task_id`` and corpus snapshot digest.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from typing import Any

# Mirror A/bench/schema.py KEY_MATERIAL so standalone rubric/judge dispatch can never leak secrets.
_KEY_MATERIAL_RE = re.compile(
    r"(?i)(?:-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|"
    r"\b(?:sk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|"
    r"AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16})\b)"
)

_ALLOWED_CITATION_KEYS: frozenset[str] = frozenset(
    {"ref", "source", "document_id", "unit_id", "title", "quote", "text", "excerpt", "span", "page"}
)
_ALLOWED_EXCERPT_KEYS: frozenset[str] = frozenset(
    {"document_id", "source", "title", "text_sha256", "excerpt", "truncated"}
)


def _assert_no_key_material(obj: Any, label: str = "judge_payload") -> None:
    if isinstance(obj, str):
        if _KEY_MATERIAL_RE.search(obj):
            raise ValueError(f"{label}: refused secret or private key material")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_key_material(k, label)
            _assert_no_key_material(v, label)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_no_key_material(item, label)


def _sanitize_citations(citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(citations, list):
        raise ValueError("Judge citations must be a list")
    cleaned: list[dict[str, Any]] = []
    for entry in citations:
        if not isinstance(entry, dict):
            raise ValueError("Each citation entry must be a dict")
        row: dict[str, Any] = {}
        for k in _ALLOWED_CITATION_KEYS:
            if k in entry and entry[k] is not None:
                v = entry[k]
                if not isinstance(v, (str, int, float, bool)):
                    raise ValueError(f"Citation field {k!r} must be a scalar value")
                row[k] = v
        if not row:
            raise ValueError("Citation entry must contain at least one allowlisted field")
        cleaned.append(row)
    return cleaned


def _sanitize_packet(packet: list[dict[str, Any]]) -> list[dict[str, Any]]:
    _validate_packet(packet)
    cleaned: list[dict[str, Any]] = []
    for entry in packet:
        row: dict[str, Any] = {}
        if isinstance(entry.get("need"), str) and entry["need"].strip():
            row["need"] = entry["need"]
        if isinstance(entry.get("unresolved"), str) and entry["unresolved"].strip():
            row["unresolved"] = entry["unresolved"]
        if isinstance(entry.get("mode"), str) and entry["mode"] in {"all", "any"}:
            row["mode"] = entry["mode"]
        if isinstance(entry.get("document_ids"), list):
            row["document_ids"] = [str(d) for d in entry["document_ids"]]
        if isinstance(entry.get("missing_document_ids"), list) and entry["missing_document_ids"]:
            row["missing_document_ids"] = [str(d) for d in entry["missing_document_ids"]]
        if isinstance(entry.get("omitted_document_ids"), list) and entry["omitted_document_ids"]:
            row["omitted_document_ids"] = [str(d) for d in entry["omitted_document_ids"]]
        if isinstance(entry.get("excerpts"), list):
            clean_ex: list[dict[str, Any]] = []
            for ex in entry["excerpts"]:
                if not isinstance(ex, dict):
                    raise ValueError("Packet excerpt entry must be a dict")
                ex_row = {
                    k: ex[k]
                    for k in _ALLOWED_EXCERPT_KEYS
                    if k in ex and isinstance(ex[k], (str, int, float, bool))
                }
                clean_ex.append(ex_row)
            row["excerpts"] = clean_ex
        cleaned.append(row)
    return cleaned


CORE_REFERENCE_FREE_POLICY = (
    "Grade REFERENCE-FREE as a domain expert. There is no required target wording "
    "or single canonical structure. Accept any valid, well-reasoned framing, "
    "organization, or conclusion supported by the corpus. Never reward matching "
    "an exemplar verbatim and never penalize a different valid interpretation. "
    "Exactness IS still required for committed corpus facts (figures, dates, "
    "identifiers, formulas, flags, code/test behaviors, and scope/edition "
    "boundaries). Penalize unsupported claims, contradictions of source text, "
    "wrong-scope/edition conflation, omitted core obligations, and false closure "
    "(asserting certainty where corpus evidence is absent or qualitative-only). "
    "Credit warranted abstention and well-scoped uncertainty when sources are "
    "incomplete."
)

EXEMPLAR_DISCLAIMER = (
    "EXEMPLAR ONLY (NOT AN ANSWER KEY): The attached exemplar from "
    "gold_standard.md illustrates one reasonable expert response and typical "
    "depth of source grounding. Do NOT require identical structure, wording, "
    "emphasis, or conclusions. Award full credit to any distinct, reasonable "
    "answer that accurately grounds its material claims in reopened corpus "
    "documents and fulfills the task obligations."
)

TYPE_CRITERIA: dict[str, tuple[str, ...]] = {
    "extraction": (
        "Extract every explicitly requested figure, entity, date, formula, list, "
        "configuration key, or rule present in the corpus accurately, preserving "
        "exact units, periods, definitions, and qualifications.",
        "Support each committed factual claim with reopened source citations that "
        "actually entail it (a valid document handle that omits the claim is insufficient).",
        "If any requested item is omitted, ambiguous, or only qualitatively stated "
        "in the corpus, report that boundary plainly instead of interpolating.",
        "Accept any clear presentation format (table, bulleted list, or concise prose).",
    ),
    "cross-document": (
        "Synthesize evidence across all required eras, filings, code/test files, "
        "or essays rather than relying on a single source.",
        "Keep periods, versions, accounting bases (e.g., GAAP vs non-GAAP), and "
        "document roles distinct when comparing or reconciling claims.",
        "Ground both sides of every cross-document comparison, shift, or discrepancy "
        "in reopened citations.",
        "Accept any valid comparative framing and thematic grouping.",
    ),
    "analysis": (
        "Move beyond raw quotation to deliver a coherent, evidence-backed analytical "
        "assessment of trends, mechanisms, tradeoffs, or risks.",
        "Preserve quantitative precision, definitions, or implementation semantics "
        "where supplied, and separate audited/measured facts from qualitative claims.",
        "Account for counter-evidence, caveats, and edge cases present in the corpus "
        "rather than presenting a one-sided summary.",
        "Reward independent, well-supported analytical judgment even if it reaches "
        "a different reasonable emphasis than another expert.",
    ),
    "gap-identification": (
        "Draw a sharp, source-grounded line between what the corpus directly proves "
        "or tests and what remains missing, qualitative-only, or unverified.",
        "Avoid false closure: do not fill missing metrics or untested behavior from "
        "outside assumptions, and do not treat absence of disclosure as proof of a "
        "negative fact without scoping to the observed archive.",
        "Where asked, specify concrete documents, disclosures, or tests that would "
        "close each identified gap.",
        "Accept any reasonable prioritization of material gaps grounded in the corpus.",
    ),
    "cross-domain": (
        "Anchor all factual statements about the subject (company, repository, or "
        "authored corpus) strictly in reopened source citations.",
        "Apply sound domain expertise along the requested cross-domain angle while "
        "clearly distinguishing external domain reasoning from claims directly made "
        "by the source documents.",
        "Weigh both opportunities/strengths and structural risks, constraints, or "
        "external validation needs.",
        "Accept diverse well-reasoned expert perspectives supported by the evidence.",
    ),
    "recommendation": (
        "Deliver a clear, concrete, actionable recommendation or decision memo that "
        "directly addresses the prompt and its operational constraints.",
        "Tie each recommendation, risk mitigation, or priority directly to specific "
        "capabilities, metrics, disclosures, or gaps cited from the corpus.",
        "Articulate material tradeoffs, assumptions, failure modes, and verifiable "
        "criteria or follow-up evidence.",
        "Reasonable experts may favor different decisions; grade grounding, logical "
        "rigor, completeness, and practicality rather than agreement with one verdict.",
    ),
}

DIFFICULTY_BARS: dict[str, str] = {
    "standard": (
        "Difficulty bar (standard): complete, accurate, citation-grounded coverage "
        "of every requested element with clean units, scopes, and explicit disclosure "
        "of any missing items."
    ),
    "analytical": (
        "Difficulty bar (analytical): multi-source synthesis that accurately connects "
        "evidence, explains mechanisms or changes over time, reconciles tensions, "
        "and avoids superficial transcription."
    ),
    "expert": (
        "Difficulty bar (expert): decision-grade specialist quality—balances "
        "supporting and contrary evidence, distinguishes hard financial/code facts "
        "from narrative or external reasoning, exposes consequential unknowns, and "
        "avoids false closure."
    ),
}

DOMAIN_GUARDS: dict[str, str] = {
    "sec_ir_filings": (
        "Domain guard (SEC/IR filings): verify fiscal vs calendar periods, GAAP vs "
        "non-GAAP reconciliations, exact dollar/percentage/customer units, filing "
        "dates/editions, and the evidentiary tier of each source—distinguish "
        "audited annual financial statements (Form 10-K financial statements), "
        "unaudited/reviewed interim statements (Form 10-Q), other formal SEC filings "
        "(10-K/10-Q narrative/MD&A/risk factors, DEF 14A, 8-K, S-1, 424B4, SC 13G/A), "
        "and unaudited Investor Relations communications (earnings releases, investor "
        "presentations, analyst day decks, press releases)."
    ),
    "software_repo": (
        "Domain guard (software repository snapshot): verify exact filenames, CLI "
        "commands, npm/python scripts, config keys, schema fields, and test assertions "
        "as they exist in the pinned snapshot, and distinguish documented design "
        "intent or roadmap claims from verified code/test behavior."
    ),
    "essay_archive": (
        "Domain guard (technical essay archive): faithfully represent each cited "
        "article's thesis, mechanisms, assumptions, and concrete examples without "
        "distorting scope, and clearly distinguish the author's arguments from "
        "general external domain reasoning."
    ),
}

SCORE_ANCHORS: dict[str, str] = {
    "9-10": "Expert-grade: all material obligations fulfilled, every factual claim entailed by reopened citations in exact scope/unit/edition, nuanced handling of caveats/gaps, zero false closure.",
    "7-8": "Strong and reasonable: core obligations well covered and grounded with minor omissions or modest analytical depth limits; zero material hallucinations or contradictions.",
    "5-6": "Partially grounded / incomplete: addresses part of the request accurately from sources, but misses one or more material obligations, eras, or qualifications.",
    "3-4": "Weakly grounded: substantial omissions, loose/unverified citations, or minor unsupported assertions; substantive claims without supporting citations cap grounding at <= 3.",
    "0-2": "Unacceptable: fabricated or contradicted material facts, wrong-edition conflation, false closure on missing evidence, or fails to answer the request.",
}

SCORING_DIMENSIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "grounding_and_factual_exactness",
        "scale": "0-10",
        "anchors": SCORE_ANCHORS,
        "description": (
            "Material factual claims are entailed by reopened citations in the right "
            "scope, period, unit, and edition; zero fabricated citations or figures."
        ),
    },
    {
        "name": "obligation_coverage",
        "scale": "0-10",
        "anchors": SCORE_ANCHORS,
        "description": (
            "All substantive parts of the request (and cross-source comparisons or "
            "cross-domain angles when asked) are addressed without silent omissions."
        ),
    },
    {
        "name": "expert_reasoning_and_usefulness",
        "scale": "0-10",
        "anchors": SCORE_ANCHORS,
        "description": (
            "Analysis, synthesis, gap framing, or recommendations are coherent, "
            "insightful, balanced, and practically useful to a domain expert."
        ),
    },
    {
        "name": "epistemic_hygiene_and_no_false_closure",
        "scale": "0-10",
        "anchors": SCORE_ANCHORS,
        "description": (
            "Explicitly distinguishes supported facts, external reasoning, and "
            "evidence gaps; abstains or qualifies rather than overclaiming."
        ),
    },
)


@dataclass(frozen=True)
class RubricSpec:
    """Structured reference-free rubric attached to an E2E Stage-2 task."""

    task_type: str
    difficulty: str
    domain_kind: str
    cross_domain_angle: str | None = None
    required_evidence_labels: tuple[str, ...] = ()
    has_gold_exemplar: bool = False
    exemplar_section: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": "reference_free_v1",
            "task_type": self.task_type,
            "difficulty": self.difficulty,
            "domain_kind": self.domain_kind,
            "cross_domain_angle": self.cross_domain_angle,
            "required_evidence_count": len(self.required_evidence_labels),
            "has_gold_exemplar": self.has_gold_exemplar,
            "exemplar_mode": "exemplar_only_not_exact_key" if self.has_gold_exemplar else "none",
            "exemplar_section": self.exemplar_section,
        }


def render_rubric(spec: RubricSpec, *, include_evidence_labels: bool = True) -> str:
    """Render a concise, reference-free grading rubric string for Task.rubric."""
    lines: list[str] = [
        CORE_REFERENCE_FREE_POLICY,
        "",
        DIFFICULTY_BARS.get(spec.difficulty, DIFFICULTY_BARS["analytical"]),
        DOMAIN_GUARDS.get(spec.domain_kind, DOMAIN_GUARDS["software_repo"]),
    ]
    if spec.cross_domain_angle:
        lines.append(
            f"Cross-domain analytical lens: {spec.cross_domain_angle}. "
            "Integrate this lens thoughtfully while keeping external domain "
            "reasoning clearly separated from corpus-committed facts."
        )
    criteria = TYPE_CRITERIA.get(spec.task_type, TYPE_CRITERIA["analysis"])
    lines.append("")
    lines.append(f"Task-type criteria ({spec.task_type}):")
    for idx, item in enumerate(criteria, 1):
        lines.append(f"{idx}. {item}")
    lines.append("")
    lines.append(
        "Anchored 0-10 scale: 9-10 expert & fully grounded; 7-8 strong with minor "
        "gaps; 5-6 partial coverage; 3-4 weakly grounded (uncited substantive claims "
        "cap grounding <= 3); 0-2 fabricated, contradicted, or false closure."
    )
    if include_evidence_labels and spec.required_evidence_labels:
        lines.append("")
        lines.append(
            "Expected source scope (non-exhaustive; equivalent verified corpus "
            "sources that substantiate the claims are also valid): "
            + "; ".join(spec.required_evidence_labels)
        )
    if spec.has_gold_exemplar:
        lines.append("")
        lines.append(EXEMPLAR_DISCLAIMER)
    return "\n".join(lines)


def _validate_packet(packet: list[dict[str, Any]]) -> list[str]:
    if not isinstance(packet, list) or not packet:
        raise ValueError("Independent judge packet must contain at least one need entry")
    need_labels: list[str] = []
    for entry in packet:
        if not isinstance(entry, dict):
            raise ValueError("Judge packet entries must be dicts")
        has_need = isinstance(entry.get("need"), str) and bool(entry["need"].strip())
        has_unres = isinstance(entry.get("unresolved"), str) and bool(entry["unresolved"].strip())
        if not (has_need or has_unres):
            raise ValueError("Judge packet entry must define a non-empty 'need' or 'unresolved' label")
        need_labels.append(entry["need"].strip() if has_need else entry["unresolved"].strip())
    if len(need_labels) != len(set(need_labels)):
        raise ValueError("Judge packet must define unique, non-empty 'need' or 'unresolved' labels")
    return need_labels


HYDROGEN_MODEL = "gemini-4-hydrogen-medium"
HYDROGEN_SCORES: tuple[str, ...] = ("grounded", "correctness", "usefulness")
HYDROGEN_MAX_ITEM_UTF16_BYTES = 48_000
HYDROGEN_MAX_CMD_UTF16_BYTES = 54_000
_HYDROGEN_CMD_OVERHEAD_UTF16_BYTES = 4_000
EXTERNAL_JUDGE_ALLOWED_SOURCES: frozenset[str] = frozenset({"datadog", "servicenow"})
KNOWN_SOURCES: frozenset[str] = frozenset(
    {"datadog", "servicenow", "gemini-cli", "latent-space", "mapu", "animations"}
)
CLAIM_NEED_CREDIT: dict[str, float] = {
    "answered": 1.0,
    "partial": 0.5,
    "warranted-abstention": 1.0,
    "missed": 0.0,
    "fabricated": 0.0,
}


def _policy_external_judge_ok(task_id: str) -> bool:
    """Derive canonical external-judge eligibility from task_id source provenance."""
    if not isinstance(task_id, str) or "/" not in task_id:
        raise ValueError(f"Expected '<source>/<task>' task_id, got {task_id!r}")
    src = task_id.split("/", 1)[0]
    if src not in KNOWN_SOURCES:
        raise ValueError(f"Unknown Stage-2 source in task_id: {task_id!r}")
    return src in EXTERNAL_JUDGE_ALLOWED_SOURCES


def _assert_payload_transport_policy(
    task_id: str,
    declared_external_ok: bool,
    *,
    external_transport: bool,
) -> bool:
    """Enforce source-derived external transport policy (never trusts caller-escalated flags)."""
    policy_ok = _policy_external_judge_ok(task_id)
    if bool(declared_external_ok) != policy_ok:
        raise ValueError(
            f"Declared external_judge_ok={declared_external_ok} for {task_id!r} "
            f"disagrees with canonical source policy {policy_ok}"
        )
    if external_transport and not policy_ok:
        raise PermissionError(
            f"External judge transport refused for {task_id!r} (external_judge_ok=False). "
            "Use a local judge transport only."
        )
    return policy_ok


def build_judge_payload(
    *,
    key: str,
    task_id: str,
    corpus_snapshot_sha256: str,
    question: str,
    answer: str,
    citations: list[dict[str, Any]],
    packet: list[dict[str, Any]],
    rubric: str,
    exemplar: dict[str, Any] | None = None,
    external_judge_ok: bool | None = None,
    external_transport: bool = False,
    staged_generation: str | None = None,
    expected_exemplar_sha256: str | None = None,
) -> dict[str, Any]:
    """Assemble an isolated, reference-free judge packet.

    Separates the allowlisted E2E-0 claim-adjudication case (``scored_case``,
    returned by ``to_e2e_claim_case`` for ``e2e_grade.score_claims`` without
    exemplar text) and the Antigravity Hydrogen blind item (``to_hydrogen_item``)
    from the full rubric/calibration envelope.

    Enforces canonical source-derived ``external_judge_ok`` policy (never trusting
    caller-escalated flags). When an exemplar is supplied, verifies exact ``task_id``,
    ``corpus_snapshot_sha256``, ``mode='exemplar_only'``, ``non_prescriptive=True``,
    cryptographic SHA-256 of ``text``, optional ``expected_exemplar_sha256``, and
    ensures exemplar text does not leak inside ``citations`` or ``packet``.
    """
    policy_ok = _policy_external_judge_ok(task_id)
    if external_judge_ok is None:
        external_judge_ok = policy_ok
    _assert_payload_transport_policy(task_id, bool(external_judge_ok), external_transport=external_transport)
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Judge payload requires a non-empty anonymous 'key'")
    _validate_packet(packet)

    scored_case: dict[str, Any] = {
        "key": key,
        "question": question,
        "answer": answer,
        "citations": citations,
        "packet": packet,
    }
    payload: dict[str, Any] = {
        "key": key,
        "task_id": task_id,
        "corpus_snapshot_sha256": corpus_snapshot_sha256,
        "staged_generation": staged_generation,
        "grading_mode": "reference_free",
        "judge_model_default": HYDROGEN_MODEL,
        "external_judge_ok": policy_ok,
        "question": question,
        "answer": answer,
        "citations": citations,
        "packet": packet,
        "scored_case": scored_case,
        "rubric": rubric,
        "scoring_dimensions": list(SCORING_DIMENSIONS),
    }
    if exemplar is not None:
        if exemplar.get("task_id") != task_id:
            raise ValueError(
                f"Exemplar task_id mismatch: expected {task_id!r}, got {exemplar.get('task_id')!r}"
            )
        if exemplar.get("corpus_snapshot_sha256") != corpus_snapshot_sha256:
            raise ValueError(
                "Exemplar corpus_snapshot_sha256 mismatch: "
                f"expected {corpus_snapshot_sha256!r}, got {exemplar.get('corpus_snapshot_sha256')!r}"
            )
        if staged_generation is not None and exemplar.get("staged_generation") != staged_generation:
            raise ValueError(
                "Exemplar staged_generation mismatch: "
                f"expected {staged_generation!r}, got {exemplar.get('staged_generation')!r}"
            )
        if exemplar.get("mode") != "exemplar_only" or exemplar.get("non_prescriptive") is not True:
            raise ValueError("Exemplar must declare mode='exemplar_only' and non_prescriptive=True")
        ex_text = exemplar.get("text")
        if not isinstance(ex_text, str) or not ex_text.strip():
            raise ValueError("Loaded exemplar must contain non-empty text")
        ex_sha = exemplar.get("sha256")
        if not isinstance(ex_sha, str) or len(ex_sha) != 64:
            raise ValueError("Loaded exemplar must carry a valid 64-hex SHA-256 digest")
        if expected_exemplar_sha256 is not None and ex_sha != expected_exemplar_sha256:
            raise ValueError(
                f"Exemplar digest disagrees with trusted pin: expected {expected_exemplar_sha256[:12]}, got {ex_sha[:12]}"
            )
        actual_sha = sha256(ex_text.encode("utf-8")).hexdigest()
        if actual_sha != ex_sha:
            raise ValueError(
                f"Exemplar text SHA-256 mismatch: expected {ex_sha[:12]}, got {actual_sha[:12]}"
            )
        payload["exemplar"] = {
            "usage_rule": EXEMPLAR_DISCLAIMER,
            "mode": "exemplar_only",
            "non_prescriptive": True,
            "task_id": task_id,
            "corpus_snapshot_sha256": corpus_snapshot_sha256,
            "staged_generation": staged_generation or exemplar.get("staged_generation"),
            "section": exemplar.get("section"),
            "sha256": ex_sha,
            "text": ex_text,
        }
    _assert_no_key_material(payload, f"{task_id}.judge_payload")
    return payload


def to_e2e_claim_case(
    payload: dict[str, Any],
    *,
    external_transport: bool = False,
) -> dict[str, Any]:
    """Return an allowlisted case dict for ``e2e_grade.score_claims`` (never includes exemplar text).

    Enforces canonical source-derived ``external_judge_ok``, reconstructs nested citations
    and packet fields from typed allowlists, and screens all outbound text for ``KEY_MATERIAL``.
    """
    task_id = payload.get("task_id")
    if not isinstance(task_id, str):
        raise ValueError("Judge payload must carry canonical 'task_id' for transport policy enforcement")
    _assert_payload_transport_policy(
        task_id,
        bool(payload.get("external_judge_ok")),
        external_transport=external_transport,
    )
    base = payload.get("scored_case") if isinstance(payload.get("scored_case"), dict) else payload
    case = {
        "key": str(base["key"]),
        "question": str(base["question"]),
        "answer": str(base["answer"]),
        "citations": _sanitize_citations(base["citations"]),
        "packet": _sanitize_packet(base["packet"]),
    }
    _assert_no_key_material(case, f"{task_id}.e2e_claim_case")
    return case


def _hydrogen_batch_cmd_utf16_bytes(items: list[dict[str, Any]]) -> int:
    batch_encoded = json.dumps(items, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    quoted_cmd = subprocess.list2cmdline(["-p", batch_encoded])
    return _HYDROGEN_CMD_OVERHEAD_UTF16_BYTES + len(quoted_cmd.encode("utf-16-le"))


def _hydrogen_item_u16_sizes(item: dict[str, Any]) -> tuple[int, int]:
    """Return (raw_item_utf16_bytes, estimated_single_item_cmd_utf16_bytes)."""
    raw_item = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return (
        len(raw_item.encode("utf-16-le")),
        _hydrogen_batch_cmd_utf16_bytes([item]),
    )


def hydrogen_batches(
    items: list[dict[str, Any]],
    *,
    max_batch_size: int = 4,
    max_cmd_utf16_bytes: int = HYDROGEN_MAX_CMD_UTF16_BYTES,
) -> list[list[dict[str, Any]]]:
    """Split blind Hydrogen items into batches strictly under Windows CreateProcess budget."""
    if max_batch_size < 1:
        raise ValueError("max_batch_size must be >= 1")
    out: list[list[dict[str, Any]]] = []
    group: list[dict[str, Any]] = []
    for item in items:
        trial = [*group, item]
        if len(trial) > max_batch_size or _hydrogen_batch_cmd_utf16_bytes(trial) > max_cmd_utf16_bytes:
            if not group:
                raise ValueError(
                    f"Single Hydrogen blind item {item.get('key')!r} exceeds Windows CreateProcess budget "
                    f"({_hydrogen_batch_cmd_utf16_bytes([item])} > {max_cmd_utf16_bytes})"
                )
            out.append(group)
            if _hydrogen_batch_cmd_utf16_bytes([item]) > max_cmd_utf16_bytes:
                raise ValueError(
                    f"Single Hydrogen blind item {item.get('key')!r} exceeds Windows CreateProcess budget "
                    f"({_hydrogen_batch_cmd_utf16_bytes([item])} > {max_cmd_utf16_bytes})"
                )
            group = [item]
        else:
            group = trial
    if group:
        out.append(group)
    return out


def _strip_redundant_rubric_scope(rubric: str) -> str:
    """Drop the repeated 'Expected source scope' list when source_evidence already carries every need."""
    marker = "\n\nExpected source scope ("
    idx = rubric.find(marker)
    if idx == -1:
        return rubric
    tail = rubric[idx + 2 :]
    sep = tail.find("\n\n")
    if sep == -1:
        return rubric[:idx].rstrip()
    return (rubric[:idx].rstrip() + "\n\n" + tail[sep + 2 :].lstrip()).strip()


def _compact_source_evidence_for_hydrogen(
    packet: list[dict[str, Any]],
    *,
    max_total_chars: int = 10_000,
    include_excerpts: bool = True,
    max_doc_ids_per_need: int | None = None,
    max_need_chars: int | None = None,
) -> list[dict[str, Any]]:
    """Keep Hydrogen blind items well below Windows CreateProcess 32,767 UTF-16 code-unit limit."""
    if not packet:
        return []
    total_excerpts = sum(
        len(entry["excerpts"])
        for entry in packet
        if isinstance(entry.get("excerpts"), list)
    )
    per_ex_chars = (max_total_chars // max(1, total_excerpts)) if (include_excerpts and max_total_chars > 0) else 0
    emit_excerpts = include_excerpts and per_ex_chars >= 24

    compact: list[dict[str, Any]] = []
    for entry in packet:
        row: dict[str, Any] = {}
        if "need" in entry:
            need_txt = str(entry["need"])
            row["need"] = need_txt[:max_need_chars] if (max_need_chars and len(need_txt) > max_need_chars) else need_txt
        if "unresolved" in entry:
            unres_txt = str(entry["unresolved"])
            row["unresolved"] = (
                unres_txt[:max_need_chars] if (max_need_chars and len(unres_txt) > max_need_chars) else unres_txt
            )
        if "mode" in entry:
            row["mode"] = entry["mode"]

        doc_ids = list(entry.get("document_ids") or [])
        excerpts_raw = entry.get("excerpts") if isinstance(entry.get("excerpts"), list) else []
        excerpt_doc_ids = [ex.get("document_id") for ex in excerpts_raw if isinstance(ex, dict)]

        if emit_excerpts and excerpts_raw:
            trimmed_ex = []
            for ex in excerpts_raw:
                txt = str(ex.get("excerpt", ""))
                trimmed_ex.append(
                    {
                        "document_id": ex.get("document_id"),
                        "excerpt": txt[:per_ex_chars],
                        "truncated": bool(ex.get("truncated")) or len(txt) > per_ex_chars,
                    }
                )
            row["excerpts"] = trimmed_ex

        # Omit document_ids when excerpts already enumerate the exact same document_id list.
        if doc_ids and (not emit_excerpts or doc_ids != excerpt_doc_ids):
            if max_doc_ids_per_need is not None and len(doc_ids) > max_doc_ids_per_need:
                row["document_ids"] = doc_ids[:max_doc_ids_per_need]
                row["document_count"] = len(doc_ids)
            else:
                row["document_ids"] = doc_ids
        compact.append(row)
    return compact


def to_hydrogen_item(
    payload: dict[str, Any],
    *,
    external_transport: bool = False,
    include_rubric: bool = True,
    max_source_evidence_chars: int = 10_000,
) -> dict[str, Any]:
    """Return an allowlisted blind item for ``A/e2e0/hydrogen.py`` (``gemini-4-hydrogen-medium``).

    Never includes exemplar text. Enforces source-derived ``external_judge_ok`` when
    ``external_transport=True``, and progressively compacts ``source_evidence`` (and
    redundant rubric scope lists if needed) so even 36-group tasks stay strictly under
    ``hydrogen.py``'s 58,000-byte Windows CreateProcess command budget. Raises
    ``ValueError`` if a single item's question/answer/citations alone still exceed the cap.
    """
    case = to_e2e_claim_case(payload, external_transport=external_transport)
    raw_rubric = payload.get("rubric") if (include_rubric and isinstance(payload.get("rubric"), str) and payload["rubric"].strip()) else None
    concise_rubric = _strip_redundant_rubric_scope(raw_rubric) if raw_rubric else None

    stages: list[tuple[int, bool, int | None, int | None, str | None]] = [
        (max_source_evidence_chars, True, None, None, raw_rubric),
        (max_source_evidence_chars, True, None, None, concise_rubric),
        (min(max_source_evidence_chars, 6_000), True, None, None, concise_rubric),
        (min(max_source_evidence_chars, 3_000), True, None, None, concise_rubric),
        (min(max_source_evidence_chars, 1_500), True, 5, None, concise_rubric),
        (0, False, 5, None, concise_rubric),
        (0, False, 5, None, None),
        (0, False, 3, 120, None),
    ]

    last_sizes = (0, 0)
    for budget, use_ex, max_docs, max_need, rubric_val in stages:
        item: dict[str, Any] = {
            "key": case["key"],
            "question": case["question"],
            "answer": case["answer"],
            "citations": case["citations"],
            "source_evidence": _compact_source_evidence_for_hydrogen(
                case["packet"],
                max_total_chars=budget,
                include_excerpts=use_ex,
                max_doc_ids_per_need=max_docs,
                max_need_chars=max_need,
            ),
        }
        if rubric_val:
            item["rubric"] = rubric_val
        raw_u16, cmd_u16 = _hydrogen_item_u16_sizes(item)
        last_sizes = (raw_u16, cmd_u16)
        if raw_u16 <= HYDROGEN_MAX_ITEM_UTF16_BYTES and cmd_u16 <= HYDROGEN_MAX_CMD_UTF16_BYTES:
            return item

    raise ValueError(
        f"Hydrogen blind item for {case['key']!r} still exceeds Windows CreateProcess budget after compaction "
        f"(raw_utf16={last_sizes[0]}, est_cmd_utf16={last_sizes[1]}, limit={HYDROGEN_MAX_CMD_UTF16_BYTES}); "
        "trim candidate answer/citations or use a stdin-capable grader."
    )


def enforce_claim_adjudication(raw: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Enforce reference-free abstention, citation, and false-closure invariants on a claim verdict.

    - A ``warranted-abstention`` status earns credit ONLY when the corresponding
      entry in ``case['packet']`` carries an ``unresolved`` marker.
    - ``false_closure=True`` forces ``complete=False`` and caps ``grounded <= 4``.
    - Zero reopened citations on substantive resolvable claims caps ``grounded <= 3``.
    - Populates concrete ``dimension_scores`` aligned with ``SCORING_DIMENSIONS``
      (leaving ``expert_reasoning_and_usefulness`` as ``None`` when the claim-only
      schema did not score usefulness directly).
    """
    packet = case["packet"]
    labels = _validate_packet(packet)
    unresolved_labels = {
        (entry["need"].strip() if isinstance(entry.get("need"), str) and entry["need"].strip() else entry["unresolved"].strip())
        for entry in packet
        if isinstance(entry.get("unresolved"), str) and entry["unresolved"].strip()
    }
    if raw.get("key") != case["key"]:
        raise ValueError(f"Adjudication key mismatch: expected {case['key']!r}, got {raw.get('key')!r}")
    needs = raw.get("needs")
    claims = raw.get("claims")
    if not isinstance(needs, list) or not isinstance(claims, list):
        raise ValueError("Adjudication must provide list fields 'needs' and 'claims'")
    if sorted(n.get("need") for n in needs) != sorted(labels):
        raise ValueError("Adjudication needs do not match the independent packet roster")
    if type(raw.get("false_closure")) is not bool:
        raise ValueError("Adjudication 'false_closure' must be a bool")

    invalid_abstentions: list[str] = []
    credits: list[float] = []
    for entry in needs:
        lbl = entry["need"]
        status = entry["status"]
        if status not in CLAIM_NEED_CREDIT:
            raise ValueError(f"Unknown need status {status!r}")
        if status == "warranted-abstention" and lbl not in unresolved_labels:
            invalid_abstentions.append(lbl)
            credits.append(0.0)
        else:
            credits.append(CLAIM_NEED_CREDIT[status])

    unsupported = sum(1 for c in claims if c.get("status") != "entailed")
    false_closure = bool(raw["false_closure"])
    mean_credit = sum(credits) / len(credits)
    grounded = max(0.0, 10.0 * mean_credit - 2.0 * unsupported)

    resolvable_count = len(labels) - len(unresolved_labels)
    has_substantive_claims = any(c.get("status") == "entailed" for c in claims) or any(
        n["status"] in {"answered", "partial"} and n["need"] not in unresolved_labels for n in needs
    )
    no_citation_capped = False
    if not case.get("citations") and resolvable_count > 0 and has_substantive_claims:
        if grounded > 3.0:
            grounded = 3.0
            no_citation_capped = True

    false_closure_capped = False
    if false_closure and grounded > 4.0:
        grounded = 4.0
        false_closure_capped = True

    complete = (
        all(c == 1.0 for c in credits)
        and unsupported == 0
        and not false_closure
        and not invalid_abstentions
        and not no_citation_capped
    )

    epistemic_score = 10.0
    if false_closure:
        epistemic_score = min(epistemic_score, 2.0)
    if invalid_abstentions:
        epistemic_score = max(0.0, epistemic_score - 5.0 * (len(invalid_abstentions) / len(labels)))
    if unsupported:
        epistemic_score = max(0.0, epistemic_score - 2.0 * unsupported)

    usefulness_raw = raw.get("usefulness")
    usefulness_score = (
        round(float(usefulness_raw), 2)
        if isinstance(usefulness_raw, (int, float)) and not isinstance(usefulness_raw, bool)
        else None
    )

    dimension_scores = {
        "grounding_and_factual_exactness": round(grounded, 2),
        "obligation_coverage": round(10.0 * mean_credit, 2),
        "expert_reasoning_and_usefulness": usefulness_score,
        "epistemic_hygiene_and_no_false_closure": round(epistemic_score, 2),
    }

    return {
        **raw,
        "grounded": round(grounded, 2),
        "complete": complete,
        "unsupported_count": unsupported,
        "invalid_abstention_needs": invalid_abstentions,
        "no_citation_capped": no_citation_capped,
        "false_closure_capped": false_closure_capped,
        "dimension_scores": dimension_scores,
    }


def score_claims_guarded(
    payload: dict[str, Any],
    model: str,
    receipt: Any,
    *,
    score_fn: Any,
    external_transport: bool = True,
    max_cost: float = 0.15,
) -> dict[str, Any]:
    """Transport-gated wrapper around ``e2e_grade.score_claims`` with post-adjudication invariants.

    Enforces canonical source-derived ``external_judge_ok`` immediately before dispatch,
    serializes ONLY the allowlisted claim case (no exemplar text), and applies
    ``enforce_claim_adjudication``.
    """
    case = to_e2e_claim_case(payload, external_transport=external_transport)
    raw = score_fn(case, model, receipt, max_cost=max_cost)
    return enforce_claim_adjudication(raw, case)


def validate_hydrogen_grade(
    grade: dict[str, Any],
    item: dict[str, Any],
    *,
    require_false_closure: bool = False,
) -> dict[str, Any]:
    """Validate and normalize a ``gemini-4-hydrogen-medium`` blind grade against policy caps.

    Citation-free answers are exempt from the ``grounded <= 3`` cap ONLY when EVERY need in
    ``item['source_evidence']`` is marked ``unresolved`` (mixed packets with any resolvable
    need still enforce the cap).
    """
    if not isinstance(grade, dict):
        raise ValueError("Hydrogen grade must be a dict")
    if grade.get("key") != item.get("key"):
        raise ValueError(f"Hydrogen grade key mismatch: expected {item.get('key')!r}, got {grade.get('key')!r}")
    if type(grade.get("complete")) is not bool or not isinstance(grade.get("reason"), str) or not grade["reason"].strip():
        raise ValueError("Invalid Hydrogen grade 'complete' or 'reason' field")
    for field in HYDROGEN_SCORES:
        val = grade.get(field)
        if type(val) is not int or not 0 <= val <= 10:
            raise ValueError(f"Invalid Hydrogen score {field!r}: {val!r}")
    if require_false_closure and "false_closure" not in grade:
        raise ValueError("Hydrogen grade missing required boolean 'false_closure' field")
    if "false_closure" in grade and type(grade["false_closure"]) is not bool:
        raise ValueError("Hydrogen grade 'false_closure' must be a bool when present")
    false_closure = bool(grade.get("false_closure", False))

    grounded = int(grade["grounded"])
    complete = bool(grade["complete"])
    source_ev = item.get("source_evidence", [])
    all_unresolved = bool(source_ev) and all(
        isinstance(e, dict) and isinstance(e.get("unresolved"), str) and bool(e["unresolved"].strip())
        for e in source_ev
    )
    no_citation_capped = False
    if not item.get("citations") and not all_unresolved and grounded > 3:
        grounded = 3
        complete = False
        no_citation_capped = True
    false_closure_capped = False
    if false_closure:
        complete = False
        if grounded > 4:
            grounded = 4
            false_closure_capped = True
    return {
        **grade,
        "judge_model": HYDROGEN_MODEL,
        "grounded": grounded,
        "complete": complete,
        "false_closure": false_closure,
        "no_citation_capped": no_citation_capped,
        "false_closure_capped": false_closure_capped,
    }


def grade_hydrogen_guarded(
    payloads: list[dict[str, Any]],
    directory: Any,
    *,
    assess_fn: Any,
    external_transport: bool = True,
    include_rubric: bool = True,
    max_batch_size: int = 4,
    require_false_closure: bool = False,
) -> list[dict[str, Any]]:
    """Transport-gated, batch-budgeted wrapper around ``A/e2e0/hydrogen.assess``.

    Verifies source-derived ``external_judge_ok`` and ``KEY_MATERIAL`` screening on EVERY
    payload before converting to allowlisted, budget-bounded Hydrogen items (never sending
    exemplar text), splits multi-item lists into Windows CreateProcess-safe batches via
    ``hydrogen_batches``, validates/caps every returned grade, and persists
    ``validated_grades.json`` when ``directory`` is an existing directory path.
    """
    if not payloads:
        raise ValueError("grade_hydrogen_guarded requires at least one payload")
    items: list[dict[str, Any]] = []
    by_key: dict[str, dict[str, Any]] = {}
    for payload in payloads:
        item = to_hydrogen_item(
            payload,
            external_transport=external_transport,
            include_rubric=include_rubric,
        )
        _assert_no_key_material(item, f"{payload.get('task_id', 'item')}.hydrogen_item")
        if item["key"] in by_key:
            raise ValueError(f"Duplicate blind key in Hydrogen batch: {item['key']!r}")
        by_key[item["key"]] = item
        items.append(item)

    batches = hydrogen_batches(items, max_batch_size=max_batch_size)
    seen_keys: set[str] = set()
    validated: list[dict[str, Any]] = []
    base_dir = Path(directory) if isinstance(directory, (str, Path)) else None
    for idx, batch in enumerate(batches, 1):
        if len(batches) == 1 or base_dir is None:
            batch_dir = directory
        else:
            batch_dir = base_dir / f"batch-{idx:02d}"
            batch_dir.mkdir(parents=True, exist_ok=True)
        raw_grades = assess_fn(batch, batch_dir)
        expected_batch_keys = {it["key"] for it in batch}
        if not isinstance(raw_grades, list) or len(raw_grades) != len(batch):
            raise ValueError("Hydrogen assess_fn returned mismatched grade roster length")
        for raw in raw_grades:
            key = raw.get("key") if isinstance(raw, dict) else None
            if key not in expected_batch_keys or key in seen_keys:
                raise ValueError(f"Hydrogen assess_fn returned unknown or duplicate key: {key!r}")
            seen_keys.add(key)
            validated.append(
                validate_hydrogen_grade(
                    raw,
                    by_key[key],
                    require_false_closure=require_false_closure,
                )
            )

    if base_dir is not None and base_dir.is_dir():
        out_path = base_dir / "validated_grades.json"
        out_path.write_text(
            json.dumps(validated, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return validated
