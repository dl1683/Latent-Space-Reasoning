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
from typing import Any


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
CLAIM_NEED_CREDIT: dict[str, float] = {
    "answered": 1.0,
    "partial": 0.5,
    "warranted-abstention": 1.0,
    "missed": 0.0,
    "fabricated": 0.0,
}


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
    external_judge_ok: bool = False,
    external_transport: bool = False,
) -> dict[str, Any]:
    """Assemble an isolated, reference-free judge packet.

    Separates the allowlisted E2E-0 claim-adjudication case (``scored_case``,
    returned by ``to_e2e_claim_case`` for ``e2e_grade.score_claims`` without
    exemplar text) and the Antigravity Hydrogen blind item (``to_hydrogen_item``)
    from the full rubric/calibration envelope.

    Enforces ``external_judge_ok`` when ``external_transport=True``. When an
    exemplar is supplied, verifies exact ``task_id``,
    ``corpus_snapshot_sha256``, ``mode='exemplar_only'``,
    ``non_prescriptive=True``, and cryptographic SHA-256 of ``text``.
    """
    if external_transport and not external_judge_ok:
        raise PermissionError(
            f"External judge transport refused for {task_id!r} (external_judge_ok=False). "
            "Use a local judge transport only."
        )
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
        "grading_mode": "reference_free",
        "judge_model_default": HYDROGEN_MODEL,
        "external_judge_ok": bool(external_judge_ok),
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
        if exemplar.get("mode") != "exemplar_only" or exemplar.get("non_prescriptive") is not True:
            raise ValueError("Exemplar must declare mode='exemplar_only' and non_prescriptive=True")
        ex_text = exemplar.get("text")
        if not isinstance(ex_text, str) or not ex_text.strip():
            raise ValueError("Loaded exemplar must contain non-empty text")
        ex_sha = exemplar.get("sha256")
        if not isinstance(ex_sha, str) or len(ex_sha) != 64:
            raise ValueError("Loaded exemplar must carry a valid 64-hex SHA-256 digest")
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
            "section": exemplar.get("section"),
            "sha256": ex_sha,
            "text": ex_text,
        }
    return payload


def to_e2e_claim_case(
    payload: dict[str, Any],
    *,
    external_transport: bool = False,
) -> dict[str, Any]:
    """Return an allowlisted case dict for ``e2e_grade.score_claims`` (never includes exemplar text).

    Enforces ``external_judge_ok`` before exporting to an external transport.
    """
    if external_transport and not bool(payload.get("external_judge_ok")):
        raise PermissionError(
            f"External judge transport refused for {payload.get('task_id')!r} "
            "(external_judge_ok=False). Use a local judge transport only."
        )
    base = payload.get("scored_case") if isinstance(payload.get("scored_case"), dict) else payload
    case = {
        "key": base["key"],
        "question": base["question"],
        "answer": base["answer"],
        "citations": base["citations"],
        "packet": base["packet"],
    }
    _validate_packet(case["packet"])
    return case


def to_hydrogen_item(
    payload: dict[str, Any],
    *,
    external_transport: bool = False,
    include_rubric: bool = True,
) -> dict[str, Any]:
    """Return an allowlisted blind item for ``A/e2e0/hydrogen.py`` (``gemini-4-hydrogen-medium``).

    Never includes exemplar text. Enforces ``external_judge_ok`` when ``external_transport=True``.
    """
    case = to_e2e_claim_case(payload, external_transport=external_transport)
    item: dict[str, Any] = {
        "key": case["key"],
        "question": case["question"],
        "answer": case["answer"],
        "citations": case["citations"],
        "source_evidence": case["packet"],
    }
    if include_rubric and isinstance(payload.get("rubric"), str) and payload["rubric"].strip():
        item["rubric"] = payload["rubric"]
    return item


def enforce_claim_adjudication(raw: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Enforce reference-free abstention, citation, and false-closure invariants on a claim verdict.

    - A ``warranted-abstention`` status earns credit ONLY when the corresponding
      entry in ``case['packet']`` carries an ``unresolved`` marker.
    - ``false_closure=True`` forces ``complete=False`` and caps ``grounded <= 4``.
    - Zero reopened citations on substantive resolvable claims caps ``grounded <= 3``.
    - Populates concrete ``dimension_scores`` aligned with ``SCORING_DIMENSIONS``.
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

    dimension_scores = {
        "grounding_and_factual_exactness": round(grounded, 2),
        "obligation_coverage": round(10.0 * mean_credit, 2),
        "expert_reasoning_and_usefulness": round(min(grounded, 10.0 * mean_credit), 2),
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

    Enforces ``external_judge_ok`` immediately before dispatch, serializes ONLY the
    allowlisted claim case (no exemplar text), and applies ``enforce_claim_adjudication``.
    """
    case = to_e2e_claim_case(payload, external_transport=external_transport)
    raw = score_fn(case, model, receipt, max_cost=max_cost)
    return enforce_claim_adjudication(raw, case)


def validate_hydrogen_grade(grade: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a ``gemini-4-hydrogen-medium`` blind grade against policy caps."""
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
    false_closure = bool(grade.get("false_closure", False))
    if "false_closure" in grade and type(grade["false_closure"]) is not bool:
        raise ValueError("Hydrogen grade 'false_closure' must be a bool when present")

    grounded = int(grade["grounded"])
    complete = bool(grade["complete"])
    source_ev = item.get("source_evidence", [])
    has_unresolved = any(isinstance(e, dict) and bool(e.get("unresolved")) for e in source_ev)
    no_citation_capped = False
    if not item.get("citations") and not has_unresolved and grounded > 3:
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
