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
) -> dict[str, Any]:
    """Assemble an isolated, reference-free judge packet compatible with E2E-0's
    ``e2e_grade.score_claims`` (which consumes ``key``, ``question``, ``answer``,
    ``citations``, and ``packet`` with unique ``need`` / ``unresolved`` labels).

    When an exemplar is provided, validates that it is bound to the exact
    ``task_id`` and ``corpus_snapshot_sha256`` and wraps it with an explicit
    non-prescriptive exemplar rule.
    """
    if not packet:
        raise ValueError("Independent judge packet must contain at least one need entry")
    need_labels = [p.get("need", p.get("unresolved")) for p in packet]
    if any(not isinstance(lbl, str) or not lbl.strip() for lbl in need_labels) or len(need_labels) != len(set(need_labels)):
        raise ValueError("Judge packet must define unique, non-empty 'need' or 'unresolved' labels")

    payload: dict[str, Any] = {
        "key": key,
        "task_id": task_id,
        "corpus_snapshot_sha256": corpus_snapshot_sha256,
        "grading_mode": "reference_free",
        "question": question,
        "answer": answer,
        "citations": citations,
        "packet": packet,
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
        if exemplar.get("mode") != "exemplar_only" or not exemplar.get("non_prescriptive"):
            raise ValueError("Exemplar must declare mode='exemplar_only' and non_prescriptive=True")
        if not isinstance(exemplar.get("text"), str) or not exemplar["text"].strip():
            raise ValueError("Loaded exemplar must contain non-empty text")
        payload["exemplar"] = {
            "usage_rule": EXEMPLAR_DISCLAIMER,
            "mode": "exemplar_only",
            "non_prescriptive": True,
            "task_id": task_id,
            "corpus_snapshot_sha256": corpus_snapshot_sha256,
            "section": exemplar.get("section"),
            "sha256": exemplar.get("sha256"),
            "text": exemplar["text"],
        }
    return payload
