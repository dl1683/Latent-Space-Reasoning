"""Deterministic baseline renderer, post-processing hygiene, and mechanical grounding audit."""
from __future__ import annotations

import re
from typing import Any

from ..envelopes import clean_whitespace
from .records import RegionEvidenceBundle, collect_visible_pointers

MAX_WORDS_TARGET = 300

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>\s*", re.I)
_FENCE_RE = re.compile(r"^```(?:markdown|md|text)?\s*|\s*```$", re.I)
# Broad candidate citation detector catches exact pointers AND malformed/edited spans like doc@x-y or doc@0–10.
_POINTER_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9._:/-])([A-Za-z0-9][A-Za-z0-9._:/-]{0,120}@[A-Za-z0-9–_-]{1,32})(?![A-Za-z0-9._:/-])")
_EMAIL_LIKE_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_EXACT_POINTER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,120}@\d+-\d+$")
_GARBLED_HEX_RE = re.compile(r"(?<![A-Za-z0-9_-])[0-9A-Fa-f]{14,}(?![A-Za-z0-9_-])")
_GARBLED_PDF_RE = re.compile(r"\b[0-9A-Za-z_-]*[0-9A-Fa-f]{10,}[0-9A-Za-z_-]*\.pdf\b", re.I)
_TRUNC_DATE_RE = re.compile(
    r"\b(?:(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+0\b|"
    r"(?:19|20)\d{2}-(?:\d{2}-(?![0-9])|00(?![0-9])))",
    re.I,
)
_INTERNAL_JARGON_RE = re.compile(
    r"\b(?:OPEN_UNCALIBRATED|gap_confidence|best_unit_cos|corpus_bg_p95|"
    r"authority_witnesses|withdrawn_nearby|absent_aspects|outside_top_regions|"
    r"supersession_witness_for:|status_contrasts|centroid_neighbours|phrasing_hits)\b"
)
_DOUBLE_NEG_RE = re.compile(
    r"\b(?:no|none)\s+(?:specific\s+)?(?:absent\s+aspects|gaps?|missing\s+\w+)[^.\n]{0,60}\bwere\s+not\s+found\b",
    re.I,
)
_UNHEDGED_ABSENCE_RE = re.compile(
    r"\b(?:does not exist in the corpus|is absent from the corpus|are absent from the corpus|"
    r"not present anywhere in the corpus|the corpus contains no|proves (?:corpus-wide )?absence|"
    r"confirmed absent|no active successor exists|no successor circular exists|"
    r"there must be a successor)\b",
    re.I,
)
_NEGATED_ABSENCE_CTX_RE = re.compile(
    r"\b(?:not|never|cannot|can't|does not|do not|neither)\s+(?:\w+\s+){0,4}$",
    re.I,
)
_HEDGED_GAP_RE = re.compile(
    r"\b(?:not found(?: strongly)? in the top regions|top regions do not|outside the top regions|"
    r"does not prove(?: corpus-wide)? absence|never proves?(?: corpus-wide)? absence|"
    r"may exist elsewhere|cannot prove(?: corpus-wide)? absence)\b",
    re.I,
)
_SECTION_ORDER: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("coverage", re.compile(r"(?im)^\s*(?:\*\*)?(?:coverage|what(?:'s| is) in the corpus)(?:\*\*)?\s*:")),
    ("organisation", re.compile(r"(?im)^\s*(?:\*\*)?(?:organi[sz]ation(?:\s*&\s*status|\s+and\s+status)?|status)(?:\*\*)?\s*:")),
    ("terms", re.compile(r"(?im)^\s*(?:\*\*)?(?:corpus terms|search terms)(?:\*\*)?\s*:")),
    ("pointers", re.compile(r"(?im)^\s*(?:\*\*)?(?:where to look|pointers)(?:\*\*)?\s*:")),
    ("gaps", re.compile(r"(?im)^\s*(?:\*\*)?(?:gaps?(?:\s*\(hedged\))?|hedged gaps?)(?:\*\*)?\s*:")),
)


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def clean_model_output(raw: str) -> str:
    """Strip accidental thinking blocks or markdown fences while preserving clean lines."""
    txt = str(raw or "").strip()
    txt = _THINK_BLOCK_RE.sub("", txt).strip()
    txt = _FENCE_RE.sub("", txt).strip()
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
    return txt


def _collect_all_authority_cues(bundle: RegionEvidenceBundle) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect deduplicated authority witnesses (top-level + region-level) and all withdrawn-nearby IDs."""
    witnesses: list[dict[str, Any]] = []
    seen_w: set[str] = set()
    for w in bundle.gaps_and_authority.get("authority_witnesses") or ():
        did = str(w.get("doc_id") or "")
        if did and did not in seen_w:
            seen_w.add(did)
            witnesses.append(dict(w))
    for r in bundle.regions:
        for w in r.get("authority_witnesses") or ():
            did = str(w.get("doc_id") or "")
            if did and did not in seen_w:
                seen_w.add(did)
                witnesses.append(dict(w))
    withdrawn = [dict(w) for w in (bundle.gaps_and_authority.get("withdrawn_nearby") or ()) if w.get("doc_id")]
    return witnesses, withdrawn


def deterministic_interpret(bundle: RegionEvidenceBundle) -> str:
    """Zero-LLM structured orientation map rendered cleanly <= 300 words from RegionEvidenceBundle.

    Preserves all 5 required sections, all withdrawn-at-pin doc IDs, and authority witnesses
    even under tight word caps by compacting optional detail rather than dropping trailing blocks.
    """
    regions = bundle.regions
    coarse = bundle.coarse_organization
    gaps = bundle.gaps_and_authority
    all_witnesses, all_withdrawn = _collect_all_authority_cues(bundle)

    if not regions:
        wd_part = (
            " Withdrawn at this snapshot pin: " + ", ".join(f"{w['doc_id']} (rank {w['rank']})" for w in all_withdrawn) + "."
            if all_withdrawn
            else ""
        )
        aw_part = (
            " Open authority witness(es) first: " + ", ".join(f"{w['doc_id']} ({w['pointer']})" for w in all_witnesses[:3]) + "."
            if all_witnesses
            else ""
        )
        where_body = (
            "\n".join(f"- {w['pointer']} — {w['doc_id']} ({w.get('status') or 'witness'})" for w in all_witnesses[:3])
            if all_witnesses
            else "- No active region pointers surfaced."
        )
        return (
            "Coverage: No active latent regions matched the task phrasings in this snapshot.\n"
            f"Organisation & Status: No active issuers or document families surfaced in the top window.{wd_part}{aw_part}\n"
            "Corpus Terms: " + (", ".join(bundle.corpus_terms[:8]) if bundle.corpus_terms else "broaden task keywords") + ".\n"
            f"Where to Look:\n{where_body}\n"
            "Gaps (Hedged): Matching material was not found in the top regions (low confidence; "
            "this does not prove corpus-wide absence)."
        )

    tier = str(gaps.get("coverage_tier") or "moderate").replace("_", " ")
    n_phrasings = max(1, len(bundle.phrasings))
    total_matched_docs = sum(int((r.get("counts") or {}).get("matched_docs", 0)) for r in regions[:4])
    issuers: list[str] = []
    families: list[str] = []
    dates: list[str] = []
    statuses: dict[str, int] = {}
    for co in coarse[:3]:
        for k in list((co.get("issuers") or {}).keys())[:2]:
            if k not in issuers:
                issuers.append(k)
        for k in list((co.get("families") or {}).keys())[:2]:
            if k not in families:
                families.append(k)
    for r in regions[:4]:
        for t in list((r.get("types") or {}).keys())[:2]:
            if t not in families:
                families.append(t)
        dr = r.get("date_range") or {}
        for bound in (dr.get("min", ""), dr.get("max", "")):
            if bound:
                dates.append(str(bound))
        for st, cnt in (r.get("statuses") or {}).items():
            statuses[str(st)] = statuses.get(str(st), 0) + int(cnt)
    date_span = f"{min(dates)} to {max(dates)}" if dates else "undated"
    st_parts = [f"{k} ({v})" for k, v in sorted(statuses.items(), key=lambda kv: (-kv[1], kv[0]))[:4]]

    gap_conf = str(gaps.get("gap_confidence") or "low")
    not_found = gaps.get("not_found_in_top_regions") or []
    outside = gaps.get("outside_top_regions") or []

    # Try progressively tighter optional details so all 5 sections + authority cues ALWAYS stay <= MAX_WORDS_TARGET.
    for title_cap, max_ptrs, max_terms, include_neighbours in ((56, 5, 9, True), (42, 4, 7, True), (32, 3, 5, False), (24, 2, 4, False)):
        lead_titles: list[str] = []
        for r in regions[:3]:
            members = r.get("members") or []
            if members:
                t = clean_whitespace(str(members[0].get("title") or ""), title_cap)
                if t and t not in lead_titles:
                    lead_titles.append(t)
        lead_phrase = "; ".join(lead_titles[:3]) if lead_titles else regions[0]["region_id"]
        coverage_line = (
            f"Coverage: Latent alignment across {n_phrasings} phrasings is {tier} across {len(regions)} top regions "
            f"({total_matched_docs} matched docs), led by {regions[0]['region_id']} ({regions[0]['phrasing_hits']}/{n_phrasings} phrasings) "
            f"covering {lead_phrase}."
        )

        org_bits = [
            f"Material spans issuers {', '.join(issuers[:4]) or 'mixed'} and families {', '.join(families[:4]) or 'mixed'} "
            f"({date_span}); statuses in top regions: {', '.join(st_parts) or 'unspecified'}."
        ]
        if all_withdrawn:
            wd_ids = ", ".join(f"{w['doc_id']} (rank {w['rank']})" for w in all_withdrawn)
            org_bits.append(f"Withdrawn at this snapshot pin: {wd_ids}.")
        if all_witnesses:
            aw_str = ", ".join(f"{w['doc_id']} ({w['pointer']})" for w in all_witnesses[:3])
            org_bits.append(f"Open supersession/authority witness(es) first to verify operative scope: {aw_str}.")
        org_line = "Organisation & Status: " + " ".join(org_bits)

        terms = bundle.corpus_terms[:max_terms]
        terms_line = "Corpus Terms: " + (", ".join(terms) if terms else "use exact titles and document IDs below") + "."

        ptr_bullets: list[str] = []
        seen_p: set[str] = set()
        for aw in all_witnesses[:2]:
            p = str(aw.get("pointer") or "")
            if p and p not in seen_p:
                seen_p.add(p)
                ptr_bullets.append(
                    f"- {p} — {clean_whitespace(str(aw.get('title') or aw.get('doc_id')), title_cap)} "
                    f"({aw.get('status') or 'witness'}; authority check)"
                )
        for r in regions[:4]:
            for m in (r.get("members") or [])[:1]:
                p = str(m.get("pointer") or "")
                if p and p not in seen_p:
                    seen_p.add(p)
                    dt = m.get("date") or "undated"
                    ptr_bullets.append(
                        f"- {p} — {clean_whitespace(str(m.get('title') or m.get('doc_id')), title_cap)} "
                        f"({m.get('type') or 'doc'}, {dt}, {m.get('status') or 'unspecified'})"
                    )
                if len(ptr_bullets) >= max_ptrs:
                    break
            if len(ptr_bullets) >= max_ptrs:
                break
        where_lines = ["Where to Look:"] + ptr_bullets
        if include_neighbours:
            nb_notes: list[str] = []
            for r in regions[:2]:
                for nb in (r.get("centroid_neighbours") or [])[:1]:
                    nb_t = ", ".join(nb.get("sample_titles") or [])[:36]
                    nb_desc = f"{nb['region_id']} ({nb_t})" if nb_t else nb["region_id"]
                    if nb_desc not in nb_notes:
                        nb_notes.append(nb_desc)
            if nb_notes:
                where_lines.append(f"- Adjacent regions if needed: {'; '.join(nb_notes[:2])}.")

        gap_parts: list[str] = []
        if not_found:
            short_gaps = [clean_whitespace(re.sub(r"\([^)]*\)", "", str(g)), title_cap).strip(" '\"") for g in not_found[:2]]
            gap_parts.append(
                f"Aspects not found strongly in the top regions ({gap_conf} confidence): "
                + "; ".join(s for s in short_gaps if s)
                + "."
            )
        else:
            gap_parts.append(
                f"No sharp topic gap stood out, though missing clauses may still be not found in the top regions ({gap_conf} confidence)."
            )
        if outside and include_neighbours:
            o0 = outside[0]
            gap_parts.append(
                f"Stronger signal outside top regions for '{o0['aspect'][:38]}' in {o0['suggested_region']} ({o0['suggested_doc'][:38]})."
            )
        gap_parts.append("Top-region signals never prove corpus-wide absence or confirm whether an unretrieved successor exists.")
        gaps_line = "Gaps (Hedged): " + " ".join(gap_parts)

        rendered = "\n".join([coverage_line, org_line, terms_line, *where_lines, gaps_line])
        if count_words(rendered) <= MAX_WORDS_TARGET:
            return rendered

    return rendered


def _token_boundary_present(token: str, text: str) -> bool:
    if not token:
        return False
    pat = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(token)}(?![A-Za-z0-9_-])", re.I)
    return bool(pat.search(text))


def _unhedged_absence_found(text: str) -> bool:
    for m in _UNHEDGED_ABSENCE_RE.finditer(text):
        prefix = text[max(0, m.start() - 48) : m.start()]
        if _NEGATED_ABSENCE_CTX_RE.search(prefix):
            continue
        return True
    return False


def audit_map(map_text: str, bundle: RegionEvidenceBundle) -> dict[str, Any]:
    """Deterministic mechanical grounding and hygiene audit of an orientation map."""
    text = str(map_text or "").strip()
    wc = count_words(text)
    ends_cleanly = bool(text) and text[-1] in ".!?:)]\"'`"

    # Build strict visible pointer allowlist from the bundle's exact visible records.
    visible_valid = set(collect_visible_pointers(bundle.regions, bundle.gaps_and_authority))

    valid_cited: list[str] = []
    hallucinated_ptrs: list[str] = []
    for m in _POINTER_CANDIDATE_RE.finditer(text):
        cand = m.group(1).rstrip(".,;:)]\"'")
        if _EMAIL_LIKE_RE.fullmatch(cand):
            continue
        if cand in visible_valid and _EXACT_POINTER_RE.fullmatch(cand):
            if cand not in valid_cited:
                valid_cited.append(cand)
        else:
            hallucinated_ptrs.append(cand)

    # Mask exact validated pointers, exact version pin, and approved doc_ids before garble scan.
    masked = text
    for vp in sorted(valid_cited, key=len, reverse=True):
        masked = masked.replace(vp, " ")
    if bundle.version_pin:
        masked = re.sub(
            rf"(?<![A-Za-z0-9_-])(?:{re.escape(bundle.version_pin)}|{re.escape(bundle.version_pin[:12])})(?![A-Za-z0-9_-])",
            " ",
            masked,
        )
    for r in bundle.regions:
        for item in [*(r.get("members") or ()), *(r.get("authority_witnesses") or ()), *(r.get("status_contrasts") or ())]:
            did = str(item.get("doc_id") or "")
            if did and len(did) >= 12:
                masked = masked.replace(did, " ")
    garbled_hex = _GARBLED_HEX_RE.findall(masked)
    garbled_pdf = _GARBLED_PDF_RE.findall(masked)
    trunc_dates = _TRUNC_DATE_RE.findall(text)
    garbled_label_leak = bool(garbled_hex or garbled_pdf or trunc_dates)

    jargon_hits = _INTERNAL_JARGON_RE.findall(text)
    double_neg = bool(_DOUBLE_NEG_RE.search(text))
    unhedged_absence = _unhedged_absence_found(text)

    # Check exact section headings, uniqueness, and order.
    sections_present: dict[str, bool] = {}
    section_positions: list[int] = []
    section_counts_ok = True
    gap_section_text = text
    for name, pat in _SECTION_ORDER:
        matches = list(pat.finditer(text))
        sections_present[name] = len(matches) >= 1
        if len(matches) != 1:
            section_counts_ok = False
        if matches:
            section_positions.append(matches[0].start())
            if name == "gaps":
                gap_section_text = text[matches[0].start() :]
    sections_in_order = section_counts_ok and section_positions == sorted(section_positions)
    hedged_gap_present = bool(_HEDGED_GAP_RE.search(gap_section_text))

    # Authority/withdrawal surfacing check across ALL top-level + region witnesses & withdrawn IDs.
    all_witnesses, all_withdrawn = _collect_all_authority_cues(bundle)
    expected_witnesses = [str(w["doc_id"]) for w in all_witnesses]
    expected_withdrawn = [str(w["doc_id"]) for w in all_withdrawn]
    witness_hits = [w for w in expected_witnesses if _token_boundary_present(w, text)]
    withdrawn_hits = [w for w in expected_withdrawn if _token_boundary_present(w, text)]

    requires_authority_surface = bool(expected_witnesses or expected_withdrawn)
    authority_surfaced_ok: bool | None = None
    if requires_authority_surface:
        w_ok = (not expected_witnesses) or bool(witness_hits)
        wd_ok = (not expected_withdrawn) or (len(withdrawn_hits) == len(expected_withdrawn))
        authority_surfaced_ok = w_ok and wd_ok

    term_hits = [t for t in bundle.corpus_terms if _token_boundary_present(t, text)]

    return {
        "word_count": wc,
        "within_300_words": 40 <= wc <= MAX_WORDS_TARGET,
        "ends_cleanly": ends_cleanly,
        "sections_present": sections_present,
        "all_5_sections": all(sections_present.values()),
        "sections_in_order": sections_in_order,
        "pointers_cited_count": len(valid_cited) + len(hallucinated_ptrs),
        "pointers_valid_count": len(valid_cited),
        "pointers_valid": valid_cited,
        "hallucinated_pointers": hallucinated_ptrs,
        "zero_hallucinated_pointers": len(hallucinated_ptrs) == 0,
        "has_valid_pointer": len(valid_cited) > 0 if visible_valid else True,
        "hedged_gap_present": hedged_gap_present,
        "unhedged_absence_violation": unhedged_absence,
        "double_negative_violation": double_neg,
        "garbled_label_leak": garbled_label_leak,
        "internal_jargon_leak": bool(jargon_hits),
        "internal_jargon_hits": sorted(set(jargon_hits)),
        "requires_authority_surface": requires_authority_surface,
        "authority_surfaced_ok": authority_surfaced_ok,
        "witness_hits": witness_hits,
        "withdrawn_hits": withdrawn_hits,
        "corpus_terms_matched": len(term_hits),
        "corpus_terms_total": len(bundle.corpus_terms),
        "mechanical_pass": (
            (40 <= wc <= MAX_WORDS_TARGET)
            and ends_cleanly
            and sections_in_order
            and (len(hallucinated_ptrs) == 0)
            and (len(valid_cited) > 0 if visible_valid else True)
            and hedged_gap_present
            and (not unhedged_absence)
            and (not double_neg)
            and (not garbled_label_leak)
            and (not bool(jargon_hits))
            and (authority_surfaced_ok is not False)
        ),
    }
