"""Latent-derived region bundle extraction for the Atlas Interpretation Layer.

Consumes A/atlas/ MultiOrientationMap / Atlas outputs for the 3-4 phrasings of one task
and assembles a compact, strictly latent-only RegionEvidenceBundle:
  - consensus region members and document envelopes (title, type, date, status, ref_no, supersession);
  - centroid neighbours (sibling regions + optional envelope-only neighbour titles from matching pin);
  - coarse corpus organisation (super-region issuers, families, dates, statuses);
  - counts, latent cosine/cohesion descriptors, and exact pointers;
  - hedged gap signals, authority/supersession witnesses, and withdrawn-at-pin doc IDs;
  - candidate corpus-native search terms extracted strictly from envelopes (0 raw text bytes read).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import re
from typing import Any, Mapping, Sequence

from ..core import Atlas, MultiOrientationMap, OrientationMap
from ..envelopes import clean_whitespace, is_garbled_title, sanitize_display_title
from ..safety import allowed_title, check_text_safe

_CODE_TERM_RE = re.compile(
    r"\b(?:RFC\s*\d{3,5}|(?:RBI|SEBI|MCB|INC|NPCI|IRDAI|FIU)[-/][A-Za-z0-9./-]{2,}|"
    r"Rule\s+\d+[A-Za-z]?|Form\s+[A-Z0-9-]{2,}|Section\s+\d+(?:\.\d+)*|"
    r"(?:int|rbi|fiuind|eba|occ|bis|fatf)-[a-z0-9-]+)\b",
    re.I,
)
_ACRONYM_RE = re.compile(
    r"\b(?:KYC|AML|CDD|OVD|RTGS|NEFT|UPI|IMPS|STR|CTR|PMLA|CKYCR|NRI|NRE|NRO|UCB|NBFC|SOP|VDA|PAN|BSBDA|HTTP|POST|URI)\b"
)
_GENERIC_TITLE_TERMS = {
    "document", "untitled document", "diary entry", "personal log", "reference passage",
    "source file", "markdown doc", "python module", "text file", "mixed", "unspecified",
    "active", "recorded", "present at pin", "regulatory document", "encyclopedia",
}


def _safe_str(val: Any, cap: int = 200, *, label: str = "field") -> str:
    txt = clean_whitespace(str(val or ""), cap)
    if txt:
        check_text_safe(txt, label=label)
    return txt


def _safe_count_map(raw: Any, *, max_items: int = 5) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, int] = {}
    for k, v in list(raw.items())[:max_items]:
        ks = _safe_str(k, 64, label="count_key")
        if ks and allowed_title(ks):
            out[ks] = int(v)
    return out


def _safe_date_range(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {"min": "", "max": "", "count_dated": 0}
    return {
        "min": _safe_str(raw.get("min", ""), 24, label="date_min"),
        "max": _safe_str(raw.get("max", ""), 24, label="date_max"),
        "count_dated": int(raw.get("count_dated", 0)),
    }


def _clean_envelope_title(
    title: str,
    *,
    doc_type: str = "",
    ref_no: str = "",
    date: str = "",
) -> str:
    cleaned = sanitize_display_title(
        title,
        doc_type=doc_type,
        ref_no=ref_no,
        date=date,
    )
    if not allowed_title(cleaned):
        fallback = clean_whitespace(doc_type or "document", 64)
        if not allowed_title(fallback):
            fallback = "document"
        check_text_safe(fallback, label="interpret_title_fallback")
        return fallback
    check_text_safe(cleaned, label="interpret_title")
    return cleaned[:120]


def _sanitize_member(raw: Mapping[str, Any]) -> dict[str, Any]:
    doc_type = _safe_str(raw.get("type", ""), 48, label="member_type")
    date = _safe_str(raw.get("date", ""), 24, label="member_date")
    ref_no = _safe_str(raw.get("ref_no", ""), 64, label="member_ref")
    return {
        "doc_id": _safe_str(raw.get("doc_id", ""), 120, label="member_doc_id"),
        "title": _clean_envelope_title(str(raw.get("title", "")), doc_type=doc_type, ref_no=ref_no, date=date),
        "type": doc_type,
        "date": date,
        "status": _safe_str(raw.get("status", "unspecified"), 64, label="member_status"),
        "ref_no": ref_no,
        "superseded_by": [_safe_str(x, 80, label="superseded_by") for x in (raw.get("superseded_by") or ())[:3]],
        "unit_score": round(float(raw.get("unit_score", 0.0)), 4),
        "pointer": _safe_str(raw.get("pointer", ""), 160, label="member_ptr"),
    }


def _sanitize_witness(raw: Mapping[str, Any]) -> dict[str, Any]:
    doc_type = _safe_str(raw.get("type") or raw.get("doc_type") or "", 48, label="witness_type")
    date = _safe_str(raw.get("date", ""), 24, label="witness_date")
    return {
        "doc_id": _safe_str(raw.get("doc_id", ""), 120, label="witness_doc_id"),
        "title": _clean_envelope_title(str(raw.get("title", "")), doc_type=doc_type, date=date),
        "type": doc_type,
        "date": date,
        "status": _safe_str(raw.get("status", ""), 64, label="witness_status"),
        "role": _safe_str(raw.get("role", ""), 120, label="witness_role"),
        "pointer": _safe_str(raw.get("pointer", ""), 160, label="witness_ptr"),
    }


def _sanitize_contrast(raw: Mapping[str, Any]) -> dict[str, Any]:
    date = _safe_str(raw.get("date", ""), 24, label="contrast_date")
    return {
        "doc_id": _safe_str(raw.get("doc_id", ""), 120, label="contrast_doc_id"),
        "title": _clean_envelope_title(str(raw.get("title", "")), date=date),
        "status": _safe_str(raw.get("status", ""), 64, label="contrast_status"),
        "date": date,
        "pointer": _safe_str(raw.get("pointer", ""), 160, label="contrast_ptr"),
    }


def _sanitize_neighbour(raw: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "region_id": _safe_str(raw.get("region_id", ""), 24, label="nb_rid"),
        "parent_region_id": _safe_str(raw.get("parent_region_id", ""), 24, label="nb_pid"),
        "cosine": round(float(raw.get("cosine", 0.0)), 4),
        "unit_count": int(raw.get("unit_count", 0)),
        "types": _safe_count_map(raw.get("types"), max_items=2),
    }
    raw_titles = raw.get("sample_titles")
    if isinstance(raw_titles, Sequence) and not isinstance(raw_titles, (str, bytes)):
        cleaned_t = [_clean_envelope_title(str(t)) for t in raw_titles[:2] if str(t).strip()]
        if cleaned_t:
            out["sample_titles"] = cleaned_t
    return out


def _sanitize_coarse(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "coarse_id": _safe_str(raw.get("coarse_id", ""), 24, label="coarse_id"),
        "phrasing_hits": int(raw.get("phrasing_hits", 1)),
        "doc_count": int(raw.get("doc_count", 0)),
        "issuers": _safe_count_map(raw.get("issuers"), max_items=4),
        "families": _safe_count_map(raw.get("families") if "families" in raw else raw.get("types"), max_items=4),
        "date_range": _safe_date_range(raw.get("date_range")),
        "statuses": _safe_count_map(raw.get("statuses"), max_items=4),
        "member_regions": [_safe_str(x, 24, label="member_reg") for x in (raw.get("member_regions") or ())[:5]],
    }


def _sanitize_region(raw: Mapping[str, Any]) -> dict[str, Any]:
    counts = raw.get("counts") or {}
    desc = raw.get("descriptors") or {}
    return {
        "region_id": _safe_str(raw.get("region_id", ""), 24, label="rid"),
        "parent_region_id": _safe_str(raw.get("parent_region_id", ""), 24, label="pid"),
        "phrasing_hits": int(raw.get("phrasing_hits", 1)),
        "score": round(float(raw.get("score", 0.0)), 4),
        "counts": {
            "matched_docs": int(counts.get("matched_docs", 0)),
            "region_docs": int(counts.get("region_docs", 0)),
            "matched_units": int(counts.get("matched_units", 0)),
            "region_units": int(counts.get("region_units", 0)),
        },
        "descriptors": {
            "max_unit_cos": round(float(desc.get("max_unit_cos", 0.0)), 4),
            "centroid_cos": round(float(desc.get("centroid_cos", 0.0)), 4),
            "cohesion": round(float(desc.get("cohesion", 0.0)), 4),
        },
        "coarse_issuers": _safe_count_map(raw.get("coarse_issuers"), max_items=3),
        "types": _safe_count_map(raw.get("types"), max_items=4),
        "date_range": _safe_date_range(raw.get("date_range")),
        "statuses": _safe_count_map(raw.get("statuses"), max_items=4),
        "members": [_sanitize_member(m) for m in (raw.get("members") or ())[:4]],
        "authority_witnesses": [_sanitize_witness(w) for w in (raw.get("authority_witnesses") or ())[:3]],
        "status_contrasts": [_sanitize_contrast(c) for c in (raw.get("status_contrasts") or ())[:2]],
        "centroid_neighbours": [_sanitize_neighbour(n) for n in (raw.get("centroid_neighbours") or ())[:2]],
    }


def _sanitize_gaps(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "coverage_tier": _safe_str(raw.get("coverage_tier", "moderate"), 32, label="coverage_tier"),
        "best_unit_cos": round(float(raw.get("best_unit_cos", 0.0)), 4),
        "gap_confidence": _safe_str(raw.get("gap_confidence", "low"), 24, label="gap_confidence"),
        "epistemic_status": _safe_str(raw.get("epistemic_status", "OPEN_UNCALIBRATED"), 40, label="epistemic_status"),
        "withdrawn_nearby": [
            {
                "doc_id": _safe_str(w.get("doc_id", ""), 120, label="wd_doc_id"),
                "withdrawn_at_gen": int(w.get("withdrawn_at_gen", 0)),
                "rank": int(w.get("rank", 0)),
            }
            for w in (raw.get("withdrawn_nearby") or ())[:4]
        ],
        "authority_witnesses": [_sanitize_witness(w) for w in (raw.get("authority_witnesses") or ())[:4]],
        "authority_notes": [_safe_str(n, 220, label="auth_note") for n in (raw.get("authority_notes") or ())[:4]],
        "not_found_in_top_regions": [_safe_str(g, 180, label="gap_item") for g in (raw.get("not_found_in_top_regions") or ())[:5]],
        "outside_top_regions": [
            {
                "aspect": _safe_str(o.get("aspect", ""), 96, label="out_aspect"),
                "suggested_region": _safe_str(o.get("suggested_region", ""), 24, label="out_region"),
                "suggested_doc": _clean_envelope_title(str(o.get("suggested_doc", ""))),
                "max_cos_outside": round(float(o.get("max_cos_outside", 0.0)), 4),
                "max_cos_top_regions": round(float(o.get("max_cos_top_regions", 0.0)), 4),
            }
            for o in (raw.get("outside_top_regions") or ())[:3]
        ],
    }


def collect_visible_pointers(
    regions: Sequence[Mapping[str, Any]],
    gaps_and_authority: Mapping[str, Any],
) -> list[str]:
    """Collect the exact deduplicated pointer allowlist strictly from final visible records."""
    ptrs: list[str] = []
    seen: set[str] = set()

    def add(p: Any) -> None:
        ps = str(p or "").strip()
        if ps and ps not in seen:
            seen.add(ps)
            ptrs.append(ps)

    for reg in regions:
        for m in reg.get("members") or ():
            add(m.get("pointer"))
        for aw in reg.get("authority_witnesses") or ():
            add(aw.get("pointer"))
        for sc in reg.get("status_contrasts") or ():
            add(sc.get("pointer"))
    for aw in gaps_and_authority.get("authority_witnesses") or ():
        add(aw.get("pointer"))
    return ptrs


@dataclass(frozen=True)
class RegionEvidenceBundle:
    """Compact, strictly latent-derived, allowlist-sanitized input for any interpreter."""

    corpus_id: str
    version_pin: str
    generation: int
    encoder: str
    bank: str
    scan_mode: str
    task: str
    phrasings: list[str]
    coarse_organization: list[dict[str, Any]]
    regions: list[dict[str, Any]]
    gaps_and_authority: dict[str, Any]
    corpus_terms: list[str]
    valid_pointers: list[str]
    map_cost: dict[str, Any]
    bytes_read_from_text: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_llm_payload(self) -> dict[str, Any]:
        """Return a compact, deduplicated, strictly allowlisted JSON payload for interpreters & grader.

        Preserves every surfaced pointer, envelope field, count, neighbour, withdrawn doc ID,
        authority witness, and gap signal while stripping empty fields and deduplicating
        repeated authority witness objects across regions vs top-level.
        """
        def _strip_empty(d: Mapping[str, Any]) -> dict[str, Any]:
            return {
                k: v for k, v in d.items()
                if v not in ("", [], {}, None)
            }

        coarse_raw = [_sanitize_coarse(c) for c in self.coarse_organization[:4]]
        coarse: list[dict[str, Any]] = []
        for co in coarse_raw:
            dr = co.get("date_range") or {}
            item = {
                "coarse_id": co["coarse_id"],
                "phrasing_hits": co["phrasing_hits"],
                "doc_count": co["doc_count"],
                "issuers": co["issuers"],
                "families": co["families"],
                "statuses": co["statuses"],
                "member_regions": co["member_regions"],
            }
            if int(dr.get("count_dated", 0)) > 0:
                item["date_range"] = f"{dr['min']}..{dr['max']} ({dr['count_dated']})"
            coarse.append(_strip_empty(item))

        regions_raw = [_sanitize_region(r) for r in self.regions[:5]]
        gaps_raw = _sanitize_gaps(self.gaps_and_authority)

        # Deduplicate full authority witness records once in gaps_and_authority;
        # reference them by doc_id inside individual regions to avoid repeating JSON blocks.
        witness_by_id: dict[str, dict[str, Any]] = {}
        for aw in gaps_raw.get("authority_witnesses") or ():
            did = str(aw.get("doc_id") or "")
            if did and did not in witness_by_id:
                witness_by_id[did] = _strip_empty(aw)
        for reg in regions_raw:
            for aw in reg.get("authority_witnesses") or ():
                did = str(aw.get("doc_id") or "")
                if did and did not in witness_by_id:
                    witness_by_id[did] = _strip_empty(aw)

        regions: list[dict[str, Any]] = []
        for reg in regions_raw:
            members_compact: list[dict[str, Any]] = []
            for m in reg.get("members") or ():
                mc = _strip_empty(
                    {
                        "title": m.get("title", ""),
                        "type": m.get("type", ""),
                        "date": m.get("date", ""),
                        "status": m.get("status", ""),
                        "ref_no": m.get("ref_no", ""),
                        "superseded_by": m.get("superseded_by") or [],
                        "score": round(float(m.get("unit_score", 0.0)), 3),
                        "pointer": m.get("pointer", ""),
                    }
                )
                did = str(m.get("doc_id") or "")
                ptr = str(m.get("pointer") or "")
                if did and not ptr.startswith(did + "@"):
                    mc["doc_id"] = did
                members_compact.append(mc)

            contrasts_compact: list[dict[str, Any]] = []
            for sc in reg.get("status_contrasts") or ():
                scc = _strip_empty(
                    {
                        "title": sc.get("title", ""),
                        "date": sc.get("date", ""),
                        "status": sc.get("status", ""),
                        "pointer": sc.get("pointer", ""),
                    }
                )
                did = str(sc.get("doc_id") or "")
                ptr = str(sc.get("pointer") or "")
                if did and not ptr.startswith(did + "@"):
                    scc["doc_id"] = did
                contrasts_compact.append(scc)

            neighbours_compact = [
                _strip_empty(
                    {
                        "region_id": nb.get("region_id", ""),
                        "parent_region_id": nb.get("parent_region_id", ""),
                        "cosine": round(float(nb.get("cosine", 0.0)), 3),
                        "unit_count": int(nb.get("unit_count", 0)),
                        "types": nb.get("types") or {},
                        "sample_titles": nb.get("sample_titles") or [],
                    }
                )
                for nb in (reg.get("centroid_neighbours") or ())
            ]

            dr = reg.get("date_range") or {}
            reg_item: dict[str, Any] = {
                "region_id": reg["region_id"],
                "parent_region_id": reg["parent_region_id"],
                "phrasing_hits": reg["phrasing_hits"],
                "score": round(float(reg["score"]), 3),
                "counts": reg["counts"],
                "types": reg["types"],
                "statuses": reg["statuses"],
                "members": members_compact,
                "authority_witness_ids": [
                    str(aw.get("doc_id") or "")
                    for aw in (reg.get("authority_witnesses") or ())
                    if str(aw.get("doc_id") or "")
                ],
                "status_contrasts": contrasts_compact,
                "centroid_neighbours": neighbours_compact,
            }
            if int(dr.get("count_dated", 0)) > 0:
                reg_item["date_range"] = f"{dr['min']}..{dr['max']} ({dr['count_dated']})"
            regions.append(_strip_empty(reg_item))

        gaps_compact = _strip_empty(
            {
                "coverage_tier": gaps_raw.get("coverage_tier", ""),
                "best_unit_cos": round(float(gaps_raw.get("best_unit_cos", 0.0)), 3),
                "gap_confidence": gaps_raw.get("gap_confidence", ""),
                "withdrawn_nearby": [_strip_empty(w) for w in (gaps_raw.get("withdrawn_nearby") or ())],
                "authority_witnesses": list(witness_by_id.values())[:8],
                "authority_notes": [n[:160] for n in (gaps_raw.get("authority_notes") or ())[:3]],
                "not_found_in_top_regions": list(gaps_raw.get("not_found_in_top_regions") or ()),
                "outside_top_regions": [_strip_empty(o) for o in (gaps_raw.get("outside_top_regions") or ())],
            }
        )

        return _strip_empty(
            {
                "corpus_id": _safe_str(self.corpus_id, 96, label="corpus_id"),
                "version_pin": _safe_str(self.version_pin[:12], 16, label="version_pin"),
                "generation": int(self.generation),
                "task": _safe_str(self.task, 400, label="task"),
                "phrasings": [_safe_str(p, 260, label="phrasing") for p in self.phrasings[:8]],
                "coarse_organization": coarse,
                "regions": regions,
                "gaps_and_authority": gaps_compact,
                "corpus_terms": [_safe_str(t, 64, label="term") for t in self.corpus_terms[:16]],
            }
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RegionEvidenceBundle":
        if "bytes_read_from_text" not in data or int(data["bytes_read_from_text"]) != 0:
            raise ValueError("RegionEvidenceBundle requires explicit bytes_read_from_text == 0")
        coarse = [_sanitize_coarse(c) for c in (data.get("coarse_organization") or ())[:4]]
        regions = [_sanitize_region(r) for r in (data.get("regions") or ())[:5]]
        gaps = _sanitize_gaps(data.get("gaps_and_authority") or {})
        visible_ptrs = collect_visible_pointers(regions, gaps)
        return cls(
            corpus_id=_safe_str(data["corpus_id"], 96, label="corpus_id"),
            version_pin=_safe_str(data.get("version_pin", ""), 64, label="version_pin"),
            generation=int(data.get("generation", 0)),
            encoder=_safe_str(data.get("encoder", ""), 64, label="encoder"),
            bank=_safe_str(data.get("bank", "default"), 32, label="bank"),
            scan_mode=_safe_str(data.get("scan_mode", "auto"), 32, label="scan_mode"),
            task=_safe_str(data.get("task", ""), 400, label="task"),
            phrasings=[_safe_str(p, 260, label="phrasing") for p in (data.get("phrasings") or ())[:8]],
            coarse_organization=coarse,
            regions=regions,
            gaps_and_authority=gaps,
            corpus_terms=[_safe_str(t, 64, label="term") for t in (data.get("corpus_terms") or ())[:16]],
            valid_pointers=visible_ptrs,
            map_cost=dict(data.get("map_cost") or {}),
            bytes_read_from_text=0,
        )


def _extract_corpus_terms(
    coarse_organization: Sequence[Mapping[str, Any]],
    regions: Sequence[Mapping[str, Any]],
    gaps_and_authority: Mapping[str, Any],
    *,
    max_terms: int = 16,
) -> list[str]:
    """Extract corpus-native search terms strictly from surfaced document envelopes."""
    scored: Counter[str] = Counter()
    display: dict[str, str] = {}

    def add_term(raw: str, weight: int) -> None:
        term = clean_whitespace(raw.strip(" \t\r\n.,;:()[]\"'"), 64)
        if not term or len(term) < 2:
            return
        low = term.casefold()
        if low in _GENERIC_TITLE_TERMS or is_garbled_title(term):
            return
        if not allowed_title(term):
            return
        check_text_safe(term, label="corpus_term")
        scored[low] += weight
        display.setdefault(low, term)

    for co in coarse_organization:
        for issuer, cnt in list((co.get("issuers") or {}).items())[:3]:
            add_term(str(issuer), 3 + min(3, int(cnt)))
        for fam, cnt in list((co.get("families") or {}).items())[:3]:
            add_term(str(fam), 2 + min(2, int(cnt)))

    for reg in regions:
        for tname in list((reg.get("types") or {}).keys())[:3]:
            add_term(str(tname), 2)
        for member in reg.get("members") or ():
            ref_no = str(member.get("ref_no") or "").strip()
            if ref_no:
                add_term(ref_no, 8)
            title = str(member.get("title") or "").strip()
            if title:
                for m in _CODE_TERM_RE.finditer(title):
                    add_term(m.group(0), 7)
                for m in _ACRONYM_RE.finditer(title):
                    add_term(m.group(0), 5)
                if not title.casefold().startswith("session "):
                    head = clean_whitespace(title.split(" — ")[0].split(":")[0], 56)
                    if 2 <= len(head.split()) <= 6:
                        add_term(head, 4)
            doc_id = str(member.get("doc_id") or "").strip()
            if doc_id and re.match(r"^(?:int|rbi|fiuind|rfc|old-rule|new-rule|supersession)", doc_id, re.I):
                if not re.search(r"[0-9a-f]{10,}", doc_id, re.I):
                    add_term(doc_id, 5)
        for aw in reg.get("authority_witnesses") or ():
            add_term(str(aw.get("doc_id") or ""), 6)
            for m in _CODE_TERM_RE.finditer(str(aw.get("title") or "")):
                add_term(m.group(0), 6)

    for aw in gaps_and_authority.get("authority_witnesses") or ():
        add_term(str(aw.get("doc_id") or ""), 6)
    for wd in gaps_and_authority.get("withdrawn_nearby") or ():
        add_term(str(wd.get("doc_id") or ""), 6)

    ordered = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))
    return [display[k] for k, _ in ordered[:max_terms]]


def _enrich_neighbour_titles(atlas: Atlas | None, sib: Mapping[str, Any]) -> list[str]:
    """Attach 1-2 sanitized envelope titles for a sibling region from an exact pin-matched Atlas (0 body reads)."""
    if atlas is None:
        return []
    rid_str = str(sib.get("region_id") or "")
    m = re.fullmatch(r"R(\d+)", rid_str)
    if not m:
        return []
    r_idx = int(m.group(1))
    if not (0 <= r_idx < atlas.hierarchy.k_fine):
        return []
    titles: list[str] = []
    seen_docs: set[int] = set()
    cand_doc_indices: list[int] = []
    for uid in atlas.hierarchy.fine_exemplars[r_idx].tolist():
        if uid >= 0:
            did = int(atlas.unit_doc_idx[uid])
            if atlas.hierarchy.doc_active[did] and did not in seen_docs:
                seen_docs.add(did)
                cand_doc_indices.append(did)
    for did in atlas._region_primary_docs[r_idx][:4]:
        if atlas.hierarchy.doc_active[did] and did not in seen_docs:
            seen_docs.add(did)
            cand_doc_indices.append(did)
    for did in cand_doc_indices:
        env = atlas.envelopes[did]
        cleaned = _clean_envelope_title(env.title, doc_type=env.doc_type, ref_no=env.ref_no, date=env.date)
        if cleaned and cleaned not in titles:
            titles.append(cleaned)
        if len(titles) >= 2:
            break
    return titles


def extract_bundle_from_multi(
    multi: MultiOrientationMap,
    *,
    task: str = "",
    atlas: Atlas | None = None,
    max_regions: int = 5,
    max_members_per_region: int = 4,
) -> RegionEvidenceBundle:
    """Build a compact RegionEvidenceBundle from an Atlas MultiOrientationMap (strict 0 raw text reads)."""
    # Strict explicit zero-read verification on aggregate AND every constituent map.
    if "bytes_read_from_text" not in multi.map_cost or int(multi.map_cost["bytes_read_from_text"]) != 0:
        raise ValueError("Refusing MultiOrientationMap without explicit map_cost['bytes_read_from_text'] == 0")
    for idx_m, omap in enumerate(multi.maps):
        if "bytes_read_from_text" not in omap.stats or int(omap.stats["bytes_read_from_text"]) != 0:
            raise ValueError(f"Refusing constituent map[{idx_m}] without explicit stats['bytes_read_from_text'] == 0")
        if omap.corpus_id != multi.corpus_id or omap.version_pin != multi.version_pin or omap.generation != multi.generation:
            raise ValueError(
                f"Pin/generation mismatch in constituent map[{idx_m}]: "
                f"{omap.corpus_id}@{omap.version_pin[:12]}(g{omap.generation}) vs "
                f"{multi.corpus_id}@{multi.version_pin[:12]}(g{multi.generation})"
            )

    # Pin-match guard before using `atlas` for neighbour envelope enrichment.
    verified_atlas: Atlas | None = None
    if atlas is not None:
        if (
            atlas.corpus_id != multi.corpus_id
            or atlas.pin != multi.version_pin
            or atlas.generation != multi.generation
        ):
            raise ValueError(
                f"Atlas enrichment snapshot mismatch: {atlas.corpus_id}@{atlas.pin[:12]}(g{atlas.generation}) "
                f"!= {multi.corpus_id}@{multi.version_pin[:12]}(g{multi.generation})"
            )
        verified_atlas = atlas

    members_by_region: dict[str, dict[str, dict[str, Any]]] = {}
    contrasts_by_region: dict[str, dict[str, dict[str, Any]]] = {}
    witnesses_by_region: dict[str, dict[str, dict[str, Any]]] = {}
    siblings_by_region: dict[str, list[dict[str, Any]]] = {}
    outside_top: dict[tuple[str, str], dict[str, Any]] = {}

    for omap in multi.maps:
        for out in omap.absence.outside_top_regions:
            key = (str(out.get("aspect", "")).casefold(), str(out.get("suggested_region", "")))
            prev = outside_top.get(key)
            if prev is None or float(out.get("max_cos_outside", 0.0)) > float(prev.get("max_cos_outside", 0.0)):
                outside_top[key] = {
                    "aspect": _safe_str(out.get("aspect", ""), 96, label="out_aspect"),
                    "suggested_region": _safe_str(out.get("suggested_region", ""), 24, label="out_region"),
                    "suggested_doc": _clean_envelope_title(str(out.get("suggested_doc", ""))),
                    "max_cos_outside": round(float(out.get("max_cos_outside", 0.0)), 4),
                    "max_cos_top_regions": round(float(out.get("max_cos_top_regions", 0.0)), 4),
                }
        for reg in omap.regions:
            rid = reg.region_id
            mb = members_by_region.setdefault(rid, {})
            for rep in reg.representatives:
                did = str(rep.get("doc_id") or "")
                sc = float(rep.get("unit_score", 0.0))
                if did and (did not in mb or sc > float(mb[did]["unit_score"])):
                    mb[did] = _sanitize_member(rep)
            cb = contrasts_by_region.setdefault(rid, {})
            for sc_item in reg.status_contrasts:
                did = str(sc_item.get("doc_id") or "")
                if did and did not in cb:
                    cb[did] = _sanitize_contrast(sc_item)
            wb = witnesses_by_region.setdefault(rid, {})
            for aw in reg.authority_witnesses:
                did = str(aw.get("doc_id") or "")
                if did and did not in wb:
                    wb[did] = _sanitize_witness(aw)
            if rid not in siblings_by_region and reg.sibling_regions:
                siblings_by_region[rid] = [dict(s) for s in reg.sibling_regions[:2]]

    coarse_out = [_sanitize_coarse(co) for co in (multi.coarse_overview or ())[:4]]

    regions_out: list[dict[str, Any]] = []
    for cr in (multi.consensus_regions or ())[:max_regions]:
        rid = str(cr["region_id"])
        mb = members_by_region.get(rid)
        if not mb:
            mb = {}
            for rep in cr.get("representatives") or ():
                did = str(rep.get("doc_id") or "")
                if did:
                    mb[did] = _sanitize_member(rep)
        members = sorted(mb.values(), key=lambda m: (-float(m["unit_score"]), m["doc_id"]))[:max_members_per_region]

        auth_w = list((witnesses_by_region.get(rid) or {}).values())[:3]
        if not auth_w and cr.get("authority_witnesses"):
            auth_w = [_sanitize_witness(aw) for aw in (cr.get("authority_witnesses") or ())[:3]]

        contrasts = list((contrasts_by_region.get(rid) or {}).values())[:2]
        raw_sibs = siblings_by_region.get(rid) or list(cr.get("sibling_regions") or ())[:2]
        neighbours: list[dict[str, Any]] = []
        for s in raw_sibs[:2]:
            nb = _sanitize_neighbour(s)
            nb_titles = _enrich_neighbour_titles(verified_atlas, s)
            if nb_titles:
                nb["sample_titles"] = nb_titles
            neighbours.append(nb)

        coarse_org = cr.get("coarse_organization") or {}
        regions_out.append(
            _sanitize_region(
                {
                    "region_id": rid,
                    "parent_region_id": cr.get("parent_region_id", ""),
                    "phrasing_hits": cr.get("phrasing_hits", 1),
                    "score": cr.get("score", 0.0),
                    "counts": cr.get("counts") or {},
                    "descriptors": cr.get("descriptors") or {},
                    "coarse_issuers": coarse_org.get("issuers") or {},
                    "types": cr.get("types") or {},
                    "date_range": cr.get("date_range") or {},
                    "statuses": cr.get("statuses") or {},
                    "members": members,
                    "authority_witnesses": auth_w,
                    "status_contrasts": contrasts,
                    "centroid_neighbours": neighbours,
                }
            )
        )

    abs_in = multi.absence_summary or {}
    top_witnesses: list[dict[str, Any]] = []
    seen_w: set[str] = set()
    for aw in abs_in.get("authority_witnesses") or ():
        did = str(aw.get("doc_id") or "")
        if did and did not in seen_w:
            seen_w.add(did)
            top_witnesses.append(_sanitize_witness(aw))

    gaps_and_authority = _sanitize_gaps(
        {
            "coverage_tier": abs_in.get("best_coverage_tier", "moderate"),
            "best_unit_cos": abs_in.get("best_unit_cos", 0.0),
            "gap_confidence": abs_in.get("gap_confidence", "low"),
            "epistemic_status": abs_in.get("epistemic_status", "OPEN_UNCALIBRATED"),
            "withdrawn_nearby": abs_in.get("withdrawn_nearby") or (),
            "authority_witnesses": top_witnesses[:4],
            "authority_notes": abs_in.get("authority_notes") or (),
            "not_found_in_top_regions": abs_in.get("not_found_in_top_regions") or (),
            "outside_top_regions": sorted(
                outside_top.values(),
                key=lambda x: (-float(x["max_cos_outside"]), x["suggested_region"]),
            )[:3],
        }
    )

    visible_pointers = collect_visible_pointers(regions_out, gaps_and_authority)
    corpus_terms = _extract_corpus_terms(coarse_out, regions_out, gaps_and_authority)
    task_clean = _safe_str(task, 400, label="interpret_task") if task else _safe_str(multi.queries[0] if multi.queries else "", 400, label="interpret_task")

    return RegionEvidenceBundle(
        corpus_id=_safe_str(multi.corpus_id, 96, label="corpus_id"),
        version_pin=_safe_str(multi.version_pin, 64, label="version_pin"),
        generation=int(multi.generation),
        encoder=_safe_str(multi.encoder, 64, label="encoder"),
        bank=_safe_str(multi.bank, 32, label="bank"),
        scan_mode=_safe_str(multi.scan_mode, 32, label="scan_mode"),
        task=task_clean,
        phrasings=[_safe_str(q, 260, label="phrasing") for q in multi.queries],
        coarse_organization=coarse_out,
        regions=regions_out,
        gaps_and_authority=gaps_and_authority,
        corpus_terms=corpus_terms,
        valid_pointers=visible_pointers,
        map_cost=dict(multi.map_cost),
        bytes_read_from_text=0,
    )


def extract_bundle_from_single(
    omap: OrientationMap,
    *,
    task: str = "",
    atlas: Atlas | None = None,
    max_regions: int = 5,
    max_members_per_region: int = 4,
) -> RegionEvidenceBundle:
    """Wrap a single OrientationMap into the uniform RegionEvidenceBundle schema."""
    if "bytes_read_from_text" not in omap.stats or int(omap.stats["bytes_read_from_text"]) != 0:
        raise ValueError("Refusing OrientationMap without explicit stats['bytes_read_from_text'] == 0")
    reg_dicts = []
    coarse_hits: dict[str, dict[str, Any]] = {}
    all_w: dict[str, dict[str, Any]] = {}
    for r in omap.regions:
        d = r.to_dict()
        d["phrasing_hits"] = 1
        d["phrasing_indices"] = [0]
        d["best_score"] = r.score
        reg_dicts.append(d)
        for aw in r.authority_witnesses:
            all_w.setdefault(aw["doc_id"], aw)
        cid = r.parent_region_id
        if cid not in coarse_hits:
            co = dict(r.coarse_organization)
            co["phrasing_hits"] = 1
            co["best_coarse_cos"] = float(r.descriptors.get("coarse_cos", 0.0))
            co["member_regions"] = [r.region_id]
            coarse_hits[cid] = co
        elif r.region_id not in coarse_hits[cid]["member_regions"]:
            coarse_hits[cid]["member_regions"].append(r.region_id)

    gaps: list[str] = list(omap.absence.temporal_gaps)
    for asp in omap.absence.absent_aspects:
        gaps.append(
            f"'{asp['aspect']}' (max_cos={asp['max_cos_all']:.2f} vs floor={asp['corpus_floor']:.2f}, conf={asp.get('confidence', 'low')})"
        )
    multi = MultiOrientationMap(
        queries=[omap.query],
        corpus_id=omap.corpus_id,
        version_pin=omap.version_pin,
        generation=omap.generation,
        encoder=omap.encoder,
        bank=omap.bank,
        scan_mode=omap.scan_mode,
        text=omap.text,
        summary=omap.summary,
        maps=[omap],
        consensus_regions=reg_dicts,
        coarse_overview=list(coarse_hits.values()),
        absence_summary={
            "best_coverage_tier": omap.absence.coverage_tier,
            "best_unit_cos": omap.absence.best_unit_cos,
            "gap_confidence": omap.absence.gap_confidence,
            "epistemic_status": omap.absence.epistemic_status,
            "withdrawn_nearby": list(omap.absence.withdrawn_nearby),
            "authority_witnesses": list(all_w.values())[:5],
            "authority_notes": list(omap.absence.authority_gaps)[:5],
            "not_found_in_top_regions": gaps[:6],
        },
        map_cost={
            "queries_batched": 1,
            "encode_ms": float(omap.stats.get("encode_ms", 0.0)),
            "scan_ms": float(omap.stats.get("scan_ms", 0.0)),
            "llm_ms": 0.0,
            "llm_calls": 0,
            "total_ms": float(omap.stats.get("latency_ms", 0.0)),
            "bytes_read_from_text": 0,
        },
        stats=dict(omap.stats),
    )
    return extract_bundle_from_multi(
        multi,
        task=task or omap.query,
        atlas=atlas,
        max_regions=max_regions,
        max_members_per_region=max_members_per_region,
    )


def extract_bundle_from_atlas(
    atlas: Atlas,
    phrasings: Sequence[str],
    *,
    task: str = "",
    k_regions: int = 4,
    bank: str = "default",
    scan_mode: str = "auto",
    max_representatives: int = 4,
    pin: str | None = None,
) -> RegionEvidenceBundle:
    """Query a persisted Atlas across 3-4 phrasings with zero LLM calls and return a RegionEvidenceBundle."""
    multi = atlas.map_many(
        phrasings,
        k_regions=k_regions,
        bank=bank,
        scan_mode=scan_mode,
        summarizer="none",
        max_representatives=max_representatives,
        pin=pin,
    )
    enrich_atlas = (
        atlas
        if (atlas.corpus_id == multi.corpus_id and atlas.pin == multi.version_pin and atlas.generation == multi.generation)
        else None
    )
    return extract_bundle_from_multi(
        multi,
        task=task,
        atlas=enrich_atlas,
        max_regions=max(k_regions, 5),
        max_members_per_region=max_representatives,
    )
