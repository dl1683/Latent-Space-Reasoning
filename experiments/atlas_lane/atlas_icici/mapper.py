"""Natural-language ORIENTATION MAP renderer over the persistent latent atlas readout."""
from __future__ import annotations

from typing import Any

from .custody import CustodyStore
from .schema import (
    DOC_TYPES,
    DOC_TYPE_LABELS,
    ISSUERS,
    ISSUER_LABELS,
    STATUS_NAMES,
    STRATUM_LABELS,
)


def _fmt_year_span(year_stats: list[float | None]) -> str:
    lo, med, hi = year_stats
    if lo is None or hi is None:
        return "undated"
    y0, y1 = int(lo), int(hi)
    if y0 == y1:
        return str(y0)
    return f"{y0}–{y1}"


def _fmt_counts(counts: list[int], names: tuple[str, ...], labels: dict[str, str], limit: int = 4) -> str:
    pairs = [(cnt, labels.get(names[i], names[i])) for i, cnt in enumerate(counts) if cnt > 0]
    pairs.sort(key=lambda x: (-x[0], x[1]))
    parts = [f"{lbl} {cnt}" for cnt, lbl in pairs[:limit]]
    if len(pairs) > limit:
        parts.append(f"+{len(pairs) - limit} more")
    return ", ".join(parts) or "none"


def _fmt_statuses(status_counts: list[int]) -> str:
    parts = []
    for i, cnt in enumerate(status_counts):
        if cnt > 0:
            parts.append(f"{STATUS_NAMES[i]} {cnt}")
    return ", ".join(parts) or "active"


def _format_doc_line(
    doc_idx: int,
    rep: dict[str, Any] | None,
    custody: CustodyStore,
    *,
    concise: bool,
    include_cues: bool,
    tag_prefix: str = "",
) -> list[str]:
    rec = custody.docs[doc_idx]
    title_cap = 75 if concise else 118
    title = rec["title"][:title_cap]
    dtype = DOC_TYPE_LABELS.get(rec["doc_type"], rec["doc_type"])
    ref_part = f" ({rec['ref_no']})" if rec["ref_no"] else ""
    date_str = rec["doc_date"] or "undated"
    if rec["updated_date"] and rec["updated_date"] != rec["doc_date"]:
        date_str = f"{date_str}, updated {rec['updated_date']}"

    sec = rep.get("section") if rep else None
    if sec is not None:
        ptr = f"{rec['doc_id']}@{sec['byte_start']}–{sec['byte_end']}"
    else:
        ptr = f"{rec['doc_id']}@0–{min(rec['bytes'], 800)}"

    auth = rep.get("authority") if rep else None
    status_str = auth["status"] if auth else rec["manifest_status"]
    if auth and not auth["available"]:
        status_str = f"{status_str} / UNAVAILABLE"

    scope_str = f", scope={rec['entity_scope']}" if rec["entity_scope"] else ""
    bridge_tag = " [bridged]" if (rep and rep.get("bridge_boost", 0.0) >= 0.04 and rep.get("direct_score", 0.0) < 0.72) else ""
    line = f"  - {tag_prefix}[{ptr}] {title}{ref_part} | {dtype}{scope_str} | {date_str} | status={status_str}{bridge_tag}"
    out = [line]

    if auth is not None:
        # Withdrawal banner pointer (critical for Q23/Q24!).
        if auth["status"] == "withdrawn":
            w_u = auth["withdrawal_unit"]
            snip = custody.read_unit_snippet(doc_idx, w_u, max_chars=135) if (include_cues and w_u >= 0) else None
            if snip:
                txt, sb, eb = snip
                out.append(f"    ! WITHDRAWN NOTICE [{rec['doc_id']}@{sb}–{eb}]: \"{txt}\"")
            if auth["current_available_docs"]:
                succs = ", ".join(
                    f"[{custody.docs[s]['doc_id']}] {custody.docs[s]['title'][:68]}"
                    for s in auth["current_available_docs"][:2]
                )
                out.append(f"    ! Do NOT quote as current; active successor(s): {succs}")
            else:
                out.append("    ! Do NOT quote as current; NO active replacement circular detected in corpus (abstain/verify).")
        elif auth["status"] in ("superseded", "older_edition", "likely_superseded_reissue"):
            if auth["current_available_docs"]:
                succs = "; ".join(
                    f"[{custody.docs[s]['doc_id']}] {custody.docs[s]['title'][:72]} ({custody.docs[s]['eff_date'] or custody.docs[s]['doc_date']})"
                    for s in auth["current_available_docs"][:2]
                )
                out.append(f"    ! {auth['status'].upper()} -> Current authority: {succs}")
            else:
                out.append(f"    ! {auth['status'].upper()} -> Current replacement unavailable/missing in corpus (do NOT reinstate).")
        elif auth["status"] == "possibly_superseded" and auth["possible_successors"]:
            ps = ", ".join(f"[{custody.docs[s]['doc_id']}]" for s in auth["possible_successors"][:3])
            out.append(f"    ! Possibly superseded (repeal/saving list); verify against: {ps}")

        # Latest edition pointer for active Master Directions with "Updated as on ..." stamps.
        if not concise and include_cues and auth["status"] == "active" and rec["updated_date"] and auth["edition_unit"] >= 0:
            snip = custody.read_unit_snippet(doc_idx, auth["edition_unit"], max_chars=90)
            if snip and "updated" in snip[0].lower():
                txt, sb, eb = snip
                out.append(f"    * Edition stamp [{rec['doc_id']}@{sb}–{eb}]: \"{txt}\"")

    return out


def render_orientation_map(
    query: str,
    orient_result: dict[str, Any],
    custody: CustodyStore,
    *,
    concise: bool = False,
    include_cues: bool = True,
) -> str:
    """Render a compact, structured natural-language ORIENTATION MAP for the harness."""
    counts = custody.manifest["counts"]
    regions = orient_result["regions"]
    gaps = orient_result["gaps"]

    lines: list[str] = [
        f"ORIENTATION MAP (ICICI Atlas: {counts['admissible_docs']:,} docs / {counts['eligible_units']:,} units / {counts['fine_regions']} latent regions; latent {orient_result['latent_ms']:.1f} ms)",
        f"Query: {query}",
    ]

    for rank_i, reg in enumerate(regions, 1):
        r_id = reg["region_id"]
        label = custody.region_labels.get(r_id, f"Region #{r_id}")
        types_s = _fmt_counts(reg["type_counts"], DOC_TYPES, DOC_TYPE_LABELS, limit=3 if concise else 5)
        issuers_s = _fmt_counts(reg["issuer_counts"], ISSUERS, ISSUER_LABELS, limit=3)
        dates_s = _fmt_year_span(reg["year_stats"])
        status_s = _fmt_statuses(reg["status_counts"])
        via_s = ""
        if reg["bridge_boost"] >= 0.04 and reg["bridged_from_regions"]:
            src_lbls = [custody.region_labels.get(sr, f"R#{sr}")[:48] for sr in reg["bridged_from_regions"][:2]]
            via_s = f" | bridged from: {'; '.join(src_lbls)}"
        lines.append(
            f"\n[Region {rank_i}] {label} (id=R{r_id}, score={reg['score']:.3f}{via_s})"
        )
        lines.append(
            f"  Scope: {reg['doc_count']} docs / {reg['unit_count']:,} units | Issuers: {issuers_s} | Types: {types_s} | Dates: {dates_s} | Status: {status_s}"
        )

        # Render top representatives.
        shown_docs: set[int] = set()
        for rep in reg["representatives"]:
            di = rep["doc_idx"]
            shown_docs.add(di)
            lines.extend(_format_doc_line(di, rep, custody, concise=concise, include_cues=include_cues))

        # Render promoted active successors if any top hit was superseded/older edition.
        for succ_di in reg.get("promoted_successors", [])[:2]:
            if succ_di not in shown_docs:
                shown_docs.add(succ_di)
                lines.extend(
                    _format_doc_line(
                        succ_di,
                        None,
                        custody,
                        concise=concise,
                        include_cues=False,
                        tag_prefix="[ACTIVE SUCCESSOR] ",
                    )
                )

        # Family and linked-region pointers.
        if not concise:
            fam_notes = [custody.fam_tags[fid] for fid in reg.get("family_ids", []) if fid in custody.fam_tags and custody.fam_tags[fid]]
            link_notes = [custody.region_labels.get(lr, f"R{lr}")[:55] for lr in reg.get("linked_regions", [])[:2]]
            extras = []
            if fam_notes:
                extras.append("Families: " + ", ".join(fam_notes[:3]))
            if link_notes:
                extras.append("Linked regions: " + "; ".join(link_notes))
            if extras:
                lines.append("  " + " | ".join(extras))

    # ---------------- What seems absent / coverage & trap diagnostics
    lines.append("\nWhat seems absent / coverage caveats:")
    gap_notes: list[str] = []

    if gaps["weak_overall_match"]:
        gap_notes.append(
            f"Weak corpus coverage overall (best Indian section sim={max(gaps['stratum_max_sec']['rbi_master'], gaps['stratum_max_sec']['rbi_circulars'], gaps['stratum_max_sec']['mcb_internal'], gaps['stratum_max_sec']['fiuind_statutory']):.3f}); "
            "the requested rule, issuer, or framework may be absent from this corpus (issuers indexed: RBI, MCB Internal, FIU-IND, EBA, OCC, FinCEN, BIS)."
        )
    if gaps["intl_stronger_than_indian"]:
        gap_notes.append(
            f"International supervision (EBA/OCC/FinCEN sim={gaps['stratum_max_sec']['intl_supervision']:.3f}) scored higher than Indian regulatory/internal strata "
            f"(RBI={max(gaps['stratum_max_sec']['rbi_master'], gaps['stratum_max_sec']['rbi_circulars']):.3f}, MCB={gaps['stratum_max_sec']['mcb_internal']:.3f}); "
            "verify whether an Indian/MCB policy actually exists before answering."
        )
    if gaps["weak_mcb_internal_match"]:
        gap_notes.append(
            f"No strong MCB internal policy/SOP match (max internal section sim={gaps['stratum_max_sec']['mcb_internal']:.3f}, "
            f"head sim={gaps['stratum_max_head']['mcb_internal']:.3f} < calibrated floor {gaps['mcb_weak_threshold']:.3f}); "
            "internal bank policy for this topic may be missing."
        )

    for di in gaps["withdrawn_no_successor_docs"]:
        rec = custody.docs[di]
        gap_notes.append(
            f"Withdrawn without detected replacement: [{rec['doc_id']}] {rec['title'][:75]} is WITHDRAWN and no active successor circular was found in the corpus."
        )

    for pair in gaps["coexisting_editions"]:
        a, b = custody.docs[pair[0]], custody.docs[pair[1]]
        gap_notes.append(
            f"Coexisting active Master Directions: [{a['doc_id']}] ({a['eff_date'] or a['doc_date']}) and [{b['doc_id']}] ({b['eff_date'] or b['doc_date']}) are BOTH marked active — check both for latest authority."
        )

    for alert in gaps["entity_sibling_alerts"][:2]:
        d_rec = custody.docs[alert["doc_idx"]]
        scopes = sorted(
            {
                custody.docs[s]["entity_scope"]
                for s in alert["sibling_docs"]
                if custody.docs[s]["entity_scope"]
            }
        )
        if scopes:
            gap_notes.append(
                f"Entity-scope sibling trap around [{d_rec['doc_id']}] ({d_rec['entity_scope'] or 'RBI'}): parallel directions exist for {', '.join(scopes[:6])} — confirm commercial-bank applicability."
            )

    if not gap_notes:
        # Still report stratum summary so the harness knows which layers were strong vs quiet.
        quiet = [
            STRATUM_LABELS[s]
            for s in ("mcb_internal", "rbi_master", "fiuind_statutory")
            if gaps["stratum_max_sec"][s] < 0.68
        ]
        if quiet:
            gap_notes.append(f"Lower-signal strata for this query: {', '.join(quiet)}.")
        else:
            gap_notes.append("Multiple Indian regulatory and internal strata responded; verify exact clauses and effective dates via search.")

    gap_notes.append("Note: An orientation map highlights candidate territories and known status flags; it does not certify corpus-wide absence.")
    for note in gap_notes:
        lines.append(f"  - {note}")

    return "\n".join(lines)


def render_multi_orientation_map(
    queries: list[str],
    results: list[dict[str, Any]],
    custody: CustodyStore,
    *,
    top_regions: int = 7,
    concise: bool = False,
) -> str:
    """Merge 3–4 alternative-phrasing atlas orientations into one unified orientation map."""
    if len(queries) == 1:
        return render_orientation_map(queries[0], results[0], custody, concise=concise)

    # Fuse regions across queries by max score + multi-query hit bonus, merging top representatives.
    merged_regions: dict[int, dict[str, Any]] = {}
    region_hits: dict[int, list[int]] = {}
    for qi, res in enumerate(results, 1):
        for reg in res["regions"]:
            rid = reg["region_id"]
            region_hits.setdefault(rid, []).append(qi)
            if rid not in merged_regions:
                merged_regions[rid] = {
                    **reg,
                    "representatives": list(reg["representatives"]),
                    "promoted_successors": list(reg.get("promoted_successors", [])),
                }
            else:
                cur = merged_regions[rid]
                cur["score"] = max(cur["score"], reg["score"]) + 0.015
                cur["bridge_boost"] = max(cur["bridge_boost"], reg["bridge_boost"])
                seen_d = {r["doc_idx"] for r in cur["representatives"]}
                for rep in reg["representatives"]:
                    if rep["doc_idx"] not in seen_d:
                        cur["representatives"].append(rep)
                        seen_d.add(rep["doc_idx"])
                for s in reg.get("promoted_successors", []):
                    if s not in cur["promoted_successors"]:
                        cur["promoted_successors"].append(s)

    ranked = sorted(merged_regions.values(), key=lambda r: -r["score"])[:top_regions]
    for reg in ranked:
        reg["representatives"].sort(key=lambda r: -r["score"])
        reg["representatives"] = reg["representatives"][:4]

    # Merge gap diagnostics conservatively across queries (e.g., max of stratum sims).
    strata_keys = list(results[0]["gaps"]["stratum_max_sec"].keys())
    best_sec = {s: max(r["gaps"]["stratum_max_sec"][s] for r in results) for s in strata_keys}
    best_head = {s: max(r["gaps"]["stratum_max_head"][s] for r in results) for s in strata_keys}
    mcb_thr = results[0]["gaps"]["mcb_weak_threshold"]
    indian_max = max(best_sec["rbi_master"], best_sec["rbi_circulars"], best_sec["mcb_internal"], best_sec["fiuind_statutory"])
    intl_max = best_sec["intl_supervision"]

    w_docs = list(dict.fromkeys(d for r in results for d in r["gaps"]["withdrawn_no_successor_docs"]))[:4]
    coex = []
    for r in results:
        for pair in r["gaps"]["coexisting_editions"]:
            if pair not in coex:
                coex.append(pair)
    sib_alerts = []
    seen_sib_doc = set()
    for r in results:
        for al in r["gaps"]["entity_sibling_alerts"]:
            if al["doc_idx"] not in seen_sib_doc:
                seen_sib_doc.add(al["doc_idx"])
                sib_alerts.append(al)

    fused = {
        "regions": ranked,
        "gaps": {
            "weak_overall_match": indian_max < 0.72 and intl_max < 0.74,
            "weak_mcb_internal_match": best_sec["mcb_internal"] < mcb_thr and best_head["mcb_internal"] < 0.68,
            "intl_stronger_than_indian": intl_max > indian_max + 0.025,
            "withdrawn_no_successor_docs": w_docs,
            "entity_sibling_alerts": sib_alerts[:3],
            "coexisting_editions": coex[:3],
            "stratum_max_sec": best_sec,
            "stratum_max_head": best_head,
            "mcb_weak_threshold": mcb_thr,
        },
        "latent_ms": sum(r["latent_ms"] for r in results),
    }
    q_header = " | ".join(f"Q{i}: {q}" for i, q in enumerate(queries, 1))
    return render_orientation_map(q_header, fused, custody, concise=concise)
