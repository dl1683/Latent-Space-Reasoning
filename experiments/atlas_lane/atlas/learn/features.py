"""Zero-raw-text-read feature extraction for Atlas Map Improvement (A/atlas/learn/).

All region features, candidate corpus terms, envelope IDF statistics, and corpus-grounded
latent term prototypes are computed strictly from persisted Atlas tensors (`LatentHierarchy`)
and sanitized `DocumentEnvelope` metadata. Zero raw document bytes are ever read.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from ..core import Atlas, MultiOrientationMap, OrientationMap
from ..encoders import l2_normalize_np
from ..envelopes import clean_whitespace, is_garbled_title, sanitize_display_title
from ..safety import allowed_title

_AUTHORITY_QUERY_RE = re.compile(
    r"\b(?:authority|operative|in\s+force|still\s+in\s+force|valid|validity|"
    r"withdraw\w*|supersed\w*|obsolet\w*|repeal\w*|revok\w*|latest|current|amended|rfc)\b",
    re.I,
)
_NON_ACTIVE_STATUS_RE = re.compile(
    r"\b(?:withdrawn|superseded|rescinded|repealed|revoked|obsoleted|likely_superseded)\b",
    re.I,
)
_YEAR_RE = re.compile(r"\b(19\d{2}|20[0-3]\d)\b")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9./_-]{1,}")

_CODE_TERM_RE = re.compile(
    r"\b(?:RFC\s*\d{3,5}|(?:RBI|SEBI|MCB|INC|NPCI|IRDAI|FIU|DBR|DOR|DBOD)[-/][A-Za-z0-9./-]{2,}|"
    r"Rule\s+\d+[A-Za-z]?|Form\s+[A-Z0-9-]{2,}|Section\s+\d+(?:\.\d+)*|"
    r"Para(?:graph)?\s+\d+(?:\([a-z0-9]+\))?|"
    r"(?:int|rbi|fiuind|eba|occ|bis|fatf)-[a-z0-9-]+)\b",
    re.I,
)
_ACRONYM_RE = re.compile(
    r"\b(?:KYC|AML|CDD|OVD|RTGS|NEFT|UPI|IMPS|STR|CTR|PMLA|CKYCR|NRI|NRE|NRO|"
    r"UCB|NBFC|SOP|VDA|PAN|BSBDA|HTTP|POST|URI|COA|PSO|PSS|NACH|ROC|HUF|MSME|ECS|ATM)\b"
)
_HEX_RE = re.compile(r"[0-9a-f]{10,}", re.I)

_TERM_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "by", "at", "from", "with", "is", "are",
    "was", "were", "be", "been", "being", "and", "or", "not", "no", "as", "it", "its", "this",
    "that", "these", "those", "how", "do", "does", "did", "can", "could", "should", "would",
    "what", "which", "who", "where", "when", "why", "if", "then", "than", "about", "into",
    "over", "under", "per", "via", "all", "any", "new", "old", "non", "may", "must", "shall",
    "document", "untitled", "untitled document", "diary entry", "personal log", "reference passage",
    "source file", "markdown doc", "python module", "text file", "mixed", "unspecified",
    "active", "recorded", "present at pin", "regulatory document", "encyclopedia", "session",
    "guidelines", "circular", "notification", "direction", "master", "bank", "india", "scheme",
    "account", "customer", "case", "study", "process", "holding", "where", "clarification",
    "updated", "update", "dated", "issue", "issued", "section", "chapter", "part", "general",
}

_GENERIC_EXACT_TERMS = {
    "document", "untitled document", "diary entry", "personal log", "reference passage",
    "source file", "markdown doc", "python module", "text file", "mixed", "unspecified",
    "active", "recorded", "present at pin", "regulatory document", "encyclopedia",
    "master circular", "master direction", "bank sop", "bank kb entry", "bank training case",
    "bank addendum", "rbi notification", "rbi direction", "rfc section",
}

_NORMATIVE_TYPES = (
    "sop", "direction", "notification", "policy", "circular", "rfc", "addendum", "kb", "regulation",
)
_SECONDARY_TYPES = ("training case", "bulletin", "press", "fixture notice", "report")
_PERSONAL_OR_REF_TYPES = ("diary entry", "reference passage", "python", "markdown", "source file")

REGION_FEATURE_NAMES: tuple[str, ...] = (
    # Latent similarity & geometry (within-task standardized + raw)
    "base_score_z",
    "max_unit_cos",
    "max_unit_cos_z",
    "top5_mean_cos",
    "top5_mean_cos_z",
    "centroid_cos",
    "centroid_cos_z",
    "coarse_cos",
    "coarse_cos_z",
    "wsp_proj_cos",
    "wsp_proj_cos_z",
    "wsp_proj_delta",
    "contrastive_res_cos",
    "contrastive_res_z",
    "phrasing_hit_frac",
    "base_rank_rr",
    "cohesion",
    "dispersion",
    "novelty_vs_corpus",
    "z_score_vs_bg",
    # Envelope status & authority
    "frac_active",
    "frac_non_active",
    "has_authority_witness",
    "has_status_contrast",
    "query_asks_authority",
    "authority_x_witness",
    "authority_x_non_active",
    # Recency / temporal
    "has_date",
    "max_year_rel",
    "query_year_match",
    # Counts / scale
    "log_matched_units",
    "log_matched_docs",
    "log_region_docs",
    "matched_doc_frac",
    # Document family / structure (corpus-agnostic)
    "type_entropy",
    "dominant_type_frac",
    "is_normative_or_sop",
    "is_secondary_or_case",
    "is_personal_or_ref",
)

TERM_FEATURE_NAMES: tuple[str, ...] = (
    "env_idf",
    "env_idf_z",
    "region_score_tf",
    "region_score_tf_z",
    "top_rep_score",
    "top_rep_score_z",
    "phrasing_coverage",
    "term_latent_cos",
    "term_latent_cos_z",
    "term_wsp_cos",
    "term_wsp_cos_z",
    "term_latent_cohesion",
    "in_authority_witness",
    "in_non_active_doc",
    "is_ref_no",
    "is_code_token",
    "is_acronym",
    "is_title_phrase",
    "is_title_word",
    "is_doc_id",
    "is_issuer_or_type",
    "query_lexical_novelty",
    "query_token_overlap",
    "term_len_norm",
    "term_word_count_norm",
)


def _zscore(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.size <= 1:
        return np.zeros_like(a)
    sd = float(np.std(a))
    if sd <= 1e-8:
        return np.zeros_like(a)
    return (a - float(np.mean(a))) / sd


def normalize_term_key(raw: str) -> str:
    return clean_whitespace(raw.strip(" \t\r\n.,;:()[]\"'"), 72).casefold()


def tokenize_alnum(text: str) -> set[str]:
    return {m.group(0).casefold() for m in _WORD_RE.finditer(text or "") if len(m.group(0)) >= 2}


def _extract_envelope_terms_from_record(
    *,
    title: str,
    doc_id: str = "",
    ref_no: str = "",
    doc_type: str = "",
    issuer: str = "",
) -> list[tuple[str, str]]:
    """Extract typed candidate terms from ONE sanitized document envelope (0 raw body reads)."""
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def push(raw: str, kind: str) -> None:
        term = clean_whitespace(raw.strip(" \t\r\n.,;:()[]\"'"), 64)
        if not term or len(term) < 2:
            return
        low = term.casefold()
        if low in _GENERIC_EXACT_TERMS or is_garbled_title(term):
            return
        if _HEX_RE.search(term) and kind not in {"ref_no"}:
            return
        if not allowed_title(term):
            return
        key = (low, kind)
        if key not in seen:
            seen.add(key)
            out.append((term, kind))

    if ref_no:
        push(ref_no, "ref_no")

    clean_t = sanitize_display_title(title, doc_type=doc_type, ref_no=ref_no) if title else ""
    if clean_t:
        for m in _CODE_TERM_RE.finditer(clean_t):
            push(m.group(0), "code_token")
        for m in _ACRONYM_RE.finditer(clean_t):
            push(m.group(0), "acronym")

        if not clean_t.casefold().startswith("session "):
            # Crisp head phrase before ':' or '—'
            for seg in re.split(r"\s+[—–-]\s+|:\s+", clean_t)[:3]:
                seg_clean = clean_whitespace(seg, 56)
                words = [w for w in re.findall(r"[A-Za-z0-9./-]+", seg_clean) if len(w) >= 2]
                content_words = [w for w in words if w.casefold() not in _TERM_STOPWORDS]
                if 2 <= len(words) <= 6 and len(content_words) >= 1:
                    push(seg_clean, "title_phrase")

            # Meaningful domain bigrams (two non-numeric content words >=3 chars) and hyphenated/technical tokens.
            # Deliberately excludes raw single title words ('Sara', '4.4', 'RFC') so candidate terms are crisp search phrases.
            toks = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9./-]{1,}", clean_t) if not _HEX_RE.search(w)]
            for w in toks:
                lw = w.casefold()
                if (
                    len(w) >= 4
                    and lw not in _TERM_STOPWORDS
                    and not w.isdigit()
                    and ("-" in w and any(c.isalpha() for c in w))
                ):
                    push(w, "title_word")
            for i in range(len(toks) - 1):
                w1, w2 = toks[i], toks[i + 1]
                if (
                    len(w1) >= 3
                    and len(w2) >= 3
                    and any(c.isalpha() for c in w1)
                    and any(c.isalpha() for c in w2)
                    and w1.casefold() not in _TERM_STOPWORDS
                    and w2.casefold() not in _TERM_STOPWORDS
                    and not (w1.isdigit() or w2.isdigit())
                ):
                    push(f"{w1} {w2}", "title_phrase")

    if doc_id:
        did = doc_id.strip()
        if re.match(r"^(?:int|rbi|fiuind|rfc|old-rule|new-rule|supersession|inc-)", did, re.I):
            if not _HEX_RE.search(did):
                push(did, "doc_id")
        elif "/" in did and not _HEX_RE.search(did):
            # Codebase path stem / module name
            stem = did.rsplit("/", 1)[-1].rsplit(".", 1)[0]
            if len(stem) >= 3 and stem.casefold() not in _TERM_STOPWORDS:
                push(stem, "doc_id")

    if issuer:
        push(issuer, "issuer_or_type")
    if doc_type:
        push(doc_type, "issuer_or_type")

    return out


class EnvelopeVocabIndex:
    """Strictly envelope-only + latent doc-vector index for a persisted Atlas.

    Computes corpus-wide envelope document frequency (IDF) and corpus-grounded
    latent prototype vectors v_lat(term) = norm(sum_{d: term in env(d)} z_d) with
    ZERO raw document text reads and ZERO neural forward passes.
    """

    def __init__(self, atlas: Atlas) -> None:
        self.corpus_id = atlas.corpus_id
        self.pin = atlas.pin
        self.dim = atlas.dim
        self.n_active_docs = int(atlas.hierarchy.doc_active.sum())
        self.df: Counter[str] = Counter()
        self.postings: dict[str, list[int]] = defaultdict(list)
        self._doc_vecs = atlas.hierarchy.doc_vecs  # (D, d) float16
        self._proto_cache: dict[str, tuple[np.ndarray, float]] = {}

        for env in atlas.envelopes:
            if not atlas.hierarchy.doc_active[env.doc_idx]:
                continue
            terms = _extract_envelope_terms_from_record(
                title=env.title,
                doc_id=env.doc_id,
                ref_no=env.ref_no,
                doc_type=env.doc_type,
                issuer=env.issuer,
            )
            seen_doc: set[str] = set()
            for term, _kind in terms:
                key = normalize_term_key(term)
                if key and key not in seen_doc:
                    seen_doc.add(key)
                    self.df[key] += 1
                    if len(self.postings[key]) < 256:
                        self.postings[key].append(env.doc_idx)

    def idf(self, term: str) -> float:
        key = normalize_term_key(term)
        df = self.df.get(key, 0)
        return math.log((self.n_active_docs + 1.0) / (df + 1.0)) + 1.0

    def latent_prototype(self, term: str) -> tuple[np.ndarray | None, float]:
        """Return (unit prototype vector in R^d, cohesion in [0,1]) from active doc_vecs."""
        key = normalize_term_key(term)
        cached = self._proto_cache.get(key)
        if cached is not None:
            return cached
        dids = self.postings.get(key)
        if not dids:
            return None, 0.0
        vecs = self._doc_vecs[np.asarray(dids, dtype=np.int32)].astype(np.float32)
        s = vecs.sum(axis=0)
        norm = float(np.linalg.norm(s))
        if norm <= 1e-8:
            return None, 0.0
        proto = (s / norm).astype(np.float32)
        cohesion = float(min(1.0, norm / len(dids)))
        self._proto_cache[key] = (proto, cohesion)
        return proto, cohesion


_VOCAB_CACHE: dict[tuple[str, str], EnvelopeVocabIndex] = {}


def get_envelope_vocab_index(atlas: Atlas) -> EnvelopeVocabIndex:
    key = (str(atlas.atlas_dir), atlas.pin)
    idx = _VOCAB_CACHE.get(key)
    if idx is None:
        idx = EnvelopeVocabIndex(atlas)
        _VOCAB_CACHE[key] = idx
    return idx


def _parse_year(date_str: str) -> int | None:
    if not date_str:
        return None
    m = _YEAR_RE.search(str(date_str))
    return int(m.group(1)) if m else None


def _shannon_entropy(counts: Mapping[str, int]) -> tuple[float, float]:
    vals = [int(v) for v in counts.values() if int(v) > 0]
    total = sum(vals)
    if total <= 0:
        return 0.0, 0.0
    dom = max(vals) / total
    if len(vals) <= 1:
        return 0.0, dom
    ent = -sum((v / total) * math.log(v / total) for v in vals)
    return float(ent / math.log(len(vals))), float(dom)


def _contrastive_residual_cos(
    q_vec: np.ndarray,
    centroid: np.ndarray,
    rep_vec: np.ndarray | None,
    lam: float = 0.15,
) -> float:
    """Exact within-region centered contrastive cosine cos(q - mu_r, z - mu_r)."""
    if rep_vec is None:
        return 0.0
    q_res = q_vec - centroid
    z_res = rep_vec - centroid
    denom = math.sqrt(float(np.dot(q_res, q_res)) + lam * lam) * math.sqrt(
        float(np.dot(z_res, z_res)) + lam * lam
    )
    if denom <= 1e-8:
        return 0.0
    return float(np.clip(float(np.dot(q_res, z_res)) / denom, -1.0, 1.0))


def extract_region_features(
    atlas: Atlas,
    consensus_regions: Sequence[Mapping[str, Any]],
    *,
    query_text: str,
    q_vec: np.ndarray,
    n_phrasings: int = 1,
    wsp_proj_vec: np.ndarray | None = None,
) -> tuple[np.ndarray, list[int], np.ndarray]:
    """Build strictly latent + envelope feature matrix (N_reg, F) for candidate regions.

    Returns (X_features [float64], fine_region_int_ids, centroids [float32]).
    Reads ZERO raw document bytes.
    """
    n = len(consensus_regions)
    f_dim = len(REGION_FEATURE_NAMES)
    if n == 0:
        return (
            np.zeros((0, f_dim), dtype=np.float64),
            [],
            np.zeros((0, atlas.dim), dtype=np.float32),
        )

    h = atlas.hierarchy
    q_u = l2_normalize_np(np.asarray(q_vec, dtype=np.float32))
    q_proj = (
        l2_normalize_np(np.asarray(wsp_proj_vec, dtype=np.float32))
        if wsp_proj_vec is not None
        else q_u
    )

    q_asks_auth = 1.0 if _AUTHORITY_QUERY_RE.search(query_text or "") else 0.0
    queried_years = {int(y) for y in _YEAR_RE.findall(query_text or "")}

    r_int_ids: list[int] = []
    centroids = np.zeros((n, atlas.dim), dtype=np.float32)

    base_scores = np.zeros(n, dtype=np.float64)
    max_u_arr = np.zeros(n, dtype=np.float64)
    top5_arr = np.zeros(n, dtype=np.float64)
    cent_arr = np.zeros(n, dtype=np.float64)
    coarse_arr = np.zeros(n, dtype=np.float64)
    proj_arr = np.zeros(n, dtype=np.float64)
    contrast_arr = np.zeros(n, dtype=np.float64)

    max_years: list[int | None] = []
    min_years: list[int | None] = []
    raw_rows: list[dict[str, float]] = []

    for i, reg in enumerate(consensus_regions):
        rid_str = str(reg.get("region_id") or "")
        m_id = re.fullmatch(r"R(\d+)", rid_str)
        r_idx = int(m_id.group(1)) if m_id else -1
        r_int_ids.append(r_idx)

        desc = reg.get("descriptors") or {}
        counts = reg.get("counts") or {}
        statuses = reg.get("statuses") or {}
        types = reg.get("types") or {}
        date_range = reg.get("date_range") or {}

        if 0 <= r_idx < h.k_fine:
            c_vec = h.fine_centroids[r_idx].astype(np.float32)
            centroids[i] = c_vec
            c_cos = float(np.dot(c_vec, q_u))
            p_cos = float(np.dot(c_vec, q_proj))
            cid = int(h.fine_to_coarse[r_idx])
            co_cos = float(np.dot(h.coarse_centroids[cid], q_u)) if 0 <= cid < h.k_coarse else float(desc.get("coarse_cos", c_cos))
            cohesion = float(h.fine_cohesion[r_idx])
            dispersion = float(h.fine_dispersion[r_idx])
            novelty = float(h.fine_novelty[r_idx])
            region_docs_n = max(int(counts.get("region_docs", 0)), len(atlas._region_primary_docs[r_idx]), 1)
        else:
            c_vec = np.zeros(atlas.dim, dtype=np.float32)
            c_cos = float(desc.get("centroid_cos", 0.0))
            p_cos = c_cos
            co_cos = float(desc.get("coarse_cos", c_cos))
            cohesion = float(desc.get("cohesion", 0.0))
            dispersion = float(desc.get("dispersion", 1.0))
            novelty = float(desc.get("novelty_vs_corpus", 0.0))
            region_docs_n = max(int(counts.get("region_docs", 1)), 1)

        # Within-region contrastive residual using top representative's doc_vec (strictly latent, 0 text reads).
        rep_vec: np.ndarray | None = None
        reps = reg.get("representatives") or []
        if reps:
            top_did = str(reps[0].get("doc_id") or "")
            env_top = atlas.env_by_doc_id.get(top_did)
            if env_top is not None:
                rep_vec = h.doc_vecs[env_top.doc_idx].astype(np.float32)
        c_res = _contrastive_residual_cos(q_u, c_vec, rep_vec)

        base_sc = float(reg.get("best_score", reg.get("score", c_cos)))
        max_u = float(desc.get("max_unit_cos", base_sc))
        top5 = float(desc.get("top5_mean_cos", max_u))
        bg_mean = float(h.calibration.get("bg_mean", 0.35))
        bg_std = max(float(h.calibration.get("bg_std", 0.10)), 1e-4)
        z_bg = float(desc.get("z_score_vs_bg", (max_u - bg_mean) / bg_std))

        base_scores[i] = base_sc
        max_u_arr[i] = max_u
        top5_arr[i] = top5
        cent_arr[i] = c_cos
        coarse_arr[i] = co_cos
        proj_arr[i] = p_cos
        contrast_arr[i] = c_res

        # Envelope status breakdown
        st_total = sum(int(v) for v in statuses.values())
        st_non_active = sum(int(v) for k, v in statuses.items() if _NON_ACTIVE_STATUS_RE.search(str(k)))
        st_active = sum(
            int(v)
            for k, v in statuses.items()
            if str(k).casefold() in {"active", "recorded", "present at pin"}
        )
        frac_active = st_active / max(1, st_total)
        frac_non_active = st_non_active / max(1, st_total)
        has_aw = 1.0 if (reg.get("authority_witnesses") or []) else 0.0
        has_sc = 1.0 if ((reg.get("status_contrasts") or []) or (st_active > 0 and st_non_active > 0)) else 0.0

        # Temporal coverage
        y_min = _parse_year(str(date_range.get("min") or ""))
        y_max = _parse_year(str(date_range.get("max") or ""))
        min_years.append(y_min)
        max_years.append(y_max)
        q_yr_match = 0.0
        if queried_years and y_min is not None and y_max is not None:
            if any(y_min <= y <= y_max for y in queried_years):
                q_yr_match = 1.0

        # Family / type structural features
        t_ent, dom_frac = _shannon_entropy(types)
        t_total = sum(int(v) for v in types.values())
        norm_cnt = sum(int(v) for k, v in types.items() if any(tok in str(k).casefold() for tok in _NORMATIVE_TYPES))
        sec_cnt = sum(int(v) for k, v in types.items() if any(tok in str(k).casefold() for tok in _SECONDARY_TYPES))
        pers_cnt = sum(int(v) for k, v in types.items() if any(tok in str(k).casefold() for tok in _PERSONAL_OR_REF_TYPES))

        m_units = max(0, int(counts.get("matched_units", 0)))
        m_docs = max(0, int(counts.get("matched_docs", 0)))
        p_hits = max(0, int(reg.get("phrasing_hits", 1)))

        raw_rows.append(
            {
                "phrasing_hit_frac": float(p_hits) / max(1, int(n_phrasings)),
                "base_rank_rr": 1.0 / (1.0 + i),
                "cohesion": cohesion,
                "dispersion": dispersion,
                "novelty_vs_corpus": novelty,
                "z_score_vs_bg": float(np.clip(z_bg, -5.0, 10.0)) / 5.0,
                "frac_active": frac_active,
                "frac_non_active": frac_non_active,
                "has_authority_witness": has_aw,
                "has_status_contrast": has_sc,
                "query_asks_authority": q_asks_auth,
                "authority_x_witness": q_asks_auth * has_aw,
                "authority_x_non_active": q_asks_auth * frac_non_active,
                "has_date": 1.0 if y_max is not None else 0.0,
                "query_year_match": q_yr_match,
                "log_matched_units": math.log1p(m_units) / 5.0,
                "log_matched_docs": math.log1p(m_docs) / 5.0,
                "log_region_docs": math.log1p(region_docs_n) / 8.0,
                "matched_doc_frac": min(1.0, m_docs / max(1, region_docs_n)),
                "type_entropy": t_ent,
                "dominant_type_frac": dom_frac,
                "is_normative_or_sop": norm_cnt / max(1, t_total),
                "is_secondary_or_case": sec_cnt / max(1, t_total),
                "is_personal_or_ref": pers_cnt / max(1, t_total),
            }
        )

    valid_years = [y for y in max_years if y is not None]
    y_lo = min(valid_years) if valid_years else 0
    y_hi = max(valid_years) if valid_years else 0

    base_z = _zscore(base_scores)
    max_u_z = _zscore(max_u_arr)
    top5_z = _zscore(top5_arr)
    cent_z = _zscore(cent_arr)
    coarse_z = _zscore(coarse_arr)
    proj_z = _zscore(proj_arr)
    contrast_z = _zscore(contrast_arr)

    X = np.zeros((n, f_dim), dtype=np.float64)
    for i in range(n):
        yr = max_years[i]
        yr_rel = float(yr - y_lo) / max(1.0, float(y_hi - y_lo)) if (yr is not None and y_hi > y_lo) else 0.0
        row = raw_rows[i]
        vals = (
            base_z[i],
            max_u_arr[i],
            max_u_z[i],
            top5_arr[i],
            top5_z[i],
            cent_arr[i],
            cent_z[i],
            coarse_arr[i],
            coarse_z[i],
            proj_arr[i],
            proj_z[i],
            proj_arr[i] - cent_arr[i],
            contrast_arr[i],
            contrast_z[i],
            row["phrasing_hit_frac"],
            row["base_rank_rr"],
            row["cohesion"],
            row["dispersion"],
            row["novelty_vs_corpus"],
            row["z_score_vs_bg"],
            row["frac_active"],
            row["frac_non_active"],
            row["has_authority_witness"],
            row["has_status_contrast"],
            row["query_asks_authority"],
            row["authority_x_witness"],
            row["authority_x_non_active"],
            row["has_date"],
            yr_rel,
            row["query_year_match"],
            row["log_matched_units"],
            row["log_matched_docs"],
            row["log_region_docs"],
            row["matched_doc_frac"],
            row["type_entropy"],
            row["dominant_type_frac"],
            row["is_normative_or_sop"],
            row["is_secondary_or_case"],
            row["is_personal_or_ref"],
        )
        X[i] = vals

    return X, r_int_ids, centroids


def heuristic_baseline_term_scores(
    coarse_overview: Sequence[Mapping[str, Any]],
    regions: Sequence[Mapping[str, Any]],
    absence_summary: Mapping[str, Any],
) -> dict[str, float]:
    """Replicate A/atlas/interpret/records.py::_extract_corpus_terms exact heuristic weighting."""
    scored: Counter[str] = Counter()

    def add(raw: str, w: int) -> None:
        key = normalize_term_key(raw)
        if not key or len(key) < 2 or key in _GENERIC_EXACT_TERMS or is_garbled_title(raw):
            return
        if not allowed_title(raw):
            return
        scored[key] += w

    for co in coarse_overview:
        for issuer, cnt in list((co.get("issuers") or {}).items())[:3]:
            add(str(issuer), 3 + min(3, int(cnt)))
        for fam, cnt in list((co.get("types") or co.get("families") or {}).items())[:3]:
            add(str(fam), 2 + min(2, int(cnt)))
    for reg in regions:
        for tname in list((reg.get("types") or {}).keys())[:3]:
            add(str(tname), 2)
        members = reg.get("representatives") or reg.get("members") or ()
        for member in members:
            ref_no = str(member.get("ref_no") or "").strip()
            if ref_no:
                add(ref_no, 8)
            title = str(member.get("title") or "").strip()
            if title:
                for m in _CODE_TERM_RE.finditer(title):
                    add(m.group(0), 7)
                for m in _ACRONYM_RE.finditer(title):
                    add(m.group(0), 5)
                if not title.casefold().startswith("session "):
                    head = clean_whitespace(title.split(" — ")[0].split(":")[0], 56)
                    if 2 <= len(head.split()) <= 6:
                        add(head, 4)
            did = str(member.get("doc_id") or "").strip()
            if did and re.match(r"^(?:int|rbi|fiuind|rfc|old-rule|new-rule|supersession)", did, re.I):
                if not _HEX_RE.search(did):
                    add(did, 5)
        for aw in reg.get("authority_witnesses") or ():
            add(str(aw.get("doc_id") or ""), 6)
            for m in _CODE_TERM_RE.finditer(str(aw.get("title") or "")):
                add(m.group(0), 6)
    for aw in absence_summary.get("authority_witnesses") or ():
        add(str(aw.get("doc_id") or ""), 6)
    for wd in absence_summary.get("withdrawn_nearby") or ():
        add(str(wd.get("doc_id") or ""), 6)
    return {k: float(v) for k, v in scored.items()}


def extract_candidate_terms(
    atlas: Atlas,
    regions: Sequence[Mapping[str, Any]],
    coarse_overview: Sequence[Mapping[str, Any]],
    absence_summary: Mapping[str, Any],
    *,
    query_text: str,
    q_vec: np.ndarray,
    n_phrasings: int = 1,
    region_weights: Sequence[float] | None = None,
    wsp_proj_vec: np.ndarray | None = None,
    max_candidates: int = 64,
) -> tuple[list[str], np.ndarray, np.ndarray, dict[str, float]]:
    """Extract candidate corpus-native terms strictly from surfaced Atlas envelopes (0 raw text reads).

    Returns:
      terms: list of clean display terms (length M)
      X_terms: (M, F_term) float64 feature matrix
      proto_vecs: (M, dim) float32 corpus-grounded latent prototype vectors (zeros if missing)
      heuristic_scores: dict mapping normalized term key -> records.py baseline score
    """
    vocab = get_envelope_vocab_index(atlas)
    q_u = l2_normalize_np(np.asarray(q_vec, dtype=np.float32))
    q_proj = (
        l2_normalize_np(np.asarray(wsp_proj_vec, dtype=np.float32))
        if wsp_proj_vec is not None
        else q_u
    )
    q_toks = tokenize_alnum(query_text)

    # Aggregate statistics per unique normalized candidate term across surfaced regions.
    info: dict[str, dict[str, Any]] = {}

    def register(
        term: str,
        kind: str,
        *,
        reg_weight: float = 0.0,
        rep_score: float = 0.0,
        phrasing_indices: Sequence[int] = (),
        in_aw: bool = False,
        in_non_active: bool = False,
    ) -> None:
        key = normalize_term_key(term)
        if not key or len(key) < 2 or key in _GENERIC_EXACT_TERMS:
            return
        rec = info.get(key)
        if rec is None:
            rec = {
                "display": term,
                "kinds": set(),
                "reg_score_tf": 0.0,
                "top_rep_score": 0.0,
                "phrasings": set(),
                "in_aw": False,
                "in_non_active": False,
            }
            info[key] = rec
        rec["kinds"].add(kind)
        rec["reg_score_tf"] += max(0.0, float(reg_weight))
        if rep_score > rec["top_rep_score"]:
            rec["top_rep_score"] = float(rep_score)
        for p in phrasing_indices:
            rec["phrasings"].add(int(p))
        if in_aw:
            rec["in_aw"] = True
        if in_non_active:
            rec["in_non_active"] = True

    if region_weights is None:
        # Rank-decayed positive weights from region ordering.
        reg_w_list = [1.0 / math.sqrt(i + 1.0) for i in range(len(regions))]
    else:
        rw = np.asarray(region_weights, dtype=np.float64)
        rw_shift = rw - float(np.min(rw)) if rw.size else rw
        rw_norm = rw_shift / max(1e-6, float(np.max(rw_shift))) if rw.size else rw
        reg_w_list = [0.25 + 0.75 * float(v) for v in rw_norm]

    for idx_r, reg in enumerate(regions):
        w_r = reg_w_list[idx_r] if idx_r < len(reg_w_list) else 0.25
        p_idxs = reg.get("phrasing_indices") or [0]
        members = reg.get("representatives") or reg.get("members") or ()
        for mem in members:
            sc = float(mem.get("unit_score", reg.get("score", 0.0)))
            st = str(mem.get("status") or "")
            non_act = bool(_NON_ACTIVE_STATUS_RE.search(st))
            for term, kind in _extract_envelope_terms_from_record(
                title=str(mem.get("title") or ""),
                doc_id=str(mem.get("doc_id") or ""),
                ref_no=str(mem.get("ref_no") or ""),
                doc_type=str(mem.get("type") or ""),
                issuer="",
            ):
                register(
                    term,
                    kind,
                    reg_weight=w_r,
                    rep_score=sc,
                    phrasing_indices=p_idxs,
                    in_non_active=non_act,
                )
        for aw in reg.get("authority_witnesses") or ():
            for term, kind in _extract_envelope_terms_from_record(
                title=str(aw.get("title") or ""),
                doc_id=str(aw.get("doc_id") or ""),
                doc_type=str(aw.get("doc_type") or aw.get("type") or ""),
            ):
                register(term, kind, reg_weight=w_r, rep_score=float(reg.get("score", 0.5)), phrasing_indices=p_idxs, in_aw=True)

    for co in coarse_overview[:3]:
        for iss in list((co.get("issuers") or {}).keys())[:3]:
            register(str(iss), "issuer_or_type", reg_weight=0.3)
        for fam in list((co.get("types") or co.get("families") or {}).keys())[:3]:
            register(str(fam), "issuer_or_type", reg_weight=0.2)

    for aw in absence_summary.get("authority_witnesses") or ():
        for term, kind in _extract_envelope_terms_from_record(
            title=str(aw.get("title") or ""),
            doc_id=str(aw.get("doc_id") or ""),
        ):
            register(term, kind, reg_weight=0.8, in_aw=True)
    for wd in absence_summary.get("withdrawn_nearby") or ():
        did = str(wd.get("doc_id") or "")
        if did:
            register(did, "doc_id", reg_weight=0.8, in_aw=True, in_non_active=True)

    heur = heuristic_baseline_term_scores(coarse_overview, regions, absence_summary)

    # Cap deterministically to max_candidates keeping highest region_score_tf * idf + all heuristic top terms.
    all_keys = sorted(
        info.keys(),
        key=lambda k: (
            -(heur.get(k, 0.0) > 0),
            -(info[k]["reg_score_tf"] * vocab.idf(k)),
            k,
        ),
    )[:max_candidates]

    m = len(all_keys)
    f_dim = len(TERM_FEATURE_NAMES)
    if m == 0:
        return [], np.zeros((0, f_dim), dtype=np.float64), np.zeros((0, atlas.dim), dtype=np.float32), heur

    terms_out = [info[k]["display"] for k in all_keys]
    proto_vecs = np.zeros((m, atlas.dim), dtype=np.float32)

    idf_arr = np.zeros(m, dtype=np.float64)
    tf_arr = np.zeros(m, dtype=np.float64)
    rep_arr = np.zeros(m, dtype=np.float64)
    lat_cos_arr = np.zeros(m, dtype=np.float64)
    wsp_cos_arr = np.zeros(m, dtype=np.float64)
    coh_arr = np.zeros(m, dtype=np.float64)

    for i, k in enumerate(all_keys):
        rec = info[k]
        idf_arr[i] = vocab.idf(k)
        tf_arr[i] = math.log1p(rec["reg_score_tf"])
        rep_arr[i] = rec["top_rep_score"]
        proto, coh = vocab.latent_prototype(k)
        if proto is not None:
            proto_vecs[i] = proto
            lat_cos_arr[i] = float(np.dot(proto, q_u))
            wsp_cos_arr[i] = float(np.dot(proto, q_proj))
            coh_arr[i] = coh

    idf_z = _zscore(idf_arr)
    tf_z = _zscore(tf_arr)
    rep_z = _zscore(rep_arr)
    lat_z = _zscore(lat_cos_arr)
    wsp_z = _zscore(wsp_cos_arr)

    X = np.zeros((m, f_dim), dtype=np.float64)
    for i, k in enumerate(all_keys):
        rec = info[k]
        kinds = rec["kinds"]
        t_toks = tokenize_alnum(rec["display"])
        overlap = len(t_toks & q_toks) / max(1, len(t_toks))
        novelty = 1.0 - overlap
        n_words = len(rec["display"].split())
        X[i] = (
            idf_arr[i] / 10.0,
            idf_z[i],
            tf_arr[i],
            tf_z[i],
            rep_arr[i],
            rep_z[i],
            len(rec["phrasings"]) / max(1, int(n_phrasings)),
            lat_cos_arr[i],
            lat_z[i],
            wsp_cos_arr[i],
            wsp_z[i],
            coh_arr[i],
            1.0 if rec["in_aw"] else 0.0,
            1.0 if rec["in_non_active"] else 0.0,
            1.0 if "ref_no" in kinds else 0.0,
            1.0 if "code_token" in kinds else 0.0,
            1.0 if "acronym" in kinds else 0.0,
            1.0 if "title_phrase" in kinds else 0.0,
            1.0 if "title_word" in kinds else 0.0,
            1.0 if "doc_id" in kinds else 0.0,
            1.0 if "issuer_or_type" in kinds else 0.0,
            novelty,
            overlap,
            min(1.0, len(rec["display"]) / 48.0),
            min(1.0, n_words / 5.0),
        )

    return terms_out, X, proto_vecs, heur
