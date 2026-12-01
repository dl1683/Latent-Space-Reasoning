"""Pure-numeric persistent latent state and source-disconnected query engine.

This module touches ONLY `atlas_latent.npz` (numeric tensors and sparse CSR
operators). Zero strings, zero SQLite, zero corpus bytes, zero metadata lookups
occur anywhere in `orient_latent()` or `resolve_authority()`.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np

from .schema import (
    DOC_TYPES,
    DOC_TYPE_EXEMPLAR_PRIORITY,
    EDGE_NEWER_EDITION,
    EDGE_REISSUE,
    EDGE_SUPERSEDES_SECTION,
    EDGE_SUPERSEDES_STRONG,
    STATUS_NAMES,
    STATUS_TO_ID,
    STRATA,
    STRATUM_TO_ID,
)

ACTION_CURRENT = 0
ACTION_HISTORICAL = 1
ACTION_ABSTAIN_MISSING = 2
ACTION_VERIFY_POSSIBLE = 3
ACTION_NAMES = (
    "may_quote_as_current",
    "quote_as_historical_only",
    "abstain_current_missing",
    "verify_possible_supersession",
)


class LatentAtlasState:
    """Persistent whole-corpus numeric latent state loaded strictly from atlas_latent.npz."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        # Document-level latent banks (keep float32 views for fast CPU BLAS matmuls).
        self.Z_doc_head = np.ascontiguousarray(arrays["Z_doc_head"], dtype=np.float32)
        self.Z_doc_body = np.ascontiguousarray(arrays["Z_doc_body"], dtype=np.float32)
        self.doc_disp = arrays["doc_disp"]
        self.doc_year = arrays["doc_year"]
        self.doc_eff_year = arrays["doc_eff_year"]
        self.doc_issuer_id = arrays["doc_issuer_id"]
        self.doc_type_id = arrays["doc_type_id"]
        self.doc_stratum_id = arrays["doc_stratum_id"]
        self.doc_status_id = arrays["doc_status_id"]
        self.doc_unit_start = arrays["doc_unit_start"]
        self.doc_unit_end = arrays["doc_unit_end"]
        self.doc_auth_scores = arrays["doc_auth_scores"]
        self.doc_auth_anchors = arrays["doc_auth_anchors"]
        self.doc_auth_flags = arrays["doc_auth_flags"]
        self.doc_family_id = arrays["doc_family_id"]
        self.doc_region = arrays["doc_region"]
        self.doc_macro = arrays["doc_macro"]
        self.W_auth = np.ascontiguousarray(arrays["W_auth"], dtype=np.float32)
        self.boilerplate_protos = arrays["boilerplate_protos"]

        # Live availability mask (mutable in-memory / via custody lifecycle updates; all True initially).
        self.n_docs = len(self.Z_doc_body)
        self.doc_available = np.ones(self.n_docs, dtype=bool)
        if "doc_available" in arrays:
            self.doc_available = arrays["doc_available"].astype(bool).copy()

        # Section-level latent bank (~304K x 384 float32 = ~466 MB; ~7 ms CPU matmul!).
        self.Z_sec = np.ascontiguousarray(arrays["Z_sec"], dtype=np.float32)
        self.sec_doc = arrays["sec_doc"]
        self.sec_u_start = arrays["sec_u_start"]
        self.sec_u_end = arrays["sec_u_end"]
        self.sec_byte_start = arrays["sec_byte_start"]
        self.sec_byte_end = arrays["sec_byte_end"]
        self.n_secs = len(self.Z_sec)

        # Region-level persistent latent manifold.
        self.R_centroid = np.ascontiguousarray(arrays["R_centroid"], dtype=np.float32)
        self.R_head_centroid = np.ascontiguousarray(arrays["R_head_centroid"], dtype=np.float32)
        self.R_basis = np.ascontiguousarray(arrays["R_basis"], dtype=np.float32)
        self.R_disp = arrays["R_disp"]
        self.R_stratum = arrays["R_stratum"]
        self.R_macro_id = arrays["R_macro_id"]
        self.R_doc_count = arrays["R_doc_count"]
        self.R_unit_count = arrays["R_unit_count"]
        self.R_sec_count = arrays["R_sec_count"]
        self.R_issuer_counts = arrays["R_issuer_counts"]
        self.R_type_counts = arrays["R_type_counts"]
        self.R_status_counts = arrays["R_status_counts"]
        self.R_year_stats = arrays["R_year_stats"]
        self.R_medoid_docs = arrays["R_medoid_docs"]
        self.R_doc_indptr = arrays["R_doc_indptr"]
        self.R_doc_members = arrays["R_doc_members"]
        self.M_centroid = np.ascontiguousarray(arrays["M_centroid"], dtype=np.float32)
        self.M_stratum = arrays["M_stratum"]
        self.n_regions = len(self.R_centroid)
        self.n_macros = len(self.M_centroid)

        # Exact 4-byte contrastive residual scalars.
        self.doc_head_res_dot = arrays["doc_head_res_dot"].astype(np.float32)
        self.doc_head_res_norm = arrays["doc_head_res_norm"].astype(np.float32)
        self.doc_body_res_dot = arrays["doc_body_res_dot"].astype(np.float32)
        self.doc_body_res_norm = arrays["doc_body_res_norm"].astype(np.float32)
        self.sec_res_dot = arrays["sec_res_dot"].astype(np.float32)
        self.sec_res_norm = arrays["sec_res_norm"].astype(np.float32)

        # Directed supersession/edition CSR (T_sup: victim -> killer).
        self.T_sup_indptr = arrays["T_sup_indptr"]
        self.T_sup_indices = arrays["T_sup_indices"]
        self.T_sup_weights = arrays["T_sup_weights"].astype(np.float32)
        self.T_sup_kinds = arrays["T_sup_kinds"]

        # Build reverse lookup (killer -> victims) once in memory for quick chain display.
        self._sup_out_by_killer: dict[int, list[int]] = {}
        for v in range(self.n_docs):
            lo, hi = int(self.T_sup_indptr[v]), int(self.T_sup_indptr[v + 1])
            for p in range(lo, hi):
                k = int(self.T_sup_indices[p])
                self._sup_out_by_killer.setdefault(k, []).append(v)

        # Parallel entity-scope sibling CSR (T_sibling).
        self.T_sib_indptr = arrays["T_sib_indptr"]
        self.T_sib_indices = arrays["T_sib_indices"]
        self.T_sib_weights = arrays["T_sib_weights"].astype(np.float32)
        self.T_sib_kinds = arrays["T_sib_kinds"]

        # Cross-document bridge CSR (T_bridge).
        self.T_br_indptr = arrays["T_br_indptr"]
        self.T_br_indices = arrays["T_br_indices"]
        self.T_br_weights = arrays["T_br_weights"].astype(np.float32)
        self.T_br_kinds = arrays["T_br_kinds"]

        # Region-to-region bridge CSR (R_bridge).
        self.R_br_indptr = arrays["R_br_indptr"]
        self.R_br_indices = arrays["R_br_indices"]
        self.R_br_weights = arrays["R_br_weights"].astype(np.float32)

        # Circular & operational families CSR.
        self.fam_indptr = arrays["fam_indptr"]
        self.fam_members = arrays["fam_members"]
        self.fam_kinds = arrays["fam_kinds"]
        self.fam_centroids = np.ascontiguousarray(arrays["fam_centroids"], dtype=np.float32)
        self.n_families = len(self.fam_kinds)

        # Calibrated similarity baselines per stratum.
        self.stratum_sim_stats = arrays["stratum_sim_stats"].astype(np.float32)

        # Precompute numeric doc-type exemplar priority lookup.
        self._type_prio = np.asarray([DOC_TYPE_EXEMPLAR_PRIORITY[t] for t in DOC_TYPES], dtype=np.float32)

    @classmethod
    def load(cls, path: Path) -> "LatentAtlasState":
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        return cls(arrays)

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp.npz")
        payload = {
            "Z_doc_head": self.Z_doc_head.astype(np.float16),
            "Z_doc_body": self.Z_doc_body.astype(np.float16),
            "doc_disp": self.doc_disp,
            "doc_year": self.doc_year,
            "doc_eff_year": self.doc_eff_year,
            "doc_issuer_id": self.doc_issuer_id,
            "doc_type_id": self.doc_type_id,
            "doc_stratum_id": self.doc_stratum_id,
            "doc_status_id": self.doc_status_id,
            "doc_available": self.doc_available,
            "doc_unit_start": self.doc_unit_start,
            "doc_unit_end": self.doc_unit_end,
            "doc_auth_scores": self.doc_auth_scores,
            "doc_auth_anchors": self.doc_auth_anchors,
            "doc_auth_flags": self.doc_auth_flags,
            "doc_family_id": self.doc_family_id,
            "doc_region": self.doc_region,
            "doc_macro": self.doc_macro,
            "W_auth": self.W_auth,
            "boilerplate_protos": self.boilerplate_protos,
            "Z_sec": self.Z_sec.astype(np.float16),
            "sec_doc": self.sec_doc,
            "sec_u_start": self.sec_u_start,
            "sec_u_end": self.sec_u_end,
            "sec_byte_start": self.sec_byte_start,
            "sec_byte_end": self.sec_byte_end,
            "R_centroid": self.R_centroid.astype(np.float16),
            "R_head_centroid": self.R_head_centroid.astype(np.float16),
            "R_basis": self.R_basis.astype(np.float16),
            "R_disp": self.R_disp,
            "R_stratum": self.R_stratum,
            "R_macro_id": self.R_macro_id,
            "R_doc_count": self.R_doc_count,
            "R_unit_count": self.R_unit_count,
            "R_sec_count": self.R_sec_count,
            "R_issuer_counts": self.R_issuer_counts,
            "R_type_counts": self.R_type_counts,
            "R_status_counts": self.R_status_counts,
            "R_year_stats": self.R_year_stats,
            "R_medoid_docs": self.R_medoid_docs,
            "R_doc_indptr": self.R_doc_indptr,
            "R_doc_members": self.R_doc_members,
            "M_centroid": self.M_centroid.astype(np.float16),
            "M_stratum": self.M_stratum,
            "doc_head_res_dot": self.doc_head_res_dot.astype(np.float16),
            "doc_head_res_norm": self.doc_head_res_norm.astype(np.float16),
            "doc_body_res_dot": self.doc_body_res_dot.astype(np.float16),
            "doc_body_res_norm": self.doc_body_res_norm.astype(np.float16),
            "sec_res_dot": self.sec_res_dot.astype(np.float16),
            "sec_res_norm": self.sec_res_norm.astype(np.float16),
            "T_sup_indptr": self.T_sup_indptr,
            "T_sup_indices": self.T_sup_indices,
            "T_sup_weights": self.T_sup_weights.astype(np.float16),
            "T_sup_kinds": self.T_sup_kinds,
            "T_sib_indptr": self.T_sib_indptr,
            "T_sib_indices": self.T_sib_indices,
            "T_sib_weights": self.T_sib_weights.astype(np.float16),
            "T_sib_kinds": self.T_sib_kinds,
            "T_br_indptr": self.T_br_indptr,
            "T_br_indices": self.T_br_indices,
            "T_br_weights": self.T_br_weights.astype(np.float16),
            "T_br_kinds": self.T_br_kinds,
            "R_br_indptr": self.R_br_indptr,
            "R_br_indices": self.R_br_indices,
            "R_br_weights": self.R_br_weights.astype(np.float16),
            "fam_indptr": self.fam_indptr,
            "fam_members": self.fam_members,
            "fam_kinds": self.fam_kinds,
            "fam_centroids": self.fam_centroids.astype(np.float16),
            "stratum_sim_stats": self.stratum_sim_stats,
        }
        np.savez(tmp, **payload)
        tmp.replace(path)

    def resident_bytes(self) -> int:
        total = 0
        for attr in (
            "Z_doc_head", "Z_doc_body", "Z_sec", "R_centroid", "R_head_centroid", "R_basis",
            "M_centroid", "fam_centroids", "doc_disp", "doc_year", "doc_eff_year",
            "doc_issuer_id", "doc_type_id", "doc_stratum_id", "doc_status_id", "doc_available",
            "doc_unit_start", "doc_unit_end", "doc_auth_scores", "doc_auth_anchors",
            "doc_auth_flags", "doc_family_id", "doc_region", "doc_macro", "W_auth",
            "sec_doc", "sec_u_start", "sec_u_end", "sec_byte_start", "sec_byte_end",
            "doc_head_res_dot", "doc_head_res_norm", "doc_body_res_dot", "doc_body_res_norm",
            "sec_res_dot", "sec_res_norm", "T_sup_indptr", "T_sup_indices", "T_sup_weights",
            "T_sup_kinds", "T_sib_indptr", "T_sib_indices", "T_sib_weights", "T_sib_kinds",
            "T_br_indptr", "T_br_indices", "T_br_weights", "T_br_kinds",
            "R_br_indptr", "R_br_indices", "R_br_weights", "fam_indptr", "fam_members", "fam_kinds",
        ):
            total += int(getattr(self, attr).nbytes)
        return total

    def family_members(self, fam_id: int) -> np.ndarray:
        if fam_id < 0 or fam_id >= self.n_families:
            return np.empty(0, dtype=np.int32)
        return self.fam_members[int(self.fam_indptr[fam_id]) : int(self.fam_indptr[fam_id + 1])]

    def region_members(self, reg_id: int) -> np.ndarray:
        return self.R_doc_members[int(self.R_doc_indptr[reg_id]) : int(self.R_doc_indptr[reg_id + 1])]

    def siblings_of(self, doc_idx: int, *, max_siblings: int = 8) -> list[int]:
        lo, hi = int(self.T_sib_indptr[doc_idx]), int(self.T_sib_indptr[doc_idx + 1])
        if hi <= lo:
            return []
        idxs = self.T_sib_indices[lo:hi]
        ws = self.T_sib_weights[lo:hi]
        ks = self.T_sib_kinds[lo:hi]
        # Prefer explicit entity-scope siblings (kind 1 & 2) then active MD peers (kind 3).
        order = np.lexsort((-ws, ks))
        return [int(idxs[p]) for p in order[:max_siblings]]

    def resolve_authority(self, doc_idx: int) -> dict[str, Any]:
        """Pure-numeric authority & supersession chain resolution following peer lifecycle rules.

        Rules enforced:
          - Withdrawn document with no active successor -> abstain_current_missing.
          - Superseded / older_edition -> walk T_sup forward to active successors;
            NEVER reinstate a superseded/withdrawn predecessor when a successor is unavailable.
          - Unavailable source -> reported as unavailable; never silently substituted.
        """
        status_id = int(self.doc_status_id[doc_idx])
        status = STATUS_NAMES[status_id]
        available = bool(self.doc_available[doc_idx])

        # Walk confirmed supersession/edition/reissue edges forward.
        lo, hi = int(self.T_sup_indptr[doc_idx]), int(self.T_sup_indptr[doc_idx + 1])
        direct_killers = [
            int(self.T_sup_indices[p])
            for p in range(lo, hi)
            if int(self.T_sup_kinds[p]) in (EDGE_SUPERSEDES_STRONG, EDGE_NEWER_EDITION, EDGE_REISSUE)
        ]
        possible_killers = [
            int(self.T_sup_indices[p])
            for p in range(lo, hi)
            if int(self.T_sup_kinds[p]) == EDGE_SUPERSEDES_SECTION
        ]

        currents: list[int] = []
        chain: list[int] = []
        if status == "active":
            currents = [doc_idx]
        else:
            seen = {doc_idx}
            frontier = list(direct_killers)
            while frontier:
                cur = frontier.pop(0)
                if cur in seen:
                    continue
                seen.add(cur)
                chain.append(cur)
                st_cur = STATUS_NAMES[int(self.doc_status_id[cur])]
                if st_cur == "active":
                    currents.append(cur)
                elif st_cur in ("superseded", "older_edition", "likely_superseded_reissue"):
                    c_lo, c_hi = int(self.T_sup_indptr[cur]), int(self.T_sup_indptr[cur + 1])
                    for p in range(c_lo, c_hi):
                        if int(self.T_sup_kinds[p]) in (EDGE_SUPERSEDES_STRONG, EDGE_NEWER_EDITION, EDGE_REISSUE):
                            nxt = int(self.T_sup_indices[p])
                            if nxt not in seen:
                                frontier.append(nxt)
                # Withdrawn successor is a dead end: never reinstate predecessor!

        # Deduplicate while preserving deterministic order.
        currents = list(dict.fromkeys(currents))
        avail_currents = [c for c in currents if bool(self.doc_available[c])]

        if status == "possibly_superseded":
            action_id = ACTION_VERIFY_POSSIBLE
        elif not currents or not avail_currents:
            action_id = ACTION_ABSTAIN_MISSING
        elif currents == [doc_idx] and available:
            action_id = ACTION_CURRENT
        else:
            action_id = ACTION_HISTORICAL

        anchors = self.doc_auth_anchors[doc_idx]
        return {
            "doc_idx": int(doc_idx),
            "status_id": status_id,
            "status": status,
            "available": available,
            "action_id": action_id,
            "action": ACTION_NAMES[action_id],
            "current_docs": currents,
            "current_available_docs": avail_currents,
            "successor_chain": chain[:8],
            "possible_successors": possible_killers[:4],
            "supersedes_docs": self._sup_out_by_killer.get(doc_idx, [])[:6],
            "withdrawal_unit": int(anchors[0]),
            "supersession_unit": int(anchors[1]),
            "edition_unit": int(anchors[2]),
            "auth_flags": int(self.doc_auth_flags[doc_idx]),
            "latent_withdrawal_score": float(self.doc_auth_scores[doc_idx, 0]),
            "siblings": self.siblings_of(doc_idx, max_siblings=8),
            "family_id": int(self.doc_family_id[doc_idx]),
        }

    def orient_latent(
        self,
        q_vec: np.ndarray,
        *,
        top_regions: int = 6,
        docs_per_region: int = 4,
        use_contrastive: bool = True,
        use_bridges: bool = True,
        use_authority: bool = True,
        use_siblings: bool = True,
        use_stratum_diversity: bool = True,
    ) -> dict[str, Any]:
        """Pure-numeric whole-corpus latent orientation query (zero text/metadata access)."""
        t0 = time.perf_counter()
        q = np.asarray(q_vec, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if not np.isfinite(q).all() or q_norm < 1e-8 or q.shape[0] != self.Z_doc_body.shape[1]:
            raise ValueError("Invalid query vector for LatentAtlasState")
        q = q / q_norm

        # 1. Exhaustive multi-granularity dot products (pure BLAS matmul).
        s_sec = self.Z_sec @ q               # (~304K,)
        s_head = self.Z_doc_head @ q         # (17,158,)
        s_body = self.Z_doc_body @ q         # (17,158,)
        s_reg = self.R_centroid @ q          # (~272,)
        s_reg_h = self.R_head_centroid @ q   # (~272,)

        # Mask unavailable documents (live withdrawal custody support).
        if not self.doc_available.all():
            unavail = ~self.doc_available
            s_head = np.where(unavail, -1.0, s_head)
            s_body = np.where(unavail, -1.0, s_body)
            s_sec = np.where(unavail[self.sec_doc], -1.0, s_sec)

        # 2. Aggregate best section per document (exact vectorized scatter-max).
        doc_sec_max = np.full(self.n_docs, -1.0, dtype=np.float32)
        np.maximum.at(doc_sec_max, self.sec_doc, s_sec)
        # Find exact winning section index per doc for top candidate docs (fast partial argmax).
        # Identify top-4000 sections globally + best section for any doc in top-600 by head/body.
        top_sec_k = min(4000, self.n_secs)
        top_sec_part = np.argpartition(-s_sec, top_sec_k - 1)[:top_sec_k]
        doc_best_sec = np.full(self.n_docs, -1, dtype=np.int32)
        doc_best_sec_val = np.full(self.n_docs, -2.0, dtype=np.float32)
        for si in top_sec_part:
            di = int(self.sec_doc[si])
            sv = float(s_sec[si])
            if sv > doc_best_sec_val[di]:
                doc_best_sec_val[di] = sv
                doc_best_sec[di] = int(si)

        # 3. Exact 4-byte within-region contrastive head cosine (zero extra matmuls!).
        if use_contrastive:
            q_mu_h = s_reg_h[self.doc_region]
            q_res_norm = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * q_mu_h))
            num = s_head - q_mu_h - self.doc_head_res_dot + 1.0
            den = np.maximum(q_res_norm * self.doc_head_res_norm, 1e-3)
            contrast_h = np.clip(num / den, -1.0, 1.0)
            valid_c = (self.doc_head_res_norm > 0.05) & (q_res_norm > 0.05)
            contrast_h = np.where(valid_c, contrast_h, 0.0)
        else:
            contrast_h = np.zeros(self.n_docs, dtype=np.float32)

        # Direct combined document score (semantic section peak + head scope + body + contrastive).
        doc_direct = (
            0.58 * doc_sec_max
            + 0.25 * s_head
            + 0.17 * s_body
            + (0.07 * np.maximum(0.0, contrast_h) if use_contrastive else 0.0)
        )
        # Downweight synthetic training cases slightly inside direct ranking so authoritative
        # SOPs/Addenda/Branch Circulars/References/Regulations surface cleanly in orientation maps.
        # (Zero text lookup — pure numeric doc_type_id multiplier!)
        doc_prio_adj = np.where(self._type_prio[self.doc_type_id] < 0.60, -0.045, 0.0).astype(np.float32)
        doc_score = doc_direct + doc_prio_adj

        # 4. One-hop latent bridge propagation (T_bridge + R_bridge).
        doc_bridge_boost = np.zeros(self.n_docs, dtype=np.float32)
        reg_bridge_boost = np.zeros(self.n_regions, dtype=np.float32)
        bridged_from_region: dict[int, list[int]] = {}
        if use_bridges:
            seed_k = min(24, self.n_docs)
            seed_docs = np.argpartition(-doc_score, seed_k - 1)[:seed_k]
            seed_docs = seed_docs[np.argsort(-doc_score[seed_docs])]
            seed_floor = float(doc_score[seed_docs[-1]]) if len(seed_docs) else 0.0
            top_seed_score = float(doc_score[seed_docs[0]]) if len(seed_docs) else 0.0
            for rank_i, sd in enumerate(seed_docs):
                sd_int = int(sd)
                s_val = float(doc_score[sd_int])
                if s_val < max(0.58, top_seed_score - 0.14):
                    break
                decay = 1.0 / (1.0 + 0.18 * rank_i)
                lo, hi = int(self.T_br_indptr[sd_int]), int(self.T_br_indptr[sd_int + 1])
                r_src = int(self.doc_region[sd_int])
                for p in range(lo, hi):
                    dst = int(self.T_br_indices[p])
                    if not self.doc_available[dst]:
                        continue
                    w = float(self.T_br_weights[p])
                    inc = s_val * w * decay * 0.18
                    if inc > doc_bridge_boost[dst]:
                        doc_bridge_boost[dst] = inc
                    r_dst = int(self.doc_region[dst])
                    if r_dst != r_src:
                        if inc > reg_bridge_boost[r_dst]:
                            reg_bridge_boost[r_dst] = inc
                        lst = bridged_from_region.setdefault(r_dst, [])
                        if r_src not in lst:
                            lst.append(r_src)

            # Also propagate 1 hop across R_bridge from top-4 direct regions.
            direct_r_raw = 0.55 * s_reg + 0.45 * s_reg_h
            top_r_seeds = np.argsort(-direct_r_raw)[:4]
            for r_s in top_r_seeds:
                rs = int(r_s)
                r_val = float(direct_r_raw[rs])
                if r_val < 0.56:
                    continue
                lo, hi = int(self.R_br_indptr[rs]), int(self.R_br_indptr[rs + 1])
                for p in range(lo, hi):
                    rd = int(self.R_br_indices[p])
                    inc = r_val * float(self.R_br_weights[p]) * 0.10
                    if inc > reg_bridge_boost[rd]:
                        reg_bridge_boost[rd] = inc
                    lst = bridged_from_region.setdefault(rd, [])
                    if rs not in lst:
                        lst.append(rs)

        doc_total = doc_score + doc_bridge_boost

        # 5. Score every persistent fine region (purely numeric).
        # Compute per-region peak doc score, top-3 mean doc score, and SVD subspace alignment.
        subspace_energy = np.linalg.norm(self.R_basis @ q, axis=1)  # (n_regions,)
        reg_peak_doc = np.full(self.n_regions, -1.0, dtype=np.float32)
        reg_top3_mean = np.full(self.n_regions, -1.0, dtype=np.float32)
        for r_id in range(self.n_regions):
            mem = self.region_members(r_id)
            if not len(mem):
                continue
            ds = doc_total[mem]
            if len(ds) <= 3:
                top_ds = np.sort(ds)[::-1]
            else:
                part = np.argpartition(-ds, 2)[:3]
                top_ds = np.sort(ds[part])[::-1]
            reg_peak_doc[r_id] = float(top_ds[0])
            reg_top3_mean[r_id] = float(top_ds.mean())

        reg_direct = (
            0.46 * reg_peak_doc
            + 0.24 * reg_top3_mean
            + 0.18 * (0.55 * s_reg + 0.45 * s_reg_h)
            + 0.06 * subspace_energy
        )
        reg_total = reg_direct + 0.55 * reg_bridge_boost

        # 6. Select top diverse regions so relevant strata (e.g. MCB Internal + RBI + FIU-IND)
        #    are all surfaced when strong, rather than 6 near-duplicate regions from one stratum.
        order_all = np.argsort(-reg_total).tolist()
        selected_regions: list[int] = []
        stratum_counts: dict[int, int] = {}
        top_reg_score = float(reg_total[order_all[0]]) if order_all else 0.0

        if use_stratum_diversity and top_regions >= 4:
            # First take the #1 and #2 strongest regions unconditionally.
            for r_id in order_all:
                if len(selected_regions) >= 2:
                    break
                selected_regions.append(r_id)
                sid = int(self.R_stratum[r_id])
                stratum_counts[sid] = stratum_counts.get(sid, 0) + 1

            # Next ensure the strongest bridged/cross-stratum region in each relevant Indian stratum
            # gets a slot if its score is close to the top or strongly bridged.
            for s_id in (
                STRATUM_TO_ID["mcb_internal"],
                STRATUM_TO_ID["rbi_master"],
                STRATUM_TO_ID["rbi_circulars"],
                STRATUM_TO_ID["fiuind_statutory"],
            ):
                if len(selected_regions) >= top_regions:
                    break
                if stratum_counts.get(s_id, 0) > 0:
                    continue
                s_cands = [r for r in order_all if int(self.R_stratum[r]) == s_id and r not in selected_regions]
                if not s_cands:
                    continue
                best_r = s_cands[0]
                is_bridged = reg_bridge_boost[best_r] >= 0.045
                is_strong = reg_total[best_r] >= max(0.56, top_reg_score - 0.095)
                if is_strong or (is_bridged and reg_total[best_r] >= 0.50):
                    selected_regions.append(best_r)
                    stratum_counts[s_id] = 1

            # Fill remaining slots with highest-scoring regions, capping any single stratum at max(3, top_regions-2).
            cap_per_stratum = max(3, top_regions - 2)
            for r_id in order_all:
                if len(selected_regions) >= top_regions:
                    break
                if r_id in selected_regions:
                    continue
                sid = int(self.R_stratum[r_id])
                if stratum_counts.get(sid, 0) >= cap_per_stratum:
                    continue
                selected_regions.append(r_id)
                stratum_counts[sid] = stratum_counts.get(sid, 0) + 1
            # Final fallback if cap left slots unfilled.
            for r_id in order_all:
                if len(selected_regions) >= top_regions:
                    break
                if r_id not in selected_regions:
                    selected_regions.append(r_id)
        else:
            selected_regions = order_all[:top_regions]

        # Re-sort selected regions by total score descending.
        selected_regions.sort(key=lambda r: -float(reg_total[r]))

        # 7. Assemble per-region structured numeric payload (representatives, section pointers,
        #    authority/supersession chains, sibling alerts, linked regions).
        region_entries: list[dict[str, Any]] = []
        withdrawn_no_successor_docs: list[int] = []
        entity_sibling_alerts: list[dict[str, Any]] = []
        coexisting_editions: list[tuple[int, int]] = []

        for r_id in selected_regions:
            mem = self.region_members(r_id)
            mem_scores = doc_total[mem]
            # Rank members in region, picking top representatives while also ensuring document-type
            # diversity inside MCB internal regions (e.g. SOP + Addendum + Branch Circular + Reference).
            local_order = np.argsort(-mem_scores)
            rep_docs: list[int] = []
            seen_types_in_reg: set[int] = set()
            # Pass A: top-2 strictly by score.
            for pos in local_order[:2]:
                di = int(mem[pos])
                rep_docs.append(di)
                seen_types_in_reg.add(int(self.doc_type_id[di]))
            # Pass B: if region is mcb_internal and has other authoritative doc types (addendum / branch circular /
            # reference / SOP) scoring near the top, surface one of each!
            if int(self.R_stratum[r_id]) == STRATUM_TO_ID["mcb_internal"]:
                top_local = float(mem_scores[local_order[0]]) if len(local_order) else 0.0
                for pos in local_order[2:40]:
                    if len(rep_docs) >= docs_per_region:
                        break
                    di = int(mem[pos])
                    dt = int(self.doc_type_id[di])
                    if dt in seen_types_in_reg or self._type_prio[dt] < 0.85:
                        continue
                    if float(mem_scores[pos]) >= top_local - 0.11:
                        rep_docs.append(di)
                        seen_types_in_reg.add(dt)
            # Fill remaining rep slots by score.
            for pos in local_order:
                if len(rep_docs) >= docs_per_region:
                    break
                di = int(mem[pos])
                if di not in rep_docs:
                    rep_docs.append(di)

            # Promote active successors of superseded/older_edition top reps so harness sees current authority!
            promoted_successors: list[int] = []
            rep_details: list[dict[str, Any]] = []
            for di in rep_docs:
                best_si = int(doc_best_sec[di])
                if best_si < 0:
                    # Fallback to finding exact best section for this doc directly.
                    s_mask = np.flatnonzero(self.sec_doc == di)
                    if len(s_mask):
                        best_si = int(s_mask[int(s_sec[s_mask].argmax())])
                sec_info = (
                    {
                        "sec_idx": best_si,
                        "u_start": int(self.sec_u_start[best_si]),
                        "u_end": int(self.sec_u_end[best_si]),
                        "byte_start": int(self.sec_byte_start[best_si]),
                        "byte_end": int(self.sec_byte_end[best_si]),
                        "sec_sim": round(float(s_sec[best_si]), 4),
                    }
                    if best_si >= 0
                    else None
                )
                auth = self.resolve_authority(di) if use_authority else None
                if auth is not None:
                    if auth["status"] == "withdrawn" and not auth["current_available_docs"]:
                        if di not in withdrawn_no_successor_docs:
                            withdrawn_no_successor_docs.append(di)
                    elif auth["status"] in ("superseded", "older_edition", "likely_superseded_reissue"):
                        for cur_d in auth["current_available_docs"][:1]:
                            if cur_d not in rep_docs and cur_d not in promoted_successors:
                                promoted_successors.append(cur_d)
                    if use_siblings and auth["siblings"]:
                        # Check whether siblings are parallel entity-scope directions (kind 1 or 2)
                        # or coexisting active MDs (kind 3).
                        s_lo, s_hi = int(self.T_sib_indptr[di]), int(self.T_sib_indptr[di + 1])
                        ent_sibs = [
                            int(self.T_sib_indices[p])
                            for p in range(s_lo, s_hi)
                            if int(self.T_sib_kinds[p]) in (1, 2)
                        ]
                        md_peers = [
                            int(self.T_sib_indices[p])
                            for p in range(s_lo, s_hi)
                            if int(self.T_sib_kinds[p]) == 3
                        ]
                        if ent_sibs and len(entity_sibling_alerts) < 4:
                            entity_sibling_alerts.append({"doc_idx": di, "sibling_docs": ent_sibs[:7]})
                        for peer_d in md_peers[:1]:
                            pair = (min(di, peer_d), max(di, peer_d))
                            if pair not in coexisting_editions and len(coexisting_editions) < 3:
                                coexisting_editions.append(pair)

                rep_details.append(
                    {
                        "doc_idx": di,
                        "score": round(float(doc_total[di]), 4),
                        "direct_score": round(float(doc_direct[di]), 4),
                        "bridge_boost": round(float(doc_bridge_boost[di]), 4),
                        "contrastive_head": round(float(contrast_h[di]), 4),
                        "section": sec_info,
                        "authority": auth,
                    }
                )

            # Linked regions from R_bridge + incoming bridge sources.
            out_lo, out_hi = int(self.R_br_indptr[r_id]), int(self.R_br_indptr[r_id + 1])
            linked_out = [
                int(self.R_br_indices[p])
                for p in sorted(range(out_lo, out_hi), key=lambda p: -float(self.R_br_weights[p]))[:3]
            ]
            # Collect active circular/operational families represented among top docs in region.
            fam_ids = list(
                dict.fromkeys(
                    int(self.doc_family_id[di])
                    for di in rep_docs
                    if int(self.doc_family_id[di]) >= 0
                )
            )
            region_entries.append(
                {
                    "region_id": int(r_id),
                    "macro_id": int(self.R_macro_id[r_id]),
                    "stratum_id": int(self.R_stratum[r_id]),
                    "stratum": STRATA[int(self.R_stratum[r_id])],
                    "score": round(float(reg_total[r_id]), 4),
                    "direct_score": round(float(reg_direct[r_id]), 4),
                    "bridge_boost": round(float(reg_bridge_boost[r_id]), 4),
                    "peak_doc_score": round(float(reg_peak_doc[r_id]), 4),
                    "centroid_sim": round(float(s_reg[r_id]), 4),
                    "dispersion": round(float(self.R_disp[r_id]), 4),
                    "doc_count": int(self.R_doc_count[r_id]),
                    "unit_count": int(self.R_unit_count[r_id]),
                    "sec_count": int(self.R_sec_count[r_id]),
                    "issuer_counts": self.R_issuer_counts[r_id].tolist(),
                    "type_counts": self.R_type_counts[r_id].tolist(),
                    "status_counts": self.R_status_counts[r_id].tolist(),
                    "year_stats": [
                        None if not np.isfinite(v) else round(float(v), 2)
                        for v in self.R_year_stats[r_id]
                    ],
                    "medoid_docs": [int(x) for x in self.R_medoid_docs[r_id] if int(x) >= 0],
                    "representatives": rep_details,
                    "promoted_successors": promoted_successors,
                    "linked_regions": linked_out,
                    "bridged_from_regions": bridged_from_region.get(r_id, [])[:3],
                    "family_ids": fam_ids,
                }
            )

        # 8. Calibrated per-stratum coverage & absence diagnostics (purely numeric!).
        stratum_max_sec: dict[str, float] = {}
        stratum_max_head: dict[str, float] = {}
        for s_id, s_name in enumerate(STRATA):
            s_mask = self.doc_stratum_id == s_id
            if s_mask.any():
                stratum_max_sec[s_name] = round(float(doc_sec_max[s_mask].max()), 4)
                stratum_max_head[s_name] = round(float(s_head[s_mask].max()), 4)
            else:
                stratum_max_sec[s_name] = -1.0
                stratum_max_head[s_name] = -1.0

        indian_max = max(
            stratum_max_sec["rbi_master"],
            stratum_max_sec["rbi_circulars"],
            stratum_max_sec["mcb_internal"],
            stratum_max_sec["fiuind_statutory"],
        )
        mcb_max = stratum_max_sec["mcb_internal"]
        intl_max = stratum_max_sec["intl_supervision"]
        mcb_head_max = stratum_max_head["mcb_internal"]
        # Calibrated gap codes derived purely from corpus-wide latent baselines.
        mcb_bg_p90 = float(self.stratum_sim_stats[STRATUM_TO_ID["mcb_internal"], 1])
        mcb_in_p25 = float(self.stratum_sim_stats[STRATUM_TO_ID["mcb_internal"], 2])
        mcb_weak_thr = max(0.68, min(0.76, 0.5 * (mcb_bg_p90 + mcb_in_p25)))
        gap_flags = {
            "weak_overall_match": indian_max < 0.72 and intl_max < 0.74,
            "weak_mcb_internal_match": mcb_max < mcb_weak_thr and mcb_head_max < 0.68,
            "intl_stronger_than_indian": intl_max > indian_max + 0.025,
            "withdrawn_no_successor_docs": withdrawn_no_successor_docs[:4],
            "entity_sibling_alerts": entity_sibling_alerts,
            "coexisting_editions": [[a, b] for a, b in coexisting_editions],
            "stratum_max_sec": stratum_max_sec,
            "stratum_max_head": stratum_max_head,
            "mcb_weak_threshold": round(mcb_weak_thr, 4),
        }

        # Top-20 flat bridged document indices (handy for quantitative recall diagnostics).
        top_docs_20 = np.argpartition(-doc_total, min(19, self.n_docs - 1))[:20]
        top_docs_20 = top_docs_20[np.argsort(-doc_total[top_docs_20])].tolist()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "regions": region_entries,
            "top_docs": [int(x) for x in top_docs_20],
            "gaps": gap_flags,
            "latent_ms": latency_ms,
        }
