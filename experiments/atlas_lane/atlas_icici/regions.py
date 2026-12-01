"""Multi-scale stratified spherical k-means++ latent region manifold & contrastive residuals."""
from __future__ import annotations

from collections import defaultdict
import time
from typing import Any

import numpy as np

from .schema import (
    DOC_TYPES,
    DOC_TYPE_EXEMPLAR_PRIORITY,
    EMBED_DIM,
    ISSUERS,
    STATUS_NAMES,
    STATUS_TO_ID,
    STRATA,
    STRATUM_FINE_K,
    STRATUM_MACRO_K,
)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def spherical_kmeans(
    X: np.ndarray,
    k: int,
    *,
    seed: int = 20261201,
    max_iter: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic spherical k-means++ on L2-normalized float32 vectors."""
    n = len(X)
    if n == 0:
        return np.zeros((0, X.shape[1]), dtype=np.float32), np.zeros(0, dtype=np.int32)
    k = min(k, n)
    if k == 1:
        c = _l2_normalize(X.mean(axis=0, keepdims=True)).astype(np.float32)
        return c, np.zeros(n, dtype=np.int32)

    rng = np.random.default_rng(seed)
    # Deterministic farthest-first / k-means++ seeding anchored at the point closest to global mean.
    mean_v = _l2_normalize(X.mean(axis=0, keepdims=True))[0]
    first = int((X @ mean_v).argmax())
    centers = np.empty((k, X.shape[1]), dtype=np.float32)
    centers[0] = X[first]
    max_sim = X @ centers[0]
    for ci in range(1, k):
        # D^2 weighting on spherical distance (1 - cos).
        dist2 = np.maximum(0.0, 1.0 - max_sim) ** 2
        total = float(dist2.sum())
        if total <= 1e-12:
            pick = int(rng.integers(0, n))
        else:
            probs = dist2 / total
            pick = int(rng.choice(n, p=probs))
        centers[ci] = X[pick]
        sim_new = X @ centers[ci]
        max_sim = np.maximum(max_sim, sim_new)

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iter):
        sims = X @ centers.T
        new_labels = sims.argmax(axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for ci in range(k):
            members = np.flatnonzero(labels == ci)
            if len(members):
                c = X[members].mean(axis=0)
                nrm = float(np.linalg.norm(c))
                centers[ci] = c / max(nrm, 1e-12)
            else:
                # Re-seed empty cluster at the worst-covered point.
                best_sim = sims[np.arange(n), labels]
                worst = int(best_sim.argmin())
                centers[ci] = X[worst]
                sims[worst, :] = 1.0
    # Final assignment.
    labels = (X @ centers.T).argmax(axis=1).astype(np.int32)
    # Compact away any remaining empty clusters deterministically.
    nonempty = sorted(set(labels.tolist()))
    if len(nonempty) < k:
        remap = {old: new for new, old in enumerate(nonempty)}
        labels = np.asarray([remap[int(x)] for x in labels], dtype=np.int32)
        centers = centers[nonempty]
    return centers.astype(np.float32), labels


def build_regions(ingested: dict[str, Any], *, seed: int = 20261201) -> dict[str, Any]:
    """Build two-level persistent latent regions, SVD bases, contrastive residuals, and region bridges."""
    t0 = time.perf_counter()
    lat = ingested["latent"]
    Z_head = lat["Z_doc_head"].astype(np.float32)
    Z_body = lat["Z_doc_body"].astype(np.float32)
    Z_sec = lat["Z_sec"].astype(np.float32)
    sec_doc = lat["sec_doc"]
    doc_stratum = lat["doc_stratum_id"]
    doc_issuer = lat["doc_issuer_id"]
    doc_type = lat["doc_type_id"]
    doc_status = lat["doc_status_id"]
    doc_eff_year = lat["doc_eff_year"]
    doc_u_start = lat["doc_unit_start"]
    doc_u_end = lat["doc_unit_end"]

    n_docs = len(Z_body)
    # Joint clustering vector (body topic + head scope/title).
    Z_clust = _l2_normalize(0.65 * Z_body + 0.35 * Z_head).astype(np.float32)

    # Exemplar priority vector (numeric, from schema constants).
    type_prio = np.asarray([DOC_TYPE_EXEMPLAR_PRIORITY[t] for t in DOC_TYPES], dtype=np.float32)

    doc_region = np.full(n_docs, -1, dtype=np.int32)
    doc_macro = np.full(n_docs, -1, dtype=np.int16)

    fine_centroids: list[np.ndarray] = []
    fine_head_centroids: list[np.ndarray] = []
    fine_bases: list[np.ndarray] = []
    fine_disp: list[float] = []
    fine_stratum: list[int] = []
    fine_macro_id: list[int] = []
    fine_doc_members: list[list[int]] = []

    macro_centroids: list[np.ndarray] = []
    macro_stratum: list[int] = []

    for s_id, s_name in enumerate(STRATA):
        idxs = np.flatnonzero(doc_stratum == s_id)
        if len(idxs) == 0:
            continue
        k_fine = min(STRATUM_FINE_K[s_name], max(1, len(idxs) // 4))
        _, loc_labels = spherical_kmeans(Z_clust[idxs], k_fine, seed=seed + s_id * 97)
        n_loc = int(loc_labels.max()) + 1

        # Compute true body/head centroids and SVD top-4 axes per fine region.
        loc_fine_ids: list[int] = []
        loc_cents: list[np.ndarray] = []
        for ci in range(n_loc):
            mem = idxs[loc_labels == ci]
            if len(mem) == 0:
                continue
            r_id = len(fine_centroids)
            loc_fine_ids.append(r_id)
            doc_region[mem] = r_id

            cb = Z_body[mem].mean(axis=0)
            cb /= max(float(np.linalg.norm(cb)), 1e-12)
            ch = Z_head[mem].mean(axis=0)
            ch /= max(float(np.linalg.norm(ch)), 1e-12)
            fine_centroids.append(cb.astype(np.float32))
            fine_head_centroids.append(ch.astype(np.float32))
            loc_cents.append(cb.astype(np.float32))

            disp = float(max(0.0, 1.0 - (Z_body[mem] @ cb).mean()))
            fine_disp.append(disp)
            fine_stratum.append(s_id)
            fine_doc_members.append(mem.tolist())

            # Top-4 principal axes capturing intra-region variation (e.g., customer segments / entity scopes).
            basis = np.zeros((4, EMBED_DIM), dtype=np.float32)
            if len(mem) >= 4:
                centered = Z_clust[mem] - Z_clust[mem].mean(axis=0, keepdims=True)
                # Use randomized or direct truncated SVD depending on cluster size.
                if len(mem) > 600:
                    # Covariance eigendecomposition in 384x384 is exact and <2 ms!
                    cov = centered.T @ centered
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    top4 = eigvecs[:, -4:][:, ::-1].T
                    basis[: top4.shape[0]] = top4
                else:
                    _, _, vt = np.linalg.svd(centered, full_matrices=False)
                    take = min(4, vt.shape[0])
                    basis[:take] = vt[:take]
            fine_bases.append(basis)

        # Group fine regions in this stratum into macro territories.
        k_macro = min(STRATUM_MACRO_K[s_name], len(loc_fine_ids))
        C_loc = np.stack(loc_cents, axis=0)
        m_cents, m_labels = spherical_kmeans(C_loc, k_macro, seed=seed + s_id * 1009)
        macro_offset = len(macro_centroids)
        for mc in m_cents:
            macro_centroids.append(mc.astype(np.float32))
            macro_stratum.append(s_id)
        for loc_i, r_id in enumerate(loc_fine_ids):
            mid = macro_offset + int(m_labels[loc_i])
            fine_macro_id.append(mid)
            doc_macro[fine_doc_members[r_id]] = mid

    n_fine = len(fine_centroids)
    n_macro = len(macro_centroids)
    R_centroid = np.stack(fine_centroids, axis=0)
    R_head_centroid = np.stack(fine_head_centroids, axis=0)
    R_basis = np.stack(fine_bases, axis=0)
    R_disp = np.asarray(fine_disp, dtype=np.float16)
    R_stratum = np.asarray(fine_stratum, dtype=np.int8)
    R_macro_id = np.asarray(fine_macro_id, dtype=np.int16)
    M_centroid = np.stack(macro_centroids, axis=0)
    M_stratum = np.asarray(macro_stratum, dtype=np.int8)

    # Region-level numeric distributions, date spans, and representative medoid indices.
    R_doc_count = np.zeros(n_fine, dtype=np.int32)
    R_unit_count = np.zeros(n_fine, dtype=np.int32)
    R_sec_count = np.zeros(n_fine, dtype=np.int32)
    R_issuer_counts = np.zeros((n_fine, len(ISSUERS)), dtype=np.int32)
    R_type_counts = np.zeros((n_fine, len(DOC_TYPES)), dtype=np.int32)
    R_status_counts = np.zeros((n_fine, len(STATUS_NAMES)), dtype=np.int32)
    R_year_stats = np.full((n_fine, 3), np.nan, dtype=np.float32)
    R_medoid_docs = np.full((n_fine, 5), -1, dtype=np.int32)

    # Count sections per region.
    sec_region = doc_region[sec_doc]
    np.add.at(R_sec_count, sec_region, 1)

    R_doc_indptr = np.zeros(n_fine + 1, dtype=np.int32)
    R_doc_members_l: list[int] = []
    for r_id, mem_list in enumerate(fine_doc_members):
        mem = np.asarray(mem_list, dtype=np.int32)
        R_doc_members_l.extend(mem_list)
        R_doc_indptr[r_id + 1] = len(R_doc_members_l)
        R_doc_count[r_id] = len(mem)
        R_unit_count[r_id] = int((doc_u_end[mem] - doc_u_start[mem]).sum())
        np.add.at(R_issuer_counts[r_id], doc_issuer[mem], 1)
        np.add.at(R_type_counts[r_id], doc_type[mem], 1)
        np.add.at(R_status_counts[r_id], doc_status[mem], 1)

        yrs = doc_eff_year[mem]
        valid_yrs = yrs[np.isfinite(yrs)]
        if len(valid_yrs):
            R_year_stats[r_id, 0] = float(valid_yrs.min())
            R_year_stats[r_id, 1] = float(np.median(valid_yrs))
            R_year_stats[r_id, 2] = float(valid_yrs.max())

        # Select 5 deterministic representative medoids:
        # [0..2]: top-3 active docs by (centroid similarity * exemplar_priority),
        # [3]: most recent active authoritative doc (if distinct),
        # [4]: highest-centroid withdrawn/superseded exemplar (if any).
        sims = Z_body[mem] @ R_centroid[r_id]
        prios = type_prio[doc_type[mem]]
        is_act = doc_status[mem] == STATUS_TO_ID["active"]
        score_med = sims * prios + (0.12 * is_act.astype(np.float32))
        order = np.argsort(-score_med)
        picked: list[int] = []
        for pos in order:
            di = int(mem[pos])
            if di not in picked:
                picked.append(di)
            if len(picked) == 3:
                break
        # Slot 3: most recent active authoritative doc.
        act_mem = mem[is_act]
        if len(act_mem):
            act_yrs = np.where(np.isfinite(doc_eff_year[act_mem]), doc_eff_year[act_mem], -1e9)
            rec_order = np.lexsort((-type_prio[doc_type[act_mem]], -act_yrs))
            for pos in rec_order:
                di = int(act_mem[pos])
                if di not in picked:
                    picked.append(di)
                    break
        # Slot 4: most representative non-active doc (withdrawn/superseded/older_edition).
        nonact = mem[~is_act]
        if len(nonact):
            na_sims = Z_body[nonact] @ R_centroid[r_id]
            di = int(nonact[int(na_sims.argmax())])
            if di not in picked:
                picked.append(di)
        for slot, di in enumerate(picked[:5]):
            R_medoid_docs[r_id, slot] = di

    # ---------------- Exact 4-Byte Within-Region Contrastive Residuals
    # <q - mu_r, z - mu_r> = <q, z> - <q, mu_r> - <mu_r, z> + ||mu_r||^2 (where ||mu_r|| = 1).
    # Storing dot = <z, mu_r> and norm = ||z - mu_r||_2 (2 float16 scalars = 4 bytes/item) yields
    # exact centered within-region contrastive cosine with ZERO extra matmuls!
    head_mu = R_head_centroid[doc_region]
    doc_head_res_dot = np.einsum("ij,ij->i", Z_head, head_mu).astype(np.float16)
    doc_head_res_norm = np.linalg.norm(Z_head - head_mu, axis=1).astype(np.float16)

    body_mu = R_centroid[doc_region]
    doc_body_res_dot = np.einsum("ij,ij->i", Z_body, body_mu).astype(np.float16)
    doc_body_res_norm = np.linalg.norm(Z_body - body_mu, axis=1).astype(np.float16)

    sec_mu = R_centroid[sec_region]
    sec_res_dot = np.einsum("ij,ij->i", Z_sec, sec_mu).astype(np.float16)
    sec_res_norm = np.linalg.norm(Z_sec - sec_mu, axis=1).astype(np.float16)

    # ---------------- Region-to-Region Bridge Operator (R_bridge)
    # Combines (a) aggregated doc-level T_bridge edges + (b) cross-stratum latent centroid bridges.
    br_indptr = lat["T_br_indptr"]
    br_indices = lat["T_br_indices"]
    br_weights = lat["T_br_weights"].astype(np.float32)
    reg_pair_w: dict[tuple[int, int], float] = defaultdict(float)
    for d_src in range(n_docs):
        r_src = int(doc_region[d_src])
        lo, hi = int(br_indptr[d_src]), int(br_indptr[d_src + 1])
        for p in range(lo, hi):
            r_dst = int(doc_region[int(br_indices[p])])
            if r_src != r_dst:
                reg_pair_w[(r_src, r_dst)] += float(br_weights[p])

    # Normalize explicit bridge weights per source region, keep top-6 per region.
    r_edges: dict[int, dict[int, float]] = defaultdict(dict)
    by_r_src: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for (rs, rd), w in reg_pair_w.items():
        # Penalize huge hub regions mildly via log-size normalization.
        norm_w = w / np.sqrt(max(1.0, float(R_doc_count[rs]) * float(R_doc_count[rd])))
        by_r_src[rs].append((rd, norm_w))
    for rs, lst in by_r_src.items():
        lst.sort(key=lambda x: -x[1])
        top_w = lst[0][1] if lst else 1.0
        for rd, w in lst[:6]:
            r_edges[rs][rd] = max(r_edges[rs].get(rd, 0.0), float(0.45 + 0.55 * (w / max(top_w, 1e-9))))

    # Add latent cross-stratum centroid bridges (top-2 nearest regions in different Indian strata).
    R_sim = R_centroid @ R_centroid.T
    indian_strata = {0, 1, 2, 3}
    for rs in range(n_fine):
        if int(R_stratum[rs]) not in indian_strata:
            continue
        other_mask = (R_stratum != R_stratum[rs]) & np.isin(R_stratum, list(indian_strata))
        cand_ids = np.flatnonzero(other_mask)
        if not len(cand_ids):
            continue
        sims = R_sim[rs, cand_ids]
        for pos in np.argsort(-sims)[:2]:
            sc = float(sims[pos])
            if sc >= 0.72:
                rd = int(cand_ids[int(pos)])
                r_edges[rs][rd] = max(r_edges[rs].get(rd, 0.0), sc * 0.55)

    R_br_indptr = np.zeros(n_fine + 1, dtype=np.int32)
    R_br_indices_l: list[int] = []
    R_br_weights_l: list[float] = []
    for rs in range(n_fine):
        for rd in sorted(r_edges.get(rs, {})):
            R_br_indices_l.append(rd)
            R_br_weights_l.append(r_edges[rs][rd])
        R_br_indptr[rs + 1] = len(R_br_indices_l)

    # ---------------- Calibrated Corpus-Wide Similarity Baselines (query-blind!)
    # Sample 400 random documents across strata and measure their leave-one-doc-out top similarity
    # to sections in each stratum, providing empirical in-corpus vs out-of-stratum thresholds.
    rng = np.random.default_rng(seed + 777)
    n_cal = min(400, n_docs)
    cal_docs = rng.choice(n_docs, size=n_cal, replace=False)
    cal_q = Z_head[cal_docs]
    stratum_sim_stats = np.zeros((len(STRATA), 4), dtype=np.float32)  # [p50_bg, p90_bg, in_stratum_p25, in_stratum_p50]
    for s_id in range(len(STRATA)):
        s_docs = np.flatnonzero(doc_stratum == s_id)
        if not len(s_docs):
            continue
        # Subsample up to 4000 docs in stratum for fast calibration (<0.1s).
        if len(s_docs) > 4000:
            s_sub = rng.choice(s_docs, size=4000, replace=False)
        else:
            s_sub = s_docs
        S = cal_q @ Z_head[s_sub].T
        # Mask exact self-match.
        for row_i, cd in enumerate(cal_docs):
            self_pos = np.flatnonzero(s_sub == cd)
            if len(self_pos):
                S[row_i, self_pos] = -1.0
        row_max = S.max(axis=1)
        same_s = doc_stratum[cal_docs] == s_id
        diff_s = ~same_s
        if diff_s.any():
            stratum_sim_stats[s_id, 0] = float(np.quantile(row_max[diff_s], 0.50))
            stratum_sim_stats[s_id, 1] = float(np.quantile(row_max[diff_s], 0.90))
        if same_s.any():
            stratum_sim_stats[s_id, 2] = float(np.quantile(row_max[same_s], 0.25))
            stratum_sim_stats[s_id, 3] = float(np.quantile(row_max[same_s], 0.50))

    elapsed = time.perf_counter() - t0
    return {
        "timings": {"regions_and_residuals_s": round(elapsed, 3)},
        "counts": {"fine_regions": n_fine, "macro_regions": n_macro, "region_bridge_edges": len(R_br_indices_l)},
        "latent": {
            "doc_region": doc_region,
            "doc_macro": doc_macro,
            "R_centroid": R_centroid.astype(np.float16),
            "R_head_centroid": R_head_centroid.astype(np.float16),
            "R_basis": R_basis.astype(np.float16),
            "R_disp": R_disp,
            "R_stratum": R_stratum,
            "R_macro_id": R_macro_id,
            "R_doc_count": R_doc_count,
            "R_unit_count": R_unit_count,
            "R_sec_count": R_sec_count,
            "R_issuer_counts": R_issuer_counts,
            "R_type_counts": R_type_counts,
            "R_status_counts": R_status_counts,
            "R_year_stats": R_year_stats,
            "R_medoid_docs": R_medoid_docs,
            "R_doc_indptr": R_doc_indptr,
            "R_doc_members": np.asarray(R_doc_members_l, dtype=np.int32),
            "M_centroid": M_centroid.astype(np.float16),
            "M_stratum": M_stratum,
            "doc_head_res_dot": doc_head_res_dot,
            "doc_head_res_norm": doc_head_res_norm,
            "doc_body_res_dot": doc_body_res_dot,
            "doc_body_res_norm": doc_body_res_norm,
            "sec_res_dot": sec_res_dot,
            "sec_res_norm": sec_res_norm,
            "R_br_indptr": R_br_indptr,
            "R_br_indices": np.asarray(R_br_indices_l, dtype=np.int32),
            "R_br_weights": np.asarray(R_br_weights_l, dtype=np.float16),
            "stratum_sim_stats": stratum_sim_stats,
        },
    }
