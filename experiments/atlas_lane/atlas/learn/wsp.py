"""Arm 1: Zero-SGD Weight-Space Programming (WSP) components for Atlas Map Improvement.

All parameter fits are strictly closed-form linear algebra (0 SGD steps, 0 training tokens):
- Arm 1(a) `RegionProjector`: residual-identity ridge, contrastive residual ridge,
  regularized orthogonal Procrustes, and contrastive orthogonal Procrustes mapping
  task vectors to useful-region vectors on the unit hypersphere.
- Arm 1(b) `RegionScorer`: within-task centered closed-form Ridge (pairwise-difference LTR)
  and shrinkage LDA over strictly latent + envelope region features.
- Arm 1(c) `TermSelector`: within-task centered closed-form Ridge and shrinkage LDA over
  strictly envelope-IDF + corpus-grounded latent prototype term features, with MMR diversity.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from ..encoders import l2_normalize_np
from .features import REGION_FEATURE_NAMES, TERM_FEATURE_NAMES, normalize_term_key

DEFAULT_SEED = 20261201


# ---------------------------------------------------------------------------
# Ranking metrics (strict non-tie ordering, exact denominators)
# ---------------------------------------------------------------------------

def strict_argsort_desc(scores: np.ndarray, tie_breaker: np.ndarray | None = None) -> np.ndarray:
    """Deterministic descending order; rejects NaN/Inf and breaks ties deterministically."""
    sc = np.asarray(scores, dtype=np.float64)
    if not np.isfinite(sc).all():
        raise ValueError("Non-finite scores encountered during ranking")
    n = sc.size
    if n == 0:
        return np.zeros((0,), dtype=np.int32)
    idx = np.arange(n, dtype=np.int32)
    if tie_breaker is not None:
        tb = np.asarray(tie_breaker, dtype=np.float64)
        return np.lexsort((idx, -tb, -sc)).astype(np.int32)
    return np.lexsort((idx, -sc)).astype(np.int32)


def _dcg(rels: np.ndarray, k: int) -> float:
    r = np.asarray(rels[:k], dtype=np.float64)
    if r.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, r.size + 2, dtype=np.float64))
    return float(np.sum((np.power(2.0, r) - 1.0) / discounts))


def compute_ranking_metrics(
    ranked_ids: Sequence[int],
    pos_weights: Mapping[int, float],
    *,
    hard_neg_ids: Sequence[int] = (),
    ks: Sequence[int] = (1, 3, 4, 5, 8),
    total_positives_override: int | None = None,
) -> dict[str, float]:
    """Compute exact Recall@K, Precision@K, MRR, NDCG@K, MAP, and hard-neg margin.

    If `total_positives_override` > number of positives present in `ranked_ids`, missing
    positives properly count as misses in Recall@K, NDCG@K, and MAP denominators!
    """
    pos_set = {int(k): float(v) for k, v in pos_weights.items() if float(v) > 0.0}
    n_pos_total = int(total_positives_override) if total_positives_override is not None else len(pos_set)
    out: dict[str, float] = {}
    if n_pos_total <= 0:
        for k in ks:
            out[f"recall@{k}"] = 0.0
            out[f"precision@{k}"] = 0.0
            out[f"ndcg@{k}"] = 0.0
        out["mrr"] = 0.0
        out["map"] = 0.0
        out["hard_neg_beat"] = 0.0
        out["has_hard_neg"] = 0.0
        return out

    order = list(dict.fromkeys(int(x) for x in ranked_ids))
    bin_rel = np.asarray([1.0 if x in pos_set else 0.0 for x in order], dtype=np.float64)
    graded_rel = np.asarray([min(2.0, pos_set.get(x, 0.0)) for x in order], dtype=np.float64)

    # Ideal graded gains include ALL true positives (including any outside the candidate pool!), sorted AFTER extending.
    ideal_gains = [min(2.0, v) for v in pos_set.values()]
    if len(ideal_gains) < n_pos_total:
        ideal_gains.extend([1.0] * (n_pos_total - len(ideal_gains)))
    ideal_gains.sort(reverse=True)
    ideal_arr = np.asarray(ideal_gains, dtype=np.float64)

    for k in ks:
        hits_k = float(bin_rel[:k].sum())
        out[f"recall@{k}"] = hits_k / n_pos_total
        denom_p = min(k, len(order)) if len(order) > 0 else k
        out[f"precision@{k}"] = hits_k / max(1, denom_p)
        idcg = _dcg(ideal_arr, k)
        out[f"ndcg@{k}"] = (_dcg(graded_rel, k) / idcg) if idcg > 1e-12 else 0.0

    # MRR and MAP
    first_pos_rank = None
    ap_sum = 0.0
    hits_so_far = 0
    for rank_i, is_pos in enumerate(bin_rel, 1):
        if is_pos > 0.0:
            hits_so_far += 1
            if first_pos_rank is None:
                first_pos_rank = rank_i
            ap_sum += hits_so_far / rank_i
    out["mrr"] = (1.0 / first_pos_rank) if first_pos_rank is not None else 0.0
    out["map"] = ap_sum / n_pos_total

    # Hard-negative separation: does the best positive strictly precede the highest-ranked shown-but-useless negative?
    hn_set = {int(x) for x in hard_neg_ids} - set(pos_set.keys())
    pos_ranks = [i for i, x in enumerate(order) if x in pos_set]
    hn_ranks = [i for i, x in enumerate(order) if x in hn_set]
    if hn_ranks:
        out["has_hard_neg"] = 1.0
        best_p = min(pos_ranks) if pos_ranks else len(order) + 1
        best_hn = min(hn_ranks)
        out["hard_neg_beat"] = 1.0 if best_p < best_hn else 0.0
    else:
        out["has_hard_neg"] = 0.0
        out["hard_neg_beat"] = 0.0
    return out


def derangement_indices(n: int, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Deterministic derangement (pi[i] != i for all i when n >= 2) for shuffled controls."""
    if n <= 1:
        return np.arange(n, dtype=np.int32)
    rng = np.random.default_rng(seed)
    for _ in range(128):
        perm = rng.permutation(n).astype(np.int32)
        if not bool((perm == np.arange(n)).any()):
            return perm
    return np.roll(np.arange(n, dtype=np.int32), 1)


def _zscore_1d(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.size <= 1:
        return np.zeros_like(a)
    sd = float(np.std(a))
    if sd <= 1e-8:
        return np.zeros_like(a)
    return (a - float(np.mean(a))) / sd


# ---------------------------------------------------------------------------
# Arm 1(a): Closed-Form Task-to-Useful-Region Vector Projection
# ---------------------------------------------------------------------------

def _build_projection_targets(
    tasks_data: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble (Q, Y_pos, Y_neg_orth, task_weights) from supervised tasks in one encoder space."""
    q_list: list[np.ndarray] = []
    yp_list: list[np.ndarray] = []
    yn_list: list[np.ndarray] = []
    w_list: list[float] = []

    for td in tasks_data:
        pos_c = np.asarray(td["pos_centroids"], dtype=np.float64)
        if pos_c.ndim != 2 or pos_c.shape[0] == 0:
            continue
        q = np.asarray(td["q_mean"], dtype=np.float64)
        q_norm = float(np.linalg.norm(q))
        if q_norm <= 1e-8:
            continue
        q = q / q_norm

        pw = np.asarray(td.get("pos_weights", np.ones(pos_c.shape[0])), dtype=np.float64)
        pw = np.maximum(pw, 1e-6)
        pw = pw / pw.sum()
        y_pos = (pos_c * pw[:, None]).sum(axis=0)
        yp_norm = float(np.linalg.norm(y_pos))
        if yp_norm <= 1e-8:
            continue
        y_pos_unit = y_pos / yp_norm

        neg_c = np.asarray(td.get("neg_centroids", np.zeros((0, q.size))), dtype=np.float64)
        if neg_c.ndim == 2 and neg_c.shape[0] > 0:
            y_neg = neg_c.mean(axis=0)
            # Orthogonalize negative direction against y_pos_unit so repulsion never cancels positive alignment!
            proj_along_pos = max(0.0, float(np.dot(y_neg, y_pos_unit)))
            y_neg_orth = y_neg - proj_along_pos * y_pos_unit
            yn_norm = float(np.linalg.norm(y_neg_orth))
            if yn_norm > 1e-8:
                y_neg_orth = y_neg_orth / yn_norm
            else:
                y_neg_orth = np.zeros_like(q)
        else:
            y_neg_orth = np.zeros_like(q)

        q_list.append(q)
        yp_list.append(y_pos_unit)
        yn_list.append(y_neg_orth)
        w_list.append(1.0)

    if not q_list:
        d = int(tasks_data[0]["q_mean"].shape[-1]) if tasks_data else 0
        return (
            np.zeros((0, d), dtype=np.float64),
            np.zeros((0, d), dtype=np.float64),
            np.zeros((0, d), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
        )
    return (
        np.stack(q_list, axis=0),
        np.stack(yp_list, axis=0),
        np.stack(yn_list, axis=0),
        np.asarray(w_list, dtype=np.float64),
    )


def fit_residual_ridge_matrix(
    Q: np.ndarray,
    Y_pos: np.ndarray,
    *,
    lam: float = 10.0,
    Y_neg_orth: np.ndarray | None = None,
    gamma: float = 0.0,
) -> np.ndarray:
    """Closed-form residual-identity (and contrastive) ridge: W = I + (Q^T Q + lam I)^-1 Q^T (Y_pos - Q - gamma Y_neg_orth).

    Uses the exact Woodbury dual identity when n < d so runtime is microseconds and numerically exact.
    """
    n, d = Q.shape
    I_d = np.eye(d, dtype=np.float64)
    if n == 0 or lam <= 0.0:
        return I_d.astype(np.float32)
    rhs_target = Y_pos - Q
    if Y_neg_orth is not None and gamma > 0.0:
        rhs_target = rhs_target - float(gamma) * Y_neg_orth
    if n <= d:
        # Exact Woodbury identity: (Q^T Q + lam I)^-1 Q^T = Q^T (Q Q^T + lam I_n)^-1
        K = Q @ Q.T
        K.flat[:: n + 1] += float(lam)
        dual = np.linalg.solve(K, rhs_target)  # (n, d)
        delta_W = Q.T @ dual
    else:
        G = Q.T @ Q
        G.flat[:: d + 1] += float(lam)
        delta_W = np.linalg.solve(G, Q.T @ rhs_target)
    return (I_d + delta_W).astype(np.float32)


def fit_reg_procrustes_matrix(
    Q: np.ndarray,
    Y_pos: np.ndarray,
    *,
    alpha: float = 5.0,
    Y_neg_orth: np.ndarray | None = None,
    gamma: float = 0.0,
) -> np.ndarray:
    """Exact Regularized Orthogonal Procrustes: R* = polar(Q^T (Y_pos - gamma Y_neg_orth) + alpha I).

    Guarantees R^T R = I (zero norm shrinkage, zero anisotropy collapse) and acts as exact
    identity on span(Q, Y)^perp!

    Uses exact block-diagonal subspace polar reduction when 2n < d (algebraically identical
    to full d x d SVD to machine precision, >200x faster).
    """
    n, d = Q.shape
    I_d = np.eye(d, dtype=np.float64)
    if n == 0:
        return I_d.astype(np.float32)
    target = Y_pos if (Y_neg_orth is None or gamma <= 0.0) else (Y_pos - float(gamma) * Y_neg_orth)
    if 2 * n < d and alpha > 0.0:
        # Exact subspace reduction: M = U M_sub U^T + alpha (I - U U^T) where span(U) >= span(Q^T, target^T).
        basis_in = np.vstack([Q, target]).T  # (d, 2n)
        U_span, _ = np.linalg.qr(basis_in, mode="reduced")  # (d, r), r <= 2n
        r = U_span.shape[1]
        Q_sub = Q @ U_span          # (n, r)
        T_sub = target @ U_span     # (n, r)
        M_sub = Q_sub.T @ T_sub + float(alpha) * np.eye(r, dtype=np.float64)
        U_s, _s, Vt_s = np.linalg.svd(M_sub, full_matrices=False)
        R_sub = U_s @ Vt_s
        R = I_d + U_span @ ((R_sub - np.eye(r, dtype=np.float64)) @ U_span.T)
        return R.astype(np.float32)
    M = Q.T @ target + float(alpha) * I_d
    U, _s, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    return R.astype(np.float32)


def make_random_orthogonal_matched(ref_W: np.ndarray, *, seed: int = DEFAULT_SEED) -> np.ndarray:
    """Random orthogonal control with the same Frobenius displacement ||R - I||_F as ref_W."""
    d = int(ref_W.shape[0])
    I_d = np.eye(d, dtype=np.float64)
    target_disp = float(np.linalg.norm(ref_W.astype(np.float64) - I_d, ord="fro"))
    if target_disp <= 1e-9:
        return I_d.astype(np.float32)
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d))
    S = A - A.T  # skew-symmetric generator of SO(d)
    # Scale S so Cayley transform (I - t S)^-1 (I + t S) matches displacement ||R - I||_F ~ 2 t ||S||_F
    s_norm = float(np.linalg.norm(S, ord="fro"))
    t = target_disp / max(2.0 * s_norm, 1e-8)
    # Binary search t briefly for close matched displacement
    lo, hi = 0.0, max(t * 4.0, 1.0)
    R = I_d
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        R_cand = np.linalg.solve(I_d - mid * S, I_d + mid * S)
        disp = float(np.linalg.norm(R_cand - I_d, ord="fro"))
        R = R_cand
        if disp < target_disp:
            lo = mid
        else:
            hi = mid
    return R.astype(np.float32)


@dataclass
class RegionProjector:
    """Fitted Arm 1(a) linear/orthogonal projection W in R^{d x d} for one encoder space."""

    method: str
    encoder: str
    dim: int
    W: np.ndarray  # (d, d) float32; apply as q_proj = norm(q @ W)
    hyperparams: dict[str, Any]
    cv_score: float = 0.0
    baseline_cv_score: float = 0.0

    def project(self, q_vecs: np.ndarray) -> np.ndarray:
        q = np.asarray(q_vecs, dtype=np.float32)
        if q.shape[-1] != self.dim:
            raise ValueError(f"RegionProjector dim mismatch: got {q.shape[-1]}, expected {self.dim}")
        return l2_normalize_np(q @ self.W)

    def score_centroids(self, q_vec: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        qp = self.project(q_vec)
        return (np.asarray(centroids, dtype=np.float32) @ qp).astype(np.float32)


def _eval_projector_on_tasks(
    W: np.ndarray,
    tasks_data: Sequence[Mapping[str, Any]],
) -> float:
    """Mean (0.5 * Recall@5 + 0.5 * MRR) over full-atlas fine centroids for inner CV selection."""
    vals: list[float] = []
    for td in tasks_data:
        centroids = td["all_fine_centroids"]
        counts = td["all_fine_counts"]
        active_r = np.flatnonzero(counts > 0)
        if active_r.size == 0 or not td["pos_weights_map"]:
            continue
        qp = l2_normalize_np(np.asarray(td["q_mean"], dtype=np.float32) @ W)
        sims = centroids[active_r] @ qp
        order = strict_argsort_desc(sims)
        ranked_r = active_r[order].tolist()
        m = compute_ranking_metrics(
            ranked_r,
            td["pos_weights_map"],
            ks=(3, 5),
            total_positives_override=len(td["pos_weights_map"]),
        )
        vals.append(0.5 * m["recall@5"] + 0.5 * m["mrr"])
    return float(np.mean(vals)) if vals else 0.0


def _inner_group_value(task: Mapping[str, Any], group_key: str) -> str:
    val = task.get(group_key)
    if val is not None and str(val).strip():
        return str(val)
    return str(task.get("question_sig") or task.get("canonical_task_id") or "")


def fit_region_projector(
    train_tasks: Sequence[Mapping[str, Any]],
    *,
    method: str = "reg_procrustes",
    encoder: str = "unknown",
    dim: int = 384,
    inner_group_key: str = "question_sig",
    seed: int = DEFAULT_SEED,
) -> RegionProjector:
    """Fit Arm 1(a) closed-form projector with strictly inner group-CV hyperparameter tuning."""
    I_d = np.eye(dim, dtype=np.float32)
    if method == "identity" or len(train_tasks) < 3:
        return RegionProjector(method="identity", encoder=encoder, dim=dim, W=I_d, hyperparams={})

    # Group inner CV strictly by inner_group_key (question_sig, doc_cluster_id, or corpus_family)
    # so the inner CV respects the exact same zero-leakage boundary as the outer split!
    uniq_groups = sorted({_inner_group_value(t, inner_group_key) for t in train_tasks})
    n_inner = min(5, len(uniq_groups))
    group_to_f = {g: i % n_inner for i, g in enumerate(uniq_groups)}
    base_cv = _eval_projector_on_tasks(I_d, train_tasks)

    if method == "shuffled_procrustes" or method == "shuffled_ridge":
        Q, Yp, Yn, _ = _build_projection_targets(train_tasks)
        perm = derangement_indices(len(Q), seed=seed + 101)
        Yp_shuf = Yp[perm]
        if method == "shuffled_procrustes":
            W = fit_reg_procrustes_matrix(Q, Yp_shuf, alpha=5.0)
            hp = {"alpha": 5.0, "shuffled": True}
        else:
            W = fit_residual_ridge_matrix(Q, Yp_shuf, lam=10.0)
            hp = {"lam": 10.0, "shuffled": True}
        return RegionProjector(method=method, encoder=encoder, dim=dim, W=W, hyperparams=hp, cv_score=0.0, baseline_cv_score=base_cv)

    if method == "residual_ridge":
        grid = [{"lam": lam, "gamma": 0.0} for lam in (0.5, 1.5, 5.0, 15.0, 50.0, 150.0)]
    elif method == "contrastive_ridge":
        grid = [
            {"lam": lam, "gamma": gam}
            for lam in (1.0, 3.0, 10.0, 30.0, 100.0)
            for gam in (0.0, 0.15, 0.35, 0.6)
        ]
    elif method == "reg_procrustes":
        grid = [{"alpha": a, "gamma": 0.0} for a in (0.5, 1.5, 5.0, 15.0, 50.0, 150.0)]
    elif method == "contrastive_procrustes":
        grid = [
            {"alpha": a, "gamma": gam}
            for a in (1.0, 3.0, 10.0, 30.0, 100.0)
            for gam in (0.0, 0.15, 0.35, 0.6)
        ]
    else:
        raise ValueError(f"Unknown projector method: {method!r}")

    best_hp = grid[0]
    best_score = -1.0
    if n_inner >= 2:
        for hp in grid:
            fold_scores: list[float] = []
            for f in range(n_inner):
                tr_sub = [t for t in train_tasks if group_to_f[_inner_group_value(t, inner_group_key)] != f]
                va_sub = [t for t in train_tasks if group_to_f[_inner_group_value(t, inner_group_key)] == f]
                if not tr_sub or not va_sub:
                    continue
                Q_tr, Yp_tr, Yn_tr, _ = _build_projection_targets(tr_sub)
                if "ridge" in method:
                    W_f = fit_residual_ridge_matrix(Q_tr, Yp_tr, lam=hp["lam"], Y_neg_orth=Yn_tr, gamma=hp["gamma"])
                else:
                    W_f = fit_reg_procrustes_matrix(Q_tr, Yp_tr, alpha=hp["alpha"], Y_neg_orth=Yn_tr, gamma=hp["gamma"])
                fold_scores.append(_eval_projector_on_tasks(W_f, va_sub))
            mean_sc = float(np.mean(fold_scores)) if fold_scores else -1.0
            if mean_sc > best_score + 1e-9:
                best_score = mean_sc
                best_hp = dict(hp)
    else:
        best_score = base_cv

    Q_all, Yp_all, Yn_all, _ = _build_projection_targets(train_tasks)
    if "ridge" in method:
        W_final = fit_residual_ridge_matrix(Q_all, Yp_all, lam=best_hp["lam"], Y_neg_orth=Yn_all, gamma=best_hp["gamma"])
    else:
        W_final = fit_reg_procrustes_matrix(Q_all, Yp_all, alpha=best_hp["alpha"], Y_neg_orth=Yn_all, gamma=best_hp["gamma"])
    return RegionProjector(
        method=method,
        encoder=encoder,
        dim=dim,
        W=W_final,
        hyperparams=best_hp,
        cv_score=round(best_score, 5),
        baseline_cv_score=round(base_cv, 5),
    )


# ---------------------------------------------------------------------------
# Arm 1(b) & 1(c): Within-Task Closed-Form Ridge & Shrinkage LDA Scorers
# ---------------------------------------------------------------------------

def _standardize_fit(X_list: Sequence[np.ndarray], *, fallback_dim: int = 0) -> tuple[np.ndarray, np.ndarray]:
    non_empty = [np.asarray(x, dtype=np.float64) for x in X_list if np.asarray(x).size > 0]
    if not non_empty:
        return np.zeros(fallback_dim, dtype=np.float64), np.ones(fallback_dim, dtype=np.float64)
    X_all = np.concatenate(non_empty, axis=0)
    mean = X_all.mean(axis=0)
    std = X_all.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    return mean, std


def _standardize_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    Z = (np.asarray(X, dtype=np.float64) - mean) / std
    return np.clip(Z, -5.0, 5.0)


def fit_within_task_ridge(
    X_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
    w_list: Sequence[np.ndarray],
    *,
    lam: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form within-task centered ridge (exact pairwise-difference LTR, 0 SGD)."""
    mean, std = _standardize_fit(X_list)
    f_dim = mean.size
    Xc_parts: list[np.ndarray] = []
    yc_parts: list[np.ndarray] = []
    wc_parts: list[np.ndarray] = []

    for X_raw, y_raw, w_raw in zip(X_list, y_list, w_list, strict=True):
        if len(y_raw) < 2:
            continue
        Z = _standardize_apply(X_raw, mean, std)
        y = np.asarray(y_raw, dtype=np.float64)
        w = np.maximum(np.asarray(w_raw, dtype=np.float64), 1e-6)
        w = w / w.sum()
        # Weighted within-task centering eliminates per-task baseline offsets!
        z_bar = (Z * w[:, None]).sum(axis=0)
        y_bar = float((y * w).sum())
        Xc_parts.append(Z - z_bar)
        yc_parts.append(y - y_bar)
        wc_parts.append(w)

    if not Xc_parts:
        return np.zeros(f_dim, dtype=np.float64), mean, std

    Xc = np.concatenate(Xc_parts, axis=0)
    yc = np.concatenate(yc_parts, axis=0)
    wc = np.concatenate(wc_parts, axis=0)
    sw = np.sqrt(wc)
    Xw = Xc * sw[:, None]
    yw = yc * sw

    gram = Xw.T @ Xw
    scale = float(np.trace(gram)) / max(1, f_dim)
    if scale <= 1e-12:
        return np.zeros(f_dim, dtype=np.float64), mean, std
    gram.flat[:: f_dim + 1] += float(lam) * scale
    weights = np.linalg.solve(gram, Xw.T @ yw)
    return weights, mean, std


def fit_shrinkage_lda(
    X_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
    w_list: Sequence[np.ndarray],
    *,
    shrinkage: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form shrinkage Linear Discriminant Analysis (0 SGD)."""
    mean, std = _standardize_fit(X_list)
    f_dim = mean.size
    pos_rows, pos_w = [], []
    neg_rows, neg_w = [], []

    for X_raw, y_raw, w_raw in zip(X_list, y_list, w_list, strict=True):
        if len(y_raw) < 2:
            continue
        Z = _standardize_apply(X_raw, mean, std)
        y = np.asarray(y_raw, dtype=np.float64)
        w = np.maximum(np.asarray(w_raw, dtype=np.float64), 1e-6)
        w = w / w.sum()
        # Center per task first so LDA discriminates within-query relative feature contrast!
        # Require BOTH positive and negative classes within a task so single-class lists don't bias class means.
        pm = y > 0.0
        nm = ~pm
        if not (pm.any() and nm.any()):
            continue
        Z = Z - (Z * w[:, None]).sum(axis=0)
        pos_rows.append(Z[pm])
        pos_w.append(w[pm] / w[pm].sum())
        neg_rows.append(Z[nm])
        neg_w.append(w[nm] / w[nm].sum())

    if not pos_rows or not neg_rows:
        return np.zeros(f_dim, dtype=np.float64), mean, std

    Xp = np.concatenate(pos_rows, axis=0)
    wp = np.concatenate(pos_w, axis=0)
    wp = wp / wp.sum()
    Xn = np.concatenate(neg_rows, axis=0)
    wn = np.concatenate(neg_w, axis=0)
    wn = wn / wn.sum()

    mu_p = (Xp * wp[:, None]).sum(axis=0)
    mu_n = (Xn * wn[:, None]).sum(axis=0)
    diff = mu_p - mu_n

    Dp = Xp - mu_p
    Dn = Xn - mu_n
    cov_w = 0.5 * ((Dp * wp[:, None]).T @ Dp + (Dn * wn[:, None]).T @ Dn)
    diag_cov = np.diag(np.diag(cov_w))
    a = float(np.clip(shrinkage, 0.01, 1.0))
    cov_reg = (1.0 - a) * cov_w + a * diag_cov + 1e-3 * np.eye(f_dim, dtype=np.float64)
    w_lda = np.linalg.solve(cov_reg, diff)
    norm = float(np.linalg.norm(w_lda))
    if norm > 1e-12:
        w_lda = w_lda / norm
    return w_lda, mean, std


@dataclass
class LinearFeatureScorer:
    """Closed-form linear scorer (Ridge or Shrinkage LDA) with safe anchor blending."""

    method: str
    feature_names: tuple[str, ...]
    weights: np.ndarray  # (F,) float64
    mean: np.ndarray     # (F,) float64
    std: np.ndarray      # (F,) float64
    blend_eta: float     # 0.0 = pure anchor baseline, 1.0 = pure WSP linear score
    hyperparams: dict[str, Any]
    cv_score: float = 0.0
    baseline_cv_score: float = 0.0

    def score_raw(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)
        Z = _standardize_apply(X, self.mean, self.std)
        return Z @ self.weights

    def score(self, X: np.ndarray, anchor_scores: np.ndarray | None = None) -> np.ndarray:
        raw = self.score_raw(X)
        if anchor_scores is None or self.blend_eta >= 1.0 - 1e-9:
            return raw
        if self.blend_eta <= 1e-9:
            return np.asarray(anchor_scores, dtype=np.float64)
        return (1.0 - self.blend_eta) * _zscore_1d(anchor_scores) + self.blend_eta * _zscore_1d(raw)

    def top_feature_weights(self, k: int = 8) -> list[dict[str, Any]]:
        order = np.argsort(-np.abs(self.weights))[:k]
        return [
            {"feature": self.feature_names[int(i)], "weight": round(float(self.weights[int(i)]), 4)}
            for i in order
        ]


def _make_sample_weights(
    y: np.ndarray,
    hard_neg: np.ndarray | None = None,
    *,
    hard_neg_mult: float = 2.0,
) -> np.ndarray:
    """Balance positive vs negative mass per task while upweighting shown-but-useless hard negatives."""
    y_arr = np.asarray(y, dtype=np.float64)
    pos = y_arr > 0.0
    neg = ~pos
    w = np.ones_like(y_arr, dtype=np.float64)
    if hard_neg is not None:
        hn = (np.asarray(hard_neg, dtype=np.float64) > 0.0) & neg
        w[hn] = float(hard_neg_mult)
    if pos.any() and neg.any():
        w[pos] = (y_arr[pos] / y_arr[pos].sum()) * 0.5
        w[neg] = (w[neg] / w[neg].sum()) * 0.5
    return w


def _eval_region_scorer_on_tasks(
    scorer: LinearFeatureScorer,
    tasks_data: Sequence[Mapping[str, Any]],
) -> float:
    vals: list[float] = []
    for td in tasks_data:
        X = td["X_reg"]
        cand_ids = td["cand_r_ids"]
        if len(cand_ids) == 0 or not td["pos_weights_map"]:
            continue
        sc = scorer.score(X, anchor_scores=td["anchor_reg_scores"])
        order = strict_argsort_desc(sc, tie_breaker=td["anchor_reg_scores"])
        ranked = [int(cand_ids[i]) for i in order]
        m = compute_ranking_metrics(
            ranked,
            td["pos_weights_map"],
            hard_neg_ids=td.get("shown_neg_ids", ()),
            ks=(3, 4, 5),
            total_positives_override=len(td["pos_weights_map"]),
        )
        vals.append(0.40 * m["recall@3"] + 0.30 * m["ndcg@5"] + 0.30 * m["mrr"])
    return float(np.mean(vals)) if vals else 0.0


def fit_region_scorer(
    train_tasks: Sequence[Mapping[str, Any]],
    *,
    method: str = "within_task_ridge",
    feature_names: tuple[str, ...] = REGION_FEATURE_NAMES,
    hard_neg_mult: float = 2.0,
    allow_eta_zero: bool = True,
    inner_group_key: str = "question_sig",
    seed: int = DEFAULT_SEED,
) -> LinearFeatureScorer:
    """Fit Arm 1(b) closed-form region scorer with strictly inner group-CV over regularization & blend."""
    f_dim = len(feature_names)
    if not train_tasks:
        return LinearFeatureScorer(
            method=method,
            feature_names=feature_names,
            weights=np.zeros(f_dim),
            mean=np.zeros(f_dim),
            std=np.ones(f_dim),
            blend_eta=0.0,
            hyperparams={},
        )

    X_all = [t["X_reg"] for t in train_tasks if len(t["cand_r_ids"]) >= 2]
    y_all = [t["y_reg_pos"] for t in train_tasks if len(t["cand_r_ids"]) >= 2]
    w_all = [
        _make_sample_weights(t["y_reg_pos"], t.get("y_reg_shown_neg"), hard_neg_mult=hard_neg_mult)
        for t in train_tasks
        if len(t["cand_r_ids"]) >= 2
    ]

    if not X_all:
        return LinearFeatureScorer(
            method=method,
            feature_names=feature_names,
            weights=np.zeros(f_dim),
            mean=np.zeros(f_dim),
            std=np.ones(f_dim),
            blend_eta=0.0,
            hyperparams={},
        )

    if method == "random_weights":
        mean, std = _standardize_fit(X_all, fallback_dim=f_dim)
        rng = np.random.default_rng(seed + 77)
        w_rand = rng.standard_normal(f_dim)
        w_rand /= max(float(np.linalg.norm(w_rand)), 1e-8)
        return LinearFeatureScorer(
            method=method,
            feature_names=feature_names,
            weights=w_rand,
            mean=mean,
            std=std,
            blend_eta=1.0,
            hyperparams={"seed": seed + 77},
        )

    if method == "shuffled_labels":
        rng = np.random.default_rng(seed + 91)
        y_shuf = [rng.permutation(y) for y in y_all]
        w_shuf = [_make_sample_weights(y, None) for y in y_shuf]
        weights, mean, std = fit_within_task_ridge(X_all, y_shuf, w_shuf, lam=10.0)
        return LinearFeatureScorer(
            method=method,
            feature_names=feature_names,
            weights=weights,
            mean=mean,
            std=std,
            blend_eta=0.5,
            hyperparams={"lam": 10.0, "shuffled": True},
        )

    # Inner Leave-One-Group-Out CV strictly grouped by inner_group_key (zero inner leakage!)
    uniq_groups = sorted({_inner_group_value(t, inner_group_key) for t in train_tasks})
    n_inner = min(5, len(uniq_groups))
    group_to_f = {g: i % n_inner for i, g in enumerate(uniq_groups)}

    # Baseline anchor CV score (eta = 0)
    zero_scorer = LinearFeatureScorer(
        method="anchor",
        feature_names=feature_names,
        weights=np.zeros(f_dim),
        mean=np.zeros(f_dim),
        std=np.ones(f_dim),
        blend_eta=0.0,
        hyperparams={},
    )
    base_cv = _eval_region_scorer_on_tasks(zero_scorer, train_tasks)

    eta_grid = (0.0, 0.20, 0.40, 0.65, 0.85, 1.0) if allow_eta_zero else (0.20, 0.40, 0.65, 0.85, 1.0)
    if method in {"within_task_ridge", "ridge_pure"}:
        reg_grid = (0.5, 2.0, 5.0, 15.0, 50.0, 150.0)
        etas = (1.0,) if method == "ridge_pure" else eta_grid
    elif method in {"shrinkage_lda", "lda_pure"}:
        reg_grid = (0.1, 0.3, 0.5, 0.75, 0.95)
        etas = (1.0,) if method == "lda_pure" else eta_grid
    else:
        raise ValueError(f"Unknown region scorer method: {method!r}")

    best_reg = reg_grid[len(reg_grid) // 2]
    best_eta = etas[0]
    best_cv = -1.0

    if n_inner >= 2:
        for reg_val in reg_grid:
            # Fit inner fold weights ONCE per reg_val, then evaluate all blend etas cleanly!
            fold_models: list[tuple[np.ndarray, np.ndarray, np.ndarray, list[Mapping[str, Any]]]] = []
            for f in range(n_inner):
                tr_sub = [t for t in train_tasks if group_to_f[_inner_group_value(t, inner_group_key)] != f and len(t["cand_r_ids"]) >= 2]
                va_sub = [t for t in train_tasks if group_to_f[_inner_group_value(t, inner_group_key)] == f]
                if not tr_sub or not va_sub:
                    continue
                X_tr = [t["X_reg"] for t in tr_sub]
                y_tr = [t["y_reg_pos"] for t in tr_sub]
                w_tr = [_make_sample_weights(t["y_reg_pos"], t.get("y_reg_shown_neg"), hard_neg_mult=hard_neg_mult) for t in tr_sub]
                if "ridge" in method:
                    wf, mf, sf = fit_within_task_ridge(X_tr, y_tr, w_tr, lam=reg_val)
                else:
                    wf, mf, sf = fit_shrinkage_lda(X_tr, y_tr, w_tr, shrinkage=reg_val)
                fold_models.append((wf, mf, sf, va_sub))

            for eta in etas:
                scores_f = []
                for wf, mf, sf, va_sub in fold_models:
                    sc_obj = LinearFeatureScorer(
                        method=method,
                        feature_names=feature_names,
                        weights=wf,
                        mean=mf,
                        std=sf,
                        blend_eta=eta,
                        hyperparams={},
                    )
                    scores_f.append(_eval_region_scorer_on_tasks(sc_obj, va_sub))
                mean_sc = float(np.mean(scores_f)) if scores_f else -1.0
                if mean_sc > best_cv + 1e-9:
                    best_cv = mean_sc
                    best_reg = reg_val
                    best_eta = eta
    else:
        best_cv = base_cv

    if "ridge" in method:
        weights, mean, std = fit_within_task_ridge(X_all, y_all, w_all, lam=best_reg)
        hp = {"lam": best_reg, "hard_neg_mult": hard_neg_mult, "blend_eta": best_eta}
    else:
        weights, mean, std = fit_shrinkage_lda(X_all, y_all, w_all, shrinkage=best_reg)
        hp = {"shrinkage": best_reg, "hard_neg_mult": hard_neg_mult, "blend_eta": best_eta}

    return LinearFeatureScorer(
        method=method,
        feature_names=feature_names,
        weights=weights,
        mean=mean,
        std=std,
        blend_eta=float(best_eta),
        hyperparams=hp,
        cv_score=round(best_cv, 5),
        baseline_cv_score=round(base_cv, 5),
    )


# ---------------------------------------------------------------------------
# Arm 1(c): Closed-Form Term Selector + MMR Diversity Selection
# ---------------------------------------------------------------------------

def _terms_lexically_redundant(key_a: str, key_b: str) -> bool:
    """True when two normalized terms are identical or one is a whole-token phrase inside the other."""
    if not key_a or not key_b:
        return False
    if key_a == key_b:
        return True
    toks_a = key_a.split()
    toks_b = key_b.split()
    if len(toks_a) <= len(toks_b):
        shorter, longer = key_a, f" {key_b} "
        if len(shorter) >= 3 and f" {shorter} " in longer:
            return True
    else:
        shorter, longer = key_b, f" {key_a} "
        if len(shorter) >= 3 and f" {shorter} " in longer:
            return True
    return False


def select_diverse_terms(
    terms: Sequence[str],
    scores: np.ndarray,
    proto_vecs: np.ndarray | None = None,
    *,
    max_terms: int = 8,
    mmr_lambda: float = 0.80,
    max_proto_cos: float = 0.94,
) -> list[int]:
    """Select diverse top-K term indices with token-boundary dedup + exact cosine MMR."""
    n = len(terms)
    if n == 0:
        return []
    sc = _zscore_1d(np.asarray(scores, dtype=np.float64))
    unit_protos: np.ndarray | None = None
    norms = np.zeros(n, dtype=np.float64)
    if proto_vecs is not None and proto_vecs.shape[0] == n:
        pv = np.asarray(proto_vecs, dtype=np.float64)
        norms = np.linalg.norm(pv, axis=1)
        safe_n = np.where(norms > 1e-6, norms, 1.0)
        unit_protos = pv / safe_n[:, None]

    selected: list[int] = []
    selected_keys: list[str] = []
    remaining = list(range(n))

    while remaining and len(selected) < max_terms:
        # Prefer strictly non-redundant candidates; only fall back to redundant candidates if pool is exhausted.
        non_dup = [
            i for i in remaining
            if not any(_terms_lexically_redundant(normalize_term_key(terms[i]), sk) for sk in selected_keys)
        ]
        pool = non_dup if non_dup else remaining
        best_idx = -1
        best_val = -1e18
        for i in pool:
            sim_pen = 0.0
            dup_pen = 0.0 if pool is non_dup else 6.0
            if selected and unit_protos is not None and norms[i] > 1e-6:
                max_sim = max(
                    (float(np.dot(unit_protos[i], unit_protos[j])) for j in selected if norms[j] > 1e-6),
                    default=0.0,
                )
                if max_sim > max_proto_cos:
                    dup_pen = max(dup_pen, 1.5)
                sim_pen = max(0.0, max_sim)
            val = mmr_lambda * sc[i] - (1.0 - mmr_lambda) * sim_pen - dup_pen
            if val > best_val or (abs(val - best_val) <= 1e-12 and i < best_idx):
                best_val = val
                best_idx = i
        if best_idx < 0:
            break
        selected.append(best_idx)
        selected_keys.append(normalize_term_key(terms[best_idx]))
        remaining.remove(best_idx)
    return selected


def _eval_term_scorer_on_tasks(
    scorer: LinearFeatureScorer,
    tasks_data: Sequence[Mapping[str, Any]],
) -> float:
    vals: list[float] = []
    for td in tasks_data:
        X = td["X_terms"]
        y = td["y_term_useful"]
        if X.shape[0] == 0 or not (y > 0.0).any():
            continue
        sc = scorer.score(X, anchor_scores=td["heur_term_scores"])
        order = strict_argsort_desc(sc, tie_breaker=td["heur_term_scores"])
        pos_map = {int(i): float(y[i]) for i in range(len(y)) if y[i] > 0.0}
        m = compute_ranking_metrics(order.tolist(), pos_map, ks=(5, 8))
        vals.append(0.5 * m["ndcg@8"] + 0.5 * m["precision@8"])
    return float(np.mean(vals)) if vals else 0.0


def fit_term_selector(
    train_tasks: Sequence[Mapping[str, Any]],
    *,
    method: str = "within_task_ridge",
    feature_names: tuple[str, ...] = TERM_FEATURE_NAMES,
    novel_bonus: float = 0.5,
    allow_eta_zero: bool = True,
    inner_group_key: str = "question_sig",
    seed: int = DEFAULT_SEED,
) -> LinearFeatureScorer:
    """Fit Arm 1(c) closed-form corpus vocabulary term selector (0 SGD)."""
    f_dim = len(feature_names)
    valid = [t for t in train_tasks if t["X_terms"].shape[0] >= 2 and (t["y_term_useful"] > 0.0).any()]
    if not valid:
        return LinearFeatureScorer(
            method=method,
            feature_names=feature_names,
            weights=np.zeros(f_dim),
            mean=np.zeros(f_dim),
            std=np.ones(f_dim),
            blend_eta=0.0,
            hyperparams={},
        )

    def _target(t: Mapping[str, Any]) -> np.ndarray:
        return np.asarray(t["y_term_useful"], dtype=np.float64) + float(novel_bonus) * np.asarray(
            t["y_term_novel_useful"], dtype=np.float64
        )

    X_all = [t["X_terms"] for t in valid]
    y_all = [_target(t) for t in valid]
    w_all = [_make_sample_weights(y, None) for y in y_all]

    if method == "shuffled_labels":
        rng = np.random.default_rng(seed + 131)
        y_shuf = [rng.permutation(y) for y in y_all]
        w_shuf = [_make_sample_weights(y, None) for y in y_shuf]
        weights, mean, std = fit_within_task_ridge(X_all, y_shuf, w_shuf, lam=10.0)
        return LinearFeatureScorer(
            method=method,
            feature_names=feature_names,
            weights=weights,
            mean=mean,
            std=std,
            blend_eta=1.0,
            hyperparams={"lam": 10.0, "shuffled": True},
        )

    uniq_groups = sorted({_inner_group_value(t, inner_group_key) for t in valid})
    n_inner = min(5, len(uniq_groups))
    group_to_f = {g: i % n_inner for i, g in enumerate(uniq_groups)}

    zero_sc = LinearFeatureScorer(
        method="heuristic",
        feature_names=feature_names,
        weights=np.zeros(f_dim),
        mean=np.zeros(f_dim),
        std=np.ones(f_dim),
        blend_eta=0.0,
        hyperparams={},
    )
    base_cv = _eval_term_scorer_on_tasks(zero_sc, valid)

    eta_grid = (0.0, 0.25, 0.50, 0.75, 1.0) if allow_eta_zero else (0.25, 0.50, 0.75, 1.0)
    if method in {"within_task_ridge", "ridge_pure"}:
        reg_grid = (0.5, 2.0, 5.0, 15.0, 50.0, 150.0)
        etas = (1.0,) if method == "ridge_pure" else eta_grid
    elif method in {"shrinkage_lda", "lda_pure"}:
        reg_grid = (0.1, 0.3, 0.5, 0.75, 0.95)
        etas = (1.0,) if method == "lda_pure" else eta_grid
    else:
        raise ValueError(f"Unknown term selector method: {method!r}")

    best_reg = reg_grid[len(reg_grid) // 2]
    best_eta = etas[-1]
    best_cv = -1.0

    if n_inner >= 2:
        for reg_val in reg_grid:
            fold_models = []
            for f in range(n_inner):
                tr_sub = [t for t in valid if group_to_f[_inner_group_value(t, inner_group_key)] != f]
                va_sub = [t for t in valid if group_to_f[_inner_group_value(t, inner_group_key)] == f]
                if not tr_sub or not va_sub:
                    continue
                X_tr = [t["X_terms"] for t in tr_sub]
                y_tr = [_target(t) for t in tr_sub]
                w_tr = [_make_sample_weights(y, None) for y in y_tr]
                if "ridge" in method:
                    wf, mf, sf = fit_within_task_ridge(X_tr, y_tr, w_tr, lam=reg_val)
                else:
                    wf, mf, sf = fit_shrinkage_lda(X_tr, y_tr, w_tr, shrinkage=reg_val)
                fold_models.append((wf, mf, sf, va_sub))
            for eta in etas:
                sc_list = []
                for wf, mf, sf, va_sub in fold_models:
                    obj = LinearFeatureScorer(
                        method=method,
                        feature_names=feature_names,
                        weights=wf,
                        mean=mf,
                        std=sf,
                        blend_eta=eta,
                        hyperparams={},
                    )
                    sc_list.append(_eval_term_scorer_on_tasks(obj, va_sub))
                mean_sc = float(np.mean(sc_list)) if sc_list else -1.0
                if mean_sc > best_cv + 1e-9:
                    best_cv = mean_sc
                    best_reg = reg_val
                    best_eta = eta
    else:
        best_cv = base_cv

    if "ridge" in method:
        weights, mean, std = fit_within_task_ridge(X_all, y_all, w_all, lam=best_reg)
        hp = {"lam": best_reg, "novel_bonus": novel_bonus, "blend_eta": best_eta}
    else:
        weights, mean, std = fit_shrinkage_lda(X_all, y_all, w_all, shrinkage=best_reg)
        hp = {"shrinkage": best_reg, "novel_bonus": novel_bonus, "blend_eta": best_eta}

    return LinearFeatureScorer(
        method=method,
        feature_names=feature_names,
        weights=weights,
        mean=mean,
        std=std,
        blend_eta=float(best_eta),
        hyperparams=hp,
        cv_score=round(best_cv, 5),
        baseline_cv_score=round(base_cv, 5),
    )
