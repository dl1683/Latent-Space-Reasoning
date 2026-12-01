"""Frozen zero-leakage offline evaluator for Arm 1 (Zero-SGD WSP) map-improvement components.

Subcommands:
  prepare - Build (or verify) the loop-log supervision dataset and write A/atlas/learn/FREEZE.json
            pinning SHA-256 digests of all code, dataset files, and log receipts BEFORE scoring.
  run     - Verify FREEZE.json and run all Arm 1 models + controls across three leak-free splits:
              (1) Task-Disjoint 5-Fold GroupKFold (grouped by question_sig)
              (2) Cited-Document-Cluster Disjoint GroupKFold (zero shared cited docs across folds)
              (3) Leave-One-Corpus-Family-Out (LOCO across corpus families)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from time import monotonic
from typing import Any, Mapping, Sequence

import numpy as np

from ..encoders import l2_normalize_np
from ..safety import atomic_write_json, file_sha256, read_json, utc_now
from .dataset import (
    DEFAULT_E2E_ROOT,
    DEFAULT_LEARN_DATA,
    build_dataset,
    load_dataset,
    verify_split_leakage,
)
from .features import REGION_FEATURE_NAMES, TERM_FEATURE_NAMES
from .wsp import (
    DEFAULT_SEED,
    LinearFeatureScorer,
    RegionProjector,
    compute_ranking_metrics,
    fit_region_projector,
    fit_region_scorer,
    fit_term_selector,
    make_random_orthogonal_matched,
    select_diverse_terms,
    strict_argsort_desc,
)

HERE = Path(__file__).resolve().parent
FREEZE_PATH = HERE / "FREEZE.json"
DEFAULT_DATASET_DIR = DEFAULT_LEARN_DATA / "datasets" / "v1"
DEFAULT_RESULT_PATH = DEFAULT_LEARN_DATA / "eval_offline_result.json"

_IDX_WSP_PROJ_COS = REGION_FEATURE_NAMES.index("wsp_proj_cos")
_IDX_WSP_PROJ_Z = REGION_FEATURE_NAMES.index("wsp_proj_cos_z")
_IDX_WSP_PROJ_DELTA = REGION_FEATURE_NAMES.index("wsp_proj_delta")
_IDX_CENTROID_COS = REGION_FEATURE_NAMES.index("centroid_cos")

_IDX_TERM_IDF = TERM_FEATURE_NAMES.index("env_idf")
_IDX_TERM_LAT_COS = TERM_FEATURE_NAMES.index("term_latent_cos")
_IDX_TERM_WSP_COS = TERM_FEATURE_NAMES.index("term_wsp_cos")
_IDX_TERM_WSP_Z = TERM_FEATURE_NAMES.index("term_wsp_cos_z")


def _zscore(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.size <= 1:
        return np.zeros_like(a)
    sd = float(np.std(a))
    if sd <= 1e-8:
        return np.zeros_like(a)
    return (a - float(np.mean(a))) / sd


def _sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return float(min(1.0, 2.0 * tail))


def _paired_wtl(vals_a: Sequence[float], vals_b: Sequence[float], eps: float = 1e-9) -> dict[str, Any]:
    w = t = l = 0
    diffs = []
    for a, b in zip(vals_a, vals_b, strict=True):
        d = float(a) - float(b)
        diffs.append(d)
        if d > eps:
            w += 1
        elif d < -eps:
            l += 1
        else:
            t += 1
    return {
        "wins": w,
        "ties": t,
        "losses": l,
        "mean_delta": round(float(np.mean(diffs)) if diffs else 0.0, 4),
        "sign_test_p": round(_sign_test_p(w, l), 4),
    }


def hydrate_supervised_tasks(
    meta: Mapping[str, Any], arrays: Mapping[str, np.ndarray]
) -> list[dict[str, Any]]:
    """Unpack supervised tasks with their arrays ready for zero-leakage CV evaluation."""
    hydrated: list[dict[str, Any]] = []
    for t in meta["tasks"]:
        if not t.get("has_supervision"):
            continue
        p = t["prefix"]
        akey = t.get("atlas_array_key") or f"{t['atlas_key']}_{t.get('requested_pin') or 'head'}"
        base_scores = arrays[f"{p}_base_reg_scores"].astype(np.float64)
        p_hits = arrays[f"{p}_base_phrasing_hits"].astype(np.float64)
        # Exact lexicographic baseline rank score matching A/atlas/core.py::map_many!
        anchor_reg_scores = p_hits * 10.0 + base_scores
        pos_w_map = {int(k): float(v) for k, v in (t.get("pos_region_weights") or {}).items()}
        hydrated.append(
            {
                "task_idx": int(t["task_idx"]),
                "canonical_task_id": str(t["canonical_task_id"]),
                "corpus_family": str(t["corpus_family"]),
                "encoder": str(t["encoder"]),
                "dim": int(t["dim"]),
                "question": str(t["question"]),
                "question_sig": str(t["question_sig"]),
                "phrasings": [str(q) for q in (t.get("phrasings") or ())],
                "pos_doc_ids": [str(d) for d in (t.get("pos_doc_ids") or ())],
                "doc_cluster_id": str(t.get("doc_cluster_id") or t["question_sig"]),
                "task_fold": int(t["task_fold"]),
                "doc_cluster_fold": int(t["doc_cluster_fold"]),
                "loco_fold": str(t["loco_fold"]),
                "q_mean": arrays[f"{p}_q_mean"].astype(np.float32),
                "q_question": arrays[f"{p}_q_question"].astype(np.float32),
                "X_reg": arrays[f"{p}_X_reg"].astype(np.float64),
                "cand_r_ids": arrays[f"{p}_cand_r_ids"].astype(np.int32),
                "cand_centroids": arrays[f"{p}_cand_centroids"].astype(np.float32),
                "y_reg_pos": arrays[f"{p}_y_reg_pos"].astype(np.float32),
                "y_reg_weight": arrays[f"{p}_y_reg_weight"].astype(np.float32),
                "y_reg_shown_neg": arrays[f"{p}_y_reg_shown_neg"].astype(np.float32),
                "base_reg_scores": base_scores,
                "base_phrasing_hits": p_hits,
                "anchor_reg_scores": anchor_reg_scores,
                "pos_r_ids": arrays[f"{p}_pos_r_ids"].astype(np.int32),
                "pos_centroids": arrays[f"{p}_pos_centroids"].astype(np.float32),
                "pos_weights": arrays[f"{p}_pos_weights"].astype(np.float32),
                "pos_weights_map": pos_w_map,
                "shown_neg_ids": [int(x) for x in (t.get("shown_neg_region_ids") or ())],
                "neg_centroids": arrays[f"{p}_neg_centroids"].astype(np.float32),
                "all_fine_centroids": arrays[f"atlas_{akey}_centroids"].astype(np.float32),
                "all_fine_counts": arrays[f"atlas_{akey}_counts"].astype(np.int64),
                "cand_terms": list(t.get("cand_terms") or ()),
                "X_terms": arrays[f"{p}_X_terms"].astype(np.float64),
                "term_protos": arrays[f"{p}_term_protos"].astype(np.float32),
                "y_term_cited": arrays[f"{p}_y_term_cited"].astype(np.float32),
                "y_term_followup": arrays[f"{p}_y_term_followup"].astype(np.float32),
                "y_term_useful": arrays[f"{p}_y_term_useful"].astype(np.float32),
                "y_term_novel_useful": arrays[f"{p}_y_term_novel_useful"].astype(np.float32),
                "heur_term_scores": arrays[f"{p}_heur_term_scores"].astype(np.float64),
            }
        )
    return hydrated


def _inject_projector_features(
    tasks: Sequence[Mapping[str, Any]],
    proj_by_encoder: Mapping[str, RegionProjector],
) -> list[dict[str, Any]]:
    """Return shallow copies of tasks with WSP projector cosine features updated cleanly (no mutation)."""
    out: list[dict[str, Any]] = []
    for t in tasks:
        t_copy = dict(t)
        proj = proj_by_encoder.get(str(t["encoder"]))
        if proj is not None and proj.dim == int(t["dim"]):
            qp = proj.project(t["q_mean"])
            X_r = np.array(t["X_reg"], dtype=np.float64, copy=True)
            if X_r.shape[0] > 0:
                p_cos = (t["cand_centroids"] @ qp).astype(np.float64)
                X_r[:, _IDX_WSP_PROJ_COS] = p_cos
                X_r[:, _IDX_WSP_PROJ_Z] = _zscore(p_cos)
                X_r[:, _IDX_WSP_PROJ_DELTA] = p_cos - X_r[:, _IDX_CENTROID_COS]
            t_copy["X_reg"] = X_r

            X_t = np.array(t["X_terms"], dtype=np.float64, copy=True)
            if X_t.shape[0] > 0:
                protos = t["term_protos"]
                norms = np.linalg.norm(protos, axis=1)
                wsp_tc = np.where(norms > 1e-6, (protos @ qp).astype(np.float64), 0.0)
                X_t[:, _IDX_TERM_WSP_COS] = wsp_tc
                X_t[:, _IDX_TERM_WSP_Z] = _zscore(wsp_tc)
            t_copy["X_terms"] = X_t
        out.append(t_copy)
    return out


def _aggregate_metric_rows(rows: Sequence[Mapping[str, float]], keys: Sequence[str]) -> dict[str, float]:
    if not rows:
        return {k: 0.0 for k in keys}
    out = {}
    for k in keys:
        if k == "hard_neg_beat":
            valid = [r[k] for r in rows if r.get("has_hard_neg", 0.0) > 0.5]
            out[k] = round(float(np.mean(valid)) if valid else 0.0, 4)
            out["hard_neg_n"] = len(valid)
        else:
            out[k] = round(float(np.mean([r[k] for r in rows])), 4)
    return out


# ---------------------------------------------------------------------------
# Arm 1(a) Evaluation: Full-Atlas Centroid Ranking (rescues outside top-24!)
# ---------------------------------------------------------------------------

def _inner_group_key_for_fold(fold_key: str) -> str:
    if fold_key == "doc_cluster_fold":
        return "doc_cluster_id"
    if fold_key == "loco_fold":
        return "corpus_family"
    return "question_sig"


def evaluate_arm1a_projectors(
    tasks: Sequence[Mapping[str, Any]],
    *,
    fold_key: str,
    encoder_filter: str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate Arm 1(a) closed-form query->region vector projectors on FULL Atlas fine centroids."""
    from hashlib import sha256 as _sha256

    sub = [t for t in tasks if (encoder_filter is None or t["encoder"] == encoder_filter)]
    if not sub:
        return {"n_tasks": 0, "arms": {}}
    igk = _inner_group_key_for_fold(fold_key)

    methods = (
        "identity",
        "residual_ridge",
        "contrastive_ridge",
        "reg_procrustes",
        "contrastive_procrustes",
        "random_orthogonal",
        "shuffled_procrustes",
        "shuffled_ridge",
    )
    folds = sorted({t[fold_key] for t in sub})
    per_arm_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    per_arm_tids: dict[str, list[str]] = defaultdict(list)
    fold_hps: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for f in folds:
        va = [t for t in sub if t[fold_key] == f]
        tr = [t for t in sub if t[fold_key] != f]
        if not va or not tr:
            continue
        # Fit strictly per encoder within training fold!
        enc_groups_tr: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for t in tr:
            enc_groups_tr[str(t["encoder"])].append(t)

        fitted: dict[tuple[str, str], RegionProjector] = {}
        f_off = int(_sha256(str(f).encode("utf-8")).hexdigest()[:8], 16) % 10000
        for enc_name, enc_tr in enc_groups_tr.items():
            dim = int(enc_tr[0]["dim"])
            for m in ("identity", "residual_ridge", "contrastive_ridge", "reg_procrustes", "contrastive_procrustes", "shuffled_procrustes", "shuffled_ridge"):
                proj = fit_region_projector(enc_tr, method=m, encoder=enc_name, dim=dim, inner_group_key=igk, seed=seed)
                fitted[(m, enc_name)] = proj
                fold_hps[f"{m}:{enc_name}"].append(proj.hyperparams)
            # Matched-displacement random orthogonal control vs reg_procrustes!
            ref_p = fitted[("reg_procrustes", enc_name)]
            R_rand = make_random_orthogonal_matched(ref_p.W, seed=seed + f_off)
            fitted[("random_orthogonal", enc_name)] = RegionProjector(
                method="random_orthogonal", encoder=enc_name, dim=dim, W=R_rand, hyperparams={"matched_to": "reg_procrustes"}
            )

        for t in va:
            enc_name = str(t["encoder"])
            dim = int(t["dim"])
            centroids = t["all_fine_centroids"]
            counts = t["all_fine_counts"]
            active_r = np.flatnonzero(counts > 0)
            for m in methods:
                # Never drop unseen-encoder rows: fall back cleanly to identity (matches runtime policy!).
                proj = fitted.get((m, enc_name)) or RegionProjector(
                    method="identity", encoder=enc_name, dim=dim, W=np.eye(dim, dtype=np.float32), hyperparams={}
                )
                sims = proj.score_centroids(t["q_mean"], centroids[active_r])
                order = strict_argsort_desc(sims)
                ranked_r = active_r[order].tolist()
                metrics = compute_ranking_metrics(
                    ranked_r,
                    t["pos_weights_map"],
                    hard_neg_ids=t["shown_neg_ids"],
                    ks=(1, 3, 4, 5, 10),
                    total_positives_override=len(t["pos_weights_map"]),
                )
                per_arm_rows[m].append(metrics)
                per_arm_tids[m].append(t["canonical_task_id"])

    metric_keys = ("recall@1", "recall@3", "recall@4", "recall@5", "recall@10", "ndcg@5", "mrr", "map", "hard_neg_beat")
    base_rows = per_arm_rows.get("identity", [])
    summary: dict[str, Any] = {}
    for m in methods:
        rows = per_arm_rows.get(m, [])
        agg = _aggregate_metric_rows(rows, metric_keys)
        if m != "identity" and len(rows) == len(base_rows) and rows:
            agg["paired_vs_identity_r5"] = _paired_wtl([r["recall@5"] for r in rows], [r["recall@5"] for r in base_rows])
            agg["paired_vs_identity_ndcg5"] = _paired_wtl([r["ndcg@5"] for r in rows], [r["ndcg@5"] for r in base_rows])
            agg["paired_vs_identity_mrr"] = _paired_wtl([r["mrr"] for r in rows], [r["mrr"] for r in base_rows])
        summary[m] = agg

    return {
        "split": fold_key,
        "encoder_filter": encoder_filter,
        "n_tasks_evaluated": len(base_rows),
        "arms": summary,
        "hyperparams_by_fold": dict(fold_hps),
    }


# ---------------------------------------------------------------------------
# Arm 1(b) Evaluation: Region Usefulness Scorer (over strictly query-derived candidates)
# ---------------------------------------------------------------------------

def evaluate_arm1b_scorers(
    tasks: Sequence[Mapping[str, Any]],
    *,
    fold_key: str,
    include_oof_projector: bool = False,
    projector_method: str = "contrastive_ridge",
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate Arm 1(b) closed-form region scorers + controls strictly out-of-fold."""
    methods = (
        "atlas_baseline",
        "atlas_score_only",
        "centroid_only",
        "within_task_ridge",
        "ridge_pure",
        "shrinkage_lda",
        "lda_pure",
        "random_weights",
        "shuffled_labels",
    )
    folds = sorted({t[fold_key] for t in tasks})
    per_arm_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    per_family_rows: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    fold_info: list[dict[str, Any]] = []

    igk = _inner_group_key_for_fold(fold_key)
    for f in folds:
        va_raw = [t for t in tasks if t[fold_key] == f]
        tr_raw = [t for t in tasks if t[fold_key] != f]
        if not va_raw or not tr_raw:
            continue

        if include_oof_projector:
            # Strict OOF stacking inside tr_raw grouped by igk so Arm 1(b) NEVER sees in-sample Arm 1(a) features!
            uniq_g = sorted({str(t.get(igk) or t["question_sig"]) for t in tr_raw})
            n_in = min(4, len(uniq_g))
            g2f = {g: i % n_in for i, g in enumerate(uniq_g)}
            tr_stacked: list[dict[str, Any]] = []
            for inf in range(n_in):
                in_tr = [t for t in tr_raw if g2f[str(t.get(igk) or t["question_sig"])] != inf]
                in_va = [t for t in tr_raw if g2f[str(t.get(igk) or t["question_sig"])] == inf]
                in_projs: dict[str, RegionProjector] = {}
                for enc_name in sorted({str(t["encoder"]) for t in in_tr}):
                    e_tr = [t for t in in_tr if str(t["encoder"]) == enc_name]
                    in_projs[enc_name] = fit_region_projector(
                        e_tr, method=projector_method, encoder=enc_name, dim=int(e_tr[0]["dim"]), inner_group_key=igk, seed=seed
                    )
                tr_stacked.extend(_inject_projector_features(in_va, in_projs))
            # Outer test fold uses projector fitted on all of tr_raw.
            out_projs: dict[str, RegionProjector] = {}
            for enc_name in sorted({str(t["encoder"]) for t in tr_raw}):
                e_tr = [t for t in tr_raw if str(t["encoder"]) == enc_name]
                out_projs[enc_name] = fit_region_projector(
                    e_tr, method=projector_method, encoder=enc_name, dim=int(e_tr[0]["dim"]), inner_group_key=igk, seed=seed
                )
            tr = tr_stacked
            va = _inject_projector_features(va_raw, out_projs)
        else:
            tr = list(tr_raw)
            va = list(va_raw)

        scorers: dict[str, LinearFeatureScorer] = {}
        for m in ("within_task_ridge", "ridge_pure", "shrinkage_lda", "lda_pure", "random_weights", "shuffled_labels"):
            scorers[m] = fit_region_scorer(tr, method=m, allow_eta_zero=True, inner_group_key=igk, seed=seed)

        fold_info.append(
            {
                "fold": str(f),
                "n_train": len(tr),
                "n_val": len(va),
                "ridge_hp": scorers["within_task_ridge"].hyperparams,
                "lda_hp": scorers["shrinkage_lda"].hyperparams,
            }
        )

        for t in va:
            cand_ids = t["cand_r_ids"]
            if len(cand_ids) == 0:
                continue
            for m in methods:
                if m == "atlas_baseline":
                    sc = t["anchor_reg_scores"]
                    tb = t["base_reg_scores"]
                elif m == "atlas_score_only":
                    sc = t["base_reg_scores"]
                    tb = t["anchor_reg_scores"]
                elif m == "centroid_only":
                    sc = t["X_reg"][:, _IDX_CENTROID_COS]
                    tb = t["anchor_reg_scores"]
                else:
                    sc = scorers[m].score(t["X_reg"], anchor_scores=t["anchor_reg_scores"])
                    tb = t["anchor_reg_scores"]
                order = strict_argsort_desc(sc, tie_breaker=tb)
                ranked = [int(cand_ids[i]) for i in order]
                metrics = compute_ranking_metrics(
                    ranked,
                    t["pos_weights_map"],
                    hard_neg_ids=t["shown_neg_ids"],
                    ks=(1, 3, 4, 5),
                    total_positives_override=len(t["pos_weights_map"]),
                )
                per_arm_rows[m].append(metrics)
                per_family_rows[(m, str(t["corpus_family"]))].append(metrics)

    metric_keys = ("recall@1", "recall@3", "recall@4", "recall@5", "ndcg@5", "mrr", "map", "hard_neg_beat")
    base_rows = per_arm_rows.get("atlas_baseline", [])
    summary: dict[str, Any] = {}
    for m in methods:
        rows = per_arm_rows.get(m, [])
        agg = _aggregate_metric_rows(rows, metric_keys)
        if m != "atlas_baseline" and len(rows) == len(base_rows) and rows:
            agg["paired_vs_base_r3"] = _paired_wtl([r["recall@3"] for r in rows], [r["recall@3"] for r in base_rows])
            agg["paired_vs_base_r4"] = _paired_wtl([r["recall@4"] for r in rows], [r["recall@4"] for r in base_rows])
            agg["paired_vs_base_ndcg5"] = _paired_wtl([r["ndcg@5"] for r in rows], [r["ndcg@5"] for r in base_rows])
            agg["paired_vs_base_mrr"] = _paired_wtl([r["mrr"] for r in rows], [r["mrr"] for r in base_rows])
        agg["by_family"] = {
            fam: _aggregate_metric_rows(per_family_rows[(m, fam)], ("recall@3", "recall@4", "ndcg@5", "mrr"))
            for fam in sorted({t["corpus_family"] for t in tasks})
            if per_family_rows.get((m, fam))
        }
        summary[m] = agg

    return {
        "split": fold_key,
        "include_oof_projector": include_oof_projector,
        "n_tasks_evaluated": len(base_rows),
        "arms": summary,
        "folds": fold_info,
    }


# ---------------------------------------------------------------------------
# Arm 1(c) Evaluation: Closed-Form Corpus Term Selector
# ---------------------------------------------------------------------------

def evaluate_arm1c_terms(
    tasks: Sequence[Mapping[str, Any]],
    *,
    fold_key: str,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Evaluate Arm 1(c) closed-form corpus term selectors + controls strictly out-of-fold."""
    valid_tasks = [t for t in tasks if t["X_terms"].shape[0] >= 2 and (t["y_term_useful"] > 0.0).any()]
    if not valid_tasks:
        return {"split": fold_key, "n_tasks_evaluated": 0, "arms": {}}

    methods = (
        "heuristic_baseline",
        "idf_only",
        "latent_proto_only",
        "within_task_ridge",
        "ridge_pure",
        "ridge_mmr",
        "shrinkage_lda",
        "lda_pure",
        "lda_mmr",
        "shuffled_labels",
    )
    folds = sorted({t[fold_key] for t in valid_tasks})
    per_arm_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    per_arm_novel_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    per_arm_followup_rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    per_family_rows: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)

    igk = _inner_group_key_for_fold(fold_key)
    for f in folds:
        va = [t for t in valid_tasks if t[fold_key] == f]
        tr = [t for t in valid_tasks if t[fold_key] != f]
        if not va or not tr:
            continue

        selectors = {
            m: fit_term_selector(tr, method=m, allow_eta_zero=True, inner_group_key=igk, seed=seed)
            for m in ("within_task_ridge", "ridge_pure", "shrinkage_lda", "lda_pure", "shuffled_labels")
        }

        for t in va:
            X = t["X_terms"]
            y = t["y_term_useful"]
            y_nov = t["y_term_novel_useful"]
            y_fq = t["y_term_followup"]
            pos_map = {int(i): float(y[i]) for i in range(len(y)) if y[i] > 0.0}
            nov_map = {int(i): 1.0 for i in range(len(y_nov)) if y_nov[i] > 0.0}
            fq_map = {int(i): 1.0 for i in range(len(y_fq)) if y_fq[i] > 0.0}

            for m in methods:
                if m == "heuristic_baseline":
                    sc = t["heur_term_scores"]
                    order = strict_argsort_desc(sc).tolist()
                elif m == "idf_only":
                    sc = X[:, _IDX_TERM_IDF]
                    order = strict_argsort_desc(sc).tolist()
                elif m == "latent_proto_only":
                    sc = X[:, _IDX_TERM_LAT_COS]
                    order = strict_argsort_desc(sc).tolist()
                elif m == "ridge_mmr":
                    sc = selectors["within_task_ridge"].score(X, anchor_scores=t["heur_term_scores"])
                    order = select_diverse_terms(t["cand_terms"], sc, t["term_protos"], max_terms=len(t["cand_terms"]))
                elif m == "lda_mmr":
                    sc = selectors["shrinkage_lda"].score(X, anchor_scores=t["heur_term_scores"])
                    order = select_diverse_terms(t["cand_terms"], sc, t["term_protos"], max_terms=len(t["cand_terms"]))
                else:
                    sc = selectors[m].score(X, anchor_scores=t["heur_term_scores"])
                    order = strict_argsort_desc(sc, tie_breaker=t["heur_term_scores"]).tolist()

                met = compute_ranking_metrics(order, pos_map, ks=(5, 8))
                per_arm_rows[m].append(met)
                per_family_rows[(m, str(t["corpus_family"]))].append(met)
                if nov_map:
                    per_arm_novel_rows[m].append(compute_ranking_metrics(order, nov_map, ks=(5, 8)))
                if fq_map:
                    per_arm_followup_rows[m].append(compute_ranking_metrics(order, fq_map, ks=(5, 8)))

    metric_keys = ("precision@5", "precision@8", "recall@5", "recall@8", "ndcg@5", "ndcg@8", "mrr", "map")
    base_rows = per_arm_rows.get("heuristic_baseline", [])
    base_nov = per_arm_novel_rows.get("heuristic_baseline", [])
    base_fq = per_arm_followup_rows.get("heuristic_baseline", [])
    summary: dict[str, Any] = {}
    for m in methods:
        rows = per_arm_rows.get(m, [])
        n_rows = per_arm_novel_rows.get(m, [])
        fq_rows = per_arm_followup_rows.get(m, [])
        agg = _aggregate_metric_rows(rows, metric_keys)
        if n_rows:
            agg["novel_precision@8"] = round(float(np.mean([r["precision@8"] for r in n_rows])), 4)
            agg["novel_recall@8"] = round(float(np.mean([r["recall@8"] for r in n_rows])), 4)
            agg["novel_ndcg@8"] = round(float(np.mean([r["ndcg@8"] for r in n_rows])), 4)
            agg["novel_n_tasks"] = len(n_rows)
        if fq_rows:
            agg["followup_precision@8"] = round(float(np.mean([r["precision@8"] for r in fq_rows])), 4)
            agg["followup_recall@8"] = round(float(np.mean([r["recall@8"] for r in fq_rows])), 4)
            agg["followup_n_tasks"] = len(fq_rows)
        if m != "heuristic_baseline" and len(rows) == len(base_rows) and rows:
            agg["paired_vs_heur_p8"] = _paired_wtl([r["precision@8"] for r in rows], [r["precision@8"] for r in base_rows])
            agg["paired_vs_heur_ndcg8"] = _paired_wtl([r["ndcg@8"] for r in rows], [r["ndcg@8"] for r in base_rows])
            if len(n_rows) == len(base_nov) and n_rows:
                agg["paired_vs_heur_novel_p8"] = _paired_wtl(
                    [r["precision@8"] for r in n_rows], [r["precision@8"] for r in base_nov]
                )
            if len(fq_rows) == len(base_fq) and fq_rows:
                agg["paired_vs_heur_followup_p8"] = _paired_wtl(
                    [r["precision@8"] for r in fq_rows], [r["precision@8"] for r in base_fq]
                )
        agg["by_family"] = {
            fam: _aggregate_metric_rows(per_family_rows[(m, fam)], ("precision@8", "recall@8", "ndcg@8"))
            for fam in sorted({t["corpus_family"] for t in valid_tasks})
            if per_family_rows.get((m, fam))
        }
        summary[m] = agg

    return {
        "split": fold_key,
        "n_tasks_evaluated": len(base_rows),
        "arms": summary,
    }


def prepare_freeze(
    log_roots: Sequence[Path | str] = (DEFAULT_E2E_ROOT,),
    *,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    rebuild: bool = False,
) -> Path:
    """Build/verify the dataset and write FREEZE.json with SHA-256 hashes BEFORE scored offline eval."""
    ds_dir = Path(dataset_dir)
    if rebuild or not (ds_dir / "manifest.json").is_file():
        build_dataset(log_roots, out_dir=ds_dir, device="cpu")

    ds_manifest = read_json(ds_dir / "manifest.json")
    code_files = ("features.py", "dataset.py", "wsp.py", "eval_offline.py", "apply.py", "loop.py")
    data_files = ("manifest.json", "dataset_tasks.json", "dataset_arrays.npz")
    freeze_obj = {
        "created_utc": utc_now(),
        "protocol": "atlas_learn_arm1_wsp_offline_v1_fixed_atlas_transductive",
        "training_tokens": 0,
        "seed": DEFAULT_SEED,
        "dataset_dir": str(ds_dir.resolve()),
        "task_count_total": ds_manifest["task_count_total"],
        "task_count_supervised": ds_manifest["task_count_supervised"],
        "leakage_audit": ds_manifest["leakage_audit"],
        "atlas_pins": ds_manifest["atlas_pins"],
        "splits": ["task_fold", "doc_cluster_fold", "loco_fold"],
        "promotion_rule": (
            "Promote a closed-form WSP component into map_config.json only if its held-out "
            "out-of-fold primary metric strictly beats both the unmodified baseline AND the "
            "shuffled-label control on the exact serving path; otherwise keep blend_eta=0.0."
        ),
        # Code files pinned relative to executing package tree `HERE` (never verifies a stale copy!).
        "code_files": {fname: file_sha256(HERE / fname) for fname in code_files},
        "data_files": {fname: file_sha256(ds_dir / fname) for fname in data_files},
    }
    atomic_write_json(FREEZE_PATH, freeze_obj)
    print(f"[prepare] froze {FREEZE_PATH} sha256={file_sha256(FREEZE_PATH)[:16]}", flush=True)
    return FREEZE_PATH


def verify_freeze() -> dict[str, Any]:
    freeze = read_json(FREEZE_PATH)
    for fname, expected in (freeze.get("code_files") or {}).items():
        actual = file_sha256(HERE / fname)
        if actual != expected:
            raise ValueError(f"Frozen code changed: {fname} ({actual[:12]} != {expected[:12]})")
    ds_dir = Path(freeze["dataset_dir"])
    for fname, expected in (freeze.get("data_files") or {}).items():
        actual = file_sha256(ds_dir / fname)
        if actual != expected:
            raise ValueError(f"Frozen data changed: {ds_dir / fname} ({actual[:12]} != {expected[:12]})")
    for raw_p, expected in (freeze.get("files") or {}).items():
        actual = file_sha256(Path(raw_p))
        if actual != expected:
            raise ValueError(f"Frozen asset changed: {raw_p} ({actual[:12]} != {expected[:12]})")
    return freeze


def run_offline_eval(*, out_path: Path | str = DEFAULT_RESULT_PATH) -> dict[str, Any]:
    """Verify FREEZE.json and execute the full zero-SGD offline evaluation across all splits & controls."""
    t0 = monotonic()
    freeze = verify_freeze()
    freeze_sha = file_sha256(FREEZE_PATH)
    meta, arrays = load_dataset(freeze["dataset_dir"])
    leakage = verify_split_leakage(meta["tasks"])
    if not leakage["all_clean"]:
        raise AssertionError(f"Split leakage check failed: {leakage}")

    tasks = hydrate_supervised_tasks(meta, arrays)
    results: dict[str, Any] = {
        "created_utc": utc_now(),
        "freeze_sha256": freeze_sha,
        "training_tokens": 0,
        "wall_seconds": 0.0,
        "dataset_summary": {
            "task_count_total": meta["task_count_total"],
            "task_count_supervised": meta["task_count_supervised"],
            "episodes_ingested": meta["episodes_ingested"],
            "by_corpus_family": meta["by_corpus_family"],
            "supervised_by_corpus_family": meta["supervised_by_corpus_family"],
            "supervised_by_encoder": meta["supervised_by_encoder"],
            "leakage_audit": leakage,
        },
        "arm1a_projection": {
            "task_fold_all": evaluate_arm1a_projectors(tasks, fold_key="task_fold"),
            "task_fold_bge": evaluate_arm1a_projectors(tasks, fold_key="task_fold", encoder_filter="bge_isolated"),
            "doc_cluster_fold_bge": evaluate_arm1a_projectors(tasks, fold_key="doc_cluster_fold", encoder_filter="bge_isolated"),
            "loco_bge_cross_corpus": evaluate_arm1a_projectors(tasks, fold_key="loco_fold", encoder_filter="bge_isolated"),
        },
        "arm1b_region_scorer": {
            "task_fold_features_only": evaluate_arm1b_scorers(tasks, fold_key="task_fold", include_oof_projector=False),
            "task_fold_with_oof_proj": evaluate_arm1b_scorers(tasks, fold_key="task_fold", include_oof_projector=True),
            "doc_cluster_fold": evaluate_arm1b_scorers(tasks, fold_key="doc_cluster_fold", include_oof_projector=False),
            "loco_cross_family": evaluate_arm1b_scorers(tasks, fold_key="loco_fold", include_oof_projector=False),
        },
        "arm1c_term_selector": {
            "task_fold": evaluate_arm1c_terms(tasks, fold_key="task_fold"),
            "doc_cluster_fold": evaluate_arm1c_terms(tasks, fold_key="doc_cluster_fold"),
            "loco_cross_family": evaluate_arm1c_terms(tasks, fold_key="loco_fold"),
        },
    }
    results["wall_seconds"] = round(monotonic() - t0, 3)
    atomic_write_json(Path(out_path), results)
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Frozen offline evaluation for Arm 1 (WSP) map-improvement engine.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("--log-roots", nargs="+", default=[str(DEFAULT_E2E_ROOT)])
    p_prep.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    p_prep.add_argument("--rebuild", action="store_true")

    p_run = sub.add_parser("run")
    p_run.add_argument("--out", default=str(DEFAULT_RESULT_PATH))
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        prepare_freeze(args.log_roots, dataset_dir=args.dataset_dir, rebuild=args.rebuild)
    elif args.cmd == "run":
        res = run_offline_eval(out_path=args.out)
        print(f"[run] completed in {res['wall_seconds']:.2f}s -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
