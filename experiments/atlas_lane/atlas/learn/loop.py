"""Continuous closed-form Map-Improvement Loop (`A/atlas/learn/loop.py`).

Run after EVERY Atlas iteration (`A/e2e0/`):
  1. Ingests the newest graded iteration logs (Iteration-1 & Iteration-2+ schemas)
     into a zero-leakage supervision dataset under `C:/Users/devan/lsr_atlas_data/atlas_learn/datasets/`.
  2. Runs strict out-of-fold zero-leakage CV auto-gating for Arm 1(a) projection,
     Arm 1(b) region scorer, and Arm 1(c) corpus-native term selector against baselines
     and shuffled/random controls.
  3. Promotes a component ONLY if it strictly beats both its unmodified baseline AND
     its shuffled-label control out of fold; otherwise writes `enabled: false` (safe
     identity fallback).
  4. Refits promoted closed-form WSP weights on all supervised dev tasks (0 SGD),
     atomically saves a SHA-256 verified `.npz` weight pack under `lsr_atlas_data/atlas_learn/models/`,
     emits `A/atlas/learn/map_config.json` for the integrator, and appends to `history.jsonl`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic
from typing import Any, Mapping, Sequence

import numpy as np

from .dataset import (
    DEFAULT_E2E_ROOT,
    DEFAULT_LEARN_DATA as DEFAULT_DATA_ROOT,
    atomic_write_json,
    build_dataset,
    discover_episodes,
    file_sha256,
    load_dataset,
    read_json,
    utc_now,
    verify_split_leakage,
)
from .eval_offline import (
    evaluate_arm1a_projectors,
    evaluate_arm1b_scorers,
    evaluate_arm1c_terms,
    hydrate_supervised_tasks,
)
from .features import REGION_FEATURE_NAMES, TERM_FEATURE_NAMES
from .wsp import (
    DEFAULT_SEED,
    LinearFeatureScorer,
    RegionProjector,
    fit_region_projector,
    fit_region_scorer,
    fit_term_selector,
)

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = HERE / "map_config.json"


def _atomic_write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(tmp, **dict(arrays))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(record), ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)


def _source_files_fingerprint(log_roots: Sequence[Path | str]) -> tuple[str, list[dict[str, Any]]]:
    _eps, pinned = discover_episodes(log_roots)
    entries = []
    h = sha256()
    for p in sorted(pinned, key=lambda x: str(x)):
        st = p.stat()
        fsha = file_sha256(p)
        entries.append({"path": str(p.resolve()), "size": int(st.st_size), "sha256": fsha})
        h.update(f"{p.resolve()}|{fsha}\n".encode("utf-8"))
    return h.hexdigest(), entries


def _arm1a_composite(metrics: Mapping[str, Any]) -> float:
    return 0.50 * float(metrics.get("recall@5", 0.0)) + 0.50 * float(metrics.get("mrr", 0.0))


def _arm1b_composite(metrics: Mapping[str, Any]) -> float:
    return (
        0.40 * float(metrics.get("recall@3", 0.0))
        + 0.30 * float(metrics.get("ndcg@5", 0.0))
        + 0.30 * float(metrics.get("mrr", 0.0))
    )


def _arm1c_composite(metrics: Mapping[str, Any]) -> float:
    return 0.50 * float(metrics.get("precision@8", 0.0)) + 0.50 * float(metrics.get("ndcg@8", 0.0))


def _can_reuse_dataset(ds_dir: Path, expected_source_hashes: Mapping[str, str]) -> bool:
    m_path = ds_dir / "manifest.json"
    if not m_path.is_file():
        return False
    try:
        m = read_json(m_path)
    except Exception:
        return False
    prev_files = m.get("source_files") or {}
    if dict(prev_files) != dict(expected_source_hashes):
        return False
    for key in ("dataset_tasks_path", "dataset_arrays_path"):
        p = Path(str(m.get(key, "")))
        if not p.is_file():
            return False
    return True


def _attach_oof_projector_features(
    tasks: Sequence[dict[str, Any]],
    promoted_methods_by_encoder: Mapping[str, str],
    *,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Compute Arm 1(a) projection columns STRICTLY OUT-OF-FOLD (grouped by doc_cluster_id) for final Arm 1(b) refit.

    Prevents stacking optimism where in-sample Arm 1(a) predictions appear artificially predictive to Arm 1(b).
    """
    proj_idx = REGION_FEATURE_NAMES.index("wsp_proj_cos")
    proj_z_idx = REGION_FEATURE_NAMES.index("wsp_proj_cos_z")
    proj_d_idx = REGION_FEATURE_NAMES.index("wsp_proj_delta")
    cent_idx = REGION_FEATURE_NAMES.index("centroid_cos")

    uniq_g = sorted({str(t.get("doc_cluster_id") or t["question_sig"]) for t in tasks})
    n_f = min(5, max(2, len(uniq_g)))
    g2f = {g: i % n_f for i, g in enumerate(uniq_g)}

    oof_projs_by_fold: dict[tuple[int, str], RegionProjector] = {}
    for f in range(n_f):
        tr_f = [t for t in tasks if g2f[str(t.get("doc_cluster_id") or t["question_sig"])] != f]
        for enc_name, method in promoted_methods_by_encoder.items():
            enc_tr = [t for t in tr_f if str(t["encoder"]) == enc_name]
            if len(enc_tr) >= 3:
                oof_projs_by_fold[(f, enc_name)] = fit_region_projector(
                    enc_tr,
                    method=method,
                    encoder=enc_name,
                    dim=int(enc_tr[0]["dim"]),
                    inner_group_key="doc_cluster_id",
                    seed=seed,
                )

    out: list[dict[str, Any]] = []
    for td in tasks:
        td_copy = dict(td)
        f = g2f[str(td.get("doc_cluster_id") or td["question_sig"])]
        proj = oof_projs_by_fold.get((f, str(td["encoder"])))
        if proj is not None and len(td["cand_r_ids"]) > 0:
            X = td["X_reg"].copy()
            p_cos = proj.score_centroids(td["q_mean"], td["cand_centroids"]).astype(np.float64)
            sd = float(np.std(p_cos))
            p_z = (p_cos - float(np.mean(p_cos))) / sd if (p_cos.size > 1 and sd > 1e-8) else np.zeros_like(p_cos)
            X[:, proj_idx] = p_cos
            X[:, proj_z_idx] = p_z
            X[:, proj_d_idx] = p_cos - X[:, cent_idx]
            td_copy["X_reg"] = X
        out.append(td_copy)
    return out


def run_improvement_loop(
    log_roots: Sequence[Path | str] = (DEFAULT_E2E_ROOT,),
    *,
    data_root: Path | str = DEFAULT_DATA_ROOT,
    dataset_dir: Path | str | None = None,
    out_config: Path | str = DEFAULT_CONFIG_PATH,
    device: str = "cpu",
    force_rebuild: bool = False,
    min_gain: float = 0.005,
    min_tasks_projector: int = 8,
    min_tasks_scorer: int = 8,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Ingest newest iteration logs, CV-gate Arm 1 WSP components, refit, and emit `map_config.json`."""
    t0 = monotonic()
    droot = Path(data_root)
    ds_dir = Path(dataset_dir) if dataset_dir is not None else (droot / "datasets" / "v2")
    cfg_path = Path(out_config)

    # 1. Discover current logs and reuse dataset iff exact source SHA-256 set matches and not force_rebuild.
    fp_hex, src_entries = _source_files_fingerprint(log_roots)
    expected_hashes = {e["path"]: e["sha256"] for e in src_entries}
    dataset_rebuilt = False
    if force_rebuild or not _can_reuse_dataset(ds_dir, expected_hashes):
        build_dataset(log_roots, out_dir=ds_dir, device=device)
        dataset_rebuilt = True

    meta, arrays = load_dataset(ds_dir)
    leakage = verify_split_leakage(meta["tasks"])
    if not leakage["all_clean"]:
        raise AssertionError(f"Refusing to fit on leaky splits: {leakage}")

    tasks = hydrate_supervised_tasks(meta, arrays)
    n_sup = len(tasks)
    if n_sup == 0:
        raise RuntimeError(f"No supervised tasks found in dataset {ds_dir}")

    # 2. Out-of-fold zero-leakage CV auto-gating for each Arm 1 component.
    npz_payload: dict[str, np.ndarray] = {}

    # --- Arm 1(a): Per-encoder closed-form query-to-region projection ---
    arm1a_cfg: dict[str, Any] = {}
    promoted_projectors: dict[str, RegionProjector] = {}
    encoders = sorted({str(t["encoder"]) for t in tasks})
    for enc in encoders:
        enc_tasks = [t for t in tasks if t["encoder"] == enc]
        dim = int(enc_tasks[0]["dim"])
        if len(enc_tasks) < int(min_tasks_projector):
            arm1a_cfg[enc] = {
                "enabled": False,
                "encoder": enc,
                "dim": dim,
                "n_tasks": len(enc_tasks),
                "promotion_reason": f"insufficient_tasks ({len(enc_tasks)} < {min_tasks_projector}); identity fallback",
            }
            continue

        ev_tf = evaluate_arm1a_projectors(enc_tasks, fold_key="task_fold", encoder_filter=enc, seed=seed)
        ev_dc = evaluate_arm1a_projectors(enc_tasks, fold_key="doc_cluster_fold", encoder_filter=enc, seed=seed)
        arms_tf = ev_tf.get("arms") or {}
        arms_dc = ev_dc.get("arms") or {}
        id_tf = _arm1a_composite(arms_tf.get("identity") or {})
        id_dc = _arm1a_composite(arms_dc.get("identity") or {})
        shuf_max = max(
            _arm1a_composite(arms_tf.get("shuffled_procrustes") or {}),
            _arm1a_composite(arms_tf.get("shuffled_ridge") or {}),
        )
        rand_sc = _arm1a_composite(arms_tf.get("random_orthogonal") or {})

        candidates = ("reg_procrustes", "contrastive_procrustes", "residual_ridge", "contrastive_ridge")
        # Prefer the best task_fold candidate that ALSO generalizes cleanly on doc_cluster_fold and beats controls!
        eligible: list[tuple[float, str, float]] = []
        best_any_m = ""
        best_any_sc = -1.0
        best_any_dc = 0.0
        for m in candidates:
            sc = _arm1a_composite(arms_tf.get(m) or {})
            dc_sc_m = _arm1a_composite(arms_dc.get(m) or {}) if m in arms_dc else 0.0
            if sc > best_any_sc:
                best_any_sc = sc
                best_any_m = m
                best_any_dc = dc_sc_m
            dc_ok_m = (dc_sc_m >= id_dc - 0.005) if ev_dc.get("n_tasks_evaluated", 0) >= int(min_tasks_projector) else True
            if (
                sc >= id_tf + float(min_gain)
                and sc > shuf_max + 1e-6
                and sc > rand_sc + 1e-6
                and dc_ok_m
            ):
                eligible.append((sc, m, dc_sc_m))

        if eligible:
            eligible.sort(reverse=True)
            best_sc, best_m, dc_sc = eligible[0]
            dc_ok = True
            promote = True
        else:
            best_sc, best_m, dc_sc = best_any_sc, best_any_m, best_any_dc
            dc_ok = False
            promote = False
        if promote:
            proj = fit_region_projector(
                enc_tasks,
                method=best_m,
                encoder=enc,
                dim=dim,
                inner_group_key="doc_cluster_id",
                seed=seed,
            )
            prefix = f"arm1a_{enc}"
            npz_payload[f"{prefix}_W"] = proj.W.astype(np.float32)
            promoted_projectors[enc] = proj
            arm1a_cfg[enc] = {
                "enabled": True,
                "npz_prefix": prefix,
                "method": proj.method,
                "encoder": enc,
                "dim": dim,
                "blend_eta": 1.0,
                "hyperparams": proj.hyperparams,
                "n_tasks": len(enc_tasks),
                "cv_task_fold": arms_tf.get(best_m),
                "cv_identity_task_fold": arms_tf.get("identity"),
                "cv_doc_cluster_fold": arms_dc.get(best_m),
                "cv_score": proj.cv_score,
                "baseline_cv_score": proj.baseline_cv_score,
                "promotion_reason": (
                    f"promoted {best_m}: task_fold composite {best_sc:.4f} > identity {id_tf:.4f} "
                    f"and shuffled {shuf_max:.4f} (dc_fold {dc_sc:.4f} vs {id_dc:.4f})"
                ),
            }
        else:
            arm1a_cfg[enc] = {
                "enabled": False,
                "encoder": enc,
                "dim": dim,
                "best_candidate": best_m,
                "n_tasks": len(enc_tasks),
                "cv_best_composite": round(best_sc, 4),
                "cv_identity_composite": round(id_tf, 4),
                "cv_shuffled_composite": round(shuf_max, 4),
                "cv_dc_best_composite": round(dc_sc, 4),
                "cv_dc_identity_composite": round(id_dc, 4),
                "promotion_reason": (
                    f"not_promoted (identity fallback): best {best_m}={best_sc:.4f} vs "
                    f"identity={id_tf:.4f}, shuffled={shuf_max:.4f}, dc_ok={dc_ok}"
                ),
            }

    # --- Arm 1(b): Closed-form region usefulness scorer ---
    use_proj_feats = bool(promoted_projectors)
    promoted_1a_method = next(iter(promoted_projectors.values())).method if promoted_projectors else "contrastive_ridge"
    ev1b_tf = evaluate_arm1b_scorers(
        tasks,
        fold_key="task_fold",
        include_oof_projector=use_proj_feats,
        projector_method=promoted_1a_method,
        seed=seed,
    )
    ev1b_dc = evaluate_arm1b_scorers(
        tasks,
        fold_key="doc_cluster_fold",
        include_oof_projector=use_proj_feats,
        projector_method=promoted_1a_method,
        seed=seed,
    )
    arms1b_tf = ev1b_tf.get("arms") or {}
    arms1b_dc = ev1b_dc.get("arms") or {}
    base1b_tf = _arm1b_composite(arms1b_tf.get("atlas_baseline") or {})
    base1b_dc = _arm1b_composite(arms1b_dc.get("atlas_baseline") or {})
    shuf1b_tf = max(
        _arm1b_composite(arms1b_tf.get("shuffled_labels") or {}),
        _arm1b_composite(arms1b_tf.get("random_weights") or {}),
    )
    best1b_m = ""
    best1b_sc = -1.0
    for m in ("within_task_ridge", "shrinkage_lda"):
        sc = _arm1b_composite(arms1b_tf.get(m) or {})
        if sc > best1b_sc:
            best1b_sc = sc
            best1b_m = m
    dc1b_sc = _arm1b_composite(arms1b_dc.get(best1b_m) or {}) if best1b_m in arms1b_dc else 0.0
    dc1b_ok = (dc1b_sc >= base1b_dc - 0.01) if ev1b_dc.get("n_tasks_evaluated", 0) >= int(min_tasks_scorer) else True

    promote_1b = (
        n_sup >= int(min_tasks_scorer)
        and bool(best1b_m)
        and best1b_sc >= base1b_tf + float(min_gain)
        and best1b_sc > shuf1b_tf + 1e-6
        and dc1b_ok
    )
    arm1b_cfg: dict[str, Any]
    if promote_1b:
        promoted_methods = {enc: p.method for enc, p in promoted_projectors.items()}
        fit_tasks_1b = (
            _attach_oof_projector_features(tasks, promoted_methods, seed=seed)
            if use_proj_feats
            else tasks
        )
        reg_scorer: LinearFeatureScorer = fit_region_scorer(
            fit_tasks_1b,
            method=best1b_m,
            feature_names=REGION_FEATURE_NAMES,
            allow_eta_zero=True,
            inner_group_key="doc_cluster_id",
            seed=seed,
        )
        if reg_scorer.blend_eta <= 0.0:
            # Inner CV chose safe identity fallback (eta=0.0); honor that!
            promote_1b = False
            arm1b_cfg = {
                "enabled": False,
                "method": best1b_m,
                "blend_eta": 0.0,
                "n_tasks": n_sup,
                "cv_best_composite": round(best1b_sc, 4),
                "cv_baseline_composite": round(base1b_tf, 4),
                "promotion_reason": "inner_cv_selected_eta_zero; identity fallback",
            }
        else:
            prefix = "arm1b_region"
            npz_payload[f"{prefix}_weights"] = reg_scorer.weights.astype(np.float64)
            npz_payload[f"{prefix}_mean"] = reg_scorer.mean.astype(np.float64)
            npz_payload[f"{prefix}_std"] = reg_scorer.std.astype(np.float64)
            arm1b_cfg = {
                "enabled": True,
                "npz_prefix": prefix,
                "method": reg_scorer.method,
                "feature_names": list(reg_scorer.feature_names),
                "blend_eta": float(reg_scorer.blend_eta),
                "hyperparams": reg_scorer.hyperparams,
                "uses_arm1a_projector": use_proj_feats,
                "n_tasks": n_sup,
                "cv_task_fold": arms1b_tf.get(best1b_m),
                "cv_baseline_task_fold": arms1b_tf.get("atlas_baseline"),
                "cv_doc_cluster_fold": arms1b_dc.get(best1b_m),
                "cv_score": reg_scorer.cv_score,
                "baseline_cv_score": reg_scorer.baseline_cv_score,
                "top_features": reg_scorer.top_feature_weights(k=8),
                "promotion_reason": (
                    f"promoted {best1b_m} (eta={reg_scorer.blend_eta}): task_fold composite "
                    f"{best1b_sc:.4f} > baseline {base1b_tf:.4f} and shuffled {shuf1b_tf:.4f} "
                    f"(dc_fold {dc1b_sc:.4f} vs {base1b_dc:.4f})"
                ),
            }
    else:
        arm1b_cfg = {
            "enabled": False,
            "best_candidate": best1b_m,
            "blend_eta": 0.0,
            "n_tasks": n_sup,
            "cv_best_composite": round(best1b_sc, 4),
            "cv_baseline_composite": round(base1b_tf, 4),
            "cv_shuffled_composite": round(shuf1b_tf, 4),
            "cv_dc_best_composite": round(dc1b_sc, 4),
            "cv_dc_baseline_composite": round(base1b_dc, 4),
            "promotion_reason": (
                f"not_promoted (baseline fallback): best {best1b_m}={best1b_sc:.4f} vs "
                f"baseline={base1b_tf:.4f}, shuffled={shuf1b_tf:.4f}, dc_ok={dc1b_ok}"
            ),
        }

    # --- Arm 1(c): Closed-form corpus-native term selector ---
    ev1c_tf = evaluate_arm1c_terms(tasks, fold_key="task_fold", seed=seed)
    ev1c_dc = evaluate_arm1c_terms(tasks, fold_key="doc_cluster_fold", seed=seed)
    arms1c_tf = ev1c_tf.get("arms") or {}
    arms1c_dc = ev1c_dc.get("arms") or {}
    base1c_tf = _arm1c_composite(arms1c_tf.get("heuristic_baseline") or {})
    base1c_dc = _arm1c_composite(arms1c_dc.get("heuristic_baseline") or {})
    shuf1c_tf = max(
        _arm1c_composite(arms1c_tf.get("shuffled_labels") or {}),
        _arm1c_composite(arms1c_tf.get("random_weights") or {}),
    )
    # Gate Arm 1(c) on the EXACT MMR-deduplicated serving path (`ridge_mmr`, `lda_mmr`)!
    best1c_m = ""
    best1c_mmr_key = ""
    best1c_sc = -1.0
    for base_m, mmr_k in (("within_task_ridge", "ridge_mmr"), ("shrinkage_lda", "lda_mmr")):
        sc = _arm1c_composite(arms1c_tf.get(mmr_k) or {})
        if sc > best1c_sc:
            best1c_sc = sc
            best1c_m = base_m
            best1c_mmr_key = mmr_k
    dc1c_sc = _arm1c_composite(arms1c_dc.get(best1c_mmr_key) or {}) if best1c_mmr_key in arms1c_dc else 0.0
    dc1c_ok = (dc1c_sc >= base1c_dc - 0.01) if ev1c_dc.get("n_tasks_evaluated", 0) >= int(min_tasks_scorer) else True

    term_valid_tasks = [t for t in tasks if len(t["cand_terms"]) >= 2 and float(t["y_term_useful"].sum()) > 0.0]
    promote_1c = (
        len(term_valid_tasks) >= int(min_tasks_scorer)
        and bool(best1c_m)
        and best1c_sc >= base1c_tf + float(min_gain)
        and best1c_sc > shuf1c_tf + 1e-6
        and dc1c_ok
    )
    arm1c_cfg: dict[str, Any]
    if promote_1c:
        term_scorer = fit_term_selector(
            term_valid_tasks,
            method=best1c_m,
            feature_names=TERM_FEATURE_NAMES,
            inner_group_key="doc_cluster_id",
            seed=seed,
        )
        if term_scorer.blend_eta <= 0.0:
            promote_1c = False
            arm1c_cfg = {
                "enabled": False,
                "method": best1c_m,
                "blend_eta": 0.0,
                "mmr_lambda": 0.72,
                "max_terms": 8,
                "n_tasks": len(term_valid_tasks),
                "promotion_reason": "inner_cv_selected_eta_zero; heuristic fallback",
            }
        else:
            prefix = "arm1c_term"
            npz_payload[f"{prefix}_weights"] = term_scorer.weights.astype(np.float64)
            npz_payload[f"{prefix}_mean"] = term_scorer.mean.astype(np.float64)
            npz_payload[f"{prefix}_std"] = term_scorer.std.astype(np.float64)
            arm1c_cfg = {
                "enabled": True,
                "npz_prefix": prefix,
                "method": term_scorer.method,
                "feature_names": list(term_scorer.feature_names),
                "blend_eta": float(term_scorer.blend_eta),
                "hyperparams": term_scorer.hyperparams,
                "mmr_lambda": 0.72,
                "max_terms": 8,
                "n_tasks": len(term_valid_tasks),
                "cv_task_fold": arms1c_tf.get(best1c_mmr_key),
                "cv_task_fold_raw": arms1c_tf.get(best1c_m),
                "cv_baseline_task_fold": arms1c_tf.get("heuristic_baseline"),
                "cv_doc_cluster_fold": arms1c_dc.get(best1c_mmr_key),
                "cv_doc_cluster_fold_raw": arms1c_dc.get(best1c_m),
                "cv_score": term_scorer.cv_score,
                "baseline_cv_score": term_scorer.baseline_cv_score,
                "top_features": term_scorer.top_feature_weights(k=8),
                "promotion_reason": (
                    f"promoted {best1c_m} (serving={best1c_mmr_key}, eta={term_scorer.blend_eta}): "
                    f"task_fold MMR composite {best1c_sc:.4f} > heuristic {base1c_tf:.4f} and shuffled {shuf1c_tf:.4f} "
                    f"(dc_fold MMR {dc1c_sc:.4f} vs {base1c_dc:.4f})"
                ),
            }
    else:
        arm1c_cfg = {
            "enabled": False,
            "best_candidate": best1c_m,
            "blend_eta": 0.0,
            "mmr_lambda": 0.72,
            "max_terms": 8,
            "n_tasks": len(term_valid_tasks),
            "cv_best_composite": round(best1c_sc, 4),
            "cv_baseline_composite": round(base1c_tf, 4),
            "cv_shuffled_composite": round(shuf1c_tf, 4),
            "cv_dc_best_composite": round(dc1c_sc, 4),
            "cv_dc_baseline_composite": round(base1c_dc, 4),
            "promotion_reason": (
                f"not_promoted (heuristic fallback): best {best1c_m}={best1c_sc:.4f} vs "
                f"heuristic={base1c_tf:.4f}, shuffled={shuf1c_tf:.4f}, dc_ok={dc1c_ok}"
            ),
        }

    # 3. Atomically persist weights pack + emit `map_config.json` + append history.jsonl.
    weights_path_str = ""
    weights_sha = ""
    if npz_payload:
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        w_path = droot / "models" / f"wsp_{ts_tag}_{fp_hex[:10]}.npz"
        _atomic_write_npz(w_path, npz_payload)
        weights_sha = file_sha256(w_path)
        weights_path_str = str(w_path.resolve())

    ds_manifest = read_json(ds_dir / "manifest.json")
    wall_s = round(monotonic() - t0, 3)
    config_obj: dict[str, Any] = {
        "schema_version": "atlas_map_improve_v1",
        "created_utc": utc_now(),
        "training_tokens": 0,
        "gpu_hours": 0.0,
        "loop_wall_seconds": wall_s,
        "dataset_rebuilt": dataset_rebuilt,
        "source_fingerprint_sha256": fp_hex,
        "source_file_count": len(src_entries),
        "dataset_dir": str(ds_dir.resolve()),
        "dataset_tasks_sha256": ds_manifest["dataset_tasks_sha256"],
        "dataset_arrays_sha256": ds_manifest["dataset_arrays_sha256"],
        "task_count_total": meta["task_count_total"],
        "task_count_supervised": meta["task_count_supervised"],
        "supervised_by_corpus_family": meta["supervised_by_corpus_family"],
        "supervised_by_encoder": meta["supervised_by_encoder"],
        "leakage_audit": leakage,
        "weights_path": weights_path_str,
        "weights_sha256": weights_sha,
        "promoted_summary": {
            "arm1a_encoders": [enc for enc, c in arm1a_cfg.items() if c.get("enabled")],
            "arm1b_region_scorer": bool(arm1b_cfg.get("enabled")),
            "arm1c_term_scorer": bool(arm1c_cfg.get("enabled")),
        },
        "arm1a_projectors": arm1a_cfg,
        "arm1b_region_scorer": arm1b_cfg,
        "arm1c_term_scorer": arm1c_cfg,
    }
    atomic_write_json(cfg_path, config_obj)

    _append_jsonl(
        droot / "history.jsonl",
        {
            "created_utc": config_obj["created_utc"],
            "source_fingerprint_sha256": fp_hex[:16],
            "task_count_total": config_obj["task_count_total"],
            "task_count_supervised": config_obj["task_count_supervised"],
            "promoted": config_obj["promoted_summary"],
            "weights_path": weights_path_str,
            "weights_sha256": weights_sha[:16],
            "config_path": str(cfg_path.resolve()),
            "wall_seconds": wall_s,
        },
    )
    return config_obj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Continuous closed-form Map-Improvement Loop: ingest logs, CV-gate WSP components, emit map_config.json."
    )
    ap.add_argument("--log-roots", nargs="+", default=[str(DEFAULT_E2E_ROOT)])
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--out-config", default=str(DEFAULT_CONFIG_PATH))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force-rebuild", action="store_true")
    ap.add_argument("--min-gain", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(argv)

    cfg = run_improvement_loop(
        args.log_roots,
        data_root=args.data_root,
        dataset_dir=args.dataset_dir,
        out_config=args.out_config,
        device=args.device,
        force_rebuild=args.force_rebuild,
        min_gain=args.min_gain,
        seed=args.seed,
    )
    print(
        f"[loop] done in {cfg['loop_wall_seconds']:.2f}s | supervised={cfg['task_count_supervised']}/{cfg['task_count_total']} | "
        f"promoted={cfg['promoted_summary']} -> {args.out_config}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
