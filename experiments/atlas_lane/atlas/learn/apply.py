"""Drop-in runtime map-improvement interface for the Atlas Integrator (`A/e2e0/`).

Loads a SHA-256 verified `map_config.json` + `.npz` WSP weight pack emitted by
`A/atlas/learn/loop.py` and applies:
  - Arm 1(a): closed-form query-to-region projection (per encoder, safe identity fallback),
  - Arm 1(b): closed-form region usefulness scorer (strictly latent + envelope features),
  - Arm 1(c): closed-form corpus-native term selector with MMR diversity.

Hard invariants:
  - ZERO raw document text bytes read (`bytes_read_from_text == 0` verified before & after).
  - Exact snapshot pin & generation match between `Atlas` and `MultiOrientationMap` / `RegionEvidenceBundle`.
  - All authority witnesses, status contrasts, `withdrawn_nearby`, and pointers are preserved verbatim.
  - Safe identity fallback if an unseen encoder or unpromoted component is encountered.
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import io
import json
from pathlib import Path
from time import monotonic
from typing import Any, Mapping, Sequence

import numpy as np

from ..core import Atlas, MultiOrientationMap
from ..encoders import l2_normalize_np
from ..safety import allowed_title, check_text_safe
from .dataset import file_sha256, read_json
from .features import (
    REGION_FEATURE_NAMES,
    TERM_FEATURE_NAMES,
    extract_candidate_terms,
    extract_region_features,
    normalize_term_key,
)
from .wsp import LinearFeatureScorer, RegionProjector, select_diverse_terms, strict_argsort_desc

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = HERE / "map_config.json"


def _load_projector_from_npz(
    npz: Mapping[str, np.ndarray],
    prefix: str,
    meta: Mapping[str, Any],
) -> tuple[RegionProjector, float]:
    dim = int(meta["dim"])
    W = np.asarray(npz[f"{prefix}_W"], dtype=np.float32)
    if W.shape != (dim, dim) or not bool(np.all(np.isfinite(W))):
        raise ValueError(f"Invalid projector tensor {prefix}_W: shape={W.shape}, expected=({dim},{dim})")
    eta = float(meta.get("blend_eta", 1.0))
    if not (0.0 <= eta <= 1.0) or not np.isfinite(eta):
        raise ValueError(f"Invalid projector blend_eta={eta} for {prefix}")
    proj = RegionProjector(
        method=str(meta["method"]),
        encoder=str(meta["encoder"]),
        dim=dim,
        W=W,
        hyperparams=dict(meta.get("hyperparams") or {}),
        cv_score=float(meta.get("cv_score", 0.0)),
        baseline_cv_score=float(meta.get("baseline_cv_score", 0.0)),
    )
    return proj, eta


def _load_scorer_from_npz(
    npz: Mapping[str, np.ndarray],
    prefix: str,
    meta: Mapping[str, Any],
    expected_features: Sequence[str],
) -> LinearFeatureScorer:
    feat_names = tuple(str(x) for x in meta["feature_names"])
    weights = np.asarray(npz[f"{prefix}_weights"], dtype=np.float64)
    mean = np.asarray(npz[f"{prefix}_mean"], dtype=np.float64)
    std = np.asarray(npz[f"{prefix}_std"], dtype=np.float64)
    n_f = len(feat_names)
    if (
        weights.shape != (n_f,)
        or mean.shape != (n_f,)
        or std.shape != (n_f,)
        or not bool(np.all(np.isfinite(weights)) and np.all(np.isfinite(mean)) and np.all(np.isfinite(std)))
        or not bool(np.all(std > 0.0))
    ):
        raise ValueError(f"Invalid scorer tensors for {prefix}: shapes={weights.shape}/{mean.shape}/{std.shape}")
    eta = float(meta.get("blend_eta", 0.0))
    if not (0.0 <= eta <= 1.0) or not np.isfinite(eta):
        raise ValueError(f"Invalid scorer blend_eta={eta} for {prefix}")
    # Verify exact feature schema alignment (fail closed if schema drifted).
    if tuple(expected_features) != feat_names:
        idx_map = {name: i for i, name in enumerate(feat_names)}
        if not all(name in idx_map for name in expected_features):
            raise ValueError(
                f"Feature schema mismatch for {prefix}: expected {list(expected_features)[:4]}..., "
                f"got {list(feat_names)[:4]}..."
            )
        order = [idx_map[name] for name in expected_features]
        weights = weights[order]
        mean = mean[order]
        std = std[order]
        feat_names = tuple(expected_features)
    return LinearFeatureScorer(
        method=str(meta["method"]),
        feature_names=feat_names,
        weights=weights,
        mean=mean,
        std=std,
        blend_eta=eta,
        hyperparams=dict(meta.get("hyperparams") or {}),
        cv_score=float(meta.get("cv_score", 0.0)),
        baseline_cv_score=float(meta.get("baseline_cv_score", 0.0)),
    )


def _align_zscore(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.size <= 1:
        return np.zeros_like(a)
    sd = float(np.std(a))
    if sd <= 1e-8:
        return np.zeros_like(a)
    return (a - float(np.mean(a))) / sd


def _verify_atlas_multi_snapshot(atlas: Atlas, multi: MultiOrientationMap) -> None:
    if "bytes_read_from_text" not in multi.map_cost or int(multi.map_cost["bytes_read_from_text"]) != 0:
        raise ValueError("Refusing MultiOrientationMap without explicit map_cost['bytes_read_from_text'] == 0")
    for idx_m, omap in enumerate(multi.maps):
        if "bytes_read_from_text" not in omap.stats or int(omap.stats["bytes_read_from_text"]) != 0:
            raise ValueError(f"Refusing constituent OrientationMap[{idx_m}] without bytes_read_from_text == 0")
        if omap.corpus_id != multi.corpus_id or omap.version_pin != multi.version_pin or omap.generation != multi.generation:
            raise ValueError(
                f"Constituent map[{idx_m}] snapshot mismatch: "
                f"{omap.corpus_id}@{omap.version_pin[:12]}(g{omap.generation}) vs "
                f"{multi.corpus_id}@{multi.version_pin[:12]}(g{multi.generation})"
            )
    if (
        atlas.corpus_id != multi.corpus_id
        or atlas.pin != multi.version_pin
        or atlas.generation != multi.generation
    ):
        raise ValueError(
            f"Atlas snapshot mismatch: {atlas.corpus_id}@{atlas.pin[:12]}(g{atlas.generation}) "
            f"!= {multi.corpus_id}@{multi.version_pin[:12]}(g{multi.generation})"
        )


class MapImprover:
    """Runtime closed-form map improver (Arm 1 WSP drop-in for `A/e2e0/` & `A/atlas/interpret/`)."""

    def __init__(
        self,
        *,
        config: Mapping[str, Any],
        config_sha256: str = "",
        weights_sha256: str = "",
        projectors: Mapping[str, tuple[RegionProjector, float]] | None = None,
        region_scorer: LinearFeatureScorer | None = None,
        term_scorer: LinearFeatureScorer | None = None,
        mmr_lambda: float = 0.72,
        default_max_terms: int = 8,
    ) -> None:
        self.config = dict(config)
        self.config_sha256 = config_sha256
        self.weights_sha256 = weights_sha256
        self.projectors: dict[str, tuple[RegionProjector, float]] = dict(projectors or {})
        self.region_scorer = region_scorer
        self.term_scorer = term_scorer
        self.mmr_lambda = float(mmr_lambda)
        self.default_max_terms = int(default_max_terms)

    @classmethod
    def identity(cls) -> "MapImprover":
        """No-op baseline improver for controlled ablations."""
        return cls(
            config={"version": "identity", "promoted": {"arm1a": {}, "arm1b": False, "arm1c": False}},
            config_sha256="identity",
            weights_sha256="",
        )

    @classmethod
    def from_config(cls, config_path: Path | str = DEFAULT_CONFIG_PATH) -> "MapImprover":
        cfg_p = Path(config_path)
        if not cfg_p.is_file():
            raise FileNotFoundError(f"Map improvement config not found: {cfg_p}")
        cfg_bytes = cfg_p.read_bytes()
        cfg_sha = sha256(cfg_bytes).hexdigest()
        cfg = json.loads(cfg_bytes.decode("utf-8"))

        weights_raw = str(cfg.get("weights_path") or "")
        expected_w_sha = str(cfg.get("weights_sha256") or "").strip()
        npz_data: dict[str, np.ndarray] = {}
        if weights_raw:
            if not expected_w_sha:
                raise ValueError(f"Refusing weights_path without mandatory weights_sha256 in {cfg_p}")
            w_path = Path(weights_raw)
            if not w_path.is_absolute():
                w_path = (cfg_p.parent / w_path).resolve()
            if not w_path.is_file():
                raise FileNotFoundError(f"Map improvement weights file missing: {w_path}")
            # Read once, verify digest on exact bytes, and deserialize from those exact bytes (no TOCTOU).
            raw_npz = w_path.read_bytes()
            actual_w_sha = sha256(raw_npz).hexdigest()
            if actual_w_sha != expected_w_sha:
                raise ValueError(
                    f"Weights SHA-256 mismatch for {w_path}: expected {expected_w_sha[:16]}, got {actual_w_sha[:16]}"
                )
            with np.load(io.BytesIO(raw_npz), allow_pickle=False) as z:
                npz_data = {k: z[k] for k in z.files}
            expected_w_sha = actual_w_sha

        projectors: dict[str, tuple[RegionProjector, float]] = {}
        arm1a_cfg = cfg.get("arm1a_projectors") or {}
        for enc_name, meta in arm1a_cfg.items():
            if not meta.get("enabled", False):
                continue
            prefix = str(meta["npz_prefix"])
            projectors[str(enc_name)] = _load_projector_from_npz(npz_data, prefix, meta)

        region_scorer: LinearFeatureScorer | None = None
        arm1b_cfg = cfg.get("arm1b_region_scorer") or {}
        if arm1b_cfg.get("enabled", False):
            region_scorer = _load_scorer_from_npz(
                npz_data,
                str(arm1b_cfg["npz_prefix"]),
                arm1b_cfg,
                REGION_FEATURE_NAMES,
            )

        term_scorer: LinearFeatureScorer | None = None
        arm1c_cfg = cfg.get("arm1c_term_scorer") or {}
        if arm1c_cfg.get("enabled", False):
            term_scorer = _load_scorer_from_npz(
                npz_data,
                str(arm1c_cfg["npz_prefix"]),
                arm1c_cfg,
                TERM_FEATURE_NAMES,
            )

        return cls(
            config=cfg,
            config_sha256=cfg_sha,
            weights_sha256=expected_w_sha,
            projectors=projectors,
            region_scorer=region_scorer,
            term_scorer=term_scorer,
            mmr_lambda=float(arm1c_cfg.get("mmr_lambda", 0.72)),
            default_max_terms=int(arm1c_cfg.get("max_terms", 8)),
        )

    def _encode_query_mean(
        self,
        atlas: Atlas,
        phrasings: Sequence[str],
        *,
        q_vec: np.ndarray | None = None,
    ) -> np.ndarray:
        if q_vec is not None:
            raw = np.asarray(q_vec, dtype=np.float32)
            if raw.shape == (atlas.dim,) and float(np.linalg.norm(raw)) > 1e-8 and bool(np.all(np.isfinite(raw))):
                return l2_normalize_np(raw).astype(np.float32)
        clean_ph = [str(p).strip() for p in phrasings if str(p).strip()]
        if not clean_ph:
            return np.zeros(atlas.dim, dtype=np.float32)
        vecs = l2_normalize_np(atlas.encoder.encode_queries(clean_ph))
        mean_v = vecs.mean(axis=0)
        if float(np.linalg.norm(mean_v)) <= 1e-8:
            return np.zeros(atlas.dim, dtype=np.float32)
        return l2_normalize_np(mean_v).astype(np.float32)

    def project_query(self, encoder_name: str, q_vec: np.ndarray) -> tuple[np.ndarray, bool]:
        """Apply Arm 1(a) projector if promoted and dimension-compatible; else safe identity."""
        raw = np.asarray(q_vec, dtype=np.float32)
        if raw.ndim != 1 or float(np.linalg.norm(raw)) <= 1e-8 or not bool(np.all(np.isfinite(raw))):
            return np.zeros_like(raw, dtype=np.float32), False
        q_u = l2_normalize_np(raw).astype(np.float32)
        entry = self.projectors.get(encoder_name)
        if entry is None:
            return q_u, False
        proj, eta = entry
        if proj.dim != int(q_u.shape[0]) or eta <= 0.0:
            return q_u, False
        q_p = proj.project(q_u).astype(np.float32)
        if eta < 1.0 - 1e-6:
            q_p = l2_normalize_np((1.0 - eta) * q_u + eta * q_p).astype(np.float32)
        return q_p, True

    def rerank_regions(
        self,
        atlas: Atlas,
        consensus_regions: Sequence[Mapping[str, Any]],
        *,
        query_text: str,
        phrasings: Sequence[str] = (),
        q_vec: np.ndarray | None = None,
        top_k: int | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Re-rank candidate consensus regions using Arm 1(a) + Arm 1(b). Zero raw text reads."""
        n = len(consensus_regions)
        if n == 0:
            return [], {
                "projector_applied": False,
                "region_scorer_applied": False,
                "n_in": 0,
                "n_out": 0,
                "order_changed": False,
            }

        q_mean = self._encode_query_mean(atlas, phrasings or [query_text], q_vec=q_vec)
        q_proj, proj_used = self.project_query(atlas.encoder_name, q_mean)

        X_reg, _r_ids, _centroids = extract_region_features(
            atlas,
            consensus_regions,
            query_text=query_text,
            q_vec=q_mean,
            n_phrasings=max(1, len(phrasings)),
            wsp_proj_vec=q_proj if proj_used else None,
        )
        base_scores = np.asarray(
            [float(cr.get("best_score", cr.get("score", 0.0))) for cr in consensus_regions],
            dtype=np.float64,
        )
        p_hits = np.asarray(
            [float(cr.get("phrasing_hits", 1)) for cr in consensus_regions],
            dtype=np.float64,
        )
        # Match exact lexicographic baseline rank score from A/atlas/core.py::map_many and eval_offline.py!
        anchor_scores = p_hits * 10.0 + base_scores
        anchor_z = _align_zscore(anchor_scores)
        proj_idx = REGION_FEATURE_NAMES.index("wsp_proj_cos")
        proj_cos_vals = X_reg[:, proj_idx]

        scorer_used = False
        if self.region_scorer is not None and self.region_scorer.blend_eta > 0.0:
            final_scores = self.region_scorer.score(X_reg, anchor_scores=anchor_scores)
            scorer_used = True
        elif proj_used:
            # Arm 1(a) active even without Arm 1(b): conservative blend of z-scored anchor & projected cosine.
            _proj, eta_p = self.projectors[atlas.encoder_name]
            final_scores = (1.0 - 0.5 * eta_p) * anchor_z + (0.5 * eta_p) * _align_zscore(proj_cos_vals)
        else:
            final_scores = anchor_scores

        if scorer_used or proj_used:
            order = strict_argsort_desc(final_scores, tie_breaker=anchor_scores).tolist()
        else:
            order = list(range(n))

        limit = n if top_k is None else min(n, max(1, int(top_k)))
        out_regions: list[dict[str, Any]] = []
        for new_rank, orig_idx in enumerate(order[:limit], start=1):
            cr_copy = dict(consensus_regions[orig_idx])
            desc = dict(cr_copy.get("descriptors") or {})
            desc["wsp_proj_cos"] = round(float(proj_cos_vals[orig_idx]), 4)
            desc["learned_score"] = round(float(final_scores[orig_idx]), 4)
            desc["baseline_rank"] = int(orig_idx + 1)
            cr_copy["descriptors"] = desc
            cr_copy["learned_rank"] = new_rank
            out_regions.append(cr_copy)

        return out_regions, {
            "projector_applied": proj_used,
            "region_scorer_applied": scorer_used,
            "n_in": n,
            "n_out": len(out_regions),
            "order_changed": order[:limit] != list(range(limit)),
        }

    def select_terms(
        self,
        atlas: Atlas,
        regions: Sequence[Mapping[str, Any]],
        coarse_overview: Sequence[Mapping[str, Any]],
        absence_summary: Mapping[str, Any],
        *,
        query_text: str,
        phrasings: Sequence[str] = (),
        q_vec: np.ndarray | None = None,
        max_terms: int | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        """Select corpus-native search terms for the map's `"search with these terms"` line (0 text reads)."""
        k_terms = self.default_max_terms if max_terms is None else max(1, int(max_terms))
        q_mean = self._encode_query_mean(atlas, phrasings or [query_text], q_vec=q_vec)
        q_proj, proj_used = self.project_query(atlas.encoder_name, q_mean)

        terms, X_terms, term_protos, heur_map = extract_candidate_terms(
            atlas,
            regions,
            coarse_overview,
            absence_summary,
            query_text=query_text,
            q_vec=q_mean,
            wsp_proj_vec=q_proj if proj_used else None,
            n_phrasings=max(1, len(phrasings)),
            max_candidates=64,
        )
        if not terms:
            return [], {"term_scorer_applied": False, "n_candidates": 0, "n_selected": 0}

        heur_scores = np.asarray(
            [float(heur_map.get(normalize_term_key(t), 0.0)) for t in terms],
            dtype=np.float64,
        )
        term_used = False
        if self.term_scorer is not None and self.term_scorer.blend_eta > 0.0:
            scores = self.term_scorer.score(X_terms, anchor_scores=heur_scores)
            term_used = True
        else:
            scores = heur_scores

        selected_idx = select_diverse_terms(
            terms,
            scores,
            term_protos,
            max_terms=k_terms,
            mmr_lambda=self.mmr_lambda,
        )
        safe_terms: list[str] = []
        for idx in selected_idx:
            t = terms[int(idx)]
            if allowed_title(t):
                check_text_safe(t, label="map_improve_term")
                safe_terms.append(t)

        return safe_terms, {
            "term_scorer_applied": term_used,
            "n_candidates": len(terms),
            "n_selected": len(safe_terms),
        }

    def improve_multi(
        self,
        atlas: Atlas,
        multi: MultiOrientationMap,
        *,
        task: str = "",
        q_vec: np.ndarray | None = None,
        k_regions: int | None = None,
        max_terms: int | None = None,
    ) -> MultiOrientationMap:
        """Return an improved `MultiOrientationMap` without mutating the input (0 raw text reads)."""
        t0 = monotonic()
        _verify_atlas_multi_snapshot(atlas, multi)

        query_text = str(task or (multi.queries[0] if multi.queries else "")).strip()
        q_mean = self._encode_query_mean(atlas, multi.queries or [query_text], q_vec=q_vec)

        improved_regions, reg_meta = self.rerank_regions(
            atlas,
            multi.consensus_regions,
            query_text=query_text,
            phrasings=multi.queries,
            q_vec=q_mean,
            top_k=k_regions,
        )
        # Preserve ALL authority witnesses even if `k_regions` truncates lower-ranked consensus regions!
        kept_rids = {str(r.get("region_id") or "") for r in improved_regions}
        new_absence = dict(multi.absence_summary or {})
        existing_aw = list(new_absence.get("authority_witnesses") or ())
        seen_aw_ids = {str(w.get("doc_id") or "") for w in existing_aw if isinstance(w, Mapping)}
        for orig_reg in multi.consensus_regions:
            if str(orig_reg.get("region_id") or "") in kept_rids:
                continue
            for aw in orig_reg.get("authority_witnesses") or ():
                if isinstance(aw, Mapping):
                    did = str(aw.get("doc_id") or "")
                    if did and did not in seen_aw_ids:
                        seen_aw_ids.add(did)
                        existing_aw.append(dict(aw))
        if existing_aw:
            new_absence["authority_witnesses"] = existing_aw

        recommended_terms, term_meta = self.select_terms(
            atlas,
            improved_regions[:8],
            multi.coarse_overview,
            new_absence,
            query_text=query_text,
            phrasings=multi.queries,
            q_vec=q_mean,
            max_terms=max_terms,
        )

        new_stats = dict(multi.stats)
        new_stats["k_regions"] = len(improved_regions)
        new_stats["map_improvement"] = {
            "config_sha256": self.config_sha256[:16],
            "weights_sha256": self.weights_sha256[:16],
            "bytes_read_from_text": 0,
            "elapsed_ms": round((monotonic() - t0) * 1000.0, 2),
            "requires_rerender": bool(reg_meta["order_changed"] or len(improved_regions) != len(multi.consensus_regions)),
            "recommended_terms": recommended_terms,
            **reg_meta,
            **term_meta,
        }
        new_cost = dict(multi.map_cost)
        new_cost["bytes_read_from_text"] = 0

        return replace(
            multi,
            consensus_regions=improved_regions,
            absence_summary=new_absence,
            map_cost=new_cost,
            stats=new_stats,
        )

    def improve_bundle(
        self,
        atlas: Atlas,
        bundle: Any,
        *,
        multi: MultiOrientationMap | None = None,
        q_vec: np.ndarray | None = None,
        max_terms: int | None = None,
    ) -> Any:
        """Apply improved corpus-native term selection to an `A/atlas/interpret` `RegionEvidenceBundle`.

        True no-op bypass when `term_scorer` is not active (identity control preserves `bundle` verbatim).
        Preserves all regions, `valid_pointers`, `gaps_and_authority`, and `bytes_read_from_text == 0`.
        """
        if int(getattr(bundle, "bytes_read_from_text", -1)) != 0:
            raise ValueError("Refusing RegionEvidenceBundle with non-zero bytes_read_from_text")
        if (
            atlas.corpus_id != bundle.corpus_id
            or atlas.pin != bundle.version_pin
            or atlas.generation != bundle.generation
        ):
            raise ValueError(
                f"Bundle snapshot mismatch: {atlas.corpus_id}@{atlas.pin[:12]}(g{atlas.generation}) "
                f"!= {bundle.corpus_id}@{bundle.version_pin[:12]}(g{bundle.generation})"
            )

        # True unmodified bypass when no learned term selector is enabled.
        if self.term_scorer is None or self.term_scorer.blend_eta <= 0.0:
            return bundle

        # Validate supplied `multi` strictly before reusing precomputed terms; otherwise compute from `bundle`.
        if multi is not None:
            _verify_atlas_multi_snapshot(atlas, multi)
            mi = (multi.stats or {}).get("map_improvement") or {}
            pre_terms = mi.get("recommended_terms")
            if (
                isinstance(pre_terms, list)
                and pre_terms
                and mi.get("config_sha256") == self.config_sha256[:16]
                and int(mi.get("bytes_read_from_text", -1)) == 0
                and bool(mi.get("term_scorer_applied"))
            ):
                k_terms = self.default_max_terms if max_terms is None else max(1, int(max_terms))
                safe_pre: list[str] = []
                for t in pre_terms[:k_terms]:
                    ts = str(t).strip()
                    if ts and allowed_title(ts):
                        check_text_safe(ts, label="map_improve_bundle_term")
                        safe_pre.append(ts)
                if safe_pre:
                    return replace(bundle, corpus_terms=safe_pre, bytes_read_from_text=0)

        # Compute terms directly from sanitized bundle regions/coarse/gaps using Atlas envelopes (0 text reads).
        reg_like = []
        for r in bundle.regions:
            reg_like.append(
                {
                    "region_id": r.get("region_id", ""),
                    "best_score": r.get("score", 0.0),
                    "phrasing_hits": r.get("phrasing_hits", 1),
                    "representatives": r.get("members") or (),
                    "authority_witnesses": r.get("authority_witnesses") or (),
                }
            )
        terms, _meta = self.select_terms(
            atlas,
            reg_like,
            bundle.coarse_organization,
            bundle.gaps_and_authority,
            query_text=bundle.task,
            phrasings=bundle.phrasings,
            q_vec=q_vec,
            max_terms=max_terms,
        )
        if not terms:
            return bundle
        return replace(bundle, corpus_terms=terms, bytes_read_from_text=0)
