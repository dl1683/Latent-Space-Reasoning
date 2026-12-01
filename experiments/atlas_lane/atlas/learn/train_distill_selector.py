"""Arm 2(a) Training Script — Distilling Clean Interpreter Region & Term Selection (PLAN & CODE ONLY).

SCOPE & COORDINATION WITH `A/atlas/interpret/`:
  - `A/atlas/interpret/` owns text rendering (`RegionEvidenceBundle -> compact human-readable map`).
  - THIS module strictly owns **learned region & corpus-term selection** (`RegionTermSelectorNet`,
    ~0.41M params) consuming ONLY zero-raw-text-read Atlas tensors (`q_vec`, `cand_centroids`,
    `X_reg`, `term_protos`, `X_terms`) and distilling clean interpreter map region/term picks
    together with high-graded loop citation outcomes.
  - Zero raw corpus text bytes are read during training or inference (`bytes_read_from_text == 0`).
  - NEVER run GPU training without review sign-off (`--confirm-approved-by-review`, `--approval-receipt`,
    and `gpu_queue`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import (
    DEFAULT_LEARN_DATA as DEFAULT_DATA_ROOT,
    atomic_write_json,
    load_dataset,
    read_json,
    utc_now,
    verify_split_leakage,
)
from .eval_offline import hydrate_supervised_tasks
from .features import REGION_FEATURE_NAMES, TERM_FEATURE_NAMES
from .train_common import (
    MAX_RUN_GPU_SECONDS,
    PriorScreen,
    StudyBudgetLedger,
    atomic_save_torch_checkpoint,
    configure_cpu_threads,
    require_gpu_approval,
    set_deterministic_seed,
    thermal_pace,
)
from .wsp import compute_ranking_metrics, fit_region_scorer, fit_term_selector, strict_argsort_desc

DEFAULT_DATASET_DIR = DEFAULT_DATA_ROOT / "datasets" / "v2"
DEFAULT_OUT_DIR = DEFAULT_DATA_ROOT / "arm2_checkpoints" / "arm2a_distill_selector"


class _SetSelectorBlock(nn.Module):
    """Permutation-equivariant self-attention + task cross-conditioning block for candidate scoring."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        h = self.norm1(h + attn_out)
        h = self.norm2(h + self.ffn(h))
        return h


class RegionTermSelectorNet(nn.Module):
    """Compact (~0.41M-param) zero-raw-text-read neural region & term selector with zero-init residual heads.

    At step 0, output heads are zero-initialized so predictions equal the exact anchor score,
    guaranteeing safe monotonic warm-start.
    """

    def __init__(
        self,
        *,
        embed_dim: int = 384,
        reg_feat_dim: int = len(REGION_FEATURE_NAMES),
        term_feat_dim: int = len(TERM_FEATURE_NAMES),
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.reg_feat_dim = int(reg_feat_dim)
        self.term_feat_dim = int(term_feat_dim)
        self.d_model = int(d_model)

        self.q_proj = nn.Sequential(
            nn.Linear(embed_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.reg_vec_proj = nn.Linear(embed_dim, d_model)
        self.reg_in = nn.Sequential(
            nn.Linear(d_model * 2 + reg_feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.reg_blocks = nn.ModuleList([_SetSelectorBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.reg_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.reg_head.weight)
        nn.init.zeros_(self.reg_head.bias)

        self.term_vec_proj = nn.Linear(embed_dim, d_model)
        self.term_in = nn.Sequential(
            nn.Linear(d_model * 2 + term_feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.term_blocks = nn.ModuleList([_SetSelectorBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.term_head = nn.Linear(d_model, 1)
        nn.init.zeros_(self.term_head.weight)
        nn.init.zeros_(self.term_head.bias)

    def score_regions(
        self,
        q_vec: torch.Tensor,          # (B, D)
        cand_centroids: torch.Tensor, # (B, M, D)
        x_reg: torch.Tensor,          # (B, M, F_r)
        anchor_scores: torch.Tensor,  # (B, M)
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qh = self.q_proj(q_vec).unsqueeze(1)
        ch = self.reg_vec_proj(cand_centroids)
        h = self.reg_in(torch.cat([ch, ch * qh, x_reg], dim=-1))
        pad_mask = (~valid_mask) if valid_mask is not None else None
        for blk in self.reg_blocks:
            h = blk(h, key_padding_mask=pad_mask)
        delta = self.reg_head(h).squeeze(-1)
        return anchor_scores + delta

    def score_terms(
        self,
        q_vec: torch.Tensor,          # (B, D)
        term_protos: torch.Tensor,    # (B, T, D)
        x_terms: torch.Tensor,        # (B, T, F_t)
        anchor_scores: torch.Tensor,  # (B, T)
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qh = self.q_proj(q_vec).unsqueeze(1)
        ph = self.term_vec_proj(term_protos)
        h = self.term_in(torch.cat([ph, ph * qh, x_terms], dim=-1))
        pad_mask = (~valid_mask) if valid_mask is not None else None
        for blk in self.term_blocks:
            h = blk(h, key_padding_mask=pad_mask)
        delta = self.term_head(h).squeeze(-1)
        return anchor_scores + delta


def pairwise_margin_and_distill_loss(
    scores: torch.Tensor,                   # (N,)
    pos_targets: torch.Tensor,              # (N,) graded relevance >= 0
    *,
    hard_neg_mask: torch.Tensor | None = None,
    teacher_logits: torch.Tensor | None = None,
    margin: float = 0.35,
    hard_neg_weight: float = 2.0,
    distill_weight: float = 0.35,
    distill_temp: float = 1.5,
) -> torch.Tensor:
    """Graded hard-negative pairwise margin loss + exact listwise KL distillation (summed over 1-D list)."""
    pos_idx = torch.nonzero(pos_targets > 0.0, as_tuple=False).squeeze(-1)
    neg_idx = torch.nonzero(pos_targets <= 0.0, as_tuple=False).squeeze(-1)
    loss = scores.sum() * 0.0

    if pos_idx.numel() > 0 and neg_idx.numel() > 0:
        s_pos = scores[pos_idx].unsqueeze(1)  # (P, 1)
        s_neg = scores[neg_idx].unsqueeze(0)  # (1, Nn)
        # Weight pairs by graded target gain so novel/followup-cited items carry higher weight!
        gain_w = torch.clamp(pos_targets[pos_idx], min=0.25, max=3.0).unsqueeze(1)  # (P, 1)
        pw = F.relu(float(margin) - (s_pos - s_neg)) * gain_w
        if hard_neg_mask is not None:
            hn_w = torch.where(
                hard_neg_mask[neg_idx],
                torch.full_like(neg_idx, float(hard_neg_weight), dtype=scores.dtype),
                torch.ones_like(neg_idx, dtype=scores.dtype),
            ).unsqueeze(0)
            w_mat = gain_w * hn_w
            loss = loss + (F.relu(float(margin) - (s_pos - s_neg)) * w_mat).sum() / torch.clamp(w_mat.sum(), min=1.0)
        else:
            loss = loss + pw.sum() / torch.clamp(gain_w.sum() * neg_idx.numel(), min=1.0)

    if teacher_logits is not None and scores.numel() >= 2:
        t = float(distill_temp)
        log_p = F.log_softmax(scores / t, dim=0)
        q_t = F.softmax(teacher_logits / t, dim=0)
        # Exact KL over 1-D list: use reduction="sum" (batchmean on 1-D divides by N!).
        kl = F.kl_div(log_p, q_t, reduction="sum") * (t * t)
        loss = loss + float(distill_weight) * kl
    return loss


@dataclass
class DistillTrainConfig:
    run_id: str = "arm2a_distill_selector_v1"
    dataset_dir: str = str(DEFAULT_DATASET_DIR)
    teacher_targets_jsonl: str = ""
    teacher_targets_sha256: str = ""
    out_dir: str = str(DEFAULT_OUT_DIR)
    encoder: str = "bge_isolated"
    holdout_fold: int = 0
    split_key: str = "doc_cluster_fold"
    min_train_tasks: int = 120  # Per TRAIN_PLAN.md prerequisite before launching neural selector
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    epochs: int = 25
    lr: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    max_gpu_seconds: float = 1800.0  # 0.50 GPU-h default, hard-capped <= 1.0 GPU-h
    s1_gate_seconds: float = 900.0   # 0.25 GPU-h early kill gate
    s1_min_gain_vs_wsp: float = 0.015
    seed: int = 20261201
    device: str = "cuda"
    confirm_approved: bool = False
    approval_receipt: str = ""


def _load_verified_teacher_targets(
    path: Path | None,
    expected_sha256: str,
    screen: PriorScreen,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load SHA-256 verified clean interpreter teacher targets keyed by (question_sig, atlas_pin)."""
    if path is None:
        return {}
    screen.check_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Teacher targets JSONL missing: {path}")
    raw = path.read_bytes()
    actual = sha256(raw).hexdigest()
    exp = str(expected_sha256 or "").strip()
    if not exp or actual != exp:
        raise ValueError(f"Teacher targets SHA-256 missing or mismatch ({actual[:16]} != {exp[:16]})")
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for line in raw.decode("utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        row = json.loads(s)
        qsig = str(row.get("question_sig") or "")
        pin = str(row.get("atlas_pin") or "")
        if qsig:
            out[(qsig, pin)] = {
                "region_scores": dict(row.get("region_scores") or {}),
                "term_scores": dict(row.get("term_scores") or {}),
            }
    return out


def _standardize_tensor(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    z = np.clip((x.astype(np.float32) - mean) / std, -5.0, 5.0)
    return torch.from_numpy(z)


def _zscore_np(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.size <= 1:
        return np.zeros_like(a)
    sd = float(np.std(a))
    return ((a - float(np.mean(a))) / sd) if sd > 1e-8 else np.zeros_like(a)


def evaluate_selector_offline(
    model: RegionTermSelectorNet,
    val_tasks: Sequence[Mapping[str, Any]],
    *,
    reg_mean: np.ndarray,
    reg_std: np.ndarray,
    term_mean: np.ndarray,
    term_std: np.ndarray,
    device: str,
) -> dict[str, float]:
    model.eval()
    reg_r3, reg_mrr, reg_n5 = [], [], []
    term_p8, term_n8 = [], []
    with torch.no_grad():
        for t in val_tasks:
            q_t = torch.from_numpy(t["q_mean"].astype(np.float32)).unsqueeze(0).to(device)
            if len(t["cand_r_ids"]) > 0 and t["pos_weights_map"]:
                c_t = torch.from_numpy(t["cand_centroids"].astype(np.float32)).unsqueeze(0).to(device)
                xr_t = _standardize_tensor(t["X_reg"], reg_mean, reg_std).unsqueeze(0).to(device)
                anc_r = torch.from_numpy(_zscore_np(t["anchor_reg_scores"])).unsqueeze(0).to(device)
                sc_r = model.score_regions(q_t, c_t, xr_t, anc_r).squeeze(0).cpu().numpy()
                order = strict_argsort_desc(sc_r, tie_breaker=t["anchor_reg_scores"])
                ranked = [int(t["cand_r_ids"][i]) for i in order]
                m = compute_ranking_metrics(
                    ranked,
                    t["pos_weights_map"],
                    hard_neg_ids=t["shown_neg_ids"],
                    ks=(3, 5),
                    total_positives_override=len(t["pos_weights_map"]),
                )
                reg_r3.append(m["recall@3"])
                reg_mrr.append(m["mrr"])
                reg_n5.append(m["ndcg@5"])
            if len(t["cand_terms"]) >= 2 and float(t["y_term_useful"].sum()) > 0.0:
                p_t = torch.from_numpy(t["term_protos"].astype(np.float32)).unsqueeze(0).to(device)
                xt_t = _standardize_tensor(t["X_terms"], term_mean, term_std).unsqueeze(0).to(device)
                anc_t = torch.from_numpy(_zscore_np(t["heur_term_scores"])).unsqueeze(0).to(device)
                sc_t = model.score_terms(q_t, p_t, xt_t, anc_t).squeeze(0).cpu().numpy()
                order = strict_argsort_desc(sc_t, tie_breaker=t["heur_term_scores"]).tolist()
                pos_map = {int(i): float(v) for i, v in enumerate(t["y_term_useful"]) if v > 0.0}
                mt = compute_ranking_metrics(order, pos_map, ks=(8,))
                term_p8.append(mt["precision@8"])
                term_n8.append(mt["ndcg@8"])
    return {
        "reg_recall@3": round(float(np.mean(reg_r3)) if reg_r3 else 0.0, 4),
        "reg_mrr": round(float(np.mean(reg_mrr)) if reg_mrr else 0.0, 4),
        "reg_ndcg@5": round(float(np.mean(reg_n5)) if reg_n5 else 0.0, 4),
        "term_precision@8": round(float(np.mean(term_p8)) if term_p8 else 0.0, 4),
        "term_ndcg@8": round(float(np.mean(term_n8)) if term_n8 else 0.0, 4),
    }


def _compute_wsp_val_reference(
    tr_tasks: Sequence[Mapping[str, Any]],
    val_tasks: Sequence[Mapping[str, Any]],
    *,
    seed: int,
) -> float:
    """Fold-local Arm 1 WSP baseline (reg_ndcg@5 + term_ndcg@8) strictly fitted on `tr_tasks` for S1 gate."""
    s_reg = fit_region_scorer(tr_tasks, method="within_task_ridge", inner_group_key="doc_cluster_id", seed=seed)
    s_term = fit_term_selector(tr_tasks, method="within_task_ridge", inner_group_key="doc_cluster_id", seed=seed)
    rn5, tn8 = [], []
    for t in val_tasks:
        if len(t["cand_r_ids"]) > 0 and t["pos_weights_map"]:
            sc = s_reg.score(t["X_reg"], anchor_scores=t["anchor_reg_scores"])
            ord_r = strict_argsort_desc(sc, tie_breaker=t["anchor_reg_scores"])
            ranked = [int(t["cand_r_ids"][i]) for i in ord_r]
            rn5.append(
                compute_ranking_metrics(
                    ranked, t["pos_weights_map"], ks=(5,), total_positives_override=len(t["pos_weights_map"])
                )["ndcg@5"]
            )
        if len(t["cand_terms"]) >= 2 and float(t["y_term_useful"].sum()) > 0.0:
            sc_t = s_term.score(t["X_terms"], anchor_scores=t["heur_term_scores"])
            ord_t = strict_argsort_desc(sc_t, tie_breaker=t["heur_term_scores"]).tolist()
            pos_map = {int(i): float(v) for i, v in enumerate(t["y_term_useful"]) if v > 0.0}
            tn8.append(compute_ranking_metrics(ord_t, pos_map, ks=(8,))["ndcg@8"])
    return float((np.mean(rn5) if rn5 else 0.0) + (np.mean(tn8) if tn8 else 0.0))


def train_distill_selector(cfg: DistillTrainConfig) -> dict[str, Any]:
    """Train Arm 2(a) RegionTermSelectorNet (GATED — enforces approval receipt, queue, RAM/VRAM, S0/S1 gates)."""
    configure_cpu_threads(4)
    set_deterministic_seed(cfg.seed)

    ds_manifest = read_json(Path(cfg.dataset_dir) / "manifest.json")
    require_gpu_approval(
        device=cfg.device,
        confirm_approved=cfg.confirm_approved,
        approval_receipt_path=cfg.approval_receipt or None,
        run_id=cfg.run_id,
        expected_dataset_sha256=str(ds_manifest["dataset_tasks_sha256"]),
        allow_cpu_synthetic=False,
    )

    meta, arrays = load_dataset(cfg.dataset_dir)
    leak = verify_split_leakage(meta["tasks"])
    if not leak["all_clean"]:
        raise AssertionError(f"Refusing leaky dataset: {leak}")

    # Build PriorScreen from immutable dataset_tasks.json records BEFORE hydration!
    raw_enc_sup = [t for t in meta["tasks"] if t.get("has_supervision") and t["encoder"] == cfg.encoder]
    raw_val = [t for t in raw_enc_sup if t[cfg.split_key] == cfg.holdout_fold]
    screen = PriorScreen.from_heldout_tasks(raw_val)
    screen.check_path(cfg.dataset_dir)

    all_tasks = [t for t in hydrate_supervised_tasks(meta, arrays) if t["encoder"] == cfg.encoder]
    val_tasks = [t for t in all_tasks if t[cfg.split_key] == cfg.holdout_fold]
    tr_tasks = [t for t in all_tasks if t[cfg.split_key] != cfg.holdout_fold]
    if len(tr_tasks) < int(cfg.min_train_tasks):
        raise ValueError(
            f"Cohort prerequisite unmet: {len(tr_tasks)} training tasks < min_train_tasks={cfg.min_train_tasks}. "
            "Accumulate multi-iteration loop supervision before training neural selector."
        )
    if not val_tasks:
        raise ValueError(f"Empty validation split on {cfg.split_key}={cfg.holdout_fold}")
    for t in tr_tasks:
        screen.check_training_task(t, label=f"arm2a:{t['canonical_task_id']}")

    teacher_map = (
        _load_verified_teacher_targets(Path(cfg.teacher_targets_jsonl), cfg.teacher_targets_sha256, screen)
        if cfg.teacher_targets_jsonl
        else {}
    )
    reg_x_list = [t["X_reg"] for t in tr_tasks if t["X_reg"].shape[0] > 0]
    term_x_list = [t["X_terms"] for t in tr_tasks if t["X_terms"].shape[0] > 0]
    if not reg_x_list or not term_x_list:
        raise ValueError("Refusing to train selector with empty region or term candidate matrices")

    reg_x_all = np.concatenate(reg_x_list, axis=0).astype(np.float32)
    reg_mean = reg_x_all.mean(axis=0)
    reg_std = np.where(reg_x_all.std(axis=0) > 1e-6, reg_x_all.std(axis=0), 1.0).astype(np.float32)
    term_x_all = np.concatenate(term_x_list, axis=0).astype(np.float32)
    term_mean = term_x_all.mean(axis=0)
    term_std = np.where(term_x_all.std(axis=0) > 1e-6, term_x_all.std(axis=0), 1.0).astype(np.float32)

    wsp_val_ref = _compute_wsp_val_reference(tr_tasks, val_tasks, seed=cfg.seed)

    # Reserve GPU budget atomically BEFORE CUDA allocation and start timer immediately!
    ledger = StudyBudgetLedger()
    planned_s = min(float(cfg.max_gpu_seconds), MAX_RUN_GPU_SECONDS)
    attempt_id = ledger.reserve_run(cfg.run_id, planned_s, arm="arm2a_distill_selector")
    t0 = monotonic()
    run_status = "aborted"
    run_notes = ""
    best_ckpt = Path(cfg.out_dir) / f"{cfg.run_id}_best.pt"
    best_sha = ""
    stage_receipt: dict[str, Any] = {"run_id": cfg.run_id, "attempt_id": attempt_id, "wsp_val_ref": round(wsp_val_ref, 4)}

    try:
        if str(cfg.device).startswith("cuda"):
            thermal_pace(device=cfg.device, fail_closed=True)
        dim = int(tr_tasks[0]["dim"])
        model = RegionTermSelectorNet(
            embed_dim=dim,
            reg_feat_dim=len(REGION_FEATURE_NAMES),
            term_feat_dim=len(TERM_FEATURE_NAMES),
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
        ).to(cfg.device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        step0_val = evaluate_selector_offline(
            model, val_tasks, reg_mean=reg_mean, reg_std=reg_std, term_mean=term_mean, term_std=term_std, device=cfg.device
        )
        best_val = dict(step0_val)
        best_score = step0_val["reg_ndcg@5"] + step0_val["term_ndcg@8"]
        s1_checked = False
        rng = np.random.default_rng(cfg.seed)
        pin_lookup = {str(t["canonical_task_id"]): str(t.get("atlas_pin") or "") for t in meta["tasks"]}

        for epoch in range(1, cfg.epochs + 1):
            model.train()
            order_idx = rng.permutation(len(tr_tasks))
            for idx in order_idx:
                ledger.check_step_budget(attempt_id, monotonic() - t0, max_seconds=planned_s)
                if str(cfg.device).startswith("cuda"):
                    thermal_pace(device=cfg.device, fail_closed=True)

                t = tr_tasks[int(idx)]
                q_t = torch.from_numpy(t["q_mean"].astype(np.float32)).unsqueeze(0).to(cfg.device)
                t_info = teacher_map.get((t["question_sig"], pin_lookup.get(t["canonical_task_id"], "")), {})
                loss = torch.zeros((), device=cfg.device)

                if len(t["cand_r_ids"]) >= 2 and float(t["y_reg_pos"].sum()) > 0.0:
                    c_t = torch.from_numpy(t["cand_centroids"].astype(np.float32)).unsqueeze(0).to(cfg.device)
                    xr_t = _standardize_tensor(t["X_reg"], reg_mean, reg_std).unsqueeze(0).to(cfg.device)
                    anc_r = torch.from_numpy(_zscore_np(t["anchor_reg_scores"])).unsqueeze(0).to(cfg.device)
                    pred_r = model.score_regions(q_t, c_t, xr_t, anc_r).squeeze(0)
                    y_r = torch.from_numpy(t["y_reg_weight"].astype(np.float32)).to(cfg.device)
                    hn_r = torch.from_numpy(t["y_reg_shown_neg"] > 0.5).to(cfg.device)
                    t_reg_map = t_info.get("region_scores") or {}
                    t_reg_logits = (
                        torch.tensor([float(t_reg_map.get(f"R{int(rid)}", 0.0)) for rid in t["cand_r_ids"]], device=cfg.device)
                        if t_reg_map
                        else None
                    )
                    loss = loss + pairwise_margin_and_distill_loss(
                        pred_r, y_r, hard_neg_mask=hn_r, teacher_logits=t_reg_logits
                    )

                if len(t["cand_terms"]) >= 2 and float(t["y_term_useful"].sum()) > 0.0:
                    p_t = torch.from_numpy(t["term_protos"].astype(np.float32)).unsqueeze(0).to(cfg.device)
                    xt_t = _standardize_tensor(t["X_terms"], term_mean, term_std).unsqueeze(0).to(cfg.device)
                    anc_t = torch.from_numpy(_zscore_np(t["heur_term_scores"])).unsqueeze(0).to(cfg.device)
                    pred_t = model.score_terms(q_t, p_t, xt_t, anc_t).squeeze(0)
                    y_t = torch.from_numpy(
                        (t["y_term_useful"] + 0.5 * t["y_term_novel_useful"]).astype(np.float32)
                    ).to(cfg.device)
                    t_term_map = t_info.get("term_scores") or {}
                    t_term_logits = (
                        torch.tensor([float(t_term_map.get(tm, 0.0)) for tm in t["cand_terms"]], device=cfg.device)
                        if t_term_map
                        else None
                    )
                    loss = loss + pairwise_margin_and_distill_loss(pred_t, y_t, teacher_logits=t_term_logits)

                if loss.requires_grad:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    opt.step()

            ledger.check_step_budget(attempt_id, monotonic() - t0, max_seconds=planned_s)
            val_m = evaluate_selector_offline(
                model, val_tasks, reg_mean=reg_mean, reg_std=reg_std, term_mean=term_mean, term_std=term_std, device=cfg.device
            )
            comb = val_m["reg_ndcg@5"] + val_m["term_ndcg@8"]
            if comb > best_score + 1e-6:
                best_score = comb
                best_val = dict(val_m)
                best_sha = atomic_save_torch_checkpoint(
                    best_ckpt,
                    {
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "reg_mean": torch.from_numpy(reg_mean),
                        "reg_std": torch.from_numpy(reg_std),
                        "term_mean": torch.from_numpy(term_mean),
                        "term_std": torch.from_numpy(term_std),
                    },
                    metadata={
                        "run_id": cfg.run_id,
                        "attempt_id": attempt_id,
                        "arm": "arm2a_distill_selector",
                        "epoch": epoch,
                        "val_metrics": best_val,
                        "step0_metrics": step0_val,
                        "wsp_val_ref": round(wsp_val_ref, 4),
                        "encoder": cfg.encoder,
                        "dim": dim,
                        "bytes_read_from_text": 0,
                    },
                )

            # Executable S1 early kill gate (at <= 0.25 GPU-h or midpoint epoch)
            if not s1_checked and ((monotonic() - t0) >= float(cfg.s1_gate_seconds) or epoch == max(1, cfg.epochs // 2)):
                s1_checked = True
                passed_s1 = best_score >= wsp_val_ref + float(cfg.s1_min_gain_vs_wsp)
                stage_receipt["s1_gate"] = {
                    "epoch": epoch,
                    "elapsed_s": round(monotonic() - t0, 2),
                    "best_score": round(best_score, 4),
                    "wsp_val_ref": round(wsp_val_ref, 4),
                    "passed": passed_s1,
                }
                if not passed_s1:
                    run_status = "killed_s1_gate"
                    run_notes = f"S1 kill: best={best_score:.4f} < wsp_ref+gain={wsp_val_ref + cfg.s1_min_gain_vs_wsp:.4f}"
                    break
        else:
            run_status = "completed"
    except Exception as exc:
        run_notes = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        wall_s = monotonic() - t0
        gpu_s = wall_s if str(cfg.device).startswith("cuda") else 0.0
        ledger.finalize_attempt(
            attempt_id,
            run_id=cfg.run_id,
            arm="arm2a_distill_selector",
            active_gpu_seconds=gpu_s,
            wall_seconds=wall_s,
            training_tokens=0,
            status=run_status,
            checkpoint_path=str(best_ckpt) if best_sha else "",
            checkpoint_sha256=best_sha,
            notes=run_notes,
        )
        atomic_write_json(Path(cfg.out_dir) / f"{cfg.run_id}_stage_receipt.json", {**stage_receipt, "status": run_status, "notes": run_notes})

    return {
        "run_id": cfg.run_id,
        "attempt_id": attempt_id,
        "status": run_status,
        "step0_val": step0_val,
        "best_val": best_val,
        "wsp_val_ref": round(wsp_val_ref, 4),
        "checkpoint_sha256": best_sha,
    }


def run_cpu_synthetic_smoke() -> dict[str, Any]:
    """0.0 GPU-h CPU-only synthetic verification (zero real GPU training)."""
    configure_cpu_threads(4)
    set_deterministic_seed(12345)
    d = 32
    model = RegionTermSelectorNet(embed_dim=d, d_model=32, n_heads=4, n_layers=1)
    q = F.normalize(torch.randn(2, d), dim=-1)
    c = F.normalize(torch.randn(2, 6, d), dim=-1)
    xr = torch.randn(2, 6, len(REGION_FEATURE_NAMES))
    anc_r = torch.randn(2, 6)
    p = F.normalize(torch.randn(2, 8, d), dim=-1)
    xt = torch.randn(2, 8, len(TERM_FEATURE_NAMES))
    anc_t = torch.randn(2, 8)

    with torch.no_grad():
        s0_r = model.score_regions(q, c, xr, anc_r)
        s0_t = model.score_terms(q, p, xt, anc_t)
    assert float((s0_r - anc_r).abs().max()) < 1e-6, "Step-0 region anchor parity failed"
    assert float((s0_t - anc_t).abs().max()) < 1e-6, "Step-0 term anchor parity failed"

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    y_r = torch.tensor([1.5, 0.0, 0.0, 1.0, 0.0, 0.0])
    y_t = torch.tensor([2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    t_logits = torch.tensor([2.0, 1.5, 0.1, -0.5, -0.5, -0.8, -1.0, -1.2])
    losses = []
    for _ in range(3):
        opt.zero_grad()
        sr = model.score_regions(q, c, xr, anc_r)[0]
        st = model.score_terms(q, p, xt, anc_t)[0]
        loss = pairwise_margin_and_distill_loss(sr, y_r) + pairwise_margin_and_distill_loss(st, y_t, teacher_logits=t_logits)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    return {"ok": True, "gpu_hours": 0.0, "losses": losses, "n_params": sum(p.numel() for p in model.parameters())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Arm 2(a): Distill clean interpreter region & term selection (GATED).")
    ap.add_argument("--smoke-cpu", action="store_true", help="Run 0.0 GPU-h synthetic CPU sanity test only.")
    ap.add_argument("--run-id", default="arm2a_distill_selector_v1")
    ap.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    ap.add_argument("--teacher-targets", default="")
    ap.add_argument("--teacher-sha256", default="")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--encoder", default="bge_isolated")
    ap.add_argument("--min-train-tasks", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--max-gpu-seconds", type=float, default=1800.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--approval-receipt", default="")
    ap.add_argument("--confirm-approved-by-review", action="store_true")
    args = ap.parse_args(argv)

    if args.smoke_cpu:
        res = run_cpu_synthetic_smoke()
        print(f"[arm2a smoke-cpu] {res}", flush=True)
        return 0

    cfg = DistillTrainConfig(
        run_id=args.run_id,
        dataset_dir=args.dataset_dir,
        teacher_targets_jsonl=args.teacher_targets,
        teacher_targets_sha256=args.teacher_sha256,
        out_dir=args.out_dir,
        encoder=args.encoder,
        min_train_tasks=args.min_train_tasks,
        epochs=args.epochs,
        max_gpu_seconds=args.max_gpu_seconds,
        device=args.device,
        confirm_approved=args.confirm_approved_by_review,
        approval_receipt=args.approval_receipt,
    )
    res = train_distill_selector(cfg)
    print(f"[arm2a] finished {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
