"""Arm 2(b) & Arm 2(c) Training Script — Contrastive Latent Adapter on Corpus-Internal Positives (PLAN & CODE ONLY).

Covers BOTH:
  - Arm 2(b) (`--init identity`): contrastive fine-tune of a light residual adapter `ResidualLatentAdapter`
    on strictly eval-disjoint corpus-internal positives:
      (1) same-document adjacent unit pairs `(u_i, u_{i+1})` from persisted Atlas tensors,
      (2) supersession / authority-chain document pairs `(doc_old, doc_new)` from `env.superseded_by`,
      (3) training-split high-graded harness-cited pairs `(q_task, pos_region_centroid)` + explicit
          shown-but-useless hard-negative centroids.
  - Arm 2(c) (`--init wsp`): WSP-initialised version of (b) whose linear branch `W_lin` is fitted
    STRICTLY on outer `tr_tasks` ONLY (zero overlap with `val_tasks`, grouped by `doc_cluster_id`
    AFTER `PriorScreen` passes!), with zero-initialised residual branch and mandatory pre-step-0
    parity check (`max_abs_diff < 1e-5` on real training queries).

Hardened against every Codex adversarial review finding (#1, #2, #3, #4, #5, #6, #13, #15, #16, #26):
  - PriorScreen built directly from immutable `dataset_tasks.json` held-out records + Atlas title aliases.
  - Complete bidirectional supersession-chain Union-Find over ALL envelopes (active & inactive) before exclusion.
  - Cross-family canonical group IDs + explicit shown-negative hard negatives in InfoNCE + degenerate-batch guard.
  - Lockfile-backed budget reservation BEFORE CUDA allocation + `finally` attempt accounting on abort/crash.
  - Executable S0 & S1 early-kill stage gates with pass/fail receipt JSON.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import monotonic
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import Atlas
from .dataset import (
    DEFAULT_LEARN_DATA as DEFAULT_DATA_ROOT,
    atomic_write_json,
    load_dataset,
    read_json,
    verify_split_leakage,
)
from .eval_offline import hydrate_supervised_tasks
from .train_common import (
    MAX_RUN_GPU_SECONDS,
    PriorScreen,
    StudyBudgetLedger,
    atomic_save_torch_checkpoint,
    configure_cpu_threads,
    require_gpu_approval,
    set_deterministic_seed,
    thermal_pace,
    verify_wsp_parity,
)
from .wsp import compute_ranking_metrics, fit_region_projector, strict_argsort_desc

DEFAULT_DATASET_DIR = DEFAULT_DATA_ROOT / "datasets" / "v2"
DEFAULT_OUT_DIR = DEFAULT_DATA_ROOT / "arm2_checkpoints" / "arm2bc_encoder_adapter"


class ResidualLatentAdapter(nn.Module):
    """Lightweight residual adapter in R^d with exact step-0 identity (2b) or fold-local WSP (2c) parity."""

    def __init__(
        self,
        dim: int = 384,
        *,
        bottleneck: int = 64,
        init_W: np.ndarray | None = None,
        adapt_targets: bool = False,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.bottleneck = int(bottleneck)
        self.adapt_targets = bool(adapt_targets)

        W0 = np.eye(self.dim, dtype=np.float32) if init_W is None else np.asarray(init_W, dtype=np.float32)
        if W0.shape != (self.dim, self.dim) or not bool(np.all(np.isfinite(W0))):
            raise ValueError(f"Invalid init_W: shape={W0.shape}, expected=({self.dim}, {self.dim})")
        self.W_lin = nn.Parameter(torch.from_numpy(W0.copy()))

        self.res_down = nn.Linear(self.dim, self.bottleneck, bias=True)
        self.res_drop = nn.Dropout(dropout)
        self.res_up = nn.Linear(self.bottleneck, self.dim, bias=False)
        nn.init.zeros_(self.res_up.weight)

        if self.adapt_targets:
            self.t_down = nn.Linear(self.dim, self.bottleneck, bias=True)
            self.t_up = nn.Linear(self.bottleneck, self.dim, bias=False)
            nn.init.zeros_(self.t_up.weight)
        else:
            self.t_down = None
            self.t_up = None

    def project_query(self, q: torch.Tensor) -> torch.Tensor:
        base = q @ self.W_lin
        delta = self.res_up(self.res_drop(F.gelu(self.res_down(q))))
        return F.normalize(base + delta, p=2, dim=-1, eps=1e-8)

    def project_target(self, z: torch.Tensor) -> torch.Tensor:
        if not self.adapt_targets or self.t_down is None or self.t_up is None:
            return F.normalize(z, p=2, dim=-1, eps=1e-8)
        delta = self.t_up(F.gelu(self.t_down(z)))
        return F.normalize(z + delta, p=2, dim=-1, eps=1e-8)


def masked_infonce_loss(
    q_proj: torch.Tensor,                      # (B, D) unit vectors
    pos_proj: torch.Tensor,                    # (B, D) unit vectors
    group_ids: torch.Tensor,                   # (B,) int64 canonical doc/chain group IDs
    *,
    hard_neg_vecs: torch.Tensor | None = None, # (B, H, D) optional explicit shown-neg centroids
    hard_neg_mask: torch.Tensor | None = None, # (B, H) bool
    temperature: float = 0.07,
) -> tuple[torch.Tensor, int]:
    """In-batch InfoNCE with false-negative masking + explicit hard negatives; returns (loss, usable_neg_anchors)."""
    bsz = q_proj.shape[0]
    if bsz == 0:
        return q_proj.sum() * 0.0, 0

    logits = (q_proj @ pos_proj.T) / float(temperature)  # (B, B)
    same_group = group_ids.unsqueeze(1) == group_ids.unsqueeze(0)
    eye = torch.eye(bsz, dtype=torch.bool, device=q_proj.device)
    false_neg = same_group & (~eye)
    logits = logits.masked_fill(false_neg, -1e4)
    in_batch_neg_counts = (~same_group).sum(dim=1)  # (B,)

    extra_neg_counts = torch.zeros_like(in_batch_neg_counts)
    if hard_neg_vecs is not None and hard_neg_vecs.shape[1] > 0:
        hn_logits = torch.bmm(hard_neg_vecs, q_proj.unsqueeze(-1)).squeeze(-1) / float(temperature)
        if hard_neg_mask is not None:
            hn_logits = hn_logits.masked_fill(~hard_neg_mask, -1e4)
            extra_neg_counts = hard_neg_mask.sum(dim=1)
        else:
            extra_neg_counts = torch.full_like(in_batch_neg_counts, hard_neg_vecs.shape[1])
        logits = torch.cat([logits, hn_logits], dim=1)

    usable = (in_batch_neg_counts + extra_neg_counts) > 0
    n_usable = int(usable.sum().item())
    if n_usable == 0:
        return q_proj.sum() * 0.0, 0

    labels = torch.arange(bsz, dtype=torch.long, device=q_proj.device)
    loss = F.cross_entropy(logits[usable], labels[usable])
    return loss, n_usable


def _canonical_group_int(key: str) -> int:
    return int(sha256(key.encode("utf-8")).hexdigest()[:15], 16)


def mine_corpus_internal_pairs(
    atlas: Atlas,
    screen: PriorScreen,
    *,
    max_same_doc_pairs: int = 8000,
    max_pairs_per_doc: int = 4,
    max_supersession_pairs: int = 2000,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Mine strictly eval-disjoint corpus-internal positive pairs from persisted Atlas tensors (0 raw text reads).

    Hard leakage guarantee (#4, #5):
      1. Enriches `screen` with Atlas envelope title aliases for every forbidden `doc_id`.
      2. Builds Union-Find connected components over ALL envelopes (active AND inactive) and ALL
         `superseded_by` edges in BOTH directions FIRST.
      3. Marks the entire connected component of ANY forbidden doc as excluded (blocking predecessors
         `A -> held-out H`, successors `H -> B`, and inactive bridge nodes!).
      4. Audits every emitted pair against `screen` and returns `source_doc_ids` for independent verification.
    """
    rng = np.random.default_rng(seed)
    h = atlas.hierarchy
    dim = atlas.dim
    screen.add_atlas_title_aliases(atlas.envelopes)

    all_env_by_id: dict[str, Any] = {str(env.doc_id): env for env in atlas.envelopes}
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    # Step 1: Complete undirected supersession graph over ALL envelopes (active & inactive).
    all_edges: list[tuple[int, int]] = []
    for env in atlas.envelopes:
        for succ_id in env.superseded_by or ():
            succ_env = all_env_by_id.get(str(succ_id))
            if succ_env is not None:
                union(env.doc_idx, succ_env.doc_idx)
                all_edges.append((env.doc_idx, succ_env.doc_idx))

    # Step 2: Mark the ENTIRE connected component of any forbidden envelope!
    forbidden_roots: set[int] = set()
    for env in atlas.envelopes:
        if not screen.is_doc_allowed(env.doc_id, env.title):
            forbidden_roots.add(find(env.doc_idx))

    env_by_idx: dict[int, Any] = {int(env.doc_idx): env for env in atlas.envelopes}
    allowed_active_docs = [
        env.doc_idx
        for env in atlas.envelopes
        if h.doc_active[env.doc_idx] and find(env.doc_idx) not in forbidden_roots
    ]
    allowed_set = set(allowed_active_docs)

    q_vecs: list[np.ndarray] = []
    p_vecs: list[np.ndarray] = []
    g_ids: list[int] = []
    kinds: list[int] = []
    src_doc_ids: list[tuple[str, str]] = []

    # Map every component root to a canonical cross-family integer group ID keyed by corpus + root doc_id!
    def root_group_id(root_idx: int) -> int:
        r_env = env_by_idx.get(root_idx)
        r_did = str(r_env.doc_id) if r_env is not None else str(root_idx)
        return _canonical_group_int(f"{atlas.corpus_id}::{r_did}")

    # 1. Active supersession pairs inside allowed components
    valid_edges = [
        (u, v) for (u, v) in all_edges
        if u in allowed_set and v in allowed_set and find(u) not in forbidden_roots
    ]
    rng.shuffle(valid_edges)
    for old_idx, new_idx in valid_edges[:max_supersession_pairs]:
        e_old, e_new = env_by_idx[old_idx], env_by_idx[new_idx]
        screen.check_corpus_pair(
            doc_ids=[e_old.doc_id, e_new.doc_id],
            titles=[e_old.title, e_new.title],
            label="mine_supersession",
        )
        v_old = h.doc_vecs[old_idx].astype(np.float32)
        v_new = h.doc_vecs[new_idx].astype(np.float32)
        n_old, n_new = float(np.linalg.norm(v_old)), float(np.linalg.norm(v_new))
        if n_old > 1e-6 and n_new > 1e-6:
            q_vecs.append(v_old / n_old)
            p_vecs.append(v_new / n_new)
            g_ids.append(root_group_id(find(old_idx)))
            kinds.append(1)
            src_doc_ids.append((str(e_old.doc_id), str(e_new.doc_id)))

    # 2. Same-document adjacent unit pairs (stratified <= max_pairs_per_doc per active allowed doc)
    unit_doc = np.asarray(atlas.unit_doc_idx, dtype=np.int32)
    bank = atlas.bank_isolated if atlas.bank_isolated is not None else atlas.bank_late
    if bank is not None and int(unit_doc.shape[0]) >= 2:
        doc_units_map: dict[int, list[int]] = {}
        for u_idx in range(int(unit_doc.shape[0])):
            d_idx = int(unit_doc[u_idx])
            if d_idx in allowed_set:
                lst = doc_units_map.setdefault(d_idx, [])
                if len(lst) < max_pairs_per_doc * 2 + 2:
                    lst.append(u_idx)

        doc_keys = list(doc_units_map.keys())
        rng.shuffle(doc_keys)
        u1_list, u2_list, u_dids = [], [], []
        for d_idx in doc_keys:
            if len(u1_list) >= max_same_doc_pairs:
                break
            u_list = doc_units_map[d_idx]
            if len(u_list) < 2:
                continue
            env = env_by_idx[d_idx]
            screen.check_corpus_pair(doc_ids=[env.doc_id], titles=[env.title], label="mine_same_doc")
            starts = list(range(len(u_list) - 1))
            rng.shuffle(starts)
            for st in starts[:max_pairs_per_doc]:
                if len(u1_list) >= max_same_doc_pairs:
                    break
                u1_list.append(u_list[st])
                u2_list.append(u_list[st + 1])
                u_dids.append(d_idx)

        if u1_list:
            v1_all = np.asarray(bank.take_rows(np.asarray(u1_list, dtype=np.int64)), dtype=np.float32)
            v2_all = np.asarray(bank.take_rows(np.asarray(u2_list, dtype=np.int64)), dtype=np.float32)
            n1 = np.linalg.norm(v1_all, axis=1)
            n2 = np.linalg.norm(v2_all, axis=1)
            for i in range(len(u1_list)):
                if n1[i] > 1e-6 and n2[i] > 1e-6:
                    d_idx = u_dids[i]
                    did_str = str(env_by_idx[d_idx].doc_id)
                    q_vecs.append(v1_all[i] / n1[i])
                    p_vecs.append(v2_all[i] / n2[i])
                    g_ids.append(root_group_id(find(d_idx)))
                    kinds.append(0)
                    src_doc_ids.append((did_str, did_str))

    if not q_vecs:
        return {
            "q_vecs": np.zeros((0, dim), dtype=np.float32),
            "p_vecs": np.zeros((0, dim), dtype=np.float32),
            "group_ids": np.zeros((0,), dtype=np.int64),
            "pair_kinds": np.zeros((0,), dtype=np.int32),
            "source_doc_ids": [],
            "doc_to_group_id": {},
        }
    doc_to_gid = {
        str(env_by_idx[d].doc_id): root_group_id(find(d)) for d in allowed_active_docs
    }
    return {
        "q_vecs": np.stack(q_vecs, axis=0).astype(np.float32),
        "p_vecs": np.stack(p_vecs, axis=0).astype(np.float32),
        "group_ids": np.asarray(g_ids, dtype=np.int64),
        "pair_kinds": np.asarray(kinds, dtype=np.int32),
        "source_doc_ids": src_doc_ids,
        "doc_to_group_id": doc_to_gid,
    }


@dataclass
class AdapterTrainConfig:
    run_id: str = "arm2b_adapter_identity_v1"
    init_mode: str = "identity"  # "identity" (Arm 2b) or "wsp" (Arm 2c: fold-local WSP fitted ONLY on tr_tasks!)
    wsp_method: str = "contrastive_ridge"
    dataset_dir: str = str(DEFAULT_DATASET_DIR)
    atlas_dirs: tuple[str, ...] = ()
    out_dir: str = str(DEFAULT_OUT_DIR)
    encoder: str = "bge_isolated"
    split_key: str = "doc_cluster_fold"
    holdout_fold: int = 0
    bottleneck: int = 64
    adapt_targets: bool = False
    batch_size: int = 128
    max_hard_negs: int = 4
    epochs: int = 12
    lr: float = 3e-4
    weight_decay: float = 1e-2
    wsp_anchor_reg: float = 1e-2
    temperature: float = 0.07
    max_gpu_seconds: float = 2700.0  # 0.75 GPU-h aligned with TRAIN_PLAN.md (hard <= 3600s)
    s1_gate_seconds: float = 900.0   # 0.25 GPU-h early kill gate
    s1_min_gain_vs_wsp: float = 0.015
    seed: int = 20261201
    device: str = "cuda"
    confirm_approved: bool = False
    approval_receipt: str = ""


def evaluate_adapter_offline(
    adapter: ResidualLatentAdapter,
    val_tasks: Sequence[Mapping[str, Any]],
    *,
    device: str,
) -> dict[str, float]:
    adapter.eval()
    r3, r5, mrrs, ndcg5 = [], [], [], []
    with torch.no_grad():
        for t in val_tasks:
            active_r = np.flatnonzero(t["all_fine_counts"] > 0)
            if active_r.size == 0 or not t["pos_weights_map"]:
                continue
            q_t = torch.from_numpy(t["q_mean"].astype(np.float32)).unsqueeze(0).to(device)
            c_t = torch.from_numpy(t["all_fine_centroids"][active_r].astype(np.float32)).to(device)
            qp = adapter.project_query(q_t).squeeze(0)
            cp = adapter.project_target(c_t)
            sims = (cp @ qp).cpu().numpy()
            order = strict_argsort_desc(sims)
            ranked = active_r[order].tolist()
            m = compute_ranking_metrics(
                ranked,
                t["pos_weights_map"],
                hard_neg_ids=t["shown_neg_ids"],
                ks=(3, 5),
                total_positives_override=len(t["pos_weights_map"]),
            )
            r3.append(m["recall@3"])
            r5.append(m["recall@5"])
            mrrs.append(m["mrr"])
            ndcg5.append(m["ndcg@5"])
    return {
        "recall@3": round(float(np.mean(r3)) if r3 else 0.0, 4),
        "recall@5": round(float(np.mean(r5)) if r5 else 0.0, 4),
        "mrr": round(float(np.mean(mrrs)) if mrrs else 0.0, 4),
        "ndcg@5": round(float(np.mean(ndcg5)) if ndcg5 else 0.0, 4),
    }


def train_encoder_adapter(cfg: AdapterTrainConfig) -> dict[str, Any]:
    """Train Arm 2(b) or Arm 2(c) contrastive latent adapter (GATED — zero validation leakage)."""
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
    heldout_families = {str(t["corpus_family"]) for t in raw_val} if cfg.split_key == "loco_fold" else set()
    screen = PriorScreen.from_heldout_tasks(raw_val)
    screen.check_path(cfg.dataset_dir)

    all_tasks = [t for t in hydrate_supervised_tasks(meta, arrays) if t["encoder"] == cfg.encoder]
    val_tasks = [t for t in all_tasks if t[cfg.split_key] == cfg.holdout_fold]
    tr_tasks = [t for t in all_tasks if t[cfg.split_key] != cfg.holdout_fold]
    if not tr_tasks or not val_tasks:
        raise ValueError(f"Empty train ({len(tr_tasks)}) or val ({len(val_tasks)}) split on {cfg.split_key}")
    for t in tr_tasks:
        screen.check_training_task(t, label=f"arm2bc:{t['canonical_task_id']}")

    dim = int(tr_tasks[0]["dim"])
    # Fit fold-local WSP reference STRICTLY on `tr_tasks` (ZERO validation overlap for BOTH S1 gate and Arm 2c init!).
    fold_wsp_proj = fit_region_projector(
        tr_tasks,
        method=cfg.wsp_method,
        encoder=cfg.encoder,
        dim=dim,
        inner_group_key="doc_cluster_id",
        seed=cfg.seed,
    )
    if cfg.init_mode == "wsp":
        init_W: np.ndarray | None = fold_wsp_proj.W.astype(np.float32)
    elif cfg.init_mode == "identity":
        init_W = None
    else:
        raise ValueError(f"Unknown init_mode: {cfg.init_mode!r}")

    # Assemble strictly eval-disjoint pairs with cross-family canonical group IDs & explicit hard negatives.
    q_parts, p_parts, g_parts, hn_parts, hnm_parts = [], [], [], [], []
    doc_to_gid_all: dict[str, int] = {}
    pinned_atlas_pins = dict(ds_manifest.get("atlas_pins") or {})
    H = max(1, int(cfg.max_hard_negs))

    for adir in cfg.atlas_dirs:
        screen.check_path(adir)
        atlas = Atlas.load(adir, device="cpu")
        try:
            if atlas.encoder_name != cfg.encoder or atlas.dim != dim:
                continue
            if heldout_families and any(hf in atlas.corpus_id.casefold() for hf in heldout_families):
                continue
            expected_pin = pinned_atlas_pins.get(f"{atlas.corpus_id}@head")
            if expected_pin and atlas.pin != expected_pin:
                raise ValueError(f"Atlas pin drift on {atlas.corpus_id}: {atlas.pin[:12]} != {expected_pin[:12]}")
            mined = mine_corpus_internal_pairs(atlas, screen, seed=cfg.seed)
            doc_to_gid_all.update(mined["doc_to_group_id"])
            n_m = int(mined["q_vecs"].shape[0])
            if n_m > 0:
                q_parts.append(mined["q_vecs"])
                p_parts.append(mined["p_vecs"])
                g_parts.append(mined["group_ids"])
                hn_parts.append(np.zeros((n_m, H, dim), dtype=np.float32))
                hnm_parts.append(np.zeros((n_m, H), dtype=bool))
        finally:
            atlas.close()

    # Harness-cited training-split pairs linked to canonical corpus/cluster group IDs + explicit shown hard negatives!
    for t in tr_tasks:
        pos_c = t["pos_centroids"]
        neg_c = t["neg_centroids"]
        # Link group ID to mined corpus doc group if shared; else canonical doc_cluster_id.
        gid = None
        for did in t.get("pos_doc_ids") or ():
            if did in doc_to_gid_all:
                gid = doc_to_gid_all[did]
                break
        if gid is None:
            gid = _canonical_group_int(f"cluster::{t['corpus_family']}::{t.get('doc_cluster_id') or t['question_sig']}")

        hn_buf = np.zeros((H, dim), dtype=np.float32)
        hnm_buf = np.zeros((H,), dtype=bool)
        if neg_c.ndim == 2 and neg_c.shape[0] > 0:
            take = min(H, int(neg_c.shape[0]))
            hn_buf[:take] = neg_c[:take]
            hnm_buf[:take] = True

        for r_i in range(pos_c.shape[0]):
            for _ in range(4):
                q_parts.append(t["q_mean"][None, :].astype(np.float32))
                p_parts.append(pos_c[r_i : r_i + 1].astype(np.float32))
                g_parts.append(np.asarray([gid], dtype=np.int64))
                hn_parts.append(hn_buf[None, :, :])
                hnm_parts.append(hnm_buf[None, :])

    Q_all = np.concatenate(q_parts, axis=0)
    P_all = np.concatenate(p_parts, axis=0)
    G_all = np.concatenate(g_parts, axis=0)
    HN_all = np.concatenate(hn_parts, axis=0)
    HNM_all = np.concatenate(hnm_parts, axis=0)
    n_pairs = int(Q_all.shape[0])

    # Reserve GPU budget BEFORE CUDA allocation and start timer immediately!
    ledger = StudyBudgetLedger()
    planned_s = min(float(cfg.max_gpu_seconds), MAX_RUN_GPU_SECONDS)
    arm_name = "arm2c_adapter_wsp_init" if cfg.init_mode == "wsp" else "arm2b_adapter_identity_init"
    attempt_id = ledger.reserve_run(cfg.run_id, planned_s, arm=arm_name)
    t0 = monotonic()
    run_status = "aborted"
    run_notes = ""
    best_ckpt = Path(cfg.out_dir) / f"{cfg.run_id}_best.pt"
    best_sha = ""
    stage_receipt: dict[str, Any] = {"run_id": cfg.run_id, "attempt_id": attempt_id, "init_mode": cfg.init_mode}

    try:
        if str(cfg.device).startswith("cuda"):
            thermal_pace(device=cfg.device, fail_closed=True)

        # Compute fold-local WSP val reference for S1 gate
        wsp_ref_adapter = ResidualLatentAdapter(dim=dim, bottleneck=cfg.bottleneck, init_W=fold_wsp_proj.W).to(cfg.device)
        wsp_ref_metrics = evaluate_adapter_offline(wsp_ref_adapter, val_tasks, device=cfg.device)
        wsp_val_ref = 0.5 * wsp_ref_metrics["recall@5"] + 0.5 * wsp_ref_metrics["mrr"]
        del wsp_ref_adapter
        stage_receipt["wsp_val_ref"] = round(wsp_val_ref, 4)

        adapter = ResidualLatentAdapter(
            dim=dim,
            bottleneck=cfg.bottleneck,
            init_W=init_W,
            adapt_targets=cfg.adapt_targets,
        ).to(cfg.device)

        # Mandatory strict `< 1e-5` step-0 parity check on REAL training queries!
        ref_W = np.eye(dim, dtype=np.float32) if init_W is None else init_W
        real_q_batch = np.stack([t["q_mean"] for t in tr_tasks[:16]], axis=0).astype(np.float32)
        parity_diff = verify_wsp_parity(
            lambda x: adapter.project_query(x.to(cfg.device)),
            ref_W,
            test_queries=real_q_batch,
            atol=1e-5,
        )
        stage_receipt["s0_parity_max_abs_diff"] = parity_diff

        W_anchor_t = torch.from_numpy(ref_W.copy()).to(cfg.device)
        opt = torch.optim.AdamW(adapter.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        step0_val = evaluate_adapter_offline(adapter, val_tasks, device=cfg.device)
        best_val = dict(step0_val)
        best_score = 0.5 * step0_val["recall@5"] + 0.5 * step0_val["mrr"]
        s1_checked = False
        rng = np.random.default_rng(cfg.seed)

        for epoch in range(1, cfg.epochs + 1):
            adapter.train()
            perm = rng.permutation(n_pairs)
            for start in range(0, n_pairs, cfg.batch_size):
                ledger.check_step_budget(attempt_id, monotonic() - t0, max_seconds=planned_s)
                if str(cfg.device).startswith("cuda"):
                    thermal_pace(device=cfg.device, fail_closed=True)

                b_idx = perm[start : start + cfg.batch_size]
                if b_idx.size < 4:
                    continue
                qb = torch.from_numpy(Q_all[b_idx]).to(cfg.device)
                pb = torch.from_numpy(P_all[b_idx]).to(cfg.device)
                gb = torch.from_numpy(G_all[b_idx]).to(cfg.device)
                hnb = torch.from_numpy(HN_all[b_idx]).to(cfg.device)
                hnmb = torch.from_numpy(HNM_all[b_idx]).to(cfg.device)

                qp = adapter.project_query(qb)
                pp = adapter.project_target(pb)
                loss, n_usable = masked_infonce_loss(
                    qp, pp, gb, hard_neg_vecs=hnb, hard_neg_mask=hnmb, temperature=cfg.temperature
                )
                if n_usable == 0:
                    continue
                if cfg.wsp_anchor_reg > 0.0:
                    loss = loss + float(cfg.wsp_anchor_reg) * F.mse_loss(adapter.W_lin, W_anchor_t)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()

            ledger.check_step_budget(attempt_id, monotonic() - t0, max_seconds=planned_s)
            val_m = evaluate_adapter_offline(adapter, val_tasks, device=cfg.device)
            comb = 0.5 * val_m["recall@5"] + 0.5 * val_m["mrr"]
            if comb > best_score + 1e-6:
                best_score = comb
                best_val = dict(val_m)
                best_sha = atomic_save_torch_checkpoint(
                    best_ckpt,
                    {"state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()}},
                    metadata={
                        "run_id": cfg.run_id,
                        "attempt_id": attempt_id,
                        "arm": arm_name,
                        "init_mode": cfg.init_mode,
                        "step0_parity_max_abs_diff": parity_diff,
                        "epoch": epoch,
                        "n_train_pairs": n_pairs,
                        "val_metrics": best_val,
                        "step0_metrics": step0_val,
                        "wsp_val_ref": round(wsp_val_ref, 4),
                        "encoder": cfg.encoder,
                        "dim": dim,
                        "bytes_read_from_text": 0,
                    },
                )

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
            arm=arm_name,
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
        "step0_parity_max_abs_diff": parity_diff,
        "step0_val": step0_val,
        "best_val": best_val,
        "wsp_val_ref": round(wsp_val_ref, 4),
        "checkpoint_sha256": best_sha,
    }


def run_cpu_synthetic_smoke() -> dict[str, Any]:
    """0.0 GPU-h CPU-only synthetic check covering BOTH Arm 2(b) identity & Arm 2(c) WSP parity."""
    configure_cpu_threads(4)
    set_deterministic_seed(54321)
    d = 32
    rng = np.random.default_rng(7)
    A = rng.standard_normal((d, d))
    W_wsp, _ = np.linalg.qr(A)
    W_wsp = W_wsp.astype(np.float32)

    ad_id = ResidualLatentAdapter(dim=d, bottleneck=16, init_W=None)
    diff_id = verify_wsp_parity(ad_id.project_query, np.eye(d, dtype=np.float32), atol=1e-6)

    ad_wsp = ResidualLatentAdapter(dim=d, bottleneck=16, init_W=W_wsp)
    diff_wsp = verify_wsp_parity(ad_wsp.project_query, W_wsp, atol=1e-5)

    q = F.normalize(torch.randn(16, d), dim=-1)
    p = F.normalize(q @ torch.from_numpy(W_wsp) + 0.1 * torch.randn(16, d), dim=-1)
    g = torch.tensor([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14], dtype=torch.long)
    hn = F.normalize(torch.randn(16, 2, d), dim=-1)
    hnm = torch.ones((16, 2), dtype=torch.bool)
    opt = torch.optim.AdamW(ad_wsp.parameters(), lr=1e-2)
    losses = []
    for _ in range(3):
        opt.zero_grad()
        loss, n_u = masked_infonce_loss(ad_wsp.project_query(q), ad_wsp.project_target(p), g, hard_neg_vecs=hn, hard_neg_mask=hnm)
        assert n_u == 16
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    # Verify degenerate all-one-group batch with no hard negatives reports n_usable == 0
    _l0, n_u0 = masked_infonce_loss(ad_wsp.project_query(q), ad_wsp.project_target(p), torch.zeros(16, dtype=torch.long))
    assert n_u0 == 0
    return {
        "ok": True,
        "gpu_hours": 0.0,
        "step0_identity_diff": diff_id,
        "step0_wsp_diff": diff_wsp,
        "losses": losses,
        "n_params": sum(x.numel() for x in ad_wsp.parameters()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Arm 2(b)/(c): Contrastive Latent Adapter training (GATED).")
    ap.add_argument("--smoke-cpu", action="store_true", help="Run 0.0 GPU-h synthetic CPU sanity test only.")
    ap.add_argument("--run-id", default="arm2b_adapter_identity_v1")
    ap.add_argument("--init", choices=("identity", "wsp"), default="identity")
    ap.add_argument("--wsp-method", default="contrastive_ridge")
    ap.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    ap.add_argument("--atlas-dirs", nargs="*", default=[])
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--encoder", default="bge_isolated")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--max-gpu-seconds", type=float, default=2700.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--approval-receipt", default="")
    ap.add_argument("--confirm-approved-by-review", action="store_true")
    args = ap.parse_args(argv)

    if args.smoke_cpu:
        res = run_cpu_synthetic_smoke()
        print(f"[arm2bc smoke-cpu] {res}", flush=True)
        return 0

    cfg = AdapterTrainConfig(
        run_id=args.run_id,
        init_mode=args.init,
        wsp_method=args.wsp_method,
        dataset_dir=args.dataset_dir,
        atlas_dirs=tuple(args.atlas_dirs),
        out_dir=args.out_dir,
        encoder=args.encoder,
        epochs=args.epochs,
        max_gpu_seconds=args.max_gpu_seconds,
        device=args.device,
        confirm_approved=args.confirm_approved_by_review,
        approval_receipt=args.approval_receipt,
    )
    res = train_encoder_adapter(cfg)
    print(f"[arm2bc] finished {res}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
