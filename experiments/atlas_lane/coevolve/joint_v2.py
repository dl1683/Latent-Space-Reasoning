"""Differentiable V2 co-evolution reader and validated multi-objective loss (no jobs launched).

Fixes every Round 1 objective and validation blocker (Codex #5, Agy B4 & B10):
- Bit-for-bit forward parity with model_v2.py at WSP initialization.
- Supports both single-query (D,) and batched (B, D) inputs.
- Calibrated bounded temperature tau (default 0.07) removing v1's untempered 2.713-nat KL floor
  and +/-0.15*tanh gradient saturation.
- Strict torch.bool dtype, shape, device, finiteness, zero-norm, disjointness, and in-range
  nonnegative integer index validation on every mask and paired-credit input.
- Returns explicit LossBreakdown(total, active_objectives, has_signal, components) so empty
  batches skip backward/optimizer.step/weight-decay entirely.
- Zero-collision semantic term alignment loss matching serving features identically.
- Witness-conditioned 3-class authority cross-entropy keeping unresolved distinct from missing.
- Duplicate-excluding, isolated-unit-masked reconstruction loss.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model_v2 import (
    AUTH_FEAT_DIM,
    NUM_RELS,
    RANK_FEAT_DIM,
    SET_HEAD_DIM,
    WeightsV2,
    Z_CLIP,
)


def _norm_nz_torch(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    norms = x.norm(dim=-1, keepdim=True)
    safe = torch.where(norms > eps, norms, torch.ones_like(norms))
    return torch.where(norms > eps, x / safe, torch.zeros_like(x))


def _require_bool_mask(mask: torch.Tensor | None, expected_shape: tuple[int, ...],
                       device: torch.device, name: str) -> torch.Tensor:
    if mask is None:
        raise ValueError(f"{name} mask is required")
    if not isinstance(mask, torch.Tensor) or mask.dtype is not torch.bool:
        raise TypeError(f"{name} mask must be a torch.bool tensor, got {getattr(mask, 'dtype', type(mask))}")
    if tuple(mask.shape) != tuple(expected_shape):
        raise ValueError(f"{name} mask shape {tuple(mask.shape)} != expected {tuple(expected_shape)}")
    if mask.device != device:
        raise ValueError(f"{name} mask device {mask.device} != {device}")
    return mask


def _require_finite_tensor(t: torch.Tensor, name: str, *, nonzero_rows: bool = False) -> torch.Tensor:
    if not isinstance(t, torch.Tensor) or not torch.isfinite(t).all():
        raise ValueError(f"{name} must be a finite tensor")
    if nonzero_rows and t.numel() > 0:
        if (t.norm(dim=-1) <= 1e-12).any():
            raise ValueError(f"{name} contains zero-norm observed vector")
    return t


@dataclass(frozen=True)
class LossBreakdown:
    total: torch.Tensor
    has_signal: bool
    active_objectives: dict[str, int]
    components: dict[str, float]


@dataclass(frozen=True)
class SlateOutputs:
    direct_scores: torch.Tensor     # (K,) or (B, K)
    transport_scores: torch.Tensor  # (K,) or (B, K)
    calibrated_logits: torch.Tensor # (K,) or (B, K) temperature-scaled set-refined logits
    auth_logits: torch.Tensor       # (K, 3) or (B, K, 3)
    term_context: torch.Tensor      # (K, R) or (B, K, R) normalized 3-vec term query context
    f_id: torch.Tensor              # (K, R)
    z_out: torch.Tensor             # (K, R)
    z_in: torch.Tensor              # (K, R)
    ctx_out: torch.Tensor           # (K, R)
    ctx_in: torch.Tensor            # (K, R)


class JointReaderV2(nn.Module):
    """Differentiable co-evolution graph sharing exact parameter layout with WeightsV2."""

    def __init__(self, weights: WeightsV2):
        super().__init__()
        weights.validate()
        for f in fields(WeightsV2):
            name = f.name
            val = torch.as_tensor(getattr(weights, name), dtype=torch.float32).clone()
            if name in ("rank_mean", "rank_scale"):
                self.register_buffer(name, val)
            else:
                setattr(self, name, nn.Parameter(val))
        # Updatable standardization momentum (0.0 keeps exact WSP parity until training enables updates).
        self.register_buffer("stat_momentum", torch.tensor(0.0, dtype=torch.float32))

    def export_weights(self) -> WeightsV2:
        """Export current parameters to a validated immutable NumPy WeightsV2 pack."""
        data = {}
        for f in fields(WeightsV2):
            tensor = getattr(self, f.name).detach().cpu().numpy().astype(np.float32)
            data[f.name] = tensor
        # Clamp log_temp into valid bounds on export.
        data["log_temp"] = np.clip(data["log_temp"], math.log(0.02), math.log(0.50)).astype(np.float32)
        out = WeightsV2(**data)
        out.validate()
        return out

    def temperature(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.log_temp[0], math.log(0.02), math.log(0.50)))

    def encode_slate(
        self,
        units: torch.Tensor,
        mu_bg: torch.Tensor,
        agg_out_raw: torch.Tensor,
        mask_out: torch.Tensor,
        agg_in_raw: torch.Tensor,
        mask_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute identity-preserving directed role codes over a slate from centered donor rows.

        Args:
            units: (K, D) unit-normalized focal donor vectors.
            mu_bg: (D,) corpus background mean.
            agg_out_raw: (NUM_RELS, K, D) weighted mean of centered outgoing neighbor donor vectors
                (with focal / withheld target excluded by caller for masked reconstruction).
            mask_out: (NUM_RELS, K) binary {0, 1} channel presence mask.
            agg_in_raw: (NUM_RELS, K, D) weighted mean of centered incoming neighbor donor vectors.
            mask_in: (NUM_RELS, K) binary {0, 1} channel presence mask.
        """
        _require_finite_tensor(units, "units", nonzero_rows=True)
        _require_finite_tensor(mu_bg, "mu_bg")
        _require_finite_tensor(agg_out_raw, "agg_out_raw")
        _require_finite_tensor(agg_in_raw, "agg_in_raw")

        vc = _norm_nz_torch(units - mu_bg.unsqueeze(0))
        f_id = _norm_nz_torch(vc @ self.w_id)

        # Project aggregated neighbor centered donor vectors through w_id, then directed A_out / A_in.
        c_out = torch.zeros_like(f_id)
        c_in = torch.zeros_like(f_id)
        for r_type in range(NUM_RELS):
            m_o = mask_out[r_type].unsqueeze(-1)
            m_i = mask_in[r_type].unsqueeze(-1)
            n_o = agg_out_raw[r_type] @ self.w_id
            n_i = agg_in_raw[r_type] @ self.w_id
            c_out = c_out + self.omega_out[r_type] * (n_o @ self.a_out[r_type]) * m_o
            c_in = c_in + self.omega_in[r_type] * (n_i @ self.a_in[r_type]) * m_i

        ctx_out = _norm_nz_torch(c_out)
        ctx_in = _norm_nz_torch(c_in)
        alpha = torch.sigmoid(self.logit_self[0])
        z_out = _norm_nz_torch(alpha * f_id + (1.0 - alpha) * ctx_out)
        z_in = _norm_nz_torch(alpha * f_id + (1.0 - alpha) * ctx_in)
        return f_id, z_out, z_in, ctx_out, ctx_in

    def forward(
        self,
        query: torch.Tensor,
        units: torch.Tensor,
        mu_bg: torch.Tensor,
        agg_out_f: torch.Tensor,
        mask_out: torch.Tensor,
        agg_in_f: torch.Tensor,
        mask_in: torch.Tensor,
        auth_feat: torch.Tensor,
        *,
        edge_adj: torch.Tensor | None = None,
        same_doc: torch.Tensor | None = None,
        transport_override: torch.Tensor | None = None,
        agg_is_donor_space: bool = False,
    ) -> SlateOutputs:
        """Forward pass over one slate (query: (D,) or (B, D); units: (K, D)).

        When agg_is_donor_space=False, agg_out_f / agg_in_f have shape (NUM_RELS, K, R) already
        aggregated in f_id space (matching encode_state_v2 bit-for-bit). When True, they have
        shape (NUM_RELS, K, D) in centered donor space so gradients flow into w_id through neighbors.
        """
        _require_finite_tensor(query, "query", nonzero_rows=True)
        _require_finite_tensor(units, "units", nonzero_rows=True)
        _require_finite_tensor(auth_feat, "auth_feat")
        if query.ndim == 1:
            batched = False
            q_batch = F.normalize(query.unsqueeze(0), dim=-1, eps=1e-8)
        elif query.ndim == 2:
            batched = True
            q_batch = F.normalize(query, dim=-1, eps=1e-8)
        else:
            raise ValueError(f"query must be 1D or 2D, got {tuple(query.shape)}")

        k_len = units.shape[0]
        if auth_feat.shape != (k_len, AUTH_FEAT_DIM):
            raise ValueError(f"auth_feat shape {tuple(auth_feat.shape)} != ({k_len}, {AUTH_FEAT_DIM})")

        if agg_is_donor_space:
            f_id, z_out, z_in, ctx_out, ctx_in = self.encode_slate(
                units, mu_bg, agg_out_f, mask_out, agg_in_f, mask_in
            )
        else:
            vc = _norm_nz_torch(units - mu_bg.unsqueeze(0))
            f_id = _norm_nz_torch(vc @ self.w_id)
            c_out = torch.zeros_like(f_id)
            c_in = torch.zeros_like(f_id)
            for r_type in range(NUM_RELS):
                c_out = c_out + self.omega_out[r_type] * (agg_out_f[r_type] @ self.a_out[r_type]) * mask_out[r_type].unsqueeze(-1)
                c_in = c_in + self.omega_in[r_type] * (agg_in_f[r_type] @ self.a_in[r_type]) * mask_in[r_type].unsqueeze(-1)
            ctx_out = _norm_nz_torch(c_out)
            ctx_in = _norm_nz_torch(c_in)
            alpha = torch.sigmoid(self.logit_self[0])
            z_out = _norm_nz_torch(alpha * f_id + (1.0 - alpha) * ctx_out)
            z_in = _norm_nz_torch(alpha * f_id + (1.0 - alpha) * ctx_in)

        has_out = (mask_out.sum(dim=0) > 0).float()  # (K,)
        has_in = (mask_in.sum(dim=0) > 0).float()    # (K,)

        q_proj = _norm_nz_torch(q_batch @ self.r_query)  # (B, R)
        dense = q_batch @ units.T                         # (B, K)

        f0 = (q_proj @ z_in.T) * has_in.unsqueeze(0)
        f1 = (q_proj @ z_out.T) * has_out.unsqueeze(0)
        f2 = q_proj @ f_id.T
        f3 = (q_proj @ ctx_in.T) * has_in.unsqueeze(0)
        f4 = (q_proj @ ctx_out.T) * has_out.unsqueeze(0)
        feats = torch.stack((f0, f1, f2, f3, f4), dim=-1)  # (B, K, 5)
        f_mask = torch.stack(
            (has_in, has_out, torch.ones_like(has_in), has_in, has_out), dim=-1
        ).unsqueeze(0)  # (1, K, 5)

        if self.training and float(self.stat_momentum.item()) > 0.0:
            with torch.no_grad():
                mom = float(self.stat_momentum.item())
                flat = feats.reshape(-1, RANK_FEAT_DIM)
                b_mean = flat.mean(dim=0)
                b_std = flat.std(dim=0, unbiased=False).clamp_min(1e-4)
                self.rank_mean.mul_(1.0 - mom).add_(mom * b_mean)
                self.rank_scale.mul_(1.0 - mom).add_(mom * b_std)

        z_feat = torch.clamp((feats - self.rank_mean) / self.rank_scale, -Z_CLIP, Z_CLIP) * f_mask
        direct_scores = dense + self.beta_ctx[0] * (z_feat @ self.rank_w)  # (B, K)

        # Differentiable within-slate directed transport (mirrors transport_score_v2).
        if transport_override is not None:
            tr_scores = transport_override.unsqueeze(0) if transport_override.ndim == 1 else transport_override
        elif edge_adj is not None:
            # edge_adj: (NUM_RELS, K, K) nonnegative edge weights from src -> dst.
            seed_w = torch.softmax(direct_scores * 14.0, dim=-1)  # (B, K)
            q_hop2 = q_batch @ self.w_q2                          # (B, R)
            # r_need[b, s, :] = norm(q_hop2[b] - f_id[s] @ w_sub)
            r_need = _norm_nz_torch(q_hop2.unsqueeze(1) - (f_id @ self.w_sub).unsqueeze(0))  # (B, K, R)
            res_align = F.relu(torch.einsum("bsr,tr->bst", r_need, z_in))                   # (B, K, K)
            dir_align = F.relu(direct_scores).unsqueeze(1)                                   # (B, 1, K)
            tr_scores = torch.zeros_like(direct_scores)
            for r_type in range(NUM_RELS):
                adj_r = edge_adj[r_type]
                if not (adj_r > 0).any():
                    continue
                bind_r = F.relu((z_out @ self.m_bind[r_type]) @ z_in.T).unsqueeze(0)  # (1, K, K)
                compat = res_align + self.eta_bind[0] * bind_r + self.eta_dir[0] * dir_align
                if r_type == 3:  # REL_AUTHORITY
                    compat = compat + 0.50
                weighted = adj_r.unsqueeze(0) * compat
                tr_scores = tr_scores + self.lambda_rel[r_type] * torch.einsum("bs,bst->bt", seed_w, weighted)
                if r_type == 3:
                    # Incoming supersession witness surfacing (t_new -> s).
                    tr_scores = tr_scores + self.lambda_rel[3] * 1.5 * torch.einsum("bs,ts->bt", seed_w, adj_r)
        else:
            tr_scores = torch.zeros_like(direct_scores)

        # Cross-candidate 1-layer Set-Relation Attention over slate K.
        h0 = _norm_nz_torch(f_id + 0.5 * z_out + 0.5 * z_in)  # (K, R)
        q_s = h0 @ self.w_set_q
        k_s = h0 @ self.w_set_k
        v_s = h0 @ self.w_set_v
        attn_logits = (q_s @ k_s.T) / math.sqrt(float(SET_HEAD_DIM))
        if same_doc is not None:
            eye = torch.eye(k_len, dtype=torch.bool, device=units.device)
            attn_logits = attn_logits + (same_doc.bool() & ~eye).float() * self.set_edge_bias[NUM_RELS]
        if edge_adj is not None:
            for r_type in range(NUM_RELS):
                attn_logits = attn_logits + (edge_adj[r_type] > 0).float() * self.set_edge_bias[r_type]
        attn = torch.softmax(attn_logits, dim=-1)
        h_set = h0 + (attn @ v_s) @ self.w_set_o  # (K, R)

        base_combined = direct_scores + 0.25 * tr_scores
        tau = self.temperature()
        cal_logits = (base_combined + (h_set @ self.w_set_rank).unsqueeze(0)) / tau  # (B, K)

        auth_in = torch.cat([h_set, auth_feat.float()], dim=-1)  # (K, R + 6)
        auth_logits_single = auth_in @ self.w_auth + self.b_auth.unsqueeze(0)  # (K, 3)
        auth_logits = auth_logits_single.unsqueeze(0).expand(q_batch.shape[0], -1, -1)

        # Serving-identical normalized 3-vector term context: unit_norm(q_proj + z_out + z_in).
        term_ctx = _norm_nz_torch(q_proj.unsqueeze(1) + (z_out + z_in).unsqueeze(0))  # (B, K, R)

        if not batched:
            return SlateOutputs(
                direct_scores=direct_scores[0],
                transport_scores=tr_scores[0],
                calibrated_logits=cal_logits[0],
                auth_logits=auth_logits[0],
                term_context=term_ctx[0],
                f_id=f_id,
                z_out=z_out,
                z_in=z_in,
                ctx_out=ctx_out,
                ctx_in=ctx_in,
            )
        return SlateOutputs(
            direct_scores=direct_scores,
            transport_scores=tr_scores,
            calibrated_logits=cal_logits,
            auth_logits=auth_logits,
            term_context=term_ctx,
            f_id=f_id,
            z_out=z_out,
            z_in=z_in,
            ctx_out=ctx_out,
            ctx_in=ctx_in,
        )


def joint_loss_v2(
    outputs: SlateOutputs,
    reader: JointReaderV2,
    *,
    positive: torch.Tensor,
    negative: torch.Tensor,
    need_groups: Sequence[Sequence[int]] | None = None,
    term_rows: torch.Tensor | None = None,
    term_protos: torch.Tensor | None = None,
    term_targets: torch.Tensor | None = None,
    term_known: torch.Tensor | None = None,
    authority_targets: torch.Tensor | None = None,
    authority_known: torch.Tensor | None = None,
    teacher_probs: torch.Tensor | None = None,
    teacher_known: torch.Tensor | None = None,
    masked_recon: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    paired_credit: tuple[int, int, float] | None = None,
) -> LossBreakdown:
    """Validated multi-objective loss over one pinned slate (zero silent malformed admission).

    Args:
        positive, negative: strict torch.bool masks of shape (K,), mutually disjoint.
        need_groups: optional per-need alternative positive index groups for balanced need supervision.
        term_rows, term_protos, term_targets, term_known: zero-collision candidate term supervision.
        authority_targets (int64 in {0,1,2}), authority_known (bool): witness-conditioned authority loss.
        teacher_probs, teacher_known (bool, >= 2 known): temperature-calibrated same-slate KL.
        masked_recon: (bool mask[K], target f_id[K, R], bool has_nondup_edge[K]) — excludes isolated
            and duplicate spans so zero-context rows never produce zero-grad loss.
        paired_credit: (a_idx, b_idx, normalized_delta in [-1, 1]) from validated map_learning_credit.
    """
    logits = outputs.calibrated_logits
    if logits.ndim != 1:
        raise ValueError(f"joint_loss_v2 operates on a single 1D slate, got {tuple(logits.shape)}")
    _require_finite_tensor(logits, "calibrated_logits")
    k_len = logits.shape[0]
    dev = logits.device

    pos = _require_bool_mask(positive, (k_len,), dev, "positive")
    neg = _require_bool_mask(negative, (k_len,), dev, "negative")
    if (pos & neg).any():
        raise ValueError("positive and negative masks overlap")
    if (teacher_probs is None) != (teacher_known is None):
        raise ValueError("teacher_probs and teacher_known must be provided together")
    if (authority_targets is None) != (authority_known is None):
        raise ValueError("authority_targets and authority_known must be provided together")

    total = logits.new_tensor(0.0)
    active: dict[str, int] = {}
    comps: dict[str, float] = {}

    # 1. Per-need / alternative-set balanced pairwise relevance loss on temperature-calibrated logits.
    if need_groups is not None and neg.any():
        neg_logits = logits[neg]
        need_losses = []
        for group in need_groups:
            if not group:
                continue
            for idx in group:
                if type(idx) is not int or not (0 <= idx < k_len):
                    raise ValueError(f"Invalid need_group row index: {idx!r}")
                if neg[idx]:
                    raise ValueError(f"need_group row {idx} conflicts with negative mask")
            # Alternative-set semantics: maximize the strongest member of the sufficient alternative set!
            best_pos = logits[list(group)].max()
            need_losses.append(F.softplus(1.0 - (best_pos - neg_logits)).mean())
        if need_losses:
            rel_loss = torch.stack(need_losses).mean()
            total = total + rel_loss
            active["relevance"] = len(need_losses)
            comps["relevance"] = float(rel_loss.detach().item())
    elif pos.any() and neg.any():
        delta = logits[pos, None] - logits[None, neg]
        rel_loss = F.softplus(1.0 - delta).mean()
        total = total + rel_loss
        active["relevance"] = int(pos.sum().item())
        comps["relevance"] = float(rel_loss.detach().item())

    # 2. Zero-collision semantic term alignment (identical normalized 3-vec context as serving!).
    if term_known is not None:
        if term_rows is None or term_protos is None or term_targets is None:
            raise ValueError("term_known requires term_rows, term_protos, and term_targets")
        t_known = _require_bool_mask(term_known, tuple(term_targets.shape), dev, "term_known")
        _require_finite_tensor(term_protos, "term_protos")
        _require_finite_tensor(term_targets, "term_targets")
        if (term_rows < 0).any() or (term_rows >= k_len).any():
            raise ValueError("term_rows index out of range")
        if t_known.any():
            ctx = outputs.term_context[term_rows]  # (M, R)
            t_logits = ((ctx @ reader.w_term) * term_protos).sum(dim=-1) / 0.15
            t_loss = 0.25 * F.binary_cross_entropy_with_logits(t_logits[t_known], term_targets[t_known].float())
            total = total + t_loss
            active["term"] = int(t_known.sum().item())
            comps["term"] = float(t_loss.detach().item())

    # 3. Witness-conditioned 3-class authority cross-entropy (unknown stays masked!).
    if authority_known is not None:
        a_known = _require_bool_mask(authority_known, (k_len,), dev, "authority_known")
        if a_known.any():
            if authority_targets.dtype not in (torch.int64, torch.int32):
                raise TypeError("authority_targets must be integer class indices in {0, 1, 2}")
            a_t = authority_targets[a_known].long()
            if (a_t < 0).any() or (a_t > 2).any():
                raise ValueError("authority_targets must lie in {0, 1, 2}")
            a_loss = 0.25 * F.cross_entropy(outputs.auth_logits[a_known], a_t)
            total = total + a_loss
            active["authority"] = int(a_known.sum().item())
            comps["authority"] = float(a_loss.detach().item())

    # 4. Calibrated same-slate teacher KL (no 2.713-nat floor thanks to learned/bounded tau!).
    if teacher_known is not None:
        tk = _require_bool_mask(teacher_known, (k_len,), dev, "teacher_known")
        n_known = int(tk.sum().item())
        if n_known == 1:
            raise ValueError("Teacher supervision requires >= 2 known pointers per slate (1 supplies zero KL)")
        if n_known >= 2:
            known_p = teacher_probs[tk].float()
            if not torch.isfinite(known_p).all() or (known_p < 0).any() or float(known_p.sum().item()) <= 0.0:
                raise ValueError("Teacher mass must be finite, nonnegative, and nonzero")
            target_p = known_p / known_p.sum()
            kl = 0.20 * F.kl_div(F.log_softmax(logits[tk], dim=0), target_p, reduction="sum")
            total = total + kl
            active["teacher_kl"] = n_known
            comps["teacher_kl"] = float(kl.detach().item())

    # 5. Leakage-free masked contextual reconstruction (excludes isolated & duplicate rows!).
    if masked_recon is not None:
        m_mask, m_targets, has_eligible_nbr = masked_recon
        mm = _require_bool_mask(m_mask, (k_len,), dev, "masked_recon.mask")
        elig = _require_bool_mask(has_eligible_nbr, (k_len,), dev, "masked_recon.has_eligible_nbr")
        _require_finite_tensor(m_targets, "masked_recon.targets")
        eff = mm & elig
        if eff.any():
            # Supervise pure directional ctx_out + ctx_in to reconstruct withheld focal identity!
            c_pred = _norm_nz_torch(outputs.ctx_out[eff] + outputs.ctx_in[eff])
            nonzero = c_pred.norm(dim=-1) > 1e-6
            if nonzero.any():
                rec = 0.30 * (1.0 - F.cosine_similarity(c_pred[nonzero], m_targets[eff][nonzero], dim=-1)).mean()
                total = total + rec
                active["masked_recon"] = int(nonzero.sum().item())
                comps["masked_recon"] = float(rec.detach().item())

    # 6. Signed-preference weighted paired credit from validated map_learning_credit receipts.
    if paired_credit is not None:
        a, b, delta = paired_credit
        if type(a) is not int or type(b) is not int:
            raise TypeError(f"paired_credit indices must be exact ints, got ({type(a)}, {type(b)})")
        if not (0 <= a < k_len) or not (0 <= b < k_len) or a == b:
            raise ValueError(f"paired_credit indices ({a}, {b}) out of range [0, {k_len}) or equal")
        if type(delta) not in (int, float) or not math.isfinite(delta) or not (-1.0 <= float(delta) <= 1.0):
            raise ValueError(f"paired_credit delta {delta!r} must be finite in [-1, 1]")
        if abs(float(delta)) > 1e-6:
            sign = 1.0 if float(delta) > 0.0 else -1.0
            pc_loss = 0.25 * abs(float(delta)) * F.softplus(-sign * (logits[a] - logits[b]))
            total = total + pc_loss
            active["paired_credit"] = 1
            comps["paired_credit"] = float(pc_loss.detach().item())

    if not torch.isfinite(total):
        raise FloatingPointError(f"Nonfinite total loss in joint_loss_v2: {comps}")

    return LossBreakdown(
        total=total,
        has_signal=bool(sum(active.values()) > 0),
        active_objectives=active,
        components=comps,
    )
