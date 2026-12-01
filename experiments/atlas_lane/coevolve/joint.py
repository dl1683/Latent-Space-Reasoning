"""Differentiable weighted objectives for offline review. This module launches no jobs."""
from __future__ import annotations

from dataclasses import fields

import torch
from torch import nn
from torch.nn import functional as F

from .model import Weights


class JointReader(nn.Module):
    def __init__(self, weights):
        super().__init__()
        for field in fields(Weights):
            name = field.name
            value = torch.as_tensor(getattr(weights, name)).clone().float()
            if name in ("mean", "scale"):
                self.register_buffer(name, value)
            else:
                setattr(self, name, nn.Parameter(value))

    def forward(self, query, units, masked_context):
        """Inputs are a single bound task slate. All unknown labels are masked by the caller."""
        related = F.normalize(masked_context @ self.state, dim=-1, eps=1e-8)
        projected = F.normalize(query @ self.query, dim=-1, eps=1e-8)
        features = torch.stack((related @ query, related @ projected, units @ projected), dim=-1)
        features = (features - self.mean) / self.scale
        rank = units @ query + 0.15 * torch.tanh(features @ self.rank)
        term = (projected + units + related) @ self.term
        authority = features @ self.authority
        return rank, term, authority, related


def joint_loss(outputs, *, positive, negative, term_targets, term_known, authority_targets,
               authority_known, teacher_probs=None, teacher_known=None, masked=None,
               paired_credit=None):
    """One query and same-pin slate. Authority/terms and teacher entries require explicit masks.

    paired_credit is (arm_a_row, arm_b_row, signed_bounded_grade_delta) from validated
    controlled-swap receipts. masked is (bool mask, withheld donor unit vectors).
    """
    rank, term, authority, related = outputs
    if positive.shape != rank.shape or negative.shape != rank.shape or (positive & negative).any():
        raise ValueError("Conflicting or missing relevance mask")
    if (teacher_probs is None) != (teacher_known is None):
        raise ValueError("Offline teacher values and explicit exposure mask must be paired")
    loss = rank.sum() * 0
    if positive.any() and negative.any():
        delta = rank[positive, None] - rank[None, negative]
        loss = loss + F.softplus(0.05 - delta).mean()
    if term_known.any():
        loss = loss + 0.25 * F.binary_cross_entropy_with_logits(
            term[term_known], term_targets[term_known])
    if authority_known.any():
        loss = loss + 0.25 * F.cross_entropy(
            authority[authority_known], authority_targets[authority_known])
    if teacher_known is not None and teacher_known.sum() >= 2:
        known = teacher_probs[teacher_known]
        if not torch.isfinite(known).all() or (known < 0).any() or known.sum() <= 0:
            raise ValueError("Teacher mass must be finite, nonnegative and nonzero")
        loss = loss + 0.15 * F.kl_div(
            F.log_softmax(rank[teacher_known], dim=0), known / known.sum(), reduction="sum")
    if masked is not None:
        mask, targets = masked
        if mask.any():
            loss = loss + 0.33 * (1 - F.cosine_similarity(related[mask], targets[mask])).mean()
    if paired_credit is not None:
        a, b, delta = paired_credit
        if a == b or not (-1 <= delta <= 1):
            raise ValueError("Paired credit needs distinct candidates and a normalized grade delta")
        loss = loss + 0.15 * F.smooth_l1_loss(rank[a] - rank[b], rank.new_tensor(delta))
    return loss
