"""Matched affine reader and common task construction for WSP and SGD."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

import r2_contract as c
from score_round2 import unit_order, witnesses
import reader
import smoke


class Affines(nn.Module):
    def __init__(self, width, device):
        super().__init__()
        self.carrier = nn.Linear(768, width, device=device)
        self.mid = nn.Linear(768, width, device=device)
        self.head = nn.Linear(width, 1, device=device)

    def use(self, arrays, prefix):
        expected = {f"{prefix}_{name}" for name in self.state_dict()}
        if {name for name in arrays if name.startswith(prefix + "_")} != expected:
            raise ValueError(f"Coefficient roster mismatch for {prefix}")
        state = {}
        for name, param in self.state_dict().items():
            array = arrays[f"{prefix}_{name}"]
            if array.shape != tuple(param.shape) or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"Invalid FP32 coefficient {prefix}_{name}")
            state[name] = torch.from_numpy(array)
        self.load_state_dict(state, strict=True)
        return self

    def export(self, prefix):
        return {f"{prefix}_{key}": p.detach().cpu().numpy().copy() for key, p in self.state_dict().items()}

    def features(self, encoder, frame, numeric, *, independent, recompute=False):
        prefix, suffix = frame
        carrier = self.carrier(numeric).to(prefix.dtype)
        residual = self.mid(numeric).to(prefix.dtype)
        return c.scoped_features(encoder, prefix, numeric, suffix, carrier, residual,
                                 independent=independent, recompute=recompute)

    def score(self, encoder, frame, numeric, *, independent, recompute=False):
        logits = self.head(self.features(encoder, frame, numeric, independent=independent,
                                        recompute=recompute)).squeeze(-1)
        reader.verify_scores(logits, len(numeric))
        return logits


def task_inputs(means, vectors, assign, dense, keys, device="cuda"):
    selected = witnesses(dense, assign, keys, len(means))
    centroids = torch.as_tensor(means, device=device)
    witness = torch.as_tensor(vectors[selected], device=device)
    return centroids, witness, selected


def atlas(vectors, slots):
    """Fixed-size TRAIN atlas in which every region has a deterministic anchor."""
    if len(vectors) < slots:
        raise ValueError("Insufficient distinct units for a scale-matched atlas")
    assign = np.concatenate((np.arange(slots), (vectors[slots:] @ vectors[:slots].T).argmax(1)))
    sums = np.zeros_like(vectors[:slots])
    np.add.at(sums, assign, vectors)
    return smoke.normalized(sums), assign


def supervision(task, unit_index, assign, selected):
    positive = np.unique([assign[unit_index[n["unit_id"]]] for n in task["needs"]])
    verified_distractors = {unit_index[u] for u in task["explicit_distractors"]}
    negative = np.array([i for i, unit in enumerate(selected) if unit in verified_distractors
                         and i not in positive], dtype=np.int64)
    if not len(positive) or not len(negative):
        return None
    return positive, negative


def targets(positive, negative):
    labels = np.r_[np.ones(len(positive)), np.zeros(len(negative))].astype(np.float32)
    weights = np.r_[np.full(len(positive), 0.5/len(positive)),
                    np.full(len(negative), 0.5/len(negative))].astype(np.float32)
    return np.r_[positive, negative], labels, weights


def weighted_loss(logits, positive, negative):
    idx, labels, weights = targets(positive, negative)
    labels = torch.as_tensor(labels, device=logits.device)
    weights = torch.as_tensor(weights, device=logits.device)
    # Same per-task weighted squared-error objective as the closed-form head.
    return ((logits[idx]-labels).square()*weights).sum()


def make_world_examples(world, vectors, queries):
    unit_index = {u["id"]: i for i, u in enumerate(world["units"])}
    keys = np.array(list(unit_index))
    means, assign = atlas(vectors, world["regions"])
    for task, q in zip(world["tasks"], queries, strict=True):
        dense = vectors @ q
        codes, extra, selected = task_inputs(means, vectors, assign, dense, keys)
        labels = supervision(task, unit_index, assign, selected)
        if labels is not None:
            yield task, codes, extra, labels

