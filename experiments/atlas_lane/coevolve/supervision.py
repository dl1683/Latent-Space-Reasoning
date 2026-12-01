"""Read existing loop supervision without inferring negatives or opening source text."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from ..atlas.learn.dataset import load_dataset, question_signature
from ..atlas.safety import checked_path
from .local_atlas import ENCODER, active_rows
from .model import unit_norm


@dataclass(frozen=True)
class LoopRow:
    task: str
    family: str
    question_sig: str
    pin: str
    query: np.ndarray
    cited_positions: tuple[int, ...]


def loop_examples(dataset_dir, atlas, *, allowed_fit_families, evaluation_families,
                  evaluation_task_signatures, evaluation_pins):
    """Import weak positives only from the exact active Atlas row inventory.

    Calls with the same embedding dimension but different encoder, pin, or corpus
    are refused. This adapter deliberately emits no authority or negative labels.
    """
    fit, evaluation = set(allowed_fit_families), set(evaluation_families)
    if not fit or not evaluation or fit & evaluation:
        raise ValueError("Joint fit and evaluation families must be assigned and disjoint")
    if atlas.pin in evaluation_pins or atlas.encoder_name != ENCODER:
        raise ValueError("Evaluation pin or incompatible donor")
    meta, arrays = load_dataset(dataset_dir)
    rows = active_rows(atlas)
    positions = {int(row): i for i, row in enumerate(rows)}
    for task in meta["tasks"]:
        if (not task["has_supervision"] or task["atlas_pin"] != atlas.pin
                or task["encoder"] != ENCODER):
            continue
        family = task["corpus_family"]
        if family not in fit:
            raise ValueError("Matched pin is outside the authorized fit families")
        sig = task["question_sig"]
        if question_signature(task["question"]) != sig or sig in evaluation_task_signatures:
            raise ValueError("Existing loop task overlaps evaluation or has an invalid signature")
        found = sorted({int(row) for row in task["pos_unit_ids"]})
        if any(row not in positions for row in found):
            raise ValueError("Citation supervision is not bound to the active pinned corpus")
        if found:
            q = arrays[f"{task['prefix']}_q_mean"]
            if q.shape != (atlas.dim,):
                raise ValueError("Loop query vector shape does not match Atlas")
            yield LoopRow(task["canonical_task_id"], family, sig, atlas.pin,
                          unit_norm(q), tuple(positions[row] for row in found))


def teacher_rows(path, expected_sha, *, fit_keys, slate_by_key):
    """Import pre-adjudicated exact unit weights compiled from Atlas interpreter receipts.

    Each keyed slate must be supplied independently by the offline collector.
    Absent keys/rows are unknown. This does not infer exposure from fluent text.
    """
    payload = checked_path(path, must_exist=True).read_bytes()
    if sha256(payload).hexdigest() != expected_sha:
        raise ValueError("Teacher export digest mismatch")
    result = {}
    for line in payload.splitlines():
        row = json.loads(line)
        key = (row["question_sig"], row["atlas_pin"])
        if key not in fit_keys or key in result or row["scope"] != "offline_fit":
            raise ValueError("Teacher row is outside the fit split or duplicated")
        slate = tuple(slate_by_key[key])
        if list(slate) != row["shown_pointers"] or len(slate) != len(set(slate)):
            raise ValueError("Teacher and independently recorded offered pointer slates differ")
        if not row["pointer_weights"].keys() <= set(slate):
            raise ValueError("Teacher export names a pointer outside its visible slate")
        known = np.array([pointer in row["pointer_weights"] for pointer in slate])
        weights = np.array([row["pointer_weights"].get(pointer, 0) for pointer in slate],
                           dtype=np.float32)
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("Teacher export has invalid pointer weights")
        result[key] = (weights, known)
    return result
