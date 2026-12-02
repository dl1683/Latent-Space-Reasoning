"""Opt-in, query-blind global-slot refresh for the joint ICAE pin.

The existing reader adapter maps stored states into model inputs. Reuse that
interface with the encoder's memory queries, not generated text. This operator
is untrained on latent inputs: a candidate is NOT a quality improvement until an
independent development validator accepts it. Never use the frozen grader here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import torch

if TYPE_CHECKING:
    from .atlas import AtlasSnapshot, ICAEAtlas


def _canonical(pin: AtlasSnapshot) -> AtlasSnapshot:
    return replace(
        pin,
        global_slots=pin.global_slots.detach().to(device="cpu", dtype=torch.float16).clone(),
        detail_vectors=pin.detail_vectors.detach().to(device="cpu", dtype=torch.float16).clone(),
        sources=list(pin.sources), detail_refs=list(pin.detail_refs),
    )


@torch.no_grad()
def propose_global_refresh(
    atlas: ICAEAtlas, pin: AtlasSnapshot, *, steps: int = 2, blend: float = 0.25,
) -> AtlasSnapshot:
    """Re-encode global + detail states, updating ONLY the global slots.

    No source text, query, generated IDs, or new weights enter this operation.
    The source manifest and local detail bank remain fixed. Each step consumes
    the previous step's global state; blending limits but does not bound drift.
    """
    if steps < 2 or not 0 < blend <= 1:
        raise ValueError("need at least two steps and 0 < blend <= 1")
    if atlas.training or pin.encoder_mode != "joint" or not pin.reader_revision:
        raise ValueError("need an eval-mode atlas and a bound joint pin")
    atlas._validate_snapshot(pin)
    pin.validate()
    parent = _canonical(pin)
    n = atlas.memory_token_count
    if tuple(parent.global_slots.shape) != (n, atlas.hidden_size):
        raise ValueError("global slot geometry mismatch")
    if not torch.isfinite(parent.global_slots).all() or not torch.isfinite(parent.detail_vectors).all():
        raise ValueError("non-finite parent pin")
    total = 2 * n + len(parent.detail_vectors)
    maximum = getattr(atlas.backbone.config, "max_position_embeddings", None)
    if maximum is not None and total > maximum:
        raise ValueError("refresh exceeds backbone context")
    dtype = atlas.backbone.get_input_embeddings().weight.dtype
    g = parent.global_slots.to(atlas.device, torch.float32)
    d = parent.detail_vectors.to(atlas.device, torch.float32)
    types = torch.cat([torch.zeros(n, device=atlas.device, dtype=torch.long),
                       torch.ones(len(d), device=atlas.device, dtype=torch.long)])
    typed = atlas.slot_type(types)
    queries = atlas.memory_token_embeddings.to(dtype=dtype)
    mask = torch.ones((1, total), device=atlas.device, dtype=torch.long)
    for _ in range(steps):
        mem = atlas.memory_adapter(torch.cat([g, d], dim=0) + typed).to(dtype=dtype)
        states = atlas._encoder_hidden(torch.cat([mem, queries], dim=0).unsqueeze(0), mask)
        proposal = states[0, -n:].float()
        if proposal.shape != g.shape or not torch.isfinite(proposal).all():
            raise ValueError("invalid refresh state")
        g = torch.lerp(g, proposal, blend)
    candidate = replace(parent, global_slots=g.to(device="cpu", dtype=torch.float16))
    if not torch.isfinite(candidate.global_slots).all():
        raise ValueError("refresh overflows persisted dtype")
    candidate.validate()
    return candidate


@dataclass(frozen=True)
class RefreshResult:
    parent_id: str
    candidate_id: str
    accepted: bool
    path: Path | None


def refresh_and_save(
    atlas: ICAEAtlas, pin: AtlasSnapshot, destination: str | Path, *,
    validate: Callable[[AtlasSnapshot, AtlasSnapshot], bool],
    steps: int = 2, blend: float = 0.25,
) -> RefreshResult:
    """Offer canonical candidate to an external validator, save only on acceptance.

    Validation must use a separate development policy, not the proposal rule or
    held evaluation. The caller owns active-pin CAS/publication and history;
    this function never mutates or replaces the current pin. A rejected or
    unchanged candidate creates no new directory. Save errors propagate.
    """
    parent = _canonical(pin)
    candidate = propose_global_refresh(atlas, parent, steps=steps, blend=blend)
    before, after = parent.snapshot_id, candidate.snapshot_id
    if before == after:
        return RefreshResult(before, after, False, None)
    # Validate the exact persisted state, not a mutated substitute.
    old_view, new_view = _canonical(parent), _canonical(candidate)
    accepted = validate(old_view, new_view)
    if old_view.snapshot_id != before or new_view.snapshot_id != after:
        raise ValueError("validator mutated its pin inputs")
    if accepted is not True:
        return RefreshResult(before, after, False, None)
    atlas._validate_snapshot(candidate)
    path = candidate.save(destination)
    return RefreshResult(before, after, True, path)
