"""Opt-in development readout comparison; no training or source opens.

Call only on an authorized, saved joint pin and independently chosen queries.
Not a registered evaluation runner. The caller scores and verifies evidence.
"""
from dataclasses import replace

import torch

from .maintenance import _propose_global_refresh, propose_global_refresh


@torch.no_grad()
def compare_pin_readouts(atlas, pin, query_pairs, *, top_handles=8):
    """Compare fixed, constant-global, blind and query-conditioned readout.

    Each pair is (final_query, unrelated_update_query). The latter must have
    the same prompt-token length, so its intervention preserves positions and
    encoder work. The constant-global control preserves all detail keys and
    prefix positions, but retains learned slot types. No claim of masking.
    Query-blind refresh is computed once and reused for every question.
    """
    if atlas.training or pin.encoder_mode != "joint" or not pin.reader_revision:
        raise ValueError("need an eval-mode atlas and a bound joint pin")
    if pin.global_slots.dtype != torch.float16 or pin.detail_vectors.dtype != torch.float16:
        raise ValueError("use a canonical saved float16 pin")
    if type(top_handles) is not int or top_handles < 1:
        raise ValueError("top_handles must be positive")
    atlas._validate_snapshot(pin)
    pin.validate()
    pairs = list(query_pairs)
    if not pairs:
        raise ValueError("need at least one query pair")
    for query, unrelated in pairs:
        if not all(isinstance(q, str) and q.strip() for q in (query, unrelated)):
            raise ValueError("queries must be nonempty strings")
        a, b = atlas._prompt_ids(query), atlas._prompt_ids(unrelated)
        if not a or len(a) != len(b) or a == b:
            raise ValueError("need distinct, equal-token-length prompts")
    parent_id = pin.snapshot_id
    constant = replace(pin, global_slots=torch.zeros_like(pin.global_slots))
    blind = propose_global_refresh(atlas, pin)
    rows = []
    for query, unrelated in pairs:
        states = {
            "fixed": pin,
            "constant_global": constant,
            "query_blind": blind,
            "conditioned": _propose_global_refresh(atlas, pin, query=query),
            "unrelated": _propose_global_refresh(atlas, pin, query=unrelated),
        }
        arms = {}
        for name, state in states.items():
            if state.detail_refs != pin.detail_refs or not torch.equal(state.detail_vectors.cpu(), pin.detail_vectors.cpu()):
                raise ValueError("detail bank changed across arms")
            if state.sources != pin.sources or state.corpus_hash != pin.corpus_hash:
                raise ValueError("source inventory changed across arms")
            read = atlas.orient(query, state, top_handles=top_handles, decode_guidance=False)
            arms[name] = {"snapshot_id": state.snapshot_id, "candidates": read["candidates"]}
        rows.append({"query": query, "arms": arms})
    if pin.snapshot_id != parent_id:
        raise ValueError("parent pin changed during comparison")
    return {"parent_snapshot_id": parent_id, "top_handles": top_handles, "rows": rows}
