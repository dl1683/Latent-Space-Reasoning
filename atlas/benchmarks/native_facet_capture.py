"""Matched token-state acquisition for an already admitted causal 8B donor.

No model loader, launch, benchmark or source reads. Four whole-corpus
forwards isolate cross-record visibility from position and token-count effects.
Use only an authorized public development corpus and an explicit resource cap.
The caller must verify the backend honors the supplied 4D boolean SDPA mask
(True = visible), including the same absolute positions in both arms.
"""
from typing import NamedTuple

import torch


class TokenViews(NamedTuple):
    joint_forward: tuple
    separate_forward: tuple
    joint_reverse: tuple
    separate_reverse: tuple


def capture(records, content_positions, forward, *, before, max_tokens,
            device="cpu", storage_dtype=torch.float32):
    """Return content-only rows in canonical record/token order for each arm.

    records include identical chat framing and separators in both arms.
    content_positions are strictly increasing offsets supplied by the tokenizer
    (exclude all framing); no gold or query-dependent offsets are permitted.
    forward(input_ids=..., attention_mask=...) returns last_hidden_state from
    the same eval-mode text donor, use_cache=False, with default absolute
    positions. before() is the mandatory existing per-forward resource guard.
    No silent truncation. Source changes invalidate both joint orders.
    The caller binds canonical rows to exact generation pointers before use.
    """
    records = tuple(tuple(r) for r in records)
    positions = tuple(tuple(p) for p in content_positions)
    if (len(records) < 2 or len(positions) != len(records)
            or any(not r or any(type(t) is not int or t < 0 for t in r) for r in records)
            or any(not p or any(type(i) is not int or not 0 <= i < len(r) for i in p)
                   or tuple(sorted(set(p))) != p for r, p in zip(records, positions))):
        raise ValueError("invalid records or content positions")
    total = sum(map(len, records))
    if (type(max_tokens) is not int or total > max_tokens
            or not callable(before) or not callable(forward)
            or storage_dtype not in (torch.float32, torch.bfloat16, torch.float16)):
        raise ValueError("invalid capture cap, callbacks or dtype")
    width = None
    output = []
    for order in (tuple(range(len(records))), tuple(reversed(range(len(records))))):
        ids, owners, offsets = [], [], {}
        for i in order:
            offsets[i] = len(ids)
            ids.extend(records[i])
            owners.extend([i] * len(records[i]))
        ids = torch.tensor([ids], dtype=torch.long, device=device)
        owners = torch.tensor(owners, device=device)
        steps = torch.arange(total, device=device)
        for separate in (False, True):
            before()
            with torch.inference_mode():
                visible = steps[:, None] >= steps[None, :]
                if separate:
                    visible &= owners[:, None] == owners[None, :]
                hidden = forward(input_ids=ids, attention_mask=visible[None, None])
                if (not isinstance(hidden, torch.Tensor) or hidden.ndim != 3
                        or hidden.shape[:2] != (1, total) or not hidden.shape[-1]
                        or not hidden.is_floating_point()):
                    raise ValueError("expected full floating token states")
                if width is None:
                    width = hidden.shape[-1]
                if width != hidden.shape[-1]:
                    raise ValueError("donor width changed between arms")
                rows = tuple(hidden[0, [offsets[i] + j for j in p]].detach()
                             .to(device="cpu", dtype=storage_dtype).clone()
                             for i, p in enumerate(positions))
                if any(not torch.isfinite(r).all() or (r.float().norm(dim=-1) == 0).any()
                       for r in rows):
                    raise ValueError("invalid retained content state")
                output.append(rows)
                del hidden, visible
    return TokenViews(*output)


def paired_facets(query_rows, views):
    """Equal-weight order averages of per-order MaxSim; no extra joint rows.

    Pass the same query rows to both arms. Report each order as well as the
    average: an apparent gain confined to one corpus order is fragile.
    A gain on a non-support destination may be borrowed context, not new
    verified evidence. Judge by exact pointers, not latent affinity alone.
    """
    from atlas.benchmarks.native_facet_navigation import facets

    q = torch.as_tensor(query_rows).detach().float().cpu().numpy()
    scores = tuple(facets(q, tuple(r.float().numpy() for r in arm)) for arm in views)
    if any(s.shape != scores[0].shape for s in scores):
        raise ValueError("unmatched facet tables")
    jf, sf, jr, sr = scores
    return {"joint_forward": jf, "separate_forward": sf,
            "joint_reverse": jr, "separate_reverse": sr,
            "joint": (jf + jr) / 2, "separate": (sf + sr) / 2}
