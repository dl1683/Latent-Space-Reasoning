"""Experimental native-context row capture for an admitted causal embedding model.

Late chunking pools token states *after* a contextual forward. Here the
unit is an entire corpus fitting one model context, with a row at each
record's ordinary final pooling token. Two opposite record orders let
both earlier and later sources influence the retained representation.
This is not bidirectional attention or a trained native reader. The
caller must separately authorize all model execution and verify token
format, model identity and capacity. No model is loaded here.
"""
from typing import NamedTuple

import numpy as np
import torch


class ContextRows(NamedTuple):
    forward: torch.Tensor
    reverse: torch.Tensor
    merged: torch.Tensor


def _unit(rows):
    rows = rows.detach().to(device="cpu", dtype=torch.float32)
    norms = rows.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("expected finite nonzero rows")
    return rows / norms


def capture_context_rows(records, forward, *, max_tokens, device="cpu"):
    """Capture two complete causal contexts, restoring canonical record order.

    records: exact independently formatted, unpadded text-only token IDs
    (including their separators and final pooling token). The caller must
    verify these are the same IDs used for the independent control. Do not
    use per-record truncation or insert labels, questions or gold evidence.
    forward(input_ids=..., attention_mask=...) returns last_hidden_state,
    shape (1, total_tokens, width), e.g. a wrapper around the admitted 8B
    model. Run in eval mode. No cache or model weights are retained here.
    The explicit cap is checked before either forward; no silent splitting.
    """
    records = tuple(tuple(record) for record in records)
    if len(records) < 2 or any(not r for r in records):
        raise ValueError("expected at least two nonempty records")
    if any(type(t) is not int or t < 0 for r in records for t in r):
        raise ValueError("expected nonnegative integer token IDs")
    size = sum(map(len, records))
    if type(max_tokens) is not int or max_tokens < size:
        raise ValueError("complete corpus exceeds the explicit token cap")

    def run(order):
        ids, ends = [], []
        for i in order:
            ids.extend(records[i])
            ends.append(len(ids) - 1)
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            hidden = forward(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
            if (not isinstance(hidden, torch.Tensor) or hidden.ndim != 3
                    or hidden.shape[:2] != (1, size) or not hidden.shape[-1]
                    or not hidden.is_floating_point()):
                raise ValueError("expected one full last-hidden-state sequence")
            pooled = _unit(hidden[0, ends])
        restored = torch.empty_like(pooled)
        restored[list(order)] = pooled
        return restored

    a = run(tuple(range(len(records))))
    b = run(tuple(reversed(range(len(records)))))
    if a.shape != b.shape:
        raise ValueError("context width changed between forwards")
    return ContextRows(a, b, _unit(a + b))


def paired_rows(independent, contextual):
    """Match the center, row normalization and coordinates for both views."""
    if (not isinstance(independent, torch.Tensor) or not isinstance(contextual, torch.Tensor)
            or independent.ndim != 2 or independent.shape != contextual.shape
            or independent.shape[0] < 2 or independent.shape[1] == 0
            or not independent.is_floating_point() or not contextual.is_floating_point()):
        raise ValueError("expected matching floating point row tables")
    local, joint = _unit(independent), _unit(contextual)
    center = local.mean(0)
    return center, torch.nn.functional.normalize(local - center, dim=1), torch.nn.functional.normalize(joint - center, dim=1)


class ContextRanker:
    """Two same-generation full-width rankers; persist each view separately."""

    def __init__(self, joint, independent):
        self.joint = joint
        self._follow = independent
        self._binding = joint._binding
        self._pointers = joint._pointers

    def _query(self, vector):
        return self.joint._query(vector)

    def __call__(self, vector, *, k=16):
        return self.joint(vector, k=k)


def bind_context_rows(atlas, index_dir, sources, encode_documents, encode_context):
    """Return a paired ranker on verified pointers, without phrase transport.

    Both callbacks receive the same canonical tuple of complete source spans.
    encode_documents returns independent rows; encode_context returns e.g.
    capture_context_rows(...).merged after formatting those spans. Both use
    the same admitted donor and input IDs. Start with full-width int8 rows:
    no SVD on the independent table that could discard new joint directions.
    rank(vector, k=16) and rank._follow(vector, k=16) plug into the existing
    seed audit. Query encoding and raw-source verification stay unchanged.
    All contextual rows are invalidated by a source edit; rebuild both orders.
    Export rank.joint and rank._follow separately with distinct, attested
    role/runtime digests; the existing paired export requires an SVD basis.
    No combined persistence format or restore helper is introduced here.
    """
    from atlas.benchmarks.embedding_snapshot import EmbeddingRanker
    from atlas.benchmarks.native_session import _embedding_pointers, _ranking_sources
    from atlas.benchmarks.native_value_index import PackedEmbeddings

    binding, checked, _ = _ranking_sources(atlas, index_dir, sources, False, False)
    pointers = _embedding_pointers(binding)
    spans = tuple(checked[p.source_id][p.byte_start:p.byte_end].decode() for p in pointers)
    if len(spans) < 2:
        raise ValueError("expected at least two verified spans")
    local = torch.as_tensor(encode_documents(spans))
    binding.validate()
    joint = torch.as_tensor(encode_context(spans))
    binding.validate()
    center, local, joint = paired_rows(local, joint)
    if len(local) != len(pointers):
        raise ValueError("row count does not match verified spans")
    return ContextRanker(EmbeddingRanker(binding, pointers, center, PackedEmbeddings(joint)),
                         EmbeddingRanker(binding, pointers, center, PackedEmbeddings(local)))


def route_slots(centered, joint, source_ids, *, mode="delta"):
    """Compile five positive destinations per span, excluding its own source.

    Use the full shared coordinate space; delta destinations are those whose
    affinity to a lead increases under native context. Centered neighbors
    are the graph-free matched control. No pair-specific causal attribution
    follows from this score. One score vector per lead, no dense NxN table.
    """
    if (mode not in ("centered", "delta", "shuffled") or centered.ndim != 2
            or centered.shape != joint.shape or len(source_ids) != len(centered)
            or not centered.is_floating_point() or not joint.is_floating_point()
            or not torch.isfinite(centered).all() or not torch.isfinite(joint).all()):
        raise ValueError("invalid route compilation inputs")
    n = len(centered)
    ids = np.full((n, 5), n, dtype=np.uint16 if n <= 65535 else np.uint32)
    scores = np.zeros((n, 5), dtype=np.float32)
    rows = centered if mode == "centered" else joint - centered
    if mode == "shuffled":
        # Fixed destination reassignment before masking same-source links.
        rows = rows[np.random.default_rng(42).permutation(n)]
    for i, lead in enumerate(centered):
        eligible = torch.tensor([source != source_ids[i] for source in source_ids], device=rows.device)
        affinity = rows @ torch.nn.functional.normalize(lead, dim=0)
        affinity = affinity.masked_fill(~eligible, -torch.inf)
        top = torch.argsort(affinity, descending=True, stable=True)[:5]
        top = top[affinity[top] > 0]
        ids[i, :len(top)] = top.cpu().numpy()
        scores[i, :len(top)] = affinity[top].detach().cpu().numpy()
    ids.flags.writeable = scores.flags.writeable = False
    return ids, scores


def build_context_routes(rank, *, mode="delta"):
    """Use the existing protected-seed RouteTable reader, but no phrase graph."""
    from atlas.benchmarks.embedding_routes import RouteTable

    rank._binding.validate()
    def unpack(view):
        packed = view._rows.documents
        return packed.codes.float() * packed.scales[:, None]

    ids, scores = route_slots(unpack(rank._follow), unpack(rank.joint),
                              tuple(p.source_id for p in rank._pointers), mode=mode)
    table = RouteTable.__new__(RouteTable)
    table._rank, table._weighted = rank, True
    table._ids, table._scores = ids, scores
    rank._binding.validate()
    return table
