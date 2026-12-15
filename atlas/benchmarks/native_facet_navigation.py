"""Experimental latent multi-vector readout; no model execution or source reads.

Use the same token positions and donor for independent and jointly encoded
span rows. The caller supplies content-only query states in the same basis.
No token-level retrieval competence is assumed for a pooled embedding donor.
"""
import numpy as np


def _unit(rows):
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("expected finite nonempty vector rows")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or (norm == 0).any():
        raise ValueError("expected finite nonzero vector norms")
    return x / norm


def facets(query_rows, span_rows):
    """One nonnegative MaxSim score per query row and candidate span.

    This is a training-free late-interaction hypothesis, not a claim that
    arbitrary donor hidden states are calibrated for token retrieval.
    """
    q = _unit(query_rows)
    result = []
    for rows in span_rows:
        x = _unit(rows)
        if x.shape[1] != q.shape[1]:
            raise ValueError("query and span coordinate spaces differ")
        result.append(np.clip((q @ x.T).max(axis=1), 0., 1.))
    if not result:
        raise ValueError("expected at least one candidate span")
    return np.stack(result)


def selector(request, pointers, scores, *, mode="repeat"):
    """Use with request.navigate; keep its original lead, set and budgets.

    `pointers` and `scores` describe the complete scheduled candidate set
    (additional rows are harmless). Bind rows to exact generation pointers.
    The coverage state advances only on verified opens. Once and repeat
    agree on their first selection; static is unconditioned MaxSim.
    No labels, decoded candidate text, or further query encoding are used.
    """
    if mode not in ("static", "once", "repeat"):
        raise ValueError("unknown update mode")
    pointers = tuple(pointers)
    a = np.array(scores, dtype=np.float64, copy=True)
    if (not pointers or len(set(pointers)) != len(pointers) or a.ndim != 2
            or a.shape[0] != len(pointers) or a.shape[1] == 0
            or not np.isfinite(a).all() or (a < 0).any() or (a > 1).any()):
        raise ValueError("expected unique pointers and bounded facet scores")
    positions = {p: i for i, p in enumerate(pointers)}
    binding = request.preview._binding
    binding.validate()
    scheduled = tuple(row[0] for row, meta in zip(request.preview._details,
                      request.describe()["candidates"], strict=True)
                      if meta["read"] is not None)
    if not set(scheduled) <= positions.keys():
        raise ValueError("incomplete scheduled pointer table")
    covered = np.zeros(a.shape[1])
    prefix = ()

    def choose(question, opened, choices):
        nonlocal prefix, covered
        binding.validate()
        current = tuple(p for p, _ in opened)
        if (question != request.question or not current or not choices
                or current[:len(prefix)] != prefix
                or len(set(current)) != len(current)
                or len(set(choices)) != len(choices)
                or set(current) & set(choices)
                or not set((*current, *choices)) <= set(scheduled)):
            raise ValueError("expected this request's growing verified prefix")
        if mode != "static":
            update = current if mode == "repeat" else current[:1]
            covered = a[[positions[p] for p in update]].max(axis=0)
        prefix = current
        # Exact marginal of sum of per-facet maximum over the selected set.
        gain = np.maximum(a[[positions[p] for p in choices]] - covered, 0.).sum(axis=1)
        binding.validate()
        return choices[int(np.argmax(gain))]

    return choose
