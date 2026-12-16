"""Compile one off-graph continuation per source from frozen 8B embeddings."""
import numpy as np

from atlas.benchmarks.portable_directory import _unit


def promote(index, plan, partner, limit, remaining):
    """Protect the first continuation and offer one new source before the tail."""
    if partner < 0 or not plan:
        return plan
    proposal = index._candidate(partner)
    if proposal in plan:
        return plan
    result = []
    for receipt in [plan[0], proposal, *plan[1:]]:
        if len(result) == limit:
            break
        if receipt["bytes"] <= remaining:
            result.append(receipt)
            remaining -= receipt["bytes"]
    return result


def associations(rows, links):
    """Offline diagnostic. Return positions, or -1 when no positive partner exists.

    For centered unit X, normalized off-diagonals of
    X (I + X.T X)^-1 X.T discount directions shared by many documents.
    Solve on the smaller side. Never use questions or annotations.
    """
    from scipy.linalg import cho_factor, cho_solve

    x = _unit(rows)
    n = len(x)
    if x.shape != (n, 4096) or not n or links.shape != (n, n):
        raise ValueError("misaligned 8B bank")
    graph = links.maximum(links.T).tocsr()
    graph.eliminate_zeros()

    def best(gram):
        scale = np.sqrt(gram.diagonal())
        gram /= scale[:, None]
        gram /= scale[None, :]
        np.fill_diagonal(gram, -np.inf)
        gram[graph.nonzero()] = -np.inf
        dest = gram.argmax(axis=1)
        dest[gram[np.arange(n), dest] <= 0] = -1
        return dest.astype(np.int32)

    cosine = best(x @ x.T)
    x = _unit(x - x.mean(axis=0))
    centered = best(x @ x.T)
    if n <= x.shape[1]:
        gram = x @ x.T
        joint = cho_solve(cho_factor(gram + np.eye(n, dtype=x.dtype)), gram)
    else:
        gram = x.T @ x
        gram.flat[::len(gram)+1] += 1
        joint = x @ cho_solve(cho_factor(gram), x.T)
    return dict(cosine=cosine, centered=centered, joint=best(joint))
