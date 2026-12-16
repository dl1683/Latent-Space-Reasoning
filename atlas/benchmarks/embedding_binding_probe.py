"""Leave one template out when reading assignment from joint 8B endpoints."""
from itertools import product

import numpy as np

from atlas.benchmarks.embedding_reference import DIGESTS, WORLDS


def labels(hop):
    """The binding sign is positive when the left candidate refers to the edited subject."""
    if hop not in ("direct", "indirect"):
        raise ValueError("unknown hop")
    swap, world, condition = np.indices((2, len(WORLDS), 4))
    listed = (world // 2) % 2
    position = world % 2 if hop == "direct" else listed
    subject = 1 - 2*((condition // 2) ^ listed)
    ordinal = 1 - 2*(position ^ swap ^ listed)
    return dict(subject=subject, ordinal=ordinal, binding=subject*ordinal)


def probe(features, signs):
    """One fixed direction per fold, fit on seven other worlds, no held-out centering."""
    if features.shape[:-1] != signs.shape or signs.shape != (2, 8, 4):
        raise ValueError("expected aligned worlds")
    contrasts = (features*signs[..., None]).mean(axis=(0, 2))
    norms = np.linalg.norm(contrasts, axis=1, keepdims=True)
    unit = np.divide(contrasts, norms, out=np.zeros_like(contrasts), where=norms > 1e-12)
    gram = unit @ unit.T
    np.fill_diagonal(gram, 0)
    scores = np.empty_like(signs, dtype=float)
    for i in range(len(unit)):
        direction = np.delete(unit, i, axis=0).mean(axis=0)
        scores[:, i] = features[:, i] @ direction
    # Exact descriptive reference over all world-level sign orientations.
    flips = np.asarray(list(product((-1, 1), repeat=len(unit))))
    alignment = ((flips @ gram)*flips).sum(axis=1) / (len(unit)*(len(unit)-1))
    return scores, alignment[-1], int((alignment >= alignment[-1]-1e-12).sum()), unit


def checked_rows(capture):
    rows = capture["rows"].astype(np.float64)
    if (tuple(capture["digest"]) != DIGESTS or rows.shape != (2, 8, 4, 5, 4096)
            or not np.allclose(np.linalg.norm(rows, axis=-1), 1., atol=1e-5)
            or capture["checks"].shape != (2, 8, 2)
            or not (capture["checks"] >= [.995, .99999]).all()):
        raise ValueError("unexpected reference capture")
    if not np.array_equal(rows[0, :, :, 0], rows[1, :, :, 0]):
        raise ValueError("causal prefix changed")
    return rows


def audit(capture):
    rows = checked_rows(capture)
    for hop, start in (("direct", 1), ("indirect", 3)):
        pair = rows[..., start, :] - rows[..., start+1, :]
        for task, signs in labels(hop).items():
            scores, alignment, tail, unit = probe(pair, signs)
            margins = scores*signs
            for i in range(len(WORLDS)):
                good = margins[:, i] > 1e-12
                # These comparisons need both versions. They are not single-snapshot reads.
                axis = np.delete(unit, i, axis=0).mean(axis=0)
                change = rows[0, i, :, start:start+2] - rows[1, i, :, start:start+2]
                moves = (change @ axis)*signs[0, i, :, None]*[1, -1]
                flips = task != "subject"
                yield dict(hop=hop, task=task, world=i, correct=int(good.sum()),
                           both=int(good.all(axis=0).sum()),
                           positive_contrast=int(margins[:, i].mean() > 1e-12),
                           delta=int((moves.sum(1) > 1e-12).sum()) if flips else None,
                           left=int((moves[:, 0] > 1e-12).sum()) if flips else None,
                           right=int((moves[:, 1] > 1e-12).sum()) if flips else None,
                           opposed=int((moves > 1e-12).all(axis=1).sum()) if flips else None,
                           mean_cosine=round(float(alignment), 8), at_least=tail)
