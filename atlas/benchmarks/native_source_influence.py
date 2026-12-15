"""Reference readout for a query over retained joint-corpus K/V (no model launch).

Use one layer's post-mask logits for one private query position. Each source's
score is the norm of the change in the attention output if its slots alone
are masked, holding Q/K/V and other logits fixed. This is a local intervention,
not whole-network attribution. -1 marks unscored slots (sink/private/padding).
The full denominator includes all visible slots, including unscored ones.
"""
from typing import NamedTuple

import numpy as np


class SourceInfluence(NamedTuple):
    ids: np.ndarray
    mass: np.ndarray  # [source, query head]
    delta: np.ndarray  # [source, query head, value width]
    valid: np.ndarray  # false when removal leaves a head without visible keys

    def scores(self, output_weight=None):
        """L2 change after optional actual output projection [out, heads*width]."""
        flat = self.delta.reshape(len(self.ids), self.delta.shape[1] * self.delta.shape[2])
        if output_weight is not None:
            w = np.asarray(output_weight, dtype=np.float64)
            if w.ndim != 2 or w.shape[1] != flat.shape[1] or not np.isfinite(w).all():
                raise ValueError("invalid output projection")
            flat = flat @ w.T
        return np.where(self.valid, np.linalg.norm(flat, axis=1), -np.inf)


def source_influence(logits, values, source_ids):
    """Compute exact conditional mask-out deltas in FP64 reference arithmetic.

    logits: [Hq,T], post-RoPE/scaling/causal/bias, -inf for masked slots.
    values: [Hkv,T,D], standard contiguous GQA head grouping; no expansion
    by caller. source_ids: integer [T] or [Hkv,T], same slots as values.
    Source IDs are nonnegative indices into an externally pinned pointer map.
    No text, labels, token IDs, model weights or alternate corpus needed.
    Outputs are O(sources*Hq*D); call on one query position at a time.
    """
    z, v, sid = np.asarray(logits), np.asarray(values), np.asarray(source_ids)
    if (z.ndim != 2 or v.ndim != 3 or not all(v.shape) or not z.shape[0]
            or z.shape[1] != v.shape[1] or z.shape[0] % v.shape[0]
            or z.dtype.kind != 'f' or v.dtype.kind != 'f'
            or sid.dtype.kind not in 'iu' or sid.shape not in ((v.shape[1],), v.shape[:2])
            or np.any(sid < -1) or not np.isfinite(v).all()
            or np.isnan(z).any() or np.isposinf(z).any()
            or not np.isfinite(z).any(axis=1).all()):
        raise ValueError("invalid attention inputs")
    if sid.ndim == 1:
        sid = np.broadcast_to(sid, v.shape[:2])
    ids = np.unique(sid[sid >= 0])
    mass = np.zeros((len(ids), len(z)), dtype=np.float64)
    delta = np.zeros((*mass.shape, v.shape[-1]), dtype=np.float64)
    valid = np.ones(len(ids), dtype=bool)
    rep = len(z) // len(v)
    for h, raw in enumerate(z):
        row = raw.astype(np.float64, copy=False)
        vh = v[h // rep].astype(np.float64, copy=False)
        owners = sid[h // rep]
        p = np.exp(row - row.max())
        p /= p.sum()
        y = p @ vh
        owned = owners >= 0
        groups = np.searchsorted(ids, owners[owned])
        np.add.at(mass[:, h], groups, p[owned])
        np.add.at(delta[:, h], groups, p[owned, None] * vh[owned])
        m = mass[:, h]
        # y - y_without = (sum_source(p*v) - mass_source*y)/(1-mass_source).
        ordinary = m <= 0.5
        delta[ordinary, h] = ((delta[ordinary, h] - m[ordinary, None] * y)
                              / (1 - m[ordinary, None]))
        # At most one dominant group per head. Re-normalize its complement
        # directly to avoid cancellation/underflow even if its mass rounds to 1.
        for g in np.flatnonzero(~ordinary):
            other = (owners != ids[g]) & np.isfinite(row)
            if not other.any():
                valid[g] = False
                delta[g, h] = 0
                continue
            q = np.exp(row[other] - row[other].max())
            q /= q.sum()
            delta[g, h] = y - q @ vh[other]
    return SourceInfluence(ids, mass, delta, valid)


def _self_test():
    rng = np.random.default_rng(27)
    z = rng.normal(size=(32, 257)).astype(np.float32)
    v = rng.normal(size=(8, 257, 128)).astype(np.float32)
    owners = rng.integers(-1, 12, size=(8, 257))
    z[:, ::11] = -np.inf
    out = source_influence(z, v, owners)
    def attention(row, value):
        p = np.exp(row - row.max()); p /= p.sum()
        return p @ value
    for i, s in enumerate(out.ids):
        for h in range(len(z)):
            row, value = z[h].astype(float), v[h//4].astype(float)
            mask = owners[h//4] != s
            expected = attention(row, value) - attention(row[mask], value[mask])
            np.testing.assert_allclose(out.delta[i, h], expected, atol=2e-14, rtol=1e-10)
    # Dominant attention can be useless; a low-mass source may change the output.
    r = source_influence(np.log([[.8, .1, .1]]), np.array([[[0.], [9.], [-9.]]]), [0, 1, -1])
    assert r.mass[0, 0] > r.mass[1, 0] and r.scores()[0] < r.scores()[1]
    # Near-unit mass: complement is still computable when full softmax rounds to 1.
    r = source_influence(np.array([[1000., 0., -1.]]), np.array([[[3.], [5.], [5.]]]), [0, -1, -1])
    np.testing.assert_allclose(r.delta[0, 0], [-2.])
    assert r.valid[0]
    r = source_influence(np.array([[0., -np.inf]]), np.array([[[1.], [2.]]]), [0, -1])
    assert not r.valid[0] and np.isneginf(r.scores()[0])
    # Projection can cancel equal and opposite head changes.
    r = source_influence(np.zeros((2, 2)), np.array([[[1.], [0.]], [[-1.], [0.]]]), [0, -1])
    assert r.scores()[0] > 0 and r.scores([[1., 1.]])[0] == 0
    # Unscored private and masked source slots, no eligible sources.
    r = source_influence(np.array([[0., -np.inf]]), np.array([[[1.], [2.]]]), [-1, 0])
    assert r.scores()[0] == 0
    assert source_influence(np.zeros((1, 2)), np.ones((1, 2, 1)), [-1, -1]).scores().size == 0
    # Invalid all-masked row must fail, not fabricate evidence.
    try:
        source_influence(np.full((1, 2), -np.inf), np.ones((1, 2, 1)), [0, 1])
    except ValueError:
        pass
    else:
        raise AssertionError("accepted an all-masked head")
    print("source_influence: 384 head/source comparisons and 7 edge-case checks passed")


if __name__ == '__main__':
    _self_test()
