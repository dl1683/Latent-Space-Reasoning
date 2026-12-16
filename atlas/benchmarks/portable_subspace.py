"""Query-blind, rank-256 int8 snapshot of 4096-wide source embeddings."""
from hashlib import sha256
from io import BytesIO

import numpy as np

from atlas.benchmarks.portable_directory import _unit


def _pack(matrix):
    scale = np.max(np.abs(matrix), axis=1) / 127
    codes = np.rint(matrix / np.where(scale > 0, scale, 1)[:, None])
    return codes.clip(-127, 127).astype(np.int8), scale


def build(rows, *, bank_digest, fit=None, random=False, centered=True):
    """Fit only on the indicated sources, then encode every row in snapshot order."""
    x = _unit(rows)
    if x.ndim != 2 or x.shape[1] != 4096 or len(bytes.fromhex(bank_digest)) != 32:
        raise ValueError("expected 8B bank and SHA256 pin")
    sample = x if fit is None else x[fit]
    if sample.ndim != 2 or len(sample) <= 256:
        raise ValueError("need more than 256 fitting rows")
    y = sample - sample.mean(axis=0) if centered else sample
    axes = np.random.default_rng(27).standard_normal((4096, 256), dtype=np.float32)
    if random:
        axes, _ = np.linalg.qr(axes)
    else:
        for _ in range(2):
            axes, _ = np.linalg.qr(y.T @ (y @ axes))
    basis, scales = _pack(axes.T)
    # Quantize coordinates and query against the same decoded shared basis.
    values = x @ (basis * scales[:, None]).T
    codes, weights = _pack(values - values.mean(axis=0))
    stream = BytesIO()
    np.savez(stream, basis=basis, scales=scales, codes=codes, weights=weights, bank=bank_digest)
    blob = stream.getvalue()
    return blob, sha256(blob).hexdigest()


class Subspace:
    def __init__(self, blob, *, digest, bank_digest):
        if sha256(blob).hexdigest() != digest:
            raise ValueError("snapshot digest mismatch")
        self.digest, self.bank_digest = digest, bank_digest
        with np.load(BytesIO(blob), allow_pickle=False) as f:
            if f["bank"].item() != bank_digest:
                raise ValueError("wrong vector bank")
            self.basis, self.scales = f["basis"], f["scales"]
            self.codes, self.weights = f["codes"], f["weights"]
        if (self.basis.shape != (256, 4096) or self.codes.shape != (len(self.weights), 256)
                or self.scales.shape != (256,) or self.weights.ndim != 1
                or self.codes.dtype != np.int8 or self.basis.dtype != np.int8
                or any(v.dtype != np.float32 or not np.isfinite(v).all() or np.any(v < 0)
                       for v in (self.scales, self.weights))):
            raise ValueError("invalid projection")

    def order(self, query):
        q = _unit(query)
        if q.shape != (4096,):
            raise ValueError("expected one 8B question")
        latent = (self.basis @ q)*self.scales
        scores = (self.codes @ latent)*self.weights
        return np.argsort(-scores, kind="stable")

    def rerank(self, query, gather, *, count=32, keep_tail=False):
        if type(count) is not int or not 1 <= count <= len(self.codes):
            raise ValueError("invalid gather count")
        order = self.order(query)
        ids = order[:count]
        rows = _unit(gather(ids.copy()))
        if rows.shape != (count, 4096):
            raise ValueError("misaligned gather")
        ranked = ids[np.argsort(-(rows @ _unit(query)), kind="stable")]
        return np.r_[ranked, order[count:]] if keep_tail else ranked
