"""Four-bit rows bound to the bank, or residuals bound to the exact subspace."""
from hashlib import sha256
from io import BytesIO

import numpy as np

from atlas.benchmarks.portable_directory import Directory, _unit
from atlas.benchmarks.portable_remaining import _pack
from atlas.benchmarks.portable_subspace import Subspace


def _binding(index, residual):
    if type(residual) is not bool or (residual and not isinstance(index, Subspace)):
        raise ValueError("residuals require the original subspace")
    n = len(index.codes) if isinstance(index, Subspace) else index.count
    return n, index.digest if residual else index.bank_digest


def _predict(index, ids):
    latent = index.codes[ids] * index.weights[ids, None]
    return (latent * index.scales) @ index.basis


def export(index, rows, *, bank_digest, residual=True):
    n, parent = _binding(index, residual)
    if index.bank_digest != bank_digest or rows.shape != (n, 4096):
        raise ValueError("misaligned refinement bank")
    x = _unit(rows)
    center = x.mean(0) if residual else np.zeros(4096, np.float32)
    if residual:
        x -= center
        for i in range(0, len(x), 128):
            x[i:i+128] -= _predict(index, slice(i, i+128))
    return _serialize(_pack(x, "block4"), center, residual, parent)


def _serialize(payload, center, residual, parent):
    stream = BytesIO()
    np.savez(stream, **payload, center=center, residual=residual, parent=parent)
    blob = stream.getvalue()
    return blob, sha256(blob).hexdigest()


class Refinement:
    def __init__(self, index, blob, *, digest):
        if sha256(blob).hexdigest() != digest:
            raise ValueError("refinement digest mismatch")
        with np.load(BytesIO(blob), allow_pickle=False) as f:
            self.residual = f["residual"].item()
            n, parent = _binding(index, self.residual)
            if f["parent"].item() != parent or f["codec"].item() != "block4":
                raise ValueError("wrong parent or codec")
            self.center, self.packed, self.scales = f["center"], f["packed"], f["scales"]
        if (self.packed.shape != (n, 2048) or self.packed.dtype != np.uint8
                or self.scales.shape != (n, 64) or self.scales.dtype != np.float32
                or not np.isfinite(self.scales).all() or np.any(self.scales < 0)
                or self.center.shape != (4096,) or self.center.dtype != np.float32
                or not np.isfinite(self.center).all() or type(self.residual) is not bool):
            raise ValueError("invalid refinement rows")
        self.index = index
        b = np.arange(256, dtype=np.uint8)
        self.pairs = np.stack([b & 15, b >> 4], axis=1).astype(np.float32) - 7

    def revise(self, added, links, *, removed, prior_keys, row_keys, bank_digest):
        """Return new (directory, block4) blob/digest pairs without the prior float bank."""
        if self.residual or not isinstance(self.index, Directory) or self.index.planes_digest is None:
            raise ValueError("expected a fixed directory and plain block4 store")
        if any(isinstance(seq, (str, bytes)) for seq in (prior_keys, row_keys, removed)):
            raise ValueError("expected explicit sequences of keys")
        prior_keys, row_keys, removed = tuple(prior_keys), tuple(row_keys), tuple(removed)
        directory = self.index.revise(added, links, removed=removed, prior_keys=prior_keys,
                                      row_keys=row_keys, bank_digest=bank_digest)
        old = {key: i for i, key in enumerate(prior_keys)}
        kept = [(j, old[k]) for j, k in enumerate(row_keys) if k in old]
        packed = np.empty((len(row_keys), 2048), dtype=np.uint8)
        scales = np.empty((len(row_keys), 64), dtype=np.float32)
        if kept:
            dest, src = np.asarray(kept).T
            packed[dest] = self.packed[src]
            scales[dest] = self.scales[src]
        if added:
            fresh = [j for j, k in enumerate(row_keys) if k in added]
            new = _pack(_unit([added[row_keys[j]] for j in fresh]), "block4")
            packed[fresh], scales[fresh] = new["packed"], new["scales"]
        payload = dict(codec="block4", packed=packed, scales=scales)
        return directory, _serialize(payload, self.center, False, bank_digest)

    def gather(self, ids):
        ids = np.asarray(ids)
        if (ids.ndim != 1 or ids.dtype.kind not in "iu"
                or np.any(ids < 0) or np.any(ids >= len(self.packed))):
            raise ValueError("invalid positions")
        x = self.pairs[self.packed[ids]].reshape(len(ids), 64, 64)
        x *= self.scales[ids, :, None]
        x = x.reshape(len(ids), 4096)
        if self.residual:
            x += _predict(self.index, ids) + self.center
        return _unit(x)
