"""Standalone D2 probe: source-free scoring of valid cached GLiNER spans.

The caller supplies native, already projected label vectors and an external
pinned locator table. This is not a GLiNER loader or a native span decoder.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PackedBank:
    vectors: np.ndarray
    positions: np.ndarray
    grid_shape: tuple[int, int]
    world_pin: str
    model_pin: str

    def __post_init__(self):
        v, p = np.array(self.vectors, copy=True), np.array(self.positions, copy=True)
        w, k = self.grid_shape
        if (not self.world_pin or not self.model_pin or w <= 0 or k <= 0
                or v.ndim != 2 or v.shape[1] == 0 or v.dtype != np.float32
                or not np.isfinite(v).all() or p.dtype != np.int64
                or p.shape != (len(v),) or len(v) == 0
                or p[0] < 0 or p[-1] >= w * k or np.any(p[1:] <= p[:-1])):
            raise ValueError("Invalid bank or pins")
        v.flags.writeable = p.flags.writeable = False
        object.__setattr__(self, "vectors", v)
        object.__setattr__(self, "positions", p)

    @classmethod
    def pack(cls, grid, valid, *, world_pin, model_pin):
        grid, valid = np.asarray(grid), np.asarray(valid)
        if grid.ndim != 3 or valid.shape != grid.shape[:2] or valid.dtype != np.bool_:
            raise ValueError("Expected [words,width,dim] grid and bool [words,width] mask")
        return cls(grid[valid], np.flatnonzero(valid).astype(np.int64),
                   grid.shape[:2], world_pin, model_pin)

    def score(self, projected_labels, *, world_pin, model_pin):
        if (world_pin, model_pin) != (self.world_pin, self.model_pin):
            raise ValueError("Stale world or incompatible model")
        p = np.asarray(projected_labels)
        if (p.ndim != 2 or p.shape[1] != self.vectors.shape[1]
                or p.dtype != np.float32 or not np.isfinite(p).all()):
            raise ValueError("Expected finite fp32 projected label rows")
        logits = self.vectors @ p.T
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite logits")
        return logits

    def save(self, path):
        with Path(path).open("xb") as f:
            np.savez(f, vectors=self.vectors, positions=self.positions,
                     grid_shape=np.asarray(self.grid_shape, dtype=np.int64),
                     world_pin=self.world_pin, model_pin=self.model_pin)
        return sha256(Path(path).read_bytes()).hexdigest()

    @classmethod
    def load(cls, path, *, artifact_sha256, world_pin, model_pin):
        import io
        payload = Path(path).read_bytes()
        if sha256(payload).hexdigest() != artifact_sha256:
            raise ValueError("Artifact hash mismatch")
        with np.load(io.BytesIO(payload), allow_pickle=False) as a:
            if set(a.files) != {"vectors", "positions", "grid_shape", "world_pin", "model_pin"}:
                raise ValueError("Unexpected persistent fields")
            if a["grid_shape"].shape != (2,) or a["grid_shape"].dtype != np.int64:
                raise ValueError("Invalid grid shape")
            bank = cls(a["vectors"], a["positions"], tuple(map(int, a["grid_shape"])),
                       str(a["world_pin"].item()), str(a["model_pin"].item()))
        if (world_pin, model_pin) != (bank.world_pin, bank.model_pin):
            raise ValueError("Stale world or incompatible model")
        return bank
