"""Weight-Space Programming (WSP) primitives for the Latent Atlas.

First-class analytical & surgical weight adaptation tools:
  1. WspBridgeOperator: closed-form asymmetric low-rank bilinear bridge operator
     M = I + U_r S_r V_r^T + closed-form ridge utility head for co-inspection edges.
     Plugs directly into AtlasSnapshot / Atlas.maintain(new_edge_scorer=...).
  2. WspLinearProjector: exact closed-form ridge / orthogonal Procrustes alignment
     between frozen encoder unit codes and target reader layer spaces.
  3. WspWeightPatch: reversible low-rank / sparse surgical weight edit wrapper
     for PyTorch modules, enforcing explicit held-out gating and clean rollback.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class WspBridgeOperator:
    """Closed-form low-rank asymmetric bridge operator + linear utility combiner.

    Given directed unit pair (z_u, z_v), computes:
      asym_sim = z_u^T (U @ diag(s) @ V^T) z_v
    and combines [dense_sim, asym_sim, lex_sim, dense_sim * lex_sim, same_source_adj]
    with analytically solved weights ``w_feat`` and bias ``bias``.
    """

    U: np.ndarray  # [d, r] fp32
    s: np.ndarray  # [r] fp32
    V: np.ndarray  # [d, r] fp32
    w_feat: np.ndarray  # [5] fp32
    bias: float

    @classmethod
    def fit_closed_form(
        cls,
        pos_src: np.ndarray,
        pos_dst: np.ndarray,
        pair_features: np.ndarray,
        pair_labels: np.ndarray,
        *,
        rank: int = 24,
        ridge_bridge: float = 25.0,
        ridge_head: float = 5.0,
    ) -> "WspBridgeOperator":
        """Solve both the low-rank asymmetric jump matrix and utility combiner in closed form.

        Args:
            pos_src: [P, d] centered unit vectors for hop-1 / source endpoints of true bridges.
            pos_dst: [P, d] centered unit vectors for hop-2 / target endpoints of true bridges.
            pair_features: [M, 4] base features [dense_sim, lex_sim, dense*lex, same_source_adj]
                           for labeled candidate pairs (positives + hard negatives).
            pair_labels: [M] binary labels {0.0, 1.0}.
        """
        X = np.asarray(pos_src, dtype=np.float64)
        Y = np.asarray(pos_dst, dtype=np.float64)
        if X.ndim != 2 or X.shape != Y.shape or X.shape[0] < 4:
            raise ValueError("pos_src and pos_dst must have matching shape [P>=4, d]")
        d = X.shape[1]

        # Closed-form residual bridge map: predict (Y - X) from X so Delta_M captures
        # strictly non-identical cross-document bridge transitions!
        reg = ridge_bridge * np.eye(d, dtype=np.float64)
        delta_m = np.linalg.solve(X.T @ X + reg, X.T @ (Y - X))  # [d, d]
        u_full, s_full, vt_full = np.linalg.svd(delta_m, full_matrices=False)
        r = min(int(rank), len(s_full))
        U = u_full[:, :r].astype(np.float32)
        s = s_full[:r].astype(np.float32)
        V = vt_full[:r, :].T.astype(np.float32)  # [d, r]

        # Fit closed-form utility combiner weights on [dense, asym, lex, dense*lex, adj, 1]
        F = np.asarray(pair_features, dtype=np.float64)
        y = np.asarray(pair_labels, dtype=np.float64)
        if F.ndim != 2 or F.shape[1] != 5:
            raise ValueError(
                "pair_features must have shape [M, 5] = [dense, asym, lex, dense*lex, adj]"
            )
        # Standardize / balance class weights so sparse positives aren't overwhelmed
        pos_mask = y > 0.5
        n_pos = max(int(pos_mask.sum()), 1)
        n_neg = max(int((~pos_mask).sum()), 1)
        sw = np.where(pos_mask, 0.5 / n_pos, 0.5 / n_neg) * len(y)
        A = np.hstack([F, np.ones((len(F), 1), dtype=np.float64)])
        Aw = A * sw[:, None]
        reg_h = np.diag([ridge_head, ridge_head, ridge_head, ridge_head, ridge_head, 1e-4])
        theta = np.linalg.solve(Aw.T @ A + reg_h, Aw.T @ y)

        return cls(
            U=U,
            s=s,
            V=V,
            w_feat=theta[:5].astype(np.float32),
            bias=float(theta[5]),
        )

    def asym_score(self, z_src: np.ndarray, z_dst: np.ndarray) -> float:
        p_src = (z_src @ self.U) * self.s
        p_dst = z_dst @ self.V
        return float(np.dot(p_src, p_dst))

    def score_edge(
        self,
        src: int,
        dst: int,
        z_src: np.ndarray,
        z_dst: np.ndarray,
        dense_sim: float,
        lex_sim: float,
        same_source_adj: bool,
    ) -> float:
        """Drop-in EdgeScorerFn for AtlasSnapshot / Atlas.maintain."""
        d_pos = max(float(dense_sim), 0.0)
        l_pos = max(float(lex_sim), 0.0)
        a_val = self.asym_score(z_src, z_dst)
        logit = (
            float(self.w_feat[0]) * d_pos
            + float(self.w_feat[1]) * a_val
            + float(self.w_feat[2]) * l_pos
            + float(self.w_feat[3]) * (d_pos * l_pos)
            + float(self.w_feat[4]) * (1.0 if same_source_adj else 0.0)
            + self.bias
        )
        # Smooth strictly-positive softplus utility score
        if logit > 20.0:
            return logit
        if logit < -20.0:
            return math.exp(logit)
        return math.log1p(math.exp(logit))

    def save(self, path: str | Path) -> None:
        np.savez(
            Path(path),
            U=self.U,
            s=self.s,
            V=self.V,
            w_feat=self.w_feat,
            bias=np.array([self.bias], dtype=np.float32),
        )

    @classmethod
    def load(cls, path: str | Path) -> "WspBridgeOperator":
        d = np.load(Path(path))
        return cls(
            U=d["U"].astype(np.float32),
            s=d["s"].astype(np.float32),
            V=d["V"].astype(np.float32),
            w_feat=d["w_feat"].astype(np.float32),
            bias=float(d["bias"][0]),
        )


@dataclass(frozen=True)
class WspLinearProjector:
    """Closed-form Ridge or Orthogonal Procrustes projector between matched latent spaces."""

    weight: np.ndarray  # [d_in, d_out] fp32
    x_mean: np.ndarray  # [d_in] fp32
    y_mean: np.ndarray  # [d_out] fp32
    mode: str  # "ridge" | "procrustes"

    @classmethod
    def fit_ridge(
        cls, X: np.ndarray, Y: np.ndarray, *, lam: float = 10.0
    ) -> "WspLinearProjector":
        X64 = np.asarray(X, dtype=np.float64)
        Y64 = np.asarray(Y, dtype=np.float64)
        xm = X64.mean(axis=0)
        ym = Y64.mean(axis=0)
        Xc = X64 - xm
        Yc = Y64 - ym
        d_in = Xc.shape[1]
        W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d_in), Xc.T @ Yc)
        return cls(
            weight=W.astype(np.float32),
            x_mean=xm.astype(np.float32),
            y_mean=ym.astype(np.float32),
            mode="ridge",
        )

    @classmethod
    def fit_procrustes(cls, X: np.ndarray, Y: np.ndarray) -> "WspLinearProjector":
        """Orthogonal Procrustes alignment (preserves pairwise inner-product geometry)."""
        X64 = np.asarray(X, dtype=np.float64)
        Y64 = np.asarray(Y, dtype=np.float64)
        xm = X64.mean(axis=0)
        ym = Y64.mean(axis=0)
        Xc = X64 - xm
        Yc = Y64 - ym
        u, _, vt = np.linalg.svd(Xc.T @ Yc, full_matrices=False)
        W = u @ vt
        return cls(
            weight=W.astype(np.float32),
            x_mean=xm.astype(np.float32),
            y_mean=ym.astype(np.float32),
            mode="procrustes",
        )

    def project(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        return (arr - self.x_mean) @ self.weight + self.y_mean


class WspWeightPatch:
    """Reversible low-rank / sparse surgical weight edit on live PyTorch modules.

    Enforces clean apply/revert so every weight-space experiment can be gated
    strictly against held-out controls without corrupting the base checkpoint.
    """

    def __init__(self) -> None:
        self._deltas: list[tuple[Any, str, Any]] = []
        self._applied: bool = False

    def add_low_rank_delta(
        self, module: Any, param_name: str, A: Any, B: Any, *, scale: float = 1.0
    ) -> None:
        """Register a rank-r weight edit Delta_W = scale * (A @ B) on module.<param_name>."""
        import torch

        with torch.no_grad():
            delta = (scale * (A @ B)).detach().clone()
        self._deltas.append((module, param_name, delta))

    def add_sparse_delta(self, module: Any, param_name: str, delta: Any) -> None:
        """Register a surgical sparse weight delta on module.<param_name>."""
        self._deltas.append((module, param_name, delta.detach().clone()))

    def apply(self) -> None:
        if self._applied:
            return
        import torch

        with torch.no_grad():
            for mod, pname, delta in self._deltas:
                p = getattr(mod, pname)
                p.add_(delta.to(device=p.device, dtype=p.dtype))
        self._applied = True

    def revert(self) -> None:
        if not self._applied:
            return
        import torch

        with torch.no_grad():
            for mod, pname, delta in reversed(self._deltas):
                p = getattr(mod, pname)
                p.sub_(delta.to(device=p.device, dtype=p.dtype))
        self._applied = False
