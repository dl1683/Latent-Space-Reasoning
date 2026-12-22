"""Weight-Space Programming (WSP) primitives for the Latent Atlas.

First-class analytical & surgical weight adaptation tools:
  0. fit_shrinkage_whitener: two-pass fp64 OAS / fixed-shrinkage whitening shared by
     WspContrastiveMetric and opt-in AtlasSnapshot epoch whitening.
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


def fit_shrinkage_whitener(
    X: np.ndarray,
    *,
    shrinkage: str | float = "oas",
    eig_floor: float = 1e-3,
    chunk_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a symmetric shrinkage whitener W = C_shrunk^{-1/2}; returns (mu, W, strength).

    Covariance is accumulated in two fp64 passes over row chunks (mean, then centered
    scatter), so mmapped or fp16/fp32 inputs never materialize a full fp64 copy.
    C = scatter / (n - 1); C_shrunk = (1 - alpha) C + alpha (tr(C)/d) I.
    ``shrinkage='oas'`` uses the Oracle Approximating Shrinkage closed form
    (Chen et al. 2010, computed on the MLE covariance); a float in [0, 1] is used as is.
    ``shrinkage='median_ridge'`` instead adds the median positive covariance eigenvalue
    (floored at 1e-3 * tr(C)/d and 1e-6) and returns that lambda as ``strength``.
    OAS/float eigenvalues are floored at ``eig_floor * tr(C)/d`` before inversion.
    """
    n, d = X.shape
    if n < 1:
        raise ValueError("cannot fit a whitener on zero rows")
    step = max(int(chunk_size), 1)
    total = np.zeros(d, dtype=np.float64)
    for a in range(0, n, step):
        total += np.asarray(X[a : a + step], dtype=np.float64).sum(axis=0)
    mu = total / n
    scatter = np.zeros((d, d), dtype=np.float64)
    for a in range(0, n, step):
        Xc = np.asarray(X[a : a + step], dtype=np.float64) - mu
        scatter += Xc.T @ Xc
    cov = scatter / max(n - 1, 1)
    tr_avg = float(np.trace(cov)) / d

    if isinstance(shrinkage, str) and shrinkage.lower() == "median_ridge":
        ev, U = np.linalg.eigh(cov)
        ev = np.maximum(ev, 0.0)
        if n - 1 < d:
            ev_pos = ev[ev > 1e-12 * max(tr_avg, 1.0)]
            med = float(np.median(ev_pos)) if ev_pos.size else float(tr_avg)
            lam = max(med, 1e-3 * tr_avg, 1e-6)
        else:
            lam = max(float(np.median(ev)), 1e-6)
        W = (U * ((ev + lam) ** -0.5) @ U.T).astype(np.float32)
        return mu, W, lam

    if isinstance(shrinkage, str):
        if shrinkage.lower() != "oas":
            raise ValueError(
                f"unknown shrinkage {shrinkage!r}; use 'oas', 'median_ridge', or a float in [0, 1]"
            )
        emp = scatter / n
        mu_tr = float(np.trace(emp)) / d
        alpha_sq = float(np.mean(emp * emp))
        num = alpha_sq + mu_tr * mu_tr
        den = (n + 1.0) * (alpha_sq - mu_tr * mu_tr / d)
        alpha = 1.0 if den <= 0.0 else min(num / den, 1.0)
    else:
        alpha = float(shrinkage)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("float shrinkage must lie in [0, 1]")

    c_shrunk = (1.0 - alpha) * cov + alpha * tr_avg * np.eye(d, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(c_shrunk)
    eigvals = np.maximum(eigvals, eig_floor * max(tr_avg, 1e-6))
    W = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T  # symmetric [d, d]
    return mu, W, float(alpha)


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


def _symmetric_ridge_core(
    F: np.ndarray, y: np.ndarray, r: int, lam: float,
    Fc: np.ndarray | None = None, beta: float = 0.0,
) -> np.ndarray:
    """Exact argmin over symmetric Theta [r, r] of
    ||F vec(Theta) - y||^2 + lam ||Theta||_F^2 + beta ||Fc vec(Theta)||^2   (vec = row-major reshape).

    Theta is parameterized by v in R^{r(r+1)/2} over the orthonormal symmetric basis
    {E_ii} U {(E_ij + E_ji) / sqrt(2), i < j}, so ||Theta||_F^2 == ||v||_2^2 and the ridge term is
    unchanged. Each feature row A projects to <A, B_k>_F = (A_ij + A_ji) * (1/2 on the diagonal,
    1/sqrt(2) off it); the solve is float64 and Theta is rebuilt exactly symmetric.
    """
    iu, ju = np.triu_indices(r)
    diag = iu == ju
    proj_w = np.where(diag, 0.5, math.sqrt(0.5))
    recon_w = np.where(diag, 1.0, math.sqrt(0.5))

    def project(M: np.ndarray) -> np.ndarray:
        # Spell out the sample count so the empty r=0 design remains well-defined.
        # NumPy cannot infer -1 when the requested trailing product is also zero.
        A = np.asarray(M, dtype=np.float64).reshape(M.shape[0], r, r)
        return (A[:, iu, ju] + A[:, ju, iu]) * proj_w

    G = project(F)
    H = G.T @ G + lam * np.eye(len(iu), dtype=np.float64)
    if Fc is not None:
        Gc = project(Fc)
        H = H + beta * (Gc.T @ Gc)
    v = np.linalg.solve(H, G.T @ np.asarray(y, dtype=np.float64))
    Theta = np.zeros((r, r), dtype=np.float64)
    Theta[iu, ju] = v * recon_w
    Theta[ju, iu] = v * recon_w
    return Theta


@dataclass(frozen=True)
class WspContrastiveMetric:
    """Whitened, preservation-constrained closed-form directed routing metric (Astra WSP #2).

    Given raw vectors z_i, z_j:
      1. Shrinkage whitening: W0 = ((1-a)*Cov + a*(tr/d)*I)^{-1/2} (eigenvalue-floored)
      2. Contrastive low-rank basis P, Q in R^{d x r} from hard-negative triple matrix
         D = (1/N) sum u_i (u_p - u_n)^T = U S V^T
      3. Closed-form preservation-constrained solve for r x r core Theta:
         theta* = (F^T Omega F + lam I + beta F_c^T F_c)^{-1} F^T Omega y
         (symmetric=True solves the same objective exactly over symmetric Theta; _symmetric_ridge_core)
      4. Exact low-rank post-encoder weight update:
         Delta_W_src = Q @ Theta^T @ P^T @ W0,  W_src = W0 + Delta_W_src,  W_dst = W0
         s(i, j) = (W_src (z_i - mu))^T (W_dst (z_j - mu)) = u_i^T (I + P Theta Q^T) u_j
    """

    mu: np.ndarray  # [d] fp32
    W0: np.ndarray  # [d, d] fp32 (whitening matrix)
    P: np.ndarray  # [d, r] fp32
    Q: np.ndarray  # [d, r] fp32
    Theta: np.ndarray  # [r, r] fp32
    W_src: np.ndarray  # [d, d] fp32 = W0 + Q @ Theta^T @ P^T @ W0
    W_dst: np.ndarray  # [d, d] fp32 = W0

    @classmethod
    def fit_closed_form(
        cls,
        train_vecs: np.ndarray,
        src_idx: np.ndarray,
        pos_idx: np.ndarray,
        neg_idx: np.ndarray,
        *,
        preserve_pairs: tuple[np.ndarray, np.ndarray] | None = None,
        rank: int = 16,
        shrinkage: str | float = 0.15,
        eig_floor: float = 1e-3,
        margin: float = 1.5,
        lam: float = 10.0,
        beta_preserve: float = 25.0,
        symmetric: bool = False,
    ) -> "WspContrastiveMetric":
        """Fit shrinkage whitening + rank-r contrastive metric entirely in closed form on CPU."""
        Z = np.asarray(train_vecs, dtype=np.float64)
        d = Z.shape[1]

        # 1. Shrinkage-regularized whitening W0 = C^{-1/2} with eigenvalue floor
        mu, W0, _ = fit_shrinkage_whitener(Z, shrinkage=shrinkage, eig_floor=eig_floor)
        Zc = Z - mu

        # Transform training vectors into whitened space u = (z - mu) @ W0^T (= W0 (z - mu))
        U_all = Zc @ W0.T  # [n, d]
        # Scale whitened space to unit RMS norm so margin & regularization are dimension-invariant
        rms = math.sqrt(float(np.mean(np.sum(U_all * U_all, axis=1))))
        if rms > 1e-12:
            W0 = W0 / rms
            U_all = U_all / rms

        u_i = U_all[src_idx]  # [T, d]
        u_p = U_all[pos_idx]
        u_n = U_all[neg_idx]
        diff_pn = u_p - u_n  # [T, d]

        # 2. Contrast matrix D = (1/T) sum u_i (u_p - u_n)^T -> top-r left/right subspaces
        T = len(src_idx)
        D = (u_i.T @ diff_pn) / max(T, 1)
        if symmetric:
            D = 0.5 * (D + D.T)
        u_svd, _, vt_svd = np.linalg.svd(D, full_matrices=False)
        r = min(int(rank), d, len(u_svd))
        P = u_svd[:, :r]  # [d, r]
        Q = P if symmetric else vt_svd[:r, :].T  # [d, r]

        # 3. Linear margin regression in theta = vec(Theta) (only r^2 = 256 params!)
        a = u_i @ P  # [T, r]
        b = diff_pn @ Q  # [T, r]
        # F_t = vec(a_t b_t^T) -> [T, r*r]
        F = (a[:, :, None] * b[:, None, :]).reshape(T, r * r)
        base_margin = np.sum(u_i * diff_pn, axis=1)
        y = margin - base_margin

        # Preservation penalty: F_c theta ~ 0 on ordinary retrieval control pairs
        Fc = None
        if preserve_pairs is not None and len(preserve_pairs[0]) > 0:
            ca_idx, cb_idx = preserve_pairs
            ac = U_all[ca_idx] @ P
            bc = U_all[cb_idx] @ Q
            Fc = (ac[:, :, None] * bc[:, None, :]).reshape(len(ca_idx), r * r)

        if symmetric:  # exact constrained optimum over Theta = Theta^T (not solve-then-symmetrize)
            Theta = _symmetric_ridge_core(F, y, r, lam, Fc, beta_preserve)
        else:
            H = F.T @ F + lam * np.eye(r * r, dtype=np.float64)
            if Fc is not None:
                H = H + beta_preserve * (Fc.T @ Fc)
            Theta = np.linalg.solve(H, F.T @ y).reshape(r, r)

        # Exact low-rank post-encoder weight update: Delta_W_src = Q @ Theta^T @ P^T @ W0
        # Wait: verify row/col convention!
        # We want (src_row) . (dst_row) = (u_i^T M u_j) where u_i = (z_i - mu) @ W0^T
        # u_i^T (I + P Theta Q^T) u_j = ((z_i - mu) @ W0^T @ (I + P Theta Q^T)) . ((z_j - mu) @ W0^T)
        # In PyTorch F.linear(x, W) = x @ W^T, so:
        #   W_dst = W0  =>  F.linear(z_j - mu, W_dst) = (z_j - mu) @ W0^T = u_j
        #   W_src = (I + Q @ Theta^T @ P^T) @ W0  =>  W_src^T = W0^T @ (I + P @ Theta @ Q^T)
        #   => F.linear(z_i - mu, W_src) = (z_i - mu) @ W0^T @ (I + P @ Theta @ Q^T) = u_i^T M !
        delta_W_src = Q @ Theta.T @ P.T @ W0
        W_src = W0 + delta_W_src
        W_dst = W0

        return cls(
            mu=mu.astype(np.float32),
            W0=W0.astype(np.float32),
            P=P.astype(np.float32),
            Q=Q.astype(np.float32),
            Theta=Theta.astype(np.float32),
            W_src=W_src.astype(np.float32),
            W_dst=W_dst.astype(np.float32),
        )

    def transform_src(self, Z: np.ndarray) -> np.ndarray:
        """Compute W_src (z - mu) in row-major [N, d] for MIPS candidate generation & scoring."""
        return ((np.asarray(Z, dtype=np.float32) - self.mu) @ self.W_src.T).astype(
            np.float32, copy=False
        )

    def transform_dst(self, Z: np.ndarray) -> np.ndarray:
        """Compute W_dst (z - mu) in row-major [N, d] for MIPS candidate generation & scoring."""
        return ((np.asarray(Z, dtype=np.float32) - self.mu) @ self.W_dst.T).astype(
            np.float32, copy=False
        )

    def score_pair(self, z_i: np.ndarray, z_j: np.ndarray) -> float:
        s_i = (np.asarray(z_i, dtype=np.float32) - self.mu) @ self.W_src.T
        d_j = (np.asarray(z_j, dtype=np.float32) - self.mu) @ self.W_dst.T
        return float(np.dot(s_i, d_j))

    def save(self, path: str | Path) -> None:
        np.savez(
            Path(path),
            mu=self.mu,
            W0=self.W0,
            P=self.P,
            Q=self.Q,
            Theta=self.Theta,
            W_src=self.W_src,
            W_dst=self.W_dst,
        )

    @classmethod
    def load(cls, path: str | Path) -> "WspContrastiveMetric":
        d = np.load(Path(path))
        return cls(
            mu=d["mu"].astype(np.float32),
            W0=d["W0"].astype(np.float32),
            P=d["P"].astype(np.float32),
            Q=d["Q"].astype(np.float32),
            Theta=d["Theta"].astype(np.float32),
            W_src=d["W_src"].astype(np.float32),
            W_dst=d["W_dst"].astype(np.float32),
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

    Saves exact original parameter tensors before mutation so rollback is bit-exact
    even under bf16/fp16 precision (never relying on lossy add/subtract inversion).
    """

    def __init__(self) -> None:
        self._deltas: list[tuple[Any, str, Any]] = []
        self._originals: list[tuple[Any, str, Any]] = []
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

        # Pre-validate all targets & shapes before mutating any tensor (transactional)
        targets: list[tuple[Any, str, Any, Any]] = []
        for mod, pname, delta in self._deltas:
            if not hasattr(mod, pname):
                raise AttributeError(f"Module {type(mod).__name__} has no attribute {pname!r}")
            p = getattr(mod, pname)
            if tuple(p.shape) != tuple(delta.shape):
                raise ValueError(f"Shape mismatch for {pname}: param {tuple(p.shape)} vs delta {tuple(delta.shape)}")
            targets.append((mod, pname, p, delta))

        originals: list[tuple[Any, str, Any]] = []
        try:
            with torch.no_grad():
                for mod, pname, p, delta in targets:
                    originals.append((mod, pname, p.detach().clone()))
                    p.add_(delta.to(device=p.device, dtype=p.dtype))
        except BaseException:
            with torch.no_grad():
                for mod, pname, orig in reversed(originals):
                    getattr(mod, pname).copy_(orig)
            self._originals = []
            self._applied = False
            raise
        self._originals = originals
        self._applied = True

    def revert(self) -> None:
        if not self._applied:
            return
        import torch

        with torch.no_grad():
            for mod, pname, orig in reversed(self._originals):
                getattr(mod, pname).copy_(orig)
        self._originals = []
        self._applied = False
