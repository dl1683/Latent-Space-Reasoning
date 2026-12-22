"""Unit tests for Weight-Space Programming (WSP) primitives."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from atlas.wsp import (
    WspBridgeOperator,
    WspContrastiveMetric,
    WspLinearProjector,
    WspWeightPatch,
    fit_shrinkage_whitener,
)


class TestShrinkageWhitener(unittest.TestCase):
    def _data(self, n: int = 300, d: int = 24, seed: int = 5) -> np.ndarray:
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((d, d)) * np.linspace(0.1, 3.0, d)[None, :]
        return (rng.standard_normal((n, d)) @ A + 2.0).astype(np.float32)

    def test_oas_shrinkage_matches_sklearn(self) -> None:
        try:
            from sklearn.covariance import oas
        except ImportError:  # pragma: no cover
            self.skipTest("scikit-learn not installed")
        for n, d in ((300, 24), (20, 24), (2000, 8)):
            X = self._data(n, d)
            _, _, alpha = fit_shrinkage_whitener(X)
            _, ref = oas(X.astype(np.float64))
            self.assertAlmostEqual(alpha, float(ref), places=10)

    def test_chunked_two_pass_is_chunk_invariant_and_whitens(self) -> None:
        X = self._data(5000, 16)
        kw = dict(shrinkage=0.0, eig_floor=0.0)
        mu1, W1, a1 = fit_shrinkage_whitener(X, chunk_size=7, **kw)
        mu2, W2, a2 = fit_shrinkage_whitener(X, chunk_size=1 << 20, **kw)
        self.assertEqual(a1, a2)
        self.assertLess(float(np.max(np.abs(mu1 - mu2))), 1e-12)
        self.assertLess(float(np.max(np.abs(W1 - W2))), 1e-9)
        self.assertTrue(np.allclose(W1, W1.T, atol=1e-12))
        U = (X.astype(np.float64) - mu1) @ W1
        cov = U.T @ U / (len(U) - 1)
        self.assertLess(float(np.max(np.abs(cov - np.eye(16)))), 1e-8)
        with self.assertRaises(ValueError):
            fit_shrinkage_whitener(X, shrinkage=1.5)
        with self.assertRaises(ValueError):
            fit_shrinkage_whitener(X, shrinkage="ledoit")

    def test_median_ridge_small_corpus_ignores_zero_eigenvalues(self) -> None:
        X = self._data(8, 64, seed=81)
        _, W, lam = fit_shrinkage_whitener(X, shrinkage="median_ridge")
        X64 = X.astype(np.float64)
        centered = X64 - X64.mean(axis=0)
        tr_avg = float(np.trace(centered.T @ centered / (len(X64) - 1))) / X.shape[1]
        condition = float(np.linalg.cond(W))
        self.assertGreaterEqual(lam, 1e-3 * tr_avg)
        self.assertTrue(np.isfinite(condition))
        self.assertLess(condition, 1000.0)

    def test_contrastive_metric_whitening_matches_legacy_inline_formula(self) -> None:
        Z = self._data(120, 32, seed=2026).astype(np.float64)
        idx = np.arange(40)
        metric = WspContrastiveMetric.fit_closed_form(
            Z, idx, idx + 40, idx + 80, rank=8, lam=0.5, beta_preserve=1.0
        )
        # Pre-refactor inline whitening (shrinkage=0.15, ddof=1, floored eig, unit RMS)
        mu = Z.mean(axis=0)
        Zc = Z - mu
        cov = (Zc.T @ Zc) / (len(Z) - 1)
        tr_avg = float(np.trace(cov)) / 32
        ev, V = np.linalg.eigh(0.85 * cov + 0.15 * tr_avg * np.eye(32))
        ev = np.maximum(ev, 1e-3 * max(tr_avg, 1e-6))
        W0 = (V * (1.0 / np.sqrt(ev))[None, :]) @ V.T
        U = Zc @ W0.T
        W0 = W0 / np.sqrt(np.mean(np.sum(U * U, axis=1)))
        self.assertLess(float(np.max(np.abs(metric.W0 - W0.astype(np.float32)))), 1e-5)
        self.assertLess(float(np.max(np.abs(metric.mu - mu.astype(np.float32)))), 1e-6)
        oas_metric = WspContrastiveMetric.fit_closed_form(
            Z, idx, idx + 40, idx + 80, rank=8, shrinkage="oas"
        )
        self.assertEqual(oas_metric.W0.shape, (32, 32))


class TestWspPrimitives(unittest.TestCase):
    def test_wsp_bridge_operator_closed_form_and_roundtrip(self) -> None:
        rng = np.random.default_rng(123)
        d = 32
        # Construct an asymmetric orthogonal shift: dst = R @ src
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        X = rng.standard_normal((80, d)).astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Y = (X @ q.T).astype(np.float32)

        # Synthetic candidate feature table: positives have higher asym + lex
        F = np.zeros((160, 5), dtype=np.float32)
        y = np.zeros(160, dtype=np.float32)
        F[:80, 0] = rng.uniform(0.2, 0.7, 80)
        F[:80, 1] = rng.uniform(0.3, 0.9, 80)
        F[:80, 2] = rng.uniform(0.2, 0.8, 80)
        F[:80, 3] = F[:80, 0] * F[:80, 2]
        y[:80] = 1.0
        F[80:, 0] = rng.uniform(0.1, 0.5, 80)
        F[80:, 1] = rng.uniform(-0.2, 0.1, 80)
        F[80:, 2] = rng.uniform(0.0, 0.1, 80)
        F[80:, 3] = F[80:, 0] * F[80:, 2]

        op = WspBridgeOperator.fit_closed_form(X, Y, F, y, rank=16, ridge_bridge=5.0)
        s_pos = op.score_edge(0, 1, X[0], Y[0], 0.5, 0.5, False)
        s_neg = op.score_edge(0, 2, X[0], -Y[0], 0.1, 0.0, False)
        self.assertGreater(s_pos, s_neg)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "wsp_op.npz"
            op.save(p)
            op2 = WspBridgeOperator.load(p)
            self.assertAlmostEqual(
                s_pos, op2.score_edge(0, 1, X[0], Y[0], 0.5, 0.5, False), places=5
            )

    def test_wsp_linear_projector_ridge_and_procrustes(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.standard_normal((120, 16)).astype(np.float32)
        q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        Y = (X @ q.astype(np.float32)) + 0.5
        p_ridge = WspLinearProjector.fit_ridge(X, Y, lam=1e-3)
        p_proc = WspLinearProjector.fit_procrustes(X, Y)
        self.assertLess(float(np.max(np.abs(p_ridge.project(X) - Y))), 1e-2)
        self.assertLess(float(np.max(np.abs(p_proc.project(X) - Y))), 1e-4)

    def test_wsp_weight_patch_apply_and_revert(self) -> None:
        import torch

        lin = torch.nn.Linear(8, 6, bias=False)
        w_orig = lin.weight.detach().clone()
        patch = WspWeightPatch()
        patch.add_low_rank_delta(lin, "weight", torch.ones(6, 2), torch.ones(2, 8), scale=0.25)
        patch.apply()
        self.assertFalse(torch.allclose(lin.weight, w_orig))
        patch.revert()
        self.assertTrue(torch.allclose(lin.weight, w_orig, atol=1e-6))

    def test_wsp_contrastive_metric_exact_and_lifts_hard_negatives(self) -> None:
        rng = np.random.default_rng(2026)
        d = 32
        Z = rng.standard_normal((120, d)).astype(np.float32)
        # Create an asymmetric shift for positives vs close topical negatives
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        R = q.astype(np.float32)
        src_idx = np.arange(0, 40)
        pos_idx = np.arange(40, 80)
        neg_idx = np.arange(80, 120)
        Z[pos_idx] = 0.6 * Z[src_idx] @ R.T + 0.4 * rng.standard_normal((40, d)).astype(np.float32)
        Z[neg_idx] = 0.85 * Z[src_idx] + 0.15 * rng.standard_normal((40, d)).astype(np.float32)

        metric = WspContrastiveMetric.fit_closed_form(
            Z, src_idx, pos_idx, neg_idx, rank=16, lam=0.5, beta_preserve=1.0
        )
        # Verify exact algebraic equivalence between W_src/W_dst and explicit u_i^T (I + P Theta Q^T) u_j
        u_all = (Z - metric.mu) @ metric.W0.T
        M = np.eye(d, dtype=np.float32) + metric.P @ metric.Theta @ metric.Q.T
        s_explicit = float(u_all[0] @ M @ u_all[40])
        s_weight = metric.score_pair(Z[0], Z[40])
        self.assertAlmostEqual(s_explicit, s_weight, places=4)

        # Positive bridges must outscore near-duplicate hard negatives after WSP update
        S_src = metric.transform_src(Z[src_idx])
        S_pos = metric.transform_dst(Z[pos_idx])
        S_neg = metric.transform_dst(Z[neg_idx])
        win_rate = float(np.mean(np.sum(S_src * S_pos, axis=1) > np.sum(S_src * S_neg, axis=1)))
        self.assertGreater(win_rate, 0.9)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "metric.npz"
            metric.save(p)
            m2 = WspContrastiveMetric.load(p)
            self.assertAlmostEqual(s_weight, m2.score_pair(Z[0], Z[40]), places=5)

    def test_symmetric_metric_core_is_the_constrained_ridge_optimum(self) -> None:
        from atlas.wsp import _symmetric_ridge_core

        rng = np.random.default_rng(57)
        r, T, C, lam, beta = 4, 30, 12, 1.0, 2.0
        bilinear = lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(len(a), r * r)
        # Asymmetric features: a_t != b_t, so vec(a b^T) has no symmetric structure
        F = bilinear(rng.standard_normal((T, r)), rng.standard_normal((T, r)) + 0.5)
        Fc = bilinear(rng.standard_normal((C, r)), rng.standard_normal((C, r)))
        y = rng.standard_normal(T)

        def objective(Theta: np.ndarray) -> float:
            t = Theta.reshape(-1)
            return float(np.sum((F @ t - y) ** 2) + lam * t @ t + beta * np.sum((Fc @ t) ** 2))

        Theta = _symmetric_ridge_core(F, y, r, lam, Fc, beta)
        self.assertTrue(np.array_equal(Theta, Theta.T))
        # Reference: raw upper-triangle parameters via the duplication matrix vec(Theta) = Dup @ t
        iu, ju = np.triu_indices(r)
        Dup = np.zeros((r * r, len(iu)))
        Dup[iu * r + ju, np.arange(len(iu))] = 1.0
        Dup[ju * r + iu, np.arange(len(iu))] = 1.0
        K = F.T @ F + lam * np.eye(r * r) + beta * (Fc.T @ Fc)
        t_ref = np.linalg.solve(Dup.T @ K @ Dup, Dup.T @ F.T @ y)
        np.testing.assert_allclose(Theta.reshape(-1), Dup @ t_ref, rtol=1e-10, atol=1e-12)
        # Solve-unconstrained-then-symmetrize is feasible but strictly worse on this problem
        theta_u = np.linalg.solve(K, F.T @ y).reshape(r, r)
        gap = objective(0.5 * (theta_u + theta_u.T)) - objective(Theta)
        self.assertGreater(gap, 1e-3 * objective(Theta))

        Z = rng.standard_normal((60, 12))
        idx = np.arange(20)
        metric = WspContrastiveMetric.fit_closed_form(
            Z, idx, idx + 20, idx + 40, preserve_pairs=(idx[:10], idx[10:] + 20), rank=4, lam=1.0,
            symmetric=True,
        )
        self.assertTrue(np.array_equal(metric.Theta, metric.Theta.T))
        self.assertTrue(np.array_equal(metric.P, metric.Q))

    def test_symmetric_ridge_core_accepts_zero_rank_whitening_only_case(self) -> None:
        from atlas.wsp import _symmetric_ridge_core

        # rank=0 is a valid no-contrast/whitening-only setting. The empty design must
        # produce an empty symmetric operator rather than failing reshape(-1, 0, 0).
        theta = _symmetric_ridge_core(np.empty((3, 0)), np.zeros(3), 0, 1.0)
        self.assertEqual(theta.shape, (0, 0))

    def test_p1_weight_patch_apply_is_transactional_on_error(self) -> None:
        import torch
        from atlas.wsp import WspWeightPatch

        m1 = torch.nn.Linear(4, 4, bias=False)
        m2 = torch.nn.Linear(4, 4, bias=False)
        orig1 = m1.weight.detach().clone()
        patch = WspWeightPatch()
        patch.add_sparse_delta(m1, "weight", torch.ones_like(m1.weight))
        # Second delta has bad shape -> apply() must fail cleanly with m1 completely unmodified!
        patch.add_sparse_delta(m2, "weight", torch.ones((2, 2)))
        with self.assertRaises(ValueError):
            patch.apply()
        self.assertTrue(torch.equal(m1.weight, orig1))
        self.assertFalse(patch._applied)


if __name__ == "__main__":
    unittest.main()
