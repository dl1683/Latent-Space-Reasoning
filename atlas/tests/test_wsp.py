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
)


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


if __name__ == "__main__":
    unittest.main()
