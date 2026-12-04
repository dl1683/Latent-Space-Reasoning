import unittest

import torch

from atlas.benchmarks.train_world_state_musique import (
    _compile_factorized,
    _factorized_grouped_step_gradients,
)
from atlas.world_state import SetWitnessRouter, WorldStateCompiler


class FactorizedWorldStateTests(unittest.TestCase):
    def test_source_postings_are_local_and_global_slots_are_fixed_mean(self):
        torch.manual_seed(11)
        compiler = WorldStateCompiler(dim=16, n_slots=8, link_budget=3, n_heads=4).eval()
        D = torch.randn(8, 16)
        source_rows = [
            torch.tensor([0, 3]),
            torch.tensor([1, 5, 7]),
            torch.tensor([2, 4, 6]),
        ]

        compiled, parts, order, lengths, weights = _compile_factorized(compiler, D, source_rows, 3)
        expected_G = sum(
            (part.G * weight for part, weight in zip(parts, weights)),
            torch.zeros_like(parts[0].G),
        )
        expected_P_idx = torch.cat([part.P_idx for part in parts]).index_select(0, order)
        expected_P_val = torch.cat([part.P_val for part in parts]).index_select(0, order)
        self.assertEqual(lengths, [2, 3, 3])
        torch.testing.assert_close(compiled.G, expected_G)
        torch.testing.assert_close(compiled.P_idx, expected_P_idx)
        torch.testing.assert_close(compiled.P_val, expected_P_val)

        edited = D.clone()
        edited[source_rows[1]] += 0.25
        changed, *_ = _compile_factorized(compiler, edited, source_rows, 3)
        local_rows = source_rows[0]
        torch.testing.assert_close(compiled.P_idx[local_rows], changed.P_idx[local_rows])
        torch.testing.assert_close(compiled.P_val[local_rows], changed.P_val[local_rows])
        self.assertFalse(torch.allclose(compiled.G, changed.G))

    def test_factorized_grouped_objective_backpropagates_to_compiler_and_reader(self):
        torch.manual_seed(17)
        compiler = WorldStateCompiler(dim=16, n_slots=8, link_budget=3, n_heads=4).double()
        router = SetWitnessRouter(dim=16, n_witness=4, n_heads=4).double()
        D = torch.randn(8, 16, dtype=torch.float64)
        source_rows = [
            torch.tensor([0, 3]),
            torch.tensor([1, 5, 7]),
            torch.tensor([2, 4, 6]),
        ]
        questions = [
            (torch.randn(16, dtype=torch.float64), [[0], [1]]),
            (torch.randn(16, dtype=torch.float64), [[6], [7]]),
        ]

        losses = _factorized_grouped_step_gradients(
            compiler, router, D, source_rows, questions, chunk_size=3
        )
        gradients = [
            parameter.grad
            for parameter in list(compiler.parameters()) + list(router.parameters())
            if parameter.grad is not None
        ]
        self.assertEqual(len(losses), len(questions))
        self.assertTrue(all(torch.isfinite(torch.tensor(loss)) for loss in losses))
        self.assertTrue(gradients)
        self.assertTrue(all(bool(torch.isfinite(gradient).all()) for gradient in gradients))
        self.assertGreater(sum(float(gradient.abs().sum()) for gradient in gradients), 0.0)


if __name__ == "__main__":
    unittest.main()
