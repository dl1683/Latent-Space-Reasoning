import numpy as np
import pytest
import torch

from atlas.benchmarks.native_qwen_bank import measure, visibility


def test_mask_across_prefill_boundary_and_private_query():
    owners = torch.tensor([0, 0, 1, 1, 1, 2])
    assert visibility(owners, 3, 6, separate=True)[0, 0].int().tolist() == [
        [0, 0, 1, 1, 0, 0], [0, 0, 1, 1, 1, 0], [0, 0, 0, 0, 0, 1]]
    assert visibility(owners, 3, 6).equal(torch.ones(6, 6).tril()[3:].bool()[None, None])
    assert visibility(owners, 6, 8)[0, 0].int().tolist() == [[1] * 7 + [0], [1] * 8]


def test_masked_readout_includes_private_slots_and_checks_live_output():
    values = torch.tensor([[[0.], [9.], [-9.]]])
    logits = torch.log(torch.tensor([[.8, .1, .1], [.8, .1, .1]]))
    owners = torch.tensor([0, 1, -1])

    def project(x):
        return x.sum(1, keepdim=True)

    project.bias = None
    scores, mass, error, residual = measure(logits, values, owners, torch.zeros(2), project)
    np.testing.assert_allclose(scores, [0., 2.], atol=1e-6)
    np.testing.assert_allclose(mass, [.8, .1])
    assert error < .02 and residual < 1e-10
    with pytest.raises(RuntimeError, match="attention mismatch"):
        measure(logits, values, owners, torch.ones(2), project)
