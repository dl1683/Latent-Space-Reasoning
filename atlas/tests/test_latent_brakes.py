"""Load-bearing invariants of `atlas.latent_brakes`: tiny tensors, CPU only, no model."""
import contextlib, decimal
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from atlas import latent_brakes as lb

INF, NAN = float("inf"), float("nan")

@pytest.mark.parametrize("keep", [[1, 0, 1, 1, 0], [0, 0, 0, 0, 0]])
@pytest.mark.parametrize("additive", [True, False])
@pytest.mark.parametrize("shape", [(5,), (1, 5), (2, 1, 1, 5)])
def test_mass_matches_sdpa_for_every_mask_shape_including_fully_masked(keep, additive, shape):
    q, k, mask = torch.randn(2, 4, 3, 8), torch.randn(2, 2, 5, 8), torch.tensor(keep, dtype=torch.bool).expand(shape)
    mask = torch.zeros(shape).masked_fill(~mask, -INF) if additive else mask
    values = torch.eye(5).expand(2, 4, 5, 5)  # identity values: the SDPA output is the attention itself
    want = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), values, attn_mask=mask.expand(2, 1, 3, 5))
    got = lb.last_query_memory_mass(q, k, 8 ** -0.5, 4, mask)
    assert torch.allclose(got, want[:, :, -1, :4].mean(1), atol=1e-6) and bool(got.any()) == any(keep)

def test_tombstones_always_win_and_non_floating_operands_are_rejected():
    bias = lb.compute_refractory_bias([torch.tensor([0.8, 0.1, 0.05])], 2.0, protected_slots=[0], tombstoned_slots=[0])
    assert lb.compose_memory_slot_mask(3, refractory_bias=bias, protected_slots=[0, 1]).tolist() == [-INF, 0.0, -1.0]
    for dtype in (torch.bool, torch.int8, None):
        pytest.raises(ValueError, lb.compose_memory_slot_mask, 3, tombstoned_slots=[0], dtype=dtype)
    ints = torch.tensor([100, 100], dtype=torch.int8)
    pytest.raises(ValueError, lb.enclose_affine_box, torch.eye(2, dtype=torch.int8), ints, ints, ints)
    pytest.raises(ValueError, lb.compute_refractory_bias, [ints], 1.0)

@pytest.mark.parametrize("peak", [1e-14, 1e-60])
def test_tiny_peak_is_exact_and_an_exception_after_commit_publishes_nothing(peak):
    mass, out = torch.tensor([peak, peak / 2, 0.0], dtype=torch.float64), []
    assert lb.compute_refractory_bias([mass], 2.0).tolist() == [-2.0, -1.0, 0.0]
    for divisor in (0, 1):  # the division runs after commit() and fails only the first request
        with contextlib.suppress(ZeroDivisionError), lb.AttentionMassCapture.capture(out) as cap:
            lb.AttentionMassCapture.record(mass * 0 + divisor)
            cap.commit()
            1 / divisor
    assert [m.tolist() for m in out] == [[1.0, 1.0, 1.0]]

def test_gate_reaches_all_four_states_and_non_finite_values_never_answer():
    def gate(low="a", high="a", pointers=(), **changes):
        flags = dict(margin=0.5, min_margin=0.1, cover_complete=True, tombstones=(), quarantined=()) | changes
        return lb.decide_support_gate({*low}, {*high}, verified_pointers=pointers, **flags).state.name
    assert (gate(), gate("ab", "ab")) == ("ANSWER_LATENT", "VERIFY_CONFLICT")
    for bad in (*({"margin": m} for m in (INF, torch.tensor(INF), -INF, NAN, 0.05)), {"tombstones": [1]}, {"quarantined": [1]},
                {"cover_complete": False}, {"high": "ab"}, *({"low": [x], "high": [x]} for x in (
                    INF, np.float32(INF), np.float64(NAN), decimal.Decimal("NaN"), 1j * INF, torch.tensor(NAN)))):
        assert (gate(**bad), gate(**bad, pointers=["p"])) == ("REFUSE_UNRESOLVED", "EXIT_TO_RAW_POINTERS")
