"""CPU attention-operator checks at the pinned donor geometry. No model weights."""
from types import SimpleNamespace

import pytest
import torch

from atlas.benchmarks.native_facet_sdpa import _Audit, checked_capture


def _inputs():
    # Unequal lengths ensure reverse order changes the boundary.
    return ((10, 11, 12), (20, 21, 22, 23)), ((1,), (1, 2))


class OperatorProbe:
    """Exercise the installed Transformers SDPA path with known value markers."""

    training = False
    config = SimpleNamespace(_attn_implementation="sdpa", hidden_size=4096,
                             num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                             num_hidden_layers=36, max_position_embeddings=262144)
    layers = range(36)
    embed_tokens = SimpleNamespace(weight=torch.empty(0))

    def __init__(self, calls=36):
        self.calls = calls

    def __call__(self, *, input_ids, position_ids, attention_mask, use_cache, return_dict):
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        assert not use_cache and return_dict
        n = input_ids.shape[-1]
        assert torch.equal(position_ids, torch.arange(n)[None])
        q = torch.zeros(1, 32, n, 128)
        k = torch.zeros(1, 8, n, 128)
        v = input_ids[:, None, :, None].expand(1, 8, n, 128).float()
        module = SimpleNamespace(num_key_value_groups=4, is_causal=True)
        for _ in range(self.calls):
            out, _ = sdpa_attention_forward(module, q, k, v, attention_mask)
        return SimpleNamespace(last_hidden_state=out.reshape(1, n, 4096))


def test_installed_sdpa_obeys_visibility_and_restores_canonical_order():
    pytest.importorskip("transformers")
    guards = []
    views, maxima = checked_capture(OperatorProbe(), *_inputs(), before=lambda: guards.append(1),
                                    max_tokens=7, tolerance=1e-5)
    assert len(guards) == len(maxima) == 4 and max(maxima) < 1e-5
    jf, sf, jr, sr = views
    torch.testing.assert_close(jf[0], sf[0])
    torch.testing.assert_close(jr[1], sr[1])
    for a, b in zip(sf, sr, strict=True):
        torch.testing.assert_close(a, b)
    assert jf[1][0, 0].item() == pytest.approx((10 + 11 + 12 + 20 + 21) / 5)
    assert sf[1][0, 0].item() == pytest.approx(20.5)
    assert jr[0][0, 0].item() == pytest.approx((20 + 21 + 22 + 23 + 10 + 11) / 6)
    with pytest.raises(RuntimeError, match="36 observed"):
        checked_capture(OperatorProbe(35), *_inputs(), before=lambda: None,
                        max_tokens=7, tolerance=1e-5)


def test_mask_drift_even_in_place_fails_before_attention():
    q = torch.zeros(1, 32, 7, 128)
    mask = torch.ones(1, 1, 7, 7, dtype=torch.bool).tril()
    audit = _Audit(mask, 3, 1e-5)
    mask[0, 0, 3, 0] = False
    with pytest.raises(RuntimeError, match="SDPA mask"), audit:
        torch.nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=mask)


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("separate", (False, True))
def test_nonuniform_attention_operator(dtype, separate):
    pytest.importorskip("transformers")
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    module = SimpleNamespace(num_key_value_groups=4, is_causal=True)
    for i in (19, 53, 101, 211):
        n = i + 47
        ids = torch.arange(n)
        mask = ids[:, None] >= ids[None, :]
        if separate:
            mask &= (ids[:, None] < i) == (ids[None, :] < i)
        mask = mask[None, None]
        generator = torch.Generator().manual_seed(27 + i)
        for multiplier in (0.25, 1, 4, 8):
            q, k, v = [torch.randn(1, h, n, 128, generator=generator).to(dtype)
                       for h in (32, 8, 8)]
            q *= multiplier
            audit = _Audit(mask, i, 0.05, content=i + 14)
            with audit:
                sdpa_attention_forward(module, q, k, v, mask, scaling=128 ** -.5)
            assert len(audit.errors) == 1
