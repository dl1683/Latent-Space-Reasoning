"""Offline NF4 checks. Set ATLAS_QWEN3_8B to the local b968826d snapshot for layer parity."""
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from atlas.benchmarks.native_nf4 import NativeNF4Reader
from atlas.benchmarks.native_nf4_fit import _read_views
from atlas.gated_reader import DonorCrossAttentionAdapter
from atlas.snapshot import Pointer


def test_never_shares_dense_bank_identity():
    with pytest.raises(RuntimeError, match="dense bank"):
        _ = NativeNF4Reader.__new__(NativeNF4Reader).fingerprint


def test_views_get_independent_verified_reads(tmp_path):
    paths = {}
    pointers = []
    for i, name in enumerate(("lead", "one", "two")):
        raw = name.encode()
        paths[name] = tmp_path / name
        paths[name].write_bytes(raw)
        pointers.append(Pointer(i, name, "v", 0, len(raw), sha256(raw).hexdigest(), 1, 1))
    lead, a, b = pointers
    prompts = []

    def rank(prompt):
        prompts.append(prompt)
        return dict(pointers=(lead, a, b),
                    feedback_step_rankings=[dict(pointers=(b, a)), dict(pointers=())])

    _, result = _read_views(rank, "Where?", lead, paths)
    assert prompts == ["Where?\nAlready read passage:\nlead"]
    assert result == dict(pooled=(("lead", "one"), 7), first=(("lead", "two"), 7),
                          second=(("lead",), 4))
    paths["lead"].write_bytes(b"edit")
    with pytest.raises(RuntimeError, match="unverified"):
        _read_views(rank, "Where?", lead, paths)
    assert len(prompts) == 1


@pytest.mark.skipif(not os.getenv("ATLAS_QWEN3_8B"), reason="needs local Qwen3-8B snapshot")
def test_qwen3_nf4_layer17_gradients():
    import bitsandbytes as bnb
    from safetensors import safe_open
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    root = Path(os.environ["ATLAS_QWEN3_8B"])
    index = json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]

    def weight(name):
        key = f"model.layers.17.self_attn.{name}.weight"
        with safe_open(root/index[key], framework="pt", device="cpu") as stream:
            return stream.get_tensor(key)

    attn = SimpleNamespace(num_key_value_groups=4, head_dim=128, scaling=128**-.5)
    projections = ("k_proj", "v_proj", "q_proj", "o_proj")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(712)
        for name in projections:
            w = weight(name)
            layer = bnb.nn.Linear4bit(w.shape[1], w.shape[0], bias=False, compute_dtype=torch.bfloat16,
                                       compress_statistics=True, quant_type="nf4")
            layer.load_state_dict({"weight": w})
            setattr(attn, name, layer.bfloat16().to("cpu").eval())
        for name in ("k_norm", "q_norm"):
            norm = Qwen3RMSNorm(128, eps=1e-6).bfloat16()
            norm.load_state_dict({"weight": weight(name)})
            setattr(attn, name, norm.requires_grad_(False))
        adapter = DonorCrossAttentionAdapter(1024, 4096, 32)
        with torch.no_grad():
            adapter.gate.fill_(.1)
        query = torch.randn(1, 3, 4096, dtype=torch.bfloat16, requires_grad=True)
        slots = torch.randn(1, 8, 1024, requires_grad=True)

    def measure():
        k, v = adapter.project_memory_kv(attn, slots, None)
        out = adapter.attend(attn, query, k, v)
        grads = torch.autograd.grad(out.float().square().mean(), [slots, query, *adapter.parameters()])
        return k, v, out, *grads

    actual = measure()
    for name in projections:
        layer = getattr(attn, name)
        w = bnb.functional.dequantize_4bit(layer.weight.detach(), quant_state=layer.weight.quant_state)
        dense = torch.nn.Linear(layer.in_features, layer.out_features, bias=False, device="meta")
        dense.load_state_dict({"weight": w}, assign=True)
        setattr(attn, name, dense.requires_grad_(False))
    for result, expected in zip(actual, measure(), strict=True):
        assert torch.isfinite(result).all() and torch.any(result)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
