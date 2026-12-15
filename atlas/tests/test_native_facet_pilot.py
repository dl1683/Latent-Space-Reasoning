"""Driver wiring checks. No checkpoint loading or neural execution."""
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from atlas.benchmarks import native_facet_pilot as pilot
from atlas.benchmarks import native_facet_reads as reader
from atlas.benchmarks import native_facet_sdpa as sdpa


def test_preflight_rejects_unpinned_content():
    with pytest.raises(ValueError, match="pinned"):
        pilot.preflight({str(i): b"changed" for i in range(20)}, ["a", "b"], None, pilot.PINS[0])


def test_pilot_limits_model_calls_and_preserves_matched_controls(monkeypatch):
    path = "models--Qwen--Qwen3-VL-Embedding-8B/snapshots/" + pilot.REVISION
    tok = SimpleNamespace(name_or_path=path)
    projection = SimpleNamespace(training=False, compute_dtype=torch.bfloat16,
                                 weight=SimpleNamespace(quant_state=SimpleNamespace(quant_type="nf4", nested=True)))
    layer = SimpleNamespace(self_attn=SimpleNamespace(q_proj=projection, k_proj=projection,
                                                     v_proj=projection, o_proj=projection),
                            mlp=SimpleNamespace(up_proj=projection, down_proj=projection, gate_proj=projection))
    config = SimpleNamespace(model_type="qwen3_vl_text", hidden_size=4096, num_attention_heads=32,
                             num_key_value_heads=8, head_dim=128, num_hidden_layers=36, _attn_implementation="sdpa")
    language = SimpleNamespace(training=False, config=config, layers=[layer]*36,
                               embed_tokens=SimpleNamespace(weight=SimpleNamespace(dtype=torch.bfloat16)))
    model = SimpleNamespace(training=False, config=tok, language_model=language)
    data = {str(i): b"source" for i in range(20)}
    questions = ["alpha", "beta"]
    pin = sha256(repr((data, *questions)).encode()).hexdigest()
    monkeypatch.setattr(pilot, "PINS", (pin,))
    monkeypatch.setattr(pilot, "frame", lambda *a, **kw: ((1, 2, 3), (1,)))
    assert pilot.preflight(data, questions, tok, pin)["joint_bytes"] == 20*2*4096*4
    calls = []

    def fake_evaluate(data, questions, tokenizer, independent, capture, **kwargs):
        assert kwargs == dict(framed=True, include_factorial=True, include_suffix=True, boundary_limit=0.)
        assert independent.func is sdpa.checked_independent and capture.func is sdpa.checked_capture
        assert capture.keywords["storage_dtype"] == torch.float32
        assert capture.keywords["max_tokens"] == 2900 and capture.keywords["tolerance"] == .05
        for _ in range(22):
            independent.keywords["before"]()
        for _ in range(4):
            capture.keywords["before"]()
        with pytest.raises(RuntimeError, match="extra forward"):
            capture.keywords["before"]()
        return {}, (0.,)*4, dict(drift=(0., 0.), active=tuple(data))

    monkeypatch.setattr(reader, "evaluate", fake_evaluate)
    args = (data, questions, tok, pin, model)
    _, _, stats = pilot.run_bank(*args, before=lambda: calls.append(1), boundary_limit=0.)
    assert len(calls) == stats["forwards"] == 26
    projection.weight.quant_state.nested = False
    with pytest.raises(ValueError, match="double-quantized"):
        pilot.run_bank(*args, before=lambda: calls.append(1), boundary_limit=0.)
    assert len(calls) == 26
