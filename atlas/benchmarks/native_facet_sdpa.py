"""Inspect the four matched Qwen3-VL-Embedding-8B facet forwards without extra model calls.

Use an exclusively owned eager text donor in eval mode with SDPA. The audit
retains one extra boolean L x L mask during each forward. Account for this
in the admission budget. No model loading or automatic resource admission.
The mode synchronizes mask comparisons and error measurements on each
layer. Time audited passes separately from any serving latency claims.
"""
import math

import torch
from torch.overrides import TorchFunctionMode

from atlas.benchmarks.native_facet_capture import capture


class _Audit(TorchFunctionMode):
    """Check actual eager SDPA inputs and recompute sampled rows per layer."""

    def __init__(self, mask, boundary, tolerance, *, content=None):
        super().__init__()
        self.mask = mask.clone()
        self.probes = (boundary,) if content in (None, boundary) else (boundary, content)
        self.tolerance = tolerance
        self.errors = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not torch.nn.functional.scaled_dot_product_attention:
            return func(*args, **kwargs)
        if len(args) != 3:
            raise RuntimeError("expected the Transformers SDPA calling convention")
        q, k, v = args
        supplied = kwargs.get("attn_mask")
        shape = (1, 32, self.mask.shape[-1], 128)
        if (supplied is None or supplied.dtype != torch.bool or not torch.equal(supplied, self.mask)
                or kwargs.get("dropout_p", 0) or kwargs.get("is_causal", False)
                or any(t.shape != shape for t in (q, k, v))):
            raise RuntimeError("unexpected Qwen 8B SDPA mask, geometry or dropout")
        output = func(*args, **kwargs)
        # Record two starts with framing. Also check its first content token.
        scale = kwargs.get("scale")
        scale = 128 ** -.5 if scale is None else scale
        errors = []
        for i in self.probes:
            # One head, float32. No L x L score matrix or extra forward.
            logits = (k[0, 0, :i+1].float() @ q[0, 0, i].float()) * scale
            logits.masked_fill_(~self.mask[0, 0, i, :i+1], -torch.inf)
            expected = logits.softmax(dim=0) @ v[0, 0, :i+1].float()
            actual = output[0, 0, i].float()
            errors.append((actual - expected).norm() / expected.norm().clamp_min(1e-6))
        error = torch.stack(errors).max().item()
        if not math.isfinite(error) or error > self.tolerance:
            raise RuntimeError("SDPA boundary disagrees with masked reference")
        self.errors.append(error)
        return output


def checked_capture(language, records, content_positions, *, before, max_tokens,
                    tolerance, storage_dtype=torch.float32):
    """Return TokenViews and per-forward error maxima. No cache or extra passes.

    Caller supplies the admitted model.language_model, input guard and a
    predeclared relative L2 tolerance for its numeric backend. A passing
    sample cannot guarantee correctness for all heads or tokens. Run outside
    autocast to keep reference calculations in float32.
    """
    config = language.config
    if (language.training or config._attn_implementation != "sdpa"
            or (config.hidden_size, config.num_attention_heads, config.num_key_value_heads,
                config.head_dim, config.num_hidden_layers) != (4096, 32, 8, 128, 36)
            or len(language.layers) != 36 or getattr(config, "sliding_window", None)
            or max_tokens > config.max_position_embeddings):
        raise ValueError("expected full-attention Qwen3-VL-Embedding-8B text donor")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("expected finite nonnegative tolerance")
    records = tuple(tuple(row) for row in records)
    content_positions = tuple(tuple(row) for row in content_positions)
    maxima = []

    def forward(*, input_ids, attention_mask):
        if torch.is_autocast_enabled(input_ids.device.type):
            raise RuntimeError("disable autocast for the reference calculation")
        reverse = len(maxima) >= 2
        boundary = len(records[-1 if reverse else 0])
        content = boundary + content_positions[-2 if reverse else 1][0]
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        audit = _Audit(attention_mask, boundary, tolerance, content=content)
        with audit:
            result = language(input_ids=input_ids, position_ids=positions,
                              attention_mask=attention_mask, use_cache=False, return_dict=True)
        if len(audit.errors) != 36 or getattr(result, "past_key_values", None) is not None:
            raise RuntimeError("expected exactly 36 observed SDPA calls and no cache")
        maxima.append(max(audit.errors))
        return result.last_hidden_state

    views = capture(records, content_positions, forward, before=before, max_tokens=max_tokens,
                    device=language.embed_tokens.weight.device, storage_dtype=storage_dtype)
    return views, tuple(maxima)
