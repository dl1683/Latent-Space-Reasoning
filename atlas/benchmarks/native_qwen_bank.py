"""Single-user Qwen3-VL text bank for the source_influence experiment.

Caller supplies an admitted eval-mode model.language_model, unpadded record
token lists in pinned pointer order and a per-forward resource callback.
Only for all-full-attention dynamic caches. Explicit rectangular masks
use absolute token offsets, including when the prefix is filled in blocks.
No model or data loading. Run one query at a time in an isolated process.
"""
import numpy as np
import torch

from atlas.benchmarks.native_source_influence import source_influence


def visibility(owners, start, end, *, separate=False):
    """Prefix causal attention, optionally restricted to the same record."""
    steps = torch.arange(end, device=owners.device)
    keep = steps[start:, None] >= steps[None, :]
    if separate:
        keep &= owners[start:end, None] == owners[None, :end]
    return keep[None, None]


class TextBank:
    @torch.inference_mode()
    def __init__(self, language, records, *, separate, limit, before, block=384):
        records = [list(row) for row in records]
        if (language.training or language.config._attn_implementation != "sdpa"
                or getattr(language.config, "sliding_window", None)
                or any(layer.self_attn.layer_type not in (None, "full_attention")
                       for layer in language.layers)
                or not records or not all(records) or block <= 0):
            raise ValueError("expected nonempty records and full attention in SDPA eval mode")
        self.language, self.limit, self.before = language, limit, before
        self.length = sum(map(len, records))
        if self.length >= limit or limit > language.config.max_position_embeddings:
            raise ValueError("context cap")
        device = language.embed_tokens.weight.device
        self.owners = torch.tensor([i for i, r in enumerate(records) for _ in r], device=device)
        ids = torch.tensor([[t for r in records for t in r]], device=device)
        cache = None
        for start in range(0, self.length, block):
            end = min(start + block, self.length)
            before()
            cache = language(input_ids=ids[:, start:end], use_cache=True, past_key_values=cache,
                             attention_mask=visibility(self.owners, start, end, separate=separate)).past_key_values
            if any(layer.keys.shape[2] != end for layer in cache.layers):
                raise RuntimeError("incomplete prefix")
        self.cache = cache
        self.nbytes = sum(t.nbytes for layer in cache.layers for t in (layer.keys, layer.values))

    @torch.inference_mode()
    def score(self, question):
        """Return source-indexed projected change, mean mass and numerical checks."""
        from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb

        start = self.length
        end = start + len(question)
        if not start < end <= self.limit:
            raise ValueError("empty query or context cap")
        ids = torch.tensor([question], device=self.owners.device)
        mask = visibility(self.owners, start, end)
        last = self.language.layers[-1].self_attn
        observed = {}

        def inputs(module, args, kwargs):
            cos, sin = kwargs["position_embeddings"]
            observed["rope"] = cos, sin
            if not torch.equal(mask, kwargs["attention_mask"]):
                raise RuntimeError("unexpected query mask")

        def query(module, args, result):
            observed["q"] = result.transpose(1, 2)

        def attention(module, args):
            observed["out"] = args[0][0, -1].float()

        self.before()
        hooks = [last.register_forward_pre_hook(inputs, with_kwargs=True),
                 last.q_norm.register_forward_hook(query),
                 last.o_proj.register_forward_pre_hook(attention)]
        try:
            self.language(input_ids=ids, attention_mask=mask, use_cache=True, past_key_values=self.cache)
            q = observed["q"]
            q = apply_rotary_pos_emb(q, q, *observed["rope"])[0][0, :, -1]
            layer = self.cache.layers[-1]
            keys, values = layer.keys[0], layer.values[0]
            if keys.shape[1] != end or not mask[0, 0, -1].all():
                raise RuntimeError("unexpected final visibility")
            groups = last.num_key_value_groups
            logits = torch.einsum("hgd,htd->hgt", q.float().reshape(len(keys), groups, -1),
                                  keys.float()).flatten(0, 1) * last.scaling
            owners = torch.nn.functional.pad(self.owners, (0, len(question)), value=-1)
            return measure(logits, values, owners, observed["out"], last.o_proj)
        finally:
            for hook in hooks:
                hook.remove()
            self.cache.crop(start)
            if any(layer.keys.shape[2] != start for layer in self.cache.layers):
                raise RuntimeError("query cache rollback failed")


def measure(logits, values, owners, actual, project):
    """Cross-check all removals against direct masked attention before projecting."""
    ref = source_influence(logits.cpu().numpy(), values.float().cpu().numpy(), owners.cpu().numpy())
    if not ref.valid.all() or not np.array_equal(ref.ids, np.arange(len(ref.ids))):
        raise RuntimeError("invalid source map")
    z, v = logits.double().cpu(), values.double().cpu()
    slots = owners.cpu()

    def attend(x):
        weights = x.softmax(-1).reshape(len(v), -1, len(slots))
        return torch.bmm(weights, v).flatten()

    full = attend(z)
    error = float((actual.cpu() - full).norm() / full.norm().clamp_min(1e-12))
    if not error < .02:
        raise RuntimeError(f"last attention mismatch {error}")
    direct = torch.stack([full - attend(z.masked_fill(slots == i, -torch.inf)) for i in ref.ids])
    delta = torch.from_numpy(ref.delta).flatten(1)
    torch.testing.assert_close(direct, delta, atol=1e-10, rtol=1e-8)
    if project.bias is not None:
        raise ValueError("expected bias-free output projection")
    scores = project(delta.to(values)).float().norm(dim=1).cpu().numpy()
    if not np.isfinite(scores).all():
        raise RuntimeError("invalid scores")
    return scores, ref.mass.mean(1), error, float((direct - delta).abs().max())
