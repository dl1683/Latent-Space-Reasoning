"""Round 3 identity-repair reader: one Layer-0 projector, no Layer-14 residual.

The round-2 bridge (normalize(0.5 c + 0.5 w) -> carrier + norm-2432 L14 residual) is
replaced by a single affine map from the CONCATENATED [centroid, witness] code to
Laya's input-embedding space. ModernBERT applies its embedding LayerNorm to
``inputs_embeds`` (modeling_modernbert.ModernBertEmbeddings.forward), so the soft token
enters the residual stream at native scale and no fitted tensor can dominate it.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import r2_contract as c
import reader

CODE_WIDTH = 2 * 768
TAU = 0.05            # frozen InfoNCE temperature
RIDGE = 0.1           # same relative ridge as the round-2 closed-form fits
MIN_INIT_ROWS = 4 * CODE_WIDTH
CANDIDATES = 32       # frozen top-1 identification set size (focal + 31 in-atlas regions)


class Projector(nn.Module):
    """Two FP32 tensors: weight (width x 1536) and a zero-initialised bias."""

    def __init__(self, width, device="cpu"):
        super().__init__()
        self.proj = nn.Linear(CODE_WIDTH, width, device=device)
        with torch.no_grad():
            self.proj.bias.zero_()

    def forward(self, codes):
        return self.proj(codes)

    def load_init(self, weight):
        weight = torch.as_tensor(np.asarray(weight, dtype=np.float32))
        if weight.shape != self.proj.weight.shape or not torch.isfinite(weight).all():
            raise ValueError("Invalid projector initialisation")
        with torch.no_grad():
            self.proj.weight.copy_(weight.to(self.proj.weight.device))
            self.proj.bias.zero_()
        return self


def codes(centroids, witnesses):
    """Ordered concatenation keeps centroid and witness roles distinct (the round-2 sum was symmetric)."""
    if centroids.shape != witnesses.shape or centroids.shape[-1] != 768:
        raise ValueError("One 768-d witness is required per region")
    return torch.cat((centroids, witnesses), dim=-1)


def ridge_init(x, y, ridge=RIDGE):
    """Intercept-free closed-form ridge (zero bias) from codes to mean input embeddings."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if x.shape[0] < MIN_INIT_ROWS or x.shape[1] != CODE_WIDTH or len(y) != len(x):
        raise ValueError(f"Projector init needs >= {MIN_INIT_ROWS} rows of width {CODE_WIDTH}")
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += ridge * gram.trace() / len(gram)
    matrix = np.linalg.solve(gram, x.T @ y)            # (1536, width)
    fitted = x @ matrix
    stats = dict(rows=len(x), r2=float(1 - ((y - fitted) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()),
                 output_rms=float(np.sqrt((fitted ** 2).mean())), target_rms=float(np.sqrt((y ** 2).mean())))
    return matrix.T.astype(np.float32), stats


def slot_states(encoder, frame, numeric, projector, *, independent, recompute=False):
    """Final-layer state at each region's scored slot, with no mid-layer correction."""
    prefix, suffix = frame
    soft = projector(numeric).to(prefix.dtype)

    def read(chunk):
        return c.encoder_read(encoder, prefix, chunk, suffix, independent=independent)

    def run(chunk):
        return checkpoint(read, chunk, use_reentrant=False) if recompute else read(chunk)

    if independent:
        return torch.cat([run(chunk) for chunk in soft.split(32)])
    order = reader.canonical_order(numeric)
    return run(soft[order])[order.argsort()]


def centered(x):
    return F.normalize(x - x.mean(0, keepdim=True), dim=-1)


def identity_logits(slots, targets):
    if slots.shape[0] != targets.shape[0] or slots.shape[0] < 2:
        raise ValueError("Identity needs one target per region and at least two regions")
    return centered(slots.float()) @ centered(targets.float()).T


def identity_loss(slots, targets, tau=TAU):
    """InfoNCE: each slot must pick its own witness's text state among in-atlas targets."""
    logits = identity_logits(slots, targets) / tau
    loss = F.cross_entropy(logits, torch.arange(len(logits), device=logits.device))
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite identity loss")
    return loss


@torch.no_grad()
def identification(slots, targets):
    logits = identity_logits(slots, targets)
    diag = logits.diagonal()
    others = logits.clone()
    others.fill_diagonal_(-math.inf)
    margin = diag - others.max(1).values
    return dict(top1=float((margin > 0).float().mean()), median_margin=float(margin.median()),
                regions=len(logits))


def candidate_regions(count, focal, key):
    """Frozen 32-region candidate set: the focal region plus 31 hash-ordered others."""
    others = sorted((r for r in range(count) if r != focal), key=lambda r: key(r))
    return [focal, *others[:CANDIDATES - 1]]


def top1_hit(slots_all, focal, cand, cand_targets):
    """Centered top-1 with a STRICT finite margin (codex R3-4, agy B3.4).

    The focal candidate must beat every other candidate; an exact tie (for example a
    constant projector) is a miss, matching identification() and the DEV metric.
    """
    if cand[0] != focal or len(set(cand)) != len(cand) or len(cand_targets) != len(cand):
        raise ValueError("Candidate roster must start with the focal region and be unique")
    s = F.normalize(slots_all[focal].float() - slots_all.float().mean(0), dim=-1)
    t = centered(cand_targets.float())
    sims = t @ s
    margin = float(sims[0] - sims[1:].max())
    if not math.isfinite(margin):
        raise FloatingPointError("Nonfinite top-1 margin")
    return margin > 0, margin


def expanded_text_frame(prefix, text, background, suffix):
    """Same frozen layout as wsp_round2.expanded_text_frame (copied to avoid its broken import surface)."""
    if len(text) == 0 or len(suffix) != 1:
        raise ValueError("Invalid text fidelity frame")
    end = len(prefix) + len(text)
    positions = torch.cat((torch.arange(end, device=prefix.device),
                           torch.full((len(background),), end, device=prefix.device),
                           torch.tensor([end + 1], device=prefix.device)))[None]
    return torch.cat((prefix, text, background, suffix))[None], positions, end


@torch.no_grad()
def in_frame_fidelity(encoder, tok, frame, projector, ct, wi, focal, body):
    """The round-2 frozen fidelity metric without the L14 residual.

    Target: mean final state of the witness text placed at the focal option (other
    regions as soft tokens). Wrong: the focal slot when its witness is replaced by the
    next region's witness (the frozen round-2 definition).
    """
    prefix, suffix = frame
    numeric = codes(ct, wi)
    soft = projector(numeric).to(prefix.dtype)
    ids = tok(body, add_special_tokens=False, truncation=True, max_length=254,
              return_tensors="pt")["input_ids"][0].to(prefix.device)
    if not len(ids):
        raise ValueError("Fidelity target is empty")
    text = encoder.get_input_embeddings()(ids)
    keep = torch.arange(len(ct), device=ct.device) != focal
    remaining = soft[keep][reader.canonical_order(numeric[keep])]
    mixed, position, end = expanded_text_frame(prefix, text, remaining, suffix)
    hidden = encoder(inputs_embeds=mixed, attention_mask=c.MASKS, position_ids=position).last_hidden_state
    target = hidden[0, len(prefix):end].float().mean(0)
    clean = slot_states(encoder, frame, numeric, projector, independent=False)
    swapped = wi.clone()
    swapped[focal] = wi[(focal + 1) % len(wi)]
    wrong = slot_states(encoder, frame, codes(ct, swapped), projector, independent=False)[focal]
    cos = F.cosine_similarity
    return clean, dict(scored_slot_cos=float(cos(clean[focal], target, dim=0)),
                       wrong_slot_cos=float(cos(wrong, target, dim=0)), text_tokens=len(ids))


@torch.no_grad()
def text_states(encoder, tok, texts, batch=64):
    """Standalone [CLS] text [SEP] mean final content state: the frozen identity target."""
    width = encoder.config.hidden_size
    out = np.empty((len(texts), width), dtype=np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    device = encoder.get_input_embeddings().weight.device
    for start in range(0, len(order), batch):
        idx = order[start:start + batch]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=256,
                  return_special_tokens_mask=True, return_tensors="pt").to(device)
        content = (enc.attention_mask & ~enc.special_tokens_mask.bool()).float()[..., None]
        if not bool(content.sum(1).min()):
            raise ValueError("Empty identity target")
        hidden = encoder(input_ids=enc.input_ids, attention_mask=enc.attention_mask).last_hidden_state
        out[idx] = ((hidden.float() * content).sum(1) / content.sum(1)).cpu().numpy()
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite identity target")
    return out


@torch.no_grad()
def lexical_means(encoder, tok, texts, batch=256):
    """Mean input-embedding row per text (pre-LayerNorm): the closed-form init target."""
    emb = encoder.get_input_embeddings()
    out = np.empty((len(texts), emb.weight.shape[1]), dtype=np.float32)
    for start in range(0, len(texts), batch):
        enc = tok(texts[start:start + batch], padding=True, truncation=True, max_length=256,
                  return_special_tokens_mask=True, return_tensors="pt").to(emb.weight.device)
        content = (enc.attention_mask & ~enc.special_tokens_mask.bool()).float()[..., None]
        out[start:start + batch] = ((emb(enc.input_ids).float() * content).sum(1)
                                    / content.sum(1).clamp_min(1)).cpu().numpy()
    return out


def finite(*values):
    return all(v is not None and math.isfinite(v) for v in values)


@torch.no_grad()
def canary(encoder, frame, projector, ct, wi, *, tolerance=1e-5):
    """Production-path masks/RoPE, scope isolation, permutation and witness binding on the FULL atlas."""
    prefix, _ = frame
    observed_masks, observed_positions = [], []
    hooks = [layer.attn.register_forward_pre_hook(
        lambda _m, _a, kw: observed_masks.append(kw["attention_mask"]), with_kwargs=True)
        for layer in encoder.layers]
    hooks.append(encoder.rotary_emb.register_forward_pre_hook(
        lambda _m, args: observed_positions.append(args[1].detach().clone())))
    try:
        joint = slot_states(encoder, frame, codes(ct, wi), projector, independent=False)
    finally:
        for hook in hooks:
            hook.remove()
    expect = torch.cat((torch.arange(len(prefix), device=ct.device),
                        torch.full((len(ct),), len(prefix), device=ct.device),
                        torch.tensor([len(prefix) + 1], device=ct.device)))[None]
    if (len(observed_masks) != len(encoder.layers) or not all(m is None for m in observed_masks)
            or not observed_positions or any(not torch.equal(p, expect) for p in observed_positions)
            or encoder.config._attn_implementation != "sdpa"):
        raise ValueError("Encoder attention/RoPE differs from the production contract")

    def read(a, b, independent=False):
        return slot_states(encoder, frame, codes(a, b), projector, independent=independent)

    changed = ct.clone()
    changed[0].neg_()
    independent = read(ct, wi, True)
    perm = torch.arange(len(ct), device=ct.device).roll(1)
    stats = dict(
        remote_max=float((read(changed, wi) - joint)[1:].abs().max()),
        independent_remote_max=float((read(changed, wi, True) - independent)[1:].abs().max()),
        perm_max=float((read(ct[perm], wi[perm]) - joint[perm]).abs().max()),
        witness_derangement_max=float((read(ct, wi[perm]) - joint).abs().max()),
        regions=len(ct), layers_observed=len(observed_masks), rope_calls=len(observed_positions))
    if (not bool(torch.isfinite(joint).all()) or not bool(torch.isfinite(independent).all())
            or not finite(stats["remote_max"], stats["independent_remote_max"], stats["perm_max"],
                          stats["witness_derangement_max"])
            or stats["remote_max"] <= tolerance or stats["independent_remote_max"] != 0
            or stats["perm_max"] > tolerance or stats["witness_derangement_max"] <= tolerance):
        raise ValueError(f"Reader visibility or binding canary failed: {stats}")
    return stats


def load_laya_fp32():
    """Laya loaded DIRECTLY from its FP16 safetensors into FP32 (no BF16 rounding), for the
    precision qualification only (codex R3-6, agy B3.5). reader.py is round-2 frozen."""
    from safetensors import safe_open
    from transformers import ModernBertConfig, ModernBertModel

    config = ModernBertConfig.from_pretrained(reader.LAYA / "encoder", local_files_only=True,
                                              attn_implementation="sdpa")
    encoder = ModernBertModel(config)
    with safe_open(reader.LAYA / "model.safetensors", framework="pt", device="cpu") as weights:
        state = {k.removeprefix("encoder."): weights.get_tensor(k).float()
                 for k in weights.keys() if k.startswith("encoder.")}
        encoder.load_state_dict(state, strict=True, assign=True)
    return encoder.eval().to(device="cuda", dtype=torch.float32).requires_grad_(False)


def exposure(question_tokens, regions, independent):
    """Sequence positions per update; the queue target is the sum over the frozen schedule."""
    length = question_tokens + 1
    return regions + (regions * length if independent else length)
