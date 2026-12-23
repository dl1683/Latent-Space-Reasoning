"""Packed-INT8 Pre-RoPE native KV reader and content-addressed bank custody.

Reader (`NativeKvReader`, Qwen3 backbones):
  - Backbone-only (`model.model`) encodes under `torch.inference_mode()`; `lm_head` only on
    scored rows. Each unit is encoded ONCE into packed INT8 K/V (+ fp16 scales), with exact
    FP32 inverse RoPE before quantization and FP32 forward RoPE at composed positions.
  - Optional bf16 hidden-state capture at early layers (`PackedUnitKV.hidden`) enables
    latent-only CacheBlend-lite refresh (`compose_bank_refreshed`): no raw tokens are stored.
  - Checkpoint-only units (`encode_unit(checkpoint_l0=l0)`) early-stop the encode at decoder
    layer l0 and persist only layers [0, l0) K/V + bf16 `hidden[l0]`; `compose_bank_from_checkpoint`
    recomputes layers l0..L-1 at compose time (global joint attention or block-local isolation).
  - Launch gates: `verify_cache_parity` (cached vs full prefill), `verify_refresh_parity`
    (r=0 exact identity, r=1/l0=0 joint-prefill parity), and `verify_checkpoint_parity`.
  - Attention runs through `atlas_masked_sdpa`: stock SDPA passthrough unless `kv_mask()` is
    active, which hides chosen memory slots per (layer, kv_head) with the sink always visible.
  - `emit_hop_clue`: one-line latent hop-2 clue from a composed bank (Qwen3 no-think chat format,
    single prefill + greedy decode); an empty bank is the query-only baseline on the same path.

Custody (`KvBankStore`):
  - Model fingerprint binds every artifact to (config.json, tokenizer.json, sink IDs, codec).
  - Objects are deterministic NPZ blobs named by their sha256, verified BEFORE parsing; shapes
    and dtypes are validated on CPU before any device transfer.
  - Content-addressed immutable manifests (one per generation) bind
    (epoch_id, data_version, unit_id -> source_id, source_sha256, npz_file, npz_sha256);
    `HEAD` is the only mutable pointer and is replaced atomically.
  - In-process reads linearize through `atlas.custody.Publication`.
  - An append-only `source_sha256` revocation ledger is checked before and after every
    multi-unit load, so held pins, HEAD rollbacks, and restarts cannot resurrect revoked data.
  - Single writer process; GC keeps HEAD, every manifest still held by a live pin, and
    staged-but-unpublished objects. `KvBankStore.open_existing` reopens a bank from its HEAD
    fingerprint alone, so maintenance can revoke Tier-1 units without loading model weights.
"""
from __future__ import annotations

import contextlib
import contextvars
from dataclasses import asdict, dataclass, field
from functools import cached_property
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar
import weakref
import zipfile

import numpy as np

from atlas.custody import Pin, Publication, Read
from atlas.snapshot import _save_lock as _dir_writer_lock

SINK_PREFIX = "Retrieved latent memory:\n"
CODEC = "packed-int8-prerope-kv-v2"
MANIFEST_FORMAT = "atlas-kv-bank-manifest-v1"
HEAD_FORMAT = "atlas-kv-bank-head-v1"

# Validated Qwen3 no-think chat format (see benchmarks/wsp_retrieval_head_pilot.py launch gates):
# sink + "- unit\n"... + hop_clue_suffix(query) == apply_chat_template(..., enable_thinking=False).
CHAT_SINK_PREFIX = "<|im_start|>user\n"
CHAT_QUERY_TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
HOP_CLUE_INSTRUCTION = (
    "Reply with ONE short line naming the specific missing symbol, file, entity, or bridge term "
    "needed to answer the question from memory."
)
_CHAT_CONTROL_RE = re.compile(r"<\|im_(?:start|end)\|>|</?think>")


def serialize_exact_prefix_units(texts: Sequence[str]) -> str:
    r"""The canonical full-corpus body for strict exact-prefix banks (the sink is prepended separately).

    Each unit is framed as `<doc bytes=N>\n{text}\n</doc>\n`, where N is the UTF-8 byte length of `text`.
    Injective: the frame is length-delimited, so a left-to-right parser over the UTF-8 bytes reads the fixed
    opener `<doc bytes=`, the decimal N up to `>` (digits never contain `>`), `\n`, exactly N bytes of text,
    then the fixed closer `\n</doc>\n`, and recovers the unit sequence uniquely whatever the texts contain
    (newlines, `- ` bullets, `</doc>`). Distinct unit sequences therefore give distinct strings, and distinct
    token IDs under any lossless tokenizer (byte-level BPE: decode(encode(s)) == s). The old `- {text}\n`
    bullet stream was not injective (`["a\n- b"]` and `["a", "b"]` serialized identically).
    Every benchmark text comparator for these banks must rebuild its stream with this function.
    """
    parts: list[str] = []
    for text in texts:
        if not isinstance(text, str):
            raise TypeError("strict exact-prefix units must all be strings")
        try:
            n_bytes = len(text.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise ValueError("strict exact-prefix units must be valid UTF-8 text") from exc
        parts.append(f"<doc bytes={n_bytes}>\n{text}\n</doc>\n")
    return "".join(parts)


def _lossless_decode_kwargs(decode: Callable[..., Any]) -> dict[str, bool]:
    """Keyword arguments that make `decode` return the raw token text: special tokens kept and no
    display clean-up, each passed only when the signature accepts it (by name or **kwargs)."""
    try:
        params = inspect.signature(decode).parameters
    except (TypeError, ValueError):
        return {}
    var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    return {name: False for name in ("skip_special_tokens", "clean_up_tokenization_spaces")
            if var_kw or name in params}


R = TypeVar("R")
T = TypeVar("T")


def hop_clue_suffix(query: str) -> str:
    """Query suffix for `NativeKvReader.emit_hop_clue` (chat control tokens stripped from query)."""
    q = _CHAT_CONTROL_RE.sub(" ", query).strip()
    return f"Question: {q}\n{HOP_CLUE_INSTRUCTION}{CHAT_QUERY_TAIL}"


# --------------------------------------------------------------------------- tensor helpers


def _rotate_half(x: Any) -> Any:
    import torch

    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope_k_fp32(k: Any, cos: Any, sin: Any, *, inverse: bool = False) -> Any:
    """Exact RoPE rotation (or orthogonal inverse) in FP32 to avoid BF16 trig drift."""
    kf = k.float()
    c = cos.float().unsqueeze(1)
    s = sin.float().unsqueeze(1)
    if inverse:
        out = (kf * c) - (_rotate_half(kf) * s)
    else:
        out = (kf * c) + (_rotate_half(kf) * s)
    return out.to(k.dtype)


def _extract_cache_layer_kv(pkv: Any, layer_idx: int) -> tuple[Any, Any]:
    if hasattr(pkv, "layers"):
        return pkv.layers[layer_idx].keys, pkv.layers[layer_idx].values
    if hasattr(pkv, "key_cache"):
        return pkv.key_cache[layer_idx], pkv.value_cache[layer_idx]
    return pkv[layer_idx]


def _pack_int8(x: Any) -> tuple[Any, Any]:
    """Pack tensor [L, H, T, D] into real INT8 payload + FP16 per-head-token scale.

    Floors the scale directly at 1e-4 (above FP16 normal min 6.1e-5) before casting to
    float16 so near-zero rows can never underflow scale to 0.0 and produce NaNs.
    """
    import torch

    xf = x.float()
    scale_f = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-4)
    scale = scale_f.to(torch.float16)
    q = torch.clamp(torch.round(xf / scale.float()), -127, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def _unpack_int8(q: Any, scale: Any, dtype: Any) -> Any:
    return (q.float() * scale.float()).to(dtype)


def _copy_exact(src: Any, dst: Any) -> None:
    """Copy only between identical shapes; never allow implicit singleton broadcasting."""
    if src.shape != dst.shape:
        raise ValueError(f"copy shape mismatch: source {tuple(src.shape)} != destination {tuple(dst.shape)}")
    dst.copy_(src)


def value_norm_salience(v_stack: Any) -> Any:
    """Default slot salience: mean V-norm over the middle third of layers. v_stack [L, H, T, D].

    Shallow stacks with an empty middle third (e.g. a 1-layer checkpoint slice) use all layers.
    """
    n_layers = int(v_stack.shape[0])
    mid_s, mid_e = n_layers // 3, (2 * n_layers) // 3
    if mid_e <= mid_s:
        mid_s, mid_e = 0, n_layers
    return v_stack[mid_s:mid_e].float().norm(dim=-1).mean(dim=(0, 1)).contiguous()


def compact_kv_bank(
    bank: tuple[Any, Any, int], scores: Any, *, sink_len: int, keep_corpus_slots: int, recent_len: int = 0
) -> tuple[tuple[Any, Any, int], int]:
    """Physically gather the sink + top-`keep_corpus_slots` corpus slots per (layer, kv_head).

    `recent_len` (default 0) reserves the last min(recent_len, m) of the m kept corpus slots for the
    most recent tokens; the remaining m - rec are the top-scored slots strictly between sink and recent.

    `scores`: [mem_len] (shared by all heads) or [L, H_kv, mem_len]. Kept slots stay in ascending
    (causal) order and keep their post-RoPE keys, so readers must continue at RoPE position
    `orig_len` (`generate_from_bank(..., position_offset=orig_len)`). Returns
    ((k_c, v_c, sink_len + m), orig_len) with fresh contiguous [L, H_kv, sink_len + m, D] tensors.
    """
    import torch

    k, v, mem_len = bank
    n_l, n_h, mem_len = (int(x) for x in k.shape[:3])
    if int(bank[2]) != mem_len or tuple(v.shape) != tuple(k.shape):
        raise ValueError("bank length/shape mismatch")
    sink_len = int(sink_len)
    if not 0 <= sink_len <= mem_len:
        raise ValueError("sink_len must be in [0, mem_len]")
    sc = torch.as_tensor(scores)
    if sc.ndim == 1:
        sc = sc.view(1, 1, -1).expand(n_l, n_h, -1)
    if tuple(sc.shape) != (n_l, n_h, mem_len):
        raise ValueError(f"scores shape {tuple(sc.shape)} != {(n_l, n_h, mem_len)}")
    if int(recent_len) < 0:
        raise ValueError("recent_len must be >= 0")
    m = min(max(int(keep_corpus_slots), 0), max(mem_len - sink_len, 0))
    rec = min(int(recent_len), m)
    mid_keep, mid_end = m - rec, mem_len - rec
    sink_idx = torch.arange(sink_len, dtype=torch.long).view(1, 1, -1).expand(n_l, n_h, -1)
    top = torch.topk(sc[..., sink_len:mid_end].float().cpu(), k=mid_keep, dim=-1).indices.sort(dim=-1).values + sink_len
    rec_idx = torch.arange(mid_end, mem_len, dtype=torch.long).view(1, 1, -1).expand(n_l, n_h, -1)
    idx = torch.cat([sink_idx, top, rec_idx], dim=-1).to(k.device)  # [L, H_kv, sink_len + m], ascending
    gidx = idx.unsqueeze(-1).expand(-1, -1, -1, int(k.shape[3]))
    k_c = torch.gather(k, 2, gidx).contiguous()
    v_c = torch.gather(v, 2, gidx).contiguous()
    return (k_c, v_c, sink_len + m), mem_len


def compact_kv_bank_ragged_int8(
    bank: tuple[Any, Any, int], scores: Any, *, sink_len: int, mean_keep_slots: int
) -> dict[str, Any]:
    """Global per-(layer, head) budget: the sink of every head + the top `L * H_kv * mean_keep_slots`
    corpus slots over ALL (layer, kv_head, slot), packed unpadded to INT8 on CPU.

    Same slot count (hence same INT8 payload bytes) as `compact_kv_bank(keep_corpus_slots=
    mean_keep_slots)`, but heads whose scores dominate keep more slots and the rest keep fewer.
    Rows are flat `[total_slots, D]` in (layer, head, ascending slot) order; `lengths[l, h]` is the
    kept count of that head including the sink. Read back with `unpack_ragged_kv_bank`.
    """
    import torch

    k, v, mem_len = bank
    n_l, n_h, mem_len = (int(x) for x in k.shape[:3])
    if int(bank[2]) != mem_len or tuple(v.shape) != tuple(k.shape):
        raise ValueError("bank length/shape mismatch")
    sink_len = int(sink_len)
    if not 0 <= sink_len <= mem_len:
        raise ValueError("sink_len must be in [0, mem_len]")
    sc = torch.as_tensor(scores)
    if sc.ndim == 1:
        sc = sc.view(1, 1, -1).expand(n_l, n_h, -1)
    if tuple(sc.shape) != (n_l, n_h, mem_len):
        raise ValueError(f"scores shape {tuple(sc.shape)} != {(n_l, n_h, mem_len)}")
    if not bool(torch.isfinite(sc[..., sink_len:]).all()):
        raise ValueError("non-finite corpus slot scores")
    body_len = max(mem_len - sink_len, 0)
    total_budget = min(n_l * n_h * max(int(mean_keep_slots), 0), n_l * n_h * body_len)
    keep = torch.zeros((n_l, n_h, mem_len), dtype=torch.bool)
    keep[:, :, :sink_len] = True
    if total_budget > 0:
        body_sc = sc[..., sink_len:].cpu()
        if body_sc.dtype != torch.float64:
            body_sc = body_sc.float()
        top = torch.topk(body_sc.reshape(-1), k=total_budget).indices
        body = torch.zeros(n_l * n_h * body_len, dtype=torch.bool)
        body[top] = True
        keep[:, :, sink_len:] = body.view(n_l, n_h, body_len)
    keep_dev = keep.to(k.device)
    k_flat, v_flat = k[keep_dev].cpu(), v[keep_dev].cpu()  # [total_slots, D], (l, h, slot) row-major
    del keep_dev
    k_q, k_s = _pack_int8(k_flat.view(1, 1, *k_flat.shape))
    v_q, v_s = _pack_int8(v_flat.view(1, 1, *v_flat.shape))
    return {"k_q": k_q[0, 0], "k_s": k_s[0, 0], "v_q": v_q[0, 0], "v_s": v_s[0, 0],
            "lengths": keep.sum(dim=-1).to(torch.int32), "n_layers": n_l, "n_kv_heads": n_h,
            "head_dim": int(k.shape[3]), "orig_len": mem_len, "sink_len": sink_len, "dtype": k.dtype}


def _check_ragged_payload(packed: Mapping[str, Any], *, n_l: int, n_h: int, d: int, max_len: int,
                          min_len: int = 0) -> Any:
    """CPU schema gate for a flat ragged K/V payload (before any device transfer); returns lengths (long).

    INT8 codec: k_q/v_q int8 [total, d] + finite, strictly positive FP16 k_s/v_s [total, 1]. Raw codec
    (k_s = v_s = None): k_q/v_q finite floating [total, d] of `packed["dtype"]`. Every tensor must be on
    CPU, the geometry positive and `dtype` one of fp16 / bf16 / fp32.
    """
    import torch

    if min(int(n_l), int(n_h), int(d)) < 1:
        raise ValueError(f"ragged geometry must be positive, got {(n_l, n_h, d)}")
    if packed["dtype"] not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError(f"ragged dtype must be float16/bfloat16/float32, got {packed['dtype']}")
    tensors = [packed[n] for n in ("lengths", "k_q", "v_q", "k_s", "v_s") if torch.is_tensor(packed.get(n))]
    if any(t.device.type != "cpu" for t in tensors):
        raise ValueError("ragged payload tensors must be on CPU before transfer")
    lengths = packed["lengths"]
    if not torch.is_tensor(lengths) or lengths.dtype not in (torch.int32, torch.int64) or tuple(lengths.shape) != (n_l, n_h):
        raise ValueError(f"ragged lengths must be an integer [{n_l}, {n_h}] tensor")
    lengths = lengths.to(device="cpu", dtype=torch.long)
    if lengths.numel() > 0 and int(lengths.min()) < int(min_len):
        raise ValueError(f"ragged head length below sink_len={int(min_len)}")
    if lengths.numel() > 0 and int(lengths.max()) > int(max_len):
        raise ValueError(f"ragged head length {int(lengths.max())} exceeds orig_len={int(max_len)}")
    total = int(lengths.sum())
    k_q, v_q, k_s, v_s = (packed[n] for n in ("k_q", "v_q", "k_s", "v_s"))
    if not (torch.is_tensor(k_q) and torch.is_tensor(v_q)):
        raise ValueError("ragged payload k_q/v_q must be tensors")
    if tuple(k_q.shape) != (total, d) or tuple(v_q.shape) != (total, d):
        raise ValueError("ragged lengths do not match the packed payload")
    if k_s is None and v_s is None:
        if k_q.dtype != packed["dtype"] or v_q.dtype != packed["dtype"] or not k_q.is_floating_point():
            raise ValueError(f"raw ragged payload must be {packed['dtype']}, got {k_q.dtype}/{v_q.dtype}")
        if not bool(torch.isfinite(k_q).all() and torch.isfinite(v_q).all()):
            raise ValueError("raw ragged payload contains non-finite values")
        return lengths
    if not (torch.is_tensor(k_s) and torch.is_tensor(v_s)):
        raise ValueError("ragged payload needs both INT8 scales or neither")
    if k_q.dtype != torch.int8 or v_q.dtype != torch.int8:
        raise ValueError(f"ragged payload must be int8, got {k_q.dtype}/{v_q.dtype}")
    if tuple(k_s.shape) != (total, 1) or tuple(v_s.shape) != (total, 1):
        raise ValueError("ragged INT8 scales do not match the packed payload")
    if k_s.dtype != torch.float16 or v_s.dtype != torch.float16:
        raise ValueError(f"ragged INT8 scales must be float16, got {k_s.dtype}/{v_s.dtype}")
    for s in (k_s, v_s):
        if not bool(torch.isfinite(s).all() and (s > 0).all()):
            raise ValueError("ragged INT8 scales must be finite and > 0")
    return lengths


def _dequant_rows(q: Any, scale: Any | None, dtype: Any, device: Any) -> Any:
    """Raw rows (scale None) or INT8 rows moved to `device`, then decoded there to `dtype`."""
    q = q.to(device)
    return q.to(dtype) if scale is None else _unpack_int8(q, scale.to(device), dtype)


def _am_merge_layer(
    k_pre: Any,
    v_body: Any,
    keep: Any,
    sim_thresh: float,
    unit_ids: Any,
    *,
    m_max: int | None = None,
    all_kept: bool | None = None,
) -> tuple[Any, Any]:
    """Closed-form attention matching for one layer, vectorized over heads on k_pre.device.

    k_pre [H, B, D] fp32 Pre-RoPE keys, v_body [H, B, D] fp32 values, keep [H, B] bool (pass on-device
    `keep` and `unit_ids` plus precomputed CPU `m_max`/`all_kept` from callers to avoid any per-layer
    H2D copy or device sync). Each evicted slot e joins the kept slot j* = argmax cos(k_e, k_j) of its
    own head with weight w_e = max(sim, 0) * (sim >= sim_thresh); then mass_j = 1 + sum w_e,
    v_j <- (v_j + sum w_e v_e) / mass_j. `unit_ids` [B] restricts j* to kept slots of the SAME unit
    (an evicted slot whose unit kept nothing on that head is dropped), so values never cross units.
    Returns (v_merged [H, B, D] fp32, beta = log(mass) [H, B] fp32; 0 on evicted slots).
    """
    import torch
    import torch.nn.functional as F

    n_h, n_b, d = (int(x) for x in k_pre.shape)
    dev = k_pre.device
    if m_max is None or all_kept is None:
        keep_cpu = keep.cpu()
        m_max = int(keep_cpu.sum(dim=-1).max()) if n_h else 0
        all_kept = bool(keep_cpu.all())
    if m_max == 0 or all_kept:
        return v_body, torch.zeros((n_h, n_b), dtype=torch.float32, device=v_body.device)
    keep_dev = keep if keep.device == dev else keep.to(dev)
    uid = (
        unit_ids
        if (torch.is_tensor(unit_ids) and unit_ids.device == dev and unit_ids.dtype == torch.long)
        else torch.as_tensor(unit_ids, dtype=torch.long, device=dev)
    )
    if tuple(uid.shape) != (n_b,):
        raise ValueError(f"unit_ids must be [{n_b}]")
    kept_idx = torch.sort((~keep_dev).to(torch.int8), dim=-1, stable=True).indices[:, :m_max]  # kept first, ascending
    col_ok = (torch.arange(m_max, device=dev).view(1, -1) < keep_dev.sum(dim=-1, keepdim=True)).unsqueeze(1)  # [H, 1, M]
    uid = uid.view(1, -1).expand(n_h, -1)
    col_ok = col_ok & (uid.unsqueeze(-1) == torch.gather(uid, 1, kept_idx).unsqueeze(1))  # [H, B, M] same unit only
    kn = F.normalize(k_pre, dim=-1)
    sim = kn @ torch.gather(kn, 1, kept_idx.unsqueeze(-1).expand(-1, -1, d)).transpose(-1, -2)  # [H, B, M]
    best, j = sim.masked_fill(~col_ok, float("-inf")).max(dim=-1)  # [H, B]
    w = torch.where(~keep_dev & (best >= float(sim_thresh)), best.clamp(min=0.0), torch.zeros_like(best))
    dest = torch.gather(kept_idx, 1, j)  # [H, B] body slot of each row's best kept match
    mass = torch.ones_like(w).scatter_add_(1, dest, w)
    v_acc = v_body.clone().scatter_add_(1, dest.unsqueeze(-1).expand(-1, -1, d), w.unsqueeze(-1) * v_body)
    beta = torch.where(keep_dev, mass.log(), torch.zeros_like(mass))
    return v_acc / mass.unsqueeze(-1), beta


def unpack_ragged_kv_bank(packed: dict[str, Any], device: Any) -> tuple[tuple[Any, Any, int], Any, int]:
    """Move only the unpadded INT8 payload to `device`, dequantize there, right-pad every head to
    `pad_len = max(lengths)`. Returns ((k_pad, v_pad, pad_len), vis_mask [L, H_kv, pad_len], orig_len);
    answer under `reader.kv_mask(vis_mask)` with `position_offset=orig_len`. Padded slots are zeros
    and masked; correctness relies on a non-empty sink (kv_mask forces sink columns visible)."""
    import torch

    n_l, n_h, d = int(packed["n_layers"]), int(packed["n_kv_heads"]), int(packed["head_dim"])
    sink_len = int(packed.get("sink_len", 0))
    if sink_len < 0:
        raise ValueError(f"negative sink_len={sink_len}")
    if packed.get("k_s") is None or packed.get("v_s") is None:
        raise ValueError("ragged KV bank must carry INT8 scales")
    lengths_cpu = _check_ragged_payload(packed, n_l=n_l, n_h=n_h, d=d, min_len=sink_len,
                                        max_len=int(packed["orig_len"]))
    lengths = lengths_cpu.to(device=device)
    pad_len = int(lengths_cpu.max()) if lengths_cpu.numel() > 0 else 0
    vis = torch.arange(pad_len, device=device).view(1, 1, -1) < lengths.unsqueeze(-1)
    k_pad = torch.zeros((n_l, n_h, pad_len, d), dtype=packed["dtype"], device=device)
    v_pad = torch.zeros_like(k_pad)
    k_pad[vis] = _unpack_int8(packed["k_q"].to(device), packed["k_s"].to(device), packed["dtype"])
    v_pad[vis] = _unpack_int8(packed["v_q"].to(device), packed["v_s"].to(device), packed["dtype"])
    return (k_pad.contiguous(), v_pad.contiguous(), pad_len), vis, int(packed["orig_len"])


# --------------------------------------------------------------------------- masked-KV attention

MASKED_SDPA = "atlas_masked_sdpa"


@dataclass(frozen=True)
class _KvMaskState:
    owner: Any  # the masked model's config object (identity-checked per call)
    visible: Any  # [n_layers, n_q_heads, mem_len] bool, sink columns forced True
    bias: Any = None  # optional [n_layers, n_q_heads, mem_len] fp32 additive log-mass (0 on sink / hidden slots)


_KV_MASK: contextvars.ContextVar[_KvMaskState | None] = contextvars.ContextVar("atlas_kv_mask", default=None)


@dataclass
class _KvAttnScoreState:
    owner: Any  # the recorded model's config object (identity-checked per call)
    mem_len: int  # record max attention onto memory slots [0, mem_len)
    max_attn: list[Any]  # per layer: [H_kv, mem_len] fp32 running max (None until touched)
    q_block: int = 64
    q_weights: Any = None  # [cur_chunk_len] fp32 per-query weights, set by the caller before each forward
    max_wattn: list[Any] | None = None  # per layer: [H_kv, mem_len] running max of q_weights * attention
    respect_kv_mask: bool = False  # True: record under an active kv_mask/kv_bias (else that is an error)


_KV_ATTN_SCORE: contextvars.ContextVar[_KvAttnScoreState | None] = contextvars.ContextVar(
    "atlas_kv_attn_score", default=None
)


def _record_kv_attention(
    state: _KvAttnScoreState, module: Any, query: Any, key: Any, attention_mask: Any, scaling: float | None,
    *, kv_applied: bool = False,
) -> None:
    """Exact fp32 softmax (bounded query blocks, grouped bmm: K is never copied across the GQA group);
    running max over queries and the group. Honors `attention_mask` (bool or additive float, broadcast
    over heads or per query head); with no mask, the bottom-right causal mask is applied.

    With `state.respect_kv_mask`, an active `kv_mask`/`kv_bias` is applied exactly as the attention sees
    it; otherwise it is an error. `kv_applied=True`: `attention_mask` is the masked SDPA's own effective
    mask (kv_bias + hidden -inf already folded in, in the query dtype), shared verbatim with SDPA."""
    import torch

    if module.config is not state.owner:
        raise RuntimeError("record_kv_attention is active for a different model")
    mask_state = _KV_MASK.get()
    if mask_state is not None and not state.respect_kv_mask:
        raise RuntimeError("record_kv_attention cannot run while kv_mask is active")
    if int(key.shape[2]) < state.mem_len:
        return
    weighted = state.q_weights is not None and state.max_wattn is not None
    if weighted and tuple(state.q_weights.shape) != (int(query.shape[2]),):
        raise RuntimeError(f"record_kv_attention: q_weights shape {tuple(state.q_weights.shape)} != ({int(query.shape[2])},)")
    with torch.no_grad():
        h_q, t_q, head_d = int(query.shape[1]), int(query.shape[2]), int(query.shape[3])
        h_kv, t_k = int(key.shape[1]), int(key.shape[2])
        n_rep = h_q // h_kv
        scale = float(scaling) if scaling is not None else head_d ** -0.5
        if attention_mask is not None and (attention_mask.dim() != 4 or int(attention_mask.shape[1]) not in (1, h_q)):
            raise RuntimeError(f"record_kv_attention: unsupported attention_mask shape {tuple(attention_mask.shape)}")
        mem_add, m_len = None, 0
        if mask_state is not None and not kv_applied:
            if mask_state.owner is not module.config:
                raise RuntimeError("kv_mask is active for a different model")
            if mask_state.bias is not None:
                raise RuntimeError("a biased kv_mask must be recorded with the masked SDPA's effective mask")
            vis_l = mask_state.visible[module.layer_idx]  # [H_q, m_len], GQA-repeated
            m_len = int(vis_l.shape[1])
            if m_len > t_k or int(vis_l.shape[0]) != h_q:
                raise RuntimeError(f"kv_mask covers {m_len} memory keys x {int(vis_l.shape[0])} heads; got {t_k} x {h_q}")
            mem_add = torch.zeros((h_q, m_len), dtype=torch.float32, device=query.device).masked_fill(~vis_l, float("-inf"))
            mem_add = mem_add.view(h_kv, n_rep, 1, m_len)
        k_t = key[0].float().transpose(-1, -2)  # [H_kv, D, T_k]
        cols = torch.arange(t_k, device=query.device)
        for s in range(0, t_q, state.q_block):
            e = min(s + state.q_block, t_q)
            q_flat = query[0, :, s:e, :].float().reshape(h_kv, n_rep * (e - s), head_d)
            logits = (torch.bmm(q_flat, k_t) * scale).view(h_kv, n_rep, e - s, t_k)
            if attention_mask is None:
                rows = torch.arange(s, e, device=query.device)
                allowed = cols.view(1, -1) <= (t_k - t_q) + rows.view(-1, 1)  # bottom-right causal
                logits = logits.masked_fill(~allowed, float("-inf"))
                del rows, allowed
            else:
                m_tile = attention_mask[0]
                m_tile = (m_tile if int(m_tile.shape[1]) == 1 else m_tile[:, s:e])[..., :t_k]
                m_tile = m_tile.reshape(h_kv, n_rep, *m_tile.shape[1:]) if int(m_tile.shape[0]) == h_q > 1                     else m_tile.unsqueeze(0)  # [H_kv, n_rep, Bq|1, T_k] or [1, 1, Bq|1, T_k]
                if m_tile.dtype == torch.bool:
                    logits = logits.masked_fill(~m_tile, float("-inf"))
                else:  # additive float mask
                    logits = logits + m_tile.float()
                del m_tile
            if mem_add is not None:
                logits[..., :m_len] += mem_add
            probs = torch.nan_to_num(torch.softmax(logits, dim=-1)[..., : state.mem_len], nan=0.0)
            chunk_max = probs.amax(dim=(1, 2))  # [H_kv, mem_len]
            prev = state.max_attn[module.layer_idx]
            state.max_attn[module.layer_idx] = chunk_max if prev is None else torch.maximum(prev, chunk_max)
            if weighted:
                w_chunk = state.q_weights[s:e].to(device=probs.device, dtype=probs.dtype).view(1, 1, -1, 1)
                w_max = probs.mul_(w_chunk).amax(dim=(1, 2))  # [H_kv, mem_len], in-place (no 2nd fp32 tile)
                prev_w = state.max_wattn[module.layer_idx]
                state.max_wattn[module.layer_idx] = w_max if prev_w is None else torch.maximum(prev_w, w_max)
                del w_chunk, w_max, prev_w
            del q_flat, logits, probs, chunk_max
        del k_t


def _masked_sdpa_forward(
    module: Any,
    query: Any,
    key: Any,
    value: Any,
    attention_mask: Any,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[Any, None]:
    """Stock SDPA unless a `NativeKvReader.kv_mask` is active for this model.

    Masked keys get exactly zero attention probability, so their K/V contents cannot affect
    the output. Keys past `mem_len` (query and generated tokens) keep the usual causal mask.
    """
    import torch
    import torch.nn.functional as F
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    score_state = _KV_ATTN_SCORE.get()
    state = _KV_MASK.get()
    if score_state is not None and (state is None or state.bias is None):
        _record_kv_attention(score_state, module, query, key, attention_mask, scaling)
    if state is None:
        if query.is_cuda:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                return sdpa_attention_forward(
                    module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal,
                    **kwargs,
                )
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
        )
    if module.config is not state.owner:
        raise RuntimeError("kv_mask is active for a different model")
    n_q, t_q, t_k = int(query.shape[1]), int(query.shape[2]), int(key.shape[2])
    vis = state.visible[module.layer_idx]
    mem_len = int(vis.shape[1])
    if t_k < mem_len or int(vis.shape[0]) != n_q:
        raise RuntimeError(f"kv_mask covers {mem_len} memory keys x {int(vis.shape[0])} heads; got {t_k} x {n_q}")
    if state.bias is not None:  # ONE effective additive mask (query dtype), shared by SDPA and the recorder
        add = torch.zeros((n_q, t_k), dtype=query.dtype, device=query.device)
        add[:, :mem_len] = state.bias[module.layer_idx].to(query.dtype)
        add = add.view(1, n_q, 1, t_k)
        allowed = torch.ones((n_q, t_k), dtype=torch.bool, device=query.device)
        allowed[:, :mem_len] = vis
        allowed = allowed.view(1, n_q, 1, t_k)
        if attention_mask is None:
            if t_q > 1:
                allowed = allowed & torch.ones((t_q, t_k), dtype=torch.bool, device=query.device).tril(diagonal=t_k - t_q)
        elif attention_mask.dtype == torch.bool:
            allowed = allowed & attention_mask[..., :t_k]
        else:
            add = add + attention_mask[..., :t_k].to(query.dtype)
        eff_mask = torch.where(allowed, add, float("-inf"))  # -inf enforced AFTER every additive term
        if score_state is not None:
            _record_kv_attention(score_state, module, query, key, eff_mask, scaling, kv_applied=True)
        mask = eff_mask.expand(int(eff_mask.shape[0]), n_q, t_q, t_k)
    else:
        mask = _bool_kv_mask(vis, n_q, t_q, t_k, mem_len, attention_mask, query.device)
    use_gqa = n_q != int(key.shape[1])
    if query.is_cuda:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            out = F.scaled_dot_product_attention(
                query, key, value, attn_mask=mask, dropout_p=dropout, scale=scaling, enable_gqa=use_gqa
            )
    else:
        out = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, dropout_p=dropout, scale=scaling, enable_gqa=use_gqa
        )
    return out.transpose(1, 2).contiguous(), None


def _bool_kv_mask(vis: Any, n_q: int, t_q: int, t_k: int, mem_len: int, attention_mask: Any, device: Any) -> Any:
    """The unbiased `kv_mask` path: hidden memory slots off, usual causal / caller mask elsewhere."""
    import torch

    allowed = torch.ones((n_q, t_k), dtype=torch.bool, device=device)
    allowed[:, :mem_len] = vis
    allowed = allowed.view(1, n_q, 1, t_k)
    if attention_mask is None:
        if t_q > 1:  # bottom-right aligned causal mask (queries are the last t_q positions)
            causal = torch.ones((t_q, t_k), dtype=torch.bool, device=device).tril(diagonal=t_k - t_q)
            allowed = allowed & causal
        return allowed
    if attention_mask.dtype == torch.bool:
        return allowed & attention_mask[..., :t_k]
    return attention_mask[..., :t_k] + torch.zeros_like(allowed, dtype=attention_mask.dtype).masked_fill(
        ~allowed, float("-inf")
    )  # additive float mask


def active_kv_mask_len() -> int | None:
    """Memory length covered by the active `kv_mask` in this context, else None."""
    state = _KV_MASK.get()
    return None if state is None else int(state.visible.shape[2])


def register_masked_sdpa() -> str:
    """Idempotently register the masked SDPA attention + its (stock SDPA) mask builder."""
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    AttentionInterface.register(MASKED_SDPA, _masked_sdpa_forward)
    AttentionMaskInterface.register(MASKED_SDPA, sdpa_mask)
    return MASKED_SDPA


def model_fingerprint(snapshot_dir: str | Path, sink_ids: Sequence[int], *, codec: str = CODEC) -> str:
    """sha256 over config.json, tokenizer.json, model weight files, sink token IDs, and codec."""
    h = hashlib.sha256()

    def _field(tag: str, data: bytes) -> None:
        h.update(tag.encode("ascii"))
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)

    snap = Path(snapshot_dir)
    for name in ("config.json", "tokenizer.json"):
        _field(name, (snap / name).read_bytes())
    weight_files = sorted(
        p
        for p in snap.iterdir()
        if p.is_file()
        and (
            p.suffix in (".safetensors", ".bin", ".pt")
            or p.name.endswith(".safetensors.index.json")
            or p.name.endswith(".bin.index.json")
        )
    )
    _field("weight_file_count", str(len(weight_files)).encode("ascii"))
    for wf in weight_files:
        with wf.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        _field(f"weight:{wf.name}", f"{wf.stat().st_size}:{digest}".encode("ascii"))
    _field("sink_ids", json.dumps([int(t) for t in sink_ids]).encode("ascii"))
    _field("codec", codec.encode("utf-8"))
    return h.hexdigest()


@dataclass
class PackedUnitKV:
    """Offline-encoded unit latent memory (real packed INT8 + optional BF16 reference).

    Shapes (stacked across layers for single-tensor storage & fast slicing):
      - k_q, v_q: [n_layers, n_kv_heads, n_slots, head_dim] int8
      - k_s, v_s: [n_layers, n_kv_heads, n_slots, 1] float16
      - salience: [n_slots] float32 (higher = more informative token position)
      - hidden: {layer l: [n_slots, hidden_size] bf16 INPUT to decoder layer l} (optional,
        for latent-only refresh; layer 0 is the token embedding and is parity-only)

    Checkpoint-only units (`checkpoint_l0 = l0`): K/V tensors hold ONLY layers [0, l0) and
    `hidden[l0]` is mandatory; layers l0..full_n_layers-1 are recomputed at compose time
    (`NativeKvReader.compose_bank_from_checkpoint`). `packed_bytes` then counts only [0, l0).
    """

    unit_key: str
    n_slots: int
    k_q: Any
    k_s: Any
    v_q: Any
    v_s: Any
    salience: Any
    k_bf16: Any | None = None
    v_bf16: Any | None = None
    hidden: dict[int, Any] = field(default_factory=dict)
    checkpoint_l0: int | None = None
    full_n_layers: int | None = None

    @property
    def packed_bytes(self) -> int:
        return int(
            self.k_q.numel() * self.k_q.element_size()
            + self.k_s.numel() * self.k_s.element_size()
            + self.v_q.numel() * self.v_q.element_size()
            + self.v_s.numel() * self.v_s.element_size()
        )

    @property
    def hidden_bytes(self) -> int:
        return int(sum(h.numel() * h.element_size() for h in self.hidden.values()))

    @property
    def total_bytes(self) -> int:
        """Persisted tensor bytes: packed K/V + scales, hidden captures, and salience."""
        return self.packed_bytes + self.hidden_bytes + int(self.salience.numel() * self.salience.element_size())

    def packed_bytes_for_slots(self, max_slots: int | None) -> int:
        m = self.n_slots if max_slots is None else min(self.n_slots, int(max_slots))
        if self.n_slots <= 0:
            return 0
        return int(round(self.packed_bytes * (m / self.n_slots)))

    def select_indices(self, max_slots: int | None) -> Any | None:
        import torch

        if max_slots is None or self.n_slots <= max_slots:
            return None
        return torch.topk(self.salience, k=int(max_slots), largest=True).indices.sort().values


# --------------------------------------------------------------------------- reader


class _EarlyStopEncode(Exception):
    """Raised by the layer-l0 pre-hook so checkpoint-only encodes never run layers l0..L-1."""


class NativeKvReader:
    """Fast, thermal-safe local Pre-RoPE + Attention-Sink Native KV Reader for Qwen3 backbones."""

    def _load_model(self):
        """Offline subclasses changing weight representation must isolate their fingerprints."""
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_pretrained(
            str(self.snapshot_path),
            local_files_only=True,
            dtype=self.dtype,
            attn_implementation=register_masked_sdpa(),  # stock SDPA unless kv_mask() is active
            device_map=self.device,
        )

    def __init__(
        self,
        snapshot_path: str | Path,
        *,
        device: str = "cpu",
        sink_prefix: str = SINK_PREFIX,
        after_model_load: Callable[[], None] | None = None,
    ) -> None:
        import torch
        from transformers import AutoTokenizer

        self.snapshot_path = Path(snapshot_path)
        self.device = device
        self.sink_prefix = sink_prefix
        self.dtype = torch.bfloat16
        self.tokenizer = None
        self.model = None
        self._sink_k = None
        self._sink_v = None
        self.sink_ids = None

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.snapshot_path), local_files_only=True)
            self.model = self._load_model().eval()

            eos_cfg = getattr(self.model.generation_config, "eos_token_id", None)
            stop_ids: list[int] = []
            if isinstance(eos_cfg, (list, tuple)):
                stop_ids.extend(int(x) for x in eos_cfg)
            elif eos_cfg is not None:
                stop_ids.append(int(eos_cfg))
            if self.tokenizer.eos_token_id is not None and int(self.tokenizer.eos_token_id) not in stop_ids:
                stop_ids.append(int(self.tokenizer.eos_token_id))
            self.stop_ids = tuple(sorted(set(stop_ids)))

            self.n_layers = len(self.model.model.layers)
            self.n_kv_heads = int(self.model.config.num_key_value_heads)
            self.head_dim = int(
                getattr(
                    self.model.config,
                    "head_dim",
                    self.model.config.hidden_size // self.model.config.num_attention_heads,
                )
            )
            self.hidden_size = int(self.model.config.hidden_size)
            self.bytes_per_slot_bf16 = self.n_layers * self.n_kv_heads * self.head_dim * 2 * 2
            self.bytes_per_slot_int8_packed = (
                self.n_layers * self.n_kv_heads * (self.head_dim * 1 + 2) * 2
            )

            if after_model_load is not None:  # safety gate: may raise before any sink allocation or forward
                after_model_load()

            self.sink_ids = self.tokenizer(
                self.sink_prefix, add_special_tokens=True, return_tensors="pt"
            )["input_ids"].to(device)
            self.sink_len = int(self.sink_ids.shape[1])
            with torch.inference_mode():
                out = self.model.model(input_ids=self.sink_ids, use_cache=True)
            pkv = out.past_key_values
            self._sink_k = torch.stack(
                [_extract_cache_layer_kv(pkv, i)[0][0] for i in range(self.n_layers)], dim=0
            ).clone()
            self._sink_v = torch.stack(
                [_extract_cache_layer_kv(pkv, i)[1][0] for i in range(self.n_layers)], dim=0
            ).clone()
        except BaseException:  # interrupts must release the model too
            # Release references only; outer runner owns gc.collect() + empty_cache()
            self.close()
            raise

    @cached_property
    def fingerprint(self) -> str:
        return model_fingerprint(self.snapshot_path, self.sink_ids[0].tolist())

    @property
    def geometry(self) -> tuple[int, int, int]:
        return (self.n_layers, self.n_kv_heads, self.head_dim)

    @cached_property
    def newline_token_ids(self) -> frozenset[int]:
        """Every vocabulary id whose decoded text contains a newline (computed once)."""
        n = len(self.tokenizer)
        texts = self.tokenizer.batch_decode([[i] for i in range(n)], skip_special_tokens=False)
        return frozenset(i for i, t in enumerate(texts) if "\n" in t)

    def build_kv_mask(
        self,
        mem_len: int,
        *,
        heads: Iterable[tuple[int, int]] | None = None,
        slots: Any | None = None,
    ) -> Any:
        """Visibility [n_layers, n_kv_heads, mem_len] bool (True = may read that memory slot).

        `heads`: (layer, kv_head) pairs allowed to read memory; others see only the sink.
        `slots`: bool [mem_len] or index list of memory positions visible to every head.
        Both given -> intersection. The sink is forced visible by `kv_mask`.
        """
        import torch

        vis = torch.ones((self.n_layers, self.n_kv_heads, int(mem_len)), dtype=torch.bool, device=self.device)
        if heads is not None:
            keep = torch.zeros((self.n_layers, self.n_kv_heads), dtype=torch.bool, device=self.device)
            for l_i, h_i in heads:
                keep[int(l_i), int(h_i)] = True
            vis &= keep.unsqueeze(-1)
        if slots is not None:
            s = torch.as_tensor(slots, device=self.device)
            if s.dtype != torch.bool:
                s = torch.zeros(int(mem_len), dtype=torch.bool, device=self.device).index_fill_(0, s.long(), True)
            if tuple(s.shape) != (int(mem_len),):
                raise ValueError(f"slot mask shape {tuple(s.shape)} != ({mem_len},)")
            vis &= s.view(1, 1, -1)
        return vis

    @contextlib.contextmanager
    def kv_mask(self, visible: Any | None) -> Any:
        """Within the block, memory slot m is hidden from (layer l, kv_head h) where
        `visible[l, h, m]` is False. `visible` is [n_layers, n_kv_heads, mem_len] bool with
        mem_len = composed bank length; sink columns are always visible. None = no-op."""
        if visible is None:
            yield
            return
        with self.kv_bias(visible):
            yield

    @contextlib.contextmanager
    def kv_bias(self, visible: Any, bias: Any | None = None) -> Any:
        """`kv_mask(visible)` plus an optional additive attention-logit bias on memory slots.

        `bias` [n_layers, n_kv_heads, mem_len] float (e.g. log merged mass from attention matching) must be
        finite on visible slots after casting to the model dtype; it is forced to 0.0 on sink columns and ignored on hidden slots. Applied in
        the query dtype inside the masked SDPA; `bias=None` is exactly `kv_mask(visible)`."""
        import torch

        vis = torch.as_tensor(visible, device=self.device)
        if vis.dtype != torch.bool or vis.ndim != 3 or tuple(vis.shape[:2]) != (self.n_layers, self.n_kv_heads):
            raise ValueError(f"visible must be bool [{self.n_layers}, {self.n_kv_heads}, mem_len], got {vis.dtype}{tuple(vis.shape)}")
        if int(vis.shape[2]) < self.sink_len:
            raise ValueError("mask is shorter than the attention sink")
        if self.model.config._attn_implementation != MASKED_SDPA:
            raise RuntimeError(f"model attention is {self.model.config._attn_implementation!r}, not {MASKED_SDPA!r}")
        vis = vis.clone()
        vis[:, :, : self.sink_len] = True
        b = None
        if bias is not None:
            b = torch.as_tensor(bias, device=self.device)
            if not b.is_floating_point() or tuple(b.shape) != tuple(vis.shape):
                raise ValueError(f"bias must be float {tuple(vis.shape)}, got {b.dtype}{tuple(b.shape)}")
            b = b.float().masked_fill(~vis, 0.0)
            b[:, :, : self.sink_len] = 0.0
            if not bool(torch.isfinite(b.to(self.model.dtype)).all()):  # fp32-finite 3.4e38 is inf in bf16, 7e4 in fp16
                raise ValueError(f"bias must be finite on visible slots in {self.model.dtype}")
        n_rep = int(self.model.config.num_attention_heads) // self.n_kv_heads
        state = _KvMaskState(self.model.config, vis.repeat_interleave(n_rep, dim=1).contiguous(),
                             None if b is None else b.repeat_interleave(n_rep, dim=1).contiguous())
        token = _KV_MASK.set(state)
        try:
            yield
        finally:
            _KV_MASK.reset(token)

    @contextlib.contextmanager
    def record_kv_attention(self, mem_len: int, *, q_block: int = 64, track_weighted: bool = False,
                            respect_kv_mask: bool = False) -> Any:
        """Within the block, every attention call records the exact fp32 max attention probability
        (over queries and each kv_head's query group) onto memory slots [0, mem_len). Yields the
        per-layer list of [n_kv_heads, mem_len] tensors (None for layers never run).

        With `track_weighted=True`, yields `(acc, max_wattn, state)`: the caller sets
        `state.q_weights` ([chunk_len] per-query weights) before each forward, and `max_wattn`
        records the per-layer running max of `q_weights[query] * attention` alongside `acc`.

        `respect_kv_mask=True` records under an active `kv_mask`/`kv_bias` exactly as attention sees it
        (zero-extra-pass pointer attribution on a composed bank); by default an active mask is an error."""
        if self.model.config._attn_implementation != MASKED_SDPA:
            raise RuntimeError(f"model attention is {self.model.config._attn_implementation!r}, not {MASKED_SDPA!r}")
        if int(mem_len) < 1 or int(q_block) < 1:
            raise ValueError("mem_len and q_block must be positive")
        acc: list[Any] = [None] * self.n_layers
        max_wattn: list[Any] | None = [None] * self.n_layers if track_weighted else None
        state = _KvAttnScoreState(self.model.config, int(mem_len), acc, int(q_block), max_wattn=max_wattn,
                                  respect_kv_mask=bool(respect_kv_mask))
        token = _KV_ATTN_SCORE.set(state)
        try:
            yield (acc, max_wattn, state) if track_weighted else acc
        finally:
            _KV_ATTN_SCORE.reset(token)

    def close(self) -> None:
        """Release all live CUDA tensor and model references (caller owns empty_cache)."""
        for attr in ("_sink_k", "_sink_v", "sink_ids", "model", "tokenizer"):
            if hasattr(self, attr):
                setattr(self, attr, None)

    def _build_dynamic_cache(self, ks_stacked: Any, vs_stacked: Any) -> Any:
        from transformers.cache_utils import DynamicCache

        cache = DynamicCache()
        for l_i in range(self.n_layers):
            cache.update(
                ks_stacked[l_i].unsqueeze(0).clone(),
                vs_stacked[l_i].unsqueeze(0).clone(),
                l_i,
            )
        return cache

    def _stack_cache(self, pkv: Any) -> tuple[Any, Any]:
        import torch

        k = torch.stack([_extract_cache_layer_kv(pkv, i)[0][0] for i in range(self.n_layers)], dim=0)
        v = torch.stack([_extract_cache_layer_kv(pkv, i)[1][0] for i in range(self.n_layers)], dim=0)
        return k, v

    def _unit_ids(self, text: str, max_length: int) -> Any:
        """Tokenize `sink + '- text\\n'` exactly as encode_unit does; verify the sink prefix."""
        import torch

        ids = self.tokenizer(
            f"{self.sink_prefix}- {text}\n",
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )["input_ids"].to(self.device)
        if int(ids.shape[1]) <= self.sink_len or not torch.equal(ids[0, : self.sink_len], self.sink_ids[0]):
            raise ValueError("Tokenizer boundary mismatch: sink_prefix is not an exact prefix of unit prompt.")
        return ids

    def encode_unit(
        self,
        text: str,
        *,
        unit_key: str = "",
        keep_bf16: bool = True,
        max_length: int = 256,
        capture_layers: Sequence[int] = (),
        salience: str = "value_norm",
        checkpoint_l0: int | None = None,
    ) -> PackedUnitKV:
        """Encode one unit ONCE offline into position-free packed INT8 Pre-RoPE KV slots.

        `capture_layers` records the bf16 hidden-state INPUT of each listed decoder layer for
        the unit's own tokens (never token IDs). Layer 0 equals the token embedding and must
        only be used transiently by parity checks, never persisted as a latent bank.

        `salience` (query-agnostic, middle third of layers): "value_norm" (default) is the mean
        V-norm; "attn_received" is the mean attention probability each unit token receives from
        LATER unit tokens during this encode, averaged over query heads and layers (the last
        token has no later reader and scores 0).

        `checkpoint_l0 = l0` (1 <= l0 <= L-2): checkpoint-only persistence. The forward stops
        at the input of decoder layer l0 (layers l0..L-1 never run); the unit keeps packed K/V
        for layers [0, l0) plus bf16 `hidden[l0]`. Requires value_norm salience (computed over
        the kept layers) and capture layers <= l0.
        """
        import torch

        if salience not in ("value_norm", "attn_received"):
            raise ValueError(f"salience must be 'value_norm' or 'attn_received', got {salience!r}")
        layers_to_capture = sorted({int(l) for l in capture_layers})
        for l_c in layers_to_capture:
            if not 0 <= l_c <= self.n_layers - 2:
                raise ValueError(f"capture layer {l_c} outside [0, {self.n_layers - 2}]")
        ckpt: int | None = None
        if checkpoint_l0 is not None:
            ckpt = int(checkpoint_l0)
            if not 1 <= ckpt <= self.n_layers - 2:
                raise ValueError(f"checkpoint_l0 must be in [1, {self.n_layers - 2}], got {checkpoint_l0}")
            if salience != "value_norm":
                raise ValueError("checkpoint-only encode requires salience='value_norm' (layers >= l0 never run)")
            above = [l_c for l_c in layers_to_capture if l_c > ckpt]
            if above:
                raise ValueError(f"capture layers {above} exceed checkpoint_l0={ckpt}")
            layers_to_capture = sorted(set(layers_to_capture) | {ckpt})
        mid_layers = range(self.n_layers // 3, (2 * self.n_layers) // 3)
        if salience == "attn_received":
            self._check_refresh_arch()

        ids = self._unit_ids(text, max_length)
        total_len = int(ids.shape[1])
        unit_len = total_len - self.sink_len
        captured: dict[int, Any] = {}
        mid_hidden: dict[int, Any] = {}
        handles = []

        def _make_hook(layer_idx: int) -> Callable[..., None]:
            def _hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                hs = args[0] if args else kwargs["hidden_states"]
                if layer_idx in layers_to_capture:
                    captured[layer_idx] = hs[0, self.sink_len :].to(self.dtype).clone()
                if salience == "attn_received" and layer_idx in mid_layers:
                    mid_hidden[layer_idx] = hs.detach()
                if layer_idx == ckpt:
                    raise _EarlyStopEncode

            return _hook

        hook_layers = set(layers_to_capture) | (set(mid_layers) if salience == "attn_received" else set())
        try:
            for l_c in sorted(hook_layers):
                handles.append(
                    self.model.model.layers[l_c].register_forward_pre_hook(_make_hook(l_c), with_kwargs=True)
                )
            with torch.inference_mode():
                if ckpt is None:
                    pkv = self.model.model(input_ids=ids, use_cache=True).past_key_values
                else:
                    from transformers.cache_utils import DynamicCache

                    pkv = DynamicCache()
                    try:
                        self.model.model(input_ids=ids, past_key_values=pkv, use_cache=True)
                    except _EarlyStopEncode:
                        pass
                    else:
                        raise RuntimeError(f"early stop at layer {ckpt} never fired")
        finally:
            for h in handles:
                h.remove()

        n_kv_layers = self.n_layers if ckpt is None else ckpt
        with torch.inference_mode():
            orig_pos = torch.arange(self.sink_len, total_len, dtype=torch.long, device=self.device).unsqueeze(0)
            k0, _ = _extract_cache_layer_kv(pkv, 0)
            cos_o, sin_o = self.model.model.rotary_emb(k0[:, :, self.sink_len :, :], orig_pos)

            ks_pre = []
            vs_raw = []
            for l_i in range(n_kv_layers):
                kl, vl = _extract_cache_layer_kv(pkv, l_i)
                ku = kl[:, :, self.sink_len :, :]
                vu = vl[:, :, self.sink_len :, :]
                ks_pre.append(_apply_rope_k_fp32(ku, cos_o, sin_o, inverse=True)[0])
                vs_raw.append(vu[0])

            k_stack = torch.stack(ks_pre, dim=0).contiguous()  # [L, H, T_u, D]
            v_stack = torch.stack(vs_raw, dim=0).contiguous()

            if salience == "value_norm":
                sal = value_norm_salience(v_stack)
            else:
                sal = self._attn_received(mid_hidden, pkv, total_len)
            mid_hidden.clear()

            k_q, k_s = _pack_int8(k_stack)
            v_q, v_s = _pack_int8(v_stack)

        if set(captured) != set(layers_to_capture):
            raise RuntimeError(f"hidden capture incomplete: wanted {layers_to_capture}, got {sorted(captured)}")
        return PackedUnitKV(
            unit_key=unit_key or text[:40],
            n_slots=unit_len,
            k_q=k_q,
            k_s=k_s,
            v_q=v_q,
            v_s=v_s,
            salience=sal,
            k_bf16=k_stack.clone() if keep_bf16 else None,
            v_bf16=v_stack.clone() if keep_bf16 else None,
            hidden=captured,
            checkpoint_l0=ckpt,
            full_n_layers=None if ckpt is None else self.n_layers,
        )

    def compose_bank(
        self,
        units: Sequence[PackedUnitKV],
        *,
        max_slots_per_unit: int | Sequence[int | None] | None = None,
        use_packed_int8: bool = True,
    ) -> tuple[Any, Any, int]:
        """Compose shared sink + arbitrary list of Pre-RoPE packed units into stacked [L, H, M, D] KV.

        Full-depth units only; checkpoint-only units go through `compose_bank_from_checkpoint`.
        """
        import torch

        if not units:
            return self._sink_k.clone(), self._sink_v.clone(), self.sink_len
        partial = [u.unit_key for u in units if u.checkpoint_l0 is not None or int(u.k_q.shape[0]) != self.n_layers]
        if partial:
            raise ValueError(
                f"compose_bank needs full-depth units; {partial[:5]} are checkpoint-only "
                "(use compose_bank_from_checkpoint)"
            )

        if isinstance(max_slots_per_unit, (list, tuple)):
            if len(max_slots_per_unit) != len(units):
                raise ValueError("max_slots_per_unit sequence length must match units length")
            caps = list(max_slots_per_unit)
        else:
            caps = [max_slots_per_unit] * len(units)

        with torch.inference_mode():
            selections = [u.select_indices(cap) for u, cap in zip(units, caps)]
            m_u = sum(u.n_slots if idx is None else int(idx.numel()) for u, idx in zip(units, selections))
            mem_len = self.sink_len + m_u
            shape = (self.n_layers, self.n_kv_heads, mem_len, self.head_dim)
            out_k = torch.empty(shape, dtype=self.dtype, device=self.device)
            out_v = torch.empty(shape, dtype=self.dtype, device=self.device)
            _copy_exact(self._sink_k, out_k[:, :, : self.sink_len])
            _copy_exact(self._sink_v, out_v[:, :, : self.sink_len])

            start = self.sink_len
            for u, idx in zip(units, selections):
                n_slots = u.n_slots if idx is None else int(idx.numel())
                stop = start + n_slots
                k_dst = out_k[:, :, start:stop]
                v_dst = out_v[:, :, start:stop]
                if use_packed_int8:
                    kq = u.k_q[:, :, idx, :] if idx is not None else u.k_q
                    ks = u.k_s[:, :, idx, :] if idx is not None else u.k_s
                    vq = u.v_q[:, :, idx, :] if idx is not None else u.v_q
                    vs = u.v_s[:, :, idx, :] if idx is not None else u.v_s
                    k_src = _unpack_int8(kq, ks, self.dtype)
                    v_src = _unpack_int8(vq, vs, self.dtype)
                else:
                    if u.k_bf16 is None or u.v_bf16 is None:
                        raise ValueError(f"unit {u.unit_key!r} has no BF16 reference K/V")
                    k_src = u.k_bf16[:, :, idx, :] if idx is not None else u.k_bf16
                    v_src = u.v_bf16[:, :, idx, :] if idx is not None else u.v_bf16
                _copy_exact(k_src, k_dst)
                _copy_exact(v_src, v_dst)
                start = stop
            del k_src, v_src, k_dst, v_dst

            new_pos = torch.arange(self.sink_len, mem_len, dtype=torch.long, device=self.device).unsqueeze(0)
            cos_n, sin_n = self.model.model.rotary_emb(out_k[0:1, :, self.sink_len :], new_pos)
            cos_f = cos_n.float().unsqueeze(1)
            sin_f = sin_n.float().unsqueeze(1)
            for j in range(self.n_layers):
                slice_j = out_k[j : j + 1, :, self.sink_len :]
                xf = slice_j.float()
                rotated = ((xf * cos_f) + (_rotate_half(xf) * sin_f)).to(slice_j.dtype)
                _copy_exact(rotated, slice_j)
        return out_k, out_v, mem_len

    def strict_exact_prefix_ids(self, texts: Sequence[str], *, max_total_tokens: int) -> Any:
        """Tokenize the declared full-corpus serialization once, without truncation.

        The canonical stream is the sink followed by `serialize_exact_prefix_units(texts)`
        (injective, byte-length-framed units).
        The returned CPU token IDs are the exact stream that both the bank prefill
        and its full-text reference must consume. The total-token and model-context
        bounds are checked before IDs are moved to the model device. The total-token
        bound includes the sink; callers must reserve room for the later query.
        """
        ids = self._framed_cpu_ids(texts, max_total_tokens=max_total_tokens)
        n_tokens = int(ids.shape[1])
        model_limit = getattr(getattr(self.model, "config", None), "max_position_embeddings", None)
        if model_limit is not None and n_tokens > int(model_limit):
            raise ValueError(
                f"Exact prefix overflow: {n_tokens} tokens exceed model max_position_embeddings={int(model_limit)}"
            )
        return ids

    def _framed_cpu_ids(self, texts: Sequence[str], *, max_total_tokens: int, with_offsets=False) -> Any:
        """Lossless CPU serialization. Optionally return (IDs, fast offsets or None)."""
        import torch

        if isinstance(max_total_tokens, bool) or not isinstance(max_total_tokens, int) or max_total_tokens < 1:
            raise ValueError("max_total_tokens must be a positive integer")
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("strict exact-prefix units must all be strings")

        body = serialize_exact_prefix_units(texts)
        serialized = self.sink_prefix + body
        encoded = self.tokenizer(
            serialized,
            add_special_tokens=True,
            truncation=False,
            return_tensors="pt",
        )
        ids = encoded.get("input_ids")
        if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("Tokenizer must return one CPU input_ids row for exact-prefix preflight")
        if ids.device.type != "cpu":
            raise ValueError("Exact-prefix preflight requires CPU token IDs before bounded device allocation")
        n_tokens = int(ids.shape[1])
        if n_tokens > max_total_tokens:
            raise ValueError(
                f"Exact prefix overflow: {n_tokens} tokens exceed max_total_tokens={max_total_tokens}; "
                "refusing truncation"
            )
        if n_tokens < self.sink_len:
            raise ValueError("Tokenizer boundary mismatch: serialized prefix is shorter than the configured sink")
        sink_cpu = getattr(self, "_sink_ids_cpu", None)
        if sink_cpu is None or tuple(sink_cpu.shape) != tuple(self.sink_ids.shape):
            sink_cpu = self.sink_ids.detach().to(device="cpu").contiguous()
            self._sink_ids_cpu = sink_cpu
        if not torch.equal(ids[0, : self.sink_len], sink_cpu[0]):
            raise ValueError("Tokenizer boundary mismatch: sink_prefix is not an exact prefix of corpus serialization")
        decode = getattr(self.tokenizer, "decode", None)
        if callable(decode):
            # Injectivity of the framing only carries to token IDs under a lossless tokenizer: verify it here.
            decoded = decode(ids[0, self.sink_len :].tolist(), **_lossless_decode_kwargs(decode))
            if decoded != body:
                raise ValueError("Tokenizer is not lossless over exact-prefix framing (fail-closed)")
        if with_offsets:
            # Fast tokenizers retain offsets even without return_offsets_mapping.
            # Keep the canonical tokenizer call unchanged. Other backends use
            # the existing independent offset pass with an exact ID check.
            encodings = getattr(encoded, "encodings", None)
            if encodings is None:
                return ids.contiguous(), None
            if len(encodings) != 1 or encodings[0].ids != ids[0].tolist():
                raise ValueError("offset tokenization differs from the exact prefix")
            return ids.contiguous(), encodings[0].offsets
        return ids.contiguous()

    def strict_exact_prefix_bank(
        self, texts: Sequence[str], *, max_total_tokens: int
    ) -> tuple[Any, Any, int]:
        """Build exact corpus K/V from one bounded, non-truncating canonical token stream."""
        return self.exact_corpus_bank(texts, max_total_tokens=max_total_tokens)

    def exact_prefix_bank(self, texts: Sequence[str], *, max_length: int = 256) -> tuple[Any, Any, int]:
        """Legacy per-unit-truncating upper bound; use strict_exact_prefix_bank for exact C."""
        import torch

        parts = [self.sink_ids[0]] + [self._unit_ids(t, max_length)[0, self.sink_len :] for t in texts]
        joint = torch.cat(parts).unsqueeze(0)
        with torch.inference_mode():
            out = self.model.model(input_ids=joint, use_cache=True)
            k, v = self._stack_cache(out.past_key_values)
        return k.contiguous(), v.contiguous(), int(joint.shape[1])

    # ------------------------------------------------------------- corpus bank + consolidation

    def exact_corpus_bank(self, texts: Sequence[str], *, max_total_tokens: int = 4096) -> tuple[Any, Any, int]:
        """One bounded prefill over the canonical sink + framed-unit serialization; never truncates."""
        return self._prefill_cpu_ids(self.strict_exact_prefix_ids(texts, max_total_tokens=max_total_tokens))

    def _prefill_cpu_ids(self, cpu_ids: Any) -> tuple[Any, Any, int]:
        import torch

        n_tokens = int(cpu_ids.shape[1])
        joint = cpu_ids.to(device=self.device)
        positions = torch.arange(n_tokens, dtype=torch.long, device=self.device).unsqueeze(0)
        with torch.inference_mode():
            out = self.model.model(
                input_ids=joint,
                attention_mask=None,
                position_ids=positions,
                cache_position=positions[0],
                use_cache=True,
            )
            k, v = self._stack_cache(out.past_key_values)
        return k.contiguous(), v.contiguous(), n_tokens

    # ------------------------------------------------- regional Pre-RoPE block composition

    def _rotary_cos_sin(self, positions: Any) -> tuple[Any, Any]:
        """FP32 RoPE tables ([1, T, D] cos, sin) at absolute `positions` [T] (no bf16 table rounding)."""
        import torch

        pos = torch.as_tensor(positions, dtype=torch.long, device=self.device).view(1, -1)
        return self.model.model.rotary_emb(torch.empty((1,), dtype=torch.float32, device=self.device), pos)

    def exact_block_bank(
        self, unit_items: Sequence[tuple[int, str]], *, max_total_tokens: int = 2048
    ) -> tuple[tuple[Any, Any, int], Any, Any]:
        """One bounded exact prefill of a block of `(unit_id, text)` units, with per-slot unit ids.

        Returns (bank, cpu_ids, slot_unit_ids [mem_len] int32 CPU: -1 on the sink, the unit's id on
        every token of its framed `serialize_exact_prefix_units` span). Spans come from cumulative-prefix tokenization; a prefix
        that is not an exact prefix of the joint token stream fails closed (no boundary guessing)."""
        import torch

        items = list(unit_items)
        uids = [u for u, _ in items]
        if not items or any(isinstance(u, bool) or not isinstance(u, int) or u < 0 for u in uids):
            raise ValueError("unit_items must be a non-empty sequence of (non-negative int unit_id, text)")
        if len(set(uids)) != len(uids):
            raise ValueError("unit ids within a block must be unique")
        texts = [t for _, t in items]
        cpu_ids = self.strict_exact_prefix_ids(texts, max_total_tokens=max_total_tokens)
        n_tokens = int(cpu_ids.shape[1])
        slots = torch.full((n_tokens,), -1, dtype=torch.int32)
        start = self.sink_len
        for i, uid in enumerate(uids):
            if i == len(uids) - 1:
                end = n_tokens
            else:
                pre = self.strict_exact_prefix_ids(texts[: i + 1], max_total_tokens=max_total_tokens)
                end = int(pre.shape[1])
                if not torch.equal(pre[0], cpu_ids[0, :end]):
                    raise ValueError(f"Tokenizer boundary mismatch: unit {uid} span is not an exact token prefix")
            if end <= start:
                raise ValueError(f"unit {uid} owns no tokens")
            slots[start:end] = uid
            start = end
        if int((slots >= 0).sum()) != n_tokens - self.sink_len:
            raise RuntimeError("slot unit ids do not cover the block body")
        return self._prefill_cpu_ids(cpu_ids), cpu_ids, slots

    def compress_block_prerope_int8(
        self,
        bank: tuple[Any, Any, int],
        scores: Any | None,
        slot_unit_ids: Any,
        *,
        mean_keep_slots: int,
        max_per_head: int | None = None,
        am_merge: bool = False,
        am_sim_thresh: float = 0.3,
        int8: bool = True,
    ) -> dict[str, Any]:
        """Sink-stripped, position-free (Pre-RoPE) ragged block for `compose_prerope_blocks`.

        Selection: global budget `L * H_kv * mean_keep_slots` body slots over all (layer, kv_head, slot),
        after a hard per-head cap of `max_per_head` (so every `lengths[l, h] <= max_per_head`); kept slots
        stay in ascending causal order. `mean_keep_slots >= body_len` with no binding cap keeps every slot
        (`scores` may then be None). `am_merge`: closed-form attention matching (`_am_merge_layer`) folds
        evicted values into their best kept match and stores `beta = log(mass)` (fp16) for `kv_bias`.
        Keys get exact FP32 inverse RoPE. `int8=False` stores raw `dtype` rows (k_s = v_s = None).
        AM merges only within a unit (values never cross unit boundaries). Returns {codec, k_q, k_s, v_q, v_s,
        beta, unit_ids, source_unit_ids (sorted unit ids of the block BEFORE pruning), lengths, n_layers,
        n_kv_heads, head_dim, orig_body_len, dtype} with flat rows in (layer, head, ascending slot) order, on CPU.
        """
        import torch

        k, v, mem_len = bank
        n_l, n_h, mem_len, d = (int(x) for x in k.shape)
        if int(bank[2]) != mem_len or tuple(v.shape) != tuple(k.shape) or (n_l, n_h, d) != self.geometry:
            raise ValueError("bank length/shape mismatch with the reader geometry")
        sink = self.sink_len
        body = mem_len - sink
        if body < 1:
            raise ValueError("block has no body slots past the sink")
        uid = torch.as_tensor(slot_unit_ids)
        if uid.dtype.is_floating_point or uid.dtype == torch.bool or tuple(uid.shape) != (mem_len,):
            raise ValueError(f"slot_unit_ids must be integer [{mem_len}]")
        uid = uid.to(device="cpu", dtype=torch.int64)
        if bool((uid[:sink] != -1).any()) or bool((uid[sink:] < 0).any()) or bool((uid[sink:] > 2**31 - 1).any()):
            raise ValueError("slot_unit_ids must be -1 on the sink and in [0, 2**31 - 1] on the body")
        uid = uid.to(torch.int32)
        source_unit_ids = tuple(int(u) for u in torch.unique(uid[sink:]).tolist())  # sorted, BEFORE pruning
        for name, val in (("mean_keep_slots", mean_keep_slots), ("max_per_head", max_per_head)):
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 0):
                raise ValueError(f"{name} must be a non-negative integer")
        if not math.isfinite(float(am_sim_thresh)):
            raise ValueError("am_sim_thresh must be finite")
        cap = body if max_per_head is None else min(int(max_per_head), body)
        budget = min(n_l * n_h * int(mean_keep_slots), n_l * n_h * cap)  # never more than the finite (capped) slots
        if budget == n_l * n_h * body:
            keep = torch.ones((n_l, n_h, body), dtype=torch.bool)
        else:
            if scores is None:
                raise ValueError("scores are required when the block is compressed")
            sc = torch.as_tensor(scores)
            if sc.ndim == 1:
                sc = sc.view(1, 1, -1).expand(n_l, n_h, -1)
            if tuple(sc.shape) != (n_l, n_h, mem_len):
                raise ValueError(f"scores shape {tuple(sc.shape)} != {(n_l, n_h, mem_len)}")
            body_sc = sc[..., sink:].cpu()
            body_sc = body_sc if body_sc.dtype == torch.float64 else body_sc.float()
            if not bool(torch.isfinite(body_sc).all()):
                raise ValueError("non-finite body slot scores")
            if cap < body:  # hard per-head cap BEFORE the global top-k
                top = torch.topk(body_sc, k=cap, dim=-1).indices
                body_sc = torch.full_like(body_sc, float("-inf")).scatter_(-1, top, body_sc.gather(-1, top))
            flat = torch.zeros(n_l * n_h * body, dtype=torch.bool)
            if budget > 0:
                flat[torch.topk(body_sc.reshape(-1), k=budget).indices] = True
            keep = flat.view(n_l, n_h, body)
        with torch.inference_mode():
            cos, sin = self._rotary_cos_sin(torch.arange(sink, mem_len))
            k_pre = _apply_rope_k_fp32(k[:, :, sink:].float(), cos.to(k.device), sin.to(k.device), inverse=True)
            v_body = v[:, :, sink:]
            keep_dev = keep.to(k.device)
            beta_rows = None
            if am_merge:
                merged, betas = [], []
                body_uid_dev = uid[sink:].to(device=k.device, dtype=torch.long)
                m_per_layer = keep.sum(dim=-1).amax(dim=-1).tolist() if n_h else [0] * n_l
                all_kept_per_layer = keep.all(dim=-1).all(dim=-1).tolist()
                for l_i in range(n_l):  # bounded [H, B, M] on device; zero per-layer H2D copies, same-unit merges only
                    v_l, b_l = _am_merge_layer(
                        k_pre[l_i], v_body[l_i].float(), keep_dev[l_i], am_sim_thresh, body_uid_dev,
                        m_max=int(m_per_layer[l_i]), all_kept=bool(all_kept_per_layer[l_i]),
                    )
                    merged.append(v_l)
                    betas.append(b_l)
                v_body = torch.stack(merged)
                beta_rows = torch.stack(betas)[keep_dev].to(torch.float16).cpu()
                del merged, betas, body_uid_dev
                if not bool(torch.isfinite(beta_rows).all()):
                    raise RuntimeError("attention-matching produced non-finite beta")
            k_rows = k_pre[keep_dev].cpu()
            v_rows = v_body[keep_dev].cpu()
            del k_pre, v_body, keep_dev
        if int8:
            k_q, k_s = (x[0, 0] for x in _pack_int8(k_rows.view(1, 1, *k_rows.shape)))
            v_q, v_s = (x[0, 0] for x in _pack_int8(v_rows.view(1, 1, *v_rows.shape)))
        else:
            k_q, v_q, k_s, v_s = k_rows.to(k.dtype).contiguous(), v_rows.to(k.dtype).contiguous(), None, None
        return {"codec": "int8" if int8 else "raw", "k_q": k_q, "k_s": k_s, "v_q": v_q, "v_s": v_s,
                "beta": beta_rows, "unit_ids": uid[sink:].view(1, 1, -1).expand(n_l, n_h, -1)[keep].contiguous(),
                "rel_pos": torch.arange(body, dtype=torch.int32).view(1, 1, -1).expand(n_l, n_h, -1)[keep].contiguous(),
                "source_unit_ids": source_unit_ids, "lengths": keep.sum(dim=-1).to(torch.int32), "n_layers": n_l, "n_kv_heads": n_h, "head_dim": d,
                "orig_body_len": body, "dtype": k.dtype}

    def compose_prerope_blocks(
        self, blocks: Sequence[Mapping[str, Any]], *, device: Any | None = None, preserve_positions: bool = False
    ) -> tuple[tuple[Any, Any, int], Any, Any | None, Any]:
        """Compose independently encoded Pre-RoPE blocks behind ONE shared sink, ragged per head.

        Head (l, h) holds sink + block_0 rows + block_1 rows + ... at compact contiguous RoPE positions
        (exact FP32 forward RoPE); every head is right-padded to `pad_len = max_lh total_len`, so live
        K/V is `pad_len` slots, not the sum of the original block lengths. Payloads are schema-checked on
        CPU before transfer and source unit ids (before pruning) must be disjoint across blocks. Returns
        ((k_pad, v_pad, pad_len), vis_mask [L, H_kv, pad_len] bool, bias_pad [L, H_kv, pad_len] fp32 or
        None (log-mass of AM blocks, 0 elsewhere), unit_id_pad [L, H_kv, pad_len] int32 CPU (-1 sink/pad)).
        Answer under `kv_bias(vis_mask, bias_pad)` with the default position offset (= pad_len).
        """
        import torch

        if not blocks:
            raise ValueError("compose_prerope_blocks needs at least one block")
        dev = self.device if device is None else device
        n_l, n_h, d = self.geometry
        lens, seen = [], set()
        for b in blocks:
            if (int(b["n_layers"]), int(b["n_kv_heads"]), int(b["head_dim"])) != (n_l, n_h, d) or b["dtype"] != self.dtype:
                raise ValueError("block geometry/dtype does not match the reader")
            lengths = _check_ragged_payload(b, n_l=n_l, n_h=n_h, d=d, max_len=int(b["orig_body_len"]))
            total = int(lengths.sum())
            uids, beta = b["unit_ids"], b.get("beta")
            if (not torch.is_tensor(uids) or uids.dtype not in (torch.int32, torch.int64) or tuple(uids.shape) != (total,)
                    or uids.device.type != "cpu"):
                raise ValueError("block unit_ids must be integer [total_rows] on CPU")
            if total and int(uids.min()) < 0:
                raise ValueError("block unit_ids must be >= 0")
            if beta is not None and (not torch.is_tensor(beta) or not beta.is_floating_point() or tuple(beta.shape) != (total,)
                                     or beta.device.type != "cpu" or not bool(torch.isfinite(beta).all() and (beta >= 0).all())):
                raise ValueError("block beta must be finite, >= 0, float [total_rows] on CPU")
            src = b.get("source_unit_ids")
            if (not isinstance(src, tuple) or any(isinstance(u, bool) or not isinstance(u, int) or u < 0 for u in src)
                    or list(src) != sorted(set(src))):
                raise ValueError("block source_unit_ids must be a sorted tuple of unique non-negative ints")
            ids = set(src)
            if not set(torch.unique(uids).tolist()) <= ids:
                raise ValueError("block unit_ids must be a subset of its source_unit_ids")
            if ids & seen:  # source units (incl. fully pruned ones) must be disjoint across blocks
                raise ValueError(f"unit ids {sorted(ids & seen)[:5]} appear in more than one block")
            seen |= ids
            lens.append(lengths)
        sink, n_lh = self.sink_len, n_l * n_h
        total_len = sink + torch.stack(lens).sum(dim=0)  # [L, H] long CPU
        pad_len = int(total_len.max())
        use_rel_pos = bool(preserve_positions)
        orig_pos_end = sink + sum(int(b["orig_body_len"]) for b in blocks)
        if use_rel_pos:
            for b, lengths in zip(blocks, lens):
                rp = b.get("rel_pos")
                total = int(lengths.sum())
                if (rp is None or not torch.is_tensor(rp) or rp.layout != torch.strided
                        or rp.dtype not in (torch.int16, torch.int32, torch.int64)
                        or tuple(rp.shape) != (total,) or rp.device.type != "cpu"):
                    raise ValueError("preserve_positions=True requires CPU integer block rel_pos [total_rows]")
                if total and (int(rp.min()) < 0 or int(rp.max()) >= int(b["orig_body_len"])):
                    raise ValueError("block rel_pos out of [0, orig_body_len)")
        self._check_seq_limit(orig_pos_end if use_rel_pos else pad_len)
        use_bias = any(b.get("beta") is not None for b in blocks)
        with torch.inference_mode():
            k_pre = torch.zeros((n_lh, pad_len, d), dtype=torch.float32, device=dev)
            v_pad = torch.zeros((n_lh, pad_len, d), dtype=self.dtype, device=dev)
            bias = torch.zeros((n_lh, pad_len), dtype=torch.float32, device=dev) if use_bias else None
            uid_pad = torch.full((n_lh, pad_len), -1, dtype=torch.int32)
            pos_pad = torch.zeros((n_lh, pad_len), dtype=torch.long) if use_rel_pos else None
            off = torch.full((n_lh,), sink, dtype=torch.long)
            orig_off = sink
            for b, lengths in zip(blocks, lens):  # loop over blocks only; rows scatter in one shot
                lf = lengths.reshape(-1)
                n_rows = int(lf.sum())
                head = torch.repeat_interleave(torch.arange(n_lh), lf)
                slot = torch.arange(n_rows) - (torch.cumsum(lf, 0) - lf)[head] + off[head]
                head_d, slot_d = head.to(dev), slot.to(dev)
                k_pre[head_d, slot_d] = _dequant_rows(b["k_q"], b["k_s"], torch.float32, dev)
                v_pad[head_d, slot_d] = _dequant_rows(b["v_q"], b["v_s"], self.dtype, dev)
                uid_pad[head, slot] = b["unit_ids"].to(torch.int32)
                if pos_pad is not None:
                    pos_pad[head, slot] = orig_off + b["rel_pos"].to(torch.long)
                if bias is not None and b.get("beta") is not None:
                    bias[head_d, slot_d] = b["beta"].to(device=dev, dtype=torch.float32)
                off += lf
                orig_off += int(b["orig_body_len"])
                del head_d, slot_d
            k_pre = k_pre.view(n_l, n_h, pad_len, d)
            v_pad = v_pad.view(n_l, n_h, pad_len, d)
            k_pad = torch.empty((n_l, n_h, pad_len, d), dtype=self.dtype, device=dev)
            k_pad[:, :, :sink] = self._sink_k.to(device=dev, dtype=self.dtype)
            v_pad[:, :, :sink] = self._sink_v.to(device=dev, dtype=self.dtype)
            if pad_len > sink:
                if pos_pad is not None:
                    cos_all, sin_all = self._rotary_cos_sin(torch.arange(orig_pos_end))
                    c_tab = cos_all[0].to(dev).float()
                    s_tab = sin_all[0].to(dev).float()
                    pos_body = pos_pad.view(n_l, n_h, pad_len)[:, :, sink:].to(dev)
                    for l_i in range(n_l):  # per-layer gather keeps peak temp at [H, pad_len-sink, d] (~10 MiB)
                        p_l = pos_body[l_i]
                        kf_l = k_pre[l_i, :, sink:]
                        k_pad[l_i, :, sink:] = ((kf_l * c_tab[p_l]) + (_rotate_half(kf_l) * s_tab[p_l])).to(self.dtype)
                    del pos_body, c_tab, s_tab, kf_l, p_l
                else:
                    cos, sin = self._rotary_cos_sin(torch.arange(sink, pad_len))
                    k_pad[:, :, sink:] = _apply_rope_k_fp32(k_pre[:, :, sink:], cos.to(dev), sin.to(dev)).to(self.dtype)
            del k_pre
            vis = torch.arange(pad_len, device=dev).view(1, 1, -1) < total_len.to(dev).unsqueeze(-1)
        return ((k_pad.contiguous(), v_pad.contiguous(), pad_len), vis,
                None if bias is None else bias.view(n_l, n_h, pad_len), uid_pad.view(n_l, n_h, pad_len))

    def attribute_units_from_attention(
        self, attn_scores: Any, unit_id_pad: Any, head_weights: Any | None = None, *, reduce: str = "sum"
    ) -> dict[int, float]:
        """Zero-training pointer attribution from recorded attention (`record_kv_attention(respect_kv_mask=True)`).

        `attn_scores` [L, H_kv, pad_len] (or the recorder's per-layer list), `unit_id_pad` [L, H_kv, pad_len]
        (-1 = no unit), `head_weights` [L, H_kv] >= 0 (default 1; e.g. kept slots per head, which up-weights
        the retrieval heads a global KVzip budget favours). score(u) = sum_{l,h} w[l,h] * agg_{slots of u}
        attn[l, h, slot] with agg = sum (`reduce="sum"`) or max (`reduce="max"`, length-robust). Returns
        {unit_id: score} sorted by descending score (ties: ascending unit id); units with no slot are absent.
        """
        import torch

        if reduce not in ("sum", "max"):
            raise ValueError("reduce must be 'sum' or 'max'")
        if isinstance(attn_scores, (list, tuple)):
            if any(a is None for a in attn_scores):
                raise ValueError("attention was not recorded for every layer")
            attn_scores = torch.stack(list(attn_scores))
        att = torch.as_tensor(attn_scores).detach().to(device="cpu", dtype=torch.float32)
        uid = torch.as_tensor(unit_id_pad).to(device="cpu", dtype=torch.long)
        if att.ndim != 3 or tuple(att.shape) != tuple(uid.shape):
            raise ValueError(f"attn_scores {tuple(att.shape)} and unit_id_pad {tuple(uid.shape)} must match [L, H, T]")
        if not bool(torch.isfinite(att).all()) or bool((att < 0).any()):
            raise ValueError("attn_scores must be finite and >= 0")
        n_l, n_h, _ = att.shape
        hw = torch.ones((n_l, n_h)) if head_weights is None else torch.as_tensor(head_weights).to("cpu", torch.float32)
        if tuple(hw.shape) != (n_l, n_h) or not bool(torch.isfinite(hw).all()) or bool((hw < 0).any()):
            raise ValueError(f"head_weights must be finite, >= 0, [{n_l}, {n_h}]")
        valid = uid >= 0
        if not bool(valid.any()):
            return {}
        ids, inv = torch.unique(uid[valid], return_inverse=True)
        n_u = int(ids.numel())
        if reduce == "sum":
            score = torch.zeros(n_u, dtype=torch.float64).index_add_(
                0, inv, (att * hw.unsqueeze(-1))[valid].double())
        else:
            head = torch.arange(n_l * n_h).view(n_l, n_h, 1).expand_as(uid)[valid]
            per_head = torch.zeros(n_l * n_h * n_u, dtype=torch.float64).scatter_reduce_(
                0, head * n_u + inv, att[valid].double(), reduce="amax", include_self=True)
            score = (per_head.view(n_l * n_h, n_u) * hw.reshape(-1, 1).double()).sum(dim=0)
        order = torch.argsort(-score, stable=True)
        return {int(ids[i]): float(score[i]) for i in order.tolist()}

    def exact_corpus_bank_with_surprisal(
        self, texts: Sequence[str], *, max_total_tokens: int = 4096, lm_head_chunk: int = 128,
        checkpoint_fn: Any = None,
    ) -> tuple[tuple[Any, Any, int], Any, Any]:
        """`exact_corpus_bank` plus free token self-surprisal from the same prefill.

        surp[t] = -log p(token_t | tokens_<t) as fp32 CPU [n_tokens] (surp[0] = 0). lm_head runs on
        `lm_head_chunk` rows at a time, so no [1, T, V] logits tensor is ever allocated; surprisal
        stays on device and is copied to CPU once at the end. Returns ((k, v, n_tokens), surp, cpu_ids).
        """
        import torch
        import torch.nn.functional as F

        if isinstance(lm_head_chunk, bool) or not isinstance(lm_head_chunk, int) or lm_head_chunk < 1:
            raise ValueError("lm_head_chunk must be a positive integer")
        cpu_ids = self.strict_exact_prefix_ids(texts, max_total_tokens=max_total_tokens)
        n_tokens = int(cpu_ids.shape[1])
        joint = cpu_ids.to(device=self.device)
        positions = torch.arange(n_tokens, dtype=torch.long, device=self.device).unsqueeze(0)
        surp = torch.zeros(n_tokens, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            out = self.model.model(
                input_ids=joint,
                attention_mask=None,
                position_ids=positions,
                cache_position=positions[0],
                use_cache=True,
            )
            hidden = out.last_hidden_state[0, :-1, :]
            for s in range(0, n_tokens - 1, lm_head_chunk):
                e = min(s + lm_head_chunk, n_tokens - 1)
                logits = self.model.lm_head(hidden[s:e]).float()
                surp[s + 1 : e + 1] = F.cross_entropy(logits, joint[0, s + 1 : e + 1], reduction="none")
                del logits
                if checkpoint_fn is not None:
                    if str(self.device).startswith("cuda"):
                        torch.cuda.synchronize()
                    checkpoint_fn("surprisal_lm_head")
            k, v = self._stack_cache(out.past_key_values)
            del out, hidden
            surp_cpu = surp.cpu()
            del surp
        return (k.contiguous(), v.contiguous(), n_tokens), surp_cpu, cpu_ids

    def score_kvzip_attention(
        self,
        bank: tuple[Any, Any, int],
        *,
        corpus_ids: Any | None = None,
        prompt: str = "Repeat all records above verbatim:\n",
        repeat_chunk: int = 128,
        checkpoint_fn: Any = None,
        max_total_tokens: int | None = None,
        surprisal: Any | None = None,
    ) -> Any:
        """Query-blind KVzip-style slot importance: [n_layers, n_kv_heads, mem_len] fp32 CPU.

        Feeds `prompt` (+ the corpus body `corpus_ids[:, sink_len:]` teacher-forced, when given) onto
        a clone of `bank` in `repeat_chunk` chunks, recording the max attention every memory slot
        receives from any probe query. The bank itself is never modified.

        With `surprisal` ([mem_len] fp32, from `exact_corpus_bank_with_surprisal`; needs `corpus_ids`),
        the SAME pass also records info-weighted scores: the probe query at index p_len - 1 + k (which
        predicts corpus token sink_len + k) is weighted by surprisal[sink_len + k].clamp(min=0); every
        other probe query has weight 0. Returns (unweighted, weighted), both [L, H_kv, mem_len] fp32 CPU.
        """
        import torch

        if isinstance(repeat_chunk, bool) or not isinstance(repeat_chunk, int) or repeat_chunk < 1:
            raise ValueError("repeat_chunk must be a positive integer")
        mem_in = int(bank[2])
        probe = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
        p_len = int(probe.shape[1])
        probe_w = None
        if corpus_ids is not None and tuple(corpus_ids.shape) != (1, mem_in):
            raise ValueError(f"corpus_ids must have shape (1, {mem_in}), got {tuple(corpus_ids.shape)}")
        if surprisal is not None:
            if corpus_ids is None:
                raise ValueError("surprisal weighting requires corpus_ids")
            if tuple(surprisal.shape) != (mem_in,):
                raise ValueError(f"surprisal {tuple(surprisal.shape)} must cover the bank's {mem_in} tokens")
            if p_len < 1 or mem_in <= self.sink_len:
                raise ValueError("surprisal weighting needs a non-empty prompt and corpus body")
            body_surp = surprisal[self.sink_len : mem_in].float()
            if not bool(torch.isfinite(body_surp).all()):
                raise ValueError("surprisal contains non-finite values")
        if corpus_ids is not None:
            probe = torch.cat([probe, corpus_ids[:, self.sink_len :].to(device=probe.device, dtype=probe.dtype)], dim=1)
        probe_len = int(probe.shape[1])
        if probe_len == 0:
            raise ValueError("empty KVzip probe")
        self._check_seq_limit(mem_in + probe_len, max_total_tokens)
        if surprisal is not None:  # causal shift: query p_len - 1 + k predicts corpus token sink_len + k
            body_len = mem_in - self.sink_len
            probe_w = torch.zeros(probe_len, dtype=torch.float32)
            probe_w[p_len - 1 : p_len - 1 + body_len] = body_surp.clamp(min=0.0)
            probe_w = probe_w.to(self.device)
        probe = probe.to(self.device)
        wacc = state = None
        with torch.inference_mode():
            cache = self._build_dynamic_cache(bank[0], bank[1])
            cur = mem_in
            with self.record_kv_attention(mem_in, track_weighted=probe_w is not None) as rec:
                acc, wacc, state = rec if probe_w is not None else (rec, None, None)
                for s in range(0, probe_len, repeat_chunk):
                    chunk = probe[:, s : s + repeat_chunk]
                    n = int(chunk.shape[1])
                    if state is not None:
                        state.q_weights = probe_w[s : s + n]
                    cache_positions = torch.arange(cur, cur + n, dtype=torch.long, device=self.device)
                    out = self.model.model(  # unpadded chunk: no all-ones mask (avoids a mask-builder host sync)
                        input_ids=chunk,
                        attention_mask=None,
                        position_ids=cache_positions.unsqueeze(0),
                        cache_position=cache_positions,
                        past_key_values=cache,
                        use_cache=True,
                    )
                    cache = out.past_key_values
                    cur += n
                    if checkpoint_fn is not None:
                        if str(self.device).startswith("cuda"):
                            torch.cuda.synchronize()
                        checkpoint_fn("kvzip_score")
            if any(a is None for a in acc) or (wacc is not None and any(a is None for a in wacc)):
                raise RuntimeError("KVzip scoring did not reach every layer")
            del cache, out  # free the probe cache before the CPU copy of the scores
            scores = torch.stack(acc, dim=0).cpu()
            del acc
            if wacc is None:
                return scores
            state.q_weights = None
            wscores = torch.stack(wacc, dim=0).cpu()
            del wacc, state, probe_w
        return scores, wscores

    def _check_seq_limit(self, total_len: int, max_total_tokens: int | None = None) -> None:
        """Refuse (before any cache clone) a continuation past the caller budget or the model position limit."""
        if max_total_tokens is not None and total_len > int(max_total_tokens):
            raise ValueError(f"Sequence overflow: {total_len} tokens exceed max_total_tokens={int(max_total_tokens)}")
        model_limit = getattr(getattr(self.model, "config", None), "max_position_embeddings", None)
        if model_limit is not None and total_len > int(model_limit):
            raise ValueError(
                f"Sequence overflow: {total_len} tokens exceed model max_position_embeddings={int(model_limit)}"
            )

    def continue_from_bank(
        self, bank: tuple[Any, Any, int], *, input_ids: Any = None, inputs_embeds: Any = None,
        max_total_tokens: int | None = None,
    ) -> tuple[Any, Any, int, Any]:
        """Append ids OR embeds to a clone of `bank`; returns (k, v, new_len, last-row fp32 logits)."""
        import torch

        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("pass exactly one of input_ids or inputs_embeds")
        n_new = int(input_ids.shape[1] if input_ids is not None else inputs_embeds.shape[1])
        mem_len = int(bank[2])
        new_len = mem_len + n_new
        self._check_seq_limit(new_len, max_total_tokens)
        cache_positions = torch.arange(mem_len, new_len, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            cache = self._build_dynamic_cache(bank[0], bank[1])
            out = self.model.model(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=torch.ones((1, new_len), dtype=torch.long, device=self.device),
                position_ids=cache_positions.unsqueeze(0),
                cache_position=cache_positions,
                past_key_values=cache,
                use_cache=True,
            )
            last_logits = self.model.lm_head(out.last_hidden_state[:, -1:, :])[0, 0].float()
            k, v = self._stack_cache(out.past_key_values)
        return k.contiguous(), v.contiguous(), new_len, last_logits

    def verify_inputs_embeds_parity(
        self, bank: tuple[Any, Any, int], probe_text: str = "Question: test\nShort answer:"
    ) -> dict[str, Any]:
        """Gate: appending token IDs vs their input embeddings must give the same KV and logits."""
        import torch

        ids = self.tokenizer(probe_text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        mem_in = int(bank[2])
        k1, v1, n1, l1 = self.continue_from_bank(bank, input_ids=ids)
        shape1 = tuple(k1.shape)
        # Copy only the small appended probe slice to CPU and release full GPU continuation bank before pass 2.
        k1_new = k1[:, :, mem_in:, :].detach().cpu()
        v1_new = v1[:, :, mem_in:, :].detach().cpu()
        l1_cpu = l1.detach().cpu()
        del k1, v1, l1
        with torch.inference_mode():
            embeds = self.model.get_input_embeddings()(ids)
        k2, v2, n2, l2 = self.continue_from_bank(bank, inputs_embeds=embeds)
        len_match = n1 == n2 and shape1 == tuple(k2.shape)
        if len_match:
            kv_diff = float(max((k1_new - k2[:, :, mem_in:, :].detach().cpu()).abs().max(),
                                (v1_new - v2[:, :, mem_in:, :].detach().cpu()).abs().max()))
        else:
            kv_diff = float("inf")
        l2_cpu = l2.detach().cpu()
        del k2, v2, l2
        logit_diff = float((l1_cpu - l2_cpu).abs().max())
        top1 = bool(int(l1_cpu.argmax()) == int(l2_cpu.argmax()))
        return {
            "len_match": bool(len_match),
            "kv_max_abs_diff": kv_diff,
            "logit_max_abs_diff": logit_diff,
            "top1_match": top1,
            "passed": bool(len_match and top1 and kv_diff <= 1e-2 and logit_diff <= 5e-2),
        }

    def consolidate_bank(
        self,
        bank: tuple[Any, Any, int],
        writer_prompt: str,
        *,
        mode: str = "soft",
        n_steps: int = 24,
        temperature: float = 0.7,
        top_k: int = 64,
        replay_embeds: Any = None,
        checkpoint_fn: Any = None,
        max_total_tokens: int | None = None,
    ) -> tuple[tuple[Any, Any, int], dict[str, Any]]:
        """Append writer prompt + exactly n_steps consolidation positions to a clone of bank.

        soft: each step feeds the temperature/top-k convex combination of input embeddings
        (recorded as a [1, n_steps, H] CPU tensor). discrete: greedy tokens. neutral: zero input
        embeddings at every suffix position. They still attend to C and form target-conditioned
        deeper-layer K/V; this is a neutral-input continuation control, not a no-computation or
        no-position-effect control. replay feeds given embeds in one batched prefill. Special/chat
        control tokens are masked, so no mode can terminate early.
        """
        import torch

        if mode == "inert":  # compatibility alias; this arm is not computationally inert
            mode = "neutral"
        if mode not in ("soft", "discrete", "neutral", "replay"):
            raise ValueError(f"mode must be soft|discrete|neutral|replay, got {mode!r}")
        if int(n_steps) < 1 or not float(temperature) > 0.0 or int(top_k) < 1:
            raise ValueError("need n_steps >= 1, temperature > 0, top_k >= 1")
        n_steps = int(n_steps)
        w_ids = self.tokenizer(writer_prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        n_w = int(w_ids.shape[1])
        if n_w == 0:
            raise ValueError("writer_prompt tokenizes to nothing")
        if mode == "replay":
            if replay_embeds is None or tuple(replay_embeds.shape) != (1, n_steps, self.hidden_size):
                got = None if replay_embeds is None else tuple(replay_embeds.shape)
                raise ValueError(f"replay_embeds must be [1, {n_steps}, {self.hidden_size}], got {got}")
        mem_in = int(bank[2])
        self._check_seq_limit(mem_in + n_w + n_steps, max_total_tokens)
        meta: dict[str, Any] = {"mode": mode, "n_steps": n_steps, "writer_tokens": n_w, "mem_len_in": mem_in}

        def _step(cache: Any, cur: int, n: int, **inp: Any) -> Any:
            # 1-token cached steps need no mask (avoids the per-token padding-mask host sync).
            mask = None if n == 1 else torch.ones((1, cur + n), dtype=torch.long, device=self.device)
            cache_positions = torch.arange(cur, cur + n, dtype=torch.long, device=self.device)
            return self.model.model(
                **inp,
                attention_mask=mask,
                position_ids=cache_positions.unsqueeze(0),
                cache_position=cache_positions,
                past_key_values=cache,
                use_cache=True,
            )

        with torch.inference_mode():
            cache = self._build_dynamic_cache(bank[0], bank[1])
            cur_len = mem_in
            out = _step(cache, cur_len, n_w, input_ids=w_ids)
            cache = out.past_key_values
            cur_len += n_w
            if mode in ("soft", "discrete"):
                emb_weight = self.model.get_input_embeddings().weight
                vocab_rows = int(emb_weight.shape[0])
                # Special/EOS/chat-control/added tokens + lm_head padding rows beyond the tokenizer.
                tok = self.tokenizer
                bad = {int(i) for i in (getattr(tok, "all_special_ids", None) or ())} | {int(i) for i in self.stop_ids}
                if tok.eos_token_id is not None:
                    bad.add(int(tok.eos_token_id))
                for name in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
                    tid = tok.convert_tokens_to_ids(name)
                    if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", None):
                        bad.add(tid)
                bad |= {int(i) for i in (getattr(tok, "added_tokens_decoder", None) or {})}
                bad |= set(range(len(tok), vocab_rows))
                neg = torch.zeros(vocab_rows, dtype=torch.float32, device=self.device)
                neg[torch.tensor(sorted(i for i in bad if 0 <= i < vocab_rows), dtype=torch.long, device=self.device)] = float("-inf")
                meta["disallowed_ids"] = int(torch.isinf(neg).sum())
                k_eff = min(int(top_k), vocab_rows)
                embs: list[Any] = []
                emitted: list[Any] = []
                for s_i in range(n_steps):
                    logits = self.model.lm_head(out.last_hidden_state[:, -1:, :])[0, 0].float() + neg
                    if mode == "soft":
                        top_v, top_i = logits.topk(k_eff)
                        probs = torch.softmax(top_v / float(temperature), dim=-1)
                        e_t = (probs @ emb_weight[top_i].float()).to(self.dtype)
                        embs.append(e_t)
                        out = _step(cache, cur_len, 1, inputs_embeds=e_t.view(1, 1, -1))
                    else:
                        tok_id = logits.argmax().view(1, 1)
                        emitted.append(tok_id)
                        out = _step(cache, cur_len, 1, input_ids=tok_id)
                    cache = out.past_key_values
                    cur_len += 1
                    if checkpoint_fn is not None and (s_i + 1) % 4 == 0:
                        if str(self.device).startswith("cuda"):
                            torch.cuda.synchronize()
                        checkpoint_fn(f"consolidate_{mode}")
                if mode == "soft":
                    meta["recorded_embeds"] = torch.stack(embs, dim=0).unsqueeze(0).detach().cpu()
                else:
                    ids_list = torch.cat(emitted, dim=1)[0].cpu().tolist()
                    meta["emitted_ids"] = ids_list
                    meta["discrete_text"] = self.tokenizer.decode(ids_list, skip_special_tokens=False)
            elif mode == "neutral":
                neutral = torch.zeros((1, n_steps, self.hidden_size), dtype=self.dtype, device=self.device)
                meta["neutral_input_rms"] = 0.0
                cache = _step(cache, cur_len, n_steps, inputs_embeds=neutral).past_key_values
                cur_len += n_steps
            else:
                emb = replay_embeds.to(device=self.device, dtype=self.dtype)
                cache = _step(cache, cur_len, n_steps, inputs_embeds=emb).past_key_values
                cur_len += n_steps
            k, v = self._stack_cache(cache)
        meta["mem_len_out"] = cur_len
        return (k.contiguous(), v.contiguous(), cur_len), meta

    # ----------------------------------------------------------------------- CacheBlend-lite

    def _check_refresh_arch(self) -> None:
        cfg = self.model.config
        if getattr(cfg, "model_type", None) != "qwen3":
            raise NotImplementedError(f"latent refresh implements Qwen3 layers only, got {cfg.model_type!r}")
        if getattr(cfg, "use_sliding_window", False) or any(
            t != "full_attention" for t in (getattr(cfg, "layer_types", None) or ())
        ):
            raise NotImplementedError("latent refresh requires full attention in every layer")

    def _qkv(
        self, layer: Any, h: Any, pos: Any, *, cos_sin: tuple[Any, Any] | None = None, need_q: bool = True
    ) -> tuple[Any, Any, Any]:
        """Qwen3 q/k/v for hidden rows `h` [1, n, hidden] at absolute positions `pos` [n].

        Mirrors Qwen3Attention: per-head RMS q/k norm, bf16 RoPE. Returns q [1, Hq, n, D]
        (None when `need_q=False`) and k, v [Hkv, n, D]. `cos_sin` = precomputed
        `rotary_emb(x_bf16, pos.unsqueeze(0))` for exactly these positions (reused across layers).
        """
        attn = layer.self_attn
        n = int(h.shape[1])
        x = layer.input_layernorm(h)
        k = attn.k_norm(attn.k_proj(x).view(1, n, -1, self.head_dim)).transpose(1, 2)
        v = attn.v_proj(x).view(1, n, -1, self.head_dim).transpose(1, 2)
        cos, sin = cos_sin if cos_sin is not None else self.model.model.rotary_emb(v, pos.unsqueeze(0))
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        k = (k * c) + (_rotate_half(k) * s)
        if not need_q:
            return None, k[0], v[0]
        q = attn.q_norm(attn.q_proj(x).view(1, n, -1, self.head_dim)).transpose(1, 2)
        q = (q * c) + (_rotate_half(q) * s)
        return q, k[0], v[0]

    def _attn_received(self, mid_hidden: Mapping[int, Any], pkv: Any, total_len: int) -> Any:
        """Mean attention each unit token receives from later unit tokens (see `encode_unit`)."""
        import torch

        if not mid_hidden:
            raise RuntimeError("attn_received salience needs at least one middle-layer capture")
        start = self.sink_len
        n_u = total_len - start
        pos = torch.arange(start, total_len, dtype=torch.long, device=self.device)
        later = torch.ones((n_u, n_u), dtype=torch.bool, device=self.device).tril(diagonal=-1)  # [query i, key j]: i > j
        n_later = later.sum(dim=0).clamp(min=1).float()
        acc = torch.zeros(n_u, dtype=torch.float32, device=self.device)
        for l_i, hs in mid_hidden.items():
            layer = self.model.model.layers[l_i]
            q, _, _ = self._qkv(layer, hs[:, start:], pos)  # [1, Hq, n_u, D]
            k_all = _extract_cache_layer_kv(pkv, l_i)[0][0]  # [Hkv, T, D] post-RoPE
            k_all = k_all.repeat_interleave(int(q.shape[1]) // int(k_all.shape[0]), dim=0)
            scores = torch.einsum("hid,hjd->hij", q[0].float(), k_all.float()) * float(layer.self_attn.scaling)
            causal = torch.arange(total_len, device=self.device).view(1, -1) <= pos.view(-1, 1)
            probs = scores.masked_fill(~causal, float("-inf")).softmax(dim=-1)[:, :, start:]  # [Hq, n_u, n_u]
            acc += (probs * later).sum(dim=1).mean(dim=0) / n_later
        return (acc / len(mid_hidden)).contiguous()

    def _attend_mlp(
        self, layer: Any, h: Any, q: Any, pos: Any, k_l: Any, v_l: Any, *, mask: Any | None = None
    ) -> Any:
        """Attention of rows at `pos` over the full composed layer K/V, then MLP.

        `mask` (bool [1, 1, n, k_len], True = may attend) overrides the default causal mask.
        """
        import torch
        import torch.nn.functional as F

        attn = layer.self_attn
        n = int(h.shape[1])
        if mask is None:
            key_pos = torch.arange(int(k_l.shape[1]), device=pos.device)
            mask = (key_pos.unsqueeze(0) <= pos.unsqueeze(1)).view(1, 1, n, -1)
        use_gqa = int(q.shape[1]) != int(k_l.shape[0])
        if q.is_cuda:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                o = F.scaled_dot_product_attention(
                    q, k_l.unsqueeze(0), v_l.unsqueeze(0), attn_mask=mask, scale=attn.scaling, enable_gqa=use_gqa
                )
        else:
            o = F.scaled_dot_product_attention(
                q, k_l.unsqueeze(0), v_l.unsqueeze(0), attn_mask=mask, scale=attn.scaling, enable_gqa=use_gqa
            )
        h = h + attn.o_proj(o.transpose(1, 2).reshape(1, n, -1))
        return h + layer.mlp(layer.post_attention_layernorm(h))

    def compose_bank_refreshed(
        self,
        units: Sequence[PackedUnitKV],
        *,
        l0: int,
        r: float,
        selection: str = "kv_delta",
        seed: int = 0,
        use_packed_int8: bool = True,
    ) -> tuple[tuple[Any, Any, int], dict[str, Any]]:
        """Latent-only CacheBlend-lite over an independently composed bank (query-independent).

        1. Compose the independent bank (packed INT8 by default).
        2. Re-run decoder layer `l0` for every token of chunks 2..k from its stored bf16 input
           hidden state, attending causally across ALL chunks via the bank's own layer-`l0` K/V.
        3. Score each token by ||K_new - K_bank|| at layer `l0 + 1` (the first layer whose K/V
           can see cross-chunk context) and keep the top `r` fraction (`selection="random"`
           is the matched control with the same count).
        4. Recompute layers `l0+1 .. L-1` for the selected tokens only, writing their fresh
           K/V into the bank; every other slot stays as composed.

        Invariants: r=0 returns the independent bank bit-for-bit; chunk 1 is never touched
        (its encode context is the sink, identical to the bank); with l0=0 and r=1 the result
        reproduces a joint prefill up to bf16/RoPE rounding (`verify_refresh_parity`).
        """
        import torch

        if not 0.0 <= float(r) <= 1.0:
            raise ValueError(f"r must be in [0, 1], got {r}")
        if selection not in ("kv_delta", "random"):
            raise ValueError(f"selection must be 'kv_delta' or 'random', got {selection!r}")
        if not 0 <= int(l0) <= self.n_layers - 2:
            raise ValueError(f"l0 must be in [0, {self.n_layers - 2}], got {l0}")
        l0 = int(l0)
        t0 = time.perf_counter()
        base_k, base_v, mem_len = self.compose_bank(units, use_packed_int8=use_packed_int8)
        start = self.sink_len + (units[0].n_slots if units else 0)
        n_cand = mem_len - start
        info: dict[str, Any] = {
            "l0": l0,
            "r": float(r),
            "selection": selection,
            "n_candidates": n_cand,
            "n_selected": 0,
        }
        if n_cand <= 0 or float(r) == 0.0:
            info["seconds"] = round(time.perf_counter() - t0, 4)
            return (base_k, base_v, mem_len), info

        self._check_refresh_arch()
        missing = [u.unit_key for u in units[1:] if l0 not in u.hidden]
        if missing:
            raise ValueError(f"units lack layer-{l0} hidden capture: {missing[:5]}")
        n_sel = n_cand if float(r) >= 1.0 else min(n_cand, max(1, int(round(float(r) * n_cand))))
        layers = self.model.model.layers

        with torch.inference_mode():
            k_out = base_k.clone()
            v_out = base_v.clone()
            pos = torch.arange(start, mem_len, dtype=torch.long, device=self.device)
            h = torch.cat([u.hidden[l0] for u in units[1:]], dim=0).to(self.device, self.dtype).unsqueeze(0)
            if int(h.shape[1]) != n_cand:
                raise ValueError(f"hidden rows {int(h.shape[1])} != composed slots {n_cand}")

            q, _, _ = self._qkv(layers[l0], h, pos)
            h = self._attend_mlp(layers[l0], h, q, pos, k_out[l0], v_out[l0])

            _, k_next, _ = self._qkv(layers[l0 + 1], h, pos, need_q=False)
            delta = (k_next.float() - base_k[l0 + 1][:, start:].float()).norm(dim=(0, 2))  # [N]
            if selection == "kv_delta":
                sel = torch.topk(delta, k=n_sel).indices.sort().values
            else:
                gen = torch.Generator(device="cpu").manual_seed(int(seed))
                sel = torch.randperm(n_cand, generator=gen)[:n_sel].sort().values.to(self.device)

            h = h[:, sel]
            pos_sel = pos[sel]
            cos_sin = self.model.model.rotary_emb(k_out[0:1, :, : int(pos_sel.numel())], pos_sel.unsqueeze(0))
            for j in range(l0 + 1, self.n_layers):
                q, k_new, v_new = self._qkv(layers[j], h, pos_sel, cos_sin=cos_sin, need_q=j < self.n_layers - 1)
                k_out[j][:, pos_sel] = k_new
                v_out[j][:, pos_sel] = v_new
                if j < self.n_layers - 1:
                    h = self._attend_mlp(layers[j], h, q, pos_sel, k_out[j], v_out[j])

            stats = torch.stack([delta.mean(), delta[sel].mean()]).tolist()
        info.update(
            n_selected=n_sel,
            delta_k_mean=round(stats[0], 5),
            delta_k_selected_mean=round(stats[1], 5),
            seconds=round(time.perf_counter() - t0, 4),
        )
        return (k_out.contiguous(), v_out.contiguous(), mem_len), info

    def compose_bank_from_checkpoint(
        self,
        units: Sequence[PackedUnitKV],
        *,
        l0: int | None = None,
        block_local: bool = False,
        use_packed_int8: bool = True,
        max_composed_tokens: int = 2048,
        checkpoint_fn: Callable[[str], None] | None = None,
        pace_every_layers: int = 6,
    ) -> tuple[tuple[Any, Any, int], dict[str, Any]]:
        """Compose a full-depth bank from layer-l0 checkpoints (query-independent).

        Fails closed (`ValueError`) before any allocation when sink + unit slots exceed
        `max_composed_tokens`. `checkpoint_fn(label)` (thermal pacing) runs every
        `pace_every_layers` recomputed layers, starting at layer l0.

        Layers [0, l0) come from the stored Pre-RoPE K/V (FP32 forward RoPE at composed
        positions). Layers l0..L-1 are recomputed for every unit token from its stored bf16
        `hidden[l0]`, attending over the sink plus either all earlier slots (`block_local=False`:
        a joint prefill from layer l0 on) or only the token's own unit (`block_local=True`:
        every unit is isolated, so its K/V never depend on another unit's contents).

        Accepts checkpoint-only units (`checkpoint_l0 == l0`) and full units carrying
        `hidden[l0]` (their K/V are sliced to [:l0]; deeper stored layers are ignored).
        """
        import torch

        t0 = time.perf_counter()
        if not units:
            info = {"l0": None if l0 is None else int(l0), "block_local": bool(block_local), "n_units": 0, "n_slots": 0,
                    "seconds": round(time.perf_counter() - t0, 4)}
            return (self._sink_k.clone(), self._sink_v.clone(), self.sink_len), info
        if l0 is None:
            found = {u.checkpoint_l0 for u in units}
            if len(found) != 1 or None in found:
                raise ValueError(f"cannot infer l0 from unit checkpoint_l0 values {sorted(map(str, found))}")
            l0 = found.pop()
        l0 = int(l0)
        if not 1 <= l0 <= self.n_layers - 2:
            raise ValueError(f"l0 must be in [1, {self.n_layers - 2}], got {l0}")
        self._check_refresh_arch()
        for u in units:
            if u.checkpoint_l0 is not None and int(u.checkpoint_l0) != l0:
                raise ValueError(f"unit {u.unit_key!r} is a layer-{u.checkpoint_l0} checkpoint, not layer {l0}")
            if u.full_n_layers is not None and int(u.full_n_layers) != self.n_layers:
                raise ValueError(f"unit {u.unit_key!r} was encoded for {u.full_n_layers} layers, reader has {self.n_layers}")
            if l0 not in u.hidden:
                raise ValueError(f"unit {u.unit_key!r} lacks layer-{l0} hidden capture")
            if int(u.k_q.shape[0]) < l0:
                raise ValueError(f"unit {u.unit_key!r} stores {int(u.k_q.shape[0])} K/V layers < l0={l0}")
            if int(u.hidden[l0].shape[0]) != u.n_slots:
                raise ValueError(f"unit {u.unit_key!r} hidden rows {int(u.hidden[l0].shape[0])} != n_slots {u.n_slots}")
        layers = self.model.model.layers
        sink = self.sink_len
        planned = sink + sum(int(u.n_slots) for u in units)
        if planned > int(max_composed_tokens):
            raise ValueError(f"composed bank of {planned} tokens exceeds max_composed_tokens={int(max_composed_tokens)}")
        pace_every = max(1, int(pace_every_layers))

        with torch.inference_mode():
            if use_packed_int8:
                m_u = sum(int(u.k_q.shape[2]) for u in units)
            else:
                for u in units:
                    if u.k_bf16 is None or u.v_bf16 is None:
                        raise ValueError(f"unit {u.unit_key!r} has no BF16 reference K/V")
                m_u = sum(int(u.k_bf16.shape[2]) for u in units)
            mem_len = sink + m_u
            if mem_len != planned:
                raise ValueError(f"stored K/V slots {m_u} != declared unit slots {planned - sink}")

            shape = (self.n_layers, self.n_kv_heads, mem_len, self.head_dim)
            k_out = torch.empty(shape, dtype=self.dtype, device=self.device)
            v_out = torch.empty(shape, dtype=self.dtype, device=self.device)
            _copy_exact(self._sink_k, k_out[:, :, :sink])
            _copy_exact(self._sink_v, v_out[:, :, :sink])

            start = sink
            for u in units:
                if use_packed_int8:
                    k_src = _unpack_int8(u.k_q[:l0], u.k_s[:l0], self.dtype)
                    v_src = _unpack_int8(u.v_q[:l0], u.v_s[:l0], self.dtype)
                else:
                    k_src = u.k_bf16[:l0]
                    v_src = u.v_bf16[:l0]
                stop = start + int(k_src.shape[2])
                k_dst = k_out[:l0, :, start:stop]
                v_dst = v_out[:l0, :, start:stop]
                _copy_exact(k_src, k_dst)
                _copy_exact(v_src, v_dst)
                start = stop
            del k_src, v_src, k_dst, v_dst

            pos = torch.arange(sink, mem_len, dtype=torch.long, device=self.device)
            # One RoPE table for every layer: _qkv's own call would use the same bf16 dtype/positions.
            cos_n, sin_n = self.model.model.rotary_emb(k_out[0:1, :, sink:], pos.unsqueeze(0))
            cos_f = cos_n.float().unsqueeze(1)
            sin_f = sin_n.float().unsqueeze(1)
            for j in range(l0):
                slice_j = k_out[j : j + 1, :, sink:]
                xf = slice_j.float()
                rotated = ((xf * cos_f) + (_rotate_half(xf) * sin_f)).to(slice_j.dtype)
                _copy_exact(rotated, slice_j)
            # FP32 RoPE temporaries must be released before upper-layer recompute.
            del xf, rotated, cos_f, sin_f, slice_j

            key_pos = torch.arange(mem_len, device=self.device)
            causal = key_pos.unsqueeze(0) <= pos.unsqueeze(1)  # [m_u, mem_len]
            if block_local:
                q_uid = torch.cat(
                    [torch.full((u.n_slots,), i, dtype=torch.long, device=self.device) for i, u in enumerate(units)]
                )
                k_uid = torch.cat([torch.full((sink,), -1, dtype=torch.long, device=self.device), q_uid])
                key_is_sink = key_pos < sink
                attn_mask = (causal & (key_is_sink.unsqueeze(0) | (k_uid.unsqueeze(0) == q_uid.unsqueeze(1)))).view(
                    1, 1, m_u, -1
                )
            else:
                attn_mask = causal.view(1, 1, m_u, -1)

            h = torch.cat([u.hidden[l0] for u in units], dim=0).to(self.device, self.dtype).unsqueeze(0)
            cos_sin = (cos_n, sin_n)
            for j in range(l0, self.n_layers):
                if checkpoint_fn is not None and (j - l0) % pace_every == 0:
                    checkpoint_fn(f"ckpt_compose_l{j}")
                q, k_new, v_new = self._qkv(layers[j], h, pos, cos_sin=cos_sin, need_q=j < self.n_layers - 1)
                _copy_exact(k_new, k_out[j, :, sink:])
                _copy_exact(v_new, v_out[j, :, sink:])
                if j < self.n_layers - 1:
                    h = self._attend_mlp(layers[j], h, q, pos, k_out[j], v_out[j], mask=attn_mask)
        info = {"l0": l0, "block_local": bool(block_local), "n_units": len(units), "n_slots": m_u,
                "seconds": round(time.perf_counter() - t0, 4)}
        return (k_out.contiguous(), v_out.contiguous(), mem_len), info

    def verify_checkpoint_parity(
        self,
        texts: Sequence[str],
        query: str,
        *,
        l0: int = 2,
        max_length: int = 256,
        checkpoint_fn: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Launch gate for checkpoint-only persistence + `compose_bank_from_checkpoint`.

        - Early-stopped encode is bit-identical to the full encode on layers [0, l0) (packed INT8
          and BF16 reference K/V) and hidden[l0].
        - Byte accounting: full-depth packed bank (no hidden) vs checkpoint (layers [0, l0) + hidden).
        - Global checkpoint compose vs `compose_bank_refreshed(l0, r=1)` on units 2..k (K/V + logits;
          they differ only by bf16 rounding of the recomputed layer-l0 K/V).
        - Causal isolation: perturbing unit 0 (hidden[l0] + N(0,1), K/V sign flip) leaves unit 1's
          recomputed layers bit-identical under block_local and changes them under global attention.

        `checkpoint_fn(label)` (thermal pacing) runs between stages; intermediate banks are freed
        as soon as their comparisons finish.
        """
        import dataclasses
        import torch

        if len(texts) < 2:
            raise ValueError("checkpoint parity needs >= 2 units")
        l0 = int(l0)

        def _stage(label: str) -> None:
            if checkpoint_fn is not None:
                checkpoint_fn(f"ckpt_gate_{label}")

        def _finite(bank: tuple[Any, Any, int]) -> bool:
            return bool(torch.isfinite(bank[0]).all() and torch.isfinite(bank[1]).all())

        _stage("encode")
        full_units = [self.encode_unit(t, keep_bf16=True, max_length=max_length, capture_layers=(l0,)) for t in texts]
        ckpt_units = [self.encode_unit(t, keep_bf16=True, max_length=max_length, checkpoint_l0=l0) for t in texts]
        exact = all(
            torch.equal(c.k_q, f.k_q[:l0]) and torch.equal(c.k_s, f.k_s[:l0])
            and torch.equal(c.v_q, f.v_q[:l0]) and torch.equal(c.v_s, f.v_s[:l0])
            and torch.equal(c.hidden[l0], f.hidden[l0])
            for c, f in zip(ckpt_units, full_units)
        )
        bf16_exact = all(
            torch.equal(c.k_bf16, f.k_bf16[:l0]) and torch.equal(c.v_bf16, f.v_bf16[:l0])
            for c, f in zip(ckpt_units, full_units)
        )
        bytes_full = sum(f.total_bytes - f.hidden_bytes for f in full_units)
        bytes_ckpt = sum(c.total_bytes for c in ckpt_units)
        start = self.sink_len + full_units[0].n_slots
        lo1, hi1 = start, start + full_units[1].n_slots

        def _perturbed(units: Sequence[PackedUnitKV]) -> list[PackedUnitKV]:
            out = [dataclasses.replace(u, hidden=dict(u.hidden)) for u in units]
            u0 = out[0]
            gen = torch.Generator(device="cpu").manual_seed(0)
            noise = torch.randn(tuple(u0.hidden[l0].shape), generator=gen).to(u0.hidden[l0].device, u0.hidden[l0].dtype)
            out[0] = dataclasses.replace(u0, k_q=-u0.k_q, v_q=-u0.v_q, hidden={**u0.hidden, l0: u0.hidden[l0] + noise})
            return out

        def _unit1_diff(a: tuple[Any, Any, int], b: tuple[Any, Any, int]) -> tuple[float, bool]:
            ka, va, kb, vb = (x[l0:, :, lo1:hi1] for x in (a[0], a[1], b[0], b[1]))
            same = bool(torch.equal(ka, kb) and torch.equal(va, vb))
            diff = torch.maximum((ka.float() - kb.float()).abs().max(), (va.float() - vb.float()).abs().max())
            return float(diff.item()), same

        with torch.inference_mode():
            _stage("compose_global_refreshed")
            g_bank, _ = self.compose_bank_from_checkpoint(ckpt_units, l0=l0, block_local=False, use_packed_int8=False)
            r_bank, _ = self.compose_bank_refreshed(full_units, l0=l0, r=1.0, use_packed_int8=False)
            dk = (g_bank[0][:, :, start:].float() - r_bank[0][:, :, start:].float()).abs().max()
            dv = (g_bank[1][:, :, start:].float() - r_bank[1][:, :, start:].float()).abs().max()
            kv_diff = float(torch.maximum(dk, dv).item())
            lg_glob = self._last_logits(g_bank, query)
            lg_refr = self._last_logits(r_bank, query)
            finite = _finite(g_bank) and _finite(r_bank)
            del g_bank, r_bank, dk, dv
            logit_diff = float((lg_glob - lg_refr).abs().max().item())
            top1 = int(lg_glob.argmax().item()) == int(lg_refr.argmax().item())
            finite = finite and bool(torch.isfinite(lg_glob).all() and torch.isfinite(lg_refr).all())
            del lg_glob, lg_refr, full_units

            _stage("isolation")
            pert_units = _perturbed(ckpt_units)
            bl_clean, _ = self.compose_bank_from_checkpoint(ckpt_units, l0=l0, block_local=True)
            bl_pert, _ = self.compose_bank_from_checkpoint(pert_units, l0=l0, block_local=True)
            bl_diff, bl_same = _unit1_diff(bl_clean, bl_pert)
            finite = finite and _finite(bl_clean) and _finite(bl_pert)
            del bl_clean, bl_pert
            gl_clean, _ = self.compose_bank_from_checkpoint(ckpt_units, l0=l0, block_local=False)
            gl_pert, _ = self.compose_bank_from_checkpoint(pert_units, l0=l0, block_local=False)
            gl_diff, _ = _unit1_diff(gl_clean, gl_pert)
            finite = finite and _finite(gl_clean) and _finite(gl_pert)
            del gl_clean, gl_pert, pert_units, ckpt_units
        _stage("done")
        res = {
            "l0": l0,
            "n_units": len(texts),
            "early_stop_kv_exact": bool(exact),
            "early_stop_bf16_exact": bool(bf16_exact),
            "bytes_full": int(bytes_full),
            "bytes_ckpt": int(bytes_ckpt),
            "compression_ratio": round(bytes_full / bytes_ckpt, 4),
            "global_vs_refreshed_kv_max_abs_diff": kv_diff,
            "global_vs_refreshed_logit_max_abs_diff": logit_diff,
            "global_vs_refreshed_top1_match": top1,
            "block_local_unit1_kv_max_abs_diff": bl_diff,
            "block_local_unit1_bit_identical": bl_same,
            "global_unit1_kv_max_abs_diff": gl_diff,
            "all_finite": bool(finite),
        }
        res["passed"] = bool(
            res["early_stop_kv_exact"] and res["early_stop_bf16_exact"] and res["block_local_unit1_bit_identical"]
            and res["block_local_unit1_kv_max_abs_diff"] == 0.0 and res["global_unit1_kv_max_abs_diff"] > 0.0
            and res["all_finite"]
        )
        return res

    def _last_logits(self, bank: tuple[Any, Any, int], query: str) -> Any:
        import torch

        q_ids = self.tokenizer(f"Question: {query}\nShort answer:", add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ].to(self.device)
        mem_len, q_len = int(bank[2]), int(q_ids.shape[1])
        with torch.inference_mode():
            out = self.model.model(
                input_ids=q_ids,
                attention_mask=torch.ones((1, mem_len + q_len), dtype=torch.long, device=self.device),
                position_ids=torch.arange(mem_len, mem_len + q_len, device=self.device).unsqueeze(0),
                past_key_values=self._build_dynamic_cache(bank[0], bank[1]),
                use_cache=False,
            )
            return self.model.lm_head(out.last_hidden_state[0, -1:])[0].float()

    def verify_refresh_parity(
        self, texts: Sequence[str], query: str, *, max_length: int = 256
    ) -> dict[str, Any]:
        """Launch gate for `compose_bank_refreshed` (transient layer-0 capture, BF16 references).

        - r=0 must return the independent bank bit-for-bit (no aliasing/mutation).
        - l0=0, r=1 must reproduce the joint prefill over the same token IDs; the
          independent bank's deviation from joint is reported for contrast.
        """
        import torch

        if len(texts) < 2:
            raise ValueError("refresh parity needs >= 2 units")
        units = [self.encode_unit(t, keep_bf16=True, max_length=max_length, capture_layers=(0,)) for t in texts]
        base = self.compose_bank(units, use_packed_int8=False)
        r0, _ = self.compose_bank_refreshed(units, l0=0, r=0.0, use_packed_int8=False)
        r1, info = self.compose_bank_refreshed(units, l0=0, r=1.0, use_packed_int8=False)
        joint = self.exact_prefix_bank(texts, max_length=max_length)
        if not (base[2] == r1[2] == joint[2]):
            raise RuntimeError(f"bank length mismatch: base={base[2]} r1={r1[2]} joint={joint[2]}")
        start = self.sink_len + units[0].n_slots
        with torch.inference_mode():
            def _kv_diff(bank: tuple[Any, Any, int]) -> float:
                dk = (bank[0][:, :, start:].float() - joint[0][:, :, start:].float()).abs().max()
                dv = (bank[1][:, :, start:].float() - joint[1][:, :, start:].float()).abs().max()
                return float(torch.maximum(dk, dv).item())

            lg_joint = self._last_logits(joint, query)
            lg_r1 = self._last_logits(r1, query)
            lg_base = self._last_logits(base, query)
            res = {
                "r0_exact": bool(torch.equal(r0[0], base[0]) and torch.equal(r0[1], base[1])),
                "r1_kv_max_abs_diff": _kv_diff(r1),
                "independent_kv_max_abs_diff": _kv_diff(base),
                "r1_logit_max_abs_diff": float((lg_r1 - lg_joint).abs().max().item()),
                "independent_logit_max_abs_diff": float((lg_base - lg_joint).abs().max().item()),
                "r1_top1_match": int(lg_r1.argmax().item()) == int(lg_joint.argmax().item()),
                "independent_top1_match": int(lg_base.argmax().item()) == int(lg_joint.argmax().item()),
                "n_refreshed": info["n_selected"],
            }
        res["all_finite"] = all(
            np.isfinite(res[k])
            for k in ("r1_kv_max_abs_diff", "independent_kv_max_abs_diff", "r1_logit_max_abs_diff")
        )
        return res

    # ----------------------------------------------------------------------- parity / scoring

    def verify_cache_parity(
        self,
        sample_text: str,
        query: str,
        *,
        sample_unit: PackedUnitKV,
        sample_answer: str = " 14 days",
    ) -> dict[str, Any]:
        """Launch-gate parity test using an ALREADY-encoded unit (zero duplicate encode!).

        Verifies:
          1. Exact token-ID equivalence between full prompt and cached unit + question IDs.
          2. Prefill last-token logit parity for BOTH BF16 and real Packed-INT8.
          3. Cached 1-token decode (`attention_mask=None`) + cache length advance parity.
          4. Multi-token suffix scoring parity against full raw prefill.
        """
        import math
        import torch

        unit_prompt = f"{self.sink_prefix}- {sample_text}\n"
        # Single newline boundary (no leading '\n' in q_suffix) avoids Qwen BPE '\n\n' merge!
        q_suffix = f"Question: {query}\nShort answer:"
        full_raw = unit_prompt + q_suffix
        ids_unit = self.tokenizer(unit_prompt, add_special_tokens=True, return_tensors="pt")["input_ids"].to(self.device)
        ids_full = self.tokenizer(full_raw, add_special_tokens=True, return_tensors="pt")["input_ids"].to(self.device)
        ids_q = self.tokenizer(q_suffix, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        ids_concat = torch.cat([ids_unit, ids_q], dim=1)
        exact_token_ids_match = bool(torch.equal(ids_full, ids_concat))

        # Joint tokenization for multi-token continuation verification (reject before forward!)
        ids_full_ans = self.tokenizer(full_raw + sample_answer, add_special_tokens=True, return_tensors="pt")["input_ids"].to(self.device)
        ans_prefix_ok = bool(
            int(ids_full_ans.shape[1]) > int(ids_full.shape[1])
            and torch.equal(ids_full_ans[0, : int(ids_full.shape[1])], ids_full[0])
        )
        ans_ids = ids_full_ans[0, int(ids_full.shape[1]) :].tolist() if ans_prefix_ok else []
        if not ans_prefix_ok or len(ans_ids) < 2:
            raise ValueError(
                f"Parity probe requires valid multi-token (>=2) continuation; got ans_prefix_ok={ans_prefix_ok}, len={len(ans_ids)}"
            )

        bk_bf16, bv_bf16, mem_len = self.compose_bank([sample_unit], use_packed_int8=False)
        bk_i8, bv_i8, _ = self.compose_bank([sample_unit], use_packed_int8=True)
        q_len = int(ids_q.shape[1])

        with torch.inference_mode():
            out_raw_full = self.model.model(input_ids=ids_full_ans[:, :-1], use_cache=False)
            h_raw_q = out_raw_full.last_hidden_state[0, int(ids_full.shape[1]) - 1 :]
            logits_raw_seq = self.model.lm_head(h_raw_q).float()
            logits_raw = logits_raw_seq[0]

            pos_q = torch.arange(mem_len, mem_len + q_len, dtype=torch.long, device=self.device).unsqueeze(0)
            attn_q = torch.ones((1, mem_len + q_len), dtype=torch.long, device=self.device)
            out_bf16 = self.model.model(
                input_ids=ids_q,
                attention_mask=attn_q,
                position_ids=pos_q,
                past_key_values=self._build_dynamic_cache(bk_bf16, bv_bf16),
                use_cache=True,
            )
            logits_bf16 = self.model.lm_head(out_bf16.last_hidden_state[0, -1:])[0].float()

            # Cached 1-token decode parity (attention_mask=None) using ans_ids[0]
            cache_step = out_bf16.past_key_values
            cache_len_before = int(cache_step.get_seq_length())
            tok0 = torch.tensor([[ans_ids[0]]], dtype=torch.long, device=self.device)
            pos_1 = torch.tensor([[mem_len + q_len]], dtype=torch.long, device=self.device)
            out_step1 = self.model.model(
                input_ids=tok0,
                attention_mask=None,
                position_ids=pos_1,
                past_key_values=cache_step,
                use_cache=True,
            )
            cache_len_after = int(out_step1.past_key_values.get_seq_length())
            logits_step1 = self.model.lm_head(out_step1.last_hidden_state[0, -1:])[0].float()
            decode1_diff = float((logits_raw_seq[1] - logits_step1).abs().max().item())
            decode1_top1 = int(logits_raw_seq[1].argmax().item()) == int(logits_step1.argmax().item())

            out_i8 = self.model.model(
                input_ids=ids_q,
                attention_mask=attn_q,
                position_ids=pos_q,
                past_key_values=self._build_dynamic_cache(bk_i8, bv_i8),
                use_cache=False,
            )
            logits_i8 = self.model.lm_head(out_i8.last_hidden_state[0, -1:])[0].float()

        diff_bf16 = float((logits_raw - logits_bf16).abs().max().item())
        diff_i8 = float((logits_raw - logits_i8).abs().max().item())
        top1_bf16 = int(logits_raw.argmax().item()) == int(logits_bf16.argmax().item())
        top1_i8 = int(logits_raw.argmax().item()) == int(logits_i8.argmax().item())
        all_finite = all(math.isfinite(x) for x in (diff_bf16, diff_i8, decode1_diff))
        return {
            "exact_token_ids_match": exact_token_ids_match,
            "ans_prefix_ok": ans_prefix_ok,
            "cache_advance_ok": (cache_len_before == mem_len + q_len) and (cache_len_after == mem_len + q_len + 1),
            "all_finite": all_finite,
            "bf16_max_abs_logit_diff": diff_bf16,
            "int8_max_abs_logit_diff": diff_i8,
            "decode1_max_abs_logit_diff": decode1_diff,
            "bf16_top1_exact_match": top1_bf16,
            "int8_top1_exact_match": top1_i8,
            "decode1_top1_exact_match": decode1_top1,
        }

    def _continuation_ids(self, q_prompt: str, q_ids_list: list[int], ans: str, add_spec: bool) -> list[int]:
        """Derive boundary-exact continuation token IDs from joint prompt+answer tokenization."""
        full_ids = self.tokenizer.encode(q_prompt + ans, add_special_tokens=add_spec)
        q_len = len(q_ids_list)
        if len(full_ids) <= q_len or full_ids[:q_len] != q_ids_list:
            raise ValueError(
                f"Continuation boundary mismatch for answer {ans!r} after prompt tail {q_prompt[-24:]!r}"
            )
        return full_ids[q_len:]

    def _greedy_decode(
        self,
        cache: Any,
        first_tok: Any,
        base_len: int,
        max_new_tokens: int,
        decode_chunk: int,
        checkpoint_fn: Any | None,
        label: str,
        stop_after_ids: frozenset[int] = frozenset(),
        cache_len: int | None = None,
        forward: Callable[..., Any] | None = None,
        trace: dict[str, Any] | None = None,
    ) -> list[int]:
        """Chunked device-resident greedy decode: one host sync per chunk, all stop IDs checked.

        The seed token counts toward the first chunk; the stop check and thermal checkpoint run
        after EVERY chunk, including EOS and 1-token runs. `stop_after_ids` end decoding AFTER
        emitting the token (inclusive stop, e.g. newline tokens); stop IDs are never emitted.
        `cache_len` (physical cache length) is only needed when it differs from the RoPE
        position `base_len`, e.g. for a compacted bank that keeps its original positions.
        `forward` replaces the decoder trunk call (default `self.model.model`), e.g. a gated
        reader's `trunk_forward`. `trace`, when given, receives `stop_id`, `stop_kind`
        ("stop_id" | "stop_after" | None), `stop_pos` (0-based decision index), `decisions`
        (greedy decisions consumed, stop id included) and `decode_forwards`.
        """
        import torch

        trunk = self.model.model if forward is None else forward

        gen_buf = torch.empty(max_new_tokens, dtype=torch.long, device=self.device)
        gen_buf[0] = first_tok[0, 0]
        pos_grid = torch.arange(base_len, base_len + max_new_tokens, dtype=torch.long, device=self.device)
        cache_grid = None
        if cache_len is not None and int(cache_len) != int(base_len):
            cache_grid = torch.arange(int(cache_len), int(cache_len) + max_new_tokens, dtype=torch.long, device=self.device)
        stop_set = set(self.stop_ids)
        emitted: list[int] = []
        stopped = False
        chunk_sz = max(1, int(decode_chunk))
        chunk_start = 0
        next_tok = first_tok
        written = 1
        decode_forwards = 0
        stop_id: int | None = None
        stop_kind: str | None = None
        while chunk_start < max_new_tokens and not stopped:
            chunk_end = min(max_new_tokens, chunk_start + chunk_sz)
            for s_i in range(max(1, chunk_start), chunk_end):
                pos_t = pos_grid[s_i - 1 : s_i].view(1, 1)
                extra = {} if cache_grid is None else {"cache_position": cache_grid[s_i - 1 : s_i]}
                out_t = trunk(
                    input_ids=next_tok,
                    attention_mask=None,
                    position_ids=pos_t,
                    past_key_values=cache,
                    use_cache=True,
                    **extra,
                )
                decode_forwards += 1
                cache = out_t.past_key_values
                next_tok = self.model.lm_head(out_t.last_hidden_state[0, -1:]).argmax(dim=-1).view(1, 1)
                gen_buf[s_i] = next_tok[0, 0]
                written = s_i + 1
            for tid in gen_buf[chunk_start:written].cpu().tolist():
                if tid in stop_set:
                    stopped, stop_id, stop_kind = True, tid, "stop_id"
                    break
                emitted.append(tid)
                if tid in stop_after_ids:
                    stopped, stop_id, stop_kind = True, tid, "stop_after"
                    break
            if checkpoint_fn is not None:
                checkpoint_fn(label)
            chunk_start = chunk_end
        if trace is not None:
            decisions = len(emitted) + (1 if stop_kind == "stop_id" else 0)
            trace.update(stop_id=stop_id, stop_kind=stop_kind, stop_pos=None if stop_id is None else decisions - 1,
                         decisions=decisions, decode_forwards=decode_forwards)
        return emitted

    def score_options(
        self,
        bank: tuple[Any, Any, int] | None,
        query: str,
        options: Sequence[str],
        *,
        raw_context: str | None = None,
        generate: bool = True,
        max_new_tokens: int = 14,
        decode_chunk: int = 4,
        checkpoint_fn: Any | None = None,
    ) -> dict[str, Any]:
        """Single shared prefill; exact full-sequence log-prob of every option + optional greedy decode."""
        import torch

        if not options:
            raise ValueError("score_options needs at least one option")
        if raw_context is not None:
            q_prompt = f"{self.sink_prefix}{raw_context}\nQuestion: {query}\nShort answer:"
            add_spec = True
        else:
            q_prompt = f"Question: {query}\nShort answer:"
            add_spec = bank is None

        q_ids_list = self.tokenizer.encode(q_prompt, add_special_tokens=add_spec)
        opt_ids = [self._continuation_ids(q_prompt, q_ids_list, o, add_spec) for o in options]
        q_ids = torch.tensor([q_ids_list], dtype=torch.long, device=self.device)
        q_len = len(q_ids_list)
        mem_len = int(bank[2]) if bank is not None else 0

        with torch.inference_mode():
            cache_base = self._build_dynamic_cache(bank[0], bank[1]) if bank is not None else None
            pos_q = torch.arange(mem_len, mem_len + q_len, dtype=torch.long, device=self.device).unsqueeze(0)
            attn_q = torch.ones((1, mem_len + q_len), dtype=torch.long, device=self.device)
            out_q = self.model.model(
                input_ids=q_ids,
                attention_mask=attn_q,
                position_ids=pos_q,
                past_key_values=cache_base,
                use_cache=True,
            )
            base_k, base_v = self._stack_cache(out_q.past_key_values)
            base_len = mem_len + q_len

            first_logits = self.model.lm_head(out_q.last_hidden_state[0, -1:])[0].float()
            first_lse = torch.logsumexp(first_logits, dim=-1)

            def _score(cand_ids: list[int]) -> Any:
                lp0 = first_logits[cand_ids[0]] - first_lse
                if len(cand_ids) == 1:
                    return lp0
                prefix_ids = torch.tensor([cand_ids[:-1]], dtype=torch.long, device=self.device)
                tgt_ids = torch.tensor(cand_ids[1:], dtype=torch.long, device=self.device)
                n_rest = int(prefix_ids.shape[1])
                out_s = self.model.model(
                    input_ids=prefix_ids,
                    attention_mask=torch.ones((1, base_len + n_rest), dtype=torch.long, device=self.device),
                    position_ids=torch.arange(base_len, base_len + n_rest, dtype=torch.long, device=self.device).unsqueeze(0),
                    past_key_values=self._build_dynamic_cache(base_k, base_v),
                    use_cache=False,
                )
                logits_s = self.model.lm_head(out_s.last_hidden_state[0]).float()
                lse_s = torch.logsumexp(logits_s, dim=-1)
                gathered = logits_s.gather(1, tgt_ids.unsqueeze(1)).squeeze(1) - lse_s
                return lp0 + gathered.sum()

            logprobs = torch.stack([_score(c) for c in opt_ids]).tolist()  # one host sync

            gen_txt, n_gen = "", 0
            if generate and max_new_tokens > 0:
                emitted = self._greedy_decode(
                    self._build_dynamic_cache(base_k, base_v),
                    first_logits.argmax().view(1, 1),
                    base_len,
                    max_new_tokens,
                    decode_chunk,
                    checkpoint_fn,
                    "decode_chunk",
                )
                n_gen = len(emitted)
                gen_txt = self.tokenizer.decode(emitted, skip_special_tokens=True).strip()

        return {
            "logprobs": [float(x) for x in logprobs],
            "tok_lens": [len(c) for c in opt_ids],
            "gen": gen_txt,
            "gen_tokens": n_gen,
        }

    def score_and_generate(
        self,
        bank: tuple[Any, Any, int] | None,
        query: str,
        ans_a: str,
        ans_b: str,
        *,
        raw_context: str | None = None,
        generate: bool = True,
        max_new_tokens: int = 14,
        decode_chunk: int = 4,
        checkpoint_fn: Any | None = None,
    ) -> dict[str, Any]:
        """Two-option wrapper over `score_options` (backward-compatible result keys)."""
        res = self.score_options(
            bank,
            query,
            (ans_a, ans_b),
            raw_context=raw_context,
            generate=generate,
            max_new_tokens=max_new_tokens,
            decode_chunk=decode_chunk,
            checkpoint_fn=checkpoint_fn,
        )
        lp_a, lp_b = res["logprobs"]
        return {
            "lp_a": lp_a,
            "lp_b": lp_b,
            "margin": lp_a - lp_b,
            "tok_len_a": res["tok_lens"][0],
            "tok_len_b": res["tok_lens"][1],
            "gen": res["gen"],
            "gen_tokens": res["gen_tokens"],
        }

    def emit_hop_clue(
        self,
        units: Sequence[PackedUnitKV],
        query: str,
        *,
        max_new_tokens: int = 32,
        max_composed_tokens: int = 2048,
        checkpoint_fn: Any | None = None,
    ) -> dict[str, Any]:
        """Latent hop-2 clue: ONE short line naming the missing bridge term, from memory only.

        Exact validated Qwen3 no-think chat format: the composed bank starts with the
        `CHAT_SINK_PREFIX` sink, the query suffix is `hop_clue_suffix(query)`; one prefill and
        one greedy decode (`stop_at_newline=True`). Checkpoint-only units compose through
        `compose_bank_from_checkpoint(block_local=False)` (global joint recompute), full units
        through `compose_bank`; mixing both raises. Empty `units` is the query-only baseline on
        the exact same path (sink-only bank). Trailing units are dropped whole until
        sink + slots <= `max_composed_tokens`. Pure: no raw source reads, no side effects
        beyond `checkpoint_fn` pacing (whose time is excluded from `compose_s`/`decode_s`).
        """
        import torch

        from atlas.native_generate import generate_from_bank

        if self.sink_prefix != CHAT_SINK_PREFIX:
            raise ValueError(f"emit_hop_clue requires sink_prefix {CHAT_SINK_PREFIX!r}, reader has {self.sink_prefix!r}")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be nonempty")
        if int(max_composed_tokens) <= self.sink_len:
            raise ValueError(f"max_composed_tokens={max_composed_tokens} leaves no room past the {self.sink_len}-token sink")
        kinds = {u.checkpoint_l0 is not None for u in units}
        if len(kinds) > 1:
            raise ValueError("emit_hop_clue needs all-checkpoint or all-full units, got a mix")
        mode = "qonly" if not units else ("checkpoint" if kinds == {True} else "full")
        kept: list[PackedUnitKV] = []
        total = self.sink_len
        for u in units:
            if total + int(u.n_slots) > int(max_composed_tokens):
                break
            kept.append(u)
            total += int(u.n_slots)

        paced = 0.0
        on_cuda = str(self.device).startswith("cuda")
        sync_on_pace = True  # compose: drain queued kernels so paced time is idle time

        def _sync() -> None:
            if on_cuda:
                torch.cuda.synchronize()

        def _pace(label: str) -> None:
            nonlocal paced
            if checkpoint_fn is None:
                return
            if sync_on_pace:
                _sync()
            t_p = time.perf_counter()
            checkpoint_fn(label)
            paced += time.perf_counter() - t_p

        bank: Any = None
        try:
            _sync()
            t_c = time.perf_counter()
            if mode == "checkpoint" and kept:
                bank = self.compose_bank_from_checkpoint(
                    kept,
                    block_local=False,
                    max_composed_tokens=int(max_composed_tokens),
                    checkpoint_fn=_pace,
                    pace_every_layers=3,
                )[0]
            else:
                bank = self.compose_bank(kept, use_packed_int8=True)
            _sync()
            compose_s = time.perf_counter() - t_c - paced
            composed = int(bank[2])
            _pace("after_compose")  # check latched watchdog trip BEFORE submitting query prefill
            paced_compose = paced
            sync_on_pace = False  # decode already syncs once per chunk (token copy to host)
            t_d = time.perf_counter()
            out = generate_from_bank(
                self, bank, hop_clue_suffix(query), max_new_tokens=int(max_new_tokens), stop_at_newline=True,
                checkpoint_fn=_pace,
            )
            _sync()
            decode_s = time.perf_counter() - t_d - (paced - paced_compose)
        finally:
            bank = None
        return {
            "clue": out["text"],
            "mode": mode,
            "units_used": len(kept),
            "units_dropped": len(units) - len(kept),
            "unit_keys_used": [u.unit_key for u in kept],
            "composed_tokens": composed,
            "prompt_tokens": int(out["prompt_tokens"]),
            "generated_tokens": int(out["generated_tokens"]),
            "stop_reason": out["stop_reason"],
            "compose_s": round(max(compose_s, 0.0), 4),
            "decode_s": round(max(decode_s, 0.0), 4),
            "paced_s": round(paced, 4),
        }


# --------------------------------------------------------------------------- bank custody


class BankIntegrityError(ValueError):
    """Stored bytes, layout, or bindings fail verification (fail closed)."""


class ModelFingerprintMismatch(BankIntegrityError):
    """Artifact was produced under a different model/tokenizer/sink/codec."""


class BankRevokedError(RuntimeError):
    """A requested unit's source_sha256 is in the persistent revocation ledger."""


class BankConflict(RuntimeError):
    """Stale writer: `expected` is no longer HEAD; rebuild or rebase."""


_SHA_RE = re.compile(r"[0-9a-f]{64}")
_HIDDEN_KEY_RE = re.compile(r"h(\d+)")
_REQUIRED_KEYS = frozenset({"format", "fingerprint", "source_sha256", "k_q", "k_s", "v_q", "v_s", "salience"})
_CKPT_KEYS = frozenset({"checkpoint_l0", "full_n_layers"})  # optional pair (checkpoint-only units)


def _is_sha256(s: Any) -> bool:
    return isinstance(s, str) and _SHA_RE.fullmatch(s) is not None


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    """Write tmp in the same directory, fsync, then atomically replace `path`."""
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(100):  # Windows: a concurrent reader holding `path` blocks replace
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 99:
                    raise
                time.sleep(0.02)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _serialize_npz(arrays: Mapping[str, np.ndarray]) -> bytes:
    """Deterministic NPZ (fixed member order, timestamps, and host attributes) so equal
    content always yields equal bytes and therefore the same content address."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for name in sorted(arrays):
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 0
            info.external_attr = 0
            with zf.open(info, "w", force_zip64=True) as f:
                a = np.asarray(arrays[name])
                np.lib.format.write_array(f, a if a.flags.c_contiguous else np.ascontiguousarray(a), allow_pickle=False)
    return buf.getvalue()


def _unit_to_arrays(
    unit: PackedUnitKV, *, max_slots: int | None, fingerprint: str, source_sha256: str
) -> dict[str, np.ndarray]:
    import torch

    idx = unit.select_indices(max_slots)

    def _np(t: Any) -> np.ndarray:
        t = t[:, :, idx, :] if idx is not None else t
        return t.detach().contiguous().cpu().numpy()

    arrays: dict[str, np.ndarray] = {
        "format": np.array(CODEC),
        "fingerprint": np.array(fingerprint),
        "source_sha256": np.array(source_sha256),
        "k_q": _np(unit.k_q),
        "k_s": _np(unit.k_s),
        "v_q": _np(unit.v_q),
        "v_s": _np(unit.v_s),
        "salience": (unit.salience[idx] if idx is not None else unit.salience).detach().cpu().numpy(),
    }
    for layer, h in unit.hidden.items():
        h = h[idx] if idx is not None else h
        arrays[f"h{int(layer)}"] = h.detach().to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy()
    if unit.checkpoint_l0 is not None:
        if unit.full_n_layers is None or int(unit.k_q.shape[0]) != int(unit.checkpoint_l0):
            raise BankIntegrityError(
                f"checkpoint unit needs full_n_layers and k_q layers == checkpoint_l0 "
                f"(got full_n_layers={unit.full_n_layers}, k_q layers={int(unit.k_q.shape[0])}, l0={unit.checkpoint_l0})"
            )
        arrays["checkpoint_l0"] = np.array(int(unit.checkpoint_l0), dtype=np.int32)
        arrays["full_n_layers"] = np.array(int(unit.full_n_layers), dtype=np.int32)
    return arrays


def _ckpt_meta(arrays: Mapping[str, np.ndarray]) -> tuple[int | None, int]:
    """(checkpoint_l0 or None, full layer count) of already-validated object arrays."""
    if "checkpoint_l0" in arrays:
        return int(arrays["checkpoint_l0"]), int(arrays["full_n_layers"])
    return None, int(arrays["k_q"].shape[0])


_BF16_EXP_MASK = np.uint16(0x7F80)


def _bf16_bits_finite(bits: np.ndarray) -> bool:
    """CPU finiteness of bf16 values stored as raw int16 bits (NaN/Inf <=> all exponent bits set).

    Bit-exact with `torch.isfinite(torch.from_numpy(bits).view(torch.bfloat16))`, without
    building a tensor before the batch is validated.
    """
    return not bool(((bits.view(np.uint16) & _BF16_EXP_MASK) == _BF16_EXP_MASK).any())


def _validate_arrays(arrays: Mapping[str, np.ndarray], *, fingerprint: str, source_sha256: str) -> None:
    """CPU-only layout/binding validation; raises before anything reaches a device."""
    keys = set(arrays)
    extra = {k for k in keys - _REQUIRED_KEYS - _CKPT_KEYS if not _HIDDEN_KEY_RE.fullmatch(k)}
    if not _REQUIRED_KEYS <= keys or extra:
        raise BankIntegrityError(f"bad object keys: missing={sorted(_REQUIRED_KEYS - keys)} extra={sorted(extra)}")
    for name in ("format", "fingerprint", "source_sha256"):
        if arrays[name].shape != () or arrays[name].dtype.kind != "U":
            raise BankIntegrityError(f"{name} must be a 0-d unicode scalar")
    if str(arrays["format"]) != CODEC:
        raise BankIntegrityError(f"codec {str(arrays['format'])!r} != {CODEC!r}")
    if str(arrays["fingerprint"]) != fingerprint:
        raise ModelFingerprintMismatch("object fingerprint does not match store fingerprint")
    if str(arrays["source_sha256"]) != source_sha256:
        raise BankIntegrityError("object is bound to a different source_sha256 than its manifest entry")
    k_q, v_q, k_s, v_s, sal = (arrays[k] for k in ("k_q", "v_q", "k_s", "v_s", "salience"))
    if k_q.dtype != np.int8 or v_q.dtype != np.int8 or k_q.ndim != 4 or v_q.shape != k_q.shape:
        raise BankIntegrityError(f"bad k_q/v_q layout {k_q.dtype}{k_q.shape} / {v_q.dtype}{v_q.shape}")
    n_layers, n_heads, n_slots, head_dim = k_q.shape
    if min(n_layers, n_heads, n_slots, head_dim) <= 0:
        raise BankIntegrityError(f"empty k_q shape {k_q.shape}")
    for name, s in (("k_s", k_s), ("v_s", v_s)):
        if s.dtype != np.float16 or s.shape != (n_layers, n_heads, n_slots, 1):
            raise BankIntegrityError(f"bad {name} layout {s.dtype}{s.shape}")
        if not (np.isfinite(s).all() and (s > 0).all()):
            raise BankIntegrityError(f"{name} has non-finite or non-positive scales")
    if sal.dtype != np.float32 or sal.shape != (n_slots,) or not np.isfinite(sal).all():
        raise BankIntegrityError(f"bad salience layout {sal.dtype}{sal.shape}")
    ckpt_present = keys & _CKPT_KEYS
    if ckpt_present and ckpt_present != _CKPT_KEYS:
        raise BankIntegrityError(f"checkpoint metadata must be the pair {sorted(_CKPT_KEYS)}, got {sorted(ckpt_present)}")
    full_layers, max_hidden = n_layers, n_layers - 2
    if ckpt_present:
        for name in sorted(_CKPT_KEYS):
            if arrays[name].dtype != np.int32 or arrays[name].shape != ():
                raise BankIntegrityError(f"{name} must be a 0-d int32 scalar, got {arrays[name].dtype}{arrays[name].shape}")
        ckpt_l0, full_layers = int(arrays["checkpoint_l0"]), int(arrays["full_n_layers"])
        if not 1 <= ckpt_l0 <= full_layers - 2:
            raise BankIntegrityError(f"checkpoint_l0={ckpt_l0} outside [1, {full_layers - 2}]")
        if n_layers != ckpt_l0:
            raise BankIntegrityError(f"checkpoint object stores {n_layers} K/V layers, expected checkpoint_l0={ckpt_l0}")
        if f"h{ckpt_l0}" not in keys:
            raise BankIntegrityError(f"checkpoint object lacks mandatory hidden capture h{ckpt_l0}")
        max_hidden = ckpt_l0  # layers above l0 were never executed
    for key in sorted(keys - _REQUIRED_KEYS - _CKPT_KEYS):
        layer = int(_HIDDEN_KEY_RE.fullmatch(key).group(1))
        if key != f"h{layer}":  # e.g. "h02" would alias layer 2
            raise BankIntegrityError(f"non-canonical hidden key {key!r} (expected 'h{layer}')")
        h = arrays[key]
        if not 1 <= layer <= max_hidden or h.dtype != np.int16 or h.ndim != 2 or h.shape[0] != n_slots or h.shape[1] <= 0:
            raise BankIntegrityError(f"bad hidden capture {key}: {h.dtype}{h.shape} (layer must be in [1, {max_hidden}])")
        if not _bf16_bits_finite(h):
            raise BankIntegrityError(f"hidden capture {key} has non-finite bf16 values")


def _arrays_to_unit(unit_id: str, arrays: Mapping[str, np.ndarray], device: str) -> PackedUnitKV:
    import torch

    def _t(name: str, dtype: Any) -> Any:
        return torch.from_numpy(np.ascontiguousarray(arrays[name])).to(device=device, dtype=dtype)

    hidden = {
        int(m.group(1)): torch.from_numpy(np.ascontiguousarray(arrays[k])).view(torch.bfloat16).to(device)
        for k in arrays
        if (m := _HIDDEN_KEY_RE.fullmatch(k))
    }
    return PackedUnitKV(
        unit_key=unit_id,
        n_slots=int(arrays["k_q"].shape[2]),
        k_q=_t("k_q", torch.int8),
        k_s=_t("k_s", torch.float16),
        v_q=_t("v_q", torch.int8),
        v_s=_t("v_s", torch.float16),
        salience=_t("salience", torch.float32),
        hidden=hidden,
        checkpoint_l0=int(arrays["checkpoint_l0"]) if "checkpoint_l0" in arrays else None,
        full_n_layers=int(arrays["full_n_layers"]) if "full_n_layers" in arrays else None,
    )


@dataclass(frozen=True)
class BankEntry:
    source_id: str
    source_sha256: str
    npz_file: str
    npz_sha256: str

    def validate(self) -> None:
        if not isinstance(self.source_id, str) or not self.source_id:
            raise BankIntegrityError("empty source_id")
        if not _is_sha256(self.source_sha256) or not _is_sha256(self.npz_sha256):
            raise BankIntegrityError("source_sha256/npz_sha256 must be lowercase sha256 hex")
        if self.npz_file != f"objects/{self.npz_sha256}.npz":
            raise BankIntegrityError(f"npz_file {self.npz_file!r} is not the content address of {self.npz_sha256}")


class _BankPublication(Publication[T]):
    """`Publication` that can also adopt an externally published head IN PLACE.

    Another writer process may advance HEAD by several generations / epochs, which the strict
    successor CAS (`publish`: version + 1, epoch + 0/1) cannot express. `adopt` keeps ONE
    publication object and swaps its head under the same lock with a monotone CAS (version
    strictly up, epoch never down), so every in-flight `read()` pinned to the old head observes
    the change and retries / fails closed instead of returning a stale generation as current.
    """

    def adopt(self, expected: Pin[T], replacement: Pin[T]) -> bool:
        with self._lock:
            if self._head is not expected:
                return False
            if replacement.version <= expected.version or replacement.epoch < expected.epoch:
                raise ValueError("adopted pin must strictly advance version and never regress epoch")
            self._head = replacement
            return True


@dataclass(frozen=True, eq=False)
class BankManifest:
    """Immutable generation: identity-hashed so live pins can be tracked weakly for GC."""

    generation: int
    epoch_id: int
    data_version: int
    fingerprint: str
    parent: str | None
    manifest_sha256: str
    units: Mapping[str, BankEntry]


@dataclass(frozen=True, eq=False)
class BankPin:
    """Read handle on one immutable generation."""

    pin: Pin[BankManifest]
    store: "KvBankStore"

    @property
    def manifest(self) -> BankManifest:
        return self.pin.payload

    @property
    def generation(self) -> int:
        return self.pin.version

    @property
    def epoch_id(self) -> int:
        return self.pin.epoch

    @property
    def data_version(self) -> int:
        return self.pin.payload.data_version

    @property
    def unit_ids(self) -> tuple[str, ...]:
        return tuple(self.pin.payload.units)

    def load(
        self,
        unit_ids: Sequence[str],
        *,
        device: str = "cpu",
        geometry: tuple[int, int, int] | None = None,
        max_total_slots: int | None = None,
    ) -> list[PackedUnitKV]:
        return self.store.load(
            self, unit_ids, device=device, geometry=geometry, max_total_slots=max_total_slots
        )


@dataclass
class _KvBankRegistryEntry:
    lock: threading.RLock = field(default_factory=threading.RLock)
    stores: weakref.WeakSet[KvBankStore] = field(default_factory=weakref.WeakSet)


_REGISTRY_LOCK = threading.Lock()
_KV_BANK_REGISTRY: weakref.WeakValueDictionary[str, _KvBankRegistryEntry] = weakref.WeakValueDictionary()


def _kv_bank_registry_entry(root: Path) -> _KvBankRegistryEntry:
    key = os.path.normcase(str(root))
    with _REGISTRY_LOCK:
        entry = _KV_BANK_REGISTRY.get(key)
        if entry is None:
            entry = _KV_BANK_REGISTRY[key] = _KvBankRegistryEntry()
        return entry


class KvBankStore:
    """Content-addressed immutable KV bank (any number of writer processes and reader threads).

    Layout under `bank_dir`: `objects/<sha256>.npz`, `manifests/<sha256>.json`, `HEAD`,
    `revoked.jsonl`, `policy.json`. Write order is objects -> manifest -> HEAD, so a crash at
    any point leaves the previous HEAD fully valid; orphans are reclaimed by `gc()`.
    Ledger appends and HEAD swaps run under one cross-process writer lock, and `publish` CASes
    against the on-disk HEAD, so a writer in another process is never silently overwritten.
    """

    def __init__(self, bank_dir: str | Path, *, fingerprint: str, _create: bool = True) -> None:
        if not _is_sha256(fingerprint):
            raise ValueError("fingerprint must be a sha256 hex digest")
        root = Path(bank_dir).resolve()
        entry = _kv_bank_registry_entry(root)
        with entry.lock:
            self.root = root
            self.objects_dir = self.root / "objects"
            self.manifests_dir = self.root / "manifests"
            self.head_path = self.root / "HEAD"
            self.ledger_path = self.root / "revoked.jsonl"
            self.policy_path = self.root / "policy.json"
            if not _create and not self.head_path.exists():
                raise FileNotFoundError(f"no KV bank HEAD at {self.head_path}")
            self.objects_dir.mkdir(parents=True, exist_ok=True)
            self.manifests_dir.mkdir(parents=True, exist_ok=True)
            self.fingerprint = fingerprint
            self._registry_entry = entry
            self._lock = entry.lock
            self._ledger_lock = threading.Lock()
            self._revoked: frozenset[str] = frozenset()
            self._revocation_gen: int = 0
            self._ledger_size = -1
            self._staged: set[str] = set()
            self._live: weakref.WeakSet[BankManifest] = weakref.WeakSet()
            with self._writer_lock():
                head = self._open_head(create=_create)
            self._live.add(head)
            self._pub: _BankPublication[BankManifest] = _BankPublication(Pin(head.epoch_id, head.generation, head))
            entry.stores.add(self)

    @classmethod
    def open_existing(cls, bank_dir: str | Path) -> "KvBankStore":
        """Open an existing bank using the fingerprint recorded in its HEAD (no model weights).

        Lets maintenance revoke and withdraw Tier-1 units without loading the reader model.
        Raises FileNotFoundError if HEAD is absent (never creates a genesis bank) and
        BankIntegrityError if HEAD or the manifest it names is corrupt.
        """
        root = Path(bank_dir)
        head_path = root / "HEAD"
        try:
            raw = head_path.read_bytes()
        except FileNotFoundError:
            raise FileNotFoundError(f"no KV bank HEAD at {head_path}") from None
        try:
            head = json.loads(raw)
        except ValueError as exc:
            raise BankIntegrityError("HEAD is not valid JSON") from exc
        if not isinstance(head, dict) or head.get("format") != HEAD_FORMAT:
            raise BankIntegrityError(f"HEAD format {head.get('format') if isinstance(head, dict) else None!r}")
        fingerprint = head.get("fingerprint")
        if not _is_sha256(fingerprint):
            raise BankIntegrityError("HEAD fingerprint is not a sha256 hex digest")
        return cls(root, fingerprint=fingerprint, _create=False)

    def _writer_lock(self) -> Any:
        """Cross-process exclusive lock for ledger appends, policy and HEAD swaps of this bank."""
        self.root.mkdir(parents=True, exist_ok=True)
        return _dir_writer_lock(self.root)

    # ---- encoding policy

    def policy(self) -> dict[str, Any] | None:
        """Encoding policy every unit of this bank was built under (None if never recorded)."""
        try:
            body = json.loads(self.policy_path.read_bytes())
        except FileNotFoundError:
            return None
        except ValueError as exc:
            raise BankIntegrityError("policy.json is not valid JSON") from exc
        if not isinstance(body, dict) or body.get("fingerprint") != self.fingerprint:
            raise BankIntegrityError("policy.json does not belong to this bank fingerprint")
        return {k: v for k, v in body.items() if k != "fingerprint"}

    def bind_policy(self, policy: Mapping[str, Any]) -> None:
        """Record the encoding policy, or raise BankIntegrityError if the bank was built under
        a different one. An unrecorded policy is adopted only while the bank has no units."""
        want = {str(k): v for k, v in policy.items()}
        with self._writer_lock():
            have = self.policy()
            if have is not None:
                if have != want:
                    raise BankIntegrityError(f"bank encoding policy {have} != requested {want}")
                return
            if self._read_disk_head()[1].units:
                raise BankIntegrityError("bank has units but no recorded encoding policy; use a fresh bank dir")
            _atomic_write(self.policy_path, _canonical_json({**want, "fingerprint": self.fingerprint}))

    # ---- manifests / HEAD

    def _write_manifest(self, body: Mapping[str, Any]) -> str:
        data = _canonical_json(body)
        sha = _sha256(data)
        path = self.manifests_dir / f"{sha}.json"
        if not (path.exists() and _sha256(path.read_bytes()) == sha):
            _atomic_write(path, data)
        return sha

    def _write_head(self, generation: int, manifest_sha: str) -> None:
        _atomic_write(
            self.head_path,
            _canonical_json(
                {"format": HEAD_FORMAT, "fingerprint": self.fingerprint, "generation": generation, "manifest": manifest_sha}
            ),
        )

    def _read_manifest(self, sha: str) -> BankManifest:
        if not _is_sha256(sha):
            raise BankIntegrityError(f"bad manifest address {sha!r}")
        try:
            data = (self.manifests_dir / f"{sha}.json").read_bytes()
        except FileNotFoundError as exc:
            raise BankIntegrityError(f"manifest {sha} missing") from exc
        if _sha256(data) != sha:
            raise BankIntegrityError(f"manifest {sha} hash mismatch (tampered)")
        body = json.loads(data)
        if body.get("format") != MANIFEST_FORMAT:
            raise BankIntegrityError(f"manifest format {body.get('format')!r}")
        if body.get("fingerprint") != self.fingerprint:
            raise ModelFingerprintMismatch("manifest fingerprint does not match store fingerprint")
        units = {}
        for uid, e in body["units"].items():
            entry = BankEntry(e["source_id"], e["source_sha256"], e["npz_file"], e["npz_sha256"])
            entry.validate()
            units[str(uid)] = entry
        return BankManifest(
            generation=int(body["generation"]),
            epoch_id=int(body["epoch_id"]),
            data_version=int(body["data_version"]),
            fingerprint=body["fingerprint"],
            parent=body["parent"],
            manifest_sha256=sha,
            units=MappingProxyType(units),
        )

    def _new_manifest(
        self, *, generation: int, epoch_id: int, data_version: int, parent: str | None, units: Mapping[str, BankEntry]
    ) -> BankManifest:
        body = {
            "format": MANIFEST_FORMAT,
            "fingerprint": self.fingerprint,
            "generation": generation,
            "epoch_id": epoch_id,
            "data_version": data_version,
            "parent": parent,
            "units": {uid: asdict(e) for uid, e in sorted(units.items())},
        }
        sha = self._write_manifest(body)
        return BankManifest(generation, epoch_id, data_version, self.fingerprint, parent, sha, MappingProxyType(dict(units)))

    def _open_head(self, *, create: bool = True) -> BankManifest:
        if not self.head_path.exists():
            if not create:
                raise FileNotFoundError(f"no KV bank HEAD at {self.head_path}")
            genesis = self._new_manifest(generation=0, epoch_id=0, data_version=0, parent=None, units={})
            self._write_head(0, genesis.manifest_sha256)
            return genesis
        return self._read_disk_head()[1]

    def _read_disk_head(self) -> tuple[dict[str, Any], BankManifest]:
        try:
            head = json.loads(self.head_path.read_bytes())
        except FileNotFoundError:
            raise FileNotFoundError(f"no KV bank HEAD at {self.head_path}") from None
        except ValueError as exc:
            raise BankIntegrityError("HEAD is not valid JSON") from exc
        if not isinstance(head, dict):
            raise BankIntegrityError("HEAD is not a JSON object")
        if head.get("format") != HEAD_FORMAT:
            raise BankIntegrityError(f"HEAD format {head.get('format')!r}")
        if head.get("fingerprint") != self.fingerprint:
            raise ModelFingerprintMismatch("bank was built under a different model fingerprint")
        if not isinstance(head.get("generation"), int) or not _is_sha256(head.get("manifest")):
            raise BankIntegrityError("HEAD lacks generation/manifest address")
        manifest = self._read_manifest(head["manifest"])
        if manifest.generation != head["generation"]:
            raise BankIntegrityError("HEAD generation does not match its manifest")
        return head, manifest

    def refresh(self) -> BankPin:
        """Adopt the on-disk HEAD if another writer process advanced it; returns the head pin."""
        with self._lock, self._writer_lock():
            _, disk = self._read_disk_head()
            while True:  # monotone CAS loop on the ONE publication object
                cur = self._pub.head()
                if disk.manifest_sha256 == cur.payload.manifest_sha256:
                    break
                if disk.generation <= cur.version:
                    raise BankIntegrityError(
                        f"on-disk HEAD generation {disk.generation} does not advance {cur.version}"
                    )
                if disk.epoch_id < cur.epoch or disk.data_version < cur.payload.data_version:
                    raise BankIntegrityError("on-disk HEAD regresses epoch or data_version")
                # Another writer may have advanced several generations: adopt the disk head IN
                # PLACE, so in-flight reads pinned to `cur` see the head change and retry. Pins
                # of `cur` stay readable (revocation is the fence) and can no longer CAS.
                self._live.add(disk)
                if self._pub.adopt(cur, Pin(disk.epoch_id, disk.generation, disk)):
                    break
            return self.head()

    # ---- revocation ledger

    def revoked(self) -> frozenset[str]:
        """Union of every revocation ever observed (monotone in-process; re-read on growth)."""
        with self._ledger_lock:
            try:
                size = self.ledger_path.stat().st_size
            except FileNotFoundError:
                return self._revoked
            if size != self._ledger_size:
                data = self.ledger_path.read_bytes()
                lines = data.split(b"\n")
                found = set()
                for line in lines[:-1]:  # trailing fragment = torn append, never acknowledged
                    if line.strip():
                        try:
                            rec = json.loads(line)
                        except ValueError as exc:
                            raise BankIntegrityError("corrupt revocation ledger record") from exc
                        if not isinstance(rec, dict) or not _is_sha256(rec.get("source_sha256")):
                            raise BankIntegrityError("corrupt revocation ledger record")
                        found.add(rec["source_sha256"])
                new_rev = self._revoked | found
                if len(new_rev) != len(self._revoked):
                    self._revocation_gen += 1
                self._revoked = new_rev
                # A torn tail may be repaired to the same size with a new record: never cache
                # a size that ends mid-record (re-read next time instead).
                self._ledger_size = len(data) if data.endswith(b"\n") or not data else -1
            return self._revoked

    def revocation_generation(self) -> int:
        self.revoked()
        with self._ledger_lock:
            return self._revocation_gen

    def _revoke_locked(self, source_sha256s: Iterable[str], *, reason: str) -> None:
        """Append revocations while the caller holds this bank's cross-process writer lock."""
        shas = sorted(set(source_sha256s))
        for s in shas:
            if not _is_sha256(s):
                raise ValueError(f"bad source_sha256 {s!r}")
        if not shas:
            return
        ts = time.time()
        records = b"".join(
            _canonical_json({"source_sha256": s, "reason": str(reason), "ts": ts}) + b"\n" for s in shas
        )
        with self._ledger_lock:
            self.ledger_path.touch(exist_ok=True)
            with open(self.ledger_path, "r+b") as f:
                existing = f.read()
                cut = existing.rfind(b"\n") + 1
                if cut != len(existing):
                    f.truncate(cut)  # drop a torn, never-acknowledged tail before appending
                f.seek(cut)
                f.write(records)
                f.flush()
                os.fsync(f.fileno())
            new_rev = self._revoked | frozenset(shas)
            if len(new_rev) != len(self._revoked):
                self._revocation_gen += 1
            self._revoked = new_rev
            self._ledger_size = -1

    def revoke(self, source_sha256s: Iterable[str], *, reason: str) -> None:
        """Durably append revocations (fsync) before returning."""
        shas = list(source_sha256s)
        if not shas:
            return
        with self._writer_lock():
            self._revoke_locked(shas, reason=reason)

    def _check_revoked(self, entries: Sequence[tuple[str, BankEntry]]) -> None:
        revoked = self.revoked()
        bad = [uid for uid, e in entries if e.source_sha256 in revoked]
        if bad:
            raise BankRevokedError(f"revoked source(s) for unit(s) {bad[:8]}")

    # ---- objects

    def _load_object_cpu(self, entry: BankEntry) -> dict[str, np.ndarray]:
        """Hash the raw bytes FIRST; only verified bytes are ever parsed and validated."""
        entry.validate()
        try:
            data = (self.root / entry.npz_file).read_bytes()
        except FileNotFoundError as exc:
            raise BankIntegrityError(f"object {entry.npz_sha256} missing") from exc
        if _sha256(data) != entry.npz_sha256:
            raise BankIntegrityError(f"object {entry.npz_sha256} hash mismatch (tampered)")
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
        except (ValueError, OSError, zipfile.BadZipFile) as exc:
            raise BankIntegrityError(f"object {entry.npz_sha256} unparseable") from exc
        _validate_arrays(arrays, fingerprint=self.fingerprint, source_sha256=entry.source_sha256)
        return arrays

    def put(
        self, unit: PackedUnitKV, *, source_id: str, source_sha256: str, max_slots: int | None = None
    ) -> BankEntry:
        """Persist one unit as a content-addressed object and stage it for the next publish."""
        if not _is_sha256(source_sha256):
            raise ValueError("source_sha256 must be sha256 hex")
        if source_sha256 in self.revoked():
            raise BankRevokedError(f"source {source_sha256[:12]} is revoked")
        arrays = _unit_to_arrays(unit, max_slots=max_slots, fingerprint=self.fingerprint, source_sha256=source_sha256)
        _validate_arrays(arrays, fingerprint=self.fingerprint, source_sha256=source_sha256)
        data = _serialize_npz(arrays)
        sha = _sha256(data)
        path = self.objects_dir / f"{sha}.npz"
        with self._lock:
            if not (path.exists() and _sha256(path.read_bytes()) == sha):
                _atomic_write(path, data)
            self._staged.add(sha)
        entry = BankEntry(source_id, source_sha256, f"objects/{sha}.npz", sha)
        entry.validate()
        return entry

    # ---- publication

    def head(self) -> BankPin:
        return BankPin(self._pub.head(), self)

    def read(self, fn: Callable[[BankPin], R]) -> Read[BankManifest, R]:
        """Linearized pinned read (`Publication.read`): retries once on HEAD or revocation change."""
        for _ in range(2):
            rev_before = self.revocation_generation()
            res = self._pub.read(lambda pin: fn(BankPin(pin, self)))
            if res.partial:
                return res
            if self.revocation_generation() == rev_before:
                return res
        head = self._pub.head()
        return Read(head.epoch, head.version, None, True, 2, head)

    def publish(
        self,
        expected: BankPin,
        *,
        upserts: Mapping[str, BankEntry] | None = None,
        removals: Iterable[str] = (),
        epoch_id: int | None = None,
        data_version: int | None = None,
    ) -> BankPin:
        """CAS a successor generation. Upserts are REVISIONS (old pins keep their old objects)."""
        upserts = dict(upserts or {})
        removals = list(removals)
        with self._lock, self._writer_lock():
            return self._publish_locked(
                expected, upserts=upserts, removals=removals,
                epoch_id=epoch_id, data_version=data_version,
            )

    def _publish_locked(
        self,
        expected: BankPin,
        *,
        upserts: Mapping[str, BankEntry],
        removals: Sequence[str],
        epoch_id: int | None,
        data_version: int | None,
    ) -> BankPin:
        """Publish one CAS successor while the caller holds the writer lock."""
        cur = self._pub.head()
        if cur is not expected.pin:
            raise BankConflict(f"expected generation {expected.generation}, head is {cur.version}")
        _, disk = self._read_disk_head()
        if disk.manifest_sha256 != cur.payload.manifest_sha256:
            raise BankConflict(
                f"on-disk HEAD is generation {disk.generation} (another writer); refresh() and retry"
            )
        ep = cur.epoch if epoch_id is None else int(epoch_id)
        dv = cur.payload.data_version + 1 if data_version is None else int(data_version)
        if ep not in (cur.epoch, cur.epoch + 1):
            raise ValueError(f"epoch_id {ep} is not a successor of {cur.epoch}")
        if dv < cur.payload.data_version:
            raise ValueError(f"data_version {dv} regresses from {cur.payload.data_version}")
        units = dict(cur.payload.units)
        for uid in removals:
            if uid not in units:
                raise KeyError(f"unit {uid!r} not in generation {cur.version}")
            del units[uid]
        for uid, entry in upserts.items():
            if not isinstance(uid, str) or not uid:
                raise ValueError("unit_id must be a non-empty string")
            self._load_object_cpu(entry)  # object present, untampered, bound, well-formed
            units[uid] = entry
        self._check_revoked(sorted(units.items()))
        manifest = self._new_manifest(
            generation=cur.version + 1,
            epoch_id=ep,
            data_version=dv,
            parent=cur.payload.manifest_sha256,
            units=units,
        )
        pin = Pin(ep, manifest.generation, manifest)
        self._write_head(manifest.generation, manifest.manifest_sha256)
        if not self._pub.publish(cur, pin):  # impossible under the writer lock
            raise AssertionError("publication CAS failed under writer lock")
        self._staged.difference_update(e.npz_sha256 for e in upserts.values())
        self._live.add(manifest)
        return BankPin(pin, self)

    def withdraw(
        self, expected: BankPin, unit_ids: Iterable[str], *, reason: str = "withdrawn", data_version: int | None = None
    ) -> BankPin:
        """WITHDRAWAL: durably revoke the units' sources first, then publish their removal.

        Revocation precedes publication so a crash in between still fails closed, and every
        held pin, restart, or HEAD rollback that still names these sources is blocked.
        """
        unit_ids = list(unit_ids)
        with self._lock, self._writer_lock():
            cur = self._pub.head()
            if cur is not expected.pin:
                raise BankConflict(f"expected generation {expected.generation}, head is {cur.version}")
            _, disk = self._read_disk_head()
            if disk.manifest_sha256 != cur.payload.manifest_sha256:
                # Check BEFORE revoking: a stale withdraw must not revoke a binding that
                # another writer may have re-bound live. Keep this writer lock through the
                # revocation append and HEAD publication so no writer can advance HEAD in the gap.
                raise BankConflict(f"on-disk HEAD is generation {disk.generation} (another writer); refresh()")
            missing = [u for u in unit_ids if u not in cur.payload.units]
            if missing:
                raise KeyError(f"units not in generation {cur.version}: {missing}")
            revoked_shas = {cur.payload.units[u].source_sha256 for u in unit_ids}
            all_removed = [u for u, e in cur.payload.units.items() if e.source_sha256 in revoked_shas]
            self._revoke_locked(revoked_shas, reason=reason)
            return self._publish_locked(
                expected, upserts={}, removals=all_removed, epoch_id=None, data_version=data_version,
            )

    # ---- reads

    def load(
        self,
        pin: BankPin,
        unit_ids: Sequence[str],
        *,
        device: str = "cpu",
        geometry: tuple[int, int, int] | None = None,
        max_total_slots: int | None = None,
    ) -> list[PackedUnitKV]:
        """All-or-nothing multi-unit load from one pinned generation.

        Revocation is checked before reading and again after every admitted object is verified on
        CPU; the second check is the linearization point. When `max_total_slots` is set, trailing
        units that would exceed the cumulative slot budget are stopped on CPU before any device
        transfer. Nothing reaches `device` unless the entire admitted batch passes.
        """
        if pin.store is not self:
            raise ValueError("BankPin belongs to a different KvBankStore instance")
        if max_total_slots is not None and (isinstance(max_total_slots, bool) or int(max_total_slots) < 0):
            raise ValueError("max_total_slots must be a non-negative integer or None")
        units_map = pin.manifest.units
        missing = [u for u in unit_ids if u not in units_map]
        if missing:
            raise KeyError(f"units not in generation {pin.generation}: {missing[:8]}")
        entries = [(u, units_map[u]) for u in unit_ids]
        self._check_revoked(entries)
        admitted_entries: list[tuple[str, BankEntry]] = []
        loaded: list[dict[str, np.ndarray]] = []
        acc_slots = 0
        for u, e in entries:
            arrs = self._load_object_cpu(e)
            n_slots = int(arrs["k_q"].shape[2])
            if max_total_slots is not None and acc_slots + n_slots > int(max_total_slots):
                break
            admitted_entries.append((u, e))
            loaded.append(arrs)
            acc_slots += n_slots
        metas = [_ckpt_meta(a) for a in loaded]
        geoms = {(full, a["k_q"].shape[1], a["k_q"].shape[3]) for a, (_, full) in zip(loaded, metas)}
        if len(geoms) > 1 or (geometry is not None and geoms and geoms != {tuple(geometry)}):
            raise BankIntegrityError(f"geometry mismatch in batch: {sorted(geoms)} vs expected {geometry}")
        ckpts = {c for c, _ in metas}
        if len(ckpts) > 1:
            raise BankIntegrityError(f"mixed checkpoint_l0 in batch: {sorted(map(str, ckpts))}")
        hidden_sizes = {int(a[k].shape[1]) for a in loaded for k in a if _HIDDEN_KEY_RE.fullmatch(k)}
        if len(hidden_sizes) > 1:
            raise BankIntegrityError(f"mixed hidden_size in batch: {sorted(hidden_sizes)}")
        self._check_revoked(admitted_entries)
        return [_arrays_to_unit(u, a, device) for (u, _), a in zip(admitted_entries, loaded)]

    # ---- garbage collection

    def gc(self) -> dict[str, int]:
        """Delete unreferenced objects/manifests and stray tmp files (writer lock held).

        Roots: the on-disk HEAD plus every live in-process store's HEAD, live pins, and staged
        objects. Pins and staged objects of OTHER OS processes are not visible: quiesce every
        other process using the bank before running gc.
        """
        removed = {"objects": 0, "manifests": 0, "tmp": 0}
        with self._lock, self._writer_lock():
            roots = [self._read_disk_head()[1]]
            staged: set[str] = set()
            for store in list(self._registry_entry.stores):
                roots.extend((store._pub.head().payload, *list(store._live)))
                staged.update(store._staged)
            keep_manifests = {m.manifest_sha256 for m in roots}
            keep_objects = {e.npz_sha256 for m in roots for e in m.units.values()} | staged
            for directory, keep, kind in (
                (self.objects_dir, keep_objects, "objects"),
                (self.manifests_dir, keep_manifests, "manifests"),
            ):
                for p in directory.iterdir():
                    if p.name.startswith(".tmp-"):
                        bucket = "tmp"
                    elif p.stem not in keep:
                        bucket = kind
                    else:
                        continue
                    try:
                        p.unlink()
                        removed[bucket] += 1
                    except (FileNotFoundError, PermissionError):
                        pass  # gone already / held open on Windows: retry next gc
        return removed
