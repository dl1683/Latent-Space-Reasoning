"""Donor-reused gated latent reader over a frozen Qwen3ForCausalLM (memory=None exact).

Each attached decoder layer l reads persistent latent memory M (world-state slots G and
selected detail rows D_norm) through the donor's own frozen attention projections:

    normed_x = layer.input_layernorm(x)                      # the exact self_attn input
    K_mem    = repeat_kv(k_norm(k_proj(bridge(M) + role)))   # no RoPE: position-invariant
    V_mem    = repeat_kv(v_proj(bridge(M) + role))
    Q        = q_norm(q_proj(normed_x))                      # no RoPE
    delta    = o_proj_nobias(tanh(gate)[h] * SDPA(Q, K_mem, V_mem))
    x        = x + self_attn(normed_x) + delta               # before post_attention_layernorm/MLP

Only `bridge`, `role_embed` and the per-head `gate` train; every donor weight is frozen. The
gate starts at 0 so the reader is the donor exactly at step 0, and gradients still reach the
gate from step 1 (d tanh/d gate = 1 at 0).

Mechanics: one persistent forward hook (with_kwargs) per attached `self_attn` reads the active
request's (owner, K/V) from a ContextVar, so concurrent threads and interleaved or nested
requests never see each other's memory; with no active memory the hook returns None and the
donor output is untouched. memory=None calls the base model directly with the ContextVar
cleared. Hooking self_attn (not the layer) keeps this independent of decoder-layer return
types across transformers versions. With grad enabled K/V are projected fresh per request and
never stored, so no autograd graph is shared across forward+backward calls; under no-grad they
are cached on the PreparedMemoryCache keyed on adapter/slot versions and the autocast state
(tensors without a version counter, e.g. inference-mode tensors, are rebuilt every call).
Snapshot-at-prepare: an unpinned memory prepared under no-grad stores private detached clones of every slot
tensor (G, D_norm, native_kv, slot_positions, slot_bias), so later caller edits (including `.data` writes that
bypass version counters) can never desync the memory digest or serve stale K/V; prepare again to pick up edits.
A cache prepared under grad keeps the live leaves and is never K/V-memoized when later served under no-grad.

Custody: memory built from a WorldStateArtifact (+ BoundLatentBank, snapshot) is validated fail
closed before tensors are extracted, at prepare time, on every request entry, and again after the
base model finishes but before outputs are released -- including under the zero-gate shortcut.
Each check also re-hashes the extracted slot bytes against `_slots_sha256`, so in-place edits of
the copied G / D_norm rows fail closed. Projection never reads the caller-held slot tensors: it
reads private clones verified against `_slots_sha256`, so an edit-and-revert (ABA) around the
projection cannot change the K/V. On a rejected request nothing is released: streamer events are
buffered and dropped, and a caller-supplied `past_key_values` is rolled back to its exact pre-call
layer state. Rollback is exact only for out-of-place caches, so live custody and joint mode accept
only DynamicCache (or past_key_values=None) and raise TypeError for static/in-place caches.
`past_key_values` and `streamer` are intercepted whether passed by keyword or positionally.

KV-cache binding: a `past_key_values` cache produced under memory (passed in, or returned on the output,
including every cache in a tuple `return_dict=False` output) is bound to (memory digest, custody_key) in one
process-wide registry, so EVERY reader rejects it under memory=None, not only its producer, and every reader
(additive included) rejects it under a binding that differs from any recorded one. A passed-in cache is reserved
before the call can mutate it; the reservation is released only if the call fails and provably left the cache
untouched. The digest is computed only when a cache is involved (past_key_values given, use_cache
resolved true, or live custody, where it is the pinned custody digest); cache-free scoring skips it. Reusing it with memory=None or with different memory slots raises ValueError; reusing
it under a different custody generation raises StaleWorldStateError (a ValueError subclass).
Either way the caller must prefill a fresh cache.

Native pre-RoPE KV: `LatentMemoryInput.native_kv` maps attached layer l -> (K_nat, V_nat), each
[H_kv, S, head_dim] or [B, H_kv, S, head_dim], already in the donor's own post-k_norm / v_proj
space (see `extract_attached_prerope_kv`). They are GQA-repeated to the query heads and
concatenated after any bridged slots for that layer, or read standalone (no bridge matmuls) when
there are no G / D_norm slots. They are bound into the no-grad K/V fingerprint, the
past_key_values memory digest, and the custody slot digest exactly like G / D_norm.

Null slot (opt-in, use_null_slot=True): a per-head learned `null_logit` joins the softmax as a
zero-value key, so a head can attend to "nothing". Accumulation mirrors the CPU SDPA kernel (FP32
logits and exp, exp weights rounded to the value dtype, FP32 PV accumulation, normalize last), so
null_logit = -inf reproduces the no-null SDPA output in FP32 and BF16. gate=0 and memory=None stay exact.

Digests hash every slot tensor in its original dtype (dtype + shape + raw bytes, never cast), so two
FP64 tensors that round to the same FP32 values still get distinct digests.

Joint mode (opt-in, attachment_mode="joint"): instead of a gated residual delta, memory joins the donor's
own self-attention softmax as extra keys (one shared normalizer). Each attached `self_attn.forward` gets ONE
dispatcher over a per-module stack of joint readers (`_atlas_joint_readers`; readers can be removed in any order
and the original forward returns when the stack empties). Dispatch is request-scoped through the same ContextVar;
memory=None, other owners and layers without memory delegate to the untouched original, so memory=None stays
bit-identical. Joint mode accepts only DynamicCache and rejects a nonempty cache it did not bind under memory.
On an active layer the wrapper
mirrors Qwen3Attention.forward: q/k/v + q_norm/k_norm + prompt RoPE, `past_key_values.update` exactly once
with ONLY the prompt (k, v) at native KV-head count, then

    K = [K_mem ; K_self], V = [V_mem ; V_self] (native H_kv heads), logits_mem += g_bias[h]
    attn = SDPA(Q, K, V, mask = [g_bias columns | donor causal/padding mask], is_causal=False, enable_gqa)

fixed_joint_bias (a constant float instead of the trainable g_bias) lets the mask be head-broadcast
[B|1, 1, T_q, M + T_k], or dropped entirely for 0.0 single-token unmasked decode.
memory_rope_mode="negative" rotates the stored pre-RoPE K_mem (in FP32, one cos/sin per geometry) with the donor rotary_emb to
`slot_positions - prefix_len` (prefix_len = the FULL original prefix length M, never the retained slot
count), so a full-prefix all-layer memory with g_bias=0 reproduces the concatenated [prefix, prompt]
logits; "none" leaves K_mem unrotated (ablation). Joint mode has no gate shortcut and no null sink.
slot_positions / prefix_len are bound into the custody digest, the no-grad K/V fingerprint and the
DynamicCache binding (together with both modes); the cache never stores memory slots.

slot_bias (optional): fixed non-differentiable per-slot memory-logit bias [M] | [B, M]. In joint mode it adds
onto g_bias in memory columns. In additive mode it biases bridged slots before the gate, leaving the optional
null logit alone. Additive native K/V does not accept a slot bias. It disables the mask-free decode fast
path, and is bound (dtype + shape + raw bytes) into the custody digest, the DynamicCache binding and the no-grad K/V
fingerprint. Attention never reads a cached copy: every request derives its bias from `slot_bias` itself (artifact-backed
requests a private clone verified against the custody digest, on the cache-hit path too), so an in-place edit is caught by
custody (pinned) or the binding digest (unpinned). A finite bias that overflows the query dtype raises ValueError.
None leaves every digest byte-identical.

Gemma-4 (Gemma4ForCausalLM / Gemma4ForConditionalGeneration text trunk; joint mode, native KV only, finite
fixed_joint_bias): attached layers must be global (full_attention). Non-shared attached layers are KV *producers*;
each KV-shared attached layer is a *consumer* of the last non-shared global layer with store_full_length_kv, which must
also be attached (`kv_producers`, `kv_producer_for`). native_kv is keyed by producers only and validated against
producer geometry; each producer bank is rotated once (FP32, full_attention RoPE incl. partial/proportional) and the
SAME (K_mem, V_mem) tensors are aliased to its consumers, so consumer gradients flow back into the producer leaves.
On an active layer the Gemma wrapper mirrors Gemma4TextAttention.forward: producers update the cache with prompt-only
(k, v) and publish them to shared_kv_states BEFORE memory is prepended; consumers read prompt-only (k, v) from
shared_kv_states and never touch the cache; SDPA runs with explicit KV repetition (enable_gqa=False). Active gradient
checkpointing under memory is rejected (backward replay can run after the request scope resets).

Attention-refractory handoff (joint mode, zero training): `capture_memory_attention_mass(reader)` collects, per attached
layer and forward, the LAST query row's softmax mass on the memory slots, reconstructed in FP32 outside autocast from the
same rotated q, joint keys and joint mask SDPA reads (SDPA itself is untouched; with no capture active the joint path is
bit-identical). A request's masses are staged privately and released only after its final custody check passes.
`compute_refractory_bias(masses, gamma)` = -gamma * peak-normalized mean mass, and `with_refractory_bias(memory, bias)`
returns a fresh LatentMemoryInput with that bias added to slot_bias (re-pinned under custody), so a Hop-2 request is
steered away from the slots Hop 1 consumed. gamma = 0 keeps slot_bias None (bit-exact donor-memory parity).
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import inspect
import itertools
import threading
import types
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import Cache, DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, rotate_half

from atlas.world_state import BoundLatentBank, StaleWorldStateError, WorldStateArtifact

ROLE_GLOBAL, ROLE_WITNESS = 0, 1
_PINNED_DEFAULT_LAYERS = {28: (7, 11, 15, 19, 23), 36: (11, 15, 19, 23, 27, 31)}
# (owner, {layer: (K_mem, V_mem)}, slot_bias | None, {(device, dtype): verified slot_bias cast}) of the active
# request; the memo dict is fresh per request.
_ACTIVE: contextvars.ContextVar["tuple[object, dict[int, tuple[Tensor, Tensor]], Tensor | None, dict] | None"] = \
    contextvars.ContextVar("atlas_gated_reader_active_memory", default=None)
# (owner, masses, gate_weighted). Only request-private staging lists receive layer measurements.
_MASS_COLLECTOR: contextvars.ContextVar["tuple[object, list[Tensor], bool] | None"] = \
    contextvars.ContextVar("atlas_gated_reader_memory_mass", default=None)


def default_attach_layers(num_layers: int) -> tuple[int, ...]:
    """Middle-to-upper layers spaced by min(4, L // 4); Qwen3-1.7B (28) and Qwen3-4B (36) pinned."""
    L = int(num_layers)
    if L in _PINNED_DEFAULT_LAYERS:
        return _PINNED_DEFAULT_LAYERS[L]
    return tuple(range(max(1, L // 4), L - 1, max(1, min(4, L // 4))))


def _validate_layers(layers: Sequence[int], num_layers: int) -> tuple[int, ...]:
    out = tuple(int(l) for l in layers)
    if not out:
        raise ValueError("attach_layers must be non-empty")
    if list(out) != sorted(set(out)) or out[0] < 0 or out[-1] > num_layers - 1:
        raise ValueError(f"attach_layers {out} must be sorted unique in [0, {num_layers - 1}]")
    return out


def _as_batched(x: Tensor | None, name: str) -> Tensor | None:
    if x is None:
        return None
    if not torch.is_tensor(x):
        raise TypeError(f"{name} must be a torch.Tensor")
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if x.dim() != 3:
        raise ValueError(f"{name} must be [S, d] or [B, S, d], got {tuple(x.shape)}")
    return x


def _repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """[B, Hkv, S, hd] -> [B, Hkv * n_rep, S, hd] in Qwen3 repeat_kv head order."""
    return x if n_rep == 1 else x.repeat_interleave(n_rep, dim=1)


def _text_trunk(base_model: nn.Module) -> nn.Module:
    """Decoder trunk: .model (Qwen3ForCausalLM, Gemma4ForCausalLM), .model.language_model
    (Gemma4ForConditionalGeneration) or the model itself (Qwen3Model)."""
    inner = getattr(base_model, "model", base_model)
    lm = getattr(inner, "language_model", None)
    return inner if lm is None else lm


def _text_config(base_model: nn.Module) -> Any:
    """Text decoder config (config.text_config for multimodal wrappers, else config itself)."""
    cfg = base_model.config
    get = getattr(cfg, "get_text_config", None)
    return get() if callable(get) else cfg


def _decoder_layers(base_model: nn.Module) -> nn.ModuleList:
    layers = getattr(_text_trunk(base_model), "layers", None)
    if layers is None:
        raise TypeError("base_model must expose .model.layers (Qwen3/Gemma4ForCausalLM), "
                        ".model.language_model.layers (Gemma4ForConditionalGeneration) or .layers (Qwen3Model)")
    return layers


def _params(fn: Callable[..., Any]) -> tuple[str, ...]:
    try:
        return tuple(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return ()


def _is_gemma4_attn(attn: nn.Module) -> bool:
    """Gemma4TextAttention contract: KV-sharing attributes + shared_kv_states in the CLASS forward signature
    (the instance forward may be our (*args, **kwargs) dispatcher)."""
    return (hasattr(attn, "is_kv_shared_layer") and hasattr(attn, "store_full_length_kv")
            and "shared_kv_states" in _params(type(attn).forward))


def _require_rollbackable(past: Any) -> None:
    if past is not None and (not isinstance(past, DynamicCache) or bool(getattr(past, "offloading", False))):
        # Also catches caches created inside generate() (e.g. cache_implementation="static"), before update.
        raise TypeError("joint attention requires a non-offloaded DynamicCache (or past_key_values=None); "
                        "static/in-place/offloaded caches cannot be rolled back")


def _as_batched_kv(x: Any, name: str) -> Tensor:
    if not torch.is_tensor(x):
        raise TypeError(f"{name} must be a torch.Tensor")
    if x.dim() == 3:
        x = x.unsqueeze(0)
    if x.dim() != 4:
        raise ValueError(f"{name} must be [H_kv, S, head_dim] or [B, H_kv, S, head_dim], got {tuple(x.shape)}")
    return x


# id(tensor) -> (weakref, _version) of tensors already proven finite; an in-place edit bumps _version (miss).
_FINITE_OK: dict[int, tuple[weakref.ref, int]] = {}


def _finite_memo_hit(t: Tensor) -> bool:
    e = _FINITE_OK.get(id(t))
    if e is None or e[0]() is not t:
        return False
    try:
        return e[1] == t._version
    except RuntimeError:  # no version counter (inference mode): never memoized
        return False


def _finite_memo_put(t: Tensor) -> None:
    try:
        ver = t._version
    except RuntimeError:
        return
    key = id(t)
    _FINITE_OK[key] = (weakref.ref(t, lambda _r, key=key: _FINITE_OK.pop(key, None)), ver)


# Process-wide KV-cache provenance consulted by EVERY reader: id(cache) -> (weakref, {reader owner token:
# (memory digest, custody key, adapter-state digest, donor id)}). One binding per reader that bound the cache; a
# reader may continue it only when its binding equals EVERY recorded one, so a second reader sharing a cache never
# erases the first one's and incompatible KV is never mixed. Bindings are reserved before a call can mutate the
# cache. Keyed by id with a liveness check (never by object equality); the weakref callback drops only its own entry.
# Reentrant: a finalizer may fire under the lock, and a check + reservation is one critical section.
_KV_PROVENANCE: dict[int, tuple[weakref.ref, dict[object, tuple[str, Any, str, int]]]] = {}
_KV_PROVENANCE_LOCK = threading.RLock()
# id(cache) of every past_key_values an in-flight call owns (plain or latent), from admission until its commit or full
# rollback: a second call on that cache fails closed instead of interleaving K/V writes or rolling back the owner's.
# Guarded by _KV_PROVENANCE_LOCK; the owning call holds `past` alive, so its id cannot be reused meanwhile.
_KV_INFLIGHT: set[int] = set()
# Never-reused donor token per distinct base_model object: id(model) -> (weakref, token). Keyed by id with a liveness
# check (never by object equality or hash, so equal-comparing or unhashable donors stay distinct); a recycled id after
# the donor dies gets a fresh token, and the weakref callback drops only its own entry. Guarded by _KV_PROVENANCE_LOCK.
_DONOR_IDS: dict[int, tuple[weakref.ReferenceType[Any], int]] = {}
_DONOR_ID_COUNTER = itertools.count(1)


def _donor_identity(model: nn.Module) -> int:
    """Monotonic token of the donor object: readers sharing one base_model share it; distinct donors never do."""
    key = id(model)

    def _drop(r: weakref.ReferenceType[Any], k: int = key) -> None:
        with _KV_PROVENANCE_LOCK:
            if _DONOR_IDS.get(k, (None,))[0] is r:
                del _DONOR_IDS[k]

    with _KV_PROVENANCE_LOCK:
        entry = _DONOR_IDS.get(key)
        if entry is not None and entry[0]() is model:
            return entry[1]
        token = next(_DONOR_ID_COUNTER)
        _DONOR_IDS[key] = (weakref.ref(model, _drop), token)
        return token


def _kv_provenance(cache: Any) -> dict[object, tuple[str, Any, str, int]] | None:
    """{reader owner token: binding} when any reader prefilled `cache` under latent memory, else None."""
    if cache is None:
        return None
    with _KV_PROVENANCE_LOCK:
        entry = _KV_PROVENANCE.get(id(cache))
        if entry is None or entry[0]() is not cache:
            return None
        return dict(entry[1])


def _bind_kv_provenance(cache: Any, owner: object, binding: tuple[str, Any, str, int]) -> bool:
    """Record `owner`'s binding on `cache`; True only when `owner` had no binding on it before (a new reservation)."""
    key = id(cache)

    def forget(ref: weakref.ref, key: int = key) -> None:
        with _KV_PROVENANCE_LOCK:
            entry = _KV_PROVENANCE.get(key)
            if entry is not None and entry[0] is ref:
                del _KV_PROVENANCE[key]

    with _KV_PROVENANCE_LOCK:
        entry = _KV_PROVENANCE.get(key)
        if entry is not None and entry[0]() is cache:
            new = owner not in entry[1]
            entry[1][owner] = binding
            return new
        try:
            ref = weakref.ref(cache, forget)
        except TypeError:  # not weak-referenceable: cannot carry provenance
            return False
        _KV_PROVENANCE[key] = (ref, {owner: binding})
        return True


def _reject_inflight(cache: Any) -> None:
    """Raise when another in-flight call owns `cache` (caller holds _KV_PROVENANCE_LOCK)."""
    if id(cache) in _KV_INFLIGHT:
        raise ValueError("past_key_values is already in use by another in-flight call")


def _release_inflight(cache: Any) -> None:
    """Drop the in-flight ownership the calling request took on `cache` (only its owner calls this)."""
    with _KV_PROVENANCE_LOCK:
        _KV_INFLIGHT.discard(id(cache))


def _unbind_kv_provenance(cache: Any, owner: object) -> None:
    """Drop `owner`'s binding on `cache` (and the entry once no reader holds one)."""
    with _KV_PROVENANCE_LOCK:
        entry = _KV_PROVENANCE.get(id(cache))
        if entry is None or entry[0]() is not cache:
            return
        entry[1].pop(owner, None)
        if not entry[1]:
            del _KV_PROVENANCE[id(cache)]


def _returned_kv_caches(out: Any) -> list[Any]:
    """Caches a call returned: `out.past_key_values`, or every Cache in a tuple (`return_dict=False`) output."""
    if isinstance(out, (tuple, list)):
        return [x for x in out if isinstance(x, Cache)]
    past = getattr(out, "past_key_values", None)
    return [] if past is None else [past]


def _finite_memo_forget(ts: Sequence[Tensor]) -> None:
    """Drop cached proofs for live (non-snapshot-isolated) leaves: a `.data` write keeps _version, so never trust them."""
    for t in ts:
        e = _FINITE_OK.get(id(t))
        if e is not None and e[0]() is t:
            del _FINITE_OK[id(t)]


def _all_finite(ts: Sequence[Tensor]) -> bool:
    """One batched isfinite reduction (one host sync per device) over tensors not already proven finite."""
    todo = [t for t in ts if not _finite_memo_hit(t)]
    if not todo:
        return True
    flags: dict[torch.device, list[Tensor]] = {}
    for t in todo:
        flags.setdefault(t.device, []).append(torch.isfinite(t).all())
    if not all(bool(torch.stack(f).all().item()) for f in flags.values()):
        return False
    for t in todo:
        _finite_memo_put(t)
    return True


def _cast_once(t: Tensor, device: torch.device, dtype: torch.dtype) -> Tensor:
    """t.to(device, dtype) proven finite, memoized in the active request's fresh {(device, dtype): cast} dict when `t`
    is that request's private slot_bias: every attached layer reuses ONE cast + finiteness proof (one host sync per
    request, also under torch.inference_mode where tensors carry no _version). The memo is checked before casting."""
    active = _ACTIVE.get()
    memo = active[3] if active is not None and active[2] is t else None
    key = (torch.device(device), dtype)
    if memo is not None and key in memo:
        return memo[key]
    out = t.to(device=device, dtype=dtype)
    if not _all_finite([out]):  # a finite FP64 bias can overflow BF16 / FP16 to +-inf
        raise ValueError("slot_bias overflows query dtype to non-finite")
    if memo is not None:
        memo[key] = out
    return out


def _normalize_native_kv(native_kv: Mapping[int, tuple[Tensor, Tensor]] | None, live: bool = False
                         ) -> dict[int, tuple[Tensor, Tensor]] | None:
    """-> {layer: (K, V)} sorted by layer, each a [B, H_kv, S, hd] view; validates shape agreement + finiteness.
    live=True (grad-mode leaves): finiteness is re-proven fresh, never taken from a cached proof."""
    if native_kv is None:
        return None
    if not isinstance(native_kv, Mapping) or not native_kv:
        raise ValueError("native_kv must be a non-empty mapping {layer: (K, V)} (use None for none)")
    out: dict[int, tuple[Tensor, Tensor]] = {}
    for l in sorted(int(k) for k in native_kv):
        pair = native_kv[l]
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"native_kv[{l}] must be a (K, V) pair")
        k, v = _as_batched_kv(pair[0], f"native_kv[{l}].K"), _as_batched_kv(pair[1], f"native_kv[{l}].V")
        if k.shape != v.shape or k.shape[2] < 1:
            raise ValueError(f"native_kv[{l}] K {tuple(k.shape)} / V {tuple(v.shape)} must match with S >= 1")
        out[l] = (k, v)
    ts = [t for pair in out.values() for t in pair]
    if live:
        _finite_memo_forget(ts)
    if not _all_finite(ts):
        bad = next(l for l, (k, v) in out.items() if not _all_finite([k, v]))  # failure path only
        raise ValueError(f"native_kv[{bad}] must be finite")
    return out


def _native_versions(native_kv: dict[int, tuple[Tensor, Tensor]] | None) -> tuple[Any, ...] | None:
    """Sorted (layer, id(K), id(V), K._version, V._version); None when a tensor lacks a version counter."""
    if native_kv is None:
        return ()
    try:
        return tuple((l, id(k), id(v), k._version, v._version) for l, (k, v) in sorted(native_kv.items()))
    except RuntimeError:
        return None


def _hash_tensor(t: Tensor) -> bytes:
    """Raw bytes of `t` in its original dtype (never cast: distinct FP64 values can never collide)."""
    return t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def _slots_digest(global_slots: Tensor | None, witness_slots: Tensor | None,
                  witness_rows: tuple[int, ...] | None, artifact_sha256: str | None,
                  native_kv: Mapping[int, tuple[Tensor, Tensor]] | None = None,
                  positions: tuple[Tensor | None, int | None] | None = None,
                  slot_bias: Tensor | None = None) -> str:
    """SHA-256 over (artifact SHA, witness_rows, dtype/batched shape + original-dtype bytes of each slot tensor).

    native_kv (when given) appends sorted (layer, K bytes digest, V bytes digest); None leaves the
    digest byte-identical to the G / D_norm-only digest. positions = (slot_positions, prefix_len) appends
    prefix_len + the original-dtype position bytes; (None, None) / None leave the digest unchanged.
    slot_bias appends its dtype, shape and raw bytes; None leaves the digest unchanged.
    """
    h = hashlib.sha256(f"gated-reader-slots:v1:{artifact_sha256}\n".encode("utf-8"))
    h.update(b"rows:none" if witness_rows is None else b"rows:" + np.asarray(witness_rows, np.int64).tobytes())
    for name, t in (("G", global_slots), ("W", witness_slots)):
        if t is None:
            h.update(f"\n{name}:none".encode("utf-8"))
            continue
        t = _as_batched(t, name)  # [S, d] and its [1, S, d] view hash identically
        h.update(f"\n{name}:{t.dtype}:{tuple(t.shape)}\n".encode("utf-8"))
        h.update(_hash_tensor(t))
    if native_kv is not None:
        for l in sorted(int(k) for k in native_kv):
            parts = []
            for t in native_kv[l]:
                t = _as_batched_kv(t, "native_kv")
                parts.append(f"{t.dtype}:{tuple(t.shape)}:{hashlib.sha256(_hash_tensor(t)).hexdigest()}")
            h.update(f"\nN:{l}:{parts[0]}:{parts[1]}".encode("utf-8"))
    if positions is not None and (positions[0] is not None or positions[1] is not None):
        pos, plen = positions
        h.update(f"\nP:{plen}:".encode("utf-8"))
        if pos is None:
            h.update(b"none")
        else:
            h.update(f"{pos.dtype}:{tuple(pos.shape)}:".encode("utf-8"))
            h.update(_hash_tensor(pos))
    if slot_bias is not None:
        h.update(f"\nSB:{slot_bias.dtype}:{tuple(slot_bias.shape)}:".encode("utf-8"))
        h.update(_hash_tensor(slot_bias))
    return h.hexdigest()


def _normalize_slot_bias(slot_bias: Any, live: bool = False) -> Tensor | None:
    """Validate a joint-mode per-slot memory-logit bias fail closed -> private clone (dtype/shape kept); None passes.

    Non-differentiable metadata only: floating [M] or [B, M], requires_grad False, every value finite.
    live=True (a caller-held / grad-mode tensor): finiteness is re-proven fresh, never taken from a cached proof.
    """
    if slot_bias is None:
        return None
    if not torch.is_tensor(slot_bias):
        raise TypeError("slot_bias must be a torch.Tensor")
    if slot_bias.requires_grad:
        raise ValueError("slot_bias is fixed non-differentiable metadata; requires_grad must be False")
    if not slot_bias.is_floating_point():
        raise TypeError(f"slot_bias must be a floating tensor, got {slot_bias.dtype}")
    if slot_bias.dim() not in (1, 2) or slot_bias.shape[-1] < 1 or slot_bias.shape[0] < 1:
        raise ValueError(f"slot_bias must be [M] or [B, M] with M >= 1, got {tuple(slot_bias.shape)}")
    if live:
        _finite_memo_forget([slot_bias])
    if not _all_finite([slot_bias]):
        raise ValueError("slot_bias must be finite")
    return slot_bias.detach().clone()


def _normalize_positions(slot_positions: Any, prefix_len: Any) -> tuple[Tensor | None, int | None]:
    """Validate (slot_positions, prefix_len) fail closed -> (private clone, int); (None, None) passes through.

    slot_positions: integer tensor [M_kept] or [B, M_kept] of original token positions (>= 0);
    prefix_len: the full original prefix length M, required >= max(slot_positions) + 1. Both or neither.
    """
    if slot_positions is None and prefix_len is None:
        return None, None
    if slot_positions is None or prefix_len is None:
        raise ValueError("slot_positions and prefix_len must be given together "
                         "(prefix_len is the full original prefix length M, not the retained slot count)")
    if not torch.is_tensor(slot_positions):
        raise TypeError("slot_positions must be a torch.Tensor")
    if slot_positions.is_floating_point() or slot_positions.is_complex() or slot_positions.dtype == torch.bool:
        raise TypeError(f"slot_positions must be an integer tensor, got {slot_positions.dtype}")
    if slot_positions.dim() not in (1, 2) or slot_positions.shape[-1] < 1:
        raise ValueError(f"slot_positions must be [M_kept] or [B, M_kept] with M_kept >= 1, "
                         f"got {tuple(slot_positions.shape)}")
    if isinstance(prefix_len, bool) or not isinstance(prefix_len, (int, np.integer)):
        raise TypeError(f"prefix_len must be an int, got {type(prefix_len).__name__}")
    plen = int(prefix_len)
    lo, hi = int(slot_positions.min()), int(slot_positions.max())
    if lo < 0:
        raise ValueError(f"slot_positions must be >= 0, got min {lo}")
    if plen < hi + 1:
        raise ValueError(f"prefix_len {plen} must be >= max(slot_positions) + 1 = {hi + 1}")
    return slot_positions.detach().clone(), plen


def _versions(ts: Sequence[Tensor]) -> tuple[tuple[int, int], ...] | None:
    """(id, _version) per tensor; None when any tensor lacks a version counter (inference mode)."""
    try:
        return tuple((id(t), t._version) for t in ts)
    except RuntimeError:
        return None


def _kv_cache_state(past: Any) -> tuple[list[Any], list[dict[str, Any]], dict[str, Any]] | None:
    """Shallow snapshot of a transformers Cache's layer list and per-layer state (keys/values refs)."""
    layers = getattr(past, "layers", None)
    if past is None or not isinstance(layers, list):
        return None
    return list(layers), [dict(vars(l)) for l in layers], dict(vars(past))


def _restore_kv_cache(past: Any, state: tuple[list[Any], list[dict[str, Any]], dict[str, Any]] | None) -> None:
    """Undo a rejected call: exact only for caches that update out of place (DynamicLayer torch.cat), hence
    live custody and joint mode reject every non-DynamicCache before any mutation."""
    if state is None:
        return
    layers, layer_states, cache_state = state
    vars(past).clear()
    vars(past).update(cache_state)
    past.layers[:] = layers
    for layer, st in zip(layers, layer_states):
        vars(layer).clear()
        vars(layer).update(st)


def _kv_cache_unchanged(past: Any, state: tuple[list[Any], list[dict[str, Any]], dict[str, Any]] | None) -> bool:
    """True only when `past` provably still holds exactly `state`: a non-offloaded DynamicCache (out-of-place
    updates) whose layer list and every attribute are the same objects. In-place caches are never provably clean."""
    if state is None or not isinstance(past, DynamicCache) or bool(getattr(past, "offloading", False)):
        return False
    layers, layer_states, cache_state = state
    same = lambda now, then: now.keys() == then.keys() and all(now[k] is v for k, v in then.items())
    return (len(past.layers) == len(layers) and all(a is b for a, b in zip(past.layers, layers))
            and same(vars(past), cache_state)
            and all(same(vars(l), st) for l, st in zip(layers, layer_states)))


class _BoundCall:
    """Caller's exact (args, kwargs); the signature is used only to locate named arguments wherever passed."""

    def __init__(self, sig_fn: Callable[..., Any], args: tuple, kwargs: dict) -> None:
        sig = inspect.signature(sig_fn)
        self._bound = sig.bind_partial(*args, **kwargs)  # inspection only; never used to make the call
        params = sig.parameters.values()
        self._positional = [p.name for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        self._keywordable = {p.name for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
        self._var_kw = any(p.kind is p.VAR_KEYWORD for p in params)
        self.args, self.kwargs = args, kwargs

    def _index(self, name: str) -> int | None:
        """Positional slot of `name` if the caller passed it positionally, else None."""
        if name in self.kwargs or name not in self._bound.arguments or name not in self._positional:
            return None
        idx = self._positional.index(name)
        return idx if idx < len(self.args) else None

    def get(self, name: str) -> Any:
        idx = self._index(name)
        return self.args[idx] if idx is not None else self.kwargs.get(name)

    def set(self, name: str, value: Any) -> None:
        idx = self._index(name)
        if idx is not None:
            self.args = self.args[:idx] + (value,) + self.args[idx + 1:]
        elif name in self.kwargs or name in self._keywordable or self._var_kw:
            self.kwargs = {**self.kwargs, name: value}
        else:
            raise TypeError(f"callee does not accept {name!r}")

    def __call__(self, fn: Callable[..., Any]) -> Any:
        return fn(*self.args, **self.kwargs)


class _BufferedStreamer:
    """Queues streamer put()/end() calls; replayed only after final custody passes, else dropped."""

    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []

    def put(self, value: Any) -> None:
        self.events.append(("put", value.clone() if torch.is_tensor(value) else value))

    def end(self) -> None:
        self.events.append(("end", None))

    def replay(self, target: Any) -> None:
        events, self.events = self.events, []
        for kind, value in events:
            target.put(value) if kind == "put" else target.end()


# --------------------------------------------------------------------------- data containers


def _check_slots_match_custody(
    g: Tensor | None, w: Tensor | None, artifact: WorldStateArtifact, bank: BoundLatentBank | None,
    rows: tuple[int, ...] | None,
) -> None:
    """Custody slots must BE the custody content: global_slots exactly float32 artifact.G ([K, d] or every batch
    row of [B, K, d]); witness_slots exactly float32 bank.D_norm[rows] (needs the bank and pinned rows). Slots
    unrelated to a valid artifact fail closed (StaleWorldStateError). native_kv-only memory has neither."""
    def same(t: Tensor, ref: np.ndarray) -> bool:
        t = t.detach()
        if t.dtype != torch.float32 or tuple(t.shape[-2:]) != ref.shape or t.ndim not in (2, 3):
            return False
        return bool(torch.equal(t.cpu(), torch.from_numpy(ref).expand_as(t)))

    if g is not None and not same(g, np.array(artifact.G, dtype=np.float32, copy=True)):
        raise StaleWorldStateError("global_slots do not equal the custody artifact's G (use from_world_state)")
    if w is not None:
        if bank is None or rows is None:
            raise StaleWorldStateError("witness_slots with an artifact need the bound bank and pinned witness rows")
        idx = np.array(rows, dtype=np.int64)
        if idx.size == 0 or idx.min() < 0 or idx.max() >= bank.n or not same(w, np.array(bank.D_norm[idx], np.float32)):
            raise StaleWorldStateError("witness_slots do not equal bank.D_norm[witness rows] (use from_world_state)")


@dataclass(eq=False)
class LatentMemoryInput:
    """Latent memory for one request: G slots and/or selected D_norm content rows (never queries W).

    global_slots [K, d_atlas] | [B, K, d_atlas]; witness_slots [M, d_atlas] | [B, M, d_atlas].
    native_kv {layer: (K, V)} donor pre-RoPE K/V, each [H_kv, S, head_dim] | [B, H_kv, S, head_dim].
    slot_positions [M_kept] | [B, M_kept] (integer) + prefix_len (full original prefix length M): joint-mode
    memory coordinates, given together or not at all (default arange(M_kept), prefix_len = M_kept); stored
    as a private clone.
    slot_bias [M] | [B, M] (floating, requires_grad False, finite): fixed per-slot memory-logit bias,
    stored as a private clone (see _normalize_slot_bias).
    Optional live custody refs are re-validated by the reader; build them via from_world_state.
    With custody refs, `_slots_sha256` pins the slot bytes so any in-place edit fails closed.
    """

    global_slots: Tensor | None = None
    witness_slots: Tensor | None = None
    artifact: WorldStateArtifact | None = None
    bank: BoundLatentBank | None = None
    snapshot: Any | None = None
    _artifact_sha256: str | None = field(default=None, repr=False)
    _witness_rows: tuple[int, ...] | None = field(default=None, repr=False)
    _slots_sha256: str | None = field(default=None, repr=False)
    _custody_key: tuple[Any, ...] | None = field(default=None, init=False, repr=False)
    native_kv: Mapping[int, tuple[Tensor, Tensor]] | None = None
    slot_positions: Tensor | None = None
    prefix_len: int | None = None
    slot_bias: Tensor | None = None

    def __post_init__(self) -> None:
        self.native_kv = _normalize_native_kv(self.native_kv)
        self.slot_positions, self.prefix_len = _normalize_positions(self.slot_positions, self.prefix_len)
        self.slot_bias = _normalize_slot_bias(self.slot_bias)
        if self.global_slots is None and self.witness_slots is None and self.native_kv is None:
            raise ValueError("LatentMemoryInput needs global_slots, witness_slots and/or native_kv "
                             "(use memory=None for none)")
        if (self.bank is not None or self.snapshot is not None) and self.artifact is None:
            raise ValueError("bank/snapshot custody refs require the artifact they are bound to")
        if self.artifact is None:
            return
        live = self.artifact.verify_bound_state()  # live content must equal the pin (bound_state_sha256)
        if self._artifact_sha256 is None:
            self._artifact_sha256 = live
        if self._artifact_sha256 != live:  # custody digest must be the pinned bound state
            raise StaleWorldStateError("artifact content no longer matches its pinned bound_state_sha256")
        _check_slots_match_custody(self.global_slots, self.witness_slots, self.artifact, self.bank, self._witness_rows)
        if self._slots_sha256 is None:
            self._slots_sha256 = _slots_digest(self.global_slots, self.witness_slots, self._witness_rows,
                                               self._artifact_sha256, self.native_kv, self._positions, self.slot_bias)
        snap = self.snapshot
        self._custody_key = (self._artifact_sha256, None if self.bank is None else self.bank.bank_sha256,
                             None if snap is None else (getattr(snap, "epoch_id", None),
                                                        getattr(snap, "data_version", None)))

    @property
    def _positions(self) -> tuple[Tensor | None, int | None]:
        return self.slot_positions, self.prefix_len

    @classmethod
    def from_world_state(
        cls, artifact: WorldStateArtifact, bank: BoundLatentBank | None = None,
        witness_rows: Sequence[int] | np.ndarray | Tensor | None = None, snapshot: Any | None = None,
        native_kv: Mapping[int, tuple[Tensor, Tensor]] | None = None,
        slot_positions: Tensor | None = None, prefix_len: int | None = None, slot_bias: Tensor | None = None,
    ) -> "LatentMemoryInput":
        """Validate custody fail closed, then extract G and bank.D_norm[witness_rows] (bank row order).

        Optional native_kv, (slot_positions, prefix_len) and slot_bias are pinned into the custody slot digest as
        passed (in-place edits fail closed).
        """
        if artifact.tombstoned_dirty:
            raise StaleWorldStateError("artifact has tombstoned units; recompile (G, P) before reading it")
        artifact.validate_custody_recipe()  # holds even when no snapshot is given
        if snapshot is not None:
            artifact.validate_against_snapshot(snapshot)
        if bank is not None:
            bank.validate(artifact, snapshot=snapshot)
        if witness_rows is not None and bank is None:
            raise ValueError("witness_rows index BoundLatentBank.D_norm; pass the bank")
        sha = artifact.content_sha256()
        if sha != artifact.bound_state_sha256:  # edited meta / rebound G or mask since bind() / load()
            raise StaleWorldStateError("artifact content no longer matches its pinned bound_state_sha256")
        # Read artifact.G exactly once: the private copy is what gets converted and what gets hashed below.
        G_raw = np.array(artifact.G, copy=True)
        G = torch.from_numpy(np.array(G_raw, dtype=np.float32, copy=True))
        W, rows_t = None, None
        if witness_rows is not None:
            # Private copy first: bounds check, extraction and the pinned row tuple all read these exact indices.
            src = witness_rows.detach().cpu().numpy() if torch.is_tensor(witness_rows) else witness_rows
            rows = np.array(src, dtype=np.int64, copy=True).reshape(-1)
            if rows.size == 0 or rows.min() < 0 or rows.max() >= bank.n:
                raise IndexError(f"witness_rows must be non-empty and within [0, {bank.n})")
            W = torch.from_numpy(bank.extract_rows(rows, artifact, snapshot=snapshot))  # SHA-verified bytes
            rows_t = tuple(int(r) for r in rows)
        # Bind the copied G bytes to `sha` (a swap-and-restore of artifact.G during extraction fails here) and
        # re-hash the live artifact (any other field that changed fails too).
        if (artifact.tombstoned_dirty or artifact.content_sha256(G_override=G_raw) != sha
                or artifact.content_sha256() != sha):
            raise StaleWorldStateError("artifact changed while extracting latent memory")
        artifact.validate_custody_recipe()
        if bank is not None:
            bank.validate(artifact, snapshot=snapshot)
        nkv = _normalize_native_kv(native_kv)
        pos, plen = _normalize_positions(slot_positions, prefix_len)
        sb = _normalize_slot_bias(slot_bias)
        return cls(global_slots=G, witness_slots=W, artifact=artifact, bank=bank, snapshot=snapshot,
                   _artifact_sha256=sha, _witness_rows=rows_t, native_kv=nkv, slot_positions=pos, prefix_len=plen,
                   slot_bias=sb, _slots_sha256=_slots_digest(G, W, rows_t, sha, nkv, (pos, plen), sb))

    def custody_validator(self) -> Callable[[], None]:
        """Closure re-checking the live custody refs + slot bytes; raises StaleWorldStateError on any drift."""
        return self._custody_check(lambda: (self.global_slots, self.witness_slots, self.native_kv, self._positions,
                                            self.slot_bias))

    def _custody_check(self, slots: Callable[[], tuple[Any, ...]]) -> Callable[[], None]:
        """`slots` returns the tensors actually projected, read at check time (catches rebinding too)."""
        art, bank, snap, sha = self.artifact, self.bank, self.snapshot, self._artifact_sha256
        if art is None:
            return lambda: None
        verify_slots = self._slots_verifier()

        def check() -> None:
            # Live content must equal the artifact's CURRENT pin first: a withdrawal rolled back by restoring the old
            # active_mask hashes back to `sha` but no longer to the pin moved by withdraw_units().
            if art.verify_bound_state() != sha:
                raise StaleWorldStateError("latent memory artifact content changed since extraction")
            if art.tombstoned_dirty:
                raise StaleWorldStateError("latent memory artifact was tombstoned mid-request")
            if bank is not None:
                bank.validate(art, snapshot=snap)
            # Fence after bank validation: a withdrawal/publication racing inside it still fails closed.
            if art.tombstoned_dirty:
                raise StaleWorldStateError("latent memory artifact was tombstoned during custody validation")
            art.validate_custody_recipe()
            if art.verify_bound_state() != sha:  # current pin again: a rollback inside bank.validate fails too
                raise StaleWorldStateError("latent memory artifact content changed since extraction")
            if snap is not None:
                art.validate_against_snapshot(snap)
                # Current pin AFTER the final snapshot read: a withdrawal rolled back inside it fails closed here.
                if art.verify_bound_state() != sha or art.tombstoned_dirty:
                    raise StaleWorldStateError("latent memory artifact changed during snapshot validation")
            verify_slots(*slots())

        return check

    def _slots_verifier(self) -> Callable[..., None]:
        """Closure hashing given (G, W, native_kv, (slot_positions, prefix_len), slot_bias) against `_slots_sha256`;
        no-op when unpinned."""
        rows, digest, sha = self._witness_rows, self._slots_sha256, self._artifact_sha256

        def verify(g: Tensor | None, w: Tensor | None, nkv: Mapping | None = None,
                   pos: tuple[Tensor | None, int | None] | None = None, sb: Tensor | None = None) -> None:
            if digest is not None and _slots_digest(g, w, rows, sha, nkv, pos, sb) != digest:
                raise StaleWorldStateError("latent memory slots were modified since extraction")

        return verify


@dataclass(eq=False)
class PreparedMemoryCache:
    """Request-scoped donor K/V per attached layer (no RoPE) plus the live custody validator.

    `kv` holds no-grad K/V only, (re)built lazily by the owning reader whenever the adapter
    parameters or memory tensors change in place or the autocast state differs; grad-mode
    requests project fresh K/V that are never stored here. An unpinned cache prepared under no-grad
    holds an immutable private snapshot of the slot tensors; `_prepared_under_grad` caches hold live
    leaves and are never K/V-memoized.
    """

    owner: object
    global_slots: Tensor | None
    witness_slots: Tensor | None
    validate_custody: Callable[[], None]
    live_custody: bool = False
    custody_key: tuple[Any, ...] | None = None
    slots_sha256: str | None = None
    verify_slots: Callable[..., None] = field(default=lambda g, w, n=None, p=None, sb=None: None, repr=False)
    kv: dict[int, tuple[Tensor, Tensor]] = field(default_factory=dict)
    _fingerprint: tuple[Any, ...] | None = field(default=None, repr=False)
    _digest_memo: tuple[Any, str] | None = field(default=None, repr=False)
    native_kv: dict[int, tuple[Tensor, Tensor]] | None = None
    slot_positions: Tensor | None = None
    prefix_len: int | None = None
    slot_bias: Tensor | None = None
    _prepared_under_grad: bool = field(default_factory=torch.is_grad_enabled, repr=False)

    @property
    def _positions(self) -> tuple[Tensor | None, int | None]:
        return self.slot_positions, self.prefix_len

    @property
    def _bias_versions(self) -> tuple[Any, ...] | None:
        """() without slot_bias, else its (id, _version); None when uncacheable (no version counter)."""
        return () if self.slot_bias is None else _versions([self.slot_bias])

    @property
    def _position_versions(self) -> tuple[Any, ...] | None:
        """(prefix_len, (id, _version) of slot_positions); None when uncacheable (no version counter)."""
        if self.slot_positions is None:
            return (self.prefix_len,)
        v = _versions([self.slot_positions])
        return None if v is None else (self.prefix_len, v)

    @property
    def n_slots(self) -> int:
        """Bridged G + D_norm slots plus the largest per-layer native slot count (0 = nothing to read)."""
        native = max((int(k.shape[2]) for k, _ in self.native_kv.values()), default=0) if self.native_kv else 0
        return sum(int(t.shape[1]) for t in (self.global_slots, self.witness_slots) if t is not None) + native

    @property
    def _slots(self) -> list[Tensor]:
        return [t for t in (self.global_slots, self.witness_slots) if t is not None]

    def _memory_digest(self) -> str:
        """Content digest of the exact slot tensors (custody digest when pinned, else memoized on versions).

        A cache prepared under grad holds live leaves that `.data` edits change without a version bump: its digest is
        never memoized (hashed from the current bytes every call), so a stale KV-cache binding always fails closed."""
        if self.slots_sha256 is not None:  # re-verified against the live bytes by validate_custody
            return self.slots_sha256
        if self._prepared_under_grad:
            vers = None
        else:
            vers, nvers, pvers = _versions(self._slots), _native_versions(self.native_kv), self._position_versions
            bvers = self._bias_versions
            vers = (None if vers is None or nvers is None or pvers is None or bvers is None
                    else (vers, nvers, pvers, bvers))
        if vers is not None and self._digest_memo is not None and self._digest_memo[0] == vers:
            return self._digest_memo[1]
        key = _slots_digest(self.global_slots, self.witness_slots, None, None, self.native_kv, self._positions,
                            self.slot_bias)
        self._digest_memo = None if vers is None else (vers, key)
        return key


# --------------------------------------------------------------------------- adapter


class DonorCrossAttentionAdapter(nn.Module):
    """Per-layer gated cross-attention into latent memory through the donor's frozen projections."""

    def __init__(self, d_atlas: int, hidden_size: int, n_q_heads: int, use_role_embed: bool = True,
                 use_null_slot: bool = False, joint_bias_init: float | None = None) -> None:
        super().__init__()
        self.bridge = nn.Linear(int(d_atlas), int(hidden_size), bias=True)
        self.role_embed = nn.Parameter(torch.zeros(2, int(hidden_size))) if use_role_embed else None
        self.gate = nn.Parameter(torch.zeros(int(n_q_heads)))
        self.use_null_slot = bool(use_null_slot)
        # Per-head logit of a zero-value sink key: lets a head attend to "nothing" in memory.
        self.null_logit = nn.Parameter(torch.zeros(int(n_q_heads))) if self.use_null_slot else None
        # Joint mode only: per-query-head bias on memory logits inside the shared softmax (0 = contextual prefix).
        self.g_bias = (None if joint_bias_init is None
                       else nn.Parameter(torch.full((int(n_q_heads),), float(joint_bias_init))))

    def _bridged(self, M: Tensor, role: int) -> Tensor:
        x = self.bridge(M.to(device=self.bridge.weight.device, dtype=self.bridge.weight.dtype))
        return x if self.role_embed is None else x + self.role_embed[role]

    def project_memory_kv(self, donor_attn: nn.Module, M_global: Tensor | None,
                          M_witness: Tensor | None, repeat: bool = True) -> tuple[Tensor, Tensor]:
        """-> (K_mem, V_mem) each [B, H, S_mem, head_dim] ([B, H_kv, ...] if not repeat); donor k_proj+k_norm / v_proj, no RoPE."""
        parts = [self._bridged(M, role) for M, role in ((_as_batched(M_global, "M_global"), ROLE_GLOBAL),
                                                         (_as_batched(M_witness, "M_witness"), ROLE_WITNESS))
                 if M is not None and M.shape[1] > 0]
        if not parts:
            raise ValueError("no memory slots to project")
        B = max(p.shape[0] for p in parts)
        if any(p.shape[0] not in (1, B) for p in parts):
            raise ValueError(f"memory batch sizes {[p.shape[0] for p in parts]} do not broadcast")
        x = torch.cat([p.expand(B, -1, -1) for p in parts], dim=1)
        proj = donor_attn.k_proj
        w = proj.weight
        # NF4 stores packed codes in weight. Casting activations to those
        # bytes would silently sever the gradient to the writer and bridge.
        dtype = w.dtype
        if getattr(w, "quant_state", None) is not None:
            dtype = getattr(proj, "compute_dtype", None)
        if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
            raise ValueError("memory projection requires a floating compute dtype")
        x = x.to(device=w.device, dtype=dtype)
        S, hd = x.shape[1], donor_attn.head_dim
        k = donor_attn.k_norm(donor_attn.k_proj(x).view(B, S, -1, hd)).transpose(1, 2)
        v = donor_attn.v_proj(x).view(B, S, -1, hd).transpose(1, 2)
        n_rep = donor_attn.num_key_value_groups if repeat else 1
        return _repeat_kv(k, n_rep), _repeat_kv(v, n_rep)

    @staticmethod
    def native_memory_kv(donor_attn: nn.Module, K_nat: Tensor, V_nat: Tensor,
                         repeat: bool = True) -> tuple[Tensor, Tensor]:
        """Donor pre-RoPE (K, V) [B, H_kv, S, hd] -> GQA-repeated [B, H, S, hd] (unless not repeat) on the donor device."""
        dev = donor_attn.k_proj.weight.device
        n_rep = donor_attn.num_key_value_groups if repeat else 1
        return _repeat_kv(K_nat.to(device=dev), n_rep), _repeat_kv(V_nat.to(device=dev), n_rep)

    def attend(self, donor_attn: nn.Module, normed_x: Tensor, K_mem: Tensor, V_mem: Tensor, *,
               slot_bias: Tensor | None = None, capture: list[Tensor] | None = None,
               gate_weighted: bool = False) -> Tensor:
        """Residual delta [B, T, hidden] from the same normed_x feeding self_attn; 0.0 exactly at gate 0."""
        B, T, _ = normed_x.shape
        hd = donor_attn.head_dim
        q = donor_attn.q_norm(donor_attn.q_proj(normed_x).view(B, T, -1, hd)).transpose(1, 2)
        if K_mem.shape[0] != B:
            if K_mem.shape[0] != 1:
                raise ValueError(f"memory batch {K_mem.shape[0]} != query batch {B}")
            K_mem, V_mem = K_mem.expand(B, -1, -1, -1), V_mem.expand(B, -1, -1, -1)
        mask = None
        if slot_bias is not None:
            if (slot_bias.ndim not in (1, 2) or slot_bias.shape[-1] != K_mem.shape[2]
                    or (slot_bias.ndim == 2 and slot_bias.shape[0] not in (1, B))):
                raise ValueError("slot_bias must match the memory length and broadcast to the query batch")
            mask = _cast_once(slot_bias, q.device, q.dtype).view(-1, 1, 1, K_mem.shape[2])
        if not self.use_null_slot:
            k = K_mem.to(q.dtype)
            if capture is not None:
                capture.append(_last_query_memory_mass(donor_attn, q, k, mask, k.shape[2],
                                                       self.gate if gate_weighted else None))
            o = F.scaled_dot_product_attention(q, k, V_mem.to(q.dtype), attn_mask=mask,
                                               is_causal=False, scale=donor_attn.scaling)
        else:
            # SDPA-matched accumulation: FP32 logits/exp, exp weights rounded to the value dtype, FP32 PV
            # accumulation, normalize last. The null key has value 0, so it only enters max and denominator.
            H = q.shape[1]
            k, v = K_mem.to(q.dtype), V_mem.to(q.dtype)
            with torch.autocast(device_type=q.device.type, enabled=False):
                logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * donor_attn.scaling
                if mask is not None:
                    logits = logits + mask.float()
                null = self.null_logit.float().view(1, H, 1, 1).expand(B, H, T, 1)
                m = torch.maximum(logits.amax(-1, keepdim=True), null).detach()  # softmax is shift-invariant
                e = torch.exp(logits - m)
                denom = e.sum(-1, keepdim=True) + torch.exp(null - m)
                if capture is not None:
                    mass = e[:, :, -1].detach() / denom[:, :, -1].detach()
                    capture.append(_mean_head_mass(mass, self.gate if gate_weighted else None))
                o = (torch.matmul(e.to(v.dtype).float(), v.float()) / denom).to(q.dtype)
        o = o * torch.tanh(self.gate).to(o.dtype).view(1, -1, 1, 1)
        o = o.transpose(1, 2).reshape(B, T, -1)
        proj = donor_attn.o_proj
        if getattr(proj.weight, "quant_state", None) is not None:
            # Only the module knows how to decode packed weights. Qwen3
            # uses bias-free o_proj. Never add the donor's bias twice.
            if proj.bias is not None:
                raise ValueError("packed memory output projection must be bias-free")
            return proj(o)
        return F.linear(o, proj.weight)  # o_proj bias already added by the donor path


# --------------------------------------------------------------------------- joint attention


def _joint_self_mask(attention_mask: Tensor | None, q: Tensor, T_q: int, T_k: int) -> Tensor:
    """Donor self-attention mask as an additive float mask [B|1, 1|H, T_q, T_k] in q.dtype (0 visible, -inf masked).

    None (implicit causality) -> explicit offset-causal mask: query i sits at cache offset T_k - T_q, so key j
    is visible iff j <= T_k - T_q + i. Bool masks (sdpa: True = attend) and float masks (eager) are kept exactly.
    """
    neg = float("-inf")
    if attention_mask is None:
        i = torch.arange(T_q, device=q.device).unsqueeze(1)
        j = torch.arange(T_k, device=q.device).unsqueeze(0)
        hidden = j > (T_k - T_q) + i
        return torch.zeros(T_q, T_k, dtype=q.dtype, device=q.device).masked_fill(hidden, neg).view(1, 1, T_q, T_k)
    if not torch.is_tensor(attention_mask) or attention_mask.dim() != 4:
        raise ValueError("joint attention needs a 4D (sdpa/eager) self-attention mask or None; "
                         "2D flash-attention masks are unsupported")
    m = attention_mask[..., :T_k].to(q.device)
    if m.shape[-2] != T_q or m.shape[-1] != T_k:
        raise ValueError(f"self-attention mask {tuple(attention_mask.shape)} does not cover T_q={T_q}, T_k={T_k}")
    if m.dtype == torch.bool:
        return torch.zeros(m.shape, dtype=q.dtype, device=q.device).masked_fill(~m, neg)
    return m.to(q.dtype)


def _joint_attention(attn: nn.Module, hidden_states: Tensor, position_embeddings: tuple[Tensor, Tensor] | None,
                     attention_mask: Tensor | None, past_key_values: Any, k_mem: Tensor, v_mem: Tensor,
                     g_bias: Tensor | float, slot_bias: Tensor | None = None) -> tuple[Tensor, None]:
    """Qwen3Attention.forward (transformers 5.12.1) with memory keys prepended inside the same softmax.

    k_mem / v_mem: [B|1, H_kv, M, hd], already placed (rotated or not). K/V stay at the native KV-head count
    (SDPA enable_gqa; no repeat_kv copy). The KV cache receives only the prompt (k, v), exactly once.
    g_bias: per-query-head trainable tensor [H] (mask [B, H, T_q, M + T_k]) or a fixed Python float, which
    never reads tensor values (no sync): 0.0 with T_q == 1 and no donor mask passes attn_mask=None; otherwise a
    head-broadcast [B|1, 1, T_q, M + T_k] mask unless the donor mask itself carries H_q heads.
    slot_bias [M] | [B|1, M] (fixed, joint only) is added onto the memory columns; it never takes the mask-free path.
    Returns (o_proj(attn), None) like the donor.
    """
    if position_embeddings is None:
        raise ValueError("joint attention needs the donor's position_embeddings")
    B, T = hidden_states.shape[:2]
    hd = attn.head_dim
    shape = (B, T, -1, hd)
    q = attn.q_norm(attn.q_proj(hidden_states).view(shape)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hidden_states).view(shape)).transpose(1, 2)
    v = attn.v_proj(hidden_states).view(shape).transpose(1, 2)
    _require_rollbackable(past_key_values)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, attn.layer_idx)
    return _joint_tail(attn, q, k, v, attention_mask, k_mem, v_mem, g_bias, slot_bias)


def _rope_bthd(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Gemma-4 apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2) on [B, T, H, hd] (same op order)."""
    return (x * cos.unsqueeze(2)) + (rotate_half(x) * sin.unsqueeze(2))


def _gemma4_joint_attention(attn: nn.Module, hidden_states: Tensor, position_embeddings: tuple[Tensor, Tensor] | None,
                            attention_mask: Tensor | None, shared_kv_states: Any, past_key_values: Any,
                            k_mem: Tensor, v_mem: Tensor, g_bias: Tensor | float,
                            slot_bias: Tensor | None = None) -> tuple[Tensor, None]:
    """Gemma4TextAttention.forward (transformers 5.12.1) with memory keys prepended inside the same softmax.

    Producers (not is_kv_shared_layer): k_norm + RoPE / v_norm on v_proj(x) (or the raw K when v_proj is None), the
    cache is updated with the prompt-only (k, v) exactly once, and store_full_length_kv layers publish that prompt-only
    (k, v) to shared_kv_states BEFORE memory is prepended. Consumers (is_kv_shared_layer) read the prompt-only (k, v)
    from shared_kv_states[layer_type] and never touch the cache. SDPA uses explicit KV repetition.
    """
    if position_embeddings is None:
        raise ValueError("joint attention needs the donor's position_embeddings")
    _require_rollbackable(past_key_values)
    B, T = hidden_states.shape[:2]
    hd = attn.head_dim
    cos, sin = position_embeddings
    q = _rope_bthd(attn.q_norm(attn.q_proj(hidden_states).view(B, T, -1, hd)), cos, sin).transpose(1, 2)
    if attn.is_kv_shared_layer:
        if shared_kv_states is None or attn.layer_type not in shared_kv_states:
            raise ValueError(f"KV-shared layer {attn.layer_idx} found no shared_kv_states[{attn.layer_type!r}]")
        k, v = shared_kv_states[attn.layer_type]
        k, v = k.to(q.device), v.to(q.device)
    else:
        k_raw = attn.k_proj(hidden_states).view(B, T, -1, hd)
        v_raw = attn.v_proj(hidden_states).view(B, T, -1, hd) if attn.v_proj is not None else k_raw
        k = _rope_bthd(attn.k_norm(k_raw), cos, sin).transpose(1, 2)
        v = attn.v_norm(v_raw).transpose(1, 2)
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, attn.layer_idx)
        if attn.store_full_length_kv:
            if shared_kv_states is None:
                raise ValueError(f"KV producer layer {attn.layer_idx} got shared_kv_states=None")
            shared_kv_states[attn.layer_type] = (k, v)  # prompt-only: memory is never shared through the donor dict
    return _joint_tail(attn, q, k, v, attention_mask, k_mem, v_mem, g_bias, slot_bias, explicit_repeat=True)


def _joint_tail(attn: nn.Module, q: Tensor, k: Tensor, v: Tensor, attention_mask: Tensor | None, k_mem: Tensor,
                v_mem: Tensor, g_bias: Tensor | float, slot_bias: Tensor | None = None,
                explicit_repeat: bool = False) -> tuple[Tensor, None]:
    """Shared joint softmax over [K_mem ; K_self] given rotated q [B, H, T_q, hd] and prompt (k, v) [B, H_kv, T_k, hd].

    explicit_repeat (Gemma-4, or any head_dim > 128 GQA layer): repeat KV to H heads and call SDPA with
    enable_gqa=False (fused backends reject native GQA at head_dim 512); otherwise SDPA enable_gqa.
    """
    B = q.shape[0]
    H, T_q, T_k = q.shape[1], q.shape[2], k.shape[2]
    if k_mem.shape[0] not in (1, B):
        raise ValueError(f"memory batch {k_mem.shape[0]} != query batch {B}")
    km = k_mem.to(device=k.device, dtype=k.dtype).expand(B, -1, -1, -1)
    vm = v_mem.to(device=v.device, dtype=v.dtype).expand(B, -1, -1, -1)
    M = km.shape[2]
    k_cat = torch.cat([km, k], dim=-2)  # native H_kv heads: SDPA enable_gqa maps query heads to KV groups
    v_cat = torch.cat([vm, v], dim=-2)
    if slot_bias is not None:
        if slot_bias.dim() not in (1, 2) or slot_bias.shape[-1] != M:
            raise ValueError(f"slot_bias {tuple(slot_bias.shape)} does not match {M} memory slots")
        if slot_bias.dim() == 2 and slot_bias.shape[0] not in (1, B):
            raise ValueError(f"slot_bias batch {slot_bias.shape[0]} != query batch {B}")
        sb = _cast_once(slot_bias, q.device, q.dtype).view(-1, 1, 1, M)  # cast + finite proof once per request  # [B_sb, 1, 1, M]
        self_mask = _joint_self_mask(attention_mask, q, T_q, T_k)  # [B|1, 1|H, T_q, T_k]
        if isinstance(g_bias, float):  # head-broadcast unless the donor mask carries H heads
            mem_mask = sb + g_bias
        else:
            mem_mask = sb + g_bias.to(device=q.device, dtype=q.dtype).view(1, H, 1, 1)
        b_out = max(self_mask.shape[0], mem_mask.shape[0])
        h_out = max(self_mask.shape[1], mem_mask.shape[1])
        joint_mask = torch.cat([mem_mask.expand(b_out, h_out, T_q, M), self_mask.expand(b_out, h_out, T_q, T_k)],
                               dim=-1)
    elif isinstance(g_bias, float):
        if g_bias == 0.0 and T_q == 1 and attention_mask is None:
            joint_mask = None  # one query at the end of the cache sees every memory and self key
        else:
            self_mask = _joint_self_mask(attention_mask, q, T_q, T_k)  # [B|1, 1|H, T_q, T_k]
            mem_mask = torch.full((*self_mask.shape[:3], M), g_bias, dtype=q.dtype, device=q.device)
            joint_mask = torch.cat([mem_mask, self_mask], dim=-1)
    else:
        self_mask = _joint_self_mask(attention_mask, q, T_q, T_k).expand(B, H, T_q, T_k)
        mem_mask = g_bias.to(device=q.device, dtype=q.dtype).view(1, H, 1, 1).expand(B, H, T_q, M)
        joint_mask = torch.cat([mem_mask, self_mask], dim=-1)
    col = _MASS_COLLECTOR.get()
    if col is not None:  # capture only into the active request's private staging list (see _run)
        active = _ACTIVE.get()
        if active is not None and col[0] is active[0]:
            col[1].append(_last_query_memory_mass(attn, q, k_cat, joint_mask, M))
    if explicit_repeat or (int(attn.head_dim) > 128 and H != k_cat.shape[1]):
        n_rep = H // k_cat.shape[1]
        k_cat, v_cat = _repeat_kv(k_cat, n_rep), _repeat_kv(v_cat, n_rep)
        o = F.scaled_dot_product_attention(q, k_cat, v_cat, attn_mask=joint_mask, dropout_p=0.0, is_causal=False,
                                           scale=attn.scaling, enable_gqa=False)
    else:
        o = F.scaled_dot_product_attention(q, k_cat, v_cat, attn_mask=joint_mask, dropout_p=0.0, is_causal=False,
                                           scale=attn.scaling, enable_gqa=bool(H != k_cat.shape[1]))
    o = o.transpose(1, 2).reshape(B, T_q, -1).contiguous()
    return attn.o_proj(o), None


def _mean_head_mass(mass: Tensor, gate: Tensor | None) -> Tensor:
    """Keep the relative scale of layers. Normalize only after aggregation."""
    if gate is not None:
        mass = mass * gate.detach().tanh().abs().float().view(1, -1, 1)
    mean = mass.mean(dim=1)
    return mean.squeeze(0) if mean.shape[0] == 1 else mean


def _last_query_memory_mass(attn: nn.Module, q: Tensor, k_cat: Tensor, joint_mask: Tensor | None, M: int,
                            gate: Tensor | None = None) -> Tensor:
    """The last query row's joint-softmax mass on the M memory keys, mean over query heads -> FP32 [B, M] ([M] when
    B == 1). Reconstructed outside autocast from the exact SDPA inputs (rotated q, [K_mem ; K_self] with query head h
    reading KV group h // n_rep, scale, joint mask row); detached. Grouped FP32 matmul against the native H_kv keys:
    the key bank is never replicated across query heads."""
    with torch.no_grad(), torch.amp.autocast(device_type=q.device.type, enabled=False):
        B, H, D = q.shape[0], q.shape[1], q.shape[-1]
        h_kv, S = k_cat.shape[1], k_cat.shape[2]
        q_last = q[:, :, -1, :].float().reshape(B, h_kv, H // h_kv, D)  # head h -> (group h // n_rep, h % n_rep)
        logits = torch.matmul(q_last, k_cat.float().transpose(-2, -1))  # [B, H_kv, n_rep, M + T_k]
        logits = logits.reshape(B, H, 1, S) * float(attn.scaling)
        if joint_mask is not None:
            logits = logits + joint_mask[..., -1:, :].float()
        return _mean_head_mass(torch.softmax(logits, dim=-1)[:, :, -1, :M].detach(), gate)


_JOINT_STACK, _JOINT_ORIG = "_atlas_joint_readers", "_atlas_orig_forward"


def _push_joint_reader(attn: nn.Module, entry: tuple[object, int, Callable[..., Any]]) -> None:
    """Push (owner, layer, handler) onto attn's joint-reader stack; the first push installs ONE dispatcher.

    The dispatcher reads the stack at call time and runs the handler of the reader whose memory is active
    (owner + layer); otherwise the original forward with untouched args, so memory=None stays the donor.
    """
    d = vars(attn)
    if _JOINT_STACK not in d:
        had, orig = "forward" in d, attn.forward

        def dispatch(*args: Any, **kwargs: Any) -> Any:
            active = _ACTIVE.get()
            if active is not None:
                for owner, layer_idx, handler in vars(attn).get(_JOINT_STACK, ()):
                    if owner is active[0] and layer_idx in active[1]:
                        return handler(active[1][layer_idx], args, kwargs, active[2])
            return orig(*args, **kwargs)  # exact donor path

        setattr(attn, _JOINT_STACK, ())
        setattr(attn, _JOINT_ORIG, (had, orig, dispatch))
        attn.forward = dispatch  # instance attribute: nn.Module.__call__ dispatches here
    setattr(attn, _JOINT_STACK, (*getattr(attn, _JOINT_STACK), entry))  # copy-on-write: dispatch never sees a half edit


def _pop_joint_reader(attn: nn.Module, entry: tuple[object, int, Callable[..., Any]]) -> None:
    """Remove `entry` (by identity) in any order; on empty restore the original forward and drop the stack attrs."""
    d = vars(attn)
    if _JOINT_STACK not in d:
        return
    stack = tuple(e for e in d[_JOINT_STACK] if e is not entry)
    if stack:
        setattr(attn, _JOINT_STACK, stack)
        return
    had, orig, dispatch = d[_JOINT_ORIG]
    if d.get("forward") is dispatch:  # never clobber a wrapper installed on top of ours by someone else
        if had:
            attn.forward = orig
        else:
            del attn.forward
    delattr(attn, _JOINT_STACK)
    delattr(attn, _JOINT_ORIG)


# --------------------------------------------------------------------------- reader


class GatedLatentReader(nn.Module):
    """Frozen Qwen3ForCausalLM + zero-gated donor cross-attention adapters at `attach_layers`.

    attachment_mode="additive" (default): gated residual delta (see module docstring). "joint": memory keys join
    the donor self-attention softmax (shared normalizer) with per-head `g_bias` (init joint_bias_init) and
    memory_rope_mode "negative" (rotate K_mem to slot_positions - prefix_len) or "none" (unrotated ablation).
    fixed_joint_bias (joint only): a constant memory-logit bias replacing the trainable per-head g_bias (no g_bias
    parameter is created); enables the mask-free decode / head-broadcast prefill fast paths. None (default)
    keeps the trainable g_bias untouched.
    """

    def __init__(self, base_model: nn.Module, d_atlas: int, attach_layers: Sequence[int] | None = None,
                 use_role_embed: bool = True, use_null_slot: bool = False,
                 attachment_mode: Literal["additive", "joint"] = "additive",
                 memory_rope_mode: Literal["negative", "none"] = "negative",
                 joint_bias_init: float = 0.0, fixed_joint_bias: float | None = None) -> None:
        super().__init__()
        if attachment_mode not in ("additive", "joint"):
            raise ValueError(f"attachment_mode must be 'additive' or 'joint', got {attachment_mode!r}")
        if memory_rope_mode not in ("negative", "none"):
            raise ValueError(f"memory_rope_mode must be 'negative' or 'none', got {memory_rope_mode!r}")
        joint = attachment_mode == "joint"
        if joint and use_null_slot:
            raise ValueError("attachment_mode='joint' has no null sink; use_null_slot must be False")
        if joint and not np.isfinite(float(joint_bias_init)):
            raise ValueError("joint_bias_init must be finite")
        if fixed_joint_bias is not None:
            if not joint:
                raise ValueError("fixed_joint_bias only applies to attachment_mode='joint'")
            if isinstance(fixed_joint_bias, bool) or not isinstance(fixed_joint_bias, (int, float, np.floating)):
                raise TypeError(f"fixed_joint_bias must be a float or None, got {type(fixed_joint_bias).__name__}")
            if not np.isfinite(float(fixed_joint_bias)):
                raise ValueError("fixed_joint_bias must be finite")
            if float(joint_bias_init) != 0.0:
                raise ValueError("fixed_joint_bias replaces the trainable g_bias; leave joint_bias_init at 0.0")
        self._fixed_joint_bias = None if fixed_joint_bias is None else float(fixed_joint_bias)
        self.attachment_mode, self.memory_rope_mode = attachment_mode, memory_rope_mode
        cfg = _text_config(base_model)
        self.base_model = base_model
        base_model.requires_grad_(False)
        L = int(cfg.num_hidden_layers)
        self.attach_layers = _validate_layers(default_attach_layers(L) if attach_layers is None else attach_layers, L)
        self.d_atlas = int(d_atlas)
        layers = _decoder_layers(base_model)
        self._gemma4 = any(_is_gemma4_attn(layers[l].self_attn) for l in self.attach_layers)
        if self._gemma4:
            if not joint:
                raise ValueError("Gemma-4 support is attachment_mode='joint' only (native KV)")
            if fixed_joint_bias is None:
                raise ValueError("Gemma-4 joint mode needs a finite fixed_joint_bias (e.g. 0.0); "
                                 "a trainable g_bias is out of scope for this port")
        if joint:
            sliding = [l for l in self.attach_layers
                       if getattr(layers[l].self_attn, "sliding_window", None) is not None
                       or getattr(layers[l].self_attn, "layer_type", None) == "sliding_attention"]
            if sliding:
                raise ValueError(f"attachment_mode='joint' does not support sliding-window layers {sliding}")
        self._kv_producer_for = self._producer_map(layers)
        self._kv_producers = tuple(sorted(set(self._kv_producer_for.values())))
        ref = next(base_model.parameters())
        self.adapters = nn.ModuleDict({
            str(l): DonorCrossAttentionAdapter(d_atlas, cfg.hidden_size, cfg.num_attention_heads, use_role_embed,
                                               use_null_slot,
                                               float(joint_bias_init) if joint and fixed_joint_bias is None else None)
            for l in self.attach_layers}).to(device=ref.device)
        self._owner = object()  # also this reader's identity in the process-wide KV-cache provenance registry
        # (per-tensor metadata, private bitwise copy of the adapter state, its SHA-256); see _adapter_state_digest.
        self._adapter_digest_memo: tuple[Any, Any, str] | None = None
        self._adapter_digest_lock = threading.Lock()
        self._hooks: list[Any] = []
        # joint mode: (self_attn, our stack entry) pushed onto that self_attn's shared dispatcher stack
        self._wrapped: list[tuple[nn.Module, tuple[object, int, Callable[..., Any]]]] = []
        if not joint:
            self._hooks = [layers[l].self_attn.register_forward_hook(self._make_hook(l), with_kwargs=True)
                           for l in self.attach_layers]
            return
        for l in self.attach_layers:
            attn = layers[l].self_attn
            entry = (self._owner, l, self._make_joint_handler(l, attn))
            _push_joint_reader(attn, entry)
            self._wrapped.append((attn, entry))

    def _producer_map(self, layers: nn.ModuleList) -> dict[int, int]:
        """{attached layer: the layer whose K/V it reads}; identity except Gemma-4 KV-shared consumers, which map to the
        last non-shared layer of their type with store_full_length_kv (it must be attached too: fail closed)."""
        out: dict[int, int] = {}
        for l in self.attach_layers:
            attn = layers[l].self_attn
            if not (_is_gemma4_attn(attn) and attn.is_kv_shared_layer):
                out[l] = l
                continue
            src = [j for j in range(l) if _is_gemma4_attn(layers[j].self_attn)
                   and not layers[j].self_attn.is_kv_shared_layer and layers[j].self_attn.store_full_length_kv
                   and layers[j].self_attn.layer_type == attn.layer_type]
            if not src:
                raise ValueError(f"KV-shared layer {l} has no store_full_length_kv producer of type {attn.layer_type!r}")
            if src[-1] not in self.attach_layers:
                raise ValueError(f"KV-shared layer {l} reads producer layer {src[-1]}, which is not attached; "
                                 f"attach it too (attach_layers={self.attach_layers})")
            out[l] = src[-1]
        return out

    @property
    def kv_producers(self) -> tuple[int, ...]:
        """Sorted attached layers that own K/V (native_kv keys); every attached layer for Qwen3."""
        return self._kv_producers

    @property
    def kv_producer_for(self) -> Mapping[int, int]:
        """Read-only {attached layer: producer layer} (identity for producers; Gemma-4 KV-shared consumers map to
        their store_full_length_kv producer)."""
        return types.MappingProxyType(self._kv_producer_for)

    # -- hook ---------------------------------------------------------------
    def _make_hook(self, layer_idx: int):
        key, owner = str(layer_idx), self._owner

        def hook(module: nn.Module, args: tuple, kwargs: dict, output: Any) -> Any:
            active = _ACTIVE.get()
            if active is None or active[0] is not owner or layer_idx not in active[1]:
                return None
            normed_x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            col = _MASS_COLLECTOR.get()
            capture = col[1] if col is not None and col[0] is owner else None
            delta = self.adapters[key].attend(module, normed_x, *active[1][layer_idx],
                                              slot_bias=active[2], capture=capture,
                                              gate_weighted=col[2] if capture is not None else False)
            if isinstance(output, tuple):
                return (output[0] + delta.to(output[0].dtype), *output[1:])
            return output + delta.to(output.dtype)

        return hook

    @property
    def fixed_joint_bias(self) -> float | None:
        """Constant joint memory-logit bias (None = trainable g_bias); read-only so attention and the KV-cache
        binding digest can never disagree."""
        return self._fixed_joint_bias

    def _make_joint_handler(self, layer_idx: int, attn: nn.Module):
        """Joint-attention body for this reader at `layer_idx`; called by the shared dispatcher when active."""
        key = str(layer_idx)
        gemma4 = _is_gemma4_attn(attn)
        # Gemma-4's 4th positional argument is shared_kv_states (past_key_values is 5th).
        names = (("hidden_states", "position_embeddings", "attention_mask", "shared_kv_states", "past_key_values")
                 if gemma4 else ("hidden_states", "position_embeddings", "attention_mask", "past_key_values"))
        fixed = self.fixed_joint_bias

        def handler(kv: tuple[Tensor, Tensor], args: tuple, kwargs: dict, slot_bias: Tensor | None = None) -> Any:
            got = [kwargs[n] if n in kwargs else (args[i] if i < len(args) else None) for i, n in enumerate(names)]
            body = _gemma4_joint_attention if gemma4 else _joint_attention  # module globals, resolved per call
            return body(attn, *got, *kv, self.adapters[key].g_bias if fixed is None else fixed, slot_bias)

        return handler

    def remove_hooks(self) -> None:
        """Remove additive hooks and pop this reader's joint entries (any order; idempotent).

        When a self_attn's reader stack empties, its original forward is restored (instance attribute deleted
        when there was none) and the stack attributes are removed.
        """
        for h in self._hooks:
            h.remove()
        self._hooks = []
        for attn, entry in self._wrapped:
            _pop_joint_reader(attn, entry)
        self._wrapped = []

    # -- memory -------------------------------------------------------------
    def trainable_parameters(self) -> Iterator[nn.Parameter]:
        return self.adapters.parameters()

    def _fingerprint(self, cache: PreparedMemoryCache, _adapter_digest: str | None = None) -> tuple[Any, ...] | None:
        """No-grad K/V cache key: adapter/slot versions + autocast state + adapter content digest; None = uncacheable.

        The content digest is required: in-place `p.data` edits bypass autograd version counters, so versions
        alone would serve stale K/V on a fresh forward (past_key_values=None). `_adapter_digest` is the request's
        single entry digest (see _run); None computes it fresh. A cache prepared under grad holds live training leaves:
        never memoized (None)."""
        if cache._prepared_under_grad:
            return None
        vers, nvers = _versions(list(self.adapters.parameters()) + cache._slots), _native_versions(cache.native_kv)
        pvers, bvers = cache._position_versions, cache._bias_versions
        if vers is None or nvers is None or pvers is None or bvers is None:
            return None
        dev = next(self.base_model.parameters()).device.type
        try:
            autocast = (torch.is_autocast_enabled(dev), torch.get_autocast_dtype(dev))
        except (RuntimeError, TypeError, ValueError):
            autocast = (torch.is_autocast_enabled(), None)
        digest = self._adapter_state_digest() if _adapter_digest is None else _adapter_digest
        return vers + (nvers, pvers, bvers, autocast, digest)

    def gates_all_zero(self) -> bool:
        return all(bool(torch.all(a.gate == 0)) for a in self.adapters.values())

    def prepare_memory(self, memory: LatentMemoryInput, _adapter_digest: str | None = None) -> PreparedMemoryCache:
        """Validate custody, then project donor K/V once under no-grad (skipped under the zero-gate shortcut).

        Unpinned (`memory._slots_sha256 is None`) under no-grad: snapshot-at-prepare -- the cache stores private
        detached clones of G, D_norm, native_kv and the normalized slot_positions / slot_bias, so later caller edits
        never reach it. Pinned memory keeps the caller tensors (custody re-hashes them); grad mode keeps live leaves."""
        if not isinstance(memory, LatentMemoryInput):
            raise TypeError("prepare_memory expects a LatentMemoryInput")
        g0, w0, n0, p0, b0 = memory.global_slots, memory.witness_slots, memory.native_kv, memory._positions, \
            memory.slot_bias
        memory._custody_check(lambda: (g0, w0, n0, p0, b0))()
        g, w = _as_batched(g0, "global_slots"), _as_batched(w0, "witness_slots")
        for t, name in ((g, "global_slots"), (w, "witness_slots")):
            if t is not None and t.shape[-1] != self.d_atlas:
                raise ValueError(f"{name} last dim {t.shape[-1]} != d_atlas {self.d_atlas}")
        if self._gemma4 and (g is not None or w is not None):
            raise ValueError("Gemma-4 joint support is native-KV-only: bridged global_slots / witness_slots are "
                             "out of scope for this port")
        under_grad = torch.is_grad_enabled()  # grad mode keeps live leaves: their finiteness is always re-proven fresh
        nkv = _normalize_native_kv(n0, live=under_grad)
        if nkv is not None:
            cfg, layers = _text_config(self.base_model), _decoder_layers(self.base_model)
            for l, (k, _v) in nkv.items():
                if l not in self.attach_layers:
                    raise ValueError(f"native_kv layer {l} not in attach_layers {self.attach_layers}")
                if l not in self._kv_producers:
                    raise ValueError(f"native_kv layer {l} is a KV-shared consumer of producer "
                                     f"{self._kv_producer_for[l]}; key native_kv by producers {self._kv_producers}")
                attn = layers[l].self_attn
                hd = int(attn.head_dim)
                # Gemma-4: producer geometry from the module itself (k_proj rows), which follows the donor's own
                # attention_k_eq_v / num_global_key_value_heads rule exactly.
                hkv = int(attn.k_proj.out_features) // hd if _is_gemma4_attn(attn) else int(cfg.num_key_value_heads)
                if k.shape[1] != hkv or k.shape[3] != hd:
                    raise ValueError(f"native_kv[{l}] shape {tuple(k.shape)} needs H_kv={hkv}, head_dim={hd}")
        pos, plen = _normalize_positions(*p0)
        if pos is not None:
            if self.attachment_mode != "joint":
                raise ValueError("slot_positions / prefix_len only apply to attachment_mode='joint'")
            self._check_slot_counts(g, w, nkv, int(pos.shape[-1]), "slot_positions")
        sb = _normalize_slot_bias(b0, live=under_grad)
        if sb is not None:
            if self.attachment_mode != "joint" and nkv:
                raise ValueError("slot_bias on native K/V requires attachment_mode='joint'")
            self._check_slot_counts(g, w, nkv, int(sb.shape[-1]), "slot_bias")
        if not under_grad and memory._slots_sha256 is None:  # immutable snapshot-at-prepare (unpinned, no-grad)
            # Cloned outside inference mode: versioned tensors even under torch.inference_mode(), so the K/V and
            # digest memos key on them (no re-projection / re-hash per request).
            with torch.no_grad(), torch.inference_mode(False):
                snap = lambda t: None if t is None else t.detach().clone()
                g, w, pos, sb = snap(g), snap(w), snap(pos), snap(sb)
                nkv = None if nkv is None else {l: (snap(k), snap(v)) for l, (k, v) in nkv.items()}
            # Finiteness proven on the private snapshot itself, never inherited from caller tensors (a `.data` NaN
            # write keeps the caller's version, so its old proof would be stale); one batched sync per prepare.
            fin = [t for pair in (nkv or {}).values() for t in pair] + ([] if sb is None else [sb])
            if fin and not _all_finite(fin):
                bad = next((l for l, (k, v) in (nkv or {}).items() if not _all_finite([k, v])), None)
                raise ValueError("slot_bias must be finite" if bad is None else f"native_kv[{bad}] must be finite")
        else:
            pos, sb = memory.slot_positions, memory.slot_bias
        cache = PreparedMemoryCache(owner=self._owner, global_slots=g, witness_slots=w, validate_custody=lambda: None,
                                    live_custody=memory.artifact is not None, custody_key=memory._custody_key,
                                    slots_sha256=memory._slots_sha256, verify_slots=memory._slots_verifier(),
                                    native_kv=nkv, slot_positions=pos, prefix_len=plen,
                                    slot_bias=sb, _prepared_under_grad=under_grad)
        # Later checks hash the cache's current slot fields: the exact tensors _project reads.
        cache.validate_custody = memory._custody_check(lambda: (cache.global_slots, cache.witness_slots,
                                                                cache.native_kv, cache._positions, cache.slot_bias))
        if not self._shortcut(cache) and not torch.is_grad_enabled():
            self._kv_for(cache, _adapter_digest=_adapter_digest)
        return cache

    def _shortcut(self, cache: PreparedMemoryCache) -> bool:
        """Exact donor shortcut: no slots, or (additive only) all gates zero under no-grad. Joint mode has no gate."""
        if cache.n_slots == 0:
            return True
        return self.attachment_mode == "additive" and not torch.is_grad_enabled() and self.gates_all_zero()

    def _check_slot_counts(self, g: Tensor | None, w: Tensor | None, nkv: Mapping[int, tuple[Tensor, Tensor]] | None,
                           n_slots: int, name: str) -> None:
        """Every memory-bearing layer must carry exactly `n_slots` (len of slot_positions / slot_bias) bridged + native."""
        n_bridged = sum(int(t.shape[1]) for t in (g, w) if t is not None)
        layers = self.attach_layers if n_bridged else tuple(sorted(nkv or {}))
        for l in layers:
            n = n_bridged + (int(nkv[l][0].shape[2]) if nkv and l in nkv else 0)
            if n != n_slots:
                raise ValueError(f"{name} has {n_slots} slots but layer {l} memory has {n}")

    def _place_memory(self, kv: dict[int, tuple[Tensor, Tensor]], pos: Tensor | None, plen: int | None
                      ) -> dict[int, tuple[Tensor, Tensor]]:
        """Joint mode: rotate each producer's K_mem to slot_positions - prefix_len (default -M..-1); 'none' keeps it.

        One FP32 (cos, sin) per unique (device, M, layer_type) geometry (positions are fixed for the call), shared by
        every layer; the rotation runs in FP32 and casts once back to K's dtype. When the rotary embedding takes a
        layer_type (Gemma-4) the producer's own layer_type selects its RoPE (full_attention: proportional / partial).
        Each KV-shared consumer then receives the SAME rotated (K_mem, V_mem) tensors as its producer (no copy).
        """
        if pos is not None:
            pos, plen = _normalize_positions(pos, plen)  # re-validated on the exact tensor used (fail closed)
        for l, (k, _v) in kv.items():
            if pos is not None and int(pos.shape[-1]) != int(k.shape[2]):
                raise ValueError(f"slot_positions has {int(pos.shape[-1])} slots but layer {l} memory has {k.shape[2]}")
            if pos is not None and pos.dim() == 2 and pos.shape[0] not in (1, k.shape[0]) and k.shape[0] != 1:
                raise ValueError(f"slot_positions batch {pos.shape[0]} does not broadcast with memory batch {k.shape[0]}")
        if self.memory_rope_mode == "none":
            return self._alias_consumers(kv)
        rot = _text_trunk(self.base_model).rotary_emb
        typed = "layer_type" in _params(type(rot).forward)
        layers = _decoder_layers(self.base_model) if typed else None
        out: dict[int, tuple[Tensor, Tensor]] = {}
        geom: dict[tuple[torch.device, int, str | None], tuple[Tensor, Tensor]] = {}
        for l, (k, v) in kv.items():
            M = int(k.shape[2])
            lt = getattr(layers[l].self_attn, "layer_type", None) if typed else None
            cs = geom.get((k.device, M, lt))
            if cs is None:
                p = (torch.arange(M, device=k.device) - M if pos is None
                     else pos.to(device=k.device, dtype=torch.long) - int(plen))
                p = p.view(1, M) if p.dim() == 1 else p
                # FP32 dummy x: rotary_emb returns FP32 cos/sin [Bp, M, hd]; negative positions are plain angles.
                dummy = torch.empty(1, dtype=torch.float32, device=k.device)
                cos, sin = rot(dummy, p) if lt is None else rot(dummy, p, layer_type=lt)
                cs = geom[(k.device, M, lt)] = (cos.float().unsqueeze(1), sin.float().unsqueeze(1))
            kf = k.float()
            out[l] = ((kf * cs[0] + rotate_half(kf) * cs[1]).to(k.dtype), v)
        return self._alias_consumers(out)

    def _alias_consumers(self, kv: dict[int, tuple[Tensor, Tensor]]) -> dict[int, tuple[Tensor, Tensor]]:
        """Give every attached KV-shared consumer its producer's exact (K_mem, V_mem) tensors (identity for Qwen3)."""
        extra = {c: kv[p] for c, p in self._kv_producer_for.items() if c != p and p in kv and c not in kv}
        return {**kv, **extra} if extra else kv

    def _verified_bias(self, cache: PreparedMemoryCache) -> Tensor | None:
        """This request's attention bias, derived from `cache.slot_bias` itself (never a cached copy): a private clone,
        verified against the custody digest when pinned (ALWAYS, even if the bias was cleared to None after pinning),
        re-validated finite and staged on the donor device."""
        sb = None if cache.slot_bias is None else cache.slot_bias.detach().clone()
        if cache.slots_sha256 is not None:
            cache.verify_slots(cache.global_slots, cache.witness_slots, cache.native_kv, cache._positions, sb)
        if sb is None:
            return None
        return _normalize_slot_bias(sb).to(device=next(self.base_model.parameters()).device)

    def _project(self, cache: PreparedMemoryCache) -> tuple[dict[int, tuple[Tensor, Tensor]], Tensor | None]:
        """-> ({layer: (K_mem, V_mem)}, this request's verified slot_bias clone on the donor device, or None)."""
        g, w, nkv, sb = cache.global_slots, cache.witness_slots, cache.native_kv, cache.slot_bias
        pos, plen = cache._positions
        # Live (grad-prepared, unpinned) leaves: `.data` writes keep _version, so cached finiteness proofs are never
        # trusted. Pinned tensors are re-cloned below (fresh, never memo hits); private snapshots keep the memo.
        live = cache._prepared_under_grad and cache.slots_sha256 is None
        if cache.slots_sha256 is not None:
            # ABA-proof: project only private clones whose bytes are verified against the custody
            # digest, never caller-held tensors that could be edited and reverted around projection.
            g = None if g is None else g.detach().clone()
            w = None if w is None else w.detach().clone()
            nkv = None if nkv is None else {l: (k.detach().clone(), v.detach().clone()) for l, (k, v) in nkv.items()}
            pos = None if pos is None else pos.detach().clone()
            sb = None if sb is None else sb.detach().clone()
            cache.verify_slots(g, w, nkv, (pos, plen), sb)
        if sb is not None:
            sb = _normalize_slot_bias(sb, live=live).to(device=next(self.base_model.parameters()).device)  # staged once
        joint = self.attachment_mode == "joint"
        rep = {"repeat": False} if joint else {}  # joint keeps native KV heads (repeated after concat)
        layers = _decoder_layers(self.base_model)
        bridged = any(t is not None and t.shape[1] > 0 for t in (g, w))
        out: dict[int, tuple[Tensor, Tensor]] = {}
        if bridged:
            ref = next(iter(self.adapters.values())).bridge.weight  # stage once, not per adapter
            g, w = (None if t is None else t.to(device=ref.device, dtype=ref.dtype) for t in (g, w))
            out = {l: self.adapters[str(l)].project_memory_kv(layers[l].self_attn, g, w, **rep)
                   for l in self.attach_layers}
        fin = [t for pair in (nkv or {}).values() for t in pair]
        if live:
            _finite_memo_forget(fin)
        if fin and not _all_finite(fin):
            bad = next(l for l, (k, v) in nkv.items() if not _all_finite([k, v]))
            raise ValueError(f"native_kv[{bad}] must be finite")
        for l, (k_nat, v_nat) in (nkv or {}).items():
            kn, vn = DonorCrossAttentionAdapter.native_memory_kv(layers[l].self_attn, k_nat, v_nat, **rep)
            if l not in out:
                out[l] = (kn, vn)  # standalone: no bridge matmuls
                continue
            kb, vb = out[l]
            B = max(kb.shape[0], kn.shape[0])
            if any(b not in (1, B) for b in (kb.shape[0], kn.shape[0])):
                raise ValueError(f"bridged batch {kb.shape[0]} and native_kv batch {kn.shape[0]} do not broadcast")
            ex = lambda t: t.expand(B, -1, -1, -1)
            out[l] = (torch.cat([ex(kb), ex(kn.to(kb.dtype))], dim=2), torch.cat([ex(vb), ex(vn.to(vb.dtype))], dim=2))
        return (self._place_memory(out, pos, plen) if joint else out), sb

    def _kv_for(self, cache: PreparedMemoryCache, _adapter_digest: str | None = None
                ) -> tuple[dict[int, tuple[Tensor, Tensor]], Tensor | None]:
        """(K/V, slot_bias) for one request: K/V fresh (never stored) under grad, cached by fingerprint under no-grad;
        slot_bias always a fresh verified clone of `cache.slot_bias` (no mutable cached bias can bypass custody)."""
        if torch.is_grad_enabled():
            return self._project(cache)
        fp = self._fingerprint(cache, _adapter_digest=_adapter_digest)
        if fp is None or not cache.kv or cache._fingerprint != fp:
            cache.kv, sb = self._project(cache)  # the bias is returned per request, never stored on the cache
            cache._fingerprint = fp
            return cache.kv, sb
        return cache.kv, self._verified_bias(cache)

    @contextlib.contextmanager
    def memory_scope(self, memory: LatentMemoryInput | PreparedMemoryCache | None,
                     _adapter_digest: str | None = None) -> Iterator[PreparedMemoryCache | None]:
        """Activate `memory` for this context only; always restores the previous state on exit.

        `_adapter_digest` (internal): the calling request's single adapter-state digest, threaded to prepare_memory /
        _kv_for so one request scans the adapter state once; None computes it fresh (direct callers)."""
        if memory is None:
            token = _ACTIVE.set(None)
            try:
                yield None
            finally:
                _ACTIVE.reset(token)
            return
        if isinstance(memory, PreparedMemoryCache):
            cache = memory
            if cache.owner is not self._owner:
                raise ValueError("PreparedMemoryCache belongs to a different GatedLatentReader")
            cache.validate_custody()  # entry check, also under the zero-gate shortcut
        else:
            cache = self.prepare_memory(memory, _adapter_digest=_adapter_digest)  # validated just now
        active = (None if self._shortcut(cache)
                  else (self._owner, *self._kv_for(cache, _adapter_digest=_adapter_digest), {}))  # fresh per-request memo
        token = _ACTIVE.set(active)
        try:
            yield cache
        finally:
            _ACTIVE.reset(token)

    # -- past_key_values binding --------------------------------------------
    def _check_kv_binding(self, past: Any, binding: tuple[str, Any, str, int] | None) -> None:
        """Fail closed when a latent-conditioned cache is reused without the memory/custody it was built under.

        memory=None rejects a cache ANY reader prefilled under memory. With memory, every reader (additive included)
        checks its binding against EVERY recorded one, this reader's and other readers' alike, so A(memory A) ->
        B(memory B) -> A(memory A) never mixes incompatible K/V. Joint mode with active memory also rejects a
        nonempty cache this reader never bound (donor-prefilled or another reader's): its prompt K/V were not
        produced under this memory. Raised before any cache mutation.
        """
        if past is None:
            return
        prov = _kv_provenance(past)
        if prov and binding is None:
            raise ValueError("past_key_values was prefilled with latent memory; memory=None needs a fresh prefill")
        if (binding is not None and self.attachment_mode == "joint" and (prov is None or self._owner not in prov)
                and int(getattr(past, "get_seq_length", lambda: 0)()) > 0):
            raise ValueError("past_key_values already holds tokens not prefilled by this joint reader under "
                             "memory (donor or another reader's cache); prefill a fresh cache")
        for bound in (prov or {}).values():
            if bound[1] != binding[1]:
                raise StaleWorldStateError("past_key_values was prefilled under a different custody generation; "
                                           "prefill a fresh cache")
            if bound[0] != binding[0]:
                raise ValueError("past_key_values was prefilled with different latent memory; prefill a fresh cache")
            if bound[2] != binding[2]:
                raise ValueError("past_key_values was prefilled under different adapter/gate parameter values; its "
                                 "upper-layer K/V are stale; prefill a fresh cache")
            if bound[3] != binding[3]:
                raise ValueError("past_key_values was prefilled under a different donor model; prefill a fresh cache")

    def _bind_kv(self, binding: tuple[str, Any, str, int], *caches: Any) -> None:
        for c in caches:
            if c is not None:
                _bind_kv_provenance(c, self._owner, binding)

    def _adapter_state_digest(self) -> str:
        """SHA-256 over every adapter/gate parameter and buffer (name, dtype, shape, raw bytes).

        Content-based on purpose: in-place edits through `p.data` (and `p.data = ...` swaps) bypass autograd
        version counters, so a revision counter alone could serve stale cached K/V. The bytes are re-hashed
        only when they change: a device-side bitwise compare against a private copy (one host sync for
        single-device adapters) returns the memoized digest otherwise."""
        named = [(n, t.detach()) for n, t in (*self.adapters.named_parameters(), *self.adapters.named_buffers())]
        meta = tuple((n, t.dtype, tuple(t.shape), t.device) for n, t in named)
        with self._adapter_digest_lock, torch.no_grad(), torch.inference_mode(False):
            flat = [t.reshape(-1).view(torch.uint8) for _, t in named]
            cur = torch.cat(flat) if flat and len({b.device for b in flat}) == 1 else None
            memo = self._adapter_digest_memo
            if memo is not None and memo[0] == meta:
                same = (torch.equal(cur, memo[1]) if cur is not None
                        else all(torch.equal(a, b) for a, b in zip(flat, memo[1])))
                if same:
                    return memo[2]
            h = hashlib.sha256()
            for (n, t), b in zip(named, flat):
                h.update(f"{n}|{t.dtype}|{tuple(t.shape)}|{b.numel()}|".encode("utf-8"))
                h.update(b.cpu().numpy().tobytes())
            digest = h.hexdigest()
            snap = cur.clone() if cur is not None else [b.clone() for b in flat]
            self._adapter_digest_memo = (meta, snap, digest)
            return digest

    def _binding_digest(self, cache: PreparedMemoryCache) -> str:
        """Memory digest for KV-cache binding; joint mode also binds both modes and any fixed_joint_bias
        (additive and trainable-bias joint digests unchanged)."""
        d = cache._memory_digest()
        if self.attachment_mode == "additive":
            return d
        tag = "" if self.fixed_joint_bias is None else f"fixed={self.fixed_joint_bias!r}:"
        return hashlib.sha256(f"joint:{self.memory_rope_mode}:{tag}{d}".encode("utf-8")).hexdigest()

    def _kv_binding(self, cache: PreparedMemoryCache, _adapter_digest: str | None = None) -> tuple[str, Any, str, int]:
        """(memory digest, custody key, adapter-state digest, donor id) a KV cache is bound to: a cache prefilled
        under other memory, another custody generation, other adapter/gate parameter values, or another donor model
        object is never continued. `_adapter_digest`: the request's single entry digest (see _run); None computes it
        fresh."""
        return (self._binding_digest(cache), cache.custody_key,
                self._adapter_state_digest() if _adapter_digest is None else _adapter_digest,
                _donor_identity(self.base_model))

    # -- entry points --------------------------------------------------------
    def _needs_binding(self, call: _BoundCall, past: Any, cache: PreparedMemoryCache) -> bool:
        """True when this call reads or may produce a KV cache (or under live custody, where it is free)."""
        if past is not None or cache.live_custody:
            return True
        use_cache = call.get("use_cache")
        if use_cache is None:
            use_cache = getattr(self.base_model.config, "use_cache", True)
        return bool(use_cache)

    def _run(self, fn: Callable[..., Any], sig_fn: Callable[..., Any], args: tuple, kwargs: dict, memory: Any,
             buffer_streamer: bool) -> Any:
        """One request. Under no-grad with memory, the adapter state is scanned ONCE at entry and that digest keys
        the K/V memo and every KV-cache binding of this call. Contract: adapter/gate parameters and buffers are not
        mutated mid-call (by callbacks, streamers or concurrent writers); edits between calls are always detected."""
        call = _BoundCall(sig_fn, args, kwargs)  # positional and keyword past_key_values/streamer alike
        past = call.get("past_key_values")
        if memory is None:
            if past is not None:  # admit exclusively: a concurrent latent call cannot reserve `past` until this ends
                with _KV_PROVENANCE_LOCK:
                    _reject_inflight(past)
                    self._check_kv_binding(past, None)
                    _KV_INFLIGHT.add(id(past))
            try:
                with self.memory_scope(None):
                    return call(fn)
            finally:
                if past is not None:
                    _release_inflight(past)
        # GradientCheckpointingLayer.__call__ only checkpoints when `self.gradient_checkpointing and self.training`.
        if torch.is_grad_enabled() and any(getattr(m, "gradient_checkpointing", False) is True and m.training
                                           for m in self.base_model.modules()):
            raise ValueError("gradient checkpointing is active on the donor: its backward recompute can replay "
                             "attention after the memory scope resets; disable it to train under memory")
        # One request-local adapter-state scan (no-grad only; grad requests never memoize K/V).
        adapter_digest = None if torch.is_grad_enabled() else self._adapter_state_digest()
        col = _MASS_COLLECTOR.get()  # attention-mass capture: staged per request, released after final custody
        staging = [] if col is not None and (col[0] is self or col[0] is self._owner) else None
        with self.memory_scope(memory, _adapter_digest=adapter_digest) as cache:
            if (past is not None and (not isinstance(past, DynamicCache) or bool(getattr(past, "offloading", False)))
                    and (cache.live_custody or self.attachment_mode == "joint")):
                raise TypeError("live custody and joint mode require a non-offloaded DynamicCache (or "
                                "past_key_values=None); static/in-place/offloaded caches are unsupported "
                                "(no exact rollback)")
            # Digest only when a cache is involved: cache-free scoring never hashes slot bytes.
            binding = (self._kv_binding(cache, _adapter_digest=adapter_digest)
                       if self._needs_binding(call, past, cache) else None)
            streamer, buffered = (call.get("streamer") if buffer_streamer else None), None
            if buffer_streamer and cache.live_custody and streamer is not None:
                buffered = _BufferedStreamer()
                call.set("streamer", buffered)
            # Check + snapshot + reserve + take exclusive in-flight ownership in one critical section, BEFORE the
            # call can mutate `past`: a concurrent request on this cache (plain or latent, this reader or another)
            # fails closed instead of consuming latent-conditioned K/V or undoing this call's reservation/rollback.
            # The lock is released before the call, so such a request raises rather than blocks. After the type
            # guard: a bound StaticCache still TypeErrors. Nothing below can raise before the `try`.
            with _KV_PROVENANCE_LOCK:
                if past is not None:
                    _reject_inflight(past)
                self._check_kv_binding(past, binding)
                state = _kv_cache_state(past)  # under ownership: rollback never restores another call's commit
                reserved = past is not None and _bind_kv_provenance(past, self._owner, binding)
                if past is not None:
                    _KV_INFLIGHT.add(id(past))
            try:  # ownership of `past` is held through custody validation and commit or full rollback
                mass_token = None if staging is None else _MASS_COLLECTOR.set((self._owner, staging, col[2]))
                try:
                    out = call(fn)
                    cache.validate_custody()  # release outputs only if custody still holds
                except BaseException:
                    # Release a fresh reservation only when the call provably left `past` untouched; once any K/V
                    # was written the cache stays bound (tainted) even though its tokens are rolled back below.
                    if reserved and _kv_cache_unchanged(past, state):
                        _unbind_kv_provenance(past, self._owner)
                    _restore_kv_cache(past, state)  # zero tokens from a rejected call stay in the caller's cache
                    raise  # staged attention masses are dropped with the request
                finally:
                    if mass_token is not None:
                        _MASS_COLLECTOR.reset(mass_token)
                returned = _returned_kv_caches(out)  # ModelOutput or tuple (return_dict=False) alike
                if binding is None and returned:  # callee produced a cache despite use_cache resolving off
                    binding = self._kv_binding(cache, _adapter_digest=adapter_digest)
                if binding is not None:
                    self._bind_kv(binding, past, *returned)  # `past` was reserved pre-call (idempotent); returned new
            finally:
                if past is not None:
                    _release_inflight(past)
        if buffered is not None:
            buffered.replay(streamer)
        if staging:
            col[1].extend(staging)  # final custody passed: release this request's attention masses
        return out

    def forward(self, *args: Any, memory: LatentMemoryInput | PreparedMemoryCache | None = None, **kwargs: Any) -> Any:
        return self._run(self.base_model, self.base_model.forward, args, kwargs, memory, buffer_streamer=False)

    @torch.no_grad()
    def generate(self, *args: Any, memory: LatentMemoryInput | PreparedMemoryCache | None = None, **kwargs: Any) -> Any:
        """base_model.generate under `memory`. One adapter-state digest is taken at entry for the whole call: adapter
        parameters/buffers must not be mutated mid-generation (e.g. by a streamer or logits-processor callback)."""
        gen = self.base_model.generate
        return self._run(gen, gen, args, kwargs, memory, buffer_streamer=True)

    def trunk_forward(self, *args: Any, memory: LatentMemoryInput | PreparedMemoryCache | None = None,
                      **kwargs: Any) -> Any:
        """Decoder trunk only (no LM head; returns `last_hidden_state`) under `memory`, with the same gates,
        custody validation, rollback and K/V-binding checks as forward()."""
        trunk = _text_trunk(self.base_model)
        return self._run(trunk, trunk.forward, args, kwargs, memory, buffer_streamer=False)


# --------------------------------------------------------------------------- attention-refractory handoff


@contextlib.contextmanager
def capture_memory_attention_mass(reader: GatedLatentReader, *, gate_weighted: bool = False) -> Iterator[list[Tensor]]:
    """Collect `reader`'s memory-slot attention mass in this context -> list, one FP32 detached [M] ([B, M] for B > 1)
    per active layer per forward pass (last query row, mean over query heads).
    Joint mass competes with prompt keys. Additive mass describes the distribution
    within memory before residual gates, with any null slot in the denominator.
    For additive readers gate_weighted=True scales each head by abs(tanh(gate))
    before the mean. Closed heads contribute zero. This proxy ignores value
    vectors, output projections and cancellation between heads.
    It cannot establish that the memory changed the answer.

    Only requests through reader.forward / generate / trunk_forward are captured, each released only after its final
    custody check passes (a rejected request contributes nothing); a bare memory_scope + donor call is never captured.
    SDPA outputs are untouched."""
    if not isinstance(reader, GatedLatentReader):
        raise TypeError("capture_memory_attention_mass expects a GatedLatentReader")
    if type(gate_weighted) is not bool or (gate_weighted and reader.attachment_mode != "additive"):
        raise ValueError("gate_weighted must be boolean and only additive readers support weighting")
    masses: list[Tensor] = []
    token = _MASS_COLLECTOR.set((reader, masses, gate_weighted))
    try:
        yield masses
    finally:
        _MASS_COLLECTOR.reset(token)


def compute_refractory_bias(masses: Sequence[Tensor], gamma: float,
                            protected_slots: Sequence[int] | None = None) -> Tensor:
    """-gamma * peak-normalized mean memory mass -> FP32 per-slot bias [M] | [B, M] (most-attended slot gets -gamma).

    masses: non-empty, identical shapes (e.g. from capture_memory_attention_mass); mean in FP32 across steps/layers,
    divided by its per-row max (clamped at 1e-12). gamma must be finite and >= 0; gamma == 0 returns exact (+0.0) zeros.
    protected_slots: slot indices in [0, M) (e.g. BOS / attention-sink positions on real prose) excluded from the peak
    normalization and given exact +0.0 bias; None (default) protects nothing.
    """
    if isinstance(gamma, bool) or not isinstance(gamma, (int, float, np.integer, np.floating)):
        raise TypeError(f"gamma must be a real number, got {type(gamma).__name__}")
    g = float(gamma)
    if not np.isfinite(g) or g < 0.0:
        raise ValueError(f"gamma must be finite and >= 0, got {g}")
    ms = list(masses)
    if not ms or not all(torch.is_tensor(m) for m in ms):
        raise ValueError("masses must be a non-empty sequence of tensors")
    shape = ms[0].shape
    if len(shape) not in (1, 2) or shape[-1] < 1 or any(m.shape != shape for m in ms):
        raise ValueError(f"masses must share one [M] or [B, M] shape, got {sorted({tuple(m.shape) for m in ms})}")
    M, dev = int(shape[-1]), ms[0].device
    prot = None
    if protected_slots is not None:
        ps = list(protected_slots)
        if any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) or not 0 <= int(s) < M for s in ps):
            raise ValueError(f"protected_slots must be integer slot indices in [0, {M}), got {ps}")
        prot = torch.tensor(sorted({int(s) for s in ps}), dtype=torch.long, device=dev) if ps else None
    mean = torch.stack([m.detach().to(device=dev, dtype=torch.float32) for m in ms]).mean(0)
    if not _all_finite([mean]):
        raise ValueError("masses must be finite")
    if prot is not None:
        mean = mean.index_fill(-1, prot, 0.0)  # protected slots never set the peak
    norm = mean / mean.max(dim=-1, keepdim=True).values.clamp_min(1e-12)
    if g == 0.0:
        return torch.zeros_like(norm)
    bias = -g * norm
    return bias if prot is None else bias.index_fill_(-1, prot, 0.0)  # exact +0.0 (not -g * 0.0 = -0.0)


def _memory_slot_count(memory: LatentMemoryInput) -> int:
    """Joint memory slots per layer: bridged G + D_norm rows + native slots (must agree across native layers)."""
    n = sum(int(_as_batched(t, name).shape[1])
            for t, name in ((memory.global_slots, "global_slots"), (memory.witness_slots, "witness_slots"))
            if t is not None)
    counts = {n + int(k.shape[2]) for k, _v in memory.native_kv.values()} if memory.native_kv else {n}
    if len(counts) != 1:
        raise ValueError(f"memory layers carry different slot counts {sorted(counts)}; one bias cannot match them")
    return counts.pop()


def with_refractory_bias(memory: LatentMemoryInput, refractory_bias: Tensor) -> LatentMemoryInput:
    """Fresh LatentMemoryInput whose slot_bias is memory.slot_bias + refractory_bias for a fresh read.

    refractory_bias: finite floating [M] | [B, M] matching the memory slot count. An all-zero bias with no slot_bias
    keeps slot_bias None (mask-free fast path and binding digest unchanged). Pinned memory (`_slots_sha256`): every slot
    tensor is cloned privately, the clones are verified against the pin (StaleWorldStateError on tamper), and the result
    is re-pinned over those clones + the new bias with the same artifact, witness rows and custody generation, so a
    cache bound under the old memory is never continued (fresh prepare_memory + prefill)."""
    if not isinstance(memory, LatentMemoryInput):
        raise TypeError("with_refractory_bias expects a LatentMemoryInput")
    if not torch.is_tensor(refractory_bias) or not refractory_bias.is_floating_point():
        raise TypeError("refractory_bias must be a floating torch.Tensor")
    rb = refractory_bias.detach()
    n = _memory_slot_count(memory)
    if rb.dim() not in (1, 2) or rb.shape[-1] != n or rb.shape[0] < 1:
        raise ValueError(f"refractory_bias {tuple(rb.shape)} must be [M] or [B, M] with M = {n} memory slots")
    if not _all_finite([rb]):
        raise ValueError("refractory_bias must be finite")
    is_zero = bool(torch.all(rb == 0))
    g, w, nkv, sb = memory.global_slots, memory.witness_slots, memory.native_kv, memory.slot_bias
    pos, plen = memory._positions
    pinned = memory._slots_sha256 is not None
    if pinned:  # verify private clones, never the caller-held tensors (ABA-proof)
        g = None if g is None else g.detach().clone()
        w = None if w is None else w.detach().clone()
        nkv = None if nkv is None else {l: (k.detach().clone(), v.detach().clone()) for l, (k, v) in nkv.items()}
        pos = None if pos is None else pos.detach().clone()
        sb = None if sb is None else sb.detach().clone()
        memory._slots_verifier()(g, w, nkv, (pos, plen), sb)
    if is_zero:
        new_sb = None if sb is None else sb.clone()
    else:
        new_sb = rb.clone() if sb is None else sb + rb.to(device=sb.device, dtype=sb.dtype)
    if not pinned:
        return LatentMemoryInput(global_slots=g, witness_slots=w, native_kv=nkv, slot_positions=pos, prefix_len=plen,
                                 slot_bias=new_sb)
    out = LatentMemoryInput(
        global_slots=g, witness_slots=w, artifact=memory.artifact, bank=memory.bank, snapshot=memory.snapshot,
        _artifact_sha256=memory._artifact_sha256, _witness_rows=memory._witness_rows, native_kv=nkv,
        slot_positions=pos, prefix_len=plen, slot_bias=new_sb,
        _slots_sha256=_slots_digest(g, w, memory._witness_rows, memory._artifact_sha256, nkv, (pos, plen), new_sb))
    out._custody_key = memory._custody_key  # the source memory's custody generation, not a re-read one
    return out


# --------------------------------------------------------------------------- WSP bridge init


@torch.no_grad()
def capture_kv_inputs(reader: GatedLatentReader, input_ids: Tensor, attention_mask: Tensor | None = None,
                      batch_size: int = 4, checkpoint: Callable[[str], None] | None = None) -> dict[int, Tensor]:
    """Masked sequence means of layer.input_layernorm(x) at each attached layer -> {l: [N, hidden] fp64}.

    Runs the decoder trunk only (never the LM head / vocab logits); means reduce in FP32 on device and
    only the pooled [B, hidden] summaries are moved to CPU as FP64. `checkpoint(label)` (e.g. a GPU
    thermal guard check + breather) runs after every batch.
    """
    layers = _decoder_layers(reader.base_model)
    trunk = _text_trunk(reader.base_model)
    device = next(reader.base_model.parameters()).device
    input_ids = input_ids.to(device)
    mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask.to(device)
    got: dict[int, list[Tensor]] = {l: [] for l in reader.attach_layers}
    cur: list[Tensor] = []
    bs = int(batch_size)

    def make(l: int):
        def hook(_m: nn.Module, _a: tuple, out: Tensor) -> None:
            w = cur[0].to(device=out.device, dtype=torch.float32).unsqueeze(-1)
            pooled = (out.float() * w).sum(1) / w.sum(1).clamp_min(1.0)
            got[l].append(pooled.detach().cpu().double())
        return hook

    handles = [layers[l].input_layernorm.register_forward_hook(make(l)) for l in reader.attach_layers]
    try:
        with reader.memory_scope(None):
            for s in range(0, input_ids.shape[0], bs):
                if checkpoint is not None:
                    checkpoint(f"capture_batch_{s}")
                cur[:] = [mask[s:s + bs]]
                trunk(input_ids=input_ids[s:s + bs], attention_mask=cur[0], use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return {l: torch.cat(v, 0) for l, v in got.items()}


@torch.no_grad()
def fit_wsp_bridge(reader: GatedLatentReader, calib_atlas_vecs: Tensor, calib_input_ids: Tensor,
                   calib_attention_mask: Tensor | None = None, ridge_lambda: float = 1e-2,
                   batch_size: int = 4, checkpoint: Callable[[str], None] | None = None
                   ) -> dict[int, dict[str, float]]:
    """Closed-form FP64 ridge (unpenalized bias) from atlas vectors to donor K/V inputs, per layer.

    min ||[D, 1] W - H_l||^2 + lambda ||W_linear||^2, solved by centering; writes (weight, bias)
    into reader.adapters[str(l)].bridge and returns train diagnostics per layer. `checkpoint` is passed
    to capture_kv_inputs (called after every capture batch).
    """
    if ridge_lambda <= 0:
        raise ValueError("ridge_lambda must be > 0")
    D = calib_atlas_vecs.detach().to(torch.float64).cpu()
    if D.dim() != 2 or D.shape[0] != calib_input_ids.shape[0] or D.shape[1] != reader.d_atlas:
        raise ValueError(f"calib_atlas_vecs must be [N={calib_input_ids.shape[0]}, d_atlas={reader.d_atlas}]")
    H_all = capture_kv_inputs(reader, calib_input_ids, calib_attention_mask, batch_size, checkpoint)
    mu_x = D.mean(0, keepdim=True)
    Xc = D - mu_x
    A = Xc.T @ Xc + float(ridge_lambda) * torch.eye(D.shape[1], dtype=torch.float64)
    diags: dict[int, dict[str, float]] = {}
    for l, H in H_all.items():
        mu_h = H.mean(0, keepdim=True)
        W = torch.linalg.solve(A, Xc.T @ (H - mu_h))  # [d_atlas, hidden]
        b = (mu_h - mu_x @ W).squeeze(0)
        bridge = reader.adapters[str(l)].bridge
        bridge.weight.copy_(W.T.to(bridge.weight))
        bridge.bias.copy_(b.to(bridge.bias))
        pred = D @ W + b
        sse, sst = float(((pred - H) ** 2).sum()), float(((H - mu_h) ** 2).sum())
        diags[l] = {"train_r2": 1.0 - sse / max(sst, 1e-300), "train_mse": float(((pred - H) ** 2).mean()),
                    "target_norm_mean": float(H.norm(dim=-1).mean()), "pred_norm_mean": float(pred.norm(dim=-1).mean())}
    return diags


# --------------------------------------------------------------------------- native pre-RoPE KV capture


@torch.no_grad()
def _capture_producer_prerope_kv(reader: GatedLatentReader, ids: Tensor, mask: Tensor | None,
                                 chunk_size: int | None = None) -> dict[int, tuple[Tensor, Tensor]]:
    """The ONE producer capture path: post-k_norm pre-RoPE K and the donor's V ({l: ([B, H_kv, T, hd]) x 2}) at
    reader.kv_producers, from temporary hooks on self_attn.k_norm and v_proj (Qwen3) / v_norm (Gemma-4: its input is
    v_proj(x), or the raw K when v_proj is None, so tied K/V is covered). Runs the text trunk on input_ids (Gemma-4
    per-layer inputs are built exactly as in a stock forward) with memory cleared, never lm_head. chunk_size runs a
    chunked prefill into DynamicCache(config=text_config) (unpadded rows only); hooks capture each chunk."""
    layers, trunk = _decoder_layers(reader.base_model), _text_trunk(reader.base_model)
    B, T = ids.shape
    got: dict[int, dict[str, list[Tensor]]] = {l: {"k": [], "v": []} for l in reader.kv_producers}

    def make(l: int, kind: str):
        def hook(_m: nn.Module, _a: tuple, out: Tensor) -> None:
            got[l][kind].append(out.detach())
        return hook

    handles = []
    try:
        for l in reader.kv_producers:
            attn = layers[l].self_attn
            handles.append(attn.k_norm.register_forward_hook(make(l, "k")))
            v_mod = attn.v_norm if _is_gemma4_attn(attn) else attn.v_proj
            handles.append(v_mod.register_forward_hook(make(l, "v")))
        with reader.memory_scope(None):
            if chunk_size is None:
                trunk(input_ids=ids, attention_mask=mask, use_cache=False)
            else:
                if int(chunk_size) < 1:
                    raise ValueError("chunk_size must be >= 1 or None")
                if mask is not None and not bool(mask.bool().all()):
                    raise ValueError("chunked capture supports unpadded rows only")
                cache = DynamicCache(config=_text_config(reader.base_model))
                for s in range(0, T, int(chunk_size)):
                    trunk(input_ids=ids[:, s:s + int(chunk_size)], past_key_values=cache, use_cache=True)
                if cache.get_seq_length() != T:
                    raise RuntimeError(f"chunked prefill logical length {cache.get_seq_length()} != {T}")
    finally:
        for h in handles:
            h.remove()
    full: dict[int, tuple[Tensor, Tensor]] = {}
    for l in reader.kv_producers:
        hd = layers[l].self_attn.head_dim
        k = torch.cat(got[l]["k"], 1) if len(got[l]["k"]) > 1 else got[l]["k"][0]  # [B, T, Hkv, hd]
        v = torch.cat(got[l]["v"], 1) if len(got[l]["v"]) > 1 else got[l]["v"][0]  # [B, T, Hkv(*hd)]
        if k.shape[1] != T or v.shape[1] != T:
            raise RuntimeError(f"layer {l}: captured {k.shape[1]} / {v.shape[1]} tokens, expected {T}")
        full[l] = (k.transpose(1, 2), v.view(B, T, -1, hd).transpose(1, 2))  # -> [B, Hkv, T, hd]
    return full


@torch.no_grad()
def extract_attached_prerope_kv(
    reader: GatedLatentReader, input_ids: Tensor, attention_mask: Tensor | None = None, *,
    keep_slots: int | None = 16, sink_tokens: int = 0, pinned_positions: Tensor | Sequence[int] | None = None,
    with_prefix_len: bool = False, chunk_size: int | None = None,
) -> tuple[dict[int, tuple[Tensor, Tensor]], Tensor] | tuple[dict[int, tuple[Tensor, Tensor]], int, Tensor]:
    """Donor post-k_norm / pre-RoPE K and V (v_proj on Qwen3, v_norm on Gemma-4) at reader.kv_producers
    -> ({l: (K, V)}, positions).

    K, V are [B, H_kv, S, head_dim] (ready for LatentMemoryInput.native_kv); positions is [B, S] long,
    ascending column indices into input_ids. Runs only the decoder trunk (never lm_head, use_cache=False,
    no RoPE round trip) with memory cleared, via _capture_producer_prerope_kv (chunk_size: chunked hybrid-cache
    prefill through the same hooks). Gemma-4 KV-shared consumers are never keyed (they alias their producer).

    Positions are column indices of input_ids ([T] or [B, T]); padding (attention_mask == 0) is never kept.
    Selection, per row:
      * pinned_positions: exactly those columns (sorted unique), each required to be non-pad in every row,
        so counterfactual pairs expose identical positions;
      * else keep_slots < n_valid: the first `sink_tokens` valid positions + the top (keep_slots - sink_tokens)
        remaining valid positions by mean V-norm across attached layers and KV heads (ascending);
      * else every valid position.
    Every row must select the same count S (true for pinned; otherwise equal-length rows), else ValueError.
    with_prefix_len=True returns (kv, prefix_len, positions) for joint-mode memory: prefix_len is the full
    original prefix length M (every row needs the same M valid tokens with no left padding, so column == position).
    """
    device = next(reader.base_model.parameters()).device
    ids = input_ids.unsqueeze(0) if input_ids.dim() == 1 else input_ids
    if ids.dim() != 2:
        raise ValueError(f"input_ids must be [T] or [B, T], got {tuple(input_ids.shape)}")
    ids = ids.to(device)
    B, T = ids.shape
    if attention_mask is None:  # every column is valid: shape check only, no mask tensor, no device reduction
        if T == 0:
            raise ValueError("every row needs at least one non-pad token")
        mask = valid = n_valid = None
    else:
        mask = attention_mask.reshape(ids.shape).to(device)
        valid = mask.bool()
        n_valid = valid.sum(1)
        if bool((n_valid == 0).any()):
            raise ValueError("every row needs at least one non-pad token")
    if keep_slots is not None and int(keep_slots) < 1:
        raise ValueError("keep_slots must be >= 1 or None")
    if not 0 <= int(sink_tokens) <= (int(keep_slots) if keep_slots is not None else T):
        raise ValueError("sink_tokens must be in [0, keep_slots]")

    if reader._gemma4 and pinned_positions is None and keep_slots is not None and int(keep_slots) < T:
        # v_norm is an unscaled RMSNorm: every token's V-norm is identical, so V-norm salience ranking is arbitrary.
        raise ValueError("Gemma-4 extraction needs keep_slots=None (or >= T) or pinned_positions: "
                         "V-norm salience is constant after v_norm")
    full = _capture_producer_prerope_kv(reader, ids, mask, chunk_size)

    if pinned_positions is None and attention_mask is None and (keep_slots is None or int(keep_slots) >= T):
        # Every column is a valid token and every one is kept: no salience ranking, no index build, no gather
        # (one layout copy keeps the documented contiguous [B, H_kv, T, hd] contract).
        full = {l: (k.contiguous(), v.contiguous()) for l, (k, v) in full.items()}
        sel = torch.arange(T, dtype=torch.long, device=device).unsqueeze(0).repeat(B, 1)
        return (full, sel) if not with_prefix_len else (full, T, sel)
    if pinned_positions is not None:
        pos = torch.as_tensor(pinned_positions, dtype=torch.long, device=device).reshape(-1)
        pos = torch.unique(pos)  # sorted ascending
        if pos.numel() == 0 or int(pos.min()) < 0 or int(pos.max()) >= T:
            raise IndexError(f"pinned_positions must be non-empty and within [0, {T})")
        if valid is not None and not bool(valid[:, pos].all()):
            raise ValueError("pinned_positions include padding in at least one row")
        sel = pos.unsqueeze(0).expand(B, -1)
    else:
        sal = torch.stack([v.float().norm(dim=-1).mean(1) for _k, v in full.values()]).mean(0)  # [B, T]
        rows = []
        all_pos = torch.arange(T, dtype=torch.long, device=device) if valid is None else None
        for b in range(B):
            vpos = all_pos if valid is None else valid[b].nonzero().squeeze(1)
            if keep_slots is None or int(keep_slots) >= vpos.numel():
                rows.append(vpos)
                continue
            sink, rest = vpos[:int(sink_tokens)], vpos[int(sink_tokens):]
            top = rest[torch.topk(sal[b, rest], int(keep_slots) - int(sink_tokens)).indices]
            rows.append(torch.sort(torch.cat([sink, top])).values)
        if len({int(r.numel()) for r in rows}) != 1:
            raise ValueError(f"rows select different slot counts {[int(r.numel()) for r in rows]}; "
                             "use equal-length rows or pinned_positions")
        sel = torch.stack(rows)
    out: dict[int, tuple[Tensor, Tensor]] = {}
    for l, (k, v) in full.items():
        idx = sel.view(B, 1, -1, 1).expand(-1, k.shape[1], -1, k.shape[3])
        out[l] = (k.gather(2, idx).contiguous(), v.gather(2, idx).contiguous())
    if not with_prefix_len:
        return out, sel
    if n_valid is None:
        return out, T, sel
    m = int(n_valid[0])
    if bool((n_valid != m).any()) or not bool(valid[:, :m].all()):
        raise ValueError("with_prefix_len needs equal-length rows without left padding (column index == position)")
    return out, m, sel
