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

Custody: memory built from a WorldStateArtifact (+ BoundLatentBank, snapshot) is validated fail
closed before tensors are extracted, at prepare time, on every request entry, and again after the
base model finishes but before outputs are released -- including under the zero-gate shortcut.
Each check also re-hashes the extracted slot bytes against `_slots_sha256`, so in-place edits of
the copied G / D_norm rows fail closed. Projection never reads the caller-held slot tensors: it
reads private clones verified against `_slots_sha256`, so an edit-and-revert (ABA) around the
projection cannot change the K/V. On a rejected request nothing is released: streamer events are
buffered and dropped, and a caller-supplied `past_key_values` is rolled back to its exact pre-call
layer state. Rollback is exact only for out-of-place caches, so live custody accepts only
DynamicCache (or past_key_values=None) and raises TypeError for static/in-place caches.
`past_key_values` and `streamer` are intercepted whether passed by keyword or positionally.

KV-cache binding: a `past_key_values` cache produced under memory is bound to (memory_key,
custody_key). Reusing it with memory=None or with different memory slots raises ValueError; reusing
it under a different custody generation raises StaleWorldStateError (a ValueError subclass).
Either way the caller must prefill a fresh cache.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import inspect
import threading
import weakref
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import DynamicCache

from atlas.world_state import BoundLatentBank, StaleWorldStateError, WorldStateArtifact

ROLE_GLOBAL, ROLE_WITNESS = 0, 1
_PINNED_DEFAULT_LAYERS = {28: (7, 11, 15, 19, 23), 36: (11, 15, 19, 23, 27, 31)}
_ACTIVE: contextvars.ContextVar["tuple[object, dict[int, tuple[Tensor, Tensor]]] | None"] = \
    contextvars.ContextVar("atlas_gated_reader_active_memory", default=None)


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


def _decoder_layers(base_model: nn.Module) -> nn.ModuleList:
    inner = getattr(base_model, "model", base_model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise TypeError("base_model must expose .model.layers (Qwen3ForCausalLM) or .layers (Qwen3Model)")
    return layers


def _slots_digest(global_slots: Tensor | None, witness_slots: Tensor | None,
                  witness_rows: tuple[int, ...] | None, artifact_sha256: str | None) -> str:
    """SHA-256 over (artifact SHA, witness_rows, dtype/batched shape + float32 bytes of each slot tensor)."""
    h = hashlib.sha256(f"gated-reader-slots:v1:{artifact_sha256}\n".encode("utf-8"))
    h.update(b"rows:none" if witness_rows is None else b"rows:" + np.asarray(witness_rows, np.int64).tobytes())
    for name, t in (("G", global_slots), ("W", witness_slots)):
        if t is None:
            h.update(f"\n{name}:none".encode("utf-8"))
            continue
        t = _as_batched(t, name)  # [S, d] and its [1, S, d] view hash identically
        a = t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        h.update(f"\n{name}:{t.dtype}:{tuple(t.shape)}\n".encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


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
    """Undo a rejected call: exact for caches that update out of place (DynamicLayer torch.cat)."""
    if state is None:
        return
    layers, layer_states, cache_state = state
    vars(past).clear()
    vars(past).update(cache_state)
    past.layers[:] = layers
    for layer, st in zip(layers, layer_states):
        vars(layer).clear()
        vars(layer).update(st)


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


@dataclass(eq=False)
class LatentMemoryInput:
    """Latent memory for one request: G slots and/or selected D_norm content rows (never queries W).

    global_slots [K, d_atlas] | [B, K, d_atlas]; witness_slots [M, d_atlas] | [B, M, d_atlas].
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

    def __post_init__(self) -> None:
        if self.global_slots is None and self.witness_slots is None:
            raise ValueError("LatentMemoryInput needs global_slots and/or witness_slots (use memory=None for none)")
        if (self.bank is not None or self.snapshot is not None) and self.artifact is None:
            raise ValueError("bank/snapshot custody refs require the artifact they are bound to")
        if self.artifact is None:
            return
        if self._artifact_sha256 is None:
            self._artifact_sha256 = self.artifact.content_sha256()
        if self._slots_sha256 is None:
            self._slots_sha256 = _slots_digest(self.global_slots, self.witness_slots, self._witness_rows,
                                               self._artifact_sha256)
        snap = self.snapshot
        self._custody_key = (self._artifact_sha256, None if self.bank is None else self.bank.bank_sha256,
                             None if snap is None else (getattr(snap, "epoch_id", None),
                                                        getattr(snap, "data_version", None)))

    @classmethod
    def from_world_state(
        cls, artifact: WorldStateArtifact, bank: BoundLatentBank | None = None,
        witness_rows: Sequence[int] | np.ndarray | Tensor | None = None, snapshot: Any | None = None,
    ) -> "LatentMemoryInput":
        """Validate custody fail closed, then extract G and bank.D_norm[witness_rows] (bank row order)."""
        if artifact.tombstoned_dirty:
            raise StaleWorldStateError("artifact has tombstoned units; recompile (G, P) before reading it")
        if snapshot is not None:
            artifact.validate_against_snapshot(snapshot)
        if bank is not None:
            bank.validate(artifact, snapshot=snapshot)
        if witness_rows is not None and bank is None:
            raise ValueError("witness_rows index BoundLatentBank.D_norm; pass the bank")
        sha = artifact.content_sha256()
        G = torch.from_numpy(np.array(artifact.G, dtype=np.float32, copy=True))
        W, rows_t = None, None
        if witness_rows is not None:
            rows = np.asarray(witness_rows.cpu() if torch.is_tensor(witness_rows) else witness_rows,
                              dtype=np.int64).reshape(-1)
            if rows.size == 0 or rows.min() < 0 or rows.max() >= bank.n:
                raise IndexError(f"witness_rows must be non-empty and within [0, {bank.n})")
            W = torch.from_numpy(np.ascontiguousarray(bank.D_norm[rows], dtype=np.float32))  # fancy-index copy
            rows_t = tuple(int(r) for r in rows)
        if artifact.tombstoned_dirty or artifact.content_sha256() != sha:
            raise StaleWorldStateError("artifact changed while extracting latent memory")
        return cls(global_slots=G, witness_slots=W, artifact=artifact, bank=bank, snapshot=snapshot,
                   _artifact_sha256=sha, _witness_rows=rows_t, _slots_sha256=_slots_digest(G, W, rows_t, sha))

    def custody_validator(self) -> Callable[[], None]:
        """Closure re-checking the live custody refs + slot bytes; raises StaleWorldStateError on any drift."""
        return self._custody_check(lambda: (self.global_slots, self.witness_slots))

    def _custody_check(self, slots: Callable[[], tuple[Tensor | None, Tensor | None]]) -> Callable[[], None]:
        """`slots` returns the tensors actually projected, read at check time (catches rebinding too)."""
        art, bank, snap, sha = self.artifact, self.bank, self.snapshot, self._artifact_sha256
        if art is None:
            return lambda: None
        verify_slots = self._slots_verifier()

        def check() -> None:
            if art.tombstoned_dirty:
                raise StaleWorldStateError("latent memory artifact was tombstoned mid-request")
            if bank is not None:
                bank.validate(art, snapshot=snap)
            # Fence after bank validation: a withdrawal/publication racing inside it still fails closed.
            if art.tombstoned_dirty:
                raise StaleWorldStateError("latent memory artifact was tombstoned during custody validation")
            if art.content_sha256() != sha:
                raise StaleWorldStateError("latent memory artifact content changed since extraction")
            if snap is not None:
                art.validate_against_snapshot(snap)
            verify_slots(*slots())

        return check

    def _slots_verifier(self) -> Callable[[Tensor | None, Tensor | None], None]:
        """Closure hashing given (G, W) tensors against `_slots_sha256`; no-op when unpinned."""
        rows, digest, sha = self._witness_rows, self._slots_sha256, self._artifact_sha256

        def verify(g: Tensor | None, w: Tensor | None) -> None:
            if digest is not None and _slots_digest(g, w, rows, sha) != digest:
                raise StaleWorldStateError("latent memory slots were modified since extraction")

        return verify


@dataclass(eq=False)
class PreparedMemoryCache:
    """Request-scoped donor K/V per attached layer (no RoPE) plus the live custody validator.

    `kv` holds no-grad K/V only, (re)built lazily by the owning reader whenever the adapter
    parameters or memory tensors change in place or the autocast state differs; grad-mode
    requests project fresh K/V that are never stored here.
    """

    owner: object
    global_slots: Tensor | None
    witness_slots: Tensor | None
    validate_custody: Callable[[], None]
    live_custody: bool = False
    custody_key: tuple[Any, ...] | None = None
    slots_sha256: str | None = None
    verify_slots: Callable[[Tensor | None, Tensor | None], None] = field(default=lambda g, w: None, repr=False)
    kv: dict[int, tuple[Tensor, Tensor]] = field(default_factory=dict)
    _fingerprint: tuple[Any, ...] | None = field(default=None, repr=False)
    _memory_key: tuple[Any, str] | None = field(default=None, repr=False)

    @property
    def n_slots(self) -> int:
        return sum(int(t.shape[1]) for t in (self.global_slots, self.witness_slots) if t is not None)

    @property
    def _slots(self) -> list[Tensor]:
        return [t for t in (self.global_slots, self.witness_slots) if t is not None]

    def memory_key(self) -> str:
        """Content digest of the exact slot tensors (custody digest when pinned, else memoized on versions)."""
        if self.slots_sha256 is not None:  # re-verified against the live bytes by validate_custody
            return self.slots_sha256
        vers = _versions(self._slots)
        if vers is not None and self._memory_key is not None and self._memory_key[0] == vers:
            return self._memory_key[1]
        key = _slots_digest(self.global_slots, self.witness_slots, None, None)
        self._memory_key = None if vers is None else (vers, key)
        return key


# --------------------------------------------------------------------------- adapter


class DonorCrossAttentionAdapter(nn.Module):
    """Per-layer gated cross-attention into latent memory through the donor's frozen projections."""

    def __init__(self, d_atlas: int, hidden_size: int, n_q_heads: int, use_role_embed: bool = True) -> None:
        super().__init__()
        self.bridge = nn.Linear(int(d_atlas), int(hidden_size), bias=True)
        self.role_embed = nn.Parameter(torch.zeros(2, int(hidden_size))) if use_role_embed else None
        self.gate = nn.Parameter(torch.zeros(int(n_q_heads)))

    def _bridged(self, M: Tensor, role: int) -> Tensor:
        x = self.bridge(M.to(device=self.bridge.weight.device, dtype=self.bridge.weight.dtype))
        return x if self.role_embed is None else x + self.role_embed[role]

    def project_memory_kv(self, donor_attn: nn.Module, M_global: Tensor | None,
                          M_witness: Tensor | None) -> tuple[Tensor, Tensor]:
        """-> (K_mem, V_mem) each [B, H, S_mem, head_dim]; frozen donor k_proj+k_norm / v_proj, no RoPE."""
        parts = [self._bridged(M, role) for M, role in ((_as_batched(M_global, "M_global"), ROLE_GLOBAL),
                                                         (_as_batched(M_witness, "M_witness"), ROLE_WITNESS))
                 if M is not None and M.shape[1] > 0]
        if not parts:
            raise ValueError("no memory slots to project")
        B = max(p.shape[0] for p in parts)
        if any(p.shape[0] not in (1, B) for p in parts):
            raise ValueError(f"memory batch sizes {[p.shape[0] for p in parts]} do not broadcast")
        x = torch.cat([p.expand(B, -1, -1) for p in parts], dim=1)
        w = donor_attn.k_proj.weight
        x = x.to(device=w.device, dtype=w.dtype)
        S, hd = x.shape[1], donor_attn.head_dim
        k = donor_attn.k_norm(donor_attn.k_proj(x).view(B, S, -1, hd)).transpose(1, 2)
        v = donor_attn.v_proj(x).view(B, S, -1, hd).transpose(1, 2)
        n_rep = donor_attn.num_key_value_groups
        return _repeat_kv(k, n_rep), _repeat_kv(v, n_rep)

    def attend(self, donor_attn: nn.Module, normed_x: Tensor, K_mem: Tensor, V_mem: Tensor) -> Tensor:
        """Residual delta [B, T, hidden] from the same normed_x feeding self_attn; 0.0 exactly at gate 0."""
        B, T, _ = normed_x.shape
        hd = donor_attn.head_dim
        q = donor_attn.q_norm(donor_attn.q_proj(normed_x).view(B, T, -1, hd)).transpose(1, 2)
        if K_mem.shape[0] != B:
            if K_mem.shape[0] != 1:
                raise ValueError(f"memory batch {K_mem.shape[0]} != query batch {B}")
            K_mem, V_mem = K_mem.expand(B, -1, -1, -1), V_mem.expand(B, -1, -1, -1)
        o = F.scaled_dot_product_attention(q, K_mem.to(q.dtype), V_mem.to(q.dtype),
                                           is_causal=False, scale=donor_attn.scaling)
        o = o * torch.tanh(self.gate).to(o.dtype).view(1, -1, 1, 1)
        o = o.transpose(1, 2).reshape(B, T, -1)
        return F.linear(o, donor_attn.o_proj.weight)  # o_proj bias already added by the donor path


# --------------------------------------------------------------------------- reader


class GatedLatentReader(nn.Module):
    """Frozen Qwen3ForCausalLM + zero-gated donor cross-attention adapters at `attach_layers`."""

    def __init__(self, base_model: nn.Module, d_atlas: int, attach_layers: Sequence[int] | None = None,
                 use_role_embed: bool = True) -> None:
        super().__init__()
        cfg = base_model.config
        self.base_model = base_model
        base_model.requires_grad_(False)
        L = int(cfg.num_hidden_layers)
        self.attach_layers = _validate_layers(default_attach_layers(L) if attach_layers is None else attach_layers, L)
        self.d_atlas = int(d_atlas)
        layers = _decoder_layers(base_model)
        ref = next(base_model.parameters())
        self.adapters = nn.ModuleDict({
            str(l): DonorCrossAttentionAdapter(d_atlas, cfg.hidden_size, cfg.num_attention_heads, use_role_embed)
            for l in self.attach_layers}).to(device=ref.device)
        self._owner = object()
        # past_key_values cache -> (memory_key, custody_key) it was populated under.
        self._kv_bindings: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self._kv_lock = threading.Lock()
        self._hooks = [layers[l].self_attn.register_forward_hook(self._make_hook(l), with_kwargs=True)
                       for l in self.attach_layers]

    # -- hook ---------------------------------------------------------------
    def _make_hook(self, layer_idx: int):
        key, owner = str(layer_idx), self._owner

        def hook(module: nn.Module, args: tuple, kwargs: dict, output: Any) -> Any:
            active = _ACTIVE.get()
            if active is None or active[0] is not owner or layer_idx not in active[1]:
                return None
            normed_x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            delta = self.adapters[key].attend(module, normed_x, *active[1][layer_idx])
            if isinstance(output, tuple):
                return (output[0] + delta.to(output[0].dtype), *output[1:])
            return output + delta.to(output.dtype)

        return hook

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    # -- memory -------------------------------------------------------------
    def trainable_parameters(self) -> Iterator[nn.Parameter]:
        return self.adapters.parameters()

    def _fingerprint(self, cache: PreparedMemoryCache) -> tuple[Any, ...] | None:
        """No-grad K/V cache key: adapter/slot versions + autocast state; None = uncacheable."""
        vers = _versions(list(self.adapters.parameters()) + cache._slots)
        if vers is None:
            return None
        dev = next(self.base_model.parameters()).device.type
        try:
            autocast = (torch.is_autocast_enabled(dev), torch.get_autocast_dtype(dev))
        except (RuntimeError, TypeError, ValueError):
            autocast = (torch.is_autocast_enabled(), None)
        return vers + (autocast,)

    def gates_all_zero(self) -> bool:
        return all(bool(torch.all(a.gate == 0)) for a in self.adapters.values())

    def prepare_memory(self, memory: LatentMemoryInput) -> PreparedMemoryCache:
        """Validate custody, then project donor K/V once under no-grad (skipped under the zero-gate shortcut)."""
        if not isinstance(memory, LatentMemoryInput):
            raise TypeError("prepare_memory expects a LatentMemoryInput")
        g0, w0 = memory.global_slots, memory.witness_slots
        memory._custody_check(lambda: (g0, w0))()
        g, w = _as_batched(g0, "global_slots"), _as_batched(w0, "witness_slots")
        for t, name in ((g, "global_slots"), (w, "witness_slots")):
            if t is not None and t.shape[-1] != self.d_atlas:
                raise ValueError(f"{name} last dim {t.shape[-1]} != d_atlas {self.d_atlas}")
        cache = PreparedMemoryCache(owner=self._owner, global_slots=g, witness_slots=w, validate_custody=lambda: None,
                                    live_custody=memory.artifact is not None, custody_key=memory._custody_key,
                                    slots_sha256=memory._slots_sha256, verify_slots=memory._slots_verifier())
        # Later checks hash the cache's current slot fields: the exact tensors _project reads.
        cache.validate_custody = memory._custody_check(lambda: (cache.global_slots, cache.witness_slots))
        if not self._shortcut(cache) and not torch.is_grad_enabled():
            self._kv_for(cache)
        return cache

    def _shortcut(self, cache: PreparedMemoryCache) -> bool:
        return cache.n_slots == 0 or (not torch.is_grad_enabled() and self.gates_all_zero())

    def _project(self, cache: PreparedMemoryCache) -> dict[int, tuple[Tensor, Tensor]]:
        g, w = cache.global_slots, cache.witness_slots
        if cache.slots_sha256 is not None:
            # ABA-proof: project only private clones whose bytes are verified against the custody
            # digest, never caller-held tensors that could be edited and reverted around projection.
            g = None if g is None else g.detach().clone()
            w = None if w is None else w.detach().clone()
            cache.verify_slots(g, w)
        ref = next(iter(self.adapters.values())).bridge.weight  # stage once, not per adapter
        g, w = (None if t is None else t.to(device=ref.device, dtype=ref.dtype) for t in (g, w))
        layers = _decoder_layers(self.base_model)
        return {l: self.adapters[str(l)].project_memory_kv(layers[l].self_attn, g, w) for l in self.attach_layers}

    def _kv_for(self, cache: PreparedMemoryCache) -> dict[int, tuple[Tensor, Tensor]]:
        """K/V for one request: fresh (never stored) under grad; cached by fingerprint under no-grad."""
        if torch.is_grad_enabled():
            return self._project(cache)
        fp = self._fingerprint(cache)
        kv = cache.kv
        if fp is None or not kv or cache._fingerprint != fp:
            kv = self._project(cache)
            cache.kv, cache._fingerprint = kv, fp
        return kv

    @contextlib.contextmanager
    def memory_scope(self, memory: LatentMemoryInput | PreparedMemoryCache | None) -> Iterator[PreparedMemoryCache | None]:
        """Activate `memory` for this context only; always restores the previous state on exit."""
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
            cache = self.prepare_memory(memory)  # validated just now
        active = None if self._shortcut(cache) else (self._owner, self._kv_for(cache))
        token = _ACTIVE.set(active)
        try:
            yield cache
        finally:
            _ACTIVE.reset(token)

    # -- past_key_values binding --------------------------------------------
    def _check_kv_binding(self, past: Any, binding: tuple[str, Any] | None) -> None:
        """Fail closed when a latent-conditioned cache is reused without the memory/custody it was built under."""
        if past is None:
            return
        with self._kv_lock:
            try:
                bound = self._kv_bindings.get(past)
            except TypeError:  # not weak-referenceable: never bound
                return
        if bound is None:
            return
        if binding is None:
            raise ValueError("past_key_values was prefilled with latent memory; memory=None needs a fresh prefill")
        if bound[1] != binding[1]:
            raise StaleWorldStateError("past_key_values was prefilled under a different custody generation; "
                                       "prefill a fresh cache")
        if bound[0] != binding[0]:
            raise ValueError("past_key_values was prefilled with different latent memory; prefill a fresh cache")

    def _bind_kv(self, binding: tuple[str, Any], *caches: Any) -> None:
        with self._kv_lock:
            for c in caches:
                if c is None:
                    continue
                try:
                    self._kv_bindings[c] = binding
                except TypeError:
                    pass

    # -- entry points --------------------------------------------------------
    def _run(self, fn: Callable[..., Any], sig_fn: Callable[..., Any], args: tuple, kwargs: dict, memory: Any,
             buffer_streamer: bool) -> Any:
        call = _BoundCall(sig_fn, args, kwargs)  # positional and keyword past_key_values/streamer alike
        past = call.get("past_key_values")
        if memory is None:
            self._check_kv_binding(past, None)
            with self.memory_scope(None):
                return call(fn)
        with self.memory_scope(memory) as cache:
            binding = (cache.memory_key(), cache.custody_key)
            if cache.live_custody and past is not None and not isinstance(past, DynamicCache):
                raise TypeError("live custody requires DynamicCache (or past_key_values=None); "
                                "static/in-place caches are unsupported under live custody")
            self._check_kv_binding(past, binding)  # after the type guard: a bound StaticCache still TypeErrors
            streamer, buffered = (call.get("streamer") if buffer_streamer else None), None
            if buffer_streamer and cache.live_custody and streamer is not None:
                buffered = _BufferedStreamer()
                call.set("streamer", buffered)
            state = _kv_cache_state(past)
            try:
                out = call(fn)
                cache.validate_custody()  # release outputs only if custody still holds
            except BaseException:
                _restore_kv_cache(past, state)  # zero tokens from a rejected call stay in the caller's cache
                raise
        self._bind_kv(binding, past, getattr(out, "past_key_values", None))
        if buffered is not None:
            buffered.replay(streamer)
        return out

    def forward(self, *args: Any, memory: LatentMemoryInput | PreparedMemoryCache | None = None, **kwargs: Any) -> Any:
        return self._run(self.base_model, self.base_model.forward, args, kwargs, memory, buffer_streamer=False)

    @torch.no_grad()
    def generate(self, *args: Any, memory: LatentMemoryInput | PreparedMemoryCache | None = None, **kwargs: Any) -> Any:
        gen = self.base_model.generate
        return self._run(gen, gen, args, kwargs, memory, buffer_streamer=True)


# --------------------------------------------------------------------------- WSP bridge init


@torch.no_grad()
def capture_kv_inputs(reader: GatedLatentReader, input_ids: Tensor, attention_mask: Tensor | None = None,
                      batch_size: int = 4) -> dict[int, Tensor]:
    """Masked sequence means of layer.input_layernorm(x) at each attached layer -> {l: [N, hidden] fp64}.

    Runs the decoder trunk only (never the LM head / vocab logits); means reduce in FP32 on device and
    only the pooled [B, hidden] summaries are moved to CPU as FP64.
    """
    layers = _decoder_layers(reader.base_model)
    trunk = getattr(reader.base_model, "model", reader.base_model)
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
                cur[:] = [mask[s:s + bs]]
                trunk(input_ids=input_ids[s:s + bs], attention_mask=cur[0], use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return {l: torch.cat(v, 0) for l, v in got.items()}


@torch.no_grad()
def fit_wsp_bridge(reader: GatedLatentReader, calib_atlas_vecs: Tensor, calib_input_ids: Tensor,
                   calib_attention_mask: Tensor | None = None, ridge_lambda: float = 1e-2,
                   batch_size: int = 4) -> dict[int, dict[str, float]]:
    """Closed-form FP64 ridge (unpenalized bias) from atlas vectors to donor K/V inputs, per layer.

    min ||[D, 1] W - H_l||^2 + lambda ||W_linear||^2, solved by centering; writes (weight, bias)
    into reader.adapters[str(l)].bridge and returns train diagnostics per layer.
    """
    if ridge_lambda <= 0:
        raise ValueError("ridge_lambda must be > 0")
    D = calib_atlas_vecs.detach().to(torch.float64).cpu()
    if D.dim() != 2 or D.shape[0] != calib_input_ids.shape[0] or D.shape[1] != reader.d_atlas:
        raise ValueError(f"calib_atlas_vecs must be [N={calib_input_ids.shape[0]}, d_atlas={reader.d_atlas}]")
    H_all = capture_kv_inputs(reader, calib_input_ids, calib_attention_mask, batch_size)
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
