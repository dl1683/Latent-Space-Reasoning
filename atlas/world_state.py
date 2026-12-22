"""Compact persistent whole-corpus latent world-state (G, P) with custody-bound latent banks.

WorldStateCompiler reads every active window embedding D [N, d] twice in bounded chunks and
emits a slot state G [K, d] plus a query-blind sparse posting matrix P (top-L slots per
window, P_idx [N, L] / P_val [N, L]). Pass 1 is exact streaming attention from learned
slot queries (online log-sum-exp, order- and partition-invariant); slots then interact
(bidirectional self-attention + FFN, identity for the pooled-G control); Pass 2 reads D
again with the interacted slots as queries, producing G and P in the same stream.

WorldStateArtifact persists (G, P) bound to one AtlasSnapshot generation (epoch_id,
data_version, snapshot content digest, snapshot input digest over the active embedding rows,
encoder_id, compiler digest incl. config), SHA-256 verified on load and fail-closed on any
mismatch. BoundLatentBank binds immutable unit-normalized embedding rows to the same artifact
and snapshot generation. Withdrawn (tombstoned) units are masked immediately, but a tombstoned
artifact never validates against any snapshot: G still carries retired content until (G, P)
is recompiled over the surviving units.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import os
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

FORMAT = "atlas-world-state-v1"
# Persisted-artifact migration boundary: only artifacts bound from sealed compile-time provenance carry this
# recipe. Earlier atlas-world-state-v1 files (FP32 or INT8) lack it and must be recompiled and rebound.
_CUSTODY_RECIPE = "sealed_compile_v1"
# meta key sealing meta + G + P + unit_ids + active_mask at bind()/withdraw_units(): reassembling an artifact from
# a bound one's meta with other arrays (or other meta) fails construction; custody requires it under the recipe.
_SEAL_KEY = "compiled_content_sha256"
RECOMPUTE_MASS_FRACTION = 1e-4


class WorldStateIntegrityError(ValueError):
    """Persisted world-state is unreadable, malformed, or fails its content SHA-256."""


class StaleWorldStateError(ValueError):
    """World-state is not bound to the given AtlasSnapshot generation."""


def _raw_bytes(t: Tensor) -> bytes:
    """Exact bytes of a tensor in its own dtype (BF16/FP16/FP32/FP64/int/bool; 0-dim and empty included)."""
    return t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()


def _absorb_tensor(h: Any, name: str, t: Tensor) -> None:
    h.update(f"{name}:{t.dtype}:{tuple(t.shape)}\n".encode("utf-8"))
    h.update(_raw_bytes(t))


def module_digest(module: nn.Module) -> str:
    """SHA-256 over a module's class, explicit config, repr, and every state tensor (name, dtype, shape, bytes).

    `module.config` (when present) must list every behavior-changing hyperparameter, including
    ones that leave weight shapes unchanged (e.g. n_heads).
    """
    config = json.dumps(getattr(module, "config", None), sort_keys=True, separators=(",", ":"))
    h = hashlib.sha256(f"{type(module).__name__}\n{config}\n{module!r}\n".encode("utf-8"))
    for name, t in sorted(module.state_dict().items()):
        _absorb_tensor(h, name, t)
    return h.hexdigest()


class _InputDigest:
    """Ordered, chunking-invariant SHA-256 of the exact compile-input rows (raw bytes, own dtype, no cast).

    Every chunk must share one dtype and the row width; dtype, width and row count are bound in the
    trailer, so compile chunks and bind blocks of any size give one digest for the same rows.
    """

    def __init__(self, dim: int) -> None:
        self.dim, self.dtype, self.rows = int(dim), None, 0
        self._h = hashlib.sha256(f"{FORMAT}:compile-input\n".encode("utf-8"))

    def update(self, x: Tensor) -> None:
        if x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError(f"compile input rows must be [n, {self.dim}], got {tuple(x.shape)}")
        if self.dtype is None:
            self.dtype = x.dtype
        elif x.dtype != self.dtype:
            raise ValueError(f"compile input dtype changed across chunks: {self.dtype} -> {x.dtype}")
        self._h.update(_raw_bytes(x))
        self.rows += int(x.shape[0])

    def hexdigest(self) -> str:
        h = self._h.copy()
        h.update(f"\nrows={self.rows}:dim={self.dim}:dtype={self.dtype}\n".encode("utf-8"))
        return h.hexdigest()


def _outputs_digest(G: Tensor, P_idx: Tensor, P_val: Tensor) -> str:
    """Raw-byte digest of compiled (G, P_idx, P_val), dtype and shape included."""
    h = hashlib.sha256(f"{FORMAT}:compile-output\n".encode("utf-8"))
    for name, t in (("G", G), ("P_idx", P_idx), ("P_val", P_val)):
        _absorb_tensor(h, name, t)
    return h.hexdigest()


def _chunks(D: Any, chunk_size: int, like: Tensor, digest: _InputDigest | None = None) -> Iterator[tuple[int, Tensor]]:
    """Yield (start, chunk) of D as tensors with `like`'s dtype/device. D: ndarray, Tensor, or sliceable.

    `digest` (optional) absorbs every chunk in order, in its own dtype, before the cast. With a digest each
    chunk is first copied privately: the hashed bytes are the bytes computed on, whatever the caller's
    memory holds afterwards.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    n = len(D)
    for s in range(0, n, chunk_size):
        x = D[s : s + chunk_size]
        x = x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x))
        if digest is not None:
            x = x.detach().clone()
            digest.update(x)
        yield s, x.to(device=like.device, dtype=like.dtype)


class _MHA(nn.Module):
    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        if dim % n_heads:
            raise ValueError("dim must be divisible by n_heads")
        self.n_heads = n_heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, x: Tensor, ctx: Tensor) -> Tensor:
        h, dh = self.n_heads, x.shape[-1] // self.n_heads
        q = self.q(x).view(-1, h, dh).transpose(0, 1)
        k = self.k(ctx).view(-1, h, dh).transpose(0, 1)
        v = self.v(ctx).view(-1, h, dh).transpose(0, 1)
        att = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(dh), dim=-1)
        return self.o((att @ v).transpose(0, 1).reshape(x.shape[0], -1))


def _ffn(dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))


class _SlotMixer(nn.Module):
    """Pre-norm bidirectional self-attention + residual FFN across slots."""

    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn, self.ffn = _MHA(dim, n_heads), _ffn(dim)

    def forward(self, x: Tensor) -> Tensor:
        y = self.ln1(x)
        x = x + self.attn(y, y)
        return x + self.ffn(self.ln2(x))


class _CompiledFields(NamedTuple):
    G: Tensor  # [K, d]
    P_idx: Tensor  # [N, L] int64 slot ids, deterministic (lowest slot on tie)
    P_val: Tensor  # [N, L] nonnegative differentiable weights


_PROVENANCE_KEY = os.urandom(32)  # process-local seal key: provenance is sealed and verified in one process
_PROVENANCE_TOKEN = object()  # private construction sentinel: provenance comes only from compile()


@dataclass(frozen=True, eq=False)
class _CompileProvenance:
    """Sealed compile-time custody: ordered raw-byte digest (and dtype) of the rows both passes read,
    raw-byte digest of the returned (G, P_idx, P_val), the compiler digest (identical before Pass 1 and
    after Pass 2), and whether Pass 1 was replaced by a caller-supplied G0. `seal` is a keyed digest over
    every field, so an edited or replaced record fails verified()."""

    input_sha256: str
    input_dtype: str
    output_sha256: str
    compiler_digest: str
    g0_override: bool
    _token: InitVar[object]
    seal: str = field(init=False, repr=False)

    def __post_init__(self, _token: object) -> None:
        if _token is not _PROVENANCE_TOKEN:
            raise TypeError("compile provenance is created only by WorldStateCompiler.compile()")
        object.__setattr__(self, "seal", self._expected_seal())

    def _expected_seal(self) -> str:
        body = json.dumps([self.input_sha256, self.input_dtype, self.output_sha256, self.compiler_digest,
                           bool(self.g0_override)], separators=(",", ":"))
        return hmac.new(_PROVENANCE_KEY, body.encode("utf-8"), hashlib.sha256).hexdigest()

    def verified(self) -> bool:
        return isinstance(self.seal, str) and hmac.compare_digest(self.seal, self._expected_seal())


class CompiledWorldState(_CompiledFields):
    """(G, P_idx, P_val) plus read-only compile-time custody `provenance` (sealed under no_grad,
    None for grad-enabled compiles). bind() requires it verified and matching the output bytes."""

    def __new__(cls, G: Tensor, P_idx: Tensor, P_val: Tensor,
                provenance: _CompileProvenance | None = None) -> "CompiledWorldState":
        self = super().__new__(cls, G, P_idx, P_val)
        object.__setattr__(self, "provenance", provenance)
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("CompiledWorldState is read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("CompiledWorldState is read-only")


@dataclass
class StreamingPass1State:
    """Fixed-projection Pass-1 accumulators (float64, no autograd) supporting additive updates.

    float64 rounding leaves an absolute error of ~eps times the largest mass the state has
    ever held, so surviving mass is compared against a high-water mark (den_peak, abs_peak;
    rescaled with m) rather than the pre-drop mass: any surviving fraction of the peak above
    RECOMPUTE_MASS_FRACTION is recovered to ~1e-12 relative, even across staged drops; below
    it, the update is refused and `needs_recompute` is set so the caller rebuilds from the
    surviving rows. Mass is tracked for the denominator (den) and per numerator entry
    (abs_num = sum e * |v|), so a drop that cancels a value-dominant row is caught even when
    the attention weights are even. Accumulators stay in PROJECTED value coordinates (unlike the
    folded compile stream): the abs_num guard is only exact there, e.g. dropping (A, -A) from
    {(A, -A), (A, -A + 128)} under W_v = [1, 1] must leave 128, which an unprojected numerator
    rounds away while its |x| mass stays large.
    The Pass-1 projections are cloned at construction: later edits to the live compiler
    never leak into incremental updates.
    """

    q: Tensor  # [K, d] slot queries
    w_k: Tensor  # [d, d]
    w_v: Tensor  # [d, d]
    scale: float
    m: Tensor  # [K] running max logit
    num: Tensor  # [K, d]
    den: Tensor  # [K]
    abs_num: Tensor  # [K, d] running sum e * |v| (numerator absolute mass)
    needs_recompute: bool = False
    den_peak: Tensor | None = None  # [K] high-water mark of den (same m-shift)
    abs_peak: Tensor | None = None  # [K, d] high-water mark of abs_num

    def __post_init__(self) -> None:
        self.q, self.w_k, self.w_v = (t.detach().clone() for t in (self.q, self.w_k, self.w_v))
        self.scale = float(self.scale)
        self.den_peak = self.den.clone() if self.den_peak is None else self.den_peak
        self.abs_peak = self.abs_num.clone() if self.abs_peak is None else self.abs_peak

    def _logits_values(self, D: Any) -> tuple[Tensor, Tensor]:
        x = torch.as_tensor(np.asarray(D) if not torch.is_tensor(D) else D).to(self.q)
        x = x.reshape(-1, self.q.shape[1])
        return (self.q @ (x @ self.w_k.T).T) * self.scale, x @ self.w_v.T

    def absorb(self, D: Any) -> None:
        if len(D) == 0:
            return
        logits, v = self._logits_values(D)
        m_new = torch.maximum(self.m, logits.max(dim=1).values)
        a = torch.exp(self.m - m_new)
        e = torch.exp(logits - m_new[:, None])
        self.num = self.num * a[:, None] + e @ v
        self.abs_num = self.abs_num * a[:, None] + e @ v.abs()
        self.den = self.den * a + e.sum(dim=1)
        self.den_peak = torch.maximum(self.den_peak * a, self.den)
        self.abs_peak = torch.maximum(self.abs_peak * a[:, None], self.abs_num)
        self.m = m_new

    def update_additive(self, add_D: Any = None, drop_D: Any = None) -> bool:
        """Add rows, then subtract dropped rows. Returns False (and flags needs_recompute) if unsafe."""
        if self.needs_recompute:
            return False
        saved = (self.m, self.num, self.den, self.abs_num, self.den_peak, self.abs_peak)
        if add_D is not None:
            self.absorb(add_D)
        if drop_D is not None and len(drop_D):
            logits, v = self._logits_values(drop_D)
            e = torch.exp(logits - self.m[:, None])
            den_after = self.den - e.sum(dim=1)
            abs_after = self.abs_num - e @ v.abs()
            frac = RECOMPUTE_MASS_FRACTION
            den_lost = bool(torch.any(den_after < frac * self.den_peak))
            # Surviving |v| mass below frac of the peak mass: float64 rounding of everything ever
            # absorbed/dropped (~eps * abs_peak) is no longer negligible against what remains.
            num_lost = bool(torch.any((self.abs_peak > 0) & (abs_after < frac * self.abs_peak)))
            finite = bool(torch.all(torch.isfinite(den_after))) and bool(torch.all(torch.isfinite(abs_after)))
            if not finite or den_lost or num_lost:
                self.m, self.num, self.den, self.abs_num, self.den_peak, self.abs_peak = saved
                self.needs_recompute = True
                return False
            self.num, self.den, self.abs_num = self.num - e @ v, den_after, abs_after.clamp_min(0.0)
        return True

    def G0(self) -> Tensor:
        if self.needs_recompute:
            raise RuntimeError("Pass-1 state lost mass to cancellation; recompute from the surviving rows")
        return self.num / self.den[:, None]


class WorldStateCompiler(nn.Module):
    def __init__(
        self,
        dim: int = 512,
        n_slots: int = 128,
        link_budget: int = 4,
        n_heads: int = 8,
        slot_interact: bool = True,
        p_norm: str = "window",
    ) -> None:
        super().__init__()
        if not 1 <= link_budget <= n_slots:
            raise ValueError("link_budget must be in [1, n_slots]")
        if n_slots > np.iinfo(np.uint16).max + 1:
            raise ValueError("n_slots must fit uint16 posting indices")
        if p_norm not in ("window", "slot"):
            raise ValueError("p_norm must be 'window' or 'slot'")
        self.dim, self.n_slots, self.link_budget, self.n_heads = dim, n_slots, link_budget, n_heads
        self.slot_interact, self.p_norm = slot_interact, p_norm
        self.slot_queries = nn.Parameter(torch.randn(n_slots, dim) / math.sqrt(dim))
        self.W_k, self.W_v, self.W_q2, self.W_k2, self.W_v2 = (
            nn.Linear(dim, dim, bias=False) for _ in range(5)
        )
        self.log_tau = nn.Parameter(torch.zeros(()))
        self.mixer = _SlotMixer(dim, n_heads) if slot_interact else nn.Identity()

    @property
    def config(self) -> dict[str, Any]:
        """Every behavior-changing hyperparameter; hashed into the compiler digest."""
        return {"dim": self.dim, "n_slots": self.n_slots, "link_budget": self.link_budget,
                "n_heads": self.n_heads, "slot_interact": self.slot_interact, "p_norm": self.p_norm}

    def extra_repr(self) -> str:
        return ", ".join(f"{k}={v!r}" for k, v in self.config.items())

    @property
    def tau(self) -> Tensor:
        return F.softplus(self.log_tau) + 0.05

    def _scale(self) -> Tensor:
        return 1.0 / (math.sqrt(self.dim) * self.tau)

    @staticmethod
    def _chunk_step(
        x: Tensor, q_k: Tensor, scale: Tensor, m: Tensor, num: Tensor, den: Tensor, L: int,
    ) -> tuple[Tensor, ...]:
        """One online log-sum-exp update over chunk x with folded keys q_k = Q W_k [K, d].

        Accumulates attention-weighted UNPROJECTED rows (num [K, d]); the caller applies W_v once
        after the reduction. Plus top-L postings of x when L > 0.
        """
        logits = (q_k @ x.T) * scale  # [K, c] == Q @ W_k(x).T (bias-free W_k)
        m_new = torch.maximum(m, logits.detach().max(dim=1).values)  # result is m-invariant
        a = torch.exp(m - m_new)
        e = torch.exp(logits - m_new[:, None])
        out = (m_new, num * a[:, None] + e @ x, den * a + e.sum(dim=1))
        if not L:
            return out
        aff = logits.T  # [c, K] slot affinity of each window
        # Stable sort keeps the lowest slot on ties; clone so only [c, L] (not [c, K]) survives.
        order = torch.sort(aff.detach(), dim=1, descending=True, stable=True).indices[:, :L].clone()
        return out + (order, torch.softmax(aff.gather(1, order), dim=1))

    def _stream(
        self, D: Any, Q: Tensor, W_k: nn.Linear, W_v: nn.Linear, chunk_size: int, L: int = 0,
        checkpoint_chunks: bool = False, digest: _InputDigest | None = None,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        """Online log-sum-exp attention of queries Q over all rows of D; optionally top-L postings.

        W_k and W_v are bias-free, so the key projection folds into the queries (q_k = Q W_k, once
        per pass) and the value projection commutes with the attention average (W_v applied once
        to the pooled rows): no per-row W_k(x) / W_v(x). Exact in real arithmetic; float rounding
        differs from the per-row form only by reassociation.

        checkpoint_chunks recomputes each chunk's activations in backward (from the chunk tensor
        already in memory, never re-reading D), bounding activation memory for large-N training.
        """
        if W_k.bias is not None or W_v.bias is not None:
            raise ValueError("folded streaming attention requires bias-free W_k and W_v")
        K = Q.shape[0]
        idx_parts: list[Tensor] = []
        val_parts: list[Tensor] = []
        ckpt = checkpoint_chunks and torch.is_grad_enabled()
        # Attention weights and posting mass accumulate in >= float32 outside autocast: half-precision
        # sums overflow (e.g. 65,536 equal rows) and silently zero G and P.
        acc = torch.promote_types(Q.dtype, torch.float32)
        with torch.autocast(Q.device.type, enabled=False):
            scale = self._scale().to(acc)
            q_k = Q.to(acc) @ W_k.weight.to(acc)  # [K, d], inside the autograd graph
            m = torch.full((K,), -math.inf, dtype=acc, device=Q.device)
            num = q_k.new_zeros(K, W_k.weight.shape[1])
            den = q_k.new_zeros(K)
            for _, x in _chunks(D, chunk_size, q_k, digest):
                args = (x, q_k, scale, m, num, den, L)
                res = checkpoint(self._chunk_step, *args, use_reentrant=False) if ckpt else self._chunk_step(*args)
                m, num, den = res[:3]
                if L:
                    idx_parts.append(res[3])
                    val_parts.append(res[4])
            if not torch.all(den > 0):
                raise ValueError("world-state compile needs at least one window")
            if not torch.all(torch.isfinite(den)):
                raise ValueError("world-state compile hit a non-finite attention denominator")
            pooled = num / den[:, None]
        out = W_v(pooled.to(Q.dtype))
        if not L:
            return out
        return out, torch.cat(idx_parts), torch.cat(val_parts)

    def pass1(
        self, D: Any, chunk_size: int = 4096, checkpoint_chunks: bool = False, digest: _InputDigest | None = None,
    ) -> Tensor:
        return self._stream(D, self.slot_queries, self.W_k, self.W_v, chunk_size, 0, checkpoint_chunks, digest)

    def pass1_state(self, D: Any, chunk_size: int = 4096) -> StreamingPass1State:
        with torch.no_grad():
            f64 = dict(dtype=torch.float64, device=self.slot_queries.device)
            st = StreamingPass1State(
                q=self.slot_queries.detach().to(**f64), w_k=self.W_k.weight.detach().to(**f64),
                w_v=self.W_v.weight.detach().to(**f64), scale=float(self._scale()),
                m=torch.full((self.n_slots,), -math.inf, **f64),
                num=torch.zeros(self.n_slots, self.dim, **f64), den=torch.zeros(self.n_slots, **f64),
                abs_num=torch.zeros(self.n_slots, self.dim, **f64),
            )
            for _, x in _chunks(D, chunk_size, st.q):
                st.absorb(x)
        return st

    def interact(self, G0: Tensor) -> Tensor:
        return self.mixer(G0)

    def pass2(
        self, D: Any, G1: Tensor, chunk_size: int = 4096, checkpoint_chunks: bool = False,
        digest: _InputDigest | None = None,
    ) -> CompiledWorldState:
        G, P_idx, P_val = self._stream(
            D, self.W_q2(G1), self.W_k2, self.W_v2, chunk_size, self.link_budget, checkpoint_chunks, digest
        )
        if self.p_norm == "slot":  # P_val is still in the >= float32 accumulation dtype here
            col = P_val.new_zeros(self.n_slots).scatter_add(0, P_idx.reshape(-1), P_val.reshape(-1))
            if not torch.all(torch.isfinite(col)):
                raise ValueError("world-state compile hit non-finite slot posting mass")
            P_val = P_val / col.clamp_min(torch.finfo(P_val.dtype).tiny)[P_idx]
        return CompiledWorldState(G, P_idx, P_val.to(G.dtype))

    def compile(
        self, D: Any, chunk_size: int = 4096, g0: Tensor | None = None, checkpoint_chunks: bool = False
    ) -> CompiledWorldState:
        """D rows = active windows in artifact row order. g0 overrides Pass 1 (e.g. StreamingPass1State.G0()).

        checkpoint_chunks=True gives identical outputs and gradients with per-chunk activation
        checkpointing (bounded activation memory for large-N grouped training).
        Under no_grad the result carries sealed custody provenance (raw-byte digests of the rows both
        passes read and of the returned (G, P), the compiler digest, the g0 override flag) that bind()
        requires; grad-enabled compiles skip it. Both no_grad passes run on a private copy of the compiler
        taken at entry, whose digest is the recorded one; ValueError if the live compiler no longer matches it
        after Pass 2. StaleWorldStateError if the two passes read different rows.
        """
        if torch.is_grad_enabled():
            G0 = self.pass1(D, chunk_size, checkpoint_chunks) if g0 is None else g0.to(self.slot_queries)
            return self.pass2(D, self.interact(G0), chunk_size, checkpoint_chunks)
        frozen = copy.deepcopy(self)  # every parameter and buffer, fixed for both passes
        compiler_before = module_digest(frozen)
        d1, d2 = _InputDigest(frozen.dim), _InputDigest(frozen.dim)
        G0 = frozen.pass1(D, chunk_size, checkpoint_chunks, d1) if g0 is None else g0.to(frozen.slot_queries)
        G, P_idx, P_val = frozen.pass2(D, frozen.interact(G0), chunk_size, checkpoint_chunks, d2)
        if module_digest(frozen) != compiler_before or module_digest(self) != compiler_before:
            raise ValueError("compiler weights or buffers changed during compile")
        if g0 is None and d1.hexdigest() != d2.hexdigest():
            raise StaleWorldStateError("D changed between the two compile passes")
        provenance = _CompileProvenance(
            d2.hexdigest(), str(d2.dtype), _outputs_digest(G, P_idx, P_val), compiler_before, g0 is not None,
            _PROVENANCE_TOKEN,
        )
        return CompiledWorldState(G, P_idx, P_val, provenance)


# ----------------------------------------------------------------------
# Derived artifact custody
# ----------------------------------------------------------------------

_ARRAYS: dict[str, tuple[type, int]] = {
    "G": (np.float16, 2), "P_idx": (np.uint16, 2), "P_val": (np.float16, 2),
    "unit_ids": (np.int64, 1), "active_mask": (np.bool_, 1),
}
_BINDING_KEYS = ("epoch_id", "data_version", "snapshot_sha256", "snapshot_input_sha256", "encoder_id")
_REPLACE_ATTEMPTS = 12  # capped exponential backoff: ~2.5 s worst case before giving up
_BANK_BLOCK_ROWS = 4096  # detail-bank rows decoded, hashed and normalized per block
_BANK_RAM_RESERVE_BYTES = 2 * 2**30  # host RAM that must stay free after the projected bank peak
_BANK_MAX_BYTES_ENV = "ATLAS_DETAIL_BANK_MAX_BYTES"
_BANK_RAM_USED_CEILING_BYTES = int(52.0 * (1024 ** 3))  # workstation soft admission ceiling on host RAM in use
_BANK_RAM_CEILING_ENV = "ATLAS_DETAIL_BANK_RAM_CEILING_BYTES"


def _host_ram_bytes() -> tuple[int, int]:
    """(used, available) host physical RAM in bytes, used = total - available (psutil, else Win32 /
    /proc/meminfo / sysconf); raises if unknown."""
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        vm = psutil.virtual_memory()
        return int(vm.total) - int(vm.available), int(vm.available)
    if os.name == "nt":
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (f, ctypes.c_ulonglong) for f in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                  "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual",
                                                  "ullAvailExtendedVirtual")]

        st = _MemStatus()
        st.dwLength = ctypes.sizeof(_MemStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            raise OSError("GlobalMemoryStatusEx failed")
        return int(st.ullTotalPhys) - int(st.ullAvailPhys), int(st.ullAvailPhys)
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    info[key] = int(rest.split()[0]) * 1024
        if len(info) == 2:
            return info["MemTotal"] - info["MemAvailable"], info["MemAvailable"]
    except OSError:
        pass
    page = int(os.sysconf("SC_PAGE_SIZE"))
    avail = int(os.sysconf("SC_AVPHYS_PAGES")) * page
    return int(os.sysconf("SC_PHYS_PAGES")) * page - avail, avail


def _available_ram_bytes() -> int:
    """Available host physical RAM in bytes (thin wrapper over _host_ram_bytes); raises if unknown."""
    return _host_ram_bytes()[1]


def _bank_transient_bytes(rows: int, d: int, decode_itemsize: int) -> int:
    """One decode block's transients: decoder output + _read_rows' private copy in the decode dtype, plus
    float32 cast, fp16 round trip and quotient."""
    return rows * d * (2 * int(decode_itemsize) + 3 * 4)


def _check_bank_ram_headroom(need: int, ctx: str) -> None:
    """Fail closed (MemoryError) unless `need` more bytes fit BOTH available host RAM minus
    _BANK_RAM_RESERVE_BYTES AND the host used-RAM ceiling (_BANK_RAM_USED_CEILING_BYTES; the
    $ATLAS_DETAIL_BANK_RAM_CEILING_BYTES override can only lower it, never raise it): used + need <= ceiling.
    Unreadable telemetry fails closed."""
    try:
        available = int(_available_ram_bytes())
        used = int(_host_ram_bytes()[0])
    except Exception as e:
        raise MemoryError(f"host RAM telemetry unavailable for detail-bank admission (fail-closed): {e}") from e
    if need > available - _BANK_RAM_RESERVE_BYTES:
        raise MemoryError(f"detail bank needs ~{need} bytes but only {available} available with a "
                          f"{_BANK_RAM_RESERVE_BYTES}-byte reserve ({ctx}; fail-closed)")
    env = os.environ.get(_BANK_RAM_CEILING_ENV)
    try:
        # Unset -> default; set (even to "") -> must parse, so an empty override fails closed below.
        ceiling = _BANK_RAM_USED_CEILING_BYTES if env is None else min(int(env), _BANK_RAM_USED_CEILING_BYTES)
    except ValueError as e:
        raise MemoryError(f"${_BANK_RAM_CEILING_ENV}={env!r} is not an integer byte count ({ctx}; fail-closed)") from e
    if used + need > ceiling:
        raise MemoryError(f"detail bank needs ~{need} bytes with {used} host RAM in use > used-RAM ceiling "
                          f"{ceiling} ({ctx}; fail-closed)")


def _admit_bank_ram(n: int, d: int, decode_itemsize: int, block_rows: int, max_bytes: int | None) -> int:
    """Fail closed (MemoryError) before allocating a detail bank whose projected peak does not fit.

    Peak = float32 destination [n, d] + its immutable `bytes` freeze copy + one block of transients
    (_bank_transient_bytes). Checked against `max_bytes` (else $ATLAS_DETAIL_BANK_MAX_BYTES, when set) and
    by _check_bank_ram_headroom (available minus reserve AND the host used-RAM ceiling, whichever is
    stricter); unreadable RAM telemetry also fails closed. Returns the projected bytes.
    """
    projected = 2 * n * d * 4 + _bank_transient_bytes(min(n, block_rows), d, decode_itemsize)
    if projected == 0:
        return 0
    if max_bytes is None and os.environ.get(_BANK_MAX_BYTES_ENV):
        max_bytes = int(os.environ[_BANK_MAX_BYTES_ENV])
    if max_bytes is not None and projected > int(max_bytes):
        raise MemoryError(f"detail bank needs ~{projected} bytes > cap {int(max_bytes)} (n={n}, d={d}; fail-closed)")
    _check_bank_ram_headroom(projected, f"n={n}, d={d}")
    return projected


class _SnapshotInputDigest:
    """Streaming snapshot_input_sha256: snapshot content digest, then the active rows in ascending unit_id
    order as raw bytes of one row dtype (taken from the first block; float32 for zero rows) bound in the
    header with the row count. Decoded snapshot rows hash in _snapshot_row_dtype (float32 for FP32 storage,
    the exact float64 decode for INT8 storage), a stand-in's rows in their own dtype, so float64 rows are
    never rounded to float32."""

    def __init__(self, snapshot_sha256: str, n_rows: int, dim: int) -> None:
        self.snapshot_sha256, self.n_rows, self.dim = snapshot_sha256, int(n_rows), int(dim)
        self.dtype: np.dtype | None = None
        self.rows = 0
        self._h: Any = None

    def update(self, rows: np.ndarray) -> None:
        if self._h is None:
            self.dtype = rows.dtype
            self._h = hashlib.sha256(f"{FORMAT}:snapshot-input\n{self.snapshot_sha256}\n".encode("utf-8"))
            self._h.update(f"rows={self.n_rows}:dim={self.dim}:{self.dtype.str}\n".encode("utf-8"))
        elif rows.dtype != self.dtype:
            raise StaleWorldStateError(f"snapshot row dtype changed across blocks: {self.dtype} -> {rows.dtype}")
        self._h.update(np.ascontiguousarray(rows).tobytes())
        self.rows += int(rows.shape[0])

    def hexdigest(self) -> str:
        if self._h is None:
            self.update(np.zeros((0, self.dim), np.float32))
        if self.rows != self.n_rows:
            raise StaleWorldStateError(f"snapshot input digest saw {self.rows} rows, expected {self.n_rows}")
        return self._h.hexdigest()


def _read_rows(snap: Any, block: np.ndarray, decode_dtype: Any) -> np.ndarray:
    """Freshly owned C-contiguous copy of rows `block` (never a view onto decoder or caller storage):
    decoded as `decode_dtype` when the snapshot has a row decoder, else indexed from a stand-in's `_raw_x`
    in its own dtype (never downcast)."""
    decode = getattr(snap, "_decode_x_rows", None)
    if decode is not None:
        return np.array(decode(block, dtype=decode_dtype), dtype=decode_dtype, order="C", copy=True)
    rows = snap._raw_x[block]
    return np.array(rows, dtype=rows.dtype, order="C", copy=True)


def _snapshot_row_dtype(snap: Any) -> np.dtype:
    """Dtype snapshot_input_sha256 hashes decoded rows in, from the snapshot alone: float64 for INT8 storage
    (its exact `codes * scale` decode, so a scale change below float32 resolution is still covered), else the
    stored row dtype widened to at least float32 (float64 when the storage dtype is unknown), so float64 rows
    are never rounded to float32."""
    if getattr(snap, "_is_q8", False):
        return np.dtype(np.float64)
    return np.result_type(getattr(getattr(snap, "_X", None), "dtype", np.float64), np.float32)


def _snapshot_rows(snap: Any, rows: np.ndarray) -> np.ndarray:
    """The rows as snapshot_input_sha256 hashes them: decoded rows in _snapshot_row_dtype, a stand-in's own dtype."""
    if getattr(snap, "_decode_x_rows", None) is not None:
        return np.ascontiguousarray(rows, dtype=_snapshot_row_dtype(snap))
    return rows


def snapshot_input_digest(snap: Any, block_rows: int = 4096) -> str:
    """SHA-256 of snapshot_content_digest(snap) + the embedding rows of its active units (see _SnapshotInputDigest).

    The pointer digest alone does not cover the vectors the compiler reads, so an embedding
    change with unchanged pointers must still invalidate a bound world-state.
    Only active rows are decoded, one block at a time (never the full `_raw_x`, retired rows included);
    a duck-typed stand-in without `_decode_x_rows` has its row array indexed per block instead.
    """
    from atlas.mcp_orient import snapshot_content_digest

    ids = np.fromiter(sorted(int(u) for u in snap.active_ids), np.int64)
    content_sha = snapshot_content_digest(snap)
    return _stream_snapshot_input_digest(snap, ids, _snapshot_row_dtype(snap), block_rows, content_sha)


def _stream_snapshot_input_digest(
    snap: Any, ids: np.ndarray, row_dtype: np.dtype, block_rows: int, snapshot_sha256: str,
    headroom_bytes: Any = None,
) -> str:
    """snapshot_input_sha256 over rows `ids` (ascending), decoded `block_rows` at a time: O(block_rows * d) RAM,
    never a full-bank allocation. `headroom_bytes(rows)` (optional) gives the bytes to admit via
    _check_bank_ram_headroom before each block of `rows` rows is read."""
    n, d = int(ids.size), int(snap.dim)
    h = _SnapshotInputDigest(snapshot_sha256, n, d)
    for s in range(0, n, block_rows):
        if headroom_bytes is not None:
            _check_bank_ram_headroom(headroom_bytes(min(block_rows, n - s)), f"n={n}, d={d}, verify block at row {s}")
        h.update(_snapshot_rows(snap, _read_rows(snap, ids[s : s + block_rows], row_dtype)))
    return h.hexdigest()


def _snapshot_input_digest_from_rows(
    snapshot_sha256: str, raw_rows: np.ndarray, dim: int, block_rows: int = 4096,
) -> str:
    """snapshot_input_digest over already-extracted rows (sorted active-id order, own dtype); 0 rows is valid."""
    n = int(raw_rows.shape[0])
    h = _SnapshotInputDigest(snapshot_sha256, n, dim)
    for s in range(0, n, block_rows):
        h.update(raw_rows[s : s + block_rows])
    return h.hexdigest()


def _bind_read(
    snap: Any, ids: np.ndarray, active: np.ndarray, input_dtype: str, block_rows: int = 4096,
) -> tuple[dict[str, Any], str]:
    """Blockwise read of the active rows -> (snapshot binding, compile-input digest of those rows in `ids` order).

    Rows are decoded `block_rows` at a time in ascending unit_id order, in the wider of _snapshot_row_dtype and
    the compile width (float64 for 8-byte compile inputs: an exact superset of the float32 decoded rows), each
    block a private copy, and streamed into snapshot_input_sha256 (cast to _snapshot_row_dtype, exact) and,
    when `ids` is ascending, into the input digest (cast to the compile input dtype, BF16 included) from the
    same block. INT8 rows reach narrower compile inputs through their FP32 decode, as compile receives them.
    Otherwise each row's SHA-256 is kept (32 bytes per row, never the rows) and a second blockwise read in
    `ids` order feeds the input digest only if every row matches the first read. The pointer-side binding
    and active set must be identical before and after the reads.
    """
    from atlas.mcp_orient import snapshot_content_digest

    in_dtype = getattr(torch, input_dtype.removeprefix("torch."), None)
    if not isinstance(in_dtype, torch.dtype):
        raise StaleWorldStateError(f"compile input dtype {input_dtype} has no snapshot row decode")
    wide = np.result_type(np.float64 if in_dtype.itemsize >= 8 else np.float32, _snapshot_row_dtype(snap))
    feed = np.float32 if getattr(snap, "_is_q8", False) and in_dtype.itemsize < 8 else wide

    def compile_rows(rows: np.ndarray) -> Tensor:
        return torch.from_numpy(rows.astype(feed, copy=False)).to(in_dtype)

    def head() -> tuple[Any, ...]:
        return (int(snap.epoch_id), int(snap.data_version), str(snap.encoder_id), snapshot_content_digest(snap),
                sorted(int(u) for u in snap.active_ids))

    before = head()
    if not np.array_equal(np.asarray(before[4], np.int64), active):
        raise StaleWorldStateError("snapshot changed while binding")
    epoch_id, data_version, encoder_id, content_sha, _ = before
    dim = int(snap.dim)
    snap_digest, digest = _SnapshotInputDigest(content_sha, active.size, dim), _InputDigest(dim)
    ascending = np.array_equal(ids, active)  # else ids is a permutation of active (checked by bind)
    row_sha: list[bytes] = []
    for s in range(0, active.size, block_rows):
        rows = _read_rows(snap, active[s : s + block_rows], wide)
        snap_digest.update(_snapshot_rows(snap, rows))
        if ascending:
            digest.update(compile_rows(rows))
        else:
            row_sha.extend(hashlib.sha256(r.tobytes()).digest() for r in rows)
    if not ascending:
        pos = np.searchsorted(active, ids)
        for s in range(0, ids.size, block_rows):
            rows = _read_rows(snap, ids[s : s + block_rows], wide)
            if any(hashlib.sha256(r.tobytes()).digest() != row_sha[p] for r, p in zip(rows, pos[s : s + block_rows])):
                raise StaleWorldStateError("snapshot rows changed while binding")
            digest.update(compile_rows(rows))
    if head() != before:
        raise StaleWorldStateError("snapshot changed while binding")
    binding = {"epoch_id": epoch_id, "data_version": data_version, "snapshot_sha256": content_sha,
               "snapshot_input_sha256": snap_digest.hexdigest(), "encoder_id": encoder_id}
    return binding, digest.hexdigest()


def _snapshot_header(snap: Any) -> dict[str, Any]:
    """Every binding key except snapshot_input_sha256: pointer-side only, never decodes an embedding row."""
    from atlas.mcp_orient import snapshot_content_digest

    return {"epoch_id": int(snap.epoch_id), "data_version": int(snap.data_version),
            "snapshot_sha256": snapshot_content_digest(snap), "encoder_id": str(snap.encoder_id)}


def _snapshot_binding(snap: Any) -> dict[str, Any]:
    """Full binding: the header plus snapshot_input_sha256 (decodes every active row, blockwise)."""
    return {**_snapshot_header(snap), "snapshot_input_sha256": snapshot_input_digest(snap)}


def _is_sha256_hex(v: Any) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _seal_problem(meta: dict[str, Any]) -> str | None:
    """Under _CUSTODY_RECIPE the seal must be a 64-hex SHA-256 string (never None or missing); else None."""
    if meta.get("custody_recipe") == _CUSTODY_RECIPE and not _is_sha256_hex(meta.get(_SEAL_KEY)):
        return (f"custody seal: {_CUSTODY_RECIPE} artifact lacks a valid meta {_SEAL_KEY} (not minted by bind(); "
                "rebind)")
    return None


def _seal_body(meta: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in meta.items() if k != _SEAL_KEY}


def _sealed_meta(meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """`meta` with _SEAL_KEY set to the content digest of (meta without the seal) + `arrays`. Minted only by
    bind() and withdraw_units(); a direct or dataclasses.replace() construction whose arrays or meta differ
    from the sealed ones fails closed in __post_init__."""
    body = _seal_body(meta)
    return {**body, _SEAL_KEY: _content_digest(body, arrays)}


def _replace_with_backoff(src: Path, dst: Path) -> None:
    """os.replace tolerating transient Windows sharing violations (concurrent reader holds dst)."""
    for i in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(min(0.005 * 2**i, 0.5))


@dataclass(eq=False)
class WorldStateArtifact:
    """(G, P) bound to one AtlasSnapshot generation. Rows = active units, ascending unit_id.

    Construction (bind(), load(), or direct) freezes every array as a read-only view over a private immutable
    `bytes` copy (setflags(write=True) raises) and pins `bound_state_sha256`, the content_sha256 of meta + G + P +
    unit_ids + active_mask at that moment. Only withdraw_units() moves the pin (a recorded withdrawal). Detail-bank
    extraction, latent-memory extraction and save() fail closed (StaleWorldStateError) when the live content no
    longer hashes to the pin: a rebound G, an edited meta, or an unrecorded active_mask swap.

    bind() and withdraw_units() also seal meta[_SEAL_KEY] over (meta without the seal) + every array, so a
    construction (direct or dataclasses.replace) from a sealed meta with other arrays or meta fails here, and so
    does a _CUSTODY_RECIPE meta with the seal missing (construction and load()). The seal is a digest, not a
    MAC: it stops reassembly, while a deliberate re-mint through the private _sealed_meta stays possible (as does
    any in-process forgery).
    """

    G: np.ndarray
    P_idx: np.ndarray
    P_val: np.ndarray
    unit_ids: np.ndarray
    active_mask: np.ndarray
    meta: dict[str, Any]
    _csr: csr_matrix | None = field(default=None, init=False, repr=False)
    _bound_state_sha256: str = field(default="", init=False, repr=False)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_bound_state_sha256" and getattr(self, "_bound_state_sha256", ""):
            raise AttributeError("bound_state_sha256 is pinned at construction; only withdraw_units() moves it")
        super().__setattr__(name, value)

    def __post_init__(self) -> None:
        for name, (dtype, ndim) in _ARRAYS.items():
            a = getattr(self, name)
            if not isinstance(a, np.ndarray) or a.dtype != dtype or a.ndim != ndim:
                raise ValueError(f"{name} must be {np.dtype(dtype)} with ndim {ndim}")
            object.__setattr__(self, name, _bytes_backed(a, dtype))  # private, never re-writeable
        n = self.unit_ids.shape[0]
        if self.P_idx.shape != self.P_val.shape or self.P_idx.shape[0] != n or self.active_mask.shape != (n,):
            raise ValueError("P_idx, P_val, unit_ids, active_mask row counts disagree")
        if n and (np.any(np.diff(self.unit_ids) <= 0) or int(self.P_idx.max()) >= self.G.shape[0]):
            raise ValueError("unit_ids must strictly increase and P_idx must index G slots")
        if not np.all(np.isfinite(self.G)) or not np.all(np.isfinite(self.P_val)) or np.any(self.P_val < 0):
            raise ValueError("G must be finite and P_val finite nonnegative")
        object.__setattr__(self, "meta", json.loads(json.dumps(self.meta)))  # private copy: caller edits cannot reach it
        if _SEAL_KEY in self.meta:  # a present seal (None included) must be the digest of exactly these arrays + meta
            seal = self.meta[_SEAL_KEY]
            want = _content_digest(_seal_body(self.meta), {k: getattr(self, k) for k in _ARRAYS})
            if not (_is_sha256_hex(seal) and hmac.compare_digest(seal, want)):
                raise StaleWorldStateError(f"meta {_SEAL_KEY} SHA-256 seal does not match these arrays + meta (an "
                                           "artifact reassembled from sealed meta; rebind or withdraw_units instead)")
        if problem := _seal_problem(self.meta):  # a _CUSTODY_RECIPE meta with no seal fails here, not just at use
            raise StaleWorldStateError("stale world-state: " + problem)
        # Serializes withdraw_units() (snapshot -> compute -> verify -> commit); not a dataclass field.
        object.__setattr__(self, "_withdraw_lock", threading.RLock())
        object.__setattr__(self, "_bound_state_sha256", self.content_sha256())

    @property
    def bound_state_sha256(self) -> str:
        """content_sha256 pinned at construction (moved only by a recorded withdraw_units())."""
        return self._bound_state_sha256

    def _require_pinned(self, sha: str) -> str:
        """Fail closed unless `sha` (a content digest the caller just computed) equals the pin; returns it."""
        if not hmac.compare_digest(sha, self._bound_state_sha256):
            raise StaleWorldStateError("world-state content no longer matches its pinned bound_state_sha256 "
                                       "(G, P, unit_ids, meta or active_mask changed outside withdraw_units)")
        return sha

    def verify_bound_state(self) -> str:
        """Re-hash the live content and fail closed unless it equals bound_state_sha256 and, under _CUSTODY_RECIPE,
        meta carries a 64-hex seal; returns the digest."""
        sha = self._require_pinned(self.content_sha256())
        if problem := _seal_problem(self.meta):
            raise StaleWorldStateError("stale world-state: " + problem)
        return sha

    @classmethod
    def bind(
        cls, snap: Any, compiled: CompiledWorldState, unit_ids: Sequence[int], compiler: nn.Module | str,
    ) -> "WorldStateArtifact":
        """Bind compiled (G, P) whose rows are `unit_ids` (must equal the snapshot's active set).

        Fail-closed for every `compiler` form (module or digest string): `compiled` must carry verified
        no_grad compile provenance without a g0 override, still hold the exact (G, P) bytes compile
        returned, name a compiler digest equal to `compiler`'s, and have read exactly the snapshot's
        `unit_ids` rows. The snapshot binding and that row check come from one snapshot read.
        """
        unit_ids = tuple(int(u) for u in unit_ids)  # one private copy: every check, lookup and sort reads only it
        ids = np.array(unit_ids, dtype=np.int64)
        ids.setflags(write=False)
        active = np.fromiter(sorted(int(u) for u in snap.active_ids), np.int64)
        if not np.array_equal(np.sort(ids), active):
            raise StaleWorldStateError("world-state rows must be exactly the snapshot's active units")
        n_idx, n_val = compiled[1].shape[0], compiled[2].shape[0]
        if not n_idx == n_val == ids.size:
            raise ValueError(f"compiled rows ({n_idx}, {n_val}) != unit_ids ({ids.size})")
        prov = getattr(compiled, "provenance", None)
        if not (isinstance(prov, _CompileProvenance) and prov.verified()):
            raise StaleWorldStateError("compiled state has no compile-time custody; compile under no_grad")
        if prov.g0_override:
            raise StaleWorldStateError("Pass-1 g0 override is unverified against the rows; compile without g0")
        compiler_digest = compiler if isinstance(compiler, str) else module_digest(compiler)
        if compiler_digest != prov.compiler_digest:
            raise StaleWorldStateError("compiler changed between compile and bind")
        # Private copies: the bytes verified here are exactly the bytes persisted below.
        G_t, Pi_t, Pv_t = (t.detach().clone() for t in compiled)
        if _outputs_digest(G_t, Pi_t, Pv_t) != prov.output_sha256:
            raise StaleWorldStateError("compiled (G, P) changed after compile")
        binding, rows_sha256 = _bind_read(snap, ids, active, prov.input_dtype)
        if rows_sha256 != prov.input_sha256:
            raise StaleWorldStateError("snapshot rows differ from the rows that produced (G, P)")
        G, P_idx, P_val = (t.cpu().float().numpy() if t.dtype == torch.bfloat16 else t.cpu().numpy()
                           for t in (G_t, Pi_t, Pv_t))
        order = np.argsort(ids, kind="stable")
        meta = {"format": FORMAT, "custody_recipe": _CUSTODY_RECIPE, **binding, "compiler_digest": compiler_digest}
        arrays = {"G": G.astype(np.float16), "P_idx": P_idx[order].astype(np.uint16),
                  "P_val": P_val[order].astype(np.float16), "unit_ids": ids[order],
                  "active_mask": np.ones(ids.size, dtype=np.bool_)}
        arrays = {k: _bytes_backed(a, _ARRAYS[k][0]) for k, a in arrays.items()}  # the exact bytes sealed + stored
        return cls(meta=_sealed_meta(meta, arrays), **arrays)

    @property
    def n_active(self) -> int:
        return int(self.active_mask.sum())

    @property
    def tombstoned_dirty(self) -> bool:
        """True once any unit is withdrawn: G still holds its content until a recompile.

        Derived from active_mask (bind always emits an all-active mask), so it survives save/load.
        """
        return not bool(self.active_mask.all())

    @property
    def retired_unit_ids(self) -> np.ndarray:
        return self.unit_ids[~self.active_mask]

    @property
    def nbytes(self) -> int:
        return sum(getattr(self, k).nbytes for k in _ARRAYS)

    def posting_matrix(self) -> csr_matrix:
        """P as CSR [N, K] (rows = handles). Tombstones are masked at scoring time, not here."""
        if self._csr is None:
            n, L = self.P_idx.shape
            self._csr = csr_matrix(
                (self.P_val.astype(np.float32).ravel(), self.P_idx.astype(np.int32).ravel(),
                 np.arange(0, n * L + 1, L, dtype=np.int64)),
                shape=(n, self.G.shape[0]),
            )
        return self._csr

    @staticmethod
    def _rows(table: np.ndarray, unit_ids: Sequence[int]) -> np.ndarray:
        """Row positions of `unit_ids` in the ascending `table` (KeyError on any unknown id)."""
        ids = np.array(unit_ids, dtype=np.int64, copy=True).reshape(-1)
        pos = np.searchsorted(table, ids)
        ok = pos < table.size
        if not np.all(ok) or not np.array_equal(table[pos], ids):
            raise KeyError(f"unknown unit ids: {sorted(set(ids.tolist()) - set(table.tolist()))}")
        return pos

    def withdraw_units(self, unit_ids: Sequence[int]) -> int:
        """Tombstone units (O(log N) row lookup per unit, plus four O(artifact) content hashes and one mask copy
        for the pin check, the old-seal check, the seal/re-pin and the commit fence). Returns newly withdrawn.

        Retired handles are never emitted again, but the artifact becomes tombstoned_dirty and
        validate_against_snapshot rejects it for every generation; recompile (G, P) over the
        surviving units and bind afresh.

        This is the only recorded mutation, and it is atomic: meta and the array refs are snapshotted and checked
        against the pin first (a withdrawal never launders earlier tampering), the new mask, seal and pin are
        derived from that snapshot only, and the commit happens only if the live meta, arrays and content are
        still exactly the snapshot (any mutation while `unit_ids` is read or rows are looked up fails closed,
        empty withdrawals included). Concurrent calls serialize on a per-artifact lock held across the whole
        snapshot -> compute -> verify -> commit section, so no retirement is lost. A seal is re-minted only over
        content its current seal already covers (a 64-hex digest; a None or missing seal under _CUSTODY_RECIPE
        fails closed).
        """
        with self._withdraw_lock:
            meta0 = copy.deepcopy(self.meta)
            arrays0 = {k: getattr(self, k) for k in _ARRAYS}
            sha0 = self._require_pinned(_content_digest(meta0, arrays0))
            if problem := _seal_problem(meta0):
                raise StaleWorldStateError("stale world-state: " + problem + "; nothing withdrawn")
            if _SEAL_KEY in meta0 and not (
                    _is_sha256_hex(meta0[_SEAL_KEY])
                    and hmac.compare_digest(meta0[_SEAL_KEY], _content_digest(_seal_body(meta0), arrays0))):
                raise StaleWorldStateError(f"meta {_SEAL_KEY} does not seal the current content; nothing withdrawn")
            rows = self._rows(arrays0["unit_ids"], unit_ids)  # reads only the snapshotted ids
            mask = np.array(arrays0["active_mask"], dtype=np.bool_, copy=True)
            newly = int(mask[rows].sum())
            mask[rows] = False
            arrays1 = {**arrays0, "active_mask": _bytes_backed(mask, np.bool_)}
            meta1 = _sealed_meta(meta0, arrays1) if _SEAL_KEY in meta0 else meta0
            sha1 = _content_digest(meta1, arrays1)
            # Commit fence: nothing between this check and the commit calls foreign code.
            if (self.meta != meta0 or any(getattr(self, k) is not arrays0[k] for k in _ARRAYS)
                    or self.content_sha256() != sha0 or self._bound_state_sha256 != sha0):
                raise StaleWorldStateError("world-state changed during withdraw_units; nothing withdrawn")
            object.__setattr__(self, "meta", meta1)
            object.__setattr__(self, "active_mask", arrays1["active_mask"])
            object.__setattr__(self, "_bound_state_sha256", sha1)
            return newly

    def _custody_recipe_problem(self) -> str | None:
        recipe = self.meta.get("custody_recipe")
        if recipe != _CUSTODY_RECIPE:
            return (f"custody_recipe: artifact={recipe!r} required={_CUSTODY_RECIPE!r}; "
                    "recompile and bind under sealed compile provenance")
        return _seal_problem(self.meta)

    def validate_custody_recipe(self) -> None:
        """Fail closed unless bound under the current custody recipe; needs no snapshot, so readers that
        skip snapshot validation still reject artifacts persisted before sealed compile provenance."""
        problem = self._custody_recipe_problem()
        if problem:
            raise StaleWorldStateError("stale world-state: " + problem)

    def validate_against_snapshot(self, snap: Any) -> dict[str, Any]:
        """Fail closed unless bound to exactly this snapshot generation, untombstoned, rows == active set,
        and bound under the current custody recipe (artifacts persisted before sealed compile provenance fail).

        Returns the snapshot binding it verified (so callers need not re-hash the snapshot).

        The artifact's live content must equal its CURRENT pin, untombstoned, before any snapshot row is decoded
        (tampering, a rolled-back withdrawal or a tombstoned artifact fails with zero rows read) and again, unchanged
        and untombstoned, after the snapshot read (a withdrawal or rollback racing the read fails closed). The
        snapshot generation (header: epoch_id, data_version, snapshot_sha256, encoder_id) is captured before the
        decode and must be identical after it and equal to the header the decoded binding carries, so a concurrent
        maintain() (e.g. an epoch rotation) landing mid-decode fails closed instead of validating a stale generation.
        """
        before_sha = self.verify_bound_state()
        if self.tombstoned_dirty:  # short-circuit: zero snapshot rows decoded for a tombstoned artifact
            raise StaleWorldStateError("stale world-state: " + self._tombstone_problem())
        header_before = _snapshot_header(snap)
        problems, now = self._snapshot_problems(snap, decode_rows=True)
        if problems:
            raise StaleWorldStateError("stale world-state: " + "; ".join(problems))
        header_after = _snapshot_header(snap)
        if header_after != header_before or any(now.get(k) != v for k, v in header_before.items()):
            raise StaleWorldStateError(
                f"snapshot changed during validation (before {header_before!r}, after {header_after!r})")
        if not hmac.compare_digest(self.verify_bound_state(), before_sha) or self.tombstoned_dirty:
            raise StaleWorldStateError("world-state changed during snapshot validation")
        return now

    def _tombstone_problem(self) -> str:
        return (f"tombstoned units {self.retired_unit_ids[:8].tolist()} still shape G; "
                "recompile (G, P) over the active units before binding")

    def _snapshot_problems(self, snap: Any, *, decode_rows: bool) -> tuple[list[str], dict[str, Any]]:
        """(problems, snapshot binding read). decode_rows=False is the header-only check: every
        validate_against_snapshot condition except snapshot_input_sha256, with zero embedding rows decoded."""
        problems: list[str] = []
        recipe_problem = self._custody_recipe_problem()
        if recipe_problem:
            problems.append(recipe_problem)
        if self.tombstoned_dirty:
            problems.append(self._tombstone_problem())
        now = _snapshot_binding(snap) if decode_rows else _snapshot_header(snap)
        problems += [f"{k}: artifact={self.meta.get(k)!r} snapshot={now[k]!r}"
                     for k in _BINDING_KEYS if k in now and self.meta.get(k) != now[k]]
        live = self.unit_ids[self.active_mask]
        active = np.fromiter((int(u) for u in snap.active_ids), np.int64)
        retired = live[~np.isin(live, active)]
        if retired.size:
            problems.append(f"retired units still active: {retired[:8].tolist()}")
        missing = active[~np.isin(active, self.unit_ids)]
        if missing.size:
            problems.append(f"snapshot units missing from world-state: {np.sort(missing)[:8].tolist()}")
        return problems, now

    def bind_detail_bank(
        self, snap: Any, *, fp16_quantize: bool = False, block_rows: int = _BANK_BLOCK_ROWS,
        max_bank_bytes: int | None = None,
    ) -> "BoundLatentBank":
        """Immutable unit-normalized detail bank D_norm [N, d] in exact artifact row (unit_id) order.

        The artifact must still hash to its pinned bound_state_sha256. The header-only snapshot check (every
        validate_against_snapshot condition except snapshot_input_sha256; no row decoded), that digest, the bound
        snapshot_input_sha256 and a private copy of unit_ids are captured before extraction (which reads only that
        copy). The guarded blockwise decode below IS the snapshot_input_sha256 check: its streaming digest of the
        rows actually extracted must equal the artifact's bound value; a second guarded blockwise pass (RAM headroom
        checked before each block, O(block_rows * d)) re-hashes the snapshot rows after extraction and must match it
        too, so a row mutated after it was decoded fails closed. Afterwards the snapshot header must be
        identical and then, last before freezing (no snapshot call after it), the artifact must be untombstoned,
        still pinned to the same digest, with unchanged unit_ids, else StaleWorldStateError. N = 0 yields an empty
        (0, d) bank. fp16_quantize rounds raw vectors through float16 first.

        Extraction is bounded: before any row is read (and with zero rows decoded so far), the projected peak (the
        float32 destination, its immutable `bytes` freeze copy, and one block of decode transients) must fit
        `max_bank_bytes` (or $ATLAS_DETAIL_BANK_MAX_BYTES), the available host RAM minus a reserve, and the host
        used-RAM ceiling, else MemoryError. Rows are then decoded `block_rows` at a time (RAM headroom rechecked
        before every later block), streamed into the snapshot_input_sha256 check, cast/normalized, and written into
        one preallocated float32 array (no whole-bank FP64 intermediate or extra private copy).
        """
        if type(block_rows) is not int or block_rows < 1:
            raise ValueError("block_rows must be a positive integer")
        artifact_sha = self.verify_bound_state()  # tamper fails closed before any snapshot or row read
        # Captured from the just-verified state, before any foreign (snapshot) code runs: an edit made inside the
        # snapshot reads and restored before the final fence can never steer the digest target or the rows read.
        bound_input_sha = self.meta.get("snapshot_input_sha256")
        ids_copy = np.array(self.unit_ids, dtype=np.int64, copy=True)
        n, d = int(ids_copy.size), int(self.G.shape[1])
        problems, header = self._snapshot_problems(snap, decode_rows=False)  # pointer-side only: zero rows decoded
        if problems:
            raise StaleWorldStateError("stale world-state: " + "; ".join(problems))
        row_dtype = _snapshot_row_dtype(snap)
        _admit_bank_ram(n, d, row_dtype.itemsize, block_rows, max_bank_bytes)
        dest = np.empty((n, d), dtype=np.float32)
        # The rows actually extracted must hash to the bound input digest: a transient swap of
        # _raw_x restored before the re-check below (ABA) would otherwise slip through.
        digest = _SnapshotInputDigest(header["snapshot_sha256"], n, d)
        for s in range(0, n, block_rows):
            if s:  # host RAM may spike mid-decode: recheck the rest of the peak (untouched dest rows,
                # the freeze copy, this block's transients) before each later block
                _check_bank_ram_headroom(
                    (n - s) * d * 4 + n * d * 4 + _bank_transient_bytes(min(block_rows, n - s), d, row_dtype.itemsize),
                    f"n={n}, d={d}, block at row {s}")
            raw = _snapshot_rows(snap, _read_rows(snap, ids_copy[s : s + block_rows], row_dtype))  # hashed as bound
            digest.update(raw)
            blk = np.asarray(raw, dtype=np.float32)
            if fp16_quantize:
                blk = blk.astype(np.float16).astype(np.float32)
            norms = np.linalg.norm(blk, axis=-1, keepdims=True)
            np.divide(blk, np.maximum(norms, np.float32(1e-8)), out=dest[s : s + blk.shape[0]])
            del raw, blk, norms
        if not (isinstance(bound_input_sha, str) and hmac.compare_digest(digest.hexdigest(), bound_input_sha)):
            raise StaleWorldStateError("extracted detail rows do not match bound snapshot_input_sha256")
        # Post-extraction verification pass (blockwise, guarded like the decode): a snapshot row mutated after it
        # was decoded no longer hashes to the bound digest. Headroom per block: the freeze copy still to come plus
        # this block's transients (dest is already allocated), never above the admitted projection.
        post_sha = _stream_snapshot_input_digest(
            snap, ids_copy, row_dtype, block_rows, header["snapshot_sha256"],
            headroom_bytes=lambda rows: n * d * 4 + _bank_transient_bytes(rows, d, row_dtype.itemsize))
        if not hmac.compare_digest(post_sha, bound_input_sha):
            raise StaleWorldStateError("snapshot rows changed during detail-bank extraction "
                                       "(post-extraction snapshot_input_sha256 mismatch)")
        if self._snapshot_problems(snap, decode_rows=False) != ([], header):  # header only: no unguarded decode
            raise StaleWorldStateError("artifact or snapshot changed while binding the detail bank")
        # Artifact fence LAST (after every snapshot call): a withdrawal or rebind racing the final snapshot read
        # above still fails closed here.
        if (self.tombstoned_dirty or self._bound_state_sha256 != artifact_sha
                or self.content_sha256() != artifact_sha or not np.array_equal(self.unit_ids, ids_copy)):
            raise StaleWorldStateError("artifact or snapshot changed while binding the detail bank")
        D_norm = _bytes_backed(dest, np.float32)  # the one freeze copy counted by the RAM admission
        del dest
        unit_ids = _bytes_backed(ids_copy, np.int64)
        snap_in = bound_input_sha
        return BoundLatentBank(
            D_norm=D_norm, unit_ids=unit_ids, artifact_sha256=artifact_sha, snapshot_input_sha256=snap_in,
            fp16_quantized=bool(fp16_quantize),
            bank_sha256=_compute_bank_sha256(artifact_sha, snap_in, bool(fp16_quantize), unit_ids, D_norm),
            _token=_BANK_TOKEN,
        )

    def content_sha256(self, *, G_override: np.ndarray | None = None) -> str:
        """Content digest of meta + arrays. `G_override` hashes those bytes in place of `self.G`, so a caller can
        bind a private copy of G it already extracted to a digest it validated earlier."""
        arrays = {k: getattr(self, k) for k in _ARRAYS}
        if G_override is not None:
            arrays["G"] = G_override
        return _content_digest(self.meta, arrays)

    def save(self, path: str | Path) -> None:
        """Atomically persist exactly the meta + arrays captured here, after they hash to bound_state_sha256.

        Every array is first copied into a fresh view over private immutable `bytes` (a read-only flag alone is
        not immutability: a read-only view over a writable base, or a writable replacement, could still change),
        so the bytes hashed against the pin are exactly the bytes np.savez writes."""
        path = Path(path)
        meta_body = json.loads(json.dumps(self.meta))  # private snapshot: what is hashed is what is written
        arrays = {k: _bytes_backed(getattr(self, k), _ARRAYS[k][0]) for k in _ARRAYS}
        meta = {**meta_body, "content_sha256": self._require_pinned(_content_digest(meta_body, arrays))}
        if problem := _seal_problem(meta_body):  # never persist a sealed-recipe artifact without a valid seal
            raise StaleWorldStateError("stale world-state: " + problem)
        blob = np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)
        tmp = path.with_name(f"{path.name}.tmp-{uuid.uuid4().hex}")
        try:
            with open(tmp, "wb") as f:
                np.savez(f, meta_json=blob, **arrays)
                f.flush()
                os.fsync(f.fileno())
            _replace_with_backoff(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)  # only an unrecoverable failure leaves a staged file to clean
            raise

    @classmethod
    def load(cls, path: str | Path, snapshot: Any = None) -> "WorldStateArtifact":
        try:
            with np.load(path, allow_pickle=False) as z:  # arrays fully read; handle closed on exit
                arrays = {k: np.array(z[k]) for k in _ARRAYS}
                meta = json.loads(bytes(z["meta_json"]).decode("utf-8"))
            expected = meta.pop("content_sha256")
            art = cls(meta=meta, **arrays)
        except Exception as e:  # any unreadable/malformed file fails closed
            raise WorldStateIntegrityError(f"unreadable world-state {path}: {e}") from e
        if meta.get("format") != FORMAT or art.content_sha256() != expected:
            raise WorldStateIntegrityError(f"world-state content SHA-256 mismatch: {path}")
        if snapshot is not None:
            art.validate_against_snapshot(snapshot)
        return art


_BANK_TOKEN = object()  # private construction sentinel: banks come only from bind_detail_bank


def _content_digest(meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> str:
    """WorldStateArtifact content digest over `meta` + the `_ARRAYS` entries of `arrays` (dtype, shape, bytes)."""
    h = hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for name in _ARRAYS:
        a = np.ascontiguousarray(arrays[name])
        h.update(f"\n{name}:{a.dtype.str}:{a.shape}\n".encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def _bytes_backed(a: np.ndarray, dtype: type) -> np.ndarray:
    """C-contiguous view over an immutable Python `bytes` copy: setflags(write=True) raises ValueError."""
    a = np.ascontiguousarray(a, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=dtype).reshape(a.shape)


def _backing_bytes(a: np.ndarray) -> bytes | None:
    """The immutable `bytes` object an array view ultimately reads (None if it is not bytes-backed)."""
    b: Any = a
    while isinstance(b, np.ndarray):
        b = b.base
    return b if isinstance(b, bytes) else None


def _compute_bank_sha256(
    artifact_sha256: str, snapshot_input_sha256: str, fp16_quantized: bool, unit_ids: np.ndarray, D_norm: np.ndarray,
) -> str:
    h = hashlib.sha256(f"{FORMAT}:latent-bank\n{artifact_sha256}\n{snapshot_input_sha256}\n"
                       f"fp16={bool(fp16_quantized)}\n".encode("utf-8"))
    for name, a in (("unit_ids", unit_ids), ("D_norm", D_norm)):
        a = np.ascontiguousarray(a)
        h.update(f"{name}:{a.dtype.str}:{a.shape}\n".encode("utf-8"))
        if a.size:  # memoryview cannot cast zero-size shapes; an empty array adds no bytes
            h.update(memoryview(a).cast("B"))  # no 97 MB .tobytes() copy
    return h.hexdigest()


@dataclass(frozen=True, eq=False)
class BoundLatentBank:
    """Immutable detail bank bound to one (WorldStateArtifact, snapshot generation).

    Construct only via WorldStateArtifact.bind_detail_bank: `_token` is an InitVar checked in
    __post_init__ and never stored, so dataclasses.replace cannot copy it (TypeError). D_norm and
    unit_ids are views over immutable Python `bytes`, so they cannot be made writable again.
    Hot validation (verify_bytes=False) is O(artifact) not O(N d): dtype, C-contiguity, read-only
    flags, the original arrays' identity, data pointers, shapes and strides, plus the artifact
    content SHA-256 and binding; full SHA-256 of D_norm bytes (~35 ms at N=47,671, d=512) runs
    only with verify_bytes=True / verify_integrity(), and in extract_rows (which reads the canonical bytes).
    """

    D_norm: np.ndarray  # [N, d] float32, unit rows, bytes-backed read-only
    unit_ids: np.ndarray  # [N] int64, bytes-backed read-only
    artifact_sha256: str
    snapshot_input_sha256: str
    fp16_quantized: bool
    bank_sha256: str
    _token: InitVar[object]
    _d_ref: np.ndarray | None = field(default=None, init=False, repr=False)  # keeps the originals alive
    _ids_ref: np.ndarray | None = field(default=None, init=False, repr=False)
    _d_ptr: int = field(default=0, init=False, repr=False)
    _ids_ptr: int = field(default=0, init=False, repr=False)
    _d_shape: tuple[int, ...] = field(default=(), init=False, repr=False)
    _d_strides: tuple[int, ...] = field(default=(), init=False, repr=False)
    _ids_shape: tuple[int, ...] = field(default=(), init=False, repr=False)
    _ids_strides: tuple[int, ...] = field(default=(), init=False, repr=False)

    def __post_init__(self, _token: object) -> None:
        if _token is not _BANK_TOKEN:
            raise TypeError("use WorldStateArtifact.bind_detail_bank(snapshot)")
        if problems := self._layout_problems():
            raise ValueError("bad bank arrays: " + "; ".join(problems))
        for k, v in (("_d_ref", self.D_norm), ("_ids_ref", self.unit_ids),
                     ("_d_ptr", self.D_norm.__array_interface__["data"][0]),
                     ("_ids_ptr", self.unit_ids.__array_interface__["data"][0]),
                     ("_d_shape", self.D_norm.shape), ("_d_strides", self.D_norm.strides),
                     ("_ids_shape", self.unit_ids.shape), ("_ids_strides", self.unit_ids.strides)):
            object.__setattr__(self, k, v)
        self.verify_integrity()

    def _layout_problems(self) -> list[str]:
        problems: list[str] = []
        if self.D_norm.dtype != np.float32 or self.unit_ids.dtype != np.int64:
            problems.append(f"dtypes {self.D_norm.dtype}/{self.unit_ids.dtype} != float32/int64")
        if not (self.D_norm.flags.c_contiguous and self.unit_ids.flags.c_contiguous):
            problems.append("bank arrays are not C-contiguous")
        if self.D_norm.flags.writeable or self.unit_ids.flags.writeable:
            problems.append("bank arrays became writable")
        return problems

    @property
    def n(self) -> int:
        return int(self.unit_ids.size)

    def verify_integrity(self) -> None:
        """Full SHA-256 over D_norm + unit_ids bytes; StaleWorldStateError on any mismatch."""
        got = _compute_bank_sha256(self.artifact_sha256, self.snapshot_input_sha256, self.fp16_quantized,
                                   self.unit_ids, self.D_norm)
        if got != self.bank_sha256:
            raise StaleWorldStateError("detail bank bytes fail their SHA-256 (tampered or reordered rows)")

    def extract_rows(self, rows: Any, artifact: WorldStateArtifact, *, snapshot: Any = None) -> np.ndarray:
        """Private float32 copy of D_norm[rows], read from a canonical view of the immutable backing bytes.

        dtype/shape/strides of D_norm and unit_ids stay mutable even though their bytes do not, so a
        reinterpretation restored before the next check could otherwise leak into the copy. The rows are
        therefore indexed from fresh float32/int64 views over the backing `bytes`, laid out by the shapes
        pinned at binding, whose full SHA-256 must equal bank_sha256 (O(N d) per call).

        A cheap pin check fails fast before hashing; the full artifact + snapshot validation runs AFTER the private
        copy, immediately before returning, so a unit withdrawn (or the generation rotated) while the bytes were
        hashed/copied fails closed instead of leaking its row.
        """
        rows = np.array(rows, dtype=np.int64, copy=True).reshape(-1)  # private: caller edits cannot reach it
        self.validate(artifact)  # fail fast (no snapshot decode); authoritative revalidation follows the copy
        d_raw, ids_raw = _backing_bytes(self.D_norm), _backing_bytes(self.unit_ids)
        if d_raw is None or ids_raw is None:
            raise StaleWorldStateError("detail bank arrays are not backed by immutable bytes")
        try:
            ids = np.frombuffer(ids_raw, dtype=np.int64).reshape(self._ids_shape)
            view = np.frombuffer(d_raw, dtype=np.float32).reshape(self._d_shape)
        except ValueError as e:
            raise StaleWorldStateError(f"detail bank bytes do not fit the bound layout: {e}") from None
        if (view.ndim != 2 or ids.ndim != 1 or view.shape[0] != ids.size
                or _compute_bank_sha256(self.artifact_sha256, self.snapshot_input_sha256, self.fp16_quantized,
                                        ids, view) != self.bank_sha256):
            raise StaleWorldStateError("detail bank bytes fail their SHA-256 (tampered or reinterpreted)")
        if rows.size == 0 or rows.min() < 0 or rows.max() >= view.shape[0]:
            raise IndexError(f"rows must be non-empty and within [0, {view.shape[0]})")
        out = np.ascontiguousarray(view[rows], dtype=np.float32)  # fancy-index private copy
        req_units = ids[rows].tolist()  # from the hash-verified canonical view, outside the fence
        self.validate(artifact, snapshot=snapshot)  # TOCTOU: withdrawal/rotation during hash+copy fails closed
        # Final release fence under withdraw_units' own lock: a withdrawal landing inside the validation above
        # (e.g. during its np.array_equal) has fully committed or not started. The snapshot generation and the
        # requested units' liveness are read INSIDE the lock, so a rotation or retirement landing while this call
        # waited on it fails closed. Plain attribute/dict/byte reads only (no NumPy method calls).
        with artifact._withdraw_lock:
            mask_raw = _backing_bytes(artifact.active_mask)
            stale = (mask_raw is None or b"\x00" in mask_raw
                     or artifact._bound_state_sha256 != self.artifact_sha256
                     or artifact.meta.get("snapshot_input_sha256") != self.snapshot_input_sha256
                     or self.D_norm.dtype != np.float32)
            if not stale and snapshot is not None:
                # Atlas.refresh adopts a new snapshot under its own lock. Epoch/version can repeat across a
                # replacement, so fence the complete pointer-side identity (including content digest and
                # encoder) while holding the lock used by refresh. The artifact lock is acquired first here;
                # refresh never acquires it, so this order cannot form a cycle with snapshot maintenance.
                snapshot_lock = getattr(snapshot, "_lock", None)
                if snapshot_lock is None:
                    stale = True
                else:
                    with snapshot_lock:
                        header = _snapshot_header(snapshot)
                        stale = any(header.get(key) != artifact.meta.get(key) for key in
                                    ("epoch_id", "data_version", "snapshot_sha256", "encoder_id"))
                        live = getattr(snapshot, "_active", None)
                        if not stale:
                            stale = (any(not (0 <= u < len(live) and bool(live[u])) for u in req_units)
                                     if live is not None else any(u not in snapshot.active_ids for u in req_units))
            if stale:
                raise StaleWorldStateError("artifact or detail bank changed during extract_rows; rows not released")
        return out

    def validate(self, artifact: WorldStateArtifact, *, snapshot: Any = None, verify_bytes: bool = False) -> None:
        """Fail closed unless this bank still matches `artifact` (and `snapshot`'s generation, if given).

        The artifact's live content must first equal its CURRENT pin (verify_bound_state): matching only the
        digest captured at binding would accept a withdrawal rolled back by restoring the old active_mask."""
        live_sha = artifact.verify_bound_state()
        problems: list[str] = []
        if artifact.tombstoned_dirty:
            problems.append("artifact has tombstoned units")
        if live_sha != self.artifact_sha256:
            problems.append("artifact content changed since binding")
        if artifact.meta.get("snapshot_input_sha256") != self.snapshot_input_sha256:
            problems.append("artifact snapshot_input_sha256 differs from the bank's")
        if not np.array_equal(artifact.unit_ids, self.unit_ids):
            problems.append("unit_ids differ from the artifact rows")
        if self.D_norm.shape != (artifact.unit_ids.size, artifact.G.shape[1]):
            problems.append(f"D_norm shape {self.D_norm.shape} != (N, d) of the artifact")
        problems += self._layout_problems()
        if (self.D_norm is not self._d_ref or self.unit_ids is not self._ids_ref
                or self.D_norm.__array_interface__["data"][0] != self._d_ptr
                or self.unit_ids.__array_interface__["data"][0] != self._ids_ptr
                or self.D_norm.shape != self._d_shape or self.D_norm.strides != self._d_strides
                or self.unit_ids.shape != self._ids_shape or self.unit_ids.strides != self._ids_strides):
            problems.append("bank arrays were replaced after binding")
        if problems:
            raise StaleWorldStateError("stale detail bank: " + "; ".join(problems))
        if verify_bytes:
            self.verify_integrity()
        if snapshot is not None:
            now = artifact.validate_against_snapshot(snapshot)
            if now["snapshot_input_sha256"] != self.snapshot_input_sha256:
                raise StaleWorldStateError("detail bank is bound to a different snapshot generation")
            # Pin again AFTER the final snapshot read: a withdrawal rolled back inside it fails closed here.
            if artifact.verify_bound_state() != self.artifact_sha256 or artifact.tombstoned_dirty:
                raise StaleWorldStateError("artifact changed during detail bank snapshot validation")
