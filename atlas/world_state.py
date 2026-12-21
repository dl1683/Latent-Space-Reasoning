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
    h = _SnapshotInputDigest(snapshot_content_digest(snap), ids.size, int(snap.dim))
    for s in range(0, ids.size, block_rows):
        h.update(_snapshot_rows(snap, _read_rows(snap, ids[s : s + block_rows], _snapshot_row_dtype(snap))))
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


def _snapshot_binding(snap: Any) -> dict[str, Any]:
    from atlas.mcp_orient import snapshot_content_digest

    return {"epoch_id": int(snap.epoch_id), "data_version": int(snap.data_version),
            "snapshot_sha256": snapshot_content_digest(snap), "snapshot_input_sha256": snapshot_input_digest(snap),
            "encoder_id": str(snap.encoder_id)}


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
    """(G, P) bound to one AtlasSnapshot generation. Rows = active units, ascending unit_id."""

    G: np.ndarray
    P_idx: np.ndarray
    P_val: np.ndarray
    unit_ids: np.ndarray
    active_mask: np.ndarray
    meta: dict[str, Any]
    _csr: csr_matrix | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        for name, (dtype, ndim) in _ARRAYS.items():
            a = getattr(self, name)
            if a.dtype != dtype or a.ndim != ndim:
                raise ValueError(f"{name} must be {np.dtype(dtype)} with ndim {ndim}")
        n = self.unit_ids.shape[0]
        if self.P_idx.shape != self.P_val.shape or self.P_idx.shape[0] != n or self.active_mask.shape != (n,):
            raise ValueError("P_idx, P_val, unit_ids, active_mask row counts disagree")
        if n and (np.any(np.diff(self.unit_ids) <= 0) or int(self.P_idx.max()) >= self.G.shape[0]):
            raise ValueError("unit_ids must strictly increase and P_idx must index G slots")
        if not np.all(np.isfinite(self.G)) or not np.all(np.isfinite(self.P_val)) or np.any(self.P_val < 0):
            raise ValueError("G must be finite and P_val finite nonnegative")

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
        return cls(
            G=G.astype(np.float16), P_idx=P_idx[order].astype(np.uint16), P_val=P_val[order].astype(np.float16),
            unit_ids=ids[order], active_mask=np.ones(ids.size, dtype=np.bool_), meta=meta,
        )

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

    def _rows(self, unit_ids: Sequence[int]) -> np.ndarray:
        ids = np.asarray(unit_ids, dtype=np.int64).reshape(-1)
        pos = np.searchsorted(self.unit_ids, ids)
        ok = pos < self.unit_ids.size
        if not np.all(ok) or not np.array_equal(self.unit_ids[pos], ids):
            raise KeyError(f"unknown unit ids: {sorted(set(ids.tolist()) - set(self.unit_ids.tolist()))}")
        return pos

    def withdraw_units(self, unit_ids: Sequence[int]) -> int:
        """Tombstone units (O(1) mask flip per unit after an O(log N) row lookup). Returns newly withdrawn.

        Retired handles are never emitted again, but the artifact becomes tombstoned_dirty and
        validate_against_snapshot rejects it for every generation; recompile (G, P) over the
        surviving units and bind afresh.
        """
        rows = self._rows(unit_ids)
        newly = int(self.active_mask[rows].sum())
        self.active_mask[rows] = False
        return newly

    def _custody_recipe_problem(self) -> str | None:
        recipe = self.meta.get("custody_recipe")
        if recipe == _CUSTODY_RECIPE:
            return None
        return (f"custody_recipe: artifact={recipe!r} required={_CUSTODY_RECIPE!r}; "
                "recompile and bind under sealed compile provenance")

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
        """
        problems: list[str] = []
        recipe_problem = self._custody_recipe_problem()
        if recipe_problem:
            problems.append(recipe_problem)
        if self.tombstoned_dirty:
            problems.append(f"tombstoned units {self.retired_unit_ids[:8].tolist()} still shape G; "
                            "recompile (G, P) over the active units before binding")
        now = _snapshot_binding(snap)
        problems += [f"{k}: artifact={self.meta.get(k)!r} snapshot={now[k]!r}"
                     for k in _BINDING_KEYS if self.meta.get(k) != now[k]]
        live = self.unit_ids[self.active_mask]
        active = np.fromiter((int(u) for u in snap.active_ids), np.int64)
        retired = live[~np.isin(live, active)]
        if retired.size:
            problems.append(f"retired units still active: {retired[:8].tolist()}")
        missing = active[~np.isin(active, self.unit_ids)]
        if missing.size:
            problems.append(f"snapshot units missing from world-state: {np.sort(missing)[:8].tolist()}")
        if problems:
            raise StaleWorldStateError("stale world-state: " + "; ".join(problems))
        return now

    def bind_detail_bank(self, snap: Any, *, fp16_quantize: bool = False) -> "BoundLatentBank":
        """Immutable unit-normalized detail bank D_norm [N, d] in exact artifact row (unit_id) order.

        The snapshot binding, artifact SHA-256, and a private copy of unit_ids are captured before
        extraction (which reads only that copy); afterwards the artifact must be untombstoned, its
        content and unit_ids unchanged, and the snapshot binding identical, else StaleWorldStateError.
        The bank is built from the captured values only. N = 0 yields an empty (0, d) bank.
        fp16_quantize rounds raw vectors through float16 first.
        """
        before_binding = self.validate_against_snapshot(snap)
        artifact_sha = self.content_sha256()
        ids_copy = np.array(self.unit_ids, dtype=np.int64, copy=True)
        d = int(self.G.shape[1])
        if ids_copy.size:
            raw = _snapshot_rows(snap, _read_rows(snap, ids_copy, _snapshot_row_dtype(snap)))  # hashed as bound
        else:
            raw = np.zeros((0, d), dtype=np.float32)
        # The rows actually extracted must hash to the bound input digest: a transient swap of
        # _raw_x restored before the re-check below (ABA) would otherwise slip through.
        if (_snapshot_input_digest_from_rows(before_binding["snapshot_sha256"], raw, d)
                != before_binding["snapshot_input_sha256"]):
            raise StaleWorldStateError("extracted detail rows do not match bound snapshot_input_sha256")
        raw = np.ascontiguousarray(raw, dtype=np.float32)
        if (self.tombstoned_dirty or self.content_sha256() != artifact_sha
                or not np.array_equal(self.unit_ids, ids_copy)
                or self.validate_against_snapshot(snap) != before_binding):
            raise StaleWorldStateError("artifact or snapshot changed while binding the detail bank")
        if fp16_quantize:
            raw = raw.astype(np.float16).astype(np.float32)
        norms = np.linalg.norm(raw, axis=-1, keepdims=True)
        D_norm = _bytes_backed(raw / np.maximum(norms, np.float32(1e-8)), np.float32)
        unit_ids = _bytes_backed(ids_copy, np.int64)
        snap_in = before_binding["snapshot_input_sha256"]
        return BoundLatentBank(
            D_norm=D_norm, unit_ids=unit_ids, artifact_sha256=artifact_sha, snapshot_input_sha256=snap_in,
            fp16_quantized=bool(fp16_quantize),
            bank_sha256=_compute_bank_sha256(artifact_sha, snap_in, bool(fp16_quantize), unit_ids, D_norm),
            _token=_BANK_TOKEN,
        )

    def content_sha256(self, *, G_override: np.ndarray | None = None) -> str:
        """Content digest of meta + arrays. `G_override` hashes those bytes in place of `self.G`, so a caller can
        bind a private copy of G it already extracted to a digest it validated earlier."""
        h = hashlib.sha256(json.dumps(self.meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        for name in _ARRAYS:
            a = np.ascontiguousarray(G_override if name == "G" and G_override is not None else getattr(self, name))
            h.update(f"\n{name}:{a.dtype.str}:{a.shape}\n".encode("utf-8"))
            h.update(a.tobytes())
        return h.hexdigest()

    def save(self, path: str | Path) -> None:
        path = Path(path)
        meta = {**self.meta, "content_sha256": self.content_sha256()}
        blob = np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)
        tmp = path.with_name(f"{path.name}.tmp-{uuid.uuid4().hex}")
        try:
            with open(tmp, "wb") as f:
                np.savez(f, meta_json=blob, **{k: getattr(self, k) for k in _ARRAYS})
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
        """
        rows = np.array(rows, dtype=np.int64, copy=True).reshape(-1)  # private: caller edits cannot reach it
        self.validate(artifact, snapshot=snapshot)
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
        return np.ascontiguousarray(view[rows], dtype=np.float32)  # fancy-index copy

    def validate(self, artifact: WorldStateArtifact, *, snapshot: Any = None, verify_bytes: bool = False) -> None:
        """Fail closed unless this bank still matches `artifact` (and `snapshot`'s generation, if given)."""
        problems: list[str] = []
        if artifact.tombstoned_dirty:
            problems.append("artifact has tombstoned units")
        if artifact.content_sha256() != self.artifact_sha256:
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
