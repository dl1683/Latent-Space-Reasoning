"""Compact persistent whole-corpus latent world-state (G, P) and set-witness router.

WorldStateCompiler reads every active window embedding D [N, d] twice in bounded chunks and
emits a slot state G [K, d] plus a query-blind sparse posting matrix P (top-L slots per
window, P_idx [N, L] / P_val [N, L]). Pass 1 is exact streaming attention from learned
slot queries (online log-sum-exp, order- and partition-invariant); slots then interact
(bidirectional self-attention + FFN, identity for the pooled-G control); Pass 2 reads D
again with the interacted slots as queries, producing G and P in the same stream.

SetWitnessRouter maps a query vector q and G (never D, never raw files) to B interacting
witness slot mixtures alpha [B, K] and per-witness private null logits. Handle scores are
s_bi = scale * alpha_b^T P_{:i} over active handles only; assign_witnesses solves an exact
1-to-1 witness->handle assignment on the union of per-witness top-B candidates plus B
private null columns. NumpyWitnessRouter is the dependency-light CPU inference mirror.

LatentWitnessRouter shares that witness trunk (G cross-attention only when use_G) but emits B
unit witness queries W [B, d] in D's embedding space, residual around q: handles are scored by
cosine against a BoundLatentBank (immutable unit-normalized D rows bound to one artifact and
snapshot generation, validated before and after every route), so handles with identical
(P_idx, P_val) rows stay separable. NumpyLatentWitnessRouter is its CPU mirror.

WorldStateArtifact persists (G, P) bound to one AtlasSnapshot generation (epoch_id,
data_version, snapshot content digest, snapshot input digest over the active embedding rows,
encoder_id, compiler digest incl. config), SHA-256 verified on load and fail-closed on any
mismatch. Withdrawn (tombstoned) units are masked immediately for routing, but a tombstoned
artifact never validates against any snapshot: G still carries retired content until
(G, P) is recompiled over the surviving units.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import uuid
import warnings
from collections.abc import Iterator, Sequence
from dataclasses import InitVar, dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.special import erf
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

FORMAT = "atlas-world-state-v1"
RECOMPUTE_MASS_FRACTION = 1e-4


class WorldStateIntegrityError(ValueError):
    """Persisted world-state is unreadable, malformed, or fails its content SHA-256."""


class StaleWorldStateError(ValueError):
    """World-state is not bound to the given AtlasSnapshot generation."""


def module_digest(module: nn.Module) -> str:
    """SHA-256 over a module's class, explicit config, repr, and every state tensor (name, dtype, shape, bytes).

    `module.config` (when present) must list every behavior-changing hyperparameter, including
    ones that leave weight shapes unchanged (e.g. n_heads).
    """
    config = json.dumps(getattr(module, "config", None), sort_keys=True, separators=(",", ":"))
    h = hashlib.sha256(f"{type(module).__name__}\n{config}\n{module!r}\n".encode("utf-8"))
    for name, t in sorted(module.state_dict().items()):
        a = np.ascontiguousarray(t.detach().cpu().numpy())
        h.update(f"{name}:{a.dtype.str}:{a.shape}\n".encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def _chunks(D: Any, chunk_size: int, like: Tensor) -> Iterator[tuple[int, Tensor]]:
    """Yield (start, chunk) of D as tensors with `like`'s dtype/device. D: ndarray, Tensor, or sliceable."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    n = len(D)
    for s in range(0, n, chunk_size):
        x = D[s : s + chunk_size]
        x = x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x))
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


class CompiledWorldState(NamedTuple):
    G: Tensor  # [K, d]
    P_idx: Tensor  # [N, L] int64 slot ids, deterministic (lowest slot on tie)
    P_val: Tensor  # [N, L] nonnegative differentiable weights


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
        checkpoint_chunks: bool = False,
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
        scale = self._scale()
        K = Q.shape[0]
        q_k = Q @ W_k.weight  # [K, d], inside the autograd graph
        m = torch.full((K,), -math.inf, dtype=Q.dtype, device=Q.device)
        num = Q.new_zeros(K, W_k.weight.shape[1])
        den = Q.new_zeros(K)
        idx_parts: list[Tensor] = []
        val_parts: list[Tensor] = []
        ckpt = checkpoint_chunks and torch.is_grad_enabled()
        for _, x in _chunks(D, chunk_size, Q):
            args = (x, q_k, scale, m, num, den, L)
            res = checkpoint(self._chunk_step, *args, use_reentrant=False) if ckpt else self._chunk_step(*args)
            m, num, den = res[:3]
            if L:
                idx_parts.append(res[3])
                val_parts.append(res[4])
        if not torch.all(den > 0):
            raise ValueError("world-state compile needs at least one window")
        out = W_v(num / den[:, None])
        if not L:
            return out
        return out, torch.cat(idx_parts), torch.cat(val_parts)

    def pass1(self, D: Any, chunk_size: int = 4096, checkpoint_chunks: bool = False) -> Tensor:
        return self._stream(D, self.slot_queries, self.W_k, self.W_v, chunk_size, 0, checkpoint_chunks)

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
        self, D: Any, G1: Tensor, chunk_size: int = 4096, checkpoint_chunks: bool = False
    ) -> CompiledWorldState:
        G, P_idx, P_val = self._stream(
            D, self.W_q2(G1), self.W_k2, self.W_v2, chunk_size, self.link_budget, checkpoint_chunks
        )
        if self.p_norm == "slot":
            col = P_val.new_zeros(self.n_slots).scatter_add(0, P_idx.reshape(-1), P_val.reshape(-1))
            P_val = P_val / col.clamp_min(torch.finfo(P_val.dtype).tiny)[P_idx]
        return CompiledWorldState(G, P_idx, P_val)

    def compile(
        self, D: Any, chunk_size: int = 4096, g0: Tensor | None = None, checkpoint_chunks: bool = False
    ) -> CompiledWorldState:
        """D rows = active windows in artifact row order. g0 overrides Pass 1 (e.g. StreamingPass1State.G0()).

        checkpoint_chunks=True gives identical outputs and gradients with per-chunk activation
        checkpointing (bounded activation memory for large-N grouped training).
        """
        G0 = self.pass1(D, chunk_size, checkpoint_chunks) if g0 is None else g0.to(self.slot_queries)
        return self.pass2(D, self.interact(G0), chunk_size, checkpoint_chunks)


# ----------------------------------------------------------------------
# Router
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class WitnessAssignment:
    rows: np.ndarray  # artifact row of each assigned handle, sorted by (-score, unit_id)
    unit_ids: np.ndarray
    scores: np.ndarray
    witness_idx: np.ndarray
    abstained: tuple[int, ...]  # witnesses matched to their private null
    total: float  # optimal total score incl. null scores

    @property
    def n_abstain(self) -> int:
        return len(self.abstained)


def _top_b(row: np.ndarray, b: int) -> np.ndarray:
    """Indices of the b largest finite entries, ties broken by lowest index, sorted (-score, idx)."""
    finite = np.isfinite(row)
    if int(finite.sum()) <= b:
        idx = np.flatnonzero(finite)
    else:
        kth = np.partition(row, row.size - b)[row.size - b]
        gt = np.flatnonzero(row > kth)
        idx = np.concatenate([gt, np.flatnonzero(row == kth)[: b - gt.size]])
    return idx[np.lexsort((idx, -row[idx]))]


def assign_witnesses(
    scores: np.ndarray, null_scores: np.ndarray, unit_ids: np.ndarray | None = None
) -> WitnessAssignment:
    """Exact 1-to-1 witness assignment over handles + private nulls (maximize total score).

    Restricting columns to the union of each witness's top-B handles preserves the optimal
    total: a witness matched outside its top-B always has a free top-B handle scoring at
    least as much (at most B-1 are taken by the others). When the optimum is not unique the
    chosen handles may differ from a dense solve; the total never does. scores: [B, N] with
    -inf for inactive handles; null_scores: [B], finite (guarantees feasibility).
    """
    scores = np.asarray(scores, dtype=np.float64)
    null_scores = np.asarray(null_scores, dtype=np.float64)
    B = scores.shape[0]
    if null_scores.shape != (B,) or not np.all(np.isfinite(null_scores)):
        raise ValueError("null_scores must be finite with one entry per witness")
    cand = np.unique(np.concatenate([_top_b(r, B) for r in scores] + [np.zeros(0, np.int64)])).astype(np.int64)
    nulls = np.full((B, B), -np.inf)
    np.fill_diagonal(nulls, null_scores)
    cost = np.hstack([scores[:, cand], nulls])
    r, c = linear_sum_assignment(cost, maximize=True)
    real = c < cand.size
    rows, wit, sc = cand[c[real]], r[real], cost[r[real], c[real]]
    ids = rows if unit_ids is None else np.asarray(unit_ids)[rows]
    order = np.lexsort((ids, -sc))
    return WitnessAssignment(
        rows=rows[order], unit_ids=ids[order], scores=sc[order], witness_idx=wit[order],
        abstained=tuple(int(b) for b in sorted(r[~real])), total=float(cost[r, c].sum()),
    )


class SetWitnessRouter(nn.Module):
    """q [d] + G [K, d] -> alpha [B, K] slot mixtures and private null logits [B]. Never sees D."""

    def __init__(
        self, dim: int = 512, n_witness: int = 10, n_heads: int = 8,
        single_mixture: bool = False, init_scale: float = 10.0,
    ) -> None:
        super().__init__()
        if init_scale <= 1.0:
            raise ValueError("init_scale must exceed 1")
        self.dim, self.n_witness, self.n_heads, self.single_mixture = dim, n_witness, n_heads, single_mixture
        self.seeds = nn.Parameter(torch.randn(n_witness, dim) * 0.02)
        self.ln_q, self.ln_g, self.ln_c, self.ln_s, self.ln_f, self.ln_o = (nn.LayerNorm(dim) for _ in range(6))
        self.q_in, self.a_proj = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.cross, self.self_attn = _MHA(dim, n_heads), _MHA(dim, n_heads)
        self.ffn = _ffn(dim)
        self.null_head = nn.Linear(dim, 1)
        self.log_scale = nn.Parameter(torch.tensor(math.log(math.expm1(init_scale - 1.0))))

    def extra_repr(self) -> str:
        return f"dim={self.dim}, n_witness={self.n_witness}, single_mixture={self.single_mixture}"

    @property
    def scale(self) -> Tensor:
        return F.softplus(self.log_scale) + 1.0

    def forward(self, q: Tensor, G: Tensor) -> tuple[Tensor, Tensor]:
        Gn = self.ln_g(G)
        h = self.seeds + self.q_in(self.ln_q(q))[None, :]
        h = h + self.cross(self.ln_c(h), Gn)
        y = self.ln_s(h)
        h = h + self.self_attn(y, y)
        h = h + self.ffn(self.ln_f(h))
        h = self.ln_o(h)
        alpha = torch.softmax(self.a_proj(h) @ Gn.T / math.sqrt(self.dim), dim=-1)
        if self.single_mixture:
            alpha = alpha.mean(dim=0, keepdim=True).expand_as(alpha)
        return alpha, self.null_head(h)[:, 0]

    def handle_logits(
        self, alpha: Tensor, P_idx: Tensor, P_val: Tensor, active_mask: Tensor | None = None
    ) -> Tensor:
        """Calibrated logits scale * alpha_b^T P_{:i} [B, N]; inactive handles -inf."""
        s = self.scale * (alpha[:, P_idx] * P_val[None]).sum(dim=-1)
        if active_mask is not None:
            s = s.masked_fill(~active_mask[None, :], -math.inf)
        return s

    @torch.no_grad()
    def route(self, q: Any, artifact: "WorldStateArtifact") -> WitnessAssignment:
        like = self.seeds
        G = torch.from_numpy(artifact.G.astype(np.float32)).to(like)
        alpha, null = self(torch.as_tensor(np.asarray(q)).to(like), G)
        s = self.handle_logits(
            alpha, torch.from_numpy(artifact.P_idx.astype(np.int64)),
            torch.from_numpy(artifact.P_val.astype(np.float32)).to(like), torch.from_numpy(artifact.active_mask),
        )
        return assign_witnesses(s.cpu().numpy(), null.cpu().numpy(), artifact.unit_ids)


def hungarian_set_loss(scores: Tensor, null_scores: Tensor, gold_groups: Sequence[Sequence[int]]) -> Tensor:
    """Set loss: detached Hungarian match of witnesses to disjoint gold groups (one handle each) or nulls.

    Each witness's log-softmax runs over ALL handles (inactive = -inf) plus its own private
    null, so every active gold handle is always in the denominator. With M <= B groups the
    match is over a square [B, M + (B - M)] cost: every gold group is matched to a distinct
    witness (so no group can be skipped because nulls outscore it), and only the B - M
    surplus witnesses target their own private null. A matched witness targets its group's
    best handle (lowest handle id on tie). Each row's log-softmax normalizer is a constant
    within that row and a square assignment uses every row once, so matching on the raw
    [B, M] group scores + [B] nulls is exact; only those are copied to the CPU, never [B, N].
    Returns the mean over witnesses.
    """
    B, N = scores.shape
    groups = [sorted({int(i) for i in g}) for g in gold_groups]
    if len(groups) > B:
        raise ValueError(f"{len(groups)} gold groups exceed {B} witnesses")
    flat = [i for g in groups for i in g]
    if any(not g for g in groups) or len(flat) != len(set(flat)):
        raise ValueError("gold groups must be nonempty and disjoint")
    if flat and (min(flat) < 0 or max(flat) >= N or not bool(torch.isfinite(scores[:, flat]).all())):
        raise ValueError("gold handles must be active handle rows")
    logp = torch.log_softmax(torch.cat([scores, null_scores[:, None]], dim=1), dim=1)
    M = len(groups)
    with torch.no_grad():
        rep_s, best = scores.new_empty(B, M), torch.empty(B, M, dtype=torch.long, device=scores.device)
        for j, g in enumerate(groups):  # groups are sorted: argmax's first max = lowest handle id
            gi = torch.as_tensor(g, dtype=torch.long, device=scores.device)
            vals, arg = scores[:, gi].max(dim=1)
            rep_s[:, j], best[:, j] = vals, gi[arg]
        rep_np = rep_s.cpu().numpy().astype(np.float64)  # [B, M]
        null_np = null_scores.detach().cpu().numpy().astype(np.float64)  # [B]
        best_np = best.cpu().numpy()
    cost = np.empty((B, B))
    cost[:, :M] = rep_np
    cost[:, M:] = null_np[:, None]  # B - M surplus columns; any witness there takes its OWN null
    r, c = linear_sum_assignment(cost, maximize=True)
    target = np.full(B, N, dtype=np.int64)
    hit = c < M
    target[r[hit]] = best_np[r[hit], c[hit]]
    return -logp[torch.arange(B), torch.from_numpy(target).to(logp.device)].mean()


def grouped_step_gradients(
    compiler: WorldStateCompiler,
    router: SetWitnessRouter,
    D: Any,
    questions: Sequence[tuple[Tensor, Sequence[Sequence[int]]]],
    *,
    chunk_size: int = 4096,
    active_mask: Tensor | None = None,
    checkpoint_chunks: bool = False,
) -> list[float]:
    """Compile (G, P) once, run Q questions with fresh witnesses, accumulate grads into both modules.

    Each question backpropagates only into the router and the cotangents of detached (G, P_val)
    leaves; one final backward pushes the accumulated cotangents through the compiler graph.
    Equivalent to backward() on the summed loss. Grads accumulate (caller zeroes them).
    """
    G, P_idx, P_val = compiler.compile(D, chunk_size, checkpoint_chunks=checkpoint_chunks)
    G_leaf = G.detach().requires_grad_(True)
    Pv_leaf = P_val.detach().requires_grad_(True)
    losses: list[float] = []
    for q, groups in questions:
        alpha, null = router(q, G_leaf)
        loss = hungarian_set_loss(router.handle_logits(alpha, P_idx, Pv_leaf, active_mask), null, groups)
        loss.backward()
        losses.append(float(loss.detach()))
    cot = [torch.zeros_like(t) if t.grad is None else t.grad for t in (G_leaf, Pv_leaf)]
    torch.autograd.backward([G, P_val], cot)
    return losses


def _readonly_tensor(a: np.ndarray) -> Tensor:
    """Zero-copy tensor view of a read-only array for no-grad scoring (never written through)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        return torch.from_numpy(a)


class LatentWitnessRouter(nn.Module):
    """q [d] (+ G [K, d] when use_G) -> B unit witness queries W [B, d] in D's embedding space + null logits [B].

    Same interacting-witness trunk as SetWitnessRouter; instead of slot mixtures over P, each
    witness is a residual query W_b = normalize(q/|q| + res_scale * w_proj(h_b)) scored against
    the unit-normalized detail vectors of a BoundLatentBank, so handles that share identical
    (P_idx, P_val) rows stay separable. use_G=False is a literal ablation: no G cross-attention
    modules exist and G is never read, even when passed.
    """

    def __init__(
        self, dim: int = 512, n_witness: int = 10, n_heads: int = 8, use_G: bool = True,
        init_scale: float = 10.0, init_res_scale: float = 0.1,
    ) -> None:
        super().__init__()
        if not init_scale > 1.0:
            raise ValueError("init_scale must exceed 1")
        if not (math.isfinite(init_res_scale) and init_res_scale != 0.0):
            raise ValueError("init_res_scale must be finite and nonzero")
        self.dim, self.n_witness, self.n_heads, self.use_G = dim, n_witness, n_heads, use_G
        self.seeds = nn.Parameter(torch.randn(n_witness, dim) * 0.02)
        self.ln_q, self.ln_s, self.ln_f, self.ln_o = (nn.LayerNorm(dim) for _ in range(4))
        self.q_in = nn.Linear(dim, dim)
        if use_G:
            self.ln_g, self.ln_c, self.cross = nn.LayerNorm(dim), nn.LayerNorm(dim), _MHA(dim, n_heads)
        else:
            self.ln_g = None
            self.ln_c = None
            self.cross = None
        self.self_attn = _MHA(dim, n_heads)
        self.ffn = _ffn(dim)
        self.null_head = nn.Linear(dim, 1)
        self.w_proj = nn.Linear(dim, dim)
        self.res_scale = nn.Parameter(torch.tensor(float(init_res_scale)))
        self.log_scale = nn.Parameter(torch.tensor(math.log(math.expm1(init_scale - 1.0))))

    @property
    def config(self) -> dict[str, Any]:
        return {"dim": self.dim, "n_witness": self.n_witness, "n_heads": self.n_heads, "use_G": self.use_G}

    def extra_repr(self) -> str:
        return ", ".join(f"{k}={v!r}" for k, v in self.config.items())

    @property
    def scale(self) -> Tensor:
        return F.softplus(self.log_scale) + 1.0

    def forward(self, q: Tensor, G: Tensor | None = None) -> tuple[Tensor, Tensor]:
        h = self.seeds + self.q_in(self.ln_q(q))[None, :]
        if self.use_G:
            if G is None:
                raise ValueError("use_G=True router needs G")
            Gn = self.ln_g(G)
            h = h + self.cross(self.ln_c(h), Gn)
        y = self.ln_s(h)
        h = h + self.self_attn(y, y)
        h = h + self.ffn(self.ln_f(h))
        h = self.ln_o(h)
        q_unit = F.normalize(q, dim=-1, eps=1e-8)
        W = F.normalize(q_unit[None, :] + self.res_scale * self.w_proj(h), dim=-1, eps=1e-8)
        return W, self.null_head(h)[:, 0]

    def handle_logits(self, W: Tensor, D_norm: Tensor, active_mask: Tensor | None = None) -> Tensor:
        """Calibrated cosine logits scale * W_b . D_norm_i [B, N]; inactive handles -inf."""
        s = self.scale * (W @ D_norm.T)
        if active_mask is not None:
            s = s.masked_fill(~active_mask[None, :], -math.inf)
        return s

    @torch.no_grad()
    def route(
        self, q: Any, artifact: "WorldStateArtifact", bank: "BoundLatentBank", *, snapshot: Any = None,
    ) -> WitnessAssignment:
        """Fail-closed route: the bank is validated before scoring and again after assignment."""
        bank.validate(artifact, snapshot=snapshot)
        like = self.seeds
        q_t = torch.as_tensor(np.asarray(q, dtype=np.float32)).to(like)
        G_t = torch.from_numpy(artifact.G.astype(np.float32)).to(like) if self.use_G else None
        W, null = self(q_t, G_t)
        s = self.handle_logits(W, _readonly_tensor(bank.D_norm).to(like),
                               torch.from_numpy(artifact.active_mask).to(device=like.device))
        out = assign_witnesses(s.cpu().numpy(), null.cpu().numpy(), bank.unit_ids)
        bank.validate(artifact, snapshot=snapshot)
        return out


def grouped_latent_d_gradients(
    compiler: WorldStateCompiler | None,
    router: LatentWitnessRouter,
    D: Any,
    questions: Sequence[tuple[Tensor, Sequence[Sequence[int]]]],
    *,
    chunk_size: int = 4096,
    active_mask: Tensor | None = None,
    checkpoint_chunks: bool = False,
    detach_null: bool = False,
) -> list[float]:
    """Grouped Q-question set-loss gradients for LatentWitnessRouter over fixed (detached) D_norm.

    use_G: compile G once, accumulate each question's cotangent on a detached G leaf, then push
    it through the compiler graph in one backward (== backward of the summed loss). Without G
    the compiler is never touched. Grads accumulate (caller zeroes them).
    """
    if not questions:
        return []
    like = router.seeds
    D_det = (D.detach() if torch.is_tensor(D) else torch.as_tensor(np.asarray(D))).to(device=like.device, dtype=like.dtype)
    D_norm = F.normalize(D_det, dim=-1, eps=1e-8)
    losses: list[float] = []
    if router.use_G:
        if compiler is None:
            raise ValueError("use_G=True router needs a compiler")
        G, _, _ = compiler.compile(D, chunk_size, checkpoint_chunks=checkpoint_chunks)
        G_leaf = G.detach().requires_grad_(True)
    else:
        G, G_leaf = None, None
    for q, groups in questions:
        W, null = router(q, G_leaf)
        null_in = null.detach() if detach_null else null
        loss = hungarian_set_loss(router.handle_logits(W, D_norm, active_mask), null_in, groups)
        loss.backward()
        losses.append(float(loss.detach()))
    if G is not None and G.requires_grad:  # a frozen compiler (and detached D) has nothing to push into
        torch.autograd.backward([G], [torch.zeros_like(G_leaf) if G_leaf.grad is None else G_leaf.grad])
    return losses


# ----------------------------------------------------------------------
# NumPy / SciPy CPU inference mirror
# ----------------------------------------------------------------------


def _ln(x: np.ndarray, w: dict[str, np.ndarray], p: str) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + np.float32(1e-5)) * w[f"{p}.weight"] + w[f"{p}.bias"]


def _lin(x: np.ndarray, w: dict[str, np.ndarray], p: str) -> np.ndarray:
    return x @ w[f"{p}.weight"].T + w[f"{p}.bias"]


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _mha(x: np.ndarray, ctx: np.ndarray, w: dict[str, np.ndarray], p: str, h: int) -> np.ndarray:
    dh = x.shape[-1] // h
    q = _lin(x, w, f"{p}.q").reshape(-1, h, dh).transpose(1, 0, 2)
    k = _lin(ctx, w, f"{p}.k").reshape(-1, h, dh).transpose(1, 0, 2)
    v = _lin(ctx, w, f"{p}.v").reshape(-1, h, dh).transpose(1, 0, 2)
    att = _softmax(q @ k.transpose(0, 2, 1) / np.float32(math.sqrt(dh)))
    return _lin((att @ v).transpose(1, 0, 2).reshape(x.shape[0], -1), w, f"{p}.o")


def _np_witness_trunk(w: dict[str, np.ndarray], q: np.ndarray, Gn: np.ndarray | None, nh: int) -> np.ndarray:
    """Interacting witness states h [B, d] (post ln_o); G cross-attention only when Gn is given."""
    h = w["seeds"] + _lin(_ln(np.asarray(q, dtype=np.float32), w, "ln_q"), w, "q_in")[None, :]
    if Gn is not None:
        h = h + _mha(_ln(h, w, "ln_c"), Gn, w, "cross", nh)
    y = _ln(h, w, "ln_s")
    h = h + _mha(y, y, w, "self_attn", nh)
    f = _lin(_ln(h, w, "ln_f"), w, "ffn.0")
    h = h + _lin(np.float32(0.5) * f * (1 + erf(f / np.float32(math.sqrt(2)))).astype(np.float32), w, "ffn.2")
    return _ln(h, w, "ln_o")


@dataclass
class NumpyWitnessRouter:
    """Pure NumPy/SciPy float32 mirror of SetWitnessRouter.eval()."""

    w: dict[str, np.ndarray]
    dim: int
    n_witness: int
    n_heads: int
    single_mixture: bool
    scale: float

    def forward(self, q: np.ndarray, G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = self.w
        Gn = _ln(np.asarray(G, dtype=np.float32), w, "ln_g")
        h = _np_witness_trunk(w, q, Gn, self.n_heads)
        alpha = _softmax(_lin(h, w, "a_proj") @ Gn.T / np.float32(math.sqrt(self.dim)))
        if self.single_mixture:
            alpha = np.broadcast_to(alpha.mean(axis=0, keepdims=True), alpha.shape)
        return alpha, _lin(h, w, "null_head")[:, 0]

    def handle_logits(self, alpha: np.ndarray, artifact: "WorldStateArtifact") -> np.ndarray:
        s = (artifact.posting_matrix() @ np.ascontiguousarray(alpha.T, dtype=np.float32)).T * np.float32(self.scale)
        s[:, ~artifact.active_mask] = -np.inf
        return s

    def route(self, q: np.ndarray, artifact: "WorldStateArtifact") -> WitnessAssignment:
        alpha, null = self.forward(q, artifact.G.astype(np.float32))
        return assign_witnesses(self.handle_logits(alpha, artifact), null, artifact.unit_ids)


def export_numpy_router(router: SetWitnessRouter) -> NumpyWitnessRouter:
    w = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in router.state_dict().items()}
    return NumpyWitnessRouter(
        w=w, dim=router.dim, n_witness=router.n_witness, n_heads=router.n_heads,
        single_mixture=router.single_mixture, scale=float(router.scale.detach()),
    )


@dataclass
class NumpyLatentWitnessRouter:
    """Pure NumPy/SciPy float32 mirror of LatentWitnessRouter.eval() (use_G=True and use_G=False)."""

    w: dict[str, np.ndarray]
    dim: int
    n_witness: int
    n_heads: int
    use_G: bool
    scale: float
    res_scale: float

    def forward(self, q: np.ndarray, G: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        w = self.w
        if self.use_G and G is None:
            raise ValueError("use_G=True router needs G")
        Gn = _ln(np.asarray(G, dtype=np.float32), w, "ln_g") if self.use_G else None
        h = _np_witness_trunk(w, q, Gn, self.n_heads)
        q32 = np.asarray(q, dtype=np.float32)
        q_unit = q32 / np.maximum(np.linalg.norm(q32), np.float32(1e-8))
        W = q_unit[None, :] + np.float32(self.res_scale) * _lin(h, w, "w_proj")
        W = W / np.maximum(np.linalg.norm(W, axis=-1, keepdims=True), np.float32(1e-8))
        return W.astype(np.float32), _lin(h, w, "null_head")[:, 0]

    def handle_logits(
        self, W: np.ndarray, bank: "BoundLatentBank", active_mask: np.ndarray | None = None
    ) -> np.ndarray:
        s = (np.ascontiguousarray(W, dtype=np.float32) @ bank.D_norm.T) * np.float32(self.scale)
        if active_mask is not None:
            s[:, ~active_mask] = -np.inf
        return s

    def route(
        self, q: np.ndarray, artifact: "WorldStateArtifact", bank: "BoundLatentBank", *, snapshot: Any = None,
    ) -> WitnessAssignment:
        """Fail-closed route: the bank is validated before scoring and again after assignment."""
        bank.validate(artifact, snapshot=snapshot)
        W, null = self.forward(q, artifact.G.astype(np.float32) if self.use_G else None)
        out = assign_witnesses(self.handle_logits(W, bank, artifact.active_mask), null, bank.unit_ids)
        bank.validate(artifact, snapshot=snapshot)
        return out


def export_numpy_latent_router(router: LatentWitnessRouter) -> NumpyLatentWitnessRouter:
    w = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in router.state_dict().items()}
    return NumpyLatentWitnessRouter(
        w=w, dim=router.dim, n_witness=router.n_witness, n_heads=router.n_heads, use_G=router.use_G,
        scale=float(router.scale.detach()), res_scale=float(router.res_scale.detach()),
    )


# ----------------------------------------------------------------------
# Derived artifact custody
# ----------------------------------------------------------------------

_ARRAYS: dict[str, tuple[type, int]] = {
    "G": (np.float16, 2), "P_idx": (np.uint16, 2), "P_val": (np.float16, 2),
    "unit_ids": (np.int64, 1), "active_mask": (np.bool_, 1),
}
_BINDING_KEYS = ("epoch_id", "data_version", "snapshot_sha256", "snapshot_input_sha256", "encoder_id")
_REPLACE_ATTEMPTS = 12  # capped exponential backoff: ~2.5 s worst case before giving up


def snapshot_input_digest(snap: Any, block_rows: int = 4096) -> str:
    """SHA-256 of snapshot_content_digest(snap) + the float32 embedding rows of its active units.

    The pointer digest alone does not cover the vectors the compiler reads, so an embedding
    change with unchanged pointers must still invalidate a bound world-state.
    """
    from atlas.mcp_orient import snapshot_content_digest

    ids = np.fromiter(sorted(int(u) for u in snap.active_ids), np.int64)
    X = snap._raw_x
    h = hashlib.sha256(f"{FORMAT}:snapshot-input\n{snapshot_content_digest(snap)}\n".encode("utf-8"))
    h.update(f"rows={ids.size}:dim={X.shape[1]}:<f4\n".encode("utf-8"))
    for s in range(0, ids.size, block_rows):
        h.update(np.ascontiguousarray(X[ids[s : s + block_rows]], dtype=np.float32).tobytes())
    return h.hexdigest()


def _snapshot_input_digest_from_rows(
    snapshot_sha256: str, raw_rows: np.ndarray, dim: int, block_rows: int = 4096,
) -> str:
    """snapshot_input_digest over already-extracted rows (sorted active-id order); 0 rows is valid."""
    n = int(raw_rows.shape[0])
    h = hashlib.sha256(f"{FORMAT}:snapshot-input\n{snapshot_sha256}\n".encode("utf-8"))
    h.update(f"rows={n}:dim={int(dim)}:<f4\n".encode("utf-8"))
    for s in range(0, n, block_rows):
        h.update(np.ascontiguousarray(raw_rows[s : s + block_rows], dtype=np.float32).tobytes())
    return h.hexdigest()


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


def _to_numpy(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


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
        """Bind compiled (G, P) whose rows are `unit_ids` (must equal the snapshot's active set)."""
        ids = np.asarray(unit_ids, dtype=np.int64)
        if not np.array_equal(np.sort(ids), np.sort(np.fromiter((int(u) for u in snap.active_ids), np.int64))):
            raise StaleWorldStateError("world-state rows must be exactly the snapshot's active units")
        G, P_idx, P_val = (_to_numpy(t) for t in compiled)
        if not P_idx.shape[0] == P_val.shape[0] == ids.size:
            raise ValueError(f"compiled rows ({P_idx.shape[0]}, {P_val.shape[0]}) != unit_ids ({ids.size})")
        order = np.argsort(ids, kind="stable")
        meta = {
            "format": FORMAT, **_snapshot_binding(snap),
            "compiler_digest": compiler if isinstance(compiler, str) else module_digest(compiler),
        }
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

    def validate_against_snapshot(self, snap: Any) -> dict[str, Any]:
        """Fail closed unless bound to exactly this snapshot generation, untombstoned, rows == active set.

        Returns the snapshot binding it verified (so callers need not re-hash the snapshot).
        """
        problems: list[str] = []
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
            raw = np.ascontiguousarray(snap._raw_x[ids_copy], dtype=np.float32)
        else:
            raw = np.zeros((0, d), dtype=np.float32)
        # The rows actually extracted must hash to the bound input digest: a transient swap of
        # _raw_x restored before the re-check below (ABA) would otherwise slip through.
        if (_snapshot_input_digest_from_rows(before_binding["snapshot_sha256"], raw, d)
                != before_binding["snapshot_input_sha256"]):
            raise StaleWorldStateError("extracted detail rows do not match bound snapshot_input_sha256")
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

    def content_sha256(self) -> str:
        h = hashlib.sha256(json.dumps(self.meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        for name in _ARRAYS:
            a = np.ascontiguousarray(getattr(self, name))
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
    only with verify_bytes=True / verify_integrity().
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
