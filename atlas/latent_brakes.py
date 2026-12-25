"""Standalone brakes for latent memory reads: attention-mass capture, additive slot masks and a support gate."""
from __future__ import annotations

import math
import operator
from collections.abc import Collection, Hashable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from numbers import Complex, Rational, Real

import torch
from torch import Tensor


_MASK_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)  # SDPA reads bool True as "attend"


def _finite(*tensors: Tensor) -> bool:
    return all(bool(torch.isfinite(t).all()) for t in tensors)


def _slot_index(slots: Sequence[int] | None, num_slots: int, device: torch.device | str) -> Tensor:
    """Sorted unique slot indices (possibly none) as a long tensor; booleans and out-of-range slots are rejected."""
    raw = [] if slots is None else list(slots)
    index = sorted({operator.index(s) for s in raw})
    if any(isinstance(s, bool) for s in raw) or (index and not 0 <= index[0] <= index[-1] < num_slots):
        raise ValueError(f"slots must be integers in [0, {num_slots}), got {raw}")
    return torch.tensor(index, dtype=torch.long, device=device)


def mean_head_memory_mass(mass: Tensor, head_weights: Tensor | None = None) -> Tensor:
    """Mean over query heads of [B, H, M] mass -> [B, M] ([M] when B == 1). `head_weights` [H] scale heads before the
    plain mean and are not renormalized: normalize only after aggregating across layers."""
    if mass.dim() != 3:
        raise ValueError(f"mass must be [B, H, M], got {tuple(mass.shape)}")
    if head_weights is not None:
        w = head_weights.detach().to(device=mass.device, dtype=torch.float32)
        if w.shape != mass.shape[1:2] or not _finite(w) or bool((w < 0).any()):
            raise ValueError(f"head_weights must be {mass.shape[1]} finite nonnegative values")
        mass = mass * w.view(1, -1, 1)
    mean = mass.mean(dim=1)
    return mean.squeeze(0) if mean.shape[0] == 1 else mean


def last_query_memory_mass(q: Tensor, k_cat: Tensor, scaling: float, mem_len: int, attn_mask: Tensor | None = None,
                           head_weights: Tensor | None = None) -> Tensor:
    """Last query row's softmax mass on the first `mem_len` keys, head-averaged -> detached FP32 [M] | [B, M].

    q [B, H, T, D] and k_cat [B, H_kv, S, D] are the exact attention inputs; head h reads key group h // (H / H_kv).
    The grouped FP32 matmul runs outside autocast and never replicates keys. `attn_mask` broadcasts to [B, H, T, S]:
    additive, or boolean with True meaning attend. A query row with every key masked has zero mass, as in SDPA."""
    (B, H, T, D), (H_kv, S) = q.shape, k_cat.shape[1:3]
    if H % H_kv or not 1 <= mem_len <= S:
        raise ValueError(f"need H_kv | H and 1 <= mem_len <= S, got H={H}, H_kv={H_kv}, mem_len={mem_len}, S={S}")
    if attn_mask is not None and attn_mask.dtype != torch.bool and not attn_mask.is_floating_point():
        raise ValueError(f"attn_mask must be boolean or floating, got {attn_mask.dtype}")
    with torch.no_grad(), torch.amp.autocast(device_type=q.device.type, enabled=False):
        q_last = q[:, :, -1, :].float().reshape(B, H_kv, H // H_kv, D)
        logits = torch.matmul(q_last, k_cat.float().transpose(-2, -1)).reshape(B, H, 1, S) * float(scaling)
        dead = torch.zeros((), dtype=torch.bool, device=logits.device)
        if attn_mask is not None:
            row = attn_mask.broadcast_to(B, H, T, S)[:, :, -1:, :]
            row = torch.zeros_like(logits).masked_fill(~row, -math.inf) if row.dtype == torch.bool else row.float()
            logits, dead = logits + row, row.isneginf().all(dim=-1, keepdim=True)  # from the mask: NaN inputs surface
        probs = torch.softmax(logits.masked_fill(dead, 0.0), dim=-1).masked_fill(dead, 0.0)
        return mean_head_memory_mass(probs[:, :, -1, :mem_len], head_weights)


def compute_refractory_bias(masses: Sequence[Tensor], gamma: float, *, protected_slots: Sequence[int] | None = None,
                            tombstoned_slots: Sequence[int] | None = None) -> Tensor:
    """-gamma * peak-normalized mean mass -> FP32 bias [M] | [B, M]; the most-attended slot gets -gamma.
    Protected (+0.0) and tombstoned (-inf) slots never set the peak; a slot in both is tombstoned."""
    if isinstance(gamma, bool) or not isinstance(gamma, Real):
        raise TypeError(f"gamma must be a real number, got {type(gamma).__name__}")
    g, ms = float(gamma), list(masses)
    if not 0.0 <= g <= torch.finfo(torch.float32).max:  # also rejects NaN
        raise ValueError(f"gamma must be finite in FP32 and >= 0, got {g}")
    if not ms or not all(torch.is_tensor(m) and m.is_floating_point() and m.shape == ms[0].shape for m in ms) \
            or ms[0].dim() not in (1, 2) or ms[0].numel() == 0:
        raise ValueError("masses must be a non-empty sequence of equal-shape, non-empty floating [M] or [B, M] tensors")
    shape, dev = ms[0].shape, ms[0].device
    prot, tomb = (_slot_index(s, shape[-1], dev) for s in (protected_slots, tombstoned_slots))
    stack = torch.stack([m.detach().to(dev) for m in ms])
    mean = stack.to(torch.promote_types(stack.dtype, torch.float32)).mean(0)  # FP64 masses keep their range
    if not _finite(mean) or bool((stack < 0).any()):
        raise ValueError("masses must be finite and nonnegative")
    mean = mean.index_fill(-1, prot, 0.0).index_fill(-1, tomb, 0.0)
    peak = mean.max(dim=-1, keepdim=True).values
    norm = mean / torch.where(peak > 0, peak, torch.ones_like(peak))  # a zero peak means an all-zero row
    bias = (torch.zeros_like(norm) if g == 0.0 else -g * norm).float()
    return bias.index_fill(-1, prot, 0.0).index_fill(-1, tomb, -math.inf)  # tombstones last: they always win


def compose_memory_slot_mask(num_slots: int, *, refractory_bias: Tensor | None = None,
                             tombstoned_slots: Sequence[int] | None = None,
                             protected_slots: Sequence[int] | None = None, device: torch.device | str | None = None,
                             dtype: torch.dtype = torch.float32) -> Tensor | None:
    """One additive [M] | [B, M] mask: -inf on tombstones, +0.0 on protected slots, `refractory_bias` elsewhere.
    A -inf already in `refractory_bias` is a tombstone too. Returns None (mask-free fast path) if nothing is masked."""
    if dtype not in _MASK_DTYPES:
        raise ValueError(f"dtype must be one of {_MASK_DTYPES}, got {dtype}")
    if operator.index(num_slots) < 1:
        raise ValueError(f"num_slots must be >= 1, got {num_slots}")
    rb = torch.zeros(num_slots, device=device) if refractory_bias is None else refractory_bias.detach()
    if not rb.is_floating_point() or rb.dim() not in (1, 2) or rb.shape[-1] != num_slots or rb.shape[0] < 1:
        raise ValueError(f"refractory_bias must be floating [M] or [B, M] with M = {num_slots}")
    mask = rb.to(device=device, dtype=dtype)
    if bool((rb.isnan() | rb.isposinf()).any()) or not torch.equal(mask.isinf(), rb.isinf().to(mask.device)):
        raise ValueError("refractory_bias must be -inf or finite, and stay finite in the mask dtype")
    prot, tomb = (_slot_index(s, num_slots, mask.device) for s in (protected_slots, tombstoned_slots))
    hard = mask.isneginf().index_fill(-1, tomb, True)
    mask = mask.index_fill(-1, prot, 0.0).masked_fill(hard, -math.inf)
    return mask if bool(mask.any()) else None


class AttentionMassCapture:
    """One request's one-shot staging buffer for layer masses. Layer hooks call `AttentionMassCapture.record(mass)`, a
    no-op without an active capture. `target` receives the masses only when the scope exits cleanly after `commit()`:
    a missing `commit()`, or an exception even after it, publishes nothing."""
    _active: ContextVar[AttentionMassCapture | None] = ContextVar("attention_mass_capture", default=None)

    def __init__(self) -> None:
        self._staged, self._committed = [], []  # `_staged` is None once committed, aborted or closed

    @classmethod
    @contextmanager
    def capture(cls, target: list[Tensor]) -> Iterator[AttentionMassCapture]:
        cap = cls()
        token = cls._active.set(cap)
        try:
            yield cap
        finally:
            cls._active.reset(token)
            cap._staged = None
        target.extend(cap._committed)  # not reached when the scope raised

    @classmethod
    def record(cls, mass: Tensor) -> None:
        if (cap := cls._active.get()) is not None:
            cap.append(mass)

    def append(self, mass: Tensor) -> None:
        self._open().append(mass.detach().clone())

    def commit(self) -> None:
        self._committed, self._staged = self._open(), None

    def abort(self) -> None:
        self._committed, self._staged = [], None

    def _open(self) -> list[Tensor]:
        if self._staged is None:
            raise RuntimeError("this capture was already committed or aborted")
        return self._staged


def enclose_affine_box(weight: Tensor, bias: Tensor, lo: Tensor, hi: Tensor, *,
                       eps: float = 0.0) -> tuple[Tensor, Tensor]:
    """Componentwise bounds on `weight @ h + bias` over lo <= h <= hi ([in] or [..., in]), widened by `eps`.
    Sound in exact arithmetic; in floating point, `eps` must cover the caller's rounding error."""
    if not all(t.is_floating_point() for t in (weight, bias, lo, hi)) or weight.dim() != 2 \
            or bias.shape != weight.shape[:1] or lo.shape != hi.shape or lo.shape[-1:] != weight.shape[1:]:
        raise ValueError("need floating (integers wrap) weight [out, in], bias [out], equal-shape lo, hi [..., in]")
    if not 0.0 <= eps < math.inf or not _finite(weight, bias, lo, hi) or bool((lo > hi).any()):
        raise ValueError("need finite inputs, lo <= hi and finite eps >= 0")
    pos, neg = weight.clamp_min(0).T, weight.clamp_max(0).T
    lower, upper = lo @ pos + hi @ neg + bias - eps, hi @ pos + lo @ neg + bias + eps
    if not _finite(lower, upper):
        raise ValueError("affine bounds overflowed")
    return lower, upper


class SupportGateState(str, Enum):
    ANSWER_LATENT = "ANSWER_LATENT"
    VERIFY_CONFLICT = "VERIFY_CONFLICT"
    EXIT_TO_RAW_POINTERS = "EXIT_TO_RAW_POINTERS"
    REFUSE_UNRESOLVED = "REFUSE_UNRESOLVED"


@dataclass(frozen=True)
class SupportGateDecision:
    """`candidates` holds the answer or the conflicting labels, and is empty for an exit or a refusal."""
    state: SupportGateState
    candidates: tuple[Hashable, ...] = ()
    pointers: tuple[Hashable, ...] = ()


def _is_nonfinite_candidate(c: Hashable) -> bool:
    """Whether a label is a NaN or infinite number of any scalar type; a tensor must hold exactly one finite value."""
    if isinstance(c, Tensor):
        return c.numel() != 1 or not _finite(c)
    if isinstance(c, Decimal):
        return not c.is_finite()
    if isinstance(c, Rational):  # bool, int, Fraction: always finite, and a huge one would overflow float()
        return False
    if isinstance(c, Real):  # float and every NumPy floating scalar
        return not math.isfinite(float(c))
    return isinstance(c, Complex) and not (math.isfinite(float(c.real)) and math.isfinite(float(c.imag)))


def decide_support_gate(lower_candidates: Collection[Hashable], upper_candidates: Collection[Hashable], *,
                        margin: float, min_margin: float, cover_complete: bool, tombstones: Collection[Hashable],
                        quarantined: Collection[Hashable],
                        verified_pointers: Sequence[Hashable] = ()) -> SupportGateDecision:
    """Decide from witnessed outcomes L (`lower`), possible outcomes U (`upper`) and active custody flags.
    First match wins: (1) tombstone or quarantine -> exit or refuse; (2) |L| >= 2 -> conflict, even on an incomplete
    cover; (3) complete cover, L == U, |L| == 1, finite margin >= min_margin, no non-finite label -> answer; (4) exit
    or refuse. Exits need verified pointers, deduplicated in caller order; the caller vouches each is admissible."""
    if any(isinstance(c, (str, bytes)) for c in (lower_candidates, upper_candidates, verified_pointers)):
        raise TypeError("candidates and pointers must be collections, not a bare string")
    if not 0.0 <= min_margin < math.inf:
        raise ValueError(f"min_margin must be finite and >= 0, got {min_margin}")
    low, high, ptrs = frozenset(lower_candidates), frozenset(upper_candidates), tuple(dict.fromkeys(verified_pointers))
    if len(tombstones) == 0 and len(quarantined) == 0:
        if len(low) >= 2:
            return SupportGateDecision(SupportGateState.VERIFY_CONFLICT, tuple(sorted(low, key=repr)), ptrs)
        if cover_complete is True and low == high and len(low) == 1 and margin >= min_margin \
                and math.isfinite(margin) and not any(map(_is_nonfinite_candidate, low)):
            return SupportGateDecision(SupportGateState.ANSWER_LATENT, tuple(low), ptrs)
    return SupportGateDecision(SupportGateState.EXIT_TO_RAW_POINTERS if ptrs else SupportGateState.REFUSE_UNRESOLVED,
                               pointers=ptrs)
