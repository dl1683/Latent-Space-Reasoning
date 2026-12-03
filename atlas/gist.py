"""Fractal nested-slot gist memory on one frozen Qwen3 (encoder = base + LoRA, reader = base).

One model in VRAM plays both roles:
  - Encoder (LoRA ON): a unit's token embeddings followed by `n_slots` learned `<MEM>` query
    embeddings run through the model once; the final hidden states at the `<MEM>` positions go
    through a zero-init low-rank residual projector whose output is RMS-matched to
    `embed_tokens`, so gists live on the reader's input manifold from step 0.
  - Reader (LoRA OFF): `<|im_start|>user\\n` sink + every unit's first `prefix_k` slots, each
    followed by one learned `[UNIT_SEP]` embedding, + query suffix as `inputs_embeds`; all units
    attend jointly across every layer at ~15x fewer positions than raw text (m=16 + 1 separator
    for ~256-token units). No gists -> no separator.
  - Opt-in pointer head (`enable_pointer_head=True`; default off leaves geometry/adapters
    unchanged): `score_frontier_units` reranks a frontier of units in ONE non-autoregressive
    trunk forward by scoring each `[UNIT_SEP]` hidden state against the query's last position,
    trained with `frontier_pointer_loss` (per-fact-group coverage + BCE + sufficiency).
Slots are nested ("fractal"/Matryoshka): training samples a random prefix length, so the first k
slots of a 64-slot gist are themselves a usable k-slot gist.
Recursive rollups (`encode_rollup`, `build_gist_tree`) feed children's prefix slots back through
the same encoder in place of token embeddings (zero new parameters), so each tree level costs a
bounded `fanout * prefix_k + n_slots` positions per call.

Invariants: LoRA OFF leaves every base Linear bit-identical (`LoRALinear` returns `base(x)`
untouched), so `memory_off` (no gists) reproduces raw base logits exactly. Gradient
checkpointing replays each layer under the LoRA state and SDPA lock captured at forward time.
On CUDA every prefill/decode runs under fused SDPA backends only (cuDNN/Flash/MemEff; no math
fallback -> fail-closed); CPU uses stock SDPA.

Persistence (no pickle): adapters and gist banks are safetensors files bound to a
`model_fingerprint`, with geometry + content sha256 verified on load (fail-closed).
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Iterator, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from atlas.kv_reader import CHAT_SINK_PREFIX, BankIntegrityError, ModelFingerprintMismatch

GIST_CODEC = "gist-v1"
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
IM_END = "<|im_end|>"
_SCALE_FLOOR = 2.0**-14  # smallest normal fp16; keeps per-slot INT8 scales finite and nonzero


class GeometryMismatch(BankIntegrityError):
    """Adapter / bank geometry (hidden size, slots, rank, targets, tensor shapes) does not match."""


# --------------------------------------------------------------------------- kernels + LoRA


@contextlib.contextmanager
def fused_sdpa(device: torch.device | str) -> Iterator[None]:
    """CUDA: restrict SDPA to fused cuDNN/Flash/MemEff kernels (raises if none applies). CPU: stock."""
    if torch.device(device).type != "cuda":
        yield
        return
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        yield


def probe_fused_sdpa(device: torch.device | str, *, n_q: int = 32, n_kv: int = 8, head_dim: int = 128,
                     dtype: torch.dtype = torch.bfloat16) -> dict[str, Any]:
    """Preflight: run the encoder / reader / raw-prefix backward and T_q=1 decode SDPA shapes under
    `fused_sdpa` (GQA) and check finiteness. Any check that raises (no fused kernel) or goes
    non-finite sets ok=False. CPU: skipped."""
    dev = torch.device(device)
    if dev.type != "cuda":
        return {"device": "cpu", "skipped": True, "ok": True}
    # (name, batch, T_q, T_kv, is_causal, backward, q_heads, kv_heads, hd)
    shapes = (
        ("encoder_bwd", 8, 320, 320, True, True, n_q, n_kv, head_dim),
        ("reader_bwd", 1, 600, 600, True, True, n_q, n_kv, head_dim),
        ("raw_prefix_bwd", 1, 2048, 2048, True, True, n_q, n_kv, head_dim),
        ("decode_tq1", 1, 1, 600, False, False, n_q, n_kv, head_dim),
        ("hop2_kv_masked_189_bwd", 1, 4, 189, False, True, n_q, n_q, head_dim),
        ("hop2_kv_masked_304_bwd", 1, 4, 304, False, True, n_q, n_q, head_dim),
        ("pointer_bidir_bwd", 1, 36, 36, False, True, 4, 4, 64),
    )
    g = torch.Generator(device=dev).manual_seed(0)
    checks: dict[str, Any] = {}
    for name, b, tq, tk, causal, bwd, hq, hkv, hd in shapes:
        try:
            mask = None
            if name.startswith("hop2_kv_masked_"):
                # Exact HF Qwen3 Pass-2 layout: transposed non-contiguous [B, H, T, D] + rectangular bool causal mask
                q0 = torch.randn((b, tq, hq, hd), device=dev, dtype=dtype, generator=g).requires_grad_(bwd)
                k0 = torch.randn((b, tk, hkv, hd), device=dev, dtype=dtype, generator=g).requires_grad_(bwd)
                v0 = torch.randn((b, tk, hkv, hd), device=dev, dtype=dtype, generator=g).requires_grad_(bwd)
                q, k, v = q0.transpose(1, 2), k0.transpose(1, 2), v0.transpose(1, 2)
                mask = torch.ones((b, 1, tq, tk), device=dev, dtype=torch.bool)
                mask[..., :, tk - tq :] = torch.tril(torch.ones((tq, tq), device=dev, dtype=torch.bool))
            else:
                q0 = torch.randn((b, hq, tq, hd), device=dev, dtype=dtype, generator=g).requires_grad_(bwd)
                k0 = torch.randn((b, hkv, tk, hd), device=dev, dtype=dtype, generator=g).requires_grad_(bwd)
                v0 = torch.randn((b, hkv, tk, hd), device=dev, dtype=dtype, generator=g).requires_grad_(bwd)
                q, k, v = q0, k0, v0
            with fused_sdpa(dev), torch.set_grad_enabled(bwd):
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, is_causal=causal, enable_gqa=(hq != hkv)
                )
                if bwd:
                    out.sum().backward()
            fin = [out] + ([q0.grad, k0.grad, v0.grad] if bwd else [])
            ok = all(t is not None and bool(torch.isfinite(t).all()) for t in fin)
            checks[name] = {"ok": ok}
        except RuntimeError as exc:
            checks[name] = {"ok": False, "error": str(exc)[:300]}
        finally:
            q = k = v = out = None
    torch.cuda.synchronize(dev)
    return {"device": str(dev), "skipped": False, "ok": all(c["ok"] for c in checks.values()),
            "geometry": {"n_q": n_q, "n_kv": n_kv, "head_dim": head_dim, "dtype": str(dtype)}, "checks": checks}


class LoRALinear(nn.Module):
    """`base(x) + scale * B(A(x))` when enabled; exactly `base(x)` when disabled.

    A/B are float32 master params cast to the activation dtype on forward; B starts at zero.
    """

    def __init__(self, base: nn.Linear, *, r: int, alpha: float, generator: torch.Generator) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.r = int(r)
        self.scaling = float(alpha) / float(r)
        self.enabled = False
        bound = 1.0 / float(base.in_features) ** 0.5  # kaiming_uniform(a=sqrt(5)) bound
        a = (torch.rand((r, base.in_features), generator=generator) * 2.0 - 1.0) * bound
        dev = base.weight.device
        self.lora_A = nn.Parameter(a.to(dev, torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.enabled:
            return y
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return y + delta * self.scaling


class _GistProjector(nn.Module):
    """Low-rank residual bottleneck: z = h + up(down(h)) + b -> RMS-normalize -> per-channel gain.

    `down` [r, H] is kaiming-uniform, `up` [H, r] and `b` are zero-init and `gain` starts at the
    embedding RMS, so at step 0 the output is exactly the RMS-matched `h` (same as a zero-init
    full [H, H] residual) with ~H/(2r)x fewer parameters to overfit.
    """

    def __init__(self, hidden: int, embed_rms: float, device: torch.device, *, generator: torch.Generator,
                 rank: int | None = None) -> None:
        super().__init__()
        self.rank = int(min(256, hidden) if rank is None else rank)
        if not 1 <= self.rank <= hidden:
            raise ValueError(f"projector rank must be in [1, {hidden}]")
        bound = 1.0 / float(hidden) ** 0.5  # kaiming_uniform(a=sqrt(5)) bound, as LoRA A
        down = (torch.rand((self.rank, hidden), generator=generator) * 2.0 - 1.0) * bound
        self.down = nn.Parameter(down.to(device, torch.float32))
        self.up = nn.Parameter(torch.zeros((hidden, self.rank), device=device, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(hidden, device=device, dtype=torch.float32))
        self.gain = nn.Parameter(torch.full((hidden,), float(embed_rms), device=device, dtype=torch.float32))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h.float()
        z = h + F.linear(F.linear(h, self.down), self.up, self.bias)
        return z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.gain


class _BidirBlock(nn.Module):
    """Lightweight ReZero bidirectional self-attention + FFN block (BF16 fused SDPA on CUDA)."""

    def __init__(self, rank: int, n_heads: int, device: torch.device, *, generator: torch.Generator) -> None:
        super().__init__()
        self.rank = int(rank)
        self.n_heads = int(n_heads)
        self.head_dim = self.rank // self.n_heads
        bound_r = 1.0 / float(self.rank) ** 0.5
        mk = lambda i, o, bias: nn.utils.skip_init(nn.Linear, i, o, bias=bias,  # noqa: E731
                                                   device=device, dtype=torch.float32)
        self.norm1 = nn.LayerNorm(self.rank, device=device, dtype=torch.float32)
        self.qkv_proj = mk(self.rank, 3 * self.rank, False)
        self.out_proj = mk(self.rank, self.rank, False)
        self.norm2 = nn.LayerNorm(self.rank, device=device, dtype=torch.float32)
        self.ff1 = mk(self.rank, 2 * self.rank, True)
        self.ff2 = mk(2 * self.rank, self.rank, True)
        self.alpha_attn = nn.Parameter(torch.zeros((), device=device, dtype=torch.float32))
        self.alpha_ff = nn.Parameter(torch.zeros((), device=device, dtype=torch.float32))
        with torch.no_grad():
            for lin, b in (
                (self.qkv_proj, bound_r), (self.out_proj, bound_r),
                (self.ff1, bound_r), (self.ff2, 1.0 / float(2 * self.rank) ** 0.5),
            ):
                w = (torch.rand(tuple(lin.weight.shape), generator=generator) * 2.0 - 1.0) * b
                lin.weight.copy_(w.to(device))
                if lin.bias is not None:
                    lin.bias.zero_()
            self.norm1.weight.fill_(1.0)
            self.norm1.bias.zero_()
            self.norm2.weight.fill_(1.0)
            self.norm2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = int(x.shape[1])
        h1 = self.norm1(x)
        qkv = self.qkv_proj(h1).view(1, seq, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        if x.device.type == "cuda":
            with fused_sdpa(x.device):
                attn = F.scaled_dot_product_attention(
                    qkv[0].bfloat16(), qkv[1].bfloat16(), qkv[2].bfloat16(), is_causal=False
                ).float()
        else:
            attn = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(1, seq, self.rank)
        x = x + self.alpha_attn * self.out_proj(attn)
        x = x + self.alpha_ff * self.ff2(F.gelu(self.ff1(self.norm2(x))))
        return x


class _PointerHead(nn.Module):
    """Opt-in 2-hop KV-cached, slot-attentive bidirectional joint-frontier pointer head.

    Pass 1 appends `n_query_tokens` `<HOP1_Q>` readout tokens after the query suffix (building
    `past_key_values` over all frontier slots + query). Pass 2 projects `h_hop1` onto the frozen
    reader's `embed_rms` shell (`make_hop2_inputs`) and runs `n_query_tokens` `<HOP2_Q>` tokens
    against `past_key_values` (<5% extra FLOPs, zero token decoding) so all trunk layers attend
    from the resolved hop-1 latent bridge across every individual unit slot.

    `_PointerHead.forward` then scores every unit via:
      1. Slot-level query attention over `[N, M, H]` individual unit slots (killing slot-averaging
         and query-blind causal `[UNIT_SEP]` bias; `q_proj` and `u_proj` share a single aligned
         initial projection so step 0 preserves true semantic inner products).
      2. Two ReZero bidirectional cross-unit self-attention + FFN blocks over `[u_0..u_{N-1}, q_0..q_{Q-1}]`.
      3. Multi-head LogSumExp across all query heads + sufficiency logit."""

    def __init__(
        self,
        hidden: int,
        rank: int,
        embed_rms: float,
        device: torch.device,
        *,
        generator: torch.Generator,
        n_query_tokens: int = 4,
        n_heads: int = 4,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.rank = int(rank)
        self.embed_rms = float(embed_rms)
        self.n_query_tokens = int(n_query_tokens)
        if not 1 <= self.rank <= hidden:
            raise ValueError(f"pointer rank must be in [1, {hidden}]")
        if self.n_query_tokens < 1:
            raise ValueError("n_query_tokens must be >= 1")
        h = int(n_heads)
        while h > 1 and self.rank % h != 0:
            h -= 1
        self.n_heads = h
        self.head_dim = self.rank // self.n_heads
        bound_h = 1.0 / float(hidden) ** 0.5
        bound_r = 1.0 / float(self.rank) ** 0.5
        mk = lambda i, o, bias: nn.utils.skip_init(nn.Linear, i, o, bias=bias,  # noqa: E731
                                                   device=device, dtype=torch.float32)
        qtok = torch.randn((self.n_query_tokens, hidden), generator=generator) * float(embed_rms)
        self.query_tokens = nn.Parameter(qtok.to(device, torch.float32))
        h2tok = torch.randn((self.n_query_tokens, hidden), generator=generator) * float(embed_rms)
        self.hop2_tokens = nn.Parameter(h2tok.to(device, torch.float32))
        # Low-rank hop-1 -> hop-2 latent query projector (RMS-matched to embed_rms shell)
        self.hop_down = mk(hidden, self.rank, False)
        self.hop_up = mk(self.rank, hidden, True)
        self.q_proj = mk(hidden, self.rank, False)
        self.k_proj = mk(hidden, self.rank, False)
        self.u_proj = mk(hidden, self.rank, False)
        self.sep_scale = nn.Parameter(torch.tensor(0.1, device=device, dtype=torch.float32))
        self.slot_scale = nn.Parameter(torch.tensor(1.0, device=device, dtype=torch.float32))
        self.unit_bias = nn.Parameter(torch.zeros((), device=device, dtype=torch.float32))
        self.blocks = nn.ModuleList([
            _BidirBlock(self.rank, self.n_heads, device, generator=generator)
            for _ in range(max(1, int(n_layers)))
        ])
        self.suff_proj = mk(self.rank, 1, True)
        with torch.no_grad():
            # Shared aligned initial basis for q_proj & u_proj preserves semantic dot products at step 0
            shared = (torch.rand((self.rank, hidden), generator=generator) * 2.0 - 1.0) * bound_h
            self.q_proj.weight.copy_(shared.to(device))
            self.u_proj.weight.copy_(shared.to(device))
            for lin, b in (
                (self.k_proj, bound_h), (self.hop_down, bound_h), (self.suff_proj, bound_r),
            ):
                w = (torch.rand(tuple(lin.weight.shape), generator=generator) * 2.0 - 1.0) * b
                lin.weight.copy_(w.to(device))
                if lin.bias is not None:
                    lin.bias.zero_()
            # Zero-init hop_up so Pass 2 starts cleanly on hop2_tokens (on embed_rms shell)
            self.hop_up.weight.zero_()
            self.hop_up.bias.zero_()

    def make_hop2_inputs(self, h_hop1: torch.Tensor) -> torch.Tensor:
        """Map Pass-1 `<HOP1_Q>` hidden states `[Kq, H]` onto the frozen reader's `embed_rms` shell."""
        delta = self.hop_up(F.gelu(self.hop_down(h_hop1.float())))
        z = self.hop2_tokens + delta
        return (z * torch.rsqrt(z.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.embed_rms).unsqueeze(0)

    def forward(
        self, h_queries: torch.Tensor, h_units: torch.Tensor, u_slots: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """h_queries [Q, H], h_units [N, H], u_slots [N, M, H] (or legacy [N, H]) -> (unit_logits [N], scalar suff)."""
        n = int(h_units.shape[0])
        us = u_slots.float()
        if us.ndim == 2:
            us = us.unsqueeze(1)
        m_slots = int(us.shape[1])
        s = self.u_proj(us)  # [N, M, r]
        q = self.q_proj(h_queries.float())  # [Q, r]
        scale = float(self.rank) ** 0.5
        sq = torch.einsum("nmr,qr->nmq", s, q) / scale  # [N, M, Q]
        slot_lse = torch.logsumexp(sq, dim=1) - math.log(max(1, m_slots))  # [N, Q]
        slot_w = F.softmax(sq.amax(dim=-1), dim=1)  # [N, M]
        u_att = (slot_w.unsqueeze(-1) * s).sum(dim=1)  # [N, r]
        u = u_att + self.sep_scale * self.k_proj(h_units.float())
        x = torch.cat([u, q], dim=0).unsqueeze(0)  # [1, N + Q, r]
        for blk in self.blocks:
            x = blk(x)
        u_out, q_out = x[0, :n], x[0, n:]
        pair = (u_out @ q_out.T) / scale + self.slot_scale * slot_lse
        unit_logits = torch.logsumexp(pair, dim=-1) - math.log(int(q_out.shape[0])) + self.unit_bias
        return unit_logits, self.suff_proj(q_out.mean(dim=0)).squeeze(-1)


def frontier_pointer_loss(
    unit_logits: torch.Tensor,
    suff_logit: torch.Tensor,
    fact_groups: Sequence[Sequence[int]],
    *,
    bce_weight: float = 0.5,
    suff_weight: float = 0.25,
    frontier_sufficient: bool | None = None,
) -> torch.Tensor:
    """Per-fact-group coverage + pos-weighted multi-label BCE + sufficiency BCE.

    coverage = mean over required groups g of `logsumexp(all) - logsumexp(unit_logits[g])` (each
    group must be covered by SOME unit, so mass split across two required facts beats piling it on
    one); 0 when no annotated fact is present. BCE labels y_j = 1 iff j is in any group,
    pos_weight = max(1, n_neg / n_pos) when 0 < n_pos < N.

    `fact_groups` lists visible supporting groups, including useful partial evidence. Explicit
    `frontier_sufficient=False` keeps their pointer supervision while training insufficiency.
    Supply this label from independently annotated complete-support coverage at the intended
    open budget, not from the reader score. `None` retains the legacy complete-or-empty
    convention for existing callers; do not use that default for partially observed frontiers.
    This predicts frontier sufficiency, not absence from the full corpus."""
    if unit_logits.ndim != 1 or int(unit_logits.shape[0]) == 0:
        raise ValueError("unit_logits must be a non-empty [N] tensor")
    n = int(unit_logits.shape[0])
    z = unit_logits.float()
    groups = [sorted({int(i) for i in g}) for g in fact_groups]
    if any(not g or g[0] < 0 or g[-1] >= n for g in groups):
        raise ValueError(f"every fact group must be non-empty with indices in [0, {n})")
    if frontier_sufficient is not None and not isinstance(frontier_sufficient, bool):
        raise ValueError("frontier_sufficient must be a bool or None")
    complete = bool(groups) if frontier_sufficient is None else frontier_sufficient
    if complete and not groups:
        raise ValueError("a sufficient frontier must contain at least one fact group")
    if groups:
        lse_all = torch.logsumexp(z, dim=0)
        cov = torch.stack([lse_all - torch.logsumexp(z[torch.tensor(g, device=z.device)], dim=0)
                           for g in groups]).mean()
    else:
        cov = z.new_zeros(())
    pos = sorted({i for g in groups for i in g})
    y = z.new_zeros(n)
    if pos:
        y[torch.tensor(pos, device=z.device)] = 1.0
    n_pos = len(pos)
    pw = max(1.0, (n - n_pos) / n_pos) if 0 < n_pos < n else 1.0
    bce = F.binary_cross_entropy_with_logits(z, y, pos_weight=z.new_tensor(pw))
    s = suff_logit.float().reshape(())
    suff = F.binary_cross_entropy_with_logits(s, s.new_tensor(float(complete)))
    return cov + float(bce_weight) * bce + float(suff_weight) * suff


# --------------------------------------------------------------------------- gist units + bytes


def quantize_slots(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-slot INT8: q = round(x / s), s = max|x| / 127 stored as fp16."""
    xf = x.detach().float()
    s16 = (xf.abs().amax(dim=-1) / 127.0).clamp_min(_SCALE_FLOOR).to(torch.float16)
    q = torch.round(xf / s16.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q, s16


def dequantize_slots(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return q.float() * s.float().unsqueeze(-1)


def packed_bytes(k: int, hidden: int) -> int:
    """INT8 payload + one fp16 scale per slot."""
    return int(k) * (int(hidden) + 2)


def bf16_bytes(k: int, hidden: int) -> int:
    return int(k) * int(hidden) * 2


def l0_checkpoint_bytes(n_tokens: int, *, l0: int, n_kv_heads: int, head_dim: int, hidden: int) -> int:
    """Per-unit bytes of the Tier-1 layer-l0 KV checkpoint (packed INT8 K/V with fp16 per-head
    scales for layers [0, l0), bf16 hidden[l0], 4-byte position), the `_tier1_disk_estimate`
    per-slot layout without ZIP overhead."""
    return int(n_tokens) * (2 * int(l0) * int(n_kv_heads) * (int(head_dim) + 2) + 2 * int(hidden) + 4)


@dataclass(frozen=True)
class GistUnit:
    unit_key: str
    n_raw_tokens: int
    slots_bf16: torch.Tensor | None  # [n_slots, H] bf16 (CPU), optional
    slots_q: torch.Tensor  # [n_slots, H] int8
    slots_s: torch.Tensor  # [n_slots] fp16

    @property
    def n_slots(self) -> int:
        return int(self.slots_q.shape[0])

    @property
    def hidden_size(self) -> int:
        return int(self.slots_q.shape[1])

    def slots(self, *, use_int8: bool = False, prefix_k: int | None = None,
              slot_indices: Sequence[int] | None = None) -> torch.Tensor:
        """Float32 slots: dequantized INT8, or BF16 when present and `use_int8` is False.

        `prefix_k` / `slot_indices` (see `select_slots`) select rows BEFORE dequantizing or
        upcasting, so only the read slots are materialized in float32."""
        if prefix_k is None and slot_indices is None:
            sel: slice | torch.Tensor = slice(None)
        else:
            sel = _slot_selector(self.n_slots, prefix_k=prefix_k, slot_indices=slot_indices)
        if use_int8 or self.slots_bf16 is None:
            return dequantize_slots(self.slots_q[sel], self.slots_s[sel])
        return self.slots_bf16[sel].float()

    def packed_bytes(self, k: int | None = None) -> int:
        return packed_bytes(self.n_slots if k is None else k, self.hidden_size)

    def bf16_bytes(self, k: int | None = None) -> int:
        return bf16_bytes(self.n_slots if k is None else k, self.hidden_size)

    def prefix(self, k: int, *, keep_bf16: bool = True) -> "GistUnit":
        if not 1 <= k <= self.n_slots:
            raise ValueError(f"prefix k={k} outside [1, {self.n_slots}]")
        bf = self.slots_bf16[:k].clone() if (keep_bf16 and self.slots_bf16 is not None) else None
        return GistUnit(self.unit_key, self.n_raw_tokens, bf, self.slots_q[:k].clone(), self.slots_s[:k].clone())

    def content_sha256(self) -> str:
        h = hashlib.sha256()
        for part in (self.unit_key.encode("utf-8"), str(self.n_raw_tokens).encode("ascii"),
                     self.slots_q.contiguous().numpy().tobytes(), self.slots_s.contiguous().numpy().tobytes()):
            h.update(len(part).to_bytes(8, "little"))
            h.update(part)
        if self.slots_bf16 is not None:
            b = self.slots_bf16.contiguous().view(torch.int16).numpy().tobytes()
            h.update(len(b).to_bytes(8, "little"))
            h.update(b)
        return h.hexdigest()


def unit_key_for(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _slot_selector(n: int, *, prefix_k: int | None, slot_indices: Sequence[int] | None) -> slice | torch.Tensor:
    """Validated row selector over `n` slots: the nested prefix `[:prefix_k]`, or (taking
    precedence) unique explicit `slot_indices` as a CPU long tensor."""
    if slot_indices is None:
        if prefix_k is None or not 1 <= int(prefix_k) <= n:
            raise ValueError(f"prefix_k={prefix_k} outside [1, {n}]")
        return slice(0, int(prefix_k))
    idx = [int(i) for i in slot_indices]
    if not idx or len(set(idx)) != len(idx) or min(idx) < 0 or max(idx) >= n:
        raise ValueError(f"slot_indices must be unique and within [0, {n})")
    return torch.tensor(idx, dtype=torch.long)


def select_slots(x: torch.Tensor, *, prefix_k: int, slot_indices: Sequence[int] | None) -> torch.Tensor:
    sel = _slot_selector(int(x.shape[0]), prefix_k=prefix_k, slot_indices=slot_indices)
    return x[sel] if isinstance(sel, slice) else x[sel.to(x.device)]


# --------------------------------------------------------------------------- safetensors I/O


def _atomic_save(tensors: dict[str, torch.Tensor], path: Path, metadata: dict[str, str]) -> int:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    os.close(fd)
    try:
        save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, tmp, metadata=metadata)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path.stat().st_size


def _read_safetensors(path: Path) -> tuple[dict[str, str], dict[str, torch.Tensor]]:
    from safetensors import safe_open

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    return meta, tensors


def tensors_sha256(tensors: dict[str, torch.Tensor]) -> str:
    """Deterministic sha256 over sorted names, dtypes, shapes, and raw bytes."""
    h = hashlib.sha256()
    for k in sorted(tensors):
        t = tensors[k].detach().cpu().contiguous()
        raw = (t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy().tobytes()
        for part in (k.encode("utf-8"), str(t.dtype).encode("ascii"), str(tuple(t.shape)).encode("ascii"), raw):
            h.update(len(part).to_bytes(8, "little"))
            h.update(part)
    return h.hexdigest()


def save_gist_bank(
    path: str | Path,
    gists: Sequence[GistUnit],
    *,
    fingerprint: str,
    adapter_sha256: str = "",
    keep_bf16: bool = False,
    prefix_k: int | None = None,
) -> dict[str, Any]:
    """Write gists (optionally only their first `prefix_k` slots) as one safetensors bank."""
    units = [g.prefix(prefix_k, keep_bf16=keep_bf16) if prefix_k is not None else g for g in gists]
    if not units:
        raise ValueError("empty gist bank")
    hidden = units[0].hidden_size
    tensors: dict[str, torch.Tensor] = {}
    index = []
    for i, g in enumerate(units):
        if g.hidden_size != hidden:
            raise GeometryMismatch("mixed hidden sizes in one bank")
        if not keep_bf16:
            g = GistUnit(g.unit_key, g.n_raw_tokens, None, g.slots_q, g.slots_s)
        tensors[f"u{i}.q"], tensors[f"u{i}.s"] = g.slots_q, g.slots_s
        if g.slots_bf16 is not None:
            tensors[f"u{i}.bf16"] = g.slots_bf16
        index.append({"key": g.unit_key, "n_raw_tokens": g.n_raw_tokens, "n_slots": g.n_slots,
                      "bf16": g.slots_bf16 is not None, "sha256": g.content_sha256()})
    bank_sha = hashlib.sha256(
        json.dumps([fingerprint, adapter_sha256, hidden, [u["sha256"] for u in index]]).encode("utf-8")
    ).hexdigest()
    meta = {"codec": GIST_CODEC, "model_fingerprint": fingerprint, "adapter_sha256": adapter_sha256,
            "hidden_size": str(hidden), "units": json.dumps(index), "bank_sha256": bank_sha}
    p = Path(path)
    size = _atomic_save(tensors, p, meta)
    return {"path": str(p), "bytes_on_disk": size, "bank_sha256": bank_sha, "n_units": len(units),
            "bytes_per_unit": round(size / len(units), 1)}


def load_gist_bank(path: str | Path, *, fingerprint: str, adapter_sha256: str | None = None) -> list[GistUnit]:
    """Load + verify a bank; raises ModelFingerprintMismatch / BankIntegrityError (fail closed)."""
    meta, tensors = _read_safetensors(Path(path))
    if meta.get("codec") != GIST_CODEC:
        raise BankIntegrityError(f"unexpected bank codec {meta.get('codec')!r}")
    if meta.get("model_fingerprint") != fingerprint:
        raise ModelFingerprintMismatch("gist bank was built under a different model fingerprint")
    if adapter_sha256 is not None and meta.get("adapter_sha256") != adapter_sha256:
        raise ModelFingerprintMismatch("gist bank was built by a different adapter")
    hidden = int(meta["hidden_size"])
    out: list[GistUnit] = []
    for i, u in enumerate(json.loads(meta["units"])):
        q, s = tensors.get(f"u{i}.q"), tensors.get(f"u{i}.s")
        bf = tensors.get(f"u{i}.bf16")
        if q is None or s is None or (bf is None) == bool(u["bf16"]):
            raise BankIntegrityError(f"bank unit {i} tensors missing")
        k = int(u["n_slots"])
        if q.dtype != torch.int8 or s.dtype != torch.float16 or tuple(q.shape) != (k, hidden) or tuple(s.shape) != (k,):
            raise GeometryMismatch(f"bank unit {i} has wrong dtype/shape")
        if bf is not None and (bf.dtype != torch.bfloat16 or tuple(bf.shape) != (k, hidden)):
            raise GeometryMismatch(f"bank unit {i} bf16 slots have wrong dtype/shape")
        g = GistUnit(str(u["key"]), int(u["n_raw_tokens"]), bf, q, s)
        if g.content_sha256() != u["sha256"]:
            raise BankIntegrityError(f"bank unit {i} content hash mismatch")
        out.append(g)
    if len(out) * 2 + sum(g.slots_bf16 is not None for g in out) != len(tensors):
        raise BankIntegrityError("bank contains unexpected tensors")
    expect = hashlib.sha256(
        json.dumps([meta["model_fingerprint"], meta["adapter_sha256"], hidden, [g.content_sha256() for g in out]]).encode("utf-8")
    ).hexdigest()
    if expect != meta.get("bank_sha256"):
        raise BankIntegrityError("bank sha256 mismatch")
    return out


# --------------------------------------------------------------------------- gist memory


def _embed_rms(weight: torch.Tensor, rows_per_chunk: int = 8192) -> float:
    total = torch.zeros((), dtype=torch.float64, device=weight.device)
    for i in range(0, int(weight.shape[0]), rows_per_chunk):
        total += weight[i : i + rows_per_chunk].float().pow(2).sum(dtype=torch.float64)
    return float((total / weight.numel()).sqrt())


def _matryoshka_targets(rf: torch.Tensor, n_slots: int) -> torch.Tensor:
    """Build coarse-to-fine salience-weighted whole-unit targets `[n_slots, H]` so every
    Matryoshka prefix (`0:8`, `0:16`, `0:32`, `0:64`) covers 100% of the unit `[0, T)`.

    Token salience weights `0.25 + ||e_t - mean(e)||_2` upweight rare entity/identifier tokens
    over high-frequency filler/stopwords."""
    t_len = int(rf.shape[0])
    w = 0.25 + (rf - rf.mean(dim=0, keepdim=True)).norm(dim=-1)  # [T]
    # Partition n_slots into nested coarse-to-fine bands (e.g. 64 -> [8, 8, 16, 32], 16 -> [8, 8])
    bands: list[int] = []
    rem = int(n_slots)
    cur = min(8, rem)
    while rem > 0:
        take = min(cur, rem)
        bands.append(take)
        rem -= take
        if len(bands) >= 2:
            cur *= 2

    def _span_pool(lo: int, hi: int) -> torch.Tensor:
        if hi <= lo:
            hi = min(t_len, lo + 1)
            lo = max(0, hi - 1)
        seg = rf[lo:hi]
        sw = w[lo:hi].unsqueeze(-1)
        return (seg * sw).sum(dim=0) / sw.sum(dim=0).clamp_min(1e-6)

    rows: list[torch.Tensor] = []
    for bi, bsz in enumerate(bands):
        # Band 1 (shifted coarse grid) offsets boundaries by half a span to cover mid-span splits
        shift = (0.5 * t_len / bsz) if (bi == 1 and bsz >= 2 and t_len >= 2 * bsz) else 0.0
        for j in range(bsz):
            lo = int(round(j * t_len / bsz + shift)) % t_len if shift > 0.0 else int(j * t_len // bsz)
            hi = int(round((j + 1) * t_len / bsz + shift)) if shift > 0.0 else int((j + 1) * t_len // bsz)
            if shift > 0.0 and hi > t_len:
                # Wrap tail+head cleanly for shifted boundary slot
                idx = list(range(lo, t_len)) + list(range(0, max(1, hi - t_len)))
                seg = rf[idx]
                sw = w[idx].unsqueeze(-1)
                rows.append((seg * sw).sum(dim=0) / sw.sum(dim=0).clamp_min(1e-6))
            else:
                rows.append(_span_pool(lo, max(lo + 1, min(t_len, hi))))
    return torch.stack(rows, dim=0)


class GistMemory:
    """Frozen Qwen3 + in-place LoRA encoder + `<MEM>` queries + projector (see module docstring)."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        fingerprint: str,
        n_slots: int = 64,
        r: int = 16,
        alpha: float = 32.0,
        targets: Sequence[str] = TARGET_MODULES,
        sink_prefix: str = CHAT_SINK_PREFIX,
        seed: int = 0,
        enable_pointer_head: bool = False,
        pointer_rank: int = 256,
    ) -> None:
        if getattr(model.config, "model_type", None) != "qwen3":
            raise ValueError("GistMemory supports Qwen3 models only")
        if any(isinstance(m, LoRALinear) for m in model.modules()):
            raise ValueError("model already carries LoRA wrappers")
        if not fingerprint:
            raise ValueError("fingerprint is required")
        self.model = model
        self.tokenizer = tokenizer
        self.fingerprint = str(fingerprint)
        self.n_slots, self.r, self.alpha = int(n_slots), int(r), float(alpha)
        self.targets = tuple(targets)
        self.sink_prefix = sink_prefix
        for p in model.parameters():
            p.requires_grad_(False)
        emb = model.get_input_embeddings().weight
        self.device, self.dtype = emb.device, emb.dtype
        self.hidden_size = int(emb.shape[1])
        self.embed_rms = _embed_rms(emb.detach())
        g = torch.Generator().manual_seed(int(seed))
        self.lora: dict[str, LoRALinear] = {}
        for name, mod in list(model.named_modules()):
            for child_name, child in list(mod.named_children()):
                if child_name in self.targets and isinstance(child, nn.Linear):
                    wrapped = LoRALinear(child, r=self.r, alpha=self.alpha, generator=g)
                    setattr(mod, child_name, wrapped)
                    self.lora[f"{name}.{child_name}" if name else child_name] = wrapped
        if not self.lora:
            raise ValueError("no LoRA target modules found")
        mem = torch.randn((self.n_slots, self.hidden_size), generator=g) * self.embed_rms
        self.mem_queries = nn.Parameter(mem.to(self.device, torch.float32))
        self.projector = _GistProjector(self.hidden_size, self.embed_rms, self.device, generator=g)
        # learned [UNIT_SEP] reader embedding placed after every unit's slots (explicit unit boundaries)
        sep = torch.randn((1, self.hidden_size), generator=g) * self.embed_rms
        self.unit_sep = nn.Parameter(sep.to(self.device, torch.float32))
        # opt-in frontier pointer head; drawn LAST from `g`, so every other init is unchanged
        self.pointer_head: _PointerHead | None = (
            _PointerHead(self.hidden_size, min(int(pointer_rank), self.hidden_size),
                         self.embed_rms, self.device, generator=g)
            if enable_pointer_head else None)
        self._lora_on = False
        self._layer_pace_handles: list[Any] = []
        self._layer_pace_active = False
        self.sink_ids = self.token_ids(sink_prefix)
        self.stop_ids = self._stop_ids()

    # ------------------------------------------------------------------ parameters + toggles

    def lora_parameters(self) -> list[nn.Parameter]:
        return [p for m in self.lora.values() for p in (m.lora_A, m.lora_B)]

    def encoder_memory_parameters(self) -> list[nn.Parameter]:
        """Encoder-side memory params: `<MEM>` queries, `[UNIT_SEP]`, projector down/up/bias/gain."""
        return [self.mem_queries, self.unit_sep, *self.projector.parameters()]

    def pointer_parameters(self) -> list[nn.Parameter]:
        """Pointer-controller params (empty if pointer head is disabled)."""
        return [] if self.pointer_head is None else list(self.pointer_head.parameters())

    def memory_parameters(self) -> list[nn.Parameter]:
        """Encoder memory params followed by pointer head params (fixed order)."""
        return self.encoder_memory_parameters() + self.pointer_parameters()

    def trainable_parameters(self) -> list[nn.Parameter]:
        return self.lora_parameters() + self.memory_parameters()

    def base_named_parameters(self) -> Iterator[tuple[str, torch.Tensor]]:
        for name, p in self.model.named_parameters():
            if not name.endswith(("lora_A", "lora_B")):
                yield name, p

    @contextlib.contextmanager
    def lora_enabled(self, flag: bool) -> Iterator[None]:
        prev = self._lora_on
        self._set_lora(bool(flag))
        try:
            yield
        finally:
            self._set_lora(prev)

    def _set_lora(self, flag: bool) -> None:
        self._lora_on = flag
        for m in self.lora.values():
            m.enabled = flag

    def install_layer_pacing(
        self,
        *,
        layer_pace_every: int = 0,
        layer_pace_s: float = 0.0,
        pace_fn: Callable[[], None] | None = None,
    ) -> int:
        """Install decoupled intra-layer forward pre-hooks across transformer layers so BOTH
        training (forward + checkpoint backward recompute) AND eval/encoding/warm-start receive
        uniform thermal pacing without double-counting. Returns the number of hooked layers."""
        for h in self._layer_pace_handles:
            h.remove()
        self._layer_pace_handles.clear()
        self._layer_pace_active = False
        every, sleep_s = int(layer_pace_every), float(layer_pace_s)
        if every < 0 or not math.isfinite(sleep_s) or sleep_s < 0.0 or sleep_s > 2.0:
            raise ValueError("layer_pace_every must be >= 0 and layer_pace_s must be in [0, 2.0]")
        if every == 0:
            return 0
        backbone = getattr(self.model, "model", self.model)
        layers = getattr(backbone, "layers", None)
        if layers is None or len(layers) == 0:
            return 0
        calls = 0

        def _tick() -> None:
            nonlocal calls
            calls += 1
            if calls % every == 0:
                if pace_fn is not None:
                    pace_fn()
                elif self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)

        def _pre_hook(_mod: nn.Module, _inp: Any) -> None:
            _tick()

        def _bwd_hook(_mod: nn.Module, _grad_out: Any) -> None:
            # Skip when gradient checkpointing is active (recompute already fires _pre_hook)
            if not getattr(self.model, "is_gradient_checkpointing", False):
                _tick()

        for layer in layers:
            self._layer_pace_handles.append(layer.register_forward_pre_hook(_pre_hook))
            self._layer_pace_handles.append(layer.register_full_backward_pre_hook(_bwd_hook))
        self._layer_pace_active = True
        return len(layers)

    def gradient_checkpointing_enable(
        self,
        *,
        layer_pace_every: int = 0,
        layer_pace_s: float = 0.0,
        pace_fn: Callable[[], None] | None = None,
    ) -> None:
        """Non-reentrant HF checkpointing whose recompute replays the forward-time LoRA state +
        SDPA lock (a plain checkpoint would recompute encoder layers with LoRA OFF in backward).
        Optional intra-layer micro-pacing (`layer_pace_every > 0`) synchronizes CUDA, sleeps
        `layer_pace_s`, and calls `pace_fn()` every N checkpointed layer calls to flatten laptop
        GPU power/thermal transients without changing gradients (skipped when `install_layer_pacing`
        is already active so hooks are never double-counted)."""
        from torch.utils.checkpoint import checkpoint

        every, sleep_s = int(layer_pace_every), float(layer_pace_s)
        if every < 0 or not math.isfinite(sleep_s) or sleep_s < 0.0 or sleep_s > 2.0:
            raise ValueError("layer_pace_every must be >= 0 and layer_pace_s must be in [0, 2.0]")
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        calls = 0

        def _replay(fn: Any, state: bool, *args: Any) -> Any:
            nonlocal calls
            if every > 0 and not self._layer_pace_active:
                calls += 1
                if calls % every == 0:
                    if pace_fn is not None:
                        pace_fn()
                    elif self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                        if sleep_s > 0.0:
                            time.sleep(sleep_s)
            with self.lora_enabled(state), fused_sdpa(self.device):
                return fn(*args)

        def _gc(fn: Any, *args: Any) -> Any:
            return checkpoint(_replay, fn, self._lora_on, *args, use_reentrant=False)

        for m in self.model.modules():
            if hasattr(m, "gradient_checkpointing"):
                m._gradient_checkpointing_func = _gc

    @contextlib.contextmanager
    def _eval_mode(self) -> Iterator[None]:
        was = self.model.training
        self.model.eval()
        try:
            yield
        finally:
            self.model.train(was)

    # ------------------------------------------------------------------ tokens + embeddings

    def token_ids(self, text: str, *, max_length: int | None = None) -> list[int]:
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if torch.is_tensor(ids):
            ids = ids.reshape(-1).tolist()
        elif ids and isinstance(ids[0], list):
            ids = ids[0]
        ids = [int(i) for i in ids]
        return ids[:max_length] if max_length is not None else ids

    def _stop_ids(self) -> tuple[int, ...]:
        out: list[int] = []
        conv = getattr(self.tokenizer, "convert_tokens_to_ids", None)
        unk = getattr(self.tokenizer, "unk_token_id", None)
        if conv is not None:
            i = conv(IM_END)
            if isinstance(i, int) and i >= 0 and i != unk:
                out.append(i)
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos, int) and eos not in out:
            out.append(eos)
        return tuple(out)

    def embed_ids(self, ids: Sequence[int]) -> torch.Tensor:
        t = torch.tensor(list(ids), dtype=torch.long, device=self.device)
        return self.model.get_input_embeddings()(t)

    def compose_embeds(self, segments: Sequence[Sequence[int] | torch.Tensor]) -> torch.Tensor:
        """[1, T, H] model-dtype inputs: token-id segments are embedded, tensors [n, H] are cast."""
        id_segs = [s for s in segments if not torch.is_tensor(s)]
        flat = [i for s in id_segs for i in s]
        emb = self.embed_ids(flat) if flat else None
        parts: list[torch.Tensor] = []
        off = 0
        for s in segments:
            if torch.is_tensor(s):
                if s.ndim != 2 or int(s.shape[1]) != self.hidden_size:
                    raise ValueError(f"embedding segment must be [n, {self.hidden_size}]")
                parts.append(s.to(self.device, self.dtype))
            elif len(s):
                parts.append(emb[off : off + len(s)])
                off += len(s)
        if not parts:
            raise ValueError("nothing to compose")
        return torch.cat(parts, dim=0).unsqueeze(0)

    # ------------------------------------------------------------------ encoder (LoRA ON)

    def encode_slots(self, units: Sequence[Sequence[int]]) -> torch.Tensor:
        """Differentiable [U, n_slots, H] float32 gists. Rows are right-padded AFTER the `<MEM>`
        block, so no mask is needed (causal attention never sees the pad) and positions are exact."""
        if not units or any(len(u) == 0 for u in units):
            raise ValueError("every unit needs at least one token")
        lens = [len(u) for u in units]
        emb = self.embed_ids([i for u in units for i in u])
        return self._encode_rows(list(torch.split(emb, lens, dim=0)))

    def _encode_rows(self, rows: Sequence[torch.Tensor]) -> torch.Tensor:
        """Shared encoder pass: each [n_i, H] model-dtype row + `<MEM>` queries, right-padded after
        the `<MEM>` block -> LoRA-ON trunk -> hidden states at `<MEM>` -> projector ([B, n_slots, H])."""
        lens = [int(r.shape[0]) for r in rows]
        total = max(lens) + self.n_slots
        mem = self.mem_queries.to(self.dtype)
        batch = torch.stack([
            torch.cat([r, mem, r.new_zeros((total - n - self.n_slots, self.hidden_size))], dim=0)
            for r, n in zip(rows, lens)
        ], dim=0)
        with self.lora_enabled(True), fused_sdpa(self.device):
            hs = self.model.model(inputs_embeds=batch, use_cache=False).last_hidden_state
        idx = torch.tensor(lens, device=self.device).unsqueeze(1) + torch.arange(self.n_slots, device=self.device)
        sel = torch.gather(hs, 1, idx.unsqueeze(-1).expand(-1, -1, self.hidden_size))
        return self.projector(sel)

    # ------------------------------------------------------------------ recursive rollups (Sprint H)

    def encode_rollup_slots(
        self,
        child_groups: Sequence[Sequence[GistUnit | torch.Tensor]],
        *,
        prefix_k: int = 16,
        use_int8: bool = True,
        insert_sep: bool = False,
    ) -> torch.Tensor:
        """Differentiable [G, n_slots, H] float32 parent gists with zero new parameters: each
        group's children's first `prefix_k` slots (already on the embedding manifold) replace
        token embeddings in the same LoRA encoder + `<MEM>` + projector pass as `encode_slots`.
        Tensor children ([n, H], e.g. from `encode_slots`) keep their autograd graph.
        When `insert_sep=True`, appends learned `[UNIT_SEP]` after each child for boundary-aware
        hierarchical rollup training."""
        if not child_groups or any(len(g) == 0 for g in child_groups):
            raise ValueError("every rollup group needs at least one child")
        sep = self.unit_sep.to(self.device, self.dtype) if insert_sep else None
        rows = []
        for group in child_groups:
            parts = []
            for c in group:
                if isinstance(c, GistUnit):  # slice the prefix BEFORE dequantizing
                    if c.hidden_size != self.hidden_size:
                        raise ValueError(f"child gist must be [n, {self.hidden_size}]")
                    x = c.slots(use_int8=use_int8, prefix_k=prefix_k)
                else:
                    if c.ndim != 2 or int(c.shape[1]) != self.hidden_size:
                        raise ValueError(f"child gist must be [n, {self.hidden_size}]")
                    x = select_slots(c, prefix_k=prefix_k, slot_indices=None)
                parts.append(x.to(self.device, self.dtype))
                if sep is not None:
                    parts.append(sep)
            rows.append(torch.cat(parts, dim=0))
        return self._encode_rows(rows)

    def encode_rollups(
        self,
        groups: Sequence[Sequence[GistUnit]],
        *,
        prefix_k: int = 16,
        use_int8: bool = True,
        keep_bf16: bool = False,
        insert_sep: bool = False,
    ) -> list[GistUnit]:
        """One parent GistUnit per child group in ONE batched encoder pass (inference);
        key = sha256(["gist-rollup-v1", prefix_k, use_int8, child keys]) (or v1-sep when insert_sep)."""
        kid_groups = [list(g) for g in groups]
        with torch.inference_mode(), self._eval_mode():
            xs = self.encode_rollup_slots(kid_groups, prefix_k=prefix_k, use_int8=use_int8,
                                          insert_sep=insert_sep).cpu()
        out: list[GistUnit] = []
        tag = "gist-rollup-v1-sep" if insert_sep else "gist-rollup-v1"
        for kids, x in zip(kid_groups, xs):
            q, s = quantize_slots(x)
            payload = json.dumps(
                [tag, int(prefix_k), bool(use_int8), [c.unit_key for c in kids]],
                separators=(",", ":"),
            ).encode("utf-8")
            key = hashlib.sha256(payload).hexdigest()
            out.append(GistUnit(key, sum(c.n_raw_tokens for c in kids),
                                x.to(torch.bfloat16) if keep_bf16 else None, q, s))
        return out

    def encode_rollup(
        self,
        children: Sequence[GistUnit],
        *,
        prefix_k: int = 16,
        use_int8: bool = True,
        keep_bf16: bool = False,
        insert_sep: bool = False,
    ) -> GistUnit:
        """One parent GistUnit over `children` (inference); see `encode_rollups`."""
        return self.encode_rollups([children], prefix_k=prefix_k, use_int8=use_int8,
                                   keep_bf16=keep_bf16, insert_sep=insert_sep)[0]

    def warm_start_manifold(
        self,
        texts: Sequence[str],
        *,
        max_length: int = 256,
        batch_size: int = 4,
        ridge: float = 1e-2,
        sep_text: str = "\n---\n",
        checkpoint_fn: Callable[[], None] | None = None,
    ) -> dict[str, float]:
        """Closed-form WSP warm-start placing `unit_sep`, `mem_queries`, and `_GistProjector` on
        the frozen reader's Layer-0 `embed_tokens` manifold before any gradient step.

        Stages all new weights in memory and verifies finiteness before mutating any parameter
        (atomic fail-closed). Calls `checkpoint_fn()` before each encoder batch when supplied."""
        if not texts:
            raise ValueError("warm_start_manifold requires at least one text")
        if not math.isfinite(ridge) or ridge <= 0.0:
            raise ValueError("ridge must be finite and > 0")
        bsz = max(1, int(batch_size))
        with torch.inference_mode(), self._eval_mode(), self.lora_enabled(False):
            sep_ids = self.token_ids(sep_text) or self.sink_ids[:1]
            sep_vec = self.embed_ids(sep_ids).float().mean(dim=0, keepdim=True).cpu()
            sep_vec = sep_vec * torch.rsqrt(sep_vec.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.embed_rms
            all_ids: list[list[int]] = [self.token_ids(t, max_length=max_length) for t in texts]
            non_empty = [ids for ids in all_ids if ids]
            if not non_empty:
                raise ValueError("warm_start_manifold texts tokenized to empty")
            flat_ids = [i for ids in non_empty for i in ids]
            flat_embs = self.embed_ids(flat_ids).cpu().float()
            cpu_rows = list(torch.split(flat_embs, [len(ids) for ids in non_empty], dim=0))
            if int(flat_embs.shape[0]) >= self.n_slots:
                pick = torch.linspace(0, int(flat_embs.shape[0]) - 1, self.n_slots).long()
                mq = flat_embs[pick]
            else:
                reps = (self.n_slots + int(flat_embs.shape[0]) - 1) // int(flat_embs.shape[0])
                mq = flat_embs.repeat(reps, 1)[: self.n_slots]
            mq = mq * torch.rsqrt(mq.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.embed_rms

            raw_h: list[torch.Tensor] = []
            tgt_y: list[torch.Tensor] = []
            mem_t = mq.to(self.device, self.dtype)
            for b in range(0, len(non_empty), bsz):
                if checkpoint_fn is not None:
                    checkpoint_fn()
                chunk_cpu = cpu_rows[b : b + bsz]
                lens = [int(r.shape[0]) for r in chunk_cpu]
                total = max(lens) + self.n_slots
                batch = torch.stack([
                    torch.cat([r.to(self.device, self.dtype), mem_t,
                               mem_t.new_zeros((total - n - self.n_slots, self.hidden_size))], dim=0)
                    for r, n in zip(chunk_cpu, lens)
                ], dim=0)
                with fused_sdpa(self.device):
                    hs = self.model.model(inputs_embeds=batch, use_cache=False).last_hidden_state
                idx = torch.tensor(lens, device=self.device).unsqueeze(1) + torch.arange(self.n_slots, device=self.device)
                sel = torch.gather(hs, 1, idx.unsqueeze(-1).expand(-1, -1, self.hidden_size)).float().cpu()
                raw_h.append(sel.reshape(-1, self.hidden_size))
                for rf in chunk_cpu:
                    tgt_y.append(_matryoshka_targets(rf, self.n_slots))
            H = torch.cat(raw_h, dim=0)
            Y = torch.cat(tgt_y, dim=0)
            Y = Y * torch.rsqrt(Y.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.embed_rms
            H_rms = H * torch.rsqrt(H.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.embed_rms
            cos_before = float(F.cosine_similarity(H_rms, Y, dim=-1).mean())
            r = self.projector.rank
            Hc = H - H.mean(dim=0, keepdim=True)
            _u, _s, vh = torch.linalg.svd(Hc, full_matrices=False)
            k = min(r, int(vh.shape[0]))
            down = torch.zeros((r, self.hidden_size), dtype=torch.float32)
            down[:k] = vh[:k]
            Z = H @ down.T
            Z1 = torch.cat([Z, torch.ones((int(Z.shape[0]), 1), dtype=torch.float32)], dim=1)
            reg = torch.eye(r + 1, dtype=torch.float32) * float(ridge) * float(Z.shape[0])
            reg[-1, -1] = float(ridge)  # tiny diagonal floor keeps system strictly SPD even for degenerate inputs
            R = Y - H
            W = torch.linalg.solve(Z1.T @ Z1 + reg, Z1.T @ R)
            up = W[:r].T.contiguous()
            bias = W[r].contiguous()
            pred = H + F.linear(F.linear(H, down), up, bias)
            pred = pred * torch.rsqrt(pred.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * float(self.embed_rms)
            cos_after = float(F.cosine_similarity(pred, Y, dim=-1).mean())
            if not (all(bool(torch.isfinite(t).all()) for t in (sep_vec, mq, down, up, bias))
                    and math.isfinite(cos_before) and math.isfinite(cos_after)):
                raise FloatingPointError("warm_start_manifold produced non-finite weights (state untouched)")
            if checkpoint_fn is not None:
                checkpoint_fn()
            staged = (
                (self.unit_sep, sep_vec.to(self.unit_sep.device, torch.float32)),
                (self.mem_queries, mq.to(self.mem_queries.device, torch.float32)),
                (self.projector.down, down.to(self.device)),
                (self.projector.up, up.to(self.device)),
                (self.projector.bias, bias.to(self.device)),
            )
            for param, val in staged:
                param.data.copy_(val)
            self.projector.gain.data.fill_(float(self.embed_rms))
            if (ph := self.pointer_head) is not None:
                # Place <HOP1_Q> and <HOP2_Q> readout tokens on the real token-embedding manifold
                for prompt_txt, p_param in (
                    (" Bridge entity and key facts:", ph.query_tokens),
                    (" Target linked evidence unit:", ph.hop2_tokens),
                ):
                    pids = self.token_ids(prompt_txt) or self.sink_ids[:1]
                    pe = self.embed_ids(pids).cpu().float()
                    reps = (ph.n_query_tokens + int(pe.shape[0]) - 1) // int(pe.shape[0])
                    pv = pe.repeat(reps, 1)[: ph.n_query_tokens]
                    pv = pv * torch.rsqrt(pv.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * float(self.embed_rms)
                    p_param.data.copy_(pv.to(p_param.device, torch.float32))
            return {"n_vectors": int(H.shape[0]), "cos_before": round(cos_before, 4),
                    "cos_after": round(cos_after, 4)}

    def encode_units(
        self, texts: Sequence[str], *, max_length: int = 256, keep_bf16: bool = True, batch_size: int = 8,
        unit_keys: Sequence[str] | None = None,
    ) -> list[GistUnit]:
        out: list[GistUnit] = []
        keys = list(unit_keys) if unit_keys is not None else [unit_key_for(t) for t in texts]
        with torch.inference_mode(), self._eval_mode():
            for b in range(0, len(texts), batch_size):
                ids = [self.token_ids(t, max_length=max_length) for t in texts[b : b + batch_size]]
                slots = self.encode_slots(ids).cpu()
                for j, (u_ids, x) in enumerate(zip(ids, slots)):
                    q, s = quantize_slots(x)
                    out.append(GistUnit(keys[b + j], len(u_ids), x.to(torch.bfloat16) if keep_bf16 else None, q, s))
        return out

    def encode_unit(self, text: str, *, max_length: int = 256, unit_key: str | None = None,
                    keep_bf16: bool = True) -> GistUnit:
        keys = None if unit_key is None else [unit_key]
        return self.encode_units([text], max_length=max_length, keep_bf16=keep_bf16, unit_keys=keys)[0]

    # ------------------------------------------------------------------ reader (LoRA OFF)

    def compose_inputs(
        self,
        gists: Sequence[GistUnit | torch.Tensor],
        query_suffix: str | Sequence[int],
        *,
        prefix_k: int = 16,
        slot_indices: Sequence[int] | None = None,
        use_int8: bool = False,
        unit_sep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """[sink, u0 slots, UNIT_SEP, u1 slots, UNIT_SEP, ..., query suffix] -> [1, T, H] reader
        inputs. With no gists (memory_off) nothing is inserted: exactly [sink, suffix]."""
        return self._compose_reader(gists, query_suffix, prefix_k=prefix_k, slot_indices=slot_indices,
                                    use_int8=use_int8, unit_sep=unit_sep)[0]

    def _compose_reader(
        self,
        gists: Sequence[GistUnit | torch.Tensor],
        query_suffix: str | Sequence[int],
        *,
        prefix_k: int,
        slot_indices: Sequence[int] | None,
        use_int8: bool,
        unit_sep: torch.Tensor | None,
        extra_tail: torch.Tensor | None = None,
        collect_slots: bool = False,
    ) -> tuple[torch.Tensor, list[int], int, list[torch.Tensor]]:
        """`compose_inputs` layout plus each unit's `[UNIT_SEP]` token index, suffix length, and
        (only when `collect_slots=True`) device-aligned `[M, H]` slot tensors per unit."""
        sep = self.unit_sep if unit_sep is None else unit_sep
        segs: list[Sequence[int] | torch.Tensor] = [self.sink_ids]
        sep_pos: list[int] = []
        u_slots: list[torch.Tensor] = []
        pos = len(self.sink_ids)
        for g in gists:
            if isinstance(g, GistUnit):  # slice BEFORE dequantizing / upcasting
                x = g.slots(use_int8=use_int8, prefix_k=prefix_k, slot_indices=slot_indices)
            else:
                x = select_slots(g, prefix_k=prefix_k, slot_indices=slot_indices)
            x_dev = x.to(self.device, self.dtype)
            if collect_slots:
                u_slots.append(x_dev.float())
            pos += int(x_dev.shape[0])
            sep_pos.append(pos)
            pos += int(sep.shape[0])
            segs += [x_dev, sep]
        suffix = self.token_ids(query_suffix) if isinstance(query_suffix, str) else list(query_suffix)
        segs.append(suffix)
        if extra_tail is not None:
            segs.append(extra_tail)
        return self.compose_embeds(segs), sep_pos, len(suffix), u_slots

    def score_frontier_units(
        self,
        gists: Sequence[GistUnit | torch.Tensor],
        query_suffix: str | Sequence[int],
        *,
        prefix_k: int = 8,
        slot_indices: Sequence[int] | None = None,
        use_int8: bool = True,
        unit_sep: torch.Tensor | None = None,
        two_hop_latent: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Non-autoregressive 2-step KV-cached latent-hop + slot-attentive joint-frontier rerank.

        On frozen banks (zero input grad), Pass 1 runs `[sink, u0..u_{N-1}, query, <HOP1_Q>]` with
        `no_grad()` + `use_cache=True`, then Pass 2 projects `h_hop1` onto `embed_rms` and runs only
        `K` `<HOP2_Q>` tokens against `past_key_values` (with gradients enabled during training!) so
        all reader layers attend from the resolved hop-1 bridge across every unit's individual slots.
        When `gists` carry autograd graphs (Stage-2 encoder fine-tune) or `two_hop_latent=False`,
        runs a single-pass trunk forward compatible with gradient checkpointing.
        Returns `(unit_logits [N], scalar suff_logit)`."""
        if self.pointer_head is None:
            raise ValueError("pointer head disabled; construct GistMemory(enable_pointer_head=True)")
        if len(gists) < 1:
            raise ValueError("score_frontier_units needs at least one gist")
        ph = self.pointer_head
        x, sep_pos, n_suffix, u_slots_list = self._compose_reader(
            gists, query_suffix, prefix_k=prefix_k, slot_indices=slot_indices, use_int8=use_int8,
            unit_sep=unit_sep, extra_tail=ph.query_tokens, collect_slots=True)
        if n_suffix == 0:
            raise ValueError("query suffix must be non-empty")
        u_slots = torch.stack(u_slots_list, dim=0)  # [N, M, H]
        gists_need_grad = any(torch.is_tensor(g) and g.requires_grad for g in gists)
        use_two_hop = bool(two_hop_latent) and not gists_need_grad
        with self.lora_enabled(False), fused_sdpa(self.device):
            if use_two_hop:
                with self._eval_mode():
                    with torch.no_grad():
                        out1 = self.model.model(inputs_embeds=x.detach(), use_cache=True)
                        hs1 = out1.last_hidden_state[0]
                        pkv = out1.past_key_values
                        h_units = hs1[torch.tensor(sep_pos, dtype=torch.long, device=hs1.device)]
                        h_hop1 = hs1[-ph.n_query_tokens:]
                    hop2_in = ph.make_hop2_inputs(h_hop1).to(self.dtype)
                    hs2 = self.model.model(
                        inputs_embeds=hop2_in, past_key_values=pkv, use_cache=False
                    ).last_hidden_state[0]
                h_queries = torch.cat([h_hop1, hs2], dim=0)
            else:
                hs = self.model.model(inputs_embeds=x, use_cache=False).last_hidden_state[0]
                h_units = hs[torch.tensor(sep_pos, dtype=torch.long, device=hs.device)]
                h_queries = hs[-ph.n_query_tokens:]
        return ph(h_queries, h_units, u_slots)

    def reader_forward(self, inputs_embeds: torch.Tensor, *, logits_to_keep: int = 1) -> torch.Tensor:
        with self.lora_enabled(False), fused_sdpa(self.device):
            return self.model(inputs_embeds=inputs_embeds, use_cache=False, logits_to_keep=logits_to_keep).logits

    def read(self, gists: Sequence[GistUnit | torch.Tensor], query_suffix: str, **kw: Any) -> torch.Tensor:
        """Last-position reader logits for composed gists (empty gists = memory_off)."""
        return self.reader_forward(self.compose_inputs(gists, query_suffix, **kw))

    def target_loss(self, prefix_embeds: torch.Tensor, target_ids: Sequence[int]) -> torch.Tensor:
        """Teacher-forced CE of `target_ids` after `prefix_embeds` through the frozen reader."""
        n = len(target_ids)
        if n == 0:
            raise ValueError("empty target")
        full = torch.cat([prefix_embeds, self.embed_ids(target_ids).unsqueeze(0)], dim=1)
        logits = self.reader_forward(full, logits_to_keep=n + 1)[:, :-1]
        tgt = torch.tensor(list(target_ids), dtype=torch.long, device=self.device)
        return F.cross_entropy(logits[0].float(), tgt)

    def greedy_decode(
        self,
        inputs_embeds: torch.Tensor,
        *,
        max_new_tokens: int = 12,
        check_every: int = 4,
        checkpoint_fn: Callable[[], None] | None = None,
        return_meta: bool = False,
    ) -> list[int] | tuple[list[int], dict[str, Any]]:
        """EOS-aware chunked greedy decode (at most one tiny host sync per `check_every` tokens,
        zero per-token `.item()` syncs), stopping early on `self.stop_ids` and optionally checking
        `checkpoint_fn()` between chunks."""
        cap = max(1, int(max_new_tokens))
        chunk = max(1, int(check_every))
        out_ids: list[int] = []
        n_gen = 0
        hit_eos = False
        with torch.inference_mode(), self._eval_mode(), self.lora_enabled(False), fused_sdpa(self.device):
            out = self.model(inputs_embeds=inputs_embeds, use_cache=True, logits_to_keep=1)
            nxt = out.logits[:, -1].argmax(dim=-1)
            buf: list[torch.Tensor] = [nxt]
            n_gen = 1
            while True:
                if len(buf) >= chunk or n_gen >= cap:
                    vals = torch.cat(buf).tolist()
                    buf.clear()
                    for t in vals:
                        if t in self.stop_ids:
                            hit_eos = True
                            break
                        out_ids.append(int(t))
                    if hit_eos or n_gen >= cap:
                        break
                    if checkpoint_fn is not None:
                        checkpoint_fn()
                out = self.model(input_ids=nxt.view(1, 1), past_key_values=out.past_key_values, use_cache=True)
                nxt = out.logits[:, -1].argmax(dim=-1)
                buf.append(nxt)
                n_gen += 1
        if return_meta:
            return out_ids, {"generated_tokens": n_gen, "hit_eos": hit_eos,
                             "stop_reason": "eos" if hit_eos else "max_new_tokens"}
        return out_ids

    # ------------------------------------------------------------------ adapter persistence

    def geometry(self) -> dict[str, Any]:
        cfg = self.model.config
        geo = {"hidden_size": self.hidden_size, "n_layers": int(cfg.num_hidden_layers),
               "vocab_size": int(cfg.vocab_size), "n_slots": self.n_slots, "r": self.r,
               "alpha": self.alpha, "targets": list(self.targets), "proj_rank": self.projector.rank}
        if (ph := self.pointer_head) is not None:
            geo["pointer_version"] = 2
            geo["pointer_rank"] = ph.rank
            geo["pointer_queries"] = ph.n_query_tokens
            geo["pointer_heads"] = ph.n_heads
            geo["pointer_layers"] = len(ph.blocks)
        return geo

    def adapter_state(self) -> dict[str, torch.Tensor]:
        st: dict[str, torch.Tensor] = {}
        for name, m in self.lora.items():
            st[f"lora.{name}.A"], st[f"lora.{name}.B"] = m.lora_A, m.lora_B
        st["mem_queries"], st["unit_sep"] = self.mem_queries, self.unit_sep
        p = self.projector
        st["proj.down"], st["proj.up"], st["proj.bias"], st["proj.gain"] = p.down, p.up, p.bias, p.gain
        if (ph := self.pointer_head) is not None:
            for pname, pval in ph.named_parameters():
                st[f"ptr.{pname}"] = pval
        return {k: v.detach() for k, v in st.items()}

    def adapter_sha256(self) -> str:
        return tensors_sha256(self.adapter_state())

    def save_adapter(self, path: str | Path) -> dict[str, Any]:
        st = self.adapter_state()
        sha = tensors_sha256(st)
        meta = {"codec": GIST_CODEC, "model_fingerprint": self.fingerprint,
                "geometry": json.dumps(self.geometry(), sort_keys=True), "adapter_sha256": sha}
        size = _atomic_save(st, Path(path), meta)
        return {"path": str(path), "bytes_on_disk": size, "adapter_sha256": sha}

    def load_adapter(self, path: str | Path) -> str:
        """Verify fingerprint, geometry, tensor set/shapes and content hash; then copy in place."""
        meta, tensors = _read_safetensors(Path(path))
        if meta.get("codec") != GIST_CODEC:
            raise BankIntegrityError(f"unexpected adapter codec {meta.get('codec')!r}")
        if meta.get("model_fingerprint") != self.fingerprint:
            raise ModelFingerprintMismatch("adapter was trained under a different model fingerprint")
        if json.loads(meta.get("geometry", "{}")) != json.loads(json.dumps(self.geometry())):
            raise GeometryMismatch("adapter geometry does not match this model/memory")
        cur = self.adapter_state()
        if set(tensors) != set(cur):
            raise GeometryMismatch("adapter tensor set does not match")
        for k, v in tensors.items():
            if tuple(v.shape) != tuple(cur[k].shape) or v.dtype != torch.float32:
                raise GeometryMismatch(f"adapter tensor {k} has wrong shape/dtype")
        sha = tensors_sha256(tensors)
        if sha != meta.get("adapter_sha256"):
            raise BankIntegrityError("adapter content hash mismatch")
        with torch.no_grad():
            for k, v in tensors.items():
                cur[k].copy_(v.to(cur[k].device))
        return sha


# --------------------------------------------------------------------------- gist trees (Sprint H)


@dataclass(frozen=True)
class GistTree:
    """Bottom-up rollup levels: `levels[0]` = leaves; node `i` of level `l` summarizes nodes
    `[i * fanout, (i + 1) * fanout)` of level `l - 1`."""

    levels: tuple[tuple[GistUnit, ...], ...]
    fanout: int
    prefix_k: int

    def children_of(self, level: int, index: int) -> tuple[int, ...]:
        if not 0 <= level < len(self.levels) or not 0 <= index < len(self.levels[level]):
            raise IndexError(f"no node ({level}, {index})")
        if level == 0:
            return ()
        start = index * self.fanout
        return tuple(range(start, min(start + self.fanout, len(self.levels[level - 1]))))

    def top_compression_ratio(self) -> float:
        """Raw leaf tokens per top-level reader position (`len(top) * prefix_k`)."""
        return sum(u.n_raw_tokens for u in self.levels[0]) / (len(self.levels[-1]) * self.prefix_k)

    def route_beam(
        self,
        gm: GistMemory,
        query_suffix: str | Sequence[int],
        *,
        beam_width: int = 2,
        prefix_k: int | None = None,
        use_int8: bool = True,
    ) -> dict[str, Any]:
        """Top-down O(log N) infinite-context latent beam routing over the rollup tree.

        At each level from root down to leaves, scores ONLY the active frontier nodes via ONE
        non-autoregressive `gm.score_frontier_units` pass (bounded by `<= max(fanout, beam_width *
        fanout)` nodes regardless of total corpus size) and expands the top `beam_width` parents."""
        if beam_width < 1:
            raise ValueError("beam_width must be >= 1")
        pk = self.prefix_k if prefix_k is None else int(prefix_k)
        active = list(range(len(self.levels[-1])))
        max_nodes = 0
        trace: list[dict[str, Any]] = []
        leaf_scores: list[float] = []
        suff_logit = 0.0
        with torch.inference_mode(), gm._eval_mode():
            for lv in range(len(self.levels) - 1, -1, -1):
                nodes = [self.levels[lv][i] for i in active]
                max_nodes = max(max_nodes, len(nodes))
                ul, sl = gm.score_frontier_units(nodes, query_suffix, prefix_k=pk, use_int8=use_int8)
                scores = ul.detach().float().cpu().tolist()
                suff_logit = float(sl.detach().float())
                order = sorted(range(len(active)), key=lambda j: (-scores[j], active[j]))
                trace.append({"level": lv, "n_scored": len(active),
                              "top_nodes": [active[j] for j in order[:beam_width]]})
                if lv == 0:
                    active = [active[j] for j in order]
                    leaf_scores = [scores[j] for j in order]
                else:
                    chosen = [active[j] for j in order[:beam_width]]
                    nxt: list[int] = []
                    for parent_idx in chosen:
                        nxt.extend(self.children_of(lv, parent_idx))
                    active = nxt
        return {
            "leaf_indices": active,
            "leaf_scores": leaf_scores,
            "suff_logit": suff_logit,
            "levels_traversed": len(self.levels),
            "max_frontier_nodes": max_nodes,
            "trace": trace,
        }


class GistFrontierReranker:
    """Thin non-autoregressive frontier reranker plugging `GistMemory(enable_pointer_head=True)`
    into any verified-pointer orientation pipeline (`Atlas.orient` -> rerank -> harness opens
    raw files directly; never reads raw files)."""

    def __init__(self, gm: GistMemory, bank: dict[Any, GistUnit], *, prefix_k: int = 8, use_int8: bool = True) -> None:
        if gm.pointer_head is None:
            raise ValueError("GistFrontierReranker requires GistMemory(enable_pointer_head=True)")
        self.gm = gm
        self.bank = bank
        self.prefix_k = int(prefix_k)
        self.use_int8 = bool(use_int8)

    def rerank(
        self,
        pointers: Sequence[Any],
        query_suffix: str | Sequence[int],
        *,
        top_k: int | None = None,
        key_fn: Callable[[Any], Any] | None = None,
    ) -> tuple[list[Any], list[float], float]:
        """Score candidate pointers whose keys exist in `self.bank` in ONE trunk forward.
        Returns `(reranked_pointers, scores, suff_prob)` preserving exact verified pointer objects."""
        if not pointers:
            return [], [], 0.0
        kfn = (lambda p: p.unit_id) if key_fn is None else key_fn
        present_idx: list[int] = []
        gists: list[GistUnit] = []
        missing_idx: list[int] = []
        for i, ptr in enumerate(pointers):
            g = self.bank.get(kfn(ptr))
            if g is not None:
                present_idx.append(i)
                gists.append(g)
            else:
                missing_idx.append(i)
        if not gists:
            cap = len(pointers) if top_k is None else min(len(pointers), int(top_k))
            return list(pointers[:cap]), [0.0] * cap, 0.0
        with torch.inference_mode(), self.gm._eval_mode():
            ul, sl = self.gm.score_frontier_units(gists, query_suffix, prefix_k=self.prefix_k,
                                                  use_int8=self.use_int8)
        scores = ul.detach().float().cpu().tolist()
        suff_prob = float(torch.sigmoid(sl.detach().float()))
        order = sorted(range(len(present_idx)), key=lambda j: (-scores[j], present_idx[j]))
        out_ptrs = [pointers[present_idx[j]] for j in order] + [pointers[i] for i in missing_idx]
        out_scores = [float(scores[j]) for j in order] + [float("-inf")] * len(missing_idx)
        if top_k is not None:
            cap = max(0, int(top_k))
            return out_ptrs[:cap], out_scores[:cap], suff_prob
        return out_ptrs, out_scores, suff_prob


def build_gist_tree(
    gm: GistMemory,
    leaves: Sequence[GistUnit],
    *,
    fanout: int = 16,
    prefix_k: int = 16,
    use_int8: bool = True,
    keep_bf16: bool = False,
    max_levels: int = 6,
    batch_size: int = 4,
    insert_sep: bool = False,
) -> GistTree:
    """Roll consecutive chunks of `fanout` nodes up level by level until the top level has
    `<= fanout` nodes (or `max_levels` levels, leaves included). Each encoder call batches up to
    `batch_size` parents; every row sees at most `fanout * (prefix_k + int(insert_sep)) + gm.n_slots`
    positions regardless of corpus size."""
    if not leaves:
        raise ValueError("need at least one leaf")
    if fanout < 2 or max_levels < 1 or batch_size < 1 or not 1 <= prefix_k <= gm.n_slots:
        raise ValueError(f"need fanout >= 2, max_levels >= 1, batch_size >= 1, 1 <= prefix_k <= {gm.n_slots}")
    levels: list[tuple[GistUnit, ...]] = [tuple(leaves)]
    while len(levels[-1]) > fanout and len(levels) < max_levels:
        below = levels[-1]
        groups = [below[i : i + fanout] for i in range(0, len(below), fanout)]
        parents: list[GistUnit] = []
        for b in range(0, len(groups), batch_size):
            parents += gm.encode_rollups(groups[b : b + batch_size], prefix_k=prefix_k, use_int8=use_int8,
                                         keep_bf16=keep_bf16, insert_sep=insert_sep)
        levels.append(tuple(parents))
    return GistTree(tuple(levels), int(fanout), int(prefix_k))
