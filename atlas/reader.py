"""Milestone 2: WSP-First Co-Evolved Local Latent Reader & Multi-Label Pointer Head.

Design invariants (per DESIGN.md):
  1. Matched-layer WSP projection:
       - Layer 0 (`inject_layer == 0`): closed-form WSP Ridge maps multivector unit codes
         vec(E_j) directly onto Qwen3-4B's layer-0 token embedding manifold (`inputs_embeds`),
         with K_u=4 soft tokens per separately addressable unit slot.
       - Mid-layer (`inject_layer > 0`): extracts and injects at the exact same layer L.
  2. Separately addressable unit slots: each candidate unit j keeps its own `<Uj>` slot span.
  3. Multi-label sigmoid pointer head + separate insufficiency head strictly OUTSIDE
     free-text generation (pointers are never generated as text tokens).
  4. Optional targeted WSP low-rank attention adapters (rank-r Delta_Q, Delta_V on early
     transformer layers) so Qwen3-4B actively routes signal out of the latent slots.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .wsp import WspLinearProjector

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


@dataclass(frozen=True)
class LatentReadResult:
    orientation_text: str
    pointer_probs: tuple[float, ...]
    insufficiency_prob: float
    latency_ms: float


def flatten_unit_codes(mv: np.ndarray, *, max_codes: int = 2) -> np.ndarray:
    """Deterministic fixed-width layout vec(E_i) in R^{max_codes * d} for WSP bridge."""
    arr = np.asarray(mv, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    m, d = arr.shape
    out = np.zeros((max_codes, d), dtype=np.float32)
    if m >= max_codes:
        sel = np.linspace(0, m - 1, max_codes, dtype=int)
        out[:] = arr[sel]
    else:
        out[:m] = arr
        out[m:] = arr.mean(axis=0, keepdims=True)
    return out.reshape(-1)


class LowRankLinearAdapter:
    """Compact rank-r residual adapter Delta_W = (scale/r) * (B @ A) hooked onto an nn.Linear."""

    def __init__(self, linear: Any, rank: int = 8, alpha: float = 16.0, seed: int = 7) -> None:
        import torch
        import torch.nn as nn

        out_f, in_f = linear.weight.shape
        gen = torch.Generator().manual_seed(seed)
        self.A = nn.Parameter(torch.empty((rank, in_f), dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros((out_f, rank), dtype=torch.float32))
        nn.init.normal_(self.A, std=0.02, generator=gen)
        self.scale = float(alpha / rank)
        self._linear = linear
        self._handle: Any = None

    def parameters(self) -> list[Any]:
        return [self.A, self.B]

    def to(self, device: str) -> "LowRankLinearAdapter":
        self.A.data = self.A.data.to(device)
        self.B.data = self.B.data.to(device)
        return self

    def attach(self) -> None:
        if self._handle is not None:
            return
        import torch.nn.functional as F

        def _hook(module, args, output):
            x = args[0].float()
            delta = F.linear(F.linear(x, self.A), self.B) * self.scale
            return output + delta.to(dtype=output.dtype)

        self._handle = self._linear.register_forward_hook(_hook)

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class WspLatentBridge:
    """Matched-layer WSP bridge + multi-label pointer head + optional WSP attention adapters."""

    def __init__(
        self,
        in_dim: int,
        lm_dim: int,
        *,
        inject_layer: int = 0,
        slots_per_unit: int = 4,
        seed: int = 20261202,
    ) -> None:
        import torch
        import torch.nn as nn

        self.in_dim = int(in_dim)
        self.lm_dim = int(lm_dim)
        self.inject_layer = int(inject_layer)
        self.slots_per_unit = int(slots_per_unit)

        gen = torch.Generator().manual_seed(seed)
        self.unit_proj = nn.Linear(self.in_dim, self.slots_per_unit * self.lm_dim)
        nn.init.normal_(self.unit_proj.weight, std=0.02, generator=gen)
        nn.init.zeros_(self.unit_proj.bias)

        # Multi-label pointer head (independent sigmoid per candidate unit)
        self.ptr_q = nn.Linear(self.lm_dim, 256, bias=False)
        self.ptr_k = nn.Linear(self.in_dim, 256, bias=False)
        self.ptr_bias = nn.Parameter(torch.zeros(1))

        # Separate insufficiency / need-more-evidence head
        self.insuff_head = nn.Linear(self.lm_dim, 1)

        # Optional targeted WSP attention adapters attached to model layers
        self.adapters: list[LowRankLinearAdapter] = []

    def to(self, device: str) -> "WspLatentBridge":
        self.unit_proj.to(device)
        self.ptr_q.to(device)
        self.ptr_k.to(device)
        self.ptr_bias.data = self.ptr_bias.data.to(device)
        self.insuff_head.to(device)
        for ad in self.adapters:
            ad.to(device)
        return self

    def attach_attention_adapters(
        self, model: Any, *, layers: Sequence[int] = tuple(range(0, 16)), rank: int = 8, device: str = "cuda"
    ) -> None:
        """Attach lightweight rank-r Q/V attention adapters so Qwen attends to latent slots."""
        self.detach_attention_adapters()
        self.adapters = []
        for idx, l_i in enumerate(layers):
            layer = model.model.layers[l_i]
            for proj_name in ("q_proj", "v_proj"):
                lin = getattr(layer.self_attn, proj_name)
                ad = LowRankLinearAdapter(lin, rank=rank, alpha=16.0, seed=100 + idx).to(device)
                ad.attach()
                self.adapters.append(ad)

    def detach_attention_adapters(self) -> None:
        for ad in self.adapters:
            ad.detach()

    def trainable_parameters(self) -> list[Any]:
        params = (
            list(self.unit_proj.parameters())
            + list(self.ptr_q.parameters())
            + list(self.ptr_k.parameters())
            + [self.ptr_bias]
            + list(self.insuff_head.parameters())
        )
        for ad in self.adapters:
            params.extend(ad.parameters())
        return params

    def init_from_wsp_ridge(
        self, X_codes: np.ndarray, H_target: np.ndarray, *, lam: float = 20.0
    ) -> WspLinearProjector:
        """Closed-form WSP ridge initialization strictly matched to `inject_layer`."""
        import torch

        proj = WspLinearProjector.fit_ridge(X_codes, H_target, lam=lam)
        with torch.no_grad():
            W_t = torch.from_numpy(proj.weight.T.copy())
            b_t = torch.from_numpy((proj.y_mean - proj.x_mean @ proj.weight).copy())
            self.unit_proj.weight.copy_(W_t.to(self.unit_proj.weight.dtype))
            self.unit_proj.bias.copy_(b_t.to(self.unit_proj.bias.dtype))
        return proj

    def project_units(self, unit_codes: Any) -> Any:
        out = self.unit_proj(unit_codes)
        return out.view(unit_codes.shape[0] * self.slots_per_unit, self.lm_dim)

    def score_pointers(self, h_read: Any, unit_codes: Any) -> tuple[Any, Any]:
        q = self.ptr_q(h_read)
        k = self.ptr_k(unit_codes)
        logits = (k @ q) / (256.0 ** 0.5) + self.ptr_bias
        insuff = self.insuff_head(h_read).squeeze(-1)
        return logits, insuff

    def save(self, path: str | Path) -> None:
        import torch

        torch.save(
            {
                "in_dim": self.in_dim,
                "lm_dim": self.lm_dim,
                "inject_layer": self.inject_layer,
                "slots_per_unit": self.slots_per_unit,
                "unit_proj": self.unit_proj.state_dict(),
                "ptr_q": self.ptr_q.state_dict(),
                "ptr_k": self.ptr_k.state_dict(),
                "ptr_bias": self.ptr_bias.detach().cpu(),
                "insuff_head": self.insuff_head.state_dict(),
                "adapters": [(ad.A.detach().cpu(), ad.B.detach().cpu(), ad.scale) for ad in self.adapters],
            },
            Path(path),
        )


def extract_matched_layer_anchors(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    *,
    layer_idx: int = 0,
    n_anchors: int = 4,
    max_length: int = 256,
    device: str = "cuda",
) -> np.ndarray:
    """Extract matched target vectors at `layer_idx`.

    - For `layer_idx == 0`: divides token embeddings into `n_anchors` contiguous spans
      and averages each span directly in Qwen3-4B's input embedding space (`inputs_embeds`).
    - For `layer_idx > 0`: extracts `n_anchors` hidden states from `hidden_states[layer_idx]`.
    """
    import torch

    out_rows: list[np.ndarray] = []
    model.eval()
    emb_layer = model.get_input_embeddings()
    with torch.no_grad():
        for txt in texts:
            if layer_idx == 0:
                ids = tokenizer(
                    txt[:900], truncation=True, max_length=max_length, add_special_tokens=False, return_tensors="pt"
                )["input_ids"].to(device)
                e = emb_layer(ids)[0].float()  # [T, lm_dim]
                T = e.shape[0]
                if T == 0:
                    vecs = np.zeros((n_anchors, e.shape[1]), dtype=np.float32)
                else:
                    edges = np.linspace(0, T, n_anchors + 1, dtype=int)
                    spans = []
                    for a, b in zip(edges[:-1], edges[1:]):
                        if b <= a:
                            b = min(a + 1, T)
                            a = max(0, b - 1)
                        spans.append(e[a:b].mean(dim=0).cpu().numpy())
                    vecs = np.stack(spans, axis=0)
                out_rows.append(vecs.reshape(-1))
            else:
                prompt = f"[UNIT] {txt[:900]} [/UNIT]"
                enc = tokenizer(prompt, truncation=True, max_length=max_length, return_tensors="pt").to(device)
                res = model(**enc, output_hidden_states=True, use_cache=False)
                hs = res.hidden_states[layer_idx][0]
                T = hs.shape[0]
                pos = np.linspace(max(1, T // 2), T - 1, n_anchors, dtype=int)
                out_rows.append(hs[pos].float().cpu().numpy().reshape(-1))
    return np.stack(out_rows, axis=0).astype(np.float32)


def build_slot_prompt_embeddings(
    model: Any,
    tokenizer: Any,
    bridge: WspLatentBridge,
    query: str,
    unit_codes_t: Any,
    *,
    target_suffix: str = "",
    device: str = "cuda",
) -> tuple[Any, Any, int]:
    """Assemble layer-0 `inputs_embeds` with separately addressable unit slots `<U0>..<UK-1>`.

    Returns `(inputs_embeds [1, T, lm_dim], target_ids [1, T_tgt], prompt_len)`.
    """
    import torch

    K = unit_codes_t.shape[0]
    S = bridge.slots_per_unit
    emb_layer = model.get_input_embeddings()
    model_dtype = next(model.parameters()).dtype

    chunks: list[Any] = []

    def _tok_emb(s: str) -> Any:
        ids = tokenizer.encode(s, add_special_tokens=False)
        t = torch.tensor([ids], dtype=torch.long, device=device)
        return emb_layer(t)  # [1, L, lm_dim]

    chunks.append(_tok_emb("Memory slots:\n"))
    slot_vecs = bridge.project_units(unit_codes_t).view(K, S, bridge.lm_dim).to(device=device, dtype=model_dtype)
    for j in range(K):
        chunks.append(_tok_emb(f" <U{j}>"))
        chunks.append(slot_vecs[j : j + 1])  # [1, S, lm_dim]
    chunks.append(_tok_emb(f"\nQuestion: {query}\nAnswer:"))

    prompt_emb = torch.cat(chunks, dim=1)
    prompt_len = int(prompt_emb.shape[1])

    if target_suffix:
        tgt_ids = tokenizer.encode(target_suffix, add_special_tokens=False)
        tgt_t = torch.tensor([tgt_ids], dtype=torch.long, device=device)
        tgt_emb = emb_layer(tgt_t)
        full_emb = torch.cat([prompt_emb, tgt_emb], dim=1)
        return full_emb, tgt_t, prompt_len
    return prompt_emb, None, prompt_len


def run_injected_forward(
    model: Any,
    tokenizer: Any,
    bridge: WspLatentBridge,
    query: str,
    unit_codes: np.ndarray,
    *,
    max_new_tokens: int = 24,
    device: str = "cuda",
) -> tuple[str, np.ndarray, float]:
    """Run local Qwen3-4B conditioned strictly on latent unit slots (zero raw corpus text)."""
    import torch

    bridge_dev = next(bridge.unit_proj.parameters()).device
    codes_t = torch.from_numpy(unit_codes.astype(np.float32)).to(bridge_dev)
    prompt_emb, _, prompt_len = build_slot_prompt_embeddings(
        model, tokenizer, bridge, query, codes_t, device=device
    )

    last_h: dict[str, Any] = {}

    def _final_hook(module, args, output):
        if "h" not in last_h:
            h = output[0] if isinstance(output, tuple) else output
            last_h["h"] = h[0, -1, :].detach().float()

    h2 = model.model.norm.register_forward_hook(_final_hook)
    try:
        with torch.no_grad():
            out = model.generate(
                inputs_embeds=prompt_emb,
                attention_mask=torch.ones((1, prompt_len), dtype=torch.long, device=device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
    finally:
        h2.remove()

    gen = tokenizer.decode(out[0], skip_special_tokens=True).strip()
    with torch.no_grad():
        p_logits, i_logit = bridge.score_pointers(last_h["h"].to(bridge_dev), codes_t)
        p_probs = torch.sigmoid(p_logits).cpu().numpy()
        i_prob = float(torch.sigmoid(i_logit).item())
    return gen, p_probs, i_prob
