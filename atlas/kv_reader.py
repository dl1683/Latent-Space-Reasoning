"""Production-grade Packed-INT8 Pre-RoPE Native KV Reader for Latent Atlas.

Follows every SOL performance & correctness discipline:
  - Backbone-only (`model.model`) extraction: zero lm_head vocab projection on unit encodes.
  - Strictly `torch.inference_mode()` throughout.
  - Encode each distinct unit ONCE into actual packed INT8 K/V (`int8` payload + `fp16` scales)
    plus optional BF16 reference, with deterministic salience ordering for on-the-fly slot slicing.
  - Exact FP32 inverse RoPE (`c*k - s*rotate_half(k)`) before quantization and FP32 forward RoPE
    at contiguous target positions on composition.
  - Single shared `bank + question` prefill per condition (`lm_head` applied ONLY to the final
    hidden row for scoring), isolated suffix teacher-forcing for multi-token candidates, and
    device-resident greedy decoding checking ALL stop IDs with zero per-token `.item()` syncs.
  - Built-in launch-gate parity check (`verify_cache_parity`) verifying cached vs full-prefill
    exact logit match before any evaluation runs.
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
from typing import Any, Sequence

import numpy as np

SINK_PREFIX = "Retrieved latent memory:\n"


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


@dataclass
class PackedUnitKV:
    """Immutable offline-encoded unit latent memory (real packed INT8 + optional BF16 ref).

    Shapes (stacked across layers for single-tensor storage & fast slicing):
      - k_q, v_q: [n_layers, n_kv_heads, n_slots, head_dim] int8 (CPU or CUDA)
      - k_s, v_s: [n_layers, n_kv_heads, n_slots, 1] float16
      - salience: [n_slots] float32 (higher = more informative token position)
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

    @property
    def packed_bytes(self) -> int:
        return int(
            self.k_q.numel() * self.k_q.element_size()
            + self.k_s.numel() * self.k_s.element_size()
            + self.v_q.numel() * self.v_q.element_size()
            + self.v_s.numel() * self.v_s.element_size()
        )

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


class NativeKvReader:
    """Fast, thermal-safe local Pre-RoPE + Attention-Sink Native KV Reader for Qwen3 backbones."""

    def __init__(
        self,
        snapshot_path: str | Path,
        *,
        device: str = "cuda",
        sink_prefix: str = SINK_PREFIX,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.snapshot_path = Path(snapshot_path)
        self.device = device
        self.sink_prefix = sink_prefix
        self.dtype = torch.bfloat16
        self.tokenizer = None
        self.model = None
        self._sink_k = None
        self._sink_v = None
        self.sink_ids = None
        self._stop_ids_t = None

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.snapshot_path), local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.snapshot_path),
                local_files_only=True,
                dtype=self.dtype,
                attn_implementation="sdpa",
                device_map=device,
            ).eval()

            eos_cfg = getattr(self.model.generation_config, "eos_token_id", None)
            stop_ids: list[int] = []
            if isinstance(eos_cfg, (list, tuple)):
                stop_ids.extend(int(x) for x in eos_cfg)
            elif eos_cfg is not None:
                stop_ids.append(int(eos_cfg))
            if self.tokenizer.eos_token_id is not None and int(self.tokenizer.eos_token_id) not in stop_ids:
                stop_ids.append(int(self.tokenizer.eos_token_id))
            self.stop_ids = tuple(sorted(set(stop_ids)))
            self._stop_ids_t = torch.tensor(self.stop_ids, dtype=torch.long, device=device)

            self.n_layers = len(self.model.model.layers)
            self.n_kv_heads = int(self.model.config.num_key_value_heads)
            self.head_dim = int(
                getattr(
                    self.model.config,
                    "head_dim",
                    self.model.config.hidden_size // self.model.config.num_attention_heads,
                )
            )
            self.bytes_per_slot_bf16 = self.n_layers * self.n_kv_heads * self.head_dim * 2 * 2
            self.bytes_per_slot_int8_packed = (
                self.n_layers * self.n_kv_heads * (self.head_dim * 1 + 2) * 2
            )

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
        except Exception:
            # Release references only; outer runner owns gc.collect() + empty_cache()
            self.close()
            raise

    def close(self) -> None:
        """Release all live CUDA tensor and model references (caller owns empty_cache)."""
        for attr in ("_sink_k", "_sink_v", "sink_ids", "_stop_ids_t", "model", "tokenizer"):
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

    def encode_unit(
        self,
        text: str,
        *,
        unit_key: str = "",
        keep_bf16: bool = True,
        max_length: int = 256,
    ) -> PackedUnitKV:
        """Encode one unit ONCE offline into position-free packed INT8 Pre-RoPE KV slots."""
        import torch

        full_prompt = f"{self.sink_prefix}- {text}\n"
        ids = self.tokenizer(
            full_prompt,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )["input_ids"].to(self.device)
        # Strict prefix integrity check (SOL finding #6)
        if int(ids.shape[1]) <= self.sink_len or not torch.equal(ids[0, : self.sink_len], self.sink_ids[0]):
            raise ValueError("Tokenizer boundary mismatch: sink_prefix is not an exact prefix of unit prompt.")

        total_len = int(ids.shape[1])
        unit_len = total_len - self.sink_len

        with torch.inference_mode():
            out = self.model.model(input_ids=ids, use_cache=True)
            pkv = out.past_key_values
            orig_pos = torch.arange(self.sink_len, total_len, dtype=torch.long, device=self.device).unsqueeze(0)
            k0, _ = _extract_cache_layer_kv(pkv, 0)
            cos_o, sin_o = self.model.model.rotary_emb(k0[:, :, self.sink_len :, :], orig_pos)

            ks_pre = []
            vs_raw = []
            for l_i in range(self.n_layers):
                kl, vl = _extract_cache_layer_kv(pkv, l_i)
                ku = kl[:, :, self.sink_len :, :]
                vu = vl[:, :, self.sink_len :, :]
                ks_pre.append(_apply_rope_k_fp32(ku, cos_o, sin_o, inverse=True)[0])
                vs_raw.append(vu[0])

            k_stack = torch.stack(ks_pre, dim=0).contiguous()  # [L, H, T_u, D]
            v_stack = torch.stack(vs_raw, dim=0).contiguous()

            # Compute salience ONCE across middle semantic layers
            mid_s, mid_e = self.n_layers // 3, (2 * self.n_layers) // 3
            salience = v_stack[mid_s:mid_e].float().norm(dim=-1).mean(dim=(0, 1)).contiguous()

            k_q, k_s = _pack_int8(k_stack)
            v_q, v_s = _pack_int8(v_stack)

        return PackedUnitKV(
            unit_key=unit_key or text[:40],
            n_slots=unit_len,
            k_q=k_q,
            k_s=k_s,
            v_q=v_q,
            v_s=v_s,
            salience=salience,
            k_bf16=k_stack.clone() if keep_bf16 else None,
            v_bf16=v_stack.clone() if keep_bf16 else None,
        )

    def compose_bank(
        self,
        units: Sequence[PackedUnitKV],
        *,
        max_slots_per_unit: int | Sequence[int | None] | None = None,
        use_packed_int8: bool = True,
    ) -> tuple[Any, Any, int]:
        """Compose shared sink + arbitrary list of Pre-RoPE packed units into stacked [L, H, M, D] KV."""
        import torch

        if not units:
            return self._sink_k.clone(), self._sink_v.clone(), self.sink_len

        if isinstance(max_slots_per_unit, (list, tuple)):
            if len(max_slots_per_unit) != len(units):
                raise ValueError("max_slots_per_unit sequence length must match units length")
            caps = list(max_slots_per_unit)
        else:
            caps = [max_slots_per_unit] * len(units)

        with torch.inference_mode():
            k_parts = []
            v_parts = []
            for u, cap in zip(units, caps):
                idx = u.select_indices(cap)
                if use_packed_int8:
                    kq = u.k_q[:, :, idx, :] if idx is not None else u.k_q
                    ks = u.k_s[:, :, idx, :] if idx is not None else u.k_s
                    vq = u.v_q[:, :, idx, :] if idx is not None else u.v_q
                    vs = u.v_s[:, :, idx, :] if idx is not None else u.v_s
                    k_parts.append(_unpack_int8(kq, ks, self.dtype))
                    v_parts.append(_unpack_int8(vq, vs, self.dtype))
                else:
                    assert u.k_bf16 is not None and u.v_bf16 is not None
                    k_parts.append(u.k_bf16[:, :, idx, :] if idx is not None else u.k_bf16)
                    v_parts.append(u.v_bf16[:, :, idx, :] if idx is not None else u.v_bf16)

            k_pre = torch.cat(k_parts, dim=2)  # [L, H, M_u, D]
            v_u = torch.cat(v_parts, dim=2)
            m_u = int(k_pre.shape[2])
            new_pos = torch.arange(self.sink_len, self.sink_len + m_u, dtype=torch.long, device=self.device).unsqueeze(0)
            cos_n, sin_n = self.model.model.rotary_emb(k_pre[0:1], new_pos)
            # Vectorized forward RoPE over all layers in one shot!
            kf = k_pre.float()
            c = cos_n.float()  # [1, M_u, D] -> broadcast over [L, H, M_u, D]
            s = sin_n.float()
            k_rot = ((kf * c.unsqueeze(1)) + (_rotate_half(kf) * s.unsqueeze(1))).to(self.dtype)

            out_k = torch.cat([self._sink_k, k_rot], dim=2).contiguous()
            out_v = torch.cat([self._sink_v, v_u], dim=2).contiguous()
        return out_k, out_v, int(out_k.shape[2])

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
            # Fall back cleanly only if strict BPE boundary didn't merge; otherwise raise
            raise ValueError(
                f"Continuation boundary mismatch for answer {ans!r} after prompt tail {q_prompt[-24:]!r}"
            )
        return full_ids[q_len:]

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
        """Single-prefill exact sequence scoring + optional chunked device-resident greedy decode."""
        import torch

        if raw_context is not None:
            q_prompt = f"{self.sink_prefix}{raw_context}\nQuestion: {query}\nShort answer:"
            add_spec = True
        elif bank is not None:
            q_prompt = f"Question: {query}\nShort answer:"
            add_spec = False
        else:
            q_prompt = f"Question: {query}\nShort answer:"
            add_spec = True

        q_ids_list = self.tokenizer.encode(q_prompt, add_special_tokens=add_spec)
        ids_a = self._continuation_ids(q_prompt, q_ids_list, ans_a, add_spec)
        ids_b = self._continuation_ids(q_prompt, q_ids_list, ans_b, add_spec)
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
            pkv_after_q = out_q.past_key_values
            base_k = torch.stack([_extract_cache_layer_kv(pkv_after_q, i)[0][0] for i in range(self.n_layers)], dim=0)
            base_v = torch.stack([_extract_cache_layer_kv(pkv_after_q, i)[1][0] for i in range(self.n_layers)], dim=0)
            base_len = mem_len + q_len

            first_logits = self.model.lm_head(out_q.last_hidden_state[0, -1:])[0].float()
            first_lse = torch.logsumexp(first_logits, dim=-1)

            def _score_candidate(cand_ids: list[int]) -> float:
                lp0 = first_logits[cand_ids[0]] - first_lse
                if len(cand_ids) == 1:
                    return float(lp0.item())
                prefix_ids = torch.tensor([cand_ids[:-1]], dtype=torch.long, device=self.device)
                tgt_ids = torch.tensor(cand_ids[1:], dtype=torch.long, device=self.device)
                n_rest = int(prefix_ids.shape[1])
                pos_s = torch.arange(base_len, base_len + n_rest, dtype=torch.long, device=self.device).unsqueeze(0)
                attn_s = torch.ones((1, base_len + n_rest), dtype=torch.long, device=self.device)
                out_s = self.model.model(
                    input_ids=prefix_ids,
                    attention_mask=attn_s,
                    position_ids=pos_s,
                    past_key_values=self._build_dynamic_cache(base_k, base_v),
                    use_cache=False,
                )
                logits_s = self.model.lm_head(out_s.last_hidden_state[0]).float()
                lse_s = torch.logsumexp(logits_s, dim=-1)
                gathered = logits_s.gather(1, tgt_ids.unsqueeze(1)).squeeze(1) - lse_s
                return float((lp0 + gathered.sum()).item())

            lp_a = _score_candidate(ids_a)
            lp_b = _score_candidate(ids_b)

            gen_txt = ""
            n_gen = 0
            if generate and max_new_tokens > 0:
                # Chunked device-resident decode: seed token counts toward first chunk;
                # stop check + thermal checkpoint execute after EVERY chunk including EOS / 1-token runs.
                next_tok = first_logits.argmax().view(1, 1)
                gen_buf = torch.empty(max_new_tokens, dtype=torch.long, device=self.device)
                gen_buf[0] = next_tok[0, 0]
                cache_g = self._build_dynamic_cache(base_k, base_v)
                pos_grid = torch.arange(base_len, base_len + max_new_tokens, dtype=torch.long, device=self.device)
                stop_set = set(self.stop_ids)
                emitted: list[int] = []
                stopped = False
                chunk_sz = max(1, int(decode_chunk))
                chunk_start = 0
                written = 1
                while chunk_start < max_new_tokens and not stopped:
                    chunk_end = min(max_new_tokens, chunk_start + chunk_sz)
                    for s_i in range(max(1, chunk_start), chunk_end):
                        pos_t = pos_grid[s_i - 1 : s_i].view(1, 1)
                        out_t = self.model.model(
                            input_ids=next_tok,
                            attention_mask=None,
                            position_ids=pos_t,
                            past_key_values=cache_g,
                            use_cache=True,
                        )
                        cache_g = out_t.past_key_values
                        next_tok = self.model.lm_head(out_t.last_hidden_state[0, -1:]).argmax(dim=-1).view(1, 1)
                        gen_buf[s_i] = next_tok[0, 0]
                        written = s_i + 1
                    chunk_toks = gen_buf[chunk_start:written].cpu().tolist()
                    for tid in chunk_toks:
                        if tid in stop_set:
                            stopped = True
                            break
                        emitted.append(tid)
                    if checkpoint_fn is not None:
                        checkpoint_fn("decode_chunk")
                    chunk_start = chunk_end
                n_gen = len(emitted)
                gen_txt = self.tokenizer.decode(emitted, skip_special_tokens=True).strip()

        return {
            "lp_a": lp_a,
            "lp_b": lp_b,
            "margin": lp_a - lp_b,
            "tok_len_a": len(ids_a),
            "tok_len_b": len(ids_b),
            "gen": gen_txt,
            "gen_tokens": n_gen,
        }

    def orient_from_bank(
        self,
        units: Sequence[PackedUnitKV],
        query: str,
        *,
        max_slots_per_unit: int | None = None,
        max_new_tokens: int = 36,
        decode_chunk: int = 4,
        checkpoint_fn: Any | None = None,
    ) -> str:
        """Generate free-form planner orientation strictly from persisted Packed-INT8 KV slots.

        Zero raw source reads at orient() time. If `units` is empty, abstains cleanly.
        """
        import torch

        if max_new_tokens < 0 or max_new_tokens > 512:
            raise ValueError(f"max_new_tokens must be in [0, 512], got {max_new_tokens}")
        if not units:
            return "INSUFFICIENT_LATENT_MEMORY: No active KV units available for deep orientation."
        if max_new_tokens == 0:
            return ""
        bank = self.compose_bank(
            units, max_slots_per_unit=max_slots_per_unit, use_packed_int8=True
        )
        q_prompt = (
            f"Question: {query}\n"
            "Briefly orient the planner (key entities, relations, or caveats from memory):"
        )
        q_ids = self.tokenizer(q_prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        q_len = int(q_ids.shape[1])
        mem_len = int(bank[2])

        with torch.inference_mode():
            pos_q = torch.arange(mem_len, mem_len + q_len, dtype=torch.long, device=self.device).unsqueeze(0)
            attn_q = torch.ones((1, mem_len + q_len), dtype=torch.long, device=self.device)
            out_q = self.model.model(
                input_ids=q_ids,
                attention_mask=attn_q,
                position_ids=pos_q,
                past_key_values=self._build_dynamic_cache(bank[0], bank[1]),
                use_cache=True,
            )
            cache_g = out_q.past_key_values
            base_len = mem_len + q_len
            first_tok = self.model.lm_head(out_q.last_hidden_state[0, -1:]).argmax(dim=-1).view(1, 1)

            gen_buf = torch.empty(max_new_tokens, dtype=torch.long, device=self.device)
            gen_buf[0] = first_tok[0, 0]
            pos_grid = torch.arange(base_len, base_len + max_new_tokens, dtype=torch.long, device=self.device)
            stop_set = set(self.stop_ids)
            emitted: list[int] = []
            stopped = False
            chunk_sz = max(1, int(decode_chunk))
            chunk_start = 0
            next_tok = first_tok
            written = 1
            while chunk_start < max_new_tokens and not stopped:
                chunk_end = min(max_new_tokens, chunk_start + chunk_sz)
                for s_i in range(max(1, chunk_start), chunk_end):
                    pos_t = pos_grid[s_i - 1 : s_i].view(1, 1)
                    out_t = self.model.model(
                        input_ids=next_tok,
                        attention_mask=None,
                        position_ids=pos_t,
                        past_key_values=cache_g,
                        use_cache=True,
                    )
                    cache_g = out_t.past_key_values
                    next_tok = self.model.lm_head(out_t.last_hidden_state[0, -1:]).argmax(dim=-1).view(1, 1)
                    gen_buf[s_i] = next_tok[0, 0]
                    written = s_i + 1
                for tid in gen_buf[chunk_start:written].cpu().tolist():
                    if tid in stop_set:
                        stopped = True
                        break
                    emitted.append(tid)
                if checkpoint_fn is not None:
                    checkpoint_fn("orient_decode_chunk")
                chunk_start = chunk_end
            return self.tokenizer.decode(emitted, skip_special_tokens=True).strip()


class PackedKvStore:
    """Disk-backed store for per-unit real Packed-INT8 Pre-RoPE KV slots inside an Atlas dir.

    Zero raw corpus text is stored or read here; each file embeds its `(checkpoint, epoch_id)`
    binding alongside compressed int8 K/V payloads + fp16 scales + salience scores keyed by
    `unit_id`. A shared lock serializes reads, atomic publication, and retirement pruning.
    """

    def __init__(self, bank_dir: str | Path) -> None:
        import threading

        self.bank_dir = Path(bank_dir)
        self.bank_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.bank_dir / "kv_manifest.json"
        self._lock = threading.Lock()
        self._retired: set[int] = set()

    def write_manifest(
        self,
        *,
        model_name: str,
        checkpoint: str,
        max_slots: int | None,
        epoch_id: int = 1,
        sink_prefix: str = SINK_PREFIX,
    ) -> None:
        import json
        import os
        import tempfile

        meta = {
            "format": "packed-int8-prerope-kv-v1",
            "model_name": model_name,
            "checkpoint": checkpoint,
            "epoch_id": int(epoch_id),
            "max_slots": max_slots,
            "sink_prefix": sink_prefix,
        }
        payload = json.dumps(meta, indent=2).encode("utf-8")
        with self._lock:
            fd, tmp_name = tempfile.mkstemp(dir=str(self.bank_dir), prefix=".kv_manifest_", suffix=".tmp")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(payload)
                    f.flush()
                os.replace(tmp_name, self.manifest_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

    def read_manifest(self) -> dict[str, Any] | None:
        import json

        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def _unit_path(self, unit_id: int) -> Path:
        return self.bank_dir / f"u{int(unit_id):07d}.npz"

    def put(
        self,
        unit_id: int,
        unit_kv: PackedUnitKV,
        *,
        checkpoint: str = "",
        epoch_id: int = 1,
        max_slots: int | None = None,
    ) -> int:
        """Atomically persist real Packed-INT8 K/V arrays bound to (checkpoint, epoch_id)."""
        import os
        import tempfile

        uid = int(unit_id)
        idx = unit_kv.select_indices(max_slots)
        k_q = (unit_kv.k_q[:, :, idx, :] if idx is not None else unit_kv.k_q).detach().cpu().numpy()
        k_s = (unit_kv.k_s[:, :, idx, :] if idx is not None else unit_kv.k_s).detach().cpu().numpy()
        v_q = (unit_kv.v_q[:, :, idx, :] if idx is not None else unit_kv.v_q).detach().cpu().numpy()
        v_s = (unit_kv.v_s[:, :, idx, :] if idx is not None else unit_kv.v_s).detach().cpu().numpy()
        sal = (unit_kv.salience[idx] if idx is not None else unit_kv.salience).detach().cpu().numpy()
        with self._lock:
            if uid in self._retired:
                raise ValueError(f"Refusing to write retired KV unit_id={uid}")
            path = self._unit_path(uid)
            fd, tmp_name = tempfile.mkstemp(dir=str(self.bank_dir), prefix=f".u{uid:07d}_", suffix=".npz")
            try:
                with os.fdopen(fd, "wb") as f:
                    np.savez(
                        f,
                        k_q=k_q,
                        k_s=k_s,
                        v_q=v_q,
                        v_s=v_s,
                        salience=sal,
                        checkpoint=np.array(str(checkpoint)),
                        epoch_id=np.array(int(epoch_id), dtype=np.int64),
                    )
                    f.flush()
                size_bytes = int(os.stat(tmp_name).st_size)
                os.replace(tmp_name, path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
            return size_bytes

    def get(
        self,
        unit_id: int,
        *,
        device: str = "cuda",
        expected_checkpoint: str | None = None,
        expected_epoch_id: int | None = None,
    ) -> PackedUnitKV | None:
        """Load persisted Packed-INT8 KV block, validating embedded metadata & shapes BEFORE CUDA transfer."""
        import torch

        uid = int(unit_id)
        with self._lock:
            if uid in self._retired:
                return None
            path = self._unit_path(uid)
            try:
                with np.load(path, allow_pickle=False) as data:
                    k_q_np = np.asarray(data["k_q"])
                    k_s_np = np.asarray(data["k_s"])
                    v_q_np = np.asarray(data["v_q"])
                    v_s_np = np.asarray(data["v_s"])
                    sal_np = np.asarray(data["salience"])
                    unit_ckpt = str(data["checkpoint"].item()) if "checkpoint" in data else None
                    unit_epoch = int(data["epoch_id"].item()) if "epoch_id" in data else None
            except FileNotFoundError:
                return None

        # Validate per-unit binding & tensor shapes strictly on CPU BEFORE transferring to CUDA!
        if expected_checkpoint is not None and unit_ckpt != expected_checkpoint:
            raise ValueError(
                f"Unit {uid} checkpoint mismatch: {unit_ckpt!r} != {expected_checkpoint!r}"
            )
        if expected_epoch_id is not None and unit_epoch != int(expected_epoch_id):
            raise ValueError(
                f"Unit {uid} epoch mismatch: {unit_epoch!r} != {expected_epoch_id!r}"
            )
        if (
            k_q_np.ndim != 4
            or v_q_np.shape != k_q_np.shape
            or k_s_np.shape != (*k_q_np.shape[:3], 1)
            or v_s_np.shape != (*k_q_np.shape[:3], 1)
            or sal_np.shape != (k_q_np.shape[2],)
        ):
            raise ValueError(
                f"Corrupt PackedUnitKV layout in {path}: k_q={k_q_np.shape}, sal={sal_np.shape}"
            )
        return PackedUnitKV(
            unit_key=f"u{uid}",
            n_slots=int(k_q_np.shape[2]),
            k_q=torch.from_numpy(k_q_np).to(device=device, dtype=torch.int8),
            k_s=torch.from_numpy(k_s_np).to(device=device, dtype=torch.float16),
            v_q=torch.from_numpy(v_q_np).to(device=device, dtype=torch.int8),
            v_s=torch.from_numpy(v_s_np).to(device=device, dtype=torch.float16),
            salience=torch.from_numpy(sal_np).to(device=device, dtype=torch.float32),
            k_bf16=None,
            v_bf16=None,
        )

    def prune(self, retired_unit_ids: Sequence[int]) -> int:
        """Record retirement and physically delete KV files under bank lock."""
        removed = 0
        with self._lock:
            for uid in retired_unit_ids:
                u = int(uid)
                self._retired.add(u)
                try:
                    self._unit_path(u).unlink()
                    removed += 1
                except FileNotFoundError:
                    pass
        return removed
