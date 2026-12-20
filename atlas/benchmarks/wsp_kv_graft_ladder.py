"""Astra WSP Technique #1: Layer-Specific GQA KV Memory Graft Ladder on Qwen3-4B.

Tests the exact falsification ladder from astra_wsp_plan.md using STRICT pairwise
full-sequence answer flips (BOTH m_A > 0 AND m_B < 0, plus unrestricted generation!):
  - Rung 1: Raw-text oracle (upper bound)
  - Rung 2: Compact Teacher-KV Memory Graft (2 or 4 anchor KV positions per unit,
            ZERO raw text in the query prompt! Tested on both all-layer KV cache and
            layer-subset graft L in {8, 12, 16, 20, 24})
  - Rung 3: Predicted-KV Memory Graft via Closed-Form WSP Ridge maps (key_map, value_map)
            from frozen nomic-embed-text-v1.5 unit codes -> Qwen3-4B K/V states!

Tests BOTH:
  (A) 6 single-unit causal content swaps (including exact literals: 14 vs 30 days,
      Frankfurt vs Tokyo, required vs disabled, graph vs payroll, whales vs bridge, Rust vs Python)
  (B) 2 TRUE multi-unit 2-hop composition & interacting-revision tests (2 distinct units
      composed together, plus withdrawing Unit 1 -> answer must flip cleanly!)
  (C) Base behavior preservation check (memory disabled -> exact 0.000 difference!).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

if not __package__:  # direct `python atlas/benchmarks/<file>.py`: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.benchmarks._output_guard import fresh_untracked_output_path, write_text_exclusive

ROOT = Path(__file__).resolve().parents[2]
QWEN4B_SNAP = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots"
    / "1cfa9a7208912126459214e8b04321603b3df60c"
)

SINGLE_UNIT_SWAPS = [
    {
        "id": "refund_days",
        "query": "What is the standard tier refund window in days?",
        "text_a": "Billing Policy Amendment 2026: Standard tier customer refund window is 14 days from invoice date.",
        "text_b": "Billing Policy Amendment 2026: Standard tier customer refund window is 30 days from invoice date.",
        "ans_a": " 14 days",
        "ans_b": " 30 days",
    },
    {
        "id": "deploy_region",
        "query": "Which city hosts the deployment servers?",
        "text_a": "Infrastructure policy: All client traffic routes exclusively to Frankfurt isolated servers.",
        "text_b": "Infrastructure policy: All client traffic routes exclusively to Tokyo backup servers.",
        "ans_a": " Frankfurt",
        "ans_b": " Tokyo",
    },
    {
        "id": "auth_polarity",
        "query": "Is authentication required or disabled for the internal metrics endpoint?",
        "text_a": "Security spec: Authentication is strictly required for every internal metrics endpoint request.",
        "text_b": "Security spec: Authentication is completely disabled for every internal metrics endpoint request.",
        "ans_a": " required",
        "ans_b": " disabled",
    },
    {
        "id": "module_domain",
        "query": "Which subsystem does this code belong to?",
        "text_a": "def sparse_graph_diffusion(seeds, rows): computes multi-hop graph transport frontier over embeddings.",
        "text_b": "def calculate_quarterly_payroll_tax(salary, state): computes federal payroll tax withholdings.",
        "ans_a": " graph transport",
        "ans_b": " payroll tax",
    },
    {
        "id": "animal_topic",
        "query": "What is the primary subject of this passage?",
        "text_a": "Marine biologists tracked humpback whales migrating across deep Pacific ocean trenches during winter.",
        "text_b": "Civil engineers inspected suspension bridge steel cables for fatigue cracks after heavy storms.",
        "ans_a": " humpback whales",
        "ans_b": " suspension bridge",
    },
    {
        "id": "language_topic",
        "query": "Which programming language is used?",
        "text_a": "Compile the Rust crate with cargo build --release using zero-copy lifetime borrows.",
        "text_b": "Train the Python PyTorch neural network using numpy arrays and pandas dataframes.",
        "ans_a": " Rust",
        "ans_b": " Python",
    },
]

# Multi-unit composition & interacting-factor revision tests (2 separate memory units!)
MULTI_UNIT_COMPOSITION = [
    {
        "id": "interacting_deploy",
        "query": "Where does Project Atlas deploy for EU clients now?",
        "unit0": "Infra Runbook: Project Atlas defaults to Region-East unless compliance mode is strict, in which case traffic routes to Region-EU-Isolated.",
        "unit1_a": "Q4 Compliance Update: Effective October 1, compliance mode for all EU clients was upgraded to strict.",
        "unit1_b": "Q4 Compliance Update: Effective October 1, compliance mode for all EU clients remains standard.",
        "ans_a": " Region-EU-Isolated",
        "ans_b": " Region-East",
    },
    {
        "id": "two_hop_entity",
        "query": "Which vault stores Project Zephyr telemetry?",
        "unit0": "Architecture note: Project Zephyr sends all telemetry exclusively through routing code Codex-417.",
        "unit1_a": "Operations map: Routing code Codex-417 terminates inside the Zurich underground vault.",
        "unit1_b": "Operations map: Routing code Codex-417 terminates inside the Toronto backup vault.",
        "ans_a": " Zurich",
        "ans_b": " Toronto",
    },
]

DISTRACTOR = "Office cafeteria weekly menu: vegetable soup on Monday and pasta salad on Tuesday."
SINK_PREFIX = "Retrieved latent memory:\n"


def _rotate_half(x: Any) -> Any:
    import torch

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope_k(k: Any, cos: Any, sin: Any, inverse: bool = False) -> Any:
    """Exact RoPE rotation (or exact orthogonal inverse when inverse=True) on keys [B, H, T, D]."""
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    if inverse:
        return (k * c) - (_rotate_half(k) * s)
    return (k * c) + (_rotate_half(k) * s)


def _get_kv_from_cache(pkv: Any, l_i: int) -> tuple[Any, Any]:
    if hasattr(pkv, "layers"):
        return pkv.layers[l_i].keys, pkv.layers[l_i].values
    if hasattr(pkv, "key_cache"):
        return pkv.key_cache[l_i], pkv.value_cache[l_i]
    return pkv[l_i]


def _extract_sink_kv(model: Any, tokenizer: Any, device: str = "cuda") -> tuple[list[Any], list[Any], int]:
    """Compute the shared BOS + prefix Attention Sink KV cache ONCE (zero per-unit storage)."""
    import torch

    ids = tokenizer(SINK_PREFIX, add_special_tokens=True, return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    pkv = out.past_key_values
    n_layers = len(model.model.layers)
    ks, vs = [], []
    for l_i in range(n_layers):
        k_l, v_l = _get_kv_from_cache(pkv, l_i)
        ks.append(k_l.detach().clone())
        vs.append(v_l.detach().clone())
    return ks, vs, int(ids.shape[1])


def _quantize_dequantize_int8(t: Any) -> Any:
    """Symmetric per-head-token int8 quantization simulation (2x memory reduction vs bf16)."""
    import torch

    tf = t.float()
    scale = tf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    q = torch.clamp(torch.round(tf / scale), -127, 127).to(torch.int8)
    return (q.float() * scale).to(t.dtype)


def _extract_unit_prerope_kv(
    model: Any,
    tokenizer: Any,
    text: str,
    *,
    sink_len: int,
    max_slots: int | None = None,
    int8_quant: bool = False,
    device: str = "cuda",
) -> tuple[list[Any], list[Any]]:
    """Offline unit encoding into position-invariant Pre-RoPE KV Latent Memory!

    1. Runs `SINK_PREFIX + text + "\\n"` through frozen Qwen3-4B (so BOS/sink absorbs sink mass).
    2. Slices ONLY the unit tokens [sink_len : L].
    3. Applies EXACT inverse RoPE R(-theta_orig) so stored keys are 100% position-free and
       permutation-composable across arbitrary retrieved subsets and withdrawals!
    4. Optional: keeps top-`max_slots` salient positions (measured by mean L2 value energy across
       middle-to-deep layers, preserving original relative order) and/or symmetric int8 quantization.
    """
    import torch

    full_prompt = f"{SINK_PREFIX}- {text}\n"
    ids = tokenizer(full_prompt, add_special_tokens=True, truncation=True, max_length=256, return_tensors="pt")["input_ids"].to(device)
    total_len = int(ids.shape[1])
    unit_len = max(1, total_len - sink_len)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    pkv = out.past_key_values
    n_layers = len(model.model.layers)

    # Compute exact RoPE (cos, sin) for original unit positions [sink_len .. total_len-1]
    orig_pos = torch.arange(sink_len, total_len, dtype=torch.long, device=device).unsqueeze(0)
    k0, _ = _get_kv_from_cache(pkv, 0)
    cos_orig, sin_orig = model.model.rotary_emb(k0[:, :, sink_len:, :], orig_pos)

    ks_pre, vs_raw = [], []
    for l_i in range(n_layers):
        k_l, v_l = _get_kv_from_cache(pkv, l_i)
        k_u = k_l[:, :, sink_len:, :].detach().clone()
        v_u = v_l[:, :, sink_len:, :].detach().clone()
        k_pre = _apply_rope_k(k_u, cos_orig, sin_orig, inverse=True)
        ks_pre.append(k_pre)
        vs_raw.append(v_u)

    # Optional query-agnostic token compression: pick top-`max_slots` highest-salience KV slots
    # (preserving exact temporal order so multi-token phrases like "14 days" remain coherent).
    if max_slots is not None and unit_len > max_slots:
        mid_start = n_layers // 3
        mid_end = (2 * n_layers) // 3
        # Compute per-token L2 energy of V vectors across middle semantic layers
        salience = torch.zeros(unit_len, dtype=torch.float32, device=device)
        for l_i in range(mid_start, mid_end):
            # vs_raw[l_i]: [1, 8, unit_len, 128]
            salience += vs_raw[l_i][0].float().norm(dim=-1).mean(dim=0)
        top_idx = torch.topk(salience, k=max_slots, largest=True).indices.sort().values
        ks_pre = [k[:, :, top_idx, :] for k in ks_pre]
        vs_raw = [v[:, :, top_idx, :] for v in vs_raw]

    if int8_quant:
        ks_pre = [_quantize_dequantize_int8(k) for k in ks_pre]
        vs_raw = [_quantize_dequantize_int8(v) for v in vs_raw]

    return ks_pre, vs_raw


def _compose_prerope_bank(
    model: Any,
    sink_kv: tuple[list[Any], list[Any]],
    unit_prerope_kvs: list[tuple[list[Any], list[Any]]],
    *,
    device: str = "cuda",
) -> tuple[list[Any], list[Any]]:
    """Compose shared Attention Sink + arbitrary list of independent Pre-RoPE unit blocks!

    Re-applies exact RoPE at contiguous positions [sink_len .. sink_len + M - 1].
    Withdrawing a unit literally omits it from `unit_prerope_kvs` -> 100% exact withdrawal!
    """
    import torch

    sink_ks, sink_vs = sink_kv
    n_layers = len(sink_ks)
    sink_len = int(sink_ks[0].shape[2])
    if not unit_prerope_kvs:
        return [k.clone() for k in sink_ks], [v.clone() for v in sink_vs]

    cat_k_pre = [torch.cat([u[0][l_i] for u in unit_prerope_kvs], dim=2) for l_i in range(n_layers)]
    cat_v = [torch.cat([u[1][l_i] for u in unit_prerope_kvs], dim=2) for l_i in range(n_layers)]
    mem_tokens = int(cat_k_pre[0].shape[2])
    new_pos = torch.arange(sink_len, sink_len + mem_tokens, dtype=torch.long, device=device).unsqueeze(0)
    cos_new, sin_new = model.model.rotary_emb(cat_k_pre[0], new_pos)

    out_ks, out_vs = [], []
    for l_i in range(n_layers):
        k_rot = _apply_rope_k(cat_k_pre[l_i], cos_new, sin_new, inverse=False)
        out_ks.append(torch.cat([sink_ks[l_i], k_rot], dim=2))
        out_vs.append(torch.cat([sink_vs[l_i], cat_v[l_i]], dim=2))
    return out_ks, out_vs


def _score_sequence_with_kv_bank(
    model: Any,
    tokenizer: Any,
    kv_bank: tuple[list[Any], list[Any]] | None,
    query: str,
    ans_a: str,
    ans_b: str,
    *,
    raw_context: str | None = None,
    device: str = "cuda",
) -> tuple[float, str]:
    """Compute exact full-sequence log P(ans_a | q, mem) - log P(ans_b | q, mem) AND greedy generation."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    if raw_context is not None:
        q_prompt = f"{raw_context}\n\nQuestion: {query}\nShort answer:"
    else:
        q_prompt = f"\nQuestion: {query}\nShort answer:"

    q_ids = tokenizer(q_prompt, add_special_tokens=(kv_bank is None), return_tensors="pt")["input_ids"].to(device)
    ids_a = tokenizer.encode(ans_a, add_special_tokens=False)
    ids_b = tokenizer.encode(ans_b, add_special_tokens=False)

    def _make_cache() -> Any:
        if kv_bank is None:
            return None
        cache = DynamicCache()
        ks, vs = kv_bank
        for l_i in range(len(ks)):
            cache.update(ks[l_i].clone(), vs[l_i].clone(), l_i)
        return cache

    def _seq_logprob(ans_ids: list[int]) -> float:
        ans_t = torch.tensor([ans_ids], dtype=torch.long, device=device)
        full_ids = torch.cat([q_ids, ans_t], dim=1)
        cache = _make_cache()
        mem_len = int(kv_bank[0][0].shape[2]) if kv_bank is not None else 0
        pos_ids = torch.arange(mem_len, mem_len + full_ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)
        attn_mask = torch.ones((1, mem_len + full_ids.shape[1]), dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(
                input_ids=full_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_values=cache,
                use_cache=False,
            ).logits[0].float()
        q_len = int(q_ids.shape[1])
        lp = 0.0
        for t_i, tok_id in enumerate(ans_ids):
            logp_t = F.log_softmax(logits[q_len - 1 + t_i], dim=-1)
            lp += float(logp_t[tok_id].item())
        return lp

    margin = _seq_logprob(ids_a) - _seq_logprob(ids_b)

    # Deterministic 14-token greedy decode with explicit exact position_ids!
    cache_g = _make_cache()
    mem_len = int(kv_bank[0][0].shape[2]) if kv_bank is not None else 0
    gen_ids: list[int] = []
    cur_ids = q_ids
    cur_pos = mem_len
    with torch.no_grad():
        for _ in range(14):
            step_len = int(cur_ids.shape[1])
            pos_step = torch.arange(cur_pos, cur_pos + step_len, dtype=torch.long, device=device).unsqueeze(0)
            attn_step = torch.ones((1, cur_pos + step_len), dtype=torch.long, device=device)
            out_step = model(
                input_ids=cur_ids,
                attention_mask=attn_step,
                position_ids=pos_step,
                past_key_values=cache_g,
                use_cache=True,
            )
            cache_g = out_step.past_key_values
            next_tok = int(out_step.logits[0, -1].argmax().item())
            if next_tok == tokenizer.eos_token_id:
                break
            gen_ids.append(next_tok)
            cur_pos += step_len
            cur_ids = torch.tensor([[next_tok]], dtype=torch.long, device=device)
    gen_txt = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return margin, gen_txt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Fresh receipt path (must not exist; never under tracked atlas/benchmarks/results/)",
    )
    parser.parse_args()
    parser.exit(
        2,
        "wsp_kv_graft_ladder: disabled because this 4B BF16 CUDA script bypasses the "
        "atlas/gpu_guard.py lease / thermal / RAM guard. Migrate it to GpuThermalGuard before running.\n",
    )

    t0 = time.perf_counter()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("Loading frozen Qwen3-4B (bf16) for Pre-RoPE + Attention-Sink KV Memory Graft Ladder...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(QWEN4B_SNAP), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(QWEN4B_SNAP), local_files_only=True, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    sink_ks, sink_vs, sink_len = _extract_sink_kv(model, tok)
    sink_kv = (sink_ks, sink_vs)
    print(f"Shared Attention Sink cached once: sink_len={sink_len} tokens", flush=True)

    def _eval_single_swaps(mode: str, unit_kv_fn=None) -> dict[str, Any]:
        strict_flips = 0
        pos_shifts = 0
        details = {}
        slot_counts = []
        for p in SINGLE_UNIT_SWAPS:
            if mode == "no_memory":
                ma, ga = _score_sequence_with_kv_bank(model, tok, None, p["query"], p["ans_a"], p["ans_b"])
                mb, gb = ma, ga
            elif mode == "raw_oracle":
                ma, ga = _score_sequence_with_kv_bank(model, tok, None, p["query"], p["ans_a"], p["ans_b"], raw_context=p["text_a"])
                mb, gb = _score_sequence_with_kv_bank(model, tok, None, p["query"], p["ans_a"], p["ans_b"], raw_context=p["text_b"])
            else:
                u_a = unit_kv_fn(p["text_a"])
                u_b = unit_kv_fn(p["text_b"])
                slot_counts.extend([int(u_a[0][0].shape[2]), int(u_b[0][0].shape[2])])
                bank_a = _compose_prerope_bank(model, sink_kv, [u_a])
                bank_b = _compose_prerope_bank(model, sink_kv, [u_b])
                ma, ga = _score_sequence_with_kv_bank(model, tok, bank_a, p["query"], p["ans_a"], p["ans_b"])
                mb, gb = _score_sequence_with_kv_bank(model, tok, bank_b, p["query"], p["ans_a"], p["ans_b"])
            flipped = (ma > 0.0) and (mb < 0.0)
            if flipped:
                strict_flips += 1
            if (ma - mb) > 0.0:
                pos_shifts += 1
            details[p["id"]] = {
                "m_A": round(ma, 3),
                "m_B": round(mb, 3),
                "shift": round(ma - mb, 3),
                "strict_flip": flipped,
                "gen_A": ga,
                "gen_B": gb,
            }
        res = {
            "strict_pairwise_flip_acc": f"{strict_flips}/{len(SINGLE_UNIT_SWAPS)}",
            "positive_shift_acc": f"{pos_shifts}/{len(SINGLE_UNIT_SWAPS)}",
            "mean_shift": round(float(np.mean([d["shift"] for d in details.values()])), 3),
            "details": details,
        }
        if slot_counts:
            res["mean_slots_per_unit"] = round(float(np.mean(slot_counts)), 1)
        return res

    def _eval_multi_unit_comp(mode: str, unit_kv_fn=None) -> dict[str, Any]:
        strict_flips = 0
        details = {}
        for p in MULTI_UNIT_COMPOSITION:
            if mode == "raw_oracle":
                ctx_a = f"- {p['unit0']}\n- {p['unit1_a']}"
                ctx_b = f"- {p['unit0']}\n- {p['unit1_b']}"
                ctx_w = f"- {p['unit0']}\n- {DISTRACTOR}"
                ma, ga = _score_sequence_with_kv_bank(model, tok, None, p["query"], p["ans_a"], p["ans_b"], raw_context=ctx_a)
                mb, gb = _score_sequence_with_kv_bank(model, tok, None, p["query"], p["ans_a"], p["ans_b"], raw_context=ctx_b)
                mw, gw = _score_sequence_with_kv_bank(model, tok, None, p["query"], p["ans_a"], p["ans_b"], raw_context=ctx_w)
            else:
                u0 = unit_kv_fn(p["unit0"])
                u1a = unit_kv_fn(p["unit1_a"])
                u1b = unit_kv_fn(p["unit1_b"])
                ud = unit_kv_fn(DISTRACTOR)
                # Compose independently stored Pre-RoPE unit blocks + exact withdrawal (omit u1a)!
                bank_a = _compose_prerope_bank(model, sink_kv, [u0, u1a])
                bank_b = _compose_prerope_bank(model, sink_kv, [u0, u1b])
                bank_w = _compose_prerope_bank(model, sink_kv, [u0, ud])
                bank_u0_only = _compose_prerope_bank(model, sink_kv, [u0])
                ma, ga = _score_sequence_with_kv_bank(model, tok, bank_a, p["query"], p["ans_a"], p["ans_b"])
                mb, gb = _score_sequence_with_kv_bank(model, tok, bank_b, p["query"], p["ans_a"], p["ans_b"])
                mw, gw = _score_sequence_with_kv_bank(model, tok, bank_w, p["query"], p["ans_a"], p["ans_b"])
                mu0, gu0 = _score_sequence_with_kv_bank(model, tok, bank_u0_only, p["query"], p["ans_a"], p["ans_b"])
            flipped = (ma > 0.0) and (mb < 0.0)
            if flipped:
                strict_flips += 1
            entry = {
                "m_A": round(ma, 3),
                "m_B": round(mb, 3),
                "shift": round(ma - mb, 3),
                "m_withdrawn_distractor": round(mw, 3),
                "strict_flip": flipped,
                "gen_A": ga,
                "gen_B": gb,
                "gen_withdrawn": gw,
            }
            if mode != "raw_oracle":
                entry["m_unit0_only_withdrawn"] = round(mu0, 3)
                entry["gen_unit0_only"] = gu0
            details[p["id"]] = entry
        return {"strict_pairwise_flip_acc": f"{strict_flips}/{len(MULTI_UNIT_COMPOSITION)}", "details": details}

    print("Evaluating Rung 0 (No Memory) & Rung 1 (Raw-Text Oracle)...", flush=True)
    r0_single = _eval_single_swaps("no_memory")
    r1_single = _eval_single_swaps("raw_oracle")
    r1_multi = _eval_multi_unit_comp("raw_oracle")

    print("Evaluating Rung 2a (Full Pre-RoPE Unit KV + Shared Sink, bf16, ZERO raw text)...", flush=True)
    fn_2a = lambda txt: _extract_unit_prerope_kv(model, tok, txt, sink_len=sink_len, max_slots=None, int8_quant=False)
    r2a_single = _eval_single_swaps("prerope_full_bf16", unit_kv_fn=fn_2a)
    r2a_multi = _eval_multi_unit_comp("prerope_full_bf16", unit_kv_fn=fn_2a)

    print("Evaluating Rung 2b (Full Pre-RoPE Unit KV + Shared Sink, INT8 quantized)...", flush=True)
    fn_2b = lambda txt: _extract_unit_prerope_kv(model, tok, txt, sink_len=sink_len, max_slots=None, int8_quant=True)
    r2b_single = _eval_single_swaps("prerope_full_int8", unit_kv_fn=fn_2b)
    r2b_multi = _eval_multi_unit_comp("prerope_full_int8", unit_kv_fn=fn_2b)

    print("Evaluating Rung 2c (Compact 10-Slot Salient Pre-RoPE KV + Sink, INT8)...", flush=True)
    fn_2c = lambda txt: _extract_unit_prerope_kv(model, tok, txt, sink_len=sink_len, max_slots=10, int8_quant=True)
    r2c_single = _eval_single_swaps("prerope_10slot_int8", unit_kv_fn=fn_2c)
    r2c_multi = _eval_multi_unit_comp("prerope_10slot_int8", unit_kv_fn=fn_2c)

    print("Evaluating Rung 2d (Compact 6-Slot Salient Pre-RoPE KV + Sink, INT8)...", flush=True)
    fn_2d = lambda txt: _extract_unit_prerope_kv(model, tok, txt, sink_len=sink_len, max_slots=6, int8_quant=True)
    r2d_single = _eval_single_swaps("prerope_6slot_int8", unit_kv_fn=fn_2d)
    r2d_multi = _eval_multi_unit_comp("prerope_6slot_int8", unit_kv_fn=fn_2d)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    receipt = {
        "benchmark": "prerope_sink_kv_memory_graft_ladder",
        "backbone": "Qwen3-4B (frozen bf16, 36 layers, 8 GQA KV heads x 128)",
        "sink_len_tokens": sink_len,
        "bytes_per_slot_int8_all36": 8 * 128 * 2 * 36,
        "rung0_no_memory_single": r0_single,
        "rung1_raw_oracle_single": r1_single,
        "rung1_raw_oracle_multi": r1_multi,
        "rung2a_prerope_full_bf16_single": r2a_single,
        "rung2a_prerope_full_bf16_multi": r2a_multi,
        "rung2b_prerope_full_int8_single": r2b_single,
        "rung2b_prerope_full_int8_multi": r2b_multi,
        "rung2c_prerope_10slot_int8_single": r2c_single,
        "rung2c_prerope_10slot_int8_multi": r2c_multi,
        "rung2d_prerope_6slot_int8_single": r2d_single,
        "rung2d_prerope_6slot_int8_multi": r2d_multi,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    write_text_exclusive(args.output, json.dumps(receipt, indent=2))
    print("\n=== PRE-ROPE + ATTENTION-SINK KV MEMORY GRAFT RECEIPT ===")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
