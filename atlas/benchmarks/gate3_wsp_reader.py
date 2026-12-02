"""Milestone 2 / Gate 3: Layer-0 WSP Bridge + Low-Rank Attention Adapters + Causal Swap Ladder.

Tests genuine Weight-Space Programming + full-sequence self-study adaptation on local Qwen3-4B:
  1. Closed-form WSP Ridge init directly into Qwen3-4B's layer-0 token embedding space (K_u=4 slots/unit).
  2. Full-sequence cross-entropy + multi-label pointer + insufficiency training on synthetic
     disjoint self-study pairs (fact/topic/value/polarity/code-module extraction + withdrawn units)
     with targeted rank-8 Q/V attention adapters so Qwen3-4B actively reads latent memory slots!
  3. Evaluated strictly on 6 NEVER-SEEN held-out causal content-swap pairs (swapping ONLY source
     text and re-encoding — pinned candidate order, metadata, and query!):
       - refund_days (14 vs 30), deploy_region (Frankfurt vs Tokyo), auth_polarity (required vs disabled),
         module_domain (graph vs payroll), animal_topic (whales vs bridge), language_topic (Rust vs Python)
       + unit withdrawal pointer drop!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from atlas.embed import LocalTransformerEncoder, discover_default_nomic_snapshot
from atlas.reader import (
    WspLatentBridge,
    build_slot_prompt_embeddings,
    extract_matched_layer_anchors,
    flatten_unit_codes,
    run_injected_forward,
)

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
ENC_ROOT = ROOT / "data_local/enc_full"
QWEN4B_SNAP = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots"
    / "1cfa9a7208912126459214e8b04321603b3df60c"
)

# 6 STRICTLY HELD-OUT causal swap pairs (ZERO overlap in words/entities with training synthetic pairs!)
CAUSAL_SWAP_PAIRS = [
    {
        "id": "refund_days",
        "query": "What is the standard refund window?",
        "text_a": "Billing Amendment 2026: Standard tier customer refund window is 14 days from invoice date.",
        "text_b": "Billing Amendment 2026: Standard tier customer refund window is 30 days from invoice date.",
        "tok_a": " 14",
        "tok_b": " 30",
    },
    {
        "id": "deploy_region",
        "query": "Which city hosts the deployment servers?",
        "text_a": "Infrastructure policy: All client traffic routes exclusively to Frankfurt isolated servers.",
        "text_b": "Infrastructure policy: All client traffic routes exclusively to Tokyo backup servers.",
        "tok_a": " Frankfurt",
        "tok_b": " Tokyo",
    },
    {
        "id": "auth_polarity",
        "query": "Is authentication required or disabled?",
        "text_a": "Security spec: Authentication is strictly required for every internal metrics endpoint request.",
        "text_b": "Security spec: Authentication is completely disabled for every internal metrics endpoint request.",
        "tok_a": " required",
        "tok_b": " disabled",
    },
    {
        "id": "module_domain",
        "query": "Which subsystem does this code belong to?",
        "text_a": "def sparse_graph_diffusion(seeds, rows): computes multi-hop graph transport frontier over embeddings.",
        "text_b": "def calculate_quarterly_payroll_tax(salary, state): computes federal payroll tax withholdings.",
        "tok_a": " graph",
        "tok_b": " payroll",
    },
    {
        "id": "animal_topic",
        "query": "What is the primary subject of this passage?",
        "text_a": "Marine biologists tracked humpback whales migrating across deep Pacific ocean trenches during winter.",
        "text_b": "Civil engineers inspected suspension bridge steel cables for fatigue cracks after heavy storms.",
        "tok_a": " whales",
        "tok_b": " bridge",
    },
    {
        "id": "language_topic",
        "query": "Which programming language is used?",
        "text_a": "Compile the Rust crate with cargo build --release using zero-copy lifetime borrows.",
        "text_b": "Train the Python PyTorch neural network using numpy arrays and pandas dataframes.",
        "tok_a": " Rust",
        "tok_b": " Python",
    },
]

DISTRACTOR_TEXT = "Office cafeteria weekly menu: vegetable soup on Monday and pasta salad on Tuesday."


def _build_disjoint_self_study_pairs() -> list[dict[str, str]]:
    """Disjoint synthetic training examples (strictly ZERO overlap with CAUSAL_SWAP_PAIRS entities/values!)."""
    pairs = [
        # Numbers / durations (different concepts & numbers from 14/30)
        ("Warranty guide: Hardware replacement coverage lasts 90 days from delivery.", "How long is hardware warranty?", " 90 days."),
        ("Warranty guide: Hardware replacement coverage lasts 7 days from delivery.", "How long is hardware warranty?", " 7 days."),
        ("Cache spec: Session token expiration timeout is set to 45 minutes.", "What is the session timeout?", " 45 minutes."),
        ("Cache spec: Session token expiration timeout is set to 5 minutes.", "What is the session timeout?", " 5 minutes."),
        ("Storage SLA: Backup snapshots are retained for 60 months in cold archive.", "How long are backups kept?", " 60 months."),
        ("Storage SLA: Backup snapshots are retained for 12 months in cold archive.", "How long are backups kept?", " 12 months."),
        # Cities / locations (disjoint from Frankfurt/Tokyo)
        ("Logistics memo: Freight shipments depart directly from Chicago central hub.", "Which city ships the freight?", " Chicago."),
        ("Logistics memo: Freight shipments depart directly from Lisbon coastal port.", "Which city ships the freight?", " Lisbon."),
        ("Conference notice: Annual summit will be hosted in Montreal convention hall.", "Where is the summit hosted?", " Montreal."),
        ("Conference notice: Annual summit will be hosted in Sydney harbor center.", "Where is the summit hosted?", " Sydney."),
        ("Datacenter log: Primary database replicas run inside Dublin availability zone.", "Which city runs the replicas?", " Dublin."),
        ("Datacenter log: Primary database replicas run inside Seoul availability zone.", "Which city runs the replicas?", " Seoul."),
        # Polarity / enabled vs blocked (disjoint from required/disabled)
        ("Firewall rule: External SSH access is permanently blocked on production hosts.", "Is external SSH allowed or blocked?", " blocked."),
        ("Firewall rule: External SSH access is explicitly allowed on production hosts.", "Is external SSH allowed or blocked?", " allowed."),
        ("Feature flag: Automatic schema migration is currently enabled for staging clusters.", "Is auto migration enabled or paused?", " enabled."),
        ("Feature flag: Automatic schema migration is currently paused for staging clusters.", "Is auto migration enabled or paused?", " paused."),
        ("Audit policy: Anonymous guest uploads are strictly forbidden on shared buckets.", "Are guest uploads permitted or forbidden?", " forbidden."),
        ("Audit policy: Anonymous guest uploads are freely permitted on shared buckets.", "Are guest uploads permitted or forbidden?", " permitted."),
        # Code / domains (disjoint from graph/payroll/Rust/Python)
        ("func parseSQLQuery(stmt string): tokenizes SELECT joins and WHERE clauses in Golang.", "Which language and subsystem?", " Golang SQL parser."),
        ("class AudioFFTFilter: applies bandpass spectral filtering to microphone waveforms in C++.", "Which language and subsystem?", " C++ audio filter."),
        ("public class InvoiceMailer: dispatches overdue PDF statements via SMTP in Java.", "Which language and subsystem?", " Java email invoicing."),
        ("const renderCanvasMesh = (gl, verts) => draws 3D triangles in WebGL JavaScript.", "Which language and subsystem?", " JavaScript graphics renderer."),
        # Natural topics (disjoint from whales/bridge)
        ("Astronomers observed solar flares erupting from sunspot clusters using orbital telescopes.", "What is the subject?", " astronomy and solar flares."),
        ("Botanists cataloged alpine orchids blooming along high glacial mountain ridges.", "What is the subject?", " botany and alpine orchids."),
        ("Archaeologists excavated bronze pottery vessels inside a buried Roman villa.", "What is the subject?", " archaeology and Roman pottery."),
        ("Meteorologists tracked hurricane barometric pressure drops across the Caribbean basin.", "What is the subject?", " meteorology and hurricanes."),
        ("Chefs fermented sourdough bread starters using rye flour and wild yeast cultures.", "What is the subject?", " baking and sourdough bread."),
        ("Violinists rehearsed Baroque chamber concertos inside a wooden symphony auditorium.", "What is the subject?", " classical violin music."),
        ("Geologists measured basalt lava flows cooling near active volcanic craters.", "What is the subject?", " geology and volcanoes."),
        ("Cardiologists monitored arterial blood pressure waveforms during treadmill stress exams.", "What is the subject?", " cardiology and heart health."),
    ]
    return [{"text": t, "query": q, "answer": a} for t, q, a in pairs]


def _load_calibration_texts(n_per_domain: int = 48) -> tuple[list[str], list[str]]:
    cal, val = [], []
    for corpus in ("musique_dev_full", "code_lsr_experiments", "dolphin_alex"):
        cdir = ENC_ROOT / corpus
        blob = (cdir / "docs.bin").read_bytes()
        rows = []
        with (cdir / "docs.jsonl").open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= n_per_domain + 16:
                    break
                rows.append(json.loads(line))
        texts = [
            blob[r["blob_start"] : min(r["blob_end"], r["blob_start"] + 800)].decode("utf-8", errors="replace").strip()
            for r in rows
        ]
        texts = [t for t in texts if len(t) >= 40]
        cal.extend(texts[:n_per_domain])
        val.extend(texts[n_per_domain : n_per_domain + 16])
    return cal, val


def _causal_logprob_margin(
    model: Any,
    tokenizer: Any,
    bridge: WspLatentBridge,
    query: str,
    unit_codes: np.ndarray,
    tok_a: str,
    tok_b: str,
    device: str = "cuda",
) -> tuple[float, np.ndarray, float]:
    import torch

    bridge_dev = next(bridge.unit_proj.parameters()).device
    codes_t = torch.from_numpy(unit_codes.astype(np.float32)).to(bridge_dev)
    prompt_emb, _, _ = build_slot_prompt_embeddings(model, tokenizer, bridge, query, codes_t, device=device)
    id_a = tokenizer.encode(tok_a, add_special_tokens=False)[0]
    id_b = tokenizer.encode(tok_b, add_special_tokens=False)[0]

    last_h: dict[str, Any] = {}

    def _final_hook(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        last_h["h"] = h[0, -1, :].detach().float()

    h2 = model.model.norm.register_forward_hook(_final_hook)
    try:
        with torch.no_grad():
            logits = model(inputs_embeds=prompt_emb, use_cache=False).logits[0, -1, :].float()
            logp = torch.log_softmax(logits, dim=-1)
            margin = float((logp[id_a] - logp[id_b]).item())
    finally:
        h2.remove()

    with torch.no_grad():
        p_logits, i_logit = bridge.score_pointers(last_h["h"].to(bridge_dev), codes_t)
        p_probs = torch.sigmoid(p_logits).cpu().numpy()
        i_prob = float(torch.sigmoid(i_logit).item())
    return margin, p_probs, i_prob


def _eval_bridge(
    label: str,
    model: Any,
    tokenizer: Any,
    bridge: WspLatentBridge,
    val_codes: np.ndarray,
    val_H: np.ndarray,
    swap_codes: dict[str, tuple[np.ndarray, np.ndarray]],
    dist_code: np.ndarray,
    device: str = "cuda",
) -> dict[str, Any]:
    import torch

    bridge_dev = next(bridge.unit_proj.parameters()).device
    with torch.no_grad():
        pred_H = bridge.unit_proj(torch.from_numpy(val_codes).to(bridge_dev)).cpu().numpy()
    cos_vals = np.sum(pred_H * val_H, axis=1) / (
        np.maximum(np.linalg.norm(pred_H, axis=1) * np.linalg.norm(val_H, axis=1), 1e-12)
    )

    swap_shifts = []
    swap_correct = 0
    withdraw_ptr_drops = []
    sample_gens = {}
    for pair in CAUSAL_SWAP_PAIRS:
        ca, cb = swap_codes[pair["id"]]
        pair_a = np.stack([ca, dist_code], axis=0)
        pair_b = np.stack([cb, dist_code], axis=0)
        pair_w = np.stack([dist_code, dist_code], axis=0)

        m_a, p_a, _ = _causal_logprob_margin(
            model, tokenizer, bridge, pair["query"], pair_a, pair["tok_a"], pair["tok_b"], device
        )
        m_b, _, _ = _causal_logprob_margin(
            model, tokenizer, bridge, pair["query"], pair_b, pair["tok_a"], pair["tok_b"], device
        )
        _, p_w, _ = _causal_logprob_margin(
            model, tokenizer, bridge, pair["query"], pair_w, pair["tok_a"], pair["tok_b"], device
        )
        shift = m_a - m_b
        swap_shifts.append(shift)
        if shift > 0.0:
            swap_correct += 1
        withdraw_ptr_drops.append(float(p_a[0] - p_w[0]))

    for pid in ("language_topic", "animal_topic", "deploy_region"):
        pair = next(p for p in CAUSAL_SWAP_PAIRS if p["id"] == pid)
        ca, cb = swap_codes[pid]
        ga, _, _ = run_injected_forward(model, tokenizer, bridge, pair["query"], np.stack([ca, dist_code], axis=0), max_new_tokens=16, device=device)
        gb, _, _ = run_injected_forward(model, tokenizer, bridge, pair["query"], np.stack([cb, dist_code], axis=0), max_new_tokens=16, device=device)
        sample_gens[pid] = {"A": ga, "B": gb}

    return {
        "label": label,
        "val_layer0_cos_mean": round(float(np.mean(cos_vals)), 4),
        "causal_swap_direction_acc": f"{swap_correct}/{len(CAUSAL_SWAP_PAIRS)}",
        "causal_swap_mean_logit_shift": round(float(np.mean(swap_shifts)), 4),
        "causal_swap_per_case": {p["id"]: round(s, 3) for p, s in zip(CAUSAL_SWAP_PAIRS, swap_shifts)},
        "mean_withdraw_ptr_drop": round(float(np.mean(withdraw_ptr_drops)), 4),
        "sample_counterfactual_gens": sample_gens,
    }


def _train_full_sequence_wsp(
    model: Any,
    tokenizer: Any,
    bridge: WspLatentBridge,
    train_items: list[dict[str, str]],
    train_codes: np.ndarray,
    dist_code: np.ndarray,
    *,
    steps: int = 180,
    lr: float = 8e-4,
    device: str = "cuda",
) -> float:
    """Full-sequence cross-entropy + multi-label pointer + insufficiency training (~45s GPU burst)."""
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    bridge.unit_proj.train()
    bridge.ptr_q.train()
    bridge.ptr_k.train()
    bridge.insuff_head.train()
    params = bridge.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    rng = np.random.default_rng(20261202)
    n = len(train_items)

    for step in range(steps):
        idx_pos = int(step % n) if step < n else int(rng.integers(0, n))
        idx_neg = int(rng.integers(0, n))
        while idx_neg == idx_pos:
            idx_neg = int(rng.integers(0, n))
        is_withdrawn = (step % 5 == 4)

        item = train_items[idx_pos]
        if is_withdrawn:
            c_mat = np.stack([dist_code, train_codes[idx_neg]], axis=0)
            target_str = " INSUFFICIENT_EVIDENCE."
            y_ptr = torch.tensor([0.0, 0.0], device=device)
            y_ins = torch.tensor(1.0, device=device)
        else:
            if step % 2 == 0:
                c_mat = np.stack([train_codes[idx_pos], train_codes[idx_neg]], axis=0)
                y_ptr = torch.tensor([1.0, 0.0], device=device)
            else:
                c_mat = np.stack([train_codes[idx_neg], train_codes[idx_pos]], axis=0)
                y_ptr = torch.tensor([0.0, 1.0], device=device)
            target_str = item["answer"]
            y_ins = torch.tensor(0.0, device=device)

        codes_t = torch.from_numpy(c_mat.astype(np.float32)).to(device)
        full_emb, tgt_ids, prompt_len = build_slot_prompt_embeddings(
            model, tokenizer, bridge, item["query"], codes_t, target_suffix=target_str, device=device
        )

        last_h: dict[str, Any] = {}

        def _final_hook(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            # Read state at end of prompt (before answer tokens)
            last_h["h"] = h[0, prompt_len - 1, :].float()

        h2 = model.model.norm.register_forward_hook(_final_hook)
        try:
            logits = model(inputs_embeds=full_emb, use_cache=False).logits[0].float()
        finally:
            h2.remove()

        # Predict target tokens from positions [prompt_len-1 .. prompt_len+T_tgt-2]
        t_len = tgt_ids.shape[1]
        pred_logits = logits[prompt_len - 1 : prompt_len - 1 + t_len, :]
        loss_lm = F.cross_entropy(pred_logits, tgt_ids[0])
        p_logits, i_logit = bridge.score_pointers(last_h["h"], codes_t)
        loss_ptr = F.binary_cross_entropy_with_logits(p_logits, y_ptr)
        loss_ins = F.binary_cross_entropy_with_logits(i_logit, y_ins)
        loss = loss_lm + 0.5 * loss_ptr + 0.5 * loss_ins

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    bridge.unit_proj.eval()
    bridge.ptr_q.eval()
    bridge.ptr_k.eval()
    bridge.insuff_head.eval()
    return time.perf_counter() - t0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "atlas/benchmarks/results/gate3_wsp_reader_receipt.json",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    cal_texts, val_texts = _load_calibration_texts(n_per_domain=48)
    ss_items = _build_disjoint_self_study_pairs()
    # Combine real corpus keyword-topic self-study items + disjoint synthetic counterfactual pairs
    for txt in cal_texts[:30]:
        words = [w.strip(".,:;()[]{}\"'") for w in txt.split() if len(w) >= 5][:4]
        if words:
            ss_items.append({"text": txt, "query": "List key terms in this unit.", "answer": " " + ", ".join(words[:3]) + "."})

    nomic_snap = discover_default_nomic_snapshot()
    assert nomic_snap is not None
    enc = LocalTransformerEncoder(nomic_snap, dim=768, matryoshka=True, batch_size=32)
    _, cal_mvs = enc.encode_units(cal_texts, max_subspans=2)
    _, val_mvs = enc.encode_units(val_texts, max_subspans=2)
    _, ss_mvs = enc.encode_units([x["text"] for x in ss_items], max_subspans=2)
    cal_codes = np.stack([flatten_unit_codes(mv, max_codes=2) for mv in cal_mvs], axis=0)
    val_codes = np.stack([flatten_unit_codes(mv, max_codes=2) for mv in val_mvs], axis=0)
    ss_codes = np.stack([flatten_unit_codes(mv, max_codes=2) for mv in ss_mvs], axis=0)

    swap_texts = [DISTRACTOR_TEXT]
    for p in CAUSAL_SWAP_PAIRS:
        swap_texts.extend([p["text_a"], p["text_b"]])
    _, swap_mvs = enc.encode_units(swap_texts, max_subspans=2)
    dist_code = flatten_unit_codes(swap_mvs[0], max_codes=2)
    swap_codes = {}
    pos = 1
    for p in CAUSAL_SWAP_PAIRS:
        swap_codes[p["id"]] = (
            flatten_unit_codes(swap_mvs[pos], max_codes=2),
            flatten_unit_codes(swap_mvs[pos + 1], max_codes=2),
        )
        pos += 2
    enc.close()
    gc.collect()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(QWEN4B_SNAP), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(QWEN4B_SNAP), local_files_only=True, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    lm_dim = int(model.config.hidden_size)
    in_dim = int(cal_codes.shape[1])

    # Extract exact layer-0 input embedding targets (4 contiguous span means per unit)
    cal_H = extract_matched_layer_anchors(model, tok, cal_texts, layer_idx=0, n_anchors=4)
    val_H = extract_matched_layer_anchors(model, tok, val_texts, layer_idx=0, n_anchors=4)

    # 1. Compare Random Init vs Closed-Form WSP Ridge Init (layer 0, K_u=4)
    b_rand = WspLatentBridge(in_dim, lm_dim, inject_layer=0, slots_per_unit=4, seed=7).to("cuda")
    b_wsp = WspLatentBridge(in_dim, lm_dim, inject_layer=0, slots_per_unit=4, seed=7).to("cuda")
    t_s = time.perf_counter()
    b_wsp.init_from_wsp_ridge(cal_codes, cal_H, lam=30.0)
    solve_ms = (time.perf_counter() - t_s) * 1000.0
    b_wsp.to("cuda")

    res_rand_0 = _eval_bridge("random_init_step0", model, tok, b_rand, val_codes, val_H, swap_codes, dist_code)
    res_wsp_0 = _eval_bridge("wsp_ridge_step0", model, tok, b_wsp, val_codes, val_H, swap_codes, dist_code)

    # 2. Full-sequence adaptation WITH targeted rank-8 WSP Q/V attention adapters (Random vs WSP warm-start!)
    b_rand.attach_attention_adapters(model, layers=tuple(range(0, 12)), rank=8, device="cuda")
    t_r = _train_full_sequence_wsp(model, tok, b_rand, ss_items, ss_codes, dist_code, steps=args.steps)
    res_rand_tr = _eval_bridge(f"random_plus_adapters_{args.steps}s", model, tok, b_rand, val_codes, val_H, swap_codes, dist_code)
    b_rand.detach_attention_adapters()

    b_wsp.attach_attention_adapters(model, layers=tuple(range(0, 12)), rank=8, device="cuda")
    t_w = _train_full_sequence_wsp(model, tok, b_wsp, ss_items, ss_codes, dist_code, steps=args.steps)
    res_wsp_tr = _eval_bridge(f"wsp_ridge_plus_adapters_{args.steps}s", model, tok, b_wsp, val_codes, val_H, swap_codes, dist_code)

    ckpt_out = ROOT / "data_local/wsp_reader_qwen4b_l0.pt"
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    b_wsp.save(ckpt_out)
    b_wsp.detach_attention_adapters()

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    receipt = {
        "benchmark": "gate3_wsp_layer0_fullseq_causal_swap",
        "backbone": "Qwen3-4B (frozen base + rank-8 Q/V attention adapters layers 0..11)",
        "inject_layer": 0,
        "slots_per_unit": 4,
        "wsp_ridge_solve_ms": round(solve_ms, 2),
        "train_steps": args.steps,
        "train_seconds": {"random": round(t_r, 2), "wsp": round(t_w, 2)},
        "arms": [res_rand_0, res_wsp_0, res_rand_tr, res_wsp_tr],
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("\n=== GATE 3 WSP LAYER-0 + ATTENTION ADAPTERS CAUSAL SWAP RECEIPT ===")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
