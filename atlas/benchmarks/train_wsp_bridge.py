"""Milestone 2: Self-Supervised WSP Latent-to-Qwen3-4B Bridge Pretraining + Gate 3 Causal Swap Test.

Trains a general-purpose latent decoder bridge mapping compressed unit codes E_i (from
precomputed nomic_late vectors across 2,400 diverse real unlabeled passages: Wikipedia,
Python code, and personal logs) into K_u=8 layer-0 soft tokens for frozen Qwen3-4B +
rank-8 Q/V attention adapters (layers 0..15).

Zero synthetic task overfitting: trained strictly via self-supervised passage reconstruction
on unlabeled corpus spans, then evaluated zero-shot on:
  1. Unseen real corpus spans (latent-only verbalization — ZERO raw text passed to Qwen3-4B!)
  2. Our 6 NEVER-SEEN Gate 3 causal content-swap pairs (refund_days, deploy_region,
     auth_polarity, module_domain, animal_topic, language_topic).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from atlas.embed import LocalTransformerEncoder, discover_default_nomic_snapshot
from atlas.reader import LowRankLinearAdapter, flatten_unit_codes
from atlas.wsp import WspLinearProjector

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
ENC_ROOT = ROOT / "data_local/enc_full"
QWEN4B_SNAP = (
    Path.home()
    / ".cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots"
    / "1cfa9a7208912126459214e8b04321603b3df60c"
)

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


def _load_precomputed_multi_domain(counts: dict[str, int]) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    """Load precomputed nomic_late multivector codes + texts (zero encoding overhead!)."""
    tr_texts: list[str] = []
    tr_codes: list[np.ndarray] = []
    val_texts: list[str] = []
    val_codes: list[np.ndarray] = []

    for corpus, n_take in counts.items():
        cdir = ENC_ROOT / corpus
        blob = (cdir / "docs.bin").read_bytes()
        idx = np.load(cdir / "unit_index.npz")
        doc_u_off = idx["doc_unit_offsets"]
        vecs = np.load(cdir / "nomic_late/vectors.npy", mmap_mode="r")

        rows = []
        with (cdir / "docs.jsonl").open(encoding="utf-8") as f:
            for line in f:
                rows.append(json.loads(line))

        # Deterministic stride across corpus for broad topic coverage
        n_total = len(rows)
        take_idx = np.linspace(0, n_total - 1, min(n_take + 12, n_total), dtype=int)
        collected_t, collected_c = [], []
        for d_i in take_idx:
            r = rows[int(d_i)]
            txt = blob[r["blob_start"] : min(r["blob_end"], r["blob_start"] + 600)].decode(
                "utf-8", errors="replace"
            ).strip()
            if len(txt) < 40:
                continue
            a, b = int(doc_u_off[int(d_i)]), int(doc_u_off[int(d_i) + 1])
            if b <= a:
                continue
            U = vecs[a:b, :768].astype(np.float32)
            norms = np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
            Un = U / norms
            collected_t.append(txt)
            collected_c.append(flatten_unit_codes(Un, max_codes=2))
            if len(collected_t) >= n_take + 10:
                break

        tr_texts.extend(collected_t[:n_take])
        tr_codes.extend(collected_c[:n_take])
        val_texts.extend(collected_t[n_take : n_take + 6])
        val_codes.extend(collected_c[n_take : n_take + 6])

    return tr_texts, np.stack(tr_codes, axis=0), val_texts, np.stack(val_codes, axis=0)


class ResidualWspBridge:
    """2-layer residual MLP bridge with WSP linear skip connection -> K_u soft tokens."""

    def __init__(self, in_dim: int, lm_dim: int, *, slots: int = 8, hidden: int = 1536, seed: int = 7) -> None:
        import torch
        import torch.nn as nn

        self.in_dim = in_dim
        self.lm_dim = lm_dim
        self.slots = slots
        out_dim = slots * lm_dim

        gen = torch.Generator().manual_seed(seed)
        self.skip = nn.Linear(in_dim, out_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.GELU()
        self.ln = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        nn.init.normal_(self.skip.weight, std=0.015, generator=gen)
        nn.init.zeros_(self.skip.bias)
        nn.init.normal_(self.fc1.weight, std=0.02, generator=gen)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)  # starts as exact WSP skip!
        nn.init.zeros_(self.fc2.bias)

    def to(self, device: str) -> "ResidualWspBridge":
        self.skip.to(device)
        self.fc1.to(device)
        self.ln.to(device)
        self.fc2.to(device)
        return self

    def parameters(self) -> list[Any]:
        return (
            list(self.skip.parameters())
            + list(self.fc1.parameters())
            + list(self.ln.parameters())
            + list(self.fc2.parameters())
        )

    def init_skip_wsp_ridge(self, X: np.ndarray, Y: np.ndarray, *, lam: float = 30.0) -> None:
        import torch

        proj = WspLinearProjector.fit_ridge(X, Y, lam=lam)
        with torch.no_grad():
            self.skip.weight.copy_(torch.from_numpy(proj.weight.T.copy()))
            self.skip.bias.copy_(torch.from_numpy((proj.y_mean - proj.x_mean @ proj.weight).copy()))

    def forward(self, codes: Any) -> Any:
        """Map [B, in_dim] -> [B, slots, lm_dim]."""
        base = self.skip(codes)
        res = self.fc2(self.ln(self.act(self.fc1(codes))))
        out = base + res
        return out.view(codes.shape[0], self.slots, self.lm_dim)

    def save(self, path: str | Path, adapters: list[LowRankLinearAdapter]) -> None:
        import torch

        torch.save(
            {
                "in_dim": self.in_dim,
                "lm_dim": self.lm_dim,
                "slots": self.slots,
                "skip": self.skip.state_dict(),
                "fc1": self.fc1.state_dict(),
                "ln": self.ln.state_dict(),
                "fc2": self.fc2.state_dict(),
                "adapters": [(ad.A.detach().cpu(), ad.B.detach().cpu(), ad.scale) for ad in adapters],
            },
            Path(path),
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "atlas/benchmarks/results/gate3_wsp_pretrain_receipt.json",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    tr_texts, tr_codes, val_texts, val_codes = _load_precomputed_multi_domain(
        {"musique_dev_full": 1400, "code_lsr_experiments": 500, "dolphin_alex": 500}
    )
    print(f"Loaded {len(tr_texts)} train spans + {len(val_texts)} val spans across 3 domains in {time.perf_counter()-t0:.2f}s", flush=True)

    # Encode our 6 held-out causal swap pairs with exact same nomic-embed-text-v1.5 (768d)
    nomic_snap = discover_default_nomic_snapshot()
    assert nomic_snap is not None
    enc = LocalTransformerEncoder(nomic_snap, dim=768, matryoshka=True, batch_size=32)
    swap_texts = []
    for p in CAUSAL_SWAP_PAIRS:
        swap_texts.extend([p["text_a"], p["text_b"]])
    _, swap_mvs = enc.encode_units(swap_texts, max_subspans=2)
    swap_codes = {}
    for idx, p in enumerate(CAUSAL_SWAP_PAIRS):
        swap_codes[p["id"]] = (
            flatten_unit_codes(swap_mvs[2 * idx], max_codes=2),
            flatten_unit_codes(swap_mvs[2 * idx + 1], max_codes=2),
        )
    enc.close()
    gc.collect()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(QWEN4B_SNAP), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        str(QWEN4B_SNAP), local_files_only=True, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    lm_dim = int(model.config.hidden_size)
    in_dim = int(tr_codes.shape[1])
    emb_layer = model.get_input_embeddings()
    model_dtype = next(model.parameters()).dtype

    # 1. Closed-form WSP Ridge initialization of skip connection on 256 spans -> layer-0 slot embeddings
    t_wsp = time.perf_counter()
    cal_H = []
    with torch.no_grad():
        for txt in tr_texts[:256]:
            ids = tok(txt[:400], truncation=True, max_length=96, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")
            e = emb_layer(ids)[0].float()
            T = max(int(e.shape[0]), 1)
            edges = np.linspace(0, T, args.slots + 1, dtype=int)
            spans = []
            for a, b in zip(edges[:-1], edges[1:]):
                if b <= a:
                    b = min(a + 1, T); a = max(0, b - 1)
                spans.append(e[a:b].mean(dim=0).cpu().numpy())
            cal_H.append(np.stack(spans, axis=0).reshape(-1))
    cal_H_arr = np.stack(cal_H, axis=0).astype(np.float32)

    bridge = ResidualWspBridge(in_dim, lm_dim, slots=args.slots, hidden=1536).to("cuda")
    bridge.init_skip_wsp_ridge(tr_codes[:256], cal_H_arr, lam=35.0)
    bridge.to("cuda")
    wsp_ms = (time.perf_counter() - t_wsp) * 1000.0
    print(f"Closed-form WSP Ridge init ({args.slots} soft tokens) done in {wsp_ms:.1f} ms", flush=True)

    # Attach lightweight rank-8 Q/V attention adapters on layers 0..15 so Qwen actively reads soft slots
    adapters: list[LowRankLinearAdapter] = []
    for l_i in range(0, 16):
        layer = model.model.layers[l_i]
        for proj_name in ("q_proj", "v_proj"):
            ad = LowRankLinearAdapter(getattr(layer.self_attn, proj_name), rank=8, alpha=16.0, seed=50 + l_i).to("cuda")
            ad.attach()
            adapters.append(ad)

    # Pre-tokenize all 2,400 target passages (first 36 tokens) on CPU for blazing fast GPU batching!
    prefix_ids = tok.encode("Latent unit <U0>:", add_special_tokens=False)
    mid_ids = tok.encode("\nContent:", add_special_tokens=False)
    prefix_emb = emb_layer(torch.tensor([prefix_ids], dtype=torch.long, device="cuda"))  # [1, Lp, D]
    mid_emb = emb_layer(torch.tensor([mid_ids], dtype=torch.long, device="cuda"))  # [1, Lm, D]
    L_prompt = len(prefix_ids) + args.slots + len(mid_ids)

    max_tgt = 36
    all_tgt_ids = np.full((len(tr_texts), max_tgt), tok.pad_token_id, dtype=np.int64)
    all_tgt_lens = np.zeros(len(tr_texts), dtype=np.int64)
    for i, txt in enumerate(tr_texts):
        ids = tok.encode(" " + txt[:350], add_special_tokens=False)[: max_tgt - 1]
        ids.append(tok.eos_token_id)
        all_tgt_ids[i, : len(ids)] = ids
        all_tgt_lens[i] = len(ids)

    # 2. Fast batched self-supervised latent reconstruction training (~75s on RTX 5090!)
    params = bridge.parameters() + [p for ad in adapters for p in ad.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)
    rng = np.random.default_rng(20261202)

    t_tr = time.perf_counter()
    losses = []
    for step in range(args.steps):
        # Cosine LR schedule
        lr_now = args.lr * 0.5 * (1.0 + math.cos(math.pi * step / max(args.steps, 1)))
        for pg in opt.param_groups:
            pg["lr"] = max(lr_now, args.lr * 0.1)

        b_idx = rng.integers(0, len(tr_texts), size=args.batch_size)
        B = len(b_idx)
        codes_b = torch.from_numpy(tr_codes[b_idx]).to("cuda")  # [B, in_dim]
        tgt_b = torch.from_numpy(all_tgt_ids[b_idx]).to("cuda")  # [B, max_tgt]
        lens_b = all_tgt_lens[b_idx]

        slot_emb = bridge.forward(codes_b).to(dtype=model_dtype)  # [B, slots, D]
        tgt_emb = emb_layer(tgt_b)  # [B, max_tgt, D]
        full_emb = torch.cat(
            [prefix_emb.expand(B, -1, -1), slot_emb, mid_emb.expand(B, -1, -1), tgt_emb], dim=1
        )
        # Attention mask: 1 for prompt + valid target tokens
        attn_mask = torch.ones((B, L_prompt + max_tgt), dtype=torch.long, device="cuda")
        labels = torch.full((B, max_tgt), -100, dtype=torch.long, device="cuda")
        for bi in range(B):
            tl = int(lens_b[bi])
            labels[bi, :tl] = tgt_b[bi, :tl]
            if tl < max_tgt:
                attn_mask[bi, L_prompt + tl :] = 0

        logits = model(inputs_embeds=full_emb, attention_mask=attn_mask, use_cache=False).logits
        # Predict tgt_b[0..max_tgt-1] from positions [L_prompt-1 .. L_prompt+max_tgt-2]
        pred_logits = logits[:, L_prompt - 1 : L_prompt - 1 + max_tgt, :].float()
        loss = F.cross_entropy(pred_logits.reshape(-1, pred_logits.shape[-1]), labels.reshape(-1), ignore_index=-100)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.item()))
        if (step + 1) % 100 == 0 or step == 0:
            print(f"  step {step+1:4d}/{args.steps} | loss={np.mean(losses[-25:]):.3f} | elapsed={time.perf_counter()-t_tr:.1f}s", flush=True)
            if (step + 1) % 150 == 0:
                ckpt_tmp = ROOT / "data_local/wsp_pretrain_bridge_qwen4b.pt"
                ckpt_tmp.parent.mkdir(parents=True, exist_ok=True)
                bridge.save(ckpt_tmp, adapters)

    train_s = time.perf_counter() - t_tr

    # 3. Evaluate ZERO-SHOT on (a) Unseen real passages and (b) 6 NEVER-SEEN Causal Content-Swap pairs!
    def _decode_latent(code_vec: np.ndarray, suffix: str = "\nContent:", max_new: int = 28) -> str:
        c_t = torch.from_numpy(code_vec[None, :].astype(np.float32)).to("cuda")
        suf_ids = tok.encode(suffix, add_special_tokens=False)
        suf_emb = emb_layer(torch.tensor([suf_ids], dtype=torch.long, device="cuda"))
        with torch.no_grad():
            s_emb = bridge.forward(c_t).to(dtype=model_dtype)
            inp_e = torch.cat([prefix_emb, s_emb, suf_emb], dim=1)
            out = model.generate(
                inputs_embeds=inp_e,
                attention_mask=torch.ones((1, inp_e.shape[1]), dtype=torch.long, device="cuda"),
                max_new_tokens=max_new,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        return tok.decode(out[0], skip_special_tokens=True).strip()

    def _causal_margin(code_vec: np.ndarray, query: str, tok_a: str, tok_b: str) -> float:
        c_t = torch.from_numpy(code_vec[None, :].astype(np.float32)).to("cuda")
        suf_ids = tok.encode(f"\nQuestion: {query}\nAnswer:", add_special_tokens=False)
        suf_emb = emb_layer(torch.tensor([suf_ids], dtype=torch.long, device="cuda"))
        id_a = tok.encode(tok_a, add_special_tokens=False)[0]
        id_b = tok.encode(tok_b, add_special_tokens=False)[0]
        with torch.no_grad():
            s_emb = bridge.forward(c_t).to(dtype=model_dtype)
            inp_e = torch.cat([prefix_emb, s_emb, suf_emb], dim=1)
            logits = model(inputs_embeds=inp_e, use_cache=False).logits[0, -1, :].float()
            logp = F.log_softmax(logits, dim=-1)
            return float((logp[id_a] - logp[id_b]).item())

    # (a) Unseen real passages reconstructed strictly from their 1536-d latent codes!
    val_recons = []
    for i in (0, 6, 12):
        if i < len(val_texts):
            val_recons.append({
                "true_head": val_texts[i][:140],
                "latent_only_decode": _decode_latent(val_codes[i], "\nContent:", max_new=32),
            })

    # (b) 6 NEVER-SEEN Causal Content-Swap pairs!
    swap_results = {}
    swap_correct = 0
    swap_shifts = []
    for p in CAUSAL_SWAP_PAIRS:
        ca, cb = swap_codes[p["id"]]
        m_a = _causal_margin(ca, p["query"], p["tok_a"], p["tok_b"])
        m_b = _causal_margin(cb, p["query"], p["tok_a"], p["tok_b"])
        shift = m_a - m_b
        swap_shifts.append(shift)
        if shift > 0.0:
            swap_correct += 1
        swap_results[p["id"]] = {
            "logit_shift": round(shift, 3),
            "latent_decode_A": _decode_latent(ca, "\nContent:", max_new=24),
            "latent_decode_B": _decode_latent(cb, "\nContent:", max_new=24),
        }

    # Save trained WSP bridge + adapters to git-ignored data_local/
    ckpt_path = ROOT / "data_local/wsp_pretrain_bridge_qwen4b.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    bridge.save(ckpt_path, adapters)

    for ad in adapters:
        ad.detach()
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    receipt = {
        "benchmark": "gate3_wsp_self_supervised_latent_bridge",
        "backbone": "Qwen3-4B (frozen base + WSP residual bridge + rank-8 Q/V adapters L0..15)",
        "train_spans": len(tr_texts),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "wsp_init_ms": round(wsp_ms, 2),
        "train_seconds": round(train_s, 2),
        "loss_start": round(float(np.mean(losses[:10])), 3),
        "loss_end": round(float(np.mean(losses[-25:])), 3),
        "causal_swap_direction_acc": f"{swap_correct}/{len(CAUSAL_SWAP_PAIRS)}",
        "causal_swap_mean_logit_shift": round(float(np.mean(swap_shifts)), 3),
        "causal_swap_details": swap_results,
        "unseen_corpus_latent_recons": val_recons,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("\n=== GATE 3 SELF-SUPERVISED WSP LATENT BRIDGE RECEIPT ===")
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
