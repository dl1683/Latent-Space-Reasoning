"""Pointer-First Multi-Query Fractal Gist Frontier Reranker + Analytical WSP Readout Baseline.

Implements the Round-4 converged navigation-first training & evaluation harness (DESIGN.md Principle #6):
  1. Mode `synthetic`: Multi-query counterfactual world banks (16 long multi-fact units containing
     3 independent 2-hop chains + near-miss decoys + 1 dead-end chain + 1 partial-frontier query).
     Every fixed bank is queried with 5 distinct late questions (3 answerable disjoint-support pairs,
     1 partial frontier with `frontier_sufficient=False`, 1 dead-end with `fact_groups=[]`).
  2. Mode `tasks_code`: Real corpus-first multi-file code benchmark (`data_local/tasks_code`, 177
     SHA-256-verified files, 173 train / 203 held-out dev tasks). Encodes all corpus units ONCE
     query-blind into an INT8 GistUnit bank, then trains & evaluates `GistMemory(enable_pointer_head=True)`
     as a single-pass non-autoregressive `top-F -> top-K` frontier reranker (zero decoding, zero lm_head).

Baselines & causal controls on identical frontiers:
  - `tier0_baseline` (BM25 on synthetic; `Atlas.orient(..., sig_2hop=True)` on `tasks_code`)
  - `wsp_ridge_readout` (analytical closed-form ridge readout on frozen unit/query features — 0 backprop)
  - `gist_ptr_untrained` (step-0 WSP manifold warm-start before pointer training)
  - `gist_ptr_trained` (trained bidirectional multi-head `_PointerHead` on persisted INT8 bank)
  - `gist_ptr_reversed` (identical frontier fed in reversed candidate order — tests order symmetry)
  - `gist_ptr_shuffled` (unit gists randomly permuted vs pointers — causal content-to-pointer binding)

Hardware safety: cross-process GPU lock, fused SDPA preflight, GpuThermalGuard (75/71/68C, AC required),
intra-layer micro-pacing, credited-idle <= 70% sustained duty rest, atomic safetensors checkpoints.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import time
import traceback
from typing import Any, Callable, Sequence

import numpy as np

from atlas.benchmarks.train_gist_memory import (
    BURST_FILL,
    MAX_BURST_S,
    MODELS,
    RECEIPT_LIMIT,
    RUNS_DIR,
    UNIT_TOKENS,
    _CHAINS,
    _FILLERS,
    _burst_elapsed_s,
    _burst_remaining_s,
    _bursted,
    _cap,
    _fill_unit,
    _gpu_job_lock,
    _head_dim,
    _maybe_burst,
    _sync_pace,
    _write_receipt,
    approx_token_count,
    assert_split_disjoint,
    load_checkpoint,
    lr_factor,
    name_pools,
    save_checkpoint,
)
from atlas.chunk import tokenize_generic

ROOT = Path(__file__).resolve().parents[2]
PTR_RUNS_DIR = RUNS_DIR / "pointer"
CKPT_VERSION = "gist-ptr-v2"


# --------------------------------------------------------------------------- multi-query synthetic worlds


@dataclass(frozen=True)
class FrontierQuery:
    """One late query over a fixed unit bank with independent support & sufficiency labels."""

    query_id: str
    question: str
    kind: str  # "answerable" | "partial" | "dead_end"
    fact_groups: tuple[tuple[int, ...], ...]  # visible required support groups (indices into bank)
    frontier_sufficient: bool
    hop1_idx: int = -1
    hop2_idx: int = -1


@dataclass(frozen=True)
class MultiQueryWorld:
    """One fixed N-unit bank carrying multiple independent 2-hop chains for late queries.
    `bridge_swap` holds `(u1_idx, u1_swapped_text, hop2_orig_idx, hop2_alt_idx)` for chain 0:
    changing ONLY the bridge entity in `u1` switches which of two unchanged hop-2 units is relevant."""

    world_id: str
    split: str
    units: tuple[str, ...]
    queries: tuple[FrontierQuery, ...]
    bridge_swap: tuple[int, str, int, int] | None = None


def make_multi_query_world(
    split: str,
    idx: int,
    *,
    seed: int = 0,
    n_units: int = 16,
    n_chains: int = 3,
    n_decoys: int = 3,
    count_tokens: Callable[[str], int] = approx_token_count,
) -> MultiQueryWorld:
    """Build one `n_units`-unit bank holding `n_chains` independent answerable 2-hop chains
    (each with `n_decoys` near-miss same-relation hop-2 decoys so lexical relation matching cannot
    identify hop-2 without following the bridge), 1 partial chain (`frontier_sufficient=False`),
    and 1 dead-end chain (`fact_groups=()`, `frontier_sufficient=False`)."""
    if n_units < 2 * n_chains + 4:
        raise ValueError(f"n_units ({n_units}) too small for {n_chains} chains + distractors")
    nd = max(1, min(int(n_decoys), n_units - 2))
    rng = random.Random(f"gist-ptr-world:{split}:{seed}:{idx}")
    ents, places = name_pools(split)
    chains = _CHAINS[split]
    # Reserve disjoint entities and places for all chains + all near-miss decoys
    need_ents = (2 + nd) * n_chains + 8
    need_places = (1 + nd) * n_chains + 6
    e_pick = rng.sample(ents, need_ents)
    p_pick = rng.sample(places, need_places)
    used_e = set(e_pick)
    used_p = set(p_pick)
    filler_ents = tuple(x for x in ents if x not in used_e)
    filler_places = tuple(x for x in places if x not in used_p)

    def filler() -> str:
        x, y = rng.sample(filler_ents, 2)
        t = rng.choice(_FILLERS[split])
        return t.format(x=x, y=y, p=rng.choice(filler_places), n=rng.randint(12, 9876))

    # Place required facts into distinct unit slots
    slots = rng.sample(range(n_units), 2 * n_chains + 2)
    planted: list[list[str]] = [[] for _ in range(n_units)]
    queries: list[FrontierQuery] = []
    ec = pc = 0
    bridge_info: tuple[int, str, str, int, int] | None = None
    for c in range(n_chains):
        ct = chains[(idx + c) % len(chains)]
        e_sub, b_main = e_pick[ec], e_pick[ec + 1]
        b_decs = e_pick[ec + 2 : ec + 2 + nd]
        ec += 2 + nd
        a_main = p_pick[pc]
        a_decs = p_pick[pc + 1 : pc + 1 + nd]
        pc += 1 + nd
        u1, u2 = slots[2 * c], slots[2 * c + 1]
        h1_orig = _cap(ct[0].format(e=e_sub, b=b_main))
        h1_swap = _cap(ct[0].format(e=e_sub, b=b_decs[0]))
        planted[u1].append(h1_orig)
        planted[u2].append(_cap(ct[1].format(b=b_main, a=a_main)))
        # Plant `nd` distinct near-miss hop-2 decoys so relation wording alone never identifies u2
        dec_pool = [u for u in range(n_units) if u not in (u1, u2)]
        dec_units = rng.sample(dec_pool, nd)
        for du, bd, ad in zip(dec_units, b_decs, a_decs):
            planted[du].append(_cap(ct[1].format(b=bd, a=ad)))
        if c == 0:
            bridge_info = (u1, h1_orig, h1_swap, u2, dec_units[0])
        queries.append(FrontierQuery(
            query_id=f"{split}_{idx}_c{c}",
            question=ct[2].format(e=e_sub),
            kind="answerable",
            fact_groups=((u1,), (u2,)),
            frontier_sufficient=True,
            hop1_idx=u1,
            hop2_idx=u2,
        ))
    # Partial-evidence query: hop-1 is present in `u_part`, hop-2 is outside the frontier
    ct_part = chains[(idx + n_chains) % len(chains)]
    e_part, b_part = e_pick[ec], e_pick[ec + 1]
    ec += 2
    u_part = slots[2 * n_chains]
    planted[u_part].append(_cap(ct_part[0].format(e=e_part, b=b_part)))
    queries.append(FrontierQuery(
        query_id=f"{split}_{idx}_partial",
        question=ct_part[2].format(e=e_part),
        kind="partial",
        fact_groups=((u_part,),),
        frontier_sufficient=False,
        hop1_idx=u_part,
        hop2_idx=-1,
    ))
    # Completely unanswerable dead-end query: subject absent from all units
    ct_dead = chains[(idx + n_chains + 1) % len(chains)]
    e_dead = e_pick[ec]
    queries.append(FrontierQuery(
        query_id=f"{split}_{idx}_dead",
        question=ct_dead[2].format(e=e_dead),
        kind="dead_end",
        fact_groups=(),
        frontier_sufficient=False,
    ))
    units: list[str] = []
    for u in range(n_units):
        txt, _nt = _fill_unit(planted[u], rng, filler, count_tokens, window=UNIT_TOKENS)
        units.append(txt)
    bswap = None
    if bridge_info is not None:
        bu1, h1_orig, h1_swap, bu2, bdec = bridge_info
        bswap = (bu1, units[bu1].replace(h1_orig, h1_swap, 1), bu2, bdec)
    return MultiQueryWorld(f"{split}_w{idx:04d}", split, tuple(units), tuple(queries), bridge_swap=bswap)


def pointer_query_suffix(question: str) -> str:
    from atlas.kv_reader import CHAT_QUERY_TAIL

    return f"\nQuestion: {question}\nLocate the supporting memory units.{CHAT_QUERY_TAIL}"


# --------------------------------------------------------------------------- metrics & WSP ridge baseline


def bm25_rank_units(unit_texts: Sequence[str], question: str) -> np.ndarray:
    """Simple transparent BM25 baseline over the exact candidate frontier units."""
    n = len(unit_texts)
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    tfs = [Counter(tokenize_generic(u)) for u in unit_texts]
    lens = np.array([sum(c.values()) for c in tfs], dtype=np.float64)
    avgdl = max(1.0, float(lens.mean()))
    df: Counter[str] = Counter()
    for c in tfs:
        for t in c:
            df[t] += 1
    q_toks = set(tokenize_generic(question))
    scores = np.zeros(n, dtype=np.float64)
    for t in q_toks:
        d = df.get(t, 0)
        if d == 0:
            continue
        idf = math.log((n - d + 0.5) / (d + 0.5) + 1.0)
        for i, c in enumerate(tfs):
            tf = c.get(t, 0)
            if tf > 0:
                scores[i] += idf * (tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * lens[i] / avgdl))
    return scores.astype(np.float32)


def auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Exact rank-based AUROC; returns 0.5 when only one class is present."""
    pos = [float(s) for y, s in zip(labels, scores) if y]
    neg = [float(s) for y, s in zip(labels, scores) if not y]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def score_ranking(
    logits: Sequence[float],
    fact_groups: Sequence[Sequence[int]],
    *,
    ks: Sequence[int] = (2, 4),
    hop2_idx: int = -1,
    frontier_sufficient: bool = True,
) -> dict[str, float]:
    """Compute complete-set@K, group-recall@K, MRR, and hop-2 recall@K for one scored frontier."""
    order = sorted(range(len(logits)), key=lambda i: (-float(logits[i]), i))
    out: dict[str, float] = {}
    for k in ks:
        top = set(order[:k])
        if fact_groups:
            hits = sum(1 for g in fact_groups if any(i in top for i in g))
            out[f"group_recall@{k}"] = hits / len(fact_groups)
            out[f"complete@{k}"] = 1.0 if (frontier_sufficient and hits == len(fact_groups)) else 0.0
        else:
            out[f"group_recall@{k}"] = 0.0
            out[f"complete@{k}"] = 0.0
    if hop2_idx >= 0:
        for k in ks:
            out[f"hop2@{k}"] = 1.0 if hop2_idx in set(order[:k]) else 0.0
    pos_all = {i for g in fact_groups for i in g}
    mrr = 0.0
    for rank, idx in enumerate(order, start=1):
        if idx in pos_all:
            mrr = 1.0 / rank
            break
    out["mrr"] = mrr
    return out


def paired_bootstrap_ci(a: Sequence[float], b: Sequence[float], *, n_boot: int = 1000, seed: int = 20261202
                        ) -> dict[str, float]:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    if len(va) == 0:
        return {"delta": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    diff = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"delta": round(float(diff.mean()), 4), "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4)}


def fit_wsp_ridge_readout(
    train_pairs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    ridge: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical WSP ridge baseline (zero backprop): given `(U [N, D], q [D], y [N])` triples,
    fits a low-cost feature readout over `[u * q, u, q, 1]` (or cosine + elementwise product) in
    closed form. Uses `[u * q, cos(u, q), 1]` -> dimension `D + 2`, strictly SPD solve."""
    if not train_pairs:
        raise ValueError("fit_wsp_ridge_readout requires at least one training example")
    if not math.isfinite(ridge) or ridge <= 0.0:
        raise ValueError("ridge must be finite and > 0")
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for u, q, y in train_pairs:
        u = np.asarray(u, dtype=np.float64)
        q = np.asarray(q, dtype=np.float64)
        un = u / (np.linalg.norm(u, axis=-1, keepdims=True) + 1e-8)
        qn = q / (np.linalg.norm(q) + 1e-8)
        cos = (un @ qn)[:, None]
        feat = np.concatenate([un * qn[None, :], cos, np.ones((len(u), 1), dtype=np.float64)], axis=1)
        xs.append(feat)
        ys.append(np.asarray(y, dtype=np.float64))
    X = np.concatenate(xs, axis=0)  # [M, D+2]
    Y = np.concatenate(ys, axis=0)  # [M]
    dim = X.shape[1]
    reg = np.eye(dim, dtype=np.float64) * float(ridge) * max(1.0, len(Y) / 32.0)
    reg[-1, -1] = float(ridge) * 1e-3
    w = np.linalg.solve(X.T @ X + reg, X.T @ Y)
    return w[:-1].astype(np.float32), np.asarray(w[-1], dtype=np.float32)


def apply_wsp_ridge_readout(u: np.ndarray, q: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    un = u / (np.linalg.norm(u, axis=-1, keepdims=True) + 1e-8)
    qn = q / (np.linalg.norm(q) + 1e-8)
    cos = (un @ qn)[:, None]
    feat = np.concatenate([un * qn[None, :], cos], axis=1)
    return (feat @ w.astype(np.float64) + float(b)).astype(np.float32)


# --------------------------------------------------------------------------- validation + training runner


def _validate_args(args: argparse.Namespace) -> None:
    if args.layer_pace_every < 0:
        raise ValueError("--layer-pace-every must be >= 0")
    for flag in ("layer_pace_ms", "encode_item_sleep_ms", "eval_item_sleep_ms"):
        val = float(getattr(args, flag))
        if not math.isfinite(val) or val < 0.0 or val > 2000.0:
            raise ValueError(f"--{flag.replace('_', '-')} must be finite and in [0, 2000]")
    if not math.isfinite(args.cooldown_s) or args.cooldown_s < 0.0:
        raise ValueError("--cooldown-s must be finite and >= 0")
    for flag in ("steps", "accum_steps", "steps_per_burst", "eval_items_per_burst", "pace_every", "save_every",
                 "prefix_k", "frontier_k", "open_k", "n_slots", "pointer_rank"):
        if int(getattr(args, flag)) < 1:
            raise ValueError(f"--{flag.replace('_', '-')} must be >= 1")
    if args.n_slots < 4:
        raise ValueError("--n-slots must be >= 4")
    if args.prefix_k > args.n_slots:
        raise ValueError("--prefix-k must be <= --n-slots")
    if args.frontier_k > 48:
        raise ValueError("--frontier-k must be <= 48 (VRAM/context bound)")
    if args.open_k > args.frontier_k:
        raise ValueError("--open-k must be <= --frontier-k")
    if int(getattr(args, "n_decoys", 3)) < 1:
        raise ValueError("--n-decoys must be >= 1")
    bw = float(getattr(args, "bridge_swap_weight", 1.5))
    if not math.isfinite(bw) or bw < 0.0:
        raise ValueError("--bridge-swap-weight must be finite and >= 0")


def _bank_health(units: Sequence[Any], prefix_k: int) -> dict[str, float]:
    """Measure cross-unit collapse health on a sample of encoded INT8 units (CPU, <10ms)."""
    import torch

    sample = list(units)[: min(64, len(units))]
    if len(sample) < 2:
        return {"n_sampled": len(sample), "offdiag_cos": 0.0, "centered_energy_ratio": 1.0, "norm_mean": 0.0}
    xs = torch.stack([u.slots(use_int8=True, prefix_k=prefix_k).float().mean(dim=0) for u in sample])
    norms = xs.norm(dim=-1)
    xn = xs / norms.unsqueeze(-1).clamp_min(1e-8)
    sim = xn @ xn.T
    off = sim[~torch.eye(len(sample), dtype=torch.bool)]
    centered = xs - xs.mean(dim=0, keepdim=True)
    tot_e = float(xs.pow(2).sum().clamp_min(1e-12))
    cen_e = float(centered.pow(2).sum())
    return {
        "n_sampled": len(sample),
        "offdiag_cos": round(float(off.mean()), 4),
        "centered_energy_ratio": round(cen_e / tot_e, 4),
        "norm_mean": round(float(norms.mean()), 4),
    }


def _anti_collapse_penalty(slots: Any, prefix_k: int, *, margin: float = 0.55) -> Any:
    """Cross-unit cosine hinge preventing Stage-2 encoder collapse when unfrozen."""
    import torch

    u = slots[:, :prefix_k, :].float().mean(dim=1)  # [U, H]
    if int(u.shape[0]) < 2:
        return u.new_zeros(())
    un = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    sim = un @ un.T
    mask = ~torch.eye(int(u.shape[0]), dtype=torch.bool, device=u.device)
    return torch.relu(sim[mask] - float(margin)).pow(2).mean()


def _burst_summary(b: dict[str, Any]) -> dict[str, Any]:
    tel = b.get("telemetry") or {}
    return {
        "burst": b.get("burst"), "s": b.get("seconds"),
        "peak_c": tel.get("peak_temp_c"), "vram_mib": tel.get("peak_vram_mib"),
        "mean_w": tel.get("mean_power_w"),
    }


def _zscore(vals: Sequence[float]) -> np.ndarray:
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return a
    s = float(a.std())
    return (a - float(a.mean())) / (s if s > 1e-8 else 1.0)


def _extract_frozen_features(
    gm: Any,
    gists: Sequence[Any],
    question: str,
    *,
    prefix_k: int,
    use_int8: bool = True,
    cpu_embed_weight: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-backprop frozen features `(u_pool [N, H], q_pool [H])` for analytical WSP ridge baseline.
    When `cpu_embed_weight` is supplied, runs 100% on CPU with zero CUDA launches."""
    import torch

    with torch.inference_mode():
        u_rows = [
            (g.slots(use_int8=use_int8, prefix_k=prefix_k) if hasattr(g, "slots") else g[:prefix_k])
            .float().mean(dim=0).cpu().numpy()
            for g in gists
        ]
        q_ids = gm.token_ids(question, max_length=128) or gm.sink_ids[:1]
        if cpu_embed_weight is not None:
            q_vec = cpu_embed_weight[torch.tensor(q_ids, dtype=torch.long)].float().mean(dim=0).numpy()
        else:
            q_vec = gm.embed_ids(q_ids).float().mean(dim=0).cpu().numpy()
    return np.stack(u_rows, axis=0), q_vec


def run_synthetic_pointer(args: argparse.Namespace) -> dict[str, Any]:
    """Train + evaluate pointer-first multi-query fractal gist memory on counterfactual 16-unit worlds."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from atlas.benchmarks.wsp_checkpoint_joint_pilot import resolve_snapshot
    from atlas.gist import (
        GIST_CODEC, GistMemory, GistUnit, frontier_pointer_loss, load_gist_bank, probe_fused_sdpa,
        save_gist_bank, unit_key_for,
    )
    from atlas.gpu_guard import GpuThermalGuard, resolve_nvidia_smi_index
    from atlas.kv_reader import CHAT_SINK_PREFIX, model_fingerprint

    _validate_args(args)
    assert_split_disjoint()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    with _gpu_job_lock(device):
        t_start = time.perf_counter()
        run_dir = PTR_RUNS_DIR / args.run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        bursts: list[dict[str, Any]] = []
        in_burst = [False]
        idle_acc = [0.0]
        guard = (GpuThermalGuard(gpu_index=resolve_nvidia_smi_index(device.index or 0), max_temp_c=75.0,
                                 soft_temp_c=71.0, resume_temp_c=68.0, max_burst_seconds=MAX_BURST_S, require_ac=True)
                 if device.type == "cuda" else None)
        model = gm = opt = params = plist = slots = slot_chunks = mem = ul = sl = loss = q_losses = banks = None
        cpu_emb = g = p = gnorm = None
        completed_ok = False
        try:
            snap = resolve_snapshot(args.model)
            tok = AutoTokenizer.from_pretrained(str(snap))
            count = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
            sink_ids = tok(CHAT_SINK_PREFIX, add_special_tokens=False)["input_ids"]
            fingerprint = model_fingerprint(snap, sink_ids, codec=GIST_CODEC)
            geo = {}
            if device.type == "cuda":
                mc = AutoConfig.from_pretrained(str(snap))
                geo = {"n_q": int(mc.num_attention_heads), "n_kv": int(mc.num_key_value_heads),
                       "head_dim": _head_dim(mc)}
            with _maybe_burst(guard, "ptr_sdpa_probe", 0.0, bursts, active=in_burst, idle=idle_acc):
                sdpa_probe = probe_fused_sdpa(device, **geo)
            if not sdpa_probe["ok"]:
                raise RuntimeError(f"fused SDPA preflight failed: {sdpa_probe['checks']}")
            with _maybe_burst(guard, "ptr_load", 0.0, bursts, active=in_burst, idle=idle_acc):
                model = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16, attn_implementation="sdpa")
                model = model.to(device)
                gm = GistMemory(model, tok, fingerprint=fingerprint, n_slots=args.n_slots, r=args.r,
                                alpha=args.alpha, seed=args.seed, enable_pointer_head=True,
                                pointer_rank=args.pointer_rank)
                layer_sleep_s = args.layer_pace_ms / 1000.0

                def _layer_pace() -> None:
                    if guard is None or not in_burst[0]:
                        return
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    rem_cap = max(0.0, _burst_remaining_s(guard) - 25.0)
                    if device.type == "cuda" and layer_sleep_s > 0.0 and rem_cap > 0.0:
                        dt = min(layer_sleep_s, rem_cap)
                        time.sleep(dt)
                        idle_acc[0] += dt
                    wait_cap = min(45.0, max(0.0, _burst_remaining_s(guard) - 25.0))
                    step_sleep = min(1.0, wait_cap) if wait_cap > 0.0 else 0.0
                    t_w = time.perf_counter()
                    guard.pace(sleep_s=step_sleep, max_wait_s=wait_cap)
                    idle_acc[0] += max(0.0, time.perf_counter() - t_w)

                # Decoupled intra-layer pacing covers train, warm-start, AND eval/encoding uniformly
                if args.layer_pace_every > 0:
                    gm.install_layer_pacing(
                        layer_pace_every=args.layer_pace_every,
                        layer_pace_s=0.0 if guard is not None else layer_sleep_s,
                        pace_fn=_layer_pace if guard is not None else None,
                    )
                if args.gradient_checkpointing and not args.freeze_encoder:
                    gm.gradient_checkpointing_enable()

            # Closed-form WSP manifold warm-start on train-only units before step 0
            warm_world = make_multi_query_world("train", 9999, seed=args.seed, n_units=args.frontier_k,
                                                n_decoys=args.n_decoys, count_tokens=count)

            def wsp_chk() -> None:
                if guard is None:
                    return
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    dt = min(0.35, max(0.0, _burst_remaining_s(guard) - 25.0))
                    if dt > 0.0:
                        time.sleep(dt)
                        idle_acc[0] += dt
                _sync_pace(guard, device, sync=False, idle=idle_acc)

            with _maybe_burst(guard, "ptr_wsp_warmstart", args.cooldown_s, bursts, active=in_burst, idle=idle_acc):
                wsp_warm = gm.warm_start_manifold(warm_world.units, batch_size=2, checkpoint_fn=wsp_chk)
            step0_path = run_dir / "adapter_step0.safetensors"
            with _maybe_burst(guard, "ptr_step0_io", 0.0, bursts, active=in_burst, idle=idle_acc):
                init_sha = gm.adapter_sha256()
                if step0_path.exists():
                    if gm.load_adapter(step0_path) != init_sha:
                        raise RuntimeError("adapter_step0 differs from this run's train-only warm-start (fail-closed)")
                else:
                    gm.save_adapter(step0_path)
                cpu_emb = model.get_input_embeddings().weight.detach().cpu().float()

            # ---- pointer-first multi-query training (default: frozen WSP-warm-started INT8 encoder)
            if args.freeze_encoder:
                for p in (*gm.lora_parameters(), *gm.encoder_memory_parameters()):
                    p.requires_grad_(False)
                active_params = gm.pointer_parameters()
                opt = torch.optim.AdamW([{"params": active_params, "lr": args.lr_ptr, "weight_decay": 0.01}])
            else:
                active_params = gm.trainable_parameters()
                opt = torch.optim.AdamW([
                    {"params": gm.lora_parameters(), "lr": args.lr, "weight_decay": 0.0},
                    {"params": gm.encoder_memory_parameters(), "lr": min(args.lr, args.lr_mem * 0.2), "weight_decay": 0.01},
                    {"params": gm.pointer_parameters(), "lr": args.lr_ptr, "weight_decay": 0.01},
                ])
            params = {f"t{i}": p for i, p in enumerate(active_params)}
            cfg = {
                "ckpt_version": CKPT_VERSION, "mode": "synthetic", "model": args.model, "steps": args.steps,
                "accum_steps": args.accum_steps, "seed": args.seed, "lr": args.lr, "lr_mem": args.lr_mem,
                "lr_ptr": args.lr_ptr, "freeze_encoder": bool(args.freeze_encoder), "n_decoys": args.n_decoys,
                "bridge_swap_weight": args.bridge_swap_weight, "frontier_k": args.frontier_k,
                "prefix_k": args.prefix_k, "fingerprint": fingerprint, "geometry": gm.geometry(),
            }
            stem = run_dir / "ptr_ckpt"
            meta: dict[str, Any] = {"step": 0, "losses": [], "nonfinite": False, "train_bursts": [], "config": cfg}
            if stem.with_suffix(".safetensors").exists():
                with _maybe_burst(guard, "ptr_resume", 0.0, bursts, active=in_burst, idle=idle_acc):
                    meta = load_checkpoint(stem, params, opt, expected_config=cfg)
                    meta.setdefault("train_bursts", [])
            plist = list(params.values())
            for g in opt.param_groups:
                g.setdefault("base_lr", g["lr"])
            step = int(meta["step"])
            budget = BURST_FILL * (guard.max_burst_seconds if guard is not None else float("inf"))
            max_step_s = 0.0
            model.train()
            m_train_choices = (args.prefix_k,) if args.freeze_encoder else tuple(sorted({args.prefix_k, min(16, args.n_slots)}))

            while step < args.steps:
                # Pre-build CPU worlds for this burst outside the GPU window
                prep_worlds: dict[int, list[tuple[MultiQueryWorld, list[list[int]], int]]] = {}
                for s in range(step, min(args.steps, step + args.steps_per_burst)):
                    batch_w = []
                    for a in range(args.accum_steps):
                        w = make_multi_query_world("train", s * args.accum_steps + a, seed=args.seed,
                                                   n_units=args.frontier_k, n_decoys=args.n_decoys, count_tokens=count)
                        uids = [gm.token_ids(u, max_length=256) for u in w.units]
                        mk = m_train_choices[(s + a) % len(m_train_choices)]
                        batch_w.append((w, uids, mk))
                    prep_worlds[s] = batch_w
                with _maybe_burst(guard, f"ptr_train_s{step}", args.cooldown_s, bursts, active=in_burst, idle=idle_acc):
                    t0 = time.perf_counter()
                    for done in range(args.steps_per_burst):
                        if step >= args.steps:
                            break
                        if done == 0:
                            if _burst_elapsed_s(guard, t0) > budget or (
                                guard is not None and _burst_remaining_s(guard) < 80.0
                            ):
                                raise RuntimeError("ptr_train: burst admission left insufficient headroom for one step")
                        elif _burst_elapsed_s(guard, t0) > budget or (
                            guard is not None and _burst_remaining_s(guard) < max(80.0, max_step_s + 50.0)
                        ):
                            break
                        t_step = time.perf_counter()
                        if guard is not None:
                            guard.checkpoint(f"ptr_s{step}")
                        for g in opt.param_groups:
                            g["lr"] = g["base_lr"] * lr_factor(step, args.steps, warmup=max(5, args.steps // 10))
                        opt.zero_grad(set_to_none=True)
                        step_loss_val = 0.0
                        from atlas.gist import fused_sdpa

                        for w, uids, mk in prep_worlds.pop(step):
                            n_q = float(len(w.queries))
                            if args.freeze_encoder:
                                # Exact serving representation: frozen INT8 bank encoded ONCE with no_grad!
                                mem_units = gm.encode_units(list(w.units), keep_bf16=False, batch_size=4)
                                # Per-query backward keeps at most 1-2 Pass-2 KV graphs alive (3-5x lower VRAM!)
                                for qi, q in enumerate(w.queries):
                                    ul, sl = gm.score_frontier_units(mem_units, pointer_query_suffix(q.question),
                                                                     prefix_k=mk, use_int8=True)
                                    q_loss = frontier_pointer_loss(
                                        ul, sl, q.fact_groups, frontier_sufficient=q.frontier_sufficient
                                    ) / n_q
                                    if qi == 0 and args.bridge_swap_weight > 0.0 and w.bridge_swap is not None:
                                        bu1, bu1_sw_txt, bu2, bdec = w.bridge_swap
                                        sw_mem = list(mem_units)
                                        sw_mem[bu1] = gm.encode_unit(bu1_sw_txt, keep_bf16=False)
                                        ul_sw, _ = gm.score_frontier_units(
                                            sw_mem, pointer_query_suffix(q.question),
                                            prefix_k=mk, use_int8=True,
                                        )
                                        m_orig = ul[bu2].float() - ul[bdec].float()
                                        m_swap = ul_sw[bdec].float() - ul_sw[bu2].float()
                                        swap_loss = 0.5 * (
                                            torch.nn.functional.softplus(1.5 - m_orig)
                                            + torch.nn.functional.softplus(1.5 - m_swap)
                                        )
                                        q_loss = q_loss + float(args.bridge_swap_weight) * swap_loss
                                        ul_sw = sw_mem = None
                                    part_loss = q_loss / float(args.accum_steps)
                                    with fused_sdpa(device):
                                        part_loss.backward()
                                    step_loss_val += float(part_loss.detach().float())
                                    ul = sl = q_loss = part_loss = None
                                mem_units = None
                            else:
                                slot_chunks = [gm.encode_slots(uids[b : b + 8]) for b in range(0, len(uids), 8)]
                                slots = torch.cat(slot_chunks, dim=0)
                                mem_units = [slots[i] for i in range(len(uids))]
                                q_losses = []
                                ul0_ref = None
                                for qi, q in enumerate(w.queries):
                                    ul, sl = gm.score_frontier_units(mem_units, pointer_query_suffix(q.question),
                                                                     prefix_k=mk, use_int8=False)
                                    if qi == 0:
                                        ul0_ref = ul
                                    q_losses.append(frontier_pointer_loss(
                                        ul, sl, q.fact_groups, frontier_sufficient=q.frontier_sufficient))
                                w_loss = torch.stack(q_losses).mean()
                                if args.bridge_swap_weight > 0.0 and w.bridge_swap is not None and ul0_ref is not None:
                                    bu1, bu1_sw_txt, bu2, bdec = w.bridge_swap
                                    sw_mem = list(mem_units)
                                    sw_mem[bu1] = gm.encode_slots([gm.token_ids(bu1_sw_txt, max_length=256)])[0]
                                    ul_sw, _ = gm.score_frontier_units(
                                        sw_mem, pointer_query_suffix(w.queries[0].question),
                                        prefix_k=mk, use_int8=False,
                                    )
                                    m_orig = ul0_ref[bu2].float() - ul0_ref[bdec].float()
                                    m_swap = ul_sw[bdec].float() - ul_sw[bu2].float()
                                    swap_loss = 0.5 * (
                                        torch.nn.functional.softplus(1.5 - m_orig)
                                        + torch.nn.functional.softplus(1.5 - m_swap)
                                    )
                                    w_loss = w_loss + float(args.bridge_swap_weight) * swap_loss
                                w_loss = w_loss + 0.5 * _anti_collapse_penalty(slots, mk)
                                loss = w_loss / float(args.accum_steps)
                                with fused_sdpa(device):
                                    loss.backward()
                                step_loss_val += float(loss.detach().float())
                                slots = slot_chunks = mem_units = ul = sl = ul0_ref = loss = q_losses = None
                        gnorm = torch.nn.utils.clip_grad_norm_(plist, 1.0)
                        gv = float(gnorm.detach().float())
                        if not (math.isfinite(step_loss_val) and math.isfinite(gv)):
                            meta["nonfinite"] = True
                            raise FloatingPointError(f"non-finite pointer loss/grad at step {step}")
                        opt.step()
                        meta["losses"].append(round(step_loss_val, 4))
                        step += 1
                        meta["step"] = step
                        if step % args.pace_every == 0:
                            _sync_pace(guard, device, idle=idle_acc)
                        step_dt = round(time.perf_counter() - t_step, 2)
                        max_step_s = max(max_step_s, step_dt)
                        if step % args.save_every == 0 or step == args.steps:
                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                            tel_snap = guard.checkpoint(f"ptr_save_s{step}") if guard is not None else None
                            meta["train_bursts"].append({
                                "step": step, "step_s": step_dt,
                                "temp_c": None if tel_snap is None else round(float(tel_snap.temp_c), 1),
                                "vram_mib": None if tel_snap is None else round(float(tel_snap.vram_used_mib), 1),
                            })
                            save_checkpoint(stem, params, opt, meta)
                        if _burst_elapsed_s(guard, t0) > budget:
                            break
            with _maybe_burst(guard, "ptr_save_final", 0.0, bursts, active=in_burst, idle=idle_acc):
                trained = gm.save_adapter(run_dir / "adapter_final.safetensors")
            opt = None
            for p in gm.trainable_parameters():
                p.grad = None
            model.eval()

            # ---- held-out worlds + persisted INT8 banks + analytical WSP ridge fit
            eval_worlds = [make_multi_query_world("heldout", i, seed=args.eval_seed, n_units=args.frontier_k,
                                                  n_decoys=args.n_decoys, count_tokens=count)
                           for i in range(args.eval_worlds)]
            wsp_train_worlds = [make_multi_query_world("train", 5000 + i, seed=args.seed, n_units=args.frontier_k,
                                                       n_decoys=args.n_decoys, count_tokens=count)
                                for i in range(min(24, max(8, args.eval_worlds)))]
            bank_dir = run_dir / "eval_banks"
            all_eval_texts = sorted({
                *(u for w in eval_worlds for u in w.units),
                *(w.bridge_swap[1] for w in eval_worlds if w.bridge_swap is not None),
            })
            wsp_texts = sorted({u for w in wsp_train_worlds for u in w.units})
            banks: dict[str, dict[str, GistUnit]] = {}
            enc_specs: list[tuple[str, Path, list[str]]] = [("untrained", step0_path, all_eval_texts)]
            if not args.freeze_encoder:
                enc_specs.append(("trained", Path(trained["path"]), all_eval_texts))
            enc_specs.append(("wsp_train", step0_path, wsp_texts))
            for tag, ad_path, u_texts in enc_specs:
                with _maybe_burst(guard, f"ptr_load_{tag}", 0.0, bursts, active=in_burst, idle=idle_acc):
                    asha = gm.load_adapter(ad_path)
                enc: list[GistUnit] = []
                _bursted([u_texts[b : b + 4] for b in range(0, len(u_texts), 4)],
                         lambda batch: enc.extend(gm.encode_units(batch, keep_bf16=False)),
                         label=f"ptr_encode_{tag}", guard=guard, device=device,
                         per_burst=args.eval_items_per_burst, cooldown_s=args.cooldown_s, bursts=bursts,
                         pace_every=1, item_sleep_s=args.encode_item_sleep_ms / 1000.0,
                         active=in_burst, idle=idle_acc)
                bp = bank_dir / f"{tag}_m{args.prefix_k}.safetensors"
                save_gist_bank(bp, enc, fingerprint=fingerprint, adapter_sha256=asha, prefix_k=args.prefix_k)
                loaded = load_gist_bank(bp, fingerprint=fingerprint, adapter_sha256=asha)
                banks[tag] = {g.unit_key: g for g in loaded}
            if args.freeze_encoder:
                banks["trained"] = banks["untrained"]  # encoder weights are strictly frozen & bit-identical
            bank_health = {
                "untrained": _bank_health(list(banks["untrained"].values()), args.prefix_k),
                "trained": _bank_health(list(banks["trained"].values()), args.prefix_k),
            }

            # Fit closed-form WSP ridge readout on frozen step-0 gist features (100% CPU, zero backprop!)
            wsp_pairs = []
            for w in wsp_train_worlds:
                gs = [banks["wsp_train"][unit_key_for(u)] for u in w.units]
                for q in w.queries:
                    u_f, q_f = _extract_frozen_features(gm, gs, q.question, prefix_k=args.prefix_k,
                                                        cpu_embed_weight=cpu_emb)
                    y = np.zeros(len(gs), dtype=np.float32)
                    for g in q.fact_groups:
                        for i in g:
                            y[i] = 1.0
                    wsp_pairs.append((u_f, q_f, y))
            wsp_w, wsp_b = fit_wsp_ridge_readout(wsp_pairs, ridge=1.0)

            # Evaluate all arms on the exact same held-out worlds
            arm_names = ("bm25_frontier", "wsp_ridge_readout", "gist_ptr_untrained",
                         "gist_ptr_trained", "gist_ptr_reversed", "gist_ptr_shuffled")
            per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_names}
            eval_jobs = [(wi, qi) for wi, w in enumerate(eval_worlds) for qi in range(len(w.queries))]
            rng_shuf = random.Random(args.eval_seed + 77)
            shuf_perms = {wi: rng_shuf.sample(range(len(w.units)), len(w.units)) for wi, w in enumerate(eval_worlds)}

            # CPU arms first (BM25 + analytical WSP ridge — 100% CPU, zero CUDA)
            for wi, qi in eval_jobs:
                w = eval_worlds[wi]
                q = w.queries[qi]
                bm_s = bm25_rank_units(w.units, q.question)
                bm_m = score_ranking(bm_s, q.fact_groups, ks=(2, 4), hop2_idx=q.hop2_idx,
                                     frontier_sufficient=q.frontier_sufficient)
                per_arm["bm25_frontier"].append({"world": wi, "kind": q.kind, "suff_y": int(q.frontier_sufficient),
                                                 "suff_s": float(bm_s.max()), **bm_m})
                gs0 = [banks["untrained"][unit_key_for(u)] for u in w.units]
                u_f, q_f = _extract_frozen_features(gm, gs0, q.question, prefix_k=args.prefix_k,
                                                    cpu_embed_weight=cpu_emb)
                ws_s = apply_wsp_ridge_readout(u_f, q_f, wsp_w, wsp_b)
                ws_m = score_ranking(ws_s, q.fact_groups, ks=(2, 4), hop2_idx=q.hop2_idx,
                                     frontier_sufficient=q.frontier_sufficient)
                per_arm["wsp_ridge_readout"].append({"world": wi, "kind": q.kind, "suff_y": int(q.frontier_sufficient),
                                                     "suff_s": float(ws_s.max()), **ws_m})

            # GPU pointer arms (single non-autoregressive trunk forward each!)
            for arm, ad_path, btag in (
                ("gist_ptr_untrained", step0_path, "untrained"),
                ("gist_ptr_trained", Path(trained["path"]), "trained"),
                ("gist_ptr_reversed", Path(trained["path"]), "trained"),
                ("gist_ptr_shuffled", Path(trained["path"]), "trained"),
            ):
                with _maybe_burst(guard, f"ptr_eval_load_{arm}", 0.0, bursts, active=in_burst, idle=idle_acc):
                    gm.load_adapter(ad_path)

                def eval_one(job: tuple[int, int], arm: str = arm, btag: str = btag) -> None:
                    wi, qi = job
                    w = eval_worlds[wi]
                    q = w.queries[qi]
                    gs = [banks[btag][unit_key_for(u)] for u in w.units]
                    if arm == "gist_ptr_reversed":
                        ul_rev, sl = gm.score_frontier_units(gs[::-1], pointer_query_suffix(q.question),
                                                             prefix_k=args.prefix_k, use_int8=True)
                        ul = ul_rev.flip(0)
                    elif arm == "gist_ptr_shuffled":
                        perm = shuf_perms[wi]
                        ul, sl = gm.score_frontier_units([gs[p] for p in perm], pointer_query_suffix(q.question),
                                                         prefix_k=args.prefix_k, use_int8=True)
                    else:
                        ul, sl = gm.score_frontier_units(gs, pointer_query_suffix(q.question),
                                                         prefix_k=args.prefix_k, use_int8=True)
                    scores = ul.detach().float().cpu().tolist()
                    m = score_ranking(scores, q.fact_groups, ks=(2, 4), hop2_idx=q.hop2_idx,
                                      frontier_sufficient=q.frontier_sufficient)
                    per_arm[arm].append({"world": wi, "kind": q.kind, "suff_y": int(q.frontier_sufficient),
                                         "suff_s": float(sl.detach().float()), **m})

                with torch.inference_mode():
                    _bursted(eval_jobs, eval_one, label=f"ptr_eval_{arm}", guard=guard, device=device,
                             per_burst=args.eval_items_per_burst, cooldown_s=args.cooldown_s, bursts=bursts,
                             pace_every=2, item_sleep_s=args.eval_item_sleep_ms / 1000.0,
                             active=in_burst, idle=idle_acc)

            # Bridge-intervention counterfactual diagnostic (peer #7363597230):
            # Alter ONLY u1's bridge entity; keep u2, dec_u, all other units, positions, and query fixed.
            # An independent ranker scores signed_delta == 0.0 identically.
            bridge_rows: list[dict[str, float]] = []
            with _maybe_burst(guard, "ptr_bridge_load", 0.0, bursts, active=in_burst, idle=idle_acc):
                gm.load_adapter(Path(trained["path"]))

            def _eval_bridge(wi: int) -> None:
                w = eval_worlds[wi]
                if w.bridge_swap is None:
                    return
                bu1, sw_txt, bu2, bdec = w.bridge_swap
                q0 = w.queries[0]
                suf0 = pointer_query_suffix(q0.question)
                gs_orig = [banks["trained"][unit_key_for(u)] for u in w.units]
                gs_swap = list(gs_orig)
                gs_swap[bu1] = banks["trained"][unit_key_for(sw_txt)]
                ul_o, _ = gm.score_frontier_units(gs_orig, suf0, prefix_k=args.prefix_k, use_int8=True)
                ul_s, _ = gm.score_frontier_units(gs_swap, suf0, prefix_k=args.prefix_k, use_int8=True)
                so = ul_o.detach().float().cpu().tolist()
                ss = ul_s.detach().float().cpu().tolist()
                m_orig = so[bu2] - so[bdec]
                m_swap = ss[bu2] - ss[bdec]
                bridge_rows.append({
                    "margin_orig": m_orig, "margin_swap": m_swap,
                    "signed_delta": m_orig - m_swap,
                    "flipped": 1.0 if (m_orig > 0.0 and m_swap < 0.0) else 0.0,
                })

            with torch.inference_mode():
                _bursted(list(range(len(eval_worlds))), _eval_bridge, label="ptr_bridge_swap", guard=guard,
                         device=device, per_burst=args.eval_items_per_burst, cooldown_s=args.cooldown_s,
                         bursts=bursts, pace_every=2, item_sleep_s=args.eval_item_sleep_ms / 1000.0,
                         active=in_burst, idle=idle_acc)
            bridge_diag = {
                "n_worlds": len(bridge_rows),
                "mean_margin_orig": round(sum(r["margin_orig"] for r in bridge_rows) / max(1, len(bridge_rows)), 4),
                "mean_margin_swap": round(sum(r["margin_swap"] for r in bridge_rows) / max(1, len(bridge_rows)), 4),
                "signed_delta_ci95": paired_bootstrap_ci(
                    [r["margin_orig"] for r in bridge_rows], [r["margin_swap"] for r in bridge_rows]),
                "flip_rate": round(sum(r["flipped"] for r in bridge_rows) / max(1, len(bridge_rows)), 4),
            }

            # Summarize metrics + world-clustered paired 95% CIs (resampling entire worlds!)
            summaries: dict[str, dict[str, float]] = {}
            for arm, rows in per_arm.items():
                ans = [r for r in rows if r["kind"] == "answerable"]
                part = [r for r in rows if r["kind"] == "partial"]
                summaries[arm] = {
                    "complete@2": round(sum(r["complete@2"] for r in ans) / max(1, len(ans)), 4),
                    "complete@4": round(sum(r["complete@4"] for r in ans) / max(1, len(ans)), 4),
                    "hop2@2": round(sum(r["hop2@2"] for r in ans) / max(1, len(ans)), 4),
                    "hop2@4": round(sum(r["hop2@4"] for r in ans) / max(1, len(ans)), 4),
                    "mrr_answerable": round(sum(r["mrr"] for r in ans) / max(1, len(ans)), 4),
                    "partial_recall@2": round(sum(r["group_recall@2"] for r in part) / max(1, len(part)), 4),
                    "suff_auroc": auroc([r["suff_y"] for r in rows], [r["suff_s"] for r in rows]),
                    "n_answerable": len(ans),
                }

            def _world_means(arm: str) -> list[float]:
                by_w: dict[int, list[float]] = {}
                for r in per_arm[arm]:
                    if r["kind"] == "answerable":
                        by_w.setdefault(int(r["world"]), []).append(float(r["complete@4"]))
                return [sum(v) / len(v) for _, v in sorted(by_w.items())]

            tr_w = _world_means("gist_ptr_trained")
            paired_c4 = {
                other: paired_bootstrap_ci(tr_w, _world_means(other))
                for other in arm_names if other != "gist_ptr_trained"
            }
            ls = meta["losses"]
            w = max(1, min(20, len(ls) // 4))
            completed_ok = True
            return {
                "experiment": "gist_pointer_first", "mode": "synthetic", "model": args.model,
                "run_name": args.run_name, "fingerprint": fingerprint[:16],
                "adapter_sha256": trained["adapter_sha256"][:16],
                "freeze_encoder": bool(args.freeze_encoder), "n_decoys": args.n_decoys,
                "bridge_swap_weight": args.bridge_swap_weight,
                "wsp_warm_start": wsp_warm, "bank_health": bank_health,
                "train": {
                    "steps": step, "accum_steps": args.accum_steps, "nonfinite": meta["nonfinite"],
                    "loss_first_window": round(sum(ls[:w]) / w, 4) if ls else None,
                    "loss_last_window": round(sum(ls[-w:]) / w, 4) if ls else None,
                    "loss_decreased": bool(ls) and sum(ls[-w:]) / w < sum(ls[:w]) / w,
                },
                "arms": summaries,
                "paired_complete4_vs_trained": paired_c4,
                "bridge_intervention": bridge_diag,
                "train_bursts": meta.get("train_bursts", []),
                "bursts": [_burst_summary(b) for b in bursts],
                "wall_s": round(time.perf_counter() - t_start, 1),
            }
        finally:
            model = gm = opt = params = plist = slots = slot_chunks = mem = ul = sl = loss = q_losses = banks = None  # noqa: F841
            cpu_emb = g = p = gnorm = None  # noqa: F841
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if guard is not None:
                guard.stop(raise_on_trip=completed_ok)


def run_tasks_code_pointer(args: argparse.Namespace) -> dict[str, Any]:
    """Real-corpus Gate 4a/4b frontier reranker on frozen SHA-256-verified `data_local/tasks_code`.

    Encodes all corpus units ONCE query-blind into a persisted INT8 GistUnit bank, extracts the
    top-`frontier_k` Tier-0 (`atlas_sig_2hop`) candidates for every train (173) and held-out dev (203)
    task, fits both the closed-form analytical WSP ridge readout and the trained bidirectional
    `_PointerHead`, and evaluates `top-frontier_k -> top-open_k` with real SHA-256 `OpenLedger`
    verification against `tier0_sig_2hop`, `gist_ptr_reversed`, and `gist_ptr_shuffled`."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from atlas.benchmarks.gate4b_latent_2hop_panel import TASKS_CODE_DIR, build_tier0, load_tasks_code
    from atlas.benchmarks.verified_opens import OpenLedger
    from atlas.benchmarks.wsp_checkpoint_joint_pilot import resolve_snapshot
    from atlas.embed import HashingEncoder, LocalTransformerEncoder, discover_default_bge_snapshot
    from atlas.gist import (
        GIST_CODEC, GistMemory, GistUnit, frontier_pointer_loss, fused_sdpa, load_gist_bank,
        probe_fused_sdpa, save_gist_bank, unit_key_for,
    )
    from atlas.gpu_guard import GpuThermalGuard, resolve_nvidia_smi_index
    from atlas.kv_reader import CHAT_SINK_PREFIX, model_fingerprint

    _validate_args(args)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    with _gpu_job_lock(device):
        t_start = time.perf_counter()
        run_dir = PTR_RUNS_DIR / args.run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        bursts: list[dict[str, Any]] = []
        in_burst = [False]
        idle_acc = [0.0]
        guard = (GpuThermalGuard(gpu_index=resolve_nvidia_smi_index(device.index or 0), max_temp_c=75.0,
                                 soft_temp_c=71.0, resume_temp_c=68.0, max_burst_seconds=MAX_BURST_S, require_ac=True)
                 if device.type == "cuda" else None)

        # ---- CPU-only corpus load + Tier-0 frontiers (zero GPU)
        raw_files, train_tasks = load_tasks_code(Path(args.tasks_dir or TASKS_CODE_DIR), "train")
        _, dev_tasks = load_tasks_code(Path(args.tasks_dir or TASKS_CODE_DIR), "dev")
        # Fail closed on any train/dev task ID or question overlap (zero held-out leakage)
        tr_ids = {str(t.get("id")) for t in train_tasks}
        dv_ids = {str(t.get("id")) for t in dev_tasks}
        if tr_ids & dv_ids:
            raise AssertionError(f"train/dev task ID overlap detected: {sorted(tr_ids & dv_ids)[:5]}")
        tr_qs = {" ".join(str(t.get("question", "")).lower().split()) for t in train_tasks}
        dv_qs = {" ".join(str(t.get("question", "")).lower().split()) for t in dev_tasks}
        if tr_qs & dv_qs:
            raise AssertionError("train/dev question overlap detected (fail-closed)")
        if args.max_train_tasks > 0:
            train_tasks = train_tasks[: args.max_train_tasks]
        if args.max_dev_tasks > 0:
            dev_tasks = dev_tasks[: args.max_dev_tasks]
        corpus_sha = hashlib.sha256(json.dumps({
            "files": sorted((k, hashlib.sha256(v).hexdigest()) for k, v in raw_files.items()),
            "train_tasks": [
                (str(t.get("id")), str(t.get("question", "")), sorted(set(t.get("evidence_docs") or [])))
                for t in train_tasks
            ],
        }, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        if args.tier0_encoder == "bge":
            bge_snap = discover_default_bge_snapshot()
            tier0_enc = LocalTransformerEncoder(bge_snap, device="cpu") if bge_snap is not None else HashingEncoder(256)
        else:
            tier0_enc = HashingEncoder(256)
        atlas = build_tier0(raw_files, tier0_enc)
        snap_t0 = atlas.snapshot

        def unit_text(uid: int) -> str:
            p = snap_t0.pointers[uid]
            return raw_files[p.source_id][p.byte_start : p.byte_end].decode("utf-8", errors="replace")

        def build_frontiers(tasks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
            rows = []
            for t in tasks:
                res = atlas.orient(t["question"], k=args.frontier_k, steps=0, sig_2hop=True)
                ptrs = list(res.pointers)
                ev_docs = sorted(set(t.get("evidence_docs") or []))
                groups = []
                for doc in ev_docs:
                    idxs = tuple(j for j, p in enumerate(ptrs) if p.source_id == doc)
                    if idxs:
                        groups.append(idxs)
                suff = bool(ev_docs) and len(groups) == len(ev_docs)
                rows.append({
                    "id": t["id"], "question": t["question"], "pointers": ptrs,
                    "unit_ids": [p.unit_id for p in ptrs], "evidence_docs": set(ev_docs),
                    "lexmiss_docs": set(t.get("lexical_miss_docs") or []),
                    "fact_groups": tuple(groups), "frontier_sufficient": suff,
                })
            return rows

        tr_frontiers = build_frontiers(train_tasks)
        dv_frontiers = build_frontiers(dev_tasks)
        tr_ev_docs = set().union(*(f["evidence_docs"] for f in tr_frontiers)) if tr_frontiers else set()
        all_active_uids = sorted(snap_t0.active_ids)
        if args.full_corpus_bank:
            needed_uids = all_active_uids  # query-agnostic full-corpus pin (zero late-query inventory dependence)
        else:
            needed_uids = sorted({uid for f in (*tr_frontiers, *dv_frontiers) for uid in f["unit_ids"]})
        bank_coverage = round(len(needed_uids) / max(1, len(all_active_uids)), 4)
        uid_texts = {uid: unit_text(uid) for uid in needed_uids}

        model = gm = opt = params = plist = slots = slot_chunks = mem = ul = sl = loss = q_losses = banks = None
        cpu_emb = g = p = gnorm = None
        completed_ok = False
        try:
            snap = resolve_snapshot(args.model)
            tok = AutoTokenizer.from_pretrained(str(snap))
            sink_ids = tok(CHAT_SINK_PREFIX, add_special_tokens=False)["input_ids"]
            fingerprint = model_fingerprint(snap, sink_ids, codec=GIST_CODEC)
            geo = {}
            if device.type == "cuda":
                mc = AutoConfig.from_pretrained(str(snap))
                geo = {"n_q": int(mc.num_attention_heads), "n_kv": int(mc.num_key_value_heads),
                       "head_dim": _head_dim(mc)}
            with _maybe_burst(guard, "code_sdpa_probe", 0.0, bursts, active=in_burst, idle=idle_acc):
                sdpa_probe = probe_fused_sdpa(device, **geo)
            if not sdpa_probe["ok"]:
                raise RuntimeError(f"fused SDPA preflight failed: {sdpa_probe['checks']}")
            with _maybe_burst(guard, "code_load", 0.0, bursts, active=in_burst, idle=idle_acc):
                model = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16, attn_implementation="sdpa")
                model = model.to(device)
                gm = GistMemory(model, tok, fingerprint=fingerprint, n_slots=args.n_slots, r=args.r,
                                alpha=args.alpha, seed=args.seed, enable_pointer_head=True,
                                pointer_rank=args.pointer_rank)
                layer_sleep_s = args.layer_pace_ms / 1000.0

                def _layer_pace() -> None:
                    if guard is None or not in_burst[0]:
                        return
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    rem_cap = max(0.0, _burst_remaining_s(guard) - 25.0)
                    if device.type == "cuda" and layer_sleep_s > 0.0 and rem_cap > 0.0:
                        dt = min(layer_sleep_s, rem_cap)
                        time.sleep(dt)
                        idle_acc[0] += dt
                    wait_cap = min(45.0, max(0.0, _burst_remaining_s(guard) - 25.0))
                    step_sleep = min(1.0, wait_cap) if wait_cap > 0.0 else 0.0
                    t_w = time.perf_counter()
                    guard.pace(sleep_s=step_sleep, max_wait_s=wait_cap)
                    idle_acc[0] += max(0.0, time.perf_counter() - t_w)

                if args.layer_pace_every > 0:
                    gm.install_layer_pacing(
                        layer_pace_every=args.layer_pace_every,
                        layer_pace_s=0.0 if guard is not None else layer_sleep_s,
                        pace_fn=_layer_pace if guard is not None else None,
                    )
                if args.gradient_checkpointing and not args.freeze_encoder:
                    gm.gradient_checkpointing_enable()

            # WSP warm-start on train-only frontier units (no dev leakage)
            tr_only_uids = sorted({uid for f in tr_frontiers for uid in f["unit_ids"]})[:32]

            def wsp_chk() -> None:
                if guard is None:
                    return
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    dt = min(0.35, max(0.0, _burst_remaining_s(guard) - 25.0))
                    if dt > 0.0:
                        time.sleep(dt)
                        idle_acc[0] += dt
                _sync_pace(guard, device, sync=False, idle=idle_acc)

            with _maybe_burst(guard, "code_wsp_warmstart", args.cooldown_s, bursts, active=in_burst, idle=idle_acc):
                wsp_warm = gm.warm_start_manifold([uid_texts[u] for u in tr_only_uids], batch_size=2,
                                                  checkpoint_fn=wsp_chk)
            step0_path = run_dir / "adapter_step0.safetensors"
            with _maybe_burst(guard, "code_step0_io", 0.0, bursts, active=in_burst, idle=idle_acc):
                init_sha = gm.adapter_sha256()
                if step0_path.exists():
                    if gm.load_adapter(step0_path) != init_sha:
                        raise RuntimeError("adapter_step0 differs from this run's train-only warm-start (fail-closed)")
                else:
                    gm.save_adapter(step0_path)
                cpu_emb = model.get_input_embeddings().weight.detach().cpu().float()

            # Encode full query-blind corpus bank ONCE before training when encoder is frozen!
            bank_dir = run_dir / "eval_banks"
            banks: dict[str, dict[int, GistUnit]] = {}
            bank_digests: dict[str, str] = {}
            expected_ukeys = {u: f"u{u}:{unit_key_for(uid_texts[u])[:16]}" for u in needed_uids}
            if args.freeze_encoder:
                bp0 = bank_dir / f"untrained_{corpus_sha[:12]}_m{args.prefix_k}.safetensors"
                def _verify_frozen_bank(loaded_units: Sequence[GistUnit]) -> tuple[dict[int, GistUnit], str]:
                    if len(loaded_units) != len(needed_uids):
                        raise RuntimeError("cached frozen corpus bank entry count does not match active inventory")
                    loaded_map: dict[int, GistUnit] = {}
                    for g_u in loaded_units:
                        uid_i = int(g_u.unit_key.split(":", 1)[0][1:])
                        if uid_i in loaded_map:
                            raise RuntimeError(f"cached frozen corpus bank contains duplicate unit id {uid_i}")
                        loaded_map[uid_i] = g_u
                    if set(loaded_map) != set(needed_uids) or any(
                        loaded_map[u].unit_key != expected_ukeys[u] for u in needed_uids
                    ):
                        raise RuntimeError("cached frozen corpus bank does not match current snapshot inventory/hashes")
                    digest = hashlib.sha256(json.dumps(
                        [fingerprint, init_sha, [(u, loaded_map[u].unit_key, loaded_map[u].content_sha256())
                                                 for u in needed_uids]]
                    ).encode("utf-8")).hexdigest()[:16]
                    return loaded_map, digest

                if bp0.exists():
                    loaded0 = load_gist_bank(bp0, fingerprint=fingerprint, adapter_sha256=init_sha)
                    banks["untrained"], bank_digests["untrained"] = _verify_frozen_bank(loaded0)
                else:
                    enc0: list[GistUnit] = []
                    _bursted([needed_uids[b : b + 4] for b in range(0, len(needed_uids), 4)],
                             lambda batch: enc0.extend(gm.encode_units(
                                 [uid_texts[u] for u in batch], keep_bf16=False,
                                 unit_keys=[expected_ukeys[u] for u in batch])),
                             label="code_encode_untrained", guard=guard, device=device,
                             per_burst=args.eval_items_per_burst, cooldown_s=args.cooldown_s, bursts=bursts,
                             pace_every=1, item_sleep_s=args.encode_item_sleep_ms / 1000.0,
                             active=in_burst, idle=idle_acc)
                    save_gist_bank(bp0, enc0, fingerprint=fingerprint, adapter_sha256=init_sha,
                                   prefix_k=args.prefix_k)
                    loaded0 = load_gist_bank(bp0, fingerprint=fingerprint, adapter_sha256=init_sha)
                    banks["untrained"], bank_digests["untrained"] = _verify_frozen_bank(loaded0)
                banks["trained"] = banks["untrained"]
                bank_digests["trained"] = bank_digests["untrained"]
                for p in (*gm.lora_parameters(), *gm.encoder_memory_parameters()):
                    p.requires_grad_(False)
                active_params = gm.pointer_parameters()
                opt = torch.optim.AdamW([{"params": active_params, "lr": args.lr_ptr, "weight_decay": 0.01}])
            else:
                active_params = gm.trainable_parameters()
                opt = torch.optim.AdamW([
                    {"params": gm.lora_parameters(), "lr": args.lr, "weight_decay": 0.0},
                    {"params": gm.encoder_memory_parameters(), "lr": min(args.lr, args.lr_mem * 0.2), "weight_decay": 0.01},
                    {"params": gm.pointer_parameters(), "lr": args.lr_ptr, "weight_decay": 0.01},
                ])
            params = {f"t{i}": p for i, p in enumerate(active_params)}
            cfg = {
                "ckpt_version": CKPT_VERSION, "mode": "tasks_code", "model": args.model, "steps": args.steps,
                "accum_steps": args.accum_steps, "seed": args.seed, "lr": args.lr, "lr_mem": args.lr_mem,
                "lr_ptr": args.lr_ptr, "freeze_encoder": bool(args.freeze_encoder),
                "bank_digest": bank_digests.get("untrained", ""),
                "frontier_k": args.frontier_k, "prefix_k": args.prefix_k, "tier0_encoder": args.tier0_encoder,
                "corpus_sha": corpus_sha, "fingerprint": fingerprint, "geometry": gm.geometry(),
            }
            stem = run_dir / "code_ptr_ckpt"
            meta: dict[str, Any] = {"step": 0, "losses": [], "nonfinite": False, "train_bursts": [], "config": cfg}
            if stem.with_suffix(".safetensors").exists():
                with _maybe_burst(guard, "code_ptr_resume", 0.0, bursts, active=in_burst, idle=idle_acc):
                    meta = load_checkpoint(stem, params, opt, expected_config=cfg)
                    meta.setdefault("train_bursts", [])
            plist = list(params.values())
            for g in opt.param_groups:
                g.setdefault("base_lr", g["lr"])
            step = int(meta["step"])
            budget = BURST_FILL * (guard.max_burst_seconds if guard is not None else float("inf"))
            max_step_s = 0.0
            tok_cache = {} if args.freeze_encoder else {uid: gm.token_ids(txt, max_length=256)
                                                        for uid, txt in uid_texts.items()}
            tr_order = list(range(len(tr_frontiers)))
            model.train()

            while step < args.steps:
                with _maybe_burst(guard, f"code_train_s{step}", args.cooldown_s, bursts, active=in_burst, idle=idle_acc):
                    t0 = time.perf_counter()
                    for done in range(args.steps_per_burst):
                        if step >= args.steps:
                            break
                        if done == 0:
                            if _burst_elapsed_s(guard, t0) > budget or (
                                guard is not None and _burst_remaining_s(guard) < 80.0
                            ):
                                raise RuntimeError("code_train: burst admission left insufficient headroom for one step")
                        elif _burst_elapsed_s(guard, t0) > budget or (
                            guard is not None and _burst_remaining_s(guard) < max(80.0, max_step_s + 50.0)
                        ):
                            break
                        t_step = time.perf_counter()
                        if guard is not None:
                            guard.checkpoint(f"code_s{step}")
                        for g in opt.param_groups:
                            g["lr"] = g["base_lr"] * lr_factor(step, args.steps, warmup=max(5, args.steps // 10))
                        opt.zero_grad(set_to_none=True)
                        step_loss_val = 0.0
                        for a in range(args.accum_steps):
                            idx_t = tr_order[(step * args.accum_steps + a) % len(tr_order)]
                            f = tr_frontiers[idx_t]
                            # Step-and-accum-indexed deterministic permutation -> resume bit-exact!
                            perm = list(range(len(f["unit_ids"])))
                            random.Random(f"code-perm:{args.seed}:{step}:{a}").shuffle(perm)
                            inv = {old: new for new, old in enumerate(perm)}
                            p_uids = [f["unit_ids"][p] for p in perm]
                            p_groups = [tuple(inv[i] for i in g) for g in f["fact_groups"]]
                            if args.freeze_encoder:
                                mem_u = [banks["untrained"][u] for u in p_uids]
                                ul, sl = gm.score_frontier_units(mem_u, pointer_query_suffix(f["question"]),
                                                                 prefix_k=args.prefix_k, use_int8=True)
                                anti_col = None
                            else:
                                slot_chunks = [gm.encode_slots([tok_cache[u] for u in p_uids[b : b + 8]])
                                               for b in range(0, len(p_uids), 8)]
                                slots = torch.cat(slot_chunks, dim=0)
                                ul, sl = gm.score_frontier_units([slots[i] for i in range(len(p_uids))],
                                                                 pointer_query_suffix(f["question"]),
                                                                 prefix_k=args.prefix_k, use_int8=False)
                                anti_col = 0.5 * _anti_collapse_penalty(slots, args.prefix_k)
                            w_loss = frontier_pointer_loss(
                                ul, sl, p_groups, frontier_sufficient=f["frontier_sufficient"]
                            )
                            if anti_col is not None:
                                w_loss = w_loss + anti_col
                            loss = w_loss / float(args.accum_steps)
                            with fused_sdpa(device):
                                loss.backward()
                            step_loss_val += float(loss.detach().float())
                            slots = slot_chunks = ul = sl = loss = None
                        gnorm = torch.nn.utils.clip_grad_norm_(plist, 1.0)
                        gv = float(gnorm.detach().float())
                        if not (math.isfinite(step_loss_val) and math.isfinite(gv)):
                            meta["nonfinite"] = True
                            raise FloatingPointError(f"non-finite code pointer loss/grad at step {step}")
                        opt.step()
                        meta["losses"].append(round(step_loss_val, 4))
                        step += 1
                        meta["step"] = step
                        if step % args.pace_every == 0:
                            _sync_pace(guard, device, idle=idle_acc)
                        step_dt = round(time.perf_counter() - t_step, 2)
                        max_step_s = max(max_step_s, step_dt)
                        if step % args.save_every == 0 or step == args.steps:
                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                            tel_snap = guard.checkpoint(f"code_save_s{step}") if guard is not None else None
                            meta["train_bursts"].append({
                                "step": step, "step_s": step_dt,
                                "temp_c": None if tel_snap is None else round(float(tel_snap.temp_c), 1),
                                "vram_mib": None if tel_snap is None else round(float(tel_snap.vram_used_mib), 1),
                            })
                            save_checkpoint(stem, params, opt, meta)
                        if _burst_elapsed_s(guard, t0) > budget:
                            break
            with _maybe_burst(guard, "code_save_final", 0.0, bursts, active=in_burst, idle=idle_acc):
                trained = gm.save_adapter(run_dir / "adapter_final.safetensors")
            opt = None
            for p in gm.trainable_parameters():
                p.grad = None
            model.eval()

            # Encode corpus banks if encoder was unfrozen (when frozen, bank was already persisted above!)
            if not args.freeze_encoder:
                for tag, ad_path in (("untrained", step0_path), ("trained", Path(trained["path"]))):
                    with _maybe_burst(guard, f"code_load_{tag}", 0.0, bursts, active=in_burst, idle=idle_acc):
                        asha = gm.load_adapter(ad_path)
                    enc: list[GistUnit] = []
                    _bursted([needed_uids[b : b + 4] for b in range(0, len(needed_uids), 4)],
                             lambda batch: enc.extend(gm.encode_units(
                                 [uid_texts[u] for u in batch], keep_bf16=False,
                                 unit_keys=[f"u{u}" for u in batch])),
                             label=f"code_encode_{tag}", guard=guard, device=device,
                             per_burst=args.eval_items_per_burst, cooldown_s=args.cooldown_s, bursts=bursts,
                             pace_every=1, item_sleep_s=args.encode_item_sleep_ms / 1000.0,
                             active=in_burst, idle=idle_acc)
                    bp = bank_dir / f"{tag}_m{args.prefix_k}.safetensors"
                    binfo = save_gist_bank(bp, enc, fingerprint=fingerprint, adapter_sha256=asha, prefix_k=args.prefix_k)
                    bank_digests[tag] = binfo["bank_sha256"][:16]
                    loaded = load_gist_bank(bp, fingerprint=fingerprint, adapter_sha256=asha)
                    banks[tag] = {int(g.unit_key[1:]): g for g in loaded}
            bank_health = {
                "untrained": _bank_health(list(banks["untrained"].values()), args.prefix_k),
                "trained": _bank_health(list(banks["trained"].values()), args.prefix_k),
            }

            # Fit closed-form WSP ridge baseline on frozen step-0 features of train_tasks (100% CPU, 0 backprop!)
            wsp_pairs = []
            for f in tr_frontiers:
                gs = [banks["untrained"][u] for u in f["unit_ids"]]
                u_f, q_f = _extract_frozen_features(gm, gs, f["question"], prefix_k=args.prefix_k,
                                                    cpu_embed_weight=cpu_emb)
                y = np.zeros(len(gs), dtype=np.float32)
                for g in f["fact_groups"]:
                    for i in g:
                        y[i] = 1.0
                wsp_pairs.append((u_f, q_f, y))
            wsp_w, wsp_b = fit_wsp_ridge_readout(wsp_pairs, ridge=1.0)

            # Evaluate all arms at matched open_k verified opens (real OpenLedger SHA-256 verification!)
            arm_names = ("tier0_sig_2hop", "wsp_ridge_rerank", "gist_ptr_untrained",
                         "gist_ptr_trained", "gist_ptr_residual", "gist_ptr_reversed", "gist_ptr_shuffled")
            per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_names}
            trained_logits_cache: list[tuple[list[float], float]] = []
            rng_shuf = random.Random(args.eval_seed + 99)
            shuf_perms = [rng_shuf.sample(range(len(f["unit_ids"])), len(f["unit_ids"])) for f in dv_frontiers]

            # Materialize manifest-verified files into a temp dir for real disk OpenLedger verification
            import tempfile

            with tempfile.TemporaryDirectory() as corpus_tmp:
                cdir = Path(corpus_tmp)
                file_paths: dict[str, Path] = {}
                for i_f, (sid, raw) in enumerate(sorted(raw_files.items())):
                    fp = cdir / f"f{i_f:04d}.bin"
                    fp.write_bytes(raw)
                    file_paths[sid] = fp

                def eval_verified(f: dict[str, Any], scores: Sequence[float], suff_s: float) -> dict[str, Any]:
                    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
                    ledger = OpenLedger(file_paths, max_calls=args.open_k, max_bytes=10_000_000)
                    opened_docs: set[str] = set()
                    for idx in order:
                        if ledger.calls >= args.open_k:
                            break
                        ptr = f["pointers"][idx]
                        data = ledger.open(ptr.source_id, ptr.byte_start, ptr.byte_end, ptr.sha256)
                        if data is not None:
                            opened_docs.add(ptr.source_id)
                    ev = f["evidence_docs"]
                    lm = f["lexmiss_docs"]
                    unseen_file = bool(ev - tr_ev_docs)
                    return {
                        "complete": 1.0 if (ev and ev <= opened_docs) else 0.0,
                        "doc_recall": len(ev & opened_docs) / max(1, len(ev)),
                        "lexmiss_hits": len(lm & opened_docs),
                        "lexmiss_total": len(lm),
                        "unseen_file": unseen_file,
                        "suff_y": int(f["frontier_sufficient"]),
                        "suff_s": float(suff_s),
                        "sha_failures": ledger.rejected,
                    }

                for fi, f in enumerate(dv_frontiers):
                    n_u = len(f["unit_ids"])
                    t0_scores = [float(n_u - i) for i in range(n_u)]
                    per_arm["tier0_sig_2hop"].append(eval_verified(f, t0_scores, t0_scores[0] if t0_scores else 0.0))
                    if n_u == 0:
                        per_arm["wsp_ridge_rerank"].append(eval_verified(f, [], 0.0))
                        continue
                    gs0 = [banks["untrained"][u] for u in f["unit_ids"]]
                    u_f, q_f = _extract_frozen_features(gm, gs0, f["question"], prefix_k=args.prefix_k,
                                                        cpu_embed_weight=cpu_emb)
                    ws_s = apply_wsp_ridge_readout(u_f, q_f, wsp_w, wsp_b)
                    per_arm["wsp_ridge_rerank"].append(eval_verified(f, ws_s, float(ws_s.max())))

                for arm, ad_path, btag in (
                    ("gist_ptr_untrained", step0_path, "untrained"),
                    ("gist_ptr_trained", Path(trained["path"]), "trained"),
                    ("gist_ptr_reversed", Path(trained["path"]), "trained"),
                    ("gist_ptr_shuffled", Path(trained["path"]), "trained"),
                ):
                    with _maybe_burst(guard, f"code_eval_load_{arm}", 0.0, bursts, active=in_burst, idle=idle_acc):
                        gm.load_adapter(ad_path)

                    def eval_one(fi: int, arm: str = arm, btag: str = btag) -> None:
                        f = dv_frontiers[fi]
                        if not f["unit_ids"]:
                            per_arm[arm].append(eval_verified(f, [], 0.0))
                            if arm == "gist_ptr_trained":
                                trained_logits_cache.append(([], 0.0))
                            return
                        gs = [banks[btag][u] for u in f["unit_ids"]]
                        if arm == "gist_ptr_reversed":
                            ul_rev, sl = gm.score_frontier_units(gs[::-1], pointer_query_suffix(f["question"]),
                                                                 prefix_k=args.prefix_k, use_int8=True)
                            ul = ul_rev.flip(0)
                        elif arm == "gist_ptr_shuffled":
                            perm = shuf_perms[fi]
                            ul, sl = gm.score_frontier_units([gs[p] for p in perm], pointer_query_suffix(f["question"]),
                                                             prefix_k=args.prefix_k, use_int8=True)
                        else:
                            ul, sl = gm.score_frontier_units(gs, pointer_query_suffix(f["question"]),
                                                             prefix_k=args.prefix_k, use_int8=True)
                        sc_list = ul.detach().float().cpu().tolist()
                        sl_val = float(sl.detach().float())
                        per_arm[arm].append(eval_verified(f, sc_list, sl_val))
                        if arm == "gist_ptr_trained":
                            trained_logits_cache.append((sc_list, sl_val))

                    with torch.inference_mode():
                        _bursted(list(range(len(dv_frontiers))), eval_one, label=f"code_eval_{arm}", guard=guard,
                                 device=device, per_burst=args.eval_items_per_burst, cooldown_s=args.cooldown_s,
                                 bursts=bursts, pace_every=2, item_sleep_s=args.eval_item_sleep_ms / 1000.0,
                                 active=in_burst, idle=idle_acc)

                # Residual Tier-0 + Gist reranking arm (zero extra GPU passes!)
                for fi, f in enumerate(dv_frontiers):
                    sc_list, sl_val = trained_logits_cache[fi]
                    n_u = len(f["unit_ids"])
                    if n_u == 0:
                        per_arm["gist_ptr_residual"].append(eval_verified(f, [], 0.0))
                        continue
                    t0_z = _zscore([float(n_u - i) for i in range(n_u)])
                    g_z = _zscore(sc_list)
                    per_arm["gist_ptr_residual"].append(eval_verified(f, (t0_z + 0.5 * g_z).tolist(), sl_val))

            summaries = {}
            for arm, rows in per_arm.items():
                lm_tot = sum(r["lexmiss_total"] for r in rows)
                unseen = [r for r in rows if r["unseen_file"]]
                summaries[arm] = {
                    f"complete@{args.open_k}": round(sum(r["complete"] for r in rows) / max(1, len(rows)), 4),
                    f"doc_recall@{args.open_k}": round(sum(r["doc_recall"] for r in rows) / max(1, len(rows)), 4),
                    f"lexmiss@{args.open_k}": round(sum(r["lexmiss_hits"] for r in rows) / max(1, lm_tot), 4),
                    f"unseen_file_complete@{args.open_k}": round(
                        sum(r["complete"] for r in unseen) / max(1, len(unseen)), 4),
                    "suff_auroc": auroc([r["suff_y"] for r in rows], [r["suff_s"] for r in rows]),
                    "sha_failures": sum(r["sha_failures"] for r in rows),
                    "n_dev": len(rows), "n_unseen_file": len(unseen),
                }
            tr_c = [r["complete"] for r in per_arm["gist_ptr_trained"]]
            paired = {
                other: paired_bootstrap_ci(tr_c, [r["complete"] for r in per_arm[other]])
                for other in arm_names if other != "gist_ptr_trained"
            }
            ls = meta["losses"]
            w = max(1, min(20, len(ls) // 4))
            completed_ok = True
            return {
                "experiment": "gist_pointer_first", "mode": "tasks_code", "model": args.model,
                "run_name": args.run_name, "tier0_encoder": args.tier0_encoder,
                "fingerprint": fingerprint[:16], "adapter_sha256": trained["adapter_sha256"][:16],
                "freeze_encoder": bool(args.freeze_encoder),
                "frontier_k": args.frontier_k, "open_k": args.open_k, "prefix_k": args.prefix_k,
                "query_agnostic_bank": bool(args.full_corpus_bank), "bank_coverage": bank_coverage,
                "bank_digests": bank_digests, "n_encoded_units": len(needed_uids),
                "wsp_warm_start": wsp_warm, "bank_health": bank_health,
                "frontier_oracle_complete": round(sum(f["frontier_sufficient"] for f in dv_frontiers)
                                                  / max(1, len(dv_frontiers)), 4),
                "train": {
                    "steps": step, "accum_steps": args.accum_steps, "nonfinite": meta["nonfinite"],
                    "loss_first_window": round(sum(ls[:w]) / w, 4) if ls else None,
                    "loss_last_window": round(sum(ls[-w:]) / w, 4) if ls else None,
                    "loss_decreased": bool(ls) and sum(ls[-w:]) / w < sum(ls[:w]) / w,
                },
                "arms": summaries,
                "paired_complete_vs_trained": paired,
                "train_bursts": meta.get("train_bursts", []),
                "bursts": [_burst_summary(b) for b in bursts],
                "wall_s": round(time.perf_counter() - t_start, 1),
            }
        finally:
            model = gm = opt = params = plist = slots = slot_chunks = mem = ul = sl = loss = q_losses = banks = None  # noqa: F841
            cpu_emb = g = p = gnorm = None  # noqa: F841
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if guard is not None:
                guard.stop(raise_on_trip=completed_ok)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pointer-first multi-query fractal gist frontier reranker + WSP readout.")
    p.add_argument("--mode", choices=("synthetic", "tasks_code"), default="synthetic")
    p.add_argument("--model", choices=MODELS, default="qwen3_1.7b")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--run-name", default="gist_ptr_synth_v1")
    p.add_argument("--tasks-dir", type=Path, default=None)
    p.add_argument("--tier0-encoder", choices=("bge", "hashing"), default="bge")
    p.add_argument("--max-train-tasks", type=int, default=0)
    p.add_argument("--max-dev-tasks", type=int, default=0)
    p.add_argument("--full-corpus-bank", action=argparse.BooleanOptionalAction, default=True,
                   help="encode all active snapshot units query-blind (default True); disable only for fast dry runs")
    p.add_argument("--steps", type=int, default=120, help="optimizer steps (each sees accum_steps x 5 queries)")
    p.add_argument("--accum-steps", type=int, default=2)
    p.add_argument("--eval-worlds", type=int, default=16)
    p.add_argument("--frontier-k", type=int, default=16)
    p.add_argument("--open-k", type=int, default=4)
    p.add_argument("--prefix-k", type=int, default=8)
    p.add_argument("--n-slots", type=int, default=64)
    p.add_argument("--pointer-rank", type=int, default=256)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr-mem", type=float, default=1e-3)
    p.add_argument("--lr-ptr", type=float, default=3e-4, help="learning rate for _PointerHead controller")
    p.add_argument("--freeze-encoder", action=argparse.BooleanOptionalAction, default=True,
                   help="freeze WSP-warm-started encoder & train pointer controller on INT8 banks (default True)")
    p.add_argument("--n-decoys", type=int, default=3, help="near-miss hop-2 decoys per synthetic chain")
    p.add_argument("--bridge-swap-weight", type=float, default=1.5,
                   help="counterfactual bridge-swap margin loss weight during synthetic training")
    p.add_argument("--steps-per-burst", type=int, default=12)
    p.add_argument("--eval-items-per-burst", type=int, default=24)
    p.add_argument("--save-every", type=int, default=24)
    p.add_argument("--pace-every", type=int, default=1)
    p.add_argument("--cooldown-s", type=float, default=5.0)
    p.add_argument("--layer-pace-every", type=int, default=2)
    p.add_argument("--layer-pace-ms", type=float, default=40.0)
    p.add_argument("--encode-item-sleep-ms", type=float, default=300.0)
    p.add_argument("--eval-item-sleep-ms", type=float, default=150.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-seed", type=int, default=20261202)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)
    try:
        res = run_tasks_code_pointer(args) if args.mode == "tasks_code" else run_synthetic_pointer(args)
    except Exception as exc:
        res = {"experiment": "gist_pointer_first", "error": repr(exc), "traceback": traceback.format_exc()[-4000:]}
        _write_receipt(res, PTR_RUNS_DIR / args.run_name / "receipt.json")
        raise
    out_main = PTR_RUNS_DIR / args.run_name / "receipt.json"
    n = _write_receipt(res, out_main)
    if args.out is not None:
        _write_receipt(dict(res), args.out)
    paired_key = "paired_complete_vs_trained" if args.mode == "tasks_code" else "paired_complete4_vs_trained"
    print(json.dumps({"receipt_bytes": n, "train": res["train"], "wsp_warm_start": res["wsp_warm_start"],
                      "arms": res["arms"], paired_key: res[paired_key]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
