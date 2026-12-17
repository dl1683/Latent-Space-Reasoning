"""Gate 4b: latent two-hop panel on the corpus-first tasks_code benchmark (equal K verified opens).

Question: does a latent hop-2 clue (hop-1 units' layer-l0 KV checkpoints composed globally ->
one-line clue -> second whole-corpus Tier-0 lookup, zero raw file opens) find evidence files
that hop-1 retrieval and text-side reseeding miss, at the same open budget?

Contract (reuses Gate 4a pieces: frozen-manifest corpus load, `OpenLedger` real disk opens with
sha256 verification, `_UnitBm25`, `_paired_bootstrap_ci`; exact McNemar from the retrieval-head
pilot):
  - One Tier-0 Atlas over all pinned files (Gate 4a chunking), one Tier-1 bank built ONCE over
    the whole corpus (`--kv-dir`, reused across smoke/train/dev runs) by `engine.sync_tier1`.
  - Every arm opens at most K spans through a fresh `OpenLedger`; every two-hop arm uses
    `engine.merge_two_hop`: the first K-Q2 hop-1 pointers + Q2 NEW hop-2 pointers. Hop-1 is the
    calibrated graph-free Tier-0 lookup (`steps=0`, n_seeds=K) in every Atlas arm.
  - CPU arms: blind_bm25, flat_dense, iter_hybrid_reseed (Gate 4a dense+BM25 RRF: open K/2,
    reseed with the opened snippets, open the rest), atlas_seed_only, iter_hybrid_reseed_strong
    (opens hop-1 K-Q2 spans, reseeds the same Tier-0 lookup with the opened snippets),
    atlas_sig_2hop (clue = Tier-0 sparse-signature terms of the hop-1 seeds; zero LLM).
  - GPU arms (same Qwen3 prompt and decode): atlas_qonly_2hop (empty memory),
    atlas_latent_2hop_swapped (identical hop-1 pointers; memory = binding-verified checkpoints
    of units from files outside the hop-1 seeds -- label-blind -- slot-count matched to each
    seed in seed order), atlas_latent_2hop (`Atlas.orient(deep=True)`).
  - Hop-1 seeds H <= K-Q2: latent memory never covers a span the raw controls could not open.
  - Paired 95% bootstrap CIs + exact McNemar for atlas_latent_2hop vs every other arm.
  - Latency covers lookups + opens only (uncached Tier-0 lookups in every arm); diagnostics
    run after the clock stops.

Thermal: GpuThermalGuard 74/70/65C, AC required, max 480 s per burst, exactly one arm per burst,
at most 25 tasks and ~85% of the burst budget (adaptive from the slowest observed task); Tier-1
sync bursts are sized the same way. SDPA backend + VRAM envelope preflight before any arm.
CPU arms finish before the model loads.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import contextlib
import gc
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile
import sys
import time
import traceback
from typing import Any, Callable, Mapping, Sequence

import numpy as np

if not __package__:  # direct `python atlas/benchmarks/<file>.py`: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.benchmarks._output_guard import fresh_untracked_output_path, write_text_exclusive
from atlas.benchmarks.gate4a_code_panel import (
    ROOT,
    TASKS_CODE_DIR,
    _CachedQueryEncoder,
    _paired_bootstrap_ci,
    _UnitBm25,
)
from atlas.benchmarks.native_kv_corpus_pilot import _burst
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.benchmarks.wsp_checkpoint_joint_pilot import resolve_snapshot
from atlas.benchmarks.wsp_retrieval_head_pilot import mcnemar
from atlas.embed import (
    Encoder,
    HashingEncoder,
    LocalTransformerEncoder,
    discover_default_bge_snapshot,
    discover_default_nomic_snapshot,
)
from atlas.engine import (
    Atlas,
    OrientationResult,
    clean_clue,
    hop2_query,
    latent_hop_clue,
    merge_two_hop,
    sync_tier1,
)
from atlas.gpu_guard import GpuThermalGuard, resolve_nvidia_smi_index
from atlas.kv_reader import (
    CHAT_QUERY_TAIL,
    CHAT_SINK_PREFIX,
    HOP_CLUE_INSTRUCTION,
    KvBankStore,
    NativeKvReader,
    hop_clue_suffix,
)
from atlas.native_generate import generate_from_bank
from atlas.snapshot import AtlasSnapshot, Pointer

MODELS = ("qwen3_4b", "qwen3_1.7b")
CPU_ARMS = ("blind_bm25", "flat_dense", "iter_hybrid_reseed", "atlas_seed_only", "atlas_real_graph",
            "iter_hybrid_reseed_strong", "atlas_sig_2hop")
GPU_ARMS = ("raw_text_2hop", "atlas_qonly_2hop", "atlas_latent_2hop_swapped", "atlas_latent_2hop")
ARMS = CPU_ARMS + GPU_ARMS
TARGET = "atlas_latent_2hop"
CONTROLS = tuple(a for a in ARMS if a != TARGET)
TASKS_PER_BURST = 25
SYNC_UNITS_PER_BURST = 256
SYNC_UNITS_FIRST_BURST = 32  # later sync bursts are sized from the observed per-unit time
BURST_FILL = 0.85  # fraction of max_burst_s a burst may plan to use
RRF_K = 20.0
RECEIPT_LIMIT = 100_000
SNIPPET_CHARS = 350
SIG_TERMS = 8
SWAP_SEED = 20261202
N_EXAMPLES = 8
EXAMPLE_CHARS = 160
CHUNKING = {"min_bytes": 400, "max_bytes": 1200, "max_subspans": 2}


# --------------------------------------------------------------------------- data + Tier 0


def load_tasks_code(tasks_dir: Path, split: str) -> tuple[dict[str, bytes], list[dict[str, Any]]]:
    """Corpus-first frozen load: every pinned file's sha256 is checked against MANIFEST.json
    before any task is read; returns (raw_files, tasks of `split`)."""
    tasks_dir = Path(tasks_dir)
    manifest = json.loads((tasks_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    snapshot = json.loads((tasks_dir / "snapshot.json").read_text(encoding="utf-8"))
    hashes: dict[str, str] = manifest["file_sha256"]
    raw_files: dict[str, bytes] = {}
    for src_id in sorted(snapshot["files"]):
        raw = snapshot["files"][src_id]["text"].encode("utf-8")
        if hashes.get(src_id) != hashlib.sha256(raw).hexdigest():
            raise RuntimeError(f"Corpus manifest SHA-256 mismatch on {src_id}")
        raw_files[src_id] = raw
    tasks = [
        json.loads(line)
        for line in (tasks_dir / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tasks = [t for t in tasks if t.get("split") == split]
    if not tasks:
        raise RuntimeError(f"No tasks found for split={split!r}")
    return raw_files, tasks


def make_tier0_encoder(kind: str, dim: int = 256) -> Encoder:
    """CPU-only Tier-0 encoder (the GPU stays free for the reader)."""
    if kind == "hash":
        return HashingEncoder(dim=dim, seed=20261202)
    if kind not in ("bge", "nomic"):
        raise ValueError(f"unsupported encoder {kind!r}")
    snap = discover_default_nomic_snapshot() if kind == "nomic" else discover_default_bge_snapshot()
    if snap is None:
        raise RuntimeError(f"Local {kind} snapshot not found.")
    return LocalTransformerEncoder(
        snap,
        dim=dim,
        matryoshka=kind == "nomic",
        pooling="cls" if kind == "bge" else "mean",
        doc_prefix="search_document: " if kind == "nomic" else "",
        query_prefix="search_query: " if kind == "nomic" else "Represent this sentence for searching relevant passages: ",
        trust_remote_code=kind == "nomic",
        batch_size=6,
        device="cpu",
    )


def build_tier0(raw_files: dict[str, bytes], encoder: Encoder) -> Atlas:
    snap = AtlasSnapshot.build_from_sources(
        sorted(raw_files.items()), encoder, max_degree=16, enable_moments=True, **CHUNKING
    )
    return Atlas(snap, encoder)


# --------------------------------------------------------------------------- arm helpers


def signature_clue(state: Any, pointers: Sequence[Pointer], query: str, *, n_terms: int = SIG_TERMS) -> str:
    """Zero-LLM control clue: delegates to `atlas.engine.signature_clue` with benchmark default SIG_TERMS."""
    from atlas.engine import signature_clue as _engine_signature_clue

    return _engine_signature_clue(state, pointers, query, n_terms=n_terms)


def swap_pointers(
    seeds: Sequence[Pointer],
    pool: Sequence[Pointer],
    *,
    exclude_sources: set[str],
    seed: int,
    slots: Mapping[int, int] | None = None,
) -> list[Pointer]:
    """Content-swapped memory: one distinct unit per seed from files outside `exclude_sources`
    (label-blind: the caller passes only the hop-1 seed files), in seed order, choosing
    uniformly among the candidates whose composed slot count (`slots[unit_id]`; byte length if
    None) is closest to the seed's, so the memory dose and trailing-unit drops match.
    Deterministic in `seed`."""
    rng = random.Random(seed)
    eligible = [p for p in pool if p.source_id not in exclude_sources]
    if len(eligible) < len(seeds):
        raise RuntimeError(f"only {len(eligible)} unrelated units for {len(seeds)} swaps")
    if slots is None:
        def size(p: Pointer) -> int:
            return p.byte_end - p.byte_start
    else:
        def size(p: Pointer) -> int:
            return int(slots[p.unit_id])
    used: set[int] = set()
    out: list[Pointer] = []
    for s in seeds:
        n = size(s)
        free = [p for p in eligible if p.unit_id not in used]
        best = min(abs(size(p) - n) for p in free)
        pick = rng.choice([p for p in free if abs(size(p) - n) == best])
        used.add(pick.unit_id)
        out.append(pick)
    return out


def unit_slot_count(reader: NativeKvReader, text: str, max_length: int) -> int:
    """Composed slots of one unit exactly as `encode_unit` tokenizes it (CPU tokenizer only)."""
    ids = reader.tokenizer(
        f"{reader.sink_prefix}- {text}\n", add_special_tokens=True, truncation=True, max_length=max_length,
        return_tensors="pt",
    )["input_ids"]
    return int(ids.shape[1]) - int(reader.sink_len)


def task_outcome(opened_docs: Sequence[str], task: dict[str, Any]) -> dict[str, Any]:
    """Gate 4a scoring: evidence-doc recall / completeness and lexical-miss subset."""
    opened = set(opened_docs)
    gold = set(task.get("evidence_docs", []))
    hit = len(gold & opened)
    lm = set(task.get("lexical_miss_docs", []))
    lm_hit = len(lm & opened)
    return {
        "recall": hit / len(gold) if gold else 0.0,
        "complete": bool(gold) and hit == len(gold),
        "lm": bool(lm),
        "lm_recall": lm_hit / len(lm) if lm else 0.0,
        "lm_complete": bool(lm) and lm_hit == len(lm),
    }


def open_pointers(
    ledger: OpenLedger, ptrs: Sequence[Pointer], *, limit: int, seen: set[int]
) -> tuple[list[str], list[str]]:
    """Real verified opens (distinct units, at most `limit`); only verified bytes are returned."""
    docs: list[str] = []
    snippets: list[str] = []
    opened = 0
    for p in ptrs:
        if opened >= limit or ledger.calls >= ledger.max_calls:
            break
        if p.unit_id in seen:
            continue
        seen.add(p.unit_id)
        data = ledger.open(p.source_id, p.byte_start, p.byte_end, p.sha256)
        if data is None:
            continue
        opened += 1
        docs.append(p.source_id)
        snippets.append(data[:SNIPPET_CHARS].decode("utf-8", errors="replace"))
    return docs, snippets


def chat_parity_gate(reader: NativeKvReader, texts: Sequence[str], question: str) -> dict[str, Any]:
    """The composed layout (sink + '- unit\\n'... + hop_clue_suffix) must equal the tokenizer's
    no-think chat template, both as a string and as token IDs."""
    tok = reader.tokenizer
    mem = "".join(f"- {t}\n" for t in texts)
    suffix = hop_clue_suffix(question)
    raw = CHAT_SINK_PREFIX + mem + suffix
    tmpl = tok.apply_chat_template(
        [{"role": "user", "content": mem + suffix[: -len(CHAT_QUERY_TAIL)]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    cat = list(reader.sink_ids[0].tolist())
    for t in texts:
        cat += reader._unit_ids(t, 1 << 20)[0, reader.sink_len:].tolist()
    cat += tok.encode(suffix, add_special_tokens=False)
    string_ok = tmpl == raw
    ids_ok = tok.encode(raw, add_special_tokens=True) == cat
    return {"template_string_match": bool(string_ok), "token_id_match": bool(ids_ok),
            "passed": bool(string_ok and ids_ok), "units": len(texts)}


def summarize_arm(rows: list[dict[str, Any]], *, open_budget: int | None = None) -> dict[str, Any]:
    n = len(rows)
    lm_rows = [r for r in rows if r["lm"]]
    lat = [r["latency_ms"] for r in rows]
    target_k = int(open_budget) if open_budget is not None else max((r["calls"] for r in rows), default=0)
    out: dict[str, Any] = {
        "n_tasks": n,
        "complete_rate": round(sum(r["complete"] for r in rows) / max(n, 1), 4),
        "complete_count": int(sum(r["complete"] for r in rows)),
        "mean_doc_recall": round(float(np.mean([r["recall"] for r in rows])) if rows else 0.0, 4),
        "lexmiss_n": len(lm_rows),
        "lexmiss_complete_rate": round(sum(r["lm_complete"] for r in lm_rows) / len(lm_rows), 4) if lm_rows else 0.0,
        "lexmiss_mean_recall": round(float(np.mean([r["lm_recall"] for r in lm_rows])), 4) if lm_rows else 0.0,
        "open_calls_total": int(sum(r["calls"] for r in rows)),
        "open_verified_total": int(sum(r["verified"] for r in rows)),
        "mean_verified_opens": round(sum(r["verified"] for r in rows) / max(n, 1), 3),
        "exact_budget_tasks": int(sum(r["verified"] == target_k for r in rows)),
        "open_rejections": int(sum(r["rejected"] for r in rows)),
        "budget_denied_total": int(sum(r["denied"] for r in rows)),
        "max_opens_per_task": int(max((r["calls"] for r in rows), default=0)),
        "min_opens_per_task": int(min((r["verified"] for r in rows), default=0)),
        "mean_opened_bytes": int(round(sum(r["bytes"] for r in rows) / max(n, 1))),
        "latency_p50_ms": round(float(np.percentile(lat, 50)), 2) if lat else 0.0,
        "latency_p95_ms": round(float(np.percentile(lat, 95)), 2) if lat else 0.0,
        "arm_seconds": round(sum(lat) / 1000.0, 2),
    }
    if any("hop2_added" in r for r in rows):
        out["mean_hop2_added"] = round(float(np.mean([r.get("hop2_added", 0) for r in rows])), 3)
        out["empty_clue_tasks"] = int(sum(not r.get("clue") for r in rows))
    if any("hop1_prefix_match" in r for r in rows):
        out["hop1_prefix_match"] = int(sum(bool(r.get("hop1_prefix_match")) for r in rows))
    deep = [r["deep"] for r in rows if r.get("deep")]
    if deep:
        def _mean(key: str) -> float:
            vals = [float(d[key]) for d in deep if key in d]
            return round(float(np.mean(vals)), 4) if vals else 0.0

        out["latent"] = {
            "status_counts": dict(Counter(d["status"] for d in deep)),
            "mode_counts": dict(Counter(d.get("mode", "none") for d in deep)),
            "mean_units_used": _mean("units_used"),
            "units_dropped_total": int(sum(d.get("units_dropped", 0) for d in deep)),
            "mean_composed_tokens": _mean("composed_tokens"),
            "mean_compose_s": _mean("compose_s"),
            "mean_decode_s": _mean("decode_s"),
            "mean_generated_tokens": _mean("generated_tokens"),
            "stop_reasons": dict(Counter(d.get("stop_reason", "none") for d in deep)),
        }
    return out


def paired_stats(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, Any]:
    vec = lambda rows, key: np.array([float(r[key]) for r in rows], dtype=np.float64)  # noqa: E731
    lm_idx = [i for i, r in enumerate(a) if r["lm"]]
    a_lm = [a[i] for i in lm_idx]
    b_lm = [b[i] for i in lm_idx]
    return {
        "complete": _paired_bootstrap_ci(vec(a, "complete"), vec(b, "complete")),
        "doc_recall": _paired_bootstrap_ci(vec(a, "recall"), vec(b, "recall")),
        "lexmiss_complete": _paired_bootstrap_ci(vec(a_lm, "lm_complete"), vec(b_lm, "lm_complete")),
        "lexmiss_recall": _paired_bootstrap_ci(vec(a_lm, "lm_recall"), vec(b_lm, "lm_recall")),
        "mcnemar_complete": mcnemar([r["complete"] for r in a], [r["complete"] for r in b]),
        "mcnemar_lexmiss_complete": mcnemar([r["lm_complete"] for r in a_lm], [r["lm_complete"] for r in b_lm]),
        "n": len(a),
        "lexmiss_n": len(lm_idx),
    }


def _compact_burst(b: dict[str, Any]) -> dict[str, Any]:
    t = b.get("telemetry") or {}
    return {
        "burst": b.get("burst"),
        "s": b.get("seconds"),
        "peak_c": t.get("peak_temp_c"),
        "mean_w": t.get("mean_power_w"),
        "joules": t.get("est_gpu_joules"),
        "vram_mib": t.get("peak_vram_mib"),
        "cool": t.get("cooldown_pauses"),
        "alloc_mib": b.get("peak_cuda_alloc_mib"),
    }


def _arm_cost(bursts: list[dict[str, Any]], arm: str) -> dict[str, float]:
    mine = [b for b in bursts if str(b.get("burst", "")).startswith(f"{arm}_t")]
    return {
        "gpu_bursts": len(mine),
        "gpu_burst_seconds": round(sum(float(b.get("s") or 0.0) for b in mine), 2),
        "gpu_joules": round(sum(float(b.get("joules") or 0.0) for b in mine), 1),
    }


def _tier1_disk_estimate(reader: NativeKvReader, n_units: int, max_length: int, l0: int) -> int:
    """Upper bound on new object bytes: units x slots x [2*l0*Hkv*(D+2) + 2*hidden + 4] plus 15%
    ZIP/metadata overhead (superseded objects stay on disk until gc)."""
    per_slot = 2 * l0 * reader.n_kv_heads * (reader.head_dim + 2) + 2 * reader.hidden_size + 4
    return int(1.15 * per_slot * max_length * n_units)


def _vram_preflight(reader: NativeKvReader, max_composed_tokens: int) -> dict[str, Any]:
    """Refuse a run unless a FUSED SDPA backend (cuDNN/Flash/MemEff, NO math fallback) executes
    cleanly at the ACTUAL compose geometry (max_composed_tokens, GQA, rectangular bool mask) and
    fits within 85% of free VRAM."""
    out: dict[str, Any] = {"device": str(reader.device)}
    if not str(reader.device).startswith("cuda"):
        out["checked"] = False
        return out
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    import torch.nn.functional as F

    cudnn = bool(torch.backends.cuda.cudnn_sdp_enabled())
    flash = bool(torch.backends.cuda.flash_sdp_enabled())
    mem_eff = bool(torch.backends.cuda.mem_efficient_sdp_enabled())
    n = int(max_composed_tokens)
    bank = 2 * reader.n_layers * reader.n_kv_heads * reader.head_dim * 2 * n
    n_q_heads = int(getattr(reader.model.config, "num_attention_heads", reader.n_kv_heads))
    probe_ok = False
    fused_ms = 0.0
    fused_peak_mib = 0.0
    query_peak_mib = 0.0
    try:
        t_k = max(32, n)
        t_q = max(16, t_k - int(reader.sink_len))
        fused_bks = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
        with torch.inference_mode():
            # 1. Compose geometry probe (rectangular causal bool mask + GQA, incremental peak)
            torch.cuda.synchronize()
            base_alloc = int(torch.cuda.memory_allocated())
            torch.cuda.reset_peak_memory_stats()
            q = torch.randn((1, n_q_heads, t_q, reader.head_dim), device=reader.device, dtype=reader.dtype)
            k = torch.randn((1, reader.n_kv_heads, t_k, reader.head_dim), device=reader.device, dtype=reader.dtype)
            v = torch.randn((1, reader.n_kv_heads, t_k, reader.head_dim), device=reader.device, dtype=reader.dtype)
            mask = torch.ones((1, 1, t_q, t_k), device=reader.device, dtype=torch.bool).tril(diagonal=t_k - t_q)
            t0 = time.perf_counter()
            with sdpa_kernel(fused_bks):
                res = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, enable_gqa=(n_q_heads != reader.n_kv_heads)
                )
            torch.cuda.synchronize()
            fused_ms = (time.perf_counter() - t0) * 1000.0
            fused_peak_mib = max(0, int(torch.cuda.max_memory_allocated()) - base_alloc) / (1024.0 * 1024.0)
            ok1 = bool(torch.isfinite(res).all().item())
            del q, k, v, mask, res
            # 2. Cached query prefill probe matching Transformers expanded-head masked SDPA
            torch.cuda.synchronize()
            base_alloc2 = int(torch.cuda.memory_allocated())
            torch.cuda.reset_peak_memory_stats()
            q2 = torch.randn((1, n_q_heads, 64, reader.head_dim), device=reader.device, dtype=reader.dtype)
            k2 = torch.randn((1, n_q_heads, t_k + 64, reader.head_dim), device=reader.device, dtype=reader.dtype)
            v2 = torch.randn((1, n_q_heads, t_k + 64, reader.head_dim), device=reader.device, dtype=reader.dtype)
            m2 = torch.ones((1, 1, 64, t_k + 64), device=reader.device, dtype=torch.bool).tril(diagonal=t_k)
            with sdpa_kernel(fused_bks):
                r2 = F.scaled_dot_product_attention(q2, k2, v2, attn_mask=m2, enable_gqa=False)
            torch.cuda.synchronize()
            query_peak_mib = max(0, int(torch.cuda.max_memory_allocated()) - base_alloc2) / (1024.0 * 1024.0)
            ok2 = bool(torch.isfinite(r2).all().item())
            del q2, k2, v2, m2, r2
            probe_ok = ok1 and ok2
            torch.cuda.empty_cache()
    except Exception as exc:
        out["probe_error"] = repr(exc)
        probe_ok = False
    # Budget 2x full BF16 bank + measured fused SDPA peak headroom (min 256 MiB for MLP/decode scratch).
    peak_headroom = max(256 << 20, int(max(fused_peak_mib, query_peak_mib) * 2.0) << 20)
    need = 2 * bank + peak_headroom
    free, total = torch.cuda.mem_get_info()
    out.update(
        checked=True, cudnn_sdp=cudnn, flash_sdp=flash, mem_efficient_sdp=mem_eff,
        fused_sdpa_probe_ok=probe_ok, fused_sdpa_ms=round(fused_ms, 2),
        fused_sdpa_peak_mib=round(fused_peak_mib, 1), query_sdpa_peak_mib=round(query_peak_mib, 1),
        envelope_mib=need >> 20, free_mib=int(free) >> 20, total_mib=int(total) >> 20,
    )
    out["passed"] = bool(probe_ok and need < 0.85 * free)
    return out


# --------------------------------------------------------------------------- panel


def run_panel(
    *,
    split: str = "dev",
    model: str = "qwen3_4b",
    l0: int = 2,
    max_length: int = 320,
    open_budget: int = 10,
    hop1_seeds: int = 6,
    q2: int = 3,
    max_composed_tokens: int = 1280,
    arms: Sequence[str] | None = None,
    max_tasks: int | None = None,
    smoke_subset: bool = False,
    kv_dir: Path | None = None,
    encoder: str = "bge",
    dim: int = 256,
    max_new_tokens: int = 32,
    max_burst_s: float = 480.0,
    cooldown_s: float = 5.0,
    tasks_dir: Path = TASKS_CODE_DIR,
    reader_factory: Callable[[], NativeKvReader] | None = None,
    guard_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Run the panel. `reader_factory`/`guard_factory` replace the real Qwen3 reader and
    thermal guard (CPU tests only)."""
    t0 = time.perf_counter()
    K, Q2, H = int(open_budget), int(q2), int(hop1_seeds)
    if model not in MODELS:
        raise ValueError(f"unsupported model {model!r}; allowed: {MODELS}")
    if not (1 <= l0 and 2 <= max_length and K >= 2 and 1 <= Q2 < K and 1 <= H <= K - Q2
            and 1 <= max_new_tokens <= 512):
        raise ValueError(
            "need l0>=1, max_length>=2, K>=2, 1<=q2<K, 1<=hop1_seeds<=K-q2, 1<=max_new_tokens<=512"
        )
    if max_tasks is not None and max_tasks < 1:
        raise ValueError("max_tasks must be >= 1")
    if smoke_subset and max_tasks is None:
        raise ValueError("smoke_subset is only allowed when max_tasks is set")
    selected = list(ARMS) if not arms else [a for a in ARMS if a in set(arms)]
    unknown = sorted(set(arms or ()) - set(ARMS))
    if unknown or not selected:
        raise ValueError(f"unknown or empty arm selection {unknown or list(arms or ())}; allowed: {ARMS}")
    gpu_arms = [a for a in selected if a in GPU_ARMS]
    if gpu_arms and reader_factory is None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(f"GPU arms {gpu_arms} need CUDA; run a CPU subset with --arms")
    kv_dir = Path(kv_dir) if kv_dir is not None else ROOT / f"data_local/kv_banks/tasks_code_{model}_l{l0}"

    raw_files, tasks = load_tasks_code(tasks_dir, split)
    if max_tasks is not None:
        tasks = tasks[:max_tasks]
    enc = _CachedQueryEncoder(make_tier0_encoder(encoder, dim))
    t_build = time.perf_counter()
    atlas = build_tier0(raw_files, enc)
    t_build = time.perf_counter() - t_build
    snap = atlas.snapshot
    state = atlas.head().payload
    n_units = int(snap._n)
    unit_ptrs = [snap._pointer_at(u) for u in range(n_units)]
    unit_texts: list[str] = []  # harness-only (BM25 + launch gate); Atlas orient never reads these
    for p in unit_ptrs:
        span = raw_files[p.source_id][p.byte_start: p.byte_end]
        if hashlib.sha256(span).hexdigest() != p.sha256:
            raise RuntimeError(f"Unit pointer SHA-256 verification failed on {p.source_id}")
        unit_texts.append(span.decode("utf-8", errors="replace"))
    bm25 = _UnitBm25(unit_texts)
    pool = [state.pointers[int(u)] for u in state.active_ids]
    q_raw_all = enc.encode_queries([t["question"] for t in tasks])
    n1 = K - Q2

    def lookup(text: str, k: int = K) -> OrientationResult:
        """Calibrated graph-free Tier-0 lookup, identical to the deep path's calls: hop 1 ranks K,
        hop 2 ranks K + Q2 (`lookup2`) so Q2 new pointers exist. Uncached, so every arm pays the
        same lookup cost the deep path pays (query vectors are cached for all arms alike)."""
        return atlas.orient(text, k=k, n_seeds=k, steps=0, transport_quota=0, empty_seed_floor=0.0)

    def lookup2(text: str) -> OrientationResult:
        return lookup(text, K + Q2)

    def dense_topk(q_raw: np.ndarray, k: int) -> list[Pointer]:
        sc = state.z_matrix @ state.center_vector(q_raw)
        top = np.argsort(-sc, kind="stable")[: min(k, len(sc))]
        return [state.pointers[int(state.active_ids[i])] for i in top]

    def hybrid_rrf(q_text: str, q_raw: np.ndarray, k: int) -> list[Pointer]:
        """Gate 4a dense + BM25 reciprocal-rank fusion (rank constant 20)."""
        depth = max(k * 3, 32)
        rrf: dict[int, float] = defaultdict(float)
        for r, uid in enumerate(bm25.search(q_text, top_k=depth)):
            rrf[int(uid)] += 1.0 / (RRF_K + r)
        for r, p in enumerate(dense_topk(q_raw, depth)):
            rrf[p.unit_id] += 1.0 / (RRF_K + r)
        return [unit_ptrs[uid] for uid, _ in sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]

    swap_slots: dict[int, int] = {}

    rows: dict[str, list[dict[str, Any]]] = {}
    examples: dict[str, list[str]] = {}
    bursts: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "benchmark": "gate4b_latent_2hop_code_panel",
        "split": split, "model": model, "l0": l0, "max_length": max_length, "open_budget_k": K,
        "hop1_seeds": H, "q2": Q2, "max_composed_tokens": int(max_composed_tokens), "max_new_tokens": max_new_tokens, "encoder_id": snap.encoder_id,
        "n_corpus_files": len(raw_files), "n_atlas_units": n_units, "n_tasks": len(tasks),
        "max_tasks": max_tasks, "arms": selected,
        "protocol": {
            "allocation": f"{n1} hop-1 + {Q2} NEW hop-2 (engine.merge_two_hop); single-hop arms open top-{K}",
            "hop1": f"atlas.orient(steps=0, k=n_seeds={K}, transport_quota=0, empty_seed_floor=0)",
            "hop2": f"same lookup on question + clue (or opened snippets) ranking {K + Q2} candidates",
            "clue_prompt": HOP_CLUE_INSTRUCTION, "sink": CHAT_SINK_PREFIX, "stop_at_newline": True,
            "swap": "label-blind: files outside the hop-1 seeds; slot-count matched per seed, seed order",
            "reseed": f"opened hop-1 snippets ({SNIPPET_CHARS} chars each) appended to the question",
            "rrf_reseed": f"Gate 4a: open {K // 2} dense+BM25 RRF spans, reseed with their snippets, open the rest",
            "latency": "uncached Tier-0 lookups + verified opens (+ Tier-1 hop for GPU arms); diagnostics excluded",
        },
        "build_seconds": round(t_build, 2),
    }

    with tempfile.TemporaryDirectory(prefix="atlas_gate4b_frozen_") as disk_root_str:
        disk_root = Path(disk_root_str)
        disk_paths: dict[str, Path] = {}
        for src_id, raw in raw_files.items():
            path = disk_root / src_id
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            disk_paths[src_id] = path

        def run_task(arm: str, i: int, pace: Callable[[str], None] | None = None,
                     store: KvBankStore | None = None, reader: NativeKvReader | None = None) -> dict[str, Any]:
            task = tasks[i]
            q = task["question"]
            ledger = OpenLedger(disk_paths, max_calls=K, max_bytes=K * 2048)
            seen: set[int] = set()
            extra: dict[str, Any] = {}
            diag: Callable[[], dict[str, Any]] | None = None
            t_q = time.perf_counter()
            if arm == "blind_bm25":
                docs, _ = open_pointers(ledger, [unit_ptrs[u] for u in bm25.search(q, top_k=K)], limit=K, seen=seen)
            elif arm == "flat_dense":
                docs, _ = open_pointers(ledger, dense_topk(q_raw_all[i], K), limit=K, seen=seen)
            elif arm == "iter_hybrid_reseed":
                half = max(1, K // 2)
                docs, snips = open_pointers(ledger, hybrid_rrf(q, q_raw_all[i], half), limit=half, seen=seen)
                if snips:
                    txt = q + "\n" + "\n".join(snips)
                    step2 = hybrid_rrf(txt, np.asarray(enc.encode_queries([txt])[0], dtype=np.float32), 2 * K)
                else:
                    step2 = hybrid_rrf(q, q_raw_all[i], 2 * K)
                d2, _ = open_pointers(ledger, step2, limit=K - ledger.calls, seen=seen)
                docs += d2
            elif arm == "atlas_seed_only":
                docs, _ = open_pointers(ledger, lookup(q).pointers, limit=K, seen=seen)
            elif arm == "atlas_real_graph":
                g_res = atlas.orient(q, k=K, n_seeds=K, steps=3, transport_quota=3, empty_seed_floor=0.0)
                docs, _ = open_pointers(ledger, g_res.pointers, limit=K, seen=seen)
            elif arm == "iter_hybrid_reseed_strong":
                h1 = lookup(q)
                docs, snips = open_pointers(ledger, h1.pointers[:n1], limit=n1, seen=seen)
                h2 = lookup2(q + "\n" + "\n".join(snips)) if snips else None
                ptrs, _, _, added = merge_two_hop(h1, h2, k=K, hop2_quota=Q2)
                d2, _ = open_pointers(ledger, ptrs[n1:], limit=K - ledger.calls, seen=seen)
                docs += d2
                extra.update(hop2_added=added, clue="reseed" if snips else "")
            elif arm == "atlas_sig_2hop":
                h1 = lookup(q)
                clue = clean_clue(signature_clue(state, h1.pointers[:H], q))
                h2 = lookup2(hop2_query(q, clue)) if clue else None
                ptrs, _, _, added = merge_two_hop(h1, h2, k=K, hop2_quota=Q2)
                docs, _ = open_pointers(ledger, ptrs, limit=K, seen=seen)
                extra.update(hop2_added=added, clue=clue)
            elif arm == "raw_text_2hop":
                # Ceiling control: exact same Qwen3 reader + exact same truncated unit token IDs
                # via exact_prefix_bank (zero decode-join-retokenize drift!) + HOP_CLUE_INSTRUCTION.
                assert reader is not None
                h1 = lookup(q)
                seeds = h1.pointers[:H]
                kept_raw: list[str] = []
                used_tok = int(reader.sink_len)
                for p in seeds:
                    t_u = unit_texts[p.unit_id]
                    n_s = int(reader._unit_ids(t_u, max_length).shape[1]) - int(reader.sink_len)
                    if used_tok + n_s > int(max_composed_tokens):
                        break
                    used_tok += n_s
                    kept_raw.append(t_u)
                if pace is not None:
                    pace("raw_text_2hop_before_prefill")
                exact_bank = reader.exact_prefix_bank(kept_raw, max_length=max_length)
                try:
                    if str(reader.device).startswith("cuda"):
                        import torch

                        torch.cuda.synchronize()
                    if pace is not None:
                        pace("raw_text_2hop_after_prefill")
                    out_raw = generate_from_bank(
                        reader, exact_bank, hop_clue_suffix(q), max_new_tokens=max_new_tokens,
                        stop_at_newline=True, checkpoint_fn=pace,
                    )
                finally:
                    exact_bank = None
                clue = clean_clue(out_raw["text"])
                h2 = lookup2(hop2_query(q, clue)) if clue else None
                ptrs, _, _, added = merge_two_hop(h1, h2, k=K, hop2_quota=Q2)
                docs, _ = open_pointers(ledger, ptrs, limit=K, seen=seen)
                extra.update(hop2_added=added, clue=clue, hop1_prefix_match=True,
                             deep={"status": "ok", "mode": "raw_text_exact_ids", "units_used": len(kept_raw),
                                   "units_dropped": len(seeds) - len(kept_raw), "composed_tokens": used_tok,
                                   "prompt_tokens": int(out_raw["prompt_tokens"]),
                                   "generated_tokens": int(out_raw["generated_tokens"]),
                                   "stop_reason": out_raw["stop_reason"]})
            elif arm in ("atlas_latent_2hop", "atlas_qonly_2hop"):
                res = atlas.orient(
                    q, k=K, n_seeds=K, empty_seed_floor=0.0, deep=True, hop1_seeds=H if arm == TARGET else 0,
                    hop2_quota=Q2, max_new_tokens=max_new_tokens, max_composed_tokens=int(max_composed_tokens),
                    checkpoint_fn=pace,
                )
                docs, _ = open_pointers(ledger, res.pointers, limit=K, seen=seen)
                extra.update(
                    hop2_added=int(res.funnel.hop2_added or 0), clue=res.funnel.latent_clue or "",
                    deep=res.funnel.deep_meta,
                )

                def diag(res: OrientationResult = res) -> dict[str, Any]:
                    h1 = lookup(q)
                    return {"hop1_prefix_match": [p.unit_id for p in res.pointers[:n1]]
                            == [p.unit_id for p in h1.pointers[:n1]]}
            elif arm == "atlas_latent_2hop_swapped":
                h1 = lookup(q)
                seeds = h1.pointers[:H]
                swapped = swap_pointers(seeds, pool, exclude_sources={p.source_id for p in seeds},
                                        seed=SWAP_SEED + i, slots=swap_slots)
                meta = latent_hop_clue(store, reader, swapped, q, max_new_tokens=max_new_tokens,
                                       max_composed_tokens=int(max_composed_tokens), checkpoint_fn=pace)
                clue = clean_clue(meta.get("clue", "")) if meta["status"] in ("ok", "partial_memory") else ""
                h2 = lookup2(hop2_query(q, clue)) if clue else None
                ptrs, _, _, added = merge_two_hop(h1, h2, k=K, hop2_quota=Q2)
                docs, _ = open_pointers(ledger, ptrs, limit=K, seen=seen)
                extra.update(hop2_added=added, clue=clue, deep=meta, hop1_prefix_match=True,
                             swap_slot_delta=sum(abs(swap_slots[a.unit_id] - swap_slots[b.unit_id])
                                                 for a, b in zip(seeds, swapped)))
            else:
                raise ValueError(arm)
            latency_ms = (time.perf_counter() - t_q) * 1000.0
            row = task_outcome(docs, task)
            row.update(
                latency_ms=latency_ms, calls=ledger.calls, verified=ledger.verified,
                rejected=ledger.rejected, denied=ledger.budget_denied, bytes=ledger.bytes_read, **extra,
            )
            if diag is not None:
                row.update(diag())
            if ledger.calls > K:
                raise AssertionError(f"{arm}: {ledger.calls} opens > K={K}")
            return row

        # ---- CPU arms first (no model resident)
        for arm in [a for a in selected if a in CPU_ARMS]:
            rows[arm] = [run_task(arm, i) for i in range(len(tasks))]

        # ---- GPU arms: one arm per burst, <= TASKS_PER_BURST tasks per burst
        if gpu_arms:
            guard = guard_factory() if guard_factory is not None else GpuThermalGuard(
                gpu_index=resolve_nvidia_smi_index(0), max_temp_c=74.0, soft_temp_c=67.0, resume_temp_c=63.0,
                max_burst_seconds=max_burst_s, require_ac=True,
            )
            reader: NativeKvReader | None = None
            failed: BaseException | None = None

            def pace(label: str) -> None:
                guard.pace(sleep_s=1.2, duty_sleep_s=0.14)
                guard.checkpoint(label)

            try:
                with _burst(guard, "load_gates", cooldown_s, bursts):
                    guard.checkpoint("before_load")
                    if reader_factory is not None:
                        reader = reader_factory()
                        report["checkpoint"] = "injected"
                    else:
                        snap_dir = resolve_snapshot(model)
                        reader = NativeKvReader(snap_dir, device="cuda:0", sink_prefix=CHAT_SINK_PREFIX)
                        report["checkpoint"] = snap_dir.name
                    guard.checkpoint("after_load")
                    gate = chat_parity_gate(reader, [t[:160] for t in unit_texts[:3]], tasks[0]["question"])
                    guard.checkpoint("after_chat_parity")
                    vram = _vram_preflight(reader, int(max_composed_tokens))
                    report["launch_gates"] = {"chat_token_parity": gate, "vram_sdpa": vram}
                    if not gate["passed"]:
                        raise RuntimeError(f"Launch gate FAILED: {gate}")
                    if vram.get("checked") and not vram["passed"]:
                        raise RuntimeError(f"VRAM/SDPA preflight FAILED: {vram}")

                if (kv_dir / "HEAD").exists():
                    store = KvBankStore.open_existing(kv_dir)
                    if store.fingerprint != reader.fingerprint:
                        raise RuntimeError(f"Tier-1 bank {kv_dir} has a different model fingerprint")
                else:
                    kv_dir.mkdir(parents=True, exist_ok=True)
                    store = KvBankStore(kv_dir, fingerprint=reader.fingerprint)
                # Query-only and raw_text_2hop need no KV bank: skip sync if only those run.
                need_bank = any(a not in ("atlas_qonly_2hop", "raw_text_2hop") for a in gpu_arms)
                only_ids: list[int] | None = None
                if need_bank and smoke_subset:
                    # Diagnostic smoke-only mode: encode only the unique hop-1 + swapped units needed.
                    needed_set: set[int] = set()
                    if "atlas_latent_2hop_swapped" in gpu_arms:
                        for p, text in zip(unit_ptrs, unit_texts):
                            swap_slots[p.unit_id] = unit_slot_count(reader, text, max_length)
                    for i, task in enumerate(tasks):
                        h1_ptrs = lookup(task["question"]).pointers[:H]
                        for p in h1_ptrs:
                            needed_set.add(int(p.unit_id))
                        if "atlas_latent_2hop_swapped" in gpu_arms:
                            for sp in swap_pointers(
                                h1_ptrs, pool, exclude_sources={p.source_id for p in h1_ptrs},
                                seed=SWAP_SEED + i, slots=swap_slots,
                            ):
                                needed_set.add(int(sp.unit_id))
                    only_ids = sorted(needed_set)
                sync_reports: list[dict[str, Any]] = []
                if need_bank:
                    bound_now = store.head().manifest.units
                    target_pool = pool if only_ids is None else [p for p in pool if p.unit_id in set(only_ids)]
                    need_encode = sum(
                        1 for p in target_pool
                        if (e := bound_now.get(str(p.unit_id))) is None or e.source_sha256 != p.binding_sha256
                    )
                    need = _tier1_disk_estimate(reader, need_encode, max_length, l0)
                    free = shutil.disk_usage(kv_dir).free
                    if need > free:
                        raise RuntimeError(f"Tier-1 sync needs ~{need >> 20} MiB, only {free >> 20} MiB free")
                    budget = BURST_FILL * float(max_burst_s)
                    per_burst = SYNC_UNITS_FIRST_BURST
                    while True:
                        with _burst(guard, f"tier1_sync_{len(sync_reports)}", cooldown_s, bursts):
                            rep = sync_tier1(snap, store, reader, sources_text=raw_files, checkpoint_l0=l0,
                                             max_length=max_length, pace_fn=pace, max_units=per_burst,
                                             only_unit_ids=only_ids)
                        sync_reports.append(rep)
                        if rep["remaining"] == 0:
                            break
                        if rep["encoded"] == 0:
                            raise RuntimeError(f"Tier-1 sync stalled: {rep}")
                        per_unit = float(rep["seconds"]) / rep["encoded"]
                        per_burst = int(min(SYNC_UNITS_PER_BURST, max(1, budget / (1.5 * per_unit))))
                head = store.head()
                target_pool = pool if only_ids is None else [p for p in pool if p.unit_id in set(only_ids)]
                bound = sum(1 for p in target_pool if (e := head.manifest.units.get(str(p.unit_id))) is not None
                            and e.source_sha256 == p.binding_sha256)
                encoded = sum(r["encoded"] for r in sync_reports)
                truncated = sum(r["truncated_units"] for r in sync_reports)
                report["tier1"] = {
                    "kv_dir": str(kv_dir.relative_to(ROOT)) if kv_dir.is_relative_to(ROOT) else str(kv_dir),
                    "policy": store.policy(), "synced": need_bank, "smoke_subset_only": bool(smoke_subset),
                    "generation": head.generation, "units": len(head.unit_ids), "active_units_bound": bound,
                    "target_units": len(target_pool),
                    "sync_calls": len(sync_reports), "encoded_this_run": encoded,
                    "already_synced": sync_reports[0]["already_synced"] if sync_reports else None,
                    "truncated_units_this_run": truncated,
                    "truncation_rate_this_run": round(truncated / encoded, 4) if encoded else None,
                    "tokens_dropped_this_run": sum(r["tokens_dropped"] for r in sync_reports),
                    "missing_text": sum(r["missing_text"] for r in sync_reports),
                    "sha_mismatch": sum(r["sha_mismatch"] for r in sync_reports),
                    "encode_put_seconds": round(sum(r["seconds"] for r in sync_reports), 2),
                    "npz_bytes": int(sum((kv_dir / e.npz_file).stat().st_size for e in head.manifest.units.values())),
                }
                if need_bank and bound != len(target_pool):
                    raise RuntimeError(f"Tier-1 binds {bound}/{len(target_pool)} target units (fail closed)")
                if "atlas_latent_2hop_swapped" in gpu_arms and not swap_slots:
                    for p, text in zip(unit_ptrs, unit_texts):
                        swap_slots[p.unit_id] = unit_slot_count(reader, text, max_length)

                atlas.kv_store, atlas.kv_reader = store, reader
                budget = BURST_FILL * float(max_burst_s)
                for arm in gpu_arms:
                    arm_rows: list[dict[str, Any]] = []
                    worst = 0.0
                    i = 0
                    while i < len(tasks):
                        with _burst(guard, f"{arm}_t{i}", cooldown_s, bursts):
                            b0 = time.perf_counter()
                            done = 0
                            while i < len(tasks) and done < TASKS_PER_BURST:
                                if done and (time.perf_counter() - b0) + 1.5 * worst > budget:
                                    break  # the next task might overrun this burst: cool down first
                                t_task = time.perf_counter()
                                pace(f"{arm}_task{i}")
                                arm_rows.append(run_task(arm, i, pace, store, reader))
                                worst = max(worst, time.perf_counter() - t_task)
                                i += 1
                                done += 1
                    rows[arm] = arm_rows
            except BaseException as exc:
                failed = exc
                raise
            finally:
                try:
                    if failed is not None and failed.__traceback__ is not None:
                        traceback.clear_frames(failed.__traceback__)
                    atlas.kv_store, atlas.kv_reader = None, None
                    if reader is not None:
                        reader.close()
                        reader = None
                    gc.collect()
                    with contextlib.suppress(Exception):
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                            torch.cuda.empty_cache()
                finally:
                    guard.stop(raise_on_trip=(failed is None))

    enc.close()
    compact = [_compact_burst(b) for b in bursts]
    results = {}
    for arm in selected:
        results[arm] = summarize_arm(rows[arm], open_budget=K)
        if arm in GPU_ARMS:
            results[arm].update(_arm_cost(compact, arm))
        clues = [r.get("clue", "") for r in rows[arm] if "clue" in r]
        if arm == "atlas_latent_2hop_swapped" and rows[arm]:
            results[arm]["mean_swap_slot_delta"] = round(
                float(np.mean([r.get("swap_slot_delta", 0) for r in rows[arm]])), 3
            )
        if clues and arm != "iter_hybrid_reseed_strong":
            examples[arm] = [c[:EXAMPLE_CHARS] for c in clues[:N_EXAMPLES]]
    report["results"] = results
    report["cost_parity_table"] = [
        {
            "arm": a,
            "complete_rate": results[a]["complete_rate"],
            "mean_doc_recall": results[a]["mean_doc_recall"],
            "lexmiss_mean_recall": results[a]["lexmiss_mean_recall"],
            "mean_verified_opens": results[a]["mean_verified_opens"],
            "latency_p50_ms": results[a]["latency_p50_ms"],
            "arm_seconds": results[a]["arm_seconds"],
            "gpu_joules": results[a].get("gpu_joules", 0.0),
        }
        for a in selected
    ]
    report["paired_vs_atlas_latent_2hop"] = {
        c: paired_stats(rows[TARGET], rows[c]) for c in CONTROLS if TARGET in rows and c in rows
    }
    report["examples"] = examples
    report["bursts"] = compact
    report["wall_seconds"] = round(time.perf_counter() - t0, 2)
    return report


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--split", choices=("train", "dev"), default="dev")
    p.add_argument("--model", choices=MODELS, default="qwen3_4b")
    p.add_argument("--l0", type=int, default=2)
    p.add_argument("--max-length", type=int, default=320)
    p.add_argument("--open-budget", type=int, default=10)
    p.add_argument("--hop1-seeds", type=int, default=6)
    p.add_argument("--q2", type=int, default=3)
    p.add_argument("--max-composed-tokens", type=int, default=1280)
    p.add_argument("--arms", type=str, default="", help=f"Optional comma-separated subset of {', '.join(ARMS)}")
    p.add_argument("--max-tasks", type=int, default=None, help="First N tasks of the split (smoke test)")
    p.add_argument("--smoke-subset", action="store_true",
                   help="With --max-tasks only: encode only the hop-1 + swapped units needed for the smoke subset")
    p.add_argument("--kv-dir", type=Path, default=None,
                   help="Tier-1 bank (default data_local/kv_banks/tasks_code_{model}_l{l0}); built once, reused")
    p.add_argument("--encoder", choices=("hash", "bge", "nomic"), default="bge", help="Tier-0 encoder (CPU)")
    p.add_argument("--out", type=Path, default=None,
                   help="REQUIRED by main(): fresh compact JSON receipt path (<100 KB; must not exist; never under "
                        "tracked atlas/benchmarks/results/)")
    return p


def _write_receipt(res: dict[str, Any], out: Path) -> int:
    blob = json.dumps(res, separators=(",", ":"))
    if len(blob.encode("utf-8")) >= RECEIPT_LIMIT:
        res = {**res, "examples": {}, "bursts": res["bursts"][:: max(1, len(res["bursts"]) // 20)]}
        blob = json.dumps(res, separators=(",", ":"))
    write_text_exclusive(out, blob)
    return len(blob.encode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.out is None:
        parser.error("--out is required (fresh receipt path outside tracked atlas/benchmarks/results/)")
    out = fresh_untracked_output_path(args.out)
    sel = [a.strip() for a in args.arms.split(",") if a.strip()] or None
    res = run_panel(
        split=args.split, model=args.model, l0=args.l0, max_length=args.max_length, open_budget=args.open_budget,
        hop1_seeds=args.hop1_seeds, q2=args.q2, max_composed_tokens=args.max_composed_tokens,
        arms=sel, max_tasks=args.max_tasks,
        smoke_subset=args.smoke_subset, kv_dir=args.kv_dir,
        encoder=args.encoder,
    )
    size = _write_receipt(res, out)
    print(f"=== GATE 4B LATENT 2-HOP ({args.model}, K={args.open_budget}, N={res['n_tasks']} {args.split}) ===")
    for arm, d in res["results"].items():
        print(f"  {arm:26s} | complete={d['complete_count']:3d}/{d['n_tasks']} ({d['complete_rate'] * 100:5.1f}%) "
              f"| doc_rec={d['mean_doc_recall'] * 100:5.1f}% | lexmiss_rec={d['lexmiss_mean_recall'] * 100:5.1f}% "
              f"| opens<={d['max_opens_per_task']} | p50={d['latency_p50_ms']:.1f}ms")
    for ctrl, st in res["paired_vs_atlas_latent_2hop"].items():
        c, r = st["complete"], st["doc_recall"]
        print(f"  latent vs {ctrl:26s} | comp {c['delta'] * 100:+.2f}pp [{c['ci95_low'] * 100:+.2f}, "
              f"{c['ci95_high'] * 100:+.2f}] McNemar p={st['mcnemar_complete']['p']} | rec {r['delta'] * 100:+.2f}pp")
    print(f"# receipt {size} bytes -> {out}")
    if size >= RECEIPT_LIMIT:
        print(f"# WARNING: receipt exceeds {RECEIPT_LIMIT} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
