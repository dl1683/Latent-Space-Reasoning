"""Pre-port GPU canary (~3 min) for stock BF16 google/gemma-4-E2B-it: global-layer fused SDPA preflight + 2-hop oracle.

Part 1 (run_sdpa_preflight): Gemma-4 global layers use head_dim = global_head_dim = 512 with scale = 1.0 (q_norm / k_norm
RMS-normalized Q and K). H_q / H_kv are read from each local config.json (E2B 8/1, E4B 8/2; config only, never an E4B
load) and fail closed on drift. For CUDNN_ATTENTION and EFFICIENT_ATTENTION (never MATH on CUDA; a dispatch rejection is
recorded as "unsupported", distinct from a numeric failure) and 4 shapes (M, T_q, T_cache) = (64, 17, 0), (256, 17, 0),
(256, 1, 8), (256, 512, 0): BF16 SDPA forward + backward with explicit KV repetition (repeat_interleave(H_q // H_kv,
dim=1)) from the H_kv-head leaves (K_mem, V_mem, K_prompt, V_prompt) and a joint additive float mask (slot_bias
[1, 1, 1, M] on the M memory columns, causal with the cached offset on the T_cache + T_q prompt columns), vs a CPU FP32
reference on the exact same (BF16-rounded) inputs and upstream gradient dOut. Gate per case: finite, max |out diff| <= 0.5,
relative error <= 0.15 for the leaf gradients dQ, dK_mem, dV_mem. A forward-only GQA dispatch probe (enable_gqa=True,
is_causal, no mask: the path transformers takes for unmasked layers) must also pass. Passing = a backend that passes all 4
shapes for BOTH configs; at least one is required before the model loads.

Part 2 (run_oracle): stock BF16 Gemma4ForConditionalGeneration (local_files_only, no CPU-PLE offload, fused SDPA only),
local Jinja chat template (enable_thinking=False). Pinned 16-pair world: the N=64 build_world(99) and an N=16 sub-world
holding the exact same pairs 0..15 (same 32 two-hop probes). Arms: closed_book, A_plus_B_only (A_i then B_i; prompts and
predictions shared by both shards), B_corpus_only (every B doc of the shard, no A doc) and full_corpus_oracle (all 2N
shuffled docs); the two corpus arms prefill their shard prefix once into DynamicCache(config=text_config) and fork it per
probe. Before any scoring: every probe's prefix token IDs must equal the prefix of its fully rendered prompt (one BOS),
and the hybrid cache fork is verified on the N=16 full-corpus prefix (> sliding_window tokens): sibling isolation and
cached-vs-one-shot logits on the same IDs (multi-token suffix + 4 decode steps; max |logit diff| and exact greedy match).
Stop IDs {1, 106, 50} + eos; thought-channel tokens and max-token truncation are flagged before EM. A positive arm hit
needs EM 1 with no flag; a control (closed_book / B_corpus_only) needs EM 0 with no thought token. A pair qualifies when
both templates hit in A_plus_B_only and full_corpus_oracle and are clean in both controls; PASS needs >= 10/16 per shard.

Safety: --smoke-tiny never touches CUDA. --device cuda takes gpu_session (local .gpu_job.lock + bridge lease), admits on
AC / <= 70 C / free VRAM >= 13000 MB (byte-based; the Qwen parameter-class cap is bypassed and the lease advertises the
10 GB class), < 50 GiB host RAM before from_pretrained, 72 / 68 / 76 C thermal + 140 W -> 110 W power hysteresis before
every burst, bursts of 8 probes, a watchdog check before every forward, breathe every 4 decode steps (duty <= 70%), and a
--max-seconds wall deadline (clock starts at launch, model load included) enforced through deadline-aware cooldowns.
The receipt is an atomic JSON written per stage with completed / incomplete_reason kept apart from accuracy.

Usage:
  python -m atlas.benchmarks.probe_gemma4_oracle_and_sdpa --smoke-tiny [--out data_local/probe_gemma4_smoke.json]
  python -m atlas.benchmarks.probe_gemma4_oracle_and_sdpa --device cuda [--max-seconds 240]
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import random
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from atlas.benchmarks.eval_distilled_kv_compose import (COOL_MAX_WAIT_S, COOL_POLL_S, DECODE_BREATHE_EVERY,
                                                        PACE_MAX_WAIT_S, POWER_HIGH_W, POWER_RESUME_W, PREFILL_CHUNK,
                                                        SYSTEM_PROMPT, ThermalAbortError, _check, _close_window, _cut,
                                                        _guard_errors, _hard_check, _release, _sample, _sdpa_ctx,
                                                        answer_em, build_world, doc_block, doc_text, fork_cache,
                                                        leakage_report, world_sha256)
from atlas.benchmarks.eval_gated_reader_swap import (GPU_MAX_START_TEMP_C, _atomic_write_text, _clear_exc_chain,
                                                     _discover, _Runtime, gpu_session)
from atlas.benchmarks.eval_neighbor_ctx_kv import SmokeTokenizer, check_load_headroom, model_identity

ROOT = Path(__file__).resolve().parents[2]
MODEL_REPO, E4B_REPO = "google--gemma-4-E2B-it", "google--gemma-4-E4B-it"
DEFAULT_OUT = ROOT / "data_local/probe_gemma4_oracle_and_sdpa.json"
EXPECTED_ATTN = {"E2B": {"H_q": 8, "H_kv": 1, "head_dim": 512, "scale": 1.0},
                 "E4B": {"H_q": 8, "H_kv": 2, "head_dim": 512, "scale": 1.0}}
SDPA_SHAPES = ((64, 17, 0), (256, 17, 0), (256, 1, 8), (256, 512, 0))  # (M, T_q, decode_cache_tokens)
SDPA_OUT_TOL, SDPA_GRAD_TOL = 0.5, 0.15
SDPA_GATED_GRADS = ("dQ", "dK_mem", "dV_mem")
CUDA_SDPA_BACKENDS = ("CUDNN_ATTENTION", "EFFICIENT_ATTENTION")  # never MATH on CUDA
CPU_BACKEND = "cpu_default"
RMS_EPS = 1e-6
SEED, N_SCORED, SHARDS, PASS_FLOOR = 99, 16, (16, 64), 10
PER_BURST, MAX_NEW_TOKENS, MAX_SECONDS = 8, 16, 780.0
SMOKE_THREADS = 4  # tiny CPU forwards run ~10x slower when oversubscribed across every core
PARITY_DECODE_STEPS = 4
PARITY_TOL = {"float32": 1e-3, "bfloat16": 1.5}
STOP_IDS = (1, 106, 50)  # <eos>, <turn|>, <|tool_response> (generation_config.json)
THOUGHT_TOKENS = ("<|think|>", "<|channel>", "<channel|>")
MIN_FREE_VRAM_MB = 13000.0
ADMIT_PARAM_CAP = int(4.5e9)  # gpu_session admit() class cap: lease refresh + AC / temperature only (10 GB class)
ARMS = ("closed_book", "A_plus_B_only", "B_corpus_only", "full_corpus_oracle")
POSITIVE_ARMS, CONTROL_ARMS = ("A_plus_B_only", "full_corpus_oracle"), ("closed_book", "B_corpus_only")


class CanaryIncomplete(RuntimeError):
    """A fail-closed halt: the receipt records completed=False and this reason; never a FAIL verdict."""


class DeadlineExceeded(CanaryIncomplete):
    pass


class PrefixAlignmentError(CanaryIncomplete):
    pass


class CacheForkError(CanaryIncomplete):
    pass


class SdpaPreflightError(CanaryIncomplete):
    pass


class AdmissionError(CanaryIncomplete):
    pass


# --------------------------------------------------------------------------- deadline + guarded bursts


class Deadline:
    """Wall-clock budget from construction (launch); check() raises DeadlineExceeded once it is spent."""

    def __init__(self, max_seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_seconds, self.clock = float(max_seconds), clock
        self.t0 = clock()

    def elapsed(self) -> float:
        return self.clock() - self.t0

    def remaining(self) -> float:
        return self.max_seconds - self.elapsed()

    def check(self, label: str) -> None:
        if self.remaining() <= 0:
            raise DeadlineExceeded(f"{label}: wall deadline {self.max_seconds:.0f} s spent ({self.elapsed():.1f} s)")


def _validate_power(t: Any, label: str) -> None:
    """Fail closed when CUDA board-power telemetry is missing, non-finite, or <= 0 W."""
    if not math.isfinite(t.power_w) or t.power_w <= 0.0:
        raise ThermalAbortError(f"{label}: invalid GPU board power telemetry {t.power_w!r} W (fail-closed)")


def _deadline_sleep(seconds: float, deadline: Deadline, label: str) -> None:
    """Sleep in <= 1 s slices while enforcing `deadline`."""
    end = time.monotonic() + max(0.0, float(seconds))
    while True:
        deadline.check(label)
        left = end - time.monotonic()
        if left <= 0.0:
            return
        time.sleep(min(left, 1.0, max(0.0, deadline.remaining())))


def deadline_cooldown(rt: Any, label: str, deadline: Deadline) -> None:
    """Thermal (soft 72 -> resume 68 C) + board-power (140 -> 110 W) hysteresis before a burst admission, waiting no
    longer than the wall deadline (DeadlineExceeded) or COOL_MAX_WAIT_S (ThermalAbortError). CPU: deadline only."""
    deadline.check(label)
    g = getattr(rt, "guard", None)
    if g is None:
        return
    with _guard_errors(label):
        t = _sample(g, False)
        _hard_check(g, t, label)
        _validate_power(t, label)
    if not (t.temp_c >= g.soft_temp_c or t.power_w > POWER_HIGH_W):
        return
    stop = time.monotonic() + COOL_MAX_WAIT_S
    while not (t.temp_c <= g.resume_temp_c and t.power_w <= POWER_RESUME_W):
        deadline.check(f"{label}_cooldown")
        if time.monotonic() > stop:
            raise ThermalAbortError(f"{label}: GPU did not cool ({t.temp_c:.1f} C, {t.power_w:.0f} W)")
        _deadline_sleep(COOL_POLL_S, deadline, f"{label}_cooldown")
        with _guard_errors(label):
            t = _sample(g, False)
            _hard_check(g, t, label)
            _validate_power(t, label)


def deadline_breathe(rt: Any, label: str, deadline: Deadline) -> None:
    """In-burst power/thermal validation + deadline-bounded duty/cooldown check."""
    deadline.check(label)
    g = getattr(rt, "guard", None)
    if g is None:
        return
    with _guard_errors(label):
        t = _sample(g, True)
        _hard_check(g, t, label)
        _validate_power(t, label)
    if t.temp_c >= g.soft_temp_c or t.power_w > POWER_HIGH_W:
        stop = time.monotonic() + min(PACE_MAX_WAIT_S, max(0.0, deadline.remaining()))
        while not (t.temp_c <= g.resume_temp_c and t.power_w <= POWER_RESUME_W):
            deadline.check(f"{label}_pace")
            if time.monotonic() > stop:
                raise ThermalAbortError(f"{label}: GPU did not cool ({t.temp_c:.1f} C, {t.power_w:.0f} W)")
            _deadline_sleep(0.5, deadline, f"{label}_pace")
            with _guard_errors(label):
                t = _sample(g, True)
                _hard_check(g, t, label)
                _validate_power(t, label)
    # Duty recovery bounded by deadline (idle >= active * 3/7 for <= 70% duty)
    mark = getattr(rt, "_mark", None)
    if mark is not None and hasattr(rt, "active_s") and hasattr(rt, "idle_s"):
        now = time.perf_counter()
        rt.active_s += now - mark
        need = rt.active_s * (3.0 / 7.0) - rt.idle_s
        if need > 0.0:
            t0 = time.perf_counter()
            _deadline_sleep(need, deadline, f"{label}_duty")
            rt.idle_s += time.perf_counter() - t0
        rt._mark = time.perf_counter()
    deadline.check(label)


def deadline_admit(rt: Any, label: str, deadline: Deadline) -> None:
    """In-burst pre-forward admission: deadline + watchdog + power/thermal hysteresis (all deadline-capped)."""
    deadline.check(label)
    _check(rt, label)
    g = getattr(rt, "guard", None)
    if g is None:
        return
    with _guard_errors(label):
        t = _sample(g, True)
        _hard_check(g, t, label)
        _validate_power(t, label)
    if t.temp_c >= g.soft_temp_c or t.power_w > POWER_HIGH_W:
        stop = time.monotonic() + min(PACE_MAX_WAIT_S, max(0.0, deadline.remaining()))
        while not (t.temp_c <= g.resume_temp_c and t.power_w <= POWER_RESUME_W):
            deadline.check(f"{label}_admit_cool")
            if time.monotonic() > stop:
                raise ThermalAbortError(f"{label}: GPU did not cool ({t.temp_c:.1f} C, {t.power_w:.0f} W)")
            _deadline_sleep(0.5, deadline, f"{label}_admit_cool")
            with _guard_errors(label):
                t = _sample(g, True)
                _hard_check(g, t, label)
                _validate_power(t, label)
    deadline.check(label)


@contextlib.contextmanager
def guarded_burst(rt: Any, label: str, deadline: Deadline) -> Iterator[None]:
    """Self-contained deadline-aware burst: RAM + thermal/power admission, live watchdog, post-sync power audit
    across every watchdog sample, deadline-capped duty pacing, and bounded duty recovery on ANY exit failure."""
    with _guard_errors(label):
        rt.check_ram()
    deadline_cooldown(rt, label, deadline)
    g = getattr(rt, "guard", None)
    with _guard_errors(label):
        cm = rt.burst()
        cm.__enter__()
    start_idx = len(g.samples) if g is not None else 0
    t_enter = time.perf_counter()
    failed = True
    body_done = False
    cm_closed = False
    try:
        if g is not None:
            with _guard_errors(f"{label}_entry"):
                _validate_power(_sample(g, True), f"{label}_entry")
        yield
        body_done = True
        if g is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
        deadline_breathe(rt, f"{label}_exit", deadline)
        with _guard_errors(f"{label}_stop"):
            cm.__exit__(None, None, None)
        cm_closed = True
        if g is not None:
            for s in g.samples[start_idx:]:
                _validate_power(s, f"{label}_wd_sample")
        failed = False
    finally:
        if failed:
            exc = sys.exc_info()[1]
            power_err: ThermalAbortError | None = None
            try:
                if not cm_closed:
                    _release(cm, exc)
                if g is not None:
                    for s in g.samples[start_idx:]:
                        _validate_power(s, f"{label}_wd_sample")
            except ThermalAbortError as pe:
                power_err = pe
                raise
            except Exception as guard_exc:
                if body_done and isinstance(exc, (DeadlineExceeded, ThermalAbortError)):
                    pass
                else:
                    raise ThermalAbortError(f"{label}: guard halt releasing failed burst: {guard_exc}") from guard_exc
            finally:
                _close_window(rt)
                if g is not None:
                    elapsed = max(0.0, time.perf_counter() - t_enter)
                    need = elapsed * (3.0 / 7.0)
                    if need > 0.0 and deadline.remaining() > 0.0:
                        t0 = time.perf_counter()
                        try:
                            _deadline_sleep(need, deadline, f"{label}_fail_duty")
                        except DeadlineExceeded:
                            if power_err is None and not isinstance(exc, ThermalAbortError):
                                raise
                        finally:
                            if hasattr(rt, "idle_s"):
                                rt.idle_s += time.perf_counter() - t0
    deadline.check(f"{label}_post")


# --------------------------------------------------------------------------- Part 1: global-layer SDPA preflight


def attn_config(config_path: str | Path) -> dict[str, Any]:
    """Global (full_attention) layer geometry from a Gemma-4 config.json: H_q, H_kv, head_dim, scale (1.0)."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    t = cfg.get("text_config", cfg)
    if "full_attention" not in (t.get("layer_types") or []):
        raise SdpaPreflightError(f"{config_path}: no full_attention layers")
    alt = bool(t.get("attention_k_eq_v")) and t.get("num_global_key_value_heads")
    hkv = int(t["num_global_key_value_heads"] if alt else t["num_key_value_heads"])
    return {"H_q": int(t["num_attention_heads"]), "H_kv": hkv, "head_dim": int(t.get("global_head_dim") or t["head_dim"]),
            "scale": 1.0, "n_global_layers": t["layer_types"].count("full_attention"), "source": str(config_path)}


def resolve_attn_configs(dirs: Mapping[str, Path | None], *, require_local: bool) -> dict[str, dict[str, Any]]:
    """Local config.json geometry per model, cross-checked against EXPECTED_ATTN (fail closed on drift); pinned
    constants only when require_local is False and no local config exists (smoke)."""
    out = {}
    for name, exp in EXPECTED_ATTN.items():
        d = dirs.get(name)
        if d is not None and (Path(d) / "config.json").is_file():
            got = attn_config(Path(d) / "config.json")
            drift = {k: (got[k], v) for k, v in exp.items() if got[k] != v}
            if drift:
                raise SdpaPreflightError(f"{name} attention geometry drift (got, expected): {drift}")
            out[name] = got
        elif require_local:
            raise SdpaPreflightError(f"{name}: local config.json required (dir={d})")
        else:
            out[name] = {**exp, "source": "pinned"}
    return out


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + RMS_EPS)


def joint_mask(M: int, T_q: int, T_cache: int, slot_bias: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """[1, 1, T_q, M + T_cache + T_q] additive mask: slot_bias on memory columns, causal (cached offset) on prompt."""
    vis = torch.arange(T_cache + T_q)[None, :] <= (T_cache + torch.arange(T_q))[:, None]
    prompt = torch.zeros(T_q, T_cache + T_q).masked_fill(~vis, torch.finfo(dtype).min)
    mem = slot_bias.float().view(1, M).expand(T_q, M)
    return torch.cat([mem, prompt], -1).view(1, 1, T_q, M + T_cache + T_q).to(dtype)


def sdpa_inputs(cfg: Mapping[str, Any], M: int, T_q: int, T_cache: int, *, dtype: torch.dtype, seed: int) -> dict:
    """CPU FP32 tensors already rounded to `dtype` (candidate and reference see bitwise-identical values)."""
    g = torch.Generator().manual_seed(seed)
    hq, hkv, hd = int(cfg["H_q"]), int(cfg["H_kv"]), int(cfg["head_dim"])
    rnd = lambda *s: torch.randn(*s, generator=g)
    x = {"q": _rms(rnd(1, hq, T_q, hd)), "k_mem": _rms(rnd(1, hkv, M, hd)), "v_mem": _rms(rnd(1, hkv, M, hd)),
         "k_prompt": _rms(rnd(1, hkv, T_cache + T_q, hd)), "v_prompt": _rms(rnd(1, hkv, T_cache + T_q, hd)),
         "dout": rnd(1, hq, T_q, hd), "slot_bias": torch.log(torch.arange(1, M + 1, dtype=torch.float32))}
    return {k: v.to(dtype).float() for k, v in x.items()}


def _sdpa_fwd_bwd(x: Mapping[str, torch.Tensor], cfg: Mapping[str, Any], M: int, T_q: int, T_cache: int, *,
                  device: Any, dtype: torch.dtype, ctx: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    rep = int(cfg["H_q"]) // int(cfg["H_kv"])
    leaf = {k: x[k].to(device, dtype).detach().clone().requires_grad_(True)
            for k in ("q", "k_mem", "v_mem", "k_prompt", "v_prompt")}
    K = torch.cat([leaf["k_mem"], leaf["k_prompt"]], 2).repeat_interleave(rep, dim=1)
    V = torch.cat([leaf["v_mem"], leaf["v_prompt"]], 2).repeat_interleave(rep, dim=1)
    mask = joint_mask(M, T_q, T_cache, x["slot_bias"], dtype).to(device)
    with ctx:
        o = F.scaled_dot_product_attention(leaf["q"], K, V, attn_mask=mask, scale=float(cfg["scale"]))
        (o.float() * x["dout"].to(device)).sum().backward()
    names = {"q": "dQ", "k_mem": "dK_mem", "v_mem": "dV_mem", "k_prompt": "dK_prompt", "v_prompt": "dV_prompt"}
    grads = {names[k]: (t.grad.detach().float().cpu() if t.grad is not None else None) for k, t in leaf.items()}
    return o.detach().float().cpu(), grads


def sdpa_case(cfg: Mapping[str, Any], M: int, T_q: int, T_cache: int, *, device: Any, dtype: torch.dtype,
              backend: str | None, seed: int = 0, run: Callable[[Callable[[], Any]], Any] | None = None) -> dict:
    """One (M, T_q, T_cache) forward + backward under `backend` vs the CPU FP32 reference; `run` wraps the
    candidate (device) work only, e.g. in a guarded burst."""
    run = run or (lambda f: f())
    x = sdpa_inputs(cfg, M, T_q, T_cache, dtype=dtype, seed=seed)
    o, g = run(lambda: _sdpa_fwd_bwd(x, cfg, M, T_q, T_cache, device=device, dtype=dtype, ctx=_sdpa_ctx(backend)))
    o_ref, g_ref = _sdpa_fwd_bwd(x, cfg, M, T_q, T_cache, device="cpu", dtype=torch.float32,
                                 ctx=contextlib.nullcontext())
    if any(v is None for v in g.values()):
        raise RuntimeError(f"SDPA ({backend}) M={M} T_q={T_q}: missing leaf gradient")
    rel = {k: float((g[k] - g_ref[k]).norm() / g_ref[k].norm().clamp_min(1e-12)) for k in g}
    case = {"M": M, "T_q": T_q, "decode_cache_tokens": T_cache, "kv_len": M + T_cache + T_q,
            "finite": bool(torch.isfinite(o).all() and all(torch.isfinite(t).all() for t in g.values())),
            "max_abs_out_diff": float((o - o_ref).abs().max()), "rel_grad_err": rel}
    case["passed"] = (case["finite"] and case["max_abs_out_diff"] <= SDPA_OUT_TOL
                      and all(rel[k] <= SDPA_GRAD_TOL for k in SDPA_GATED_GRADS))
    return case


def gqa_dispatch_probe(cfg: Mapping[str, Any], *, device: Any, dtype: torch.dtype, backend: str | None,
                       T: int = 17, seed: int = 1, run: Callable[[Callable[[], Any]], Any] | None = None) -> dict:
    """Forward-only enable_gqa=True, is_causal, no-mask SDPA (transformers' unmasked GQA path) vs CPU FP32."""
    run = run or (lambda f: f())
    g = torch.Generator().manual_seed(seed)
    hq, hkv, hd = int(cfg["H_q"]), int(cfg["H_kv"]), int(cfg["head_dim"])
    q, k, v = (_rms(torch.randn(1, h, T, hd, generator=g)).to(dtype).float() for h in (hq, hkv, hkv))

    def fwd(dev: Any, dt: torch.dtype, ctx: Any) -> torch.Tensor:
        with ctx, torch.no_grad():
            return F.scaled_dot_product_attention(q.to(dev, dt), k.to(dev, dt), v.to(dev, dt), is_causal=True,
                                                  enable_gqa=True, scale=float(cfg["scale"])).float().cpu()

    o = run(lambda: fwd(device, dtype, _sdpa_ctx(backend)))
    diff = float((o - fwd("cpu", torch.float32, contextlib.nullcontext())).abs().max())
    return {"T": T, "max_abs_out_diff": diff, "passed": bool(torch.isfinite(o).all()) and diff <= SDPA_OUT_TOL}


def _is_dispatch_rejection(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(s in msg for s in ("no available kernel", "no viable backend", "not supported", "unsupported", "no valid", "cudnn"))


def run_sdpa_preflight(configs: Mapping[str, Mapping[str, Any]], *, device: str, dtype: torch.dtype,
                       backends: Sequence[str | None], rt: Any, deadline: Deadline,
                       shapes: Sequence[tuple[int, int, int]] = SDPA_SHAPES) -> dict[str, Any]:
    """Every backend x config x shape (each candidate in its own guarded burst; the FP32 reference runs on CPU
    outside it). Guard and deadline halts propagate; a dispatch rejection is "unsupported"."""
    if device == "cuda" and (not backends or any(b in (None, "MATH") for b in backends)):
        raise ValueError("CUDA preflight admits named fused backends only (never MATH)")
    rep: dict[str, Any] = {"device": device, "dtype": str(dtype), "shapes": [list(s) for s in shapes],
                           "tol": {"max_abs_out_diff": SDPA_OUT_TOL, "rel_grad_err": SDPA_GRAD_TOL,
                                   "gated_grads": list(SDPA_GATED_GRADS)},
                           "configs": {k: dict(v) for k, v in configs.items()}, "backends": {}}
    for b in backends:
        name = b or CPU_BACKEND
        rep["backends"][name] = {}
        for cname, cfg in configs.items():
            ent: dict[str, Any] = {"status": "passed", "cases": [], "gqa_probe": None, "error": None}
            rep["backends"][name][cname] = ent
            burst = lambda f, lbl: _in_burst(rt, lbl, deadline, f)
            try:
                for M, T_q, T_c in shapes:
                    case = sdpa_case(cfg, M, T_q, T_c, device=device, dtype=dtype, backend=b,
                                     run=lambda f, l=f"sdpa_{name}_{cname}_M{M}_T{T_q}": burst(f, l))
                    ent["cases"].append(case)
                    if not case["passed"]:
                        ent["status"] = "failed"
                        break
                if ent["status"] == "passed":
                    # Native enable_gqa=True is diagnostic metadata only (EFFICIENT_ATTENTION rejects
                    # unequal head counts; the gated path is explicit KV repetition above).
                    try:
                        ent["gqa_probe"] = gqa_dispatch_probe(
                            cfg, device=device, dtype=dtype, backend=b,
                            run=lambda f: burst(f, f"sdpa_{name}_{cname}_gqa"),
                        )
                    except (ThermalAbortError, DeadlineExceeded):
                        raise
                    except RuntimeError as gqa_exc:
                        ent["gqa_probe"] = {
                            "status": "unsupported" if _is_dispatch_rejection(gqa_exc) else "error",
                            "passed": False,
                            "error": f"{type(gqa_exc).__name__}: {str(gqa_exc)[:300]}",
                        }
                        _clear_exc_chain(gqa_exc)
            except (ThermalAbortError, DeadlineExceeded):
                raise
            except RuntimeError as exc:
                ent["status"] = "unsupported" if _is_dispatch_rejection(exc) else "error"
                ent["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
                _clear_exc_chain(exc)
    rep["passing_backends"] = [b for b, per in rep["backends"].items()
                               if all(e["status"] == "passed" for e in per.values())]
    rep["passed"] = bool(rep["passing_backends"])
    return rep


def _in_burst(rt: Any, label: str, deadline: Deadline, f: Callable[[], Any]) -> Any:
    with guarded_burst(rt, label, deadline):
        return f()


# --------------------------------------------------------------------------- Part 2: pinned world + prompts


def subworld(full: Mapping[str, Any], n: int) -> dict[str, Any]:
    """The N=n shard holding EXACTLY pairs 0..n-1 of `full` (same names, same probes); doc order is the full order
    filtered (nested corpora), deterministically reshuffled only if filtering made some A_i / B_i adjacent."""
    adjacent = lambda o: any(a[1:] == b[1:] for a, b in zip(o, o[1:]))
    pairs = [{**p, "Z_edit": None} for p in full["pairs"][:n]]
    order, reshuffled = [d for d in full["doc_order"] if int(d[1:]) < n], False
    if adjacent(order):
        rng, reshuffled = random.Random(f"gemma4-canary-sub:{full['seed']}:{n}"), True
        for _ in range(10_000):
            rng.shuffle(order)
            if not adjacent(order):
                break
        else:
            raise RuntimeError("could not separate A_i / B_i docs in the sub-world")
    keep = lambda qs: [q for q in qs if q["pair"] < n and q["hop"] != "bridge"]
    return {"seed": full["seed"], "n_pairs": n, "pairs": pairs, "doc_order": order,
            "train_probes": keep(full["train_probes"]), "heldout_probes": keep(full["heldout_probes"]),
            "manifests": {"edit": [], "withdraw": [], "reassign": [], "bridge": []},
            "parent_world_sha256": world_sha256(full), "reshuffled": reshuffled}


def scored_probes(world: Mapping[str, Any], n_scored: int = N_SCORED) -> list[dict[str, Any]]:
    return [q for q in world["heldout_probes"] if q["hop"] == "2hop" and q["pair"] < n_scored]


def pinned_shards(seed: int = SEED, shards: Sequence[int] = SHARDS, n_scored: int = N_SCORED) -> dict[int, dict]:
    """{N: world}: the full build_world(seed, n_pairs=max(shards)) and nested sub-worlds; the scored 2-hop probes
    (2 per pair, pairs 0..n_scored-1) are verified identical across shards and every shard passes leakage_report."""
    full = build_world(seed, n_pairs=max(shards))
    worlds = {n: (full if n == full["n_pairs"] else subworld(full, n)) for n in shards}
    ref = [(q["id"], q["question"], q["answer"]) for q in scored_probes(full, n_scored)]
    for n, w in worlds.items():
        if [(q["id"], q["question"], q["answer"]) for q in scored_probes(w, n_scored)] != ref or len(ref) != 2 * n_scored:
            raise RuntimeError(f"N={n}: scored probes differ from the full world")
        if not leakage_report(w)["ok"]:
            raise RuntimeError(f"N={n}: leakage {leakage_report(w)['problems'][:3]}")
    return worlds


def corpus_text(world: Mapping[str, Any], doc_ids: Sequence[str]) -> str:
    return "".join(doc_block(doc_text(world, d, "base")) for d in doc_ids)


def arm_doc_ids(world: Mapping[str, Any], arm: str, pair: int | None = None) -> list[str]:
    if arm == "closed_book":
        return []
    if arm == "A_plus_B_only":
        return [f"A{pair}", f"B{pair}"]
    if arm == "B_corpus_only":
        return [d for d in world["doc_order"] if d[0] == "B"]
    if arm == "full_corpus_oracle":
        return list(world["doc_order"])
    raise ValueError(f"unknown arm {arm!r}")


class ChatPrompter:
    """Local Jinja chat template (enable_thinking=False); a plain fallback header only for the smoke tokenizer."""

    def __init__(self, tok: Any, system: str = SYSTEM_PROMPT, *, allow_fallback: bool = False) -> None:
        self.tok, self.system = tok, system
        self.templated = bool(getattr(tok, "chat_template", None))
        if not self.templated and not allow_fallback:
            raise RuntimeError("tokenizer has no chat template (the fallback is reserved for --smoke-tiny)")
        self.bos_id = getattr(tok, "bos_token_id", None) if self.templated else None

    def render(self, content: str) -> str:
        if self.templated:
            msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": content}]
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return f"<system>\n{self.system}\n<user>\n{content}\n<model>\n"

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=True)


def build_prompt(pr: ChatPrompter, docs: str, question: str) -> dict[str, list[int]]:
    """Render [docs + question] once; the cache prefix is the rendered string cut at the end of the docs, and its
    token IDs must be an exact strict prefix of the full prompt's IDs (one leading BOS) or PrefixAlignmentError."""
    full = pr.render(docs + f"Question: {question}")
    ids = pr.encode(full)
    if pr.bos_id is not None and (not ids or ids[0] != pr.bos_id or ids.count(pr.bos_id) != 1):
        raise PrefixAlignmentError(f"BOS drift: {ids.count(pr.bos_id) if ids else 0} BOS tokens / first id "
                                   f"{ids[:1]} for {question!r}")
    prefix: list[int] = []
    if docs:
        at = full.find(docs)
        if at < 0 or full.count(docs) != 1:
            raise PrefixAlignmentError(f"rendered prompt does not contain the corpus exactly once ({question!r})")
        prefix = pr.encode(full[:at + len(docs)])
        if len(prefix) >= len(ids) or ids[:len(prefix)] != prefix:
            raise PrefixAlignmentError(f"prefix token IDs ({len(prefix)}) are not a prefix of the full prompt "
                                       f"({len(ids)}) for {question!r}")
    return {"ids": ids, "prefix": prefix, "suffix": ids[len(prefix):]}


def plan_prompts(pr: ChatPrompter, worlds: Mapping[int, Mapping[str, Any]],
                 n_scored: int = N_SCORED) -> dict[str, dict[str, Any]]:
    """{arm_key: {"prefix": ids | None, "prompts": {probe_id: prompt}}} for the shared arms and each shard's cached
    arms; every cached arm's probes must share one prefix (fail closed). Built before any GPU work."""
    full = worlds[max(worlds)]
    probes = scored_probes(full, n_scored)
    plan: dict[str, dict[str, Any]] = {}
    for arm in ("closed_book", "A_plus_B_only"):
        plan[arm] = {"prefix": None, "prompts": {
            q["id"]: build_prompt(pr, corpus_text(full, arm_doc_ids(full, arm, q["pair"])), q["question"])
            for q in probes}}
    for n, w in sorted(worlds.items()):
        for arm in ("B_corpus_only", "full_corpus_oracle"):
            docs = corpus_text(w, arm_doc_ids(w, arm))
            ps = {q["id"]: build_prompt(pr, docs, q["question"]) for q in scored_probes(w, n_scored)}
            prefixes = {tuple(p["prefix"]) for p in ps.values()}
            if len(prefixes) != 1:
                raise PrefixAlignmentError(f"N={n} {arm}: probes render {len(prefixes)} distinct corpus prefixes")
            plan[f"N{n}/{arm}"] = {"prefix": list(prefixes.pop()), "prompts": ps}
    return plan


# --------------------------------------------------------------------------- generation + cache checks


def classify_generation(toks: Sequence[int], stop: set[int], thought_ids: set[int], max_new: int) -> dict[str, Any]:
    """Flags computed BEFORE EM: stopped (a stop ID appeared), thought (a thought-channel token before the stop),
    truncated (no stop ID within max_new tokens)."""
    cut = _cut(toks, stop)
    stopped = len(cut) < len(toks)
    return {"tokens": cut, "stopped": stopped, "thought": any(t in thought_ids for t in cut),
            "truncated": (not stopped) and len(toks) >= int(max_new)}


class Canary:
    """Plain-model runner: DynamicCache(config=text_config) everywhere, fused-only SDPA on CUDA, a watchdog check
    before every forward, breathe + one stop check every DECODE_BREATHE_EVERY decode steps."""

    def __init__(self, model: Any, prompter: ChatPrompter, *, rt: Any, deadline: Deadline, stop_ids: set[int],
                 thought_ids: set[int], max_new_tokens: int, infer_backends: Sequence[str] | None) -> None:
        self.model, self.pr, self.rt, self.deadline = model, prompter, rt, deadline
        self.text_config = model.config.get_text_config()
        self.stop, self.thought, self.max_new = set(stop_ids), set(thought_ids), int(max_new_tokens)
        self.backends = list(infer_backends) if infer_backends else None
        self.dev = next(model.parameters()).device
        self._stop_t = torch.tensor(sorted(self.stop), device=self.dev)

    def new_cache(self) -> DynamicCache:
        return DynamicCache(config=self.text_config)

    def _ids(self, ids: Sequence[int]) -> torch.Tensor:
        return torch.tensor([list(ids)], dtype=torch.long, device=self.dev)

    def fwd(self, x: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
        """[1, V] logits of the last position."""
        with _sdpa_ctx(self.backends):
            return self.model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]

    @torch.no_grad()
    def prefill(self, ids: Sequence[int], tag: str) -> DynamicCache:
        """Chunked prefill (PREFILL_CHUNK tokens per guarded burst) into a fresh hybrid cache."""
        cache, x = self.new_cache(), self._ids(ids)
        for s in range(0, x.shape[1], PREFILL_CHUNK):
            with guarded_burst(self.rt, f"{tag}_c{s}", self.deadline):
                deadline_admit(self.rt, f"{tag}_c{s}_fwd", self.deadline)
                self.fwd(x[:, s:s + PREFILL_CHUNK], cache)
        if cache.get_seq_length() != len(ids):
            raise CacheForkError(f"{tag}: prefill cache length {cache.get_seq_length()} != {len(ids)}")
        return cache

    @torch.no_grad()
    def decode(self, ids: Sequence[int], cache: DynamicCache, tag: str) -> list[int]:
        """Greedy decode (call inside a burst); the stop check syncs once per breathe, never per token."""
        x, out = self._ids(ids), []
        for t in range(self.max_new):
            self.deadline.check(f"{tag}_fwd{t}")
            if t > 0 and t % DECODE_BREATHE_EVERY == 0:
                if self.rt.guard is not None:
                    deadline_breathe(self.rt, f"{tag}_pace{t}", self.deadline)
                if bool(torch.isin(torch.cat(out, 1), self._stop_t).any()):
                    break
            if t == 0:
                deadline_admit(self.rt, f"{tag}_prompt", self.deadline)
            else:
                _check(self.rt, f"{tag}_fwd{t}")
            self.deadline.check(f"{tag}_prefwd{t}")
            x = self.fwd(x, cache).argmax(-1, keepdim=True)
            out.append(x)
        return torch.cat(out, 1)[0].tolist()

    def generate(self, ids: Sequence[int], cache: DynamicCache, tag: str) -> dict[str, Any]:
        rec = classify_generation(self.decode(ids, cache, tag), self.stop, self.thought, self.max_new)
        rec["text"] = self.pr.decode(rec["tokens"])
        return rec

    @torch.no_grad()
    def teacher_forced(self, ids: Sequence[int], cache: DynamicCache, steps: int, tag: str,
                       forced: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits [steps + 1, V] (FP32) for the suffix then `steps` single-token decodes (own greedy or `forced`)."""
        x, logits, toks = self._ids(ids), [], []
        for s in range(steps + 1):
            self.deadline.check(f"{tag}_tf{s}")
            _check(self.rt, f"{tag}_tf{s}")
            lg = self.fwd(x, cache).float()
            logits.append(lg[0])
            toks.append(lg[0].argmax())
            x = (forced[s] if forced is not None else toks[-1]).view(1, 1)
        return torch.stack(logits), torch.stack(toks)


def _snapshot(cache: DynamicCache) -> list[dict[str, Any]]:
    return [{"cls": type(l).__name__, "k_ref": l.keys, "v_ref": l.values, "k": l.keys.clone(), "v": l.values.clone(),
             "cum": getattr(l, "cumulative_length", None)} for l in cache.layers]


def _unchanged(cache: DynamicCache, snap: Sequence[Mapping[str, Any]]) -> bool:
    return len(cache.layers) == len(snap) and all(
        l.keys is s["k_ref"] and l.values is s["v_ref"] and torch.equal(l.keys, s["k"]) and torch.equal(l.values, s["v"])
        and getattr(l, "cumulative_length", None) == s["cum"] for l, s in zip(cache.layers, snap))


def verify_cache_fork(c: Canary, prefix_cache: DynamicCache, prefix_ids: Sequence[int], suffix_a: Sequence[int],
                      suffix_b: Sequence[int], *, tol: float, steps: int = PARITY_DECODE_STEPS) -> dict[str, Any]:
    """Hybrid DynamicCache fork check on a prefix longer than sliding_window: (a) query A on fork 1 leaves the prefix
    and fork 2 untouched (keys, values, cumulative_length on sliding and full layers), query B on fork 2 leaves the
    prefix and fork 1 untouched; (b) cached (fork + suffix A + `steps` decodes) vs one-shot (prefix + suffix A in one
    forward, teacher-forced on the cached greedy tokens): max |logit diff| <= tol and exact greedy match."""
    P, sw = len(prefix_ids), int(c.text_config.sliding_window)
    rep: dict[str, Any] = {"prefix_len": P, "sliding_window": sw, "decode_steps": steps, "tol": tol,
                           "suffix_a_len": len(suffix_a), "layer_classes": {}}
    for l in prefix_cache.layers:
        rep["layer_classes"][type(l).__name__] = rep["layer_classes"].get(type(l).__name__, 0) + 1
    if not P > sw or len(suffix_a) < 2 or prefix_cache.get_seq_length() != P:
        raise CacheForkError(f"fork check needs prefix > sliding_window and a multi-token suffix: {rep}")
    want1 = P + len(suffix_a) + steps
    with guarded_burst(c.rt, "fork_query_a", c.deadline):
        snap = _snapshot(prefix_cache)
        f1, f2 = fork_cache(prefix_cache), fork_cache(prefix_cache)
        la, ta = c.teacher_forced(suffix_a, f1, steps, "fork_a")
        snap_f1 = _snapshot(f1)
        rep["isolation_after_a"] = {"prefix_unchanged": _unchanged(prefix_cache, snap), "fork2_unchanged": _unchanged(f2, snap),
                                    "fork1_len": f1.get_seq_length(), "fork1_len_expected": want1}
    with guarded_burst(c.rt, "fork_query_b", c.deadline):
        c.teacher_forced(suffix_b, f2, steps, "fork_b")
        rep["isolation_after_b"] = {"prefix_unchanged": _unchanged(prefix_cache, snap),
                                    "fork1_unchanged": _unchanged(f1, snap_f1),
                                    "fork1_len_unchanged": f1.get_seq_length() == want1,
                                    "fork2_len": f2.get_seq_length(), "fork2_len_expected": P + len(suffix_b) + steps}
        del f1, f2, snap, snap_f1
    with guarded_burst(c.rt, "fork_one_shot", c.deadline):
        lo, to = c.teacher_forced(list(prefix_ids) + list(suffix_a), c.new_cache(), steps, "one_shot", forced=ta)
        rep["max_abs_logit_diff"] = float((la - lo).abs().max())
        rep["greedy_match"] = bool(torch.equal(ta, to))
        rep["finite"] = bool(torch.isfinite(la).all() and torch.isfinite(lo).all())
    ia, ib = rep["isolation_after_a"], rep["isolation_after_b"]
    rep["passed"] = bool(ia["prefix_unchanged"] and ia["fork2_unchanged"] and ia["fork1_len"] == want1
                         and ib["prefix_unchanged"] and ib["fork1_unchanged"] and ib["fork1_len_unchanged"]
                         and ib["fork2_len"] == ib["fork2_len_expected"] and rep["finite"]
                         and rep["max_abs_logit_diff"] <= tol and rep["greedy_match"])
    return rep


# --------------------------------------------------------------------------- scoring + verdict


def positive_hit(rec: Mapping[str, Any] | None, gold: str) -> bool:
    return rec is not None and not (rec["thought"] or rec["truncated"]) and answer_em(rec["text"], gold) == 1.0


def control_clean(rec: Mapping[str, Any] | None, gold: str) -> bool:
    return rec is not None and not rec["thought"] and answer_em(rec["text"], gold) == 0.0


def score_shard(probes: Sequence[Mapping[str, Any]], arms: Mapping[str, Mapping[str, Mapping[str, Any]]],
                floor: int = PASS_FLOOR) -> dict[str, Any]:
    """Pair qualification (both 2-hop templates: positive hits in A_plus_B_only and full_corpus_oracle, clean
    controls in closed_book and B_corpus_only), per-arm EM / flag counts and the pass floor."""
    by_pair: dict[int, list[Mapping[str, Any]]] = {}
    for q in probes:
        by_pair.setdefault(q["pair"], []).append(q)
    per_pair = {}
    for i, qs in sorted(by_pair.items()):
        per_pair[str(i)] = all(positive_hit(arms[a].get(q["id"]), q["answer"]) for a in POSITIVE_ARMS for q in qs) and \
            all(control_clean(arms[a].get(q["id"]), q["answer"]) for a in CONTROL_ARMS for q in qs)
    arm_stats = {}
    for a in ARMS:
        recs = [(arms[a].get(q["id"]), q["answer"]) for q in probes]
        done = [(r, g) for r, g in recs if r is not None]
        arm_stats[a] = {"n": len(done), "em": (sum(answer_em(r["text"], g) for r, g in done) / len(done)) if done else None,
                        "thought": sum(r["thought"] for r, _ in done), "truncated": sum(r["truncated"] for r, _ in done)}
    n_q = sum(per_pair.values())
    return {"qualifying": n_q, "n_pairs": len(per_pair), "pass_floor": floor, "passed": n_q >= floor,
            "per_pair": per_pair, "arms": arm_stats}


def decide_verdict(completed: bool, shards: Mapping[str, Mapping[str, Any]]) -> str:
    if not completed or not shards:
        return "INCOMPLETE"
    return "PASS" if all(s["passed"] for s in shards.values()) else "FAIL_ORACLE_FLOOR"


def _batches(xs: Sequence[Any], n: int) -> Iterator[Sequence[Any]]:
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def run_oracle(c: Canary, worlds: Mapping[int, Mapping[str, Any]], plan: Mapping[str, Mapping[str, Any]],
               receipt: dict[str, Any], save: Callable[[], None], *, per_burst: int = PER_BURST,
               parity_tol: float) -> None:
    """Fork verification first (N=16 full-corpus prefix), then shared one-shot arms, then each shard's cached arms;
    receipt saved after every stage. Raises CanaryIncomplete / ThermalAbortError on fail-closed halts."""
    probes = scored_probes(worlds[max(worlds)])
    arms = receipt["arms"]
    n0 = min(worlds)
    key0 = f"N{n0}/full_corpus_oracle"
    prefix0 = plan[key0]["prefix"]
    cache0 = c.prefill(prefix0, f"prefill_N{n0}_full")
    sa, sb = (plan[key0]["prompts"][q["id"]]["suffix"] for q in probes[:2])
    receipt["cache_fork"] = verify_cache_fork(c, cache0, prefix0, sa, sb, tol=parity_tol)
    save()
    if not receipt["cache_fork"]["passed"]:
        raise CacheForkError(f"hybrid cache fork verification failed: {receipt['cache_fork']}")

    def score_arm(key: str, arm: str, cache: DynamicCache | None) -> None:
        recs = arms.setdefault(key, {})
        for chunk in _batches(probes, per_burst):
            with guarded_burst(c.rt, f"{key}_{chunk[0]['id']}", c.deadline):
                for q in chunk:
                    c.deadline.check(f"{key}_{q['id']}")
                    p = plan[key]["prompts"][q["id"]]
                    inp = p["suffix"] if cache is not None else p["ids"]
                    rec = c.generate(inp, fork_cache(cache) if cache is not None else c.new_cache(),
                                     f"{key}_{q['id']}")
                    recs[q["id"]] = {"pair": q["pair"], "template": q["phrasing"], "gold": q["answer"], **rec}
        save()

    for arm in ("closed_book", "A_plus_B_only"):
        score_arm(arm, arm, None)
    for n in sorted(worlds):
        for arm in ("B_corpus_only", "full_corpus_oracle"):
            key = f"N{n}/{arm}"
            cache = cache0 if key == key0 else c.prefill(plan[key]["prefix"], f"prefill_N{n}_{arm}")
            score_arm(key, arm, cache)
            del cache
        cache0 = None if n == n0 else cache0
        shard_arms = {a: arms[a] for a in ("closed_book", "A_plus_B_only")}
        shard_arms.update({a: arms[f"N{n}/{a}"] for a in ("B_corpus_only", "full_corpus_oracle")})
        receipt["accuracy"][f"N{n}"] = score_shard(probes, shard_arms)
        save()


# --------------------------------------------------------------------------- receipt + drivers


def new_receipt(mode: str, *, max_seconds: float, per_burst: int, max_new_tokens: int) -> dict[str, Any]:
    return {"schema": "gemma4_preport_canary/v1", "mode": mode,
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "completed": False, "incomplete_reason": "running", "verdict": "INCOMPLETE",
            "config": {"max_seconds": max_seconds, "clock_includes_model_load": True, "per_burst": per_burst,
                       "max_new_tokens": max_new_tokens, "pass_floor": PASS_FLOOR, "n_scored_pairs": N_SCORED,
                       "seed": SEED, "shards": list(SHARDS), "arms": list(ARMS), "parity_decode_steps": PARITY_DECODE_STEPS,
                       "decode_breathe_every": DECODE_BREATHE_EVERY, "prefill_chunk": PREFILL_CHUNK},
            "model": None, "admission": None, "sdpa_preflight": None, "world": None, "prefix_alignment": None,
            "cache_fork": None, "arms": {}, "accuracy": {}, "telemetry": None}


def _world_summary(worlds: Mapping[int, Mapping[str, Any]], plan: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return {f"N{n}": {"n_pairs": w["n_pairs"], "world_sha256": world_sha256(w), "reshuffled": w.get("reshuffled", False),
                      "n_docs": len(w["doc_order"]), "full_corpus_prefix_tokens": len(plan[f"N{n}/full_corpus_oracle"]["prefix"]),
                      "b_corpus_prefix_tokens": len(plan[f"N{n}/B_corpus_only"]["prefix"])} for n, w in worlds.items()}


def _finish(receipt: dict[str, Any], rt: Any, deadline: Deadline, save: Callable[[], None]) -> None:
    tel = rt.telemetry() if rt is not None else {}
    receipt["telemetry"] = {**tel, "wall_time_s": deadline.elapsed(), "active_time_s": tel.get("active_s"),
                            "duty_cycle": tel.get("duty"), "peak_vram_mb": tel.get("peak_vram_allocated_mb")}
    receipt["verdict"] = decide_verdict(receipt["completed"], receipt["accuracy"])
    save()


def execute(receipt: dict[str, Any], save: Callable[[], None], rt: Any, deadline: Deadline,
            body: Callable[[], None]) -> dict[str, Any]:
    """Run `body`; fail-closed halts become completed=False + incomplete_reason (never a verdict); unexpected errors
    are recorded and re-raised. Telemetry and the verdict are written in every case."""
    try:
        body()
        deadline.check("finalize")
        receipt["completed"], receipt["incomplete_reason"] = True, None
    except (CanaryIncomplete, ThermalAbortError) as exc:
        receipt["incomplete_reason"] = f"{type(exc).__name__}: {str(exc)[:600]}"
        _clear_exc_chain(exc)
    except BaseException as exc:
        receipt["incomplete_reason"] = f"{type(exc).__name__}: {str(exc)[:600]}"
        _clear_exc_chain(exc)
        raise
    finally:
        _finish(receipt, rt, deadline, save)
    return receipt


def tiny_gemma4(seed: int = 0) -> Any:
    """Tiny random Gemma-4-style text model: sliding + full layers (global head_dim 2x), KV-shared tail layers and
    per-layer inputs, so the hybrid DynamicCache path matches the real model's structure."""
    from transformers.models.gemma4 import Gemma4ForCausalLM, Gemma4TextConfig

    s, f = "sliding_attention", "full_attention"
    cfg = Gemma4TextConfig(vocab_size=4096, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                           num_attention_heads=4, num_key_value_heads=1, head_dim=16, global_head_dim=32,
                           sliding_window=16, layer_types=[s, s, f, s, s, f], num_kv_shared_layers=2,
                           hidden_size_per_layer_input=8, vocab_size_per_layer_input=4096,
                           max_position_embeddings=8192, final_logit_softcapping=30.0)
    torch.manual_seed(seed)
    return Gemma4ForCausalLM(cfg).eval()


def run_smoke_tiny(out: Path | None = None, *, max_seconds: float = MAX_SECONDS, max_new_tokens: int = 6,
                   deadline: Deadline | None = None) -> dict[str, Any]:
    """CPU-only end-to-end pass (never touches CUDA): SDPA preflight (CPU default dispatch, BF16 candidate vs FP32
    reference, pinned geometry), the pinned world, fallback-template prompts with prefix alignment, a tiny Gemma-4
    hybrid-cache model, fork verification, all 4 arms over both shards, scoring and the atomic receipt."""
    deadline = deadline or Deadline(max_seconds)
    receipt = new_receipt("smoke_tiny", max_seconds=deadline.max_seconds, per_burst=PER_BURST,
                          max_new_tokens=max_new_tokens)
    save = (lambda: _atomic_write_text(out, json.dumps(receipt, indent=2))) if out is not None else (lambda: None)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
    save()
    rt = _Runtime("cpu")

    def body() -> None:
        configs = resolve_attn_configs({}, require_local=False)
        receipt["sdpa_preflight"] = run_sdpa_preflight(configs, device="cpu", dtype=torch.bfloat16, backends=(None,),
                                                       rt=rt, deadline=deadline)
        save()
        if not receipt["sdpa_preflight"]["passed"]:
            raise SdpaPreflightError("no backend passed the SDPA preflight")
        tok = SmokeTokenizer(4096)
        pr = ChatPrompter(tok, allow_fallback=True)
        worlds = pinned_shards()
        plan = plan_prompts(pr, worlds)
        receipt["world"] = _world_summary(worlds, plan)
        receipt["prefix_alignment"] = {"checked_prompts": sum(len(v["prompts"]) for v in plan.values()), "ok": True}
        model = tiny_gemma4()
        receipt["model"] = {"name": "tiny_gemma4_smoke", "dtype": "float32",
                            "n_params": sum(p.numel() for p in model.parameters())}
        save()
        c = Canary(model, pr, rt=rt, deadline=deadline, stop_ids=set(STOP_IDS) | {tok.eos_token_id}, thought_ids=set(),
                   max_new_tokens=max_new_tokens, infer_backends=None)
        run_oracle(c, worlds, plan, receipt, save, parity_tol=PARITY_TOL["float32"])

    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, SMOKE_THREADS))
    try:
        return execute(receipt, save, rt, deadline, body)
    finally:
        torch.set_num_threads(threads)


def register_sdpa_repeat_kv() -> str:
    """Register `sdpa_repeat_kv` in transformers' attention + mask registries so EFFICIENT_ATTENTION runs
    Gemma-4 (hd=512 global & hd=256 sliding) with explicit repeat_kv and enable_gqa=False, preserving masks."""
    from transformers.integrations.sdpa_attention import repeat_kv
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    name = "sdpa_repeat_kv"

    def sdpa_repeat_kv_forward(
        module: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        dropout: float = 0.0,
        scaling: float | None = None,
        is_causal: bool | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        if hasattr(module, "num_key_value_groups"):
            key = repeat_kv(key, module.num_key_value_groups)
            value = repeat_kv(value, module.num_key_value_groups)
        is_causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
        is_causal = query.shape[2] > 1 and attention_mask is None and bool(is_causal)
        attn_output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=dropout,
            scale=scaling,
            is_causal=is_causal,
        )
        return attn_output.transpose(1, 2).contiguous(), None

    ALL_ATTENTION_FUNCTIONS.register(name, sdpa_repeat_kv_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(name, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    if name not in ALL_MASK_ATTENTION_FUNCTIONS._global_mapping:
        raise RuntimeError(f"{name!r} failed to register in ALL_MASK_ATTENTION_FUNCTIONS._global_mapping")
    return name


def run_cuda(args: argparse.Namespace, deadline: Deadline) -> dict[str, Any]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    from atlas.gpu_guard import query_gpu_telemetry

    model_dir = args.model_dir or _discover(MODEL_REPO)
    e4b_dir = args.e4b_config_dir or _discover(E4B_REPO)
    if model_dir is None:
        raise SystemExit("--model-dir is required (no cached gemma-4-E2B-it snapshot)")
    out = args.out or DEFAULT_OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt = new_receipt("cuda", max_seconds=args.max_seconds, per_burst=args.per_burst,
                          max_new_tokens=args.max_new_tokens)
    save = lambda: _atomic_write_text(out, json.dumps(receipt, indent=2))
    save()
    weight_bytes = sum(p.stat().st_size for p in Path(model_dir).glob("*.safetensors"))
    # Account for weights + hybrid cache + one-shot 3.5k-tok workspace (~4.5 GiB headroom)
    req_vram_mb = max(MIN_FREE_VRAM_MB, (weight_bytes / 2 ** 20) + 4608.0)
    receipt["model"] = {"repo": MODEL_REPO, "dir": str(model_dir), "identity": model_identity(model_dir),
                        "weight_file_bytes": weight_bytes, "dtype": "bfloat16", "cpu_ple_offload": False}
    with gpu_session("Gemma-4 E2B pre-port canary") as admit:
        model = None
        holder = {"rt": None}

        def body() -> None:
            nonlocal model
            if not torch.cuda.is_available():
                raise AdmissionError("--device cuda requested but CUDA is unavailable")
            idx = admit(ADMIT_PARAM_CAP)  # lease refresh (10 GB class) + AC + <= 70 C + class floor
            t = query_gpu_telemetry(gpu_index=idx)
            _validate_power(t, "admission")
            free_mb = float(t.vram_total_mib - t.vram_used_mib)
            receipt["admission"] = {"gpu_index": idx, "free_vram_mb": free_mb, "min_free_vram_mb": req_vram_mb,
                                    "temp_c": t.temp_c, "max_start_temp_c": GPU_MAX_START_TEMP_C,
                                    "power_w": t.power_w, "ac_online": t.ac_online, "lease_vram_gb_published": 10.0,
                                    "note": "byte-based admission (weights + 4.5 GiB cache/workspace margin)"}
            save()
            if free_mb < req_vram_mb:
                raise AdmissionError(f"free VRAM {free_mb:.0f} MB < {req_vram_mb:.0f} MB")
            rt_ = _Runtime("cuda", idx)
            rt_.guard.soft_temp_c, rt_.guard.resume_temp_c, rt_.guard.max_temp_c = 72.0, 68.0, 76.0
            holder["rt"] = rt_
            configs = resolve_attn_configs({"E2B": Path(model_dir), "E4B": e4b_dir}, require_local=True)
            receipt["sdpa_preflight"] = run_sdpa_preflight(configs, device="cuda", dtype=torch.bfloat16,
                                                           backends=CUDA_SDPA_BACKENDS, rt=rt_, deadline=deadline)
            save()
            if not receipt["sdpa_preflight"]["passed"]:
                raise SdpaPreflightError("no fused backend passed forward+backward on all shapes for E2B and E4B")
            tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            pr = ChatPrompter(tok)
            thought = {int(tok.convert_tokens_to_ids(s)) for s in THOUGHT_TOKENS}
            if tok.unk_token_id in thought:
                raise PrefixAlignmentError(f"thought-channel tokens missing from the vocabulary: {THOUGHT_TOKENS}")
            worlds = pinned_shards()
            plan = plan_prompts(pr, worlds)
            receipt["world"] = _world_summary(worlds, plan)
            receipt["prefix_alignment"] = {"checked_prompts": sum(len(v["prompts"]) for v in plan.values()), "ok": True,
                                           "bos_id": pr.bos_id, "thought_ids": sorted(thought)}
            save()
            deadline.check("before_load")
            used, est = check_load_headroom(model_dir, "cuda", torch.bfloat16)
            receipt["admission"].update({"host_ram_used_gb": used, "host_ram_load_est_gb": est})
            attn_impl = register_sdpa_repeat_kv()
            model = Gemma4ForConditionalGeneration.from_pretrained(str(model_dir), dtype=torch.bfloat16,
                                                                   attn_implementation=attn_impl,
                                                                   local_files_only=True).eval()
            param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
            receipt["model"]["n_params"] = sum(p.numel() for p in model.parameters())
            receipt["model"]["param_bytes"] = param_bytes
            req_move_mb = max(req_vram_mb, (param_bytes / 2 ** 20) + 4608.0)
            free_now = torch.cuda.mem_get_info()[0] / 2 ** 20
            receipt["admission"].update({"free_vram_mb_before_move": free_now, "req_vram_mb_before_move": req_move_mb})
            if free_now < req_move_mb:
                raise AdmissionError(f"free VRAM {free_now:.0f} MB < {req_move_mb:.0f} MB before the move")
            torch.cuda.reset_peak_memory_stats()
            with guarded_burst(rt_, "load", deadline):
                model = model.to("cuda")
            stop = set(STOP_IDS) | {int(tok.eos_token_id)}
            receipt["config"]["stop_ids"] = sorted(stop)
            c = Canary(model, pr, rt=rt_, deadline=deadline, stop_ids=stop, thought_ids=thought,
                       max_new_tokens=args.max_new_tokens,
                       infer_backends=list(receipt["sdpa_preflight"]["passing_backends"]))
            run_oracle(c, worlds, plan, receipt, save, per_burst=args.per_burst, parity_tol=PARITY_TOL["bfloat16"])

        class _RtProxy:  # telemetry from the runtime once it exists
            def telemetry(self) -> dict[str, Any]:
                return holder["rt"].telemetry() if holder["rt"] is not None else {}

        try:
            execute(receipt, save, _RtProxy(), deadline, body)
        finally:
            model = None
            holder["rt"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # before the session releases the lease and the local lock
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    deadline_t0 = time.monotonic()
    ap = argparse.ArgumentParser(description=" ".join(__doc__.split("\n\n")[0].split()))
    ap.add_argument("--smoke-tiny", action="store_true", help="tiny synthetic CPU end-to-end check (never CUDA)")
    ap.add_argument("--device", choices=("cuda",), default=None, help="real canary on the GPU")
    ap.add_argument("--model-dir", type=Path, default=None, help="local gemma-4-E2B-it snapshot")
    ap.add_argument("--e4b-config-dir", type=Path, default=None, help="local gemma-4-E4B-it snapshot (config only)")
    ap.add_argument("--out", type=Path, default=None, help="atomic JSON receipt")
    ap.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    ap.add_argument("--per-burst", type=int, default=PER_BURST)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    args = ap.parse_args(argv)
    if args.per_burst < 1 or args.max_new_tokens < 1 or args.max_seconds <= 0:
        raise SystemExit("--per-burst, --max-new-tokens and --max-seconds must be positive")
    deadline = Deadline(args.max_seconds)
    deadline.t0 = deadline_t0  # the wall clock starts at launch
    if args.smoke_tiny:
        r = run_smoke_tiny(args.out, deadline=deadline)
        ok = r["completed"] and r["sdpa_preflight"]["passed"] and r["cache_fork"]["passed"]
    elif args.device == "cuda":
        r = run_cuda(args, deadline)
        ok = r["completed"]
    else:
        raise SystemExit("pass --smoke-tiny or --device cuda")
    print(json.dumps({"completed": r["completed"], "incomplete_reason": r["incomplete_reason"], "verdict": r["verdict"],
                      "qualifying": {k: v["qualifying"] for k, v in r["accuracy"].items()},
                      "sdpa_passing_backends": (r["sdpa_preflight"] or {}).get("passing_backends"),
                      "cache_fork_passed": (r["cache_fork"] or {}).get("passed"),
                      "wall_time_s": round(r["telemetry"]["wall_time_s"], 1), "out": str(args.out or "")}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
