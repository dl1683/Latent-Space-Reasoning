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
10 GB class), < 50 GB SI (46.566 GiB) host RAM at admission, before from_pretrained and before every burst, 72 / 68 / 76
C thermal + 140 W -> 110 W power hysteresis before every burst, bursts of 8 probes, a full admission (deadline +
watchdog + AC check, then ONE absolute-deadline admission loop that waits until thermal / power hysteresis and
the guard's sticky thermal / host-RAM latches are all clear in the same pass) before every forward, a stop check
after every decoded token, breathe every 4 decode steps (duty <= 70%: rest owed = active * 3/7 minus duty sleep and
cooldown waits, active = in-burst compute only, cooldown waits never active), a CUDA drain before the watchdog stops
on a failed burst, and a --max-seconds wall deadline (clock starts at launch, model load included) enforced through
deadline-aware cooldowns. The receipt is an atomic JSON written per stage with completed / incomplete_reason kept apart from accuracy.

Stage 0 (--stage0-global-gate, same pinned N=16 world / chat template / stop IDs / hybrid cache / guards): joint-mode
GatedLatentReader on every global layer of the stock donor (native producer KV only, fixed_joint_bias=0.0,
memory_rope_mode="negative"). Qualifying pairs come from --canary-receipt (N16 world hash must match the pin) or are
recomputed with run_oracle on N16. Check 1: reader(ids, memory=None) vs the untouched donor, max |logit diff| == 0.0.
Check 2: stock [prefix + suffix] with every SLIDING layer's suffix-to-prefix edges blocked (global layers and all other
sliding edges stock, no spacer) vs suffix-only injection of the full-corpus producer pre-RoPE KV (prefix_len = full
prefix), AND the hybrid-cache masked stock (stock prefix prefill forked, suffix + decodes through the hook) vs the
cache-free masked stock: max |logit diff| over every suffix position + 4 decodes (FP32 <= 1e-4, BF16 <= 1.5) and exact
greedy match on the answer-decode positions (decode_greedy_match gates; all_positions_greedy_match over every suffix
position is reported, since a near-tied prompt-internal BF16 argmax can flip within tolerance). Check 3:
all 32 held-out 2-hop probes under global_only_injected, masked_stock_sliding_blocked (the Check-2-verified hybrid-cache
arm) and wrong_bank_control (B_corpus_only bank, identical suffix IDs); x/16 pairs, x/|qualifying| pairs and probe EM
per arm; PASS needs Checks 1-2 and >= 10/16 pairs (both templates) for global_only_injected. CUDA pins SDPA to
EFFICIENT_ATTENTION only and exits non-zero on any verdict but PASS; --smoke-tiny exits 0 on completion + Checks 1-2 (a
random tiny donor cannot pass the recall floor).

--model-variant {E2B,E4B} (default E2B) picks the CUDA donor: E4B discovers google--gemma-4-E4B-it unless --model-dir is
given, reads the E2B config (--e2b-config-dir, else cached) for the preflight, labels the lease / receipt with the variant
and repo, writes a *_e4b.json default receipt, and fails closed (before the lease) on a --canary-receipt whose model repo
is not the active one. Both variants share the tokenizer, so the pinned N16 world hash and 942-token prefix still apply.

Usage:
  python -m atlas.benchmarks.probe_gemma4_oracle_and_sdpa --smoke-tiny [--out data_local/probe_gemma4_smoke.json]
  python -m atlas.benchmarks.probe_gemma4_oracle_and_sdpa --device cuda [--max-seconds 240]
  python -m atlas.benchmarks.probe_gemma4_oracle_and_sdpa --stage0-global-gate --smoke-tiny [--out ...]
  python -m atlas.benchmarks.probe_gemma4_oracle_and_sdpa --stage0-global-gate --device cuda [--canary-receipt R.json]
  python -m atlas.benchmarks.probe_gemma4_oracle_and_sdpa --stage0-global-gate --device cuda --model-variant E4B
      [--canary-receipt E4B_R.json | --max-seconds 900]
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

from atlas.benchmarks.eval_distilled_kv_compose import (COOL_MAX_WAIT_S, COOL_POLL_IN_BURST_S, COOL_POLL_S,
                                                        DECODE_BREATHE_EVERY, PACE_MAX_WAIT_S, POWER_HIGH_W,
                                                        POWER_RESUME_W, PREFILL_CHUNK,
                                                        SYSTEM_PROMPT, ThermalAbortError, _check, _cut,
                                                        _guard_errors, _hard_check, _release, _sample, _sdpa_ctx,
                                                        answer_em, build_world, doc_block, doc_text, fork_cache,
                                                        leakage_report, world_sha256)
from atlas.benchmarks.eval_gated_reader_swap import (GPU_MAX_START_TEMP_C, _atomic_write_text, _check_host_ram,
                                                     _clear_exc_chain, _discover, _Runtime, gpu_session)
from atlas.benchmarks.eval_neighbor_ctx_kv import SmokeTokenizer, check_load_headroom, model_identity

ROOT = Path(__file__).resolve().parents[2]
MODEL_REPO, E4B_REPO = "google--gemma-4-E2B-it", "google--gemma-4-E4B-it"
VARIANT_REPOS = {"E2B": MODEL_REPO, "E4B": E4B_REPO}  # --model-variant -> HF cache repo (E2B is the default donor)
DEFAULT_OUT = ROOT / "data_local/probe_gemma4_oracle_and_sdpa.json"
DEFAULT_STAGE0_OUT = ROOT / "data_local/probe_gemma4_stage0_global_gate.json"
EXPECTED_ATTN = {"E2B": {"H_q": 8, "H_kv": 1, "head_dim": 512, "scale": 1.0},
                 "E4B": {"H_q": 8, "H_kv": 2, "head_dim": 512, "scale": 1.0}}
SDPA_SHAPES = ((64, 17, 0), (256, 17, 0), (256, 1, 8), (256, 512, 0))  # (M, T_q, decode_cache_tokens)
SDPA_OUT_TOL, SDPA_GRAD_TOL = 0.5, 0.15
SDPA_GATED_GRADS = ("dQ", "dK_mem", "dV_mem")
CUDA_SDPA_BACKENDS = ("CUDNN_ATTENTION", "EFFICIENT_ATTENTION")  # never MATH on CUDA
STAGE0_SDPA_BACKEND = "EFFICIENT_ATTENTION"  # Gemma-4 CUDA Stage 0: pinned alone (never CUDNN_ATTENTION or MATH)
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
MAX_HOST_RAM_GIB = 50.0 * (1000 ** 3) / (1024 ** 3)  # host RAM ceiling < 50.000 GB SI (~46.566 GiB), strict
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


def _cool_wait(rt: Any, g: Any, t: Any, label: str, deadline: Deadline, *, in_burst: bool, poll_s: float,
               max_wait_s: float) -> Any:
    """Shared thermal (soft -> resume C) + board-power (POWER_HIGH_W -> POWER_RESUME_W) hysteresis wait; returns the
    releasing sample. Every wait episode increments guard.cooldown_pauses and rt.thermal_/power_cooldown_pauses (by
    cause). The waited wall time goes to rt.thermal_wait_s and is NEVER active: rt._mark (the open active window) is
    shifted past it, so neither the next breathe nor a failed-burst close charges it."""
    hot, surge = t.temp_c >= g.soft_temp_c, t.power_w > POWER_HIGH_W
    if not (hot or surge):
        return t
    g.cooldown_pauses = int(getattr(g, "cooldown_pauses", 0)) + 1
    rt.thermal_cooldown_pauses = int(getattr(rt, "thermal_cooldown_pauses", 0)) + int(hot)
    rt.power_cooldown_pauses = int(getattr(rt, "power_cooldown_pauses", 0)) + int(surge)
    stop = time.monotonic() + max_wait_s
    t0 = time.perf_counter()
    try:
        while not (t.temp_c <= g.resume_temp_c and t.power_w <= POWER_RESUME_W):
            deadline.check(f"{label}_cool")
            if time.monotonic() > stop:
                raise ThermalAbortError(f"{label}: GPU did not cool ({t.temp_c:.1f} C, {t.power_w:.0f} W)")
            _deadline_sleep(poll_s, deadline, f"{label}_cool")
            with _guard_errors(label):
                t = _sample(g, in_burst)
                _hard_check(g, t, label)
                _validate_power(t, label)
    finally:
        waited = time.perf_counter() - t0
        rt.thermal_wait_s = float(getattr(rt, "thermal_wait_s", 0.0)) + waited
        if getattr(rt, "_mark", None) is not None:
            rt._mark += waited
    return t


def _sampled(g: Any, label: str, in_burst: bool) -> Any:
    with _guard_errors(label):
        t = _sample(g, in_burst)
        _hard_check(g, t, label)
        _validate_power(t, label)
    return t


def deadline_cooldown(rt: Any, label: str, deadline: Deadline) -> None:
    """Thermal (soft 72 -> resume 68 C) + board-power (140 -> 110 W) hysteresis before a burst admission, waiting no
    longer than the wall deadline (DeadlineExceeded) or COOL_MAX_WAIT_S (ThermalAbortError). CPU: deadline only."""
    deadline.check(label)
    g = getattr(rt, "guard", None)
    if g is None:
        return
    _cool_wait(rt, g, _sampled(g, label, False), label, deadline, in_burst=False, poll_s=COOL_POLL_S,
               max_wait_s=COOL_MAX_WAIT_S)


def check_host_ram_ceiling(used_gib: float, label: str) -> float:
    """Fail closed (AdmissionError) unless host RAM used (GiB) < MAX_HOST_RAM_GIB (50 GB SI); -> used_gib."""
    if not float(used_gib) < MAX_HOST_RAM_GIB:
        raise AdmissionError(f"{label}: host RAM {used_gib:.2f} GiB used >= {MAX_HOST_RAM_GIB:.3f} GiB "
                             "(50 GB SI ceiling; fail-closed)")
    return float(used_gib)


def _open_window(rt: Any) -> None:
    """Start an active (compute) window: only time inside guarded bursts, minus cooldown waits, is ever active."""
    if hasattr(rt, "_mark") and hasattr(rt, "active_s"):
        rt._mark = time.perf_counter()


def _charge_active(rt: Any) -> None:
    """Close the open active window into rt.active_s (cooldown waits were already shifted out of it)."""
    mark = getattr(rt, "_mark", None)
    if mark is None or not hasattr(rt, "active_s"):
        return
    now = time.perf_counter()
    rt.active_s += max(0.0, now - mark)
    rt._mark = now


def _duty_credit(rt: Any) -> float:
    """GPU rest already taken: duty sleep (idle_s) plus cooldown waits (thermal_wait_s), each counted once."""
    return float(getattr(rt, "idle_s", 0.0)) + float(getattr(rt, "thermal_wait_s", 0.0))


def deadline_breathe(rt: Any, label: str, deadline: Deadline) -> None:
    """In-burst power/thermal validation + deadline-bounded duty/cooldown check. Duty: rest owed = active * 3/7 (<= 70%
    duty) minus rest already taken (idle_s + thermal_wait_s), so a cooldown wait is never double-charged as duty."""
    deadline.check(label)
    g = getattr(rt, "guard", None)
    if g is None:
        return
    if _is_cuda(rt):
        torch.cuda.synchronize()  # the active window ends when the queued kernels finish
    _cool_wait(rt, g, _sampled(g, label, True), f"{label}_pace", deadline, in_burst=True, poll_s=0.5,
               max_wait_s=min(PACE_MAX_WAIT_S, max(0.0, deadline.remaining())))
    if hasattr(rt, "active_s") and hasattr(rt, "idle_s") and getattr(rt, "_mark", None) is not None:
        _charge_active(rt)
        need = rt.active_s * (3.0 / 7.0) - _duty_credit(rt)
        if need > 0.0:
            t0 = time.perf_counter()
            try:
                _deadline_sleep(need, deadline, f"{label}_duty")
            finally:
                rt.idle_s += time.perf_counter() - t0
                rt._mark = time.perf_counter()  # a deadline raise mid-sleep: the failed-burst close never charges it
        rt._mark = time.perf_counter()
    deadline.check(label)


def _admission_wait(rt: Any, g: Any, label: str, deadline: Deadline, *, poll_s: float = COOL_POLL_IN_BURST_S) -> Any:
    """ONE admission loop over every cooldown condition, bounded by an absolute monotonic deadline
    (end_mono = min(start + PACE_MAX_WAIT_S, start + wall budget left), compared against time.monotonic(), so
    telemetry-read overhead counts against it). Each pass re-reads everything: watchdog trip, the latest
    telemetry (hard AC / temperature limit, valid power), every watchdog sample recorded since the previous pass,
    then the guard's sticky thermal / host-RAM latches (guard.latch_cooled(), non-sleeping). Local latches:
    power (>= POWER_HIGH_W latches, released only at <= POWER_RESUME_W) and temperature (>= soft latches, released
    only at <= resume) live on the runtime (rt._admit_state) together with the guard-sample cursor, so they
    survive across passes AND across admissions: an excursion recorded by the watchdog during the previous forward
    is replayed in order, and neither a thermal wait nor a cooler later read erases it. Once any wait has begun,
    release also needs temperature <= resume AND power <= POWER_RESUME_W together. A forward is admitted only on a
    pass where every condition holds at once and no watchdog sample landed after the latch check (one that did
    forces a fresh pass); any condition that re-asserts during a wait (RAM 53 -> 51 GiB, 73 -> 68 C,
    150 -> 130 W) keeps the loop waiting. Both bounds are re-checked before every telemetry read and right before
    admitting, a wait never eats the room one more pass of reads needs, and admission also requires (read together
    under the guard lock) no sticky watchdog trip and no sample newer than the cursor. The wait is
    never active time (rt.thermal_wait_s, rt._mark shifted past it). Expiry raises DeadlineExceeded when the
    wall budget was the binding bound, else ThermalAbortError (latched on the guard as a sticky trip)."""
    confirm = getattr(g, "latch_cooled", None)
    if not callable(confirm):
        raise ThermalAbortError(f"{label}: guard exposes no sticky-latch check (fail-closed)")
    start = time.monotonic()
    wall_left = max(0.0, deadline.remaining())
    wall_bound = wall_left <= PACE_MAX_WAIT_S
    end_mono = start + min(PACE_MAX_WAIT_S, wall_left)
    st = _admit_state(rt, g)
    causes: set[str] = set()
    cost = 0.0  # longest admission pass so far (its telemetry reads): a sleep never eats the room for one more
    t0 = time.perf_counter()

    def note(s: Any) -> None:  # hysteresis update from one telemetry sample, in recorded order
        _validate_power(s, f"{label}_admit")
        if s.power_w >= POWER_HIGH_W:
            st["power"] = True
        elif s.power_w <= POWER_RESUME_W:
            st["power"] = False
        if not (math.isfinite(s.temp_c) and s.temp_c < g.soft_temp_c):
            st["hot"] = True
        elif s.temp_c <= g.resume_temp_c:
            st["hot"] = False

    def since() -> list[Any]:
        new = _samples_since(g, st["seq"], f"{label}_admit_wd")
        st["seq"] += len(new)
        return new

    def expire(t: Any) -> None:
        now = time.monotonic()
        if wall_bound:
            deadline.check(f"{label}_admit_cool")
            raise DeadlineExceeded(f"{label}: wall deadline {deadline.max_seconds:.0f} s spent during the "
                                   f"admission cooldown ({now - start:.2f} s)")
        read = "no reading" if t is None else f"{t.temp_c:.1f} C, {t.power_w:.0f} W"
        msg = (f"{label}: GPU failed to cool for admission after {now - start:.1f} s ({read}, "
               f"latches {sorted(causes)}; fail-closed)")
        latch = getattr(g, "_latch", None)
        if callable(latch):
            latch(msg)
        raise ThermalAbortError(msg)

    def gate() -> None:  # before every telemetry read and before admitting: wall deadline AND the absolute bound
        deadline.check(f"{label}_admit")
        if time.monotonic() >= end_mono:
            expire(t)

    def retry() -> None:  # an immediate re-pass needs room for one full pass of reads: else wait out, fail closed
        left = end_mono - time.monotonic()
        if left < cost:
            time.sleep(max(0.0, left))
            gate()
            expire(t)

    t: Any = None
    try:
        while True:
            gate()
            p0 = time.monotonic()
            _check(rt, f"{label}_admit")  # watchdog trip
            for s in since():
                note(s)
            gate()
            t = _sampled(g, f"{label}_admit", True)
            note(t)
            gate()
            with _guard_errors(f"{label}_admit_latch"):  # no guard read starts at/after end_mono (same clock)
                guard_ok = bool(confirm(f"{label}_admit_latch", deadline=end_mono, clock=time.monotonic))
            gate()  # an expired latch check is the bound, never a latch cooldown cause
            late = since()  # a watchdog sample that landed during the latch check
            for s in late:
                note(s)
            cost = max(cost, time.monotonic() - p0)
            joint = not causes or (t.temp_c <= g.resume_temp_c and t.power_w <= POWER_RESUME_W)
            ok = guard_ok and not st["hot"] and not st["power"] and joint
            if ok and not late:
                gate()  # a pass that straddled either bound never admits
                with g._lock:  # sticky trip, sample sequence AND both bounds read together (lock wait counts)
                    trip, seq = getattr(g, "_trip_reason", None), int(g._life_agg["count"])
                    late_lock = deadline.remaining() <= 0 or time.monotonic() >= end_mono
                if trip is not None:
                    raise ThermalAbortError(f"{label}: watchdog tripped during admission (fail-closed): {trip}")
                if late_lock:  # acted on after release: expire() latches via g._lock (non-reentrant)
                    gate()
                    expire(t)
                if seq == st["seq"]:
                    return t
                retry()
                continue  # a sample landed after the last audit: re-verify in a fresh pass
            if ok:
                retry()
                continue  # not one verified snapshot: re-verify every condition in a fresh pass (no sleep)
            new_causes = {c for c, on in (("thermal", st["hot"]), ("power", st["power"]),
                                         ("latch", not guard_ok)) if on} - causes
            if not causes:
                g.cooldown_pauses = int(getattr(g, "cooldown_pauses", 0)) + 1
            for c in ("thermal", "power", "latch"):  # counted once per episode, by cause
                attr = f"{c}_cooldown_pauses"
                setattr(rt, attr, int(getattr(rt, attr, 0)) + int(c in new_causes))
            causes |= new_causes or {"joint"}
            now = time.monotonic()
            if now >= end_mono:
                expire(t)
            nap = min(poll_s, end_mono - now - cost)
            if nap <= 0.0:  # no full pass of reads fits before the bound: wait it out, then fail closed (no reads)
                time.sleep(end_mono - now)
                expire(t)
            time.sleep(nap)
    finally:
        if causes:
            waited = time.perf_counter() - t0
            rt.thermal_wait_s = float(getattr(rt, "thermal_wait_s", 0.0)) + waited
            if getattr(rt, "_mark", None) is not None:
                rt._mark += waited


def _admit_state(rt: Any, g: Any, seq0: int | None = None) -> dict[str, Any]:
    """The runtime's admission hysteresis state for guard `g` (power / thermal latches + guard-sample cursor). A new
    state's cursor starts at `seq0` (guarded_burst passes its pre-admission sequence, so the burst's own admission
    and entry samples are replayed on the first forward) or, for a direct caller, at the oldest retained sample."""
    st = getattr(rt, "_admit_state", None)
    if not isinstance(st, dict) or st.get("guard") is not g:
        if seq0 is None:
            seq, snap = _sample_snapshot(g)
            seq0 = seq - len(snap)
        st = rt._admit_state = {"guard": g, "seq": int(seq0), "power": False, "hot": False}
    return st


def deadline_admit(rt: Any, label: str, deadline: Deadline) -> None:
    """Pre-forward admission (before EVERY forward submission): deadline + watchdog + AC / hard-limit check, then
    ONE deadline-bounded loop (_admission_wait) that admits only when thermal / power hysteresis and the guard's
    sticky thermal / host-RAM latches are all clear together; cooldown waits are excluded from active time."""
    deadline.check(label)
    _check(rt, label)
    g = getattr(rt, "guard", None)
    if g is None:
        return
    if _is_cuda(rt):
        torch.cuda.synchronize()  # drain the prior async forward before sampling telemetry or crediting a cooldown
    _admission_wait(rt, g, label, deadline)
    deadline.check(label)


def _is_cuda(rt: Any) -> bool:
    return getattr(rt, "device", None) == "cuda" and torch.cuda.is_available()


def _drain_cuda(rt: Any) -> BaseException | None:
    """torch.cuda.synchronize() on a CUDA runtime so no queued kernel outlives the watchdog; returns (never raises)
    the sync error so a failed burst still releases its guard."""
    if not _is_cuda(rt):
        return None
    try:
        torch.cuda.synchronize()
    except Exception as exc:  # a sticky CUDA fault: surfaced by guarded_burst after the guard is released
        return exc
    return None


def _sample_snapshot(g: Any) -> tuple[int, list[Any]]:
    """(lifetime sample sequence number, retained samples), read together under the guard's lock.

    `g.samples` is a bounded deque: its length saturates at maxlen and it cannot be sliced, so new samples are
    identified by the guard's monotonic lifetime count (`_life_agg["count"]`, bumped with every append under
    `_lock` and never reset), never by deque index. Iterating the deque under that lock also rules out a
    concurrent watchdog append ("deque mutated during iteration")."""
    with g._lock:
        return int(g._life_agg["count"]), list(g.samples)


def _samples_since(g: Any, seq0: int, label: str) -> list[Any]:
    """Every sample recorded after lifetime sequence number `seq0` (fail-closed if any was evicted unaudited)."""
    seq, snap = _sample_snapshot(g)
    new = seq - seq0
    if new < 0:
        raise ThermalAbortError(f"{label}: guard sample sequence went backwards ({seq0} -> {seq}; fail-closed)")
    if new > len(snap):
        raise ThermalAbortError(f"{label}: {new - len(snap)} watchdog sample(s) were evicted from the bounded "
                                f"sample buffer before the power audit (fail-closed)")
    return snap[len(snap) - new:] if new else []


@contextlib.contextmanager
def guarded_burst(rt: Any, label: str, deadline: Deadline) -> Iterator[None]:
    """Self-contained deadline-aware burst: RAM + thermal/power admission, live watchdog, post-sync power audit
    across every watchdog sample, deadline-capped duty pacing, and bounded duty recovery on ANY exit failure. Active
    time is measured from burst entry (cooldown waits excluded); a failed burst drains CUDA BEFORE the watchdog stops."""
    with _guard_errors(label):
        check_host_ram_ceiling(rt.check_ram(), label)
    deadline_cooldown(rt, label, deadline)
    g = getattr(rt, "guard", None)
    # Captured BEFORE admission: the guard records its admission sample inside cm.__enter__(), and that sample
    # belongs to this burst's power audit (a 0 W admission reading must fail it, not escape it).
    start_seq = _sample_snapshot(g)[0] if g is not None else 0
    if g is not None:  # a first forward's admission also replays this burst's admission / entry samples
        _admit_state(rt, g, start_seq)
    with _guard_errors(label):
        cm = rt.burst()
        cm.__enter__()
    _open_window(rt)
    a0, c0 = float(getattr(rt, "active_s", 0.0)), _duty_credit(rt)
    failed = True
    body_done = False
    cm_closed = False
    try:
        if g is not None:
            _sampled(g, f"{label}_entry", True)
        yield
        body_done = True
        if _is_cuda(rt):
            torch.cuda.synchronize()
        deadline_breathe(rt, f"{label}_exit", deadline)
        with _guard_errors(f"{label}_stop"):
            cm.__exit__(None, None, None)
        cm_closed = True
        if g is not None:
            for s in _samples_since(g, start_seq, f"{label}_wd_sample"):
                _validate_power(s, f"{label}_wd_sample")
        failed = False
    finally:
        if failed:
            exc = sys.exc_info()[1]
            power_err: ThermalAbortError | None = None
            try:
                drain_err = None
                if not cm_closed:
                    drain_err = _drain_cuda(rt)  # before the watchdog stops: no async CUDA work outlives it
                    _release(cm, exc)
                if g is not None:
                    for s in _samples_since(g, start_seq, f"{label}_wd_sample"):
                        _validate_power(s, f"{label}_wd_sample")
                if drain_err is not None:
                    raise ThermalAbortError(f"{label}: CUDA drain failed in a failed burst: {drain_err}") from drain_err
            except ThermalAbortError as pe:
                power_err = pe
                raise
            except Exception as guard_exc:
                if body_done and isinstance(exc, (DeadlineExceeded, ThermalAbortError)):
                    pass
                else:
                    raise ThermalAbortError(f"{label}: guard halt releasing failed burst: {guard_exc}") from guard_exc
            finally:
                _charge_active(rt)
                if g is not None:
                    need = (float(getattr(rt, "active_s", 0.0)) - a0) * (3.0 / 7.0) - (_duty_credit(rt) - c0)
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
        deadline_admit(rt, f"{label}_fwd", deadline)  # the latched cooldown gates preflight kernels too
        return f()


def admitted_model_to(model: Any, rt: Any, deadline: Deadline, device: str = "cuda") -> Any:
    """Host-to-device model transfer as its own guarded burst, with the full joint admission (deadline, watchdog,
    thermal / power hysteresis, sticky latches) immediately before model.to(device): a hot or high-power reading
    recorded after burst entry, or a deadline spent there, refuses the transfer instead of following it."""
    return _in_burst(rt, "load", deadline, lambda: model.to(device))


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
    """Plain-model runner: DynamicCache(config=text_config) everywhere, fused-only SDPA on CUDA, a full deadline_admit
    (deadline + watchdog + AC / thermal / power hysteresis) before EVERY forward, a stop check after every decoded token
    (no forward after a stop ID) and a breathe every DECODE_BREATHE_EVERY decode steps (pacing only)."""

    def __init__(self, model: Any, prompter: ChatPrompter, *, rt: Any, deadline: Deadline, stop_ids: set[int],
                 thought_ids: set[int], max_new_tokens: int, infer_backends: Sequence[str] | None) -> None:
        self.model, self.pr, self.rt, self.deadline = model, prompter, rt, deadline
        self.text_config = model.config.get_text_config()
        self.stop, self.thought, self.max_new = set(stop_ids), set(thought_ids), int(max_new_tokens)
        self.backends = list(infer_backends) if infer_backends else None
        self.dev = next(model.parameters()).device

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
        """Greedy decode (call inside a burst): admission before every forward, one host read of each token (the stop
        check) so no forward is ever submitted after a stop ID; the next input stays on device."""
        x, out = self._ids(ids), []
        for t in range(self.max_new):
            if t > 0 and t % DECODE_BREATHE_EVERY == 0 and self.rt.guard is not None:
                deadline_breathe(self.rt, f"{tag}_pace{t}", self.deadline)
            deadline_admit(self.rt, f"{tag}_fwd{t}", self.deadline)
            x = self.fwd(x, cache).argmax(-1, keepdim=True)
            out.append(int(x))
            if out[-1] in self.stop:
                break
        return out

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
            deadline_admit(self.rt, f"{tag}_tf{s}", self.deadline)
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


# --------------------------------------------------------------------------- Stage 0: masked-stock global-only gate


STAGE0_SCHEMA = "gemma4_stage0_global_gate/v1"
STAGE0_WORLD_SHA256 = "20214f15e44e586b9be9984921124f8f5a0ad2d69a8a79ed0a9c593a15711a70"  # canary N16 world (seed 99)
STAGE0_PREFIX_TOKENS = 942  # canary N16 full-corpus prefix under the real chat template (E2B and E4B share it)
STAGE0_PARITY_TOL = {"float32": 1e-4, "bfloat16": 1.5}
STAGE0_ARMS = ("global_only_injected", "masked_stock_sliding_blocked", "wrong_bank_control")
FULL_KEY, BANK_B_KEY = "N16/full_corpus_oracle", "N16/B_corpus_only"


class ReaderCanary(Canary):
    """Canary whose forward runs suffix-only through a GatedLatentReader with `memory` (a PreparedMemoryCache) and
    DynamicCache(config=text_config); generate / teacher_forced / guards are inherited unchanged."""

    def __init__(self, model: Any, reader: Any, memory: Any, prompter: ChatPrompter, **kw: Any) -> None:
        super().__init__(model, prompter, **kw)
        self.reader, self.memory = reader, memory

    def fwd(self, x: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
        with _sdpa_ctx(self.backends):
            return self.reader(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1,
                               memory=self.memory).logits[:, -1]


class MaskedStockCanary(Canary):
    """Stock model with every SLIDING layer's suffix-to-prefix edges blocked (sliding_suffix_blocked). Cached (Check 3):
    a STOCK prefix prefill in DynamicCache(config=text_config) (global + sliding layers; the block never touches rows
    q < prefix_len) forked per probe, then suffix + decode through the hook with each key column mapped to its absolute
    position from the cache's past_seen_tokens. full_logits is the cache-free reference Check 2 verifies it against."""

    def __init__(self, model: Any, prefix_len: int, prompter: ChatPrompter, **kw: Any) -> None:
        super().__init__(model, prompter, **kw)
        self.prefix_len = int(prefix_len)

    def cached_logits(self, x: torch.Tensor, cache: DynamicCache, keep: int) -> torch.Tensor:
        """[1, keep, V] logits of a cached forward over `x` (past_seen_tokens read before the call)."""
        with _sdpa_ctx(self.backends), sliding_suffix_blocked(self.model, self.prefix_len,
                                                              past_seen=cache.get_seq_length()):
            return self.model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=keep).logits

    def fwd(self, x: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
        return self.cached_logits(x, cache, 1)[:, -1]

    def full_logits(self, x: torch.Tensor, keep: int) -> torch.Tensor:
        with _sdpa_ctx(self.backends), sliding_suffix_blocked(self.model, self.prefix_len):
            return self.model(input_ids=x, use_cache=False, logits_to_keep=keep).logits


def load_canary_qualifying(path: Path, expected_repo: str | None = None) -> dict[str, Any]:
    """Qualifying N16 pairs from a canary receipt; `completed` is not required, the N16 world hash is, and (CUDA) so is
    a canary model repo equal to `expected_repo` (an E2B canary never qualifies pairs for an E4B gate)."""
    r = json.loads(Path(path).read_text(encoding="utf-8"))
    repo = (r.get("model") or {}).get("repo")
    if expected_repo is not None and repo != expected_repo:
        raise CanaryIncomplete(f"canary receipt model repo {repo!r} != active model repo {expected_repo!r} ({path})")
    sha = ((r.get("world") or {}).get("N16") or {}).get("world_sha256")
    if sha != STAGE0_WORLD_SHA256:
        raise CanaryIncomplete(f"canary receipt N16 world_sha256 {sha!r} != pinned {STAGE0_WORLD_SHA256}")
    per_pair = ((r.get("accuracy") or {}).get("N16") or {}).get("per_pair")
    if not per_pair or len(per_pair) != N_SCORED:
        raise CanaryIncomplete(f"canary receipt has no complete N16 per_pair scores ({path})")
    return {"source": f"canary_receipt:{path}", "pairs": sorted(int(k) for k, v in per_pair.items() if v),
            "canary_completed": bool(r.get("completed")), "canary_verdict": r.get("verdict"), "canary_repo": repo}


def check2_parity_report(li: torch.Tensor, ti: torch.Tensor, la: torch.Tensor, lm: torch.Tensor, lc: torch.Tensor,
                         S: int, tol: float) -> dict[str, Any]:
    """Check 2 numbers against the cache-free masked stock `lm` [S + steps, V]: cached injection `li` [steps + 1, V]
    with its own greedy tokens `ti`, cache-free injection `la` and hybrid-cache masked stock `lc` (both [S + steps, V]).
    max |logit diff| <= tol over ALL positions. decode_greedy_match: exact argmax on the answer-decode positions
    (S - 1 onward); all_positions_greedy_match additionally covers the prompt-internal suffix positions. The gate needs
    finite + tol + decode_greedy_match: under BF16 a near-tied prompt-internal argmax can flip within tolerance without
    changing a generated token, so the all-positions match is reported, not gated."""
    ref_dec, ref_all = lm[S - 1:].argmax(-1), lm.argmax(-1)
    d_dec, d_all, d_cache = (float((li - lm[S - 1:]).abs().max()), float((la - lm).abs().max()),
                             float((lc - lm).abs().max()))
    own = bool(torch.equal(ti, ref_dec))
    dec_inj = own and bool(torch.equal(la[S - 1:].argmax(-1), ref_dec))
    dec_cache = bool(torch.equal(lc[S - 1:].argmax(-1), ref_dec))
    all_inj = own and bool(torch.equal(la.argmax(-1), ref_all))
    all_cache = bool(torch.equal(lc.argmax(-1), ref_all))
    rep = {"tol": tol, "max_abs_logit_diff": max(d_dec, d_all, d_cache), "max_abs_logit_diff_cached_decode": d_dec,
           "max_abs_logit_diff_all_positions": d_all,
           "injection_vs_uncached_masked": {"max_abs_logit_diff": max(d_dec, d_all), "decode_greedy_match": dec_inj,
                                            "all_positions_greedy_match": all_inj},
           "cached_masked_vs_uncached_masked": {"positions": int(lm.shape[0]), "max_abs_logit_diff": d_cache,
                                                "decode_greedy_match": dec_cache,
                                                "all_positions_greedy_match": all_cache},
           "decode_greedy_match": dec_inj and dec_cache, "all_positions_greedy_match": all_inj and all_cache,
           "finite": bool(torch.isfinite(li).all() and torch.isfinite(la).all() and torch.isfinite(lm).all()
                          and torch.isfinite(lc).all())}
    rep["passed"] = bool(rep["finite"] and rep["max_abs_logit_diff"] <= tol and rep["decode_greedy_match"])
    return rep


def compute_canary_qualifying(c: Canary, w16: Mapping[str, Any], plan: Mapping[str, Mapping[str, Any]],
                              *, parity_tol: float) -> dict[str, Any]:
    """Qualifying N16 pairs by re-running the canary oracle (run_oracle) on the N16 shard only."""
    sub = new_receipt("stage0_qualifying", max_seconds=c.deadline.max_seconds, per_burst=PER_BURST,
                      max_new_tokens=c.max_new)
    run_oracle(c, {N_SCORED: w16}, plan, sub, lambda: None, parity_tol=parity_tol)
    acc = sub["accuracy"][f"N{N_SCORED}"]
    return {"source": "computed_run_oracle_N16", "pairs": sorted(int(k) for k, v in acc["per_pair"].items() if v),
            "canary_qualifying": acc["qualifying"], "cache_fork_passed": sub["cache_fork"]["passed"],
            "arms": acc["arms"]}


def score_stage0(probes: Sequence[Mapping[str, Any]], arm_recs: Mapping[str, Mapping[str, Any]],
                 qualifying: Sequence[int], floor: int = PASS_FLOOR) -> dict[str, Any]:
    """Per arm: pairs with BOTH held-out 2-hop templates hit (EM 1, no thought/truncation flag) as x/16 and within the
    pinned qualifying set as x/|Q|, plus 32-probe EM (raw answer_em) and hit counts. Gate: global_only >= floor/16."""
    qual = set(int(p) for p in qualifying)
    out: dict[str, Any] = {"n_qualifying": len(qual), "pass_floor": floor, "arms": {}}
    for arm, recs in arm_recs.items():
        by_pair: dict[int, list[bool]] = {}
        done = [(recs.get(q["id"]), q) for q in probes]
        for rec, q in done:
            by_pair.setdefault(q["pair"], []).append(positive_hit(rec, q["answer"]))
        pairs = sorted(p for p, hits in by_pair.items() if all(hits))
        scored = [(r, q) for r, q in done if r is not None]
        out["arms"][arm] = {"pairs_x16": len(pairs), "pairs_x_qualifying": len(qual & set(pairs)), "pairs": pairs,
                            "n_probes": len(scored), "probe_hits": sum(positive_hit(r, q["answer"]) for r, q in scored),
                            "probe_em": (sum(answer_em(r["text"], q["answer"]) for r, q in scored) / len(scored))
                            if scored else None,
                            "thought": sum(r["thought"] for r, _ in scored),
                            "truncated": sum(r["truncated"] for r, _ in scored)}
    g = out["arms"].get("global_only_injected")
    out["passed"] = bool(g is not None and g["n_probes"] == len(probes) and g["pairs_x16"] >= floor)
    return out


def run_stage0(model: Any, pr: ChatPrompter, w16: Mapping[str, Any], plan: Mapping[str, Mapping[str, Any]],
               receipt: dict[str, Any], save: Callable[[], None], *, rt: Any, deadline: Deadline, stop_ids: set[int],
               thought_ids: set[int], max_new_tokens: int, infer_backends: Sequence[str] | None, parity_tol: float,
               canary_parity_tol: float, canary_receipt: Path | None = None, pin_prefix_tokens: bool = False,
               per_burst: int = PER_BURST, steps: int = PARITY_DECODE_STEPS, expected_repo: str | None = None) -> None:
    """Stage 0 on the pinned N=16 world (shared by --smoke-tiny and CUDA): qualifying set, Check 1 (memory=None bit
    identity), Check 2 (masked-stock sliding-blocked [prefix + suffix] vs suffix-only global-KV injection: suffix logits
    + `steps` greedy decodes), Check 3 (2-hop recall: global_only_injected / masked_stock_sliding_blocked /
    wrong_bank_control). Receipt saved after every stage."""
    from atlas.benchmarks.eval_distilled_kv_compose import world_sha256 as _wsha
    from atlas.gated_reader import GatedLatentReader, LatentMemoryInput, extract_attached_prerope_kv

    sha = _wsha(w16)
    if sha != STAGE0_WORLD_SHA256:
        raise CanaryIncomplete(f"N16 world_sha256 {sha} != pinned {STAGE0_WORLD_SHA256}")
    probes = scored_probes(w16)
    prefix, prefix_b = plan[FULL_KEY]["prefix"], plan[BANK_B_KEY]["prefix"]
    if pin_prefix_tokens and len(prefix) != STAGE0_PREFIX_TOKENS:
        raise PrefixAlignmentError(f"N16 full-corpus prefix {len(prefix)} tokens != pinned {STAGE0_PREFIX_TOKENS}")
    for q in probes:  # wrong-bank control: identical suffix IDs, only the memory differs
        if plan[BANK_B_KEY]["prompts"][q["id"]]["suffix"] != plan[FULL_KEY]["prompts"][q["id"]]["suffix"]:
            raise PrefixAlignmentError(f"{q['id']}: B_corpus_only suffix IDs differ from the full-corpus suffix")
    kw = dict(rt=rt, deadline=deadline, stop_ids=stop_ids, thought_ids=thought_ids, max_new_tokens=max_new_tokens,
              infer_backends=infer_backends)
    stock = Canary(model, pr, **kw)
    receipt["qualifying"] = (load_canary_qualifying(canary_receipt, expected_repo) if canary_receipt is not None
                             else compute_canary_qualifying(stock, w16, plan, parity_tol=canary_parity_tol))
    save()

    p0 = plan[FULL_KEY]["prompts"][probes[0]["id"]]
    S = len(p0["suffix"])
    with torch.no_grad(), guarded_burst(rt, "check1_stock", deadline):
        deadline_admit(rt, "check1_stock_fwd", deadline)
        with _sdpa_ctx(stock.backends):
            base = model(input_ids=stock._ids(p0["ids"]), use_cache=False, logits_to_keep=S).logits.float()
    layers = global_layers(model)
    reader = GatedLatentReader(model, 1, attach_layers=layers, attachment_mode="joint", memory_rope_mode="negative",
                               fixed_joint_bias=0.0).eval()
    try:
        with torch.no_grad(), guarded_burst(rt, "check1_reader", deadline):
            deadline_admit(rt, "check1_reader_fwd", deadline)
            with _sdpa_ctx(stock.backends):
                got = reader(input_ids=stock._ids(p0["ids"]), use_cache=False, logits_to_keep=S,
                             memory=None).logits.float()
        d1 = float((got - base).abs().max())
        receipt["check1_memory_none"] = {"positions": S, "max_abs_logit_diff": d1, "passed": d1 == 0.0}
        receipt["config"].update({"attach_layers": list(layers), "kv_producers": list(reader.kv_producers),
                                  "kv_producer_for": {str(k): v for k, v in reader.kv_producer_for.items()},
                                  "memory_rope_mode": "negative", "fixed_joint_bias": 0.0,
                                  "prefix_len": len(prefix), "wrong_bank_prefix_len": len(prefix_b)})
        del base, got
        save()

        banks = {}
        for name, ids in (("full", prefix), ("wrong_bank_B_corpus_only", prefix_b)):
            with guarded_burst(rt, f"extract_{name}", deadline):
                deadline_admit(rt, f"extract_{name}_fwd", deadline)
                with _sdpa_ctx(stock.backends):
                    kv, M, sel = extract_attached_prerope_kv(reader, stock._ids(ids), keep_slots=None,
                                                             with_prefix_len=True)
                with torch.no_grad():
                    banks[name] = reader.prepare_memory(LatentMemoryInput(native_kv=kv, slot_positions=sel[0],
                                                                          prefix_len=M))
            del kv
        receipt["banks"] = {k: {"prefix_len": v.prefix_len, "producer_layers": sorted(v.native_kv),
                                "aliased_layers": sorted(v.kv)} for k, v in banks.items()}
        save()

        inj = ReaderCanary(model, reader, banks["full"], pr, **kw)
        masked = MaskedStockCanary(model, len(prefix), pr, **kw)
        masked_prefix = stock.prefill(prefix, "prefill_masked_stock")  # stock: the block never touches rows < P
        n_all = S + steps  # every suffix position + every decode step
        with torch.no_grad(), guarded_burst(rt, "check2_parity", deadline):
            # (a) suffix prefill + `steps` single-token decodes through DynamicCache(config=text_config)
            li, ti = inj.teacher_forced(p0["suffix"], inj.new_cache(), steps, "check2_inj")
            tail = list(p0["suffix"]) + ti[:steps].tolist()
            x = stock._ids(list(prefix) + tail)
            deadline_admit(rt, "check2_masked_fwd", deadline)
            lm = masked.full_logits(x, n_all)[0].float()  # uncached masked stock: every suffix + decode position
            with _sdpa_ctx(stock.backends):
                # cache-free injected forward over the same suffix + decode tokens (all positions)
                deadline_admit(rt, "check2_inj_all_fwd", deadline)
                la = reader(input_ids=stock._ids(tail), use_cache=False, logits_to_keep=n_all,
                            memory=banks["full"]).logits[0].float()
                deadline_admit(rt, "check2_unmasked_fwd", deadline)
                lu = model(input_ids=x, use_cache=False, logits_to_keep=n_all).logits[0].float()
                deadline_admit(rt, "check2_no_memory_fwd", deadline)
                ln = model(input_ids=stock._ids(tail), use_cache=False, logits_to_keep=n_all).logits[0].float()
            # (b) cached hybrid-cache masked stock (the Check 3 arm) on the SAME tokens: suffix then forced decodes
            fork = fork_cache(masked_prefix)
            deadline_admit(rt, "check2_cached_suffix_fwd", deadline)
            lc = [masked.cached_logits(stock._ids(p0["suffix"]), fork, S)[0].float()]
            for s_ in range(steps):
                deadline_admit(rt, f"check2_cached_dec{s_}", deadline)
                lc.append(masked.fwd(ti[s_].view(1, 1), fork).float())
            lc = torch.cat(lc, 0)
            del fork
        receipt["check2_masked_parity"] = {
            "probe": probes[0]["id"], "prefix_len": len(prefix), "suffix_len": S, "decode_steps": steps,
            "compared": {"cached_decode": "last suffix position + every decode step (DynamicCache(config))",
                         "all_positions": f"all {S} suffix positions + {steps} decode steps (cache-free)",
                         "cached_masked_vs_uncached_masked": f"all {S} suffix positions + {steps} forced decode steps "
                                                             "(hybrid-cache masked stock vs cache-free masked stock)"},
            "sliding_window": int(stock.text_config.sliding_window),
            **check2_parity_report(li, ti, la, lm, lc, S, parity_tol),
            "controls": {"unmasked_stock_max_abs_diff": float((lu - lm).abs().max()),
                         "suffix_only_no_memory_max_abs_diff": float((ln - lm).abs().max())}}
        del li, la, lm, lu, ln, lc
        save()

        recs: dict[str, dict[str, Any]] = {a: {} for a in STAGE0_ARMS}
        receipt["check3_recall"] = {"arms": recs, "summary": None}
        runners = {"global_only_injected": inj, "masked_stock_sliding_blocked": masked,
                   "wrong_bank_control": ReaderCanary(model, reader, banks["wrong_bank_B_corpus_only"], pr, **kw)}
        for arm, c in runners.items():
            for chunk in _batches(probes, per_burst):
                with guarded_burst(rt, f"{arm}_{chunk[0]['id']}", deadline):
                    for q in chunk:
                        deadline.check(f"{arm}_{q['id']}")
                        cache = fork_cache(masked_prefix) if c is masked else c.new_cache()
                        rec = c.generate(plan[FULL_KEY]["prompts"][q["id"]]["suffix"], cache, f"{arm}_{q['id']}")
                        recs[arm][q["id"]] = {"pair": q["pair"], "template": q["phrasing"], "gold": q["answer"], **rec}
            save()
        summ = score_stage0(probes, recs, receipt["qualifying"]["pairs"])
        g = recs["global_only_injected"]
        summ["token_agreement"] = {"n_probes": len(probes), **{
            f"global_only_vs_{a}": sum(q["id"] in g and q["id"] in recs[a] and g[q["id"]]["tokens"] == recs[a][q["id"]]["tokens"]
                                       for q in probes) for a in ("masked_stock_sliding_blocked", "wrong_bank_control")}}
        receipt["check3_recall"]["summary"] = summ
        save()
        del masked_prefix
    finally:
        reader.remove_hooks()


def decide_stage0_verdict(receipt: Mapping[str, Any]) -> str:
    if not receipt.get("completed"):
        return "INCOMPLETE"
    c1, c2 = receipt.get("check1_memory_none") or {}, receipt.get("check2_masked_parity") or {}
    if not (c1.get("passed") and c2.get("passed")):
        return "FAIL_PARITY"
    return "PASS" if ((receipt.get("check3_recall") or {}).get("summary") or {}).get("passed") else "FAIL_RECALL_GATE"


def new_stage0_receipt(mode: str, *, max_seconds: float, per_burst: int, max_new_tokens: int) -> dict[str, Any]:
    r = new_receipt(mode, max_seconds=max_seconds, per_burst=per_burst, max_new_tokens=max_new_tokens)
    for k in ("cache_fork", "arms", "accuracy"):
        del r[k]
    r["schema"] = STAGE0_SCHEMA
    r["config"].update({"shards": [N_SCORED], "arms": list(STAGE0_ARMS), "world_sha256": STAGE0_WORLD_SHA256,
                        "pinned_prefix_tokens": STAGE0_PREFIX_TOKENS, "enable_thinking": False,
                        "pass_gate": f">= {PASS_FLOOR}/16 pairs (both held-out 2-hop templates) in global_only_injected"})
    r["config"]["pinned_sdpa_backend"] = None  # CPU smoke: default dispatch; CUDA: STAGE0_SDPA_BACKEND
    r.update({"qualifying": None, "check1_memory_none": None, "banks": None, "check2_masked_parity": None,
              "check3_recall": None})
    return r


def stage0_sdpa_backends(preflight: Mapping[str, Any] | None) -> list[str]:
    """Gemma-4 CUDA Stage 0 inference backends: exactly [EFFICIENT_ATTENTION], which must have passed the preflight."""
    if STAGE0_SDPA_BACKEND not in ((preflight or {}).get("passing_backends") or []):
        raise SdpaPreflightError(f"{STAGE0_SDPA_BACKEND} did not pass the SDPA preflight (Stage 0 pins it alone)")
    return [STAGE0_SDPA_BACKEND]


def run_stage0_smoke_tiny(out: Path | None = None, *, max_seconds: float = MAX_SECONDS, max_new_tokens: int = 6,
                          deadline: Deadline | None = None, canary_receipt: Path | None = None) -> dict[str, Any]:
    """CPU-only Stage 0 (never touches CUDA) in FP32 on tiny_gemma4_stage0 (PLE, partial RoPE, hybrid sliding/global
    layers, KV sharing): every Stage 0 check on the pinned N=16 world with the smoke tokenizer."""
    deadline = deadline or Deadline(max_seconds)
    receipt = new_stage0_receipt("stage0_smoke_tiny", max_seconds=deadline.max_seconds, per_burst=PER_BURST,
                                 max_new_tokens=max_new_tokens)
    save = (lambda: _atomic_write_text(out, json.dumps(receipt, indent=2))) if out is not None else (lambda: None)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
    save()
    rt = _Runtime("cpu")

    def body() -> None:
        tok = SmokeTokenizer(4096)
        pr = ChatPrompter(tok, allow_fallback=True)
        w16 = pinned_shards()[N_SCORED]
        plan = plan_prompts(pr, {N_SCORED: w16})
        receipt["world"] = _world_summary({N_SCORED: w16}, plan)
        receipt["prefix_alignment"] = {"checked_prompts": sum(len(v["prompts"]) for v in plan.values()), "ok": True}
        model = tiny_gemma4_stage0()
        attn_impl = register_sdpa_repeat_kv()  # same registered interface + mask hook as the CUDA run
        model.set_attn_implementation(attn_impl)
        receipt["model"] = {"name": "tiny_gemma4_stage0_smoke", "dtype": "float32", "attn_implementation": attn_impl,
                            "n_params": sum(p.numel() for p in model.parameters())}
        save()
        run_stage0(model, pr, w16, plan, receipt, save, rt=rt, deadline=deadline,
                   stop_ids=set(STOP_IDS) | {tok.eos_token_id}, thought_ids=set(), max_new_tokens=max_new_tokens,
                   infer_backends=None, parity_tol=STAGE0_PARITY_TOL["float32"], canary_parity_tol=PARITY_TOL["float32"],
                   canary_receipt=canary_receipt)

    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, SMOKE_THREADS))
    try:
        return execute(receipt, save, rt, deadline, body)
    finally:
        torch.set_num_threads(threads)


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


def pacing_telemetry(rt: Any) -> dict[str, Any]:
    """Cooldown accounting kept on the runtime by _cool_wait / _admission_wait (waits are never active time)."""
    th, pw = int(getattr(rt, "thermal_cooldown_pauses", 0)), int(getattr(rt, "power_cooldown_pauses", 0))
    return {"thermal_wait_s": float(getattr(rt, "thermal_wait_s", 0.0)), "thermal_cooldown_pauses": th,
            "power_cooldown_pauses": pw, "latch_cooldown_pauses": int(getattr(rt, "latch_cooldown_pauses", 0))}


def _finish(receipt: dict[str, Any], rt: Any, deadline: Deadline, save: Callable[[], None]) -> None:
    tel = rt.telemetry() if rt is not None else {}
    pace = pacing_telemetry(rt)
    active, idle = tel.get("active_s"), tel.get("idle_s")
    busy = (active or 0.0) + (idle or 0.0) + pace["thermal_wait_s"]
    receipt["telemetry"] = {**tel, **pace, "wall_time_s": deadline.elapsed(), "active_time_s": active,
                            "duty_cycle": (active / busy) if active is not None and busy > 0 else tel.get("duty"),
                            "peak_vram_mb": tel.get("peak_vram_allocated_mb")}
    receipt["verdict"] = (decide_stage0_verdict(receipt) if receipt.get("schema") == STAGE0_SCHEMA
                          else decide_verdict(receipt["completed"], receipt["accuracy"]))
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


TINY_STAGE0_LAYERS = ("sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "full_attention",
                      "sliding_attention", "full_attention", "sliding_attention", "full_attention")


def tiny_gemma4_config(*, layer_types: Sequence[str] | None = None, num_kv_shared_layers: int = 2,
                       attention_k_eq_v: bool = False, num_global_key_value_heads: int | None = None,
                       sliding_window: int = 16) -> Any:
    """Tiny Gemma-4-style text config: sliding + full layers (global head_dim 2x, proportional partial RoPE 0.25 by
    default), KV-shared tail layers and per-layer inputs (PLE)."""
    from transformers.models.gemma4 import Gemma4TextConfig

    s, f = "sliding_attention", "full_attention"
    lt = list(layer_types) if layer_types is not None else [s, s, f, s, s, f]
    return Gemma4TextConfig(vocab_size=4096, hidden_size=64, intermediate_size=128, num_hidden_layers=len(lt),
                            num_attention_heads=4, num_key_value_heads=1, head_dim=16, global_head_dim=32,
                            sliding_window=sliding_window, layer_types=lt, num_kv_shared_layers=num_kv_shared_layers,
                            attention_k_eq_v=attention_k_eq_v, num_global_key_value_heads=num_global_key_value_heads,
                            hidden_size_per_layer_input=8, vocab_size_per_layer_input=4096,
                            max_position_embeddings=8192, final_logit_softcapping=30.0)


def tiny_gemma4(seed: int = 0, **cfg_kw: Any) -> Any:
    """Tiny random Gemma4ForCausalLM (see tiny_gemma4_config; defaults: 6 layers, globals [2, 5], 2 KV-shared), so
    the hybrid DynamicCache path matches the real model's structure."""
    from transformers.models.gemma4 import Gemma4ForCausalLM

    torch.manual_seed(seed)
    return Gemma4ForCausalLM(tiny_gemma4_config(**cfg_kw)).eval()


def tiny_gemma4_stage0(seed: int = 0, **cfg_kw: Any) -> Any:
    """Stage 0 smoke donor: globals [1, 4, 6, 8] with 4 KV-shared tail layers -> producers [1, 4] (only 4 stores
    full-length KV, like E2B's 4/9 vs 14) and consumers [6, 8] -> 4; sliding producers / consumers too."""
    return tiny_gemma4(seed, layer_types=TINY_STAGE0_LAYERS, num_kv_shared_layers=4, **cfg_kw)


def global_layers(model: Any) -> tuple[int, ...]:
    from atlas.gated_reader import _decoder_layers
    return tuple(i for i, l in enumerate(_decoder_layers(model)) if l.self_attn.layer_type == "full_attention")


@contextlib.contextmanager
def sliding_suffix_blocked(model: Any, prefix_len: int, *, past_seen: int | None = None) -> Iterator[None]:
    """Masked stock: every SLIDING-window layer (producers and KV-shared consumers) loses ONLY its suffix-to-prefix edges
    (query abs position >= prefix_len, key abs position < prefix_len). Prefix-to-prefix and suffix-to-suffix sliding
    attention and every global (full_attention) layer stay exactly stock. The donor's own 4D bool / float mask is kept
    and narrowed; a None mask (unmasked sdpa) becomes the explicit causal sliding mask.

    past_seen=None: cache-free forward over [prefix + suffix] (a cache is rejected). past_seen=int: a cached forward on
    a DynamicCache that already holds `past_seen` tokens (read with cache.get_seq_length() BEFORE the call: KV-shared
    consumers have no cache layer and the producers' cumulative_length advances mid-forward). DynamicSlidingWindowLayer
    (transformers 5.12.1) attends over cat(cached last min(past_seen, sw - 1) keys, T_q new keys), so key column `col`
    sits at absolute position max(0, past_seen - (sw - 1)) + col == total_k_len - k_window_len + col; a supplied mask
    must be exactly [T_q, min(past_seen, sw - 1) + T_q] wide (fail closed otherwise)."""
    from atlas.gated_reader import _decoder_layers

    P = int(prefix_len)
    seen = None if past_seen is None else int(past_seen)
    memo: dict[str, Any] = {}

    def pre(mod: torch.nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        if seen is None and kwargs.get("past_key_values") is not None:
            raise RuntimeError("sliding_suffix_blocked is cache-free only without past_seen (pass use_cache=False)")
        hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        T, dev, sw = hs.shape[1], hs.device, int(mod.sliding_window)
        past = 0 if seen is None else seen
        K = T if seen is None else min(past, sw - 1) + T
        m = kwargs.get("attention_mask")
        hit = memo.get("key")
        if hit is not None and hit[0] is m and hit[1:] == (T, K, sw, dev):  # one mask object shared by all sliding layers
            return args, {**kwargs, "attention_mask": memo["new"]}
        q_abs = past + torch.arange(T, device=dev)[:, None]
        k_abs = (past + T - K) + torch.arange(K, device=dev)[None, :]
        block = (q_abs >= P) & (k_abs < P)
        if m is None:
            new = ((k_abs <= q_abs) & (k_abs > q_abs - sw) & ~block).view(1, 1, T, K)
        else:
            if tuple(m.shape[-2:]) != (T, K):
                raise RuntimeError(f"sliding mask {tuple(m.shape)} does not cover T_q={T} x K={K} "
                                   f"(past_seen={seen}, sliding_window={sw})")
            new = (m & ~block) if m.dtype == torch.bool else m.masked_fill(block, torch.finfo(m.dtype).min)
        memo["key"], memo["new"] = (m, T, K, sw, dev), new
        return args, {**kwargs, "attention_mask": new}

    handles = [l.self_attn.register_forward_pre_hook(pre, with_kwargs=True) for l in _decoder_layers(model)
               if l.self_attn.layer_type == "sliding_attention"]
    try:
        yield
    finally:
        for h in handles:
            h.remove()
        memo.clear()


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


def resolve_variant(args: argparse.Namespace) -> dict[str, Any]:
    """--model-variant -> active repo, model dir (--model-dir, else the cached snapshot) and the E2B / E4B config dirs
    for the SDPA preflight: the inactive variant's dir comes from --e4b-config-dir (E2B) / --e2b-config-dir (E4B), else
    its cached snapshot. E2B reproduces the pre-variant behavior exactly."""
    variant = getattr(args, "model_variant", "E2B")
    repo = VARIANT_REPOS[variant]
    model_dir = args.model_dir or _discover(repo)
    if variant == "E2B":
        other = ("E4B", getattr(args, "e4b_config_dir", None) or _discover(E4B_REPO))
    else:
        other = ("E2B", getattr(args, "e2b_config_dir", None) or _discover(MODEL_REPO))
    dirs = {variant: Path(model_dir) if model_dir is not None else None, other[0]: other[1]}
    return {"variant": variant, "repo": repo, "model_dir": model_dir,
            "config_dirs": {k: dirs[k] for k in EXPECTED_ATTN}}


def run_cuda(args: argparse.Namespace, deadline: Deadline) -> dict[str, Any]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoTokenizer, Gemma4ForConditionalGeneration

    from atlas.gpu_guard import query_gpu_telemetry

    v = resolve_variant(args)
    variant, active_repo, model_dir = v["variant"], v["repo"], v["model_dir"]
    if model_dir is None:
        raise SystemExit(f"--model-dir is required (no cached gemma-4-{variant}-it snapshot)")
    stage0 = bool(getattr(args, "stage0_global_gate", False))
    canary_receipt = getattr(args, "canary_receipt", None)
    out = args.out or (DEFAULT_STAGE0_OUT if stage0 else DEFAULT_OUT)
    if args.out is None and variant != "E2B":  # never overwrite the default E2B receipt
        out = out.with_name(f"{out.stem}_{variant.lower()}{out.suffix}")
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt = (new_stage0_receipt if stage0 else new_receipt)(
        "stage0_cuda" if stage0 else "cuda", max_seconds=args.max_seconds, per_burst=args.per_burst,
        max_new_tokens=args.max_new_tokens)
    save = lambda: _atomic_write_text(out, json.dumps(receipt, indent=2))
    save()
    receipt["model"] = {"variant": variant, "repo": active_repo, "dir": str(model_dir)}
    if stage0 and canary_receipt is not None:
        try:  # fail closed before the lease: a canary from another variant never qualifies pairs
            load_canary_qualifying(canary_receipt, active_repo)
        except CanaryIncomplete as exc:
            receipt["incomplete_reason"] = f"{type(exc).__name__}: {str(exc)[:600]}"
            _finish(receipt, None, deadline, save)
            return receipt
    weight_bytes = sum(p.stat().st_size for p in Path(model_dir).glob("*.safetensors"))
    # Account for weights + hybrid cache + one-shot 3.5k-tok workspace (~4.5 GiB headroom)
    req_vram_mb = max(MIN_FREE_VRAM_MB, (weight_bytes / 2 ** 20) + 4608.0)
    receipt["model"].update({"identity": model_identity(model_dir), "weight_file_bytes": weight_bytes,
                             "dtype": "bfloat16", "cpu_ple_offload": False})
    task = f"Gemma-4 {variant} Stage 0 global gate" if stage0 else f"Gemma-4 {variant} pre-port canary"
    receipt["model"]["lease_task"] = task
    with gpu_session(task) as admit:
        model = None
        holder = {"rt": None}

        def body() -> None:
            nonlocal model
            if not torch.cuda.is_available():
                raise AdmissionError("--device cuda requested but CUDA is unavailable")
            ram_used = check_host_ram_ceiling(_check_host_ram(), "admission")  # gpu_session has no RAM knob
            idx = admit(ADMIT_PARAM_CAP)  # lease refresh (10 GB class) + AC + <= 70 C + class floor
            t = query_gpu_telemetry(gpu_index=idx)
            _validate_power(t, "admission")
            free_mb = float(t.vram_total_mib - t.vram_used_mib)
            receipt["admission"] = {"gpu_index": idx, "free_vram_mb": free_mb, "min_free_vram_mb": req_vram_mb,
                                    "temp_c": t.temp_c, "max_start_temp_c": GPU_MAX_START_TEMP_C,
                                    "power_w": t.power_w, "ac_online": t.ac_online, "lease_vram_gb_published": 10.0,
                                    "host_ram_used_gib_at_admit": ram_used, "max_host_ram_gib": MAX_HOST_RAM_GIB,
                                    "max_host_ram_gb_si": 50.0,
                                    "note": "byte-based admission (weights + 4.5 GiB cache/workspace margin)"}
            save()
            if free_mb < req_vram_mb:
                raise AdmissionError(f"free VRAM {free_mb:.0f} MB < {req_vram_mb:.0f} MB")
            rt_ = _Runtime("cuda", idx)
            rt_.guard.soft_temp_c, rt_.guard.resume_temp_c, rt_.guard.max_temp_c = 72.0, 68.0, 76.0
            holder["rt"] = rt_
            configs = resolve_attn_configs(v["config_dirs"], require_local=True)
            receipt["sdpa_preflight"] = run_sdpa_preflight(configs, device="cuda", dtype=torch.bfloat16,
                                                           backends=CUDA_SDPA_BACKENDS, rt=rt_, deadline=deadline)
            save()
            if not receipt["sdpa_preflight"]["passed"]:
                raise SdpaPreflightError("no fused backend passed forward+backward on all shapes for E2B and E4B")
            if stage0:
                stage0_sdpa_backends(receipt["sdpa_preflight"])  # fail closed before the model load
            tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            pr = ChatPrompter(tok)
            thought = {int(tok.convert_tokens_to_ids(s)) for s in THOUGHT_TOKENS}
            if tok.unk_token_id in thought:
                raise PrefixAlignmentError(f"thought-channel tokens missing from the vocabulary: {THOUGHT_TOKENS}")
            worlds = pinned_shards()
            if stage0:
                worlds = {N_SCORED: worlds[N_SCORED]}
            plan = plan_prompts(pr, worlds)
            receipt["world"] = _world_summary(worlds, plan)
            receipt["prefix_alignment"] = {"checked_prompts": sum(len(v["prompts"]) for v in plan.values()), "ok": True,
                                           "bos_id": pr.bos_id, "thought_ids": sorted(thought)}
            save()
            deadline.check("before_load")
            used, est = check_load_headroom(model_dir, "cuda", torch.bfloat16, max_used_gb=MAX_HOST_RAM_GIB)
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
            model = admitted_model_to(model, rt_, deadline)
            stop = set(STOP_IDS) | {int(tok.eos_token_id)}
            receipt["config"]["stop_ids"] = sorted(stop)
            if stage0:
                receipt["config"]["pinned_sdpa_backend"] = STAGE0_SDPA_BACKEND
                run_stage0(model, pr, worlds[N_SCORED], plan, receipt, save, rt=rt_, deadline=deadline, stop_ids=stop,
                           thought_ids=thought, max_new_tokens=args.max_new_tokens,
                           infer_backends=stage0_sdpa_backends(receipt["sdpa_preflight"]),
                           parity_tol=STAGE0_PARITY_TOL["bfloat16"], canary_parity_tol=PARITY_TOL["bfloat16"],
                           canary_receipt=canary_receipt, pin_prefix_tokens=True, per_burst=args.per_burst,
                           expected_repo=active_repo)
                return
            c = Canary(model, pr, rt=rt_, deadline=deadline, stop_ids=stop, thought_ids=thought,
                       max_new_tokens=args.max_new_tokens,
                       infer_backends=list(receipt["sdpa_preflight"]["passing_backends"]))
            run_oracle(c, worlds, plan, receipt, save, per_burst=args.per_burst, parity_tol=PARITY_TOL["bfloat16"])

        class _RtProxy:  # telemetry + pacing counters from the runtime once it exists
            def telemetry(self) -> dict[str, Any]:
                return holder["rt"].telemetry() if holder["rt"] is not None else {}

            def __getattr__(self, name: str) -> Any:
                if holder["rt"] is None:
                    raise AttributeError(name)
                return getattr(holder["rt"], name)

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
    ap.add_argument("--model-variant", choices=tuple(VARIANT_REPOS), default="E2B",
                    help="donor variant run on CUDA (default E2B); the other variant is read for its config only")
    ap.add_argument("--model-dir", type=Path, default=None,
                    help="local gemma-4-<variant>-it snapshot (default: the cached snapshot of --model-variant)")
    ap.add_argument("--e4b-config-dir", type=Path, default=None,
                    help="E2B runs: local gemma-4-E4B-it snapshot (config only)")
    ap.add_argument("--e2b-config-dir", type=Path, default=None,
                    help="E4B runs: local gemma-4-E2B-it snapshot (config only)")
    ap.add_argument("--out", type=Path, default=None, help="atomic JSON receipt")
    ap.add_argument("--max-seconds", type=float, default=MAX_SECONDS,
                    help="wall deadline from launch (Stage 0 without --canary-receipt recomputes N16: e.g. 900)")
    ap.add_argument("--per-burst", type=int, default=PER_BURST)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--stage0-global-gate", action="store_true",
                    help="Stage 0: memory=None identity, masked-stock sliding-blocked parity, global-only N=16 recall gate")
    ap.add_argument("--canary-receipt", type=Path, default=None,
                    help="Stage 0: canary receipt holding the qualifying N16 pairs (else recomputed on N16)")
    args = ap.parse_args(argv)
    own_flag = "e2b_config_dir" if args.model_variant == "E2B" else "e4b_config_dir"
    if getattr(args, own_flag) is not None:  # the active variant's dir is --model-dir, never a config-only flag
        raise SystemExit(f"--{own_flag.replace('_', '-')} names the active variant: pass --model-dir with "
                         f"--model-variant {args.model_variant}")
    if args.per_burst < 1 or args.max_new_tokens < 1 or args.max_seconds <= 0:
        raise SystemExit("--per-burst, --max-new-tokens and --max-seconds must be positive")
    deadline = Deadline(args.max_seconds)
    deadline.t0 = deadline_t0  # the wall clock starts at launch
    if args.stage0_global_gate:
        if args.smoke_tiny:
            r = run_stage0_smoke_tiny(args.out, deadline=deadline, canary_receipt=args.canary_receipt)
            # A random tiny donor cannot pass the recall floor: smoke gates on completion + Checks 1 and 2 only.
            ok = bool(r["completed"] and (r["check1_memory_none"] or {}).get("passed")
                      and (r["check2_masked_parity"] or {}).get("passed"))
        elif args.device == "cuda":
            r = run_cuda(args, deadline)
            ok = bool(r["completed"] and r["verdict"] == "PASS")  # FAIL_* / INCOMPLETE exit non-zero
        else:
            raise SystemExit("pass --smoke-tiny or --device cuda")
        summ = (r["check3_recall"] or {}).get("summary") or {}
        print(json.dumps({"completed": r["completed"], "incomplete_reason": r["incomplete_reason"],
                          "verdict": r["verdict"],
                          "check1_max_abs_logit_diff": (r["check1_memory_none"] or {}).get("max_abs_logit_diff"),
                          "model_variant": (r.get("model") or {}).get("variant"),  # None on --smoke-tiny
                          "check2": {k: (r["check2_masked_parity"] or {}).get(k)
                                     for k in ("max_abs_logit_diff", "decode_greedy_match",
                                               "all_positions_greedy_match", "tol", "passed")},
                          "qualifying_source": (r["qualifying"] or {}).get("source"),
                          "recall": {a: {k: v[k] for k in ("pairs_x16", "pairs_x_qualifying", "probe_em")}
                                     for a, v in (summ.get("arms") or {}).items()},
                          "n_qualifying": summ.get("n_qualifying"),
                          "wall_time_s": round(r["telemetry"]["wall_time_s"], 1), "out": str(args.out or "")}, indent=2))
        return 0 if ok else 1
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
