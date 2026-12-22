"""SOL-Hardened Compact Latent KV Reader Bakeoff (Qwen3-0.6B / Qwen3-1.7B).

Uses `atlas.gpu_guard.GpuThermalGuard` (fail-closed <=76C + AC check + burst deadline +
per-unit/per-case checkpoints + joules/VRAM telemetry) and `atlas.kv_reader.NativeKvReader`
(encode 19 unique texts ONCE into real packed INT8 + FP16 scales, single shared
bank+question prefill, chunked device-resident decode, mandatory cached-vs-full-prefill
+ 1-token-decode parity launch gate).

Granite Mamba-2 and naive RWKV fallbacks are explicitly excluded.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Sequence

import numpy as np

if not __package__:  # direct `python atlas/benchmarks/<file>.py`: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.benchmarks._output_guard import fresh_untracked_output_path, write_text_exclusive
from atlas.benchmarks.wsp_kv_graft_ladder import (
    DISTRACTOR,
    MULTI_UNIT_COMPOSITION,
    SINGLE_UNIT_SWAPS,
)
from atlas.gpu_guard import GpuThermalGuard, cuda_admission
from atlas.kv_reader import NativeKvReader, PackedUnitKV

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
HF_HUB = Path.home() / ".cache/huggingface/hub"

MODEL_SNAPSHOTS = {
    "qwen3_0.6b": HF_HUB / "models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca",
    "qwen3_1.7b": HF_HUB / "models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
}


def run_compact_model(
    model_name: str,
    *,
    generate: bool = True,
    max_new_tokens: int = 14,
    max_temp_c: float = 80.0,
    max_burst_s: float = 150.0,
    arm_cooldown_s: float = 4.0,
    selected_arms: Sequence[str] | None = None,
) -> dict[str, Any]:
    if model_name not in MODEL_SNAPSHOTS:
        raise ValueError(f"Unsupported model {model_name!r}; allowed: {sorted(MODEL_SNAPSHOTS)}")
    snap = MODEL_SNAPSHOTS[model_name]
    if not snap.exists():
        raise FileNotFoundError(f"Local snapshot missing: {snap}")

    device_str = "cuda:0"
    t0 = time.perf_counter()
    reader: NativeKvReader | None = None
    unit_bank: dict[str, PackedUnitKV] = {}
    failed_exc: BaseException | None = None
    with contextlib.ExitStack() as stack:  # exclusive GPU lease, held through teardown (released last)
        guard = GpuThermalGuard(
            gpu_index=stack.enter_context(cuda_admission(device_str)),
            max_temp_c=min(float(max_temp_c), 76.0),
            soft_temp_c=70.0,
            resume_temp_c=65.0,
            max_burst_seconds=max_burst_s,
            require_ac=True,
        )
        admission = stack.pop_all()

    try:
        guard.admit()
        reader = NativeKvReader(snap, device=device_str)
        t_load = time.perf_counter() - t0
        guard.checkpoint("after_load")

        # 1. Encode ALL 19 unique texts ONCE into immutable PackedUnitKV bank!
        t_enc0 = time.perf_counter()
        unique_texts: list[str] = [DISTRACTOR]
        for p in SINGLE_UNIT_SWAPS:
            unique_texts.extend([p["text_a"], p["text_b"]])
        for p in MULTI_UNIT_COMPOSITION:
            unique_texts.extend([p["unit0"], p["unit1_a"], p["unit1_b"]])
        dedup_texts = list(dict.fromkeys(unique_texts))
        if len(dedup_texts) != 19:
            raise RuntimeError(f"Expected 19 unique benchmark texts, got {len(dedup_texts)}")
        for idx_u, txt in enumerate(dedup_texts):
            if idx_u % 5 == 0:
                guard.checkpoint(f"encode_u{idx_u}")
            unit_bank[txt] = reader.encode_unit(txt, keep_bf16=True)
        t_encode = time.perf_counter() - t_enc0
        guard.checkpoint("after_encode_19_units")

        # 2. Mandatory Launch-Gate Parity Check (reusing already-encoded probe unit!)
        probe = SINGLE_UNIT_SWAPS[0]
        parity = reader.verify_cache_parity(
            probe["text_a"],
            probe["query"],
            sample_unit=unit_bank[probe["text_a"]],
            sample_answer=probe["ans_a"],
        )
        parity_ok = (
            parity["exact_token_ids_match"]
            and parity["ans_prefix_ok"]
            and parity["cache_advance_ok"]
            and parity["all_finite"]
            and parity["bf16_top1_exact_match"]
            and parity["int8_top1_exact_match"]
            and parity["decode1_top1_exact_match"]
            and parity["bf16_max_abs_logit_diff"] <= 0.75
            and parity["decode1_max_abs_logit_diff"] <= 0.75
            and parity["int8_max_abs_logit_diff"] <= 1.50
        )
        if not parity_ok:
            raise RuntimeError(f"Cache parity launch gate FAILED: {parity}")
        guard.checkpoint("after_parity_gate")

        def eval_arm(
            mode: str,
            *,
            max_slots: int | None = None,
            use_packed_int8: bool = True,
        ) -> dict[str, Any]:
            assert reader is not None
            t_arm = time.perf_counter()
            s_flips, s_pos, s_shifts = 0, 0, []
            s_details: dict[str, Any] = {}
            packed_bytes_list: list[int] = []

            for p in SINGLE_UNIT_SWAPS:
                guard.pace(soft_temp_c=74.0, sleep_s=1.0, duty_sleep_s=0.12)
                guard.checkpoint(f"single_{mode}_{p['id']}")
                if mode == "no_memory":
                    ra = reader.score_and_generate(None, p["query"], p["ans_a"], p["ans_b"], generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)
                    rb = ra
                elif mode == "sink_only":
                    bank_s = reader.compose_bank([])
                    ra = reader.score_and_generate(bank_s, p["query"], p["ans_a"], p["ans_b"], generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)
                    rb = ra
                elif mode == "raw_oracle":
                    ra = reader.score_and_generate(None, p["query"], p["ans_a"], p["ans_b"], raw_context=f"- {p['text_a']}", generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)
                    rb = reader.score_and_generate(None, p["query"], p["ans_a"], p["ans_b"], raw_context=f"- {p['text_b']}", generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)
                else:
                    ua, ub = unit_bank[p["text_a"]], unit_bank[p["text_b"]]
                    packed_bytes_list.extend([ua.packed_bytes_for_slots(max_slots), ub.packed_bytes_for_slots(max_slots)])
                    ba = reader.compose_bank([ua], max_slots_per_unit=max_slots, use_packed_int8=use_packed_int8)
                    bb = reader.compose_bank([ub], max_slots_per_unit=max_slots, use_packed_int8=use_packed_int8)
                    ra = reader.score_and_generate(ba, p["query"], p["ans_a"], p["ans_b"], generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)
                    rb = reader.score_and_generate(bb, p["query"], p["ans_a"], p["ans_b"], generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)

                ma, mb = ra["margin"], rb["margin"]
                fl = (ma > 0.0) and (mb < 0.0)
                s_flips += int(fl)
                s_pos += int((ma - mb) > 0.0)
                s_shifts.append(ma - mb)
                s_details[p["id"]] = {
                    "m_A": ma,
                    "m_B": mb,
                    "shift": ma - mb,
                    "flip": fl,
                    "tok_lens": [ra["tok_len_a"], ra["tok_len_b"]],
                    "gen_A": ra["gen"],
                    "gen_B": rb["gen"],
                }

            m_flips = 0
            m_order_flips = 0
            m_details: dict[str, Any] = {}
            for p in MULTI_UNIT_COMPOSITION:
                guard.pace(soft_temp_c=74.0, sleep_s=1.0, duty_sleep_s=0.18)
                guard.checkpoint(f"multi_{mode}_{p['id']}")
                matched_slots: int | None = None
                if mode == "no_memory":
                    ra = reader.score_and_generate(None, p["query"], p["ans_a"], p["ans_b"], generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)
                    rb = ra_rev = rb_rev = rw_omit = rw_dist = ra
                elif mode == "sink_only":
                    bank_s = reader.compose_bank([])
                    ra = reader.score_and_generate(bank_s, p["query"], p["ans_a"], p["ans_b"], generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)
                    rb = ra_rev = rb_rev = rw_omit = rw_dist = ra
                elif mode == "raw_oracle":
                    ra = reader.score_and_generate(None, p["query"], p["ans_a"], p["ans_b"], raw_context=f"- {p['unit0']}\n- {p['unit1_a']}", generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)
                    rb = reader.score_and_generate(None, p["query"], p["ans_a"], p["ans_b"], raw_context=f"- {p['unit0']}\n- {p['unit1_b']}", generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)
                    ra_rev = reader.score_and_generate(None, p["query"], p["ans_a"], p["ans_b"], raw_context=f"- {p['unit1_a']}\n- {p['unit0']}", generate=False)
                    rb_rev = reader.score_and_generate(None, p["query"], p["ans_a"], p["ans_b"], raw_context=f"- {p['unit1_b']}\n- {p['unit0']}", generate=False)
                    rw_omit = reader.score_and_generate(None, p["query"], p["ans_a"], p["ans_b"], raw_context=f"- {p['unit0']}", generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)
                    rw_dist = reader.score_and_generate(None, p["query"], p["ans_a"], p["ans_b"], raw_context=f"- {p['unit0']}\n- {DISTRACTOR}", generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)
                else:
                    u0 = unit_bank[p["unit0"]]
                    u1a = unit_bank[p["unit1_a"]]
                    u1b = unit_bank[p["unit1_b"]]
                    ud = unit_bank[DISTRACTOR]
                    # Common realizable slot cap for u1a, u1b, and ud (with identical u0 cap across all 3)!
                    common_u1 = min(u1a.n_slots, u1b.n_slots, ud.n_slots)
                    matched_slots = common_u1 if max_slots is None else min(int(max_slots), common_u1)
                    u0_cap = u0.n_slots if max_slots is None else min(int(max_slots), u0.n_slots)
                    ra = reader.score_and_generate(reader.compose_bank([u0, u1a], max_slots_per_unit=(u0_cap, matched_slots), use_packed_int8=use_packed_int8), p["query"], p["ans_a"], p["ans_b"], generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)
                    rb = reader.score_and_generate(reader.compose_bank([u0, u1b], max_slots_per_unit=(u0_cap, matched_slots), use_packed_int8=use_packed_int8), p["query"], p["ans_a"], p["ans_b"], generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)
                    ra_rev = reader.score_and_generate(reader.compose_bank([u1a, u0], max_slots_per_unit=(matched_slots, u0_cap), use_packed_int8=use_packed_int8), p["query"], p["ans_a"], p["ans_b"], generate=False)
                    rb_rev = reader.score_and_generate(reader.compose_bank([u1b, u0], max_slots_per_unit=(matched_slots, u0_cap), use_packed_int8=use_packed_int8), p["query"], p["ans_a"], p["ans_b"], generate=False)
                    rw_omit = reader.score_and_generate(reader.compose_bank([u0], max_slots_per_unit=(u0_cap,), use_packed_int8=use_packed_int8), p["query"], p["ans_a"], p["ans_b"], generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)
                    rw_dist = reader.score_and_generate(reader.compose_bank([u0, ud], max_slots_per_unit=(u0_cap, matched_slots), use_packed_int8=use_packed_int8), p["query"], p["ans_a"], p["ans_b"], generate=generate, max_new_tokens=max_new_tokens, checkpoint_fn=guard.checkpoint)

                fl = (ra["margin"] > 0.0) and (rb["margin"] < 0.0)
                fl_rev = (ra_rev["margin"] > 0.0) and (rb_rev["margin"] < 0.0)
                m_flips += int(fl)
                m_order_flips += int(fl_rev)
                m_details[p["id"]] = {
                    "m_A": ra["margin"],
                    "m_B": rb["margin"],
                    "shift": ra["margin"] - rb["margin"],
                    "flip": fl,
                    "rev_order_m_A": ra_rev["margin"],
                    "rev_order_m_B": rb_rev["margin"],
                    "rev_order_flip": fl_rev,
                    "m_omit_u1": rw_omit["margin"],
                    "m_distractor_u1": rw_dist["margin"],
                    "matched_distractor_slots": matched_slots,
                    "gen_A": ra["gen"],
                    "gen_B": rb["gen"],
                    "gen_omit": rw_omit["gen"],
                    "gen_dist": rw_dist["gen"],
                }

            arm_out: dict[str, Any] = {
                "single_flips": f"{s_flips}/6",
                "single_pos_shift": f"{s_pos}/6",
                "single_mean_shift": round(float(np.mean(s_shifts)), 3),
                "multi_flips": f"{m_flips}/2",
                "multi_rev_order_flips": f"{m_order_flips}/2",
                "arm_seconds": round(time.perf_counter() - t_arm, 3),
                "single": s_details,
                "multi": m_details,
            }
            if packed_bytes_list:
                arm_out["mean_packed_bytes_per_unit"] = int(round(float(np.mean(packed_bytes_list))))
            return arm_out

        all_arm_specs = [
            ("no_memory", "no_memory", None, True),
            ("sink_only", "sink_only", None, True),
            ("raw_oracle", "raw_oracle", None, True),
            ("prerope_full_bf16", "kv", None, False),
            ("prerope_full_packed_int8", "kv", None, True),
            ("prerope_10slot_packed_int8", "kv", 10, True),
            ("prerope_6slot_packed_int8", "kv", 6, True),
        ]
        if selected_arms is not None:
            want = set(selected_arms)
            all_arm_specs = [s for s in all_arm_specs if s[0] in want]
        arms = {}
        for idx_a, (arm_key, mode, m_slots, use_i8) in enumerate(all_arm_specs):
            if idx_a > 0 and arm_cooldown_s > 0.0:
                time.sleep(float(arm_cooldown_s))
                guard.checkpoint(f"cooldown_before_{arm_key}")
            arms[arm_key] = eval_arm(mode, max_slots=m_slots, use_packed_int8=use_i8)
        guard.checkpoint("after_final_arm", force_poll=True)
        return {
            "model": model_name,
            "checkpoint": str(snap.name),
            "generate_enabled": generate,
            "bytes_per_slot_bf16": reader.bytes_per_slot_bf16,
            "bytes_per_slot_packed_int8": reader.bytes_per_slot_int8_packed,
            "unique_units_encoded": len(unit_bank),
            "load_seconds": round(t_load, 3),
            "encode_seconds": round(t_encode, 3),
            "parity_gate": parity,
            "arms": arms,
            "hardware_telemetry": guard.summary(),
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }
    except BaseException as exc:
        failed_exc = exc
        raise
    finally:
        # Sole owner of CUDA cleanup: clear exception frames, unit_bank, reader, gc, empty_cache, THEN stop watchdog!
        # A late trip fails an otherwise clean run; it never masks an earlier run or teardown error.
        clean_exit = False
        try:
            if failed_exc is not None:
                cur: BaseException | None = failed_exc
                seen: set[int] = set()
                while cur is not None and id(cur) not in seen:
                    seen.add(id(cur))
                    if cur.__traceback__ is not None:
                        traceback.clear_frames(cur.__traceback__)
                    cur = cur.__cause__ or cur.__context__
            unit_bank.clear()
            if reader is not None:
                reader.close()
                reader = None
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            clean_exit = failed_exc is None
        finally:
            try:
                guard.stop(raise_on_trip=clean_exit)
            finally:
                admission.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=sorted(MODEL_SNAPSHOTS))
    parser.add_argument("--score-only", action="store_true", help="Skip greedy decode for fast score-only burst")
    parser.add_argument("--max-new-tokens", type=int, default=14)
    parser.add_argument("--max-temp-c", type=float, default=74.0)
    parser.add_argument("--max-burst-s", type=float, default=150.0)
    parser.add_argument("--cooldown-s", type=float, default=4.0, help="Thermal duty-cycle pause between arms")
    parser.add_argument("--arms", type=str, default="", help="Optional comma-separated subset of arms")
    parser.add_argument("--output", type=Path, required=True,
                        help="Fresh receipt path (must not exist; never under tracked atlas/benchmarks/results/)")
    args = parser.parse_args()
    out_path = fresh_untracked_output_path(args.output)

    sel_arms = [a.strip() for a in args.arms.split(",") if a.strip()] or None
    res = run_compact_model(
        args.model,
        generate=not args.score_only,
        max_new_tokens=args.max_new_tokens,
        max_temp_c=args.max_temp_c,
        max_burst_s=args.max_burst_s,
        arm_cooldown_s=args.cooldown_s,
        selected_arms=sel_arms,
    )
    write_text_exclusive(out_path, json.dumps(res, indent=2))

    print(f"\n=== COMPACT PACKED-INT8 KV RECEIPT: {args.model} ({res['wall_seconds']}s) ===")
    print(f"Parity gate: {res['parity_gate']}")
    print(f"Hardware:    {res['hardware_telemetry']}")
    for name, a in res["arms"].items():
        pb = a.get("mean_packed_bytes_per_unit", "-")
        print(
            f"  {name:28s} | single={a['single_flips']} (shift={a['single_mean_shift']:+6.2f}) "
            f"| multi={a['multi_flips']} rev={a['multi_rev_order_flips']} | {a['arm_seconds']:5.2f}s | bytes={pb}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
