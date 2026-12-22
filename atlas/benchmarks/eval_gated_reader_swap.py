"""Gate 3: real-model counterfactual content-swap benchmark for the GatedLatentReader.

Question: does a frozen Qwen3 reading latent memory through its own attention projections change
its answer when ONLY the memory content changes? Each of 24 source-family-disjoint pairs has two
worlds (A, B) that differ only in one slot word inside an identical template + distractor, so the
two world texts have identical token length and the prompt (which never contains the world) is
identical. Entities are fictional, so pretraining cannot answer; the answer must come from memory.

Protocol
  1. oracle_text: the frozen base model reads the world text in-context. A pair is solvable iff it
     answers both worlds correctly. The gate (oracle_two_choice_solvability) counts the 18 held-out
     pairs only and requires >= 16/18 solved (else INVALID_PAIRS); calibration pairs are reported only.
  2. fit_wsp_bridge on calibration-family sentences only (6 families, 100% disjoint from the 18
     held-out families in entities, slot words and answers). Sentence vectors come from local
     Qwen3-Embedding-0.6B (d=512, CPU), all precomputed and the encoder freed before the donor loads. One tied scalar gate + one tied scalar
     null_logit is grid-tuned on the 6 calibration pairs, separately for native_kv and ridge_512d,
     then frozen.
  3. 18 held-out pairs, prompt = "Question: ...\\nAnswer:" with memory only:
       memory_none            no memory (delta_A == delta_B by construction)
       native_kv_matched      donor pre-RoPE K/V of the world text, Delta=0 (no RoPE); top-k positions chosen
                              per world by that world's OWN V-norm salience (never sees the counterfactual world)
       native_kv_swapped      label-crossed control: world A scored with B's memory and vice versa
       native_kv_fixed_position_control  content-blind evenly spaced positions, identical in A and B
       native_kv_joint_ab_diag            diagnostic only: identical positions by joint A+B V-norm salience
       ridge_512d_matched     512-d Qwen3-Embedding vectors of the world sentences through the fitted ridge bridge
       ridge_512d_swapped     label-crossed control
       random_bridge_control  scale-matched random bridge (fitted bias kept), ridge gate/null (control only)
     delta = log P(ans_A) - log P(ans_B) at the answer position. Each pair counts once:
       flip     = delta(memory_A) > delta(memory_B)     (ties are non-flips; n stays 18)
       paired   = delta(memory_A) > 0 and delta(memory_B) < 0
       margin   = mean over pairs of delta(memory_A) - delta(memory_B)
     Swapped arms are derived from the matched deltas (no extra forward): flip' = delta_B > delta_A, so
     flip'(swapped) = n - flips(matched) - ties; they are sanity checks, not independent evidence.
     p_value_nontie: exact two-sided sign test over non-ties only (n_nontie = flips + anti_flips; 1.0
     when n_nontie == 0, e.g. the all-tie memory_none arm). p_fixed18: two-sided sign test of flips out
     of the fixed n pairs (14/18 -> 0.0309), reported only when ties == 0.
  Verdict per reader arm: ADVANCE iff flips >= k* of the fixed n = 18 (ties count as non-flips; k* = 14,
  the smallest k > n/2 with two-sided p <= 0.05), margin > 0, paired accuracy > memory_none, and (ridge)
  flips + margin beat random_bridge_control. Overall ADVANCE iff any reader arm advances, else KILL;
  INVALID_PAIRS when the step-1 held-out oracle gate fails. ADVANCE / `directional_pass` is DIRECTIONAL
  SENSITIVITY only (14 tiny same-sign margin nudges with 1/18 paired accuracy satisfy it) and never promotes a
  reader. Promotion (`qualification_pass` per arm, `promote` overall) additionally requires the preregistered
  paired-accuracy floor (paired_acc >= MIN_PAIRED_ACCURACY = 0.50) AND paired_acc strictly above the arm's
  shuffled-memory control ({arm}_shuffled_memory: each held-out pair read with another held-out pair's A/B
  memories under a seeded derangement, real forwards with the frozen scalars). Native KV additionally promotes only
  from independent per-world selection with a fixed-position control present; native_kv scalars are tuned on that
  selection and frozen for the fixed and joint arms; the joint A+B arm is diagnostic. A missing control never promotes,
  nor does a control without valid derangement provenance (its `shuffle_map` must map every held-out family to a
  different one, as a permutation). The floor can only be raised: verdict() rejects any floor below 0.50.

Safety: default --device cpu never touches CUDA or the GPU leases. --device cuda (only after the
mandatory pre-GPU audit) holds the canonical `atlas.gpu_guard.cuda_admission` (exclusive GPU job lock plus the
shared bridge lease) from before the donor loads until it is released, resolves the GPU by UUID, and requires
AC power, <= 70 C and enough free VRAM (5 GB 1.7B / 10 GB 4B) before the donor moves to CUDA. It then runs under GpuThermalGuard bursts with batch_size=1 and a 0.15 s checkpoint
breather per pair and per ridge-capture item.

Ladder mode (--mode ladder): a joint-attention diagnostic ladder on the same 24 pairs, native KV only (no
encoder). Each oracle prompt is tokenized once and split token-exactly after the world sentence's newline
(prefix_ids + suffix_ids == oracle_ids, suffix identical in A and B); memory = donor pre-RoPE K/V of prefix_ids,
prompt = suffix_ids, all through GatedLatentReader(attachment_mode="joint", fixed_joint_bias=0.0). Two streaming
passes, at most one pair's captures alive at a time:
  Pass 1 (every pair, calib first)
  rung 0 oracle_text                   stock contextual prefix (memory=None) on all 24 pairs
  rung 1 joint_all_full_rope           all layers, all prefix tokens, K_mem rotated to p - M: HARD equivalence gate vs
                                       rung 0 (max |logit diff| <= tol and identical delta signs) on calib and held-out;
                                       frame diagnostic (oracle at positions -M..T-1) on the first 2 calib pairs
  Pass 2 (only if the gate passes; each pair re-captured). Positions are standalone per world (mean V-norm of that
  world only, earlier position wins a tie; sink = position 0 kept inside the k budget):
  rung 2 joint_all_full_unrotated_mem_k        memory_rope_mode="none"
  sink   joint_all_drop_pos0_only              positions 1..M-1
         joint_all_drop_one_nonsink            drop only the lowest-salience non-sink position (M-1 slots)
  rung 3 joint_all_k{hi}_sink1_rope / _nosink_rope / _zeroV_sink_rope (sink1 positions, V[slot 0] = 0, K intact)
         joint_all_k{lo}_sink1_rope
  rung 4 joint_{half,xi4,mid5,late5,late10,late14}_k{hi}_sink1_rope   layer bands on the k_hi sink1 positions
Each rung reports flips, paired_acc, mean_margin_shift, p_value_nontie, a derived swapped control and
kv_compression_ratio = (n_layers * mean M) / (n_attached * mean kept); "telemetry" records duty, RAM and VRAM peaks.
CUDA ladder runs inside a fused-only SDPA context (flash / cuDNN / efficient; fails closed if none fits).

Usage:
  python -m atlas.benchmarks.eval_gated_reader_swap --model-dir <Qwen3 snapshot> [--encoder-dir <Qwen3-Embedding-0.6B snapshot>]
  python -m atlas.benchmarks.eval_gated_reader_swap --smoke-tiny
  python -m atlas.benchmarks.eval_gated_reader_swap --mode ladder [--model-dir <Qwen3 snapshot>] [--device cuda]
  python -m atlas.benchmarks.eval_gated_reader_swap --mode ladder --smoke-tiny
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import re
import secrets
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from atlas.gated_reader import GatedLatentReader, LatentMemoryInput, extract_attached_prerope_kv, fit_wsp_bridge
from atlas.benchmarks._output_guard import fresh_untracked_output_path, write_text_exclusive

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data_local/gate3_gated_reader_swap.json"
DEFAULT_LADDER_OUT = ROOT / "data_local/gate3_gated_reader_ladder.json"
LADDER_KS = (16, 8)  # (k_hi, k_lo): standalone per-world top-k budgets (sink included)
LADDER_D_ATLAS = 8  # joint ladder uses native KV only; the (unused) bridges stay tiny
LADDER_TOL = {"float32": 1e-3, "other": 0.25}  # rung-1 max |logit diff| gate by donor dtype (override: --equiv-tol)
ORACLE_MIN_HELDOUT, ORACLE_N_HELDOUT = 16, 18  # oracle_two_choice_solvability gate: >= 16/18 held-out pairs
GATE_GRID = (0.1, 0.25, 0.5, 1.0, 3.0)
NULL_GRID = (-4.0, 0.0, 2.0, 4.0)
PAIR_BREATHER_S = 0.15
MAX_DUTY = 0.70  # sustained GPU duty cap: idle >= active * 3/7 after every active window
BREATHER_CHUNK_S = 5.0  # longest single breather sleep; the watchdog is checked between chunks
HOST_RAM_MAX_USED_GB, HOST_RAM_MIN_AVAIL_GB = 50.0, 4.0
LADDER_SDPA_BACKENDS = ("FLASH_ATTENTION", "CUDNN_ATTENTION", "EFFICIENT_ATTENTION")  # fused only (CUDA ladder)
ENCODER_DIM = 512
GPU_MAX_START_TEMP_C = 70.0
_PREREGISTERED_MIN_PAIRED_ACCURACY = 0.50  # hard floor: no caller may promote below it
MIN_PAIRED_ACCURACY = _PREREGISTERED_MIN_PAIRED_ACCURACY  # promotion floor on held-out paired accuracy (both worlds right)
SHUFFLE_SEED = 0  # seeded derangement for the shuffled-memory control
# Native-KV position selection modes (native_memories) -> the `selection` provenance label each arm carries.
NATIVE_SELECTION_LABEL = {"independent": "independent_per_world", "fixed": "fixed_position",
                          "joint_ab": "joint_ab_diagnostic"}


@dataclass(frozen=True)
class SwapPair:
    """One counterfactual family. world_X = template.format(X=slot_X) + " " + distractor."""

    family: str
    split: str  # "calib" | "heldout"
    entity: str  # fictional entity (disjointness check)
    template: str  # one "{X}" slot; slot words are space-prefixed single tokens
    slot_a: str
    slot_b: str
    question: str
    ans_a: str  # scored next token (space-prefixed)
    ans_b: str
    distractor: str
    answer_prefix: str = ""  # appended after "Answer:" (e.g. " two" -> score " weeks")
    calib_fill: tuple[str, ...] = field(default=())  # extra calibration-only slot words for the ridge fit

    def fact(self, world: str) -> str:
        return self.template.format(X=self.slot_a if world == "A" else self.slot_b)

    def world_text(self, world: str) -> str:
        return f"{self.fact(world)} {self.distractor}"

    def sentences(self, world: str) -> list[str]:
        return [self.fact(world), self.distractor]

    def oracle_prompt(self, world: str) -> str:
        return f"{self.world_text(world)}\nQuestion: {self.question}\nAnswer:{self.answer_prefix}"

    def memory_prompt(self) -> str:
        return f"Question: {self.question}\nAnswer:{self.answer_prefix}"


def _p(family, split, entity, template, a, b, question, distractor, ans=None, prefix="", fill=()):
    ans_a, ans_b = ans if ans is not None else (a, b)
    return SwapPair(family, split, entity, template, a, b, question, ans_a, ans_b, distractor, prefix, tuple(fill))


PAIRS: tuple[SwapPair, ...] = (
    # ---- 6 calibration families (ridge fit + gate/null tuning only)
    _p("c_color", "calib", "Brannoch", "The Brannoch Guild painted its harbor gate{X}.", " red", " blue",
       "What color is the Brannoch Guild harbor gate?", "Its staff wear grey uniforms.",
       fill=(" green", " yellow", " black", " white", " orange", " pink")),
    _p("c_count", "calib", "Ostrevik", "The Ostrevik archive holds exactly{X} sealed crates.", " four", " nine",
       "How many sealed crates does the Ostrevik archive hold?", "The archive sits beside a canal.",
       fill=(" one", " six", " seven", " ten", " twelve")),
    _p("c_month", "calib", "Tallowmere", "The Tallowmere festival is held every{X}.", " March", " October",
       "In which month is the Tallowmere festival held?", "Lanterns line the old road.",
       fill=(" January", " April", " June", " July", " December")),
    _p("c_negation", "calib", "Quillan", "Pets are{X} allowed inside the Quillan library.", " now", " not",
       "Are pets allowed or banned inside the Quillan library?", "The library has a glass roof.",
       ans=(" allowed", " banned")),
    _p("c_role", "calib", "Drevkor", "The chief engineer of Drevkor Labs is a former{X}.", " pilot", " farmer",
       "What was the Drevkor Labs chief engineer before?", "The lab is funded by a trust.",
       fill=(" lawyer", " sailor", " baker", " nurse", " miner")),
    _p("c_shore", "calib", "Morvane", "The Morvane ferry departs toward the{X} shore.", " north", " south",
       "Toward which shore does the Morvane ferry depart?", "Tickets are sold at the pier.",
       fill=(" rocky", " sandy", " far", " near")),
    # ---- 18 held-out families (never used for fitting or tuning)
    _p("h_animal", "heldout", "Fenwyck", "The mascot of Fenwyck Polytechnic is a{X}.", " wolf", " horse",
       "What animal is the Fenwyck Polytechnic mascot?", "The campus has three libraries."),
    _p("h_weekday", "heldout", "Zentaro", "Zentaro Freight ships orders only on{X}.", " Monday", " Friday",
       "On which day does Zentaro Freight ship orders?", "Its depot is near the airport."),
    _p("h_duration", "heldout", "Brightholm", "The Brightholm visa lasts two{X}.", " weeks", " years",
       "How long does the Brightholm visa last?", "Applications are reviewed by mail.", prefix=" two"),
    _p("h_count", "heldout", "Kesmore", "The Kesmore choir has{X} lead singers.", " three", " eight",
       "How many lead singers does the Kesmore choir have?", "The choir rehearses in a barn."),
    _p("h_metal", "heldout", "Aldervane", "The Aldervane trophy is cast from solid{X}.", " gold", " silver",
       "What metal is the Aldervane trophy cast from?", "It is awarded after the spring race."),
    _p("h_negation", "heldout", "Vashti", "The Vashti gallery{X} allows photography.", " still", " never",
       "Does the Vashti gallery allow photography?", "The gallery closes at dusk.", ans=(" yes", " no")),
    _p("h_fruit", "heldout", "Pellwick", "The Pellwick orchard grows only{X}.", " apples", " grapes",
       "What does the Pellwick orchard grow?", "A stone wall surrounds the orchard."),
    _p("h_season", "heldout", "Corranth", "The Corranth glacier tour runs only in{X}.", " summer", " winter",
       "In which season does the Corranth glacier tour run?", "Guides carry radios on every trip."),
    _p("h_founder", "heldout", "Ilvaris", "The founder of Ilvaris Systems was originally a{X}.", " doctor", " teacher",
       "What was the founder of Ilvaris Systems originally?", "The company moved offices twice."),
    _p("h_vehicle", "heldout", "Nettlebrook", "Couriers in Nettlebrook deliver parcels by{X}.", " bike", " boat",
       "How do couriers in Nettlebrook deliver parcels?", "Parcels are logged at noon.", prefix=" by"),
    _p("h_language", "heldout", "Ormsby", "The Ormsby treaty was written in{X}.", " French", " German",
       "In which language was the Ormsby treaty written?", "Copies are kept in a vault."),
    _p("h_daytime", "heldout", "Quenvale", "The Quenvale market opens every{X}.", " morning", " evening",
       "When does the Quenvale market open?", "Stalls sell cheese and bread.", prefix=" every"),
    _p("h_shape", "heldout", "Tessaline", "The Tessaline monument is shaped like a{X}.", " circle", " square",
       "What shape is the Tessaline monument?", "Tourists photograph it at sunset.", prefix=" a"),
    _p("h_drink", "heldout", "Harrowgate", "The Harrowgate inn serves only{X} to guests.", " tea", " coffee",
       "What drink does the Harrowgate inn serve to guests?", "The inn has eleven rooms."),
    _p("h_material", "heldout", "Yarrowby", "The Yarrowby bridge is built entirely of{X}.", " stone", " steel",
       "What is the Yarrowby bridge built of?", "It spans a narrow river."),
    _p("h_frequency", "heldout", "Pemberlay", "The Pemberlay council meets{X} times a year.", " two", " five",
       "How many times a year does the Pemberlay council meet?", "Its minutes are public."),
    _p("h_polarity", "heldout", "Corvish", "The Corvish pass is{X} closed during storms.", " often", " rarely",
       "Is the Corvish pass usually closed during storms?", "Snow plows clear it each dawn.",
       ans=(" yes", " no")),
    _p("h_direction", "heldout", "Lindqvist", "The Lindqvist observatory telescope points toward the{X} horizon.",
       " east", " west", "Toward which horizon does the Lindqvist telescope point?", "The dome was rebuilt in steel."),
)


# --------------------------------------------------------------------------- schema + statistics


def _words(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[A-Za-z]+", text)}


def validate_pairs(pairs: Sequence[SwapPair], encode: Callable[[str], list[int]] | None = None) -> dict[str, Any]:
    """Schema + family disjointness; with `encode`, single-token answers and matched world/prompt lengths."""
    fams = [p.family for p in pairs]
    if len(set(fams)) != len(fams):
        raise ValueError("duplicate family ids")
    calib = [p for p in pairs if p.split == "calib"]
    held = [p for p in pairs if p.split == "heldout"]
    if (len(calib), len(held), len(pairs)) != (6, 18, 24):
        raise ValueError(f"need 6 calib + 18 heldout pairs, got {len(calib)} + {len(held)}")
    for p in pairs:
        if p.template.count("{X}") != 1 or p.slot_a == p.slot_b or p.ans_a == p.ans_b:
            raise ValueError(f"{p.family}: template needs one slot and distinct slots/answers")
    ents = [p.entity.lower() for p in pairs]
    if len(set(ents)) != len(ents):
        raise ValueError("entities shared across families")
    held_text = set().union(*(_words(p.world_text("A") + p.world_text("B") + p.question) for p in held))
    calib_tokens = set().union(*({w.strip().lower() for w in (p.slot_a, p.slot_b, p.ans_a, p.ans_b, *p.calib_fill)}
                                 for p in calib))
    held_tokens = set().union(*({w.strip().lower() for w in (p.slot_a, p.slot_b, p.ans_a, p.ans_b)} for p in held))
    if calib_tokens & held_tokens:
        raise ValueError(f"calib/heldout slot or answer words overlap: {sorted(calib_tokens & held_tokens)}")
    leaked = {p.entity.lower() for p in calib} & held_text
    if leaked:
        raise ValueError(f"calibration entities appear in held-out text: {sorted(leaked)}")
    bad: list[str] = []
    if encode is not None:
        for p in pairs:
            ia, ib = encode(p.ans_a), encode(p.ans_b)
            wa, wb = encode(p.world_text("A")), encode(p.world_text("B"))
            oa, ob = encode(p.oracle_prompt("A")), encode(p.oracle_prompt("B"))
            if len(ia) != 1 or len(ib) != 1 or ia == ib:
                bad.append(f"{p.family}: answers not distinct single tokens {ia} {ib}")
            if len(wa) != len(wb) or len(oa) != len(ob):
                bad.append(f"{p.family}: world token lengths differ {len(wa)} vs {len(wb)}")
            elif sum(x != y for x, y in zip(wa, wb)) < 1:
                bad.append(f"{p.family}: worlds tokenize identically")
    return {"n_pairs": len(pairs), "n_calib": len(calib), "n_heldout": len(held), "token_problems": bad}


def sign_test_p(k: int, n: int) -> float:
    """Exact two-sided binomial sign test vs p = 0.5."""
    if n <= 0:
        return 1.0
    hi = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    lo = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2.0 * min(hi, lo))


def min_significant_flips(n: int, alpha: float = 0.05) -> int:
    return next((k for k in range(n // 2 + 1, n + 1) if sign_test_p(k, n) <= alpha), n + 1)


def score_arm(delta_a: Sequence[float], delta_b: Sequence[float]) -> dict[str, Any]:
    """delta_X = log P(ans_A) - log P(ans_B) when reading world X's memory; one count per pair.

    p_value_nontie tests flips among non-ties only (1.0 when every pair ties); p_fixed18 tests flips out of
    the fixed n and is None when ties exist (ties are not coin flips). The advance threshold uses fixed n.
    Any non-finite margin raises ValueError (NaN compares as neither flip, anti-flip nor tie).
    """
    bad = [x for x in (*delta_a, *delta_b) if not math.isfinite(float(x))]
    if bad:
        raise ValueError(f"non-finite margin(s) {bad[:4]} (fail-closed)")
    a, b = np.asarray(delta_a, np.float64), np.asarray(delta_b, np.float64)
    n = int(a.size)
    flips, anti, ties = int((a > b).sum()), int((a < b).sum()), int((a == b).sum())
    n_nontie = flips + anti
    return {"n": n, "flips": flips, "anti_flips": anti, "ties": ties, "n_nontie": n_nontie,
            "p_value_nontie": sign_test_p(flips, n_nontie),
            "p_fixed18": sign_test_p(flips, n) if ties == 0 else None,
            "paired_acc": float(((a > 0) & (b < 0)).mean()) if n else 0.0,
            "mean_margin_shift": float((a - b).mean()) if n else 0.0,
            "delta_a": [float(x) for x in a], "delta_b": [float(x) for x in b]}


def oracle_gate_ok(solved_heldout: int, n_heldout: int) -> bool:
    """>= 16/18 held-out pairs solved; reject malformed counts before exact integer comparison."""
    if (not isinstance(solved_heldout, (int, np.integer)) or isinstance(solved_heldout, bool)
            or not isinstance(n_heldout, (int, np.integer)) or isinstance(n_heldout, bool)
            or n_heldout <= 0 or solved_heldout < 0 or solved_heldout > n_heldout):
        return False
    solved_heldout, n_heldout = int(solved_heldout), int(n_heldout)
    return solved_heldout * ORACLE_N_HELDOUT >= ORACLE_MIN_HELDOUT * n_heldout


def shuffled_memory_map(families: Sequence[str], seed: int = SHUFFLE_SEED) -> dict[str, str]:
    """Seeded derangement: family -> a DIFFERENT held-out family whose memories it is read with (empty if < 2)."""
    fams = list(families)
    if len(fams) < 2:
        return {}
    order = [fams[i] for i in np.random.default_rng(seed).permutation(len(fams))]
    return {order[i]: order[(i + 1) % len(order)] for i in range(len(order))}


def derangement_ok(shuffle_map: Any, n: int, families: Sequence[str] | None = None) -> bool:
    """Valid shuffled-control provenance: a non-empty {family: source family} map over exactly `n` (>= 2) held-out
    families (exactly `families` when given) whose values are a permutation of its keys with no fixed point."""
    if not isinstance(shuffle_map, dict) or n < 2 or len(shuffle_map) != n:
        return False
    keys, vals = list(shuffle_map), list(shuffle_map.values())
    if not all(isinstance(x, str) for x in (*keys, *vals)) or sorted(vals) != sorted(keys):
        return False
    if families is not None and sorted(keys) != sorted(families):
        return False
    return all(k != v for k, v in shuffle_map.items())


def verdict(arms: dict[str, dict[str, Any]], oracle_solved_heldout: int, n_heldout: int, *,
            min_paired_accuracy: float = MIN_PAIRED_ACCURACY,
            heldout_families: Sequence[str] | None = None) -> dict[str, Any]:
    """`overall` / `per_arm` / `directional_pass`: directional sensitivity (the swap rule). `qualification_pass` /
    `promote`: directional AND paired_acc >= min_paired_accuracy (never below the preregistered 0.50: a lower floor
    raises ValueError) AND paired_acc > the arm's shuffled-memory control, which must carry valid derangement
    provenance (`shuffle_map`, see derangement_ok, over n_heldout items = the arm's n, and exactly
    `heldout_families` when given); missing or invalid provenance never promotes. The ridge arm must also beat
    `random_bridge_control` on paired_acc (a worse learned bridge never qualifies over the random one)."""
    floor = float(min_paired_accuracy)
    if not _PREREGISTERED_MIN_PAIRED_ACCURACY <= floor <= 1.0:
        raise ValueError(f"min_paired_accuracy must be in [{_PREREGISTERED_MIN_PAIRED_ACCURACY}, 1] (the "
                         f"preregistered floor can only be raised), got {min_paired_accuracy}")
    if not oracle_gate_ok(oracle_solved_heldout, n_heldout):
        return {"overall": "INVALID_PAIRS", "promote": False, "min_paired_accuracy": floor,
                "reason": f"oracle_two_choice_solvability {oracle_solved_heldout}/{n_heldout} held-out "
                          f"< {ORACLE_MIN_HELDOUT}/{ORACLE_N_HELDOUT}"}
    none, rnd = arms["memory_none"], arms["random_bridge_control"]
    def score_stats(score: Any, expected_n: int) -> dict[str, Any] | None:
        """Validate and recompute a score summary before it influences a directional/promotion comparison."""
        if not isinstance(score, dict):
            return None
        n, flips = score.get("n"), score.get("flips")
        acc, shift = score.get("paired_acc"), score.get("mean_margin_shift")
        if (not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n != expected_n
                or not isinstance(flips, (int, np.integer)) or isinstance(flips, bool) or not 0 <= flips <= n
                or not isinstance(acc, (int, float, np.number)) or isinstance(acc, bool)
                or not math.isfinite(acc) or not 0.0 <= acc <= 1.0
                or not isinstance(shift, (int, float, np.number)) or isinstance(shift, bool)
                or not math.isfinite(shift)):
            return None
        # Promotion summaries from score_arm() carry raw margins. Require them and derive decisions from them,
        # rather than comparing independently rounded/submitted floats at a strict boundary.
        has_a, has_b = "delta_a" in score, "delta_b" in score
        if not has_a or not has_b:
            return None
        try:
            a, b = np.asarray(score["delta_a"], dtype=np.float64), np.asarray(score["delta_b"], dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if a.shape != (n,) or b.shape != (n,) or not np.isfinite(a).all() or not np.isfinite(b).all():
            return None
        recomputed_flips = int((a > b).sum())
        hits = int(((a > 0) & (b < 0)).sum())
        recomputed_acc = hits / n
        recomputed_shift = float((a - b).mean())
        if (recomputed_flips != flips or hits > recomputed_flips
                or not math.isclose(recomputed_acc, float(acc), rel_tol=0.0, abs_tol=1e-12)
                or not math.isclose(recomputed_shift, float(shift), rel_tol=0.0, abs_tol=1e-12)):
            return None
        return {"n": n, "flips": recomputed_flips, "hits": hits, "paired_acc": recomputed_acc,
                "mean_margin_shift": recomputed_shift}

    per: dict[str, str] = {}
    directional: dict[str, bool] = {}
    qualified: dict[str, bool] = {}
    detail: dict[str, dict[str, Any]] = {}
    for name in ("native_kv_matched", "ridge_512d_matched"):
        s = arms[name]
        ss, ns, rs = (score_stats(score, n_heldout) for score in (s, none, rnd))
        s_ok, none_ok, rnd_score_ok = ss is not None, ns is not None, rs is not None
        ok = (s_ok and none_ok and ss["flips"] >= min_significant_flips(ss["n"])
              and ss["mean_margin_shift"] > 0 and ss["hits"] > ns["hits"])
        if name.startswith("ridge"):
            ok = (ok and s_ok and rnd_score_ok and ss["flips"] > rs["flips"]
                  and ss["mean_margin_shift"] > rs["mean_margin_shift"])
        per[name] = "ADVANCE" if ok else "KILL"
        ctrl = arms.get(name.replace("_matched", "_shuffled_memory"))
        cs = None if ctrl is None else score_stats(ctrl, n_heldout)
        floor_ok = bool(s_ok and ss["paired_acc"] >= floor)
        prov_ok = bool(ctrl is not None and s_ok and cs is not None and ss["n"] == n_heldout
                       and derangement_ok(ctrl.get("shuffle_map"), int(n_heldout), heldout_families))
        ctrl_ok = bool(prov_ok and cs["n"] == ss["n"] and ss["hits"] > cs["hits"])
        # A learned bridge must also beat the random bridge on paired accuracy: flips + margin alone let a
        # 9/18 ridge qualify over a 17/18 random control.
        rnd_ok = bool(not name.startswith("ridge") or (s_ok and rnd_score_ok and ss["hits"] > rs["hits"]))
        # Native memory promotes only from independent per-world selection (never from positions chosen with the
        # counterfactual world's activations), its shuffled control must share that provenance, and a matched-n
        # fixed-position control with a finite paired_acc in [0, 1] must be present. Missing or other provenance
        # fails closed.
        sel_ok = fixed_ok = True
        fixed = arms.get("native_kv_fixed_position_control")
        if name.startswith("native"):
            indep = NATIVE_SELECTION_LABEL["independent"]
            sel_ok = bool(s.get("selection") == indep and ctrl is not None and ctrl.get("selection") == indep)
            fs = None if fixed is None else score_stats(fixed, n_heldout)
            fixed_ok = bool(s_ok and fixed is not None and fs is not None
                            and fixed.get("selection") == NATIVE_SELECTION_LABEL["fixed"]
                            and fs["n"] == ss["n"])
        directional[name] = bool(ok)
        qualified[name] = bool(ok and floor_ok and ctrl_ok and rnd_ok and sel_ok and fixed_ok)
        detail[name] = {"paired_acc": None if not s_ok else ss["paired_acc"], "paired_floor_pass": floor_ok,
                        "shuffled_memory_paired_acc": None if cs is None else cs["paired_acc"],
                        "shuffle_provenance_pass": prov_ok, "shuffled_control_pass": ctrl_ok}
        if name.startswith("ridge"):
            detail[name].update(random_bridge_paired_acc=None if not rnd_score_ok else rs["paired_acc"],
                                random_bridge_control_pass=rnd_ok)
        else:
            detail[name].update(selection=s.get("selection"), independent_selection_pass=sel_ok,
                                fixed_position_control_present=fixed_ok,
                                fixed_position_paired_acc=None if not fixed_ok else fs["paired_acc"])
    return {"overall": "ADVANCE" if "ADVANCE" in per.values() else "KILL", "per_arm": per,
            "k_star": min_significant_flips(int(n_heldout)),
            "advance_rule": "flips >= k_star of fixed n (ties are non-flips)",
            "directional_pass": directional, "qualification_pass": qualified, "qualification": detail,
            "promote": any(qualified.values()), "min_paired_accuracy": floor,
            "promotion_rule": "directional_pass and paired_acc >= min_paired_accuracy (>= 0.50) and "
                              "paired_acc > {arm}_shuffled_memory paired_acc with a valid derangement shuffle_map "
                              "(ridge: also paired_acc > random_bridge_control paired_acc; native_kv: matched and "
                              "shuffled arms carry selection == independent_per_world and a matched-n "
                              "native_kv_fixed_position_control with a validated raw-margin score summary is present, "
                              "reported, not required to be beaten; "
                              "native_kv_joint_ab_diag never promotes)"}


# --------------------------------------------------------------------------- model-side helpers


def _host_ram_gb() -> tuple[float, float]:
    """(used_gb, available_gb) of physical host RAM: Windows GlobalMemoryStatusEx, else /proc/meminfo."""
    if os.name == "nt":
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        st = _MemStatus()
        st.dwLength = ctypes.sizeof(_MemStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            raise RuntimeError("GlobalMemoryStatusEx failed (host RAM unknown; fail-closed)")
        total, avail = int(st.ullTotalPhys), int(st.ullAvailPhys)
    else:
        info = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, _sep, rest = line.partition(":")
            info[key] = int(rest.split()[0]) * 1024
        total, avail = info["MemTotal"], info["MemAvailable"]
    return (total - avail) / 2 ** 30, avail / 2 ** 30


def _fused_sdpa_preflight(cfg: Any, device: str = "cuda") -> None:
    """One tiny BF16 GQA SDPA call with an additive float mask (memory prefix + causal tail) under the caller's
    sdpa_kernel backend restriction, so a rejected fused/cuDNN plan fails closed at startup, not mid-run."""
    hq, hkv = int(cfg.num_attention_heads), int(cfg.num_key_value_heads)
    hd = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // hq)
    kw = {"device": device, "dtype": torch.bfloat16}
    g = torch.Generator(device=device).manual_seed(0)
    q = torch.randn(1, hq, 16, hd, generator=g, **kw)
    k = torch.randn(1, hkv, 32, hd, generator=g, **kw)
    v = torch.randn(1, hkv, 32, hd, generator=g, **kw)
    mask = torch.zeros(1, 1, 16, 32, **kw)
    mask[..., 16:] = torch.full((16, 16), float("-inf"), **kw).triu(1)  # 16 memory columns + causal tail
    try:
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=hq != hkv)
        ok = bool(torch.isfinite(out).all())  # one startup sync
    except RuntimeError as exc:
        raise RuntimeError(f"fused SDPA preflight rejected (H_q={hq}, H_kv={hkv}, hd={hd}; fail-closed): {exc}") from exc
    if not ok:
        raise RuntimeError("fused SDPA preflight produced non-finite output (fail-closed)")


def _check_host_ram(max_used_gb: float = HOST_RAM_MAX_USED_GB, min_avail_gb: float = HOST_RAM_MIN_AVAIL_GB) -> float:
    """Fail closed unless host RAM use is strictly < max_used_gb and availability >= min_avail_gb; -> used GB."""
    used, avail = _host_ram_gb()
    if used >= float(max_used_gb) or avail < float(min_avail_gb):
        raise RuntimeError(f"host RAM {used:.1f} GB used / {avail:.1f} GB available exceeds the safety limit "
                           f"(< {max_used_gb:.0f} GB used, >= {min_avail_gb:.0f} GB available)")
    return used


def load_donor_with_headroom(load: Callable[[], torch.nn.Module], model_dir: str | Path, device: str,
                             dtype: torch.dtype) -> tuple[torch.nn.Module, dict[str, float]]:
    """RAM-admitted donor load: the shared pre-load check (eval_neighbor_ctx_kv.check_load_headroom: used +
    estimated load < HOST_RAM_MAX_USED_GB) BEFORE `load()` runs, then an immediate post-load recheck; both fail
    closed (RuntimeError), and a refused post-load recheck drops the loaded donor before raising."""
    from atlas.benchmarks.eval_neighbor_ctx_kv import check_load_headroom  # lazy: that module imports this one

    used0, est = check_load_headroom(model_dir, device, dtype)
    base: torch.nn.Module | None = load()
    try:
        used1 = _check_host_ram()
    except BaseException:
        base = None
        gc.collect()
        raise
    return base, {"host_ram_before_load_gb": float(used0), "est_cpu_load_gb": float(est),
                  "host_ram_after_load_gb": float(used1)}


class _Runtime:
    """Device + optional GPU thermal guard + duty/RAM/VRAM telemetry; CPU path never imports or touches CUDA.

    breathe() closes an active window (CUDA-synchronized on cuda), then on cuda idles max(PAIR_BREATHER_S,
    active * (1 - MAX_DUTY) / MAX_DUTY) through guard.pace in <= BREATHER_CHUNK_S chunks (watchdog checked
    between chunks), so sustained GPU duty stays <= MAX_DUTY.
    """

    def __init__(self, device: str, gpu_index: int | None = None) -> None:
        self.device = device
        self.guard = None
        self.active_s = self.idle_s = 0.0
        self.peak_host_ram_used_gb = 0.0
        self._mark = time.perf_counter()
        if device == "cuda":
            if gpu_index is None:
                raise ValueError("cuda runtime needs the UUID-resolved nvidia-smi gpu_index")
            from atlas.gpu_guard import GpuThermalGuard  # only on explicit --device cuda
            self.guard = GpuThermalGuard(
                gpu_index=int(gpu_index),
                max_temp_c=74.0,
                soft_temp_c=71.0,
                resume_temp_c=67.0,
                max_burst_seconds=600.0,
            )

    @contextlib.contextmanager
    def burst(self) -> Any:
        if self.guard is None:
            yield
            return
        with self.guard:
            try:
                yield
            finally:
                torch.cuda.empty_cache()

    def breathe(self, label: str = "pair") -> None:
        if self.device == "cuda":
            torch.cuda.synchronize()  # the active window ends when the queued kernels finish
        start = time.perf_counter()
        active = start - self._mark
        self.active_s += active
        if self.guard is not None:
            self.guard.checkpoint(label)
            left = max(PAIR_BREATHER_S, active * (1.0 - MAX_DUTY) / MAX_DUTY) if self.device == "cuda" else 0.0
            while True:
                step = min(left, BREATHER_CHUNK_S)
                self.guard.pace(duty_sleep_s=step, max_wait_s=60.0)  # sleep, then watchdog + thermal check
                left -= step
                if left <= 0.0:
                    break
        self._mark = time.perf_counter()
        self.idle_s += self._mark - start

    def checkpoint(self, label: str) -> None:
        """In-memory watchdog check before submitting a forward (a trip halts before the next launch); CPU no-op."""
        if self.guard is not None:
            self.guard.checkpoint(label)

    def check_ram(self) -> float:
        """Host RAM safety check (fail closed); tracks the peak used GB."""
        used = _check_host_ram()
        self.peak_host_ram_used_gb = max(self.peak_host_ram_used_gb, used)
        return used

    def telemetry(self) -> dict[str, Any]:
        busy = self.active_s + self.idle_s
        t: dict[str, Any] = {"active_s": self.active_s, "idle_s": self.idle_s,
                             "duty": self.active_s / busy if busy > 0 else None,
                             "max_duty": MAX_DUTY if self.device == "cuda" else None,  # enforced on GPU only
                             "peak_host_ram_used_gb": self.peak_host_ram_used_gb,
                             "peak_vram_allocated_mb": None, "peak_vram_reserved_mb": None, "guard": None}
        if self.device == "cuda":
            t["peak_vram_allocated_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
            t["peak_vram_reserved_mb"] = torch.cuda.max_memory_reserved() / 2 ** 20
        summary = getattr(self.guard, "summary", None)
        if callable(summary):
            t["guard"] = summary()
        return t


def _ids(encode: Callable[[str], list[int]], text: str, device: Any) -> torch.Tensor:
    return torch.tensor([encode(text)], dtype=torch.long, device=device)


@torch.no_grad()
def _delta(reader: GatedLatentReader, prompt_ids: torch.Tensor, memory: Any, a_id: int, b_id: int) -> float:
    return _delta_of(reader(input_ids=prompt_ids, memory=memory, use_cache=False, logits_to_keep=1).logits[0, -1],
                     a_id, b_id)


def _set_scalars(reader: GatedLatentReader, gate: float, null_logit: float) -> None:
    with torch.no_grad():
        for a in reader.adapters.values():
            a.gate.fill_(gate)
            a.null_logit.fill_(null_logit)


def _rope_shift(reader: GatedLatentReader, K: torch.Tensor, positions: torch.Tensor, T: int, delta: int) -> torch.Tensor:
    """Diagnostic: rotate the K of original token p (of a T-token memory) to offset -(T - p + delta) from the query."""
    from transformers.models.qwen3.modeling_qwen3 import rotate_half
    S = K.shape[2]
    pos = (positions.to(K.device) - T - int(delta)).view(1, S)
    cos, sin = reader.base_model.model.rotary_emb(K, pos)
    cos, sin = cos.unsqueeze(1).to(K.dtype), sin.unsqueeze(1).to(K.dtype)
    return K * cos + rotate_half(K) * sin


def native_memories(reader: GatedLatentReader, encode: Callable[[str], list[int]], pair: SwapPair, keep_slots: int,
                    checkpoint: Callable[[str], None] | None = None
                    ) -> tuple[dict[str, dict[str, LatentMemoryInput]], dict[str, Any]]:
    """Donor pre-RoPE K/V of both worlds under every NATIVE_SELECTIONS mode, from ONE capture per world.

    independent: each world's top-`keep_slots` positions by its OWN mean V-norm salience (_select_world_positions),
                 so world A's selection never depends on world B's activations (the promotion arm).
    fixed:       content-blind evenly spaced positions, identical in A and B (the fixed-position control).
    joint_ab:    identical positions by joint (A+B) V-norm salience: a symmetric diagnostic that sees both
                 counterfactual worlds, which an independently maintained snapshot cannot, so it never promotes.
    One batch_size=1 trunk pass per world; position telemetry is bulk-copied once (no per-token GPU-CPU syncs).
    Returns ({selection: {world: memory}}, info) with info["selections"][selection]["positions"][world].
    """
    dev = next(reader.base_model.parameters()).device
    ids = {w: _ids(encode, pair.world_text(w), dev) for w in ("A", "B")}
    full = {}
    for w in ("A", "B"):
        if checkpoint is not None:
            checkpoint(f"native_capture_{pair.family}_{w}")
        full[w] = extract_attached_prerope_kv(reader, ids[w], keep_slots=None)[0]
    T = ids["A"].shape[1]
    if T > keep_slots:
        sal = torch.stack([v.float().norm(dim=-1).mean(1)[0] for w in ("A", "B") for _k, v in full[w].values()])
        joint = torch.sort(torch.topk(sal.mean(0), keep_slots).indices).values.cpu()
        indep = {w: _select_world_positions(full[w], T, keep_slots, sink_tokens=0) for w in ("A", "B")}
        fixed = torch.linspace(0, T - 1, keep_slots).round().long()  # step >= 1: strictly increasing, unique
    else:
        joint = fixed = torch.arange(T, dtype=torch.long)
        indep = {w: joint for w in ("A", "B")}
    picks = {"independent": indep, "fixed": {w: fixed for w in ("A", "B")}, "joint_ab": {w: joint for w in ("A", "B")}}
    diff = (ids["A"][0] != ids["B"][0]).nonzero().squeeze(1).cpu()
    mems: dict[str, dict[str, LatentMemoryInput]] = {}
    info: dict[str, Any] = {"diff_positions": diff.tolist(), "n_tokens": int(T), "selections": {}}
    for sel, pos in picks.items():
        idx = {w: pos[w].to(dev) for w in ("A", "B")}
        mems[sel] = {w: LatentMemoryInput(native_kv={l: (k[:, :, idx[w]].contiguous(), v[:, :, idx[w]].contiguous())
                                                     for l, (k, v) in full[w].items()}) for w in ("A", "B")}
        info["selections"][sel] = {"positions": {w: pos[w].tolist() for w in ("A", "B")},
                                   "diff_covered": bool(all(torch.isin(diff, pos[w]).all() for w in ("A", "B")))}
    return mems, info


def rope_shifted_memories(reader: GatedLatentReader, mems: dict[str, LatentMemoryInput],
                          positions: dict[str, Sequence[int]], n_tokens: int, rope_delta: int
                          ) -> dict[str, LatentMemoryInput]:
    """Diagnostic arm from the already-captured (K, V): RoPE-rotate K only, zero extra donor forwards."""
    pos = {w: torch.tensor(positions[w], dtype=torch.long) for w in mems}
    return {w: LatentMemoryInput(native_kv={l: (_rope_shift(reader, k, pos[w], n_tokens, rope_delta), v)
                                            for l, (k, v) in m.native_kv.items()}) for w, m in mems.items()}


def ridge_memories(encode_vecs: Callable[[list[str]], np.ndarray], pair: SwapPair) -> dict[str, LatentMemoryInput]:
    return {w: LatentMemoryInput(global_slots=torch.as_tensor(encode_vecs(pair.sentences(w)), dtype=torch.float32))
            for w in ("A", "B")}


def precompute_text_vectors(encode_vecs: Callable[[list[str]], np.ndarray], pairs: Sequence[SwapPair]
                            ) -> tuple[Callable[[list[str]], np.ndarray], int]:
    """Encode every unique text the protocol embeds (calibration + both worlds' sentences) in one pass.

    Returns (lookup, n_unique); lookup raises KeyError on any text not precomputed, so the encoder can be
    freed before the donor model loads.
    """
    texts = sorted(set(calibration_sentences(pairs)) | {s for p in pairs for w in ("A", "B") for s in p.sentences(w)})
    M = np.asarray(encode_vecs(texts), dtype=np.float32)
    if M.shape[0] != len(texts):
        raise ValueError(f"encoder returned {M.shape[0]} vectors for {len(texts)} texts")
    table = {t: M[i] for i, t in enumerate(texts)}
    return (lambda batch: np.stack([table[t] for t in batch])), len(texts)


def calibration_sentences(pairs: Sequence[SwapPair]) -> list[str]:
    """Calibration-family sentences only (both worlds, calib_fill variants, distractors)."""
    out: list[str] = []
    for p in pairs:
        if p.split != "calib":
            continue
        out += [p.template.format(X=s) for s in (p.slot_a, p.slot_b, *p.calib_fill)] + [p.distractor]
    return out


def fit_ridge_bridge(reader: GatedLatentReader, encode: Callable[[str], list[int]],
                     encode_vecs: Callable[[list[str]], np.ndarray], pairs: Sequence[SwapPair],
                     ridge_lambda: float, checkpoint: Callable[[str], None] | None = None) -> dict[str, Any]:
    texts = calibration_sentences(pairs)
    toks = [encode(t) for t in texts]
    T, pad = max(map(len, toks)), 0
    ids = torch.tensor([t + [pad] * (T - len(t)) for t in toks], dtype=torch.long)
    mask = torch.tensor([[1] * len(t) + [0] * (T - len(t)) for t in toks], dtype=torch.long)
    D = torch.as_tensor(encode_vecs(texts), dtype=torch.float32)
    diags = fit_wsp_bridge(reader, D, ids, mask, ridge_lambda=ridge_lambda, batch_size=1, checkpoint=checkpoint)
    return {"n_calib_texts": len(texts), "D": D, "layers": {str(l): d for l, d in diags.items()}}


@torch.no_grad()
def install_random_bridge(reader: GatedLatentReader, D: torch.Tensor, seed: int = 0) -> dict[int, tuple]:
    """Scale-matched random bridge with the fitted bridge's mean output preserved; returns saved weights."""
    saved = {}
    D64 = D.detach().to(device="cpu", dtype=torch.float64)
    mu = D64.mean(0)
    Xc = D64 - mu
    for i, l in enumerate(reader.attach_layers):
        br = reader.adapters[str(l)].bridge
        saved[l] = (br.weight.detach().clone(), br.bias.detach().clone())
        W = br.weight.detach().double().cpu()
        b = br.bias.detach().double().cpu()
        R = torch.randn(W.shape, generator=torch.Generator().manual_seed(seed + i), dtype=torch.float64)
        scale = (Xc @ W.T).norm(dim=-1).mean() / (Xc @ R.T).norm(dim=-1).mean().clamp_min(1e-30)
        R_scaled = R * scale
        # Match both centered output scale and the trained bridge's mean output. Keeping b unchanged
        # would shift the random control by (R_scaled - W) @ mean(D), confounding the comparison.
        b_random = b + (W - R_scaled) @ mu
        br.weight.copy_(R_scaled.to(br.weight))
        br.bias.copy_(b_random.to(br.bias))
    return saved


@torch.no_grad()
def restore_bridge(reader: GatedLatentReader, saved: dict[int, tuple]) -> None:
    for l, (w, b) in saved.items():
        br = reader.adapters[str(l)].bridge
        br.weight.copy_(w)
        br.bias.copy_(b)


def run_protocol(reader: GatedLatentReader, encode: Callable[[str], list[int]],
                 encode_vecs: Callable[[list[str]], np.ndarray], pairs: Sequence[SwapPair], *,
                 keep_slots: int = 16, ridge_lambda: float = 1e-2, gate_grid: Sequence[float] = GATE_GRID,
                 null_grid: Sequence[float] = NULL_GRID, rope_delta: int | None = None,
                 runtime: _Runtime | None = None, check_schema: bool = True) -> dict[str, Any]:
    """Steps 1-3 on an already-built reader (use_null_slot=True); batch_size=1 throughout."""
    rt = runtime or _Runtime("cpu")
    dev = next(reader.base_model.parameters()).device
    calib = [p for p in pairs if p.split == "calib"]
    held = [p for p in pairs if p.split == "heldout"]
    tid = {p.family: (encode(p.ans_a)[0], encode(p.ans_b)[0]) for p in pairs}
    out: dict[str, Any] = {"validation": validate_pairs(pairs, encode) if check_schema else None}

    # Step 1: oracle text with the frozen base model (memory=None is the donor exactly).
    with rt.burst():
        solved = {}
        for p in pairs:
            rt.checkpoint(f"oracle_{p.family}_A")
            dA = _delta(reader, _ids(encode, p.oracle_prompt("A"), dev), None, *tid[p.family])
            rt.checkpoint(f"oracle_{p.family}_B")
            dB = _delta(reader, _ids(encode, p.oracle_prompt("B"), dev), None, *tid[p.family])
            solved[p.family] = {"delta_a": dA, "delta_b": dB, "solved": dA > 0 > dB}
            rt.breathe()
    held_solved = int(sum(solved[p.family]["solved"] for p in held))
    out["oracle_text"] = {"solved_frac_all": float(np.mean([v["solved"] for v in solved.values()])),
                          "oracle_two_choice_solvability": {"solved": held_solved, "n": len(held),
                                                            "required": f"{ORACLE_MIN_HELDOUT}/{ORACLE_N_HELDOUT}",
                                                            "passed": oracle_gate_ok(held_solved, len(held))},
                          "per_pair": solved}

    # Step 2: ridge bridge on calibration sentences only, then per-arm scalar tuning on calib pairs.
    with rt.burst():
        fit = fit_ridge_bridge(reader, encode, encode_vecs, pairs, ridge_lambda, checkpoint=rt.breathe)
        D_calib = fit.pop("D")
        out["ridge_fit"] = fit
        # native_kv (tuned, promoted, shuffled) uses independent per-world selection only; the fixed-position
        # control and the joint A+B diagnostic reuse the same capture and the frozen native_kv scalars.
        mem: dict[str, dict[str, dict[str, LatentMemoryInput]]] = {
            "native_kv": {}, "native_kv_fixed": {}, "native_kv_joint_ab": {}, "ridge_512d": {}}
        out["native_positions"] = {}
        for p in pairs:
            by_sel, out["native_positions"][p.family] = native_memories(reader, encode, p, keep_slots,
                                                                        checkpoint=rt.checkpoint)
            mem["native_kv"][p.family] = by_sel["independent"]
            mem["native_kv_fixed"][p.family] = by_sel["fixed"]
            mem["native_kv_joint_ab"][p.family] = by_sel["joint_ab"]
            mem["ridge_512d"][p.family] = ridge_memories(encode_vecs, p)
            rt.breathe()
        prompts = {p.family: _ids(encode, p.memory_prompt(), dev) for p in pairs}

        def deltas(arm_mem: dict[str, dict[str, LatentMemoryInput]], group: Sequence[SwapPair]):
            dA, dB = [], []
            for p in group:
                rt.checkpoint(f"deltas_{p.family}_A")
                dA.append(_delta(reader, prompts[p.family], arm_mem[p.family]["A"], *tid[p.family]))
                rt.checkpoint(f"deltas_{p.family}_B")
                dB.append(_delta(reader, prompts[p.family], arm_mem[p.family]["B"], *tid[p.family]))
                rt.breathe()
            return dA, dB

        tuned: dict[str, dict[str, Any]] = {}
        for arm in ("native_kv", "ridge_512d"):
            best = None
            for g in gate_grid:
                for n in null_grid:
                    _set_scalars(reader, g, n)
                    s = score_arm(*deltas(mem[arm], calib))
                    key = (s["flips"], s["mean_margin_shift"])
                    if best is None or key > best[0]:
                        best = (key, {"gate": g, "null_logit": n, "calib_flips": s["flips"],
                                      "calib_margin": s["mean_margin_shift"]})
            tuned[arm] = best[1]
        tuned["native_kv"]["selection"] = NATIVE_SELECTION_LABEL["independent"]
        out["tuned"] = tuned

    # Step 3: held-out evaluation with frozen scalars.
    shuffle = shuffled_memory_map([p.family for p in held])
    with rt.burst():
        arms: dict[str, dict[str, Any]] = {}
        d0 = []
        for p in held:
            rt.checkpoint(f"memory_none_{p.family}")
            d0.append(_delta(reader, prompts[p.family], None, *tid[p.family]))
            rt.breathe()
        arms["memory_none"] = score_arm(d0, d0)
        for arm in ("native_kv", "ridge_512d"):
            _set_scalars(reader, tuned[arm]["gate"], tuned[arm]["null_logit"])
            sel = {"selection": NATIVE_SELECTION_LABEL["independent"]} if arm == "native_kv" else {}
            dA, dB = deltas(mem[arm], held)
            arms[f"{arm}_matched"] = {**score_arm(dA, dB), **sel}
            arms[f"{arm}_swapped"] = {**score_arm(dB, dA), "derived_from": f"{arm}_matched", **sel}
            if shuffle:  # independent control: real forwards, each pair read with another pair's memories
                smem = {f: mem[arm][src] for f, src in shuffle.items()}
                arms[f"{arm}_shuffled_memory"] = {**score_arm(*deltas(smem, held)), "shuffle_map": dict(shuffle), **sel}
            if arm == "native_kv":  # same frozen scalars, other selections of the same capture
                arms["native_kv_fixed_position_control"] = {**score_arm(*deltas(mem["native_kv_fixed"], held)),
                                                            "selection": NATIVE_SELECTION_LABEL["fixed"]}
                arms["native_kv_joint_ab_diag"] = {**score_arm(*deltas(mem["native_kv_joint_ab"], held)),
                                                   "selection": NATIVE_SELECTION_LABEL["joint_ab"],
                                                   "diagnostic_only": True}
        _set_scalars(reader, tuned["ridge_512d"]["gate"], tuned["ridge_512d"]["null_logit"])
        saved = install_random_bridge(reader, D_calib)
        try:
            arms["random_bridge_control"] = score_arm(*deltas(mem["ridge_512d"], held))
        finally:
            restore_bridge(reader, saved)
        if rope_delta is not None:
            _set_scalars(reader, tuned["native_kv"]["gate"], tuned["native_kv"]["null_logit"])
            npos = out["native_positions"]
            rmem = {p.family: rope_shifted_memories(reader, mem["native_kv_joint_ab"][p.family],
                                                    npos[p.family]["selections"]["joint_ab"]["positions"],
                                                    npos[p.family]["n_tokens"], rope_delta) for p in held}
            arms[f"native_kv_joint_ab_rope{int(rope_delta)}_diag"] = {
                **score_arm(*deltas(rmem, held)), "selection": NATIVE_SELECTION_LABEL["joint_ab"],
                "diagnostic_only": True}
    out["arms"] = arms
    out["heldout_diff_coverage"] = {sel: float(np.mean([out["native_positions"][p.family]["selections"][sel]
                                                        ["diff_covered"] for p in held]))
                                    for sel in NATIVE_SELECTION_LABEL}
    out["verdict"] = verdict(arms, held_solved, len(held), heldout_families=[p.family for p in held])
    return out


# --------------------------------------------------------------------------- smoke (tiny synthetic, CPU)


class WordHashTokenizer:
    """Deterministic word-level toy tokenizer (" word" / punctuation / newline -> id in [3, vocab))."""

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = int(vocab_size)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        import hashlib
        return [3 + int.from_bytes(hashlib.md5(t.encode()).digest()[:4], "little") % (self.vocab_size - 3)
                for t in re.findall(r" ?[A-Za-z0-9]+|[^\sA-Za-z0-9]|\n", text)]


def run_smoke_tiny() -> dict[str, Any]:
    """Pair schema + disjointness + scoring math + the full protocol on a tiny synthetic Qwen3 (CPU, <2 s)."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from atlas.embed import HashingEncoder

    t0 = time.perf_counter()
    torch.manual_seed(0)
    vocab = 4096
    cfg = Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, vocab_size=vocab, max_position_embeddings=128,
                      pad_token_id=0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False)
    reader = GatedLatentReader(Qwen3ForCausalLM(cfg).eval(), d_atlas=32, attach_layers=(1, 2),
                               use_null_slot=True).eval()
    tok = WordHashTokenizer(vocab)
    enc = HashingEncoder(dim=32)
    calib = [p for p in PAIRS if p.split == "calib"][:2]
    held = [p for p in PAIRS if p.split == "heldout"][:3]
    vecs, _n = precompute_text_vectors(lambda texts: enc.encode_queries(list(texts)), calib + held)
    res = run_protocol(reader, tok.encode, vecs, calib + held, keep_slots=8, gate_grid=(0.5, 2.0),
                       null_grid=(0.0, 4.0), rope_delta=4, check_schema=False)  # subset: schema checked below
    res["validation"] = validate_pairs(PAIRS, tok.encode)
    res["seconds"] = time.perf_counter() - t0
    return res


# --------------------------------------------------------------------------- joint-attention ladder


def split_prefix_suffix(encode: Callable[[str], list[int]], pair: SwapPair, world: str) -> tuple[list[int], list[int]]:
    """Token-exact split of the oracle prompt after the world sentence: prefix + suffix == oracle_ids.

    The oracle prompt is tokenized once; prefix = encode(world_text + "\n") (else encode(world_text)) only if it is a
    token-exact head of the oracle ids. The suffix is sliced, never re-tokenized.
    """
    full = encode(pair.oracle_prompt(world))
    for head in (pair.world_text(world) + "\n", pair.world_text(world)):
        pre = encode(head)
        if 0 < len(pre) < len(full) and full[:len(pre)] == pre:
            return pre, full[len(pre):]
    raise ValueError(f"{pair.family}/{world}: no token-exact world/question boundary in the oracle prompt")


def slicing_report(encode: Callable[[str], list[int]], pairs: Sequence[SwapPair]) -> dict[str, Any]:
    """Split every world of every pair; counts token-exact splits and checks suffix_A == suffix_B, |prefix_A| == |prefix_B|."""
    ok, problems = 0, []
    for p in pairs:
        try:
            (pa, sa), (pb, sb) = split_prefix_suffix(encode, p, "A"), split_prefix_suffix(encode, p, "B")
        except ValueError as exc:
            problems.append(str(exc))
            continue
        ok += int(pa + sa == encode(p.oracle_prompt("A"))) + int(pb + sb == encode(p.oracle_prompt("B")))
        if sa != sb:
            problems.append(f"{p.family}: suffix_ids differ between worlds")
        if len(pa) != len(pb):
            problems.append(f"{p.family}: prefix lengths differ {len(pa)} vs {len(pb)}")
    return {"n_exact": ok, "n": 2 * len(pairs), "problems": problems}


_MID5 = {28: (7, 11, 15, 19, 23), 36: (9, 14, 19, 24, 29)}
LADDER_BANDS = ("half", "xi4", "mid5", "late5", "late10", "late14")


def _layer_bands(n_layers: int) -> dict[str, tuple[int, ...]]:
    """Deterministic layer bands (sorted, unique, non-empty): half, xi4, spaced mid5, late5, late10, late14."""
    L = int(n_layers)
    if L < 1:
        raise ValueError(f"n_layers must be >= 1, got {L}")
    mid5 = _MID5.get(L) or tuple(sorted({min(L - 1, max(0, int(round(x)))) for x in np.linspace(L * 0.25, L * 0.82, 5)}))
    late = lambda n: tuple(range(max(0, L - n), L))
    return {"half": tuple(range(0, L, 2)), "xi4": tuple(range(3, L, 4)) if L >= 4 else (0,), "mid5": mid5,
            "late5": late(5), "late10": late(10), "late14": late(14)}


def _last_logits(reader: GatedLatentReader, ids: torch.Tensor, memory: Any, **kw: Any) -> torch.Tensor:
    """Last-position logits row in the donor dtype (no full-vocab FP32 copy); the ladder's only forward entry."""
    return reader(input_ids=ids, memory=memory, use_cache=False, logits_to_keep=1, **kw).logits[0, -1]


def _delta_of(logits: torch.Tensor, a_id: int, b_id: int) -> float:
    """logit[a] - logit[b] in FP32 (== log P(a) - log P(b); no full-vocab log_softmax)."""
    return float(logits[a_id].float() - logits[b_id].float())


def _check_equiv_tol(tol: Any) -> float:
    """Rung-1 tolerance must be a finite float > 0 (inf / nan / <= 0 would void or invert the gate)."""
    t = float(tol)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"equiv_tol must be finite and > 0, got {tol!r}")
    return t


def _sign(x: float) -> int:
    """3-way sign: -1 / 0 / +1 (zero is its own class: 0 vs negative is a mismatch)."""
    return int(x > 0) - int(x < 0)


def _rung1_row(ref: torch.Tensor, got: torch.Tensor, a_id: int, b_id: int) -> dict[str, Any]:
    """One (oracle, joint) logit pair -> deltas, max |logit diff| (FP32) and a finiteness flag over both tensors."""
    ref, got = ref.float(), got.float()
    d0, d1 = _delta_of(ref, a_id, b_id), _delta_of(got, a_id, b_id)
    finite = bool((torch.isfinite(ref).all() & torch.isfinite(got).all()).item())
    return {"d0": d0, "d1": d1, "logit_err": float((got - ref).abs().max()), "finite": finite}


def _rung1_gate(rows: Sequence[dict[str, Any]], tol: float, n_pairs: int) -> dict[str, Any]:
    """Fail-closed Rung-0/1 equivalence: every logit tensor, delta and diff finite, max diff <= tol, 3-way signs equal.

    Maxima use np.max (NaN-propagating), never Python max(), which hides a trailing NaN.
    """
    tol = _check_equiv_tol(tol)
    errs = [r["logit_err"] for r in rows]
    margins = [abs(r["d1"] - r["d0"]) for r in rows]
    finite = all(r["finite"] and all(math.isfinite(r[k]) for k in ("d0", "d1", "logit_err")) for r in rows)
    signs = all(_sign(r["d1"]) == _sign(r["d0"]) for r in rows)
    mx = float(np.max(errs)) if errs else 0.0
    mm = float(np.max(margins)) if margins else 0.0
    return {"n_pairs": int(n_pairs), "max_abs_logit_diff": mx, "max_abs_margin_diff": mm, "all_finite": bool(finite),
            "delta_signs_identical": bool(signs), "passed": bool(finite and signs and mx <= tol)}


def _world_salience(full_kv_world: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    """[T] CPU FP32 mean V-norm over the world's captured layers and KV heads (batch 1; one host copy)."""
    vs = [v for _k, v in full_kv_world.values()]
    if not vs or any(v.shape[0] != 1 for v in vs):
        raise ValueError("salience needs a non-empty batch-1 capture {layer: (K, V)}")
    return torch.stack([v.float().norm(dim=-1).mean(1)[0] for v in vs]).mean(0).cpu()


def _select_world_positions(full_kv_world: dict[int, tuple[torch.Tensor, torch.Tensor]], n_tokens: int, k: int, *,
                            sink_tokens: int, salience: torch.Tensor | None = None) -> torch.Tensor:
    """Standalone per-world top-k positions (depend ONLY on this world's K/V): sorted ascending CPU long [min(k, n)].

    Positions [0, sink_tokens) are always kept inside the k budget; the remaining k - sink slots are the
    non-sink positions [sink_tokens, n_tokens) with the highest mean V-norm (stable: earlier wins an exact tie).
    `salience` may pass a precomputed _world_salience(full_kv_world).
    """
    n, k, s = int(n_tokens), int(k), int(sink_tokens)
    if n < 1 or k < 1 or s < 0:
        raise ValueError(f"need n_tokens >= 1, k >= 1, sink_tokens >= 0; got {n}, {k}, {s}")
    k = min(k, n)
    s = min(s, k)
    sal = (_world_salience(full_kv_world) if salience is None else salience.float().cpu())[:n]
    if sal.numel() != n:
        raise ValueError(f"salience covers {sal.numel()} positions, need {n}")
    rest = torch.argsort(sal[s:], descending=True, stable=True)[:k - s] + s
    return torch.sort(torch.cat([torch.arange(s, dtype=torch.long), rest.long()])).values


def _joint_memory(kv: dict[int, tuple[torch.Tensor, torch.Tensor]], prefix_len: int, layers: Sequence[int],
                  positions: torch.Tensor | None = None, *, zero_v_sink: bool = False) -> LatentMemoryInput:
    """Native-KV joint memory on `layers`; positions (sorted long, CPU) select slots, prefix_len stays the full M.

    zero_v_sink zeroes V at the retained position-0 slot (slot 0) on a private copy while K stays intact.
    """
    if positions is None:
        positions = torch.arange(prefix_len, dtype=torch.long)
        sel = {l: kv[l] for l in layers}
    else:
        idx = positions.to(next(iter(kv.values()))[0].device)
        sel = {l: (kv[l][0][:, :, idx].contiguous(), kv[l][1][:, :, idx].contiguous()) for l in layers}
    if zero_v_sink:
        if int(positions[0]) != 0:
            raise ValueError("zero_v_sink needs position 0 retained as slot 0")
        sel = {l: (k, v.clone()) for l, (k, v) in sel.items()}  # never mutate a shared capture
        for _k, v in sel.values():
            v[:, :, 0, :] = 0.0
    return LatentMemoryInput(native_kv=sel, slot_positions=positions, prefix_len=int(prefix_len))


def _rung_report(deltas: dict[str, dict[str, tuple[float, float]]], pairs: Sequence[SwapPair], **extra: Any
                 ) -> dict[str, Any]:
    """Per-split score_arm (calib reported, heldout primary) + derived swapped control."""
    out: dict[str, Any] = dict(extra)
    for split in ("calib", "heldout"):
        group = [p for p in pairs if p.split == split and p.family in deltas]
        if not group:
            continue
        dA = [deltas[p.family]["A"] for p in group]
        dB = [deltas[p.family]["B"] for p in group]
        s = score_arm(dA, dB)
        s["meets_swap_rule"] = bool(s["flips"] >= min_significant_flips(s["n"]) and s["mean_margin_shift"] > 0
                                    and s["paired_acc"] > 0.0)
        out[split] = s
        out[f"{split}_swapped"] = {**score_arm(dB, dA), "derived_from": split}
    return out


def _ladder_plan(k_hi: int, k_lo: int) -> list[tuple[str, str, str, str, bool]]:
    """Pass-2 rungs: (name, reader 'rot'|'none', layer set, selection, zero_v_sink)."""
    return ([("joint_all_full_unrotated_mem_k", "none", "all", "full", False),
             ("joint_all_drop_pos0_only", "rot", "all", "drop_pos0", False),
             ("joint_all_drop_one_nonsink", "rot", "all", "drop_one_nonsink", False),
             (f"joint_all_k{k_hi}_sink1_rope", "rot", "all", f"k{k_hi}_sink1", False),
             (f"joint_all_k{k_hi}_nosink_rope", "rot", "all", f"k{k_hi}_nosink", False),
             (f"joint_all_k{k_hi}_zeroV_sink_rope", "rot", "all", f"k{k_hi}_sink1", True),
             (f"joint_all_k{k_lo}_sink1_rope", "rot", "all", f"k{k_lo}_sink1", False)]
            + [(f"joint_{b}_k{k_hi}_sink1_rope", "rot", b, f"k{k_hi}_sink1", False) for b in LADDER_BANDS])


@torch.no_grad()
def run_ladder(base: torch.nn.Module, encode: Callable[[str], list[int]], pairs: Sequence[SwapPair], *,
               ks: Sequence[int] = LADDER_KS, equiv_tol: float | None = None, runtime: _Runtime | None = None,
               frame_diag_pairs: int = 2) -> dict[str, Any]:
    """Two-pass streaming ladder (see module docstring) on a frozen donor; batch_size=1, use_cache=False, native KV.

    At most ONE pair's captures are alive at a time: each pair runs in a scoped helper that returns only floats /
    lists and drops its K/V before the next pair. Pass 1 (rungs 0 + 1 + frame diagnostic) gates Pass 2 (rungs 2-4),
    which re-captures each pair. Every reader's hooks are removed on any exit (ExitStack), watchdog aborts included.
    """
    rt = runtime or _Runtime("cpu")
    L = int(base.config.num_hidden_layers)
    dev = next(base.parameters()).device
    dtype = next(base.parameters()).dtype
    tol = _check_equiv_tol(equiv_tol if equiv_tol is not None
                           else LADDER_TOL["float32" if dtype == torch.float32 else "other"])
    ks = tuple(int(k) for k in ks)
    if len(ks) != 2 or ks[1] < 1 or ks[0] <= ks[1]:
        raise ValueError(f"ks must be (k_hi, k_lo) with k_hi > k_lo >= 1, got {ks}")
    k_hi, k_lo = ks
    pairs = sorted(pairs, key=lambda p: p.split != "calib")  # calibration first, then held-out
    tid = {p.family: (encode(p.ans_a)[0], encode(p.ans_b)[0]) for p in pairs}
    split = {p.family: {w: split_prefix_suffix(encode, p, w) for w in ("A", "B")} for p in pairs}
    out: dict[str, Any] = {"mode": "ladder", "slicing": slicing_report(encode, pairs), "rungs": {}}
    if out["slicing"]["problems"] or out["slicing"]["n_exact"] != out["slicing"]["n"]:
        raise ValueError(f"token-exact slicing failed: {out['slicing']}")
    all_layers = tuple(range(L))
    sets = {"all": all_layers, **_layer_bands(L)}
    as_ids = lambda toks: torch.tensor([toks], dtype=torch.long, device=dev)

    def capture(reader: GatedLatentReader, fam: str, w: str) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], int]:
        rt.checkpoint(f"capture_{fam}_{w}")
        kv, M, _sel = extract_attached_prerope_kv(reader, as_ids(split[fam][w][0]), keep_slots=None, with_prefix_len=True)
        return kv, M

    calib = [p for p in pairs if p.split == "calib"]
    held = [p for p in pairs if p.split == "heldout"]
    diag_fams = {p.family for p in calib[:max(0, int(frame_diag_pairs))]}

    with contextlib.ExitStack() as installed:
        with rt.burst():  # the adapters allocate on the donor's device: built inside the burst
            rot = GatedLatentReader(base, d_atlas=LADDER_D_ATLAS, attach_layers=all_layers, attachment_mode="joint",
                                    memory_rope_mode="negative", fixed_joint_bias=0.0).eval()
            installed.callback(rot.remove_hooks)

        # ---- Pass 1: rungs 0 + 1 (+ frame diagnostic on the first calib pairs), one pair alive at a time.
        def pass1_pair(p: SwapPair) -> dict[str, Any]:
            fam, res = p.family, {"rows": [], "frame": []}
            for w in ("A", "B"):
                pre, suf = split[fam][w]
                full = as_ids(pre + suf)
                rt.checkpoint(f"rung0_{fam}_{w}")
                ref = _last_logits(rot, full, None)
                kv, M = capture(rot, fam, w)
                mem = _joint_memory(kv, M, all_layers)
                rt.checkpoint(f"rung1_{fam}_{w}")
                got = _last_logits(rot, as_ids(suf), mem)
                res["rows"].append(_rung1_row(ref, got, *tid[fam]))
                if fam in diag_fams:  # coordinate frame: oracle text re-run at positions [-M .. T-1]
                    pid = (torch.arange(full.shape[1], device=dev) - M).unsqueeze(0)
                    rt.checkpoint(f"frame_shifted_{fam}_{w}")
                    shifted = _last_logits(rot, full, None, position_ids=pid).float()
                    res["frame"].append({"family": fam, "world": w,
                                         "shifted_vs_oracle": float((shifted - ref.float()).abs().max()),
                                         "shifted_vs_joint": float((shifted - got.float()).abs().max()),
                                         "joint_vs_oracle": float((got.float() - ref.float()).abs().max())})
            return res  # kv / mem / logits die with this frame

        d0: dict[str, dict[str, float]] = {}
        d1: dict[str, dict[str, float]] = {}
        rows: dict[str, list[dict[str, Any]]] = {"calib": [], "heldout": []}
        frame: list[dict[str, Any]] = []
        for p in pairs:
            rt.check_ram()
            with rt.burst():
                r = pass1_pair(p)
                rt.breathe(f"pass1_{p.family}")
            rows[p.split] += r["rows"]
            frame += r["frame"]
            d0[p.family] = {w: r["rows"][i]["d0"] for i, w in enumerate(("A", "B"))}
            d1[p.family] = {w: r["rows"][i]["d1"] for i, w in enumerate(("A", "B"))}
        eq: dict[str, Any] = {"calib": _rung1_gate(rows["calib"], tol, len(calib))}
        if frame:
            eq["frame_diagnostic"] = frame
        if held:  # always measured (rung 0 covers every pair); the gate only blocks Pass 2
            eq["heldout"] = _rung1_gate(rows["heldout"], tol, len(held))
        gate_ok = eq["calib"]["passed"] and eq.get("heldout", {"passed": True})["passed"]
        eq["gate"] = {"passed": bool(gate_ok), "tol_max_abs_logit_diff": tol, "dtype": str(dtype),
                      "rule": "calib and heldout: every logit/delta finite, max |logit diff| <= tol and identical "
                              "3-way delta signs (-/0/+) vs oracle_text"}
        out["equivalence"] = eq
        held_solved = int(sum(d0[p.family]["A"] > 0 > d0[p.family]["B"] for p in held))
        out["rungs"]["oracle_text"] = {
            **_rung_report(d0, pairs),
            "oracle_two_choice_solvability": {"solved": held_solved, "n": len(held),
                                              "required": f"{ORACLE_MIN_HELDOUT}/{ORACLE_N_HELDOUT}",
                                              "passed": oracle_gate_ok(held_solved, len(held))},
            "per_pair": {f: {"delta_a": v["A"], "delta_b": v["B"], "solved": v["A"] > 0 > v["B"]} for f, v in d0.items()}}
        out["rungs"]["joint_all_full_rope"] = _rung_report(d1, pairs, attach_layers=list(all_layers), k="full",
                                                           kv_compression_ratio=1.0)
        if not gate_ok:
            out["verdict"] = {"overall": "EQUIVALENCE_FAILED", "reason": "rung-1 gate failed; Pass 2 (rungs 2-4) not run"}
            out["telemetry"] = rt.telemetry()
            return out

        # ---- Pass 2: rungs 2-4, re-capturing one pair at a time.
        with rt.burst():  # the adapters allocate on the donor's device: built inside the burst
            none = GatedLatentReader(base, d_atlas=LADDER_D_ATLAS, attach_layers=all_layers, attachment_mode="joint",
                                     memory_rope_mode="none", fixed_joint_bias=0.0).eval()
            installed.callback(none.remove_hooks)
        readers = {"rot": rot, "none": none}
        plan = _ladder_plan(k_hi, k_lo)

        def pass2_pair(p: SwapPair) -> dict[str, Any]:
            fam = p.family
            pre_a, pre_b = split[fam]["A"][0], split[fam]["B"][0]
            diff = [i for i, (a, b) in enumerate(zip(pre_a, pre_b)) if a != b]
            res: dict[str, Any] = {"deltas": {n: {} for n, *_ in plan}, "kept": {n: [] for n, *_ in plan},
                                   "positions": {"prefix_len": len(pre_a), "diff_positions": diff}}
            for w in ("A", "B"):
                kv, M = capture(rot, fam, w)
                if M < 2:
                    raise ValueError(f"{fam}/{w}: prefix of {M} token(s) leaves no non-sink position")
                sal = _world_salience(kv)  # world w only: never peeks at the other world
                pick = lambda k, s: _select_world_positions(kv, M, k, sink_tokens=s, salience=sal)
                sel = {"full": None, "drop_pos0": torch.arange(1, M, dtype=torch.long),
                       "drop_one_nonsink": pick(M - 1, 1), f"k{k_hi}_sink1": pick(k_hi, 1),
                       f"k{k_hi}_nosink": pick(k_hi, 0), f"k{k_lo}_sink1": pick(k_lo, 1)}
                dropped = sorted(set(range(M)) - set(sel["drop_one_nonsink"].tolist()))
                res["positions"][w] = {"drop_one_nonsink_dropped": dropped[0],
                                       **{s: v.tolist() for s, v in sel.items() if s.startswith("k")},
                                       **{f"diff_covered_{s}": bool(set(diff) <= set(v.tolist()))
                                          for s, v in sel.items() if v is not None}}
                for idx, (name, rd, layers, s, zero_v) in enumerate(plan):
                    mem = _joint_memory(kv, M, sets[layers], sel[s], zero_v_sink=zero_v)
                    rt.checkpoint(f"{name}_{fam}_{w}")  # a watchdog trip stops before the next forward
                    d = _delta_of(_last_logits(readers[rd], as_ids(split[fam][w][1]), mem), *tid[fam])
                    if not math.isfinite(d):
                        raise RuntimeError(f"non-finite margin in rung={name} family={p.family} world={w}: {d}")
                    res["deltas"][name][w] = d
                    res["kept"][name].append(M if sel[s] is None else int(sel[s].numel()))
                    res["prefix_len"] = M
                    del mem
                    if (idx + 1) % 3 == 0:
                        rt.breathe(f"pass2_{fam}_{w}_{idx}")
                rt.breathe(f"pass2_{fam}_{w}_end")
            return res  # this pair's captures die with this frame

        dk: dict[str, dict[str, dict[str, float]]] = {n: {} for n, *_ in plan}
        kept: dict[str, list[int]] = {n: [] for n, *_ in plan}
        M_seen: list[int] = []
        out["positions"] = {}
        for p in pairs:
            rt.check_ram()
            with rt.burst():
                r = pass2_pair(p)
                rt.breathe(f"pass2_{p.family}")
            out["positions"][p.family] = r["positions"]
            M_seen += [r["prefix_len"]] * 2
            for name in dk:
                dk[name][p.family] = r["deltas"][name]
                kept[name] += r["kept"][name]
    mean_M = float(np.mean(M_seen))
    for name, _reader, layers, selection, zero_v in plan:
        mean_kept = float(np.mean(kept[name]))
        out["rungs"][name] = _rung_report(dk[name], pairs, attach_layers=list(sets[layers]), selection=selection,
                                          zero_v_sink=zero_v, mean_kept=mean_kept,
                                          kv_compression_ratio=(L * mean_M) / (len(sets[layers]) * mean_kept))
    cov_keys = [k for k in out["positions"][pairs[0].family]["A"] if k.startswith("diff_covered_")]
    out["heldout_diff_coverage"] = {k[len("diff_covered_"):]: {w: float(np.mean([out["positions"][p.family][w][k]
                                                                                   for p in held]))
                                                               for w in ("A", "B")} if held else None
                                    for k in cov_keys}
    order = ["oracle_text", "joint_all_full_rope"] + [n for n, *_ in plan]
    out["rungs"] = {n: out["rungs"][n] for n in order}
    out["verdict"] = {"overall": "LADDER_COMPLETE",
                      "oracle_gate_passed": out["rungs"]["oracle_text"]["oracle_two_choice_solvability"]["passed"],
                      "rungs_meeting_swap_rule_heldout": [n for n in order[1:]
                                                          if out["rungs"][n].get("heldout", {}).get("meets_swap_rule")],
                      # Diagnostic ladder: the swap rule is directional sensitivity only; no shuffled-memory control
                      # or paired-accuracy floor runs here, so a ladder rung never promotes a reader.
                      "swap_rule_is_directional_only": True, "promote": False}
    out["telemetry"] = rt.telemetry()
    return out


def _tiny_donor(num_layers: int = 4, vocab: int = 4096):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=num_layers, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, vocab_size=vocab, max_position_embeddings=128,
                      pad_token_id=0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False)
    return Qwen3ForCausalLM(cfg).eval()


def run_ladder_smoke_tiny(pairs: Sequence[SwapPair] | None = None) -> dict[str, Any]:
    """Ladder on a tiny synthetic FP32 Qwen3 (CPU) + 48/48 slicing on PAIRS (and the cached Qwen3 tokenizer if present)."""
    t0 = time.perf_counter()
    vocab = 4096
    tok = WordHashTokenizer(vocab)
    res = run_ladder(_tiny_donor(vocab=vocab), tok.encode, PAIRS if pairs is None else pairs, ks=(8, 4))
    res["slicing_all_pairs"] = slicing_report(tok.encode, PAIRS)
    res["qwen_tokenizer_slicing"] = None
    model_dir = _discover("Qwen--Qwen3-1.7B")
    if model_dir is not None:
        try:
            from transformers import AutoTokenizer
            qt = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            res["qwen_tokenizer_slicing"] = slicing_report(lambda t: qt.encode(t, add_special_tokens=False), PAIRS)
        except Exception as exc:  # tokenizer cache incomplete: report, never fail the CPU smoke on it
            res["qwen_tokenizer_slicing"] = {"error": f"{type(exc).__name__}: {exc}"}
    res["seconds"] = time.perf_counter() - t0
    return res


# --------------------------------------------------------------------------- canonical GPU admission


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically replace an internal resumable checkpoint (not a final benchmark receipt)."""
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    try:
        with open(tmp, "x", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def min_free_vram_gb(n_params: int) -> float:
    """5 GB for <= 1.7B-class donors, 10 GB for 4B-class; larger donors are refused."""
    if n_params <= 2.5e9:
        return 5.0
    if n_params <= 4.5e9:
        return 10.0
    raise SystemExit(f"donor has {n_params / 1e9:.1f}B params; this bench only admits <= 4B-class donors")


@contextlib.contextmanager
def gpu_session(task: str) -> Any:
    """Canonical `atlas.gpu_guard.cuda_admission` held for the whole block (exclusive GPU job lock + shared bridge
    lease, claimed at entry before any CPU-heavy work or from_pretrained); yields `admit(n_params) -> gpu_index`.

    admit() requires AC, <= GPU_MAX_START_TEMP_C and the donor's VRAM class free on the admitted (UUID-resolved)
    GPU; call it immediately before the donor moves to CUDA. The caller releases every CUDA reference (gc +
    empty_cache) inside the block; the admission is released only after the block exits, normally or on failure.
    """
    from atlas.gpu_guard import cuda_admission, query_gpu_telemetry

    with cuda_admission("cuda") as gpu_index:
        def admit(n_params: int) -> int:
            need_gb = min_free_vram_gb(n_params)
            t = query_gpu_telemetry(gpu_index=gpu_index)
            free_gb = (t.vram_total_mib - t.vram_used_mib) / 1024.0
            if t.ac_online is not True:
                raise RuntimeError(f"{task}: AC power required before the donor moves to CUDA "
                                   f"(ac_online={t.ac_online})")
            if not t.temp_c <= GPU_MAX_START_TEMP_C:
                raise RuntimeError(f"{task}: GPU {t.temp_c:.1f} C > {GPU_MAX_START_TEMP_C:.0f} C at admission; "
                                   "cool down first")
            if free_gb < need_gb:
                raise RuntimeError(f"{task}: free VRAM {free_gb:.2f} GB < {need_gb:.1f} GB required at admission")
            return gpu_index

        yield admit


def _clear_exc_chain(exc: BaseException) -> None:
    """Clear traceback frames of `exc` and every chained/grouped exception (cause, context, group members)."""
    stack: list[Any] = [exc]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if not isinstance(cur, BaseException) or id(cur) in seen:
            continue
        seen.add(id(cur))
        if cur.__traceback__ is not None:
            try:
                traceback.clear_frames(cur.__traceback__)
            except RuntimeError:
                pass
        stack.extend((cur.__cause__, cur.__context__))
        if isinstance(cur, BaseExceptionGroup):
            stack.extend(cur.exceptions)


# --------------------------------------------------------------------------- CLI


def _discover(repo: str) -> Path | None:
    base = Path.home() / f".cache/huggingface/hub/models--{repo}/snapshots"
    snaps = sorted(p for p in base.iterdir() if p.is_dir()) if base.exists() else []
    return snaps[0] if snaps else None


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", type=Path, default=None, help="local Qwen3 snapshot (default: cached Qwen3-1.7B)")
    ap.add_argument("--encoder-dir", type=Path, default=None,
                    help="local Qwen3-Embedding-0.6B snapshot (default: cached; always runs on CPU)")
    ap.add_argument("--mode", choices=("swap", "ladder"), default="swap",
                    help="swap: Gate-3 content-swap protocol (default); ladder: joint-attention diagnostic ladder")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--keep-slots", type=int, default=16)
    ap.add_argument("--ridge-lambda", type=float, default=1e-2)
    ap.add_argument("--diag-rope-delta", type=int, default=None, help="extra diagnostic native arm with RoPE offset")
    ap.add_argument("--equiv-tol", type=float, default=None,
                    help="ladder rung-1 max |logit diff| tolerance (default 1e-3 FP32, 0.25 otherwise)")
    ap.add_argument("--out", type=Path, default=None,
                    help=f"result JSON (default {DEFAULT_OUT.name} for swap, {DEFAULT_LADDER_OUT.name} for ladder)")
    ap.add_argument("--smoke-tiny", action="store_true", help="tiny synthetic CPU check, no model loads")
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = DEFAULT_LADDER_OUT if args.mode == "ladder" else DEFAULT_OUT

    if args.mode == "ladder":
        if not args.smoke_tiny:
            args.out = fresh_untracked_output_path(args.out)
        return _main_ladder(args)
    if args.smoke_tiny:
        res = run_smoke_tiny()
        print(json.dumps({"seconds": round(res["seconds"], 3), "validation": res["validation"],
                          "verdict": res["verdict"], "tuned": res["tuned"]}, indent=2))
        return 0
    args.out = fresh_untracked_output_path(args.out)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from atlas.__main__ import _make_qwen_encoder
    from atlas.embed import discover_default_qwen_embedding_snapshot

    model_dir = args.model_dir or _discover("Qwen--Qwen3-1.7B")
    enc_dir = args.encoder_dir or discover_default_qwen_embedding_snapshot()
    if model_dir is None or enc_dir is None:
        raise SystemExit("--model-dir and --encoder-dir are required (no cached default found)")
    if "qwen3-embedding-0.6b" not in str(enc_dir).lower():
        raise SystemExit(f"encoder must be a local Qwen3-Embedding-0.6B snapshot, got {enc_dir}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is unavailable")
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    report = validate_pairs(PAIRS, encode)
    if report["token_problems"]:
        raise SystemExit("pair tokenization problems:\n  " + "\n  ".join(report["token_problems"]))

    session = (gpu_session(f"Gate-3 gated reader swap bench ({Path(model_dir).parent.parent.name})")
               if args.device == "cuda" else contextlib.nullcontext(None))
    with session as admit:
        # Every sentence vector on CPU first; the encoder is freed before the donor loads (never two models).
        encoder = _make_qwen_encoder(Path(enc_dir), ENCODER_DIM, "cpu")
        try:
            vecs, n_texts = precompute_text_vectors(lambda t: encoder.encode_units(list(t), max_subspans=1)[0], PAIRS)
            encoder_id = encoder.model_id
        finally:
            encoder.close()
            del encoder
            gc.collect()
        dtype = torch.bfloat16 if args.device == "cuda" else torch.float32

        def _donor_work() -> dict[str, Any]:
            """All donor/CUDA references live only in this frame (and the frames it calls)."""
            base, host_ram = load_donor_with_headroom(  # fail closed on RAM before AND right after the load
                lambda: AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=dtype,
                                                             local_files_only=True).eval(),
                model_dir, args.device, dtype)
            reader = None
            try:
                n_params = sum(p.numel() for p in base.parameters())
                runtime = _Runtime(args.device, None if admit is None else admit(n_params))
                with runtime.burst():  # the adapters allocate on the donor's device: built inside the burst
                    if args.device == "cuda":
                        base = base.to("cuda")
                    reader = GatedLatentReader(base, d_atlas=ENCODER_DIM, use_null_slot=True).eval()
                t0 = time.perf_counter()
                res = run_protocol(reader, encode, vecs, PAIRS, keep_slots=args.keep_slots,
                                   ridge_lambda=args.ridge_lambda, rope_delta=args.diag_rope_delta, runtime=runtime)
                res["config"] = {"model_dir": str(model_dir), "encoder_dir": str(enc_dir), "encoder_id": encoder_id,
                                 "encoder_device": "cpu", "n_precomputed_texts": n_texts, "device": args.device,
                                 "keep_slots": args.keep_slots, "ridge_lambda": args.ridge_lambda,
                                 "dtype": str(dtype), "n_params": int(n_params), **host_ram,
                                 "attach_layers": list(reader.attach_layers), "seconds": time.perf_counter() - t0}
                return res
            except BaseException as exc:
                # Traceback frames would otherwise pin reader/base/KV tensors through the outer cache release.
                _clear_exc_chain(exc)
                raise
            finally:
                if reader is not None:
                    reader.remove_hooks()
                reader = base = None  # this (still-executing) frame cannot be cleared; drop its refs by hand

        try:
            res = _donor_work()
        finally:
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()  # before the session releases the lease and .gpu_job.lock
    write_text_exclusive(args.out, json.dumps(res, indent=2))
    summary = {k: {m: v[m] for m in ("flips", "anti_flips", "ties", "n", "n_nontie", "p_value_nontie", "p_fixed18",
                                     "paired_acc", "mean_margin_shift")}
               for k, v in res["arms"].items()}
    print(json.dumps({"oracle_two_choice_solvability": res["oracle_text"]["oracle_two_choice_solvability"],
                      "arms": summary, "verdict": res["verdict"], "out": str(args.out)}, indent=2))
    return 0


def _ladder_summary(res: dict[str, Any]) -> dict[str, Any]:
    keys = ("flips", "anti_flips", "ties", "n", "p_value_nontie", "paired_acc", "mean_margin_shift", "meets_swap_rule")
    return {"slicing": res["slicing"], "equivalence": {k: v for k, v in res["equivalence"].items() if k != "frame_diagnostic"},
            "rungs": {name: {"kv_compression_ratio": r.get("kv_compression_ratio"),
                             "heldout": {k: r["heldout"][k] for k in keys} if "heldout" in r else None}
                      for name, r in res["rungs"].items()},
            "heldout_diff_coverage": res.get("heldout_diff_coverage"), "verdict": res["verdict"],
            "telemetry": {k: v for k, v in res.get("telemetry", {}).items() if k != "guard"}}


def _main_ladder(args: argparse.Namespace) -> int:
    """Ladder mode: native KV only, so no encoder is loaded (one model, cooler and faster)."""
    if args.equiv_tol is not None:
        _check_equiv_tol(args.equiv_tol)  # fail closed before any smoke, model load or GPU lease
    if args.smoke_tiny:
        res = run_ladder_smoke_tiny()
        print(json.dumps({"seconds": round(res["seconds"], 3), "slicing_all_pairs": res["slicing_all_pairs"],
                          "qwen_tokenizer_slicing": res["qwen_tokenizer_slicing"], **_ladder_summary(res)}, indent=2))
        return 0
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = args.model_dir or _discover("Qwen--Qwen3-1.7B")
    if model_dir is None:
        raise SystemExit("--model-dir is required (no cached default found)")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is unavailable")
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    report = validate_pairs(PAIRS, encode)
    if report["token_problems"]:
        raise SystemExit("pair tokenization problems:\n  " + "\n  ".join(report["token_problems"]))
    sl = slicing_report(encode, PAIRS)
    if sl["problems"] or sl["n_exact"] != sl["n"]:
        raise SystemExit(f"token-exact prefix/suffix slicing failed: {sl}")
    session = (gpu_session(f"Gate-3 joint ladder ({Path(model_dir).parent.parent.name})")
               if args.device == "cuda" else contextlib.nullcontext(None))
    with session as admit:
        dtype = torch.bfloat16 if args.device == "cuda" else torch.float32

        def _donor_work() -> dict[str, Any]:
            base, host_ram = load_donor_with_headroom(  # fail closed on RAM before AND right after the load
                lambda: AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=dtype,
                                                             local_files_only=True).eval(),
                model_dir, args.device, dtype)
            try:
                n_params = sum(p.numel() for p in base.parameters())
                runtime = _Runtime(args.device, None if admit is None else admit(n_params))
                runtime.peak_host_ram_used_gb = max(host_ram["host_ram_before_load_gb"],
                                                    host_ram["host_ram_after_load_gb"])
                runtime.check_ram()
                backends = LADDER_SDPA_BACKENDS if args.device == "cuda" else None
                if args.device == "cuda":
                    torch.cuda.reset_peak_memory_stats()  # receipt peaks include the startup transfer
                    with runtime.burst():
                        base = base.to("cuda")
                    from torch.nn.attention import SDPBackend, sdpa_kernel
                    sdpa = sdpa_kernel([getattr(SDPBackend, b) for b in backends])  # no math fallback: fail closed
                else:
                    sdpa = contextlib.nullcontext()
                t0 = time.perf_counter()
                with sdpa:
                    if args.device == "cuda":
                        with runtime.burst():
                            _fused_sdpa_preflight(base.config)  # reject an unsupported fused plan before the suite
                    res = run_ladder(base, encode, PAIRS, equiv_tol=args.equiv_tol, runtime=runtime)
                res["config"] = {"model_dir": str(model_dir), "device": args.device, "dtype": str(dtype),
                                 "n_params": int(n_params), "ks": list(LADDER_KS), "validation": report,
                                 "sdpa_backends": None if backends is None else list(backends),
                                 "fixed_joint_bias": 0.0, "seconds": time.perf_counter() - t0}
                return res
            except BaseException as exc:
                _clear_exc_chain(exc)
                raise
            finally:
                base = None  # readers inside run_ladder already restored self_attn.forward

        try:
            res = _donor_work()
        finally:
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()  # before the session releases the lease and .gpu_job.lock
    write_text_exclusive(args.out, json.dumps(res, indent=2))
    print(json.dumps({**_ladder_summary(res), "out": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
