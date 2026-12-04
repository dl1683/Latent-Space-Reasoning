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
       native_kv_matched      donor pre-RoPE K/V of the world text, Delta=0 (no RoPE); identical pinned
                              positions in A and B, chosen by joint A+B V-norm salience (symmetric)
       native_kv_swapped      label-crossed control: world A scored with B's memory and vice versa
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
  INVALID_PAIRS when the step-1 held-out oracle gate fails.

Safety: default --device cpu never touches CUDA or the GPU leases. --device cuda (only after the
mandatory pre-GPU audit) holds data_local/.gpu_job.lock, fails closed on any running peer lease in
_agent_bridge/leases, publishes its own lease (reset to idle only after the donor is released), resolves
the GPU by UUID, and requires AC power, <= 70 C and enough free VRAM (5 GB 1.7B / 10 GB 4B) before the
donor moves to CUDA. It then runs under GpuThermalGuard bursts with batch_size=1 and a 0.15 s checkpoint
breather per pair and per ridge-capture item.

Usage:
  python -m atlas.benchmarks.eval_gated_reader_swap --model-dir <Qwen3 snapshot> [--encoder-dir <Qwen3-Embedding-0.6B snapshot>]
  python -m atlas.benchmarks.eval_gated_reader_swap --smoke-tiny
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from atlas.gated_reader import GatedLatentReader, LatentMemoryInput, extract_attached_prerope_kv, fit_wsp_bridge

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data_local/gate3_gated_reader_swap.json"
ORACLE_MIN_HELDOUT, ORACLE_N_HELDOUT = 16, 18  # oracle_two_choice_solvability gate: >= 16/18 held-out pairs
GATE_GRID = (0.1, 0.25, 0.5, 1.0, 3.0)
NULL_GRID = (-4.0, 0.0, 2.0, 4.0)
PAIR_BREATHER_S = 0.15
ENCODER_DIM = 512
BRIDGE_LEASES = Path(r"C:\Users\devan\Projects\_agent_bridge\leases")
OUR_LEASE = BRIDGE_LEASES / "latent_space_reasoning_gpu.json"
LOCAL_GPU_LOCK = ROOT / "data_local" / ".gpu_job.lock"
BRIDGE_LEASE_MUTEX = BRIDGE_LEASES / ".gpu_lease.lock"
LEASE_MUTEX_TIMEOUT_S = 10.0
GPU_MAX_START_TEMP_C = 70.0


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
    """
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
    """>= 16/18 held-out pairs solved (same ratio on a subset; integer arithmetic, no float rounding)."""
    return n_heldout > 0 and int(solved_heldout) * ORACLE_N_HELDOUT >= ORACLE_MIN_HELDOUT * int(n_heldout)


def verdict(arms: dict[str, dict[str, Any]], oracle_solved_heldout: int, n_heldout: int) -> dict[str, Any]:
    if not oracle_gate_ok(oracle_solved_heldout, n_heldout):
        return {"overall": "INVALID_PAIRS",
                "reason": f"oracle_two_choice_solvability {oracle_solved_heldout}/{n_heldout} held-out "
                          f"< {ORACLE_MIN_HELDOUT}/{ORACLE_N_HELDOUT}"}
    none, rnd = arms["memory_none"], arms["random_bridge_control"]
    per: dict[str, str] = {}
    for name in ("native_kv_matched", "ridge_512d_matched"):
        s = arms[name]
        ok = (s["flips"] >= min_significant_flips(s["n"]) and s["mean_margin_shift"] > 0
              and s["paired_acc"] > none["paired_acc"])
        if name.startswith("ridge"):
            ok = ok and s["flips"] > rnd["flips"] and s["mean_margin_shift"] > rnd["mean_margin_shift"]
        per[name] = "ADVANCE" if ok else "KILL"
    return {"overall": "ADVANCE" if "ADVANCE" in per.values() else "KILL", "per_arm": per,
            "k_star": min_significant_flips(arms["native_kv_matched"]["n"]),
            "advance_rule": "flips >= k_star of fixed n (ties are non-flips)"}


# --------------------------------------------------------------------------- model-side helpers


class _Runtime:
    """Device + optional GPU thermal guard; CPU path never imports or touches CUDA."""

    def __init__(self, device: str, gpu_index: int | None = None) -> None:
        self.device = device
        self.guard = None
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
        if self.guard is not None:
            self.guard.checkpoint(label)
            self.guard.pace(duty_sleep_s=PAIR_BREATHER_S, max_wait_s=60.0)


def _ids(encode: Callable[[str], list[int]], text: str, device: Any) -> torch.Tensor:
    return torch.tensor([encode(text)], dtype=torch.long, device=device)


@torch.no_grad()
def _delta(reader: GatedLatentReader, prompt_ids: torch.Tensor, memory: Any, a_id: int, b_id: int) -> float:
    lp = reader(input_ids=prompt_ids, memory=memory, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    lp = lp.log_softmax(-1)
    return float(lp[a_id] - lp[b_id])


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


def native_memories(reader: GatedLatentReader, encode: Callable[[str], list[int]], pair: SwapPair, keep_slots: int
                    ) -> tuple[dict[str, LatentMemoryInput], dict[str, Any]]:
    """Donor pre-RoPE K/V for both worlds at identical positions picked by joint (A+B) V-norm salience.

    One batch_size=1 trunk pass per world; the pinned positions are symmetric in A and B by construction.
    Position telemetry is bulk-copied once (no per-token GPU-CPU syncs).
    """
    dev = next(reader.base_model.parameters()).device
    ids = {w: _ids(encode, pair.world_text(w), dev) for w in ("A", "B")}
    full = {w: extract_attached_prerope_kv(reader, ids[w], keep_slots=None)[0] for w in ("A", "B")}
    T = ids["A"].shape[1]
    if T > keep_slots:
        sal = torch.stack([v.float().norm(dim=-1).mean(1)[0] for w in ("A", "B") for _k, v in full[w].values()])
        pinned = torch.sort(torch.topk(sal.mean(0), keep_slots).indices).values
    else:
        pinned = torch.arange(T, device=dev)
    diff = (ids["A"][0] != ids["B"][0]).nonzero().squeeze(1)
    mems = {w: LatentMemoryInput(native_kv={l: (k[:, :, pinned].contiguous(), v[:, :, pinned].contiguous())
                                            for l, (k, v) in full[w].items()}) for w in ("A", "B")}
    return mems, {"positions": pinned.tolist(), "diff_positions": diff.tolist(), "n_tokens": int(T),
                  "diff_covered": bool(torch.isin(diff, pinned).all())}


def rope_shifted_memories(reader: GatedLatentReader, mems: dict[str, LatentMemoryInput], info: dict[str, Any],
                          rope_delta: int) -> dict[str, LatentMemoryInput]:
    """Diagnostic arm from the already-captured (K, V): RoPE-rotate K only, zero extra donor forwards."""
    pos = torch.tensor(info["positions"], dtype=torch.long)
    return {w: LatentMemoryInput(native_kv={l: (_rope_shift(reader, k, pos, info["n_tokens"], rope_delta), v)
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
    """Scale-matched random bridge (centered prediction norm matched, fitted bias kept); returns saved weights."""
    saved = {}
    Xc = (D - D.mean(0, keepdim=True)).double()
    for i, l in enumerate(reader.attach_layers):
        br = reader.adapters[str(l)].bridge
        saved[l] = (br.weight.detach().clone(), br.bias.detach().clone())
        W = br.weight.detach().double().cpu()
        R = torch.randn(W.shape, generator=torch.Generator().manual_seed(seed + i), dtype=torch.float64)
        scale = (Xc @ W.T).norm(dim=-1).mean() / (Xc @ R.T).norm(dim=-1).mean().clamp_min(1e-30)
        br.weight.copy_((R * scale).to(br.weight))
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
            dA = _delta(reader, _ids(encode, p.oracle_prompt("A"), dev), None, *tid[p.family])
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
        mem: dict[str, dict[str, dict[str, LatentMemoryInput]]] = {"native_kv": {}, "ridge_512d": {}}
        out["native_positions"] = {}
        for p in pairs:
            mem["native_kv"][p.family], out["native_positions"][p.family] = native_memories(
                reader, encode, p, keep_slots)
            mem["ridge_512d"][p.family] = ridge_memories(encode_vecs, p)
            rt.breathe()
        prompts = {p.family: _ids(encode, p.memory_prompt(), dev) for p in pairs}

        def deltas(arm_mem: dict[str, dict[str, LatentMemoryInput]], group: Sequence[SwapPair]):
            dA, dB = [], []
            for p in group:
                dA.append(_delta(reader, prompts[p.family], arm_mem[p.family]["A"], *tid[p.family]))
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
        out["tuned"] = tuned

    # Step 3: held-out evaluation with frozen scalars.
    with rt.burst():
        arms: dict[str, dict[str, Any]] = {}
        d0 = []
        for p in held:
            d0.append(_delta(reader, prompts[p.family], None, *tid[p.family]))
            rt.breathe()
        arms["memory_none"] = score_arm(d0, d0)
        for arm in ("native_kv", "ridge_512d"):
            _set_scalars(reader, tuned[arm]["gate"], tuned[arm]["null_logit"])
            dA, dB = deltas(mem[arm], held)
            arms[f"{arm}_matched"] = score_arm(dA, dB)
            arms[f"{arm}_swapped"] = {**score_arm(dB, dA), "derived_from": f"{arm}_matched"}
        _set_scalars(reader, tuned["ridge_512d"]["gate"], tuned["ridge_512d"]["null_logit"])
        saved = install_random_bridge(reader, D_calib)
        try:
            arms["random_bridge_control"] = score_arm(*deltas(mem["ridge_512d"], held))
        finally:
            restore_bridge(reader, saved)
        if rope_delta is not None:
            _set_scalars(reader, tuned["native_kv"]["gate"], tuned["native_kv"]["null_logit"])
            rmem = {p.family: rope_shifted_memories(reader, mem["native_kv"][p.family],
                                                    out["native_positions"][p.family], rope_delta) for p in held}
            arms[f"native_kv_matched_rope{int(rope_delta)}_diag"] = score_arm(*deltas(rmem, held))
    out["arms"] = arms
    out["heldout_diff_coverage"] = float(np.mean([out["native_positions"][p.family]["diff_covered"] for p in held]))
    out["verdict"] = verdict(arms, held_solved, len(held))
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


# --------------------------------------------------------------------------- GPU lock + cross-project lease


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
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


@contextlib.contextmanager
def _bridge_lease_mutex() -> Any:
    """Brief OS byte-range lock on the shared lease mutex; held only across check -> publish, never the run."""
    if not BRIDGE_LEASES.is_dir():
        raise RuntimeError(f"bridge lease directory missing (fail-closed): {BRIDGE_LEASES}")
    fd = os.open(str(BRIDGE_LEASE_MUTEX), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        deadline = time.monotonic() + LEASE_MUTEX_TIMEOUT_S
        while True:
            try:
                if os.name == "nt":
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"bridge lease mutex busy for {LEASE_MUTEX_TIMEOUT_S:.0f}s (fail-closed)") from exc
                time.sleep(0.1)
        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _check_peer_leases(owner_token: str | None = None) -> None:
    """Fail closed on a missing/unreadable lease dir, any running peer lease, or our own lease busy/yielding.

    With `owner_token`, our own lease running under that token is ours (post-publish re-verification).
    """
    if not BRIDGE_LEASES.is_dir():
        raise RuntimeError(f"bridge lease directory missing (fail-closed): {BRIDGE_LEASES}")
    for p in sorted(BRIDGE_LEASES.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"unreadable bridge lease {p.name} (fail-closed): {exc}") from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"malformed bridge lease {p.name} (fail-closed)")
        ours_running = (p.name == OUR_LEASE.name and owner_token is not None
                        and data.get("owner_token") == owner_token)
        if data.get("state") == "running" and not ours_running:
            raise RuntimeError(f"GPU lease {p.name} is running ({data.get('task')}); refusing collision")
        if p.name == OUR_LEASE.name and bool(data.get("yield_requested")):
            raise RuntimeError("our bridge lease has yield_requested=true; refusing startup")


def _set_our_lease(state: str, *, owner_token: str, vram_gb: float = 0.0, task: str = "idle") -> None:
    if state == "idle" and OUR_LEASE.exists():
        try:
            cur = json.loads(OUR_LEASE.read_text(encoding="utf-8"))
            if cur.get("state") == "running" and cur.get("owner_token") not in (None, owner_token):
                return  # never clobber another owner's active lease
        except Exception:
            pass
    body: dict[str, Any] = {"agent": "latent-space-reasoning", "state": state, "vram_gb": round(float(vram_gb), 2),
                            "task": task, "updated_at": _utc_now(), "yield_requested": False}
    if state == "running":
        body.update(owner_token=owner_token, pid=os.getpid())
    _atomic_write_text(OUR_LEASE, json.dumps(body, indent=2) + "\n")


def _acquire_local_gpu_lock(owner_token: str) -> None:
    LOCAL_GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCAL_GPU_LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"exclusive local GPU lock already held: {LOCAL_GPU_LOCK}") from exc
    try:
        os.write(fd, json.dumps({"pid": os.getpid(), "owner_token": owner_token, "acquired_at": _utc_now()}).encode())
    finally:
        os.close(fd)


def _release_local_gpu_lock(owner_token: str) -> None:
    try:
        if json.loads(LOCAL_GPU_LOCK.read_text(encoding="utf-8")).get("owner_token") == owner_token:
            LOCAL_GPU_LOCK.unlink(missing_ok=True)
    except Exception:
        pass


def min_free_vram_gb(n_params: int) -> float:
    """5 GB for <= 1.7B-class donors, 10 GB for 4B-class; larger donors are refused."""
    if n_params <= 2.5e9:
        return 5.0
    if n_params <= 4.5e9:
        return 10.0
    raise SystemExit(f"donor has {n_params / 1e9:.1f}B params; this bench only admits <= 4B-class donors")


@contextlib.contextmanager
def gpu_session(task: str) -> Any:
    """Lock + early peer-lease check first (before any CPU-heavy work); yields `admit(n_params) -> gpu_index`.

    admit() re-checks peer leases, publishes our running lease, resolves the GPU by UUID and requires AC,
    <= 70 C and enough free VRAM; call it immediately before the donor moves to CUDA. The caller releases
    every CUDA reference (gc + empty_cache) inside the block; the lease is reset to idle and the lock
    released only after the block exits.
    """
    owner = f"{os.getpid()}:{secrets.token_hex(8)}"
    lease = [False]

    def admit(n_params: int) -> int:
        from atlas.gpu_guard import query_gpu_telemetry, resolve_nvidia_smi_index

        need_gb = min_free_vram_gb(n_params)
        with _bridge_lease_mutex():  # atomic check -> publish -> re-verify; released before any GPU work
            _check_peer_leases()
            _set_our_lease("running", owner_token=owner, vram_gb=need_gb, task=task)
            lease[0] = True
            try:
                _check_peer_leases(owner_token=owner)  # a peer that ignores the mutex may have raced us
            except BaseException:
                _set_our_lease("idle", owner_token=owner)
                lease[0] = False
                raise
        idx = resolve_nvidia_smi_index(0)
        t = query_gpu_telemetry(gpu_index=idx)
        free_gb = (t.vram_total_mib - t.vram_used_mib) / 1024.0
        if t.ac_online is not True:
            raise RuntimeError(f"AC power required before the donor moves to CUDA (ac_online={t.ac_online})")
        if not t.temp_c <= GPU_MAX_START_TEMP_C:
            raise RuntimeError(f"GPU {t.temp_c:.1f} C > {GPU_MAX_START_TEMP_C:.0f} C at admission; cool down first")
        if free_gb < need_gb:
            raise RuntimeError(f"free VRAM {free_gb:.2f} GB < {need_gb:.1f} GB required at admission")
        return idx

    _acquire_local_gpu_lock(owner)
    try:
        _check_peer_leases()  # early: fail before the encoder precompute / donor CPU load
        yield admit
    finally:
        try:
            if lease[0]:
                _set_our_lease("idle", owner_token=owner)
        finally:
            _release_local_gpu_lock(owner)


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
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--keep-slots", type=int, default=16)
    ap.add_argument("--ridge-lambda", type=float, default=1e-2)
    ap.add_argument("--diag-rope-delta", type=int, default=None, help="extra diagnostic native arm with RoPE offset")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--smoke-tiny", action="store_true", help="tiny synthetic CPU check, no model loads")
    args = ap.parse_args(argv)

    if args.smoke_tiny:
        res = run_smoke_tiny()
        print(json.dumps({"seconds": round(res["seconds"], 3), "validation": res["validation"],
                          "verdict": res["verdict"], "tuned": res["tuned"]}, indent=2))
        return 0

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
            base = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=dtype, local_files_only=True).eval()
            reader = None
            try:
                n_params = sum(p.numel() for p in base.parameters())
                runtime = _Runtime(args.device, None if admit is None else admit(n_params))
                if args.device == "cuda":
                    with runtime.burst():
                        base = base.to("cuda")
                reader = GatedLatentReader(base, d_atlas=ENCODER_DIM, use_null_slot=True).eval()
                t0 = time.perf_counter()
                res = run_protocol(reader, encode, vecs, PAIRS, keep_slots=args.keep_slots,
                                   ridge_lambda=args.ridge_lambda, rope_delta=args.diag_rope_delta, runtime=runtime)
                res["config"] = {"model_dir": str(model_dir), "encoder_dir": str(enc_dir), "encoder_id": encoder_id,
                                 "encoder_device": "cpu", "n_precomputed_texts": n_texts, "device": args.device,
                                 "keep_slots": args.keep_slots, "ridge_lambda": args.ridge_lambda,
                                 "dtype": str(dtype), "n_params": int(n_params),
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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    summary = {k: {m: v[m] for m in ("flips", "anti_flips", "ties", "n", "n_nontie", "p_value_nontie", "p_fixed18",
                                     "paired_acc", "mean_margin_shift")}
               for k, v in res["arms"].items()}
    print(json.dumps({"oracle_two_choice_solvability": res["oracle_text"]["oracle_two_choice_solvability"],
                      "arms": summary, "verdict": res["verdict"], "out": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
