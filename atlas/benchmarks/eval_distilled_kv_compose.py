"""Bet A: distilled persistent latent KV (Cartridges-style self-study) vs matched-budget zero-SGD compressed KV on
strict 2-hop composition (Qwen3-1.7B, joint attention over all 28 layers, enable_thinking=False).

Claim under test: M persistent KV slots distilled ONLY from single-hop self-study probes (teacher = the donor reading the
single owning document) support held-out 2-hop composition X -> Y -> Z that a zero-SGD compression of the same corpus to
the same M slots does not.

World (pure Python, deterministic, hashed before screening): 64 fictional pairs over 4 relation families
(lead/office, project/codename-site, vessel/captain-port, protocol/maintainer-lab) with word-disjoint 2-word names.
Doc A_i states X_i -> Y_i (never Z_i), doc B_i states Y_i -> Z_i (never X_i); 128 docs shuffled so A_i / B_i are never
adjacent. Training probes are single-hop only (2 phrasings per hop); held-out: 2 two-hop templates, 1 held-out phrasing
per hop, an explicit-bridge diagnostic (8 pairs) and a matched bridge reassignment check (8 pairs, Y swapped within
family). Edit (16 pairs, Z -> fresh Z') and withdrawal (8 pairs, B doc removed) manifests are frozen in the world.

Memory (all arms share prefix_len = N, the full corpus prefix length, and memory_rope_mode="negative"):
  zero_sgd_normed_logr_negrope  slot 0 = exact pos-0 sink (bias 0); the other N-1 tokens split into M-1 contiguous
                                chunks; FP32 mean K rescaled to the chunk RMS (unscaled below RMS_EPS), mean V,
                                position = round((s + e - 1) / 2) chunk midpoint (Python round, half-to-even),
                                slot_bias = ln(chunk size).
  distilled_kv_slots            the same layout; the M-1 non-sink (K, V) slots are FP32 master parameters initialized
                                from the zero-SGD slots (bitwise-equal logits at step 0) and trained with
                                KL(p_teacher || p_student) over answer+EOS positions (top-64 + exact OTHER bucket).
  distilled_kv_a_only           same recipe on the A-only corpus (A probes only): 2-hop must stay <= 0.05.
  memory_none / full_text_oracle / truncated_text_equal_budget (first M prefix tokens) text controls.

Gates before any verdict: memory=None bitwise vs the base model; uncompressed all-layer native-KV parity on 2 items
(first-token and 4-step teacher-forced max |logit diff| <= PARITY_TOL, greedy match 1.0); step-0 distilled == zero-SGD
logits bitwise; pair qualification (both 2-hop templates: closed-book, A-alone and B-alone EM 0, full-corpus oracle EM 1;
>= 40/64 per world else INVALID_ORACLE). Edit and withdrawal gates are scored on qualifying pairs only (full-manifest
counts logged alongside) and need pre-edit / pre-withdraw EM > 0; withdrawal re-distills on the post-withdrawal corpus
(no withdrawn B_i doc or probe); the bridge-reassignment diagnostic also scores a distill of the reassigned corpus.
Verdict (decide_verdict, M=256 primary, M=64 secondary): INVALID_ORACLE -> ADVANCE -> PIVOT_OBJECTIVE -> INCONCLUSIVE.

Safety: --device cpu never touches CUDA. --device cuda reuses gpu_session (local lock + bridge lease), the 50 GiB host
RAM bound, a fused-only CUDA forward+backward+AdamW SDPA preflight (cuDNN, else pinned EFFICIENT; never MATH; gated on
BF16 relative gradient error <= 0.15 for isolated dQ, dK_mem, dV_mem) whose backend is pinned for training while every
no-grad forward runs fused-only (FLASH / cuDNN / EFFICIENT), thermal (72 / 68 / 76 C) and board-power (140 W -> 110 W)
hysteresis before every burst admission, breathe and optimizer submission, a guard pace before every forward, backward
and optimizer step, a breathe every 4 decode steps, bursts below the guard deadline with breathe() keeping duty <= 70%,
guard halts raised as ThermalAbortError (never a backend fallback), training checkpoints every CKPT_EVERY steps and an
atomic JSON receipt whose resume fails closed on any code / weights / backend / teacher-target drift.

Usage:
  python -m atlas.benchmarks.eval_distilled_kv_compose --smoke-tiny
  python -m atlas.benchmarks.eval_distilled_kv_compose --mode dev --device cuda [--lr 5e-3 --steps 300]
  python -m atlas.benchmarks.eval_distilled_kv_compose --mode eval --device cuda --resume
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import DynamicCache

import atlas.gated_reader as GR
from atlas.benchmarks.eval_gated_reader_swap import LADDER_SDPA_BACKENDS as FUSED_SDPA_BACKENDS
from atlas.benchmarks.eval_gated_reader_swap import (_atomic_write_text, _clear_exc_chain, _discover, _Runtime,
                                                     gpu_session)
from atlas.benchmarks.eval_neighbor_ctx_kv import (PromptTokenizer, SmokeTokenizer, check_load_headroom,
                                                   model_identity, normalize_answer, parity_tf_tokens, tiny_donor)
from atlas.gated_reader import GatedLatentReader, LatentMemoryInput

ROOT = Path(__file__).resolve().parents[2]
MODEL_REPO = "Qwen--Qwen3-1.7B"
SYSTEM_PROMPT = "Answer the question with only the short final answer (a name). No explanation."
D_ATLAS = 8  # native KV only; the unused bridges stay tiny
N_PAIRS, N_EDIT, N_WITHDRAW, N_REASSIGN, N_BRIDGE = 64, 16, 8, 8, 8
MIN_QUALIFY = 40  # per 64 pairs (scaled for smaller worlds)
M_PRIMARY, M_SECONDARY = 256, 64
TOP_K = 64
MAX_NEW_TOKENS = 12
DEV_SEEDS, EVAL_SEEDS = (99,), (0, 1)
PARITY_TOL = {"float32": 1e-3, "other": 1.5}
PARITY_TF_STEPS = 4
PREFLIGHT_TOL = 0.5
PREFLIGHT_GRAD_REL_TOL = 0.15  # BF16 relative gradient error gate for dQ, dK_mem and dV_mem vs the FP32 MATH reference
PREFLIGHT_DECODE_CTX = 8  # prior prompt tokens populated into a real DynamicCache before the T_q=1 decode check
TRAIN_BACKENDS = ("CUDNN_ATTENTION", "EFFICIENT_ATTENTION")  # never MATH on CUDA
RMS_EPS = 1e-6
CORPUS_TOKEN_CAP = 6144  # workload bound (VRAM admission); the generator targets ~3.5k-4.5k
CKPT_EVERY = 100
BURST_STEPS = 20  # optimizer steps per thermal burst (well below the 600 s guard deadline)
PACE_MAX_WAIT_S = 60.0
COOL_MAX_WAIT_S = 300.0
COOL_POLL_S, COOL_POLL_IN_BURST_S = 2.0, 0.5  # in-burst: the watchdog's own sampling period
POWER_HIGH_W, POWER_RESUME_W = 140.0, 110.0  # board-power hysteresis: above HIGH, idle until <= RESUME
DECODE_BREATHE_EVERY = 4  # greedy decode breathes (duty + thermal + power) every 4 steps
PREFILL_CHUNK = 512  # corpus prefill tokens per micro-burst (cooldown before, breathe after each chunk)
STOP_WORDS = frozenset({"office", "site", "port", "lab", "captain", "codename", "of"})
RECIPE = {"lr": 5e-3, "steps": 300, "accum": 4, "warmup": 10, "clip": 1.0, "edit_steps": 100, "seed": 0}
THRESH = {"advance_em": 0.50, "advance_margin": 0.10, "a_only_max": 0.05, "old_max": 0.05, "new_frac": 0.80,
          "unedited_drop": 0.03, "edit_margin": 0.10, "fresh_gap": 0.10, "pivot_1hop": 0.85}

# --------------------------------------------------------------------------- world


FAMILIES: dict[str, dict[str, Any]] = {
    "lead_office": {
        "a_fact": "The team {X} is led by {Y}.", "a_note": "It builds internal tools for the company.",
        "b_fact": "{Y} works in the {Z} office.", "b_note": "The office is quiet and well lit.",
        "a_q": ("Who leads the team {X}?", "Which person is the leader of the team {X}?",
                "Name the person who leads the team {X}."),
        "b_q": ("In which office does {Y} work?", "Which office is {Y} based in?", "Name the office where {Y} works."),
        "two_hop": ("In which office does the leader of the team {X} work?",
                    "The team {X} has a leader. Which office does that leader work in?")},
    "project_site": {
        "a_fact": "The codename of project {X} is {Y}.", "a_note": "It started last year with a small budget.",
        "b_fact": "The codename {Y} is assigned to the {Z} site.", "b_note": "Visitors there need an escort at all times.",
        "a_q": ("What is the codename of project {X}?", "Which codename does project {X} use?",
                "Name the codename of project {X}."),
        "b_q": ("Which site is the codename {Y} assigned to?", "To which site is the codename {Y} assigned?",
                "Name the site that the codename {Y} is assigned to."),
        "two_hop": ("Which site is the codename of project {X} assigned to?",
                    "Project {X} has a codename. Which site is that codename assigned to?")},
    "vessel_port": {
        "a_fact": "The vessel {X} is commanded by captain {Y}.", "a_note": "It carries cargo along the coast.",
        "b_fact": "Captain {Y} is based at the port of {Z}.", "b_note": "The harbor there is busy every morning.",
        "a_q": ("Who commands the vessel {X}?", "Which captain commands the vessel {X}?",
                "Name the captain of the vessel {X}."),
        "b_q": ("At which port is captain {Y} based?", "Which port is captain {Y} based at?",
                "Name the port where captain {Y} is based."),
        "two_hop": ("At which port is the captain of the vessel {X} based?",
                    "The vessel {X} has a captain. Which port is that captain based at?")},
    "protocol_lab": {
        "a_fact": "Protocol {X} is maintained by {Y}.", "a_note": "It is updated twice a year by volunteers.",
        "b_fact": "{Y} works at the {Z} lab.", "b_note": "The lab studies distributed systems.",
        "a_q": ("Who maintains protocol {X}?", "Which person maintains protocol {X}?",
                "Name the maintainer of protocol {X}."),
        "b_q": ("At which lab does {Y} work?", "Which lab does {Y} work at?", "Name the lab where {Y} works."),
        "two_hop": ("At which lab does the maintainer of protocol {X} work?",
                    "Protocol {X} has a maintainer. Which lab does that maintainer work at?")},
}
TRAIN_PHRASINGS, HELDOUT_PHRASING = (0, 1), 2
_ONSETS = "bdfgklmnprstvz"
_NUCLEI = ("a", "e", "i", "o", "u", "ai", "ou")
_CODAS = ("", "", "", "n", "r", "l", "s")


def _word(rng: random.Random) -> str:
    return "".join(rng.choice(_ONSETS) + rng.choice(_NUCLEI) + rng.choice(_CODAS) for _ in range(2)).capitalize()


def _names(rng: random.Random, n: int, taken: set[str]) -> list[str]:
    """n fresh 2-word names; every word is globally unique across the world (word-level disjointness)."""
    out = []
    while len(out) < n:
        a, b = _word(rng), _word(rng)
        if a == b or a in taken or b in taken or a.lower() in STOP_WORDS or b.lower() in STOP_WORDS:
            continue
        taken.update((a, b))
        out.append(f"{a} {b}")
    return out


def _probe(pid: str, pair: int, hop: str, phrasing: int, question: str, answer: str, owner: str | None) -> dict:
    return {"id": pid, "pair": pair, "hop": hop, "phrasing": phrasing, "question": question, "answer": answer,
            "owning_doc": owner}


def build_world(seed: int, n_pairs: int = N_PAIRS, n_edit: int = N_EDIT, n_withdraw: int = N_WITHDRAW,
                n_reassign: int = N_REASSIGN, n_bridge: int = N_BRIDGE) -> dict[str, Any]:
    """Deterministic fictional 2-hop world (see module docstring); manifests are frozen here, before screening."""
    fams = list(FAMILIES)
    if n_pairs % len(fams) or n_edit + n_withdraw + n_reassign > n_pairs or n_reassign % (2 * len(fams)):
        raise ValueError("n_pairs must split over families; manifests must fit disjointly; reassign swaps per family")
    rng = random.Random(f"bet-a-world:{int(seed)}")
    taken: set[str] = set()
    names = _names(rng, 3 * n_pairs + n_edit, taken)
    pairs = [{"i": i, "family": fams[i % len(fams)], "X": names[3 * i], "Y": names[3 * i + 1],
              "Z": names[3 * i + 2], "Z_edit": None} for i in range(n_pairs)]
    order = list(range(n_pairs))
    rng.shuffle(order)
    per_fam = n_reassign // (2 * len(fams))  # within-family Y swaps, drawn first so every family has enough pairs
    reassign = []
    for f in fams:
        cand = [i for i in order if pairs[i]["family"] == f]
        reassign += [sorted(cand[2 * s:2 * s + 2]) for s in range(per_fam)]
    used = {i for pr in reassign for i in pr}
    rest = [i for i in order if i not in used]
    edit, withdraw = sorted(rest[:n_edit]), sorted(rest[n_edit:n_edit + n_withdraw])
    for k, i in enumerate(edit):
        pairs[i]["Z_edit"] = names[3 * n_pairs + k]
    bridge = sorted(rng.sample(range(n_pairs), n_bridge))
    docs = [f"{h}{i}" for i in range(n_pairs) for h in "AB"]
    for _ in range(10_000):
        rng.shuffle(docs)
        if all(docs[k][1:] != docs[k + 1][1:] for k in range(len(docs) - 1)):
            break
    else:
        raise RuntimeError("could not separate A_i / B_i docs")
    train, held = [], []
    for p in pairs:
        t = FAMILIES[p["family"]]
        X, Y, Z, i = p["X"], p["Y"], p["Z"], p["i"]
        for hop, qs, fill, ans, own in (("A", t["a_q"], {"X": X}, Y, f"A{i}"), ("B", t["b_q"], {"Y": Y}, Z, f"B{i}")):
            for k in TRAIN_PHRASINGS:
                train.append(_probe(f"{hop}{i}.{k}", i, hop, k, qs[k].format(**fill), ans, own))
            held.append(_probe(f"{hop}{i}.h", i, hop, HELDOUT_PHRASING, qs[HELDOUT_PHRASING].format(**fill), ans, own))
        for k, q in enumerate(t["two_hop"]):
            held.append(_probe(f"2h{i}.{k}", i, "2hop", k, q.format(X=X), Z, None))
    for i in bridge:
        p, t = pairs[i], FAMILIES[pairs[i]["family"]]
        q = t["a_fact"].format(X=p["X"], Y=p["Y"]) + " " + t["two_hop"][0].format(X=p["X"])
        held.append(_probe(f"br{i}", i, "bridge", 0, q, p["Z"], None))
    return {"seed": int(seed), "n_pairs": n_pairs, "pairs": pairs, "doc_order": docs, "train_probes": train,
            "heldout_probes": held, "manifests": {"edit": edit, "withdraw": withdraw, "reassign": reassign,
                                                  "bridge": bridge}}


def world_sha256(world: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(world, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


VARIANTS = ("base", "edit", "withdraw", "a_only", "reassign")


def _bridge_of(world: Mapping[str, Any], variant: str) -> dict[int, int]:
    """pair -> pair whose Y its A doc names (identity unless reassigned)."""
    m = {i: i for i in range(world["n_pairs"])}
    if variant == "reassign":
        for a, b in world["manifests"]["reassign"]:
            m[a], m[b] = b, a
    return m


def doc_text(world: Mapping[str, Any], doc_id: str, variant: str = "base") -> str:
    kind, i = doc_id[0], int(doc_id[1:])
    p = world["pairs"][i]
    t = FAMILIES[p["family"]]
    if kind == "A":
        y = world["pairs"][_bridge_of(world, variant)[i]]["Y"]
        return t["a_fact"].format(X=p["X"], Y=y) + " " + t["a_note"]
    z = p["Z_edit"] if variant == "edit" and p["Z_edit"] is not None else p["Z"]
    return t["b_fact"].format(Y=p["Y"], Z=z) + " " + t["b_note"]


def corpus_docs(world: Mapping[str, Any], variant: str = "base") -> list[tuple[str, str]]:
    """[(doc_id, text)] in the frozen shuffled order for one corpus variant."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown corpus variant {variant!r}")
    drop = set()
    if variant == "withdraw":
        drop = {f"B{i}" for i in world["manifests"]["withdraw"]}
    elif variant == "a_only":
        drop = {d for d in world["doc_order"] if d[0] == "B"}
    return [(d, doc_text(world, d, variant)) for d in world["doc_order"] if d not in drop]


def expected_answer(world: Mapping[str, Any], probe: Mapping[str, Any], variant: str = "base") -> str:
    """Gold answer of a probe under a corpus variant: edit -> Z' (B hop and 2-hop); reassign -> the swap partner's Y
    (A hop: the reassigned A doc names it) and its Z (2-hop)."""
    i = probe["pair"]
    if variant == "reassign" and probe["hop"] in ("A", "2hop"):
        return world["pairs"][_bridge_of(world, variant)[i]]["Y" if probe["hop"] == "A" else "Z"]
    if variant == "edit" and probe["hop"] in ("2hop", "B") and world["pairs"][i]["Z_edit"] is not None:
        return world["pairs"][i]["Z_edit"]
    return probe["answer"]


def _mentions(text: str, name: str) -> bool:
    return re.search(rf"\b{re.escape(name)}\b", text) is not None


def leakage_report(world: Mapping[str, Any]) -> dict[str, Any]:
    """Zero-leakage audit: disjoint entity words, A_i without Z_i, B_i without X_i, single-hop-only training probes."""
    problems = []
    words = [w for p in world["pairs"] for k in ("X", "Y", "Z", "Z_edit") if p[k] for w in p[k].split()]
    if len(words) != len(set(words)):
        problems.append("entity words collide")
    for v in VARIANTS:
        for d, text in corpus_docs(world, v):
            p = world["pairs"][int(d[1:])]
            banned = ([p["Z"]] + ([p["Z_edit"]] if p["Z_edit"] else [])) if d[0] == "A" else [p["X"]]
            if any(_mentions(text, b) for b in banned):
                problems.append(f"{v}/{d} mentions its banned hop entity")
    two_hop = {q["question"] for q in world["heldout_probes"] if q["hop"] in ("2hop", "bridge")}
    train_q = {q["question"] for q in world["train_probes"]}
    if two_hop & train_q:
        problems.append("2-hop question appears in training")
    for q in world["train_probes"]:
        p = world["pairs"][q["pair"]]
        if q["hop"] not in ("A", "B") or _mentions(q["question"], p["Z"]) or (q["hop"] == "B" and _mentions(q["question"], p["X"])):
            problems.append(f"training probe {q['id']} is not single-hop")
    for q in world["heldout_probes"]:
        p = world["pairs"][q["pair"]]
        if q["hop"] == "2hop" and (_mentions(q["question"], p["Y"]) or _mentions(q["question"], p["Z"])):
            problems.append(f"2-hop probe {q['id']} leaks its bridge or target")
    adj = sum(a[1:] == b[1:] for a, b in zip(world["doc_order"], world["doc_order"][1:]))
    if adj:
        problems.append(f"{adj} adjacent A_i/B_i docs")
    return {"ok": not problems, "problems": problems, "n_train_probes": len(world["train_probes"]),
            "n_two_hop": sum(q["hop"] == "2hop" for q in world["heldout_probes"])}


def answer_em(pred: str, gold: str) -> float:
    """Normalized EM on the first line, ignoring the family noun ("the X office" == "X")."""
    p = [w for w in normalize_answer(pred.strip().split("\n")[0]).split() if w not in STOP_WORDS]
    return float(p == normalize_answer(gold).split())


# --------------------------------------------------------------------------- prompts


def doc_block(text: str) -> str:
    return f"[Doc]\n{text}\n\n"


class Prompts:
    """Token-exact segments: chat preamble | doc blocks | "Question: ...\\n" + template tail (ids concatenated)."""

    def __init__(self, ptok: PromptTokenizer, world: Mapping[str, Any]) -> None:
        self.ptok, self.world = ptok, world
        self.pre = ptok.encode(ptok.header)
        self._docs: dict[tuple[str, str], list[int]] = {}

    def doc(self, doc_id: str, variant: str = "base") -> list[int]:
        key = (doc_id, variant)
        if key not in self._docs:
            self._docs[key] = self.ptok.encode(doc_block(doc_text(self.world, doc_id, variant)))
        return self._docs[key]

    def corpus(self, variant: str = "base") -> list[int]:
        return self.pre + [t for d, _ in corpus_docs(self.world, variant) for t in self.doc(d, variant)]

    def suffix(self, question: str) -> list[int]:
        return self.ptok.encode(self.ptok.suffix_text(question))

    def answer(self, text: str) -> list[int]:
        return self.ptok.encode(text)


# --------------------------------------------------------------------------- zero-SGD compression


def chunk_bounds(n_tokens: int, n_slots: int) -> list[tuple[int, int]]:
    """M-1 nonempty contiguous chunks [s_j, e_j) covering tokens 1..N-1 (token 0 is the sink)."""
    n, m = int(n_tokens) - 1, int(n_slots) - 1
    if m < 1 or n < m:
        raise ValueError(f"need 1 <= M-1 <= N-1, got N={n_tokens}, M={n_slots}")
    cuts = [1 + (j * n) // m for j in range(m + 1)]
    return list(zip(cuts[:-1], cuts[1:]))


@dataclass
class CompressedKV:
    """Slot layout shared by zero-SGD and distilled arms: frozen sink + M-1 FP32 body slots per layer."""

    layers: tuple[int, ...]
    sink: torch.Tensor          # [L, 2, H_kv, 1, hd] model dtype (exact pos-0 K, V)
    body: torch.Tensor          # [L, 2, H_kv, M-1, hd] FP32
    slot_positions: torch.Tensor  # [M] long (CPU)
    prefix_len: int
    slot_bias: torch.Tensor     # [M] float32 (CPU): 0 for the sink, ln(r_j) for chunk j
    chunks: list[tuple[int, int]]

    @property
    def n_slots(self) -> int:
        return int(self.slot_bias.numel())


@torch.no_grad()
def compress_kv_normed_logr(kv: Mapping[int, tuple[torch.Tensor, torch.Tensor]], n_slots: int) -> CompressedKV:
    """Zero-SGD `normed+logr + midpoint NegRoPE + frozen pos-0 sink` compression of full pre-RoPE prefix K/V.

    kv: {layer: (K, V)} each [1, H_kv, N, hd]. Per (layer, kv_head) in FP32: mean K / V over each chunk, mean K
    rescaled to the chunk RMS sqrt(mean_{token,dim} K^2) unless its own RMS < RMS_EPS (kept unscaled: no NaN/Inf).
    """
    layers = tuple(sorted(int(l) for l in kv))
    k0 = kv[layers[0]][0]
    if k0.dim() != 4 or k0.shape[0] != 1:
        raise ValueError(f"compress expects [1, H_kv, N, hd] K/V, got {tuple(k0.shape)}")
    N = int(k0.shape[2])
    chunks = chunk_bounds(N, n_slots)
    counts = torch.tensor([e - s for s, e in chunks], dtype=torch.float32, device=k0.device)
    seg = torch.repeat_interleave(torch.arange(len(chunks), device=k0.device), counts.long())
    sinks, bodies = [], []
    for l in layers:  # one layer at a time keeps the FP32 working set to one layer
        K, V = kv[l]
        if K.shape != V.shape or int(K.shape[2]) != N:
            raise ValueError(f"layer {l}: K/V shapes {tuple(K.shape)} / {tuple(V.shape)} disagree with N={N}")
        kf, vf = K[0, :, 1:].float(), V[0, :, 1:].float()  # [H_kv, N-1, hd]
        H, _, hd = kf.shape
        c = counts.view(1, -1, 1)
        k_mean = kf.new_zeros(H, len(chunks), hd).index_add_(1, seg, kf) / c
        v_mean = vf.new_zeros(H, len(chunks), hd).index_add_(1, seg, vf) / c
        chunk_rms = (kf.new_zeros(H, len(chunks)).index_add_(1, seg, kf.pow(2).mean(-1)) / counts).sqrt()
        mean_rms = k_mean.pow(2).mean(-1).sqrt()
        scale = torch.where(mean_rms >= RMS_EPS, chunk_rms / mean_rms.clamp_min(RMS_EPS), torch.ones_like(mean_rms))
        bodies.append(torch.stack([k_mean * scale.unsqueeze(-1), v_mean]))
        sinks.append(torch.stack([K[0, :, :1], V[0, :, :1]]))
    pos = torch.tensor([0] + [round((s + e - 1) / 2) for s, e in chunks], dtype=torch.long)  # spec: Python round
    bias = torch.tensor([0.0] + [math.log(e - s) for s, e in chunks], dtype=torch.float32)
    return CompressedKV(layers, torch.stack(sinks), torch.stack(bodies), pos, N, bias, chunks)


def slot_memory(comp: CompressedKV, body: torch.Tensor | None = None) -> LatentMemoryInput:
    """The ONE memory builder for zero-SGD and distilled arms: [sink ; body cast once to the sink dtype] per layer.

    body defaults to comp.body (zero-SGD); a trainable FP32 parameter keeps its graph (cast happens here)."""
    b = (comp.body if body is None else body).to(comp.sink.dtype)
    kv = {l: (torch.cat([comp.sink[i, 0], b[i, 0]], dim=-2).unsqueeze(0),
              torch.cat([comp.sink[i, 1], b[i, 1]], dim=-2).unsqueeze(0)) for i, l in enumerate(comp.layers)}
    return LatentMemoryInput(native_kv=kv, slot_positions=comp.slot_positions, prefix_len=comp.prefix_len,
                             slot_bias=comp.slot_bias)


# --------------------------------------------------------------------------- top-K + OTHER distillation


@torch.no_grad()
def compact_teacher(logits: torch.Tensor, top_k: int = TOP_K) -> dict[str, torch.Tensor]:
    """[T, V] teacher logits -> FP32 (ids [T, k], probs [T, k], other [T]); other = exact tail mass (never 1 - sum)."""
    lf = logits.float()
    lse = torch.logsumexp(lf, -1)
    vals, ids = lf.topk(min(int(top_k), lf.shape[-1]), dim=-1)
    tail = torch.logsumexp(lf.scatter(-1, ids, float("-inf")), -1)
    return {"ids": ids, "probs": torch.exp(vals - lse.unsqueeze(-1)), "other": torch.exp(tail - lse)}


def kl_topk_other(teacher: Mapping[str, torch.Tensor], student_logits: torch.Tensor) -> torch.Tensor:
    """Per-position KL(p_teacher || p_student) over the partition {top-k ids} + OTHER, in FP32, top-k never
    renormalized: sum_k p_k log(p_k / q_k) + p_other log(p_other / q_other) (0 log 0 = 0)."""
    lf = student_logits.float()
    lse = torch.logsumexp(lf, -1, keepdim=True)
    ids = teacher["ids"].to(lf.device)
    p, po = teacher["probs"].to(lf.device), teacher["other"].to(lf.device)
    logq = lf.gather(-1, ids) - lse
    logq_o = torch.logsumexp(lf.scatter(-1, ids, torch.finfo(torch.float32).min), -1) - lse.squeeze(-1)
    return (torch.xlogy(p, p) - p * logq).sum(-1) + torch.xlogy(po, po) - po * logq_o


# --------------------------------------------------------------------------- decision table


def _rate(x: Sequence[float]) -> float | None:
    return sum(x) / len(x) if x else None


def edit_pass(e: Mapping[str, float | None]) -> bool:
    """Scored on qualifying pairs; pre_edit EM must be > 0 (else new >= 0.8 * pre passes trivially)."""
    t = THRESH
    v = [e.get(k) for k in ("old", "new", "pre_edit", "unedited_drop", "revised_zero_sgd_new", "fresh_new")]
    if any(x is None for x in v):
        return False
    old, new, pre, drop, rz, fresh = v
    return (pre > 0 and old <= t["old_max"] and new >= t["new_frac"] * pre and drop <= t["unedited_drop"]
            and new - rz >= t["edit_margin"] and fresh - new <= t["fresh_gap"])


def withdraw_pass(w: Mapping[str, float | None]) -> bool:
    """Scored on qualifying pairs; pre_withdraw EM must be > 0 (else old <= 0.05 passes trivially)."""
    old, drop, pre = w.get("old"), w.get("unedited_drop"), w.get("pre_withdraw")
    return (old is not None and drop is not None and pre is not None and pre > 0 and old <= THRESH["old_max"]
            and drop <= THRESH["unedited_drop"])


def _two_hop_hit(w: Mapping[str, Any], m: str) -> bool:
    """Distilled 2-hop EM >= 0.50 and >= +0.10 over zero-SGD at slot budget m (missing evidence = miss)."""
    em = (w["M"].get(m) or {}).get("two_hop_em", {})
    d, z = em.get("distilled_kv_slots"), em.get("zero_sgd_normed_logr_negrope")
    return d is not None and z is not None and d >= THRESH["advance_em"] and d - z >= THRESH["advance_margin"]


def _a_only_clean(w: Mapping[str, Any], m: str) -> bool:
    a = ((w["M"].get(m) or {}).get("two_hop_em") or {}).get("distilled_kv_a_only")
    return a is not None and a <= THRESH["a_only_max"]


def _advance_world(w: Mapping[str, Any], m: str) -> bool:
    r = w["M"].get(m) or {}
    return (_two_hop_hit(w, m) and _a_only_clean(w, m) and edit_pass(r.get("edit", {}))
            and withdraw_pass(r.get("withdraw", {})))


def _one_hop_strong(w: Mapping[str, Any], m: str) -> bool:
    one = ((w["M"].get(m) or {}).get("one_hop_em") or {}).get("distilled_kv_slots") or {}
    return all(one.get(h) is not None and one[h] >= THRESH["pivot_1hop"] for h in ("A", "B"))


def decide_verdict(worlds: Mapping[str, Mapping[str, Any]], primary: int = M_PRIMARY,
                   secondary: int = M_SECONDARY) -> dict[str, Any]:
    """Ordered decision table, first match wins:
      INVALID_ORACLE   any world below MIN_QUALIFY qualifying pairs;
      ADVANCE          every world at the primary M: 2-hop hit + A-only <= 0.05 + edit and withdrawal pass;
      PIVOT_OBJECTIVE  held-out 1-hop >= 0.85 on BOTH hops in every world while the 2-hop criterion misses in at
                       least one world (a 2-hop hit with a failed control is NOT a pivot);
      INCONCLUSIVE     otherwise.
    The secondary M (no edit / withdrawal runs there) reports 2-hop hit + A-only control only, never decisive."""
    if not worlds:
        return {"verdict": "INCONCLUSIVE", "reason": "no scored worlds"}
    if not all(w.get("oracle_valid") for w in worlds.values()):
        return {"verdict": "INVALID_ORACLE",
                "reason": {s: f"{w.get('n_qualified')}/{w.get('n_pairs')}" for s, w in worlds.items()}}
    p, s = str(primary), str(secondary)
    rep = {"primary_advance": {k: _advance_world(w, p) for k, w in worlds.items()},
           "primary_two_hop_hit": {k: _two_hop_hit(w, p) for k, w in worlds.items()},
           "secondary_two_hop_and_a_only": {k: _two_hop_hit(w, s) and _a_only_clean(w, s) for k, w in worlds.items()},
           "one_hop_strong": {k: _one_hop_strong(w, p) for k, w in worlds.items()}}
    if all(rep["primary_advance"].values()):
        return {"verdict": "ADVANCE", **rep}
    if all(rep["one_hop_strong"].values()) and not all(rep["primary_two_hop_hit"].values()):
        return {"verdict": "PIVOT_OBJECTIVE", **rep}
    return {"verdict": "INCONCLUSIVE", **rep}


# --------------------------------------------------------------------------- runtime helpers


def _dev(reader: GatedLatentReader) -> torch.device:
    return next(reader.base_model.parameters()).device


def _ids(ids: Sequence[int], dev: Any) -> torch.Tensor:
    return torch.tensor([list(ids)], dtype=torch.long, device=dev)


class ThermalAbortError(RuntimeError):
    """A thermal / board-power / AC / host-RAM / watchdog guard halt. Never treated as an SDPA backend rejection."""


@contextlib.contextmanager
def _guard_errors(label: str) -> Iterator[None]:
    """Wrap ONLY guard / runtime calls (never workload bodies): any failure there becomes ThermalAbortError."""
    try:
        yield
    except ThermalAbortError:
        raise
    except Exception as exc:
        raise ThermalAbortError(f"{label}: {exc}") from exc


def _sample(g: Any, in_burst: bool) -> Any:
    """Telemetry for the hysteresis checks: guard.sample() when the guard has one; inside a burst the latest validated
    watchdog sample (guard.checkpoint, no nvidia-smi call); outside a burst a fresh nvidia-smi query."""
    sample = getattr(g, "sample", None)
    if callable(sample):
        return sample()
    if in_burst:
        return g.checkpoint("power_sample")
    from atlas.gpu_guard import query_gpu_telemetry

    return query_gpu_telemetry(gpu_index=g.gpu_index)


def _hard_check(g: Any, t: Any, label: str) -> None:
    if getattr(g, "require_ac", True) and t.ac_online is not True:
        raise ThermalAbortError(f"{label}: AC power not confirmed online (ac_online={t.ac_online})")
    if not math.isfinite(t.temp_c) or t.temp_c >= g.max_temp_c:
        raise ThermalAbortError(f"{label}: GPU {t.temp_c:.1f} C >= hard limit {g.max_temp_c:.1f} C")


def _cooldown(rt: Any, label: str, *, in_burst: bool) -> None:
    """Thermal + board-power hysteresis (CPU no-op): at >= soft temp (72 C) or above POWER_HIGH_W, idle until BOTH
    <= resume temp (68 C) AND <= POWER_RESUME_W (never released hot or at high board power; NaN never releases).
    AC loss or >= max temp (76 C) halts; a wait past the bound halts."""
    g = getattr(rt, "guard", None)
    if g is None:
        return
    t = _sample(g, in_burst)
    _hard_check(g, t, label)
    hot, surge = t.temp_c >= g.soft_temp_c, t.power_w > POWER_HIGH_W
    if not (hot or surge):
        return
    deadline = time.monotonic() + (PACE_MAX_WAIT_S if in_burst else COOL_MAX_WAIT_S)
    while not (t.temp_c <= g.resume_temp_c and t.power_w <= POWER_RESUME_W):
        if time.monotonic() > deadline:
            raise ThermalAbortError(f"{label}: GPU did not cool ({t.temp_c:.1f} C, {t.power_w:.0f} W) to "
                                    f"<= {g.resume_temp_c} C / <= {POWER_RESUME_W:.0f} W")
        time.sleep(COOL_POLL_IN_BURST_S if in_burst else COOL_POLL_S)
        t = _sample(g, in_burst)
        _hard_check(g, t, label)


def _check(rt: Any, label: str) -> None:
    """In-memory watchdog check before a forward submission (guard failures -> ThermalAbortError)."""
    with _guard_errors(label):
        rt.checkpoint(label)


def _admit(rt: Any, label: str) -> None:
    """Before a forward / backward / optimizer submission: watchdog check, power hysteresis, then thermal pace."""
    with _guard_errors(label):
        rt.checkpoint(label)
        if rt.guard is not None:
            _cooldown(rt, label, in_burst=True)
            rt.guard.pace(max_wait_s=PACE_MAX_WAIT_S)


def _breathe(rt: Any, label: str) -> None:
    """Inside a burst: board-power / thermal hysteresis, then rt.breathe() (duty <= MAX_DUTY with live watchdog)."""
    with _guard_errors(label):
        _cooldown(rt, label, in_burst=True)
        rt.breathe(label)


def _close_window(rt: Any) -> None:
    """Duty accounting for a burst that failed before breathe(): its active window still counts as active time."""
    mark = getattr(rt, "_mark", None)
    if mark is None or not hasattr(rt, "active_s"):
        return
    now = time.perf_counter()
    rt.active_s += now - mark
    rt._mark = now


def _release(cm: Any, exc: BaseException | None) -> None:
    """Release a burst after a failure. An ordinary Exception exits CLEAN so GpuThermalGuard.stop(raise_on_trip=True)
    always surfaces an in-flight watchdog trip (the guard suppresses trips when exc_type is set, which would let a
    dispatch error fall back to the next backend and the next admission clear the trip). KeyboardInterrupt /
    SystemExit are passed through so Ctrl+C is never masked by a trip."""
    if exc is None or isinstance(exc, Exception):
        cm.__exit__(None, None, None)
    else:
        cm.__exit__(type(exc), exc, exc.__traceback__)


@contextlib.contextmanager
def _burst(rt: Any, label: str) -> Iterator[None]:
    """Host-RAM check and thermal / power hysteresis BEFORE admission (never admit hot), then rt.burst(); breathe()
    runs inside the burst (live watchdog) so measured duty stays <= MAX_DUTY. Guard failures at entry, breathe and
    exit (a watchdog trip raised by guard.stop) are ThermalAbortError; a failed body keeps its own exception unless
    releasing the guard itself fails: that guard halt is raised as ThermalAbortError (chained to the body's exception,
    never swallowed, so a backend retry loop cannot fall back after it). A failed body releases the guard CLEAN (see
    _release) so an in-flight watchdog trip is never suppressed. The active window is charged in `finally`."""
    with _guard_errors(label):
        rt.check_ram()
        _cooldown(rt, label, in_burst=False)
        cm = rt.burst()
        cm.__enter__()
    failed = True
    try:
        yield
        failed = False
    finally:
        if failed:
            exc = sys.exc_info()[1]
            try:
                _release(cm, exc)
            except ThermalAbortError:
                raise
            except Exception as guard_exc:  # a guard halt during cleanup outranks the body's exception
                raise ThermalAbortError(f"{label}: guard halt while releasing a failed burst: {guard_exc}") from guard_exc
            finally:
                _close_window(rt)
    with _guard_errors(label):
        try:
            _breathe(rt, label)
        except ThermalAbortError as exc:
            cm.__exit__(type(exc), exc, exc.__traceback__)
            raise
        except BaseException as exc:
            _release(cm, exc)
            raise
        cm.__exit__(None, None, None)  # guard.stop(raise_on_trip=True): an in-flight trip is a guard halt


def fork_cache(prefix: DynamicCache) -> DynamicCache:
    """Isolated per-query view of an immutable prefix cache: shallow layer copies share the prefix tensors and
    DynamicLayer.update concatenates out of place, so the prefix tensors are never written (zero copy at fork)."""
    f = copy.copy(prefix)
    f.layers = [copy.copy(layer) for layer in prefix.layers]
    return f


@torch.no_grad()
def greedy(reader: GatedLatentReader, ids: Sequence[int], *, rt: Any, tag: str, memory: Any = None,
           past: DynamicCache | None = None, n_new: int = MAX_NEW_TOKENS) -> list[int]:
    """Fixed-length greedy decode, lm_head on the last position only, tokens kept on device. On a guarded runtime it
    breathes (power / thermal hysteresis + duty pacing) every DECODE_BREATHE_EVERY steps, as eval_neighbor_ctx_kv."""
    dev = _dev(reader)
    cache = DynamicCache() if past is None else past
    x, out = _ids(ids, dev), []
    pace = getattr(rt, "guard", None) is not None
    for t in range(int(n_new)):
        if pace and t > 0 and t % DECODE_BREATHE_EVERY == 0:
            _breathe(rt, f"{tag}_pace{t}")
        _check(rt, f"{tag}_fwd{t}")
        logits = reader(input_ids=x, past_key_values=cache, use_cache=True, memory=memory, logits_to_keep=1).logits
        x = logits[:, -1].argmax(-1, keepdim=True)
        out.append(x)
    return torch.cat(out, 1)[0].tolist()


def _cut(toks: Sequence[int], stop: set[int]) -> list[int]:
    out = []
    for t in toks:
        if t in stop:
            break
        out.append(int(t))
    return out


@torch.no_grad()
def answer_logits(reader: GatedLatentReader, ids: Sequence[int], memory: Any, n: int) -> torch.Tensor:
    """[n, V] logits of the last n positions only (logits_to_keep slices hidden states before lm_head)."""
    return reader(input_ids=_ids(ids, _dev(reader)), memory=memory, use_cache=False, logits_to_keep=int(n)).logits[0]


@torch.no_grad()
def prefill(reader: GatedLatentReader, prefix: Sequence[int], rt: Any, tag: str, *, chunk_size: int = PREFILL_CHUNK,
            need_cache: bool = True) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], DynamicCache | None]:
    """Corpus prefix -> (all-layer pre-RoPE native K/V [1, H_kv, N, hd], immutable donor DynamicCache or None).

    ONE chunked pass of the decoder trunk (never lm_head, memory cleared) over a DynamicCache: temporary hooks on
    self_attn.k_norm / v_proj capture the same post-k_norm pre-RoPE K and v_proj V as extract_attached_prerope_kv,
    and the cache equals an unchunked memory=None prefill. Each chunk of <= chunk_size tokens is its own _burst
    (cooldown before admission, breathe after), so callers must NOT wrap prefill() in a burst. need_cache=False
    still uses the cache for cross-chunk causal attention, then drops it and returns (kv, None)."""
    n, cs = len(prefix), int(chunk_size)
    if n == 0 or cs < 1:
        raise ValueError(f"{tag}: prefill needs a non-empty prefix and chunk_size >= 1 (got {n}, {cs})")
    trunk = getattr(reader.base_model, "model", reader.base_model)
    layers = trunk.layers
    attach = tuple(reader.attach_layers)
    ids = _ids(prefix, _dev(reader))
    got: dict[int, dict[str, torch.Tensor]] = {l: {} for l in attach}
    parts: dict[int, tuple[list[torch.Tensor], list[torch.Tensor]]] = {l: ([], []) for l in attach}

    def make(l: int, kind: str) -> Callable[..., None]:
        def hook(_m: Any, _a: Any, out: torch.Tensor) -> None:
            got[l][kind] = out.detach()
        return hook

    cache = DynamicCache()
    handles = []
    try:
        for l in attach:
            attn = layers[l].self_attn
            handles.append(attn.k_norm.register_forward_hook(make(l, "k")))
            handles.append(attn.v_proj.register_forward_hook(make(l, "v")))
        for start in range(0, n, cs):
            with _burst(rt, f"{tag}_c{start}"):
                _check(rt, f"{tag}_c{start}_fwd")
                x = ids[:, start:start + cs]
                with reader.memory_scope(None):
                    trunk(input_ids=x, past_key_values=cache, use_cache=True)
                T = x.shape[1]
                for l in attach:
                    hd = layers[l].self_attn.head_dim
                    parts[l][0].append(got[l].pop("k").transpose(1, 2))                  # [1,T,Hkv,hd]->[1,Hkv,T,hd]
                    parts[l][1].append(got[l].pop("v").view(1, T, -1, hd).transpose(1, 2))  # [1,T,Hkv*hd]->same
    finally:
        for h in handles:
            h.remove()
    bad = {l: int(cache.get_seq_length(l)) for l in attach if int(cache.get_seq_length(l)) != n}
    if bad:
        raise AssertionError(f"{tag}: chunked prefill cache length {bad} != {n}")
    if not need_cache:  # drop the donor cache BEFORE the concat so its K/V never coexist with the merged copies
        del cache
        cache = None
    kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    with _burst(rt, f"{tag}_cat"):  # the concat is GPU work too: paced like every chunk, chunk lists freed per layer
        for l in attach:
            ks, vs = parts.pop(l)
            k = torch.cat(ks, 2).contiguous()
            ks.clear()
            v = torch.cat(vs, 2).contiguous()
            vs.clear()
            kv[l] = (k, v)
    del parts
    bad_kv = {l: (int(k.shape[2]), int(v.shape[2])) for l, (k, v) in kv.items() if k.shape[2] != n or v.shape[2] != n}
    if bad_kv:
        raise AssertionError(f"{tag}: chunked prefill K/V length {bad_kv} != {n}")
    return kv, cache


# --------------------------------------------------------------------------- CUDA SDPA preflight (independent review P1-1)


def _sdpa_ctx(backend: str | Sequence[str] | None) -> Any:
    """Restrict SDPA to the named backend(s); None (CPU) leaves the default dispatch."""
    if backend is None:
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([getattr(SDPBackend, b) for b in ([backend] if isinstance(backend, str) else backend)])


def sdpa_backward_check(reader: GatedLatentReader, backend: str | None, *, slots: Sequence[int] = (M_SECONDARY, M_PRIMARY),
                        tol: float = PREFLIGHT_TOL, grad_tol: float = PREFLIGHT_GRAD_REL_TOL, seed: int = 0,
                        pace: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Joint-attention forward + backward under `backend` vs an FP32 MATH reference, for each M in `slots`: a B=2
    right-padded T_q=17 prefill and a T_q=1 decode against a real DynamicCache already holding PREFLIGHT_DECODE_CTX prompt
    tokens, both with a nonzero slot_bias. K_mem / V_mem are shared [1, H_kv, M, hd] leaves (gradients summed over the
    batch); dQ is read at the q_norm output, which feeds only Q, so it is isolated from the self-K/V paths (dX of the
    hidden input mixes all three and is logged only). Gate per case: finite, max |out diff| <= tol, and relative
    gradient error <= grad_tol for dQ, dK_mem AND dV_mem. Then one real reader forward -> backward ->
    AdamW(foreach=False, weight_decay=0) step through FP32 master slots: nonzero finite gradient and a nonzero parameter
    delta (a real gradient-driven update). `pace(label)` runs between every forward, backward and optimizer sub-burst.
    Raises RuntimeError on any failure."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    pace = pace or (lambda _label: None)
    dev, dtype = _dev(reader), next(reader.base_model.parameters()).dtype
    cfg = reader.base_model.config
    attn = reader.base_model.model.layers[reader.attach_layers[0]].self_attn
    with torch.device(dev):  # fresh FP32 module + cast-on-copy load (no deepcopy of device tensors)
        attn32 = type(attn)(cfg, attn.layer_idx).float()
    attn32.load_state_dict(attn.state_dict())
    rot = reader.base_model.model.rotary_emb
    hkv, hd, hid = int(cfg.num_key_value_heads), int(attn.head_dim), int(cfg.hidden_size)
    g = torch.Generator(device="cpu").manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g)
    report: dict[str, Any] = {"backend": backend, "grad_rel_tol": float(grad_tol), "cases": []}
    names = ("dQ", "dK_mem", "dV_mem", "dX_hidden")
    for M in slots:
        k_mem, v_mem = rnd(1, hkv, M, hd), rnd(1, hkv, M, hd)
        sb = torch.log(torch.arange(1, M + 1, dtype=torch.float32))  # nonzero ln(r)-like bias
        for T in (17, 1):
            B = 2
            n_ctx = 0 if T > 1 else PREFLIGHT_DECODE_CTX
            h, h_ctx = rnd(B, T, hid), rnd(B, n_ctx, hid)
            mask = None
            if T > 1:
                vis = torch.tril(torch.ones(T, T, dtype=torch.bool)).expand(B, 1, T, T).clone()
                vis[1, :, :, T - 3:] = False  # right padding in row 1
                vis[1, :, T - 3:, :] = torch.tril(torch.ones(3, T, dtype=torch.bool), diagonal=T - 3)  # pads see causal
                mask = vis
            w_out = rnd(B, T, hid)

            def run(module: Any, dt: torch.dtype, ctx: Any, label: str) -> tuple[torch.Tensor, list[torch.Tensor], int]:
                # Fresh private leaves per run (.to() is a no-op on a same-dtype tensor: never mark the shared inputs,
                # which would alias the two runs' gradients or turn the next cast into a non-leaf).
                leaf = lambda t: t.to(dev, dt).detach().clone().requires_grad_(True)
                hh, km, vm = leaf(h), leaf(k_mem), leaf(v_mem)
                cache, seen = None, 0
                with ctx:
                    if n_ctx:  # populate a real DynamicCache with prior prompt tokens, then decode one token
                        cache = DynamicCache()
                        hc = h_ctx.to(dev, dt)
                        with torch.no_grad():
                            GR._joint_attention(module, hc, rot(hc, torch.arange(M, M + n_ctx, device=dev).view(1, -1)),
                                                None, cache, km.detach(), vm.detach(), 0.0, sb)
                        seen = int(cache.get_seq_length(module.layer_idx))
                    pe = rot(hh, torch.arange(M + n_ctx, M + n_ctx + T, device=dev).view(1, -1))
                    qs: list[torch.Tensor] = []

                    def keep_q(_m: Any, _a: Any, out: torch.Tensor) -> None:
                        out.retain_grad()  # q_norm output feeds only Q: its gradient is the isolated dQ
                        qs.append(out)

                    hook = module.q_norm.register_forward_hook(keep_q)
                    try:
                        o = GR._joint_attention(module, hh, pe, None if mask is None else mask.to(dev), cache, km, vm,
                                                0.0, sb)[0]
                    finally:
                        hook.remove()
                    pace(f"{label}_fwd")
                    (o.float() * w_out.to(dev)).sum().backward()
                    pace(f"{label}_bwd")
                if len(qs) != 1 or any(t.grad is None for t in (qs[0], km, vm, hh)):
                    raise RuntimeError(f"SDPA preflight ({backend}, M={M}, T_q={T}): missing gradient")
                return o.detach().float(), [t.grad.detach().float() for t in (qs[0], km, vm, hh)], seen

            o, grads, seen = run(attn, dtype, _sdpa_ctx(backend), f"M{M}_T{T}")
            o_ref, grads_ref, seen_ref = run(attn32, torch.float32, sdpa_kernel([SDPBackend.MATH]), f"M{M}_T{T}_ref")
            rel = dict(zip(names, (float((a - b).norm() / b.norm().clamp_min(1e-12)) for a, b in zip(grads, grads_ref))))
            case = {"M": M, "T_q": T, "decode_cache_tokens": seen, "max_abs_out_diff": float((o - o_ref).abs().max()),
                    "rel_grad_err": rel, "finite": bool(all(torch.isfinite(t).all() for t in [o, *grads]))}
            report["cases"].append(case)
            gated = [rel[k] for k in ("dQ", "dK_mem", "dV_mem")]
            if (not case["finite"] or not case["max_abs_out_diff"] <= tol or not all(e <= grad_tol for e in gated)
                    or seen != n_ctx or seen_ref != n_ctx):
                raise RuntimeError(f"SDPA preflight failed ({backend}, M={M}, T_q={T}): {case}")
    del attn32
    # Full reader step: forward -> backward -> AdamW(foreach=False, weight_decay=0) through FP32 master slots.
    M = max(slots)
    body = torch.nn.Parameter(rnd(len(reader.attach_layers), 2, hkv, M - 1, hd).to(dev))
    sink = rnd(len(reader.attach_layers), 2, hkv, 1, hd).to(dev, dtype)
    comp = CompressedKV(tuple(reader.attach_layers), sink, body, torch.arange(M), M,
                        torch.log(torch.arange(1, M + 1, dtype=torch.float32)), [])
    opt = torch.optim.AdamW([body], lr=1e-3, weight_decay=0.0, foreach=False)
    ids = torch.randint(3, int(cfg.vocab_size), (2, 17), generator=g).to(dev)
    am = torch.ones_like(ids)
    am[1, -3:] = 0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with _sdpa_ctx(backend):
        loss = reader(input_ids=ids, attention_mask=am, memory=slot_memory(comp, body), use_cache=False,
                      logits_to_keep=4).logits.float().logsumexp(-1).mean()
        pace("full_fwd")
        loss.backward()
    pace("full_bwd")
    grad_max = float(body.grad.abs().max()) if body.grad is not None else 0.0
    ok = bool(torch.isfinite(loss)) and body.grad is not None and bool(torch.isfinite(body.grad).all()) and grad_max > 0
    before = body.detach().clone()
    opt.step()
    pace("full_opt")
    delta = float((body.detach() - before).abs().max())
    report["full_step"] = {"loss": float(loss.detach()), "grad_finite": ok, "grad_abs_max": grad_max,
                           "weight_decay": opt.param_groups[0]["weight_decay"], "param_delta_abs_max": delta,
                           "updated": delta > 0,
                           "peak_vram_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else None}
    if not ok or not delta > 0 or report["full_step"]["weight_decay"] != 0.0:
        raise RuntimeError(f"full forward/backward/AdamW preflight failed: {report['full_step']}")
    return report


def preflight_cuda_sdpa_backward(reader: GatedLatentReader, rt: Any,
                                 backends: Sequence[str] = TRAIN_BACKENDS) -> dict[str, Any]:
    """Pick the first fused backend (cuDNN, else pinned EFFICIENT) that passes sdpa_backward_check, breathing between
    its forward / backward / optimizer sub-bursts; MATH is rejected outright and no passing backend fails closed (never
    a silent MATH fallback). A guard halt (ThermalAbortError) is re-raised at once, never recorded as a backend rejection."""
    if "MATH" in backends or not backends:
        raise ValueError("CUDA preflight admits fused backends only (MATH is never a fallback)")
    failures = {}
    for b in backends:
        try:
            with _burst(rt, f"preflight_{b}"):
                rep = sdpa_backward_check(reader, b, pace=lambda label, b=b: _breathe(rt, f"preflight_{b}_{label}"))
            return {"chosen": b, "report": rep, "rejected": failures}
        except ThermalAbortError:
            raise
        except RuntimeError as exc:
            failures[b] = str(exc)[:500]
            _clear_exc_chain(exc)
    raise RuntimeError(f"no fused SDPA backend passed forward+backward preflight (fail-closed): {failures}")


# --------------------------------------------------------------------------- gates


@torch.no_grad()
def memory_none_gate(reader: GatedLatentReader, ids: Sequence[int]) -> dict[str, Any]:
    x = _ids(ids, _dev(reader))
    a = reader(input_ids=x, memory=None, use_cache=False, logits_to_keep=1).logits
    b = reader.base_model(input_ids=x, use_cache=False, logits_to_keep=1).logits
    return {"max_abs_logit_diff": float((a - b).abs().max()), "passed": bool(torch.equal(a, b))}


@torch.no_grad()
def parity_item(reader: GatedLatentReader, P: Prompts, kv: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
                pcache: DynamicCache, question: str, stop: set[int], rt: Any, tag: str) -> dict[str, Any]:
    """Text oracle (forked prefix cache) vs uncompressed all-layer native-KV joint memory on one 2-hop query."""
    prefix_len = int(next(iter(kv.values()))[0].shape[2])
    mem = reader.prepare_memory(LatentMemoryInput(native_kv=dict(kv), slot_positions=torch.arange(prefix_len),
                                                  prefix_len=prefix_len))
    suf = P.suffix(question)
    g_ref = _cut(greedy(reader, suf, past=fork_cache(pcache), rt=rt, tag=f"{tag}_text"), stop)
    g_kv = _cut(greedy(reader, suf, memory=mem, rt=rt, tag=f"{tag}_kv"), stop)  # compared up to the first stop id
    tf, n_probe = parity_tf_tokens(g_ref, stop, PARITY_TF_STEPS)
    _check(rt, f"{tag}_tf")
    x = _ids(suf + tf, _dev(reader))
    ref = reader(input_ids=x, past_key_values=fork_cache(pcache), use_cache=True, logits_to_keep=len(tf) + 1).logits[0]
    got = reader(input_ids=x, memory=mem, use_cache=False, logits_to_keep=len(tf) + 1).logits[0]
    d = (ref.float() - got.float()).abs()
    first, tfmax, finite = torch.stack([d[0].max(), d.max(), torch.isfinite(d).all().float()]).tolist()
    return {"first_token_max_abs_logit_diff": first, "teacher_forced_max_abs_logit_diff": tfmax,
            "teacher_forced_probe_tokens": n_probe, "finite": finite == 1.0,
            "greedy_token_match_rate": sum(a == b for a, b in zip(g_ref, g_kv)) / max(1, len(g_ref), len(g_kv))}


def parity_passed(items: Sequence[Mapping[str, Any]], tol: float) -> bool:
    return bool(items) and all(it["finite"] and it["first_token_max_abs_logit_diff"] <= tol
                               and it["teacher_forced_max_abs_logit_diff"] <= tol
                               and it["greedy_token_match_rate"] == 1.0 for it in items)


# --------------------------------------------------------------------------- teacher + distillation (independent review P1-2)


@torch.no_grad()
def teacher_targets(reader: GatedLatentReader, P: Prompts, probes: Sequence[Mapping[str, Any]], rt: Any, *, eos: int,
                    stop: set[int], variant: str = "base", verify: bool = True, n_new: int = MAX_NEW_TOKENS,
                    per_burst: int = 16) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Owning-doc teacher on [preamble + owning doc + query + answer], lm_head on the answer+EOS positions only,
    compacted to top-K + OTHER (FP32, CPU). Every probe reads its owning doc (there is no doc-free teacher: withdrawal
    re-distills on the post-withdrawal corpus instead). verify: per relation (family/hop) owning-doc free-generation EM
    and first-answer-token accuracy."""
    targets: dict[str, dict[str, Any]] = {}
    stats: dict[str, dict[str, list[float]]] = {}
    for s in range(0, len(probes), per_burst):
        with _burst(rt, f"teacher_{variant}_{s}"):
            for pr in probes[s:s + per_burst]:
                ans = expected_answer(P.world, pr, variant)
                suf = P.suffix(pr["question"])
                prompt = P.pre + P.doc(pr["owning_doc"], variant) + suf
                a_ids = P.answer(ans)
                _admit(rt, f"teacher_{pr['id']}")
                logits = answer_logits(reader, prompt + a_ids, None, len(a_ids) + 1)
                targets[pr["id"]] = {"suffix": suf, "answer_ids": a_ids + [int(eos)],
                                     **{k: v.cpu() for k, v in compact_teacher(logits).items()}}
                if verify:
                    st = stats.setdefault(f"{P.world['pairs'][pr['pair']]['family']}/{pr['hop']}",
                                          {"em": [], "first": []})
                    st["first"].append(float(int(logits[0].argmax()) == a_ids[0]))
                    pred = P.ptok.decode(_cut(greedy(reader, prompt, rt=rt, tag=f"t_{pr['id']}", n_new=n_new), stop))
                    st["em"].append(answer_em(pred, ans))
    return targets, {k: {"free_gen_em": _rate(v["em"]), "first_token_acc": _rate(v["first"]), "n": len(v["em"])}
                     for k, v in sorted(stats.items())}


def targets_sha256(targets: Mapping[str, Mapping[str, Any]]) -> str:
    """Content digest of teacher targets: per probe id (sorted) its suffix / answer ids and the dtype, shape and raw
    bytes of the compacted (ids, probs, other) tensors."""
    h = hashlib.sha256(b"bet-a-teacher-targets:v1")
    for pid in sorted(targets):
        t = targets[pid]
        h.update(json.dumps([pid, list(map(int, t["suffix"])), list(map(int, t["answer_ids"]))]).encode("utf-8"))
        for k in ("ids", "probs", "other"):
            h.update(f"\n{k}:{t[k].dtype}:{tuple(t[k].shape)}:".encode("utf-8"))
            h.update(GR._hash_tensor(t[k]))
    return h.hexdigest()


def _lr_lambda(warmup: int, steps: int) -> Callable[[int], float]:
    return lambda s: min(1.0, (s + 1) / max(1, warmup)) * 0.5 * (1.0 + math.cos(math.pi * min(s, steps) / max(1, steps)))


def make_schedule(probe_ids: Sequence[str], steps: int, accum: int, seed: int,
                  replay: Sequence[str] = ()) -> list[list[str]]:
    """Deterministic epoch-shuffled probe order (accum probes per step); with `replay`, alternate replayed probes."""
    rng = random.Random(f"bet-a-schedule:{seed}")
    pools = [list(probe_ids)] + ([list(replay)] if replay else [])
    if not pools[0]:
        raise ValueError("empty training probe pool")
    queues: list[list[str]] = [[] for _ in pools]
    out = []
    for _ in range(int(steps)):
        step = []
        for k in range(int(accum)):
            j = k % len(pools)
            if not queues[j]:
                queues[j] = pools[j][:]
                rng.shuffle(queues[j])
            step.append(queues[j].pop())
        out.append(step)
    return out


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _save_ckpt(path: Path, body: torch.Tensor, opt: Any, sched: Any, step: int, losses: Sequence[float],
               fingerprint: str) -> None:
    _atomic_torch_save({"body": body.detach().cpu(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": int(step), "losses": [float(x) for x in losses], "fingerprint": fingerprint}, path)


def _train_fingerprint(comp: CompressedKV, init: torch.Tensor, schedule: Sequence[Sequence[str]], lr: float,
                       warmup: int, clip: float, extra: Mapping[str, Any] | None = None) -> str:
    """Binds a checkpoint to its exact run: recipe, probe schedule, slot layout (sink, positions, bias), init and
    `extra` (code / model identity, SDPA backend, teacher_targets_sha256 of the scheduled targets)."""
    h = hashlib.sha256(json.dumps({"schedule": [list(s) for s in schedule], "lr": float(lr), "warmup": int(warmup),
                                   "clip": float(clip), "prefix_len": int(comp.prefix_len),
                                   "layers": list(comp.layers), "extra": dict(extra or {})},
                                  sort_keys=True).encode("utf-8"))
    for t in (comp.sink, comp.slot_positions, comp.slot_bias, init):
        h.update(f"{t.dtype}:{tuple(t.shape)}:".encode("utf-8"))
        h.update(GR._hash_tensor(t))
    return h.hexdigest()


def distill_kv_slots(reader: GatedLatentReader, comp: CompressedKV, targets: Mapping[str, Mapping[str, Any]],
                     schedule: Sequence[Sequence[str]], rt: Any, *, lr: float, warmup: int, clip: float = 1.0,
                     init_body: torch.Tensor | None = None, ckpt: Path | None = None, tag: str = "distill",
                     backend: str | None = None, identity: Mapping[str, Any] | None = None
                     ) -> tuple[torch.Tensor, dict[str, Any]]:
    """Train the M-1 non-sink FP32 master slots; sink, slot_positions, prefix_len and slot_bias stay the zero-SGD
    layout (the sink is never an optimizer parameter).

    schedule[step] = probe ids accumulated into that step. Each forward builds the memory through slot_memory (one
    FP32 -> model-dtype cast; artifact=None, use_cache=False: the unpinned grad path), KL(teacher || student) over
    the answer+EOS positions, AdamW(foreach=False) + warmup-cosine LR + grad clip. Guard admission before every
    forward, backward and optimizer step; one burst per BURST_STEPS steps; atomic checkpoint every CKPT_EVERY steps,
    resumed from `ckpt` only when its fingerprint matches (recipe, schedule, slot layout, init, `identity` = code /
    model identity, the SDPA `backend`, and the teacher_targets_sha256 of exactly the scheduled targets), else fail
    closed."""
    dev = _dev(reader)
    body = torch.nn.Parameter((comp.body if init_body is None else init_body).detach().clone().float().to(dev))
    opt = torch.optim.AdamW([body], lr=float(lr), weight_decay=0.0, foreach=False)
    steps = len(schedule)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(int(warmup), steps))
    start, losses = 0, []
    fp = None
    if ckpt is not None:
        used = {pid for step in schedule for pid in step}
        fp = _train_fingerprint(comp, body.detach(), schedule, lr, warmup, clip,
                                {**dict(identity or {}), "sdpa_backend": backend,
                                 "teacher_targets_sha256": targets_sha256({p: targets[p] for p in used})})
    if ckpt is not None and ckpt.exists():
        st = torch.load(ckpt, weights_only=True, map_location=dev)
        if st.get("fingerprint") != fp:
            raise RuntimeError(f"{ckpt}: checkpoint fingerprint mismatch (different recipe / schedule / slots / init; "
                               "fail-closed)")
        body.data.copy_(st["body"].to(dev))
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start, losses = int(st["step"]), list(st["losses"])
    with _sdpa_ctx(backend):
        for s0 in range(start, steps, BURST_STEPS):
            pending: list[torch.Tensor] = []
            with _burst(rt, f"{tag}_s{s0}"):
                for step in range(s0, min(steps, s0 + BURST_STEPS)):
                    opt.zero_grad(set_to_none=True)
                    tot = torch.zeros((), device=dev)
                    for pid in schedule[step]:
                        t = targets[pid]
                        a = t["answer_ids"]
                        _admit(rt, f"{tag}_{step}_fwd")
                        logits = reader(input_ids=_ids(t["suffix"] + a[:-1], dev), memory=slot_memory(comp, body),
                                        use_cache=False, logits_to_keep=len(a)).logits[0]
                        loss = kl_topk_other(t, logits).mean() / len(schedule[step])
                        _admit(rt, f"{tag}_{step}_bwd")
                        loss.backward()
                        tot += loss.detach()
                    _admit(rt, f"{tag}_{step}_opt")
                    torch.nn.utils.clip_grad_norm_(body, float(clip), foreach=False)
                    opt.step()
                    sched.step()
                    pending.append(tot)
                    if ckpt is not None and (step + 1) % CKPT_EVERY == 0:
                        losses += torch.stack(pending).tolist()
                        pending = []
                        _save_ckpt(ckpt, body, opt, sched, step + 1, losses, fp)
            if pending:
                losses += torch.stack(pending).tolist()
    if ckpt is not None:
        _save_ckpt(ckpt, body, opt, sched, steps, losses, fp)
    return body.detach(), {"steps": steps, "loss_first": losses[0] if losses else None,
                           "loss_last": losses[-1] if losses else None,
                           "loss_curve": losses[::max(1, steps // 20)], "finite": all(map(math.isfinite, losses))}


@torch.no_grad()
def step0_equal(reader: GatedLatentReader, comp: CompressedKV, ids: Sequence[int]) -> dict[str, Any]:
    """Distilled init (FP32 master parameter through slot_memory) vs zero-SGD memory: bitwise-equal logits."""
    body = torch.nn.Parameter(comp.body.detach().clone())
    a = answer_logits(reader, ids, slot_memory(comp), 2)
    b = answer_logits(reader, ids, slot_memory(comp, body), 2)
    return {"max_abs_logit_diff": float((a.float() - b.float()).abs().max()), "passed": bool(torch.equal(a, b))}


# --------------------------------------------------------------------------- evaluation


class Evaluator:
    """Greedy predictions over held-out probes for one arm (prepared memory / forked text prefix / plain prompt)."""

    def __init__(self, reader: GatedLatentReader, P: Prompts, rt: Any, stop: set[int], n_new: int = MAX_NEW_TOKENS,
                 per_burst: int = 8) -> None:
        self.reader, self.P, self.rt, self.stop, self.n_new, self.per_burst = reader, P, rt, stop, n_new, per_burst

    def predict(self, question: str, *, memory: Any = None, pcache: DynamicCache | None = None,
                context: Sequence[int] = (), tag: str = "q") -> str:
        plain = memory is None and pcache is None
        ids = (self.P.pre + list(context) if plain else []) + self.P.suffix(question)
        past = None if pcache is None else fork_cache(pcache)
        toks = greedy(self.reader, ids, memory=memory, past=past, rt=self.rt, tag=tag, n_new=self.n_new)
        return self.P.ptok.decode(_cut(toks, self.stop))

    def run(self, probes: Sequence[Mapping[str, Any]], *, tag: str, **arm: Any) -> dict[str, str]:
        out = {}
        for s in range(0, len(probes), self.per_burst):
            with _burst(self.rt, f"{tag}_{s}"):
                for pr in probes[s:s + self.per_burst]:
                    _admit(self.rt, f"{tag}_{pr['id']}")
                    out[pr["id"]] = self.predict(pr["question"], tag=f"{tag}_{pr['id']}", **arm)
        return out


def ems(preds: Mapping[str, str], probes: Sequence[Mapping[str, Any]],
        golds: Mapping[str, str] | None = None) -> dict[str, float]:
    return {q["id"]: answer_em(preds[q["id"]], q["answer"] if golds is None else golds[q["id"]])
            for q in probes if q["id"] in preds}


def _mean(d: Mapping[str, float], ids: Sequence[str] | None = None) -> float | None:
    return _rate([d[k] for k in (d if ids is None else ids) if k in d])


def _drop(pre: Mapping[str, float], post: Mapping[str, float], ids: Sequence[str]) -> float | None:
    a, b = _mean(pre, ids), _mean(post, ids)
    return None if a is None or b is None else a - b


def _by_hop(world: Mapping[str, Any], hop: str, pairs: set[int] | None = None) -> list[dict[str, Any]]:
    return [q for q in world["heldout_probes"] if q["hop"] == hop and (pairs is None or q["pair"] in pairs)]


def screen_pairs(ev: Evaluator, world: Mapping[str, Any], pcache: DynamicCache) -> dict[str, Any]:
    """Pair i qualifies iff on BOTH 2-hop templates: closed-book, A-alone and B-alone EM 0 and full-corpus oracle EM 1
    (the oracle reads a fork of the immutable corpus prefix cache)."""
    P, rows = ev.P, {}
    conds = {"closed_book": lambda i: {}, "A_alone": lambda i: {"context": P.doc(f"A{i}")},
             "B_alone": lambda i: {"context": P.doc(f"B{i}")}, "full_corpus_oracle": lambda i: {"pcache": pcache}}
    for i in range(world["n_pairs"]):
        r: dict[str, Any] = {c: [] for c in conds}
        for q in _by_hop(world, "2hop", {i}):
            for c, arm in conds.items():
                with _burst(ev.rt, f"screen_{q['id']}_{c}"):  # one burst per arm generation: paced after each
                    _admit(ev.rt, f"screen_{q['id']}_{c}")
                    r[c].append(answer_em(ev.predict(q["question"], tag=f"s_{q['id']}_{c}", **arm(i)), q["answer"]))
        r["qualified"] = (all(v == 0.0 for c in ("closed_book", "A_alone", "B_alone") for v in r[c])
                          and all(v == 1.0 for v in r["full_corpus_oracle"]))
        rows[str(i)] = r
    q = sorted(int(i) for i, r in rows.items() if r["qualified"])
    need = math.ceil(MIN_QUALIFY * world["n_pairs"] / N_PAIRS)
    return {"pairs": rows, "qualified": q, "n_qualified": len(q), "min_qualify": need, "oracle_valid": len(q) >= need,
            "rates": {c: _rate([v for r in rows.values() for v in r[c]]) for c in conds}}


def _one_hop(ev: Evaluator, world: Mapping[str, Any], tag: str, **arm: Any) -> dict[str, float | None]:
    """Held-out single-hop phrasing EM per hop."""
    return {h: _mean(ems(ev.run(qs, tag=f"{tag}_{h}", **arm), qs)) for h in ("A", "B") for qs in [_by_hop(world, h)]}


# --------------------------------------------------------------------------- resume fingerprints


def gated_reader_sha256() -> str:
    return hashlib.sha256(Path(GR.__file__).read_bytes()).hexdigest()


def weight_shards(model_dir: str | Path) -> dict[str, Any]:
    """Model weight shard metadata: every *.safetensors name + byte size, plus the shard index hash when present."""
    d = Path(model_dir)
    out: dict[str, Any] = {"shards": {p.name: p.stat().st_size for p in sorted(d.glob("*.safetensors"))}}
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        out["index_sha256"] = hashlib.sha256(idx.read_bytes()).hexdigest()
    return out


def check_run_fingerprint(state: dict[str, Any], fp: Mapping[str, Any]) -> None:
    """Static run fingerprint (code hashes, model identity + weight shards, recipe, ...): stored on a fresh receipt;
    a resumed receipt must match exactly (its late `bound` values are checked by bind_fingerprint), else fail closed
    before any stage is reused."""
    stored = state.get("run_fingerprint")
    if stored is None:
        state["run_fingerprint"] = {**json.loads(json.dumps(dict(fp))), "bound": {}}
        return
    static = {k: v for k, v in stored.items() if k != "bound"}
    if static != json.loads(json.dumps(dict(fp))):
        drift = sorted(k for k in set(static) | set(fp) if static.get(k) != json.loads(json.dumps(fp.get(k))))
        raise RuntimeError(f"run_fingerprint mismatch on {drift} (fail-closed)")


def bind_fingerprint(fp: dict[str, Any], key: str, value: Any) -> None:
    """Bind a value known only mid-run (SDPA backend, teacher_targets_sha256) into the run fingerprint: the first run
    stores it, a resumed run must reproduce it exactly, else fail closed (the stored value is never overwritten)."""
    bound = fp.setdefault("bound", {})
    if key in bound and bound[key] != value:
        raise RuntimeError(f"run_fingerprint drift on {key!r}: receipt {bound[key]!r} != now {value!r} (fail-closed)")
    bound[key] = value


def record_preflight(state: dict[str, Any], preflight: Mapping[str, Any] | None) -> str | None:
    """Bind the preflighted SDPA backend (None on CPU) BEFORE any stage reuse; a resumed run whose preflight picks a
    different backend fails closed without touching the prior `preflight` record (repeat passes are appended)."""
    backend = None if preflight is None else preflight["chosen"]
    bind_fingerprint(state.setdefault("run_fingerprint", {}), "sdpa_backend", backend)
    if preflight is not None:
        if "preflight" in state:
            state.setdefault("preflight_resumed", []).append(dict(preflight))
        else:
            state["preflight"] = dict(preflight)
    return backend


def withdraw_rebuild_inputs(P: Prompts, world: Mapping[str, Any]) -> tuple[list[int], list[str]]:
    """Post-withdrawal rebuild: the corpus prefix without the withdrawn B_i docs and the single-hop training probes
    whose owning doc survives (zero withdrawn-B_i probes, hence zero old-answer teacher forcing)."""
    gone = {f"B{i}" for i in world["manifests"]["withdraw"]}
    ids = [p["id"] for p in world["train_probes"] if p["owning_doc"] not in gone]
    return P.corpus("withdraw"), ids


# --------------------------------------------------------------------------- world driver


def _stage(state: dict[str, Any], key: str, fn: Callable[[], Any], save: Callable[[], None]) -> Any:
    """Resumable stage: reuse a completed result, else compute, store and atomically save the receipt."""
    if key not in state:
        state[key] = fn()
        save()
    return state[key]


def run_world(reader: GatedLatentReader, ptok: PromptTokenizer, seed: int, *, mode: str, recipe: Mapping[str, Any],
              rt: Any, eos: int, stop: set[int], state: dict[str, Any], save: Callable[[], None],
              ckpt_dir: Path | None = None, slots: Sequence[int] = (M_PRIMARY, M_SECONDARY),
              backend: str | None = None, world_kw: Mapping[str, Any] | None = None, force: bool = False,
              n_new: int = MAX_NEW_TOKENS, identity: Mapping[str, Any] | None = None,
              bind: Callable[[str, Any], None] | None = None) -> dict[str, Any]:
    """The Bet-A protocol for one world into its resumable receipt section `state` (mode dev: 1-hop only).

    Teacher targets are persisted (hash-verified) beside the checkpoints and their teacher_targets_sha256 is bound into
    the run fingerprint via `bind` (default: this world's section) before any training stage uses them."""
    if bind is None:
        bind = lambda k, v: bind_fingerprint(state.setdefault("fingerprint", {}), k, v)
    world = build_world(seed, **(world_kw or {}))
    sha = world_sha256(world)
    if state.setdefault("world_sha256", sha) != sha:
        raise RuntimeError(f"world {seed}: resumed receipt has a different world_sha256 (fail-closed)")
    leak = state["leakage"] = leakage_report(world)
    if not leak["ok"]:
        raise RuntimeError(f"world {seed} leaks: {leak['problems'][:5]}")
    P = Prompts(ptok, world)
    ev = Evaluator(reader, P, rt, stop, n_new)
    prefix = P.corpus("base")
    state["corpus_tokens"] = len(prefix)
    if len(prefix) > CORPUS_TOKEN_CAP:
        raise ValueError(f"corpus {len(prefix)} tokens > {CORPUS_TOKEN_CAP} (workload bound)")
    two_hop = _by_hop(world, "2hop")
    with _burst(rt, f"w{seed}_gate"):
        state["memory_none_gate"] = memory_none_gate(reader, P.pre + P.suffix(two_hop[0]["question"]))
    if not state["memory_none_gate"]["passed"]:
        raise RuntimeError(f"memory=None is not bit-identical to the base model: {state['memory_none_gate']}")
    kv, pcache = prefill(reader, prefix, rt, f"w{seed}_base")  # paces itself: one burst per chunk
    screen = _stage(state, "screen", lambda: screen_pairs(ev, world, pcache), save)
    state.update(oracle_valid=screen["oracle_valid"], n_qualified=screen["n_qualified"], n_pairs=world["n_pairs"])
    dkey = "float32" if next(reader.base_model.parameters()).dtype == torch.float32 else "other"

    def _parity() -> dict[str, Any]:
        qs = ([q for q in two_hop if q["pair"] in set(screen["qualified"])] or two_hop)[:2]
        items = []
        for k, q in enumerate(qs):
            with _burst(rt, f"w{seed}_parity{k}"):
                items.append(parity_item(reader, P, kv, pcache, q["question"], stop, rt, f"w{seed}_par{k}"))
        return {"tol": PARITY_TOL[dkey], "items": items, "passed": parity_passed(items, PARITY_TOL[dkey])}

    parity = _stage(state, "parity", _parity, save)
    if not parity["passed"] and not force:
        raise RuntimeError(f"world {seed}: uncompressed all-layer native-KV parity failed: {parity}")
    if mode == "eval" and not screen["oracle_valid"] and not force:
        return state  # INVALID_ORACLE: no training on this world
    todo = [M for M in slots if not state.setdefault("M", {}).get(str(M), {}).get("done")]
    if not todo:
        return state
    # Scored pairs: qualifying only (force on a world with none, i.e. smoke runs, scores every pair).
    scored = set(screen["qualified"]) or (set(range(world["n_pairs"])) if force else set())
    two_q = [q for q in two_hop if q["pair"] in scored]

    def teacher(name: str, probes: Sequence[Mapping[str, Any]], variant: str = "base", verify: bool = False
                ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Teacher targets, persisted hash-verified beside the checkpoints (a resume reuses the exact bytes instead of
        a re-run that BF16 kernels need not reproduce bitwise). The file is self-bound to (identity, world_sha256,
        variant, probe ids, decode settings, SDPA backend): a stale file from other code / weights / world / backend
        fails closed even when
        the receipt is gone. The hash is bound into the run fingerprint before any training uses the targets."""
        path = None if ckpt_dir is None else ckpt_dir / f"w{seed}_teacher_{name}.pt"
        binding = json.loads(json.dumps({"identity": dict(identity or {}), "world_sha256": sha, "variant": variant,
                                         "probe_ids": sorted(p["id"] for p in probes), "eos": int(eos),
                                         "stop": sorted(map(int, stop)), "verify": bool(verify), "n_new": int(n_new),
                                         "top_k": TOP_K, "sdpa_backend": backend}))
        if path is not None and path.exists():
            st = torch.load(path, weights_only=True)
            tg, stats = st["targets"], st["stats"]
            if st.get("binding") != binding:
                old = st.get("binding") or {}
                drift = sorted(k for k in set(old) | set(binding) if old.get(k) != binding.get(k))
                raise RuntimeError(f"{path}: persisted teacher targets were built under a different identity / world / "
                                   f"variant / probe set / SDPA backend (drift on {drift}; fail-closed)")
            if targets_sha256(tg) != st["sha256"]:
                raise RuntimeError(f"{path}: persisted teacher targets do not match their hash (fail-closed)")
        else:
            tg, stats = teacher_targets(reader, P, probes, rt, eos=eos, stop=stop, variant=variant, verify=verify,
                                        n_new=n_new)
            if path is not None:
                _atomic_torch_save({"targets": tg, "stats": stats, "sha256": targets_sha256(tg), "binding": binding},
                                   path)
        if set(tg) != {p["id"] for p in probes}:
            raise RuntimeError(f"teacher {name}: targets cover {len(tg)} probes, expected {len(probes)} (fail-closed)")
        bind(f"teacher_targets_sha256/w{seed}/{name}", targets_sha256(tg))
        return tg, stats

    targets, state["teacher"] = teacher("base", world["train_probes"], verify=True)
    state["teacher_targets_sha256"] = targets_sha256(targets)
    save()
    train_ids = [p["id"] for p in world["train_probes"]]
    a_ids = [p["id"] for p in world["train_probes"] if p["hop"] == "A"]
    steps, accum, sseed = int(recipe["steps"]), int(recipe["accum"]), int(recipe["seed"])

    def train(comp: CompressedKV, ids: Sequence[str], tgts: Mapping[str, Any], name: str,
              init: torch.Tensor | None = None, n: int = steps, replay: Sequence[str] = ()) -> Any:
        return distill_kv_slots(reader, comp, tgts, make_schedule(ids, n, accum, sseed, replay), rt, lr=recipe["lr"],
                                warmup=recipe["warmup"], clip=recipe["clip"], init_body=init,
                                ckpt=None if ckpt_dir is None else ckpt_dir / f"w{seed}_{name}.pt",
                                tag=f"w{seed}_{name}", backend=backend, identity=identity)

    prep = reader.prepare_memory
    kv_a = text = None
    if mode == "eval":
        text = state.setdefault("text", {})
        if "full_text_oracle" not in text:
            text["memory_none"] = ems(ev.run(two_q, tag="none"), two_q)
            text["full_text_oracle"] = ems(ev.run(two_q, tag="oracle", pcache=pcache), two_q)
            save()
        kv_a, _ = prefill(reader, P.corpus("a_only"), rt, f"w{seed}_aonly", need_cache=False)
    for M in todo:
        res: dict[str, Any] = {}
        with _burst(rt, f"w{seed}_M{M}_compress"):
            comp = compress_kv_normed_logr(kv, M)
            res["step0"] = step0_equal(reader, comp, P.suffix(two_hop[0]["question"]))
        if not res["step0"]["passed"]:
            raise RuntimeError(f"step-0 distilled != zero-SGD at M={M}: {res['step0']}")
        body, res["train"] = train(comp, train_ids, targets, f"M{M}_main")
        zmem, dmem = prep(slot_memory(comp)), prep(slot_memory(comp, body))
        res["one_hop_em"] = {"zero_sgd_normed_logr_negrope": _one_hop(ev, world, f"z1_{M}", memory=zmem),
                             "distilled_kv_slots": _one_hop(ev, world, f"d1_{M}", memory=dmem)}
        if mode == "eval":
            d_all = ems(ev.run(two_hop, tag=f"d2_{M}", memory=dmem), two_hop)  # all pairs: edit / withdraw baselines
            raw = {"distilled_kv_slots": {q["id"]: d_all[q["id"]] for q in two_q},
                   "zero_sgd_normed_logr_negrope": ems(ev.run(two_q, tag=f"z2_{M}", memory=zmem), two_q),
                   "truncated_text_equal_budget": ems(ev.run(two_q, tag=f"t2_{M}", context=prefix[len(P.pre):M]),
                                                      two_q),
                   "memory_none": text["memory_none"], "full_text_oracle": text["full_text_oracle"]}
            with _burst(rt, f"w{seed}_M{M}_aonly_compress"):
                comp_a = compress_kv_normed_logr(kv_a, M)
            body_a, res["train_a_only"] = train(comp_a, a_ids, targets, f"M{M}_aonly")
            raw["distilled_kv_a_only"] = ems(ev.run(two_q, tag=f"a2_{M}", memory=prep(slot_memory(comp_a, body_a))),
                                             two_q)
            res["two_hop_em"] = {k: _mean(v) for k, v in raw.items()}
            res["two_hop_raw"] = raw
            br = _by_hop(world, "bridge")
            res["explicit_bridge_em"] = {
                "zero_sgd_normed_logr_negrope": _mean(ems(ev.run(br, tag=f"zb{M}", memory=zmem), br)),
                "distilled_kv_slots": _mean(ems(ev.run(br, tag=f"db{M}", memory=dmem), br))}
            if M == max(slots):
                res.update(edit_and_withdraw(reader, P, ev, world, comp, body, d_all, targets, train, rt, M, seed,
                                             int(recipe["edit_steps"]), scored, teacher))
            del comp_a, body_a
        res["done"] = True
        state["M"][str(M)] = res
        save()
        del comp, body, zmem, dmem
    del kv, pcache, kv_a
    return state


def edit_and_withdraw(reader: GatedLatentReader, P: Prompts, ev: Evaluator, world: Mapping[str, Any],
                      comp: CompressedKV, body: torch.Tensor, d_all: Mapping[str, float],
                      targets: Mapping[str, Any], train: Callable[..., Any], rt: Any, M: int, seed: int,
                      edit_steps: int, scored: set[int], teacher: Callable[..., Any]) -> dict[str, Any]:
    """Gates are scored strictly on QUALIFYING pairs (`scored`); full-manifest counts / rates are logged alongside.

    Edit (Z -> Z' on the edit manifest): warm continue-training of the trained slots on the revised owning-doc teacher
    (edited B probes alternating with replay) vs revised zero-SGD and a fresh distill of the revised corpus.
    Withdrawal (B docs of the withdraw manifest): S is rebuilt and re-distilled strictly on the post-withdrawal corpus
    (prefill and self-study targets both omit every withdrawn B_i: zero withdrawn-B_i probes, zero old-answer teacher
    forcing); the old answer rate is read on qualifying withdrawn pairs, the drop on qualifying unwithdrawn pairs.
    Reassignment (Y swapped within family): text oracle, zero-SGD and a fresh distill of the reassigned corpus
    (diagnostic, no gate). pre_edit / pre_withdraw / unedited baselines are the trained slots' 2-hop EM (d_all)."""
    man = world["manifests"]
    two_hop = _by_hop(world, "2hop")
    Q = set(scored)
    E_all, W_all = set(man["edit"]), set(man["withdraw"])
    E, W = E_all & Q, W_all & Q
    ids_in = lambda S: [q["id"] for q in two_hop if q["pair"] in S]
    P_all = {q["pair"] for q in two_hop}
    prep = reader.prepare_memory
    gold = lambda var: {q["id"]: expected_answer(world, q, var) for q in two_hop}
    all_train = [p["id"] for p in world["train_probes"]]
    kv_e, _ = prefill(reader, P.corpus("edit"), rt, f"w{seed}_edit", need_cache=False)
    with _burst(rt, f"w{seed}_edit_compress"):
        comp_e = compress_kv_normed_logr(kv_e, M)
        del kv_e
    edit_probes = [p for p in world["train_probes"] if p["hop"] == "B" and p["pair"] in E_all]
    t_edit, _ = teacher(f"edit_M{M}", edit_probes, "edit")
    tg = {**targets, **t_edit}
    replay = [p["id"] for p in world["train_probes"] if p["pair"] not in E_all]
    warm, warm_log = train(comp, [p["id"] for p in edit_probes], tg, f"M{M}_editwarm", body, edit_steps, replay)
    fresh, fresh_log = train(comp_e, all_train, tg, f"M{M}_editfresh")
    eq_all = [q for q in two_hop if q["pair"] in E_all]
    p_warm = ev.run(two_hop, tag=f"ew{M}", memory=prep(slot_memory(comp, warm)))
    g_new = gold("edit")
    s_new, s_old = ems(p_warm, two_hop, g_new), ems(p_warm, two_hop)
    s_rz = ems(ev.run(eq_all, tag=f"ez{M}", memory=prep(slot_memory(comp_e))), eq_all, g_new)
    s_fr = ems(ev.run(eq_all, tag=f"ef{M}", memory=prep(slot_memory(comp_e, fresh))), eq_all, g_new)
    edit = {"n_manifest": len(E_all), "n_qualifying": len(E), "n_unedited_qualifying": len(Q - E_all),
            "new": _mean(s_new, ids_in(E)), "old": _mean(s_old, ids_in(E)), "pre_edit": _mean(d_all, ids_in(E)),
            "unedited_drop": _drop(d_all, s_old, ids_in(Q - E_all)),
            "revised_zero_sgd_new": _mean(s_rz, ids_in(E)), "fresh_new": _mean(s_fr, ids_in(E)),
            "all_manifest": {"new": _mean(s_new, ids_in(E_all)), "old": _mean(s_old, ids_in(E_all)),
                             "pre_edit": _mean(d_all, ids_in(E_all)), "revised_zero_sgd_new": _mean(s_rz),
                             "fresh_new": _mean(s_fr), "unedited_drop": _drop(d_all, s_old, ids_in(P_all - E_all))},
            "warm_steps": edit_steps, "warm_train": warm_log, "fresh_train": fresh_log}
    del comp_e, fresh, warm
    prefix_w, wd_ids = withdraw_rebuild_inputs(P, world)
    kv_w, _ = prefill(reader, prefix_w, rt, f"w{seed}_withdraw", need_cache=False)
    with _burst(rt, f"w{seed}_withdraw_compress"):
        comp_w = compress_kv_normed_logr(kv_w, M)
        del kv_w
    # Surviving owning docs are byte-identical to the base corpus, so their base targets are reused (filtered).
    rebuilt, rebuilt_log = train(comp_w, wd_ids, {pid: targets[pid] for pid in wd_ids}, f"M{M}_withdraw")
    s_w = ems(ev.run(two_hop, tag=f"wr{M}", memory=prep(slot_memory(comp_w, rebuilt))), two_hop)
    withdraw = {"n_manifest": len(W_all), "n_qualifying": len(W), "n_unwithdrawn_qualifying": len(Q - W_all),
                "old": _mean(s_w, ids_in(W)), "pre_withdraw": _mean(d_all, ids_in(W)),
                "unedited_drop": _drop(d_all, s_w, ids_in(Q - W_all)),
                "all_manifest": {"old": _mean(s_w, ids_in(W_all)), "pre_withdraw": _mean(d_all, ids_in(W_all)),
                                 "unedited_drop": _drop(d_all, s_w, ids_in(P_all - W_all))},
                "rebuild": {"corpus_tokens": len(prefix_w), "n_train_probes": len(wd_ids)}, "train": rebuilt_log}
    del comp_w, rebuilt
    reassign: dict[str, Any] = {"n_pairs": 0}
    R = {i for pr in man["reassign"] for i in pr}
    if R:
        kv_r, pc_r = prefill(reader, P.corpus("reassign"), rt, f"w{seed}_reassign")
        with _burst(rt, f"w{seed}_reassign_compress"):
            comp_r = compress_kv_normed_logr(kv_r, M)
            del kv_r
        rq = [q for q in two_hop if q["pair"] in R]
        g_ra = gold("reassign")
        p_or = ev.run(rq, tag="ro", pcache=pc_r)
        del pc_r  # the text-oracle prefix cache is not held through the distill
        p_z = ev.run(rq, tag="rz", memory=prep(slot_memory(comp_r)))
        a_r = [p for p in world["train_probes"] if p["hop"] == "A" and p["pair"] in R]
        t_r, _ = teacher(f"reassign_M{M}", a_r, "reassign")  # A probes answer the swap partner's Y
        dist_r, dist_r_log = train(comp_r, all_train, {**targets, **t_r}, f"M{M}_reassign")
        p_d = ev.run(rq, tag="rd", memory=prep(slot_memory(comp_r, dist_r)))
        reassign = {"n_pairs": len(R), "full_text_oracle_new": _mean(ems(p_or, rq, g_ra)),
                    "full_text_oracle_old": _mean(ems(p_or, rq)), "zero_sgd_new": _mean(ems(p_z, rq, g_ra)),
                    "zero_sgd_old": _mean(ems(p_z, rq)), "distilled_kv_slots_new": _mean(ems(p_d, rq, g_ra)),
                    "distilled_kv_slots_old": _mean(ems(p_d, rq)), "distilled_train": dist_r_log}
        del comp_r, dist_r
    return {"edit": edit, "withdraw": withdraw, "reassign": reassign}


# --------------------------------------------------------------------------- receipts + CLI


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def joint_reader(base: torch.nn.Module) -> GatedLatentReader:
    L = int(base.config.num_hidden_layers)
    return GatedLatentReader(base, d_atlas=D_ATLAS, attach_layers=list(range(L)), attachment_mode="joint",
                             memory_rope_mode="negative", fixed_joint_bias=0.0).eval()


def _telemetry(rt: Any) -> dict[str, Any]:
    t = rt.telemetry()
    t["guard_summary"] = t.pop("guard", None)
    return t


def run_protocol(reader: GatedLatentReader, ptok: PromptTokenizer, *, mode: str, seeds: Sequence[int],
                 recipe: Mapping[str, Any], rt: Any, eos: int, stop: set[int], state: dict[str, Any],
                 save: Callable[[], None], ckpt_dir: Path | None, backend: str | None = None,
                 infer_backends: Sequence[str] | None = None, slots: Sequence[int] = (M_PRIMARY, M_SECONDARY),
                 world_kw: Mapping[str, Any] | None = None, force: bool = False,
                 n_new: int = MAX_NEW_TOKENS, identity: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """All worlds, then the verdict. `backend` (the preflighted fused backend) is pinned inside training only;
    every no-grad forward (prefill, screening, teacher, decode) runs under `infer_backends` (fused-only on CUDA).
    `identity` (code / model identity) is bound into every training checkpoint fingerprint; late values (SDPA backend,
    teacher_targets_sha256) are bound into state["run_fingerprint"] and must match on resume."""
    worlds = state.setdefault("worlds", {})
    bind = lambda k, v: bind_fingerprint(state.setdefault("run_fingerprint", {}), k, v)
    bind("sdpa_backend", backend)
    with _sdpa_ctx(infer_backends):
        for seed in seeds:
            run_world(reader, ptok, seed, mode=mode, recipe=recipe, rt=rt, eos=eos, stop=stop,
                      state=worlds.setdefault(str(seed), {}), save=save, ckpt_dir=ckpt_dir, slots=slots,
                      backend=backend, world_kw=world_kw, force=force, n_new=n_new, identity=identity, bind=bind)
            gc.collect()
    state["verdict"] = (decide_verdict(worlds, max(slots), min(slots)) if mode == "eval"
                        else {"verdict": "DEV_CALIBRATION_ONLY", "final": False})
    state["telemetry"] = _telemetry(rt)
    save()
    return state


def run_smoke_tiny(out_dir: Path | None = None) -> dict[str, Any]:
    """Tiny FP32 donor + hashed tokenizer on CPU: the full eval protocol end to end (forced past the oracle and
    parity gates, which a random donor cannot pass), then an idempotent resume pass from the receipt + checkpoints."""
    t0 = time.perf_counter()
    ptok = PromptTokenizer(SmokeTokenizer(), SYSTEM_PROMPT)
    reader = joint_reader(tiny_donor(num_layers=2, vocab=4096, max_pos=2048))
    rt = _Runtime("cpu")
    recipe = {**RECIPE, "steps": 2, "accum": 2, "warmup": 1, "edit_steps": 2}
    kw = dict(mode="eval", seeds=(7,), recipe=recipe, rt=rt, eos=2, stop={0, 2}, slots=(24, 12),
              world_kw={"n_pairs": 16, "n_edit": 4, "n_withdraw": 4, "n_reassign": 8, "n_bridge": 2},
              force=True, n_new=3,
              identity={"script_sha256": script_sha256(), "gated_reader_sha256": gated_reader_sha256()})
    with contextlib.ExitStack() as stack:
        stack.callback(reader.remove_hooks)
        d = Path(stack.enter_context(tempfile.TemporaryDirectory())) if out_dir is None else Path(out_dir)
        out = d / "smoke.json"
        state: dict[str, Any] = {}
        run_protocol(reader, ptok, state=state, save=lambda: _atomic_write_text(out, json.dumps(state, indent=2)),
                     ckpt_dir=d / "ckpt", **kw)
        resumed = json.loads(out.read_text(encoding="utf-8"))
        before = json.dumps(resumed["worlds"], sort_keys=True)
        run_protocol(reader, ptok, state=resumed, ckpt_dir=d / "ckpt", **kw,
                     save=lambda: _atomic_write_text(d / "smoke_resume.json", json.dumps(resumed, indent=2)))
        return {"verdict": state["verdict"], "worlds": state["worlds"],
                "resume_identical": json.dumps(resumed["worlds"], sort_keys=True) == before,
                "ckpts": sorted(p.name for p in (d / "ckpt").glob("*.pt")), "seconds": time.perf_counter() - t0}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=" ".join(__doc__.split("\n\n")[0].split()))
    ap.add_argument("--mode", choices=("dev", "eval"), default="dev",
                    help="dev: seed 99 only, 1-hop calibration of the recipe; eval: seeds 0,1, frozen recipe, all arms")
    ap.add_argument("--model-dir", type=Path, default=None, help="local Qwen3 snapshot (default: cached Qwen3-1.7B)")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--out", type=Path, default=None, help="receipt JSON (atomic; checkpoints in <out>.ckpt/)")
    ap.add_argument("--resume", action="store_true")
    for k in ("lr", "steps", "accum", "warmup", "edit_steps"):
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(RECIPE[k]), default=RECIPE[k])
    ap.add_argument("--smoke-tiny", action="store_true", help="tiny synthetic CPU end-to-end check, no model loads")
    args = ap.parse_args(argv)
    if args.smoke_tiny:
        res = run_smoke_tiny()
        print(json.dumps({k: res[k] for k in ("verdict", "resume_identical", "ckpts", "seconds")}, indent=2))
        return 0 if res["resume_identical"] else 1
    recipe = {**RECIPE, **{k: getattr(args, k) for k in ("lr", "steps", "accum", "warmup", "edit_steps")}}
    if not (math.isfinite(recipe["lr"]) and recipe["lr"] > 0 and recipe["steps"] >= 1 and recipe["accum"] >= 1):
        raise SystemExit("--lr must be finite > 0 and --steps / --accum >= 1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = args.model_dir or _discover(MODEL_REPO)
    if model_dir is None:
        raise SystemExit("--model-dir is required (no cached Qwen3-1.7B found)")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is unavailable")
    seeds = DEV_SEEDS if args.mode == "dev" else EVAL_SEEDS
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    out = args.out or ROOT / f"data_local/bet_a_distilled_kv_{args.mode}.json"
    identity = {"script_sha256": script_sha256(), "gated_reader_sha256": gated_reader_sha256(),
                "model_identity": model_identity(model_dir), "weight_shards": weight_shards(model_dir)}
    fp = {**identity, "model_dir": str(model_dir), "mode": args.mode, "seeds": list(seeds), "recipe": recipe,
          "device": args.device, "dtype": str(dtype), "slots": [M_PRIMARY, M_SECONDARY], "top_k": TOP_K,
          "max_new_tokens": MAX_NEW_TOKENS, "train_backends": list(TRAIN_BACKENDS)}
    ckpt_dir = Path(str(out) + ".ckpt")
    if not args.resume and (out.exists() or (ckpt_dir.is_dir() and any(ckpt_dir.iterdir()))):
        raise SystemExit(f"{out} or its checkpoints in {ckpt_dir} exist; pass --resume or remove both")
    state = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    try:
        check_run_fingerprint(state, fp)  # before any model load or stage reuse
    except RuntimeError as exc:
        raise SystemExit(f"{out}: {exc}") from None
    out.parent.mkdir(parents=True, exist_ok=True)
    save = lambda: _atomic_write_text(out, json.dumps(state, indent=2))
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    ptok = PromptTokenizer(tok, SYSTEM_PROMPT)
    eos = int(tok.convert_tokens_to_ids("<|im_end|>"))
    stop = {eos, int(tok.eos_token_id)} | ({int(tok.pad_token_id)} if tok.pad_token_id is not None else set())
    session = (gpu_session(f"Bet A distilled KV ({args.mode})") if args.device == "cuda"
               else contextlib.nullcontext(None))
    with session as admit:
        def _work() -> None:
            base = reader = None
            try:
                state["host_ram_before_load_gb"], _est = check_load_headroom(model_dir, args.device, dtype)
                base = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=dtype, attn_implementation="sdpa",
                                                            local_files_only=True).eval()
                n_params = sum(p.numel() for p in base.parameters())
                rt = _Runtime(args.device, None if admit is None else admit(n_params))
                if rt.guard is not None:  # 72 / 68 / 76 C, strictly within GpuThermalGuard.HARD_MAX_TEMP_C = 76.0
                    rt.guard.soft_temp_c = 72.0
                    rt.guard.resume_temp_c = 68.0
                    rt.guard.max_temp_c = 76.0
                rt.check_ram()
                if args.device == "cuda":
                    c = base.config
                    kv_gb = 2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim * 2 * CORPUS_TOKEN_CAP / 2 ** 30
                    need = n_params * 2 / 2 ** 30 + 6 * kv_gb + 2.0  # weights + corpus KV copies / FP32 compress + slack
                    free = torch.cuda.mem_get_info()[0] / 2 ** 30
                    if free < need:
                        raise RuntimeError(f"free VRAM {free:.2f} GiB < {need:.2f} GiB workload admission")
                    torch.cuda.reset_peak_memory_stats()
                    with _burst(rt, "load"):
                        base = base.to("cuda")
                reader = joint_reader(base)
                # The backend is bound (resume: must match, prior record kept) before any stage is reused.
                backend = record_preflight(state, preflight_cuda_sdpa_backward(reader, rt)
                                           if args.device == "cuda" else None)
                save()
                run_protocol(reader, ptok, mode=args.mode, seeds=seeds, recipe=recipe, rt=rt, eos=eos, stop=stop,
                             state=state, save=save, ckpt_dir=ckpt_dir, backend=backend,
                             infer_backends=FUSED_SDPA_BACKENDS if args.device == "cuda" else None, identity=identity)
            except BaseException as exc:
                _clear_exc_chain(exc)
                raise
            finally:
                if reader is not None:
                    reader.remove_hooks()
                reader = base = None

        try:
            _work()
        finally:
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()  # before the session releases the lease and the local lock
    print(json.dumps({"mode": args.mode, "verdict": state.get("verdict"), "out": str(out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


