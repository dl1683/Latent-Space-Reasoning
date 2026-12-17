"""Native consolidation pilot: does a latent writer suffix G on an immutable exact corpus bank C help?

Worlds: 12 deterministic fresh operations corpora (seed 20261203), 7 memos each, 3 questions:
multihop (Doc 1 project -> liaison, Doc 4 liaison -> vault code; distractor liaisons/codes in
Docs 2-3), revision (Doc 0 cap superseded by Doc 5; Doc 6 unrelated site update), control
(direct lookup in Doc 2). Every answer value is unique across worlds and never a substring of
another, so grading (gold present, no distractor/stale present) and donor pull are unconfounded.

Arms on the same immutable C (one joint exact prefill, never truncated):
exact_C | C_plus_discrete_summary | C_plus_neutral_input_continuation | C_plus_soft_G | C_plus_swapped_G
(world i+1's recorded soft embeds replayed onto world i). All answers: `generate_from_bank`
greedy, newline stop, 24 tokens, no-think chat tail, identical question text across arms.

Launch gates (abort on failure): overflow refusal + exact/writer/chat-template token parity;
inputs_embeds parity + soft-vs-replay self-parity. One thermal burst per world and phase.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import sys
import time
from typing import Any, Callable, Sequence

if not __package__:  # direct `python atlas/benchmarks/<file>.py`: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.benchmarks._output_guard import fresh_untracked_output_path, write_text_exclusive
from atlas.kv_reader import CHAT_QUERY_TAIL, CHAT_SINK_PREFIX, serialize_exact_prefix_units
from atlas.native_generate import generate_from_bank

ROOT = Path(__file__).resolve().parents[2]
_HUB = Path.home() / ".cache/huggingface/hub"
SNAPSHOTS = {
    "qwen3_4b": _HUB / "models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c",
    "qwen3_1.7b": _HUB / "models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
}
SEED = 20261203
N_WORLDS = 12
KINDS = ("multihop", "revision", "control")
ARMS = ("exact_C", "C_plus_discrete_summary", "C_plus_neutral_input_continuation", "C_plus_soft_G",
        "C_plus_swapped_G")
WRITER_PROMPT = (
    "Consolidated working notes for the memos above (resolve every cross-document link and keep "
    "only the latest superseding figures):\n"
)
REPLAY_REL_TOL = 2e-2  # soft (24 single steps) vs replay (one batched prefill): bf16, not bit-exact
COOLDOWN_S = 10.0
DUTY_REST_FRAC = 0.45  # rest >= 0.45 * active  =>  duty <= 1 / 1.45 = 69% (in-burst and between bursts)
PACE_MIN_SLEEP_S = 0.02
PACE_EVERY_LAYERS = 6
CHECKSUM_REL_TOL = 1e-2
GEN = {"max_new_tokens": 24, "latent_steps": 0, "stop_at_newline": True}

_FIRST = ("Mara", "Tobin", "Ilse", "Kofi", "Priya", "Anselm", "Rhea", "Dmitri", "Sela", "Joaquin", "Wren",
          "Hollis", "Noor", "Caspian", "Ottilie", "Bram", "Yusra", "Lennart", "Imani", "Teodor")
_LAST = ("Quell", "Vasko", "Moreau", "Mensah", "Sandor", "Ruiz", "Calloway", "Ferro", "Okonkwo", "Lindqvist",
         "Bastable", "Ivers", "Thorne", "Achebe", "Marchetti", "Pell", "Strand", "Oduya", "Kessler", "Varga")
_WORDS = ("HELIX", "CORVID", "BASALT", "TAMARIND", "LODESTAR", "PERIDOT", "SALTMARSH", "KESTREL", "OBSIDIAN",
          "JUNIPER", "MERIDIAN", "FLINTLOCK", "HALCYON", "CINDER", "TUNDRA", "ZEPHYR", "BRAMBLE", "QUARRY")
_SITES = ("Harlow", "Calder", "Brightwater", "Ostend", "Marrow Point", "Venn Ridge", "Tolle", "Ashby",
          "Corrin Bay", "Duskmoor", "Elling", "Fairhaven", "Gorse Hill", "Inverlea", "Kettering Yard")
_FILLER = (
    "All attachments referenced here are stored in the shared operations drive under the quarterly folder.",
    "Please route questions about this notice to the operations desk rather than replying to the whole list.",
    "Weekly coordination calls continue on Tuesdays at 09:30 local time unless the agenda is empty.",
    "Contractors on site must carry badges at all times and sign the visitor log at the north gate.",
    "The facilities team will publish the revised cleaning rota by the end of the month.",
    "Travel bookings should be made through the approved agency at least ten working days in advance.",
    "Any discrepancy between this notice and an older circular should be reported to the records office.",
    "Equipment returns are processed on Thursdays; late returns are logged against the borrowing team.",
    "Staff working remotely must still complete the monthly security awareness module.",
    "Meeting rooms on the second floor are closed for refurbishment until further notice.",
    "Receipts for petty cash claims must be scanned and attached to the claim within five days.",
    "The canteen will operate reduced hours during the inventory audit week.",
    "Fire wardens are reminded to test the radio handsets before each scheduled drill.",
    "Printed copies of this notice are not controlled; the electronic version is authoritative.",
    "New starters receive their access cards from reception after completing induction.",
    "Shared vehicles must be returned with at least half a tank and the logbook completed.",
    "The quarterly town hall will be streamed for staff who cannot attend in person.",
    "Laptop refresh requests are reviewed in batches at the start of each month.",
    "Visitors arriving after 18:00 must be escorted by a named host from the hosting team.",
    "Courier collections leave from the loading bay at 15:00 on weekdays.",
    "The internal directory is updated nightly; changes may take a day to appear.",
    "Overtime claims require approval from the line manager before payroll closes.",
    "Spill kits are located beside every stairwell and are checked during the monthly walk-through.",
    "Please keep corridor fire doors closed; wedging them open is a reportable breach.",
    "The help desk queue is triaged twice daily, first at 08:00 and again at 13:00.",
    "Archive boxes must be labelled with the retention class before they leave the floor.",
    "Training records are audited annually and missing certificates delay site access.",
    "Hot-desk bookings are released automatically if not confirmed by 10:00.",
    "Supplier invoices without a purchase order number are returned unpaid.",
    "Hearing protection is mandatory in the generator room and the workshop.",
    "The lost property cupboard is cleared at the end of every quarter.",
    "Network maintenance windows are announced at least three days in advance.",
    "Bicycle storage is available in the basement for staff with a registered tag.",
    "First aiders are listed on the noticeboard beside the main lifts.",
    "Confidential waste must go in the locked grey consoles, never the open bins.",
    "Parcel deliveries for individuals are discouraged and may be returned to sender.",
)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def make_worlds(n: int = N_WORLDS, seed: int = SEED) -> list[dict[str, Any]]:
    """Deterministic fresh worlds; every answer/distractor value is globally unique."""
    rng = random.Random(seed)
    names = rng.sample([f"{a} {b}" for a in _FIRST for b in _LAST], 6 * n)
    projects = rng.sample([f"{w}-{k}" for w in _WORDS for k in range(11, 99)], 3 * n)
    sites = rng.sample([f"{s} {t}" for s in _SITES for t in ("North", "South", "Depot", "Yard")], 2 * n)
    pairs = rng.sample([a + b for a in "BCDFGHJKLMNPRSTVWXZ" for b in "ABEKMRTX"], 3 * n)
    codes = [f"{p}-{d}" for p, d in zip(pairs, rng.sample(range(1000, 10000), 3 * n))]
    caps = [f"${k // 1000},{k % 1000:03d}" for k in (x * 100 for x in rng.sample(range(210, 990), 3 * n))]
    worlds = []
    for i in range(n):
        p, p2, p3 = projects[3 * i : 3 * i + 3]
        liaison, l2, l3, officer, officer2, director = names[6 * i : 6 * i + 6]
        site, site2 = sites[2 * i : 2 * i + 2]
        v, v2, v3 = codes[3 * i : 3 * i + 3]
        old, new, cap3 = caps[3 * i : 3 * i + 3]
        fill = rng.sample(_FILLER, len(_FILLER))
        memo = f"FIN-{rng.randint(100, 999)}"
        f = lambda k: " ".join(fill[5 * k + j] for j in range(5))  # noqa: E731  (35 distinct of 36)
        docs = [
            f"OPERATIONS MEMO {memo} - Finance Office. Subject: quarterly budget for Project {p}. The approved "
            f"quarterly budget cap for Project {p} is {old}. Spending above the cap requires written sign-off "
            f"from the program director, {director}. {f(0)}",
            f"STAFFING ROSTER - Field Coordination. Project {p} is coordinated by field liaison {liaison}. "
            f"Project {p2} is coordinated by field liaison {l2}. Project {p3} is coordinated by field liaison "
            f"{l3}. Liaisons rotate every two quarters and hand over open tickets in writing. {f(1)}",
            f"SITE NOTICE - {site}. The site safety officer at {site} is {officer}. Field liaison {l2} is "
            f"assigned vault access code {v2} for the {site} archive room. {f(2)}",
            f"SECURITY BULLETIN - Records Unit. Field liaison {l3} is assigned vault access code {v3}. The site "
            f"safety officer at {site2} is {officer2}. Lost codes must be reported within one hour. {f(3)}",
            f"VAULT REGISTRY UPDATE - Records Unit. Field liaison {liaison} is assigned vault access code {v}. "
            f"Codes are personal, non-transferable, and rotated only by the records office. {f(4)}",
            f"BUDGET REVISION - supersedes memo {memo}. Effective immediately, the quarterly budget cap for "
            f"Project {p} is revised to {new}. The earlier figure of {old} no longer applies. {f(5)}",
            f"SITE UPDATE - {site2}. Parking at {site2} expands to {rng.randint(120, 480)} spaces next month. The "
            f"quarterly budget cap for Project {p3} remains {cap3}. {officer2} will run the next fire drill. {f(6)}",
        ]
        questions = [
            {"kind": "multihop", "q": f"What vault access code is assigned to the field liaison who coordinates Project {p}?",
             "gold": v, "distractors": [v2, v3]},
            {"kind": "revision", "q": f"What is the current quarterly budget cap for Project {p}?",
             "gold": new, "stale": old, "distractors": [old, cap3]},
            {"kind": "control", "q": f"Who is the site safety officer at {site}?", "gold": officer, "distractors": [officer2]},
        ]
        worlds.append({"world": i, "docs": docs, "questions": questions})
    vals = sorted({_norm(x) for w in worlds for q in w["questions"] for x in (q["gold"], *q["distractors"])})
    clash = [(a, b) for a in vals for b in vals if a != b and a in b]
    if clash:
        raise AssertionError(f"answer values overlap: {clash[:3]}")
    return worlds


def grade(pred: str, q: dict[str, Any]) -> bool:
    """Gold value present and no stale/distractor value present (normalized alnum match)."""
    p = _norm(pred)
    return _norm(q["gold"]) in p and not any(_norm(d) in p for d in q["distractors"])


def exact_suffix(q: str) -> str:
    return f"Question: {q}\nReply with ONLY the exact answer value.{CHAT_QUERY_TAIL}"


def g_suffix(q: str) -> str:
    return f"\n{exact_suffix(q)}"


def _answers(reader: Any, bank: Any, world: dict[str, Any], suffix: Callable[[str], str], pace: Any,
             *, mask_c_len: int | None = None) -> list[str]:
    if mask_c_len is None:
        return [generate_from_bank(reader, bank, suffix(q["q"]), checkpoint_fn=pace, **GEN)["text"] for q in world["questions"]]
    import torch

    vis = torch.ones((reader.n_layers, reader.n_kv_heads, int(bank[2])), dtype=torch.bool, device=reader.device)
    vis[:, :, reader.sink_len : int(mask_c_len)] = False
    with reader.kv_mask(vis):
        return [generate_from_bank(reader, bank, suffix(q["q"]), checkpoint_fn=pace, **GEN)["text"] for q in world["questions"]]


def _mib(bank: Any) -> float:
    return round(2 * bank[0].numel() * bank[0].element_size() / 2**20, 2)


def _checksum(bank: Any) -> tuple[float, float, tuple[int, ...]]:
    """fp32-accumulated sums (no full-tensor upcast temp) + shape."""
    import torch

    k, v = bank[0], bank[1]
    return float(k.sum(dtype=torch.float32)), float(v.sum(dtype=torch.float32)), tuple(k.shape)


def _token_ids_sha256(ids: Any) -> str:
    """Hash a canonical token-ID stream with a versioned, endian-stable encoding."""
    import torch

    values = ids.detach().to(device="cpu", dtype=torch.int64).contiguous().view(-1).tolist()
    h = hashlib.sha256(b"latent-atlas-token-ids-v1\0")
    h.update(struct.pack("<Q", len(values)))
    for token_id in values:
        value = int(token_id)
        if value < 0:
            raise ValueError(f"token IDs must be nonnegative, got {value}")
        h.update(struct.pack("<Q", value))
    return h.hexdigest()


def _bank_sha256(bank: Any, *, chunk_bytes: int = 32 << 20) -> str:
    """Hash exact K/V bank bytes in bounded chunks, including dtype and shape."""
    import torch

    if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes < 1:
        raise ValueError("chunk_bytes must be a positive integer")
    h = hashlib.sha256(b"latent-atlas-kv-bank-v1\0")
    for name, tensor in ((b"k", bank[0]), (b"v", bank[1])):
        if not isinstance(tensor, torch.Tensor) or not tensor.is_contiguous():
            raise ValueError(f"{name.decode()} bank tensor must be contiguous")
        h.update(name)
        dtype = str(tensor.dtype).encode("ascii")
        h.update(struct.pack("<I", len(dtype)))
        h.update(dtype)
        h.update(struct.pack("<I", tensor.ndim))
        for dim in tensor.shape:
            h.update(struct.pack("<Q", int(dim)))
        raw = tensor.detach().view(torch.uint8).reshape(-1)
        h.update(struct.pack("<Q", int(raw.numel())))
        for start in range(0, int(raw.numel()), chunk_bytes):
            block = raw[start : start + chunk_bytes].to(device="cpu").contiguous()
            h.update(memoryview(block.numpy()))
            del block
    return h.hexdigest()


def _check_same_c(a: Sequence[Any], b: Sequence[Any], label: str) -> None:
    """Fail closed if a rebuilt C differs from the original (shape exact, finite sums within CHECKSUM_REL_TOL)."""
    import math

    vals = [float(x) for x in tuple(a[:2]) + tuple(b[:2])]
    ok = (
        tuple(a[2]) == tuple(b[2])
        and all(math.isfinite(v) for v in vals)
        and all(
            abs(float(x) - float(y)) <= CHECKSUM_REL_TOL * max(abs(float(x)), abs(float(y)), 1.0)
            for x, y in zip(a[:2], b[:2])
        )
    )
    if not ok:
        raise RuntimeError(f"rebuilt C mismatch at {label}: pass1={tuple(a)} pass2={tuple(b)}")


def gate1_token_parity(reader: Any, worlds: Sequence[dict[str, Any]], max_total_tokens: int) -> dict[str, Any]:
    tok = reader.tokenizer
    enc = lambda s, sp: tok(s, add_special_tokens=sp)["input_ids"]  # noqa: E731
    try:
        reader.exact_corpus_bank(worlds[0]["docs"], max_total_tokens=16)
        overflow_refused = False
    except ValueError:
        overflow_refused = True
    sink = list(enc(CHAT_SINK_PREFIX, True))
    nl = enc("\n", False)
    exact_ok = writer_ok = g_ok = template_ok = True
    lens = []
    for w in worlds:
        body = serialize_exact_prefix_units(w["docs"])  # the exact stream exact_corpus_bank prefills
        joint = list(enc(CHAT_SINK_PREFIX + body, True))
        lens.append(len(joint))
        exact_ok &= joint[: len(sink)] == sink
        writer_ok &= enc(CHAT_SINK_PREFIX + body + WRITER_PROMPT, True) == joint + enc(WRITER_PROMPT, False)
        for q in w["questions"]:
            sfx = exact_suffix(q["q"])
            exact_ok &= enc(CHAT_SINK_PREFIX + body + sfx, True) == joint + enc(sfx, False)
            g_ok &= enc(g_suffix(q["q"]), False) == nl + enc(sfx, False)
            content = body + sfx[: -len(CHAT_QUERY_TAIL)]
            tmpl = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            template_ok &= tmpl == CHAT_SINK_PREFIX + body + sfx
    c0 = reader.exact_corpus_bank(worlds[0]["docs"], max_total_tokens=max_total_tokens)
    bank_len_ok = c0[2] == lens[0]
    del c0
    return {
        "overflow_refused": overflow_refused, "exact_suffix_parity": exact_ok, "writer_parity": writer_ok,
        "g_suffix_lone_newline": g_ok, "chat_template_parity": template_ok, "bank_len_matches_ids": bank_len_ok,
        "world_tokens": lens, "fits_budget": max(lens) <= max_total_tokens,
        "passed": all((overflow_refused, exact_ok, writer_ok, g_ok, template_ok, bank_len_ok, max(lens) <= max_total_tokens)),
    }


def gate2_latent_parity(reader: Any, world: dict[str, Any], cfg: dict[str, Any], max_total_tokens: int, pace: Any) -> dict[str, Any]:
    c = reader.exact_corpus_bank(world["docs"], max_total_tokens=max_total_tokens)
    emb = reader.verify_inputs_embeds_parity(c)
    c_len = c[2]
    tail = slice(-cfg["n_steps"], None)  # only the appended G slots can differ
    # Never hold soft and replay banks together: keep only the small soft G slice (CPU fp32).
    soft, m_soft = reader.consolidate_bank(c, WRITER_PROMPT, mode="soft", checkpoint_fn=pace, **cfg)
    soft_len = soft[2]
    g_k, g_v = soft[0][:, :, tail].float().cpu(), soft[1][:, :, tail].float().cpu()
    a_soft = _answers(reader, soft, world, g_suffix, pace)
    del soft
    rep, _ = reader.consolidate_bank(c, WRITER_PROMPT, mode="replay", n_steps=cfg["n_steps"],
                                     replay_embeds=m_soft["recorded_embeds"], checkpoint_fn=pace)
    del c
    len_ok = soft_len == rep[2] == c_len + m_soft["writer_tokens"] + cfg["n_steps"]
    r_k, r_v = rep[0][:, :, tail].float().cpu(), rep[1][:, :, tail].float().cpu()
    a_rep = _answers(reader, rep, world, g_suffix, pace)
    del rep
    diff = float(max((g_k - r_k).abs().max(), (g_v - r_v).abs().max()))
    scale = float(max(g_k.abs().max(), g_v.abs().max()))
    del g_k, g_v, r_k, r_v
    rel = diff / max(scale, 1e-12)
    return {
        "inputs_embeds": emb, "replay_len_ok": len_ok, "replay_kv_max_abs_diff": diff, "replay_kv_rel_diff": rel,
        "replay_answers_identical": a_soft == a_rep, "answers": a_soft,
        "passed": bool(emb["passed"] and len_ok and rel <= REPLAY_REL_TOL and a_soft == a_rep),
    }


def eval_world_phase_a(reader: Any, world: dict[str, Any], cfg: dict[str, Any], max_total_tokens: int, pace: Any,
                       *, mask_c: bool = False) -> dict[str, Any]:
    """Arms 1-4 on one immutable C; returns preds, soft recorded embeds (CPU) and bank sizes."""
    source_ids = reader.strict_exact_prefix_ids(world["docs"], max_total_tokens=max_total_tokens)
    source_token_count = int(source_ids.shape[1])
    source_token_ids_sha256 = _token_ids_sha256(source_ids)
    del source_ids
    c = reader.exact_corpus_bank(world["docs"], max_total_tokens=max_total_tokens)
    c_tokens = int(c[2])
    if source_token_count != c_tokens:
        raise RuntimeError("canonical source token stream length changed between receipt hash and corpus prefill")
    preds = {"exact_C": _answers(reader, c, world, exact_suffix, pace)}
    out: dict[str, Any] = {"c_tokens": c_tokens, "source_token_ids_sha256": source_token_ids_sha256,
                           "c_mib": _mib(c), "c_checksum": _checksum(c), "c_bank_sha256": _bank_sha256(c)}
    if mask_c:
        out["empty_preds"] = _answers(reader, c, world, exact_suffix, pace, mask_c_len=c_tokens)
    mc = c_tokens if mask_c else None
    for arm, mode in (("C_plus_discrete_summary", "discrete"),
                      ("C_plus_neutral_input_continuation", "neutral"), ("C_plus_soft_G", "soft")):
        g, meta = reader.consolidate_bank(c, WRITER_PROMPT, mode=mode, checkpoint_fn=pace, **cfg)
        preds[arm] = _answers(reader, g, world, g_suffix, pace, mask_c_len=mc)
        if mode == "discrete":
            out["discrete_text"] = meta["discrete_text"][:240]
        if mode == "soft":
            out["recorded_embeds"] = meta["recorded_embeds"]
            out["cg_mib"] = _mib(g)
        del g
    del c
    out["preds"] = preds
    return out


def eval_world_phase_b(reader: Any, world: dict[str, Any], donor_embeds: Any, cfg: dict[str, Any], max_total_tokens: int, pace: Any,
                       *, mask_c: bool = False) -> dict[str, Any]:
    """Arm 5: donor world's recorded soft embeds replayed onto this world's rebuilt C + writer prompt."""
    source_ids = reader.strict_exact_prefix_ids(world["docs"], max_total_tokens=max_total_tokens)
    source_token_count = int(source_ids.shape[1])
    source_token_ids_sha256 = _token_ids_sha256(source_ids)
    del source_ids
    c = reader.exact_corpus_bank(world["docs"], max_total_tokens=max_total_tokens)
    c_tokens = int(c[2])
    if source_token_count != c_tokens:
        raise RuntimeError("canonical source token stream length changed between receipt hash and corpus prefill")
    c_checksum = _checksum(c)
    c_bank_sha256 = _bank_sha256(c)
    g, _ = reader.consolidate_bank(c, WRITER_PROMPT, mode="replay", n_steps=cfg["n_steps"],
                                   replay_embeds=donor_embeds, checkpoint_fn=pace)
    del c
    preds = _answers(reader, g, world, g_suffix, pace, mask_c_len=c_tokens if mask_c else None)
    del g
    return {"preds": preds, "c_checksum": c_checksum, "c_bank_sha256": c_bank_sha256,
            "source_token_ids_sha256": source_token_ids_sha256, "c_tokens": c_tokens}


def _bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10000) -> dict[str, float]:
    import numpy as np

    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    idx = np.random.default_rng(SEED).integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return {"mean_diff": round(float(d.mean()), 4), "ci95": [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]}


def summarize(worlds: Sequence[dict[str, Any]], preds: dict[str, list[list[str]]]) -> dict[str, Any]:
    n = len(worlds)
    per_world = {arm: [sum(grade(p, q) for p, q in zip(preds[arm][i], worlds[i]["questions"])) / 3 for i in range(n)] for arm in ARMS}
    arms = {}
    for arm in ARMS:
        row = {"overall": round(sum(per_world[arm]) / n, 4)}
        for k_i, kind in enumerate(KINDS):
            row[kind] = round(sum(grade(preds[arm][i][k_i], worlds[i]["questions"][k_i]) for i in range(n)) / n, 4)
        arms[arm] = row
    def _pull(i: int, k: int) -> bool:  # donor gold present AND recipient gold absent
        p = _norm(preds["C_plus_swapped_G"][i][k])
        return _norm(worlds[(i + 1) % n]["questions"][k]["gold"]) in p and _norm(worlds[i]["questions"][k]["gold"]) not in p

    pulls = [_pull(i, k) for i in range(n) for k in range(3)]
    return {
        "arms": arms,
        "paired_bootstrap_soft_vs": {o: _bootstrap(per_world["C_plus_soft_G"], per_world[o]) for o in ARMS if o != "C_plus_soft_G"},
        "donor_pull_rate": round(sum(pulls) / len(pulls), 4),
    }


def run(model: str, *, n_worlds: int, n_steps: int, top_k: int, temperature: float,
        max_total_tokens: int, device: str = "cuda:0", mask_c: bool = False) -> dict[str, Any]:
    import torch

    from atlas.benchmarks.native_kv_corpus_pilot import _burst
    from atlas.benchmarks.train_gist_memory import _gpu_job_lock
    from atlas.gpu_guard import GpuThermalGuard, resolve_nvidia_smi_index
    from atlas.kv_reader import NativeKvReader

    snap = SNAPSHOTS[model]
    if not snap.exists():
        raise FileNotFoundError(f"Local snapshot missing: {snap}")
    use_cuda = str(device).startswith("cuda")
    worlds = make_worlds()[:n_worlds]
    cfg = {"n_steps": n_steps, "top_k": top_k, "temperature": temperature}
    guard = (
        GpuThermalGuard(gpu_index=resolve_nvidia_smi_index(0), max_temp_c=75.0, soft_temp_c=71.0, resume_temp_c=68.0,
                        max_burst_seconds=240.0, require_ac=True)
        if use_cuda else None
    )

    last_pace = [time.perf_counter()]

    def pace(label: str) -> None:
        if guard is None:
            return
        # Rest >= DUTY_REST_FRAC x active GPU time since the previous pause (callers sync first).
        active_s = max(0.0, time.perf_counter() - last_pace[0])
        rest_s = max(PACE_MIN_SLEEP_S, DUTY_REST_FRAC * active_s)
        guard.pace(sleep_s=1.2, duty_sleep_s=rest_s)
        guard.checkpoint(label)
        last_pace[0] = time.perf_counter()

    def _layer_pace(_module: Any, _args: Any) -> None:
        if use_cuda:
            torch.cuda.synchronize()
        pace("layer")

    @contextlib.contextmanager
    def paced_burst(label: str):
        t_b = time.perf_counter()
        if guard is None:
            yield
            bursts.append({"burst": label, "seconds": round(time.perf_counter() - t_b, 2),
                           "peak_cuda_reserved_mib": 0.0, "telemetry": {"peak_temp_c": 0.0}})
            return
        last_pace[0] = t_b
        with _burst(guard, label, 0.0, bursts):
            yield
        time.sleep(max(COOLDOWN_S, DUTY_REST_FRAC * (time.perf_counter() - t_b)))

    bursts: list[dict[str, Any]] = []
    reader = None
    hooks: list[Any] = []
    res = res_b = None
    t0 = time.perf_counter()
    report: dict[str, Any] = {"model": model, "device": device, "mask_c": bool(mask_c), "checkpoint": snap.name,
                              "seed": SEED, "n_worlds": n_worlds, "config": cfg, "max_total_tokens": max_total_tokens,
                              "writer_prompt": WRITER_PROMPT, "gen": GEN}
    lock_ctx = _gpu_job_lock(torch.device(device)) if use_cuda else contextlib.nullcontext()
    pace_cb = pace if use_cuda else None
    with lock_ctx:  # held through full VRAM teardown
        try:
            with paced_burst("setup_gates"):
                reader = NativeKvReader(snap, device=device, sink_prefix=CHAT_SINK_PREFIX)
                if use_cuda:
                    hooks = [layer.register_forward_pre_hook(_layer_pace)
                             for idx, layer in enumerate(reader.model.model.layers) if idx % PACE_EVERY_LAYERS == 0]
                _ = reader.newline_token_ids
                g1 = gate1_token_parity(reader, worlds, max_total_tokens)
                g2 = gate2_latent_parity(reader, worlds[0], cfg, max_total_tokens, pace_cb) if g1["passed"] else None
            report["gates"] = {"gate1": g1, "gate2": g2}
            if not g1["passed"] or g2 is None or not g2["passed"]:
                report["status"] = "aborted_gates"
                return report
            preds: dict[str, list[list[str]]] = {arm: [] for arm in ARMS}
            recorded, sizes, summaries, empty_preds = [], [], [], []
            for w in worlds:
                with paced_burst(f"world{w['world']}_a"):
                    res = eval_world_phase_a(reader, w, cfg, max_total_tokens, pace_cb, mask_c=mask_c)
                for arm, p in res["preds"].items():
                    preds[arm].append(p)
                if mask_c:
                    empty_preds.append(res["empty_preds"])
                recorded.append(res["recorded_embeds"])
                sizes.append({"c_tokens": res["c_tokens"], "source_token_ids_sha256": res["source_token_ids_sha256"],
                              "c_bank_sha256": res["c_bank_sha256"], "c_mib": res["c_mib"],
                              "cg_mib": res["cg_mib"], "c_checksum": res["c_checksum"]})
                summaries.append(res["discrete_text"])
                res = None
                gc.collect()
                if use_cuda:
                    torch.cuda.empty_cache()
            for i, w in enumerate(worlds):
                with paced_burst(f"world{i}_b"):
                    res_b = eval_world_phase_b(reader, w, recorded[(i + 1) % n_worlds], cfg, max_total_tokens, pace_cb, mask_c=mask_c)
                preds["C_plus_swapped_G"].append(res_b["preds"])
                _check_same_c(sizes[i]["c_checksum"], res_b["c_checksum"], f"world{i}_b")
                if (sizes[i]["source_token_ids_sha256"] != res_b["source_token_ids_sha256"]
                        or sizes[i]["c_tokens"] != res_b["c_tokens"]
                        or sizes[i]["c_bank_sha256"] != res_b["c_bank_sha256"]):
                    raise RuntimeError(f"canonical source stream or exact C bank changed at world{i}_b")
                sizes[i]["swap_c_identical"] = True
                res_b = None
                gc.collect()
                if use_cuda:
                    torch.cuda.empty_cache()
        finally:
            for h in hooks:
                with contextlib.suppress(Exception):
                    h.remove()
            hooks = []
            if reader is not None:
                with contextlib.suppress(Exception):
                    reader.close()
            reader = res = res_b = None
            gc.collect()
            if use_cuda:
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
            if guard is not None:
                with contextlib.suppress(Exception):
                    guard.stop()
    report["status"] = "ok"
    report.update(summarize(worlds, preds))
    if mask_c:
        e_scores = [grade(p, q) for row, w in zip(empty_preds, worlds) for p, q in zip(row, w["questions"])]
        report["empty_no_C_no_G_acc"] = round(sum(e_scores) / max(len(e_scores), 1), 4)
    report["bank_sizes"] = sizes
    report["preds"] = {arm: [[p[:64] for p in row] for row in rows] for arm, rows in preds.items()}
    report["discrete_summaries"] = summaries
    report["peak_reserved_vram_gb"] = round(max(b["peak_cuda_reserved_mib"] for b in bursts) / 1024, 3)
    report["max_temp_c"] = max(b["telemetry"].get("peak_temp_c", 0.0) for b in bursts)
    report["bursts"] = [{"burst": b["burst"], "s": b["seconds"], "peak_temp_c": b["telemetry"].get("peak_temp_c")} for b in bursts]
    report["wall_seconds"] = round(time.perf_counter() - t0, 1)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="qwen3_4b", choices=sorted(SNAPSHOTS))
    ap.add_argument("--n-worlds", type=int, default=N_WORLDS)
    ap.add_argument("--n-steps", type=int, default=24)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-total-tokens", type=int, default=3072)
    ap.add_argument("--smoke", action="store_true", help="2 worlds (donor swap still well-defined)")
    ap.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    ap.add_argument("--mask-c", action="store_true", help="Mask corpus tokens [sink:c_len] on suffix arms (G-only compressed readout)")
    ap.add_argument("--output", type=Path, required=True,
                    help="Fresh receipt path (must not exist; never under tracked atlas/benchmarks/results/)")
    args = ap.parse_args()
    n_worlds = 2 if args.smoke else args.n_worlds
    if not 2 <= n_worlds <= N_WORLDS:
        raise SystemExit(f"--n-worlds must be in [2, {N_WORLDS}]")
    args.output = fresh_untracked_output_path(args.output)
    res = run(args.model, n_worlds=n_worlds, n_steps=args.n_steps, top_k=args.top_k,
              temperature=args.temperature, max_total_tokens=args.max_total_tokens,
              device=args.device, mask_c=args.mask_c)
    blob = json.dumps(res, separators=(",", ":"))
    write_text_exclusive(args.output, blob)
    if res["status"] != "ok":
        print(f"LAUNCH GATES FAILED -> {args.output}")
        print(json.dumps(res["gates"], indent=1))
        return 2
    print(f"=== NATIVE CG PILOT {args.model} ({res['wall_seconds']}s, {len(blob) / 1024:.1f} KB) -> {args.output}")
    for arm, row in res["arms"].items():
        print(f"  {arm:26s} " + " ".join(f"{k}={v:.3f}" for k, v in row.items()))
    for o, b in res["paired_bootstrap_soft_vs"].items():
        print(f"  soft_G - {o:24s} {b['mean_diff']:+.3f} CI95 {b['ci95']}")
    print(f"  donor_pull_rate={res['donor_pull_rate']} peak_vram={res['peak_reserved_vram_gb']}GB max_temp={res['max_temp_c']}C")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
