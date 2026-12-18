"""Physically compact query-blind KV pruning pilot: can a ~10x smaller exact-C bank still answer?

Same 12 deterministic worlds as `pilot_native_cg` (3 questions each) plus 2 constituent-fact
diagnostics per world (hop1_fact: project -> liaison from Doc 1; hop2_fact: liaison -> vault code
from Doc 4). Every compact arm keeps the attention sink + `keep_slots` corpus slots per
(layer, kv_head), physically gathered into a rectangular [L, H_kv, sink + M, D] bank that is
answered at its original RoPE positions (`position_offset = c_len`); exact C is deleted from
memory before any compact arm answers.

Arms: exact_C | empty_no_C (sink only) | prune_random | prune_value_norm | prune_surprisal |
prune_surprisal_span | prune_kvzip_prompt | prune_kvzip_repeat | prune_info_kvzip (kvzip_repeat's
same single repeat pass, each probe query weighted by the self-surprisal of the corpus token it
predicts) | prune_kvzip_repeat_int8 / prune_info_kvzip_int8 (that bank packed to INT8 + FP16
per-row scales, dequantized on the device to answer) | swapped_kvzip_repeat (world i+1's compact
kvzip_repeat bank + offset answering world i's questions; zero recipient C) |
prune_kvzip_global_int8 / prune_kvzip_fused_global_int8 (one GLOBAL budget of L * H_kv * keep_slots corpus
slots over all (layer, kv_head, slot), ragged per head, unpadded INT8 -- the same payload bytes as the
rectangular INT8 arms; fused = kvzip_repeat + 0.15 * per-head max-normalized value_norm) |
swapped_kvzip_global_int8 (world i+1's ragged global bank). Every rectangular prune arm also keeps the
last `min(recent_slots, keep_slots // 4)` corpus tokens as part of its `keep_slots` budget; the global
arms keep no recent tail.

Gate (world 0): prune_kvzip_repeat (k, v, seq_len, pos_offset) and its INT8 pack (k_q, k_s, v_q,
v_s, seq_len, pos_offset, dtype) are saved with torch.save, reloaded, and must be bit-exact and
reproduce the in-memory answers exactly; the receipt records real .pt bytes vs the exact-C .pt bytes.
The ragged global INT8 pack gets the same save/reload gate (global_int8_*) plus its per-head length spread.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Sequence

from atlas.benchmarks.pilot_native_cg import (
    KINDS,
    N_WORLDS,
    SEED,
    _bootstrap,
    _mib,
    _norm,
    exact_suffix,
    grade,
    make_worlds,
)
from atlas.kv_reader import (
    _pack_int8,
    _unpack_int8,
    compact_kv_bank,
    compact_kv_bank_ragged_int8,
    unpack_ragged_kv_bank,
)
from atlas.native_generate import generate_from_bank

ALL_KINDS = KINDS + ("hop1_fact", "hop2_fact")
PRUNE_ARMS = ("prune_random", "prune_value_norm", "prune_surprisal", "prune_surprisal_span",
              "prune_kvzip_prompt", "prune_kvzip_repeat", "prune_info_kvzip")
INT8_ARM = "prune_kvzip_repeat_int8"  # the save/reload-gated INT8 arm
INT8_ARMS = {INT8_ARM: "prune_kvzip_repeat", "prune_info_kvzip_int8": "prune_info_kvzip"}  # int8 arm -> source
GLOBAL_ARM = "prune_kvzip_global_int8"  # the save/reload-gated ragged global-budget arm
GLOBAL_ARMS = (GLOBAL_ARM, "prune_kvzip_fused_global_int8")
SWAPPED_ARMS = ("swapped_kvzip_repeat", "swapped_kvzip_global_int8")
ARMS = ("exact_C", "empty_no_C") + PRUNE_ARMS + tuple(INT8_ARMS) + GLOBAL_ARMS + SWAPPED_ARMS
INFO_VS = ("prune_kvzip_repeat", "prune_value_norm", "prune_random", "swapped_kvzip_repeat", "exact_C")
GLOBAL_VS = (INT8_ARM, "prune_kvzip_repeat", "prune_value_norm", "prune_random", "swapped_kvzip_global_int8", "exact_C")
FUSE_V_WEIGHT = 0.15  # fused global score = kvzip_repeat + FUSE_V_WEIGHT * per-head max-normalized value_norm
REPEAT_CHUNK = 128
# Local override (pilot_native_cg keeps 24): full-sentence answers must not truncate before the gold value.
GEN = {"max_new_tokens": 48, "latent_steps": 0, "stop_at_newline": True}
_HOP1_RE = re.compile(r"Project (\S+) is coordinated by field liaison ([^.]+)\.")
_HOP2_RE = re.compile(r"Field liaison ([^.]+?) is assigned vault access code (\S+?)\.")


def _constituent_questions(world: dict[str, Any]) -> list[dict[str, Any]]:
    """The two single-hop facts behind the multihop question, parsed from Docs 1 and 4."""
    docs, mh = world["docs"], world["questions"][0]
    roster = _HOP1_RE.findall(docs[1])
    registry = _HOP2_RE.findall(docs[4])
    if len(roster) != 3 or len(registry) != 1:
        raise AssertionError(f"world {world['world']}: unexpected roster/registry layout")
    (p, liaison), others = roster[0], [name for _, name in roster[1:]]
    if registry[0] != (liaison, mh["gold"]) or f"Project {p}" not in mh["q"]:
        raise AssertionError(f"world {world['world']}: Doc 4 registry does not match the multihop chain")
    qs = [
        {"kind": "hop1_fact", "q": f"Which field liaison coordinates Project {p}?", "gold": liaison,
         "distractors": others},
        {"kind": "hop2_fact", "q": f"What vault access code is assigned to field liaison {liaison}?",
         "gold": mh["gold"], "distractors": list(mh["distractors"])},
    ]
    for q in qs:
        vals = [_norm(x) for x in (q["gold"], *q["distractors"])]
        if len(set(vals)) != len(vals) or any(a != b and a in b for a in vals for b in vals):
            raise AssertionError(f"world {world['world']}: overlapping {q['kind']} values")
    return qs


def make_prune_worlds(n: int = N_WORLDS) -> list[dict[str, Any]]:
    """`make_worlds()[:n]` (same worlds as pilot_native_cg) + 2 constituent questions each."""
    worlds = [{**w, "questions": list(w["questions"]) + _constituent_questions(w)} for w in make_worlds()]
    vals = sorted({_norm(x) for w in worlds for q in w["questions"] for x in (q["gold"], *q["distractors"])})
    clash = [(a, b) for a in vals for b in vals if a != b and a in b]
    if clash:  # global (cross-world) uniqueness keeps grading and donor pull unconfounded
        raise AssertionError(f"answer values overlap: {clash[:3]}")
    return worlds[:n]


def _answers(reader: Any, bank: Any, world: dict[str, Any], pace: Any, *, position_offset: int | None = None) -> list[str]:
    return [generate_from_bank(reader, bank, exact_suffix(q["q"]), checkpoint_fn=pace, position_offset=position_offset,
                               **GEN)["text"] for q in world["questions"]]


def _prune_scores(reader: Any, c: Any, surp: Any, ids: Any, world_idx: int, pace: Any, max_total_tokens: int) -> dict[str, Any]:
    """Query-blind slot scores for every pruning arm (CPU; 1-D = shared by all heads)."""
    import torch
    import torch.nn.functional as F

    mem_len = int(c[2])
    gen = torch.Generator().manual_seed(SEED + world_idx)
    kvzip_rep, info_kvzip = reader.score_kvzip_attention(c, corpus_ids=ids, surprisal=surp, repeat_chunk=REPEAT_CHUNK,
                                                         checkpoint_fn=pace, max_total_tokens=2 * max_total_tokens)
    return {
        "prune_random": torch.rand(mem_len, generator=gen),
        "prune_value_norm": c[1].float().norm(dim=-1).cpu(),
        "prune_surprisal": surp,
        "prune_surprisal_span": F.max_pool1d(surp.view(1, 1, -1), kernel_size=5, stride=1, padding=2).view(-1),
        "prune_kvzip_prompt": reader.score_kvzip_attention(c, corpus_ids=None, checkpoint_fn=pace,
                                                           max_total_tokens=max_total_tokens),
        "prune_kvzip_repeat": kvzip_rep,  # one repeat pass scores both kvzip_repeat and info_kvzip
        "prune_info_kvzip": info_kvzip,
    }


def _save_bank(path: Path, bank: Any, pos_offset: int) -> int:
    import torch

    torch.save({"k": bank[0].contiguous(), "v": bank[1].contiguous(), "seq_len": int(bank[2]),
                "pos_offset": int(pos_offset)}, path)
    return path.stat().st_size


def _load_bank(path: Path, device: str) -> tuple[tuple[Any, Any, int], int]:
    import torch

    blob = torch.load(path, map_location=device, weights_only=True)
    return (blob["k"], blob["v"], int(blob["seq_len"])), int(blob["pos_offset"])


def _to_device(bank: Any, device: Any) -> tuple[Any, Any, int]:
    return bank[0].to(device), bank[1].to(device), int(bank[2])


def _pack_bank_int8(bank: Any) -> dict[str, Any]:
    """CPU INT8 pack of a compact bank: int8 payload + FP16 per-(layer, head, slot) scale."""
    k_q, k_s = _pack_int8(bank[0])
    v_q, v_s = _pack_int8(bank[1])
    return {"k_q": k_q, "k_s": k_s, "v_q": v_q, "v_s": v_s, "seq_len": int(bank[2]), "dtype": bank[0].dtype}


def _int8_mib(packed: dict[str, Any]) -> float:
    return round(sum(packed[n].numel() * packed[n].element_size() for n in ("k_q", "k_s", "v_q", "v_s")) / 2**20, 4)


def _unpack_to_device(packed: dict[str, Any], device: Any) -> tuple[Any, Any, int]:
    """Move the INT8 payload (not the dequantized bank) to the device, then dequantize there."""
    k = _unpack_int8(packed["k_q"].to(device), packed["k_s"].to(device), packed["dtype"])
    v = _unpack_int8(packed["v_q"].to(device), packed["v_s"].to(device), packed["dtype"])
    return k, v, int(packed["seq_len"])


def _answers_ragged(reader: Any, packed: dict[str, Any], world: dict[str, Any], pace: Any) -> list[str]:
    """Unpack one ragged INT8 bank onto the device, answer under its padding mask, free it."""
    if int(packed.get("sink_len", -1)) != int(reader.sink_len):
        raise ValueError(f"ragged bank sink_len={packed.get('sink_len')} != reader.sink_len={reader.sink_len}")
    bank_dev = vis_mask = None
    try:
        bank_dev, vis_mask, orig_len = unpack_ragged_kv_bank(packed, reader.device)
        with reader.kv_mask(vis_mask):
            return _answers(reader, bank_dev, world, pace, position_offset=orig_len)
    finally:
        del bank_dev, vis_mask


def _global_packs(reader: Any, c: Any, scores: dict[str, Any], keep_slots: int) -> dict[str, dict[str, Any]]:
    """Ragged global-budget INT8 packs (CPU) for both global arms; zero extra model passes."""
    rep = scores["prune_kvzip_repeat"]
    v_norm = scores["prune_value_norm"]  # [L, H_kv, mem_len]
    v_rel = v_norm / v_norm[..., reader.sink_len :].amax(dim=-1, keepdim=True).clamp(min=1e-6)
    fused = rep + FUSE_V_WEIGHT * v_rel
    return {arm: compact_kv_bank_ragged_int8(c, sc, sink_len=reader.sink_len, mean_keep_slots=keep_slots)
            for arm, sc in zip(GLOBAL_ARMS, (rep, fused))}


def eval_world(reader: Any, world: dict[str, Any], keep_slots: int, max_total_tokens: int, pace: Any,
               burst: Any, *, save_dir: Path | None = None, recent_slots: int = 16) -> dict[str, Any]:
    """All non-swapped arms on one world; returns preds, the CPU donor bank and (world 0) the save gate.

    Compact banks are staged on CPU inside the score burst; each arm moves only its own bank to the
    device while it answers. All .pt serialization and bit-exact checks run on CPU tensors.
    """
    import torch

    cuda = str(reader.device).startswith("cuda")
    preds: dict[str, list[str]] = {}
    c = surp = ids = scores = c_cpu = packed = gpacks = None
    cpu_banks: dict[str, tuple[Any, Any, int]] = {}
    try:
        with burst(f"world{world['world']}_exact"):
            c, surp, ids = reader.exact_corpus_bank_with_surprisal(world["docs"], max_total_tokens=max_total_tokens,
                                                                   checkpoint_fn=pace)
            c_len = int(c[2])
            preds["exact_C"] = _answers(reader, c, world, pace)
            empty, _ = compact_kv_bank(c, surp, sink_len=reader.sink_len, keep_corpus_slots=0)
            preds["empty_no_C"] = _answers(reader, empty, world, pace)  # natural sink-only positions
            del empty
        out: dict[str, Any] = {"c_tokens": c_len, "c_mib": _mib(c)}
        with burst(f"world{world['world']}_score"):
            scores = _prune_scores(reader, c, surp, ids, int(world["world"]), pace, max_total_tokens)
            for arm in PRUNE_ARMS:  # one compact bank on the device at a time
                k_c, v_c, n_c = compact_kv_bank(c, scores[arm], sink_len=reader.sink_len, keep_corpus_slots=keep_slots,
                                                recent_len=min(recent_slots, keep_slots // 4))[0]
                cpu_banks[arm] = (k_c.cpu(), v_c.cpu(), int(n_c))
                del k_c, v_c
            gpacks = _global_packs(reader, c, scores, keep_slots)  # CPU staging inside the burst
            if save_dir is not None:
                if cuda:
                    torch.cuda.synchronize()
                c_cpu = (c[0].cpu(), c[1].cpu(), c_len)
        scores = surp = ids = None
        c = None  # exact C (refcount-freed) leaves memory before any compact arm answers
        repeat = cpu_banks["prune_kvzip_repeat"]
        out["compact_tokens"] = int(repeat[2])
        out["compact_mib"] = _mib(repeat)
        packed = {arm: _pack_bank_int8(cpu_banks[src]) for arm, src in INT8_ARMS.items()}
        out["int8_mib"] = _int8_mib(packed[INT8_ARM])
        out["global_int8_mib"] = _int8_mib(gpacks[GLOBAL_ARM])
        int8_path = None if save_dir is None else save_dir / "kvzip_repeat_int8.pt"
        global_path = None if save_dir is None else save_dir / "kvzip_global_int8.pt"
        if save_dir is not None:
            out["save_gate"] = {"exact_C_pt_bytes": _save_bank(save_dir / "exact_c.pt", c_cpu, c_len),
                                "compact_pt_bytes": _save_bank(save_dir / "kvzip_repeat.pt", repeat, c_len)}
            (save_dir / "exact_c.pt").unlink()
            c_cpu = None
            torch.save({**packed[INT8_ARM], "pos_offset": c_len}, int8_path)
            out["save_gate"]["int8_pt_bytes"] = int8_path.stat().st_size
            torch.save(gpacks[GLOBAL_ARM], global_path)
            out["save_gate"]["global_int8_pt_bytes"] = global_path.stat().st_size
        arms = list(PRUNE_ARMS) + list(INT8_ARMS)
        for g_i in range(0, len(arms), 3):
            with burst(f"world{world['world']}_compact{g_i // 3}"):
                for arm in arms[g_i : g_i + 3]:
                    bank_dev = None
                    try:
                        bank_dev = (_unpack_to_device(packed[arm], reader.device) if arm in INT8_ARMS
                                    else _to_device(cpu_banks[arm], reader.device))
                        preds[arm] = _answers(reader, bank_dev, world, pace, position_offset=c_len)
                    finally:
                        del bank_dev
        for g_i, arm in enumerate(GLOBAL_ARMS):  # one ragged bank on the device per guarded burst
            with burst(f"world{world['world']}_global{g_i}"):
                preds[arm] = _answers_ragged(reader, gpacks[arm], world, pace)
        if save_dir is not None:
            loaded, off = _load_bank(save_dir / "kvzip_repeat.pt", "cpu")
            g = out["save_gate"]
            g["bit_exact_reload"] = bool(off == c_len and loaded[2] == repeat[2]
                                         and all(a.equal(b) for a, b in zip(loaded[:2], repeat[:2])))
            with burst(f"world{world['world']}_reload"):
                loaded_dev = None
                try:
                    loaded_dev = _to_device(loaded, reader.device)
                    reloaded = _answers(reader, loaded_dev, world, pace, position_offset=off)
                finally:
                    del loaded_dev
            g["answers_identical"] = reloaded == preds["prune_kvzip_repeat"]
            g["disk_ratio"] = round(g["exact_C_pt_bytes"] / max(g["compact_pt_bytes"], 1), 2)
            g["passed"] = bool(g["bit_exact_reload"] and g["answers_identical"])
            del loaded
            blob = torch.load(int8_path, map_location="cpu", weights_only=True)
            p8 = packed[INT8_ARM]
            g["int8_bit_exact_reload"] = bool(
                int(blob["pos_offset"]) == c_len and int(blob["seq_len"]) == p8["seq_len"]
                and blob["dtype"] == p8["dtype"]
                and all(blob[n].dtype == p8[n].dtype and blob[n].equal(p8[n]) for n in ("k_q", "k_s", "v_q", "v_s")))
            with burst(f"world{world['world']}_reload_int8"):
                loaded_dev = None
                try:
                    loaded_dev = _unpack_to_device(blob, reader.device)
                    reloaded = _answers(reader, loaded_dev, world, pace, position_offset=int(blob["pos_offset"]))
                finally:
                    del loaded_dev
            g["int8_answers_identical"] = reloaded == preds[INT8_ARM]
            g["int8_disk_ratio"] = round(g["exact_C_pt_bytes"] / max(g["int8_pt_bytes"], 1), 2)
            g["int8_passed"] = bool(g["int8_bit_exact_reload"] and g["int8_answers_identical"])
            del blob
            blob = torch.load(global_path, map_location="cpu", weights_only=True)
            gp = gpacks[GLOBAL_ARM]
            g["global_int8_bit_exact_reload"] = bool(
                set(blob) == set(gp) and blob["dtype"] == gp["dtype"]
                and all(int(blob[n]) == int(gp[n]) for n in ("n_layers", "n_kv_heads", "head_dim", "orig_len", "sink_len"))
                and all(blob[n].dtype == gp[n].dtype and blob[n].equal(gp[n])
                        for n in ("k_q", "k_s", "v_q", "v_s", "lengths")))
            if g["global_int8_bit_exact_reload"]:
                with burst(f"world{world['world']}_reload_global"):
                    reloaded = _answers_ragged(reader, blob, world, pace)
                g["global_int8_answers_identical"] = reloaded == preds[GLOBAL_ARM]
            else:
                g["global_int8_answers_identical"] = False
            g["global_int8_disk_ratio"] = round(g["exact_C_pt_bytes"] / max(g["global_int8_pt_bytes"], 1), 2)
            g["global_int8_passed"] = bool(g["global_int8_bit_exact_reload"] and g["global_int8_answers_identical"])
            lens = gp["lengths"].flatten().sort().values
            g["global_head_len_min"] = int(lens[0])
            g["global_head_len_median"] = int(lens[(len(lens) - 1) // 2])
            g["global_head_len_max"] = int(lens[-1])
            del blob
        out["donor"] = (repeat, c_len)
        out["donor_global"] = gpacks[GLOBAL_ARM]  # CPU ragged INT8 pack (carries its own orig_len)
        out["preds"] = preds
        return out
    finally:  # an exception traceback must not pin device tensors past teardown
        c = surp = ids = scores = c_cpu = packed = gpacks = None
        cpu_banks = {}


def eval_swapped(reader: Any, world: dict[str, Any], donor: Any, pace: Any) -> list[str]:
    """World i's questions on world (i+1)'s compact kvzip_repeat bank at the donor's own offset."""
    (k, v, n), offset = donor
    bank = (k.to(reader.device), v.to(reader.device), n)
    try:
        return _answers(reader, bank, world, pace, position_offset=offset)
    finally:
        del bank


def eval_swapped_global(reader: Any, world: dict[str, Any], donor: dict[str, Any], pace: Any) -> list[str]:
    """World i's questions on world (i+1)'s ragged global INT8 bank at the donor's own offset."""
    return _answers_ragged(reader, donor, world, pace)


def summarize(worlds: Sequence[dict[str, Any]], preds: dict[str, list[list[str]]]) -> dict[str, Any]:
    n = len(worlds)
    main = len(KINDS)
    per_world = {arm: [sum(grade(preds[arm][i][k], worlds[i]["questions"][k]) for k in range(main)) / main
                       for i in range(n)] for arm in ARMS}
    arms = {}
    for arm in ARMS:
        row = {"overall": round(sum(per_world[arm]) / n, 4)}
        for k_i, kind in enumerate(ALL_KINDS):
            row[kind] = round(sum(grade(preds[arm][i][k_i], worlds[i]["questions"][k_i]) for i in range(n)) / n, 4)
        arms[arm] = row

    def _pull(arm: str, i: int, k: int) -> bool:  # donor gold present AND recipient gold absent
        p = _norm(preds[arm][i][k])
        return _norm(worlds[(i + 1) % n]["questions"][k]["gold"]) in p and _norm(worlds[i]["questions"][k]["gold"]) not in p

    def _pull_rate(arm: str) -> float:
        pulls = [_pull(arm, i, k) for i in range(n) for k in range(len(ALL_KINDS))]
        return round(sum(pulls) / len(pulls), 4)

    hops = range(len(KINDS), len(ALL_KINDS))  # exact_C must answer both constituent facts (reported, not gated)
    return {
        "arms": arms,
        "constituent_exact_C_pass": sum(all(grade(preds["exact_C"][i][k], worlds[i]["questions"][k]) for k in hops)
                                        for i in range(n)),
        "paired_bootstrap_kvzip_repeat_vs": {o: _bootstrap(per_world["prune_kvzip_repeat"], per_world[o])
                                             for o in ARMS if o != "prune_kvzip_repeat"},
        "paired_bootstrap_info_kvzip_vs": {
            "prune_info_kvzip": {o: _bootstrap(per_world["prune_info_kvzip"], per_world[o]) for o in INFO_VS},
            "prune_info_kvzip_int8": {
                o: _bootstrap(per_world["prune_info_kvzip_int8"], per_world[o])
                for o in (INT8_ARM, "prune_info_kvzip") + INFO_VS
            },
        },
        "paired_bootstrap_global_kvzip_vs": {a: {o: _bootstrap(per_world[a], per_world[o]) for o in GLOBAL_VS}
                                             for a in GLOBAL_ARMS},
        "donor_pull_rate": _pull_rate("swapped_kvzip_repeat"),
        "donor_pull_rate_global": _pull_rate("swapped_kvzip_global_int8"),
    }
