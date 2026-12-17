"""Regional Pre-RoPE block composition on offline MuSiQue: independent blocks, one call, real VRAM cut.

Each example's 20 paragraphs form 4 disjoint 5-paragraph blocks [0..4], [5..9], [10..14], [15..19];
only examples whose supporting paragraphs span >= 2 blocks are used (16 x 2-hop + 8 x 3/4-hop at n=24,
deterministic SEED-hash order, joint serialization within --max-joint-tokens). Every block is prefilled
ALONE (sink + its 5 bullets), stripped of its sink, inverse-RoPE'd, optionally KVzip-compressed into a
ragged INT8 pack, and composed behind ONE shared sink at compact contiguous positions
(`NativeKvReader.compose_prerope_blocks`), so live K/V is pad_len = max_lh(sink + sum_b kept_b[l, h]).

Arms: empty_no_C (sink only; pretraining-leakage control) | joint_exact_C (one monolithic prefill of all
20; upper bound) | indep_blocks_uncompressed (4 raw-dtype blocks composed) | indep_blocks_capped_kvzip_int8
(per-block KVzip repeat scores, global budget --mean-keep per head, hard cap --max-per-head, INT8) |
indep_blocks_capped_am_int8 (same + closed-form attention matching, answered under kv_bias) |
swapped_blocks_int8 (example (i+1)%N's kvzip blocks answering example i) | withdrawn_hop_block_int8
(O(1)-block maintain(): the final-hop supporting paragraph is removed and ONLY its block is re-encoded;
the other 3 compressed dicts are reused untouched).

Scoring: SQuAD-normalized Answer F1 / EM (max over answer + aliases), paired bootstrap CIs. Pointer
attribution is zero-training and zero-extra-pass: attention onto memory is recorded during the answer
call itself (`record_kv_attention(respect_kv_mask=True)`), snapshotted at the end of the query prefill
("prefill") and at the end of decoding ("full"), aggregated per paragraph by sum or max, head-weighted by
kept slots per head. Support Recall@2 / Recall@4 / Complete@4 vs BM25 over the same 20 paragraphs.

Data: `dgslibisey/MuSiQue` validation from the local HF cache (HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1),
or an explicit `--input musique_ans_v1.0_dev.jsonl` (same validation split); the receipt records the
source and its sha256. Nothing is ever downloaded.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import string
import subprocess
import sys
import time
import traceback
from typing import Any, Callable, Sequence

if not __package__:  # direct `python atlas/benchmarks/<file>.py`: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.benchmarks._output_guard import fresh_untracked_output_path, write_text_exclusive
from atlas.benchmarks.pilot_native_cg import COOLDOWN_S, DUTY_REST_FRAC, PACE_EVERY_LAYERS, SEED, SNAPSHOTS, \
    _bootstrap, exact_suffix
from atlas.kv_reader import CHAT_SINK_PREFIX, serialize_exact_prefix_units
from atlas.native_generate import generate_from_bank

ROOT = Path(__file__).resolve().parents[2]
DATASET_ID = "dgslibisey/MuSiQue"
BLOCK, N_BLOCKS = 5, 4
N_PARAGRAPHS = BLOCK * N_BLOCKS
ARMS = ("empty_no_C", "joint_exact_C", "indep_blocks_uncompressed", "indep_blocks_capped_kvzip_int8",
        "indep_blocks_capped_am_int8", "swapped_blocks_int8", "withdrawn_hop_block_int8")
ATTR_ARMS = ("joint_exact_C", "indep_blocks_uncompressed", "indep_blocks_capped_kvzip_int8", "indep_blocks_capped_am_int8")
ATTR_VARIANTS = ("prefill_sum", "prefill_max", "full_sum", "full_max")
BOOT_PAIRS = (("indep_blocks_capped_kvzip_int8", "joint_exact_C"), ("indep_blocks_uncompressed", "joint_exact_C"),
              ("indep_blocks_capped_kvzip_int8", "indep_blocks_uncompressed"),
              ("indep_blocks_capped_am_int8", "indep_blocks_capped_kvzip_int8"),
              ("joint_exact_C", "empty_no_C"), ("indep_blocks_capped_kvzip_int8", "empty_no_C"),
              ("indep_blocks_capped_kvzip_int8", "swapped_blocks_int8"),
              ("withdrawn_hop_block_int8", "indep_blocks_capped_kvzip_int8"), ("withdrawn_hop_block_int8", "empty_no_C"))


def _active(skip_am: bool) -> tuple[tuple[str, ...], tuple[str, ...], tuple[tuple[str, str], ...]]:
    """(arms, attr_arms, boot_pairs) with every AM entry dropped when `skip_am`."""
    if not skip_am:
        return ARMS, ATTR_ARMS, BOOT_PAIRS
    return (tuple(a for a in ARMS if a != "indep_blocks_capped_am_int8"), tuple(a for a in ATTR_ARMS if a != "indep_blocks_capped_am_int8"),
            tuple(p for p in BOOT_PAIRS if "indep_blocks_capped_am_int8" not in p))


GEN = {"max_new_tokens": 24, "latent_steps": 0, "stop_at_newline": True}
DEFAULT_CFG = {"mean_keep": 128, "max_per_head": 256, "max_block_tokens": 2048, "max_joint_tokens": 4096,
               "repeat_chunk": 128}
MAX_JOINT_TOKENS_CAP = 8192
PACE_ACTIVE_S = 0.25
_WORD = re.compile(r"\w+", flags=re.UNICODE)

# --------------------------------------------------------------------------- scoring helpers


def normalize_answer(s: str) -> str:
    """Official SQuAD/MuSiQue normalization: lower, drop punctuation and articles, squash whitespace."""
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def answer_f1_em(pred: str, golds: Sequence[str]) -> tuple[float, float]:
    """Max token-level F1 and exact match of `pred` over every gold string."""
    best_f1, best_em = 0.0, 0.0
    p_toks = normalize_answer(pred).split()
    for g in golds:
        g_toks = normalize_answer(g).split()
        best_em = max(best_em, float(p_toks == g_toks))
        common = sum((Counter(p_toks) & Counter(g_toks)).values())
        if common:
            prec, rec = common / len(p_toks), common / len(g_toks)
            best_f1 = max(best_f1, 2 * prec * rec / (prec + rec))
        elif not p_toks and not g_toks:
            best_f1 = max(best_f1, 1.0)
    return best_f1, best_em


def bm25_rank(query: str, paragraphs: Sequence[str], *, k1: float = 1.5, b: float = 0.75) -> list[int]:
    """Okapi BM25 (lowercased \\w+ tokens) over just these paragraphs; indices by descending score."""
    docs = [_WORD.findall(p.lower()) for p in paragraphs]
    n = len(docs)
    avg = sum(map(len, docs)) / max(n, 1)
    df = Counter(t for d in docs for t in set(d))
    q = _WORD.findall(query.lower())
    scores = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        for t in q:
            if tf[t]:
                idf = math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / max(avg, 1e-9)))
        scores.append(s)
    return sorted(range(n), key=lambda i: (-scores[i], i))


def support_metrics(ranked: Sequence[int], supports: Sequence[int]) -> dict[str, float]:
    sup = set(supports)
    top2, top4 = set(ranked[:2]), set(ranked[:4])
    return {"recall@2": len(sup & top2) / len(sup), "recall@4": len(sup & top4) / len(sup),
            "complete@4": float(sup <= top4)}


def _ranked_units(attr: dict[int, float], unit_ids: Sequence[int]) -> list[int]:
    """Strict attribution order only: unattributed units (absent or score <= 0) count as misses."""
    allowed = set(unit_ids)
    return [int(u) for u, sc in attr.items() if int(u) in allowed and float(sc) > 0.0]


# --------------------------------------------------------------------------- data


def unit_text(p: dict[str, Any]) -> str:
    return " ".join(f"{p['title']}: {p['paragraph_text']}".split())  # one line per bullet


def withdrawn_paragraph(rec: dict[str, Any]) -> int:
    """The final-hop supporting paragraph (where MuSiQue's answer lives)."""
    idx = int(rec["question_decomposition"][-1]["paragraph_support_idx"])
    if not 0 <= idx < len(rec["paragraphs"]):
        raise ValueError(f"{rec['id']}: final-hop paragraph {idx} out of range")
    if not rec["paragraphs"][idx]["is_supporting"]:
        raise ValueError(f"{rec['id']}: final-hop paragraph {idx} is not marked supporting")
    return idx


def load_records(input_path: Path | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Offline only: the local HF cache copy of DATASET_ID (validation), or an explicit jsonl file."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    if input_path is not None:
        data = input_path.read_bytes()
        recs = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
        meta = {"source": str(input_path.name), "split": "validation", "sha256": hashlib.sha256(data).hexdigest()}
    else:
        try:
            import datasets

            ds = datasets.load_dataset(DATASET_ID, split="validation")
        except Exception as exc:  # fail closed: never download, never substitute silently
            raise SystemExit(f"{DATASET_ID} validation is not in the local HF cache ({type(exc).__name__}: {exc}); "
                             "pass --input <musique_ans_v1.0_dev.jsonl>") from None
        recs = [dict(r) for r in ds]
        meta = {"source": DATASET_ID, "split": "validation", "fingerprint": getattr(ds, "_fingerprint", None)}
    need = {"id", "question", "answer", "answer_aliases", "paragraphs", "question_decomposition"}
    bad = [r.get("id") for r in recs if not need <= set(r)]
    if bad:
        raise ValueError(f"{len(bad)} records lack MuSiQue fields {sorted(need)}: {bad[:3]}")
    meta["n_records"] = len(recs)
    return recs, meta


def select_examples(records: Sequence[dict[str, Any]], n: int, *,
                    count_tokens: Callable[[Sequence[str]], int] | None = None, max_joint_tokens: int = 4096,
                    max_block_tokens: int = 2048, margin: int = 64,
                    answer_tokens: Callable[[str], int] | None = None) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deterministic cross-block subset: round(2n/3) 2-hop + the rest 3/4-hop, in SEED-hash order.

    With `count_tokens(unit_texts)` (sink + bullets serialization length), the joint serialization must fit
    `max_joint_tokens - margin` (slack + `answer_tokens(question)` = actual prompt + max_new_tokens
    when given) and every block `max_block_tokens - margin` (room for the KVzip probe prompt,
    bounded by 2 * max_block_tokens), so no example fails mid-run."""
    n2 = round(2 * n / 3)
    want = {"2hop": n2, "34hop": n - n2}
    got: dict[str, list[dict[str, Any]]] = {"2hop": [], "34hop": []}
    skipped: Counter[str] = Counter()
    order = sorted(records, key=lambda r: hashlib.sha256(f"{SEED}:{r['id']}".encode()).hexdigest())
    for r in order:
        if all(len(got[k]) >= want[k] for k in want):
            break
        paras = r["paragraphs"]
        if r.get("answerable") is False or len(paras) != N_PARAGRAPHS or [int(p["idx"]) for p in paras] != list(range(N_PARAGRAPHS)):
            skipped["layout"] += 1
            continue
        sup = [i for i, p in enumerate(paras) if p["is_supporting"]]
        hops = len(r["question_decomposition"])
        kind = "2hop" if hops == 2 else "34hop" if hops in (3, 4) else None
        if kind is None or len(sup) != hops or len({i // BLOCK for i in sup}) < 2:
            skipped["not_cross_block"] += 1
            continue
        if len(got[kind]) >= want[kind]:
            continue
        try:
            withdrawn_paragraph(r)
        except (KeyError, ValueError, TypeError):
            skipped["no_final_hop_support"] += 1
            continue
        if count_tokens is not None:
            texts = [unit_text(p) for p in paras]
            room = margin + (0 if answer_tokens is None else answer_tokens(r["question"]))
            if count_tokens(texts) > max_joint_tokens - room:
                skipped["joint_too_long"] += 1
                continue
            if max(count_tokens(texts[b * BLOCK : (b + 1) * BLOCK]) for b in range(N_BLOCKS)) > max_block_tokens - margin:
                skipped["block_too_long"] += 1
                continue
        got[kind].append(r)
    if any(len(got[k]) < want[k] for k in want):
        raise ValueError(f"only {len(got['2hop'])} 2-hop + {len(got['34hop'])} 3/4-hop examples qualify, need {want}")
    return got["2hop"] + got["34hop"], dict(skipped)


# --------------------------------------------------------------------------- arms


def _payload_bytes(block: dict[str, Any]) -> int:
    return int(sum(block[n].numel() * block[n].element_size()
                   for n in ("k_q", "k_s", "v_q", "v_s", "beta", "unit_ids", "rel_pos") if block.get(n) is not None))


class _ByteCount(io.RawIOBase):
    """Write-only sink that only counts bytes (no serialized copy held in host RAM)."""

    def __init__(self) -> None:
        self.n = 0

    def writable(self) -> bool:
        return True

    def write(self, b: Any) -> int:
        self.n += len(memoryview(b).cast("B"))
        return len(memoryview(b).cast("B"))


def _pt_bytes(obj: Any) -> int:
    """Real serialized `torch.save` size (what a .pt file on disk would hold)."""
    import torch

    sink = _ByteCount()
    torch.save(obj, sink)
    return sink.n


def _answer_budget(reader: Any, question: str) -> int:
    """Tokens the answer call adds past memory: the actual prompt + every generated token."""
    return len(reader.tokenizer(exact_suffix(question), add_special_tokens=False)["input_ids"]) + int(GEN["max_new_tokens"])


def _block_digest(block: dict[str, Any]) -> str:
    import torch

    h = hashlib.sha256()
    for n in ("k_q", "k_s", "v_q", "v_s", "beta", "unit_ids", "rel_pos", "lengths"):
        x = block.get(n)
        h.update(n.encode())
        if x is not None:
            h.update(x.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _answer(reader: Any, bank: Any, question: str, pace: Any, max_total: int, *, vis: Any = None, bias: Any = None,
            unit_id_pad: Any = None, head_weights: Any = None, position_offset: int | None = None) -> tuple[str, dict[str, dict[int, float]] | None]:
    """One answer call; with `unit_id_pad`, attention onto memory is recorded in the SAME call."""
    import torch

    pos_base = int(bank[2]) if position_offset is None else int(position_offset)
    reader._check_seq_limit(max(int(bank[2]), pos_base) + _answer_budget(reader, question), max_total)  # before any device work
    ctx = reader.kv_bias(vis, bias) if vis is not None else contextlib.nullcontext()
    with ctx:
        if unit_id_pad is None:
            return generate_from_bank(reader, bank, exact_suffix(question), checkpoint_fn=pace,
                                      position_offset=position_offset, **GEN)["text"], None
        snap: dict[str, list[Any]] = {}
        with reader.record_kv_attention(int(bank[2]), respect_kv_mask=True) as acc:
            def _cb(label: str) -> None:
                if label == "native_query_prefill" and "prefill" not in snap:
                    snap["prefill"] = [a.clone() for a in acc]
                if pace is not None:
                    pace(label)

            text = generate_from_bank(reader, bank, exact_suffix(question), checkpoint_fn=_cb,
                                      position_offset=position_offset, **GEN)["text"]
            snap["full"] = list(acc)
    attr = {}
    for when, rows in snap.items():
        att = torch.stack(rows).cpu()
        for red in ("sum", "max"):
            attr[f"{when}_{red}"] = reader.attribute_units_from_attention(att, unit_id_pad, head_weights, reduce=red)
    return text, attr


def _encode_block(reader: Any, items: Sequence[tuple[int, str]], cfg: dict[str, Any], pace: Any, *,
                  raw: bool, am: bool) -> dict[str, Any]:
    """Prefill one block alone; return its CPU block dicts (raw / kvzip INT8 / AM INT8) + token count."""
    bank = ids = slots = scores = None
    try:
        bank, ids, slots = reader.exact_block_bank(items, max_total_tokens=cfg["max_block_tokens"])
        out: dict[str, Any] = {"tokens": int(bank[2])}
        if raw:
            out["raw"] = reader.compress_block_prerope_int8(bank, None, slots, mean_keep_slots=int(bank[2]), int8=False)
        scores = reader.score_kvzip_attention(bank, corpus_ids=ids, repeat_chunk=cfg["repeat_chunk"], checkpoint_fn=pace,
                                              max_total_tokens=2 * cfg["max_block_tokens"])
        kw = {"mean_keep_slots": cfg["mean_keep"], "max_per_head": cfg["max_per_head"]}
        out["kvzip"] = reader.compress_block_prerope_int8(bank, scores, slots, **kw)
        if am:
            out["am"] = reader.compress_block_prerope_int8(bank, scores, slots, am_merge=True, **kw)
        return out
    finally:
        bank = ids = slots = scores = None


def _answer_blocks(reader: Any, blocks: Sequence[dict[str, Any]], question: str, pace: Any, max_total: int, *,
                   use_bias: bool, attribute: bool = True) -> tuple[str, Any, dict[str, Any]]:
    """Compose blocks (one bank on the device), answer, free. Returns (text, attribution, telemetry)."""
    bank = vis = bias = None
    try:
        bank, vis, bias, uid_pad = reader.compose_prerope_blocks(blocks, preserve_positions=True)
        pos_offset = reader.sink_len + sum(int(b["orig_body_len"]) for b in blocks)
        hw = (vis.sum(dim=-1) - reader.sink_len).float().cpu()  # kept slots per head
        text, attr = _answer(reader, bank, question, pace, max_total, vis=vis, bias=bias if use_bias else None,
                             unit_id_pad=uid_pad if attribute else None, head_weights=hw, position_offset=pos_offset)
        tel = {"pad_len": int(bank[2]), "live_kv_bytes": int(2 * bank[0].numel() * bank[0].element_size()),
               "unit_id_pad": uid_pad}
        return text, attr, tel
    finally:
        bank = vis = bias = None


def eval_example(reader: Any, rec: dict[str, Any], cfg: dict[str, Any], pace: Any, burst: Any, *,
                 measure_disk: bool = False, skip_am: bool = False) -> dict[str, Any]:
    """Every non-swapped arm on one example; returns preds, attributions, telemetry and the CPU kvzip donor blocks.

    `measure_disk`: also record real `torch.save` bytes of the joint bank vs the 4 compressed blocks."""
    paras = [unit_text(p) for p in rec["paragraphs"]]
    q = rec["question"]
    max_total = int(cfg["max_joint_tokens"])
    n_joint = int(reader.strict_exact_prefix_ids(paras, max_total_tokens=max_total).shape[1])  # CPU preflight
    reader._check_seq_limit(n_joint + _answer_budget(reader, q), max_total)
    preds: dict[str, str] = {}
    attrs: dict[str, Any] = {}
    tel: dict[str, Any] = {}
    stage: dict[str, float] = {}
    joint = None
    with burst(f"ex_{rec['id']}_joint"):
        t0 = time.perf_counter()
        sink_bank = (reader._sink_k, reader._sink_v, reader.sink_len)
        preds["empty_no_C"], _ = _answer(reader, sink_bank, q, pace, max_total)
        try:
            joint, _, slots = reader.exact_block_bank(list(enumerate(paras)), max_total_tokens=cfg["max_joint_tokens"])
            uid_joint = slots.view(1, 1, -1).expand(reader.n_layers, reader.n_kv_heads, -1)
            preds["joint_exact_C"], attrs["joint_exact_C"] = _answer(reader, joint, q, pace, max_total, unit_id_pad=uid_joint)
            tel["joint_len"] = int(joint[2])
            tel["joint_kv_bytes"] = int(2 * joint[0].numel() * joint[0].element_size())
            if measure_disk:
                tel["joint_pt_bytes"] = _pt_bytes([joint[0].to("cpu", copy=True), joint[1].to("cpu", copy=True)])
        finally:
            joint = None
        stage["joint"] = time.perf_counter() - t0
    blocks: list[dict[str, Any]] = []
    stage["encode_blocks"] = stage["compose_answer"] = 0.0  # active time inside bursts (cooldowns excluded)
    for b in range(N_BLOCKS):  # each block encode also builds the raw and AM packs (extra work vs maintain)
        with burst(f"ex_{rec['id']}_block{b}"):
            t0 = time.perf_counter()
            blocks.append(_encode_block(reader, [(i, paras[i]) for i in range(b * BLOCK, (b + 1) * BLOCK)], cfg, pace,
                                        raw=True, am=not skip_am))
            stage["encode_blocks"] += time.perf_counter() - t0
    for arm, key, use_bias in (("indep_blocks_uncompressed", "raw", False),
                               ("indep_blocks_capped_kvzip_int8", "kvzip", False),
                               ("indep_blocks_capped_am_int8", "am", True)):
        if skip_am and key == "am":
            continue
        with burst(f"ex_{rec['id']}_{key}"):
            t0 = time.perf_counter()
            preds[arm], attrs[arm], t = _answer_blocks(reader, [blk[key] for blk in blocks], q, pace, max_total,
                                                       use_bias=use_bias)
            stage["compose_answer"] += time.perf_counter() - t0
        tel[f"{key}_pad_len"] = t["pad_len"]
        tel[f"{key}_live_kv_bytes"] = t["live_kv_bytes"]
        if key != "raw":
            tel[f"{key}_disk_bytes"] = sum(_payload_bytes(blk[key]) for blk in blocks)
            tel[f"{key}_max_head_len"] = max(int(blk[key]["lengths"].max()) for blk in blocks)
            if measure_disk:
                tel[f"{key}_pt_bytes"] = _pt_bytes([blk[key] for blk in blocks])
    kvzip_blocks = [blk["kvzip"] for blk in blocks]
    blocks = []
    # O(1)-block maintain(): withdraw the final-hop paragraph, re-encode ONLY its block.
    w = withdrawn_paragraph(rec)
    wb = w // BLOCK
    reused = [blk for i, blk in enumerate(kvzip_blocks) if i != wb]
    before = [_block_digest(blk) for blk in reused]
    with burst(f"ex_{rec['id']}_withdraw"):
        t0 = time.perf_counter()
        new = _encode_block(reader, [(i, paras[i]) for i in range(wb * BLOCK, (wb + 1) * BLOCK) if i != w], cfg, pace,
                            raw=False, am=False)
        stage["maintain_encode_1block"] = time.perf_counter() - t0
        maintained = [new["kvzip"] if i == wb else blk for i, blk in enumerate(kvzip_blocks)]
        preds["withdrawn_hop_block_int8"], wattr, wt = _answer_blocks(reader, maintained, q, pace, max_total, use_bias=False)
        stage["maintain_1block"] = time.perf_counter() - t0
    tel["withdrawn_paragraph"] = w
    tel["withdrawn_absent_from_bank"] = not bool((wt["unit_id_pad"] == w).any())
    tel["withdrawn_attr_max"] = max(float(a.get(w, 0.0)) for a in wattr.values())
    tel["reused_blocks_bit_identical"] = before == [_block_digest(blk) for blk in reused]
    tel["maintain_tokens_fraction"] = round(new["tokens"] / max(tel.get("joint_len", 1), 1), 4)
    del new, maintained, wt
    return {"preds": preds, "attrs": attrs, "withdrawn_attrs": wattr, "telemetry": tel, "stage_seconds": stage,
            "donor_blocks": kvzip_blocks}


def eval_swapped(reader: Any, rec: dict[str, Any], donor_blocks: Sequence[dict[str, Any]], pace: Any,
                 cfg: dict[str, Any]) -> str:
    """Example i's question on example (i+1)'s compressed kvzip blocks (zero recipient context)."""
    return _answer_blocks(reader, donor_blocks, rec["question"], pace, int(cfg["max_joint_tokens"]), use_bias=False,
                          attribute=False)[0]


def summarize(recs: Sequence[dict[str, Any]], rows: Sequence[dict[str, Any]], *, skip_am: bool = False) -> dict[str, Any]:
    n = len(recs)
    ARMS, ATTR_ARMS, BOOT_PAIRS = _active(skip_am)
    packs = ("raw", "kvzip") if skip_am else ("raw", "kvzip", "am")
    disks = ("kvzip",) if skip_am else ("kvzip", "am")
    golds = [[r["answer"], *r.get("answer_aliases", [])] for r in recs]
    f1 = {a: [answer_f1_em(rows[i]["preds"][a], golds[i])[0] for i in range(n)] for a in ARMS}
    em = {a: [answer_f1_em(rows[i]["preds"][a], golds[i])[1] for i in range(n)] for a in ARMS}
    out: dict[str, Any] = {"arms": {a: {"f1": round(sum(f1[a]) / n, 4), "em": round(sum(em[a]) / n, 4)} for a in ARMS}}
    out["paired_bootstrap_f1"] = {f"{a}-{b}": _bootstrap(f1[a], f1[b]) for a, b in BOOT_PAIRS}
    donor_gold = [[recs[(i + 1) % n]["answer"], *recs[(i + 1) % n].get("answer_aliases", [])] for i in range(n)]
    out["swapped_donor_f1"] = round(sum(answer_f1_em(rows[i]["preds"]["swapped_blocks_int8"], donor_gold[i])[0]
                                        for i in range(n)) / n, 4)
    sups = [[i for i, p in enumerate(r["paragraphs"]) if p["is_supporting"]] for r in recs]
    ids = list(range(N_PARAGRAPHS))

    def _mean(ms: Sequence[dict[str, float]]) -> dict[str, float]:
        return {k: round(sum(m[k] for m in ms) / len(ms), 4) for k in ms[0]}

    retr = {"bm25": _mean([support_metrics(bm25_rank(r["question"], [unit_text(p) for p in r["paragraphs"]]), s)
                           for r, s in zip(recs, sups)])}
    for a in ATTR_ARMS:
        for v in ATTR_VARIANTS:
            ranked_list = [_ranked_units(rows[i]["attrs"][a][v], ids) for i in range(n)]
            m_ret = _mean([support_metrics(ranked_list[i], sups[i]) for i in range(n)])
            m_ret["mean_attributed"] = round(sum(len(rk) for rk in ranked_list) / n, 2)
            retr[f"{a}:{v}"] = m_ret
    out["support_retrieval"] = retr
    tel = [r["telemetry"] for r in rows]
    out["withdrawn_zero_leak"] = sum(t["withdrawn_absent_from_bank"] and t["withdrawn_attr_max"] == 0.0 for t in tel)
    out["reused_blocks_bit_identical"] = sum(t["reused_blocks_bit_identical"] for t in tel)
    mean = lambda k: round(sum(t[k] for t in tel) / n, 2)  # noqa: E731
    out["systems"] = {
        "mean_joint_len": mean("joint_len"),
        **{f"mean_{k}_pad_len": mean(f"{k}_pad_len") for k in packs},
        **{f"{k}_live_kv_tensor_ratio": round(sum(t["joint_kv_bytes"] / t[f"{k}_live_kv_bytes"] for t in tel) / n, 3)
           for k in packs},
        **{f"{k}_disk_ratio": round(sum(t["joint_kv_bytes"] / t[f"{k}_disk_bytes"] for t in tel) / n, 3)
           for k in disks},
        **{f"{k}_disk_pt_ratio": round(t["joint_pt_bytes"] / t[f"{k}_pt_bytes"], 3)
           for t in tel[:1] if "joint_pt_bytes" in t for k in disks},  # example 0, real torch.save bytes
        "max_head_len": max(t["kvzip_max_head_len"] for t in tel),
        "maintain_1block_fraction": 1.0 / N_BLOCKS,
        "mean_maintain_tokens_fraction": round(sum(t["maintain_tokens_fraction"] for t in tel) / n, 4),
    }
    return out


# --------------------------------------------------------------------------- runner


def run(model: str, recs: Sequence[dict[str, Any]], cfg: dict[str, Any], *, device: str = "cuda:0",
        skip_am: bool = False) -> dict[str, Any]:
    import torch

    from atlas.benchmarks.native_kv_corpus_pilot import _burst
    from atlas.benchmarks.train_gist_memory import GPU_LOCK, _exclusive_gpu_lock
    from atlas.gpu_guard import GpuThermalGuard, resolve_nvidia_smi_index
    from atlas.kv_reader import NativeKvReader

    snap = SNAPSHOTS[model]
    if not snap.exists():
        raise FileNotFoundError(f"Local snapshot missing: {snap}")
    use_cuda = str(device).startswith("cuda")
    guard = (GpuThermalGuard(gpu_index=resolve_nvidia_smi_index(torch.device(device).index or 0), max_temp_c=75.0, soft_temp_c=67.0, resume_temp_c=63.0,
                             max_burst_seconds=240.0, require_ac=True) if use_cuda else None)
    last_pace = [time.perf_counter()]
    bursts: list[dict[str, Any]] = []

    def pace(label: str) -> None:  # callers sync first; rest = DUTY_REST_FRAC x active => duty <= 69%
        if guard is None:
            return
        guard.pace(sleep_s=1.2, duty_sleep_s=DUTY_REST_FRAC * max(0.0, time.perf_counter() - last_pace[0]))
        guard.checkpoint(label)
        last_pace[0] = time.perf_counter()

    def _layer_pace(_module: Any, _args: Any) -> None:  # sync + rest only every >= PACE_ACTIVE_S of compute
        if time.perf_counter() - last_pace[0] >= PACE_ACTIVE_S:
            torch.cuda.synchronize()
            pace("layer")

    @contextlib.contextmanager
    def burst(label: str):
        t_b = time.perf_counter()
        if guard is None:
            yield
            bursts.append({"burst": label, "seconds": round(time.perf_counter() - t_b, 2),
                           "peak_cuda_alloc_mib": 0.0, "peak_cuda_reserved_mib": 0.0, "telemetry": {"peak_temp_c": 0.0}})
            return
        last_pace[0] = t_b
        try:
            with _burst(guard, label, 0.0, bursts):
                yield
        finally:
            time.sleep(max(COOLDOWN_S, DUTY_REST_FRAC * (time.perf_counter() - t_b)))

    pace_cb = pace if use_cuda else None
    reader = None
    hooks: list[Any] = []
    rows: list[dict[str, Any]] = []
    first_donor = None
    t0 = time.perf_counter()
    with _exclusive_gpu_lock(GPU_LOCK):  # one heavy job at a time, cuda or cpu; held through teardown
        exc_ref: BaseException | None = None
        try:
            with burst("setup"):
                reader = NativeKvReader(snap, device=device, sink_prefix=CHAT_SINK_PREFIX)
                if use_cuda:  # one by one: a partial registration is still removed in teardown
                    for idx, layer in enumerate(reader.model.model.layers):
                        if idx % PACE_EVERY_LAYERS == 0:
                            hooks.append(layer.register_forward_pre_hook(_layer_pace))
                _ = reader.newline_token_ids
            for i, rec in enumerate(recs):
                row = eval_example(reader, rec, cfg, pace_cb, burst, measure_disk=i == 0, skip_am=skip_am)
                donor = row.pop("donor_blocks")
                if i == 0:
                    first_donor = donor
                else:  # example i-1 answered on example i's blocks: only one donor set is ever held
                    with burst(f"swapped{i - 1}"):
                        rows[i - 1]["preds"]["swapped_blocks_int8"] = eval_swapped(reader, recs[i - 1], donor, pace_cb, cfg)
                donor = None
                rows.append(row)
                gc.collect()
            with burst(f"swapped{len(recs) - 1}"):
                rows[-1]["preds"]["swapped_blocks_int8"] = eval_swapped(reader, recs[-1], first_donor, pace_cb, cfg)
        except BaseException as exc:
            exc_ref = exc
            raise
        finally:
            seen: set[int] = set()
            stack = [exc_ref] if exc_ref is not None else []
            while stack:  # chained-exception frames must not pin device tensors past teardown
                cur = stack.pop()
                if cur is None or id(cur) in seen:
                    continue
                seen.add(id(cur))
                if cur.__traceback__ is not None:
                    with contextlib.suppress(Exception):
                        traceback.clear_frames(cur.__traceback__)
                stack.extend((cur.__cause__, cur.__context__))
                if isinstance(cur, BaseExceptionGroup):
                    stack.extend(cur.exceptions)
            exc_ref = cur = None
            stack.clear()
            for h in hooks:
                with contextlib.suppress(Exception):
                    h.remove()
            hooks = []
            if reader is not None:
                with contextlib.suppress(Exception):
                    reader.close()
            reader = first_donor = None
            gc.collect()
            if use_cuda:
                with contextlib.suppress(Exception):
                    torch.cuda.synchronize()
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()  # final teardown flush only
            if guard is not None:
                with contextlib.suppress(Exception):
                    guard.stop()
    report: dict[str, Any] = {"model": model, "device": device, "checkpoint": snap.name, "seed": SEED, "cfg": cfg,
                              "gen": GEN, "n_examples": len(recs), "example_ids": [r["id"] for r in recs]}
    report.update(summarize(recs, rows, skip_am=skip_am))
    report["preds"] = {a: [r["preds"][a][:120] for r in rows] for a in _active(skip_am)[0]}
    stage_s: dict[str, float] = {}
    for r in rows:
        for k, s in r["stage_seconds"].items():
            stage_s[k] = round(stage_s.get(k, 0.0) + s, 2)
    report["stage_seconds"] = stage_s
    report["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    report["pacing"] = {"duty_rest_frac": DUTY_REST_FRAC, "cooldown_s": COOLDOWN_S,
                        "pace_every_layers": PACE_EVERY_LAYERS, "pace_active_s": PACE_ACTIVE_S}
    arm_of = {"joint": "empty_and_joint_exact_C", "raw": "indep_blocks_uncompressed", "kvzip": "indep_blocks_capped_kvzip_int8",
              "am": "indep_blocks_capped_am_int8", "withdraw": "withdrawn_hop_block_int8", "block": "block_encode"}
    peak_alloc: dict[str, float] = {}
    for b in bursts:  # per-arm max of the CUDA allocator peak (reset at every burst start)
        m = re.fullmatch(r"ex_.+_(joint|raw|kvzip|am|withdraw|block)\d*", b["burst"])
        arm = arm_of[m.group(1)] if m else "swapped_blocks_int8" if b["burst"].startswith("swapped") else b["burst"]
        peak_alloc[arm] = max(peak_alloc.get(arm, 0.0), float(b.get("peak_cuda_alloc_mib", 0.0)))
    report["peak_alloc_mib"] = peak_alloc
    report["peak_reserved_vram_gb"] = round(max(b["peak_cuda_reserved_mib"] for b in bursts) / 1024, 3)
    report["max_temp_c"] = max(b["telemetry"].get("peak_temp_c", 0.0) for b in bursts)
    report["wall_seconds"] = round(time.perf_counter() - t0, 1)
    n = len(recs)
    report["status"] = "ok" if report["withdrawn_zero_leak"] == n and report["reused_blocks_bit_identical"] == n else "maintain_gate_failed"
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="qwen3_1.7b", choices=sorted(SNAPSHOTS))
    ap.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    ap.add_argument("--input", type=Path, default=None, help="local musique_ans_v1.0_dev.jsonl (else the HF cache)")
    ap.add_argument("--n-examples", type=int, default=24)
    ap.add_argument("--smoke", action="store_true", help="4 examples (3 x 2-hop + 1 x 3/4-hop)")
    ap.add_argument("--mean-keep", type=int, default=DEFAULT_CFG["mean_keep"])
    ap.add_argument("--max-per-head", type=int, default=DEFAULT_CFG["max_per_head"])
    ap.add_argument("--max-joint-tokens", type=int, default=DEFAULT_CFG["max_joint_tokens"])
    ap.add_argument("--skip-am", action="store_true", help="skip the attention-matching pack and its answer arm")
    ap.add_argument("--output", type=Path, required=True,
                    help="Fresh receipt path (must not exist; never under tracked atlas/benchmarks/results/)")
    args = ap.parse_args()
    n = 4 if args.smoke else args.n_examples
    if n < 2 or args.mean_keep < 1 or args.max_per_head < 1 or not 1 <= args.max_joint_tokens <= MAX_JOINT_TOKENS_CAP:
        raise SystemExit(f"need --n-examples >= 2, --mean-keep >= 1, --max-per-head >= 1, "
                         f"1 <= --max-joint-tokens <= {MAX_JOINT_TOKENS_CAP}")
    out = fresh_untracked_output_path(args.output)
    cfg = {**DEFAULT_CFG, "mean_keep": args.mean_keep, "max_per_head": args.max_per_head,
           "max_joint_tokens": args.max_joint_tokens}
    records, source = load_records(args.input)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(SNAPSHOTS[args.model]), local_files_only=True)
    count = lambda texts: len(tok(CHAT_SINK_PREFIX + serialize_exact_prefix_units(texts))["input_ids"])  # noqa: E731
    answer = lambda q: len(tok(exact_suffix(q), add_special_tokens=False)["input_ids"]) + int(GEN["max_new_tokens"])  # noqa: E731
    recs, skipped = select_examples(records, n, count_tokens=count, max_joint_tokens=cfg["max_joint_tokens"],
                                    max_block_tokens=cfg["max_block_tokens"], answer_tokens=answer)
    res = run(args.model, recs, cfg, device=args.device, skip_am=args.skip_am)
    res["data"] = {**source, "selection_skipped": skipped}
    blob = json.dumps(res, separators=(",", ":"))
    write_text_exclusive(out, blob)
    print(f"=== BLOCK COMPOSE MUSIQUE {args.model} n={n} ({res['wall_seconds']}s) -> {out}")
    for arm, row in res["arms"].items():
        print(f"  {arm:32s} F1={row['f1']:.3f} EM={row['em']:.3f}")
    for k, b in res["paired_bootstrap_f1"].items():
        print(f"  {k:62s} {b['mean_diff']:+.3f} CI95 {b['ci95']}")
    for k, m in res["support_retrieval"].items():
        print(f"  {k:52s} " + " ".join(f"{a}={v:.3f}" for a, v in m.items()))
    print(f"  systems={res['systems']} zero_leak={res['withdrawn_zero_leak']}/{n} reused={res['reused_blocks_bit_identical']}/{n} "
          f"peak_vram={res['peak_reserved_vram_gb']}GB max_temp={res['max_temp_c']}C")
    return 0 if res["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
