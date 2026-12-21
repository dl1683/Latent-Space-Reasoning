"""maintain()-time neighbor-contextualized persistent KV: falsification benchmark (Qwen3-4B, MuSiQue 2-hop).

Claim under test: compiling a unit's persistent KV query-blind in the context of its retrieval-graph neighbor
(at maintain() time, keeping ONLY the unit's own slots) carries neighbor facts that the unit alone does not.

Panel (retrieval-only, query-blind, zero reader peeking): MuSiQue-Ans dev 2-hop items whose hop-1 paragraph h1 and
hop-2 paragraph h2 (from question_decomposition[0/1].paragraph_support_idx) have different titles, h1 is BM25 rank 1
for the question while h2 is not, h2 is BM25 rank 1 for h1's own rendered text (nb@1), the gold/alias occurs in h2
(word-boundary) and never in h1 or the question. rand_nb = the answer-free non-supporting paragraph whose rendered
block length is closest to h2's. nb1_cf = h2 with every answer/alias span replaced by a type-matched, collision-free
counterfactual target. eval120 = first 120 qualifying items in dataset order; calib10 = 10 disjoint items from the
rest spread over char-length deciles of h1 + h2 (RuntimeError if < 130 qualify).

Prompt = Qwen3 chat template (enable_thinking=False) split token-exactly into
  preamble [0..P-1] (system + "<|im_start|>user\\nContext:\\n") | [neighbor block] | h1 block | suffix
every document block rendered "[Doc]\\nTitle: {title}\\n{text}\\n\\n" and suffix "Question: {q}\\n" + template tail.
Input ids are the concatenated segment ids, so preamble / h1 / suffix ids are bit-identical across variants.

Arms (greedy, fresh DynamicCache each, joint reader over all layers, memory_rope_mode="negative", bias 0):
  1 text_only                    [pre + h1 + suf], memory=None
  2 kv_alone                     KV of [pre + h1] (all P + |h1| slots) -> generate on suf
  3 kv_neighbor_ctx              KV of [pre + nb1 + h1], keep [0..P-1] + h1 slots, prefix_len = h1_end -> suf
  4 kv_random_ctx                same with rand_nb
  5 neighbor_text_equal_budget   [pre + nb1[:|h1|] + suf], memory=None
  6 oracle_text_plus_neighbor    [pre + nb1 + h1 + suf], memory=None
  7 oracle_text_cf_edit          [pre + nb1_cf + h1 + suf], memory=None    (scored vs cf_target)
  8 kv_neighbor_cf_edit          KV of [pre + nb1_cf + h1], h1 slots only  (scored vs cf_target)
  calib10 only: neighbor_text_full_alone [pre + nb1 + suf] (diagnostic, unscored by the verdict)
Contextual arms retain ZERO neighbor tokens and attend exactly P + |h1| memory slots, like kv_alone / text_only.

Before scoring: parity (first 2 panel items) of oracle_text_plus_neighbor vs joint_all_prefix_kv (first-token and
4-step teacher-forced max |logit diff| <= LADDER_TOL by dtype, finite, probe-padded after an early EOS so all 4 steps
are always checked; greedy token match rate == 1.0), streamed preamble-KV identity of nb / rand / cf compiles vs the
h1_only preamble slice (one variant alive at a time; exact slot positions, K/V lengths, prefix_len and neighbor gap,
all K/V finite; max |diff| / max |ref| <= PREAMBLE_KV_TOL by dtype; bit-identity reported: it holds exactly only when
the neighbor blocks have equal token length, GEMM shapes otherwise round differently), a CPU torch.save round trip of
h1_only's (native_kv, slot_positions, prefix_len) reproducing the same greedy tokens. Tolerances (--equiv-tol /
--parity-tol, --preamble-kv-tol) must be finite and > 0; a failed gate still writes the receipt and exits 2.

Scoring: SQuAD/MuSiQue-normalized EM / F1; cluster (h1 title) paired bootstrap 95% CIs (10k, seed 20261204).
Verdict precedence (first match wins): INVALID_ORACLE -> ADVANCE -> KILL_KV_PIVOT_TO_TRAINED -> ROUTING_ONLY ->
INCONCLUSIVE (see decide_verdict). Final only on the full eval120 panel.

Safety: --device cpu never touches CUDA. Workload bounds: 1 <= --max-new-tokens <= 64, longest panel prompt <= 2048
tokens. --device cuda reuses gpu_session (lock + bridge lease before from_pretrained, >= 10 GiB class admission plus an
explicit weights + KV + workspace VRAM estimate), host RAM used + estimated load < 50 GiB before from_pretrained,
fused-only SDPA, GpuThermalGuard bursts with breathe() between
arms (<= 70% duty) and a watchdog checkpoint before EVERY forward inside generate() (pre-hook on the trunk).
Results stream to <out>.jsonl (fingerprinted, fsync per question, --resume skips completed ids, torn tail dropped);
parity re-runs on every invocation (resume included) and a failed gate halts before any question is scored.

Usage:
  python -m atlas.benchmarks.eval_neighbor_ctx_kv --smoke-tiny
  python -m atlas.benchmarks.eval_neighbor_ctx_kv --split calib10 [--device cuda] [--resume]
  python -m atlas.benchmarks.eval_neighbor_ctx_kv --split eval120 --device cuda --resume
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import gc
import hashlib
import io
import json
import math
import os
import re
import string
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from atlas.benchmarks.eval_gated_reader_swap import LADDER_SDPA_BACKENDS as FUSED_SDPA_BACKENDS
from atlas.benchmarks.eval_gated_reader_swap import (HOST_RAM_MAX_USED_GB, HOST_RAM_MIN_AVAIL_GB, LADDER_TOL,
                                                     _check_host_ram, _host_ram_gb, _clear_exc_chain, _discover,
                                                     _fused_sdpa_preflight, _Runtime, gpu_session, min_free_vram_gb)
from atlas.gated_reader import GatedLatentReader, LatentMemoryInput, extract_attached_prerope_kv

ROOT = Path(__file__).resolve().parents[2]
MUSIQUE_GLOB = "data_local/hf/datasets--dgslibisey--MuSiQue/snapshots/*/musique_ans_v1.0_dev.jsonl"
STOPWORDS_FILE = Path(__file__).with_name("english_stopwords_sklearn_1_9_1.txt")
BM25_K1, BM25_B = 1.5, 0.75
N_EVAL, N_CALIB = 120, 10
SYSTEM_PROMPT = "Answer the question with only the short final answer (name, date, or number). No explanation."
FALLBACK_TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
YEAR_POOL = ("1847", "1793", "1914", "1682", "1871", "1938")
NUMBER_POOL = ("4739", "8261", "3194", "6582")
ENTITY_POOL = ("Zorvath Kestrel", "Marveth Lindor", "Caldris Vane", "Tervin Halstead", "Brelik Soren")
D_ATLAS = 8  # native KV only; the unused bridges stay tiny
ADMIT_4B_CLASS_PARAMS = int(4.0e9)  # gpu_session.admit maps this class to >= 10 GiB free VRAM
# Preamble KV is causally identical across neighbors; the tolerance (max |diff| / max |ref|) only absorbs GEMM-shape
# rounding (FP32 CPU measured ~1e-7 relative). The BF16 value is an unvalidated prior: calib10 measures it.
PREAMBLE_KV_TOL = {"float32": 1e-5, "other": 0.03}
N_PARITY, PARITY_TF_STEPS = 2, 4
PARITY_PROBE_IDS = (11, 13, 17, 19, 23, 29, 31, 37)  # fixed teacher-forcing fillers after an early EOS (stop ids skipped)
MAX_NEW_TOKENS_CAP, MAX_PROMPT_TOKENS = 64, 2048  # workload bounds: fail closed above these
HOST_LOAD_FALLBACK_GB = 8.5  # BF16 Qwen3-4B checkpoint when no weight files can be sized
N_BOOT, BOOT_SEED = 10_000, 20261204
ARMS = ("text_only", "kv_alone", "kv_neighbor_ctx", "kv_random_ctx", "neighbor_text_equal_budget",
        "oracle_text_plus_neighbor", "oracle_text_cf_edit", "kv_neighbor_cf_edit")
CF_ARMS = ("oracle_text_cf_edit", "kv_neighbor_cf_edit")
DIAG_ARM = "neighbor_text_full_alone"
COMPARISONS = (("kv_neighbor_ctx", "text_only"), ("kv_neighbor_ctx", "kv_alone"), ("kv_neighbor_ctx", "kv_random_ctx"),
               ("kv_neighbor_ctx", "neighbor_text_equal_budget"), ("kv_alone", "text_only"),
               ("oracle_text_plus_neighbor", "kv_neighbor_ctx"))

# --------------------------------------------------------------------------- BM25 + panel


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _load_stopwords() -> frozenset[str]:
    return frozenset(w.strip() for w in STOPWORDS_FILE.read_text(encoding="utf-8").splitlines()
                     if w.strip() and not w.startswith("#"))


STOPWORDS = _load_stopwords()


def bm25_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def bm25_rank(query: str, docs: Sequence[str], exclude: Iterable[int] = ()) -> list[int]:
    """Doc indices by descending Okapi BM25 (k1=1.5, b=0.75, IDF over `docs`); ties -> lower index first."""
    toks = [bm25_tokens(d) for d in docs]
    N = len(docs)
    avgdl = sum(map(len, toks)) / max(N, 1) or 1.0
    df = collections.Counter(t for ts in toks for t in set(ts))
    tfs = [collections.Counter(ts) for ts in toks]
    q = bm25_tokens(query)
    skip = set(exclude)
    scores = []
    for i, (tf, ts) in enumerate(zip(tfs, toks)):
        if i in skip:
            continue
        s = 0.0
        norm = BM25_K1 * (1.0 - BM25_B + BM25_B * len(ts) / avgdl)
        for t in q:
            f = tf.get(t, 0)
            if f:
                idf = math.log(1.0 + (N - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * f * (BM25_K1 + 1.0) / (f + norm)
        scores.append((-s, i))
    return [i for _s, i in sorted(scores)]


def render_doc(p: dict[str, Any]) -> str:
    return f"{p['title']}\n{p['paragraph_text']}"


def doc_block(title: str, text: str) -> str:
    """The one block format used for every document in every arm (h1 ids identical across variants)."""
    return f"[Doc]\nTitle: {title.strip()}\n{text.strip()}\n\n"


def _span_re(answers: Sequence[str]) -> re.Pattern[str]:
    """Case-insensitive alternation of answers, longest first, alphanumeric-boundary safe."""
    alts = "|".join(re.escape(a) for a in sorted(set(answers), key=lambda a: (-len(a), a)))
    return re.compile(rf"(?<![A-Za-z0-9])(?:{alts})(?![A-Za-z0-9])", re.IGNORECASE)


def contains_answer(text: str, answers: Sequence[str]) -> bool:
    """Word-boundary-aware span match (used for the h2 'answer present' check and the CF replacement)."""
    return bool(answers) and _span_re(answers).search(text) is not None


def _norm_contains(text: str, phrase: str) -> bool:
    """True when normalize_answer(phrase) occurs as a contiguous token sequence of normalize_answer(text)."""
    p = normalize_answer(phrase)
    return bool(p) and f" {p} " in f" {normalize_answer(text)} "


def mentions_answer(text: str, answers: Sequence[str]) -> bool:
    """Strict leakage check (h1, question, rand_nb, CF output): a gold/alias occurs as a raw case-insensitive substring
    anywhere OR as a contiguous token sequence under the official EM normalizer (so "Zorvath Kestrel" leaks gold
    "Zorvath, Kestrel")."""
    low = text.lower()
    return any(a.lower() in low or _norm_contains(text, a) for a in answers if a.strip())


def clean_answers(row: dict[str, Any]) -> list[str]:
    """[gold] + aliases, stripped, empty / whitespace-only dropped, order-preserving unique (case-insensitive)."""
    out, seen = [], set()
    for a in [row.get("answer", "")] + list(row.get("answer_aliases") or []):
        a = str(a).strip()
        if a and a.lower() not in seen:
            seen.add(a.lower())
            out.append(a)
    return out


def answer_type(gold: str) -> str:
    g = gold.strip()
    if re.fullmatch(r"\d{4}", g) and 1000 <= int(g) <= 2099:
        return "year"
    if re.fullmatch(r"[\d][\d,.]*", g):
        return "number"
    return "entity"


def make_cf_neighbor(h2: dict[str, Any], h1: dict[str, Any], question: str, answers: Sequence[str]
                     ) -> tuple[dict[str, str], str]:
    """-> ({"title", "paragraph_text"} with every answer/alias span replaced, cf_target). ValueError if impossible.

    cf_target: first type-matched pool entry that occurs (case-insensitive substring) in none of h1, h2, the question
    or any answer, whose normalized form equals no normalized answer and occurs as a normalized token sequence in none
    of h1, h2 or the question, and that mentions no answer itself (raw or normalized). Replacement is one longest-first
    boundary-aware pass; afterwards no gold/alias may remain even as a substring (e.g. gold "250" inside "2500" fails
    closed) or as a normalized token sequence.
    """
    answers = [a for a in answers if a.strip()]
    if not answers:
        raise ValueError("no non-empty answers")
    pool = {"year": YEAR_POOL, "number": NUMBER_POOL, "entity": ENTITY_POOL}[answer_type(answers[0])]
    texts = (render_doc(h1), render_doc(h2), question)
    hay = "\n".join([*texts, *answers]).lower()
    norm_answers = {normalize_answer(a) for a in answers}
    target = next((c for c in pool if c.lower() not in hay and normalize_answer(c) not in norm_answers
                   and not any(_norm_contains(t, c) for t in texts) and not mentions_answer(c, answers)), None)
    if target is None:
        raise ValueError("no collision-free counterfactual target")
    rx = _span_re(answers)
    title, text = rx.sub(target, h2["title"]), rx.sub(target, h2["paragraph_text"])
    if text == h2["paragraph_text"]:
        raise ValueError("counterfactual replacement did not change h2 text")
    if mentions_answer(f"{title}\n{text}", answers):
        raise ValueError("gold/alias still present (substring) after counterfactual replacement")
    return {"title": title, "paragraph_text": text}, target


def _length_fn(encode: Callable[[str], list[int]] | None) -> Callable[[str], int]:
    return (lambda s: len(encode(s))) if encode is not None else len


def qualify(row: dict[str, Any], encode: Callable[[str], list[int]] | None = None
            ) -> tuple[dict[str, Any] | None, str]:
    """One MuSiQue row -> (panel record, "ok") or (None, exclusion reason). Retrieval-only: never runs a reader."""
    paras = row["paragraphs"]
    if any(int(p["idx"]) != i for i, p in enumerate(paras)):
        raise ValueError(f"{row['id']}: paragraph idx does not match list position")
    dec = row.get("question_decomposition") or []
    if len(dec) != 2:
        return None, "not_2hop"
    h1, h2 = int(dec[0]["paragraph_support_idx"]), int(dec[1]["paragraph_support_idx"])
    if h1 == h2:
        return None, "same_support_idx"
    if paras[h1]["title"].strip().lower() == paras[h2]["title"].strip().lower():
        return None, "same_title"
    q = row["question"]
    docs = [render_doc(p) for p in paras]
    rq = bm25_rank(q, docs)
    if rq[0] != h1:
        return None, "h1_not_bm25_rank1"
    if rq[0] == h2:  # unreachable once h1 is rank 1; kept as the explicit K=1 rule
        return None, "h2_bm25_rank1"
    if bm25_rank(docs[h1], docs, exclude=(h1,))[0] != h2:
        return None, "h2_not_nb_at_1"
    answers = clean_answers(row)
    if not answers:
        return None, "no_answer"
    if not contains_answer(paras[h2]["paragraph_text"], answers):
        return None, "answer_not_in_h2"
    if mentions_answer(docs[h1], answers) or mentions_answer(q, answers):
        return None, "answer_leaks_h1_or_question"
    L = _length_fn(encode)
    blk = lambda p: doc_block(p["title"], p["paragraph_text"])
    l2 = L(blk(paras[h2]))
    cands = [(abs(L(blk(paras[j])) - l2), j) for j in range(len(paras))
             if j not in (h1, h2) and not mentions_answer(docs[j], answers)]
    if not cands:
        return None, "no_random_neighbor"
    rand_nb = min(cands)[1]
    try:
        cf, cf_target = make_cf_neighbor(paras[h2], paras[h1], q, answers)
    except ValueError:
        return None, "cf_failed"
    rec = {"id": row["id"], "question": q, "answers": answers, "answer_type": answer_type(answers[0]),
           "h1": h1, "h2": h2, "rand_nb": rand_nb, "cf_target": cf_target,
           "h1_doc": {"title": paras[h1]["title"], "paragraph_text": paras[h1]["paragraph_text"]},
           "nb_doc": {"title": paras[h2]["title"], "paragraph_text": paras[h2]["paragraph_text"]},
           "rand_doc": {"title": paras[rand_nb]["title"], "paragraph_text": paras[rand_nb]["paragraph_text"]},
           "cf_doc": cf, "h1_title": paras[h1]["title"].strip(),
           "char_len_h1_h2": len(docs[h1]) + len(docs[h2])}
    return rec, "ok"


def load_musique(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def discover_musique() -> Path | None:
    hits = sorted(ROOT.glob(MUSIQUE_GLOB))
    return hits[0] if hits else None


def panel_sha256(records: dict[str, list[dict[str, Any]]]) -> str:
    """SHA-256 over the full rendered content of every record: ids/indices, question, gold + aliases, and the
    title + text of h1, h2, rand_nb and the counterfactual neighbor, plus cf_target."""
    doc = lambda d: [d["title"], d["paragraph_text"]]
    keep = {s: [[r["id"], r["h1"], r["h2"], r["rand_nb"], r["question"], list(r["answers"]), doc(r["h1_doc"]),
                 doc(r["nb_doc"]), doc(r["rand_doc"]), r["cf_target"], doc(r["cf_doc"])] for r in recs]
            for s, recs in records.items()}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_panel(rows: Sequence[dict[str, Any]], encode: Callable[[str], list[int]] | None = None, *,
                n_eval: int = N_EVAL, n_calib: int = N_CALIB) -> dict[str, Any]:
    """Qualify every row (dataset order), freeze eval = first n_eval, calib = n_calib from the rest by char-length
    deciles (tokenizer-independent membership). RuntimeError when fewer than n_eval + n_calib qualify."""
    qual, reasons = [], collections.Counter()
    for row in rows:
        rec, why = qualify(row, encode)
        reasons[why] += 1
        if rec is not None:
            qual.append(rec)
    need = int(n_eval) + int(n_calib)
    if len(qual) < need:
        raise RuntimeError(f"only {len(qual)} qualifying items < {need} required (refusing to shrink the panel); "
                           f"exclusions {dict(reasons)}")
    ev, rest = qual[:n_eval], qual[n_eval:]
    order = sorted(range(len(rest)), key=lambda i: (rest[i]["char_len_h1_h2"], i))
    picks = sorted({order[round(k * (len(rest) - 1) / max(n_calib - 1, 1))] for k in range(n_calib)})
    calib = [rest[i] for i in picks]
    if len(calib) != n_calib:
        raise RuntimeError("calibration decile picks collided")
    splits = {"calib10": calib, "eval120": ev}
    return {"splits": splits, "n_qualifying": len(qual), "exclusions": dict(reasons),
            "panel_sha256": panel_sha256(splits),
            "stopwords_sha256": hashlib.sha256(STOPWORDS_FILE.read_bytes()).hexdigest()}


# --------------------------------------------------------------------------- prompt rendering + token-exact slicing


class PromptTokenizer:
    """encode/decode + the chat preamble/tail split; HF tokenizers use their chat template, smoke tokenizers a fallback."""

    _MARK = "⁣ATLAS_BODY_MARK⁣"

    def __init__(self, tok: Any, system: str = SYSTEM_PROMPT) -> None:
        self.tok, self.system = tok, system
        self.has_template = bool(getattr(tok, "chat_template", None)) and hasattr(tok, "apply_chat_template")
        if self.has_template:
            s = self._template(f"Context:\n{self._MARK}")
            if s.count(self._MARK) != 1:
                raise ValueError("chat template must render the user content verbatim exactly once")
            self.header, self.tail = s.split(self._MARK)
        else:
            self.header = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nContext:\n"
            self.tail = FALLBACK_TAIL
        if not self.header.endswith("Context:\n"):
            raise ValueError(f"preamble must end right before the context body, got {self.header[-40:]!r}")

    def _template(self, user: str) -> str:
        return self.tok.apply_chat_template([{"role": "system", "content": self.system},
                                             {"role": "user", "content": user}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=True)

    def suffix_text(self, question: str) -> str:
        return f"Question: {question.strip()}\n{self.tail}"

    def full_text(self, blocks: Sequence[str], question: str) -> str:
        """The whole rendered prompt string; with a template it must equal the template's own rendering."""
        body = "".join(blocks) + f"Question: {question.strip()}\n"
        s = self.header + body + self.tail
        if self.has_template and s != self._template(f"Context:\n{body}"):
            raise ValueError("segment concatenation differs from the chat template rendering")
        return s


def render_arms(rec: dict[str, Any], ptok: PromptTokenizer) -> dict[str, Any]:
    """Token-exact segments: preamble [0..P-1] | [neighbor] | h1 | suffix, ids = concatenated segment ids.

    Verifies preamble / h1 / suffix ids are identical across h1_only, nb_h1, rand_h1, cf_h1, builds the contextual
    pinned positions (preamble + h1 slots only) and reports whether re-tokenizing each full string reproduces the
    concatenation (retok_exact; diagnostic, the arms always use the concatenated ids).
    """
    blk = lambda d: doc_block(d["title"], d["paragraph_text"])
    pre, suf = ptok.encode(ptok.header), ptok.encode(ptok.suffix_text(rec["question"]))
    seg = {"h1": ptok.encode(blk(rec["h1_doc"])), "nb": ptok.encode(blk(rec["nb_doc"])),
           "rand": ptok.encode(blk(rec["rand_doc"])), "cf": ptok.encode(blk(rec["cf_doc"]))}
    if not pre or not seg["h1"] or not suf:
        raise ValueError(f"{rec['id']}: empty preamble / h1 / suffix segment")
    P, h1 = len(pre), seg["h1"]
    variants: dict[str, dict[str, Any]] = {}
    for name, ctx in (("h1_only", None), ("nb_h1", "nb"), ("rand_h1", "rand"), ("cf_h1", "cf")):
        ctx_ids = [] if ctx is None else seg[ctx]
        h1_start = P + len(ctx_ids)
        prefix = pre + ctx_ids + h1
        ids = prefix + suf
        if ids[:P] != pre or ids[h1_start:h1_start + len(h1)] != h1 or ids[len(prefix):] != suf:
            raise AssertionError(f"{rec['id']}/{name}: token slicing broken")
        blocks = [blk(rec[f"{ctx}_doc"])] if ctx is not None else []
        text = ptok.full_text(blocks + [blk(rec["h1_doc"])], rec["question"])
        variants[name] = {"prefix": prefix, "ids": ids, "h1_start": h1_start, "h1_end": h1_start + len(h1),
                          "pinned": list(range(P)) + list(range(h1_start, h1_start + len(h1))),
                          "retok_exact": ptok.encode(text) == ids}
    for name, v in variants.items():  # bit-identical shared segments (by construction; asserted anyway)
        if v["ids"][:P] != pre or v["ids"][v["h1_start"]:v["h1_end"]] != h1 or v["ids"][v["h1_end"]:] != suf:
            raise AssertionError(f"{rec['id']}/{name}: shared segment drift")
        if len(v["pinned"]) != P + len(h1) or v["h1_end"] != len(v["prefix"]):
            raise AssertionError(f"{rec['id']}/{name}: pinned budget drift")
    return {"pre": pre, "suf": suf, "P": P, "seg": seg, "variants": variants,
            "nb_trunc": seg["nb"][:len(h1)],
            "lengths": {"P": P, "h1": len(h1), "nb": len(seg["nb"]), "rand": len(seg["rand"]), "cf": len(seg["cf"]),
                        "suffix": len(suf), "delta_nb_toks": len(seg["rand"]) - len(seg["nb"]),
                        "delta_cf_toks": len(seg["cf"]) - len(seg["nb"])},
            "retok_exact": {n: v["retok_exact"] for n, v in variants.items()}}


# --------------------------------------------------------------------------- model-side helpers


def _dev(reader: GatedLatentReader) -> torch.device:
    return next(reader.base_model.parameters()).device


def _as_ids(ids: Sequence[int], dev: Any) -> torch.Tensor:
    return torch.tensor([list(ids)], dtype=torch.long, device=dev)


@contextlib.contextmanager
def watchdog_hook(reader: GatedLatentReader, rt: Any, tag: str) -> Any:
    """Forward pre-hook on the decoder trunk: rt.checkpoint() runs before EVERY forward (prefill and each decode step),
    so a watchdog trip raises before the next forward is submitted. Removed on exit."""
    trunk = getattr(reader.base_model, "model", reader.base_model)
    n = [0]

    def pre(_m: Any, _a: Any) -> None:
        if n[0] > 0 and n[0] % 4 == 0 and getattr(rt, "guard", None) is not None:
            rt.breathe(f"{tag}_pace{n[0]}")
        rt.checkpoint(f"{tag}_fwd{n[0]}")
        n[0] += 1

    h = trunk.register_forward_pre_hook(pre)
    try:
        yield n
    finally:
        h.remove()


@torch.no_grad()
def _greedy_generate(reader: GatedLatentReader, input_ids: torch.Tensor, memory: Any, *, max_new_tokens: int = 20,
                     eos_token_id: int | list[int], pad_token_id: int, rt: Any, tag: str = "gen") -> list[int]:
    """Greedy decode with a fresh DynamicCache; returns only the newly generated token ids."""
    from transformers import DynamicCache

    with watchdog_hook(reader, rt, tag):
        out = reader.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), memory=memory,
                              do_sample=False, temperature=None, top_p=None, top_k=None,
                              max_new_tokens=int(max_new_tokens), use_cache=True, past_key_values=DynamicCache(),
                              eos_token_id=eos_token_id, pad_token_id=pad_token_id)
    return out[0, input_ids.shape[1]:].tolist()


@torch.no_grad()
def compile_memory(reader: GatedLatentReader, prefix_ids: Sequence[int], pinned: Sequence[int] | None, rt: Any,
                   tag: str) -> LatentMemoryInput:
    """Query-blind compile of `prefix_ids` -> joint memory keeping `pinned` slots (all when None), prefix_len = full M."""
    rt.checkpoint(f"{tag}_compile")
    kv, M, sel = extract_attached_prerope_kv(reader, _as_ids(prefix_ids, _dev(reader)), keep_slots=None,
                                             pinned_positions=pinned, with_prefix_len=True)
    if int(M) != len(prefix_ids):
        raise AssertionError(f"{tag}: prefix_len {M} != compiled length {len(prefix_ids)}")
    return LatentMemoryInput(native_kv=kv, slot_positions=sel[0].detach().cpu(), prefix_len=int(M))


@torch.no_grad()
def _logits_tail(reader: GatedLatentReader, ids: Sequence[int], memory: Any, k: int) -> torch.Tensor:
    return reader(input_ids=_as_ids(ids, _dev(reader)), memory=memory, use_cache=False,
                  logits_to_keep=int(k)).logits[0].float()


def memory_to_cpu_bytes(mem: LatentMemoryInput) -> bytes:
    layers = sorted(int(l) for l in mem.native_kv)
    packed = torch.stack([torch.stack((mem.native_kv[l][0], mem.native_kv[l][1]), dim=0) for l in layers], dim=0)
    buf = io.BytesIO()
    torch.save({"layers": layers, "packed": packed.detach().cpu(),
                "slot_positions": mem.slot_positions.detach().cpu(), "prefix_len": int(mem.prefix_len)}, buf)
    return buf.getvalue()


def memory_from_bytes(blob: bytes, device: Any) -> LatentMemoryInput:
    d = torch.load(io.BytesIO(blob), weights_only=True)
    packed = d["packed"].to(device)
    nkv = {int(l): (packed[i, 0].contiguous(), packed[i, 1].contiguous()) for i, l in enumerate(d["layers"])}
    return LatentMemoryInput(native_kv=nkv, slot_positions=d["slot_positions"], prefix_len=int(d["prefix_len"]))


def _dtype_key(reader: GatedLatentReader) -> str:
    return "float32" if next(reader.base_model.parameters()).dtype == torch.float32 else "other"


def _gen_kwargs(cfg: dict[str, Any], rt: Any) -> dict[str, Any]:
    return {"max_new_tokens": cfg["max_new_tokens"], "eos_token_id": cfg["eos_token_id"],
            "pad_token_id": cfg["pad_token_id"], "rt": rt}


def check_tol(name: str, value: float | None) -> float | None:
    """None (dtype default) or a strictly finite tolerance > 0; inf / nan / <= 0 fail closed with ValueError."""
    if value is None:
        return None
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return v


def effective_tols(dtype_key: str, equiv_tol: float | None, preamble_tol: float | None) -> tuple[float, float]:
    """(parity max |logit diff| tol, preamble-KV relative tol): validated overrides, else the dtype defaults."""
    e, p = check_tol("equiv_tol", equiv_tol), check_tol("preamble_kv_tol", preamble_tol)
    return (LADDER_TOL[dtype_key] if e is None else e), (PREAMBLE_KV_TOL[dtype_key] if p is None else p)


def _stop_ids(cfg: dict[str, Any]) -> set[int]:
    stop = set(cfg["eos_token_id"] if isinstance(cfg["eos_token_id"], list) else [cfg["eos_token_id"]])
    stop.add(cfg["pad_token_id"])
    return {int(t) for t in stop}


def parity_tf_tokens(g_ref: Sequence[int], stop: set[int], steps: int = PARITY_TF_STEPS) -> tuple[list[int], int]:
    """-> (exactly `steps` teacher-forced tokens, n probe tokens appended). The greedy oracle tokens come first; when
    decoding ended (EOS) before `steps` tokens, fixed deterministic non-EOS/non-pad probe ids fill the rest."""
    toks = [int(t) for t in g_ref[:steps]]
    probes = [t for t in PARITY_PROBE_IDS if t not in stop][:steps - len(toks)]
    if len(toks) + len(probes) != steps:
        raise RuntimeError("not enough non-stop parity probe tokens")
    return toks + probes, len(probes)


@torch.no_grad()
def parity_item(reader: GatedLatentReader, r: dict[str, Any], cfg: dict[str, Any], rt: Any, tag: str
                ) -> dict[str, Any]:
    """oracle_text_plus_neighbor (memory=None, full ids) vs joint_all_prefix_kv (all prefix slots, suffix prompt).

    Teacher forcing always verifies PARITY_TF_STEPS steps (probe-padded after an early EOS); the diffs are reduced on
    device and NaN propagates (never dropped by a Python max), so a non-finite diff fails the gate."""
    dev, v = _dev(reader), r["variants"]["nb_h1"]
    mem_all = compile_memory(reader, v["prefix"], None, rt, f"{tag}_all")
    rt.breathe(f"{tag}_all")
    g_ref = _greedy_generate(reader, _as_ids(v["ids"], dev), None, **_gen_kwargs(cfg, rt), tag=f"{tag}_oracle")
    rt.breathe(f"{tag}_oracle")
    g_kv = _greedy_generate(reader, _as_ids(r["suf"], dev), mem_all, **_gen_kwargs(cfg, rt), tag=f"{tag}_jointkv")
    rt.breathe(f"{tag}_jointkv")
    tf, n_probe = parity_tf_tokens(g_ref, _stop_ids(cfg))
    k = len(tf)
    rt.checkpoint(f"{tag}_tf_ref")
    ref = _logits_tail(reader, v["ids"] + tf, None, k + 1)
    rt.breathe(f"{tag}_tf_ref")
    rt.checkpoint(f"{tag}_tf_kv")
    got = _logits_tail(reader, r["suf"] + tf, mem_all, k + 1)
    del mem_all
    d = (ref - got).abs()
    finite, first, tfmax = torch.stack([(torch.isfinite(ref).all() & torch.isfinite(got).all()).float(),
                                        d[0].max(), d.max()]).tolist()  # one device -> host sync
    n = max(len(g_ref), len(g_kv))
    match = 1.0 if n == 0 else sum(a == b for a, b in zip(g_ref, g_kv)) / n
    return {"first_token_max_abs_logit_diff": first, "teacher_forced_max_abs_logit_diff": tfmax,
            "teacher_forced_steps": k, "teacher_forced_probe_tokens": n_probe,
            "greedy_token_match_rate": float(match), "finite": bool(finite == 1.0 and math.isfinite(first)
                                                                    and math.isfinite(tfmax)),
            "oracle_tokens": g_ref, "joint_tokens": g_kv}


def _kv_list(mem: LatentMemoryInput) -> list[torch.Tensor]:
    return [t for _l, kv in sorted(mem.native_kv.items()) for t in kv]


def _check_variant_memory(mem: LatentMemoryInput, r: dict[str, Any], name: str,
                          ref_pre: list[torch.Tensor] | None,
                          expected_layers: Sequence[int] | None = None) -> dict[str, Any]:
    """Exact layer set / slot positions / per-layer K,V lengths / prefix_len / neighbor gap, plus batched on-device
    finiteness and (vs ref_pre) preamble max |diff|, max relative diff and bit identity: ONE sync per variant."""
    P, v = r["P"], r["variants"][name]
    expected = v["pinned"]
    positions = mem.slot_positions.tolist()  # already on CPU (compile_memory)
    n = len(expected)
    kvs = _kv_list(mem)
    layers_ok = (expected_layers is None
                 or tuple(sorted(int(l) for l in mem.native_kv)) == tuple(sorted(int(l) for l in expected_layers)))
    out: dict[str, Any] = {
        "slot_positions_exact": positions == expected,
        "kv_len_exact": bool(layers_ok and bool(kvs) and all(int(t.shape[2]) == n for t in kvs)),
        "prefix_len_exact": int(mem.prefix_len) == v["h1_end"],
        "neighbor_gap_ok": (not any(P <= p < v["h1_start"] for p in positions)
                            and v["h1_start"] - P == (0 if name == "h1_only" else
                                                      r["lengths"][{"nb_h1": "nb", "rand_h1": "rand",
                                                                    "cf_h1": "cf"}[name]])),
    }
    stats = [torch.stack([torch.isfinite(t).all() for t in kvs]).all().float()]
    if ref_pre is not None and (len(kvs) != len(ref_pre) or not out["kv_len_exact"]):
        out["kv_len_exact"] = False  # layer count / slot length drift: no comparable preamble slice
        out["kv_finite"] = bool(stats[0].item() == 1.0)
        out.update(max_abs_diff=math.nan, max_rel_diff=math.nan, bit_identical=False)
        return out
    if ref_pre is not None:
        diffs = torch.stack([(a[:, :, :P].float() - b.float()).abs().max() for a, b in zip(kvs, ref_pre)])
        refs = torch.stack([b.float().abs().max().clamp_min(1e-12) for b in ref_pre])
        same = torch.stack([(a[:, :, :P] == b).all() for a, b in zip(kvs, ref_pre)]).all().float()
        stats += [diffs.max(), (diffs / refs).max(), same]  # NaN propagates through torch max
    vals = torch.stack(stats).tolist()
    out["kv_finite"] = vals[0] == 1.0
    if ref_pre is not None:
        out.update(max_abs_diff=vals[1], max_rel_diff=vals[2], bit_identical=vals[3] == 1.0)
    return out


@torch.no_grad()
def preamble_and_roundtrip_check(reader: GatedLatentReader, r: dict[str, Any], cfg: dict[str, Any], rt: Any,
                                 tag: str, preamble_tol: float | None = None) -> dict[str, Any]:
    """Streamed: h1_only is compiled, validated, its preamble slice [0..P-1] kept as ref_pre, CPU save/reload checked,
    then freed; nb / rand / cf are then compiled ONE AT A TIME, validated against ref_pre and freed, pacing after each.
    Never holds more than one compiled variant memory (plus its reload copy) at once."""
    P, dev = r["P"], _dev(reader)
    want_layers = tuple(int(l) for l in reader.attach_layers)
    tol = float(preamble_tol) if preamble_tol is not None else PREAMBLE_KV_TOL[_dtype_key(reader)]
    variants: dict[str, dict[str, Any]] = {}
    h1v = r["variants"]["h1_only"]
    mem = compile_memory(reader, h1v["prefix"], h1v["pinned"], rt, f"{tag}_h1_only")
    variants["h1_only"] = _check_variant_memory(mem, r, "h1_only", None, want_layers)
    ref_pre = [t[:, :, :P].clone() for t in _kv_list(mem)]
    # CPU torch.save round trip on h1_only (free original GPU KV before loading reload copy; pace between decodes).
    blob = memory_to_cpu_bytes(mem)
    orig_meta = (mem.slot_positions.detach().cpu(), int(mem.prefix_len))
    g1 = _greedy_generate(reader, _as_ids(r["suf"], dev), mem, **_gen_kwargs(cfg, rt), tag=f"{tag}_rt0")
    del mem  # h1_only full GPU KV freed BEFORE loading reload copy
    rt.breathe("parity_reload_orig")
    mem2 = memory_from_bytes(blob, dev)
    kv_equal = (memory_to_cpu_bytes(mem2) == blob
                and torch.equal(mem2.slot_positions.detach().cpu(), orig_meta[0])
                and int(mem2.prefix_len) == orig_meta[1])
    g2 = _greedy_generate(reader, _as_ids(r["suf"], dev), mem2, **_gen_kwargs(cfg, rt), tag=f"{tag}_rt1")
    n_bytes = len(blob)
    del mem2, blob
    rt.breathe("parity_reload")
    rt.breathe("parity_pre_h1")
    for name in ("nb_h1", "rand_h1", "cf_h1"):
        v = r["variants"][name]
        mem = compile_memory(reader, v["prefix"], v["pinned"], rt, f"{tag}_{name}")
        variants[name] = _check_variant_memory(mem, r, name, ref_pre, want_layers)
        del mem
        rt.breathe(f"parity_pre_{name}")
    del ref_pre
    ctx = [variants[n] for n in ("nb_h1", "rand_h1", "cf_h1")]
    finite = all(c["kv_finite"] for c in variants.values())
    diffs_finite = all(math.isfinite(c["max_abs_diff"]) and math.isfinite(c["max_rel_diff"]) for c in ctx)
    mx = max(c["max_abs_diff"] for c in ctx) if diffs_finite else math.nan
    rel = max(c["max_rel_diff"] for c in ctx) if diffs_finite else math.nan
    return {"preamble_kv_bit_identical": all(c["bit_identical"] for c in ctx), "preamble_kv_max_abs_diff": mx,
            "preamble_kv_max_rel_diff": rel, "preamble_kv_rel_tol": tol,
            "preamble_kv_ok": bool(finite and diffs_finite and rel <= tol), "kv_finite": bool(finite),
            "pinned_budget_ok": all(c["slot_positions_exact"] and c["kv_len_exact"] and c["prefix_len_exact"]
                                    for c in variants.values()),
            "zero_neighbor_slots_retained": all(c["neighbor_gap_ok"] for c in variants.values()),
            "variants": variants, "roundtrip_variant": "h1_only",
            "roundtrip_kv_bit_identical": kv_equal, "roundtrip_same_generation": g1 == g2,
            "roundtrip_bytes": n_bytes}


def run_parity(reader: GatedLatentReader, ptok: PromptTokenizer, recs: Sequence[dict[str, Any]], cfg: dict[str, Any],
               rt: Any, equiv_tol: float | None = None, preamble_tol: float | None = None) -> dict[str, Any]:
    """Parity on the first N_PARITY panel items + preamble/round-trip checks on the first; one item alive at a time."""
    tol, ptol = effective_tols(_dtype_key(reader), equiv_tol, preamble_tol)
    items = []
    checks = None
    for i, rec in enumerate(recs[:N_PARITY]):
        rt.check_ram()
        with rt.burst():
            r = render_arms(rec, ptok)
            items.append({"id": rec["id"], **parity_item(reader, r, cfg, rt, f"parity{i}")})
            rt.breathe(f"parity{i}")
            if i == 0:
                checks = preamble_and_roundtrip_check(reader, r, cfg, rt, "preamble", ptol)
                rt.breathe("preamble")
    ok_items = all(it["finite"] and math.isfinite(it["first_token_max_abs_logit_diff"])
                   and math.isfinite(it["teacher_forced_max_abs_logit_diff"])
                   and it["first_token_max_abs_logit_diff"] <= tol and it["teacher_forced_max_abs_logit_diff"] <= tol
                   and it["teacher_forced_steps"] == PARITY_TF_STEPS and it["greedy_token_match_rate"] == 1.0
                   for it in items)
    ok_checks = checks is not None and all(checks[k] for k in ("preamble_kv_ok", "kv_finite", "pinned_budget_ok",
                                                               "zero_neighbor_slots_retained",
                                                               "roundtrip_kv_bit_identical",
                                                               "roundtrip_same_generation"))
    return {"tol_max_abs_logit_diff": tol, "preamble_kv_rel_tol": ptol, "items": items, "checks": checks,
            "passed": bool(items) and ok_items and ok_checks,
            "rule": f"per item: finite, first-token and {PARITY_TF_STEPS}-step teacher-forced (probe-padded after an "
                    "early EOS) max |logit diff| <= tol, greedy match == 1.0; every variant: exact slot positions, "
                    "K/V lengths, prefix_len and neighbor gap, all K/V finite; preamble KV max |diff| / max |ref| <= "
                    "preamble tol; CPU round trip identical"}


# --------------------------------------------------------------------------- scoring


def normalize_answer(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds: Sequence[str]) -> float:
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in golds))


def token_f1(pred: str, golds: Sequence[str]) -> float:
    def f1(a: str, b: str) -> float:
        pa, pb = normalize_answer(a).split(), normalize_answer(b).split()
        if not pa or not pb:
            return float(pa == pb)
        common = sum((collections.Counter(pa) & collections.Counter(pb)).values())
        if common == 0:
            return 0.0
        prec, rec = common / len(pa), common / len(pb)
        return 2 * prec * rec / (prec + rec)
    return max((f1(pred, g) for g in golds), default=0.0)


def score_arm_pred(arm: str, pred: str, rec: dict[str, Any]) -> dict[str, Any]:
    if arm in CF_ARMS:
        return {"em": exact_match(pred, [rec["cf_target"]]), "f1": token_f1(pred, [rec["cf_target"]]),
                "reverted_to_gold": exact_match(pred, rec["answers"]), "f1_gold": token_f1(pred, rec["answers"])}
    return {"em": exact_match(pred, rec["answers"]), "f1": token_f1(pred, rec["answers"])}


def cluster_bootstrap(values: Sequence[float], clusters: Sequence[str], *, n_boot: int = N_BOOT,
                      seed: int = BOOT_SEED) -> dict[str, Any]:
    """Mean of `values` with a cluster bootstrap 95% CI (resample clusters with replacement; ratio of totals).

    Paired differences pass per-item (a - b) values; the same seed gives every comparison identical cluster draws.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return {"point": None, "ci_low": None, "ci_high": None, "n": 0, "n_clusters": 0}
    keys = sorted(set(clusters))
    idx = {k: i for i, k in enumerate(keys)}
    c = np.asarray([idx[k] for k in clusters])
    sums, cnts = np.bincount(c, weights=x, minlength=len(keys)), np.bincount(c, minlength=len(keys)).astype(np.float64)
    draw = np.random.default_rng(seed).integers(0, len(keys), size=(int(n_boot), len(keys)))
    stats = sums[draw].sum(1) / cnts[draw].sum(1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"point": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(x.size),
            "n_clusters": len(keys)}


def cluster_key(title: str) -> str:
    return title.strip().lower()


def summarize(rows: Sequence[dict[str, Any]], *, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, Any]:
    """Arm EM/F1 (+ cluster CIs), paired comparisons, CF-follow conditionals. Rows in panel order."""
    cl = [cluster_key(r["h1_title"]) for r in rows]
    em = {a: [r["arms"][a]["em"] for r in rows] for a in ARMS}
    out: dict[str, Any] = {"n": len(rows), "n_clusters": len(set(cl)), "arms": {}, "comparisons": {}}
    for a in ARMS:
        b = cluster_bootstrap(em[a], cl, n_boot=n_boot, seed=seed)
        out["arms"][a] = {"em": b["point"], "em_ci": [b["ci_low"], b["ci_high"]],
                          "f1": float(np.mean([r["arms"][a]["f1"] for r in rows])) if rows else None}
        if a in CF_ARMS:
            out["arms"][a]["reverted_to_gold"] = (float(np.mean([r["arms"][a]["reverted_to_gold"] for r in rows]))
                                                  if rows else None)
    diag = [r for r in rows if DIAG_ARM in r["arms"]]
    if diag:
        out["arms"][DIAG_ARM] = {"em": float(np.mean([r["arms"][DIAG_ARM]["em"] for r in diag])),
                                 "f1": float(np.mean([r["arms"][DIAG_ARM]["f1"] for r in diag])),
                                 "n": len(diag), "diagnostic_only": True}
    for a, b in COMPARISONS:
        out["comparisons"][f"{a}-{b}"] = cluster_bootstrap([x - y for x, y in zip(em[a], em[b])], cl,
                                                           n_boot=n_boot, seed=seed)
    A = [i for i, r in enumerate(rows) if r["arms"]["kv_neighbor_ctx"]["em"] == 1.0]
    O = {i for i, r in enumerate(rows) if r["arms"]["oracle_text_cf_edit"]["em"] == 1.0}
    AO = [i for i in A if i in O]
    follow = lambda ids: (float(np.mean([rows[i]["arms"]["kv_neighbor_cf_edit"]["em"] for i in ids])) if ids else None)
    out["cf"] = {"A": len(A), "A_and_O": len(AO), "p_cf_follow_given_A": follow(A),
                 "p_cf_follow_given_A_and_O": follow(AO),
                 "cf_em": float(np.mean(em["kv_neighbor_cf_edit"])) if rows else None,
                 "kv_cf_reverted_to_gold": out["arms"]["kv_neighbor_cf_edit"].get("reverted_to_gold")}
    return out


def decide_verdict(summary: dict[str, Any]) -> dict[str, Any]:
    """Mutually exclusive verdict, first match wins: INVALID_ORACLE -> ADVANCE -> KILL_KV_PIVOT_TO_TRAINED ->
    ROUTING_ONLY -> INCONCLUSIVE. `summary` = summarize(...) plus summary["validity"]["parity_passed"]."""
    arms, c, cf = summary["arms"], summary["comparisons"], summary["cf"]
    parity = bool(summary.get("validity", {}).get("parity_passed", False))
    cf_oracle, oracle = arms["oracle_text_cf_edit"]["em"], arms["oracle_text_plus_neighbor"]["em"]
    d = lambda a, b: c[f"{a}-{b}"]
    ctx_text, ctx_alone = d("kv_neighbor_ctx", "text_only"), d("kv_neighbor_ctx", "kv_alone")
    ctx_rand, ctx_nbtext = d("kv_neighbor_ctx", "kv_random_ctx"), d("kv_neighbor_ctx", "neighbor_text_equal_budget")
    hits = {
        "invalid_cf_oracle_lt_0.80": cf_oracle is None or cf_oracle < 0.80,
        "invalid_oracle_lt_0.50": oracle is None or oracle < 0.50,
        "invalid_parity_failed": not parity,
        "ctx_minus_text_point_ge_0.10_and_ci_low_gt_0": ctx_text["point"] >= 0.10 and ctx_text["ci_low"] > 0,
        "ctx_minus_alone_ci_low_gt_0": ctx_alone["ci_low"] > 0,
        "ctx_minus_random_ci_low_gt_0": ctx_rand["ci_low"] > 0,
        "ctx_minus_nbtext_ci_low_gt_-0.03": ctx_nbtext["ci_low"] > -0.03,
        "A_ge_30": cf["A"] >= 30,
        "p_cf_follow_given_A_ge_0.60": cf["p_cf_follow_given_A"] is not None and cf["p_cf_follow_given_A"] >= 0.60,
        "ctx_minus_alone_ci_high_le_0.03": ctx_alone["ci_high"] <= 0.03,
        "ctx_minus_alone_point_le_0.03_and_ci_low_le_0": ctx_alone["point"] <= 0.03 and ctx_alone["ci_low"] <= 0,
        "ctx_minus_nbtext_ci_high_lt_-0.03": ctx_nbtext["ci_high"] < -0.03,
    }
    if hits["invalid_cf_oracle_lt_0.80"] or hits["invalid_oracle_lt_0.50"] or hits["invalid_parity_failed"]:
        v = "INVALID_ORACLE"
    elif all(hits[k] for k in ("ctx_minus_text_point_ge_0.10_and_ci_low_gt_0", "ctx_minus_alone_ci_low_gt_0",
                               "ctx_minus_random_ci_low_gt_0", "ctx_minus_nbtext_ci_low_gt_-0.03", "A_ge_30",
                               "p_cf_follow_given_A_ge_0.60")):
        v = "ADVANCE"
    elif hits["ctx_minus_alone_ci_high_le_0.03"]:
        v = "KILL_KV_PIVOT_TO_TRAINED"
    elif hits["ctx_minus_alone_ci_low_gt_0"] and hits["ctx_minus_nbtext_ci_high_lt_-0.03"]:
        v = "ROUTING_ONLY"
    else:
        v = "INCONCLUSIVE"
    return {"verdict": v, "rule_hits": hits,
            "precedence": "INVALID_ORACLE > ADVANCE > KILL_KV_PIVOT_TO_TRAINED > ROUTING_ONLY > INCONCLUSIVE"}


# --------------------------------------------------------------------------- per-question run


@torch.no_grad()
def run_question(reader: GatedLatentReader, ptok: PromptTokenizer, rec: dict[str, Any], cfg: dict[str, Any], rt: Any,
                 *, diagnostic: bool = False) -> dict[str, Any]:
    """All 8 arms (+ the calib-only diagnostic) for one question; every memory is dropped before the next arm."""
    r = render_arms(rec, ptok)
    dev, V, qid = _dev(reader), r["variants"], rec["id"]
    gen = lambda ids, mem, arm: _greedy_generate(reader, _as_ids(ids, dev), mem, **_gen_kwargs(cfg, rt),
                                                 tag=f"{qid}_{arm}")
    plan: list[tuple[str, Callable[[], list[int]]]] = [
        ("text_only", lambda: gen(V["h1_only"]["ids"], None, "text_only")),
        ("kv_alone", lambda: gen(r["suf"], compile_memory(reader, V["h1_only"]["prefix"], None, rt,
                                                          f"{qid}_kv_alone"), "kv_alone")),
        ("kv_neighbor_ctx", lambda: gen(r["suf"], compile_memory(reader, V["nb_h1"]["prefix"], V["nb_h1"]["pinned"],
                                                                 rt, f"{qid}_kv_nb"), "kv_neighbor_ctx")),
        ("kv_random_ctx", lambda: gen(r["suf"], compile_memory(reader, V["rand_h1"]["prefix"],
                                                               V["rand_h1"]["pinned"], rt, f"{qid}_kv_rand"),
                                      "kv_random_ctx")),
        ("neighbor_text_equal_budget", lambda: gen(r["pre"] + r["nb_trunc"] + r["suf"], None, "nb_text_eq")),
        ("oracle_text_plus_neighbor", lambda: gen(V["nb_h1"]["ids"], None, "oracle")),
        ("oracle_text_cf_edit", lambda: gen(V["cf_h1"]["ids"], None, "oracle_cf")),
        ("kv_neighbor_cf_edit", lambda: gen(r["suf"], compile_memory(reader, V["cf_h1"]["prefix"],
                                                                     V["cf_h1"]["pinned"], rt, f"{qid}_kv_cf"),
                                            "kv_cf")),
    ]
    if diagnostic:
        plan.append((DIAG_ARM, lambda: gen(r["pre"] + r["seg"]["nb"] + r["suf"], None, "nb_full_alone")))
    stop = _stop_ids(cfg)
    arms: dict[str, Any] = {}
    for name, fn in plan:
        toks = fn()  # the compiled memory lives only inside this call
        body = [t for t in toks if t not in stop]
        pred = ptok.decode(body).strip()
        arms[name] = {"pred": pred, "n_new_tokens": len(toks), **score_arm_pred(name, pred, rec)}
        rt.breathe(f"{qid}_{name}")
    return {"type": "row", "id": qid, "h1_title": rec["h1_title"], "answers": rec["answers"],
            "cf_target": rec["cf_target"], "answer_type": rec["answer_type"], "lengths": r["lengths"],
            "retok_exact": r["retok_exact"], "memory_slots_attended": r["P"] + r["lengths"]["h1"], "arms": arms}


# --------------------------------------------------------------------------- fingerprinted resumable JSONL


def script_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


MODEL_IDENTITY_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json")


def model_identity(model_dir: str | Path) -> dict[str, str]:
    """{file: sha256} for the model / tokenizer identity files present in `model_dir` (empty for synthetic donors)."""
    d = Path(model_dir)
    return {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in MODEL_IDENTITY_FILES if (d / f).is_file()}


def run_fingerprint(*, model_dir: str | Path, split: str, panel_sha: str, max_new_tokens: int, device: str,
                    dtype: Any, equiv_tol: float, preamble_kv_tol: float) -> dict[str, Any]:
    """Everything a resumed JSONL must share with this invocation; any change (tolerances included) fails closed."""
    return {"script_sha256": script_sha256(), "model_dir": str(model_dir), "model_identity": model_identity(model_dir),
            "split": split, "panel_sha256": panel_sha, "max_new_tokens": int(max_new_tokens), "device": device,
            "dtype": str(dtype), "equiv_tol": float(equiv_tol), "preamble_kv_tol": float(preamble_kv_tol)}


def check_max_new_tokens(n: int) -> int:
    if not 1 <= int(n) <= MAX_NEW_TOKENS_CAP:
        raise ValueError(f"max_new_tokens must be in [1, {MAX_NEW_TOKENS_CAP}], got {n}")
    return int(n)


def max_panel_prompt_tokens(recs: Sequence[dict[str, Any]], ptok: PromptTokenizer,
                            limit: int = MAX_PROMPT_TOKENS) -> int:
    """Longest arm / parity prompt (incl. the teacher-forced tail) over `recs`; ValueError above `limit`."""
    m = 0
    for rec in recs:
        r = render_arms(rec, ptok)
        m = max(m, max(len(v["ids"]) for v in r["variants"].values()) + PARITY_TF_STEPS,
                len(r["pre"]) + len(r["seg"]["nb"]) + len(r["suf"]))
    if m > int(limit):
        raise ValueError(f"max panel prompt {m} tokens > {limit} (workload bound; fail-closed)")
    return m


def est_cpu_load_gb(model_dir: str | Path, device: str, dtype: torch.dtype) -> float:
    """Host RAM (GiB) a from_pretrained load needs: weight-file bytes (x2 when upcasting a 16-bit checkpoint to FP32),
    else HOST_LOAD_FALLBACK_GB on CUDA (x2 for the CPU FP32 path)."""
    d = Path(model_dir)
    files = [p for p in (sorted(d.glob("*.safetensors")) + sorted(d.glob("*.bin"))) if p.is_file()] if d.is_dir() else []
    up = 1.0
    if dtype == torch.float32:
        try:
            src = json.loads((d / "config.json").read_text(encoding="utf-8"))
            src_dt = str(src.get("torch_dtype") or src.get("dtype") or "bfloat16")
        except (OSError, ValueError):
            src_dt = "bfloat16"
        up = 2.0 if src_dt in ("bfloat16", "float16") else 1.0
    if files:
        return up * sum(p.stat().st_size for p in files) / 2 ** 30
    return HOST_LOAD_FALLBACK_GB * (1.0 if device == "cuda" else 2.0)


def check_load_headroom(model_dir: str | Path, device: str, dtype: torch.dtype,
                        max_used_gb: float = HOST_RAM_MAX_USED_GB) -> tuple[float, float]:
    """Fail closed unless projected use stays below the ceiling and projected free RAM keeps its safety floor."""
    used, avail = _host_ram_gb()
    if used >= HOST_RAM_MAX_USED_GB or avail < HOST_RAM_MIN_AVAIL_GB:
        raise RuntimeError(f"host RAM {used:.1f} GiB used / {avail:.1f} GiB available exceeds the safety limit "
                           f"(< {HOST_RAM_MAX_USED_GB:.0f} GiB used, >= {HOST_RAM_MIN_AVAIL_GB:.0f} GiB available)")
    est = est_cpu_load_gb(model_dir, device, dtype)
    if not used + est < float(max_used_gb) or avail - est < HOST_RAM_MIN_AVAIL_GB:
        raise RuntimeError(f"host RAM {used:.1f} GiB used + {est:.1f} GiB model load violates admission "
                           f"(projected used < {max_used_gb:.0f} GiB and available >= "
                           f"{HOST_RAM_MIN_AVAIL_GB:.0f} GiB; fail-closed before from_pretrained)")
    return used, est


def admit_vram_gb(n_params: int, model_cfg: Any, max_prompt_tokens: int, max_new_tokens: int,
                  dtype_bytes: int = 2) -> float:
    """Explicit free-VRAM admission (GiB): weights + 3 KV copies (compiled memory, decode cache, reload copy) over the
    longest prompt + decode, + one layer's MLP/attention workspace and logits, + 1.5 GiB context/allocator slack;
    never below the gpu_session class floor (>= 10 GiB for 4B-class)."""
    L = int(model_cfg.num_hidden_layers)
    hkv = int(getattr(model_cfg, "num_key_value_heads", None) or model_cfg.num_attention_heads)
    hd = int(getattr(model_cfg, "head_dim", None) or model_cfg.hidden_size // model_cfg.num_attention_heads)
    T = int(max_prompt_tokens) + int(max_new_tokens)
    weights = n_params * dtype_bytes
    kv = 3 * 2 * L * hkv * hd * dtype_bytes * T
    work = T * (3 * int(model_cfg.intermediate_size) + 4 * int(model_cfg.hidden_size)) * 4 \
        + (PARITY_TF_STEPS + 1) * int(model_cfg.vocab_size) * 4 * 2
    need = (weights + kv + work) / 2 ** 30 + 1.5
    return max(need, min_free_vram_gb(max(int(n_params), ADMIT_4B_CLASS_PARAMS)))


def load_resume(path: Path, fingerprint: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """-> ([parity headers, one per invocation], {id: row}). Drops a torn (unparseable, newline-less) trailing line in place; any other bad line or
    a mismatched run_fingerprint fails closed. Duplicate ids keep the first row."""
    if not path.exists():
        return [], {}
    data = path.read_bytes()
    lines = data.split(b"\n")
    tail = lines.pop()  # b"" when the file ends with a newline
    if tail.strip():
        try:
            json.loads(tail)
            with open(path, "ab") as fh:  # complete record missing only its newline
                fh.write(b"\n")
            lines.append(tail)
        except json.JSONDecodeError:
            with open(path, "r+b") as fh:
                fh.truncate(len(data) - len(tail))
                fh.flush()
                os.fsync(fh.fileno())
    headers, rows = [], {}
    for i, raw in enumerate(lines):
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"{path}: corrupt JSONL line {i + 1} (not the trailing line; fail-closed)") from exc
        if rec.get("run_fingerprint") != fingerprint:
            raise RuntimeError(f"{path}: line {i + 1} run_fingerprint mismatch (fail-closed): "
                               f"{rec.get('run_fingerprint')} != {fingerprint}")
        if rec.get("type") == "header":
            headers.append(rec)
        elif rec.get("type") == "row":
            rows.setdefault(rec["id"], rec)
    return headers, rows


def append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def run_split(reader: GatedLatentReader, ptok: PromptTokenizer, recs: Sequence[dict[str, Any]], *, split: str,
              cfg: dict[str, Any], rt: Any, jsonl: Path, fingerprint: dict[str, Any], resume: bool,
              limit: int | None = None, equiv_tol: float | None = None, preamble_tol: float | None = None,
              n_boot: int = N_BOOT) -> dict[str, Any]:
    """Parity on EVERY invocation (resume included; appended as a header record), halting before any scoring when it
    fails; then every remaining question streamed to `jsonl`. Validity needs every recorded parity header to pass."""
    if not resume and jsonl.exists() and jsonl.stat().st_size > 0:
        raise RuntimeError(f"{jsonl} exists; pass --resume or remove it")
    tols = effective_tols(_dtype_key(reader), equiv_tol, preamble_tol)
    if "equiv_tol" in fingerprint and (fingerprint["equiv_tol"], fingerprint["preamble_kv_tol"]) != tols:
        raise ValueError(f"run_fingerprint tolerances {fingerprint['equiv_tol'], fingerprint['preamble_kv_tol']} "
                         f"!= effective parity tolerances {tols}")
    jsonl.parent.mkdir(parents=True, exist_ok=True)
    headers, done = load_resume(jsonl, fingerprint) if resume else ([], {})
    items = list(recs[:limit] if limit is not None else recs)
    parity = run_parity(reader, ptok, recs, cfg, rt, equiv_tol, preamble_tol)
    append_jsonl(jsonl, {"type": "header", "run_fingerprint": fingerprint, "parity": parity})
    base = {"split": split, "run_fingerprint": fingerprint, "parity": parity,
            "prior_parity_passed": [bool(h["parity"]["passed"]) for h in headers], "jsonl": str(jsonl)}
    if not parity["passed"]:
        return {**base, "n_items": len([r for r in items if r["id"] in done]), "n_new_this_run": 0, "summary": None,
                "verdict": {"verdict": "INVALID_ORACLE", "final": False,
                            "reason": "parity gate failed; scoring halted before any question was run"},
                "retok_exact_rate": None}
    n_new = 0
    for rec in items:
        if rec["id"] in done:
            continue
        rt.check_ram()
        with rt.burst():
            row = run_question(reader, ptok, rec, cfg, rt, diagnostic=split == "calib10")
            rt.breathe(f"{rec['id']}_end")
        row["run_fingerprint"] = fingerprint
        append_jsonl(jsonl, row)
        done[rec["id"]] = row
        n_new += 1
    rows = [done[r["id"]] for r in items]
    summary = summarize(rows, n_boot=n_boot)
    summary["validity"] = {"parity_passed": bool(parity["passed"]) and all(base["prior_parity_passed"])}
    verdict = decide_verdict(summary)
    verdict["final"] = bool(split == "eval120" and len(rows) == N_EVAL)
    if not verdict["final"]:
        verdict["note"] = "non-final: only the full eval120 panel issues a verdict of record"
    return {**base, "n_items": len(rows), "n_new_this_run": n_new, "summary": summary, "verdict": verdict,
            "retok_exact_rate": float(np.mean([all(r["retok_exact"].values()) for r in rows])) if rows else None}


# --------------------------------------------------------------------------- smoke (tiny synthetic, CPU)


class SmokeTokenizer:
    """Deterministic hashed word tokenizer with decode (id -> first piece seen) and no chat template."""

    eos_token_id, pad_token_id = 2, 0
    chat_template = None

    def __init__(self, vocab_size: int = 4096) -> None:
        self.vocab_size = int(vocab_size)
        self._piece: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out = []
        for t in re.findall(r" ?[A-Za-z0-9]+|[^\sA-Za-z0-9]|\n", text):
            i = 3 + int.from_bytes(hashlib.md5(t.encode()).digest()[:4], "little") % (self.vocab_size - 3)
            self._piece.setdefault(i, t)
            out.append(i)
        return out

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._piece.get(int(i), "") for i in ids)


def _syll(i: int, n: int = 3) -> str:
    cons, vow = "bdfgklmnprstvz", "aeiou"
    s = ""
    for _ in range(n):
        s += cons[i % len(cons)] + vow[(i // len(cons)) % len(vow)]
        i //= len(cons) * len(vow)
    return s


def synthetic_row(i: int, kind: str = "ok") -> dict[str, Any]:
    """MuSiQue-format 2-hop row. kind: ok | year | same_title | leak_h1 | leak_question | three_hop."""
    topic, bridge = f"Zen{_syll(i)}", f"Bro{_syll(i + 7919)}"
    ans = f"Quor{_syll(i + 104729)} Pexit" if kind != "year" else str(1801 + i % 40)
    q = (f"When was the company that makes {topic} widgets founded?" if kind == "year"
         else f"Who founded the company that makes {topic} widgets?")
    if kind == "leak_question":
        q = f"Did {ans} found the company that makes {topic} widgets, the {topic} widgets maker?"
    h1_text = f"{topic} widgets are lightweight tools manufactured by {bridge} Industries in a coastal town."
    if kind == "leak_h1":
        h1_text += f" Ask {ans} about them."
    h2_title = f"{topic} widgets" if kind == "same_title" else f"{bridge} Industries"
    h2_text = (f"{bridge} Industries was founded in {ans} by a group of engineers." if kind == "year"
               else f"{bridge} Industries was founded by {ans} in a small workshop near the harbor.")
    fill = ["Tomatoes and peppers grow best in warm soil with steady water and patient care.",
            "The river valley hosts migrating cranes each autumn before the frost arrives.",
            "Granite cliffs along the northern coast attract climbers during dry summer weeks.",
            "Bakers in the old quarter rise before dawn to prepare rye loaves and sweet rolls for the market.",
            "Orchestras rehearse symphonies in the concert hall every Thursday evening.",
            "Lighthouse keepers once logged storms by hand in thick leather journals."]
    docs = [{"title": f"Note {_syll(i * 13 + k)}", "paragraph_text": t} for k, t in enumerate(fill)]
    pos1, pos2 = i % 8, (i % 8 + 3) % 8
    paras: list[dict[str, Any]] = [None] * 8  # type: ignore[list-item]
    paras[pos1] = {"title": f"{topic} widgets", "paragraph_text": h1_text, "is_supporting": True}
    paras[pos2] = {"title": h2_title, "paragraph_text": h2_text, "is_supporting": True}
    it = iter(docs)
    for k in range(8):
        if paras[k] is None:
            paras[k] = {**next(it), "is_supporting": False}
        paras[k]["idx"] = k
    dec = [{"id": 1, "question": f"{topic} widgets >> manufacturer", "answer": f"{bridge} Industries",
            "paragraph_support_idx": pos1},
           {"id": 2, "question": "#1 >> founded by", "answer": ans, "paragraph_support_idx": pos2}]
    if kind == "three_hop":
        dec.append({"id": 3, "question": "#2 >> born", "answer": "x", "paragraph_support_idx": pos2})
    return {"id": f"syn__{kind}_{i}", "paragraphs": paras, "question": q, "question_decomposition": dec,
            "answer": ans, "answer_aliases": [], "answerable": True}


def synthetic_rows(n_ok: int) -> list[dict[str, Any]]:
    """n_ok qualifying rows (every 4th a year answer) interleaved with one of each non-qualifying kind."""
    rows = []
    bad = ["same_title", "leak_h1", "leak_question", "three_hop"]
    for i in range(n_ok):
        rows.append(synthetic_row(i, "year" if i % 4 == 3 else "ok"))
        if i < len(bad):
            rows.append(synthetic_row(1000 + i, bad[i]))
    return rows


def tiny_donor(num_layers: int = 3, vocab: int = 4096, max_pos: int = 1024):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(hidden_size=64, intermediate_size=128, num_hidden_layers=num_layers, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=16, vocab_size=vocab, max_position_embeddings=max_pos,
                      pad_token_id=0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False)
    cfg._attn_implementation = "sdpa"
    return Qwen3ForCausalLM(cfg).eval()


def joint_reader(base: torch.nn.Module) -> GatedLatentReader:
    L = int(base.config.num_hidden_layers)
    return GatedLatentReader(base, d_atlas=D_ATLAS, attach_layers=tuple(range(L)), attachment_mode="joint",
                             memory_rope_mode="negative", fixed_joint_bias=0.0).eval()


def run_smoke_tiny(out_dir: Path | None = None, *, max_new_tokens: int = 4) -> dict[str, Any]:
    """Synthetic panel + tiny FP32 donor on CPU: both splits end to end, then an idempotent --resume pass."""
    t0 = time.perf_counter()
    ptok = PromptTokenizer(SmokeTokenizer())
    panel = build_panel(synthetic_rows(8), ptok.encode, n_eval=4, n_calib=2)
    reader = joint_reader(tiny_donor())
    cfg = {"max_new_tokens": max_new_tokens, "eos_token_id": [2], "pad_token_id": 0}
    rt = _Runtime("cpu")
    res: dict[str, Any] = {"n_qualifying_synthetic": panel["n_qualifying"], "exclusions": panel["exclusions"],
                           "panel_sha256": panel["panel_sha256"], "splits": {}}
    with contextlib.ExitStack() as stack:
        stack.callback(reader.remove_hooks)
        d = Path(stack.enter_context(tempfile.TemporaryDirectory())) if out_dir is None else Path(out_dir)
        for split in ("calib10", "eval120"):
            eq, pt = effective_tols("float32", None, None)
            fp = run_fingerprint(model_dir="tiny-synthetic", split=split, panel_sha=panel["panel_sha256"],
                                 max_new_tokens=max_new_tokens, device="cpu", dtype=torch.float32, equiv_tol=eq,
                                 preamble_kv_tol=pt)
            kw = dict(split=split, cfg=cfg, rt=rt, jsonl=d / f"smoke_{split}.jsonl", fingerprint=fp, n_boot=500)
            first = run_split(reader, ptok, panel["splits"][split], resume=False, **kw)
            again = run_split(reader, ptok, panel["splits"][split], resume=True, **kw)
            res["splits"][split] = {"n_items": first["n_items"], "parity_passed": first["parity"]["passed"],
                                    "parity": {k: first["parity"][k] for k in ("tol_max_abs_logit_diff", "checks")},
                                    "verdict": first["verdict"]["verdict"], "final": first["verdict"]["final"],
                                    "resume_new_rows": again["n_new_this_run"],
                                    "resume_identical": again["summary"] == first["summary"],
                                    "arms_em": {a: v["em"] for a, v in first["summary"]["arms"].items()}}
    path = discover_musique()
    res["real_musique_qualifying"] = None
    if path is not None:
        rows = load_musique(path)
        res["real_musique_qualifying"] = sum(qualify(r)[0] is not None for r in rows)
    res["telemetry"] = _telemetry(rt)
    res["seconds"] = time.perf_counter() - t0
    return res


# --------------------------------------------------------------------------- CLI


def _telemetry(rt: _Runtime) -> dict[str, Any]:
    t = rt.telemetry()
    t["guard_summary"] = t.pop("guard", None)
    return t


def main(argv: Sequence[str] | None = None) -> int:
    """-> 0 on a completed run, 2 when the parity gate failed (receipt still written), 1 on a failed smoke."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=("calib10", "eval120"), default="calib10")
    ap.add_argument("--model-dir", type=Path, default=None, help="local Qwen3 snapshot (default: cached Qwen3-4B)")
    ap.add_argument("--musique-jsonl", type=Path, default=None, help="musique_ans_v1.0_dev.jsonl (default: discovered)")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--max-new-tokens", type=int, default=20, help=f"1..{MAX_NEW_TOKENS_CAP}")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N panel items (non-final verdict)")
    ap.add_argument("--equiv-tol", "--parity-tol", dest="equiv_tol", type=float, default=None,
                    help="parity max |logit diff|, finite > 0 (default LADDER_TOL)")
    ap.add_argument("--preamble-kv-tol", type=float, default=None,
                    help="preamble-KV max relative diff, finite > 0 (default PREAMBLE_KV_TOL by dtype)")
    ap.add_argument("--out", type=Path, default=None, help="receipt JSON (rows stream to <out>.jsonl)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke-tiny", action="store_true", help="tiny synthetic CPU end-to-end check, no model loads")
    args = ap.parse_args(argv)
    check_tol("equiv_tol", args.equiv_tol)  # fail closed on inf / nan / <= 0 before anything runs
    check_tol("preamble_kv_tol", args.preamble_kv_tol)
    check_max_new_tokens(args.max_new_tokens)

    if args.smoke_tiny:
        res = run_smoke_tiny()
        print(json.dumps({k: v for k, v in res.items() if k != "telemetry"}, indent=2))
        bad = [s for s, v in res["splits"].items() if not v["parity_passed"] or v["resume_new_rows"]
               or not v["resume_identical"]]
        return 1 if bad else 0

    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be >= 1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = args.model_dir or _discover("Qwen--Qwen3-4B")
    mpath = args.musique_jsonl or discover_musique()
    if model_dir is None or mpath is None:
        raise SystemExit("--model-dir and --musique-jsonl are required (no cached default found)")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is unavailable")
    out = args.out or ROOT / f"data_local/neighbor_ctx_kv_{args.split}.json"
    jsonl = Path(str(out) + ".jsonl")  # literal <out>.jsonl: never collides with the receipt
    if not args.resume and jsonl.exists() and jsonl.stat().st_size > 0:
        raise SystemExit(f"{jsonl} exists; pass --resume or remove it")
    ptok = PromptTokenizer(AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True))
    panel = build_panel(load_musique(mpath), ptok.encode)
    recs = panel["splits"][args.split]
    max_prompt = max_panel_prompt_tokens(recs, ptok)  # ValueError above MAX_PROMPT_TOKENS
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    equiv_tol, preamble_tol = effective_tols("float32" if dtype == torch.float32 else "other", args.equiv_tol,
                                             args.preamble_kv_tol)
    fp = run_fingerprint(model_dir=model_dir, split=args.split, panel_sha=panel["panel_sha256"],
                         max_new_tokens=args.max_new_tokens, device=args.device, dtype=dtype, equiv_tol=equiv_tol,
                         preamble_kv_tol=preamble_tol)
    session = (gpu_session(f"neighbor-ctx KV bench ({Path(model_dir).parent.parent.name}, {args.split})")
               if args.device == "cuda" else contextlib.nullcontext(None))
    with session as admit:
        def _donor_work() -> dict[str, Any]:
            base = reader = None
            try:
                ram0, est_load = check_load_headroom(model_dir, args.device, dtype)  # fail closed before the load
                base = AutoModelForCausalLM.from_pretrained(str(model_dir), dtype=dtype, attn_implementation="sdpa",
                                                            local_files_only=True).eval()
                n_params = sum(p.numel() for p in base.parameters())
                vram_need = (admit_vram_gb(n_params, base.config, max_prompt, args.max_new_tokens)
                             if args.device == "cuda" else None)
                rt = _Runtime(args.device, None if admit is None else admit(max(n_params, ADMIT_4B_CLASS_PARAMS)))
                rt.peak_host_ram_used_gb = ram0
                rt.check_ram()
                if args.device == "cuda":
                    free_gb = torch.cuda.mem_get_info()[0] / 2 ** 30
                    if free_gb < vram_need:
                        raise RuntimeError(f"free VRAM {free_gb:.2f} GiB < {vram_need:.2f} GiB workload admission "
                                           f"(n_params={n_params}, prompt<={max_prompt}, new<={args.max_new_tokens})")
                    torch.cuda.reset_peak_memory_stats()
                    with rt.burst():
                        base = base.to("cuda")
                    from torch.nn.attention import SDPBackend, sdpa_kernel
                    sdpa = sdpa_kernel([getattr(SDPBackend, b) for b in FUSED_SDPA_BACKENDS])  # no math fallback
                else:
                    sdpa = contextlib.nullcontext()
                gc_eos = getattr(base.generation_config, "eos_token_id", None)
                eos = sorted({int(x) for x in ([ptok.tok.eos_token_id] + (gc_eos if isinstance(gc_eos, list)
                                                                           else [gc_eos])) if x is not None})
                pad = ptok.tok.pad_token_id if ptok.tok.pad_token_id is not None else eos[0]
                cfg = {"max_new_tokens": int(args.max_new_tokens), "eos_token_id": eos, "pad_token_id": int(pad)}
                reader = joint_reader(base)
                t0 = time.perf_counter()
                with sdpa:
                    if args.device == "cuda":
                        with rt.burst():
                            _fused_sdpa_preflight(base.config)
                    res = run_split(reader, ptok, recs, split=args.split, cfg=cfg, rt=rt, jsonl=jsonl, fingerprint=fp,
                                    resume=args.resume, limit=args.limit, equiv_tol=equiv_tol,
                                    preamble_tol=preamble_tol)
                res["config"] = {"model_dir": str(model_dir), "musique_jsonl": str(mpath), "device": args.device,
                                 "dtype": str(dtype), "n_params": int(n_params), "max_new_tokens": args.max_new_tokens,
                                 "limit": args.limit, "eos_token_id": eos, "pad_token_id": int(pad),
                                 "sdpa_backends": list(FUSED_SDPA_BACKENDS) if args.device == "cuda" else None,
                                 "fixed_joint_bias": 0.0, "memory_rope_mode": "negative",
                                 "equiv_tol": equiv_tol, "preamble_kv_tol": preamble_tol,
                                 "max_panel_prompt_tokens": max_prompt, "est_cpu_load_gb": est_load,
                                 "admit_vram_gb": vram_need, "seconds": time.perf_counter() - t0}
                res["panel"] = {k: panel[k] for k in ("n_qualifying", "exclusions", "panel_sha256", "stopwords_sha256")}
                res["telemetry"] = _telemetry(rt)
                return res
            except BaseException as exc:
                _clear_exc_chain(exc)
                raise
            finally:
                if reader is not None:
                    reader.remove_hooks()
                reader = base = None

        try:
            res = _donor_work()
        finally:
            gc.collect()
            if args.device == "cuda":
                torch.cuda.empty_cache()  # before the session releases the lease and .gpu_job.lock
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    s = res["summary"] or {}
    print(json.dumps({"split": res["split"], "n_items": res["n_items"], "parity_passed": res["parity"]["passed"],
                      "parity_checks": res["parity"]["checks"],
                      "arms_em": {a: v["em"] for a, v in s.get("arms", {}).items()},
                      "comparisons": s.get("comparisons"), "cf": s.get("cf"), "verdict": res["verdict"]["verdict"],
                      "final": res["verdict"]["final"], "out": str(out), "jsonl": str(jsonl)}, indent=2))
    return 0 if res["parity"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
