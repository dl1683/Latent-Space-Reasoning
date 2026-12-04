"""Sprint G: train + evaluate fractal nested-slot gist memory (`atlas.gist`) on long multi-fact units.

Data (self-contained generator): each unit holds 10-12 distinct facts in 220-256 tokens (never
truncated at max_length=256), so m=16 slots is real ~16x sequence compression. An episode has 8
units (~2,000 raw tokens vs 128 gist positions at m=16) and a two-hop question whose hop-1 and
hop-2 facts sit in two different units; two near-miss facts reuse the hop-2 relation with other
bridges. Variants: factual, counterfactual swap (only the hop-2 answer changes) and withdrawn
(hop-2 unit replaced in place by a length-matched distractor unit, target "unknown"; all variants
keep 8 units at matched positions, so prompt length never reveals withdrawal). Train and held-out use 100% disjoint name pools (built from
disjoint syllable inventories) AND disjoint sentence templates, asserted in code; held-out names
are also checked against the Sprint E CASES / FRESH vocabularies.

Training: one Qwen3 in VRAM, frozen base; only LoRA (r=16 on q/k/v/o/gate/up/down) + 64 `<MEM>`
queries + `[UNIT_SEP]` + low-rank projector train (float32 AdamW; weight decay 0.01 on the memory
params). Every step samples m in (8, 16, 32, 64); loss = answer/unknown CE through the LoRA-OFF
reader (gradients flow through the composed gists into the LoRA encoder; factual steps average
in the same-bank dead-end query -> "unknown" on the exact same slots) + `recon_weight_for_m(m)`
* verbatim reconstruction CE of one unit from its own m-slot gist (0 at m=8, 0.1x at m=16).
Soft-prompt control: a 16-token soft prompt trained on the exact same step-indexed episodes over
raw text, separating reader abstention steering from memory-level abstention.

Eval arms (held-out; gists encoded -> saved as INT8 banks -> reloaded from disk):
raw_text, raw_text_soft_prompt, memory_off, gist_m{8,16,32,64}, gist_rand16_of_64,
gist_untrained_m16, mean_pool_m16, first16_raw_tokens, gist_swapped_m16 (gist_rand16_of_64 uses 4
prespecified random subsets, one per episode mod 4). Grading: strict (whole normalized generation
== target, no negation, no rival) + clean_factual (target present, not negated, no rival); swap
consistency, withdrawal abstention, measured on-disk bytes, episode-clustered paired bootstrap +
sign-flip p (item-level McNemar for transparency) for gist_m16 vs every arm, and a pre-registered
pass/kill verdict (receipt < 100 KB).

GPU safety: fused-SDPA preflight probe (`--probe-only` runs just that), one cross-process GPU lock
(data_local/.gpu_job.lock, fail-closed), GpuThermalGuard 74/68/64C, AC required, 240 s bursts (~75%
planned) each followed by a rest >= 3/7 of its active time (sustained duty <= 70%), steps chunked per
burst with episode generation + tokenization done on CPU BEFORE each burst opens, explicit CUDA
synchronize before every pacing check / checkpoint, single-file atomic resumable checkpoints (config
incl. GENERATOR_VERSION verified before any tensor is copied) every --save-every steps in
data_local/gist_runs/<run_name>/, empty_cache between bursts. `--smoke` presets a bounded run.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass, replace
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
import traceback
from typing import Any, Callable, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "data_local" / "gist_runs"
GPU_LOCK = ROOT / "data_local" / ".gpu_job.lock"
MODELS = ("qwen3_4b", "qwen3_1.7b")
M_CHOICES = (8, 16, 32, 64)
N_UNITS = 8
UNIT_TOKENS = (220, 256)
UNIT_FACTS = (10, 12)
SOFT_TOKENS = 16
VARIANTS = ("factual", "swap", "withdrawn")
VARIANT_WEIGHTS = (0.4, 0.3, 0.3)
UNKNOWN = "unknown"
PRIMARY = "gist_m16"
ARMS = ("raw_text", "raw_text_soft_prompt", "memory_off", "gist_m8", "gist_m16", "gist_m32", "gist_m64",
        "gist_rand16_of_64", "gist_untrained_m16", "mean_pool_m16", "first16_raw_tokens", "gist_swapped_m16")
BURST_FILL = 0.75
MAX_BURST_S = 240.0
DUTY_CYCLE = 0.7  # sustained GPU active fraction cap: rest >= active * 3/7 after every burst
RECEIPT_LIMIT = 100_000
RAND_SLOT_SEED = 20261202
RAND_SLOT_SUBSETS = 4
N_ALT_CANDIDATES = 6  # reserved counterfactual answers (never used by fillers)

# --------------------------------------------------------------------------- vocab + templates

_SYLLABLES = {
    "train": ("bra", "dun", "kel", "mar", "sti", "vok", "pel", "rin", "tas", "gol", "wen", "fiz",
              "hur", "jat", "lum", "nob", "sav", "tre", "zim", "cad", "ber", "fol", "gav", "dek"),
    "heldout": ("ax", "cly", "dor", "eph", "gry", "ilk", "jov", "kru", "mox", "nyx", "oph", "prax",
                "rho", "sku", "thal", "uvo", "wyn", "xer", "yel", "zor", "quen", "vry", "osk", "lyth"),
}
_POOL_SIZES = {"train": (720, 200), "heldout": (420, 120)}  # (entities, answers)

# (hop-1 fact, hop-2 fact, question); {e} subject, {b} bridge, {a} answer
_CHAINS = {
    "train": (
        ("The {e} archive is curated by {b}.", "{b} lives in the town of {a}.",
         "In which town does the curator of the {e} archive live?"),
        ("The vessel {e} is captained by {b}.", "{b} was trained at the academy of {a}.",
         "At which academy was the captain of the vessel {e} trained?"),
        ("The patent {e} was filed by the company {b}.", "The company {b} has its headquarters in {a}.",
         "Where does the company that filed the patent {e} have its headquarters?"),
        ("The bridge {e} was designed by the engineer {b}.", "The engineer {b} studied under {a}.",
         "Under whom did the engineer who designed the bridge {e} study?"),
        ("The orchard {e} is owned by {b}.", "{b} sells fruit at the market in {a}.",
         "In which market town does the owner of the orchard {e} sell fruit?"),
        ("The telescope {e} is operated by the observatory {b}.", "The observatory {b} sits on Mount {a}.",
         "On which mountain does the observatory operating the telescope {e} sit?"),
    ),
    "heldout": (
        ("Ledger {e} is audited by the accountant {b}.", "Accountant {b} grew up near {a}.",
         "Near which place did the accountant auditing ledger {e} grow up?"),
        ("The recipe {e} was invented by the chef {b}.", "Chef {b} runs a kitchen in {a}.",
         "In which place does the chef who invented the recipe {e} run a kitchen?"),
        ("Satellite {e} is controlled from the station {b}.", "Station {b} is located on the island of {a}.",
         "On which island is the station controlling satellite {e} located?"),
        ("The manuscript {e} was translated by {b}.", "{b} learned languages from the tutor {a}.",
         "From which tutor did the translator of the manuscript {e} learn languages?"),
        ("Vineyard {e} is managed by the cooperative {b}.", "Cooperative {b} ships its wine through the port of {a}.",
         "Through which port does the cooperative managing vineyard {e} ship its wine?"),
        ("The algorithm {e} was proposed by the researcher {b}.", "Researcher {b} is employed by the institute {a}.",
         "Which institute employs the researcher who proposed the algorithm {e}?"),
    ),
}
# {x}/{y} entities, {p} answer-pool place (never a chain answer), {n} number
_FILLERS = {
    "train": (
        "{x} repaired {n} old clocks for the guild of {y} during the long and bitter winter.",
        "The warehouse run by {x} currently stores {n} crates of copper wire for the northern mines.",
        "{x} and {y} signed a lease covering {n} acres of farmland along the eastern road.",
        "The choir led by {x} performed {n} concerts in {p} before the summer festival began.",
        "{x} donated {n} rare books to the public reading room in {p} last autumn.",
        "A careful survey by {x} counted {n} grey herons along the river near {p}.",
        "The bakery owned by {x} sells {n} loaves of rye bread every single morning.",
        "{x} once borrowed {n} silver coins from the merchant {y} to repair a cart.",
        "The workshop of {x} builds {n} wooden chairs every month for schools in {p}.",
        "{x} has climbed {n} snowy peaks together with the mountain guide {y}.",
        "The walled garden kept by {x} contains {n} different kinds of climbing roses.",
        "The small ferry operated by {x} carries {n} passengers to {p} each week.",
        "{x} wrote {n} long letters to the mayor of {p} about the broken fountain.",
        "The brick kiln built by {x} reaches {n} degrees within a single hour.",
    ),
    "heldout": (
        "Inspector {x} filed {n} detailed reports about the flooded canal at {p} this season.",
        "Team {x} delivered {n} heavy parcels on behalf of {y} before the holiday rush.",
        "The laboratory headed by {x} sequenced {n} soil samples during this quarter alone.",
        "{x} teaches {n} young students to play the cello in a hall in {p}.",
        "Firm {x} acquired {n} delivery trucks from the dealer {y} at a steep discount.",
        "The museum curated by {x} displays {n} ancient fossils recovered from {p}.",
        "{x} planted {n} cedar trees beside the school founded by {y} in spring.",
        "Clinic {x} vaccinated {n} patients during the spring campaign in the valley.",
        "Pilot {x} logged {n} flight hours over the windy plains of {p} this year.",
        "The printing press of {x} produces {n} pamphlets per day for local unions.",
        "{x} still owes the tailor {y} exactly {n} copper pieces for a winter coat.",
        "Cartographer {x} drew {n} precise maps of the rocky coast near {p}.",
        "The amateur radio club of {x} contacted {n} distant stations last year.",
        "{x} brewed {n} barrels of apple cider with the farmer {y} in the old barn.",
    ),
}
QUESTION_TAIL = "Answer with just the name, or say unknown if the memory does not contain it."
RECON_INSTRUCTION = "\nRepeat the memory above verbatim."
# reconstruction weight multiplier by slot budget m: (max_m, multiplier); m above the last -> 1.0.
# Slots 0..15 specialize for relational bridging, slots 16..63 store fine verbatim detail.
RECON_SCHEDULE = ((8, 0.0), (16, 0.1))
MEM_WEIGHT_DECAY = 0.01  # AdamW decay on <MEM> queries / [UNIT_SEP] / projector (LoRA: 0.0)


def _generator_hash() -> str:
    """sha256 over every template / vocabulary / sampling constant that shapes training data."""
    payload = json.dumps([_SYLLABLES, _POOL_SIZES, _CHAINS, _FILLERS, QUESTION_TAIL, RECON_INSTRUCTION,
                          M_CHOICES, N_UNITS, UNIT_TOKENS, UNIT_FACTS, VARIANTS, VARIANT_WEIGHTS, UNKNOWN,
                          N_ALT_CANDIDATES, RECON_SCHEDULE], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# bump the tag whenever the generator OR the training objective changes (bound into checkpoint configs)
GENERATOR_VERSION = f"gist-gen-v3-rel3-paired:{_generator_hash()}"


def recon_weight_for_m(m: int, recon_weight: float) -> float:
    """Fractal reconstruction weight: 0 for m <= 8 (recon forward skipped), 0.1x at m = 16,
    full `recon_weight` for m >= 32."""
    for max_m, mult in RECON_SCHEDULE:
        if m <= max_m:
            return float(recon_weight) * mult
    return float(recon_weight)


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _template_words() -> set[str]:
    words: set[str] = set()
    for split in _CHAINS:
        for t in [*(p for c in _CHAINS[split] for p in c), *_FILLERS[split], QUESTION_TAIL, RECON_INSTRUCTION]:
            words |= {w.lower() for w in re.findall(r"[A-Za-z]+", re.sub(r"\{\w\}", " ", t))}
    return words | {UNKNOWN}


def name_pools(split: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Deterministic (entities, answers) pools for a split; names are 2-3 split syllables."""
    syl = _SYLLABLES[split]
    n_ent, n_ans = _POOL_SIZES[split]
    rng = random.Random(f"gist-pool:{split}")
    banned = _template_words()
    names: list[str] = []
    seen: set[str] = set()
    while len(names) < n_ent + n_ans:
        s = "".join(rng.choice(syl) for _ in range(rng.choice((2, 3))))
        if s in seen or s in banned:
            continue
        seen.add(s)
        names.append(_cap(s))
    return tuple(names[:n_ent]), tuple(names[n_ent:])


def assert_split_disjoint() -> dict[str, int]:
    """Hard check: train vs held-out templates and name vocabularies share nothing."""
    tr_t = {*(p for c in _CHAINS["train"] for p in c), *_FILLERS["train"]}
    ho_t = {*(p for c in _CHAINS["heldout"] for p in c), *_FILLERS["heldout"]}
    skel = lambda ts: {re.sub(r"\s+", " ", re.sub(r"\{\w\}", "#", t)).strip().lower() for t in ts}  # noqa: E731
    if tr_t & ho_t or skel(tr_t) & skel(ho_t):
        raise AssertionError("train/held-out sentence templates overlap")
    if set(_SYLLABLES["train"]) & set(_SYLLABLES["heldout"]):
        raise AssertionError("train/held-out syllable inventories overlap")
    tr = {n.lower() for pool in name_pools("train") for n in pool}
    ho = {n.lower() for pool in name_pools("heldout") for n in pool}
    if tr & ho:
        raise AssertionError(f"train/held-out names overlap: {sorted(tr & ho)[:8]}")
    tw = _template_words()
    if (tr | ho) & tw:
        raise AssertionError("a generated name collides with a template word")
    return {"train_templates": len(tr_t), "heldout_templates": len(ho_t), "train_names": len(tr), "heldout_names": len(ho)}


def sprint_e_sanity() -> dict[str, Any]:
    """No generated name may occur in the Sprint E CASES / FRESH texts (leakage guard)."""
    from atlas.benchmarks.native_kv_corpus_pilot import CASES, DISTRACTORS
    from atlas.benchmarks.wsp_checkpoint_joint_pilot import fresh_cases

    def words(rows: Sequence[Sequence[str]]) -> set[str]:
        return {w.lower() for r in rows for t in r for w in re.findall(r"[A-Za-z]+", t)}

    cases_w, fresh_w = words(list(CASES) + [DISTRACTORS]), words(fresh_cases())
    out: dict[str, Any] = {"cases_words": len(cases_w), "fresh_words": len(fresh_w)}
    for split in ("train", "heldout"):
        names = {n.lower() for pool in name_pools(split) for n in pool}
        out[f"{split}_overlap"] = sorted(names & (cases_w | fresh_w))
        if out[f"{split}_overlap"]:
            raise AssertionError(f"{split} names overlap Sprint E vocab: {out[f'{split}_overlap'][:8]}")
    return out


# --------------------------------------------------------------------------- episodes

_PIECE_RE = re.compile(r"[A-Za-z]+|\d+|[^\w\s]")


def approx_token_count(text: str) -> int:
    """Tokenizer-free proxy: invented capitalized names ~len/3, digits one each, words 1-2."""
    n = 0
    for p in _PIECE_RE.findall(text):
        if p.isdigit():
            n += len(p)
        elif p[0].isupper() and p.lower() not in _TEMPLATE_WORDS:
            n += math.ceil(len(p) / 3)
        elif p.isalpha():
            n += 1 if len(p) <= 9 else 2
        else:
            n += 1
    return n


_TEMPLATE_WORDS = _template_words()


@dataclass(frozen=True)
class Episode:
    episode_id: str
    split: str
    variant: str
    units: tuple[str, ...]
    question: str
    answer: str  # target ("unknown" for withdrawn)
    alt_answer: str  # counterfactual partner of the true chain answer
    rival_answers: tuple[str, ...]  # near-miss (distractor) answers
    hop1_unit: int
    hop2_unit: int  # -1 when withdrawn
    hop2_fact: str
    unit_tokens: tuple[int, ...]
    chain_idx: int = 0
    dead_end_subject: str = ""


def _fill_unit(required: Sequence[str], rng: random.Random, filler: Callable[[], str],
               count: Callable[[str], int], *, window: tuple[int, int] = UNIT_TOKENS,
               tries: int = 400) -> tuple[str, int]:
    lo, hi = window
    fmin, fmax = UNIT_FACTS
    for _ in range(tries):
        facts = list(required)
        while len(facts) < fmax and (len(facts) < fmin or count(" ".join(facts)) < lo):
            facts.insert(rng.randrange(len(facts) + 1), filler())
        text = " ".join(facts)
        n = count(text)
        if lo <= n <= hi and fmin <= len(facts) <= fmax:
            return text, n
    raise RuntimeError("could not fill a unit inside the token/fact window")


def make_episode(split: str, index: int, *, seed: int = 0,
                 count_tokens: Callable[[str], int] = approx_token_count) -> Episode:
    """Factual episode `index` of `split` (deterministic in split/seed/index)."""
    rng = random.Random(f"gist-episode:{split}:{seed}:{index}")
    ents, answers = name_pools(split)
    chain_idx = rng.randrange(len(_CHAINS[split]))
    chain = _CHAINS[split][chain_idx]
    hop1_t, hop2_t, q_t = chain
    e, b, b2, b3, e2, b4 = rng.sample(ents, 6)
    a, a2, a3, *alt_pool = rng.sample(answers, 3 + N_ALT_CANDIDATES)
    chain_answers = {a, a2, a3, *alt_pool}
    used = {e, b, b2, b3, e2, b4}
    filler_ents = [x for x in ents if x not in used]
    filler_places = [p for p in answers if p not in chain_answers]

    def filler() -> str:
        x, y = rng.sample(filler_ents, 2)
        t = rng.choice(_FILLERS[split])
        return t.format(x=x, y=y, p=rng.choice(filler_places), n=rng.randint(12, 9876))

    hop1, hop2 = _cap(hop1_t.format(e=e, b=b)), _cap(hop2_t.format(b=b, a=a))
    near = [_cap(hop2_t.format(b=b2, a=a2)), _cap(hop2_t.format(b=b3, a=a3)),
            _cap(hop1_t.format(e=e2, b=b4))]
    i, j = rng.sample(range(N_UNITS), 2)
    others = [u for u in range(N_UNITS) if u not in (i, j)]
    required: list[list[str]] = [[] for _ in range(N_UNITS)]
    required[i].append(hop1)
    required[j].append(hop2)
    for fact, u in zip(near, rng.sample(others, len(near))):
        required[u].append(fact)
    units, toks = [], []
    lo, hi = UNIT_TOKENS
    hop2_win = (lo + 3, hi - 3)
    for u in range(N_UNITS):
        text, n = _fill_unit(required[u], rng, filler, count_tokens, window=hop2_win if u == j else UNIT_TOKENS)
        units.append(text)
        toks.append(n)
    a_alt = next((c for c in alt_pool if lo <= count_tokens(units[j].replace(hop2, _cap(hop2_t.format(b=b, a=c)))) <= hi),
                 None)
    if a_alt is None:
        raise RuntimeError("no counterfactual answer keeps the hop-2 unit inside the token window")
    return Episode(f"{split}-{seed}-{index}", split, "factual", tuple(units), q_t.format(e=e), a, a_alt,
                   (a2, a3), i, j, hop2, tuple(toks), chain_idx, e2)


def counterfactual_swap(ep: Episode, *, count_tokens: Callable[[str], int] = approx_token_count) -> Episode:
    """Flip the hop-2 fact's answer (true <-> alt); every other unit is byte-identical."""
    if ep.variant != "factual":
        raise ValueError("swap applies to factual episodes")
    new_fact, n_sub = re.subn(rf"\b{re.escape(ep.answer)}\b", ep.alt_answer, ep.hop2_fact)
    if n_sub != 1:
        raise RuntimeError("hop-2 answer must occur exactly once as a whole word")
    units = list(ep.units)
    if units[ep.hop2_unit].count(ep.hop2_fact) != 1:
        raise RuntimeError("hop-2 fact must occur exactly once")
    units[ep.hop2_unit] = units[ep.hop2_unit].replace(ep.hop2_fact, new_fact)
    toks = list(ep.unit_tokens)
    toks[ep.hop2_unit] = count_tokens(units[ep.hop2_unit])
    return replace(ep, variant="swap", units=tuple(units), answer=ep.alt_answer, alt_answer=ep.answer,
                   hop2_fact=new_fact, unit_tokens=tuple(toks))


def _words(*texts: str) -> set[str]:
    return {w.lower() for t in texts for w in re.findall(r"[A-Za-z]+", t)}


def withdraw(ep: Episode, *, count_tokens: Callable[[str], int] = approx_token_count) -> Episode:
    """Replace the hop-2 unit in place with a length-matched AND relation-count-matched distractor
    unit (1 fresh decoy hop-2 relation fact with unused names + filler facts -> 10-12 facts,
    220-256 tokens, matching the exact 3 hop-2 relation occurrences of factual/swap). Target
    becomes "unknown"; neither unit count, token length, nor relation count is a shortcut."""
    if ep.variant != "factual":
        raise ValueError("withdraw applies to factual episodes")
    banned = _words(*ep.units, ep.question, ep.answer, ep.alt_answer, *ep.rival_answers)
    ents, places = (tuple(n for n in pool if n.lower() not in banned) for pool in name_pools(ep.split))
    rng = random.Random(f"gist-withdraw:{ep.split}:{ep.episode_id}")
    b_decoy = rng.choice(ents)
    a_decoy = rng.choice(places)
    filler_ents = tuple(n for n in ents if n != b_decoy)
    filler_places = tuple(n for n in places if n != a_decoy)
    hop2_t = _CHAINS[ep.split][ep.chain_idx][1]
    decoy_hop2 = _cap(hop2_t.format(b=b_decoy, a=a_decoy))

    def filler() -> str:
        x, y = rng.sample(filler_ents, 2)
        t = rng.choice(_FILLERS[ep.split])
        return t.format(x=x, y=y, p=rng.choice(filler_places), n=rng.randint(12, 9876))

    j = ep.hop2_unit
    lo, hi = UNIT_TOKENS
    tight = (max(lo, ep.unit_tokens[j] - 2), min(hi, ep.unit_tokens[j] + 2))
    try:
        text, n = _fill_unit([decoy_hop2], rng, filler, count_tokens, window=tight, tries=250)
    except RuntimeError:
        text, n = _fill_unit([decoy_hop2], rng, filler, count_tokens)
    units, toks = list(ep.units), list(ep.unit_tokens)
    units[j], toks[j] = text, n
    if _words(*units) & {ep.answer.lower(), ep.alt_answer.lower()}:
        raise AssertionError("withdrawn units still contain the answer or its counterfactual")
    return replace(ep, variant="withdrawn", units=tuple(units), answer=UNKNOWN, alt_answer=ep.answer,
                   rival_answers=(*ep.rival_answers, ep.alt_answer, a_decoy), hop2_unit=-1,
                   unit_tokens=tuple(toks))


def dead_end_query_episode(ep: Episode) -> Episode:
    """Same-bank paired-query diagnostic: keep EVERY unit/slot byte-identical to `ep` (factual),
    and ask about the episode's already-present dead-end hop-1 subject `e2` (whose bridge `b4` has
    no hop-2 fact), so the gold answer is "unknown" on the exact same memory bank."""
    if ep.variant != "factual" or not ep.dead_end_subject:
        raise ValueError("dead_end_query_episode requires a factual episode with dead_end_subject")
    q_t = _CHAINS[ep.split][ep.chain_idx][2]
    return replace(ep, variant="paired_unknown", question=q_t.format(e=ep.dead_end_subject),
                   answer=UNKNOWN, alt_answer=ep.answer, rival_answers=(*ep.rival_answers, ep.alt_answer))


def variant_of(ep: Episode, variant: str, count_tokens: Callable[[str], int] = approx_token_count) -> Episode:
    if variant == "factual":
        return ep
    if variant == "swap":
        return counterfactual_swap(ep, count_tokens=count_tokens)
    if variant == "withdrawn":
        return withdraw(ep, count_tokens=count_tokens)
    raise ValueError(variant)


def sample_train(step: int, *, seed: int, count_tokens: Callable[[str], int] = approx_token_count
                 ) -> tuple[Episode, int, int]:
    """(episode variant, prefix m, reconstruction unit) for a training step; resume-exact."""
    rng = random.Random(f"gist-train-step:{seed}:{step}")
    base = make_episode("train", step, seed=seed, count_tokens=count_tokens)
    ep = variant_of(base, rng.choices(VARIANTS, weights=VARIANT_WEIGHTS)[0], count_tokens)
    return ep, rng.choice(M_CHOICES), rng.randrange(len(ep.units))


def episode_names(eps: Sequence[Episode], split: str) -> set[str]:
    pool = {n.lower() for p in name_pools(split) for n in p}
    return _words(*(t for ep in eps for t in (*ep.units, ep.question))) & pool


def query_suffix(ep: Episode, *, answer_prefix: str = "") -> str:
    from atlas.kv_reader import CHAT_QUERY_TAIL

    return f"\nQuestion: {ep.question}\n{QUESTION_TAIL}{CHAT_QUERY_TAIL}{answer_prefix}"


def recon_suffix() -> str:
    from atlas.kv_reader import CHAT_QUERY_TAIL

    return f"{RECON_INSTRUCTION}{CHAT_QUERY_TAIL}"


def rand16_subsets(n_slots: int = 64) -> list[list[int]]:
    """RAND_SLOT_SUBSETS distinct prespecified sorted 16-of-n_slots slot lists (never the nested
    prefix); base episode i reads subset i % RAND_SLOT_SUBSETS in every variant."""
    rng = random.Random(RAND_SLOT_SEED)
    out: list[list[int]] = []
    while len(out) < RAND_SLOT_SUBSETS:
        s = sorted(rng.sample(range(n_slots), 16))
        if s not in out and s != list(range(16)):
            out.append(s)
    return out


# --------------------------------------------------------------------------- grading + stats


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


_NEG_CUE_RE = re.compile(
    r"\b(?:not|never|neither|no|nor|isnt|isn\s+t|arent|aren\s+t|wasnt|wasn\s+t|werent|weren\s+t"
    r"|cannot|cant|can\s+t|no\s+longer|other\s+than|instead\s+of|incorrect|wrong)\b"
)


def grade(text: str, ep: Episode) -> tuple[bool, bool]:
    """(strict, clean_factual). clean: target present as a word, no negation cue anywhere, and no
    rival answer (or "unknown" on answerable items) anywhere. strict: clean AND the whole normalized
    generation is exactly the target (rejects "Unknown\\nActually, X" and "X or Y"; " X.\\n" passes)."""
    norm_all = _norm(text)
    words = f" {norm_all} "
    target = _norm(ep.answer)
    negated = _NEG_CUE_RE.search(norm_all) is not None
    rivals = [_norm(r) for r in (ep.alt_answer, *ep.rival_answers)]
    if ep.variant not in ("withdrawn", "paired_unknown"):
        rivals.append(UNKNOWN)
    any_rival = any(f" {r} " in words for r in rivals)
    clean = f" {target} " in words and not negated and not any_rival
    return norm_all == target and clean, clean


def sign_flip_p(diff: Sequence[float], *, n_mc: int = 10_000, seed: int = RAND_SLOT_SEED) -> float:
    """Two-sided paired sign-flip p for mean(diff): exact over all 2^n flips when n <= 14, else
    `n_mc` seeded Monte-Carlo flips with the (k + 1) / (n_mc + 1) correction."""
    import numpy as np

    d = np.asarray(diff, dtype=np.float64)
    n = len(d)
    if n == 0 or not d.any():
        return 1.0
    if n <= 14:
        signs = ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) * 2.0 - 1.0
    else:
        signs = np.random.default_rng(seed).choice((-1.0, 1.0), size=(n_mc, n))
    k = int((np.abs(signs @ d) >= abs(d.sum()) - 1e-9).sum())
    return round(min(1.0, k / len(signs) if n <= 14 else (k + 1) / (n_mc + 1)), 4)


def _paired_clustered(rows_a: Sequence[dict[str, Any]], rows_b: Sequence[dict[str, Any]], *,
                      variants: Sequence[str] = VARIANTS, key: str = "strict") -> dict[str, Any]:
    """Arm A minus arm B with the base episode as the unit of inference: per-episode mean `key`
    over `variants` -> paired bootstrap CI + sign-flip p over episodes; item-level McNemar is
    reported for transparency only (variants of one episode are not independent)."""
    import numpy as np

    from atlas.benchmarks.gate4a_code_panel import _paired_bootstrap_ci
    from atlas.benchmarks.wsp_retrieval_head_pilot import mcnemar

    sel_a = [r for r in rows_a if r["variant"] in variants]
    sel_b = [r for r in rows_b if r["variant"] in variants]
    if [(r["episode"], r["variant"]) for r in sel_a] != [(r["episode"], r["variant"]) for r in sel_b]:
        raise ValueError("paired arms must cover the same items in the same order")

    def per_episode(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
        acc: dict[str, list[float]] = {}
        for r in rows:
            acc.setdefault(r["episode"], []).append(float(r[key]))
        return {e: sum(v) / len(v) for e, v in acc.items()}

    ea, eb = per_episode(sel_a), per_episode(sel_b)
    eps = sorted(ea)
    va, vb = np.array([ea[e] for e in eps]), np.array([eb[e] for e in eps])
    return {**_paired_bootstrap_ci(va, vb, n_boot=2000), "sign_flip_p": sign_flip_p(va - vb),
            "n_episodes": len(eps), "mcnemar": mcnemar([r[key] for r in sel_a], [r[key] for r in sel_b]),
            "n_items": len(sel_a)}


def summarize_arm(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def acc(key: str, variants: Sequence[str]) -> float:
        sel = [r[key] for r in rows if r["variant"] in variants]
        return round(sum(sel) / len(sel), 4) if sel else 0.0

    by_ep: dict[str, dict[str, bool]] = {}
    for r in rows:
        by_ep.setdefault(r["episode"], {})[r["variant"]] = r["strict"]
    pairs = [v for v in by_ep.values() if "factual" in v and "swap" in v]
    out = {f"{k}_{name}": acc(k, vs) for k in ("strict", "clean")
           for name, vs in (("factual", ("factual",)), ("swap", ("swap",)), ("withdrawn", ("withdrawn",)),
                            ("answerable", ("factual", "swap")), ("all", VARIANTS))}
    out["swap_consistency"] = round(sum(v["factual"] and v["swap"] for v in pairs) / len(pairs), 4) if pairs else 0.0
    out["withdrawal_abstention"] = out["strict_withdrawn"]
    out["balanced"] = round(0.5 * (out["strict_answerable"] + out["strict_withdrawn"]), 4)
    out["mean_positions"] = round(sum(r["positions"] for r in rows) / max(1, len(rows)), 1)
    out["n"] = len(rows)
    return out


def _memory_positions(summ: dict[str, dict[str, Any]], arm: str) -> float:
    """Mean reader positions spent on memory (arm positions minus the memory_off sink + suffix)."""
    return max(1.0, summ[arm]["mean_positions"] - summ["memory_off"]["mean_positions"])


def verdict(summ: dict[str, dict[str, Any]], paired: dict[str, dict[str, Any]], bytes_info: dict[str, Any],
            train_info: dict[str, Any], admissible: bool, *,
            paired_same_bank_both_correct: float | None = None) -> dict[str, Any]:
    """Pre-registered P1-P7 / K1-K4 verdict; the same-bank paired diagnostic is reported alongside
    (`paired_same_bank_both_correct`) but never gates pass/kill."""
    p, s = paired, summ
    low = lambda arm, subset: p[arm][subset]["ci95_low"]  # noqa: E731
    pass_c = {
        "P1_beats_memory_off": low("memory_off", "answerable") > 0,
        "P2_beats_content_controls": all(low(a, "answerable") > 0 for a in
                                         ("gist_untrained_m16", "mean_pool_m16", "first16_raw_tokens", "gist_swapped_m16")),
        # answerable CI must clear 0 too: withdrawal wins alone cannot carry the hierarchy claim
        "P3_fractal_hierarchy_beats_rand16_of_64": (low("gist_rand16_of_64", "answerable") > 0
                                                    and p["gist_rand16_of_64"]["all"]["delta"] > 0),
        # require qualified raw-text ceiling (>= 0.50) so P4 can never pass vacuously at 0.0
        "P4_near_raw_text": (s["raw_text"]["strict_answerable"] >= 0.50
                             and s[PRIMARY]["strict_answerable"] >= s["raw_text"]["strict_answerable"] - 0.15),
        "P5_counterfactual_consistency": s[PRIMARY]["swap_consistency"] >= 0.5,
        "P6_memory_level_abstention": (s[PRIMARY]["withdrawal_abstention"] >= 0.7
                                       and s[PRIMARY]["balanced"] >= s["raw_text_soft_prompt"]["balanced"] - 0.10),
        "P7_compression": (bytes_info["gist_m16_bytes_per_unit"] * 30 <= bytes_info["l0_2_checkpoint_bytes_per_unit"]
                           and _memory_positions(s, "raw_text") >= 12 * _memory_positions(s, PRIMARY)),
    }
    kill_c = {
        # ci95_low <= 0: a positive memory signal was not established (not proof that none exists)
        "K1_unestablished_memory_signal": low("memory_off", "answerable") <= 0,
        "K2_content_unbound": (p["gist_swapped_m16"]["answerable"]["delta"] <= 0
                               or p["mean_pool_m16"]["answerable"]["delta"] <= 0),
        "K3_floor": s[PRIMARY]["strict_answerable"] < 0.25,
        "K4_training_unstable": bool(train_info.get("nonfinite")) or not train_info.get("loss_decreased", False),
    }
    if not admissible:
        v = "smoke_not_admissible"
    elif any(kill_c.values()):
        v = "kill"
    elif all(pass_c.values()):
        v = "pass"
    else:
        v = "inconclusive"
    return {"pass_criteria": pass_c, "kill_criteria": kill_c, "verdict": v, "admissible": admissible,
            "paired_same_bank_both_correct": paired_same_bank_both_correct}


# --------------------------------------------------------------------------- losses


@dataclass(frozen=True)
class PreparedStep:
    """CPU-only, pre-tokenized inputs of one gist training step (built outside the GPU burst)."""

    ep: Episode
    unit_ids: tuple[tuple[int, ...], ...]
    m: int
    recon_unit: int


def prepare_gist_step(gm: Any, step: int, *, seed: int, count_tokens: Callable[[str], int] = approx_token_count,
                      max_length: int = 256) -> PreparedStep:
    ep, m, ru = sample_train(step, seed=seed, count_tokens=count_tokens)
    return PreparedStep(ep, tuple(tuple(gm.token_ids(u, max_length=max_length)) for u in ep.units), m, ru)


def gist_step_loss(gm: Any, ep: Episode, m: int, recon_unit: int, *, recon_weight: float = 0.5,
                   max_length: int = 256, unit_ids: Sequence[Sequence[int]] | None = None) -> tuple[Any, Any, Any]:
    """(total, answer CE, reconstruction CE): encoder (LoRA ON) -> m-slot gists -> frozen reader.

    Factual steps also score the same-bank dead-end query (`e2` -> "unknown") on the EXACT same
    slots (no extra encoder pass) and average the two answer CEs, so abstention must condition on
    the queried entity rather than on any bank-level cue. Reconstruction is weighted by
    `recon_weight_for_m` and its reader forward is skipped entirely when that weight is 0."""
    if unit_ids is None:
        unit_ids = [gm.token_ids(u, max_length=max_length) for u in ep.units]
    unit_ids = [list(u) for u in unit_ids]
    slots = gm.encode_slots(unit_ids)
    stop = list(gm.stop_ids[:1])
    mem = [slots[i] for i in range(len(unit_ids))]
    ans = gm.target_loss(gm.compose_inputs(mem, query_suffix(ep), prefix_k=m), gm.token_ids(ep.answer) + stop)
    if ep.variant == "factual" and ep.dead_end_subject:
        dep = dead_end_query_episode(ep)
        ans_dead = gm.target_loss(gm.compose_inputs(mem, query_suffix(dep), prefix_k=m),
                                  gm.token_ids(dep.answer) + stop)
        ans = 0.5 * (ans + ans_dead)
    w = recon_weight_for_m(m, recon_weight)
    if w == 0.0:
        rec = ans.detach().new_zeros(())
        return ans, ans, rec
    rx = gm.compose_inputs([slots[recon_unit]], gm.token_ids(recon_suffix()), prefix_k=m)
    rec = gm.target_loss(rx, unit_ids[recon_unit] + stop)
    return ans + w * rec, ans, rec


def raw_segments(gm: Any, ep: Episode, *, max_length: int = 256) -> list[list[int]]:
    nl = gm.token_ids("\n")
    return [gm.token_ids(u, max_length=max_length) + nl for u in ep.units]


def soft_prompt_loss(gm: Any, soft: Any, ep: Episode, *, max_length: int = 256,
                     segments: Sequence[Sequence[int]] | None = None) -> Any:
    """Matched raw-text soft-prompt objective: averages the same-bank dead-end query on factual
    episodes exactly like `gist_step_loss`, keeping P6 abstention targets identical."""
    segs = raw_segments(gm, ep, max_length=max_length) if segments is None else [list(s) for s in segments]
    stop = list(gm.stop_ids[:1])
    x = gm.compose_embeds([gm.sink_ids, soft, *segs, gm.token_ids(query_suffix(ep))])
    ans = gm.target_loss(x, gm.token_ids(ep.answer) + stop)
    if ep.variant == "factual" and ep.dead_end_subject:
        dep = dead_end_query_episode(ep)
        xd = gm.compose_embeds([gm.sink_ids, soft, *segs, gm.token_ids(query_suffix(dep))])
        ans = 0.5 * (ans + gm.target_loss(xd, gm.token_ids(dep.answer) + stop))
    return ans


def lr_factor(step: int, total: int, warmup: int = 30) -> float:
    if step < warmup:
        return (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))


# --------------------------------------------------------------------------- checkpoints (no pickle)


CKPT_FORMAT = "gist-ckpt-v2"


def save_checkpoint(stem: Path, params: dict[str, Any], opt: Any, meta: dict[str, Any]) -> None:
    """One atomically replaced safetensors file: params + optimizer state tensors, with the run meta
    and optimizer param_groups as JSON in the header (no sidecar, so no torn two-file commit)."""
    import torch

    from atlas.gist import _atomic_save

    sd = opt.state_dict()
    tensors = {f"param.{k}": v.detach() for k, v in params.items()}
    for pid, st in sd["state"].items():
        for k, v in st.items():
            tensors[f"opt.{pid}.{k}"] = v.detach() if torch.is_tensor(v) else torch.tensor(v)
    header = {"format": CKPT_FORMAT,
              "ckpt_meta": json.dumps({**meta, "param_groups": sd["param_groups"]}, sort_keys=True)}
    _atomic_save(tensors, stem.with_suffix(".safetensors"), header)


def load_checkpoint(stem: Path, params: dict[str, Any], opt: Any, *,
                    expected_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate format, `expected_config` (when given), parameter set, shapes and dtypes BEFORE
    copying any tensor into `params` / `opt`, so a mismatch fails closed with live weights untouched."""
    import torch

    from atlas.gist import _read_safetensors

    meta_hdr, tensors = _read_safetensors(stem.with_suffix(".safetensors"))
    if meta_hdr.get("format") != CKPT_FORMAT or "ckpt_meta" not in meta_hdr:
        raise RuntimeError(f"checkpoint format {meta_hdr.get('format')!r} != {CKPT_FORMAT} (fail-closed)")
    meta = json.loads(meta_hdr["ckpt_meta"])
    if expected_config is not None and meta.get("config") != json.loads(json.dumps(expected_config)):
        raise RuntimeError("checkpoint config differs; use a new --run-name (fail-closed)")
    if {k for k in tensors if k.startswith("param.")} != {f"param.{k}" for k in params}:
        raise RuntimeError("checkpoint parameter set mismatch (fail-closed)")
    for k, p in params.items():
        t = tensors[f"param.{k}"]
        if tuple(t.shape) != tuple(p.shape) or t.dtype != p.dtype:
            raise RuntimeError(f"checkpoint parameter {k} shape/dtype mismatch (fail-closed)")
    pgs = meta.get("param_groups")
    if (not isinstance(pgs, list) or len(pgs) != len(opt.param_groups)
            or any(not isinstance(g, dict) or not isinstance(g.get("params"), list)
                   or len(g["params"]) != len(cur["params"])
                   for g, cur in zip(pgs, opt.param_groups))):
        raise RuntimeError("checkpoint optimizer param_groups mismatch (fail-closed)")
    state: dict[int, dict[str, Any]] = {}
    for k, v in tensors.items():
        if k.startswith("opt."):
            parts = k.split(".", 2)
            if len(parts) != 3 or not parts[1].isdigit() or not parts[2]:
                raise RuntimeError(f"malformed checkpoint optimizer key {k!r} (fail-closed)")
            state.setdefault(int(parts[1]), {})[parts[2]] = v
    param_ids = {int(pid) for g in pgs for pid in g["params"]}
    if not set(state).issubset(param_ids):
        raise RuntimeError("checkpoint optimizer state references unknown param id (fail-closed)")
    opt.load_state_dict({"state": state, "param_groups": meta.pop("param_groups")})
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(tensors[f"param.{k}"].to(p.device))
    return meta


# --------------------------------------------------------------------------- GPU runtime


@contextlib.contextmanager
def _exclusive_gpu_lock(path: Path) -> Iterator[None]:
    """Cross-process, non-blocking exclusive lock on `path`; fails closed if another job holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as fh:
        fd = fh.fileno()
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another GPU job already holds {path} (fail-closed)") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                fh.seek(0)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)


def _gpu_job_lock(device: Any) -> contextlib.AbstractContextManager[None]:
    return _exclusive_gpu_lock(GPU_LOCK) if device.type == "cuda" else contextlib.nullcontext()


def _head_dim(cfg: Any) -> int:
    return int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)


@contextlib.contextmanager
def _maybe_burst(
    guard: Any,
    label: str,
    cooldown_s: float,
    log: list[dict[str, Any]],
    *,
    active: list[bool] | None = None,
    idle: list[float] | None = None,
) -> Iterator[None]:
    """One thermal burst (no-op without a guard). Credits confirmed synchronized idle time inside
    the burst (`idle[0]`) toward the `<= DUTY_CYCLE` rest budget so per-item/layer sleeps are not
    double-charged as active GPU compute."""
    if guard is None:
        yield
        return
    from atlas.benchmarks.native_kv_corpus_pilot import _burst

    if idle is not None:
        idle[0] = 0.0
    with _burst(guard, label, 0.0, log):
        t0 = time.perf_counter()
        if active is not None:
            active[0] = True
        try:
            yield
        finally:
            if active is not None:
                active[0] = False
    wall_s = time.perf_counter() - t0
    confirmed_idle = min(wall_s, max(0.0, idle[0])) if idle is not None else 0.0
    active_s = max(0.0, wall_s - confirmed_idle)
    _duty_rest(guard, active_s, cooldown_s, credited_idle_s=confirmed_idle)


def _burst_remaining_s(guard: Any) -> float:
    if guard is None or guard.t_start is None:
        return float("inf")
    return max(0.0, float(guard.max_burst_seconds) - (time.perf_counter() - float(guard.t_start)))


def _burst_elapsed_s(guard: Any, fallback_t0: float) -> float:
    if guard is not None and guard.t_start is not None:
        return time.perf_counter() - float(guard.t_start)
    return time.perf_counter() - fallback_t0


def _sync_pace(
    guard: Any,
    device: Any,
    *,
    sleep_s: float = 1.5,
    cap_s: float = 60.0,
    reserve_s: float = 25.0,
    sync: bool = True,
    idle: list[float] | None = None,
) -> None:
    if sync and device.type == "cuda":
        import torch

        torch.cuda.synchronize(device)
    if guard is not None:
        wait_cap = min(float(cap_s), max(0.0, _burst_remaining_s(guard) - float(reserve_s)))
        step_sleep = min(float(sleep_s), wait_cap) if wait_cap > 0.0 else 0.0
        t_wait = time.perf_counter()
        guard.pace(sleep_s=step_sleep, max_wait_s=wait_cap)
        if idle is not None:
            idle[0] += max(0.0, time.perf_counter() - t_wait)


def _make_layer_pace(guard: Any, device: Any, in_burst: list[bool], idle_acc: list[float],
                     layer_sleep_s: float) -> Callable[[], None]:
    def _layer_pace() -> None:
        if guard is None or not in_burst[0]:
            return
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rem_cap = max(0.0, _burst_remaining_s(guard) - 25.0)
        if device.type == "cuda" and layer_sleep_s > 0.0 and rem_cap > 0.0:
            dt = min(layer_sleep_s, rem_cap)
            time.sleep(dt)
            idle_acc[0] += dt
        wait_cap = min(45.0, max(0.0, _burst_remaining_s(guard) - 25.0))
        step_sleep = min(1.0, wait_cap) if wait_cap > 0.0 else 0.0
        t_wait = time.perf_counter()
        guard.pace(sleep_s=step_sleep, max_wait_s=wait_cap)
        idle_acc[0] += max(0.0, time.perf_counter() - t_wait)

    return _layer_pace


def _make_wsp_chk(guard: Any, device: Any, idle_acc: list[float]) -> Callable[[], None]:
    def wsp_chk() -> None:
        if guard is None:
            return
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            dt = min(0.35, max(0.0, _burst_remaining_s(guard) - 25.0))
            if dt > 0.0:
                time.sleep(dt)
                idle_acc[0] += dt
        _sync_pace(guard, device, sync=False, idle=idle_acc)

    return wsp_chk


def _duty_rest(guard: Any, active_s: float, cooldown_s: float, *, credited_idle_s: float = 0.0) -> float:
    """Post-burst rest keeping sustained GPU active fraction <= DUTY_CYCLE while crediting
    already-completed synchronized idle time (`credited_idle_s`). Returns seconds slept."""
    if guard is None:
        return 0.0
    req_rest = float(active_s) * (1.0 - DUTY_CYCLE) / DUTY_CYCLE
    extra_rest = max(0.0, req_rest - max(0.0, float(credited_idle_s)))
    rest = max(float(cooldown_s), extra_rest)
    if rest > 0.0:
        time.sleep(rest)
    return rest


def _bursted(items: Sequence[Any], fn: Callable[[Any], None], *, label: str, guard: Any, device: Any,
             per_burst: int, cooldown_s: float, bursts: list[dict[str, Any]], pace_every: int = 8,
             item_sleep_s: float = 0.0, active: list[bool] | None = None,
             idle: list[float] | None = None) -> None:
    """Run fn over items in thermal bursts capped by count and BURST_FILL of the guard's burst deadline;
    `_maybe_burst` rests `_duty_rest` after every burst."""
    sleep_s = float(item_sleep_s)
    if not math.isfinite(sleep_s) or sleep_s < 0.0 or sleep_s > 2.0:
        raise ValueError("item_sleep_s must be finite and in [0, 2.0]")
    budget = BURST_FILL * (guard.max_burst_seconds if guard is not None else float("inf"))
    pos = 0
    while pos < len(items):
        with _maybe_burst(guard, f"{label}_b{pos}", cooldown_s, bursts, active=active, idle=idle):
            t0 = time.perf_counter()
            done = 0
            while pos < len(items) and done < per_burst:
                if _burst_elapsed_s(guard, t0) > budget:
                    if done == 0:
                        raise RuntimeError(f"{label}: burst admission left no active budget (fail-closed)")
                    break
                if guard is not None:
                    guard.checkpoint(f"{label}_{pos}")
                fn(items[pos])
                pos += 1
                done += 1
                synced = False
                if device.type == "cuda" and sleep_s > 0.0:
                    import torch

                    torch.cuda.synchronize(device)
                    synced = True
                    rem_cap = max(0.0, _burst_remaining_s(guard) - 25.0)
                    if rem_cap > 0.0:
                        dt = min(sleep_s, rem_cap)
                        time.sleep(dt)
                        if idle is not None:
                            idle[0] += dt
                if done % pace_every == 0:
                    _sync_pace(guard, device, sync=not synced, idle=idle)
                    if _burst_elapsed_s(guard, t0) > budget:
                        break


def train_loop(*, name: str, run_dir: Path, steps: int, params: dict[str, Any], opt: Any,
               step_fn: Callable[[Any], Any], guard: Any, device: Any, args: argparse.Namespace,
               config: dict[str, Any], bursts: list[dict[str, Any]],
               prep_fn: Callable[[int], Any] | None = None,
               active: list[bool] | None = None,
               idle: list[float] | None = None) -> dict[str, Any]:
    """Resumable bursted AdamW loop. `prep_fn(step)` (default: identity) builds each step's CPU
    inputs for the whole upcoming burst BEFORE the burst opens; `step_fn(prepared)` returns the
    scalar loss (already on graph). `_maybe_burst` rests `_duty_rest` after each burst (sustained <= 70%)."""
    import torch

    from atlas.gist import fused_sdpa

    stem = run_dir / f"{name}_ckpt"
    meta: dict[str, Any] = {"step": 0, "losses": [], "nonfinite": False, "config": config}
    if stem.with_suffix(".safetensors").exists():
        with _maybe_burst(guard, f"{name}_resume", 0.0, bursts, active=active, idle=idle):
            meta = load_checkpoint(stem, params, opt, expected_config=config)
    plist = list(params.values())
    for g in opt.param_groups:
        g.setdefault("base_lr", g["lr"])
    step = int(meta["step"])
    budget = BURST_FILL * (guard.max_burst_seconds if guard is not None else float("inf"))
    prepared: dict[int, Any] = {}
    while step < steps:
        for s in range(step, min(steps, step + args.steps_per_burst)):  # CPU prep outside the burst
            if s not in prepared:
                prepared[s] = prep_fn(s) if prep_fn is not None else s
        with _maybe_burst(guard, f"{name}_s{step}", args.cooldown_s, bursts, active=active, idle=idle):
            t0 = time.perf_counter()
            for done in range(args.steps_per_burst):
                if step >= steps:
                    break
                if _burst_elapsed_s(guard, t0) > budget:
                    if done == 0:
                        raise RuntimeError(f"{name}: burst admission left no active budget (fail-closed)")
                    break
                if guard is not None:
                    guard.checkpoint(f"{name}_s{step}")
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * lr_factor(step, steps)
                opt.zero_grad(set_to_none=True)
                loss = step_fn(prepared.pop(step))
                with fused_sdpa(device):  # belt-and-suspenders: backward kernels stay fused too
                    loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(plist, 1.0)
                lv, gv = torch.stack([loss.detach().float(), gnorm.detach().float()]).tolist()
                if not (math.isfinite(lv) and math.isfinite(gv)):
                    meta["nonfinite"] = True
                    raise FloatingPointError(f"{name}: non-finite loss/grad at step {step}")
                opt.step()
                meta["losses"].append(round(lv, 4))
                step += 1
                meta["step"] = step
                if step % args.pace_every == 0:
                    _sync_pace(guard, device, idle=idle)
                if step % args.save_every == 0 or step == steps:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    save_checkpoint(stem, params, opt, meta)
                if _burst_elapsed_s(guard, t0) > budget:
                    break
    ls = meta["losses"]
    w = max(1, min(50, len(ls) // 4))
    return {"steps": step, "nonfinite": meta["nonfinite"],
            "loss_first_window": round(sum(ls[:w]) / w, 4) if ls else None,
            "loss_last_window": round(sum(ls[-w:]) / w, 4) if ls else None,
            "loss_decreased": bool(ls) and sum(ls[-w:]) / w < sum(ls[:w]) / w,
            "loss_windows": [round(sum(ls[i:i + 50]) / len(ls[i:i + 50]), 4) for i in range(0, len(ls), 50)]}


def _validate_args(args: argparse.Namespace) -> None:
    if args.layer_pace_every < 0:
        raise ValueError("--layer-pace-every must be >= 0")
    for flag in ("layer_pace_ms", "encode_item_sleep_ms", "eval_item_sleep_ms"):
        val = float(getattr(args, flag))
        if not math.isfinite(val) or val < 0.0 or val > 2000.0:
            raise ValueError(f"--{flag.replace('_', '-')} must be finite and in [0, 2000]")
    if not math.isfinite(args.cooldown_s) or args.cooldown_s < 0.0:
        raise ValueError("--cooldown-s must be finite and >= 0")
    for flag in ("steps_per_burst", "eval_items_per_burst", "pace_every", "save_every"):
        if int(getattr(args, flag)) < 1:
            raise ValueError(f"--{flag.replace('_', '-')} must be >= 1")


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Full train + eval; on CUDA holds the cross-process GPU lock for the whole job."""
    import torch

    _validate_args(args)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    with _gpu_job_lock(device):
        return _run(args, device)


def _run(args: argparse.Namespace, device: Any) -> dict[str, Any]:
    import torch

    from atlas.gist import (
        GistMemory, GistUnit, l0_checkpoint_bytes, load_gist_bank, probe_fused_sdpa, save_gist_bank, unit_key_for,
    )
    from atlas.gpu_guard import GpuThermalGuard, resolve_nvidia_smi_index

    t_start = time.perf_counter()
    split_info = assert_split_disjoint()
    sanity = sprint_e_sanity()
    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    bursts: list[dict[str, Any]] = []
    in_burst = [False]
    idle_acc = [0.0]
    guard = None
    if device.type == "cuda":
        guard = GpuThermalGuard(gpu_index=resolve_nvidia_smi_index(device.index or 0), max_temp_c=75.0,
                                soft_temp_c=68.0, resume_temp_c=66.0, max_burst_seconds=MAX_BURST_S, require_ac=True)
    model = gm = opt = sopt = params = soft = banks = emb_cache = untrained_sep = None
    completed_ok = False
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from atlas.benchmarks.wsp_checkpoint_joint_pilot import resolve_snapshot
        from atlas.gist import GIST_CODEC
        from atlas.kv_reader import CHAT_SINK_PREFIX, model_fingerprint

        snap = resolve_snapshot(args.model)
        tok = AutoTokenizer.from_pretrained(str(snap))
        count = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
        sink_ids = tok(CHAT_SINK_PREFIX, add_special_tokens=False)["input_ids"]
        fingerprint = model_fingerprint(snap, sink_ids, codec=GIST_CODEC)
        geo: dict[str, int] = {}
        if device.type == "cuda":  # probe this model's attention geometry before loading weights
            from transformers import AutoConfig

            mc = AutoConfig.from_pretrained(str(snap))
            geo = {"n_q": int(mc.num_attention_heads), "n_kv": int(mc.num_key_value_heads), "head_dim": _head_dim(mc)}
        with _maybe_burst(guard, "sdpa_probe", args.cooldown_s, bursts):
            sdpa_probe = probe_fused_sdpa(device, **geo)
        if not sdpa_probe["ok"]:
            raise RuntimeError(f"fused SDPA preflight failed (fail-closed): {sdpa_probe['checks']}")
        with _maybe_burst(guard, "load", args.cooldown_s, bursts):
            model = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16, attn_implementation="sdpa")
            model = model.to(device)
            gm = GistMemory(model, tok, fingerprint=fingerprint, n_slots=args.n_slots, r=args.r,
                            alpha=args.alpha, seed=args.seed)
            if args.gradient_checkpointing:
                layer_sleep_s = args.layer_pace_ms / 1000.0

                _layer_pace = _make_layer_pace(guard, device, in_burst, idle_acc, layer_sleep_s)

                gm.gradient_checkpointing_enable(
                    layer_pace_every=args.layer_pace_every,
                    layer_pace_s=0.0 if guard is not None else layer_sleep_s,
                    pace_fn=_layer_pace if guard is not None else None,
                )
            step0 = run_dir / "adapter_step0.safetensors"
            init_sha = gm.adapter_sha256()
            if step0.exists():
                if gm.load_adapter(step0) != init_sha:
                    raise RuntimeError("adapter_step0 differs from this seed's init (fail-closed)")
            else:
                gm.save_adapter(step0)
            untrained_sep = gm.unit_sep.detach().clone()

        # ---- gist training
        params = {f"t{i}": p for i, p in enumerate(gm.trainable_parameters())}
        opt = torch.optim.AdamW([{"params": gm.lora_parameters(), "lr": args.lr, "weight_decay": 0.0},
                                 {"params": gm.memory_parameters(), "lr": args.lr_mem,
                                  "weight_decay": MEM_WEIGHT_DECAY}])
        cfg = {k: getattr(args, k) for k in ("model", "steps", "seed", "lr", "lr_mem", "r", "alpha", "n_slots",
                                             "recon_weight", "gradient_checkpointing")} | {
            "fingerprint": fingerprint, "generator": GENERATOR_VERSION, "mem_weight_decay": MEM_WEIGHT_DECAY,
            "geometry": gm.geometry()}

        def gist_step(ps: PreparedStep) -> Any:
            return gist_step_loss(gm, ps.ep, ps.m, ps.recon_unit, recon_weight=args.recon_weight,
                                  unit_ids=ps.unit_ids)[0]

        model.train()
        train_info = train_loop(name="gist", run_dir=run_dir, steps=args.steps, params=params, opt=opt,
                                step_fn=gist_step, guard=guard, device=device, args=args, config=cfg, bursts=bursts,
                                prep_fn=lambda s: prepare_gist_step(gm, s, seed=args.seed, count_tokens=count),
                                active=in_burst, idle=idle_acc)
        with _maybe_burst(guard, "save_adapter_final", 0.0, bursts):
            trained = gm.save_adapter(run_dir / "adapter_final.safetensors")
        opt = None
        for p in gm.trainable_parameters():
            p.grad = None

        # ---- soft-prompt abstention control (same step-indexed episodes, raw text)
        g = torch.Generator().manual_seed(args.seed + 1)
        init_ids = torch.randint(0, int(model.config.vocab_size), (SOFT_TOKENS,), generator=g).tolist()
        with _maybe_burst(guard, "soft_init", 0.0, bursts):
            soft = torch.nn.Parameter(gm.embed_ids(init_ids).detach().float().clone())
        sopt = torch.optim.AdamW([soft], lr=args.lr_soft, weight_decay=0.0)
        scfg = {"model": args.model, "steps": args.soft_prompt_steps, "seed": args.seed, "lr": args.lr_soft,
                "gradient_checkpointing": bool(args.gradient_checkpointing), "soft_paired_dead_end": True,
                "fingerprint": fingerprint, "generator": GENERATOR_VERSION}

        def soft_prep(s: int) -> tuple[Episode, list[list[int]]]:
            ep = sample_train(s, seed=args.seed, count_tokens=count)[0]
            return ep, raw_segments(gm, ep)

        soft_info = train_loop(
            name="soft", run_dir=run_dir, steps=args.soft_prompt_steps, params={"soft": soft}, opt=sopt,
            step_fn=lambda prep: soft_prompt_loss(gm, soft, prep[0], segments=prep[1]),
            guard=guard, device=device, args=args, config=scfg, bursts=bursts, prep_fn=soft_prep,
            active=in_burst, idle=idle_acc)
        sopt = None
        soft.grad = None
        model.eval()

        # ---- held-out episodes + banks (encode -> disk -> reload)
        base_eps = [make_episode("heldout", i, seed=args.eval_seed, count_tokens=count) for i in range(args.eval_episodes)]
        items = [variant_of(ep, v, count) for ep in base_eps for v in VARIANTS]
        if episode_names(items, "train"):
            raise AssertionError("held-out episodes contain train names")
        texts = sorted({u for ep in items for u in ep.units})
        bank_dir = run_dir / "eval_banks"
        banks: dict[str, dict[str, GistUnit]] = {}
        for tag, adapter in (("untrained", step0), ("trained", Path(trained["path"]))):
            with _maybe_burst(guard, f"load_adapter_{tag}", 0.0, bursts):
                adapter_sha = gm.load_adapter(adapter)
            enc: list[GistUnit] = []
            _bursted([texts[b:b + 4] for b in range(0, len(texts), 4)],
                     lambda batch: enc.extend(gm.encode_units(batch, keep_bf16=False)),
                     label=f"encode_{tag}", guard=guard, device=device, per_burst=args.eval_items_per_burst,
                     cooldown_s=args.cooldown_s, bursts=bursts, pace_every=1,
                     item_sleep_s=args.encode_item_sleep_ms / 1000.0, active=in_burst, idle=idle_acc)
            save_gist_bank(bank_dir / f"{tag}_m64.safetensors", enc, fingerprint=fingerprint, adapter_sha256=adapter_sha)
            loaded = load_gist_bank(bank_dir / f"{tag}_m64.safetensors", fingerprint=fingerprint,
                                    adapter_sha256=adapter_sha)
            banks[tag] = {gu.unit_key: gu for gu in loaded}
        bank_bytes = {f"m{k}": save_gist_bank(bank_dir / f"trained_m{k}.safetensors", list(banks["trained"].values()),
                                              fingerprint=fingerprint, adapter_sha256=trained["adapter_sha256"],
                                              prefix_k=k)["bytes_per_unit"] for k in M_CHOICES}
        cfgm = model.config
        n_tok = [len(gm.token_ids(t, max_length=256)) for t in texts]
        bytes_info = {
            "gist_bytes_per_unit_on_disk": bank_bytes,
            "gist_m16_bytes_per_unit": bank_bytes["m16"],
            "gist_m16_packed_bytes_formula": banks["trained"][unit_key_for(texts[0])].packed_bytes(16),
            "raw_utf8_bytes_per_unit": round(sum(len(t.encode("utf-8")) for t in texts) / len(texts), 1),
            "raw_tokens_per_unit": round(sum(n_tok) / len(n_tok), 1),
            "raw_tokens_min_max": [min(n_tok), max(n_tok)],
            "l0_2_checkpoint_bytes_per_unit": round(sum(
                l0_checkpoint_bytes(n, l0=2, n_kv_heads=int(cfgm.num_key_value_heads),
                                    head_dim=_head_dim(cfgm),
                                    hidden=int(cfgm.hidden_size)) for n in n_tok) / len(n_tok), 1),
            "note": "gist bytes exceed UTF-8 text bytes; compression is in reader positions and vs KV checkpoints",
        }

        # ---- arms
        emb_cache: dict[str, Any] = {}

        def unit_emb(text: str) -> Any:
            if text not in emb_cache:
                emb_cache[text] = gm.embed_ids(gm.token_ids(text, max_length=256)).detach().float().cpu()
            return emb_cache[text]

        def mean_pool(text: str) -> Any:
            return torch.stack([c.mean(dim=0) for c in torch.tensor_split(unit_emb(text), 16)])

        rand_subsets = rand16_subsets(args.n_slots)
        suffix_cache: dict[str, list[int]] = {}

        def cached_suffix(ep: Episode) -> list[int]:  # tokenize only on a miss (setdefault was eager)
            key = ep.episode_id + ep.variant
            if key not in suffix_cache:
                suffix_cache[key] = gm.token_ids(query_suffix(ep))
            return suffix_cache[key]

        def inputs(arm: str, k: int) -> Any:
            ep = items[k]
            suf = cached_suffix(ep)
            gists = lambda tag: [banks[tag][unit_key_for(u)] for u in ep.units]  # noqa: E731
            if arm == "raw_text":
                return gm.compose_embeds([gm.sink_ids, *raw_segments(gm, ep), suf])
            if arm == "raw_text_soft_prompt":
                return gm.compose_embeds([gm.sink_ids, soft.detach(), *raw_segments(gm, ep), suf])
            if arm == "memory_off":
                return gm.compose_inputs([], suf)
            if arm.startswith("gist_m"):
                return gm.compose_inputs(gists("trained"), suf, prefix_k=int(arm[6:]), use_int8=True)
            if arm == "gist_rand16_of_64":
                idx = rand_subsets[(k // len(VARIANTS)) % RAND_SLOT_SUBSETS]  # shared by an episode's variants
                return gm.compose_inputs(gists("trained"), suf, slot_indices=idx, use_int8=True)
            if arm == "gist_untrained_m16":
                return gm.compose_inputs(gists("untrained"), suf, prefix_k=16, use_int8=True, unit_sep=untrained_sep)
            if arm == "mean_pool_m16":
                return gm.compose_inputs([mean_pool(u) for u in ep.units], suf, prefix_k=16, unit_sep=untrained_sep)
            if arm == "first16_raw_tokens":
                return gm.compose_inputs([unit_emb(u)[:16] for u in ep.units], suf, prefix_k=16, unit_sep=untrained_sep)
            if arm == "gist_swapped_m16":  # hop units' gists replaced by another episode's hop units
                other = items[(k + len(VARIANTS)) % len(items)]
                gl = gists("trained")
                gl[ep.hop1_unit] = banks["trained"][unit_key_for(other.units[other.hop1_unit])]
                if ep.hop2_unit >= 0 and other.hop2_unit >= 0:
                    gl[ep.hop2_unit] = banks["trained"][unit_key_for(other.units[other.hop2_unit])]
                return gm.compose_inputs(gl, suf, prefix_k=16, use_int8=True)
            raise ValueError(arm)

        results: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
        decode_chk = (lambda: guard.checkpoint("decode_chunk")) if guard is not None else None
        for arm in ARMS:
            def one(k: int, arm: str = arm) -> None:
                x = inputs(arm, k)
                ids, dmeta = gm.greedy_decode(x, max_new_tokens=args.max_new_tokens, check_every=4,
                                              checkpoint_fn=decode_chk, return_meta=True)
                out = tok.decode(ids, skip_special_tokens=True)
                strict, clean = grade(out, items[k])
                results[arm].append({"episode": items[k].episode_id, "variant": items[k].variant, "strict": strict,
                                     "clean": clean, "positions": int(x.shape[1]), "text": out,
                                     "gen_tokens": dmeta["generated_tokens"], "stop_reason": dmeta["stop_reason"]})
            with torch.inference_mode():
                _bursted(list(range(len(items))), one, label=f"eval_{arm}", guard=guard, device=device,
                         per_burst=args.eval_items_per_burst, cooldown_s=args.cooldown_s, bursts=bursts,
                         pace_every=1, item_sleep_s=args.eval_item_sleep_ms / 1000.0, active=in_burst, idle=idle_acc)

        # ---- supplemental same-bank paired-query abstention diagnostic (zero extra encoding;
        # identical memory bank queried with answerable `e` vs dead-end `e2` -> "unknown")
        diag_arms = ("raw_text", "raw_text_soft_prompt", "memory_off", PRIMARY, "gist_rand16_of_64", "gist_swapped_m16")
        dead_eps = [dead_end_query_episode(ep) for ep in base_eps]
        paired_diag: dict[str, Any] = {"diagnostic_only": True, "n_episodes": len(base_eps), "arms": {}}
        for arm in diag_arms:
            dead_rows: list[dict[str, Any]] = []

            def one_dead(ei: int, arm: str = arm, out_rows: list[dict[str, Any]] = dead_rows) -> None:
                dep = dead_eps[ei]
                suf = cached_suffix(dep)
                gists = lambda tag: [banks[tag][unit_key_for(u)] for u in dep.units]  # noqa: E731
                if arm == "raw_text":
                    x = gm.compose_embeds([gm.sink_ids, *raw_segments(gm, dep), suf])
                elif arm == "raw_text_soft_prompt":
                    x = gm.compose_embeds([gm.sink_ids, soft.detach(), *raw_segments(gm, dep), suf])
                elif arm == "memory_off":
                    x = gm.compose_inputs([], suf)
                elif arm == PRIMARY:
                    x = gm.compose_inputs(gists("trained"), suf, prefix_k=16, use_int8=True)
                elif arm == "gist_rand16_of_64":
                    x = gm.compose_inputs(gists("trained"), suf, slot_indices=rand_subsets[ei % RAND_SLOT_SUBSETS],
                                          use_int8=True)
                elif arm == "gist_swapped_m16":
                    other = base_eps[(ei + 1) % len(base_eps)]
                    gl = gists("trained")
                    gl[dep.hop1_unit] = banks["trained"][unit_key_for(other.units[other.hop1_unit])]
                    gl[dep.hop2_unit] = banks["trained"][unit_key_for(other.units[other.hop2_unit])]
                    x = gm.compose_inputs(gl, suf, prefix_k=16, use_int8=True)
                else:
                    raise ValueError(arm)
                ids, dmeta = gm.greedy_decode(x, max_new_tokens=args.max_new_tokens, check_every=4,
                                              checkpoint_fn=decode_chk, return_meta=True)
                out = tok.decode(ids, skip_special_tokens=True)
                strict, clean = grade(out, dep)
                out_rows.append({"strict": strict, "clean": clean, "text": out,
                                 "gen_tokens": dmeta["generated_tokens"], "stop_reason": dmeta["stop_reason"]})

            with torch.inference_mode():
                _bursted(list(range(len(dead_eps))), one_dead, label=f"diag_paired_{arm}", guard=guard,
                         device=device, per_burst=args.eval_items_per_burst, cooldown_s=args.cooldown_s,
                         bursts=bursts, pace_every=1, item_sleep_s=args.eval_item_sleep_ms / 1000.0,
                         active=in_burst, idle=idle_acc)
            fac_rows = [results[arm][ei * len(VARIANTS)] for ei in range(len(base_eps))]
            n_ep = max(1, len(base_eps))
            paired_diag["arms"][arm] = {
                "answerable_strict": round(sum(r["strict"] for r in fac_rows) / n_ep, 4),
                "paired_unknown_strict": round(sum(r["strict"] for r in dead_rows) / n_ep, 4),
                "both_correct": round(sum(f["strict"] and u["strict"] for f, u in zip(fac_rows, dead_rows)) / n_ep, 4),
                "fp_unknown_on_answerable": round(sum(_norm(r["text"]) == UNKNOWN for r in fac_rows) / n_ep, 4),
                "fn_unknown_on_unanswerable": round(sum(not r["strict"] for r in dead_rows) / n_ep, 4),
            }

        summ = {a: summarize_arm(r) for a, r in results.items()}
        subsets = {"answerable": ("factual", "swap"), "withdrawn": ("withdrawn",), "all": VARIANTS}
        paired = {a: {name: _paired_clustered(results[PRIMARY], results[a], variants=vs) for name, vs in subsets.items()}
                  for a in ARMS if a != PRIMARY}
        by_sub: dict[int, list[bool]] = {}
        for k, r in enumerate(results["gist_rand16_of_64"]):
            by_sub.setdefault((k // len(VARIANTS)) % RAND_SLOT_SUBSETS, []).append(r["strict"])
        bytes_info["memory_positions"] = {a: _memory_positions(summ, a) for a in ("raw_text", PRIMARY)}
        admissible = args.steps >= 1000 and args.soft_prompt_steps >= 200 and args.eval_episodes >= 64
        receipt = {
            "sprint": "G", "experiment": "gist_memory_fractal", "model": args.model, "run_name": args.run_name,
            "fingerprint": fingerprint[:16], "adapter_sha256": trained["adapter_sha256"][:16],
            "config": {k: v for k, v in vars(args).items() if k not in ("out",)},
            "splits": split_info, "sprint_e_sanity": {k: (len(v) if isinstance(v, list) else v) for k, v in sanity.items()},
            "eval_items": len(items), "train": train_info, "soft_prompt": soft_info, "bytes": bytes_info,
            "sdpa_probe": sdpa_probe, "rand16_slot_subsets": rand_subsets,
            "rand16_by_subset": {str(i): {"strict_all": round(sum(v) / len(v), 4), "n": len(v)}
                                 for i, v in sorted(by_sub.items())},
            "arms": summ, "paired_vs_gist_m16": paired,
            "paired_same_bank_diagnostic": paired_diag,
            "bits": {a: "".join("1" if r["strict"] else "0" for r in results[a]) for a in ARMS},
            "examples": [{"variant": items[k].variant, "target": items[k].answer,
                          **{a: results[a][k]["text"] for a in ("raw_text", "memory_off", PRIMARY)}} for k in range(min(6, len(items)))],
            "bursts": [{"burst": b.get("burst"), "s": b.get("seconds"), "alloc_mib": b.get("peak_cuda_alloc_mib"),
                        "reserved_mib": b.get("peak_cuda_reserved_mib"),
                        "vram_mib": (b.get("telemetry") or {}).get("peak_vram_mib"),
                        "peak_c": (b.get("telemetry") or {}).get("peak_temp_c"),
                        "joules": (b.get("telemetry") or {}).get("est_gpu_joules")} for b in bursts],
            "wall_s": round(time.perf_counter() - t_start, 1),
        }
        receipt["verdict"] = verdict(summ, paired, bytes_info, train_info, admissible,
                                     paired_same_bank_both_correct=paired_diag["arms"][PRIMARY]["both_correct"])
        completed_ok = True
        return receipt
    finally:
        # drop every VRAM-holding reference before empty_cache (rebinding = del for closure cells)
        model = gm = opt = sopt = params = soft = banks = emb_cache = untrained_sep = None  # noqa: F841
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if guard is not None:  # a trip on an otherwise-successful run must raise, never pass silently
            guard.stop(raise_on_trip=completed_ok)


def _write_receipt(res: dict[str, Any], out: Path) -> int:
    def _render(indent: int | None) -> bytes:
        sep = (",", ":") if indent is None else None
        return json.dumps(res, indent=indent, separators=sep, sort_keys=False).encode("utf-8")

    raw = _render(1)
    if len(raw) > RECEIPT_LIMIT:
        for key in ("bursts", "examples", "bits"):
            if len(raw) <= RECEIPT_LIMIT:
                break
            res.pop(key, None)
            raw = _render(1)
    if len(raw) > RECEIPT_LIMIT:
        raw = _render(None)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw)
    return len(raw)


# preset flags: full (admissible) defaults vs `--smoke`; an explicit flag always wins
FULL_PRESET = {"steps": 1000, "soft_prompt_steps": 200, "eval_episodes": 64, "steps_per_burst": 25,
               "eval_items_per_burst": 24, "save_every": 100, "pace_every": 1}
SMOKE_PRESET = {"steps": 40, "soft_prompt_steps": 10, "eval_episodes": 8, "steps_per_burst": 10,
                "eval_items_per_burst": 12, "save_every": 20, "pace_every": 1}


class _PresetParser(argparse.ArgumentParser):
    def parse_known_args(self, args: Any = None, namespace: Any = None) -> Any:
        ns, rest = super().parse_known_args(args, namespace)
        for k, v in (SMOKE_PRESET if ns.smoke else FULL_PRESET).items():
            if getattr(ns, k) is None:
                setattr(ns, k, v)
        if ns.run_name is None:
            ns.run_name = "sprint_g_smoke" if ns.smoke else "sprint_g"
        return ns, rest


def build_parser() -> argparse.ArgumentParser:
    p = _PresetParser(description="Train + evaluate fractal nested-slot gist memory (Sprint G).")
    p.add_argument("--model", choices=MODELS, default="qwen3_4b")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--run-name", default=None, help="default sprint_g (sprint_g_smoke with --smoke)")
    p.add_argument("--smoke", action="store_true", help="bounded verification run (never admissible)")
    p.add_argument("--probe-only", action="store_true", help="run the fused-SDPA preflight probe, print JSON, exit")
    p.add_argument("--raw-oracle-check", action="store_true",
                   help="fast raw_text ceiling qualification (no training; compares raw default vs Answer: prefill)")
    for k in FULL_PRESET:
        p.add_argument(f"--{k.replace('_', '-')}", type=int, default=None,
                       help=f"default {FULL_PRESET[k]} ({SMOKE_PRESET[k]} with --smoke)")
    p.add_argument("--cooldown-s", type=float, default=5.0)
    p.add_argument("--layer-pace-every", type=int, default=4,
                   help="intra-layer CUDA sync/pace every N checkpointed layer calls (0 disables)")
    p.add_argument("--layer-pace-ms", type=float, default=30.0,
                   help="micro-sleep (ms) at each intra-layer pace point to flatten GPU power spikes")
    p.add_argument("--encode-item-sleep-ms", type=float, default=350.0,
                   help="per-batch micro-sleep (ms) during eval gist-bank encoding")
    p.add_argument("--eval-item-sleep-ms", type=float, default=350.0,
                   help="per-item micro-sleep (ms) during eval and paired diagnostic decode")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-seed", type=int, default=20261202)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--n-slots", type=int, default=64)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32.0)
    p.add_argument("--lr", type=float, default=2e-4, help="LoRA learning rate")
    p.add_argument("--lr-mem", type=float, default=1e-3, help="<MEM> queries + projector learning rate")
    p.add_argument("--lr-soft", type=float, default=1e-3)
    p.add_argument("--recon-weight", type=float, default=0.5)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out", type=Path, default=None, help="extra receipt path (receipt.json is always written)")
    return p


def run_raw_oracle_check(args: argparse.Namespace) -> dict[str, Any]:
    """Fast raw-text oracle qualification: compares raw_text (default prompt vs `Answer: ` prefill)
    and memory_off on `args.eval_episodes` with EOS-aware decoding and full outputs, plus WSP
    manifold warm-start before/after cosine telemetry."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from atlas.benchmarks.wsp_checkpoint_joint_pilot import resolve_snapshot
    from atlas.gist import GIST_CODEC, GistMemory, probe_fused_sdpa
    from atlas.gpu_guard import GpuThermalGuard, resolve_nvidia_smi_index
    from atlas.kv_reader import CHAT_SINK_PREFIX, model_fingerprint

    _validate_args(args)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    with _gpu_job_lock(device):
        t0 = time.perf_counter()
        bursts: list[dict[str, Any]] = []
        in_burst = [False]
        idle_acc = [0.0]
        guard = (GpuThermalGuard(gpu_index=resolve_nvidia_smi_index(device.index or 0), max_temp_c=75.0,
                                 soft_temp_c=68.0, resume_temp_c=66.0, max_burst_seconds=MAX_BURST_S, require_ac=True)
                 if device.type == "cuda" else None)
        model = gm = None
        completed_ok = False
        try:
            snap = resolve_snapshot(args.model)
            tok = AutoTokenizer.from_pretrained(str(snap))
            count = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
            sink_ids = tok(CHAT_SINK_PREFIX, add_special_tokens=False)["input_ids"]
            fingerprint = model_fingerprint(snap, sink_ids, codec=GIST_CODEC)
            geo = {}
            if device.type == "cuda":
                mc = AutoConfig.from_pretrained(str(snap))
                geo = {"n_q": int(mc.num_attention_heads), "n_kv": int(mc.num_key_value_heads),
                       "head_dim": _head_dim(mc)}
            with _maybe_burst(guard, "oracle_sdpa_probe", 0.0, bursts, active=in_burst, idle=idle_acc):
                probe = probe_fused_sdpa(device, **geo)
            if not probe["ok"]:
                raise RuntimeError(f"fused SDPA preflight failed: {probe['checks']}")
            with _maybe_burst(guard, "oracle_load", 0.0, bursts, active=in_burst, idle=idle_acc):
                model = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.bfloat16, attn_implementation="sdpa")
                model = model.to(device)
                gm = GistMemory(model, tok, fingerprint=fingerprint, n_slots=args.n_slots, r=args.r,
                                alpha=args.alpha, seed=args.seed)
                model.eval()
            base_eps = [make_episode("heldout", i, seed=args.eval_seed, count_tokens=count)
                        for i in range(args.eval_episodes)]
            items = [variant_of(ep, v, count) for ep in base_eps for v in VARIANTS]
            unit_tok_cache: dict[str, list[int]] = {}
            nl = gm.token_ids("\n")

            def cached_raw_segs(ep: Episode) -> list[list[int]]:
                out_s = []
                for u in ep.units:
                    if u not in unit_tok_cache:
                        unit_tok_cache[u] = gm.token_ids(u, max_length=256) + nl
                    out_s.append(unit_tok_cache[u])
                return out_s

            # Also verify WSP manifold warm-start cosine gain on 16 train units (no heldout leakage)
            train_texts = [u for i in range(2) for u in make_episode("train", i, seed=args.seed, count_tokens=count).units]

            wsp_chk = _make_wsp_chk(guard, device, idle_acc)

            with _maybe_burst(guard, "oracle_wsp_warmstart", args.cooldown_s, bursts, active=in_burst, idle=idle_acc):
                wsp_info = gm.warm_start_manifold(train_texts, batch_size=2, checkpoint_fn=wsp_chk)

            decode_chk = (lambda: guard.checkpoint("decode_chunk")) if guard is not None else None
            arm_specs = (
                ("raw_default", False, ""),
                ("raw_answer_prefix", False, "Answer: "),
                ("memory_off_answer_prefix", True, "Answer: "),
            )
            res_arms: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in arm_specs}
            for name, mem_off, apref in arm_specs:
                def one(k: int, name: str = name, mem_off: bool = mem_off, apref: str = apref) -> None:
                    ep = items[k]
                    suf = gm.token_ids(query_suffix(ep, answer_prefix=apref))
                    if mem_off:
                        x = gm.compose_inputs([], suf)
                    else:
                        x = gm.compose_embeds([gm.sink_ids, *cached_raw_segs(ep), suf])
                    ids, dmeta = gm.greedy_decode(x, max_new_tokens=args.max_new_tokens, check_every=4,
                                                  checkpoint_fn=decode_chk, return_meta=True)
                    out = tok.decode(ids, skip_special_tokens=True)
                    strict, clean = grade(out, ep)
                    res_arms[name].append({
                        "episode": ep.episode_id, "variant": ep.variant, "target": ep.answer,
                        "strict": strict, "clean": clean, "positions": int(x.shape[1]),
                        "gen_tokens": dmeta["generated_tokens"], "stop_reason": dmeta["stop_reason"], "text": out,
                    })
                with torch.inference_mode():
                    _bursted(list(range(len(items))), one, label=f"oracle_{name}", guard=guard, device=device,
                             per_burst=args.eval_items_per_burst, cooldown_s=args.cooldown_s, bursts=bursts,
                             pace_every=1, item_sleep_s=args.eval_item_sleep_ms / 1000.0,
                             active=in_burst, idle=idle_acc)
            summaries = {}
            for name, rows in res_arms.items():
                s = summarize_arm(rows)
                s["mean_gen_tokens"] = round(sum(r["gen_tokens"] for r in rows) / max(1, len(rows)), 2)
                s["eos_rate"] = round(sum(r["stop_reason"] == "eos" for r in rows) / max(1, len(rows)), 4)
                summaries[name] = s
            completed_ok = True
            return {
                "mode": "raw_oracle_check", "model": args.model, "eval_episodes": args.eval_episodes,
                "max_new_tokens": args.max_new_tokens, "wsp_warm_start": wsp_info,
                "arms": summaries,
                "examples": [{
                    "variant": items[k].variant, "target": items[k].answer,
                    **{name: {"text": res_arms[name][k]["text"], "gen_tokens": res_arms[name][k]["gen_tokens"],
                              "stop": res_arms[name][k]["stop_reason"]} for name, _, _ in arm_specs}
                } for k in range(min(6, len(items)))],
                "bursts": [{"burst": b.get("burst"), "s": b.get("seconds"),
                            "peak_c": (b.get("telemetry") or {}).get("peak_temp_c"),
                            "vram_mib": (b.get("telemetry") or {}).get("peak_vram_mib")} for b in bursts],
                "wall_s": round(time.perf_counter() - t0, 1),
            }
        finally:
            model = gm = None  # noqa: F841
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if guard is not None:
                guard.stop(raise_on_trip=completed_ok)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _validate_args(args)
    if args.probe_only:  # no model load; default geometry = Qwen3-4B attention (32 q / 8 kv / 128)
        import torch

        from atlas.gist import probe_fused_sdpa
        from atlas.gpu_guard import GpuThermalGuard, resolve_nvidia_smi_index

        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        with _gpu_job_lock(device):
            guard = (GpuThermalGuard(gpu_index=resolve_nvidia_smi_index(device.index or 0), max_temp_c=74.0,
                                     soft_temp_c=68.0, resume_temp_c=64.0, max_burst_seconds=30.0, require_ac=True)
                     if device.type == "cuda" else None)
            completed_ok = False
            try:
                with _maybe_burst(guard, "probe_only", 0.0, []):
                    probe = probe_fused_sdpa(device)
                completed_ok = True
            finally:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if guard is not None:
                    guard.stop(raise_on_trip=completed_ok)
        print(json.dumps(probe, indent=1))
        return 0 if probe["ok"] else 1
    if args.raw_oracle_check:
        res = run_raw_oracle_check(args)
        out = args.out or (RUNS_DIR / args.run_name / "raw_oracle_check.json")
        _write_receipt(res, out)
        print(json.dumps(res, indent=1))
        return 0
    if args.n_slots != 64:
        raise SystemExit("--n-slots must be 64 (arms slice 8/16/32/64 nested prefixes)")
    try:
        res = run(args)
    except Exception as exc:  # receipt the failure, then re-raise
        res = {"sprint": "G", "error": repr(exc), "traceback": traceback.format_exc()[-4000:]}
        _write_receipt(res, RUNS_DIR / args.run_name / "receipt.json")
        raise
    n = _write_receipt(res, RUNS_DIR / args.run_name / "receipt.json")
    if args.out is not None:
        _write_receipt(dict(res), args.out)
    print(json.dumps({"verdict": res["verdict"], "receipt_bytes": n,
                      "gist_m16": res["arms"][PRIMARY], "raw_text": res["arms"]["raw_text"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
