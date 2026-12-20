"""Checkpoint-only joint pilot: does a layer-l0 checkpoint bank (packed K/V for layers [0, l0)
+ bf16 hidden[l0], deeper layers recomputed at compose time) match the full packed-INT8 bank,
and does joint (global) recompute beat block-local isolation on cross-unit two-hop recall?

Format and decoding follow `wsp_retrieval_head_pilot` (Qwen3 no-think chat format, greedy,
stop at newline). Two diagnostics, neither a grader: `strict` (exact normalized match) and
`clean_factual` (word-boundary gold mention, optional plural s, no opposite answer, no
"unknown"), so full-sentence correct answers are not scored as misses.

Datasets: `cases` (the fixed 10-case continuity set) or `fresh` (10 held-out procedural cases,
seed 20261202, disjoint from CASES, DISTRACTORS and the retrieval-head calibration set).

Launch gates: chat-template string + exact token-ID parity for every layout used (gen 1 both
variants, gen 2 single-case withdrawal, gen 3 full y-withdrawal) and
`NativeKvReader.verify_checkpoint_parity` on the real model.

Banks: two real `KvBankStore`s in a temp dir, `full` (full-depth packed INT8) and `ckpt`
(true checkpoint-only `checkpoint_l0=l0` encodes; layers >= l0 never run), with measured
encode time and on-disk NPZ bytes.

Arms (gen 1, 10 cases x 2 counterfactual variants = 20 rows): raw_text, exact_prefix,
memory_off, full_int8, ckpt_l{l0}_block_local, ckpt_l{l0}_global.
Gen 2 withdraws case 0's y-facts only: case 0 must abstain, cases 1..9 must be unaffected
(strict accuracy + exact agreement with gen-1 variant 0). Gen 3 withdraws every y-fact.
Gens 2/3 run on raw_text, full_int8 and both checkpoint arms; the previous pin must raise
`BankRevokedError` after each withdrawal.

Custody: raw arms run first; the raw text dict is then cleared and both stores reopened.
Every latent burst runs inside `store.read()`, checks the pinned generation before loading,
and commits compose timings only after the read returns cleanly. Each withdrawal checks the
exact surviving unit set and probes every withdrawn unit on the old pin. Stats (strict and
clean_factual): 20-row exact McNemar and an exact 10-case cluster sign-flip test (all 2^10
sign flips of per-case hit differences).

Thermal: GpuThermalGuard <=74/70/65C, AC required, exactly one arm per burst (enforced),
pacing during load, gates, encode (every 2 units), checkpoint compose (every 6 layers) and
after every compose; per-burst peak VRAM and telemetry.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import itertools
import json
from pathlib import Path
import re
import tempfile
import sys
import time
import traceback
from typing import Any, Sequence
import unicodedata

if not __package__:  # direct `python atlas/benchmarks/<file>.py`: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.benchmarks._output_guard import fresh_untracked_output_path, write_text_exclusive
from atlas.benchmarks.compact_arch_bakeoff import HF_HUB, MODEL_SNAPSHOTS
from atlas.benchmarks.native_kv_audit import audit_arm, audit_withdrawn, normalize
from atlas.benchmarks.wsp_retrieval_head_pilot import (
    CAL_SEED,
    CASES,
    DISTRACTORS,
    INSTRUCTION,
    MAX_NEW_TOKENS,
    N_CAL,
    QUERY_TAIL,
    SINK_PREFIX,
    UNKNOWN,
    _burst,
    _parity_gate,
    _suffix,
    _texts,
    _words,
    assert_disjoint,
    layout,
    mcnemar,
    procedural_cases,
)
from atlas.gpu_guard import GpuThermalGuard, cuda_admission
from atlas.kv_reader import BankRevokedError, KvBankStore, NativeKvReader
from atlas.native_generate import generate_from_bank

MODELS = ("qwen3_0.6b", "qwen3_1.7b", "qwen3_4b")
G2_WITHDRAWN = ("y0a", "y0b")
GEN1 = ("0", "1")
GEN_CHARS = 48  # receipt truncation per generation
RECEIPT_LIMIT = 80_000
DATASETS = ("cases", "fresh")
FRESH_SEED = 20261202
N_FRESH = 10
_NON_WORD_RE = re.compile(r"[^\w]+")


def resolve_snapshot(model: str) -> Path:
    if model in MODEL_SNAPSHOTS:
        return MODEL_SNAPSHOTS[model]
    if model == "qwen3_4b":
        snaps = sorted(p for p in (HF_HUB / "models--Qwen--Qwen3-4B/snapshots").glob("*") if (p / "config.json").is_file())
        if not snaps:
            raise FileNotFoundError("no local Qwen3-4B snapshot")
        return snaps[-1]
    raise ValueError(f"unsupported model {model!r}; allowed: {MODELS}")


def arm_names(l0: int) -> tuple[str, ...]:
    return ("raw_text", "exact_prefix", "memory_off", "full_int8", f"ckpt_l{l0}_block_local", f"ckpt_l{l0}_global")


def phase_layout(scope: str, n_cases: int, phase: str, case: int) -> list[str]:
    """Unit order for one phase: gen-1 variant "0"/"1", "g2" (case 0's y-facts withdrawn from
    the variant-0 layout), or "g3" (every y-fact withdrawn)."""
    if phase in GEN1:
        return layout(scope, n_cases, int(phase), case)
    if phase == "g2":
        return [u for u in layout(scope, n_cases, 0, case) if u not in G2_WITHDRAWN]
    if phase == "g3":
        return layout(scope, n_cases, None, case)
    raise ValueError(f"unknown phase {phase!r}")


def cluster_sign_flip(hits_a: Sequence[bool], hits_b: Sequence[bool], n_cases: int) -> dict[str, Any]:
    """Exact two-sided paired sign-flip test over case clusters.

    hits are ordered (variant 0 cases..., variant 1 cases...); s[i] in {0, 1, 2} is the strict
    hits on case i across both variants. Enumerates all 2^n sign flips of d_i = s_a[i] - s_b[i].
    """
    if len(hits_a) != 2 * n_cases or len(hits_b) != 2 * n_cases or not 1 <= n_cases <= 20:
        raise ValueError("need 2 * n_cases paired outcomes with 1 <= n_cases <= 20")
    d = [(int(hits_a[i]) + int(hits_a[n_cases + i])) - (int(hits_b[i]) + int(hits_b[n_cases + i])) for i in range(n_cases)]
    obs = abs(sum(d))
    extreme = sum(abs(sum(e * x for e, x in zip(signs, d))) >= obs for signs in itertools.product((1, -1), repeat=n_cases))
    total = 2**n_cases
    return {"extreme": int(extreme), "total": total, "p_exact": extreme / total, "p": round(extreme / total, 4),
            "sum_diff": sum(d), "per_case_diff": d, "n_clusters": n_cases}


def _clean_norm(s: str) -> str:
    """Lowercase, drop markdown bold, turn punctuation into spaces, collapse whitespace."""
    s = unicodedata.normalize("NFKC", s).casefold().replace("**", " ")
    return " ".join(_NON_WORD_RE.sub(" ", s).split())


def _mentions(text: str, answer: str) -> bool:
    """Word-boundary mention of `answer` in already-normalized `text`; answers whose singular core
    has >= 4 chars match with or without a trailing plural s (friday / fridays)."""
    a = _clean_norm(answer)
    if not a:
        return False
    core = a[:-1] if a.endswith("s") and len(a) >= 5 else a
    tail = "s?" if len(core) >= 4 else ""
    return re.search(rf"(?<!\w){re.escape(core)}{tail}(?!\w)", text) is not None


def clean_factual_match(gen: str, gold: str, opposite: str) -> bool:
    """Gold mentioned, the counterfactual opposite not mentioned, and no "unknown" hedge."""
    text = _clean_norm(gen)
    return _mentions(text, gold) and not _mentions(text, opposite) and not _mentions(text, "unknown")


def clean_factual_summary(hits: Sequence[bool], n_cases: int) -> dict[str, Any]:
    """hits ordered (variant 0 cases..., variant 1 cases...), as for `cluster_sign_flip`."""
    if len(hits) != 2 * n_cases:
        raise ValueError("need 2 * n_cases outcomes")
    per_case = [int(hits[i]) + int(hits[n_cases + i]) for i in range(n_cases)]
    return {"correct": sum(per_case), "denominator": 2 * n_cases, "both_variants_correct": sum(p == 2 for p in per_case),
            "pair_denominator": n_cases, "per_case_hits": per_case}


def fresh_cases() -> tuple[Any, ...]:
    """N_FRESH held-out procedural cases, disjoint from CASES, DISTRACTORS and the retrieval-head
    calibration set (`procedural_cases(N_CAL, CAL_SEED, ...)` as built by that pilot)."""
    base = _words(CASES) | _words([DISTRACTORS])
    cal = procedural_cases(N_CAL, CAL_SEED, base)
    fresh = procedural_cases(N_FRESH, FRESH_SEED, base | _words(cal))
    assert_disjoint(fresh, list(CASES) + list(cal) + [DISTRACTORS])
    return fresh


def _g2_parity(reader: NativeKvReader, texts: dict[str, str], cases: Sequence[Any], scope: str) -> dict[str, Any]:
    """`_parity_gate` checks for the gen-2 (single-case withdrawal) layouts."""
    tok = reader.tokenizer
    sink = reader.sink_ids[0].tolist()
    checked = string_ok = ids_ok = 0
    for i, case in enumerate(cases):
        ids = phase_layout(scope, len(cases), "g2", i)
        mem = "".join(f"- {texts[u]}\n" for u in ids)
        raw = SINK_PREFIX + mem + _suffix(case[3])
        tmpl = tok.apply_chat_template(
            [{"role": "user", "content": mem + f"Question: {case[3]}\n{INSTRUCTION}"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        cat = list(sink)
        for u in ids:
            cat += reader._unit_ids(texts[u], 256)[0, reader.sink_len:].tolist()
        cat += tok.encode(_suffix(case[3]), add_special_tokens=False)
        checked += 1
        string_ok += tmpl == raw
        ids_ok += tok.encode(raw, add_special_tokens=True) == cat
    return {"layouts": checked, "template_string_match": string_ok, "token_id_match": ids_ok,
            "passed": string_ok == ids_ok == checked}


def _clip(gens: dict[str, list[str]]) -> dict[str, list[str]]:
    return {k: [g[:GEN_CHARS] for g in v] for k, v in gens.items()}


def run_pilot(
    model: str,
    *,
    scope: str = "corpus",
    dataset: str = "cases",
    l0: int = 2,
    arms: Sequence[str] | None = None,
    arms_per_burst: int = 1,
    max_burst_s: float = 480.0,
    cooldown_s: float = 5.0,
    max_temp_c: float = 74.0,
) -> dict[str, Any]:
    import torch

    if int(arms_per_burst) != 1:
        raise ValueError("arms_per_burst must be 1 for thermal safety")
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; allowed: {DATASETS}")
    snap = resolve_snapshot(model)
    if not snap.exists():
        raise FileNotFoundError(f"Local snapshot missing: {snap}")
    device = "cuda:0"
    cases = CASES if dataset == "cases" else fresh_cases()
    n_cases = len(cases)
    answers = [(c[4], c[5]) for c in cases]
    all_arms = arm_names(l0)
    ck_bl, ck_gl = all_arms[4], all_arms[5]
    selected = list(all_arms) if not arms else [a for a in all_arms if a in set(arms)]
    unknown_arms = sorted(set(arms or ()) - set(all_arms))
    if unknown_arms or not selected:
        raise ValueError(f"unknown or empty arm selection {unknown_arms or list(arms or ())}; allowed: {all_arms}")
    withdraw_arms = [a for a in selected if a in ("raw_text", "full_int8", ck_bl, ck_gl)]
    latent = [a for a in selected if a in ("full_int8", ck_bl, ck_gl)]

    tmp_ctx = tempfile.TemporaryDirectory(prefix="wsp_ckpt_joint_")
    roots = {"full": Path(tmp_ctx.name) / "full", "ckpt": Path(tmp_ctx.name) / "ckpt"}
    bursts: list[dict[str, Any]] = []
    reader: NativeKvReader | None = None
    failed: BaseException | None = None
    t0 = time.perf_counter()

    def pace(label: str) -> None:
        guard.pace(sleep_s=1.0, duty_sleep_s=0.08)
        guard.checkpoint(label)

    def gen(bank: Any, prompt: str) -> str:
        return generate_from_bank(reader, bank, prompt, max_new_tokens=MAX_NEW_TOKENS, stop_at_newline=True,
                                  checkpoint_fn=pace)["text"]

    with contextlib.ExitStack() as stack:  # exclusive GPU lease, held through teardown (released last)
        guard = GpuThermalGuard(
            gpu_index=stack.enter_context(cuda_admission(device)), max_temp_c=min(float(max_temp_c), 74.0),
            soft_temp_c=70.0, resume_temp_c=65.0, max_burst_seconds=max_burst_s, require_ac=True,
        )
        admission = stack.pop_all()

    # CUDA-holding locals of THIS (executing) frame: traceback.clear_frames cannot clear it, so `finally`
    # drops them explicitly before the GPU lease is released.
    u = bank = None
    try:
        raw_texts: dict[str, str] | None = _texts(cases)
        raw_texts.update({f"d{j}": d for j, d in enumerate(DISTRACTORS)})
        report: dict[str, Any] = {
            "model": model, "checkpoint": snap.name, "scope": scope, "l0": l0, "n_cases": n_cases,
            "dataset": dataset, "dataset_seed": None if dataset == "cases" else FRESH_SEED,
            "grading": {"strict": "exact normalized match",
                        "clean_factual": "word-boundary gold (optional plural s), no opposite, no unknown"},
            "max_new_tokens": MAX_NEW_TOKENS, "stop_at_newline": True, "sink_prefix": SINK_PREFIX,
            "query_tail": QUERY_TAIL, "instruction": INSTRUCTION, "arms": selected,
            "withdrawal_arms": withdraw_arms, "gen2_withdrawn": list(G2_WITHDRAWN),
        }

        # ---- setup: load + launch gates
        with _burst(guard, "setup_gates", cooldown_s, bursts):
            guard.checkpoint("before_load")
            reader = NativeKvReader(snap, device=device, sink_prefix=SINK_PREFIX)
            guard.checkpoint("after_load")
            parity = _parity_gate(reader, raw_texts, cases, (scope,))
            parity_g2 = _g2_parity(reader, raw_texts, cases, scope)
            ckpt_gate = reader.verify_checkpoint_parity([cases[0][0], cases[0][1], DISTRACTORS[0]], cases[0][3], l0=l0,
                                                        checkpoint_fn=pace)
            report["launch_gates"] = {"chat_token_parity": parity, "chat_token_parity_gen2": parity_g2,
                                      "checkpoint": ckpt_gate}
            gates_ok = (parity["passed"] and parity_g2["passed"] and ckpt_gate["passed"]
                        and ckpt_gate["global_vs_refreshed_top1_match"]
                        and ckpt_gate["global_vs_refreshed_logit_max_abs_diff"] <= 0.75)
            if not gates_ok:
                raise RuntimeError(f"Launch gates FAILED: {report['launch_gates']}")

        # ---- encode once into both stores (timed with device sync, pacing excluded)
        with _burst(guard, "encode", cooldown_s, bursts):
            stores = {k: KvBankStore(r, fingerprint=reader.fingerprint) for k, r in roots.items()}
            entries: dict[str, dict[str, Any]] = {"full": {}, "ckpt": {}}
            enc_s = {"full": 0.0, "ckpt": 0.0}
            total_slots = 0
            for n_u, (uid, text) in enumerate(raw_texts.items()):
                if n_u % 2 == 0:
                    pace(f"encode_{uid}")
                src = hashlib.sha256(text.encode("utf-8")).hexdigest()
                for kind, kw in (("full", {}), ("ckpt", {"checkpoint_l0": l0})):
                    torch.cuda.synchronize()
                    t_e = time.perf_counter()
                    u = reader.encode_unit(text, unit_key=uid, keep_bf16=False, **kw)
                    torch.cuda.synchronize()
                    enc_s[kind] += time.perf_counter() - t_e
                    if kind == "full":
                        total_slots += u.n_slots
                    entries[kind][uid] = stores[kind].put(u, source_id=uid, source_sha256=src)
                    del u
            pins = {k: stores[k].publish(stores[k].head(), upserts=entries[k], epoch_id=1) for k in stores}
            npz = {k: sum((roots[k] / e.npz_file).stat().st_size for e in entries[k].values()) for k in stores}
            report["bank"] = {
                "units": len(entries["full"]), "total_slots": total_slots,
                "generation": {k: p.generation for k, p in pins.items()},
                "full_encode_s": round(enc_s["full"], 4), "ckpt_encode_s": round(enc_s["ckpt"], 4),
                "encode_speedup": round(enc_s["full"] / max(enc_s["ckpt"], 1e-9), 3),
                "full_npz_bytes": npz["full"], "ckpt_npz_bytes": npz["ckpt"],
                "disk_compression_ratio": round(npz["full"] / npz["ckpt"], 4),
                "bytes_per_slot_full": round(npz["full"] / total_slots, 1),
                "bytes_per_slot_ckpt": round(npz["ckpt"] / total_slots, 1),
                "bytes_per_slot_full_tensor": reader.bytes_per_slot_int8_packed,
                "bytes_per_slot_ckpt_tensor": l0 * reader.n_kv_heads * (reader.head_dim + 2) * 2 + 2 * reader.hidden_size,
            }
            y_all = sorted(u for u in entries["full"] if u.startswith("y"))
            del stores, pins, entries

        # ---- raw arms (need raw text)
        rows: dict[str, dict[str, list[str]]] = {}
        if "memory_off" in selected:
            with _burst(guard, "raw_memory_off", cooldown_s, bursts):
                off = []
                for i, case in enumerate(cases):
                    pace(f"off_c{i}")
                    off.append(gen(None, SINK_PREFIX + _suffix(case[3])))
            rows["memory_off"] = {"0": off, "1": off}
        for arm in ("raw_text", "exact_prefix"):
            if arm not in selected:
                continue
            phases = GEN1 + (("g2", "g3") if arm in withdraw_arms else ())
            with _burst(guard, f"raw_{arm}", cooldown_s, bursts):
                per: dict[str, list[str]] = {}
                for ph in phases:
                    out, built, bank = [], None, None
                    for i, case in enumerate(cases):
                        pace(f"raw_{arm}_{ph}_c{i}")
                        ids = tuple(phase_layout(scope, n_cases, ph, i))
                        if arm == "raw_text":
                            out.append(gen(None, SINK_PREFIX + "".join(f"- {raw_texts[u]}\n" for u in ids) + _suffix(case[3])))
                            continue
                        if ids != built:
                            bank = None
                            bank = reader.exact_prefix_bank([raw_texts[u] for u in ids])
                            built = ids
                        out.append(gen(bank, _suffix(case[3])))
                    bank = None
                    per[ph] = out
                rows[arm] = per

        # ---- clear raw text; reopen stores; latent arms run inside store.read()
        raw_texts.clear()
        raw_texts = None
        stores = {k: KvBankStore(r, fingerprint=reader.fingerprint) for k, r in roots.items()}
        store_of = {"full_int8": "full", ck_bl: "ckpt", ck_gl: "ckpt"}
        compose_s: dict[str, list[float]] = {}

        def compose(name: str, us: list[Any]) -> tuple[Any, float]:
            """Composed bank + seconds spent inside thermal pacing (excluded from compose timing)."""
            if name == "full_int8":
                return reader.compose_bank(us, use_packed_int8=True), 0.0
            paced_s = 0.0

            def timed_pace(label: str) -> None:
                nonlocal paced_s
                torch.cuda.synchronize()  # queued kernels finish first, so the rest is truly idle
                t_p = time.perf_counter()
                pace(label)
                paced_s += time.perf_counter() - t_p

            bank = reader.compose_bank_from_checkpoint(us, l0=l0, block_local=name == ck_bl, use_packed_int8=True,
                                                       checkpoint_fn=timed_pace)[0]
            return bank, paced_s

        def run_arm(bp: Any, name: str, phases: Sequence[str],
                    want_gen: int) -> tuple[int, dict[str, list[str]], list[float]]:
            """Pure pinned callback: all output (generations, compose timings) is returned, never
            accumulated, so a `store.read()` retry leaves no side effects."""
            if bp.generation != want_gen:
                raise RuntimeError(f"{name}: pinned generation {bp.generation} != expected {want_gen} (fail closed)")
            units: dict[str, Any] = {}
            bank: Any = None
            local_compose_s: list[float] = []
            try:
                units = dict(zip(bp.unit_ids, bp.load(list(bp.unit_ids), device=device, geometry=reader.geometry)))
                per: dict[str, list[str]] = {}
                for ph in phases:
                    out, built = [], None
                    for i, case in enumerate(cases):
                        pace(f"{name}_{ph}_c{i}")
                        ids = tuple(phase_layout(scope, n_cases, ph, i))
                        if ids != built:  # corpus scope: one bank per phase, not per case
                            bank = None
                            torch.cuda.synchronize()
                            t_c = time.perf_counter()
                            bank, paced_s = compose(name, [units[u] for u in ids])
                            torch.cuda.synchronize()
                            local_compose_s.append(time.perf_counter() - t_c - paced_s)
                            built = ids
                            pace(f"{name}_{ph}_after_compose")
                        out.append(gen(bank, _suffix(case[3])))
                    bank = None
                    per[ph] = out
                return bp.generation, per, local_compose_s
            finally:
                bank = None
                units.clear()

        def latent_pass(names: Sequence[str], phases: Sequence[str], want_gen: int, tag: str) -> None:
            for g_i, name in enumerate(names):  # exactly one arm per thermal burst
                with _burst(guard, f"{tag}_g{g_i}", cooldown_s, bursts):
                    read = stores[store_of[name]].read(lambda bp, name=name: run_arm(bp, name, phases, want_gen))
                    if read.partial or read.value is None or read.value[0] != want_gen:
                        raise RuntimeError(f"bank read churned or wrong generation in {tag}/{name} (fail closed)")
                    _, per, local_compose_s = read.value
                    rows.setdefault(name, {}).update(per)
                    compose_s.setdefault(name, []).extend(local_compose_s)

        def withdraw(unit_ids: Sequence[str], reason: str) -> dict[str, Any]:
            """Withdraw from both stores: the new pin holds exactly the surviving set and the previous
            pin raises BankRevokedError for EVERY withdrawn unit."""
            out: dict[str, Any] = {}
            for k, store in stores.items():
                old = store.head()
                absent = sorted(set(unit_ids) - set(old.unit_ids))
                if absent:
                    raise RuntimeError(f"{k}: withdrawal targets not in generation {old.generation}: {absent}")
                expected = set(old.unit_ids) - set(unit_ids)
                new = store.withdraw(old, unit_ids, reason=reason)
                if set(new.unit_ids) != expected:
                    raise RuntimeError(f"{k}: surviving units after withdrawal differ from expected: "
                                       f"extra={sorted(set(new.unit_ids) - expected)} "
                                       f"missing={sorted(expected - set(new.unit_ids))}")
                for uid in unit_ids:
                    try:
                        old.load([uid], device="cpu")
                    except BankRevokedError:
                        continue
                    raise RuntimeError(f"withdrawn unit {uid!r} still loadable from the old {k} pin")
                out[k] = {"from_generation": old.generation, "to_generation": new.generation,
                          "old_pin_raises_BankRevokedError": True, "withdrawn_probed": len(unit_ids),
                          "surviving_set_exact": True, "units_after": len(new.unit_ids)}
            return out

        gen1 = stores["full"].head().generation
        if stores["ckpt"].head().generation != gen1:
            raise RuntimeError("stores disagree on generation 1")
        latent_pass(latent, GEN1, gen1, "gen1")
        custody: dict[str, Any] = {"zero_raw_text_replay": True, "generation_1": gen1}
        custody["gen2_selective"] = withdraw(G2_WITHDRAWN, "checkpoint pilot: case-0 withdrawal")
        latent_pass([a for a in latent if a in withdraw_arms], ("g2",), gen1 + 1, "gen2")
        custody["gen3_full"] = withdraw([u for u in y_all if u not in G2_WITHDRAWN], "checkpoint pilot: full y withdrawal")
        latent_pass([a for a in latent if a in withdraw_arms], ("g3",), gen1 + 2, "gen3")
        report["custody"] = custody

        # ---- strict + clean_factual audit, withdrawal, non-interference, paired stats
        def gold(i: int, v: str) -> str:
            return answers[i][(i + int(v)) % 2]

        def clean(g: str, i: int, v: str) -> bool:
            return clean_factual_match(g, gold(i, v), answers[i][(i + int(v) + 1) % 2])

        def hits(name: str, mode: str) -> list[bool]:
            per = rows[name]
            if mode == "strict":
                return [normalize(per[v][i]) == normalize(gold(i, v)) for v in GEN1 for i in range(n_cases)]
            return [clean(per[v][i], i, v) for v in GEN1 for i in range(n_cases)]

        arms_out: dict[str, Any] = {}
        for name in selected:
            per = rows[name]
            audit_rows = {v: [{"case": i, "gen": g, "gen_correct": gold(i, v).strip().lower() in g.lower()}
                              for i, g in enumerate(per[v])] for v in GEN1}
            entry: dict[str, Any] = {"strict": audit_arm(audit_rows, answers),
                                     "clean_factual": clean_factual_summary(hits(name, "clean_factual"), n_cases)}
            if "g2" in per:
                g2 = per["g2"]
                untouched = range(1, n_cases)
                entry["g2"] = {
                    "case0_withdrawn": audit_withdrawn([{"case": 0, "gen": g2[0]}], answers[:1], unknown=UNKNOWN),
                    "untouched_strict": sum(normalize(g2[i]) == normalize(gold(i, "0")) for i in untouched),
                    "untouched_gen1_v0_strict": sum(normalize(per["0"][i]) == normalize(gold(i, "0")) for i in untouched),
                    "untouched_agree_with_gen1_v0": sum(normalize(g2[i]) == normalize(per["0"][i]) for i in untouched),
                    "untouched_clean_factual": sum(clean(g2[i], i, "0") for i in untouched),
                    "untouched_gen1_v0_clean_factual": sum(clean(per["0"][i], i, "0") for i in untouched),
                    "untouched_per_case_agree": [clean(g2[i], i, "0") == clean(per["0"][i], i, "0") for i in untouched],
                    "untouched_denominator": n_cases - 1,
                }
            if "g3" in per:
                entry["g3"] = audit_withdrawn([{"case": i, "gen": g} for i, g in enumerate(per["g3"])], answers,
                                              unknown=UNKNOWN)
            if name in compose_s:
                entry["compose_s_mean"] = round(sum(compose_s[name]) / len(compose_s[name]), 4)
            entry["gens"] = _clip(per)
            arms_out[name] = entry
        stats = {}
        for a, b in ((ck_gl, ck_bl), (ck_gl, "full_int8"), (ck_gl, "raw_text"), ("full_int8", "raw_text")):
            if a in rows and b in rows:
                stats[f"{a}|{b}"] = {}
                for mode in ("strict", "clean_factual"):
                    ha, hb = hits(a, mode), hits(b, mode)
                    stats[f"{a}|{b}"][mode] = {"mcnemar": mcnemar(ha, hb),
                                               "cluster_sign_flip": cluster_sign_flip(ha, hb, n_cases)}
        report["results"] = arms_out
        report["paired_stats"] = stats
        report["bursts"] = bursts
        report["wall_seconds"] = round(time.perf_counter() - t0, 2)
        return report
    except BaseException as exc:
        failed = exc
        raise
    finally:
        try:
            try:
                u = bank = None
                if failed is not None:
                    cur: BaseException | None = failed
                    seen: set[int] = set()
                    while cur is not None and id(cur) not in seen:
                        seen.add(id(cur))
                        if cur.__traceback__ is not None:
                            traceback.clear_frames(cur.__traceback__)
                        cur = cur.__cause__ or cur.__context__
                if reader is not None:
                    reader.close()
            finally:
                reader = None
                gc.collect()
                with contextlib.suppress(Exception):
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        finally:
            try:
                guard.stop()
            finally:
                admission.close()
                with contextlib.suppress(OSError):
                    tmp_ctx.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--scope", default="corpus", choices=("corpus", "oracle"))
    parser.add_argument("--dataset", default="cases", choices=DATASETS,
                        help="cases = fixed continuity set; fresh = 10 held-out procedural cases")
    parser.add_argument("--l0", type=int, default=2)
    parser.add_argument("--arms", type=str, default="", help="Optional comma-separated subset of arms")
    parser.add_argument("--arms-per-burst", type=int, default=1, help="Must be 1 (thermal safety)")
    parser.add_argument("--max-burst-s", type=float, default=480.0)
    parser.add_argument("--cooldown-s", type=float, default=5.0, help="Rest between thermal bursts")
    parser.add_argument("--max-temp-c", type=float, default=74.0, help="Hard abort temperature (capped at 74C)")
    parser.add_argument("--out", type=Path, required=True,
                        help="Fresh receipt path (must not exist; never under tracked atlas/benchmarks/results/)")
    args = parser.parse_args()
    if args.l0 < 1:
        parser.error("--l0 must be >= 1")
    if args.arms_per_burst != 1:
        parser.error("--arms-per-burst must be 1 for thermal safety")
    out = fresh_untracked_output_path(args.out)
    sel = [a.strip() for a in args.arms.split(",") if a.strip()] or None
    res = run_pilot(args.model, scope=args.scope, dataset=args.dataset, l0=args.l0, arms=sel,
                    arms_per_burst=args.arms_per_burst, max_burst_s=args.max_burst_s, cooldown_s=args.cooldown_s,
                    max_temp_c=args.max_temp_c)
    blob = json.dumps(res, separators=(",", ":"))
    write_text_exclusive(out, blob)
    print(blob)
    print(f"\n# receipt {len(blob.encode('utf-8'))} bytes -> {out}")
    if len(blob.encode("utf-8")) >= RECEIPT_LIMIT:
        print(f"# WARNING: receipt exceeds {RECEIPT_LIMIT} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
