"""WSP retrieval-head pilot: which (layer, kv_head) channels and which memory slots carry
cross-unit reads from a composed native KV bank, under the exact Qwen3 no-think chat format?

Format: sink = chat user header; each unit = "- fact\\n" inside the user turn; query suffix =
question + instruction + assistant/no-think tail. A launch gate checks string equality with
`apply_chat_template(enable_thinking=False)` and exact token-ID parity of sink + units + suffix
for EVERY layout used. Decoding: greedy, max_new_tokens=24, stop_at_newline=True.

Mechanistic profiling: on a separate-seed procedural calibration set (asserted disjoint from
every eval name and answer), score each (layer, kv_head) by the teacher-forced attention mass
from answer-token positions onto the answer-bearing unit's slots (Wu et al.-style retrieval
heads, measured exactly via Qwen3 q/k recomputation).

Pre-registered arms (memory hidden by `NativeKvReader.kv_mask`, never by deleting slots):
raw_text, exact_prefix, memory_off, full_int8; retrieval heads top {50, 25, 12.5}% with
layer-matched random heads (3 seeds), lowest-ranked anti-control, and whole-layer pruning;
slots top-50%/unit by attn_received vs value_norm vs random; top-25% heads x attn_received
slots; ckpt_l2_r1 (latent CacheBlend-lite full refresh from layer 2); latent_steps=2
feedback vs pause. Each arm: both counterfactual variants (20 rows) + one withdrawal pass
(10 rows, truth = "unknown") per scope.

Custody: units are encoded once into a `KvBankStore` generation 1; raw-text arms run before
the raw dict is cleared and the store reopened. Every latent burst runs entirely inside
`store.read()` (stale output is never published). Withdrawal of every y-fact publishes
generation 2; the old pin must then raise `BankRevokedError`.

Thermal: GpuThermalGuard 74/70/65C, AC required, separate bursts, per-burst peak
`max_memory_allocated()`. Exact normalized match is a conservative diagnostic, not a grader.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import sys
import time
import traceback
from typing import Any, Sequence

if not __package__:  # direct `python atlas/benchmarks/<file>.py`: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.benchmarks._output_guard import fresh_untracked_output_path, write_text_exclusive
from atlas.benchmarks.compact_arch_bakeoff import MODEL_SNAPSHOTS
from atlas.benchmarks.native_kv_audit import audit_arm, audit_withdrawn, normalize
from atlas.benchmarks.native_kv_corpus_pilot import CASES, DISTRACTORS, _burst, _variant_y
from atlas.gpu_guard import GpuThermalGuard, cuda_admission
from atlas.kv_reader import (
    BankRevokedError,
    KvBankStore,
    NativeKvReader,
    _extract_cache_layer_kv,
    _unpack_int8,
    value_norm_salience,
)
from atlas.native_generate import generate_from_bank

SINK_PREFIX = "<|im_start|>user\n"
INSTRUCTION = "Answer with only the short answer from memory, or unknown if memory does not say."
QUERY_TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
UNKNOWN = ("unknown",)
MAX_NEW_TOKENS = 24
HEAD_FRACS = (0.5, 0.25, 0.125)
RANDOM_SEEDS = (0, 1, 2)
SLOT_FRAC = 0.5
COMBINED_HEAD_FRAC = 0.25
CKPT_L0 = 2
N_CAL = 16
CAL_SEED = 7919
EXTRA_SEED = 104729
LAYOUT_SEED = 1009

_SYL = ("ka", "lor", "ven", "mi", "dra", "sel", "tor", "qui", "bel", "nar", "os", "fen",
        "ru", "zal", "pim", "eth", "gor", "ul", "vas", "hen", "tib", "cor", "yas", "mun")
_TEMPLATES = (
    ("The {e} service is maintained by {b}.", "{b} is based in the {a} office.",
     "In which office is the maintainer of the {e} service based?"),
    ("Contract {e} was signed by the firm {b}.", "The firm {b} is registered in {a}.",
     "Where is the firm that signed contract {e} registered?"),
    ("Project {e} is led by {b}.", "{b} reports to {a}.",
     "Who does the leader of project {e} report to?"),
    ("The device {e} uses the component {b}.", "The component {b} is made in {a}.",
     "Where is the component used by the device {e} made?"),
)

Case = tuple[str, str, str, str, str, str]  # (x, y_a, y_b, question, ans_a, ans_b)


# --------------------------------------------------------------------------- data


def _words(cases: Sequence[Case]) -> set[str]:
    return {w.strip(".,?").lower() for c in cases for t in c for w in t.split()}


def procedural_cases(n: int, seed: int, banned: set[str]) -> tuple[Case, ...]:
    """Invented two-hop cases; every generated name is new and absent from `banned`."""
    rng = random.Random(seed)
    used = set(banned)

    def name(parts: int) -> str:
        while True:
            s = "".join(rng.choice(_SYL) for _ in range(parts)).capitalize()
            if s.lower() not in used:
                used.add(s.lower())
                return s

    out = []
    for i in range(n):
        x_t, y_t, q_t = _TEMPLATES[i % len(_TEMPLATES)]
        e, b = name(3), f"{name(2)} {name(2)}"
        a_a, a_b = name(3), name(3)
        out.append((x_t.format(e=e, b=b), y_t.format(b=b, a=a_a), y_t.format(b=b, a=a_b),
                    q_t.format(e=e), f" {a_a}", f" {a_b}"))
    return tuple(out)


def assert_disjoint(cal: Sequence[Case], evals: Sequence[Case]) -> None:
    """Zero eval leakage: no calibration name/answer word occurs in any eval text, and vice versa."""
    template = {w.strip(".,?{}").lower() for tpl in _TEMPLATES for t in tpl for w in t.split()}
    cal_names = _words(cal) - template
    eval_names = _words(evals) - template
    if cal_names & eval_names:
        raise RuntimeError(f"calibration/eval leakage: {sorted(cal_names & eval_names)[:8]}")


def _texts(cases: Sequence[Case], prefix: str = "") -> dict[str, str]:
    out = {}
    for i, (x, ya, yb, *_r) in enumerate(cases):
        out[f"{prefix}x{i}"], out[f"{prefix}y{i}a"], out[f"{prefix}y{i}b"] = x, ya, yb
    return out


def _suffix(question: str) -> str:
    return f"Question: {question}\n{INSTRUCTION}{QUERY_TAIL}"


def corpus_layout(n_cases: int, variant: int, *, withdrawn: bool = False) -> list[str]:
    """Fixed slot order across variants; withdrawal drops every y-fact and keeps the order."""
    ids = [f"x{i}" for i in range(n_cases)] + [f"y{i}{_variant_y(i, variant)}" for i in range(n_cases)]
    ids += [f"d{j}" for j in range(len(DISTRACTORS))]
    random.Random(LAYOUT_SEED).shuffle(ids)
    return [u for u in ids if not (withdrawn and u.startswith("y"))]


def layout(scope: str, n_cases: int, variant: int | None, case: int) -> list[str]:
    """variant None = withdrawal pass (generation 2)."""
    if scope == "corpus":
        return corpus_layout(n_cases, variant or 0, withdrawn=variant is None)
    return [f"x{case}"] + ([] if variant is None else [f"y{case}{_variant_y(case, variant)}"])


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar on paired outcomes (b = a right & b wrong, c = reverse)."""
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    n = n10 + n01
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n10, n01) + 1)) / 2**n)
    return {"b": n10, "c": n01, "p": round(p, 4)}


# --------------------------------------------------------------------------- arms


def _tag(f: float) -> str:
    return f"{f * 100:g}"


def arm_specs() -> list[tuple[str, dict[str, Any]]]:
    arms: list[tuple[str, dict[str, Any]]] = [("full_int8", {})]
    for f in HEAD_FRACS:
        arms.append((f"heads_top_{_tag(f)}", {"heads": ("top", f)}))
        arms += [(f"heads_rand{s}_{_tag(f)}", {"heads": ("rand", f, s)}) for s in RANDOM_SEEDS]
        arms.append((f"heads_anti_{_tag(f)}", {"heads": ("anti", f)}))
        arms.append((f"layers_top_{_tag(f)}", {"heads": ("layers", f)}))
    arms += [(f"slots_{s}", {"slots": s}) for s in ("attn_received", "value_norm", "random")]
    arms.append((f"heads_top_{_tag(COMBINED_HEAD_FRAC)}_x_slots_attn",
                 {"heads": ("top", COMBINED_HEAD_FRAC), "slots": "attn_received"}))
    arms.append((f"blend_kv_l{CKPT_L0}_r0.15", {"refresh_r": 0.15}))
    arms.append((f"ckpt_l{CKPT_L0}_r1", {"refresh_r": 1.0}))
    arms += [(f"latent2_{u}", {"latent": u}) for u in ("feedback", "pause")]
    return arms


def head_set(score: Any, spec: tuple) -> list[tuple[int, int]]:
    """score [L, H] CPU tensor -> (layer, kv_head) pairs allowed to read memory."""
    import torch

    n_layers, n_heads = score.shape
    n = max(1, round(spec[1] * n_layers * n_heads))
    flat = score.flatten()
    pairs = lambda idx: sorted((int(i) // n_heads, int(i) % n_heads) for i in idx)
    if spec[0] == "top":
        return pairs(torch.argsort(flat, descending=True, stable=True)[:n])
    if spec[0] == "anti":
        return pairs(torch.argsort(flat, stable=True)[:n])
    if spec[0] == "layers":
        m = max(1, round(n / n_heads))
        top_layers = torch.argsort(score.sum(dim=1), descending=True, stable=True)[:m]
        return sorted((int(l), h) for l in top_layers for h in range(n_heads))
    rng = random.Random(spec[2])  # layer-matched random: same per-layer count as the top set
    per_layer: dict[int, int] = {}
    for l, _h in head_set(score, ("top", spec[1])):
        per_layer[l] = per_layer.get(l, 0) + 1
    return sorted((l, h) for l, c in per_layer.items() for h in rng.sample(range(n_heads), c))


def slot_mask(units: Sequence[Any], sink_len: int, mode: str, salience: dict[str, Any]) -> list[bool]:
    """Keep the top SLOT_FRAC of every unit's slots by the chosen salience (sink visible)."""
    keep = [True] * sink_len
    for u in units:
        k = max(1, math.ceil(SLOT_FRAC * u.n_slots))
        if mode == "random":
            order = random.Random(f"{u.unit_key}:slots").sample(range(u.n_slots), u.n_slots)
        else:
            sal = salience[u.unit_key][mode]
            order = sorted(range(u.n_slots), key=lambda j: (-sal[j], j))
        chosen = set(order[:k])
        keep += [j in chosen for j in range(u.n_slots)]
    return keep


# --------------------------------------------------------------------------- mechanistic profiling


def profile_retrieval_heads(reader: NativeKvReader, cal: Sequence[Case], pace: Any) -> Any:
    """Mean teacher-forced attention mass (answer positions -> answer-bearing unit) per kv head."""
    import torch

    n_layers, n_kv = reader.n_layers, reader.n_kv_heads
    n_rep = int(reader.model.config.num_attention_heads) // n_kv
    layers = reader.model.model.layers
    texts = _texts(cal, "c")
    units: dict[str, PackedUnitKV] = {}
    for idx_u, (uid, t) in enumerate(texts.items()):
        if idx_u % 6 == 0:
            pace(f"calib_enc_{idx_u}")
        units[uid] = reader.encode_unit(t, unit_key=uid, keep_bf16=False)
    score = torch.zeros((n_layers, n_kv), dtype=torch.float32, device=reader.device)
    rng = random.Random(CAL_SEED)
    for i, (_x, _ya, _yb, q, ans_a, _ab) in enumerate(cal):
        pace(f"calib_{i}")
        others = [u for u in units if u not in (f"cx{i}", f"cy{i}a", f"cy{i}b")]
        ids = [f"cx{i}", f"cy{i}a"] + rng.sample(others, 4)
        rng.shuffle(ids)
        bank = reader.compose_bank([units[u] for u in ids], use_packed_int8=True)
        lo = reader.sink_len + sum(units[u].n_slots for u in ids[: ids.index(f"cy{i}a")])
        hi = lo + units[f"cy{i}a"].n_slots
        sfx = reader.tokenizer.encode(_suffix(q), add_special_tokens=False)
        ans = reader.tokenizer.encode(ans_a.strip(), add_special_tokens=False)
        inp = torch.tensor([sfx + ans[:-1]], dtype=torch.long, device=reader.device)
        n_rows, mem, total = len(ans), int(bank[2]), int(bank[2]) + int(inp.shape[1])
        captured: dict[int, Any] = {}

        def hook(l_i: int) -> Any:
            def _h(_m: Any, args: tuple, kwargs: dict) -> None:
                hs = args[0] if args else kwargs["hidden_states"]
                captured[l_i] = hs[:, -n_rows:].clone()
            return _h

        handles = [layers[l].register_forward_pre_hook(hook(l), with_kwargs=True) for l in range(n_layers)]
        try:
            with torch.inference_mode():
                out = reader.model.model(
                    input_ids=inp,
                    attention_mask=torch.ones((1, total), dtype=torch.long, device=reader.device),
                    position_ids=torch.arange(mem, total, device=reader.device).unsqueeze(0),
                    past_key_values=reader._build_dynamic_cache(bank[0], bank[1]),
                    use_cache=True,
                )
        finally:
            for h in handles:
                h.remove()
        with torch.inference_mode():
            pos = torch.arange(total - n_rows, total, device=reader.device)
            causal = torch.arange(total, device=reader.device).view(1, -1) <= pos.view(-1, 1)
            for l in range(n_layers):
                q_l, _, _ = reader._qkv(layers[l], captured[l], pos)
                k_l = _extract_cache_layer_kv(out.past_key_values, l)[0][0].float().repeat_interleave(n_rep, dim=0)
                s = torch.einsum("hnd,htd->hnt", q_l[0].float(), k_l) * float(layers[l].self_attn.scaling)
                p = s.masked_fill(~causal, float("-inf")).softmax(dim=-1)
                score[l] += p[:, :, lo:hi].sum(dim=-1).mean(dim=-1).view(n_kv, n_rep).mean(dim=-1)
        del out, bank, captured
    units.clear()
    return (score / len(cal)).cpu()


# --------------------------------------------------------------------------- pilot


def _parity_gate(reader: NativeKvReader, texts: dict[str, str], cases: Sequence[Case],
                 scopes: Sequence[str]) -> dict[str, Any]:
    """String equality with the chat template + exact token-ID parity for every layout used."""
    tok = reader.tokenizer
    sink = reader.sink_ids[0].tolist()
    unit_ids = {u: reader._unit_ids(t, 256)[0, reader.sink_len:].tolist() for u, t in texts.items()}
    checked = string_ok = ids_ok = 0
    for scope in scopes:
        for v in (0, 1, None):
            for i, case in enumerate(cases):
                ids = layout(scope, len(cases), v, i)
                mem = "".join(f"- {texts[u]}\n" for u in ids)
                raw = SINK_PREFIX + mem + _suffix(case[3])
                tmpl = tok.apply_chat_template(
                    [{"role": "user", "content": mem + f"Question: {case[3]}\n{INSTRUCTION}"}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=False,
                )
                cat = list(sink)
                for u in ids:
                    cat += unit_ids[u]
                cat += tok.encode(_suffix(case[3]), add_special_tokens=False)
                checked += 1
                string_ok += tmpl == raw
                ids_ok += tok.encode(raw, add_special_tokens=True) == cat
    off = tok.encode(SINK_PREFIX + _suffix(cases[0][3]), add_special_tokens=True)
    off_ok = off == sink + tok.encode(_suffix(cases[0][3]), add_special_tokens=False)
    return {"layouts": checked, "template_string_match": string_ok, "token_id_match": ids_ok,
            "memory_off_match": off_ok, "passed": string_ok == ids_ok == checked and off_ok}


def run_pilot(
    model_name: str,
    *,
    scopes: Sequence[str] = ("oracle", "corpus"),
    extra_cases: int = 0,
    max_burst_s: float = 150.0,
    cooldown_s: float = 20.0,
    arms_per_burst: int = 2,
    selected_arms: Sequence[str] | None = None,
    bank_dir: Path | None = None,
) -> dict[str, Any]:
    snap = MODEL_SNAPSHOTS[model_name]
    if not snap.exists():
        raise FileNotFoundError(f"Local snapshot missing: {snap}")
    device = "cuda:0"
    cases: tuple[Case, ...] = CASES + procedural_cases(extra_cases, EXTRA_SEED, _words(CASES) | _words([DISTRACTORS]))
    cal = procedural_cases(N_CAL, CAL_SEED, _words(cases) | _words([DISTRACTORS]))
    assert_disjoint(cal, list(cases) + [DISTRACTORS])
    n_cases = len(cases)
    answers = [(c[4], c[5]) for c in cases]
    tmp_ctx = tempfile.TemporaryDirectory(prefix="kv_headmask_pilot_") if bank_dir is None else None
    root = Path(tmp_ctx.name) if tmp_ctx is not None else Path(bank_dir)
    bursts: list[dict[str, Any]] = []
    reader: NativeKvReader | None = None
    failed: BaseException | None = None
    t0 = time.perf_counter()

    def pace(label: str) -> None:
        guard.pace(sleep_s=1.0, duty_sleep_s=0.08)
        guard.checkpoint(label)

    def gen(bank: Any, prompt: str, **kw: Any) -> dict[str, Any]:
        return generate_from_bank(reader, bank, prompt, max_new_tokens=MAX_NEW_TOKENS,
                                  stop_at_newline=True, checkpoint_fn=pace, **kw)

    with contextlib.ExitStack() as stack:  # exclusive GPU lease, held through teardown (released last)
        guard = GpuThermalGuard(
            gpu_index=stack.enter_context(cuda_admission(device)), max_temp_c=74.0, soft_temp_c=70.0,
            resume_temp_c=65.0, max_burst_seconds=max_burst_s, require_ac=True,
        )
        admission = stack.pop_all()

    # CUDA-holding locals of THIS (executing) frame: traceback.clear_frames cannot clear it, so `finally`
    # drops them explicitly before the GPU lease is released.
    probe = u = bank = corpus = r = None
    try:
        raw_texts: dict[str, str] | None = _texts(cases)
        raw_texts.update({f"d{j}": d for j, d in enumerate(DISTRACTORS)})
        report: dict[str, Any] = {
            "model": model_name, "checkpoint": snap.name, "scopes": list(scopes), "n_cases": n_cases,
            "extra_cases": extra_cases, "max_new_tokens": MAX_NEW_TOKENS, "stop_at_newline": True,
            "sink_prefix": SINK_PREFIX, "query_tail": QUERY_TAIL, "instruction": INSTRUCTION,
            "arms_preregistered": ["raw_text", "exact_prefix", "memory_off"] + [n for n, _ in arm_specs()],
        }

        # ---- setup: load, launch gates, encode once, publish generation 1
        with _burst(guard, "setup", cooldown_s, bursts):
            reader = NativeKvReader(snap, device=device, sink_prefix=SINK_PREFIX)
            guard.checkpoint("after_load")
            parity = _parity_gate(reader, raw_texts, cases, scopes)
            probe = reader.encode_unit(CASES[0][1], keep_bf16=True)
            cache_gate = reader.verify_cache_parity(CASES[0][1], CASES[0][3], sample_unit=probe,
                                                    sample_answer=f"{CASES[0][4]} office")
            del probe
            refresh_gate = reader.verify_refresh_parity([CASES[0][0], CASES[0][1], DISTRACTORS[0]], CASES[0][3])
            report["launch_gates"] = {"chat_token_parity": parity, "cache": cache_gate, "refresh": refresh_gate}
            gates_ok = (
                parity["passed"]
                and all(cache_gate[k] for k in ("exact_token_ids_match", "ans_prefix_ok", "cache_advance_ok",
                                                "all_finite", "bf16_top1_exact_match", "int8_top1_exact_match",
                                                "decode1_top1_exact_match"))
                and cache_gate["bf16_max_abs_logit_diff"] <= 0.75
                and cache_gate["int8_max_abs_logit_diff"] <= 1.50
                and refresh_gate["r0_exact"] and refresh_gate["all_finite"] and refresh_gate["r1_top1_match"]
                and refresh_gate["r1_logit_max_abs_diff"] <= 0.75
            )
            if not gates_ok:
                raise RuntimeError(f"Launch gates FAILED: {report['launch_gates']}")
            guard.checkpoint("after_gates")
            store = KvBankStore(root, fingerprint=reader.fingerprint)
            entries, packed = {}, []
            for n_u, (uid, text) in enumerate(raw_texts.items()):
                if n_u % 6 == 0:
                    pace(f"encode_{uid}")
                u = reader.encode_unit(text, unit_key=uid, keep_bf16=False, capture_layers=(CKPT_L0,),
                                       salience="attn_received")
                packed.append((u.n_slots, u.packed_bytes))
                entries[uid] = store.put(u, source_id=uid, source_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())
                del u
            pin = store.publish(store.head(), upserts=entries, epoch_id=1)
            obj = [(root / e.npz_file).stat().st_size for e in entries.values()]
            report["bank"] = {
                "units": len(entries), "generation": pin.generation,
                "mean_slots_per_unit": round(sum(s for s, _ in packed) / len(packed), 2),
                "packed_kv_bytes_per_unit": round(sum(b for _, b in packed) / len(packed), 1),
                "object_bytes_per_unit": round(sum(obj) / len(obj), 1),
                "bytes_per_slot_packed_int8": reader.bytes_per_slot_int8_packed,
                "hidden_bytes_per_slot": 2 * reader.hidden_size,
            }
            y_ids = sorted(u for u in entries if u.startswith("y"))
            del store, pin, entries

        # ---- calibration: retrieval-head profile on the separate-seed procedural set
        with _burst(guard, "calibration", cooldown_s, bursts):
            score = profile_retrieval_heads(reader, cal, pace)
        heads = {name: head_set(score, spec["heads"]) for name, spec in arm_specs() if "heads" in spec}
        report["calibration"] = {
            "n_items": len(cal), "seed": CAL_SEED, "score": [[round(float(x), 5) for x in row] for row in score],
            "heads_per_arm": {k: len(v) for k, v in heads.items()},
        }

        # ---- raw-text arms (need raw text). memory_off has no memory: one pass shared by all.
        rows: dict[str, dict[str, dict[str, list[str]]]] = {}
        with _burst(guard, "raw_memory_off", cooldown_s, bursts):
            off = []
            for i, case in enumerate(cases):
                pace(f"off_c{i}")
                off.append(gen(None, SINK_PREFIX + _suffix(case[3]))["text"])
        for scope in scopes:
            rows.setdefault(scope, {})["memory_off"] = {"0": off, "1": off, "w": off}
            for arm in ("raw_text", "exact_prefix"):
                with _burst(guard, f"raw_{scope}_{arm}", cooldown_s, bursts):
                    per: dict[str, list[str]] = {}
                    for v in (0, 1, None):
                        out = []
                        corpus = (reader.exact_prefix_bank([raw_texts[u] for u in layout(scope, n_cases, v, 0)])
                                  if arm == "exact_prefix" and scope == "corpus" else None)
                        for i, case in enumerate(cases):
                            pace(f"raw_{scope}_{arm}_v{v}_c{i}")
                            ids = layout(scope, n_cases, v, i)
                            sfx = _suffix(case[3])
                            if arm == "raw_text":
                                r = gen(None, SINK_PREFIX + "".join(f"- {raw_texts[u]}\n" for u in ids) + sfx)
                            else:
                                bank = corpus or reader.exact_prefix_bank([raw_texts[u] for u in ids])
                                r = gen(bank, sfx)
                                del bank
                            out.append(r["text"])
                        per["w" if v is None else str(v)] = out
                        del corpus
                    rows[scope][arm] = per

        # ---- clear raw text; restart the store; latent arms run inside store.read()
        raw_texts.clear()
        raw_texts = None
        store = KvBankStore(root, fingerprint=reader.fingerprint)
        pin1 = store.head()
        specs = arm_specs()
        if selected_arms:
            want = set(selected_arms)
            specs = [(n, s) for n, s in specs if n in want]
            if not specs:
                raise ValueError(f"No latent arms matched selected_arms={sorted(want)}")

        def run_group(bp: Any, group: Sequence[tuple[str, dict]], scope: str, variants: Sequence[int | None]) -> Any:
            import torch

            units = dict(zip(bp.unit_ids, bp.load(list(bp.unit_ids), device=device, geometry=reader.geometry)))
            sal = {}
            if any("slots" in spec for _n, spec in group):  # one host sync per unit, only when needed
                for uid, u in units.items():
                    v_deq = _unpack_int8(u.v_q, u.v_s, torch.float32)  # value_norm from the stored INT8 V
                    sal[uid] = {"attn_received": u.salience.tolist(), "value_norm": value_norm_salience(v_deq).tolist()}
                    del v_deq
            res: dict[str, dict[str, list[str]]] = {}
            for name, spec in group:
                per = {}
                for v in variants:
                    out = []
                    built_for, bank, mask = None, None, None
                    for i, case in enumerate(cases):
                        pace(f"{scope}_{name}_v{v}_c{i}")
                        ids = tuple(layout(scope, n_cases, v, i))
                        if ids != built_for:  # corpus scope: one bank + mask per variant, not per case
                            del bank, mask
                            us = [units[u] for u in ids]
                            if "refresh_r" in spec:
                                bank, _info = reader.compose_bank_refreshed(
                                    us, l0=CKPT_L0, r=float(spec["refresh_r"]), use_packed_int8=True
                                )
                            else:
                                bank = reader.compose_bank(us, use_packed_int8=True)
                            mask = None
                            if "heads" in spec or "slots" in spec:
                                mask = reader.build_kv_mask(
                                    bank[2], heads=heads[name] if "heads" in spec else None,
                                    slots=slot_mask(us, reader.sink_len, spec["slots"], sal) if "slots" in spec else None,
                                )
                            built_for = ids
                        kw = {"latent_steps": 2, "update": spec["latent"]} if "latent" in spec else {}
                        with reader.kv_mask(mask):
                            out.append(gen(bank, _suffix(case[3]), **kw)["text"])
                    del bank, mask
                    per["w" if v is None else str(v)] = out
                res[name] = per
            units.clear()
            return bp.generation, res

        def latent_pass(variants: Sequence[int | None], tag: str, want_gen: int) -> None:
            for scope in scopes:
                for g_i in range(0, len(specs), arms_per_burst):
                    group = specs[g_i : g_i + arms_per_burst]
                    with _burst(guard, f"{tag}_{scope}_g{g_i // arms_per_burst}", cooldown_s, bursts):
                        read = store.read(lambda bp: run_group(bp, group, scope, variants))
                    if read.partial or read.value is None or read.value[0] != want_gen:
                        raise RuntimeError(f"bank read churned or wrong generation in {tag}/{scope} (fail closed)")
                    for name, per in read.value[1].items():
                        rows.setdefault(scope, {}).setdefault(name, {}).update(per)

        latent_pass((0, 1), "latent", pin1.generation)

        # ---- withdrawal: generation 2 drops every y-fact; the old pin must be blocked
        pin2 = store.withdraw(store.head(), y_ids, reason="retrieval-head pilot withdrawal")
        try:
            pin1.load(y_ids[:1], device="cpu")
            old_pin_blocked = False
        except BankRevokedError:
            old_pin_blocked = True
        if not old_pin_blocked:
            raise RuntimeError("withdrawn source still loadable from the old pin")
        report["custody"] = {
            "zero_raw_text_replay": True, "generation_1": pin1.generation, "generation_2": pin2.generation,
            "withdrawn_units": len(y_ids), "units_after_withdrawal": len(pin2.unit_ids),
            "old_pin_raises_BankRevokedError": old_pin_blocked,
        }
        del pin1
        latent_pass((None,), "withdrawn", pin2.generation)

        # ---- audit (strict), withdrawal->unknown, McNemar
        arms_out: dict[str, Any] = {}
        mc: dict[str, Any] = {}
        for scope, by_arm in rows.items():
            strict_vec = {}
            arms_out[scope] = {}
            for name, per in by_arm.items():
                audit_rows = {
                    str(v): [{"case": i, "gen": g, "gen_correct": answers[i][(i + v) % 2].strip().lower() in g.lower()}
                             for i, g in enumerate(per[str(v)])]
                    for v in (0, 1)
                }
                strict_vec[name] = [normalize(per[str(v)][i]) == normalize(answers[i][(i + v) % 2])
                                    for v in (0, 1) for i in range(n_cases)]
                arms_out[scope][name] = {
                    "strict": audit_arm(audit_rows, answers),
                    "withdrawn": audit_withdrawn([{"case": i, "gen": g} for i, g in enumerate(per["w"])], answers,
                                                 unknown=UNKNOWN),
                    "gens": per,
                }
            pairs = [(n, "full_int8") for n in strict_vec if n != "full_int8"]
            for f in HEAD_FRACS:
                t = f"heads_top_{_tag(f)}"
                pairs += [(t, f"heads_rand{s}_{_tag(f)}") for s in RANDOM_SEEDS]
                pairs += [(t, f"heads_anti_{_tag(f)}"), (t, f"layers_top_{_tag(f)}")]
            pairs += [("slots_attn_received", "slots_value_norm"), ("slots_attn_received", "slots_random"),
                      ("latent2_feedback", "latent2_pause")]
            mc[scope] = {f"{a}|{b}": mcnemar(strict_vec[a], strict_vec[b])
                         for a, b in pairs if a in strict_vec and b in strict_vec}
        report["arms"] = arms_out
        report["mcnemar"] = mc
        report["bursts"] = bursts
        report["wall_seconds"] = round(time.perf_counter() - t0, 2)
        return report
    except BaseException as exc:
        failed = exc
        raise
    finally:
        try:
            try:
                probe = u = bank = corpus = r = None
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
                if tmp_ctx is not None:
                    with contextlib.suppress(OSError):
                        tmp_ctx.cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SNAPSHOTS))
    parser.add_argument("--scope", default="both", choices=("oracle", "corpus", "both"))
    parser.add_argument("--extra-cases", type=int, default=0, help="Extra procedural two-hop eval cases")
    parser.add_argument("--arms-per-burst", type=int, default=2)
    parser.add_argument("--arms", type=str, default="", help="Optional comma-separated subset of latent arms")
    parser.add_argument("--max-burst-s", type=float, default=150.0)
    parser.add_argument("--cooldown-s", type=float, default=20.0, help="Rest between thermal bursts")
    parser.add_argument("--bank-dir", type=Path, default=None, help="Persist the bank here (default: temp dir)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Fresh receipt path (must not exist; never under tracked atlas/benchmarks/results/)")
    args = parser.parse_args()
    if args.extra_cases < 0:
        parser.error("--extra-cases must be >= 0")
    out = fresh_untracked_output_path(args.output)
    scopes = ("oracle", "corpus") if args.scope == "both" else (args.scope,)
    sel_arms = [a.strip() for a in args.arms.split(",") if a.strip()] or None
    res = run_pilot(args.model, scopes=scopes, extra_cases=args.extra_cases, max_burst_s=args.max_burst_s,
                    cooldown_s=args.cooldown_s, arms_per_burst=max(1, args.arms_per_burst),
                    selected_arms=sel_arms, bank_dir=args.bank_dir)
    blob = json.dumps(res, separators=(",", ":"))
    write_text_exclusive(out, blob)
    print(blob)
    print(f"\n# receipt {len(blob.encode('utf-8'))} bytes -> {out}")
    if len(blob.encode("utf-8")) >= 200_000:
        print("# WARNING: receipt exceeds 200KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
