"""Small-corpus native KV mechanism pilot (Qwen3-0.6B / Qwen3-1.7B).

Question: does a whole-corpus bank of independently encoded Packed-INT8 units support
two-hop cross-unit reading, and does latent-only CacheBlend-lite (re-running layers from
stored early-layer hidden states, never raw tokens) close the gap to an exact prefix cache?

Corpus: 10 two-hop cases (fact x: entity -> bridge; fact y: bridge -> answer, two
counterfactual variants) + 4 near-miss distractors. Two corpus variants assign y_a/y_b in
alternating order, so every case's true answer flips between variants (counterbalanced);
every question also offers an explicit " unknown" option. Memory-off can be right in at most
one variant per case by construction, so `both_variants_correct` isolates memory use.

Custody: units are encoded once, stored in a content-addressed `KvBankStore`, and published
as ONE generation. Raw-text arms (exact-token prefix cache, raw reference) run first; then
all raw texts are deleted, the store is reopened (restart), ONE pin is read and reused for
every latent arm -> zero raw replay.

Arms: exact_prefix (upper bound), raw_text (reference), independent (packed INT8),
blend_kv_l{2,4}_r{0.05,0.15}, random_l{2,4}_r{0.05,0.15} (matched control), r1_l{2,4}
(ceiling), memory_off. Scopes: whole corpus (24 units) and oracle subset ([x, y]).

Thermal: GpuThermalGuard (max 74C, soft 70C, resume 65C, AC required, watchdog, burst
deadline) with separate bursts per phase/mode/scope; `--mode score-only|free-gen|both`.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
from pathlib import Path
import random
import tempfile
import sys
import time
import traceback
from typing import Any, Iterator, Sequence

if not __package__:  # direct `python atlas/benchmarks/<file>.py`: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.benchmarks._output_guard import fresh_untracked_output_path, write_text_exclusive
from atlas.benchmarks.compact_arch_bakeoff import MODEL_SNAPSHOTS
from atlas.gpu_guard import GpuThermalGuard, cuda_admission
from atlas.kv_reader import KvBankStore, NativeKvReader, PackedUnitKV

UNKNOWN = " Not specified"
L0S = (2, 4)
RS = (0.05, 0.15)

# (x, y_a, y_b, question, ans_a, ans_b)
CASES: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("The Halvard ledger service is maintained by Oren Vask.",
     "Oren Vask is based in the Lisbon office.", "Oren Vask is based in the Nairobi office.",
     "In which city is the maintainer of the Halvard ledger service based?", " Lisbon", " Nairobi"),
    ("Contract K-217 was signed by the firm Brightwater Tolle.",
     "Brightwater Tolle is incorporated in Delaware.", "Brightwater Tolle is incorporated in Ontario.",
     "Where is the firm that signed contract K-217 incorporated?", " Delaware", " Ontario"),
    ("The enzyme velorase is produced by the bacterium Tamsia rubra.",
     "Tamsia rubra grows best at 37 degrees.", "Tamsia rubra grows best at 12 degrees.",
     "At what temperature does the producer of velorase grow best?", " 37 degrees", " 12 degrees"),
    ("The function parse_quill is defined in the module inkwell.",
     "The module inkwell is written in Rust.", "The module inkwell is written in Python.",
     "Which language is the module defining parse_quill written in?", " Rust", " Python"),
    ("Pager rotation Gamma is owned by team Saffron.",
     "Team Saffron reports to director Ilse Moreau.", "Team Saffron reports to director Kofi Mensah.",
     "Which director does the team owning pager rotation Gamma report to?", " Ilse Moreau", " Kofi Mensah"),
    ("Shipment 4471 departs from Port Calder.",
     "Port Calder is closed on Mondays.", "Port Calder is closed on Fridays.",
     "On which day is the departure port of shipment 4471 closed?", " Mondays", " Fridays"),
    ("The fund Northwind Echo is managed by Priya Sandor.",
     "Priya Sandor holds a CFA charter.", "Priya Sandor holds a CPA license.",
     "Which credential does the manager of the fund Northwind Echo hold?", " CFA charter", " CPA license"),
    ("Paper ZX-9 was reviewed by Dr. Anselm Ruiz.",
     "Dr. Anselm Ruiz works at Corvin University.", "Dr. Anselm Ruiz works at the Malta Institute.",
     "Where does the reviewer of paper ZX-9 work?", " Corvin University", " the Malta Institute"),
    ("The sensor board Mirel-3 uses the chip TQ88.",
     "The chip TQ88 runs at 3.3 volts.", "The chip TQ88 runs at 5 volts.",
     "At what voltage does the chip used by the sensor board Mirel-3 run?", " 3.3 volts", " 5 volts"),
    ("Policy P-12 is enforced by the Harlow committee.",
     "The Harlow committee meets every Tuesday.", "The Harlow committee meets every Thursday.",
     "On which day does the body enforcing policy P-12 meet?", " Tuesday", " Thursday"),
)
DISTRACTORS: tuple[str, ...] = (
    "Oren Vasquez is based in the Nairobi office.",
    "The module quillpen is written in Python.",
    "The chip TQ89 runs at 5 volts.",
    "The Harlow archive opens every Thursday.",
)


def _variant_y(case_idx: int, variant: int) -> str:
    return "a" if (case_idx + variant) % 2 == 0 else "b"


def _corpus_texts() -> dict[str, str]:
    texts: dict[str, str] = {}
    for i, (x, ya, yb, *_rest) in enumerate(CASES):
        texts[f"x{i}"], texts[f"y{i}a"], texts[f"y{i}b"] = x, ya, yb
    for j, d in enumerate(DISTRACTORS):
        texts[f"d{j}"] = d
    return texts


def _corpus_order(variant: int) -> list[str]:
    """Fixed slot order across counterfactual variants (only the active y{i}a/b content changes)."""
    ids = [f"x{i}" for i in range(len(CASES))]
    ids += [f"y{i}{_variant_y(i, variant)}" for i in range(len(CASES))]
    ids += [f"d{j}" for j in range(len(DISTRACTORS))]
    random.Random(1009).shuffle(ids)
    return ids  # 24 units


def _questions(variant: int) -> list[dict[str, Any]]:
    out = []
    for i, (_x, _ya, _yb, q, aa, ab) in enumerate(CASES):
        y = _variant_y(i, variant)
        out.append({
            "case": i,
            "query": q,
            "options": (aa, ab, UNKNOWN),
            "truth": 0 if y == "a" else 1,
            "oracle_ids": (f"x{i}", f"y{i}{y}"),
        })
    return out


def _judge(res: dict[str, Any], q: dict[str, Any], *, generated: bool) -> dict[str, Any]:
    lps = res["logprobs"]
    pick = max(range(len(lps)), key=lambda k: lps[k])
    truth = q["truth"]
    other = 1 - truth
    best_other = max(lp for k, lp in enumerate(lps) if k != truth)
    gen = res["gen"].lower()
    return {
        "case": q["case"],
        "pick": pick,
        "correct": pick == truth,
        "ab_correct": lps[truth] > lps[other],
        "ab_margin": round(lps[truth] - lps[other], 4),
        "chose_unknown": pick == len(lps) - 1,
        "true_margin": round(lps[truth] - best_other, 4),
        "logprobs": [round(float(x), 4) for x in lps],
        "gen": res["gen"],
        "gen_correct": q["options"][truth].strip().lower() in gen if generated else None,
        "gen_unknown": ("unknown" in gen or "not specified" in gen) if generated else None,
    }


def _summarize(per_variant: dict[int, list[dict[str, Any]]]) -> dict[str, Any]:
    rows = [r for v in per_variant.values() for r in v]
    n = len(rows)
    by_case: dict[int, list[bool]] = {}
    ab_by_case: dict[int, list[bool]] = {}
    for r in rows:
        by_case.setdefault(r["case"], []).append(r["correct"])
        ab_by_case.setdefault(r["case"], []).append(r["ab_correct"])
    gens = [r["gen_correct"] for r in rows if r["gen_correct"] is not None]
    return {
        "acc": round(sum(r["correct"] for r in rows) / n, 4),
        "both_variants_correct": f"{sum(all(v) and len(v) == 2 for v in by_case.values())}/{len(by_case)}",
        "ab_acc": round(sum(r["ab_correct"] for r in rows) / n, 4),
        "ab_both_variants_correct": f"{sum(all(v) and len(v) == 2 for v in ab_by_case.values())}/{len(ab_by_case)}",
        "mean_ab_margin": round(sum(r["ab_margin"] for r in rows) / n, 4),
        "unknown_rate": round(sum(r["chose_unknown"] for r in rows) / n, 4),
        "mean_true_margin": round(sum(r["true_margin"] for r in rows) / n, 4),
        "gen_acc": round(sum(gens) / len(gens), 4) if gens else None,
        "rows": per_variant,
    }


@contextlib.contextmanager
def _burst(guard: GpuThermalGuard, label: str, cooldown_s: float, log: list[dict[str, Any]]) -> Iterator[None]:
    """One fail-closed thermal burst: admit -> cool to resume if warm -> work -> stop -> rest."""
    import torch

    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    guard.admit()
    normal_exit = False
    try:
        guard.pace(sleep_s=1.5, max_wait_s=60.0)
        yield
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        guard.checkpoint(f"end_{label}", force_poll=True)
        normal_exit = True
    finally:
        if not normal_exit and torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        guard.stop(raise_on_trip=normal_exit)
        peak_alloc_mib = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
            if torch.cuda.is_available()
            else 0.0
        )
        peak_reserved_mib = (
            round(torch.cuda.max_memory_reserved() / (1024 * 1024), 1)
            if torch.cuda.is_available()
            else 0.0
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log.append(
            {
                "burst": label,
                "seconds": round(time.perf_counter() - t0, 2),
                "peak_cuda_alloc_mib": peak_alloc_mib,
                "peak_cuda_reserved_mib": peak_reserved_mib,
                "telemetry": guard.burst_summary(),
            }
        )
    if cooldown_s > 0:
        time.sleep(cooldown_s)


def run_pilot(
    model_name: str,
    *,
    modes: Sequence[str],
    scopes: Sequence[str] = ("corpus", "oracle"),
    max_new_tokens: int = 14,
    max_burst_s: float = 150.0,
    cooldown_s: float = 20.0,
    arms_per_burst: int = 4,
    bank_dir: Path | None = None,
) -> dict[str, Any]:
    snap = MODEL_SNAPSHOTS[model_name]
    if not snap.exists():
        raise FileNotFoundError(f"Local snapshot missing: {snap}")
    device = "cuda:0"
    tmp_ctx = tempfile.TemporaryDirectory(prefix="kv_bank_pilot_") if bank_dir is None else None
    root = Path(tmp_ctx.name) if tmp_ctx is not None else Path(bank_dir)
    bursts: list[dict[str, Any]] = []
    reader: NativeKvReader | None = None
    units: dict[str, PackedUnitKV] = {}
    failed: BaseException | None = None
    t0 = time.perf_counter()

    def pace(label: str) -> None:
        guard.pace(sleep_s=1.0, duty_sleep_s=0.08)
        guard.checkpoint(label)

    def score(bank: Any, q: dict[str, Any], *, generate: bool, raw_context: str | None = None) -> dict[str, Any]:
        assert reader is not None
        res = reader.score_options(
            bank, q["query"], q["options"], raw_context=raw_context, generate=generate,
            max_new_tokens=max_new_tokens, checkpoint_fn=pace,
        )
        return _judge(res, q, generated=generate)

    with contextlib.ExitStack() as stack:  # exclusive GPU lease, held through teardown (released last)
        guard = GpuThermalGuard(
            gpu_index=stack.enter_context(cuda_admission(device)),
            max_temp_c=74.0,
            soft_temp_c=70.0,
            resume_temp_c=65.0,
            max_burst_seconds=max_burst_s,
            require_ac=True,
        )
        admission = stack.pop_all()

    # CUDA-holding locals of THIS (executing) frame: traceback.clear_frames cannot clear it, so `finally`
    # drops them explicitly before the GPU lease is released.
    probe_unit = u = bank = corpus_bank = loaded = unit_list = None
    try:
        raw_texts: dict[str, str] | None = _corpus_texts()
        report: dict[str, Any] = {
            "model": model_name,
            "checkpoint": snap.name,
            "modes": list(modes),
            "scopes": list(scopes),
        }

        # ---- setup burst: load, launch gates, encode once, publish ONE generation
        with _burst(guard, "setup", cooldown_s, bursts):
            reader = NativeKvReader(snap, device=device)
            guard.checkpoint("after_load")
            x0, ya0 = CASES[0][0], CASES[0][1]
            probe_unit = reader.encode_unit(ya0, keep_bf16=True)
            cache_gate = reader.verify_cache_parity(
                ya0, CASES[0][3], sample_unit=probe_unit, sample_answer=f"{CASES[0][4]} office"
            )
            del probe_unit
            refresh_gate = reader.verify_refresh_parity([x0, ya0, DISTRACTORS[0]], CASES[0][3])
            gates_ok = (
                all(cache_gate[k] for k in ("exact_token_ids_match", "ans_prefix_ok", "cache_advance_ok", "all_finite",
                                            "bf16_top1_exact_match", "int8_top1_exact_match", "decode1_top1_exact_match"))
                and cache_gate["bf16_max_abs_logit_diff"] <= 0.75
                and cache_gate["int8_max_abs_logit_diff"] <= 1.50
                and refresh_gate["r0_exact"]
                and refresh_gate["all_finite"]
                and refresh_gate["r1_top1_match"]
                and refresh_gate["r1_logit_max_abs_diff"] <= 0.75
            )
            report["launch_gates"] = {"cache": cache_gate, "refresh": refresh_gate}
            if not gates_ok:
                raise RuntimeError(f"Launch gates FAILED: {report['launch_gates']}")
            guard.checkpoint("after_gates")

            store = KvBankStore(root, fingerprint=reader.fingerprint)
            entries = {}
            t_enc = time.perf_counter()
            for n_u, (uid, text) in enumerate(raw_texts.items()):
                if n_u % 6 == 0:
                    pace(f"encode_{uid}")
                u = reader.encode_unit(text, unit_key=uid, keep_bf16=False, capture_layers=L0S)
                entries[uid] = store.put(u, source_id=uid, source_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest())
                del u, text
            pin = store.publish(store.head(), upserts=entries, epoch_id=1)
            report["bank"] = {
                "units": len(entries),
                "generation": pin.generation,
                "manifest_sha256": pin.manifest.manifest_sha256,
                "encode_seconds": round(time.perf_counter() - t_enc, 3),
                "object_bytes": sum((root / e.npz_file).stat().st_size for e in entries.values()),
                "bytes_per_slot_packed_int8": reader.bytes_per_slot_int8_packed,
                "hidden_bytes_per_slot": 2 * reader.hidden_size * len(L0S),
            }
            del store, pin, entries

        # ---- raw-text arms (need raw text): exact-token prefix cache + raw reference
        arms: dict[str, dict[str, Any]] = {}
        for mode in modes:
            generate = mode == "free-gen"
            with _burst(guard, f"raw_{mode}", cooldown_s, bursts):
                res: dict[str, dict[int, list]] = {k: {} for k in ("exact_prefix", "raw_text")}
                for scope in scopes:
                    for v in (0, 1):
                        qs = _questions(v)
                        corpus_bank = (
                            reader.exact_prefix_bank([raw_texts[u] for u in _corpus_order(v)]) if scope == "corpus" else None
                        )
                        rows_e, rows_r = [], []
                        for q in qs:
                            pace(f"raw_ep_{mode}_{scope}_v{v}_c{q['case']}")
                            ids = _corpus_order(v) if scope == "corpus" else list(q["oracle_ids"])
                            bank = corpus_bank or reader.exact_prefix_bank([raw_texts[u] for u in ids])
                            rows_e.append(score(bank, q, generate=generate))
                            del bank
                        del corpus_bank
                        for q in qs:
                            pace(f"raw_txt_{mode}_{scope}_v{v}_c{q['case']}")
                            ids = _corpus_order(v) if scope == "corpus" else list(q["oracle_ids"])
                            ctx = "\n".join(f"- {raw_texts[u]}" for u in ids)
                            rows_r.append(score(None, q, generate=generate, raw_context=ctx))
                            del ctx
                        res["exact_prefix"].setdefault(scope, {})[v] = rows_e
                        res["raw_text"].setdefault(scope, {})[v] = rows_r
                for arm, by_scope in res.items():
                    for scope, per_v in by_scope.items():
                        arms[f"{mode}/{scope}/{arm}"] = _summarize(per_v)

        # ---- clear raw text dict; restart store; ONE pin reused for every latent arm
        raw_texts.clear()
        raw_texts = None
        with _burst(guard, "load_pin", cooldown_s, bursts):
            store = KvBankStore(root, fingerprint=reader.fingerprint)
            all_ids = sorted(store.head().unit_ids)
            loaded = store.read(lambda bp: (bp.generation, bp.load(all_ids, device=device, geometry=reader.geometry)))
            if loaded.partial or loaded.value is None:
                raise RuntimeError("bank pin read churned (fail closed)")
            pin_generation, unit_list = loaded.value
            units = dict(zip(all_ids, unit_list))
            del unit_list, loaded, store
        report["latent_phase"] = {
            "raw_dict_cleared": True,
            "zero_raw_text_replay": True,
            "pin_generation": pin_generation,
            "units_loaded": len(units),
        }

        latent_arms: list[tuple[str, dict[str, Any] | None]] = [("independent", None)]
        for l0 in L0S:
            for r in RS:
                latent_arms.append((f"blend_kv_l{l0}_r{r}", {"l0": l0, "r": r, "selection": "kv_delta"}))
                latent_arms.append((f"random_l{l0}_r{r}", {"l0": l0, "r": r, "selection": "random"}))
            latent_arms.append((f"r1_l{l0}", {"l0": l0, "r": 1.0, "selection": "kv_delta"}))

        def build(ids: Sequence[str], spec: dict[str, Any] | None) -> tuple[Any, dict[str, Any]]:
            assert reader is not None
            us = [units[u] for u in ids]
            if spec is None:
                return reader.compose_bank(us, use_packed_int8=True), {}
            return reader.compose_bank_refreshed(us, use_packed_int8=True, **spec)

        refresh_stats: dict[str, list[dict[str, Any]]] = {}
        for mode in modes:
            generate = mode == "free-gen"
            with _burst(guard, f"latent_{mode}_memory_off", cooldown_s, bursts):
                per_v = {}
                for v in (0, 1):
                    rows = []
                    for q in _questions(v):
                        pace(f"off_{mode}_v{v}_c{q['case']}")
                        rows.append(score(None, q, generate=generate))
                    per_v[v] = rows
                arms[f"{mode}/none/memory_off"] = _summarize(per_v)
            for scope in scopes:
                for g_i in range(0, len(latent_arms), arms_per_burst):
                    group = latent_arms[g_i : g_i + arms_per_burst]
                    with _burst(guard, f"latent_{mode}_{scope}_g{g_i // arms_per_burst}", cooldown_s, bursts):
                        for arm, spec in group:
                            per_v = {}
                            for v in (0, 1):
                                corpus_bank = build(_corpus_order(v), spec) if scope == "corpus" else None
                                if corpus_bank is not None and mode == modes[0]:
                                    refresh_stats.setdefault(f"corpus/{arm}", []).append(corpus_bank[1])
                                rows = []
                                for q in _questions(v):
                                    pace(f"{mode}_{scope}_{arm}_v{v}_c{q['case']}")
                                    bank, stats = corpus_bank or build(q["oracle_ids"], spec)
                                    if corpus_bank is None and mode == modes[0]:
                                        refresh_stats.setdefault(f"oracle/{arm}", []).append(stats)
                                    rows.append(score(bank, q, generate=generate))
                                    del bank
                                per_v[v] = rows
                                del corpus_bank
                            arms[f"{mode}/{scope}/{arm}"] = _summarize(per_v)

        report["arms"] = arms
        report["refresh_stats"] = refresh_stats
        report["bursts"] = bursts
        report["wall_seconds"] = round(time.perf_counter() - t0, 2)
        return report
    except BaseException as exc:
        failed = exc
        raise
    finally:
        try:
            try:
                probe_unit = u = bank = corpus_bank = loaded = unit_list = None
                if failed is not None:
                    cur: BaseException | None = failed
                    seen: set[int] = set()
                    while cur is not None and id(cur) not in seen:
                        seen.add(id(cur))
                        if cur.__traceback__ is not None:
                            traceback.clear_frames(cur.__traceback__)
                        cur = cur.__cause__ or cur.__context__
                units.clear()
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SNAPSHOTS))
    parser.add_argument("--mode", default="score-only", choices=("score-only", "free-gen", "both"))
    parser.add_argument("--scope", default="both", choices=("corpus", "oracle", "both"))
    parser.add_argument("--max-new-tokens", type=int, default=14)
    parser.add_argument("--max-burst-s", type=float, default=150.0)
    parser.add_argument("--arms-per-burst", type=int, default=4)
    parser.add_argument("--cooldown-s", type=float, default=20.0, help="Rest between thermal bursts")
    parser.add_argument("--bank-dir", type=Path, default=None, help="Persist the bank here (default: temp dir)")
    parser.add_argument("--output", type=Path, required=True,
                        help="Fresh receipt path (must not exist; never under tracked atlas/benchmarks/results/)")
    args = parser.parse_args()
    out = fresh_untracked_output_path(args.output)

    modes = ("score-only", "free-gen") if args.mode == "both" else (args.mode,)
    scopes = ("corpus", "oracle") if args.scope == "both" else (args.scope,)
    res = run_pilot(
        args.model,
        modes=modes,
        scopes=scopes,
        max_new_tokens=args.max_new_tokens,
        max_burst_s=args.max_burst_s,
        arms_per_burst=max(1, args.arms_per_burst),
        cooldown_s=args.cooldown_s,
        bank_dir=args.bank_dir,
    )
    write_text_exclusive(out, json.dumps(res, indent=2))
    print(f"\n=== NATIVE KV CORPUS PILOT: {args.model} ({res['wall_seconds']}s) -> {out}")
    for name, a in res["arms"].items():
        print(
            f"  {name:44s} ab={a['ab_acc']:.3f}({a['ab_both_variants_correct']:>5s}) "
            f"3way={a['acc']:.3f}({a['both_variants_correct']:>5s}) "
            f"unk={a['unknown_rate']:.2f} ab_m={a['mean_ab_margin']:+.2f} gen={a['gen_acc']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
