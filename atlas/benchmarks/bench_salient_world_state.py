"""Persistent world state G = J(U) benchmark: ONE query pass (zero query-time hops) over U + compiled G.

Part A (`synthetic`): fresh 4-decoy worlds (seed 20261203); arms U16_G0 / U24_matched_G0 (matched persistent
slots 16 + 8) / U16_G_shuffled (G rows permuted across units: causal control) / U16_G_local_1pass on identical
worlds; direct U-row permutation invariance of J(U); 1-pass real-bridge vs filler-only sham swap in u1 with G
recompiled query-blind.
Part B (`tasks_code`): 203 held-out dev tasks at K=10 SHA-256-verified opens; gate4b `atlas_sig_2hop` vs 1-pass
U/G arms and Tier-0 hop-1 + G quota merges (`merge_salient_hop2`). CPU only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Sequence

import numpy as np

from atlas.benchmarks.bench_salient_2hop import (
    DF_MAX_FRAC, L0_ALPHA, MAX_LEN, SEED, SPLIT, _CachedTok, _filler_regexes, _sham,
)
from atlas.benchmarks.gate4a_code_panel import ROOT, TASKS_CODE_DIR, _CachedQueryEncoder
from atlas.benchmarks.gate4b_latent_2hop_panel import (
    build_tier0, load_tasks_code, make_tier0_encoder, open_pointers, paired_stats, signature_clue, summarize_arm,
    task_outcome,
)
from atlas.benchmarks.train_gist_memory import name_pools
from atlas.benchmarks.train_gist_pointer import auroc, make_multi_query_world, paired_bootstrap_ci, score_ranking
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.embed import discover_default_bge_snapshot, discover_default_nomic_snapshot
from atlas.engine import clean_clue, hop2_query, merge_two_hop
from atlas.salient import LocalTokenStateEncoder, SalientBank, merge_salient_hop2

RECEIPT_LIMIT = 50_000
G_A, GW_A = {"r_slots": 8, "local_window": 12}, 0.85
G_B, GW_B = {"r_slots": 8, "local_window": 24}, 0.35
ARMS_A = ("U16_G0", "U24_matched_G0", "U16_G_shuffled", "U16_G_local_1pass")
ARMS_B = ("atlas_sig_2hop", "U16_G0_1pass", "U24_matched_G0_1pass", "U16_G_shuf_1pass", "U16_G_local_1pass",
          "atlas_tier0_plus_G_shuf_quota", "atlas_tier0_plus_G_local_quota")
METRICS_A = ("complete@2", "complete@4", "hop2_recall@2", "hop2_recall@4", "suff_auroc")


def _meta(bank: SalientBank) -> dict[str, Any]:
    return {k: v for k, v in bank.metadata().items() if k != "format"}


def shuffle_g(bank: SalientBank, rng: np.random.Generator) -> SalientBank:
    """Causal control: identical U and identical G rows, but G rows randomly re-assigned across units."""
    perm = rng.permutation(len(bank))
    arrays = {k: getattr(bank, k) for k in SalientBank._ARRAYS}
    arrays.update({k: getattr(bank, k)[perm] for k in SalientBank._G_ARRAYS})
    return SalientBank(_meta(bank), arrays)


def permute_u(bank: SalientBank, perm: np.ndarray) -> SalientBank:
    """Directly reorder U's per-unit rows (bypasses `_assemble`'s canonical unit_id sort)."""
    arrays = {k: getattr(bank, k) if k.startswith("idf_") else getattr(bank, k)[perm] for k in SalientBank._ARRAYS}
    return SalientBank(_meta(bank), arrays)


def npz_kb(bank: SalientBank) -> float:
    with tempfile.TemporaryDirectory(prefix="atlas_g_") as td:
        return bank.save(Path(td) / "bank.npz").stat().st_size / 1024.0


def _ci0(xs: Sequence[float]) -> dict[str, float]:
    return paired_bootstrap_ci(list(xs), [0.0] * len(xs))


def _make_tok_encoder(kind: str) -> LocalTokenStateEncoder:
    if kind == "bge":
        return LocalTokenStateEncoder(discover_default_bge_snapshot(), device="cpu", max_length=MAX_LEN,
                                      batch_size=16, l0_alpha=L0_ALPHA)
    if kind == "nomic":
        return LocalTokenStateEncoder(discover_default_nomic_snapshot(), pooling="mean",
                                      doc_prefix="search_document: ", query_prefix="search_query: ",
                                      trust_remote_code=True, device="cpu", max_length=MAX_LEN,
                                      batch_size=16, l0_alpha=L0_ALPHA)
    raise ValueError(f"unsupported encoder {kind!r}")


def run_synthetic_panel(*, n_worlds: int = 32, encoder_kind: str = "bge") -> dict[str, Any]:
    t0 = time.perf_counter()
    raw = _make_tok_encoder(encoder_kind)
    enc, rng = _CachedTok(raw), np.random.default_rng(SEED)
    regs, pool = _filler_regexes(), name_pools(SPLIT)[0]
    h = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731

    def bank_for(texts: Sequence[str], k: int) -> tuple[SalientBank, dict[int, str]]:
        uids = list(range(len(texts)))
        binds = [h(f"{u}:{t}") for u, t in zip(uids, texts)]
        return SalientBank.build(uids, binds, list(texts), enc, k_slots=k, df_max_frac=DF_MAX_FRAC), dict(zip(uids, binds))

    per = {a: {m: [] for m in METRICS_A} for a in ARMS_A}
    kb: dict[str, list[float]] = {"U16": [], "U24": [], "U16+G": []}
    compile_s, g_units, drift, rank_match = [], [], [], []
    cf = {k: [] for k in ("real_delta", "real_flip", "sham_delta", "sham_flip")}
    n_sham_skipped = 0
    for wi in range(n_worlds):
        w = make_multi_query_world(SPLIT, wi, seed=SEED, n_units=16, n_chains=3, n_decoys=4)
        texts = list(w.units)
        b16, act = bank_for(texts, 16)
        b24, _ = bank_for(texts, 24)
        t_c = time.perf_counter()
        g = b16.compile_world_state(**G_A)
        compile_s.append(time.perf_counter() - t_c)
        g_units.append(int(g.g_slot_mask.any(axis=1).sum()))
        arms = {"U16_G0": (b16, False), "U24_matched_G0": (b24, False), "U16_G_shuffled": (shuffle_g(g, rng), True),
                "U16_G_local_1pass": (g, True)}
        for key, b in (("U16", b16), ("U24", b24), ("U16+G", g)):
            kb[key].append(npz_kb(b))
        pg = permute_u(b16, rng.permutation(len(texts))).compile_world_state(**G_A) if wi < 8 else None
        labels, suff = {a: [] for a in ARMS_A}, {a: [] for a in ARMS_A}
        rows = {a: {m: [] for m in METRICS_A[:4]} for a in ARMS_A}
        for fq in w.queries:
            for a, (b, use) in arms.items():
                o = b.score_one_pass(fq.question, enc, act, use_world_state=use, g_weight=GW_A)
                labels[a].append(int(fq.kind == "answerable"))
                suff[a].append(float(o["u_scores"].max() + GW_A * o["g_scores"].max()))
                if fq.kind == "answerable":
                    m = score_ranking(o["total_scores"].tolist(), fq.fact_groups, ks=(2, 4), hop2_idx=fq.hop2_idx)
                    for k in (2, 4):
                        rows[a][f"complete@{k}"].append(m[f"complete@{k}"])
                        rows[a][f"hop2_recall@{k}"].append(m[f"hop2@{k}"])
                if pg is not None and a == "U16_G_local_1pass":
                    o2 = pg.score_one_pass(fq.question, enc, act, g_weight=GW_A)
                    by_u = dict(zip(o2["unit_ids"], o2["g_scores"].tolist()))
                    drift.append(max(abs(v - by_u[u]) for u, v in zip(o["unit_ids"], o["g_scores"].tolist())))
                    rank_match.append(float(o["ranked_g"] == o2["ranked_g"]))
        for a in ARMS_A:
            for m, v in rows[a].items():
                per[a][m].append(float(np.mean(v)))
            per[a]["suff_auroc"].append(auroc(labels[a], suff[a]))
        # 1-pass counterfactual: edit ONLY u1 (bridge vs filler), recompile G query-blind, score q0 once
        u1, swapped, ha, hb = w.bridge_swap
        q0 = next(q.question for q in w.queries if q.hop1_idx == u1)
        s0 = g.score_one_pass(q0, enc, act, g_weight=GW_A)["g_scores"]
        sham = _sham(w, regs, pool)
        n_sham_skipped += sham is None
        for tag, new_u1 in [("real", swapped)] + ([("sham", sham[0])] if sham else []):
            tx = list(texts)
            tx[u1] = new_u1
            bv, av = bank_for(tx, 16)
            s1 = bv.compile_world_state(**G_A).score_one_pass(q0, enc, av, g_weight=GW_A)["g_scores"]
            cf[f"{tag}_delta"].append(float((s0[ha] - s0[hb]) - (s1[ha] - s1[hb])))
            cf[f"{tag}_flip"].append(float(s0[ha] > s0[hb] and s1[hb] > s1[ha]))
    ref = "U16_G_local_1pass"
    res = {
        "config": {"split": SPLIT, "seed": SEED, "n_worlds": n_worlds, "n_units": 16, "n_chains": 3, "n_decoys": 4,
                   "encoder": raw.model_id, "l0_alpha": L0_ALPHA, "df_max_frac": DF_MAX_FRAC, "g_compile": G_A,
                   "g_weight": GW_A, "query_time_hops": 0,
                   "note": "same seed-20261203 worlds as salient_2hop Part A; all arms zero-fit"},
        "arms": {a: {m: round(float(np.mean(v)), 4) for m, v in per[a].items()} for a in ARMS_A},
        f"paired_{ref}_vs": {a: {m: paired_bootstrap_ci(per[ref][m], per[a][m]) for m in METRICS_A}
                             for a in ("U24_matched_G0", "U16_G_shuffled")},
        "persistent_npz_kb_mean": {k: round(float(np.mean(v)), 2) for k, v in kb.items()},
        "g_compile_ms_mean": round(1000.0 * float(np.mean(compile_s)), 2),
        "units_with_g_mean": round(float(np.mean(g_units)), 2),
        "u_row_permutation_invariance": {"n_worlds": min(8, n_worlds), "n_queries": len(drift),
                                         "protocol": "U rows randomly permuted before compile_world_state; G scores "
                                                     "unpermuted by unit_id",
                                         "max_abs_g_score_drift": round(float(max(drift, default=0.0)), 8),
                                         "g_rank_exact_match_rate": round(float(np.mean(rank_match)), 4)},
        "counterfactual_1pass_g": {"real_both_flip_count": int(sum(cf["real_flip"])), "n_real": len(cf["real_flip"]),
                                   "real_signed_delta": _ci0(cf["real_delta"]),
                                   "sham_flip_rate": round(float(np.mean(cf["sham_flip"])) if cf["sham_flip"] else 0.0, 4),
                                   "sham_signed_delta": _ci0(cf["sham_delta"]), "n_sham": len(cf["sham_flip"]),
                                   "n_sham_skipped": int(n_sham_skipped)},
        "seconds": round(time.perf_counter() - t0, 2),
    }
    raw.close()
    return res


def run_tasks_code_panel(*, open_budget: int = 10, q2: int = 3, hop1_seeds: int = 6,
                         encoder_kind: str = "bge") -> dict[str, Any]:
    t0 = time.perf_counter()
    K, Q2, H = int(open_budget), int(q2), int(hop1_seeds)
    raw_files, tasks = load_tasks_code(TASKS_CODE_DIR, "dev")
    enc = _CachedQueryEncoder(make_tier0_encoder(encoder_kind))
    t_b = time.perf_counter()
    atlas = build_tier0(raw_files, enc)
    t_b = time.perf_counter() - t_b
    snap, state = atlas.snapshot, atlas.head().payload
    ptr_map = {int(u): state.pointers[int(u)] for u in state.active_ids}
    active = {u: p.binding_sha256 for u, p in ptr_map.items()}
    tok = _make_tok_encoder(encoder_kind)
    corpus_tok = _CachedTok(tok)  # one corpus encode shared by the k=16 and k=24 banks
    t_e = time.perf_counter()
    b16, sync_report = SalientBank.sync_from_snapshot(snap, raw_files, corpus_tok, k_slots=16, df_max_frac=DF_MAX_FRAC)
    b24, _ = SalientBank.sync_from_snapshot(snap, raw_files, corpus_tok, k_slots=24, df_max_frac=DF_MAX_FRAC)
    t_e = time.perf_counter() - t_e
    del corpus_tok
    t_g = time.perf_counter()
    g = b16.compile_world_state(**G_B)
    t_g = time.perf_counter() - t_g
    gsh = shuffle_g(g, np.random.default_rng(SEED))
    qtok = _CachedTok(tok)
    questions = [t["question"] for t in tasks]
    enc.encode_queries(questions)
    qtok.encode_tokens(questions, is_query=True)

    def lookup(text: str, k: int = K) -> Any:
        return atlas.orient(text, k=k, n_seeds=k, steps=0, transport_quota=0, empty_seed_floor=0.0)

    one_pass = {"U16_G0_1pass": (b16, False), "U24_matched_G0_1pass": (b24, False), "U16_G_shuf_1pass": (gsh, True),
                "U16_G_local_1pass": (g, True)}
    quota = {"atlas_tier0_plus_G_shuf_quota": gsh, "atlas_tier0_plus_G_local_quota": g}
    rows: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS_B}
    with tempfile.TemporaryDirectory(prefix="atlas_g_frozen_") as root:
        paths = {}
        for sid, data in raw_files.items():
            paths[sid] = Path(root) / sid
            paths[sid].parent.mkdir(parents=True, exist_ok=True)
            paths[sid].write_bytes(data)
        for arm in ARMS_B:
            for task in tasks:
                q, ledger, seen, extra = task["question"], OpenLedger(paths, max_calls=K, max_bytes=K * 2048), set(), {}
                t_q = time.perf_counter()
                if arm == "atlas_sig_2hop":
                    h1 = lookup(q)
                    clue = clean_clue(signature_clue(state, h1.pointers[:H], q))
                    h2 = lookup(hop2_query(q, clue), K + Q2) if clue else None
                    ptrs, _, _, added = merge_two_hop(h1, h2, k=K, hop2_quota=Q2)
                    extra.update(hop2_added=added, clue=clue)
                elif arm in one_pass:
                    b, use = one_pass[arm]
                    o = b.score_one_pass(q, qtok, active, use_world_state=use, g_weight=GW_B)
                    ptrs = [ptr_map[u] for u in o["ranked_total"][:K]]
                else:
                    h1 = lookup(q)
                    o = quota[arm].score_one_pass(q, qtok, active, g_weight=GW_B)
                    ptrs, _, _, added = merge_salient_hop2(h1, o, ptr_map, k=K, hop2_quota=Q2)
                    extra.update(hop2_added=added, clue="world_state")
                docs, _ = open_pointers(ledger, ptrs, limit=K, seen=seen)
                row = task_outcome(docs, task)
                row.update(latency_ms=(time.perf_counter() - t_q) * 1000.0, calls=ledger.calls, verified=ledger.verified,
                           rejected=ledger.rejected, denied=ledger.budget_denied, bytes=ledger.bytes_read, **extra)
                if ledger.calls > K:
                    raise AssertionError(f"{arm}: {ledger.calls} opens > K={K}")
                rows[arm].append(row)
    tok.close()
    enc.close()
    pairs = (("U16_G_local_1pass", "U24_matched_G0_1pass"), ("U16_G_local_1pass", "U16_G_shuf_1pass"),
             ("atlas_tier0_plus_G_local_quota", "atlas_tier0_plus_G_shuf_quota"),
             ("atlas_tier0_plus_G_local_quota", "atlas_sig_2hop"))
    return {
        "config": {"split": "dev", "open_budget_k": K, "q2": Q2, "hop1_seeds": H, "n_tasks": len(tasks),
                   "n_corpus_files": len(raw_files), "n_atlas_units": len(ptr_map), "tier0_encoder": snap.encoder_id,
                   "salient_encoder": tok.model_id, "l0_alpha": L0_ALPHA, "g_compile": G_B, "g_weight": GW_B,
                   "latency": "question vectors pre-encoded for all arms; lookups, scoring and opens timed",
                   "ledger": f"OpenLedger(max_calls={K}, max_bytes={K * 2048}), sha256-verified"},
        "tier0_build_seconds": round(t_b, 2), "salient_encode_seconds": round(t_e, 2),
        "g_compile_seconds": round(t_g, 2), "salient_sync_report": sync_report,
        "units_with_g": int(g.g_slot_mask.any(axis=1).sum()),
        "bank_mb": {"U16": round(npz_kb(b16) / 1024.0, 3), "U24": round(npz_kb(b24) / 1024.0, 3),
                    "U16+G": round(npz_kb(g) / 1024.0, 3)},
        "results": {a: summarize_arm(rows[a], open_budget=K) for a in ARMS_B},
        "paired": {f"{t}_vs_{c}": paired_stats(rows[t], rows[c]) for t, c in pairs},
        "seconds": round(time.perf_counter() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--part", choices=("all", "synthetic", "tasks_code"), default="all")
    p.add_argument("--encoder", choices=("bge", "nomic"), default="bge")
    p.add_argument("--n-worlds", type=int, default=32)
    p.add_argument("--output", type=Path, default=ROOT / "atlas/benchmarks/results/salient_world_state_receipt.json")
    a = p.parse_args(argv)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    rec: dict[str, Any] = {"benchmark": "salient_world_state", "git_commit": commit, "part": a.part, "encoder": a.encoder}
    if a.part in ("all", "synthetic"):
        rec["synthetic"] = run_synthetic_panel(n_worlds=a.n_worlds, encoder_kind=a.encoder)
        for arm, d in rec["synthetic"]["arms"].items():
            print(f"  A {arm:20s} " + " ".join(f"{k}={v:.3f}" for k, v in d.items()))
    if a.part in ("all", "tasks_code"):
        rec["tasks_code"] = run_tasks_code_panel(encoder_kind=a.encoder)
        for arm, d in rec["tasks_code"]["results"].items():
            print(f"  B {arm:32s} complete={d['complete_count']}/{d['n_tasks']} rec={d['mean_doc_recall']:.3f} "
                  f"p50={d['latency_p50_ms']:.1f}ms p95={d['latency_p95_ms']:.1f}ms")
    blob = json.dumps(rec, separators=(",", ":"))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(blob, encoding="utf-8")
    print(f"# receipt {len(blob.encode())} bytes -> {a.output}")
    if len(blob.encode()) >= RECEIPT_LIMIT:
        print(f"# WARNING: receipt exceeds {RECEIPT_LIMIT} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
