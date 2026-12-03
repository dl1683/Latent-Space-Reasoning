"""Salient-(1+K) INT8 2-hop benchmark: fresh synthetic counterfactual worlds + held-out tasks_code panel.

Part A (`synthetic`): fresh 4-decoy multi-query worlds (seed 20261203, disjoint from Run 2b's 20261202);
arms bm25 / bge_global_only / matryoshka_8_span_avg / salient16 / salient24 on identical worlds, plus
order invariance, real-vs-sham counterfactual bridge swap (hop-1 anchor pinned to u1), and bridge-vs-filler
slot cosine (salient slots vs 8 span averages).
Part B (`tasks_code`): 203 held-out dev tasks at equal verified-open budget K, gate4b CPU arms reproduced
verbatim (blind_bm25, atlas_sig_2hop, iter_hybrid_reseed_strong) vs BGE global, standalone salient, and
the zero-fit quota merge (Tier-0 hop-1 + salient hop-2). CPU only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any, Sequence

import numpy as np

from atlas.benchmarks.gate4a_code_panel import ROOT, TASKS_CODE_DIR, _CachedQueryEncoder, _UnitBm25
from atlas.benchmarks.gate4b_latent_2hop_panel import (
    RRF_K, SNIPPET_CHARS, build_tier0, load_tasks_code, make_tier0_encoder, open_pointers, paired_stats,
    signature_clue, summarize_arm, task_outcome,
)
from atlas.benchmarks.train_gist_memory import _FILLERS, name_pools
from atlas.benchmarks.train_gist_pointer import (
    auroc, bm25_rank_units, make_multi_query_world, paired_bootstrap_ci, score_ranking,
)
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.embed import discover_default_bge_snapshot
from atlas.engine import clean_clue, hop2_query, merge_two_hop
from atlas.salient import (
    ANCHOR_TEMP, W_HOP2, LocalTokenStateEncoder, SalientBank, _l2, hop1_arrays, hop2_arrays, merge_salient_hop2,
    word_id,
)

SEED, RUN2B_SEED = 20261203, 20261202
SPLIT = "heldout"  # generator defines only train/heldout; the predeclared test worlds are heldout @ fresh seed
MAX_LEN = 512  # synthetic units and code spans exceed 256 BGE tokens; never truncate planted facts
L0_ALPHA = 0.25  # word state = L2(0.25 * layer-0 mean + 0.75 * last-layer mean)
DF_MAX_FRAC = 0.15
RECEIPT_LIMIT = 60_000
ARMS_A = ("bm25", "bge_global_only", "matryoshka_8_span_avg", "salient16_int8_2hop", "salient24_int8_2hop")
ARMS_B = ("blind_bm25", "atlas_sig_2hop", "iter_hybrid_reseed_strong", "bge_global_only",
          "salient16_int8_standalone", "atlas_salient_2hop_quota")
SCOPE_NOTE = ("Document-level retrieval evidence for stronger unit representation U (Salient-(1+K) INT8) + "
              "query-time 2-hop reader H_q; does not yet claim persistent query-independent G=J(U).")


class _CachedTok:
    """Token-state cache by (text, is_query) so all arms see identical states (one encode per text)."""

    def __init__(self, inner: Any) -> None:
        self.inner, self._c = inner, {}

    model_id = property(lambda self: self.inner.model_id)
    dim = property(lambda self: self.inner.dim)

    def encode_tokens(self, texts: Sequence[str], *, is_query: bool = False) -> list[Any]:
        miss = [t for t in dict.fromkeys(texts) if (t, is_query) not in self._c]
        for t, st in zip(miss, self.inner.encode_tokens(miss, is_query=is_query) if miss else []):
            self._c[(t, is_query)] = st
        return [self._c[(t, is_query)] for t in texts]


def _stats(xs: Sequence[float]) -> dict[str, float]:
    a = np.asarray(xs, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": round(float(a.mean()), 4), "p50": round(float(np.percentile(a, 50)), 4),
            "p90": round(float(np.percentile(a, 90)), 4)}


def _span_avg(st: Any, n_spans: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Diagnostic Matryoshka-style baseline: 8 equal-span averages of the contextual token states."""
    t, h = st.token_vecs.shape
    edges = np.linspace(0, t, n_spans + 1).astype(int)
    vecs, mask, pos = np.zeros((n_spans, h), np.float32), np.zeros(n_spans, bool), np.zeros(n_spans, np.uint16)
    for j in range(n_spans):
        a, b = edges[j], edges[j + 1]
        if b > a:
            vecs[j], mask[j], pos[j] = st.token_vecs[a:b].mean(0), True, (a + b - 1) // 2
    return _l2(vecs), mask, pos


def _reader(summ, slots, mask, pos, sw, tid, br, qs, q_idf, anchors: Sequence[int] | None = None
            ) -> dict[str, np.ndarray]:
    """The same hop-1/hop-2 reader as `SalientBank.score_two_hop`, over arbitrary slot arrays."""
    q_tok = np.asarray(qs.token_vecs, np.float32)
    _, _, hop1 = hop1_arrays(summ, slots, mask, qs.summary, q_tok, q_idf)
    if anchors is None:
        top = np.lexsort((np.arange(len(hop1)), -hop1.astype(np.float64)))[:4]
        z = hop1[top].astype(np.float64) * ANCHOR_TEMP
        anchors, w = top.tolist(), (np.exp(z - z.max()) / np.exp(z - z.max()).sum()).tolist()
    else:
        w = [1.0] * len(anchors)
    hop2 = hop2_arrays(slots, mask, pos, sw, tid, br, q_tok, qs.token_ids, anchors, w)
    return {"hop1": hop1, "hop2": hop2, "total": hop1 + W_HOP2 * hop2}


def _matryoshka(states: Sequence[Any]) -> tuple[np.ndarray, ...]:
    """Span-average arrays; dummy -1 tids + all-False connector mask -> plain span-window hop-2 fallback."""
    sp = [_span_avg(s) for s in states]
    slots = np.stack([s[0] for s in sp])
    return (np.stack([s.summary for s in states]), slots, np.stack([s[1] for s in sp]), np.stack([s[2] for s in sp]),
            np.ones(slots.shape[:2], np.float32), np.full(slots.shape[:2], -1, np.int64),
            np.zeros(slots.shape[:2], bool))


def _bank_arrays(bank: SalientBank) -> tuple[np.ndarray, ...]:
    summ, slots = bank._mats()
    return summ, slots, bank.slot_mask, bank.slot_pos, bank.slot_w, bank.slot_tid, bank.slot_is_bridge


def _filler_regexes() -> list[re.Pattern[str]]:
    out = []
    for t in _FILLERS[SPLIT]:
        pat = re.escape(t)
        for key, rx in (("x", r"(?P<x>[A-Z][a-z]+)"), ("y", r"[A-Z][a-z]+"), ("p", r"[A-Z][a-z]+"), ("n", r"\d+")):
            pat = pat.replace(re.escape("{" + key + "}"), rx)
        out.append(re.compile(pat))
    return out


def _sham(world: Any, regs: Sequence[re.Pattern[str]], pool: Sequence[str]) -> tuple[str, str] | None:
    """Filler-only edit of u1: swap ONE filler-sentence entity for an unused name (query/bridge untouched)."""
    u1, swapped = world.bridge_swap[0], world.bridge_swap[1]
    text = world.units[u1]
    every = " ".join(world.units) + " " + swapped
    for rg in regs:
        m = rg.search(text)
        if m:
            new = next(n for n in pool if n not in every)
            return text[:m.start("x")] + new + text[m.end("x"):], m.group("x")
    return None


def _token_rows(ids: np.ndarray, names: Sequence[str]) -> list[int]:
    """Rows of a word-level TokenStates whose stable word id matches any of `names` (one vector per word)."""
    return np.flatnonzero(np.isin(ids, np.array([word_id(nm) for nm in names], np.int64))).tolist()


def _bridge_scores(enc, bank_fn, texts, u1, q):
    """Hop-2 score vector with the hop-1 anchor pinned to u1, for salient16 and matryoshka."""
    states = enc.encode_tokens(texts)
    qs = enc.encode_tokens([q], is_query=True)[0]
    bank = bank_fn(texts)
    return {"salient16_int8_2hop": _reader(*_bank_arrays(bank), qs, bank.query_idf(qs.token_ids), [u1])["hop2"],
            "matryoshka_8_span_avg": _reader(*_matryoshka(states), qs, bank.query_idf(qs.token_ids), [u1])["hop2"]}


def run_synthetic_panel(*, n_worlds: int = 32) -> dict[str, Any]:
    t0 = time.perf_counter()
    mk = lambda seed, i: make_multi_query_world(SPLIT, i, seed=seed, n_units=16, n_chains=3, n_decoys=4)  # noqa: E731
    worlds = [mk(SEED, i) for i in range(n_worlds)]
    old = [mk(RUN2B_SEED, i) for i in range(max(n_worlds, 64))]
    h = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731
    shared_units = {h(u) for w in worlds for u in w.units} & {h(u) for w in old for u in w.units}
    shared_worlds = {h("\n".join(w.units)) for w in worlds} & {h("\n".join(w.units)) for w in old}
    shared_q = {q.question for w in worlds for q in w.queries} & {q.question for w in old for q in w.queries}
    assert not shared_units and not shared_worlds, "fresh worlds overlap Run 2b fixtures"
    raw = LocalTokenStateEncoder(discover_default_bge_snapshot(), device="cpu", max_length=MAX_LEN, batch_size=16,
                                 l0_alpha=L0_ALPHA)
    enc = _CachedTok(raw)
    regs, pool = _filler_regexes(), name_pools(SPLIT)[0]
    metrics = ("complete@2", "complete@4", "hop2_recall@2", "hop2_recall@4", "suff_auroc")
    per = {a: {m: [] for m in metrics} for a in ARMS_A}
    drift, rank_match = [], []
    cf = {a: {k: [] for k in ("real_delta", "real_flip", "sham_delta", "sham_flip")}
          for a in ("salient16_int8_2hop", "matryoshka_8_span_avg")}
    cos = {a: {"bridge": [], "filler": []} for a in cf}
    n_sham_skipped = 0
    for w in worlds:
        texts, uids = list(w.units), list(range(len(w.units)))
        binds = [h(f"{u}:{t}") for u, t in zip(uids, texts)]
        act = dict(zip(uids, binds))
        build = lambda tx, k=16: SalientBank.build(uids, binds, tx, enc, k_slots=k, df_max_frac=DF_MAX_FRAC)  # noqa: E731
        banks = {"salient16_int8_2hop": build(texts), "salient24_int8_2hop": build(texts, 24)}
        n_u = len(uids)
        rev_act = {n_u - 1 - u: b for u, b in act.items()}
        rev = SalientBank.build([n_u - 1 - u for u in uids], binds, texts, raw, k_slots=16, df_max_frac=DF_MAX_FRAC)
        states = enc.encode_tokens(texts)
        mat = _matryoshka(states)
        ans = {a: ([], []) for a in ARMS_A}  # (labels, sufficiency scores)
        world_rows = {a: {m: [] for m in metrics[:4]} for a in ARMS_A}
        for fq in w.queries:
            qs = enc.encode_tokens([fq.question], is_query=True)[0]
            out: dict[str, tuple[np.ndarray, float]] = {}
            s = bm25_rank_units(texts, fq.question)
            out["bm25"] = (s, float(s.max()))
            sem = mat[0] @ qs.summary
            out["bge_global_only"] = (sem, float(sem.max()))
            r = _reader(*mat, qs, banks["salient16_int8_2hop"].query_idf(qs.token_ids))
            out["matryoshka_8_span_avg"] = (r["total"], float(r["hop1"].max() + r["hop2"].max()))
            for a, b in banks.items():
                o = b.score_two_hop(fq.question, enc, act)
                out[a] = (o["total_scores"], float(o["hop1_scores"].max() + o["hop2_scores"].max()))
                if a == "salient16_int8_2hop":
                    o2 = rev.score_two_hop(fq.question, enc, rev_act)
                    drift.append(float(np.max(np.abs(o["total_scores"] - o2["total_scores"][::-1]))))
                    rank_match.append(float(o["ranked_total"] == [n_u - 1 - u for u in o2["ranked_total"]]))
            for a, (sc, suff) in out.items():
                ans[a][0].append(int(fq.kind == "answerable"))
                ans[a][1].append(suff)
                if fq.kind == "answerable":
                    m = score_ranking(sc.tolist(), fq.fact_groups, ks=(2, 4), hop2_idx=fq.hop2_idx)
                    for k in (2, 4):
                        world_rows[a][f"complete@{k}"].append(m[f"complete@{k}"])
                        world_rows[a][f"hop2_recall@{k}"].append(m[f"hop2@{k}"])
        for a in ARMS_A:
            for m, v in world_rows[a].items():
                per[a][m].append(float(np.mean(v)))
            per[a]["suff_auroc"].append(auroc(*ans[a]))
        # counterfactual bridge swap vs filler-only sham (hop-1 anchor pinned to u1)
        u1, swapped, ha, hb = w.bridge_swap
        q0 = next(q.question for q in w.queries if q.hop1_idx == u1)
        sham = _sham(w, regs, pool)
        base = _bridge_scores(enc, build, texts, u1, q0)
        variants = [("real", swapped)] + ([("sham", sham[0])] if sham else [])
        n_sham_skipped += sham is None
        for tag, new_u1 in variants:
            tx = list(texts)
            tx[u1] = new_u1
            alt = _bridge_scores(enc, build, tx, u1, q0)
            for a in cf:
                s0, s1 = base[a], alt[a]
                cf[a][f"{tag}_delta"].append(float((s0[ha] - s0[hb]) - (s1[ha] - s1[hb])))
                cf[a][f"{tag}_flip"].append(float(s0[ha] > s0[hb] and s1[hb] > s1[ha]))
        # bridge vs filler token preservation in u1's slots
        words = lambda t: set(re.findall(r"[A-Za-z]+", t))  # noqa: E731
        bridge = sorted(words(texts[u1]) - words(swapped))
        filler = [sham[1]] if sham else []
        st = states[u1]
        slot_sets = {"salient16_int8_2hop": banks["salient16_int8_2hop"]._mats()[1][u1][banks["salient16_int8_2hop"].slot_mask[u1]],
                     "matryoshka_8_span_avg": mat[1][u1][mat[2][u1]]}
        for kind, names in (("bridge", bridge), ("filler", filler)):
            rows = _token_rows(st.token_ids, names)
            for a, sl in slot_sets.items():
                if rows and len(sl):
                    cos[a][kind].extend((st.token_vecs[rows] @ sl.T).max(axis=1).tolist())
    ref = "salient16_int8_2hop"
    res: dict[str, Any] = {
        "config": {"split": SPLIT, "seed": SEED, "n_worlds": n_worlds, "n_units": 16, "n_chains": 3, "n_decoys": 4,
                   "encoder": raw.model_id, "l0_alpha": L0_ALPHA, "df_max_frac": DF_MAX_FRAC,
                   "df_cap_per_world": {"formula": "max(df_max_frac * n, min(0.5 * n, 4.0))",
                                        "value_n16": max(DF_MAX_FRAC * 16, min(0.5 * 16, 4.0))}},
        "disjointness_vs_run2b": {"run2b_seed": RUN2B_SEED, "run2b_worlds_checked": len(old),
                                  "shared_unit_texts": len(shared_units), "shared_world_hashes": len(shared_worlds),
                                  "shared_questions": len(shared_q),
                                  "note": "Run 2b filled units with a Qwen token counter; unit/world hashes here use "
                                          "the approx counter; questions (sampled before filling) are counter-free and may repeat by "
                                          "chance (finite name pool x 6 templates; zero-fit arms, so not leakage)"},
        "arms": {a: {m: round(float(np.mean(v)), 4) for m, v in per[a].items()} for a in ARMS_A},
        f"paired_{ref}_vs": {a: {m: paired_bootstrap_ci(per[ref][m], per[a][m]) for m in metrics}
                             for a in ARMS_A if a != ref},
        "order_invariance": {"arm": ref, "protocol": "uids relabelled N-1-i, uncached reversed-batch encode, compared by text",
                             "max_abs_score_drift": round(float(max(drift)), 7),
                             "rank_exact_match_rate": round(float(np.mean(rank_match)), 4)},
        "counterfactual": {a: {"real_signed_delta": paired_bootstrap_ci(v["real_delta"], [0.0] * len(v["real_delta"])),
                               "real_both_flip_count": int(sum(v["real_flip"])), "n_real": len(v["real_flip"]),
                               "sham_signed_delta": paired_bootstrap_ci(v["sham_delta"], [0.0] * len(v["sham_delta"])),
                               "sham_flip_rate": round(float(np.mean(v["sham_flip"])) if v["sham_flip"] else 0.0, 4),
                               "n_sham": len(v["sham_flip"])} for a, v in cf.items()},
        "n_sham_skipped": int(n_sham_skipped),
        "bridge_vs_filler_cos": {a: {k: _stats(v) for k, v in d.items()} for a, d in cos.items()},
        "seconds": round(time.perf_counter() - t0, 2),
    }
    raw.close()
    return res


def run_tasks_code_panel(*, open_budget: int = 10, q2: int = 3, hop1_seeds: int = 6,
                         max_tasks: int | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    K, Q2, H = int(open_budget), int(q2), int(hop1_seeds)
    if not (K >= 2 and 1 <= Q2 < K and 1 <= H <= K - Q2):
        raise ValueError("need K>=2, 1<=q2<K, 1<=hop1_seeds<=K-q2")
    n1 = K - Q2
    raw_files, tasks = load_tasks_code(TASKS_CODE_DIR, "dev")
    tasks = tasks[:max_tasks] if max_tasks else tasks
    enc = _CachedQueryEncoder(make_tier0_encoder("bge"))
    t_b = time.perf_counter()
    atlas = build_tier0(raw_files, enc)
    t_b = time.perf_counter() - t_b
    snap, state = atlas.snapshot, atlas.head().payload
    unit_ptrs = [snap._pointer_at(u) for u in range(int(snap._n))]
    unit_texts = []
    for p in unit_ptrs:
        span = raw_files[p.source_id][p.byte_start:p.byte_end]
        if hashlib.sha256(span).hexdigest() != p.sha256:
            raise RuntimeError(f"Unit pointer SHA-256 verification failed on {p.source_id}")
        unit_texts.append(span.decode("utf-8", errors="replace"))
    bm25 = _UnitBm25(unit_texts)
    ptr_map = {int(u): state.pointers[int(u)] for u in state.active_ids}
    active = {u: p.binding_sha256 for u, p in ptr_map.items()}
    tok = LocalTokenStateEncoder(discover_default_bge_snapshot(), device="cpu", max_length=MAX_LEN, batch_size=16,
                                 l0_alpha=L0_ALPHA)
    t_e = time.perf_counter()
    bank, sync_report = SalientBank.sync_from_snapshot(snap, raw_files, tok, k_slots=16, df_max_frac=DF_MAX_FRAC)
    t_e = time.perf_counter() - t_e
    with tempfile.TemporaryDirectory(prefix="atlas_salient_") as td:
        bank_mb = bank.save(Path(td) / "salient_bank.npz").stat().st_size / 2**20

    qtok = _CachedTok(tok)  # corpus sync used the raw encoder; queries are pre-encoded for every arm alike
    questions = [t["question"] for t in tasks]
    enc.encode_queries(questions)
    qtok.encode_tokens(questions, is_query=True)
    # bge_global_only = summary cosine only over custody-admitted rows (no token MaxSim / hop-2 work)
    adm = np.flatnonzero([active.get(int(u)) == b for u, b in zip(bank.unit_ids.tolist(), bank.bindings.tolist())])
    adm_uids, adm_summ = bank.unit_ids[adm], bank._mats()[0][adm]

    def lookup(text: str, k: int = K) -> Any:
        return atlas.orient(text, k=k, n_seeds=k, steps=0, transport_quota=0, empty_seed_floor=0.0)

    rows: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS_B}
    with tempfile.TemporaryDirectory(prefix="atlas_salient_frozen_") as root:
        paths = {}
        for sid, data in raw_files.items():
            paths[sid] = Path(root) / sid
            paths[sid].parent.mkdir(parents=True, exist_ok=True)
            paths[sid].write_bytes(data)
        for arm in ARMS_B:
            for task in tasks:
                q, ledger, seen, extra = task["question"], OpenLedger(paths, max_calls=K, max_bytes=K * 2048), set(), {}
                t_q = time.perf_counter()
                if arm == "blind_bm25":
                    docs, _ = open_pointers(ledger, [unit_ptrs[u] for u in bm25.search(q, top_k=K)], limit=K, seen=seen)
                elif arm == "atlas_sig_2hop":
                    h1 = lookup(q)
                    clue = clean_clue(signature_clue(state, h1.pointers[:H], q))
                    h2 = lookup(hop2_query(q, clue), K + Q2) if clue else None
                    ptrs, _, _, added = merge_two_hop(h1, h2, k=K, hop2_quota=Q2)
                    docs, _ = open_pointers(ledger, ptrs, limit=K, seen=seen)
                    extra.update(hop2_added=added, clue=clue)
                elif arm == "iter_hybrid_reseed_strong":
                    h1 = lookup(q)
                    docs, snips = open_pointers(ledger, h1.pointers[:n1], limit=n1, seen=seen)
                    h2 = lookup(q + "\n" + "\n".join(snips), K + Q2) if snips else None
                    ptrs, _, _, added = merge_two_hop(h1, h2, k=K, hop2_quota=Q2)
                    d2, _ = open_pointers(ledger, ptrs[n1:], limit=K - ledger.calls, seen=seen)
                    docs += d2
                    extra.update(hop2_added=added, clue="reseed" if snips else "")
                elif arm == "bge_global_only":
                    sem = adm_summ @ np.asarray(qtok.encode_tokens([q], is_query=True)[0].summary, np.float32)
                    order = np.lexsort((adm_uids, -sem.astype(np.float64)))[:K]
                    docs, _ = open_pointers(ledger, [ptr_map[int(adm_uids[j])] for j in order], limit=K, seen=seen)
                elif arm == "salient16_int8_standalone":
                    o = bank.score_two_hop(q, qtok, active)
                    docs, _ = open_pointers(ledger, [ptr_map[u] for u in o["ranked_total"][:K]], limit=K, seen=seen)
                else:
                    h1 = lookup(q)  # hop-2 anchors = Tier-0's first H hop-1 seeds (same H as atlas_sig_2hop)
                    o = bank.score_two_hop(q, qtok, active, anchor_unit_ids=[p.unit_id for p in h1.pointers[:H]],
                                           top_anchors=H)
                    ptrs, _, _, added = merge_salient_hop2(h1, o, ptr_map, k=K, hop2_quota=Q2)
                    docs, _ = open_pointers(ledger, ptrs, limit=K, seen=seen)
                    extra.update(hop2_added=added, clue="salient")
                row = task_outcome(docs, task)
                row.update(latency_ms=(time.perf_counter() - t_q) * 1000.0, calls=ledger.calls, verified=ledger.verified,
                           rejected=ledger.rejected, denied=ledger.budget_denied, bytes=ledger.bytes_read, **extra)
                if ledger.calls > K:
                    raise AssertionError(f"{arm}: {ledger.calls} opens > K={K}")
                rows[arm].append(row)
    tok.close()
    enc.close()
    return {
        "scope_note": SCOPE_NOTE,
        "config": {"split": "dev", "open_budget_k": K, "q2": Q2, "hop1_seeds": H, "n_tasks": len(tasks),
                   "n_corpus_files": len(raw_files), "n_atlas_units": len(unit_ptrs), "tier0_encoder": snap.encoder_id,
                   "salient_encoder": tok.model_id, "l0_alpha": L0_ALPHA, "k_slots": 16, "rrf_k": RRF_K,
                   "snippet_chars": SNIPPET_CHARS,
                   "latency": "question vectors pre-encoded for all arms; lookups, salient scoring and opens timed",
                   "ledger": f"OpenLedger(max_calls={K}, max_bytes={K * 2048}), sha256-verified"},
        "tier0_build_seconds": round(t_b, 2), "salient_encode_seconds": round(t_e, 2),
        "salient_sync_report": sync_report, "salient_bank_mb": round(bank_mb, 3),
        "results": {a: summarize_arm(rows[a], open_budget=K) for a in ARMS_B},
        "paired": {f"{t}_vs_{c}": paired_stats(rows[t], rows[c])
                   for t in ("atlas_salient_2hop_quota", "salient16_int8_standalone")
                   for c in ("atlas_sig_2hop", "iter_hybrid_reseed_strong", "bge_global_only")},
        "seconds": round(time.perf_counter() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("--part", choices=("all", "synthetic", "tasks_code"), default="all")
    p.add_argument("--n-worlds", type=int, default=32)
    p.add_argument("--open-budget", type=int, default=10)
    p.add_argument("--q2", type=int, default=3)
    p.add_argument("--hop1-seeds", type=int, default=6)
    p.add_argument("--max-tasks", type=int, default=None)
    p.add_argument("--output", type=Path, default=ROOT / "atlas/benchmarks/results/salient_2hop_receipt.json")
    a = p.parse_args(argv)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    rec: dict[str, Any] = {"benchmark": "salient_2hop", "git_commit": commit, "part": a.part, "scope_note": SCOPE_NOTE}
    if a.part in ("all", "synthetic"):
        rec["synthetic"] = run_synthetic_panel(n_worlds=a.n_worlds)
        for arm, d in rec["synthetic"]["arms"].items():
            print(f"  A {arm:24s} " + " ".join(f"{k}={v:.3f}" for k, v in d.items()))
    if a.part in ("all", "tasks_code"):
        rec["tasks_code"] = run_tasks_code_panel(open_budget=a.open_budget, q2=a.q2, hop1_seeds=a.hop1_seeds,
                                                 max_tasks=a.max_tasks)
        for arm, d in rec["tasks_code"]["results"].items():
            print(f"  B {arm:26s} complete={d['complete_count']}/{d['n_tasks']} rec={d['mean_doc_recall']:.3f} "
                  f"lexmiss_rec={d['lexmiss_mean_recall']:.3f} p50={d['latency_p50_ms']:.1f}ms")
    blob = json.dumps(rec, separators=(",", ":"))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(blob, encoding="utf-8")
    print(f"# receipt {len(blob.encode())} bytes -> {a.output}")
    if len(blob.encode()) >= RECEIPT_LIMIT:
        print(f"# WARNING: receipt exceeds {RECEIPT_LIMIT} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
