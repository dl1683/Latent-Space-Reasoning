"""Budget-matched 1-shot, 2-step, and 3-step loop runner and open-ledger scorer.

Scores ONLY the exact unique units opened by each trajectory (no artificial suffix
padding enters feedback or earns credit). Supports both exact unique-unit budgets
(U in {20, 50, 100}) and exact token budgets (2,048 delivered tokens, with step
carryover and stop-at-cap semantics identical to Round-2 flat evaluation).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import time
from typing import Any, Callable, Sequence

import numpy as np

from .core import NextNeedQuery, NextNeedResult, ReadUnit


def tie_ranks_from_keys(keys: np.ndarray) -> np.ndarray:
    """Convert string sort keys (e.g. unit SHA-256) into exact integer tie ranks."""
    order = np.argsort(keys, kind="mergesort")
    ranks = np.empty(len(keys), dtype=np.int64)
    ranks[order] = np.arange(len(keys), dtype=np.int64)
    return ranks


def stable_rank_fast(scores: np.ndarray, tie_rank: np.ndarray) -> np.ndarray:
    """Exact tie-break parity with ``np.lexsort((keys, -scores))`` in integer time."""
    if scores.shape != tie_rank.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid score array or non-finite scores")
    return np.lexsort((tie_rank, -scores))


class BM25Index:
    """Exact D2 BM25 formula matching ``probes/space/score.py`` and ``e2e0/harness.py``."""

    def __init__(self, texts: Sequence[str], token_re: Any, words_fn: Callable[[str], set[str]]) -> None:
        self.words_fn = words_fn
        self.count = len(texts)
        lengths = np.empty(self.count, dtype=np.float32)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, text in enumerate(texts):
            bag = Counter(m.group().casefold() for m in token_re.finditer(text))
            lengths[i] = float(sum(bag.values()))
            for term, freq in bag.items():
                postings[term].append((i, freq))
        avg_len = max(1.0, float(lengths.mean())) if self.count else 1.0
        scale = 1.2 * (0.25 + 0.75 * lengths / avg_len)
        self.index: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for term, hits in postings.items():
            arr = np.asarray(hits, dtype=np.int64)
            idx = arr[:, 0]
            cnt = arr[:, 1].astype(np.float32)
            idf = float(np.log1p((self.count - len(idx) + 0.5) / (len(idx) + 0.5)))
            self.index[term] = (idx, (idf * 2.2 * cnt / (cnt + scale[idx])).astype(np.float32))

    def score(self, query: str) -> np.ndarray:
        out = np.zeros(self.count, dtype=np.float32)
        for term in sorted(self.words_fn(query)):
            hit = self.index.get(term)
            if hit is not None:
                idx, weights = hit
                out[idx] += weights
        return out


@dataclass
class CorpusBank:
    """Persistent numeric corpus bank (zero strings required for dense retrieval)."""

    vectors: np.ndarray
    tie_rank: np.ndarray
    late_vectors: np.ndarray | None = None
    corpus_mean: np.ndarray | None = None
    bm25: BM25Index | None = None

    def __post_init__(self) -> None:
        if self.vectors.ndim != 2 or not np.isfinite(self.vectors).all():
            raise ValueError("Invalid CorpusBank vectors")
        if self.tie_rank.shape != (len(self.vectors),):
            raise ValueError("tie_rank length mismatch")
        if self.late_vectors is not None and self.late_vectors.shape != self.vectors.shape:
            raise ValueError("late_vectors shape mismatch")
        if self.corpus_mean is None:
            self.corpus_mean = self.vectors.mean(axis=0, dtype=np.float64).astype(np.float32)


@dataclass
class OpenLedger:
    """Exact record of units opened, step boundaries, and verified resource usage."""

    opened: list[int] = field(default_factory=list)
    step_of: dict[int, int] = field(default_factory=dict)
    step_counts: list[int] = field(default_factory=list)
    source_bytes: int = 0
    delivered_bytes: int = 0
    delivered_tokens: int = 0
    dot_products: int = 0
    num_queries_executed: int = 0
    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_thinking_tokens: int = 0
    llm_cost_usd: float = 0.0
    llm_replayed_cost_usd: float = 0.0
    encode_calls: int = 0
    wall_s: float = 0.0
    queries_executed: list[str] = field(default_factory=list)
    step_meta: list[dict[str, Any]] = field(default_factory=list)


def unit_schedule(total_units: int, steps: int) -> tuple[int, ...]:
    """Deterministic equal-total step allocation: 2-step 50/50, 3-step 34/33/33."""
    if steps < 1 or total_units < steps:
        raise ValueError(f"Invalid schedule total_units={total_units}, steps={steps}")
    base, rem = divmod(total_units, steps)
    return tuple(base + (1 if i < rem else 0) for i in range(steps))


def token_schedule(total_tokens: int, steps: int) -> tuple[int, ...]:
    """Deterministic token-budget release schedule across steps (with carryover)."""
    if steps < 1 or total_tokens < steps:
        raise ValueError(f"Invalid token schedule total_tokens={total_tokens}, steps={steps}")
    base, rem = divmod(total_tokens, steps)
    return tuple(base + (1 if i < rem else 0) for i in range(steps))


def _rank_single_query(
    q: NextNeedQuery,
    bank: CorpusBank,
    *,
    retrieval_mode: str = "dense",
) -> tuple[np.ndarray, int]:
    """Return full deterministic unit ranking for one query and dot-product count."""
    n = len(bank.vectors)
    if retrieval_mode == "bm25":
        if bank.bm25 is None or not q.query_text:
            raise ValueError("bm25 retrieval_mode requires BM25Index and query_text")
        return stable_rank_fast(bank.bm25.score(q.query_text), bank.tie_rank), 0

    mat = bank.late_vectors if (q.bank == "late" and bank.late_vectors is not None) else bank.vectors
    if q.vector is None:
        raise ValueError(f"Query rank {q.rank} ({q.kind}) is missing vector for dense scoring")
    dense_scores = mat @ q.vector
    dense_rk = stable_rank_fast(dense_scores, bank.tie_rank)

    if retrieval_mode == "dense":
        return dense_rk, n

    if retrieval_mode == "dense_bm25_rrf":
        if bank.bm25 is None or not q.query_text:
            # Latent queries without text fall back cleanly to dense.
            return dense_rk, n
        lex_scores = bank.bm25.score(q.query_text)
        lex_rk = stable_rank_fast(lex_scores, bank.tie_rank)
        pos = lex_rk[lex_scores[lex_rk] > 0]
        dense_pos = np.empty(n, dtype=np.int64)
        dense_pos[dense_rk] = np.arange(n, dtype=np.int64)
        rrf = 1.0 / (61.0 + dense_pos)
        if len(pos):
            rrf[pos] += 1.0 / (61.0 + np.arange(len(pos), dtype=np.int64))
        return stable_rank_fast(rrf.astype(np.float32), bank.tie_rank), n

    raise ValueError(f"Unknown retrieval_mode: {retrieval_mode!r}")


def combine_query_rankings(
    queries: Sequence[NextNeedQuery],
    bank: CorpusBank,
    *,
    retrieval_mode: str = "dense",
    fusion: str = "round_robin",
) -> tuple[list[np.ndarray], int]:
    """Score each query against the bank and return ordered candidate streams."""
    if not queries:
        raise ValueError("Empty query list")
    rankings: list[np.ndarray] = []
    dots = 0
    for q in queries:
        rk, d = _rank_single_query(q, bank, retrieval_mode=retrieval_mode)
        rankings.append(rk)
        dots += d
    if fusion == "round_robin":
        return rankings, dots
    if fusion == "cross_query_rrf":
        n = len(bank.vectors)
        rrf = np.zeros(n, dtype=np.float64)
        for q, rk in zip(queries, rankings, strict=True):
            pos = np.empty(n, dtype=np.int64)
            pos[rk] = np.arange(n, dtype=np.int64)
            rrf += float(q.weight) / (61.0 + pos)
        return [stable_rank_fast(rrf.astype(np.float32), bank.tie_rank)], dots
    raise ValueError(f"Unknown fusion mode: {fusion!r}")


def _stream_unique_candidates(rankings: Sequence[np.ndarray], seen: set[int]):
    """Yield unseen unit indices in interleaved round-robin order across rankings."""
    ptrs = [0] * len(rankings)
    n_r = len(rankings)
    while True:
        progressed = False
        for i in range(n_r):
            rk = rankings[i]
            while ptrs[i] < len(rk) and int(rk[ptrs[i]]) in seen:
                ptrs[i] += 1
            if ptrs[i] < len(rk):
                uid = int(rk[ptrs[i]])
                ptrs[i] += 1
                if uid not in seen:
                    yield uid
                progressed = True
        if not progressed:
            return


def run_retrieval_loop(
    *,
    bank: CorpusBank,
    step_fn: Callable[[int, Sequence[ReadUnit], Sequence[str]], NextNeedResult],
    read_unit_factory: Callable[[int, int], ReadUnit],
    budget_units: int | None = 20,
    budget_tokens: int | None = None,
    steps: int = 2,
    retrieval_mode: str = "dense",
    fusion: str = "round_robin",
    cost_fn: Callable[[int], tuple[int, int, int]] | None = None,
) -> OpenLedger:
    """Execute a 1-, 2-, or 3-step loop under exact unit or token admission.

    Exactly one of ``budget_units`` or ``budget_tokens`` must be specified.
    For ``budget_tokens``, ``cost_fn(idx) -> (source_bytes, delivered_bytes, tokens)``
    is required and admission uses stop-at-cap with unused-token carryover across
    steps (identical to Round-2's prefix cutoff when ``steps == 1``).
    """
    if (budget_units is None) == (budget_tokens is None):
        raise ValueError("Specify exactly one of budget_units or budget_tokens")
    if budget_tokens is not None and cost_fn is None:
        raise ValueError("budget_tokens requires cost_fn")

    t0 = time.monotonic()
    ledger = OpenLedger()
    seen: set[int] = set()
    read_units: list[ReadUnit] = []
    prev_queries: list[str] = []

    if budget_units is not None:
        sched = unit_schedule(budget_units, steps)
        cum_token_cap = None
    else:
        sched = token_schedule(int(budget_tokens), steps)
        cum_token_cap = 0

    for step_idx, allowance in enumerate(sched, start=1):
        res = step_fn(step_idx, tuple(read_units), tuple(prev_queries))
        ledger.llm_calls += int(res.meta.get("llm_calls", 0))
        ledger.llm_input_tokens += int(res.meta.get("llm_input_tokens", 0))
        ledger.llm_output_tokens += int(res.meta.get("llm_output_tokens", 0))
        ledger.llm_thinking_tokens += int(res.meta.get("llm_thinking_tokens", 0))
        ledger.llm_cost_usd += float(res.meta.get("llm_cost_usd", 0.0))
        ledger.llm_replayed_cost_usd += float(res.meta.get("llm_replayed_cost_usd", 0.0))
        ledger.encode_calls += int(res.meta.get("encode_calls", 0))
        ledger.num_queries_executed += len(res.queries)
        for q in res.queries:
            if q.query_text:
                prev_queries.append(q.query_text)
                ledger.queries_executed.append(q.query_text)

        rankings, dots = combine_query_rankings(
            res.queries, bank, retrieval_mode=retrieval_mode, fusion=fusion
        )
        ledger.dot_products += dots

        opened_this_step = 0
        if budget_units is not None:
            for uid in _stream_unique_candidates(rankings, seen):
                seen.add(uid)
                ledger.opened.append(uid)
                ledger.step_of[uid] = step_idx
                if cost_fn is not None:
                    sb, db, dt = cost_fn(uid)
                    ledger.source_bytes += int(sb)
                    ledger.delivered_bytes += int(db)
                    ledger.delivered_tokens += int(dt)
                read_units.append(read_unit_factory(uid, step_idx))
                opened_this_step += 1
                if opened_this_step >= allowance:
                    break
        else:
            assert cum_token_cap is not None and cost_fn is not None
            cum_token_cap += allowance
            for uid in _stream_unique_candidates(rankings, seen):
                sb, db, dt = cost_fn(uid)
                if ledger.delivered_tokens + int(dt) > cum_token_cap:
                    # Exact stop-at-cap rule matching Round-2 flat admission.
                    break
                seen.add(uid)
                ledger.opened.append(uid)
                ledger.step_of[uid] = step_idx
                ledger.source_bytes += int(sb)
                ledger.delivered_bytes += int(db)
                ledger.delivered_tokens += int(dt)
                read_units.append(read_unit_factory(uid, step_idx))
                opened_this_step += 1

        ledger.step_counts.append(opened_this_step)
        ledger.step_meta.append({
            "step": step_idx,
            "mode": res.mode,
            "queries": len(res.queries),
            "opened": opened_this_step,
            "cumulative_opened": len(ledger.opened),
            "cumulative_tokens": ledger.delivered_tokens,
        })

    ledger.wall_s = time.monotonic() - t0
    return ledger


def score_open_ledger_round2(ledger: OpenLedger, entry: dict[str, Any]) -> dict[str, Any]:
    """Score an actual OpenLedger against Round-2 audited sufficient-need labels."""
    pos_map = {uid: pos for pos, uid in enumerate(ledger.opened, start=1)}
    step_map = ledger.step_of
    needs_out = []
    step_new_hits = [0] * max(1, len(ledger.step_counts))

    for need in entry["needs"]:
        alts = need["alternatives"]
        if not alts:
            needs_out.append({
                "label": need["label"],
                "authority": bool(need["authority"]),
                "zero_overlap": bool(need["zero_overlap"]),
                "satisfied": False,
                "unresolved": True,
                "first_rank": None,
                "first_step": None,
            })
            continue
        best_rank: int | None = None
        best_step: int | None = None
        for suff in alts:
            if suff and all(u in pos_map for u in suff):
                r = max(pos_map[u] for u in suff)
                s = max(step_map[u] for u in suff)
                if best_rank is None or r < best_rank:
                    best_rank, best_step = r, s
        satisfied = best_rank is not None
        if satisfied and best_step is not None and 1 <= best_step <= len(step_new_hits):
            step_new_hits[best_step - 1] += 1
        needs_out.append({
            "label": need["label"],
            "authority": bool(need["authority"]),
            "zero_overlap": bool(need["zero_overlap"]),
            "satisfied": satisfied,
            "unresolved": False,
            "first_rank": best_rank,
            "first_step": best_step,
        })

    n_sat = sum(1 for n in needs_out if n["satisfied"])
    n_tot = len(needs_out)
    n_unres = sum(1 for n in needs_out if n["unresolved"])
    return {
        "id": entry["id"],
        "complete": (n_tot > 0 and n_sat == n_tot),
        "complete_localizable": (n_tot - n_unres > 0 and n_sat == (n_tot - n_unres)),
        "hits": n_sat,
        "total_needs": n_tot,
        "unresolved": n_unres,
        "zero_overlap_hits": sum(1 for n in needs_out if n["satisfied"] and n["zero_overlap"]),
        "zero_overlap_total": sum(1 for n in needs_out if n["zero_overlap"]),
        "authority_hits": sum(1 for n in needs_out if n["satisfied"] and n["authority"]),
        "authority_total": sum(1 for n in needs_out if n["authority"]),
        "step_new_hits": step_new_hits,
        "needs": needs_out,
        "opened_units": len(ledger.opened),
        "step_counts": list(ledger.step_counts),
        "source_bytes": ledger.source_bytes,
        "delivered_bytes": ledger.delivered_bytes,
        "delivered_tokens": ledger.delivered_tokens,
        "dot_products": ledger.dot_products,
        "num_queries": ledger.num_queries_executed,
        "llm_calls": ledger.llm_calls,
        "llm_input_tokens": ledger.llm_input_tokens,
        "llm_output_tokens": ledger.llm_output_tokens,
        "llm_thinking_tokens": ledger.llm_thinking_tokens,
        "llm_cost_usd": ledger.llm_cost_usd,
        "llm_replayed_cost_usd": ledger.llm_replayed_cost_usd,
        "llm_standalone_cost_usd": ledger.llm_cost_usd + ledger.llm_replayed_cost_usd,
        "encode_calls": ledger.encode_calls,
        "wall_s": ledger.wall_s,
        "queries_executed": list(ledger.queries_executed),
    }


def score_open_ledger_smoke(ledger: OpenLedger, smoke_entry: dict[str, Any]) -> dict[str, Any]:
    """Score an actual OpenLedger against SMOKE_D2_V4 group labels (including complete_all)."""
    opened_set = set(ledger.opened)
    out: dict[str, Any] = {"id": smoke_entry["id"]}
    for kind in ("source", "localized", "zero_overlap", "authority"):
        groups = smoke_entry["groups"].get(kind, [])
        non_empty = [g for g in groups if g]
        hits = sum(1 for g in non_empty if not opened_set.isdisjoint(g))
        complete = bool(non_empty) and hits == len(non_empty)
        unloc = len(groups) - len(non_empty)
        out[kind] = {
            "hits": hits,
            "total": len(non_empty),
            "complete": complete,
            "complete_all": complete and unloc == 0,
            "unlocalized": unloc,
        }
    return out


def summarize_round2_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    max_steps = max((len(r["step_new_hits"]) for r in rows), default=1)
    step_hits = [
        sum(r["step_new_hits"][s] if s < len(r["step_new_hits"]) else 0 for r in rows)
        for s in range(max_steps)
    ]
    return {
        "tasks": len(rows),
        "complete": sum(1 for r in rows if r["complete"]),
        "complete_localizable": sum(1 for r in rows if r["complete_localizable"]),
        "hits": sum(r["hits"] for r in rows),
        "total_needs": sum(r["total_needs"] for r in rows),
        "unresolved": sum(r["unresolved"] for r in rows),
        "zero_overlap": sum(r["zero_overlap_hits"] for r in rows),
        "zero_overlap_total": sum(r["zero_overlap_total"] for r in rows),
        "authority": sum(r["authority_hits"] for r in rows),
        "authority_total": sum(r["authority_total"] for r in rows),
        "step_new_hits": step_hits,
        "opened_units": sum(r["opened_units"] for r in rows),
        "source_bytes": sum(r["source_bytes"] for r in rows),
        "delivered_bytes": sum(r["delivered_bytes"] for r in rows),
        "delivered_tokens": sum(r["delivered_tokens"] for r in rows),
        "dot_products": sum(r["dot_products"] for r in rows),
        "num_queries": sum(r["num_queries"] for r in rows),
        "llm_calls": sum(r["llm_calls"] for r in rows),
        "llm_input_tokens": sum(r["llm_input_tokens"] for r in rows),
        "llm_output_tokens": sum(r["llm_output_tokens"] for r in rows),
        "llm_thinking_tokens": sum(r.get("llm_thinking_tokens", 0) for r in rows),
        "llm_cost_usd": round(sum(r["llm_cost_usd"] for r in rows), 6),
        "llm_replayed_cost_usd": round(sum(r.get("llm_replayed_cost_usd", 0.0) for r in rows), 6),
        "llm_standalone_cost_usd": round(sum(r.get("llm_standalone_cost_usd", r["llm_cost_usd"]) for r in rows), 6),
        "encode_calls": sum(r["encode_calls"] for r in rows),
        "wall_s": round(sum(r["wall_s"] for r in rows), 4),
    }


def summarize_smoke_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for kind in ("source", "localized", "zero_overlap", "authority"):
        out[kind] = {
            "hits": sum(r[kind]["hits"] for r in rows),
            "total": sum(r[kind]["total"] for r in rows),
            "complete": sum(1 for r in rows if r[kind]["complete"]),
            "complete_all": sum(1 for r in rows if r[kind]["complete_all"]),
            "tasks": sum(1 for r in rows if r[kind]["total"] > 0),
            "unlocalized": sum(r[kind]["unlocalized"] for r in rows),
        }
    return out


def paired_comparison(
    candidate_rows: Sequence[dict[str, Any]],
    control_rows: Sequence[dict[str, Any]],
    *,
    clusters: Sequence[int] | None = None,
    seed: int = 371,
    n_boot: int = 4000,
) -> dict[str, Any]:
    """Paired complete-set and need-hit deltas with task and source-clustered bootstrap CIs."""
    if [r["id"] for r in candidate_rows] != [r["id"] for r in control_rows]:
        raise ValueError("Paired rows have mismatched task IDs or order")
    comp_deltas = np.array([int(a["complete"]) - int(b["complete"]) for a, b in zip(candidate_rows, control_rows, strict=True)], dtype=np.int64)
    hit_deltas = np.array([int(a["hits"]) - int(b["hits"]) for a, b in zip(candidate_rows, control_rows, strict=True)], dtype=np.int64)
    wins = int((comp_deltas == 1).sum())
    losses = int((comp_deltas == -1).sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(comp_deltas), size=(n_boot, len(comp_deltas)))
    task_ci = np.quantile(comp_deltas[idx].sum(axis=1), [0.025, 0.975]).tolist()
    hit_ci = np.quantile(hit_deltas[idx].sum(axis=1), [0.025, 0.975]).tolist()

    cluster_ci = None
    cluster_hit_ci = None
    if clusters is not None and len(clusters) == len(comp_deltas):
        by_c: dict[int, list[int]] = defaultdict(list)
        for pos, cid in enumerate(clusters):
            by_c[int(cid)].append(pos)
        c_comp = np.array([int(comp_deltas[members].sum()) for members in by_c.values()], dtype=np.int64)
        c_hits = np.array([int(hit_deltas[members].sum()) for members in by_c.values()], dtype=np.int64)
        c_idx = rng.integers(0, len(c_comp), size=(n_boot, len(c_comp)))
        cluster_ci = np.quantile(c_comp[c_idx].sum(axis=1), [0.025, 0.975]).tolist()
        cluster_hit_ci = np.quantile(c_hits[c_idx].sum(axis=1), [0.025, 0.975]).tolist()

    # Exact two-sided binomial sign test on non-tied complete-set outcomes.
    from math import comb
    n_nt = wins + losses
    if n_nt == 0:
        sign_p = 1.0
    else:
        k_min = min(wins, losses)
        sign_p = min(1.0, 2.0 * sum(comb(n_nt, k) for k in range(k_min + 1)) / (2 ** n_nt))

    gained_tasks = [a["id"] for a, d in zip(candidate_rows, comp_deltas, strict=True) if d == 1]
    lost_tasks = [a["id"] for a, d in zip(candidate_rows, comp_deltas, strict=True) if d == -1]
    return {
        "complete_delta": int(comp_deltas.sum()),
        "wins": wins,
        "losses": losses,
        "sign_test_p_two_sided": float(sign_p),
        "task_boot_95_ci": task_ci,
        "source_cluster_boot_95_ci": cluster_ci,
        "hits_delta": int(hit_deltas.sum()),
        "hits_task_boot_95_ci": hit_ci,
        "hits_cluster_boot_95_ci": cluster_hit_ci,
        "gained_tasks": gained_tasks,
        "lost_tasks": lost_tasks,
    }
