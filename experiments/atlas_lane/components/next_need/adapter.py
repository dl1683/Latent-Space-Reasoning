"""Vector-native E2E-0 integration adapter for ``next_needs``.

Provides a clean drop-in bridge for ``A/e2e0/`` (without modifying ``A/e2e0/``):
explicitly dispatches text queries (via ``embed_fn``) and pre-computed latent
vectors (zero text-encoder calls), preserves stable unit indices across readouts,
and keeps opened text/query strings strictly transient outside persistent state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .core import (
    LATENT_MODES,
    NextNeedQuery,
    NextNeedResult,
    ReadUnit,
    latent_next_needs,
    normalize_vec,
)
from .llm import hybrid_llm_plus_latent, llm_followup_needs, llm_multi_interpretations
from .loop import CorpusBank, combine_query_rankings, tie_ranks_from_keys


def next_needs(
    task: str,
    read_units: Sequence[ReadUnit],
    *,
    mode: str = "latent_bridge",
    task_vector: np.ndarray | None = None,
    max_queries: int = 5,
    previous_queries: Sequence[str] = (),
    embed_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
    llm_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    corpus_mean: np.ndarray | None = None,
    perspective_vectors: np.ndarray | None = None,
    step: int = 2,
    config: dict[str, Any] | None = None,
) -> NextNeedResult:
    """Harness-callable next-need generator: ``(task, read_units) -> ranked follow-up queries``.

    Supported modes:
    - Latent (zero LLM, zero text read): ``"flat"``, ``"naive_span_residual"``,
      ``"latent_residual"``, ``"latent_anchor_only"``, ``"latent_bridge"``,
      ``"latent_orth_bridge"``, ``"latent_dual_bank"``, ``"multi_interp_latent"``,
      ``"random_perspective_control"``.
    - LLM (text readout): ``"llm_followup_simple"``, ``"llm_followup_no_witness"``,
      ``"llm_followup"``, ``"multi_interp_llm"``, ``"llm_plus_latent"``.
    """
    cfg = dict(config or {})
    if mode in LATENT_MODES:
        tv = task_vector
        if tv is None:
            if embed_fn is None:
                raise ValueError(f"Mode {mode!r} requires task_vector or embed_fn")
            tv = np.asarray(embed_fn([task])[0], dtype=np.float32)
        return latent_next_needs(
            read_units,
            mode=mode,
            task_vector=tv,
            max_queries=max_queries,
            corpus_mean=corpus_mean,
            perspective_vectors=perspective_vectors,
            step=step,
            config=cfg,
        )

    if llm_fn is None:
        raise ValueError(f"Mode {mode!r} requires an llm_fn callable")

    tv = task_vector
    if tv is None and embed_fn is not None:
        tv = np.asarray(embed_fn([task])[0], dtype=np.float32)

    if mode == "multi_interp_llm":
        return llm_multi_interpretations(
            task,
            task_vector=tv,
            llm_fn=llm_fn,
            embed_fn=embed_fn,
            max_queries=max_queries,
            include_original=bool(cfg.get("include_original", True)),
            step=step,
        )

    if mode == "llm_followup_simple":
        return llm_followup_needs(
            task,
            read_units,
            task_vector=tv,
            llm_fn=llm_fn,
            embed_fn=embed_fn,
            max_queries=int(cfg.get("max_queries", 1)),
            previous_queries=previous_queries,
            include_original=bool(cfg.get("include_original", False)),
            max_witnesses=int(cfg.get("max_witnesses", 10)),
            max_chars_per_unit=int(cfg.get("max_chars_per_unit", 450)),
            step=step,
            simple=True,
            hide_witnesses=False,
        )

    if mode == "llm_followup_no_witness":
        return llm_followup_needs(
            task,
            (),
            task_vector=tv,
            llm_fn=llm_fn,
            embed_fn=embed_fn,
            max_queries=int(cfg.get("max_queries", 1)),
            previous_queries=previous_queries,
            include_original=bool(cfg.get("include_original", False)),
            max_witnesses=0,
            max_chars_per_unit=0,
            step=step,
            simple=True,
            hide_witnesses=True,
        )

    if mode == "llm_followup":
        return llm_followup_needs(
            task,
            read_units,
            task_vector=tv,
            llm_fn=llm_fn,
            embed_fn=embed_fn,
            max_queries=max_queries,
            previous_queries=previous_queries,
            include_original=bool(cfg.get("include_original", True)),
            max_witnesses=int(cfg.get("max_witnesses", 10)),
            max_chars_per_unit=int(cfg.get("max_chars_per_unit", 450)),
            step=step,
            simple=False,
            hide_witnesses=False,
        )

    if mode == "llm_plus_latent":
        if tv is None:
            raise ValueError("llm_plus_latent requires task_vector or embed_fn")
        return hybrid_llm_plus_latent(
            task,
            read_units,
            task_vector=tv,
            llm_fn=llm_fn,
            embed_fn=embed_fn,
            max_queries=max_queries,
            previous_queries=previous_queries,
            max_witnesses=int(cfg.get("max_witnesses", 10)),
            max_chars_per_unit=int(cfg.get("max_chars_per_unit", 450)),
            step=step,
            config=cfg,
        )

    raise ValueError(f"Unsupported next_needs mode: {mode!r}")


@dataclass
class NextNeedEngine:
    """Stateful vector-native adapter designed for direct import by ``A/e2e0/``.

    Wraps a persistent numeric bank (``rows``, ``keys``, optional ``late``) and
    exposes ``propose(...)`` and ``rank_candidates(...)`` with explicit text vs
    vector dispatch. No source text or query strings are ever persisted inside the
    engine state.
    """

    bank: CorpusBank
    embed_fn: Callable[[Sequence[str]], np.ndarray] | None = None
    llm_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None
    perspective_vectors: np.ndarray | None = None

    @classmethod
    def from_latent_bank(
        cls,
        latent_bank: Any,
        *,
        embed_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
        llm_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        perspective_vectors: np.ndarray | None = None,
        bm25: Any = None,
    ) -> "NextNeedEngine":
        """Adapt an ``A/e2e0/latent.py:LatentBank`` instance directly."""
        rows = np.asarray(latent_bank.rows, dtype=np.float32)
        late = getattr(latent_bank, "late", None)
        late_arr = None if late is None else np.asarray(late, dtype=np.float32)
        keys = np.asarray(latent_bank.keys)
        return cls(
            bank=CorpusBank(
                vectors=rows,
                tie_rank=tie_ranks_from_keys(keys),
                late_vectors=late_arr,
                bm25=bm25,
            ),
            embed_fn=embed_fn,
            llm_fn=llm_fn,
            perspective_vectors=perspective_vectors,
        )

    def make_read_unit(
        self,
        row_index: int,
        *,
        step: int = 1,
        text: str | None = None,
        source: str | None = None,
        score: float | None = None,
    ) -> ReadUnit:
        if not (0 <= row_index < len(self.bank.vectors)):
            raise IndexError(f"row_index {row_index} out of bounds for bank size {len(self.bank.vectors)}")
        late_v = None if self.bank.late_vectors is None else self.bank.late_vectors[row_index]
        return ReadUnit(
            index=int(row_index),
            vector=self.bank.vectors[row_index],
            late_vector=late_v,
            text=text,
            source=source,
            score=score,
            step=step,
            tie_key=int(self.bank.tie_rank[row_index]),
        )

    def propose(
        self,
        task: str,
        opened_indices: Sequence[int],
        *,
        mode: str = "latent_bridge",
        task_vector: np.ndarray | None = None,
        opened_texts: dict[int, tuple[str, str | None]] | None = None,
        step_by_index: dict[int, int] | None = None,
        max_queries: int = 5,
        previous_queries: Sequence[str] = (),
        step: int = 2,
        config: dict[str, Any] | None = None,
    ) -> NextNeedResult:
        """Propose ranked follow-up queries from opaque row indices (plus transient text if LLM)."""
        if step >= 3 and opened_indices and step_by_index is None:
            raise ValueError("step >= 3 with opened_indices requires step_by_index for recency-aware selection")
        read_units: list[ReadUnit] = []
        for idx in opened_indices:
            txt, src = (opened_texts.get(idx, (None, None)) if opened_texts else (None, None))
            st = step_by_index.get(idx, 1) if step_by_index else 1
            read_units.append(self.make_read_unit(idx, step=st, text=txt, source=src))
        return next_needs(
            task,
            read_units,
            mode=mode,
            task_vector=task_vector,
            max_queries=max_queries,
            previous_queries=previous_queries,
            embed_fn=self.embed_fn,
            llm_fn=self.llm_fn,
            corpus_mean=self.bank.corpus_mean,
            perspective_vectors=self.perspective_vectors,
            step=step,
            config=config,
        )

    def rank_candidates(
        self,
        queries: Sequence[NextNeedQuery],
        *,
        exclude: set[int] | None = None,
        limit: int = 20,
        retrieval_mode: str = "dense",
        fusion: str = "round_robin",
    ) -> list[int]:
        """Dispatch mixed text/vector queries against the numeric bank without re-opening seen rows."""
        resolved: list[NextNeedQuery] = []
        if retrieval_mode == "bm25":
            for q in queries:
                if not q.query_text:
                    raise ValueError(f"BM25 query {q.rank} is missing query_text")
                resolved.append(q)
        else:
            missing_texts = [q.query_text for q in queries if q.vector is None and q.query_text]
            encoded_map: dict[str, np.ndarray] = {}
            if missing_texts:
                if self.embed_fn is None:
                    raise ValueError("Cannot score text-only queries without embed_fn")
                arr = np.asarray(self.embed_fn(missing_texts), dtype=np.float32)
                for t, v in zip(missing_texts, arr, strict=True):
                    encoded_map[t] = normalize_vec(v)[0]
            for q in queries:
                if q.vector is not None:
                    resolved.append(q)
                elif q.query_text and q.query_text in encoded_map:
                    resolved.append(
                        NextNeedQuery(
                            q.rank,
                            q.kind,
                            q.query_text,
                            encoded_map[q.query_text],
                            q.weight,
                            q.anchor_indices,
                            q.rationale,
                            q.bank,
                        )
                    )
                else:
                    raise ValueError(f"Query {q.rank} has neither vector nor query_text")

        rankings, _ = combine_query_rankings(
            resolved, self.bank, retrieval_mode=retrieval_mode, fusion=fusion
        )
        seen = set(exclude or ())
        out: list[int] = []
        ptrs = [0] * len(rankings)
        while len(out) < limit:
            progressed = False
            for i, rk in enumerate(rankings):
                while ptrs[i] < len(rk) and int(rk[ptrs[i]]) in seen:
                    ptrs[i] += 1
                if ptrs[i] < len(rk):
                    uid = int(rk[ptrs[i]])
                    ptrs[i] += 1
                    seen.add(uid)
                    out.append(uid)
                    progressed = True
                    if len(out) >= limit:
                        break
            if not progressed:
                break
        return out
