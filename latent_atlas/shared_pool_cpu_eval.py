"""CPU-only retrieval controls for the fixed shared-pool screen.

This is an exploratory comparator, not an Atlas pin/reader evaluation. It
reconstructs the exact openable detail windows, evaluates lexical and optional
cached BGE retrieval at a fixed pointer-open budget, and records the exact
window-geometry ceiling. It never writes source or question text to the report.

The BGE path is loaded with ``local_files_only=True`` and placed on CPU. No
Atlas backbone, GPU, training loop, or raw-source export is used.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from atlas.chunk import tokenize_generic

from latent_atlas.atlas import ICAEAtlas, DetailRef, Source, open_pointer
from latent_atlas.shared_pool_eval import (
    PooledQuery,
    _sha256_file,
    _rank_by_scores,
    build_shared_pool,
    bm25_window_scores,
    evaluate_open_set,
    select_rows_from_baseline,
)
from latent_atlas.span_budget import minimum_span_opens


BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
SOURCE_CHUNK_PAYLOAD_TOKENS = 510
SPARSE_SIGNATURE_TOP_L = 32
SPARSE_SIGNATURE_CLUE_TERMS = 12


def build_sparse_signatures(
    sources: Sequence[Source],
    window_texts: Sequence[str],
    *,
    top_l: int = SPARSE_SIGNATURE_TOP_L,
) -> list[dict[str, float]]:
    """Build normalized, source-IDF-squared signatures for exact openable windows.

    Document frequency is measured over distinct full sources. Single-source
    terms are omitted from clues because they cannot bridge to another source.
    """
    if top_l < 1:
        raise ValueError("top_l must be positive")
    source_df: Counter[str] = Counter()
    for source in sources:
        source_df.update(set(tokenize_generic(source.text)))

    source_count = len(sources)
    idf = {
        term: math.log((source_count + 1.0) / (df + 1.0))
        for term, df in source_df.items()
        if 1 < df < source_count
    }
    signatures: list[dict[str, float]] = []
    for text in window_texts:
        scored = sorted(
            ((idf[term] ** 2, term) for term in set(tokenize_generic(text)) if term in idf),
            key=lambda item: (-item[0], item[1]),
        )[:top_l]
        norm = math.sqrt(sum(weight * weight for weight, _ in scored))
        signatures.append(
            {term: weight / norm for weight, term in scored}
            if norm > 1e-12
            else {}
        )
    return signatures


def sparse_signature_clue(
    signatures: Sequence[dict[str, float]],
    seed_indices: Sequence[int],
    query: str,
    *,
    term_limit: int = SPARSE_SIGNATURE_CLUE_TERMS,
) -> list[str]:
    """Aggregate rare signature terms from seed windows, excluding query terms."""
    if term_limit < 0:
        raise ValueError("term_limit cannot be negative")
    query_terms = set(tokenize_generic(query))
    aggregate: Counter[str] = Counter()
    for index in seed_indices:
        if index < 0 or index >= len(signatures):
            raise IndexError("signature seed index is out of range")
        for term, weight in signatures[index].items():
            if term not in query_terms:
                aggregate[term] += float(weight)
    return [
        term
        for term, _ in sorted(aggregate.items(), key=lambda item: (-item[1], item[0]))[
            :term_limit
        ]
    ]


def combine_two_hop_indices(
    first_order: Sequence[int],
    second_order: Sequence[int],
    *,
    budget: int,
    hop1_count: int,
) -> list[int]:
    """Keep the first-hop prefix, add distinct second-hop candidates, then backfill."""
    if budget < 0 or hop1_count < 0 or hop1_count > budget:
        raise ValueError("expected 0 <= hop1_count <= budget")
    selected: list[int] = []
    seen: set[int] = set()
    for index in first_order[:hop1_count]:
        if index not in seen:
            selected.append(index)
            seen.add(index)
    for index in second_order:
        if len(selected) >= budget:
            break
        if index not in seen:
            selected.append(index)
            seen.add(index)
    for index in first_order[hop1_count:]:
        if len(selected) >= budget:
            break
        if index not in seen:
            selected.append(index)
            seen.add(index)
    return selected


def _rank_indices(refs: Sequence[DetailRef], scores: Sequence[float]) -> list[int]:
    if len(refs) != len(scores):
        raise ValueError("score count does not match detail reference count")
    return sorted(
        range(len(refs)),
        key=lambda index: (-float(scores[index]), refs[index].handle),
    )


def _metric_record(
    query: PooledQuery,
    query_index: int,
    ranked_refs: Sequence[DetailRef],
    source_bytes: dict[str, bytes],
    open_budget: int,
) -> dict[str, Any]:
    result = evaluate_open_set(query, ranked_refs, source_bytes, open_budget)
    return {
        "query_index": query_index,
        "row_hash": query.row_hash,
        "question_hash": query.question_hash,
        "gold_span_count": len(query.gold_spans),
        "gold_span_recall": result["gold_span_recall"],
        "gold_byte_coverage": result["gold_byte_coverage"],
        "all_gold_spans_covered": result["all_gold_spans_covered"],
        "verified_open_count": result["verified_open_count"],
    }


def _aggregate(records: Sequence[dict[str, Any]]) -> dict[str, int | float]:
    span_total = sum(int(record["gold_span_count"]) for record in records)
    span_hits = sum(
        float(record["gold_span_recall"]) * int(record["gold_span_count"])
        for record in records
    )
    return {
        "queries": len(records),
        "total_gold_spans": span_total,
        "micro_gold_span_recall": span_hits / max(1, span_total),
        "macro_gold_span_recall": sum(
            float(record["gold_span_recall"]) for record in records
        )
        / max(1, len(records)),
        "macro_gold_byte_coverage": sum(
            float(record["gold_byte_coverage"]) for record in records
        )
        / max(1, len(records)),
        "queries_all_spans_covered": sum(
            bool(record["all_gold_spans_covered"]) for record in records
        ),
    }


def _exact_detail_refs(
    sources: Sequence[Source], tokenizer_path: Path, detail_tokens: int
) -> tuple[list[int], list[DetailRef]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path, local_files_only=True, use_fast=True
    )
    # _corpus_inputs is the authoritative window/byte-offset implementation;
    # this object intentionally has only the tokenizer fields that method reads.
    atlas = ICAEAtlas.__new__(ICAEAtlas)
    atlas.tokenizer = tokenizer
    atlas.detail_token_width = detail_tokens
    token_ids, _, refs = atlas._corpus_inputs(sources)
    return token_ids, refs


class _CpuBgeEncoder:
    """Minimal CPU inference wrapper for a locally cached BGE encoder."""

    def __init__(self, model_path: Path, threads: int, batch_size: int) -> None:
        import torch
        import torch.nn.functional as functional
        import transformers
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(min(2, threads))
        except RuntimeError:
            pass
        self.torch = torch
        self.functional = functional
        self.transformers_version = transformers.__version__
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, use_fast=True
        )
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True)
        self.model.to(torch.device("cpu"))
        self.model.eval()
        if any(parameter.device.type != "cpu" for parameter in self.model.parameters()):
            raise RuntimeError("CPU comparator unexpectedly placed a parameter off CPU")
        self.batch_size = batch_size
        self.max_positions = int(
            getattr(self.model.config, "max_position_embeddings", 512)
        )

    def _embed_batches(self, input_batches: Sequence[dict[str, Any]]) -> Any:
        vectors = []
        with self.torch.inference_mode():
            for start in range(0, len(input_batches), self.batch_size):
                batch = self.tokenizer.pad(
                    input_batches[start : start + self.batch_size],
                    padding=True,
                    return_tensors="pt",
                )
                output = self.model(**batch)
                cls = output.last_hidden_state[:, 0].float()
                vectors.append(self.functional.normalize(cls, p=2, dim=-1))
        return self.torch.cat(vectors, dim=0)

    def embed_texts(self, texts: Sequence[str], *, max_length: int = 128) -> Any:
        batches = [
            self.tokenizer(
                list(texts[start : start + self.batch_size]),
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            for start in range(0, len(texts), self.batch_size)
        ]
        vectors = []
        with self.torch.inference_mode():
            for batch in batches:
                output = self.model(**batch)
                cls = output.last_hidden_state[:, 0].float()
                vectors.append(self.functional.normalize(cls, p=2, dim=-1))
        return self.torch.cat(vectors, dim=0)

    def embed_full_sources(
        self, sources: Sequence[Source]
    ) -> tuple[Any, list[int], int, int]:
        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        if cls_id is None or sep_id is None:
            raise ValueError("BGE tokenizer must provide CLS and SEP token IDs")
        payload = max(1, min(SOURCE_CHUNK_PAYLOAD_TOKENS, self.max_positions - 2))
        input_batches: list[dict[str, Any]] = []
        chunk_source_indices: list[int] = []
        max_source_tokens = 0
        for source_index, source in enumerate(sources):
            tokens = self.tokenizer(
                source.text, add_special_tokens=False, truncation=False
            )["input_ids"]
            max_source_tokens = max(max_source_tokens, len(tokens))
            starts = range(0, max(1, len(tokens)), payload)
            for start in starts:
                chunk = [int(cls_id)] + [
                    int(token) for token in tokens[start : start + payload]
                ] + [int(sep_id)]
                input_batches.append({"input_ids": chunk})
                chunk_source_indices.append(source_index)
        vectors = self._embed_batches(input_batches)
        return vectors, chunk_source_indices, max_source_tokens, payload


def _geometry_report(
    queries: Sequence[PooledQuery], refs: Sequence[DetailRef], budget: int
) -> dict[str, Any]:
    windows = [(ref.source_id, ref.start_byte, ref.end_byte) for ref in refs]
    per_query = []
    joint_feasible = 0
    individually_feasible = 0
    unreachable_count = 0
    for query_index, query in enumerate(queries, start=1):
        joint_min = minimum_span_opens(query.gold_spans, windows)
        span_mins = [minimum_span_opens([span], windows) for span in query.gold_spans]
        joint_ok = joint_min is not None and joint_min <= budget
        joint_feasible += int(joint_ok)
        individually_feasible += sum(
            value is not None and value <= budget for value in span_mins
        )
        missing = [index + 1 for index, value in enumerate(span_mins) if value is None]
        unreachable_count += len(missing)
        per_query.append(
            {
                "query_index": query_index,
                "row_hash": query.row_hash,
                "joint_min_opens": joint_min,
                "joint_feasible_at_budget": joint_ok,
                "per_span_min_opens": span_mins,
                "unreachable_span_count": len(missing),
                "unreachable_span_indices": missing,
            }
        )
    return {
        "interpretation": "gold-label evaluation upper bound under unit-cost valid pointers; not a ranker",
        "query_count_joint_feasible": joint_feasible,
        "individual_spans_feasible": individually_feasible,
        "unreachable_span_count": unreachable_count,
        "per_query": per_query,
    }


def _bm25_rank_depth(
    queries: Sequence[PooledQuery],
    refs: Sequence[DetailRef],
    rankings: Sequence[Sequence[DetailRef]],
) -> list[dict[str, Any]]:
    output = []
    for query_index, (query, ranked) in enumerate(zip(queries, rankings), start=1):
        joint_prefix = next(
            (
                depth
                for depth in range(1, len(ranked) + 1)
                if minimum_span_opens(
                    query.gold_spans,
                    [
                        (ref.source_id, ref.start_byte, ref.end_byte)
                        for ref in ranked[:depth]
                    ],
                )
                is not None
            ),
            None,
        )
        per_span_prefix = []
        for span in query.gold_spans:
            depth = next(
                (
                    index
                    for index in range(1, len(ranked) + 1)
                    if minimum_span_opens(
                        [span],
                        [
                            (ref.source_id, ref.start_byte, ref.end_byte)
                            for ref in ranked[:index]
                        ],
                    )
                    is not None
                ),
                None,
            )
            per_span_prefix.append(depth)
        output.append(
            {
                "query_index": query_index,
                "row_hash": query.row_hash,
                "joint_minimum_from_oracle": minimum_span_opens(
                    query.gold_spans,
                    [(ref.source_id, ref.start_byte, ref.end_byte) for ref in refs],
                ),
                "bm25_prefix_for_full_query": joint_prefix,
                "bm25_prefix_per_span": per_span_prefix,
            }
        )
    return output


def run_cpu_screen(args: argparse.Namespace) -> dict[str, Any]:
    if args.queries < 1 or args.open_budget < 1 or args.detail_tokens < 1:
        raise ValueError("queries, open budget, and detail tokens must be positive")
    selected_rows, _ = select_rows_from_baseline(
        args.data, args.baseline_jsonl, args.queries
    )
    sources, queries = build_shared_pool(selected_rows)
    pool_token_ids, refs = _exact_detail_refs(
        sources, args.qwen_tokenizer_path, args.detail_tokens
    )
    source_bytes = {
        source.source_id: source.text.encode("utf-8") for source in sources
    }
    window_texts = [
        source_bytes[ref.source_id][ref.start_byte : ref.end_byte].decode(
            "utf-8", errors="replace"
        )
        for ref in refs
    ]
    budget = args.open_budget
    per_query: dict[str, list[dict[str, Any]]] = defaultdict(list)

    bm25_rankings = [
        _rank_by_scores(refs, bm25_window_scores(query.question, window_texts))
        for query in queries
    ]
    for query_index, (query, ranked) in enumerate(
        zip(queries, bm25_rankings), start=1
    ):
        per_query["bm25_window"].append(
            _metric_record(query, query_index, ranked, source_bytes, budget)
        )

    signatures = build_sparse_signatures(sources, window_texts)
    ref_index = {ref.handle: index for index, ref in enumerate(refs)}
    hop1_count = min(budget, max(1, budget // 2))
    for query_index, (query, first_rank) in enumerate(
        zip(queries, bm25_rankings), start=1
    ):
        seed_indices = [ref_index[ref.handle] for ref in first_rank[:hop1_count]]
        clue_terms = sparse_signature_clue(signatures, seed_indices, query.question)
        expanded_query = query.question + ("\n" + " ".join(clue_terms) if clue_terms else "")
        second_rank = _rank_by_scores(
            refs, bm25_window_scores(expanded_query, window_texts)
        )
        second_indices = [ref_index[ref.handle] for ref in second_rank]
        selected_indices = combine_two_hop_indices(
            [ref_index[ref.handle] for ref in first_rank],
            second_indices,
            budget=budget,
            hop1_count=hop1_count,
        )
        record = _metric_record(
            query,
            query_index,
            [refs[index] for index in selected_indices],
            source_bytes,
            budget,
        )
        record["signature_term_count"] = len(clue_terms)
        record["hop1_open_count"] = min(hop1_count, budget)
        per_query["bm25_sparse_signature_2hop"].append(record)

    encoder: _CpuBgeEncoder | None = None
    bge_snapshot = None
    fulltext_max_source_tokens = None
    fulltext_chunk_count = None
    if not args.skip_bge:
        if args.bge_model_path is None:
            raise ValueError("--bge-model-path is required unless --skip-bge is set")
        encoder = _CpuBgeEncoder(args.bge_model_path, args.threads, args.batch_size)
        bge_snapshot = args.bge_model_path.name
        window_vectors = encoder.embed_texts(window_texts, max_length=128)
        plain_query_vectors = encoder.embed_texts(
            [query.question for query in queries], max_length=128
        )
        instructed_query_vectors = encoder.embed_texts(
            [BGE_QUERY_INSTRUCTION + query.question for query in queries],
            max_length=128,
        )
        for arm, query_vectors in (
            ("bge_window_plain", plain_query_vectors),
            ("bge_window_instructed", instructed_query_vectors),
        ):
            for query_index, (query, query_vector) in enumerate(
                zip(queries, query_vectors), start=1
            ):
                scores = (window_vectors @ query_vector).tolist()
                ranked_indices = _rank_indices(refs, scores)
                per_query[arm].append(
                    _metric_record(
                        query,
                        query_index,
                        [refs[index] for index in ranked_indices],
                        source_bytes,
                        budget,
                    )
                )

        source_chunk_vectors, chunk_source_indices, fulltext_max_source_tokens, payload = (
            encoder.embed_full_sources(sources)
        )
        fulltext_chunk_count = len(chunk_source_indices)
        by_source: dict[str, list[int]] = {source.source_id: [] for source in sources}
        for index, ref in enumerate(refs):
            by_source[ref.source_id].append(index)
        for query_index, (query, query_vector) in enumerate(
            zip(queries, instructed_query_vectors), start=1
        ):
            chunk_scores = (source_chunk_vectors @ query_vector).tolist()
            source_scores = [float("-inf")] * len(sources)
            for chunk_index, source_index in enumerate(chunk_source_indices):
                source_scores[source_index] = max(
                    source_scores[source_index], float(chunk_scores[chunk_index])
                )
            source_order = sorted(
                range(len(sources)),
                key=lambda index: (
                    -source_scores[index],
                    sources[index].source_id,
                ),
            )
            local_scores = (window_vectors @ query_vector).tolist()
            local_order = {
                source_index: sorted(
                    by_source[sources[source_index].source_id],
                    key=lambda index: (-float(local_scores[index]), refs[index].handle),
                )
                for source_index in source_order
            }
            routed_indices: list[int] = []
            depth = 0
            max_windows = max((len(items) for items in local_order.values()), default=0)
            while len(routed_indices) < budget and depth < max_windows:
                for source_index in source_order:
                    items = local_order[source_index]
                    if depth < len(items):
                        routed_indices.append(items[depth])
                        if len(routed_indices) >= budget:
                            break
                depth += 1
            per_query["bge_fulltext_roundrobin"].append(
                _metric_record(
                    query,
                    query_index,
                    [refs[index] for index in routed_indices],
                    source_bytes,
                    budget,
                )
            )

        for query_index, query in enumerate(queries, start=1):
            selected_indices: list[int] = []
            evidence: list[str] = []
            for _ in range(budget):
                query_text = BGE_QUERY_INSTRUCTION + query.question
                if evidence:
                    query_text += "\nPreviously opened evidence:\n" + "\n".join(evidence)
                query_vector = encoder.embed_texts([query_text], max_length=512)[0]
                scores = (window_vectors @ query_vector).tolist()
                next_index = next(
                    index
                    for index in _rank_indices(refs, scores)
                    if index not in selected_indices
                )
                selected_indices.append(next_index)
                ref = refs[next_index]
                opened = open_pointer(
                    source_bytes[ref.source_id], ref, source_id=ref.source_id
                )
                evidence.append(
                    opened.decode("utf-8", errors="replace")
                    if isinstance(opened, bytes)
                    else str(opened)
                )
            per_query["bge_iterative_context"].append(
                _metric_record(
                    query,
                    query_index,
                    [refs[index] for index in selected_indices],
                    source_bytes,
                    budget,
                )
            )

    arms = {name: _aggregate(records) for name, records in per_query.items()}
    budget_values = sorted(
        {value for value in (1, 2, 4, budget, 16, 32, 64, 128) if value <= len(refs)}
    )
    bm25_curve = []
    for curve_budget in budget_values:
        records = [
            _metric_record(query, index, ranked, source_bytes, curve_budget)
            for index, (query, ranked) in enumerate(zip(queries, bm25_rankings), start=1)
        ]
        bm25_curve.append({"budget": curve_budget, **_aggregate(records)})

    report = {
        "label": "Exploratory CPU-only shared-pool controls; not an Atlas result or holdout",
        "selection_protocol": "first N rows listed in the stored baseline JSONL; this is a baseline-selected validation subset, not a fresh holdout",
        "dataset_revision": args.dataset_revision,
        "input_sha256": {
            "validation_parquet": _sha256_file(args.data),
            "baseline_jsonl": _sha256_file(args.baseline_jsonl),
            "runner": _sha256_file(Path(__file__)),
        },
        "qwen_tokenizer_snapshot": args.qwen_tokenizer_path.name,
        "bge_model_snapshot": bge_snapshot,
        "query_count": len(queries),
        "source_count": len(sources),
        "pool_token_count": len(pool_token_ids),
        "detail_window_count": len(refs),
        "detail_token_width": args.detail_tokens,
        "open_budget": budget,
        "device": "cpu",
        "python_version": platform.python_version(),
        "torch_version": str(encoder.torch.__version__) if encoder is not None else None,
        "transformers_version": encoder.transformers_version if encoder is not None else None,
        "torch_threads": args.threads if encoder is not None else None,
        "bge_fulltext_max_source_tokens": fulltext_max_source_tokens,
        "bge_fulltext_chunk_count": fulltext_chunk_count,
        "geometry": _geometry_report(queries, refs, budget),
        "bm25_rank_depth": _bm25_rank_depth(queries, refs, bm25_rankings),
        "bm25_budget_curve": bm25_curve,
        "arms": arms,
        "per_query": dict(per_query),
        "privacy": "Metrics and opaque hashes only; source and question text are not written.",
    }
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--baseline-jsonl", type=Path, required=True)
    parser.add_argument("--qwen-tokenizer-path", type=Path, required=True)
    parser.add_argument("--bge-model-path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-revision", default="73ef86d097d97c56bf2fc96db34d5abfc6156cef")
    parser.add_argument("--queries", type=int, default=6)
    parser.add_argument("--open-budget", type=int, default=8)
    parser.add_argument("--detail-tokens", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--skip-bge", action="store_true", help="Run BM25, sparse signature, and geometry controls only.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_cpu_screen(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(args.output),
                "query_count": report["query_count"],
                "source_count": report["source_count"],
                "detail_window_count": report["detail_window_count"],
                "geometry": report["geometry"],
                "arms": report["arms"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
