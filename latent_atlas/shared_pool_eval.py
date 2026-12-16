"""Fixed-pool, fixed-span-budget utility screen for the latent Atlas prototype.

The runner builds each corpus pin once, saves and reloads it, then reuses that
same pin for every selected query. Result files contain opaque IDs and metrics,
never source text or question text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pyarrow.parquet as pq
import torch

from atlas.gpu_guard import GpuThermalGuard, resolve_nvidia_smi_index
from latent_atlas.atlas import (
    AtlasSnapshot,
    DetailRef,
    ICAEAtlas,
    Source,
    _sha256,
    load_pretrained_atlas,
    open_pointer,
)
from latent_atlas.train_2wiki import _source_text


@dataclass(frozen=True)
class PooledQuery:
    row_hash: str
    question_hash: str
    question: str
    gold_spans: tuple[tuple[str, int, int], ...]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_shared_pool(
    rows: Sequence[dict[str, Any]],
) -> tuple[list[Source], list[PooledQuery]]:
    """Deduplicate exact (title, content) sources and remap evidence to byte spans."""
    sources_by_pair: dict[tuple[str, str], Source] = {}
    queries: list[PooledQuery] = []

    for row in rows:
        context = row["context"]
        local_entries: list[tuple[str, str, Source, list[tuple[int, int]]]] = []
        for raw_title, raw_sentences in zip(context["title"], context["sentences"]):
            title = str(raw_title)
            sentences = [str(sentence) for sentence in raw_sentences]
            text, sentence_spans = _source_text(title, sentences)
            pair = (title, text)
            source = sources_by_pair.get(pair)
            if source is None:
                content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                source = Source(f"{title}\x1e{content_hash}", text)
                sources_by_pair[pair] = source
            local_entries.append((title, text, source, sentence_spans))

        by_title: dict[str, list[tuple[str, Source, list[tuple[int, int]]]]] = {}
        for title, text, source, sentence_spans in local_entries:
            by_title.setdefault(title, []).append((text, source, sentence_spans))

        gold: set[tuple[str, int, int]] = set()
        supporting = row["supporting_facts"]
        for raw_title, raw_sentence_id in zip(
            supporting["title"], supporting["sent_id"]
        ):
            title = str(raw_title)
            candidates = by_title.get(title, [])
            distinct = {(text, source.source_id) for text, source, _ in candidates}
            if len(distinct) != 1:
                raise ValueError(
                    "ambiguous supporting title in shared-pool query; refusing to "
                    "guess which source version owns the annotated sentence"
                )
            text, source, sentence_spans = candidates[0]
            sentence_id = int(raw_sentence_id)
            if sentence_id < 0 or sentence_id >= len(sentence_spans):
                raise ValueError("supporting sentence index is outside its source")
            start, end = sentence_spans[sentence_id]
            gold.add((source.source_id, int(start), int(end)))

        if not gold:
            raise ValueError("selected query has no remappable support sentence spans")
        row_id = str(row.get("id", row.get("_id", "")))
        question = str(row["question"])
        queries.append(
            PooledQuery(
                row_hash=_sha256(row_id.encode("utf-8"))[:24],
                question_hash=_sha256(question.encode("utf-8"))[:24],
                question=question,
                gold_spans=tuple(sorted(gold)),
            )
        )

    sources = sorted(sources_by_pair.values(), key=lambda source: source.source_id)
    if len({source.source_id for source in sources}) != len(sources):
        raise ValueError("opaque source ID collision in shared corpus pool")
    return sources, queries


def select_rows_from_baseline(
    data_path: Path,
    baseline_path: Path,
    count: int,
    *,
    model_id: str,
    model_revision: str,
    load_in_4bit: bool,
    dataset_sha256: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    if count < 1:
        raise ValueError("query count must be positive")
    baseline_ids: list[str] = []
    with baseline_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                item = json.loads(line)
                if item.get("model_id") != model_id:
                    raise ValueError("baseline model_id does not match evaluation model")
                if item.get("model_revision") != model_revision:
                    raise ValueError("baseline model revision does not match evaluation model")
                if item.get("load_in_4bit") is not load_in_4bit:
                    raise ValueError("baseline quantization does not match evaluation model")
                if item.get("dataset_sha256") != dataset_sha256:
                    raise ValueError("baseline was generated from a different dataset file")
                baseline_ids.append(str(item["row_id"]))
                if len(baseline_ids) == count:
                    break
    if len(baseline_ids) != count:
        raise ValueError("baseline JSONL contains fewer rows than requested")

    rows = pq.read_table(data_path).to_pylist()
    by_id = {str(row.get("id", row.get("_id", ""))): row for row in rows}
    missing = [row_id for row_id in baseline_ids if row_id not in by_id]
    if missing:
        raise ValueError(f"selected validation rows are missing: {len(missing)}")
    return [by_id[row_id] for row_id in baseline_ids], baseline_ids


def bm25_window_scores(query: str, windows: Sequence[str]) -> list[float]:
    """Small deterministic BM25 baseline over the exact openable detail windows."""
    tokenize = lambda text: re.findall(r"[a-z0-9]+", text.lower())
    document_terms = [Counter(tokenize(text)) for text in windows]
    lengths = [sum(terms.values()) for terms in document_terms]
    n_docs = len(document_terms)
    if not n_docs:
        return []
    average_length = sum(lengths) / n_docs
    document_frequency: Counter[str] = Counter()
    for terms in document_terms:
        document_frequency.update(terms.keys())
    query_terms = set(tokenize(query))
    scores: list[float] = []
    k1, b = 1.5, 0.75
    for terms, length in zip(document_terms, lengths):
        score = 0.0
        for term in query_terms:
            frequency = terms.get(term, 0)
            if not frequency:
                continue
            df = document_frequency[term]
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denominator = frequency + k1 * (
                1.0 - b + b * length / max(average_length, 1e-9)
            )
            score += idf * frequency * (k1 + 1.0) / denominator
        scores.append(score)
    return scores


def _covered_bytes(
    source_id: str, start: int, end: int, opened: Sequence[DetailRef]
) -> int:
    intervals = sorted(
        (max(start, ref.start_byte), min(end, ref.end_byte))
        for ref in opened
        if ref.source_id == source_id
        and ref.start_byte < end
        and ref.end_byte > start
    )
    cursor = start
    covered = 0
    for left, right in intervals:
        left = max(left, cursor)
        if right <= left:
            continue
        covered += right - left
        cursor = right
        if cursor >= end:
            break
    return covered


def evaluate_open_set(
    query: PooledQuery,
    ranked_refs: Sequence[DetailRef],
    source_bytes: dict[str, bytes],
    open_budget: int,
) -> dict[str, Any]:
    selected: list[DetailRef] = []
    seen_handles: set[str] = set()
    for ref in ranked_refs:
        if ref.handle in seen_handles:
            continue
        seen_handles.add(ref.handle)
        selected.append(ref)
        if len(selected) >= open_budget:
            break

    verified: list[DetailRef] = []
    for ref in selected:
        try:
            open_pointer(
                source_bytes[ref.source_id], ref, source_id=ref.source_id
            )
            verified.append(ref)
        except (KeyError, ValueError):
            # Failed and duplicate attempts still consume the fixed opening budget.
            continue

    span_ids = [
        _sha256(f"{source_id}:{start}:{end}".encode("ascii"))[:24]
        for source_id, start, end in query.gold_spans
    ]
    span_covered = [
        _covered_bytes(source_id, start, end, verified)
        for source_id, start, end in query.gold_spans
    ]
    span_lengths = [end - start for _, start, end in query.gold_spans]
    hit_ids = [
        span_id
        for span_id, covered, length in zip(span_ids, span_covered, span_lengths)
        if covered >= length
    ]
    hit_sources = {
        source_id
        for (source_id, _, _), covered, length in zip(
            query.gold_spans, span_covered, span_lengths
        )
        if covered >= length
    }
    gold_sources = {source_id for source_id, _, _ in query.gold_spans}
    return {
        "attempted_open_count": len(selected),
        "verified_open_count": len(verified),
        "opened_handles": [ref.handle for ref in selected],
        "verified_handles": [ref.handle for ref in verified],
        "opened_source_ids": sorted({ref.source_id for ref in verified}),
        "opened_gold_source_ids": sorted(
            gold_sources.intersection(ref.source_id for ref in verified)
        ),
        "gold_span_ids": span_ids,
        "fully_covered_gold_span_ids": hit_ids,
        "gold_span_recall": len(hit_ids) / len(span_ids),
        "gold_byte_coverage": sum(span_covered) / sum(span_lengths),
        "all_gold_spans_covered": len(hit_ids) == len(span_ids),
        "all_gold_sources_opened": gold_sources.issubset(
            {ref.source_id for ref in verified}
        ),
    }


class ThermalPacer:
    def __init__(
        self,
        max_temperature_c: int,
        resume_temperature_c: int,
        deadline_seconds: float,
    ) -> None:
        if resume_temperature_c >= max_temperature_c:
            raise ValueError("resume temperature must be below maximum temperature")
        self.max_temperature_c = max_temperature_c
        self.resume_temperature_c = resume_temperature_c
        self.deadline = time.monotonic() + deadline_seconds
        self.samples: list[int] = []
        self.guard_bursts: list[dict[str, Any]] = []

    def run_burst(self, label: str, operation):
        if time.monotonic() > self.deadline:
            raise TimeoutError(f"shared-pool evaluation exceeded time budget at {label}")
        with GpuThermalGuard(
            gpu_index=resolve_nvidia_smi_index(0),
            max_temp_c=float(self.max_temperature_c),
            soft_temp_c=67.0,
            resume_temp_c=float(self.resume_temperature_c),
            max_burst_seconds=120.0,
            require_ac=True,
        ) as guard:
            result = operation()
            torch.cuda.synchronize()
            guard.pace(
                soft_temp_c=67.0,
                sleep_s=2.0,
                max_wait_s=max(2.0, min(120.0, self.deadline - time.monotonic())),
            )
            metrics = guard.burst_summary()
        self.guard_bursts.append({"label": label, **metrics})
        self(label)
        return result

    def _temperature(self) -> int | None:
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            return int(output.strip().splitlines()[0])
        except (OSError, ValueError, subprocess.CalledProcessError):
            return None

    def __call__(self, label: str) -> None:
        while True:
            if time.monotonic() > self.deadline:
                raise TimeoutError(f"shared-pool evaluation exceeded time budget at {label}")
            temperature = self._temperature()
            if temperature is None:
                return
            self.samples.append(temperature)
            if temperature < self.max_temperature_c:
                return
            print(
                f"thermal_pause={temperature}C checkpoint={label}", flush=True
            )
            while temperature is not None and temperature > self.resume_temperature_c:
                if time.monotonic() > self.deadline:
                    raise TimeoutError("thermal cooldown exceeded the run time budget")
                time.sleep(6)
                temperature = self._temperature()
                if temperature is not None:
                    self.samples.append(temperature)


def _synchronize_if_cuda(atlas: ICAEAtlas) -> None:
    if atlas.device.type == "cuda":
        torch.cuda.synchronize(atlas.device)


def _rank_by_scores(refs: Sequence[DetailRef], scores: Sequence[float]) -> list[DetailRef]:
    if len(refs) != len(scores):
        raise ValueError("score count does not match detail reference count")
    return [
        refs[index]
        for index in sorted(
            range(len(refs)), key=lambda index: (-float(scores[index]), refs[index].handle)
        )
    ]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_shared_pool(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("this run requires CUDA; no CPU fallback is configured")
    started = time.perf_counter()
    pacer = ThermalPacer(
        args.max_temperature_c,
        args.resume_temperature_c,
        args.max_run_seconds,
    )
    selected_rows, selected_row_ids = select_rows_from_baseline(
        args.data,
        args.baseline_jsonl,
        args.queries,
        model_id=args.model_id,
        model_revision=args.model_revision,
        load_in_4bit=args.load_in_4bit,
        dataset_sha256=_sha256_file(args.data),
    )
    sources, queries = build_shared_pool(selected_rows)
    if len(queries) != len(selected_row_ids):
        raise RuntimeError("query selection and remapping counts disagree")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    pin_dir = output_dir / "pins"
    pin_dir.mkdir()

    quantization_config = None
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    atlas = load_pretrained_atlas(
        args.model_id,
        pretrained_path=args.model_path,
        model_revision=args.model_revision,
        memory_tokens=args.memory_tokens,
        detail_tokens=args.detail_tokens,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
        quantization_config=quantization_config,
        projection_rank=args.projection_rank,
    )
    atlas.load_adapter(args.adapter)
    atlas.eval()

    token_ids, _, _ = atlas._corpus_inputs(sources)
    source_bytes = {
        source.source_id: source.text.encode("utf-8") for source in sources
    }
    canonical_sources = list(sources)
    permuted_sources = list(sources)
    random.Random(args.seed).shuffle(permuted_sources)
    available_orders = {
        "canonical": canonical_sources,
        "permuted": permuted_sources,
    }
    order_names = [name.strip() for name in args.orders.split(",") if name.strip()]
    if not order_names or len(order_names) != len(set(order_names)):
        raise ValueError("orders must name each requested order once")
    if set(order_names).difference(available_orders):
        raise ValueError("orders may contain only canonical and permuted")
    orders = [(name, available_orders[name]) for name in order_names]

    per_query: list[dict[str, Any]] = []
    order_summaries: list[dict[str, Any]] = []
    for order_name, ordered_sources in orders:
        pacer(f"before_build_{order_name}")
        order_started = time.perf_counter()
        joint_build_started = time.perf_counter()
        def build_joint():
            with torch.inference_mode():
                return atlas.encode_corpus(
                    ordered_sources,
                    mode="joint",
                    source_batch_size=args.source_batch_size,
                    pace_fn=pacer,
                )

        joint_unpersisted = pacer.run_burst(
            f"joint_encode_{order_name}", build_joint
        )
        joint_build_seconds = time.perf_counter() - joint_build_started
        joint_path = pin_dir / order_name / "joint"
        joint_path.parent.mkdir(parents=True, exist_ok=True)
        joint_unpersisted.save(joint_path)
        joint_snapshot = AtlasSnapshot.load(joint_path)
        if joint_snapshot.snapshot_id != joint_unpersisted.snapshot_id:
            raise RuntimeError("joint pin changed during save/load round trip")

        independent_started = time.perf_counter()
        def build_independent():
            with torch.inference_mode():
                return atlas.encode_corpus(
                    ordered_sources,
                    mode="independent_position_matched",
                    source_batch_size=args.source_batch_size,
                    pace_fn=pacer,
                )

        independent_unpersisted = pacer.run_burst(
            f"independent_encode_{order_name}", build_independent
        )
        independent_build_seconds = time.perf_counter() - independent_started
        independent_path = pin_dir / order_name / "independent_position_matched"
        independent_unpersisted.save(independent_path)
        independent_snapshot = AtlasSnapshot.load(independent_path)
        if independent_snapshot.snapshot_id != independent_unpersisted.snapshot_id:
            raise RuntimeError("independent pin changed during save/load round trip")
        if independent_snapshot.detail_refs != joint_snapshot.detail_refs:
            raise RuntimeError("joint and independent pins do not share identical detail refs")
        if not torch.equal(
            independent_snapshot.detail_vectors, joint_snapshot.detail_vectors
        ):
            raise RuntimeError("joint and independent pins do not share identical details")

        refs = joint_snapshot.detail_refs
        window_texts = [
            source_bytes[ref.source_id][ref.start_byte : ref.end_byte].decode(
                "utf-8", errors="replace"
            )
            for ref in refs
        ]
        no_corpus_snapshot = joint_snapshot
        order_results: list[dict[str, Any]] = []
        for query in queries:
            bm25_scores = bm25_window_scores(query.question, window_texts)
            ranked_bm25 = _rank_by_scores(refs, bm25_scores)
            controls: dict[str, dict[str, Any]] = {}

            for arm, snapshot, reader_kwargs in (
                ("joint", joint_snapshot, {"pointer_only": True}),
                (
                    "independent_position_matched",
                    independent_snapshot,
                    {"pointer_only": True},
                ),
                (
                    "no_global_content",
                    joint_snapshot,
                    {"global_slots_enabled": False, "pointer_only": True},
                ),
                (
                    "no_corpus_content",
                    no_corpus_snapshot,
                    {"memory_enabled": False, "pointer_only": True},
                ),
            ):
                pacer(f"before_reader_{order_name}_{arm}")
                _synchronize_if_cuda(atlas)
                t0 = time.perf_counter()
                def run_reader():
                    with torch.inference_mode():
                        return atlas.reader_forward(
                            query.question, snapshot, **reader_kwargs
                        )

                output = pacer.run_burst(
                    f"reader_{order_name}_{query.row_hash}_{arm}", run_reader
                )
                _synchronize_if_cuda(atlas)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                scores = (
                    output["pointer_scores"][0].detach().float().cpu().tolist()
                )
                ranked = _rank_by_scores(output["detail_refs"], scores)
                controls[arm] = {
                    **evaluate_open_set(
                        query, ranked, source_bytes, args.open_budget
                    ),
                    "latency_ms": round(latency_ms, 3),
                    "snapshot_id": snapshot.snapshot_id,
                }

            controls["bm25"] = {
                **evaluate_open_set(query, ranked_bm25, source_bytes, args.open_budget),
                "latency_ms": None,
                "snapshot_id": None,
            }
            baseline_sources = set(
                controls["no_global_content"]["opened_gold_source_ids"]
            )
            baseline_spans = set(
                controls["no_global_content"]["fully_covered_gold_span_ids"]
            )
            for arm, record in controls.items():
                record["gain_source_ids_vs_no_global"] = sorted(
                    set(record["opened_gold_source_ids"]) - baseline_sources
                )
                record["loss_source_ids_vs_no_global"] = sorted(
                    baseline_sources - set(record["opened_gold_source_ids"])
                )
                record["gain_gold_span_ids_vs_no_global"] = sorted(
                    set(record["fully_covered_gold_span_ids"]) - baseline_spans
                )
                record["loss_gold_span_ids_vs_no_global"] = sorted(
                    baseline_spans - set(record["fully_covered_gold_span_ids"])
                )
                row = {
                    "order": order_name,
                    "row_hash": query.row_hash,
                    "question_hash": query.question_hash,
                    "arm": arm,
                    "gold_span_count": len(query.gold_spans),
                    "gold_source_count": len(
                        {source_id for source_id, _, _ in query.gold_spans}
                    ),
                    **record,
                }
                per_query.append(row)
                order_results.append(row)

        arm_summaries: dict[str, dict[str, float | int]] = {}
        for arm in ("joint", "independent_position_matched", "no_global_content", "no_corpus_content", "bm25"):
            records = [record for record in order_results if record["arm"] == arm]
            span_total = sum(record["gold_span_count"] for record in records)
            arm_summaries[arm] = {
                "queries": len(records),
                "all_gold_spans_covered_queries": sum(
                    bool(record["all_gold_spans_covered"]) for record in records
                ),
                "macro_gold_span_recall": sum(
                    float(record["gold_span_recall"]) for record in records
                ) / max(1, len(records)),
                "micro_gold_span_recall": sum(
                    len(record["fully_covered_gold_span_ids"]) for record in records
                ) / max(1, span_total),
                "macro_gold_byte_coverage": sum(
                    float(record["gold_byte_coverage"]) for record in records
                ) / max(1, len(records)),
                "macro_verified_open_count": sum(
                    int(record["verified_open_count"]) for record in records
                ) / max(1, len(records)),
            }
        order_summaries.append(
            {
                "order": order_name,
                "source_count": len(ordered_sources),
                "corpus_token_count": len(token_ids),
                "detail_window_count": len(refs),
                "joint_snapshot_id": joint_snapshot.snapshot_id,
                "independent_snapshot_id": independent_snapshot.snapshot_id,
                "joint_pin_bytes": sum(
                    file.stat().st_size for file in joint_path.iterdir() if file.is_file()
                ),
                "independent_pin_bytes": sum(
                    file.stat().st_size
                    for file in independent_path.iterdir()
                    if file.is_file()
                ),
                "joint_build_seconds": round(joint_build_seconds, 3),
                "independent_build_seconds": round(independent_build_seconds, 3),
                "joint_build_seconds_per_query": round(
                    joint_build_seconds / len(queries), 3
                ),
                "independent_build_seconds_per_query": round(
                    independent_build_seconds / len(queries), 3
                ),
                "arms": arm_summaries,
                "elapsed_seconds": round(time.perf_counter() - order_started, 3),
            }
        )
        print(
            f"completed_order={order_name} sources={len(ordered_sources)} "
            f"windows={len(refs)} joint_pin={joint_snapshot.snapshot_id[:12]} "
            f"independent_pin={independent_snapshot.snapshot_id[:12]}",
            flush=True,
        )

    for order_name in ("canonical", "permuted"):
        no_global = {
            (row["row_hash"], row["arm"]): row
            for row in per_query
            if row["order"] == order_name and row["arm"] == "no_global_content"
        }
        for row in per_query:
            if row["order"] != order_name or row["arm"] == "no_global_content":
                continue
            base = no_global[(row["row_hash"], "no_global_content")]
            row["gain_source_ids_vs_no_global"] = sorted(
                set(row["opened_gold_source_ids"])
                - set(base["opened_gold_source_ids"])
            )
            row["loss_source_ids_vs_no_global"] = sorted(
                set(base["opened_gold_source_ids"])
                - set(row["opened_gold_source_ids"])
            )
            row["gain_gold_span_ids_vs_no_global"] = sorted(
                set(row["fully_covered_gold_span_ids"])
                - set(base["fully_covered_gold_span_ids"])
            )
            row["loss_gold_span_ids_vs_no_global"] = sorted(
                set(base["fully_covered_gold_span_ids"])
                - set(row["fully_covered_gold_span_ids"])
            )

    report = {
        "benchmark": "latent_atlas_shared_pool_fixed_span_budget",
        "classification": "exploratory plumbing and utility screen; not a fresh holdout",
        "code_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "dataset_revision": args.dataset_revision,
        "dataset_sha256": _sha256_file(args.data),
        "adapter_sha256": _sha256_file(args.adapter),
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "projection_rank": args.projection_rank,
        "load_in_4bit": args.load_in_4bit,
        "gpu_guard_bursts": pacer.guard_bursts,
        "selected_query_count": len(queries),
        "selected_row_hashes": [query.row_hash for query in queries],
        "fixed_open_budget": args.open_budget,
        "detail_token_width": args.detail_tokens,
        "memory_slot_count": args.memory_tokens,
        "source_count": len(sources),
        "pool_corpus_token_count": len(token_ids),
        "detail_window_count": len(
            AtlasSnapshot.load(pin_dir / order_names[0] / "joint").detail_refs
        ),
        "source_batch_size": args.source_batch_size,
        "order_seed": args.seed,
        "orders_requested": order_names,
        "arms": [
            "joint",
            "independent_position_matched",
            "no_global_content",
            "no_corpus_content",
            "bm25",
        ],
        "protocol": {
            "one_query_blind_pin_per_arm_and_order_reused_across_all_queries": True,
            "query_text_or_membership_not_passed_to_encoder": True,
            "canonical_order_sorted_by_opaque_source_id": True,
            "permuted_order_is_seeded_sensitivity_replicate": "permuted" in order_names,
            "pool_deduplicated_by_exact_title_and_content": True,
            "gold_annotations_remapped_to_exact_sentence_byte_ranges": True,
            "all_arms_rank_the_same_non_overlapping_detail_windows": True,
            "every_attempted_span_open_counts_toward_budget": True,
            "each_open_verified_by_source_id_and_content_hash": True,
            "global_ablation_preserves_global_slot_positions_with_zero_vectors": True,
            "position_matched_independent_masks_other_source_content": True,
            "same_joint_reader_adapter_used_for_all_latent_states": True,
        },
        "limitations": [
            "The six selected validation queries and candidate sources appeared in the earlier 64-query pilot; this is exploratory and model-selected.",
            "The pool is a small union of validation contexts, not a representative large repository.",
            "Support-span coverage measures evidence opening, not answer correctness or general reasoning.",
            "One fixed adapter and a small model-selected query pool do not estimate training-seed or corpus-sample variation.",
        ],
        "thermal": {
            "max_temperature_c": args.max_temperature_c,
            "resume_temperature_c": args.resume_temperature_c,
            "observed_samples_c": pacer.samples,
            "max_observed_c": max(pacer.samples) if pacer.samples else None,
        },
        "orders": order_summaries,
        "per_query": per_query,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "artifacts_dir": str(output_dir),
    }
    _write_json(output_dir / "report.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--baseline-jsonl", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen3-8B")
    parser.add_argument(
        "--model-revision", default="b968826d9c46dd6066d109eabc6255188de91218"
    )
    parser.add_argument(
        "--dataset-revision", default="73ef86d097d97c56bf2fc96db34d5abfc6156cef"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=6)
    parser.add_argument("--open-budget", type=int, default=8)
    parser.add_argument("--memory-tokens", type=int, default=128)
    parser.add_argument("--detail-tokens", type=int, default=16)
    parser.add_argument("--source-batch-size", type=int, default=2)
    parser.add_argument(
        "--load-in-4bit", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--projection-rank", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--orders", default="canonical,permuted")
    parser.add_argument("--max-temperature-c", type=int, default=74)
    parser.add_argument("--resume-temperature-c", type=int, default=63)
    parser.add_argument("--max-run-seconds", type=float, default=1800.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_shared_pool(args)
    print(
        json.dumps(
            {
                "report": str(Path(args.output_dir) / "report.json"),
                "selected_query_count": report["selected_query_count"],
                "source_count": report["source_count"],
                "pool_corpus_token_count": report["pool_corpus_token_count"],
                "detail_window_count": report["detail_window_count"],
                "max_observed_temperature_c": report["thermal"]["max_observed_c"],
                "elapsed_seconds": report["elapsed_seconds"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
