"""Train and evaluate the shared ICAE-style Atlas reader on 2Wiki episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

from atlas.gpu_guard import GpuThermalGuard, resolve_nvidia_smi_index
from latent_atlas.atlas import (
    AtlasSnapshot,
    ICAEAtlas,
    Source,
    load_pretrained_atlas,
    open_pointer,
)


@dataclass
class Episode:
    row_id: str
    question: str
    sources: list[Source]
    title_by_source_id: dict[str, str]
    support_source_ids: list[str]
    support_titles: set[str]
    support_ranges: dict[str, list[tuple[int, int]]]

    @property
    def target_text(self) -> str:
        titles = sorted(self.support_titles)
        return (
            "Search these sources first: "
            + "; ".join(titles)
            + ". Compare the specific facts needed to answer the question, then verify them in the linked spans before drawing a conclusion."
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_dir():
        files = sorted(item for item in path.rglob("*") if item.is_file())
        if not files:
            raise ValueError(f"dataset directory contains no files: {path}")
        for item in files:
            digest.update(item.relative_to(path).as_posix().encode("utf-8"))
            digest.update(b"\0")
            with item.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
    else:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _source_text(title: str, sentences: list[str]) -> tuple[str, list[tuple[int, int]]]:
    parts = [title, "\n"]
    cursor = len(title) + 1
    spans = []
    for index, sentence in enumerate(sentences):
        sentence = str(sentence)
        if index:
            parts.append("\n")
            cursor += 1
        start = cursor
        parts.append(sentence)
        cursor += len(sentence)
        spans.append((start, cursor))
    text = "".join(parts)
    byte_spans = [
        (len(text[:start].encode("utf-8")), len(text[:end].encode("utf-8")))
        for start, end in spans
    ]
    return text, byte_spans


def _episode(row: dict[str, Any]) -> Episode | None:
    context = row["context"]
    sources: list[Source] = []
    title_by_source_id: dict[str, str] = {}
    ids_by_title: dict[str, list[str]] = {}
    spans_by_source_id: dict[str, list[tuple[int, int]]] = {}
    for index, (raw_title, raw_sentences) in enumerate(
        zip(context["title"], context["sentences"])
    ):
        title = str(raw_title)
        sentences = [str(sentence) for sentence in raw_sentences]
        text, sentence_spans = _source_text(title, sentences)
        source = Source(f"{title}\x1e{index}", text)
        sources.append(source)
        title_by_source_id[source.source_id] = title
        ids_by_title.setdefault(title, []).append(source.source_id)
        spans_by_source_id[source.source_id] = sentence_spans

    fact_titles = row["supporting_facts"]["title"]
    fact_sentences = row["supporting_facts"]["sent_id"]
    support_source_ids: set[str] = set()
    support_titles: set[str] = set()
    support_ranges: dict[str, list[tuple[int, int]]] = {}
    for raw_title, sentence_id in zip(fact_titles, fact_sentences):
        title = str(raw_title)
        candidates = ids_by_title.get(title, [])
        if not candidates:
            continue
        source_id = candidates[0]
        support_source_ids.add(source_id)
        support_titles.add(title)
        spans = spans_by_source_id[source_id]
        if 0 <= int(sentence_id) < len(spans):
            support_ranges.setdefault(source_id, []).append(spans[int(sentence_id)])

    if not sources or not support_source_ids:
        return None
    return Episode(
        row_id=str(row.get("id", row.get("_id", ""))),
        question=str(row["question"]),
        sources=sources,
        title_by_source_id=title_by_source_id,
        support_source_ids=sorted(support_source_ids),
        support_titles=support_titles,
        support_ranges=support_ranges,
    )


def _read_jsonl_ids(
    path: Path,
    *,
    model_id: str,
    model_revision: str,
    load_in_4bit: bool,
    dataset_sha256: str,
) -> set[str]:
    ids = set()
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                item = json.loads(line)
                if item.get("model_id") != model_id:
                    raise ValueError("held-out baseline model_id does not match training model")
                if item.get("model_revision") != model_revision:
                    raise ValueError("held-out baseline model revision does not match training model")
                if item.get("load_in_4bit") is not load_in_4bit:
                    raise ValueError("held-out baseline quantization does not match training model")
                if item.get("dataset_sha256") != dataset_sha256:
                    raise ValueError("held-out baseline was generated from a different dataset file")
                ids.add(str(item["row_id"]))
    return ids


def _thermal_state() -> int | None:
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


def _wait_if_hot(max_c: int, resume_c: int) -> None:
    temperature = _thermal_state()
    if temperature is None or temperature < max_c:
        return
    print(f"thermal_pause_at_c={temperature}", flush=True)
    while temperature is not None and temperature > resume_c:
        time.sleep(8)
        temperature = _thermal_state()
        print(f"thermal_resume_check_c={temperature}", flush=True)


def _select_training_episodes(
    path: Path,
    tokenizer: Any,
    heldout_titles: set[str],
    *,
    count: int,
    seed: int,
    max_corpus_tokens: int,
) -> tuple[list[Episode], int]:
    rows = pq.read_table(path).to_pylist()
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    selected: list[Episode] = []
    skipped_overlap = 0
    for index in indices:
        episode = _episode(rows[index])
        if episode is None:
            continue
        source_titles = set(episode.title_by_source_id.values())
        if source_titles.intersection(heldout_titles):
            skipped_overlap += 1
            continue
        token_count = 1
        for source in episode.sources:
            token_count += len(
                tokenizer(source.text, add_special_tokens=False)["input_ids"]
            ) + 1
        if token_count > max_corpus_tokens:
            continue
        selected.append(episode)
        if len(selected) == count:
            break
    if len(selected) < count:
        raise RuntimeError(f"selected only {len(selected)} of {count} training episodes")
    train_titles = {
        title for episode in selected for title in episode.title_by_source_id.values()
    }
    overlap = train_titles.intersection(heldout_titles)
    if overlap:
        raise AssertionError(f"training and held-out titles overlap: {sorted(overlap)[:3]}")
    return selected, skipped_overlap


def _support_ref_indices(atlas: ICAEAtlas, episode: Episode, snapshot) -> list[int]:
    refs = snapshot.detail_refs
    positives = []
    for index, ref in enumerate(refs):
        for start, end in episode.support_ranges.get(ref.source_id, []):
            if ref.start_byte < end and ref.end_byte > start:
                positives.append(index)
                break
    if not positives:
        positives = [
            index
            for index, ref in enumerate(refs)
            if ref.source_id in episode.support_source_ids
        ]
    if not positives:
        raise RuntimeError(f"episode {episode.row_id} has no pointer windows for gold evidence")
    return positives


def _evaluate_episode(
    atlas: ICAEAtlas,
    episode: Episode,
    *,
    encoder_mode: str,
    pin_directory: Path | None = None,
    max_temperature_c: int = 80,
    resume_temperature_c: int = 72,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    snapshot = atlas.encode_corpus(episode.sources, with_grad=False, mode=encoder_mode)
    if pin_directory is not None:
        snapshot.save(pin_directory)
        snapshot = AtlasSnapshot.load(pin_directory, device="cpu")
    result = atlas.orient(episode.question, snapshot, max_new_tokens=96, top_sources=5)
    predicted = [
        episode.title_by_source_id[candidate["source_id"]]
        for candidate in result["candidates"]
        if candidate["source_id"] in episode.title_by_source_id
    ]
    support = episode.support_titles
    hits = len(set(predicted[:5]).intersection(support))
    hit_positions = [index + 1 for index, title in enumerate(predicted) if title in support]
    exact = set(predicted[: len(support)]) == support
    pointer_open = None
    if pin_directory is not None and result["candidates"]:
        candidate = result["candidates"][0]
        pointer = next(
            ref for ref in snapshot.detail_refs if ref.handle == candidate["handle"]
        )
        raw_source = next(
            source.text.encode("utf-8")
            for source in episode.sources
            if source.source_id == candidate["source_id"]
        )
        opened = open_pointer(
            raw_source, pointer, source_id=candidate["source_id"]
        )
        pointer_open = {
            "verified": True,
            "byte_count": len(opened),
            "source_id": candidate["source_id"],
        }
    primary = {
        "row_id": episode.row_id,
        "question": episode.question,
        "gold_titles": sorted(support),
        "predicted_titles": predicted,
        "candidate_handles": [item["handle"] for item in result["candidates"]],
        "guidance": result["guidance"],
        "recall_at_5": hits / max(1, len(support)),
        "precision_at_5": hits / 5.0,
        "reciprocal_rank": 1.0 / hit_positions[0] if hit_positions else 0.0,
        "exact_support_set": exact,
        "pointer_open": pointer_open,
    }

    controls = []
    for control_name, control_snapshot in (
        ("no_corpus_content", snapshot),
        (
            "shuffled_details",
            replace(
                snapshot,
                detail_vectors=torch.roll(
                    snapshot.detail_vectors, shifts=1, dims=0
                ),
            ),
        ),
    ):
        _wait_if_hot(max_temperature_c, resume_temperature_c)
        ranking = atlas.reader_forward(
            episode.question,
            control_snapshot,
            memory_enabled=(control_name != "no_corpus_content"),
        )
        ordered_sources = sorted(
            ranking["source_scores"].items(), key=lambda pair: pair[1], reverse=True
        )[:5]
        control_titles = []
        for source_id, _ in ordered_sources:
            indices = [
                index
                for index, ref in enumerate(ranking["detail_refs"])
                if ref.source_id == source_id
            ]
            if not indices:
                continue
            best_index = max(
                indices,
                key=lambda index: float(
                    ranking["pointer_scores"][0, index].detach().float().cpu()
                ),
            )
            control_titles.append(episode.title_by_source_id[source_id])
        control_hits = len(set(control_titles[:5]).intersection(support))
        control_positions = [
            index + 1
            for index, title in enumerate(control_titles[:5])
            if title in support
        ]
        controls.append(
            {
                "row_id": episode.row_id,
                "control": control_name,
                "gold_titles": sorted(support),
                "predicted_titles": control_titles,
                "recall_at_5": control_hits / max(1, len(support)),
                "precision_at_5": control_hits / 5.0,
                "reciprocal_rank": 1.0 / control_positions[0]
                if control_positions
                else 0.0,
                "exact_support_set": set(control_titles[: len(support)]) == support,
            }
        )
    return primary, controls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--validation-data", type=Path, required=True)
    parser.add_argument("--heldout-baseline", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen3-8B")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--pointer-weight", type=float, default=1.0)
    parser.add_argument("--max-corpus-tokens", type=int, default=8192)
    parser.add_argument("--max-temperature-c", type=int, default=74)
    parser.add_argument("--resume-temperature-c", type=int, default=63)
    parser.add_argument("--max-gpu-burst-seconds", type=float, default=120.0)
    parser.add_argument(
        "--load-in-4bit", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--projection-rank", type=int, default=16)
    parser.add_argument("--memory-tokens", type=int, default=128)
    parser.add_argument("--detail-tokens", type=int, default=16)
    parser.add_argument("--encoder-mode", choices=("joint", "independent"), default="joint")
    parser.add_argument("--eval-limit", type=int, default=64)
    args = parser.parse_args()
    if args.resume_temperature_c >= args.max_temperature_c:
        parser.error("resume temperature must be below the maximum temperature")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.model_path), local_files_only=True, use_fast=True
    )
    heldout_ids = _read_jsonl_ids(
        args.heldout_baseline,
        model_id=args.model_id,
        model_revision=args.model_revision,
        load_in_4bit=args.load_in_4bit,
        dataset_sha256=_sha256_file(args.validation_data),
    )
    validation_rows = pq.read_table(args.validation_data).to_pylist()
    validation_episodes = []
    heldout_titles: set[str] = set()
    for row in validation_rows:
        if str(row.get("id", row.get("_id", ""))) not in heldout_ids:
            continue
        episode = _episode(row)
        if episode is not None:
            validation_episodes.append(episode)
            heldout_titles.update(episode.title_by_source_id.values())
    validation_episodes = validation_episodes[: args.eval_limit]
    if len(validation_episodes) != min(args.eval_limit, len(heldout_ids)):
        raise RuntimeError(
            f"baseline rows resolved to {len(validation_episodes)} validation episodes"
        )

    training, skipped_overlap = _select_training_episodes(
        args.train_data,
        tokenizer,
        heldout_titles,
        count=args.train_n,
        seed=args.seed,
        max_corpus_tokens=args.max_corpus_tokens,
    )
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
    atlas.train()
    checkpointing = False
    try:
        atlas.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        checkpointing = True
    except TypeError:
        atlas.backbone.gradient_checkpointing_enable()
        checkpointing = True
    except (AttributeError, NotImplementedError):
        pass

    trainable = [parameter for parameter in atlas.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.01)
    records_path = args.output_dir / "train_steps.jsonl"
    step = 0
    losses = []
    with records_path.open("w", encoding="utf-8") as records:
        for epoch in range(args.epochs):
            order = list(range(len(training)))
            random.Random(args.seed + epoch).shuffle(order)
            for episode_index in order:
                episode = training[episode_index]
                with GpuThermalGuard(
                    gpu_index=resolve_nvidia_smi_index(0),
                    max_temp_c=float(args.max_temperature_c),
                    soft_temp_c=67.0,
                    resume_temp_c=float(args.resume_temperature_c),
                    max_burst_seconds=args.max_gpu_burst_seconds,
                    require_ac=True,
                ) as gpu_guard:
                    optimizer.zero_grad(set_to_none=True)
                    snapshot = atlas.encode_corpus(
                        episode.sources, with_grad=True, mode=args.encoder_mode
                    )
                    positive_indices = _support_ref_indices(atlas, episode, snapshot)
                    result = atlas.reader_forward(
                        episode.question,
                        snapshot,
                        target_text=episode.target_text,
                        support_source_ids=episode.support_source_ids,
                        support_ref_indices=positive_indices,
                    )
                    lm_loss = result["loss"]
                    pointer_loss = result["pointer_loss"]
                    if lm_loss is None or pointer_loss is None:
                        raise RuntimeError("reader did not return both training losses")
                    loss = lm_loss + args.pointer_weight * pointer_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                    optimizer.step()
                    torch.cuda.synchronize(atlas.device)
                    gpu_guard.pace(
                        soft_temp_c=67.0, sleep_s=2.0, max_wait_s=120.0
                    )
                    gpu_metrics = gpu_guard.burst_summary()
                step += 1
                loss_item = float(loss.detach().cpu())
                lm_item = float(lm_loss.detach().cpu())
                pointer_item = float(pointer_loss.detach().cpu())
                losses.append(loss_item)
                record = {
                    "step": step,
                    "epoch": epoch,
                    "row_id": episode.row_id,
                    "loss": loss_item,
                    "language_loss": lm_item,
                    "pointer_loss": pointer_item,
                    "source_count": len(episode.sources),
                    "detail_count": len(snapshot.detail_refs),
                    "corpus_tokens": sum(
                        len(tokenizer(source.text, add_special_tokens=False)["input_ids"])
                        for source in episode.sources
                    ),
                    "gpu_temperature_c": _thermal_state(),
                    "gpu_memory_allocated_bytes": torch.cuda.memory_allocated(atlas.device),
                    "gpu_guard": gpu_metrics,
                }
                records.write(json.dumps(record) + "\n")
                records.flush()
                if step % 4 == 0 or step == 1:
                    print(
                        f"step={step} loss={loss_item:.4f} lm={lm_item:.4f} "
                        f"pointer={pointer_item:.4f} temp_c={record['gpu_temperature_c']} "
                        f"mem_gb={record['gpu_memory_allocated_bytes'] / (1024 ** 3):.2f}",
                        flush=True,
                    )
                del snapshot, result, loss, lm_loss, pointer_loss
                torch.cuda.empty_cache()

    atlas.eval()
    evaluation_path = args.output_dir / "atlas_heldout.jsonl"
    evaluation = []
    controls_path = args.output_dir / "atlas_controls.jsonl"
    controls = []
    with torch.inference_mode(), evaluation_path.open("w", encoding="utf-8") as stream:
        for index, episode in enumerate(validation_episodes):
            pin_directory = args.output_dir / "first_heldout_pin" if index == 0 else None
            with GpuThermalGuard(
                gpu_index=resolve_nvidia_smi_index(0),
                max_temp_c=float(args.max_temperature_c),
                soft_temp_c=67.0,
                resume_temp_c=float(args.resume_temperature_c),
                max_burst_seconds=args.max_gpu_burst_seconds,
                require_ac=True,
            ) as gpu_guard:
                record, control_rows = _evaluate_episode(
                    atlas,
                    episode,
                    encoder_mode=args.encoder_mode,
                    pin_directory=pin_directory,
                    max_temperature_c=args.max_temperature_c,
                    resume_temperature_c=args.resume_temperature_c,
                )
                torch.cuda.synchronize(atlas.device)
                gpu_guard.pace(
                    soft_temp_c=67.0, sleep_s=2.0, max_wait_s=120.0
                )
                record["gpu_guard"] = gpu_guard.burst_summary()
            evaluation.append(record)
            controls.extend(control_rows)
            stream.write(json.dumps(record, ensure_ascii=True) + "\n")
            if (index + 1) % 8 == 0 or index + 1 == len(validation_episodes):
                print(f"evaluated={index + 1}/{len(validation_episodes)}", flush=True)
    with controls_path.open("w", encoding="utf-8") as stream:
        for record in controls:
            stream.write(json.dumps(record, ensure_ascii=True) + "\n")

    adapter_path = atlas.save_adapter(args.output_dir / "atlas_adapter.safetensors")
    n_eval = max(1, len(evaluation))
    baseline_by_id = {}
    with args.heldout_baseline.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                item = json.loads(line)
                baseline_by_id[str(item["row_id"])] = item
    matched_baseline = [baseline_by_id[row["row_id"]] for row in evaluation]

    def mean_metric(items, metric):
        return sum(float(item[metric]) for item in items) / max(1, len(items))

    atlas_recall = mean_metric(evaluation, "recall_at_5")
    atlas_precision = mean_metric(evaluation, "precision_at_5")
    atlas_mrr = mean_metric(evaluation, "reciprocal_rank")
    atlas_exact = mean_metric(evaluation, "exact_support_set")
    baseline_recall = mean_metric(matched_baseline, "recall_at_k")
    baseline_precision = mean_metric(matched_baseline, "precision_at_k")
    baseline_mrr = mean_metric(matched_baseline, "reciprocal_rank")
    baseline_exact = mean_metric(matched_baseline, "exact_set")
    control_summary = {}
    for control_name in ("no_corpus_content", "shuffled_details"):
        control_items = [row for row in controls if row["control"] == control_name]
        control_summary[control_name] = {
            "recall_at_5": mean_metric(control_items, "recall_at_5"),
            "precision_at_5": mean_metric(control_items, "precision_at_5"),
            "mrr": mean_metric(control_items, "reciprocal_rank"),
            "exact_support_set_rate": mean_metric(control_items, "exact_support_set"),
        }
    summary = {
        "model_id": args.model_id,
        "model_revision": args.model_revision,
        "reader_revision": atlas.reader_revision,
        "adapter_sha256": _sha256_file(adapter_path),
        "encoder_mode": args.encoder_mode,
        "train_data_sha256": _sha256_file(args.train_data),
        "validation_data_sha256": _sha256_file(args.validation_data),
        "heldout_baseline_sha256": _sha256_file(args.heldout_baseline),
        "seed": args.seed,
        "training_episodes": len(training),
        "epochs": args.epochs,
        "heldout_episodes": len(evaluation),
        "train_heldout_title_overlap": 0,
        "unique_heldout_titles": len(heldout_titles),
        "training_examples_skipped_for_heldout_title_overlap": skipped_overlap,
        "memory_tokens": args.memory_tokens,
        "detail_tokens": args.detail_tokens,
        "projection_rank": args.projection_rank,
        "load_in_4bit": args.load_in_4bit,
        "learning_rate": args.learning_rate,
        "pointer_weight": args.pointer_weight,
        "gradient_checkpointing": checkpointing,
        "max_temperature_c": args.max_temperature_c,
        "max_gpu_burst_seconds": args.max_gpu_burst_seconds,
        "mean_training_loss": sum(losses) / max(1, len(losses)),
        "atlas_recall_at_5": atlas_recall,
        "atlas_precision_at_5": atlas_precision,
        "atlas_mrr": atlas_mrr,
        "atlas_exact_support_set_rate": atlas_exact,
        "fulltext_recall_at_5": baseline_recall,
        "fulltext_precision_at_5": baseline_precision,
        "fulltext_mrr": baseline_mrr,
        "fulltext_exact_support_set_rate": baseline_exact,
        "delta_recall_at_5": atlas_recall - baseline_recall,
        "delta_precision_at_5": atlas_precision - baseline_precision,
        "delta_mrr": atlas_mrr - baseline_mrr,
        "delta_exact_support_set_rate": atlas_exact - baseline_exact,
        "causal_controls": control_summary,
        "output_dir": str(args.output_dir),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
