from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import gliner
import torch
from gliner import GLiNER


CHECKPOINT_REVISION = "3a401e4902d93df04971c795fb1f42f37801aced"
GLINER_SOURCE_COMMIT = "beb41b3839267952d0f063c04dd6236e9fd93a38"
THRESHOLD = 0.10
MAX_LOGIT_ERROR = 1e-5
BASE_SCHEMA = ["virus", "disease"]
SCHEMAS = {
    "base": BASE_SCHEMA,
    "new_vocabulary": ["pathogen", "condition"],
    "permuted": ["disease", "virus"],
    "unrelated": ["organization", "date"],
}
SOURCE_DOCS = [
    {
        "source_id": "synthetic-report-a",
        "text": "SARS-CoV-2 was identified as a virus in the first report.",
    },
    {
        "source_id": "synthetic-report-b",
        "text": "The disease COVID-19 is associated with SARS-CoV-2.",
    },
]
BOUNDARY = "\n<LSR_SOURCE_BOUNDARY>\n"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite_limit(value: Any) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if number <= 0 or number > 100_000_000:
        return None
    return number


def model_limits(model: GLiNER) -> dict[str, int | None]:
    text_tokenizer = model.data_processor.transformer_tokenizer
    labels_tokenizer = model.data_processor.labels_tokenizer
    text_wrapper = model.model.token_rep_layer.bert_layer
    text_backbone = getattr(text_wrapper, "model", None)
    text_backbone_config = getattr(text_backbone, "config", None)
    label_wrapper = getattr(model.model.token_rep_layer, "labels_encoder", None)
    label_backbone = getattr(label_wrapper, "model", None)
    label_backbone_config = getattr(label_backbone, "config", None)
    return {
        "max_words": finite_limit(getattr(model.config, "max_len", None)),
        "text_tokenizer_max_positions": finite_limit(
            getattr(text_tokenizer, "model_max_length", None)
        ),
        "text_backbone_max_positions": finite_limit(
            getattr(text_backbone_config, "max_position_embeddings", None)
        ),
        "label_tokenizer_max_positions": finite_limit(
            getattr(labels_tokenizer, "model_max_length", None)
        ),
        "label_backbone_max_positions": finite_limit(
            getattr(label_backbone_config, "max_position_embeddings", None)
        ),
        "max_span_width": finite_limit(getattr(model.config, "max_width", None)),
    }


def min_required(values: list[int | None], label: str) -> int:
    usable = [value for value in values if value is not None]
    if not usable:
        raise RuntimeError(f"Could not identify a loaded {label} limit")
    return min(usable)


def preflight(
    model: GLiNER,
    text: str,
    labels: list[str],
    limits: dict[str, int | None],
) -> dict[str, Any]:
    tokens, starts, ends = model.prepare_inputs([text])
    word_count = len(tokens[0])
    text_limit = min_required(
        [limits["text_tokenizer_max_positions"], limits["text_backbone_max_positions"]],
        "text subword/backbone",
    )
    label_limit = min_required(
        [limits["label_tokenizer_max_positions"], limits["label_backbone_max_positions"]],
        "label subword/backbone",
    )
    if limits["max_words"] is not None and word_count > limits["max_words"]:
        return {
            "admitted": False,
            "reason": "word_limit",
            "word_count": word_count,
            "text_token_count": None,
            "label_token_counts": None,
        }

    text_tokenizer = model.data_processor.transformer_tokenizer
    labels_tokenizer = model.data_processor.labels_tokenizer
    text_encoding = text_tokenizer(
        tokens,
        is_split_into_words=True,
        add_special_tokens=True,
        truncation=False,
        padding=False,
    )
    text_ids = list(text_encoding["input_ids"][0])
    label_encoding = labels_tokenizer(
        labels,
        add_special_tokens=True,
        truncation=False,
        padding=False,
    )
    label_ids = [list(row) for row in label_encoding["input_ids"]]
    label_counts = [len(row) for row in label_ids]
    reason = None
    if len(text_ids) > text_limit:
        reason = "text_subword_limit"
    elif any(count > label_limit for count in label_counts):
        reason = "label_subword_limit"

    word_ids = text_encoding.word_ids(batch_index=0)
    expected_word_ids = list(range(word_count))
    observed_word_ids = sorted({word_id for word_id in word_ids if word_id is not None})
    return {
        "admitted": reason is None,
        "reason": reason,
        "tokens": tokens,
        "start_offsets": starts,
        "end_offsets": ends,
        "full_text_ids": text_ids,
        "full_label_ids": label_ids,
        "word_ids": word_ids,
        "word_mapping_complete": observed_word_ids == expected_word_ids,
        "word_count": word_count,
        "text_token_count": len(text_ids),
        "label_token_counts": label_counts,
    }


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def max_abs_error(
    left: torch.Tensor,
    right: torch.Tensor,
    valid_spans: torch.Tensor | None = None,
) -> float | None:
    difference = (left - right).abs()
    if valid_spans is not None:
        expanded = valid_spans.unsqueeze(-1).expand_as(difference)
        difference = difference.masked_select(expanded)
    if difference.numel() == 0:
        return None
    return float(difference.max().item())


def source_id_for_char_span(
    start: int, end: int, source_ranges: list[dict[str, Any]]
) -> str | None:
    for source in source_ranges:
        if start >= source["char_start"] and end <= source["char_end"]:
            return source["source_id"]
    return None


def source_word_ids(
    start_offsets: list[int], end_offsets: list[int], source_ranges: list[dict[str, Any]]
) -> list[int]:
    rows = start_offsets[0]
    ends = end_offsets[0]
    result = []
    for start, end in zip(rows, ends):
        owner = None
        for source_index, source in enumerate(source_ranges):
            if start >= source["char_start"] and end <= source["char_end"]:
                owner = source_index
                break
        result.append(-1 if owner is None else owner)
    return result


def same_source_span_mask(
    batch: dict[str, Any],
    logits: torch.Tensor,
    word_source_ids: list[int],
    max_width: int,
) -> torch.Tensor:
    batch_size, word_count, width, _ = logits.shape
    if batch_size != 1 or width != max_width or not word_source_ids:
        raise RuntimeError("Unexpected GLiNER output shape for source-boundary masking")
    span_index = batch["span_idx"][0].detach().cpu().reshape(word_count, width, 2)
    initial_mask = batch["span_mask"][0].detach().cpu().reshape(word_count, width).bool()
    source_ids = torch.tensor(word_source_ids, dtype=torch.long)
    starts = span_index[..., 0]
    ends = span_index[..., 1]
    in_range = (starts >= 0) & (ends >= starts) & (ends < len(word_source_ids))
    safe_starts = starts.clamp(0, len(word_source_ids) - 1)
    safe_ends = ends.clamp(0, len(word_source_ids) - 1)
    start_source = source_ids[safe_starts]
    valid = initial_mask & in_range & (start_source >= 0) & (start_source == source_ids[safe_ends])
    for offset in range(1, width):
        positions = starts + offset
        inside = positions <= ends
        safe_positions = positions.clamp(0, len(word_source_ids) - 1)
        valid &= (~inside) | (source_ids[safe_positions] == start_source)
    return valid.unsqueeze(0)


def decode_records(
    model: GLiNER,
    prepared: dict[str, Any],
    batch: dict[str, Any],
    text: str,
    source_ranges: list[dict[str, Any]],
    logits: torch.Tensor,
    valid_spans: torch.Tensor,
) -> list[dict[str, Any]]:
    masked_logits = logits.masked_fill(
        ~valid_spans.unsqueeze(-1), torch.finfo(logits.dtype).min
    )
    decoded = model.decoder.decode(
        batch["tokens"],
        batch["id_to_classes"],
        masked_logits,
        span_idx=None,
        span_mask=None,
        span_logits=None,
        flat_ner=True,
        threshold=THRESHOLD,
        multi_label=False,
    )
    starts = prepared["start_token_map"][0]
    ends = prepared["end_token_map"][0]
    result = []
    for entity in decoded[0]:
        word_start = int(entity.start)
        word_end = int(entity.end)
        if word_start < 0 or word_end < word_start or word_end >= len(starts):
            result.append({"roundtrip_ok": False, "reason": "word_offset_out_of_range"})
            continue
        char_start = int(starts[word_start])
        char_end = int(ends[word_end])
        surface = text[char_start:char_end]
        source_id = source_id_for_char_span(char_start, char_end, source_ranges)
        result.append(
            {
                "source_id": source_id,
                "word_start": word_start,
                "word_end": word_end,
                "char_start": char_start,
                "char_end": char_end,
                "text": surface,
                "label": str(entity.entity_type),
                "score": float(entity.score),
                "roundtrip_ok": source_id is not None and bool(surface),
            }
        )
    return sorted(
        result,
        key=lambda row: (
            row.get("source_id") or "",
            row.get("char_start", -1),
            row.get("char_end", -1),
            row.get("label", ""),
        ),
    )


def prediction_signature(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [
        (
            row.get("source_id"),
            row.get("word_start"),
            row.get("word_end"),
            row.get("char_start"),
            row.get("char_end"),
            row.get("text"),
            row.get("label"),
        )
        for row in rows
    ]


def prediction_score_error(
    left: list[dict[str, Any]], right: list[dict[str, Any]]
) -> float | None:
    def keyed(rows: list[dict[str, Any]]) -> dict[tuple[Any, ...], float]:
        return {
            (
                row.get("source_id"),
                row.get("char_start"),
                row.get("char_end"),
                row.get("text"),
                row.get("label"),
            ): float(row.get("score", 0.0))
            for row in rows
        }

    left_scores = keyed(left)
    right_scores = keyed(right)
    if left_scores.keys() != right_scores.keys():
        return None
    if not left_scores:
        return 0.0
    return max(abs(left_scores[key] - right_scores[key]) for key in left_scores)


def borderline_predictions(rows: list[dict[str, Any]], limit: int = 3) -> list[dict[str, Any]]:
    nearest = sorted(rows, key=lambda row: abs(float(row.get("score", 0.0)) - THRESHOLD))
    return [
        {
            "text": row.get("text"),
            "label": row.get("label"),
            "score": row.get("score"),
            "distance_from_threshold": abs(float(row.get("score", 0.0)) - THRESHOLD),
        }
        for row in nearest[:limit]
    ]


def tensor_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def cuda_sync() -> None:
    torch.cuda.synchronize()


def timed_forward(model: GLiNER, batch: dict[str, Any]) -> tuple[Any, float]:
    cuda_sync()
    started = time.perf_counter()
    output = model.run_batch(
        batch,
        threshold=THRESHOLD,
        move_to_device=False,
        return_vectors=True,
    )
    cuda_sync()
    return output, time.perf_counter() - started


def collate_and_check(
    model: GLiNER,
    text: str,
    labels: list[str],
    preflight_result: dict[str, Any],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    prepared = model.prepare_batch(text, labels)
    if prepared["tokens"] != preflight_result["tokens"]:
        raise RuntimeError("prepare_batch changed the complete splitter output")
    batch = model.collate_batch(
        prepared["input_x"],
        prepared["entity_types"],
        model.create_collator(),
        prepared["label_names"],
    )
    batch = move_batch_to_device(batch, device)

    runtime_ids = batch["input_ids"][0][batch["attention_mask"][0].bool()].detach().cpu().tolist()
    text_ids_equal = runtime_ids == preflight_result["full_text_ids"]
    runtime_words_mask = batch["words_mask"][0].detach().cpu().bool().tolist()
    word_ids = preflight_result["word_ids"]
    selected_word_ids = [
        word_id
        for word_id, selected in zip(word_ids, runtime_words_mask)
        if selected and word_id is not None
    ]
    word_mask_complete = sorted(selected_word_ids) == list(range(preflight_result["word_count"]))
    runtime_text_length = int(batch["text_lengths"].reshape(-1)[0].item())
    text_length_equal = runtime_text_length == preflight_result["word_count"]

    runtime_labels = batch["labels_input_ids"].detach().cpu()
    runtime_label_mask = batch["labels_attention_mask"].detach().cpu().bool()
    label_ids_equal = True
    runtime_label_counts = []
    for index, expected in enumerate(preflight_result["full_label_ids"]):
        actual = runtime_labels[index][runtime_label_mask[index]].tolist()
        runtime_label_counts.append(len(actual))
        label_ids_equal &= actual == expected

    checks = {
        "text_token_ids_complete": text_ids_equal,
        "word_ids_complete": bool(preflight_result["word_mapping_complete"]),
        "declared_word_mask_complete": word_mask_complete,
        "runtime_text_length_equal": text_length_equal,
        "label_token_ids_complete": bool(label_ids_equal),
        "runtime_label_token_counts": runtime_label_counts,
        "declared_word_count": preflight_result["word_count"],
        "runtime_text_length": runtime_text_length,
        "full_text_token_count": preflight_result["text_token_count"],
        "runtime_text_token_count": len(runtime_ids),
    }
    if not all(
        checks[key]
        for key in (
            "text_token_ids_complete",
            "word_ids_complete",
            "declared_word_mask_complete",
            "runtime_text_length_equal",
            "label_token_ids_complete",
        )
    ):
        raise RuntimeError(f"Complete-ingestion gate failed: {checks}")
    return prepared, batch, checks


def build_joined_context(docs: list[dict[str, str]]) -> tuple[str, list[dict[str, Any]]]:
    parts = []
    ranges = []
    cursor = 0
    for index, document in enumerate(docs):
        if index:
            parts.append(BOUNDARY)
            cursor += len(BOUNDARY)
        text = document["text"]
        start = cursor
        parts.append(text)
        cursor += len(text)
        ranges.append(
            {
                "source_id": document["source_id"],
                "char_start": start,
                "char_end": cursor,
                "source_sha256": sha256_bytes(text.encode("utf-8")),
                "source_bytes": len(text.encode("utf-8")),
            }
        )
    return "".join(parts), ranges


def refusal_probe(
    model: GLiNER,
    limits: dict[str, int | None],
    text_encoder_calls: dict[str, int],
    labels: list[str],
) -> dict[str, Any]:
    before = text_encoder_calls["count"]
    word_limit = int(limits["max_words"] or 0)
    word_text = " ".join(["alpha"] * (word_limit + 8))
    word_result = preflight(model, word_text, labels, limits)
    word_ok = not word_result["admitted"] and word_result["reason"] == "word_limit"

    text_limit = min_required(
        [limits["text_tokenizer_max_positions"], limits["text_backbone_max_positions"]],
        "text subword/backbone",
    )
    rare_word = "qzxjvkmbrt" * 12
    subword_result = None
    for count in (250, 500, 750, 1000, 1250, 1500, 1750, word_limit - 8):
        if count <= 0 or count >= word_limit:
            continue
        candidate = " ".join([rare_word] * count)
        current = preflight(model, candidate, labels, limits)
        if current["reason"] == "text_subword_limit":
            subword_result = current
            break
    subword_ok = subword_result is not None and not subword_result["admitted"]

    label_limit = min_required(
        [limits["label_tokenizer_max_positions"], limits["label_backbone_max_positions"]],
        "label subword/backbone",
    )
    long_label = " ".join(["disease"] * (label_limit + 20))
    label_result = preflight(model, "SARS-CoV-2 was detected.", [long_label], limits)
    label_ok = (
        not label_result["admitted"] and label_result["reason"] == "label_subword_limit"
    )
    after = text_encoder_calls["count"]
    return {
        "word_limit": {
            "passed": word_ok,
            "reason": word_result["reason"],
            "word_count": word_result["word_count"],
            "limit": limits["max_words"],
        },
        "text_subword_limit": {
            "passed": subword_ok,
            "reason": None if subword_result is None else subword_result["reason"],
            "word_count": None if subword_result is None else subword_result["word_count"],
            "text_token_count": None if subword_result is None else subword_result["text_token_count"],
            "limit": text_limit,
        },
        "label_limit": {
            "passed": label_ok,
            "reason": label_result["reason"],
            "label_token_counts": label_result["label_token_counts"],
            "limit": label_limit,
        },
        "text_encoder_calls_during_refusals": after - before,
        "passed": word_ok and subword_ok and label_ok and after == before,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    local_root = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    default_root = local_root / "LatentSpaceResearchReview" / "gliner_pilot"
    parser.add_argument("--model-dir", type=Path, default=default_root / "model")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("result.json"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("This receipt is scoped to the available CUDA inference environment")
    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"Local checkpoint directory not found: {args.model_dir}")
    if importlib.metadata.version("gliner") != "0.2.30":
        raise RuntimeError("Run this frozen pilot with the locally pinned GLiNER 0.2.30 source")
    source_root = Path(gliner.__file__).resolve().parent.parent
    source_commit = subprocess.run(
        ["git", "-C", str(source_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    source_dirty = subprocess.run(
        ["git", "-C", str(source_root), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if source_commit != GLINER_SOURCE_COMMIT or source_dirty:
        raise RuntimeError("The local GLiNER source checkout is not the frozen clean revision")

    model_file = args.model_dir / "pytorch_model.bin"
    expected_model_sha = "185e0841b73fc671e2da60ce6f9be857abba9771d6424a1267b7908988be48b9"
    actual_model_sha = sha256_file(model_file)
    if actual_model_sha != expected_model_sha:
        raise RuntimeError("Local GLiNER checkpoint hash does not match the frozen revision")

    torch.set_grad_enabled(False)
    device = torch.device("cuda")
    model = GLiNER.from_pretrained(
        str(args.model_dir),
        map_location="cuda",
        local_files_only=True,
        dtype=torch.float32,
    ).eval()
    limits = model_limits(model)
    if any(limits[key] is None for key in ("max_words", "max_span_width")):
        raise RuntimeError(f"Incomplete loaded GLiNER limits: {limits}")
    text_limit = min_required(
        [limits["text_tokenizer_max_positions"], limits["text_backbone_max_positions"]],
        "text subword/backbone",
    )
    label_limit = min_required(
        [limits["label_tokenizer_max_positions"], limits["label_backbone_max_positions"]],
        "label subword/backbone",
    )

    text_calls = {"count": 0}
    text_encoder = model.model.token_rep_layer.bert_layer
    hook = text_encoder.register_forward_hook(
        lambda _module, _inputs, _output: text_calls.__setitem__("count", text_calls["count"] + 1)
    )
    try:
        refusals = refusal_probe(model, limits, text_calls, ["virus"])
        joined_text, source_ranges = build_joined_context(SOURCE_DOCS)
        joined_source_sha = sha256_bytes(joined_text.encode("utf-8"))
        main_schema_rows = []
        base_span_cache = None
        base_word_cache = None
        base_batch = None
        base_logits = None
        cache_bytes = None
        started_all = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()

        for schema_name, requested_labels in SCHEMAS.items():
            before_preflight_calls = text_calls["count"]
            pf = preflight(model, joined_text, requested_labels, limits)
            if not pf["admitted"]:
                raise RuntimeError(f"Admitted main context was refused: {schema_name}: {pf['reason']}")
            if not pf["word_mapping_complete"]:
                raise RuntimeError(f"Full tokenizer omitted a source word: {schema_name}")

            prepared, batch, completeness = collate_and_check(
                model, joined_text, requested_labels, pf, device
            )
            if text_calls["count"] != before_preflight_calls:
                raise RuntimeError("Preflight or collation unexpectedly called the text model")
            word_owners = source_word_ids(
                prepared["start_token_map"], prepared["end_token_map"], source_ranges
            )
            cold, cold_seconds = timed_forward(model, batch)
            cold_calls = text_calls["count"] - before_preflight_calls
            if cold.span_embeddings is None or cold.words_embedding is None:
                raise RuntimeError("Cold pass did not return requested span and word states")

            allowed = same_source_span_mask(
                batch,
                cold.logits,
                word_owners,
                int(limits["max_span_width"]),
            ).to(device)
            cold_predictions = decode_records(
                model, prepared, batch, joined_text, source_ranges, cold.logits, allowed
            )
            if not all(row["roundtrip_ok"] for row in cold_predictions):
                raise RuntimeError("A cold predicted span failed source-boundary round trip")

            if base_span_cache is None:
                base_span_cache = cold.span_embeddings.detach().clone()
                base_word_cache = cold.words_embedding.detach().clone()
                base_batch = batch
                base_logits = cold.logits.detach().clone()
                cache_bytes = {
                    "span_vectors": tensor_bytes(base_span_cache),
                    "word_vectors": tensor_bytes(base_word_cache),
                    "span_indices": tensor_bytes(batch["span_idx"]),
                    "span_mask": tensor_bytes(batch["span_mask"]),
                    "word_mask": tensor_bytes(batch["words_mask"]),
                    "source_boundary_mask": tensor_bytes(allowed),
                    "source_locator_json": len(
                        json.dumps(source_ranges, separators=(",", ":")).encode("utf-8")
                    ),
                }
            else:
                if not torch.equal(batch["span_idx"], base_batch["span_idx"]):
                    raise RuntimeError("Candidate span indices changed across label schemas")
                if not torch.equal(batch["input_ids"], base_batch["input_ids"]):
                    raise RuntimeError("Text input IDs changed across label schemas")

            normalized_labels = prepared["entity_types"]
            if normalized_labels and isinstance(normalized_labels[0], list):
                normalized_labels = normalized_labels[0]
            warm_start_calls = text_calls["count"]
            cuda_sync()
            warm_started = time.perf_counter()
            label_vectors = model.encode_labels(list(normalized_labels))
            warm_prompts = model.model.prompt_rep_layer(label_vectors.unsqueeze(0))
            span_cache_logits = torch.einsum(
                "BLKD,BCD->BLKC", base_span_cache, warm_prompts
            )
            masked_span_index = batch["span_idx"] * batch["span_mask"].unsqueeze(-1)
            word_cache_spans = model.model.span_rep_layer(base_word_cache, masked_span_index)
            word_cache_logits = torch.einsum(
                "BLKD,BCD->BLKC", word_cache_spans, warm_prompts
            )
            cuda_sync()
            warm_seconds = time.perf_counter() - warm_started
            warm_text_calls = text_calls["count"] - warm_start_calls

            valid = allowed
            span_error = max_abs_error(cold.logits, span_cache_logits, valid)
            word_error = max_abs_error(cold.logits, word_cache_logits, valid)
            prompt_error = max_abs_error(cold.prompts_embedding, warm_prompts)
            cold_span_cache_error = max_abs_error(cold.span_embeddings, base_span_cache)
            cold_word_cache_error = max_abs_error(cold.words_embedding, base_word_cache)
            warm_predictions = decode_records(
                model, prepared, batch, joined_text, source_ranges, span_cache_logits, allowed
            )
            word_predictions = decode_records(
                model, prepared, batch, joined_text, source_ranges, word_cache_logits, allowed
            )
            if not all(row["roundtrip_ok"] for row in warm_predictions + word_predictions):
                raise RuntimeError("A warm predicted span failed source-boundary round trip")

            row = {
                "schema": schema_name,
                "labels": list(normalized_labels),
                "word_count": pf["word_count"],
                "text_token_count": pf["text_token_count"],
                "label_token_counts": pf["label_token_counts"],
                "completeness": completeness,
                "valid_same_source_candidates": int(valid.sum().item()),
                "excluded_or_invalid_candidates": int(valid.numel() - valid.sum().item()),
                "cold_text_encoder_calls": cold_calls,
                "warm_text_encoder_calls": warm_text_calls,
                "cold_forward_seconds": cold_seconds,
                "warm_label_and_score_seconds": warm_seconds,
                "max_abs_logits_error_span_cache": span_error,
                "max_abs_logits_error_word_cache": word_error,
                "max_abs_prompt_error": prompt_error,
                "max_abs_span_state_change_vs_base": cold_span_cache_error,
                "max_abs_word_state_change_vs_base": cold_word_cache_error,
                "cold_predictions": cold_predictions,
                "warm_span_cache_predictions": warm_predictions,
                "warm_word_cache_predictions": word_predictions,
                "max_abs_prediction_score_error_span_cache": prediction_score_error(
                    cold_predictions, warm_predictions
                ),
                "max_abs_prediction_score_error_word_cache": prediction_score_error(
                    cold_predictions, word_predictions
                ),
                "borderline_cold_predictions": borderline_predictions(cold_predictions),
                "borderline_warm_span_cache_predictions": borderline_predictions(warm_predictions),
                "decoded_span_cache_equal": prediction_signature(cold_predictions)
                == prediction_signature(warm_predictions),
                "decoded_word_cache_equal": prediction_signature(cold_predictions)
                == prediction_signature(word_predictions),
            }
            if schema_name == "permuted":
                base_order = SCHEMAS["base"]
                permutation = [normalized_labels.index(label) for label in base_order]
                reordered = cold.logits[..., permutation]
                row["max_abs_permutation_error_to_base"] = max_abs_error(
                    base_logits, reordered, valid
                )
            main_schema_rows.append(row)

        cache_locator_json = len(
            json.dumps(source_ranges, separators=(",", ":")).encode("utf-8")
        )
        del base_span_cache, base_word_cache, base_batch, base_logits
        torch.cuda.empty_cache()

        canary_words = ["alpha"] * 1800
        tail_sentence = "The virus SARS-CoV-2 was detected."
        tail_text = " ".join(canary_words) + " " + tail_sentence
        tail_source = [{"source_id": "synthetic-tail-canary", "text": tail_text}]
        tail_joined, tail_ranges = build_joined_context(tail_source)
        tail_pf = preflight(model, tail_joined, ["virus"], limits)
        if not tail_pf["admitted"]:
            raise RuntimeError(f"Within-limit tail canary refused: {tail_pf['reason']}")
        tail_prepared, tail_batch, tail_complete = collate_and_check(
            model, tail_joined, ["virus"], tail_pf, device
        )
        tail_start_calls = text_calls["count"]
        tail_output, tail_seconds = timed_forward(model, tail_batch)
        tail_word_owners = source_word_ids(
            tail_prepared["start_token_map"], tail_prepared["end_token_map"], tail_ranges
        )
        tail_allowed = same_source_span_mask(
            tail_batch,
            tail_output.logits,
            tail_word_owners,
            int(limits["max_span_width"]),
        ).to(device)
        tail_predictions = decode_records(
            model,
            tail_prepared,
            tail_batch,
            tail_joined,
            tail_ranges,
            tail_output.logits,
            tail_allowed,
        )
        tail_target_start = len(tail_joined) - len(tail_sentence)
        tail_found = any(
            row.get("text") == "SARS-CoV-2"
            and row.get("label") == "virus"
            and row.get("source_id") == "synthetic-tail-canary"
            and row.get("char_start", 0) >= tail_target_start
            for row in tail_predictions
        )
        if not all(row["roundtrip_ok"] for row in tail_predictions):
            raise RuntimeError("A tail-canary span failed source-boundary round trip")
        cuda_sync()
        total_seconds = time.perf_counter() - started_all

        schema_parity = all(
            row["max_abs_logits_error_span_cache"] is not None
            and row["max_abs_logits_error_span_cache"] <= MAX_LOGIT_ERROR
            and row["max_abs_logits_error_word_cache"] is not None
            and row["max_abs_logits_error_word_cache"] <= MAX_LOGIT_ERROR
            and row["max_abs_prompt_error"] is not None
            and row["max_abs_prompt_error"] <= MAX_LOGIT_ERROR
            and row["max_abs_prediction_score_error_span_cache"] is not None
            and row["max_abs_prediction_score_error_span_cache"] <= MAX_LOGIT_ERROR
            and row["max_abs_prediction_score_error_word_cache"] is not None
            and row["max_abs_prediction_score_error_word_cache"] <= MAX_LOGIT_ERROR
            and row["max_abs_span_state_change_vs_base"] is not None
            and row["max_abs_span_state_change_vs_base"] <= MAX_LOGIT_ERROR
            and row["max_abs_word_state_change_vs_base"] is not None
            and row["max_abs_word_state_change_vs_base"] <= MAX_LOGIT_ERROR
            and row["warm_text_encoder_calls"] == 0
            and row["decoded_span_cache_equal"]
            and row["decoded_word_cache_equal"]
            for row in main_schema_rows
        )
        permutation_row = next(row for row in main_schema_rows if row["schema"] == "permuted")
        permutation_ok = permutation_row.get("max_abs_permutation_error_to_base", float("inf")) <= MAX_LOGIT_ERROR
        completeness_ok = all(
            all(
                row["completeness"][key]
                for key in (
                    "text_token_ids_complete",
                    "word_ids_complete",
                    "declared_word_mask_complete",
                    "runtime_text_length_equal",
                    "label_token_ids_complete",
                )
            )
            for row in main_schema_rows
        ) and tail_complete["text_token_ids_complete"] and tail_complete["word_ids_complete"]
        no_text_calls_during_refusal = refusals["text_encoder_calls_during_refusals"] == 0
        pilot_passed = (
            refusals["passed"]
            and no_text_calls_during_refusal
            and completeness_ok
            and schema_parity
            and permutation_ok
            and tail_found
        )

        result = {
            "schema": "gliner-native-span-cache-qualification-v1",
            "verdict": "qualified_component" if pilot_passed else "not_qualified",
            "scope": "inference-only cache/readout mechanics; no relation or joint-corpus quality claim",
            "checkpoint": {
                "name": "knowledgator/gliner-bi-edge-v2.0",
                "revision": CHECKPOINT_REVISION,
                "gliner_source_commit": source_commit,
                "weights_sha256": actual_model_sha,
                "weights_bytes": model_file.stat().st_size,
                "dtype": str(next(model.parameters()).dtype),
            },
            "runtime": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "gliner": importlib.metadata.version("gliner"),
                "transformers": importlib.metadata.version("transformers"),
                "platform": platform.platform(),
                "gpu": torch.cuda.get_device_name(0),
                "limits": limits,
                "effective_text_token_limit": text_limit,
                "effective_label_token_limit": label_limit,
            },
            "source_context": {
                "source_count": len(source_ranges),
                "source_records": source_ranges,
                "joined_utf8_sha256": joined_source_sha,
                "joined_char_count": len(joined_text),
                "cross_source_attention": "joint input; no attention mask between source records",
            },
            "refusal_probes": refusals,
            "schema_runs": main_schema_rows,
            "cache_storage_bytes": cache_bytes,
            "tail_canary": {
                "word_count": tail_pf["word_count"],
                "text_token_count": tail_pf["text_token_count"],
                "cold_text_encoder_calls": text_calls["count"] - tail_start_calls,
                "cold_forward_seconds": tail_seconds,
                "target_span_found": tail_found,
                "target_span_char_start": tail_target_start,
                "predictions": tail_predictions,
                "completeness": tail_complete,
            },
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
            "elapsed_seconds": total_seconds,
            "training_tokens": 0,
            "limitations": [
                "Synthetic, narrow inference pilot; not corpus-level relation or retrieval evidence.",
                "Passing applies only to this checkpoint, processor, dtype, tokenizer, and tested input shape.",
                "Span and word cache bytes exclude the model weights and Python object overhead.",
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({
            "verdict": result["verdict"],
            "output": str(args.output),
            "schema_parity": schema_parity,
            "permutation_ok": permutation_ok,
            "completeness_ok": completeness_ok,
            "refusal_probes_passed": refusals["passed"],
            "tail_found": tail_found,
            "peak_cuda_allocated_bytes": result["peak_cuda_allocated_bytes"],
            "elapsed_seconds": total_seconds,
        }, indent=2))
        return 0 if pilot_passed else 2
    finally:
        hook.remove()


if __name__ == "__main__":
    raise SystemExit(main())
