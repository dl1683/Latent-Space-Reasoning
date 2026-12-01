"""Build once, persist native spans, and query new labels without corpus replay.

The numerical bank contains every admitted same-source span before thresholding.
The JSON manifest is audit metadata: offsets, identities, hashes and model pins.
Neither artifact contains source text, token strings, or token IDs. This module
does not infer entity identity, relations, or general cross-document answers.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from gliner.calibration import get_logit_calibration

from experiments.atlas_lane.probes.gliner_native_cache.run_pilot import (
    build_joined_context,
    collate_and_check,
    min_required,
    model_limits,
    preflight,
    same_source_span_mask,
    source_word_ids,
)
from experiments.atlas_lane.probes.packed_native_span_bank.packed_bank import PackedBank


FORMAT_VERSION = 1
_PIN_FIELDS = (
    "format_version", "model_pin", "model_signature", "sources", "word_starts",
    "word_ends", "word_owners", "grid_shape", "joined_source_sha256",
)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _world_pin(manifest: dict[str, Any]) -> str:
    payload = {key: manifest[key] for key in _PIN_FIELDS}
    return "gliner-world:" + _digest(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8"))


def _check_model_pin(model: Any, expected: str) -> None:
    """Honor the verified checkpoint identity attached by the runtime loader."""
    actual = getattr(model, "_resident_model_pin", None)
    if actual is not None and actual != expected:
        raise ValueError("Loaded checkpoint model pin does not match the requested world")


def _model_signature(model: Any) -> dict[str, Any]:
    config = model.config
    if getattr(config, "post_fusion_schema", "") or getattr(model.model, "cross_fuser", None) is not None:
        raise ValueError("A label-independent bi-encoder without post-fusion is required")
    if not getattr(config, "labels_encoder", None):
        raise ValueError("The checkpoint must have a separate label encoder")
    if getattr(config, "use_calibrator", False) or getattr(model, "calibrator", None) is not None:
        raise ValueError("A learned forward-hook calibrator is not supported by this factored reader")
    if not hasattr(model.model, "span_rep_layer") or not hasattr(model.model, "prompt_rep_layer"):
        raise ValueError("The native span and prompt heads are required")
    temperature, bias = get_logit_calibration(config)
    if not math.isfinite(temperature) or not math.isfinite(bias):
        raise ValueError("Invalid decoder calibration")
    return {
        "model_class": type(model.model).__name__,
        "hidden_size": int(config.hidden_size),
        "max_width": int(config.max_width),
        "span_mode": str(config.span_mode),
        "subtoken_pooling": str(getattr(config, "subtoken_pooling", "first")),
        "labels_encoder": str(config.labels_encoder),
        "logit_temperature": temperature,
        "logit_bias": bias,
    }


def _labels(labels: list[str]) -> list[str]:
    if not isinstance(labels, (list, tuple)) or not labels:
        raise ValueError("Supply a nonempty list of label strings")
    if any(not isinstance(label, str) or not label.strip() or label != label.strip() for label in labels):
        raise ValueError("Labels must be nonempty strings without surrounding whitespace")
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate labels are ambiguous")
    return list(labels)


def _documents(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(docs, list) or not docs:
        raise ValueError("Supply at least one complete source document")
    identifiers = []
    for doc in docs:
        if not isinstance(doc, dict) or not isinstance(doc.get("source_id"), str) or not doc["source_id"]:
            raise ValueError("Each source needs a nonempty source_id")
        if not isinstance(doc.get("text"), str) or not doc["text"].strip():
            raise ValueError("Each source needs nonempty text")
        identifiers.append(doc["source_id"])
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate source_id")
    return docs


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _prepare_native(model: Any, docs: list[dict[str, Any]], labels: list[str],
                    decode_threshold: float | None = None):
    """One complete joint context. Source text exists only in this build/cold call."""
    _model_signature(model)
    docs, labels = _documents(docs), _labels(labels)
    model.eval()
    limits = model_limits(model)
    text, sources = build_joined_context(docs)
    pf = preflight(model, text, labels, limits)
    if not pf["admitted"]:
        raise ValueError(f"Complete corpus refused before encoding: {pf['reason']}")
    if not pf["word_mapping_complete"]:
        raise ValueError("The tokenizer omitted a declared source word")
    device = model.device
    prepared, batch, checks = collate_and_check(model, text, labels, pf, device)
    owners = source_word_ids(prepared["start_token_map"], prepared["end_token_map"], sources)
    calls = {"count": 0}
    hook = model.model.token_rep_layer.bert_layer.register_forward_hook(
        lambda *_args: calls.__setitem__("count", calls["count"] + 1)
    )
    _sync(device)
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            output = model.run_batch(batch, move_to_device=False, return_vectors=True)
        _sync(device)
    finally:
        hook.remove()
    elapsed = time.perf_counter() - started
    if calls["count"] != 1:
        raise RuntimeError(f"Expected one joint text-encoder call, observed {calls['count']}")
    if output.span_embeddings is None:
        raise RuntimeError("The native model did not return pre-threshold spans")
    allowed = same_source_span_mask(batch, output.logits, owners, int(limits["max_span_width"]))
    grid = output.span_embeddings[0].detach().to(device="cpu", dtype=torch.float32).numpy()
    valid = allowed[0].cpu().numpy().astype(np.bool_)
    word_starts = [int(x) for x in prepared["start_token_map"][0]]
    word_ends = [int(x) for x in prepared["end_token_map"][0]]
    for source, doc in zip(sources, docs):
        for key in ("uri", "url", "source_uri", "source_version", "revision"):
            if key in doc:
                if not isinstance(doc[key], str):
                    raise ValueError(f"Audit field {key} must be a string")
                source[key] = doc[key]
    metadata = {
        "sources": sources,
        "word_starts": word_starts,
        "word_ends": word_ends,
        "word_owners": owners,
        "grid_shape": list(grid.shape[:2]),
        "joined_source_sha256": _digest(text.encode("utf-8")),
    }
    raw = output.logits[0].detach().to(device="cpu", dtype=torch.float32).numpy()[valid]
    stats = {
        "text_encoder_calls": calls["count"], "forward_seconds": elapsed,
        "word_count": int(pf["word_count"]), "text_token_count": int(pf["text_token_count"]),
        "valid_span_count": int(valid.sum()), "complete_ingestion": checks,
        "loaded_limits": limits,
    }
    # Keep the ordinary grid decoder independent of the warm packed decoder.
    # This control intentionally has source-side batch metadata available.
    cold_candidates = None
    if decode_threshold is not None:
        masked = output.logits.masked_fill(
            ~allowed.to(output.logits.device).unsqueeze(-1),
            torch.finfo(output.logits.dtype).min,
        )
        decoded = model.decoder.decode(
            tokens=batch["tokens"], id_to_classes=batch["id_to_classes"],
            model_output=masked, flat_ner=True, multi_label=False,
            threshold=decode_threshold,
        )
        cold_candidates = []
        width = int(metadata["grid_shape"][1])
        for entity in decoded[0]:
            position = int(entity.start) * width + int(entity.end) - int(entity.start)
            cold_candidates.append({
                **_locator(metadata, position), "label": str(entity.entity_type),
                "score": float(entity.score), "world_pin": None, "model_pin": None,
            })
        cold_candidates.sort(key=lambda x: (x["source_id"], x["start"], x["end"], x["label"]))
    return grid, valid, metadata, raw, stats, cold_candidates


def build_world(model: Any, docs: list[dict[str, Any]], output_dir: str | Path, model_pin: str) -> dict[str, Any]:
    """Encode the complete corpus once and create a new immutable generation."""
    if not isinstance(model_pin, str) or not model_pin:
        raise ValueError("A nonempty caller-verified model pin is required")
    _check_model_pin(model, model_pin)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Generation already exists: {output_dir}")
    started = time.perf_counter()
    grid, valid, metadata, _, stats, _ = _prepare_native(model, docs, ["entity"])
    manifest = {
        "format_version": FORMAT_VERSION, "model_pin": model_pin,
        "model_signature": _model_signature(model), **metadata,
    }
    manifest["world_pin"] = _world_pin(manifest)
    bank = PackedBank.pack(grid, valid, world_pin=manifest["world_pin"], model_pin=model_pin)
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest["bank_sha256"] = bank.save(output_dir / "bank.npz")
    manifest["build_stats"] = {
        **stats, "total_seconds": time.perf_counter() - started,
        "packed_vector_bytes": int(bank.vectors.nbytes),
        "packed_position_bytes": int(bank.positions.nbytes),
        "archive_bytes": (output_dir / "bank.npz").stat().st_size,
    }
    with (output_dir / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return manifest


def _locator(manifest: dict[str, Any], grid_position: int) -> dict[str, Any]:
    width = int(manifest["grid_shape"][1])
    start, end = grid_position // width, grid_position // width + grid_position % width
    owners = manifest["word_owners"]
    if start < 0 or end >= len(owners) or owners[start] < 0 or any(x != owners[start] for x in owners[start:end + 1]):
        raise ValueError("Candidate crosses an invalid source boundary")
    source = manifest["sources"][owners[start]]
    local_start = int(manifest["word_starts"][start]) - int(source["char_start"])
    local_end = int(manifest["word_ends"][end]) - int(source["char_start"])
    if not 0 <= local_start < local_end <= int(source["char_end"]) - int(source["char_start"]):
        raise ValueError("Candidate has invalid source offsets")
    return {
        "candidate_id": f"span:{grid_position}", "source_id": source["source_id"],
        "source_sha256": source["source_sha256"], "start": local_start, "end": local_end,
        "word_start": start, "word_end": end,
    }


def _decode(model: Any, manifest: dict[str, Any], positions: np.ndarray, logits: np.ndarray,
            labels: list[str], threshold: float) -> list[dict[str, Any]]:
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and within [0, 1]")
    width = int(manifest["grid_shape"][1])
    starts = positions // width
    boundaries = np.stack((starts, starts + positions % width), axis=-1)
    with torch.inference_mode():
        decoded = model.decoder.decode(
            tokens=[[]], id_to_classes={i + 1: label for i, label in enumerate(labels)},
            model_output=torch.from_numpy(np.array(logits, copy=True)).unsqueeze(0),
            span_idx=torch.from_numpy(boundaries).unsqueeze(0),
            span_mask=torch.ones((1, len(positions)), dtype=torch.bool),
            flat_ner=True, multi_label=False, threshold=threshold,
        )
    result = []
    for entity in decoded[0]:
        position = int(entity.start) * width + int(entity.end) - int(entity.start)
        record = _locator(manifest, position)
        result.append({
            **record, "label": str(entity.entity_type), "score": float(entity.score),
            "world_pin": manifest.get("world_pin"), "model_pin": manifest.get("model_pin"),
        })
    return sorted(result, key=lambda x: (x["source_id"], x["start"], x["end"], x["label"]))


def candidate_signature(records: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """Compare native decoded identities/locators without score rounding."""
    return sorted((x["source_id"], x["start"], x["end"], x["label"]) for x in records)


def _score_native(bank: PackedBank, projected: np.ndarray, world_pin: str, model_pin: str) -> np.ndarray:
    """Use the native Torch contraction backend on the packed persistent rows.

    NumPy BLAS is algebraically equivalent, but exceeded the predeclared 1e-5
    absolute tolerance on the public CPU fixture. No tolerance was relaxed.
    Keep numeric storage portable while preserving the native fp32 backend.
    """
    if (world_pin, model_pin) != (bank.world_pin, bank.model_pin):
        raise ValueError("Stale world or incompatible model")
    if (projected.ndim != 2 or projected.shape[1] != bank.vectors.shape[1]
            or projected.dtype != np.float32 or not np.isfinite(projected).all()):
        raise ValueError("Expected finite fp32 projected label rows")
    with torch.inference_mode():
        logits = torch.einsum(
            "ND,CD->NC", torch.from_numpy(bank.vectors.copy()),
            torch.from_numpy(np.array(projected, copy=True)),
        ).numpy()
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite logits")
    return logits


def cold_reference(model: Any, docs: list[dict[str, Any]], labels: list[str], threshold: float = 0.1) -> dict[str, Any]:
    """Ordinary source-replaying reference; use before disabling a model's text path."""
    labels = _labels(labels)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and within [0, 1]")
    _, valid, _, logits, stats, candidates = _prepare_native(model, docs, labels, threshold)
    positions = np.flatnonzero(valid).astype(np.int64)
    return {
        "labels": labels, "logits": logits, "positions": positions,
        "candidates": candidates,
        "stats": stats,
    }


class _BlockedTextTokenizer:
    def __init__(self, counters: dict[str, int]):
        self.counters = counters

    def __call__(self, *_args, **_kwargs):
        self.counters["text_tokenizer_attempts"] += 1
        raise RuntimeError("Resident query forbids corpus text tokenization")

    def __getattr__(self, _name):
        self.counters["text_tokenizer_attempts"] += 1
        raise RuntimeError("Resident query forbids corpus text tokenizer access")


class ResidentWorld:
    """Pinned numeric span reader. Loading permanently disables this model's text path."""

    @classmethod
    def load(cls, model: Any, world_dir: str | Path, expected_world_pin: str | None = None,
             expected_model_pin: str | None = None) -> "ResidentWorld":
        world_dir = Path(world_dir)
        manifest = json.loads((world_dir / "manifest.json").read_text(encoding="utf-8"))
        required = set(_PIN_FIELDS) | {"world_pin", "bank_sha256", "build_stats"}
        if set(manifest) != required or manifest["format_version"] != FORMAT_VERSION:
            raise ValueError("Unexpected manifest format or persistent fields")
        if _world_pin(manifest) != manifest["world_pin"]:
            raise ValueError("World manifest pin mismatch")
        if expected_world_pin is not None and manifest["world_pin"] != expected_world_pin:
            raise ValueError("Stale world pin")
        if expected_model_pin is not None and manifest["model_pin"] != expected_model_pin:
            raise ValueError("Incompatible model pin")
        _check_model_pin(model, manifest["model_pin"])
        if _model_signature(model) != manifest["model_signature"]:
            raise ValueError("Incompatible model architecture or decoder calibration")
        bank = PackedBank.load(world_dir / "bank.npz", artifact_sha256=manifest["bank_sha256"],
                               world_pin=manifest["world_pin"], model_pin=manifest["model_pin"])
        if list(bank.grid_shape) != manifest["grid_shape"]:
            raise ValueError("Bank and locator grid disagree")
        word_count = bank.grid_shape[0]
        if any(len(manifest[name]) != word_count for name in ("word_starts", "word_ends", "word_owners")):
            raise ValueError("Incomplete locator inventory")
        for position in bank.positions:
            _locator(manifest, int(position))
        result = cls()
        result.model, result.manifest, result.bank = model.eval(), manifest, bank
        result._positions = set(map(int, bank.positions))
        limits = model_limits(model)
        result._label_limit = min_required([
            limits["label_tokenizer_max_positions"], limits["label_backbone_max_positions"]
        ], "label positions")
        result._counters = {"text_encoder_attempts": 0, "text_tokenizer_attempts": 0}

        def forbidden_text_forward(*_args, **_kwargs):
            result._counters["text_encoder_attempts"] += 1
            raise RuntimeError("Resident query forbids corpus text encoding")

        model.model.token_rep_layer.bert_layer.forward = forbidden_text_forward
        model.data_processor.transformer_tokenizer = _BlockedTextTokenizer(result._counters)
        result.last_logits = None
        return result

    def query(self, labels: list[str], threshold: float = 0.1) -> dict[str, Any]:
        query_started = time.perf_counter()
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Threshold must be finite and within [0, 1]")
        before = dict(self._counters)
        labels = _labels(labels)
        _check_model_pin(self.model, self.manifest["model_pin"])
        if _model_signature(self.model) != self.manifest["model_signature"]:
            raise ValueError("Reader model configuration changed after load")
        tokenizer = self.model.data_processor.labels_tokenizer
        full = tokenizer(labels, truncation=False, padding=False, add_special_tokens=True)
        lengths = [len(row) for row in full["input_ids"]]
        if any(length > self._label_limit for length in lengths):
            raise ValueError("Label subword limit exceeded before label encoding")
        preflight_seconds = time.perf_counter() - query_started
        started = time.perf_counter()
        tokenized = tokenizer(labels, truncation=False, padding=True,
                              add_special_tokens=True, return_tensors="pt")
        for row, expected in enumerate(full["input_ids"]):
            actual = tokenized["input_ids"][row][tokenized["attention_mask"][row].bool()].tolist()
            if actual != expected:
                raise ValueError("Runtime label tokenization changed the complete sequence")
        device = self.model.device
        with torch.inference_mode():
            label_vectors = self.model.model.token_rep_layer.encode_labels(
                tokenized["input_ids"].to(device), tokenized["attention_mask"].to(device),
            )
            prompts = self.model.model.prompt_rep_layer(label_vectors.unsqueeze(0))
            projected = prompts[0].detach().to(device="cpu", dtype=torch.float32).numpy()
        label_seconds = time.perf_counter() - started
        scoring_started = time.perf_counter()
        logits = _score_native(self.bank, projected, self.manifest["world_pin"],
                               self.manifest["model_pin"])
        score_seconds = time.perf_counter() - scoring_started
        decode_started = time.perf_counter()
        candidates = _decode(self.model, self.manifest, self.bank.positions, logits, labels, threshold)
        decode_seconds = time.perf_counter() - decode_started
        self.last_logits = logits
        attempts = {key: value - before[key] for key, value in self._counters.items()}
        if any(attempts.values()):
            raise RuntimeError("A resident query attempted source replay")
        return {
            "world_pin": self.manifest["world_pin"], "model_pin": self.manifest["model_pin"],
            "labels": labels, "candidates": candidates,
            "stats": {
                "label_token_counts": lengths, "label_encoding_seconds": label_seconds,
                "label_preflight_seconds": preflight_seconds,
                "scoring_backend": "torch.einsum-fp32-cpu",
                "score_seconds": score_seconds, "decode_seconds": decode_seconds,
                "total_seconds": time.perf_counter() - query_started,
                "valid_span_count": len(self.bank.positions), "warm_text_encoder_calls": 0,
                **attempts, "fallback_calls": 0, "source_reads": 0,
            },
        }

    def read_exact(self, candidate: dict[str, Any], sources: list[dict[str, Any]] | dict[str, Any]) -> str:
        """Open a selected locator against exact source bytes, separately from inference."""
        if candidate.get("world_pin") != self.manifest["world_pin"] or candidate.get("model_pin") != self.manifest["model_pin"]:
            raise ValueError("Candidate pin mismatch")
        try:
            prefix, value = candidate["candidate_id"].split(":", 1)
            position = int(value)
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise ValueError("Invalid candidate identity") from exc
        if prefix != "span" or position not in self._positions:
            raise ValueError("Candidate is not in the retained inventory")
        expected = _locator(self.manifest, position)
        if any(candidate.get(key) != expected[key] for key in expected):
            raise ValueError("Candidate locator was altered")
        if isinstance(sources, list):
            _documents(sources)
            source_map = {doc["source_id"]: doc["text"] for doc in sources}
        elif isinstance(sources, dict):
            source_map = sources
        else:
            raise ValueError("Sources must be a source-ID mapping or document list")
        source = source_map.get(candidate["source_id"])
        if isinstance(source, dict):
            source = source.get("text")
        if not isinstance(source, str):
            raise ValueError("Pinned source unavailable")
        if _digest(source.encode("utf-8")) != candidate["source_sha256"]:
            raise ValueError("Source revision/hash mismatch")
        return source[candidate["start"]:candidate["end"]]
