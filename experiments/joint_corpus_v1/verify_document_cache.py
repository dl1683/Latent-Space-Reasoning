"""Re-encode every pinned source and audit the cached document vectors."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import torch

from experiments.joint_corpus_v1.atlas import CorpusAtlas
from experiments.joint_corpus_v1.embedder import Qwen3TextEmbedder, fingerprint_tokenizer
from experiments.joint_corpus_v1.harness_loop import PinnedCorpusSources
from experiments.joint_corpus_v1.orientation_screen import (
    DATASET_ORDER,
    MAX_QUERY_LENGTH,
    _document_vector_cache_receipt,
    _build_source_tables,
    _load_pinned_datasets,
    _model_snapshot_fingerprint,
    _validate_embedding_space,
    canonical_json,
)
from experiments.joint_corpus_v1.train_eval import DEFAULT_CACHE, DEFAULT_EMBEDDER_PATH


MIN_COSINE = 0.9995
MAX_NORM_DEVIATION = 1e-4
MAX_ROW_L2_ERROR = 0.04
MAX_COMPONENT_ABSOLUTE_ERROR = 0.005


def _vector_parity_metrics(cached: np.ndarray, encoded: np.ndarray) -> dict:
    """Return finite, scale-sensitive per-row checks for normalized vectors."""
    cached = np.asarray(cached, dtype=np.float32)
    encoded = np.asarray(encoded, dtype=np.float32)
    if cached.shape != encoded.shape or cached.ndim != 2:
        raise ValueError("cached and re-encoded vectors must have the same matrix shape")
    if not np.isfinite(cached).all() or not np.isfinite(encoded).all():
        raise ValueError("cached and re-encoded vectors must be finite")

    cached_norms = np.linalg.norm(cached, axis=1)
    encoded_norms = np.linalg.norm(encoded, axis=1)
    if not np.isfinite(cached_norms).all() or not np.isfinite(encoded_norms).all():
        raise ValueError("cached and re-encoded vector norms must be finite")
    cached_norm_error = np.abs(cached_norms - 1.0)
    encoded_norm_error = np.abs(encoded_norms - 1.0)
    cosine = np.einsum("ij,ij->i", cached, encoded) / np.maximum(
        cached_norms * encoded_norms, 1e-12
    )
    difference = encoded - cached
    row_l2_error = np.linalg.norm(difference, axis=1)
    row_max_abs_error = np.max(np.abs(difference), axis=1, initial=0.0)
    if not all(np.isfinite(values).all() for values in (
        cosine, row_l2_error, row_max_abs_error, cached_norm_error, encoded_norm_error
    )):
        raise ValueError("vector parity metrics must be finite")
    failed = (
        (cosine < MIN_COSINE)
        | (cached_norm_error > MAX_NORM_DEVIATION)
        | (encoded_norm_error > MAX_NORM_DEVIATION)
        | (row_l2_error > MAX_ROW_L2_ERROR)
        | (row_max_abs_error > MAX_COMPONENT_ABSOLUTE_ERROR)
    )
    return {
        "minimum_cosine": float(cosine.min(initial=1.0)),
        "cosine_sum": float(cosine.sum()),
        "maximum_cached_norm_deviation": float(cached_norm_error.max(initial=0.0)),
        "maximum_reencoded_norm_deviation": float(encoded_norm_error.max(initial=0.0)),
        "maximum_row_l2_error": float(row_l2_error.max(initial=0.0)),
        "maximum_component_absolute_error": float(row_max_abs_error.max(initial=0.0)),
        "rows_below_cosine_threshold": int(np.count_nonzero(cosine < MIN_COSINE)),
        "rows_outside_norm_tolerance": int(np.count_nonzero(
            (cached_norm_error > MAX_NORM_DEVIATION)
            | (encoded_norm_error > MAX_NORM_DEVIATION)
        )),
        "rows_above_l2_error_bound": int(np.count_nonzero(row_l2_error > MAX_ROW_L2_ERROR)),
        "rows_above_component_error_bound": int(np.count_nonzero(
            row_max_abs_error > MAX_COMPONENT_ABSOLUTE_ERROR
        )),
        "failed_rows": int(np.count_nonzero(failed)),
    }


def _atlas_code_parity(atlas: CorpusAtlas, datasets: dict, *, device: torch.device,
                       batch_rows: int) -> dict:
    """Bind the current row-ordered cache to the codes stored in this atlas."""
    _, _, document_vectors = _build_source_tables(atlas, datasets)
    return _atlas_code_parity_vectors(
        atlas, document_vectors, device=device, batch_rows=batch_rows
    )


def _atlas_code_parity_vectors(atlas: CorpusAtlas, document_vectors: np.ndarray, *,
                               device: torch.device, batch_rows: int) -> dict:
    if document_vectors.shape != (len(atlas.records), atlas.model.input_width):
        raise ValueError("reassembled document cache does not match atlas source rows")
    if not np.isfinite(document_vectors).all():
        raise ValueError("reassembled document cache contains non-finite values")
    if atlas.codes.shape != (len(atlas.records), atlas.model.rank):
        raise ValueError("persisted Atlas codes do not match source rows and rank")
    if not torch.isfinite(atlas.codes.float()).all():
        raise ValueError("persisted Atlas codes contain non-finite values")

    rows_checked = 0
    exactly_matching_rows = 0
    rows_matching_within_one_ulp = 0
    rows_over_one_ulp = 0
    values_over_one_ulp = 0
    maximum_ulp_distance = 0.0
    maximum_absolute_error = 0.0
    maximum_row_l2_error = 0.0
    for begin in range(0, len(document_vectors), batch_rows):
        end = min(begin + batch_rows, len(document_vectors))
        rows = torch.as_tensor(document_vectors[begin:end], dtype=torch.float32, device=device)
        computed = atlas.model.encode(rows)
        stored = atlas.codes[begin:end].to(device=device, dtype=torch.float32)
        if not torch.isfinite(computed).all():
            raise ValueError(f"recomputed Atlas codes are non-finite in rows {begin}:{end}")
        quantized = computed.to(dtype=atlas.codes.dtype)
        stored_half = atlas.codes[begin:end].numpy()
        quantized_half = quantized.cpu().numpy()
        if not np.isfinite(quantized_half).all():
            raise ValueError(f"FP16 Atlas code recomputation overflowed in rows {begin}:{end}")
        delta_half = np.abs(
            quantized_half.astype(np.float32) - stored_half.astype(np.float32)
        )
        with np.errstate(over="ignore", invalid="ignore"):
            next_up = np.nextafter(stored_half, np.float16(np.inf))
            next_down = np.nextafter(stored_half, np.float16(-np.inf))
        step_up = next_up.astype(np.float32) - stored_half.astype(np.float32)
        step_down = stored_half.astype(np.float32) - next_down.astype(np.float32)
        quantized_greater = quantized_half > stored_half
        quantized_less = quantized_half < stored_half
        equal_step = np.minimum(
            np.where(np.isfinite(step_up), step_up, np.inf),
            np.where(np.isfinite(step_down), step_down, np.inf),
        )
        directional_ulp = np.where(
            quantized_greater, step_up,
            np.where(quantized_less, step_down, equal_step),
        )
        if not np.isfinite(directional_ulp).all() or np.any(directional_ulp <= 0):
            raise ValueError("could not establish finite FP16 code quantization steps")
        within_one_ulp = delta_half <= directional_ulp
        exact_rows = np.all(delta_half == 0, axis=1)
        cell_ulp_distance = delta_half / directional_ulp
        row_within_one_ulp = np.all(within_one_ulp, axis=1)
        difference = computed - stored
        maximum_absolute_error = max(maximum_absolute_error, float(difference.abs().max().item()))
        maximum_row_l2_error = max(
            maximum_row_l2_error,
            float(torch.linalg.vector_norm(difference, dim=1).max().item()),
        )
        exactly_matching_rows += int(np.count_nonzero(exact_rows))
        rows_matching_within_one_ulp += int(np.count_nonzero(row_within_one_ulp))
        rows_over_one_ulp += int(np.count_nonzero(~row_within_one_ulp))
        values_over_one_ulp += int(np.count_nonzero(~within_one_ulp))
        maximum_ulp_distance = max(maximum_ulp_distance, float(cell_ulp_distance.max(initial=0.0)))
        rows_checked += end - begin
        print(f"Rebuilt pinned Atlas codes: {end}/{len(document_vectors)}", flush=True)
    mismatch_count = rows_checked - exactly_matching_rows
    return {
        "rows_checked": rows_checked,
        "rows_exact_after_fp16_quantization": exactly_matching_rows,
        "rows_with_any_fp16_code_delta": mismatch_count,
        "rows_matching_within_one_fp16_ulp": rows_matching_within_one_ulp,
        "rows_over_one_fp16_ulp": rows_over_one_ulp,
        "code_values_over_one_fp16_ulp": values_over_one_ulp,
        "maximum_fp16_ulp_distance": maximum_ulp_distance,
        "maximum_absolute_prequantization_error": maximum_absolute_error,
        "maximum_row_l2_prequantization_error": maximum_row_l2_error,
        "row_order_binding": "dataset cache vectors are assembled by exact (collection, chunk_id) atlas locators",
        "acceptance_rule": "every cached source vector re-encodes to persisted Atlas codes within one FP16 ULP per code value",
        "status": "passed" if values_over_one_ulp == 0 else "failed",
    }


def _validate_orientation_binding(
    orientation_result: dict,
    *,
    atlas: CorpusAtlas,
    atlas_manifest_sha256: str,
    cache_receipt: dict,
    model_fingerprint: str,
) -> dict:
    query_encoder = orientation_result.get("query_encoder", {})
    orientation_cache_receipt = orientation_result.get("document_vector_caches")
    legacy_cache_receipt_normalized = False
    if (orientation_cache_receipt != cache_receipt
            and atlas.metadata.get("dataset_embedding_caches") is None
            and isinstance(orientation_cache_receipt, dict)
            and isinstance(cache_receipt, dict)
            and set(orientation_cache_receipt) == set(cache_receipt)):
        projected = {}
        has_explicit_legacy_format = True
        for name, record in cache_receipt.items():
            if not isinstance(record, dict) or record.get("cache_format") != "legacy-v1":
                has_explicit_legacy_format = False
                break
            projected[name] = {
                key: value for key, value in record.items()
                if key not in {"cache_format", "builder_batch_size"}
            }
        if has_explicit_legacy_format and projected == orientation_cache_receipt:
            legacy_cache_receipt_normalized = True
    checks = {
        "atlas_generation_id": orientation_result.get("atlas_generation_id") == atlas.metadata.get("generation_id"),
        "atlas_manifest_sha256": orientation_result.get("atlas_manifest_sha256") == atlas_manifest_sha256,
        "document_vector_cache_receipts": (
            orientation_cache_receipt == cache_receipt or legacy_cache_receipt_normalized
        ),
        "qwen_model_fingerprint": query_encoder.get("model_fingerprint_sha256") == model_fingerprint,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"current cache/model inputs differ from the scored orientation receipt: {failed}")
    return {
        "status": "matched",
        "checks": checks,
        "legacy_cache_receipt_normalized": legacy_cache_receipt_normalized,
    }


def _validated_source_snapshot(atlas: CorpusAtlas, datasets: dict, orientation_result: dict):
    records = list(atlas.records)
    source_manifest = atlas.metadata.get("dataset_manifests")
    sources = PinnedCorpusSources.from_datasets(
        [datasets[name] for name in DATASET_ORDER],
        source_manifest,
        records,
        expected_locator_count=atlas.metadata.get("source_count"),
    )
    sources.validate_against_atlas(atlas)
    expected_snapshot = orientation_result.get("source_snapshot_sha256")
    if sources.snapshot_sha256 != expected_snapshot:
        raise ValueError("validated source snapshot differs from the scored orientation receipt")
    _, _, document_vectors = _build_source_tables(atlas, datasets)
    return document_vectors, sources.snapshot_sha256


def run(
    *,
    atlas_root: Path,
    generation_id: str,
    cache_dir: Path,
    model_path: Path,
    orientation_result_path: Path,
    embed_batch_size: int,
    device: str,
    batch_rows: int,
    legacy_v1_cache: bool = False,
) -> dict:
    if batch_rows <= 0 or embed_batch_size <= 0:
        raise ValueError("batch_rows and embed_batch_size must be positive")
    selected_device = torch.device(device)
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    started = perf_counter()
    atlas = CorpusAtlas.load(atlas_root, generation_id=generation_id, device=selected_device)
    if atlas.metadata.get("generation_id") != generation_id:
        raise ValueError("loaded atlas generation differs from the requested pin")
    datasets = _load_pinned_datasets(
        atlas, cache_dir, model_path, legacy_v1_cache=legacy_v1_cache,
    )
    if not orientation_result_path.is_file():
        raise FileNotFoundError(f"orientation result not found: {orientation_result_path}")
    orientation_result_bytes = orientation_result_path.read_bytes()
    orientation_result = json.loads(orientation_result_bytes)
    orientation_result_sha256 = hashlib.sha256(orientation_result_bytes).hexdigest()
    embedder = Qwen3TextEmbedder(
        model_path,
        device=str(selected_device),
        batch_size=embed_batch_size,
        max_length=MAX_QUERY_LENGTH,
        local_files_only=True,
    )
    config_sha256 = hashlib.sha256((model_path / "config.json").read_bytes()).hexdigest()
    model_fingerprint, model_file_hashes = _model_snapshot_fingerprint(model_path)
    embedding_space_validation = _validate_embedding_space(
        atlas.metadata,
        snapshot=model_path.name,
        model_config_sha256=config_sha256,
        tokenizer_fingerprint=fingerprint_tokenizer(embedder.tokenizer),
        query_instruction=embedder.query_text("{text}"),
        max_length=embedder.max_length,
        width=embedder.width,
    )
    cache_receipt = _document_vector_cache_receipt(
        datasets, cache_dir, model_path,
        cache_records=atlas.metadata.get("dataset_embedding_caches"),
        legacy_v1_cache=legacy_v1_cache,
    )
    atlas_manifest_sha256 = hashlib.sha256(
        canonical_json(atlas.metadata).encode("utf-8")
    ).hexdigest()
    orientation_binding = _validate_orientation_binding(
        orientation_result,
        atlas=atlas,
        atlas_manifest_sha256=atlas_manifest_sha256,
        cache_receipt=cache_receipt,
        model_fingerprint=model_fingerprint,
    )
    document_vectors, source_snapshot_sha256 = _validated_source_snapshot(
        atlas, datasets, orientation_result
    )

    rows_checked = 0
    global_metrics = {
        "minimum_cosine": 1.0,
        "cosine_sum": 0.0,
        "maximum_cached_norm_deviation": 0.0,
        "maximum_reencoded_norm_deviation": 0.0,
        "maximum_row_l2_error": 0.0,
        "maximum_component_absolute_error": 0.0,
        "rows_below_cosine_threshold": 0,
        "rows_outside_norm_tolerance": 0,
        "rows_above_l2_error_bound": 0,
        "rows_above_component_error_bound": 0,
        "failed_rows": 0,
    }
    per_dataset = {}
    for name in DATASET_ORDER:
        data = datasets[name]
        if data.document_vectors is None or len(data.document_vectors) != len(data.chunks):
            raise ValueError(f"{name} cached document vectors do not align with its pinned corpus")
        dataset_metrics = {
            "minimum_cosine": 1.0,
            "cosine_sum": 0.0,
            "maximum_cached_norm_deviation": 0.0,
            "maximum_reencoded_norm_deviation": 0.0,
            "maximum_row_l2_error": 0.0,
            "maximum_component_absolute_error": 0.0,
            "rows_below_cosine_threshold": 0,
            "rows_outside_norm_tolerance": 0,
            "rows_above_l2_error_bound": 0,
            "rows_above_component_error_bound": 0,
            "failed_rows": 0,
        }
        for begin in range(0, len(data.chunks), batch_rows):
            end = min(begin + batch_rows, len(data.chunks))
            texts = [chunk.text for chunk in data.chunks[begin:end]]
            cached = np.asarray(data.document_vectors[begin:end], dtype=np.float32)
            encoded = embedder.encode(texts, query=False)
            metrics = _vector_parity_metrics(cached, encoded)
            rows_checked += end - begin
            global_metrics["minimum_cosine"] = min(
                global_metrics["minimum_cosine"], metrics["minimum_cosine"]
            )
            dataset_metrics["minimum_cosine"] = min(
                dataset_metrics["minimum_cosine"], metrics["minimum_cosine"]
            )
            for key in global_metrics:
                if key != "minimum_cosine":
                    if key.startswith("maximum_"):
                        global_metrics[key] = max(global_metrics[key], metrics[key])
                        dataset_metrics[key] = max(dataset_metrics[key], metrics[key])
                    else:
                        global_metrics[key] += metrics[key]
                        dataset_metrics[key] += metrics[key]
            print(f"Checked {name} document vectors: {end}/{len(data.chunks)}", flush=True)
        per_dataset[name] = {
            "dataset_revision": data.revision,
            "row_count": len(data.chunks),
            **dataset_metrics,
        }

    atlas_code_parity = _atlas_code_parity_vectors(
        atlas, document_vectors, device=selected_device, batch_rows=batch_rows
    )
    doc_cache_passed = global_metrics["failed_rows"] == 0
    reported_global_metrics = {
        key: value for key, value in global_metrics.items() if key != "cosine_sum"
    }
    reported_global_metrics["mean_cosine"] = global_metrics["cosine_sum"] / max(rows_checked, 1)
    reported_per_dataset = {}
    for name, metrics in per_dataset.items():
        reported_per_dataset[name] = {
            key: value for key, value in metrics.items() if key != "cosine_sum"
        }
        reported_per_dataset[name]["mean_cosine"] = (
            metrics["cosine_sum"] / max(metrics["row_count"], 1)
        )

    cache_records = atlas.metadata.get("dataset_embedding_caches")
    if isinstance(cache_records, dict):
        builder_settings = {
            "cache_format": "v2",
            "per_dataset": {
                name: {
                    "internal_batch_size": record["execution_manifest"]["internal_batch_size"],
                    "outer_shard_size": record["execution_manifest"]["outer_shard_size"],
                }
                for name, record in cache_records.items()
            },
        }
    else:
        builder_settings = {
            "cache_format": "legacy-v1",
            "builder_batch_size": None,
        }

    result = {
        "schema": "lsr-joint-corpus-document-cache-parity-v1",
        "atlas_generation_id": generation_id,
        "atlas_manifest_sha256": atlas_manifest_sha256,
        "source_snapshot_sha256": source_snapshot_sha256,
        "orientation_result": {
            "path": str(orientation_result_path.resolve()),
            "sha256": orientation_result_sha256,
            "binding_validation": orientation_binding,
        },
        "embedding_space_validation": embedding_space_validation,
        "model": {
            "snapshot": model_path.name,
            "fingerprint_sha256": model_fingerprint,
            "files_sha256": model_file_hashes,
            "config_sha256": config_sha256,
            "tokenizer_fingerprint": fingerprint_tokenizer(embedder.tokenizer),
            "max_length": embedder.max_length,
            "document_reencode_batch_size": embed_batch_size,
        },
        "builder_settings": builder_settings,
        "reencode_settings": {
            "device": str(selected_device),
            "batch_size": embed_batch_size,
            "max_length": MAX_QUERY_LENGTH,
            "batch_rows": batch_rows,
            "torch": str(torch.__version__),
            "torch_cuda": torch.version.cuda,
        },
        "document_vector_caches": cache_receipt,
        "checked": {
            "rows": rows_checked,
            **reported_global_metrics,
            "thresholds": {
                "minimum_cosine": MIN_COSINE,
                "maximum_cached_and_reencoded_norm_deviation": MAX_NORM_DEVIATION,
                "maximum_row_l2_error": MAX_ROW_L2_ERROR,
                "maximum_component_absolute_error": MAX_COMPONENT_ABSOLUTE_ERROR,
            },
            "per_dataset": reported_per_dataset,
        },
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "atlas_code_parity": atlas_code_parity,
        "device": {
            "name": torch.cuda.get_device_name(selected_device) if selected_device.type == "cuda" else str(selected_device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(selected_device)) if selected_device.type == "cuda" else None,
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(selected_device)) if selected_device.type == "cuda" else None,
            "temperature_checks": embedder.temperature_checks,
            "cooldown_seconds": embedder.cooldown_seconds,
            "max_observed_temperature_c": embedder.maximum_temperature_c,
        },
        "runtime": {"wall_seconds": perf_counter() - started},
        "status": "passed" if doc_cache_passed and atlas_code_parity["status"] == "passed" else "failed",
        "scope": (
            "full-row numerical parity of current document caches against the pinned Qwen snapshot, "
            "plus exact FP16-code parity after reapplying the pinned Atlas projection in atlas row "
            "order. V2 generations bind each cache SHA and builder execution manifest in the Atlas; "
            "legacy-v1 generations have unknown historical builder batch/settings and only bind the "
            "live cache to the existing orientation receipt"
        ),
    }
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-root", type=Path,
                        default=Path(tempfile.gettempdir()) / "lsr_joint_corpus_harness_1796139628751557900")
    parser.add_argument("--generation-id", required=True)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_EMBEDDER_PATH)
    parser.add_argument(
        "--orientation-result", type=Path,
        default=Path(__file__).resolve().parent / "results" / "joint_corpus_orientation_screen_v1.json",
    )
    parser.add_argument(
        "--embed-batch-size", type=int, default=4,
        help="match the Atlas builder's document-embedding batch size",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-rows", type=int, default=256)
    parser.add_argument(
        "--legacy-v1-cache", action="store_true",
        help="allow explicit audit of an Atlas generation with no v2 cache manifest",
    )
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "results" / "joint_corpus_document_cache_parity_v1.json")
    args = parser.parse_args()
    result = run(
        atlas_root=args.atlas_root,
        generation_id=args.generation_id,
        cache_dir=args.cache_dir,
        model_path=args.model_path,
        orientation_result_path=args.orientation_result,
        embed_batch_size=args.embed_batch_size,
        device=args.device,
        batch_rows=args.batch_rows,
        legacy_v1_cache=args.legacy_v1_cache,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)
    print(json.dumps(result["checked"], indent=2), flush=True)
    if result["status"] != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
