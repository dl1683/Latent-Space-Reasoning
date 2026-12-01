"""Writer-only factorial replay over already-opened HotpotQA evidence.

No dense/BM25 search is run. The four cells cross the saved search-only and
Atlas-opened evidence sequences with an absent or orientation-only map. The
original full-map outputs are retained as historical anchors; their map
examples are not mixed into the orientation-only factor.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import torch

from experiments.joint_corpus_v1.atlas import CorpusAtlas
from experiments.joint_corpus_v1.embedder import Qwen3TextEmbedder, fingerprint_tokenizer
from experiments.joint_corpus_v1.harness_loop import (
    JointCorpusSession,
    load_pinned_cached_sources,
)
from experiments.joint_corpus_v1.task_level_hotpot_pilot import (
    ANSWER_OUTPUT_CAP,
    DEFAULT_ANSWERS,
    DEFAULT_ATLAS_ROOT,
    DEFAULT_CACHE_DIR,
    DEFAULT_EMBEDDER_PATH,
    DEFAULT_GENERATION_ID,
    DEFAULT_WRITER_PATH,
    EVIDENCE_TOKEN_CAP,
    MODEL_TOKEN_CAP,
    CachedQueryEmbedder,
    _build_orientation_context,
    _count_tokens,
    _format_messages,
    _generate_batches,
    _load_pinned_datasets,
    _make_budget,
    _make_manifest,
    _read_map_examples,
    _render_answer_prompt,
    _sha256_file,
    load_hotpot_tasks,
    score_answer,
)

DEFAULT_PILOT_RESULT = Path(__file__).parent / "results" / (
    "joint_corpus_hotpot_task_level_fixed_search_v1.json"
)
DEFAULT_OUTPUT = Path(__file__).parent / "results" / (
    "joint_corpus_hotpot_writer_only_factorial_v1.json"
)
MAP_REFERENCE_HEADER = "Exact pinned map-reference passages:"


def source_text_from_receipt(receipt: Mapping[str, Any], text_by_key: Mapping[tuple[str, str], str]) -> dict:
    """Recover and verify the exact byte span represented by a saved read receipt."""
    collection = str(receipt.get("collection", ""))
    source_id = str(receipt.get("source_id", ""))
    if not collection or not source_id.startswith(collection + ":"):
        raise ValueError("receipt source identity is not collection-qualified")
    key = (collection, source_id)
    if key not in text_by_key:
        raise ValueError(f"receipt source is absent from the pinned cache: {source_id}")
    raw = text_by_key[key].encode("utf-8")
    start, end = int(receipt["start_byte"]), int(receipt["end_byte"])
    if start < 0 or end < start or end > len(raw):
        raise ValueError(f"receipt byte span is outside its source: {source_id}")
    span = raw[start:end]
    try:
        text = span.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"receipt byte span is not UTF-8 aligned: {source_id}") from error
    digest = sha256(span).hexdigest()
    if digest != receipt.get("span_sha256") or digest != receipt.get("text_sha256"):
        raise ValueError(f"receipt bytes do not match the saved source: {source_id}")
    if len(span) != receipt.get("text_utf8_bytes"):
        raise ValueError(f"receipt byte count does not match the saved source: {source_id}")
    return {
        "status": "VERIFIED_SOURCE_BYTES",
        "collection": collection,
        "source_id": source_id,
        "source_uri": receipt["source_uri"],
        "revision": receipt["revision"],
        "start_byte": start,
        "end_byte": end,
        "span_sha256": digest,
        "text_sha256": digest,
        "text_utf8_bytes": len(span),
        "text_tokens": int(receipt["text_tokens"]),
        "text": text,
        "lane": receipt["lane"],
    }


def build_factorial_cells(question: str, search_reads: Sequence[dict],
                          atlas_reads: Sequence[dict], orientation_only: str) -> dict:
    """Keep each evidence sequence fixed while toggling only map orientation."""
    if MAP_REFERENCE_HEADER in orientation_only:
        raise ValueError("orientation-only context must not include map-reference passages")
    return {
        "search_no_map": {"question": question, "orientation": "", "reads": list(search_reads)},
        "search_orientation": {
            "question": question, "orientation": orientation_only, "reads": list(search_reads),
        },
        "atlas_no_map": {"question": question, "orientation": "", "reads": list(atlas_reads)},
        "atlas_orientation": {
            "question": question, "orientation": orientation_only, "reads": list(atlas_reads),
        },
    }


def _render_cell(tokenizer, cell: Mapping[str, Any]) -> str:
    return _format_messages(
        tokenizer,
        _render_answer_prompt(cell["question"], cell["orientation"], cell["reads"]),
        thinking=True,
    )


def _paired_effect(left: Sequence[float], right: Sequence[float]) -> dict:
    deltas = [float(b) - float(a) for a, b in zip(left, right, strict=True)]
    return {
        "mean_delta": sum(deltas) / max(len(deltas), 1),
        "wins_ties_losses": [sum(d > 1e-12 for d in deltas),
                             sum(abs(d) <= 1e-12 for d in deltas),
                             sum(d < -1e-12 for d in deltas)],
        "task_deltas": deltas,
    }


def run_factorial(*, answer_file: Path, pilot_result: Path, atlas_root: Path,
                  generation_id: str, cache_dir: Path, embedder_path: Path,
                  writer_path: Path, output_path: Path, device: str = "cuda") -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    started = time.perf_counter()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    pilot = json.loads(pilot_result.read_text(encoding="utf-8"))
    if pilot.get("schema") != "lsr-joint-corpus-hotpot-task-level-pilot-v1":
        raise ValueError("unexpected saved pilot schema")
    if pilot.get("writer_map_mode") != "planner_and_writer":
        raise ValueError("source pilot must be the full planner-and-writer arm")
    answer_hash = _sha256_file(answer_file)
    if answer_hash != pilot["dataset"]["answer_file_sha256"]:
        raise ValueError("HotpotQA answer file differs from the frozen pilot")
    pilot_hash = _sha256_file(pilot_result)

    atlas = CorpusAtlas.load(atlas_root, generation_id=generation_id, device="cpu")
    if atlas.metadata.get("generation_id") != pilot["atlas"]["generation_id"]:
        raise ValueError("loaded Atlas generation differs from the frozen pilot")
    atlas_manifest_sha256 = sha256(
        json.dumps(atlas.metadata, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if atlas_manifest_sha256 != pilot["atlas"]["atlas_manifest_sha256"]:
        raise ValueError("loaded Atlas manifest differs from the frozen pilot")
    sources = load_pinned_cached_sources(atlas)
    if sources.snapshot_sha256 != pilot["atlas"]["source_snapshot_sha256"]:
        raise ValueError("loaded Atlas does not match the frozen pilot")
    datasets = _load_pinned_datasets(atlas, cache_dir)
    tasks, data_identity = load_hotpot_tasks(answer_file, nano_data=datasets["nano_hotpotqa"])
    original_rows = {row["task_id"]: row for row in pilot["tasks"]}
    if [task.task_id for task in tasks] != [row["task_id"] for row in pilot["tasks"]]:
        raise ValueError("current deterministic task roster differs from the saved pilot")

    writer_tokenizer = AutoTokenizer.from_pretrained(writer_path, local_files_only=True)
    writer_tokenizer.padding_side = "left"
    token_counter = lambda text: _count_tokens(writer_tokenizer, text)
    tokenizer_fingerprint = fingerprint_tokenizer(writer_tokenizer)
    if tokenizer_fingerprint != pilot["models"]["writer_tokenizer_fingerprint"]:
        raise ValueError("writer tokenizer differs from the frozen pilot")
    if Path(writer_path).name != pilot["models"]["writer_snapshot"]:
        raise ValueError("writer model path is not the frozen pilot snapshot")
    if Path(embedder_path).name != pilot["models"]["query_embedder_snapshot"]:
        raise ValueError("query encoder path is not the frozen pilot snapshot")
    base_embedder = Qwen3TextEmbedder(
        embedder_path, device=device, batch_size=16,
        max_length=int(atlas.metadata["embedding_space"]["max_length"]),
        local_files_only=True,
    )
    embedder = CachedQueryEmbedder(base_embedder)
    embedder.add([task.question for task in tasks])

    text_by_key: dict[tuple[str, str], str] = {}
    for name, dataset in datasets.items():
        for chunk in dataset.chunks:
            source_id = f"{name}:{chunk.chunk_id}"
            text_by_key[(name, source_id)] = chunk.text

    prompts: list[str] = []
    prompt_meta: list[tuple[str, str, dict, int]] = []
    task_rows: list[dict] = []
    reconstruction = {"atlas_orientation_routes": 0, "atlas_map_reference_reads": 0,
                      "dense_bm25_search_routes": 0}
    for task in tasks:
        saved = original_rows[task.task_id]
        baseline = saved["search_only"]
        atlas_saved = saved["atlas_then_search"]
        baseline_receipts = baseline["verified_source_read_receipts"]
        atlas_receipts = atlas_saved["verified_source_read_receipts"]
        if not all(item.get("writer_visible") is True for item in baseline_receipts + atlas_receipts):
            raise ValueError(f"saved evidence was not fully writer-visible for {task.task_id}")
        search_reads = [source_text_from_receipt(row, text_by_key) for row in baseline_receipts]
        atlas_reads = [source_text_from_receipt(row, text_by_key) for row in atlas_receipts]
        if any(_count_tokens(writer_tokenizer, read["text"]) != read["text_tokens"]
               for read in search_reads + atlas_reads):
            raise ValueError(f"receipt tokenizer counts differ from the frozen writer for {task.task_id}")
        search_read_tokens = sum(read["text_tokens"] for read in search_reads)
        atlas_read_tokens = sum(read["text_tokens"] for read in atlas_reads)
        if search_read_tokens > EVIDENCE_TOKEN_CAP or atlas_read_tokens > EVIDENCE_TOKEN_CAP:
            raise ValueError(f"saved evidence exceeds the frozen cap for {task.task_id}")

        map_session = JointCorpusSession(
            atlas, sources, embedder,
            obligation_manifest=_make_manifest(task.task_id),
            budget=_make_budget(token_counter, tokenizer_fingerprint),
        )
        view = map_session.route_view(
            query=task.question,
            view_id="writer-factorial-map-reconstruction",
            relation="rewrite",
            obligation_id="primary-evidence",
            candidate_count=0,
            orientation_area_count=3,
            examples_per_area=1,
        )
        map_reads = _read_map_examples(map_session, view, limit=3)
        reconstruction["atlas_orientation_routes"] += 1
        reconstruction["atlas_map_reference_reads"] += len(map_reads)
        expected_map_ids = [row["source_id"] for row in atlas_receipts if row["lane"] == "atlas_map"]
        actual_map_ids = [str(read["source_id"]) for read in map_reads]
        if actual_map_ids != expected_map_ids:
            raise ValueError(f"reconstructed Atlas map sources differ for {task.task_id}")
        orientation_only = _build_orientation_context(view, [])
        full_map_context = _build_orientation_context(view, map_reads)
        if MAP_REFERENCE_HEADER in orientation_only:
            raise AssertionError("map examples unexpectedly entered the orientation-only context")
        if (sha256(full_map_context.encode("utf-8")).hexdigest()
                != atlas_saved["map_context_sha256"]
                or len(full_map_context) != atlas_saved["map_context_chars"]):
            raise ValueError(f"full map context does not reproduce saved receipt for {task.task_id}")

        cells = build_factorial_cells(task.question, search_reads, atlas_reads, orientation_only)
        prompts_for_task = {name: _render_cell(writer_tokenizer, cell)
                            for name, cell in cells.items()}
        baseline_prompt_hash = sha256(prompts_for_task["search_no_map"].encode()).hexdigest()
        original_atlas_prompt = _format_messages(
            writer_tokenizer,
            _render_answer_prompt(task.question, full_map_context, atlas_reads),
            thinking=True,
        )
        original_atlas_prompt_hash = sha256(original_atlas_prompt.encode()).hexdigest()
        if baseline_prompt_hash != baseline["final_input_sha256"]:
            raise ValueError(f"baseline prompt failed byte-exact reconstruction for {task.task_id}")
        if original_atlas_prompt_hash != atlas_saved["final_input_sha256"]:
            raise ValueError(f"full Atlas prompt failed byte-exact reconstruction for {task.task_id}")

        cell_entries = {}
        for name, arm_result, prompt in (
            ("search_no_map", baseline, prompts_for_task["search_no_map"]),
            ("atlas_full_map_historical", atlas_saved, original_atlas_prompt),
        ):
            cell_entries[name] = {
                "prediction": arm_result["prediction"],
                "token_f1": arm_result["token_f1"],
                "exact_match": arm_result["exact_match"],
                "answer_complete": arm_result["answer_complete"],
                "prompt_sha256": sha256(prompt.encode()).hexdigest(),
                "input_tokens": arm_result["final_input_tokens"],
                "output_tokens": arm_result["final_output_tokens"],
                "evidence_source_ids": [read["source_id"] for read in
                                         (search_reads if name == "search_no_map" else atlas_reads)],
                "evidence_tokens": search_read_tokens if name == "search_no_map" else atlas_read_tokens,
                "generation_source": "reused_frozen_pilot_result",
            }
        for name in ("search_orientation", "atlas_no_map", "atlas_orientation"):
            prompt = prompts_for_task[name]
            input_tokens = token_counter(prompt)
            if input_tokens + ANSWER_OUTPUT_CAP > MODEL_TOKEN_CAP:
                raise ValueError(f"writer prompt exceeds model-token cap for {task.task_id}:{name}")
            if name.startswith("search_"):
                evidence_tokens = search_read_tokens
                evidence_reads = search_reads
            else:
                evidence_tokens = atlas_read_tokens
                evidence_reads = atlas_reads
            if evidence_tokens > EVIDENCE_TOKEN_CAP:
                raise ValueError(f"writer evidence exceeds cap for {task.task_id}:{name}")
            prompts.append(prompt)
            prompt_meta.append((task.task_id, name, cells[name], input_tokens))
            cell_entries[name] = {
                "prompt_sha256": sha256(prompt.encode()).hexdigest(),
                "input_tokens": input_tokens,
                "max_output_tokens": ANSWER_OUTPUT_CAP,
                "evidence_source_ids": [read["source_id"] for read in evidence_reads],
                "evidence_tokens": evidence_tokens,
                "map_context_sha256": (sha256(cells[name]["orientation"].encode()).hexdigest()
                                       if cells[name]["orientation"] else None),
                "map_context_tokens": token_counter(cells[name]["orientation"])
                                      if cells[name]["orientation"] else 0,
                "generation_source": "new_writer_only_replay",
            }
        task_rows.append({
            "task_id": task.task_id,
            "question": task.question,
            "task_type": task.task_type,
            "difficulty": task.difficulty,
            "qrel_support_recall": {
                "search_evidence": baseline["support_qrel_recall"],
                "atlas_opened_evidence": atlas_saved["support_qrel_recall"],
            },
            "cells": cell_entries,
        })

    writer_model = AutoModelForCausalLM.from_pretrained(
        writer_path,
        dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
        low_cpu_mem_usage=True,
        local_files_only=True,
        attn_implementation="sdpa",
    ).to(device).eval()
    outputs = _generate_batches(
        writer_model, writer_tokenizer, prompts,
        max_new_tokens=ANSWER_OUTPUT_CAP, thinking=True, device=device, batch_size=2,
    )
    by_id = {task.task_id: task for task in tasks}
    task_by_id = {row["task_id"]: row for row in task_rows}
    for (task_id, cell_name, cell, input_tokens), generated in zip(prompt_meta, outputs, strict=True):
        task = by_id[task_id]
        answer_metrics = score_answer(generated["text"], task.answer)
        row = task_by_id[task_id]["cells"][cell_name]
        row.update({
            "prediction": generated["text"],
            "token_f1": answer_metrics["token_f1"],
            "exact_match": answer_metrics["exact_match"],
            "answer_complete": generated["complete_thinking"],
            "output_tokens": generated["new_tokens"],
            "actual_input_plus_output_tokens": input_tokens + generated["new_tokens"],
        })

    cell_names = ("search_no_map", "search_orientation", "atlas_no_map", "atlas_orientation")
    f1_by_cell = {name: [row["cells"][name]["token_f1"] for row in task_rows]
                  for name in cell_names}
    summary = {
        "mean_token_f1": {name: sum(values) / len(values) for name, values in f1_by_cell.items()},
        "exact_matches": {name: sum(int(row["cells"][name]["exact_match"])
                                     for row in task_rows) for name in cell_names},
        "answer_completions": {name: sum(bool(row["cells"][name]["answer_complete"])
                                          for row in task_rows) for name in cell_names},
        "orientation_effect_with_search_evidence": _paired_effect(
            f1_by_cell["search_no_map"], f1_by_cell["search_orientation"]),
        "orientation_effect_with_atlas_evidence": _paired_effect(
            f1_by_cell["atlas_no_map"], f1_by_cell["atlas_orientation"]),
        "atlas_evidence_effect_without_map": _paired_effect(
            f1_by_cell["search_no_map"], f1_by_cell["atlas_no_map"]),
        "atlas_evidence_effect_with_orientation": _paired_effect(
            f1_by_cell["search_orientation"], f1_by_cell["atlas_orientation"]),
        "orientation_by_evidence_interaction_mean": (
            sum((f1_by_cell["atlas_orientation"][i] - f1_by_cell["atlas_no_map"][i])
                - (f1_by_cell["search_orientation"][i] - f1_by_cell["search_no_map"][i])
                for i in range(len(task_rows))) / max(len(task_rows), 1)
        ),
        "historical_full_map_mean_token_f1": sum(
            row["cells"]["atlas_full_map_historical"]["token_f1"] for row in task_rows
        ) / len(task_rows),
        "full_map_vs_atlas_orientation_mean_delta": sum(
            row["cells"]["atlas_full_map_historical"]["token_f1"]
            - row["cells"]["atlas_orientation"]["token_f1"] for row in task_rows
        ) / len(task_rows),
        "new_writer_input_tokens": sum(
            row["cells"][name]["input_tokens"]
            for row in task_rows
            for name in ("search_orientation", "atlas_no_map", "atlas_orientation")
        ),
        "new_writer_output_tokens": sum(
            row["cells"][name]["output_tokens"]
            for row in task_rows
            for name in ("search_orientation", "atlas_no_map", "atlas_orientation")
        ),
    }
    result = {
        "schema": "lsr-joint-corpus-hotpot-writer-only-factorial-v1",
        "experiment_code_sha256": _sha256_file(Path(__file__)),
        "interpretation": (
            "Exploratory, non-confirmatory writer-only factorial on the same ten tasks already used "
            "in the fixed-search pilot. The four cells cross exact saved search-only versus "
            "Atlas-opened evidence with no map versus orientation-only map. Dense/BM25 search and "
            "planning are not run. The original full map+examples output is a reused historical "
            "anchor. Scoring is official Hotpot answer-string EM/token F1, not independent semantic grading."
        ),
        "inputs": {
            "pilot_result_sha256": pilot_hash,
            "answer_file_sha256": answer_hash,
            "answer_file_source": pilot["answer_labels"]["source"],
            "generation_id": atlas.metadata["generation_id"],
            "atlas_manifest_sha256": atlas_manifest_sha256,
            "source_snapshot_sha256": sources.snapshot_sha256,
            "data_identity": data_identity,
            "task_count": len(tasks),
        },
        "models": {
            "writer_model": pilot["models"]["writer_model"],
            "writer_snapshot": pilot["models"]["writer_snapshot"],
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "query_embedder": pilot["models"]["query_embedder"],
            "query_embedder_snapshot": pilot["models"]["query_embedder_snapshot"],
            "generation": {"thinking": True, "max_new_tokens": ANSWER_OUTPUT_CAP,
                           "sampling": False, "new_writer_generations": len(prompts)},
        },
        "design": {
            "search_evidence": "exact saved search-only read sequence",
            "atlas_evidence": "exact saved Atlas map-reference plus Atlas search read sequence",
            "map_factor": "absent versus orientation text and latent-area counts only; no map-reference passage text",
            "historical_anchor": "saved original Atlas prompt with full map text plus Atlas evidence, prompt hash verified",
            "dense_bm25_search_calls": 0,
            "atlas_orientation_routes_for_reconstruction": reconstruction["atlas_orientation_routes"],
            "map_reference_reads_for_reconstruction": reconstruction["atlas_map_reference_reads"],
            "budget_per_writer_cell": {"evidence_tokens_max": EVIDENCE_TOKEN_CAP,
                                        "model_input_plus_output_tokens_max": MODEL_TOKEN_CAP,
                                        "max_output_tokens": ANSWER_OUTPUT_CAP},
            "prompt_hash_reconstruction_verified": True,
            "map_context_reconstruction_verified": True,
        },
        "compute": {
            "device": device,
            "elapsed_seconds": time.perf_counter() - started,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated())
            if device.startswith("cuda") else 0,
        },
        "summary": summary,
        "tasks": task_rows,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".pending")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output_path)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer-file", type=Path, default=DEFAULT_ANSWERS)
    parser.add_argument("--pilot-result", type=Path, default=DEFAULT_PILOT_RESULT)
    parser.add_argument("--atlas-root", type=Path, default=DEFAULT_ATLAS_ROOT)
    parser.add_argument("--generation-id", default=DEFAULT_GENERATION_ID)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--embedder-path", type=Path, default=DEFAULT_EMBEDDER_PATH)
    parser.add_argument("--writer-path", type=Path, default=DEFAULT_WRITER_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    result = run_factorial(
        answer_file=args.answer_file, pilot_result=args.pilot_result,
        atlas_root=args.atlas_root, generation_id=args.generation_id,
        cache_dir=args.cache_dir, embedder_path=args.embedder_path,
        writer_path=args.writer_path, output_path=args.output, device=args.device,
    )
    print(json.dumps({"output": str(args.output), "summary": result["summary"],
                      "compute": result["compute"]}, indent=2))


if __name__ == "__main__":
    main()
