"""Reproducible, query-blind full-text orientation competence gate on 2Wiki."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from atlas.gpu_guard import GpuThermalGuard, resolve_nvidia_smi_index


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _chat_prompt(tokenizer: Any, question: str, source_texts: list[tuple[str, str]]) -> str:
    items = [
        "Find the source documents most likely to contain evidence needed to answer the question. Return at most five source numbers, ordered from most to least useful, as a single comma-separated line (example: 3, 7). Return no titles, bullets, table, labels, or explanation. Do not answer the question.",
        f"Question: {question}",
    ]
    for i, (title, text) in enumerate(source_texts):
        items.append(f"Source {i} | {title}\n{text}")
    messages = [
        {"role": "system", "content": "You are a precise corpus-orientation assistant."},
        {"role": "user", "content": "\n\n".join(items)},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _episode(row: dict[str, Any]) -> tuple[list[tuple[str, str]], set[str]]:
    context = row["context"]
    source_texts = []
    for title, sentences in zip(context["title"], context["sentences"]):
        text = str(title) + "\n" + "\n".join(str(sentence) for sentence in sentences)
        source_texts.append((str(title), text))
    support = set(str(title) for title in row["supporting_facts"]["title"])
    return source_texts, support


def _read_rows(path: Path, n: int, seed: int, max_prompt_tokens: int):
    table = pq.read_table(path)
    rows = table.to_pylist()
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    return rows, indices, max_prompt_tokens, n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen3-8B")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--num-threads", type=int, default=12)
    parser.add_argument("--cpu-cooldown-seconds", type=float, default=3.0)
    parser.add_argument("--min-free-ram-gib", type=float, default=12.0)
    parser.add_argument(
        "--load-in-4bit", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--max-prompt-tokens", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-temperature-c", type=int, default=74)
    parser.add_argument("--resume-temperature-c", type=int, default=63)
    parser.add_argument("--max-gpu-burst-seconds", type=float, default=120.0)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume from valid JSONL rows already written to --output",
    )
    args = parser.parse_args()

    model_path = str(args.model_path) if args.model_path else args.model_id
    psutil = None
    if args.device == "cpu":
        if (args.num_threads < 1 or args.cpu_cooldown_seconds < 0
                or args.min_free_ram_gib <= 0):
            parser.error("CPU threads/cooldown/free-RAM limits must be positive")
        torch.set_num_threads(args.num_threads)
        try:
            import psutil as psutil_module

            psutil = psutil_module
        except ImportError:
            pass
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
    model_kwargs = {
        "dtype": torch.bfloat16,
        "local_files_only": True,
        "device_map": {"": "cpu"} if args.device == "cpu" else "cuda:0",
    }
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    model.eval()
    model_revision = getattr(model.config, "_commit_hash", None) or "local"
    dataset_sha256 = _sha256_file(args.data)
    rows, indices, _, _ = _read_rows(args.data, args.n, args.seed, args.max_prompt_tokens)

    selected = []
    skipped_long = 0
    for index in indices:
        row = rows[index]
        sources, support = _episode(row)
        if len(sources) == 0 or not support or not support.issubset({title for title, _ in sources}):
            continue
        prompt = _chat_prompt(tokenizer, row["question"], sources)
        input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        if input_ids.shape[1] > args.max_prompt_tokens:
            skipped_long += 1
            continue
        selected.append((row, sources, support, input_ids))
        if len(selected) >= args.n:
            break

    if not selected:
        raise RuntimeError("no evaluation rows fit the prompt limit")

    completed: set[int] = set()
    prior_rows: list[dict[str, Any]] = []
    if args.resume and args.output.exists():
        with args.output.open("r", encoding="utf-8") as existing:
            for line_number, line in enumerate(existing, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"cannot resume: malformed JSONL at {args.output}:{line_number}"
                    ) from exc
                expected = {
                    "model_id": args.model_id,
                    "model_revision": model_revision,
                    "load_in_4bit": args.load_in_4bit,
                    "dataset_sha256": dataset_sha256,
                    "max_new_tokens": args.max_new_tokens,
                    "device": args.device,
                }
                if any(item.get(key) != value for key, value in expected.items()):
                    raise ValueError(
                        f"cannot resume: run metadata mismatch at {args.output}:{line_number}"
                    )
                ordinal = item.get("ordinal")
                if not isinstance(ordinal, int) or not 0 <= ordinal < len(selected):
                    raise ValueError(
                        f"cannot resume: invalid row ordinal at {args.output}:{line_number}"
                    )
                if ordinal in completed or str(item.get("row_id")) != str(
                    selected[ordinal][0].get("id", selected[ordinal][0].get("_id", ""))
                ):
                    raise ValueError(
                        f"cannot resume: duplicate or mismatched row at {args.output}:{line_number}"
                    )
                completed.add(ordinal)
                prior_rows.append(item)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    totals = {
        "support": 0,
        "recall_at_k": 0.0,
        "precision_at_k": 0.0,
        "reciprocal_rank": 0.0,
        "exact_set": 0,
    }
    gpu_bursts = []
    cpu_inference_seconds = []
    for item in prior_rows:
        totals["support"] += len(item["gold_titles"])
        totals["recall_at_k"] += float(item["recall_at_k"])
        totals["precision_at_k"] += float(item["precision_at_k"])
        totals["reciprocal_rank"] += float(item["reciprocal_rank"])
        totals["exact_set"] += int(bool(item["exact_set"]))
        cpu_metrics = item.get("cpu") or {}
        if cpu_metrics.get("inference_seconds") is not None:
            cpu_inference_seconds.append(float(cpu_metrics["inference_seconds"]))
        if item.get("gpu_guard") is not None:
            gpu_bursts.append(item["gpu_guard"])
    output_mode = "a" if args.resume and args.output.exists() else "w"
    with args.output.open(output_mode, encoding="utf-8") as output:
        for ordinal, (row, sources, support, input_ids) in enumerate(selected):
            if ordinal in completed:
                continue
            device = model.get_input_embeddings().weight.device
            input_ids = input_ids.to(device)
            inference_started = time.perf_counter()
            if args.device == "cuda":
                with GpuThermalGuard(
                    gpu_index=resolve_nvidia_smi_index(0),
                    max_temp_c=float(args.max_temperature_c),
                    soft_temp_c=67.0,
                    resume_temp_c=float(args.resume_temperature_c),
                    max_burst_seconds=args.max_gpu_burst_seconds,
                    require_ac=True,
                ) as gpu_guard:
                    with torch.inference_mode():
                        generated = model.generate(
                            input_ids=input_ids,
                            attention_mask=torch.ones_like(input_ids),
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False,
                            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                        )
                    torch.cuda.synchronize(device)
                    gpu_guard.pace(
                        soft_temp_c=67.0, sleep_s=2.0, max_wait_s=120.0
                    )
                    gpu_metrics = gpu_guard.burst_summary()
                    gpu_bursts.append(gpu_metrics)
                cpu_metrics = None
            else:
                if psutil is not None and (
                    psutil.virtual_memory().available < args.min_free_ram_gib * 2**30
                ):
                    raise RuntimeError(
                        f"free RAM fell below the {args.min_free_ram_gib:.1f} GiB CPU-run floor"
                    )
                with torch.inference_mode():
                    generated = model.generate(
                        input_ids=input_ids,
                        attention_mask=torch.ones_like(input_ids),
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                inference_seconds = time.perf_counter() - inference_started
                cpu_inference_seconds.append(inference_seconds)
                cpu_metrics = {
                    "threads": args.num_threads,
                    "inference_seconds": round(inference_seconds, 3),
                    "rss_gib": (
                        round(psutil.Process().memory_info().rss / 2**30, 3)
                        if psutil is not None
                        else None
                    ),
                    "free_ram_gib": (
                        round(psutil.virtual_memory().available / 2**30, 3)
                        if psutil is not None
                        else None
                    ),
                }
                gpu_metrics = None
            continuation = generated[0, input_ids.shape[1] :]
            answer = tokenizer.decode(continuation, skip_special_tokens=True).strip()
            ids = []
            for token in re.findall(r"\d+", answer):
                index = int(token)
                if 0 <= index < len(sources) and index not in ids:
                    ids.append(index)
            predicted_titles = [sources[index][0] for index in ids]
            hit_positions = [
                i + 1
                for i, title in enumerate(predicted_titles[: args.top_k])
                if title in support
            ]
            top_titles = predicted_titles[: args.top_k]
            hit_count = len(set(top_titles).intersection(support))
            recall_at_k = hit_count / len(support)
            precision_at_k = hit_count / max(1, args.top_k)
            reciprocal_rank = 1.0 / min(hit_positions) if hit_positions else 0.0
            exact = set(predicted_titles[: len(support)]) == support
            totals["support"] += len(support)
            totals["recall_at_k"] += recall_at_k
            totals["precision_at_k"] += precision_at_k
            totals["reciprocal_rank"] += reciprocal_rank
            totals["exact_set"] += int(exact)
            output.write(
                json.dumps(
                    {
                        "ordinal": ordinal,
                        "model_id": args.model_id,
                        "model_revision": model_revision,
                        "load_in_4bit": args.load_in_4bit,
                        "dataset_sha256": dataset_sha256,
                        "max_new_tokens": args.max_new_tokens,
                        "device": args.device,
                        "cpu": cpu_metrics,
                        "gpu_guard": gpu_metrics,
                        "row_id": row["id"],
                        "question": row["question"],
                        "gold_titles": sorted(support),
                        "predicted_indices": ids,
                        "predicted_titles": predicted_titles,
                        "raw_output": answer,
                        "prompt_tokens": int(input_ids.shape[1]),
                        "recall_at_k": recall_at_k,
                        "precision_at_k": precision_at_k,
                        "reciprocal_rank": reciprocal_rank,
                        "exact_set": exact,
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
            output.flush()
            if (ordinal + 1) % 8 == 0 or ordinal + 1 == len(selected):
                print(f"completed={ordinal + 1}/{len(selected)}", flush=True)
            if args.device == "cpu" and args.cpu_cooldown_seconds:
                time.sleep(args.cpu_cooldown_seconds)

    count = len(selected)
    print(
        json.dumps(
            {
                "model_id": args.model_id,
                "model_revision": model_revision,
                "load_in_4bit": args.load_in_4bit,
                "dataset_sha256": dataset_sha256,
                "max_new_tokens": args.max_new_tokens,
                "device": args.device,
                "num_threads": args.num_threads if args.device == "cpu" else None,
                "min_free_ram_gib": (
                    args.min_free_ram_gib if args.device == "cpu" else None
                ),
                "mean_cpu_inference_seconds": (
                    sum(cpu_inference_seconds) / len(cpu_inference_seconds)
                    if cpu_inference_seconds
                    else None
                ),
                "gpu_bursts": gpu_bursts,
                "model_path": model_path,
                "rows": count,
                "seed": args.seed,
                "skipped_long_before_selection": skipped_long,
                "top_k": args.top_k,
                "mean_recall_at_k": totals["recall_at_k"] / count,
                "mean_precision_at_k": totals["precision_at_k"] / count,
                "mean_reciprocal_rank": totals["reciprocal_rank"] / count,
                "exact_support_set_rate": totals["exact_set"] / count,
                "mean_gold_support_count": totals["support"] / count,
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
