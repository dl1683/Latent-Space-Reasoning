"""Paired bootstrap comparison for the fixed 2Wiki orientation pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = ("recall_at_5", "precision_at_5", "mrr_at_5", "exact_support_set")


def _metric_key(row: dict, metric: str) -> str:
    if metric == "recall_at_5":
        return "recall_at_k" if "recall_at_k" in row else "recall_at_5"
    if metric == "precision_at_5":
        return "precision_at_k" if "precision_at_k" in row else "precision_at_5"
    if metric == "mrr_at_5":
        return "reciprocal_rank"
    if metric == "exact_support_set":
        return "exact_set" if "exact_set" in row else "exact_support_set"
    raise KeyError(metric)


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _paired_difference(
    left: dict[str, dict],
    right: dict[str, dict],
    *,
    left_condition: str,
    right_condition: str,
    metric: str,
    bootstrap_samples: int,
    rng: np.random.Generator,
) -> dict:
    ids = sorted(set(left).intersection(right))
    if len(ids) != len(left) or len(ids) != len(right):
        raise ValueError(f"row-id mismatch for {left_condition} vs {right_condition}")
    left_values = np.asarray(
        [float(left[row_id][_metric_key(left[row_id], metric)]) for row_id in ids]
    )
    right_values = np.asarray(
        [float(right[row_id][_metric_key(right[row_id], metric)]) for row_id in ids]
    )
    differences = left_values - right_values
    boot = rng.integers(0, len(ids), size=(bootstrap_samples, len(ids)))
    samples = differences[boot].mean(axis=1)
    return {
        "left": left_condition,
        "right": right_condition,
        "metric": metric,
        "n": len(ids),
        "mean_delta": float(differences.mean()),
        "bootstrap_95_percentile_ci": [
            float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)),
        ],
        "left_mean": float(left_values.mean()),
        "right_mean": float(right_values.mean()),
    }


def _by_id(path: Path) -> dict[str, dict]:
    return {str(row["row_id"]): row for row in _read_jsonl(path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--joint-dir", type=Path, required=True)
    parser.add_argument("--independent-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    baseline = _by_id(args.baseline)
    joint = _by_id(args.joint_dir / "atlas_heldout.jsonl")
    independent = _by_id(args.independent_dir / "atlas_heldout.jsonl")
    joint_controls_raw = _read_jsonl(args.joint_dir / "atlas_controls.jsonl")
    independent_controls_raw = _read_jsonl(args.independent_dir / "atlas_controls.jsonl")
    joint_no_content = {
        str(row["row_id"]): row
        for row in joint_controls_raw
        if row["control"] == "no_corpus_content"
    }
    joint_shuffle = {
        str(row["row_id"]): row
        for row in joint_controls_raw
        if row["control"] == "shuffled_details"
    }
    independent_no_content = {
        str(row["row_id"]): row
        for row in independent_controls_raw
        if row["control"] == "no_corpus_content"
    }
    independent_shuffle = {
        str(row["row_id"]): row
        for row in independent_controls_raw
        if row["control"] == "shuffled_details"
    }
    if not joint_no_content or not independent_no_content:
        raise ValueError(
            "strict no_corpus_content rows are missing; rerun both arms with the current "
            "runner. Historical zeroed_memory rows retain learned slot-type embeddings and "
            "cannot stand in for this control."
        )
    conditions = {
        "full_text": baseline,
        "joint": joint,
        "independent": independent,
        "joint_no_corpus_content": joint_no_content,
        "joint_shuffled": joint_shuffle,
        "independent_no_corpus_content": independent_no_content,
        "independent_shuffled": independent_shuffle,
    }
    comparisons = [
        ("joint", "full_text"),
        ("independent", "full_text"),
        ("joint", "independent"),
        ("joint", "joint_no_corpus_content"),
        ("joint", "joint_shuffled"),
        ("independent", "independent_no_corpus_content"),
        ("independent", "independent_shuffled"),
    ]
    rng = np.random.default_rng(args.seed)
    results = []
    for left_name, right_name in comparisons:
        for metric in METRICS:
            results.append(
                _paired_difference(
                    conditions[left_name],
                    conditions[right_name],
                    left_condition=left_name,
                    right_condition=right_name,
                    metric=metric,
                    bootstrap_samples=args.bootstrap_samples,
                    rng=rng,
                )
            )
    report = {
        "seed": args.seed,
        "bootstrap_samples": args.bootstrap_samples,
        "heldout_n": len(baseline),
        "comparisons": results,
        "limitations": [
            "The evaluation is a 64-question single-seed pilot on one 2Wiki validation sample.",
            "Bootstrap intervals describe question-sample uncertainty, not training-seed uncertainty.",
            "The external full-text baseline and Atlas reader use the same base model, but different input interfaces.",
        ],
    }
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
