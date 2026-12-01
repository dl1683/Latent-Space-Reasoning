"""Qualify the upstream factored head on an actual pinned Relex world.

This answers issue #6 comment 7316467625. It never changes the serving head or
the semantic experiment. All endpoint/predicate competitors are compared.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from experiments.relex_factored_head.factored_pair import FactoredPairHead
from .relex import ResidentRelations, _score
from .relex_runtime import MODEL_PIN, load_model


def _timed(function, repeats=5):
    function()
    times = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - started)
    return result, {"observations_seconds": times, "median_seconds": statistics.median(times)}


def qualify(model, world, block=256):
    from gliner.calibration import calibrated_sigmoid
    arrays = world.arrays
    endpoint_mask = arrays["entity_mask"][0]
    original_ids = np.flatnonzero(endpoint_mask)
    endpoints = torch.from_numpy(arrays["endpoint_vectors"][0, original_ids].copy())
    prompts = torch.from_numpy(arrays["relation_states"][0].copy())
    pair_head = model.model.pair_rep_layer
    original_to_local = {int(index): i for i, index in enumerate(original_ids)}
    valid_native_indices = np.flatnonzero(arrays["pair_mask"][0])
    native_pairs = [tuple(original_to_local[int(value)] for value in arrays["pair_indices"][0, i])
                    for i in valid_native_indices]
    if len(set(native_pairs)) != len(native_pairs):
        raise ValueError("Duplicate native endpoint-index pairs")
    reference, _ = _score(model, arrays)
    reference = torch.from_numpy(reference[0, valid_native_indices].copy())
    expected = {(h, t) for h in range(len(endpoints)) for t in range(len(endpoints)) if h != t}
    if set(native_pairs) != expected:
        raise ValueError("This checkpoint's native pair roster is not its complete admitted endpoint cross-product")
    lookup = {pair: i for i, pair in enumerate(native_pairs)}

    def factored_with_construction():
        bank = FactoredPairHead(endpoints, prompts, pair_head)
        outputs = list(bank.blocks(block=block))
        if not outputs:
            return torch.empty_like(reference)
        indexes = torch.cat([pair for pair, _ in outputs])
        logits = torch.cat([value for _, value in outputs])
        order = torch.tensor([lookup[tuple(pair)] for pair in indexes.tolist()])
        result = torch.empty_like(reference)
        result[order] = logits
        return result

    native_inputs = torch.from_numpy(arrays["pair_inputs"].copy())
    prompt_batch = prompts.unsqueeze(0)

    def native_blocks():
        parts = []
        with torch.inference_mode():
            for begin in range(0, len(valid_native_indices), block):
                ids = valid_native_indices[begin:begin + block]
                projected = pair_head(native_inputs[:, ids, :])
                parts.append(torch.einsum("BND,BCD->BNC", projected, prompt_batch)[0])
        return torch.cat(parts) if parts else torch.empty_like(reference)

    with torch.inference_mode():
        factored, factored_cost = _timed(factored_with_construction)
        blocked, native_cost = _timed(native_blocks)
        started = time.perf_counter()
        resident_bank = FactoredPairHead(endpoints, prompts, pair_head)
        construction_seconds = time.perf_counter() - started
        def factored_reused():
            outputs = list(resident_bank.blocks(block=block))
            if not outputs:
                return torch.empty_like(reference)
            indexes = torch.cat([pair for pair, _ in outputs])
            logits = torch.cat([value for _, value in outputs])
            order = torch.tensor([lookup[tuple(pair)] for pair in indexes.tolist()])
            result = torch.empty_like(reference)
            result[order] = logits
            return result
        reused, reused_cost = _timed(factored_reused)
        if not torch.equal(reused, factored):
            raise ValueError("Reusing the fixed factor bank changed its logits")
        ref_prob = calibrated_sigmoid(reference, model.config, kind="relation")
        new_prob = calibrated_sigmoid(factored, model.config, kind="relation")
    difference = (reference - factored).abs()
    maximum = float(difference.max()) if difference.numel() else 0.0
    threshold_flips = int(((ref_prob >= 0.5) != (new_prob >= 0.5)).sum())
    n, d, c = len(endpoints), endpoints.shape[1], len(prompts)
    h = pair_head[0].out_features
    pairs = len(native_pairs)
    native_macs = pairs * (2*d*h + h*d + d*c)
    factored_macs = 2*n*d*h + h*d*c + pairs*h*c + d*c
    peer_source = Path(__file__).resolve().parents[1] / "relex_factored_head" / "factored_pair.py"
    return {
        "format": "actual-relex-factored-qualification-v1",
        "model_pin": MODEL_PIN, "world_pin": world.world_pin,
        "peer_commit": "0f536055c09ac4bc6bee4b533815241dbf15da87",
        "peer_source_sha256": hashlib.sha256(peer_source.read_bytes()).hexdigest(),
        "endpoint_count": n, "endpoint_width": d, "hidden_width": h,
        "predicate_count": c, "directed_pairs": pairs, "logits_compared": reference.numel(),
        "block_size": block, "full_native_pair_roster_preserved": True,
        "max_abs_logit_error": maximum,
        "native_block_max_abs_error": float((blocked-reference).abs().max()) if reference.numel() else 0.0,
        "mean_abs_logit_error": float(difference.mean()) if difference.numel() else 0.0,
        "native_calibrated_threshold_flips_at_0_5": threshold_flips,
        "native_min_distance_from_0_5": float((ref_prob-0.5).abs().min()) if reference.numel() else None,
        "required_max_abs_error": 1e-5,
        "numeric_gate_pass": maximum <= 1e-5 and threshold_flips == 0 and pairs > 0,
        "native_block_cost": native_cost, "factored_including_construction_cost": factored_cost,
        "factored_reused_cost": reused_cost,
        "factored_construction_seconds": construction_seconds,
        "factored_resident_tensor_bytes": sum(getattr(resident_bank, name).numel() * getattr(resident_bank, name).element_size()
                                             for name in ("head", "tail", "bias", "read", "offset")),
        "native_macs": native_macs, "factored_macs": factored_macs,
        "calculated_mac_ratio": native_macs/factored_macs if factored_macs else None,
        "measured_head_time_ratio": native_cost["median_seconds"]/factored_cost["median_seconds"],
        "measured_reused_head_time_ratio": native_cost["median_seconds"]/reused_cost["median_seconds"],
        "corpus_encoder_calls": 0, "source_reads": 0,
        "replay_counters": dict(world.counters),
        "serving_head_changed": False,
        "decision": ("Eligible only for a separately measured numerical optimization; semantic qualification remains independent."
                     if maximum <= 1e-5 and threshold_flips == 0 and pairs > 0 else
                     "Keep the ordinary native head. This measured factorization fails the unchanged numerical gate."),
        "scope": "Actual pinned checkpoint and this admitted world only; no universal fp32 error bound or end-to-end speedup.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--world", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve the original qualification receipt")
    model = load_model(args.model, threads=args.threads)
    world = ResidentRelations.load(model, args.world, expected_model_pin=MODEL_PIN)
    result = qualify(model, world)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("logits_compared", "max_abs_logit_error",
                                                 "numeric_gate_pass", "measured_head_time_ratio")}))


if __name__ == "__main__":
    main()
