"""D2-v4 round 2 frame, execution and stage custody shared by all reader arms."""
from __future__ import annotations

from importlib import metadata, util
import os
from pathlib import Path
import sys

import numpy as np
import torch

import reader
import smoke

ROOT = smoke.HERE
OUT = smoke.DATA / "reader/round2"
PROTOCOL = ROOT / "ROUND2_PROTOCOL.md"
EPOCH = "aof (2026-11-30)"
RUNTIME_PACKAGES = ("numpy", "torch", "transformers", "tokenizers", "safetensors",
                    "scikit-learn", "psutil", "threadpoolctl")
MASKS = {"full_attention": None, "sliding_attention": None}
LAYER = 14
SEED = 371
SLOTS_AT_SMOKE = (314, 386, 1275)
MAX_ALLOC_BYTES = 5_400_000_000

reader.torch = torch
smoke.np = np


def runtime():
    return {"python": sys.version, **{name: metadata.version(name) for name in RUNTIME_PACKAGES}}


def runtime_files():
    transformers = Path(util.find_spec("transformers").origin).parent
    core = ("models/modernbert/modeling_modernbert.py", "models/modernbert/configuration_modernbert.py",
            "integrations/sdpa_attention.py", "masking_utils.py", "modeling_rope_utils.py",
            "modeling_layers.py", "modeling_utils.py")
    return (Path(sys.executable), *(transformers / path for path in core))


def model_files():
    return tuple(reader.LAYA / file for file in ("model.safetensors", "encoder/config.json",
                 "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"))


def data_files():
    files = [smoke.SMOKE]
    for name in smoke.PANELS:
        files.extend((smoke.D2 / f"{name}.json", smoke.D2_V3 / f"{name}.json",
                      smoke.D2_V3 / f"pointer-nomic-{name}.json", *smoke.vector_paths(name),
                      smoke.RUN / f"{name}.npz"))
    return tuple(files)


def local_files():
    return (Path(__file__), PROTOCOL, ROOT / "reader.py", ROOT / "smoke.py",
            smoke.BENCH / "lexical.py", smoke.BENCH / "schema.py", smoke.SPACE / "score.py",
            ROOT.parents[2] / "experiments/memory/verified_source_tool.py")


def freeze(path, files, *, parents=(), **fields):
    smoke.write_freeze(path, (*files, *parents), runtime=runtime(),
                       parents=[str(p.resolve()) for p in parents], **fields)


def verify(path, expected, visiting=None):
    visiting = set() if visiting is None else visiting
    path = Path(path).resolve()
    if path in visiting:
        raise ValueError(f"Cycle in freeze chain: {path}")
    frozen = smoke.verify_freeze(path, expected)
    if frozen["runtime"] != runtime():
        raise ValueError("Worker runtime differs from the freeze")
    visiting.add(path)
    pins = {(ROOT / name).resolve(): digest for name, digest in frozen["sha256"].items()}
    for parent in map(Path, frozen["parents"]):
        verify(parent, pins[parent], visiting)
    visiting.remove(path)
    return frozen


def attempt_result(stage, digest):
    return OUT / f"{stage}-{digest}.json"


def require_result(stage, manifest, expected):
    frozen = verify(manifest, expected)
    receipt = smoke.read_json(attempt_result(stage, expected))
    if frozen["stage"] != stage or not receipt["passed"] or receipt["freeze_sha256"] != expected:
        raise ValueError(f"Missing passing {stage} result bound to {expected}")
    return receipt


def announce(result):
    Path(os.environ["ASTRA_QUEUE_OUTCOME"]).write_text(f"ran {result}", encoding="utf-8")


def gpu_environment(label):
    from astra.tools.gpu_guard import gpu_guard

    reader.claim_ok()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(MAX_ALLOC_BYTES / torch.cuda.get_device_properties(0).total_memory)
    return gpu_guard(max_gb=6, name=label, host_gb=8, apply_torch=False)


def bind(centroids, witnesses=None):
    # A witness is part of its own option before any shared operation.
    if witnesses is None:
        return centroids
    if centroids.shape != witnesses.shape:
        raise ValueError("One witness is required per region")
    return torch.nn.functional.normalize(0.5 * centroids + 0.5 * witnesses, dim=-1)


def frame(tokenizer, encoder, question):
    ids = tokenizer(question, return_tensors="pt", add_special_tokens=True)["input_ids"][0]
    if not 0 < len(ids) <= reader.TASK_BUDGET:
        raise ValueError("Task outside frozen token budget")
    embedding = encoder.get_input_embeddings()
    ids = ids.to(embedding.weight.device)
    return embedding(ids), embedding(ids.new_tensor([tokenizer.sep_token_id]))


def encoder_read(encoder, prefix, carrier, suffix, *, correction=None, independent=False,
                 capture_at_l14=False):
    """Use one numeric slot per region, with disjoint task states for the control."""
    count, _ = carrier.shape
    length = len(prefix)
    if count == 0 or len(suffix) != 1 or (correction is not None and correction.shape != carrier.shape):
        raise ValueError("Invalid reader frame")
    if independent:
        mixed = torch.cat((prefix.expand(count, -1, -1), carrier[:, None],
                           suffix.expand(count, -1, -1)), dim=1)
        positions = torch.arange(mixed.shape[1], device=mixed.device)[None].expand(count, -1)
    else:
        mixed, positions = reader.option_frame(prefix, carrier[:, None], suffix)
    if mixed.shape[1] > encoder.config.max_position_embeddings:
        raise ValueError("Atlas exceeds encoder context capacity")

    def score_slot(states):
        return states[:, length] if independent else states[0, length:-1]

    captured = []
    handle = None
    if correction is not None or capture_at_l14:
        def inject(_module, _args, hidden):
            if capture_at_l14:
                captured.append(score_slot(hidden).float())
            if correction is not None:
                # Preserve the carrier's direct residual gradient at the scored slot.
                residual = correction.to(hidden.dtype)
                if independent:
                    return torch.cat((hidden[:, :length], hidden[:, length:length+1] + residual[:, None],
                                      hidden[:, -1:]), dim=1)
                return torch.cat((hidden[:, :length], hidden[:, length:-1] + residual[None],
                                  hidden[:, -1:]), dim=1)
        handle = encoder.layers[LAYER - 1].register_forward_hook(inject)
    try:
        states = encoder(inputs_embeds=mixed, attention_mask=MASKS, position_ids=positions).last_hidden_state
    finally:
        if handle is not None:
            handle.remove()
    return captured[0] if capture_at_l14 else score_slot(states).float()


def scoped_features(encoder, prefix, numeric, suffix, carrier, correction, *, independent, recompute=False):
    from torch.utils.checkpoint import checkpoint

    def feature_chunk(projected, residual):
        return encoder_read(encoder, prefix, projected, suffix, correction=residual, independent=independent)

    def run(projected, residual):
        if recompute:
            return checkpoint(feature_chunk, projected, residual, use_reentrant=False)
        return feature_chunk(projected, residual)

    if independent:
        pairs = zip(carrier.split(32), correction.split(32), strict=True)
        return torch.cat([run(c, r) for c, r in pairs])
    # Key by the FP32 numeric input, which uniquely determines both projections.
    order = reader.canonical_order(numeric)
    return run(carrier[order], correction[order])[order.argsort()]


def canary(encoder, prefix, suffix, score, centroids, witnesses, *, tolerance=1e-5):
    """Check actual per-layer masks/RoPE and paired causal behavior on the caller's path."""
    observed_masks, observed_positions = [], []
    hooks = [layer.attn.register_forward_pre_hook(
        lambda _m, _a, kw: observed_masks.append(kw["attention_mask"]), with_kwargs=True)
        for layer in encoder.layers]
    hooks.append(encoder.rotary_emb.register_forward_pre_hook(
        lambda _m, args: observed_positions.append(args[1].detach().clone())))
    try:
        joint = score(centroids, witnesses, False)
    finally:
        for hook in hooks:
            hook.remove()
    expect = torch.cat((torch.arange(len(prefix), device=centroids.device),
                        torch.full((len(centroids),), len(prefix), device=centroids.device),
                        torch.tensor([len(prefix) + 1], device=centroids.device)))[None]
    if (len(observed_masks) != len(encoder.layers) or not all(mask is None for mask in observed_masks)
            or not observed_positions or any(not torch.equal(p, expect) for p in observed_positions)
            or encoder.config._attn_implementation != "sdpa"):
        raise ValueError("Encoder attention/RoPE differs from production contract")

    changed = centroids.clone()
    changed[0].neg_()
    scope_delta = (score(changed, witnesses, False) - joint).abs()
    independent = score(centroids, witnesses, True)
    independent_delta = (score(changed, witnesses, True) - independent).abs()
    perm = torch.arange(len(joint), device=joint.device).roll(1)
    paired_error = (score(centroids[perm], None if witnesses is None else witnesses[perm], False)
                    - joint[perm]).abs().max().item()
    witness_delta = (None if witnesses is None else
        (score(centroids, witnesses[perm], False) - joint).abs().max().item())
    reader.verify_scores(joint, len(centroids))
    reader.verify_scores(independent, len(centroids))
    stats = dict(remote_max=float(scope_delta[1:].max()), independent_remote_max=float(independent_delta[1:].max()),
                 perm_max=paired_error, witness_derangement_max=witness_delta,
                 layers_observed=len(observed_masks), rope_calls=len(observed_positions))
    if (not np.isfinite(scope_delta.cpu().detach().numpy()).all()
            or stats["remote_max"] <= tolerance or stats["independent_remote_max"] != 0
            or paired_error > tolerance or (witness_delta is not None and witness_delta <= tolerance)):
        raise ValueError(f"Reader visibility or binding canary failed: {stats}")
    return stats

