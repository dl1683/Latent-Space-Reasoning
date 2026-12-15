"""Public integration input for the native corpus writer. No optimizer or quality scoring.

The runtime owner supplies an already admitted reader, active additive gates,
world parameters and agreed numerical tolerances. Nothing here launches a model.
"""
import hashlib
import json
from pathlib import Path
import subprocess

import torch

from atlas.benchmarks.native_answer_loss import (
    NativeWorldParameters, answer_loss, check_answer_parity, check_reader_parity,
    prepare_world_batch, write_world,
)
from atlas.gated_reader import GatedLatentReader
from atlas.kv_reader import (CHAT_QUERY_TAIL, CHAT_SINK_PREFIX, NativeKvReader, active_kv_mask_len,
                             serialize_exact_prefix_units)
from atlas.native_generate import generate_from_bank


@torch.no_grad()
def generate_reader_baselines(reader: NativeKvReader, documents: list[str], prompts: dict[str, str], *,
                              version: str, max_total_tokens: int, max_new_tokens: int,
                              transition: torch.nn.Module | None = None, checkpoint_fn=None) -> dict:
    """Compare query only, raw replay and one reused exact corpus on late questions.

    Pass no transition for the frozen donor, or the same qualified reader-only
    transition for two steps in all three arms. No learned slots, answer labels
    or newline shortcuts. Caller owns authorization, input sanitization and
    cost accounting. Report raw and cached answers separately even on ties.
    """
    if reader.model.training or (transition is not None and transition.training):
        raise ValueError("generation requires eval mode")
    if active_kv_mask_len() is not None or not documents or not prompts:
        raise ValueError("expected unmasked documents and late questions")
    if not all(isinstance(s, str) and s.strip() for s in (version, *prompts, *prompts.values())):
        raise ValueError("expected nonempty version, case IDs and suffixes")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 512:
        raise ValueError("invalid generation budget")
    steps = 0 if transition is None else 2
    prefix = reader.strict_exact_prefix_ids(documents, max_total_tokens=max_total_tokens)
    base = reader.sink_prefix + serialize_exact_prefix_units(documents)

    def ids(text, special):
        return reader.tokenizer(text, add_special_tokens=special, truncation=False,
                                return_tensors="pt")["input_ids"]

    sink = ids(reader.sink_prefix, True)
    for suffix in prompts.values():
        query = ids(suffix, False)
        if (not query.numel() or not torch.equal(torch.cat((prefix, query), 1), ids(base + suffix, True))
                or not torch.equal(torch.cat((sink, query), 1), ids(reader.sink_prefix + suffix, True))):
            raise ValueError("baseline token boundary mismatch")
        reader._check_seq_limit(prefix.shape[1] + query.shape[1] + steps + max_new_tokens, max_total_tokens)

    bank = reader._prefill_cpu_ids(prefix)
    rows = {"query_only": [], "raw": [], "cached": []}
    differences = {}
    for case, suffix in prompts.items():
        for arm, cache, prompt in (("query_only", None, reader.sink_prefix + suffix),
                                   ("raw", None, base + suffix), ("cached", bank, suffix)):
            result = generate_from_bank(reader, cache, prompt, max_new_tokens=max_new_tokens,
                                        latent_steps=steps, transition=transition,
                                        return_decision_ids=True, checkpoint_fn=checkpoint_fn)
            sequence = result.pop("decision_ids")
            if arm == "raw":
                replay = sequence
            elif arm == "cached" and sequence != replay:
                differences[case] = next((i for i, (a, b) in enumerate(zip(replay, sequence)) if a != b),
                                         min(len(replay), len(sequence)))
            rows[arm].append(dict(result, case=case, version=version, status="generated"))
    return {**rows, "first_different_decision": differences}


def public_inputs(tokenizer):
    """Read two fixed public excerpts from Git, independent of local edits."""
    root = Path(__file__).resolve().parents[2]

    def excerpt(path, heading):
        data = subprocess.check_output(["git", "show", "d9b8e95fafabf02e51c313508f716a7c3ce79394:" + path],
                                       cwd=root)
        return data.decode("utf-8").split(heading)[0].rstrip()

    docs = [excerpt("GOAL.md", "## Immediate Focus"), excerpt("README.md", "## Current evidence")]
    pairs = [
        ("Question: Which call returns the pointers needed to verify a citation?\n" + CHAT_QUERY_TAIL,
         "orient()"),
        ("Question: Which command reconciles the corpus after a withdrawal?\n" + CHAT_QUERY_TAIL,
         "maintain --sync"),
    ]
    data = json.dumps([docs, pairs], ensure_ascii=False, separators=(",", ":")).encode()
    digest = hashlib.sha256(data).hexdigest()
    if digest != "48b54197040f5417fce556f8e074a4dd14c3491e3d5d15444c993eac5a2ee250":
        raise ValueError("public integration inputs changed")
    body = serialize_exact_prefix_units(docs)
    for suffix, _ in pairs:
        messages = [{"role": "user", "content": body + suffix.removesuffix(CHAT_QUERY_TAIL)}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        if prompt != CHAT_SINK_PREFIX + body + suffix:
            raise ValueError("reader chat template does not match the public integration prompts")
    return docs, pairs, digest


def check_public_world(reader: NativeKvReader, gated: GatedLatentReader, p: NativeWorldParameters, *,
                       logits_tol: tuple[float, float], grad_tol: tuple[float, float]) -> dict:
    """Check a single public corpus with two later questions and no parameter updates.

    Run in eval mode with autograd enabled. Use private parameters, never a
    published snapshot. Caller owns device admission and records run identity.
    """
    if reader.sink_prefix != CHAT_SINK_PREFIX or gated.base_model is not reader.model:
        raise ValueError("expected one shared donor with the chat prefix")
    if (gated.training or reader.model.training or p.training or not torch.is_grad_enabled()
            or torch.is_inference_mode_enabled()):
        raise ValueError("use eval mode with gradients enabled")
    if gated.attachment_mode != "additive" or gated.gates_all_zero():
        raise ValueError("active additive gates required to check writer gradients")
    docs, pairs, digest = public_inputs(reader.tokenizer)
    opts = dict(eos_id=reader.tokenizer.eos_token_id, max_total_tokens=512)
    prefix = reader.strict_exact_prefix_ids(docs, max_total_tokens=512)
    reader._check_seq_limit(prefix.shape[1] + p.seeds.shape[1], 512)
    raw = prepare_world_batch(reader, docs, pairs, raw=True, **opts)
    cached = prepare_world_batch(reader, docs, pairs, **opts)
    tolerances = dict(logits_tol=logits_tol, grad_tol=grad_tol)
    baseline = check_reader_parity(reader, gated, raw, cached, p.transition, **tolerances)
    slots = write_world(reader, gated, cached.bank, p.seeds, p.project)
    # Follow a real answer back to the writer before releasing its graph.
    query, target = cached.cases[0]
    loss = answer_loss(reader, gated, cached.bank, slots, query, target, p.transition).loss
    grads = torch.autograd.grad(loss, (p.seeds, p.project.weight))
    peaks = [float(g.abs().max()) for g in grads]
    if not torch.isfinite(loss) or not all(torch.isfinite(g).all() and peak > 0
                                           for g, peak in zip(grads, peaks)):
        raise FloatingPointError("nonfinite loss or missing finite nonzero writer signal")
    slots = slots.detach()
    del grads, loss
    active = check_answer_parity(reader, gated, cached, slots, p.transition, **tolerances)
    return {"input_sha256": digest, "prefix_tokens": cached.bank[2], "slot_shape": list(slots.shape),
            "seed_grad_max": peaks[0], "projection_grad_max": peaks[1],
            "raw_cached": baseline, "serial_chunked": active}
