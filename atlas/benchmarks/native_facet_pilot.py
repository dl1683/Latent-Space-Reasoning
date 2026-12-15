"""Pinned public TRAIN pilot. No loader, automatic admission or sealed data."""
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from atlas.benchmarks.native_facet_framing import frame
from atlas.benchmarks.native_facet_panel import PINS, QUERY, UNLINKED
from atlas.engine import Atlas


REVISION = "2c4565515e0f265c6511776e7193b22c0968ddc7"


def preflight(data, questions, tokenizer, pin):
    """Count exact inputs before reserving a donor. Never pass labels."""
    if (pin not in (*PINS, *UNLINKED) or len(data) != 20 or len(questions) != 2
            or sha256(repr((data, *questions)).encode()).hexdigest() != pin):
        raise ValueError("expected pinned public corpus and question pair")
    with TemporaryDirectory() as directory:
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=Path(directory))
        snapshot = atlas.snapshot
        pointers = [snapshot.pointers[int(i)] for i in snapshot.active_ids]
        frames = [frame(tokenizer, data[p.source_id][p.byte_start:p.byte_end].decode())
                  for p in pointers]
    tokens = sum(len(ids) for ids, _ in frames)
    query_tokens = [len(frame(tokenizer, q, system=QUERY)[0]) for q in questions]
    if tokens > 2900 or max(query_tokens) > 128:
        raise ValueError("input exceeds pinned token limits")
    content = sum(len(pos) for _, pos in frames)
    return dict(tokens=tokens, query_tokens=query_tokens, spans=len(frames),
                forwards=len(frames)+6, joint_bytes=2*content*4096*4)


def checked_language(model, tokenizer, before, boundary_limit):
    """Validate the admitted pinned text donor before any pilot forwards."""
    import torch

    language = model.language_model
    config = language.config
    snapshot = Path(model.config.name_or_path)
    if (not callable(before) or boundary_limit is None or model.training or language.training
            or snapshot.name != REVISION or snapshot != Path(tokenizer.name_or_path)
            or snapshot.parent.parent.name != "models--Qwen--Qwen3-VL-Embedding-8B"
            or (config.num_attention_heads, config.num_key_value_heads, config.head_dim,
                config.num_hidden_layers) != (32, 8, 128, 36)
            or config.model_type != "qwen3_vl_text" or config.hidden_size != 4096
            or config._attn_implementation != "sdpa" or len(language.layers) != 36
            or language.embed_tokens.weight.dtype != torch.bfloat16):
        raise ValueError("expected guarded pinned 8B eval donor and tokenizer")
    for layer in language.layers:
        for projection in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj,
                           layer.self_attn.o_proj, layer.mlp.up_proj, layer.mlp.gate_proj,
                           layer.mlp.down_proj):
            state = getattr(projection.weight, "quant_state", None)
            if (projection.training or getattr(state, "quant_type", None) != "nf4"
                    or not state.nested or projection.compute_dtype != torch.bfloat16):
                raise ValueError("expected double-quantized NF4 with BF16 compute")
    return language


def run_bank(data, questions, tokenizer, pin, model, *, before, boundary_limit):
    """One independently admitted NF4 bank. Caller owns lease and teardown.

    Return private traces for paired_report after the entire run. Wall
    time includes the guard and verified reads, excluding model load.
    """
    import torch
    from atlas.benchmarks.native_facet_reads import evaluate
    from atlas.benchmarks.native_facet_sdpa import checked_capture, checked_independent

    language = checked_language(model, tokenizer, before, boundary_limit)
    stats = preflight(data, questions, tokenizer, pin)
    start = perf_counter()
    calls = 0

    def guard():
        nonlocal calls
        if calls >= stats["forwards"]:
            raise RuntimeError("unexpected extra forward")
        before()
        calls += 1

    independent = partial(checked_independent, language, before=guard)
    capture = partial(checked_capture, language, before=guard, max_tokens=2900,
                      tolerance=.05, storage_dtype=torch.float32)
    results, errors, audit = evaluate(
        data, questions, tokenizer, independent, capture, framed=True,
        include_factorial=True, include_suffix=True, boundary_limit=boundary_limit)
    if calls != stats["forwards"] or len(audit["active"]) != stats["spans"]:
        raise RuntimeError("capture count mismatch")
    stats.update(seconds=perf_counter()-start, drift=audit["drift"], sdpa=errors)
    return results, audit, stats
