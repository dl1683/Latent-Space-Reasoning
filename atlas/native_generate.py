"""Direct generation from a composed native KV bank, without answer options.

This is an inference seam, not a trained latent reasoner. The optional feedback
and pause steps are experimental controls. The caller owns snapshot/revocation
custody for the entire call and must not publish a stale response.

With `gated=` (a `GatedLatentReader` wrapping `reader.model`), every forward pass
(prefill, latent steps, decode) runs through `gated.trunk_forward(memory=...)`, so the
gates, custody validation and K/V-binding checks are never bypassed.
"""
from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any


def _query_forward(reader, bank, ids, forward, *, pos_base, latent_steps, update, transition, checkpoint_fn=None,
                   _pointer_checks=None):
    """Private prefix fork shared by readout and generation. Caller validates limits and memory.

    Only pointer fitting supplies _pointer_checks. It must combine the device
    flags with the score check before accepting any loss or running backward.
    """
    import torch

    mem_len = 0 if bank is None else int(bank[2])
    q_len = int(ids.shape[1])
    cache = None if bank is None else reader._build_dynamic_cache(bank[0], bank[1])
    cache_len, pos_end = mem_len + q_len, pos_base + q_len
    out = forward(
        input_ids=ids,
        attention_mask=torch.ones((1, cache_len), dtype=torch.long, device=reader.device),
        position_ids=torch.arange(pos_base, pos_end, dtype=torch.long, device=reader.device).unsqueeze(0),
        cache_position=torch.arange(mem_len, cache_len, dtype=torch.long, device=reader.device),
        past_key_values=cache,
        use_cache=True,
    )
    if checkpoint_fn is not None:
        if str(reader.device).startswith("cuda"):
            torch.cuda.synchronize()
        checkpoint_fn("native_query_prefill")
    if latent_steps and update == "pause":
        pause = reader.model.get_input_embeddings()(ids[:, -1:])
    for _ in range(latent_steps):
        h = out.last_hidden_state[:, -1:, :]
        if update != "feedback":
            emb = pause
        elif transition is None:
            emb = h  # identity feedback: no added host sync
        else:
            # Expected metadata taken BEFORE T runs: an in-place reshape of h cannot defeat the check.
            exp_shape, exp_dtype, exp_device = tuple(h.shape), h.dtype, h.device
            emb = transition(h)
            if not isinstance(emb, torch.Tensor):
                raise TypeError(f"transition must return a torch.Tensor, got {type(emb).__name__}")
            if tuple(emb.shape) != exp_shape or emb.device != exp_device or emb.dtype != exp_dtype:
                raise ValueError(f"transition output {tuple(emb.shape)} {emb.dtype} on {emb.device} must match "
                                 f"h {exp_shape} {exp_dtype} on {exp_device}")
            valid = torch.isfinite(emb).all()
            if _pointer_checks is not None:
                # Never feed an invalid embedding to the donor while waiting
                # for the pointer objective's existing host synchronization.
                _pointer_checks.append(valid)
                emb = torch.where(valid, emb, 0.)
            elif not bool(valid.item()):
                raise ValueError("transition output must be finite")
        out = forward(
            inputs_embeds=emb,
            attention_mask=None,  # unpadded 1-token cached step: no all-ones mask (no host sync)
            position_ids=torch.tensor([[pos_end]], dtype=torch.long, device=reader.device),
            cache_position=torch.tensor([cache_len], dtype=torch.long, device=reader.device),
            past_key_values=out.past_key_values,
            use_cache=True,
        )
        cache_len += 1
        pos_end += 1
        if checkpoint_fn is not None:
            checkpoint_fn("native_latent_step")
    return out, cache_len, pos_end


def generate_from_bank(
    reader: Any,
    bank: tuple[Any, Any, int] | None,
    prompt: str,
    *,
    max_new_tokens: int = 32,
    latent_steps: int = 0,
    update: str = "feedback",
    decode_chunk: int = 4,
    checkpoint_fn: Any | None = None,
    stop_at_newline: bool = False,
    position_offset: int | None = None,
    gated: Any | None = None,
    memory: Any | None = None,
    transition: Callable[[Any], Any] | None = None,
    return_decision_ids: bool = False,
    _value_readout: tuple[Any, int] | None = None,
) -> dict[str, Any]:
    """Use an already composed bank (or None), with no source lookup or options.

    `prompt` is the exact query suffix in cached arms; for an ordinary text
    comparator, pass its full prompt with bank=None. Match token boundaries
    separately. Feedback feeds the latest final hidden row as the next input
    embedding. Pause repeats the final prompt-token embedding at the same
    positions and compute budget. Neither writes into the shared world.
    `stop_at_newline` ends decoding on the first newline-bearing token and keeps
    only the text before the newline (short-answer mode).
    `position_offset` sets the RoPE position of the first prompt token independently of the
    physical cache length (a compacted bank keeps its original positions); default mem_len.
    `gated` / `memory`: generate through a `GatedLatentReader` (which must wrap `reader.model`)
    under `memory` (a `LatentMemoryInput`, prepared once, a `PreparedMemoryCache`, or None);
    `memory` without `gated` is rejected.
    `transition`: optional learned latent transition T (feedback only): each latent step feeds T(h) instead
    of h, validated fail closed (tensor of h's exact shape, device and dtype, all finite; one host sync per
    step). None keeps the identity feedback with no added sync. `transition_mode` reports
    none / pause / identity / learned.

    Returned stats: `stop_id` (the token that ended decoding: an EOS/stop id, never emitted,
    or the newline-bearing token in `stop_at_newline` mode; None at the token limit),
    `stop_pos` (its 0-based index among the greedy decisions), `visible_tokens` (emitted
    tokens before the newline cut), `total_decisions_incl_eos` (greedy decisions consumed,
    the stop id included) and `forward_passes` (prefill + latent steps + decode forwards,
    including any computed past the stop inside the final decode chunk).
    For private parity checks only, return_decision_ids includes the consumed
    token IDs through the first stop, excluding any speculative excess work.
    A resident session can supply its pinned value index and candidate count
    to read pointers from the two feedback or pause positions before decoding.
    In offline G-off controls memory=None is allowed; the value index is still
    the same corpus-derived object. This is not a corpus-free baseline.
    """
    import torch

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be nonempty")
    if _value_readout is not None:
        index, count = _value_readout
        valid_update = ((update == "feedback" and transition is not None)
                        or (update == "pause" and transition is None))
        if (gated is None or latent_steps != 2 or not valid_update
                or type(count) is not int or count < 1):
            raise ValueError("pointer readout requires gated reader and two learned feedback or pause steps")
    if not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 512:
        raise ValueError("max_new_tokens must be in [1, 512]")
    if not isinstance(latent_steps, int) or not 0 <= latent_steps <= 16:
        raise ValueError("latent_steps must be in [0, 16]")
    if update not in ("feedback", "pause"):
        raise ValueError("update must be feedback or pause")
    if transition is not None:
        if not callable(transition):
            raise TypeError("transition must be callable")
        if update != "feedback":
            raise ValueError("transition applies to update='feedback' only")
    if not isinstance(decode_chunk, int) or decode_chunk < 1:
        raise ValueError("decode_chunk must be positive")
    mem_len = 0 if bank is None else int(bank[2])
    if mem_len < 0:
        raise ValueError("negative memory length")
    from atlas.kv_reader import active_kv_mask_len

    mask_len = active_kv_mask_len()
    if mask_len is not None and mask_len != mem_len:
        raise ValueError(f"active kv_mask covers {mask_len} memory slots, bank has {mem_len}")
    pos_base = mem_len if position_offset is None else int(position_offset)
    if pos_base < mem_len:
        raise ValueError("position_offset must be >= memory length")
    forward = reader.model.model
    if gated is None:
        if memory is not None:
            raise ValueError("memory requires gated=GatedLatentReader (refusing to ignore it)")
        grad_ctx: Any = torch.inference_mode()
    else:
        from atlas.gated_reader import GatedLatentReader, LatentMemoryInput

        if not isinstance(gated, GatedLatentReader):
            raise TypeError("gated must be a GatedLatentReader")
        if gated.base_model is not reader.model:
            raise ValueError("gated reader must wrap reader.model (the same donor weights)")
        # no_grad, not inference_mode: the gated reader memoizes memory K/V across calls, and those
        # must not be inference tensors.
        grad_ctx = torch.no_grad()
    ids = reader.tokenizer(prompt, add_special_tokens=bank is None, return_tensors="pt")["input_ids"].to(reader.device)
    q_len = int(ids.shape[1])
    if q_len == 0:
        raise ValueError("empty prompt tokenization")
    if hasattr(reader, "_check_seq_limit"):
        reader._check_seq_limit(pos_base + q_len + latent_steps + max_new_tokens)

    with grad_ctx:
        if gated is not None:
            if isinstance(memory, LatentMemoryInput):
                # Prepared under no_grad: an immutable snapshot, validated and projected once for every step.
                memory = gated.prepare_memory(memory)
            forward = functools.partial(gated.trunk_forward, memory=memory)
        out, cache_len, pos_end = _query_forward(
            reader, bank, ids, forward, pos_base=pos_base, latent_steps=latent_steps,
            update=update, transition=transition, checkpoint_fn=checkpoint_fn)
        if _value_readout is not None:
            from time import perf_counter

            start = perf_counter()
            pointers, scores = index.score(out.past_key_values, reader.n_layers, cache_len, count)
            readout_ms = (perf_counter() - start) * 1000
        first = reader.model.lm_head(out.last_hidden_state[0, -1:]).argmax(dim=-1).view(1, 1)
        decode_args = (out.past_key_values, first, pos_end, max_new_tokens, decode_chunk,
                       checkpoint_fn, "native_free_decode")
        # cache_len only differs from pos_end for offset (compacted) banks; omitted otherwise.
        decode_kw: dict[str, Any] = {} if cache_len == pos_end else {"cache_len": cache_len}
        if stop_at_newline:
            decode_kw["stop_after_ids"] = reader.newline_token_ids
        if gated is not None:
            decode_kw["forward"] = forward
        trace: dict[str, Any] = {}
        emitted = reader._greedy_decode(*decode_args, **decode_kw, trace=trace)
        text = reader.tokenizer.decode(emitted, skip_special_tokens=True)
    newline = stop_at_newline and "\n" in text
    text = text.split("\n", 1)[0].strip() if newline else text.strip()
    stop_kind = trace.get("stop_kind")  # "stop_id" | "stop_after" | None (token limit)
    decode_forwards = trace.get("decode_forwards")

    result = {
        "text": text,
        "generated_tokens": len(emitted),
        "stop_reason": "newline" if newline else "token_limit" if len(emitted) == max_new_tokens else "stop_id",
        "memory_tokens": mem_len,
        "prompt_tokens": q_len,
        "latent_steps": latent_steps,
        "update": update if latent_steps else "none",
        "transition_mode": ("none" if not latent_steps else
                            "pause" if update == "pause" else "learned" if transition is not None else "identity"),
        "stop_id": trace.get("stop_id"),
        "stop_pos": trace.get("stop_pos"),
        "visible_tokens": len(emitted) - (1 if stop_kind == "stop_after" else 0),
        "total_decisions_incl_eos": trace.get("decisions"),
        "forward_passes": None if decode_forwards is None else 1 + latent_steps + int(decode_forwards),
    }
    if _value_readout is not None:
        result.update(pointers=pointers, pointer_scores=scores, readout_ms=readout_ms,
                      indexed_spans=len(index.pointers))
    if return_decision_ids:
        decisions = tuple(emitted)
        if stop_kind == "stop_id":
            decisions += (trace["stop_id"],)
        if len(decisions) != trace.get("decisions"):
            raise RuntimeError("inconsistent greedy decision trace")
        result["decision_ids"] = decisions
    return result
