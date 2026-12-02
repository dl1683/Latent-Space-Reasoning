"""Direct generation from a composed native KV bank, without answer options.

This is an inference seam, not a trained latent reasoner. The optional feedback
and pause steps are experimental controls. The caller owns snapshot/revocation
custody for the entire call and must not publish a stale response.
"""
from __future__ import annotations

from typing import Any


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
) -> dict[str, Any]:
    """Use an already composed bank (or None), with no source lookup or options.

    `prompt` is the exact query suffix in cached arms; for an ordinary text
    comparator, pass its full prompt with bank=None. Match token boundaries
    separately. Feedback feeds the latest final hidden row as the next input
    embedding. Pause repeats the final prompt-token embedding at the same
    positions and compute budget. Neither writes into the shared world.
    `stop_at_newline` ends decoding on the first newline-bearing token and keeps
    only the text before the newline (short-answer mode).
    """
    import torch

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be nonempty")
    if not isinstance(max_new_tokens, int) or not 1 <= max_new_tokens <= 512:
        raise ValueError("max_new_tokens must be in [1, 512]")
    if not isinstance(latent_steps, int) or not 0 <= latent_steps <= 16:
        raise ValueError("latent_steps must be in [0, 16]")
    if update not in ("feedback", "pause"):
        raise ValueError("update must be feedback or pause")
    if not isinstance(decode_chunk, int) or decode_chunk < 1:
        raise ValueError("decode_chunk must be positive")
    mem_len = 0 if bank is None else int(bank[2])
    if mem_len < 0:
        raise ValueError("negative memory length")
    from atlas.kv_reader import active_kv_mask_len

    mask_len = active_kv_mask_len()
    if mask_len is not None and mask_len != mem_len:
        raise ValueError(f"active kv_mask covers {mask_len} memory slots, bank has {mem_len}")
    ids = reader.tokenizer(prompt, add_special_tokens=bank is None, return_tensors="pt")["input_ids"].to(reader.device)
    q_len = int(ids.shape[1])
    if q_len == 0:
        raise ValueError("empty prompt tokenization")

    with torch.inference_mode():
        cache = None if bank is None else reader._build_dynamic_cache(bank[0], bank[1])
        base_len = mem_len + q_len
        out = reader.model.model(
            input_ids=ids,
            attention_mask=torch.ones((1, base_len), dtype=torch.long, device=reader.device),
            position_ids=torch.arange(mem_len, base_len, device=reader.device).unsqueeze(0),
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
            emb = h if update == "feedback" else pause
            out = reader.model.model(
                inputs_embeds=emb,
                attention_mask=torch.ones((1, base_len + 1), dtype=torch.long, device=reader.device),
                position_ids=torch.tensor([[base_len]], dtype=torch.long, device=reader.device),
                past_key_values=out.past_key_values,
                use_cache=True,
            )
            base_len += 1
            if checkpoint_fn is not None:
                checkpoint_fn("native_latent_step")
        first = reader.model.lm_head(out.last_hidden_state[0, -1:]).argmax(dim=-1).view(1, 1)
        decode_args = (out.past_key_values, first, base_len, max_new_tokens, decode_chunk,
                       checkpoint_fn, "native_free_decode")
        if stop_at_newline:
            emitted = reader._greedy_decode(*decode_args, stop_after_ids=reader.newline_token_ids)
        else:
            emitted = reader._greedy_decode(*decode_args)
        text = reader.tokenizer.decode(emitted, skip_special_tokens=True)
    newline = stop_at_newline and "\n" in text
    text = text.split("\n", 1)[0].strip() if newline else text.strip()

    return {
        "text": text,
        "generated_tokens": len(emitted),
        "stop_reason": "newline" if newline else "token_limit" if len(emitted) == max_new_tokens else "stop_id",
        "memory_tokens": mem_len,
        "prompt_tokens": q_len,
        "latent_steps": latent_steps,
        "update": update if latent_steps else "none",
    }
