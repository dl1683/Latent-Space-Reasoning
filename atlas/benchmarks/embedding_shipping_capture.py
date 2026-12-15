"""Reproduce the frozen shipping capture on an admitted Qwen3-VL-Embedding-8B.

Use the pinned NF4 double-quantized BF16 SDPA configuration in
embedding_2wiki. The caller supplies the loaded local eval model, tokenizer
with left padding, device, and a timing wrapper. The wrapper takes a
zero-argument callable and returns (result, seconds), synchronizing both
ends and applying workstation resource checks outside the timed section.
Do not persist or evaluate a failed capture. Save the returned dict with
numpy.savez for embedding_shipping_replay.replay.
"""
import numpy as np
import torch

from atlas.benchmarks.embedding_context_rows import capture_context_rows
from atlas.benchmarks.embedding_shipping import freeze, FROZEN


def capture(seed, model, tokenizer, timed, *, device):
    records, queries, digest = freeze(tokenizer, seed)
    if (digest != FROZEN[seed] or sum(map(len, records)) > 900 or model.training
            or tokenizer.padding_side != "left"):
        raise ValueError("expected frozen inputs, left padding and eval mode")

    @torch.inference_mode()
    def encode(batch):
        x = tokenizer.pad([{"input_ids": list(r)} for r in batch], padding=True,
                          return_tensors="pt").to(device)
        y = model(input_ids=x.input_ids, attention_mask=x.attention_mask, use_cache=False)
        rows = y.last_hidden_state[:, -1].float()
        if rows.shape != (len(batch), 4096) or not torch.isfinite(rows).all() or (rows.norm(dim=1) <= 0).any():
            raise ValueError("invalid independent endpoints")
        return torch.nn.functional.normalize(rows, dim=1).cpu()

    def batches(tokens):
        chunks = []
        elapsed = 0.
        for i in range(0, len(tokens), 8):
            rows, duration = timed(lambda: encode(tokens[i:i + 8]))
            chunks.append(rows)
            elapsed += duration
        return torch.cat(chunks), elapsed

    docs, dt = batches(records)
    independent = []
    for i in (0, -1):
        single, _ = timed(lambda: encode([records[i]]))
        independent.append(float(single[0] @ docs[i]))
        if not independent[-1] >= .995:
            raise ValueError("independent endpoint mismatch")

    calls = []

    def forward(**kw):
        hidden, elapsed = timed(lambda: model(**kw, use_cache=False).last_hidden_state)
        calls.append(elapsed)
        return hidden

    ctx = capture_context_rows(records, forward, max_tokens=900, device=device)
    parity = [float(ctx.forward[0] @ docs[0]), float(ctx.reverse[-1] @ docs[-1])]
    if not all(value >= .995 for value in parity):
        raise ValueError("causal endpoint mismatch")
    q, qt = batches(queries)
    return dict(docs=docs.numpy(), q=q.numpy(), forward=ctx.forward.numpy(),
                reverse=ctx.reverse.numpy(), merged=ctx.merged.numpy(), dt=dt,
                ct=np.asarray(calls), qt=qt, digest=digest, parity=np.asarray(parity),
                independent=np.asarray(independent))
