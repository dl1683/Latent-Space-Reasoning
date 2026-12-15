"""Teacher forcing for the exact-prefix, two-update additive reader in issue #6."""
from typing import Callable, NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F

from atlas.gated_reader import GatedLatentReader, LatentMemoryInput
from atlas.kv_reader import NativeKvReader, active_kv_mask_len


class AnswerPass(NamedTuple):
    loss: Tensor
    logits: Tensor
    updates: tuple[Tensor, Tensor]


def answer_loss(reader: NativeKvReader, gated: GatedLatentReader,
                bank: tuple[Tensor, Tensor, int] | None, slots: Tensor | None,
                query: Tensor, targets: Tensor, transition: Callable[[Tensor], Tensor] | None,
                *, pause: bool = False, serial: bool = False) -> AnswerPass:
    """Score one unpadded answer, including its single final stop token.

    Supply boundary-aligned [1, length] IDs and an exact contiguous frozen donor
    bank (None for a raw prompt). The caller owns tokenization, source validity
    and selection of the training EOS. Pass private differentiable G slots, or
    None for G-off. For the matched pause control pass pause=True, transition=None.
    Each call forks its own prefix. No optimizer step or shared write occurs.
    """
    if not torch.is_grad_enabled() or torch.is_inference_mode_enabled():
        raise RuntimeError("answer training requires gradients")
    if gated.base_model is not reader.model or gated.attachment_mode != "additive":
        raise ValueError("expected the same donor with additive memory")
    if active_kv_mask_len() is not None:
        raise ValueError("masked banks are not exact contiguous prefixes")
    if (pause and transition is not None) or (not pause and not callable(transition)):
        raise ValueError("supply a transition for feedback only")
    for ids in (query, targets):
        if ids.dtype != torch.long or ids.ndim != 2 or ids.shape[0] != 1 or not ids.numel():
            raise ValueError("expected nonempty long IDs with batch size one")
    labels = targets[0].tolist()
    if min(labels) < 0 or max(labels) >= reader.model.get_input_embeddings().num_embeddings:
        raise ValueError("targets contain an invalid token ID")
    if labels[-1] not in reader.stop_ids or any(t in reader.stop_ids for t in labels[:-1]):
        raise ValueError("targets require exactly one stop ID at the end")
    if bank is not None:
        k, v, length = bank
        if (k.shape != v.shape or k.ndim != 4 or k.shape[0] != reader.n_layers
                or k.shape[-2] != length or length <= 0 or k.requires_grad or v.requires_grad):
            raise ValueError("expected a frozen exact prefix matching its declared length")
    else:
        length = 0
    if hasattr(reader, "_check_seq_limit"):
        reader._check_seq_limit(length + query.shape[1] + 2 + targets.shape[1])
    memory = None if slots is None else gated.prepare_memory(LatentMemoryInput(global_slots=slots))
    past = None if bank is None else reader._build_dynamic_cache(k, v)
    embed = reader.model.get_input_embeddings()

    def step(rows):
        nonlocal past, length
        positions = torch.arange(length, length + rows.shape[1], device=rows.device)
        out = gated.trunk_forward(inputs_embeds=rows, memory=memory, use_cache=True,
                                  position_ids=positions[None], cache_position=positions,
                                  past_key_values=past)
        past = out.past_key_values
        length += rows.shape[1]
        if past.get_seq_length() != length:
            raise RuntimeError("unexpected private cache length")
        return out.last_hidden_state

    suffix = embed(query)

    def update(hidden):
        if pause:
            return suffix[:, -1:]
        expected = hidden.shape, hidden.dtype, hidden.device
        row = transition(hidden)
        if not isinstance(row, Tensor) or (row.shape, row.dtype, row.device) != expected:
            raise ValueError("transition must preserve hidden shape, dtype and device")
        if not torch.isfinite(row).all():
            raise ValueError("nonfinite transition output")
        return row

    first = update(step(suffix)[:, -1:])
    second = update(step(first))
    # The second update predicts target zero. Never feed the terminal EOS back in.
    rows = torch.cat((second, embed(targets[:, :-1])), dim=1)
    hidden = torch.cat([step(row) for row in rows.split(1, dim=1)], dim=1) if serial else step(rows)
    logits = reader.model.lm_head(hidden).float()
    return AnswerPass(F.cross_entropy(logits[0], targets[0]), logits, (first, second))
