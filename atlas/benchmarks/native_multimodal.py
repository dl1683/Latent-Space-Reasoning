"""Input preparation and guarded Qwen3-VL-Embedding-8B multimodal comparison.

For CPU preparation supply the pinned AutoProcessor, model config and ordered
(title or text, original image bytes or None) records. Prepare each complete
order once. Keep the returned tensors private and unchanged across masks.
Only capture_orders runs the donor. No loader or automatic runtime admission.
"""
import hashlib
import io
import json
from types import MethodType, SimpleNamespace

import torch

from atlas.benchmarks.native_facet_framing import frame


def prepare(processor, config, records, *, max_tokens):
    """Pad whole images to 256 square, retaining their aspect ratio and titles."""
    from PIL import Image, ImageOps
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    tokenizer = processor.tokenizer
    controls = {str(t) for t in tokenizer.added_tokens_decoder.values() if t.special}
    controls.update(("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"))
    ids, owners, pixels, grids, offsets = [], [], [], [], []
    for i, (body, raw) in enumerate(records):
        if not isinstance(body, str) or not body.strip() or any(t in body for t in controls):
            raise ValueError("expected plain nonempty content")
        user = body if raw is None else "<|vision_start|><|image_pad|><|vision_end|>" + body
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": "Represent the user's input."},
             {"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
        # The pinned processor appends an attended terminal token even with padding disabled.
        if raw is None:
            base, pos = frame(tokenizer, body)
            batch = processor(text=[prompt], return_tensors="pt", padding=False)
            tokens = batch.input_ids[0].tolist()
            if tokens != [*base, 151643] or not batch.attention_mask.all():
                raise ValueError("unexpected native text framing")
        else:
            with Image.open(io.BytesIO(raw)) as original:
                if getattr(original, "n_frames", 1) != 1:
                    raise ValueError("expected one static image")
                rgb = ImageOps.exif_transpose(original).convert("RGB")
                image = ImageOps.pad(rgb, (256, 256), method=Image.Resampling.BICUBIC, color="white")
            batch = processor(text=[prompt], images=[image], return_tensors="pt", padding=False,
                              return_mm_token_type_ids=True)
            tokens = batch.input_ids[0].tolist()
            slots = batch.input_ids == config.image_token_id
            pos = tuple(torch.where(slots[0])[0].tolist())
            unexpanded = tokenizer(prompt, add_special_tokens=False).input_ids
            index = unexpanded.index(config.image_token_id)
            expected = unexpanded[:index] + [config.image_token_id]*64 + unexpanded[index+1:] + [151643]
            if (tokens != expected or not batch.attention_mask.all()
                    or batch.image_grid_thw.tolist() != [[1, 16, 16]]
                    or batch.pixel_values.shape != (256, 1536)
                    or not torch.isfinite(batch.pixel_values).all()
                    or not torch.equal(batch.mm_token_type_ids, slots.long())
                    or len(pos) != 64 or pos[-1] - pos[0] != 63
                    or tokens[pos[0]-1] != config.vision_start_token_id
                    or tokens[pos[-1]+1] != config.vision_end_token_id):
                raise ValueError("image tokens, grid or pixel rows changed")
            pixels.append(batch.pixel_values)
            grids.append(batch.image_grid_thw)
        offsets.append(tuple(len(ids) + j for j in pos))
        ids.extend(tokens)
        owners.extend([i] * len(tokens))
        if len(ids) > max_tokens:
            raise ValueError("expanded bank exceeds token cap")
    if not pixels or len(pixels) == len(offsets):
        raise ValueError("expected both text and image records")
    input_ids = torch.tensor([ids], dtype=torch.long)
    grid = torch.cat(grids)
    types = (input_ids == config.image_token_id).long()
    # The installed helper uses only the config and vision position function.
    # Compute from unpadded IDs before constructing either intervention mask.
    helper = SimpleNamespace(config=config)
    helper.get_vision_position_ids = MethodType(Qwen3VLModel.get_vision_position_ids, helper)
    positions, _ = Qwen3VLModel.get_rope_index(helper, input_ids, types, grid)
    if positions.shape != (3, 1, len(ids)) or int(types.sum()) != 64 * len(pixels):
        raise ValueError("invalid multimodal positions")
    return dict(input_ids=input_ids, mm_token_type_ids=types, image_grid_thw=grid,
                pixel_values=torch.cat(pixels), position_ids=positions,
                owners=torch.tensor(owners), offsets=tuple(offsets))


def tensor_digest(tensor):
    """Local checksum over shape, dtype and ordered CPU bytes."""
    h = hashlib.sha256(str((tuple(tensor.shape), tensor.dtype)).encode())
    h.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()



def source_digest(records):
    """Bind original bytes even when decoding gives identical pixels."""
    keys = [hashlib.sha256(body.encode() + b"\0" + (raw or b"")).hexdigest()
            for body, raw in records]
    return hashlib.sha256(json.dumps(keys).encode()).hexdigest()


def input_digest(batch):
    """Bind an unpadded order including the exact content rows to retain."""
    fields = {k: tensor_digest(v) for k, v in batch.items() if k != "offsets"}
    fields["offsets"] = batch["offsets"]
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def _vision(model, batch, before, device):
    """One guarded native vision call per image, independent of record order."""
    features = []
    for pixels, grid in zip(batch["pixel_values"].split(256), batch["image_grid_thw"], strict=True):
        before()
        result = model.get_image_features(pixels.to(device), grid[None].to(device), return_dict=True)
        merged, = result.pooler_output
        rows = (merged, *result.deepstack_features)
        if len(rows) != 4 or any(x.shape != (64, 4096) or not x.is_floating_point()
                                 or not torch.isfinite(x).all() for x in rows):
            raise RuntimeError("invalid merged or DeepStack image rows")
        features.append(tuple(x.detach().cpu().clone() for x in rows))
    return features


def _decoder_inputs(model, batch, features):
    embedding = model.get_input_embeddings()
    device = embedding.weight.device
    ids = batch["input_ids"].to(device)
    text = embedding(ids)
    merged, *deep = (torch.cat(rows).to(text) for rows in zip(*features, strict=True))
    mask, _ = model.get_placeholder_mask(ids, inputs_embeds=text, image_features=merged)
    if (not torch.equal(mask[..., 0], batch["mm_token_type_ids"].to(device).bool())
            or len(deep) != 3 or any(v.shape != merged.shape for v in deep)):
        raise RuntimeError("visual placeholder alignment changed")
    return dict(inputs_embeds=text.masked_scatter(mask, merged), visual_pos_masks=mask[..., 0],
                deepstack_visual_embeds=deep, position_ids=batch["position_ids"].to(device))


def _decode(language, shared, batch, separate, tolerance):
    from atlas.benchmarks.native_facet_sdpa import _Audit

    owners = batch["owners"].to(shared["inputs_embeds"].device)
    n = owners.numel()
    mask = torch.ones(n, n, device=owners.device, dtype=torch.bool).tril_()
    if separate:
        mask &= owners[:, None] == owners[None, :]
    # Probe actual content after a record boundary in both modalities.
    starts = {}
    for pos in batch["offsets"][1:]:
        starts.setdefault(int(batch["mm_token_type_ids"][0, pos[0]]), pos[0])
    if set(starts) != {0, 1}:
        raise ValueError("expected text and image content after the first record")
    boundary = int(torch.where(batch["owners"] == 1)[0][0])
    mask = mask[None, None]
    audit = _Audit(mask, boundary, tolerance, content=starts[0], extra=(starts[1], n-1))
    # Keep originals inaccessible to in-place decoder changes in either arm.
    inputs = {k: [v.clone() for v in x] if isinstance(x, list) else x.clone() for k, x in shared.items()}
    with audit:
        result = language(**inputs, attention_mask=mask, use_cache=False, return_dict=True)
    hidden = result.last_hidden_state
    if (len(audit.errors) != 36 or getattr(result, "past_key_values", None) is not None
            or hidden.shape != (1, n, 4096) or not torch.isfinite(hidden).all()):
        raise RuntimeError("unexpected multimodal decoder output")
    ends = torch.bincount(batch["owners"]).cumsum(0) - 1
    pooled = hidden[0, ends].float().cpu()
    spans = tuple(hidden[0, list(pos)].float().cpu() for pos in batch["offsets"])
    if any((x.norm(dim=-1) == 0).any() for x in (*spans, pooled)):
        raise RuntimeError("zero multimodal output")
    return spans, pooled, max(audit.errors)


@torch.inference_mode()
def capture_orders(model, processor, records, expected, *, before, max_tokens, tolerance, boundary_limit):
    """Run only with a separately admitted 8B donor and a guarded before().

    Supply trusted (source_digest, forward, reverse) from preprocessing. Return content
    rows and terminal rows in original record order, both with TokenViews
    fields. The caller owns pacing, telemetry, source binding and release.
    """
    result, = _capture(model, processor, [(records, expected)], before=before,
                       max_tokens=max_tokens, tolerance=tolerance, boundary_limit=boundary_limit)
    return result


@torch.inference_mode()
def _capture(model, processor, variants, *, before, max_tokens, tolerance, boundary_limit):
    """Validate all title variants before the first call and share vision within this bank."""
    import math
    from atlas.benchmarks.native_facet_pilot import checked_language

    if (not 0 < max_tokens <= 4096 or not all(math.isfinite(x) and x >= 0
                                              for x in (tolerance, boundary_limit))):
        raise ValueError("invalid predeclared multimodal limits")
    language = checked_language(model, processor.tokenizer, before, boundary_limit)
    if model.visual.training or list(model.config.vision_config.deepstack_visual_indexes) != [8, 16, 24]:
        raise ValueError("unexpected visual model")
    prepared = [_orders(processor, model.config, records, expected, max_tokens)
                for records, expected in variants]
    forward = prepared[0][0]
    for other, _ in prepared[1:]:
        if any(not torch.equal(forward[key], other[key]) for key in ("pixel_values", "image_grid_thw")):
            raise ValueError("title variant changed visual inputs")
    features = _vision(model, forward, before, language.embed_tokens.weight.device)
    return tuple(_decode_orders(model, language, pair, features, before, tolerance, boundary_limit)
                 for pair in prepared)


def _orders(processor, config, records, expected, max_tokens):
    records = tuple(records)
    sources, forward_pin, reverse_pin = expected
    if source_digest(records) != sources:
        raise ValueError("original records changed before capture")
    batches = [prepare(processor, config, order, max_tokens=max_tokens)
               for order in (records, records[::-1])]
    if tuple(map(input_digest, batches)) != (forward_pin, reverse_pin):
        raise ValueError("multimodal bank changed before capture")
    forward, reverse = batches
    if not torch.equal(forward["pixel_values"].reshape(-1, 256, 1536).flip(0),
                       reverse["pixel_values"].reshape(-1, 256, 1536)):
        raise ValueError("record reversal changed patch order")
    return batches


def _decode_orders(model, language, batches, features, before, tolerance, boundary_limit):
    import math
    from atlas.benchmarks.native_facet_capture import TokenViews

    states, terminals, errors, drift = [], [], [], []
    for reverse_order, batch in enumerate(batches):
        for separate in (False, True):
            before()
            if not separate:
                shared = _decoder_inputs(model, batch, features[::-1] if reverse_order else features)
            rows, last, error = _decode(language, shared, batch, separate, tolerance)
            # Compare the entire first retained record, including the pooled terminal.
            first = torch.cat((rows[0], last[:1]))
            if not separate:
                reference = first
            else:
                scale = torch.maximum(reference.norm(dim=-1), first.norm(dim=-1))
                diff = float(((reference-first).norm(dim=-1)/scale).max())
                if not math.isfinite(diff) or diff > boundary_limit:
                    raise RuntimeError("multimodal first-record drift")
                drift.append(diff)
                del shared
            states.append(rows[::-1] if reverse_order else rows)
            terminals.append(last.flip(0) if reverse_order else last)
            errors.append(error)
    return TokenViews(*states), TokenViews(*terminals), tuple(errors), tuple(drift)
