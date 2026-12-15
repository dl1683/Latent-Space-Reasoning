"""CPU input preparation for the Qwen3-VL-Embedding-8B multimodal comparison.

No model execution. Supply the pinned AutoProcessor, model config and ordered
(title or text, original image bytes or None) records. Prepare each complete
order once. Keep the returned tensors private and unchanged across masks.
Native visual feature injection and a decoder-only audit are still required.
"""
import hashlib
import io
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
