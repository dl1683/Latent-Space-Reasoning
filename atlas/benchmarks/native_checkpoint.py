"""Private recurrent writer checkpoints for authorized public development corpora.

The harness owns storage, authorization, retention and a separately trusted
receipt. Treat every blob as sensitive derived corpus data. Never accept a
receipt from the blob supplier. The runtime digest is the caller's attestation
of frozen donor, tokenizer, adapters, fitted parameters, code and execution
settings. This module does not fingerprint model weights or grant access.
"""
import hashlib
import re

import torch

from atlas.benchmarks.native_value_index import ValueWindow


def _receipt(blob, manifest, runtime, *, serving=False):
    if not isinstance(runtime, str) or not re.fullmatch(r"[0-9a-f]{64}", runtime):
        raise ValueError("expected the trusted runtime SHA256")
    domain = b"atlas-ranked-serving-v1\0" if serving else b"atlas-ranked-windows-v1\0"
    h = hashlib.sha256(domain + bytes.fromhex(manifest) + bytes.fromhex(runtime))
    h.update(blob)
    return h.hexdigest()


def encode(world, runtime):
    from safetensors.torch import save

    tensors = {}
    for i, ((digest, slots), values) in enumerate(zip(world.checkpoints, world.value_windows, strict=True)):
        tensors[f"tokens.{i}"] = torch.tensor(list(digest), dtype=torch.uint8)
        tensors[f"slots.{i}"] = slots.contiguous()
        tensors[f"parts.{i}"] = torch.tensor(values.parts, dtype=torch.int64).reshape(-1, 3)
        tensors[f"sums.{i}"] = values.sums.contiguous()
    blob = save(tensors)
    return blob, _receipt(blob, world.binding.digest, runtime)


def decode(blob, receipt, manifest, runtime, slot_shape, width):
    from safetensors.torch import load

    if type(blob) is not bytes or _receipt(blob, manifest, runtime) != receipt:
        raise ValueError("checkpoint, Atlas manifest or runtime does not match trusted receipt")
    tensors = load(blob)
    windows, values = [], []
    if not tensors or len(tensors) % 4:
        raise ValueError("incomplete writer checkpoint")
    for i in range(len(tensors) // 4):
        digest, slots, parts, sums = (tensors[f"{name}.{i}"] for name in ("tokens", "slots", "parts", "sums"))
        if (digest.shape != (32,) or digest.dtype != torch.uint8 or slots.shape != slot_shape
                or not slots.is_floating_point() or not torch.isfinite(slots).all()
                or parts.ndim != 2 or parts.shape[1] != 3 or parts.dtype != torch.int64
                or sums.shape != (len(parts), width) or sums.dtype != torch.float32
                or not torch.isfinite(sums).all()):
            raise ValueError("invalid writer checkpoint tensors")
        windows.append((bytes(digest.tolist()), slots))
        values.append(ValueWindow(tuple(map(tuple, parts.tolist())), sums))
    return tuple(windows), tuple(values)


def encode_serving(world, runtime):
    """Keep only final query-independent state, omitting all edit checkpoints."""
    from safetensors.torch import save

    index = world.binding.value_index
    tensors = dict(slots=world.memory.global_slots.detach().cpu().contiguous(),
                   rows=index.rows.cpu().contiguous(), center=index.center.cpu().contiguous(),
                   ids=torch.tensor([int(p.unit_id) for p in index.pointers], dtype=torch.int64),
                   counts=torch.tensor([world.corpus_tokens, world.writes + world.reused,
                                        world.cost.prefill_tokens + world.cost.skipped_prefill_tokens,
                                        *world.cost.packed_window_tokens], dtype=torch.int64))
    joint = world.binding.joint_index
    if joint is not None:
        if joint.pointers != index.pointers or joint.center is not index.center:
            raise ValueError("joint serving index must share pointer order and query center")
        tensors["joint_rows"] = joint.rows.cpu().contiguous()
    blob = save(tensors)
    return blob, _receipt(blob, world.binding.digest, runtime, serving=True)


def decode_serving(blob, receipt, binding, runtime, slot_shape, width, device):
    from safetensors.torch import load
    from atlas.benchmarks.native_value_index import ValueIndex

    if type(blob) is not bytes or _receipt(blob, binding.digest, runtime, serving=True) != receipt:
        raise ValueError("serving state, Atlas manifest or runtime does not match trusted receipt")
    tensors = load(blob)
    slots, rows, center, ids, counts = (tensors[k] for k in ("slots", "rows", "center", "ids", "counts"))
    if (slots.shape != slot_shape or not slots.is_floating_point() or not torch.isfinite(slots).all()
            or center.shape != (width,) or ids.ndim != 1 or ids.dtype != torch.int64
            or counts.ndim != 1 or counts.dtype != torch.int64 or len(counts) < 3 or (counts <= 0).any()):
        raise ValueError("invalid serving state tensors")
    snapshot = binding.pin.payload
    ids = ids.tolist()
    if not set(ids).issubset(snapshot.active_ids):
        raise ValueError("inactive serving pointer")
    pointers = tuple(snapshot.pointers[i] for i in ids)
    index = ValueIndex.from_centered(pointers, rows.to(device), center.to(device))
    joint = None
    if "joint_rows" in tensors:
        joint = ValueIndex.from_centered(pointers, tensors["joint_rows"].to(device), index.center)
    return slots.to(device), index, joint, counts.tolist()
