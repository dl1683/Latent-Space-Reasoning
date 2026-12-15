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


def _receipt(blob, manifest, runtime):
    if not isinstance(runtime, str) or not re.fullmatch(r"[0-9a-f]{64}", runtime):
        raise ValueError("expected the trusted runtime SHA256")
    h = hashlib.sha256(b"atlas-ranked-windows-v1\0" + bytes.fromhex(manifest) + bytes.fromhex(runtime))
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
