"""Private handoff between the two sequential exact Qwen3-8B fit processes."""
from hashlib import sha256
import json
from pathlib import Path

import torch
from safetensors.torch import load, save

from atlas.benchmarks.native_nf4_fit import CUTOFF, crossed_reads
from atlas.benchmarks.native_value_index import ValueIndex
from atlas.snapshot import Pointer


_KEYS = tuple((i, arm) for i in range(2) for arm in ("matched", "off", "pause", "off_pause"))
_META = ("checkpoint", "stable", "later", "isolate")
_METRICS = ("rank", "margin", "judged_ahead", "unjudged_ahead", "boundary_judged", "writes")
_FORMAT = "atlas-cutoff-readout-v1"


def _validate(trace, live):
    if (type(trace["isolate"]) is not bool or trace["checkpoint"] != CUTOFF
            or set(trace["queries"]) != set(_KEYS) or set(trace["pooled_ids"]) != set(_KEYS)):
        raise ValueError("wrong fit trace")
    table = trace["table"]
    sources = {p.source_id for p in table.pointers}
    if (len(sources) != 40 or table.rows.shape != (40, 1024) or table.center.shape != (1024,)
            or len(table.pointers) != 40 or table.rows.dtype != torch.float32
            or table.center.dtype != torch.float32 or not torch.isfinite(table.rows).all()
            or not torch.isfinite(table.center).all()):
        raise ValueError("wrong passage table")
    if len(live) != len(_KEYS) or {(r["question"], r["arm"]) for r in live} != set(_KEYS):
        raise ValueError("incomplete live fit conditions")
    sizes = {p.source_id: p.byte_end - p.byte_start for p in table.pointers}
    for r in live:
        key = r["question"], r["arm"]
        ids = trace["pooled_ids"][key]
        pin, values = trace["queries"][key]
        if (any(r[k] != trace[k] for k in _META) or r["writes"] != 1
                or len(ids) != 2 or len(set(ids)) != 2 or not set(ids) <= sources
                or r["bytes"]["pooled"] != sum(sizes[k] for k in ids)
                or len(pin) != 64 or len(bytes.fromhex(pin)) != 32
                or values.shape != (1, 8, 2, 128) or values.dtype != torch.bfloat16
                or not torch.isfinite(values).all()):
            raise ValueError("mismatched or invalid fit capture")


def write_capture(path, trace, live):
    """Write a new private safetensors file. Return its independent SHA-256 pin."""
    _validate(trace, live)
    table = trace["table"]
    by_key = {(r["question"], r["arm"]): r for r in live}
    receipts = []
    for key in _KEYS:
        row = by_key[key]
        receipts.append(dict(prompt=trace["queries"][key][0], opened=trace["pooled_ids"][key],
                             hit=row["hits"]["pooled"], spent=row["bytes"]["pooled"],
                             **{k: row[k] for k in _METRICS}))
    meta = dict(format=_FORMAT, pointers=[p.to_dict() for p in table.pointers],
                receipts=receipts, **{k: trace[k] for k in _META})
    header = json.dumps(meta, allow_nan=False, separators=(",", ":")).encode()
    blob = save(dict(header=torch.frombuffer(bytearray(header), dtype=torch.uint8),
                     rows=table.rows.detach().contiguous(), center=table.center.detach().contiguous(),
                     values=torch.stack([trace["queries"][key][1].detach() for key in _KEYS])))
    with Path(path).open("xb") as out:
        out.write(blob)
    return sha256(blob).hexdigest()


def read_capture(path, digest, *, isolate):
    """Read a trusted, independently pinned handoff without loading donor weights."""
    blob = Path(path).read_bytes()
    if sha256(blob).hexdigest() != digest:
        raise ValueError("wrong private capture digest")
    tensors = load(blob)
    meta = json.loads(tensors["header"].numpy().tobytes())
    if meta["format"] != _FORMAT or meta["isolate"] is not isolate:
        raise ValueError("wrong format or visibility")
    table = ValueIndex.from_centered(tuple(Pointer(**p) for p in meta["pointers"]),
                                     tensors["rows"], tensors["center"])
    common = {k: meta[k] for k in _META}
    trace = dict(**common, table=table, queries={}, pooled_ids={})
    live = []
    for key, receipt, values in zip(_KEYS, meta["receipts"], tensors["values"], strict=True):
        trace["queries"][key] = receipt["prompt"], values
        trace["pooled_ids"][key] = tuple(receipt["opened"])
        live.append(dict(question=key[0], arm=key[1], hits={"pooled": receipt["hit"]},
                         bytes={"pooled": receipt["spent"]}, **common,
                         **{k: receipt[k] for k in _METRICS}))
    _validate(trace, live)
    return trace, live


def replay_captures(train, joint, isolated, *, split_center=False):
    """Each input is a (private path, expected digest) pair from a separate process."""
    first, a = read_capture(*joint, isolate=False)
    second, b = read_capture(*isolated, isolate=True)
    return crossed_reads(train, first, second, live=a+b, split_center=split_center)
