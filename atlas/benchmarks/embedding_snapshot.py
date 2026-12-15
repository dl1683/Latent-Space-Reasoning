"""Private local embedding tables bound to a persisted Atlas generation.

Keep receipts independently trusted. The caller verifies current authorization,
source freshness and a frozen runtime identity covering the embedding checkpoint,
tokenizer, pooling, prompts and compilation settings. Vectors are sensitive
derived data. A ranking or similarity link is a suggestion to verify.
"""
from hashlib import sha256
from pathlib import Path
import re
from threading import Lock
from typing import NamedTuple

import torch
from torch.nn.functional import normalize

from atlas.benchmarks.native_value_index import PackedEmbeddings, _PackedRows
from atlas.snapshot import Pointer


def _receipt(blob, manifest, runtime):
    if not isinstance(runtime, str) or not re.fullmatch(r"[0-9a-f]{64}", runtime):
        raise ValueError("expected the trusted runtime SHA256")
    h = sha256(b"atlas-external-embedding-v1\0" + bytes.fromhex(manifest) + bytes.fromhex(runtime))
    h.update(blob)
    return h.hexdigest()


def unit(value, shape):
    x = torch.as_tensor(value).detach()
    if x.shape != shape or not x.is_floating_point():
        raise ValueError("expected floating point embeddings of the configured shape")
    x = x.to(device="cpu", dtype=torch.float32)
    norm = x.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norm).all() or (norm <= 0).any():
        raise ValueError("expected finite nonzero embeddings")
    return x / norm


class EmbeddingWork(NamedTuple):
    spans: int
    reused: int
    encoded: int
    duplicates: int
    cache_bytes: int


class EmbeddingWriter:
    """Reuse independent document vectors across edits to one local Atlas.

    Use a deterministic text-only encoder whose output for each span is
    independent of batch composition. Keep the same frozen weights, prompts
    and authorization throughout the writer's lifetime. After maintenance::

        writer = EmbeddingWriter(atlas, directory, encode_documents)
        rank, work = writer.bind(sources, int8=True, projection_rank=512)
        # Apply edits to the Atlas and provide the new complete source map.
        rank, work = writer.bind(updated_sources, int8=True, projection_rank=512)

    Each bind verifies the active census and rebuilds global context, the
    center and any projection. Only new distinct span texts reach the encoder.
    The optional writer cache costs one float32 vector per distinct live
    span, separate from the serving snapshot. Clear it before authorization
    changes or when switching encoders. Retire old exports independently.
    """

    def __init__(self, atlas, index_dir, encode_documents):
        self._atlas = atlas
        self._directory = Path(index_dir).resolve()
        self._encode = encode_documents
        self._cache = {}
        self._lock = Lock()

    def clear(self):
        with self._lock:
            self._cache.clear()

    def bind(self, sources, *, mode="joint", int8=False, projection_rank=None):
        from atlas.benchmarks.native_session import bind_embeddings

        staged = {}
        work = None

        def encode(spans):
            nonlocal work
            keys = [sha256(text.encode()).digest() for text in spans]
            missing = {}
            for key, text in zip(keys, spans, strict=True):
                if key in self._cache:
                    staged[key] = self._cache[key]
                else:
                    missing.setdefault(key, text)
            reused = len(staged)
            if missing:
                fresh = torch.as_tensor(self._encode(tuple(missing.values()))).detach()
                if fresh.ndim != 2 or fresh.shape[0] != len(missing) or not fresh.is_floating_point():
                    raise ValueError("expected one floating point vector per new span")
                if self._cache and fresh.shape[1] != next(iter(self._cache.values())).numel():
                    raise ValueError("embedding width changed during update")
                fresh = fresh.to(device="cpu", dtype=torch.float32)
                for key, row in zip(missing, fresh, strict=True):
                    # Avoid retaining a retired sibling through a shared batch.
                    staged[key] = row.clone()
            work = EmbeddingWork(len(keys), reused, len(missing), len(keys) - len(staged),
                                 sum(row.nbytes for row in staged.values()))
            return torch.stack([staged[key] for key in keys])

        with self._lock:
            try:
                rank = bind_embeddings(self._atlas, self._directory, sources, encode, mode=mode,
                                       int8=int8, projection_rank=projection_rank)
            except BaseException:
                # The previous generation may have been withdrawn. Fail closed.
                self._cache.clear()
                raise
            self._cache = staged
            return rank, work


class EmbeddingRanker:
    def __init__(self, binding, pointers, center, rows):
        self._binding = binding
        self._pointers = pointers
        self._center = center
        self._rows = rows
        self.tensor_bytes = center.nbytes + (rows.tensor_bytes if isinstance(rows, PackedEmbeddings) else rows.nbytes)
        binding.validate()

    def _select(self, scores, k, exclude=None):
        if type(k) is not int or k < 1:
            raise ValueError("expected a positive candidate count")
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite embedding scores")
        result = []
        if scores.max() != scores.min():
            order = torch.argsort(scores, descending=True, stable=True)
            if exclude is None:
                order = order[:k]
            for i in order.tolist():
                p = self._pointers[i]
                if exclude is not None and (p.source_id == exclude or scores[i] <= 0):
                    continue
                result.append(p)
                if len(result) == k:
                    break
        self._binding.validate()
        return tuple(result)

    def __call__(self, query_vector, *, k=16):
        self._binding.validate()
        q = normalize(unit(query_vector, self._center.shape) - self._center, dim=0)
        rows = self._rows
        return self._select(rows.scores(q) if isinstance(rows, PackedEmbeddings) else rows @ q, k)

    def plan(self, query_vector, *, max_opens, max_bytes, discount=.125):
        """Plan complementary reads using only the snapshot and a single query.

        After each affordable choice, subtract a fraction of the remaining
        query's projection onto that span. This estimates coverage before
        any evidence is read. Zero discount gives direct ranking with the
        same caps. Each step scans the table. No query state persists.
        """
        if type(max_opens) is not int or max_opens < 1 or type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("expected positive integer open and byte limits")
        if type(discount) not in (float, int) or not 0 <= discount <= 1:
            raise ValueError("expected a coverage discount in [0, 1]")
        self._binding.validate()
        q = normalize(unit(query_vector, self._center.shape) - self._center, dim=0)
        rows = self._rows
        if isinstance(rows, PackedEmbeddings):
            if rows.basis is not None:
                q = rows.basis.project(q)
            project = rows.documents.project
            # Direction only. Positive per-row quantization scales cancel.
            vectors = rows.documents.codes
        else:
            project, vectors = rows.mv, rows
        remaining = torch.tensor([p.byte_end - p.byte_start for p in self._pointers], dtype=torch.int64)
        chosen = []
        for _ in range(min(max_opens, len(self._pointers))):
            eligible = (remaining > 0) & (remaining <= max_bytes)
            if not eligible.any():
                break
            scores = project(q)
            if not torch.isfinite(scores).all():
                raise ValueError("nonfinite embedding scores")
            if scores.max() == scores.min():
                break
            i = int(scores.masked_fill(~eligible, -torch.inf).argmax())
            chosen.append(self._pointers[i])
            max_bytes -= int(remaining[i])
            remaining[i] = 0
            if discount:
                direction = normalize(vectors[i].float(), dim=0)
                q = q - discount * torch.dot(q, direction) * direction
        self._binding.validate()
        return tuple(chosen)

    def neighbors(self, pointer, *, k=4):
        """Explore positive cross-source dot products without a query encoder.

        For compressed tables compare the projected coordinates directly.
        """
        self._binding.validate()
        if not isinstance(pointer, Pointer):
            raise TypeError("expected an Atlas pointer")
        i = self._pointers.index(pointer)
        rows = self._rows
        if isinstance(rows, PackedEmbeddings):
            docs = rows.documents
            scores = docs.project(docs.codes[i].float() * docs.scales[i])
        else:
            scores = rows @ rows[i]
        return self._select(scores, k, pointer.source_id)

    def export(self, *, runtime_sha256):
        """Return safetensors bytes and a separate manifest/runtime-bound receipt."""
        from safetensors.torch import save

        self._binding.validate()
        tensors = dict(center=self._center, ids=torch.tensor([int(p.unit_id) for p in self._pointers],
                                                            dtype=torch.int64))
        if isinstance(self._rows, PackedEmbeddings):
            tensors.update(codes=self._rows.documents.codes, scales=self._rows.documents.scales)
            if self._rows.basis is not None:
                tensors.update(basis=self._rows.basis.codes, basis_scales=self._rows.basis.scales)
        else:
            tensors["rows"] = self._rows
        blob = save({name: t.contiguous() for name, t in tensors.items()})
        receipt = _receipt(blob, self._binding.digest, runtime_sha256)
        self._binding.validate()
        return blob, receipt


def decode(binding, pointers, blob, receipt, runtime):
    from safetensors.torch import load

    binding.validate()
    if type(blob) is not bytes or _receipt(blob, binding.digest, runtime) != receipt:
        raise ValueError("embedding state, manifest or runtime does not match trusted receipt")
    tensors = load(blob)
    layout = set(tensors) - {"ids", "center"}
    if not {"ids", "center"} <= tensors.keys() or layout not in (
            {"rows"}, {"codes", "scales"}, {"codes", "scales", "basis", "basis_scales"}):
        raise ValueError("invalid embedding layout")
    ids, center = tensors["ids"], tensors["center"]
    n, width = len(pointers), center.numel()
    if (n < 2 or ids.dtype != torch.int64 or ids.tolist() != [int(p.unit_id) for p in pointers]
            or not width or center.ndim != 1 or center.dtype != torch.float32 or not torch.isfinite(center).all()):
        raise ValueError("invalid embedding pointers or center")

    def unpack(name, scale, count, size):
        codes, scales = tensors[name], tensors[scale]
        if (codes.dtype != torch.int8 or codes.shape != (count, size) or scales.dtype != torch.float32
                or scales.shape != (count,) or not torch.isfinite(scales).all() or (scales <= 0).any()):
            raise ValueError("invalid packed embedding factors")
        return _PackedRows(codes, scales)

    if "rows" in tensors:
        rows = tensors["rows"]
        if rows.dtype != torch.float32 or rows.shape != (n, width) or not torch.isfinite(rows).all():
            raise ValueError("invalid embedding table")
    else:
        rank = width
        basis = None
        if "basis" in tensors:
            rank = tensors["basis_scales"].numel()
            if not 1 <= rank <= min(n, width):
                raise ValueError("invalid packed projection rank")
            basis = unpack("basis", "basis_scales", rank, width)
        rows = PackedEmbeddings.from_packed(unpack("codes", "scales", n, rank), basis)
    return EmbeddingRanker(binding, pointers, center, rows)
