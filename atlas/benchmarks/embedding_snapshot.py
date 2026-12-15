"""Private local embedding tables bound to a persisted Atlas generation.

Keep receipts independently trusted. The caller verifies current authorization,
source freshness and a frozen runtime identity covering the embedding checkpoint,
tokenizer, pooling, prompts and compilation settings. Vectors are sensitive
derived data. A ranking or similarity link is a suggestion to verify.
"""
from hashlib import sha256
import heapq
from pathlib import Path
import re
from threading import Lock
from typing import NamedTuple

import torch
from torch.nn.functional import normalize

from atlas.benchmarks.native_value_index import PackedEmbeddings, _PackedRows
from atlas.snapshot import Pointer


def _receipt(blob, manifest, runtime, *, writer=False):
    if not isinstance(runtime, str) or not re.fullmatch(r"[0-9a-f]{64}", runtime):
        raise ValueError("expected the trusted runtime SHA256")
    domain = b"atlas-embedding-writer-v1\0" if writer else b"atlas-external-embedding-v1\0"
    h = sha256(domain + bytes.fromhex(manifest) + bytes.fromhex(runtime))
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

    For a private restart, save the cache separately from the serving
    snapshot. Keep its receipt independently trusted. Restore against the
    unchanged persisted generation before applying the next edit::

        blob, receipt = writer.export_cache(runtime_sha256=runtime)
        writer = EmbeddingWriter.restore_cache(
            loaded, directory, encode_documents, blob, receipt=receipt, runtime_sha256=runtime)

    The caller attests to the same encoder, prompt and pooling settings.
    The cache is sensitive full-width derived data. Exclude it from serving
    bundles and retire saved copies when sources are withdrawn.
    """

    def __init__(self, atlas, index_dir, encode_documents):
        self._atlas = atlas
        self._directory = Path(index_dir).resolve()
        self._encode = encode_documents
        self._cache = {}
        self._manifest = None
        self._runtime = None
        self._lock = Lock()

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._manifest = self._runtime = None

    def export_cache(self, *, runtime_sha256):
        """Serialize one float32 row per distinct active span, in digest order."""
        from safetensors.torch import save
        from atlas.benchmarks.native_session import _embedding_binding

        with self._lock:
            if not self._cache:
                raise ValueError("bind the writer before exporting its cache")
            binding = _embedding_binding(self._atlas, self._directory)
            if binding.digest != self._manifest:
                raise RuntimeError("writer generation changed, rebind before export")
            if self._runtime is not None and runtime_sha256 != self._runtime:
                raise ValueError("writer runtime changed")
            blob = save({"vectors": torch.stack([self._cache[k] for k in sorted(self._cache)])})
            receipt = _receipt(blob, binding.digest, runtime_sha256, writer=True)
            binding.validate()
            self._runtime = runtime_sha256
            return blob, receipt

    @classmethod
    def restore_cache(cls, atlas, index_dir, encode_documents, blob, *, receipt, runtime_sha256):
        """Recover the writer without reading source text or running the encoder."""
        from safetensors.torch import load
        from atlas.benchmarks.native_session import _embedding_binding, _embedding_pointers

        binding = _embedding_binding(atlas, index_dir)
        if type(blob) is not bytes or _receipt(blob, binding.digest, runtime_sha256, writer=True) != receipt:
            raise ValueError("writer cache, manifest or runtime does not match trusted receipt")
        keys = sorted({bytes.fromhex(p.sha256) for p in _embedding_pointers(binding)})
        tensors = load(blob)
        rows = tensors.get("vectors")
        if (set(tensors) != {"vectors"} or rows.dtype != torch.float32 or rows.ndim != 2
                or not keys or rows.shape[0] != len(keys) or not rows.shape[1]):
            raise ValueError("invalid writer cache layout")
        norms = rows.norm(dim=1)
        if not torch.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError("invalid writer cache vectors")
        writer = cls(atlas, binding.directory, encode_documents)
        # Independent storage lets later withdrawals release individual rows.
        writer._cache = {key: row.clone() for key, row in zip(keys, rows, strict=True)}
        writer._manifest, writer._runtime = binding.digest, runtime_sha256
        binding.validate()
        return writer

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
                self._manifest = self._runtime = None
                raise
            self._cache = staged
            self._manifest = rank._binding.digest
            return rank, work


class EmbeddingRanker:
    def __init__(self, binding, pointers, center, rows, *, follow=None):
        self._binding = binding
        self._pointers = pointers
        self._center = center
        self._rows = rows
        self.tensor_bytes = center.nbytes + (rows.tensor_bytes if isinstance(rows, PackedEmbeddings) else rows.nbytes)
        self._follow = None
        if follow is not None:
            shared = PackedEmbeddings.from_packed(follow, rows.basis)
            self._follow = EmbeddingRanker(binding, pointers, center, shared)
            self.tensor_bytes += follow.codes.nbytes + follow.scales.nbytes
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

    def plan(self, query_vector, *, max_opens, max_bytes, discount=.125, candidate_limit=None, exclude=()):
        """Plan complementary reads using only the snapshot and a single query.

        After each affordable choice, subtract a fraction of the remaining
        query's projection onto that span. This estimates coverage before
        any evidence is read. Zero discount gives direct ranking with the
        same caps. Set candidate_limit to screen affordable spans once by
        initial similarity and plan within that many spans. The shortlist
        can miss later matches. Exclude already verified pointers before
        screening and discounting when replanning. No query state persists.
        """
        q = self._query(query_vector)
        selection = None
        excluded = set(exclude)
        if not excluded.issubset(self._pointers):
            raise ValueError("excluded pointer is not in this snapshot")
        if candidate_limit is not None and (type(candidate_limit) is not int or candidate_limit < 1):
            raise ValueError("expected a positive candidate limit")
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("expected a positive integer byte limit")
        if excluded or (candidate_limit is not None and candidate_limit < len(self._pointers)):
            eligible = torch.tensor([p not in excluded and p.byte_end - p.byte_start <= max_bytes
                                     for p in self._pointers])
            selection = eligible.nonzero().flatten()
            if candidate_limit is not None and candidate_limit < len(self._pointers):
                rows = self._rows
                scores = rows.documents.project(q) if isinstance(rows, PackedEmbeddings) else rows @ q
                if not torch.isfinite(scores).all():
                    raise ValueError("nonfinite screening scores")
                order = torch.argsort(scores, descending=True, stable=True)
                selection = order[eligible[order]][:candidate_limit].sort().values
                if scores.max() == scores.min():
                    selection = selection[:0]
        return self._plan(q, max_opens, max_bytes, discount, selection)

    def overview(self, *, regions):
        """Partition the current snapshot without questions, labels or source text.

        Use view.regions for representative pointers and counts, view.route(q)
        to order the groups, and view.plan(q, visit=..., max_opens=...,
        max_bytes=...) to limit fine ranking to the most relevant groups.
        Build once per generation. Verify representatives before use.
        """
        return RegionMap(self, regions)

    def evidence_reader(self, encode_query, *, discount=.125, candidate_limit=None):
        """Bind a local query encoder to the planner and verified disk reads.

        Supply a fresh ledger over independently authorized paths for each
        question. By default the encoder receives only the question. For example::

            read = rank.evidence_reader(encode_query, candidate_limit=128)
            ledger = OpenLedger(paths, max_calls=8, max_bytes=8192)
            pairs = read(question, ledger)

        Optional read(..., stop=callback) asks the harness whether to stop
        after each verified (pointer, bytes) pair. It receives all pairs
        so far. No ground truth or automatic stopping heuristic is assumed.
        Optional refine(question, opened) may return a new query after a
        verified read, or None to keep the current order. At most one
        replacement plan and additional query encoding per call. Already
        verified pointers are excluded before screening; only the remaining
        ledger budget is available. Stop takes precedence over refinement.
        With interleave=True, alternate the new plan with the unconsumed
        original plan, starting with the new plan. The ledger skips duplicates
        and unaffordable spans across both orders.

        With stream=True the caller can pause and resume a single iterator.
        Keep its ledger exclusive. Each next() opens at most one new span.
        Refinement waits until the next request. For example::

            from itertools import islice
            pending = read(question, ledger, refine=refine, interleave=True, stream=True)
            batch = tuple(islice(pending, 4))
            if need_more(batch):
                batch += tuple(islice(pending, 2))
            pending.close()

        A rejected read raises and remains charged. Rebind after edits.
        """
        from atlas.benchmarks.verified_opens import read_ranked

        if not callable(encode_query):
            raise TypeError("expected a local query encoder")
        validate = self._binding.validate
        validate()

        def read(question, ledger, *, stop=None, refine=None, interleave=False, stream=False):
            from itertools import zip_longest

            validate()
            if refine is not None and not callable(refine):
                raise TypeError("expected a callable query refinement")
            if type(interleave) is not bool or (interleave and refine is None):
                raise ValueError("interleave requires a boolean and an active refinement")

            original = []

            def propose(text, opened=()):
                validate()
                vector = encode_query(text)
                validate()
                planner = self._follow if opened and self._follow is not None else self
                return planner.plan(vector, max_opens=ledger.max_calls - ledger.calls,
                                    max_bytes=ledger.max_bytes - ledger.bytes_read,
                                    discount=discount, candidate_limit=candidate_limit,
                                    exclude=tuple(p for p, _ in opened))

            def initial(text):
                order = propose(text)
                if interleave:
                    original.extend(order)
                return order

            def replan(opened):
                text = refine(question, opened)
                validate()
                if text is None:
                    return None
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("refinement must be a nonempty query or None")
                updated = propose(text, opened)
                if not interleave:
                    return updated
                seen = {p for p, _ in opened}
                tail = (p for p in original if p not in seen)
                return tuple(p for pair in zip_longest(updated, tail) for p in pair if p is not None)

            opened = read_ranked(ledger, question, initial, validate=validate, stop=stop,
                                 replan=replan if refine is not None else None, stream=stream)
            validate()
            return opened

        return read

    def _query(self, query_vector):
        self._binding.validate()
        q = normalize(unit(query_vector, self._center.shape) - self._center, dim=0)
        if isinstance(self._rows, PackedEmbeddings) and self._rows.basis is not None:
            q = self._rows.basis.project(q)
        return q

    def _plan(self, q, max_opens, max_bytes, discount, selection=None):
        if type(max_opens) is not int or max_opens < 1 or type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("expected positive integer open and byte limits")
        if type(discount) not in (float, int) or not 0 <= discount <= 1:
            raise ValueError("expected a coverage discount in [0, 1]")
        self._binding.validate()
        rows = self._rows
        pointers = self._pointers
        if selection is not None:
            if not len(selection):
                return ()
            pointers = tuple(pointers[i] for i in selection.tolist())
        if isinstance(rows, PackedEmbeddings):
            docs = rows.documents
            if selection is not None:
                docs = _PackedRows(docs.codes.index_select(0, selection), docs.scales.index_select(0, selection))
            project = docs.project
            # Direction only. Positive per-row quantization scales cancel.
            vectors = docs.codes
        else:
            if selection is not None:
                rows = rows.index_select(0, selection)
            project, vectors = rows.mv, rows
        remaining = torch.tensor([p.byte_end - p.byte_start for p in pointers], dtype=torch.int64)
        chosen = []
        for _ in range(min(max_opens, len(pointers))):
            eligible = (remaining > 0) & (remaining <= max_bytes)
            if not eligible.any():
                break
            scores = project(q)
            if not torch.isfinite(scores).all():
                raise ValueError("nonfinite embedding scores")
            # A flat full table abstains. A non-flat screen can still return
            # several equally strong passages, in canonical pointer order.
            if scores.max() == scores.min() and (selection is None or scores[0] <= 0):
                break
            i = int(scores.masked_fill(~eligible, -torch.inf).argmax())
            chosen.append(pointers[i])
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
            if self._follow is not None:
                follow = self._follow._rows.documents
                tensors.update(follow_codes=follow.codes, follow_scales=follow.scales)
        else:
            tensors["rows"] = self._rows
        blob = save({name: t.contiguous() for name, t in tensors.items()})
        receipt = _receipt(blob, self._binding.digest, runtime_sha256)
        self._binding.validate()
        return blob, receipt


class Region(NamedTuple):
    representative: Pointer
    spans: int
    sources: int


class RegionMap:
    """Balanced spherical splits on stored coordinates. No labels or extra encoder.

    Each span belongs to one group. A source may contribute to multiple groups.
    The representative is the member most aligned with the group's mean.
    """

    def __init__(self, ranker, count):
        ranker._binding.validate()
        pointers = ranker._pointers
        if type(count) is not int or not 1 <= count <= len(pointers):
            raise ValueError("expected between one region and one per span")
        rows = ranker._rows
        if isinstance(rows, PackedEmbeddings):
            rows = rows.documents.codes.float() * rows.documents.scales[:, None]
        x = normalize(rows, dim=1)
        pending = [(-len(pointers), 0, torch.arange(len(pointers)))]
        serial = 0
        while len(pending) < count:
            _, _, group = heapq.heappop(pending)
            z = x.index_select(0, group)
            seed = z[(z @ z.mean(0)).argmin()]
            axis = seed - z[(z @ seed).argmin()]
            for _ in range(6):
                left, right = torch.argsort(z @ axis, stable=True).tensor_split(2)
                axis = z[right].mean(0) - z[left].mean(0)
            for part in (left, right):
                serial += 1
                heapq.heappush(pending, (-len(part), serial, group[part]))
        groups = [group for _, _, group in sorted(pending, key=lambda item: item[1])]
        centers = normalize(torch.stack([x[g].mean(0) for g in groups]), dim=1)
        regions = []
        for group, center in zip(groups, centers, strict=True):
            rep = int(group[(x[group] @ center).argmax()])
            regions.append(Region(pointers[rep], len(group),
                                  len({pointers[i].source_id for i in group.tolist()})))
        self._ranker = ranker
        self._regions = tuple(regions)
        self._centers = centers
        self._groups = groups
        self.tensor_bytes = centers.nbytes + sum(g.nbytes for g in groups)
        ranker._binding.validate()

    @property
    def regions(self):
        self._ranker._binding.validate()
        return self._regions

    def members(self, region):
        """List candidate pointers in this region without opening sources."""
        group = self._groups[self.regions.index(region)]
        return tuple(self._ranker._pointers[i] for i in group.tolist())

    def _check_probe(self, q, probe_dims):
        rows = self._ranker._rows
        if probe_dims is not None and (not isinstance(rows, PackedEmbeddings) or rows.basis is None
                                       or type(probe_dims) is not int or not 1 <= probe_dims <= q.numel()):
            raise ValueError("probe_dims must fit a corpus-fitted projection")

    def _order(self, q, probe_dims):
        if probe_dims is None:
            scores = self._centers @ q
        else:
            rows = self._ranker._rows
            # The singular basis is ordered by decreasing energy. Probe
            # every span cheaply so a rare match can outweigh its centroid.
            docs = rows.documents
            preview = _PackedRows(docs.codes[:, :probe_dims], docs.scales).project(q[:probe_dims])
            scores = torch.stack([preview[g].max() for g in self._groups])
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite region scores")
        if len(scores) > 1 and scores.min() == scores.max():
            return []
        return torch.argsort(scores, descending=True, stable=True).tolist()

    def route(self, query_vector, *, probe_dims=None):
        """Rank regions by centroid or strongest partial span score.

        probe_dims requires a projected table and scans that many leading
        coordinates of every span once. Flat region scores abstain.
        """
        q = self._ranker._query(query_vector)
        self._check_probe(q, probe_dims)
        order = self._order(q, probe_dims)
        regions = self.regions
        return tuple(regions[i] for i in order)

    def plan(self, query_vector, *, visit, max_opens, max_bytes, discount=.125, probe_dims=None):
        """Run the planner inside the leading regions. Visiting all bypasses routing."""
        if type(visit) is not int or not 1 <= visit <= len(self._groups):
            raise ValueError("visit must be a positive number of available regions")
        q = self._ranker._query(query_vector)
        self._check_probe(q, probe_dims)
        selection = None
        if visit < len(self._groups):
            order = self._order(q, probe_dims)[:visit]
            # Keep canonical pointer order for stable document tie breaking.
            selection = (torch.cat([self._groups[i] for i in order]).sort().values
                         if order else torch.empty(0, dtype=torch.long))
        return self._ranker._plan(q, max_opens, max_bytes, discount, selection)


def decode(binding, pointers, blob, receipt, runtime):
    from safetensors.torch import load

    binding.validate()
    if type(blob) is not bytes or _receipt(blob, binding.digest, runtime) != receipt:
        raise ValueError("embedding state, manifest or runtime does not match trusted receipt")
    tensors = load(blob)
    layout = set(tensors) - {"ids", "center"}
    if not {"ids", "center"} <= tensors.keys() or layout not in (
            {"rows"}, {"codes", "scales"}, {"codes", "scales", "basis", "basis_scales"},
            {"codes", "scales", "basis", "basis_scales", "follow_codes", "follow_scales"}):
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

    follow = None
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
            if "follow_codes" in tensors:
                follow = unpack("follow_codes", "follow_scales", n, rank)
        rows = PackedEmbeddings.from_packed(unpack("codes", "scales", n, rank), basis)
    return EmbeddingRanker(binding, pointers, center, rows, follow=follow)
