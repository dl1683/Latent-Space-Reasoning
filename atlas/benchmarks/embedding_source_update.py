"""Refresh a compact source map with a fixed, zero or recomputed center.

Construct SourceMapUpdater(bank, docs) before Atlas maintenance, with the
same deterministic 8B document encoder used to build or restore bank.
After each atlas.maintain(..., persist_dir=directory) call:

    bank, work = updater.refresh(atlas, all_current_sources)

The existing bank is fenced by Atlas when maintenance changes generation.
Publish the returned bank only after success. On failure retry with current
sources. Treat all inputs as private. Retire old artifacts separately.

In mode="live" no source contributes to a center, so any source can be
changed without refitting. The default mode freezes the center while
its original contributors are unchanged. Score
new or edited additions against that center. An edit or withdrawal affecting
a contributor forces a full refit to prevent retired content from affecting
new rankings. On restart, restore the binary SourceMap first and conservatively
treat all then-current sources as contributors. Do not reuse an updater
across authorization, encoder or preprocessing changes. By default link
compilation scans all verified text. For changed-source-only updates, pass
index_sources=initial_sources at construction, then call refresh_delta with
only changed and added sources. A contributor change requires refresh with
the full corpus for the compact writer. Use SourceMapUpdater.centered
to retain source rows and recompute the center on every changed-source
refresh. See embedding_source_update.md for the storage tradeoff.
"""
from threading import Lock
from typing import NamedTuple

import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_mentions import compile_mentions
from atlas.benchmarks.embedding_source_map import BinaryRows, SourceMap, prepare, rotate
from atlas.benchmarks.native_session import _embedding_binding, _embedding_pointers, _ranking_sources
from atlas.benchmarks.embedding_heading_postings import HeadingPostings, verify
from atlas.benchmarks.embedding_snapshot import _receipt


_CENTERED = b"atlas-centered-writer-v1\0"


class UpdateWork(NamedTuple):
    sources: int
    reused_sources: int
    encoded_spans: int
    refit: bool


def _layout(pointers):
    groups = {}
    for p in pointers:
        groups.setdefault(p.source_id, []).append((p.byte_start, p.byte_end, p.sha256))
    return {k: tuple(v) for k, v in groups.items()}


class SourceMapUpdater:
    @classmethod
    def centered(cls, prepared, docs, *, index_sources):
        """Retain one private float32 source row for exact recentering on each delta."""
        bank = SourceMap(prepared)
        writer = cls(bank, docs, index_sources=index_sources)
        if writer._postings is None:
            raise ValueError("expected initial sources for heading postings")
        writer._rows = np.array(prepared[2], dtype=np.float32, copy=True)
        bank._binding.validate()
        return bank, writer

    def __init__(self, bank, docs, *, index_sources=None):
        bank._binding.validate()
        if not isinstance(bank.table, BinaryRows):
            raise ValueError("expected a binary map")
        self._lock = Lock()
        self._directory = bank._binding.directory
        self._publication = bank._binding.publication
        self._docs = docs
        self._runtime = None
        self._rows = None
        self._remember(bank, _layout(_embedding_pointers(bank._binding)), True)
        self._postings = None
        if index_sources is not None:
            verify(index_sources, self._layout, self._layout, bank._binding.pin.payload.source_obs)
            self._postings = HeadingPostings().update(index_sources, self._layout)
            bank._binding.validate()

    @property
    def posting_bytes(self):
        return self._postings.nbytes if self._postings is not None else 0

    @property
    def row_bytes(self):
        return self._rows.nbytes if self._rows is not None else 0

    def export_cache(self, *, runtime_sha256):
        """Persist the opt-in centered writer separately from the serving map."""
        with self._lock:
            if self._rows is None:
                raise ValueError("expected a centered writer")
            self._binding.validate()
            if self._runtime is not None and self._runtime != runtime_sha256:
                raise ValueError("writer runtime changed")
            blob = b"".join((_CENTERED, self._rows.astype("<f4", copy=False).tobytes(),
                             self._postings.pack(self._layout)))
            receipt = _receipt(blob, self._binding.digest, runtime_sha256, writer=True)
            self._binding.validate()
            self._runtime = runtime_sha256
            return blob, receipt

    @classmethod
    def restore_cache(cls, atlas, directory, docs, blob, *, receipt, runtime_sha256):
        """Restore a centered map and writer before applying the next Atlas update."""
        binding = _embedding_binding(atlas, directory)
        if (type(blob) is not bytes or not blob.startswith(_CENTERED)
                or _receipt(blob, binding.digest, runtime_sha256, writer=True) != receipt):
            raise ValueError("centered writer receipt mismatch")
        heads = tuple(p for p in _embedding_pointers(binding) if p.byte_start == 0)
        keys = tuple(p.source_id for p in heads)
        rows, postings = cls._decode_cache(keys, blob)
        bank = SourceMap((binding, heads, rows, postings.links(keys)))
        writer = cls(bank, docs)
        writer._rows, writer._postings, writer._runtime = rows, postings, runtime_sha256
        binding.validate()
        return bank, writer

    @staticmethod
    def _decode_cache(keys, blob):
        """Only for a verified cache with independently bound source order."""
        rows = np.frombuffer(blob, dtype="<f4", offset=len(_CENTERED),
                             count=len(keys) * 4096).reshape(len(keys), 4096).copy()
        if not keys or not np.allclose(np.linalg.norm(rows, axis=1), 1., atol=1e-5):
            raise ValueError("invalid centered source rows")
        postings = HeadingPostings.unpack(keys, memoryview(blob)[len(_CENTERED) + rows.nbytes:])
        return rows, postings

    @classmethod
    def _resume_delta(cls, atlas, binding, docs, runtime, layout, hashes, cache, changes):
        """Stage verified writer inputs only. No stale serving bank is constructed."""
        writer = cls.__new__(cls)
        writer._lock = Lock()
        writer._directory, writer._publication = binding.directory, binding.publication
        writer._runtime, writer._docs = runtime, docs
        writer._layout, writer._hashes = layout, hashes
        writer._rows, writer._postings = cls._decode_cache(tuple(layout), cache)
        binding.validate()
        bank, work = writer.refresh_delta(atlas, changes)
        binding.validate()
        return bank, writer, work

    def _remember(self, bank, layout, refit):
        if tuple(layout) != tuple(p.source_id for p in bank.pointers):
            raise ValueError("inconsistent source order")
        # Own the compact state, independent of subsequent changes to the caller's bank.
        codes = bank.table.codes.copy()
        center = bank.center.copy()
        signs = bank.table.signs.copy()
        census = bank._binding.pin.payload.source_obs
        if set(layout) != set(census):
            raise ValueError("expected all active sources")
        hashes = {k: v["content_sha256"] for k, v in census.items()}
        bank._binding.validate()
        self._binding = bank._binding
        self._hashes = hashes
        self._live = bank.live
        self._layout, self._codes = layout, codes
        self._center, self._signs = center, signs
        if refit:
            self._contributors = {} if bank.live else layout

    def refresh(self, atlas, data, *, refit=False):
        return self._refresh(atlas, data, refit=refit, delta=False)

    def refresh_delta(self, atlas, changes):
        """Supply only new and edited source bytes. Infer withdrawals from the active census."""
        return self._refresh(atlas, changes, refit=False, delta=True)

    def _refresh(self, atlas, data, *, refit, delta):
        with self._lock:
            if atlas._publication is not self._publication:
                raise ValueError("different Atlas publication")
            if delta:
                if self._postings is None:
                    raise ValueError("initialize with index_sources before maintenance")
                binding = _embedding_binding(atlas, self._directory)
                checked = dict(data)
            else:
                binding, checked, _ = _ranking_sources(atlas, self._directory, data, False, False)
            pointers = _embedding_pointers(binding)
            layout = _layout(pointers)
            if not layout:
                raise ValueError("expected at least one indexed source")
            if refit or (self._rows is None and any(
                    layout.get(k) != v for k, v in self._contributors.items())):
                if delta:
                    raise ValueError("center contributors changed, use refresh with all current sources")
                mode = "live" if self._live else "bits"
                prepared = prepare(atlas, self._directory, checked, self._docs)
                bank = SourceMap(prepared, mode)
                postings = HeadingPostings().update(checked, layout) if self._postings else None
                binding.validate()
                self._remember(bank, layout, True)
                if self._rows is not None:
                    self._rows = prepared[2]
                self._postings = postings
                return bank, UpdateWork(len(layout), 0, len(pointers), True)

            old = {s: i for i, s in enumerate(self._layout)}
            fresh = {s for s, spans in layout.items() if self._layout.get(s) != spans}
            if delta:
                census = binding.pin.payload.source_obs
                if set(layout) != set(census) or any(
                        self._hashes[k] != census[k].get("content_sha256") for k in layout if k not in fresh):
                    raise ValueError("inconsistent active census")
                verify(checked, fresh, layout, census)
                binding.validate()
            selected = [p for p in pointers if p.source_id in fresh]
            previous = self._codes if self._rows is None else self._rows
            updated = np.empty((len(layout), previous.shape[1]), dtype=previous.dtype)
            for i, s in enumerate(layout):
                if s not in fresh:
                    updated[i] = previous[old[s]]
            if selected:
                texts = [checked[p.source_id][p.byte_start:p.byte_end].decode() for p in selected]
                values = unit(self._docs(texts))
                if values.shape != (len(selected), 4096):
                    raise ValueError("expected one 8B row per changed span")
                starts = [i for i, p in enumerate(selected) if p.byte_start == 0]
                rows = unit(np.add.reduceat(values, starts, axis=0))
                if self._rows is None:
                    transformed = rotate(rows if self._live else unit(rows - self._center), self._signs)
                    rows = np.packbits(transformed >= 0, axis=1)
                updated[[i for i, s in enumerate(layout) if s in fresh]] = rows
            first = [i for i, p in enumerate(pointers) if p.byte_start == 0]
            postings = None
            if self._postings is not None:
                postings = self._postings.update({k: checked[k] for k in fresh}, layout)
                links = postings.links(layout)
            else:
                links = compile_mentions(pointers, checked)[first][:, first].tocsr()
            if self._rows is not None:
                heads = tuple(pointers[i] for i in first)
                bank = SourceMap((binding, heads, updated, links))
                self._remember(bank, layout, True)
                self._rows = updated
                self._postings = postings
                return bank, UpdateWork(len(layout), len(layout) - len(fresh), len(selected), True)
            codes = updated
            bank = SourceMap.__new__(SourceMap)
            bank._binding = binding
            bank.pointers = tuple(pointers[i] for i in first)
            bank.center = self._center.copy()
            bank.live = self._live
            bank.table = BinaryRows.__new__(BinaryRows)
            bank.table.signs = self._signs.copy()
            bank.table.codes = codes
            bank.table.tensor_bytes = codes.nbytes + bank.table.signs.nbytes
            bank._attach(links)
            self._remember(bank, layout, False)
            self._postings = postings
            return bank, UpdateWork(len(layout), len(layout) - len(fresh), len(selected), False)
