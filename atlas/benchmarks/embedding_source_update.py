"""Refresh a compact source map with a fixed or zero center.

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
the full corpus. The optional posting index is sensitive writer state.
"""
from threading import Lock
from typing import NamedTuple

import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_mentions import compile_mentions
from atlas.benchmarks.embedding_source_map import BinaryRows, SourceMap, prepare, rotate
from atlas.benchmarks.native_session import _embedding_binding, _embedding_pointers, _ranking_sources
from atlas.benchmarks.embedding_heading_postings import HeadingPostings, verify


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
    def __init__(self, bank, docs, *, index_sources=None):
        bank._binding.validate()
        if not isinstance(bank.table, BinaryRows):
            raise ValueError("expected a binary map")
        self._lock = Lock()
        self._directory = bank._binding.directory
        self._publication = bank._binding.publication
        self._docs = docs
        self._remember(bank, _layout(_embedding_pointers(bank._binding)), True)
        self._postings = None
        if index_sources is not None:
            verify(index_sources, self._layout, self._layout, bank._binding.pin.payload.source_obs)
            self._postings = HeadingPostings().update(index_sources, self._layout)
            bank._binding.validate()

    @property
    def posting_bytes(self):
        return self._postings.nbytes if self._postings is not None else 0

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
            if refit or any(layout.get(k) != v for k, v in self._contributors.items()):
                if delta:
                    raise ValueError("center contributors changed, use refresh with all current sources")
                mode = "live" if self._live else "bits"
                bank = SourceMap(prepare(atlas, self._directory, checked, self._docs), mode)
                postings = HeadingPostings().update(checked, layout) if self._postings else None
                binding.validate()
                self._remember(bank, layout, True)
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
            codes = np.empty((len(layout), self._codes.shape[1]), dtype=np.uint8)
            for i, s in enumerate(layout):
                if s not in fresh:
                    codes[i] = self._codes[old[s]]
            if selected:
                texts = [checked[p.source_id][p.byte_start:p.byte_end].decode() for p in selected]
                values = unit(self._docs(texts))
                if values.shape != (len(selected), 4096):
                    raise ValueError("expected one 8B row per changed span")
                starts = [i for i, p in enumerate(selected) if p.byte_start == 0]
                rows = unit(np.add.reduceat(values, starts, axis=0))
                transformed = rotate(rows if self._live else unit(rows - self._center), self._signs)
                codes[[i for i, s in enumerate(layout) if s in fresh]] = np.packbits(transformed >= 0, axis=1)
            first = [i for i, p in enumerate(pointers) if p.byte_start == 0]
            postings = None
            if self._postings is not None:
                postings = self._postings.update({k: checked[k] for k in fresh}, layout)
                links = postings.links(layout)
            else:
                links = compile_mentions(pointers, checked)[first][:, first].tocsr()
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
