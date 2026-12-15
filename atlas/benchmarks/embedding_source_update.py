"""Refresh a compact source map using only live one-bit rows and a fixed center.

Construct SourceMapUpdater(bank, docs) before Atlas maintenance, with the
same deterministic 8B document encoder used to build or restore bank.
After each atlas.maintain(..., persist_dir=directory) call:

    bank, work = updater.refresh(atlas, all_current_sources)

The existing bank is fenced by Atlas when maintenance changes generation.
Publish the returned bank only after success. On failure retry with current
sources. Treat all inputs as private. Retire old artifacts separately.

Freeze the center while its original contributors are unchanged. Score
new or edited additions against that center. An edit or withdrawal affecting
a contributor forces a full refit to prevent retired content from affecting
new rankings. On restart, restore the binary SourceMap first and conservatively
treat all then-current sources as contributors. Do not reuse an updater
across authorization, encoder or preprocessing changes. Link compilation
still scans all verified text, since a new heading can create or invalidate
links in old documents. No incremental lexical repair or constant-time claim.
"""
from threading import Lock
from typing import NamedTuple

import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_mentions import compile_mentions
from atlas.benchmarks.embedding_source_map import BinaryRows, SourceMap, prepare, rotate
from atlas.benchmarks.native_session import _embedding_pointers, _ranking_sources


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
    def __init__(self, bank, docs):
        bank._binding.validate()
        if not isinstance(bank.table, BinaryRows):
            raise ValueError("expected a binary map")
        self._lock = Lock()
        self._directory = bank._binding.directory
        self._publication = bank._binding.publication
        self._docs = docs
        self._remember(bank, _layout(_embedding_pointers(bank._binding)), True)

    def _remember(self, bank, layout, refit):
        if tuple(layout) != tuple(p.source_id for p in bank.pointers):
            raise ValueError("inconsistent source order")
        # Own the compact state, independent of subsequent changes to the caller's bank.
        codes = bank.table.codes.copy()
        center = bank.center.copy()
        signs = bank.table.signs.copy()
        bank._binding.validate()
        self._layout, self._codes = layout, codes
        self._center, self._signs = center, signs
        if refit:
            self._contributors = layout

    def refresh(self, atlas, data, *, refit=False):
        with self._lock:
            if atlas._publication is not self._publication:
                raise ValueError("different Atlas publication")
            binding, checked, _ = _ranking_sources(atlas, self._directory, data, False, False)
            pointers = _embedding_pointers(binding)
            layout = _layout(pointers)
            if refit or any(layout.get(k) != v for k, v in self._contributors.items()):
                bank = SourceMap(prepare(atlas, self._directory, checked, self._docs))
                binding.validate()
                self._remember(bank, layout, True)
                return bank, UpdateWork(len(layout), 0, len(pointers), True)

            old = {s: i for i, s in enumerate(self._layout)}
            fresh = {s for s, spans in layout.items() if self._layout.get(s) != spans}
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
                transformed = rotate(unit(rows - self._center), self._signs)
                codes[[i for i, s in enumerate(layout) if s in fresh]] = np.packbits(transformed >= 0, axis=1)
            first = [i for i, p in enumerate(pointers) if p.byte_start == 0]
            links = compile_mentions(pointers, checked)[first][:, first].tocsr()
            bank = SourceMap.__new__(SourceMap)
            bank._binding = binding
            bank.pointers = tuple(pointers[i] for i in first)
            bank.center = self._center.copy()
            bank.table = BinaryRows.__new__(BinaryRows)
            bank.table.signs = self._signs.copy()
            bank.table.codes = codes
            bank.table.tensor_bytes = codes.nbytes + bank.table.signs.nbytes
            bank._attach(links)
            self._remember(bank, layout, False)
            return bank, UpdateWork(len(layout), len(layout) - len(fresh), len(selected), False)
