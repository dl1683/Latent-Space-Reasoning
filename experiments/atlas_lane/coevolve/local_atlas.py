"""Pin-bound offline materialization and local Atlas map readout."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import fields
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path

import numpy as np

from ..atlas.safety import check_text_safe, checked_path
from .model import (State, Weights, contextual_inputs, encode, neighbors, score,
                    search_terms, terms_for_spans, unit_norm)

ENCODER = "nomic_isolated"


def digest(path):
    with checked_path(path, must_exist=True).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def active_rows(atlas):
    h = atlas.hierarchy
    return np.flatnonzero(h.doc_active[atlas.unit_doc_idx] & ~h.doc_excluded[atlas.unit_doc_idx])


@contextmanager
def verified_npz(path, expected_sha):
    with checked_path(path, must_exist=True).open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError("Local atlas numeric artifact digest mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as arrays:
            yield arrays


def load_weights(path, expected_sha):
    with verified_npz(path, expected_sha) as arrays:
        return Weights(**{f.name: arrays[f.name] for f in fields(Weights)})


def materialize(atlas, weights, destination):
    """Build a new companion artifact for a verified Atlas pin. Call offline."""
    if atlas.encoder_name != ENCODER or atlas.bank_isolated is None:
        raise ValueError("The WSP donor coordinates require the isolated Nomic vector bank")
    rows = active_rows(atlas)
    if not len(rows):
        raise ValueError("Cannot materialize an empty active snapshot")
    docs, starts, ends = (array[rows] for array in
                         (atlas.unit_doc_idx, atlas.unit_start_byte, atlas.unit_end_byte))
    vectors = unit_norm(atlas.bank_isolated.take_rows(rows))
    if vectors.shape[1] != weights.state.shape[0]:
        raise ValueError("Incompatible weight dimension")
    envelopes = atlas.envelopes
    pointers = [atlas._format_pointer_uri(envelopes[doc].doc_id, int(start), int(end))
                for doc, start, end in zip(docs, starts, ends, strict=True)]
    if len(set(pointers)) != len(pointers):
        raise ValueError("Duplicate source occurrence")
    keys = np.asarray([sha256(pointer.encode()).hexdigest() for pointer in pointers])
    adjacency = neighbors(docs, starts, keys)
    related = encode(contextual_inputs(vectors, adjacency), weights)

    def spans():
        current, raw = None, b""
        for doc, start, end in zip(docs, starts, ends, strict=True):
            if doc != current:
                raw = atlas.open(envelopes[doc].doc_id, pin=atlas.pin).text.encode("utf-8")
                current = doc
            yield raw[start:end].decode("utf-8")

    registry = terms_for_spans(spans())
    destination = checked_path(Path(destination), must_exist=False)
    destination.mkdir(parents=True, exist_ok=False)
    state_path = destination / "state.npz"
    with state_path.open("xb") as stream:
        np.savez(stream, units=vectors, related=related, rows=rows, keys=keys, adjacent=adjacency,
                 **{f.name: getattr(weights, f.name) for f in fields(Weights)})
    manifest = dict(format=1, pin=atlas.pin, corpus=atlas.corpus_id, encoder=atlas.encoder_name,
                    sha256=digest(state_path), terms=registry, pointers=pointers)
    draft = destination / "snapshot.pending.json"
    with draft.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, separators=(",", ":"), ensure_ascii=False)
    os.replace(draft, destination / "snapshot.json")
    return digest(destination / "snapshot.json")


class LocalReader:
    def __init__(self, atlas, directory, expected_manifest_sha):
        directory = checked_path(Path(directory), must_exist=True)
        manifest_path = directory / "snapshot.json"
        data = checked_path(manifest_path, must_exist=True).read_bytes()
        if sha256(data).hexdigest() != expected_manifest_sha:
            raise ValueError("Local atlas manifest digest mismatch")
        manifest = json.loads(data)
        if (manifest["format"], manifest["corpus"], manifest["pin"], manifest["encoder"]) != (
                1, atlas.corpus_id, atlas.pin, ENCODER) or atlas.encoder_name != ENCODER:
            raise ValueError("Local state and Atlas source pin differ")
        path = directory / "state.npz"
        with verified_npz(path, manifest["sha256"]) as arrays:
            rows = arrays["rows"]
            self.state = State(arrays["units"], arrays["related"], arrays["keys"])
            self.adjacent = arrays["adjacent"]
            self.weights = Weights(**{f.name: arrays[f.name] for f in fields(Weights)})
        if not np.array_equal(rows, active_rows(atlas)):
            raise ValueError("Local state no longer covers the active rows")
        self.pointers, self.registry = manifest["pointers"], manifest["terms"]
        if len(self.pointers) != len(rows) or len(self.registry) != len(rows):
            raise ValueError("Local state and readout roster differ")
        self.atlas = atlas

    def map(self, phrasings, k=6):
        """Route alternative phrasings, merge unique pointers, and return local navigation."""
        phrasings = list(dict.fromkeys(phrase.strip() for phrase in phrasings if phrase.strip()))
        if not 1 <= len(phrasings) <= 4 or not 1 <= k <= 16:
            raise ValueError("Use 1–4 distinct phrasings and 1–16 regions")
        for phrase in phrasings:
            check_text_safe(phrase, label="local atlas query")
        queries = unit_norm(self.atlas.encoder.encode_queries(phrasings))
        votes = np.zeros(len(self.pointers), dtype=float)
        for query in queries:
            logits = score(query, self.state, self.weights)
            rank = np.lexsort((self.state.keys, -logits))
            votes[rank] += 1 / (61 + np.arange(len(rank)))
        order = np.lexsort((self.state.keys, -votes))[:k]
        regions = [dict(pointer=self.pointers[row], rank_score=float(votes[row]),
                        neighbors=[self.pointers[i] for i in self.adjacent[row] if i >= 0])
                   for row in order]
        terms = search_terms(unit_norm(queries.mean(axis=0)), self.state, self.weights,
                             self.registry, order)
        return dict(version_pin=self.atlas.pin, regions=regions, corpus_terms=terms,
                    authority="uncertain, verify", bytes_read_from_text=0)
