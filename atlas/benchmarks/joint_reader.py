"""Opt-in whole-source joint retrieval for a host with versioned range reads."""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np

from atlas.benchmarks.embedding_engine_selection import expand, replan
from atlas.benchmarks.embedding_mentions import compile_mentions
from atlas.benchmarks.portable_directory import Directory, build_additive
from atlas.benchmarks.portable_read_session import ReadSession
from atlas.benchmarks.portable_residual import Refinement, export


@dataclass(frozen=True)
class Source:
    source_id: str
    source_version: str
    byte_start: int
    byte_end: int
    sha256: str

    @classmethod
    def copy(cls, p):
        return cls(p.source_id, p.source_version, p.byte_start, p.byte_end, p.sha256)


class JointReader:
    """Build once from trusted source-keyed vectors. Rebuild after any update."""

    def __init__(self, snapshot, pointers, bodies, vectors, *, phrase_links=False):
        self._sources = tuple(map(Source.copy, pointers))
        keys = [p.source_id for p in self._sources]
        if (not isinstance(snapshot, str) or not snapshot or not keys
                or len(set(keys)) != len(keys) or set(keys) != set(bodies)
                or set(keys) != set(vectors)
                or any(p.byte_start != 0 or type(p.byte_end) is not int or p.byte_end <= 0
                       or not isinstance(p.source_version, str) or not p.source_version
                       for p in self._sources)):
            raise ValueError("expected one versioned whole-source pointer per key")
        self._snapshot = snapshot
        self._positions = {k: i for i, k in enumerate(keys)}
        self._sizes = tuple(p.byte_end for p in self._sources)
        self._links = compile_mentions(self._sources, bodies)
        rows = np.stack([vectors[k] for k in keys]).astype(np.float32, copy=False)
        manifest = [(p.source_id, p.source_version, p.sha256) for p in self._sources]
        digest = sha256(json.dumps([snapshot, manifest]).encode())
        digest.update(rows.tobytes())
        pin = digest.hexdigest()
        raw, receipt = build_additive(rows, self._links, row_keys=keys, bank_digest=pin, fixed=True)
        self._directory = Directory(raw, digest=receipt, bank_digest=pin)
        blob, receipt = export(self._directory, rows, bank_digest=pin, residual=False)
        self._store = Refinement(self._directory, blob, digest=receipt)
        self._phrases = None
        if phrase_links:
            from atlas.benchmarks.embedding_phrase_route import PhraseRoute
            from atlas.benchmarks.portable_pointers import Pointers, build

            graph = PhraseRoute([bodies[k] for k in keys])
            packed, receipt = build(graph, bank_digest=pin,
                                    source_digests=[p.sha256 for p in self._sources])
            self._phrases = Pointers(packed, digest=receipt, bank_digest=pin, count=len(keys))

    def plan(self, snapshot, query, proposals=(), *, calls=8, max_bytes=4096, follow=False):
        """Return immutable source pointers. No document fetch or label input."""
        if snapshot != self._snapshot:
            raise ValueError("snapshot changed")
        if type(calls) is not int or type(max_bytes) is not int or not (
                0 <= calls <= 8 and 0 <= max_bytes <= 4096):
            raise ValueError("invalid caps")
        order = []
        for p in proposals:
            i = self._positions.get(p.source_id)
            if i is None or Source.copy(p) != self._sources[i] or i in order or len(order) >= 128:
                raise ValueError("unknown, stale, duplicate or excess proposal")
            order.append(i)
        if follow and self._phrases is None:
            raise ValueError("build with phrase_links=True to follow related sources")
        if not calls or not max_bytes:
            return ()
        directory, sizes = self._directory, self._sizes
        pool = directory.route(query, self._store.gather, search=order)
        baseline = directory.plan(pool, sizes, limit=calls, max_bytes=max_bytes)
        chosen = baseline
        if order and baseline:
            primary = directory.plan(pool, sizes, limit=len(pool), max_bytes=sum(sizes[i] for i in pool))
            chosen = replan(primary, expand(order, self._links), sizes, baseline)
        if follow:
            chosen = self._phrases.extend(chosen, sizes)
        return tuple(self._sources[i] for i in chosen)

    def read(self, snapshot, query, fetch, proposals=(), *, calls=8, max_bytes=4096, follow=False):
        """Fetch only planned ranges. Host must enforce snapshot and source version."""
        plan = self.plan(snapshot, query, proposals, calls=calls, max_bytes=max_bytes, follow=follow)
        session = ReadSession(snapshot, fetch, calls=calls, max_bytes=max_bytes)
        result = []
        for p in plan:
            candidate = dict(id=p.source_id, bytes=p.byte_end, sha256=p.sha256)
            verified = session.read(candidate, [p])
            if verified is None:
                raise RuntimeError("plan exceeded session limits")
            result.append((p, verified[1]))
        return tuple(result)
