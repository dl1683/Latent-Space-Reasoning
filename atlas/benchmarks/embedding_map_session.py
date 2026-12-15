"""Local harness entry point for a bound 8B corpus map. See embedding_map_session.md."""
from dataclasses import dataclass, field
from io import BytesIO
import json
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from atlas.benchmarks.embedding_map_preview import Preview
from atlas.benchmarks.embedding_mentions import MentionIndex
from atlas.benchmarks.embedding_snapshot import _receipt
from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex, span_stats
from atlas.benchmarks.native_session import _embedding_pointers


_SEARCH_HEADER = b"atlas-local-search-v1\0"


class LocalSearch:
    """Build the two-pass and heading companion once, using only active spans."""

    def __init__(self, bank, sources, *, retain_stats=False):
        if type(retain_stats) is not bool:
            raise TypeError("expected boolean retain_stats")
        binding = bank._binding
        binding.validate()
        if set(sources) != set(binding.pin.payload.source_obs):
            raise ValueError("expected complete active source census")
        snapshot = binding.pin.payload
        active = (snapshot.pointers[int(uid)] for uid in snapshot.active_ids)
        self._stats = None
        if retain_stats:
            from atlas.benchmarks.embedding_source_update import _layout
            from atlas.benchmarks.embedding_heading_postings import verify

            pointers = _embedding_pointers(binding)
            layout = _layout(pointers)
            verify(sources, layout, layout, snapshot.source_obs)
            self._stats = {p: span_stats(sources[p.source_id][p.byte_start:p.byte_end]) for p in pointers}
            index = NavigationIndex(FollowIndex.from_stats(active, self._stats.__getitem__))
        else:
            index = NavigationIndex(FollowIndex(active, sources))
        self._mentions = MentionIndex(SimpleNamespace(
            pointers=index.pointers, pos={p: i for i, p in enumerate(index.pointers)},
            rank=SimpleNamespace(_binding=binding)), sources)
        self._binding = binding
        self._index = index
        binding.validate()

    def refresh_delta(self, bank, changes):
        """Produce a new companion for a refreshed map using changed source bytes only."""
        from atlas.benchmarks.embedding_heading_postings import verify
        from atlas.benchmarks.embedding_source_update import _layout

        if self._stats is None:
            raise ValueError("initialize with retain_stats=True before maintenance")
        binding = bank._binding
        binding.validate()
        if self._binding.publication is not binding.publication:
            raise ValueError("different Atlas publication")
        pointers = _embedding_pointers(binding)
        layout = _layout(pointers)
        old = _layout(self._index.pointers)
        fresh = {s for s in layout if layout[s] != old.get(s)}
        snapshot = binding.pin.payload
        prior = self._binding.pin.payload.source_obs
        if set(layout) != set(snapshot.source_obs) or any(
                snapshot.source_obs[s]["content_sha256"] != prior[s]["content_sha256"]
                for s in layout if s not in fresh):
            raise ValueError("inconsistent active census")
        changes = dict(changes)
        verify(changes, fresh, layout, snapshot.source_obs)
        previous = {(p.source_id, p.byte_start): row for p, row in self._stats.items()}
        return self._refresh_stats(bank, pointers, changes, previous)

    @classmethod
    def _refresh_stats(cls, bank, pointers, changes, previous):
        """Recompute global weights from verified changes and reusable statistics."""
        binding = bank._binding
        binding.validate()
        snapshot = binding.pin.payload
        stats = {p: (span_stats(changes[p.source_id][p.byte_start:p.byte_end])
                     if p.source_id in changes else previous[p.source_id, p.byte_start]) for p in pointers}
        active = (snapshot.pointers[int(uid)] for uid in snapshot.active_ids)
        index = NavigationIndex(FollowIndex.from_stats(active, stats.__getitem__))
        # Whole-body mentions apply to every span of the referring source.
        # Each destination is the opening span of the named source.
        owners = [bank._source_pos[p.source_id] for p in pointers]
        starts = np.asarray([i for i, p in enumerate(pointers) if p.byte_start == 0])
        edges = bank.mentions.links[owners].tocoo()
        links = csr_matrix((edges.data, (edges.row, starts[edges.col])), shape=(len(pointers),) * 2)
        return cls._compiled(binding, index, links, stats)

    def export(self, *, runtime_sha256, include_stats=False):
        """Private term vocabulary and postings. Trust the receipt independently."""
        if type(include_stats) is not bool:
            raise TypeError("expected boolean include_stats")
        self._binding.validate()
        index = self._index
        if index.pointers != _embedding_pointers(self._binding):
            raise ValueError("unexpected search pointer order")
        vocab = json.dumps(sorted(index.vocab, key=index.vocab.get), ensure_ascii=False).encode()
        bm, early, links = index.lexical, index.early, self._mentions.links
        if (not np.array_equal(bm.indptr, early.indptr)
                or not np.array_equal(bm.indices, early.indices)):
            raise ValueError("inconsistent search posting order")
        extra = {}
        if include_stats:
            if self._stats is None:
                raise ValueError("no writer statistics available")
            raw = json.dumps([self._stats[p] for p in index.pointers],
                             ensure_ascii=False, separators=(",", ":")).encode()
            extra["stats"] = np.frombuffer(raw, dtype=np.uint8)
        stream = BytesIO()
        np.savez_compressed(stream, vocab=np.frombuffer(vocab, dtype=np.uint8),
                            rows=bm.indptr, columns=bm.indices, weights=bm.data,
                            early=early.data, dest=index.dest, link_rows=links.indptr,
                            targets=links.indices, links=links.data, **extra)
        blob = _SEARCH_HEADER + stream.getvalue()
        receipt = _receipt(blob, self._binding.digest, runtime_sha256)
        self._binding.validate()
        return blob, receipt

    @classmethod
    def restore(cls, bank, blob, *, receipt, runtime_sha256):
        """Rebind search to an active map without opening the original corpus."""
        binding = bank._binding
        binding.validate()
        if (type(blob) is not bytes or not blob.startswith(_SEARCH_HEADER)
                or _receipt(blob, binding.digest, runtime_sha256) != receipt):
            raise ValueError("search receipt mismatch")
        pointers = _embedding_pointers(binding)
        n = len(pointers)
        with np.load(BytesIO(blob[len(_SEARCH_HEADER):]), allow_pickle=False) as arrays:
            words = json.loads(arrays["vocab"].tobytes().decode())
            if (not isinstance(words, list) or not words or not all(isinstance(w, str) and w for w in words)
                    or len(set(words)) != len(words)):
                raise ValueError("invalid search vocabulary")
            vocab = {word: i for i, word in enumerate(words)}
            dest = arrays["dest"]
            if (dest.shape != (n,) or dest.dtype.kind not in "iu"
                    or (dest < 0).any() or (dest > n).any()):
                raise ValueError("invalid search destinations")

            def matrix(values, columns, rows, width):
                x = csr_matrix((arrays[values], arrays[columns], arrays[rows]), shape=(n, width))
                x.check_format(full_check=True)
                if not np.isfinite(x.data).all() or (x.data <= 0).any():
                    raise ValueError("invalid search weights")
                return x

            lexical = matrix("weights", "columns", "rows", len(words))
            early = matrix("early", "columns", "rows", len(words))
            links = matrix("links", "targets", "link_rows", n)
            stats = None
            if "stats" in arrays:
                rows = json.loads(arrays["stats"].tobytes().decode())
                stats = dict(zip(pointers, rows, strict=True))
        index = NavigationIndex.from_compiled(pointers, vocab, lexical, early, dest)
        return cls._compiled(binding, index, links, stats)

    @classmethod
    def _compiled(cls, binding, index, links, stats):
        pointers = index.pointers
        obj = cls.__new__(cls)
        obj._binding = binding
        obj._index = index
        obj._stats = stats
        obj._mentions = MentionIndex.from_compiled(SimpleNamespace(
            pointers=pointers, pos={p: i for i, p in enumerate(pointers)},
            rank=SimpleNamespace(_binding=binding)), links)
        binding.validate()
        return obj

    def two_pass(self, question, *, max_calls=8, max_bytes=3072):
        self._binding.validate()
        order = self._index.shortlist(question, max_bytes, "two_pass", False, max_opens=max_calls)
        self._binding.validate()
        return order

    def rankings(self, question):
        self._binding.validate()
        index = self._index
        lexical = index.shortlist(question, 16384, "bm25", False, max_opens=16)
        order = index.shortlist(question, 8192, "two_pass", False, max_opens=8, ranked=lexical)
        extra = self._mentions.propose(order[:4]) if len(order) >= 4 else ()
        linked = tuple(dict.fromkeys((*order[:4], *extra, *order[4:], *lexical)))
        self._binding.validate()
        return lexical, linked

    def __call__(self, question):
        return self.rankings(question)[1]


@dataclass(frozen=True)
class Request:
    """Keep the original question attached to its immutable read plan."""
    question: str = field(repr=False)
    preview: Preview = field(repr=False)

    def describe(self):
        return self.preview.describe()

    def allocate(self, score):
        """Keep the first read and allocate the remaining budget using local reader scores."""
        from atlas.benchmarks.embedding_budget_plan import allocate

        return allocate(self, score)

    def allocate_joint(self, bank, score=None):
        """Condition span values on previously planned reads using the binary source map."""
        from atlas.benchmarks.embedding_set_plan import plan

        values = None
        if score is not None:
            report = self.describe()
            if report["planned_calls"]:
                values = tuple(score(self.question, tuple(report["candidates"])))
            else:
                values = (0.,) * len(report["candidates"])
        return plan(bank, self, values=values)

    def read(self, ledger, *, stream=False, stop=None):
        return self.preview.read(ledger, self.question, stream=stream, stop=stop)

    def navigate(self, ledger, select, *, stream=False, stop=None):
        """Select the next scheduled pointer after each verified read, keeping the lead."""
        from atlas.benchmarks.verified_opens import read_ranked

        if not callable(select) or (stop is not None and not callable(stop)):
            raise TypeError("expected a selector and optional stopping rule")
        validate = self.preview._validator(ledger)
        report = self.describe()
        scheduled = tuple(row[0] for row, meta in zip(self.preview._details, report["candidates"], strict=True)
                          if meta["read"] is not None)
        opened = ()

        def usage():
            return ledger.calls, ledger.verified, ledger.bytes_read, ledger.max_calls, ledger.max_bytes

        def observe(pairs):
            nonlocal opened
            opened = pairs
            if stop is None:
                return False
            before = usage()
            done = stop(pairs)
            if usage() != before:
                raise RuntimeError("stopping rule changed the ledger")
            return done

        def rank(question):
            pending = list(scheduled)
            while pending:
                index = 0
                if opened and len(pending) > 1:
                    before = usage()
                    selected = select(question, opened, tuple(pending))
                    validate()
                    if before != usage():
                        raise RuntimeError("selector changed the ledger")
                    if selected is not None:
                        if selected not in pending:
                            raise ValueError("selector must choose a remaining scheduled pointer")
                        index = pending.index(selected)
                yield pending.pop(index)

        return read_ranked(ledger, self.question, rank, stop=observe, stream=stream, validate=validate)

    def record(self, ledger, *, replan=None, stop=None):
        return self.preview.record(ledger, self.question, replan=replan, stop=stop)


class MapSession:
    """Supply local encode_query(text) and optionally search(text) returning Atlas pointers."""

    def __init__(self, bank, encode_query, *, search=None):
        if not callable(encode_query) or (search is not None and not callable(search)):
            raise TypeError("expected callable encoder and optional search")
        if isinstance(search, LocalSearch) and search._binding is not bank._binding:
            raise ValueError("build local search against this map")
        bank._binding.validate()
        self._bank = bank
        self._encode_query = encode_query
        self._search = search

    def survey(self, topics):
        """Compare free-form topics across the whole map without search or verified reads."""
        from atlas.benchmarks.embedding_survey import Survey

        return Survey(self._bank, self._encode_query, topics)

    def plan(self, question, *, max_calls=8, max_bytes=3072, search_only=False):
        """With search_only, preserve the search order and bypass all dense scoring."""
        return self._plan(question, max_calls, max_bytes, search_only)[0]

    def plan_with_overview(self, question, view, *, limit=8, max_calls=8, max_bytes=3072):
        """Return the unchanged request and a private regional guide using one encoding."""
        if view._regions._bank is not self._bank:
            raise ValueError("expected region terms from this map")
        request, vector = self._plan(question, max_calls, max_bytes, False)
        guide = view.describe(question, vector, limit=limit)
        planned = {row["read"]: self._bank._source_pos[row["pointer"]["source_id"]]
                   for row in request.describe()["candidates"] if row["read"] is not None}
        outside = set(planned)
        for row in guide["regions"]:
            i = row["region"]
            group = view._regions._groups[i]
            row["planned_reads"] = [k for k, pos in planned.items() if pos in group]
            outside.difference_update(row["planned_reads"])
            row["example"] = self._bank.pointers[group[0]].to_dict()
            row["terms"] = [term for term, _ in view._regions._cues[i]]
        guide["outside_reads"] = sorted(outside)
        self._bank._binding.validate()
        return request, guide

    def record_after_two(self, question, ledger, *, stop=None, linked_second=False):
        """Experimental protected third-source promotion with one query encoding."""
        from atlas.benchmarks.embedding_two_leads import after_two, linked_order

        if type(linked_second) is not bool:
            raise TypeError("expected boolean linked_second")
        request, vector = self._plan(question, ledger.max_calls, ledger.max_bytes, False)
        if linked_second:
            request = linked_order(self._bank, request, vector)
        callback = after_two(self._bank, request, vector)
        return request.record(ledger, replan=callback, stop=stop)

    def read_fourth(self, question, ledger, *, stop=None):
        """Opt in to the combined reader plus an unpaired heading choice on read four."""
        from atlas.benchmarks.embedding_fourth import read

        request, vector = self._plan(question, ledger.max_calls, ledger.max_bytes, False)
        return read(self._bank, request, vector, ledger, stop=stop)

    def _plan(self, question, max_calls, max_bytes, search_only):
        if type(search_only) is not bool:
            raise TypeError("expected boolean search_only")
        if search_only and self._search is None:
            raise ValueError("search_only requires a search callback")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("expected a nonempty question")
        if any(type(n) is not int or n < 0 for n in (max_calls, max_bytes)):
            raise ValueError("expected nonnegative integer limits")
        self._bank._binding.validate()
        order = None if self._search is None else tuple(self._search(question))
        self._bank._binding.validate()
        if search_only:
            pointers = self._bank._search_pointers(order)
            details = tuple((p, None, None, i, (), None, ()) for i, p in enumerate(pointers, 1))
            return Request(question, Preview(max_calls, max_bytes, self._bank._binding, details)), None
        vector = self._encode_query(question)
        plan = self._bank.preview(vector, max_calls=max_calls, max_bytes=max_bytes,
                                  search_order=order, rerank_links=order is not None)
        return Request(question, plan), vector
