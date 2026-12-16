"""Standard-library host helper for one pinned, serial read session."""
from hashlib import sha256


class ReadSession:
    """Use a trusted manifest and a host range callback locked to the active snapshot."""

    def __init__(self, snapshot, fetch, *, calls=8, max_bytes=4096, core_pin=None):
        if (not isinstance(snapshot, str) or not snapshot or not callable(fetch)
                or type(calls) is not int or calls < 0 or type(max_bytes) is not int or max_bytes < 0):
            raise ValueError("invalid read session")
        # The host must bind the portable snapshot and source-ID namespace to
        # this exact core generation before any reads. Never relabel old receipts.
        if core_pin is not None and (
                not isinstance(core_pin, tuple) or len(core_pin) != 2
                or any(type(v) is not int or v < 0 for v in core_pin) or calls > 16):
            raise ValueError("invalid core generation or receipt limit")
        self._core_pin, self._core_receipts = core_pin, []
        self._snapshot, self._fetch = snapshot, fetch
        self._limit, self._budget = calls, max_bytes
        self._manifest, self._spans, self._parts, self._completed = {}, {}, {}, []
        self.calls = self.spent = 0

    @property
    def opened(self):
        """Whole-source receipts in completion order, ready for portable_remaining.Reader."""
        return [dict(r) for r in self._completed]

    @property
    def core_opened(self):
        """Verified range receipts in read order for core Atlas.orient(opened=...).

        Requires an explicitly host-bound core_pin=(epoch_id, data_version).
        A successful range may be followed immediately by its zero-based index;
        unlike opened, this does not require reading an entire source.
        The host must use the core snapshot's exact source IDs and partition.
        """
        if self._core_pin is None:
            raise ValueError("core generation was not bound at session creation")
        return [dict(r, chunk_sha256s=list(r["chunk_sha256s"])) for r in self._core_receipts]

    @property
    def remaining_calls(self):
        """Read calls still available in this pinned session."""
        return max(0, self._limit - self.calls)

    @property
    def remaining_bytes(self):
        """Source bytes still available in this pinned session."""
        return max(0, self._budget - self.spent)

    def read(self, candidate, spans, *, start=None, max_range=None):
        """Read one unseen run of touching/overlapping units; partial span sets are allowed.

        ``spans`` may grow as the pinned Atlas offers more units. ``start`` selects a
        span boundary. A core-bound session emits one exact receipt per verified span.
        """
        key, size, digest = candidate["id"], candidate["bytes"], candidate["sha256"]
        if (not isinstance(key, str) or not key or type(size) is not int or size <= 0
                or not isinstance(digest, str) or len(digest) != 64
                or (start is not None and type(start) is not int)
                or (max_range is not None and (type(max_range) is not int or max_range < 1))):
            raise ValueError("invalid read request")
        records = []
        version = None
        for span in spans:
            if (span.source_id != key or not isinstance(span.source_version, str)
                    or not span.source_version or version not in (None, span.source_version)
                    or type(span.byte_start) is not int or type(span.byte_end) is not int
                    or not 0 <= span.byte_start < span.byte_end <= size
                    or not isinstance(span.sha256, str) or len(span.sha256) != 64):
                raise ValueError("invalid source spans")
            try:
                int(span.sha256, 16)
            except ValueError as exc:
                raise ValueError("invalid span digest") from exc
            if self._core_pin is not None and (
                    getattr(span, "epoch_id", None) != self._core_pin[0]
                    or getattr(span, "data_version", None) != self._core_pin[1]
                    or span.source_version != digest[:16]):
                raise ValueError("span does not match the bound core generation or source version")
            version = span.source_version
            records.append((span.byte_start, span.byte_end, span.sha256))
        records.sort()
        if not records or len({row[0] for row in records}) != len(records):
            raise ValueError("empty or ambiguous source spans")
        binding = version, digest, size
        if self._manifest.setdefault(key, binding) != binding:
            raise ValueError("source changed during read session")
        known = self._spans.setdefault(key, {})
        for span_start, span_end, span_digest in records:
            extent = span_start, span_end
            if extent in known and known[extent] != span_digest:
                raise ValueError("source changed during read session")
            known[extent] = span_digest
        parts = self._parts.setdefault(key, {})
        if start is None:
            first = next((i for i, row in enumerate(records) if row not in parts), None)
        else:
            first = next((i for i, row in enumerate(records) if row[0] == start), None)
            if first is None:
                raise ValueError("invalid start")
        if first is None or records[first] in parts or self.calls >= self._limit:
            return None
        room = self._budget - self.spent
        if max_range is not None:
            room = min(room, max_range)
        start = records[first][0]
        end = records[first][1]
        if end - start > room:
            return None
        selected = [first]
        for i in range(first + 1, len(records)):
            next_start, next_end, _ = records[i]
            if records[i] in parts or next_start > end or max(end, next_end) - start > room:
                break
            selected.append(i)
            end = max(end, next_end)
        if end <= start:
            return None
        self.calls += 1
        raw = self._fetch(self._snapshot, key, version, start, end)
        if type(raw) is not bytes:
            raise ValueError("expected range bytes")
        self.spent += len(raw)
        if len(raw) != end - start:
            raise ValueError("wrong range length")
        staged = {}
        for i in selected:
            span_start, span_end, expected = records[i]
            piece = raw[span_start-start:span_end-start]
            if sha256(piece).hexdigest() != expected:
                raise ValueError("unverified range")
            staged[records[i]] = piece
        proposed = {**parts, **staged}
        known_records = [(*extent, span_digest) for extent, span_digest in known.items()]
        full = self._source_bytes(known_records, proposed, size)
        if full is not None:
            if sha256(full).hexdigest() != digest:
                raise ValueError("whole-source digest mismatch")
            if not any(row["id"] == key for row in self._completed):
                self._completed.append(dict(id=key, bytes=size, sha256=digest))
        parts.update(staged)
        if self._core_pin is not None:
            epoch, generation = self._core_pin
            for i in selected:
                span_start, span_end, span_digest = records[i]
                self._core_receipts.append(dict(source_id=key, byte_start=span_start,
                    byte_end=span_end, sha256=span_digest, epoch_id=epoch,
                    data_version=generation, chunk_sha256s=[span_digest]))
        return start, raw

    @staticmethod
    def _source_bytes(records, parts, size):
        """Reconstruct a fully covered source from verified ranges, or return None."""
        rows = [(start, end, parts[(start, end, digest)])
                for start, end, digest in records if (start, end, digest) in parts]
        rows.sort(key=lambda row: (row[0], row[1]))
        cursor = 0
        for start, end, _ in rows:
            if start > cursor:
                return None
            cursor = max(cursor, end)
        if cursor < size:
            return None
        full, seen = bytearray(size), bytearray(size)
        for start, end, piece in rows:
            for offset, value in enumerate(piece, start):
                if seen[offset] and full[offset] != value:
                    raise ValueError("conflicting overlapping source bytes")
                full[offset], seen[offset] = value, 1
        return bytes(full)
