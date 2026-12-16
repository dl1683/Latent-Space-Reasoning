"""Standard-library host helper for one pinned, serial read session."""
from hashlib import sha256


class ReadSession:
    """Use a trusted manifest and a host range callback locked to the active snapshot."""

    def __init__(self, snapshot, fetch, *, calls=8, max_bytes=4096):
        if (not isinstance(snapshot, str) or not snapshot or not callable(fetch)
                or type(calls) is not int or calls < 0 or type(max_bytes) is not int or max_bytes < 0):
            raise ValueError("invalid read session")
        self._snapshot, self._fetch = snapshot, fetch
        self._limit, self._budget = calls, max_bytes
        self._manifest, self._parts, self._completed = {}, {}, []
        self.calls = self.spent = 0

    @property
    def opened(self):
        """Whole-source receipts in completion order, ready for portable_remaining.Reader."""
        return [dict(r) for r in self._completed]

    def read(self, candidate, spans, *, start=None, max_range=None):
        """Read one unseen run of adjacent units. Return (start, bytes), or None if unavailable.

        The host supplies the entire ordered, non-overlapping partition for this source.
        An explicit start must be a chunk boundary. The default resumes at the earliest gap.
        """
        key, size, digest = candidate["id"], candidate["bytes"], candidate["sha256"]
        if (not isinstance(key, str) or not key or type(size) is not int or size <= 0
                or not isinstance(digest, str) or len(digest) != 64
                or (start is not None and type(start) is not int)
                or (max_range is not None and (type(max_range) is not int or max_range < 1))):
            raise ValueError("invalid read request")
        edges = {}
        previous = 0
        version = None
        for span in spans:
            if (span.source_id != key or not isinstance(span.source_version, str)
                    or not span.source_version or version not in (None, span.source_version)
                    or type(span.byte_start) is not int or type(span.byte_end) is not int
                    or span.byte_start != previous or not previous < span.byte_end <= size
                    or not isinstance(span.sha256, str) or len(span.sha256) != 64):
                raise ValueError("invalid source partition")
            version = span.source_version
            edges[previous] = span.byte_end, span.sha256
            previous = span.byte_end
        if previous != size or (start is not None and start not in edges):
            raise ValueError("incomplete partition or invalid start")
        binding = version, digest, edges
        if self._manifest.setdefault(key, binding) != binding:
            raise ValueError("source changed during read session")
        parts = self._parts.setdefault(key, {})
        if start is None:
            start = next((a for a in edges if a not in parts), None)
        if start is None or start in parts or self.calls >= self._limit:
            return None
        room = self._budget - self.spent
        if max_range is not None:
            room = min(room, max_range)
        end = start
        while end in edges and end not in parts and edges[end][0] - start <= room:
            end = edges[end][0]
        if end == start:
            return None
        self.calls += 1
        raw = self._fetch(self._snapshot, key, version, start, end)
        if type(raw) is not bytes:
            raise ValueError("expected range bytes")
        self.spent += len(raw)
        if len(raw) != end - start:
            raise ValueError("wrong range length")
        staged = {}
        pos = start
        while pos < end:
            stop, expected = edges[pos]
            piece = raw[pos-start:stop-start]
            if sha256(piece).hexdigest() != expected:
                raise ValueError("unverified range")
            staged[pos] = piece
            pos = stop
        if len(parts) + len(staged) == len(edges):
            check = sha256()
            for pos in edges:
                check.update(parts[pos] if pos in parts else staged[pos])
            if check.hexdigest() != digest:
                raise ValueError("whole-source digest mismatch")
            self._completed.append(dict(id=key, bytes=size, sha256=digest))
        parts.update(staged)
        return start, raw
