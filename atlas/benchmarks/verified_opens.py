"""Harness-side actual disk opens for budgeted Atlas navigation pilots.

One fresh ledger per arm/task. Only returned bytes may be used for reseeding or
answering. Source paths must come from a separately frozen corpus manifest.
This is not an Atlas API or a source-liveness/epoch implementation.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Mapping


@dataclass
class OpenLedger:
    paths: Mapping[str, Path]
    max_calls: int
    max_bytes: int
    calls: int = 0
    bytes_read: int = 0
    verified: int = 0
    rejected: int = 0
    budget_denied: int = 0

    def __post_init__(self) -> None:
        if self.max_calls < 0 or self.max_bytes < 0:
            raise ValueError("negative open budget")
        self.paths = dict(self.paths)

    def open(self, source_id: str, start: int, end: int, digest: str) -> bytes | None:
        """Count each attempted tool call; charge bytes actually read, even on rejection.

        A budget-denied call never performs I/O. No unverified bytes escape.
        Repeated opens cost again. Offsets are byte offsets, not characters.
        """
        if self.calls >= self.max_calls:
            self.budget_denied += 1
            return None
        self.calls += 1
        if (source_id not in self.paths or start < 0 or end <= start
                or len(digest) != 64):
            self.rejected += 1
            return None
        size = end - start
        if size > self.max_bytes - self.bytes_read:
            self.budget_denied += 1
            return None
        try:
            with Path(self.paths[source_id]).open("rb") as source:
                source.seek(start)
                data = source.read(size)
        except (OSError, OverflowError, ValueError):
            self.rejected += 1
            return None
        self.bytes_read += len(data)
        if len(data) != size or sha256(data).hexdigest() != digest:
            self.rejected += 1
            return None
        self.verified += 1
        return data
