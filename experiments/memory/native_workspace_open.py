"""Cumulative work accounting for one bounded native workspace open."""

from dataclasses import dataclass


class NativeWorkspaceOpenBudgetExceeded(RuntimeError):
    """A native open stopped before exceeding one of its cumulative budgets."""

    def __init__(self, budget_kind):
        super().__init__(f"native workspace open exceeds its {budget_kind} budget")
        self.budget_kind = budget_kind


@dataclass(frozen=True, slots=True)
class NativeWorkspaceOpenReceipt:
    status: str
    pin: object
    file_bytes_reserved: int
    file_count: int
    file_bytes_by_kind: tuple[tuple[str, int], ...]
    numeric_bytes_reserved: int
    logical_rows_reserved: int
    row_reference_entries_reserved: int
    history_rows_reserved: int
    replay_units: int
    replay_units_by_kind: tuple[tuple[str, int], ...]
    reader_fingerprint_runs: int


@dataclass(frozen=True, slots=True)
class NativeWorkspaceOpen:
    memory: object | None
    receipt: NativeWorkspaceOpenReceipt


class NativeWorkspaceOpenBudget:
    """Reserve reads and replay work before opening any publication material."""

    def __init__(self, *, max_file_bytes, max_files, max_read_bytes, max_numeric_bytes,
                 max_logical_rows, max_row_references, max_history_rows, max_replay_units):
        caps = (max_file_bytes, max_files, max_read_bytes, max_numeric_bytes, max_logical_rows, max_row_references,
                max_history_rows, max_replay_units)
        if any(type(value) is not int or value < 0 for value in caps) or max_file_bytes < 1:
            raise ValueError("native open budgets must be nonnegative integers with a positive file cap")
        self.max_file_bytes = max_file_bytes
        self.max_files = max_files
        self.max_read_bytes = max_read_bytes
        self.max_numeric_bytes = max_numeric_bytes
        self.max_logical_rows = max_logical_rows
        self.max_row_references = max_row_references
        self.max_history_rows = max_history_rows
        self.max_replay_units = max_replay_units
        self.file_bytes_reserved = 0
        self.file_count = 0
        self.file_bytes_by_kind = {}
        self.numeric_bytes_reserved = 0
        self.logical_rows_reserved = 0
        self.row_reference_entries_reserved = 0
        self.history_rows_reserved = 0
        self.replay_units = 0
        self.replay_units_by_kind = {}
        self.reader_fingerprint_runs = 0
        self._reader = None
        self._reader_digest = None

    @staticmethod
    def _reserve(current, amount, maximum, kind):
        if type(amount) is not int or amount < 0:
            raise ValueError("native open work reservation must be a nonnegative integer")
        if current + amount > maximum:
            raise NativeWorkspaceOpenBudgetExceeded(kind)
        return current + amount

    def reserve_file(self, size, *, kind, enforce_file_cap=True):
        if type(size) is not int or size < 0:
            raise ValueError("native open file size must be a nonnegative integer")
        if type(enforce_file_cap) is not bool:
            raise ValueError("native open per-file limit flag is malformed")
        if enforce_file_cap and size > self.max_file_bytes:
            raise NativeWorkspaceOpenBudgetExceeded("per_file_bytes")
        next_count = self._reserve(self.file_count, 1, self.max_files, "file_count")
        next_bytes = self._reserve(self.file_bytes_reserved, size, self.max_read_bytes, "file_bytes")
        self.file_count, self.file_bytes_reserved = next_count, next_bytes
        self.file_bytes_by_kind[kind] = self.file_bytes_by_kind.get(kind, 0) + size

    def reserve_numeric_bytes(self, size, *, copies=1):
        if type(size) is not int or size < 0 or type(copies) is not int or copies < 1:
            raise ValueError("native numeric materialization reservation is malformed")
        self.numeric_bytes_reserved = self._reserve(
            self.numeric_bytes_reserved, size * copies, self.max_numeric_bytes, "numeric_bytes",
        )

    def reserve_logical_rows(self, count):
        self.logical_rows_reserved = self._reserve(
            self.logical_rows_reserved, count, self.max_logical_rows, "logical_rows",
        )

    def reserve_row_references(self, count):
        self.row_reference_entries_reserved = self._reserve(
            self.row_reference_entries_reserved, count, self.max_row_references, "row_references",
        )

    def reserve_history_rows(self, count):
        self.history_rows_reserved = self._reserve(
            self.history_rows_reserved, count, self.max_history_rows, "history_rows",
        )

    def reserve_replay(self, kind, count=1):
        self.replay_units = self._reserve(self.replay_units, count, self.max_replay_units, "replay_units")
        self.replay_units_by_kind[kind] = self.replay_units_by_kind.get(kind, 0) + count

    def reader_fingerprint(self, reader, digest, *, work_units):
        if self._reader is reader:
            return self._reader_digest
        self.reserve_replay("reader_fingerprint", work_units)
        value = digest(reader)
        self._reader, self._reader_digest = reader, value
        self.reader_fingerprint_runs += 1
        return value

    def receipt(self, pin, *, status):
        return NativeWorkspaceOpenReceipt(
            status, pin, self.file_bytes_reserved, self.file_count,
            tuple(sorted(self.file_bytes_by_kind.items())), self.numeric_bytes_reserved,
            self.logical_rows_reserved,
            self.row_reference_entries_reserved, self.history_rows_reserved, self.replay_units,
            tuple(sorted(self.replay_units_by_kind.items())), self.reader_fingerprint_runs,
        )
