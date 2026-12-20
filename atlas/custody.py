"""In-process publication seam for M1 orient/maintain (no raw reads).

The caller builds and validates a complete immutable snapshot off-lock. All
providers reachable from its payload must be immutable and version-pinned.
This seam is not a disk store, restart protocol, or multi-process writer lock; the
commit fence only linearizes reads across a caller's disk-to-memory handoff window.
"""
from dataclasses import dataclass
from threading import Lock
from typing import Callable, Generic, TypeVar

T = TypeVar("T")
R = TypeVar("R")


@dataclass(frozen=True)
class Pin(Generic[T]):
    epoch: int
    version: int
    payload: T


@dataclass(frozen=True)
class Read(Generic[T, R]):
    epoch: int
    version: int
    value: R | None
    partial: bool
    attempts: int
    pin: Pin[T]
    abstained: bool = False  # no value released (head churn or a disk-commit fence)
    fenced: bool = False  # the abstention was caused by a disk-commit fence, not head churn


class Publication(Generic[T]):
    """Compare-and-publish and conservative whole-pin read linearization.

    Even a non-returned unit can affect a seed, transport path, or global
    summary. Retry on *any* head change, not just returned-pointer withdrawal.
    The lock is held only for publication or the final read decision. A read
    linearizes at that decision, not at network delivery or later source open.
    """

    def __init__(self, initial: Pin[T]):
        if initial.epoch < 0 or initial.version < 0:
            raise ValueError("negative pin identity")
        self._head = initial
        self._lock = Lock()
        # Disk-commit fence: while set, no read may accept any pin (old or new).
        self._commit_fenced = False
        self._pending_commit_seq = 0

    def head(self) -> Pin[T]:
        with self._lock:
            return self._head

    def head_state(self) -> tuple[Pin[T], bool]:
        """`(head, fenced)` sampled atomically under one lock acquisition."""
        with self._lock:
            return self._head, self._commit_fenced

    @property
    def is_fenced(self) -> bool:
        """True while a disk-commit fence blocks every read (read-only view)."""
        with self._lock:
            return self._commit_fenced

    def publish(
        self, expected: Pin[T], replacement: Pin[T], *,
        allow_epoch_jump: bool = False, allow_lineage_reset: bool = False, clear_fence: bool = False,
    ) -> bool:
        """CAS a prevalidated pin; stale writers must rebuild or rebase.

        `allow_epoch_jump` admits any later epoch (reader adoption of an on-disk generation);
        `allow_lineage_reset` admits any epoch (adoption of a fresh in-place rebuild, whose
        epoch restarts); `clear_fence` lifts a commit fence, valid only when `replacement`
        mirrors the disk head.
        """
        with self._lock:
            if self._head is not expected:
                return False
            self._check_successor(
                expected, replacement, allow_epoch_jump=allow_epoch_jump, allow_lineage_reset=allow_lineage_reset,
            )
            self._head = replacement
            if clear_fence:
                self._commit_fenced = False
            return True

    def lift_fence(self, expected: Pin[T]) -> bool:
        """Lift a commit fence iff `expected` is still head (caller proved memory mirrors disk)."""
        with self._lock:
            if self._head is not expected:
                return False
            self._commit_fenced = False
            return True

    @staticmethod
    def _check_successor(
        expected: Pin[T], replacement: Pin[T], *, allow_epoch_jump: bool = False, allow_lineage_reset: bool = False,
    ) -> None:
        if allow_lineage_reset:
            epoch_ok = True
        elif allow_epoch_jump:
            epoch_ok = replacement.epoch >= expected.epoch
        else:
            epoch_ok = replacement.epoch in (expected.epoch, expected.epoch + 1)
        if not epoch_ok or replacement.version != expected.version + 1:
            raise ValueError("non-successor pin")

    def begin_commit(self) -> int:
        """Fence every read before a durable disk commit; returns the commit sequence id."""
        with self._lock:
            self._pending_commit_seq += 1
            self._commit_fenced = True
            return self._pending_commit_seq

    def finish_commit(self, expected: Pin[T], replacement: Pin[T], seq: int) -> bool:
        """Atomically adopt the committed pin and lift the fence (False keeps reads fenced)."""
        with self._lock:
            if seq != self._pending_commit_seq or self._head is not expected:
                return False
            self._check_successor(expected, replacement)
            self._head = replacement
            self._commit_fenced = False
            return True

    def abort_commit(self, seq: int, *, disk_unchanged: bool) -> None:
        """Lift the fence only if the disk provably still holds the pre-commit generation."""
        with self._lock:
            if seq == self._pending_commit_seq and disk_unchanged:
                self._commit_fenced = False

    def read(self, orient: Callable[[Pin[T]], R]) -> Read[T, R]:
        """Pure pinned callback, at most one retry, otherwise fail closed.

        Callbacks must buffer all output (no streaming or side effects) until
        this method returns. A churn abstention contains no stale payload.
        `partial` here denotes publication churn, not transport truncation. A commit fence
        (set before and at final acceptance) abstains: no pin is accepted across a handoff.
        """
        saw_fence = False
        for attempt in (1, 2):
            with self._lock:
                pin, fenced = self._head, self._commit_fenced
            if not fenced:
                value = orient(pin)
            with self._lock:
                if not fenced and not self._commit_fenced and self._head is pin:
                    return Read(pin.epoch, pin.version, value, False, attempt, pin)
                saw_fence = saw_fence or fenced or self._commit_fenced
                if attempt == 2:
                    head = self._head
                    return Read(head.epoch, head.version, None, True, attempt, head,
                                abstained=True, fenced=saw_fence)
        raise AssertionError("unreachable")
