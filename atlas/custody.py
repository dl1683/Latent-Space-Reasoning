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
# Durable publication destination: (resolved path key, (st_dev, st_ino) of the directory, None while it
# does not exist yet). An unresolved (None) physical identity never authorizes clearing or superseding a fence.
Destination = tuple[str, tuple[int, int] | None]


def is_plain_identity(value: object) -> bool:
    """A physical directory identity (or None) of exact built-in types."""
    return value is None or (type(value) is tuple and len(value) == 2 and all(type(v) is int for v in value))


def is_plain_destination(value: object) -> bool:
    """A `Destination` of exact built-in types only: comparing two of them never runs caller-defined code."""
    return type(value) is tuple and len(value) == 2 and type(value[0]) is str and is_plain_identity(value[1])


def same_destination(pinned: Destination, observed: Destination | None) -> bool:
    """True when `observed` is the pinned path AND the pinned, known physical directory."""
    return (is_plain_destination(pinned) and is_plain_destination(observed)
            and pinned[1] is not None and observed == pinned)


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
        # Destination the unresolved fence is bound to (None = unfenced, or an unbound caller's fence).
        self._pending_destination: Destination | None = None
        # Every generation an attempt at the unresolved commit tried to swap in; only clearing the fence drops one.
        self._pending_tokens: frozenset[str] = frozenset()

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

    @property
    def pending_destination(self) -> Destination | None:
        """Destination of the unresolved durable commit, or None (unfenced or an unbound fence)."""
        with self._lock:
            return self._pending_destination

    @property
    def pending_tokens(self) -> frozenset[str]:
        """Manifest tokens of every generation the unresolved commit may have landed (empty: no attempt got as far
        as its swap). A retry only ever adds to them, so it can never disown one that already landed."""
        with self._lock:
            return self._pending_tokens

    def _may_clear(self, destination: Destination | None) -> bool:
        """Lock held: a bound fence is cleared only by its own destination; omission never matches."""
        return self._pending_destination is None or same_destination(self._pending_destination, destination)

    def _clear(self) -> None:
        self._commit_fenced = False
        self._pending_destination = None
        self._pending_tokens = frozenset()

    def publish(
        self, expected: Pin[T], replacement: Pin[T], *,
        allow_epoch_jump: bool = False, allow_lineage_reset: bool = False, clear_fence: bool = False,
        destination: Destination | None = None,
    ) -> bool:
        """CAS a prevalidated pin; stale writers must rebuild or rebase.

        `allow_epoch_jump` admits any later epoch (reader adoption of an on-disk generation);
        `allow_lineage_reset` admits any epoch (adoption of a fresh in-place rebuild, whose
        epoch restarts); `clear_fence` lifts a commit fence, valid only when `replacement`
        mirrors the disk head of `destination` (a bound fence refuses any other one, head unchanged).
        """
        with self._lock:
            if self._head is not expected or (clear_fence and not self._may_clear(destination)):
                return False
            self._check_successor(
                expected, replacement, allow_epoch_jump=allow_epoch_jump, allow_lineage_reset=allow_lineage_reset,
            )
            self._head = replacement
            if clear_fence:
                self._clear()
            return True

    def lift_fence(self, expected: Pin[T], *, destination: Destination | None = None) -> bool:
        """Lift a commit fence iff `expected` is still head and a bound fence's own `destination` is
        named (caller proved memory mirrors that disk)."""
        with self._lock:
            if self._head is not expected or not self._may_clear(destination):
                return False
            self._clear()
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

    def begin_commit(self, *, destination: Destination | None = None) -> int:
        """Fence every read before a durable disk commit; returns the commit sequence id.

        An unresolved bound fence can only be retried at its own destination: any other (or an omitted)
        one raises and leaves the fence, its sequence id and its destination untouched."""
        if destination is not None and not is_plain_destination(destination):
            raise TypeError("a commit destination must be a plain (path key, directory identity) tuple")
        with self._lock:
            if not self._may_clear(destination):
                raise RuntimeError("an unresolved durable commit is bound to another destination")
            self._pending_commit_seq += 1
            self._commit_fenced = True
            self._pending_destination = destination
            return self._pending_commit_seq

    def bind_destination(self, seq: int, destination: Destination, *, token: str | None = None) -> bool:
        """Record the physical directory of commit `seq` once a first publication has established it (True
        again for that same directory, never for another one or for an absent one), and add the manifest `token`
        it is about to swap in there to the unresolved ones. This is the last step before the swap: every value
        is an exact built-in type before it is compared or hashed, so no caller-defined code can run here."""
        if type(seq) is not int or not is_plain_destination(destination) or (token is not None and type(token) is not str):
            raise TypeError("a commit is bound by a plain sequence id, destination and manifest token")
        with self._lock:
            pending = self._pending_destination
            if (not is_plain_destination(pending) or seq != self._pending_commit_seq or destination[1] is None
                    or destination[0] != pending[0] or pending[1] not in (None, destination[1])):
                return False
            self._pending_destination = destination
            if token:
                self._pending_tokens |= {token}
            return True

    def finish_commit(
        self, expected: Pin[T], replacement: Pin[T], seq: int, *, destination: Destination | None = None,
    ) -> bool:
        """Atomically adopt the committed pin and lift the fence (False keeps reads fenced)."""
        with self._lock:
            if seq != self._pending_commit_seq or self._head is not expected or not self._may_clear(destination):
                return False
            self._check_successor(expected, replacement)
            self._head = replacement
            self._clear()
            return True

    def abort_commit(self, seq: int, *, disk_unchanged: bool, destination: Destination | None = None) -> None:
        """Lift the fence only if `destination` provably still holds the pre-commit generation."""
        with self._lock:
            if seq == self._pending_commit_seq and disk_unchanged and self._may_clear(destination):
                self._clear()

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
