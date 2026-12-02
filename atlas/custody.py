"""In-process publication seam for M1 orient/maintain (no raw reads).

The caller builds and validates a complete immutable snapshot off-lock. All
providers reachable from its payload must be immutable and version-pinned.
This seam is not a disk store, restart protocol, or multi-process writer lock.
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

    def head(self) -> Pin[T]:
        with self._lock:
            return self._head

    def publish(self, expected: Pin[T], replacement: Pin[T]) -> bool:
        """CAS a prevalidated pin; stale writers must rebuild or rebase."""
        with self._lock:
            if self._head is not expected:
                return False
            if (replacement.epoch not in (expected.epoch, expected.epoch + 1)
                    or replacement.version != expected.version + 1):
                raise ValueError("non-successor pin")
            self._head = replacement
            return True

    def read(self, orient: Callable[[Pin[T]], R]) -> Read[T, R]:
        """Pure pinned callback, at most one retry, otherwise fail closed.

        Callbacks must buffer all output (no streaming or side effects) until
        this method returns. A churn abstention contains no stale payload.
        `partial` here denotes publication churn, not transport truncation.
        """
        for attempt in (1, 2):
            pin = self.head()
            value = orient(pin)
            with self._lock:
                if self._head is pin:
                    return Read(pin.epoch, pin.version, value, False, attempt, pin)
                if attempt == 2:
                    head = self._head
                    return Read(head.epoch, head.version, None, True, attempt, head)
        raise AssertionError("unreachable")
