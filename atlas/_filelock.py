"""One exclusive lock between processes, held on byte 0 of a small file. Standard library only."""

import contextlib
import errno
import os
import random
import time
from collections.abc import Iterator
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class FileLockTimeout(TimeoutError):
    """Another holder kept the lock for the whole wait."""


def _try_lock(fd: int) -> bool:
    """Take the lock without blocking; False only when someone else holds it."""
    try:
        if os.name == "nt":
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            return False
        raise  # e.g. a file system without locks: waiting would not help


def _unlock(fd: int) -> None:
    if os.name == "nt":
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def exclusive_file_lock(lock_path: str | Path, timeout_s: float = 5.0) -> Iterator[None]:
    """Hold `lock_path` exclusively across processes and threads; FileLockTimeout after `timeout_s`.

    The file is created when missing and never deleted: a waiter could otherwise lock a file that no longer
    has a name. The system releases the lock of a process that dies, so a leftover file blocks nobody."""
    deadline = time.monotonic() + timeout_s
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o644)
    try:
        while not _try_lock(fd):
            left = deadline - time.monotonic()
            if left <= 0:
                raise FileLockTimeout(f"{lock_path} was still locked after {timeout_s:g} s")
            time.sleep(min(left, random.uniform(0.02, 0.05)))
        try:
            yield
        finally:
            _unlock(fd)
    finally:
        os.close(fd)
