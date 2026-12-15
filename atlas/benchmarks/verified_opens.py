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


def follow_prompt(question, passage):
    """Shared text for a private query after verifying a UTF-8 passage."""
    return question + "\nAlready read passage:\n" + passage.decode("utf-8")


def _check_request(ledger, question):
    if ledger.calls or ledger.bytes_read or ledger.budget_denied:
        raise ValueError("expected a fresh ledger")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("expected a nonempty question")


def _verified_pair(ledger, p, validate):
    raw = ledger.open(p.source_id, p.byte_start, p.byte_end, p.sha256)
    if raw is None:
        raise RuntimeError("unverified or over-budget read")
    if validate is not None:
        validate()
    return p, raw


def read_ranked(ledger, question, rank, *, validate=None, follow=None, stop=None, replan=None, stream=False):
    """Read a version-bound ranking, skipping spans that cannot fit.

    Optional follow(text) replaces the remaining ranking once, after the
    first affordable verified read. An empty follow-up ends the read.
    Optional stop(opened) sees an immutable tuple of verified pairs after
    each successful read. Returning True ends both stages immediately.
    Optional replan(opened) can return None to defer or a replacement order
    once, after a verified read. Empty replacement ends the read. The same
    ledger and seen pointers apply, and stop takes precedence. Incompatible
    with follow.

    stream=True yields pairs on demand. Keep the ledger exclusive to the
    iterator. A stop decision precedes delivery of the last pair.
    Refinement waits for the next request.
    """
    if type(stream) is not bool:
        raise TypeError("expected a boolean stream option")
    _check_request(ledger, question)
    if stop is not None and not callable(stop):
        raise TypeError("expected a callable stopping rule")
    if replan is not None and (not callable(replan) or follow is not None):
        raise TypeError("replan must be callable and cannot be combined with follow")
    pending = _iter_ranked(ledger, question, rank, validate, follow, stop, replan, stream)
    return pending if stream else tuple(pending)


def _iter_ranked(ledger, question, rank, validate, follow, stop, replan, stream):
    def usage():
        return ledger.calls, ledger.bytes_read, ledger.verified, ledger.max_calls, ledger.max_bytes

    if stream:
        _check_request(ledger, question)
        if validate is not None:
            validate()
    if not ledger.max_calls or not ledger.max_bytes:
        return
    opened = []

    def consume(pointers, *, first_only=False):
        nonlocal replan
        if pointers is None:
            raise ValueError("expected ranked pointers or an empty sequence")
        seen = {p for p, _ in opened}
        for p in pointers:
            if ledger.calls >= ledger.max_calls or ledger.bytes_read >= ledger.max_bytes:
                break
            if p not in seen and p.byte_end - p.byte_start <= ledger.max_bytes - ledger.bytes_read:
                opened.append(_verified_pair(ledger, p, validate))
                seen.add(p)
                done = False
                if stop is not None:
                    done = stop(tuple(opened))
                    if validate is not None:
                        validate()
                    if type(done) is not bool:
                        raise TypeError("stopping rule must return a boolean")
                if stream:
                    before = usage()
                yield opened[-1]
                if stream:
                    if usage() != before:
                        raise RuntimeError("read ledger changed while paused")
                    if validate is not None:
                        validate()
                if done:
                    return True
                if (replan is not None and ledger.calls < ledger.max_calls
                        and ledger.bytes_read < ledger.max_bytes):
                    replacement = replan(tuple(opened))
                    if validate is not None:
                        validate()
                    if replacement is not None:
                        replan = None
                        return (yield from consume(replacement))
                if first_only:
                    break
        return False

    stopped = yield from consume(rank(question), first_only=follow is not None)
    if (not stopped and follow is not None and opened and ledger.calls < ledger.max_calls
            and ledger.bytes_read < ledger.max_bytes):
        yield from consume(follow(follow_prompt(question, opened[0][1])))


def reserved_row(navigate, baseline, ranked):
    """Keep twelve blind candidates and spend only the original tail's opens and bytes."""
    baseline = tuple(baseline)
    if not baseline:
        return ()
    budget = sum(p.byte_end - p.byte_start for p in baseline)
    return navigate(max_bytes=budget, max_opens=len(baseline), linked=False,
                    ranked=(*baseline[:12], *ranked, *baseline[12:]))


def follow_reserved(ledger, question, rank, navigate, *, condition=True, validate=None):
    """Open the two-pass row with optional latent replacements after the first twelve.

    For a fixed authorized UTF-8 snapshot, bind navigate once with bind_navigation.
    Pass a fresh ledger for each question and a reader on the same version::

        opened = follow_reserved(ledger, question,
            lambda text: session.rank(text, version=version, k=16), navigate)

    Only the first verified passage enters the private prompt. The protected
    prefix is read exactly once. No rank call when there is no tail. An empty
    ranking preserves the blind order. With condition=False rank the question
    alone. Optional validate() checks a bound generation after each open
    before using the result or spending another call. The ledger covers
    actual source I/O, not reader compute.
    """
    _check_request(ledger, question)
    if not ledger.max_calls or not ledger.max_bytes:
        return ()
    baseline = navigate(question, method="two_pass", linked=False,
                        max_opens=min(16, ledger.max_calls), max_bytes=ledger.max_bytes)
    opened = [_verified_pair(ledger, p, validate) for p in baseline[:12]]
    if len(baseline) > 12:
        ranked = rank(follow_prompt(question, opened[0][1]) if condition else question)
        if ranked is None:
            raise ValueError("expected ranked pointers or an empty sequence")
        row = reserved_row(navigate, baseline, ranked)
        if row[:12] != baseline[:12]:
            raise RuntimeError("reserved navigation changed the protected prefix")
        opened.extend(_verified_pair(ledger, p, validate) for p in row[12:])
    return tuple(opened)


def follow_verified(ledger, seed, question, rank, navigate, *, condition=True):
    """Read one candidate, then request more evidence within the same budget.

    For a fixed public UTF-8 snapshot, pass a fresh OpenLedger, a rank(text)
    callable (e.g. a version-bound session.rank) and bind_navigation's result.
    Return verified (pointer, bytes) pairs in read order. With condition=False
    charge the same initial open but send only the question to the ranker.
    """
    if ledger.calls or ledger.bytes_read or ledger.budget_denied:
        raise ValueError("expected a fresh ledger")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("expected a nonempty question")

    def read(p):
        raw = ledger.open(p.source_id, p.byte_start, p.byte_end, p.sha256)
        if raw is None:
            raise RuntimeError("unverified or over-budget read")
        return p, raw

    if not ledger.max_calls or not ledger.max_bytes or not navigate(
            ranked=(seed,), linked=False, max_bytes=ledger.max_bytes, max_opens=1):
        raise ValueError("seed unavailable within budget")
    opened = [read(seed)]
    calls = ledger.max_calls - ledger.calls
    budget = ledger.max_bytes - ledger.bytes_read
    if not calls or not budget:
        return tuple(opened)
    prompt = follow_prompt(question, opened[0][1]) if condition else question
    ranked = rank(prompt)
    if ranked is None:
        raise ValueError("expected ranked pointers or an empty sequence")
    more = navigate(ranked=(p for p in ranked if p != seed), linked=False,
                    max_bytes=budget, max_opens=calls)
    opened.extend(read(p) for p in more)
    return tuple(opened)
