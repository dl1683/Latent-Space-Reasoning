"""Room in a search for files that say something else, when many candidates say nearly the same.

Only `mcp_living._search` calls this, with candidates that already passed its path and modality filters. Similarity is looked
at only between passages the secret guard has certified whole (`Bundle.clean_units`). All others keep their place and are never
compared, counted or named. Only the first `MAX_COMPARED` certified candidates are compared: a copy that ranks lower is
neither seen nor counted, so a count says how many files at least were left out. Nothing is encoded or read from disk, and
equal input gives equal output.
"""
from __future__ import annotations

import functools
import re
from collections import Counter
from typing import Any, Collection, Mapping, Sequence

import numpy as np

from .chunk import tokenize_generic

MAX_COMPARED = 128  # certified candidates, the best first; the time it takes grows with their square
MIN_COSINE, MIN_JACCARD = 0.95, 0.75  # either makes two passages near-duplicates
# Files alike before one of them makes way. Two that differ in one word may contradict each other, and both stay. Of three or
# more the third can make way, also if it is the one that contradicts: similarity alone cannot tell which one that is.
MIN_FLOOD = 3
WORDS_AT_ONCE = 512  # columns of the table of counts: 256 KiB for `MAX_COMPARED` passages
READ_AT_ONCE = 8192  # words looked through at a time, so that what is made of them stays small
MAX_EXACT_WORDS = 4096  # its square is 2**24: up to there every sum of products of counts is exact in float32, in any order
_CODE = re.compile(r"[A-Za-z0-9]+(?:[-_./][A-Za-z0-9]+)*")


def _in_common(row: np.ndarray, column: np.ndarray, m: int, *, exact: bool) -> np.ndarray:
    """For each two of `m` passages, the sum over all words of how often one has it times how often the other does. Each word is a
    `row` (its passage) and a `column` (which word). What is not `exact` is added up word by word, so that it is always rounded alike.
    Beside its answer it needs well under 1 MiB, however many words there are: there is one table of counts, and nothing is sorted."""
    both, counts = np.zeros((m, m), dtype=np.float32), np.zeros((m, WORDS_AT_ONCE), dtype=np.float32)
    width = int(column.max()) + 1 if column.size else 0
    for start in range(0, width, WORDS_AT_ONCE):
        counts.fill(0.0)
        for at in range(0, column.size, READ_AT_ONCE):
            word = column[at:at + READ_AT_ONCE] - start
            here = np.flatnonzero((word >= 0) & (word < WORDS_AT_ONCE))
            np.add.at(counts, (row[at:at + READ_AT_ONCE][here], word[here]), 1.0)  # a word can be there more than once
        if exact:
            both += counts @ counts.T
        else:
            for word in counts.T[:width - start]:
                both += np.outer(word, word)
    return both


def _near_duplicates(pin: Any, pos: np.ndarray, tokens: Sequence[np.ndarray]) -> np.ndarray:
    m, near = len(pos), np.zeros((len(pos), len(pos)), dtype=bool)
    if pin.dense_loaded and (rows := pin.z_matrix) is not None and len(rows) == len(pin.active_ids):  # else only words
        z = np.asarray(rows[pos], dtype=np.float32)
        z = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)  # a zero row stays zero and is like nothing
        near |= z @ z.T >= MIN_COSINE
    sizes = np.array([t.size for t in tokens], dtype=np.float32)
    if sizes.any():
        _, column, files = np.unique(np.concatenate(tokens), return_inverse=True, return_counts=True)
        shared = files[column] >= 2  # a word of one passage alone is in no intersection
        row = np.repeat(np.arange(m), sizes.astype(np.int64))[shared]
        both = _in_common(row, (np.cumsum(files >= 2) - 1)[column[shared]], m, exact=sizes.max() <= MAX_EXACT_WORDS)
        near |= both / np.maximum(sizes[:, None] + sizes[None, :] - both, 1.0) >= MIN_JACCARD
    np.fill_diagonal(near, True)
    return near


def _named(query: str, bm25: Any, pos: np.ndarray, tokens: Sequence[np.ndarray], sources: Sequence[str], most: int) -> list[int]:
    """The candidates that have an identifier of the query in their text or path, if at most `most` files have it."""
    words, row = np.concatenate(tokens), np.repeat(np.arange(len(pos)), [t.size for t in tokens])

    @functools.lru_cache(None)  # many codes can share a part
    def having(term: str) -> np.ndarray:
        found = np.zeros(len(pos), dtype=bool)
        if (word := bm25.lookup.get(term)) is not None:
            found[row[words == word]] = True
        if (at := bm25.path_postings.get(term)) is not None and at.size:  # positions of passages, sorted
            found |= at[np.minimum(np.searchsorted(at, pos), at.size - 1)] == pos
        return found

    named: dict[int, None] = {}
    for code in dict.fromkeys(_CODE.findall(query)):
        if any(c.isdigit() for c in code) or "_" in code or ("-" in code and code.isupper() and len(code) >= 4):
            if parts := tokenize_generic(code, version=int(bm25.tokenizer_version)):
                hits = np.flatnonzero(np.logical_and.reduce([having(t) for t in parts])).tolist()
                if len({sources[i] for i in hits}) <= most:
                    named |= dict.fromkeys(hits)
    return list(named)


def diversify_candidates(query: str, pin: Any, bm25: Any, pointers: Sequence[Any], mask: Any, clean_units: Collection[int],
                         k: int) -> tuple[list[Any], list[tuple[str, int]]]:
    """The candidates in the order to show them, and which files made way: `(source id, unit id it made way for)`, in the
    order they were ranked. The first two files stay, and so do those with a rare identifier of the query, as far as there are
    places. Any other passage makes way for one like it that ranks higher if both are of one file, or if one of the two is
    like passages of at least `MIN_FLOOD` files, its own included. What made way fills the places left over."""
    able = [n for n, p in enumerate(pointers) if p.unit_id in clean_units and (at := int(pin.id_to_pos[p.unit_id])) >= 0 and mask[at]]
    some = [pointers[n] for n in able[:MAX_COMPARED]]
    if k <= 2 or len(some) <= k:
        return list(pointers[:2 * k]), []
    m, sources = len(some), [p.source_id for p in some]
    pos = pin.id_to_pos[np.array([p.unit_id for p in some], dtype=np.int64)]
    tokens = [np.zeros(0, dtype=np.int32) if (t := pin.token_ids_for(p.unit_id)) is None else t for p in some]
    near, own = _near_duplicates(pin, pos, tokens), np.unique(sources, return_inverse=True)[1]
    files_like = (near.astype(np.float32) @ np.eye(int(own.max()) + 1, dtype=np.float32)[own] > 0).sum(axis=1)
    yields = near & ((own[:, None] == own) | (np.maximum.outer(files_like, files_like) >= MIN_FLOOD))
    bm25._ensure_path_index(pin)
    named = _named(query, bm25, pos, tokens, sources, most := min(4, max(2, k // 2)))
    awaited, exempt = set(list(dict.fromkeys(sources[i] for i in named))[:most]), set(named)  # files, not passages
    chosen: dict[int, None] = {}
    shown: Counter[str] = Counter()
    first_like, later, made_way = np.full(m, -1), [], []

    def admit(i: int) -> None:
        if len(chosen) < min(m, 2 * k):
            chosen[i] = None
            shown[sources[i]] += 1
            first_like[(first_like < 0) & yields[:, i]] = i

    for i in range(m):
        if len(shown) >= 2:
            break
        if shown[sources[i]] < 2:  # a third passage of the first file waits for its turn below
            admit(i)
    for i in (i for i in range(m) if i not in chosen):
        fresh, missing = sources[i] not in shown, len(awaited - shown.keys())
        if fresh and missing and sources[i] not in awaited and len(shown) >= max(2, k - min(2, missing)):
            later.append(i)  # the last places are kept for the identifiers
        elif fresh and i in exempt:
            admit(i)
        elif (rep := int(first_like[i])) >= 0:
            later.append(i)
            made_way += [(sources[i], int(some[rep].unit_id))] if i not in exempt else []
        elif shown[sources[i]] >= 2:
            later.append(i)  # a third passage of a file goes behind every other file
        else:
            admit(i)
    for i in later:
        admit(i)
    turn, left, out, compared = iter(chosen), len(chosen), [], set(able)
    for n, p in enumerate(pointers):
        if n not in compared:  # not certified: it stays where it was
            out += [p] if left or len(out) < 2 * k else []
        elif left:
            out.append(some[next(turn)])
            left -= 1
    return out, made_way


def similar_omitted(made_way: Sequence[tuple[str, int]], files: Mapping[str, Sequence[Any]], returned: Collection[str]) -> dict[str, int]:
    """For each file of `files`, how many others made way for a passage given there and are not in the answer (`returned`).
    Each is counted once, for the first it made way for. One that made way for a passage that is not given is not counted, so
    this can be too low but never too high."""
    owner = {p.unit_id: sid for sid, passages in files.items() for p in passages}
    first: dict[str, str] = {}
    for source, unit in made_way:
        if unit in owner and source not in returned:
            first.setdefault(source, owner[unit])
    return dict(Counter(first.values()))
