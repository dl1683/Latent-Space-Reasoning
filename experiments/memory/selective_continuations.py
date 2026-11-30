"""Exact selection and revision checks for the retained native latent rows."""

from dataclasses import dataclass
from itertools import islice
from math import isfinite

import numpy as np

from experiments.memory.latent_feedback import _frozen
from experiments.memory.linear_feedback import _LEVELS, _quantize
from experiments.memory.verified_source_tool import SourceSpan


_ROW_BLOCK_ROWS = 256


@dataclass(frozen=True, slots=True)
class SelectedSpan:
    span: SourceSpan
    score: int


@dataclass(frozen=True, slots=True)
class SelectionReceipt:
    status: str
    selected: tuple[SelectedSpan, ...]
    eligible: int
    rows_scored: int
    observed_source_seal: str | None = None


@dataclass(frozen=True, slots=True)
class SelectionStep:
    receipt: SelectionReceipt
    query: bytes
    cutoff: int
    applied: bool = False


@dataclass(frozen=True, slots=True, eq=False)
class RowShard:
    spans: tuple[SourceSpan, ...]
    keys: np.ndarray
    values: np.ndarray


class _TransportShard(RowShard):
    """A derived shard viewed through a late transport read."""

    __slots__ = ()


def competing_values(selected, values, margin):
    return any(a.score - b.score <= margin and not np.array_equal(left, right)
               for a, b, left, right in zip(selected[:-1], selected[1:], values[:-1], values[1:], strict=True))


def _transport_weights(keys, query, limit):
    """Fit a bounded signed combination of Q8 keys without inventing directions."""
    basis = np.asarray(keys, dtype=np.float64).T
    weights, _, rank, _ = np.linalg.lstsq(basis, query, rcond=1 / 1024)
    if (rank != len(keys) or np.sum(np.abs(weights)) > limit + 1e-10
            or not np.allclose(basis @ weights, query, rtol=0, atol=1e-7)):
        return None
    return weights


class RetainedSelector:
    """Use exact signed inner products with a bounded, inclusive cutoff."""

    def __init__(self, kernel, *, top_k, tie_limit, temperature, score_margin=0, transport_l1=None):
        if (type(top_k) is not int or top_k < 1 or type(tie_limit) is not int or tie_limit < top_k
                or not isfinite(temperature) or temperature <= 0
                or type(score_margin) is not int or score_margin < 0):
            raise ValueError("selection needs a positive size, tie bound and temperature")
        if transport_l1 is not None and (
                type(transport_l1) not in (int, float) or not isfinite(transport_l1)
                or not 1 <= transport_l1 <= 4 or tie_limit > 8):
            raise ValueError("derived transport needs an L1 bound in [1, 4] and at most eight selected rows")
        self._kernel = kernel
        self._transport_l1 = None if transport_l1 is None else float(transport_l1)
        self._k, self._tie_limit, self._temperature = top_k, tie_limit, temperature
        self._margin = score_margin

    def shard(self, spans, addresses, values):
        spans = tuple(spans)
        width = self._kernel._width
        key_map = self._kernel._integer_observation_key
        key_width = key_map.shape[1]
        count = len(spans)
        if (key_map.shape != (width, key_width) or key_map.dtype != np.int64 or not key_map.flags.c_contiguous
                or not key_map.size or int(key_map.min()) < -_LEVELS or int(key_map.max()) > _LEVELS):
            raise ValueError("observation key map is outside the signed grid")
        if width * _LEVELS ** 2 + _LEVELS // 2 > np.iinfo(np.int64).max:
            raise ValueError("observation key projection can overflow int64")
        if count > (1 << 31) - 1:
            raise ValueError("observation matrix has too many rows")

        def row_source(rows):
            if isinstance(rows, np.ndarray):
                if rows.ndim != 2 or rows.shape != (count, width):
                    raise ValueError("span, address and value counts differ")
                return rows, None
            if isinstance(rows, (list, tuple)):
                if len(rows) != count:
                    raise ValueError("span, address and value counts differ")
                return rows, None
            try:
                return None, iter(rows)
            except TypeError as error:
                raise ValueError("span, address and value counts differ") from error

        address_rows, value_rows = map(row_source, (addresses, values))
        keys = np.empty((count, key_width), dtype=np.int8)
        quantized_values = np.empty((count, width), dtype=np.int8)
        block_rows = min(_ROW_BLOCK_ROWS, max(1, count))
        floats = (np.empty((block_rows, width), dtype=np.float64)
                  if isinstance(address_rows[0], np.ndarray) or isinstance(value_rows[0], np.ndarray) else None)
        quantized = np.empty((block_rows, width), dtype=np.int64)
        projected = np.empty((block_rows, key_width), dtype=np.int64)
        magnitude = np.empty((block_rows, key_width), dtype=np.int64)
        mask = np.empty((block_rows, max(width, key_width)), dtype=bool)

        def take_block(source, start, count_):
            rows, iterator = source
            if iterator is None:
                return rows[start:start + count_]
            block = list(islice(iterator, count_))
            if len(block) != count_:
                raise ValueError("span, address and value counts differ")
            return block

        def fill_quantized(source, source_block, count_, destination):
            rows = source[0]
            if floats is None:
                try:
                    source_block = np.asarray(source_block)
                except (TypeError, ValueError, OverflowError) as error:
                    raise ValueError("observation matrix has incorrect width") from error
                if np.iscomplexobj(source_block):
                    raise ValueError("expected real coordinates")
                try:
                    values_float = np.asarray(source_block, dtype=np.float64)
                except (TypeError, ValueError, OverflowError) as error:
                    raise ValueError("observation matrix has incorrect width") from error
                if values_float.shape != (count_, width):
                    raise ValueError("observation matrix has incorrect width")
            else:
                values_float = floats[:count_]
                if isinstance(rows, np.ndarray):
                    np.copyto(values_float, source_block)
                else:
                    for offset, row in enumerate(source_block):
                        if np.iscomplexobj(row):
                            raise ValueError("expected real coordinates")
                        try:
                            row = np.asarray(row, dtype=np.float64)
                        except (TypeError, ValueError, OverflowError) as error:
                            raise ValueError("observation matrix has incorrect width") from error
                        if row.shape != (width,):
                            raise ValueError("observation matrix has incorrect width")
                        np.copyto(values_float[offset], row)
            values_mask = mask[:count_, :width]
            np.isfinite(values_float, out=values_mask)
            if not values_mask.all():
                raise ValueError("coordinates and weights must be finite")
            np.greater(values_float, 1, out=values_mask)
            if values_mask.any():
                raise ValueError("observations exceed the row or [-1, 1] coordinate bound")
            np.less(values_float, -1, out=values_mask)
            if values_mask.any():
                raise ValueError("observations exceed the row or [-1, 1] coordinate bound")
            np.multiply(values_float, _LEVELS, out=values_float)
            np.rint(values_float, out=values_float)
            np.copyto(destination, values_float, casting="unsafe")

        for start in range(0, count, _ROW_BLOCK_ROWS):
            end = min(count, start + _ROW_BLOCK_ROWS)
            size = end - start
            q = quantized[:size]
            p = projected[:size]
            t = magnitude[:size]
            fill_quantized(address_rows, take_block(address_rows, start, size), size, q)
            np.matmul(q, key_map, out=p)
            np.abs(p, out=t)
            np.add(t, _LEVELS // 2, out=t)
            np.floor_divide(t, _LEVELS, out=t)
            np.minimum(t, _LEVELS, out=t)
            np.sign(p, out=p)
            np.multiply(p, t, out=p)
            np.copyto(keys[start:end], p, casting="unsafe")
            fill_quantized(value_rows, take_block(value_rows, start, size), size,
                           quantized_values[start:end])

        sentinel = object()
        for _, iterator in (address_rows, value_rows):
            if iterator is not None and next(iterator, sentinel) is not sentinel:
                raise ValueError("span, address and value counts differ")

        return RowShard(spans, _frozen(keys), _frozen(quantized_values))

    def _parent_scores(self, seed, frontiers, bank):
        if not bank.spans or any(step.receipt.status not in ("ready", "empty") for step in frontiers):
            return np.empty(0, dtype=np.int64)
        scores = np.zeros(len(bank.spans), dtype=np.int64)
        for step in frontiers:
            query = np.frombuffer(step.query, dtype=np.int8).astype(np.int64)
            np.maximum(scores, bank.keys @ query, out=scores)
        for index, span in enumerate(bank.spans):
            if span.source_id == seed.source_id:
                scores[index] = 0
        return scores

    def discover_parent(self, seed, frontiers, bank):
        """Propose one earlier computation using the source-only read trajectory."""
        parents = self.parent_candidates(seed, frontiers, bank, 1)
        return parents[0] if parents else None

    def parent_candidates(self, seed, frontiers, bank, limit):
        """Rank the complete bank and refuse a shortlist that cuts a score tie."""
        scores = self._parent_scores(seed, frontiers, bank)
        positive = scores[scores > 0]
        if not len(positive):
            return ()
        if len(positive) <= limit:
            cutoff = 1
        else:
            edge = np.partition(positive, -limit - 1)[-limit - 1:]
            cutoff = int(np.min(edge[1:]))
            if cutoff - int(edge[0]) <= self._margin:
                return ()
        if int(scores.max()) <= self._margin:
            return ()
        indices = np.flatnonzero(scores >= cutoff)
        return tuple(bank.spans[index] for index in indices[np.argsort(-scores[indices], kind="stable")])

    def read(self, hidden, shards):
        value, mass, step, _ = self._read(hidden, shards)
        return value, mass, step

    def read_withheld_value(self, hidden, shards, seed):
        """Also return a mixture with one selected value set to zero."""
        return self._read(hidden, shards, substitution=(seed, 0))

    def read_with_replacement(self, hidden, shards, seed, value):
        """Return a second mixture with one selected Q8 value replaced."""
        if (not isinstance(value, np.ndarray) or value.dtype != np.int8
                or value.shape != (self._kernel._width,) or np.any(value == -128)):
            raise ValueError("continuation replacement requires an exact Q8 row")
        return self._read(hidden, shards, substitution=(seed, value))

    def _read(self, hidden, shards, *, substitution=None):
        shards = tuple(shards)
        with np.errstate(over="raise", invalid="raise"):
            projected = np.clip(self._kernel._vector(hidden) @ self._kernel._query, -1, 1)
        query = _quantize(projected)
        packed_query = query.astype(np.int8).tobytes()
        # The wide query promotes every dot product to int64.
        scores = np.concatenate([shard.keys @ query for shard in shards]) if shards else np.empty(0, dtype=np.int64)
        positive = scores[scores > 0]
        nominal = int(np.partition(positive, -self._k)[-self._k]) if len(positive) >= self._k else 1
        cutoff = max(1, nominal - self._margin)
        indices = np.flatnonzero(scores >= cutoff)
        eligible = len(indices)
        if not eligible:
            receipt = SelectionReceipt("empty", (), 0, len(scores))
            return None, 0.0, SelectionStep(receipt, packed_query, cutoff), None

        if eligible > self._tie_limit:
            # Keep the greatest scores even when the cutoff group overflows.
            strongest = int(np.partition(scores[indices], -self._tie_limit)[-self._tie_limit])
            better = indices[scores[indices] > strongest]
            tied = indices[scores[indices] == strongest][:self._tie_limit - len(better)]
            indices = np.concatenate((better, tied))
        indices = indices[np.argsort(-scores[indices], kind="stable")]
        ends = np.cumsum([len(shard.spans) for shard in shards])
        selected, values, keys = [], [], []
        transport = isinstance(shards[0], _TransportShard) and self._transport_l1 is not None
        for flat in indices:
            shard_no = int(np.searchsorted(ends, flat, side="right"))
            offset = flat - (ends[shard_no - 1] if shard_no else 0)
            shard = shards[shard_no]
            selected.append(SelectedSpan(shard.spans[offset], int(scores[flat])))
            values.append(shard.values[offset])
            if transport:
                keys.append(shard.keys[offset])
        status, weights = "ready", None
        if eligible > self._tie_limit:
            status = "overflow"
        elif transport:
            weights = _transport_weights(keys, query, self._transport_l1)
            if weights is None:
                status = "unsupported"
        elif competing_values(selected, values, self._margin):
            status = "competing"
        receipt = SelectionReceipt(status, tuple(selected), eligible, len(scores))
        trace = SelectionStep(receipt, packed_query, cutoff)
        if status != "ready":
            return None, 0.0, trace, None

        scores = scores[indices].astype(np.float64) / (_LEVELS ** 2)
        if weights is None:
            with np.errstate(over="ignore", under="ignore"):
                weights = np.exp((scores - scores[0]) / self._temperature)
            weights /= weights.sum()
        values = np.asarray(values)
        full = (weights @ values) / _LEVELS
        alternate = None
        if substitution is not None:
            seed, value = substitution
            for index, hit in enumerate(selected):
                if hit.span == seed:
                    # Ambiguity and normalization were decided using the original rows.
                    values[index] = value
                    alternate = (weights @ values) / _LEVELS
                    break
        return full, float(scores[0]), trace, alternate


def frontier_survives(frontier, changed_sources, revised_shards):
    """Validate a complete forward selection by scoring only revised rows."""
    if frontier.receipt.status not in ("ready", "empty", "competing"):
        return False
    if any(hit.span.source_id in changed_sources for hit in frontier.receipt.selected):
        return False
    query = np.frombuffer(frontier.query, dtype=np.int8).astype(np.int64)
    return all(not np.any(shard.keys @ query >= frontier.cutoff) for shard in revised_shards)
