"""Experimental pointer readout from exact or windowed corpus prefill.

The last decoder layer's values are contextual and have no rotary position
transform. Compare span means with the last two private query rows in that
same space. This is a similarity hypothesis, not attention attribution.
"""
from bisect import bisect_left, bisect_right
from functools import cached_property, partial
from hashlib import sha256
import math
from time import perf_counter
from typing import Mapping, NamedTuple, Sequence

import torch
from torch.nn.functional import normalize

from atlas.kv_reader import _extract_cache_layer_kv, serialize_exact_prefix_units
from atlas.native_generate import _query_forward
from atlas.snapshot import Pointer


def _check_scale(temperature, weight):
    if (any(type(v) not in (float, int) or not math.isfinite(v) for v in (temperature, weight))
            or temperature <= 0 or weight < 0):
        raise ValueError("expected positive temperature and nonnegative weight, both finite")


class EvidencePlan(NamedTuple):
    """Offline labels keyed by question. Document names follow writer order.

    Supply the complete query-blind pointer table and (required, negative)
    pointer sets per question. Only explicitly judged negatives compete.
    Optional preferred subsets order required spans for first-read utility.
    Optional read_limits map prompts to (remaining opens, already read pointer).
    """
    names: Sequence[str]
    pointers: Sequence[Pointer]
    labels: Mapping[str, tuple[Sequence[Pointer], Sequence[Pointer]]]
    temperature: float
    weight: float
    preferred: Mapping[str, Sequence[Pointer]] | None = None
    read_limits: Mapping[str, tuple[int, Pointer | None]] | None = None

    def prepare(self, reader, ids, documents, questions, *, offsets=None, coverage=None):
        _check_scale(self.temperature, self.weight)
        if self.preferred is not None and not self.preferred.keys() <= self.labels.keys():
            raise ValueError("unknown question in preferred evidence")
        if self.read_limits is not None and self.read_limits.keys() != self.labels.keys():
            raise ValueError("expected read limits for exactly the labeled questions")
        sources = {n: d.encode() for n, d in zip(self.names, documents, strict=True)}
        if len(sources) != len(documents) or len(set(self.pointers)) != len(self.pointers):
            raise ValueError("duplicate source names or pointers")
        for p in self.pointers:
            data = sources.get(p.source_id)
            if (data is None or not 0 <= p.byte_start < p.byte_end <= len(data)
                    or sha256(data[p.byte_start:p.byte_end]).hexdigest() != p.sha256):
                raise ValueError("pointer does not match writer documents")
        builder = ValueBuilder(reader, ids, documents, self.names, self.pointers,
                               offsets=offsets, coverage=coverage)
        covered = {p for p, _, _ in builder.spans}
        aligned = []
        for question in questions:
            positive, negative = self.labels.get(question, ((), ()))
            pos, neg = frozenset(positive), frozenset(negative)
            if not pos or not neg or pos & neg or not (pos | neg) <= covered:
                raise ValueError("expected disjoint covered evidence labels for every question")
            aligned.append((pos, neg))
        return builder, aligned


def _ranges(reader, ids, documents, names, pointers, *, offsets=None):
    """Prefer whole tokens. For a fragment, use overlapping in-document tokens."""
    text = reader.sink_prefix + serialize_exact_prefix_units(documents)
    if offsets is None:
        encoded = reader.tokenizer(text, add_special_tokens=True, truncation=False,
                                   return_offsets_mapping=True, return_tensors="pt")
        if not torch.equal(encoded["input_ids"], ids):
            raise ValueError("offset tokenization differs from the exact prefix")
        offsets = encoded["offset_mapping"][0].tolist()
    if len(offsets) != ids.shape[1]:
        raise ValueError("incomplete token offsets")
    starts, ends = [], []
    for start, end in offsets[reader.sink_len:]:
        if (not 0 <= start < end <= len(text)
                or (starts and (start < starts[-1] or end < ends[-1]))):
            raise ValueError("nonmonotonic token offsets")
        starts.append(start)
        ends.append(end)
    cursor = len(reader.sink_prefix)
    bounds = {}
    for name, doc in zip(names, documents, strict=True):
        # Header length includes the UTF-8 byte count, offsets count characters.
        first = text.index("\n", cursor) + 1
        cursor = first + len(doc) + len("\n</doc>\n")
        byte_offsets = [0]
        for char in doc:
            byte_offsets.append(byte_offsets[-1] + len(char.encode()))
        bounds[name] = first, byte_offsets
    if cursor != len(text):
        raise ValueError("unexpected document framing")
    for p in pointers:
        base, offsets = bounds[p.source_id]
        left = bisect_left(offsets, p.byte_start)
        right = bisect_left(offsets, p.byte_end)
        if (right >= len(offsets) or not 0 <= left < right
                or offsets[left] != p.byte_start or offsets[right] != p.byte_end):
            raise ValueError("invalid source byte boundaries")
        start = bisect_left(starts, base + left)
        end = bisect_right(ends, base + right)
        if start >= end:
            # A short tail can cut through a single word and end just before
            # punctuation fused with a frame newline. Permit context across
            # the chunk boundary, never across a document or framing boundary.
            start = max(bisect_right(ends, base + left), bisect_left(starts, base))
            end = min(bisect_left(starts, base + right), bisect_right(ends, base + len(offsets) - 1))
        if start < end:
            yield p, reader.sink_len + start, reader.sink_len + end


class ValueWindow(NamedTuple):
    """Uncentered per-fragment sums for one verified writer window."""
    parts: tuple[tuple[int, int, int], ...]
    sums: torch.Tensor


class ValueBuilder:
    """Accumulate span means before each writer bank is dropped."""

    def __init__(self, reader, ids, documents, names, pointers, *, coverage=None, offsets=None):
        ranges = _ranges(reader, ids, documents, names, pointers, offsets=offsets)
        self.spans = sorted(ranges, key=lambda span: span[1])
        self.header = self.cursor = reader.sink_len
        self.total = ids.shape[1]
        if coverage is not None:
            # Offline crossover: the caller feeds only identical middle
            # windows. Exclude every pointer touching either intervention.
            self.cursor, self.total = coverage
            if not self.header <= self.cursor < self.total <= ids.shape[1]:
                raise ValueError("invalid token coverage")
            self.spans = [(p, a, b) for p, a, b in self.spans if self.cursor <= a and b <= self.total]
        if len(self.spans) < 2:
            raise ValueError("need two spans with complete token coverage")
        self.first = 0
        self.sums = None

    def _parts(self, stop):
        for i in range(self.first, len(self.spans)):
            _, start, end = self.spans[i]
            if start >= stop:
                break
            if end > self.cursor:
                left = self.header + max(start, self.cursor) - self.cursor
                right = self.header + min(end, stop) - self.cursor
                yield i, left, right

    def _advance(self, stop):
        while self.first < len(self.spans) and self.spans[self.first][2] <= stop:
            self.first += 1
        self.cursor = stop

    def restore(self, saved: ValueWindow, length, device):
        """Caller verifies token digest and writer identity. Reject changed pooling boundaries."""
        stop = self.cursor + length - self.header
        if not self.cursor < stop <= self.total or tuple(self._parts(stop)) != saved.parts:
            return False
        rows = saved.sums.to(device)
        if self.sums is None:
            self.sums = rows.new_zeros((len(self.spans), rows.shape[1]))
        for (i, _, _), row in zip(saved.parts, rows, strict=True):
            self.sums[i].add_(row)
        self._advance(stop)
        return True

    def append(self, bank, *, checkpoint=False):
        values = bank[1][-1]
        stop = self.cursor + bank[2] - self.header
        if values.ndim != 3 or values.shape[1] != bank[2] or not self.cursor < stop <= self.total:
            raise ValueError("invalid native value window")
        if self.sums is None:
            self.sums = torch.zeros(len(self.spans), values.shape[0] * values.shape[2],
                                    device=values.device, dtype=torch.float32)
        parts = tuple(self._parts(stop))
        if checkpoint:
            rows = self.sums.new_empty((len(parts), self.sums.shape[1]))
        for j, (i, left, right) in enumerate(parts):
            delta = values[:, left:right].float().sum(1).flatten()
            self.sums[i].add_(delta)
            if checkpoint:
                rows[j].copy_(delta)
        self._advance(stop)
        if checkpoint:
            return ValueWindow(parts, rows.detach().cpu())

    def finish(self):
        if self.cursor != self.total or self.first != len(self.spans):
            raise ValueError("incomplete value coverage")
        lengths = self.sums.new_tensor([end - start for _, start, end in self.spans])
        return ValueIndex(tuple(p for p, _, _ in self.spans), self.sums / lengths[:, None])


class _PackedRows(NamedTuple):
    codes: torch.Tensor
    scales: torch.Tensor

    @classmethod
    def pack(cls, rows):
        scales = rows.abs().amax(dim=1, keepdim=True) / 127
        scales.masked_fill_(scales == 0, 1.)
        return cls((rows / scales).round().clamp_(-127, 127).to(torch.int8), scales.flatten())

    def project(self, vector):
        # Bound transient float storage even for a large corpus.
        block = max(1, (1 << 20) // self.codes.shape[1])
        return torch.cat([part.float() @ vector for part in self.codes.split(block)]) * self.scales


class PackedEmbeddings:
    """Inference-only int8 rows, optionally in a corpus-fitted singular basis.

    Fit on final document vectors only. Keep projected row lengths so the
    dot products approximate the original scores without a second cosine
    normalization. The ranker needs no training examples or query history.
    """

    @staticmethod
    def _fit_basis(rows, rank):
        if type(rank) is not int or not 1 <= rank <= min(rows.shape):
            raise ValueError("projection rank must fit the document matrix")
        return torch.linalg.svd(rows, full_matrices=False)[2][:rank]

    @classmethod
    @torch.no_grad()
    def shared(cls, joint, centered, rank):
        """Fit once on centered rows and project both views before rounding."""
        basis = cls._fit_basis(centered, rank)
        primary = cls.from_packed(_PackedRows.pack(joint @ basis.T), _PackedRows.pack(basis))
        return primary, _PackedRows.pack(centered @ basis.T)

    @torch.no_grad()
    def __init__(self, rows, projection_rank=None):
        self.basis = None
        if projection_rank is not None:
            basis = self._fit_basis(rows, projection_rank)
            rows = rows @ basis.T
            self.basis = _PackedRows.pack(basis)
        self.documents = _PackedRows.pack(rows)

    @classmethod
    def from_packed(cls, documents, basis):
        """Restore validated factors without dequantizing or refitting."""
        obj = cls.__new__(cls)
        obj.documents, obj.basis = documents, basis
        return obj

    @property
    def tensor_bytes(self):
        return sum(t.nbytes for group in (self.documents, self.basis) if group is not None for t in group)

    def scores(self, query):
        if self.basis is not None:
            query = self.basis.project(query)
        return self.documents.project(query)


class ValueIndex:
    """Retain one centered vector per covered pointer. No token IDs."""

    def __init__(self, pointers, matrix):
        self.pointers = pointers
        self.center = matrix.mean(0)
        self.rows = normalize(matrix - self.center, dim=1)
        if not torch.isfinite(self.rows).all():
            raise ValueError("nonfinite corpus values")

    @classmethod
    def from_centered(cls, pointers, rows, center):
        """Restore already normalized rows without a second centering pass."""
        if (len(pointers) < 2 or len(set(pointers)) != len(pointers)
                or center.ndim != 1 or not center.numel() or rows.shape != (len(pointers), center.numel())
                or rows.device != center.device or rows.dtype != torch.float32 or center.dtype != torch.float32
                or not torch.isfinite(rows).all() or not torch.isfinite(center).all()):
            raise ValueError("invalid centered value table")
        result = cls.__new__(cls)
        result.pointers, result.rows, result.center = tuple(pointers), rows, center
        return result

    @torch.no_grad()
    def joint(self, graph):
        """Compile one-hop incoming context into a second table before queries.

        Each destination receives a weighted mean of its cross-source
        predecessors. Cap the incoming mass at one so a weak edge cannot
        dominate an isolated span. Retain the original query center.
        Uncovered spans have no vector and cannot transmit context.
        """
        import numpy as np

        if len(self._positions) != len(self.pointers):
            raise ValueError("duplicate pointers in evidence index")
        positions = {p: i for i, p in enumerate(graph.index.pointers)}
        if not self._positions.keys() <= positions.keys():
            raise ValueError("phrase graph does not cover the indexed pointers")
        order = [positions[p] for p in self.pointers]
        incoming = graph.links[order][:, order].T.tocsr()
        mass = np.maximum(1., incoming.sum(axis=1).A1)
        incoming = incoming.multiply((.5 / mass)[:, None]).tocsr().astype(np.float32)
        # Keep sparse work on CPU, bounded by the retained graph and one
        # auxiliary table. No donor forward or corpus-wide dense adjacency.
        context = torch.from_numpy(incoming @ self.rows.cpu().numpy()).to(self.rows.device)
        rows = normalize(context.add_(self.rows), dim=1)
        return ValueIndex.from_centered(self.pointers, rows, self.center)

    def rank(self, reader, gated, bank, memory, ids, transition, k):
        return self.readout(reader, gated, bank, memory, ids, transition, k)["pointers"]

    def _forward(self, reader, gated, bank, memory, ids, transition, *, pause=False):
        if type(pause) is not bool or (pause and transition is not None):
            raise ValueError("pause requires no transition")
        out, length, _ = _query_forward(
            reader, bank, ids, partial(gated.trunk_forward, memory=memory),
            pos_base=0 if bank is None else bank[2], latent_steps=2,
            update="pause" if pause else "feedback", transition=transition)
        return out.past_key_values, length

    def rank_pair(self, other, reader, gated, memory, ids, transition, k):
        """Offline layout comparison on one private, prefix-free query."""
        if self.pointers != other.pointers:
            raise ValueError("expected identical ordered pointer tables")
        cache, length = self._forward(reader, gated, None, memory, ids, transition)
        return tuple(table.score(cache, reader.n_layers, length, k)[0] for table in (self, other))

    def readout(self, reader, gated, bank, memory, ids, transition, k, *, step_diagnostics=False, pause=False,
                joint_index=None):
        """For the pause control repeat the last prompt embedding at both private positions."""
        cache, length = self._forward(reader, gated, bank, memory, ids, transition, pause=pause)
        start = perf_counter()
        pointers, scores = self.score(cache, reader.n_layers, length, k)
        result = dict(pointers=pointers, pointer_scores=scores, indexed_spans=len(self.pointers))
        if joint_index is not None:
            if joint_index.center is not self.center or joint_index.pointers != self.pointers:
                raise ValueError("joint readout requires the same value table origin")
            joint, similarities = joint_index.score(cache, reader.n_layers, length, k)
            result["joint"] = dict(pointers=joint, pointer_scores=similarities,
                                   table_bytes=joint_index.rows.nbytes)
        if step_diagnostics:
            result["feedback_step_rankings"] = tuple(
                dict(pointers=p, pointer_scores=s) for p, s in self.score_steps(cache, reader.n_layers, length, k))
        result["readout_ms"] = (perf_counter() - start) * 1000
        return result

    def score(self, cache, layers, length, k):
        """Read the two private update rows before any generated token enters the cache."""
        scores = self._scores(cache, layers, length)
        return self._rank_scores(scores, k)

    def score_steps(self, cache, layers, length, k):
        """Diagnostic only: rank each feedback row without a new forward or source read."""
        values = _extract_cache_layer_kv(cache, layers - 1)[1]
        if length < 2 or values.ndim != 4 or values.shape[0] != 1 or values.shape[2] != length:
            raise RuntimeError("unexpected private query cache layout")
        queries = values[0, :, -2:].float().transpose(0, 1).reshape(2, -1) - self.center
        scores = normalize(queries, dim=1) @ self.rows.T
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite query values")
        return tuple(self._rank_scores(row, k) for row in scores)

    def _rank_scores(self, scores, k):
        if scores.max() == scores.min():
            return (), ()
        order = torch.argsort(scores, descending=True, stable=True)[:k]
        return tuple(self.pointers[i] for i in order.tolist()), tuple(scores[order].tolist())

    def _scores(self, cache, layers, length, *, selection=None, _feedback_ok=None):
        values = _extract_cache_layer_kv(cache, layers - 1)[1]
        if length < 2 or values.ndim != 4 or values.shape[0] != 1 or values.shape[2] != length:
            raise RuntimeError("unexpected private query cache layout")
        query = values[0, :, -2:].float().mean(1).flatten() - self.center
        rows = self.rows if selection is None else self.rows.index_select(0, selection)
        scores = rows @ normalize(query, dim=0)
        valid = torch.isfinite(scores).all()
        if _feedback_ok is not None:
            valid = valid & _feedback_ok
        if not valid:
            raise ValueError("nonfinite query values or transition output")
        return scores

    @cached_property
    def _positions(self):
        # Build only for supervision or pointer-to-pointer exploration.
        positions = {p: i for i, p in enumerate(self.pointers)}
        if len(positions) != len(self.pointers):
            raise ValueError("duplicate pointers in evidence index")
        return positions

    @torch.no_grad()
    def neighbors(self, pointer, k):
        """Suggest spans in other sources by positive centered value similarity."""
        if type(k) is not int or k < 1:
            raise ValueError("expected a positive neighbor count")
        if not isinstance(pointer, Pointer):
            raise TypeError("expected an Atlas pointer")
        pos = self._positions.get(pointer)
        if pos is None:
            raise ValueError("pointer is not indexed in this generation")
        scores = self.rows @ self.rows[pos]
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite neighbor scores")
        order = torch.argsort(scores, descending=True, stable=True)
        result = []
        for i in order[scores[order] > 0].tolist():
            candidate = self.pointers[i]
            if candidate.source_id != pointer.source_id:
                result.append(candidate)
                if len(result) == k:
                    break
        return tuple(result)

    def supervise(self, positives, *, temperature, weight, negatives=None, preferred=None, read_limit=None):
        """Bind one question's complete set of required pointers for offline training.

        The caller supplies an immutable, query-blind index for this exact
        corpus, frozen donor and tokenization. For partial labels pass explicit
        negative pointers. Omit negatives only for exhaustive labels.
        With read_limit=(k, seed), unjudged spans also affect a detached
        full-table cutoff. Only the weakest positive receives its gradient.
        This surrogate assumes every k-span selection fits the byte budget.
        """
        if self.rows.requires_grad or self.center.requires_grad or self.rows.is_inference():
            raise ValueError("expected frozen value rows created outside inference mode")
        _check_scale(temperature, weight)
        required = set(positives)
        positions = self._positions
        if not required or len(required) == len(self.pointers) or any(p not in positions for p in required):
            raise ValueError("expected known positive pointers and at least one negative")
        indices = sorted(positions[p] for p in required)
        preference = None
        if preferred is not None:
            leads = set(preferred)
            if not leads or not leads < required:
                raise ValueError("preferred evidence must be a nonempty strict subset of positives")
            preference = [i for i, j in enumerate(indices) if self.pointers[j] in leads]
            others = [i for i in range(len(indices)) if i not in preference]
        selection = None
        if negatives is not None:
            pool = set(negatives)
            if not pool or pool & required or any(p not in positions for p in pool):
                raise ValueError("expected known negative pointers disjoint from positives")
            # Keep only row IDs per question. The center still uses the whole
            # corpus, and both fitted arms draw from the same frozen table.
            judged = sorted(positions[p] for p in pool)
            selection = torch.tensor(indices + judged, dtype=torch.long, device=self.rows.device)

        cutoff_rank = None
        if read_limit is not None:
            k, seed = read_limit
            if (type(k) is not int or k < len(indices) or selection is None
                    or (seed is not None and (seed not in positions or seed in required or seed in pool))):
                raise ValueError("expected feasible read limit, explicit negatives and an excluded seed")
            if k < len(self.pointers) - int(seed is not None):
                # At most k-m other spans may precede the last of m required spans.
                cutoff_rank = k - len(indices) + 1
                excluded = indices + ([] if seed is None else [positions[seed]])
                excluded = torch.tensor(excluded, dtype=torch.long, device=self.rows.device)

        def loss(cache, layers, length, *, _capture=None, _feedback_ok=None):
            full = None
            if cutoff_rank is not None:
                full = self._scores(cache, layers, length, _feedback_ok=_feedback_ok)
                scores = full.index_select(0, selection)
            else:
                scores = self._scores(cache, layers, length, selection=selection, _feedback_ok=_feedback_ok)
            if not scores.requires_grad:
                raise RuntimeError("feedback values detached from the training graph")
            if _capture is not None:
                # Parity checks always compare the full serving ranking, while
                # exercising the same loss and backward path as ordinary fitting.
                with torch.no_grad():
                    if full is not None:
                        _capture(self, full.detach())
                    else:
                        _capture(self, scores.detach() if selection is None else self._scores(cache, layers, length))
            logits = scores.float() / temperature
            # Preserve the full evidence loss even when ordering the first read.
            if selection is None:
                competitors = logits.clone()
                competitors[indices] = -torch.inf
                positives = logits[indices]
            else:
                positives, competitors = logits[:len(indices)], logits[len(indices):]
            cost = torch.nn.functional.softplus(competitors.logsumexp(0) - positives).mean()
            if cutoff_rank is not None:
                outside = full.detach().index_fill(0, excluded, -torch.inf)
                boundary = outside.topk(cutoff_rank).values[-1]
                cost = cost + (boundary / temperature - positives.min()).clamp_min(0)
            if preference is not None:
                gaps = positives[others][:, None] - positives[preference][None, :]
                cost = cost + torch.nn.functional.softplus(gaps).mean()
            if not torch.isfinite(cost * weight):
                raise FloatingPointError("nonfinite pointer loss")
            return cost * weight

        return loss
