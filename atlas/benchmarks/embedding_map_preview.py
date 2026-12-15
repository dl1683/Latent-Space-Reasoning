"""Private, snapshot-bound read plans. Scores describe ranking, never truth."""
from dataclasses import dataclass, field

from atlas.benchmarks.verified_opens import read_ranked


@dataclass(frozen=True)
class Preview:
    max_calls: int
    max_bytes: int
    _binding: object = field(repr=False)
    _details: tuple = field(repr=False)

    def describe(self):
        """Fresh JSON-ready metadata. Edits to the returned object cannot affect execution."""
        self._binding.validate()
        calls = used = 0
        rows = []
        for p, raw, mapped, lexical, parents, score, votes in self._details:
            size = p.byte_end - p.byte_start
            if calls >= self.max_calls:
                skip = "call_limit"
            elif used + size > self.max_bytes:
                skip = "byte_limit"
            else:
                skip = None
                calls += 1
                used += size
            rows.append(dict(pointer=p.to_dict(), size=size, read=None if skip else calls,
                             skip=skip, raw_rank=raw, map_rank=mapped, search_rank=lexical,
                             expanded_from=[int(v.unit_id) for v in parents],
                             fusion_score=score,
                             link_votes=[dict(unit_id=int(v.unit_id), bonus=b) for v, b in votes],
                             final_score=None if score is None else score + sum(b for _, b in votes)))
        self._binding.validate()
        return dict(snapshot=self._binding.digest, max_calls=self.max_calls, max_bytes=self.max_bytes,
                    planned_calls=calls, planned_bytes=used, candidates=rows)

    def _validator(self, ledger):
        def validate():
            self._binding.validate()
            if (ledger.max_calls, ledger.max_bytes) != (self.max_calls, self.max_bytes):
                raise ValueError("ledger limits differ from preview")

        validate()
        return validate

    def read(self, ledger, question, *, stream=False, stop=None):
        """Execute original pointers only. A stop or early stream close can reduce spend."""
        validate = self._validator(ledger)
        return read_ranked(ledger, question, lambda _: tuple(row[0] for row in self._details),
                           validate=validate, stream=stream, stop=stop)

    def record(self, ledger, question, *, replan=None, stop=None):
        """Return verified pairs and a private adaptive_discovery trace.

        replan(opened, initial) may defer with None or supply one finite
        replacement ranking on this snapshot. An empty ranking ends reads.
        """
        from atlas.benchmarks.adaptive_discovery import record
        from atlas.snapshot import Pointer

        validate = self._validator(ledger)
        initial = tuple(row[0] for row in self._details)

        def replace(opened):
            result = replan(opened, initial)
            if result is None:
                validate()
                return None
            replacement = tuple(result)
            validate()
            snapshot = self._binding.pin.payload
            for p in replacement:
                if (not isinstance(p, Pointer) or p.unit_id not in snapshot.active_ids
                        or snapshot.pointers[p.unit_id] != p):
                    raise ValueError("replacement pointer does not match this generation")
            return replacement

        return record(ledger, question, lambda _: initial, validate=validate, stop=stop,
                      replan=replace if replan is not None else None)


def preview(bank, vector, max_calls, max_bytes, search_order, expand, rerank_links):
    if any(type(n) is not int or n < 0 for n in (max_calls, max_bytes)):
        raise ValueError("expected nonnegative integer limits")
    votes = {}
    if search_order is None:
        if rerank_links:
            raise ValueError("link reranking requires a search order")
        raw = bank.rank(vector, k=max(16, max_calls))
        order, extra = bank._expand(raw) if expand else (raw, ())
        mapped, lexical, scores = order, (), {}
    else:
        order, raw, mapped, extra, lexical, scores = bank._hybrid(
            vector, search_order, expand, rerank_links, votes)
    parents = {}
    for p in extra:
        weights = [(q, bank.mentions.links[bank.pos[q], bank.pos[p]]) for q in raw[:4]]
        strongest = max(w for _, w in weights)
        parents[p] = tuple(q for q, w in weights if w == strongest and w > 0)

    def ranks(seq):
        return {p: i for i, p in enumerate(seq, 1)}

    initial, final, search = ranks(raw), ranks(mapped), ranks(lexical)
    details = tuple((p, initial.get(p), final.get(p), search.get(p), parents.get(p, ()),
                     scores.get(p), tuple(votes.get(p, ()))) for p in order)
    bank._binding.validate()
    return Preview(max_calls, max_bytes, bank._binding, details)
