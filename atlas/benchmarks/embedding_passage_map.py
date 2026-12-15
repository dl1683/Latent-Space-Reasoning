"""Can a source-level 8B plan recover omitted passages under the same budget?

Use the restored MapSession, LocalSearch and mixed TRAIN inputs from
embedding_map_reach. Keep each initial request fixed. The simple arm
works with the existing map and no extra encoder rows.

    read = first_missing(bank)  # once per snapshot
    pairs, trace = read(request, OpenLedger(paths, 8, 3072))

After four verified reads, consider only other passages of those sources
absent from the entire original ranking. First orders them by verified
source order then by byte offset within each source. It promotes one,
then resumes the initial order. The original ledger skips unaffordable
spans. Abstain when the original plan schedules at most four reads.

For the experimental vector controls, retain the exact document encoder
output from the original prepare call in its original span order. Enforce
snapshot and encoder identity externally. The constructor checks shape
only for the supplied rows. The additional codes are private and separate
from the map checkpoint. No additional encoding or labels during ranking.

    side = PassageMap(bank, span_vectors)
    # Per request, using the original encode_query result
    rows.append(side.compare(request, vector, paths))
    # Offline only
    stats = assess(labels[:560], rows[:560], changed)
    possible = sum(opportunity(label, row["base"], side.parts, changed)
                   for label, row in zip(labels, rows, strict=True))

Reuse single-span map codes and add one sign code per passage for the 328
multi-span sources (742 codes, 379904 bytes excluding metadata). Query
promotes the best omitted passage only if its score exceeds every scheduled
read after the first four. Residual first subtracts the ridge reconstruction
of the query from the prefix with unit penalty. Wrong shifts the query by
half its width. Each uses the same rotated centered binary space.

On 560 prose questions the original ranking lacked needed intervals in
14 cases despite proposing all required sources. Only seven previously
infeasible questions could become feasible with one omitted passage from
the first four sources after charging the prefix. This hindsight ceiling
permits perfect remaining selection. Five were 2Wiki and two MuSiQue.

                 Proposed  Read  New  Complete  W/L  Calls    Bytes
    Base                0     0    0       466  0/0   4197  1465330
    First             105    89    6       470  5/1   4190  1468427
    Query              16    11    2       468  2/0   4198  1465111
    Residual            9     8    1       467  1/0   4198  1464923
    Wrong              44    36    0       466  0/0   4199  1466409

New counts required source pairs with all labeled intervals now verified
despite incomplete initial proposals. First completed four new questions
on 2Wiki and one on MuSiQue. Three wins and zero losses were on the 380
cases without a direct heading link between supports. Both query wins
were in that subset. On code all arms completed 151/160. First read three
extra passages there. All 720 base read sequences matched prior receipts.

The simple rule tied the earlier independent-plus-links total on prose.
These are small exploratory effects on reused training cases. They concern
additional spans within known sources only. No new source discovery or
live answer evaluation. No default change.
"""
from collections import defaultdict

import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_source_map import BinaryRows, rotate
from atlas.benchmarks.native_session import _embedding_pointers
from atlas.benchmarks.verified_opens import OpenLedger


def first_missing(bank):
    """Build once and call with a request and fresh ledger. No passage codes needed."""
    binding = bank._binding
    binding.validate()
    parts = defaultdict(list)
    for p in _embedding_pointers(binding):
        parts[p.source_id].append(p)
    binding.validate()

    def replan(opened, initial):
        binding.validate()
        if len(opened) != 4:
            return None
        for lead, _ in opened:
            for p in parts.get(lead.source_id, ()):
                if p not in initial:
                    return (p, *initial)
        return None

    def read(request, ledger, *, stop=None):
        if request.preview._binding is not binding:
            raise ValueError("expected this map generation")
        enough = request.describe()["planned_calls"] > 4
        return request.record(ledger, replan=replan if enough else None, stop=stop)

    return read


class PassageMap:
    """Keep sign codes for individual spans only where aggregation lost detail."""

    def __init__(self, bank, span_vectors):
        bank._binding.validate()
        if not isinstance(bank.table, BinaryRows):
            raise ValueError("expected binary map")
        pointers = _embedding_pointers(bank._binding)
        if np.shape(span_vectors) != (len(pointers), len(bank.center)):
            raise ValueError("expected original encoder rows in span order")
        groups = defaultdict(list)
        for i, p in enumerate(pointers):
            groups[p.source_id].append(i)
        ids = [i for group in groups.values() if len(group) > 1 for i in group]
        self.parts = {s: tuple(pointers[i] for i in group)
                      for s, group in groups.items() if len(group) > 1}
        self.pos = {pointers[i]: j for j, i in enumerate(ids)}
        x = unit(np.asarray(span_vectors)[ids]) - bank.center
        self.codes = np.packbits(rotate(x, bank.table.signs) >= 0, axis=1)
        self.bank = bank
        bank._binding.validate()

    def _code(self, p):
        if p in self.pos:
            return self.codes[self.pos[p]]
        return self.bank.table.codes[self.bank._source_pos[p.source_id]]

    def proposals(self, request, vector):
        bank = self.bank
        if request.preview._binding is not bank._binding:
            raise ValueError("expected this map generation")
        report = request.describe()
        initial = tuple(row[0] for row in request.preview._details)
        scheduled = tuple(p for p, meta in zip(initial, report["candidates"], strict=True)
                          if meta["read"] is not None)
        prefix = scheduled[:4]
        candidates = tuple(dict.fromkeys(p for lead in prefix
                                         for p in self.parts.get(lead.source_id, ())
                                         if p not in initial))
        arms = dict.fromkeys(("first", "query", "residual", "wrong"), None)
        if len(scheduled) <= 4 or not candidates:
            return arms
        arms["first"] = candidates[0]
        q = rotate(unit(unit(vector) - bank.center), bank.table.signs)
        codes = np.stack([self._code(p) for p in (*scheduled, *candidates)])
        x = np.unpackbits(codes, axis=1).astype(np.float32) * 2 - 1
        x /= np.sqrt(x.shape[1])
        lead = x[:4]
        residual = q - lead.T @ np.linalg.solve(np.eye(4) + lead @ lead.T, lead @ q)
        for name, direction in (("query", q), ("residual", residual), ("wrong", np.roll(q, len(q)//2))):
            scores = x @ direction
            winner = len(scheduled) + int(np.argmax(scores[len(scheduled):]))
            if scores[winner] > max(scores[4:len(scheduled)]):
                arms[name] = candidates[winner - len(scheduled)]
        bank._binding.validate()
        return arms

    def compare(self, request, vector, paths):
        arms = self.proposals(request, vector)
        traces = {}
        for name, extra in {"base": None, **arms}.items():
            def replan(opened, initial):
                return (extra, *initial) if len(opened) == 4 else None

            ledger = OpenLedger(paths, request.preview.max_calls, request.preview.max_bytes)
            _, trace = request.record(ledger, replan=replan if extra is not None else None)
            if ledger.verified != len(trace.opened):
                raise RuntimeError("unverified read")
            traces[name] = trace
        return traces


def assess(labels, rows, changed):
    """Separate new verified support from completion by budget reordering."""
    from collections import Counter, defaultdict
    from atlas.benchmarks.adaptive_discovery import diagnose

    stats = defaultdict(Counter)
    for label, row in zip(labels, rows, strict=True):
        base = row["base"]
        original = set(base.initial)
        complete = diagnose(label, base, changed)["complete"]
        for name, trace in row.items():
            if (trace.initial != base.initial or trace.opened[:4] != base.opened[:4]
                    or (trace.calls, trace.budget) != (base.calls, base.budget)):
                raise ValueError("expected matched prefix and plan")
            extra = set(trace.opened) - original
            if len(extra) > 1 or not {s for s, _, _ in extra} <= {p[0] for p in base.opened[:4]}:
                raise ValueError("expected only one additional passage of a prefix source")
            result = diagnose(label, trace, changed)
            hit = result["complete"]
            stats[name].update(
                complete=hit, win=hit and not complete, loss=complete and not hit,
                proposed=trace.replacement is not None, read=bool(extra),
                new=result["new_spans"], recovered=hit and bool(result["new_spans"]),
                calls=len(trace.opened), size=sum(b - a for _, a, b in trace.opened))
    return dict(stats)


def opportunity(label, base, parts, changed):
    """Label-aware ceiling for one additional passage after four actual reads."""
    from dataclasses import replace
    from atlas.benchmarks.adaptive_discovery import diagnose

    baseline = diagnose(label, base, changed)
    if baseline["changed"] or baseline["initial_feasible"] or len(base.opened) <= 4:
        return False
    prefix = base.opened[:4]
    for source, _, _ in prefix:
        for p in parts.get(source, ()):
            span = (source, p.byte_start, p.byte_end)
            if span in base.initial:
                continue
            trial = replace(base, prefix_count=4, opened=prefix, replacement=(span, *base.initial))
            if diagnose(label, trial, changed)["after_prefix_feasible"]:
                return True
    return False
