"""Where are the sources absent from the entire 8B hybrid proposal list?

Offline diagnosis of 26 unchanged TRAIN question/source pairs missing from
the 720 initial plans of embedding_map_reach. Rebuild the identical bits
bank from prepared = prepare(atlas, directory, data, docs). Preserve the
source vectors prepared[2]. Use LocalSearch(bank, data), the same cached
query function, trusted paths, training_inputs and prior base traces.

    misses = list(audit(bank, search, prepared[2], questions, query,
                        paths, labels, changed, [r["base"] for r in rows]))

Only the offline audit selects cases by label. Each has one missing source.
It verifies the first four reads again. Per target return global position
and position after excluding every initial source, including skipped ones.
Scores are per source, using the highest ranked span for lexical methods.
Missing scores have no rank. Stable ties follow pointer order.

Raw uses independent 8B source cosine, bits the centered sign map and BM
the lexical index's question BM25. Aff takes the strongest BM25 match to
any of the four verified spans, ignoring terms in the question. Near uses
the strongest independent source cosine to any of the four sources. Link
uses explicit outgoing heading weights from those sources.

             Global rank at most       Outside rank at most
                 16     128             1    4    8    32   128
    Raw           1      16             0    0    2     9    17
    Bits          0      12             0    2    5     7    14
    BM            0       6             0    0    0     2     6
    Aff           4      12             1    3    3     7    12
    Near          3      12             0    2    4     7    13
    Link          0       0             0    0    0     0     0
    Union                               1    6    8    13    23

Union takes up to k from EACH ranking. The numbers describe candidate
availability, with neither a common pool size nor a selector. None of
the 26 had a direct heading edge from the four actual prefix sources.

For each miss call feasible(base, label, [opening], after) with the true
missing source opening span from bank.pointers. The entire labeled set
could fit for 26/24/21 cases after zero/two/four actual opens if given
that extra pointer and perfect selection of remaining reads. These are
hindsight ceilings. At four opens, 19 of the 21 appear in the union at
128 per ranking. Bits plus Aff alone cover 16 of those 21 at 128 each.
This budget calculation never uses a four-read signal to rank earlier.

Separately run compare(bank, search, request, paths) on every frozen
request from embedding_map_reach. Use its score function on these traces.
After four opens, promote the strongest Aff span outside the initial
sources then resume. Unmasked retains question terms. Aligned requires
the new source to beat every remaining scheduled source in maximum
binary sign similarity to the four prefix sources. Shifted rolls the
prefix coordinates by half the width before that comparison. No change
when four or fewer reads fit. Rank inspection preceded this replay.

All 720 base read sequences matched prior receipts. Outside counts
verified reads of a source absent from the entire original ranking.
New requires a verified, fully covered previously absent support source.

                   Prose /560                            Code /160
                 Outside   New   Complete  W/L   Bytes    Complete
    Base              0      0      466    0/0  1465330     151
    Overlap         503      1      458   2/10  1481131     148
    Unmasked        502      0      457   1/10  1481404     148
    Aligned          63      0      465    0/1  1465836     151
    Shifted         116      0      461    1/6  1465661     151

Overlap recovered one previously missing MuSiQue source and completed
that question. It was in the no-direct-heading subset. The second win
came from changed packing of original proposals. Aligned prevented most
displacements but rejected the only real discovery. No method recovered
a missing code source. These are reused TRAIN cases, with a lexical
discovery and no demonstrated net gain. Keep serving behavior unchanged.
"""
import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.verified_opens import OpenLedger
from atlas.chunk import tokenize_generic


def _order(scores, pointers, *, positive=False):
    ids = np.argsort(-scores, kind="stable")
    return tuple(dict.fromkeys(pointers[i].source_id for i in ids if not positive or scores[i] > 0))


def overlap(index, prefix, question):
    x = index.lexical
    ids = [index.positions[p.unit_id] for p in prefix]
    terms = [index.vocab[t] for t in set(tokenize_generic(question)) if t in index.vocab]
    mask = x[ids].sign().tolil()
    if terms:
        mask[:, terms] = 0
    return (x @ mask.tocsr().T).toarray().max(axis=1)


def rankings(bank, search, source_rows, question, vector, prefix):
    """Return full source orders. The sparse arms exclude zero-score rows."""
    if bank._binding is not search._binding or not prefix:
        raise ValueError("expected a matching map and nonempty prefix")
    bank._binding.validate()
    index = search._index
    affinity = overlap(index, prefix, question)
    lexical = index._scores(question, "bm25")
    leads = [bank._source_pos[p.source_id] for p in prefix]
    scores = source_rows @ unit(vector)
    near = (source_rows @ source_rows[leads].T).max(axis=1)
    links = bank.mentions.links[leads].max(axis=0).toarray().ravel()
    return dict(raw=_order(scores, bank.pointers),
                bits=tuple(p.source_id for p in bank.rank(vector, k=len(bank.pointers))),
                bm=_order(lexical, index.pointers, positive=True),
                aff=_order(affinity, index.pointers, positive=True),
                near=_order(near, bank.pointers),
                link=_order(links, bank.pointers, positive=True))


def positions(order, original, target):
    """One-based global rank and rank after excluding all initial source IDs."""
    if target in original:
        raise ValueError("expected a missing source")
    for i, source in enumerate(order):
        if source == target:
            return i + 1, 1 + sum(s not in original for s in order[:i])
    return None, None


def audit(bank, search, source_rows, questions, query, paths, labels, changed, traces):
    """Restrict the offline diagnostic to unchanged questions with missing sources."""
    pointers = {(p.source_id, p.byte_start, p.byte_end): p for p in search._index.pointers}
    for i, (question, label, base) in enumerate(zip(questions, labels, traces, strict=True)):
        if changed.intersection(label):
            continue
        initial = {s for s, _, _ in base.initial}
        missing = set(label) - initial
        if not missing:
            continue
        prefix = [pointers[tuple(t)] for t in base.opened[:4]]
        ledger = OpenLedger(paths, base.calls, base.budget)
        for p in prefix:
            if ledger.open(p.source_id, p.byte_start, p.byte_end, p.sha256) is None:
                raise RuntimeError("unverified prefix")
        orders = rankings(bank, search, source_rows, question, query(question), prefix)
        for target in sorted(missing):
            yield i, {name: positions(order, initial, target) for name, order in orders.items()}


def compare(bank, search, request, paths):
    """Attempt one new source after four verified spans. Use a fresh ledger per arm."""
    if request.preview._binding is not bank._binding or search._binding is not bank._binding:
        raise ValueError("expected a matching request and search")
    report = request.describe()
    scheduled = tuple(row[0] for row, meta in zip(request.preview._details, report["candidates"], strict=True)
                      if meta["read"] is not None)
    traces = {}
    for policy in ("base", "overlap", "unmasked", "aligned", "shifted"):
        def replan(opened, initial):
            if len(opened) != 4 or len(scheduled) <= 4:
                return None
            prefix = tuple(p for p, _ in opened)
            index = search._index
            scores = overlap(index, prefix, request.question if policy != "unmasked" else "")
            blocked = {p.source_id for p in initial}
            best = next((index.pointers[i] for i in np.argsort(-scores, kind="stable")
                         if scores[i] > 0 and index.pointers[i].source_id not in blocked), None)
            if best is None:
                return None
            if policy in ("aligned", "shifted"):
                ids = [bank._source_pos[p.source_id] for p in (*scheduled, best)]
                x = np.unpackbits(bank.table.codes[ids], axis=1).astype(np.float32) * 2 - 1
                leads = x[:4] if policy == "aligned" else np.roll(x[:4], x.shape[1] // 2, axis=1)
                affinity = (x[4:] @ leads.T).max(axis=1)
                if affinity[-1] <= max(affinity[:-1]):
                    return None
            return (best, *initial)

        ledger = OpenLedger(paths, request.preview.max_calls, request.preview.max_bytes)
        _, trace = request.record(ledger, replan=None if policy == "base" else replan)
        if trace.opened[:4] != traces.get("base", trace).opened[:4] or ledger.verified != len(trace.opened):
            raise RuntimeError("expected verified matched prefix")
        traces[policy] = trace
    return traces


def feasible(base, label, spans, after):
    """Hindsight only. Allow all spans of one missing source after a sunk prefix."""
    from dataclasses import replace
    from atlas.benchmarks.adaptive_discovery import diagnose

    if not 0 <= after <= len(base.opened):
        raise ValueError("invalid prefix")
    extra = tuple((p.source_id, p.byte_start, p.byte_end) for p in spans)
    trial = replace(base, prefix_count=after, opened=base.opened[:after],
                    replacement=(*extra, *base.initial))
    return diagnose(label, trial)["after_prefix_feasible"]
