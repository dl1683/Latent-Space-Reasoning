"""Can verified reads improve the order after the second choice?

See Request.navigate in embedding_map_session.md for the local reader
interface. Use compare(search, request, paths) on the same restored map,
LocalSearch and 720 frozen TRAIN requests as embedding_set_plan. Grade
the returned ordered intervals with embedding_hybrid_controls.assess at
each prefix. Keep traces private. The request already includes the 8B
map and its linked hybrid ranking. The control reader below is lexical.

Keep the lead and original affordable set fixed. At each choice take the
union of indexed terms in all verified UTF-8 passages so far. Missing
terms are question terms absent from that union. Bridge terms are seen
terms outside the question. Score each remaining passage using the
product of (1 + BM25 for missing terms) and (1 + BM25 for bridge terms)
from the resident index. Preserve original order for ties.

Once freezes the entire tail ranking after seeing only the lead. Repeat
updates from the actual verified prefix before each nontrivial choice.
Shifted leaves the first decision intact, then rolls the updated scores
by half the remaining pool length before selection. It controls for
disrupting order. Comparing Repeat with Once isolates the incremental
effect of observing later reads under this scoring rule. No answer model
or unverified candidate text enters the selector.

Verified complete evidence on prose /560 at each read count. Prior is
the linked residual order from embedding_support_groups on the same set.

                     2    3    4    5    6    8    Bytes at four
    Original       237  336  402  435  448  466       892148
    Once           230  305  356  390  421  466       907863
    Repeat         230  319  370  414  442  466       935940
    Shifted        230  246  261  295  325  466       828353
    Prior          273  355  413  437  449  466       892926

At four reads Repeat won/lost 40/26 against Once, 31/63 against Original
and 23/66 against Prior. On the 380 no-direct cases Repeat won/lost
21/20 against Once. Repeat's net improvement over Once came entirely
from 2Wiki (37/23 vs 3/3 on MuSiQue). On CosQA /160, four reads gave
142 original, 118 once, 119 repeat, 115 shifted and 142 prior. All 720
original sequences reproduced. Full verified sets stayed fixed across
all selectors, giving 151/160 for code.

The interface lets a reader react to verified evidence. Repeated lexical
scoring did not beat the original order. Prefix bytes also varied. Keep
this as a comparison, with no change to defaults or claim of discovery.
"""
import numpy as np

from atlas.benchmarks.verified_opens import OpenLedger
from atlas.chunk import tokenize_generic


def selector(search, request, mode):
    """Build a request-local callback. Use once on this request only."""
    if request.preview._binding is not search._binding:
        raise ValueError("expected matching map and search")
    if mode not in ("once", "repeat", "shifted"):
        raise ValueError("unknown update policy")
    index = search._index
    terms = {index.vocab[t] for t in tokenize_generic(request.question) if t in index.vocab}
    frozen = None

    def select(question, opened, choices):
        nonlocal frozen
        if frozen is not None:
            return next(p for p in frozen if p in choices)
        seen = {index.vocab[t] for _, raw in opened
                for t in tokenize_generic(raw.decode()) if t in index.vocab}
        missing = sorted(terms - seen)
        bridge = sorted(seen - terms)
        rows = index.lexical[[index.positions[p.unit_id] for p in choices]]
        def strength(ids):
            return rows[:, ids].sum(axis=1).A1 if ids else np.zeros(len(choices))

        scores = (1 + strength(missing)) * (1 + strength(bridge))
        if mode == "shifted" and len(opened) > 1:
            scores = np.roll(scores, len(scores) // 2)
        order = tuple(choices[i] for i in np.argsort(-scores, kind="stable"))
        if mode == "once":
            frozen = order
        return order[0]

    return select


def compare(search, request, paths):
    rows = {}
    for name in ("base", "once", "repeat", "shifted"):
        ledger = OpenLedger(paths, request.preview.max_calls, request.preview.max_bytes)
        if name == "base":
            pairs = request.read(ledger)
        else:
            pairs = request.navigate(ledger, selector(search, request, name))
        spans = tuple((p.source_id, p.byte_start, p.byte_end) for p, _ in pairs)
        if ledger.verified != len(spans) or set(spans) != set(rows.get("base", spans)):
            raise RuntimeError("verified set changed")
        if name != "base" and spans[:2] != rows.get("once", spans)[:2]:
            raise RuntimeError("first two reads differ across selectors")
        rows[name] = spans
    return rows
