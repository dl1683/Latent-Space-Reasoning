"""Does a verified first read help find evidence outside the initial pool?

Use training_inputs from embedding_hybrid_controls. Reconstruct the same
restored 6606-source binary map and LocalSearch as embedding_map_session.
Retain the query vector from each session.plan(question) and freeze that
request for every arm. Run on the existing TRAIN questions in order.

    rows.append(compare(bank, search, request, vector, paths))
    # Grade only after all reads, keeping private traces local.
    reasons, counts = score(labels[:560], rows[:560], changed)
    code = score(labels[560:], rows[560:], changed)

For the no-direct breakdown use support_groups(incoming_links(data), labels)
from embedding_support_groups. Include both external and none. Each arm
has a fresh eight-call, 3072-byte ledger. After the first verified read,
Request.record can replan among all active pointers. Exclude every source
in the entire original proposal list, even those skipped by the budget.
Insert the highest ranked outside source after four original proposals.
Resume the old order. The ledger still skips unaffordable spans.

Query ranks all binary source rows against the rotated centered query q.
Residual subtracts (q dot a) a with unit sign code a of the verified
lead source. Wrong substitutes a source halfway around the table.
These arms propose opening spans. Lexical and Follow instead use the
first outside span in up to 128 BM25 results using the question alone
or the question plus the verified lead bytes. Only Follow reads the lead
text for ranking. No additional encoder calls or generated answers.

The scorer uses adaptive_discovery.diagnose for actual verified support
and embedding_plan_audit.diagnose for the initial miss breakdown.
A newly found source requires all labeled intervals for that source.
Unique means no other arm found the same question/source pair. A new
complete set requires all labeled sources and at least one newly found
source. Wins and losses compare whole-question coverage against base.
Changed supports count as misses. Feasibility uses labels in hindsight.

Corrected replay with a restored map and cached 8B vectors. The earlier
query, residual and wrong arms rotated an already rotated query a second
time. Use scores_rotated after the single explicit rotation. All 720
base, lexical and follow traces reproduced exactly. All five outside
policies proposed zero of the 26 missing source pairs, even before the
budget check. The earlier independent plus links arm also verified none of those
26 pairs. Neither test bounds other query formulations or deeper search.

                             Prose /560                    Code /160
                   Outside   Complete   W/L     Bytes     Complete
    Base               0       466      0/0    1465330      151
    Query            514       454      0/12   1473407      148
    Residual         524       455      0/11   1475131      148
    Wrong            515       455      0/11   1471647      148
    Lexical          530       457      1/10   1458874      148
    Follow           519       454      1/13   1477949      148

Outside counts questions with a verified read of an outside source.
All wins came from changes in which original spans fit. On the 380
no-direct prose questions base completed 328 and residual completed 323
(0/5). Do not spend an unconditional slot on these policies.

Of 94 prose misses, 51 could fit a subset of initial proposals, 24 lacked
a source, 14 lacked a span despite all sources being present, one failed
the budget and four had changed support. Of the 24 missing sources, 13
were MuSiQue and 11 were 2Wiki. Of nine code misses, five were selection,
two lacked a source and two had changed support. Separate the selection
problem from the 38 prose cases requiring new sources or spans.
"""
import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_source_map import BinaryRows, rotate
from atlas.benchmarks.verified_opens import OpenLedger, follow_prompt


def outside(order, initial):
    """Select at most one source absent from the entire original ranking."""
    seen = {p.source_id for p in initial}
    return next((p for p in order if p.source_id not in seen), None)


def proposal(bank, search, vector, question, lead, initial, policy):
    if policy in ("lexical", "follow"):
        text = question if policy == "lexical" else follow_prompt(question, lead[1])
        ranked = search._index.shortlist(text, 1000000, "bm25", False, max_opens=128)
        return outside(ranked, initial)

    q = rotate(unit(unit(vector) - bank.center), bank.table.signs)
    i = bank._source_pos[lead[0].source_id]
    if policy == "wrong":
        i = (i + len(bank.pointers) // 2) % len(bank.pointers)
    if policy != "query":
        a = np.unpackbits(bank.table.codes[i]).astype(np.float32) * 2 - 1
        a /= np.sqrt(len(a))
        q = q - (q @ a) * a
    scores = bank.table.scores_rotated(q)
    ids = np.argsort(-scores, kind="stable")
    return outside((bank.pointers[i] for i in ids), initial)


def compare(bank, search, request, vector, paths):
    """One frozen request, one verified lead and one outside proposal per arm."""
    if (bank._binding is not request.preview._binding or search._binding is not bank._binding
            or not isinstance(bank.table, BinaryRows)):
        raise ValueError("expected the same binary map generation")
    traces = {}
    for policy in ("base", "query", "residual", "wrong", "lexical", "follow"):
        def replan(opened, initial):
            extra = proposal(bank, search, vector, request.question, opened[0], initial, policy)
            if extra is None:
                return initial
            return (*initial[:4], extra, *initial[4:])

        ledger = OpenLedger(paths, request.preview.max_calls, request.preview.max_bytes)
        _, trace = request.record(ledger, replan=None if policy == "base" else replan)
        if ledger.verified != len(trace.opened):
            raise RuntimeError("unverified read")
        traces[policy] = trace
    return traces


def score(labels, rows, changed):
    """Offline only. Distinguish verified new evidence from feasible candidates."""
    from collections import Counter, defaultdict
    from atlas.benchmarks.adaptive_discovery import diagnose
    from atlas.benchmarks.embedding_plan_audit import diagnose as classify

    reasons, stats = Counter(), defaultdict(Counter)
    for label, row in zip(labels, rows, strict=True):
        base = row["base"]
        receipts = defaultdict(list)
        for s, a, b in base.opened:
            receipts[s].append((a, b))
        reasons.update(classify([label], [base.initial], [receipts], changed,
                                calls=base.calls, budget=base.budget))
        original = {p[0] for p in base.initial}
        missing = set() if set(label).intersection(changed) else set(label) - original
        outcomes, new = {}, {}
        for name, trace in row.items():
            if (trace.initial != base.initial or trace.opened[:1] != base.opened[:1]
                    or (trace.calls, trace.budget) != (base.calls, base.budget)):
                raise ValueError("expected matched requests")
            result = diagnose(label, trace, changed)
            outcomes[name] = result["complete"]
            outside_ids = {s for s, _, _ in trace.opened if s not in original}
            proposed = {s for s, _, _ in trace.replacement or ()} - original
            if len(proposed) > 1 or not outside_ids.issubset(proposed):
                raise ValueError("expected at most one outside source")
            new[name] = outside_ids if result["new_sources"] else set()
            stats[name].update(
                missing_pairs=len(missing), proposed_hits=len(missing & proposed),
                opened_outside=len(outside_ids), found=result["new_sources"],
                complete=outcomes[name], new_complete=bool(new[name]) and outcomes[name],
                new_feasible=result["initial_feasible"] is False and result["after_prefix_feasible"] is True,
                calls=len(trace.opened), size=sum(b-a for _, a, b in trace.opened))
        for name, hit in outcomes.items():
            other = set().union(*(v for k, v in new.items() if k != name))
            stats[name].update(win=hit and not outcomes["base"], loss=outcomes["base"] and not hit,
                               unique=len(new[name] - other))
    return reasons, dict(stats)
