"""Offline upper bounds for one adaptive span promotion. Never serve labels.

Search-only reference on native_facet_panel.panels, both strata, using
LocalSearch(question) and adaptive_discovery.record with a fresh OpenLedger
at each budget. After reads use embedding_sentence_audit.annotations on the
two original cases per bank. Pass the complete active span list and the
unchanged trace to sentence_opportunity. Counts below sum over 8 banks
and 16 questions per stratum. All limits condition on the first two opens.

Sources  Calls/bytes  Sentences   One  Free  Improvable    Complete/one/free
      4       3/1536      31/65    41    41    9 in 7 banks        0/0/0
      4       4/2048      34/65    49    56   14 in 8 banks        0/0/7
      2       3/1536      29/32    29    29    0 in 0 banks      13/13/13
      2       4/2048      29/32    32    32    3 in 3 banks      13/16/16

One permits a single promotion before resuming the original order. Free
permits any affordable suffix. Improvable counts possible sentence gains
with one promotion. These are hindsight ceilings on lexical prefixes.

For an admitted 8B acquisition, use native_facet_reads.evaluate with
framed=True, include_factorial=True, include_suffix=True and the separately
predeclared boundary_limit. Keep results, SDPA errors and audit per bank.
Use paired_report(labels, results, audit) on the same two questions in
that order. Report both drift maxima and recompute reach from each bank's
actual linked traces. Count positive and negative per-question deltas
separately, keeping each pair together for any resampling per stratum.
Three calls grade sentences, four calls grade complete sets. Suffix arms
and interaction contrasts are secondary. No neural results reported here.
"""
from collections import Counter, defaultdict
from itertools import combinations

from atlas.benchmarks.discovery_audit import _covers, _intervals
from atlas.benchmarks.embedding_sentence_audit import covered


def paired_report(labels, results, audit):
    """One pinned bank, two questions. Keep banks intact when aggregating.

    Only call after the final verified read. No source IDs in the report.
    Positive interaction means updating beyond the lead helped the joint
    representation more than it helped the position-matched isolated one.
    """
    from atlas.benchmarks.embedding_hybrid_controls import assess

    if len(labels) != 2:
        raise ValueError("expected two questions sharing one bank")
    report = {}
    for cap in (3, 4):
        reach = Counter()
        deltas = {}
        metric = "sentences" if cap == 3 else "full"
        for label, row, trace in zip(labels, results[cap], audit["traces"][cap], strict=True):
            if (trace.calls != cap or trace.budget != 512 * cap
                    or trace.opened != row["linked"]):
                raise ValueError("expected matching linked trace")
            bounds = sentence_opportunity(label, audit["active"], trace)
            reach.update(bounds)
            _, scores = assess([label], [row], set(), prefix=cap)
            values = {name: score[metric] for name, score in scores.items()}
            for prefix in ("", "suffix_"):
                joint = values[prefix+"joint"]
                separate = values[prefix+"separate"]
                contrasts = {
                    "joint_minus_isolated": joint - separate,
                    "static_difference": values[prefix+"static_joint"] - values[prefix+"static_separate"],
                    "interaction": (joint - values[prefix+"once"]) -
                                   (separate - values[prefix+"once_separate"]),
                }
                for name in ("once", "wrong", "independent"):
                    contrasts["joint_minus_"+name] = joint - values[prefix+name]
                for name in ("linked", "heading", "base"):
                    contrasts["joint_minus_"+name] = joint - values[name]
                for order in ("forward", "reverse"):
                    contrasts[order] = values[prefix+"joint_"+order] - values[prefix+"separate_"+order]
                for name, delta in contrasts.items():
                    deltas.setdefault(prefix+name, []).append(delta)
        _, scores = assess(labels, results[cap], set(), prefix=cap)
        report[cap] = dict(metric=metric, reach=dict(reach), deltas=deltas,
                           scores={k: {m: v[m] for m in ("full", "sentences", "bytes", "irrelevant")}
                                   for k, v in scores.items()})
    return report


def sentence_opportunity(label, active, trace):
    """Exact sentence headroom after two reads on the pinned 3/4-call banks.

    Unlike complete-set reach, a sentence improvement can still occur when
    some required sources cannot fit. Preserve adjacent labels separately.
    """
    if trace.calls not in (3, 4):
        raise ValueError("expected a three- or four-call plan")
    active = set(active)
    result = opportunity(label, active, trace)
    fixed = trace.opened[:2]

    def score(order):
        by_source = defaultdict(list)
        for s, a, b in order:
            by_source[s].append((a, b))
        return sum(covered(by_source[s], a, b)
                   for s, spans in label.items() for a, b in spans)

    baseline = score(trace.opened)
    result.update(sentences=sum(map(len, label.values())), observed=baseline,
                  one_sentences=baseline, free_sentences=baseline)
    if len(fixed) == 2:
        room = trace.budget - sum(b-a for _, a, b in fixed)
        options = [p for p in active.difference(fixed) if p[2]-p[1] <= room]
        for p in options:
            promoted = _take((*fixed, p, *trace.initial), trace.calls, trace.budget)
            hits = score(promoted)
            result["one_sentences"] = max(result["one_sentences"], hits)
            if hits < baseline:
                result["sentence_risk"] = 1
        # A free suffix only needs spans from labeled sources. Dropping
        # everything else leaves the same coverage and cannot increase cost.
        useful = [p for p in options if p[0] in label]
        for n in range(1, trace.calls - 1):
            for tail in combinations(useful, n):
                if sum(b-a for _, a, b in tail) <= room:
                    result["free_sentences"] = max(result["free_sentences"], score((*fixed, *tail)))
    for name in ("one", "free"):
        best = result[name+"_sentences"]
        result[name+"_improvable"] = int(best > baseline)
        if (best == result["sentences"]) != bool(result[name]):
            raise RuntimeError("inconsistent sentence and complete-set reach")
    return result


def _take(order, calls, budget):
    reads = []
    for span in order:
        if len(reads) == calls:
            break
        _, start, end = span
        if span not in reads and end - start <= budget:
            reads.append(span)
            budget -= end - start
    return tuple(reads)


def _complete(target, reads):
    by_source = defaultdict(list)
    for s, a, b in reads:
        by_source[s].append((a, b))
    return all(_covers(sorted(by_source[s]), ranges) for s, ranges in target.items())


def opportunity(label, active, trace, *, prefix=2):
    """Exact bounds for keeping a verified prefix and resuming after one insertion.

    Use an unmodified baseline trace, not a candidate's realized order.
    active is the full sequence of (source ID, start, end) in this snapshot.
    For equal-size non-target spans outside the plan, one representative
    suffices since promotion consumes identical budget and skips no proposal.
    """
    if type(prefix) is not int or prefix < 0 or trace.replacement is not None:
        raise ValueError("expected a nonnegative prefix and unchanged baseline")
    target = {s: _intervals(v) for s, v in label.items()}
    if not target or not all(target.values()):
        raise ValueError("expected nonempty annotations")
    order = tuple(trace.initial)
    calls, budget = trace.calls, trace.budget
    reads = _take(order, calls, budget)
    active = set(active)
    if not set(order) <= active or reads != tuple(trace.opened):
        raise ValueError("baseline does not match active plan and verified reads")
    outcome = Counter(questions=1)
    full = _complete(target, reads)
    outcome["complete"] = int(full)
    fixed = reads[:prefix]
    left = calls - len(fixed)
    room = budget - sum(b - a for _, a, b in fixed)
    if len(fixed) < prefix or not left or not room:
        outcome["one"] = outcome["free"] = int(full)
        return outcome

    # Price a free suffix after paying for the exact prefix. Atlas spans
    # partition each source, so every remaining intersecting span is mandatory.
    needed = []
    ranges = defaultdict(list)
    for s, a, b in active:
        if s in target:
            ranges[s].append((a, b))
            if (s, a, b) not in fixed and any(a < end and b > start for start, end in target[s]):
                needed.append((s, a, b))
    for spans in ranges.values():
        spans.sort()
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError("expected disjoint active spans within each source")
    free = (len(needed) <= left and sum(b - a for _, a, b in needed) <= room
            and _complete(target, (*fixed, *needed)))
    outcome["free"] = int(free)
    if not free:
        return outcome
    candidates = set(order) | set(needed)
    sizes = {}
    for span in active - candidates:
        sizes.setdefault(span[2] - span[1], span)
    candidates.update(sizes.values())
    one = full
    for span in candidates.difference(fixed):
        if span[2] - span[1] > room:
            continue
        promoted = _take((*fixed, span, *order), calls, budget)
        ok = _complete(target, promoted)
        if full and not ok:
            outcome["at_risk"] = 1
            break
        if not full and ok:
            one = True
            if span in order:
                outcome["can_reorder"] = 1
            else:
                outcome["can_insert"] = 1
            if outcome["can_reorder"] and outcome["can_insert"]:
                break
    outcome["one"] = int(one)
    return outcome
