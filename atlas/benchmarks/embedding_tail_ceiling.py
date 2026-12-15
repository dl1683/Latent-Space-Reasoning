"""Offline limits on reordering a fixed, fully verified eight-read plan.

Supply trusted ordered (source_id, start, end) traces from Request.navigate
or native_second. Never pass labels or hindsight choices to a reader.
"""
from collections import defaultdict
from itertools import combinations

from atlas.benchmarks.embedding_sentence_audit import covered


def _complete(label, spans):
    intervals = defaultdict(list)
    for s, a, b in spans:
        intervals[s].append((a, b))
    return all(covered(intervals[s], a, b) for s, ranges in label.items() for a, b in ranges)


def _cost(spans):
    return len(spans), sum(b - a for _, a, b in spans)


def _possible(label, spans, fixed):
    """Yield actual prefix costs followed by feasible costs with a reordered tail."""
    for i in range(1, len(spans) + 1):
        if _complete(label, spans[:i]):
            yield _cost(spans[:i])
            if i <= fixed:
                return
            break
    else:
        return
    prefix = spans[:fixed]
    tail = [r for r in spans[fixed:] if r[0] in label]
    for count in range(1, len(tail) + 1):
        for selected in combinations(tail, count):
            if _complete(label, prefix + selected):
                yield _cost(prefix + selected)


def audit(labels, traces, changed, *, challenger=None, fixed=2,
          caps=((3, 1536), (4, 2048), (4, 3072), (8, 3072))):
    """Compare first complete prefixes with exact same-set hindsight at each cap.

    Optional challenger traces must keep the same fixed prefix and read set.
    Wins and losses are from the challenger's perspective.
    """
    if type(fixed) is not int or not 0 <= fixed <= 8:
        raise ValueError("invalid fixed prefix")
    caps = tuple(caps)
    if (not caps or len(set(caps)) != len(caps)
            or any(type(n) is not int or type(b) is not int or not 1 <= n <= 8
                   or not 1 <= b <= 3072 for n, b in caps)):
        raise ValueError("invalid call or byte cap")
    report = {f"{n}/{b}": dict(actual=0, ceiling=0) for n, b in caps}
    if challenger is not None:
        for counts in report.values():
            counts.update(challenger=0, wins=0, losses=0)
    questions = 0
    pairs = ((trace, None) for trace in traces) if challenger is None else zip(
        traces, challenger, strict=True)
    for label, (trace, candidate) in zip(labels, pairs, strict=True):
        spans = tuple(map(tuple, trace))
        if (not label or any(not ranges for ranges in label.values()) or len(spans) > 8
                or len(set(spans)) != len(spans) or any(a < 0 or b <= a for _, a, b in spans)
                or _cost(spans)[1] > 3072):
            raise ValueError("expected valid supports and a verified eight-read plan")
        if challenger is not None:
            other = tuple(map(tuple, candidate))
            if other[:fixed] != spans[:fixed] or sorted(other) != sorted(spans):
                raise ValueError("expected matching prefix and verified read set")
        questions += 1
        if changed.intersection(label):
            continue
        costs = list(_possible(label, spans, fixed))
        if not costs:
            continue
        if challenger is not None:
            calls, size = next(_possible(label, other, fixed))
        for n, b in caps:
            counts = report[f"{n}/{b}"]
            actual = costs[0][0] <= n and costs[0][1] <= b
            counts["actual"] += int(actual)
            counts["ceiling"] += int(any(c <= n and size <= b for c, size in costs))
            if challenger is not None:
                success = calls <= n and size <= b
                counts["challenger"] += int(success)
                counts["wins"] += int(success and not actual)
                counts["losses"] += int(actual and not success)
    return dict(questions=questions, fixed=fixed, caps=report)
