"""Offline span-budget oracle for the exploratory shared-pool screen.

Gold labels are used ONLY for evaluation, never to rank or build a pin.
The oracle assumes all supplied windows are valid, individually openable
pointers at unit cost. It does not read source text or run a model.
"""
from collections import defaultdict
from typing import Iterable

Span = tuple[str, int, int]


def minimum_span_opens(gold: Iterable[Span], windows: Iterable[Span]) -> int | None:
    """Exact minimum distinct window opens covering every gold byte, or None.

    At the first uncovered target byte, choose the window reaching farthest
    right. Any feasible solution must open some window covering that byte;
    replacing it by the greedy choice cannot lose any still-needed byte.
    Repeat independently for each source. This also handles overlapping
    windows, disjoint targets, and gaps left by tokenizer offsets.
    """
    targets = defaultdict(list)
    available = defaultdict(list)
    for spans, groups in ((gold, targets), (windows, available)):
        for source, start, end in spans:
            if start < 0 or end <= start:
                raise ValueError("expected nonempty half-open byte spans")
            groups[source].append((start, end))

    count = 0
    for source, spans in targets.items():
        candidates = sorted(available[source])
        i = 0
        reached = 0
        for start, end in sorted(spans):
            cursor = max(start, reached)
            while cursor < end:
                while i < len(candidates) and candidates[i][0] <= cursor:
                    reached = max(reached, candidates[i][1])
                    i += 1
                if reached <= cursor:
                    return None
                count += 1
                cursor = reached
    return count
