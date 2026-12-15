"""Offline comparison of passage selection and per-question read allocation."""
from collections import Counter, defaultdict


def selections(report):
    """Return read numbers within the original budget. Never refill a skipped slot."""
    selected = {key: [] for key in ("full", "both", "links", "leads", "union", "no_agreement")}
    for row in report["candidates"]:
        n = row["read"]
        if n is None:
            continue
        if row["fusion_score"] is None:
            raise ValueError("expected a hybrid plan")
        if n != len(selected["full"]) + 1:
            raise ValueError("expected consecutive read numbers")
        m, s = row["map_rank"], row["search_rank"]
        both = m is not None and s is not None
        link = bool(row["link_votes"] or row["expanded_from"])
        lead = any(r is not None and r <= 4 for r in (m, s))
        keep = dict(full=True, both=both, links=both or link, leads=both or lead,
                    union=both or link or lead, no_agreement=link or lead)
        for key, allowed in keep.items():
            if n <= 2 or allowed:
                selected[key].append(n)
    return selected


def matched_prefix_control(events):
    """Exact mean and variance of complete sets after shuffling prefix lengths.

    Each event is (available calls, allocated calls, earliest complete call).
    Use None for failure at full budget. Permute allocations only within
    groups of equal available calls. Total calls are fixed, bytes may vary.
    """
    groups = defaultdict(list)
    for available, allocated, needed in events:
        if (type(available) is not int or type(allocated) is not int
                or not 0 <= allocated <= available
                or (needed is not None and (type(needed) is not int or not 1 <= needed <= available))):
            raise ValueError("invalid prefix event")
        groups[available].append((allocated, needed))
    expected = variance = 0.
    for group in groups.values():
        n = len(group)
        need = Counter(k for _, k in group if k is not None)
        enough = {k: sum(a >= k for a, _ in group) for k in need}
        for k, count in need.items():
            p = enough[k] / n
            expected += count * p
            variance += count * p * (1 - p)
            if n > 1:
                for j, other in need.items():
                    # Ordered pairs sampled without replacement. The
                    # intersection of two acceptable sets is the stricter one.
                    joint = (enough[k] * enough[j] - enough[max(k, j)]) / (n * (n - 1))
                    variance += count * (other - int(k == j)) * (joint - p * enough[j] / n)
    return expected, max(variance, 0.) ** .5
