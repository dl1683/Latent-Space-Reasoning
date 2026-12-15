"""Offline source membership and routed shortlist checks for Regions."""
from collections import Counter
from time import perf_counter


def evaluate(regions, vectors, labels, changed, *, visit, limit=16):
    """Score a fixed question group, counting any changed support as a miss."""
    bank = regions._bank
    bank._binding.validate()
    if len(labels) != len(vectors) or len(labels) < 2:
        raise ValueError("expected matched questions and labels")
    membership = {p.source_id: i for i in range(len(regions._groups)) for p in regions.members(i)}
    if len(membership) != len(bank.pointers):
        raise RuntimeError("incomplete partition")
    orders = [regions.route(vector) for vector in vectors]
    counts = Counter()
    times = []
    for i, (vector, label) in enumerate(zip(vectors, labels, strict=True)):
        start = perf_counter()
        full = tuple(bank.rank(vector, k=limit))
        mid = perf_counter()
        local = regions.rank(vector, visit=visit, limit=limit)
        times.append((mid - start, perf_counter() - mid))
        selected = orders[i][:visit]
        counts["questions"] += 1
        counts["sources_scored"] += (sum(len(regions._groups[j]) for j in selected)
                                     if selected else len(membership))
        counts["top1_same"] += full[0] == local[0]
        counts["retained"] += len(set(full) & set(local))
        counts["full_slots"] += len(full)
        if not label:
            raise ValueError("empty labels")
        if changed.intersection(label):
            counts["changed"] += 1
            continue
        targets = {membership[s] for s in label}
        counts["any"] += bool(targets.intersection(selected))
        counts["all"] += targets.issubset(selected)
        wrong = orders[(i + len(orders) // 2) % len(orders)][:visit]
        counts["wrong"] += targets.issubset(wrong)
        a = set(label).issubset(p.source_id for p in full)
        b = set(label).issubset(p.source_id for p in local)
        counts["full"] += a
        counts["routed"] += b
        counts["wins"] += b and not a
        counts["losses"] += a and not b
    return counts, times
