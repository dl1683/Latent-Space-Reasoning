"""Can the regional guide predict when continuing a verified plan helps?"""
from collections import defaultdict
from math import floor


def signals(plan, guide):
    """Decision before opening files. Larger values favor continuing after four."""
    if plan["snapshot"] != guide["snapshot"]:
        raise ValueError("expected the same snapshot")
    scheduled = [r for r in plan["candidates"] if r["read"] is not None]
    n = len(scheduled)
    ranks = [k for r in guide["regions"] for k in r["planned_reads"]] + guide["outside_reads"]
    if (n != plan["planned_calls"] or sorted(ranks) != list(range(1, n+1))
            or [r["read"] for r in scheduled] != list(range(1, n+1))):
        raise ValueError("unmatched schedule")
    if n <= 4:
        return {}
    if any(r["final_score"] is None for r in scheduled) or scheduled[0]["final_score"] <= 0:
        raise ValueError("expected a hybrid plan")
    tail = scheduled[4:]
    seen = set()
    novel = 0.
    for region in guide["regions"]:
        if any(i <= 4 for i in region["planned_reads"]):
            seen.update(m["term"] for m in region["matches"])
        elif region["planned_reads"]:
            novel = max(novel, region["score"])
    new_terms = {m["term"]: m["regions"] for r in guide["regions"]
                 if r["planned_reads"] and min(r["planned_reads"]) > 4
                 for m in r["matches"] if m["term"] not in seen}
    return dict(region=novel, uncovered=sum(1/count for count in new_terms.values()),
                agreement=sum(r["map_rank"] is not None and r["search_rank"] is not None for r in tail),
                relative=tail[0]["final_score"]/scheduled[0]["final_score"],
                link=sum(bool(r["link_votes"] or r["expanded_from"]) for r in tail))


def span_signal(request, associations):
    """Simple lexical control using only indexed scheduled span postings."""
    from atlas.chunk import tokenize_generic

    if request.preview._binding is not associations._binding:
        raise ValueError("expected same snapshot")
    vocab = associations._vocab
    tokens = {vocab[t] for t in tokenize_generic(request.question) if t in vocab}
    scheduled = [row[0] for row, meta in zip(request.preview._details,
                 request.describe()["candidates"], strict=True) if meta["read"] is not None]
    positions = {p: i for i, p in enumerate(associations._pointers)}
    for i, p in enumerate(scheduled):
        present = tokens.intersection(associations._spans.getrow(positions[p]).indices)
        if i < 4:
            tokens.difference_update(present)
        elif present:
            return True
    return False


def allocate(plans, *, fraction=.25, span_flags=None):
    """Expected extension probabilities under uniform tie-breaking at the cutoff.

    Compare methods within identical remaining call counts. Random uses
    the same quota. No labels or verified read outcomes enter allocation.
    """
    if not 0 <= fraction <= 1:
        raise ValueError("expected a fraction")
    groups = defaultdict(list)
    rows = []
    for i, (plan, guide) in enumerate(plans):
        rows.append(signals(plan, guide))
        if rows[-1]:
            groups[plan["planned_calls"]].append(i)
    if span_flags is not None:
        for row, flag in zip(rows, span_flags, strict=True):
            if row:
                row["span"] = int(flag)
                row["link_span"] = (row["link"], int(flag))
    for row in rows:
        if row:
            row["link_region"] = (row["link"], row["uncovered"])
    keys = ("random", "region", "uncovered", "agreement", "relative", "link", "link_region")
    if span_flags is not None:
        keys += ("span", "link_span")
    weights = {key: [0.]*len(rows) for key in keys}
    for group in groups.values():
        quota = floor(len(group)*fraction)
        if not quota:
            continue
        for name, values in weights.items():
            scores = [rows[i].get(name, 0.) for i in group]
            cutoff = sorted(scores, reverse=True)[quota-1]
            tie = (quota - sum(x > cutoff for x in scores))/scores.count(cutoff)
            for i, x in zip(group, scores, strict=True):
                values[i] = tie if x == cutoff else float(x > cutoff)
    return weights


def assess_extensions(plans, traces, labels, changed, *, fraction=.25, span_flags=None):
    """Grade only after all plans and verified traces have been collected."""
    from atlas.benchmarks.embedding_hybrid_controls import assess

    weights = allocate(plans, fraction=fraction, span_flags=span_flags)
    result = {name: defaultdict(float) for name in ("four", "full", *weights)}
    for i, ((plan, _), trace, label) in enumerate(zip(plans, traces, labels, strict=True)):
        scheduled = tuple((p["source_id"], p["byte_start"], p["byte_end"])
                          for row in plan["candidates"] if row["read"] is not None
                          for p in [row["pointer"]])
        if scheduled != tuple(trace):
            raise ValueError("verified trace differs from scheduled plan")
        _, grades = assess([label], [{"four": trace[:4], "full": trace}], changed, prefix=8)
        short, long = grades["four"], grades["full"]
        short["calls"], long["calls"] = len(trace[:4]), len(trace)
        for name, totals in result.items():
            p = weights[name][i] if name in weights else float(name == "full")
            for key in ("full", "irrelevant", "bytes", "calls"):
                totals[key] += short[key] + p * (long[key] - short[key])
    return {name: dict(values) for name, values in result.items()}
