"""Can a corpus neighborhood rescue an 8B text plan at its actual cost?"""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.embedding_implicit import unit
from atlas.benchmarks.embedding_pair_rows import read
from atlas.benchmarks.verified_opens import OpenLedger, follow_prompt


def extend(order, selected, neighbors, sizes, remaining):
    """Choose one affordable unseen neighbor, falling back to text."""
    eligible = [i for i in order if i not in selected and sizes[i] <= remaining]
    return next((i for i in eligible if i in neighbors), eligible[0] if eligible else None)


def residual_scores(scores, affinity, lead):
    """Remove the score variation explained by resemblance to the verified lead.

    Estimate a slope on the remaining corpus only. The intercept cancels in
    ranking. A constant lead profile conveys no information.
    """
    mask = np.arange(len(scores)) != lead
    if mask.sum() < 2:
        return scores.copy()
    x = affinity[mask].astype(np.float64)
    y = scores[mask].astype(np.float64)
    x -= x.mean()
    energy = x @ x
    if energy <= 1e-12:
        return scores.copy()
    return scores - affinity * float((x @ (y - y.mean())) / energy)


def proposals(priority, opened, sizes, remaining):
    """Return affordable source positions, best first, without performing reads."""
    order = np.argsort(-priority, kind="stable")
    return [int(i) for i in order if i not in opened and sizes[i] <= remaining]


def replay(bank, questions, lookup, *, residual=False, linked_cap=False, route=None):
    """lookup(prompt) returns a frozen follow-up vector or None for a cache miss.

    Yield None for missing prompts. Every policy independently verifies the
    same lead. Reserve the last actual text read for a possible replacement.
    With residual=True also test one promotion after any early title choice.
    The latter arms report changes relative to early_titles.
    Set linked_cap=True to further limit them to early_titles actual spend.
    An optional PhraseRoute adds routing controls to the residual comparison.
    """
    if route is not None and not residual:
        raise ValueError("routing requires residual controls")
    bodies, rows, links, queries, targets = bank
    rows, queries = unit(rows), unit(queries)
    if rows.shape != (len(bodies), 4096) or queries.shape != (len(questions), 4096):
        raise ValueError("expected aligned 8B embeddings")
    graph = links.maximum(links.T).tocsr()
    centered = unit(rows - rows.mean(0))
    shuffle = np.random.default_rng(27).permutation(len(rows))
    sizes = np.array(list(map(len, bodies)))
    receipts = [(len(b), sha256(b).hexdigest()) for b in bodies]
    if route is not None and route.digests != tuple(digest for _, digest in receipts):
        raise ValueError("route does not match source order or contents")
    cache = {}

    def nearest(i):
        if i not in cache:
            scores = centered @ centered[i]
            scores[i] = -np.inf
            cache[i] = np.argsort(-scores, kind="stable")[:8]
        return cache[i]

    with TemporaryDirectory() as tmp:
        paths = {i: Path(tmp)/str(i) for i in range(len(rows))}
        for i, body in enumerate(bodies):
            paths[i].write_bytes(body)
        for question, query, target in zip(questions, queries, targets, strict=True):
            q = rows @ query
            original = np.argsort(-q, kind="stable")
            lead = int(next(i for i in original if sizes[i] <= 4096))

            def start(calls=8, budget=4096):
                ledger = OpenLedger(paths, calls, budget)
                raw = ledger.open(lead, 0, *receipts[lead])
                if raw is None:
                    raise RuntimeError("unverified lead")
                return ledger, follow_prompt(question, raw)

            base, prompt = start()
            vector = lookup(prompt)
            if vector is None:
                yield None
                continue
            f = rows @ unit(vector.reshape(4096))
            order = np.argsort(-(q + f), kind="stable")
            tail = order[order != lead]
            chosen = {lead} | read(base, receipts, tail)
            plans = {"text": (base, chosen)}
            for name, ranking in (("question", original), ("follow", np.argsort(-f, kind="stable"))):
                ledger, _ = start()
                plans[name] = ledger, {lead} | read(ledger, receipts, ranking[ranking != lead])
            prefix = chosen.copy()
            if len(prefix) > 1:
                prefix.remove(next(i for i in reversed(tail) if i in chosen))
            left = base.bytes_read - sum(sizes[i] for i in prefix)
            latent = {j for i in prefix for j in nearest(i)}
            titles = {j for i in prefix for j in graph.getrow(i).indices}
            for name, neighbors in (("latent", latent), ("titles", titles),
                                    ("shuffled", {shuffle[j] for j in latent})):
                ledger, _ = start(base.calls, base.bytes_read)
                selected = {lead} | read(ledger, receipts, sorted(prefix - {lead}))
                if selected != prefix:
                    raise RuntimeError("prefix replay diverged")
                last = extend(tail, selected, neighbors, sizes, left)
                if last is not None:
                    selected.update(read(ledger, receipts, [last]))
                plans[name] = ledger, selected
            # Compare intervening immediately after the first verified read.
            for name, neighbors in (("early_latent", set(nearest(lead))),
                                    ("early_titles", set(graph.getrow(lead).indices)),
                                    ("early_shuffled", set(shuffle[nearest(lead)]))):
                ledger, _ = start(base.calls, base.bytes_read)
                first = extend(tail, {lead}, neighbors, sizes, base.bytes_read - sizes[lead])
                ranking = tail if first is None else np.r_[first, tail[tail != first]]
                plans[name] = ledger, {lead} | read(ledger, receipts, ranking)
            if residual:
                title_ledger, linked = plans["early_titles"]
                cap = title_ledger if linked_cap else base
                mentions = set(graph.getrow(lead).indices)
                protected = next((i for i in tail if i in mentions and i in linked), None)
                affinity = rows @ rows[lead]
                scores = q + f
                priorities = {
                    "direct": scores - scores[lead] * affinity,
                    "corpus": residual_scores(scores, affinity, lead),
                    "question_first": q, "follow_first": f,
                }
                if route is not None:
                    priorities.update(route.priorities(scores, lead, graph))
                for name, priority in priorities.items():
                    ledger, _ = start(cap.calls, cap.bytes_read)
                    selected = {lead}
                    if protected is not None:
                        selected.update(read(ledger, receipts, [protected]))
                    if ledger.calls < cap.calls:
                        ranked = proposals(priority, selected, sizes, cap.bytes_read - ledger.bytes_read)
                        selected.update(read(ledger, receipts, ranked[:1]))
                    selected.update(read(ledger, receipts, (i for i in tail if i not in selected)))
                    plans[name] = ledger, selected
            # Only grading below this line uses support labels.
            missing = target - prefix
            required = target | {lead}
            result = dict(early_possible=len(required) <= base.calls and
                          sum(sizes[i] for i in required) <= base.bytes_read,
                          repairable=len(missing) == 1 and sizes[next(iter(missing))] <= left,
                          lead_hit=lead in target)
            for name, (ledger, selected) in plans.items():
                result[name] = dict(full=target <= selected, calls=ledger.calls,
                                    spent=ledger.bytes_read, changed=selected != chosen,
                                    off_support=sum(len(bodies[i]) for i in selected - target))
            if residual:
                result.update(fits_budget=len(required) <= cap.calls and
                              sum(sizes[i] for i in required) <= cap.bytes_read,
                              missing_link=bool((target - linked) & mentions))
                for name in priorities:
                    result[name]["changed"] = plans[name][1] != linked
                # Offline proposal reach beyond the linked set. A hit here
                # requires replacing existing reads, with gold hindsight.
                if not target <= linked and result["fits_budget"]:
                    lists = {}
                    for name, priority in dict(priorities, early_titles=scores).items():
                        unseen = proposals(priority, linked, sizes, cap.bytes_read - sizes[lead])
                        lists[name] = unseen
                        result[name]["completion_rank"] = max(unseen.index(i) + 1 for i in target - linked)
                    if route is not None:
                        from atlas.benchmarks.embedding_phrase_route import expansion
                        result["expansion"] = expansion(lists, target - linked)
                        seeds = np.argsort(-scores, kind="stable")[:8]
                        result["expansion"]["title_reachable"] = len(
                            (target - linked) & set(graph[seeds].indices))
            yield result


def audit_rows(panel, records):
    """Export outcome pairs by public panel ordinal without prompts or source IDs."""
    for index, record in enumerate(records):
        if record is None:
            continue
        row = dict(panel=panel, ordinal=index)
        for key in ("lead_hit", "fits_budget", "missing_link"):
            row[key] = int(record[key])
        for arm in ("text", "early_titles", "direct", "corpus", "question_first", "follow_first"):
            for key in ("full", "calls", "spent", "off_support"):
                row[arm + "_" + key] = int(record[arm][key])
            if arm != "text":
                row[arm + "_rank"] = record[arm].get("completion_rank", "")
        yield row
