"""Question-dependent two-hop proposals over the binary 8B map. Offline only.

Use the identical merged TRAIN replay and orders from embedding_neighborhood.
Call bridge_plans instead of plans with the preceding question's raw
ranking as previous (wrapping at zero) and the same indices. All six
arms keep four leads. Eligible opening spans must appear in the current
top 128 map results and lack direct heading links to or from the leads.

Score by query weight 5/(5 + zero-based rank), times the largest sum
of weights of neighbors shared with any one lead. Exclude the four lead
sources as intermediaries. Each neighborhood has 32 members. Promote
up to two positive hits. Previous changes intermediary weights alone
and can abstain more often. Uniform counts shared neighbors. Query
ignores intermediaries. Connected requires some overlap then uses query.

               2Wiki /400       MuSiQue /80      No detected link
               6      8          6      8         /258       /71
    Base      339    350        50     51          239        43
    Bridge    309    343        49     52          237        44
    Previous  328    345        51     51          237        43
    Uniform   309    341        49     51          234        43
    Query     318    348        52     52          240        44
    Connected 315    348        52     52          240        44

Six is a prefix of eight verified reads under 3072 bytes. Last columns
use eight and the unchanged no-heading-link subsets. All base intervals
matched the preceding experiment. At eight Bridge wins/loses 1/8 and
1/0 vs Base. Query also gets both wins. No new required source pairs
beyond pooled controls. Previous changed receipts on 134/28 questions
vs Bridge 249/47, so its higher 2Wiki score may reflect abstention.
Keep this out of the serving path.
"""
from atlas.benchmarks.embedding_search_seeds import fusion_scores


def bridge_plans(bank, expanded, lexical, raw, bm25, previous, indices):
    """Vary the intermediary weight while holding leads and destinations fixed."""
    scores = fusion_scores(expanded[:16], lexical[:16])
    fused = tuple(sorted(scores, key=scores.get, reverse=True))
    base = bank._rerank_links(fused, scores)
    pool = tuple(dict.fromkeys((*base, *raw, *bm25)))
    pos = bank._source_pos
    links = bank.mentions.links
    leads = {pos[p.source_id] for p in base[:4]}
    blocked = set(leads)
    for i in leads:
        blocked.update(links.getrow(i).indices)

    def ranks(order):
        return {pos[p.source_id]: 5 / (5 + r) for r, p in enumerate(order)}

    query, wrong = ranks(raw), ranks(previous)
    # Each candidate must also match the current query. Only the third
    # document that connects it to a lead gets the counterfactual weights.
    neighborhoods = [set(indices[i]) - leads for i in sorted(leads)]
    values = {name: {} for name in ("bridge", "previous", "uniform", "query", "connected")}
    for p in pool:
        j = pos[p.source_id]
        if p.byte_start or j in blocked or j not in query or leads.intersection(links.getrow(j).indices):
            continue
        values["query"][p] = query[j]
        overlap = [sorted(set(indices[j]) & n) for n in neighborhoods]
        if not any(overlap):
            continue
        values["connected"][p] = query[j]
        values["uniform"][p] = query[j] * max(map(len, overlap))
        for name, weights in (("bridge", query), ("previous", wrong)):
            strength = max(sum(weights.get(k, 0.) for k in group) for group in overlap)
            if strength:
                values[name][p] = query[j] * strength
    orders = {"base": base}
    for name, table in values.items():
        extra = sorted(table, key=table.get, reverse=True)[:2]
        orders[name] = tuple(dict.fromkeys((*base[:4], *extra, *base[4:])))
    return orders
