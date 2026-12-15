"""Development experiment on implicit links in the compressed 8B map.

Can a candidate that shares nearby sources with an early lead supply
missing evidence? Use the merged TRAIN panel and verified read protocol
in embedding_map_fusion.md. Keep the strongest linked hybrid as base.
Reconstruct each pre-read plan from the same snapshot as follows.

    indices, weights = neighbors(bank.table.codes)
    permutation = np.random.default_rng(27).permutation(len(indices))
    # Per question, lexical is search_order from the fusion replay.
    raw = bank.rank(vector, k=128)
    expanded = bank.expand(raw[:16])
    bm25 = index.shortlist(question, 1000000, "bm25", False, max_opens=128)
    orders = plans(bank, expanded, lexical, raw, bm25, indices, weights, permutation)

Use read_ranked on each order with bank._binding.validate, a fresh
OpenLedger(paths, 8, 3072) and the original question. Grade verified
intervals as in the fusion replay. In this run the inputs were cached
pre-read orders from cb44a6d8 with all source IDs and offsets checked
against rebuilt pointers. All 480 base receipts matched 19f2b9a2.

Keep the first four proposals. Promote up to two distinct opening spans
then resume the base order. Exclude the leads' sources and all direct
heading links to or from them. Break ties by base order then raw then
BM25. Shared uses maximum overlap with any lead's top 32 neighbors.
Fixed restricts this to existing candidates. Shuffled assigns another
row's neighbors by a fixed permutation. Direct uses highest positive
lead cosine among the same top 32. First takes the next eligible spans.

                    2Wiki         MuSiQue         No detected link
                  /400  W/L       /80  W/L        /258       /71
    Base           350    -        51    -         239        43
    Shared         338   1/13      51   1/1        232        43
    Fixed          342   2/10      51   1/1        237        43
    Shuffled       333   0/17      51   1/1        231        43
    Direct         341   6/15      50   0/1        237        42
    First          351   2/1       51   0/0        241        43

Last columns exclude changed supports and any detected heading link
between required sources. Undetected aliases and literal connections
remain possible. Shared used 3018/568 calls and 1026449/222130 bytes.
Against base, shared gained 2/1 required source pairs and lost 20/3.
Pooling base, direct, shuffled and first leaves only one new pair on
MuSiQue and none on 2Wiki. Fixed also got that pair. Both shared wins
were already possible in the original pool. No benefit established for
widening or serving this quadratic graph. Keep it offline.
"""
import numpy as np


def neighbors(codes, k=32):
    """Exact sign cosine neighbors, excluding self. Quadratic build time."""
    if (codes.ndim != 2 or codes.dtype != np.uint8 or not codes.shape[1]
            or type(k) is not int or not 0 < k < len(codes)):
        raise ValueError("expected packed binary rows and a valid neighborhood size")
    x = np.unpackbits(codes, axis=1).astype(np.float32) * 2 - 1
    indices = np.empty((len(x), k), dtype=np.int32)
    weights = np.empty((len(x), k), dtype=np.float32)
    for start in range(0, len(x), 128):
        scores = x[start:start + 128] @ x.T
        for i, row in enumerate(scores, start):
            row[i] = -np.inf
            chosen = np.argsort(-row, kind="stable")[:k]
            indices[i] = chosen
            weights[i] = np.maximum(row[chosen], 0) / x.shape[1]
    return indices, weights


def plans(bank, expanded, lexical, raw, bm25, indices, weights, permutation):
    """Compare pre-read plans on an identical snapshot with fixed first four."""
    from atlas.benchmarks.embedding_search_seeds import fusion_scores

    scores = fusion_scores(expanded[:16], lexical[:16])
    fused = tuple(sorted(scores, key=scores.get, reverse=True))
    original = bank._rerank_links(fused, scores)
    pool = tuple(dict.fromkeys((*original, *raw, *bm25)))
    pos = bank._source_pos
    graph = bank.mentions.links
    leads = tuple(dict.fromkeys(pos[p.source_id] for p in original[:4]))
    blocked = set(leads)
    for i in leads:
        blocked.update(graph.getrow(i).indices)
    candidates = [p for p in pool if not p.byte_start and pos[p.source_id] not in blocked
                  and not any(j in leads for j in graph.getrow(pos[p.source_id]).indices)]
    dest = [pos[p.source_id] for p in candidates]
    lead_sets = [set(indices[i]) for i in leads]
    def overlap(i):
        row = set(indices[i])
        return max(len(row & other) for other in lead_sets) / indices.shape[1]
    def direct(i):
        return max((float(w) for j in leads for t, w in zip(indices[j], weights[j], strict=True)
                    if t == i), default=0.)
    def promote(values):
        order = sorted(range(len(dest)), key=lambda j: values[j], reverse=True)
        extra = [candidates[j] for j in order if values[j] > 0][:2]
        return tuple(dict.fromkeys((*original[:4], *extra, *original[4:])))
    common = [overlap(i) for i in dest]
    return dict(base=original, shared=promote(common),
                fixed=promote([v if p in scores else 0. for p, v in zip(candidates, common, strict=True)]),
                shuffled=promote([overlap(permutation[i]) for i in dest]),
                direct=promote([direct(i) for i in dest]),
                first=promote([1.] * len(dest)))
