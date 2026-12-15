"""Can relations transfer through frozen 8B rows without literal heading matches?

Use the cached Qwen3-VL-Embedding-8B TRAIN callbacks in embedding_coverage.
Build once on the four pooled 2Wiki groups. No QA labels in the fit.

    keys, rows, pairs = sources(pooled_train(wiki, path)[0], pooled_docs)
    model = Relation(rows, pairs)
    diagnostic = evaluate(model, keys, panel, docs, query)
    receipts, costs = replay(model, keys, panel, docs, query)

Evaluate separately on coverage_panel(wiki, path) and MuSiQue TRAIN
_panel(path, 0, development=True). Use embedding_sentence_audit.grade
on receipts with annotations(wiki, cases) for 2Wiki, and byte ranges
{source: {(0, len(data[source]))} for source in gold} per MuSiQue case.
All questions previously examined. No evaluation source ID used in fit.
This is a transfer test across documents, not a fresh held-out benchmark.

Source vectors are unit-normalized sums of unit span rows. Center all
documents and queries on the training source mean and renormalize.
669 distinct directed mentions from 3200 sources give input/output rows
X,Y. Fit W = X.T (I + X X.T)^-1 Y in dual form, retaining the 669 anchors
and 669 coefficients (10960896 bytes each) plus the mean. Shuffle permutes
Y with RNG seed 27. No question or sentence labels enter link extraction.

Diagnostic: given one true support, rank the other among all remaining
sources, in both directions. Limit to unchanged two-support cases with
no detected heading link in either direction. This detector can miss
aliases, single-token names and other explicit references. Counts are
top-eight hits, not independent trials. Q = query, A = known source,
L = normalized A W, S = shuffled equivalent.

                       Q    A    L   S   Q+A   Q+L   Q+S
    2Wiki 54 x 2     107   14    7   0    83    93   100
    MuSiQue 62 x 2   116   52   31   1    89    99   110

Q+L vs Q wins/loses 0/14 and 1/18. Even Q+S does better. On the
remaining 13 and 7 linked cases Q+L gets 24/26 and 10/14 vs Q at 21
and 11. These subsets are too small to establish reliable transfer.

Actual reads use no oracle. Protect four sources by Q, then take up to
two additional sources by maximum cosine to a normalized sum over those
four leads, and resume Q order. The explicit control takes the first
two outgoing links in lead and destination index order before deduping.
Explicit variants restrict learned or shuffled proposals to the links.
Open first spans only, under the lexical receipt's actual calls and bytes.
These are source-level rankings, different from the span fusion baseline.

                       2Wiki sentences       MuSiQue paragraphs
                       /80  calls   bytes    /80  calls   bytes
    Q                   57    632  200643     52    574  257144
    Q+A                 55    632  200162     51    576  255558
    Q+L                 55    628  203229     53    582  257825
    Q+S                 56    629  203533     51    579  257982
    explicit            70    633  202955     55    570  256830
    Q+L explicit        70    633  202955     55    571  256856
    Q+S explicit        70    633  202955     55    571  256856

Q+L vs Q changes 0/2 and 1/0. When restricted to links it completes
exactly the same questions as explicit alone. Reject this single global
map for routing. The strongest diagnostic baseline already has little
room for discovery on pairs without a detected link.
"""
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atlas.benchmarks.embedding_mentions import compile_mentions
from atlas.engine import Atlas


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("expected finite nonzero rows")
    return x / norm


def sources(data, docs):
    """One vector per source. The heading detector runs on the full verified text."""
    with TemporaryDirectory() as tmp:
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=Path(tmp) / "index")
        pointers = tuple(atlas.snapshot.pointers)
        links = compile_mentions(pointers, data)
        keys = sorted(data)
        pos = {s: i for i, s in enumerate(keys)}
        ids = [pos[p.source_id] for p in pointers]
        pairs = sorted({(ids[i], ids[j]) for i, j in zip(*links.nonzero())})
        spans = [data[p.source_id][p.byte_start:p.byte_end].decode() for p in pointers]
        values = unit(docs(spans))
        if values.shape != (len(spans), 4096):
            raise ValueError("expected aligned 4096-dimensional 8B rows")
        rows = np.zeros((len(keys), values.shape[1]), dtype=np.float32)
        np.add.at(rows, ids, values)
        return keys, unit(rows), pairs


class Relation:
    """Dual ridge fit on directed title links. No questions or QA annotations in fitting."""

    def __init__(self, rows, pairs):
        if not pairs:
            raise ValueError("no training edges")
        self.mean = rows.mean(0)
        x = unit(rows - self.mean)
        left, right = np.asarray(pairs).T
        self.anchors = x[left]
        gram = self.anchors @ self.anchors.T
        gram.flat[::len(gram) + 1] += 1.
        y = x[right]
        shuffled = y[np.random.default_rng(27).permutation(len(y))]
        self.real, self.null = np.split(np.linalg.solve(gram, np.hstack((y, shuffled))), 2, axis=1)

    def predict(self, vectors, *, shuffled=False):
        weights = unit(vectors - self.mean) @ self.anchors.T
        return unit(weights @ (self.null if shuffled else self.real))


def evaluate(model, train_keys, panel, docs, query):
    """Oracle-anchor diagnostic for two-support questions. Report both directions."""
    data, cases, changed = panel
    if set(train_keys).intersection(data):
        raise ValueError("source overlap")
    keys, rows, pairs = sources(data, docs)
    pos = {s: i for i, s in enumerate(keys)}
    edges = set(pairs)
    x = unit(rows - model.mean)
    summary = defaultdict(Counter)
    for question, gold in cases:
        if len(gold) != 2 or changed.intersection(gold):
            continue
        a, b = sorted(pos[s] for s in gold)
        group = "linked" if (a, b) in edges or (b, a) in edges else "unlinked"
        q = unit(query(question) - model.mean)
        wins = defaultdict(list)
        for i, j in ((a, b), (b, a)):
            predicted = model.predict(rows[i])
            null = model.predict(rows[i], shuffled=True)
            probes = {"query": q, "anchor": x[i], "link": predicted, "shuffle": null,
                      "query_anchor": q + x[i], "query_link": q + predicted, "query_shuffle": q + null}
            scores = np.stack(list(probes.values())) @ x.T
            scores[:, i] = -np.inf
            for name, scores_row in zip(probes, scores, strict=True):
                rank = int(np.flatnonzero(np.argsort(-scores_row, kind="stable") == j)[0]) + 1
                wins[name].append(rank)
        for name, ranks in wins.items():
            counts = summary[group, name]
            counts.update(cases=1, top1=ranks.count(1), top8=sum(r <= 8 for r in ranks),
                          both=int(max(ranks) <= 8), reciprocal=sum(1 / r for r in ranks))
            for ref in ("query", "query_anchor", "query_shuffle", "anchor", "shuffle"):
                for r, other in zip(ranks, wins[ref], strict=True):
                    counts["win_" + ref] += r <= 8 < other
                    counts["loss_" + ref] += other <= 8 < r
    return summary


def plans(model, rows, pairs, vector):
    """Rank sources using only the query, fitted transform and unlabeled index."""
    x = unit(rows - model.mean)
    q = unit(vector - model.mean)
    order = np.argsort(-(x @ q), kind="stable")
    leads = order[:4]
    y = model.predict(rows[leads])
    null = model.predict(rows[leads], shuffled=True)
    direct = {i: [] for i in leads}
    for i, j in pairs:
        if i in direct and j not in direct:
            direct[i].append(j)
    result = {"query": order}
    for name, offset in (("anchor", x[leads]), ("link", y), ("shuffle", null)):
        scores = unit(q + offset) @ x.T
        scores[:, leads] = -np.inf
        for restricted in (False, True):
            if restricted:
                masked = np.full_like(scores, -np.inf)
                for k, i in enumerate(leads):
                    masked[k, direct[i]] = scores[k, direct[i]]
                scores = masked
            best = scores.max(0)
            extra = np.argsort(-best, kind="stable")[:2]
            extra = [j for j in extra if np.isfinite(best[j])]
            key = name + ("_explicit" if restricted else "")
            result[key] = tuple(dict.fromkeys((*leads, *extra, *order[4:])))
    result["explicit"] = tuple(dict.fromkeys((*leads, *[j for i in leads for j in direct[i]][:2], *order[4:])))
    return result


def replay(model, train_keys, panel, docs, query):
    """Verify first spans in source order under actual lexical call and byte caps."""
    from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex
    from atlas.benchmarks.native_musique_navigation import _read

    data, cases, _ = panel
    if set(train_keys).intersection(data):
        raise ValueError("source overlap")
    keys, rows, pairs = sources(data, docs)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = {s: root / s for s in data}
        for s, raw in data.items():
            paths[s].write_bytes(raw)
        atlas = Atlas()
        atlas.maintain(add_or_edit_sources=list(data.items()), persist_dir=root / "index")
        index = NavigationIndex(FollowIndex(atlas.snapshot.pointers, data))
        first = {p.source_id: p for p in index.pointers if p.byte_start == 0}
        receipts, costs = [], defaultdict(Counter)
        for question, _ in cases:
            lexical = index.shortlist(question, 8192, "two_pass", False, max_opens=8)
            _, size, calls = _read(paths, lexical, 8192)
            current = {}
            for name, order in plans(model, rows, pairs, query(question)).items():
                ranking = (first[keys[i]] for i in order)
                picked = index.shortlist(None, size, None, False, max_opens=calls, ranked=ranking)
                current[name], used, opens = _read(paths, picked, size)
                costs[name].update(used=used, opens=opens)
            receipts.append(current)
    return receipts, costs
