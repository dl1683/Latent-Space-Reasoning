"""Private cross-source proposals for a harness with four initial pointers.

Construct RouteTable(rank, sources) on a joint_then_centered snapshot.
Call propose(vector, seeds) with the same query vector and four distinct
pointers in priority order. Keep those seeds, try the proposed pointers,
then resume search, verifying all reads under the same ledger. Rebuild
on edits. No raw source or construction graph is retained by the table.

For a private restart with the same authorized Atlas generation::

    vectors, links, proof = table.export(runtime_sha256=runtime)
    # Store proof independently from the two private payloads.
    table = RouteTable.restore(loaded_atlas, directory, vectors, links,
                               receipt=proof, runtime_sha256=runtime)
    seeds = table.ranker(query_vector, k=4)
    if len(seeds) == 4:
        suggestions = table.propose(query_vector, seeds)

The routes blob adds a one-byte voting flag to the table arrays. On
the TRAIN replay the 103411 and 40261 byte blobs restored the same
top four joint pointers and suggestions on all 400 question vectors.
This restart check uses direct joint seeds. The comparisons below
use centered fusion seeds to hold the search policy constant.

The first two seeds vote for destinations. For normalized centered seed d,
multiply positive query affinity q.d by sqrt(link weight) and the positive
change in destination affinity (J-C).d. Only q.d depends on the query.
Each lead has no self-link and can lose at most three destinations to
the four-seed exclusion. Keeping five suffices to recover a top two.

Run embedding_search_seeds.replay(..., routes=True) with the same frozen
8B TRAIN caches. Keep the first four centered fusion proposals, insert
up to two suggestions and resume the original order. Each question is
capped at the verified spend of the lexical two-pass control. Proposal
positions can be skipped when bytes run out. Novel counts gained whole
supporting sources absent from the original lexical + centered pool.

                 2Wiki  MuSiQue  total  wins/losses  novel  opens    bytes
    plain          211      44    255       -          -     3070   1114198
    links          215      51    266      20/9       14     3036   1109907
    weighted       215      52    267      21/9       14     3039   1106877
    delta          216      52    268      21/8       12     3034   1105434

Against query-weighted links, delta wins four and loses three. These
previously examined panels support testing sparse routes further. They
do not establish that the joint term improves on weighted links. Table
arrays add 103410 and 40260 bytes respectively per mode, excluding
the existing ranker and transient graph. Pointer lookup scans the
snapshot. No latency or answer quality claim.

After the offline eligibility audit, using voters=4 without labels
reached 269/400 for both weighted and delta. Against two voters this
was six wins and four losses for weighted, four wins and three losses
for delta. Keep two voters by default. The combined export below is
for joint_then_centered snapshots only. ContextRanker views have
separate runtime identities and must be exported independently.
"""
from collections import Counter
from hashlib import sha256

import numpy as np
import torch

from atlas.benchmarks.embedding_search_seeds import fuse
from atlas.benchmarks.native_musique_navigation import _complete, _read
from atlas.benchmarks.native_follow import FollowIndex, NavigationIndex, PhraseGraph


def _route_receipt(embedding_receipt, routes):
    h = sha256(b"atlas-routes-v1\0" + bytes.fromhex(embedding_receipt))
    h.update(routes)
    return h.hexdigest()


class RouteTable:
    def __init__(self, rank, sources, *, mode="delta"):
        rank._binding.validate()
        if rank._follow is None or mode not in ("links", "weighted", "delta"):
            raise ValueError("expected joint_then_centered and a supported routing mode")
        graph = PhraseGraph(NavigationIndex(FollowIndex(rank._pointers, sources)), sources)
        self._compile(rank, graph, mode)

    def _compile(self, rank, graph, mode):
        self._rank = rank
        self._weighted = mode != "links"
        n = len(rank._pointers)
        ids = np.full((n, 5), n, dtype=np.uint16 if n <= 65535 else np.uint32)
        scores = np.zeros((n, 5), dtype=np.float32)
        positions = {p: i for i, p in enumerate(rank._pointers)}
        order = np.array([positions[p] for p in graph.index.pointers])
        if mode == "delta":
            c = rank._follow._rows.documents
            j = getattr(rank, "joint", rank)._rows.documents
        for row, i in enumerate(order):
            left, right = graph.links.indptr[row:row + 2]
            targets = order[graph.links.indices[left:right]]
            weights = np.sqrt(graph.links.data[left:right])
            if not len(targets):
                continue
            if mode == "delta":
                direction = torch.nn.functional.normalize(c.codes[int(i)].float(), dim=0)

                def affinity(table):
                    return (table.codes[targets].float() @ direction) * table.scales[targets]

                weights *= (affinity(j) - affinity(c)).numpy()
            top = np.argsort(-weights, kind="stable")[:5]
            keep = top[weights[top] > 0]
            ids[i, :len(keep)] = targets[keep]
            scores[i, :len(keep)] = weights[keep]
        ids.flags.writeable = scores.flags.writeable = False
        self._ids, self._scores = ids, scores
        rank._binding.validate()

    @property
    def table_bytes(self):
        return self._ids.nbytes + self._scores.nbytes

    def export(self, *, runtime_sha256):
        """Return private embedding and route blobs plus one independently trusted receipt.

        Use the same frozen runtime identity as the underlying embedding snapshot.
        Keep both blobs private and retire them together after edits or access changes.
        """
        if not hasattr(self._rank, "export"):
            raise ValueError("combined export requires a joint_then_centered snapshot")
        embeddings, proof = self._rank.export(runtime_sha256=runtime_sha256)
        ids = self._ids.astype(self._ids.dtype.newbyteorder("<"), copy=False)
        routes = bytes([self._weighted]) + ids.tobytes() + self._scores.astype("<f4", copy=False).tobytes()
        self._rank._binding.validate()
        return embeddings, routes, _route_receipt(proof, routes)

    @classmethod
    def restore(cls, atlas, directory, embeddings, routes, *, receipt, runtime_sha256):
        """Restore both tables against an authorized unchanged generation without sources."""
        from atlas.benchmarks.embedding_snapshot import _receipt
        from atlas.benchmarks.native_session import _embedding_binding, restore_embeddings

        if type(embeddings) is not bytes or type(routes) is not bytes:
            raise ValueError("expected immutable snapshot bytes")
        binding = _embedding_binding(atlas, directory)
        proof = _receipt(embeddings, binding.digest, runtime_sha256)
        if _route_receipt(proof, routes) != receipt:
            raise ValueError("route snapshot does not match trusted receipt")
        rank = restore_embeddings(atlas, directory, embeddings, receipt=proof, runtime_sha256=runtime_sha256)
        n = len(rank._pointers)
        dtype = np.dtype("<u2" if n <= 65535 else "<u4")
        offset = 1 + 5 * n * dtype.itemsize
        if rank._follow is None or len(routes) != offset + 20 * n or routes[0] > 1:
            raise ValueError("invalid route snapshot layout")
        ids = np.frombuffer(routes, dtype, 5 * n, 1).reshape(n, 5)
        scores = np.frombuffer(routes, "<f4", 5 * n, offset).reshape(n, 5)
        if (np.any(ids > n) or not np.isfinite(scores).all() or np.any(scores < 0)
                or np.any((ids == n) != (scores == 0)) or np.any(ids == np.arange(n)[:, None])):
            raise ValueError("invalid route entries")
        table = cls.__new__(cls)
        table._rank, table._weighted = rank, bool(routes[0])
        table._ids, table._scores = ids, scores
        rank._binding.validate()
        return table

    @property
    def ranker(self):
        """Expose the bound embedding ranker for first-stage retrieval."""
        self._rank._binding.validate()
        return self._rank

    def propose(self, vector, seeds, *, voters=2):
        """Return at most two new pointers from two or four initial voters."""
        if type(voters) is not int or voters not in (2, 4):
            raise ValueError("expected two or four voters")
        rank = self._rank
        q = rank._query(vector)
        if len(seeds) != 4 or len(set(seeds)) != 4:
            raise ValueError("expected four distinct pointers")
        indices = [rank._pointers.index(p) for p in seeds]
        votes = {}
        for i in indices[:voters]:
            weight = 1.
            if self._weighted:
                d = rank._follow._rows.documents.codes[i].float()
                weight = max(0., float(q.dot(torch.nn.functional.normalize(d, dim=0))))
            for dest, score in zip(self._ids[i], self._scores[i], strict=True):
                value = float(score) * weight
                if value > 0 and dest not in indices:
                    votes[dest] = max(votes.get(dest, 0.), value)
        rank._binding.validate()
        return tuple(rank._pointers[int(i)] for i in sorted(votes, key=votes.get, reverse=True)[:2])


def compare(index, rank, paths, data, cases, changed, encode_query):
    """Run on the prepared TRAIN snapshot from embedding_search_seeds."""
    graph = PhraseGraph(index, data)
    routes = {}
    for mode in ("links", "weighted", "delta"):
        table = RouteTable.__new__(RouteTable)
        table._compile(rank, graph, mode)
        routes[mode] = table
    del graph
    result = {}
    for question, gold in cases:
        vector = encode_query(question)
        lexical = index.shortlist(question, 16384, "bm25", False, max_opens=16)
        baseline = index.shortlist(question, 8192, "two_pass", False, max_opens=8)
        _, budget, calls = _read(paths, baseline, 8192)
        pool = fuse(lexical, rank._follow(vector, k=16))
        order = index.shortlist(question, 8192, "two_pass", False, max_opens=8, ranked=pool)
        seeds = order[:4]
        if calls != 8 or len(order) != 8:
            raise ValueError("comparison expects eight initial search proposals")
        plans = {"plain": order}
        for mode, table in routes.items():
            plans[mode] = (*seeds, *table.propose(vector, seeds), *order[4:])
            if mode != "links":
                plans[mode + "_four"] = (*seeds, *table.propose(vector, seeds, voters=4), *order[4:])
        successes = {}
        for name, plan in plans.items():
            ranked = tuple(dict.fromkeys((*plan, *pool)))
            picked = index.shortlist(None, budget, None, False, max_opens=calls, ranked=ranked)
            intervals, size, opens = _read(paths, picked, budget)
            hits = {s for s in gold.intersection(intervals) - changed
                    if _complete(intervals[s], len(data[s]))}
            successes[name] = hits == gold
            if name == "plain":
                ref = hits
            counts = result.setdefault(name, Counter())
            counts.update(complete=int(hits == gold), multi=int(hits == gold and len(gold) > 2),
                          opens=opens, size=size, gain=len(hits - ref), loss=len(ref - hits),
                          novel=len(hits - ref - {p.source_id for p in pool}),
                          wins=int(successes[name] and not successes["plain"]),
                          losses=int(successes["plain"] and not successes[name]))
            if name == "delta":
                for other in ("links", "weighted"):
                    counts["w_" + other] += successes[name] and not successes[other]
                    counts["l_" + other] += successes[other] and not successes[name]
            if name.endswith("_four"):
                other = name.removesuffix("_four")
                counts["wins_two"] += successes[name] and not successes[other]
                counts["losses_two"] += successes[other] and not successes[name]
    return result
