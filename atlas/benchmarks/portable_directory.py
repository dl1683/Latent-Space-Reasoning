"""Product-quantized directory for an independently pinned 8B vector bank.

Only the builder imports the repository clustering implementation. Query
time requires NumPy and a callback that gathers full rows by position.
"""
from hashlib import sha256
from io import BytesIO

import numpy as np


def _unit(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("invalid vector")
    return x / norms


def _manifest(keys, count):
    if isinstance(keys, (str, bytes)):
        raise ValueError("expected distinct immutable row keys")
    keys = tuple(keys)
    if (len(keys) != count or any(not isinstance(k, str) or not k or "\0" in k for k in keys)
            or len(set(keys)) != count):
        raise ValueError("expected distinct immutable row keys")
    return keys


def _key_digest(keys):
    return sha256(b"\0".join(k.encode() for k in keys)).hexdigest()


def _assign(blocks, tables, active):
    codes = np.empty((64, len(blocks)), np.uint8)
    for i, table in enumerate(tables):
        # Fixed contraction order makes assignment independent of batch size.
        centers = table[:active[i]]
        scores = 2 * np.einsum("ij,kj->ik", np.ascontiguousarray(blocks[:, i]), centers)
        scores -= np.sum(centers * centers, axis=1)
        codes[i] = scores.argmax(axis=1)
    return codes


def build(rows, links, *, bank_digest, row_keys=None, replayable=False):
    """Fit 64 subspaces of 64 coordinates using only document vectors."""
    from atlas.benchmarks.joint_mteb_router import _spherical_kmeans

    rows = _unit(rows)
    n = len(rows)
    if not n or rows.shape != (n, 4096) or links.shape != (n, n):
        raise ValueError("misaligned corpus")
    if len(bank_digest) != 64 or len(bytes.fromhex(bank_digest)) != 32:
        raise ValueError("expected bank SHA-256")
    mean = rows.mean(0)
    centered = (rows - mean).reshape(n, 64, 64)
    codes = np.empty((64, n), np.uint8)
    tables = np.zeros((64, 64, 64), np.float32)
    for i in range(64):
        block = np.ascontiguousarray(centered[:, i])
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        labels, _ = _spherical_kmeans(block / np.maximum(norms, 1e-12), 64, seed=27+i)
        codes[i] = labels
        # Average the unscaled residuals to retain subspace magnitudes.
        np.add.at(tables[i], labels, block)
        tables[i] /= np.maximum(1, np.bincount(labels, minlength=64))[:, None]
    state = {} if row_keys is None else dict(key_digest=_key_digest(_manifest(row_keys, n)), mean=mean)
    if replayable:
        if row_keys is None:
            raise ValueError("replayable builds require row keys")
        state["active"] = codes.max(axis=1) + 1
        codes = _assign(centered, tables, state["active"])
    return _snapshot(bank_digest, codes, links, tables=tables, **state)


def _planes():
    return np.random.default_rng(27).integers(0, 2, (64, 6, 64), dtype=np.int8)*2 - 1


def _contributions(rows):
    """Fixed assignments let the corpus averages change without moving surviving rows."""
    x = _unit(rows)
    if x.ndim != 2 or x.shape[1] != 4096:
        raise ValueError("expected 4096-wide rows")
    blocks = np.rint(x * 32767).astype("<i2").reshape(len(x), 64, 64)
    # Six fixed sign projections per block. Accumulate in int32, including ties.
    responses = np.einsum("nbi,bki->nbk", blocks, _planes(), dtype=np.int32)
    codes = np.packbits(responses > 0, axis=-1, bitorder="little")[:, :, 0].T.copy()
    fingerprints = np.array([list(sha256(row.tobytes()).digest()) for row in blocks], np.uint8)
    return blocks, codes, fingerprints


def _accumulate(sums, blocks, codes, sign):
    for i, labels in enumerate(codes):
        np.add.at(sums[i], labels, sign * blocks[:, i].astype(np.int64))


def build_additive(rows, links, *, row_keys, bank_digest, fixed=False):
    """Use integer corpus averages or fixed sign reconstruction with no fitted statistics."""
    n = len(rows)
    keys = _manifest(row_keys, n)
    if not n or links.shape != (n, n):
        raise ValueError("misaligned corpus")
    if len(bank_digest) != 64 or len(bytes.fromhex(bank_digest)) != 32:
        raise ValueError("expected bank SHA-256")
    blocks, codes, fingerprints = _contributions(rows)
    if fixed:
        return _snapshot(bank_digest, codes, links, planes_digest=sha256(_planes().tobytes()).hexdigest(),
                         key_digest=_key_digest(keys))
    sums = np.zeros((64, 64, 64), np.int64)
    _accumulate(sums, blocks, codes, 1)
    return _snapshot(bank_digest, codes, links, sums=sums, fingerprints=fingerprints,
                     key_digest=_key_digest(keys))


def _snapshot(bank_digest, codes, links, **state):
    graph = links.maximum(links.T).tocsr()
    graph.eliminate_zeros()
    out = BytesIO()
    # Preserve the original serialization order for existing fitted snapshots.
    if "tables" in state:
        np.savez(out, bank_digest=bank_digest, codes=codes, tables=state.pop("tables"),
                 indptr=graph.indptr, indices=graph.indices, **state)
    else:
        np.savez(out, bank_digest=bank_digest, codes=codes, **state,
                 indptr=graph.indptr, indices=graph.indices)
    blob = out.getvalue()
    return blob, sha256(blob).hexdigest()


class Directory:
    def __init__(self, blob, *, digest, bank_digest):
        if sha256(blob).hexdigest() != digest:
            raise ValueError("directory digest mismatch")
        with np.load(BytesIO(blob), allow_pickle=False) as data:
            if data["bank_digest"].item() != bank_digest:
                raise ValueError("wrong bank")
            self.bank_digest = bank_digest
            self.codes = data["codes"]
            self.sums = data.get("sums")
            self.planes_digest = data["planes_digest"].item() if "planes_digest" in data else None
            if self.planes_digest is not None:
                planes = _planes()
                if sha256(planes.tobytes()).hexdigest() != self.planes_digest:
                    raise ValueError("sign projection mismatch")
                bits = np.unpackbits(np.arange(64, dtype=np.uint8)[:, None], axis=1,
                                     bitorder="little")[:, :6].astype(np.float32)
                self.tables = (2 * bits - 1) @ planes.astype(np.float32)
            elif self.sums is None:
                self.tables = data["tables"]
            else:
                self.fingerprints = data["fingerprints"]
                counts = np.stack([np.bincount(c, minlength=64) for c in self.codes])
                self.tables = (self.sums / np.maximum(counts[:, :, None], 1) / 32767).astype(np.float32)
            self.indptr, self.indices = data["indptr"], data["indices"]
            self.key_digest = data["key_digest"].item() if "key_digest" in data else None
            self.mean = data.get("mean")
            self._active = data.get("active")
        self.count = self.codes.shape[1]

    def extend(self, added, links, *, prior_keys, row_keys, bank_digest):
        """Return a new snapshot for a superset in caller order. Only new rows are read.

        The host binds immutable row keys to source version and encoder, supplies
        the complete updated graph, and authenticates both backing banks.
        """
        return self.revise(added, links, removed=(), prior_keys=prior_keys,
                           row_keys=row_keys, bank_digest=bank_digest)

    def revise(self, added, links, *, removed, prior_keys, row_keys, bank_digest):
        """Retire explicit versions and add replacements.

        For additive directories supply removed as a key-to-old-vector mapping.
        For fitted or fixed-sign directories pass retired keys only. Fitted statistics persist.
        """
        if self.key_digest is None:
            raise ValueError("build with row_keys before extending")
        prior_keys = _manifest(prior_keys, self.count)
        if _key_digest(prior_keys) != self.key_digest:
            raise ValueError("prior key order mismatch")
        if (bank_digest == self.bank_digest or len(bank_digest) != 64
                or len(bytes.fromhex(bank_digest)) != 32):
            raise ValueError("expected new bank SHA-256")
        if isinstance(removed, (str, bytes)):
            raise ValueError("expected explicit retired keys")
        removed_keys = tuple(removed)
        retired = set(_manifest(removed_keys, len(removed_keys)))
        prior = set(prior_keys)
        if not retired <= prior or prior.intersection(added):
            raise ValueError("expected unchanged prior keys and explicit retired versions")
        n = self.count + len(added) - len(retired)
        keys = _manifest(row_keys, n)
        if (not n or not (added or retired) or links.shape != (n, n)
                or set(keys) != (prior - retired).union(added)):
            raise ValueError("expected unchanged prior keys and aligned additions")
        positions = {k: i for i, k in enumerate(keys)}
        keep = [i for i, k in enumerate(prior_keys) if k not in retired]
        codes = np.empty((64, n), np.uint8)
        retained = [positions[prior_keys[i]] for i in keep]
        codes[:, retained] = self.codes[:, keep]
        if self.planes_digest is not None:
            if added:
                codes[:, [positions[k] for k in added]] = _contributions([added[k] for k in added])[1]
            return _snapshot(bank_digest, codes, links, planes_digest=self.planes_digest,
                             key_digest=_key_digest(keys))
        if self.sums is not None:
            sums = self.sums.copy()
            fingerprints = np.empty((n, 32), np.uint8)
            fingerprints[retained] = self.fingerprints[keep]
            if retired:
                from collections.abc import Mapping
                if not isinstance(removed, Mapping):
                    raise ValueError("additive removal requires old vectors")
                prior_positions = {k: i for i, k in enumerate(prior_keys)}
                source = [prior_positions[k] for k in removed_keys]
                blocks, labels, hashes = _contributions([removed[k] for k in removed_keys])
                if (not np.array_equal(hashes, self.fingerprints[source])
                        or not np.array_equal(labels, self.codes[:, source])):
                    raise ValueError("retired vector mismatch")
                _accumulate(sums, blocks, labels, -1)
            if added:
                dest = [positions[k] for k in added]
                blocks, labels, hashes = _contributions([added[k] for k in added])
                codes[:, dest], fingerprints[dest] = labels, hashes
                _accumulate(sums, blocks, labels, 1)
            return _snapshot(bank_digest, codes, links, sums=sums, fingerprints=fingerprints,
                             key_digest=_key_digest(keys))
        # Deleting the last occupant must not make a centroid unavailable to
        # future inserts. Pre-revision snapshots used contiguous cluster IDs.
        active = self._active if self._active is not None else self.codes.max(axis=1) + 1
        state = dict(key_digest=_key_digest(keys), mean=self.mean)
        if retired or self._active is not None:
            state["active"] = active
        if not added:
            return _snapshot(bank_digest, codes, links, tables=self.tables, **state)
        dest = [positions[k] for k in added]
        rows = _unit(list(added.values()))
        if rows.shape != (len(added), 4096):
            raise ValueError("expected 4096-wide additions")
        blocks = (rows - self.mean).reshape(len(added), 64, 64)
        codes[:, dest] = _assign(blocks, self.tables, active)
        return _snapshot(bank_digest, codes, links, tables=self.tables, **state)

    def order(self, query):
        """Omit the query's dot product with the common mean from all scores."""
        q = _unit(query)
        if q.shape != (4096,):
            raise ValueError("expected one 8B query")
        products = np.einsum("ijk,ik->ij", self.tables, q.reshape(64, 64))
        score = np.zeros(self.count, np.float32)
        for values, codes in zip(products, self.codes):
            score += values[codes]
        return np.argsort(-score, kind="stable")

    def route(self, query, gather, *, policy="links", search=(), exclude=(), follow=None):
        """Interleave up to 128 external results with approximate positions.

        The external ranker must share the pinned manifest. Duplicates are
        removed before either vector gather. No search results are required.
        """
        from itertools import islice

        other = list(islice(search, 128))
        if any(not isinstance(i, (int, np.integer)) or isinstance(i, bool)
               or not 0 <= i < self.count for i in other):
            raise ValueError("invalid search position")
        order = self.order(query)
        if other:
            # After the last external candidate, resume the directory order.
            prefix = dict.fromkeys(i for pair in zip(order, other) for i in pair)
            front = np.fromiter(prefix, dtype=np.intp)
            tail = order[len(other):]
            order = np.r_[front, tail[~np.isin(tail, front)]]
        return self.rerank(query, gather, order, policy=policy, exclude=exclude, follow=follow)

    def rerank(self, query, gather, order, *, policy="links", exclude=(), follow=None):
        """Score a full proposal permutation using at most 128 exact vectors."""
        if policy not in ("links", "plain", "shuffled"):
            raise ValueError("unknown policy")
        order = np.asarray(order)
        if (order.shape != (self.count,) or order.dtype.kind not in "iu"
                or order.min() < 0 or order.max() >= self.count or len(np.unique(order)) != self.count):
            raise ValueError("expected a permutation of the source positions")
        q = _unit(query)
        exclude = list(exclude)
        if follow is not None and (follow not in exclude or not 0 <= follow < self.count):
            raise ValueError("follow requires an excluded source")
        if exclude:
            order = order[~np.isin(order, exclude)]
        head = order[:96]

        def score(ids):
            if not len(ids):
                return np.empty(0, np.float32)
            vectors = _unit(gather(ids))
            if vectors.shape != (len(ids), 4096):
                raise ValueError("unaligned vector gather")
            return vectors @ q

        scores = score(head)
        seeds = head[np.lexsort((head, -scores))[:8]]
        if follow is not None:
            seeds = np.r_[follow, seeds[:7]]
        related = set()
        if policy != "plain":
            for i in seeds:
                related.update(self.indices[self.indptr[i]:self.indptr[i+1]])
            if policy == "shuffled":
                mapping = np.random.default_rng(27).permutation(self.count)
                related = {mapping[i] for i in related}
        tail = order[96:]
        if related:
            mask = np.isin(tail, list(related))
            tail = np.r_[tail[mask], tail[~mask]]
        tail = tail[:32]
        selected = np.r_[head, tail]
        values = np.r_[scores, score(tail)]
        return selected[np.lexsort((selected, -values))]

    def promote_second(self, ranking, sizes, *, limit=8, max_bytes=4096):
        """Open the highest-ranked remaining planned source second, preserving the read set."""
        plan = self.plan(ranking, sizes, limit=limit, max_bytes=max_bytes)
        if len(plan) > 2:
            remaining = set(plan[1:])
            second = next(int(i) for i in ranking if i in remaining)
            plan.remove(second)
            plan.insert(1, second)
        return plan

    def plan(self, ranking, sizes, *, limit=8, max_bytes=4096, tail_policy="dense", search=()):
        """Keep the first read, lead neighbor and seed vote fixed across tail policies.

        paired offers each selected source one neighbor before resuming dense
        order. fusion uses reciprocal ranks from the supplied external hits.
        """
        if tail_policy not in ("dense", "paired", "fusion"):
            raise ValueError("unknown tail policy")
        if len(sizes) != self.count or limit < 1 or max_bytes < 0:
            raise ValueError("invalid sizes or budget")
        if any(i < 0 or i >= self.count or sizes[i] <= 0 for i in ranking):
            raise ValueError("invalid source")
        selected = []
        remaining = max_bytes

        def take(order):
            nonlocal remaining
            for i in order:
                if len(selected) >= limit:
                    return
                if i not in selected and sizes[i] <= remaining:
                    selected.append(int(i))
                    remaining -= int(sizes[i])
                    return

        def neighbors(i):
            return self.indices[self.indptr[i]:self.indptr[i+1]]

        take(ranking)
        if not selected:
            return []
        near = set(neighbors(selected[0]))
        take(i for i in ranking if i in near)
        votes = {}
        for rank, seed in enumerate(ranking[:8], 1):
            dest = neighbors(seed)
            for i in dest:
                votes[i] = votes.get(i, 0.) + (1. / rank) / len(dest)
        take(sorted(ranking, key=lambda i: -votes.get(i, 0.)))
        if tail_policy == "fusion":
            # Keep the original rank of each external hit, including gaps
            # for hits outside this candidate set. Absent hits get no vote.
            from itertools import islice
            scores = {i: 1 / (8 + rank) for rank, i in enumerate(ranking, 1)}
            seen = set()
            for rank, i in enumerate(islice(search, 128), 1):
                if i in scores and i not in seen:
                    scores[i] += 1 / (8 + rank)
                    seen.add(i)
            tail = iter(sorted(ranking, key=lambda i: -scores[i]))
        else:
            tail = iter(ranking)
        cursor = 0
        while len(selected) < limit and remaining:
            before = len(selected)
            if tail_policy == "paired" and cursor < before:
                related = set(neighbors(selected[cursor]))
                cursor += 1
                take(i for i in ranking if i in related)
                continue
            take(tail)
            if len(selected) == before:
                break
        return selected
