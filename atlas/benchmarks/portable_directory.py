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


def build(rows, links, *, bank_digest, row_keys=None):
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
    return _snapshot(bank_digest, codes, tables, links, **state)


def _snapshot(bank_digest, codes, tables, links, **state):
    graph = links.maximum(links.T).tocsr()
    graph.eliminate_zeros()
    out = BytesIO()
    np.savez(out, bank_digest=bank_digest, codes=codes, tables=tables,
             indptr=graph.indptr, indices=graph.indices, **state)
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
            self.codes, self.tables = data["codes"], data["tables"]
            self.indptr, self.indices = data["indptr"], data["indices"]
            self.key_digest = data["key_digest"].item() if "key_digest" in data else None
            self.mean = data.get("mean")
        self.count = self.codes.shape[1]

    def extend(self, added, links, *, prior_keys, row_keys, bank_digest):
        """Return a new snapshot for a superset in caller order. Only new rows are read.

        The host binds immutable row keys to source version and encoder, supplies
        the complete updated graph, and authenticates both backing banks.
        """
        if self.key_digest is None or self.mean is None:
            raise ValueError("build with row_keys before extending")
        prior_keys = _manifest(prior_keys, self.count)
        if _key_digest(prior_keys) != self.key_digest:
            raise ValueError("prior key order mismatch")
        if (bank_digest == self.bank_digest or len(bank_digest) != 64
                or len(bytes.fromhex(bank_digest)) != 32):
            raise ValueError("expected new bank SHA-256")
        n = self.count + len(added)
        keys = _manifest(row_keys, n)
        if (not added or links.shape != (n, n)
                or set(keys).difference(prior_keys) != set(added)):
            raise ValueError("expected unchanged prior keys and aligned additions")
        positions = {k: i for i, k in enumerate(keys)}
        dest = [positions[k] for k in added]
        rows = _unit(list(added.values()))
        if rows.shape != (len(added), 4096):
            raise ValueError("expected 4096-wide additions")
        blocks = (rows - self.mean).reshape(len(added), 64, 64)
        codes = np.empty((64, n), np.uint8)
        codes[:, [positions[k] for k in prior_keys]] = self.codes
        for i, table in enumerate(self.tables):
            # Nearest stored reconstruction. Omit the common squared input norm.
            used = np.unique(self.codes[i])
            centers = table[used]
            scores = 2 * (np.ascontiguousarray(blocks[:, i]) @ centers.T)
            scores -= np.sum(centers * centers, axis=1)
            codes[i, dest] = used[scores.argmax(axis=1)]
        return _snapshot(bank_digest, codes, self.tables, links, key_digest=_key_digest(keys), mean=self.mean)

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
