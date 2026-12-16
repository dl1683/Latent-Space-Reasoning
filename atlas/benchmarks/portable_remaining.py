"""NumPy-only JSON-lines client for the conditional 8B source map."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np


def _pack(rows, codec):
    """Two 4-bit codes per byte. Fit only on document rows at export."""
    n, width = rows.shape
    if codec == "block4":
        blocks = rows.reshape(n, -1, 64)
        scales = np.max(np.abs(blocks), axis=2) / 7
        codes = np.rint(blocks / np.where(scales > 0, scales, 1)[:, :, None]) + 7
        codes = codes.reshape(rows.shape).astype(np.uint8)
        tables = dict(scales=scales)
    elif codec == "corpus4":
        # Scalar Lloyd updates on one coordinate at a time.
        codes = np.empty(rows.shape, dtype=np.uint8)
        centers = np.empty((width, 16), dtype=np.float32)
        for j in range(width):
            x = rows[:, j].copy()
            c = np.linspace(x.min(), x.max(), 16, dtype=np.float32)
            for _ in range(8):
                labels = np.searchsorted((c[1:] + c[:-1]) * .5, x)
                count = np.bincount(labels, minlength=16)
                total = np.bincount(labels, weights=x, minlength=16)
                np.divide(total, count, out=c, where=count > 0)
            centers[j] = c
            codes[:, j] = np.searchsorted((c[1:] + c[:-1]) * .5, x)
        tables = dict(centers=centers)
    else:
        raise ValueError("unknown row codec")
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    return dict(codec=codec, packed=packed, **tables)


def export(ids, bodies, rows, links, weights=None, *, runtime, codec="float32"):
    """Omit weights for a compact snapshot without the learned neighbor bank."""
    from atlas.benchmarks.embedding_implicit import unit
    from atlas.benchmarks.embedding_question_projection import context

    ids, bodies = tuple(ids), tuple(bodies)
    rows = unit(rows)
    if (not runtime or not isinstance(runtime, str) or not ids or len(set(ids)) != len(ids)
            or any(not isinstance(i, str) or not i for i in ids)
            or len(bodies) != len(ids) or not all(bodies)
            or rows.shape != (len(ids), 4096) or links.shape != (len(ids), len(ids))
            or (weights is not None and
                (weights.shape != (4, 4096) or not np.isfinite(weights).all()))):
        raise ValueError("invalid source map")
    graph = links.maximum(links.T).tocsr()
    graph.eliminate_zeros()
    a, b = graph.nonzero()
    stream = BytesIO()
    learned = {} if weights is None else dict(neighbors=context(rows, graph), weights=weights)
    if learned and codec != "float32":
        raise ValueError("packed rows require a snapshot without learned weights")
    payload = dict(rows=rows) if codec == "float32" else _pack(rows, codec)
    np.savez(stream, runtime=runtime, ids=ids, sizes=list(map(len, bodies)),
             digests=[sha256(body).hexdigest() for body in bodies],
             **payload, **learned, a=a, b=b)
    blob = stream.getvalue()
    return blob, sha256(blob).hexdigest()


def _unit(vector):
    q = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(q)
    if q.shape != (4096,) or not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("invalid query")
    return q / norm


class Reader:
    def __init__(self, blob, *, digest, runtime, pair_table=False):
        if sha256(blob).hexdigest() != digest:
            raise ValueError("map digest mismatch")
        self.digest = digest
        with np.load(BytesIO(blob), allow_pickle=False) as data:
            if data["runtime"].item() != runtime:
                raise ValueError("wrong encoder runtime")
            self.ids, self.sizes, self.digests = data["ids"], data["sizes"], data["digests"]
            self.codec = data["codec"].item() if "codec" in data else "float32"
            self.rows, self.neighbors = data.get("rows"), data.get("neighbors")
            self.packed = data.get("packed")
            self.centers, self.scales = data.get("centers"), data.get("scales")
            self.weights, self.a, self.b = data.get("weights"), data["a"], data["b"]
        if self.codec not in ("float32", "corpus4", "block4"):
            raise ValueError("unknown row codec")
        self.indptr = np.r_[0, np.bincount(self.a, minlength=len(self.ids)).cumsum()]
        self.positions = {str(key): i for i, key in enumerate(self.ids)}
        self.pairs = None
        octets = np.arange(256, dtype=np.uint8)
        if self.codec == "block4":
            table = np.stack([octets & 15, octets >> 4], axis=1).astype(np.float32) - 7
            self.pairs = table.view(np.uint64).ravel()
        elif self.codec == "corpus4" and pair_table:
            # Optional 4 MiB table. Each uint64 is a bitwise copy of two
            # adjacent float32 values, never a numerical conversion.
            table = np.empty((2048, 256, 2), dtype=np.float32)
            table[:, :, 0] = self.centers[::2, octets & 15]
            table[:, :, 1] = self.centers[1::2, octets >> 4]
            self.pairs = table.view(np.uint64).ravel()
            self.offsets = np.arange(2048, dtype=np.int32) * 256

    def _decode(self, start, stop):
        return self.gather(slice(start, stop))

    def gather(self, positions):
        """Return requested rows only, in caller order, including packed maps."""
        if self.rows is not None:
            return self.rows[positions]
        packed = self.packed[positions]
        if self.pairs is None:
            codes = np.empty((len(packed), 4096), dtype=np.uint8)
            codes[:, ::2] = packed & 15
            codes[:, 1::2] = packed >> 4
            rows = self.centers[np.arange(4096), codes]
        else:
            indices = packed if self.codec == "block4" else packed + self.offsets
            rows = np.take(self.pairs, indices, mode="clip").view(np.float32)
        if self.codec == "block4":
            blocks = rows.reshape(len(packed), 64, 64)
            blocks *= self.scales[positions, :, None]
        norm = np.linalg.norm(rows, axis=1)
        if np.any(norm == 0) or not np.isfinite(norm).all():
            raise ValueError("invalid decoded row")
        rows /= norm[:, None]
        return rows

    def scores(self, query):
        """Scan a unit query without retaining a reconstructed dense map."""
        if self.codec == "float32":
            return self.rows @ query
        return self._scan(query)[0]

    def _scan(self, *queries):
        """Keep separate dot products to preserve rounding and tie order."""
        results = [np.empty(len(self.ids), dtype=np.float32) for _ in queries]
        for start in range(0, len(self.ids), 32):
            rows = self._decode(start, start+32)
            for out, query in zip(results, queries):
                out[start:start+32] = rows @ query
        return results

    def _candidate(self, i):
        return dict(id=str(self.ids[i]), bytes=int(self.sizes[i]), sha256=str(self.digests[i]))

    def orient(self, directory, *, vector, search=(), opened=(), limit=8, max_bytes=4096,
               follow_last=False, follow_id=None):
        """Return receipt proposals for a remaining budget. No source I/O or session state."""
        if directory.bank_digest != self.digest or directory.count != len(self.ids):
            raise ValueError("directory and map mismatch")
        if (type(limit) is not int or limit < 1 or type(max_bytes) is not int or max_bytes < 0
                or not isinstance(search, (tuple, list)) or not isinstance(opened, (tuple, list))):
            raise ValueError("invalid orientation request")

        def position(key):
            if not isinstance(key, str) or key not in self.positions:
                raise ValueError("unknown source")
            return self.positions[key]

        if type(follow_last) is not bool or (follow_last and not opened):
            raise ValueError("follow_last requires a prior receipt")
        skip = set()
        last = None
        for receipt in opened:
            if not isinstance(receipt, dict) or type(receipt.get("bytes")) is not int:
                raise ValueError("invalid receipt")
            i = position(receipt.get("id"))
            if receipt != self._candidate(i):
                raise ValueError("stale receipt")
            skip.add(i)
            last = i
        anchor = last if follow_last else None
        if follow_id is not None:
            if follow_last:
                raise ValueError("choose either follow_id or follow_last")
            anchor = position(follow_id)
            if anchor not in skip:
                raise ValueError("follow_id requires a prior receipt")
        ranking = directory.route(vector, self.gather, search=map(position, search), exclude=skip,
                                  follow=anchor)
        if anchor is not None:
            # Reuse the existing planner with the prior read as a fixed first
            # position. Never fetch it or charge it to the remaining budget.
            plan = directory.plan(np.r_[anchor, ranking], self.sizes, limit=limit + 1,
                                  max_bytes=max_bytes + int(self.sizes[anchor]))[1:]
        else:
            plan = directory.plan(ranking, self.sizes, limit=limit, max_bytes=max_bytes)
        return [self._candidate(i) for i in plan]

    def _links(self, i):
        return self.b[self.indptr[i]:self.indptr[i+1]]

    def _multi_title(self, scores, first, remaining):
        """Prioritize one lead neighbor and one top-eight vote, then resume text."""
        order = np.argsort(-scores, kind="stable")
        votes = np.zeros(len(order))
        for rank, seed in enumerate(order[:8], 1):
            dest = self._links(seed)
            if len(dest):
                votes[dest] += (1.0 / rank) / len(dest)
        near = set(self._links(first))
        protected = next((i for i in order if i != first and i in near
                          and self.sizes[i] <= remaining), None)
        if protected is not None:
            yield protected
            remaining -= int(self.sizes[protected])
        routed = order[np.argsort(-votes[order], kind="stable")]
        pick = next((i for i in routed if i != first and i != protected
                     and self.sizes[i] <= remaining), None)
        if pick is not None:
            yield pick
        yield from (i for i in order if i != protected and i != pick)

    def plan(self, *, vector, max_bytes, limit=8, verified=None, policy="endpoint", followup=None):
        """First request proposes one read. Pass the verified receipt for a continuation.

        Budgets cover both stages. The caller verifies the actual file bytes.
        """
        if (type(max_bytes) is not int or max_bytes < 0 or type(limit) is not int or limit < 1
                or policy not in ("endpoint", "joint", "fused", "question", "question_fused",
                                  "multi_title", "text")):
            raise ValueError("invalid budget or policy")
        if policy in ("joint", "fused") and self.weights is None:
            raise ValueError("policy requires a learned snapshot")
        if followup is not None and (verified is None or policy not in ("multi_title", "text")):
            raise ValueError("followup requires a verified text or multi_title continuation")
        q = _unit(vector)
        follow_scores = None
        if self.packed is not None and followup is not None and limit > 1:
            scores, follow_scores = self._scan(q, _unit(followup))
        else:
            scores = self.scores(q)
        order = np.argsort(-scores, kind="stable")
        first = next((int(i) for i in order if self.sizes[i] <= max_bytes), None)
        if verified is None:
            return [] if first is None else [self._candidate(first)]
        if (first is None or not isinstance(verified, dict) or type(verified.get("bytes")) is not int
                or verified != self._candidate(first)):
            raise ValueError("expected the first verified receipt for this map and budget")
        if limit == 1:
            return []
        if policy in ("endpoint", "fused", "question_fused"):
            expanded = scores.copy()
            np.maximum.at(expanded, self.a, scores[self.b])
            tail = order[1:]
            endpoint = np.r_[order[0], tail[np.argsort(-expanded[tail], kind="stable")]]
        if policy in ("joint", "fused"):
            w = self.weights
            lead = self.rows[first]
            conditional = (self.rows @ (q*w[0] + lead*w[1])
                           + self.neighbors @ (q*w[2] + lead*w[3]))
            joint = np.argsort(-conditional, kind="stable")
        if policy == "endpoint":
            order = endpoint
        elif policy == "joint":
            order = joint
        elif policy in ("fused", "question_fused"):
            # Equal reciprocal ranks with offset eight. Break ties by question rank.
            other = joint if policy == "fused" else order
            combined = 1/(9 + np.argsort(endpoint)) + 1/(9 + np.argsort(other))
            order = order[np.argsort(-combined[order], kind="stable")]
        remaining = max_bytes - int(self.sizes[first])
        if policy in ("multi_title", "text"):
            if followup is None:
                raise ValueError("expected a followup vector")
            if follow_scores is None:
                follow_scores = self.scores(_unit(followup))
            combined = scores + follow_scores
            order = (self._multi_title(combined, first, remaining) if policy == "multi_title"
                     else np.argsort(-combined, kind="stable"))
        result = []
        for i in order:
            if i != first and self.sizes[i] <= remaining:
                result.append(self._candidate(i))
                remaining -= int(self.sizes[i])
                if len(result) == limit-1 or not remaining:
                    break
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--pair-table", action="store_true",
                        help="use 4 MiB of extra lookup tables for corpus4")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--directory-digest")
    args = parser.parse_args()
    reader = Reader(args.map.read_bytes(), digest=args.digest, runtime=args.runtime,
                    pair_table=args.pair_table)
    directory = None
    if (args.directory is None) != (args.directory_digest is None):
        parser.error("provide both directory and directory digest")
    if args.directory is not None:
        # Load only the installed sibling module, including under python -I.
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "portable_directory", Path(__file__).with_name("portable_directory.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        directory = module.Directory(args.directory.read_bytes(), digest=args.directory_digest,
                                     bank_digest=reader.digest)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            candidates = (reader.plan(**request) if directory is None
                          else reader.orient(directory, **request))
            answer = dict(candidates=candidates)
        except (TypeError, ValueError, OverflowError, RecursionError):
            answer = dict(error="invalid request")
        print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    main()
