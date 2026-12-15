"""NumPy-only JSON-lines client for the conditional 8B source map."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np


def export(ids, bodies, rows, links, weights, *, runtime):
    """At build time only, bind the learned readout, sources and graph to one digest."""
    from atlas.benchmarks.embedding_implicit import unit
    from atlas.benchmarks.embedding_question_projection import context

    ids, bodies = tuple(ids), tuple(bodies)
    rows = unit(rows)
    if (not runtime or not isinstance(runtime, str) or not ids or len(set(ids)) != len(ids)
            or any(not isinstance(i, str) or not i for i in ids)
            or len(bodies) != len(ids) or not all(bodies)
            or rows.shape != (len(ids), 4096) or links.shape != (len(ids), len(ids))
            or weights.shape != (4, 4096) or not np.isfinite(weights).all()):
        raise ValueError("invalid source map")
    graph = links.maximum(links.T).tocsr()
    graph.eliminate_zeros()
    a, b = graph.nonzero()
    stream = BytesIO()
    np.savez(stream, runtime=runtime, ids=ids, sizes=list(map(len, bodies)),
             digests=[sha256(body).hexdigest() for body in bodies],
             rows=rows, neighbors=context(rows, graph), weights=weights, a=a, b=b)
    blob = stream.getvalue()
    return blob, sha256(blob).hexdigest()


class Reader:
    def __init__(self, blob, *, digest, runtime):
        if sha256(blob).hexdigest() != digest:
            raise ValueError("map digest mismatch")
        with np.load(BytesIO(blob), allow_pickle=False) as data:
            if data["runtime"].item() != runtime:
                raise ValueError("wrong encoder runtime")
            self.ids, self.sizes, self.digests = data["ids"], data["sizes"], data["digests"]
            self.rows, self.neighbors = data["rows"], data["neighbors"]
            self.weights, self.a, self.b = data["weights"], data["a"], data["b"]

    def _candidate(self, i):
        return dict(id=str(self.ids[i]), bytes=int(self.sizes[i]), sha256=str(self.digests[i]))

    def plan(self, *, vector, max_bytes, limit=8, verified=None, policy="endpoint"):
        """First request proposes one read. Pass the verified receipt for a continuation.

        Budgets cover both stages. The caller verifies the actual file bytes.
        """
        if (type(max_bytes) is not int or max_bytes < 0 or type(limit) is not int or limit < 1
                or policy not in ("endpoint", "joint", "fused", "question", "question_fused")):
            raise ValueError("invalid budget or policy")
        q = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(q)
        if q.shape != (4096,) or not np.isfinite(norm) or norm < 1e-8:
            raise ValueError("invalid query")
        q = q / norm
        scores = self.rows @ q
        order = np.argsort(-scores, kind="stable")
        first = next((int(i) for i in order if self.sizes[i] <= max_bytes), None)
        if verified is None:
            return [] if first is None else [self._candidate(first)]
        if first is None or verified != self._candidate(first):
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
    args = parser.parse_args()
    reader = Reader(args.map.read_bytes(), digest=args.digest, runtime=args.runtime)
    for line in sys.stdin:
        try:
            answer = dict(candidates=reader.plan(**json.loads(line)))
        except (TypeError, ValueError, OverflowError, RecursionError):
            answer = dict(error="invalid request")
        print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    main()
