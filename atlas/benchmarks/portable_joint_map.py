"""Portable 4096-wide terminal map. The JSON-lines reader needs only Python 3.10+."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys


ROW = struct.Struct("<4096f")
FORMAT = "atlas-terminal-f32-v1"


def export(index, *, runtime, view):
    """Return private bytes and a digest to pin independently in the harness."""
    if not isinstance(runtime, str) or not runtime.strip() or not isinstance(view, str) or not view.strip():
        raise ValueError("identify the query runtime and map view")
    titles = iter(index.title_hashes)
    records = [dict(id=key, image=image, size=size, digest=digest,
                    title=next(titles).hex() if image else None)
               for key, image, (size, digest) in zip(index.ids, index.images, index.receipts, strict=True)]
    header = dict(format=FORMAT, runtime=runtime, view=view, records=records)
    if tuple(index.vectors.shape) != (len(records), 4096):
        raise ValueError("misaligned map")
    blob = (json.dumps(header, separators=(",", ":")).encode() + b"\n"
            + index.vectors.detach().cpu().numpy().astype("<f4", copy=False).tobytes())
    digest = sha256(blob).hexdigest()
    Reader(blob, digest=digest, runtime=runtime)
    return blob, digest


class Reader:
    """Pin a snapshot by digest. Never open a source during navigation."""

    def __init__(self, blob, *, digest, runtime, fast=False):
        if type(blob) is not bytes or sha256(blob).hexdigest() != digest:
            raise ValueError("unexpected map digest")
        end = blob.index(b"\n")
        header = json.loads(blob[:end])
        data = memoryview(blob)[end+1:]
        if header["format"] != FORMAT or header["runtime"] != runtime:
            raise ValueError("wrong map format or runtime")
        self.view = header["view"]
        self.records = header["records"]
        keys = [r["id"] for r in self.records]
        if (not keys or any(not isinstance(k, str) or not k for k in keys)
                or len(set(keys)) != len(keys) or len(data) != len(keys)*ROW.size):
            raise ValueError("invalid IDs or payload length")
        self.matrix = None
        if fast:
            import numpy as np
            self.matrix = np.frombuffer(data, dtype="<f4").reshape(-1, 4096)
            norms = np.sqrt(np.einsum("ij,ij->i", self.matrix, self.matrix, dtype=np.float64))
        else:
            norms = (math.hypot(*row) for row in ROW.iter_unpack(data))
        for r, norm in zip(self.records, norms, strict=True):
            if (type(r["image"]) is not bool or type(r["size"]) is not int or r["size"] <= 0
                    or not math.isclose(norm, 1., abs_tol=1e-5)):
                raise ValueError("invalid metadata or non-unit row")
        self.positions = {key: i for i, key in enumerate(keys)}
        self.data = data

    def _rank(self, query, indices):
        def exact(i):
            row = ROW.unpack_from(self.data, i*ROW.size)
            return math.fsum(x*y for x, y in zip(query, row))

        if self.matrix is None:
            yield from sorted(((exact(i), i) for i in indices), key=lambda p: -p[0])
            return
        import numpy as np
        # Accumulate in double precision. Recheck close neighbors and returned
        # scores with the same summation as the dependency-free path.
        scores = np.einsum("ij,j->i", self.matrix, query, dtype=np.float64)
        order = sorted(indices, key=lambda i: -scores[i])
        start = 0
        while start < len(order):
            stop = start + 1
            while stop < len(order) and scores[order[stop-1]] - scores[order[stop]] <= 1e-10:
                stop += 1
            group = [(exact(i), i) for i in order[start:stop]]
            yield from sorted(group, key=lambda p: (-p[0], p[1]))
            start = stop

    def plan(self, *, vector=None, anchor=None, limit=8, kind="all", max_bytes=None, opened=()):
        """Plan against the remaining budget, excluding prior whole-source reads.

        The harness verifies actual opens and supplies id, bytes and sha256
        for each. A matching receipt identifies a source in this map but does
        not prove the caller opened it. Requests are independent.
        """
        if ((anchor is None) == (vector is None) or type(limit) is not int or limit < 1
                or kind not in ("all", "image", "nonimage")
                or (max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0))):
            raise ValueError("expected one query and valid limits")
        if not isinstance(opened, (list, tuple)):
            raise ValueError("expected a sequence of prior reads")
        skip = set()
        for receipt in opened:
            if not isinstance(receipt, dict) or not isinstance(receipt.get("id"), str):
                raise ValueError("invalid prior read")
            key = receipt["id"]
            if key not in self.positions:
                raise ValueError("unknown prior source")
            record = self.records[self.positions[key]]
            if (type(receipt.get("bytes")) is not int or receipt["bytes"] != record["size"]
                    or receipt.get("sha256") != record["digest"]):
                raise ValueError("prior read does not match this snapshot")
            skip.add(key)
        if anchor is not None:
            if not isinstance(anchor, str) or anchor not in self.positions:
                raise ValueError("unknown anchor")
            vector = ROW.unpack_from(self.data, self.positions[anchor]*ROW.size)
        if (not isinstance(vector, (list, tuple)) or len(vector) != 4096
                or any(type(x) not in (float, int) for x in vector)):
            raise ValueError("expected 4096 query coordinates")
        norm = math.hypot(*vector)
        if not math.isfinite(norm) or norm <= 1e-8:
            raise ValueError("invalid query norm")
        query = tuple(x/norm for x in vector)
        indices = [i for i, r in enumerate(self.records)
                   if r["id"] != anchor and r["id"] not in skip
                   and (kind == "all" or r["image"] == (kind == "image"))
                   and (max_bytes is None or r["size"] <= max_bytes)]
        selected, used = [], 0
        if not indices:
            return dict(view=self.view, planned_bytes=0, candidates=[])
        for score, i in self._rank(query, indices):
            r = self.records[i]
            if max_bytes is not None and used + r["size"] > max_bytes:
                continue
            selected.append(dict(id=r["id"], image=r["image"], bytes=r["size"],
                                 sha256=r["digest"], score=score))
            used += r["size"]
            if len(selected) == limit or used == max_bytes:
                break
        return dict(view=self.view, planned_bytes=used, candidates=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--fast", action="store_true", help="use NumPy for the full scan")
    args = parser.parse_args()
    reader = Reader(args.map.read_bytes(), digest=args.digest, runtime=args.runtime, fast=args.fast)
    for line in sys.stdin:
        try:
            answer = reader.plan(**json.loads(line))
        except (ValueError, TypeError, OverflowError, RecursionError):
            answer = {"error": "invalid request"}
        print(json.dumps(answer, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
