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

    def __init__(self, blob, *, digest, runtime):
        if type(blob) is not bytes or sha256(blob).hexdigest() != digest:
            raise ValueError("unexpected map digest")
        line, sep, data = blob.partition(b"\n")
        header = json.loads(line)
        if not sep or header["format"] != FORMAT or header["runtime"] != runtime:
            raise ValueError("wrong map format or runtime")
        self.view = header["view"]
        self.records = header["records"]
        keys = [r["id"] for r in self.records]
        if (not keys or any(not isinstance(k, str) or not k for k in keys)
                or len(set(keys)) != len(keys) or len(data) != len(keys)*ROW.size):
            raise ValueError("invalid IDs or payload length")
        for r, row in zip(self.records, ROW.iter_unpack(data), strict=True):
            if (type(r["image"]) is not bool or type(r["size"]) is not int or r["size"] <= 0
                    or not math.isclose(math.hypot(*row), 1., abs_tol=1e-5)):
                raise ValueError("invalid metadata or non-unit row")
        self.positions = {key: i for i, key in enumerate(keys)}
        self.data = data

    def plan(self, *, vector=None, anchor=None, limit=8, kind="all", max_bytes=None):
        """Rank a vector or explore neighbors of an existing source, excluding itself."""
        if ((anchor is None) == (vector is None) or type(limit) is not int or limit < 1
                or kind not in ("all", "image", "nonimage")
                or (max_bytes is not None and (type(max_bytes) is not int or max_bytes < 0))):
            raise ValueError("expected one query and valid limits")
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
        scores = []
        for r, row in zip(self.records, ROW.iter_unpack(self.data), strict=True):
            if r["id"] == anchor or (kind != "all" and r["image"] != (kind == "image")):
                continue
            score = math.fsum(x*y for x, y in zip(query, row))
            scores.append((score, r))
        selected, used = [], 0
        for score, r in sorted(scores, key=lambda pair: -pair[0]):
            if max_bytes is not None and used + r["size"] > max_bytes:
                continue
            selected.append(dict(id=r["id"], image=r["image"], bytes=r["size"],
                                 sha256=r["digest"], score=score))
            used += r["size"]
            if len(selected) == limit:
                break
        return dict(view=self.view, planned_bytes=used, candidates=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("--digest", required=True)
    parser.add_argument("--runtime", required=True)
    args = parser.parse_args()
    reader = Reader(args.map.read_bytes(), digest=args.digest, runtime=args.runtime)
    for line in sys.stdin:
        try:
            answer = reader.plan(**json.loads(line))
        except (ValueError, TypeError, OverflowError, RecursionError):
            answer = {"error": "invalid request"}
        print(json.dumps(answer, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
