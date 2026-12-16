"""Private phrase pointers for a pinned vector bank. Standard library at read time."""
from hashlib import sha256
import struct


_HEADER = struct.Struct("<8s32sI")
_MAGIC = b"ATLSPTR1"


def _layout(n):
    if not 0 < n < 2**32:
        raise ValueError("invalid source count")
    return struct.Struct("<32H" if n <= 65535 else "<32I")


def build(graph, *, bank_digest, source_digests):
    """Bind PhraseRoute to a host-authenticated bank and ordered source hashes."""
    import numpy as np

    n = len(graph.digests)
    record = _layout(n)
    if tuple(source_digests) != graph.digests or graph.links.shape != (n, n):
        raise ValueError("misaligned source order")
    pin = bytes.fromhex(bank_digest)
    if len(pin) != 32:
        raise ValueError("invalid bank digest")
    blob = bytearray(_HEADER.pack(_MAGIC, pin, n))
    links = graph.links
    for i in range(n):
        a, b = links.indptr[i:i+2]
        ids = links.indices[a:b][np.argsort(-links.data[a:b], kind="stable")].tolist()
        if (len(ids) > 32 or len(set(ids)) != len(ids)
                or any(j < 0 or j >= n or j == i for j in ids)):
            raise ValueError("invalid phrase pointers")
        blob.extend(record.pack(*(ids + [n]*(32-len(ids)))))
    return bytes(blob), sha256(blob).hexdigest()


class Pointers:
    def __init__(self, blob, *, digest, bank_digest, count):
        if type(blob) is not bytes or len(blob) < _HEADER.size or sha256(blob).hexdigest() != digest:
            raise ValueError("unexpected pointer digest")
        magic, pin, n = _HEADER.unpack_from(blob)
        self._record = _layout(n)
        if (magic != _MAGIC or pin.hex() != bank_digest or n != count
                or len(blob) != _HEADER.size + n*self._record.size):
            raise ValueError("wrong pointer bank or format")
        self._blob = blob
        self.count = n

    def neighbors(self, i):
        if not 0 <= i < self.count:
            raise ValueError("invalid source position")
        offset = _HEADER.size + int(i)*self._record.size
        row = self._record.unpack_from(self._blob, offset)
        if any(j > self.count or j == i for j in row):
            raise ValueError("invalid pointer")
        return (j for j in row if j != self.count)

    def extend(self, plan, sizes):
        """Keep four reads and spend no more than the original eight-read plan."""
        plan = list(plan)
        if (len(sizes) != self.count or len(plan) > 8 or len(set(plan)) != len(plan)
                or any(not 0 <= i < self.count for i in plan)):
            raise ValueError("invalid plan")
        budget = sum(sizes[i] for i in plan)
        if budget > 4096 or any(sizes[i] <= 0 for i in plan):
            raise ValueError("invalid plan cost")
        return _extend(plan, sizes, self.neighbors, plan[:2], 4, budget, len(plan))


def _extend(plan, sizes, neighbors, seeds, keep, budget, limit, *, lead=False, pool=None):
    result = list(plan[:keep])
    remaining = budget - sum(sizes[i] for i in result)
    for seed in seeds:
        if len(result) == limit:
            break
        for i in neighbors(seed):
            if sizes[i] <= 0:
                raise ValueError("invalid source size")
            if i in result or sizes[i] > remaining or (pool is not None and i not in pool):
                continue
            result.append(i)
            remaining -= sizes[i]
            if not lead or len(result) == min(4, limit):
                break
    for i in plan[keep:]:
        if len(result) < limit and i not in result and sizes[i] <= remaining:
            result.append(i)
            remaining -= sizes[i]
    return result
