"""Writer-only heading lookup over sensitive token fingerprints.

No raw source text retained. Fingerprints are NOT anonymous. Keep private
and rebuild from authorized inputs after any change of permissions.
"""
from collections import defaultdict
from hashlib import sha256

import numpy as np
from scipy.sparse import csr_matrix

from atlas.chunk import redact_source_bytes_v3, tokenize_generic
from atlas.snapshot import is_withheld_path


def _encode(text):
    return b"".join(sha256(word.encode()).digest()[:16] for word in tokenize_generic(text))


def verify(data, keys, layout, census):
    """Check new bytes against BOTH the current manifest and ordered Atlas spans."""
    if set(data) != set(keys):
        raise ValueError("expected exactly the changed sources")
    for key, raw in data.items():
        if (not isinstance(raw, bytes) or is_withheld_path(key) or
                sha256(raw).hexdigest() != census[key].get("content_sha256") or
                redact_source_bytes_v3(raw)[1]):
            raise ValueError("unverified or withheld Atlas source")
        end = 0
        for a, b, digest in layout[key]:
            if a != end or b <= a or sha256(raw[a:b]).hexdigest() != digest:
                raise ValueError("inconsistent snapshot span")
            end = b
        if end != len(raw):
            raise ValueError("incomplete snapshot spans")


class _Block:
    """Sorted positions of first tokens, with full phrase checks on candidate hits."""

    def __init__(self, docs):
        self.docs = docs
        self.keys = tuple(docs)
        lengths = [len(docs[k][1]) // 16 for k in self.keys]
        self.ends = np.cumsum(lengths, dtype=np.int64)
        n = sum(lengths)
        if n >= 2**32:
            raise ValueError("heading block too large")
        prefixes = np.empty(n, dtype=np.uint64)
        offset = 0
        for _, body in docs.values():
            values = np.frombuffer(body, dtype="<u8")[::2]
            prefixes[offset:offset + len(values)] = values
            offset += len(values)
        self.positions = np.argsort(prefixes, kind="stable").astype(np.uint32)
        self.sorted = prefixes[self.positions]

    @classmethod
    def build(cls, data):
        from atlas.benchmarks.embedding_mentions import heading_body

        docs = {}
        for key, raw in data.items():
            heading, body = heading_body(raw)
            docs[key] = _encode(heading), _encode(body)
        return cls(docs)

    @property
    def nbytes(self):
        payload = sum(len(a) + len(b) for a, b in self.docs.values())
        return payload + self.ends.nbytes + self.sorted.nbytes + self.positions.nbytes

    def find(self, headings):
        prefix = np.array([int.from_bytes(h[:8], "little") for h in headings], dtype=np.uint64)
        left = self.sorted.searchsorted(prefix)
        right = self.sorted.searchsorted(prefix, "right")
        for h, a, b in zip(headings, left, right, strict=True):
            for position in self.positions[a:b]:
                doc = self.ends.searchsorted(position, "right")
                offset = int(position) - (int(self.ends[doc - 1]) if doc else 0)
                key = self.keys[doc]
                if self.docs[key][1].startswith(h, offset * 16):
                    yield h, key, offset


class HeadingPostings:
    def __init__(self, blocks=()):
        self.blocks = blocks

    @property
    def nbytes(self):
        return sum(block.nbytes for block in self.blocks)

    def pack(self, keys):
        """Serialize fingerprints in caller-supplied source order for a private writer."""
        docs = {k: pair for block in self.blocks for k, pair in block.docs.items()}
        if set(keys) != docs.keys():
            raise ValueError("inconsistent posting coverage")
        parts = [part for key in keys for part in docs[key]]
        lengths = np.asarray([len(part) for part in parts], dtype="<u8")
        return lengths.tobytes() + b"".join(parts)

    @classmethod
    def unpack(cls, keys, payload):
        """Rebuild the sorted lookup only after verification of the enclosing artifact."""
        lengths = np.frombuffer(payload, dtype="<u8", count=2 * len(keys))
        offset = lengths.nbytes
        if any(int(n) % 16 for n in lengths) or offset + sum(map(int, lengths)) != len(payload):
            raise ValueError("invalid posting lengths")
        docs = {}
        for key, (a, b) in zip(keys, lengths.reshape(-1, 2), strict=True):
            mid = offset + int(a)
            end = mid + int(b)
            docs[key] = bytes(payload[offset:mid]), bytes(payload[mid:end])
            offset = end
        return cls((_Block(docs),))

    def update(self, changes, keys):
        """Copy affected blocks only. Dropped entries do not survive as tombstones."""
        keep = set(keys) - set(changes)
        blocks = []
        for block in self.blocks:
            if keep.issuperset(block.keys):
                blocks.append(block)
            else:
                docs = {k: v for k, v in block.docs.items() if k in keep}
                if docs:
                    blocks.append(_Block(docs))
        if changes:
            blocks.append(_Block.build(changes))
        if len(blocks) > 16:
            blocks = [_Block({k: v for block in blocks for k, v in block.docs.items()})]
        return HeadingPostings(tuple(blocks))

    def links(self, keys):
        pos = {key: i for i, key in enumerate(keys)}
        titles = defaultdict(list)
        found = set()
        for block in self.blocks:
            for key, (heading, _) in block.docs.items():
                if key in found:
                    raise ValueError("duplicate source")
                found.add(key)
                if len(heading) >= 32:
                    titles[heading].append(key)
        if found != pos.keys():
            raise ValueError("inconsistent posting coverage")
        unique = {h: names[0] for h, names in titles.items() if len(names) == 1}
        matches = {}
        for block in self.blocks:
            for title, key, offset in block.find(unique):
                target = unique[title]
                if key != target:
                    matches.setdefault((pos[key], pos[target]), 1 / (1 + offset) ** .5)
        src, dst = zip(*matches) if matches else ([], [])
        return csr_matrix((np.asarray(list(matches.values()), dtype=np.float32), (src, dst)),
                          shape=(len(pos), len(pos)))
