"""Two verified whole-source reads for the public multimodal comparison.

At ingestion, index text/table bodies and image titles in the same order
as native_multimodal.prepare. Keep raw image files behind the ledger.
Retrieval success says nothing about whether a pictured fact was understood.
"""
from dataclasses import dataclass
from hashlib import sha256
import re

from atlas.benchmarks.native_code_banks import _rank


def _terms(raw):
    return tuple(re.findall(rb"[a-z0-9]+", raw.lower()))


def _mentions(words, title):
    return bool(title) and any(words[p:p+len(title)] == title for p in range(len(words)))


@dataclass(frozen=True)
class Sources:
    """Source IDs are opaque. Bind exact payloads before planning either query."""

    ids: tuple
    bodies: tuple
    images: tuple
    receipts: tuple
    linked: tuple

    @classmethod
    def bind(cls, ids, records):
        ids = tuple(ids)
        records = tuple(records)
        if len(ids) != len(records) or len(set(ids)) != len(ids):
            raise ValueError("expected one unique ID per record")
        images = tuple(raw is not None for _, raw in records)
        if not any(images) or all(images):
            raise ValueError("expected image and non-image sources")
        bodies = tuple(body.encode() for body, _ in records)
        payloads = (body if raw is None else raw for body, (_, raw) in zip(bodies, records))
        receipts = tuple((len(raw), sha256(raw).hexdigest()) for raw in payloads)
        if any(not size for size, _ in receipts):
            raise ValueError("empty source")
        titles = [_terms(b) for b, image in zip(bodies, images) if image]
        linked = tuple(not image and any(_mentions(words, title) for title in titles)
                       for words, image in zip(map(_terms, bodies), images))
        return cls(ids, bodies, images, receipts, linked)

    def read(self, ledger, order, *, title_follow=False):
        """Execute fixed choices or use the first verified text to select an image.

        For title_follow, order gives a text lead then the complete image
        preference order. Choose the longest contiguous title mention by
        word count. Ties and no match preserve the original image priority.
        """
        order = tuple(order)
        if (type(title_follow) is not bool or ledger.calls or ledger.bytes_read or ledger.max_calls != 2
                or len(order) < 2 or len(set(order)) != len(order)
                or any(type(i) is not int or not 0 <= i < len(self.ids) for i in order)):
            raise ValueError("expected distinct active choices and a fresh two-call ledger")
        if title_follow and (self.images[order[0]] or set(order[1:]) != {
                i for i, image in enumerate(self.images) if image}):
            raise ValueError("expected text lead and all image choices")

        def verify(i):
            size, digest = self.receipts[i]
            raw = ledger.open(self.ids[i], 0, size, digest)
            if raw is None:
                raise RuntimeError("unverified or over-budget multimodal source")
            return self.ids[i], raw

        first = verify(order[0])
        if not title_follow:
            return first, verify(order[1])
        words = _terms(first[1])

        def mention(i):
            title = _terms(self.bodies[i])
            if _mentions(words, title):
                return len(title)
            return 0

        return first, verify(max(order[1:], key=mention))

    def lexical(self, ledger, question, mode):
        """Use the shared BM25 implementation. Global has no modality prior."""
        order = _rank(self.bodies, question)
        if mode == "global":
            return self.read(ledger, order)
        if mode not in ("split", "follow", "linked"):
            raise ValueError("unknown lexical mode")
        text = next(i for i in order if not self.images[i])
        if mode == "linked":
            # Ingestion stores one bit per source. Never inspect the question's labels.
            text = next((i for i in order if self.linked[i]), text)
        images = [i for i in order if self.images[i]]
        return self.read(ledger, (text, *images), title_follow=mode != "split")
