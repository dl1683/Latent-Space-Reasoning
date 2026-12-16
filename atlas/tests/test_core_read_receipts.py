"""CPU-only host receipt tests; no model or corpus data required."""
from hashlib import sha256
from types import SimpleNamespace
import unittest

from atlas.benchmarks.portable_read_session import ReadSession


def fixture():
    raw = b"abcdEFGHijkl"
    h = lambda b: sha256(b).hexdigest()
    spans = [SimpleNamespace(source_id="a", source_version="v1", byte_start=i,
                             byte_end=i+4, sha256=h(raw[i:i+4])) for i in (0, 4, 8)]
    return raw, dict(id="a", bytes=len(raw), sha256=h(raw)), spans


class TestCoreReceipts(unittest.TestCase):
    def test_partial_then_complete(self):
        raw, candidate, spans = fixture()
        session = ReadSession("pin", lambda *a: raw[a[-2]:a[-1]], core_pin=(2, 5))
        self.assertEqual(session.read(candidate, spans, start=4, max_range=8), (4, raw[4:]))
        self.assertEqual(session.opened, [])
        hashes = [s.sha256 for s in spans[1:]]
        first = dict(source_id="a", byte_start=4, byte_end=12,
                     sha256=sha256(b"\0".join(h.encode("ascii") for h in hashes)).hexdigest(),
                     epoch_id=2, data_version=5, chunk_sha256s=hashes)
        self.assertEqual(session.core_opened, [first])
        session.core_opened[0]["chunk_sha256s"].clear()
        self.assertEqual(session.core_opened, [first])
        self.assertIsNone(session.read(candidate, spans, start=4))
        self.assertEqual(session.read(candidate, spans), (0, raw[:4]))
        self.assertEqual(session.core_opened[0], first)
        self.assertEqual(session.core_opened[1], dict(first, byte_start=0, byte_end=4,
                         sha256=spans[0].sha256, chunk_sha256s=[spans[0].sha256]))
        self.assertEqual(session.opened, [candidate])
        self.assertEqual((session.calls, session.spent), (2, 12))

    def test_rejected_reads_never_become_receipts(self):
        raw, candidate, spans = fixture()
        session = ReadSession("pin", lambda *a: b"?"*(a[-1]-a[-2]), core_pin=(2, 5))
        with self.assertRaisesRegex(ValueError, "unverified"):
            session.read(candidate, spans, max_range=8)
        self.assertEqual(session.core_opened, [])
        session = ReadSession("pin", lambda *a: raw[a[-2]:a[-1]], core_pin=(2, 5))
        with self.assertRaisesRegex(ValueError, "whole-source"):
            session.read(dict(candidate, sha256="0"*64), spans)
        self.assertEqual(session.core_opened, [])

    def test_pin_and_receipt_cap(self):
        session = ReadSession("pin", lambda *a: b"")
        with self.assertRaisesRegex(ValueError, "not bound"):
            _ = session.core_opened
        for pin in ((True, 1), (-1, 1), (1,), "1,1"):
            with self.assertRaises(ValueError):
                ReadSession("pin", lambda *a: b"", core_pin=pin)
        with self.assertRaises(ValueError):
            ReadSession("pin", lambda *a: b"", core_pin=(1, 1), calls=17)
        self.assertEqual(ReadSession("pin", lambda *a: b"", core_pin=(1, 1), calls=16).core_opened, [])


if __name__ == "__main__":
    unittest.main()
