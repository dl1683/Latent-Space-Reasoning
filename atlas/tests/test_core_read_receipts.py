"""CPU-only host receipt tests; no model or corpus data required."""
from hashlib import sha256
from types import SimpleNamespace
import unittest

from atlas.benchmarks.portable_read_session import ReadSession
from atlas import Atlas, HashingEncoder


def fixture():
    raw = b"abcdEFGHijkl"
    h = lambda b: sha256(b).hexdigest()
    version = h(raw)[:16]
    spans = [SimpleNamespace(source_id="a", source_version=version, byte_start=i,
                             byte_end=i+4, sha256=h(raw[i:i+4]), epoch_id=2,
                             data_version=5) for i in (0, 4, 8)]
    return raw, dict(id="a", bytes=len(raw), sha256=h(raw)), spans


class TestCoreReceipts(unittest.TestCase):
    def test_partial_then_complete(self):
        raw, candidate, spans = fixture()
        session = ReadSession("pin", lambda *a: raw[a[-2]:a[-1]], core_pin=(2, 5))
        self.assertEqual(session.read(candidate, spans, start=4, max_range=8), (4, raw[4:]))
        self.assertEqual(session.opened, [])
        first = dict(source_id="a", byte_start=4, byte_end=8, sha256=spans[1].sha256,
                     epoch_id=2, data_version=5, chunk_sha256s=[spans[1].sha256])
        second = dict(source_id="a", byte_start=8, byte_end=12, sha256=spans[2].sha256,
                      epoch_id=2, data_version=5, chunk_sha256s=[spans[2].sha256])
        self.assertEqual(session.core_opened, [first, second])
        session.core_opened[0]["chunk_sha256s"].clear()
        self.assertEqual(session.core_opened, [first, second])
        self.assertIsNone(session.read(candidate, spans, start=4))
        self.assertEqual(session.read(candidate, spans), (0, raw[:4]))
        self.assertEqual(session.core_opened[0], first)
        self.assertEqual(session.core_opened[1], second)
        self.assertEqual(session.core_opened[2], dict(first, byte_start=0, byte_end=4,
                         sha256=spans[0].sha256, chunk_sha256s=[spans[0].sha256]))
        self.assertEqual(session.opened, [candidate])
        self.assertEqual((session.calls, session.spent), (2, 12))
        self.assertEqual((session.remaining_calls, session.remaining_bytes), (6, 4084))

    def test_rejected_reads_never_become_receipts(self):
        raw, candidate, spans = fixture()
        session = ReadSession("pin", lambda *a: b"?"*(a[-1]-a[-2]), core_pin=(2, 5))
        with self.assertRaisesRegex(ValueError, "unverified"):
            session.read(candidate, spans, max_range=8)
        self.assertEqual(session.core_opened, [])
        session = ReadSession("pin", lambda *a: raw[a[-2]:a[-1]], core_pin=(2, 5))
        with self.assertRaisesRegex(ValueError, "generation"):
            session.read(dict(candidate, sha256="0"*64), spans)
        self.assertEqual(session.core_opened, [])
        session = ReadSession("pin", lambda *a: raw[a[-2]:a[-1]])
        with self.assertRaisesRegex(ValueError, "whole-source"):
            session.read(dict(candidate, sha256="0"*64), spans)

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

    def test_core_receipts_reject_spans_from_a_different_pin(self):
        raw, candidate, spans = fixture()
        session = ReadSession("pin", lambda *a: raw[a[-2]:a[-1]], core_pin=(2, 5))
        with self.assertRaisesRegex(ValueError, "generation"):
            session.read(candidate, [SimpleNamespace(**{**vars(spans[0]), "epoch_id": 3})])
        self.assertEqual(session.core_opened, [])

    def test_exact_core_receipt_is_valid_with_overlapping_neighbors(self):
        raw = (b"overlapping source evidence remains independently verifiable. " * 50)
        digest = sha256(raw).hexdigest()
        atlas = Atlas(encoder=HashingEncoder(dim=32))
        atlas.maintain(add_or_edit_sources=[("a", raw)], rotate_epoch=True,
                       max_subspans=1, min_bytes=300, max_bytes=512, overlap_bytes=64)
        initial = atlas.orient("overlapping source evidence", k=16, n_seeds=16, steps=0)
        selected = next(pointer for pointer in initial.pointers if pointer.byte_start > 0)
        state = atlas.head().payload
        neighbors = [p for p in state.pointers.values() if p.source_id == "a"]
        self.assertTrue(any(p.byte_start < selected.byte_start < p.byte_end for p in neighbors))

        session = ReadSession(
            "pin", lambda pin, key, version, start, end: raw[start:end],
            core_pin=(initial.epoch_id, initial.data_version), max_bytes=len(raw),
        )
        candidate = dict(id="a", bytes=len(raw), sha256=digest)
        self.assertEqual(
            session.read(candidate, [selected], start=selected.byte_start),
            (selected.byte_start, raw[selected.byte_start:selected.byte_end]),
        )
        receipt, = session.core_opened
        self.assertEqual(receipt["byte_start"], selected.byte_start)
        self.assertEqual(receipt["byte_end"], selected.byte_end)
        with self.assertRaisesRegex(ValueError, "exact-span digest mismatch"):
            atlas.orient("overlapping source evidence", k=8, n_seeds=8, steps=0,
                         opened=[dict(receipt, sha256="0" * 64)], follow_id=0)
        atlas.orient("overlapping source evidence", k=8, n_seeds=8, steps=0,
                     opened=session.core_opened, follow_id=0)


if __name__ == "__main__":
    unittest.main()
