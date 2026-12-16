"""End-to-end tests for core-pinned verified range reads."""
from __future__ import annotations

import unittest

from atlas import Atlas, HashingEncoder
from atlas.core_read_session import CoreReadSession, StaleCoreGeneration


class CoreReadSessionTests(unittest.TestCase):
    def setUp(self):
        self.raw = (b"alpha evidence connects regional planning to the incident timeline. " * 35)
        self.atlas = Atlas(encoder=HashingEncoder(dim=32))
        self.atlas.maintain(
            add_or_edit_sources=[("src/a.txt", self.raw), ("src/b.txt", b"unrelated notes " * 40)],
            rotate_epoch=True,
            max_subspans=1,
            min_bytes=1,
            max_bytes=512,
            overlap_bytes=0,
        )

    def test_partial_range_receipt_drives_core_follow(self):
        query = "regional planning incident timeline"
        initial = self.atlas.orient(query, k=4, n_seeds=8, steps=0)
        selected = next(pointer for pointer in initial.pointers if pointer.source_id == "src/a.txt")

        def fetch(source_id, source_version, start, end):
            self.assertTrue(source_version)
            return self.raw[start:end]

        session = CoreReadSession(
            self.atlas,
            initial,
            fetch,
            calls=4,
            max_bytes=1024,
        )
        opened = session.read(selected)
        self.assertIsNotNone(opened)
        self.assertEqual(opened[0], selected.byte_start)
        self.assertEqual(session.calls, 1)
        self.assertEqual(session.spent, len(opened[1]))
        self.assertEqual(session.remaining_calls, 3)
        self.assertEqual(session.remaining_bytes, 1024 - len(opened[1]))
        receipt = session.core_opened[0]
        self.assertEqual(receipt["source_id"], selected.source_id)
        self.assertEqual(receipt["epoch_id"], initial.epoch_id)
        self.assertEqual(receipt["data_version"], initial.data_version)
        self.assertEqual(receipt["byte_start"], selected.byte_start)
        self.assertEqual(receipt["byte_end"], selected.byte_end)
        self.assertEqual(len(receipt["chunk_sha256s"]), 1)

        followed = session.orient_after_read(query, k=4, n_seeds=8, steps=0)
        self.assertEqual(followed.epoch_id, initial.epoch_id)
        self.assertEqual(followed.data_version, initial.data_version)

    def test_old_orientation_cannot_open_against_new_generation(self):
        initial = self.atlas.orient("regional planning", k=2, n_seeds=4, steps=0)
        session = CoreReadSession(
            self.atlas,
            initial,
            lambda source_id, source_version, start, end: self.raw[start:end],
        )
        changed = self.raw + b"new revision evidence"
        self.atlas.maintain(
            add_or_edit_sources=[("src/a.txt", changed)],
            rotate_epoch=True,
            max_subspans=1,
            min_bytes=1,
            max_bytes=512,
            overlap_bytes=0,
        )
        with self.assertRaises(StaleCoreGeneration):
            session.read(initial.pointers[0])
        with self.assertRaises(StaleCoreGeneration):
            _ = session.core_opened
        with self.assertRaises(StaleCoreGeneration):
            CoreReadSession(
                self.atlas,
                initial,
                lambda source_id, source_version, start, end: changed[start:end],
            )

    def test_unverified_host_bytes_never_create_receipt(self):
        initial = self.atlas.orient("regional planning", k=2, n_seeds=4, steps=0)
        selected = initial.pointers[0]
        session = CoreReadSession(
            self.atlas,
            initial,
            lambda source_id, source_version, start, end: b"?" * (end - start),
        )
        with self.assertRaisesRegex(ValueError, "unverified"):
            session.read(selected)
        self.assertEqual(session.core_opened, [])

    def test_ordinary_orientation_preserves_read_budget(self):
        query = "regional planning incident timeline"
        initial = self.atlas.orient(query, k=4, n_seeds=8, steps=0)
        selected = initial.pointers[0]
        session = CoreReadSession(
            self.atlas,
            initial,
            lambda source_id, source_version, start, end: (
                self.raw if source_id == "src/a.txt" else b"unrelated notes " * 40
            )[start:end],
            calls=1,
            max_bytes=1024,
        )
        self.assertIsNotNone(session.read(selected))
        result = session.orient("unrelated notes", k=4, n_seeds=8, steps=0)
        unread = next(pointer for pointer in result.pointers if pointer.unit_id != selected.unit_id)
        self.assertIsNone(session.read(unread))
        self.assertEqual(session.calls, 1)
        self.assertEqual(session.remaining_calls, 0)
        self.assertEqual(len(session.core_opened), 1)


if __name__ == "__main__":
    unittest.main()

