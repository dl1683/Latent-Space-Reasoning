"""Host-only regressions for one budget and pin across successive orientations."""
from dataclasses import dataclass, replace
from hashlib import sha256
from types import SimpleNamespace
import unittest

from atlas.core_read_session import CoreReadSession, StaleCoreGeneration


@dataclass(frozen=True)
class Pointer:
    unit_id: int
    source_id: str
    source_version: str
    byte_start: int
    byte_end: int
    sha256: str


class MultiHopTests(unittest.TestCase):
    def setUp(self):
        self.raw = {"a": b"first", "b": b"second", "c": b"third"}
        self.p = [Pointer(i, k, "v1", 0, len(v), sha256(v).hexdigest())
                  for i, (k, v) in enumerate(self.raw.items())]
        self.pin = SimpleNamespace(version=3, payload=SimpleNamespace(
            epoch_id=1, data_version=2, active_set={0, 1, 2}, pointers=self.p))
        self.fetches = []
        self.atlas = SimpleNamespace(head_state=lambda: (self.pin, False), orient=self.orient)
        self.next_result = self.result(self.p[1])
        self.session = CoreReadSession(self.atlas, self.result(self.p[0]), self.fetch,
                                       calls=3, max_bytes=11)

    def result(self, *pointers):
        return SimpleNamespace(epoch_id=1, data_version=2, pointers=pointers)

    def fetch(self, sid, version, start, end):
        self.fetches.append((sid, version, start, end))
        return self.raw[sid][start:end]

    def orient(self, query, **kwargs):
        self.last_query = (query, kwargs)
        return self.next_result

    def test_followed_pointer_uses_original_budget_and_ledger(self):
        self.session.read(self.p[0])
        with self.assertRaisesRegex(ValueError, "not returned"):
            self.session.read(self.p[1])
        result = self.session.orient_after_read("first lead")
        self.assertEqual(self.last_query[1]["follow_id"], 0)
        self.assertEqual(self.session.read(result.pointers[0]), (0, b"second"))
        self.next_result = self.result(self.p[2], self.p[0])
        self.session.orient_after_read("second lead")
        self.assertEqual(self.last_query[1]["follow_id"], 1)
        self.assertEqual([r["source_id"] for r in self.last_query[1]["opened"]], ["a", "b"])
        self.assertIsNone(self.session.read(self.p[2]))  # shared byte cap exhausted
        with self.assertRaisesRegex(ValueError, "already been read"):
            self.session.read(self.p[0])
        self.assertEqual((self.session.calls, self.session.spent, len(self.fetches)), (2, 11, 2))

    def test_invalid_follow_result_is_not_partially_registered(self):
        self.session.read(self.p[0])
        self.next_result = self.result(self.p[1], replace(self.p[2], sha256="bad"))
        with self.assertRaises(StaleCoreGeneration):
            self.session.orient_after_read("bad result")
        with self.assertRaisesRegex(ValueError, "not returned"):
            self.session.read(self.p[1])
        self.next_result = self.result(self.p[1], self.p[1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.session.orient_after_read("duplicate result")
        with self.assertRaisesRegex(ValueError, "not returned"):
            self.session.read(self.p[1])
        self.assertEqual(len(self.session.core_opened), 1)

    def test_generation_change_during_orientation(self):
        self.session.read(self.p[0])
        def changed(*args, **kwargs):
            self.pin = SimpleNamespace(version=4, payload=self.pin.payload)
            return self.result(self.p[1])
        self.atlas.orient = changed
        with self.assertRaises(StaleCoreGeneration):
            self.session.orient_after_read("racing update")
        with self.assertRaises(StaleCoreGeneration):
            self.session.read(self.p[1])
        self.assertEqual(len(self.fetches), 1)

    def test_mismatched_result_pin_and_empty_result(self):
        self.session.read(self.p[0])
        self.next_result = SimpleNamespace(epoch_id=1, data_version=99, pointers=[self.p[1]])
        with self.assertRaises(StaleCoreGeneration):
            self.session.orient_after_read("wrong pin")
        with self.assertRaisesRegex(ValueError, "not returned"):
            self.session.read(self.p[1])
        self.next_result = self.result()
        self.assertEqual(self.session.orient_after_read("exhausted").pointers, ())
        self.assertEqual(len(self.session.core_opened), 1)


if __name__ == "__main__":
    unittest.main()
