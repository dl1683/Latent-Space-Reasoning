"""End-to-end tests for core-pinned verified range reads."""
from __future__ import annotations

from dataclasses import replace
import tempfile
import threading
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

    def test_exported_receipt_cannot_suppress_across_independent_same_version_lineages(self):
        initial = self.atlas.orient("regional planning incident timeline", k=4, n_seeds=8, steps=0)
        selected = next(p for p in initial.pointers if p.source_id == "src/a.txt")
        session = CoreReadSession(self.atlas, initial, lambda _s, _v, start, end: self.raw[start:end])
        self.assertIsNotNone(session.read(selected))
        receipt = session.core_opened[0]
        self.assertEqual(receipt["snapshot_lineage_id"], self.atlas.snapshot.lineage_id)
        self.assertEqual(receipt["loaded_manifest_sha256"], self.atlas.snapshot._loaded_manifest_sha256)
        with self.assertRaisesRegex(ValueError, "invalid snapshot lineage/manifest identity"):
            self.atlas.orient(
                "regional planning incident timeline",
                opened=[dict(receipt, snapshot_lineage_id=None, loaded_manifest_sha256=None)],
                k=4, n_seeds=8, steps=0,
            )

        other = Atlas(encoder=HashingEncoder(dim=32))
        other.maintain(
            add_or_edit_sources=[("src/a.txt", self.raw), ("src/b.txt", b"unrelated notes " * 40)],
            rotate_epoch=True,
            max_subspans=1,
            min_bytes=1,
            max_bytes=512,
            overlap_bytes=0,
        )
        self.assertEqual((other.snapshot.epoch_id, other.snapshot.data_version),
                         (self.atlas.snapshot.epoch_id, self.atlas.snapshot.data_version))
        self.assertNotEqual(other.snapshot.lineage_id, self.atlas.snapshot.lineage_id)
        with self.assertRaisesRegex(ValueError, "snapshot lineage/manifest identity"):
            other.orient("regional planning incident timeline", opened=[receipt], k=4, n_seeds=8, steps=0)

    def test_divergent_in_memory_forks_reject_each_others_receipts(self):
        query = "regional planning incident timeline"
        with tempfile.TemporaryDirectory() as root:
            self.atlas.save(root)
            for legacy_lineage in (False, True):  # legacy manifests load with an empty lineage id
                forks, receipts, results, sessions = [], [], [], []
                for word in (b"left ", b"right "):
                    fork = Atlas.load(root, HashingEncoder(dim=32), mmap=False)
                    if legacy_lineage:
                        fork.snapshot.lineage_id = ""
                    fork.maintain(add_or_edit_sources=[("src/b.txt", word * 80)], max_subspans=1,
                                  min_bytes=1, max_bytes=512, overlap_bytes=0)
                    result = fork.orient(query, k=4, n_seeds=8, steps=0)
                    session = CoreReadSession(fork, result, lambda _s, _v, start, end: self.raw[start:end])
                    session.read(next(p for p in result.pointers if p.source_id == "src/a.txt"))
                    forks.append(fork)
                    results.append(result)
                    sessions.append(session)
                    receipts.append(session.core_opened[0])
                left, right = (f.head().payload for f in forks)
                for field in ("epoch_id", "data_version", "snapshot_lineage_id", "loaded_manifest_sha256"):
                    self.assertEqual(getattr(left, field), getattr(right, field))
                self.assertEqual(left.loaded_manifest_sha256, "")
                for i, fork in enumerate(forks):
                    own, foreign = receipts[i], receipts[1 - i]
                    fork.orient(query, opened=[own], follow_id=own, k=4, n_seeds=8, steps=0)
                    unidentified = {k: v for k, v in own.items() if k != "generation_instance_id"}
                    legacy = {k: v for k, v in own.items() if k not in (
                        "snapshot_lineage_id", "loaded_manifest_sha256", "generation_instance_id")}
                    self.assertEqual([sessions[i].receipt_index(r) for r in (own, legacy, foreign, unidentified)],
                                     [0, 0, None, None])
                    for bad in (foreign, unidentified):
                        with self.subTest(legacy=legacy_lineage, fork=i), self.assertRaisesRegex(
                                ValueError, "snapshot lineage/manifest"):
                            fork.orient(query, opened=[bad], k=4, n_seeds=8, steps=0)
                    with self.assertRaisesRegex(StaleCoreGeneration, "in-memory generation"):
                        CoreReadSession(fork, results[1 - i], lambda _s, _v, a, b: self.raw[a:b])

    def test_graph_replaced_copy_rejects_original_receipts(self):
        from atlas.benchmarks.gate4a_code_panel import _build_shuffled_atlas

        query = "regional planning incident timeline"

        def fetch(_source_id, _version, start, end):
            return self.raw[start:end]

        with tempfile.TemporaryDirectory() as root:
            for saved in (False, True):  # generation-bound base, then manifest-bound base
                if saved:
                    self.atlas.save(root)
                self.assertEqual(bool(self.atlas.head().payload.loaded_manifest_sha256), saved)
                result = self.atlas.orient(query, k=4, n_seeds=8, steps=0)
                session = CoreReadSession(self.atlas, result, fetch)
                session.read(next(p for p in result.pointers if p.source_id == "src/a.txt"))
                receipt = session.core_opened[0]
                ids = ("snapshot_lineage_id", "loaded_manifest_sha256", "generation_instance_id")
                for nulled in (dict.fromkeys(ids), *({k: None} for k in ids)):  # explicit None is not absent
                    self.assertIsNone(session.receipt_index({**receipt, **nulled}))
                shuffled =_build_shuffled_atlas(self.atlas)
                with self.subTest(saved=saved):
                    with self.assertRaisesRegex(ValueError, "snapshot lineage/manifest"):
                        shuffled.orient(query, opened=[receipt], follow_id=receipt, k=4, n_seeds=8, steps=0)
                    with self.assertRaises(StaleCoreGeneration):
                        CoreReadSession(shuffled, result, fetch)
                self.atlas.orient(query, opened=[receipt], k=4, n_seeds=8, steps=0)  # the base is untouched

    def test_same_generation_save_invalidates_session_bound_to_old_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            self.atlas.save(root)
            atlas = Atlas.load(root, HashingEncoder(dim=32))
            query = "regional planning incident timeline"
            result = atlas.orient(query, k=4, n_seeds=8, steps=0)
            selected = next(pointer for pointer in result.pointers if pointer.source_id == "src/a.txt")
            session = CoreReadSession(atlas, result, lambda _s, _v, start, end: self.raw[start:end])
            self.assertIsNotNone(session.read(selected))
            old_manifest = session.core_opened[0]["loaded_manifest_sha256"]

            atlas.save(root)

            self.assertNotEqual(atlas.head().payload.loaded_manifest_sha256, old_manifest)
            with self.assertRaisesRegex(StaleCoreGeneration, "snapshot identity changed"):
                session.core_opened
            with self.assertRaisesRegex(StaleCoreGeneration, "snapshot identity changed"):
                session.orient(query, k=4, n_seeds=8, steps=0)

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

    def test_unchanged_pointer_follows_after_incremental_maintain(self):
        old_b = next(
            p for p in self.atlas.orient("unrelated notes", k=4, n_seeds=8, steps=0).pointers
            if p.source_id == "src/b.txt"
        )
        new_b = b"revised unrelated notes " * 30
        self.atlas.maintain(add_or_edit_sources=[("src/b.txt", new_b)], max_subspans=1, min_bytes=1,
                            max_bytes=512, overlap_bytes=0)  # incremental: src/a.txt is untouched
        query = "regional planning incident timeline"
        result = self.atlas.orient(query, k=4, n_seeds=8, steps=0)
        a = next(p for p in result.pointers if p.source_id == "src/a.txt")
        self.assertEqual((result.data_version, a.data_version), (2, 1))
        wire = next(p for p in result.to_dict()["pointers"] if p["unit_id"] == a.unit_id)  # CLI --json parity
        self.assertEqual((wire["data_version"], wire["sha256"]), (2, a.sha256))
        receipt = {k: wire[k] for k in ("source_id", "byte_start", "byte_end", "sha256", "epoch_id", "data_version")}
        self.atlas.orient(query, opened=[receipt], follow_id=0, k=4, n_seeds=8, steps=0)  # wire receipt accepted
        session = CoreReadSession(self.atlas, result, lambda s, v, start, end: self.raw[start:end])
        self.assertIsNone(session.receipt_index(a))
        with self.assertRaisesRegex(ValueError, "follow_id"):
            session.orient(query, follow_id=a, k=4, n_seeds=8, steps=0)  # pointer offered but never read
        self.assertIsNotNone(session.read(a))
        self.assertEqual(session.receipt_index(a), 0)
        bound_receipt = session.core_opened[0]
        self.assertEqual(bound_receipt["data_version"], 2)
        forwarded, follow_index = session.forwarded_receipts(bound_receipt)
        self.assertEqual(follow_index, 0)
        self.assertEqual(forwarded[0], bound_receipt)
        followed_by_receipt = session.orient(query, follow_id=bound_receipt, k=4, n_seeds=8, steps=0)
        self.assertEqual(followed_by_receipt.data_version, 2)
        mismatched_binding = dict(bound_receipt, snapshot_lineage_id="another-lineage")
        with self.assertRaisesRegex(ValueError, "follow_id does not match"):
            session.orient(query, follow_id=mismatched_binding, k=4, n_seeds=8, steps=0)
        partial_binding = dict(bound_receipt)
        partial_binding.pop("loaded_manifest_sha256")
        with self.assertRaisesRegex(ValueError, "both lineage and loaded manifest identity"):
            session.orient(query, follow_id=partial_binding, k=4, n_seeds=8, steps=0)
        followed = session.orient(query, follow_id=a, k=4, n_seeds=8, steps=0)
        self.assertEqual(followed.data_version, 2)
        self.assertEqual(session.orient_after_read(query, follow_id=a, k=4, n_seeds=8, steps=0).data_version, 2)
        stale = dict(session.core_opened[0], data_version=1)  # a v1 receipt dict stays unmatched / rejected
        self.assertIsNone(session.receipt_index(stale))
        with self.assertRaises(ValueError):
            session.orient(query, follow_id=stale, k=4, n_seeds=8, steps=0)
        self.assertIsNone(session.receipt_index(old_b))  # the edited source's old pointer never matches
        with self.assertRaises(ValueError):
            session.read(old_b)

        # Edit preserving original span bytes at [a.byte_start:a.byte_end] must retire old unit a.
        edited_a = self.raw + b" appended revision note."
        self.atlas.maintain(add_or_edit_sources=[("src/a.txt", edited_a)], max_subspans=1, min_bytes=1,
                            max_bytes=512, overlap_bytes=0)
        res_v3 = self.atlas.orient(query, k=4, n_seeds=8, steps=0)
        sess_v3 = CoreReadSession(self.atlas, res_v3, lambda s, v, start, end: edited_a[start:end])
        with self.assertRaises(ValueError):
            sess_v3.read(a)
        a_v3 = next(p for p in res_v3.pointers if p.source_id == "src/a.txt")
        self.assertIsNotNone(sess_v3.read(a_v3))
        receipt_v3 = sess_v3.core_opened[0]

        # Epoch rotation must reject prior-epoch receipt and prior-epoch pointer.
        self.atlas.maintain(rotate_epoch=True, max_subspans=1, min_bytes=1, max_bytes=512, overlap_bytes=0)
        res_e2 = self.atlas.orient(query, k=4, n_seeds=8, steps=0)
        self.assertNotEqual(res_e2.epoch_id, res_v3.epoch_id)
        sess_e2 = CoreReadSession(self.atlas, res_e2, lambda s, v, start, end: edited_a[start:end])
        with self.assertRaises(ValueError):
            sess_e2.read(a_v3)
        with self.assertRaises(ValueError):
            self.atlas.orient(query, opened=[receipt_v3], follow_id=0, k=4, n_seeds=8, steps=0)

        # Withdrawal must reject prior pointer to withdrawn source.
        a_e2 = next(p for p in res_e2.pointers if p.source_id == "src/a.txt")
        self.atlas.maintain(withdraw_sources=["src/a.txt"], max_subspans=1, min_bytes=1, max_bytes=512, overlap_bytes=0)
        res_w = self.atlas.orient(query, k=4, n_seeds=8, steps=0)
        sess_w = CoreReadSession(self.atlas, res_w, lambda s, v, start, end: edited_a[start:end])
        with self.assertRaises(ValueError):
            sess_w.read(a_e2)


    def test_concurrent_read_reserves_unit_and_byte_budget_atomically(self):
        initial = self.atlas.orient("regional planning incident timeline", k=2, n_seeds=4, steps=0)
        selected = initial.pointers[0]
        size = selected.byte_end - selected.byte_start
        entered = threading.Event()
        release = threading.Event()
        fetch_calls = []
        outcomes = []

        def fetch(source_id, source_version, start, end):
            fetch_calls.append((source_id, start, end))
            entered.set()
            release.wait(2.0)
            return self.raw[start:end]

        session = CoreReadSession(self.atlas, initial, fetch, calls=2, max_bytes=size)

        def read():
            try:
                outcomes.append(("ok", session.read(selected)))
            except ValueError as exc:
                outcomes.append(("error", exc))

        first = threading.Thread(target=read)
        second = threading.Thread(target=read)
        first.start()
        self.assertTrue(entered.wait(2.0))
        second.start()
        second.join(0.1)  # the loser is rejected before host I/O; the original race also reaches fetch()
        release.set()
        first.join(2.0)
        second.join(2.0)

        self.assertEqual(len(fetch_calls), 1)
        self.assertEqual(session.spent, size)
        self.assertEqual(session.calls, 1)
        self.assertEqual(len(session.core_opened), 1)
        self.assertEqual(sum(kind == "ok" for kind, _ in outcomes), 1)
        self.assertEqual(sum(kind == "error" for kind, _ in outcomes), 1)

    def test_concurrent_distinct_units_cannot_exceed_byte_budget(self):
        initial = self.atlas.orient("regional planning incident timeline", k=2, n_seeds=4, steps=0)
        first_pointer, second_pointer = initial.pointers[:2]
        self.assertNotEqual(first_pointer.unit_id, second_pointer.unit_id)
        sizes = [p.byte_end - p.byte_start for p in (first_pointer, second_pointer)]
        sources = {"src/a.txt": self.raw, "src/b.txt": b"unrelated notes " * 40}
        entered = threading.Event()
        release = threading.Event()
        fetch_calls = []
        outcomes = []

        def fetch(source_id, source_version, start, end):
            fetch_calls.append((source_id, start, end))
            entered.set()
            release.wait(2.0)
            return sources[source_id][start:end]

        session = CoreReadSession(self.atlas, initial, fetch, calls=2, max_bytes=min(sizes))

        def read(pointer):
            outcomes.append(session.read(pointer))

        first = threading.Thread(target=read, args=(first_pointer,))
        second = threading.Thread(target=read, args=(second_pointer,))
        first.start()
        self.assertTrue(entered.wait(2.0))
        second.start()
        second.join(2.0)
        self.assertFalse(second.is_alive())  # distinct unit is budget-rejected before host I/O
        release.set()
        first.join(2.0)
        second.join(2.0)

        self.assertEqual(len(fetch_calls), 1)
        self.assertEqual(sum(result is not None for result in outcomes), 1)
        self.assertEqual(sum(result is None for result in outcomes), 1)
        self.assertEqual(session.calls, 1)
        self.assertEqual(session.spent, sizes[0])
        self.assertEqual(len(session.core_opened), 1)

    def test_failed_read_rolls_back_reservation_for_subsequent_read(self):
        initial = self.atlas.orient("regional planning incident timeline", k=2, n_seeds=4, steps=0)
        failed_pointer, next_pointer = initial.pointers[:2]
        sizes = [p.byte_end - p.byte_start for p in (failed_pointer, next_pointer)]
        sources = {"src/a.txt": self.raw, "src/b.txt": b"unrelated notes " * 40}
        fail = True

        def fetch(source_id, source_version, start, end):
            if fail:
                return b"?" * (end - start)
            return sources[source_id][start:end]

        session = CoreReadSession(self.atlas, initial, fetch, calls=1, max_bytes=max(sizes))
        with self.assertRaisesRegex(ValueError, "unverified"):
            session.read(failed_pointer)
        self.assertEqual((session.calls, session.spent), (0, 0))
        self.assertEqual((session.attempted_calls, session.attempted_bytes), (1, sizes[0]))  # never refunded
        self.assertEqual(session.remaining_calls, 1)
        self.assertEqual(session.remaining_bytes, max(sizes))
        self.assertEqual(session.core_opened, [])

        fail = False
        self.assertIsNotNone(session.read(next_pointer))
        self.assertEqual((session.calls, session.spent), (1, sizes[1]))
        self.assertEqual((session.attempted_calls, session.attempted_bytes), (2, sizes[0] + sizes[1]))
        self.assertEqual(session.core_opened[0]["source_id"], next_pointer.source_id)
        self.assertIsNone(session.read(failed_pointer))  # budget exhausted: refused before reservation
        self.assertEqual((session.attempted_calls, session.attempted_bytes), (2, sizes[0] + sizes[1]))

    def test_attempted_counters_charge_every_failed_open_monotonically(self):
        """Verified counters stay refund-on-failure; attempted counters charge reader errors, wrong-length and
        unverified bytes, and post-I/O staleness, and never decrease."""
        initial = self.atlas.orient("regional planning incident timeline", k=2, n_seeds=4, steps=0)
        pointer = initial.pointers[0]
        size = pointer.byte_end - pointer.byte_start
        sources = {"src/a.txt": self.raw, "src/b.txt": b"unrelated notes " * 40}
        mode = {"m": "raise"}

        def fetch(source_id, source_version, start, end):
            if mode["m"] == "raise":
                raise OSError("host read failed")
            if mode["m"] == "short":
                return sources[source_id][start:end - 1]
            if mode["m"] == "garbage":
                return b"?" * (end - start)
            return sources[source_id][start:end]

        session = CoreReadSession(self.atlas, initial, fetch, calls=8, max_bytes=8 * size)
        history = []
        for m, exc, msg in (("raise", OSError, "host read"), ("short", ValueError, "length"),
                            ("garbage", ValueError, "unverified")):
            mode["m"] = m
            with self.assertRaisesRegex(exc, msg):
                session.read(pointer)
            history.append((session.attempted_calls, session.attempted_bytes))
            self.assertEqual((session.calls, session.spent), (0, 0))  # verified-open accounting refunds
            self.assertEqual(session.core_opened, [])
        self.assertEqual(history, [(1, size), (2, 2 * size), (3, 3 * size)])
        self.assertEqual((session.remaining_calls, session.remaining_bytes), (8, 8 * size))  # attempts never gate

        mode["m"] = "ok"
        self.assertIsNotNone(session.read(pointer))
        self.assertEqual((session.calls, session.spent, session.attempted_calls, session.attempted_bytes),
                         (1, size, 4, 4 * size))
        with self.assertRaisesRegex(ValueError, "already been read"):
            session.read(pointer)  # refused before reservation: not an attempt
        self.assertEqual((session.attempted_calls, session.attempted_bytes), (4, 4 * size))

        publication = self.atlas._publication
        stale = CoreReadSession(self.atlas, initial, lambda s, v, a, b: (publication.begin_commit(), self.raw[a:b])[1])
        with self.assertRaisesRegex(StaleCoreGeneration, "fenced"):
            stale.read(pointer)  # the pin is fenced after host I/O: bytes transferred, still charged
        self.assertTrue(publication.lift_fence(self.atlas.head()))
        self.assertEqual((stale.calls, stale.spent, stale.attempted_calls, stale.attempted_bytes), (0, 0, 1, size))

    def test_fenced_head_and_manifest_mismatch_are_rejected(self):
        """A failed competing disk commit leaves the old head fenced: no session, bytes or receipts."""
        publication = self.atlas._publication
        initial = self.atlas.orient("regional planning", k=2, n_seeds=4, steps=0)
        selected = initial.pointers[0]

        def fence_during_io(source_id, source_version, start, end):
            publication.begin_commit()  # rival commit fences the SAME head mid-read; it never lands
            return self.raw[start:end]

        session = CoreReadSession(self.atlas, initial, fence_during_io)
        with self.assertRaisesRegex(StaleCoreGeneration, "fenced"):
            session.read(selected)
        self.assertIs(self.atlas.head(), session._pin)  # head unchanged: only the fence blocks it
        with self.assertRaisesRegex(StaleCoreGeneration, "fenced"):
            _ = session.core_opened
        with self.assertRaisesRegex(StaleCoreGeneration, "fenced"):
            CoreReadSession(self.atlas, initial, lambda s, v, a, b: self.raw[a:b])
        self.assertTrue(publication.lift_fence(self.atlas.head()))
        self.assertEqual(session.core_opened, [])  # the fenced read never produced a receipt
        forged = replace(initial, loaded_manifest_sha256="f" * 64)
        with self.assertRaisesRegex(StaleCoreGeneration, "manifest"):
            CoreReadSession(self.atlas, forged, lambda s, v, a, b: self.raw[a:b])

if __name__ == "__main__":
    unittest.main()

