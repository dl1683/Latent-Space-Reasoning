import hashlib
import tempfile
import unittest
from pathlib import Path

from atlas.benchmarks.source_pointer_store import PointerIntegrityError, SourcePointerStore


class SourcePointerStoreTests(unittest.TestCase):
    def _store(self, directory: Path) -> SourcePointerStore:
        texts = ["Alpha\nfirst source", "Beta\nsecond source", "Gamma\nthird source"]
        ids = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
        return SourcePointerStore.freeze(
            directory,
            document_ids=ids,
            document_texts=texts,
            dataset_id="fixture",
            dataset_revision="fixture-v1",
            source_file_name="fixture.jsonl",
            source_file_sha256="0" * 64,
            source_file_bytes=12,
            corpus_selection="all fixture rows before query panel selection",
        )

    def test_manifest_is_frozen_and_open_bytes_are_counted(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = self._store(Path(temporary))
            result = store.audit_arm(
                {"q1": [0, 1], "q2": [1, 2]},
                query_ids=["q1", "q2"],
                top_k=2,
            )
        self.assertTrue(store.manifest["selection_is_query_panel_independent"])
        self.assertEqual(result["verified_pointer_dereference_events"], 4)
        self.assertEqual(result["unique_verified_source_records"], 3)
        self.assertEqual(
            result["bytes_returned_by_record_reads"],
            sum(
                int(store.entries[store.document_ids[row]]["length"])
                for row in (0, 1, 1, 2)
            ),
        )
        self.assertEqual(result["record_sha256_checks"], 4)
        self.assertEqual(result["os_file_open_count"], 1)

    def test_changed_source_bytes_reject_the_pointer_arm(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = self._store(Path(temporary))
            with store.corpus_path.open("r+b") as corpus:
                corpus.seek(0)
                original = corpus.read(1)
                corpus.seek(0)
                corpus.write(b"X" if original != b"X" else b"Y")
            with self.assertRaisesRegex(PointerIntegrityError, "record hash mismatch"):
                store.audit_arm({"q1": [0]}, query_ids=["q1"], top_k=1)

    def test_arm_must_return_exactly_top_k_distinct_valid_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = self._store(Path(temporary))
            with self.assertRaisesRegex(PointerIntegrityError, "distinct source pointers"):
                store.audit_arm({"q1": [0, 0]}, query_ids=["q1"], top_k=2)
            with self.assertRaisesRegex(PointerIntegrityError, "outside the frozen corpus"):
                store.audit_arm({"q1": [9]}, query_ids=["q1"], top_k=1)


if __name__ == "__main__":
    unittest.main()
