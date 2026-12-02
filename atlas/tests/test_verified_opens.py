import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from atlas.benchmarks.verified_opens import OpenLedger


class TestOpenLedger(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p = Path(self.tmp.name) / "source"
        self.p.write_bytes("aéz".encode())
        self.good = sha256("é".encode()).hexdigest()

    def test_actual_disk_and_byte_offsets(self):
        ledger = OpenLedger({"a": self.p}, 2, 4)
        self.assertEqual(ledger.open("a", 1, 3, self.good), "é".encode())
        self.p.write_bytes(b"abcd")
        self.assertIsNone(ledger.open("a", 1, 3, self.good))
        self.assertEqual((ledger.calls, ledger.bytes_read, ledger.verified, ledger.rejected), (2, 4, 1, 1))

    def test_budget_and_duplicate(self):
        ledger = OpenLedger({"a": self.p}, 3, 3)
        self.assertEqual(ledger.open("a", 1, 3, self.good), "é".encode())
        self.assertIsNone(ledger.open("a", 1, 3, self.good))
        self.assertEqual(ledger.open("a", 0, 1, sha256(b"a").hexdigest()), b"a")
        self.assertIsNone(ledger.open("a", 0, 1, sha256(b"a").hexdigest()))
        self.assertEqual((ledger.calls, ledger.bytes_read, ledger.budget_denied), (3, 3, 2))
        repeat = OpenLedger({"a": self.p}, 2, 4)
        for _ in range(2):
            self.assertEqual(repeat.open("a", 1, 3, self.good), "é".encode())
        self.assertEqual((repeat.calls, repeat.bytes_read), (2, 4))

    def test_rejected_reads_never_feed_reseed(self):
        ledger = OpenLedger({"a": self.p}, 4, 20)
        reads = [ledger.open("a", 1, 3, "0" * 64), ledger.open("missing", 0, 1, "0" * 64),
                 ledger.open("a", 3, 8, "0" * 64), ledger.open("a", 1, 3, self.good)]
        self.assertEqual(b"\n".join(x for x in reads if x is not None), "é".encode())
        self.assertEqual((ledger.calls, ledger.bytes_read, ledger.verified, ledger.rejected), (4, 5, 1, 3))

    def test_missing_file_and_no_io_on_denial(self):
        self.p.unlink()
        ledger = OpenLedger({"a": self.p}, 2, 0)
        self.assertIsNone(ledger.open("a", 1, 3, self.good))
        self.assertEqual((ledger.rejected, ledger.budget_denied), (0, 1))
        ledger2 = OpenLedger({"a": self.p}, 1, 2)
        self.assertIsNone(ledger2.open("a", 1, 3, self.good))
        self.assertEqual((ledger2.rejected, ledger2.bytes_read), (1, 0))


if __name__ == "__main__":
    unittest.main()
