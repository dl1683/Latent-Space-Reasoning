"""atlas.mcp_orient over stdio, with the raw corpus deleted before the server starts."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import shutil
import queue
import re
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile
from unittest import mock

from atlas import Atlas, AtlasSnapshot, HashingEncoder, __main__ as atlas_main
from atlas import mcp_orient
from atlas.mcp_orient import AtlasBackend, OrientServer, _NoEncoder
import atlas.tests.test_container_custody as cc

REPO_ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "alpha/policy.txt": b"Refund policy: customers may request a refund within thirty days of purchase.\n",
    "alpha/notes.txt": b"Quarterly notes: the zephyrlink gateway was migrated to the new datacenter.\n",
    "beta/code.py": b"def quasarbridge_route():\n    return 'handshake with zephyrlink gateway'\n",
}


def _bl(resp: dict) -> dict:
    """A default lean-MCP tool result: text-only; content[0].text is the lossless JSON payload."""
    if "structuredContent" in resp:
        raise AssertionError(f"default lean-MCP result must be text-only: {sorted(resp)}")
    return json.loads(resp["content"][0]["text"])


_IDENTITY_KEYS = ("snapshot_lineage_id", "loaded_manifest_sha256", "generation_instance_id")


def _identity(state) -> dict[str, str]:
    """The receipt binding of a pin: a manifest names itself, an unpublished generation its instance id."""
    out = {key: getattr(state, key) for key in _IDENTITY_KEYS[:2]}
    if not state.loaded_manifest_sha256:
        out[_IDENTITY_KEYS[2]] = state.generation_instance_id
    return out


class _MockNativeReader:
    def __init__(self) -> None:
        self.calls = 0

    def read(self, query: str) -> None:
        self.calls += 1


class _MockTier1Backend:
    kind = "tier1"
    name = "mock_prerope"

    def __init__(self, atlas: Atlas, reader: _MockNativeReader) -> None:
        self.atlas, self.reader = atlas, reader
        self.calls = 0
        self.used_items = ["block-7"]
        self.raw_source_reads = 0
        self.fallback = False
        self.force_partial = False

    def orient(self, query: str, *, k: int, hop2_quota: int, max_per_source: int):
        self.calls += 1
        used = list(self.used_items)
        reader_invocations = 0
        if used:
            self.reader.read(query)
            reader_invocations = 1
        result = self.atlas.orient(query, k=k, max_per_source=max_per_source)
        if self.force_partial:
            result = replace(result, partial=True)
        return result, {
            "actual_backend": "mock_prerope",
            "source_manifest_id": "manifest-sha256:fixture",
            "pin_identity": f"epoch:{result.epoch_id}:data:{result.data_version}",
            "admitted_items": ["block-7"],
            "used_items": used,
            "reader_invocations": reader_invocations,
            "status": "ok",
            "fallback": self.fallback,
            "raw_source_reads": self.raw_source_reads,
            "latent_steps": 1 if used else 0,
            "memory_budget": {"blocks": 1},
        }


def mock_tier1_backend_factory(*, atlas: Atlas, index: Path, encoder: HashingEncoder):
    """Importable fixture for exercising the real MCP startup factory path in a subprocess."""
    del index, encoder
    return _MockTier1Backend(atlas, _MockNativeReader())


class _FlushFails:  # the whole receipt row reaches the file, then flush() reports failure
    def __init__(self, path: Path) -> None:
        self.path = path

    def __enter__(self) -> "_FlushFails":
        self.stream = open(self.path, "ab")
        return self

    def __exit__(self, *exc: object) -> bool:
        self.stream.close()
        return False

    def write(self, data: bytes) -> int:
        return self.stream.write(data)

    def flush(self) -> None:
        self.stream.flush()
        raise OSError("flush failed")


class McpOrientTests(unittest.TestCase):
    def _atlas(self) -> Atlas:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(FILES.items()), withdraw_sources=[], rotate_epoch=True)
        return atlas

    def test_stale_attempt_raw_read_cannot_be_hidden_by_clean_retry(self) -> None:
        atlas, pin = self._atlas(), "a" * 64

        class _StaleRawThenClean(_MockTier1Backend):
            def orient(self, query: str, **kw: Any):
                self.raw_source_reads = 1 if self.calls == 0 else 0  # attempt 1 reads raw, attempt 2 clean
                res, rec = super().orient(query, **kw)
                return replace(res, loaded_manifest_sha256=pin), rec

        backend = _StaleRawThenClean(atlas, _MockNativeReader())
        with tempfile.TemporaryDirectory() as tmp:
            server = OrientServer(atlas, backend=backend, receipt_path=Path(tmp) / "r.jsonl", run_id="raw-retry")
            server._index_dir, server._adopted_disk_token = Path(tmp), f"sha256:{pin}"
            with mock.patch.object(server, "_sync_disk_generation", return_value=True), \
                    mock.patch.object(server, "_disk_token_now", side_effect=["changed", f"sha256:{pin}"]):
                resp = server.call_orient({"query": "refund within thirty days", "k": 2})
            row = json.loads((Path(tmp) / "r.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(backend.calls, 1)  # never retried past a raw read
        self.assertEqual(resp["structuredContent"]["pointers"], [])  # nothing served
        self.assertEqual((row["event"], row["abort_reason"]), ("stale_aborted", "generation_changed"))
        self.assertEqual((row["memory_status"], row["raw_source_reads"]), ("raw_source_read_violation", 1))
        self.assertFalse(row["native_memory_success"])
        self.assertEqual(server._run_totals["raw_source_reads"], 1)

    def test_discarded_attempt_work_counters_carry_forward_and_persist_on_stale_abort(self) -> None:
        atlas, pin = self._atlas(), "a" * 64
        object.__setattr__(atlas.head().payload, "loaded_manifest_sha256", pin)  # the head IS the accepted pin

        class _ReaderEveryAttempt(_MockTier1Backend):
            def orient(self, query: str, **kw: Any):
                attempt = self.calls
                res, rec = super().orient(query, **kw)
                rec.update(reader_invocations=2, latent_steps=3)  # discarded or not, this work happened
                if attempt == 1 and self.accept_without_reader:  # accepted: memory used, its own reader idle
                    rec.update(admitted_items=["block-9"], used_items=["block-9"], reader_invocations=0,
                               latent_steps=0)
                return replace(res, loaded_manifest_sha256=pin), rec

        for name, tokens in (("abort", ["changed", "changed-again"]), ("accepted", ["changed", f"sha256:{pin}"])):
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                receipts = Path(tmp) / "r.jsonl"
                backend = _ReaderEveryAttempt(atlas, _MockNativeReader())
                backend.accept_without_reader = name == "accepted"
                server = OrientServer(atlas, backend=backend, receipt_path=receipts, run_id=f"work-{name}")
                server._index_dir, server._adopted_disk_token = Path(tmp), f"sha256:{pin}"
                with mock.patch.object(server, "_sync_disk_generation", return_value=True), \
                        mock.patch.object(server, "_disk_token_now", side_effect=tokens):
                    server.call_orient({"query": "refund within thirty days", "k": 2})
                (row,) = [json.loads(x) for x in receipts.read_text(encoding="utf-8").splitlines()]
                restarted = OrientServer(atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),
                                         receipt_path=receipts, run_id=f"work-{name}")
                self.assertEqual(backend.calls, 2)
                if name == "abort":
                    self.assertEqual((row["event"], row["reader_invocations"], row["latent_steps"]),
                                     ("stale_aborted", 4, 6))
                    self.assertEqual((row["admitted_items"], row["used_items"]), ([], []))
                else:  # only the accepted attempt's pointer identities; its own reader status decides
                    self.assertEqual((row["reader_invocations"], row["latent_steps"]), (2, 3))
                    self.assertEqual((row["admitted_items"], row["used_items"]), (["block-9"], ["block-9"]))
                    self.assertEqual(row["memory_status"], "reader_not_invoked")
                    self.assertFalse(row["native_memory_success"])
                for totals in (server._run_totals, restarted._run_totals):
                    self.assertEqual((totals["reader_invocations"], totals["latent_steps"]),
                                     (row["reader_invocations"], row["latent_steps"]))
                self.assertEqual(restarted._run_totals, server._run_totals)

    def test_retry_exception_after_stale_attempt_still_records_its_work(self) -> None:
        atlas, pin = self._atlas(), "a" * 64

        class _StaleThenRaise(_MockTier1Backend):
            def orient(self, query: str, **kw: Any):
                if self.calls:
                    self.calls += 1
                    raise RuntimeError("retry blew up at /secret/path.txt")
                res, rec = super().orient(query, **kw)
                rec.update(reader_invocations=2, latent_steps=3)
                return replace(res, loaded_manifest_sha256=pin), rec

        with tempfile.TemporaryDirectory() as tmp:
            receipts = Path(tmp) / "r.jsonl"
            backend = _StaleThenRaise(atlas, _MockNativeReader())
            server = OrientServer(atlas, backend=backend, receipt_path=receipts, run_id="stale-then-raise")
            server._index_dir, server._adopted_disk_token = Path(tmp), f"sha256:{pin}"
            with mock.patch.object(server, "_sync_disk_generation", return_value=True), \
                    mock.patch.object(server, "_disk_token_now", side_effect=["changed"]), \
                    self.assertRaisesRegex(RuntimeError, "retry blew up"):
                server.call_orient({"query": "refund within thirty days", "k": 2})
            raw = receipts.read_text(encoding="utf-8")
            (row,) = [json.loads(x) for x in raw.splitlines()]
            restarted = OrientServer(atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),
                                     receipt_path=receipts, run_id="stale-then-raise")
        self.assertEqual(backend.calls, 2)
        self.assertEqual((row["schema_version"], row["accounting_semantics"], row["event"], row["abort_reason"]),
                         (1, "all_returned_attempts", "stale_aborted", "generation_changed"))
        self.assertEqual((row["backend_invocations"], row["reader_invocations"], row["latent_steps"]), (1, 2, 3))
        self.assertEqual((row["admitted_items"], row["used_items"], row["pin_identity"]), ([], [], None))
        for leaked in ("retry blew up", "secret", "refund"):
            self.assertNotIn(leaked, raw)
        for totals in (server._run_totals, restarted._run_totals):
            self.assertEqual((totals["reader_invocations"], totals["latent_steps"]), (2, 3))
        self.assertEqual(restarted._run_totals, server._run_totals)

    def test_failed_stale_abort_append_still_counts_raw_reads_exactly_once(self) -> None:
        atlas = self._atlas()
        with tempfile.TemporaryDirectory() as tmp:
            receipts = Path(tmp) / "r.jsonl"
            server = OrientServer(atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),
                                  receipt_path=receipts, run_id="raw-append-fail")
            with mock.patch.object(server, "_open_receipt_append", side_effect=OSError("disk full")):
                server._write_stale_abort_receipt(backend_invocations=1, abort_reason="generation_changed",
                                                  adopted_before_abort=True, backend_wall_ms=1.0, raw_source_reads=2)
            self.assertFalse(receipts.exists() and receipts.read_bytes())  # nothing committed (rolled back)
            self.assertEqual((server._call_index, server._run_totals["raw_source_reads"]), (0, 2))
            server.call_orient({"query": "refund within thirty days", "k": 2})
            (row,) = [json.loads(x) for x in receipts.read_text(encoding="utf-8").splitlines()]
            restarted = OrientServer(atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),
                                     receipt_path=receipts, run_id="raw-append-fail")
        self.assertEqual(row["call_index"], 1)  # committed indices stay gap-free
        self.assertEqual(row["run_totals"]["raw_source_reads"], 2)  # the lost violation is visible, never doubled
        self.assertEqual(server._run_totals["raw_source_reads"], 2)
        # Replay folds the committed row's cumulative run_totals, so the lost row's counts survive restart.
        self.assertEqual(restarted._call_index, 1)
        self.assertEqual({k: restarted._run_totals[k] for k in ("calls", "partial_calls", "raw_source_reads")},
                         {"calls": 2, "partial_calls": 1, "raw_source_reads": 2})
        self.assertEqual(restarted._run_totals, server._run_totals)

    def test_failed_call_receipt_append_still_counts_raw_reads_across_restart(self) -> None:
        atlas = self._atlas()
        q = {"query": "refund within thirty days", "k": 2}
        with tempfile.TemporaryDirectory() as tmp:
            receipts = Path(tmp) / "r.jsonl"
            backend = _MockTier1Backend(atlas, _MockNativeReader())
            server = OrientServer(atlas, backend=backend, receipt_path=receipts, run_id="call-append-fail")
            backend.raw_source_reads = 3
            with mock.patch.object(server, "_open_receipt_append", side_effect=OSError("disk full")), \
                    self.assertRaisesRegex(OSError, "disk full"):
                server.call_orient(q)  # the receipt fails closed, but the raw reads are not discarded
            self.assertEqual((server._call_index, server._run_totals["calls"],
                              server._run_totals["raw_source_reads"]), (0, 1, 3))
            # A txn that fails before its body (receipt lock busy) still counts the call exactly once.
            with mock.patch.object(server, "_receipt_file_lock", side_effect=TimeoutError("busy")):
                server._write_stale_abort_receipt(backend_invocations=1, abort_reason="generation_changed",
                                                  adopted_before_abort=True, backend_wall_ms=1.0)
            self.assertEqual((server._call_index, server._run_totals["calls"]), (0, 2))
            backend.raw_source_reads = 0
            server.call_orient(q)
            (row,) = [json.loads(x) for x in receipts.read_text(encoding="utf-8").splitlines()]
            restarted = OrientServer(atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),
                                     receipt_path=receipts, run_id="call-append-fail")
        self.assertEqual((row["call_index"], row["raw_source_reads"]), (1, 0))
        self.assertEqual((row["run_totals"]["calls"], row["run_totals"]["raw_source_reads"]), (3, 3))
        self.assertEqual((server._run_totals["calls"], server._run_totals["raw_source_reads"]), (3, 3))
        self.assertEqual(restarted._call_index, 1)
        self.assertEqual(restarted._run_totals, server._run_totals)

    def test_lock_exit_failure_after_commit_is_not_carried_over(self) -> None:
        atlas = self._atlas()
        q = {"query": "refund within thirty days", "k": 2}
        with tempfile.TemporaryDirectory() as tmp:
            receipts = Path(tmp) / "r.jsonl"
            backend = _MockTier1Backend(atlas, _MockNativeReader())
            backend.raw_source_reads = 2
            make = lambda: OrientServer(atlas, backend=backend, receipt_path=receipts, run_id="lock-exit")  # noqa: E731
            server = make()
            real_lock = server._receipt_file_lock

            @contextlib.contextmanager
            def lock_exit_fails(*args: Any, **kwargs: Any):
                with real_lock(*args, **kwargs):
                    yield
                raise OSError("lock cleanup failed")

            with mock.patch.object(server, "_receipt_file_lock", side_effect=lock_exit_fails), \
                    self.assertRaisesRegex(OSError, "lock cleanup failed"):
                server.call_orient(q)
            self.assertEqual(set(server._unpersisted_totals.values()), {0})
            server.call_orient(q)
            rows = [json.loads(x) for x in receipts.read_text(encoding="utf-8").splitlines()]
            restarted = make()
        self.assertNotIn("carryover_totals", rows[1])
        self.assertEqual([row["run_totals"]["calls"] for row in rows], [1, 2])
        self.assertEqual([row["run_totals"]["raw_source_reads"] for row in rows], [2, 4])
        self.assertEqual((restarted._run_totals["calls"], restarted._run_totals["raw_source_reads"]), (2, 4))
        self.assertEqual(restarted._run_totals, server._run_totals)

    def test_unverified_complete_row_is_adopted_never_double_counted(self) -> None:
        atlas = self._atlas()
        q = {"query": "refund within thirty days", "k": 2}
        for other_writer in (False, True):
            with self.subTest(other_writer=other_writer), tempfile.TemporaryDirectory() as tmp:
                receipts = Path(tmp) / "r.jsonl"
                make = lambda: OrientServer(atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),  # noqa: E731
                                            receipt_path=receipts, run_id="adopt")
                server = make()
                real_size, seen = server._receipt_size, {"n": 0}

                def size() -> int:  # the pre-append size read works; the post-failure verify stat fails
                    seen["n"] += 1
                    if seen["n"] == 1:
                        return real_size()
                    raise OSError("stat failed")

                with mock.patch.object(server, "_open_receipt_append", side_effect=lambda: _FlushFails(receipts)), \
                        mock.patch.object(server, "_truncate_receipt", side_effect=OSError("locked")), \
                        mock.patch.object(server, "_receipt_size", side_effect=size):
                    server._write_stale_abort_receipt(backend_invocations=1, abort_reason="generation_changed",
                                                      adopted_before_abort=True, backend_wall_ms=1.0,
                                                      raw_source_reads=2)
                self.assertEqual(server._receipt_tainted_offset, 0)  # the exact row is on disk, unverified
                self.assertEqual((server._call_index, server._run_totals["raw_source_reads"]), (0, 2))
                if other_writer:  # another writer adopts the committed row and appends after it
                    make().call_orient(q)
                server.call_orient(q)
                rows = [json.loads(x) for x in receipts.read_text(encoding="utf-8").splitlines()]
                restarted = make()
                n = 3 if other_writer else 2
                self.assertEqual([r["call_index"] for r in rows], list(range(1, n + 1)))
                self.assertIsNone(server._receipt_tainted_offset)
                self.assertIsNone(server._tainted_counted_row)
                self.assertEqual((server._call_index, server._run_totals["calls"],
                                  server._run_totals["raw_source_reads"]), (n, n, 2))  # 2, never 4
                self.assertEqual(rows[-1]["run_totals"]["raw_source_reads"], 2)
                self.assertEqual((restarted._call_index, restarted._run_totals), (n, server._run_totals))

    def test_torn_row_is_never_adopted_over_another_writers_identical_row(self) -> None:
        class _Torn:  # 20 bytes of the row reach the file, then the write fails
            def __init__(self, path: Path) -> None:
                self.path = path

            def __enter__(self) -> "_Torn":
                self.stream = open(self.path, "ab")
                return self

            def __exit__(self, *exc: object) -> bool:
                self.stream.close()
                return False

            def write(self, data: bytes) -> int:
                self.stream.write(bytes(data[:20]))
                self.stream.flush()
                raise OSError("disk full")

        atlas = self._atlas()
        abort = dict(backend_invocations=1, abort_reason="generation_changed", adopted_before_abort=True,
                     backend_wall_ms=1.0)
        with tempfile.TemporaryDirectory() as tmp:
            receipts = Path(tmp) / "r.jsonl"
            make = lambda: OrientServer(atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),  # noqa: E731
                                        receipt_path=receipts, run_id="torn")
            a, b = make(), make()
            with mock.patch.object(a, "_open_receipt_append", side_effect=lambda: _Torn(receipts)), \
                    mock.patch.object(a, "_truncate_receipt", side_effect=OSError("locked")):
                a._write_stale_abort_receipt(**abort)
            self.assertEqual(a._receipt_tainted_offset, 0)
            self.assertIsNone(a._tainted_counted_row)  # a torn row is never a candidate for adoption
            b._write_stale_abort_receipt(**abort)  # truncates A's torn tail; commits identical bytes
            a.call_orient({"query": "refund within thirty days", "k": 2})
            rows = [json.loads(x) for x in receipts.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["call_index"] for r in rows], [1, 2])
        self.assertEqual((a._call_index, a._run_totals["calls"]), (2, 3))  # A's lost abort + B's abort + call

    def test_independent_writers_failed_calls_are_added_on_replay(self) -> None:
        atlas = self._atlas()
        with tempfile.TemporaryDirectory() as tmp:
            receipts = Path(tmp) / "r.jsonl"
            make = lambda: OrientServer(atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),  # noqa: E731
                                        receipt_path=receipts, run_id="carry")
            a, b = make(), make()
            for writer in (a, b):  # each writer loses its own stale abort (2 raw reads) independently
                with mock.patch.object(writer, "_open_receipt_append", side_effect=OSError("disk full")):
                    writer._write_stale_abort_receipt(backend_invocations=1, abort_reason="generation_changed",
                                                      adopted_before_abort=True, backend_wall_ms=1.0,
                                                      raw_source_reads=2)
            a.call_orient({"query": "refund within thirty days", "k": 2})
            b.call_orient({"query": "refund within thirty days", "k": 2})
            rows = [json.loads(x) for x in receipts.read_text(encoding="utf-8").splitlines()]
            restarted = make()
        lost = {"calls": 1, "partial_calls": 1, "raw_source_reads": 2}
        self.assertEqual([r.get("carryover_totals") for r in rows], [lost, lost])
        self.assertEqual([r["run_totals"]["calls"] for r in rows], [2, 4])  # max alone would replay 3
        for server in (b, restarted):
            self.assertEqual((server._run_totals["calls"], server._run_totals["raw_source_reads"]), (4, 4))
        self.assertEqual(restarted._run_totals, b._run_totals)
        self.assertEqual(set(a._unpersisted_totals.values()) | set(b._unpersisted_totals.values()), {0})

    def test_adopted_unverified_row_settles_its_baked_carryover_once(self) -> None:
        atlas = self._atlas()
        q = {"query": "refund within thirty days", "k": 2}
        with tempfile.TemporaryDirectory() as tmp:
            receipts = Path(tmp) / "r.jsonl"
            make = lambda: OrientServer(atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),  # noqa: E731
                                        receipt_path=receipts, run_id="carry-adopt")
            server = make()
            with mock.patch.object(server, "_open_receipt_append", side_effect=OSError("disk full")):
                server._write_stale_abort_receipt(backend_invocations=1, abort_reason="generation_changed",
                                                  adopted_before_abort=True, backend_wall_ms=1.0, raw_source_reads=2)
            real_size = server._receipt_size

            def size() -> int:  # stat works until the row reaches the file, then the verify stat fails
                if real_size() > 0:
                    raise OSError("stat failed")
                return 0

            with mock.patch.object(server, "_open_receipt_append", side_effect=lambda: _FlushFails(receipts)), \
                    mock.patch.object(server, "_truncate_receipt", side_effect=OSError("locked")), \
                    mock.patch.object(server, "_receipt_size", side_effect=size), \
                    self.assertRaisesRegex(OSError, "flush failed"):
                server.call_orient(q)  # the carryover row is fully on disk, unverified
            self.assertIsNotNone(server._tainted_counted_row)
            server.call_orient(q)  # repair adopts the row and settles its deltas + baked carryover
            rows = [json.loads(x) for x in receipts.read_text(encoding="utf-8").splitlines()]
            restarted = make()
        self.assertEqual(rows[0]["carryover_totals"], {"calls": 1, "partial_calls": 1, "raw_source_reads": 2})
        self.assertNotIn("carryover_totals", rows[1])
        self.assertEqual(set(server._unpersisted_totals.values()), {0})
        self.assertEqual((server._call_index, server._run_totals["calls"], server._run_totals["raw_source_reads"]),
                         (2, 3, 2))
        self.assertEqual((restarted._call_index, restarted._run_totals), (2, server._run_totals))

    def test_rolled_back_row_with_failed_stat_never_adopts_another_writers_identical_row(self) -> None:
        atlas = self._atlas()
        abort = dict(backend_invocations=1, abort_reason="generation_changed", adopted_before_abort=True,
                     backend_wall_ms=1.0, raw_source_reads=2)
        with tempfile.TemporaryDirectory() as tmp:
            receipts = Path(tmp) / "r.jsonl"
            make = lambda: OrientServer(atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),  # noqa: E731
                                        receipt_path=receipts, run_id="rollback-stat")
            a, b = make(), make()
            real_size, seen = a._receipt_size, {"n": 0}

            def size() -> int:  # pre-append size works; the post-rollback verify stat fails
                seen["n"] += 1
                if seen["n"] == 1:
                    return real_size()
                raise OSError("stat failed")

            with mock.patch.object(a, "_open_receipt_append", side_effect=lambda: _FlushFails(receipts)), \
                    mock.patch.object(a, "_receipt_size", side_effect=size):
                a._write_stale_abort_receipt(**abort)  # full row written, rolled back, rollback unverified
            self.assertEqual(a._receipt_tainted_offset, 0)
            self.assertIsNone(a._tainted_counted_row)  # truncated: never a candidate for adoption
            b._write_stale_abort_receipt(**abort)  # commits byte-identical bytes at offset 0
            a.call_orient({"query": "refund within thirty days", "k": 2})
            restarted = make()
        # A's lost abort + B's abort + A's call: 3 calls / 4 raw reads (adoption would give 2 / 2).
        self.assertEqual((a._call_index, a._run_totals["calls"], a._run_totals["raw_source_reads"]), (2, 3, 4))
        self.assertEqual(restarted._run_totals, a._run_totals)

    def test_replay_rejects_null_run_totals_and_invalid_carryover(self) -> None:
        atlas = self._atlas()
        with tempfile.TemporaryDirectory() as tmp:
            receipts = Path(tmp) / "r.jsonl"
            make = lambda: OrientServer(atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),  # noqa: E731
                                        receipt_path=receipts, run_id="strict")
            make().call_orient({"query": "refund within thirty days", "k": 2})
            row = json.loads(receipts.read_text(encoding="utf-8"))
            for patch, msg in (({"run_totals": None}, "invalid run_totals"),
                               ({"carryover_totals": None}, "invalid carryover_totals"),
                               ({"carryover_totals": {"admitted_item_ids": 1}}, "invalid carryover_totals"),
                               ({"carryover_totals": {"calls": -1}}, r"invalid carryover_totals\.calls"),
                               ({"carryover_totals": {"calls": True}}, r"invalid carryover_totals\.calls")):
                with self.subTest(patch=patch):
                    receipts.write_text(json.dumps({**row, **patch}) + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, msg):
                        make()

    def test_replay_fails_closed_across_accounting_semantics_boundary(self) -> None:
        atlas = self._atlas()
        with tempfile.TemporaryDirectory() as tmp:
            receipts = Path(tmp) / "r.jsonl"
            make = lambda run: OrientServer(atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),  # noqa: E731
                                            receipt_path=receipts, run_id=run)
            writer = make("current")
            writer.call_orient({"query": "refund within thirty days", "k": 2})
            writer._write_stale_abort_receipt(backend_invocations=1, abort_reason="generation_changed",
                                              adopted_before_abort=True, backend_wall_ms=1.0, raw_source_reads=1)
            normal, aborted = [json.loads(x) for x in receipts.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(aborted["event"], "stale_aborted")
            for row in (normal, aborted):
                self.assertEqual(row["accounting_semantics"], "all_returned_attempts")
            restarted = make("current")
            self.assertEqual((restarted._call_index, restarted._run_totals), (2, writer._run_totals))

            for patch in ({"accounting_semantics": None}, {"accounting_semantics": "accepted_attempts"}):
                with self.subTest(patch=patch):
                    legacy = [{**row, "run_id": "legacy", **patch} for row in (normal, aborted)]
                    for row in legacy:
                        if row["accounting_semantics"] is None:
                            del row["accounting_semantics"]
                    receipts.write_text("".join(json.dumps(r) + "\n" for r in legacy), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "incompatible receipt accounting_semantics"):
                        make("legacy")  # resuming the legacy run never mixes the two meanings
                    fresh = make("fresh")  # other runs' legacy rows never block a fresh run_id
                    self.assertEqual((fresh._call_index, fresh._run_totals["calls"]), (0, 0))
                    fresh.call_orient({"query": "refund within thirty days", "k": 2})
                    fresh._write_stale_abort_receipt(backend_invocations=1, abort_reason="generation_changed",
                                                     adopted_before_abort=True, backend_wall_ms=1.0)
                    resumed = make("fresh")
                    self.assertEqual((resumed._call_index, resumed._run_totals), (2, fresh._run_totals))
                    self.assertEqual(resumed._run_totals["calls"], 2)
                    with self.assertRaisesRegex(ValueError, "incompatible receipt accounting_semantics"):
                        make("legacy")

    def test_snapshot_digest_changes_after_median_ridge_whitening(self) -> None:
        atlas = self._atlas()
        before = mcp_orient.snapshot_content_digest(atlas.snapshot)
        atlas.snapshot.apply_whitening("median_ridge")
        self.assertNotEqual(mcp_orient.snapshot_content_digest(atlas.snapshot), before)

    def test_tier1_backend_is_called_and_receipt_stays_out_of_tool_response(self) -> None:
        atlas = self._atlas()
        reader = _MockNativeReader()
        backend = _MockTier1Backend(atlas, reader)
        with tempfile.TemporaryDirectory() as tmp:
            receipt_path = Path(tmp) / "receipts.jsonl"
            server = OrientServer(atlas, backend=backend, receipt_path=receipt_path, run_id="question-17")

            first = server.call_orient({"query": "refund within thirty days", "k": 2})
            self.assertEqual((backend.calls, reader.calls), (1, 1))
            self.assertEqual(first["structuredContent"]["tier1_memory_status"], "ok")
            self.assertFalse(first["structuredContent"]["partial"])
            self.assertNotIn("source_manifest_id", first["structuredContent"])

            # A requested native call with no admitted/used item is an explicit no-memory result.
            backend.used_items = []
            second = server.call_orient({"query": "where is the migration note", "k": 2})
            self.assertEqual((backend.calls, reader.calls), (2, 1))
            self.assertEqual(second["structuredContent"]["tier1_memory_status"], "no_memory")
            self.assertTrue(second["structuredContent"]["partial"])

            # Raw-source access invalidates the Tier-1 success claim even when the adapter used memory.
            backend.used_items = ["block-7"]
            backend.raw_source_reads = 1
            third = server.call_orient({"query": "verify the source revision", "k": 2})
            self.assertEqual(third["structuredContent"]["tier1_memory_status"], "raw_source_read_violation")
            self.assertTrue(third["structuredContent"]["partial"])

            records = [json.loads(line) for line in receipt_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["call_index"] for r in records], [1, 2, 3])
            self.assertEqual([r["run_id"] for r in records], ["question-17"] * 3)
            self.assertEqual(records[0]["native_memory_success"], True)
            self.assertEqual(records[1]["native_memory_success"], False)
            self.assertEqual(records[1]["memory_status"], "no_memory")
            self.assertEqual(records[2]["native_memory_success"], False)
            self.assertEqual(records[2]["memory_status"], "raw_source_read_violation")
            self.assertEqual(records[2]["run_totals"]["calls"], 3)
            self.assertEqual(records[1]["run_totals"]["unique_used_items"], 1)
            self.assertEqual(records[1]["run_totals"]["no_memory_calls"], 1)
            self.assertEqual(records[2]["run_totals"]["raw_source_reads"], 1)
            self.assertNotIn("refund within thirty days", receipt_path.read_text(encoding="utf-8"))

            # A backend result marked partial cannot retain an `ok` memory status or success receipt.
            backend.raw_source_reads = 0
            backend.force_partial = True
            fourth = server.call_orient({"query": "summarize the policy", "k": 2})
            self.assertEqual(fourth["structuredContent"]["tier1_memory_status"], "partial_memory")
            self.assertTrue(fourth["structuredContent"]["partial"])
            record = json.loads(receipt_path.read_text(encoding="utf-8").splitlines()[-1])
            self.assertFalse(record["native_memory_success"])
            self.assertEqual(record["memory_status"], "partial_memory")

    def test_tier1_mode_requires_a_persistent_receipt(self) -> None:
        atlas = self._atlas()
        backend = _MockTier1Backend(atlas, _MockNativeReader())
        with self.assertRaisesRegex(ValueError, "receipt path and run_id"):
            OrientServer(atlas, backend=backend)

    def test_tier1_run_aggregate_resumes_after_server_restart(self) -> None:
        atlas = self._atlas()
        with tempfile.TemporaryDirectory() as tmp:
            receipt_path = Path(tmp) / "receipts.jsonl"
            first = OrientServer(
                atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),
                receipt_path=receipt_path, run_id="question-restart-1",
            )
            first.call_orient({"query": "refund policy", "k": 2})

            restarted = OrientServer(
                atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),
                receipt_path=receipt_path, run_id="question-restart-1",
            )
            restarted.call_orient({"query": "refund deadline", "k": 2})

            records = [json.loads(line) for line in receipt_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["call_index"] for record in records], [1, 2])
            self.assertEqual(records[-1]["run_totals"]["calls"], 2)
            self.assertEqual(records[-1]["run_totals"]["reader_invocations"], 2)
            self.assertEqual(records[-1]["run_totals"]["unique_used_items"], 1)

    def test_tier1_factory_starts_stdio_server_and_writes_out_of_prompt_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            idx, receipt_path = root / "idx", root / "receipts.jsonl"
            atlas = self._atlas()
            atlas.save(idx)
            proc = subprocess.Popen(
                [sys.executable, "-B", "-P", "-m", "atlas.mcp_orient", "--index", str(idx),
                 "--encoder", "hash", "--backend-factory", "atlas.tests.test_mcp_orient:mock_tier1_backend_factory",
                 "--receipt-log", str(receipt_path), "--run-id", "question-subprocess-1"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                cwd=REPO_ROOT, env={**__import__("os").environ, "PYTHONPATH": str(REPO_ROOT)},
                text=True, encoding="utf-8", bufsize=1,
            )
            self.addCleanup(lambda: (proc.kill(), proc.wait(), proc.stdin.close(), proc.stdout.close(), proc.stderr.close()))
            replies: queue.Queue = queue.Queue()
            threading.Thread(target=lambda: [replies.put(line) for line in proc.stdout], daemon=True).start()
            request = {
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "atlas_orient", "arguments": {"query": "refund within thirty days", "k": 2}},
            }
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
            response = json.loads(replies.get(timeout=10))
            self.assertEqual(response["id"], 1)
            result = response["result"]
            self.assertFalse(result["isError"])
            self.assertEqual(result["structuredContent"]["tier1_memory_status"], "ok")
            self.assertNotIn("source_manifest_id", result["structuredContent"])
            record = json.loads(receipt_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(record["run_id"], "question-subprocess-1")
            self.assertEqual(record["actual_backend"], "mock_prerope")
            self.assertTrue(record["native_memory_success"])
            self.assertEqual(record["raw_source_reads"], 0)

    def test_orient_ms_is_measured_backend_wall_time(self) -> None:
        atlas = self._atlas()

        class FunnelBackend(AtlasBackend):
            route_ms: object = None
            has_route_ms = True

            def orient(self, query, **kwargs):
                res, receipt = super().orient(query, **kwargs)
                outer = self

                class Proxy:  # OrientationResult is frozen: delegate everything but to_dict
                    def __getattr__(self, name):
                        return getattr(res, name)

                    def to_dict(self):
                        d = res.to_dict()
                        d["funnel"] = dict(d.get("funnel") or {})
                        d["funnel"].pop("route_ms", None)
                        if outer.has_route_ms:
                            d["funnel"]["route_ms"] = outer.route_ms
                        return d

                return Proxy(), receipt

        backend = FunnelBackend(atlas)
        server = OrientServer(atlas, backend=backend)
        ticks = iter([100.0, 100.0125])  # measured elapsed = 12.5 ms
        with mock.patch("atlas.mcp_orient.time", SimpleNamespace(perf_counter=lambda: next(ticks))):
            backend.has_route_ms = False
            out = server.call_orient({"query": "refund policy", "k": 2})["structuredContent"]["orient_ms"]
        self.assertIsInstance(out, float)
        self.assertAlmostEqual(out, 12.5, places=6)
        for route in (0.0, 7, 3.5):
            backend.has_route_ms, backend.route_ms = True, route
            ticks = iter([5.0, 5.002])
            with mock.patch("atlas.mcp_orient.time", SimpleNamespace(perf_counter=lambda: next(ticks))):
                sc = server.call_orient({"query": "refund policy", "k": 2})["structuredContent"]
            self.assertIsInstance(sc["orient_ms"], float)
            self.assertAlmostEqual(sc["orient_ms"], 2.0, places=6)
            self.assertEqual(sc["route_ms"], float(route))
            self.assertGreaterEqual(sc["encode_ms"], 0.0)
        for bad in (None, float("nan"), float("inf"), -1.0, True, "5"):
            backend.has_route_ms, backend.route_ms = True, bad
            ticks = iter([5.0, 5.002])
            with mock.patch("atlas.mcp_orient.time", SimpleNamespace(perf_counter=lambda: next(ticks))):
                out = server.call_orient({"query": "refund policy", "k": 2})["structuredContent"]["orient_ms"]
            self.assertIsInstance(out, float, bad)
            self.assertAlmostEqual(out, 2.0, places=6, msg=repr(bad))

    def test_builtin_tier0_does_not_enter_native_backend(self) -> None:
        atlas = self._atlas()

        class AtlasSpy:
            def __init__(self, inner: Atlas) -> None:
                self.inner = inner
                self.snapshot = inner.snapshot
                self.reader_calls = 0
                self.orient_kwargs: list[dict] = []

            def orient(self, query: str, **kwargs):
                self.orient_kwargs.append(kwargs)
                if kwargs.get("deep"):
                    self.reader_calls += 1
                return self.inner.orient(query, **kwargs)

        spy = AtlasSpy(atlas)
        response = OrientServer(spy).call_orient({"query": "refund policy", "k": 2})
        self.assertEqual(spy.reader_calls, 0)
        self.assertNotIn("deep", spy.orient_kwargs[0])
        self.assertEqual(response["structuredContent"]["tier1_memory_status"], "not_configured")

    def test_tail_sources_are_opt_in_and_leave_top_k_bit_exact(self) -> None:
        atlas = self._atlas()
        args = {"query": "refund policy thirty days", "k": 1}
        plain = OrientServer(atlas, evidence_set=True).call_orient(args)["structuredContent"]
        tailed = OrientServer(atlas, evidence_set=True, tail_sources=2).call_orient(args)["structuredContent"]

        self.assertNotIn("additional_sources", plain)
        self.assertEqual(tailed["pointers"], plain["pointers"])
        self.assertEqual(tailed["pointer_roles"], plain["pointer_roles"])
        self.assertEqual(tailed["pointer_scores"], plain["pointer_scores"])
        self.assertTrue(tailed["additional_sources"])
        self.assertLessEqual(len(tailed["additional_sources"]), 2)
        self.assertTrue({p["source_id"] for p in tailed["pointers"]}.isdisjoint(tailed["additional_sources"]))

    def test_legacy_backend_without_encode_ms_reports_zero(self) -> None:
        atlas = self._atlas()

        class LegacyBackend(AtlasBackend):
            def orient(self, query, **kwargs):
                res, receipt = super().orient(query, **kwargs)

                class Proxy:
                    def __getattr__(self, name):
                        if name == "encode_ms":
                            raise AttributeError(name)
                        return getattr(res, name)

                    def to_dict(self):
                        return res.to_dict()

                return Proxy(), receipt

        sc = OrientServer(atlas, backend=LegacyBackend(atlas)).call_orient(
            {"query": "refund policy", "k": 2}
        )["structuredContent"]
        self.assertEqual(sc["encode_ms"], 0.0)
        self.assertGreaterEqual(sc["orient_ms"], 0.0)

    def test_tail_sources_cli_rejects_negative_values(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            mcp_orient.main(["--index", "unused", "--tail-sources", "-1"])

    def _orient_files(self, files: dict[str, bytes], query: str, k: int, **kw):
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(files.items()), withdraw_sources=[], rotate_epoch=True)
        # corpus exists only in memory: orient must work from the snapshot alone (no raw reads)
        return atlas, atlas.orient(query, k=k, max_per_source=2, **kw)

    def test_hybrid_bm25_folder_diversity_keeps_both_branches(self) -> None:
        files = {f"main/doc{i}.txt": f"zephyrlink gateway datacenter report number {i}\n".encode() for i in range(8)}
        files["other/target.txt"] = b"quasarbridge handshake protocol notes\n"
        atlas, res = self._orient_files(files, "zephyrlink gateway quasarbridge handshake", 3,
                                        hybrid_bm25=True, folder_diversity=True)
        srcs = {p.source_id for p in res.pointers}
        self.assertIn("other/target.txt", srcs)
        self.assertTrue(any(s.startswith("main/") for s in srcs))
        self.assertEqual((res.epoch_id, res.data_version), (atlas.snapshot.epoch_id, atlas.snapshot.data_version))
        self.assertIs(atlas._bm25_cache[1], atlas._bm25_for(atlas._publication.read(lambda p: p.payload).value))

    def test_folder_diversity_never_starves_single_or_dominant_folder(self) -> None:
        one = {f"main/doc{i}.txt": f"refund policy item {i}\n".encode() for i in range(10)}
        dom = {**one, "other/weak.txt": b"unrelated lunar weather\n"}
        for files in (one, dom):
            _, res = self._orient_files(files, "refund policy item", 6, hybrid_bm25=True, folder_diversity=True)
            self.assertEqual(len(res.pointers), 6)
            self.assertGreaterEqual(sum(p.source_id.startswith("main/") for p in res.pointers), 5)


    def test_stdio_session_with_raw_corpus_deleted(self) -> None:
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)  # runs after the server-kill cleanup (LIFO)
        corpus, idx = Path(tmp) / "corpus", Path(tmp) / "idx"
        for sid, data in FILES.items():
            (corpus / sid).parent.mkdir(parents=True, exist_ok=True)
            (corpus / sid).write_bytes(data)
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(FILES.items()), withdraw_sources=[], rotate_epoch=True)
        atlas.save(idx)
        shutil.rmtree(corpus)  # the server must never need raw bytes
        self.assertFalse(corpus.exists())

        proc = subprocess.Popen(
            [sys.executable, "-B", "-P", "-m", "atlas.mcp_orient", "--index", str(idx), "--encoder", "hash"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            cwd=REPO_ROOT, env={**__import__("os").environ, "PYTHONPATH": str(REPO_ROOT)},
            text=True, encoding="utf-8", bufsize=1,
        )
        self.addCleanup(lambda: (proc.kill(), proc.wait(), proc.stdin.close(), proc.stdout.close(), proc.stderr.close()))
        nid = [0]
        replies: queue.Queue = queue.Queue()
        threading.Thread(target=lambda: [replies.put(ln) for ln in proc.stdout], daemon=True).start()

        def send(method: str, params: dict | None = None, *, notify: bool = False) -> dict | None:
            msg: dict = {"jsonrpc": "2.0", "method": method}
            if params is not None:
                msg["params"] = params
            if not notify:
                nid[0] += 1
                msg["id"] = nid[0]
            return raw_send(json.dumps(msg) + "\n", msg.get("id"), expect_reply=not notify)

        def raw_send(line: str, expect_id: object, expect_reply: bool = True) -> dict | None:
            proc.stdin.write(line)
            proc.stdin.flush()
            if expect_id is None and not expect_reply:
                return None
            reply = json.loads(replies.get(timeout=10))  # bounded: a hung child fails, never hangs
            if expect_id is not None:
                self.assertEqual(reply["id"], expect_id)
            return reply

        init = send("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                   "clientInfo": {"name": "t", "version": "0"}})
        self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(init["result"]["capabilities"], {"tools": {"listChanged": False}})
        send("notifications/initialized", notify=True)  # must produce no reply
        self.assertEqual(send("ping")["result"], {})

        tools = send("tools/list")["result"]["tools"]
        self.assertEqual([t["name"] for t in tools], ["atlas_orient"])
        self.assertEqual(tools[0]["inputSchema"]["required"], ["query"])

        self.assertEqual(send("tools/call", {"name": "atlas_open", "arguments": {"source_id": "a"}})["error"]["code"],
                         -32601)
        for bad in ({"query": ""}, {"query": "   "}, {"query": "x", "k": 999}, {"query": "x", "k": True}, {}):
            self.assertEqual(send("tools/call", {"name": "atlas_orient", "arguments": bad})["error"]["code"],
                             -32602, bad)

        snap = atlas.snapshot
        by_src = {sid: data for sid, data in FILES.items()}
        for query in ("refund policy thirty days", "zephyrlink gateway datacenter migration"):
            res = send("tools/call", {"name": "atlas_orient", "arguments": {"query": query, "k": 4}})["result"]
            self.assertFalse(res["isError"])
            sc = res["structuredContent"]
            self.assertEqual(sc["epoch_id"], snap.epoch_id)
            self.assertEqual(sc["data_version"], snap.data_version)
            self.assertEqual(sc["n_active_units"], snap._n_active)
            self.assertIsInstance(sc["orient_ms"], float)
            self.assertTrue(math.isfinite(sc["orient_ms"]) and sc["orient_ms"] >= 0.0)
            self.assertEqual(sc["folder_counts"], {"alpha": 2, "beta": 1})
            self.assertTrue(sc["pointers"])
            self.assertEqual(res["content"][0]["type"], "text")
            for p in sc["pointers"]:
                raw = by_src[p["source_id"]][p["byte_start"]:p["byte_end"]]  # captured pre-deletion bytes
                self.assertEqual(hashlib.sha256(raw).hexdigest(), p["sha256"])
                self.assertEqual((p["epoch_id"], p["data_version"]), (snap.epoch_id, snap.data_version))
                self.assertGreaterEqual(p["line_start"], 1)
        for bad_line in ('{"jsonrpc":"2.0","id":1.5,"method":"ping"}', '{"jsonrpc":"2.0","id":NaN,"method":"ping"}',
                         '{"jsonrpc":"1.0","id":7,"method":"ping"}', '{"jsonrpc":"2.0","id":true,"method":"ping"}'):
            r = raw_send(bad_line + "\n", None)
            self.assertEqual((r["error"]["code"], r["id"]), (-32600, None), bad_line)
        # lone surrogate in a query must not crash the server's UTF-8 output
        r = send("tools/call", {"name": "atlas_orient", "arguments": {"query": "refund \ud800 policy", "k": 2}})
        self.assertIn("result", r)
        self.assertEqual(send("ping")["result"], {})  # still alive after every error path
        self.assertIsNone(proc.poll())


def _tok_sets(state) -> dict[int, set[int]]:
    return {int(u): {int(t) for t in state.tok_tid[int(state.tok_off[u]): int(state.tok_off[u + 1])]}
            for u in state.active_ids}


class EvidenceSetTests(unittest.TestCase):
    """Deleted-corpus CPU tests: everything below runs from the in-memory snapshot only."""

    def _atlas(self, files: dict[str, bytes]) -> Atlas:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(files.items()), withdraw_sources=[], rotate_epoch=True)
        return atlas

    def test_vectorized_bm25_matches_reference_and_excludes_tombstones(self) -> None:
        from atlas.chunk import tokenize_generic
        from atlas.engine import _BinaryBM25

        files = {f"d/doc{i}.txt": f"alpha{i % 3} shared beta{i} gamma{i % 2} common words here\n".encode()
                 for i in range(9)}
        atlas = self._atlas(files)
        atlas.maintain(add_or_edit_sources=[], withdraw_sources=["d/doc1.txt", "d/doc4.txt"])
        state = atlas.head().payload
        gone = {u for sid in ("d/doc1.txt", "d/doc4.txt") for u in range(9) if u not in set(state.active_ids.tolist())}
        bm = _BinaryBM25(state)
        self.assertEqual(bm.n, len(state.active_ids))
        self.assertEqual(len(state.active_ids), 7)
        toks, vocab = _tok_sets(state), {t: i for i, t in enumerate(state.vocab[: state.vocab_len])}
        uids = state.active_ids.tolist()
        dl = {u: len(toks[u]) for u in uids}
        avgdl = sum(dl.values()) / len(uids)
        for query in ("alpha1 shared beta3", "common words gamma0", "beta2 beta5 zzzunknown"):
            qt = {vocab[t] for t in tokenize_generic(query) if t in vocab}
            scores = {}
            for u in uids:
                sc = 0.0
                for t in qt:
                    if t in toks[u]:
                        df = sum(t in toks[v] for v in uids)
                        sc += math.log(1.0 + (len(uids) - df + 0.5) / (df + 0.5)) * 2.2 / (
                            1.0 + 1.2 * (0.25 + 0.75 * dl[u] / avgdl))
                if sc > 0.0:
                    scores[u] = sc
            ref = [u for u, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
            got = bm.top(query, 50)
            self.assertEqual(got, ref, query)
            self.assertTrue(set(got) <= set(uids))
        self.assertTrue(gone.isdisjoint(bm.top("shared common words", 50)))

    def test_bm25_cache_builds_once_under_concurrency(self) -> None:
        from atlas import engine

        atlas = self._atlas(FILES)
        state = atlas.head().payload
        builds = []
        real = engine._BinaryBM25

        def counting(st):
            builds.append(1)
            time_mod = __import__("time")
            time_mod.sleep(0.05)
            return real(st)

        with mock.patch.object(engine, "_BinaryBM25", counting):
            out: list = []
            threads = [threading.Thread(target=lambda: out.append(atlas._bm25_for(state))) for _ in range(6)]
            [t.start() for t in threads]
            [t.join() for t in threads]
        self.assertEqual(len(builds), 1)
        self.assertTrue(all(o is out[0] for o in out))

    def test_exact_sha_collapse_and_soft_near_duplicate_penalty(self) -> None:
        same = b"Refund policy: customers may request a refund within thirty days of purchase.\n"
        files = {f"copy{i}/policy.txt": same for i in range(5)}
        files["rev/policy.txt"] = b"Refund policy: customers may request a refund within forty five days of purchase.\n"
        files["other/notes.txt"] = b"Quarterly notes: the zephyrlink gateway was migrated to the new datacenter.\n"
        atlas = self._atlas(files)
        res = atlas.orient("refund policy thirty days", k=4, evidence_set=True)
        shas = [p.sha256 for p in res.pointers]
        self.assertEqual(len(shas), len(set(shas)))
        same_sha = hashlib.sha256(same).hexdigest()
        self.assertEqual(shas.count(same_sha), 1)
        self.assertEqual(res.pointer_dup_counts[shas.index(same_sha)], 4)
        self.assertIn("rev/policy.txt", {p.source_id for p in res.pointers})  # soft penalty, never dropped
        d = res.to_dict()
        self.assertEqual(len(d["pointer_terms"]), len(res.pointers))
        self.assertNotIn("pointer_terms", atlas.orient("refund policy", k=4).to_dict())  # backward compatible

    def test_subqueries_cover_facets_under_small_k_with_snapshot_only_terms(self) -> None:
        files = {f"main/refund{i}.txt": f"refund policy section {i} refund policy clause\n".encode() for i in range(8)}
        files["ops/gateway.txt"] = b"zephyrlink gateway migration\n"
        files["ops/rollback.txt"] = b"zephyrlink rollback window\n"  # df >= 2: eligible as a pointer term
        files["dev/handshake.txt"] = b"quasarbridge handshake protocol\n"
        files["dev/retry.txt"] = b"quasarbridge retry budget\n"
        atlas = self._atlas(files)  # no corpus on disk at all
        res = atlas.orient("refund policy", k=3, subqueries=["zephyrlink gateway migration",
                                                              "quasarbridge handshake protocol"])
        srcs = [p.source_id for p in res.pointers]
        self.assertEqual(len(srcs), 3)
        self.assertIn("ops/gateway.txt", srcs)
        self.assertIn("dev/handshake.txt", srcs)
        terms = dict(zip(srcs, res.pointer_terms))
        self.assertIn("zephyrlink", terms["ops/gateway.txt"])
        self.assertIn("quasarbridge", terms["dev/handshake.txt"])
        self.assertNotIn("migration", terms["ops/gateway.txt"])  # df == 1 literal never surfaces
        self.assertTrue(all(0 < len(t) <= 6 and len(set(t)) == len(t) for t in res.pointer_terms))
        # residual lane (no subqueries) must run and stay deterministic on one pin
        a = atlas.orient("refund policy zephyrlink", k=3, evidence_set=True)
        b = atlas.orient("refund policy zephyrlink", k=3, evidence_set=True)
        self.assertEqual([p.unit_id for p in a.pointers], [p.unit_id for p in b.pointers])

    def test_mcp_subqueries_schema_telemetry_and_text(self) -> None:
        files = {"main/refund.txt": b"refund policy thirty days\n", "ops/gateway.txt": b"zephyrlink gateway migration\n",
                 "ops/runbook.txt": b"zephyrlink gateway refund policy runbook\n"}
        atlas = self._atlas(files)
        server = OrientServer(atlas, evidence_set=True)
        props = mcp_orient.SCHEMA["properties"]["subqueries"]
        # Commit 2: the schema advertises exactly what the handler accepts: `subqueries: []` means
        # "no extra facets" (minItems 0, was -32602) and `k: null` is the server default.
        self.assertEqual((props["minItems"], props["maxItems"], props["items"]["maxLength"]), (0, 6, 400))
        self.assertEqual(mcp_orient.SCHEMA["properties"]["k"]["type"], ["integer", "null"])
        for bad in ("x", [""], [1], ["x"] * 7, ["y" * 401]):
            with self.assertRaises(mcp_orient.RpcError) as cm:
                server.call_orient({"query": "refund", "subqueries": bad})
            self.assertEqual(cm.exception.code, -32602)
        self.assertFalse(server.call_orient({"query": "refund", "subqueries": []})["isError"])
        out = server.call_orient({"query": "refund policy", "k": 2, "subqueries": ["zephyrlink gateway"]})
        sc = out["structuredContent"]
        self.assertTrue(sc["subqueries_applied"])
        self.assertGreaterEqual(sc["backend_wall_ms"], 0.0)
        self.assertIn("orient_ms", sc)
        self.assertTrue(sc["route_ms"] is None or sc["route_ms"] >= 0.0)
        self.assertIn("terms=[", out["content"][0]["text"])
        # Tier-1 4-kwarg contract: subqueries are accepted but never forwarded
        t1 = _MockTier1Backend(atlas, _MockNativeReader())
        with tempfile.TemporaryDirectory() as tmp:
            s1 = OrientServer(atlas, backend=t1, receipt_path=Path(tmp) / "r.jsonl", run_id="q")
            r = s1.call_orient({"query": "refund", "subqueries": ["gateway"]})["structuredContent"]
            self.assertFalse(r["subqueries_applied"])
            rec = json.loads((Path(tmp) / "r.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("backend_wall_ms", rec)
            self.assertIn("route_ms", rec)

    def test_signature_terms_never_leak_rare_or_secret_literals(self) -> None:
        from atlas.engine import _BinaryBM25

        files = {  # every secret-shaped literal has df >= 2, so only the shape/credential guard can stop it
            "cfg/prod.txt": b"deploy gateway sk_live_qzvwxkjhgfdsamnb qzvwxkjhgfdsamnbtr qawesirutyopldfghjcvbnzm rotate credentials\n",
            "cfg/stage.txt": b"deploy gateway credentials rotate apikey123 deadbeefcafebabe sk_live_qzvwxkjhgfdsamnb qawesirutyopldfghjcvbnzm\n",
            "cfg/dev.txt": b"deploy gateway rotate apikey123 deadbeefcafebabe qzvwxkjhgfdsamnbtr nightly\n",
        }
        atlas = self._atlas(files)
        state = atlas.head().payload
        bm = _BinaryBM25(state)
        res = atlas.orient("deploy gateway credentials rotate", k=3, evidence_set=True, hybrid_bm25=True)
        self.assertTrue(any(res.pointer_terms))
        for p, terms in zip(res.pointers, res.pointer_terms):
            self.assertTrue(set(terms) <= set(state.sparse_signatures[p.unit_id]), terms)
            for t in terms:
                self.assertGreaterEqual(int(bm.df[bm.lookup[t]]), 2, t)
        flat = {t for terms in res.pointer_terms for t in terms}
        self.assertTrue(flat.isdisjoint({"sk_live_qzvwxkjhgfdsamnb", "qzvwxkjhgfdsamnbtr", "apikey123",
                                         "deadbeefcafebabe", "nightly"}))
        self.assertIn("credentials", flat)  # ordinary df >= 2 words still surface
        # a withdrawal drops a persisted signature term to live df == 1: it must stop surfacing
        two = self._atlas({"cfg/a.txt": b"deploy gateway frobnicator\n", "cfg/b.txt": b"deploy gateway frobnicator rotate\n",
                           "cfg/c.txt": b"deploy gateway rotate\n"})
        two.maintain(add_or_edit_sources=[], withdraw_sources=["cfg/b.txt"])
        st2 = two.head().payload
        res2 = two.orient("deploy gateway frobnicator", k=2, evidence_set=True, hybrid_bm25=True)
        a_uid = next(int(u) for u in st2.active_ids if st2.pointers[int(u)].source_id == "cfg/a.txt")
        self.assertIn("frobnicator", st2.sparse_signatures[a_uid])
        self.assertNotIn("frobnicator", {t for terms in res2.pointer_terms for t in terms})

    def test_identical_copies_never_crowd_out_distinct_bm25_hits(self) -> None:
        filler = "lunar telemetry calibration offsets harbor crane maintenance schedule violin quartz meadow copper"
        files = {f"copy{i:03d}/notes.txt": b"zephyrlink quasarbridge rollout notes\n" for i in range(140)}
        files["ops/a.txt"] = f"zephyrlink quasarbridge {filler} glacier alpha\n".encode()
        files["ops/b.txt"] = f"zephyrlink quasarbridge {filler} glacier beta\n".encode()
        atlas = self._atlas(files)
        state = atlas.head().payload
        bm = atlas._bm25_for(state)
        src = lambda uids: [state.pointers[u].source_id for u in uids]  # noqa: E731
        self.assertTrue(all(s.startswith("copy") for s in src(bm.top("zephyrlink quasarbridge", 3))))  # crowded
        self.assertEqual(src(bm.top("zephyrlink quasarbridge", 3, distinct=True))[1:], ["ops/a.txt", "ops/b.txt"])
        # 140 identical copies outrank the distinct hits in the dense seed window, the diffusion frontier and
        # BM25: every lane must collapse sha256 groups BEFORE truncating, with or without BM25 / graph steps
        for kw in ({"hybrid_bm25": True, "steps": 0}, {"hybrid_bm25": False}, {"hybrid_bm25": False, "steps": 0}):
            res = atlas.orient("zephyrlink quasarbridge", k=3, evidence_set=True, max_per_source=2, **kw)
            srcs = [p.source_id for p in res.pointers]
            self.assertIn("ops/a.txt", srcs, kw)
            self.assertIn("ops/b.txt", srcs, kw)
            self.assertEqual(sum(s.startswith("copy") for s in srcs), 1)
            self.assertEqual(res.pointer_dup_counts[next(i for i, s in enumerate(srcs) if s.startswith("copy"))], 139)

    def test_graph_diffusion_filters_secret_frontier_before_candidate_scoring(self) -> None:
        atlas = self._atlas({
            "safe/seed.md": b"GraphSeed9 shared anchor bridge evidence.\n",
            "private_sk-live/neighbor.md": b"GraphSeed9 shared credential neighbor evidence.\n",
            "safe/other.md": b"Independent quarterly deployment note.\n",
        })
        state = atlas.head().payload
        uid_by_source = {p.source_id: int(u) for u in state.active_ids for p in (state.pointers[int(u)],)}
        seed_uid = uid_by_source["safe/seed.md"]
        secret_uid = uid_by_source["private_sk-live/neighbor.md"]
        self.assertIn(secret_uid, state.rows[seed_uid])  # the secret neighbor reaches the diffusion frontier

        res = atlas.orient("GraphSeed9 shared anchor", k=3, evidence_set=False, steps=2)

        sources = {p.source_id for p in res.pointers}
        self.assertIn("safe/seed.md", sources)
        self.assertNotIn("private_sk-live/neighbor.md", sources)

    def test_evidence_rrf_masks_secret_exact_copies_before_distinct_sha(self) -> None:
        shared = b"SharedExact9 common evidence.\n"
        atlas = self._atlas({
            "private_sk-live/shared.md": shared,
            "safe/shared.md": shared,
            "zother/other.md": b"SharedExact9 common evidence with unrelated extra tokens.\n",
        })

        res = atlas.orient(
            "SharedExact9 common evidence", k=1, evidence_set=True,
            hybrid_bm25=True, fusion_mode="rrf", steps=0,
        )

        self.assertEqual([p.source_id for p in res.pointers], ["safe/shared.md"])

    def test_evidence_rrf_residual_masks_secret_exact_copies_before_distinct_sha(self) -> None:
        import inspect
        import numpy as np

        shared = b"SharedExact9 residual evidence.\n"
        atlas = self._atlas({
            "primary.md": b"PrimaryFacet9 direct evidence.\n",
            "private_sk-live/shared.md": shared,
            "safe/shared.md": shared,
        })
        state = atlas.head().payload
        z = np.zeros_like(state.z_matrix)
        for src, xy in {
            "primary.md": (1.0, 0.5),
            "private_sk-live/shared.md": (0.5, -1.0),
            "safe/shared.md": (0.5, -1.0),
        }.items():
            uid = next(int(u) for u in state.active_ids if state.pointers[int(u)].source_id == src)
            z[int(state.id_to_pos[uid]), :2] = xy
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        z.setflags(write=False)
        state = replace(state, z_matrix=z)
        vecs = np.zeros((1, state.center.size), dtype=np.float32)
        vecs[0, 0] = 1.0
        vecs += state.center  # centered query is e0; the exact copies are residual-only candidates

        params = inspect.signature(Atlas.orient).parameters
        kw = {n: params[n].default for n in ("n_seeds", "steps", "alpha", "frontier_cap", "edge_budget",
                                             "transport_quota", "empty_seed_floor", "drop_warn_threshold")}
        kw["steps"] = 0
        real_orient = atlas._orient_once

        def primary_only(*args, **kwargs):
            base = real_orient(*args, **kwargs)
            keep = [i for i, p in enumerate(base.pointers) if p.source_id == "primary.md"]
            return replace(
                base,
                pointers=tuple(base.pointers[i] for i in keep),
                pointer_roles=tuple(base.pointer_roles[i] for i in keep),
                pointer_scores=tuple(base.pointer_scores[i] for i in keep),
                candidate_tail=(),
            )

        with mock.patch.object(atlas, "_orient_once", side_effect=primary_only):
            res = atlas._evidence_once(
                "controlled residual", [], vecs, state, k=2, hybrid_bm25=False,
                folder_diversity=False, max_per_source=None, residual=True, orient_kw=kw,
                fusion_mode="rrf",
            )

        self.assertEqual(sorted(p.source_id for p in res.pointers), ["primary.md", "safe/shared.md"])

    def test_empty_seed_floor_abstention_blocks_residual_lane(self) -> None:
        words = "lunar harbor crane river forest violin quartz meadow copper falcon glacier orchid canyon pixel".split()
        atlas = self._atlas({f"c/f{i}.txt": (" ".join(words[(i + j) % len(words)] for j in range(6))
                                             + f" note{i}\n").encode() for i in range(20)})
        # 0.25: the residual floor gate alone would admit a pointer, so only the abstention gate blocks it
        for query, floor in (("gamma ray burst", 0.25), ("refund policy thirty days", 0.99)):
            self.assertEqual(atlas.orient(query, k=3, empty_seed_floor=floor).pointers, ())  # primary abstains
            res = atlas.orient(query, k=3, evidence_set=True, empty_seed_floor=floor)
            self.assertEqual(res.pointers, (), query)
            self.assertEqual(res.sufficiency_score, 0.0)
            self.assertTrue(res.orientation_text.startswith("INSUFFICIENT_SIGNAL"))

    def test_folder_reservation_applies_near_duplicate_penalty(self) -> None:
        import inspect
        import numpy as np

        text = "refund policy thirty days purchase receipt window customers store"
        words = "lunar harbor crane river forest violin quartz meadow copper falcon glacier orchid canyon pixel".split()
        files = {"b/dup.txt": f"{text} desk\n".encode(), "a/twin.txt": f"{text}\n".encode(),
                 "a/other.txt": b"refund policy thirty days exceptions damaged goods\n"}
        for i in range(20):  # background so epoch centering keeps the twins near-identical
            files[f"c/f{i}.txt"] = (" ".join(words[(i + j) % len(words)] for j in range(6)) + f" note{i}\n").encode()
        atlas = self._atlas(files)
        state = atlas.head().payload
        uid = {state.pointers[int(u)].source_id: int(u) for u in state.active_ids}
        self.assertGreaterEqual(float(state.z_for(uid["a/twin.txt"]) @ state.z_for(uid["b/dup.txt"])), 0.93)
        params = inspect.signature(Atlas.orient).parameters
        kw = {n: params[n].default for n in ("n_seeds", "steps", "alpha", "frontier_cap", "edge_budget",
                                             "transport_quota", "empty_seed_floor", "drop_warn_threshold")}
        vecs = np.asarray(atlas.encoder.encode_queries([text]), dtype=np.float32)
        base = [p.source_id for p in atlas.orient(text, k=40).pointers]
        self.assertLess(base.index("a/twin.txt"), base.index("a/other.txt"))  # unpenalized scan takes the twin
        res = atlas._evidence_once(text, [], vecs, state, k=2, hybrid_bm25=False, folder_diversity=True,
                                   max_per_source=None, residual=False, orient_kw=kw)
        # facet slot takes b/dup; the folder-a slot is re-scored with the x0.72 near-duplicate penalty
        self.assertEqual([p.source_id for p in res.pointers], ["b/dup.txt", "a/other.txt"])

    _RESIDUAL_FILES = {
        **{f"main/refund{i}.txt": f"refund policy section {i} refund policy clause\n".encode() for i in range(8)},
        "ops/gateway.txt": b"zephyrlink gateway migration\n",
        "ops/rollback.txt": b"zephyrlink rollback window\n",
        "dev/handshake.txt": b"quasarbridge handshake protocol\n",
        "dev/retry.txt": b"quasarbridge retry budget\n",
    }

    def _residual_run(self, atlas: Atlas, query: str, subs: list[str], k: int, residual: bool):
        import inspect
        import numpy as np

        params = inspect.signature(Atlas.orient).parameters
        kw = {n: params[n].default for n in ("n_seeds", "steps", "alpha", "frontier_cap", "edge_budget",
                                             "transport_quota", "empty_seed_floor", "drop_warn_threshold")}
        vecs = np.asarray(atlas.encoder.encode_queries([query, *subs]), dtype=np.float32)
        return atlas._evidence_once(query, subs, vecs, atlas.head().payload, k=k, hybrid_bm25=False,
                                    folder_diversity=False, max_per_source=None, residual=residual, orient_kw=kw,
                                    q_anchor=vecs[0])

    def test_residual_runs_with_subqueries_but_never_takes_a_requested_facet_slot(self) -> None:
        atlas = self._atlas(self._RESIDUAL_FILES)
        query = "refund policy zephyrlink"
        # (1) primary + 1 subquery, k=3: the facets win "zephyrlink" + "quasarbridge"; only the residual (anchored
        # on the whole query, orthogonal to its top unit) recovers the secondary "refund policy" fact.
        subs = ["quasarbridge handshake protocol"]
        on = atlas.orient(query, k=3, subqueries=subs)  # public path: residual always on
        off = self._residual_run(atlas, query, subs, 3, residual=False)
        self.assertTrue(any(p.source_id.startswith("main/refund") for p in on.pointers))
        self.assertFalse(any(p.source_id.startswith("main/refund") for p in off.pointers))
        self.assertEqual({"ops/gateway.txt", "dev/handshake.txt"} - {p.source_id for p in on.pointers}, set())
        self.assertIn("facets=2", on.orientation_text)  # the residual lane is never counted as a facet
        self.assertNotIn("UNCOVERED_FACET", on.warnings)
        # (2) primary + 2 subqueries, k=3 == requested facets: every reserved slot stays with its facet
        subs = ["quasarbridge handshake protocol", "quasarbridge retry budget"]
        full = atlas.orient(query, k=3, subqueries=subs)
        winners = [p.source_id for p in self._residual_run(atlas, query, subs, 3, residual=False).pointers]
        self.assertEqual(sorted(p.source_id for p in full.pointers), sorted(winners))
        self.assertEqual(sorted(winners), ["dev/handshake.txt", "dev/retry.txt", "ops/gateway.txt"])
        self.assertIn("facets=3", full.orientation_text)
        self.assertNotIn("UNCOVERED_FACET", full.warnings)
        # ...yet the residual lane is live: with one spare slot (k=4) it takes it with the refund fact that plain
        # fill would not choose
        spare = {p.source_id for p in atlas.orient(query, k=4, subqueries=subs).pointers} - set(winners)
        fill = {p.source_id for p in self._residual_run(atlas, query, subs, 4, residual=False).pointers} - set(winners)
        self.assertEqual(len(spare), 1)
        self.assertTrue(next(iter(spare)).startswith("main/refund"))
        self.assertNotEqual(spare, fill)

    def test_residual_anchors_on_whole_query_for_auto_split_facets(self) -> None:
        import numpy as np

        atlas = self._atlas(self._RESIDUAL_FILES)
        query = "refund policy zephyrlink; quasarbridge handshake protocol"
        clauses = ["refund policy zephyrlink", "quasarbridge handshake protocol"]
        seen: list[dict] = []
        encodes: list[list[str]] = []
        real_once, real_enc = atlas._evidence_once, atlas.encoder.encode_queries

        def spy(q, subs, vecs, state, **kw):
            seen.append({"vecs": np.array(vecs), **kw})
            return real_once(q, subs, vecs, state, **kw)

        def enc(texts):
            encodes.append(list(texts))
            return real_enc(texts)

        with mock.patch.object(atlas, "_evidence_once", side_effect=spy), \
                mock.patch.object(atlas.encoder, "encode_queries", side_effect=enc):
            res = atlas.orient(query, k=3, evidence_set=True)
        self.assertEqual(encodes, [[query, *clauses]])  # ONE batched encode: whole query + clauses
        (call,) = seen
        self.assertEqual(call["facets"], clauses)
        self.assertTrue(call["residual"])
        whole, first = (np.asarray(real_enc([t])[0], dtype=np.float32) for t in (query, clauses[0]))
        np.testing.assert_allclose(call["q_anchor"], whole, rtol=1e-5, atol=1e-6)
        self.assertFalse(np.allclose(call["q_anchor"], first))  # never only the first clause
        np.testing.assert_allclose(call["vecs"], np.asarray(real_enc(clauses), dtype=np.float32), rtol=1e-5, atol=1e-6)
        self.assertIn("facets=2", res.orientation_text)

    def test_evidence_sig_2hop_admits_units_no_facet_lane_scored(self) -> None:
        import numpy as np
        from atlas import engine

        words = "lunar harbor crane river forest violin quartz meadow copper falcon glacier orchid canyon pixel".split()
        files = {f"{'abcd'[i % 4]}/doc{i:03d}.txt": f"payment gateway {words[i % 14]} {words[i * 5 % 14]} item{i}\n"
                 .encode() for i in range(160)}
        files.update({f"far/x{i:02d}.txt": (" ".join(words[(i + j) % 14] for j in range(6)) + f" note{i}\n").encode()
                      for i in range(40)})
        files["far/twin1.txt"] = files["far/twin2.txt"] = b"orchid canyon pixel quartz meadow\n"
        atlas = self._atlas(files)
        state = atlas.head().payload
        query = "payment gateway charges"
        dense = state.z_matrix @ state.center_vector(atlas.encoder.encode_queries([query])[0])
        far = [int(state.active_ids[p]) for p in np.argsort(dense)[:4]]  # outside every facet / residual lane
        twins = [int(u) for sid in ("far/twin1.txt", "far/twin2.txt") for u in atlas.snapshot.source_to_units[sid]]
        real = atlas._orient_once

        def forced_hop2(text, *a, **kw):  # the hop-2 lookup (query\nclue) returns lane-unscored units
            out = real(text, *a, **kw)
            if "\n" not in text:
                return out
            ps = tuple(state.pointers[u] for u in [*twins, *far])
            return replace(out, pointers=ps, pointer_roles=("direct",) * len(ps), pointer_scores=(1.0,) * len(ps))

        stacked = []
        real_vstack = engine.np.vstack
        for kw in ({}, {"hybrid_bm25": True, "folder_diversity": True, "max_per_source": 2}):
            with mock.patch.object(atlas, "_orient_once", side_effect=forced_hop2), \
                    mock.patch.object(engine.np, "vstack", side_effect=lambda *a, **k: stacked.append(1)
                                      or real_vstack(*a, **k)):
                res = atlas.orient(query, k=6, evidence_set=True, sig_2hop=True, empty_seed_floor=0.0, **kw)
            self.assertTrue(stacked, kw)  # the new-unit admission branch really ran
            n = len(res.pointers)
            self.assertEqual(n, 6)
            for field in ("pointer_roles", "pointer_scores", "pointer_terms", "pointer_dup_counts", "sibling_sources"):
                self.assertEqual(len(getattr(res, field)), n, field)
            hop2 = [p.source_id for p, r in zip(res.pointers, res.pointer_roles) if r == "hop2"]
            self.assertEqual(res.funnel.hop2_added, len(hop2))
            self.assertEqual(hop2[0], "far/twin2.txt")  # exact-sha collapse onto the greatest source_id
            self.assertNotIn("far/twin1.txt", [p.source_id for p in res.pointers])
            self.assertEqual(res.pointer_dup_counts[[p.source_id for p in res.pointers].index("far/twin2.txt")], 1)
            self.assertIn("far/twin1.txt", res.sibling_sources[[p.source_id for p in res.pointers].index("far/twin2.txt")])
            stacked.clear()

    def test_sig_2hop_omits_subqueries_from_schema_and_never_errors(self) -> None:
        atlas = self._atlas(FILES)
        listed = lambda srv: srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})[  # noqa: E731
            "result"]["tools"][0]["inputSchema"]["properties"]
        self.assertIn("subqueries", listed(OrientServer(atlas)))
        sig = OrientServer(atlas, sig_2hop=True)
        self.assertFalse(sig.backend.supports_subqueries)
        self.assertNotIn("subqueries", listed(sig))
        self.assertIn("subqueries", mcp_orient.SCHEMA["properties"])  # module schema never mutated
        reply = sig.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "atlas_orient", "arguments": {"query": "refund policy", "k": 2, "subqueries": ["zephyrlink"]}}})
        self.assertFalse(reply["result"]["isError"])
        self.assertFalse(reply["result"]["structuredContent"]["subqueries_applied"])

    def test_evidence_set_with_sig_2hop_keeps_subqueries_and_forwards_both(self) -> None:
        atlas = self._atlas(self._RESIDUAL_FILES)
        server = OrientServer(atlas, evidence_set=True, sig_2hop=True)
        self.assertTrue(server.backend.supports_subqueries)
        tools = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
        self.assertIn("subqueries", tools[0]["inputSchema"]["properties"])
        calls: list[dict] = []
        real = atlas.orient

        def spy(query, **kw):
            calls.append(kw)
            return real(query, **kw)

        with mock.patch.object(atlas, "orient", side_effect=spy):
            for k in (1, 2, 4):  # small k with the server's hop2_quota=min(3, k): never a validation error
                reply = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                    "name": "atlas_orient",
                    "arguments": {"query": "refund policy zephyrlink", "k": k, "subqueries": ["quasarbridge"]}}})
                self.assertFalse(reply["result"]["isError"], k)
                self.assertTrue(reply["result"]["structuredContent"]["subqueries_applied"])
                self.assertLessEqual(len(reply["result"]["structuredContent"]["pointers"]), k)
        self.assertTrue(all(c["sig_2hop"] and c["evidence_set"] and c["subqueries"] == ["quasarbridge"]
                            for c in calls))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):  # other guards still hold
            mcp_orient.main(["--index", "x", "--sig-2hop", "--backend-factory", "m:f"])


class LexicalOnlyTests(unittest.TestCase):
    """Prompt-matched binary-BM25 control: identical evidence cards without an encoder."""

    def _atlas(self, files: dict[str, bytes] = FILES) -> Atlas:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(files.items()), withdraw_sources=[], rotate_epoch=True)
        return atlas

    def test_no_encoder_single_multi_no_hit_and_lexical_tail(self) -> None:
        atlas = self._atlas()
        atlas.encoder = _NoEncoder()
        single = atlas.orient(
            "refund policy gateway", k=1, evidence_set=True, lexical_only=True, tail_sources=2,
        )
        self.assertEqual(len(single.pointers), 1)
        self.assertTrue(single.candidate_tail)
        self.assertNotIn(single.pointers[0].source_id, single.candidate_tail)
        self.assertEqual(single.encode_ms, 0.0)
        self.assertEqual(single.funnel.selected_diffused_bridges, 0)

        multi = atlas.orient(
            "refund policy", k=3, evidence_set=True, lexical_only=True,
            subqueries=["zephyrlink gateway"],
        )
        self.assertIn("alpha/policy.txt", {p.source_id for p in multi.pointers})
        self.assertTrue(any(p.source_id in {"alpha/notes.txt", "beta/code.py"} for p in multi.pointers))
        self.assertNotIn("UNCOVERED_FACET", multi.warnings)

        for mode in ("rrf", "tail_lift"):
            for query in ("no_such_token_anywhere", "missing first facet; absent second facet"):
                empty = atlas.orient(
                    query, k=2, evidence_set=True, lexical_only=True, fusion_mode=mode,
                )
                self.assertEqual(empty.pointers, ())
                self.assertEqual(empty.candidate_tail, ())
                self.assertTrue(empty.zero_hit_terms)
                self.assertIn("UNCOVERED_FACET", empty.warnings)
                self.assertIn("LOW_CONFIDENCE", empty.warnings)

    def test_lexical_only_rejects_dense_graph_and_non_evidence_modes(self) -> None:
        atlas = self._atlas()
        atlas.encoder = _NoEncoder()
        for kw in (
            {"lexical_only": True},
            {"evidence_set": True, "lexical_only": True, "deep": True},
            {"evidence_set": True, "lexical_only": True, "sig_2hop": True},
            {"evidence_set": True, "lexical_only": True, "csr_tail": True, "tail_sources": 1},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                atlas.orient("refund policy", k=1, **kw)

    def test_bm25_score_outranks_reverse_path_tie_break(self) -> None:
        files = {
            "z_path/weak.txt": b"refund policy " + b" ".join(f"filler{i}".encode() for i in range(40)),
            "a_path/strong.txt": b"refund policy",
        }
        atlas = self._atlas(files)
        state = atlas.head().payload
        ranked = atlas._bm25_for(state).top("refund policy", 2, distinct=True)
        self.assertEqual(state.pointers[ranked[0]].source_id, "a_path/strong.txt")
        atlas.encoder = _NoEncoder()
        out = atlas.orient("refund policy", k=1, evidence_set=True, lexical_only=True)
        self.assertEqual([p.source_id for p in out.pointers], ["a_path/strong.txt"])

    def test_token_revision_cluster_and_lexical_siblings(self) -> None:
        files = {
            "docs/policy_2025.txt": b"refund policy customers purchase thirty days account rules",
            "docs/policy_2026.txt": b"refund policy customers purchase thirty days account rules revised",
            "docs/other.txt": b"refund policy gateway migration notes",
        }
        atlas = self._atlas(files)
        atlas.encoder = _NoEncoder()
        newest = atlas.orient(
            "refund policy customers purchase", k=1, evidence_set=True, lexical_only=True, dedup_revisions=True,
        )
        self.assertEqual(newest.pointers[0].source_id, "docs/policy_2026.txt")
        self.assertIn("docs/policy_2025.txt", newest.sibling_sources[0])

        siblings = atlas.orient("refund policy customers purchase", k=1, evidence_set=True, lexical_only=True)
        self.assertEqual(len(siblings.pointers), 1)
        self.assertTrue(any(s.startswith("docs/policy_") for s in siblings.sibling_sources[0]))

    def test_lexical_revision_complete_linkage_veto_and_missing_tokens(self) -> None:
        a, b, c = "filings/PRE_2024.txt", "filings/DEF_2025.txt", "filings/10-K_2026.txt"
        atlas = self._atlas({
            a: b"current filing alpha1 alpha2 alpha3 alpha4",
            b: b"current filing alpha1 alpha2 alpha3 alpha4 beta1 beta2 beta3 beta4",
            c: b"current filing beta1 beta2 beta3 beta4",
        })
        state = atlas.head().payload
        uid = {state.pointers[int(u)].source_id: int(u) for u in state.active_ids}

        def overlap(left: str, right: str) -> float:
            lt = set(state.token_ids_for(uid[left]).tolist())
            rt = set(state.token_ids_for(uid[right]).tolist())
            return len(lt & rt) / len(lt | rt)

        self.assertGreaterEqual(overlap(a, b), 0.50)
        self.assertGreaterEqual(overlap(b, c), 0.50)
        self.assertLess(overlap(a, c), 0.50)
        atlas.encoder = _NoEncoder()
        kw = dict(k=1, evidence_set=True, lexical_only=True, tail_sources=3, dedup_revisions=True)
        # Query matches 4 terms in bridge `b` and only 3 in `a`/`c`, ranking `b` strictly first as anchor.
        # Anchor-only clustering would merge all three into 1 cluster; complete linkage must keep 2 clusters.
        ranked = atlas._bm25_for(state).top("current filing alpha1 beta1", 3)
        self.assertEqual(state.pointers[int(ranked[0])].source_id, b)
        deduped = atlas.orient("current filing alpha1 beta1", **kw)
        surviving = {p.source_id for p in deduped.pointers} | set(deduped.candidate_tail)
        self.assertEqual(len(surviving), 2)
        self.assertIn(c, surviving)  # A~B and B~C with A!~C must leave 2 clusters even when B anchors

        vetoed = atlas.orient("compare current filing alpha1 beta1", **kw)
        vetoed_sources = {p.source_id for p in vetoed.pointers} | set(vetoed.candidate_tail)
        self.assertEqual(vetoed_sources, {a, b, c})

        # Missing token CSR evidence means zero overlap, never permission to use dense similarity.
        lexical_index = atlas._bm25_for(state)
        without_tokens = replace(state, tok_off=None, tok_tid=None)
        with mock.patch.object(atlas, "_bm25_for", return_value=lexical_index):
            missing = atlas._evidence_once(
                "current filing", [], None, without_tokens, k=1,
                hybrid_bm25=False, folder_diversity=False, max_per_source=None,
                residual=False, orient_kw={"empty_seed_floor": 0.0}, tail_sources=3,
                dedup_revisions=True, lexical_only=True,
            )
        missing_sources = {p.source_id for p in missing.pointers} | set(missing.candidate_tail)
        self.assertEqual(missing_sources, {a, b, c})

    def test_lexical_tail_undersubscription_never_falls_back_to_dense(self) -> None:
        atlas = self._atlas({
            "docs/hit.txt": b"refund policy",
            "docs/tail.txt": b"refund policy account",
            "docs/unrelated.txt": b"gateway migration",
        })
        atlas.encoder = _NoEncoder()
        state = atlas.head().payload
        with mock.patch.object(type(state), "center_vector", side_effect=AssertionError("dense fallback")):
            result = atlas.orient(
                "refund policy", k=1, evidence_set=True, lexical_only=True, tail_sources=8,
            )
        self.assertEqual([p.source_id for p in result.pointers], ["docs/hit.txt"])
        self.assertEqual(result.candidate_tail, ("docs/tail.txt",))

    def test_prompt_blind_mcp_payloads_and_direct_csr_guard(self) -> None:
        atlas = self._atlas()
        atlas.encoder = _NoEncoder()
        for compact in (False, True):
            server = OrientServer(atlas, evidence_set=True, lexical_only=True, compact=compact)
            initialized = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            self.assertEqual(initialized["result"]["serverInfo"]["backend"], "tier0")  # Commit 2: arm-neutral
            self.assertNotIn("tier0_lexical", json.dumps(initialized).lower())
            for query in ("refund policy gateway", "no_such_token_anywhere"):
                with self.subTest(compact=compact, query=query):
                    response = server.call_orient({"query": query, "k": 1})
                    serialized = json.dumps(response, ensure_ascii=True).lower()
                    self.assertNotIn("bm25", serialized)
                    self.assertNotIn("tier0_lexical", serialized)
                    if query == "no_such_token_anywhere":
                        self.assertTrue(response["structuredContent"]["orientation_text"].startswith(
                            "INSUFFICIENT_SIGNAL: No active Atlas units cleared the seed threshold"
                        ))

        with self.assertRaisesRegex(ValueError, "^csr_tail is not supported in lexical_only mode$"):
            atlas._evidence_once(
                "refund policy", [], None, atlas.head().payload, k=1,
                hybrid_bm25=False, folder_diversity=False, max_per_source=None,
                residual=False, orient_kw={"empty_seed_floor": 0.0}, tail_sources=1,
                csr_tail=True, lexical_only=True,
            )

    def test_mcp_tool_metadata_and_compact_structure_match_standard_atlas(self) -> None:
        atlas = self._atlas()
        kw = {"evidence_set": True, "compact": True, "tail_sources": 2}
        standard = OrientServer(atlas, **kw)
        lexical = OrientServer(atlas, lexical_only=True, **kw)
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        standard_listing = json.dumps(standard.handle(request), ensure_ascii=True, separators=(",", ":"))
        lexical_listing = json.dumps(lexical.handle(request), ensure_ascii=True, separators=(",", ":"))
        self.assertEqual(lexical_listing.encode(), standard_listing.encode())
        self.assertTrue(lexical.backend.supports_subqueries)
        self.assertEqual(lexical.backend.name, "tier0_lexical")

        call = {"query": "refund policy gateway", "k": 1}
        reference = standard.call_orient(call)["structuredContent"]
        atlas.encoder = _NoEncoder()
        compact = lexical.call_orient(call)["structuredContent"]
        self.assertEqual(set(compact), set(reference))
        self.assertEqual(set(compact["pointers"][0]), set(reference["pointers"][0]))
        self.assertTrue(compact["additional_sources"])
        self.assertNotIn("backend", compact)  # timing/backend metadata stays outside the compact prompt contract

        full = OrientServer(atlas, evidence_set=True, lexical_only=True).call_orient(call)["structuredContent"]
        self.assertEqual(full["backend"], "tier0")  # Commit 2: arm-neutral in every in-prompt payload

    def test_tail_lift_matches_bm25f_path_body_scores_and_full_corpus_tail(self) -> None:
        from atlas.engine import _source_score_tail
        import numpy as np

        atlas = self._atlas({
            "docs/body.txt": b"bodyquark specific evidence\n",
            "docs/pathquark.txt": b"otherwise unrelated prose\n",
            "docs/decoy.txt": b"archival filler only\n",
        })
        atlas.encoder = _NoEncoder()
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        for mode in ("rrf", "tail_lift"):
            with self.subTest(mode=mode), \
                    mock.patch.object(type(state), "center_vector", side_effect=AssertionError("dense fallback")), \
                    mock.patch.object(bm25, "scores_bm25f", wraps=bm25.scores_bm25f) as score_spy, \
                    mock.patch.object(bm25, "query_term_coverage", wraps=bm25.query_term_coverage) as cov_spy:
                out = atlas.orient(
                    "bodyquark", subqueries=["pathquark"], k=2,
                    evidence_set=True, lexical_only=True, fusion_mode=mode,
                )
            self.assertEqual(score_spy.call_count, 2 if mode == "tail_lift" else 0)
            # Coverage ranks unshown sources by real lexical scores, never an all-zero array.
            self.assertGreater(float(np.max(cov_spy.call_args.kwargs["score_arr"])), 0.0)
            expected = {"docs/body.txt", "docs/pathquark.txt"} if mode == "tail_lift" else {"docs/body.txt"}
            self.assertEqual({p.source_id for p in out.pointers}, expected)
            if mode == "tail_lift":
                # Commit 2: the dense_weight=0 tail_lift path reports score_tail on the same fused scale
                # as hybrid tail_lift (summed per-facet z_lex = 2 * BM25F / log(N + 1)).
                unit = max(math.log(float(state.n_active) + 1.0), 1.0)
                fused = sum(2.0 * (bm25.scores_bm25f(text) / unit) for text in ("bodyquark", "pathquark"))
                self.assertEqual(out.score_tail, _source_score_tail(state, fused, None, 2))
            else:
                raw = [bm25.top_with_scores(text, 40, distinct=True)[1] for text in ("bodyquark", "pathquark")]
                self.assertEqual(out.score_tail, _source_score_tail(state, np.maximum.reduce(raw), None, 2))
            self.assertTrue(all(m for m in out.pointer_matched_terms))  # never matched=None with q_overlap>0
            self.assertEqual(tuple(len(m) for m in out.pointer_matched_terms), out.pointer_q_overlap)

        # Served end to end (the `--bm25-only --fusion-mode tail_lift` server shape): the path-only
        # witness arrives via BM25F path scoring with no dense work, and matched/q_overlap agree.
        server = OrientServer(atlas, evidence_set=True, lexical_only=True, fusion_mode="tail_lift",
                              lean_mcp=True)
        with mock.patch.object(type(state), "center_vector", side_effect=AssertionError("dense fallback")):
            served = _bl(server.call_orient({"query": "bodyquark pathquark", "k": 2}))
        self.assertEqual({p["source_id"] for p in served["pointers"]}, {"docs/body.txt", "docs/pathquark.txt"})
        for item in served["pointers"]:
            self.assertNotEqual(item.get("q_overlap"), 0)
            self.assertTrue(item.get("matched"))

    def test_matched_terms_uncapped_and_exactly_equal_q_overlap(self) -> None:
        terms = [f"matchedterm{i}" for i in range(12)]
        atlas = self._atlas({"docs/all.txt": " ".join(terms).encode()})
        atlas.encoder = _NoEncoder()
        out = atlas.orient(" ".join(terms), k=1, evidence_set=True, lexical_only=True)
        self.assertEqual(out.pointer_q_overlap, (12,))
        self.assertEqual(out.pointer_matched_terms, (tuple(terms),))
        self.assertEqual(len(out.pointer_matched_terms[0]), out.pointer_q_overlap[0])

    def test_bm25_only_cli_rejects_incompatible_flags_and_proxy(self) -> None:
        cases = [
            ["--index", "x", "--bm25-only"],
            ["--index", "x", "--bm25-only", "--evidence-set", "--sig-2hop"],
            ["--index", "x", "--bm25-only", "--evidence-set", "--csr-tail", "--tail-sources", "1"],
            ["--index", "x", "--bm25-only", "--evidence-set", "--backend-factory", "m:f"],
        ]
        for argv in cases:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as raised:
                    mcp_orient.main(argv)
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("--bm25-only", stderr.getvalue())

        with contextlib.redirect_stderr(io.StringIO()) as stderr, \
                mock.patch.object(mcp_orient.socket, "create_connection") as connect:
            with self.assertRaises(SystemExit) as raised:
                mcp_orient.main(["--connect-tcp", "127.0.0.1:12345", "--bm25-only"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("daemon startup option", stderr.getvalue())
        connect.assert_not_called()

    def test_bm25_only_stdio_skips_requested_model_and_serves_compact_tail(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        atlas = self._atlas()
        atlas.save(tmp / "idx")
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": "atlas_orient", "arguments": {"query": "refund policy gateway", "k": 1},
            }},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {
                "name": "atlas_orient", "arguments": {"query": "no_such_token_anywhere", "k": 1},
            }},
        ]
        proc = subprocess.run(
            [sys.executable, "-B", "-P", "-m", "atlas.mcp_orient", "--index", str(tmp / "idx"),
             "--encoder", "qwen", "--bm25-only", "--evidence-set", "--compact", "--tail-sources", "2"],
            input="".join(json.dumps(r) + "\n" for r in requests), capture_output=True,
            text=True, encoding="utf-8", cwd=REPO_ROOT,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)}, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        replies = [json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual(len(replies), 4)
        self.assertEqual(replies[0]["result"]["serverInfo"]["backend"], "tier0")  # Commit 2: arm-neutral
        self.assertIn("subqueries", replies[1]["result"]["tools"][0]["inputSchema"]["properties"])
        hit = replies[2]["result"]
        self.assertFalse(hit["isError"], hit)
        self.assertTrue(hit["structuredContent"]["pointers"])
        self.assertTrue(hit["structuredContent"]["additional_sources"])
        empty = replies[3]["result"]
        self.assertFalse(empty["isError"], empty)
        self.assertEqual(empty["structuredContent"]["pointers"], [])
        self.assertIn("orientation_text", empty["structuredContent"])


    # Commit 3a: a guard that makes every dense-column open (or a torch import) fatal in the server process.
    _GUARDED_MAIN = r"""
import importlib.abc, sys
from pathlib import Path
import numpy as np

DENSE = {"raw_x.npy", "z_epoch.npy", "mv_off.npy", "mv_q.npy", "mv_s.npy", "moment_anchors.npy", "moment_bandwidth.npy"}
_real = np.load
def _guard(f, *a, **k):
    if Path(str(f)).name in DENSE:
        raise RuntimeError(f"dense column opened: {f}")
    return _real(f, *a, **k)

class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("torch", "transformers"):
            raise ImportError(f"blocked heavy import: {name}")
        return None

mode, argv = sys.argv[1], sys.argv[2:]
if mode == "dense-free":
    np.load = _guard
    from atlas import Atlas, HashingEncoder
    try:  # control: the guard really trips on a dense load
        Atlas.load(argv[1], HashingEncoder(dim=64))
    except RuntimeError:
        pass
    else:
        sys.exit(3)
else:
    sys.meta_path.insert(0, _Block())
from atlas import mcp_orient
sys.exit(mcp_orient.main(argv))
"""

    def _run_guarded(self, mode: str, argv: list[str], query: str) -> list[dict]:
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                "name": "atlas_orient", "arguments": {"query": query, "k": 2},
            }},
        ]
        proc = subprocess.run(
            [sys.executable, "-B", "-c", self._GUARDED_MAIN, mode, *argv],
            input="".join(json.dumps(r) + "\n" for r in requests), capture_output=True,
            text=True, encoding="utf-8", cwd=REPO_ROOT,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "CUDA_VISIBLE_DEVICES": ""}, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return [json.loads(line) for line in proc.stdout.splitlines()]

    def test_bm25_only_startup_never_opens_dense_columns(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        self._atlas().save(tmp / "idx")
        replies = self._run_guarded(
            "dense-free", ["--index", str(tmp / "idx"), "--bm25-only", "--evidence-set", "--compact"],
            "refund policy gateway",
        )
        self.assertEqual(len(replies), 2)
        hit = replies[1]["result"]
        self.assertFalse(hit["isError"], hit)
        self.assertTrue(hit["structuredContent"]["pointers"])

    def test_onnx_model_flag_rejects_bm25_only_and_non_bge_encoders(self) -> None:
        for argv in (["--index", "x", "--onnx-model", "m.onnx", "--bm25-only", "--evidence-set"],
                     ["--index", "x", "--onnx-model", "m.onnx", "--encoder", "qwen"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as raised:
                    mcp_orient.main(argv)
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("--onnx-model", stderr.getvalue())

    def test_onnx_model_stdio_server_is_torch_free(self) -> None:
        lab = REPO_ROOT / "data_local" / "_tracka_lab" / "bge_small_fp32.onnx"
        if not lab.is_file():
            self.skipTest(f"{lab} absent")
        from atlas.embed import make_bge_onnx_encoder

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        enc = make_bge_onnx_encoder(lab, dim=256)
        atlas = Atlas(encoder=enc)
        atlas.maintain(add_or_edit_sources=sorted(FILES.items()), withdraw_sources=[], rotate_epoch=True)
        atlas.save(tmp / "idx")
        enc.close()
        replies = self._run_guarded(
            "torch-free", ["--index", str(tmp / "idx"), "--onnx-model", str(lab), "--hybrid-bm25"],
            "refund policy gateway",
        )
        hit = replies[1]["result"]
        self.assertFalse(hit["isError"], hit)
        self.assertTrue(hit["structuredContent"]["pointers"])


class Tier1TimingTests(unittest.TestCase):
    """Peer regression: inherited backend route_ms and the measured backend wall clock stay separate."""

    class _Backend(_MockTier1Backend):
        route_ms: object = 260.0
        has_route_ms = True

        def orient(self, query, **kwargs):
            res, receipt = super().orient(query, **kwargs)
            outer = self

            class Proxy:
                def __getattr__(self, name):
                    return getattr(res, name)

                def to_dict(self):
                    d = res.to_dict()
                    d["funnel"] = dict(d.get("funnel") or {})
                    d["funnel"].pop("route_ms", None)
                    if outer.has_route_ms:
                        d["funnel"]["route_ms"] = outer.route_ms
                    return d

            return Proxy(), receipt

    def test_backend_wall_ms_and_route_ms_reported_separately(self) -> None:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(FILES.items()), withdraw_sources=[], rotate_epoch=True)
        backend = self._Backend(atlas, _MockNativeReader())
        cases = [  # (label, setup, expected status, expected route_ms)
            ("success", {}, "ok", 260.0),
            ("partial", {"force_partial": True}, "partial_memory", 260.0),
            ("late_fallback", {"fallback": True}, "fallback", 260.0),
            ("zero_route", {"route_ms": 0.0}, "ok", 0.0),
            ("missing_route", {"has_route_ms": False}, "ok", None),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.jsonl"
            server = OrientServer(atlas, backend=backend, receipt_path=path, run_id="timing")
            for label, setup, status, route in cases:
                backend.force_partial, backend.fallback = False, False
                backend.route_ms, backend.has_route_ms = 260.0, True
                for name, val in setup.items():
                    setattr(backend, name, val)
                ticks = iter([10.0, 10.9])  # slower measured backend clock: 900 ms
                with mock.patch("atlas.mcp_orient.time", SimpleNamespace(perf_counter=lambda: next(ticks))):
                    sc = server.call_orient({"query": "refund policy", "k": 2})["structuredContent"]
                rec = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
                self.assertEqual(sc["tier1_memory_status"], status, label)
                self.assertAlmostEqual(sc["backend_wall_ms"], 900.0, places=6, msg=label)
                self.assertAlmostEqual(rec["backend_wall_ms"], 900.0, places=3, msg=label)
                self.assertEqual(sc["route_ms"], route, label)
                self.assertEqual(rec["route_ms"], route, label)
                self.assertAlmostEqual(sc["orient_ms"], 900.0, places=6, msg=label)
                self.assertGreaterEqual(sc["encode_ms"], 0.0, label)


def _proxy_result(res, **overrides):
    """OrientationResult stand-in whose to_dict() and matching attributes are patched (the result itself
    is frozen; the lean wire reads attributes, the legacy wire reads to_dict())."""

    class Proxy:
        def __getattr__(self, name):
            return overrides[name] if name in overrides else getattr(res, name)

        def to_dict(self):
            return {**res.to_dict(), **overrides}

    return Proxy()


class CoverageHonestyTests(unittest.TestCase):
    """Planner-facing honesty: hash-pinned wording, absence clause, warnings, structural cartography."""

    CLAUSE = mcp_orient.ABSENCE_CLAUSE

    def _atlas(self, files: dict[str, bytes]) -> Atlas:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        if files:
            atlas.maintain(add_or_edit_sources=sorted(files.items()), withdraw_sources=[], rotate_epoch=True)
        return atlas

    def _text(self, out: dict) -> str:
        self.assertFalse(out["isError"])
        return out["content"][0]["text"]

    def test_clause_matches_engine_literal(self) -> None:
        from atlas import engine

        self.assertEqual(mcp_orient.ABSENCE_CLAUSE, engine.ABSENCE_CLAUSE)

    def test_every_orient_path_is_hash_pinned_and_ends_with_absence_clause(self) -> None:
        atlas = self._atlas(FILES)
        for kw in ({}, {"sig_2hop": True, "hop2_quota": 1}, {"hybrid_bm25": True, "folder_diversity": True},
                   {"evidence_set": True},
                   {"subqueries": ["zephyrlink gateway"]}):
            res = atlas.orient("refund policy thirty days", k=2, **kw)
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                self.assertTrue(res.orientation_text.endswith(self.CLAUSE), res.orientation_text)
                self.assertEqual(res.orientation_text.count(self.CLAUSE), 1)
                self.assertNotIn("sufficiency=", res.orientation_text)
                self.assertNotIn("verified span", res.orientation_text)
                self.assertIn("hash-pinned", res.orientation_text)
                self.assertGreaterEqual(res.sufficiency_score, 0.0)  # numeric field kept
                self.assertIn("sufficiency_score", res.to_dict())
        # LOW_CONFIDENCE / PARTIAL_FRONTIER are recomputed from the FINAL result
        weak = atlas.orient("refund policy", k=2)
        self.assertEqual("LOW_CONFIDENCE" in weak.warnings, weak.sufficiency_score < 0.25 or not weak.pointers)
        self.assertEqual("PARTIAL_FRONTIER" in weak.warnings,
                         weak.partial or weak.funnel.dropped_mass_total > 0.0)
        # empty corpus and publication churn: no pointers, still honest, no cartography
        empty = self._atlas({}).orient("anything at all", k=3)
        self.assertEqual(empty.pointers, ())
        self.assertIn("LOW_CONFIDENCE", empty.warnings)
        self.assertTrue(empty.orientation_text.endswith(self.CLAUSE))
        churn = SimpleNamespace(partial=True, value=None, pin=atlas.head())
        with mock.patch.object(atlas._publication, "read", return_value=churn):
            aborted = atlas.orient("refund policy", k=2)
        self.assertIn("ORIENTATION_ABORTED", aborted.orientation_text)
        self.assertTrue(aborted.orientation_text.endswith(self.CLAUSE))
        self.assertEqual(set(aborted.warnings), {"LOW_CONFIDENCE", "PARTIAL_FRONTIER"})
        self.assertEqual((aborted.path_census, aborted.unlisted_siblings), ((), ()))

    def test_mcp_text_on_tier0_empty_and_tier1(self) -> None:
        atlas = self._atlas(FILES)
        text = self._text(OrientServer(atlas).call_orient({"query": "refund policy thirty days", "k": 2}))
        self.assertIn("hash-pinned candidate span(s)", text)
        self.assertEqual(text.count(self.CLAUSE), 1)
        self.assertNotIn("sufficiency=", text)
        empty_atlas = self._atlas({})
        out = OrientServer(empty_atlas).call_orient({"query": "anything", "k": 2})
        text = self._text(out)
        self.assertIn("0 hash-pinned candidate span(s)", text)
        self.assertIn(self.CLAUSE, text)
        self.assertIn("LOW_CONFIDENCE", out["structuredContent"]["warnings"])
        self.assertIn("warnings=LOW_CONFIDENCE", text)

        class BareTier1(_MockTier1Backend):  # a Tier-1 result whose text carries no clause at all
            def orient(self, query, **kwargs):
                res, receipt = super().orient(query, **kwargs)
                return replace(res, orientation_text="tier1 custom orientation"), receipt

        with tempfile.TemporaryDirectory() as tmp:
            server = OrientServer(atlas, backend=BareTier1(atlas, _MockNativeReader()),
                                  receipt_path=Path(tmp) / "r.jsonl", run_id="honest")
            out = server.call_orient({"query": "refund policy", "k": 2})
        text = self._text(out)
        self.assertIn("sha256=", text.splitlines()[0])
        self.assertIn("hash-pinned candidate span(s)", text)
        self.assertEqual(text.count(self.CLAUSE), 1)
        sc = out["structuredContent"]
        for key in ("pointer_scores", "backend_wall_ms", "route_ms", "tier1_memory_status", "orient_ms"):
            self.assertIn(key, sc)

    def test_evidence_min_sufficiency_and_uncovered_facet(self) -> None:
        files = {"main/refund.txt": b"refund policy thirty days purchase receipt\n",
                 "ops/gateway.txt": b"zephyrlink gateway migration datacenter cutover\n",
                 "dev/other.txt": b"quasarbridge handshake protocol retry budget\n"}
        atlas = self._atlas(files)
        seen: list[float] = []
        real = atlas._orient_once

        def spy(*a, **kw):
            res = real(*a, **kw)
            seen.append(res.sufficiency_score)
            return res

        atlas._orient_once = spy  # type: ignore[method-assign]
        one = atlas.orient("refund policy thirty days", k=1, subqueries=["zephyrlink gateway migration"])
        self.assertEqual(len(seen), 2)
        self.assertEqual(one.sufficiency_score, min(seen))
        self.assertEqual(len(one.pointers), 1)
        self.assertIn("UNCOVERED_FACET", one.warnings)  # one slot, two requested facets
        self.assertIn("UNCOVERED_FACET", one.orientation_text)
        seen.clear()
        both = atlas.orient("refund policy thirty days", k=3, subqueries=["zephyrlink gateway migration"])
        self.assertEqual(both.sufficiency_score, min(seen))
        self.assertNotIn("UNCOVERED_FACET", both.warnings)
        self.assertEqual({"main/refund.txt", "ops/gateway.txt"} - {p.source_id for p in both.pointers}, set())
        atlas._orient_once = real  # type: ignore[method-assign]
        # Source cap (MCP default 2) pushes the third facet's reserved slot off its best match.
        big = "\n\n".join([("refund policy thirty days purchase receipt. " * 20),
                           ("zephyrlink gateway migration datacenter cutover. " * 20),
                           ("quasarbridge handshake protocol retry budget. " * 20)]).encode()
        hb = self._atlas({"docs/handbook.txt": big, "misc/other.txt": b"lunar harbor crane forest\n"})
        facets = ["zephyrlink gateway migration", "quasarbridge handshake protocol"]
        capped = hb.orient("refund policy thirty days", k=3, max_per_source=2, subqueries=facets)
        self.assertEqual(sum(p.source_id == "docs/handbook.txt" for p in capped.pointers), 2)
        self.assertIn("UNCOVERED_FACET", capped.warnings)
        full = hb.orient("refund policy thirty days", k=4, max_per_source=2, subqueries=facets)
        self.assertEqual(sum(p.source_id == "docs/handbook.txt" for p in full.pointers), 3)
        self.assertNotIn("UNCOVERED_FACET", full.warnings)
        out = OrientServer(atlas, evidence_set=True).call_orient(
            {"query": "refund policy thirty days", "k": 1, "subqueries": ["zephyrlink gateway migration"]})
        self.assertIn("UNCOVERED_FACET", out["structuredContent"]["warnings"])
        self.assertIn("UNCOVERED_FACET", self._text(out))

    def test_cartography_census_unlisted_and_siblings_skip_retired_sources(self) -> None:
        same = b"Refund policy: customers may request a refund within thirty days of purchase.\n"
        files = {f"copy{i}/policy.txt": same for i in range(5)}
        files["rev/policy.txt"] = b"Refund policy: customers may request a refund within forty five days of purchase.\n"
        for year, day in ((2022, 21), (2023, 22), (2024, 20), (2025, 19), (2026, 18), (2027, 17)):
            files[f"acme/sec/10-K/{year}-02-{day}.txt"] = (
                f"acme annual report form 10-K revenue recognition refund reserves fiscal {year}\n").encode()
        files["acme/sec/8-K/2026-05-01.txt"] = b"acme current report refund reserves update\n"
        atlas = self._atlas(files)
        retired = {"copy4/policy.txt", "acme/sec/10-K/2027-02-17.txt"}
        atlas.maintain(add_or_edit_sources=[], withdraw_sources=sorted(retired))
        state = atlas.head().payload
        active = {state.pointers[int(u)].source_id for u in state.active_ids}
        self.assertTrue(retired.isdisjoint(active))

        for kw in ({}, {"hybrid_bm25": True}, {"evidence_set": True}):
            res = atlas.orient("acme annual report revenue recognition refund", k=2, **kw)
            listed = {p.source_id for p in res.pointers}
            census = dict(res.path_census)
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                self.assertGreaterEqual(census.get("acme/sec/10-K", 0), 2, res.path_census)
                self.assertEqual(list(res.path_census), sorted(res.path_census, key=lambda pc: (-pc[1], pc[0])))
                self.assertTrue(0 < len(res.unlisted_siblings) <= 6)
                self.assertEqual(len(set(res.unlisted_siblings)), len(res.unlisted_siblings))
                self.assertTrue(set(res.unlisted_siblings) <= active - listed)
                tenk = [s for s in res.unlisted_siblings if s.startswith("acme/sec/10-K/")]
                newest = max(s for s in active - listed if s.startswith("acme/sec/10-K/"))
                self.assertEqual(tenk[0], newest)  # newest unlisted dated filing surfaces first
                self.assertEqual(tenk, sorted(tenk, reverse=True))
                d = res.to_dict()
                self.assertEqual(d["unlisted_siblings"], list(res.unlisted_siblings))
                self.assertIn("path_census", d)

        # exact-sha siblings come from the FULL active group (lanes keep one canonical copy only)
        res = atlas.orient("refund policy thirty days purchase", k=2, evidence_set=True)
        srcs = [p.source_id for p in res.pointers]
        i = next(j for j, s in enumerate(srcs) if s.startswith("copy"))
        self.assertEqual(res.pointer_dup_counts[i], 3)
        expect = sorted({f"copy{j}/policy.txt" for j in range(4)} - {srcs[i]}, reverse=True)[:3]
        self.assertEqual(list(res.sibling_sources[i]), expect)
        for sibs in res.sibling_sources:
            self.assertTrue(retired.isdisjoint(sibs))
            self.assertLessEqual(len(sibs), 3)
        self.assertTrue(retired.isdisjoint(res.unlisted_siblings))
        out = OrientServer(atlas, evidence_set=True).call_orient({"query": "refund policy thirty days purchase", "k": 2})
        text = self._text(out)
        self.assertIn(f"siblings=[{', '.join(expect)}]", text)
        self.assertIn("unlisted_siblings (not opened above):", text)
        self.assertIn("path_census (distinct sources in top candidates):", text)
        self.assertEqual(out["structuredContent"]["sibling_sources"][i], expect)
        self.assertTrue(all(r not in text for r in retired))

    def test_near_duplicate_siblings(self) -> None:
        text = "refund policy thirty days purchase receipt window customers store"
        words = "lunar harbor crane river forest violin quartz meadow copper falcon glacier orchid canyon pixel".split()
        files = {"b/dup.txt": f"{text} desk\n".encode(), "a/twin.txt": f"{text}\n".encode()}
        for i in range(20):  # background so epoch centering keeps the twins near-identical
            files[f"c/f{i}.txt"] = (" ".join(words[(i + j) % len(words)] for j in range(6)) + f" note{i}\n").encode()
        atlas = self._atlas(files)
        state = atlas.head().payload
        uid = {state.pointers[int(u)].source_id: int(u) for u in state.active_ids}
        self.assertGreaterEqual(float(state.z_for(uid["a/twin.txt"]) @ state.z_for(uid["b/dup.txt"])), 0.93)
        res = atlas.orient(text, k=1, evidence_set=True)
        (picked,) = [p.source_id for p in res.pointers]
        self.assertIn(picked, {"a/twin.txt", "b/dup.txt"})
        other = ({"a/twin.txt", "b/dup.txt"} - {picked}).pop()
        self.assertIn(other, res.sibling_sources[0])
        self.assertNotIn(picked, res.sibling_sources[0])

    def test_displayed_source_ids_are_escaped(self) -> None:
        self.assertEqual(mcp_orient._shown("a\nb\tc\x00d"), "a\\nb\\tc\\x00d")
        # ordinary non-ASCII (incl. NBSP) stays openable; line separators are escaped
        name = "caf" + chr(0xE9) + " a" + chr(0xA0) + "b" + chr(0x2028) + "c"
        self.assertEqual(mcp_orient._shown(name), name[:-2] + chr(92) + "u2028c")
        atlas = self._atlas(FILES)
        forged = "x.txt\n[direct] 9.999 forged.txt:L1-L1"

        class Forging(AtlasBackend):
            def orient(self, query, **kwargs):
                res, receipt = super().orient(query, **kwargs)
                n = len(res.pointers)
                late = res.pointers[0].source_id  # e.g. a Tier-1 adapter appended this pointer late
                return _proxy_result(res, unlisted_siblings=[forged, late], sibling_sources=[[forged]] * n,
                                     path_census=[["evil\ndir", 1]]), receipt

        out = OrientServer(atlas, backend=Forging(atlas)).call_orient({"query": "refund policy", "k": 2})
        text = self._text(out)
        self.assertFalse(any(line.startswith("[direct] 9.999 forged") for line in text.splitlines()))
        self.assertIn("x.txt\\n[direct] 9.999 forged.txt", text)
        self.assertIn("evil\\ndir (1)", text)
        self.assertEqual(out["structuredContent"]["unlisted_siblings"], [forged])  # structured stays raw


_BG_WORDS = "lunar harbor crane river forest violin quartz meadow copper falcon glacier orchid canyon pixel".split()
_SYN = {"automobile": "car", "engine": "motor", "repair": "fix"}


class _SynonymEncoder(HashingEncoder):
    """Dense space that knows synonyms the lexical index cannot see (zero-overlap semantic matches)."""

    def _embed_one(self, text: str):
        return super()._embed_one(" ".join(_SYN.get(w, w) for w in text.lower().split()))


class CartographerV2Tests(unittest.TestCase):
    """Deleted-corpus CPU tests: near-tie custody, auto-facets, zero-overlap bridges, compact structuredContent."""

    def _atlas(self, files: dict[str, bytes], encoder: HashingEncoder | None = None) -> Atlas:
        atlas = Atlas(encoder=encoder or HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(files.items()), withdraw_sources=[], rotate_epoch=True)
        return atlas

    @staticmethod
    def _background(n: int = 20) -> dict[str, bytes]:
        return {f"c/f{i}.txt": (" ".join(_BG_WORDS[(i + j) % len(_BG_WORDS)] for j in range(6)) + f" note{i}\n").encode()
                for i in range(n)}

    def _orient_kw(self) -> dict:
        import inspect

        params = inspect.signature(Atlas.orient).parameters
        return {n: params[n].default for n in ("n_seeds", "steps", "alpha", "frontier_cap", "edge_budget",
                                               "transport_quota", "empty_seed_floor", "drop_warn_threshold")}

    def test_exact_sha_reverse_lex_tie_break_and_distinct_revisions_survive(self) -> None:
        body = ("acme registration statement revenue recognition risk factors underwriters offering prospectus "
                "dilution capitalization dividend policy selected financial data management discussion liquidity "
                "capital resources contractual obligations market risk controls procedures governance")
        s1 = (body + "\n").encode()
        files = {"acme/2019_s1.txt": s1, **{f"acme/2019_s1 ({i}).txt": s1 for i in (1, 2, 3)}}
        files["acme/2026_10k.txt"] = (body + " auditors\n").encode()  # distinct sha, near-dup, within 2%
        atlas = self._atlas({**files, **self._background()})
        state = atlas.head().payload
        uid = {state.pointers[int(u)].source_id: int(u) for u in state.active_ids}
        self.assertGreaterEqual(float(state.z_for(uid["acme/2019_s1.txt"]) @ state.z_for(uid["acme/2026_10k.txt"])),
                                0.93)
        # the 2019 group ranks first on the query facet; 2026 is a near-tie -> reverse-lexicographic source wins
        (only,) = atlas.orient(body, k=1, evidence_set=True, hybrid_bm25=True).pointers
        self.assertEqual(only.source_id, "acme/2026_10k.txt")
        res = atlas.orient(body, k=4, evidence_set=True, hybrid_bm25=True)
        srcs = [p.source_id for p in res.pointers]
        s1_sha = hashlib.sha256(s1).hexdigest()
        self.assertEqual(sum(p.sha256 == s1_sha for p in res.pointers), 1)  # 4 copies never flood fill slots
        i = next(j for j, p in enumerate(res.pointers) if p.sha256 == s1_sha)
        self.assertEqual(srcs[i], "acme/2019_s1.txt")  # canonical copy: reverse-lex over the FULL sha group
        self.assertEqual(res.pointer_dup_counts[i], 3)
        self.assertEqual(list(res.sibling_sources[i]), ["acme/2019_s1 (3).txt", "acme/2019_s1 (2).txt",
                                                        "acme/2019_s1 (1).txt"])
        self.assertEqual(srcs[0], "acme/2026_10k.txt")
        # canonical selection ignores retrieval scores: with every copy scored, older source_ids out-rank the
        # reverse-lex greatest copy (beyond the 2% band), yet the greatest source_id is still the representative
        import numpy as np
        from atlas import engine

        copies = sorted((state.pointers[u] for u in uid.values() if state.pointers[u].sha256 == s1_sha),
                        key=lambda p: p.source_id)  # lex-ascending: the greatest source_id ranks LAST
        real = atlas._orient_once

        def all_copies_scored(text, *a, **kw):
            out = real(text, *a, **kw)
            rest = [(p, r, s_) for p, r, s_ in zip(out.pointers, out.pointer_roles, out.pointer_scores)
                    if p.sha256 != s1_sha]
            top = max(out.pointer_scores) + 1.0
            return replace(out, pointers=tuple(copies) + tuple(p for p, _, _ in rest),
                           pointer_roles=("direct",) * len(copies) + tuple(r for _, r, _ in rest),
                           pointer_scores=tuple(top - 0.1 * j for j in range(len(copies))) + tuple(x for *_, x in rest))

        with mock.patch.object(engine, "_distinct_first", lambda order, groups, m: np.asarray(order)[:m]), \
                mock.patch.object(atlas, "_orient_once", all_copies_scored):
            scored = atlas.orient(body, k=4, evidence_set=True)  # RRF: "(1)" 1/61 vs "s1.txt" 1/64 (> 2% apart)
        self.assertEqual(copies[-1].source_id, "acme/2019_s1.txt")
        self.assertEqual([p.source_id for p in scored.pointers if p.sha256 == s1_sha], ["acme/2019_s1.txt"])
        # distinct-sha revisions (cos >= 0.93) that win SEPARATE facets both survive (no facet-slot penalty)
        base = ("acme annual report revenue recognition refund reserves segment results liquidity capital resources "
                "market risk controls procedures governance auditors")
        revs = {"acme/10k_2025.txt": (base + " fiscal twentyfive\n").encode(),
                "acme/10k_2026.txt": (base + " fiscal twentysix\n").encode(),
                "acme/press.txt": b"acme annual report press release revenue highlights\n"}
        ra = self._atlas({**revs, **self._background()})
        st = ra.head().payload
        ru = {st.pointers[int(u)].source_id: int(u) for u in st.active_ids}
        self.assertGreaterEqual(float(st.z_for(ru["acme/10k_2025.txt"]) @ st.z_for(ru["acme/10k_2026.txt"])), 0.93)
        for kw in ({}, {"hybrid_bm25": True}):
            out = ra.orient(base + " fiscal twentyfive", k=2, subqueries=[base + " fiscal twentysix"], **kw)
            self.assertEqual(sorted(p.source_id for p in out.pointers), ["acme/10k_2025.txt", "acme/10k_2026.txt"], kw)
            self.assertNotIn("UNCOVERED_FACET", out.warnings, kw)

    def test_auto_facets_split_clauses_only_and_explicit_subqueries_win(self) -> None:
        from atlas.engine import _split_auto_facets

        self.assertEqual(_split_auto_facets("alpha topic; beta topic"), ["alpha topic", "beta topic"])
        self.assertEqual(_split_auto_facets("alpha topic\n beta topic ;x; "), ["alpha topic", "beta topic"])
        for q in ("alpha topic beta topic", "alpha topic; beta", "a b; c d", ";".join(["aa bb"] * 7), "; ;"):
            self.assertEqual(_split_auto_facets(q), [], q)
        files = {f"a/alpha{i}.txt": f"alpha topic notes paragraph {i} alpha topic\n".encode() for i in range(8)}
        files["b/beta.txt"] = b"beta topic summary\n"
        atlas = self._atlas(files)
        calls: list[str] = []
        real = atlas._orient_once

        def spy(text, *a, **kw):
            calls.append(text)
            return real(text, *a, **kw)

        atlas._orient_once = spy  # type: ignore[method-assign]
        res = atlas.orient("alpha topic; beta topic", k=2, evidence_set=True)
        self.assertEqual(calls, ["alpha topic", "beta topic"])  # 2 clause facets, never the blended 3rd
        self.assertEqual(sorted(_folder for _folder in {p.source_id.split("/")[0] for p in res.pointers}), ["a", "b"])
        self.assertIn("facets=2", res.orientation_text)
        self.assertEqual(res.query, "alpha topic; beta topic")
        self.assertNotIn("UNCOVERED_FACET", res.warnings)
        calls.clear()
        miss = atlas.orient("alpha topic; zzqx wvut", k=2, evidence_set=True, empty_seed_floor=0.3)
        self.assertEqual(calls, ["alpha topic", "zzqx wvut"])
        self.assertIn("UNCOVERED_FACET", miss.warnings)  # the zero-match clause abstains
        self.assertEqual(miss.sufficiency_score, 0.0)  # min over the actual clauses
        calls.clear()
        atlas.orient("alpha topic; beta topic", k=2, subqueries=["gamma topic"])
        self.assertEqual(calls, ["alpha topic; beta topic", "gamma topic"])  # explicit subqueries: no auto-split
        calls.clear()
        atlas.orient("alpha topic; beta topic", k=2, evidence_set=True, subqueries=[" alpha topic; beta topic "])
        self.assertEqual(calls, ["alpha topic; beta topic"])  # subqueries=[query] dedups away yet never auto-splits
        calls.clear()
        atlas.orient("alpha topic beta topic", k=2, evidence_set=True)
        self.assertEqual(calls, ["alpha topic beta topic"])  # single clause: unchanged path
        calls.clear()
        atlas.orient("alpha topic; beta topic", k=2)  # evidence_set off: never split
        self.assertEqual(calls, ["alpha topic; beta topic"])
        atlas._orient_once = real  # type: ignore[method-assign]

    def _bridge_world(self, extra: dict[str, bytes]):
        import numpy as np

        files = {f"kw/hit{i:02d}.txt": ("car " + " ".join(_BG_WORDS[(i + j) % len(_BG_WORDS)] for j in range(4))
                                        + f" item{i}\n").encode() for i in range(20)}  # 20 BM25 keyword hits
        atlas = self._atlas({**files, **extra}, encoder=_SynonymEncoder(dim=64))
        state = atlas.head().payload
        query = "car motor fix"
        vecs = np.asarray(atlas.encoder.encode_queries([query]), dtype=np.float32)

        def run(k: int, hybrid: bool = True, **kw):
            okw = {**self._orient_kw(), **kw}
            return atlas._evidence_once(query, [], vecs, state, k=k, hybrid_bm25=hybrid, folder_diversity=False,
                                        max_per_source=None, residual=False, orient_kw=okw)

        return atlas, state, query, run

    def test_zero_overlap_bridge_slot_gates_by_role_and_floor(self) -> None:
        atlas, state, query, run = self._bridge_world({"bridge/manual.txt": b"automobile engine repair\n"})
        bm = atlas._bm25_for(state)
        pos = {state.pointers[int(u)].source_id: i for i, u in enumerate(state.active_ids)}
        self.assertEqual(len(bm.top(query, 100)), 20)
        self.assertFalse(bm.overlaps(pos["bridge/manual.txt"], bm.query_tids(query)))
        dense = state.z_matrix @ state.center_vector(atlas.encoder.encode_queries([query])[0])
        self.assertEqual(int(dense.argmax()), pos["bridge/manual.txt"])  # top dense unit, zero lexical overlap
        srcs = [p.source_id for p in run(3).pointers]
        self.assertEqual(len(srcs), 3)
        self.assertIn("bridge/manual.txt", srcs)  # survives top-k against 20 keyword hits
        from atlas import engine

        with mock.patch.object(engine, "_BRIDGE_SLOTS", 0):  # counterfactual: keyword fusion buries it
            self.assertNotIn("bridge/manual.txt", [p.source_id for p in run(3).pointers])
        self.assertNotIn("bridge/manual.txt", [p.source_id for p in run(3, steps=0).pointers])  # graph-free: unused
        (one,) = run(1).pointers  # k=1: the facet winner first, no bridge slot, no crash
        self.assertTrue(one.source_id.startswith("kw/"))
        # Role-split gate on one zero-overlap, graph-reached unit whose dense cosine clears the seed floor but
        # sits below 0.75 of the facet's top dense cosine.
        weak = b"automobile engine lunar harbor crane river forest violin\n"
        atlas2, state2, _, run2 = self._bridge_world({"noise/weak.txt": weak, "other/far.txt": b"motor bulletin\n"})
        bm2 = atlas2._bm25_for(state2)
        p2 = {state2.pointers[int(u)].source_id: i for i, u in enumerate(state2.active_ids)}
        self.assertFalse(bm2.overlaps(p2["noise/weak.txt"], bm2.query_tids(query)))
        vq = atlas2.encoder.encode_queries([query])[0]
        d2 = state2.z_matrix @ state2.center_vector(vq)
        d_weak = float(d2[p2["noise/weak.txt"]])
        self.assertGreaterEqual(d_weak, self._orient_kw()["empty_seed_floor"])
        self.assertLess(d_weak, 0.75 * float(d2.max()))

        def lane_entry(**okw):
            b = atlas2._orient_once(query, vq, state2, k=40, max_per_source=None, sha_index=bm2,
                                    **{**self._orient_kw(), **okw})
            return next((r, s_ / max(b.pointer_scores)) for p, r, s_ in zip(b.pointers, b.pointer_roles,
                                                                           b.pointer_scores)
                        if p.source_id == "noise/weak.txt")

        def roles_of(res):
            return dict(zip((p.source_id for p in res.pointers), res.pointer_roles))

        # (1) a diffused non-seed bridge (role "bridge", rank >= 0.50 * top, dense >= floor) is admitted
        role, rel_rank = lane_entry()
        self.assertEqual(role, "bridge")
        self.assertGreaterEqual(rel_rank, 0.50)
        res = run2(3)
        self.assertEqual(len(res.pointers), 3)
        self.assertEqual(roles_of(res).get("noise/weak.txt"), "bridge")
        with mock.patch.object(engine, "_BRIDGE_SLOTS", 0):  # it arrives through the bridge slot, not fill
            self.assertNotIn("noise/weak.txt", roles_of(run2(3)))
        with mock.patch.object(engine, "_BRIDGE_DIFFUSED_REL", rel_rank + 0.01):  # the rank gate is live
            self.assertNotIn("noise/weak.txt", roles_of(run2(3)))
        # (2) the same unit as a DIRECT non-bridge with a top graph rank score is still rejected: the dense
        # 0.75 * top_d gate is independent of graph rank
        real2 = atlas2._orient_once
        boosted_seen: list[bool] = []

        def boosted_direct(text, *a, **kw):
            out = real2(text, *a, **kw)
            top = max(out.pointer_scores)
            is_weak = [p.source_id == "noise/weak.txt" for p in out.pointers]
            boosted_seen.append(any(is_weak))
            return replace(out, pointer_roles=tuple("direct" if w else r for w, r in zip(is_weak, out.pointer_roles)),
                           pointer_scores=tuple(top if w else s_ for w, s_ in zip(is_weak, out.pointer_scores)))

        with mock.patch.object(atlas2, "_orient_once", boosted_direct):
            out = run2(3)
            self.assertNotIn("noise/weak.txt", roles_of(out))
            self.assertTrue(boosted_seen[-1])  # it was in the lane with role "direct" and graph rank == top
            self.assertTrue(all(p.source_id.startswith("kw/") for p in out.pointers))
            with mock.patch.object(engine, "_BRIDGE_REL", 0.0):  # counterfactual: only the 0.75 gate rejects it
                self.assertEqual(roles_of(run2(3)).get("noise/weak.txt"), "direct")
        # (3) a role "bridge" unit whose dense cosine is below the seed floor is rejected (noise below floor)
        hi, lo = d_weak + 0.005, d_weak - 0.005
        role_hi, rel_hi = lane_entry(empty_seed_floor=hi)
        self.assertEqual(role_hi, "bridge")
        self.assertGreaterEqual(rel_hi, 0.50)  # only the floor separates it from case (1)
        self.assertNotIn("noise/weak.txt", roles_of(run2(3, empty_seed_floor=hi)))
        self.assertEqual(roles_of(run2(3, empty_seed_floor=lo)).get("noise/weak.txt"), "bridge")

    def test_bridge_overlap_uses_full_postings_not_truncated_bm25(self) -> None:
        files = {f"kw/doc{i:02d}.txt": f"car motor fix bulletin item{i}\n".encode() for i in range(45)}
        files["deep/long.txt"] = ("car " + " ".join(_BG_WORDS) + " extra words padding here\n").encode()
        files["zero/none.txt"] = b"automobile engine repair\n"
        atlas = self._atlas(files, encoder=_SynonymEncoder(dim=64))
        state = atlas.head().payload
        bm = atlas._bm25_for(state)
        pos = {state.pointers[int(u)].source_id: i for i, u in enumerate(state.active_ids)}
        query = "car motor fix"
        tids = bm.query_tids(query)
        top40 = {state.pointers[u].source_id for u in bm.top(query, 40)}
        self.assertNotIn("deep/long.txt", top40)  # below the truncated BM25 cutoff...
        self.assertTrue(bm.overlaps(pos["deep/long.txt"], tids))  # ...but it DOES share a query term
        self.assertFalse(bm.overlaps(pos["zero/none.txt"], tids))
        self.assertFalse(bm.overlaps(pos["deep/long.txt"], bm.query_tids("zzqx unknownword")))
        for sid, i in pos.items():  # exact agreement with the persisted token ids
            uid = int(state.active_ids[i])
            toks = {int(t) for t in state.tok_tid[int(state.tok_off[uid]): int(state.tok_off[uid + 1])]}
            self.assertEqual(bm.overlaps(i, tids), bool(toks & tids), sid)

    def test_pointer_first_layout_line_spans_and_legacy_byte_fallback(self) -> None:
        atlas = self._atlas(FILES)
        out = OrientServer(atlas, evidence_set=True, tail_sources=2).call_orient(
            {"query": "refund policy thirty days", "k": 1}
        )
        sc = out["structuredContent"]
        keys = list(sc)
        self.assertEqual(keys[:2], ["pointers", "additional_sources"])
        self.assertLess(keys.index("additional_sources"), keys.index("warnings"))
        pointer = sc["pointers"][0]
        self.assertGreater(pointer["line_start"], 0)
        self.assertGreaterEqual(pointer["line_end"], pointer["line_start"])
        lines = out["content"][0]["text"].splitlines()
        self.assertIn(
            f"{pointer['source_id']}:{pointer['line_start']}-{pointer['line_end']}", lines[0]
        )
        self.assertTrue(lines[1].startswith("additional_sources=["))
        self.assertGreater(
            next(i for i, line in enumerate(lines) if "hash-pinned candidate span(s) above" in line), 1
        )

        for line_start, line_end in ((0, 0), (5, 2)):
            with self.subTest(line_start=line_start, line_end=line_end):
                legacy = self._atlas(FILES)
                legacy.snapshot._p_lstart[:] = line_start
                legacy.snapshot._p_lend[:] = line_end
                legacy_out = OrientServer(legacy).call_orient({"query": "refund policy", "k": 2})
                self.assertTrue(legacy_out["structuredContent"]["pointers"])
                for p in legacy_out["structuredContent"]["pointers"]:
                    self.assertNotIn("line_start", p)
                    self.assertNotIn("line_end", p)
                    self.assertIn("byte_start", p)
                    self.assertIn("sha256", p)
                self.assertIn(":bytes=[", legacy_out["content"][0]["text"].splitlines()[0])

    def test_fresh_and_edited_line_spans_survive_corpus_directory_removal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus"
            corpus.mkdir()
            fresh = b"Fresh quasarbridge orientation note.\nSecond fresh line with details.\n"
            edited_v1 = b"Old zephyrlink policy line.\n"
            edited_v2 = b"New zephyrlink policy line.\nReplacement second line.\nReplacement third line.\n"
            (corpus / "fresh.txt").write_bytes(fresh)
            (corpus / "edited.txt").write_bytes(edited_v1)
            enc = HashingEncoder(dim=64, seed=11116)
            atlas = Atlas(encoder=enc)
            atlas.maintain(
                add_or_edit_sources=[("fresh.txt", fresh), ("edited.txt", edited_v1)],
                rotate_epoch=True,
            )
            old_version = atlas.snapshot._pointer_at(atlas.snapshot.source_to_units["edited.txt"][0]).source_version
            (corpus / "edited.txt").write_bytes(edited_v2)
            atlas.maintain(add_or_edit_sources=[("edited.txt", edited_v2)])
            index = root / "index"
            atlas.save(index)

            shutil.rmtree(corpus)
            loaded = Atlas.load(index, encoder=enc)
            for query, source_id, expected_span in (
                ("fresh quasarbridge orientation", "fresh.txt", (1, 2)),
                ("new zephyrlink policy", "edited.txt", (1, 3)),
            ):
                with self.subTest(source_id=source_id):
                    out = OrientServer(loaded).call_orient({"query": query, "k": 2})
                    p = next(p for p in out["structuredContent"]["pointers"] if p["source_id"] == source_id)
                    self.assertEqual((p["line_start"], p["line_end"]), expected_span)
                    self.assertIn(f"{source_id}:1-{expected_span[1]}", out["content"][0]["text"])
                    if source_id == "edited.txt":
                        self.assertNotEqual(p["source_version"], old_version)

    def test_unchanged_pointer_receipt_after_incremental_maintain_is_accepted(self) -> None:
        atlas = self._atlas(FILES)  # v1
        atlas.maintain(add_or_edit_sources=[("alpha/notes.txt", b"Quarterly notes: zephyrlink moved again.\n")])
        q, src = "refund policy thirty days", "alpha/policy.txt"  # src is unchanged since v1
        eng = next(p for p in atlas.orient(q, k=3).pointers if p.source_id == src)
        self.assertEqual((atlas.snapshot.data_version, eng.data_version), (2, 1))
        for lean in (True, False):
            with self.subTest(lean=lean):
                srv = OrientServer(atlas, lean_mcp=lean)
                payload = (lambda o: _bl(o) if lean else o["structuredContent"])(srv.call_orient({"query": q, "k": 3}))
                p = next(p for p in payload["pointers"] if p["source_id"] == src)
                self.assertEqual((p["epoch_id"], p["data_version"]), (atlas.snapshot.epoch_id, 2))
                self.assertEqual((p["byte_start"], p["byte_end"], p["sha256"]), (eng.byte_start, eng.byte_end, eng.sha256))
                receipt = {k: p[k] for k in mcp_orient._RECEIPT_FIELDS} | {"chunk_sha256s": [p["sha256"]]}
                out = srv.call_orient({"query": q, "k": 3, "opened": [receipt]})
                self.assertFalse(out["isError"])
                again = _bl(out) if lean else out["structuredContent"]
                spans = {(x["source_id"], x["byte_start"], x["byte_end"]) for x in again["pointers"]}
                self.assertNotIn((src, eng.byte_start, eng.byte_end), spans)

    def test_structured_content_puts_navigation_first_and_keeps_custody(self) -> None:
        same = b"Refund policy: customers may request a refund within thirty days of purchase.\n"
        files = {f"copy{i}/policy.txt": same for i in range(4)}
        for year in (2023, 2024, 2025, 2026):
            files[f"acme/sec/10-K/{year}.txt"] = f"acme annual report refund reserves fiscal {year}\n".encode()
        atlas = self._atlas(files)
        out = OrientServer(atlas, evidence_set=True).call_orient({"query": "refund policy thirty days purchase", "k": 2})
        sc = out["structuredContent"]
        keys = list(sc)
        self.assertEqual(keys[:4], ["pointers", "orientation_text", "warnings", "unlisted_siblings"])
        self.assertEqual(sc["warnings"][-1], mcp_orient.ABSENCE_CLAUSE)
        res = atlas.orient("refund policy thirty days purchase", k=2, evidence_set=True, max_per_source=1,
                           hop2_quota=2, n_seeds=8).to_dict()
        self.assertEqual(sc["orientation_text"], res["orientation_text"])  # backward compatible, not renamed
        self.assertNotIn("orientation", sc)
        self.assertLess(keys.index("pointers"), keys.index("path_census"))
        self.assertNotIn("sufficiency_score", sc)  # uncalibrated score is not exposed to the planner
        for key in ("partial", "partial_flag", "atlas_version", "backend", "backend_wall_ms",
                    "route_ms", "orient_ms", "encode_ms", "epoch_id", "data_version", "pointer_scores",
                    "tier1_memory_status"):
            self.assertIn(key, sc)
        self.assertLess(keys.index("path_census"), keys.index("partial"))
        self.assertEqual(sc["atlas_version"], f"e{sc['epoch_id']}.v{sc['data_version']}")
        self.assertEqual(sc["backend"], "tier0")  # Commit 2: arm-neutral in every in-prompt payload
        self.assertEqual(sc["path_census"], res["path_census"])  # list of [prefix, count] pairs
        self.assertTrue(all(isinstance(pc, list) and len(pc) == 2 for pc in sc["path_census"]))
        if res.get("pointer_terms"):
            self.assertEqual(sc["pointer_terms"], res["pointer_terms"])
            self.assertLess(keys.index("pointers"), keys.index("pointer_terms"))
        else:
            self.assertNotIn("pointer_terms", sc)
        custody = ("source_id", "byte_start", "byte_end", "line_start", "line_end", "sha256", "epoch_id",
                   "data_version")
        self.assertTrue(any("sibling_sources" in p for p in sc["pointers"]))
        for i, p in enumerate(sc["pointers"]):
            for key in custody:
                self.assertIn(key, p)
            self.assertRegex(p["sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(all(p[x] not in (None, "", []) for x in ("sibling_sources", "why") if x in p))
            self.assertEqual(p.get("sibling_sources", []), sc["sibling_sources"][i])
            raw = files[p["source_id"]][p["byte_start"]:p["byte_end"]]  # captured pre-deletion bytes
            self.assertEqual(hashlib.sha256(raw).hexdigest(), p["sha256"])
        text = out["content"][0]["text"]
        self.assertEqual(text.count(mcp_orient.ABSENCE_CLAUSE), 1)
        # plain Tier-0 pointers stay byte-identical to Pointer.to_dict() (no optional clutter)
        plain = OrientServer(atlas).call_orient({"query": "acme annual report", "k": 2})["structuredContent"]
        expect = atlas.orient("acme annual report", k=2, max_per_source=1, hop2_quota=2, n_seeds=8).to_dict()["pointers"]
        self.assertEqual(plain["pointers"], expect)
        self.assertEqual(plain["warnings"][-1], mcp_orient.ABSENCE_CLAUSE)
        listed = lambda srv: srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})[  # noqa: E731
            "result"]["tools"][0]["description"]
        self.assertIn("subqueries", listed(OrientServer(atlas)))
        self.assertNotIn("subqueries", listed(OrientServer(atlas, sig_2hop=True)))
        self.assertIn("atlas_orient again", listed(OrientServer(atlas)))
        self.assertIn("offset=max(1, line_start-10) and limit=line_end-line_start+60", listed(OrientServer(atlas)))
        self.assertIn("pdf:page=N is zero-based (pdf:page=0 is the first page)", listed(OrientServer(atlas)))
        full_desc = listed(OrientServer(atlas))  # harness-agnostic, short-file full reads qualified
        self.assertIn("When line_start/line_end are present, read source_id with a bounded file-read tool "
                      "(offset=max(1, line_start-10) and limit=line_end-line_start+60) or bounded shell line slice "
                      "(one read per pointer; extend once if a table, list, or clause continues); otherwise use the "
                      "byte span with a byte-aware tool.", full_desc)
        self.assertIn("for short files known to be <= 250 lines, a single full-file read is fine", full_desc)
        self.assertNotIn("In Claude Code", full_desc)
        self.assertTrue(full_desc.endswith(mcp_orient.SUBQUERIES_HINT))


    def test_compact_payload_shrinks_and_preserves_custody(self) -> None:
        same = b"Refund policy: customers may request a refund within thirty days of purchase.\n"
        files = {f"copy{i}/policy.txt": same for i in range(4)}
        for year in (2023, 2024, 2025, 2026):
            files[f"acme/sec/10-K/{year}.txt"] = f"acme annual report refund reserves fiscal {year}\n".encode()
        atlas = self._atlas(files)
        kw = dict(evidence_set=True, tail_sources=2)
        call = {"query": "refund policy thirty days purchase", "k": 2}
        full_response = OrientServer(atlas, **kw).call_orient(call)
        compact_response = OrientServer(atlas, compact=True, **kw).call_orient(call)
        full = full_response["structuredContent"]
        compact = compact_response["structuredContent"]

        encoded = lambda value: len(json.dumps(value, separators=(",", ":")).encode("utf-8"))  # noqa: E731
        self.assertLessEqual(encoded(compact_response) * 2, encoded(full_response))
        self.assertLess(encoded(compact), encoded(full) * 0.75)
        self.assertEqual(set(compact), {
            "pointers", "additional_sources", "warnings", "atlas_version", "epoch_id", "data_version",
            "partial", "orient_ms", *_IDENTITY_KEYS,
        })
        self.assertEqual({key: compact[key] for key in _IDENTITY_KEYS}, _identity(atlas.head().payload))
        for key in ("orientation_text", "sibling_sources", "pointer_terms", "pointer_roles", "pointer_scores",
                    "pointer_dup_counts", "partial_flag", "path_census", "folder_counts", "unlisted_siblings",
                    "backend_wall_ms", "tier1_memory_status"):
            self.assertNotIn(key, compact)
        self.assertEqual(compact["warnings"][-1], mcp_orient.ABSENCE_CLAUSE)
        self.assertTrue(compact["additional_sources"])
        card_lines = compact_response["content"][0]["text"].splitlines()
        self.assertEqual(len(card_lines), len(compact["pointers"]) + 1)
        self.assertEqual(card_lines[-1], mcp_orient.ABSENCE_CLAUSE)
        self.assertNotIn(full["orientation_text"], compact_response["content"][0]["text"])
        for i, (line, pointer) in enumerate(zip(card_lines, compact["pointers"]), start=1):
            self.assertTrue(line.startswith(f"[{i}] {pointer['source_id']}:"))
            self.assertIn(f"sha={pointer['sha256'][:12]}...", line)
            if pointer.get("sibling_sources"):
                self.assertIn("(sibs: ", line)
        full_by_sha = {p["sha256"]: p for p in full["pointers"]}
        for pointer in compact["pointers"]:
            reference = full_by_sha[pointer["sha256"]]
            self.assertLessEqual(set(pointer), {
                "unit_id", "source_id", "source_version", "line_start", "line_end",
                "byte_start", "byte_end", "sha256", "epoch_id", "data_version", "why", "sibling_sources",
            })
            for key in ("unit_id", "source_id", "source_version", "byte_start", "byte_end",
                        "sha256", "epoch_id", "data_version"):
                self.assertEqual(pointer[key], reference[key])
            if "line_start" in reference:
                self.assertEqual((pointer["line_start"], pointer["line_end"]),
                                 (reference["line_start"], reference["line_end"]))
            if pointer.get("sibling_sources"):
                self.assertLessEqual(len(pointer["sibling_sources"]), 3)
        default = OrientServer(atlas, **kw).call_orient(call)["structuredContent"]
        self.assertEqual(set(default), set(full))
        self.assertEqual(default["pointers"], full["pointers"])
        self.assertIn("pointer_terms", default)


    def test_compact_empty_and_churn_payloads_keep_orientation_and_absence(self) -> None:
        empty = Atlas(encoder=HashingEncoder(dim=64))
        empty_response = OrientServer(empty, compact=True).call_orient({"query": "anything", "k": 2})
        abstained = empty_response["structuredContent"]
        self.assertEqual(abstained["pointers"], [])
        self.assertIn(abstained["orientation_text"], empty_response["content"][0]["text"])
        self.assertEqual(empty_response["content"][0]["text"].count(mcp_orient.ABSENCE_CLAUSE), 1)
        self.assertIn("orientation_text", abstained)
        self.assertIn(mcp_orient.ABSENCE_CLAUSE, abstained["warnings"])
        self.assertIn(mcp_orient.ABSENCE_CLAUSE, abstained["orientation_text"])

        atlas = self._atlas({"doc.txt": b"refund policy thirty days purchase\n"})
        churn = SimpleNamespace(partial=True, value=None, pin=atlas.head())
        with mock.patch.object(atlas._publication, "read", return_value=churn):
            aborted = OrientServer(atlas, compact=True).call_orient(
                {"query": "refund policy", "k": 2}
            )["structuredContent"]
        self.assertEqual(aborted["pointers"], [])
        self.assertTrue(aborted["partial"])
        self.assertIn("ORIENTATION_ABORTED", aborted["orientation_text"])
        self.assertIn("retry", aborted["orientation_text"])
        self.assertIn(mcp_orient.ABSENCE_CLAUSE, aborted["warnings"])

    def test_dedup_revisions_plumbing_and_tier1_rejection(self) -> None:
        atlas = self._atlas({"doc.txt": b"refund policy thirty days purchase\n"})
        calls: list[dict] = []
        real = atlas.orient

        def spy(query, **kw):
            calls.append(kw)
            return real(query, **kw)

        with mock.patch.object(atlas, "orient", side_effect=spy):
            OrientServer(atlas, dedup_revisions=True).call_orient({"query": "refund policy", "k": 1})
        self.assertTrue(calls[0]["dedup_revisions"])

        parser = mcp_orient._build_parser()
        defaults = parser.parse_args(["--index", "x"])
        self.assertFalse(defaults.dedup_revisions)
        self.assertFalse(defaults.compact)
        enabled = parser.parse_args(["--index", "x", "--dedup-revisions", "--compact"])
        self.assertTrue(enabled.dedup_revisions)
        self.assertTrue(enabled.compact)
        for argv in (
            ["--index", "x", "--dedup-revisions"],
            ["--index", "x", "--dedup-revisions", "--backend-factory", "m:f"],
        ):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                mcp_orient.main(argv)

    def test_proxy_rejects_dedup_revisions_before_transport(self) -> None:
        for extra in (
            ["--dedup-revisions"],
            ["--dedup-revisions", "--evidence-set", "--backend-factory", "m:f"],
        ):
            argv = ["--connect-tcp", "127.0.0.1:12345", *extra]
            with (
                self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()),
                mock.patch.object(mcp_orient.socket, "create_connection") as connect,
                self.assertRaises(SystemExit),
            ):
                mcp_orient.main(argv)
            connect.assert_not_called()

    def test_csr_tail_plumbing_is_opt_in_and_omitted_when_disabled(self) -> None:
        atlas = self._atlas({"doc.txt": b"refund policy thirty days purchase\n"})
        calls: list[dict] = []
        real = atlas.orient

        def spy(query, **kw):
            calls.append(kw)
            return real(query, **kw)

        with mock.patch.object(atlas, "orient", side_effect=spy):
            OrientServer(atlas, evidence_set=True, tail_sources=2).call_orient(
                {"query": "refund policy", "k": 1}
            )
            OrientServer(atlas, evidence_set=True, tail_sources=2, csr_tail=True).call_orient(
                {"query": "refund policy", "k": 1}
            )
        self.assertNotIn("csr_tail", calls[0])
        self.assertIs(calls[1]["csr_tail"], True)
        parser = mcp_orient._build_parser()
        self.assertFalse(parser.parse_args(["--index", "x"]).csr_tail)
        self.assertTrue(parser.parse_args([
            "--index", "x", "--evidence-set", "--tail-sources", "2", "--csr-tail",
        ]).csr_tail)

    def test_csr_tail_cli_rejects_invalid_combinations_with_exit_two(self) -> None:
        for argv in (
            ["--index", "x", "--csr-tail", "--tail-sources", "2"],
            ["--index", "x", "--csr-tail", "--evidence-set"],
            ["--index", "x", "--csr-tail", "--evidence-set", "--tail-sources", "0"],
            ["--index", "x", "--csr-tail", "--evidence-set", "--tail-sources", "2",
             "--backend-factory", "m:f"],
        ):
            stderr = io.StringIO()
            with self.subTest(argv=argv), contextlib.redirect_stderr(stderr) as _:
                with self.assertRaises(SystemExit) as raised:
                    mcp_orient.main(argv)
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("--csr-tail requires", stderr.getvalue())

    def test_proxy_rejects_csr_tail_before_transport(self) -> None:
        stderr = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr),
            mock.patch.object(mcp_orient.socket, "create_connection") as connect,
            self.assertRaises(SystemExit) as raised,
        ):
            mcp_orient.main(["--connect-tcp", "127.0.0.1:12345", "--csr-tail"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--csr-tail is a daemon startup option", stderr.getvalue())
        connect.assert_not_called()

    def test_csr_tail_reaches_engine_and_changes_additional_sources(self) -> None:
        enc = HashingEncoder(dim=64, seed=29)
        files = {"u00_anchor.txt": b"anchor_only bridge_token"}
        files.update({
            f"u{i:02d}.txt": f"background_{i} distinct filler record".encode()
            for i in range(1, 49)
        })
        files["u49_target.txt"] = b"bridge_token target_only"
        atlas = Atlas(AtlasSnapshot.build_from_sources(sorted(files.items()), enc, max_degree=0), enc)
        atlas.maintain(
            add_or_edit_sources=[("u50_added.txt", b"bridge_token added_only")],
            withdraw_sources=["u01.txt", "u02.txt"],
        )
        args = {"query": "anchor_only", "k": 1}
        plain = OrientServer(atlas, evidence_set=True, tail_sources=4).call_orient(args)
        csr = OrientServer(atlas, evidence_set=True, tail_sources=4, csr_tail=True).call_orient(args)
        self.assertFalse(plain["isError"])
        self.assertFalse(csr["isError"])
        plain_tail = plain["structuredContent"]["additional_sources"]
        csr_tail = csr["structuredContent"]["additional_sources"]
        self.assertEqual(plain_tail, ["u44.txt", "u49_target.txt", "u27.txt", "u50_added.txt"])
        self.assertEqual(csr_tail, ["u44.txt", "u49_target.txt", "u50_added.txt", "u27.txt"])
        self.assertNotEqual(csr_tail, plain_tail)


class OrientLockTests(unittest.TestCase):
    """Warm-daemon CPU inference serialization: one backend.orient at a time, bounded queue wait."""

    def _server(self, backend_cls, **kw) -> tuple[OrientServer, Any]:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(FILES.items()), withdraw_sources=[], rotate_epoch=True)
        backend = backend_cls(atlas)
        return OrientServer(atlas, backend=backend, **kw), backend

    def test_concurrent_calls_run_one_backend_at_a_time(self) -> None:
        class Counting(AtlasBackend):
            active = peak = calls = 0
            guard = threading.Lock()

            def orient(self, query, **kwargs):
                with self.guard:
                    type(self).active += 1
                    type(self).peak = max(type(self).peak, type(self).active)
                try:
                    __import__("time").sleep(0.03)
                    return super().orient(query, **kwargs)
                finally:
                    with self.guard:
                        type(self).active -= 1
                        type(self).calls += 1

        server, backend = self._server(Counting)
        outs: list = []
        threads = [threading.Thread(target=lambda i=i: outs.append(
            server.call_orient({"query": f"refund policy {i}", "k": 2}))) for i in range(5)]
        [t.start() for t in threads]
        [t.join(30) for t in threads]
        self.assertEqual(len(outs), 5)
        self.assertTrue(all(not o["isError"] for o in outs))
        self.assertEqual((Counting.peak, Counting.calls), (1, 5))
        self.assertFalse(server._orient_lock.locked())

    def test_queued_call_times_out_with_retryable_error(self) -> None:
        entered, release = threading.Event(), threading.Event()

        class Blocking(AtlasBackend):
            def orient(self, query, **kwargs):
                entered.set()
                release.wait(10)
                return super().orient(query, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            server, _ = self._server(Blocking, orient_wait_s=0.05, receipt_path=Path(tmp) / "r.jsonl", run_id="q")
            first: list = []
            t = threading.Thread(target=lambda: first.append(server.call_orient({"query": "refund policy", "k": 2})))
            t.start()
            self.assertTrue(entered.wait(10))
            busy = server.call_orient({"query": "zephyrlink gateway", "k": 2})
            self.assertEqual(busy, {"content": [{"type": "text", "text": mcp_orient.BUSY_TEXT}], "isError": True})
            self.assertEqual(server._call_index, 0)  # no receipt for the rejected call
            release.set()
            t.join(10)
            self.assertFalse(first[0]["isError"])
            self.assertEqual(server._call_index, 1)
            self.assertEqual(len((Path(tmp) / "r.jsonl").read_text(encoding="utf-8").splitlines()), 1)
            self.assertFalse(server.call_orient({"query": "refund policy", "k": 2})["isError"])
            reply = server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": "atlas_orient", "arguments": {"query": "refund", "k": 2}}})
            self.assertFalse(reply["result"]["isError"])

    def test_backend_exception_releases_lock(self) -> None:
        class Flaky(AtlasBackend):
            fail = True

            def orient(self, query, **kwargs):
                if type(self).fail:
                    type(self).fail = False
                    raise RuntimeError("backend exploded")
                return super().orient(query, **kwargs)

        server, _ = self._server(Flaky, orient_wait_s=0.05)
        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            reply = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                "name": "atlas_orient", "arguments": {"query": "refund policy", "k": 2}}})
        self.assertTrue(reply["result"]["isError"])
        self.assertEqual(reply["result"]["content"][0]["text"], "atlas_orient failed: internal error")
        self.assertIn("backend exploded", err_buf.getvalue())
        self.assertFalse(server._orient_lock.locked())
        self.assertFalse(server.call_orient({"query": "refund policy", "k": 2})["isError"])

    def test_initialize_instructions_and_missing_dependency_error(self) -> None:
        class MissingDep(AtlasBackend):
            exc: ImportError = ModuleNotFoundError("No module named 'torch'", name="torch", path="/secret/site.py")

            def orient(self, query, **kwargs):
                raise self.exc

        server, backend = self._server(MissingDep)
        init = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})["result"]
        self.assertIn("atlas_orient", init["instructions"])
        self.assertIn("corpus-relative", init["instructions"])
        self.assertIn("source_id", init["instructions"])
        self.assertIn("pdf:page=N", init["instructions"])

        def call(mid: int) -> dict:
            with contextlib.redirect_stderr(io.StringIO()):
                return server.handle({"jsonrpc": "2.0", "id": mid, "method": "tools/call", "params": {
                    "name": "atlas_orient", "arguments": {"query": "refund policy", "k": 2}}})["result"]

        reply = call(2)
        text = reply["content"][0]["text"]
        self.assertTrue(reply["isError"])
        self.assertIn("missing dependency (torch)", text)
        self.assertIn(".[semantic]", text)
        self.assertNotIn("Traceback", text)
        self.assertNotIn("/secret", text)
        self.assertFalse(server._orient_lock.locked())

        backend.exc = ImportError("boom", name="/secret/leak.py")  # path-valued name never reaches the wire
        reply = call(3)
        text = reply["content"][0]["text"]
        self.assertTrue(reply["isError"])
        self.assertIn("missing dependency (unknown module)", text)
        self.assertIn("check the server stderr", text)
        self.assertNotIn("/secret", text)
        self.assertNotIn(".[semantic]", text)
        self.assertFalse(server._orient_lock.locked())

        backend.exc = ModuleNotFoundError("No module named 'scipy.sparse'", name="scipy.sparse")
        text = call(4)["content"][0]["text"]
        self.assertIn("missing dependency (scipy); install core dependencies with pip install -e .", text)
        self.assertNotIn(".[semantic]", text)


class _TcpDaemonBase(unittest.TestCase):
    """Starts one warm `--serve-tcp` daemon per test with the subclass's startup FLAGS."""

    TOKEN = "t0ken-" + "x" * 24
    FLAGS: tuple[str, ...] = ("--evidence-set",)

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(FILES.items()), withdraw_sources=[], rotate_epoch=True)
        atlas.save(self.tmp / "idx")
        self.env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "ATLAS_MCP_TOKEN": self.TOKEN}
        self.errlog = open(self.tmp / "daemon.err", "wb")
        self.daemon = subprocess.Popen(
            [sys.executable, "-B", "-P", "-m", "atlas.mcp_orient", "--index", str(self.tmp / "idx"), "--encoder", "hash",
             *self.FLAGS, "--serve-tcp", "127.0.0.1:0"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errlog, cwd=REPO_ROOT, env=self.env,
            text=True, encoding="utf-8",
        )
        self.addCleanup(lambda: (self.daemon.kill(), self.daemon.wait(), self.daemon.stdin.close(),
                                 self.daemon.stdout.close(), self.errlog.close()))
        lines: queue.Queue = queue.Queue()
        threading.Thread(target=lambda: [lines.put(ln) for ln in self.daemon.stdout], daemon=True).start()
        ready = json.loads(lines.get(timeout=90))
        self.ready = ready
        self.assertTrue(ready["ready"])
        self.assertEqual(ready["host"], "127.0.0.1")
        self.assertGreater(ready["warm_startup_ms"], 0)
        # generation binding: the daemon reports the in-memory digest of the exact snapshot it loaded
        self.assertEqual(ready["snapshot_sha256"], mcp_orient.snapshot_content_digest(atlas.snapshot))
        # ...and the exact manifest bytes that load was parsed from (A->B->A swaps stay detectable)
        self.assertEqual(ready["loaded_manifest_sha256"],
                         hashlib.sha256((self.tmp / "idx" / "manifest.json").read_bytes()).hexdigest())
        self.assertEqual((ready["epoch_id"], ready["data_version"]),
                         (atlas.snapshot.epoch_id, atlas.snapshot.data_version))
        self.port = ready["port"]

    def _proxy(self, token: str | None, wrapper: bool = False) -> subprocess.Popen:
        script = str(REPO_ROOT / "atlas" / "mcp_orient.py")
        env = {k: v for k, v in self.env.items() if k != "ATLAS_MCP_TOKEN"}
        if token is not None:
            env["ATLAS_MCP_TOKEN"] = token
        addr = f"127.0.0.1:{self.port}"
        if wrapper:  # runs the script by path, then reports which heavy modules got imported
            code = ("import runpy,sys\nscript,addr=sys.argv[1:3]\nsys.argv=[script,'--connect-tcp',addr]\n"
                    "try:\n runpy.run_path(script,run_name='__main__')\nexcept SystemExit:\n pass\n"
                    "sys.stderr.write('MODS:'+','.join(m for m in ('numpy','torch','atlas') if m in sys.modules)+'|')\n")
            cmd = [sys.executable, "-B", "-P", "-c", code, script, addr]
        else:
            cmd = [sys.executable, "-B", "-P", script, "--connect-tcp", addr]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=env, text=True, encoding="utf-8", cwd=self.tmp)
        self.addCleanup(lambda: (proc.kill(), proc.wait(), proc.stdin.close(), proc.stdout.close(), proc.stderr.close()))
        return proc

    def _session(self, proc: subprocess.Popen, *calls: dict) -> list[dict]:
        """initialize + one tools/call per argument dict (default: one k=2 call), then a clean EOF."""
        calls = calls or ({"query": "refund within thirty days", "k": 2},)
        reqs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}]
        reqs += [{"jsonrpc": "2.0", "id": 2 + i, "method": "tools/call",
                  "params": {"name": "atlas_orient", "arguments": args}} for i, args in enumerate(calls)]
        replies = []
        for r in reqs:
            proc.stdin.write(json.dumps(r) + "\n")
            proc.stdin.flush()
            replies.append(json.loads(proc.stdout.readline()))
        proc.stdin.close()  # clean EOF
        return replies


class TcpDaemonTests(_TcpDaemonBase):

    def test_two_sessions_wrong_token_and_clean_eof(self) -> None:
        # wrong token: handshake refused and no RPC frame is ever served
        bad = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        data = b""
        try:  # the daemon may close with unread input pending: some OSes (macOS) then reset the socket
            bad.sendall(b'{"auth":"nope"}\n{"jsonrpc":"2.0","id":9,"method":"ping"}\n')
            while chunk := bad.recv(4096):
                data += chunk
        except (ConnectionResetError, BrokenPipeError):
            pass  # a reset is a refusal too; whatever arrived before it is still checked below
        finally:
            bad.close()
        self.assertNotIn(b'"ok"', data)
        self.assertNotIn(b'"id":9', data)
        wrong = self._proxy("not-the-token")
        self.assertEqual(wrong.wait(timeout=20), 3)
        missing = self._proxy(None)
        self.assertEqual(missing.wait(timeout=20), 2)

        for _ in range(2):  # two sequential client sessions share one warm daemon
            proc = self._proxy(self.TOKEN)
            init, call = self._session(proc)
            self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
            self.assertFalse(call["result"]["isError"])
            sc = call["result"]["structuredContent"]
            self.assertTrue(sc["pointers"])
            self.assertIn("backend_wall_ms", sc)
            self.assertEqual(proc.wait(timeout=20), 0)
            self.assertIsNone(self.daemon.poll())
        # daemon shuts down cleanly when its stdin closes
        self.daemon.stdin.close()
        self.assertEqual(self.daemon.wait(timeout=20), 0)

    def _auth_ok(self) -> bool:
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as s:
            s.sendall(json.dumps({"auth": self.TOKEN}).encode() + b"\n")
            try:
                return s.recv(64).startswith(b'{"auth":"ok"}')
            except OSError:
                return False

    def test_connection_semaphore_rejects_saturation_cleanly(self) -> None:
        import time

        held = [socket.create_connection(("127.0.0.1", self.port), timeout=10)
                for _ in range(mcp_orient.MAX_CONNECTIONS)]  # unauthenticated: each pins one slot
        try:
            extra = socket.create_connection(("127.0.0.1", self.port), timeout=10)
            t0 = time.monotonic()
            try:
                data = extra.recv(64)  # closed at accept: EOF (or reset), never a handshake reply
            except ConnectionResetError:
                data = b""
            extra.close()
            self.assertEqual(data, b"")
            self.assertLess(time.monotonic() - t0, mcp_orient.AUTH_TIMEOUT_S - 1.0)
        finally:
            for s in held:
                s.close()
        deadline = time.monotonic() + 10
        while not self._auth_ok():  # slots are released once held connections end
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.1)
        self.assertIsNone(self.daemon.poll())

    def test_proxy_imports_no_numpy_or_torch(self) -> None:
        proc = self._proxy(self.TOKEN, wrapper=True)
        proc.stdin.write('{"jsonrpc":"2.0","id":1,"method":"ping"}\n')
        proc.stdin.flush()
        self.assertEqual(json.loads(proc.stdout.readline())["result"], {})
        proc.stdin.close()
        self.assertEqual(proc.wait(timeout=20), 0)
        self.assertIn("MODS:|", proc.stderr.read())


class TcpEvidenceSig2HopDaemonTests(_TcpDaemonBase):
    FLAGS = ("--evidence-set", "--sig-2hop")  # formerly an argparse error; now a live serving mode

    def test_evidence_set_with_sig_2hop_starts_and_serves(self) -> None:
        proc = self._proxy(self.TOKEN)
        init, *calls = self._session(
            proc, {"query": "refund within thirty days", "k": 1},
            {"query": "refund within thirty days", "k": 2, "subqueries": ["zephyrlink gateway"]},
            {"query": "zephyrlink gateway handshake", "k": 3})
        self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
        for call, k in zip(calls, (1, 2, 3)):
            self.assertFalse(call["result"]["isError"], call)
            sc = call["result"]["structuredContent"]
            self.assertTrue(sc["pointers"])
            self.assertLessEqual(len(sc["pointers"]), k)
        self.assertTrue(calls[1]["result"]["structuredContent"]["subqueries_applied"])
        self.assertEqual(proc.wait(timeout=20), 0)
        self.daemon.stdin.close()
        self.assertEqual(self.daemon.wait(timeout=20), 0)


class TcpLexicalOnlyDaemonTests(_TcpDaemonBase):
    FLAGS = ("--evidence-set", "--bm25-only", "--compact", "--tail-sources", "2")

    def test_warm_bm25_only_daemon_serves_without_encoder_warmup(self) -> None:
        self.assertEqual(self.ready["backend"], "tier0_lexical")
        proc = self._proxy(self.TOKEN)
        init, hit, faceted, empty = self._session(
            proc,
            {"query": "refund policy gateway", "k": 1},
            {"query": "refund policy", "subqueries": ["zephyrlink gateway"], "k": 3},
            {"query": "no_such_token_anywhere", "k": 1},
        )
        self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(init["result"]["serverInfo"]["backend"], "tier0")  # Commit 2: arm-neutral
        for reply in (hit, faceted, empty):
            self.assertFalse(reply["result"]["isError"], reply)
        self.assertTrue(hit["result"]["structuredContent"]["pointers"])
        self.assertTrue(hit["result"]["structuredContent"]["additional_sources"])
        faceted_sources = {p["source_id"] for p in faceted["result"]["structuredContent"]["pointers"]}
        self.assertIn("alpha/policy.txt", faceted_sources)
        self.assertTrue(faceted_sources & {"alpha/notes.txt", "beta/code.py"})
        self.assertEqual(empty["result"]["structuredContent"]["pointers"], [])
        self.assertIn("orientation_text", empty["result"]["structuredContent"])
        self.assertEqual(proc.wait(timeout=20), 0)
        self.daemon.stdin.close()
        self.assertEqual(self.daemon.wait(timeout=20), 0)


class _FakeQwenHF:
    """Mocked transformers AutoTokenizer/AutoModel: deterministic bag-of-bytes states, zero real weights."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.model_paths: list[str] = []
        outer = self

        class Tok:
            padding_side, pad_token_id, eos_token_id, pad_token = "left", 0, 0, "<pad>"

            def __call__(self, batch, *, padding, truncation, max_length, return_tensors):
                import torch

                outer.texts.extend(batch)
                ids = [[b + 1 for b in t.encode("utf-8")][:max_length] for t in batch]
                width = max(len(i) for i in ids)
                tensor = torch.tensor([[0] * (width - len(i)) + i for i in ids])
                mask = torch.tensor([[0] * (width - len(i)) + [1] * len(i) for i in ids])

                class Batch(dict):
                    def to(self, _device):
                        return self

                return Batch(input_ids=tensor, attention_mask=mask)

        class Model:
            config = SimpleNamespace(hidden_size=1024, use_cache=False)

            def to(self, _device):
                return self

            def eval(self):
                return self

            def __call__(self, *, input_ids, attention_mask, use_cache=False):
                import torch

                hot = torch.nn.functional.one_hot(input_ids % 1024, 1024).float() * attention_mask[..., None]
                vec = hot.sum(dim=1) + 1e-3
                return SimpleNamespace(last_hidden_state=vec[:, None, :].expand(-1, input_ids.shape[1], -1))

        self._tok, self._model = Tok(), Model()

    def tok_from_pretrained(self, *_a, **_k):
        return self._tok

    def model_from_pretrained(self, path, **_k):
        self.model_paths.append(str(path))
        return self._model


class QwenProfileTests(unittest.TestCase):
    REV_A, REV_B = "a" * 40, "b" * 40

    def setUp(self) -> None:
        import transformers

        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.snaps = self.tmp / "hub" / "models--Qwen--Qwen3-Embedding-0.6B" / "snapshots"
        for rev in (self.REV_A, self.REV_B):
            (self.snaps / rev).mkdir(parents=True)
        self.hf = _FakeQwenHF()
        for patcher in (
            mock.patch.dict(os.environ, {}),
            mock.patch.object(transformers.AutoTokenizer, "from_pretrained", self.hf.tok_from_pretrained),
            mock.patch.object(transformers.AutoModel, "from_pretrained", self.hf.model_from_pretrained),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.corpus, self.idx = self.tmp / "corpus", self.tmp / "idx"
        for sid, data in FILES.items():
            (self.corpus / sid).parent.mkdir(parents=True, exist_ok=True)
            (self.corpus / sid).write_bytes(data)
        with mock.patch.object(atlas_main, "discover_default_qwen_embedding_snapshot",
                               return_value=self.snaps / self.REV_A), contextlib.redirect_stdout(io.StringIO()):
            atlas_main.main(["build", str(self.corpus), "--out", str(self.idx), "--encoder", "qwen", "--dim", "128"])
        shutil.rmtree(self.corpus)  # raw corpus gone: orient must never need it
        self.loads_after_build = len(self.hf.model_paths)
        self.manifest = json.loads((self.idx / "manifest.json").read_text(encoding="utf-8"))

    def _mcp(self, encoder: str, idx: Path | None = None) -> OrientServer:
        captured: list[OrientServer] = []
        fake_os = SimpleNamespace(dup=lambda fd: 3, dup2=lambda a, b: None, fdopen=lambda *a, **k: io.StringIO())
        with mock.patch.object(atlas_main, "discover_default_qwen_embedding_snapshot",
                               return_value=self.snaps / self.REV_B), \
                mock.patch.object(mcp_orient, "os", fake_os), \
                mock.patch.object(mcp_orient, "serve", lambda server, _in, _out: captured.append(server)), \
                mock.patch.object(sys, "stdout", sys.stdout), \
                mock.patch.object(sys, "stdin", SimpleNamespace(buffer=None)):
            mcp_orient.main(["--index", str(idx or self.idx), "--encoder", encoder])
        return captured[0]

    def test_build_id_pins_profile_revision_dim_pooling(self) -> None:
        self.assertEqual(self.manifest["dim"], 128)
        self.assertEqual(self.manifest["encoder_id"], f"qwen3-embedding-0.6b:v1:{self.REV_A}:d128:last_token")
        self.assertTrue(all(self.REV_A in p for p in self.hf.model_paths))

    def test_auto_and_qwen_reopen_manifest_revision_with_profile_prefix(self) -> None:
        for encoder in ("qwen", "auto"):
            with self.subTest(encoder=encoder):
                self.hf.texts.clear()
                server = self._mcp(encoder)
                self.assertEqual(server.atlas.snapshot.dim, 128)
                self.assertEqual(server.atlas.snapshot.encoder_id, self.manifest["encoder_id"])
                out = server.call_orient({"query": "refund within thirty days", "k": 3})["structuredContent"]
                self.assertTrue(self.hf.texts and all(t.startswith(atlas_main.QWEN_QUERY_PREFIX) for t in self.hf.texts))
                self.assertTrue(all(self.REV_A in p and self.REV_B not in p for p in self.hf.model_paths))
                self.assertTrue(out["pointers"])
                for p in out["pointers"]:
                    span = FILES[p["source_id"]][p["byte_start"]:p["byte_end"]]
                    self.assertEqual(hashlib.sha256(span).hexdigest(), p["sha256"])

    def _tampered(self, **changes) -> Path:
        idx = self.tmp / f"idx-{len(list(self.tmp.glob('idx-*')))}"
        shutil.copytree(self.idx, idx)
        meta = {**self.manifest, **changes}
        (idx / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
        return idx

    def test_fail_closed_before_model_load(self) -> None:
        good = self.manifest["encoder_id"]
        cases = {
            "unknown profile": self._tampered(encoder_id=good.replace(":v1:", ":v9:")),
            "unversioned": self._tampered(encoder_id=f"hf:Qwen--Qwen3-Embedding-0.6B@{self.REV_A[:12]}:d=128:pool=last_token"),
            "dim mismatch": self._tampered(dim=64),
            "missing revision": self._tampered(encoder_id=good.replace(self.REV_A, "c" * 40)),
        }
        for name, idx in cases.items():
            for encoder in ("qwen", "auto"):
                with self.subTest(case=name, encoder=encoder), self.assertRaises(SystemExit):
                    self._mcp(encoder, idx)
        self.assertEqual(len(self.hf.model_paths), self.loads_after_build)
        self.assertFalse(any(p for p in self.hf.model_paths if "c" * 40 in p))

    def test_strict_dim_tag_width_and_salient_refusal(self) -> None:
        import numpy as np
        from atlas import cli

        good = self.manifest["encoder_id"]
        for name, idx in {
            "float dim": self._tampered(dim=64.5),
            "bool dim": self._tampered(dim=True),
            "leading-zero tag": self._tampered(dim=64, encoder_id=good.replace(":d128:", ":d064:")),
        }.items():
            with self.subTest(case=name), self.assertRaises(SystemExit):
                self._mcp("qwen", idx)
        self.assertEqual(len(self.hf.model_paths), self.loads_after_build)
        enc = mock.Mock(model_id="m", dim=32)
        snap = SimpleNamespace(encoder_id="m", dim=32, _X=np.zeros((2, 64), dtype=np.float32))
        with self.assertRaises(ValueError):
            atlas_main.verify_snapshot_encoder(snap, enc)
        with mock.patch.object(atlas_main, "discover_default_qwen_embedding_snapshot",
                               return_value=self.snaps / self.REV_A), \
                self.assertRaises(SystemExit) as cm:
            cli.main(["orient", "refund", "--index", str(self.idx), "--salient"])
        self.assertIn("Qwen", str(cm.exception))


class McpDefaultsTests(unittest.TestCase):
    """Tier-0 MCP defaults: k=12, max_per_source=1, n_seeds=max(8, k), no sufficiency_score in the payload."""

    def _atlas(self) -> Atlas:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(FILES.items()), withdraw_sources=[], rotate_epoch=True)
        return atlas

    def test_cli_defaults_and_explicit_overrides(self) -> None:
        args = mcp_orient._build_parser().parse_args(["--index", "x"])
        self.assertEqual((args.default_k, args.max_per_source), (12, 1))
        args = mcp_orient._build_parser().parse_args(["--index", "x", "--default-k", "5", "--max-per-source", "3"])
        self.assertEqual((args.default_k, args.max_per_source), (5, 3))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            mcp_orient.main(["--index", "x", "--max-per-source", "-1"])

    def test_backend_receives_new_defaults_and_seed_floor(self) -> None:
        atlas = self._atlas()
        calls: list[dict] = []
        real = atlas.orient

        def spy(query, **kw):
            calls.append(kw)
            return real(query, **kw)

        with mock.patch.object(atlas, "orient", side_effect=spy):
            server = OrientServer(atlas)
            self.assertEqual((server.default_k, server.max_per_source), (12, 1))
            server.call_orient({"query": "refund policy"})
            server.call_orient({"query": "refund policy", "k": 2})
            OrientServer(atlas, 20, max_per_source=0).call_orient({"query": "refund policy"})
        got = [(c["k"], c["n_seeds"], c["max_per_source"]) for c in calls]
        self.assertEqual(got, [(12, 12, 1), (2, 8, 1), (20, 20, 0)])

    def test_impact_listing_and_dispatch(self) -> None:
        atlas = self._atlas()
        ptr = atlas.orient("refund policy", k=1).pointers[0]
        receipt = {key: getattr(ptr, key) for key in mcp_orient._RECEIPT_FIELDS}
        receipt.update(byte_start=float(ptr.byte_start), chunk_sha256s=[ptr.sha256])
        args = dict(query="gateway", opened=[receipt], follow_id=0.0)
        frame = dict(jsonrpc="2.0", id=1, method="tools/call",
                     params=dict(name=mcp_orient.TOOL, arguments=args))

        def properties(server):
            listing = server.handle(dict(jsonrpc="2.0", id=2, method="tools/list"))
            return listing["result"]["tools"][0]["inputSchema"]["properties"]

        for lean in (False, True):
            srv = OrientServer(atlas, lean_mcp=lean, evidence_set=True, hybrid_bm25=True,
                               fusion_mode="bounded_rrf" if lean else "rrf")
            props = properties(srv)
            self.assertFalse(props["opened"]["items"]["additionalProperties"])
            self.assertEqual(props["opened"]["maxItems"], 16)
            self.assertIn("follow_id", props)
            with mock.patch.object(atlas, "orient", wraps=atlas.orient) as call:
                self.assertFalse(srv.call_orient(args)["isError"])
                self.assertIs(type(call.call_args.kwargs["follow_id"]), int)
                self.assertIs(type(call.call_args.kwargs["opened"][0]["byte_start"]), int)
                self.assertFalse(srv.handle(frame)["result"]["isError"])
                out = io.StringIO()
                mcp_orient.serve(srv, [json.dumps(frame)], out)
                self.assertFalse(json.loads(out.getvalue())["result"]["isError"])
                srv.call_orient(dict(query="gateway", opened=None, follow_id=None))
                self.assertTrue({"opened", "follow_id"}.isdisjoint(call.call_args.kwargs))
            tier = _MockTier1Backend(atlas, _MockNativeReader())
            tmp = self.enterContext(tempfile.TemporaryDirectory())
            custom = OrientServer(atlas, backend=tier, lean_mcp=lean, receipt_path=Path(tmp) / "r.jsonl")
            self.assertTrue({"opened", "follow_id"}.isdisjoint(properties(custom)))
            self.assertEqual(custom.handle(frame)["error"]["code"], -32602)
            tier.supports_impact_orient = "false"
            self.assertTrue({"opened", "follow_id"}.isdisjoint(properties(custom)))
            self.assertEqual(custom.handle(frame)["error"]["code"], -32602)
            with self.assertRaises(mcp_orient.RpcError):
                custom.call_orient(args)
            tier.supports_impact_orient = True
            self.assertEqual(properties(custom)["opened"], props["opened"])

    def test_impact_invalid_arguments_scrubbed(self) -> None:
        srv = OrientServer(self._atlas())
        r = dict(source_id="private-marker", byte_start=0, byte_end=1, sha256="a" * 64,
                 epoch_id=0, data_version=0)
        bad = [dict(opened=[r], follow_id=f) for f in (True, False, -1, 1, 0.5, "", "missing")]
        bad.extend([dict(follow_id=0), dict(opened=[r] * 17), dict(opened=[{}]), dict(opened=[r])])
        for patch in (dict(extra=True), dict(byte_start=False), dict(byte_end=0), dict(epoch_id=-1),
                      dict(data_version=1.1), dict(sha256="A" * 64), dict(source_id=" "),
                      dict(chunk_sha256s=[]), dict(chunk_sha256s=None), dict(chunk_sha256s=["bad"])):
            bad.append(dict(opened=[{**r, **patch}]))
        for fields in bad:
            reply = srv.handle(dict(jsonrpc="2.0", id=1, method="tools/call",
                                    params=dict(name=mcp_orient.TOOL, arguments=dict(query="q", **fields))))
            self.assertEqual(reply["error"]["code"], -32602)
            self.assertNotIn("private-marker", str(reply))

    def test_tier1_signature_unchanged(self) -> None:
        atlas = self._atlas()
        seen: list[dict] = []

        class Strict(_MockTier1Backend):  # rejects any kwarg beyond the 4-kwarg Tier-1 contract
            def orient(self, query, *, k, hop2_quota, max_per_source):
                seen.append({"k": k, "hop2_quota": hop2_quota, "max_per_source": max_per_source})
                return super().orient(query, k=k, hop2_quota=hop2_quota, max_per_source=max_per_source)

        with tempfile.TemporaryDirectory() as tmp:
            server = OrientServer(atlas, backend=Strict(atlas, _MockNativeReader()),
                                  receipt_path=Path(tmp) / "r.jsonl", run_id="defaults")
            out = server.call_orient({"query": "refund policy"})
        self.assertFalse(out["isError"])
        self.assertEqual(seen, [{"k": 12, "hop2_quota": 3, "max_per_source": 1}])

    def test_payload_drops_sufficiency_score_and_keeps_contract(self) -> None:
        atlas = self._atlas()
        server = OrientServer(atlas)
        out = server.call_orient({"query": "refund policy thirty days", "k": 2})
        sc, text = out["structuredContent"], out["content"][0]["text"]
        self.assertNotIn("sufficiency_score", sc)
        self.assertNotIn("sufficiency", text)
        for key in ("warnings", "orientation_text", "pointers", "partial", "partial_flag", "atlas_version",
                    "epoch_id", "data_version", "pointer_roles", "pointer_scores", "tier1_memory_status"):
            self.assertIn(key, sc)
        self.assertEqual(sc["warnings"][-1], mcp_orient.ABSENCE_CLAUSE)
        self.assertEqual(sc["partial"], sc["partial_flag"])
        custody = {"source_id", "byte_start", "byte_end", "line_start", "line_end", "sha256", "epoch_id",
                   "data_version"}
        for p in sc["pointers"]:
            self.assertTrue(custody <= set(p))
        tool = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"][0]
        self.assertEqual(tool["name"], mcp_orient.TOOL)
        # Commit 2: the default listing is SCHEMA plus this server's `k.default`, with MCP annotations.
        k_schema = {**mcp_orient.SCHEMA["properties"]["k"], "default": server.default_k}
        self.assertEqual(tool["inputSchema"], {**mcp_orient.SCHEMA,
                                               "properties": {**mcp_orient.SCHEMA["properties"], "k": k_schema}})
        self.assertEqual(tool["annotations"], mcp_orient.TOOL_ANNOTATIONS)
        self.assertEqual(sorted(tool["inputSchema"]["properties"]), ["follow_id", "k", "opened", "query", "subqueries"])
        self.assertEqual(tool["inputSchema"]["required"], ["query"])


class TailLiftAndLeanMcpTests(unittest.TestCase):
    """Covers tail_lift BM25F fusion, rare-anchor 2-hop, uncovered_terms, and zero-prescription MCP mode."""

    def _build_atlas(self, files: dict[str, bytes], *, tokenizer_version: int = 2) -> Atlas:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, raw in files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(raw)
            return Atlas.build_directory(root, encoder=HashingEncoder(dim=256), tokenizer_version=tokenizer_version)

    def _hot_atlas(self, terms: list[str], decoys: int = 0) -> Atlas:
        encoder = HashingEncoder(dim=64)

        def block(term: str) -> bytes:
            raw = (term + " " + "stable filler text for controlled chunking " * 40).encode()
            return raw[:1023].ljust(1023, b" ") + b"\n"

        sources = [("hot/long.md", b"".join(block(term) for term in terms))]
        sources.extend(
            (f"other/doc_{i:02d}.md", f"independent{i} unrelated background material.".encode())
            for i in range(decoys)
        )
        return Atlas(AtlasSnapshot.build_from_sources(sources, encoder), encoder)

    def _span_state(self, atlas: Atlas, spans: list[tuple[int, int]]):
        state = atlas.head().payload
        uids = [int(u) for u in state.active_ids if state.pointers[int(u)].source_id == "hot/long.md"]
        self.assertEqual(len(uids), len(spans))
        pointers = dict(state.pointers)
        for uid, (line_start, line_end) in zip(uids, spans):
            pointers[uid] = replace(pointers[uid], line_start=line_start, line_end=line_end)
        return replace(state, pointers=pointers), uids

    def _hot_bands(
        self, state, uids: list[int], scores: list[float], query: str, *, collapsed_groups=(), bm25_enabled=True,
    ):
        import numpy as np
        from atlas.engine import _BinaryBM25, _pointer_line_facts

        bm25 = _BinaryBM25(state)
        lane_scores = np.zeros(state.n_active, dtype=np.float64)
        for uid, score in zip(uids, scores):
            lane_scores[int(state.id_to_pos[uid])] = score
        primary_pos = int(state.id_to_pos[uids[0]])
        bands, _ = _pointer_line_facts(
            state, (state.pointers[uids[0]],), (primary_pos,), lane_scores, bm25.sha_group,
            collapsed_groups=set(collapsed_groups), query=query, bm25=bm25 if bm25_enabled else None,
        )
        return bands[0], bm25

    def test_tail_lift_recovers_rare_2hop_and_one_line_flip_and_withdrawal(self) -> None:
        files: dict[str, bytes] = {
            f"decoys/note_{i:02d}.md": (
                f"Subsystem{i:02d} settlement throughput benchmark record alpha_group_{i % 5} topic_{i * 7}.\n"
            ).encode()
            for i in range(25)
        }
        files["registry/alpha.md"] = b"Project AlphaX9 routes all traffic through BridgeKestrel9.\n"
        files["rules/kestrel.md"] = b"Engine BridgeKestrel9 permits 750 units per minute.\n"
        common = "Scope: HeliosZeta pipeline telemetry, audit logs, TLS 1.3 encryption, and 90-day retention.\n" * 4
        files["rev/helios_2025.md"] = (common + "External exports for HeliosZeta are ALLOWED up to $5M.\n").encode()
        files["rev/helios_2026.md"] = (common + "External exports for HeliosZeta are PROHIBITED ($0).\n").encode()
        atlas = self._build_atlas(files)

        # Hop-2 mechanism in isolation: the Cad21 set-cover fill (default on) is a separate selector.
        res_no2 = atlas.orient(
            "What settlement throughput applies to Project AlphaX9?",
            k=4, steps=0, evidence_set=True, hybrid_bm25=True, sig_2hop=False, max_per_source=1, fusion_mode="tail_lift",
            diversify_cad21=False,
        )
        res2 = atlas.orient(
            "What settlement throughput applies to Project AlphaX9?",
            k=4, steps=0, evidence_set=True, hybrid_bm25=True, sig_2hop=True, max_per_source=1, fusion_mode="tail_lift",
            diversify_cad21=False,
        )
        self.assertIn("registry/alpha.md", {p.source_id for p in res2.pointers})
        self.assertIn("rules/kestrel.md", {p.source_id for p in res2.pointers})
        role_map = {p.source_id: r for p, r in zip(res2.pointers, res2.pointer_roles)}
        self.assertEqual(role_map["rules/kestrel.md"], "hop2")
        self.assertNotIn("rules/kestrel.md", {p.source_id for p in res_no2.pointers})

        # Empty-facet safety under tail_lift (must never raise IndexError)
        res_empty_f = atlas.orient(
            "zzzznonexistenttoken999",
            subqueries=["HeliosZeta"],
            k=4, evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift",
        )
        self.assertIn("rev/helios_2026.md", {p.source_id for p in res_empty_f.pointers})

        res_flip = atlas.orient(
            "Are external exports allowed for HeliosZeta?",
            k=6, evidence_set=True, hybrid_bm25=True, sig_2hop=True, dedup_revisions=True,
            max_per_source=2, fusion_mode="tail_lift",
        )
        srcs_f = {p.source_id for p in res_flip.pointers}
        self.assertIn("rev/helios_2025.md", srcs_f)
        self.assertIn("rev/helios_2026.md", srcs_f)

        atlas.maintain(withdraw_sources=["rules/kestrel.md"])
        res_wd = atlas.orient(
            "BridgeKestrel9 Project AlphaX9 token=sk-live-deadbeef1234567890",
            k=6, evidence_set=True, hybrid_bm25=True, sig_2hop=True, max_per_source=2, fusion_mode="tail_lift",
        )
        self.assertNotIn("rules/kestrel.md", {p.source_id for p in res_wd.pointers})
        for u in res_wd.uncovered_terms:
            self.assertNotIn("rules/kestrel.md", u.get("top_sources", ()))
            self.assertFalse(str(u["term"]).startswith(("sk", "deadbeef")))
        # Embedded credential-bearing path must also be filtered from diagnostics
        from atlas.engine import _secret_like_path, _scrub_secret_spans
        self.assertFalse(_secret_like_path("datadog/sec/10-K/2026-02-18_0001628280-26-008819.pdf.txt"))
        self.assertFalse(_secret_like_path("docs/troubleshooting_guide.md"))
        self.assertTrue(_secret_like_path("notes/report_sk-live-example.md"))
        self.assertTrue(_secret_like_path("private_sk-live/LICENSE"))
        self.assertNotIn("sk-live", _scrub_secret_spans("check token=sk-live-example now"))

        # Exact-SHA group admitted by rare-term reserve must not also admit its canonical alias
        shared_body = b"Shared billing ledger entry for cobalt cluster nine.\n"
        atlas_sha = self._build_atlas({
            "z_canonical/ledger.md": shared_body,
            "a_alias/PathOnlyZircon77.md": shared_body,
            "notes/other.md": b"General architecture overview.\n",
        })
        res_sha = atlas_sha.orient(
            "PathOnlyZircon77 cobalt ledger",
            k=4, evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift", max_per_source=2,
        )
        shas = [p.sha256 for p in res_sha.pointers]
        self.assertEqual(len(shas), len(set(shas)), f"Duplicate SHA returned: {[p.source_id for p in res_sha.pointers]}")
        tail_res = atlas_sha.orient(
            "General architecture overview", k=1, evidence_set=True, hybrid_bm25=True,
            fusion_mode="tail_lift", max_per_source=2, tail_sources=3,
        )
        self.assertFalse({
            "z_canonical/ledger.md", "a_alias/PathOnlyZircon77.md",
        }.issubset(set(tail_res.candidate_tail)))
        # Plain orient() must also carry pin-consistent active_source_count
        res_plain = atlas_sha.orient("cobalt ledger", k=2, evidence_set=False)
        self.assertEqual(res_plain.active_source_count, 3)

    def test_v3c_natural_splitter_protection_and_explicit_precedence(self) -> None:
        from atlas.engine import _split_natural_subqueries as split

        url_query = "Inspect https://example.com/path. Check next sentence describing regional backup retention policies across secure archives"
        self.assertEqual(split(url_query), [
            "Inspect https://example.com/path.",
            "Check next sentence describing regional backup retention policies across secure archives",
        ])
        no_split = [
            "Check U.S. East replication safeguards for regional encrypted database snapshots stored inside secure archives",
            "Check e.g. East replication safeguards for regional encrypted database snapshots stored inside secure archives",
            "Check v2.1 replication safeguards for regional encrypted database snapshots stored inside secure archives",
            "Check 10.5 replication safeguards for regional encrypted database snapshots stored inside secure archives",
            "Check C:\\dir\\file.py for regional encrypted database snapshot retention safeguards across secure archives",
            "Check \"C:\\ops\\Release 2. Backup\\plan.txt\" for regional encrypted database snapshot retention safeguards across archives",
            "Check \"C:\\ops\\primary archive vs secondary backup\\plan.txt\" for encrypted snapshots",
            "Check owner's regional backups near 'C:\\ops\\primary archive vs secondary backup\\plan.txt' for encrypted snapshots",
            "Inspect r\"C:\\ops\\primary archive vs secondary backup\\plan.txt\" for encrypted snapshots",
            "Inspect r'C:\\ops\\primary archive vs secondary backup\\plan.txt' for encrypted snapshots",
            "Inspect 'service owner's regional archive vs secondary backup' for encrypted database snapshots",
            "Inspect the quoted release note 'service owner's regional backup. Continue encrypted database snapshot retention checks' for archives",
            "Compare VS Code storage policy against regional encrypted database snapshot retention safeguards across archives",
            "Explain whether the quarterly backup retention policy applies to encrypted database snapshots stored in regional archives",
        ]
        for query in no_split:
            with self.subTest(no_split=query):
                self.assertEqual(split(query), [])
        self.assertEqual(split("Compare owner's regional archives vs tenant's encrypted database backups"), [
            "Compare owner's regional archives", "tenant's encrypted database backups",
        ])
        self.assertEqual(split("Compare 'service owner's 6\" archive retention policy' vs 'tenant's 12\" encrypted backup rules'"), [
            "Compare 'service owner's 6\" archive retention policy'", "'tenant's 12\" encrypted backup rules'",
        ])
        self.assertEqual(split('Compare 6" archive retention policy vs "tenant archives vs encrypted backup rules"'), [
            'Compare 6" archive retention policy', '"tenant archives vs encrypted backup rules"',
        ])
        for connector in ("vs.", "VS.", "versus", "vs"):
            query = f"Alpha storage policy {connector} Beta retention rules"
            with self.subTest(connector=connector):
                self.assertEqual(split(query), ["Alpha storage policy", "Beta retention rules"])
        sentences = [
            "Alpha storage policy protects regional archives.",
            "Beta retention rules govern encrypted snapshots.",
            "Gamma audit schedules preserve quarterly records.",
        ]
        self.assertEqual(split(" ".join(sentences)), [sentences[0], " ".join(sentences[1:])])
        self.assertLessEqual(len(split(" ".join(sentences))), 2)

        atlas = self._build_atlas({
            "docs/alpha.md": b"Alpha storage policy protects regional archives.\n",
            "docs/beta.md": b"Beta retention rules govern encrypted snapshots.\n",
        })
        query = " ".join(sentences[:2])
        with mock.patch.object(atlas.encoder, "encode_queries", wraps=atlas.encoder.encode_queries) as encode:
            atlas.orient(
                query, subqueries=[query], k=2, evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift",
            )
        self.assertEqual(encode.call_args.args[0], [query])

    def test_v3c_inferred_facets_isolation_and_whole_query_abstention(self) -> None:
        import numpy as np
        from atlas.engine import _EnginePinState, _pointer_provenance, _split_natural_subqueries

        atlas = self._build_atlas({
            "docs/cobalt.md": b"Cobalt storage policy protects regional archives with verified retention controls.\n",
            "docs/other.md": b"Independent deployment notes describe ordinary scheduling.\n",
        })
        query = "Cobalt storage policy protects regional archives. Missing zephyr rules govern encrypted snapshots."
        self.assertEqual(len(_split_natural_subqueries(query)), 2)
        real_encode = atlas.encoder.encode_queries
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        real_scores = bm25.scores_bm25f
        real_center = state.center_vector
        inferred = set(_split_natural_subqueries(query))

        def center_vector(pin_state, vector):
            if not np.any(vector):
                return np.zeros_like(np.asarray(vector, dtype=np.float32))
            return real_center(vector)

        def strong_whole(texts):
            whole = np.asarray(real_encode([texts[0]])[0], dtype=np.float32)
            return np.asarray([whole, *(np.zeros_like(whole) for _ in texts[1:])])

        def strong_scores(text, *args, **kwargs):
            if text in inferred:
                return np.zeros(state.n_active, dtype=np.float64)
            return real_scores(text, *args, **kwargs)

        with mock.patch.object(atlas.encoder, "encode_queries", side_effect=strong_whole) as encode, \
                mock.patch.object(_EnginePinState, "center_vector", new=center_vector), \
                mock.patch.object(atlas, "_bm25_for", return_value=bm25), \
                mock.patch.object(bm25, "scores_bm25f", side_effect=strong_scores), \
                mock.patch.object(atlas, "_orient_once", wraps=atlas._orient_once) as once, \
                mock.patch("atlas.engine._pointer_provenance", wraps=_pointer_provenance) as provenance:
            strong = atlas.orient(
                query, k=3, evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift", empty_seed_floor=0.0,
            )
        self.assertEqual(once.call_count, 1)
        self.assertEqual(provenance.call_args.kwargs["query_text"], query)
        self.assertEqual(len(encode.call_args.args[0]), 3)
        self.assertIn("evidence_set facets=1", strong.orientation_text)
        self.assertTrue(strong.pointers)
        self.assertFalse({"LOW_CONFIDENCE", "PARTIAL_FRONTIER", "UNCOVERED_FACET"} & set(strong.warnings))

        def zero_whole(texts):
            rows = np.asarray(real_encode(texts), dtype=np.float32)
            rows[0] = 0.0
            return rows

        def scores(text, *args, **kwargs):
            if text == query:
                return np.zeros(state.n_active, dtype=np.float64)
            return real_scores(text, *args, **kwargs)

        with mock.patch.object(atlas.encoder, "encode_queries", side_effect=zero_whole), \
                mock.patch.object(_EnginePinState, "center_vector", new=center_vector), \
                mock.patch.object(atlas, "_bm25_for", return_value=bm25), \
                mock.patch.object(bm25, "scores_bm25f", side_effect=scores), \
                mock.patch.object(atlas, "_orient_once", wraps=atlas._orient_once) as once:
            abstained = atlas.orient(
                query, k=3, evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift",
            )
        self.assertEqual(once.call_count, 1)
        self.assertEqual(abstained.pointers, ())
        self.assertEqual(abstained.sufficiency_score, 0.0)
        self.assertGreater(abstained.funnel.route_ms, 0.0)
        self.assertIn("UNCOVERED_FACET", abstained.warnings)

    def test_v3c_facet_prefix_shared_sha_secret_alias_ties_and_small_k(self) -> None:
        import numpy as np

        shared = b"Alpha shared policy protects regional archive retention.\n"
        atlas = self._build_atlas({
            "z_canonical/shared.md": shared,
            "a_alias/shared.md": shared,
            "private_sk-live/shared.md": shared,
            "beta/policy.md": b"Beta independent deployment controls encrypted snapshots.\n",
            "gamma/tie.md": b"Gamma tied backfill evidence.\n",
            "delta/tie.md": b"Delta tied backfill evidence.\n",
        })
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        query, sub = "Alpha shared policy", "Beta independent deployment"

        def controlled_scores(text):
            scores = np.zeros(state.n_active, dtype=np.float64)
            values = (
                {"shared.md": 100.0, "beta/policy.md": 90.0, "gamma/tie.md": 50.0, "delta/tie.md": 50.0}
                if text == query else
                {"shared.md": 1.0, "beta/policy.md": 100.0, "gamma/tie.md": 50.0, "delta/tie.md": 50.0}
            )
            for pos, uid_value in enumerate(state.active_ids):
                sid = state.pointers[int(uid_value)].source_id
                for suffix, value in values.items():
                    if sid.endswith(suffix):
                        scores[pos] = value
            return scores

        real_encode = atlas.encoder.encode_queries

        def zero_encode(texts):
            return np.zeros_like(np.asarray(real_encode(texts), dtype=np.float32))

        outputs = {}
        with mock.patch.object(atlas.encoder, "encode_queries", side_effect=zero_encode), \
                mock.patch.object(atlas, "_bm25_for", return_value=bm25), \
                mock.patch.object(bm25, "scores_bm25f", side_effect=controlled_scores):
            for k in (1, 2, 3):
                outputs[k] = atlas.orient(
                    query, subqueries=[sub], k=k, evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift",
                )
            repeated = atlas.orient(
                query, subqueries=[sub], k=3, evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift",
            )
        self.assertEqual([p.source_id for p in outputs[1].pointers], ["z_canonical/shared.md"])
        self.assertEqual([p.source_id for p in outputs[2].pointers], ["z_canonical/shared.md", "beta/policy.md"])
        self.assertEqual(
            [p.source_id for p in outputs[3].pointers],
            ["z_canonical/shared.md", "beta/policy.md", "gamma/tie.md"],
        )
        self.assertEqual(outputs[3].pointers, repeated.pointers)
        for result in outputs.values():
            self.assertEqual(len({p.sha256 for p in result.pointers}), len(result.pointers))
            self.assertFalse(any("sk-live" in p.source_id for p in result.pointers))
            self.assertFalse(any("sk-live" in s for siblings in result.sibling_sources for s in siblings))

    def test_v4a_inferred_comparison_facets_never_starve_hop2_reserve_at_k3(self) -> None:
        import numpy as np
        from atlas.engine import _EnginePinState, _split_auto_facets, _split_natural_subqueries

        files = {
            f"decoys/note_{i:02d}.md": (
                f"Subsystem{i:02d} settlement throughput benchmark record alpha_group_{i % 5} topic_{i * 7}."
            ).encode()
            for i in range(25)
        }
        files["registry/alpha.md"] = b"Project AlphaX9 routes all traffic through BridgeKestrel9.\n"
        files["rules/kestrel.md"] = b"Engine BridgeKestrel9 permits 750 units per minute.\n"
        files["clause_a/winner.md"] = b"Project AlphaX9 settlement throughput has unique cobalt routing evidence.\n"
        files["clause_b/winner.md"] = b"Regional archives preserve encrypted snapshots under quarterly retention.\n"
        atlas = self._build_atlas(files)
        query = (
            "What settlement throughput applies to Project AlphaX9 versus "
            "regional archives that preserve encrypted snapshots"
        )
        self.assertEqual(_split_auto_facets(query), [])
        clauses = _split_natural_subqueries(query)
        self.assertEqual(len(clauses), 2)  # a natural comparison: both clauses become inferred facets

        real_encode = atlas.encoder.encode_queries
        seed_vec = real_encode(["What settlement throughput applies to Project AlphaX9?"])[0]
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        real_scores = bm25.scores_bm25f
        real_center = state.center_vector
        lanes = {
            query: {"registry/alpha.md": 100.0},
            clauses[0]: {"clause_a/winner.md": 100.0},
            clauses[1]: {"clause_b/winner.md": 100.0},
        }

        def controlled_encode(texts):
            if texts[0] == query:
                return np.asarray([seed_vec, *(np.zeros_like(seed_vec) for _ in texts[1:])])
            return real_encode(texts)

        def controlled_scores(text, *args, **kwargs):
            if text in lanes:
                scores = np.zeros(state.n_active, dtype=np.float64)
                for pos, uid_value in enumerate(state.active_ids):
                    scores[pos] = lanes[text].get(state.pointers[int(uid_value)].source_id, 0.0)
                return scores
            return real_scores(text, *args, **kwargs)

        def center_vector(pin_state, vector):
            if not np.any(vector):
                return np.zeros_like(np.asarray(vector, dtype=np.float32))
            return real_center(vector)

        with mock.patch.object(atlas.encoder, "encode_queries", side_effect=controlled_encode), \
                mock.patch.object(_EnginePinState, "center_vector", new=center_vector), \
                mock.patch.object(atlas, "_bm25_for", return_value=bm25), \
                mock.patch.object(bm25, "scores_bm25f", side_effect=controlled_scores):
            result = atlas.orient(
                query, k=3, steps=0, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
                hop1_seeds=2, hop2_quota=1, sig_terms=8, max_per_source=1, fusion_mode="tail_lift",
                diversify_cad21=False,
            )
        roles = dict(zip((p.source_id for p in result.pointers), result.pointer_roles))
        self.assertEqual(len(result.pointers), 3)
        self.assertIn("registry/alpha.md", roles)  # the requested whole-query facet keeps its slot
        self.assertEqual(roles.get("rules/kestrel.md"), "hop2", roles)  # the reserved bridge survives

    def test_v4a_bm25f_only_exact_copy_choice_matches_zero_dense_hybrid_tail_lift(self) -> None:
        import numpy as np
        from atlas.engine import _EnginePinState

        body = b"KeyPhrase77 credential rotation schedule for the vault.\n"
        atlas = self._build_atlas({
            "a/key.txt": body, "z/key.txt": body,
            "notes/other.md": b"Rotation schedule overview for unrelated services.\n",
            "notes/misc.md": b"General architecture overview.\n",
        })
        query = "KeyPhrase77 rotation schedule"

        def zero_dense_hybrid(built, text):
            dim = int(built.encoder.encode_queries(["probe"]).shape[1])
            with mock.patch.object(
                built.encoder, "encode_queries",
                side_effect=lambda texts: np.zeros((len(texts), dim), dtype=np.float32),
            ), mock.patch.object(
                _EnginePinState, "center_vector",
                new=lambda pin_state, vector: np.zeros_like(np.asarray(vector, dtype=np.float32)),
            ):
                return built.orient(text, k=2, steps=0, evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift")

        lexical = atlas.orient(query, k=2, evidence_set=True, lexical_only=True, fusion_mode="tail_lift")
        hybrid = zero_dense_hybrid(atlas, query)
        lex_ids = [p.source_id for p in lexical.pointers]
        self.assertEqual(lex_ids, [p.source_id for p in hybrid.pointers])
        self.assertEqual(len({"a/key.txt", "z/key.txt"} & set(lex_ids)), 1)  # one alias per exact copy
        rrf = atlas.orient(query, k=2, evidence_set=True, lexical_only=True, fusion_mode="rrf")
        self.assertEqual(len({"a/key.txt", "z/key.txt"} & {p.source_id for p in rrf.pointers}), 1)

        # Path-weighted copy pair: only the BM25F lane sees `aliaspath`, so tail_lift (lexical-only
        # and zero-dense hybrid alike) must pick that alias, while RRF keeps the canonical copy.
        aliased = self._build_atlas({
            "a/aliaspath/key.txt": body, "z/another/key.txt": body,
            "notes/other.md": b"Rotation schedule overview for unrelated services.\n",
            "notes/misc.md": b"General architecture overview.\n",
        })
        copies = {"a/aliaspath/key.txt", "z/another/key.txt"}
        path_query = "KeyPhrase77 rotation schedule aliaspath"

        def copy_choice(res) -> list[str]:
            return [p.source_id for p in res.pointers if p.source_id in copies]

        lexical_tail = aliased.orient(path_query, k=2, evidence_set=True, lexical_only=True, fusion_mode="tail_lift")
        self.assertEqual(copy_choice(lexical_tail), ["a/aliaspath/key.txt"])
        self.assertEqual(copy_choice(zero_dense_hybrid(aliased, path_query)), ["a/aliaspath/key.txt"])
        lexical_rrf = aliased.orient(path_query, k=2, evidence_set=True, lexical_only=True, fusion_mode="rrf")
        self.assertEqual(copy_choice(lexical_rrf), ["z/another/key.txt"])

    def test_v4a_plain_orient_matched_terms_agree_with_q_overlap_beyond_eight(self) -> None:
        terms = [
            "amberfox", "basaltowl", "cedarlynx", "dunemoth", "emberyak", "fjordelk",
            "glacierant", "hollowbat", "ivoryeel", "junipercod", "krillhawk", "lichenram",
        ]
        atlas = self._build_atlas({
            "docs_all/all.md": (" ".join(terms) + "\n").encode(),
            "notes/other.md": b"Independent background material.\n",
            "notes/misc.md": b"General architecture overview.\n",
        })
        query = " ".join(terms)
        res = atlas.orient(query, k=1)
        self.assertEqual(res.pointers[0].source_id, "docs_all/all.md")
        self.assertEqual(len(res.pointer_matched_terms[0]), 12)
        self.assertEqual(res.pointer_q_overlap[0], 12)
        self.assertEqual(set(res.pointer_matched_terms[0]), set(terms))
        srv = OrientServer(atlas, default_k=1, lean_mcp=True, output_style="compact_facts")
        wire = _bl(srv.call_orient({"query": query, "k": 1}))["pointers"][0]
        self.assertEqual(len(wire["matched"]), 6)  # the compact wire display cap is unchanged

    def test_v3c_inferred_dedup_hop2_stays_after_backfill(self) -> None:
        from atlas import engine as engine_module

        files = {
            f"decoys/note_{i:02d}.md": (
                f"Subsystem{i:02d} settlement throughput benchmark record alpha_group_{i % 5} topic_{i * 7}."
            ).encode()
            for i in range(25)
        }
        files["registry/alpha.md"] = b"Project AlphaX9 routes all traffic through BridgeKestrel9.\n"
        files["rules/kestrel.md"] = b"Engine BridgeKestrel9 permits 750 units per minute.\n"
        files["rules/inferred_primary.md"] = b"Regional archives preserve encrypted snapshots under quarterly retention schedules.\n"
        files["rules/inferred_backfill.md"] = b"Xylophone quartz calculus filler supplies unique navigation terminology.\n"
        files["whole_a/filler.md"] = b"Project AlphaX9 settlement throughput has unique cobalt routing evidence.\n"
        files["whole_b/filler.md"] = b"Project AlphaX9 settlement throughput has distinct garnet archive evidence.\n"
        atlas = self._build_atlas(files)
        query = (
            "What settlement throughput applies to Project AlphaX9? "
            "Regional archives preserve encrypted snapshots under quarterly retention schedules."
        )
        import numpy as np
        from atlas.engine import _EnginePinState, _split_natural_subqueries

        real_encode = atlas.encoder.encode_queries
        seed_vec = real_encode(["What settlement throughput applies to Project AlphaX9?"])[0]
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        real_scores = bm25.scores_bm25f
        real_center = state.center_vector
        inferred = set(_split_natural_subqueries(query))

        def controlled_encode(texts):
            if texts[0] == query:
                return np.asarray([seed_vec, *(np.zeros_like(seed_vec) for _ in texts[1:])])
            return real_encode(texts)

        def controlled_scores(text, *args, **kwargs):
            if text == query or text in inferred:
                scores = np.zeros(state.n_active, dtype=np.float64)
                values = (
                    {"registry/alpha.md": 100.0, "whole_a/filler.md": 0.01, "whole_b/filler.md": 0.009}
                    if text == query else
                    {"rules/inferred_primary.md": 100.0, "rules/inferred_backfill.md": 1e-9}
                )
                for pos, uid_value in enumerate(state.active_ids):
                    sid = state.pointers[int(uid_value)].source_id
                    if sid in values:
                        scores[pos] = values[sid]
                return scores
            return real_scores(text, *args, **kwargs)

        def center_vector(pin_state, vector):
            if not np.any(vector):
                return np.zeros_like(np.asarray(vector, dtype=np.float32))
            return real_center(vector)

        import inspect
        params = inspect.signature(engine_module.Atlas.orient).parameters
        orient_kw = {name: params[name].default for name in (
            "n_seeds", "steps", "alpha", "frontier_cap", "edge_budget", "transport_quota",
            "empty_seed_floor", "drop_warn_threshold", "center_multivec",
        )}
        orient_kw["steps"] = 0
        empty_requested = "zzzzemptyrequestedfacet"
        inferred_text = _split_natural_subqueries(query)[0]
        vecs = controlled_encode([query, empty_requested, inferred_text])
        with mock.patch.object(atlas.encoder, "encode_queries", side_effect=controlled_encode), \
                mock.patch.object(_EnginePinState, "center_vector", new=center_vector), \
                mock.patch.object(atlas, "_bm25_for", return_value=bm25), \
                mock.patch.object(bm25, "scores_bm25f", side_effect=controlled_scores), \
                mock.patch.object(engine_module, "_tail_lift_revision_veto",  # Commit 2: tail_lift's veto
                                  wraps=engine_module._tail_lift_revision_veto) as veto:
            result = atlas._evidence_once(
                query, [empty_requested], vecs, state, k=5, hybrid_bm25=True,
                folder_diversity=False, max_per_source=1, residual=False, orient_kw=orient_kw,
                inferred_facets=[inferred_text], q_anchor=vecs[0], sig_2hop=True,
                hop1_seeds=2, hop2_quota=1, sig_terms=8, dedup_revisions=True, fusion_mode="tail_lift",
            )
        self.assertIn("evidence_set facets=2", result.orientation_text)
        self.assertTrue(veto.call_args_list)
        self.assertTrue(all(inferred_text not in call.args[1] for call in veto.call_args_list))
        sources = {p.source_id for p in result.pointers}
        self.assertIn("rules/inferred_primary.md", sources)
        self.assertNotIn("rules/inferred_backfill.md", sources)
        self.assertTrue(sources & {"whole_a/filler.md", "whole_b/filler.md"})
        hop2_indices = [i for i, role in enumerate(result.pointer_roles) if role == "hop2"]
        self.assertTrue(hop2_indices, (result.funnel.latent_clue, result.funnel.hop2_added,
                                      list(zip((p.source_id for p in result.pointers), result.pointer_roles))))
        self.assertGreater(min(hop2_indices), max(
            (i for i, role in enumerate(result.pointer_roles) if role != "hop2"), default=-1,
        ))
        self.assertEqual(result.pointer_roles[-1], "hop2")

    def test_lean_mcp_is_zero_prescription_and_factual(self) -> None:
        files = {
            "policies/DIFFUSION_SPEND_POLICY_DECISION.md": b"Diffusion training cap is $14.2M.\n",
            "notes/general_a.md": b"Quarterly review of cloud infrastructure and storage tiers.\n",
            "notes/general_b.md": b"Team scheduling and onboarding documentation.\n",
        }
        atlas = self._build_atlas(files)
        srv = OrientServer(
            atlas, default_k=1, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
            fusion_mode="tail_lift", lean_mcp=True, output_style="compact_facts",
        )
        listed = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"][0]
        desc = listed["description"]
        self.assertIn("3 files", desc)
        self.assertIn("zero live disk reads", desc)
        # Affordance: corpus scale + "before broad listings/greps" lead, caveats preserved, arm/harness-neutral.
        for needed in ("before broad directory listings or recursive greps", "non-exhaustive (top-k only)",
                       "does not reflect unsaved disk edits", "merged hot bands", "query-term counts"):
            self.assertIn(needed, desc)
        self.assertTrue(desc.endswith("verify exact text directly in the source files."))
        self.assertIn("one compact call returns ranked candidate files and spans.", desc)  # factual, not a promise
        self.assertIn("(source_id, exact line/byte spans, matched terms", desc)
        for overclaim in ("pinpoints", "the relevant files", "PDF/DOCX", "locator", "UTF-8", "raw files"):  # raw-only
            self.assertNotIn(overclaim, desc)
        for forbidden in ("offset=", "never full-Read", "call atlas_orient", "check unlisted", "In Claude Code",
                          "Preserve pointer", "Claude", "Codex", "rg ", "Read("):
            self.assertNotIn(forbidden, desc)
        self.assertEqual(sorted(listed["inputSchema"]["properties"]), ["follow_id", "k", "opened", "query", "subqueries"])
        sub_schema = listed["inputSchema"]["properties"]["subqueries"]
        self.assertEqual(sub_schema["description"], "Optional distinct sub-queries or aspects of the question (up to 6).")
        self.assertEqual((sub_schema["minItems"], sub_schema["maxItems"]), (0, mcp_orient.MAX_SUBQUERIES))
        self.assertNotIn("subqueries_applied", _bl(srv.call_orient({
            "query": "cloud infrastructure", "subqueries": ["diffusion training"],
        })))
        with mock.patch.object(atlas, "orient", wraps=atlas.orient) as forwarded:
            srv.call_orient({"query": "cloud infrastructure", "subqueries": ["diffusion training"]})
        self.assertEqual(forwarded.call_args.kwargs["subqueries"], ["diffusion training"])
        limited = OrientServer(
            atlas, evidence_set=False, sig_2hop=True, fusion_mode="rrf", lean_mcp=True,
        )
        self.assertFalse(limited.backend.supports_subqueries)
        limited_listed = limited.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"][0]
        self.assertEqual(sorted(limited_listed["inputSchema"]["properties"]), ["follow_id", "k", "opened", "query"])

        out = srv.call_orient({"query": "cloud infrastructure diffusion", "k": 1})
        self.assertFalse(out["isError"])
        sc, txt = _bl(out), out["content"][0]["text"]
        self.assertEqual(sc["snapshot"]["n_sources"], 3)
        self.assertTrue(sc["snapshot"]["top_k_only"])
        self.assertFalse(sc["snapshot"]["live_disk"])
        self.assertNotIn("warnings", sc)  # the engine raised none on this query
        self.assertNotIn("check unlisted", txt)
        self.assertEqual(len(sc["pointers"]), 1)
        self.assertEqual(sc["pointers"][0]["source_id"], "notes/general_a.md")
        self.assertEqual(sc["unlisted_siblings"],  # engine order; the listed pointer excluded
                         ["notes/general_b.md", "policies/DIFFUSION_SPEND_POLICY_DECISION.md"])
        for needed in ("unlisted sibling paths and coverage warnings (when present)",
                       "For short files with indexed_lines <= 250, a single full read avoids re-slicing."):
            self.assertIn(needed, desc)
        self.assertNotIn("span_bytes", sc["pointers"][0])
        self.assertIn("indexed_lines", sc["pointers"][0])
        self.assertIn("query_terms", sc)
        self.assertIn("dirs", sc)

        srv_ff = OrientServer(
            atlas, default_k=2, evidence_set=True, hybrid_bm25=True,
            fusion_mode="tail_lift", lean_mcp=True, output_style="free_form",
        )
        out_ff = srv_ff.call_orient({"query": "diffusion", "k": 2, "subqueries": ["cloud infrastructure"]})
        self.assertIn("orientation_text", _bl(out_ff))
        self.assertNotIn("subqueries_applied", _bl(out_ff))

        srv_po = OrientServer(
            atlas, default_k=1, evidence_set=True, hybrid_bm25=True,
            fusion_mode="tail_lift", lean_mcp=True, output_style="pointers_only",
        )
        out_po = srv_po.call_orient({
            "query": "cloud infrastructure diffusion", "k": 1, "subqueries": ["storage tiers"],
        })
        self.assertNotIn("uncovered_terms", _bl(out_po))
        self.assertNotIn("orientation_text", _bl(out_po))
        self.assertNotIn("subqueries_applied", _bl(out_po))
        self.assertEqual(set(_bl(out_po)), {"pointers", "snapshot"})
        po_desc = srv_po.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"][0]["description"]
        for absent in ("unlisted sibling", "coverage warnings", "indexed_lines <= 250", "raw files"):
            self.assertNotIn(absent, po_desc)

    def test_lean_mcp_span_wording_follows_public_derived_containers_only(self) -> None:
        """Raw line/byte wording always; PDF/DOCX locator/UTF-8 wording ONLY when a PUBLIC derived container is
        served. A private (credential-path) container never shapes tools/list, so its kind cannot leak."""
        def docx(text: str) -> bytes:
            xml = ('<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
                   f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>").encode()
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("word/document.xml", xml)
            return buf.getvalue()

        raw = [("notes/a.md", b"Quarterly revenue notes for the public team.\n"),
               ("notes/b.md", b"Onboarding schedule and storage tiers.\n")]
        secret = "private_sk-live/vault.docx"
        enc = HashingEncoder(dim=64)

        def listed(extra: list[tuple[str, bytes]]):  # yields (output_style, description)
            atlas = Atlas(AtlasSnapshot.build_from_sources([*raw, *extra], enc, include_containers=True), enc)
            for style in ("compact_facts", "free_form", "pointers_only"):
                srv = OrientServer(atlas, lean_mcp=True, output_style=style)
                desc = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"][0]
                state = atlas.head().payload  # premise: every container is indexed as `derived`, custody as named
                kinds = {n: (state.source_obs.get(n) or {}).get("kind") for n in state._src_names}
                safe = dict(zip(state._src_names, map(bool, state._src_safe_mask)))
                self.assertEqual({n for n, k in kinds.items() if k == "derived"}, {n for n, _ in extra})
                self.assertEqual({n: safe[n] for n, _ in extra}, {n: n != secret for n, _ in extra})
                yield style, desc["description"]

        for style, desc in listed([]):  # raw-only: no derived wording at all
            with self.subTest(raw_only=style):
                self.assertIn("2 files", desc)
                self.assertIn("exact line/byte spans", desc)
                for absent in ("PDF/DOCX", "locator", "0-indexed", "add 1 for 1-indexed PDF page tools"):
                    self.assertNotIn(absent, desc)
        for style, desc in listed([(secret, docx("Confidential revenue paragraph for the vault."))]):
            with self.subTest(private=style):
                self.assertIn("2 files", desc)  # the private container is withheld from custody counts too
                self.assertIn("exact line/byte spans", desc)
                for leak in ("PDF/DOCX", "locator", "UTF-8", "raw files", "0-indexed",
                             "add 1 for 1-indexed PDF page tools", "sk-live", "vault", "private_"):
                    self.assertNotIn(leak, desc)
        for style, desc in listed([("reports/memo.docx", docx("Public revenue paragraph in the memo."))]):
            with self.subTest(public=style):
                self.assertIn("3 files", desc)
                self.assertIn("exact line/byte spans for raw files, 0-indexed page/paragraph locators (add 1 for "
                              "1-indexed PDF page tools) with UTF-8 spans for PDF/DOCX", desc)
                self.assertIn("one compact call returns ranked candidate files and spans.", desc)
                self.assertNotIn("pinpoints", desc)
                self.assertEqual("Hot bands, indexed line extents and edited_lines apply to raw files only." in desc,
                                 style != "pointers_only")  # line-only fields never claimed for derived pointers

    def test_v3c_hot_bands_never_merge_supplemental_across_primary(self) -> None:
        atlas = self._hot_atlas(["cobalt", "quartz", "granite"], decoys=4)
        state, uids = self._span_state(atlas, [(1, 20), (25, 25), (30, 45)])
        uids = [uids[1], uids[0], uids[2]]
        bands, _ = self._hot_bands(
            state, uids, [1.0, 0.20, 0.10], "cobalt quartz granite",
        )
        self.assertEqual(bands, ((1, 20), (25, 25)))  # 45-line file: supplemental union <= 22 lines

    def test_v3c_hot_bands_distant_uncovered_term_and_zero_overlap_v3b_parity(self) -> None:
        atlas = self._hot_atlas(["cobalt", "quartz", "granite"], decoys=4)
        state, uids = self._span_state(atlas, [(1, 100), (500, 600), (700, 720)])
        bands, _ = self._hot_bands(state, uids, [1.0, 0.20, 0.10], "cobalt quartz")
        v3b, _ = self._hot_bands(state, uids, [1.0, 0.20, 0.10], "cobalt quartz", bm25_enabled=False)
        self.assertEqual(v3b, ((1, 100),))
        self.assertEqual(bands, ((1, 100), (500, 600)))

        parity_atlas = self._hot_atlas(["cobalt", "granite"], decoys=2)
        parity_state, parity_uids = self._span_state(parity_atlas, [(1, 100), (110, 150)])
        parity, _ = self._hot_bands(parity_state, parity_uids, [1.0, 0.8], "absent")
        parity_v3b, _ = self._hot_bands(
            parity_state, parity_uids, [1.0, 0.8], "absent", bm25_enabled=False,
        )
        self.assertEqual(parity, ((1, 100),))  # primary already exceeds half of this short file
        self.assertEqual(parity, parity_v3b)

    def test_v4a_primary_merge_charges_neighbor_lines_to_short_file_budget(self) -> None:
        atlas = self._hot_atlas(["cobalt", "quartz", "granite", "basalt"], decoys=4)
        # A 10-line primary with donors on both sides in a 60-line file: V3b merging alone would
        # emit (1, 40), i.e. 40 lines against a 30-line half-file cap.
        state, uids = self._span_state(atlas, [(21, 30), (1, 20), (31, 40), (51, 60)])
        for enabled in (True, False):
            with self.subTest(bm25_enabled=enabled):
                bands, _ = self._hot_bands(
                    state, uids, [1.0, 0.9, 0.9, 0.0], "cobalt quartz granite", bm25_enabled=enabled,
                )
                self.assertLessEqual(sum(b - a + 1 for a, b in bands), 60 // 2)
                self.assertTrue(any(a <= 21 and b >= 30 for a, b in bands), bands)  # primary never clipped
                self.assertEqual(bands, ((1, 30),))

        from atlas.engine import _trim_primary_band

        # A neighbour the remaining budget cannot reach is skipped, never padded with gap lines.
        gap = _trim_primary_band([1, 39, 1.0, True], [(30, 39, 1.0, True), (1, 5, 0.9, False)], (30, 39), 60)
        self.assertEqual((gap[0][:2], gap[1]), ([30, 39], 20))
        # A reachable one is clipped toward the primary to exactly the remaining budget.
        clip = _trim_primary_band([1, 39, 1.0, True], [(30, 39, 1.0, True), (1, 25, 0.9, False)], (30, 39), 60)
        self.assertEqual((clip[0][:2], clip[1]), ([10, 39], 0))

    def test_v3c_hot_bands_primary_credit_requires_full_containment(self) -> None:
        atlas = self._hot_atlas(["cobalt", "cobalt", "quartz"], decoys=2)
        state, uids = self._span_state(atlas, [(150, 160), (1, 155), (300, 320)])
        bands, _ = self._hot_bands(state, uids, [1.0, 0.9, 0.2], "cobalt quartz")
        # The wide cobalt donor overlaps the primary but extends beyond its capped band. It must not
        # donate primary credit and suppress the distant, fully contained quartz supplemental band.
        self.assertEqual(bands, ((150, 160), (300, 320)))
        self.assertLessEqual(sum(b - a + 1 for a, b in bands[1:]), 320 // 2 - 11)

    def test_v3c_hot_bands_oversized_credit_clip_and_revision_exclusion(self) -> None:
        atlas = self._hot_atlas(["cobalt", "quartz", "granite"], decoys=4)
        state, uids = self._span_state(atlas, [(1, 100), (200, 350), (400, 420)])
        below, _ = self._hot_bands(state, uids, [1.0, 0.20, 0.10], "cobalt quartz")
        below_v3b, _ = self._hot_bands(state, uids, [1.0, 0.20, 0.10], "cobalt quartz", bm25_enabled=False)
        self.assertEqual(below, below_v3b)
        self.assertEqual(below, ((1, 100),))

        activated_atlas = self._hot_atlas(["cobalt", "quartz", "delta"], decoys=4)
        activated, active_uids = self._span_state(activated_atlas, [(1, 100), (200, 350), (400, 420)])
        bands, bm25 = self._hot_bands(activated, active_uids, [1.0, 0.8, 0.1], "cobalt quartz delta")
        # The file-line budget clips quartz credit away; the later valid delta band still earns a slot.
        self.assertEqual(bands, ((1, 100), (400, 420)))
        collapsed = {int(bm25.sha_group[int(activated.id_to_pos[active_uids[1]])])}
        excluded, _ = self._hot_bands(
            activated, active_uids, [1.0, 0.8, 0.1], "cobalt quartz delta", collapsed_groups=collapsed,
        )
        self.assertEqual(excluded, ((1, 100), (400, 420)))
        self.assertFalse(any(a == 200 and b == 319 for a, b in excluded))

        clipped_atlas = self._hot_atlas(["primary", "neutral", "quartz", "alpha", "beta"], decoys=5)
        clipped, clipped_uids = self._span_state(
            clipped_atlas, [(1, 10), (200, 350), (330, 345), (500, 510), (700, 710)],
        )
        post_clip, _ = self._hot_bands(
            clipped, clipped_uids, [1.0, 0.55, 0.1, 0.9, 0.8], "quartz alpha beta",
        )
        post_clip_v3b, _ = self._hot_bands(
            clipped, clipped_uids, [1.0, 0.55, 0.1, 0.9, 0.8], "quartz alpha beta", bm25_enabled=False,
        )
        self.assertEqual(post_clip, ((1, 10), (500, 510), (700, 710)))
        self.assertEqual(post_clip, post_clip_v3b)

    def test_v3c_hot_bands_single_source_5000_line_ubiquity_guard(self) -> None:
        atlas = self._hot_atlas(["ubiquitous", "alpha", "ubiquitous", "beta", "ubiquitous", "ubiquitous"], decoys=12)
        state, uids = self._span_state(atlas, [
            (1, 100), (201, 300), (1001, 1100), (2001, 2100), (3001, 3100), (4901, 5000),
        ])
        scores = [1.0, 0.95, 0.8, 0.9, 0.7, 0.6]
        bands, bm25 = self._hot_bands(state, uids, scores, "ubiquitous")
        v3b, _ = self._hot_bands(state, uids, scores, "ubiquitous", bm25_enabled=False)
        tid = bm25.lookup["ubiquitous"]
        self.assertLessEqual(int(bm25.df[tid]), max(1, int(0.50 * bm25.n)))
        self.assertGreater(int(bm25.df[tid]), len(uids) // 2)
        self.assertEqual(v3b, ((1, 100), (201, 300), (2001, 2100)))
        self.assertEqual(bands, v3b)

    def test_v3c_hot_bands_weak_zero_primary_bounded_tie_break_and_determinism(self) -> None:
        atlas = self._hot_atlas(["primary", "alpha", "alpha", "beta"], decoys=4)
        state, uids = self._span_state(atlas, [(1, 10), (100, 110), (200, 210), (300, 310)])
        bounded_atlas = self._hot_atlas(["primary", "alpha", "delta", "alpha", "beta"], decoys=4)
        bounded_state, bounded_uids = self._span_state(
            bounded_atlas, [(1, 10), (100, 110), (111, 120), (200, 210), (300, 310)],
        )
        for primary_score in (0.0, 0.01):
            with self.subTest(primary_score=primary_score, case="deterministic"):
                scores = [primary_score, 0.001, 0.001, 0.001]
                first, _ = self._hot_bands(state, uids, scores, "alpha beta")
                second, _ = self._hot_bands(state, uids, scores, "alpha beta")
                self.assertEqual(first, ((1, 10), (100, 110), (300, 310)))
                self.assertEqual(first, second)
            with self.subTest(primary_score=primary_score, case="bounded-score"):
                bands, _ = self._hot_bands(
                    bounded_state, bounded_uids, [primary_score, 0.01, 0.01, 0.009, 0.002],
                    "alpha beta delta",
                )
                self.assertEqual(bands, ((1, 10), (100, 120), (300, 310)))

    def test_v3a_safe_exact_sha_winning_alias_withdrawal_and_secret_group(self) -> None:
        shared = b"Common license grant for redistribution and modification.\n"
        atlas = self._build_atlas({
            "absl_py/LICENSE": shared,
            "yarl/LICENSE": shared,
            "notes/other.md": b"Independent architecture notes for deployment.\n",
            "private_sk-live/shared.md": shared,
            "private_sk-live/LICENSE": b"Secret-only zebra license body.\n",
        })
        res = atlas.orient(
            "absl_py", k=4, evidence_set=True, hybrid_bm25=True,
            fusion_mode="tail_lift", max_per_source=2,
        )
        by_sha = {}
        for ptr, dups, siblings in zip(res.pointers, res.pointer_dup_counts, res.sibling_sources):
            by_sha.setdefault(ptr.sha256, []).append(ptr.source_id)
            if ptr.source_id == "absl_py/LICENSE":
                self.assertEqual(dups, 1)
                self.assertEqual(siblings, ("yarl/LICENSE",))
        self.assertIn("absl_py/LICENSE", {p.source_id for p in res.pointers})
        reserve_idx = next(i for i, p in enumerate(res.pointers) if p.source_id == "absl_py/LICENSE")
        self.assertTrue(res.pointer_hot_bands[reserve_idx])
        self.assertGreater(res.pointer_indexed_lines[reserve_idx], 0)
        self.assertIsNotNone(res.score_tail)
        self.assertEqual(len(by_sha[hashlib.sha256(shared).hexdigest()]), 1)
        self.assertFalse(any("sk-live" in p.source_id for p in res.pointers))

        secret_res = atlas.orient(
            "Secret-only zebra license body", k=4, evidence_set=True, hybrid_bm25=True,
            fusion_mode="tail_lift", max_per_source=2,
        )
        self.assertFalse(any("sk-live" in p.source_id for p in secret_res.pointers))
        self.assertFalse(any("sk-live" in s for siblings in secret_res.sibling_sources for s in siblings))

        secret_atlas = self._build_atlas({
            "private_sk-live/only.md": b"Secret-only zebra license body.",
        })
        abstained = secret_atlas.orient(
            "Secret-only zebra license body", k=3, evidence_set=True, hybrid_bm25=True,
            fusion_mode="tail_lift",
        )
        self.assertEqual(abstained.pointers, ())
        self.assertEqual(abstained.sufficiency_score, 0.0)
        self.assertEqual(abstained.funnel.selected_total, 0)
        self.assertTrue(abstained.orientation_text.startswith("No safe matching spans found in pinned snapshot."))
        self.assertNotIn("private_sk-live", abstained.orientation_text)
        self.assertNotIn("Secret-only zebra", abstained.orientation_text)
        for field in (
            "pointer_roles", "pointer_scores", "pointer_terms", "pointer_dup_counts",
            "sibling_sources", "pointer_matched_terms", "pointer_other_spans",
            "pointer_hot_bands", "pointer_indexed_lines", "candidate_tail",
        ):
            self.assertEqual(getattr(abstained, field), (), field)

        atlas.maintain(withdraw_sources=["absl_py/LICENSE"])
        state = atlas.head().payload
        active = [int(u) for u in state.active_ids]
        self.assertNotEqual(active, list(range(max(active) + 1)))
        survived = atlas.orient(
            "Common license grant redistribution", k=4, evidence_set=True, hybrid_bm25=True,
            fusion_mode="tail_lift", max_per_source=2,
        )
        self.assertIn("yarl/LICENSE", {p.source_id for p in survived.pointers})
        self.assertNotIn("absl_py/LICENSE", {p.source_id for p in survived.pointers})

    def test_v3a_hop2_requires_independent_safe_witnesses(self) -> None:
        seed = (
            "UniqueSeedAnchor9 routes through NonWitnessBridge9.\n"
            + "Repeated seed chunk filler with independent vocabulary.\n" * 35
        ).encode()
        atlas = self._build_atlas({
            "seed/anchor.md": seed,
            "alias/anchor.md": seed,
            "private_sk-live/anchor.md": seed,
            "other/unrelated.md": b"Independent target without the proposed bridge.\n",
        })
        res = atlas.orient(
            "UniqueSeedAnchor9", k=3, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
            fusion_mode="tail_lift", max_per_source=1, hop1_seeds=2, sig_terms=8,
        )
        self.assertNotIn("nonwitnessbridge9", (res.funnel.latent_clue or "").lower())
        self.assertFalse(any(role == "hop2" for role in res.pointer_roles))

        first = ("soloseed introduces solobridge.\n" + "Seed filler with separate vocabulary.\n" * 30).encode()
        first = first[:1023] + b"\n"
        second = ("solobridge appears in another chunk of the same file.\n" + "Target filler.\n" * 20).encode()
        files = {"solo/anchor.md": first + second}
        for i in range(8):
            files[f"decoys/note_{i}.md"] = f"Independent background document {i}.\n".encode()
        same_file = self._build_atlas(files)
        same = same_file.orient(
            "soloseed", k=3, steps=0, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
            fusion_mode="tail_lift", max_per_source=1, hop1_seeds=1, sig_terms=8,
        )
        self.assertNotIn("solobridge", (same.funnel.latent_clue or "").lower())

    def test_v3a_hop2_family_backoff_and_pretruncation_gate(self) -> None:
        files = {
            "family/seed.md": b"seedquartz uses boilerplate and bridgefalcon.\n",
            "family/a.md": b"boilerplate filing template alpha.\n",
            "family/b.md": b"boilerplate filing template beta.\n",
            "family/c.md": b"boilerplate filing template gamma.\n",
            "other/target.md": b"bridgefalcon permits the requested cross-file route.\n",
        }
        for i in range(45):
            files[f"decoys/note_{i:02d}.md"] = (
                f"seedquartz dense decoy {i} with unrelated terminology_{i}.\n"
            ).encode()
        atlas = self._build_atlas(files)
        import atlas.engine as engine_mod
        real_gate, clues = engine_mod._hop2_tail_lift_gate, []
        with mock.patch.object(engine_mod, "_hop2_tail_lift_gate",
                               side_effect=lambda *a: clues.append(real_gate(*a)) or clues[-1]):
            res = atlas.orient(  # Hop-2 mechanism in isolation (Cad21 fill off)
                "seedquartz", k=4, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
                fusion_mode="tail_lift", max_per_source=1, hop1_seeds=2, sig_terms=8, diversify_cad21=False,
            )
        self.assertEqual(res.funnel.latent_clue, "")  # v2 pin: the vocabulary clue drives Hop-2 but never egresses
        clue = " ".join(clues).lower()  # the internal Hop-2 clue
        self.assertIn("bridgefalcon", clue)
        self.assertNotIn("boilerplate", clue)
        roles = {p.source_id: role for p, role in zip(res.pointers, res.pointer_roles)}
        self.assertEqual(roles.get("other/target.md"), "hop2")

    def test_v3a_hop2_alias_fallback_when_winner_hits_source_cap(self) -> None:
        first = (
            "capseed introduces bridgealias.\n"
            + "Seed-only filler lines keep the decisive spans lexically distinct.\n" * 18
        ).encode()
        first = first[:1023] + b"\n"  # exact first chunk; the second chunk equals the alias file
        second = "bridgealias is the surviving alias target.\n" + "Target filler with separate details.\n" * 12
        files = {
            "zzz/target.md": first + second.encode(),
            "absl/bridge.md": second.encode(),
            "notes/other.md": b"Independent deployment note.\n",
        }
        for i in range(8):
            files[f"decoys/note_{i}.md"] = (
                f"Unrelated background record {i} with distinct vocabulary.\n" * 35
            ).encode()
        atlas = self._build_atlas(files)
        vecs = atlas.encoder.encode_queries(["capseed"])
        res = atlas._evidence_once(
            "capseed", [], vecs, atlas.head().payload, k=3, hybrid_bm25=True,
            folder_diversity=False, max_per_source=1, residual=False,
            orient_kw=dict(
                n_seeds=8, steps=0, alpha=0.45, frontier_cap=512, edge_budget=16384,
                transport_quota=6, empty_seed_floor=0.05, drop_warn_threshold=0.35,
                center_multivec=False,
            ),
            q_anchor=vecs[0], sig_2hop=True, hop1_seeds=1, hop2_quota=3, sig_terms=8,
            fusion_mode="tail_lift",
        )
        roles = {p.source_id: role for p, role in zip(res.pointers, res.pointer_roles)}
        self.assertEqual(roles.get("absl/bridge.md"), "hop2")
        alias_idx = next(i for i, p in enumerate(res.pointers) if p.source_id == "absl/bridge.md")
        self.assertEqual(res.pointer_dup_counts[alias_idx], 1)
        self.assertIn("identical_copies_collapsed=1", res.orientation_text)
        self.assertLessEqual(sum(p.source_id == "zzz/target.md" for p in res.pointers), 1)

    def test_v3a_cartography_uncapped_terms_unjoined_digits_and_hot_bands(self) -> None:
        files = {
            f"common/doc_{i:02d}.md": f"CommonCoverage9 shared filing vocabulary document {i}.\n".encode()
            for i in range(30)
        }
        files["rare/return.md"] = b"RareReturn9 decisive evidence without the common term.\n"
        atlas = self._build_atlas(files)
        res = atlas.orient(
            "RareReturn9 CommonCoverage9", k=1, evidence_set=True, hybrid_bm25=True,
            fusion_mode="tail_lift", max_per_source=1,
        )
        coverage = {t: (corpus, in_k) for t, corpus, in_k in res.query_term_coverage}
        self.assertEqual(coverage["commoncoverage9"], (30, 0))
        self.assertIn("commoncoverage9", dict(res.unshown_term_sources))
        self.assertTrue(any(x["term"] == "commoncoverage9" and x["df"] == 30 for x in res.uncovered_terms))
        self.assertIsNotNone(res.score_tail)

        digit_atlas = self._build_atlas({
            "alpha/evidence.md": b"AlphaEvidence9 supplies the principal answer.\n",
            "marginal/2025.md": b"Otherwise unrelated marginal qualifier note.\n",
            "notes/other.md": b"Independent background material.\n",
        })
        digit = digit_atlas.orient(
            "AlphaEvidence9 2025", k=2, evidence_set=True, hybrid_bm25=True,
            fusion_mode="tail_lift", max_per_source=1,
        )
        self.assertIn("2025", digit.unjoined_terms)

        hot_lines = []
        for i in range(1, 70):
            marker = "HotMerge9 " if i in (1, 30) else ""
            hot_lines.append(f"{marker}line {i:02d} with stable filler text for chunking.\n")
        hot_atlas = self._build_atlas({"hot/long.md": "".join(hot_lines).encode()})
        hot = hot_atlas.orient(
            "HotMerge9", k=1, evidence_set=True, hybrid_bm25=True,
            fusion_mode="tail_lift", max_per_source=1,
        )
        self.assertEqual(hot.pointer_indexed_lines, (69,))
        self.assertTrue(hot.pointer_hot_bands[0])
        primary = hot.pointers[0]
        self.assertTrue(
            len(hot.pointer_hot_bands[0]) > 1
            or any(a < primary.line_start or b > primary.line_end for a, b in hot.pointer_hot_bands[0])
        )
        self.assertEqual(hot.pointer_hot_bands[0], tuple(sorted(hot.pointer_hot_bands[0])))
        # The merged neighbour is clipped to the half-file cap; the primary span stays whole.
        self.assertLessEqual(sum(b - a + 1 for a, b in hot.pointer_hot_bands[0]), 69 // 2)
        self.assertTrue(any(a <= primary.line_start and b >= primary.line_end for a, b in hot.pointer_hot_bands[0]))

    def test_v3a_default_rrf_compact_facts_and_call_pin_consistency(self) -> None:
        class PublishingBackend(AtlasBackend):
            def orient(self, query, **kwargs):
                result, receipt = super().orient(query, **kwargs)
                self.atlas.maintain(add_or_edit_sources=[("gamma/new.md", b"Later publication must not leak.\n")])
                return result, receipt

        for lean in (False, True):
            with self.subTest(lean_mcp=lean):
                local = self._build_atlas({
                    "alpha/policy.md": b"Refund policy thirty days for PinStable9 customers.\n",
                    "beta/notes.md": b"Independent migration notes.\n",
                })
                backend = PublishingBackend(local, evidence_set=True, hybrid_bm25=True, fusion_mode="rrf")
                accepted = _identity(local.head().payload)
                server = OrientServer(
                    local, backend=backend, evidence_set=True, hybrid_bm25=True,
                    fusion_mode="rrf", lean_mcp=lean, output_style="compact_facts",
                )
                out = server.call_orient({"query": "PinStable9 refund", "k": 1})
                sc = _bl(out) if lean else out["structuredContent"]
                old = local.head().payload
                version = sc["snapshot"] if lean else sc
                self.assertEqual((version["epoch_id"], version["data_version"]), (old.epoch_id, old.data_version - 1))
                # The accepted pin's identity, never the newer live head's.
                self.assertEqual({key: version.get(key) for key in _IDENTITY_KEYS}, accepted)
                self.assertNotEqual(accepted["generation_instance_id"], old.generation_instance_id)
                if lean:
                    self.assertEqual(sc["snapshot"]["n_sources"], 2)
                    self.assertEqual(sc["snapshot"]["n_units"], 2)
                    self.assertNotIn("span_bytes", sc["pointers"][0])
                    self.assertIn("query_terms", sc)
                    self.assertIn("score_tail", sc)
                    self.assertEqual([row[:2] for row in sc["dirs"]], [["alpha", 1], ["beta", 1]])
                    desc = server.handle({
                        "jsonrpc": "2.0", "id": 99, "method": "tools/list",
                    })["result"]["tools"][0]["description"]
                    self.assertIn("3 files", desc)
                    self.assertIn("gamma", desc)
                else:
                    self.assertEqual(sc["n_active_sources"], 2)
                    self.assertEqual(sc["n_active_units"], 2)
                    self.assertEqual(sc["folder_counts"], {"alpha": 1, "beta": 1})

    def test_v3a_default_rrf_lean_mcp_facts_and_empty_folders(self) -> None:
        atlas = self._build_atlas({
            "alpha/policy.md": b"DefaultFact9 refund policy for customers.\n",
            "beta/common.md": b"CommonFact9 appears in an independent note.\n",
        })
        query = "DefaultFact9 CommonFact9 MissingFact9"
        direct = atlas.orient(
            query, k=1, evidence_set=False, hybrid_bm25=True, fusion_mode="rrf",
        )
        self.assertTrue(direct.active_folder_counts)
        self.assertTrue(direct.query_term_coverage)
        self.assertTrue(direct.unshown_term_sources)
        self.assertIn("missingfact9", direct.zero_hit_terms)
        self.assertIsNotNone(direct.score_tail)
        self.assertEqual(len(direct.pointer_hot_bands), len(direct.pointers))
        self.assertEqual(len(direct.pointer_indexed_lines), len(direct.pointers))

        server = OrientServer(
            atlas, default_k=1, evidence_set=False, hybrid_bm25=True,
            fusion_mode="rrf", lean_mcp=True, output_style="compact_facts",
        )
        self.assertFalse(server.backend.evidence_set)
        sc = _bl(server.call_orient({"query": query, "k": 1}))
        self.assertIn("DefaultFact9".lower(), sc["query_terms"])
        self.assertIn("CommonFact9".lower(), sc["query_terms"])
        self.assertIn("missingfact9", sc["zero_hit_terms"])
        self.assertIn("score_tail", sc)
        self.assertIn("dirs", sc)
        self.assertIn("unshown_term_sources", sc)
        self.assertNotIn("uncovered_terms", sc)
        self.assertTrue(direct.uncovered_terms)
        self.assertIn("indexed_lines", sc["pointers"][0])

        withdrawn = self._build_atlas({"alpha/only.md": b"WithdrawThis9 unique evidence.\n"})
        ordinary = OrientServer(withdrawn, evidence_set=False)
        withdrawn.maintain(withdraw_sources=["alpha/only.md"])
        empty = ordinary.call_orient({"query": "WithdrawThis9"})["structuredContent"]
        self.assertEqual(empty["n_active_sources"], 0)
        self.assertEqual(empty["folder_counts"], {})

        secret = self._build_atlas({"private_sk-live/LICENSE": b"SecretOnly9 license evidence.\n"})
        secret_server = OrientServer(secret, evidence_set=False)
        secret_out = secret_server.call_orient({"query": "SecretOnly9"})["structuredContent"]
        self.assertEqual(secret_out["folder_counts"], {})

    def test_v3a_safe_source_custody_matches_tools_list_in_both_fusion_modes(self) -> None:
        import re

        atlas = self._build_atlas({
            "safe/public.md": b"PublicCustody99 shared evidence.\n",
            "private_sk-live/LICENSE": b"HiddenCustody99 secret-only evidence.\n",
        })
        query = "HiddenCustody99"
        for mode, evidence_modes in (("rrf", (False, True)), ("tail_lift", (True,))):
            for evidence_set in evidence_modes:
                for style in ("compact_facts", "free_form"):
                    with self.subTest(fusion_mode=mode, evidence_set=evidence_set, output_style=style):
                        res = atlas.orient(
                            query, k=1, evidence_set=evidence_set, hybrid_bm25=True, fusion_mode=mode,
                        )
                        server = OrientServer(
                            atlas, default_k=1, evidence_set=evidence_set, hybrid_bm25=True,
                            fusion_mode=mode, lean_mcp=True, output_style=style,
                        )
                        out = server.call_orient({"query": query, "k": 1})
                        sc = _bl(out)
                        desc = server.handle({
                            "jsonrpc": "2.0", "id": 1, "method": "tools/list",
                        })["result"]["tools"][0]["description"]
                        listed_count = int(re.search(r"\((\d+) files", desc).group(1))
                        self.assertEqual(listed_count, sc["snapshot"]["n_sources"])
                        self.assertEqual(res.active_source_count, sc["snapshot"]["n_sources"])
                        self.assertEqual(sc["snapshot"]["n_sources"], 1)
                        self.assertTrue(all("private_sk-live" not in prefix for prefix, _ in res.path_census))
                        self.assertTrue(not any("sk-live" in p.source_id for p in res.pointers))
                        self.assertNotIn("sk-live", json.dumps(out))
                        self.assertNotIn("uncovered_terms", sc)

    def test_v3a_default_rrf_uses_pretruncation_scores_at_k1(self) -> None:
        hot_lines = []
        for i in range(1, 70):
            marker = "HotMerge9 " if i in (1, 30) else ""
            hot_lines.append(f"{marker}line {i:02d} with stable filler text for chunking.\n")
        atlas = self._build_atlas({
            "hot/long.md": "".join(hot_lines).encode(),
            "other/tail.md": b"HotMerge9 supplies independent secondary evidence.\n",
        })
        res = atlas.orient(
            "HotMerge9 stable filler chunking", k=1, evidence_set=False,
            hybrid_bm25=True, fusion_mode="rrf",
        )
        self.assertIsNotNone(res.score_tail)
        self.assertIsNotNone(res.score_tail[2])
        primary = res.pointers[0]
        self.assertTrue(
            len(res.pointer_hot_bands[0]) > 1
            or any(a < primary.line_start or b > primary.line_end for a, b in res.pointer_hot_bands[0])
        )

    def test_v3a_hybrid_rrf_cartography_uses_bm25_only_post_fusion_scores(self) -> None:
        import numpy as np

        query = "Bm25Only99"
        hot_lines = [
            f"Bm25Only99 quiet ledger notation line {i:02d} with separate target prose.\n"
            for i in range(1, 70)
        ]
        atlas = self._build_atlas({  # v1 fixture: its 2-digit line numbers stay out of BM25 length
            "aaa/target.md": "".join(hot_lines).encode(),
            "zzz/other.md": (
                b"Bm25Only99 supplies independent secondary evidence with many additional words "
                b"to weaken its lexical rank.\n"
            ),
        }, tokenizer_version=1)
        state = atlas.head().payload
        target_positions = [
            p for p, u in enumerate(state.active_ids)
            if state.pointers[int(u)].source_id == "aaa/target.md"
        ]
        target_mean = state.z_matrix[target_positions].mean(axis=0)
        target_mean /= np.linalg.norm(target_mean)
        q_raw = state.center - target_mean
        with mock.patch.object(
            atlas.encoder, "encode_queries", return_value=np.asarray([q_raw], dtype=np.float32),
        ):
            dense = state.z_matrix @ state.center_vector(q_raw)
            self.assertTrue(all(float(dense[p]) < 0.0 for p in target_positions))
            res = atlas.orient(
                query, k=1, evidence_set=False, hybrid_bm25=True,
                fusion_mode="rrf", empty_seed_floor=2.0,
            )

        self.assertEqual(res.pointers[0].source_id, "aaa/target.md")
        self.assertAlmostEqual(res.pointer_scores[0], 1.0 / 61.0)  # BM25 RRF only, no dense-list share
        self.assertIsNotNone(res.score_tail)
        self.assertEqual(res.score_tail[0], round(res.pointer_scores[0], 6))
        self.assertIsNotNone(res.score_tail[2])  # the other BM25-only source survives k=1 truncation
        primary = res.pointers[0]
        self.assertTrue(
            len(res.pointer_hot_bands[0]) > 1
            or any(a < primary.line_start or b > primary.line_end for a, b in res.pointer_hot_bands[0])
        )

    def test_v3a_calendar_period_identity_and_vetoes(self) -> None:
        from atlas import engine as engine_module
        self.assertFalse(hasattr(engine_module, "_QUARTER_PATTERNS"))
        self.assertEqual(engine_module._revision_date("filings/bad_2025-13-40.md"), (0, 0, 0))
        self.assertEqual(engine_module._revision_date("filings/bad_2025-02-30.md"), (0, 0, 0))
        self.assertEqual(engine_module._revision_date("v2020_report_2026-04-01.md"), (2026, 4, 1))
        common = (
            "Annual filing revenue outlook uses the same extensive boilerplate schedule, "
            "risk factors, governance language, and accounting policy narrative.\n"
        )
        atlas = self._build_atlas({
            "filings/annual_2023-01-01.md": (common + "Older alpha addendum.\n").encode(),
            "filings/annual_2024-01-01.md": (common + "Older beta addendum.\n").encode(),
            "filings/PRE_annual_2025-01-01.md": (common + "Current preliminary addendum.\n").encode(),
            "filings/DEF_annual_2025-01-01.md": (common + "Current final addendum.\n").encode(),
        })
        kw = dict(
            k=4, evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift",
            max_per_source=1, dedup_revisions=True,
        )
        collapsed = atlas.orient("updated annual filing revenue outlook", **kw)
        cluster = {p.source_id for p in collapsed.pointers if p.source_id.startswith("filings/")}
        self.assertEqual(cluster, {"filings/DEF_annual_2025-01-01.md"})
        for query in ("current Q1 filing revenue", "current 2025 filing revenue", "compare prior filings"):
            with self.subTest(veto=query):
                kept = atlas.orient(query, **kw)
                self.assertGreater(sum(p.source_id.startswith("filings/") for p in kept.pointers), 1)

        newer = self._build_atlas({
            "filings/annual_2024-01-01.md": (common + "Older final one.\n").encode(),
            "filings/annual_2025-01-01.md": (common + "Older final two.\n").encode(),
            "filings/PRE_annual_2026-01-01.md": (common + "Newest preliminary.\n").encode(),
        })
        res = newer.orient("annual filing revenue outlook", **kw)
        self.assertEqual(
            {p.source_id for p in res.pointers if p.source_id.startswith("filings/")},
            {"filings/PRE_annual_2026-01-01.md"},
        )

    def test_v3a_periodic_identical_preliminary_and_final_keep_winner(self) -> None:
        common = (
            "Annual filing revenue outlook uses the same extensive boilerplate schedule, "
            "risk factors, governance language, and accounting policy narrative.\n"
        )
        current = (common + "Current identical addendum.\n").encode()
        atlas = self._build_atlas({
            "filings/annual_2023-01-01.md": (common + "Older alpha addendum.\n").encode(),
            "filings/annual_2024-01-01.md": (common + "Older beta addendum.\n").encode(),
            "filings/PRE_annual_2025-01-01.md": current,
            "filings/FINAL_annual_2025-01-01.md": current,
        })
        res = atlas.orient(
            "annual filing revenue outlook", subqueries=["final annual filing"],
            k=4, evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift",
            max_per_source=1, dedup_revisions=True,
        )
        cluster = {p.source_id for p in res.pointers if p.source_id.startswith("filings/")}
        self.assertEqual(cluster, {"filings/FINAL_annual_2025-01-01.md"})

    def test_v3a_periodic_winner_group_is_protected_across_folders(self) -> None:
        common = (
            "Annual filing revenue outlook uses the same extensive boilerplate schedule, "
            "risk factors, governance language, and accounting policy narrative.\n"
        )
        shared = (common + "Shared current addendum.\n").encode()
        atlas = self._build_atlas({
            "folder_a/annual_2023-01-01.md": (common + "Folder A older alpha addendum.\n").encode(),
            "folder_a/annual_2024-01-01.md": (common + "Folder A older beta addendum.\n").encode(),
            "folder_a/annual_2025-01-01.md": shared,
            "folder_b/annual_2022-01-01.md": shared,
            "folder_b/annual_2023-01-01.md": (common + "Folder B older alpha addendum.\n").encode(),
            "folder_b/annual_2024-01-01.md": (common + "Folder B current beta addendum.\n").encode(),
        })
        res = atlas.orient(
            "annual filing revenue outlook", subqueries=["final annual filing"],
            k=6, evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift",
            max_per_source=1, dedup_revisions=True,
        )
        self.assertIn("folder_a/annual_2025-01-01.md", {p.source_id for p in res.pointers})
        self.assertIn("folder_b/annual_2024-01-01.md", {p.source_id for p in res.pointers})

    def test_evidence_set_aggregates_later_facet_dropped_mass_and_partial(self) -> None:
        from dataclasses import replace as dc_replace
        files = {
            "a.md": b"Alpha policy terms for storage quotas.\n",
            "b.md": b"Beta deployment checklist for monitoring.\n",
        }
        atlas = self._build_atlas(files)
        orig = atlas._orient_once
        calls = {"n": 0}

        def fake_orient_once(*args, **kwargs):
            r = orig(*args, **kwargs)
            calls["n"] += 1
            if calls["n"] == 2:
                return dc_replace(r, partial=True, funnel=dc_replace(r.funnel, dropped_mass_total=0.015))
            return r

        atlas._orient_once = fake_orient_once  # type: ignore[method-assign]
        res = atlas.orient(
            "Alpha policy", subqueries=["Beta deployment"], k=2,
            evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift",
        )
        self.assertTrue(res.partial)
        self.assertAlmostEqual(res.funnel.dropped_mass_total, 0.015, places=6)
        self.assertIn("PARTIAL_FRONTIER", res.warnings)

    def test_v2_triage_facts_credential_siblings_pin_gc_and_gpu_agg(self) -> None:
        import gc, weakref
        from atlas.gpu_guard import GpuTelemetry, GpuThermalGuard

        # 1. Fail-closed fusion_mode=tail_lift without evidence_set
        atlas = self._build_atlas({
            "docs/a.md": b"Quarterly revenue policy and deferred backlog schedule.\n",
            "docs/report_sk-live-example.md": b"Quarterly revenue policy and deferred backlog schedule.\n",
        })
        with self.assertRaises(ValueError):
            OrientServer(atlas, evidence_set=False, fusion_mode="tail_lift")

        # 2. Credential-bearing exact-SHA sibling must NEVER appear in siblings[]
        srv = OrientServer(
            atlas, default_k=2, evidence_set=True, hybrid_bm25=True,
            fusion_mode="tail_lift", lean_mcp=True, output_style="compact_facts",
        )
        out = srv.call_orient({"query": "revenue RpoMissingToken99", "k": 2})
        sc = _bl(out)
        self.assertEqual(sc["pointers"][0]["source_id"], "docs/a.md")
        self.assertIn("rpomissingtoken99", sc.get("zero_hit_terms", []))
        self.assertTrue(sc["pointers"][0].get("matched"))
        for ptr in sc["pointers"]:
            for sib in ptr.get("siblings", []):
                self.assertNotIn("sk-live", sib)
        listed_desc = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"][0]["description"]
        self.assertNotIn("2-hop", listed_desc)
        self.assertNotIn("sk-live", listed_desc)

        # 3. Weak-ref pin cache releases obsolete pin generation after maintain()
        old_state = atlas.head().payload
        _ = atlas._bm25_for(old_state)
        old_ref = weakref.ref(old_state)
        del old_state
        atlas.maintain(add_or_edit_sources=[("docs/c.md", b"Fresh maintenance document.\n")])
        gc.collect()
        self.assertIsNone(old_ref(), "Obsolete _EnginePinState must not be strongly retained by pin cache")

        # 4. O(1) lifetime GPU guard aggregates preserve evicted peak temp & missing-power flag
        guard = GpuThermalGuard()
        guard._max_samples = 4
        with guard._lock:
            guard._append_sample_locked(GpuTelemetry(
                timestamp=1.0, gpu_index=0, name="TestGPU", temp_c=73.0, power_w=0.0,
                vram_used_mib=1000.0, vram_total_mib=24000.0, ac_online=True, power_missing=True,
            ))
            for i in range(6):
                guard._append_sample_locked(GpuTelemetry(
                    timestamp=2.0 + i, gpu_index=0, name="TestGPU", temp_c=60.0, power_w=100.0,
                    vram_used_mib=1000.0, vram_total_mib=24000.0, ac_online=True, power_missing=False,
                ))
        summ = guard.summary()
        self.assertEqual(summ["samples"], 7)
        self.assertEqual(summ["peak_temp_c"], 73.0)
        self.assertEqual(summ["power_missing_samples"], 1)
        self.assertIsNone(summ["est_gpu_joules"])



_V3D_FILES = {
    "docs/café, [v2] (final).txt": "Cobalt retention ledger keeps quarterly archives for café audits.\n".encode(),
    "notes/other.md": b"Independent scheduling notes for onboarding teams.\n",
    "notes/third.md": b"Cobalt pipeline telemetry dashboards.\n",
}
_V3D_STYLES = ("compact_facts", "free_form", "pointers_only")


def _wire(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class V3dChannelAndContractTests(unittest.TestCase):
    """Track A V3d: text-only lean-MCP channel, pinned wire contract, subquery rare reserve."""

    def _atlas(self, files: dict[str, bytes] = _V3D_FILES, *, legacy_lines: bool = False) -> Atlas:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(files.items()), withdraw_sources=[], rotate_epoch=True)
        if legacy_lines:  # pre-line-span snapshot: pointers carry byte spans only
            atlas.snapshot._p_lstart[:] = 0
            atlas.snapshot._p_lend[:] = 0
        return atlas

    def _golden(self, style: str, *, legacy: bool, hit: bool, identity: dict[str, str]) -> dict:
        third = {"source_id": "notes/third.md", "byte_start": 0, "byte_end": 38,
                 "sha256": "7143ab44918bdfb22ad0c0a0556a1c2015ce2d8fef1e7c49eb59f7e9ac418c1d",
                 "epoch_id": 1, "data_version": 1}
        cafe = {"source_id": "docs/café, [v2] (final).txt", "byte_start": 0, "byte_end": 67,
                "sha256": "b5659424e89f90beaa885e4ab6fae8c9b8dfa2393b6ea7364204896ca2f0c5c8",
                "epoch_id": 1, "data_version": 1}
        pointers = []
        for base, matched in ((third, ["cobalt"]), (cafe, ["cobalt", "retention", "ledger"])):
            item = dict(base)
            if not legacy:
                item.update(line_start=1, line_end=1)
            if style != "pointers_only":
                if not legacy:
                    item["indexed_lines"] = 1
                # Commit 2: a dense-only span with no query term carries `latent_only`, not `q_overlap: 0`.
                item.update({"matched": matched, "lane": "hybrid"} if hit else {"lane": "dense", "latent_only": True})
            pointers.append(item)
        payload: dict[str, Any] = {"pointers": pointers, "snapshot": {
            "epoch_id": 1, "data_version": 1, "n_sources": 3, "n_units": 3,
            "partial": False, "top_k_only": True, "live_disk": False, **identity,
        }}
        if style == "pointers_only":
            return payload
        if hit:
            payload["query_terms"] = {"ledger": [1, 1], "retention": [1, 1], "cobalt": [2, 2]}
        payload["score_tail"] = [0.032787, 0.032258, 0.015873, 2] if hit else [0.016393, 0.016129, 0.015873, 3]
        payload["dirs"] = [["notes", 2, 1], ["docs", 1, 1]]
        payload["unlisted_siblings"] = ["notes/other.md"]  # engine fact; no engine warnings on either query
        if style == "free_form":
            payload["orientation_text"] = "2 spans across 2 files in snapshot e1.v1."
        return payload

    def test_v3d_golden_wire_contract_across_styles_and_channels(self) -> None:
        kw = dict(evidence_set=True, hybrid_bm25=True, lean_mcp=True)
        for style in _V3D_STYLES:
            for legacy in (False, True):
                atlas = self._atlas(legacy_lines=legacy)
                default = OrientServer(atlas, output_style=style, **kw)
                opt_in = OrientServer(atlas, output_style=style, include_structured_content=True, **kw)
                for query, hit in (("cobalt retention ledger", True), ("zzzzqqqnothing", False)):
                    with self.subTest(style=style, legacy=legacy, query=query):
                        expected = self._golden(style, legacy=legacy, hit=hit,
                                                identity=_identity(atlas.head().payload))
                        out = default.call_orient({"query": query, "k": 2})
                        self.assertEqual(out["content"][0]["text"], _wire(expected))  # exact bytes
                        self.assertEqual(_bl(out), expected)
                        both = opt_in.call_orient({"query": query, "k": 2})
                        self.assertEqual(both["content"], out["content"])  # channel never changes the text
                        self.assertEqual(both["structuredContent"], expected)
            stale_expected = {"pointers": [], "snapshot": (
                {"epoch_id": None, "data_version": None, "n_sources": None, "n_units": None,
                 "partial": True, "top_k_only": True, "live_disk": False}
                if style == "pointers_only" else
                {"partial": True, "top_k_only": True, "live_disk": False, "generation_changed": True}
            )}
            with self.subTest(style=style, stale=True):
                stale = OrientServer(self._atlas(), output_style=style, **kw)._stale_generation_response()
                self.assertEqual(stale["content"][0]["text"], _wire(stale_expected))
                self.assertEqual(_bl(stale), stale_expected)
                self.assertFalse(stale["isError"])
                stale_on = OrientServer(self._atlas(), output_style=style, include_structured_content=True,
                                        **kw)._stale_generation_response()
                self.assertEqual(stale_on["structuredContent"], stale_expected)
            with self.subTest(style=style, empty=True):
                atlas = self._atlas({"docs/café, [v2] (final).txt": b"WithdrawThis9 unique evidence.\n"})
                server = OrientServer(atlas, output_style=style, **kw)
                atlas.maintain(withdraw_sources=["docs/café, [v2] (final).txt"])
                empty = {"pointers": [], "snapshot": {
                    "epoch_id": 1, "data_version": 2, "n_sources": 0, "n_units": 0,
                    "partial": False, "top_k_only": True, "live_disk": False,
                }}
                if style == "free_form":
                    empty["orientation_text"] = "0 spans across 0 files in snapshot e1.v2."
                out = server.call_orient({"query": "WithdrawThis9", "k": 2})
                self.assertEqual(out["content"][0]["text"], _wire(empty))

    # ---- Lean wire: engine unlisted_siblings / raw warnings (never on an empty snapshot or pointers_only) ----

    @staticmethod
    def _forged(atlas: Atlas, style: str, **overrides) -> tuple[OrientServer, OrientServer, OrientServer]:
        """(lean text-only, lean structured opt-in, legacy full) servers over a backend whose result dict
        carries `overrides` (a callable receives the real result)."""

        class Forging(AtlasBackend):
            def orient(self, query, **kwargs):
                res, receipt = super().orient(query, **kwargs)
                return _proxy_result(res, **{k: v(res) if callable(v) else v for k, v in overrides.items()}), receipt

        backend = Forging(atlas, evidence_set=True, hybrid_bm25=True)
        return (OrientServer(atlas, backend=backend, lean_mcp=True, output_style=style),
                OrientServer(atlas, backend=backend, lean_mcp=True, output_style=style,
                             include_structured_content=True),
                OrientServer(atlas, backend=backend))

    def test_lean_unlisted_siblings_capped_engine_ordered_late_pointers_excluded(self) -> None:
        atlas = self._atlas()
        call = {"query": "cobalt retention ledger", "k": 2}
        sibs = [f"notes/s{i}.md" for i in range(9)]
        for style in ("compact_facts", "free_form"):
            with self.subTest(style=style):
                # A Tier-1 adapter may append a pointer late: its source never reads as unlisted.
                lean, opt_in, legacy = self._forged(atlas, style,
                                                    unlisted_siblings=lambda res: [res.pointers[0].source_id, *sibs])
                out = lean.call_orient(call)
                self.assertEqual(_bl(out)["unlisted_siblings"], sibs[:6])
                both = opt_in.call_orient(call)
                self.assertEqual(both["content"], out["content"])
                self.assertEqual(both["structuredContent"], _bl(out))
                self.assertEqual(legacy.call_orient(call)["structuredContent"]["unlisted_siblings"], sibs)  # uncapped
                self.assertNotIn("unlisted_siblings", _bl(self._forged(atlas, style, unlisted_siblings=[])[0]
                                                         .call_orient(call)))
        po = self._forged(atlas, "pointers_only", unlisted_siblings=sibs, warnings=["UNCOVERED_FACET"])[0]
        self.assertEqual(set(_bl(po.call_orient(call))), {"pointers", "snapshot"})

    def test_lean_warnings_are_raw_engine_tokens_on_a_live_snapshot_only(self) -> None:
        atlas = self._atlas()
        call = {"query": "cobalt retention ledger", "k": 2}
        toks = ["UNCOVERED_FACET", "PARTIAL_FRONTIER"]
        for style in ("compact_facts", "free_form"):
            with self.subTest(style=style):
                lean, opt_in, legacy = self._forged(atlas, style, warnings=toks)
                out = lean.call_orient(call)
                text = out["content"][0]["text"]
                self.assertEqual(_bl(out)["warnings"], toks)
                self.assertNotIn(mcp_orient.ABSENCE_CLAUSE, text)
                self.assertNotIn("NOT exhaustive", text)
                self.assertEqual(opt_in.call_orient(call)["structuredContent"], _bl(out))
                self.assertEqual(legacy.call_orient(call)["structuredContent"]["warnings"][-1],
                                 mcp_orient.ABSENCE_CLAUSE)  # the legacy wire keeps its prose
                self.assertNotIn("warnings", _bl(self._forged(atlas, style, warnings=[])[0].call_orient(call)))
        # n_units == 0: the engine does warn, yet the lean wire stays the fixed empty contract.
        empty = self._atlas({"docs/x.txt": b"WithdrawThis9 unique evidence.\n"})
        empty.maintain(withdraw_sources=["docs/x.txt"])
        call_e = {"query": "WithdrawThis9", "k": 2}
        kw = dict(evidence_set=True, hybrid_bm25=True)
        legacy_w = OrientServer(empty, **kw).call_orient(call_e)["structuredContent"]["warnings"]
        self.assertTrue(set(legacy_w) - {mcp_orient.ABSENCE_CLAUSE}, legacy_w)  # premise: raw engine tokens exist
        for style in _V3D_STYLES:
            with self.subTest(style=style, empty=True):
                sc = _bl(OrientServer(empty, lean_mcp=True, output_style=style, **kw).call_orient(call_e))
                self.assertEqual(sc["snapshot"]["n_units"], 0)
                self.assertNotIn("warnings", sc)
                self.assertNotIn("unlisted_siblings", sc)

    def test_lean_unlisted_siblings_never_leak_secret_or_withdrawn_paths(self) -> None:
        from atlas import engine as engine_mod
        from atlas.chunk import is_secret_path_v3

        visible = [f"vault/note_{i}.md" for i in range(8)]
        # Both rules withhold the first two; each of the last two is caught by ONE lineage's rule only
        # (sorted ahead of the notes so the version-only rule would surface it as a sibling).
        v3_only, v2_only = "vault/zz_ab3d4ef6ghij.md", "vault/\u0130sk_live_abcdef123456.md"
        secret = ("vault/sk_live_abc123.txt", "vault/ghp_1234567890abcdef.env", v3_only, v2_only)
        frags = ("sk_live_abc123", "ghp_1234567890abcdef", "ab3d4ef6ghij", "sk_live_abcdef123456")
        self.assertEqual([s for s in secret[:2] if not is_secret_path_v3(s)], [])
        self.assertEqual([is_secret_path_v3(v3_only), engine_mod._secret_like_path(v3_only, version=2)], [True, False])
        self.assertEqual([is_secret_path_v3(v2_only), engine_mod._secret_like_path(v2_only, version=2)], [False, True])
        sources = [(sid, f"quokka ledger vault routing marker{i}\n".encode())
                   for i, sid in enumerate((*visible, *secret))]
        sources += [(f"misc/f{i}.md", f"filler topic{i} orchard pruning\n".encode()) for i in range(4)]
        enc = HashingEncoder(dim=64)
        gone = visible[-1]
        for tv in (1, 2, 3):  # cross-version custody: a v1/v2 pin withholds the same paths as a v3 pin
            atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc, tokenizer_version=tv), enc)
            atlas.maintain(withdraw_sources=[gone])
            for style in ("compact_facts", "free_form"):
                with self.subTest(tokenizer_version=tv, style=style):
                    server = OrientServer(atlas, lean_mcp=True, output_style=style, include_structured_content=True,
                                          evidence_set=True, hybrid_bm25=True)
                    out = server.call_orient({"query": "quokka ledger vault routing", "k": 1})
                    sc = out["structuredContent"]
                    self.assertEqual(sc, json.loads(out["content"][0]["text"]))  # channel parity
                    self.assertTrue(sc.get("unlisted_siblings"), sc)
                    self.assertLessEqual(len(sc["unlisted_siblings"]), 6)
                    live_public = {*visible[:-1], *(sid for sid, _ in sources if sid.startswith("misc/"))}
                    self.assertTrue(set(sc["unlisted_siblings"]) <= live_public, sc["unlisted_siblings"])
                    wire = json.dumps(out, ensure_ascii=False)
                    self.assertEqual([f for f in frags if f in wire], [])
                    self.assertNotIn(gone, wire)

    def test_tools_list_preserves_source_id_path_guidance(self) -> None:
        atlas = self._atlas()
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        guidance = (
            "Resolve source_id relative to the indexed corpus root; preserve every directory component exactly as returned."
        )
        for lean in (False, True):
            for style in _V3D_STYLES:
                with self.subTest(lean_mcp=lean, output_style=style):
                    server = OrientServer(atlas, lean_mcp=lean, output_style=style)
                    tool = server.handle(request)["result"]["tools"][0]
                    self.assertIn(guidance, tool["description"])

    def test_v3d_text_only_default_opt_in_and_legacy_guard(self) -> None:
        atlas = self._atlas()
        call = {"query": "cobalt retention ledger", "k": 2}
        with self.assertRaisesRegex(ValueError, "text-only mode requires lean_mcp=True"):
            OrientServer(atlas, include_structured_content=False)
        for flag in (None, True):
            legacy = OrientServer(atlas, include_structured_content=flag)
            self.assertTrue(legacy.include_structured_content)
            self.assertEqual(list(legacy.call_orient(call)), ["content", "structuredContent", "isError"])
            self.assertEqual(list(legacy._stale_generation_response()), ["content", "structuredContent", "isError"])
        kw = dict(evidence_set=True, hybrid_bm25=True, lean_mcp=True)
        for style in _V3D_STYLES:
            with self.subTest(style=style):
                default, off, on = (OrientServer(atlas, output_style=style, include_structured_content=flag, **kw)
                                    for flag in (None, False, True))
                self.assertEqual((default.include_structured_content, off.include_structured_content,
                                  on.include_structured_content), (False, False, True))
                r_default, r_off, r_on = (s.call_orient(call) for s in (default, off, on))
                self.assertEqual(list(r_default), ["content", "isError"])
                self.assertEqual(r_default, r_off)
                self.assertEqual(list(r_on), ["content", "structuredContent", "isError"])
                self.assertEqual(r_on["content"], r_default["content"])
                self.assertEqual(r_on["structuredContent"], json.loads(r_on["content"][0]["text"]))
                for server in (default, on, OrientServer(atlas)):
                    listing = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                    self.assertNotIn("outputSchema", json.dumps(listing))
                    # Commit 2: every listing (lean and default) carries standard MCP `annotations`.
                    self.assertEqual(sorted(listing["result"]["tools"][0]),
                                     ["annotations", "description", "inputSchema", "name"])

        for flag in (None, True):  # busy and tool-execution errors never carry structuredContent
            server = OrientServer(atlas, include_structured_content=flag, orient_wait_s=0.0, **kw)
            self.assertTrue(server._orient_lock.acquire())
            try:
                busy = server.call_orient(call)
            finally:
                server._orient_lock.release()
            self.assertEqual(busy, {"content": [{"type": "text", "text": "atlas_orient busy: inference queue timeout"}],
                                    "isError": True})
            err = io.StringIO()
            with (mock.patch.object(server.backend, "orient", side_effect=RuntimeError("backend exploded")),
                  contextlib.redirect_stderr(err)):
                failed = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                        "params": {"name": "atlas_orient", "arguments": call}})["result"]
            # Commit 3c: opaque wire text; the exception detail reaches the operator's stderr only.
            self.assertEqual(failed, {"content": [{"type": "text", "text": "atlas_orient failed: internal error"}],
                                      "isError": True})
            self.assertNotIn("exploded", json.dumps(failed))
            self.assertIn("RuntimeError: backend exploded", err.getvalue())
            for bad in ({"query": ""}, {"query": "x", "k": 999}, {"query": "x", "subqueries": [""]}):  # Commit 2: [] is valid
                reply = server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                       "params": {"name": "atlas_orient", "arguments": bad}})
                self.assertEqual(reply["error"]["code"], -32602, bad)
                self.assertNotIn("result", reply)

    def test_v3d_cli_structured_content_flag(self) -> None:
        ap = mcp_orient._build_parser()
        self.assertFalse(ap.parse_args(["--index", "x"]).structured_content)
        self.assertTrue(ap.parse_args(["--index", "x", "--lean-mcp"]).lean_mcp)
        self.assertTrue(ap.parse_args(["--index", "x", "--lean-mcp", "--structured-content"]).structured_content)
        # --lean-mcp is the only spelling of the mode (no alias flags).
        self.assertEqual([a.option_strings for a in ap._actions if a.dest == "lean_mcp"], [["--lean-mcp"]])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            ap.parse_args(["--index", "x", "--no-structured-content"])  # legacy custody can never be dropped

    def _stdio(self, idx: Path, *flags: str) -> list[dict]:
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "atlas_orient", "arguments": {"query": "cobalt retention ledger", "k": 2}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
             "params": {"name": "atlas_orient", "arguments": {"query": "", "k": 2}}},
        ]
        proc = subprocess.run(
            [sys.executable, "-B", "-P", "-m", "atlas.mcp_orient", "--index", str(idx), "--encoder", "hash", *flags],
            input="".join(json.dumps(r) + "\n" for r in reqs), capture_output=True, text=True, encoding="utf-8",
            cwd=REPO_ROOT, env={**os.environ, "PYTHONPATH": str(REPO_ROOT)}, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        replies = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual([r["id"] for r in replies], [1, 2, 3, 4])
        return replies

    def test_v3d_stdio_text_only_default_and_structured_opt_in(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        self._atlas().save(tmp / "idx")
        identity = _identity(Atlas.load(tmp / "idx", HashingEncoder(dim=64)).head().payload)
        self.assertEqual(set(identity), set(_IDENTITY_KEYS[:2]))  # a saved generation names its manifest only
        base = ("--evidence-set", "--hybrid-bm25", "--lean-mcp")
        _, listing, call, bad = self._stdio(tmp / "idx", *base)
        self.assertNotIn("outputSchema", json.dumps(listing))
        self.assertEqual(_bl(call["result"]), self._golden("compact_facts", legacy=False, hit=True, identity=identity))
        self.assertEqual(bad["error"]["code"], -32602)
        _, listing_on, call_on, bad_on = self._stdio(tmp / "idx", *base, "--structured-content")
        self.assertNotIn("outputSchema", json.dumps(listing_on))
        self.assertEqual(call_on["result"]["content"], call["result"]["content"])
        self.assertEqual(call_on["result"]["structuredContent"], _bl(call["result"]))
        self.assertEqual(bad_on["error"]["code"], -32602)

    # Item 4: subquery terms feed ONLY the tail_lift rare-term reserve -----------------------
    _RARE_QUERY = "Alpha storage policy"
    _RARE_SUBS = ["Beta deployment zircon77", "Gamma rollout pathquartz88"]
    _WITNESSES = {"w/body.md", "w/pathquartz88.md"}

    def _rare_atlas(self) -> Atlas:
        files = {f"fill/doc_{i:02d}.md": (
            f"Alpha storage policy filler record {i} beta deployment gamma rollout.\n").encode() for i in range(12)}
        files["w/body.md"] = b"Unrelated witness narrative mentions zircon77 exactly once.\n"  # body-only witness
        files["private_sk-live/body.md"] = files["w/body.md"]  # secret exact-SHA alias of the body witness
        files["w/pathquartz88.md"] = b"Plain unrelated witness narrative without the key term.\n"  # path-only
        return TailLiftAndLeanMcpTests._build_atlas(self, files)

    def _rare_run(self, atlas: Atlas, k: int, *, expand: bool = True, path_postings: Any = None):
        """Controlled pool: zero dense lanes and fixed BM25 scores where both witnesses score 0 in
        every facet, so a witness can only enter through the rare-term reserve."""
        import numpy as np
        from atlas import engine as engine_mod

        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        real_encode = atlas.encoder.encode_queries
        whole_only = engine_mod._rare_reserve_terms

        def scores(text, *args, **kwargs):
            out = np.zeros(state.n_active, dtype=np.float64)
            for pos, uid in enumerate(state.active_ids):
                sid = state.pointers[int(uid)].source_id
                if sid.startswith("fill/"):
                    out[pos] = 100.0 - int(sid[-5:-3])
            return out

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(
                atlas.encoder, "encode_queries",
                side_effect=lambda t: np.zeros_like(np.asarray(real_encode(t), dtype=np.float32))))
            stack.enter_context(mock.patch(
                "atlas.engine._EnginePinState.center_vector",
                new=lambda pin, v: np.zeros_like(np.asarray(v, dtype=np.float32))))
            stack.enter_context(mock.patch.object(atlas, "_bm25_for", return_value=bm25))
            stack.enter_context(mock.patch.object(bm25, "scores_bm25f", side_effect=scores))
            if path_postings is not None:
                bm25._ensure_path_index(state)
                stack.enter_context(mock.patch.object(bm25, "path_postings", path_postings(bm25.path_postings)))
            if not expand:  # toggles ONLY subquery rare-term expansion; pool/scores/facets/fill unchanged
                stack.enter_context(mock.patch.object(
                    engine_mod, "_rare_reserve_terms", side_effect=lambda q, s=(), v=1: whole_only(q, (), v)))
            return atlas.orient(self._RARE_QUERY, subqueries=self._RARE_SUBS, k=k, evidence_set=True,
                                hybrid_bm25=True, fusion_mode="tail_lift", max_per_source=1)

    def test_v3d_subquery_rare_terms_paired_control(self) -> None:
        from atlas.engine import _rare_reserve_terms

        self.assertEqual(_rare_reserve_terms("Alpha storage policy"), ["alpha", "storage", "policy"])
        self.assertEqual(_rare_reserve_terms("q one", ["zircon77 token=sk-live-deadbeef1234567890", "one"]),
                         ["one", "zircon77"])
        atlas = self._rare_atlas()
        on, off = self._rare_run(atlas, 8), self._rare_run(atlas, 8, expand=False)
        on_src = [p.source_id for p in on.pointers]
        off_src = [p.source_id for p in off.pointers]
        self.assertEqual(self._WITNESSES & set(on_src), self._WITNESSES)  # admitted via the rare reserve
        self.assertFalse(self._WITNESSES & set(off_src))  # and gone without subquery expansion
        self.assertEqual(on_src[:5], off_src[:5])  # facet winners + fused fill (main_cap=5) identical across the pair
        self.assertFalse(any("sk-live" in s for s in on_src))  # safe alias, never the secret copy
        for i, sid in enumerate(on_src):
            self.assertEqual(len(on.pointer_matched_terms[i]), on.pointer_q_overlap[i])
            if sid in self._WITNESSES:
                self.assertEqual(on.pointer_lanes[i], "lex")
                # matched == q_overlap terms: the one subquery term each witness carries (body / path)
                expected_term = "zircon77" if sid == "w/body.md" else "pathquartz88"
                self.assertEqual(on.pointer_matched_terms[i], (expected_term,))
                self.assertEqual(on.pointer_q_overlap[i], 1)
            else:
                self.assertEqual(
                    on.pointer_matched_terms[i],
                    ("alpha", "storage", "policy", "beta", "deployment", "gamma", "rollout"),
                )
                self.assertEqual(on.pointer_q_overlap[i], 7)
        small = [p.source_id for p in self._rare_run(atlas, 4).pointers]  # one rare slot: lowest (df, term)
        self.assertEqual(small[-1], "w/pathquartz88.md")
        self.assertNotIn("w/body.md", small)
        self.assertFalse(self._WITNESSES & {p.source_id for p in self._rare_run(atlas, 4, expand=False).pointers})
        self.assertFalse(self._WITNESSES & {p.source_id for p in self._rare_run(atlas, 2).pointers})

        recorded: list[tuple[str, int]] = []

        class _Spy(dict):
            def get(self, key, *default):
                recorded.append((key, len(default)))
                return super().get(key, *default)

        self._rare_run(atlas, 8, path_postings=_Spy)
        self.assertEqual({key for key, n in recorded if n == 0},  # dense-reserve path exclusion: get(term)
                         {"alpha", "storage", "policy", "beta", "deployment", "zircon77",  # whole query AND
                          "gamma", "rollout", "pathquartz88"})  # every subquery (scrubbed canonical terms)
        self.assertTrue({"zircon77", "pathquartz88"} <= {key for key, n in recorded if n == 1})  # rare reserve

        atlas.maintain(withdraw_sources=["w/body.md"])
        after = [p.source_id for p in self._rare_run(atlas, 8).pointers]
        self.assertNotIn("w/body.md", after)
        self.assertIn("w/pathquartz88.md", after)
        self.assertFalse(any("sk-live" in s for s in after))  # the secret alias never stands in


class TcpLeanMcpDaemonTests(_TcpDaemonBase):
    FLAGS = ("--evidence-set", "--hybrid-bm25", "--lean-mcp")

    def test_warm_daemon_and_proxy_are_text_only_by_default(self) -> None:
        proc = self._proxy(self.TOKEN)
        init, call, bad = self._session(proc, {"query": "refund within thirty days", "k": 2}, {"query": "", "k": 2})
        self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
        self.assertFalse(call["result"]["isError"])
        payload = _bl(call["result"])
        self.assertTrue(payload["pointers"])
        self.assertEqual(set(payload["pointers"][0]) >= {"source_id", "byte_start", "byte_end", "sha256",
                                                          "epoch_id", "data_version"}, True)
        self.assertEqual(bad["error"]["code"], -32602)
        self.assertEqual(proc.wait(timeout=20), 0)
        self.daemon.stdin.close()
        self.assertEqual(self.daemon.wait(timeout=20), 0)



class _MatvecCountingZ(__import__("numpy").ndarray):
    """z_matrix view logging every GEMV (2-D Z @ 1-D vector) by the vector's exact bytes."""

    log: list[bytes] = []

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        import numpy as np

        if (ufunc is np.matmul and method == "__call__" and len(inputs) == 2
                and isinstance(inputs[0], _MatvecCountingZ) and inputs[0].ndim == 2 and np.ndim(inputs[1]) == 1):
            _MatvecCountingZ.log.append(np.asarray(inputs[1]).tobytes())
        args = [np.asarray(x) if isinstance(x, _MatvecCountingZ) else x for x in inputs]
        if "out" in kwargs:
            kwargs["out"] = tuple(np.asarray(x) if isinstance(x, _MatvecCountingZ) else x for x in kwargs["out"])
        return getattr(ufunc, method)(*args, **kwargs)


class _FreshKeyVector(__import__("numpy").ndarray):
    """A centered query vector whose cache key never repeats: forces the pre-cache recompute path."""

    def tobytes(self, order="C"):
        return os.urandom(32)


def _strip_timing(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_timing(v) for k, v in obj.items() if not k.endswith("_ms")}
    if isinstance(obj, (list, tuple)):
        return [_strip_timing(v) for v in obj]
    return obj


class V3eDenseCacheTests(unittest.TestCase):
    """Track A V3e Item 3: one exact FP32 `Z @ q_cent` GEMV per distinct vector inside `_evidence_once`."""

    QUERIES = (
        ("plain", "refund policy approval manager", {}),
        ("autosplit", "refund policy approval; walrus ledger routing; incident priority escalation", {}),
        ("subq", "budget deadline", {"subqueries": ["quokka zephyr", "w12 w55 w30"]}),
        ("natural", "which refund policy applies and who is the approval manager for incident escalation", {}),
    )
    CONFIGS = (
        ("rrf", dict(evidence_set=True, hybrid_bm25=True)),
        ("rrf_cap", dict(evidence_set=True, hybrid_bm25=True, max_per_source=1, folder_diversity=True)),
        ("rrf_sig", dict(evidence_set=True, hybrid_bm25=True, sig_2hop=True)),
        ("dense_only", dict(evidence_set=True)),
        ("tail", dict(evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift", tail_sources=6)),
        ("tail_csr", dict(evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift", tail_sources=6,
                          csr_tail=True, dedup_revisions=True, max_per_source=1)),
        ("tail_sig", dict(evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift", sig_2hop=True)),
    )

    def _sources(self) -> list[tuple[str, bytes]]:
        import random

        rng = random.Random(7)
        vocab = [f"w{i}" for i in range(60)] + [
            "refund", "policy", "walrus", "ledger", "routing", "escalation", "incident", "priority",
            "approval", "manager", "quokka", "zephyr", "budget", "deadline"]
        src = []
        for i in range(48):
            lines = [" ".join(rng.choice(vocab) for _ in range(rng.randint(5, 12))) for _ in range(rng.randint(2, 18))]
            src.append((f"f{i % 5}/s{i % 2}/doc{i:02d}.md", ("\n".join(lines) + "\n").encode()))
        for j in range(6):  # exact-sha ties and near-duplicate near-ties
            src.append((f"dup/copy{j}.md", src[j * 4][1]))
            src.append((f"near/near{j}.md", src[j * 4][1] + b"tail line\n"))
        return src

    def _atlas(self) -> Atlas:
        from atlas import engine as engine_mod

        real = engine_mod._capture_engine_pin

        def counting(snapshot):
            state = real(snapshot)
            return replace(state, z_matrix=state.z_matrix.view(_MatvecCountingZ))

        patcher = mock.patch.object(engine_mod, "_capture_engine_pin", side_effect=counting)
        patcher.start()
        self.addCleanup(patcher.stop)
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=self._sources(), rotate_epoch=True)
        return atlas

    def _orient(self, atlas: Atlas, q: str, kw: dict) -> tuple[dict, list[str], Counter]:
        from collections import Counter

        _MatvecCountingZ.log = []
        res = atlas.orient(q, k=8, **kw)
        return _strip_timing(res.to_dict()), [float(x).hex() for x in res.pointer_scores], Counter(_MatvecCountingZ.log)

    def test_cached_columns_are_bit_identical_with_one_gemv_per_vector(self) -> None:
        from atlas.engine import _EnginePinState

        atlas = self._atlas()
        real_center = _EnginePinState.center_vector
        saw_redundant = False
        for qn, q, extra in self.QUERIES:
            for cn, kw in self.CONFIGS:
                with self.subTest(query=qn, config=cn):
                    cached, cached_hex, counts = self._orient(atlas, q, {**kw, **extra})
                    self.assertTrue(counts)
                    self.assertEqual(max(counts.values()), 1, "one Z @ q_cent per distinct vector")
                    with mock.patch.object(_EnginePinState, "center_vector", autospec=True,
                                           side_effect=lambda st, x: real_center(st, x).view(_FreshKeyVector)):
                        ref, ref_hex, ref_counts = self._orient(atlas, q, {**kw, **extra})
                    saw_redundant = saw_redundant or max(ref_counts.values()) >= 3
                    self.assertEqual(cached_hex, ref_hex)  # 0 ULP: identical score bits
                    self.assertEqual(cached, ref)  # identical pointers, roles, lanes, hot_bands, notes
                    self.assertFalse(cached["partial"])
        self.assertTrue(saw_redundant, "the uncached path recomputes the same GEMV 3+ times")

    def test_cached_column_is_read_only_and_discarded_on_pin_retry(self) -> None:
        atlas = self._atlas()
        real = Atlas._orient_once
        seen: list[tuple[int, Any]] = []

        def spy(self_, query, q_raw, state, **kw):
            dense = kw.get("precomputed_dense")
            seen.append((id(state), dense))
            if len(seen) == 1:  # a concurrent writer publishes a new pin mid-callback
                t = threading.Thread(target=lambda: atlas.maintain(
                    add_or_edit_sources=[("late/refund_late.md", b"refund policy approval manager late entry\n")]))
                t.start()
                t.join(30)
                self.assertFalse(t.is_alive())
            return real(self_, query, q_raw, state, **kw)

        with mock.patch.object(Atlas, "_orient_once", autospec=True, side_effect=spy):
            res = atlas.orient("refund policy approval manager", k=8, evidence_set=True, hybrid_bm25=True)
        self.assertFalse(res.partial)
        states = [sid for sid, _ in seen]
        self.assertEqual(len(set(states)), 2)  # first pin, then exactly one retry on the new pin
        n_new = atlas.head().payload.n_active
        for sid, dense in seen:
            self.assertIsNotNone(dense)
            self.assertFalse(dense.flags.writeable)  # consumers can never mutate the cache
        self.assertTrue(all(d.shape == (n_new,) for sid, d in seen if sid == states[-1]))
        self.assertTrue(all(d.shape == (n_new - 1,) for sid, d in seen if sid == states[0]))
        fresh = atlas.orient("refund policy approval manager", k=8, evidence_set=True, hybrid_bm25=True)
        self.assertEqual(_strip_timing(res.to_dict()), _strip_timing(fresh.to_dict()))
        self.assertIn("late/refund_late.md", {p.source_id for p in res.pointers})

    def test_lexical_only_never_builds_dense_columns(self) -> None:
        atlas = self._atlas()
        _, _, counts = self._orient(atlas, "refund policy approval", dict(evidence_set=True, hybrid_bm25=True,
                                                                         lexical_only=True))
        self.assertEqual(sum(counts.values()), 0)

    def _cad21_spy(self) -> list[int]:
        """Counts `cand_term_matrix` builds (built strictly behind the Cad21 structural gate)."""
        from atlas.engine import _BinaryBM25

        calls: list[int] = []
        real = _BinaryBM25.cand_term_matrix
        patcher = mock.patch.object(_BinaryBM25, "cand_term_matrix", autospec=True,
                                    side_effect=lambda *a, **kw: (calls.append(1), real(*a, **kw))[1])
        patcher.start()
        self.addCleanup(patcher.stop)
        return calls

    def test_active_cad21_and_non_residual_anchor_keep_one_gemv_per_vector(self) -> None:
        from atlas.engine import _EnginePinState

        atlas = self._atlas()
        calls = self._cad21_spy()
        real_center = _EnginePinState.center_vector
        real_ev = Atlas._evidence_once
        foreign = HashingEncoder(dim=64).encode_queries(["walrus ledger routing escalation"])[0]

        def non_residual(self_, *a, **kw):  # a whole-query anchor that is NOT any facet / residual row
            return real_ev(self_, *a, **{**kw, "q_anchor": foreign, "residual": False})

        for anchor in ("default", "non_residual"):
            for qn, q, extra in (self.QUERIES[0], self.QUERIES[3]):
                for cn, kw in self.CONFIGS[4:]:
                    with self.subTest(anchor=anchor, query=qn, config=cn), contextlib.ExitStack() as stack:
                        if anchor == "non_residual":
                            stack.enter_context(mock.patch.object(Atlas, "_evidence_once", autospec=True,
                                                                  side_effect=non_residual))
                        calls.clear()
                        cached, cached_hex, counts = self._orient(atlas, q, {**kw, **extra})
                        self.assertEqual(len(calls), 1, "Cad21 is active on a single-facet hybrid tail_lift call")
                        self.assertEqual(max(counts.values()), 1, "one Z @ q_cent per distinct vector")
                        if anchor == "non_residual":
                            state = atlas.head().payload
                            self.assertEqual(counts[real_center(state, foreign).tobytes()], 1)  # a cache miss, once
                        with mock.patch.object(_EnginePinState, "center_vector", autospec=True,
                                               side_effect=lambda st, x: real_center(st, x).view(_FreshKeyVector)):
                            ref, ref_hex, _ = self._orient(atlas, q, {**kw, **extra})
                        self.assertEqual(cached_hex, ref_hex)
                        self.assertEqual(cached, ref)

    def test_cad21_pin_retry_rebuilds_its_term_matrix_on_the_new_pin(self) -> None:
        for anchor in ("default", "non_residual"):
            with self.subTest(anchor=anchor):
                self._pin_retry(anchor)
            self.doCleanups()  # unpatch before the next anchor mode re-patches the same attributes

    def _pin_retry(self, anchor: str) -> None:
        atlas = self._atlas()
        calls = self._cad21_spy()
        real = Atlas._orient_once
        seen: list[int] = []
        kw = dict(evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift")
        if anchor == "non_residual":  # a whole-query anchor that is NOT any facet / residual row
            foreign = HashingEncoder(dim=64).encode_queries(["walrus ledger routing escalation"])[0]
            real_ev = Atlas._evidence_once
            patcher = mock.patch.object(Atlas, "_evidence_once", autospec=True, side_effect=lambda s_, *a, **k: real_ev(
                s_, *a, **{**k, "q_anchor": foreign, "residual": False}))
            patcher.start()
            self.addCleanup(patcher.stop)

        def spy(self_, query, q_raw, state, **okw):
            seen.append(id(state))
            if len(seen) == 1:
                t = threading.Thread(target=lambda: atlas.maintain(
                    add_or_edit_sources=[("late/refund_late.md", b"refund policy approval manager late entry\n")]))
                t.start()
                t.join(30)
                self.assertFalse(t.is_alive())
            self.assertFalse(okw["precomputed_dense"].flags.writeable)
            return real(self_, query, q_raw, state, **okw)

        with mock.patch.object(Atlas, "_orient_once", autospec=True, side_effect=spy):
            res = atlas.orient("refund policy approval manager", k=8, **kw)
        self.assertEqual(len(set(seen)), 2)
        self.assertEqual(len(calls), 2)  # one Cad21 term matrix per attempt, never reused across pins
        self.assertFalse(res.partial)
        fresh = atlas.orient("refund policy approval manager", k=8, **kw)
        self.assertEqual(_strip_timing(res.to_dict()), _strip_timing(fresh.to_dict()))
        self.assertIn("late/refund_late.md", {p.source_id for p in res.pointers})


_V3E_SECRET_TEXTS = (  # every Rev 13 custody fixture
    "note(ref_4111111111111111european)", "note(ref.4111.1111.1111.1111usd2)", "note(ref.v4111.1111.1111.1111)",
    "note(ref.4111.1111.1111.1111usd)", "note(ref_4111-1111-1111-1111)", "note(ref.4111.1111.1111.1111)",
    "note(ref.4111--1111-1111-1111)", "note(ref_4111_1111_1111_1111)", "note(api-4111-1111-1111-1111)",
    "v4111.1111.1111.1111", "note(ref:4111-1111-1111-1111)", "note(3141.2718.1618.1414)", "note(api-keysecret)",
    "note(sk-live-abc123)", "apikey123", "123,456,789,012", "deadbeefcafebabe", "qzvwxkjhgfdsamnbtr",
    "qawesirutyopldfghjcvbnzm",
)
_V3E_SECRET_PIECES = ("4111", "1111", "3141", "2718", "1618", "1414", "keysecret", "abc123", "apikey", "456,789",
                      "deadbeef", "cafebabe", "qzvwxkjhgfdsamnbtr", "qawesirutyopldfghjcvbnzm", "european", "usd")
# Every key whose value (or list items) a live response fills with a timing or a score, dumped from
# real responses in all three serving modes; `*_ms` covers any future timing field.
_NUMERIC_NOISE_KEYS = frozenset(("backend_wall_ms", "encode_ms", "orient_ms", "route_ms", "elapsed_ms", "total_ms",
                                 "pointer_scores", "score_tail", "score", "cos"))


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _without_numeric_noise(obj: Any, key: str | None = None) -> Any:
    """`obj` with ONLY numeric values at known timing/score keys nulled (JSON-in-string included), so
    a substring check for secret digits never flakes on `encode_ms=1.1114` or a score `0.31415`.
    Strings are never erased: `{"user_ms": "abc123"}` survives untouched."""
    noisy = key is not None and (key in _NUMERIC_NOISE_KEYS or key.endswith("_ms"))
    if isinstance(obj, dict):
        return {k: _without_numeric_noise(v, str(k)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_without_numeric_noise(v, key) for v in obj]
    if noisy and _is_number(obj):
        return None
    if isinstance(obj, str) and obj[:1] in "{[":
        try:
            return json.dumps(_without_numeric_noise(json.loads(obj), key))
        except ValueError:
            return obj
    return obj


class NumericNoiseHelperTests(unittest.TestCase):
    def test_only_numeric_values_at_known_keys_are_normalized(self) -> None:
        raw = {"user_ms": "abc123", "encode_ms": 1.4111, "score": 3, "flag_ms": True, "note": "4111 1111",
               "pointer_scores": [0.4111, "x4111"], "nested": {"orient_ms": 7, "label": "1414"}}
        want = {"user_ms": "abc123", "encode_ms": None, "score": None, "flag_ms": True, "note": "4111 1111",
                "pointer_scores": [None, "x4111"], "nested": {"orient_ms": None, "label": "1414"}}
        self.assertEqual(_without_numeric_noise(raw), want)
        self.assertEqual(_without_numeric_noise({"user_ms": "abc123"}), {"user_ms": "abc123"})
        channel = {"content": [{"type": "text", "text": json.dumps(raw)}]}
        got = json.loads(_without_numeric_noise(channel)["content"][0]["text"])
        self.assertEqual(got, want)
        self.assertIn("abc123", json.dumps(_without_numeric_noise(channel)))


class V3eCad21ServingTests(unittest.TestCase):
    """Rev 13 Item 2: Cad21 gate/order/fallback, CLI -> server -> backend -> pin switch, receipt stamping."""

    KW = dict(evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift")

    def _atlas(self) -> Atlas:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=V3eDenseCacheTests._sources(None), rotate_epoch=True)
        return atlas

    def _spy_matrix(self) -> list[int]:
        return V3eDenseCacheTests._cad21_spy(self)

    def test_structural_gate(self) -> None:
        atlas = self._atlas()
        calls = self._spy_matrix()
        q = "refund policy approval manager"
        for label, query, kw, want in (
            ("active", q, dict(self.KW, k=8), 1),
            ("k=4 boundary", q, dict(self.KW, k=4), 1),
            ("switched off", q, dict(self.KW, k=8, diversify_cad21=False), 0),
            ("k<4", q, dict(self.KW, k=3), 0),
            ("rrf fusion", q, dict(evidence_set=True, hybrid_bm25=True, k=8), 0),
            ("no hybrid", q, dict(evidence_set=True, fusion_mode="tail_lift", k=8), None),  # Commit 2.1: fails closed
            ("lexical only", q, dict(self.KW, k=8, lexical_only=True), 1),  # Commit 2: Cad21 runs at dense_weight=0
            ("subqueries", q, dict(self.KW, k=8, subqueries=["walrus ledger"]), 0),
            ("auto-split facets", "refund policy approval; walrus ledger routing", dict(self.KW, k=8), 0),
        ):
            with self.subTest(case=label):
                calls.clear()
                if want is None:
                    with self.assertRaises(ValueError):
                        atlas.orient(query, **kw)
                    want = 0
                else:
                    atlas.orient(query, **kw)
                self.assertEqual(len(calls), want)

    def test_top2_order_coverage_decay_and_switch_effect(self) -> None:
        import numpy as np

        from atlas import engine as engine_mod

        atlas = self._atlas()
        changed = False
        for q in ("refund policy approval manager", "walrus ledger routing escalation",
                  "incident priority escalation quokka", "budget deadline zephyr w12"):
            ws: list[np.ndarray] = []
            real = engine_mod._bm25f_weighted
            with self.subTest(query=q), mock.patch.object(
                    engine_mod, "_bm25f_weighted",
                    side_effect=lambda cb, cp, h, w, **kw: (ws.append(np.array(w)), real(cb, cp, h, w, **kw))[1]):
                on = atlas.orient(q, k=8, **self.KW)
            off = atlas.orient(q, k=8, diversify_cad21=False, **self.KW)
            on_ids, off_ids = [p.unit_id for p in on.pointers], [p.unit_id for p in off.pointers]
            changed = changed or on_ids != off_ids
            # Emitted order: admitted Top-2 by (-total, u), then interleaved admission order (no hop-2 here).
            self.assertNotIn("hop2", on.pointer_roles)
            key = [(-s, u) for s, u in zip(on.pointer_scores, on_ids)]
            self.assertEqual(key[:2], sorted(key[:2]))
            self.assertEqual(off_ids, [u for _, u in sorted((-s, u) for s, u in zip(off.pointer_scores, off_ids))])
            self.assertEqual(on_ids[0], off_ids[0])  # the facet winner is untouched by the selector
            self.assertTrue(set(on_ids[:2]) <= set(off_ids))  # Top-2 = facet winner + pooled reference
            # Labels describe the unit, never the selector that admitted it.
            off_meta = {u: (r, ln) for u, r, ln in zip(off_ids, off.pointer_roles, off.pointer_lanes)}
            for u, r, ln in zip(on_ids, on.pointer_roles, on.pointer_lanes):
                if u in off_meta:
                    self.assertEqual((r, ln), off_meta[u])
            # Decayed weights: max(floor, gamma ** coverage), coverage already counts the admitted Top-2,
            # and coverage only grows across the shared cadence.
            self.assertTrue(ws)
            allowed = {max(0.05, 0.25 ** c) for c in range(64)}
            self.assertTrue(np.any(ws[0] < 1.0))
            for w in ws:
                self.assertTrue(all(float(x) in allowed for x in w))
            for w0, w1 in zip(ws, ws[1:]):
                self.assertTrue(np.all(w1 <= w0))
        self.assertTrue(changed, "Cad21 must change selection or order on at least one real query")

    def test_exhausted_decayed_pick_falls_back_to_pooled_fill(self) -> None:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=[
            (f"d/doc{i}.md", f"refund policy approval line {i}\nmanager note {i}\n".encode()) for i in range(6)
        ], rotate_epoch=True)
        for extra in ({}, {"max_per_source": 1}):
            with self.subTest(**extra):
                on = atlas.orient("refund policy approval manager", k=8, **self.KW, **extra)
                off = atlas.orient("refund policy approval manager", k=8, diversify_cad21=False, **self.KW, **extra)
                self.assertEqual(len(on.pointers), 6)  # every unit admitted: no shortfall from an empty pick
                self.assertEqual({p.unit_id for p in on.pointers}, {p.unit_id for p in off.pointers})
                self.assertFalse(on.partial)

    def test_cli_server_backend_and_pin_callback_switch(self) -> None:
        ap = mcp_orient._build_parser()
        self.assertFalse(ap.parse_args(["--index", "x"]).no_diversify_cad21)
        self.assertTrue(ap.parse_args(["--index", "x", "--no-diversify-cad21"]).no_diversify_cad21)
        atlas = self._atlas()
        server_kw = dict(evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift")
        self.assertTrue(OrientServer(atlas, **server_kw).backend.diversify_cad21)
        self.assertTrue(AtlasBackend(atlas).diversify_cad21)
        seen: list[bool] = []
        real_ev = Atlas._evidence_once

        def spy(self_, *a, **kw):
            seen.append(kw["diversify_cad21"])
            return real_ev(self_, *a, **kw)

        call = {"query": "refund policy approval manager", "k": 8}
        for flag in (True, False):
            server = OrientServer(atlas, diversify_cad21=flag, **server_kw)
            self.assertIs(server.backend.diversify_cad21, flag)
            seen.clear()
            with mock.patch.object(Atlas, "_evidence_once", autospec=True, side_effect=spy):
                self.assertFalse(server.call_orient(call)["isError"])
            self.assertEqual(seen, [flag])  # reaches `_evidence_once` inside the pinned read callback
        # End to end: the stdio CLI with/without the flag matches the in-process server pointers.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        atlas.save(tmp / "idx")
        loaded = Atlas.load(tmp / "idx", HashingEncoder(dim=64))
        req = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "atlas_orient", "arguments": call}}
        got = {}
        for flag in (True, False):
            extra = [] if flag else ["--no-diversify-cad21"]
            proc = subprocess.run(
                [sys.executable, "-B", "-P", "-m", "atlas.mcp_orient", "--index", str(tmp / "idx"), "--encoder", "hash",
                 "--evidence-set", "--hybrid-bm25", "--fusion-mode", "tail_lift", *extra],
                input=json.dumps(req) + "\n", capture_output=True, text=True, encoding="utf-8", cwd=REPO_ROOT,
                env={**os.environ, "PYTHONPATH": str(REPO_ROOT)}, timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            reply = json.loads(proc.stdout.splitlines()[0])["result"]
            got[flag] = [p["unit_id"] for p in reply["structuredContent"]["pointers"]]
            ref = OrientServer(loaded, diversify_cad21=flag, **server_kw).call_orient(call)["structuredContent"]
            self.assertEqual(got[flag], [p["unit_id"] for p in ref["pointers"]])
        self.assertNotEqual(got[True], got[False])

    def test_receipt_rows_stamp_the_accepted_pins_manifest(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        writer = self._atlas()
        writer.save(tmp / "idx")
        sha_a = hashlib.sha256((tmp / "idx" / "manifest.json").read_bytes()).hexdigest()
        reader = Atlas.load(tmp / "idx", HashingEncoder(dim=64))
        server = OrientServer(reader, receipt_path=tmp / "receipts.jsonl", run_id="v3e-receipts", **self.KW)
        call = {"query": "refund policy approval manager", "k": 4}
        self.assertFalse(server.call_orient(call)["isError"])
        writer.maintain(add_or_edit_sources=[("late/new.md", b"refund policy late addition\n")])
        writer.save(tmp / "idx")
        sha_b = hashlib.sha256((tmp / "idx" / "manifest.json").read_bytes()).hexdigest()
        self.assertNotEqual(sha_a, sha_b)
        self.assertTrue(reader.refresh(tmp / "idx"))
        self.assertFalse(server.call_orient(call)["isError"])
        rows = [json.loads(ln) for ln in (tmp / "receipts.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["loaded_manifest_sha256"] for r in rows], [sha_a, sha_b])
        self.assertTrue(all(r["pin_identity"].startswith("epoch:") for r in rows))
        unsaved = OrientServer(self._atlas(), receipt_path=tmp / "mem.jsonl", run_id="v3e-mem", **self.KW)
        unsaved.call_orient(call)
        row = json.loads((tmp / "mem.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertIsNone(row["loaded_manifest_sha256"])  # never loaded from disk: no manifest to bind

    def test_maintain_persist_dir_receipts_stamp_the_new_committed_manifest(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        self._atlas().save(tmp / "idx")
        sha_a = hashlib.sha256((tmp / "idx" / "manifest.json").read_bytes()).hexdigest()
        atlas = Atlas.load(tmp / "idx", HashingEncoder(dim=64))
        server = OrientServer(atlas, receipt_path=tmp / "receipts.jsonl", run_id="v3e-persist", **self.KW)
        call = {"query": "refund policy approval manager", "k": 4}
        self.assertFalse(server.call_orient(call)["isError"])
        atlas.maintain(add_or_edit_sources=[("late/new.md", b"refund policy late addition\n")],
                       persist_dir=tmp / "idx")
        sha_b = hashlib.sha256((tmp / "idx" / "manifest.json").read_bytes()).hexdigest()
        self.assertNotEqual(sha_a, sha_b)
        self.assertEqual(atlas.head().payload.loaded_manifest_sha256, sha_b)  # never the pre-save digest
        self.assertFalse(server.call_orient(call)["isError"])
        atlas.maintain(add_or_edit_sources=[("late/mem.md", b"refund policy memory only\n")])
        self.assertEqual(atlas.head().payload.loaded_manifest_sha256, "")  # in-memory: no manifest to bind
        resp = server.call_orient(call)  # disk-backed: the unpersisted pin is never released
        self.assertEqual(resp["structuredContent"]["pointers"], [])
        self.assertTrue(resp["structuredContent"]["partial"])
        rows = [json.loads(ln) for ln in (tmp / "receipts.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r.get("loaded_manifest_sha256") for r in rows], [sha_a, sha_b, None])
        self.assertEqual((rows[2]["event"], rows[2]["abort_reason"]), ("stale_aborted", "unpersisted_pin"))

    def test_disk_backed_server_refuses_an_unpersisted_in_memory_pin(self) -> None:
        # Codex probe: fixed disk token + in-memory maintain() -> the disk token still matches, but
        # the accepted pin carries an empty manifest digest; nothing from it may be emitted.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        self._atlas().save(tmp / "idx")
        token = (tmp / "idx" / "manifest.json").read_bytes()
        atlas = Atlas.load(tmp / "idx", HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=[("late/unpersisted.md", b"refund policy quokkazephyr pointer\n")])
        self.assertEqual(atlas.head().payload.loaded_manifest_sha256, "")
        self.assertEqual((tmp / "idx" / "manifest.json").read_bytes(), token)  # disk token unchanged
        query = {"query": "refund policy quokkazephyr", "k": 4}
        for lean in (False, True):
            with self.subTest(lean_mcp=lean):
                server = OrientServer(atlas, receipt_path=tmp / f"r{lean}.jsonl", run_id="unpersisted",
                                      lean_mcp=lean, include_structured_content=True, **self.KW)
                self.assertIsNotNone(server._index_dir)
                with mock.patch.object(server.backend, "orient", wraps=server.backend.orient) as spy:
                    resp = server.call_orient(query)
                self.assertEqual(spy.call_count, 1)  # fail closed at once: a retry routes on the same pin
                self.assertEqual(resp["structuredContent"]["pointers"], [])
                self.assertNotIn("late/unpersisted.md", json.dumps(resp))
                row = json.loads((tmp / f"r{lean}.jsonl").read_text(encoding="utf-8").splitlines()[-1])
                self.assertEqual((row["event"], row["abort_reason"]), ("stale_aborted", "unpersisted_pin"))
        # A pin whose digest names a DIFFERENT manifest than the checked disk bytes also fails closed.
        fresh = Atlas.load(tmp / "idx", HashingEncoder(dim=64))
        object.__setattr__(fresh.head().payload, "loaded_manifest_sha256", "0" * 64)
        server = OrientServer(fresh, receipt_path=tmp / "mm.jsonl", run_id="mismatch", **self.KW)
        self.assertEqual(server.call_orient({"query": "refund policy", "k": 4})["structuredContent"]["pointers"], [])
        row = json.loads((tmp / "mm.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(row["abort_reason"], "pin_manifest_mismatch")
        # Persisting the same change (Atlas.save stamps the head) makes the pin servable again.
        atlas.save(tmp / "idx")
        resp = OrientServer(atlas, **self.KW).call_orient(query)
        self.assertIn("late/unpersisted.md", [p["source_id"] for p in resp["structuredContent"]["pointers"]])

    def test_save_then_serve_stamps_the_head_and_serves_from_disk(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        atlas = self._atlas()
        self.assertEqual(atlas.head().payload.loaded_manifest_sha256, "")
        atlas.save(tmp / "idx")
        sha = hashlib.sha256((tmp / "idx" / "manifest.json").read_bytes()).hexdigest()
        self.assertEqual(atlas.head().payload.loaded_manifest_sha256, sha)
        server = OrientServer(atlas, index_dir=tmp / "idx", receipt_path=tmp / "r.jsonl", run_id="saved", **self.KW)
        self.assertTrue(server.call_orient({"query": "refund policy approval manager", "k": 4})
                        ["structuredContent"]["pointers"])
        row = json.loads((tmp / "r.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(row["loaded_manifest_sha256"], sha)
        # Exporting the same Atlas to a second directory B must leave A's serving digest intact.
        atlas.save(tmp / "export_b")
        self.assertEqual(atlas.head().payload.loaded_manifest_sha256, sha)
        self.assertTrue(server.call_orient({"query": "refund policy approval manager", "k": 4})
                        ["structuredContent"]["pointers"])

    def test_hyphenated_pk_rk_credential_paths_never_reach_v1_or_v2_responses(self) -> None:
        secret_paths = ("keys/pk-test-51Habc9.md", "keys/rk-live-77xyzQ.md", "pk-live-abcd1234/notes.md")
        benign_paths = ("models/pk_id.md", "solvers/rk_step_size.md", "src/auth/api_key_loader.py")
        # Distinct bodies: no exact-SHA alias group, so every path is judged as its own pointer.
        sources = [(sid, f"quokka ledger vault routing marker{i}\nquokka ledger vault anchor{i}\n".encode())
                   for i, sid in enumerate((*secret_paths, *benign_paths))]
        sources += [(f"misc/f{i}.md", f"filler topic{i} orchard pruning\n".encode()) for i in range(6)]
        for tv in (1, 2, 3):
            enc = HashingEncoder(dim=64)
            atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc, tokenizer_version=tv), enc)
            for kw in (dict(self.KW), dict(evidence_set=True, hybrid_bm25=True), {}):
                for lean in (False, True):
                    with self.subTest(tokenizer_version=tv, kw=sorted(kw), lean_mcp=lean):
                        server = OrientServer(atlas, lean_mcp=lean, include_structured_content=True, **kw)
                        resp = server.call_orient({"query": "quokka ledger vault routing", "k": 8})
                        text = json.dumps(resp)
                        self.assertEqual([p for p in secret_paths if p in text], [])
                        got = {p["source_id"] for p in resp["structuredContent"]["pointers"]}
                        self.assertEqual(got & set(benign_paths), set(benign_paths), got)

    def test_secret_fixtures_absent_from_compact_and_legacy_responses(self) -> None:
        doc = ("walrus ledger bridge\n" + "\n".join(f"walrus ledger {t} quokka" for t in _V3E_SECRET_TEXTS)).encode()
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=[
            ("pay/walrus.md", doc + b"\n"),
            ("pay/quokka.md", b"quokka zephyr routing table\nzephyr anchor rollout\n"),
            ("ops/zephyr.md", b"zephyr rollout deployment plan\nrollout window\n"),
            *((f"misc/f{i}.md", f"filler topic{i} ledger refund policy approval\n".encode()) for i in range(12)),
        ], rotate_epoch=True)
        for query in ("walrus ledger quokka", "walrus ledger " + " ".join(_V3E_SECRET_TEXTS)):
            for fusion in ("tail_lift", "rrf"):
                for compact in (False, True):
                    with self.subTest(query=query[:20], fusion=fusion, compact=compact):
                        server = OrientServer(atlas, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
                                              fusion_mode=fusion, compact=compact, tail_sources=3)
                        resp = server.call_orient({"query": query, "k": 6})
                        self.assertFalse(resp["isError"])
                        self.assertTrue(resp["structuredContent"]["pointers"])
                        text = json.dumps(_without_numeric_noise(resp))
                        self.assertEqual([p for p in _V3E_SECRET_PIECES if p in text], [])


class V3eExecReviewV2ServingTests(unittest.TestCase):
    """Alphabetic-suffix Stripe-key paths in v1/v2 lineages and both MCP modes; abort responses
    never leak an unpublished generation's identity or counts."""

    KW = dict(evidence_set=True, hybrid_bm25=True)
    SECRET_PATHS = ("keys/sk_live_abcdefgh.md", "keys/rk_test_abcdefgh.md")

    @staticmethod
    def _sources() -> list[tuple[str, bytes]]:
        shared = b"quokkazephyr ledger marker rotation\n"
        filler = [(f"misc/f{i:02d}.md", f"orchard pruning topic{i} season\n".encode()) for i in range(12)]
        return [("keys/sk_live_abcdefgh.md", shared), ("keys/rk_test_abcdefgh.md", shared),
                ("ops/quokka.md", b"quokkazephyr ledger marker rotation public\n"), *filler]

    def test_alphabetic_suffix_stripe_key_paths_never_reach_v1_or_v2_mcp_responses(self) -> None:
        query = {"query": "quokkazephyr ledger marker rotation", "k": 6}
        for tv in (1, 2, 3):
            enc = HashingEncoder(dim=64)
            atlas = Atlas(AtlasSnapshot.build_from_sources(self._sources(), enc, tokenizer_version=tv), enc)
            self.assertEqual(atlas.head().payload.tokenizer_version, tv)
            for lean in (False, True):
                with self.subTest(tokenizer_version=tv, lean_mcp=lean):
                    resp = OrientServer(atlas, lean_mcp=lean, include_structured_content=True,
                                        **self.KW).call_orient(query)
                    wire = json.dumps(resp, ensure_ascii=False)
                    self.assertIn("ops/quokka.md", wire)  # positive control: the public twin surfaces
                    for path in self.SECRET_PATHS:
                        self.assertNotIn(path, wire)
                    self.assertNotIn("abcdefgh", wire)

    def test_pointers_only_and_compact_facts_abort_never_leak_unpublished_metadata(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        enc = HashingEncoder(dim=64)
        Atlas(AtlasSnapshot.build_from_sources(self._sources(), enc), enc).save(tmp / "idx")
        atlas = Atlas.load(tmp / "idx", HashingEncoder(dim=64))
        disk = atlas.head().payload
        disk_ident = (int(disk.epoch_id), int(disk.data_version), int(disk.n_active))
        atlas.maintain(add_or_edit_sources=[(f"late/unpub{i}.md", f"quokkazephyr unpublished {i}\n".encode())
                                            for i in range(5)])
        head = atlas.head().payload
        self.assertEqual(head.loaded_manifest_sha256, "")
        unpub = (int(head.data_version), int(head.n_active))
        self.assertNotEqual((disk_ident[1], disk_ident[2]), unpub)  # the rejected pin really differs
        query = {"query": "quokkazephyr unpublished", "k": 4}
        for style in ("pointers_only", "compact_facts", "free_form"):
            with self.subTest(output_style=style):
                server = OrientServer(atlas, lean_mcp=True, output_style=style,
                                      receipt_path=tmp / f"{style}.jsonl", run_id=style, **self.KW)
                self.assertIsNotNone(server._index_dir)
                resp = server.call_orient(query)
                payload = _bl(resp)
                row = json.loads((tmp / f"{style}.jsonl").read_text(encoding="utf-8").splitlines()[-1])
                self.assertEqual((row["event"], row["abort_reason"]), ("stale_aborted", "unpersisted_pin"))
                self.assertEqual(payload["pointers"], [])
                snap = payload["snapshot"]
                self.assertTrue(snap["partial"])
                self.assertNotIn("late/unpub", resp["content"][0]["text"])
                for key in ("source_count", "unit_count"):
                    self.assertNotIn(key, snap)
                if style == "pointers_only":
                    self.assertEqual({k: snap[k] for k in ("epoch_id", "data_version", "n_sources", "n_units")},
                                     dict.fromkeys(("epoch_id", "data_version", "n_sources", "n_units")))
                else:
                    self.assertTrue(snap["generation_changed"])
                    for key in ("epoch_id", "data_version", "n_sources", "n_units"):
                        self.assertNotIn(key, snap)
        # Even a same-generation abort is identity-free; no unaccepted head metadata is released.
        fresh = OrientServer(Atlas.load(tmp / "idx", HashingEncoder(dim=64)), lean_mcp=True,
                             output_style="pointers_only", **self.KW)
        snap = _bl(fresh._stale_generation_response())["snapshot"]
        self.assertEqual(
            (snap["epoch_id"], snap["data_version"], snap["n_sources"], snap["n_units"]),
            (None, None, None, None),
        )

    def test_cad21_early_rare_anchor_still_seeds_hop2(self) -> None:
        """Early-selected rare anchors seed Hop-2 when Cad21 admits them before the reserve, without
        crowding out reserve-admitted rare anchors for another rare query term."""
        enc = HashingEncoder(dim=64)
        base_sources = [
            ("decoys/d0.md", b"platform billing report summary overview decoybridge99 alpha\n"),
            ("decoys/d1.md", b"platform billing report summary overview decoybridge99 beta\n"),
            ("decoys/d2.md", b"platform billing report summary overview gamma\n"),
            ("decoys/d3.md", b"platform billing report summary overview delta\n"),
            ("hop/anchor.md", b"rareentity77 links directly to truebridge42 specification\n"),
            ("hop/target.md", b"truebridge42 settlement ceiling equals nine million credits\n"),
        ]
        base_sources += [(f"filler/f{i}.md", f"unrelated archival topic{i} orchard\n".encode()) for i in range(18)]
        # Case 1 (k=9): Cad21 selects hop/anchor.md before the reserve loop; Hop-2 must still seed from it.
        atlas = Atlas(AtlasSnapshot.build_from_sources(base_sources, enc, tokenizer_version=2), enc)
        import atlas.engine as engine_mod
        real_gate, clues = engine_mod._hop2_tail_lift_gate, []
        with mock.patch.object(engine_mod, "_hop2_tail_lift_gate",
                               side_effect=lambda *a: clues.append(real_gate(*a)) or clues[-1]):
            res = atlas.orient(
                "platform billing report summary overview rareentity77",
                k=9, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
                fusion_mode="tail_lift", max_per_source=1, diversify_cad21=True,
            )
        self.assertGreaterEqual(res.funnel.hop2_added, 1)
        self.assertIn("hop2", res.pointer_roles)
        self.assertIn("truebridge42", " ".join(clues))  # internal Hop-2 clue
        self.assertEqual(res.funnel.latent_clue, "")  # v2 pin: never egresses
        self.assertIn("hop/target.md", {p.source_id for p in res.pointers})
        self.assertEqual(res.funnel.hop2_added, 1)
        released = atlas.orient(
            "platform billing report summary overview rareentity77",
            k=6, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
            fusion_mode="tail_lift", max_per_source=1, diversify_cad21=True,
        )
        self.assertEqual(released.funnel.hop2_added, 1)
        self.assertEqual(len(released.pointers), 6)  # the unused second reservation is released

        import atlas.engine as engine_mod
        with mock.patch.object(engine_mod, "_hop2_tail_lift_gate", return_value=""):
            no_clue = atlas.orient(
                "platform billing report summary overview rareentity77",
                k=6, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
                fusion_mode="tail_lift", max_per_source=1, diversify_cad21=True,
                folder_diversity=True, steps=2,
            )
        self.assertEqual(no_clue.funnel.hop2_added, 0)
        self.assertEqual(len(no_clue.pointers), 6)  # both reservations release when no clue exists
        self.assertNotIn("hop2", no_clue.pointer_roles)

        two_targets = Atlas(AtlasSnapshot.build_from_sources(base_sources + [
            ("other/target2.md", b"truebridge42 alternate settlement evidence and independent details\n"),
        ], enc, tokenizer_version=2), enc)
        protected = two_targets.orient(
            "platform billing report summary overview rareentity77",
            k=6, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
            fusion_mode="tail_lift", max_per_source=1, diversify_cad21=True,
            folder_diversity=True, steps=2,
        )
        self.assertEqual(protected.funnel.hop2_added, 2)  # bridge/folder lanes cannot consume these slots
        self.assertEqual(len(protected.pointers), 6)
        self.assertEqual(
            {"hop/target.md", "other/target2.md"} - {p.source_id for p in protected.pointers}, set(),
        )
        # Case 2 (k=8): earlyrare55 (df=2, sorted before rareentity77 df=2) has two early non-bridging
        # matches; under single-list recording they fill both Hop-2 seed slots and crowd out the
        # reserve-admitted hop/anchor.md, whereas secondary rare_covered preserves hop/anchor.md.
        extra = [
            ("early/e0.md", b"platform billing report summary overview earlyrare55 note0\n"),
            ("early/e1.md", b"platform billing report summary overview earlyrare55 note1\n"),
            ("filler/r_extra.md", b"rareentity77 " + b"archival ledger memo padding entry " * 8 + b"\n"),
        ]
        atlas2 = Atlas(AtlasSnapshot.build_from_sources(base_sources + extra, enc, tokenizer_version=2), enc)
        clues2: list[str] = []
        with mock.patch.object(engine_mod, "_hop2_tail_lift_gate",
                               side_effect=lambda *a: clues2.append(real_gate(*a)) or clues2[-1]):
            res2 = atlas2.orient(
                "platform billing report summary overview earlyrare55 rareentity77",
                k=8, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
                fusion_mode="tail_lift", max_per_source=1, diversify_cad21=True,
            )
        self.assertGreaterEqual(res2.funnel.hop2_added, 1)
        self.assertIn("truebridge42", " ".join(clues2))  # internal Hop-2 clue
        self.assertEqual(res2.funnel.latent_clue, "")  # v2 pin: never egresses


class V4aWarmupPinReleaseTests(unittest.TestCase):
    """Iter 18 Fix C: the warm-TCP startup warmup never pins the startup generation past `refresh()`."""

    def test_warmup_helper_returns_scalars_and_releases_startup_pin_after_refresh(self) -> None:
        import gc
        import weakref

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        writer = Atlas(encoder=HashingEncoder(dim=64))
        writer.maintain(add_or_edit_sources=sorted(FILES.items()), rotate_epoch=True)
        writer.save(tmp / "idx")
        enc = HashingEncoder(dim=64)
        reader = Atlas.load(tmp / "idx", enc, mmap=True)
        server = OrientServer(reader, evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift")
        args = SimpleNamespace(bm25_only=False, hybrid_bm25=True, evidence_set=True, fusion_mode="tail_lift")
        startup_ref = weakref.ref(reader.head().payload)
        ident = mcp_orient._warmup_server(server, reader, enc, args)
        self.assertTrue(all(v is None or type(v) in (int, str) for v in ident.values()), ident)
        self.assertIsNotNone(startup_ref())  # still the published head
        writer.maintain(add_or_edit_sources=[("late/new.md", b"refund policy late addition\n")])
        writer.save(tmp / "idx")
        self.assertTrue(reader.refresh(tmp / "idx"))
        gc.collect()
        self.assertIsNone(startup_ref(), "startup pin must be collectible once refresh() publishes a successor")
        self.assertEqual(ident["data_version"], reader.head().payload.data_version - 1)  # ident outlives its pin
        self.assertFalse(server.call_orient({"query": "refund policy", "k": 3})["isError"])


class V4aV3PathCustodyServingTests(unittest.TestCase):
    """Commit 1c R1 P1 #3: a path v3 ingest redacted (`keys/ab3d4ef6ghij.md`) never egresses."""

    SECRET = "keys/ab3d4ef6ghij.md"
    BENIGN = ("atlas/tests/test_v3b_provenance.py", "sec_10k_2024.md", "foo/bar_2025.json")

    def test_v3_redacted_path_withheld_from_default_and_evidence_set_responses(self) -> None:
        sources = [(sid, f"quokka ledger vault routing marker{i}\nquokka ledger vault anchor{i}\n".encode())
                   for i, sid in enumerate((self.SECRET, *self.BENIGN))]
        sources += [(f"misc/f{i}.md", f"filler topic{i} orchard pruning\n".encode()) for i in range(6)]
        query = "quokka ledger vault routing"
        for tv in (2, 3):
            enc = HashingEncoder(dim=64)
            atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc, tokenizer_version=tv), enc)
            self.assertIn(self.SECRET, atlas.snapshot.active_source_ids())  # raw id kept for custody
            res = atlas.orient(query, k=8)
            with self.subTest(tokenizer_version=tv, via="engine"):
                got = {p.source_id for p in res.pointers}
                # Commit 3c: public serving enforces the conservative v2 U v3 path-custody union on v2 pins too.
                self.assertNotIn(self.SECRET, got)
                self.assertNotIn("ab3d4ef6ghij", json.dumps(res.to_dict()))
                self.assertEqual(got & set(self.BENIGN), set(self.BENIGN), got)
            for kw in ({}, dict(evidence_set=True, hybrid_bm25=True),
                       dict(evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift")):
                with self.subTest(tokenizer_version=tv, kw=sorted(kw)):
                    server = OrientServer(atlas, include_structured_content=True, **kw)
                    resp = server.call_orient({"query": query, "k": 8})
                    self.assertFalse(resp["isError"])
                    got = {p["source_id"] for p in resp["structuredContent"]["pointers"]}
                    self.assertNotIn(self.SECRET, got)
                    self.assertNotIn("ab3d4ef6ghij", json.dumps(resp))
                    self.assertEqual(got & set(self.BENIGN), set(self.BENIGN), got)

    def test_v2_only_credential_path_withheld_on_v3_pin(self) -> None:
        """Commit 3c R1 P0: the v2 path rule stays in the public union on v3 pins, so an `İ`-led
        credential path v3 ingest leaves unredacted never egresses via orient() or MCP."""
        from atlas import engine as engine_mod
        from atlas.chunk import is_secret_path_v3

        secret, frag = "keys/\u0130sk_live_abcdef123456/x.md", "sk_live_abcdef123456"
        self.assertFalse(is_secret_path_v3(secret))  # precondition: only the v2 rule catches it
        sources = [(sid, f"quokka ledger vault routing marker{i}\nquokka ledger vault anchor{i}\n".encode())
                   for i, sid in enumerate((secret, *self.BENIGN))]
        sources += [(f"misc/f{i}.md", f"filler topic{i} orchard pruning\n".encode()) for i in range(6)]
        query = "quokka ledger vault routing"

        def egress() -> list[str]:
            enc = HashingEncoder(dim=64)  # fresh pin: cartography masks are cached per state
            atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc, tokenizer_version=3), enc)
            res = atlas.orient(query, k=8)
            out = [json.dumps(res.to_dict()) + res.orientation_text]
            for kw in ({}, dict(evidence_set=True, hybrid_bm25=True),
                       dict(evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift"),
                       dict(lean_mcp=True, output_style="compact_facts")):
                resp = OrientServer(atlas, include_structured_content=True, **kw).call_orient({"query": query, "k": 8})
                self.assertFalse(resp["isError"])
                out.append(json.dumps(resp))
            return out

        def pre_fix(sid: str, version: int) -> bool:  # the reviewed union: v3 rule twice on v3 pins
            return engine_mod._secret_like_path(sid, version=version) or is_secret_path_v3(sid)

        with mock.patch.object(engine_mod, "_is_public_secret_path", pre_fix):
            self.assertTrue(any(frag in blob for blob in egress()), "negative control: pre-fix union must leak")
        self.assertEqual([i for i, blob in enumerate(egress()) if frag in blob], [])

    def test_all_withheld_snapshot_orients_like_an_empty_one(self) -> None:
        """Commit 3c R1 P1: zero public units read identically whether or not withheld rows exist."""
        enc = HashingEncoder(dim=64)
        empty = Atlas(encoder=enc)
        withheld = Atlas(AtlasSnapshot.build_from_sources(
            [(self.SECRET, b"quokka ledger vault\n"), ("secrets/ghp_1234567890abcdef.env", b"quokka vault\n")],
            enc, tokenizer_version=3), enc)
        self.assertEqual(len(withheld.snapshot.active_source_ids()), 2)  # internal rows exist
        for query in ("quokka ledger vault", "orchard"):
            with self.subTest(query=query):
                a, b = empty.orient(query, k=4), withheld.orient(query, k=4)
                self.assertEqual((b.pointers, b.active_source_count, b.funnel.n_active_units), ((), 0, 0))
                self.assertEqual(a.orientation_text, b.orientation_text)
                for kw in ({}, dict(lean_mcp=True, output_style="compact_facts")):
                    texts = []
                    for atlas in (empty, withheld):
                        t = OrientServer(atlas, **kw).call_orient({"query": query, "k": 4})["content"][0]["text"]
                        texts.append(re.sub(r'(epoch(?:_id)?"?[=:]|data_version"?[=:])\s*\d+', r"\1N", t))
                    self.assertEqual(texts[0], texts[1], kw)

    def test_v3_benign_operational_and_filing_paths_served_credential_paths_withheld(self) -> None:
        """Commit 1c.1 Gate C2-4: SHAs, UUIDs, ticket / accession / timestamp ids and dates never
        blackhole a v3 path; credential-shaped paths stay out of pointers, siblings, census, tools/list."""
        from atlas.chunk import is_secret_path_v3

        benign = ("runs/run_deadbeef/summary.md", "builds/commit_a1b2c3d4/changelog.md",
                  "logs/2024-03-15/trace_123456789012.log", "tickets/INC001234567890/postmortem.md",
                  "archive/2024_01_15_123456/audit.md", "src/uuid_550e8400-e29b-41d4-a716-446655440000.json",
                  "sec/10-K/2024-01-25_0001373715-24-000030.pdf.txt",
                  "keys/README.md", "secrets/rotation_policy.md")  # visible neighbours of the withheld paths
        secret = ("keys/ab3d4ef6ghij.md", "keys/sk_live_abc123.txt", "secrets/ghp_1234567890abcdef.env",
                  "secrets/api_key=hunter2.txt")
        frags = ("ab3d4ef6ghij", "sk_live_abc123", "ghp_1234567890abcdef", "hunter2")
        sources = [(sid, f"quokka ledger vault routing marker{i}\nquokka ledger vault anchor{i}\n".encode())
                   for i, sid in enumerate((*benign, *secret))]
        sources += [(f"misc/f{i}.md", f"filler topic{i} orchard pruning\n".encode()) for i in range(6)]
        query = "quokka ledger vault routing"
        self.assertEqual([p for p in benign if is_secret_path_v3(p)], [])
        self.assertEqual([p for p in secret if not is_secret_path_v3(p)], [])
        enc = HashingEncoder(dim=64)
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc, tokenizer_version=3), enc)
        self.assertTrue(set(secret) <= set(atlas.snapshot.active_source_ids()))  # raw ids kept for custody
        res = atlas.orient(query, k=16)
        got = {p.source_id for p in res.pointers}
        self.assertEqual(got & set(benign), set(benign), got)
        egress = json.dumps(res.to_dict()) + res.orientation_text + json.dumps(
            [res.path_census, res.sibling_sources, res.unlisted_siblings])
        self.assertEqual([f for f in frags if f in egress], [])
        census = dict(res.path_census)
        self.assertEqual((census.get("keys"), census.get("secrets")), (1, 1), res.path_census)  # visible only
        small = atlas.orient(query, k=1)  # most matched-prefix sources are now unlisted siblings
        self.assertTrue(small.unlisted_siblings)
        self.assertEqual(set(small.unlisted_siblings) & set(secret), set(), small.unlisted_siblings)
        by_date = atlas.orient("2024", k=4, evidence_set=True, hybrid_bm25=True, lexical_only=True,
                               fusion_mode="tail_lift")  # the path field alone carries `2024`
        self.assertIn("sec/10-K/2024-01-25_0001373715-24-000030.pdf.txt", {p.source_id for p in by_date.pointers})
        for kw in ({}, dict(evidence_set=True, hybrid_bm25=True),
                   dict(evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift"),
                   dict(lean_mcp=True, output_style="compact_facts")):
            with self.subTest(kw=sorted(kw)):
                server = OrientServer(atlas, include_structured_content=True, **kw)
                tools = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                self.assertEqual([f for f in frags if f in json.dumps(tools)], [])
                resp = server.call_orient({"query": query, "k": 16})
                self.assertFalse(resp["isError"])
                wire = json.dumps(resp)
                self.assertEqual([f for f in frags if f in wire], [])
                self.assertEqual([p for p in benign if p not in wire], [])



class V4aCommit2McpTests(unittest.TestCase):
    """Commit 2 MCP surface: arm-neutral metadata, standard affordances, bridge_terms / adds."""

    FILES = {
        "api/routes.py": b"def submit_job(request):\n    # enqueue payload into dispatch_queue handled by WorkerPool\n"
                         b"    return dispatch_queue.put(request.payload)\n",
        "workers/pool.py": b"class WorkerPool:\n    # pulls dispatch_queue jobs and takes lease_lock before each run\n",
        "locks/lease.py": b"# lease_lock expiry is 30 seconds; renew_heartbeat keeps the lease alive\n",
        "logs/2025-02-01_outage.md": b"Outage: submit_job requests stalled while the kestrel scheduler lost lease_lock "
                                     b"renewal; credential ab3d4ef6ghij rotated.\n",
        "docs/kestrel_arch.md": b"Kestrel scheduler architecture: kestrel owns renew_heartbeat for lease_lock; "
                                b"credential ab3d4ef6ghij lives in the vault.\n",
        "ops/kestrel_runbook.md": b"Runbook: restart the kestrel scheduler when renew_heartbeat alarms fire; "
                                  b"credential ab3d4ef6ghij is rotated by security.\n",
        **{f"misc/filler_{i:02d}.md": f"Filler note {i} about topic_{i} and subject_{i} only.\n".encode()
           for i in range(14)},
    }
    QUERY = "why did submit_job requests stall"

    def _atlas(self, files: dict[str, bytes] | None = None, *, tokenizer_version: int = 3) -> Atlas:
        enc = HashingEncoder(dim=256)
        return Atlas(AtlasSnapshot.build_from_sources(sorted((files or self.FILES).items()), enc,
                                                      tokenizer_version=tokenizer_version), enc)

    def _arms(self, files: dict[str, bytes] | None = None, *, tokenizer_version: int = 3) -> dict[str, OrientServer]:
        common = dict(evidence_set=True, fusion_mode="tail_lift", sig_2hop=True, lean_mcp=True,
                      output_style="compact_facts")
        full = OrientServer(self._atlas(files, tokenizer_version=tokenizer_version), hybrid_bm25=True, **common)
        lexical_atlas = self._atlas(files, tokenizer_version=tokenizer_version)
        lexical_atlas.encoder = _NoEncoder()
        return {"full": full, "bm25_only": OrientServer(lexical_atlas, lexical_only=True, **common)}

    def test_arm_neutral_metadata_and_standard_affordances(self) -> None:
        arms = self._arms()
        listings, inits = {}, {}
        for name, srv in arms.items():
            inits[name] = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                      "params": {"protocolVersion": "2025-06-18"}})["result"]
            listings[name] = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"][0]
        self.assertEqual(inits["full"], inits["bm25_only"])
        self.assertEqual(inits["full"]["serverInfo"]["backend"], "tier0")
        self.assertEqual(listings["full"], listings["bm25_only"])
        tool = listings["full"]
        for leak in ("Hybrid", "semantic", "2-hop", "BM25", "lexical", "dense"):
            self.assertNotIn(leak, tool["description"])
        self.assertEqual(tool["inputSchema"]["properties"]["k"]["default"], 12)
        self.assertEqual(tool["annotations"], {"readOnlyHint": True, "destructiveHint": False,
                                               "idempotentHint": True, "openWorldHint": False})
        # Detailed backend names stay out of the prompt: receipts / ready line only.
        self.assertEqual((arms["full"].backend.name, arms["bm25_only"].backend.name), ("tier0_tail_lift", "tier0_lexical"))
        for name, srv in arms.items():
            with self.subTest(arm=name):
                default = _bl(srv.call_orient({"query": self.QUERY}))
                nulls = _bl(srv.call_orient({"query": self.QUERY, "k": None, "subqueries": []}))
                self.assertEqual(nulls, default)
                self.assertTrue(0 < len(default["pointers"]) <= 12)
                with self.assertRaises(mcp_orient.RpcError):
                    srv.call_orient({"query": self.QUERY, "k": 0})

    def test_commit_2_1_tail_lift_wire_drops_lane_and_dense_lane_needs_bm25f(self) -> None:
        # Commit 2.1: no `lane` arm tell on the tail_lift wire (pointer_lanes stays on the result);
        # legacy rrf keeps the key exactly.
        for name, srv in self._arms().items():
            with self.subTest(arm=name):
                out = srv.call_orient({"query": self.QUERY, "k": 4})
                items = _bl(out)["pointers"]
                self.assertTrue(items)
                self.assertFalse(any("lane" in item for item in items), items)
                desc = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"][0]
                self.assertNotIn("lane", json.dumps(desc))
                res = srv.backend.orient(self.QUERY, k=4, hop2_quota=3, max_per_source=1)[0]
                self.assertEqual(len(res.pointer_lanes), len(res.pointers))
        rrf = OrientServer(self._atlas(), evidence_set=True, hybrid_bm25=True, lean_mcp=True)
        self.assertTrue(all("lane" in item for item in _bl(rrf.call_orient({"query": self.QUERY, "k": 4}))["pointers"]))
        # Commit 2.1: a dense tail_lift lane without BM25F fails closed at every entry point.
        with self.assertRaises(ValueError):
            OrientServer(self._atlas(), evidence_set=True, fusion_mode="tail_lift")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            mcp_orient.main(["--index", "unused", "--evidence-set", "--fusion-mode", "tail_lift"])

    def test_compact_facts_bridge_terms_and_marginal_adds_in_both_arms(self) -> None:
        for name, srv in self._arms().items():
            with self.subTest(arm=name):
                out = srv.call_orient({"query": self.QUERY, "k": 4})
                self.assertFalse(out["isError"])
                text = out["content"][0]["text"]
                sc = json.loads(text)
                self.assertNotIn("ab3d4ef6ghij", text)  # v3 ingest redacted the secret
                self.assertTrue(sc["bridge_terms"])
                for term, df_src, n_new in sc["bridge_terms"]:
                    self.assertGreaterEqual(df_src, 2)
                    self.assertGreaterEqual(n_new, 1)
                seen: set[str] = set()
                for item in sc["pointers"]:
                    self.assertNotIn("q_overlap", item)  # retired: no bare negative signal
                    self.assertNotIn("lane", item)  # Commit 2.1: no lex/hybrid arm tell on the tail_lift wire
                    adds = item.get("adds", [])
                    self.assertFalse(seen & set(adds))
                    self.assertFalse(set(adds) & set(item.get("matched", [])))  # Commit 2.1
                    seen.update(adds)
                    self.assertNotIn("latent_only", item)  # Commit 3c: a dense-arm tell on lane-free wires
                # Commit 2.1: adds are non-query bridge terms only; query words stay in `matched`.
                self.assertTrue(seen and seen <= {t for t, _, _ in sc["bridge_terms"]}, seen)
                self.assertFalse({"submit_job", "requests"} & seen)
                self.assertTrue(any("requests" in item.get("matched", []) for item in sc["pointers"]))
        for name, srv in self._arms(tokenizer_version=2).items():  # v2 pins never emit bridge_terms
            with self.subTest(arm=name, pin="v2"):
                text = srv.call_orient({"query": self.QUERY, "k": 4})["content"][0]["text"]
                self.assertNotIn("bridge_terms", json.loads(text))
                self.assertNotIn("ab3d4ef6ghij", text)
        lexical = _bl(self._arms()["bm25_only"].call_orient({"query": self.QUERY, "k": 4}))
        self.assertFalse(any(item.get("latent_only") for item in lexical["pointers"]))  # no dense lane at all

    def test_latent_only_suppressed_on_tail_lift_but_emitted_on_rrf(self) -> None:
        import dataclasses

        atlas = self._atlas()
        base = atlas.orient(self.QUERY, k=1, evidence_set=True, hybrid_bm25=True, fusion_mode="rrf")
        self.assertTrue(base.pointers)
        n = len(base.pointers)
        fake = dataclasses.replace(base, pointer_lanes=("dense",) * n, pointer_q_overlap=(0,) * n)
        rrf_srv = OrientServer(atlas, lean_mcp=True, evidence_set=True, hybrid_bm25=True,
                               fusion_mode="rrf", output_style="compact_facts")
        rrf_srv.atlas.orient = lambda *a, **kw: fake
        rrf_out = json.loads(rrf_srv.call_orient({"query": "nooverlapterm", "k": 1})["content"][0]["text"])
        self.assertTrue(rrf_out["pointers"][0].get("latent_only"), "positive control: RRF must emit latent_only")
        for style in ("compact_facts", "free_form"):
            with self.subTest(style=style):
                tl_srv = OrientServer(atlas, lean_mcp=True, evidence_set=True, hybrid_bm25=True,
                                      fusion_mode="tail_lift", output_style=style)
                tl_srv.atlas.orient = lambda *a, **kw: fake
                tl_out = json.loads(tl_srv.call_orient({"query": "nooverlapterm", "k": 1})["content"][0]["text"])
                self.assertTrue(tl_out["pointers"], style)
                self.assertNotIn("latent_only", tl_out["pointers"][0], f"tail_lift ({style}) leaked latent_only")

    def test_bm25_only_sig_2hop_tail_lift_stdio_server(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        self._atlas().save(tmp / "idx")
        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                "name": "atlas_orient", "arguments": {"query": self.QUERY, "k": None, "subqueries": []},
            }},
        ]
        proc = subprocess.run(
            [sys.executable, "-B", "-P", "-m", "atlas.mcp_orient", "--index", str(tmp / "idx"),
             "--bm25-only", "--evidence-set", "--fusion-mode", "tail_lift", "--sig-2hop", "--lean-mcp"],
            input="".join(json.dumps(r) + "\n" for r in requests), capture_output=True,
            text=True, encoding="utf-8", cwd=REPO_ROOT,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)}, timeout=60,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        init, call = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual(init["result"]["serverInfo"]["backend"], "tier0")
        self.assertFalse(call["result"]["isError"])
        payload = json.loads(call["result"]["content"][0]["text"])
        self.assertTrue(payload["pointers"])
        self.assertIn("bridge_terms", payload)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            mcp_orient.main(["--index", str(tmp / "idx"), "--bm25-only", "--evidence-set", "--sig-2hop"])
        self.assertIn("--bm25-only", stderr.getvalue())  # rrf keeps rejecting lexical Hop-2

    def test_round1_mcp_siblings_show_the_distinct_variant_before_whole_file_mirrors(self) -> None:
        from atlas.tests.test_engine_and_custody import V4aCommit2Round1Tests

        for name, srv in self._arms(V4aCommit2Round1Tests._mirror_files()).items():
            with self.subTest(arm=name):
                out = _bl(srv.call_orient({"query": "lease renewal two", "k": 1,
                                           "subqueries": ["lease renewal one", "lease renewal three"]}))
                self.assertEqual(out["pointers"][0]["source_id"], "m/two.md")
                self.assertEqual(out["pointers"][0]["siblings"], ["a/variant.md", "m/three.md"])

    def test_round1_default_mcp_is_arm_neutral_with_a_schema_matching_the_handler(self) -> None:
        atlas = self._atlas()
        servers = {
            "tail_lift": OrientServer(atlas, evidence_set=True, fusion_mode="tail_lift", hybrid_bm25=True,
                                      include_structured_content=True),
            "structural": OrientServer(atlas, evidence_set=True, lexical_only=True, include_structured_content=True),
            "lean": OrientServer(atlas, evidence_set=True, fusion_mode="tail_lift", hybrid_bm25=True,
                                 lean_mcp=True, output_style="compact_facts"),
        }
        listings = {}
        for name, srv in servers.items():
            with self.subTest(server=name):
                tool = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"][0]
                listings[name] = tool
                props = tool["inputSchema"]["properties"]
                self.assertEqual(tool["annotations"], {"readOnlyHint": True, "destructiveHint": False,
                                                       "idempotentHint": True, "openWorldHint": False})
                self.assertEqual((props["k"]["type"], props["k"]["default"], props["k"]["minimum"],
                                  props["k"]["maximum"]), (["integer", "null"], 12, 1, mcp_orient.MAX_K))
                self.assertEqual(props["subqueries"]["minItems"], 0)
                self.assertEqual(props["subqueries"]["items"]["minLength"], 1)
                # The handler accepts exactly what the schema advertises.
                for ok in ({"query": "refund", "k": None}, {"query": "refund", "subqueries": []},
                           {"query": "refund", "k": mcp_orient.MAX_K}):
                    self.assertFalse(srv.call_orient(ok)["isError"], ok)
                for bad in ({"query": "refund", "k": 0}, {"query": "refund", "k": mcp_orient.MAX_K + 1},
                            {"query": "refund", "k": "3"}, {"query": "refund", "subqueries": [""]},
                            {"query": "refund", "subqueries": ["x"] * (mcp_orient.MAX_SUBQUERIES + 1)}):
                    with self.assertRaises(mcp_orient.RpcError, msg=str(bad)):
                        srv.call_orient(bad)
        self.assertEqual(listings["tail_lift"], listings["structural"])  # the listing never names the arm
        for name in ("tail_lift", "structural"):
            out = servers[name].call_orient({"query": self.QUERY})
            self.assertEqual(out["structuredContent"]["backend"], "tier0", name)  # default structured results too
            self.assertNotIn("tier0_", json.dumps(out))
        lean = servers["lean"].call_orient({"query": self.QUERY})
        self.assertNotIn("backend", _bl(lean))  # lean payloads carry no backend field at all
        self.assertNotIn("tier0_", json.dumps(lean))
        self.assertEqual((servers["tail_lift"].backend.name, servers["structural"].backend.name),
                         ("tier0_tail_lift", "tier0_lexical"))  # detailed names stay out of the prompt

    def test_round2_default_and_lean_schemas_match_the_handler_on_k_and_subqueries(self) -> None:
        # Round 2 P1 #7: what each advertised schema accepts is exactly what call_orient accepts.
        try:
            from jsonschema import Draft202012Validator
        except ImportError:  # not a declared dependency: the structural checks below still run
            Draft202012Validator = None
        atlas = self._atlas()
        servers = {
            "default": OrientServer(atlas, evidence_set=True, fusion_mode="tail_lift", hybrid_bm25=True,
                                    include_structured_content=True),
            "lean": OrientServer(atlas, evidence_set=True, fusion_mode="tail_lift", hybrid_bm25=True,
                                 lean_mcp=True, output_style="compact_facts"),
        }
        cases = (({"k": None}, True), ({"k": 1.0}, True), ({"k": 1.5}, False), ({"subqueries": None}, True),
                 ({"subqueries": []}, True), ({"subqueries": [""]}, False), ({"subqueries": [" "]}, False))
        for name, srv in servers.items():
            schema = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"][0]["inputSchema"]
            subs = schema["properties"]["subqueries"]
            self.assertEqual(subs["type"], ["array", "null"], name)
            self.assertEqual(subs["items"]["pattern"], r"\S", name)
            self.assertEqual(schema["properties"]["k"]["type"], ["integer", "null"], name)
            validator = Draft202012Validator(schema) if Draft202012Validator is not None else None
            for extra, ok in cases:
                args = {"query": "refund", **extra}
                with self.subTest(server=name, args=args):
                    if validator is not None:
                        self.assertEqual(validator.is_valid(args), ok)
                    if ok:
                        self.assertFalse(srv.call_orient(args)["isError"])
                    else:
                        with self.assertRaises(mcp_orient.RpcError):
                            srv.call_orient(args)
            # A whole-float k is the same request as its integer; non-JSON or out-of-range values still fail.
            ptrs = lambda out: (out.get("structuredContent") or json.loads(out["content"][0]["text"]))["pointers"]  # noqa: E731
            self.assertEqual(ptrs(srv.call_orient({"query": self.QUERY, "k": 3.0})),
                             ptrs(srv.call_orient({"query": self.QUERY, "k": 3})))
            for bad in (True, False, float("nan"), float("inf"), 0, 0.0, mcp_orient.MAX_K + 1, 31.0, "3", 2.5):
                with self.subTest(server=name, k=bad), self.assertRaises(mcp_orient.RpcError):
                    srv.call_orient({"query": "refund", "k": bad})


class CoverageReportAndLeanPayloadTests(cc._CorpusCase):
    """Round 41 cuts: one container-policy resolver + coverage report on both maintain surfaces, and a
    lean MCP wire that never builds the legacy payload."""

    def maintain(self, runner, *flags) -> tuple[dict, str]:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            out = runner(*flags)
        return out, err.getvalue()

    def test_inherited_text_only_policy_warns_until_containers(self) -> None:
        self.write("notes.txt", b"plain notes about orchards\n" * 4)
        self.write("memo.docx", cc._docx("Quarterly memo about llamas"))
        self.write("sub/brief.docx", cc._docx("Second memo about alpacas"))
        n_pdf = 0
        if cc.fitz is not None:
            self.write("deck.pdf", cc._pdf("Slide about shearing")); n_pdf = 1
        out, err = self.maintain(self.cli_maintain, "--no-containers")  # a text-only index
        self.assertIn("Container indexing disabled by --no-containers", err)
        expected = (f"Container indexing disabled by inherited policy: {n_pdf} .pdf and 2 .docx files found but "
                    "not extracted (0 container sources indexed). Re-run with --containers to include them.")
        # Both maintain surfaces, incl. a no-op re-run, keep the persisted policy and keep warning.
        for runner in (self.cli_maintain, self.cli_maintain, self.main_sync):
            out, err = self.maintain(runner)
            self.assertEqual(out["coverage_warnings"], [expected])
            self.assertIn(f"atlas: WARNING: {expected}", err)
            self.assertFalse(self.meta().get("include_containers", False))  # text-only manifests omit it
        out, err = self.maintain(self.cli_maintain, "--containers")
        self.assertTrue(out["include_containers"])
        self.assertEqual((out["coverage_warnings"], err), ([], ""))
        indexed = {sid for sid, uids in AtlasSnapshot.load(self.index).source_to_units.items() if uids}
        self.assertLessEqual({"memo.docx", "sub/brief.docx", *(["deck.pdf"] if n_pdf else [])}, indexed)
        out, err = self.maintain(self.main_sync)  # now inherits the container policy: quiet
        self.assertEqual((out["coverage_warnings"], err), ([], ""))
        self.assertTrue(self.meta()["include_containers"])

    def test_snapshot_bound_receipts_match_schema_and_handler_across_forks(self) -> None:
        from atlas import core_read_session as crs, shell
        from atlas.benchmarks.gate4a_code_panel import _build_shuffled_atlas
        try:
            from jsonschema import Draft202012Validator
        except ImportError:  # not a declared dependency: the structural and handler checks still run
            Draft202012Validator = None

        self.write("notes.txt", b"plain notes about orchards\n" * 4)
        for i in range(3):  # still rankable after either receipt suppresses its own span
            self.write(f"more{i}.txt", f"orchards llamas memo notes {i}\n".encode() * 4)
        self.write("memo.docx", cc._docx("Quarterly memo about llamas"))
        self.maintain(self.cli_maintain)
        base, query = self.atlas(), "orchards llamas memo notes"
        atlases = {"manifest": base}
        for name in ("left", "right"):  # in-memory forks: same lineage and versions, distinct generations
            atlases[name] = _build_shuffled_atlas(base)
            atlases[name].snapshot._loaded_dir = None
        receipts: dict[str, dict[str, dict]] = {}
        for name, atlas in atlases.items():
            res, state = atlas.orient(query, k=8, max_per_source=None), atlas.head().payload
            session = crs.CoreReadSession(atlas, res, verified_reader=lambda q, state=state: shell._verified_bytes(
                state, self.root.resolve(), (self.index.resolve(),), q))
            for kind in ("raw", "derived"):
                session.read(next(p for p in res.pointers if p.kind == kind))
            receipts[name] = dict(zip(("raw", "derived"), json.loads(json.dumps(session.core_opened))))
        binding = ("snapshot_lineage_id", "loaded_manifest_sha256", "generation_instance_id")
        self.assertNotIn(binding[2], receipts["manifest"]["raw"])
        self.assertEqual(receipts["left"]["raw"][binding[1]], "")

        for lean in (False, True):
            servers = {name: OrientServer(atlas, lean_mcp=lean) for name, atlas in atlases.items()}
            listing = servers["left"].handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            schema = listing["result"]["tools"][0]["inputSchema"]
            self.assertEqual(set(schema["properties"]["opened"]["items"]["properties"]),
                             crs.RAW_RECEIPT_KEYS | crs.RAW_RECEIPT_OPTIONAL
                             | crs.DERIVED_RECEIPT_KEYS | crs.DERIVED_RECEIPT_OPTIONAL)
            validator = Draft202012Validator(schema) if Draft202012Validator is not None else None

            def check(server: str, receipt: dict, *, schema_ok: bool, served: bool) -> None:
                args = {"query": query, "opened": [receipt]}
                if validator is not None:
                    self.assertEqual(validator.is_valid(args), schema_ok)
                if served:
                    out = servers[server].call_orient(args)
                    payload = json.loads(out["content"][0]["text"]) if lean else out["structuredContent"]
                    self.assertTrue(payload["pointers"], (server, payload))  # a real answer, never a stale abort
                else:
                    with self.assertRaises(mcp_orient.RpcError):
                        servers[server].call_orient(args)

            for name in atlases:
                for kind, own in receipts[name].items():
                    with self.subTest(lean=lean, atlas=name, kind=kind):
                        check(name, own, schema_ok=True, served=True)
                        legacy = {k: v for k, v in own.items() if k not in binding}
                        check(name, legacy, schema_ok=True, served=True)
                        for other in atlases.keys() - {name}:  # well-formed, but bound to another fork
                            check(other, own, schema_ok=True, served=False)
                        for key in binding:
                            check(name, {**own, key: None}, schema_ok=False, served=False)
                        lineage, manifest, generation = binding
                        for bad in ({lineage: "x"}, {manifest: ""}, {generation: "g"},  # unpaired
                                    {lineage: "", manifest: ""},  # names nothing
                                    {lineage: "x", manifest: "A" * 64}, {lineage: "x", manifest: "\n"},
                                    {lineage: "x", manifest: "", generation: ""}):
                            check(name, {**legacy, **bad}, schema_ok=False, served=False)

    # Every successful wire: (server kwargs, where the snapshot identity lives in the payload).
    _SURFACES = (
        ({"lean_mcp": True, "output_style": "compact_facts"}, "snapshot"),
        ({"lean_mcp": True, "output_style": "free_form"}, "snapshot"),
        ({"lean_mcp": True, "output_style": "pointers_only"}, "snapshot"),
        ({}, None),
        ({"compact": True}, None),
    )

    @staticmethod
    def _answer(server: OrientServer, args: dict) -> dict:
        out = server.call_orient(args)
        return out["structuredContent"] if "structuredContent" in out else _bl(out)

    def _bound_receipt(self, payload: dict, where: str | None, source_id: str) -> dict:
        """The receipt a caller builds from one MCP answer: six pointer fields + the emitted identity."""
        self.assertEqual(json.dumps(payload).count('"snapshot_lineage_id"'), 1)  # once per response
        meta = payload[where] if where else payload
        pointer = next(p for p in payload["pointers"] if p["source_id"] == source_id)
        return {**{key: pointer[key] for key in (
            "source_id", "byte_start", "byte_end", "sha256", "epoch_id", "data_version")},
            **{key: meta[key] for key in _IDENTITY_KEYS if key in meta}}

    def test_emitted_identity_round_trips_and_rejects_a_same_counter_rebuild(self) -> None:
        enc = HashingEncoder(dim=64)
        edited = {**FILES, "beta/code.py": b"def quasarbridge_route():\n    return 'handshake with another gateway'\n"}
        idx, args = self.index.parent / "same_counter_idx", {"query": "zephyrlink gateway refund", "k": 3}
        cited = "alpha/policy.txt"
        for kw, where in self._SURFACES:
            for published in (True, False):
                with self.subTest(surface=kw, published=published):
                    def rebuild(files: dict[str, bytes]) -> Atlas:
                        """A from-scratch in-place rebuild: counters restart at e1.v1."""
                        fresh = Atlas(AtlasSnapshot.build_from_sources(sorted(files.items()), enc), enc)
                        if not published:
                            return fresh
                        fresh.save(idx)
                        return Atlas.load(idx, enc)

                    if published:
                        shutil.rmtree(idx, ignore_errors=True)
                    first = rebuild(FILES)
                    server = OrientServer(first, **kw)
                    receipt = self._bound_receipt(self._answer(server, args), where, cited)
                    bound = {key: receipt[key] for key in _IDENTITY_KEYS if key in receipt}
                    self.assertEqual(bound, _identity(first.head().payload))
                    self.assertEqual("generation_instance_id" in bound, not published)
                    self.assertEqual(bool(bound["loaded_manifest_sha256"]), published)
                    legacy = {k: v for k, v in receipt.items() if k not in _IDENTITY_KEYS}
                    for own in (receipt, legacy):  # same generation: bound and legacy receipts both serve
                        again = self._answer(server, {**args, "opened": [own]})
                        self.assertTrue(again["pointers"])
                        self.assertNotIn(cited, [p["source_id"] for p in again["pointers"]])

                    second = rebuild(edited)
                    if not published:  # a published rebuild is adopted from disk by the same warm server
                        server = OrientServer(second, **kw)
                    new = self._bound_receipt(self._answer(server, args), where, cited)
                    self.assertEqual({k: v for k, v in new.items() if k not in _IDENTITY_KEYS}, legacy)
                    self.assertEqual((new["epoch_id"], new["data_version"]), (1, 1))  # nothing else tells them apart
                    self.assertNotEqual({key: new[key] for key in _IDENTITY_KEYS if key in new}, bound)
                    with self.assertRaisesRegex(mcp_orient.RpcError, "Invalid opened receipts"):
                        server.call_orient({**args, "opened": [receipt]})
                    self.assertTrue(self._answer(server, {**args, "opened": [new]})["pointers"])

    def test_publications_around_the_accepted_read_bind_it_or_fail_closed(self) -> None:
        class Publishing(AtlasBackend):
            before = after = False

            def publish(self, name: str):
                self.atlas.maintain(add_or_edit_sources=[(f"later/{name}.md", b"Unrelated later publication.\n")])

            def orient(self, query, **kwargs):
                if self.before:
                    self.publish("before")
                self.accepted = _identity(self.atlas.head().payload)
                out = super().orient(query, **kwargs)
                if self.after:
                    self.publish("after")
                self.n_pointers = len(out[0].pointers)
                return out

        enc = HashingEncoder(dim=64)
        for i, (kw, where) in enumerate(self._SURFACES):
            for query, hit in (("zephyrlink gateway refund", True), ("zzzzqqqnothing", False)):
                for before, after in ((True, False), (False, True), (True, True)):
                    with self.subTest(surface=kw, hit=hit, before=before, after=after):
                        atlas = Atlas(AtlasSnapshot.build_from_sources(sorted(FILES.items()), enc), enc)
                        backend = Publishing(atlas)
                        backend.before, backend.after = before, after
                        path = self.index.parent / f"unbound_{i}_{hit}_{before}_{after}.jsonl"
                        server = OrientServer(atlas, backend=backend, receipt_path=path, run_id="unbound", **kw)
                        out = server.call_orient({"query": query, "k": 3})
                        row = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
                        if hit:
                            self.assertGreater(backend.n_pointers, 0)  # the discarded answer was a real one
                        if before and after:  # neither captured head is the accepted pin
                            self.assertEqual(out, server._stale_generation_response())
                            self.assertEqual((row["event"], row["abort_reason"]),
                                             ("stale_aborted", "generation_changed"))
                            for key in _IDENTITY_KEYS:
                                self.assertNotIn(key, json.dumps(out))
                        else:
                            payload = out["structuredContent"] if "structuredContent" in out else _bl(out)
                            meta = payload[where] if where else payload
                            self.assertEqual({key: meta.get(key) for key in _IDENTITY_KEYS}, backend.accepted)
                            self.assertEqual(len(payload["pointers"]), backend.n_pointers)
                            self.assertNotEqual(row.get("event"), "stale_aborted")

    def test_identity_is_absent_from_empty_and_unaccepted_answers(self) -> None:
        enc = HashingEncoder(dim=64)
        args = {"query": "zephyrlink gateway refund", "k": 3}
        for kw, where in self._SURFACES:
            with self.subTest(surface=kw):
                atlas = Atlas(AtlasSnapshot.build_from_sources(sorted(FILES.items()), enc), enc)
                server = OrientServer(atlas, **kw)
                self.assertIn("snapshot_lineage_id", json.dumps(self._answer(server, args)))
                seq = atlas._publication.begin_commit()  # fenced: no pin is accepted
                fenced = json.dumps(self._answer(server, args))
                atlas._publication.abort_commit(seq, disk_unchanged=True)
                stale = json.dumps(server._stale_generation_response())
                atlas.maintain(withdraw_sources=sorted(FILES))
                empty = json.dumps(self._answer(server, args))
                for key in _IDENTITY_KEYS:
                    for wire in (fenced, stale, empty):
                        self.assertNotIn(key, wire)

    def test_top_contributors_report_a_dominant_source(self) -> None:
        for i in range(5):
            self.write(f"notes/n{i}.md", f"short note {i} about orchards\n".encode())
        self.write("metadata.json", b"".join(
            f'{{"id": {i}, "name": "record {i} alpha beta gamma delta"}}\n'.encode() for i in range(400)))
        out, err = self.maintain(self.cli_maintain)
        units = {sid: len(u) for sid, u in AtlasSnapshot.load(self.index).source_to_units.items() if u}
        total, n = sum(units.values()), units["metadata.json"]
        self.assertGreater(2 * n, total)
        self.assertEqual(out["top_contributors"][0],
                         {"source_id": "metadata.json", "units": n, "share_pct": round(100.0 * n / total, 1)})
        self.assertEqual(len(out["top_contributors"]), 3)
        [warning] = out["coverage_warnings"]
        self.assertTrue(warning.startswith(f"Top index contributors: metadata.json ({n} units, "), warning)
        self.assertIn(f"of {total} active units.", warning)
        self.assertIn(warning, err)
        (self.root / "metadata.json").unlink()  # five even sources: top-2 hold 40%, no warning
        out, err = self.maintain(self.cli_maintain)
        self.assertEqual((out["coverage_warnings"], err), ([], ""))
        self.assertEqual(len(out["top_contributors"]), 3)

    # ---- withheld-path custody + dominance edges (coverage_summary over a controlled snapshot) ----

    @staticmethod
    def _snap(counts: dict[str, int]) -> SimpleNamespace:
        s2u = {sid: list(range(n)) for sid, n in counts.items()}
        return SimpleNamespace(source_to_units=s2u, source_census={},
                               active_source_ids=lambda: {sid for sid, n in counts.items() if n})

    def _summary(self, counts: dict[str, int], **kw) -> dict:
        kw = {"include_containers": True, "policy_origin": "default", **kw}
        return atlas_main.coverage_summary(self._snap(counts), None, **kw)

    def test_dominance_warning_edges(self) -> None:
        self.assertEqual(self._summary({}), {"coverage_warnings": [], "top_contributors": []})
        # exactly 50% held by the top two of six sources: not dominant
        even = self._summary({"a": 30, "b": 20, "c": 15, "d": 15, "e": 10, "f": 10})
        self.assertEqual(even["coverage_warnings"], [])
        self.assertEqual([c["source_id"] for c in even["top_contributors"]], ["a", "b", "c"])
        # fewer than five indexed sources: never a dominance warning, however skewed
        self.assertEqual(self._summary({"a": 90, "b": 4, "c": 3, "d": 3})["coverage_warnings"], [])
        # two jointly dominant sources (30% + 25% = 55% of 100 units across six sources)
        joint = self._summary({"a": 30, "b": 25, "c": 15, "d": 10, "e": 10, "f": 10})
        self.assertEqual(joint["coverage_warnings"], [
            "Top index contributors: a (30 units, 30.0%), b (25 units, 25.0%) hold 55.0% of 100 active units."])

    def test_withheld_sources_never_named_in_summary(self) -> None:
        v3_only, v2_only = "vault/zz_ab3d4ef6ghij.md", "vault/\u0130sk_live_abcdef123456.md"
        self.assertTrue(all(atlas_main.is_withheld_path(s) for s in (v3_only, v2_only)))
        for secret in (v3_only, v2_only):
            with self.subTest(secret=secret):
                rep = self._summary({secret: 60, "a": 20, "b": 8, "c": 6, "d": 4, "e": 2})
                self.assertEqual([c["source_id"] for c in rep["top_contributors"]], ["a", "b", "c"])
                self.assertEqual(rep["top_contributors"][0]["share_pct"], 20.0)  # of all 100 active units
                self.assertEqual(rep["coverage_warnings"], [])  # public top-2 hold 28%
                single = self._summary({secret: 9})
                self.assertEqual(single, {"coverage_warnings": [], "top_contributors": []})

    def test_remediation_never_recommends_an_incompatible_containers_flag(self) -> None:
        stats = {"excluded_containers": {"/c/a.pdf": "a.pdf", "/c/b.docx": "b.docx", "/c/s/b.docx": "s/b.docx"}}
        for hint, tail in ((True, "Re-run with --containers to include them."),
                           (False, "Container indexing is unavailable in the current mode "
                                   "(Tier-1 / --salient / pre-v3 index).")):
            rep = atlas_main.coverage_summary(self._snap({"a": 1}), stats, include_containers=False,
                                              policy_origin="inherited", allow_containers_hint=hint)
            [w] = rep["coverage_warnings"]
            self.assertTrue(w.endswith(tail), w)
            self.assertIn("1 .pdf and 2 .docx files found but not extracted", w)
            self.assertEqual("Re-run with --containers" in w, hint)

    def test_pre_v3_index_warning_never_recommends_containers(self) -> None:
        self.write("notes.txt", b"plain notes about orchards\n" * 4)
        self.write("memo.docx", cc._docx("Quarterly memo about llamas"))
        enc = cc.cli._encoder(self.index, "hashing")
        Atlas.build_directory(self.root, encoder=enc, tokenizer_version=2).save(self.index)
        self.assertEqual(self.meta()["tokenizer_version"], 2)
        expected = ("Container indexing disabled by inherited policy: 0 .pdf and 1 .docx files found but not "
                    "extracted (0 container sources indexed). Container indexing is unavailable in the current "
                    "mode (Tier-1 / --salient / pre-v3 index).")
        for runner in (self.cli_maintain, self.main_sync):  # both maintain call sites pass the hint
            with self.subTest(runner=runner.__name__):
                out, err = self.maintain(runner)
                self.assertEqual(out["coverage_warnings"], [expected])
                self.assertEqual(err, f"atlas: WARNING: {expected}\n")
                self.assertNotIn("--containers", err)

    def test_withheld_paths_never_leak_through_maintain_or_build(self) -> None:
        v3_only, v2_only = "vault/zz_ab3d4ef6ghij.md", "vault/\u0130sk_live_abcdef123456.md"
        big = b"".join(f"record {i} alpha beta gamma delta epsilon\n".encode() for i in range(400))
        for secret in (v3_only, v2_only):
            with self.subTest(secret=secret):
                self.setUp()
                self.write(secret, big)  # alone first: a single-source corpus never names it
                out, err = self.maintain(self.cli_maintain)
                units = {s: len(u) for s, u in AtlasSnapshot.load(self.index).source_to_units.items() if u}
                self.assertGreater(units.get(secret, 0), 0)  # non-vacuous: the withheld file IS indexed
                self.assertEqual((out["top_contributors"], out["coverage_warnings"], err), ([], [], ""))
                for i in range(5):
                    self.write(f"notes/n{i}.md", f"short note {i} about orchards\n".encode())
                runs = [self.maintain(self.cli_maintain), self.maintain(self.main_sync)]
                build_out = self.index.parent / "built"
                runs.append(self.maintain(lambda: self._run(atlas_main.main, [
                    "build", str(self.root), "--out", str(build_out), "--encoder", "hash"])))
                for out, err in runs:
                    units = sum(c["units"] for c in out["top_contributors"])
                    self.assertTrue(out["top_contributors"])
                    self.assertLess(units, 50)  # the 400-line withheld file is absent from the list
                    exposed = json.dumps([out["top_contributors"], out["coverage_warnings"]]) + err
                    for frag in (secret, "zz_ab3d4ef6ghij", "sk_live_abcdef123456", "\\u0130sk_live"):
                        self.assertNotIn(frag, exposed)

    # ---- P1: build inherits the pinned container policy and reports excluded containers ----

    def build(self, *flags) -> tuple[dict, str]:
        return self.maintain(lambda: self._run(atlas_main.main, [
            "build", str(self.root), "--out", str(self.index), *flags]))

    def test_build_no_containers_reports_and_in_place_build_inherits(self) -> None:
        self.write("notes.txt", b"plain notes about orchards\n" * 4)
        self.write("memo.docx", cc._docx("Quarterly memo about llamas"))
        self.write("sub/brief.docx", cc._docx("Second memo about alpacas"))
        tail = "found but not extracted (0 container sources indexed). Re-run with --containers to include them."
        out, err = self.build("--no-containers", "--encoder", "hash")
        [w] = out["coverage_warnings"]
        self.assertEqual(w, f"Container indexing disabled by --no-containers: 0 .pdf and 2 .docx files {tail}")
        self.assertIn(f"atlas: WARNING: {w}", err)
        out, err = self.build()  # in place, no flag: inherits text-only (never flips to the fresh default)
        self.assertEqual(out["coverage_warnings"],
                         [f"Container indexing disabled by inherited policy: 0 .pdf and 2 .docx files {tail}"])
        self.assertFalse(self.meta().get("include_containers", False))
        out, err = self.build("--containers")
        self.assertTrue(self.meta()["include_containers"])
        self.assertEqual((out["coverage_warnings"], err), ([], ""))
        before = self.manifest_bytes()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            self._run(atlas_main.main, ["build", str(self.root), "--out", str(self.index), "--kv-model", "unused"])
        self.assertIn("pass --no-containers", str(cm.exception))  # inherited containers + Tier-1: fail closed
        self.assertEqual(self.manifest_bytes(), before)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            self._run(atlas_main.main, ["build", str(self.root), "--out", str(self.index), "--containers",
                                        "--kv-model", "unused"])
        self.assertIn("--containers cannot combine with Tier-1", str(cm.exception))
        self.assertEqual(self.manifest_bytes(), before)

    def test_maintain_add_directories_aggregate_excluded_containers(self) -> None:
        self.write("notes.txt", b"plain notes about orchards\n" * 4)
        self.maintain(self.cli_maintain, "--no-containers")
        extra = self.index.parent / "extra"
        for d in ("one", "two"):
            (extra / d).mkdir(parents=True)
            (extra / d / f"{d}.md").write_bytes(f"note {d} about pears\n".encode())
            (extra / d / f"{d}.docx").write_bytes(cc._docx(f"memo {d} about plums"))
        out, err = self.maintain(lambda: self._run(atlas_main.main, [
            "maintain", str(self.index), "--add", str(extra / "one"), "--add", str(extra / "two")]))
        self.assertEqual(out["coverage_warnings"], [
            "Container indexing disabled by inherited policy: 0 .pdf and 2 .docx files found but not extracted "
            "(0 container sources indexed). Re-run with --containers to include them."])

    def test_withheld_containers_never_counted_under_no_containers(self) -> None:
        withheld = ("vault/zz_ab3d4ef6ghij.docx", "vault/zz_ab3d4ef6ghij.pdf",  # v3 shape
                    "vault/\u0130sk_live_abcdef123456.docx", "vault/\u0130sk_live_abcdef123456.pdf")  # v2-only
        self.assertTrue(all(atlas_main.is_withheld_path(s) for s in withheld))
        self.write("notes.txt", b"plain notes about orchards\n" * 4)
        for sid in withheld:  # binary bytes: excluded by the text-only scan
            self.write(sid, cc._docx("secret memo") if sid.endswith(".docx") else b"%PDF-1.4\x00\x01secret")
        build_out = self.index.parent / "built"
        runs = lambda: [self.maintain(self.cli_maintain, "--no-containers"), self.maintain(self.main_sync),
                        self.maintain(lambda: self._run(atlas_main.main, [
                            "build", str(self.root), "--out", str(build_out), "--no-containers", "--encoder", "hash"]))]
        for out, err in runs():
            self.assertEqual((out["coverage_warnings"], err), ([], ""))
        self.write("memo.docx", cc._docx("public memo"))  # non-vacuous: a public container still counts
        for out, err in runs():
            [w] = out["coverage_warnings"]
            self.assertIn("0 .pdf and 1 .docx files found but not extracted (0 container sources indexed)", w)
            self.assertEqual(err, f"atlas: WARNING: {w}\n")

    def test_overlapping_sync_and_add_count_each_excluded_container_once(self) -> None:
        self.write("notes.txt", b"plain notes about orchards\n" * 4)
        self.write("memo.docx", cc._docx("Quarterly memo about llamas"))
        self.maintain(self.cli_maintain, "--no-containers")
        out, err = self.maintain(lambda: self._run(atlas_main.main, [
            "maintain", str(self.index), "--sync", str(self.root), "--add", str(self.root)]))
        self.assertEqual(out["coverage_warnings"], [
            "Container indexing disabled by inherited policy: 0 .pdf and 1 .docx files found but not extracted "
            "(0 container sources indexed). Re-run with --containers to include them."])

    def test_overlapping_sync_and_add_count_each_excluded_file_once(self) -> None:
        self.write("notes.txt", b"plain notes about orchards\n" * 4)
        self.write("pic.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 64)  # binary
        self.write("sub/blob.bin", b"\x00\x01\x02 opaque" * 16)  # binary
        self.write("sub/memo.docx", cc._docx("memo about plums"))  # binary under the text-only policy
        self.write("sub/big.md", b"orchard ledger line\n" * 110_000)  # > 2,000,000 B: oversized
        self.maintain(self.cli_maintain, "--no-containers")
        root, sub = str(self.root), str(self.root / "sub")
        unique = {"oversized": 1, "binary": 3, "excluded_by_ext": {".bin": 1, ".docx": 1, ".md": 1, ".png": 1}}
        sub_only = {"oversized": 1, "binary": 2, "excluded_by_ext": {".bin": 1, ".docx": 1, ".md": 1}}
        real = atlas_main.merge_scan_stats
        for argv, expected in (
            (["--sync", root, "--add", root], unique),
            (["--sync", root, "--add", sub], unique),  # nested: sync outer, add inner
            (["--sync", sub, "--add", root], unique),  # nested: sync inner, add outer (then rejected below)
            (["--add", root, "--add", sub], unique),
            (["--add", sub, "--add", root], unique),
            (["--sync", sub, "--add", sub], sub_only),  # non-vacuous: counts follow what was scanned
        ):
            with self.subTest(argv=argv):
                accs: list[dict] = []
                with mock.patch.object(atlas_main, "merge_scan_stats",
                                       side_effect=lambda into, *a: accs.append(into) or real(into, *a)):
                    run = lambda: self.maintain(lambda: self._run(atlas_main.main, ["maintain", str(self.index), *argv]))
                    if argv[:2] == ["--sync", sub] and argv[3] == root:
                        # The inner sync retires `notes.txt` that the outer --add re-adds: refused after both
                        # scans merged, so the accumulator is still checked.
                        with self.assertRaisesRegex(SystemExit, "both added and withdrawn"):
                            run()
                        out = None
                    else:
                        out, _ = run()
                self.assertEqual(len(accs), 2)
                stats = accs[0]
                self.assertIs(accs[1], stats)  # one accumulator per attempt
                self.assertEqual({k: stats[k] for k in ("oversized", "binary", "excluded_by_ext")}, expected)
                self.assertEqual(len(stats["excluded_containers"]), 1)
                if out is not None:
                    wire = json.dumps(out)
                    self.assertNotIn("_excluded_records", wire)  # the absolute-path dedup map is never serialized
                    self.assertNotIn("blob.bin", wire)
        # Legacy counter-only merges (no records anywhere) stay additive and never create the dedup map.
        legacy: dict = {}
        part = {"oversized": 2, "binary": 1, "excluded_by_ext": {".bin": 1}}
        atlas_main.merge_scan_stats(legacy, part)
        self.assertEqual(legacy, {"oversized": 2, "binary": 1, "excluded_by_ext": {".bin": 1}})
        atlas_main.merge_scan_stats(legacy, part)
        self.assertEqual(legacy, {"oversized": 4, "binary": 2, "excluded_by_ext": {".bin": 2}})
        self.assertEqual(part["excluded_by_ext"], {".bin": 1})  # the part is never aliased or mutated
        coerced: dict = {"oversized": "1", "binary": None, "excluded_by_ext": {".bin": "2", ".dat": "3"}}
        atlas_main.merge_scan_stats(coerced, {"oversized": "2", "binary": 1, "excluded_by_ext": {".bin": 1}})
        self.assertEqual(coerced, {"oversized": 3, "binary": 1, "excluded_by_ext": {".bin": 3, ".dat": 3}})
        # Record-backed merges: one canonical path seen by two overlapping scans counts once, and the
        # part's own counters are ignored (its records already describe them).
        recs = {"/c/corpus/blob.bin": ("binary", ".bin")}
        merged: dict = {}
        for _ in range(2):
            atlas_main.merge_scan_stats(merged, {"oversized": 0, "binary": 1, "excluded_by_ext": {".bin": 1}}, recs)
        self.assertEqual({k: merged[k] for k in ("oversized", "binary", "excluded_by_ext")},
                         {"oversized": 0, "binary": 1, "excluded_by_ext": {".bin": 1}})
        atlas_main.merge_scan_stats(merged, {}, {})  # a clean record-backed scan adds nothing
        self.assertEqual((merged["binary"], merged["_excluded_records"]), (1, recs))
        # Mixed: once records are active, record-derived counts replace counter-only totals.
        atlas_main.merge_scan_stats(legacy, {"binary": 1, "excluded_by_ext": {".bin": 1}}, recs)
        self.assertEqual({k: legacy[k] for k in ("oversized", "binary", "excluded_by_ext")},
                         {"oversized": 0, "binary": 1, "excluded_by_ext": {".bin": 1}})
        # A scan_stats dict reused as its own accumulator: scan -> merge -> clean rescan -> merge.
        reused: dict = {"oversized": 0, "binary": 1, "excluded_by_ext": {".bin": 1}}
        atlas_main.merge_scan_stats(reused, reused, recs)
        self.assertEqual((reused["binary"], reused["excluded_by_ext"]), (1, {".bin": 1}))  # never double counted
        reused.pop("_excluded_records")  # what a fresh scan_directory_sources(scan_stats=reused) does
        reused.update(oversized=0, binary=0, excluded_by_ext={})
        atlas_main.merge_scan_stats(reused, reused, {})
        self.assertEqual((reused["binary"], reused["excluded_by_ext"]), (0, {}))
        self.assertNotIn("_excluded_records", reused)

    def test_nested_overlapping_scans_keep_withheld_containers_withheld(self) -> None:
        from atlas.chunk import scan_directory_sources

        secret = "zz_ab3d4ef6ghij"
        withheld, public = f"{secret}/memo.docx", "memo.docx"  # one file, as the outer / nested scan names it
        self.assertTrue(atlas_main.is_withheld_path(withheld))
        self.assertFalse(atlas_main.is_withheld_path(public))
        self.write("notes.txt", b"plain notes about orchards\n" * 4)
        self.write(withheld, cc._docx("secret memo"))
        self.maintain(self.cli_maintain, "--no-containers")
        nested = str(self.root / secret)
        for argv in (["--sync", str(self.root), "--add", nested],  # both merge orders
                     ["--add", str(self.root), "--add", nested], ["--add", nested, "--add", str(self.root)]):
            with self.subTest(argv=argv):
                out, err = self.maintain(lambda: self._run(atlas_main.main, ["maintain", str(self.index), *argv]))
                self.assertEqual((out["coverage_warnings"], err), ([], ""))
        for order in ((withheld, public), (public, withheld)):
            merged: dict = {}
            for sid in order:
                atlas_main.merge_scan_stats(merged, {"excluded_containers": {"/c/zz/memo.docx": sid}})
            self.assertEqual(merged["excluded_containers"], {"/c/zz/memo.docx": withheld}, order)
        stats: dict = {}  # a reused dict drops the prior scan's exclusions
        scan_directory_sources(str(self.root), scan_stats=stats)
        self.assertEqual(list(stats["excluded_containers"].values()), [withheld])
        scan_directory_sources(str(self.root), scan_stats=stats, include_containers=True)
        self.assertNotIn("excluded_containers", stats)
        stats["_excluded_records"] = {"/c/stale/blob.bin": ("binary", ".bin")}  # a reused merge accumulator
        scan_directory_sources(str(self.root), scan_stats=stats, include_containers=True)
        self.assertNotIn("_excluded_records", stats)  # stale records never resurrect a prior scan's exclusions

    # ---- P1-3: the lean wire never serializes the full result ----

    def test_lean_orient_never_calls_result_to_dict(self) -> None:
        from atlas.engine import OrientationResult

        enc = HashingEncoder(dim=64)
        atlas = Atlas(AtlasSnapshot.build_from_sources(sorted(FILES.items()), enc), enc)
        args = {"query": "zephyrlink gateway refund", "k": 3}

        def custody(evidence: bool) -> list[tuple]:
            """Independent `atlas.orient()` with the backend's exact options (no MCP serialization)."""
            ev = {"evidence_set": True, "diversify_cad21": True} if evidence else {"diversify_cad21": True}
            res = atlas.orient(args["query"], k=3, n_seeds=8, sig_2hop=False, hop2_quota=3, max_per_source=1,
                               hybrid_bm25=evidence, folder_diversity=False, **ev)
            return [(p.unit_id, p.source_id, p.byte_start, p.byte_end, p.sha256, p.epoch_id, p.data_version)
                    for p in res.pointers]

        # Receipt fields that legitimately differ between two calls (ordinal, clocks, cumulative totals).
        volatile = ("call_index", "backend_wall_ms", "total_backend_ms", "route_ms", "run_totals")
        receipts = self.index.parent / "r.jsonl"
        for evidence in (False, True):
            backend = AtlasBackend(atlas, evidence_set=evidence, hybrid_bm25=evidence)
            want = custody(evidence)
            self.assertTrue(want)
            for style in ("compact_facts", "free_form", "pointers_only"):
                with self.subTest(evidence_set=evidence, style=style):
                    lean = OrientServer(atlas, backend=backend, lean_mcp=True, output_style=style,
                                        receipt_path=receipts, run_id="lean")
                    with mock.patch.object(OrientationResult, "to_dict",
                                           side_effect=AssertionError("lean")) as lean_to_dict, \
                            mock.patch.object(OrientServer, "_public_backend_name",
                                              side_effect=AssertionError("legacy-only")):
                        got = lean.call_orient(args)
                    lean_to_dict.assert_not_called()
                    self.assertFalse(got["isError"])
                    # Byte parity with the full serialization the lean wire used to read.
                    with mock.patch.object(mcp_orient, "_lean_result_fields", lambda res: res.to_dict()):
                        full = lean.call_orient(args)
                    self.assertEqual(got["content"][0]["text"], full["content"][0]["text"])
                    rec_lean, rec_full = (
                        {k: v for k, v in json.loads(line).items() if k not in volatile}
                        for line in receipts.read_text(encoding="utf-8").splitlines()[-2:]
                    )
                    self.assertEqual(rec_lean, rec_full)
                    self.assertEqual(rec_lean["pin_identity"], f"epoch:{want[0][5]}:data:{want[0][6]}")
                    wire = json.loads(got["content"][0]["text"])
                    self.assertTrue({"backend", "folder_counts", "pointer_roles"}.isdisjoint(wire))
                    self.assertTrue(all("why" not in p for p in wire["pointers"]))
                    # Lean pointers carry no unit_id: the six receipt fields match the engine exactly.
                    self.assertEqual([(p["source_id"], p["byte_start"], p["byte_end"], p["sha256"],
                                       p["epoch_id"], p["data_version"]) for p in wire["pointers"]],
                                     [w[1:] for w in want])
        want = custody(False)
        legacy = OrientServer(atlas, lean_mcp=False)
        with mock.patch.object(OrientationResult, "to_dict", autospec=True,
                               side_effect=OrientationResult.to_dict) as to_dict:
            sc = legacy.call_orient(args)["structuredContent"]
        to_dict.assert_called_once()
        self.assertEqual([(p["unit_id"], p["source_id"], p["byte_start"], p["byte_end"], p["sha256"],
                           p["epoch_id"], p["data_version"]) for p in sc["pointers"]], want)


class LazyAnchorWireTests(unittest.TestCase):
    """--lazy-anchors: direct and relational leads apart, in one reply frame of at most 2,048 bytes."""

    QUERY = "copper lantern harbor"

    def _files(self, name=lambda i, kind: f"{kind}/{i:02d}.md", encode=str.encode) -> dict[str, bytes]:
        topics = "beacon mizzen quartz tundra falcon anchor".split()
        files = {name(i, "lead"): encode(f"copper lantern harbor {topics[i % 6]} names relay_{i}_omega") for i in range(8)}
        files |= {name(i, "link"): encode(f"relay_{i}_omega ends inside vault {topics[i % 5]} cellar {i}") for i in range(8)}
        return files | {f"noise/{i}.md": f"newsletter {i} cafeteria {topics[i % 6]} menus".encode() for i in range(40)}

    def _atlas(self, files: dict[str, bytes], **kw) -> Atlas:
        enc = HashingEncoder(dim=128, seed=5)
        return Atlas(AtlasSnapshot.build_from_sources(sorted(files.items()), enc, max_degree=0, **kw), enc)

    def _server(self, atlas: Atlas, **kw) -> OrientServer:
        return OrientServer(atlas, lean_mcp=True, hybrid_bm25=True, lazy_anchors=True, **kw)

    def _call(self, srv: OrientServer, rid: Any = 1, **args) -> tuple[int, dict]:
        """(bytes of the frame actually written, decoded payload) of one tools/call."""
        out = io.StringIO()
        request = {"jsonrpc": "2.0", "id": rid, "method": "tools/call",
                   "params": {"name": "atlas_orient", "arguments": {"query": self.QUERY, **args}}}
        mcp_orient.serve(srv, [json.dumps(request).encode()], out)
        reply = json.loads(out.getvalue())
        self.assertEqual(reply["id"], rid)
        self.assertIn("result", reply, reply)
        self.assertFalse(reply["result"]["isError"], reply)
        return len(out.getvalue().encode("utf-8")), json.loads(reply["result"]["content"][0]["text"])

    @staticmethod
    def _receipt(lead: dict) -> dict:
        fields = mcp_orient._DERIVED_RECEIPT_FIELDS if "locator" in lead else mcp_orient._RECEIPT_FIELDS
        return {key: lead[key] for key in fields}

    def _check(self, atlas: Atlas, wire: dict, k: int, **kw) -> Any:
        """Every lead is a whole, correctly bound engine record, and truncation is reported iff a lead is missing."""
        res = atlas.orient(self.QUERY, k=k, n_seeds=max(8, k), max_per_source=1, hybrid_bm25=True,
                           lazy_anchors=True, dense_transport=True, **kw)
        state = atlas.head().payload
        for lane, ptrs, flag in (("pointers", res.pointers, "direct_truncated"),
                                 ("bridges", res.bridge_pointers, "bridges_truncated")):
            offered = [mcp_orient._custody_fields({**p.to_dict(), "epoch_id": res.epoch_id,
                                                   "data_version": res.data_version}) for p in ptrs]
            ranks = [offered.index(self._receipt(lead)) for lead in wire[lane]]
            self.assertEqual(ranks, sorted(set(ranks)))
            self.assertEqual(wire.get(flag, False), len(ranks) < len(offered))
            for rank, lead in zip(ranks, wire[lane]):
                self.assertEqual("line_start" in lead, "locator" not in lead)
                if lane == "pointers":
                    self.assertEqual(lead.get("agreement", False), res.pointer_agreement[rank])
                else:
                    self.assertEqual(lead["via"], list(res.bridge_via[rank]))
        named = {u for lead in wire["bridges"] for u in lead["via"]}  # of the delivered bridges only
        self.assertEqual(wire.get("anchors"), {str(u): state.pointers[u].source_id for u in named} or None)
        self.assertTrue({"top_k_only", "live_disk"}.isdisjoint(wire["snapshot"]))
        self.assertEqual({key: wire["snapshot"][key] for key in ("epoch_id", "data_version", "n_units", "partial")},
                         {"epoch_id": res.epoch_id, "data_version": res.data_version, "n_units": state.n_active,
                          "partial": res.partial})
        self.assertEqual(wire["snapshot"]["n_sources"], res.active_source_count)
        self.assertEqual(wire["truncated"], any(key in wire for key in ("direct_truncated", "bridges_truncated")))
        self.assertEqual({key: wire["snapshot"][key] for key in _identity(state)}, _identity(state))
        return res

    def test_frame_is_bounded_and_both_lanes_are_visible(self) -> None:
        long = lambda i, kind: f"{kind}/" + "/".join(["deeply nested archive"] * 6) + f"/{i:02d}.md"  # noqa: E731
        wide = lambda i, kind: f"{kind}/" + "\u8cc7\u6599" * 8 + f" 'q' \U0001f4c4 {i:02d}.md"  # noqa: E731
        corpora = {
            "short": self._atlas(self._files()), "long": self._atlas(self._files(long)),
            "non-ascii": self._atlas(self._files(wide)),
            "derived": self._atlas(self._files(lambda i, kind: f"{kind}/{i:02d}.docx", cc._docx), include_containers=True),
        }
        for name, atlas in corpora.items():
            for kw in ({}, dict(output_style="pointers_only")):
                for k, rid in ((2, 1), (12, 2**63), (30, "r" * 120)):
                    with self.subTest(corpus=name, k=k, **kw):
                        size, wire = self._call(self._server(atlas, **kw), rid, k=k)
                        self.assertLessEqual(size, 2048)
                        res = self._check(atlas, wire, k)
                        self.assertTrue(res.bridge_pointers or k == 30)  # at k=30 the neighbours are direct leads
                        self.assertTrue(wire["pointers"], wire)
                        self.assertEqual(bool(wire["bridges"]), bool(res.bridge_pointers), wire)
                        self.assertTrue(wire["truncated"] or k == 2)
        _, wire = self._call(self._server(corpora["short"]), k=2)
        self.assertEqual((len(wire["pointers"]), len(wire["bridges"]), wire["truncated"]), (2, 2, False))
        self.assertTrue(any(p.get("agreement") for p in wire["pointers"]))
        _, wire = self._call(self._server(corpora["derived"]), k=2)
        self.assertTrue(all("locator" in lead for lead in (*wire["pointers"][:1], *wire["bridges"][:1])))

    def test_loaded_index_with_realistic_paths_fits_two_leads_per_lane(self) -> None:
        def path(i: int, kind: str) -> str:
            folder, ext = ("quarterly-review", "docx") if (kind, i) == ("lead", 0) else ("quarterly-reviews", "md")
            return f"projects/{folder}/{kind}/minutes_{i:02d}.{ext}"

        files = {}
        for name, data in self._files(path).items():
            files[name] = cc._docx(data.decode()) if name.endswith(".docx") else data
        self.assertEqual({len(name) for name in files if name.startswith("projects/")}, {45, 46})
        with tempfile.TemporaryDirectory() as tmp:
            self._atlas(files, include_containers=True).save(tmp)
            atlas = Atlas.load(tmp, HashingEncoder(dim=128, seed=5))
            for k in (2, 12):
                with self.subTest(k=k):
                    size, wire = self._call(self._server(atlas), 2**63, k=k)
                    self.assertLessEqual(size, 2048)
                    self._check(atlas, wire, k)
                    self.assertGreaterEqual(min(len(wire["pointers"]), len(wire["bridges"])), 2, wire)
                    self.assertTrue(any("locator" in lead for lead in (*wire["pointers"], *wire["bridges"])))
                    self.assertRegex(wire["snapshot"]["loaded_manifest_sha256"], "^[0-9a-f]{64}$")
                    self.assertTrue(wire["snapshot"]["snapshot_lineage_id"])
            del atlas

    def test_zero_max_bridges_is_the_same_direct_ranking_without_rows(self) -> None:
        atlas = self._atlas(self._files())
        flat, paired = self._server(atlas, max_bridges=0), self._server(atlas, max_bridges=12)
        results, orient = [], atlas.orient

        def spy(*args, **kw):
            results.append((kw, orient(*args, **kw)))
            return results[-1][1]

        with mock.patch.object(atlas, "orient", side_effect=spy):
            size, wire = self._call(flat, k=12)
            _, both = self._call(paired, k=12)
            _, default = self._call(self._server(atlas), k=12)
        (flat_kw, flat_res), (paired_kw, paired_res), (default_kw, _) = results
        self.assertLessEqual(size, 2048)
        self.assertEqual((flat_kw.pop("max_bridges"), paired_kw.pop("max_bridges")), (0, 12))
        self.assertEqual(flat_kw, paired_kw)  # the option is the only difference
        self.assertEqual(flat_kw, default_kw)  # and it is not sent unless set
        self.assertEqual(both, default)
        self.assertEqual((flat_res.funnel.edges_examined, paired_res.funnel.edges_examined), (0, 3 * 16))
        self.assertEqual((flat_res.bridge_pointers, flat_res.partial), ((), False))
        self.assertEqual((flat_res.pointers, flat_res.pointer_agreement),
                         (paired_res.pointers, paired_res.pointer_agreement))
        self._check(atlas, wire, 12, max_bridges=0)
        self._check(atlas, both, 12, max_bridges=12)
        self.assertEqual(wire["bridges"], [])
        self.assertNotIn("anchors", wire)
        self.assertTrue(both["bridges"] and both["anchors"])
        self.assertGreater(len(wire["pointers"]), len(both["pointers"]))
        self.assertEqual(wire["pointers"][: len(both["pointers"])], both["pointers"])
        listed = [srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) for srv in (flat, paired)]
        self.assertEqual(*listed)
        opened = [self._receipt(wire["pointers"][0])]
        for follow in ({}, {"follow_id": 0}):
            with self.subTest(**follow):
                _, nxt = self._call(flat, k=12, opened=opened, **follow)
                self._check(atlas, nxt, 12, max_bridges=0, opened=opened, **follow)
                self.assertNotIn(opened[0], [self._receipt(p) for p in nxt["pointers"]])
                self.assertEqual(nxt["bridges"], [])

    def test_lazy_handshake_text_is_factual_and_ignores_max_bridges(self) -> None:
        atlas, texts = self._atlas(self._files()), []
        for max_bridges in (None, 0):
            srv = self._server(atlas, max_bridges=max_bridges)
            init, listed = (srv.handle({"jsonrpc": "2.0", "id": 1, "method": method})["result"]
                            for method in ("initialize", "tools/list"))
            texts.append((init["instructions"], listed["tools"][0]["description"]))
            for text in texts[-1]:
                for nudge in ("Call atlas_orient first", "before broad"):
                    with self.subTest(max_bridges=max_bridges, nudge=nudge):
                        self.assertNotIn(nudge, text)
        self.assertEqual(*texts)
        self.assertEqual(texts[0][0], mcp_orient.LAZY_INSTRUCTIONS)

    def test_one_oversized_lead_never_hides_the_other_lane(self) -> None:
        sizes = ([1500, 300, 300], [300, 300])

        def fits(direct: list[int], bridges: list[int]) -> bool:
            return sum(sizes[0][i] for i in direct) + sum(sizes[1][i] for i in bridges) <= 1700

        self.assertEqual(mcp_orient._pack_lanes(3, 2, fits), ([1, 2], [0, 1]))
        self.assertEqual(mcp_orient._pack_lanes(3, 0, fits), ([0], []))
        self.assertEqual(mcp_orient._pack_lanes(2, 2, lambda d, b: not d and not b), ([], []))

    def test_receipts_of_both_lanes_round_trip_and_expire(self) -> None:
        files = self._files()
        files["lead/00.docx"] = cc._docx("copper lantern harbor names relay_9_omega")
        files["link/09.docx"] = cc._docx("relay_9_omega ends inside the paper cellar")
        atlas = self._atlas(files, include_containers=True)
        srv = self._server(atlas)
        _, wire = self._call(srv, k=2)
        opened = [self._receipt(wire["pointers"][0]), self._receipt(wire["bridges"][0])]
        for follow in ({}, {"follow_id": 0}, {"follow_id": 1}):
            with self.subTest(**follow):
                size, nxt = self._call(srv, k=2, opened=opened, **follow)
                self.assertLessEqual(size, 2048)
                self.assertTrue(nxt["pointers"] and nxt["bridges"])
                self.assertFalse({json.dumps(r) for r in opened}
                                 & {json.dumps(self._receipt(p)) for p in (*nxt["pointers"], *nxt["bridges"])})
        atlas.maintain(add_or_edit_sources=[("late.md", b"an unrelated late note")])
        for receipt in opened:
            reply = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                "name": "atlas_orient", "arguments": {"query": self.QUERY, "opened": [receipt]}}})
            self.assertEqual(reply["error"]["code"], -32602)

    def test_default_wire_is_untouched_and_options_fail_closed(self) -> None:
        atlas = self._atlas(self._files())
        args = {"query": self.QUERY, "k": 6}
        for kw in ({}, dict(lean_mcp=True), dict(lean_mcp=True, hybrid_bm25=True)):
            srv = OrientServer(atlas, **kw)
            with mock.patch.object(atlas, "orient", side_effect=atlas.orient) as orient:
                got = srv.call_orient(args)
            self.assertTrue({"lazy_anchors", "dense_transport", "max_bridges"}.isdisjoint(orient.call_args.kwargs))
            self.assertEqual(srv.backend.name, "tier0_structural")
            payload = got.get("structuredContent") or _bl(got)
            self.assertFalse({"bridges", "anchors", "truncated", "direct_truncated", "bridges_truncated"} & set(payload))
            self.assertFalse(any("agreement" in p for p in payload["pointers"]))
        with mock.patch.object(atlas, "orient", side_effect=atlas.orient) as orient:
            self.assertFalse(self._server(atlas).call_orient(args)["isError"])
        orient.assert_called_once()
        self.assertIs(orient.call_args.kwargs["lazy_anchors"], True)
        self.assertIs(orient.call_args.kwargs["dense_transport"], True)
        listed = self._server(atlas).handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"][0]
        self.assertIn("`bridges`", listed["description"])
        self.assertIn("`anchors`, present when a bridge is, maps each `via` unit id to its source_id",
                      listed["description"])
        self.assertNotIn("subqueries", listed["inputSchema"]["properties"])
        self.assertNotIn("hot bands", listed["description"])  # never advertises what this wire does not carry
        for kw in (dict(lean_mcp=False), dict(evidence_set=True), dict(sig_2hop=True), dict(tail_sources=2),
                   dict(backend=AtlasBackend(atlas))):
            with self.subTest(**{k: str(v)[:20] for k, v in kw.items()}), self.assertRaises(ValueError):
                OrientServer(atlas, **{"lean_mcp": True, "hybrid_bm25": True, "lazy_anchors": True, **kw})
        lazy = AtlasBackend(atlas, hybrid_bm25=True, lazy_anchors=True)
        for kw, message in (
            (dict(include_structured_content=True), "text-only"), (dict(hybrid_bm25=False), "requires hybrid_bm25=True"),
            (dict(backend=lazy, include_structured_content=True), "text-only"),
            (dict(backend=lazy, max_bridges=0), "set it on the supplied backend"),
            (dict(max_bridges=0, lazy_anchors=False), "max_bridges requires lazy_anchors=True"),
            *((dict(max_bridges=bad), "max_bridges must be an integer >= 0") for bad in (-1, True, 1.0, "0")),
        ):
            with self.subTest(**{k: str(v)[:20] for k, v in kw.items()}), self.assertRaisesRegex(ValueError, message):
                OrientServer(atlas, **{"lean_mcp": True, "hybrid_bm25": True, "lazy_anchors": True, **kw})
        for argv in ([], ["--lean-mcp", "--evidence-set"], ["--lean-mcp", "--sig-2hop"], ["--lean-mcp", "--bounded-rrf"]):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()) as stderr, \
                    self.assertRaises(SystemExit) as raised:
                mcp_orient.main(["--index", "x", "--lazy-anchors", *argv])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("--lazy-anchors requires --lean-mcp", stderr.getvalue())
        hybrid, wired = ["--lean-mcp", "--hybrid-bm25"], ["--lean-mcp", "--hybrid-bm25", "--lazy-anchors"]
        for argv, message in (
            (["--lean-mcp", "--lazy-anchors"], "--lazy-anchors requires --hybrid-bm25"),
            ([*wired, "--structured-content"], "--lazy-anchors cannot combine with --structured-content"),
            ([*wired, "--max-bridges", "-1"], "--max-bridges must be >= 0"),
            ([*wired, "--max-bridges", "1.5"], "invalid int value"),
            ([*hybrid, "--max-bridges", "0"], "--max-bridges requires --lazy-anchors"),
        ):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()) as stderr, \
                    self.assertRaises(SystemExit) as raised:
                mcp_orient.main(["--index", "x", *argv])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn(message, stderr.getvalue())
        for argv in (["--lazy-anchors"], ["--max-bridges", "0"]):
            with self.subTest(proxy=argv), contextlib.redirect_stderr(io.StringIO()) as stderr, \
                    self.assertRaises(SystemExit) as raised, \
                    mock.patch.object(mcp_orient.socket, "create_connection") as connect:
                mcp_orient.main(["--connect-tcp", "127.0.0.1:9", *argv])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn(f"{argv[0]} is a daemon startup option", stderr.getvalue())
            connect.assert_not_called()

    def test_real_stdio_process_serves_the_bounded_wire(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._atlas(self._files()).save(tmp)
            request = {"jsonrpc": "2.0", "id": "x", "method": "tools/call",
                       "params": {"name": "atlas_orient", "arguments": {"query": self.QUERY}}}
            for extra in ([], ["--max-bridges", "0"]):
                with self.subTest(extra=extra):
                    proc = subprocess.run(
                        [sys.executable, "-B", "-P", "-m", "atlas.mcp_orient", "--index", tmp, "--encoder", "hashing",
                         "--lean-mcp", "--hybrid-bm25", "--lazy-anchors", *extra],
                        input=json.dumps(request).encode() + b"\n", capture_output=True, cwd=REPO_ROOT, timeout=300,
                        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "CUDA_VISIBLE_DEVICES": "-1"},
                    )
                    self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
                    self.assertLessEqual(len(proc.stdout), 2048)
                    wire = json.loads(json.loads(proc.stdout)["result"]["content"][0]["text"])
                    self.assertTrue(wire["pointers"] and wire["truncated"])
                    self.assertEqual((bool(wire["bridges"]), "anchors" in wire), (not extra, not extra))
                    self.assertRegex(wire["snapshot"]["loaded_manifest_sha256"], "^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
