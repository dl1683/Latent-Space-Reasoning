"""Track A V3b: active-only source provenance, empty-source census, durable commit fences."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from atlas import cli as cli_mod
from atlas import snapshot as snap_mod
from atlas.__main__ import main as atlas_main
from atlas.chunk import CustodyViolationError, DirectoryScan, reject_protected_eval_path, scan_directory_sources
from atlas.custody import Pin, Publication
from atlas.embed import HashingEncoder
from atlas.chunk import unique_sources
from atlas.engine import Atlas, _ensure_cartography, _merge_hot_intervals
from atlas import mcp_orient
from atlas.mcp_orient import OrientServer, _NoEncoder
from atlas.snapshot import (
    AtlasSnapshot,
    SnapshotConflict,
    _bounded_myers_changed_intervals,
    _disk_manifest_token,
    _line_hashes_lf,
)

ENC = HashingEncoder(dim=64)


def _lines(*items: str) -> tuple[bytes, ...]:
    return _line_hashes_lf("".join(f"{x}\n" for x in items).encode())


def _lcs_len(a: tuple[bytes, ...], b: tuple[bytes, ...]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) - 1, -1, -1):
        for j in range(len(b) - 1, -1, -1):
            dp[i][j] = dp[i + 1][j + 1] + 1 if a[i] == b[j] else max(dp[i + 1][j], dp[i][j + 1])
    return dp[0][0]


def _check_ses(test: unittest.TestCase, old: tuple[bytes, ...], new: tuple[bytes, ...]) -> tuple:
    """Independent oracle: unchanged new lines form a common subsequence of maximal (LCS) length."""
    status, intervals = _bounded_myers_changed_intervals(old, new)
    test.assertEqual(status, "exact")
    changed = {i for a, b in intervals for i in range(a, b + 1)}
    kept = [new[i - 1] for i in range(1, len(new) + 1) if i not in changed]
    test.assertEqual(len(kept), _lcs_len(old, new))
    it = iter(old)
    test.assertTrue(all(any(x == y for y in it) for x in kept))  # subsequence of old
    for (a0, a1), (b0, _b1) in zip(intervals, intervals[1:]):
        test.assertGreater(b0, a1 + 1)  # merged and strictly increasing
    return intervals


def _sources() -> list[tuple[str, bytes]]:
    return [
        ("a/alpha.md", b"alpha quokka ledger\nstable line two\nstable line three\n"),
        ("b/beta.md", b"beta zephyr routing\nsecond beta line\nthird beta line\nfourth beta line\n"),
        ("c/gamma.md", b"gamma walrus manifest\nonly gamma here\n"),
    ]


def _build(empty: tuple[str, ...] = ("pkg/py.typed",)) -> Atlas:
    snap = AtlasSnapshot.build_from_sources(_sources(), ENC, empty_sources=empty)
    return Atlas(snap, ENC)


def _manifest(d: Path) -> dict:
    return json.loads((d / "manifest.json").read_text(encoding="utf-8"))


_REDACTED_SIDECAR = ("redacted_line_hash_off.npy", "redacted_line_hashes.npy")
_LEGACY_SIDECAR = ("line_hash_off.npy", "line_hashes.npy")


def _to_legacy_sidecar(d: Path, version: int | None) -> None:
    """Rewrite a fresh save into the pre-isolation layout: `line_hash_sources` + `line_hash_off.npy` /
    `line_hashes.npy` (`version=2`: what a Commit 3c writer published; None: an unversioned raw writer)."""
    meta = _manifest(d)
    adir = d / meta["arrays_dir"]
    for new, old in zip(_REDACTED_SIDECAR, _LEGACY_SIDECAR):
        (adir / new).rename(adir / old)
    meta["line_hash_sources"] = meta.pop("redacted_line_hash_sources")
    if version is None:
        meta.pop("line_hash_version", None)
    else:
        meta["line_hash_version"] = version
    (d / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")


def _bl(resp: dict) -> dict:
    """A default lean-MCP tool result: text-only; content[0].text is the lossless JSON payload."""
    if "structuredContent" in resp:
        raise AssertionError(f"default lean-MCP result must be text-only: {sorted(resp)}")
    return json.loads(resp["content"][0]["text"])


class _FaultyAppend:
    """Receipt append seam: writes `keep` bytes of each row (None = all), then fails at `fail_at`."""

    def __init__(self, path: Path, *, keep: int | None = None, fail_at: str = "write") -> None:
        self.path, self.keep, self.fail_at = path, keep, fail_at

    def __enter__(self) -> "_FaultyAppend":
        self.stream = open(self.path, "ab")
        return self

    def __exit__(self, *exc: object) -> bool:
        self.stream.close()
        return False

    def write(self, data: bytes) -> int:
        self.stream.write(data if self.keep is None else data[: self.keep])
        self.stream.flush()
        if self.fail_at == "write":
            raise OSError("disk full")
        return len(data)

    def flush(self) -> None:
        self.stream.flush()
        if self.fail_at == "flush":
            raise OSError("flush failed")


class MyersDeltaTests(unittest.TestCase):
    def test_line_hashes_lf_coordinates(self) -> None:
        self.assertEqual(_line_hashes_lf(b""), ())
        self.assertEqual(len(_line_hashes_lf(b"a\nb\n")), 2)
        self.assertEqual(len(_line_hashes_lf(b"a\nb")), 2)
        self.assertEqual(len(_line_hashes_lf(b"a\rb\n")), 1)  # bare CR never splits
        self.assertNotEqual(_line_hashes_lf(b"a\r\n")[0], _line_hashes_lf(b"a\n")[0])
        self.assertNotEqual(_line_hashes_lf(b"a\nb")[1], _line_hashes_lf(b"a\nb\n")[1])

    def test_tide_to_diet_true_lcs(self) -> None:
        old, new = _lines("t", "i", "d", "e"), _lines("d", "i", "e", "t")
        intervals = _check_ses(self, old, new)
        self.assertEqual(sum(b - a + 1 for a, b in intervals), 2)  # LCS length 2 -> 2 changed new lines

    def test_repeated_lines_deletion_crlf_and_overflow(self) -> None:
        _check_ses(self, _lines("x", "x", "y", "x"), _lines("x", "y", "x", "x", "y"))
        self.assertEqual(_bounded_myers_changed_intervals(_lines("a", "b", "c"), _lines("a", "c")), ("exact", ()))
        self.assertEqual(_bounded_myers_changed_intervals(_lines("a"), ()), ("exact", ()))
        self.assertEqual(_bounded_myers_changed_intervals((), _lines("a", "b")), ("exact", ((1, 2),)))
        crlf = _line_hashes_lf(b"a\r\nb\r\nc\r\n")
        self.assertEqual(_bounded_myers_changed_intervals(crlf, _line_hashes_lf(b"a\r\nB\r\nc\r\n")),
                         ("exact", ((2, 2),)))
        self.assertEqual(_bounded_myers_changed_intervals(_line_hashes_lf(b"a\nb"), _line_hashes_lf(b"a\nb\n")),
                         ("exact", ((2, 2),)))
        old = tuple(_lines(*[f"keep{i}" for i in range(40)]))
        many = list(old)
        for i in range(0, 40, 2):
            many[i] = _lines(f"edit{i}")[0]
        self.assertEqual(_bounded_myers_changed_intervals(old, tuple(many)), ("unknown", ()))  # 20 > 16 intervals
        self.assertEqual(_bounded_myers_changed_intervals(old, tuple(many), max_intervals=32)[0], "exact")
        self.assertEqual(_bounded_myers_changed_intervals(old, tuple(many), max_d=10), ("unknown", ()))
        # max_lines bounds the residual window left after the prefix/suffix strip.
        self.assertEqual(_bounded_myers_changed_intervals(old, tuple(many), max_lines=8), ("unknown", ()))
        self.assertEqual(_bounded_myers_changed_intervals(old, old[:1], max_lines=8), ("exact", ()))

    def test_large_contiguous_append_insert_delete_are_exact(self) -> None:
        base = _lines(*[f"base{i}" for i in range(10)])
        block = _lines(*[f"new{i}" for i in range(300)])  # > max_d=256 contiguous lines
        self.assertEqual(_bounded_myers_changed_intervals(base, base + block), ("exact", ((11, 310),)))
        mid = base[:5] + block + base[5:]
        self.assertEqual(_bounded_myers_changed_intervals(base, mid), ("exact", ((6, 305),)))
        self.assertEqual(_bounded_myers_changed_intervals(mid, base), ("exact", ()))  # 300-line delete
        self.assertEqual(_bounded_myers_changed_intervals(base + block, base), ("exact", ()))
        self.assertEqual(_bounded_myers_changed_intervals(base, base), ("exact", ()))
        self.assertEqual(_bounded_myers_changed_intervals((), ()), ("exact", ()))
        # Prefix + suffix strip with a small interior edit stays an exact LCS.
        edited = base[:3] + _lines("EDIT") + base[4:]
        self.assertEqual(_check_ses(self, base, edited), ((4, 4),))

    def test_transaction_wide_myers_budget_degrades_to_unknown(self) -> None:
        atlas = _build(empty=())
        edits = [("a/alpha.md", b"alpha quokka ledger\nstable EDIT two\nstable line three\n"),
                 ("b/beta.md", b"beta zephyr routing\nsecond beta EDIT\nthird beta line\nfourth beta line\n")]
        with mock.patch.object(snap_mod, "_MYERS_TXN_MAX_SOURCES", 1):
            atlas.maintain(add_or_edit_sources=edits)
        status = sorted(atlas.snapshot.source_census[sid]["delta_status"] for sid, _ in edits)
        self.assertEqual(status, ["exact", "unknown"])
        unknown = next(e for e in atlas.snapshot.source_census.values() if e["delta_status"] == "unknown")
        self.assertEqual(unknown["changed_line_intervals"], ())


class ProvenanceLedgerTests(unittest.TestCase):
    def test_rotation_edit_withdraw_and_readd(self) -> None:
        atlas = _build()
        snap = atlas.snapshot
        census = snap.source_census
        self.assertEqual(set(census), {"a/alpha.md", "b/beta.md", "c/gamma.md", "pkg/py.typed"})
        a0 = dict(census["a/alpha.md"])
        self.assertEqual((a0["first_observed_v"], a0["last_content_change_v"], a0["delta_status"]), (1, 1, "initial"))
        empty = census["pkg/py.typed"]
        self.assertEqual((empty["byte_len"], empty["indexed_unit_count"]), (0, 0))
        self.assertEqual(empty["content_sha256"], hashlib.sha256(b"").hexdigest())
        self.assertNotIn("pkg/py.typed", snap.source_to_units)
        self.assertIn("pkg/py.typed", snap.active_source_ids())

        atlas.maintain(rotate_epoch=True)
        atlas.maintain(rotate_epoch=True)
        self.assertEqual(snap.source_census["a/alpha.md"], a0)  # 1. rotation never rewrites provenance

        beta_new = b"beta zephyr routing\nsecond beta EDITED\nthird beta line\nfourth beta line\nfifth new\n"
        v_before = snap.data_version
        atlas.maintain(add_or_edit_sources=[("b/beta.md", beta_new)])
        b = snap.source_census["b/beta.md"]
        self.assertEqual(b["last_content_change_v"], v_before + 1)
        self.assertEqual(b["first_observed_v"], 1)
        self.assertEqual((b["delta_status"], b["changed_line_intervals"], b["revision_count"]),
                         ("exact", ((2, 2), (5, 5)), 1))
        self.assertEqual(snap.source_census["a/alpha.md"], a0)

        # Identical-bytes edit: units re-ingest (version bump) but provenance is a no-op.
        atlas.maintain(add_or_edit_sources=[("b/beta.md", beta_new)])
        self.assertEqual(snap.source_census["b/beta.md"], b)

        gamma_occ = snap.source_census["c/gamma.md"]["occurrence_id"]
        v_withdraw = snap.data_version + 1
        atlas.maintain(withdraw_sources=["c/gamma.md"])
        self.assertNotIn("c/gamma.md", snap.source_census)
        self.assertNotIn("c/gamma.md", snap._active_line_hashes)
        self.assertIn([gamma_occ, v_withdraw], snap.retired_occurrences)
        self.assertTrue(all(len(r) == 2 and all(isinstance(x, int) for x in r) for r in snap.retired_occurrences))
        res = atlas.orient("gamma walrus manifest", k=4, evidence_set=True, hybrid_bm25=True)
        self.assertNotIn("c/gamma.md", json.dumps(res.to_dict()))
        mcp = OrientServer(atlas, lean_mcp=True, evidence_set=True, hybrid_bm25=True).call_orient(
            {"query": "gamma walrus manifest", "k": 4})
        self.assertNotIn("c/gamma.md", mcp["content"][0]["text"])
        with tempfile.TemporaryDirectory() as d:
            atlas.save(d)
            meta = _manifest(Path(d))
            for key in ("source_census", "retired_occurrences", "redacted_line_hash_sources"):
                self.assertNotIn("c/gamma.md", json.dumps(meta[key]))
            self.assertEqual(set(meta["redacted_line_hash_sources"]), set(snap.source_census))
            self.assertNotIn("line_hash_sources", meta)

        atlas.maintain(add_or_edit_sources=[("c/gamma.md", dict(_sources())["c/gamma.md"])])
        g = snap.source_census["c/gamma.md"]
        self.assertGreater(g["occurrence_id"], gamma_occ)
        self.assertEqual((g["first_observed_v"], g["last_content_change_v"], g["delta_status"]),
                         (snap.data_version, snap.data_version, "initial"))

    def test_pointer_obs_edited_lines_lane_and_observed_count(self) -> None:
        atlas = _build()
        atlas.maintain(add_or_edit_sources=[(
            "b/beta.md", b"beta zephyr routing\nsecond beta EDITED\nthird beta line\nfourth beta line\n",
        )])
        res = atlas.orient("beta zephyr routing", k=3, evidence_set=True, hybrid_bm25=True)
        self.assertEqual(len(res.pointer_lanes), len(res.pointers))
        self.assertTrue(set(res.pointer_lanes) <= {"lex", "dense", "hybrid", "hop2"})
        i = [p.source_id for p in res.pointers].index("b/beta.md")
        v = atlas.snapshot.data_version
        self.assertEqual(res.pointer_obs[i], (1, v))
        self.assertEqual(res.pointer_edited_lines[i], ((2, 2),))
        self.assertGreater(res.pointer_q_overlap[i], 0)
        self.assertEqual(res.pointer_lanes[i], "hybrid")
        self.assertEqual((res.n_observed_sources, res.n_indexed_sources), (4, 3))
        dense = atlas.orient("beta zephyr routing", k=2)
        self.assertEqual(set(dense.pointer_lanes), {"dense"})

    def test_input_validation_fails_closed_before_staging(self) -> None:
        atlas = _build()
        head, state = atlas.head(), atlas.snapshot.__dict__
        bad = [
            dict(add_or_edit_sources=[("x.md", b"a\n"), ("x.md", b"b\n")]),
            dict(empty_sources=["e", "e"]),
            dict(add_or_edit_sources=[("x.md", b"a\n")], empty_sources=["x.md"]),
            dict(add_or_edit_sources=[("x.md", b"a\n")], withdraw_sources=["x.md"]),
            dict(empty_sources=["e"], withdraw_sources=["e"]),
        ]
        for kw in bad:
            with self.assertRaises(ValueError):
                atlas.maintain(**kw)
        self.assertIs(atlas.head(), head)
        self.assertIs(atlas.snapshot.__dict__, state)
        with self.assertRaises(ValueError):
            AtlasSnapshot.build_from_sources(_sources(), ENC, empty_sources=["a/alpha.md"])

    def test_nonempty_to_empty_to_withdraw_to_readd(self) -> None:
        atlas = _build(empty=())
        snap = atlas.snapshot
        occ = snap.source_census["a/alpha.md"]["occurrence_id"]
        atlas.maintain(empty_sources=["a/alpha.md"])
        e = snap.source_census["a/alpha.md"]
        self.assertNotIn("a/alpha.md", snap.source_to_units)
        self.assertEqual((e["occurrence_id"], e["first_observed_v"], e["byte_len"], e["indexed_unit_count"],
                          e["delta_status"], e["changed_line_intervals"]), (occ, 1, 0, 0, "exact", ()))
        self.assertEqual(snap._active_line_hashes.get("a/alpha.md", ()), ())
        v = snap.data_version
        atlas.maintain(empty_sources=["a/alpha.md"])  # still empty: no-op, no version bump
        self.assertEqual(snap.data_version, v)
        big = b"".join(b"filled line %d\n" % i for i in range(300))  # beyond the Myers d budget
        atlas.maintain(add_or_edit_sources=[("a/alpha.md", big)])
        a = snap.source_census["a/alpha.md"]
        self.assertEqual((a["delta_status"], a["changed_line_intervals"]), ("exact", ((1, 300),)))
        self.assertEqual(a["occurrence_id"], occ)


class DurableCommitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "idx"
        _build().save(self.dir)
        self.atlas = Atlas.load(self.dir, ENC)

    def tearDown(self) -> None:
        del self.atlas
        self.tmp.cleanup()

    def _disk_state(self) -> tuple:
        return (_disk_manifest_token(self.dir), sorted(p.name for p in self.dir.iterdir()))

    def test_restart_persistence(self) -> None:
        self.atlas.maintain(add_or_edit_sources=[("b/beta.md", b"beta zephyr routing\nchanged\n")],
                            withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        again = AtlasSnapshot.load(self.dir)
        live = self.atlas.snapshot
        self.assertEqual(again.source_census, live.source_census)
        self.assertEqual(again.retired_occurrences, live.retired_occurrences)
        self.assertEqual(again.next_occurrence_id, live.next_occurrence_id)
        self.assertEqual(again._active_line_hashes, live._active_line_hashes)
        self.assertEqual(again.provenance_schema, 1)
        meta = _manifest(self.dir)
        holders = {p.parent.name for p in self.dir.glob("arrays_*/redacted_line_hashes.npy")}
        # Superseded column sets stay whole (sidecar included) for their grace window.
        self.assertEqual(holders, {meta["arrays_dir"], *meta["retained_arrays"]})
        self.assertNotIn("c/gamma.md", meta["redacted_line_hash_sources"])

    def _assert_failed_commit(self, exc: type[BaseException], **patches) -> None:
        before, head, state = self._disk_state(), self.atlas.head(), self.atlas.snapshot.__dict__
        with contextlib.ExitStack() as stack:
            for target, side in patches.items():
                stack.enter_context(mock.patch(target, side_effect=side))
            with self.assertRaises(exc):
                self.atlas.maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        self.assertEqual(self._disk_state(), before)
        self.assertIs(self.atlas.head(), head)
        self.assertIs(self.atlas.snapshot.__dict__, state)
        self.assertFalse(self.atlas._publication._commit_fenced)  # disk untouched -> reads resume
        res = self.atlas.orient("gamma walrus manifest", k=3)
        self.assertFalse(res.partial and not res.pointers)

    def test_injected_failures_leave_disk_and_head_unchanged(self) -> None:
        real_save = np.save
        calls = {"n": 0}

        def flaky_save(*a, **kw):
            calls["n"] += 1
            if calls["n"] == 3:
                raise OSError("disk full")
            return real_save(*a, **kw)

        self._assert_failed_commit(OSError, **{"atlas.snapshot.np.save": flaky_save})
        self._assert_failed_commit(RuntimeError, **{
            "atlas.snapshot._replace_with_retry": RuntimeError("crash before replace")})
        self._assert_failed_commit(RuntimeError, **{
            "atlas.engine.AtlasSnapshot._maintain_in_place": RuntimeError("provenance staging crash")})
        self._assert_failed_commit(RuntimeError, **{  # after the candidate's provenance mutated
            "atlas.engine._capture_engine_pin": RuntimeError("pin capture crash")})

    def test_cas_conflict_and_before_replace_failure(self) -> None:
        other = Atlas.load(self.dir, ENC)
        other.maintain(withdraw_sources=["a/alpha.md"], persist_dir=self.dir)
        before, head = self._disk_state(), self.atlas.head()
        with self.assertRaises(SnapshotConflict):
            self.atlas.maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        self.assertEqual(self._disk_state(), before)
        self.assertIs(self.atlas.head(), head)
        # A rival's publication is never proof our swap did not land: reads stay fenced,
        # and fenced refresh rejects competing manifests (requiring a fresh load to reconcile).
        self.assertTrue(self.atlas._publication._commit_fenced)
        with self.assertRaises(SnapshotConflict):
            self.atlas.refresh(self.dir)
        self.assertTrue(self.atlas._publication._commit_fenced)

        fresh = Atlas.load(self.dir, ENC)
        snapshot_before = self._disk_state()
        with self.assertRaises(RuntimeError):
            fresh.snapshot.save(self.dir, before_replace=mock.Mock(side_effect=RuntimeError("hook")))
        self.assertEqual(self._disk_state(), snapshot_before)

    def test_orient_abstains_across_disk_to_memory_handoff(self) -> None:
        seen: list = []
        real_replace = snap_mod._replace_with_retry

        def probe() -> None:
            out: list = []
            t = threading.Thread(target=lambda: out.append(self.atlas.orient("gamma walrus manifest", k=3)))
            t.start()
            t.join(30)
            seen.append(out[0])

        def replace_then_probe(src, dst, **kw):
            probe()  # before os.replace (fence up, Tier-1 revocation window)
            real_replace(src, dst, **kw)
            probe()  # after the disk commit, before memory adoption

        with mock.patch("atlas.snapshot._replace_with_retry", side_effect=replace_then_probe):
            self.atlas.maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        self.assertEqual(len(seen), 2)
        for res in seen:
            self.assertEqual(res.pointers, ())
            self.assertTrue(res.partial)
        res = self.atlas.orient("gamma walrus manifest", k=3)
        self.assertNotIn("c/gamma.md", {p.source_id for p in res.pointers})
        self.assertFalse(self.atlas._publication._commit_fenced)

    def test_fence_held_when_disk_commit_outcome_unknown(self) -> None:
        pub = Publication(Pin(0, 0, "p"))
        seq = pub.begin_commit()
        self.assertTrue(pub.read(lambda pin: pin.payload).abstained)
        pub.abort_commit(seq, disk_unchanged=False)
        self.assertTrue(pub.read(lambda pin: pin.payload).abstained)
        self.assertTrue(pub.publish(pub.head(), Pin(0, 1, "q"), clear_fence=True))
        read = pub.read(lambda pin: pin.payload)
        self.assertEqual((read.value, read.abstained), ("q", False))
        seq = pub.begin_commit()
        self.assertTrue(pub.finish_commit(pub.head(), Pin(0, 2, "r"), seq))
        self.assertEqual(pub.read(lambda pin: pin.payload).value, "r")


class PersistedTier1RevocationTests(unittest.TestCase):
    """Tier-1 revocation runs inside before_replace: after the CAS, before the manifest swap."""

    @classmethod
    def setUpClass(cls) -> None:
        from atlas.tests import test_latent_2hop_custody as L

        cls.L, cls.saved_reader = L, L.READER
        L.READER = L._build_reader()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.L.READER = cls.saved_reader

    def test_revocation_is_durable_before_swap_and_survives_failed_swap(self) -> None:
        from atlas.kv_reader import BankRevokedError

        L = self.L
        atlas = L._atlas()
        with tempfile.TemporaryDirectory() as d:
            idx = Path(d) / "idx"
            atlas.save(idx)
            store, _ = L._tier1(atlas, Path(d) / "kv", max_length=64)
            atlas.kv_store, atlas.kv_reader = store, L.READER
            old_pin = store.head()
            keys = [str(u) for u in L._uids(atlas, L.BRIDGE)]
            before, head = _disk_manifest_token(idx), atlas.head()
            disk_at_revoke: list = []
            real_revoke = store.revoke

            def spy(shas, *, reason):
                disk_at_revoke.append(_disk_manifest_token(idx))
                return real_revoke(shas, reason=reason)

            crash = mock.patch("atlas.snapshot._replace_with_retry", side_effect=RuntimeError("crash"))
            with mock.patch.object(store, "revoke", spy), crash:
                with self.assertRaises(RuntimeError):
                    atlas.maintain(withdraw_sources=[L.BRIDGE], persist_dir=idx)
            self.assertEqual(disk_at_revoke, [before])  # revoked while Tier 0 on disk was unchanged
            self.assertEqual(_disk_manifest_token(idx), before)
            self.assertIs(atlas.head(), head)
            with self.assertRaises(BankRevokedError):  # fail closed: revocation already durable
                old_pin.load(keys)
            atlas.maintain(withdraw_sources=[L.BRIDGE], persist_dir=idx)
            self.assertNotIn(L.BRIDGE, AtlasSnapshot.load(idx).active_source_ids())
            self.assertTrue(set(keys).isdisjoint(store.head().unit_ids))
            with self.assertRaises(ValueError):  # Tier-0 and Tier-1 must never share a writer lock
                atlas.maintain(withdraw_sources=["billing/gateway.py"], persist_dir=Path(d) / "kv")


def _write_v1(src: AtlasSnapshot, d: Path) -> None:
    """Write `src` in the legacy latent-atlas-v1 layout (arrays.npz + JSON pointers)."""
    d.mkdir(parents=True, exist_ok=True)
    n = src._n
    adj_off, adj_dst, adj_w = [0], [], []
    for u in range(n):
        row = src.get_row(u)
        adj_dst.extend(row.keys())
        adj_w.extend(row.values())
        adj_off.append(len(adj_dst))
    np.savez(
        d / "arrays.npz", mu_epoch=src.mu_epoch, raw_x=src._X[:n], z_epoch=src._Zb[:n],
        mv_offsets=src._mv_off[: n + 1], mv_q=src._mvq[: int(src._mv_off[n])],
        mv_s=src._mvs[: int(src._mv_off[n])], active_mask=src._active[:n],
        adj_offsets=np.asarray(adj_off), adj_dst=np.asarray(adj_dst, dtype=np.int64),
        adj_w=np.asarray(adj_w, dtype=np.float64),
    )
    meta = {**src._params(), "format": "latent-atlas-v1", "epoch_id": src.epoch_id,
            "data_version": src.data_version, "epoch_unit_count": src.epoch_unit_count,
            "retired_in_epoch": 0, "idf_epoch": src.idf_epoch,
            "pointers": [p.to_dict() for p in src.pointers],
            "sparse_sigs": [dict(src._sparse_sigs[u].items()) for u in range(n)]}
    (d / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")


class LegacyMigrationTests(unittest.TestCase):
    def _check_legacy(self, d: Path) -> None:
        writer = Atlas.load(d, ENC)
        snap = writer.snapshot
        self.assertEqual(snap.provenance_schema, 0)
        a = snap.source_census["a/alpha.md"]
        self.assertEqual((a["first_observed_v"], a["last_content_change_v"], a["delta_status"]),
                         (None, None, "unknown"))
        # Concurrent legacy writers collide fail-closed on the unified CAS token.
        rival = Atlas.load(d, ENC)
        writer.maintain(add_or_edit_sources=[
            ("b/beta.md", b"beta zephyr routing\nrewritten\n"), ("n/new.md", b"novel narwhal entry\n"),
        ], persist_dir=d)
        with self.assertRaises(SnapshotConflict):
            rival.maintain(withdraw_sources=["a/alpha.md"], persist_dir=d)
        self.assertEqual(snap.provenance_schema, 1)
        b = snap.source_census["b/beta.md"]  # first tracked edit: observed from now on
        self.assertEqual((b["first_observed_v"], b["last_content_change_v"], b["delta_status"]),
                         (snap.data_version, snap.data_version, "unknown"))
        new = snap.source_census["n/new.md"]
        self.assertEqual((new["first_observed_v"], new["delta_status"]), (snap.data_version, "initial"))
        res = writer.orient("novel narwhal entry alpha quokka ledger", k=4, evidence_set=True, hybrid_bm25=True)
        obs = dict(zip((p.source_id for p in res.pointers), res.pointer_obs))
        self.assertEqual(obs.get("n/new.md"), (snap.data_version, snap.data_version))
        if "a/alpha.md" in obs:
            self.assertIsNone(obs["a/alpha.md"])
        srv = OrientServer(writer, lean_mcp=True, evidence_set=True, hybrid_bm25=True)
        items = _bl(srv.call_orient({"query": "alpha quokka ledger beta rewritten", "k": 4}))[
            "pointers"]
        by_src = {item["source_id"]: item for item in items}
        self.assertNotIn("obs", by_src["a/alpha.md"])  # untouched legacy source: zero token bloat
        # First tracked change of a legacy source: observed from now on, not yet re-edited.
        self.assertNotIn("obs", by_src["b/beta.md"])

    def test_pre_v3b_v2_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "idx"
            snap = AtlasSnapshot.build_from_sources(_sources(), ENC)
            snap.save(d)
            meta = _manifest(d)
            for key in ("provenance_schema", "next_occurrence_id", "source_census", "retired_occurrences",
                        "line_hash_sources", "redacted_line_hash_sources",
                        "line_hash_version"):  # pre-v3b manifests carry none of these
                meta.pop(key, None)
            (d / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
            self._check_legacy(d)

    def test_format_v1_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "idx"
            _write_v1(AtlasSnapshot.build_from_sources(_sources(), ENC), d)
            self.assertTrue(_disk_manifest_token(d).startswith("sha256:"))
            self._check_legacy(d)


class EmptySourceScanTests(unittest.TestCase):
    def test_scan_separates_empty_excluded_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir()
            (root / "pkg" / "py.typed").write_bytes(b"")
            (root / "pkg" / "mod.py").write_bytes(b"value = 1\n")
            (root / "blob.bin").write_bytes(b"\x00\x01binary")
            from atlas import chunk as chunk_mod

            real_read = chunk_mod._read_scanned_file  # the scanner's ONE handle-bound read

            def flaky(path, *args, **kwargs):
                if Path(path).name == "mod.py":
                    raise PermissionError("locked")
                return real_read(path, *args, **kwargs)

            with mock.patch.object(chunk_mod, "_read_scanned_file", side_effect=flaky):
                scan = scan_directory_sources(str(root))
            self.assertEqual(scan.empty, ["pkg/py.typed"])
            self.assertEqual(scan.sources, [])
            self.assertIn("blob.bin", scan.excluded)
            self.assertEqual([sid for sid, _ in scan.errors], ["pkg/mod.py"])

    def _corpus(self, root: Path) -> None:
        (root / "pkg").mkdir(parents=True)
        (root / "pkg" / "py.typed").write_bytes(b"")
        (root / "pkg" / "mod.py").write_bytes(b"def quokka_handler():\n    return 1\n")
        (root / "notes.md").write_bytes(b"walrus ledger notes\n")

    def test_py_typed_lifecycle_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus, idx = Path(tmp) / "corpus", Path(tmp) / "idx"
            self._corpus(corpus)

            def run() -> dict:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.assertEqual(cli_mod.main(["maintain", str(corpus), "--index", str(idx),
                                                   "--encoder", "hashing"]), 0)
                return json.loads(buf.getvalue())

            run()
            snap = AtlasSnapshot.load(idx)
            self.assertIn("pkg/py.typed", snap.source_census)
            v0 = snap.data_version
            self.assertEqual(run()["sources_withdrawn"], 0)  # restart: no churn
            self.assertEqual(AtlasSnapshot.load(idx).data_version, v0)
            (corpus / "notes.md").write_bytes(b"")  # non-empty -> empty edit keeps identity
            run()
            snap = AtlasSnapshot.load(idx)
            self.assertNotIn("notes.md", snap.source_to_units)
            self.assertEqual(snap.source_census["notes.md"]["byte_len"], 0)
            (corpus / "pkg" / "py.typed").unlink()
            rep = run()
            self.assertEqual(rep["sources_withdrawn"], 1)
            snap = AtlasSnapshot.load(idx)
            self.assertNotIn("pkg/py.typed", snap.source_census)
            self.assertGreater(snap.data_version, v0)
            occ_max = snap.next_occurrence_id
            (corpus / "pkg" / "py.typed").write_bytes(b"")
            run()
            self.assertGreaterEqual(AtlasSnapshot.load(idx).source_census["pkg/py.typed"]["occurrence_id"], occ_max)
            with mock.patch("atlas.cli._SKIP_DIRS", cli_mod._SKIP_DIRS | {"pkg"}):
                self.assertEqual(run()["sources_withdrawn"], 2)  # newly excluded: retired
            self.assertFalse({"pkg/py.typed", "pkg/mod.py"} & AtlasSnapshot.load(idx).active_source_ids())

    def test_py_typed_lifecycle_main_build_and_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus, idx = Path(tmp) / "corpus", Path(tmp) / "idx"
            self._corpus(corpus)

            def run(*argv: str) -> dict:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    self.assertEqual(atlas_main(list(argv)), 0)
                return json.loads(buf.getvalue())

            run("build", str(corpus), "--out", str(idx), "--encoder", "hash", "--dim", "64")
            self.assertIn("pkg/py.typed", AtlasSnapshot.load(idx).source_census)
            v0 = AtlasSnapshot.load(idx).data_version
            run("maintain", str(idx), "--sync", str(corpus))
            self.assertEqual(AtlasSnapshot.load(idx).data_version, v0)
            from atlas import chunk as chunk_mod

            real_read = chunk_mod._read_scanned_file  # the scanner's ONE handle-bound read

            def flaky(path, *args, **kwargs):
                if Path(path).name == "notes.md":
                    raise PermissionError("locked")
                return real_read(path, *args, **kwargs)

            with mock.patch.object(chunk_mod, "_read_scanned_file", side_effect=flaky):
                out = run("maintain", str(idx), "--sync", str(corpus))
            self.assertEqual(out["read_errors"], ["notes.md"])
            self.assertIn("notes.md", AtlasSnapshot.load(idx).source_to_units)  # read error != deletion
            (corpus / "pkg" / "py.typed").unlink()
            run("maintain", str(idx), "--sync", str(corpus))
            snap = AtlasSnapshot.load(idx)
            self.assertNotIn("pkg/py.typed", snap.active_source_ids())
            self.assertGreater(snap.data_version, v0)
            (corpus / "pkg" / "py.typed").write_bytes(b"")
            run("maintain", str(idx), "--sync", str(corpus))
            self.assertEqual(AtlasSnapshot.load(idx).source_census["pkg/py.typed"]["delta_status"], "initial")


class WarmMcpDiskSyncTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "idx"
        _build().save(self.dir)
        self.receipts = Path(self.tmp.name) / "receipts.jsonl"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _server(self, *, bm25_only: bool = False) -> OrientServer:
        if bm25_only:
            atlas = Atlas(AtlasSnapshot.load(self.dir, load_dense=False), _NoEncoder())
        else:
            atlas = Atlas.load(self.dir, ENC)
        return OrientServer(atlas, lean_mcp=True, evidence_set=True, hybrid_bm25=True,
                            lexical_only=bm25_only, receipt_path=self.receipts, run_id="q1")

    def _sources_of(self, srv: OrientServer, query: str = "gamma walrus manifest") -> set[str]:
        out = _bl(srv.call_orient({"query": query, "k": 4}))
        return {p["source_id"] for p in out["pointers"]}

    def _external_withdraw(self, sid: str) -> None:
        Atlas.load(self.dir, ENC).maintain(withdraw_sources=[sid], persist_dir=self.dir)

    def _receipt_lines(self) -> int:
        return len(self.receipts.read_text(encoding="utf-8").splitlines()) if self.receipts.exists() else 0

    def test_external_withdrawal_and_tools_list_freshness(self) -> None:
        for bm25_only in (False, True):
            with self.subTest(bm25_only=bm25_only):
                self.tearDown()
                self.setUp()
                srv = self._server(bm25_only=bm25_only)
                self.assertIn("c/gamma.md", self._sources_of(srv))
                stat = os.stat(self.dir / "manifest.json")
                self._external_withdraw("c/gamma.md")
                os.utime(self.dir / "manifest.json", ns=(stat.st_atime_ns, stat.st_mtime_ns))  # same mtime
                listing = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                self.assertIn("(2 files", listing["result"]["tools"][0]["description"])
                self.assertNotIn("c/gamma.md", self._sources_of(srv))

    def test_same_version_rebuild_refreshes(self) -> None:
        srv = self._server()
        old_token = _disk_manifest_token(self.dir)
        rebuilt = AtlasSnapshot.build_from_sources(_sources()[:2], ENC)  # same e1.v1, new lineage
        rebuilt.save(self.dir)
        self.assertNotEqual(_disk_manifest_token(self.dir), old_token)
        self.assertNotIn("c/gamma.md", self._sources_of(srv))

    def test_withdrawal_during_blocked_query_retries_once(self) -> None:
        srv = self._server()
        real = srv.backend.orient
        calls = {"n": 0}

        def racing(*a, **kw):
            out = real(*a, **kw)
            calls["n"] += 1
            if calls["n"] == 1:
                self._external_withdraw("c/gamma.md")
            return out

        with mock.patch.object(srv.backend, "orient", side_effect=racing):
            got = self._sources_of(srv)
        self.assertEqual(calls["n"], 2)
        self.assertNotIn("c/gamma.md", got)
        self.assertEqual(self._receipt_lines(), 1)  # only the accepted retry wrote a receipt
        (row,) = self._receipts()
        self.assertNotIn("event", row)  # zero stale_aborted rows
        self.assertEqual(row["call_index"], 1)

    _ABORT_KEYS = {
        "schema_version", "accounting_semantics", "run_id", "call_index", "event", "requested_backend", "actual_backend",
        "source_manifest_id", "pin_identity", "admitted_items", "used_items", "reader_invocations",
        "memory_status", "native_memory_success", "partial", "fallback", "raw_source_reads", "latent_steps",
        "memory_budget", "backend_invocations", "abort_reason", "adopted_before_abort", "backend_wall_ms",
    }
    _Q = {"query": "gamma walrus manifest", "k": 4}

    def _receipts(self) -> list[dict]:
        raw = self.receipts.read_bytes() if self.receipts.exists() else b""
        self.assertTrue(raw == b"" or raw.endswith(b"\n"))  # every committed row is newline-terminated
        return [json.loads(line) for line in raw.split(b"\n") if line.strip()]

    def _tool_call(self, srv: OrientServer) -> dict:
        return srv.handle({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                           "params": {"name": "atlas_orient", "arguments": self._Q}})["result"]

    def _abort(self, srv: OrientServer) -> None:
        srv._write_stale_abort_receipt(backend_invocations=1, abort_reason="generation_changed",
                                       adopted_before_abort=True, backend_wall_ms=1.0)

    def test_double_churn_and_refresh_failure_write_terminal_abort_receipts(self) -> None:
        import re

        srv = self._server()
        real = srv.backend.orient
        victims = iter(["c/gamma.md", "b/beta.md"])

        def churn(*a, **kw):
            out = real(*a, **kw)
            self._external_withdraw(next(victims))
            return out

        with mock.patch.object(srv.backend, "orient", side_effect=churn):
            out = srv.call_orient(self._Q)
        self._assert_empty_partial(out)

        self._external_withdraw("a/alpha.md")
        with mock.patch.object(srv.atlas, "refresh", side_effect=OSError("boom at /secret/place")):
            out = srv.call_orient(self._Q)
        self._assert_empty_partial(out)
        rows = self._receipts()
        self.assertEqual([r.get("event") for r in rows], ["stale_aborted", "stale_aborted"])
        churned, refresh = rows
        self.assertEqual((churned["call_index"], churned["backend_invocations"], churned["abort_reason"],
                          churned["adopted_before_abort"]), (1, 2, "generation_changed", True))
        self.assertGreaterEqual(churned["backend_wall_ms"], 0.0)
        self.assertEqual((refresh["call_index"], refresh["backend_invocations"], refresh["abort_reason"],
                          refresh["adopted_before_abort"], refresh["backend_wall_ms"]),
                         (2, 0, "refresh_failed", True, 0.0))
        for row in rows:
            self.assertEqual(set(row), self._ABORT_KEYS)  # no query_sha256, run_totals, or manifest data
            self.assertEqual((row["schema_version"], row["run_id"], row["memory_status"], row["partial"]),
                             (1, "q1", "stale_aborted", True))
            self.assertEqual((row["source_manifest_id"], row["pin_identity"], row["admitted_items"],
                              row["used_items"], row["memory_budget"]), (None, None, [], [], None))
        text = self.receipts.read_text(encoding="utf-8")
        for leak in ("gamma", "beta", "alpha", "walrus", "boom", "secret", "sha256", "query"):
            self.assertNotIn(leak, text)
        self.assertIsNone(re.search(r"[0-9a-f]{16}", text))  # no manifest-token prefix or digest
        restarted = self._server()  # restart restores the identical aggregate
        self.assertEqual(restarted._call_index, 2)
        self.assertEqual(restarted._run_totals, srv._run_totals)
        self.assertEqual((srv._run_totals["calls"], srv._run_totals["partial_calls"]), (2, 2))
        self.assertFalse(restarted.call_orient(self._Q)["isError"])
        self.assertEqual([r["call_index"] for r in self._receipts()], [1, 2, 3])

    def test_unreadable_manifest_post_check_aborts_with_reason(self) -> None:
        srv = self._server()
        real = srv._disk_token_now
        seen = {"n": 0}

        def flaky() -> str | None:  # pre-checks read the manifest; every post-check finds it unreadable
            seen["n"] += 1
            return None if seen["n"] % 2 == 0 else real()

        with mock.patch.object(srv, "_disk_token_now", side_effect=flaky):
            self._assert_empty_partial(srv.call_orient(self._Q))
        (row,) = self._receipts()
        self.assertEqual((row["event"], row["abort_reason"], row["backend_invocations"]),
                         ("stale_aborted", "manifest_unreadable", 2))

    def test_startup_truncates_uncommitted_tail_rows(self) -> None:
        for name in ("torn", "parseable_without_newline"):
            with self.subTest(tail=name):
                self.tearDown()
                self.setUp()
                self._server().call_orient(self._Q)
                committed = self.receipts.read_bytes()
                row = json.loads(committed)
                tail = (b'{"schema_version":1,"run_id":"q1","call_ind' if name == "torn"
                        else json.dumps({**row, "call_index": 2}).encode())
                with open(self.receipts, "ab") as stream:
                    stream.write(tail)
                srv = self._server()
                self.assertEqual(self.receipts.read_bytes(), committed)  # uncommitted row removed
                self.assertEqual((srv._call_index, srv._run_totals["calls"]), (1, 1))
                srv.call_orient({"query": "beta zephyr routing", "k": 2})
                self.assertEqual([r["call_index"] for r in self._receipts()], [1, 2])  # never joined
        good = self.receipts.read_bytes()
        self.receipts.write_bytes(good + b'{"partial":fal')
        with mock.patch.object(OrientServer, "_truncate_receipt", side_effect=OSError("locked")):
            with self.assertRaisesRegex(ValueError, "cannot truncate uncommitted receipt tail"):
                self._server()
        self.receipts.write_bytes(good + b'{"schema_version":1,"run_id":"q1",BROKEN}' + bytes([10]))
        with self.assertRaisesRegex(ValueError, "invalid receipt JSON"):  # a malformed COMMITTED row
            self._server()

    def test_partial_append_rolls_back_in_both_writers(self) -> None:
        srv = self._server()
        srv.call_orient(self._Q)
        committed = self.receipts.read_bytes()
        torn = lambda: _FaultyAppend(self.receipts, keep=20)  # noqa: E731
        err_buf = io.StringIO()
        with mock.patch.object(srv, "_open_receipt_append", side_effect=torn), \
                contextlib.redirect_stderr(err_buf):
            reply = self._tool_call(srv)
            self._abort(srv)  # the stale writer swallows the same failure
        self.assertTrue(reply["isError"])
        self.assertEqual(reply["content"][0]["text"], "atlas_orient failed: internal error")
        self.assertIn("disk full", err_buf.getvalue())
        self.assertEqual(self.receipts.read_bytes(), committed)  # rolled back to the previous size
        self.assertIsNone(srv._receipt_tainted_offset)
        # Both failed writers still count in run totals (never hidden), but neither allocates a
        # call_index, so committed indices stay gap-free.
        self.assertEqual((srv._call_index, srv._run_totals["calls"]), (1, 3))
        srv.call_orient(self._Q)
        self.assertEqual([r["call_index"] for r in self._receipts()], [1, 2])
        self.assertEqual(self._server()._call_index, 2)

    def test_rollback_failure_taints_blocks_and_repairs(self) -> None:
        srv = self._server()
        srv.call_orient(self._Q)
        committed = self.receipts.read_bytes()
        with mock.patch.object(srv, "_open_receipt_append", side_effect=lambda: _FaultyAppend(self.receipts, keep=20)), \
                mock.patch.object(srv, "_truncate_receipt", side_effect=OSError("locked")):
            self.assertTrue(self._tool_call(srv)["isError"])
        self.assertEqual(srv._receipt_tainted_offset, len(committed))
        torn = self.receipts.read_bytes()
        self.assertEqual(torn[:len(committed)], committed)
        self.assertGreater(len(torn), len(committed))
        err_buf = io.StringIO()
        with mock.patch.object(srv, "_truncate_receipt", side_effect=OSError("locked")), \
                contextlib.redirect_stderr(err_buf):
            blocked = self._tool_call(srv)
            self._abort(srv)
        self.assertTrue(blocked["isError"])
        self.assertEqual(blocked["content"][0]["text"], "atlas_orient failed: internal error")
        self.assertIn("unrepaired torn tail", err_buf.getvalue())
        self.assertEqual(self.receipts.read_bytes(), torn)  # nothing appended onto the torn tail
        self.assertEqual(srv._call_index, 1)
        self.assertFalse(srv.call_orient(self._Q)["isError"])  # repair succeeds, appends resume
        self.assertIsNone(srv._receipt_tainted_offset)
        self.assertEqual([r["call_index"] for r in self._receipts()], [1, 2])
        self.assertEqual(self._server()._call_index, 2)

    def test_post_flush_failure_with_complete_row_reconciles_forward(self) -> None:
        srv = self._server()
        srv.call_orient(self._Q)
        with mock.patch.object(srv, "_open_receipt_append",
                               side_effect=lambda: _FaultyAppend(self.receipts, fail_at="flush")), \
                mock.patch.object(srv, "_truncate_receipt", side_effect=OSError("locked")):
            self.assertFalse(srv.call_orient(self._Q)["isError"])  # exact readback: row is committed
            self._abort(srv)
        self.assertIsNone(srv._receipt_tainted_offset)
        self.assertEqual(srv._call_index, 3)
        srv.call_orient(self._Q)
        rows = self._receipts()
        self.assertEqual([r["call_index"] for r in rows], [1, 2, 3, 4])  # no duplicate index
        self.assertEqual(rows[2]["event"], "stale_aborted")
        restarted = self._server()
        self.assertEqual((restarted._call_index, restarted._run_totals), (4, srv._run_totals))

    def test_unverified_stat_after_failed_append_taints(self) -> None:
        srv = self._server()
        srv.call_orient(self._Q)
        committed = self.receipts.read_bytes()
        real_size = srv._receipt_size
        seen = {"n": 0}

        def size() -> int:  # the pre-append size read works; every post-failure stat fails
            seen["n"] += 1
            if seen["n"] == 1:
                return real_size()
            raise OSError("stat failed")

        with mock.patch.object(srv, "_open_receipt_append", side_effect=lambda: _FaultyAppend(self.receipts, keep=20)), \
                mock.patch.object(srv, "_receipt_size", side_effect=size):
            self.assertTrue(self._tool_call(srv)["isError"])
        self.assertEqual(srv._receipt_tainted_offset, len(committed))  # rollback ran but stayed unverified
        err_buf = io.StringIO()
        with mock.patch.object(srv, "_receipt_size", side_effect=OSError("stat failed")), \
                contextlib.redirect_stderr(err_buf):
            blocked = self._tool_call(srv)
        self.assertEqual(blocked["content"][0]["text"], "atlas_orient failed: internal error")
        self.assertIn("unrepaired torn tail", err_buf.getvalue())
        self.assertFalse(srv.call_orient(self._Q)["isError"])
        self.assertEqual([r["call_index"] for r in self._receipts()], [1, 2])

    def test_short_write_missing_newline_never_counts(self) -> None:
        srv = self._server()
        srv.call_orient(self._Q)
        committed = self.receipts.read_bytes()

        class _ShortWrite(_FaultyAppend):
            calls = 0

            def write(self, data: bytes) -> int:  # first write drops the final newline, then stalls
                type(self).calls += 1
                if type(self).calls > 1:
                    return 0
                self.stream.write(data[:-1])
                self.stream.flush()
                return len(data) - 1

        err_buf = io.StringIO()
        with mock.patch.object(srv, "_open_receipt_append", side_effect=lambda: _ShortWrite(self.receipts)), \
                contextlib.redirect_stderr(err_buf):
            reply = self._tool_call(srv)
        self.assertTrue(reply["isError"])
        self.assertEqual(reply["content"][0]["text"], "atlas_orient failed: internal error")
        self.assertIn("short write", err_buf.getvalue())
        self.assertEqual(self.receipts.read_bytes(), committed)  # rolled back: no delimiter-less row
        self.assertIsNone(srv._receipt_tainted_offset)
        self.assertEqual((srv._call_index, srv._run_totals["calls"]), (1, 2))  # counted, never committed
        srv.call_orient(self._Q)
        self.assertEqual([r["call_index"] for r in self._receipts()], [1, 2])

    def test_blank_committed_line_rejected_on_startup(self) -> None:
        self._server().call_orient(self._Q)
        good = self.receipts.read_bytes()
        for blank in (b"\n", b"   \n", b"\t \r\n"):
            with self.subTest(blank=blank):
                self.receipts.write_bytes(good + blank)
                with self.assertRaisesRegex(ValueError, "blank committed receipt line"):
                    self._server()

    def test_two_servers_share_one_log_without_duplicates_or_lost_rows(self) -> None:
        a, b = self._server(), self._server()  # same receipt_path and run_id, independent locks
        a.call_orient(self._Q)
        b.call_orient(self._Q)
        a.call_orient(self._Q)
        self._abort(b)
        b.call_orient(self._Q)
        self.assertEqual([r["call_index"] for r in self._receipts()], [1, 2, 3, 4, 5])
        committed = self.receipts.read_bytes()
        # Server B's append fails AFTER server A committed rows B has not read yet: B re-syncs
        # under the shared lock first, so its rollback offset can never cut into A's rows.
        a.call_orient(self._Q)
        after_a = self.receipts.read_bytes()
        self.assertGreater(len(after_a), len(committed))
        with mock.patch.object(b, "_open_receipt_append", side_effect=lambda: _FaultyAppend(self.receipts, keep=20)):
            self.assertTrue(self._tool_call(b)["isError"])
        self.assertEqual(self.receipts.read_bytes(), after_a)  # A's committed row survives B's rollback
        # B's rollback fails too: the torn tail taints B, A repairs it, and B never erases A's rows.
        with mock.patch.object(b, "_open_receipt_append", side_effect=lambda: _FaultyAppend(self.receipts, keep=20)), \
                mock.patch.object(b, "_truncate_receipt", side_effect=OSError("locked")):
            self.assertTrue(self._tool_call(b)["isError"])
        self.assertIsNotNone(b._receipt_tainted_offset)
        a.call_orient(self._Q)  # A truncates the uncommitted tail under the lock, then appends
        b.call_orient(self._Q)
        indices = [r["call_index"] for r in self._receipts()]
        self.assertEqual(indices, list(range(1, len(indices) + 1)))  # monotonic, unique
        self.assertEqual(indices[-1], 8)
        self.assertTrue(self.receipts.read_bytes().startswith(after_a))
        restarted = self._server()
        # B's two failed tool calls ride in its row-8 run_totals: 8 committed rows, 10 counted calls.
        self.assertEqual((restarted._call_index, restarted._run_totals["calls"]), (8, 10))
        self.assertEqual((a._call_index, b._call_index), (7, 8))

    def test_interleaved_failed_append_never_erases_another_writers_row(self) -> None:
        a, b = self._server(), self._server()
        a.call_orient(self._Q)
        committed = self.receipts.read_bytes()
        started, release = threading.Event(), threading.Event()

        class _PausedFailingAppend(_FaultyAppend):
            def write(self, data: bytes) -> int:  # A: half a row on disk, paused, then fails
                self.stream.write(data[: len(data) // 2])
                self.stream.flush()
                started.set()
                release.wait(10)
                raise OSError("disk full")

        errors: list[BaseException] = []

        def run_a() -> None:
            try:
                a.call_orient(self._Q)
            except BaseException as exc:  # noqa: BLE001 - surfaced below
                errors.append(exc)

        with mock.patch.object(a, "_open_receipt_append", side_effect=lambda: _PausedFailingAppend(self.receipts)):
            ta = threading.Thread(target=run_a)
            ta.start()
            self.assertTrue(started.wait(10))
            tb = threading.Thread(target=b.call_orient, args=(self._Q,))
            tb.start()
            tb.join(0.3)
            self.assertTrue(tb.is_alive())  # B waits on the shared lock; it never appends mid-row
            release.set()
            ta.join(10)
            tb.join(10)
        self.assertEqual([type(e) for e in errors], [OSError])
        rows = self._receipts()  # A's rollback ran before B appended: B's row is intact
        self.assertEqual([r["call_index"] for r in rows], [1, 2])
        self.assertTrue(self.receipts.read_bytes().startswith(committed))
        a.call_orient(self._Q)
        self.assertEqual([r["call_index"] for r in self._receipts()], [1, 2, 3])

    def test_startup_tail_repair_waits_for_the_cross_process_lock(self) -> None:
        a = self._server()
        a.call_orient(self._Q)
        committed = self.receipts.read_bytes()
        started, release = threading.Event(), threading.Event()

        class _SlowAppend(_FaultyAppend):
            def write(self, data: bytes) -> int:  # an in-flight row: half written, then paused
                half = len(data) // 2
                self.stream.write(data[:half])
                self.stream.flush()
                started.set()
                release.wait(10)
                self.stream.write(data[half:])
                self.stream.flush()
                return len(data)

        with mock.patch.object(a, "_open_receipt_append", side_effect=lambda: _SlowAppend(self.receipts)):
            writer = threading.Thread(target=a.call_orient, args=(self._Q,))
            writer.start()
            self.assertTrue(started.wait(10))
            box: list[OrientServer] = []
            starter = threading.Thread(target=lambda: box.append(self._server()))
            starter.start()
            starter.join(0.3)
            self.assertTrue(starter.is_alive())  # startup blocks on the lock instead of truncating
            self.assertGreater(len(self.receipts.read_bytes()), len(committed))
            release.set()
            writer.join(10)
            starter.join(10)
        self.assertEqual([r["call_index"] for r in self._receipts()], [1, 2])  # in-flight row kept
        self.assertEqual(box[0]._call_index, 2)

    def _assert_empty_partial(self, out: dict) -> None:
        sc = _bl(out)
        self.assertEqual(sc["pointers"], [])
        self.assertTrue(sc["snapshot"]["partial"])
        text = out["content"][0]["text"]
        for leak in ("gamma.md", "beta.md", "alpha.md", "walrus"):
            self.assertNotIn(leak, text)
        self.assertEqual(set(sc), {"pointers", "snapshot"})


class PointerProjectionTests(unittest.TestCase):
    def test_lane_q_overlap_obs_and_pointers_only_contract(self) -> None:
        atlas = _build()
        atlas.maintain(add_or_edit_sources=[(
            "b/beta.md", b"beta zephyr routing\nsecond beta EDITED\nthird beta line\nfourth beta line\n",
        )])
        kw = dict(evidence_set=True, hybrid_bm25=True, lean_mcp=True)
        facts = OrientServer(atlas, **kw).call_orient({"query": "beta zephyr routing", "k": 3})
        items = _bl(facts)["pointers"]
        self.assertTrue(all(item["lane"] in {"lex", "dense", "hybrid", "hop2"} for item in items))
        for item in items:
            if "q_overlap" in item:
                self.assertEqual(item["q_overlap"], 0)
        beta = next(item for item in items if item["source_id"] == "b/beta.md")
        self.assertEqual(beta["obs"], [1, atlas.snapshot.data_version])
        self.assertEqual(beta["edited_lines"], [[2, 2]])
        self.assertEqual(_bl(facts)["snapshot"]["n_observed_sources"], 4)
        only = _bl(OrientServer(atlas, output_style="pointers_only", **kw).call_orient(
            {"query": "beta zephyr routing", "k": 3}))["pointers"]
        allowed = {"source_id", "byte_start", "byte_end", "sha256", "epoch_id", "data_version",
                   "line_start", "line_end"}
        self.assertTrue(all(set(item) <= allowed for item in only))

    def test_hot_band_cap_and_csr_equivalence(self) -> None:
        # Adjacent hot spans merge only while the band stays <= 120 lines; a primary > 120 stays whole.
        merged = _merge_hot_intervals([(1, 100, 1.0, True), (110, 130, 0.8, False), (140, 150, 0.7, False)])
        self.assertEqual([(int(m[0]), int(m[1])) for m in merged], [(1, 100), (110, 150)])
        big = _merge_hot_intervals([(1, 200, 1.0, True), (150, 210, 0.9, False)])
        self.assertEqual([(int(m[0]), int(m[1])) for m in big], [(1, 200), (150, 210)])
        inside = _merge_hot_intervals([(1, 200, 1.0, True), (50, 60, 0.9, False)])
        self.assertEqual([(int(m[0]), int(m[1])) for m in inside], [(1, 200)])

        atlas = _build()
        state = atlas.head().payload
        _ensure_cartography(state)
        pos_src = state._pos_src_idx
        for s in range(len(state._src_names)):
            a, b = int(state._src_pos_off[s]), int(state._src_pos_off[s + 1])
            np.testing.assert_array_equal(state._src_pos_idx[a:b], np.flatnonzero(pos_src == s))


class V3bFixPassTests(unittest.TestCase):
    """Regression tests for the V3b consolidated pre-commit fix pass."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "idx"
        _build().save(self.dir)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _sources_in(self, res) -> set[str]:
        return {p.source_id for p in res.pointers}

    # 1. commit-fence safety ------------------------------------------------------------
    def test_failed_retry_never_reopens_a_fenced_stale_head(self) -> None:
        atlas = Atlas.load(self.dir, ENC)
        with mock.patch.object(Publication, "finish_commit", return_value=False):
            with self.assertRaises(RuntimeError):  # disk committed, memory adoption refused
                atlas.maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        self.assertTrue(atlas._publication.is_fenced)
        self.assertNotIn("c/gamma.md", AtlasSnapshot.load(self.dir).active_source_ids())
        # The retry hits the CAS (disk != the live head's persisted token): still fenced.
        with self.assertRaises(SnapshotConflict):
            atlas.maintain(withdraw_sources=["b/beta.md"], persist_dir=self.dir)
        self.assertTrue(atlas._publication.is_fenced)
        res = atlas.orient("gamma walrus manifest", k=3)
        self.assertEqual(res.pointers, ())
        self.assertIn("ORIENTATION_FENCED", res.orientation_text)
        self.assertTrue(atlas.refresh(self.dir))  # re-mirrors disk and lifts the fence
        self.assertFalse(atlas._publication.is_fenced)
        self.assertNotIn("c/gamma.md", self._sources_in(atlas.orient("gamma walrus manifest", k=3)))

    def test_racing_rival_keeps_reads_fenced_until_refresh(self) -> None:
        atlas = Atlas.load(self.dir, ENC)
        head = atlas.head()
        rival = Atlas.load(self.dir, ENC)
        real_lock = snap_mod._save_lock

        @contextlib.contextmanager
        def rival_wins_first(directory):
            # The rival commits after our commit fence went up but before we take the writer lock.
            if not getattr(rival_wins_first, "fired", False):
                rival_wins_first.fired = True
                rival.maintain(withdraw_sources=["a/alpha.md"], persist_dir=self.dir)
            with real_lock(directory):
                yield

        with mock.patch("atlas.snapshot._save_lock", side_effect=rival_wins_first):
            with self.assertRaises(SnapshotConflict):
                atlas.maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        self.assertTrue(atlas._publication.is_fenced)  # disk != live token: outcome not provable
        self.assertIs(atlas.head(), head)
        with self.assertRaises(SnapshotConflict):
            atlas.refresh(self.dir)  # competing rival manifest is rejected while fenced
        self.assertTrue(atlas._publication.is_fenced)
        reconciled = Atlas.load(self.dir, ENC)
        self.assertNotIn("a/alpha.md", reconciled.snapshot.active_source_ids())

    def test_refresh_lifts_fence_when_disk_matches_live_token(self) -> None:
        atlas = Atlas.load(self.dir, ENC)
        pub = atlas._publication
        pub.abort_commit(pub.begin_commit(), disk_unchanged=False)  # unknown outcome: fenced
        self.assertTrue(pub.is_fenced)
        head = atlas.head()
        self.assertFalse(atlas.refresh(self.dir))  # disk == live head's exact token
        self.assertFalse(pub.is_fenced)
        self.assertIs(atlas.head(), head)
        self.assertIn("c/gamma.md", self._sources_in(atlas.orient("gamma walrus manifest", k=3)))

    # 2. post-os.replace interrupt safety -------------------------------------------------
    def test_failure_after_replace_keeps_the_live_arrays_dir(self) -> None:
        atlas = Atlas.load(self.dir, ENC)
        real = snap_mod._replace_with_retry

        def replace_then_crash(src, dst, **kw):
            real(src, dst, **kw)
            raise RuntimeError("interrupt right after os.replace")

        with mock.patch("atlas.snapshot._replace_with_retry", side_effect=replace_then_crash):
            with self.assertRaises(RuntimeError):
                atlas.maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        meta = _manifest(self.dir)
        self.assertTrue((self.dir / meta["arrays_dir"]).is_dir())
        self.assertNotIn("c/gamma.md", AtlasSnapshot.load(self.dir).active_source_ids())
        self.assertTrue(atlas._publication.is_fenced)  # disk changed under a stale head
        self.assertTrue(atlas.refresh(self.dir))
        self.assertFalse(atlas._publication.is_fenced)

    def test_superseded_line_hashes_survive_the_grace_window(self) -> None:
        first = _manifest(self.dir)["arrays_dir"]
        pinned = AtlasSnapshot.load(self.dir)  # read-only pin on the first generation (lazy)
        self.assertFalse(pinned._line_hashes_loaded())
        expected = AtlasSnapshot.load(self.dir)._active_line_hashes
        Atlas.load(self.dir, ENC).maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        self.assertNotEqual(_manifest(self.dir)["arrays_dir"], first)
        self.assertTrue(all((self.dir / first / n).is_file() for n in _REDACTED_SIDECAR))  # sidecar not unlinked
        self.assertIn(first, _manifest(self.dir)["retained_arrays"])
        self.assertEqual(pinned._active_line_hashes, expected)  # the pinned reader still materializes
        with mock.patch.object(snap_mod, "_ARRAYS_GRACE_S", 0.0):
            Atlas.load(self.dir, ENC).maintain(withdraw_sources=["a/alpha.md"], persist_dir=self.dir)
        self.assertFalse((self.dir / first).exists())  # expired set pruned whole, sidecar included
        self.assertEqual(len(list(self.dir.glob("arrays_*"))), 2)  # live + immediate predecessor

    def test_deferred_generation_collection_preserves_manifest_pin_and_binding(self) -> None:
        from atlas.mcp_orient import snapshot_content_digest
        from atlas.world_state import snapshot_input_digest

        first = _manifest(self.dir)["arrays_dir"]
        Atlas.load(self.dir, ENC).maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        meta = _manifest(self.dir)
        current = meta["arrays_dir"]
        self.assertNotEqual(first, current)
        self.assertIn(first, meta["retained_arrays"])
        ticket_names = [
            name for name in meta.get("retained_trash", {})
            if snap_mod._trash_source_arrays_name(name) == first
        ]
        self.assertEqual(len(ticket_names), 1)  # ordinary publication preauthorized exact cleanup

        old_stamp = 1_700_000_000.0
        meta["retained_arrays"][first] = old_stamp
        meta["superseded_dir"] = first
        manifest = self.dir / "manifest.json"
        manifest.write_bytes(json.dumps(meta, separators=(",", ":")).encode("utf-8"))
        os.utime(self.dir / first, (old_stamp, old_stamp))
        os.utime(manifest, (old_stamp, old_stamp))
        exact_manifest = manifest.read_bytes()
        before_manifest_token = _disk_manifest_token(self.dir)

        live = Atlas.load(self.dir, ENC)
        before_head = live.head()
        before_manifest_sha = live.snapshot._loaded_manifest_sha256
        before_content = snapshot_content_digest(live.snapshot)
        before_input = snapshot_input_digest(live.snapshot)
        before_ids = tuple(sorted(int(uid) for uid in live.snapshot.active_ids))
        current_tree = hashlib.sha256()
        for path in sorted((self.dir / current).rglob("*")):
            if path.is_file():
                current_tree.update(path.relative_to(self.dir / current).as_posix().encode("utf-8"))
                current_tree.update(path.read_bytes())
        current_tree_sha = current_tree.hexdigest()

        with mock.patch.object(snap_mod.time, "time", return_value=old_stamp + 119.9):
            early = live.snapshot.collect_expired_generations(self.dir)
        self.assertEqual(early["expired_generations"], 0)
        self.assertTrue((self.dir / first).is_dir())
        self.assertEqual(manifest.read_bytes(), exact_manifest)

        with mock.patch.object(snap_mod.time, "time", return_value=old_stamp + 120.1):
            collected = live.snapshot.collect_expired_generations(self.dir)
        self.assertEqual(collected["expired_generations"], 1)
        self.assertEqual(collected["moved_generations"], 1)
        self.assertEqual(collected["removed_generations"], 1)
        self.assertFalse((self.dir / first).exists())
        self.assertTrue((self.dir / current).is_dir())
        self.assertEqual(manifest.read_bytes(), exact_manifest)  # same exact serving/CAS pin
        self.assertEqual(_disk_manifest_token(self.dir), before_manifest_token)
        self.assertFalse(live.refresh(self.dir))
        self.assertIs(live.head(), before_head)
        self.assertEqual(live.snapshot._loaded_manifest_sha256, before_manifest_sha)
        self.assertEqual(snapshot_content_digest(live.snapshot), before_content)
        self.assertEqual(snapshot_input_digest(live.snapshot), before_input)
        self.assertEqual(tuple(sorted(int(uid) for uid in live.snapshot.active_ids)), before_ids)
        self.assertNotIn("c/gamma.md", AtlasSnapshot.load(self.dir).active_source_ids())
        after_tree = hashlib.sha256()
        for path in sorted((self.dir / current).rglob("*")):
            if path.is_file():
                after_tree.update(path.relative_to(self.dir / current).as_posix().encode("utf-8"))
                after_tree.update(path.read_bytes())
        self.assertEqual(after_tree.hexdigest(), current_tree_sha)

        replacement = self.dir / first
        replacement.mkdir()
        (replacement / "unrelated.txt").write_text("replacement must survive", encoding="utf-8")
        os.utime(replacement, (old_stamp, old_stamp))
        with mock.patch.object(snap_mod.time, "time", return_value=old_stamp + 121.0):
            replaced = live.snapshot.collect_expired_generations(self.dir)
        self.assertEqual(replaced["source_identity_mismatches"], 1)
        self.assertEqual((replacement / "unrelated.txt").read_text(encoding="utf-8"),
                         "replacement must survive")

    def test_deferred_generation_collection_retries_owned_trash_after_delete_failure(self) -> None:
        first = _manifest(self.dir)["arrays_dir"]
        Atlas.load(self.dir, ENC).maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        meta = _manifest(self.dir)
        old_stamp = 1_700_000_000.0
        meta["retained_arrays"][first] = old_stamp
        meta["superseded_dir"] = first
        manifest = self.dir / "manifest.json"
        manifest.write_bytes(json.dumps(meta, separators=(",", ":")).encode("utf-8"))
        os.utime(self.dir / first, (old_stamp, old_stamp))
        os.utime(manifest, (old_stamp, old_stamp))
        exact_manifest = manifest.read_bytes()
        live = Atlas.load(self.dir, ENC)

        with mock.patch.object(snap_mod.time, "time", return_value=old_stamp + 121.0), \
                mock.patch.object(snap_mod, "_remove_owned_trash", return_value=False):
            failed = live.snapshot.collect_expired_generations(self.dir)
        self.assertEqual(failed["moved_generations"], 1)
        self.assertEqual(failed["removed_generations"], 0)
        self.assertFalse((self.dir / first).exists())
        retry_names = [
            name for name in _manifest(self.dir).get("retained_trash", {})
            if snap_mod._trash_source_arrays_name(name) == first and (self.dir / name).is_dir()
        ]
        self.assertEqual(len(retry_names), 1)
        self.assertEqual(manifest.read_bytes(), exact_manifest)

        with mock.patch.object(snap_mod.time, "time", return_value=old_stamp + 122.0):
            retried = live.snapshot.collect_expired_generations(self.dir)
        self.assertEqual(retried["removed_retry_trash"], 1)
        self.assertFalse((self.dir / retry_names[0]).exists())
        self.assertEqual(manifest.read_bytes(), exact_manifest)

    def test_deferred_generation_retry_rejects_replaced_child(self) -> None:
        first = _manifest(self.dir)["arrays_dir"]
        Atlas.load(self.dir, ENC).maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        meta = _manifest(self.dir)
        generation_token = meta["generation_owner_tokens"][first]
        old_stamp = 1_700_000_000.0
        meta["retained_arrays"][first] = old_stamp
        meta["superseded_dir"] = first
        manifest = self.dir / "manifest.json"
        manifest.write_bytes(json.dumps(meta, separators=(",", ":")).encode("utf-8"))
        os.utime(self.dir / first, (old_stamp, old_stamp))
        os.utime(manifest, (old_stamp, old_stamp))
        live = Atlas.load(self.dir, ENC)

        with mock.patch.object(snap_mod.time, "time", return_value=old_stamp + 121.0), \
                mock.patch.object(snap_mod, "_remove_owned_trash", return_value=False):
            moved = live.snapshot.collect_expired_generations(self.dir)
        self.assertEqual(moved["moved_generations"], 1)
        trash_name = next(
            name for name in _manifest(self.dir)["retained_trash"]
            if snap_mod._trash_source_arrays_name(name) == first
        )
        trash = self.dir / trash_name
        child = trash / first
        self.assertEqual(snap_mod._arrays_owner_token(child), generation_token)
        self.assertEqual(_manifest(self.dir)["generation_owner_tokens"][first], generation_token)

        shutil.rmtree(child)
        child.mkdir()
        (child / "unrelated.txt").write_text("must survive retries", encoding="utf-8")
        with mock.patch.object(snap_mod.time, "time", return_value=old_stamp + 122.0):
            retried = live.snapshot.collect_expired_generations(self.dir)
        self.assertEqual(retried["removed_retry_trash"], 0)
        self.assertGreaterEqual(retried["failed_moves_or_deletes"], 1)
        self.assertEqual((child / "unrelated.txt").read_text(encoding="utf-8"), "must survive retries")

        live.snapshot.save(self.dir)  # ordinary save retries the ticket under the same identity gate
        self.assertEqual((child / "unrelated.txt").read_text(encoding="utf-8"), "must survive retries")
        self.assertEqual(_manifest(self.dir)["generation_owner_tokens"][first], generation_token)

    def test_deferred_generation_collection_fails_closed_without_ticket(self) -> None:
        first = _manifest(self.dir)["arrays_dir"]
        Atlas.load(self.dir, ENC).maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        meta = _manifest(self.dir)
        old_stamp = 1_700_000_000.0
        meta["retained_arrays"][first] = old_stamp
        meta["superseded_dir"] = first
        meta.pop("retained_trash", None)
        manifest = self.dir / "manifest.json"
        manifest.write_bytes(json.dumps(meta, separators=(",", ":")).encode("utf-8"))
        os.utime(self.dir / first, (old_stamp, old_stamp))
        os.utime(manifest, (old_stamp, old_stamp))
        exact_manifest = manifest.read_bytes()
        live = Atlas.load(self.dir, ENC)

        with mock.patch.object(snap_mod.time, "time", return_value=old_stamp + 121.0):
            result = live.snapshot.collect_expired_generations(self.dir)
        self.assertEqual(result["expired_generations"], 1)
        self.assertEqual(result["expired_without_ticket"], 1)
        self.assertTrue((self.dir / first).is_dir())
        self.assertEqual(manifest.read_bytes(), exact_manifest)

    def test_deferred_generation_collection_rejects_stale_manifest_token(self) -> None:
        first = _manifest(self.dir)["arrays_dir"]
        stale = AtlasSnapshot.load(self.dir)
        Atlas.load(self.dir, ENC).maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        self.assertTrue((self.dir / first).is_dir())
        with self.assertRaises(SnapshotConflict):
            stale.collect_expired_generations(self.dir)
        self.assertTrue((self.dir / first).is_dir())

    # 3. lineage ------------------------------------------------------------------------
    def test_lineage_minted_on_build_and_preserved(self) -> None:
        snap = AtlasSnapshot.load(self.dir)
        lineage = snap.lineage_id
        self.assertEqual(len(lineage), 32)
        self.assertEqual(_manifest(self.dir)["lineage_id"], lineage)
        atlas = Atlas.load(self.dir, ENC)
        atlas.maintain(withdraw_sources=["c/gamma.md"], rotate_epoch=True, persist_dir=self.dir)
        self.assertEqual(AtlasSnapshot.load(self.dir).lineage_id, lineage)
        self.assertEqual(atlas.snapshot.freeze().lineage_id, lineage)
        self.assertNotEqual(AtlasSnapshot.build_from_sources(_sources(), ENC).lineage_id, lineage)
        meta = _manifest(self.dir)
        meta.pop("lineage_id")
        (self.dir / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
        self.assertEqual(AtlasSnapshot.load(self.dir).lineage_id, "")  # legacy manifest

    def test_in_place_rebuild_after_maintain_is_adopted_by_warm_daemon(self) -> None:
        srv = OrientServer(Atlas.load(self.dir, ENC), lean_mcp=True, evidence_set=True, hybrid_bm25=True)
        for sid in ("c/gamma.md", "a/alpha.md"):
            Atlas.load(self.dir, ENC).maintain(withdraw_sources=[sid], persist_dir=self.dir)
        out = _bl(srv.call_orient({"query": "beta zephyr routing", "k": 4}))
        self.assertEqual(out["snapshot"]["data_version"], 3)
        AtlasSnapshot.build_from_sources(_sources(), ENC).save(self.dir)  # fresh rebuild: e1.v1
        out = _bl(srv.call_orient({"query": "gamma walrus manifest", "k": 4}))
        self.assertEqual((out["snapshot"]["epoch_id"], out["snapshot"]["data_version"]), (1, 1))
        self.assertFalse(out["snapshot"]["partial"])
        self.assertIn("c/gamma.md", {p["source_id"] for p in out["pointers"]})
        # A plain refresh() (no lineage reset) still refuses a cross-lineage regression.
        reader = Atlas.load(self.dir, ENC)
        reader.maintain(rotate_epoch=True)
        other = Path(self.tmp.name) / "other"
        AtlasSnapshot.build_from_sources(_sources(), ENC).save(other)
        with self.assertRaisesRegex(ValueError, "older"):
            reader.refresh(other)

    def test_main_build_revokes_inside_writer_lock(self) -> None:
        from atlas import __main__ as main_mod

        corpus = Path(self.tmp.name) / "corpus"
        corpus.mkdir()
        (corpus / "notes.md").write_bytes(b"walrus ledger notes\n")
        out = Path(self.tmp.name) / "built"
        seen: list = []

        def spy(atlas_dir, new_snapshot, kv_dir):
            try:  # the Tier-0 writer lock must already be held by save()
                with snap_mod._save_lock(atlas_dir, timeout_s=0.05):
                    held = False
            except TimeoutError:
                held = True
            seen.append((len(list(Path(atlas_dir).glob("arrays_*"))), _disk_manifest_token(atlas_dir), held))
            return None

        with mock.patch.object(main_mod, "_revoke_replaced", side_effect=spy):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(atlas_main(["build", str(corpus), "--out", str(out), "--encoder", "hash",
                                             "--dim", "64"]), 0)
                before = _disk_manifest_token(out)
                self.assertEqual(atlas_main(["build", str(corpus), "--out", str(out), "--encoder", "hash",
                                             "--dim", "64"]), 0)
        # Second build: called after the new column set was staged, before the manifest swap.
        self.assertEqual(seen[1], (2, before, True))
        self.assertTrue(all(held for *_, held in seen))
        self.assertNotEqual(_disk_manifest_token(out), before)

    # 4. raw-byte token, exact compare, tools/list fail-closed ---------------------------
    def test_manifest_only_edit_triggers_refresh(self) -> None:
        srv = OrientServer(Atlas.load(self.dir, ENC), lean_mcp=True, evidence_set=True, hybrid_bm25=True)
        meta = _manifest(self.dir)
        meta["note"] = "metadata-only edit"  # same arrays_dir, same versions
        (self.dir / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
        token = _disk_manifest_token(self.dir)
        real = srv.atlas.refresh
        with mock.patch.object(srv.atlas, "refresh", side_effect=real) as spy:
            srv.call_orient({"query": "beta zephyr routing", "k": 3})
        spy.assert_called_once()
        self.assertEqual(srv._adopted_disk_token, token)
        self.assertEqual(srv._memory_disk_token(), token)
        with mock.patch("atlas.snapshot.json.loads", side_effect=AssertionError("parsed")):
            self.assertEqual(_disk_manifest_token(self.dir), token)  # raw-byte hash, no JSON parse

    def test_same_generation_is_exact_token_compare(self) -> None:
        from atlas.engine import _same_generation

        token = _disk_manifest_token(self.dir)
        self.assertTrue(token.startswith("sha256:"))
        self.assertEqual(token, "sha256:" + hashlib.sha256((self.dir / "manifest.json").read_bytes()).hexdigest())
        self.assertTrue(_same_generation(token, token))
        self.assertFalse(_same_generation(token, token[:-1] + ("0" if token[-1] != "0" else "1")))
        self.assertFalse(_same_generation(None, token))
        self.assertFalse(_same_generation(token, None))
        self.assertFalse(_same_generation("", ""))
        atlas = Atlas.load(self.dir, ENC)
        meta = _manifest(self.dir)
        meta["note"] = "same arrays_dir, same versions"
        (self.dir / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
        self.assertTrue(atlas.refresh(self.dir))  # metadata-only edit is a new generation
        self.assertFalse(atlas.refresh(self.dir))  # and is then the live one

    def test_tools_list_fails_closed_on_refresh_error(self) -> None:
        srv = OrientServer(Atlas.load(self.dir, ENC), lean_mcp=True, evidence_set=True, hybrid_bm25=True)
        Atlas.load(self.dir, ENC).maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        with mock.patch.object(srv.atlas, "refresh", side_effect=OSError("boom")):
            reply = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        self.assertIn("error", reply)
        self.assertNotIn("result", reply)
        token_before = srv._adopted_disk_token
        self.assertNotEqual(token_before, _disk_manifest_token(self.dir))  # nothing adopted unloaded
        listing = srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertIn("(2 files", listing["result"]["tools"][0]["description"])
        self.assertFalse(hasattr(srv, "folders"))

    # 5. lazy line fingerprints -----------------------------------------------------------
    def test_read_only_load_never_decodes_line_hashes(self) -> None:
        built = AtlasSnapshot.load(self.dir)._active_line_hashes  # reference (materialized)
        real_load = np.load
        loaded: list[str] = []

        def spy(path, *a, **kw):
            loaded.append(Path(path).name)
            return real_load(path, *a, **kw)

        with mock.patch("atlas.snapshot.np.load", side_effect=spy):
            snap = AtlasSnapshot.load(self.dir)
            Atlas(snap, ENC).orient("beta zephyr routing", k=3, evidence_set=True, hybrid_bm25=True)
        self.assertFalse(set(_REDACTED_SIDECAR + _LEGACY_SIDECAR) & set(loaded))  # no sidecar file is read
        self.assertFalse(snap._line_hashes_loaded())
        self.assertEqual(snap._active_line_hashes, built)  # materialized on demand
        self.assertTrue(snap._line_hashes_loaded())
        atlas = Atlas.load(self.dir, ENC)
        atlas.maintain(add_or_edit_sources=[(
            "b/beta.md", b"beta zephyr routing\nsecond beta EDITED\nthird beta line\nfourth beta line\n")])
        self.assertEqual(atlas.snapshot.source_census["b/beta.md"]["changed_line_intervals"], ((2, 2),))

    # 7. canonical scanner ----------------------------------------------------------------
    def test_scanner_root_guard_symlinks_and_ignored_dirs(self) -> None:
        with self.assertRaises(FileNotFoundError):
            scan_directory_sources(str(Path(self.tmp.name) / "missing"))
        afile = Path(self.tmp.name) / "file.md"
        afile.write_bytes(b"x\n")
        with self.assertRaises(NotADirectoryError):
            scan_directory_sources(str(afile))
        root = Path(self.tmp.name) / "corpus"
        for d in (".atlas", ".blackboard", ".benchmarks", ".git", "src"):
            (root / d).mkdir(parents=True)
            (root / d / "f.md").write_bytes(b"hidden walrus\n")
        (root / "bin.dat").write_bytes(b"ab\x00cd")
        scan = scan_directory_sources(str(root), exclude_paths=[str(root / "src")])
        self.assertEqual((scan.sources, scan.excluded), ([], ["bin.dat"]))
        # Host-independent symlink check: entries reported as links are never read or descended.
        (root / "linkdir").mkdir()
        (root / "linkdir" / "x.md").write_bytes(b"via link dir\n")
        (root / "linkfile.md").write_bytes(b"via link file\n")
        self.assertEqual(len(scan_directory_sources(str(root)).sources), 3)  # src/f.md + both "links"
        real_islink = os.path.islink
        with mock.patch("os.path.islink", side_effect=lambda p: "link" in Path(p).name or real_islink(p)):
            scan = scan_directory_sources(str(root))
        self.assertEqual([sid for sid, _ in scan.sources], ["src/f.md"])
        (root / "linkdir" / "x.md").unlink()
        (root / "linkdir").rmdir()
        (root / "linkfile.md").unlink()
        try:
            os.symlink(afile, root / "link.md")
            os.symlink(root / ".git", root / "linkdir", target_is_directory=True)
        except (OSError, NotImplementedError):
            return  # symlinks need extra privileges on this host
        scan = scan_directory_sources(str(root))
        self.assertEqual([sid for sid, _ in scan.sources], ["src/f.md"])

    def test_protected_evaluator_dirs_never_scanned_or_explicitly_admitted(self) -> None:
        root = Path(self.tmp.name) / "corpus"  # synthetic temp dirs only
        for rel in ("keep.md", "sealed_gold/q.md", "Gold_Standard/a.md", "sub/SEALED_GOLD/b.md"):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(b"walrus line\n")
        for ignore in ((), ("node_modules",)):  # unconditional: a caller's ignore_dirs cannot re-admit them
            scan = scan_directory_sources(str(root), ignore_dirs=ignore)
            self.assertEqual(([sid for sid, _ in scan.sources], scan.errors), (["keep.md"], []))
        for inner in (root / "sealed_gold", root / "Gold_Standard", root / "sub" / "SEALED_GOLD"):
            with self.assertRaisesRegex(ValueError, "protected evaluator directory"):
                scan_directory_sources(str(inner))
        for unc in ("\\\\host\\sealed_gold\\q.md", "\\\\?\\UNC\\host\\gold_standard\\q.md"):  # share = anchor
            with self.subTest(unc=unc), self.assertRaisesRegex(ValueError, "protected evaluator directory"):
                reject_protected_eval_path(unc)
        before = _disk_manifest_token(self.dir)
        for argv in (["--sync", str(root / "sealed_gold")], ["--add", str(root / "Gold_Standard")],
                     ["--add", str(root / "sealed_gold" / "q.md")], ["--add", str(root / "sub" / "SEALED_GOLD" / "b.md")]):
            with self.subTest(argv=argv), contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaisesRegex(SystemExit, "protected evaluator directory"):
                atlas_main(["maintain", str(self.dir), *argv])
        self.assertEqual(_disk_manifest_token(self.dir), before)

    def test_every_directory_entrypoint_uses_the_canonical_scanner(self) -> None:
        root = Path(self.tmp.name) / "corpus"
        for rel, body in (("src/keep.md", b"walrus keep line\n"), (".atlas/manifest.json", b"atlas metadata"),
                          (".git/hidden.md", b"walrus hidden\n"),
                          (".blackboard/b.md", b"walrus board\n"), ("bin.dat", b"walrus\x00bin"),
                          ("pkg/py.typed", b"")):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(body)
        built = Atlas.build_directory(root, ENC).snapshot
        self.assertEqual(sorted(built.active_source_ids()), ["pkg/py.typed", "src/keep.md"])
        fresh = Atlas.from_directory(root, encoder=ENC).snapshot
        self.assertNotIn("bin.dat", fresh.active_source_ids())
        self.assertNotIn(".git/hidden.md", fresh.active_source_ids())
        self.assertIn("src/keep.md", fresh.active_source_ids())
        sources, empty, excluded, errors = cli_mod._scan_corpus(root, ())
        self.assertEqual(([sid for sid, _ in sources], empty, excluded, errors),
                         (["src/keep.md"], ["pkg/py.typed"], {"bin.dat"}, []))
        with self.assertRaises(ValueError):
            Atlas.from_directory(Path(self.tmp.name) / "typo", encoder=ENC)

    def test_missing_sync_root_never_retires_the_census(self) -> None:
        before = _disk_manifest_token(self.dir)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            atlas_main(["maintain", str(self.dir), "--sync", str(Path(self.tmp.name) / "typo")])
        self.assertEqual(_disk_manifest_token(self.dir), before)
        self.assertEqual(len(AtlasSnapshot.load(self.dir).active_source_ids()), 4)

    # 8. duplicate / conflicting ids ------------------------------------------------------
    def test_duplicate_ids_rejected_in_build_maintain_and_cli(self) -> None:
        with self.assertRaises(ValueError):
            AtlasSnapshot.build_from_sources(_sources() + [("a/alpha.md", b"other\n")], ENC)
        with self.assertRaises(ValueError):
            AtlasSnapshot.build_from_sources(_sources(), ENC, empty_sources=["e", "e"])
        atlas = _build()
        head = atlas.head()
        with self.assertRaises(ValueError):
            atlas.maintain(withdraw_sources=["a/alpha.md", "a/alpha.md"])
        self.assertIs(atlas.head(), head)
        self.assertEqual(unique_sources([("x", b"1"), ("x", b"1"), ("y", b"2")]), [("x", b"1"), ("y", b"2")])
        with self.assertRaises(ValueError):
            unique_sources([("x", b"1"), ("x", b"2")])
        d1, d2 = Path(self.tmp.name) / "d1", Path(self.tmp.name) / "d2"
        for d, body in ((d1, b"first\n"), (d2, b"second\n")):
            d.mkdir()
            (d / "same.md").write_bytes(body)
        before = _disk_manifest_token(self.dir)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            atlas_main(["maintain", str(self.dir), "--add", str(d1), "--add", str(d2)])
        self.assertEqual(_disk_manifest_token(self.dir), before)

    # 9. pointer projection ---------------------------------------------------------------
    def test_true_lane_attribution(self) -> None:
        atlas = _build()
        with self.assertRaises(ValueError):  # Commit 2.1: dense tail_lift without BM25F fails closed
            atlas.orient("beta zephyr routing", k=3, evidence_set=True, fusion_mode="tail_lift")
        lex = atlas.orient("beta zephyr routing", k=3, evidence_set=True, lexical_only=True)
        self.assertTrue(lex.pointers)
        self.assertEqual(set(lex.pointer_lanes), {"lex"})
        hyb = atlas.orient("beta zephyr routing", k=3, evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift")
        i = [p.source_id for p in hyb.pointers].index("b/beta.md")
        self.assertEqual(hyb.pointer_lanes[i], "hybrid")

        from atlas.tests import test_latent_2hop_custody as L

        res = L._atlas().orient(L.QUERY, k=4, n_seeds=4, empty_seed_floor=0.0, evidence_set=True,
                                sig_2hop=True, hop1_seeds=2, hop2_quota=2)
        hop2 = [lane for role, lane in zip(res.pointer_roles, res.pointer_lanes) if role == "hop2"]
        self.assertTrue(hop2)
        self.assertEqual(set(hop2), {"hop2"})

    def test_q_overlap_counts_subquery_terms(self) -> None:
        atlas = _build()
        res = atlas.orient("quixotic nonmatching", k=3, subqueries=["beta zephyr routing"])
        i = [p.source_id for p in res.pointers].index("b/beta.md")
        self.assertGreaterEqual(res.pointer_q_overlap[i], 3)

    def test_fresh_build_omits_obs_and_pointers_only_is_untouched(self) -> None:
        kw = dict(evidence_set=True, hybrid_bm25=True, lean_mcp=True)
        items = _bl(OrientServer(_build(), **kw).call_orient({"query": "beta zephyr routing", "k": 3}))[
            "pointers"]
        self.assertTrue(items)
        self.assertFalse(any("obs" in it or "edited_lines" in it for it in items))  # no obs:[1,1]

        def only(atlas: Atlas) -> dict:
            return _bl(OrientServer(atlas, output_style="pointers_only", **kw).call_orient(
                {"query": "beta zephyr routing", "k": 3}))

        with_empty, without = only(_build()), only(_build(empty=()))
        self.assertEqual(set(with_empty["snapshot"]), set(without["snapshot"]))
        self.assertNotIn("n_observed_sources", with_empty["snapshot"])
        self.assertEqual([set(p) for p in with_empty["pointers"]], [set(p) for p in without["pointers"]])

    def test_edited_unknown_delta_and_hot_band_overlap(self) -> None:
        body = b"".join(b"kumquat delta line %d\n" % i for i in range(40))
        snap = AtlasSnapshot.build_from_sources([*_sources(), ("d/delta.md", body)], ENC)
        atlas = Atlas(snap, ENC)
        rows = body.split(b"\n")
        edited = b"\n".join(r + b" EDIT" if i % 2 == 0 and r else r for i, r in enumerate(rows))
        atlas.maintain(add_or_edit_sources=[("d/delta.md", edited)])  # 20 intervals > 16: unknown
        self.assertEqual(atlas.snapshot.source_census["d/delta.md"]["delta_status"], "unknown")
        srv = OrientServer(atlas, lean_mcp=True, evidence_set=True, hybrid_bm25=True)
        items = _bl(srv.call_orient({"query": "kumquat delta line EDIT", "k": 4}))["pointers"]
        item = next(it for it in items if it["source_id"] == "d/delta.md")
        self.assertEqual(item["obs"], [1, atlas.snapshot.data_version])
        self.assertEqual(item["delta_status"], "unknown")
        self.assertNotIn("edited_lines", item)
        # Exact deltas are clipped to the primary span plus the pointer's hot bands.
        from atlas.engine import _clip_intervals

        self.assertEqual(_clip_intervals([(1, 3), (50, 60), (90, 95)], [(2, 10), (55, 58), (59, 70)]),
                         ((2, 3), (55, 60)))

    def test_non_primary_hot_band_capped_at_120_lines(self) -> None:
        merged = _merge_hot_intervals([(1, 10, 1.0, True), (200, 400, 0.9, False)])
        self.assertEqual([(int(m[0]), int(m[1])) for m in merged], [(1, 10), (200, 319)])
        primary = _merge_hot_intervals([(1, 300, 1.0, True)])
        self.assertEqual([(int(m[0]), int(m[1])) for m in primary], [(1, 300)])  # primary stays whole


class Rev2MicroFixTests(unittest.TestCase):
    """Regression tests for the seven Rev-2 execution-diff micro-fixes."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dir = self.root / "idx"
        _build().save(self.dir)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _arrays(self, d: Path | None = None) -> set[str]:
        return {p.name for p in (d or self.dir).glob("arrays_*")}

    def _corpus(self) -> Path:
        corpus = self.root / "corpus"
        for sid, body in _sources():
            (corpus / sid).parent.mkdir(parents=True, exist_ok=True)
            (corpus / sid).write_bytes(body)
        (corpus / "pkg").mkdir()
        (corpus / "pkg" / "py.typed").write_bytes(b"")
        return corpus

    # Fix 1: the fence lifts only when disk == the live head's token ------------------------
    def test_fix1_rival_publication_keeps_fence_up(self) -> None:
        atlas = Atlas.load(self.dir, ENC)
        Atlas.load(self.dir, ENC).maintain(withdraw_sources=["a/alpha.md"], persist_dir=self.dir)
        with self.assertRaises(SnapshotConflict):
            atlas.maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        self.assertTrue(atlas._publication.is_fenced)
        with self.assertRaises(SnapshotConflict):
            atlas.refresh(self.dir)
        self.assertTrue(atlas._publication.is_fenced)
        self.assertNotIn("a/alpha.md", Atlas.load(self.dir, ENC).snapshot.active_source_ids())

    def test_fix1_pre_swap_failure_on_live_token_lifts_fence(self) -> None:
        atlas = Atlas.load(self.dir, ENC)
        with mock.patch("atlas.snapshot._replace_with_retry", side_effect=RuntimeError("pre-swap")):
            with self.assertRaises(RuntimeError):
                atlas.maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        self.assertFalse(atlas._publication.is_fenced)

    def test_fix1_no_live_token_keeps_fence_up(self) -> None:
        atlas = _build()  # never loaded from / saved to `fresh`: no live token there
        fresh = self.root / "fresh"
        with mock.patch("atlas.snapshot._replace_with_retry", side_effect=RuntimeError("pre-swap")):
            with self.assertRaises(RuntimeError):
                atlas.maintain(withdraw_sources=["c/gamma.md"], persist_dir=fresh)
        self.assertTrue(atlas._publication.is_fenced)

    # Fix 2: staged arrays are deleted only on positive proof they are unpublished ---------
    def test_fix2_unreadable_manifest_preserves_staged_arrays(self) -> None:
        snap = AtlasSnapshot.load(self.dir)
        before = self._arrays()
        for unreadable in (mock.Mock(return_value=(None, {}, False)),  # sharing violation / parse error
                           mock.Mock(side_effect=ValueError("garbled"))):
            with mock.patch("atlas.snapshot._replace_with_retry", side_effect=RuntimeError("crash")), \
                    mock.patch("atlas.snapshot._read_published_arrays", unreadable):
                with self.assertRaises(RuntimeError):
                    snap.save(self.dir)
        self.assertEqual(len(self._arrays() - before), 2)  # both staged sets preserved

    def test_fix2_provably_unpublished_staged_arrays_are_removed(self) -> None:
        snap = AtlasSnapshot.load(self.dir)
        before = self._arrays()
        with mock.patch("atlas.snapshot._replace_with_retry", side_effect=RuntimeError("crash")):
            with self.assertRaises(RuntimeError):
                snap.save(self.dir)  # manifest parses and points elsewhere
            fresh = self.root / "fresh"
            with self.assertRaises(RuntimeError):
                _build().snapshot.save(fresh)  # manifest absent
        self.assertEqual(self._arrays(), before)
        self.assertEqual(self._arrays(fresh), set())

    def test_fix2_rollback_preserves_same_name_replacement(self) -> None:
        snap = AtlasSnapshot.load(self.dir)
        moved = self.root / "moved-owned-stage"
        replacement_file = "unrelated replacement"
        replacement_path: list[Path] = []

        def replace_stage_then_fail(_token: str) -> None:
            (tmp_manifest,) = self.dir.glob("manifest.*.tmp")
            staged_name = json.loads(tmp_manifest.read_text(encoding="utf-8"))["arrays_dir"]
            staged = self.dir / staged_name
            staged.rename(moved)
            staged.mkdir()
            replacement_path.append(staged)
            (staged / "keep.txt").write_text(replacement_file, encoding="utf-8")
            raise RuntimeError("interrupt after staging replacement")

        with mock.patch("atlas.snapshot._ARRAYS_GRACE_S", 0.0), self.assertRaises(RuntimeError):
            snap.save(self.dir, before_replace=replace_stage_then_fail)
        (replacement,) = replacement_path
        self.assertEqual((replacement / "keep.txt").read_text(encoding="utf-8"), replacement_file)
        self.assertTrue(moved.is_dir())  # the original staged set was not deleted through the replacement

    # Fix 3: predecessor from the CAS read; grace measured from after the swap -------------
    def test_fix3_predecessor_retained_from_the_authoritative_read(self) -> None:
        first = _manifest(self.dir)["arrays_dir"]
        # A separate (transient-failing) manifest read must not drop the predecessor.
        with mock.patch("atlas.snapshot._read_published_arrays", return_value=(None, {}, False)):
            Atlas.load(self.dir, ENC).maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        self.assertIn(first, _manifest(self.dir)["retained_arrays"])
        self.assertTrue((self.dir / first).is_dir())

    def test_fix3_grace_window_starts_after_the_swap(self) -> None:
        import time

        first = _manifest(self.dir)["arrays_dir"]
        real = snap_mod._replace_with_retry
        swapped: list[float] = []

        def slow_swap(src, dst, **kw):
            time.sleep(0.05)  # a slow Tier-1 hook / retried replace
            real(src, dst, **kw)
            swapped.append(time.time())

        with mock.patch("atlas.snapshot._replace_with_retry", side_effect=slow_swap):
            Atlas.load(self.dir, ENC).maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
        stamp = _manifest(self.dir)["retained_arrays"][first]
        self.assertLess(stamp, swapped[0])  # the manifest stamp predates the swap...
        self.assertGreaterEqual(snap_mod._superseded_at(self.dir, first, stamp) + 0.01, swapped[0])
        # ...yet a stale manifest stamp alone never expires a set superseded moments ago.
        meta = _manifest(self.dir)
        meta["retained_arrays"][first] = 0.0
        (self.dir / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
        Atlas.load(self.dir, ENC).maintain(withdraw_sources=["a/alpha.md"], persist_dir=self.dir)
        self.assertTrue((self.dir / first).is_dir())
        self.assertIn(first, _manifest(self.dir)["retained_arrays"])

    # Fix 4: scan errors shield every active source at or under the error path ------------
    def _sync_with_errors(self, errors: list[tuple[str, str]], *extra: str) -> list[str]:
        from atlas import __main__ as main_mod
        from atlas.chunk import DirectoryScan

        corpus = self._corpus()
        (corpus / "c" / "gamma.md").unlink()
        (corpus / "b" / "beta.md").unlink()
        real = main_mod.scan_directory_sources

        def scan(root, **kw):
            s = real(root, **kw)
            return DirectoryScan(s.sources, s.empty, s.excluded, list(errors), s.unchanged)

        with mock.patch.object(main_mod, "scan_directory_sources", side_effect=scan):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(atlas_main(["maintain", str(self.dir), "--sync", str(corpus), *extra]), 0)
        return sorted(AtlasSnapshot.load(self.dir).active_source_ids())

    def test_fix4_dir_error_protects_sources_under_it(self) -> None:
        # "c" errored: c/gamma.md is shielded; b/beta.md is genuinely gone.
        self.assertEqual(self._sync_with_errors([("c", "Permission denied")]),
                         ["a/alpha.md", "c/gamma.md", "pkg/py.typed"])

    def test_fix4_prefix_is_path_aware(self) -> None:
        # "c/gam" is not a directory prefix of c/gamma.md: no shield.
        self.assertEqual(self._sync_with_errors([("c/gam", "x")]), ["a/alpha.md", "pkg/py.typed"])

    def test_fix4_root_error_protects_everything_but_explicit_withdraw(self) -> None:
        self.assertEqual(self._sync_with_errors([(".", "walk failed")], "--withdraw", "a/alpha.md"),
                         ["b/beta.md", "c/gamma.md", "pkg/py.typed"])

    def test_fix4_cli_maintain_aborts_on_dir_level_error(self) -> None:
        corpus = self._corpus()
        idx = self.root / "cli_idx"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli_mod.main(["maintain", str(corpus), "--index", str(idx), "--encoder", "hashing"]), 0)
        before = _disk_manifest_token(idx)
        from atlas.chunk import DirectoryScan

        real = cli_mod.scan_directory_sources

        def scan(root, **kw):
            s = real(root, **kw)
            return DirectoryScan([x for x in s.sources if not x[0].startswith("c/")], s.empty, s.excluded,
                                 [("c", "Permission denied")])

        with mock.patch.object(cli_mod, "scan_directory_sources", side_effect=scan):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                cli_mod.main(["maintain", str(corpus), "--index", str(idx), "--encoder", "hashing"])
        self.assertEqual(_disk_manifest_token(idx), before)

    # Fix 5: junctions / out-of-root entries skipped; from_directory records empties --------
    def test_fix5_scanner_skips_junctions(self) -> None:
        root = self.root / "scan"
        (root / "real").mkdir(parents=True)
        (root / "real" / "a.md").write_bytes(b"real\n")
        (root / "juncdir").mkdir()
        (root / "juncdir" / "b.md").write_bytes(b"via junction\n")
        (root / "juncfile.md").write_bytes(b"junction file\n")
        with mock.patch("os.path.isjunction", side_effect=lambda p: "junc" in Path(p).name, create=True):
            scan = scan_directory_sources(str(root))
        self.assertEqual([sid for sid, _ in scan.sources], ["real/a.md"])

    @unittest.skipUnless(os.name == "nt", "Windows junctions")
    def test_fix5_real_junction_outside_root_is_never_read(self) -> None:
        import _winapi

        root, outside = self.root / "scan", self.root / "outside"
        root.mkdir()
        outside.mkdir()
        (outside / "secret.md").write_bytes(b"outside the root\n")
        (root / "keep.md").write_bytes(b"inside\n")
        _winapi.CreateJunction(str(outside), str(root / "link"))
        scan = scan_directory_sources(str(root))
        self.assertEqual([sid for sid, _ in scan.sources], ["keep.md"])

    def test_fix5_scanner_skips_entries_resolving_outside_root(self) -> None:
        root = self.root / "scan"
        root.mkdir()
        (root / "keep.md").write_bytes(b"inside\n")
        (root / "escape.md").write_bytes(b"pretend reparse\n")
        real_resolve = Path.resolve

        def resolve(self_p, *a, **kw):
            return Path(self_p.anchor) / "elsewhere" / "x" if self_p.name == "escape.md" else real_resolve(self_p, *a, **kw)

        with mock.patch.object(Path, "resolve", resolve):
            scan = scan_directory_sources(str(root))
        self.assertEqual([sid for sid, _ in scan.sources], ["keep.md"])

    def test_fix5_from_directory_matches_build_directory_empties(self) -> None:
        root = self.root / "tree"
        (root / "pkg").mkdir(parents=True)
        (root / "pkg" / "py.typed").write_bytes(b"")
        (root / "notes.md").write_bytes(b"walrus ledger notes\n")
        built = Atlas.build_directory(root, encoder=ENC).snapshot
        fresh = Atlas.from_directory(root, encoder=ENC).snapshot
        self.assertEqual(sorted(fresh.active_source_ids()), sorted(built.active_source_ids()))
        self.assertEqual(set(fresh.source_census), set(built.source_census))
        self.assertEqual(fresh.source_census["pkg/py.typed"]["byte_len"], 0)
        md_only = Atlas.from_directory(root, encoder=ENC, extensions=[".md"]).snapshot
        self.assertNotIn("pkg/py.typed", md_only.source_census)
        only_empty = self.root / "only_empty"
        only_empty.mkdir()
        (only_empty / "py.typed").write_bytes(b"")
        self.assertIn("py.typed", Atlas.from_directory(only_empty, encoder=ENC).snapshot.source_census)

    def test_commit1b_build_scan_errors_fail_closed_before_save_or_revoke(self) -> None:
        from atlas import __main__ as main_mod
        import atlas.engine as engine_mod

        corpus = self._corpus()
        out = self.root / "scan-error"
        failed = DirectoryScan([], [], [], [("a/alpha.md", "Permission denied")])
        for extra in ([], ["--deep", "--kv-model", "dummy"]):
            with self.subTest(tier1=bool(extra)), \
                    mock.patch.object(main_mod, "scan_directory_sources", return_value=failed), \
                    mock.patch.object(engine_mod, "scan_directory_sources", return_value=failed), \
                    mock.patch.object(Atlas, "save") as save, \
                    mock.patch.object(main_mod, "_revoke_replaced") as revoke, \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(SystemExit, "build: directory scan failed"):
                    atlas_main(["build", str(corpus), "--out", str(out), "--encoder", "hash", "--dim", "64", *extra])
                save.assert_not_called()
                revoke.assert_not_called()
                self.assertFalse((out / "manifest.json").exists())

    # Fix 6: build refuses a co-located Tier-1 bank (same guard as maintain) ----------------
    def test_fix6_build_refuses_kv_dir_equal_to_out(self) -> None:
        corpus = self._corpus()
        for out, kv in ((self.root / "b1", self.root / "b1"), (self.dir, Path(f"{self.dir}{os.sep}."))):
            before = _disk_manifest_token(out)
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "must differ from the Tier-1 KV bank"):
                    atlas_main(["build", str(corpus), "--out", str(out), "--kv-dir", str(kv),
                                "--encoder", "hash", "--dim", "64"])
            self.assertEqual(_disk_manifest_token(out), before)  # nothing written, no lock wait
        with self.assertRaisesRegex(ValueError, "must differ from the Tier-1 KV bank"):
            Atlas.load(self.dir, ENC, kv_store=mock.Mock(root=self.dir)).maintain(
                withdraw_sources=["c/gamma.md"], persist_dir=self.dir)

    # Fix 7: --add repeats fail closed; pointers_only stale response keeps its contract ----
    def test_fix7_cli_add_rejects_any_repeated_source_id(self) -> None:
        f = self.root / "dup.md"
        f.write_bytes(b"same bytes\n")
        d1, d2 = self.root / "d1", self.root / "d2"
        for d in (d1, d2):
            d.mkdir()
            (d / "same.md").write_bytes(b"identical\n")
        before = _disk_manifest_token(self.dir)
        for argv in (["--add", str(f), "--add", str(f)], ["--add", str(d1), "--add", str(d2)]):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "repeated source_id"):
                atlas_main(["maintain", str(self.dir), *argv])
        self.assertEqual(_disk_manifest_token(self.dir), before)

    def test_fix7_pointers_only_stale_response_keeps_exact_snapshot_keys(self) -> None:
        kw = dict(evidence_set=True, hybrid_bm25=True, lean_mcp=True)
        srv = OrientServer(Atlas.load(self.dir, ENC), output_style="pointers_only", **kw)
        normal = _bl(srv.call_orient({"query": "beta zephyr routing", "k": 3}))
        stale = _bl(srv._stale_generation_response())
        # The accepted pin's identity is released only with a successful answer, never with an abort.
        identity = {"snapshot_lineage_id", "loaded_manifest_sha256", "generation_instance_id"}
        self.assertEqual(set(normal["snapshot"]) & identity, {"snapshot_lineage_id", "loaded_manifest_sha256"})
        self.assertEqual(set(stale["snapshot"]) & identity, set())
        self.assertEqual(set(stale["snapshot"]), set(normal["snapshot"]) - identity)
        self.assertNotIn("generation_changed", stale["snapshot"])
        self.assertEqual(stale["pointers"], [])
        self.assertTrue(stale["snapshot"]["partial"])
        for key in ("epoch_id", "data_version", "n_sources", "n_units"):
            self.assertIsNone(stale["snapshot"][key])
        with mock.patch.object(srv.atlas, "head", side_effect=AssertionError("stale response read head")):
            again = _bl(srv._stale_generation_response())
        self.assertEqual(again, stale)
        compact = _bl(OrientServer(Atlas.load(self.dir, ENC), **kw)._stale_generation_response())
        self.assertTrue(compact["snapshot"]["generation_changed"])
        self.assertEqual(set(compact["snapshot"]) & identity, set())
        unpublished = _bl(OrientServer(_build(), output_style="pointers_only", **kw).call_orient(
            {"query": "beta zephyr routing", "k": 3}))
        self.assertEqual(set(unpublished["snapshot"]) & identity, identity)

    def test_commit1b_tools_list_single_pin_and_generic_digest_fallback(self) -> None:
        srv = OrientServer(Atlas.load(self.dir, ENC), lean_mcp=True, evidence_set=True, hybrid_bm25=True)
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        with mock.patch.object(srv.atlas, "head", side_effect=AssertionError("unaccepted head read")), \
                mock.patch.object(srv.atlas._publication, "read", wraps=srv.atlas._publication.read) as read:
            desc = srv.handle(request)["result"]["tools"][0]["description"]
        self.assertEqual(read.call_count, 1)
        self.assertIn("files across", desc)
        self.assertIn("zero live disk reads", desc)

        srv._adopted_disk_token = "sha256:not-the-adopted-manifest"
        with mock.patch.object(srv, "_sync_disk_generation", return_value=True), \
                mock.patch("atlas.engine._ensure_cartography", side_effect=AssertionError("used rejected pin")):
            reply = srv.handle(request)
        fallback = reply["result"]["tools"][0]["description"]
        self.assertIn("pre-built local latent snapshot", fallback)
        for dynamic in ("files across", "spans; epoch", "zero live disk reads"):
            self.assertNotIn(dynamic, fallback)

        # A commit fence yields the same generic description (no pin-derived metadata), not an error.
        fenced_srv = OrientServer(Atlas.load(self.dir, ENC), lean_mcp=True, evidence_set=True, hybrid_bm25=True)
        fenced_srv.atlas._publication.begin_commit()
        with mock.patch("atlas.engine._ensure_cartography", side_effect=AssertionError("used fenced pin")):
            fenced = fenced_srv.handle(request)
        self.assertNotIn("error", fenced)
        self.assertEqual(fenced["result"]["tools"][0]["description"], fallback)

    def test_commit1b_pruning_is_writer_owned_retried_and_never_follows_links(self) -> None:
        atlas = Atlas.load(self.dir, ENC)

        def save_new(sid: str) -> str:
            atlas.maintain(add_or_edit_sources=[(sid, f"{sid} pruning evidence\n".encode())])
            atlas.save(self.dir)
            return _manifest(self.dir)["arrays_dir"]

        # Never recorded by any manifest: preserved even when the name matches the minted pattern.
        unknown = [self.dir / "arrays_e0_v0_deadbeef", self.dir / ".trash_arrays_e0_v0_deadbeef_cafebabe",
                   self.dir / "arrays_user", self.dir / ".trash_arrays_user"]
        for directory in unknown:
            directory.mkdir()
            (directory / "keep.txt").write_text("user data", encoding="utf-8")
        first = _manifest(self.dir)["arrays_dir"]
        first_trash = self.dir / f".trash_{first}_0badf00d"  # shares an owned prefix, never recorded
        first_trash.mkdir()
        with mock.patch.object(snap_mod, "_ARRAYS_GRACE_S", 0.0):
            second = save_new("new/a.md")  # `first` is the protected predecessor
            with mock.patch.object(snap_mod.os, "rename", side_effect=OSError("still mapped")):
                save_new("new/b.md")
            # A failed prune keeps the expired set recorded, so the next save retries it.
            self.assertTrue((self.dir / first).is_dir())
            self.assertIn(first, _manifest(self.dir)["retained_arrays"])
            save_new("new/c.md")
            self.assertFalse((self.dir / first).exists())
            self.assertFalse((self.dir / second).exists())
            save_new("new/d.md")
            self.assertNotIn(first, _manifest(self.dir)["retained_arrays"])  # gone once physically gone
        self.assertTrue(first_trash.is_dir())  # a prefix match alone never grants ownership
        for directory in unknown:
            self.assertTrue((directory / "keep.txt").exists(), directory)

        # (a) A recorded, expired set that is a symlink/junction is never renamed or deleted through.
        linked = self.dir / _manifest(self.dir)["arrays_dir"]
        with mock.patch.object(snap_mod, "_ARRAYS_GRACE_S", 0.0):
            save_new("new/e.md")
            with mock.patch.object(snap_mod, "_is_link_or_junction", side_effect=lambda p: p == linked),                     mock.patch.object(snap_mod.os, "rename") as rename,                     mock.patch.object(snap_mod.shutil, "rmtree") as rmtree:
                save_new("new/f.md")
        self.assertNotIn(linked, [call.args[0] for call in rename.call_args_list])
        rmtree.assert_not_called()
        self.assertTrue(linked.is_dir())

        # (b) A failed trash delete is retried from the manifest's exact recorded name; an unrecorded
        # sibling with the same owned prefix survives, and a recorded trash that became a link is
        # never deleted through.
        expired_set = self.dir / _manifest(self.dir)["arrays_dir"]
        sibling = self.dir / f".trash_{expired_set.name}_0badf00d"
        sibling.mkdir()
        (sibling / "keep.txt").write_text("user data", encoding="utf-8")
        with mock.patch.object(snap_mod, "_ARRAYS_GRACE_S", 0.0):
            save_new("new/g.md")
            with mock.patch.object(snap_mod, "_remove_owned_trash", return_value=False):  # renamed aside, delete fails
                save_new("new/h.md")
            self.assertFalse(expired_set.exists())
            recorded = [n for n in _manifest(self.dir).get("retained_trash", ())
                        if n.startswith(f".trash_{expired_set.name}_")]
            self.assertEqual(len(recorded), 1)
            trash = self.dir / recorded[0]
            self.assertTrue(trash.is_dir())
            reloaded = Atlas.load(self.dir, ENC)  # a manifest carrying `retained_trash` loads normally
            self.assertEqual(reloaded.head().payload.data_version, atlas.head().payload.data_version)
            with mock.patch.object(snap_mod, "_is_link_or_junction", side_effect=lambda p: p == trash):
                save_new("new/i.md")
            self.assertTrue(trash.is_dir())
            self.assertIn(trash.name, _manifest(self.dir)["retained_trash"])  # still recorded: retried later
            save_new("new/j.md")
            self.assertFalse(trash.exists())
            save_new("new/k.md")
            self.assertNotIn(trash.name, _manifest(self.dir).get("retained_trash", ()))
        self.assertTrue((sibling / "keep.txt").exists())

    def test_commit1b_linked_predecessor_never_transfers_ownership_to_its_target(self) -> None:
        atlas = Atlas.load(self.dir, ENC)  # loaded before the swap: the column set is in memory
        first = _manifest(self.dir)["arrays_dir"]
        target = self.dir / "arrays_e9_v9_0000beef"  # minted-looking, but never recorded by any manifest
        os.rename(self.dir / first, target)
        link = self.dir / first
        try:
            if os.name == "nt":
                import _winapi

                _winapi.CreateJunction(str(target), str(link))
            else:
                os.symlink(target, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            os.rename(target, link)
            self.skipTest("cannot create a directory link on this host")
        try:
            with mock.patch.object(snap_mod, "_ARRAYS_GRACE_S", 0.0):
                for sid in ("new/a.md", "new/b.md", "new/c.md"):
                    atlas.maintain(add_or_edit_sources=[(sid, f"{sid} link evidence\n".encode())])
                    atlas.save(self.dir)
                    meta = _manifest(self.dir)
                    self.assertNotIn(target.name, meta.get("retained_arrays", {}))
                    self.assertNotEqual(meta.get("superseded_dir"), target.name)
            self.assertTrue(target.is_dir())
            self.assertTrue(any(target.iterdir()))  # the link's target was never pruned through
            self.assertTrue(os.path.lexists(link))
        finally:
            with contextlib.suppress(OSError):
                os.rmdir(link) if os.name == "nt" else os.unlink(link)

    def test_commit1b_retained_arrays_names_and_timestamps_are_strict(self) -> None:
        from atlas.snapshot import _parse_published_arrays

        meta = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        valid_int = "arrays_e2_v3_00000001"
        valid_float = "arrays_e2_v3_00000002"
        meta["retained_arrays"] = {
            valid_int: 4, valid_float: 4.5,
            "arrays_e2_v3_00000003": True, "arrays_e2_v3_00000004": float("nan"),
            "arrays_e2_v3_00000005": float("inf"), "arrays_e2_v3_00000006": "4",
            "arrays_e2_v3_00000007": None, "arrays_user": 10,
        }
        _prev, retained, _sup, readable = _parse_published_arrays(json.dumps(meta).encode())
        self.assertTrue(readable)
        self.assertEqual(retained, {valid_int: 4.0, valid_float: 4.5})

    # Rev 3 micro-edge regressions: malformed v2 / ./arrays_, interrupted utime grace, resolve OSError + normcase, dup empty --add
    def test_rev3_parse_published_arrays_rejects_malformed_v2_and_resolves_dot_prefix(self) -> None:
        import atlas.snapshot as snapshot_mod
        from atlas.snapshot import _parse_published_arrays
        # V2 manifest missing or non-string arrays_dir must fail closed (readable=False)
        for bad in (b'{"format":"latent-atlas-v2"}', b'{"format":"latent-atlas-v2","arrays_dir":""}',
                    b'{"format":"latent-atlas-v2","arrays_dir":123}'):
            _, _, _, readable = _parse_published_arrays(bad)
            self.assertFalse(readable)
        # Cleanup with "./arrays_..." pointing at adir must treat adir as published and keep it
        a = Atlas.load(self.dir, ENC)
        real_rep = snapshot_mod._replace_with_retry
        def _swap_with_dot_and_fail(src: Path, dst: Path, **kw):
            data = json.loads(src.read_bytes().decode("utf-8"))
            data["arrays_dir"] = "./" + data["arrays_dir"]
            src.write_bytes(json.dumps(data).encode("utf-8"))
            real_rep(src, dst, **kw)
            raise RuntimeError("interrupted after dot-prefixed swap")
        with mock.patch.object(snapshot_mod, "_replace_with_retry", side_effect=_swap_with_dot_and_fail):
            with self.assertRaises(RuntimeError):
                a.maintain(add_or_edit_sources=[("b/beta.md", b"dot prefix test\n" * 4)], persist_dir=self.dir)
        pub = json.loads((self.dir / "manifest.json").read_bytes().decode("utf-8"))["arrays_dir"]
        self.assertTrue((self.dir / pub).is_dir())

    def test_rev3_interrupted_swap_preserves_predecessor_grace_via_manifest_mtime(self) -> None:
        import time
        import atlas.snapshot as snapshot_mod
        a = Atlas.load(self.dir, ENC)
        prev_dir = json.loads((self.dir / "manifest.json").read_bytes().decode("utf-8"))["arrays_dir"]
        # Simulate slow hook (+121s before swap) AND crash before post-swap os.utime(prev_dir):
        # manifest swap mtime stamped right before os.replace still protects prev_dir on next save!
        base_t = time.time()
        t_box = [base_t]
        real_utime = os.utime
        def _utime_side(p, *args, **kw):
            if Path(p).name == prev_dir:
                raise RuntimeError("crash before predecessor utime")
            return real_utime(p, (t_box[0], t_box[0]))
        def _slow_hook(_tok: str) -> None:
            t_box[0] = base_t + 125.0  # > 120s grace window elapses during hook!
        with mock.patch.object(snapshot_mod.time, "time", side_effect=lambda: t_box[0]), \
                mock.patch.object(snapshot_mod.os, "utime", side_effect=_utime_side):
            with self.assertRaisesRegex(RuntimeError, "crash before predecessor utime"):
                a.snapshot.save(self.dir, before_replace=_slow_hook)
        # Immediately on the next TWO saves (t=base+126s and t=base+127s, 1-2s after actual swap), prev_dir must survive!
        t_box[0] = base_t + 126.0
        a2 = Atlas.load(self.dir, ENC)
        with mock.patch.object(snapshot_mod.time, "time", side_effect=lambda: t_box[0]):
            a2.maintain(add_or_edit_sources=[("b/beta.md", b"next gen after swap\n" * 4)], persist_dir=self.dir)
        self.assertTrue((self.dir / prev_dir).is_dir())
        t_box[0] = base_t + 127.0
        with mock.patch.object(snapshot_mod.time, "time", side_effect=lambda: t_box[0]):
            a2.maintain(add_or_edit_sources=[("b/beta.md", b"third gen after swap\n" * 4)], persist_dir=self.dir)
        self.assertTrue((self.dir / prev_dir).is_dir())

    def test_rev3_resolve_oserror_recorded_and_windows_case_insensitive_protection(self) -> None:
        from atlas.__main__ import _error_protected
        if os.name == "nt":  # shielding over-matches on case-insensitive volumes (never retires)
            self.assertEqual(_error_protected({"PKG/file.md", "other/x.md"}, ["pkg"]), {"PKG/file.md"})
        corpus = self._corpus()
        (corpus / "sub").mkdir()
        (corpus / "sub" / "f.md").write_bytes(b"hello\n")
        real_resolve = Path.resolve
        def _flaky_resolve(p: Path, *a, **kw):
            if p.name == "sub":
                raise OSError("transient resolve error")
            return real_resolve(p, *a, **kw)
        with mock.patch.object(Path, "resolve", _flaky_resolve):
            scan = scan_directory_sources(str(corpus))
        err_paths = [p for p, _ in scan.errors]
        self.assertIn("sub", err_paths)

    def test_rev3_cli_add_rejects_duplicate_empty_sources_across_dirs(self) -> None:
        d1, d2 = self.root / "ed1", self.root / "ed2"
        for d in (d1, d2):
            d.mkdir()
            (d / "py.typed").write_bytes(b"")
        before = _disk_manifest_token(self.dir)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "repeated source_id"):
            atlas_main(["maintain", str(self.dir), "--add", str(d1), "--add", str(d2)])
        self.assertEqual(_disk_manifest_token(self.dir), before)

    def test_add_cannot_overwrite_an_unchanged_synced_source_by_basename(self) -> None:
        corpus = self._corpus()
        (corpus / "notes.md").write_bytes(b"synced notes about orchards\n")
        with contextlib.redirect_stdout(io.StringIO()):
            atlas_main(["maintain", str(self.dir), "--sync", str(corpus)])  # notes.md is now in the census
        digest = AtlasSnapshot.load(self.dir).source_census["notes.md"]["content_sha256"]
        external = self.root / "elsewhere" / "notes.md"  # same basename -> same source_id, other bytes
        external.parent.mkdir()
        external.write_bytes(b"foreign notes that must not replace the synced file\n")
        before = _disk_manifest_token(self.dir)
        with contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaisesRegex(SystemExit, r"conflict with a different --sync source: \['notes.md'\]"):
            atlas_main(["maintain", str(self.dir), "--sync", str(corpus), "--add", str(external)])
        self.assertEqual(_disk_manifest_token(self.dir), before)
        self.assertEqual(AtlasSnapshot.load(self.dir).source_census["notes.md"]["content_sha256"], digest)

    def test_add_beneath_a_sync_error_directory_fails_closed(self) -> None:
        import dataclasses
        from atlas import __main__ as main_mod

        corpus, foreign = self._corpus().resolve(), self.root / "elsewhere"
        (foreign / "sub").mkdir(parents=True)
        (foreign / "sub" / "notes.md").write_bytes(b"foreign notes hidden by the sync error\n")
        real = main_mod.scan_directory_sources
        for err in ("sub", "."):  # an unreadable directory may hide a different sub/notes.md
            def scan(root, err=err, **kw):
                s = real(root, **kw)
                return dataclasses.replace(s, errors=[(err, "Permission denied")]) if Path(root).resolve() == corpus else s

            before = _disk_manifest_token(self.dir)
            with self.subTest(err=err), mock.patch.object(main_mod, "scan_directory_sources", side_effect=scan), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaisesRegex(SystemExit, r"conflict with a different --sync source: \['sub/notes.md'\]"):
                atlas_main(["maintain", str(self.dir), "--sync", str(corpus), "--add", str(foreign)])
            self.assertEqual(_disk_manifest_token(self.dir), before)



class V3dHandleBoundCustodyTests(unittest.TestCase):
    """Track A V3d Item 5: protected-path custody bound to the actual scanned/opened handles."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.corpus = self.root / "corpus"
        (self.corpus / "docs").mkdir(parents=True)
        (self.corpus / "keep.md").write_bytes(b"walrus keep line\n")
        (self.corpus / "docs" / "victim.md").write_bytes(b"VictimBytes77 must never be ingested\n")
        self.other = self.root / "other.md"
        self.other.write_bytes(b"SubstituteBytes55 from a different file\n")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _main(self, *argv: str) -> dict:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(atlas_main(list(argv)), 0)
        return json.loads(buf.getvalue())

    def _build_idx(self, idx: Path) -> None:
        self._main("build", str(self.corpus), "--out", str(idx), "--encoder", "hash", "--dim", "64")

    def _assert_refused(self, idx: Path, *argv: str) -> None:
        """SystemExit with zero KV reader/bank/link and an unchanged Tier-0 manifest."""
        from atlas import __main__ as main_mod

        kv = idx.parent / f"{idx.name}.kv"
        before = _disk_manifest_token(idx) if (idx / "manifest.json").exists() else None
        with mock.patch.object(main_mod, "_make_kv_reader") as reader, \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            atlas_main([*argv, "--kv-model", str(self.root / "model")])
        reader.assert_not_called()
        self.assertFalse(kv.exists())
        self.assertFalse((idx / "tier1.json").exists())
        if before is not None:
            self.assertEqual(_disk_manifest_token(idx), before)

    def test_platform_verifier_matches_resolve_exactly_and_rejects_reparse_roots(self) -> None:
        from atlas.chunk import _canonical_dir_path, _canonical_handle_path

        target = self.corpus / "Foo.TXT"
        target.write_bytes(b"x\n")
        # Case-variant spellings resolve to the on-disk name only on case-insensitive Windows volumes.
        spellings = (str(target), str(target).lower(), str(target).upper()) if os.name == "nt" else (str(target),)
        for spelled in spellings:
            rp = Path(spelled).resolve()
            with open(rp, "rb") as stream:
                self.assertEqual(str(_canonical_handle_path(stream.fileno())), str(rp))  # exact, case-preserving
        self.assertEqual(str(_canonical_dir_path(self.corpus)), str(self.corpus.resolve()))
        link = self.root / "link"
        try:
            if os.name == "nt":
                import _winapi

                _winapi.CreateJunction(str(self.corpus), str(link))
            else:
                os.symlink(self.corpus, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("cannot create a directory link on this host")
        with self.assertRaises(OSError):
            _canonical_dir_path(link)

    def test_scanner_rejects_root_at_or_inside_an_exclude(self) -> None:
        for root, exclude in ((self.corpus, self.corpus), (self.corpus / "docs", self.corpus)):
            with self.subTest(root=root.name), self.assertRaisesRegex(ValueError, "inside excluded path"):
                scan_directory_sources(str(root), exclude_paths=[str(exclude)])

    def _retarget_victim(self, fake: Path) -> mock._patch:
        from atlas import chunk as chunk_mod

        real = chunk_mod._canonical_handle_path

        def retarget(fd: int) -> Path:
            actual = real(fd)
            return fake if actual.name == "victim.md" else actual

        return mock.patch.object(chunk_mod, "_canonical_handle_path", side_effect=retarget)

    def test_scanner_file_handle_retarget_aborts_the_scan(self) -> None:
        for name, fake in (("into_exclude", self.corpus / "excluded" / "x.md"),
                           ("outside_root", self.other)):
            with self.subTest(retarget=name), self._retarget_victim(fake), \
                    self.assertRaisesRegex(CustodyViolationError, "outside the corpus root or into an excluded"):
                scan_directory_sources(str(self.corpus), exclude_paths=[str(self.corpus / "excluded")])

    def test_cli_file_custody_violation_aborts_sync_and_dir_add_before_kv(self) -> None:
        from atlas import chunk as chunk_mod

        idx = self.root / "idx"
        self._build_idx(idx)
        before = sorted(AtlasSnapshot.load(idx).active_source_ids())
        real = chunk_mod._canonical_handle_path

        def files_unavailable(fd: int) -> Path:  # POSIX root checks use a directory fd: keep those real
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                return real(fd)
            raise OSError("handle-bound canonical path verification unavailable")

        cases = (("retarget", lambda: self._retarget_victim(self.other)),
                 ("verifier_unavailable",
                  lambda: mock.patch.object(chunk_mod, "_canonical_handle_path", side_effect=files_unavailable)))
        for name, patcher in cases:
            for mode in ("--sync", "--add"):
                with self.subTest(fault=name, mode=mode), patcher():
                    self._assert_refused(idx, "maintain", str(idx), mode, str(self.corpus))
                    fresh = self.root / f"fresh_{name}"
                    self._assert_refused(fresh, "build", str(self.corpus), "--out", str(fresh))
                    self.assertFalse(fresh.exists())
        self.assertEqual(sorted(AtlasSnapshot.load(idx).active_source_ids()), before)  # nothing retired

    def test_unavailable_handle_verifier_fails_closed(self) -> None:
        from atlas import chunk as chunk_mod

        idx = self.root / "idx"
        self._build_idx(idx)
        unavailable = OSError("handle-bound canonical path verification unavailable")
        with mock.patch.object(chunk_mod, "_canonical_dir_path", side_effect=unavailable):
            with self.assertRaisesRegex(OSError, "unavailable"):
                scan_directory_sources(str(self.corpus))
            self._assert_refused(idx, "maintain", str(idx), "--sync", str(self.corpus))
        real = chunk_mod._canonical_handle_path

        def files_unavailable(fd: int) -> Path:  # POSIX root checks use a directory fd: keep those real
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                return real(fd)
            raise unavailable

        with mock.patch.object(chunk_mod, "_canonical_handle_path", side_effect=files_unavailable):
            with self.assertRaisesRegex(CustodyViolationError, "unavailable"):  # never pathname trust
                scan_directory_sources(str(self.corpus))
            self._assert_refused(idx, "maintain", str(idx), "--add", str(self.other))

    def test_nested_atlas_and_kv_dirs_are_never_ingested(self) -> None:
        from atlas.kv_reader import KvBankStore

        idx = self.corpus / "idx"  # non-ignored names nested inside the corpus
        kv = self.corpus / "idx.kv"
        self._build_idx(idx)
        KvBankStore(kv, fingerprint=hashlib.sha256(b"fp").hexdigest())
        (kv / "bank_notes.md").write_bytes(b"KvBankText42 inside the kv dir\n")
        self._build_idx(idx)  # in-place rebuild: idx/ now exists inside the corpus
        expected = ["docs/victim.md", "keep.md"]
        self.assertEqual(sorted(AtlasSnapshot.load(idx).active_source_ids()), expected)
        self._main("maintain", str(idx), "--sync", str(self.corpus))
        self.assertEqual(sorted(AtlasSnapshot.load(idx).active_source_ids()), expected)
        self._main("maintain", str(idx), "--add", str(self.corpus))
        self.assertEqual(sorted(AtlasSnapshot.load(idx).active_source_ids()), expected)
        self.assertNotIn("idx", {sid.split("/", 1)[0] for sid in AtlasSnapshot.load(idx).source_census})

    def test_protected_targets_refused_before_any_kv_side_effect(self) -> None:
        idx = self.root / "idx"
        self._build_idx(idx)
        self._assert_refused(idx, "build", str(idx), "--out", str(self.root / "idx2"), "--kv-dir", str(idx))
        self._assert_refused(idx, "build", str(idx / "arrays"), "--out", str(idx))
        self._assert_refused(idx, "maintain", str(idx), "--sync", str(idx))
        self._assert_refused(idx, "maintain", str(idx), "--add", str(idx))
        self._assert_refused(idx, "maintain", str(idx), "--add", str(idx / "manifest.json"))
        link = self.root / "into_idx"
        try:
            if os.name == "nt":
                import _winapi

                _winapi.CreateJunction(str(idx), str(link))
            else:
                os.symlink(idx, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            return  # links need extra privileges on this host
        self._assert_refused(idx, "maintain", str(idx), "--sync", str(link))
        self._assert_refused(idx, "maintain", str(idx), "--add", str(link))
        self._assert_refused(idx, "maintain", str(idx), "--add", str(link / "manifest.json"))

    def test_scan_root_handle_retarget_refused_before_kv(self) -> None:
        from atlas import chunk as chunk_mod

        idx = self.root / "idx"
        self._build_idx(idx)
        with mock.patch.object(chunk_mod, "_canonical_dir_path", return_value=idx):  # root handle moved
            self._assert_refused(idx, "maintain", str(idx), "--sync", str(self.corpus))
            self._assert_refused(idx, "maintain", str(idx), "--add", str(self.corpus))
            fresh = self.root / "idx3"
            self._assert_refused(fresh, "build", str(self.corpus), "--out", str(fresh))
            self.assertFalse(fresh.exists())  # build exits before writing anything
            with self.assertRaisesRegex(CustodyViolationError, "corpus root handle resolves to"):
                scan_directory_sources(str(self.corpus), exclude_paths=[str(idx)])

    def test_root_redirected_between_cli_validation_and_scan_refused(self) -> None:
        """An ancestor of the validated root is swapped for a link to another unprotected tree
        AFTER the CLI validated it but BEFORE the scanner re-resolves it."""
        from atlas import __main__ as main_mod

        real_a, real_b = self.root / "A", self.root / "B"
        (real_a / "corpus").mkdir(parents=True)
        (real_a / "corpus" / "keep.md").write_bytes(b"walrus keep line\n")
        (real_a / "corpus" / "stay.md").write_bytes(b"must never be retired\n")
        (real_b / "corpus").mkdir(parents=True)
        (real_b / "corpus" / "keep.md").write_bytes(b"walrus keep line\n")
        (real_b / "corpus" / "planted.md").write_bytes(b"PlantedBytes19 from the redirected root\n")
        idx = self.root / "idx"
        self._main("build", str(real_a / "corpus"), "--out", str(idx), "--encoder", "hash", "--dim", "64")
        before = sorted(AtlasSnapshot.load(idx).active_source_ids())
        real_scan = main_mod.scan_directory_sources
        swapped: list[bool] = []

        def redirect_then_scan(root, **kw):
            if not swapped:  # the CLI already validated `root`; now retarget its ancestor
                real_a.rename(self.root / "A_old")
                try:
                    if os.name == "nt":
                        import _winapi

                        _winapi.CreateJunction(str(real_b), str(real_a))
                    else:
                        os.symlink(real_b, real_a, target_is_directory=True)
                except (OSError, NotImplementedError):
                    (self.root / "A_old").rename(real_a)
                    self.skipTest("cannot create a directory link on this host")
                swapped.append(True)
            return real_scan(root, **kw)

        for mode in ("--sync", "--add"):
            with self.subTest(mode=mode):
                swapped.clear()
                with mock.patch.object(main_mod, "scan_directory_sources", side_effect=redirect_then_scan):
                    self._assert_refused(idx, "maintain", str(idx), mode, str(real_a / "corpus"))
                self.assertTrue(swapped)
                (real_a.unlink() if os.name != "nt" else os.rmdir(real_a))  # drop the link, restore A
                (self.root / "A_old").rename(real_a)
        active = sorted(AtlasSnapshot.load(idx).active_source_ids())
        self.assertEqual(active, before)  # zero ingestion, zero retirement
        self.assertNotIn("planted.md", active)
        with self.assertRaisesRegex(CustodyViolationError, "not the validated"):
            scan_directory_sources(str(real_a / "corpus"), expected_root=str(real_b / "corpus"))

    def test_link_check_falls_back_to_reparse_attribute_without_isjunction(self) -> None:
        from atlas.chunk import _is_link_or_junction

        self.assertFalse(_is_link_or_junction(self.corpus))
        if os.name != "nt":
            self.skipTest("Windows reparse-point fallback")
        import _winapi

        self._build_idx(self.root / "idx")
        junc = self.root / "junc"
        _winapi.CreateJunction(str(self.corpus), str(junc))
        saved = getattr(os.path, "isjunction", None)
        if saved is not None:
            del os.path.isjunction  # emulate Python < 3.12 on Windows
        try:
            self.assertFalse(hasattr(os.path, "isjunction"))
            self.assertTrue(_is_link_or_junction(junc))
            self.assertFalse(_is_link_or_junction(self.corpus))
            outer = self.root / "outer"
            outer.mkdir()
            (outer / "own.md").write_bytes(b"own file\n")
            _winapi.CreateJunction(str(self.corpus), str(outer / "inner"))
            self.assertEqual([sid for sid, _ in scan_directory_sources(str(outer)).sources], ["own.md"])
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, "symlink/junction"):
                atlas_main(["maintain", str(self.root / "idx"), "--sync", str(junc)])
        finally:
            if saved is not None:
                os.path.isjunction = saved

    def test_scanner_containment_preserves_case_on_windows(self) -> None:
        from atlas.chunk import CustodyViolationError, _read_scanned_file, _within

        # Exact-case containment: `corpus/a.txt` is NOT inside `Corpus`, and `idx` is NOT `Idx`.
        upper_root = self.root / "Corpus"
        lower_file = self.root / "corpus" / "a.txt"
        self.assertFalse(_within(lower_file, upper_root))
        self.assertFalse(_within(self.root / "idx" / "ok.md", self.root / "Idx"))
        self.assertTrue(_within(upper_root / "a.txt", upper_root))
        # File handle returning case-mismatched root (`corpus` vs `Corpus`) must raise CustodyViolationError.
        real_file = self.corpus / "good.md"
        real_file.write_bytes(b"case containment probe\n")
        with mock.patch("atlas.chunk._canonical_handle_path", return_value=lower_file):
            with self.assertRaises(CustodyViolationError):
                _read_scanned_file(real_file, upper_root, (), 2_000_000)

    def test_prefix_matching_is_exact_case_and_posix_backslash_safe(self) -> None:
        from atlas import __main__ as main_mod
        from atlas.__main__ import _error_protected, _protected_ids

        scan_root = self.root / "scan"
        protected = (scan_root / "Idx",)
        # Retire-first matching never folds case: a distinct `idx/` (case-sensitive dir) is not `Idx/`.
        self.assertEqual(_protected_ids({"Idx/a.md", "idx/b.md", "Idxx/c.md"}, scan_root, protected), {"Idx/a.md"})
        if os.name == "nt":  # shielding folds case and treats `\\` as a separator on Windows only
            self.assertEqual(_error_protected({"Docs/a.md", "docs/b.md", "x.md"}, ["Docs"]), {"Docs/a.md", "docs/b.md"})
            self.assertEqual(_error_protected({"a/b/x.md"}, ["a\\b"]), {"a/b/x.md"})
        # The POSIX branch (pure string matching) runs on every host.
        with mock.patch.object(main_mod.os, "name", "posix"):
            self.assertEqual(main_mod._sid_key("Idx\\a.md"), "Idx\\a.md")
            self.assertTrue(main_mod._under_prefix(main_mod._sid_key("Idx/b.md"), ["Idx"]))
            self.assertFalse(main_mod._under_prefix(main_mod._sid_key("Idx\\a.md"), ["Idx"]))
            self.assertFalse(main_mod._under_prefix(main_mod._sid_key("idx/a.md"), ["Idx"]))
            self.assertEqual(_error_protected({"Docs/a.md", "docs/b.md"}, ["Docs"]), {"Docs/a.md"})
            self.assertEqual(_error_protected({"a\\b/x.md", "a/b/y.md"}, ["a\\b"]), {"a\\b/x.md"})
            self.assertEqual(_error_protected({"a:b/x.md", "c.md"}, ["a:b"]), {"a:b/x.md"})

    @unittest.skipIf(os.name == "nt" or not hasattr(os, "mkfifo"), "POSIX FIFOs")
    def test_fifo_swap_never_blocks_the_handle_bound_open(self) -> None:
        from atlas.chunk import _open_handle_bound

        fifo = self.corpus / "pipe.md"
        os.mkfifo(fifo)
        with self.assertRaisesRegex(OSError, "not a regular file"):  # O_NONBLOCK: returns, never hangs
            _open_handle_bound(fifo)

    def test_direct_file_add_handle_must_be_the_validated_file(self) -> None:
        from atlas import chunk as chunk_mod
        from atlas import __main__ as main_mod

        idx = self.root / "idx"
        self._build_idx(idx)
        target = (self.corpus / "Foo.txt")
        target.write_bytes(b"TargetBytes31 validated file\n")
        rp = target.resolve()
        real = chunk_mod._canonical_handle_path
        case_only = rp.with_name("foo.txt")  # e.g. a distinct file in a case-sensitive NTFS dir
        for name, fake in (("different_unprotected_file", self.other.resolve()), ("case_only", case_only),
                           ("protected", idx / "manifest.json")):
            with self.subTest(retarget=name), \
                    mock.patch.object(chunk_mod, "_canonical_handle_path",
                                      side_effect=lambda fd, fake=fake: fake if real(fd) == rp else real(fd)):
                self._assert_refused(idx, "maintain", str(idx), "--add", str(target))
        real_lstat = os.lstat

        def other_inode(path, *args, **kwargs):
            st = real_lstat(path, *args, **kwargs)
            if Path(path) == rp:  # the validated path now names a different file than the opened handle
                return os.stat_result((st.st_mode, st.st_ino + 1, st.st_dev, st.st_nlink, st.st_uid, st.st_gid,
                                       st.st_size, int(st.st_atime), int(st.st_mtime), int(st.st_ctime)))
            return st

        with mock.patch.object(main_mod.os, "lstat", side_effect=other_inode):
            self._assert_refused(idx, "maintain", str(idx), "--add", str(target))
        self.assertNotIn("Foo.txt", AtlasSnapshot.load(idx).active_source_ids())
        self._main("maintain", str(idx), "--add", str(target))  # unmodified: the verified file is ingested
        self.assertIn("Foo.txt", AtlasSnapshot.load(idx).active_source_ids())

    def test_in_root_retarget_and_case_only_mismatch_abort_before_kv(self) -> None:
        """V3e Item 2: the opened handle must be EXACTLY the enumerated path, even inside the root."""
        idx = self.root / "idx"
        self._build_idx(idx)
        before = sorted(AtlasSnapshot.load(idx).active_source_ids())
        cases = (("in_root_other_file", self.corpus / "keep.md"),
                 ("case_only", self.corpus / "docs" / "VICTIM.md"))
        for name, fake in cases:
            with self.subTest(retarget=name):
                with self._retarget_victim(fake), \
                        self.assertRaisesRegex(CustodyViolationError, "not the enumerated path"):
                    scan_directory_sources(str(self.corpus))
                with self._retarget_victim(fake):
                    self._assert_refused(idx, "maintain", str(idx), "--sync", str(self.corpus))
        self.assertEqual(sorted(AtlasSnapshot.load(idx).active_source_ids()), before)
        self.assertEqual({sid for sid, _ in scan_directory_sources(str(self.corpus)).sources},
                         {"keep.md", "docs/victim.md"})  # unpatched: every handle is its enumerated path

    def test_canonical_compare_str_strips_extended_prefixes_and_preserves_case(self) -> None:
        from atlas.chunk import _canonical_compare_str

        if os.name == "nt":
            self.assertEqual(_canonical_compare_str("\\\\?\\C:\\Corpus\\A.md"), "C:\\Corpus\\A.md")
            self.assertEqual(_canonical_compare_str("\\\\?\\UNC\\srv\\Share\\a.md"), "\\\\srv\\Share\\a.md")
            self.assertNotEqual(_canonical_compare_str(Path("C:/Corpus/A.md")), _canonical_compare_str(Path("C:/corpus/a.md")))
        self.assertEqual(_canonical_compare_str(self.corpus / "keep.md"), str(self.corpus / "keep.md"))

    def test_real_nested_link_inside_root_is_skipped(self) -> None:
        link = self.corpus / "alias"
        try:
            if os.name == "nt":
                import _winapi

                _winapi.CreateJunction(str(self.corpus / "docs"), str(link))
            else:
                os.symlink(self.corpus / "docs", link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("cannot create a directory link on this host")
        scan = scan_directory_sources(str(self.corpus))
        self.assertEqual(sorted(sid for sid, _ in scan.sources), ["docs/victim.md", "keep.md"])
        self.assertEqual(scan.errors, [])

    def test_sync_retires_self_ingested_artifacts_despite_ancestor_scan_errors(self) -> None:
        from atlas import __main__ as main_mod
        from atlas.chunk import DirectoryScan

        for errors in ([(".", "walk failed")], [("idx", "Permission denied")]):
            with self.subTest(errors=errors):
                idx = self.corpus / "idx"
                shutil.rmtree(idx, ignore_errors=True)
                AtlasSnapshot.build_from_sources([  # a pre-V3d atlas that ingested its own artifacts
                    ("keep.md", b"walrus keep line\n"),
                    ("gone.md", b"deleted but shielded by the transient error\n"),
                    ("idx/old_manifest.md", b"self-ingested atlas artifact\n"),
                    ("idx.kv/bank.md", b"self-ingested kv artifact\n"),
                ], ENC).save(idx)
                real = main_mod.scan_directory_sources

                def scan(root, errors=errors, **kw):
                    s = real(root, **kw)
                    return DirectoryScan(s.sources, s.empty, s.excluded, list(errors), s.unchanged)

                with mock.patch.object(main_mod, "scan_directory_sources", side_effect=scan):
                    self._main("maintain", str(idx), "--sync", str(self.corpus))
                active = AtlasSnapshot.load(idx).active_source_ids()
                self.assertFalse({"idx/old_manifest.md", "idx.kv/bank.md"} & active)  # retired first
                if errors[0][0] == ".":  # a root-level error shields every legitimate source under it
                    self.assertIn("gone.md", active)
                else:  # an error at the protected dir shields nothing else: the deletion is retired
                    self.assertNotIn("gone.md", active)
                self.assertIn("keep.md", active)



class V3eGenerationPinnedSyncTests(unittest.TestCase):
    """Track A V3e Item 1: `maintain --sync` scans, loads, and derives its encoder from ONE manifest
    generation; unchanged files are streamed through SHA-256 and never held in memory."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.corpus = self.root / "corpus"
        (self.corpus / "docs").mkdir(parents=True)
        (self.corpus / "keep.md").write_bytes(b"walrus keep line\n")
        (self.corpus / "docs" / "victim.md").write_bytes(b"victim narwhal line\n")
        self.idx = self.root / "idx"
        self._main("build", str(self.corpus), "--out", str(self.idx), "--encoder", "hash", "--dim", "64")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _main(self, *argv: str) -> dict:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(atlas_main(list(argv)), 0)
        return json.loads(buf.getvalue())

    def _sync(self, *extra: str) -> dict:
        return self._main("maintain", str(self.idx), "--sync", str(self.corpus), *extra)

    def _active(self) -> set[str]:
        return AtlasSnapshot.load(self.idx).active_source_ids()

    def _spy_scan(self, on_scan=None) -> tuple[mock._patch, list]:
        from atlas import __main__ as main_mod

        real, calls = main_mod.scan_directory_sources, []

        def scan(root, **kw):
            out = real(root, **kw)
            calls.append((kw.get("skip_unchanged_sha256"), out))
            if on_scan is not None:
                on_scan(len(calls))
            return out

        return mock.patch.object(main_mod, "scan_directory_sources", side_effect=scan), calls

    def test_streaming_unchanged_holds_no_bytes(self) -> None:
        big = (b"orca line of moderate length for streaming\n" * 4000)  # > 64 KB: multi-chunk digest
        (self.corpus / "big.md").write_bytes(big)
        (self.corpus / "empty.md").write_bytes(b"")
        skip = {"big.md": hashlib.sha256(big).hexdigest(), "keep.md": "0" * 64,
                "empty.md": hashlib.sha256(b"").hexdigest()}
        scan = scan_directory_sources(str(self.corpus), skip_unchanged_sha256=skip)
        self.assertEqual(scan.unchanged, ["big.md"])
        self.assertNotIn("big.md", dict(scan.sources))  # zero resident bytes for an unchanged file
        self.assertEqual(dict(scan.sources)["keep.md"], b"walrus keep line\n")  # mismatch: verified re-read
        self.assertEqual(scan.empty, ["empty.md"])
        plain = scan_directory_sources(str(self.corpus))
        self.assertEqual(plain.unchanged, [])
        self.assertEqual(dict(plain.sources)["big.md"], big)

    def test_rewind_detects_concurrent_mutation_and_protects_the_source(self) -> None:
        from atlas import chunk as chunk_mod

        (self.corpus / "keep.md").write_bytes(b"walrus keep line edited\n")
        real = chunk_mod._stream_digest

        def lying(stream, cap):  # the streamed pass never matches the bytes re-read on the same handle
            digest, total = real(stream, cap)
            return "f" * 64, total

        with mock.patch.object(chunk_mod, "_stream_digest", side_effect=lying) as spy:
            scan = scan_directory_sources(
                str(self.corpus), skip_unchanged_sha256={"keep.md": "0" * 64})
            self.assertEqual(spy.call_count, 2)  # one retry on the same handle
            self.assertEqual([sid for sid, _ in scan.errors], ["keep.md"])
            self.assertIn("modified concurrently", scan.errors[0][1])
            out = self._sync()
        self.assertEqual(out["read_errors"], ["docs/victim.md", "keep.md"])  # every streamed file "mutated"
        snap = AtlasSnapshot.load(self.idx)
        self.assertTrue({"keep.md", "docs/victim.md"} <= snap.active_source_ids())  # never retired
        self.assertEqual(snap.source_census["keep.md"]["content_sha256"],
                         hashlib.sha256(b"walrus keep line\n").hexdigest())  # nor half-updated
        once = iter([True])

        def flaky(stream, cap):  # a single mutation is retried and then read cleanly
            return lying(stream, cap) if next(once, False) else real(stream, cap)

        with mock.patch.object(chunk_mod, "_stream_digest", side_effect=flaky):
            scan = scan_directory_sources(str(self.corpus), skip_unchanged_sha256={"keep.md": "0" * 64})
        self.assertEqual(dict(scan.sources)["keep.md"], b"walrus keep line edited\n")
        self.assertEqual(scan.errors, [])

    def test_sync_transitions_through_empty_binary_and_oversized(self) -> None:
        from atlas import chunk as chunk_mod

        t = self.corpus / "t.md"

        def census() -> dict | None:
            return AtlasSnapshot.load(self.idx).source_census.get("t.md")

        t.write_bytes(b"tapir text one\n")
        self._sync()
        self.assertEqual(census()["byte_len"], 15)
        patcher, calls = self._spy_scan()
        with patcher:
            v_before = _manifest(self.idx)["data_version"]
            self._sync()  # unchanged: streamed, skipped, no-op
        self.assertIn("t.md", calls[-1][1].unchanged)
        self.assertEqual(_manifest(self.idx)["data_version"], v_before)
        steps = (
            ("empty", b"", True, 0),
            ("text_again", b"tapir text two\n", True, 15),
            ("binary", b"tapir\x00binary", False, None),
            ("text_after_binary", b"tapir text three\n", True, 17),
            ("oversized", b"x" * 300, False, None),
            ("text_after_oversized", b"tapir text four\n", True, 16),
        )
        for name, body, active, n in steps:
            with self.subTest(step=name), mock.patch.object(
                    chunk_mod.scan_directory_sources, "__kwdefaults__",
                    {**chunk_mod.scan_directory_sources.__kwdefaults__, "max_file_bytes": 200}):
                t.write_bytes(body)
                self._sync()
                self.assertEqual("t.md" in self._active(), active)
                if active:
                    self.assertEqual(census()["byte_len"], n)
                    self.assertEqual(census()["content_sha256"], hashlib.sha256(body).hexdigest())

    def test_commit_between_scan_and_load_is_retried_and_new_file_survives(self) -> None:
        def rival(n: int) -> None:
            if n == 1:  # another writer ingests a brand-new corpus file after our scan ran
                (self.corpus / "n").mkdir()
                (self.corpus / "n" / "new.md").write_bytes(b"newt fresh line\n")
                Atlas.load(self.idx, ENC).maintain(
                    add_or_edit_sources=[("n/new.md", b"newt fresh line\n")], persist_dir=self.idx)

        patcher, calls = self._spy_scan(rival)
        with patcher:
            self._sync()
        self.assertEqual(len(calls), 2)  # stale scan discarded, one clean retry
        self.assertIn("n/new.md", self._active())
        self.assertIn("n/new.md", calls[-1][1].unchanged)  # the retry used the NEW generation's census

    def test_late_head_change_on_noop_sync_is_never_ignored(self) -> None:
        from atlas import __main__ as main_mod

        real_load, loads = AtlasSnapshot.load, []
        real_from, built = Atlas.from_loaded_snapshot, []

        def load(directory, **kw):
            snap = real_load(directory, **kw)
            loads.append(snap)
            return snap

        def from_loaded(snap, enc, **kw):
            atlas = real_from(snap, enc, **kw)
            built.append(atlas)
            if len(built) == 1:  # after encoder + bank attach, a rival withdraws a file still on disk
                Atlas.load(self.idx, ENC).maintain(withdraw_sources=["keep.md"], persist_dir=self.idx)
            return atlas

        patcher, calls = self._spy_scan()
        with patcher, mock.patch.object(main_mod, "AtlasSnapshot", SimpleNamespace(load=load)),                 mock.patch.object(Atlas, "from_loaded_snapshot", side_effect=from_loaded):
            self._sync()
        self.assertEqual((len(calls), len(loads)), (2, 2))  # the stale no-op was discarded and retried
        self.assertIn("keep.md", self._active())  # the retry re-adds the live file the rival withdrew

    def test_persistent_churn_fails_closed_before_any_kv_side_effect(self) -> None:
        from atlas import __main__ as main_mod

        def rival(n: int) -> None:
            Atlas.load(self.idx, ENC).maintain(
                add_or_edit_sources=[(f"churn/{n}.md", f"churn {n}\n".encode())], persist_dir=self.idx)

        patcher, calls = self._spy_scan(rival)
        kv = self.root / "idx.kv"
        with patcher, mock.patch.object(main_mod, "_make_kv_reader") as reader, \
                contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaisesRegex(SystemExit, "concurrent snapshot update"):
            atlas_main(["maintain", str(self.idx), "--sync", str(self.corpus), "--kv-model", str(self.root / "m")])
        self.assertEqual(len(calls), 3)
        reader.assert_not_called()
        self.assertFalse(kv.exists())
        self.assertFalse((self.idx / "tier1.json").exists())

    def test_encoder_change_during_scan_retries_without_premature_validation(self) -> None:
        new_enc = HashingEncoder(dim=32, seed=5)
        for extra in ((), ("--encoder", "hash")):
            with self.subTest(encoder=extra or "auto"):
                self.tearDown()
                self.setUp()

                def rival(n: int) -> None:
                    if n == 1:  # in-place rebuild under a different encoder generation
                        AtlasSnapshot.build_from_sources(
                            [("keep.md", b"walrus keep line\n"), ("docs/victim.md", b"victim narwhal line\n")],
                            new_enc).save(self.idx)

                patcher, calls = self._spy_scan(rival)
                with patcher:
                    self._sync(*extra)
                self.assertEqual(len(calls), 2)
                snap = AtlasSnapshot.load(self.idx)
                self.assertEqual((snap.encoder_id, snap.dim), (new_enc.model_id, 32))

    def test_explicit_hash_override_restores_manifest_seed_and_dim(self) -> None:
        from atlas.__main__ import _infer_encoder_from_manifest

        d = self.root / "seeded"
        enc = HashingEncoder(dim=48, seed=7)
        AtlasSnapshot.build_from_sources([("keep.md", b"walrus keep line\n")], enc).save(d)
        for requested in ("hash", "auto", None):
            got = _infer_encoder_from_manifest(d, requested)
            self.assertEqual((got.model_id, got.dim), ("hash-v1:d=48:s=7", 48))
        meta = _manifest(d)
        self.assertEqual(_infer_encoder_from_manifest(d, "hash", meta=meta).model_id, "hash-v1:d=48:s=7")
        with self.assertRaisesRegex(SystemExit, "dim"):  # strict manifest dim still checked
            _infer_encoder_from_manifest(d, "hash", meta={**meta, "dim": 40})
        with self.assertRaisesRegex(SystemExit, "integer"):
            _infer_encoder_from_manifest(d, "hash", meta={**meta, "dim": 48.0})
        self._main("maintain", str(d), "--sync", str(self.corpus), "--encoder", "hash")
        self.assertEqual(AtlasSnapshot.load(d).encoder_id, "hash-v1:d=48:s=7")

    def test_skip_map_from_census_disabled_for_tier1_and_legacy(self) -> None:
        from atlas.__main__ import _census_skip_sha256

        good = hashlib.sha256(b"x").hexdigest()
        self.assertEqual(_census_skip_sha256({"source_census": {
            "ok.md": {"content_sha256": good, "byte_len": 1},
            "legacy.md": {"content_sha256": "", "byte_len": 5},
            "empty.md": {"content_sha256": hashlib.sha256(b"").hexdigest(), "byte_len": 0},
            "upper.md": {"content_sha256": good.upper(), "byte_len": 1},
            "boolean.md": {"content_sha256": good, "byte_len": True},
            "junk.md": "not a mapping",
        }}), {"ok.md": good})
        self.assertEqual(_census_skip_sha256({}), {})
        patcher, calls = self._spy_scan()
        with patcher:
            self._sync()
        self.assertEqual(set(calls[-1][0]), {"keep.md", "docs/victim.md"})
        for extra in (("--deep",), ("--kv-model", str(self.root / "m"))):
            def boom(n: int) -> None:
                raise OSError("stop before any reader")

            patcher, calls = self._spy_scan(boom)
            with self.subTest(flags=extra), patcher, contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaises(SystemExit):
                atlas_main(["maintain", str(self.idx), "--sync", str(self.corpus), *extra])
            self.assertIsNone(calls[-1][0])  # Tier-1 backfill may need unchanged bytes: no skipping
        meta = _manifest(self.idx)  # pre-V3b manifest: no census digests -> no skipping, same result
        meta.pop("source_census")
        (self.idx / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
        (self.corpus / "keep.md").unlink()
        patcher, calls = self._spy_scan()
        with patcher:
            self._sync()
        self.assertEqual(calls[-1][0], {})
        self.assertEqual(self._active(), {"docs/victim.md"})

    def test_plain_sync_revokes_in_the_attached_bank(self) -> None:
        from atlas.kv_reader import KvBankStore

        kv = self.root / "idx.kv"
        KvBankStore(kv, fingerprint=hashlib.sha256(b"fp").hexdigest())
        snap = AtlasSnapshot.load(self.idx)
        victim = {snap._pointer_at(int(u)).binding_sha256 for u in snap.source_to_units["docs/victim.md"]}
        (self.corpus / "docs" / "victim.md").unlink()
        out = self._sync()  # no Tier-1 flag: revocation still automatic, receipt stays opt-in
        self.assertNotIn("tier1", out)
        self.assertNotIn("docs/victim.md", self._active())
        self.assertTrue(victim <= set(KvBankStore.open_existing(kv).revoked()))


class V3eRev2SystemsTests(unittest.TestCase):
    """Track A V3e-Systems Rev 2: per-attempt --add reads, per-attempt Tier-1 attachment with a
    writer-fenced re-check, effective no-ops, extended-length path containment, and same-handle
    revalidation before every scanner verdict."""

    FP = hashlib.sha256(b"fp").hexdigest()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.corpus = self.root / "corpus"
        (self.corpus / "docs").mkdir(parents=True)
        (self.corpus / "keep.md").write_bytes(b"walrus keep line\n")
        (self.corpus / "docs" / "victim.md").write_bytes(b"victim narwhal line\n")
        self.idx = self.root / "idx"
        self._main("build", str(self.corpus), "--out", str(self.idx), "--encoder", "hash", "--dim", "64")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _main(self, *argv: str) -> dict:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(atlas_main(list(argv)), 0)
        return json.loads(buf.getvalue())

    def _active(self) -> set[str]:
        return AtlasSnapshot.load(self.idx).active_source_ids()

    def _bindings(self, sid: str) -> set[str]:
        snap = AtlasSnapshot.load(self.idx)
        return {snap._pointer_at(int(u)).binding_sha256 for u in snap.source_to_units[sid]}

    def _rival_touch(self) -> None:
        """A peer commits a new Tier-0 head (identical-bytes re-add: a real generation change)."""
        Atlas.load(self.idx, ENC).maintain(
            add_or_edit_sources=[("keep.md", (self.corpus / "keep.md").read_bytes())], persist_dir=self.idx)

    # ------------------------------------------------------------------ Blocker 1

    def test_add_is_reread_on_every_pin_attempt(self) -> None:
        from atlas import __main__ as main_mod

        keep = self.corpus / "keep.md"
        b_bytes, c_bytes = b"walrus keep line B\n", b"walrus keep line C newer\n"
        keep.write_bytes(b_bytes)
        real, reads = main_mod._read_direct_add, []

        def read(rp, protected):
            raw = real(rp, protected)
            reads.append(raw)
            if len(reads) == 1:  # a peer writes and commits C right after attempt 1 read B
                keep.write_bytes(c_bytes)
                Atlas.load(self.idx, ENC).maintain(add_or_edit_sources=[("keep.md", c_bytes)], persist_dir=self.idx)
            return raw

        with mock.patch.object(main_mod, "_read_direct_add", side_effect=read):
            self._main("maintain", str(self.idx), "--sync", str(self.corpus), "--add", str(keep))
        self.assertEqual(reads, [b_bytes, c_bytes])  # the retry re-read the live file
        self.assertEqual(AtlasSnapshot.load(self.idx).source_census["keep.md"]["content_sha256"],
                         hashlib.sha256(c_bytes).hexdigest())  # never the stale attempt-1 bytes

    # ------------------------------------------------------------------ Blocker 2

    def test_retry_reresolves_a_bank_linked_during_attempt_one(self) -> None:
        from atlas import __main__ as main_mod
        from atlas.kv_reader import KvBankStore

        bank = self.corpus / "bank"
        victim = self._bindings("docs/victim.md")
        (self.corpus / "docs" / "victim.md").unlink()
        real, calls = main_mod.scan_directory_sources, []

        def scan(root, **kw):
            out = real(root, **kw)
            calls.append(kw.get("exclude_paths"))
            if len(calls) == 1:  # a peer creates + links a custom bank INSIDE the corpus, then commits
                KvBankStore(bank, fingerprint=self.FP)
                (bank / "notes.txt").write_bytes(b"bank text that is never corpus\n")
                main_mod._link_kv_dir(self.idx, bank)
                self._rival_touch()
            return out

        with mock.patch.object(main_mod, "scan_directory_sources", side_effect=scan):
            self._main("maintain", str(self.idx), "--sync", str(self.corpus))
        self.assertEqual(len(calls), 2)
        self.assertIn(str(bank.resolve()), calls[-1])  # attempt 2 excludes the newly linked bank
        active = self._active()
        self.assertFalse({sid for sid in active if sid.startswith("bank/")})
        self.assertNotIn("docs/victim.md", active)
        self.assertTrue(victim <= set(KvBankStore.open_existing(bank).revoked()))

    def test_attachment_change_after_pin_aborts_under_the_writer_fence(self) -> None:
        from atlas import __main__ as main_mod
        from atlas.kv_reader import KvBankStore

        default_kv, custom_kv = self.root / "idx.kv", self.root / "custom.kv"

        def create_default() -> None:
            KvBankStore(default_kv, fingerprint=self.FP)

        def link_custom() -> None:
            KvBankStore(custom_kv, fingerprint=self.FP)
            main_mod._link_kv_dir(self.idx, custom_kv)

        (self.corpus / "docs" / "victim.md").unlink()
        for name, pre, change in (("default_head_created", None, create_default),
                                  ("custom_bank_linked", None, link_custom),
                                  ("attached_bank_relinked", create_default, link_custom)):
            with self.subTest(change=name):
                if pre is not None:  # the default bank is ATTACHED when the attempt starts: the
                    pre()            # fence must fire before its revocation, not just skip one
                real_from = Atlas.from_loaded_snapshot

                def from_loaded(snap, enc, real_from=real_from, change=change, **kw):
                    atlas = real_from(snap, enc, **kw)
                    change()  # after the pin + bank attach, before save takes the writer lock
                    return atlas

                before = _disk_manifest_token(self.idx)
                with mock.patch.object(Atlas, "from_loaded_snapshot", side_effect=from_loaded), \
                        contextlib.redirect_stdout(io.StringIO()), \
                        self.assertRaisesRegex(SystemExit, "Tier-1 bank attachment changed concurrently"):
                    atlas_main(["maintain", str(self.idx), "--sync", str(self.corpus)])
                self.assertEqual(_disk_manifest_token(self.idx), before)  # zero manifest swap
                self.assertIn("docs/victim.md", self._active())
                for kv in (default_kv, custom_kv):
                    if (kv / "HEAD").exists():
                        self.assertEqual(set(KvBankStore.open_existing(kv).revoked()), set())  # zero revocation
                shutil.rmtree(default_kv, ignore_errors=True)
                shutil.rmtree(custom_kv, ignore_errors=True)
                (self.idx / "tier1.json").unlink(missing_ok=True)

    def test_cli_maintain_attachment_change_between_scan_and_commit_aborts(self) -> None:
        from atlas import __main__ as main_mod
        from atlas.kv_reader import KvBankStore

        idx = self.root / "cli_idx"
        default_kv, custom_kv = self.root / "cli_idx.kv", self.root / "cli_custom.kv"
        argv = ["maintain", str(self.corpus), "--index", str(idx), "--encoder", "hashing"]

        def create_default() -> None:
            KvBankStore(default_kv, fingerprint=self.FP)

        create_default()  # a bank already attached at a fresh index's first maintain is no concurrent change
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli_mod.main(argv), 0)
        shutil.rmtree(default_kv)
        (self.corpus / "docs" / "victim.md").unlink()

        def link_custom() -> None:
            KvBankStore(custom_kv, fingerprint=self.FP)
            main_mod._link_kv_dir(idx, custom_kv)

        real_scan = cli_mod.scan_directory_sources
        for name, pre, change in (("default_head_created", None, create_default),
                                  ("attached_bank_relinked", create_default, link_custom)):
            with self.subTest(change=name):
                if pre is not None:  # attached when maintain starts: the check must fire before its revocation
                    pre()

                def scan(root, change=change, **kw):
                    out = real_scan(root, **kw)
                    change()  # after the attachment was captured, before the commit
                    return out

                before = _disk_manifest_token(idx)
                with mock.patch.object(cli_mod, "scan_directory_sources", side_effect=scan), \
                        contextlib.redirect_stdout(io.StringIO()), \
                        self.assertRaisesRegex(SystemExit, "Tier-1 bank attachment changed concurrently"):
                    cli_mod.main(argv)
                self.assertEqual(_disk_manifest_token(idx), before)  # zero manifest swap
                self.assertIn("docs/victim.md", AtlasSnapshot.load(idx).active_source_ids())
                for kv in (default_kv, custom_kv):
                    if (kv / "HEAD").exists():
                        self.assertEqual(set(KvBankStore.open_existing(kv).revoked()), set())  # zero revocation
                shutil.rmtree(default_kv, ignore_errors=True)
                shutil.rmtree(custom_kv, ignore_errors=True)
                (idx / "tier1.json").unlink(missing_ok=True)

    # ------------------------------------------------------------------ Blocker 3

    def test_absent_withdraw_is_a_noop_and_takes_the_late_head_check(self) -> None:
        from atlas import __main__ as main_mod

        real_load, loads = AtlasSnapshot.load, []
        real_from, built = Atlas.from_loaded_snapshot, []

        def load(directory, **kw):
            snap = real_load(directory, **kw)
            loads.append(snap)
            return snap

        def from_loaded(snap, enc, **kw):
            atlas = real_from(snap, enc, **kw)
            built.append(atlas)
            if len(built) == 1:  # a peer adds `absent.md` after our snapshot load
                Atlas.load(self.idx, ENC).maintain(
                    add_or_edit_sources=[("absent.md", b"absent axolotl line\n")], persist_dir=self.idx)
            return atlas

        with mock.patch.object(main_mod, "AtlasSnapshot", SimpleNamespace(load=load)), \
                mock.patch.object(Atlas, "from_loaded_snapshot", side_effect=from_loaded):
            self._main("maintain", str(self.idx), "--sync", str(self.corpus), "--withdraw", "absent.md")
        self.assertEqual(len(loads), 2)  # the stale effective no-op was discarded and retried
        self.assertNotIn("absent.md", self._active())  # ... and the retry really withdrew it

    def test_effective_change_classification_matches_the_engine(self) -> None:
        from atlas.__main__ import _effective_changes

        (self.corpus / "e.md").write_bytes(b"")
        self._main("maintain", str(self.idx), "--sync", str(self.corpus))
        snap = AtlasSnapshot.load(self.idx)
        keep = (self.corpus / "keep.md").read_bytes()
        self.assertFalse(_effective_changes(snap, [], ["absent.md"], []))
        self.assertFalse(_effective_changes(snap, [], [], ["e.md"]))  # already recorded empty
        self.assertTrue(_effective_changes(snap, [], ["keep.md"], []))
        self.assertTrue(_effective_changes(snap, [], ["e.md"], []))  # census-only source
        self.assertTrue(_effective_changes(snap, [("keep.md", keep)], [], []))  # indexed: re-ingested
        self.assertTrue(_effective_changes(snap, [("new.md", b"new\n")], [], []))
        self.assertTrue(_effective_changes(snap, [], [], ["keep.md"]))
        self.assertTrue(_effective_changes(snap, [], [], ["fresh.md"]))
        for adds, withdraws, empties in (([], ["absent.md"], []), ([], [], ["e.md"])):
            v = _manifest(self.idx)["data_version"]
            Atlas.load(self.idx, ENC).maintain(add_or_edit_sources=adds, withdraw_sources=withdraws,
                                               empty_sources=empties, persist_dir=self.idx)
            self.assertEqual(_manifest(self.idx)["data_version"], v)  # engine agrees: no-op

    # ------------------------------------------------------------------ Blocker 4

    def test_extended_length_prefix_never_bypasses_containment(self) -> None:
        from atlas.__main__ import _protected_ids
        from atlas.chunk import _verify_scanned_handle, _within

        ex = self.corpus / "excluded"
        actual = ex / "x.md"
        if os.name == "nt":
            ext = lambda p: Path("\\\\?\\" + str(p))  # noqa: E731
            self.assertTrue(_within(ext(actual), ex))
            self.assertTrue(_within(actual, ext(ex)))
            self.assertTrue(_within(ext(actual), ext(ex)))
            self.assertFalse(_within(ext(Path(str(actual).replace("excluded", "EXCLUDED"))), ex))  # exact case
            for a, e in ((actual, ext(ex)), (ext(actual), ex)):  # the reviewer's repro, both directions
                with self.assertRaisesRegex(CustodyViolationError, "excluded path"):
                    _verify_scanned_handle(a, actual, self.corpus, (e,))
            active = {"bank/a.md", "Bank/b.md", "keep.md"}
            bank = self.corpus / "bank"
            for root, prot in ((ext(self.corpus), bank), (self.corpus, ext(bank)), (ext(self.corpus), ext(bank))):
                self.assertEqual(_protected_ids(active, root, (prot,)), {"bank/a.md"})
        else:  # POSIX spellings are verbatim and case-sensitive
            self.assertTrue(_within(actual, ex))
            self.assertFalse(_within(Path(str(actual).replace("excluded", "EXCLUDED")), ex))
            with self.assertRaisesRegex(CustodyViolationError, "excluded path"):
                _verify_scanned_handle(actual, actual, self.corpus, (ex,))
            self.assertEqual(_protected_ids({"bank/a.md", "Bank/b.md"}, self.corpus, (self.corpus / "bank",)),
                             {"bank/a.md"})

    # ------------------------------------------------------------------ Blocker 5

    def test_every_scanner_verdict_revalidates_the_handle(self) -> None:
        from atlas import chunk as chunk_mod

        real_path, real_digest = chunk_mod._canonical_handle_path, chunk_mod._stream_digest
        f, moved = self.corpus / "probe.md", self.corpus / "replacement.md"
        text = b"probe pelican line\n"
        # (name, body, expected_sha256, force a same-handle retry, verdict, handle checks incl. open)
        cases = (
            ("plain", text, None, False, text, 2),
            ("unchanged", text, hashlib.sha256(text).hexdigest(), False, chunk_mod._UNCHANGED, 2),
            ("binary", b"pel\x00ican", "0" * 64, False, None, 2),
            ("empty", b"", "0" * 64, False, b"", 2),
            ("raw", text, "0" * 64, False, text, 4),
            ("retry_unchanged", text, hashlib.sha256(text).hexdigest(), True, chunk_mod._UNCHANGED, 6),
            ("retry_binary", b"pel\x00ican", "0" * 64, True, None, 6),
            ("retry_empty", b"", "0" * 64, True, b"", 6),
            ("retry_raw", text, "0" * 64, True, text, 8),
        )
        for name, body, expected, retry, verdict, checks in cases:
            f.write_bytes(body)

            def run(shift_at: int | None) -> tuple[object, int]:
                n, lied = [0], [not retry]

                def path(fd: int) -> Path:
                    n[0] += 1
                    return moved if n[0] == shift_at else real_path(fd)

                def digest(stream, cap):
                    if not lied[0]:  # the first streamed pass disagrees with the same-handle re-read
                        lied[0] = True
                        real_digest(stream, cap)
                        return "f" * 64, 1
                    return real_digest(stream, cap)

                with mock.patch.object(chunk_mod, "_canonical_handle_path", side_effect=path), \
                        mock.patch.object(chunk_mod, "_stream_digest", side_effect=digest):
                    out = chunk_mod._read_scanned_file(f, self.corpus, (), 2_000_000, expected)
                return out, n[0]

            with self.subTest(case=name):
                out, total = run(None)
                self.assertIs(out, verdict) if verdict is chunk_mod._UNCHANGED or verdict is None \
                    else self.assertEqual(out, verdict)
                self.assertEqual(total, checks)  # every re-check site ran (none silently dropped)
                for k in range(2, total + 1):  # a handle moved at ANY re-check aborts the verdict
                    with self.assertRaisesRegex(CustodyViolationError, "not the enumerated path"):
                        run(k)

    # ------------------------------------------------------------------ Rev 3: locked link + pinned bank

    def _kv_maintain_aborts(self, peer_hook: str, bank_b: Path, *, default_attached: bool) -> None:
        """`maintain --sync --kv-model` while a peer links bank B at `peer_hook`: the run must
        abort with zero manifest swap, zero revocation anywhere, and B's link left intact."""
        from atlas import __main__ as main_mod
        from atlas.kv_reader import KvBankStore

        bank_a = self.root / "idx.kv"
        if default_attached:
            KvBankStore(bank_a, fingerprint=self.FP)
        (self.corpus / "docs" / "victim.md").unlink()
        fired = [False]

        def link_b() -> None:
            if not fired[0]:
                fired[0] = True
                KvBankStore(bank_b, fingerprint=self.FP)
                main_mod._link_kv_dir(self.idx, bank_b)  # takes the writer lock: never held here

        reader = mock.MagicMock(fingerprint=self.FP)

        def make_reader(_model):
            if peer_hook == "reader_startup":
                link_b()
            return reader

        real_maintain = Atlas.maintain

        def maintain(atlas_self, *a, **kw):
            if peer_hook == "before_fenced_commit":
                link_b()
            return real_maintain(atlas_self, *a, **kw)

        before = _disk_manifest_token(self.idx)
        with mock.patch.object(main_mod, "_make_kv_reader", side_effect=make_reader), \
                mock.patch.object(Atlas, "maintain", maintain), \
                contextlib.redirect_stdout(io.StringIO()), \
                self.assertRaisesRegex(SystemExit, "Tier-1 bank attachment changed concurrently"):
            atlas_main(["maintain", str(self.idx), "--sync", str(self.corpus), "--kv-model", str(self.root / "m")])
        self.assertTrue(fired[0])
        self.assertEqual(_disk_manifest_token(self.idx), before)  # zero manifest swap
        self.assertIn("docs/victim.md", self._active())
        link = json.loads((self.idx / "tier1.json").read_text(encoding="utf-8"))
        self.assertEqual(Path(link["kv_dir"]), bank_b.resolve())  # the peer's link is never overwritten
        for kv in (bank_a, bank_b):
            if (kv / "HEAD").exists():
                self.assertEqual(set(KvBankStore.open_existing(kv).revoked()), set())  # zero revocation
        if peer_hook == "reader_startup" and not default_attached:
            self.assertFalse(bank_a.exists())  # aborted under the lock BEFORE creating bank A

    def test_peer_link_during_kv_model_startup_aborts_before_relinking(self) -> None:
        for attached in (False, True):
            with self.subTest(default_attached=attached):
                if attached:
                    self.tearDown()
                    self.setUp()
                self._kv_maintain_aborts("reader_startup", self.root / "custom_b.kv", default_attached=attached)

    def test_peer_link_after_link_write_aborts_at_the_fenced_commit(self) -> None:
        for attached in (False, True):
            with self.subTest(default_attached=attached):
                if attached:
                    self.tearDown()
                    self.setUp()
                self._kv_maintain_aborts("before_fenced_commit", self.root / "custom_b.kv", default_attached=attached)

    def test_link_write_waits_for_the_tier0_writer_lock(self) -> None:
        from atlas import __main__ as main_mod

        bank_b = self.root / "custom_b.kv"
        link = self.idx / "tier1.json"
        with snap_mod._save_lock(self.idx):  # a Tier-0 commit is in flight
            t = threading.Thread(target=main_mod._link_kv_dir, args=(self.idx, bank_b))
            t.start()
            t.join(0.3)
            self.assertTrue(t.is_alive())  # the link write is blocked behind the writer lock
            self.assertFalse(link.exists())
        t.join(10)
        self.assertFalse(t.is_alive())
        self.assertEqual(Path(json.loads(link.read_text(encoding="utf-8"))["kv_dir"]), bank_b.resolve())

    def test_attachment_check_compares_against_the_pinned_bank_exactly(self) -> None:
        from atlas import __main__ as main_mod

        bank_a, bank_b = self.root / "BankA", self.root / "BankB"
        for d in (bank_a, bank_b):
            d.mkdir()
        pinned = bank_a.resolve()

        def now_resolves_to(target: Path):
            return mock.patch.object(main_mod, "_resolve_kv_dir", return_value=SimpleNamespace(resolve=lambda: target))

        with now_resolves_to(pinned):
            self.assertFalse(main_mod._tier1_attachment_changed(self.idx, None, pinned, True))
        with now_resolves_to(bank_b.resolve()):  # the default `.kv` junction was retargeted A -> B
            self.assertTrue(main_mod._tier1_attachment_changed(self.idx, None, pinned, True))
        with now_resolves_to(Path(str(pinned)[:-len("BankA")] + "banka")):  # case-only: never folded
            self.assertTrue(main_mod._tier1_attachment_changed(self.idx, None, pinned, True))
        if os.name == "nt":  # an extended-length spelling of the SAME bank is not a change
            with now_resolves_to(Path("\\\\?\\" + str(pinned))):
                self.assertFalse(main_mod._tier1_attachment_changed(self.idx, None, pinned, True))
        # Unpatched end to end: the default `.kv` path is the pin; a bank appearing there while none
        # was attached is a change.
        default_pin = main_mod._resolve_kv_dir(self.idx, None).resolve()
        self.assertFalse(main_mod._tier1_attachment_changed(self.idx, None, default_pin, False))
        from atlas.kv_reader import KvBankStore

        KvBankStore(default_pin, fingerprint=self.FP)
        self.assertTrue(main_mod._tier1_attachment_changed(self.idx, None, default_pin, False))

    def test_explicit_kv_dir_case_only_mismatch_is_refused(self) -> None:
        from atlas import __main__ as main_mod

        linked = self.root / "missing" / "BankA"  # nonexistent: resolve() keeps the spelled case
        main_mod._link_kv_dir(self.idx, linked)
        self.assertEqual(main_mod._resolve_kv_dir(self.idx, linked), linked)
        with self.assertRaisesRegex(SystemExit, "refusing --kv-dir"):
            main_mod._resolve_kv_dir(self.idx, self.root / "missing" / "banka")

    @unittest.skipUnless(os.name == "nt", "extended-length root spelling is Windows-only")
    def test_extended_length_root_spelling_passes_the_root_guard(self) -> None:
        ext = "\\\\?\\" + str(self.corpus)
        plain = {sid for sid, _ in scan_directory_sources(str(self.corpus)).sources}
        for root, expected in ((ext, self.corpus), (str(self.corpus), Path(ext)), (ext, Path(ext))):
            with self.subTest(root=root, expected=str(expected)):
                scan = scan_directory_sources(root, expected_root=expected)
                self.assertEqual({sid for sid, _ in scan.sources}, plain)
        wrong_case = Path(str(self.corpus)[:-len("corpus")] + "CORPUS")
        with self.assertRaises(CustodyViolationError):  # exact case is still enforced
            scan_directory_sources(str(self.corpus), expected_root=wrong_case)


class V3eReceiptReplayTests(unittest.TestCase):
    """Track A V3e Item 4: bounded, transactional receipt replay and retry telemetry."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "idx"
        _build().save(self.dir)
        self.receipts = Path(self.tmp.name) / "receipts.jsonl"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _server(self) -> OrientServer:
        return OrientServer(Atlas.load(self.dir, ENC), lean_mcp=True, evidence_set=True,
                            hybrid_bm25=True, receipt_path=self.receipts, run_id="q1")

    @staticmethod
    def _row(run: str, index: int, **kw) -> bytes:
        rec = {"schema_version": 1, "accounting_semantics": "all_returned_attempts", "run_id": run,
               "call_index": index,
               "admitted_items": [f"i{index}", f"i{index % 7}"], "used_items": [f"i{index % 7}"],
               "reader_invocations": 1, "raw_source_reads": 0, "latent_steps": 2,
               "partial": index % 5 == 0, "memory_status": "no_memory" if index % 3 == 0 else "ok",
               "fallback": index % 11 == 0, **kw}
        return (json.dumps(rec, separators=(",", ":")) + "\n").encode()

    def _state(self, srv: OrientServer) -> tuple:
        return (srv._call_index, srv._run_totals, srv._receipt_synced_lines, srv._receipt_synced_offset)

    def _sync(self, srv: OrientServer) -> None:
        with srv._receipt_lock, srv._receipt_file_lock():
            srv._sync_receipts_locked(startup=False)

    def _expected(self, indices: list[int]) -> dict:
        totals = OrientServer._next_run_totals.__func__ if hasattr(OrientServer._next_run_totals, "__func__") \
            else OrientServer._next_run_totals
        t = {"calls": 0, "admitted_item_ids": set(), "used_item_ids": set(), "reader_invocations": 0,
             "partial_calls": 0, "no_memory_calls": 0, "fallback_calls": 0, "raw_source_reads": 0,
             "latent_steps": 0}
        for i in indices:
            rec = json.loads(self._row("q1", i))
            t = totals(t, rec["admitted_items"], rec["used_items"], reader_invocations=1, partial=rec["partial"],
                       no_memory=rec["memory_status"] == "no_memory", fallback=rec["fallback"],
                       latent_steps=2)
        return t

    def test_multi_hundred_row_replay_is_cumulative_and_truncates_the_tail(self) -> None:
        rows = [self._row("q1" if i % 3 else "other", i) for i in range(1, 301)]
        committed = b"".join(rows)
        self.receipts.write_bytes(committed + b'{"run_id":"q1","call_index":999')  # torn, uncommitted
        with mock.patch.object(mcp_orient, "_RECEIPT_SCAN_CHUNK", 7):  # many backward-scan chunks
            srv = self._server()
        mine = [i for i in range(1, 301) if i % 3]
        self.assertEqual(self.receipts.read_bytes(), committed)
        self.assertEqual(self._state(srv), (max(mine), self._expected(mine), 300, len(committed)))
        later = [self._row("q1", i) for i in range(301, 351)]  # another writer's batch of 50 rows
        with self.receipts.open("ab") as fh:
            fh.write(b"".join(later))
        self._sync(srv)
        self.assertEqual(srv._run_totals, self._expected(mine + list(range(301, 351))))  # never overwritten
        self.assertEqual((srv._call_index, srv._receipt_synced_lines), (350, 350))
        self.assertEqual(self._state(self._server()), self._state(srv))  # restart restores identically

    def test_mid_batch_corruption_leaves_all_four_fields_untouched(self) -> None:
        self.receipts.write_bytes(b"".join(self._row("q1", i) for i in range(1, 11)))
        srv = self._server()
        before = self._state(srv)
        with self.receipts.open("ab") as fh:
            fh.write(self._row("q1", 11) + b"{not json}\n" + self._row("q1", 12))
        with self.assertRaisesRegex(ValueError, "invalid receipt JSON"):
            self._sync(srv)
        self.assertEqual(self._state(srv), before)
        self.assertIs(srv._run_totals, before[1])

    def test_oversized_committed_line_fails_closed_on_replay_and_append(self) -> None:
        self.receipts.write_bytes(b"".join(self._row("q1", i) for i in range(1, 4)))
        srv = self._server()
        before, size = self._state(srv), self.receipts.stat().st_size
        with mock.patch.object(mcp_orient, "_MAX_RECEIPT_LINE_BYTES", 400):
            with self.receipts.open("ab") as fh:
                fh.write(self._row("other", 1, pad="p" * 500))
            with self.assertRaisesRegex(ValueError, "exceeds maximum size"):
                self._sync(srv)
            self.assertEqual(self._state(srv), before)
            with self.assertRaisesRegex(ValueError, "exceeds maximum size"):  # restart fails closed too
                self._server()
        self.receipts.write_bytes(self.receipts.read_bytes()[:size])
        self._sync(srv)
        with mock.patch.object(mcp_orient, "_MAX_RECEIPT_LINE_BYTES", 300):
            record = {"run_id": "other", "pad": ""}
            base = len(json.dumps(record, separators=(",", ":")).encode()) + 1
            with srv._receipt_lock, srv._receipt_append_txn():
                with self.assertRaisesRegex(ValueError, "receipt row exceeds 300 bytes"):
                    srv._append_receipt_row_locked({**record, "pad": "p" * (301 - base)})
                self.assertEqual(self.receipts.stat().st_size, size)  # nothing written
                srv._append_receipt_row_locked({**record, "pad": "p" * (300 - base)})  # exactly at the cap
            self.assertEqual(self.receipts.stat().st_size, size + 300)
            self.assertEqual(self._state(self._server())[2:], (4, size + 300))  # replay accepts it

    def test_tainted_tail_repair_is_bounded(self) -> None:
        from atlas.mcp_orient import _last_newline_end

        self.receipts.write_bytes(b"row\n" + b"x" * 10)
        with self.receipts.open("rb") as fh:
            self.assertEqual(_last_newline_end(fh, 4, 14), 4)  # a newline before start never counts
            self.assertEqual(_last_newline_end(fh, 0, 14), 4)
        self.receipts.write_bytes(b"".join(self._row("q1", i) for i in range(1, 4)))
        srv = self._server()
        size = self.receipts.stat().st_size
        with self.receipts.open("ab") as fh:
            fh.write(b"z" * 200_000)  # large newline-free tail: ours alone, truncated
        srv._receipt_tainted_offset = size
        with srv._receipt_lock, srv._receipt_file_lock():
            self.assertTrue(srv._repair_tainted_receipt_locked())
        self.assertEqual(self.receipts.stat().st_size, size)
        with self.receipts.open("ab") as fh:
            fh.write(self._row("q1", 4) + b"z" * 100_000)  # another writer's committed row is kept
        srv._receipt_tainted_offset = size
        with srv._receipt_lock, srv._receipt_file_lock():
            self.assertTrue(srv._repair_tainted_receipt_locked())
            srv._sync_receipts_locked(startup=False)
        self.assertEqual(srv._call_index, 4)
        srv._receipt_tainted_offset = srv._receipt_synced_offset
        with self.receipts.open("ab") as fh:
            fh.write(self._row("other", 9, pad="p" * 600))
        with mock.patch.object(mcp_orient, "_MAX_RECEIPT_LINE_BYTES", 400), srv._receipt_lock, \
                srv._receipt_file_lock(), self.assertRaisesRegex(ValueError, "exceeds maximum size"):
            srv._repair_tainted_receipt_locked()

    def test_successful_retry_records_invocations_and_total_backend_ms(self) -> None:
        import time as real_time

        srv = self._server()
        real = srv.backend.orient
        calls = {"n": 0}

        def racing(*a, **kw):
            out = real(*a, **kw)
            calls["n"] += 1
            if calls["n"] == 1:  # first attempt goes stale: a generation commits mid-query
                Atlas.load(self.dir, ENC).maintain(withdraw_sources=["c/gamma.md"], persist_dir=self.dir)
            return out

        ticks = iter([10.0, 10.3, 20.0, 20.5])  # attempt 1: 300 ms, accepted attempt 2: 500 ms

        class Clock:
            def __getattr__(self, name):
                return getattr(real_time, name)

            @staticmethod
            def perf_counter() -> float:
                return next(ticks)

        holder = threading.Thread(target=lambda: (srv._orient_lock.acquire(), real_time.sleep(0.2),
                                                  srv._orient_lock.release()))
        holder.start()
        real_time.sleep(0.05)  # queue wait behind another call is never timed
        with mock.patch.object(srv.backend, "orient", side_effect=racing), \
                mock.patch.object(mcp_orient, "time", Clock()):
            out = srv.call_orient({"query": "gamma walrus manifest", "k": 4})
        holder.join()
        self.assertFalse(out["isError"])
        (row,) = [json.loads(x) for x in self.receipts.read_bytes().splitlines()]
        self.assertNotIn("event", row)
        self.assertEqual(row["backend_invocations"], 2)
        self.assertAlmostEqual(row["backend_wall_ms"], 500.0, places=3)
        self.assertAlmostEqual(row["total_backend_ms"], 800.0, places=3)
        restarted = self._server()  # extra telemetry fields never disturb replay
        self.assertEqual((restarted._call_index, restarted._run_totals), (srv._call_index, srv._run_totals))

    def test_maintain_kv_model_refuses_colocated_bank_without_head(self) -> None:
        from atlas import __main__ as cli

        with tempfile.TemporaryDirectory() as tmp:
            idx = Path(tmp) / "idx"
            corpus = Path(tmp) / "corpus"
            corpus.mkdir()
            (corpus / "a.md").write_text("alpha co-located bank guard test\n", encoding="utf-8")
            Atlas.build_directory(corpus, ENC).save(idx)
            self.assertFalse((idx / "HEAD").exists())
            with mock.patch.object(cli, "_make_kv_reader") as mk_reader:
                with self.assertRaisesRegex(ValueError, "must differ from the Tier-1 KV bank directory"):
                    cli.main(["maintain", str(idx), "--kv-model", "mock", "--kv-dir", str(idx), "--withdraw", "a.md"])
            mk_reader.assert_not_called()
            self.assertFalse((idx / "HEAD").exists())
            self.assertFalse((idx / "tier1.json").exists())


class Commit3cRedactedLineHashTests(unittest.TestCase):
    """Line fingerprints hash v3-redacted bytes (version 2); secret paths keep none; legacy raw
    digests are never compared; a malformed sidecar fails closed."""

    SECRET_PATH = "keys/sk-abcDEF1234567890abcdef.txt"
    NOTES = "n/notes.md"

    def _notes(self, secret: bytes, line3: bytes = b"third notes line") -> bytes:
        return b"notes quokka header\napi_key = \"" + secret + b"\"\n" + line3 + b"\n"

    def _atlas(self) -> Atlas:
        srcs = _sources() + [(self.SECRET_PATH, b"leaked credential body\n"),
                             (self.NOTES, self._notes(b"ab3d4ef6ghij7k8l9m0n"))]
        return Atlas(AtlasSnapshot.build_from_sources(srcs, ENC), ENC)

    def test_secret_path_keeps_no_digests_or_edit_provenance(self) -> None:
        atlas = self._atlas()
        snap = atlas.snapshot
        self.assertNotIn(self.SECRET_PATH, snap._active_line_hashes)
        self.assertIn(self.SECRET_PATH, snap.source_census)  # internal custody only
        before = dict(snap.source_census[self.SECRET_PATH])
        atlas.maintain(add_or_edit_sources=[(self.SECRET_PATH, b"rotated credential body\nmore\n")])
        after = snap.source_census[self.SECRET_PATH]
        self.assertNotEqual(after["content_sha256"], before["content_sha256"])
        for key in ("last_content_change_v", "revision_count", "delta_status", "changed_line_intervals"):
            self.assertEqual(after[key], before[key], key)
        self.assertNotIn(self.SECRET_PATH, snap._active_line_hashes)
        with tempfile.TemporaryDirectory() as d:
            atlas.save(d)
            meta = _manifest(Path(d))
            self.assertEqual(meta["line_hash_version"], 2)
            self.assertNotIn(self.SECRET_PATH, meta["redacted_line_hash_sources"])
            self.assertIn(self.NOTES, meta["redacted_line_hash_sources"])

    def test_v2_only_withheld_path_keeps_no_digests_or_edit_history(self) -> None:
        """Commit 3c R2 P0: persistence applies the same v2 U v3 rule serving does."""
        from atlas import engine as engine_mod
        from atlas.chunk import is_secret_path_v3

        v2_only = "keys/İsk_live_abcdef123456/x.md"
        self.assertFalse(is_secret_path_v3(v2_only))  # precondition: only the v2 rule catches it
        self.assertTrue(engine_mod._is_public_secret_path(v2_only, 3))  # serving withholds it
        for tv in (2, 3):
            with self.subTest(tokenizer_version=tv):
                srcs = _sources() + [(v2_only, b"line one\nline two\nline three\n")]
                atlas = Atlas(AtlasSnapshot.build_from_sources(srcs, ENC, tokenizer_version=tv), ENC)
                snap = atlas.snapshot
                self.assertNotIn(v2_only, snap._active_line_hashes)
                before = dict(snap.source_census[v2_only])
                atlas.maintain(add_or_edit_sources=[(v2_only, b"line one\nline TWO EDITED\nline three\n")])
                after = snap.source_census[v2_only]
                self.assertNotEqual(after["content_sha256"], before["content_sha256"])
                for key in ("last_content_change_v", "revision_count", "delta_status", "changed_line_intervals"):
                    self.assertEqual(after[key], before[key], key)
                self.assertNotIn(v2_only, snap._active_line_hashes)
                with tempfile.TemporaryDirectory() as d:
                    atlas.save(d)
                    meta = _manifest(Path(d))
                    self.assertNotIn(v2_only, meta["redacted_line_hash_sources"])
                    entry = meta["source_census"][v2_only]
                    self.assertEqual((entry["revision_count"], entry["changed_line_intervals"]), (0, []))
                    self.assertNotIn(v2_only, AtlasSnapshot.load(d)._active_line_hashes)

    def test_secret_only_rotation_in_benign_file_emits_no_edit(self) -> None:
        atlas = self._atlas()
        snap = atlas.snapshot
        self.assertEqual(snap._active_line_hashes[self.NOTES],
                         snap_mod._redacted_line_hashes(self._notes(b"ab3d4ef6ghij7k8l9m0n")))
        before = dict(snap.source_census[self.NOTES])
        for replacement in (b"zz9y8x7w6v5u4t3s2r1q", b"zz9y8x7w6v5u4t3s2r1q_extra_longer_rotated_value_99"):
            atlas.maintain(add_or_edit_sources=[(self.NOTES, self._notes(replacement))])
            after = dict(snap.source_census[self.NOTES])
            self.assertNotEqual(after["content_sha256"], before["content_sha256"])
            for key in ("last_content_change_v", "revision_count", "delta_status", "changed_line_intervals"):
                self.assertEqual(after[key], before[key], key)
        v_before = snap.data_version
        atlas.maintain(add_or_edit_sources=[(self.NOTES, self._notes(b"zz9y8x7w6v5u4t3s2r1q", b"third EDITED"))])
        edited = snap.source_census[self.NOTES]
        self.assertEqual((edited["delta_status"], edited["changed_line_intervals"], edited["revision_count"]),
                         ("exact", ((3, 3),), 1))
        self.assertEqual(edited["last_content_change_v"], v_before + 1)

    def test_nul_bytes_inside_secret_never_split_the_redaction_digest(self) -> None:
        # The redactor's fill char is NUL, so a raw NUL inside or at the edge of a credential is
        # unmasked and splits one interval in two; the digest must not depend on it.
        base = snap_mod._redacted_line_hashes(self._notes(b"ab3d4ef6ghij7k8l9m0n"))
        for secret in (b"ab3d4ef6\x00hij7k8l9m0n", b"zz9y8x7w6\x00v5u4t3s2r1", b"\x00zz9y8x7w6v5u4t3s2r1",
                       b"zz9y8x7w6v5u4t3s2r1\x00", b"zz9\x00y8x7\x00\x00w6v5u4t3s2r1q_longer"):
            self.assertEqual(snap_mod._redacted_line_hashes(self._notes(secret)), base, secret)
        # A NUL outside any secret still counts as an edit.
        self.assertNotEqual(snap_mod._redacted_line_hashes(self._notes(b"ab3d4ef6ghij7k8l9m0n", b"third\x00line")),
                            base)
        atlas = self._atlas()
        snap = atlas.snapshot
        before = dict(snap.source_census[self.NOTES])
        atlas.maintain(add_or_edit_sources=[(self.NOTES, self._notes(b"ab3d4ef6\x00hij7k8l9m0n"))])
        after = dict(snap.source_census[self.NOTES])
        self.assertNotEqual(after["content_sha256"], before["content_sha256"])
        for key in ("last_content_change_v", "revision_count", "delta_status", "changed_line_intervals"):
            self.assertEqual(after[key], before[key], key)

    def test_legacy_raw_digests_report_unknown_and_resave_v2(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _build().save(d)
            _to_legacy_sidecar(d, None)  # an unversioned legacy manifest: raw v1 digests
            snap = AtlasSnapshot.load(d)
            self.assertEqual(snap._active_line_hashes, {})  # raw v1 digests are never compared
            atlas = Atlas(snap, ENC)
            atlas.maintain(add_or_edit_sources=[(
                "b/beta.md", b"beta zephyr routing\nsecond beta EDITED\nthird beta line\nfourth beta line\n")])
            b = snap.source_census["b/beta.md"]
            self.assertEqual((b["delta_status"], b["changed_line_intervals"]), ("unknown", ()))
            snap.save(d)
            meta = _manifest(d)
            self.assertEqual(meta["line_hash_version"], 2)
            self.assertEqual(meta["redacted_line_hash_sources"], ["b/beta.md"])  # unmarked v1 entries dropped
            self.assertNotIn("line_hash_sources", meta)
            again = Atlas(AtlasSnapshot.load(d), ENC)
            again.maintain(add_or_edit_sources=[(
                "b/beta.md", b"beta zephyr routing\nsecond beta EDITED\nthird beta CHANGED\nfourth beta line\n")])
            self.assertEqual(again.snapshot.source_census["b/beta.md"]["changed_line_intervals"], ((3, 3),))

    def test_legacy_secret_path_edit_history_never_resaved(self) -> None:
        """Commit 3c R1 P0: edit history a legacy manifest carries for a secret path is scrubbed on
        every resave (plain, and after an edit through the secret branch)."""
        keys = ("last_content_change_v", "revision_count", "delta_status", "changed_line_intervals")
        atlas = self._atlas()
        atlas.maintain(add_or_edit_sources=[(self.NOTES, self._notes(b"ab3d4ef6ghij7k8l9m0n", b"third EDITED"))])
        with tempfile.TemporaryDirectory() as td:
            legacy = Path(td) / "legacy"
            atlas.save(legacy)
            _to_legacy_sidecar(legacy, None)
            meta = _manifest(legacy)
            clean = {k: meta["source_census"][self.SECRET_PATH][k] for k in keys}
            meta["source_census"][self.SECRET_PATH].update(
                last_content_change_v=meta["data_version"], revision_count=3, delta_status="exact",
                changed_line_intervals=[[1, 1]])
            (legacy / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
            snap = AtlasSnapshot.load(legacy)
            self.assertEqual(snap.source_census[self.SECRET_PATH]["revision_count"], 3)  # history loaded
            plain = Path(td) / "plain"
            snap.save(plain)
            Atlas(snap, ENC).maintain(add_or_edit_sources=[(self.SECRET_PATH, b"rotated credential body\nmore\n")])
            edited = Path(td) / "edited"
            snap.save(edited)
            for d in (plain, edited):
                with self.subTest(resave=d.name):
                    meta = _manifest(d)
                    self.assertEqual({k: meta["source_census"][self.SECRET_PATH][k] for k in keys}, clean)
                    self.assertNotIn(self.SECRET_PATH, meta["redacted_line_hash_sources"])
                    self.assertEqual(meta["line_hash_version"], 2)

    def test_new_saves_isolate_redacted_digests_from_pre_3c_writers(self) -> None:
        """A3: redacted digests live under `redacted_line_hash_sources` + `redacted_line_hash_*.npy`, so a
        pre-3c writer (which knows only `line_hash_sources`) sees no sidecar and degrades to "unknown"
        instead of overwriting redacted digests with raw ones."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            atlas = _build()
            atlas.save(d)
            meta = _manifest(d)
            adir = d / meta["arrays_dir"]
            self.assertNotIn("line_hash_sources", meta)
            self.assertEqual(meta["line_hash_version"], 2)
            self.assertEqual(set(meta["redacted_line_hash_sources"]), set(atlas.snapshot._active_line_hashes))
            self.assertTrue(all((adir / n).is_file() for n in _REDACTED_SIDECAR))
            self.assertFalse(any((adir / n).exists() for n in _LEGACY_SIDECAR))
            self.assertEqual(AtlasSnapshot.load(d)._active_line_hashes, atlas.snapshot._active_line_hashes)

    def test_legacy_3c_redacted_sidecar_still_loads_and_resaves_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            atlas = _build()
            atlas.save(d)
            _to_legacy_sidecar(d, 2)  # exactly what a Commit 3c writer published
            snap = AtlasSnapshot.load(d)
            self.assertEqual(snap._active_line_hashes, atlas.snapshot._active_line_hashes)
            Atlas(snap, ENC).maintain(add_or_edit_sources=[(
                "b/beta.md", b"beta zephyr routing\nsecond beta EDITED\nthird beta line\nfourth beta line\n")])
            b = snap.source_census["b/beta.md"]
            self.assertEqual((b["delta_status"], b["changed_line_intervals"]), ("exact", ((2, 2),)))
            snap.save(d)
            meta = _manifest(d)
            self.assertNotIn("line_hash_sources", meta)
            self.assertIn("b/beta.md", meta["redacted_line_hash_sources"])
            self.assertEqual(AtlasSnapshot.load(d)._active_line_hashes, snap._active_line_hashes)

    def test_ambiguous_or_contradictory_sidecar_metadata_fails_closed(self) -> None:
        def both(m: dict) -> None:
            m["line_hash_sources"] = list(m["redacted_line_hash_sources"])

        for name, edit in (("both_keys", both), ("redacted_key_v1", lambda m: m.__setitem__("line_hash_version", 1))):
            with self.subTest(case=name), tempfile.TemporaryDirectory() as td:
                d = Path(td)
                _build().save(d)
                meta = _manifest(d)
                edit(meta)
                (d / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "redacted_line_hash_sources"):
                    AtlasSnapshot.load(d)

    def test_unsupported_line_hash_version_fails_closed_at_load(self) -> None:
        """Commit 3c R1 P1: only integer line_hash_version 1 or 2 loads; never re-stamped as 2."""
        for bad in (3, 99, 0, -1, "2", True, 2.0, None):
            with self.subTest(line_hash_version=bad), tempfile.TemporaryDirectory() as td:
                d = Path(td)
                _build().save(d)
                meta = _manifest(d)
                meta["line_hash_version"] = bad
                (d / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
                with self.assertRaises(ValueError):
                    AtlasSnapshot.load(d)

    def test_invalid_line_hash_version_fails_closed_at_load(self) -> None:
        for drop_sidecar in (False, True):
            for bad in (3, 0, -1, True, "2", 2.0, None):
                with self.subTest(drop_sidecar=drop_sidecar, version=bad), tempfile.TemporaryDirectory() as td:
                    d = Path(td)
                    _build().save(d)
                    meta = _manifest(d)
                    meta["line_hash_version"] = bad
                    if drop_sidecar:
                        meta.pop("redacted_line_hash_sources")
                    (d / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "line_hash_version"):
                        AtlasSnapshot.load(d)

    def test_malformed_sidecar_fails_closed(self) -> None:
        for layout in ("redacted", "legacy_3c"):
            with self.subTest(layout=layout):
                self._check_malformed_sidecar(layout)

    def _check_malformed_sidecar(self, layout: str) -> None:
        legacy = layout == "legacy_3c"
        off_name, dig_name = _LEGACY_SIDECAR if legacy else _REDACTED_SIDECAR
        src_key = "line_hash_sources" if legacy else "redacted_line_hash_sources"

        def arrays(d: Path) -> Path:
            return d / _manifest(d)["arrays_dir"]

        def edit_off(fn):
            def apply(d: Path) -> None:
                off = np.load(arrays(d) / off_name)
                np.save(arrays(d) / off_name, fn(off))
            return apply

        def edit_digests(fn):
            def apply(d: Path) -> None:
                dig = np.load(arrays(d) / dig_name)
                np.save(arrays(d) / dig_name, fn(dig))
            return apply

        def dup_sources(d: Path) -> None:
            meta = _manifest(d)
            meta[src_key][1] = meta[src_key][0]
            (d / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")

        def nonmonotonic(off: np.ndarray) -> np.ndarray:
            off = off.copy()
            off[1], off[2] = off[2], off[1]
            return off

        cases = {
            "duplicate_sources": dup_sources,
            "off_int32": edit_off(lambda o: o.astype(np.int32)),
            "off_shape": edit_off(lambda o: o[:-1]),
            "off_start": edit_off(lambda o: o + 1),
            "off_nonmonotonic": edit_off(nonmonotonic),
            "off_tail": edit_off(lambda o: np.concatenate([o[:-1], o[-1:] - 1])),
            "digests_dtype": edit_digests(lambda g: g.astype(np.int16)),
            "digests_width": edit_digests(lambda g: g[:, :8].copy()),
            "digests_1d": edit_digests(lambda g: g.reshape(-1)),
        }
        for name, tamper in cases.items():
            with self.subTest(tamper=name), tempfile.TemporaryDirectory() as td:
                d = Path(td)
                _build().save(d)
                if legacy:
                    _to_legacy_sidecar(d, 2)
                self.assertEqual(len(AtlasSnapshot.load(d)._active_line_hashes), len(_manifest(d)[src_key]))
                tamper(d)
                snap = AtlasSnapshot.load(d)
                with self.assertRaises(ValueError):
                    snap._active_line_hashes

    def test_missing_or_malformed_sidecar_metadata_fails_closed_at_load(self) -> None:
        """Commit 3c R3 P1: a redacted-version manifest without `line_hash_sources` never loads (its
        corrupt offsets would go unread and save would publish an empty, valid-looking sidecar)."""
        for legacy, key, off_name in ((False, "redacted_line_hash_sources", _REDACTED_SIDECAR[0]),
                                      (True, "line_hash_sources", _LEGACY_SIDECAR[0])):
            pattern = "redacted_line_hash_sources" if not legacy else r"(?<!redacted_)line_hash_sources"
            for name, edit in (("missing", lambda m, k=key: m.pop(k)),
                               ("not_list", lambda m, k=key: m.__setitem__(k, "a/alpha.md")),
                               ("non_str", lambda m, k=key: m.__setitem__(k, [1, 2]))):
                with self.subTest(layout=key, case=name), tempfile.TemporaryDirectory() as td:
                    d = Path(td)
                    _build().save(d)
                    if legacy:
                        _to_legacy_sidecar(d, 2)
                    adir = d / _manifest(d)["arrays_dir"]
                    np.save(adir / off_name, np.load(adir / off_name) + 7)  # corrupt offsets
                    meta = _manifest(d)
                    self.assertEqual(meta["line_hash_version"], 2)
                    edit(meta)
                    (d / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, pattern):
                        AtlasSnapshot.load(d)
                    with self.assertRaisesRegex(ValueError, pattern):
                        Atlas.load(d, ENC)

    def test_incomplete_sidecar_fails_closed_and_is_never_republished(self) -> None:
        """Commit 3c R2 P1: one sidecar file missing is corruption, not a pruned (empty) sidecar."""
        cases = [(False, m) for m in _REDACTED_SIDECAR] + [(True, m) for m in _LEGACY_SIDECAR]
        for legacy, missing in cases:
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as td, \
                    tempfile.TemporaryDirectory() as out:
                d = Path(td)
                _build().save(d)
                if legacy:
                    _to_legacy_sidecar(d, 2)
                (d / _manifest(d)["arrays_dir"] / missing).unlink()
                snap = AtlasSnapshot.load(d)
                with self.assertRaisesRegex(ValueError, "incomplete line-hash sidecar"):
                    snap._active_line_hashes
                with self.assertRaisesRegex(ValueError, "incomplete line-hash sidecar"):
                    Atlas(AtlasSnapshot.load(d), ENC).save(out)
                self.assertFalse((Path(out) / "manifest.json").exists())
                head = _manifest(d)["arrays_dir"]
                with self.assertRaisesRegex(ValueError, "incomplete line-hash sidecar"):
                    Atlas.load(d, ENC).maintain(
                        add_or_edit_sources=[("a/alpha.md", b"alpha EDITED\n")], persist_dir=d)
                self.assertEqual(_manifest(d)["arrays_dir"], head)  # nothing republished


class EncoderReuseProvenanceTests(unittest.TestCase):
    """CLI maintain with encoder reuse publishes exactly what it publishes without reuse: every column,
    pointer, binding, census entry and retirement; only lineage and generation names differ."""

    _VOLATILE = (
        "lineage_id", "arrays_dir", "retained_arrays", "superseded_dir", "retained_trash",
        "generation_owner_tokens",
    )

    @staticmethod
    def _write(root: Path, files: dict[str, bytes]) -> None:
        for p in sorted(root.rglob("*"), reverse=True):
            if p.is_file() and p.relative_to(root).as_posix() not in files:
                p.unlink()
        for rel, data in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(data)

    @staticmethod
    def _maintain(corpus: Path, idx: Path, lookup: bool) -> dict:
        buf = io.StringIO()
        with mock.patch.object(snap_mod, "_REUSE_LOOKUP", lookup), contextlib.redirect_stdout(buf):
            assert cli_mod.main(["maintain", str(corpus), "--index", str(idx), "--encoder", "hashing"]) == 0
        return json.loads(buf.getvalue())

    def _published(self, idx: Path) -> tuple[dict, dict[str, bytes]]:
        meta = json.loads((idx / "manifest.json").read_text(encoding="utf-8"))
        cols = {
            p.name: p.read_bytes() for p in sorted((idx / meta["arrays_dir"]).iterdir())
            if p.name != snap_mod._ARRAYS_OWNER_MARKER
        }
        return {k: v for k, v in meta.items() if k not in self._VOLATILE}, cols

    def test_cli_maintain_with_reuse_publishes_identical_generations(self) -> None:
        words = "ledger vault routing quota refund telemetry walrus beta gamma delta".split()

        def para(tag: str) -> str:
            h = hashlib.sha256(tag.encode()).digest()
            return " ".join(words[b % len(words)] for b in h) + f" [{tag}]"

        def doc(name: str, order) -> bytes:
            return "\n\n".join(para(f"{name}{i}") for i in order).encode()

        moved = [*range(20), 25, 26, 27, 28, 29, 20, 21, 22, 23, 24, 24, 99]  # moved + duplicated + new tail
        gens = [
            {"a.md": doc("a", range(30)), "b.md": doc("b", range(30)), "c/d.md": doc("d", range(20))},
            {"a.md": doc("a", moved), "b.md": doc("b", range(30)), "e.md": doc("d", range(20))},  # + a rename
            {"a.md": doc("a", range(30)), "c/d.md": doc("d", range(20)), "e.md": doc("d", range(20)) + b"\n\ntail"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            corpus = t / "corpus"
            corpus.mkdir()
            encoded: dict[bool, list[int]] = {True: [], False: []}
            orig = HashingEncoder.encode_units

            def counting(self_, texts, **kw):
                encoded[current].append(len(texts))
                return orig(self_, texts, **kw)

            with mock.patch.object(HashingEncoder, "encode_units", counting):
                for g, files in enumerate(gens):
                    self._write(corpus, files)
                    for current in (True, False):
                        out = self._maintain(corpus, t / f"idx_{current}", current)
                        self.assertTrue(out["saved"])
                    m_on, c_on = self._published(t / "idx_True")
                    m_off, c_off = self._published(t / "idx_False")
                    self.assertEqual(m_on, m_off, f"generation {g}")
                    self.assertEqual(sorted(c_on), sorted(c_off))
                    for name in c_on:
                        self.assertEqual(c_on[name], c_off[name], f"generation {g}: {name}")
                    self.assertIn("reuse_keys.npy", c_on)
                    self.assertEqual(m_on["reuse_keys"]["rows"], m_on["n_active"])
                    on, off = AtlasSnapshot.load(t / "idx_True"), AtlasSnapshot.load(t / "idx_False")
                    self.assertEqual([on._pointer_at(u).binding_sha256 for u in range(on._n)],
                                     [off._pointer_at(u).binding_sha256 for u in range(off._n)])
                    self.assertEqual(on.source_census, off.source_census)
                    self.assertEqual(on.retired_occurrences, off.retired_occurrences)
            self.assertEqual(encoded[True][0], encoded[False][0])  # first build: nothing to reuse
            self.assertLess(sum(encoded[True]), sum(encoded[False]))
            self.assertLess(encoded[True][1], encoded[False][1])

    def test_artifact_change_never_publishes_wrongly_keyed_vectors(self) -> None:
        """Same model id, swapped checkpoint (simulated: different vectors + fingerprint). Rows keyed under the
        old checkpoint must miss; rows keyed under the new one may hit; the published generation must equal a
        lookup-disabled twin column for column."""
        words = "ledger vault routing quota refund telemetry walrus beta gamma delta".split()

        def doc(name: str, order) -> bytes:
            return "\n\n".join(" ".join(words[b % 10] for b in hashlib.sha256(f"{name}{i}".encode()).digest())
                                 + f" [{name}{i}]" for i in order).encode()

        class Swapped(HashingEncoder):  # only to build B's vectors; the encoder used is an exact HashingEncoder
            def _embed_one(self, text: str) -> np.ndarray:
                v = super()._embed_one(text)
                return np.roll(v, 3)

        def make(tag: str) -> HashingEncoder:
            enc = HashingEncoder(dim=64)
            if tag == "B":
                enc._embed_one = Swapped(dim=64)._embed_one  # same model_id, different checkpoint behaviour
            enc.tag = tag
            return enc

        real_fp = snap_mod._encoder_fingerprint
        fingerprint = lambda enc: None if real_fp(enc) is None else f"{real_fp(enc)}:{getattr(enc, 'tag', 'A')}"  # noqa: E731
        counts: dict[bool, list[int]] = {True: [], False: []}

        def counted(enc: HashingEncoder, lookup: bool) -> HashingEncoder:
            orig = enc.encode_units
            enc.encode_units = lambda texts, **kw: (counts[lookup].append(len(texts)), orig(texts, **kw))[1]
            return enc

        src = {"x.md": doc("x", range(30)), "y.md": doc("y", range(30)), "z.md": doc("z", range(30))}
        steps = [
            ("B", {"x.md": doc("x", [*range(20), 99, *range(20, 30)])}),       # first B maintain: A keys all miss
            ("B", {"x.md": doc("x", [*range(20), 99, *range(20, 30), 98]),    # B-keyed rows of x may hit,
                   "y.md": doc("y", [*range(30), 97])}),                      # A-keyed rows of y must miss
        ]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(snap_mod, "_encoder_fingerprint", fingerprint):
            t = Path(tmp)
            snaps = {lk: AtlasSnapshot.build_from_sources(sorted(src.items()), make("A")) for lk in (True, False)}
            for i, (tag, edits) in enumerate(steps):
                for lk, snap in snaps.items():
                    with mock.patch.object(snap_mod, "_REUSE_LOOKUP", lk):
                        snap.maintain(add_or_edit_sources=sorted(edits.items()), encoder=counted(make(tag), lk))
                    snap.save(t / f"idx_{lk}")
                m_on, c_on = self._published(t / "idx_True")
                m_off, c_off = self._published(t / "idx_False")
                self.assertEqual(m_on, m_off, f"step {i}")
                self.assertEqual(c_on, c_off, f"step {i}")
            n_units = lambda data: len(snap_mod.chunk_bytes("_", data))  # noqa: E731
            x1, x2, y2 = (n_units(steps[0][1]["x.md"]), n_units(steps[1][1]["x.md"]), n_units(steps[1][1]["y.md"]))
            self.assertEqual(counts[True][0], x1)  # nothing keyed under B yet: every x unit re-encodes
            self.assertGreater(counts[True][1], y2)  # every y unit (A-keyed) re-encodes, plus x's new tail
            self.assertLess(counts[True][1], x2 + y2)  # ...while B-keyed x rows were reused
            self.assertEqual(counts[False], [x1, x2 + y2])


if __name__ == "__main__":
    unittest.main()
