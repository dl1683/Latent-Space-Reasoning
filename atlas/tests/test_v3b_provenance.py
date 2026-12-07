"""Track A V3b: active-only source provenance, empty-source census, durable commit fences."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from atlas import cli as cli_mod
from atlas import snapshot as snap_mod
from atlas.__main__ import main as atlas_main
from atlas.chunk import scan_directory_sources
from atlas.custody import Pin, Publication
from atlas.embed import HashingEncoder
from atlas.chunk import unique_sources
from atlas.engine import Atlas, _ensure_cartography, _merge_hot_intervals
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
        mcp = OrientServer(atlas, bitter_lesson=True, evidence_set=True, hybrid_bm25=True).call_orient(
            {"query": "gamma walrus manifest", "k": 4})
        self.assertNotIn("c/gamma.md", mcp["content"][0]["text"])
        with tempfile.TemporaryDirectory() as d:
            atlas.save(d)
            meta = _manifest(Path(d))
            for key in ("source_census", "retired_occurrences", "line_hash_sources"):
                self.assertNotIn("c/gamma.md", json.dumps(meta[key]))
            self.assertEqual(set(meta["line_hash_sources"]), set(snap.source_census))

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
        holders = {p.parent.name for p in self.dir.glob("arrays_*/line_hashes.npy")}
        # Superseded column sets stay whole (sidecar included) for their grace window.
        self.assertEqual(holders, {meta["arrays_dir"], *meta["retained_arrays"]})
        self.assertNotIn("c/gamma.md", meta["line_hash_sources"])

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
        # A rival's publication is never proof our swap did not land: reads stay fenced.
        self.assertTrue(self.atlas._publication._commit_fenced)
        self.assertTrue(self.atlas.refresh(self.dir))
        self.assertFalse(self.atlas._publication._commit_fenced)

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
        srv = OrientServer(writer, bitter_lesson=True, evidence_set=True, hybrid_bm25=True)
        items = srv.call_orient({"query": "alpha quokka ledger beta rewritten", "k": 4})[
            "structuredContent"]["pointers"]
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
                        "line_hash_sources"):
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
            real_read = Path.read_bytes

            def flaky(self_path: Path) -> bytes:
                if self_path.name == "mod.py":
                    raise PermissionError("locked")
                return real_read(self_path)

            with mock.patch.object(Path, "read_bytes", flaky):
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
            real_read = Path.read_bytes

            def flaky(self_path: Path) -> bytes:
                if self_path.name == "notes.md":
                    raise PermissionError("locked")
                return real_read(self_path)

            with mock.patch.object(Path, "read_bytes", flaky):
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
            atlas = Atlas(AtlasSnapshot.load(self.dir), _NoEncoder())
        else:
            atlas = Atlas.load(self.dir, ENC)
        return OrientServer(atlas, bitter_lesson=True, evidence_set=True, hybrid_bm25=True,
                            lexical_only=bm25_only, receipt_path=self.receipts, run_id="q1")

    def _sources_of(self, srv: OrientServer, query: str = "gamma walrus manifest") -> set[str]:
        out = srv.call_orient({"query": query, "k": 4})["structuredContent"]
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

    def test_double_churn_and_refresh_failure_discard_everything(self) -> None:
        srv = self._server()
        real = srv.backend.orient
        victims = iter(["c/gamma.md", "b/beta.md"])

        def churn(*a, **kw):
            out = real(*a, **kw)
            self._external_withdraw(next(victims))
            return out

        with mock.patch.object(srv.backend, "orient", side_effect=churn):
            out = srv.call_orient({"query": "gamma walrus manifest", "k": 4})
        self._assert_empty_partial(out)

        self._external_withdraw("a/alpha.md")
        with mock.patch.object(srv.atlas, "refresh", side_effect=OSError("boom")):
            out = srv.call_orient({"query": "gamma walrus manifest", "k": 4})
        self._assert_empty_partial(out)
        self.assertEqual(self._receipt_lines(), 0)

    def _assert_empty_partial(self, out: dict) -> None:
        sc = out["structuredContent"]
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
        kw = dict(evidence_set=True, hybrid_bm25=True, bitter_lesson=True)
        facts = OrientServer(atlas, **kw).call_orient({"query": "beta zephyr routing", "k": 3})
        items = facts["structuredContent"]["pointers"]
        self.assertTrue(all(item["lane"] in {"lex", "dense", "hybrid", "hop2"} for item in items))
        for item in items:
            if "q_overlap" in item:
                self.assertEqual(item["q_overlap"], 0)
        beta = next(item for item in items if item["source_id"] == "b/beta.md")
        self.assertEqual(beta["obs"], [1, atlas.snapshot.data_version])
        self.assertEqual(beta["edited_lines"], [[2, 2]])
        self.assertEqual(facts["structuredContent"]["snapshot"]["n_observed_sources"], 4)
        only = OrientServer(atlas, output_style="pointers_only", **kw).call_orient(
            {"query": "beta zephyr routing", "k": 3})["structuredContent"]["pointers"]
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
        self.assertTrue(atlas.refresh(self.dir))  # the rival's generation is adoptable
        self.assertFalse(atlas._publication.is_fenced)
        self.assertNotIn("a/alpha.md", atlas.snapshot.active_source_ids())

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
        self.assertTrue((self.dir / first / "line_hashes.npy").is_file())  # sidecar not unlinked
        self.assertIn(first, _manifest(self.dir)["retained_arrays"])
        self.assertEqual(pinned._active_line_hashes, expected)  # the pinned reader still materializes
        with mock.patch.object(snap_mod, "_ARRAYS_GRACE_S", 0.0):
            Atlas.load(self.dir, ENC).maintain(withdraw_sources=["a/alpha.md"], persist_dir=self.dir)
        self.assertFalse((self.dir / first).exists())  # expired set pruned whole, sidecar included
        self.assertEqual(len(list(self.dir.glob("arrays_*"))), 2)  # live + immediate predecessor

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
        srv = OrientServer(Atlas.load(self.dir, ENC), bitter_lesson=True, evidence_set=True, hybrid_bm25=True)
        for sid in ("c/gamma.md", "a/alpha.md"):
            Atlas.load(self.dir, ENC).maintain(withdraw_sources=[sid], persist_dir=self.dir)
        out = srv.call_orient({"query": "beta zephyr routing", "k": 4})["structuredContent"]
        self.assertEqual(out["snapshot"]["data_version"], 3)
        AtlasSnapshot.build_from_sources(_sources(), ENC).save(self.dir)  # fresh rebuild: e1.v1
        out = srv.call_orient({"query": "gamma walrus manifest", "k": 4})["structuredContent"]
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
        srv = OrientServer(Atlas.load(self.dir, ENC), bitter_lesson=True, evidence_set=True, hybrid_bm25=True)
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
        srv = OrientServer(Atlas.load(self.dir, ENC), bitter_lesson=True, evidence_set=True, hybrid_bm25=True)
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
        self.assertNotIn("line_hashes.npy", loaded)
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
        for d in (".blackboard", ".benchmarks", ".git", "src"):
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

    def test_every_directory_entrypoint_uses_the_canonical_scanner(self) -> None:
        root = Path(self.tmp.name) / "corpus"
        for rel, body in (("src/keep.md", b"walrus keep line\n"), (".git/hidden.md", b"walrus hidden\n"),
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
        tl = atlas.orient("beta zephyr routing", k=3, evidence_set=True, fusion_mode="tail_lift")
        self.assertTrue(tl.pointers)
        self.assertFalse({"hybrid", "lex"} & set(tl.pointer_lanes))  # dense-only tail_lift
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
        kw = dict(evidence_set=True, hybrid_bm25=True, bitter_lesson=True)
        items = OrientServer(_build(), **kw).call_orient({"query": "beta zephyr routing", "k": 3})[
            "structuredContent"]["pointers"]
        self.assertTrue(items)
        self.assertFalse(any("obs" in it or "edited_lines" in it for it in items))  # no obs:[1,1]

        def only(atlas: Atlas) -> dict:
            return OrientServer(atlas, output_style="pointers_only", **kw).call_orient(
                {"query": "beta zephyr routing", "k": 3})["structuredContent"]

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
        srv = OrientServer(atlas, bitter_lesson=True, evidence_set=True, hybrid_bm25=True)
        items = srv.call_orient({"query": "kumquat delta line EDIT", "k": 4})["structuredContent"]["pointers"]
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
        self.assertTrue(atlas.refresh(self.dir))
        self.assertFalse(atlas._publication.is_fenced)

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
            return DirectoryScan(s.sources, s.empty, s.excluded, list(errors))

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
        kw = dict(evidence_set=True, hybrid_bm25=True, bitter_lesson=True)
        srv = OrientServer(Atlas.load(self.dir, ENC), output_style="pointers_only", **kw)
        normal = srv.call_orient({"query": "beta zephyr routing", "k": 3})["structuredContent"]
        stale = srv._stale_generation_response()["structuredContent"]
        self.assertEqual(set(stale["snapshot"]), set(normal["snapshot"]))
        self.assertNotIn("generation_changed", stale["snapshot"])
        self.assertEqual(stale["pointers"], [])
        self.assertTrue(stale["snapshot"]["partial"])
        for key in ("epoch_id", "data_version", "n_sources", "n_units"):
            self.assertEqual(stale["snapshot"][key], normal["snapshot"][key])
        compact = OrientServer(Atlas.load(self.dir, ENC), **kw)._stale_generation_response()["structuredContent"]
        self.assertTrue(compact["snapshot"]["generation_changed"])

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
        if os.name == "nt":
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


if __name__ == "__main__":
    unittest.main()
