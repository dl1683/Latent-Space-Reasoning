"""Unit + Gate 2 Custody, Deletion Parity, Linearization, and CLI tests for Atlas M1."""
from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import contextlib
import gc
import hashlib
import json
import math
import os
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
import sys
import tempfile
import threading
from time import perf_counter
from typing import Any
import unittest
from unittest.mock import Mock, patch

import numpy as np

from atlas import (
    Atlas,
    AtlasSnapshot,
    HashingEncoder,
    chunk_bytes,
    mean_multivector_value,
)
from atlas.__main__ import main as cli_main
from atlas.chunk import DirectoryScan
from atlas.moments import MomentForest
from atlas.snapshot import SnapshotConflict, dequantize_multivec, effective_df_cap
from atlas.wsp import fit_shrinkage_whitener


def _corpus(n: int = 30) -> list[tuple[str, bytes]]:
    topics = ("ledger", "vault", "routing", "telemetry", "refund", "quota")
    return [
        (
            f"doc_{i:02d}.txt",
            (
                f"Record {i} covers {topics[i % 6]} subsystem beta_{i % 7} "
                f"with token tk_{i % 5}_{i % 3} and shared marker mk_{i % 4}."
            ).encode(),
        )
        for i in range(n)
    ]


def _view_digest(v: AtlasSnapshot) -> str:
    """Hash every field a frozen view exposes to orient()/save()."""
    h = hashlib.sha256()
    n = v._n
    m, s_, t_ = int(v._mv_off[n]), int(v._sig_off[n]), int(v._tok_off[n])
    for arr in (
        v._active[:n], v._X[:n], v._Zb[:n], v._p_src[:n], v._p_ver[:n], v._p_b0[:n],
        v._p_b1[:n], v._p_sha[:n], v._p_epoch[:n], v._p_dv[:n], v._mv_off[: n + 1],
        v._mvq[:m], v._mvs[:m], v._sig_off[: n + 1], v._sig_tid[:s_], v._sig_w[:s_],
        v._tok_off[: n + 1], v._tok_tid[:t_], v._adj_dst[:n], v._adj_w[:n], v._adj_len[:n],
        v.mu_epoch, v._live_x_sum,
    ):
        h.update(np.ascontiguousarray(arr).tobytes())
    n_vocab, n_src, n_ver = v._name_table_lens()
    h.update(repr((
        n, v._n_active, v.epoch_id, v.data_version, v.epoch_unit_count,
        sorted(v.idf_epoch.items()),
        sorted((t, sorted(pl.items())) for t, pl in v.postings.items()),
        sorted((u, sorted(r.items())) for u, r in v._delta_adj.items()),
        [sorted(v.get_row(u).items()) for u in range(n)],
        sorted((k, list(x)) for k, x in v.source_to_units.items()),
        v._vocab[:n_vocab], v._src_names[:n_src], v._ver_names[:n_ver],
        [p.to_dict() for p in v.pointers],
        sorted(v.active_ids),
    )).encode())
    return h.hexdigest()


def _moment_state(v: AtlasSnapshot):
    if v.moments is None:
        return None
    return {
        "blocks": {
            block_id: v.moments.block_state(block_id)
            for block_id in v.moments.block_ids
        },
        "paths": dict(v.moments._unit_paths),
        "contributions": dict(v.moments._unit_contributions),
    }


def _assert_moment_state(test: unittest.TestCase, snap: AtlasSnapshot, expected) -> None:
    actual = _moment_state(snap)
    test.assertEqual(actual["paths"], expected["paths"])
    test.assertEqual(actual["contributions"], expected["contributions"])
    test.assertEqual(set(actual["blocks"]), set(expected["blocks"]))
    for block_id, before in expected["blocks"].items():
        after = actual["blocks"][block_id]
        assert before is not None and after is not None
        np.testing.assert_array_equal(after[0], before[0])
        np.testing.assert_array_equal(after[1], before[1])
        test.assertEqual(after[2], before[2])


class TestChunkingAndCustody(unittest.TestCase):
    def test_chunk_bytes_exact_sha256_and_anchors(self) -> None:
        raw = (
            "Section 1: Overview of Atlas.\n\n"
            + ("Alpha beta gamma delta epsilon zeta. " * 25)
            + "\n\nSection 2: Code block\ndef foo_bar(x):\n    return x * 2\n"
            + ("NoSpacesAtAll" * 120)
        ).encode("utf-8")
        units = chunk_bytes("doc.txt", raw, min_bytes=200, max_bytes=600)
        self.assertGreaterEqual(len(units), 3)
        # Reconstruct exact coverage and verify every byte span sha256
        cursor = 0
        for u in units:
            self.assertEqual(u.byte_start, cursor)
            span = raw[u.byte_start : u.byte_end]
            self.assertEqual(u.sha256, hashlib.sha256(span).hexdigest())
            cursor = u.byte_end
        self.assertEqual(cursor, len(raw))

    def test_commit1b_fenced_orient_is_identity_free_and_never_reads_pin_payload(self) -> None:
        enc = HashingEncoder(dim=64)
        atlas = Atlas(AtlasSnapshot.build_from_sources(_corpus(3), enc), enc)
        atlas._publication.begin_commit()
        with patch("atlas.engine._ensure_cartography", side_effect=AssertionError("used fenced state")):
            fenced = atlas.orient("ledger vault", empty_seed_floor=0.0)
        self.assertTrue(fenced.partial)
        self.assertEqual((fenced.epoch_id, fenced.data_version), (0, 0))
        self.assertEqual(fenced.funnel.n_active_units, 0)
        self.assertEqual(fenced.active_source_count, 0)
        self.assertEqual(fenced.loaded_manifest_sha256, "")
        self.assertEqual(fenced.pointers, ())

        class ExplodingPin:
            @property
            def payload(self):
                raise AssertionError("abort read pin.payload")

        churn_read = SimpleNamespace(partial=True, fenced=False, value=None, pin=ExplodingPin())
        with patch.object(atlas._publication, "read", return_value=churn_read):
            churn = atlas.orient("ledger vault", empty_seed_floor=0.0)
        self.assertTrue(churn.partial)
        self.assertEqual((churn.epoch_id, churn.data_version), (0, 0))
        self.assertIn("changed during both pinned attempts", churn.orientation_text)

    def test_commit1b_build_directory_scan_error_precedes_snapshot_build(self) -> None:
        failed = DirectoryScan([("kept.md", b"must not build")], [], [], [("broken.md", "Permission denied")])
        with tempfile.TemporaryDirectory() as tmp, \
                patch("atlas.engine.scan_directory_sources", return_value=failed), \
                patch.object(AtlasSnapshot, "build_from_sources") as build:
            with self.assertRaisesRegex(OSError, "directory scan failed: broken.md: Permission denied"):
                Atlas.build_directory(tmp, encoder=HashingEncoder(dim=64))
            build.assert_not_called()

    def test_zero_overlap_two_hop_bridge_discovery(self) -> None:
        enc = HashingEncoder(dim=256, seed=11)
        sources = [
            (
                "zephyr_intro.md",
                b"Project Zephyr uses internal routing identifier codex_417_omega for all telemetry.",
            ),
            (
                "vault_map.md",
                b"Routing identifier codex_417_omega terminates exclusively inside the Frankfurt cold vault.",
            ),
        ]
        # Add 20 unrelated distractors
        for i in range(20):
            sources.append(
                (
                    f"noise_{i}.md",
                    f"Quarterly newsletter number {i} covering cafeteria menus and parking passes.".encode(),
                )
            )
        snap = AtlasSnapshot.build_from_sources(sources, enc)
        atlas = Atlas(snap, enc)

        # Query shares ZERO content words with vault_map.md!
        res = atlas.orient("What telemetry details belong to Project Zephyr?", k=8, transport_quota=4)
        src_ids = [p.source_id for p in res.pointers]
        self.assertIn("zephyr_intro.md", src_ids)
        self.assertIn("vault_map.md", src_ids)
        # Verify vault_map.md is surfaced and marked as a diffused bridge or direct hit
        self.assertGreater(res.funnel.selected_total, 0)
        self.assertGreater(res.sufficiency_score, 0.2)

    def test_gate2_withdrawal_no_revival_and_moment_parity(self) -> None:
        enc = HashingEncoder(dim=128, seed=77)
        sources = [
            (f"doc_{i:02d}.txt", f"Policy clause {i} governs subsystem alpha_{i % 5} with quota {100 + i}.".encode())
            for i in range(24)
        ]
        sources.append(("policy_v1.txt", b"Standard refund window is 30 days for all accounts."))
        snap = AtlasSnapshot.build_from_sources(sources, enc, moment_features=16, moment_leaf_size=8)
        atlas = Atlas(snap, enc)

        # Edit policy_v1 -> policy_v2 amendment, then withdraw policy_v1 and 6 docs
        atlas.maintain(
            add_or_edit_sources=[
                ("policy_v2.txt", b"Amendment: standard refund window is 14 days; enterprise remains 30 days.")
            ],
            withdraw_sources=["policy_v1.txt", "doc_00.txt", "doc_03.txt", "doc_07.txt", "doc_11.txt"],
        )
        # Withdraw policy_v2 too — policy_v1 must NOT auto-revive!
        rep = atlas.maintain(withdraw_sources=["policy_v2.txt"])
        self.assertNotIn("policy_v1.txt", atlas.snapshot.source_to_units)
        self.assertNotIn("policy_v2.txt", atlas.snapshot.source_to_units)
        self.assertEqual(rep.active_units, 20)

        # Orient must emit ZERO retired pointers across multiple queries
        for q in ("Standard refund window days", "Policy clause subsystem alpha_0", "quota 103"):
            res = atlas.orient(q, k=12, empty_seed_floor=0.0)
            for p in res.pointers:
                self.assertIn(p.unit_id, atlas.snapshot.active_ids)
                self.assertNotIn(
                    p.source_id,
                    {"policy_v1.txt", "policy_v2.txt", "doc_00.txt", "doc_03.txt", "doc_07.txt", "doc_11.txt"},
                )

        # Exact same-epoch moment parity vs fresh MomentForest built only from surviving units
        ref_forest = MomentForest(atlas.snapshot.moment_map, value_dim=atlas.snapshot.dim)
        for uid in sorted(atlas.snapshot.active_ids):
            val = mean_multivector_value(
                dequantize_multivec(atlas.snapshot._mv_q[uid], atlas.snapshot._mv_s[uid])
            )
            ref_forest.add(
                str(uid),
                atlas.snapshot._block_paths[uid],
                atlas.snapshot._z_epoch[uid],
                val,
            )

        q_vec = atlas.snapshot.center_vector(enc.encode_queries(["Policy clause subsystem alpha_2"])[0])
        s_inc = atlas.snapshot.moments.summary("root", q_vec)
        s_ref = ref_forest.summary("root", q_vec)
        self.assertLessEqual(float(np.linalg.norm(s_inc.value - s_ref.value)), 1e-10)
        self.assertLessEqual(abs(s_inc.mass - s_ref.mass), 1e-10)

    def test_gate2_persistence_restart_and_epoch_rotation(self) -> None:
        enc = HashingEncoder(dim=128, seed=99)
        sources = [
            (f"file_{i}.py", f"def handler_{i}(ctx):\n    return service_token_{i % 4}(ctx)\n".encode())
            for i in range(16)
        ]
        snap = AtlasSnapshot.build_from_sources(sources, enc, moment_features=12)
        atlas = Atlas(snap, enc)
        atlas.maintain(withdraw_sources=["file_0.py", "file_1.py"])

        q = "Which handler calls service_token_2?"
        before = atlas.orient(q, k=8)
        q_c = atlas.snapshot.center_vector(enc.encode_queries([q])[0])
        root_before = atlas.snapshot.moments.summary("root", q_c).value

        with tempfile.TemporaryDirectory() as td:
            atlas.save(td)
            reloaded = Atlas.load(td, encoder=enc)
            after = reloaded.orient(q, k=8)
            root_after = reloaded.snapshot.moments.summary("root", q_c).value

        self.assertEqual([p.unit_id for p in before.pointers], [p.unit_id for p in after.pointers])
        self.assertEqual(reloaded.snapshot.active_ids, atlas.snapshot.active_ids)
        # fp16 round-trip on saved z_epoch gives tiny numeric difference well below 1e-3
        self.assertLessEqual(float(np.linalg.norm(root_before - root_after)), 5e-3)

        # Epoch rotation bumps epoch_id cleanly and preserves surviving active sources
        rot = reloaded.maintain(rotate_epoch=True)
        self.assertEqual(rot.epoch_id, 2)
        self.assertEqual(rot.active_units, 14)
        self.assertEqual(rot.deletion_ratio, 0.0)

    def test_atomic_linearization_aborts_stale_emission_on_withdrawal(self) -> None:
        enc = HashingEncoder(dim=128, seed=5)
        sources = [
            ("secret.txt", b"Hyperion launch code omega_delta_991 stored here."),
            ("public.txt", b"Public launch calendar and observatory schedule."),
        ]
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc), enc)

        orig_once = atlas._orient_once
        triggered = {"done": False}

        def racy_once(*args, **kwargs):
            res = orig_once(*args, **kwargs)
            if not triggered["done"]:
                triggered["done"] = True
                # Simulate withdrawal committing while orient() was in flight!
                atlas.maintain(withdraw_sources=["secret.txt"])
            return res

        atlas._orient_once = racy_once  # type: ignore[method-assign]
        out = atlas.orient("Hyperion launch code omega_delta_991", k=4, empty_seed_floor=0.0)
        # Linearization must have aborted stale emission and retried on new head
        self.assertTrue(triggered["done"])
        self.assertNotIn("secret.txt", [p.source_id for p in out.pointers])

    def test_hidden_bridge_change_retries_even_when_target_pointer_stays_live(self) -> None:
        enc = HashingEncoder(dim=128, seed=15)
        atlas = Atlas(
            AtlasSnapshot.build_from_sources(
                [
                    ("bridge.txt", b"An unreturned bridge links the query region to the target."),
                    ("target.txt", b"The target remains live after its hidden bridge is removed."),
                    ("other.txt", b"Unrelated material about gardening and recipes."),
                ],
                enc,
            ),
            enc,
        )
        orig_once = atlas._orient_once
        calls = 0
        target_uid = next(
            uid for uid, pointer in atlas._publication.head().payload.pointers.items()
            if pointer.source_id == "target.txt"
        )

        def hidden_bridge_once(query, q_raw, state, **kwargs):
            nonlocal calls
            res = orig_once(query, q_raw, state, **kwargs)
            target = state.pointers[target_uid]
            if calls == 0:
                calls += 1
                # The bridge determines this live target, though the bridge itself
                # is absent from the emitted pointer list.
                res = replace(
                    res,
                    orientation_text="stale route selected this target through bridge.txt",
                    pointers=(target,),
                    pointer_roles=("bridge",),
                    pointer_scores=(0.5,),
                )
                atlas.maintain(withdraw_sources=["bridge.txt"])
            else:
                calls += 1
                res = replace(
                    res,
                    orientation_text="current route after bridge.txt withdrawal",
                    pointers=(target,),
                    pointer_roles=("direct",),
                    pointer_scores=(0.5,),
                )
            return res

        atlas._orient_once = hidden_bridge_once  # type: ignore[method-assign]
        out = atlas.orient("query about the target", empty_seed_floor=0.0)
        self.assertEqual(calls, 2)
        self.assertEqual([p.source_id for p in out.pointers], ["target.txt"])
        self.assertIn("current route", out.orientation_text)
        self.assertNotIn("stale route", out.orientation_text)
        self.assertIn(target_uid, atlas.snapshot.active_ids)

    def test_second_manifest_change_abstains_without_reader_or_session_side_effects(self) -> None:
        enc = HashingEncoder(dim=96, seed=25)
        reader_calls: list[str] = []

        def reader(query, result):
            reader_calls.append(query)
            return result.orientation_text

        atlas = Atlas(
            AtlasSnapshot.build_from_sources(
                [("base.txt", b"Orchid planning records connect alpha and beta." * 12)], enc
            ),
            enc,
            reader_fn=reader,
        )
        orig_once = atlas._orient_once
        calls = 0

        def churn_after_read(*args, **kwargs):
            nonlocal calls
            result = orig_once(*args, **kwargs)
            calls += 1
            content = (f"Revision {calls} adds a new planning detail. " * 12).encode()
            atlas.maintain(add_or_edit_sources=[(f"revision_{calls}.txt", content)])
            return result

        atlas._orient_once = churn_after_read  # type: ignore[method-assign]
        out = atlas.orient(
            "Orchid planning alpha beta", session_id="retry-check", empty_seed_floor=0.0
        )
        self.assertEqual(calls, 2)
        self.assertTrue(out.partial)
        self.assertEqual(out.pointers, ())
        self.assertIn("ORIENTATION_ABORTED", out.orientation_text)
        self.assertEqual(reader_calls, [])
        self.assertNotIn("retry-check", atlas._sessions)

        atlas._orient_once = orig_once  # type: ignore[method-assign]
        recovered = atlas.orient(
            "Orchid planning alpha beta", session_id="retry-check", empty_seed_floor=0.0
        )
        self.assertIn("new spans", recovered.orientation_text)
        self.assertEqual(reader_calls, ["Orchid planning alpha beta"])

    def test_empty_seed_abstention_and_session_novelty(self) -> None:
        enc = HashingEncoder(dim=64, seed=3)
        sources = [("a.txt", b"Banana smoothie recipe with oats and honey.")]
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc), enc)
        abstain = atlas.orient("quantum chromodynamics gauge boson", empty_seed_floor=0.95)
        self.assertEqual(abstain.pointers, ())
        self.assertEqual(abstain.sufficiency_score, 0.0)
        self.assertIn("INSUFFICIENT_SIGNAL", abstain.orientation_text)

        r1 = atlas.orient("banana oats honey", session_id="s1", empty_seed_floor=0.0)
        r2 = atlas.orient("banana oats honey", session_id="s1", empty_seed_floor=0.0)
        self.assertIn("1/1 new spans", r1.orientation_text)
        self.assertIn("0/1 new spans", r2.orientation_text)

    def test_cli_add_directory_ids_are_relative_to_the_explicit_root(self) -> None:
        sha = lambda raw: hashlib.sha256(raw).hexdigest()  # noqa: E731
        with tempfile.TemporaryDirectory() as td:
            corpus, out = Path(td) / "corpus", Path(td) / "idx"
            sub = corpus / "sub"
            sub.mkdir(parents=True)
            top, nested, empty_top = b"Top level alpha notes.\n", b"Nested beta notes.\n", b"Top level gamma notes.\n"
            (corpus / "a.md").write_bytes(top)
            (corpus / "e.md").write_bytes(empty_top)
            self.assertEqual(cli_main(["build", str(corpus), "--out", str(out), "--encoder", "hash"]), 0)

            def census() -> dict[str, str]:
                snap = AtlasSnapshot.load(out)
                return {sid: snap.source_census[sid]["content_sha256"] for sid in snap.active_source_ids()}

            (sub / "a.md").write_bytes(nested)
            (sub / "e.md").write_bytes(b"")
            add_sub = ["maintain", str(out), "--root", str(corpus), "--add", str(sub)]
            self.assertEqual(cli_main(add_sub), 0)
            want = {"a.md": sha(top), "e.md": sha(empty_top), "sub/a.md": sha(nested), "sub/e.md": sha(b"")}
            self.assertEqual(census(), want)
            edited = b"Nested beta notes, revised.\n"
            (sub / "a.md").write_bytes(edited)
            self.assertEqual(cli_main(add_sub), 0)  # an edit replaces the nested record only
            want["sub/a.md"] = sha(edited)
            self.assertEqual(census(), want)
            # The base itself adds no prefix.
            self.assertEqual(cli_main(["maintain", str(out), "--root", str(corpus), "--add", str(corpus)]), 0)
            self.assertEqual(census(), want)

    def test_add_directory_reports_skipped_containers_under_their_rooted_ids(self) -> None:
        from atlas.__main__ import _classify_add_targets, _read_add_targets

        with tempfile.TemporaryDirectory() as td:
            corpus = Path(td).resolve() / "corpus"
            sub = corpus / "sub"
            sub.mkdir(parents=True)
            (sub / "x.pdf").write_bytes(b"%PDF-1.4\n\x00\x01\x02")
            stats: dict = {}
            targets = _classify_add_targets([sub], corpus, ())
            self.assertEqual(_read_add_targets(targets, corpus, (), (), scan_stats=stats), ([], []))
            self.assertEqual(list(stats["excluded_containers"].values()), ["sub/x.pdf"])

    def test_cli_add_directory_scan_error_refuses_publication(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corpus, out = Path(td) / "corpus", Path(td) / "idx"
            sub = corpus / "sub"
            sub.mkdir(parents=True)
            (corpus / "a.md").write_bytes(b"Top level alpha notes.\n")
            self.assertEqual(cli_main(["build", str(corpus), "--out", str(out), "--encoder", "hash"]), 0)
            before = (out / "manifest.json").read_bytes()
            failed = DirectoryScan([("kept.md", b"must not publish")], [], [], [("broken.md", "Permission denied")])
            with patch("atlas.__main__.scan_directory_sources", return_value=failed):
                with self.assertRaisesRegex(SystemExit, "directory scan failed: sub/broken.md: Permission denied"):
                    cli_main(["maintain", str(out), "--root", str(corpus), "--add", str(sub)])
            self.assertEqual((out / "manifest.json").read_bytes(), before)

    def _add_fixture(self, td: str) -> tuple[Path, Path, bytes]:
        """An index over `corpus/a.md` and `corpus/e.md`: (corpus, index, manifest bytes)."""
        corpus, out = Path(td).resolve() / "corpus", Path(td).resolve() / "idx"
        (corpus / "sub").mkdir(parents=True)
        (corpus / "a.md").write_bytes(b"Top level alpha notes.\n")
        (corpus / "e.md").write_bytes(b"Top level gamma notes.\n")
        self.assertEqual(cli_main(["build", str(corpus), "--out", str(out), "--encoder", "hash"]), 0)
        (corpus / "sub" / "a.md").write_bytes(b"Nested beta notes.\n")
        return corpus, out, (out / "manifest.json").read_bytes()

    def _assert_add_refused(self, out: Path, before: bytes, pattern: str, *argv: str | Path) -> None:
        with self.assertRaisesRegex(SystemExit, pattern) as caught:
            cli_main(["maintain", str(out), *map(str, argv)])
        self.assertIsInstance(caught.exception.code, str)  # a printed message and exit status 1
        self.assertEqual((out / "manifest.json").read_bytes(), before)

    def test_cli_add_outside_the_explicit_root_is_refused_before_scanning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corpus, out, before = self._add_fixture(td)
            outside = Path(td).resolve() / "other" / "sub"
            sibling = Path(td).resolve() / "corpus2"  # shares a name prefix, not a parent
            for d in (outside, sibling):
                d.mkdir(parents=True)
                (d / "a.md").write_bytes(b"Foreign notes.\n")
                (d / "e.md").write_bytes(b"")
            with patch("atlas.__main__.scan_directory_sources") as scan, \
                    patch("atlas.__main__._read_direct_add") as read:
                for target in (outside, sibling, outside / "a.md", outside / "e.md", corpus.parent / "other"):
                    with self.subTest(target=target):
                        self._assert_add_refused(out, before, "outside --root", "--root", corpus, "--add", target)
                with self.subTest("valid target first"):
                    self._assert_add_refused(out, before, "outside --root", "--root", corpus,
                                             "--add", corpus / "sub", "--add", outside)
                scan.assert_not_called()
                read.assert_not_called()
            # Without --root, a directory remains its own root.
            (outside / "a.md").rename(outside / "b.md")
            (outside / "e.md").unlink()
            self.assertEqual(cli_main(["maintain", str(out), "--add", str(outside)]), 0)
            self.assertEqual(AtlasSnapshot.load(out).active_source_ids(), {"a.md", "e.md", "b.md"})

    def test_cli_sync_with_an_invalid_add_is_refused_before_scanning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corpus, out, before = self._add_fixture(td)
            outside = Path(td).resolve() / "other"
            outside.mkdir()
            (outside / "a.md").write_bytes(b"Foreign notes.\n")
            with patch("atlas.__main__.scan_directory_sources") as scan, \
                    patch("atlas.__main__._read_direct_add") as read:
                self._assert_add_refused(out, before, "outside --root", "--sync", corpus, "--root", corpus,
                                         "--add", corpus / "a.md", "--add", outside)
                scan.assert_not_called()
                read.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "Windows path spellings")
    def test_cli_add_root_containment_across_windows_path_spellings(self) -> None:
        import atlas.__main__ as main_mod

        ext = "\\\\?\\"
        with tempfile.TemporaryDirectory() as td:
            corpus, out, before = self._add_fixture(td)
            outside = Path(td).resolve() / "other" / "sub"
            outside.mkdir(parents=True)
            (outside / "a.md").write_bytes(b"Foreign notes.\n")
            for root, target in ((f"{ext}{corpus}", outside), (corpus, f"{ext}{outside}"),
                                 (str(corpus).upper(), str(outside).upper()), (f"{ext}{corpus}", f"{ext}{outside}")):
                with self.subTest(root=root, target=target):
                    self._assert_add_refused(out, before, "outside --root", "--root", root, "--add", target)
            # A canonical path differing from the root only by case is another directory (NTFS directories
            # can be case-sensitive), although `Path` comparisons would fold the two together.
            case_only = corpus.with_name("CORPUS") / "sub"
            with patch.object(main_mod, "_validated_target", return_value=case_only):
                self._assert_add_refused(out, before, "outside --root", "--root", corpus, "--add", corpus / "sub")
            # Equivalent spellings of a contained target keep its root-relative id.
            top = AtlasSnapshot.load(out).source_census["a.md"]["content_sha256"]
            for i, (root, target) in enumerate(((f"{ext}{corpus}", corpus / "sub"), (corpus, f"{ext}{corpus / 'sub'}"),
                                                (str(corpus).upper(), corpus / "sub"))):
                with self.subTest(root=root, target=target):
                    raw = f"Nested beta notes, revision {i}.\n".encode()
                    (corpus / "sub" / "a.md").write_bytes(raw)
                    self.assertEqual(cli_main(["maintain", str(out), "--root", str(root), "--add", str(target)]), 0)
                    snap = AtlasSnapshot.load(out)
                    self.assertEqual(snap.active_source_ids(), {"a.md", "e.md", "sub/a.md"})
                    self.assertEqual(snap.source_census["a.md"]["content_sha256"], top)
                    self.assertEqual(snap.source_census["sub/a.md"]["content_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(cli_main(["maintain", str(out), "--root", f"{ext}{corpus}", "--add", str(corpus)]), 0)
            self.assertEqual(AtlasSnapshot.load(out).active_source_ids(), {"a.md", "e.md", "sub/a.md"})

    def test_cli_add_missing_target_never_publishes_the_valid_ones(self) -> None:
        import atlas.__main__ as main_mod

        real = main_mod._validated_target
        with tempfile.TemporaryDirectory() as td:
            corpus, out, before = self._add_fixture(td)
            valid, missing = corpus / "sub", corpus / "gone"

            def vanish(p, protected, what):  # the directory is removed right after its path was validated
                rp = real(p, protected, what)
                if rp.name == "gone":
                    rp.rmdir()
                return rp

            for rooted in ([], ["--root", corpus]):
                for order in ((valid, missing), (missing, valid)):
                    adds = [arg for target in order for arg in ("--add", target)]
                    with self.subTest(rooted=bool(rooted), first=order[0].name):
                        self._assert_add_refused(out, before, "cannot read .*gone", *rooted, *adds)
                        missing.mkdir()
                        with patch.object(main_mod, "_validated_target", vanish):
                            self._assert_add_refused(out, before, "cannot read .*gone", *rooted, *adds)
                with self.subTest("unclassifiable", rooted=bool(rooted)), \
                        patch.object(main_mod.stat, "S_ISREG", return_value=False):
                    self._assert_add_refused(out, before, "neither a directory nor a regular file",
                                             *rooted, "--add", valid, "--add", corpus / "a.md")

    def test_cli_add_overlapping_targets_exit_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corpus, out, before = self._add_fixture(td)
            self._assert_add_refused(out, before, r"repeated source_id\(s\) \['sub/a.md'\]",
                                     "--root", corpus, "--add", corpus, "--add", corpus / "sub")

    def test_from_directory_refuses_a_destination_redirected_to_another_index(self) -> None:
        enc, real_save = HashingEncoder(dim=64), AtlasSnapshot.save
        with tempfile.TemporaryDirectory() as td:
            corpus, out, victim = (Path(td).resolve() / name for name in ("corpus", "idx", "victim"))
            corpus.mkdir()
            (corpus / "mine.md").write_bytes(b"Redirected writer notes.\n")
            AtlasSnapshot.build_from_sources([("victim.md", b"Unrelated index notes.\n")], enc).save(victim)
            before = {p.name for p in victim.iterdir()}, (victim / "manifest.json").read_bytes()

            def redirected_save(snap, directory, **kwargs):  # after the scan and maintain(), before publication
                if os.name == "nt":
                    import _winapi

                    _winapi.CreateJunction(str(victim), str(out))
                else:
                    os.symlink(victim, out, target_is_directory=True)
                return real_save(snap, directory, **kwargs)

            with patch.object(AtlasSnapshot, "save", redirected_save):
                with self.assertRaisesRegex(SnapshotConflict, "no longer resolves to the pinned destination"):
                    Atlas.from_directory(corpus, encoder=enc, atlas_dir=out)
            self.assertEqual(({p.name for p in victim.iterdir()}, (victim / "manifest.json").read_bytes()), before)
            self.assertEqual(AtlasSnapshot.load(victim).active_source_ids(), {"victim.md"})
            os.rmdir(out) if os.name == "nt" else os.unlink(out)
            # An undisturbed first publication serves the digest of the manifest it committed.
            atlas = Atlas.from_directory(corpus, encoder=enc, atlas_dir=out)
            digest = hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest()
            self.assertEqual(atlas.head().payload.loaded_manifest_sha256, digest)

    def test_from_directory_never_overwrites_a_concurrent_first_publication(self) -> None:
        import atlas.engine as engine_mod

        real_scan, enc = engine_mod.scan_directory_sources, HashingEncoder(dim=64)
        with tempfile.TemporaryDirectory() as td:
            corpus, out = Path(td) / "corpus", Path(td) / "idx"
            corpus.mkdir()
            (corpus / "mine.md").write_bytes(b"Losing writer notes.\n")
            published: list[bytes] = []

            def racing_scan(*args, **kwargs):  # a peer publishes after the absence check, before our save
                rival = AtlasSnapshot.build_from_sources([("rival.md", b"Winning writer notes.\n")], enc)
                rival.save(out)
                published.append((out / "manifest.json").read_bytes())
                return real_scan(*args, **kwargs)

            with patch.object(engine_mod, "scan_directory_sources", racing_scan):
                with self.assertRaisesRegex(SnapshotConflict, "created concurrently by another writer"):
                    Atlas.from_directory(corpus, encoder=enc, atlas_dir=out)
            self.assertEqual([(out / "manifest.json").read_bytes()], published)
            self.assertEqual(AtlasSnapshot.load(out).active_source_ids(), {"rival.md"})
            alone = Path(td) / "alone"  # uncontended first publication, then ordinary re-saves, still work
            atlas = Atlas.from_directory(corpus, encoder=enc, atlas_dir=alone)
            atlas.save(alone)
            self.assertEqual(AtlasSnapshot.load(alone).active_source_ids(), {"mine.md"})

    def test_cli_build_orient_maintain_info(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corpus = Path(td) / "corpus"
            corpus.mkdir()
            (corpus / "alpha.py").write_text("def build_atlas_graph():\n    return sparse_bridge_42()\n")
            (corpus / "beta.py").write_text("def sparse_bridge_42():\n    return 'verified'\n")
            out = Path(td) / "atlas_idx"

            self.assertEqual(cli_main(["build", str(corpus), "--out", str(out), "--encoder", "hash"]), 0)
            self.assertEqual(cli_main(["info", str(out)]), 0)
            self.assertEqual(cli_main(["orient", str(out), "build_atlas_graph", "--json"]), 0)
            self.assertEqual(cli_main(["maintain", str(out), "--withdraw", "beta.py"]), 0)
            meta = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["data_version"], 2)


class TestPublishedPinCustody(unittest.TestCase):
    def test_concurrent_readers_and_writer_emit_zero_retired_pointers(self) -> None:
        enc = HashingEncoder(dim=96, seed=23)
        corpus = _corpus(40)
        atlas = Atlas(AtlasSnapshot.build_from_sources(corpus, enc, moment_features=8), enc)
        init_state = atlas.head().payload
        history = {(init_state.epoch_id, init_state.data_version): init_state}
        done = threading.Event()
        results: list[list] = [[] for _ in range(4)]
        errors: list[BaseException] = []
        queries = ("ledger beta_1", "vault tk_2_1", "routing marker mk_3", "refund quota beta_5")

        def writer() -> None:
            try:
                for it in range(120):
                    src, data = corpus[(it // 2) % len(corpus)]
                    if it % 2 == 0:
                        atlas.maintain(withdraw_sources=[src])
                    else:
                        atlas.maintain(
                            add_or_edit_sources=[(src, data + f" rev {it}".encode())],
                            rotate_epoch=(it % 40 == 39),
                            enrich=(it % 37 == 36),
                        )
                    st = atlas.head().payload
                    history[(st.epoch_id, st.data_version)] = st
            except BaseException as e:  # pragma: no cover - surfaced below
                errors.append(e)
            finally:
                done.set()

        def reader(slot: int) -> None:
            try:
                i = 0
                while not done.is_set() or i < 5:
                    r = atlas.orient(queries[(slot + i) % 4], k=8, empty_seed_floor=0.0)
                    results[slot].append(r)
                    i += 1
            except BaseException as e:  # pragma: no cover - surfaced below
                errors.append(e)

        old_iv = sys.getswitchinterval()
        sys.setswitchinterval(1e-5)
        try:
            threads = [threading.Thread(target=reader, args=(s,)) for s in range(4)]
            threads.append(threading.Thread(target=writer))
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=300)
        finally:
            sys.setswitchinterval(old_iv)
        self.assertEqual(errors, [])
        self.assertEqual(len(history), 121)

        retired = 0
        n_results = 0
        for slot in results:
            for r in slot:
                n_results += 1
                if not r.pointers:
                    continue
                st = history[(r.epoch_id, r.data_version)]
                for p in r.pointers:
                    retired += p.unit_id not in st.active_set
                    self.assertEqual(st.pointers[p.unit_id], p)
        self.assertGreater(n_results, 20)
        self.assertGreater(len({(r.epoch_id, r.data_version) for slot in results for r in slot}), 5)
        self.assertTrue(any(r.pointers for slot in results for r in slot))
        self.assertEqual(retired, 0)

    def test_frozen_pin_bit_identical_across_maintain(self) -> None:
        enc = HashingEncoder(dim=96, seed=24)
        snap = AtlasSnapshot.build_from_sources(
            _corpus(), enc, moment_features=8, moment_leaf_size=4
        )
        view = snap.freeze()
        d0 = _view_digest(view)
        q = view.center_vector(enc.encode_queries(["ledger vault beta_2"])[0])
        m0 = view.moments.summary("root", q).value.copy()
        live_m0 = snap.moments.summary("root", q).value
        self.assertLessEqual(float(np.max(np.abs(m0 - live_m0))), 1e-10)

        snap.maintain(
            add_or_edit_sources=[
                ("doc_01.txt", b"Rewritten ledger record."),
                ("new.txt", b"Novel zz_term vault."),
            ],
            withdraw_sources=["doc_02.txt", "doc_05.txt"],
            encoder=enc,
        )
        self.assertEqual(_view_digest(view), d0)
        snap._delta_limit = lambda: 0  # type: ignore[method-assign]  # force delta->base folds
        snap.maintain(add_or_edit_sources=[("new2.txt", b"Another vault ledger mk_1.")], encoder=enc)
        self.assertEqual(_view_digest(view), d0)
        snap.maintain(enrich=True)
        self.assertEqual(_view_digest(view), d0)
        snap.maintain(rotate_epoch=True)
        self.assertEqual(_view_digest(view), d0)
        self.assertNotEqual(_view_digest(snap.freeze()), d0)
        self.assertTrue(np.array_equal(view.moments.summary("root", q).value, m0))
        with self.assertRaises(TypeError):
            view.maintain(withdraw_sources=["doc_03.txt"])
        self.assertIs(view.freeze(), view)

    def test_rotate_plus_add_publishes_single_successor(self) -> None:
        enc = HashingEncoder(dim=96, seed=25)
        atlas = Atlas(AtlasSnapshot.build_from_sources(_corpus(), enc), enc)
        for kwargs in (
            dict(add_or_edit_sources=[("r1.txt", b"Rotation ledger record.")], rotate_epoch=True),
            dict(withdraw_sources=["doc_04.txt"], enrich=True, rotate_epoch=True),
            dict(rotate_epoch=True),
            dict(add_or_edit_sources=[("r2.txt", b"Plain add.")]),
        ):
            before = atlas.head()
            rep = atlas.maintain(**kwargs)
            after = atlas.head()
            exp_epoch = before.epoch + (1 if kwargs.get("rotate_epoch") else 0)
            self.assertEqual((after.epoch, after.version), (exp_epoch, before.version + 1))
            self.assertEqual((rep.epoch_id, rep.data_version), (after.payload.epoch_id, after.payload.data_version))
            self.assertIsNot(after.payload, atlas.snapshot)
        # A no-op maintain publishes nothing
        head = atlas.head()
        atlas.maintain(withdraw_sources=["never_existed.txt"])
        self.assertIs(atlas.head(), head)


class TestSaveReloadParity(unittest.TestCase):
    def _orient_ids(self, atlas: Atlas, queries) -> list[list[int]]:
        return [
            [p.unit_id for p in atlas.orient(q, k=8, empty_seed_floor=0.0).pointers]
            for q in queries
        ]

    def test_frozen_save_reload_parity_while_live_mutates(self) -> None:
        enc = HashingEncoder(dim=96, seed=31)
        live = Atlas(AtlasSnapshot.build_from_sources(_corpus(), enc), enc)
        pinned = live.snapshot.freeze()
        live.maintain(
            add_or_edit_sources=[("fresh.txt", b"Brand new qq_novel_term content.")],
            withdraw_sources=["doc_00.txt"],
        )
        vocab_len = len(live.snapshot._vocab)
        self.assertGreater(vocab_len, pinned._frozen_vocab_len)
        queries = ("ledger beta_1", "vault tk_2_1", "refund quota")
        expected = self._orient_ids(Atlas(pinned, enc), queries)
        with tempfile.TemporaryDirectory() as td:
            pinned.save(td)
            meta = json.loads((Path(td) / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(meta["vocab"]), pinned._frozen_vocab_len)
            self.assertEqual(meta["data_version"], pinned.data_version)
            for mm in (False, True):
                re = AtlasSnapshot.load(td, mmap=mm)
                self.assertEqual(re.active_ids, pinned.active_ids)
                self.assertEqual(list(re.pointers), list(pinned.pointers))
                self.assertEqual(self._orient_ids(Atlas(re, enc), queries), expected)
                del re
                gc.collect()
        self.assertEqual(len(live.snapshot._vocab), vocab_len)

    def test_save_never_mutates_vocab_and_derived_counts_match_live(self) -> None:
        enc = HashingEncoder(dim=64, seed=32)
        snap = AtlasSnapshot.build_from_sources(_corpus(), enc, posting_source_cap=1)
        snap.maintain(
            add_or_edit_sources=[("doc_03.txt", b"Edited ledger beta_3 tk_0_0 mk_3 again.")],
            withdraw_sources=["doc_09.txt"],
            encoder=enc,
        )
        snap.idf_epoch = {**snap.idf_epoch, "zz_unseen_term": 1.5}
        n_vocab = len(snap._vocab)
        with tempfile.TemporaryDirectory() as td:
            snap.save(td)
            self.assertEqual(len(snap._vocab), n_vocab)
            self.assertNotIn("zz_unseen_term", snap._vocab_lookup)
            re = AtlasSnapshot.load(td)
        self.assertEqual(re.idf_epoch["zz_unseen_term"], 1.5)
        live_counts = {k: c for k, c in snap._term_source_counts.items() if c > 0}
        self.assertEqual(dict(re._term_source_counts), live_counts)
        self.assertEqual(
            {t: dict(pl) for t, pl in re.postings.items()},
            {t: dict(pl) for t, pl in snap.postings.items()},
        )

    def test_save_term_source_counts_empty_sorted_and_frozen_parity(self) -> None:
        def read_counts(directory) -> np.ndarray:
            root = Path(directory)
            meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            return np.load(
                root / meta["arrays_dir"] / "term_src_counts.npy", allow_pickle=False
            )

        enc = HashingEncoder(dim=64, seed=33)
        empty = AtlasSnapshot.build_from_sources([], enc)
        with tempfile.TemporaryDirectory() as td:
            empty.save(td)
            empty_counts = read_counts(td)
        self.assertEqual(empty_counts.shape, (0, 3))
        self.assertEqual(empty_counts.dtype, np.int64)

        snap = AtlasSnapshot.build_from_sources(
            _corpus(8), enc, min_bytes=20, max_bytes=60, posting_source_cap=3
        )
        self.assertGreater(len(snap.active_ids), len(snap.source_to_units))
        self.assertGreater(len(snap.source_to_units), 1)
        frozen = snap.freeze()
        with tempfile.TemporaryDirectory() as td:
            live_dir = Path(td) / "live"
            frozen_dir = Path(td) / "frozen"
            snap.save(live_dir)
            frozen.save(frozen_dir)
            live_counts = read_counts(live_dir)
            frozen_counts = read_counts(frozen_dir)

        expected_counts = {}
        for uid in frozen.active_ids:
            sid = int(frozen._p_src[uid])
            a, b = int(frozen._sig_off[uid]), int(frozen._sig_off[uid + 1])
            for tid in frozen._sig_tid[a:b].tolist():
                plist = frozen.postings.get(frozen._vocab[tid])
                if plist is not None and uid in plist:
                    key = (tid, sid)
                    expected_counts[key] = expected_counts.get(key, 0) + 1
        expected = np.asarray(
            [
                (tid, sid, count)
                for (tid, sid), count in sorted(expected_counts.items())
            ],
            dtype=np.int64,
        ).reshape(len(expected_counts), 3)
        self.assertGreater(expected.shape[0], 1)
        np.testing.assert_array_equal(live_counts, expected)
        np.testing.assert_array_equal(frozen_counts, expected)

    def test_readonly_mmap_snapshot_can_stage_add_and_withdraw(self) -> None:
        enc = HashingEncoder(dim=64, seed=34)
        original = AtlasSnapshot.build_from_sources(_corpus(6), enc)
        with tempfile.TemporaryDirectory() as td:
            original.save(td)
            mapped = AtlasSnapshot.load(td, mmap=True)
            atlas = Atlas(mapped, enc)
            added = atlas.maintain(
                add_or_edit_sources=[("fresh.txt", b"A newly added routing ledger entry.")]
            )
            self.assertEqual(added.active_units, 7)
            withdrawn = atlas.maintain(withdraw_sources=["doc_00.txt"])
            self.assertEqual(withdrawn.active_units, 6)
            self.assertNotIn("doc_00.txt", atlas.snapshot.source_to_units)

    def test_whitened_snapshot_save_reload_and_default_unchanged(self) -> None:
        enc = HashingEncoder(dim=64, seed=33)
        plain = AtlasSnapshot.build_from_sources(_corpus(), enc)
        white = AtlasSnapshot.build_from_sources(_corpus(), enc, whiten=True)
        self.assertIsNone(plain.whiten_w0)
        self.assertIsNotNone(white.whiten_w0)
        self.assertTrue(0.0 <= white.whiten_alpha <= 1.0)
        self.assertFalse(np.array_equal(plain._z_epoch, white._z_epoch))
        x = np.asarray(plain._raw_x[:5])
        for s in (plain, white):
            batched = s.center_matrix(x)
            single = np.stack([s.center_vector(r) for r in x])
            if s is plain:
                self.assertTrue(np.array_equal(batched, single))
            else:
                self.assertLess(float(np.max(np.abs(batched - single))), 1e-5)
        queries = ("ledger beta_1", "vault tk_2_1")
        expected = self._orient_ids(Atlas(white, enc), queries)
        with tempfile.TemporaryDirectory() as td:
            pd, wd = Path(td) / "plain", Path(td) / "white"
            plain.save(pd)
            white.save(wd)
            pm = json.loads((pd / "manifest.json").read_text(encoding="utf-8"))
            wm = json.loads((wd / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(pm["whiten"])
            self.assertFalse((pd / pm["arrays_dir"] / "whiten_w0.npy").exists())
            self.assertTrue((wd / wm["arrays_dir"] / "whiten_w0.npy").exists())
            self.assertIsNone(AtlasSnapshot.load(pd).whiten_w0)
            for mm in (False, True):
                re = AtlasSnapshot.load(wd, mmap=mm)
                self.assertTrue(re.whiten)
                self.assertTrue(np.array_equal(re.whiten_w0, white.whiten_w0))
                self.assertEqual(self._orient_ids(Atlas(re, enc), queries), expected)
                rot = re.maintain(rotate_epoch=True)
                self.assertEqual(rot.epoch_id, white.epoch_id + 1)
                self.assertIsNotNone(re.whiten_w0)
                del re
                gc.collect()

    def test_corrupt_epoch_center_or_whitener_fails_closed_at_load(self) -> None:
        enc = HashingEncoder(dim=64, seed=33)
        nan_at = lambda a: np.where(np.arange(a.size).reshape(a.shape) == 1, np.nan, a).astype(a.dtype)  # noqa: E731
        inf_at = lambda a: np.where(np.arange(a.size).reshape(a.shape) == 0, np.inf, a).astype(a.dtype)  # noqa: E731
        cases = {
            ("fp32", "mu_epoch", "nan"): nan_at,
            ("fp32", "mu_epoch", "inf"): inf_at,
            ("fp32", "mu_epoch", "shape"): lambda a: a[:-1],
            ("fp32", "mu_epoch", "2d"): lambda a: a.reshape(1, -1),
            ("int8", "mu_epoch", "nan"): nan_at,
            ("int8", "mu_epoch", "shape"): lambda a: np.concatenate([a, a]),
            ("white", "whiten_w0", "nan"): nan_at,
            ("white", "whiten_w0", "inf"): inf_at,
            ("white", "whiten_w0", "shape"): lambda a: a[:, :-1].copy(),
            ("white", "whiten_w0", "1d"): lambda a: a.reshape(-1),
        }
        builds = {
            "fp32": lambda: AtlasSnapshot.build_from_sources(_corpus(), enc),
            "int8": lambda: AtlasSnapshot.build_from_sources(_corpus(), enc, dense_storage="int8"),
            "white": lambda: AtlasSnapshot.build_from_sources(_corpus(), enc, whiten=True),
        }
        for (kind, name, how), tamper in cases.items():
            with self.subTest(storage=kind, column=name, tamper=how), tempfile.TemporaryDirectory() as td:
                d = Path(td)
                builds[kind]().save(d)
                path = d / json.loads((d / "manifest.json").read_text(encoding="utf-8"))["arrays_dir"] / f"{name}.npy"
                np.save(path, tamper(np.load(path)))
                for mm in (False, True):
                    with self.assertRaisesRegex(ValueError, f"{name}.npy"):
                        AtlasSnapshot.load(d, mmap=mm)
                self.assertFalse(AtlasSnapshot.load(d, load_dense=False).dense_loaded)  # dense-free never reads it
        for key, bad in (("whiten_alpha", float("nan")), ("whiten_alpha", float("inf")), ("whiten_lambda", "x"),
                         ("whiten_lambda", [1.0]), ("whiten_alpha", True)):
            with self.subTest(meta=key, value=bad), tempfile.TemporaryDirectory() as td:
                d = Path(td)
                builds["white"]().save(d)
                meta = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
                meta[key] = bad
                (d / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, key):
                    AtlasSnapshot.load(d)
                with self.assertRaisesRegex(ValueError, key):
                    AtlasSnapshot.load(d, load_dense=False)  # validated even when no dense column is read

    def test_missing_whitener_with_declared_parameters_fails_closed(self) -> None:
        enc = HashingEncoder(dim=64, seed=33)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            AtlasSnapshot.build_from_sources(_corpus(), enc, whiten=True).save(d)
            meta = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            self.assertIsNotNone(meta.get("whiten_alpha"))
            (d / meta["arrays_dir"] / "whiten_w0.npy").unlink()
            for mm in (False, True):
                with self.assertRaisesRegex(ValueError, "whiten_w0.npy is missing"):
                    AtlasSnapshot.load(d, mmap=mm)  # never silently loads as an unwhitened snapshot
            self.assertFalse(AtlasSnapshot.load(d, load_dense=False).dense_loaded)  # dense-free never needs it

    def test_median_ridge_whitening_single_unit(self) -> None:
        enc = HashingEncoder(dim=16, seed=11116)
        snap = AtlasSnapshot.build_from_sources(_corpus(1), enc)
        self.assertEqual(len(snap.active_ids), 1)

        snap.apply_whitening(shrinkage="median_ridge")

        self.assertIsNotNone(snap.whiten_w0)
        self.assertEqual(snap.whiten_lambda, 1e-6)

    def test_atlas_apply_whitening_publishes_fresh_orient_pin(self) -> None:
        enc = HashingEncoder(dim=32, seed=11117)
        snap = AtlasSnapshot.build_from_sources(_corpus(2), enc)
        atlas = Atlas(snap, enc)
        before = atlas.orient("ledger beta_1", k=1)

        atlas.apply_whitening("median_ridge")
        after = atlas.orient("ledger beta_1", k=1)

        self.assertEqual(atlas.snapshot.epoch_id, before.epoch_id + 1)
        self.assertEqual(atlas.snapshot.data_version, before.data_version + 1)
        self.assertEqual(
            (after.epoch_id, after.data_version),
            (atlas.snapshot.epoch_id, atlas.snapshot.data_version),
        )

    def test_median_ridge_rank_deficient_zero_variance_fit(self) -> None:
        rng = np.random.default_rng(11116)
        X = np.zeros((4, 12), dtype=np.float32)
        X[:, :3] = rng.standard_normal((4, 3))
        X[:, 3] = X[:, 0]  # N < d, a duplicate column, and eight zero-variance dimensions

        mu, W, lam = fit_shrinkage_whitener(X, shrinkage="median_ridge", chunk_size=2)

        cov = (X.astype(np.float64) - mu).T @ (X.astype(np.float64) - mu) / 3
        ev, U = np.linalg.eigh(cov)
        ev = np.maximum(ev, 0.0)
        tr_avg = float(np.trace(cov)) / X.shape[1]
        ev_pos = ev[ev > 1e-12 * max(tr_avg, 1.0)]
        med = float(np.median(ev_pos)) if ev_pos.size else float(tr_avg)
        expected_lam = max(med, 1e-3 * tr_avg, 1e-6)
        expected_W = (U * ((ev + expected_lam) ** -0.5) @ U.T).astype(np.float32)
        self.assertEqual(lam, expected_lam)
        self.assertEqual(W.dtype, np.float32)
        np.testing.assert_array_equal(W, expected_W)
        np.testing.assert_allclose(mu, X.astype(np.float64).mean(axis=0), rtol=0.0, atol=1e-15)
        self.assertTrue(np.isfinite(W).all())
        np.testing.assert_allclose(W, W.T, rtol=1e-6, atol=1e-5)

    def test_median_ridge_apply_save_reload_preserves_pointer_bindings(self) -> None:
        enc = HashingEncoder(dim=64, seed=11116)
        snap = AtlasSnapshot.build_from_sources(_corpus(8), enc, moment_features=8)
        self.assertFalse(snap.whiten)
        self.assertIsNone(snap.whiten_lambda)
        snap.maintain(withdraw_sources=["doc_00.txt"])  # include retired IDs in the parity check
        old_epoch, old_version = snap.epoch_id, snap.data_version
        raw_before = snap._X[: snap._n].copy()
        fields = ("unit_id", "source_id", "source_version", "byte_start", "byte_end",
                  "line_start", "line_end", "sha256")
        bindings_before = [tuple(getattr(p, key) for key in fields) for p in snap.pointers]

        snap.apply_whitening()

        self.assertTrue(snap.whiten)
        self.assertEqual(snap.whiten_shrinkage, "median_ridge")
        self.assertEqual((snap.epoch_id, snap.data_version), (old_epoch + 1, old_version + 1))
        self.assertIsNone(snap.whiten_alpha)
        self.assertIsNotNone(snap.whiten_lambda)
        self.assertIsNotNone(snap.whiten_w0)
        self.assertIsNotNone(snap.moments)
        np.testing.assert_array_equal(snap._X[: snap._n], raw_before)
        self.assertEqual([tuple(getattr(p, key) for key in fields) for p in snap.pointers], bindings_before)

        with tempfile.TemporaryDirectory() as td:
            snap.save(td)
            meta = json.loads((Path(td) / "manifest.json").read_text(encoding="utf-8"))
            self.assertIsNone(meta["whiten_alpha"])
            self.assertEqual(meta["whiten_lambda"], snap.whiten_lambda)
            loaded = AtlasSnapshot.load(td)
        self.assertEqual(loaded.whiten_shrinkage, "median_ridge")
        self.assertIsNone(loaded.whiten_alpha)
        self.assertEqual(loaded.whiten_lambda, snap.whiten_lambda)
        np.testing.assert_array_equal(loaded.whiten_w0, snap.whiten_w0)
        self.assertEqual([tuple(getattr(p, key) for key in fields) for p in loaded.pointers], bindings_before)

    def test_steps_zero_is_strictly_graph_free(self) -> None:
        enc = HashingEncoder(dim=64, seed=42)
        sources = [
            (f"doc_{i}.txt", f"common xyz item_{i} value_{i} marker_{i % 3}".encode())
            for i in range(10)
        ]
        snap = AtlasSnapshot.build_from_sources(sources, enc, max_subspans=1)
        atlas = Atlas(snap, enc)
        state = atlas.head().payload
        q = "common xyz item_3 value_3"
        vec = enc.encode_queries([q])[0]
        opts = dict(
            k=10,
            n_seeds=10,
            steps=0,
            alpha=0.45,
            frontier_cap=512,
            edge_budget=16384,
            transport_quota=0,
            empty_seed_floor=0.0,
            drop_warn_threshold=0.35,
        )
        base = atlas._orient_once(q, vec, replace(state, rows={}), **opts)
        u = [p.unit_id for p in base.pointers]
        changed = atlas._orient_once(q, vec, replace(state, rows={u[0]: {u[-1]: 1.0}}), **opts)
        v = [p.unit_id for p in changed.pointers]
        self.assertEqual(len(u), 10)
        self.assertEqual(u, v)

    def test_effective_df_cap_scales_with_corpus(self) -> None:
        self.assertEqual(effective_df_cap(500, 160), 160)
        self.assertEqual(effective_df_cap(1066, 160), 160)
        self.assertEqual(effective_df_cap(47671, 160), 7150)
        self.assertEqual(effective_df_cap(-5, 160), 160)

    def test_max_degree_zero_skips_dense_edge_scan(self) -> None:
        enc = HashingEncoder(dim=64, seed=5)
        for degree, expect_scan in ((16, True), (0, False)):
            with self.subTest(max_degree=degree):
                snap = AtlasSnapshot.build_from_sources(_corpus(12), enc, max_degree=degree)
                if degree > 0:
                    self.assertTrue(any(snap.get_row(uid) for uid in snap.active_ids))
                with patch.object(
                    AtlasSnapshot, "_z_views", autospec=True, side_effect=AtlasSnapshot._z_views
                ) as zv:
                    rep = snap.maintain(rotate_epoch=True)
                self.assertEqual(zv.called, expect_scan)  # Q @ Z.T needs _z_views
                self.assertEqual(rep.epoch_id, 2)
                if degree == 0:
                    self.assertTrue(all(not snap.get_row(u) for u in snap.active_ids))
                    res = Atlas(snap, enc).orient("ledger subsystem beta_1", k=3)
                    self.assertEqual(len(res.pointers), 3)

    def test_zero_degree_graph_skips_empty_build_and_maintenance_work(self) -> None:
        enc = HashingEncoder(dim=64, seed=6)
        with (
            patch.object(
                AtlasSnapshot, "_build_edges_for_units", autospec=True,
                side_effect=AssertionError("zero-width graph build should be skipped"),
            ),
        ):
            snap = AtlasSnapshot.build_from_sources(_corpus(12), enc, max_degree=0)

        self.assertGreaterEqual(snap._adj_dst.shape[0], snap._n)
        self.assertEqual(snap._adj_dst.shape[1], 0)
        self.assertEqual(snap._adj_w.shape, snap._adj_dst.shape)
        self.assertEqual(snap._adj_len.shape, (snap._adj_dst.shape[0],))
        self.assertEqual(int(np.count_nonzero(snap._adj_len)), 0)
        self.assertFalse(snap._delta_adj)

        atlas = Atlas(snap, enc)
        start_version = atlas.snapshot.data_version
        start_epoch = atlas.snapshot.epoch_id
        with (
            patch.object(
                AtlasSnapshot, "_build_edges_for_units", autospec=True,
                side_effect=AssertionError("zero-width graph maintenance should be skipped"),
            ),
            patch.object(
                AtlasSnapshot, "_incoming_rows", autospec=True,
                side_effect=AssertionError("zero-width graph has no incoming rows"),
            ),
            patch.object(
                AtlasSnapshot, "_clear_row", autospec=True,
                side_effect=AssertionError("zero-width graph has no rows to clear"),
            ),
        ):
            atlas.maintain(add_or_edit_sources=[("new.txt", b"new ledger marker\n")])
            atlas.maintain(withdraw_sources=["doc_00.txt"])
            atlas.maintain(enrich=True)
            atlas.maintain(rotate_epoch=True)

        state = atlas.snapshot
        self.assertEqual(state.max_degree, 0)
        self.assertGreater(state.data_version, start_version)
        self.assertEqual(state.epoch_id, start_epoch + 1)
        self.assertGreaterEqual(state._adj_dst.shape[0], state._n)
        self.assertEqual(state._adj_dst.shape[1], 0)
        self.assertEqual(state._adj_w.shape, state._adj_dst.shape)
        self.assertEqual(state._adj_len.shape, (state._adj_dst.shape[0],))
        self.assertFalse(state._delta_adj)
        self.assertTrue(all(not state.get_row(uid) for uid in state.active_ids))

    def test_max_per_source_diversifies_orient(self) -> None:
        enc = HashingEncoder(dim=64, seed=3)
        big = "".join(
            f"datadog quarterly revenue guidance item_{i} segment_{i % 9} region_{i % 5}.\n"
            for i in range(120)
        ).encode()
        small = [
            (f"notes/{n}.txt", (f"{n} memo on revenue only; {n} filler {n} words.\n" * 8).encode())
            for n in ("alpha", "beta", "gamma")
        ]
        atlas = Atlas(AtlasSnapshot.build_from_sources([("filings/big_10k.txt", big)] + small, enc), enc)
        q = "datadog quarterly revenue guidance"
        control = atlas.orient(q, k=3, steps=0)
        self.assertEqual([p.source_id for p in control.pointers], ["filings/big_10k.txt"] * 3)
        for kw in ({"steps": 0}, {}, {"sig_2hop": True, "hop2_quota": 1}):
            with self.subTest(**kw):
                res = atlas.orient(q, k=3, max_per_source=1, **kw)
                srcs = [p.source_id for p in res.pointers]
                self.assertEqual(len(srcs), 3)
                self.assertEqual(len(set(srcs)), 3)
                self.assertEqual(srcs[0], "filings/big_10k.txt")
                self.assertEqual(len(res.pointer_roles), 3)
                self.assertEqual(len(res.pointer_scores), 3)
                self.assertEqual(res.funnel.selected_total, 3)
                self.assertIn("surfaced 3 candidate spans", res.orientation_text)
        two = atlas.orient(q, k=3, steps=0, max_per_source=2)
        self.assertEqual([p.source_id for p in two.pointers].count("filings/big_10k.txt"), 2)
        # None and 0 leave the default path untouched
        for cap in (None, 0):
            again = atlas.orient(q, k=3, steps=0, max_per_source=cap)
            self.assertEqual(again.pointers, control.pointers)
            self.assertEqual(again.pointer_scores, control.pointer_scores)
        # Backfill: a single-source corpus still fills k
        solo = Atlas(AtlasSnapshot.build_from_sources([("filings/big_10k.txt", big)], enc), enc)
        self.assertEqual(len(solo.orient(q, k=3, steps=0, max_per_source=1).pointers), 3)

    def test_source_context_encoding_and_manifest_compat(self) -> None:
        enc = HashingEncoder(dim=64, seed=9)
        seen: list[str] = []
        real = enc.encode_units

        def spy(texts, **kw):
            seen.extend(texts)
            return real(texts, **kw)

        with patch.object(enc, "encode_units", side_effect=spy):
            snap = AtlasSnapshot.build_from_sources(_corpus(3), enc)
            snap.maintain(add_or_edit_sources=[("new/doc.txt", b"fresh ledger record body")], encoder=enc)
        self.assertTrue(snap.include_source_context)
        self.assertTrue(seen[0].startswith("doc_00.txt\n"))
        self.assertEqual(seen[-1], "new/doc.txt\nfresh ledger record body")
        bare = AtlasSnapshot.build_from_sources(_corpus(3), enc, include_source_context=False)
        self.assertFalse(np.allclose(bare._X[: bare._n], snap._X[: bare._n]))
        with tempfile.TemporaryDirectory() as td:
            snap.save(td)
            self.assertTrue(AtlasSnapshot.load(td).include_source_context)
            mpath = Path(td) / "manifest.json"
            meta = json.loads(mpath.read_text(encoding="utf-8"))
            del meta["include_source_context"]  # pre-key manifest
            mpath.write_text(json.dumps(meta), encoding="utf-8")
            self.assertFalse(AtlasSnapshot.load(td).include_source_context)

    def test_gpu_guard_fail_closed_cooldown_and_trip_sticky(self) -> None:
        import time
        from types import SimpleNamespace
        from atlas.gpu_guard import GpuTelemetry, GpuThermalGuard

        ram = patch("atlas.gpu_guard._host_ram_used_gib", return_value=8.0)  # host-independent
        ram.start()
        self.addCleanup(ram.stop)
        g = GpuThermalGuard(gpu_index=0, max_temp_c=74.0, soft_temp_c=70.0, resume_temp_c=65.0)
        g._watchdog = SimpleNamespace(is_alive=lambda: True)  # an admitted burst, without its real poll and thread
        g._burst_active = g._active = True
        g.t_start = time.perf_counter()
        g.samples.append(
            GpuTelemetry(
                timestamp=time.perf_counter(),
                gpu_index=0,
                name="mock",
                temp_c=71.5,
                power_w=30.0,
                vram_used_mib=100.0,
                vram_total_mib=8192.0,
                ac_online=True,
            )
        )
        with self.assertRaisesRegex(RuntimeError, "GPU failed to cool"):
            g.pace(soft_temp_c=70.0, sleep_s=0.01, max_wait_s=0.02)
        self.assertGreaterEqual(g.cooldown_pauses, 1)
        self.assertIn("GPU failed to cool", g._trip_reason)
        for force_poll in (False, True):  # sticky: refused before any physical poll
            with self.assertRaisesRegex(RuntimeError, "Watchdog tripped before 'final'.*GPU failed to cool"):
                g.checkpoint("final", force_poll=force_poll)

    def test_p0_thermal_guard_default_hard_ceiling_76c(self) -> None:
        from atlas.gpu_guard import GpuThermalGuard

        g = GpuThermalGuard()
        self.assertLessEqual(g.HARD_MAX_TEMP_C, 76.0)
        self.assertLessEqual(g.max_temp_c, 76.0)
        with self.assertRaises(ValueError):
            GpuThermalGuard(max_temp_c=80.0)

    def test_p0_maintain_failure_atomic_on_encoder_error(self) -> None:
        enc = HashingEncoder(dim=32, seed=7)
        snap = AtlasSnapshot.build_from_sources(
            [("a.py", b"alpha beta gamma"), ("b.py", b"alpha delta epsilon")], enc, enable_moments=False
        )
        atlas = Atlas(snap, enc)

        class BrokenEncoder(HashingEncoder):
            def encode_units(self, *args, **kwargs):
                raise RuntimeError("injected encode failure")

        atlas.encoder = BrokenEncoder(dim=32, seed=7)
        with self.assertRaises(RuntimeError):
            atlas.maintain(add_or_edit_sources=[("a.py", b"edited content")])
        # Both mutable snapshot and published pin must remain completely intact!
        self.assertEqual(atlas.snapshot._n_active, 2)
        self.assertEqual(atlas.head().payload.n_active, 2)
        self.assertEqual(atlas.snapshot.data_version, 1)

    def test_p0_snapshot_maintain_failure_after_edit_is_atomic(self) -> None:
        enc = HashingEncoder(dim=32, seed=8)
        snap = AtlasSnapshot.build_from_sources(
            [("a.py", b"alpha beta gamma"), ("b.py", b"alpha delta epsilon")],
            enc,
        )
        before = _view_digest(snap)
        moments_before = _moment_state(snap)

        with patch.object(snap, "_build_edges_for_units", side_effect=RuntimeError("injected edge failure")):
            with self.assertRaisesRegex(RuntimeError, "injected edge failure"):
                snap.maintain(
                    add_or_edit_sources=[("a.py", b"replacement alpha zeta")],
                    encoder=enc,
                )

        self.assertEqual(_view_digest(snap), before)
        _assert_moment_state(self, snap, moments_before)

    def test_read_only_active_z_view_is_detached_and_old_pins_stay_stable(self) -> None:
        enc = HashingEncoder(dim=32, seed=19)
        snap = AtlasSnapshot.build_from_sources(
            [("a.txt", b"alpha routing evidence"), ("b.txt", b"beta routing evidence")], enc
        )
        snap._Zb.setflags(write=False)
        snap._zcache = None  # discard the mutable-build cache so capture exercises the frozen-view path
        atlas = Atlas(snap, enc)
        old_pin = atlas.head().payload
        old_backing = snap._Zb
        old_z = old_pin.z_matrix.copy()

        self.assertFalse(np.shares_memory(old_pin.z_matrix, old_backing))
        self.assertFalse(old_pin.z_matrix.flags.writeable)

        atlas.maintain(withdraw_sources=["b.txt"])
        filtered = atlas.head().payload
        self.assertEqual(filtered.active_ids.tolist(), [0])
        self.assertFalse(np.shares_memory(filtered.z_matrix, atlas.snapshot._Zb))
        np.testing.assert_array_equal(old_pin.z_matrix, old_z)

        atlas.maintain(add_or_edit_sources=[("c.txt", b"gamma new evidence")])
        np.testing.assert_array_equal(old_pin.z_matrix, old_z)
        atlas.maintain(rotate_epoch=True)
        np.testing.assert_array_equal(old_pin.z_matrix, old_z)
        self.assertEqual(old_pin.active_ids.tolist(), [0, 1])

    def test_mutable_candidate_shares_columns_until_first_write(self) -> None:
        enc = HashingEncoder(dim=32, seed=13)
        snap = AtlasSnapshot.build_from_sources(
            [("a.py", b"alpha beta gamma"), ("b.py", b"alpha delta epsilon")],
            enc,
        )
        before = snap._Zb.copy()
        with snap._lock:
            candidate = snap._fork_mutable()

        self.assertIs(candidate._X, snap._X)
        self.assertIs(candidate._Zb, snap._Zb)
        self.assertIs(candidate._adj_dst, snap._adj_dst)
        self.assertIs(candidate.postings, snap.postings)
        candidate._own("_Zb")
        self.assertIsNot(candidate._Zb, snap._Zb)
        np.testing.assert_array_equal(snap._Zb, before)
        np.testing.assert_array_equal(candidate._Zb, before)

    def test_p0_maintain_edge_failure_preserves_snapshot_head_and_save(self) -> None:
        enc = HashingEncoder(dim=32, seed=9)
        snap = AtlasSnapshot.build_from_sources(
            [("a.py", b"alpha beta gamma"), ("b.py", b"alpha delta epsilon")],
            enc,
        )
        atlas = Atlas(snap, enc)
        head_before = atlas.head()
        snapshot_before = _view_digest(atlas.snapshot)
        moments_before = _moment_state(atlas.snapshot)

        with patch.object(
            atlas.snapshot,
            "_build_edges_for_units",
            side_effect=RuntimeError("injected edge failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "injected edge failure"):
                atlas.maintain(
                    add_or_edit_sources=[("a.py", b"replacement alpha zeta")]
                )

        self.assertIs(atlas.head(), head_before)
        self.assertEqual(_view_digest(atlas.snapshot), snapshot_before)
        _assert_moment_state(self, atlas.snapshot, moments_before)
        with tempfile.TemporaryDirectory() as td:
            atlas.save(td)
            reloaded = AtlasSnapshot.load(td)
        self.assertEqual(reloaded.data_version, head_before.payload.data_version)
        self.assertEqual(tuple(sorted(reloaded.active_ids)), (0, 1))
        self.assertEqual(_view_digest(reloaded), snapshot_before)
        _assert_moment_state(self, reloaded, moments_before)

    def test_p0_maintain_pin_capture_failure_preserves_snapshot_and_head(self) -> None:
        import atlas.engine as engine_module

        enc = HashingEncoder(dim=32, seed=10)
        snap = AtlasSnapshot.build_from_sources(
            [("a.py", b"alpha beta gamma"), ("b.py", b"alpha delta epsilon")],
            enc,
        )
        atlas = Atlas(snap, enc)
        head_before = atlas.head()
        snapshot_before = _view_digest(atlas.snapshot)
        moments_before = _moment_state(atlas.snapshot)

        with patch.object(
            engine_module,
            "_capture_engine_pin",
            side_effect=RuntimeError("injected pin capture failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "injected pin capture failure"):
                atlas.maintain(
                    add_or_edit_sources=[("a.py", b"replacement alpha zeta")]
                )

        self.assertIs(atlas.head(), head_before)
        self.assertEqual(_view_digest(atlas.snapshot), snapshot_before)
        _assert_moment_state(self, atlas.snapshot, moments_before)

    def test_p0_maintain_publish_rejection_rolls_back_adopted_candidate(self) -> None:
        enc = HashingEncoder(dim=32, seed=12)
        snap = AtlasSnapshot.build_from_sources(
            [("a.py", b"alpha beta gamma"), ("b.py", b"alpha delta epsilon")],
            enc,
        )
        atlas = Atlas(snap, enc)
        head_before = atlas.head()
        snapshot_before = _view_digest(atlas.snapshot)
        moments_before = _moment_state(atlas.snapshot)

        with patch.object(atlas._publication, "publish", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "publication head changed"):
                atlas.maintain(
                    add_or_edit_sources=[("a.py", b"replacement alpha zeta")]
                )

        self.assertIs(atlas.head(), head_before)
        self.assertEqual(_view_digest(atlas.snapshot), snapshot_before)
        _assert_moment_state(self, atlas.snapshot, moments_before)
        with tempfile.TemporaryDirectory() as td:
            atlas.save(td)
            reloaded = AtlasSnapshot.load(td)
        self.assertEqual(reloaded.data_version, head_before.payload.data_version)
        self.assertEqual(tuple(sorted(reloaded.active_ids)), (0, 1))
        self.assertEqual(_view_digest(reloaded), snapshot_before)
        _assert_moment_state(self, reloaded, moments_before)

    def test_p1_edge_budget_zero_returns_partial_instead_of_crashing(self) -> None:
        enc = HashingEncoder(dim=32, seed=11)
        snap = AtlasSnapshot.build_from_sources(
            [("a.py", b"alpha beta gamma"), ("b.py", b"beta gamma delta")], enc, enable_moments=False
        )
        atlas = Atlas(snap, enc)
        out = atlas.orient("alpha beta", k=4, steps=2, edge_budget=0, empty_seed_floor=0.0)
        self.assertTrue(out.partial)
        self.assertGreaterEqual(len(out.pointers), 1)

    def test_p1_cli_manifest_encoder_restore_and_fail_closed(self) -> None:
        from atlas.__main__ import _infer_encoder_from_manifest

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "manifest.json").write_text(
                json.dumps({"dim": 64, "encoder_id": "hash-v1:d=64:s=42"}), encoding="utf-8"
            )
            enc = _infer_encoder_from_manifest(d, None)
            self.assertEqual(enc.model_id, "hash-v1:d=64:s=42")

            (d / "manifest.json").write_text(
                json.dumps({"dim": 256, "encoder_id": "hf:deadbeef1234:d=256:pool=mean"}), encoding="utf-8"
            )
            with self.assertRaises(SystemExit):
                _infer_encoder_from_manifest(d, None)


def _capped_reference(dense: np.ndarray, src: np.ndarray, top_m: int, cap: int) -> list[int]:
    """Independent loop form of the source-capped dense window definition."""
    by_src: dict[int, list[int]] = {}
    for p in range(len(dense)):
        if dense[p] > 0:
            by_src.setdefault(int(src[p]), []).append(p)
    pool: list[int] = []
    for ps in by_src.values():
        pool += sorted(ps, key=lambda p: (-float(dense[p]), p))[:cap]
    return sorted(pool, key=lambda p: (-float(dense[p]), p))[:top_m]


_WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar "
          "papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu").split()


class TestSourceCappedSeeding(unittest.TestCase):
    """Exact source-capped dense seeding, uncapped bit-identity, and opt-in centered multivector MaxSim."""

    def test_dense_sha_partition_matches_legacy_argsort_and_capped_overflow(self) -> None:
        from atlas.engine import _dense_sha_seed_positions, _source_capped_dense_positions

        rng = np.random.default_rng(20261208)
        for trial in range(300):
            n = int(rng.integers(1, 97))
            dense = (rng.integers(-5, 6, size=n) / 4.0).astype(np.float32)
            if trial % 3 == 0:
                dense[rng.random(n) < 0.15] = -np.inf
            if trial % 4 == 0:
                dense[rng.random(n) < 0.15] = np.nan
            groups = rng.integers(0, max(1, n // 2 + 1), size=n)
            src = rng.integers(0, max(1, n // 3 + 1), size=n)
            top_d = int(rng.integers(1, n + 1))

            legacy_order = np.argsort(-dense, kind="stable")
            _, first = np.unique(groups[legacy_order], return_index=True)
            legacy_reps = legacy_order[np.sort(first)]
            got, reps = _dense_sha_seed_positions(dense, groups, top_d)
            np.testing.assert_array_equal(got, legacy_reps[:top_d], err_msg=f"trial={trial}")
            self.assertEqual(set(reps.tolist()), set(legacy_reps.tolist()), trial)

            for cap in (1, 2, 3):
                legacy_scores = np.zeros_like(dense)
                legacy_scores[legacy_reps] = dense[legacy_reps]
                new_scores = np.zeros_like(dense)
                new_scores[reps] = dense[reps]
                expected = _source_capped_dense_positions(
                    legacy_scores, src, int(src.max()) + 1, top_d, cap,
                )
                actual = _source_capped_dense_positions(
                    new_scores, src, int(src.max()) + 1, top_d, cap,
                )
                np.testing.assert_array_equal(actual, expected, err_msg=f"trial={trial}, cap={cap}")

        # Numeric -inf outranks NaN, while an all-NaN group keeps its lowest active position.
        dense = np.array([np.nan, -np.inf, np.nan, -np.inf, np.nan], dtype=np.float32)
        groups = np.array([0, 0, 1, 2, 2])
        got, reps = _dense_sha_seed_positions(dense, groups, 3)
        np.testing.assert_array_equal(got, [1, 3, 2])
        self.assertEqual(set(reps.tolist()), {1, 2, 3})

    def test_dense_reserve_matches_filtered_legacy_lexsort_with_nonfinite_scores(self) -> None:
        from atlas.engine import _dense_reserve_order

        rng = np.random.default_rng(20261209)
        for trial in range(300):
            n = int(rng.integers(1, 97))
            scores = (rng.integers(-8, 13, size=n) / 4.0).astype(np.float32)
            if trial % 3 == 0:
                scores[rng.random(n) < 0.12] = -np.inf
            if trial % 4 == 0:
                scores[rng.random(n) < 0.12] = np.nan
            active_ids = np.arange(n, dtype=np.int64) * 3 + 7
            candidates = np.flatnonzero(~(scores < 2.2))
            expected = candidates[np.lexsort((active_ids[candidates], -scores[candidates]))]
            got = _dense_reserve_order(scores, active_ids)
            np.testing.assert_array_equal(got, expected, err_msg=f"trial={trial}")
            # 2fdc36f8 walked the full lexsort and broke at the first score < 2.2: that walk is
            # always a prefix of the filtered order, and only NaN rows (never dense-eligible) extend it.
            legacy: list[int] = []
            for p in np.lexsort((active_ids, -scores)).tolist():
                if float(scores[p]) < 2.2:
                    break
                legacy.append(p)
            self.assertEqual(got[: len(legacy)].tolist(), legacy, trial)
            self.assertTrue(np.isnan(scores[got[len(legacy):]]).all(), trial)

        scores = np.array([np.nan, 2.2, 2.3, -np.inf, np.nan, 2.3])
        active_ids = np.array([50, 40, 30, 20, 10, 5])
        np.testing.assert_array_equal(
            _dense_reserve_order(scores, active_ids), [5, 2, 1, 4, 0],
        )

    def test_capped_positions_match_brute_force(self) -> None:
        from atlas.engine import _source_capped_dense_positions as capped

        rng = np.random.default_rng(7)
        for trial in range(300):
            n = int(rng.integers(1, 80))
            n_src = int(rng.integers(1, 20))
            # coarse levels force exact ties within sources and at the top_m cutoff; <= 0 never picked
            dense = (rng.integers(-3, 6, size=n) / 4.0).astype(np.float32)
            src = rng.integers(0, n_src, size=n)  # some source indices never occur (retired sources)
            for cap in (1, 2, 3):
                for top_m in (1, 3, 7, 200):
                    got = capped(dense, src, n_src + 2, top_m, cap).tolist()
                    self.assertEqual(got, _capped_reference(dense, src, top_m, cap),
                                     (trial, cap, top_m))
        # hand-checked ties: source 0 owns the three best (tied) units; cap=2 is never starved to one
        dense = np.array([0.9, 0.9, 0.9, 0.5, 0.5, 0.0, -0.2], dtype=np.float32)
        src = np.array([0, 0, 0, 1, 2, 3, 4])
        self.assertEqual(capped(dense, src, 5, 3, 1).tolist(), [0, 3, 4])
        self.assertEqual(capped(dense, src, 5, 3, 2).tolist(), [0, 1, 3])  # tie at the cutoff -> lower position
        self.assertEqual(capped(dense, src, 5, 10, 2).tolist(), [0, 1, 3, 4])  # zero / negative excluded
        self.assertEqual(capped(dense, src, 5, 0, 2).size, 0)
        self.assertEqual(capped(np.zeros(4, np.float32), np.arange(4), 4, 4, 1).size, 0)

    def test_capped_positions_large_ties_are_bounded_and_match_brute_force(self) -> None:
        from atlas.engine import _source_capped_dense_positions as capped

        dense = np.ones(100_000, dtype=np.float32)
        cases = (
            ("single_row_sources", np.arange(100_000, dtype=np.int64), 1),
            ("two_sources_large_cap", np.arange(100_000, dtype=np.int64) % 2, 500),
        )
        for name, src, cap in cases:
            with self.subTest(case=name):
                top_m = 32
                expected = _capped_reference(dense, src, top_m, cap)
                real_lexsort = np.lexsort
                lexsort_sizes: list[int] = []

                def checked_lexsort(keys):
                    lexsort_sizes.append(len(keys[0]))
                    return real_lexsort(keys)

                started = perf_counter()
                with patch.object(np, "lexsort", new=checked_lexsort):
                    got = capped(dense, src, int(src.max()) + 1, top_m, cap).tolist()
                elapsed = perf_counter() - started
                self.assertEqual(got, expected)
                self.assertTrue(lexsort_sizes)
                self.assertLessEqual(max(lexsort_sizes), top_m)
                self.assertLess(elapsed, 5.0, f"{name} took {elapsed:.3f}s")

    def test_capped_dense_gathers_sparse_positives_before_widening_source_index(self) -> None:
        import tracemalloc
        from atlas.engine import _source_capped_dense_positions as capped

        n = 2_000_000
        src = (np.arange(n) % 4).astype(np.int32)
        dense = np.zeros(n, dtype=np.float32)
        dense[[4, 1_000_001, n - 2]] = (0.5, 0.9, 0.7)  # sources 0, 1, 2
        was_tracing = tracemalloc.is_tracing()
        if was_tracing:
            base, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
        else:
            base = 0
            tracemalloc.start()
        try:
            got = capped(dense, src, 4, 8, 1)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            if not was_tracing:
                tracemalloc.stop()
        self.assertEqual(got.tolist(), [1_000_001, n - 2, 4])
        self.assertLess(peak - base, 4 * n)  # an int64 copy of the full index alone would be 8 * n bytes

    def test_capped_orient_uses_compact_cartography_after_retirement(self) -> None:
        import atlas.engine as engine

        enc = HashingEncoder(dim=64, seed=11)
        atlas = Atlas(encoder=enc)
        files = {f"d{i}/f{i}.txt": f"ledger vault routing record {i} {_WORDS[i]}\n".encode() for i in range(8)}
        atlas.maintain(add_or_edit_sources=sorted(files.items()), withdraw_sources=[], rotate_epoch=True)
        atlas.maintain(add_or_edit_sources=[], withdraw_sources=["d3/f3.txt", "d5/f5.txt"])
        st = atlas.head().payload
        self.assertIsNone(st._pos_src_idx)  # capture itself must not allocate per-position source columns
        calls: list[tuple] = []
        real = engine._source_capped_dense_positions
        with patch.object(engine, "_source_capped_dense_positions",
                          side_effect=lambda *a, **kw: calls.append(a) or real(*a, **kw)):
            atlas.orient("ledger vault routing record", k=8, n_seeds=8, steps=0, max_per_source=1)
        src_pos = st._pos_src_idx
        self.assertIs(calls[0][1], src_pos)  # the capped pass reads the compact column, never a copy
        self.assertEqual(calls[0][2], len(st._src_names))
        self.assertFalse(src_pos.flags.writeable)
        self.assertEqual(len(src_pos), st.n_active)
        for i, uid in enumerate(st.active_ids):
            self.assertEqual(st._src_names[int(src_pos[i])], st.pointers[int(uid)].source_id)
        for steps in (0, 3):
            res = atlas.orient("ledger vault routing record", k=8, n_seeds=8, steps=steps, max_per_source=1)
            self.assertIs(st._pos_src_idx, src_pos)  # later capped calls reuse the cached array
            srcs = [p.source_id for p in res.pointers]
            self.assertEqual(len(srcs), 6)
            self.assertEqual(len(set(srcs)), 6)
            self.assertFalse({"d3/f3.txt", "d5/f5.txt"} & set(srcs))

    def _flood_atlas(self, background: bool = True) -> Atlas:
        """One source of 200 near-identical query-matching chunks and 15 single-chunk sources. The unrelated
        background source keeps the epoch mean from being the flood itself; without it, centering already
        demotes the flood and the uncapped dense window is not flooded."""
        enc = HashingEncoder(dim=64, seed=5)
        width = 64
        flood = "".join(f"vendor invoice reconciliation payment r{i:03d}".ljust(width - 1) + "\n" for i in range(200))
        singles = [(f"s/n{j:02d}.txt", f"vendor invoice note {_WORDS[j]} {_WORDS[j + 5]}\n".encode())
                   for j in range(15)]
        rng = np.random.default_rng(0)
        bg = "".join((" ".join(rng.choice(_WORDS, 6)) + f" b{i}").ljust(width - 1) + "\n" for i in range(200))
        sources = [("flood/big.txt", flood.encode()), *singles] + ([("bg/other.txt", bg.encode())] if background else [])
        snap = AtlasSnapshot.build_from_sources(sources, enc, min_bytes=1, max_bytes=width, max_subspans=1)
        return Atlas(snap, enc)

    def test_flood_source_cannot_crowd_out_other_sources(self) -> None:
        import atlas.engine as engine

        atlas = self._flood_atlas()
        q = "vendor invoice reconciliation payment"
        for steps in (0, 3):
            with self.subTest(steps=steps):
                # n_seeds=max(8, k), as the MCP Tier-0 backend sends
                res = atlas.orient(q, k=12, n_seeds=12, steps=steps, max_per_source=1)
                srcs = [p.source_id for p in res.pointers]
                self.assertEqual(len(srcs), 12)
                self.assertEqual(len(set(srcs)), 12)
                self.assertIn("flood/big.txt", srcs)
                # control: without the source-capped window the flood owns every seed
                with patch.object(engine, "_source_capped_dense_positions",
                                  return_value=np.zeros(0, dtype=np.int64)):
                    ctrl = atlas.orient(q, k=12, n_seeds=12, steps=steps, max_per_source=1)
                self.assertLess(len({p.source_id for p in ctrl.pointers}), 12)
        # literal 200 + 15 fixture, and the real MCP default path (k=12, n_seeds=max(8, k), max_per_source=1)
        from atlas.mcp_orient import OrientServer

        for background in (False, True):
            atl = self._flood_atlas(background=background)
            for steps in (0, 3):
                res = atl.orient(q, k=12, n_seeds=12, steps=steps, max_per_source=1)
                self.assertEqual(len({p.source_id for p in res.pointers}), 12, (background, steps))
            out = OrientServer(atl).call_orient({"query": q})["structuredContent"]
            self.assertEqual(len({p["source_id"] for p in out["pointers"]}), 12, background)

    def test_center_multivec_runs_on_every_orient_path(self) -> None:
        atlas = self._flood_atlas()
        q = "vendor invoice reconciliation payment; invoice note schedule"
        for kw in ({"steps": 0}, {}, {"sig_2hop": True, "hop2_quota": 2}, {"evidence_set": True},
                   {"evidence_set": True, "sig_2hop": True}, {"hybrid_bm25": True, "folder_diversity": True},
                   {"subqueries": ["vendor invoice"], "max_per_source": 1}):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                res = atlas.orient(q, k=6, center_multivec=True, **kw)
                self.assertTrue(res.pointers)

    def test_empty_multivec_orient_uses_dense_fallback(self) -> None:
        enc = HashingEncoder(dim=64, seed=5)
        units = [u for source_id, data in _corpus(8) for u in chunk_bytes(source_id, data)]
        routing, _ = enc.encode_units([u.text for u in units], max_subspans=0)
        empty = [np.empty((0, routing.shape[1]), dtype=np.float32) for _ in units]
        snap = AtlasSnapshot.build_from_precomputed(
            units, routing, empty, encoder_id=enc.model_id, enable_moments=False)
        atlas = Atlas(snap, enc)
        for center_multivec in (False, True):
            with self.subTest(center_multivec=center_multivec):
                res = atlas.orient("ledger subsystem", k=4, evidence_set=True, tail_sources=4,
                                   center_multivec=center_multivec)
                self.assertTrue(res.pointers)

    def test_uncapped_never_runs_capped_window(self) -> None:
        import atlas.engine as engine

        atlas = self._flood_atlas()
        q = "vendor invoice reconciliation payment"
        paths = ({"steps": 0}, {}, {"sig_2hop": True, "hop2_quota": 2}, {"evidence_set": True},
                 {"hybrid_bm25": True, "folder_diversity": True})
        before = {i: atlas.orient(q, k=6, **kw).to_dict() for i, kw in enumerate(paths)}
        with patch.object(engine, "_source_capped_dense_positions", side_effect=AssertionError("capped ran")):
            for i, kw in enumerate(paths):
                for cap in (None, 0):
                    after = atlas.orient(q, k=6, max_per_source=cap, center_multivec=False, **kw).to_dict()
                    for d in (before[i], after):
                        d["funnel"].pop("route_ms", None)
                    self.assertEqual(after, before[i], (kw, cap))

    def test_sha_collapse_refills_capped_seeds(self) -> None:
        import atlas.engine as engine

        enc = HashingEncoder(dim=64, seed=13)
        same = b"refund policy thirty days purchase receipt window\n"
        files = {f"copy{i:02d}/policy.txt": same for i in range(12)}
        files.update({f"other{j:02d}/note.txt": f"refund policy note {_WORDS[j]} {_WORDS[j + 3]}\n".encode()
                      for j in range(12)})
        files.update({f"bg{j:02d}/x.txt": f"{' '.join(_WORDS[j:j + 5])} unrelated\n".encode() for j in range(20)})
        atlas = Atlas(AtlasSnapshot.build_from_sources(sorted(files.items()), enc), enc)
        st = atlas.head().payload
        bm25 = atlas._bm25_for(st)
        picks: list[np.ndarray] = []
        real = engine._source_capped_dense_positions

        def spy(*a, **kw):
            out = real(*a, **kw)
            picks.append(out)
            return out

        q = "refund policy thirty days purchase"
        okw = dict(steps=0, alpha=0.45, frontier_cap=512, edge_budget=16384, transport_quota=0,
                   empty_seed_floor=0.05, drop_warn_threshold=0.35)
        with patch.object(engine, "_source_capped_dense_positions", side_effect=spy):
            res = atlas._orient_once(q, enc.encode_queries([q])[0], st, k=8, n_seeds=8, max_per_source=1,
                                     sha_index=bm25, **okw)
        self.assertEqual(res.funnel.n_seeds, 8)  # the 12 exact copies collapse to one seed, others refill
        groups = [int(bm25.sha_group[int(p)]) for p in picks[0]]
        self.assertEqual(len(groups), len(set(groups)))  # capped picks are already sha-distinct
        shas = [p.sha256 for p in res.pointers]
        self.assertEqual(len(shas), len(set(shas)))
        self.assertEqual(len({p.source_id for p in res.pointers}), 8)

    def test_evidence_seed_caps_use_canonical_sha_source(self) -> None:
        enc = HashingEncoder(dim=64, seed=13)
        q = "refund policy thirty days purchase receipt window"
        width = 112
        scoring_copies: list[tuple[str, bytes]] = []
        canonical_chunks: list[str] = []
        for i in range(40):  # > top_d=32: scoring-copy diversity used to crowd out every other source
            text = (q + f" distinct evidence token{i:02d} "
                    + " ".join(_WORDS[i % 26:(i % 26) + 3])).ljust(width - 1) + "\n"
            scoring_copies.append((f"a{i:02d}/score.txt", text.encode()))
            canonical_chunks.append(text)
        sources = sorted(scoring_copies + [("z/shared.txt", "".join(canonical_chunks).encode())])
        sources += [
            (f"b{j:02d}/note.txt", (f"refund policy note {_WORDS[j]} {_WORDS[j + 3]}")
             .ljust(width - 1).encode() + b"\n")
            for j in range(16)
        ]
        atlas = Atlas(AtlasSnapshot.build_from_sources(
            sources, enc, min_bytes=1, max_bytes=width, max_subspans=1), enc)
        res = atlas.orient(q, k=8, n_seeds=8, steps=0, max_per_source=1,
                           evidence_set=True, transport_quota=0)
        srcs = [p.source_id for p in res.pointers]
        self.assertEqual(len(srcs), 8)
        self.assertEqual(len(set(srcs)), 8)  # distinct evidence refills after canonical-source charging
        self.assertEqual(srcs.count("z/shared.txt"), 1)
        self.assertTrue(any(s.startswith("b") for s in srcs))

    def test_bm25_canonical_sha_map_is_cached_read_only_and_supports_hand_built_pins(self) -> None:
        import atlas.engine as engine

        enc = HashingEncoder(dim=32, seed=23)
        same = b"identical refund policy evidence"
        atlas = Atlas(AtlasSnapshot.build_from_sources([
            ("a/copy.txt", same), ("z/copy.txt", same), ("m/other.txt", b"different routing evidence"),
        ], enc), enc)
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        self.assertIs(atlas._bm25_for(state), bm25)
        self.assertEqual(bm25.sha_canonical_pos.dtype, np.dtype(np.int64))
        self.assertFalse(bm25.sha_canonical_pos.flags.writeable)

        expected = np.arange(state.n_active, dtype=np.int64)
        for g in range(len(bm25.sha_size)):
            members = bm25.sha_members(g)
            rep = max(
                (int(state.active_ids[int(p)]) for p in members),
                key=lambda uid: (state.pointers[uid].source_id, -uid),
            )
            expected[members] = int(state.id_to_pos[rep])
        np.testing.assert_array_equal(bm25.sha_canonical_pos, expected)

        fallback = engine._BinaryBM25(replace(state, p_src=None, src_names=()))
        np.testing.assert_array_equal(fallback.sha_canonical_pos, expected)

    def _sha_twin_pin(self, twin: str):
        enc = HashingEncoder(dim=32, seed=23)
        same = b"identical refund policy evidence"
        atlas = Atlas(AtlasSnapshot.build_from_sources([
            ("a/copy.txt", same), (twin, same), ("m/other.txt", b"different routing evidence"),
        ], enc), enc)
        state = atlas.head().payload
        pos = {state.pointers[int(u)].source_id: i for i, u in enumerate(state.active_ids)}
        q = "identical refund policy evidence"
        okw = dict(k=3, n_seeds=3, steps=0, alpha=0.45, frontier_cap=512, edge_budget=16384, transport_quota=0,
                   empty_seed_floor=0.0, drop_warn_threshold=0.35)
        return atlas, state, atlas._bm25_for(state), pos, q, enc.encode_queries([q])[0], okw

    def test_grouped_capped_seeds_charge_permitted_public_twin_over_withheld_twin(self) -> None:
        import atlas.engine as engine

        hid = "sk_live_abcdefgh/copy.txt"  # sorts after the public twin: greatest-source alone picks it
        atlas, state, bm25, pos, q, vec, okw = self._sha_twin_pin(hid)
        self.assertTrue(engine._is_public_secret_path(hid, state.tokenizer_version))
        self.assertEqual(bm25.sha_group[pos[hid]], bm25.sha_group[pos["a/copy.txt"]])
        self.assertEqual(int(bm25.sha_canonical_pos[pos[hid]]), pos["a/copy.txt"])
        calls: list[tuple] = []
        real = engine._source_capped_dense_positions
        with patch.object(engine, "_source_capped_dense_positions",
                          side_effect=lambda *a, **kw: calls.append(a) or real(*a, **kw)):
            res = atlas._orient_once(q, vec, state, max_per_source=1, sha_index=bm25, **okw)
        self.assertEqual(int(calls[0][1][pos[hid]]), int(state._pos_src_idx[pos["a/copy.txt"]]))
        self.assertNotIn(hid, [p.source_id for p in res.pointers])

    def test_orient_once_rejects_sha_index_from_another_pin_before_ranking(self) -> None:
        import types
        import atlas.engine as engine

        atlas, state, bm25, _, q, vec, okw = self._sha_twin_pin("z/copy.txt")
        other = replace(state)
        impostor = types.SimpleNamespace(
            _state_ref=lambda: state, sha_group=bm25.sha_group, sha_canonical_pos=bm25.sha_canonical_pos,
        )
        dead_bm25 = engine._BinaryBM25(replace(state))
        dead_bm25._state_ref = lambda: None  # simulates garbage-collected pin
        with patch.object(engine, "_ensure_cartography", side_effect=AssertionError("ranked")):
            for bad_state, bad_idx in ((other, bm25), (state, impostor), (state, dead_bm25)):
                for cap in (None, 1):
                    with self.subTest(idx=type(bad_idx).__name__, cap=cap), \
                            self.assertRaisesRegex(ValueError, "Invalid SHA index or index from another pin"):
                        atlas._orient_once(q, vec, bad_state, max_per_source=cap, sha_index=bad_idx, **okw)

    def test_grouped_capped_matches_uncapped_when_canonical_twin_is_request_suppressed(self) -> None:
        import atlas.engine as engine

        enc = HashingEncoder(dim=32, seed=23)
        same = b"identical refund policy evidence " * 14 + b"\n\n"  # exact byte-identical chunk 0 in both files
        other_z = b"z secondary refund policy clause " * 14
        atlas = Atlas(AtlasSnapshot.build_from_sources([
            ("a/copy.txt", same),
            ("z/copy.txt", same + other_z),
            ("m/other.txt", b"different routing evidence"),
        ], enc, max_bytes=520, min_bytes=200), enc)
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        a_pos = next(i for i, u in enumerate(state.active_ids) if state.pointers[int(u)].source_id == "a/copy.txt")
        z_positions = [i for i, u in enumerate(state.active_ids) if state.pointers[int(u)].source_id == "z/copy.txt"]
        self.assertGreaterEqual(len(z_positions), 2)
        canon = int(bm25.sha_canonical_pos[a_pos])
        self.assertIn(canon, z_positions)
        z_other = next(i for i in z_positions if i != canon)
        self.assertNotEqual(int(bm25.sha_group[z_other]), int(bm25.sha_group[a_pos]))
        q = "identical refund policy evidence"
        vec = enc.encode_queries([q])[0]
        okw = dict(k=2, n_seeds=2, steps=0, alpha=0.45, frontier_cap=512, edge_budget=16384, transport_quota=0,
                   empty_seed_floor=0.0, drop_warn_threshold=0.35)
        engine._ensure_cartography(state)
        eligible = state._pos_safe_mask.copy()
        eligible[canon] = False
        # Direct _orient_once (binding cap k=2, n_seeds=2): z_other outranks m/other.txt uncapped, but under
        # max_per_source=1 surviving twin a/copy.txt charges canonical source z/copy.txt, displacing z_other!
        uncapped = atlas._orient_once(q, vec, state, max_per_source=None, sha_index=bm25,
                                      exclude_units={int(state.active_ids[canon])}, eligible_mask=eligible, **okw)
        capped = atlas._orient_once(q, vec, state, max_per_source=1, sha_index=bm25,
                                    exclude_units={int(state.active_ids[canon])}, eligible_mask=eligible, **okw)
        self.assertEqual([p.source_id for p in uncapped.pointers], ["a/copy.txt", "z/copy.txt"])
        self.assertEqual([p.source_id for p in capped.pointers], ["a/copy.txt", "m/other.txt"])
        # Full evidence-set route (exercises group_rep): opening canonical z/copy.txt under an occurrence-sensitive
        # version comparison keeps the unopened a/copy.txt twin visible via group_rep and still enforces the cap.
        canon_ptr = state.pointers[int(state.active_ids[canon])]
        receipt = {
            "source_id": canon_ptr.source_id, "byte_start": canon_ptr.byte_start, "byte_end": canon_ptr.byte_end,
            "sha256": canon_ptr.sha256, "epoch_id": state.epoch_id, "data_version": state.data_version,
        }
        ev = atlas.orient("compare versions identical refund policy evidence", k=2, evidence_set=True,
                          hybrid_bm25=True, max_per_source=1, opened=[receipt])
        self.assertIn("a/copy.txt", [p.source_id for p in ev.pointers])
        self.assertNotIn(int(state.active_ids[canon]), [p.unit_id for p in ev.pointers])

    def test_candidate_tail_preserves_top_k_excludes_sha_groups_and_reserves_dense_slots(self) -> None:
        import atlas.engine as engine

        enc = HashingEncoder(dim=64, seed=29)
        same = b"refund policy thirty days purchase receipt"
        files = {"a/policy.txt": same, "z/copy.txt": same}
        files.update({
            f"note{i:02d}.txt": f"refund policy note {i} unique_{i} routing evidence".encode()
            for i in range(48)
        })
        files["zz/dense.txt"] = b"refund policy dense reserve target evidence"
        atlas = Atlas(AtlasSnapshot.build_from_sources(sorted(files.items()), enc, max_degree=0), enc)
        query = "refund policy thirty days purchase"
        kw = dict(k=2, n_seeds=8, steps=0, evidence_set=True, max_per_source=1)
        base = atlas.orient(query, tail_sources=0, **kw)
        tailed = atlas.orient(query, tail_sources=24, **kw)

        self.assertEqual(base.candidate_tail, ())
        self.assertEqual(
            (tailed.pointers, tailed.pointer_roles, tailed.pointer_scores),
            (base.pointers, base.pointer_roles, base.pointer_scores),
        )
        self.assertGreater(len(tailed.candidate_tail), 0)
        self.assertLessEqual(len(tailed.candidate_tail), 24)
        self.assertEqual(len(set(tailed.candidate_tail)), len(tailed.candidate_tail))
        self.assertTrue({p.source_id for p in tailed.pointers}.isdisjoint(tailed.candidate_tail))
        self.assertTrue({"a/policy.txt", "z/copy.txt"}.isdisjoint(tailed.candidate_tail))
        self.assertEqual(atlas.orient(query, k=2, tail_sources=24).candidate_tail, ())

        state = atlas.head().payload
        target_uid = int(state.active_ids[-1])
        target_source = state.pointers[target_uid].source_id
        real = engine._source_capped_dense_positions

        def reserve_target(dense, src_pos, n_src, top_m, per_source_cap):
            if top_m == 64:
                return np.asarray([state.n_active - 1], dtype=np.int64)
            return real(dense, src_pos, n_src, top_m, per_source_cap)

        with patch.object(engine, "_source_capped_dense_positions", side_effect=reserve_target):
            reserved = atlas.orient(query, tail_sources=4, **kw)
        self.assertEqual(len(reserved.candidate_tail), 4)
        self.assertIn(target_source, reserved.candidate_tail)

        abstained = atlas.orient(query, empty_seed_floor=float("inf"), tail_sources=24, **kw)
        self.assertFalse(abstained.pointers)
        self.assertEqual(abstained.candidate_tail, ())
        with self.assertRaisesRegex(ValueError, "tail_sources >= 0"):
            atlas.orient(query, tail_sources=-1, **kw)

    def test_candidate_tail_maps_dense_active_positions_after_withdrawal(self) -> None:
        import atlas.engine as engine

        enc = HashingEncoder(dim=64, seed=30)
        sources = [
            (f"doc_{i}.txt", f"record {i} unique_token_{i} routing evidence".encode())
            for i in range(6)
        ]
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc, max_degree=0), enc)
        atlas.maintain(withdraw_sources=["doc_1.txt"])
        state = atlas.head().payload
        self.assertEqual(state.max_degree, 0)
        self.assertEqual(state.active_ids.tolist(), [0, 2, 3, 4, 5])
        self.assertEqual(int(state.id_to_pos[1]), -1)
        target_pos = 1
        target_uid = int(state.active_ids[target_pos])
        real = engine._source_capped_dense_positions

        def reserve_target(dense, src_pos, n_src, top_m, per_source_cap):
            if top_m == 64:
                return np.asarray([target_pos], dtype=np.int64)
            return real(dense, src_pos, n_src, top_m, per_source_cap)

        with patch.object(engine, "_source_capped_dense_positions", side_effect=reserve_target):
            result = atlas.orient(
                "unique_token_0", k=1, n_seeds=2, steps=0, evidence_set=True,
                max_per_source=1, tail_sources=1,
            )
        self.assertEqual(result.candidate_tail, (state.pointers[target_uid].source_id,))
        self.assertEqual(result.candidate_tail, ("doc_2.txt",))

    def test_encode_and_route_timing_are_disjoint_including_hop2(self) -> None:
        import atlas.engine as engine

        now = [0.0]

        class TimedEncoder(HashingEncoder):
            def encode_queries(self, queries):
                now[0] += 0.010
                return super().encode_queries(queries)

        enc = TimedEncoder(dim=32, seed=31)
        atlas = Atlas(AtlasSnapshot.build_from_sources([
            ("a.txt", b"refund policy alpha clue"),
            ("b.txt", b"refund routing beta clue"),
        ], enc), enc)
        with (
            patch.object(engine.time, "perf_counter", side_effect=lambda: now[0]),
            patch.object(engine, "signature_clue", return_value="alpha beta"),
        ):
            two_hop = atlas.orient(
                "refund policy", k=2, evidence_set=True, sig_2hop=True, hop2_quota=1,
            )
            self.assertAlmostEqual(two_hop.encode_ms, 20.0, places=6)
            self.assertAlmostEqual(two_hop.funnel.route_ms, 0.0, places=6)

            now[0] = 0.0
            one_hop = atlas.orient("refund policy", k=2)
            self.assertAlmostEqual(one_hop.encode_ms, 10.0, places=6)
            self.assertAlmostEqual(one_hop.funnel.route_ms, 0.0, places=6)

    def test_publication_churn_accumulates_all_hop2_encoding_and_routing(self) -> None:
        import atlas.engine as engine

        for abort, route_ms in ((False, 7.0), (True, 7.0), (True, 0.0)):
            with self.subTest(abort=abort, route_ms=route_ms):
                now = [0.0]

                class TimedEncoder(HashingEncoder):
                    def encode_queries(self, queries):
                        now[0] += 0.010
                        return super().encode_queries(queries)

                enc = TimedEncoder(dim=32, seed=32)
                atlas = Atlas(AtlasSnapshot.build_from_sources([
                    ("a.txt", b"refund policy alpha clue"),
                    ("b.txt", b"refund routing beta clue"),
                ], enc), enc)
                original = atlas._evidence_once
                attempts = 0

                def churn_after_attempt(*args, **kwargs):
                    nonlocal attempts
                    result = original(*args, **kwargs)
                    now[0] += 0.007 if route_ms else 0.0
                    result = replace(result, funnel=replace(
                        result.funnel, route_ms=result.funnel.route_ms + route_ms,
                    ))
                    attempts += 1
                    if abort or attempts == 1:
                        atlas.maintain(add_or_edit_sources=[(
                            f"churn_{attempts}.txt", f"revision {attempts} routing evidence".encode(),
                        )])
                        now[0] += 0.005
                    return result

                atlas._evidence_once = churn_after_attempt  # type: ignore[method-assign]
                with (
                    patch.object(engine.time, "perf_counter", side_effect=lambda: now[0]),
                    patch.object(engine, "signature_clue", return_value="alpha beta"),
                ):
                    result = atlas.orient(
                        "refund policy", k=2, evidence_set=True, sig_2hop=True, hop2_quota=1,
                    )
                self.assertEqual(attempts, 2)
                self.assertEqual(result.partial, abort)
                self.assertAlmostEqual(result.encode_ms, 30.0, places=6)
                self.assertAlmostEqual(result.funnel.route_ms, 2.0 * route_ms, places=6)

    def test_center_rows_borderline_norm_matches_center_vector_bitwise(self) -> None:
        enc = HashingEncoder(dim=8, seed=3)
        st = Atlas(AtlasSnapshot.build_from_sources(_corpus(6), enc), enc).head().payload
        cutoff = np.float32(1e-8)
        rows = np.zeros((4, 8), dtype=np.float32)
        rows[:, 0] = [cutoff, np.nextafter(cutoff, np.float32(0)),
                      np.nextafter(cutoff, np.float32(1)), np.float32(0)]
        whiten = np.diag(np.full(8, 2.0, dtype=np.float32))
        whiten[0, 0] = 1.0  # non-identity W, while preserving the exact borderline first-axis norm
        for w in (None, whiten):
            with self.subTest(whiten=w is not None):
                state = replace(st, center=np.zeros(8, dtype=np.float32), whiten_w0=w)
                batched = state.center_rows(rows)
                single = np.stack([state.center_vector(row) for row in rows])
                np.testing.assert_array_equal(batched, single)
                # float32(1e-8) is below Python-float 1e-8: scalar semantics require raw fallback.
                np.testing.assert_array_equal(batched[0], rows[0])
        # Dense (non-diagonal) whitening matrix must ALSO match repeated center_vector bitwise
        rng = np.random.default_rng(17)
        dense_w = rng.standard_normal((64, 64)).astype(np.float32) * np.float32(0.15)
        dense_c = rng.standard_normal(64).astype(np.float32) * np.float32(0.2)
        dense_x = rng.standard_normal((8, 64)).astype(np.float32)
        dense_x[0] = dense_c  # exact zero post-center row
        st_dense = replace(st, center=dense_c, whiten_w0=dense_w)
        np.testing.assert_array_equal(
            st_dense.center_rows(dense_x),
            np.stack([st_dense.center_vector(r) for r in dense_x]),
        )

    def test_center_multivec_matches_dense_for_single_subspan(self) -> None:
        for whiten in (False, True):
            with self.subTest(whiten=whiten):
                enc = HashingEncoder(dim=64, seed=3)
                snap = AtlasSnapshot.build_from_sources(_corpus(30), enc, max_subspans=1, whiten=whiten)
                atlas = Atlas(snap, enc)
                st = atlas.head().payload
                self.assertEqual(st.whiten_w0 is not None, whiten)
                q = "ledger subsystem beta_1 token"
                q_raw = enc.encode_queries([q])[0]
                q_cent = st.center_vector(q_raw)
                for uid in st.active_ids[:10]:
                    mv = st.multivec(int(uid))
                    self.assertEqual(mv.shape[0], 1)
                    dense = float(st.z_for(int(uid)) @ q_cent)
                    self.assertAlmostEqual(float(st.center_rows(mv)[0] @ q_cent), dense, delta=0.03)
                    np.testing.assert_allclose(st.center_rows(mv)[0], st.center_vector(mv[0]), atol=1e-5)
                # near-zero guard: a row at the epoch center falls back to the raw row, like center_vector
                M = np.stack([st.center, q_raw]).astype(np.float32)
                out = st.center_rows(M)
                np.testing.assert_array_equal(out[0], st.center_vector(st.center))
                np.testing.assert_allclose(out[1], q_cent, atol=1e-6)
                # orient(center_multivec=True) changes only the 0.20 * MaxSim term (steps=0 scores)
                raw = atlas.orient(q, k=6, steps=0)
                cen = atlas.orient(q, k=6, steps=0, center_multivec=True)
                s_raw = dict(zip((p.unit_id for p in raw.pointers), raw.pointer_scores))
                s_cen = dict(zip((p.unit_id for p in cen.pointers), cen.pointer_scores))
                common = set(s_raw) & set(s_cen)
                self.assertTrue(common)
                for uid in common:
                    mv = st.multivec(uid)
                    delta = 0.20 * (max(float(np.max(st.center_rows(mv) @ q_cent)), 0.0)
                                    - max(float(np.max(mv @ q_raw)), 0.0))
                    self.assertAlmostEqual(s_cen[uid] - s_raw[uid], delta, places=5)


class _TrackAEncoder(HashingEncoder):
    def __init__(self, vectors: dict[str, np.ndarray], default: np.ndarray) -> None:
        self._track_default = np.asarray(default, dtype=np.float32)
        self._track_default /= np.linalg.norm(self._track_default)
        self._track_vectors = {
            text: np.asarray(vector, dtype=np.float32) / np.linalg.norm(vector)
            for text, vector in vectors.items()
        }
        super().__init__(dim=len(self._track_default), seed=101)

    def encode_queries(self, queries):
        return np.stack([self._track_vectors.get(q, self._track_default) for q in queries])


def _track_a_atlas(
    raw: dict[str, list[float]], z: dict[str, list[float]],
    queries: dict[str, list[float]] | None = None, default: list[float] | None = None,
    source_ids: dict[str, str] | None = None, contents: dict[str, bytes] | None = None,
) -> Atlas:
    names = list(raw)
    X = np.asarray([raw[name] for name in names], dtype=np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Z = np.asarray([z[name] for name in names], dtype=np.float32)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    enc = _TrackAEncoder(
        {text: np.asarray(v, dtype=np.float32) for text, v in (queries or {}).items()},
        np.asarray(default if default is not None else X[0], dtype=np.float32),
    )
    units = [
        chunk_bytes(
            (source_ids or {}).get(name, name),
            (contents or {}).get(name, f"controlled evidence for {name}".encode()),
        )[0]
        for name in names
    ]
    snap = AtlasSnapshot.build_from_precomputed(
        units, X, [row[None, :] for row in X], encoder_id=enc.model_id,
        enable_moments=False, max_degree=0,
    )
    n = len(names)
    snap._X[:n] = X
    snap._Zb[:n] = Z
    snap.mu_epoch = np.zeros(X.shape[1], dtype=np.float32)
    snap.whiten_w0 = np.eye(X.shape[1], dtype=np.float32)
    snap.whiten = True
    snap._zcache = None
    return Atlas(snap, enc)


class TestSlotLedger(unittest.TestCase):
    def _ledger(self, max_per_source: int | None = 1):
        from atlas.engine import _SlotLedger

        atlas = _track_a_atlas(
            raw={
                "u0": [1.0, 0.0], "u1": [1.0, 0.0],
                "u2": [0.8, 0.2], "u3": [-1.0, 0.0],
            },
            z={
                "u0": [1.0, 0.0], "u1": [1.0, 0.0],
                "u2": [0.8, 0.2], "u3": [-1.0, 0.0],
            },
            source_ids={"u0": "a/shared.txt", "u1": "b/one.txt",
                        "u2": "a/shared.txt", "u3": "c/off_pool.txt"},
        )
        state = atlas.head().payload
        cand = [0, 1]
        idx = {u: i for i, u in enumerate(cand)}
        zc = np.stack([state.z_for(u) for u in cand])
        rc = np.stack([state.raw_for(u) for u in cand])
        srcs = {u: state.pointers[u].source_id for u in cand}
        ledger = _SlotLedger(
            state, cand, idx, zc, rc, srcs, lambda u: u, lambda _u, _v: 1.0,
            lexical_only=False, tail_lift=True, use_raw=True, max_per_source=max_per_source,
        )
        return ledger

    def test_off_pool_rare_dense_and_hop2_admissions_extend_bookkeeping(self) -> None:
        for lane, uid in (("rare", 2), ("dense", 3), ("hop2", 2)):
            with self.subTest(lane=lane):
                ledger = self._ledger()
                ledger.take(0)
                old_zc = ledger.zc.copy()
                old_max_cos = ledger.max_cos.copy()
                ledger.admit(uid)
                self.assertEqual(ledger.selected, [0, uid])
                self.assertEqual(ledger.chosen, {0, uid})
                self.assertEqual(ledger.chosen_groups, {0, uid})
                self.assertEqual(ledger.cand, [0, 1, uid])
                self.assertEqual(ledger.idx[uid], 2)
                self.assertEqual(ledger.zc.shape, (3, 2))
                self.assertEqual(ledger.rc.shape, (3, 2))
                self.assertEqual(ledger.max_cos.shape, (3,))
                self.assertEqual(ledger.tl_redundant.tolist(), [False, True, False])
                np.testing.assert_array_equal(ledger.zc[:2], old_zc)
                np.testing.assert_array_equal(ledger.max_cos[:2], old_max_cos)
                self.assertFalse(ledger.tl_redundant[2])

    def test_capped_and_uncapped_fill_and_cad21_coverage(self) -> None:
        capped = self._ledger(max_per_source=1)
        capped.take(0)
        self.assertFalse(capped.under_cap(2))
        self.assertTrue(capped.under_cap(1))
        self.assertTrue(capped.under_cap(3))
        capped.take(1)
        self.assertEqual(capped.src_counts, {"a/shared.txt": 1, "b/one.txt": 1})

        uncapped = self._ledger(max_per_source=None)
        uncapped.take(0)
        self.assertTrue(uncapped.under_cap(2))

        covered = self._ledger()
        covered.configure_cad21(
            active=True, row={0: 0, 1: 1},
            posts=[(np.array([2]), np.zeros(0, dtype=np.int64)),
                   (np.zeros(0, dtype=np.int64), np.array([3]))],
            cov=np.zeros(2, dtype=np.int32), hits=np.eye(2, dtype=np.int32),
        )
        covered.take(0)
        np.testing.assert_array_equal(covered.cad21_cov, [1, 0])
        covered.admit(2)
        np.testing.assert_array_equal(covered.cad21_cov, [2, 0])
        covered.admit(3)
        np.testing.assert_array_equal(covered.cad21_cov, [2, 1])

    def test_pin_retry_constructs_an_independent_ledger(self) -> None:
        import atlas.engine as engine

        atlas = _track_a_atlas(
            raw={"a": [1.0, 0.0], "b": [0.0, 1.0]},
            z={"a": [1.0, 0.0], "b": [0.0, 1.0]},
        )
        original = atlas._evidence_once
        real_ledger = engine._SlotLedger
        ledgers = []
        attempts = 0

        def ledger_spy(*args, **kwargs):
            ledger = real_ledger(*args, **kwargs)
            ledgers.append(ledger)
            return ledger

        def churn_after_first_attempt(*args, **kwargs):
            nonlocal attempts
            result = original(*args, **kwargs)
            attempts += 1
            if attempts == 1:
                atlas.maintain(add_or_edit_sources=[("c.txt", b"new controlled evidence")])
            return result

        atlas._evidence_once = churn_after_first_attempt  # type: ignore[method-assign]
        with patch.object(engine, "_SlotLedger", side_effect=ledger_spy):
            result = atlas.orient(
                "controlled evidence", k=2, evidence_set=True, steps=0, empty_seed_floor=0.0,
            )
        self.assertEqual(attempts, 2)
        self.assertEqual(len(ledgers), 2)
        self.assertIsNot(ledgers[0], ledgers[1])
        self.assertIsNot(ledgers[0].selected, ledgers[1].selected)
        self.assertIsNot(ledgers[0].chosen, ledgers[1].chosen)
        self.assertFalse(result.partial)
        self.assertEqual({p.unit_id for p in result.pointers}, set(ledgers[1].selected))


class TrackASelectionTests(unittest.TestCase):
    def _evidence(self, atlas: Atlas, texts: list[str], k: int, max_per_source: int | None = None):
        return atlas._evidence_once(
            texts[0], texts[1:], atlas.encoder.encode_queries(texts), atlas.head().payload, k=k,
            hybrid_bm25=False, folder_diversity=False, max_per_source=max_per_source,
            residual=False, orient_kw=dict(
                n_seeds=8, steps=0, alpha=0.45, frontier_cap=512, edge_budget=16384,
                transport_quota=6, empty_seed_floor=0.05, drop_warn_threshold=0.35,
                center_multivec=False,
            ), dedup_revisions=True,
        )

    def test_pin_raw_vectors_are_detached_and_vector_access_is_bounds_checked(self) -> None:
        atlas = _track_a_atlas(
            raw={"docs/a.txt": [1.0, 0.0]}, z={"docs/a.txt": [1.0, 0.0]},
        )
        state = atlas.head().payload
        self.assertFalse(np.shares_memory(state.raw_x, atlas.snapshot._X))
        self.assertFalse(state.raw_for(0).flags.writeable)
        self.assertFalse(state.z_for(0).flags.writeable)
        self.assertEqual(state.tok_off.dtype, np.int64)
        self.assertEqual(state.tok_tid.dtype, np.int32)
        self.assertFalse(state.tok_off.flags.writeable)
        self.assertFalse(state.tok_tid.flags.writeable)
        self.assertFalse(np.shares_memory(state.tok_off, atlas.snapshot._tok_off))
        self.assertFalse(np.shares_memory(state.tok_tid, atlas.snapshot._tok_tid))
        token_ids = state.token_ids_for(0)
        self.assertIsNotNone(token_ids)
        self.assertFalse(token_ids.flags.writeable)
        np.testing.assert_array_equal(token_ids, np.sort(token_ids))
        self.assertIsNone(replace(state, tok_off=None).token_ids_for(0))
        self.assertIsNone(state.token_ids_for(-1))
        self.assertIsNone(state.token_ids_for(len(state.id_to_pos)))
        for accessor in (state.raw_for, state.z_for):
            for bad_uid in (-1, len(state.id_to_pos)):
                with self.subTest(accessor=accessor.__name__, bad_uid=bad_uid):
                    with self.assertRaises((IndexError, KeyError)):
                        accessor(bad_uid)

        live_before = atlas.snapshot._X.copy()
        state.raw_x.setflags(write=True)  # deliberately make the detached pin writable
        state.raw_x[0, 0] = 99.0
        np.testing.assert_array_equal(atlas.snapshot._X, live_before)
        live_z_before = atlas.snapshot._Zb.copy()
        state.z_matrix.setflags(write=True)
        state.z_matrix[0, 0] = 99.0
        np.testing.assert_array_equal(atlas.snapshot._Zb, live_z_before)
        z_row = state.z_for(0)
        z_row.setflags(write=True)
        z_row[0] = 98.0
        np.testing.assert_array_equal(atlas.snapshot._Zb, live_z_before)

    def test_dual_metric_revision_cluster_promotes_final_and_new_year(self) -> None:
        pre, final = "filings/PRE_14A_2025-04-01.txt", "filings/DEF_14A_2025-05-01.txt"
        atlas = _track_a_atlas(
            raw={pre: [1.0, 0.0, 0.0], final: [0.95, math.sqrt(1.0 - 0.95 ** 2), 0.0],
                 "other/context.txt": [0.0, 0.0, 1.0]},
            z={pre: [1.0, 0.0, 0.0], final: [0.0, 1.0, 0.0],
               "other/context.txt": [0.0, 0.0, 1.0]},
            default=[0.98, 0.15, 0.05],
        )
        state = atlas.head().payload
        uid = {state.pointers[int(u)].source_id: int(u) for u in state.active_ids}
        self.assertFalse(state.raw_x.flags.writeable)
        self.assertLess(float(state.z_for(uid[pre]) @ state.z_for(uid[final])), 0.4)
        self.assertGreater(float(state.raw_for(uid[pre]) @ state.raw_for(uid[final])), 0.85)
        np.testing.assert_array_equal(replace(state, raw_x=None).raw_for(uid[pre]), state.z_for(uid[pre]))
        np.testing.assert_array_equal(
            replace(state, raw_x=np.zeros_like(state.raw_x)).raw_for(uid[pre]), state.z_for(uid[pre]),
        )

        kw = dict(k=1, evidence_set=True, steps=0, empty_seed_floor=0.0, tail_sources=3)
        legacy = atlas.orient("current filing", **kw)
        self.assertEqual(legacy.pointers[0].source_id, pre)
        self.assertIn(final, legacy.candidate_tail)
        promoted = atlas.orient("current filing", dedup_revisions=True, **kw)
        self.assertEqual(promoted.pointers[0].source_id, final)
        self.assertNotIn(pre, promoted.candidate_tail)
        self.assertIn(pre, promoted.sibling_sources[0])
        # The newer representative inherits the older revision's facet match.
        self.assertNotIn("UNCOVERED_FACET", promoted.warnings)

        penalty_kw = dict(k=2, evidence_set=True, steps=0, empty_seed_floor=0.0, dedup_revisions=True)
        penalized = atlas.orient("compare current filing", **penalty_kw)
        self.assertEqual([p.source_id for p in penalized.pointers], [pre, "other/context.txt"])
        with tempfile.TemporaryDirectory() as td:
            atlas.save(td)
            reopened = Atlas.load(td, encoder=atlas.encoder)
            self.assertEqual(
                [p.source_id for p in reopened.orient("compare current filing", **penalty_kw).pointers],
                [p.source_id for p in penalized.pointers],
            )
            self.assertFalse(reopened.head().payload.raw_x.flags.writeable)

        old, new = "filings/10-K_2022-03-01.txt", "filings/10-K_2026-03-01.txt"
        years = _track_a_atlas(
            raw={old: [1.0, 0.0], new: [0.9, math.sqrt(1.0 - 0.9 ** 2)]},
            z={old: [1.0, 0.0], new: [0.0, 1.0]}, default=[1.0, 0.1],
        )
        newer = years.orient("current annual report", k=1, evidence_set=True, steps=0,
                             empty_seed_floor=0.0, tail_sources=2, dedup_revisions=True)
        self.assertEqual(newer.pointers[0].source_id, new)
        self.assertNotIn(old, newer.candidate_tail)

        pinned_raw = state.raw_x.copy()
        atlas.maintain(withdraw_sources=[final])
        np.testing.assert_array_equal(state.raw_x, pinned_raw)
        self.assertEqual(state.raw_for(uid[final]).shape, (3,))
        with self.assertRaises(KeyError):
            atlas.head().payload.raw_for(uid[final])
        active = atlas.orient("current filing", dedup_revisions=True, **kw)
        self.assertNotIn(final, {p.source_id for p in active.pointers})
        self.assertNotIn(final, active.candidate_tail)

    def test_revision_cluster_vetoes_and_non_transitive_similarity(self) -> None:
        pre, final = "filings/PRE_14A_2025.txt", "filings/DEF_14A_2025.txt"
        atlas = _track_a_atlas(
            raw={pre: [1.0, 0.0], final: [0.95, math.sqrt(1.0 - 0.95 ** 2)]},
            z={pre: [1.0, 0.0], final: [0.0, 1.0]}, default=[1.0, 0.1],
        )
        for query in (
            "filing 2025", "compare filings", "filing versus prior draft", "year over year trend",
            "How did the filings differ?", "How are the two filings different?",
            "What changed between editions?", "filing differences",
            "changes between versions", "change from prior filing", "between years", "over time",
            "across years", "how filings evolved", "filing evolution", "historical filings", "YoY filing",
        ):
            with self.subTest(query=query):
                guarded = atlas.orient(query, k=1, evidence_set=True, steps=0, empty_seed_floor=0.0,
                                       tail_sources=2, dedup_revisions=True)
                self.assertEqual(guarded.pointers[0].source_id, pre)
                self.assertIn(final, guarded.candidate_tail)

        a, b, c = "filings/PRE_14A_2024.txt", "filings/DEF_14A_2025.txt", "filings/10-K_2020.txt"
        chain = _track_a_atlas(
            raw={a: [1.0, 0.0, 0.0], b: [0.8, 0.6, 0.0],
                 c: [0.5, math.sqrt(0.75), 0.0]},
            z={a: [1.0, 0.0, 0.0], b: [0.8, 0.2, 0.0], c: [0.0, 0.0, 1.0]},
            default=[1.0, 0.2, 0.1],
        )
        state = chain.head().payload
        uid = {state.pointers[int(u)].source_id: int(u) for u in state.active_ids}
        self.assertGreaterEqual(float(state.raw_for(uid[a]) @ state.raw_for(uid[b])), 0.78)
        self.assertGreaterEqual(float(state.raw_for(uid[b]) @ state.raw_for(uid[c])), 0.78)
        self.assertLess(float(state.raw_for(uid[a]) @ state.raw_for(uid[c])), 0.78)
        result = chain.orient("current filing", k=1, evidence_set=True, steps=0, empty_seed_floor=0.0,
                              tail_sources=3, dedup_revisions=True)
        self.assertEqual(result.pointers[0].source_id, b)
        self.assertIn(c, result.candidate_tail)
        self.assertNotIn(a, result.candidate_tail)

    def test_complete_linkage_rejects_middle_first_revision_chain(self) -> None:
        a, b, c = "filings/PRE_14A_2024.txt", "filings/DEF_14A_2025.txt", "filings/10-K_2020.txt"
        chain = _track_a_atlas(
            raw={a: [1.0, 0.0, 0.0], b: [0.8, 0.6, 0.0],
                 c: [0.5, math.sqrt(0.75), 0.0]},
            z={a: [0.8, 0.2, 0.0], b: [1.0, 0.1, 0.0], c: [0.1, 0.0, 1.0]},
            default=[1.0, 0.1, 0.1],
        )
        result = chain.orient(
            "current filing", k=1, evidence_set=True, steps=0, empty_seed_floor=0.0,
            tail_sources=3, dedup_revisions=True,
        )
        self.assertEqual(result.pointers[0].source_id, b)
        self.assertIn(c, result.candidate_tail)
        self.assertNotIn(a, result.candidate_tail)

    def test_assigned_revision_unit_never_joins_a_second_cluster(self) -> None:
        a, b, c = "filings/PRE_2024.txt", "filings/DEF_2025.txt", "filings/10-K_2026.txt"
        chain = _track_a_atlas(
            raw={a: [1.0, 0.0], b: [0.5, math.sqrt(0.75)], c: [math.sqrt(0.75), 0.5]},
            z={a: [1.0, 0.0], b: [0.9, 0.1], c: [0.8, 0.2]}, default=[1.0, 0.01],
        )
        result = chain.orient(
            "current filing", k=1, evidence_set=True, steps=0, empty_seed_floor=0.0,
            tail_sources=3, dedup_revisions=True,
        )
        self.assertEqual(result.pointers[0].source_id, c)
        self.assertIn(b, result.candidate_tail)
        self.assertNotIn(a, result.candidate_tail)
        self.assertIn(a, result.sibling_sources[0])

    def test_collapsed_unit_cannot_displace_eligible_hop2_bridge(self) -> None:
        old, final = "filings/PRE_2024.txt", "filings/DEF_2025.txt"
        seed, bridge = "seed/context.txt", "bridge/evidence.txt"
        atlas = _track_a_atlas(
            raw={
                old: [1.0, 0.0, 0.0, 0.0],
                final: [0.95, math.sqrt(1.0 - 0.95 ** 2), 0.0, 0.0],
                seed: [0.0, 0.0, 1.0, 0.0], bridge: [0.0, 0.0, 0.0, 1.0],
            },
            z={
                old: [1.0, 0.0, 0.0, 0.0], final: [0.9, 0.1, 0.0, 0.0],
                seed: [0.8, 0.2, 0.0, 0.0], bridge: [0.7, 0.3, 0.0, 0.0],
            },
            default=[1.0, 0.0, 0.0, 0.0],
        )
        with patch("atlas.engine.signature_clue", return_value="controlled evidence"):
            result = atlas.orient(
                "current filing", k=2, evidence_set=True, sig_2hop=True, hop1_seeds=2, hop2_quota=1,
                steps=0, empty_seed_floor=0.0, dedup_revisions=True,
            )
        roles = {p.source_id: role for p, role in zip(result.pointers, result.pointer_roles)}
        self.assertEqual(roles.get(bridge), "hop2")
        self.assertNotIn(old, roles)

    def test_collapsed_revision_unit_is_suppressed_but_unrelated_source_unit_can_reenter(self) -> None:
        old, final, other = "filings/PRE_2024.txt", "filings/DEF_2025.txt", "other/context.txt"
        atlas = _track_a_atlas(
            raw={
                "old_clustered": [1.0, 0.0, 0.0],
                "old_unclustered": [0.0, 0.0, 1.0],
                "final": [0.95, math.sqrt(1.0 - 0.95 ** 2), 0.0],
                "other": [0.0, 1.0, 0.0],
            },
            z={
                "old_clustered": [1.0, 0.0, 0.0],
                "old_unclustered": [0.9, 0.1, 0.0],
                "final": [0.8, 0.2, 0.0],
                "other": [0.7, 0.3, 0.0],
            },
            default=[1.0, 0.1, 0.0],
            source_ids={
                "old_clustered": old, "old_unclustered": old, "final": final, "other": other,
            },
        )
        for k in (1, 2):
            with self.subTest(k=k):
                result = atlas.orient(
                    "current filing", k=k, evidence_set=True, steps=0, empty_seed_floor=0.0,
                    tail_sources=4, dedup_revisions=True,
                )
                returned = {p.unit_id for p in result.pointers}
                self.assertEqual(result.pointers[0].source_id, final)
                self.assertNotIn(0, returned)  # old_clustered collapsed into final
                if k == 1:
                    self.assertIn(old, result.candidate_tail)  # old_unclustered remains eligible
                else:
                    self.assertIn(1, returned)  # unrelated non-boilerplate unit from the same source
                    self.assertNotIn(other, returned)

    def test_high_cosine_low_token_jaccard_does_not_collapse(self) -> None:
        readme, roadmap = "docs/README.md", "docs/ROADMAP.md"
        atlas = _track_a_atlas(
            raw={readme: [1.0, 0.0], roadmap: [0.8, 0.6]},
            z={readme: [1.0, 0.0], roadmap: [0.5, 0.5]}, default=[1.0, 0.1],
            contents={
                readme: b"alpha beta gamma delta epsilon zeta eta theta",
                roadmap: b"iomat kappa lambda mu nu xi omicron pi rho",
            },
        )
        state = atlas.head().payload
        t1, t2 = state.token_ids_for(0), state.token_ids_for(1)
        jaccard = len(np.intersect1d(t1, t2)) / len(np.union1d(t1, t2))
        self.assertGreaterEqual(float(state.raw_for(0) @ state.raw_for(1)), 0.80)
        self.assertLess(jaccard, 0.15)
        result = atlas.orient(
            "project documentation", k=1, evidence_set=True, steps=0, empty_seed_floor=0.0,
            tail_sources=2, dedup_revisions=True,
        )
        self.assertEqual(result.pointers[0].source_id, readme)
        self.assertIn(roadmap, result.candidate_tail)

    def test_empty_token_set_fails_closed_instead_of_collapsing_revisions(self) -> None:
        old, new = "docs/PRE_2024.txt", "docs/DEF_2025.txt"
        atlas = _track_a_atlas(
            raw={old: [1.0, 0.0], new: [0.95, math.sqrt(1.0 - 0.95 ** 2)]},
            z={old: [1.0, 0.0], new: [0.9, 0.1]}, default=[1.0, 0.1],
            contents={old: b"the and of in to", new: b"controlled revision evidence"},
        )
        state = atlas.head().payload
        self.assertEqual(state.token_ids_for(0).size, 0)
        result = atlas.orient(
            "current documentation", k=1, evidence_set=True, steps=0, empty_seed_floor=0.0,
            tail_sources=2, dedup_revisions=True,
        )
        self.assertEqual(result.pointers[0].source_id, old)
        self.assertIn(new, result.candidate_tail)

    def test_revision_representative_is_promoted_into_older_only_facet(self) -> None:
        old, new = "docs/PRE_2024.txt", "docs/DEF_2025.txt"
        atlas = _track_a_atlas(
            raw={old: [1.0, 0.0], new: [0.95, math.sqrt(1.0 - 0.95 ** 2)]},
            z={old: [0.0, 1.0], new: [1.0, 0.0]},
            queries={"facet new": [1.0, 0.0], "facet old": [0.0, 1.0]},
            contents={
                old: b"shared controlled revision evidence facet old",
                new: b"shared controlled revision evidence facet new",
            },
        )
        for lexical_only in (False, True):
            with self.subTest(lexical_only=lexical_only):
                result = atlas.orient(
                    "facet new", subqueries=["facet old"], k=1, evidence_set=True, steps=0,
                    empty_seed_floor=0.0, tail_sources=2, dedup_revisions=True,
                    hybrid_bm25=not lexical_only, lexical_only=lexical_only,
                )
                self.assertEqual([p.source_id for p in result.pointers], [new])
                self.assertNotIn("UNCOVERED_FACET", result.warnings)
                self.assertNotIn(old, result.candidate_tail)
                self.assertIn(old, result.sibling_sources[0])

    def test_revision_representative_inherits_older_facet_scores_and_magnitudes(self) -> None:
        import atlas.engine as engine

        old, new = "docs/PRE_2024.txt", "docs/DEF_2025.txt"
        atlas = _track_a_atlas(
            raw={old: [1.0, 0.0], new: [0.95, math.sqrt(1.0 - 0.95 ** 2)]},
            z={old: [0.0, 1.0], new: [1.0, 0.0]},
            queries={"facet old": [0.0, 1.0]},
            contents={
                old: b"shared controlled revision evidence old",
                new: b"shared controlled revision evidence new",
            },
        )
        state = atlas.head().payload
        uid = {state.pointers[int(u)].source_id: int(u) for u in state.active_ids}
        query_vec = atlas.encoder.encode_queries(["facet old"])[0]
        old_mag = float(state.z_for(uid[old]) @ state.center_vector(query_vec))
        new_mag = float(state.z_for(uid[new]) @ state.center_vector(query_vec))
        self.assertNotEqual(old_mag, new_mag)
        seen_mags = []
        real_tie_pick = engine._tie_pick

        def spy(scores, srcs, mags=None, **kwargs):
            seen_mags.append(None if mags is None else dict(mags))
            return real_tie_pick(scores, srcs, mags, **kwargs)

        with patch.object(engine, "_tie_pick", side_effect=spy):
            result = self._evidence(atlas, ["facet old"], 1)
        self.assertEqual([p.source_id for p in result.pointers], [new])
        self.assertGreaterEqual(len(seen_mags), 2)
        self.assertEqual(seen_mags[0][uid[new]], old_mag)  # per-facet magnitude
        self.assertEqual(seen_mags[-1][uid[new]], old_mag)  # global magnitude

    def test_undated_revision_cluster_preserves_highest_scoring_anchor(self) -> None:
        anchor, other = "docs/a_anchor.txt", "docs/z_other.txt"
        atlas = _track_a_atlas(
            raw={anchor: [1.0, 0.0], other: [0.95, math.sqrt(1.0 - 0.95 ** 2)]},
            z={anchor: [1.0, 0.0], other: [0.5, 0.5]}, default=[1.0, 0.1],
            contents={
                anchor: b"same controlled revision evidence anchor",
                other: b"same controlled revision evidence other",
            },
        )
        result = atlas.orient(
            "current documentation", k=1, evidence_set=True, steps=0, empty_seed_floor=0.0,
            tail_sources=2, dedup_revisions=True,
        )
        self.assertEqual(result.pointers[0].source_id, anchor)
        self.assertNotIn(other, result.candidate_tail)
        self.assertIn(other, result.sibling_sources[0])

    def test_multi_facet_round_robin_balances_six_candidates_per_facet(self) -> None:
        raw: dict[str, list[float]] = {}
        for facet in ("a", "b"):
            for i in range(6):
                vector = [0.0] * 14
                vector[0 if facet == "a" else 1] = 0.9
                vector[2 + i + (0 if facet == "a" else 6)] = 0.1
                raw[f"{facet}/{facet}{i}/doc.txt"] = vector
        atlas = _track_a_atlas(
            raw=raw, z=raw,
            queries={"facet a": [1.0] + [0.0] * 13, "facet b": [0.0, 1.0] + [0.0] * 12},
        )
        result = self._evidence(atlas, ["facet a", "facet b"], 6)
        sources = [p.source_id for p in result.pointers]
        self.assertEqual(len(sources), 6)
        self.assertEqual(sum(s.startswith("a/") for s in sources), 3)
        self.assertEqual(sum(s.startswith("b/") for s in sources), 3)
        self.assertNotIn("UNCOVERED_FACET", result.warnings)

    def test_multi_facet_final_order_preserves_facet_two_reserved_pick(self) -> None:
        raw: dict[str, list[float]] = {}
        for facet in ("a", "b"):
            for i in range(6):
                vector = [0.0] * 14
                vector[0 if facet == "a" else 1] = 0.9
                vector[2 + i + (0 if facet == "a" else 6)] = 0.1
                raw[f"{facet}/{facet}{i}/doc.txt"] = vector
        atlas = _track_a_atlas(
            raw=raw, z=raw,
            queries={"facet a": [1.0] + [0.0] * 13, "facet b": [0.0, 1.0] + [0.0] * 12},
        )
        result = self._evidence(atlas, ["facet a", "facet b"], 6)
        sources = [p.source_id for p in result.pointers]
        self.assertEqual(sources[:2], ["a/a1/doc.txt", "b/b1/doc.txt"])
        self.assertEqual(sources[1], "b/b1/doc.txt")  # legacy global RRF re-sort buried this at #7

    def test_multi_facet_round_robin_skips_capped_candidate_within_lane(self) -> None:
        keys = ("a0_first", "a0_capped", "a1_eligible", "b0_first", "b1_eligible", "b2_later")
        source_ids = {
            "a0_first": "a0/top.txt", "a0_capped": "a0/top.txt", "a1_eligible": "a1/doc.txt",
            "b0_first": "b0/top.txt", "b1_eligible": "b1/doc.txt", "b2_later": "b2/doc.txt",
        }
        raw = {
            "a0_first": [1.0, 0.0, 0.0, 0.0],
            "a0_capped": [0.99, 0.0, 0.01, 0.0],
            "a1_eligible": [0.95, 0.0, 0.0, 0.01],
            "b0_first": [0.0, 1.0, 0.0, 0.0],
            "b1_eligible": [0.0, 0.99, 0.01, 0.0],
            "b2_later": [0.0, 0.98, 0.0, 0.01],
        }
        atlas = _track_a_atlas(
            raw={key: raw[key] for key in keys}, z={key: raw[key] for key in keys},
            queries={"facet a": [1.0, 0.0, 0.0, 0.0], "facet b": [0.0, 1.0, 0.0, 0.0]},
            source_ids=source_ids,
        )
        result = self._evidence(atlas, ["facet a", "facet b"], 4, max_per_source=1)
        sources = {p.source_id for p in result.pointers}
        self.assertIn("a1/doc.txt", sources)
        self.assertNotIn("b2/doc.txt", sources)
        self.assertEqual(sources, {"a0/top.txt", "a1/doc.txt", "b0/top.txt", "b1/doc.txt"})

    def test_multi_facet_round_robin_overlap_exhaustion_and_empty_lane(self) -> None:
        raw = {
            "s/shared.txt": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "a/only.txt": [1.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0],
            **{f"b/b{i}/doc.txt": [0.0, 1.0, 0.0, *([0.1 if j == i else 0.0 for j in range(4)])]
               for i in range(4)},
        }
        atlas = _track_a_atlas(
            raw=raw, z=raw,
            queries={
                "facet a": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "facet b": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "empty facet": [0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
            },
        )
        result = self._evidence(atlas, ["facet a", "facet b"], 6)
        sources = [p.source_id for p in result.pointers]
        self.assertEqual(len(sources), len(set(sources)))
        self.assertEqual(sources.count("s/shared.txt"), 1)
        self.assertIn("a/only.txt", sources)
        self.assertEqual(sum(s.startswith("b/") for s in sources), 4)
        self.assertNotIn("UNCOVERED_FACET", result.warnings)

        with_empty = self._evidence(atlas, ["facet a", "facet b", "empty facet"], 4)
        self.assertIn("UNCOVERED_FACET", with_empty.warnings)
        limited = self._evidence(atlas, ["facet a", "facet b", "empty facet"], 1)
        self.assertEqual(len(limited.pointers), 1)
        self.assertIn("UNCOVERED_FACET", limited.warnings)

class CsrTailTests(unittest.TestCase):
    @staticmethod
    def _controlled(
        contents: dict[str, bytes], *, source_ids: dict[str, str] | None = None,
        scores: dict[str, float] | None = None,
    ) -> Atlas:
        raw, z = {}, {}
        for i, name in enumerate(contents):
            score = (scores or {}).get(name, 1.0 if i == 0 else 0.1)
            vector = [0.0] * 65
            vector[0] = score
            vector[i + 1] = math.sqrt(max(0.0, 1.0 - score * score))
            raw[name] = vector
            z[name] = vector
        return _track_a_atlas(
            raw=raw, z=z, queries={"anchor query": [1.0] + [0.0] * 64},
            contents=contents, source_ids=source_ids,
        )

    @staticmethod
    def _kw(tail_sources: int = 4) -> dict:
        return dict(
            k=1, n_seeds=8, steps=0, evidence_set=True, tail_sources=tail_sources,
            empty_seed_floor=0.0,
        )

    def _orient(self, atlas: Atlas, tail_sources: int = 4, **kw):
        return atlas.orient("anchor query", csr_tail=True, **self._kw(tail_sources), **kw)

    @staticmethod
    def _normalized(result) -> dict:
        value = result.to_dict()
        value["encode_ms"] = 0.0
        value["funnel"]["route_ms"] = 0.0
        return value

    def test_default_off_bit_identity_graph_free_and_graph_mode(self) -> None:
        for graph_free in (True, False):
            with self.subTest(graph_free=graph_free):
                enc = HashingEncoder(dim=64, seed=29)
                snap = AtlasSnapshot.build_from_sources(
                    _corpus(14), enc, **({"max_degree": 0} if graph_free else {}),
                )
                atlas = Atlas(snap, enc)
                self.assertEqual(atlas.head().payload.max_degree == 0, graph_free)
                kw = dict(k=2, evidence_set=True, tail_sources=4)
                omitted = atlas.orient("ledger subsystem", **kw)
                disabled = atlas.orient("ledger subsystem", csr_tail=False, **kw)
                self.assertEqual(self._normalized(disabled), self._normalized(omitted))
                for bad in (
                    dict(k=1, tail_sources=1, csr_tail=True),
                    dict(k=1, evidence_set=True, tail_sources=0, csr_tail=True),
                ):
                    with self.assertRaisesRegex(ValueError, "csr_tail requires"):
                        atlas.orient("ledger subsystem", **bad)

    def test_odd_even_blend_determinism_overlap_and_underfill(self) -> None:
        contents = {
            f"u{i:02d}.txt": (
                b"seed bridge_token" if i == 0 else b"bridge_token target" if i == 49
                else f"background_{i}".encode()
            )
            for i in range(50)
        }
        atlas = self._controlled(contents)
        expected = {
            1: ("u01.txt",),
            3: ("u01.txt", "u02.txt", "u49.txt"),
            4: ("u01.txt", "u02.txt", "u49.txt", "u03.txt"),
        }
        for tail_sources, wanted in expected.items():
            with self.subTest(tail_sources=tail_sources):
                first = self._orient(atlas, tail_sources)
                second = self._orient(atlas, tail_sources)
                self.assertEqual(first.candidate_tail, wanted)
                self.assertEqual(second.candidate_tail, wanted)
                self.assertEqual(len(set(first.candidate_tail)), len(first.candidate_tail))

        overlap = self._controlled({
            "u00.txt": b"seed bridge_token", "u01.txt": b"bridge_token overlap",
            "u02.txt": b"background_2", "u03.txt": b"background_3",
        })
        overlapped = self._orient(overlap, 3).candidate_tail
        self.assertEqual(overlapped, ("u01.txt", "u02.txt", "u03.txt"))
        self.assertEqual(len(set(overlapped)), 3)
        underfilled = self._orient(self._controlled({
            "u00.txt": b"seed bridge_token", "u01.txt": b"bridge_token overlap",
        }), 4)
        self.assertEqual(underfilled.candidate_tail, ("u01.txt",))

    def test_interior_withdrawal_resolves_compact_source_coordinates(self) -> None:
        import atlas.engine as engine

        contents = {
            "alpha.txt": b"bridge_token alpha_only", "beta.txt": b"bridge_token beta_only",
            "gamma.txt": b"seed bridge_token", "delta.txt": b"bridge_token delta_only",
            **{f"u{i:02d}.txt": f"background_{i}".encode() for i in range(4, 20)},
        }
        scores = {"gamma.txt": 1.0, **{name: 0.1 for name in ("alpha.txt", "beta.txt", "delta.txt")},
                  **{f"u{i:02d}.txt": 0.5 for i in range(4, 20)}}
        atlas = self._controlled(contents, scores=scores)
        atlas.maintain(withdraw_sources=["beta.txt"])
        state = atlas.head().payload
        engine._ensure_cartography(state)
        # Premise: compact source 1 is gamma while interned source 1 is still the withdrawn beta.
        self.assertEqual(list(state.src_names[:4]), ["alpha.txt", "beta.txt", "gamma.txt", "delta.txt"])
        self.assertEqual(state._src_names[:3], ("alpha.txt", "gamma.txt", "delta.txt"))
        for i, uid in enumerate(state.active_ids):
            self.assertEqual(state._src_names[int(state._pos_src_idx[i])], state.pointers[int(uid)].source_id)

        result = self._orient(atlas)
        self.assertEqual([p.source_id for p in result.pointers], ["gamma.txt"])  # gamma is the excluded source
        self.assertEqual(atlas.orient("anchor query", **self._kw()).candidate_tail,
                         ("u04.txt", "u05.txt", "u06.txt", "u07.txt"))  # only CSR can surface alpha/delta
        self.assertEqual(result.candidate_tail, ("u04.txt", "u05.txt", "alpha.txt", "delta.txt"))
        rebuilt = self._controlled({k: v for k, v in contents.items() if k != "beta.txt"}, scores=scores)
        self.assertEqual(self._orient(rebuilt).candidate_tail, result.candidate_tail)

        capped = atlas.orient("anchor query", k=4, n_seeds=8, steps=0, max_per_source=1, empty_seed_floor=0.0)
        capped_sources = [p.source_id for p in capped.pointers]
        self.assertEqual(len(capped_sources), len(set(capped_sources)))
        self.assertNotIn("beta.txt", capped_sources)

        bm25 = atlas._bm25_for(state)
        bm25._ensure_path_index(state)
        for token, name in (("gamma", "gamma.txt"), ("delta", "delta.txt")):
            expected = [i for i, u in enumerate(state.active_ids) if state.pointers[int(u)].source_id == name]
            self.assertEqual(bm25.path_postings[token].tolist(), expected)
        self.assertNotIn("beta", bm25.path_postings)

    def test_sha_df_cutoff_and_withdraw_rebuild_parity(self) -> None:
        contents = {
            f"u{i:02d}.txt": (
                b"seed bridge_token" if i == 0 else f"bridge_token target_{i}".encode()
                if i >= 28 else f"background_{i}".encode()
            )
            for i in range(50)
        }
        atlas = self._controlled(contents)

        def sha_df(atlas: Atlas) -> int:
            state = atlas.head().payload
            bm25 = atlas._bm25_for(state)
            tid = bm25.lookup["bridge_token"]
            return int(np.unique(
                bm25.sha_group[bm25.post_pos[int(bm25.off[tid]):int(bm25.off[tid + 1])]]
            ).size)

        self.assertEqual(sha_df(atlas), 23)
        plain = atlas.orient("anchor query", **self._kw())
        self.assertEqual(self._orient(atlas).candidate_tail, plain.candidate_tail)
        atlas.maintain(withdraw_sources=["u28.txt", "u29.txt", "u30.txt"])
        self.assertEqual(sha_df(atlas), 20)
        self.assertEqual(
            self._orient(atlas).candidate_tail,
            ("u01.txt", "u02.txt", "u31.txt", "u32.txt"),
        )
        remaining = {name: data for name, data in contents.items() if name not in {
            "u28.txt", "u29.txt", "u30.txt",
        }}
        rebuilt = self._controlled(remaining)
        self.assertEqual(self._orient(atlas).candidate_tail, self._orient(rebuilt).candidate_tail)

    def test_sha_df_counts_exact_groups_and_add_withdraw_rebuild_parity(self) -> None:
        enc = HashingEncoder(dim=64, seed=29)
        files = {"u00_anchor.txt": b"anchor_only bridge_token"}
        files.update({f"u{i:02d}.txt": f"background_{i} distinct filler record".encode()
                      for i in range(1, 49)})
        files["u49_target.txt"] = b"bridge_token target_only"
        atlas = Atlas(AtlasSnapshot.build_from_sources(sorted(files.items()), enc, max_degree=0), enc)
        atlas.maintain(
            add_or_edit_sources=[
                ("u50_added.txt", b"bridge_token added_only"),
                ("u51_exact_copy.txt", b"bridge_token added_only"),
            ],
            withdraw_sources=["u01.txt", "u02.txt"],
        )
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        tid = bm25.lookup["bridge_token"]
        a, b = int(bm25.off[tid]), int(bm25.off[tid + 1])
        self.assertEqual(int(bm25.df[tid]), 4)
        self.assertEqual(int(np.unique(bm25.sha_group[bm25.post_pos[a:b]]).size), 3)
        current = {name: data for name, data in files.items() if name not in {"u01.txt", "u02.txt"}}
        current.update({
            "u50_added.txt": b"bridge_token added_only",
            "u51_exact_copy.txt": b"bridge_token added_only",
        })
        rebuilt = Atlas(AtlasSnapshot.build_from_sources(sorted(current.items()), enc, max_degree=0), enc)
        for csr_tail in (False, True):
            maintained = atlas.orient("anchor_only", csr_tail=csr_tail, **self._kw())
            fresh = rebuilt.orient("anchor_only", csr_tail=csr_tail, **self._kw())
            self.assertEqual(maintained.candidate_tail, fresh.candidate_tail)

    def test_csr_custody_selected_sha_same_source_second_row_and_cross_source_copy(self) -> None:
        contents = {
            f"u{i:02d}.txt": (
                b"seed bridge_token" if i in (0, 48) else b"bridge_token eligible" if i == 49
                else f"background_{i}".encode()
            )
            for i in range(50)
        }
        atlas = self._controlled(
            contents, source_ids={"u48.txt": "frontier.txt", "u49.txt": "frontier.txt"},
            scores={"u48.txt": 0.9},
        )
        result = self._orient(atlas)
        self.assertEqual(result.pointers[0].source_id, "u00.txt")
        self.assertNotIn("u00.txt", result.candidate_tail)
        self.assertNotIn("u48.txt", result.candidate_tail)
        self.assertIn("frontier.txt", result.candidate_tail)

        cross_contents = dict(contents)
        cross_contents["u48.txt"] = b"bridge_token shared"
        cross_contents["u49.txt"] = b"bridge_token shared"
        # z/copy.txt is already selected (via u00), yet a/copy.txt shares an exact-SHA
        # non-selected unit with z/copy.txt; local source attribution must keep a/copy.txt alive.
        cross = self._controlled(
            cross_contents,
            source_ids={"u00.txt": "z/copy.txt", "u48.txt": "a/copy.txt", "u49.txt": "z/copy.txt"},
        )
        tail = self._orient(cross).candidate_tail
        self.assertNotIn("z/copy.txt", tail)
        self.assertIn("a/copy.txt", tail)

        # Neither z/copy.txt nor a/copy.txt is selected; exact-SHA copies across incumbent and CSR
        # lanes must deduplicate so both never appear together in candidate_tail.
        cross_unselected = self._controlled(
            cross_contents,
            source_ids={"u48.txt": "a/copy.txt", "u49.txt": "z/copy.txt"},
            scores={"u49.txt": 0.85, "u48.txt": 0.85},
        )
        tail_dedup = self._orient(cross_unselected, tail_sources=4).candidate_tail
        self.assertEqual(sum(s in tail_dedup for s in ("a/copy.txt", "z/copy.txt")), 1)

    def test_csr_custody_collapsed_exact_copy_and_tombstone(self) -> None:
        contents = {
            "u00.txt": b"seed bridge_token",
            "u01.txt": b"seed bridge_token old revision",
            "u02.txt": b"seed bridge_token new revision",
            "u03.txt": b"seed bridge_token old revision",
            "u04.txt": b"bridge_token target",
            **{f"u{i:02d}.txt": f"background_{i}".encode() for i in range(5, 12)},
        }
        atlas = self._controlled(
            contents,
            source_ids={
                "u01.txt": "rev/policy_2024.txt", "u03.txt": "rev/policy_2024.txt",
                "u02.txt": "rev/policy_2025.txt",
            },
            scores={"u01.txt": 0.9, "u02.txt": 0.89, "u03.txt": 0.85},
        )
        tail = self._orient(atlas, dedup_revisions=True).candidate_tail
        self.assertNotIn("rev/policy_2024.txt", tail)
        self.assertIn("rev/policy_2025.txt", tail)

        tombstone_contents = {
            f"u{i:02d}.txt": (
                b"seed bridge_token" if i == 0 else b"bridge_token target" if i == 9
                else f"background_{i}".encode()
            )
            for i in range(12)
        }
        tombstoned = self._controlled(tombstone_contents)
        tombstoned.maintain(withdraw_sources=["u09.txt"])
        plain = tombstoned.orient("anchor query", **self._kw())
        result = self._orient(tombstoned)
        self.assertNotIn("u09.txt", result.candidate_tail)
        self.assertEqual(result.candidate_tail, plain.candidate_tail)

    def test_missing_token_csr_falls_back_to_full_incumbent(self) -> None:
        contents = {
            f"u{i:02d}.txt": (
                b"seed bridge_token" if i == 0 else b"bridge_token target" if i == 49
                else f"background_{i}".encode()
            )
            for i in range(50)
        }
        atlas = self._controlled(contents)

        def direct(state, csr_tail: bool):
            return atlas._evidence_once(
                "anchor query", (), atlas.encoder.encode_queries(["anchor query"]), state,
                k=1, hybrid_bm25=False, folder_diversity=False, max_per_source=None,
                residual=False, orient_kw=dict(
                    n_seeds=8, steps=0, alpha=0.45, frontier_cap=512, edge_budget=16384,
                    transport_quota=6, empty_seed_floor=0.0, drop_warn_threshold=0.35,
                    center_multivec=False,
                ), tail_sources=4, csr_tail=csr_tail,
            )

        state = atlas.head().payload
        incumbent = direct(state, False)
        fallback = direct(replace(state, tok_tid=None), True)
        self.assertEqual(fallback.candidate_tail, incumbent.candidate_tail)


class EdgeEconomicsPinTests(unittest.TestCase):
    def test_pin_capture_defers_raw_and_owns_private_z(self) -> None:
        import tracemalloc

        from atlas.engine import _capture_engine_pin, _DeferredRawRows

        n, d = 4096, 512
        rng = np.random.default_rng(20261206)
        enc = HashingEncoder(dim=d, seed=20261206)
        units = [
            chunk_bytes(
                f"unit_{i:06d}.txt",
                f"Unit {i} contains routing evidence token_{i % 101}.".encode(),
            )[0]
            for i in range(n)
        ]
        routing = rng.standard_normal((n, d)).astype(np.float32)
        snap = AtlasSnapshot.build_from_precomputed(
            units,
            routing,
            [row[None, :] for row in routing],
            encoder_id=enc.model_id,
            enable_moments=False,
            max_degree=0,
        )
        snap._zcache = None
        pre_raw = snap._raw_x

        tracemalloc.start()
        try:
            atlas = Atlas(snap, enc)
            _, capture_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        pin = atlas.head().payload
        post_raw = snap._raw_x
        frozen_raw = snap.freeze()._raw_x
        self.assertLess(capture_peak, 1.5 * pin.z_matrix.nbytes)

        for label, raw in (("pre", pre_raw), ("post", post_raw), ("frozen", frozen_raw)):
            with self.subTest(raw_view=label):
                self.assertFalse(raw.flags.writeable)
                with self.assertRaises(ValueError):
                    raw.setflags(write=True)
                with self.assertRaises(ValueError):
                    raw[0] = np.full(d, 123.0, dtype=np.float32)
                self.assertFalse(np.shares_memory(raw, snap._X))
                self.assertIsInstance(raw.base.base, bytes)
                with self.assertRaises(ValueError):
                    raw.base.setflags(write=True)

        def assert_deferred(state) -> None:
            self.assertIsInstance(state.__dict__.get("_raw_x_val"), _DeferredRawRows)

        assert_deferred(pin)
        for dedup_revisions in (False, True):
            atlas.orient(
                "unit 17 routing evidence",
                k=4,
                evidence_set=True,
                dedup_revisions=dedup_revisions,
                empty_seed_floor=0.0,
            )
            self.assertIs(atlas.head().payload, pin)
            assert_deferred(pin)

        expected_raw = snap._X[:n].copy()
        expected_raw_for = pin.raw_for(0).copy()
        assert_deferred(pin)
        atlas.maintain(add_or_edit_sources=[("added.txt", b"Added routing evidence.")])
        atlas.maintain(add_or_edit_sources=[("unit_000001.txt", b"Edited routing evidence.")])
        atlas.maintain(withdraw_sources=["unit_000002.txt"])
        atlas.maintain(rotate_epoch=True)

        # Deferred rows survive maintenance and rotation without materializing the full matrix.
        np.testing.assert_array_equal(pin.raw_for(0), expected_raw_for)
        assert_deferred(pin)

        # Copy-on-write detaches live storage before mutation, leaving the old pin intact.
        snap._own("_X")
        snap._X[0] = np.full(d, 123.0, dtype=np.float32)
        np.testing.assert_array_equal(pin.raw_for(0), expected_raw_for)
        assert_deferred(pin)

        without_tokens = replace(pin, tok_off=None)
        self.assertIsNone(without_tokens.tok_off)
        self.assertTrue(without_tokens.has_raw)
        assert_deferred(pin)
        assert_deferred(without_tokens)

        without_raw = replace(pin, raw_x=None)
        assert_deferred(pin)
        self.assertFalse(without_raw.has_raw)
        self.assertIsNone(without_raw.raw_x)
        np.testing.assert_array_equal(without_raw.raw_for(0), without_raw.z_for(0))

        zero_raw = np.zeros_like(expected_raw)
        with_zero_raw = replace(pin, raw_x=zero_raw)
        assert_deferred(pin)
        self.assertTrue(with_zero_raw.has_raw)
        self.assertIs(with_zero_raw.raw_x, zero_raw)
        np.testing.assert_array_equal(with_zero_raw.raw_for(0), with_zero_raw.z_for(0))

        raw_rows = pin.__dict__["_raw_x_val"]
        with self.assertRaises(IndexError):
            raw_rows.row(-1)
        with self.assertRaises(IndexError):
            raw_rows.row(n)
        with self.assertRaises(FrozenInstanceError):
            pin.raw_x = None

        # Concurrent first reads share one materialization and the exact same cached array.
        barrier = threading.Barrier(2)

        def read_raw() -> np.ndarray:
            barrier.wait(timeout=10)
            return pin.raw_x

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(read_raw) for _ in range(2)]
            first, second = [future.result() for future in futures]
        self.assertIs(first, second)
        self.assertFalse(first.flags.writeable)
        np.testing.assert_array_equal(first, expected_raw)
        np.testing.assert_array_equal(pin.raw_for(0), expected_raw_for)
        self.assertFalse(np.shares_memory(first, snap._X))

        snap._z_views()
        cached_z = snap._zcache[3]
        cached_before = cached_z.copy()
        warm_pin = _capture_engine_pin(snap)
        self.assertFalse(np.shares_memory(warm_pin.z_matrix, cached_z))
        warm_pin.z_matrix.setflags(write=True)
        warm_pin.z_matrix[0, 0] = cached_before[0, 0] + 1.0
        np.testing.assert_array_equal(cached_z, cached_before)

    def test_warm_pin_copy_is_admitted_before_refresh_pin_allocation(self) -> None:
        from atlas.engine import _capture_engine_pin

        enc = HashingEncoder(dim=8, seed=19)
        units = [chunk_bytes(f"pin_{i}.txt", f"pin row {i}".encode())[0] for i in range(2)]
        routing = np.eye(2, 8, dtype=np.float32)
        snap = AtlasSnapshot.build_from_precomputed(
            units, routing, [row[None, :] for row in routing], encoder_id=enc.model_id,
            enable_moments=False, max_degree=0,
        )
        snap._z_views()  # warm cache forces a private pin copy
        with patch("atlas.gpu_guard._host_ram_used_gib", return_value=52.0):
            with self.assertRaisesRegex(RuntimeError, "immutable serving pin copy"):
                _capture_engine_pin(snap)

    def test_lexical_postings_build_is_admitted_before_corpus_sized_allocation(self) -> None:
        from atlas import engine

        atlas = Atlas(encoder=HashingEncoder(dim=32, seed=19))
        atlas.maintain(add_or_edit_sources=[(f"p{i}.txt", f"shared row{i}".encode()) for i in range(3)])
        state = atlas.head().payload
        huge = replace(state, tok_off=state.tok_off * 10**10)  # projected size only; nothing is allocated
        expected = engine._BinaryBM25(state)
        with patch("atlas.gpu_guard._host_ram_used_gib", return_value=1.0), \
                patch("atlas.gpu_guard._host_ram_available_gib", return_value=8.0):
            with patch.object(engine.np, "repeat") as repeat:
                with self.assertRaisesRegex(RuntimeError, "lexical postings build"):
                    atlas._bm25_for(huge)
                repeat.assert_not_called()
            self.assertFalse(atlas._bm25_inflight)  # a refused build never wedges later readers
        with patch("atlas.gpu_guard._host_ram_used_gib", side_effect=AssertionError("small build sampled RAM")):
            built = atlas._bm25_for(state)
        self.assertGreater(built.post_pos.size, 0)
        for name in ("df", "off", "post_pos", "dl"):
            np.testing.assert_array_equal(getattr(built, name), getattr(expected, name))

    def test_lexical_admission_counts_rows_and_vocabulary_not_only_tokens(self) -> None:
        import tracemalloc
        from atlas import engine, gpu_guard

        atlas = Atlas(encoder=HashingEncoder(dim=32, seed=19))
        atlas.maintain(add_or_edit_sources=[("p.txt", b"shared row")])
        base = atlas.head().payload

        def one_token_rows(n: int, v: int, tokens_per_row: int = 1):
            return replace(
                base, active_ids=np.arange(n, dtype=np.int32),
                tok_off=np.arange(n + 1, dtype=np.int64) * tokens_per_row,
                tok_tid=(np.arange(n * tokens_per_row) % v).astype(np.int32),
                vocab=[f"t{i}" for i in range(v)], vocab_len=v,
                p_sha=np.array([f"{i:064x}" for i in range(n)], dtype="S64"),
            )

        wide = one_token_rows(262_144, 262_144)
        self.assertLess(wide.tok_tid.size * engine._BM25_BUILD_BYTES_PER_TOKEN, engine._BM25_ADMIT_MIN_BYTES)
        near_ceiling = gpu_guard.WORKSTATION_RAM_GIB["pace"] - 0.05
        # Token-free rows still pay for digest grouping, so they are admitted too.
        for state in (wide, one_token_rows(262_144, 1, tokens_per_row=0)):
            with patch("atlas.gpu_guard._host_ram_used_gib", return_value=near_ceiling), \
                    patch("atlas.gpu_guard._host_ram_available_gib", return_value=8.0):
                with self.assertRaisesRegex(RuntimeError, "lexical postings build"):
                    engine._BinaryBM25(state)

        # The projection bounds the real constructor peak (the second shape is dominated by the vocabulary).
        for state in (wide, one_token_rows(16_384, 131_072)):
            with self.subTest(n=state.n_active, v=state.vocab_len):
                projected: list[int] = []
                with patch.object(engine, "_BM25_ADMIT_MIN_BYTES", 0), patch(
                    "atlas.gpu_guard.admit_host_ram_allocation", side_effect=lambda nbytes, label: projected.append(nbytes),
                ):
                    tracemalloc.start()
                    try:
                        engine._BinaryBM25(state)
                        peak = tracemalloc.get_traced_memory()[1]
                    finally:
                        tracemalloc.stop()
                self.assertEqual(len(projected), 1)
                self.assertGreaterEqual(projected[0], peak)


# --------------------------------------------------------------------------- Track A V3e-Retrieval (Rev 13)

_V3E_SECRET_FIXTURES: dict[str, list[str]] = {
    "note(ref_4111111111111111european)": ["note", "ref"],
    "note(ref.4111.1111.1111.1111usd2)": ["note", "ref"],
    "note(ref.v4111.1111.1111.1111)": ["note", "ref"],
    "note(ref.4111.1111.1111.1111usd)": ["note", "ref"],
    "note(ref_4111-1111-1111-1111)": ["note", "ref"],
    "note(ref.4111.1111.1111.1111)": ["note", "ref"],
    "note(ref.4111--1111-1111-1111)": ["note", "ref"],
    "note(ref_4111_1111_1111_1111)": ["note", "ref"],
    "note(api-4111-1111-1111-1111)": ["note", "api"],
    "v4111.1111.1111.1111": [],
    "note(ref:4111-1111-1111-1111)": ["note", "ref"],
    "note(3141.2718.1618.1414)": ["note"],
    "note(api-keysecret)": ["note"],
    "note(sk-live-abc123)": ["note"],
    "apikey123": [],
    "123,456,789,012": [],
    "deadbeefcafebabe": [],
    "qzvwxkjhgfdsamnbtr": [],
    "qawesirutyopldfghjcvbnzm": [],
}
# Every secret piece of the fixtures above (the filler corpora never contain these substrings).
_V3E_SECRET_FRAGMENTS = (
    "4111", "1111", "3141", "2718", "1618", "1414", "keysecret", "abc123", "apikey", "deadbeef", "cafebabe",
    "qzvwxkjhgfdsamnbtr", "qawesirutyopldfghjcvbnzm", "european", "usd", "live", "123", "456", "789", "012",
)
_V3E_PRESENCE: dict[str, list[str]] = {
    "v2025.12.07.0001": ["v2025", "12", "07", "0001"],
    "v2025.1207.1234.0001": ["v2025", "1207", "1234", "0001"],
    "v2025.12.07": ["v2025.12.07"],
    "12.5K": [],  # Kelvin sign: a span with a non-ASCII alphanumeric is skipped whole
    "12.5٢": [],  # Arabic-Indic digit
    "1,234%5": ["1", "234", "5"],
    "100%%": ["100"],
    "item1,234": ["item1", "234"],
    "$1,250M.": ["1250m"],
    "$4.2B.": ["4.2b"],
    "-7%": ["7%"],
    "v2.1.0-rc1": ["v2.1.0", "rc1"],
    "TTL = 5": ["ttl", "5"],
}
_V3E_FILLER = (
    "ledger vault routing quota", "refund policy approval manager", "walrus harbor ferry schedule",
    "zephyr rollout deployment window", "quokka bridge anchor rollout", "orchard pruning season",
)
_V3E_SECRET_DOC = ("walrus ledger bridge\n" + "\n".join(
    f"walrus ledger {f} quokka" for f in _V3E_SECRET_FIXTURES) + "\n").encode()


def _v3e_sources(extra: Any = ()) -> list[tuple[str, bytes]]:
    filler = [(f"misc/f{i:02d}.md", f"{_V3E_FILLER[i % 6]} topic{i}\nshared marker beacon\n".encode())
              for i in range(14)]
    return list(extra) + filler


def _v3e_atlas(sources: list[tuple[str, bytes]], tokenizer_version: int = 2) -> Atlas:
    enc = HashingEncoder(dim=64)
    return Atlas(AtlasSnapshot.build_from_sources(sources, enc, tokenizer_version=tokenizer_version), enc)


def _v3e_assert_clean(test: unittest.TestCase, terms: Any, where: str) -> None:
    bad = sorted(str(t) for t in terms if any(f in str(t) for f in _V3E_SECRET_FRAGMENTS))
    test.assertEqual(bad, [], f"secret fragments leaked into {where}")


class V3eTokenizerV2Tests(unittest.TestCase):
    """Rev 13 Item 1: span-first v2 tokenizer, 3-pass scrubber, strict version typing, v1 parity."""

    def test_v2_presence_token_lists(self) -> None:
        from atlas.chunk import tokenize_generic

        for text, want in _V3E_PRESENCE.items():
            with self.subTest(text=text):
                self.assertEqual(tokenize_generic(text), want)
                self.assertEqual(tokenize_generic(text, version=2), want)

    def test_v2_secret_fixture_token_lists_and_scrub(self) -> None:
        from atlas.chunk import scrub_secret_spans, tokenize_generic

        for text, want in _V3E_SECRET_FIXTURES.items():
            with self.subTest(text=text):
                self.assertEqual(tokenize_generic(text, version=2), want)
                scrubbed = scrub_secret_spans(text, version=2)
                self.assertFalse(any(f in scrubbed for f in _V3E_SECRET_FRAGMENTS), scrubbed)
                self.assertEqual(tokenize_generic(scrubbed, version=2), want)

    def test_strict_version_typing(self) -> None:
        from atlas.chunk import is_secret_like, scrub_secret_spans, tokenize_generic

        for bad in (True, False, 2.0, "2", 0, 4, None, np.int64(2), np.int64(3)):
            with self.subTest(version=repr(bad)):
                with self.assertRaises(ValueError):
                    tokenize_generic("alpha beta", version=bad)
                with self.assertRaises(ValueError):
                    is_secret_like("alpha", version=bad)
                with self.assertRaises(ValueError):
                    scrub_secret_spans("alpha beta", version=bad)
                with self.assertRaises(ValueError):
                    AtlasSnapshot(dim=8, tokenizer_version=bad)

    def test_v1_bit_parity_and_hashing_encoder_pin(self) -> None:
        import re as _re

        from atlas import embed as embed_mod
        from atlas.chunk import _STOPWORDS_V1, is_secret_like, tokenize_generic

        self.assertTrue(is_secret_like("12500000", version=1))  # v1 behaviour is frozen
        self.assertFalse(is_secret_like("12500000", version=2))  # a plain count is not a secret on v2
        for text in [*_V3E_PRESENCE, *_V3E_SECRET_FIXTURES, "Note(DeadBeef) the cat_dog over 42 ab"]:
            legacy = [t for t in _re.findall(r"[a-z0-9_]+", text.lower()) if len(t) > 2 and t not in _STOPWORDS_V1]
            self.assertEqual(tokenize_generic(text, version=1), legacy, text)
        self.assertEqual(tokenize_generic("note(deadbeef)", version=1), ["note", "deadbeef"])
        seen: list[Any] = []
        real = embed_mod.tokenize_generic
        with patch.object(embed_mod, "tokenize_generic",
                          side_effect=lambda t, **kw: (seen.append(kw.get("version")), real(t, **kw))[1]):
            HashingEncoder(dim=32).encode_queries(["v2.1.0-rc1 TTL = 5 note(deadbeef)"])
        self.assertTrue(seen)
        self.assertEqual(set(seen), {1})  # hash-v1 vectors never move with the lexical tokenizer


class V3eVocabCustodyTests(unittest.TestCase):
    """Persisted v2 vocab presence/absence across build, add/edit, Hop-2 clue inputs, withdrawal, reload."""

    VERSION_DOC = (b"release v2025.12.07.0001 shipped\nbuild v2025.1207.1234.0001 tagged\n"
                   b"hotfix v2025.12.07 promoted\n")

    def test_version_strings_present_in_persisted_v2_vocab(self) -> None:
        want = {"v2025", "12", "07", "0001", "1207", "1234", "v2025.12.07"}
        atlas = _v3e_atlas(_v3e_sources([("rel/notes.md", self.VERSION_DOC)]))
        self.assertTrue(want <= set(atlas.snapshot._vocab))
        with tempfile.TemporaryDirectory() as d:
            atlas.save(d)
            loaded = AtlasSnapshot.load(d)
            self.assertEqual(loaded.tokenizer_version, 2)
            self.assertTrue(want <= set(loaded._vocab))
        control = _v3e_atlas(_v3e_sources([("rel/notes.md", self.VERSION_DOC)]), tokenizer_version=1)
        self.assertTrue({"07", "12", "v2025.12.07"}.isdisjoint(control.snapshot._vocab))  # v1 lineage unchanged

    def test_secret_fixtures_absent_across_lifecycle(self) -> None:
        control = _v3e_atlas(_v3e_sources([("pay/walrus.md", _V3E_SECRET_DOC)]), tokenizer_version=1)
        self.assertIn("4111", control.snapshot._vocab)  # the fixture is a real leak on the legacy tokenizer
        atlas = _v3e_atlas(_v3e_sources([("pay/walrus.md", _V3E_SECRET_DOC)]))
        _v3e_assert_clean(self, atlas.snapshot._vocab, "build vocab")
        self.assertIn("walrus", atlas.snapshot._vocab)
        atlas.maintain(add_or_edit_sources=[
            ("pay/walrus.md", _V3E_SECRET_DOC + b"walrus ledger edited note(ref.4111.1111.1111.1111) tail\n"),
            ("pay/added.md", ("quokka harbor\n" + " ".join(reversed(list(_V3E_SECRET_FIXTURES))) + "\n").encode()),
        ])
        _v3e_assert_clean(self, atlas.snapshot._vocab, "add/edit vocab")
        state = atlas.head().payload
        _v3e_assert_clean(self, atlas._bm25_for(state).lookup.keys(), "BM25 lookup")
        _v3e_assert_clean(self, {t for u in state.active_ids.tolist() for t in state.sparse_signatures[int(u)]}, "sparse signatures")
        atlas.maintain(withdraw_sources=["pay/added.md"])
        _v3e_assert_clean(self, atlas.snapshot._vocab, "post-withdrawal vocab")
        with tempfile.TemporaryDirectory() as d:
            atlas.save(d)
            loaded = Atlas.load(d, HashingEncoder(dim=64))
            _v3e_assert_clean(self, loaded.snapshot._vocab, "reloaded vocab")
            self.assertEqual(loaded.head().payload.tokenizer_version, 2)

    def test_hop2_encoder_clue_inputs_never_carry_secret_pieces(self) -> None:
        from atlas import engine as engine_mod

        atlas = _v3e_atlas(_v3e_sources([
            ("pay/walrus.md", _V3E_SECRET_DOC),
            ("pay/quokka.md", b"quokka zephyr routing table\nzephyr anchor rollout\n"),
            ("ops/zephyr.md", b"zephyr rollout deployment plan\nrollout window\n"),
        ]))
        real = engine_mod._encode_hop2_query
        for name, kw in (("tail_lift", dict(fusion_mode="tail_lift")), ("signature", {})):
            texts: list[str] = []
            with self.subTest(route=name), patch.object(
                    engine_mod, "_encode_hop2_query", side_effect=lambda e, t: (texts.append(t), real(e, t))[1]):
                res = atlas.orient("walrus ledger refund", k=6, evidence_set=True, hybrid_bm25=True,
                                   sig_2hop=True, **kw)
                self.assertTrue(texts, "the Hop-2 route must actually encode a clue")
                for t in texts:
                    clue = t.split("\n", 1)[1]
                    self.assertTrue(clue.strip())
                    _v3e_assert_clean(self, clue.split(), f"{name} Hop-2 clue")
                # Floats (timings, scores) are nulled first: `encode_ms=1.2345` must never flake on "123".
                no_floats = json.loads(json.dumps(res.to_dict()), parse_float=lambda _f: None)
                _v3e_assert_clean(self, [json.dumps(no_floats)], f"{name} result")

    def test_ttl_terms_in_query_term_coverage_and_hot_bands(self) -> None:
        doc = b"session store notes\ncache TTL = 5 seconds for tokens\nunrelated trailing line\n"
        for tv in (2, 1):
            with self.subTest(tokenizer_version=tv):
                atlas = _v3e_atlas(_v3e_sources([("cfg/cache.md", doc)]), tokenizer_version=tv)
                res = atlas.orient("TTL = 5", k=4, evidence_set=True, hybrid_bm25=True)
                cov = {t: (c, n) for t, c, n in res.query_term_coverage}
                self.assertIn("ttl", cov)
                self.assertEqual("5" in cov, tv == 2)  # single digits are terms only on v2
                if tv == 2:
                    self.assertEqual(cov["5"], (1, 1))
                    i = [p.source_id for p in res.pointers].index("cfg/cache.md")
                    self.assertIn(2, {ln for a, b in res.pointer_hot_bands[i] for ln in range(a, b + 1)})


class V3eManifestFormatTests(unittest.TestCase):
    """Rev 13 Item 1C: format/tokenizer validation, parser, identity, load ordering, Tier-1 and refresh."""

    def _saved(self, d: str | Path, tokenizer_version: int = 2) -> tuple[Atlas, Path, dict]:
        atlas = _v3e_atlas(_v3e_sources([("rel/notes.md", V3eVocabCustodyTests.VERSION_DOC)]), tokenizer_version)
        atlas.save(d)
        meta = json.loads((Path(d) / "manifest.json").read_text(encoding="utf-8"))
        return atlas, Path(d), meta

    def test_validate_manifest_format_and_tokenizer_matrix(self) -> None:
        from atlas.snapshot import FORMAT_V1, FORMAT_V2, FORMAT_V3, validate_manifest_format_and_tokenizer as val

        self.assertEqual(val({}), (FORMAT_V1, 1))
        self.assertEqual(val({"format": FORMAT_V1}), (FORMAT_V1, 1))
        self.assertEqual(val({"format": FORMAT_V1, "tokenizer_version": 1}), (FORMAT_V1, 1))
        self.assertEqual(val({"format": FORMAT_V2}), (FORMAT_V2, 1))
        self.assertEqual(val({"format": FORMAT_V2, "tokenizer_version": 1}), (FORMAT_V2, 1))
        self.assertEqual(val({"format": FORMAT_V3, "tokenizer_version": 2}), (FORMAT_V3, 2))
        for bad in ([], "x", None, {"format": 3}, {"format": "latent-atlas-v9"}, {"format": None},
                    {"format": FORMAT_V3}, {"format": FORMAT_V3, "tokenizer_version": 1},
                    {"format": FORMAT_V3, "tokenizer_version": True}, {"format": FORMAT_V3, "tokenizer_version": 2.0},
                    {"format": FORMAT_V3, "tokenizer_version": "2"}, {"format": FORMAT_V2, "tokenizer_version": 2},
                    {"format": FORMAT_V2, "tokenizer_version": True}, {"tokenizer_version": 2},
                    {"format": FORMAT_V1, "tokenizer_version": None}):
            with self.subTest(meta=repr(bad)), self.assertRaises(ValueError):
                val(bad)

    def test_parse_published_arrays_fail_closed_matrix(self) -> None:
        from atlas.snapshot import _parse_published_arrays

        def readable(meta: Any) -> bool:
            return _parse_published_arrays(json.dumps(meta).encode())[3]

        good = "arrays_e1_v3_0123abcd"
        self.assertTrue(_parse_published_arrays(None)[3])
        self.assertTrue(readable({"epoch_id": 1}))  # keyless V1
        self.assertTrue(readable({"format": "latent-atlas-v1"}))
        self.assertTrue(readable({"format": "latent-atlas-v2", "arrays_dir": "arrays_custom"}))
        self.assertEqual(_parse_published_arrays(json.dumps(
            {"format": "latent-atlas-v3", "tokenizer_version": 2, "arrays_dir": good}).encode())[0], good)
        for bad in ({"format": "latent-atlas-v2", "arrays_dir": "   "}, {"format": "latent-atlas-v2"},
                    {"format": "latent-atlas-v3", "tokenizer_version": 2, "arrays_dir": "arrays_custom"},
                    {"format": "latent-atlas-v3", "tokenizer_version": 2, "arrays_dir": "arrays_e1_v3_0123ABCD"},
                    {"format": "latent-atlas-v3", "tokenizer_version": 2, "arrays_dir": good + "/../x"},
                    {"format": "latent-atlas-v3", "tokenizer_version": 2, "arrays_dir": f" {good}"},
                    {"format": "latent-atlas-v3", "tokenizer_version": 2},
                    {"format": "latent-atlas-v3", "arrays_dir": good},
                    {"format": "latent-atlas-v3", "tokenizer_version": True, "arrays_dir": good},
                    {"format": "latent-atlas-v2", "tokenizer_version": 2, "arrays_dir": "arrays_custom"}, [1, 2]):
            with self.subTest(meta=bad):
                self.assertFalse(readable(bad))

    def test_v3_round_trip_identity_and_v2_keyless_compat(self) -> None:
        from atlas.engine import _manifest_identity
        from atlas.snapshot import _V3_ARRAYS_DIR_RE

        q = "release v2025.12.07 hotfix"
        with tempfile.TemporaryDirectory() as d2, tempfile.TemporaryDirectory() as d1:
            atlas, root, meta = self._saved(d2, 2)
            self.assertEqual((meta["format"], meta["tokenizer_version"]), ("latent-atlas-v3", 2))
            self.assertIsNotNone(_V3_ARRAYS_DIR_RE.fullmatch(meta["arrays_dir"]))
            ident = _manifest_identity(root)
            self.assertEqual((len(ident), ident[5]), (6, 2))
            loaded = Atlas.load(root, HashingEncoder(dim=64))
            sha = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
            self.assertEqual(loaded.head().payload.tokenizer_version, 2)
            self.assertEqual(loaded.head().payload.loaded_manifest_sha256, sha)
            a, b = (x.orient(q, k=4, evidence_set=True, hybrid_bm25=True) for x in (atlas, loaded))
            self.assertEqual([p.unit_id for p in a.pointers], [p.unit_id for p in b.pointers])
            self.assertEqual([float(s).hex() for s in a.pointer_scores], [float(s).hex() for s in b.pointer_scores])
            # The saver's serving pin carries the digest it just committed (Atlas.save stamps the head).
            self.assertEqual((a.loaded_manifest_sha256, b.loaded_manifest_sha256), (sha, sha))
            self.assertNotIn("loaded_manifest_sha256", b.to_dict())  # prompt payload is unchanged
            # A v1 lineage keeps writing keyless latent-atlas-v2 manifests that old readers understand.
            _, root1, meta1 = self._saved(d1, 1)
            self.assertEqual(meta1["format"], "latent-atlas-v2")
            self.assertNotIn("tokenizer_version", meta1)
            self.assertEqual(_manifest_identity(root1)[5], 1)
            self.assertEqual(AtlasSnapshot.load(root1).tokenizer_version, 1)

    def test_keyless_v1_dispatches_to_legacy_reader_with_tokenizer_v1(self) -> None:
        class _Stop(Exception):
            pass

        seen: list[int] = []

        def legacy(self_: AtlasSnapshot, root_: Path, meta_: dict) -> None:
            seen.append(self_.tokenizer_version)
            raise _Stop

        with tempfile.TemporaryDirectory() as d:
            _, root, meta = self._saved(d, 1)
            for fmt in (None, "latent-atlas-v1"):
                m = {k: v for k, v in meta.items() if k != "format"}
                if fmt is not None:
                    m["format"] = fmt
                (root / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
                with patch.object(AtlasSnapshot, "_load_v1", autospec=True, side_effect=legacy), \
                        patch.object(AtlasSnapshot, "_load_v2", autospec=True, side_effect=AssertionError):
                    with self.assertRaises(_Stop):
                        AtlasSnapshot.load(root)
        self.assertEqual(seen, [1, 1])

    def test_load_rejects_bad_pairs_before_any_column_opens(self) -> None:
        from atlas.engine import _manifest_identity

        with tempfile.TemporaryDirectory() as d:
            _, root, meta = self._saved(d, 2)
            for change in ({"tokenizer_version": 1}, {"tokenizer_version": "2"}, {"tokenizer_version": True},
                           {"tokenizer_version": None}, {"format": "latent-atlas-v2"},
                           {"arrays_dir": "arrays_custom"}, {"format": "latent-atlas-v7"}):
                bad = {**meta, **change}
                if "tokenizer_version" in change and change["tokenizer_version"] is None:
                    bad.pop("tokenizer_version")
                (root / "manifest.json").write_text(json.dumps(bad), encoding="utf-8")
                with self.subTest(change=change), \
                        patch.object(AtlasSnapshot, "_load_v1", autospec=True, side_effect=AssertionError), \
                        patch.object(AtlasSnapshot, "_load_v2", autospec=True, side_effect=AssertionError), \
                        patch.object(np, "load", side_effect=AssertionError):
                    with self.assertRaises(ValueError):
                        AtlasSnapshot.load(root)
                    if "arrays_dir" not in change:
                        with self.assertRaises(ValueError):
                            _manifest_identity(root)

    def test_old_reader_legacy_path_fails_closed_on_v3(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            _, root, meta = self._saved(d, 2)
            self.assertFalse((root / "arrays.npz").exists())

            def old_reader() -> None:  # pre-V3 dispatch: anything not latent-atlas-v2 went to _load_v1
                AtlasSnapshot(dim=meta["dim"], encoder_id=meta["encoder_id"])._load_v1(root, meta)

            with self.assertRaises(FileNotFoundError):  # clean V3 dir: no legacy arrays at all
                old_reader()
            np.savez(root / "arrays.npz", mu_epoch=np.zeros(meta["dim"], dtype=np.float32))
            with self.assertRaises(KeyError):  # a leftover arrays.npz still lacks the v1 JSON keys
                old_reader()

    def test_sync_tier1_checks_tokenizer_on_both_fences(self) -> None:
        from atlas import engine as engine_mod
        from atlas.kv_reader import KvBankStore

        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as kd:
            _, root, _ = self._saved(Path(d) / "idx", 2)
            snap = AtlasSnapshot.load(root)
            tier0 = (int(snap.epoch_id), int(snap.data_version))
            base = snap.__dict__["_disk_bases"][engine_mod._disk_key(root)]
            self.assertTrue(engine_mod._tier0_disk_matches(root, tier0, base, 2))
            self.assertFalse(engine_mod._tier0_disk_matches(root, tier0, base, 1))
            fp = hashlib.sha256(b"v3e-tier1").hexdigest()
            calls: list[int] = []
            real = engine_mod._tier0_disk_matches

            def spy(*a: Any) -> bool:
                calls.append(int(a[3]))
                return real(*a)

            with patch.object(engine_mod, "_tier0_disk_matches", side_effect=spy):
                rep = engine_mod.sync_tier1(snap, KvBankStore(Path(kd) / "kv", fingerprint=fp), None, tier0_dir=root)
            self.assertEqual(calls, [2, 2])  # early fence AND commit fence carry the lineage's tokenizer
            self.assertFalse(rep["tier0_changed"])
            snap._tokenizer_version = 1  # an in-memory view whose tokenizer disagrees with disk
            rep = engine_mod.sync_tier1(snap, KvBankStore(Path(kd) / "kv2", fingerprint=fp), None, tier0_dir=root)
            self.assertEqual((rep["tier0_changed"], rep["published"]), (True, False))

    def test_refresh_refuses_in_lineage_tokenizer_change_and_replaces_warm_bm25(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            _, root, _ = self._saved(Path(d) / "idx", 1)
            reader = Atlas.load(root, HashingEncoder(dim=64))
            self.assertTrue(reader.orient("release hotfix", k=4, evidence_set=True, hybrid_bm25=True).pointers)
            old_bm25 = reader._bm25_for(reader.head().payload)
            self.assertEqual(old_bm25.tokenizer_version, 1)
            self._saved(root, 2)  # an in-place v2 rebuild (fresh lineage) lands on disk
            head = reader.head()
            with self.assertRaisesRegex(ValueError, "tokenizer_version"):
                reader.refresh(root)
            self.assertIs(reader.head(), head)
            self.assertTrue(reader.refresh(root, allow_lineage_reset=True))
            state = reader.head().payload
            self.assertEqual(state.tokenizer_version, 2)
            new_bm25 = reader._bm25_for(state)
            self.assertIsNot(new_bm25, old_bm25)
            self.assertEqual(new_bm25.tokenizer_version, 2)
            res = reader.orient("v2025.12.07", k=4, evidence_set=True, hybrid_bm25=True)
            self.assertIn("v2025.12.07", {t for t, _c, _n in res.query_term_coverage})
            self.assertEqual(res.pointers[0].source_id, "rel/notes.md")

    def test_refresh_reset_decision_comes_from_each_observation_only(self) -> None:
        from atlas import engine as engine_mod

        with tempfile.TemporaryDirectory() as d:
            _, root, _ = self._saved(Path(d) / "idx", 1)
            reader = Atlas.load(root, HashingEncoder(dim=64))
            cur = reader.head().payload
            ident = engine_mod._manifest_identity(root)
            # Race 1: the pre-load read sees a foreign lineage (a sanctioned reset), but the generation
            # actually loaded is the SAME lineage with another tokenizer: refuse, never adopt.
            same_lineage = AtlasSnapshot.load(root)
            same_lineage._tokenizer_version = 2
            same_lineage.data_version = int(cur.data_version) + 1
            with patch.object(engine_mod, "_manifest_identity", return_value=(*ident[:4], "foreign-lineage", 2)), \
                    patch.object(AtlasSnapshot, "load", return_value=same_lineage):
                with self.assertRaisesRegex(ValueError, "tokenizer_version"):
                    reader.refresh(root, allow_lineage_reset=True)
            self.assertIs(reader.head().payload, cur)
            # Race 2: the pre-load read is an ordinary same-lineage successor, but a fresh v2 lineage
            # landed before the load: the LOADED generation decides, and it is adopted as a reset.
            self._saved(Path(d) / "other", 2)
            fresh = AtlasSnapshot.load(Path(d) / "other")
            fresh._disk_bases = {engine_mod._disk_key(root): f"sha256:{fresh._loaded_manifest_sha256}"}  # as from root
            successor = (int(cur.epoch_id), int(cur.data_version) + 1, *ident[2:5], 1)
            real_adopt = Atlas._adopt_and_publish
            with patch.object(engine_mod, "_manifest_identity", return_value=successor), \
                    patch.object(AtlasSnapshot, "load", return_value=fresh), \
                    patch.object(Atlas, "_adopt_and_publish", autospec=True, side_effect=real_adopt) as adopt:
                self.assertTrue(reader.refresh(root, allow_lineage_reset=True))
            self.assertTrue(adopt.call_args.kwargs["allow_lineage_reset"])
            self.assertEqual(reader.head().payload.tokenizer_version, 2)


class V3eBm25fParityTests(unittest.TestCase):
    """`cand_term_matrix` + `_bm25f_weighted(ones)` reproduce `scores_bm25f` to 0 ULP."""

    def _bm25(self, tokenizer_version: int) -> Any:
        atlas = _v3e_atlas(_v3e_sources([
            ("walrus/ledger.md", b"walrus ledger walrus rollout\nledger audit\n"),
            ("walrus/harbor.md", b"harbor ferry walrus\n"),
            ("pay/notes.md", b"note(deadbeef) refund approval\nnote rollout\n"),
            ("ops/kestrel/plan.md", b"deployment window plan\n"),
        ]), tokenizer_version)
        self._keep = atlas  # the BM25 path index reads its pin through a weakref: keep the pin alive
        return atlas._bm25_for(atlas.head().payload)

    def test_zero_ulp_parity(self) -> None:
        from atlas.engine import _bm25f_weighted

        cases = (
            (2, "audit approval", "body-only"),
            (2, "kestrel", "path-only"),
            (2, "walrus ledger rollout kestrel", "combined"),
            (2, "walrus walrus ledger walrus", "repeated-term"),
            (2, "qqqnothere zzznothere", "0-hit"),
            (1, "note(deadbeef) refund", "v1 note(deadbeef)"),
            (1, "walrus ledger rollout kestrel", "v1 combined"),
        )
        for tv, query, label in cases:
            bm25 = self._bm25(tv)
            cand = np.arange(bm25.n, dtype=np.int64)
            for coord in (0.15, 0.0):
                with self.subTest(case=label, coord=coord):
                    full = bm25.scores_bm25f(query, coord_weight=coord)
                    for pos in (cand, cand[::2][::-1]):  # all rows, and an unsorted subset
                        terms, cb, cp, h, posts = bm25.cand_term_matrix(query, pos)
                        self.assertEqual(len(posts), len(terms))
                        hits = h.sum(axis=1).astype(np.int32)
                        got = _bm25f_weighted(cb, cp, hits, np.ones(len(terms)), coord_weight=coord)
                        self.assertEqual([float(x).hex() for x in got], [float(x).hex() for x in full[pos]])
                    terms, cb, cp, h, _ = bm25.cand_term_matrix(query, cand)
                    if label == "0-hit":
                        self.assertFalse(np.any(full) or np.any(h))
                    elif label == "path-only":
                        self.assertTrue(np.any(cp) and not np.any(cb))
                    elif label == "body-only":
                        self.assertTrue(np.any(cb) and not np.any(cp))
                    elif label == "repeated-term":
                        self.assertEqual(terms, ["walrus", "ledger"])  # de-duplicated, query order
                    else:
                        self.assertTrue(np.any(h.sum(axis=1) >= 2))  # the coordination factor is exercised


class V3eHop2GateTests(unittest.TestCase):
    """Rev 13 Item 3: provenance-gated Hop-2 clues, `_safe_clue_term`, and subquery exclusion."""

    SRC = [
        ("pay/walrus.md", b"walrus ledger bridge quokka\nquokka anchor marker\n"),
        ("pay/quokka.md", b"quokka zephyr routing table\nzephyr anchor rollout\n"),
        ("ops/zephyr.md", b"zephyr rollout deployment plan\nrollout window\n"),
    ]

    def test_safe_clue_term(self) -> None:
        from atlas.engine import _safe_clue_term

        for term, ok in (("quokka", True), ("ab", False), ("123", False), ("v12", True), ("x9z", True),
                         ("deadbeefcafebabe", False), ("qzvwxkjhgfdsamnbtr", False), ("apikey123", False)):
            with self.subTest(term=term):
                self.assertEqual(_safe_clue_term(term, version=2, min_len=3), ok)

    def test_v1_pins_and_empty_clues_never_encode_hop2(self) -> None:
        from atlas import engine as engine_mod

        for tv in (1, 2):
            atlas = _v3e_atlas(_v3e_sources(self.SRC), tv)
            state = atlas.head().payload
            ptrs = list(atlas.orient("walrus ledger", k=4).pointers)
            self.assertEqual(engine_mod.signature_clue(state, ptrs, "walrus ledger") == "", tv == 1)
            bm25 = atlas._bm25_for(state)
            seeds = [p.unit_id for p in ptrs]
            if tv == 1:
                self.assertEqual(engine_mod._hop2_tail_lift_gate(state, bm25, seeds, set(), 2, 6), "")
            for q2, sig, s in ((0, 6, seeds), (2, 0, seeds), (2, 6, [])):
                self.assertEqual(engine_mod._hop2_tail_lift_gate(state, bm25, s, set(), q2, sig), "")
            for kw in (dict(fusion_mode="tail_lift"), {}):
                route = kw.get("fusion_mode", "signature")
                with self.subTest(tokenizer_version=tv, route=route), \
                        patch.object(engine_mod, "_encode_hop2_query", wraps=engine_mod._encode_hop2_query) as enc:
                    atlas.orient("walrus ledger", k=6, evidence_set=True, hybrid_bm25=True, sig_2hop=True, **kw)
                    if tv == 1:
                        self.assertEqual(enc.call_count, 0)
                    else:
                        self.assertGreaterEqual(enc.call_count, 1)
                with self.subTest(tokenizer_version=tv, route=route, empty_clue=True), \
                        patch.object(engine_mod, "_encode_hop2_query", wraps=engine_mod._encode_hop2_query) as enc, \
                        patch.object(engine_mod, "_hop2_tail_lift_gate", return_value=""), \
                        patch.object(engine_mod, "signature_clue", return_value=""):
                    atlas.orient("walrus ledger", k=6, evidence_set=True, hybrid_bm25=True, sig_2hop=True, **kw)
                    self.assertEqual(enc.call_count, 0)

    def test_clues_exclude_query_and_subquery_terms(self) -> None:
        from atlas import engine as engine_mod

        atlas = _v3e_atlas(_v3e_sources(self.SRC), 2)
        state = atlas.head().payload
        ptrs = list(atlas.orient("walrus ledger quokka zephyr", k=6).pointers)
        base = engine_mod.signature_clue(state, ptrs, "walrus ledger").split()
        self.assertTrue({"quokka", "zephyr"} & set(base))
        sub = engine_mod.signature_clue(state, ptrs, "walrus ledger", subqueries=("Quokka", "zephyr-rollout")).split()
        self.assertTrue(sub)
        self.assertTrue({"quokka", "zephyr", "rollout", "walrus", "ledger"}.isdisjoint(sub))
        texts: list[str] = []
        real = engine_mod._encode_hop2_query
        with patch.object(engine_mod, "_encode_hop2_query",
                          side_effect=lambda e, t: (texts.append(t), real(e, t))[1]):
            for kw in (dict(fusion_mode="tail_lift"), {}):
                atlas.orient("walrus ledger", subqueries=["quokka marker"], k=6, evidence_set=True,
                             hybrid_bm25=True, sig_2hop=True, **kw)
        self.assertTrue(texts)
        for t in texts:
            clue = set(t.split("\n", 1)[1].split())
            self.assertTrue({"quokka", "marker", "walrus", "ledger"}.isdisjoint(clue), t)


# --------------------------------------------------------------------------- Rev 13 review fixes (Iteration 13)

class V3eReview13FixTests(unittest.TestCase):
    """Linear suffix strip, v2 scrubber precision, manifest-digest freshness, arrays_dir guard, clue cap."""

    def test_strip_alnum_suffix_is_linear_and_matches_regex_semantics(self) -> None:
        import random
        import re as _re

        from atlas.chunk import _strip_alnum_suffix, is_secret_like, scrub_secret_spans

        ref = _re.compile(r"[a-z][a-z0-9]*\Z")
        rng = random.Random(13)
        cases = ["", "a", "_", "4111usd", "4111.1111usd2", "v2025", "12ab3", "ab_", "_ab", "1a2b", "a" * 50 + "_"]
        cases += ["".join(rng.choice("ab09_.-") for _ in range(rng.randint(0, 24))) for _ in range(3000)]
        for s in cases:
            self.assertEqual(_strip_alnum_suffix(s), ref.sub("", s, count=1), s)
        hostile = "a" * 16384 + "_"
        for fn in (_strip_alnum_suffix, lambda t: is_secret_like(t, version=2),
                   lambda t: scrub_secret_spans(t, version=2)):
            t0 = perf_counter()
            fn(hostile)
            self.assertLess(perf_counter() - t0, 0.1)

    def test_v2_keeps_code_identifiers_paths_and_structured_numerics(self) -> None:
        from atlas.chunk import is_secret_like, scrub_secret_spans, tokenize_generic
        from atlas.engine import _secret_like_path

        for text, want in (
            ("src/auth/api_key_loader.py", ["src", "auth", "api_key_loader", "py"]),
            ("sk_learn.metrics", ["sk_learn", "metrics"]),
            ("pk_id", ["pk_id"]),
            ("user.pk_field", ["user", "pk_field"]),
            ("rk_step_size", ["rk_step_size"]),
            ("192.168.100.250", ["192", "168", "100", "250"]),
            ("2026-12-07:23:42:32", ["2026", "12", "07", "23", "42", "32"]),
            ("2026-12-07-23:42:32", ["2026", "12", "07", "23", "42", "32"]),
        ):
            with self.subTest(text=text):
                self.assertEqual(scrub_secret_spans(text, version=2), text)
                self.assertFalse(is_secret_like(text.lower(), version=2))
                self.assertEqual(tokenize_generic(text, version=2), want)
        self.assertEqual(scrub_secret_spans("2026-12-07T23:42:32", version=2), "2026-12-07T23:42:32")
        self.assertFalse(is_secret_like("2026-12-07t23:42:32", version=2))
        self.assertTrue(is_secret_like("999.999.999.999", version=2))  # not an IPv4: still card-like
        for path in ("src/auth/api_key_loader.py", "sk_learn/metrics.py", "models/pk_id.sql",
                     "solvers/rk_test.py"):
            self.assertFalse(_secret_like_path(path), path)
        self.assertTrue(_secret_like_path("tests/sk_test_utils.py"))  # `sk_test_` is a Stripe test-key prefix
        self.assertFalse(is_secret_like("pk_test", version=2))
        self.assertTrue(is_secret_like("sk_" + "test_" + "4ec39hqlyjwdarjtt1zdp7dc", version=2))
        for path in ("notes/report_sk-live-example.md", "private_sk-live/LICENSE", "keys/ghp_abc/x.md"):
            self.assertTrue(_secret_like_path(path), path)
        # A secret path component is dropped alone; grouped digits across `/` still go whole.
        self.assertEqual(scrub_secret_spans("config/sk_live_abc123/settings.py", version=2), "config//settings.py")
        self.assertEqual(scrub_secret_spans("4111/1111/1111/1111", version=2), "")
        self.assertNotIn("1111", scrub_secret_spans("ref/4111/1111/1111/1111", version=2))

    def test_v2_spaced_pan_and_credential_shapes_are_scrubbed(self) -> None:
        from atlas.chunk import scrub_secret_spans, tokenize_generic

        for text, want in (
            ("card 4111 1111 1111 1111 exp", ["card", "exp"]),
            ("4111 1111 1111 1111", []),
            ("amex 3782 822463 10005 end", ["amex", "end"]),
            ("key sk-1234567890abcdef1234 end", ["key", "end"]),
            ("token ghp_abcdefghijklmnop1234 end", ["token", "end"]),
            ("aws AKIAIOSFODNN7EXAMPLE end", ["aws", "end"]),
            ("cfg api_key=secret123456 end", ["cfg", "end"]),
            ("cfg api_key: hunter2bear end", ["cfg", "end"]),
            ("note(sk_live_abc123)", ["note"]),
        ):
            with self.subTest(text=text):
                self.assertEqual(tokenize_generic(text, version=2), want)
        self.assertEqual(scrub_secret_spans("4111 1111 1111 1111", version=2), "")
        for secret in ("1111", "1234567890", "abcdefghijklmnop", "IOSFODNN7", "secret123456", "hunter2bear", "10005"):
            for text in ("card 4111 1111 1111 1111 exp", "key sk-1234567890abcdef1234 end",
                         "token ghp_abcdefghijklmnop1234 end", "aws AKIAIOSFODNN7EXAMPLE end",
                         "cfg api_key=secret123456 end", "cfg api_key: hunter2bear end", "amex 3782 822463 10005 end"):
                self.assertNotIn(secret, scrub_secret_spans(text, version=2))
        # The whole 4-digit-group run goes: a leading 4-digit number never strands the card's tail, and a
        # spaced form of a fixture is scrubbed like its dotted form (known trade-off: 4+ spaced years too).
        self.assertEqual(tokenize_generic("exp 2026 4111 1111 1111 1111", version=2), ["exp"])
        self.assertEqual(tokenize_generic("note 3141 2718 1618 1414", version=2), ["note"])
        self.assertEqual(tokenize_generic("fy 2024 2023 2022", version=2), ["fy", "2024", "2023", "2022"])
        self.assertNotIn("hunter2bear", scrub_secret_spans('{"api_key": "hunter2bear"}', version=2))
        hostile = " ".join(["1111"] * 20000) + "1"
        t0 = perf_counter()
        scrub_secret_spans(hostile, version=2)
        self.assertLess(perf_counter() - t0, 1.0)

    def test_v2_non_ascii_words_match_v1_and_mixed_digit_spans_are_skipped(self) -> None:
        from atlas.chunk import tokenize_generic

        for text in ("café", "Müller", "São Paulo", "Geschäftsführer"):
            with self.subTest(text=text):
                self.assertEqual(tokenize_generic(text, version=2), tokenize_generic(text, version=1))
                self.assertNotEqual(tokenize_generic(text, version=2), [])
        self.assertEqual(tokenize_generic("café", version=2), ["caf"])
        self.assertEqual(tokenize_generic("12.5K", version=2), [])  # Kelvin sign next to ASCII digits
        self.assertEqual(tokenize_generic("12.5٢", version=2), [])  # Arabic-Indic digit

    def test_all_rev13_secret_fixtures_still_pass(self) -> None:
        from atlas.chunk import scrub_secret_spans, tokenize_generic

        self.assertEqual(len(_V3E_SECRET_FIXTURES), 19)
        for text, want in _V3E_SECRET_FIXTURES.items():
            with self.subTest(text=text):
                self.assertEqual(tokenize_generic(text, version=2), want)
                scrubbed = scrub_secret_spans(text, version=2)
                self.assertFalse(any(f in scrubbed for f in _V3E_SECRET_FRAGMENTS), scrubbed)

    def test_save_and_maintain_keep_the_loaded_manifest_digest_fresh(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atlas = _v3e_atlas(_v3e_sources())
            atlas.save(root)
            sha_a = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
            self.assertEqual(atlas.snapshot._loaded_manifest_sha256, sha_a)  # (a) save() stamps the committed bytes
            loaded = Atlas.load(root, HashingEncoder(dim=64))
            self.assertEqual(loaded.head().payload.loaded_manifest_sha256, sha_a)
            # (b) persist_dir publishes the NEW committed digest, never the pre-mutation one.
            loaded.maintain(add_or_edit_sources=[("late/a.md", b"walrus harbor late addition\n")], persist_dir=root)
            sha_b = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
            self.assertNotEqual(sha_a, sha_b)
            self.assertEqual(loaded.head().payload.loaded_manifest_sha256, sha_b)
            self.assertEqual(loaded.snapshot._loaded_manifest_sha256, sha_b)
            res = loaded.orient("walrus harbor", k=4, evidence_set=True, hybrid_bm25=True)
            self.assertEqual(res.loaded_manifest_sha256, sha_b)
            # (c) in-memory maintain clears it: the live state is no longer any manifest on disk.
            loaded.maintain(add_or_edit_sources=[("late/b.md", b"walrus harbor memory only\n")])
            self.assertEqual(loaded.head().payload.loaded_manifest_sha256, "")
            self.assertEqual(loaded.snapshot._loaded_manifest_sha256, "")
            self.assertEqual(loaded.orient("walrus harbor", k=4).loaded_manifest_sha256, "")

    def test_format_v2_and_v3_arrays_dir_traversal_is_rejected(self) -> None:
        from atlas.snapshot import (
            FORMAT_V2, FORMAT_V3, _parse_published_arrays, validate_manifest_format_and_tokenizer as val,
        )

        good = "arrays_e1_v3_0123abcd"
        self.assertEqual(val({"format": FORMAT_V2, "arrays_dir": "arrays_custom"}), (FORMAT_V2, 1))
        for bad in ("../escape", "..", "a/b", "a\\b", "C:x", "/abs", "\\\\srv\\share", ".", "x\x00"):
            for meta in ({"format": FORMAT_V2, "arrays_dir": bad},
                         {"format": FORMAT_V3, "tokenizer_version": 2, "arrays_dir": bad}):
                with self.subTest(meta=meta):
                    with self.assertRaises(ValueError):
                        val(meta)
                    self.assertFalse(_parse_published_arrays(json.dumps(meta).encode())[3])
        self.assertTrue(_parse_published_arrays(json.dumps(
            {"format": FORMAT_V3, "tokenizer_version": 2, "arrays_dir": good}).encode())[3])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "idx"
            _v3e_atlas(_v3e_sources(), tokenizer_version=1).save(root)  # a v1 lineage writes FORMAT_V2
            meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["format"], FORMAT_V2)
            meta["arrays_dir"] = "../escape"
            (root / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
            t0 = perf_counter()
            with self.assertRaises(ValueError):
                AtlasSnapshot.load(root)
            self.assertLess(perf_counter() - t0, 5.0)  # fails closed at once, no retry loop

    def test_hop2_tail_lift_clue_is_bounded_by_the_clue_cap(self) -> None:
        from types import SimpleNamespace

        from atlas import engine as engine_mod

        anchors = [(0.0, 0, "x" * 300), (0.0, 1, "walrus"), *((0.0, i, f"term{i:03d}" + "q" * 40) for i in range(2, 12))]
        with patch.object(engine_mod, "_select_tail_lift_hop2_anchors", return_value=anchors):
            clue = engine_mod._hop2_tail_lift_gate(SimpleNamespace(tokenizer_version=2), None, [1], set(), 2, 12)
        self.assertLessEqual(len(clue), engine_mod._MAX_CLUE_CHARS)
        self.assertNotIn("x" * 10, clue)  # an over-cap term is skipped, never cut
        self.assertTrue(clue.startswith("walrus "))
        self.assertTrue(set(clue.split()) <= {t for _, _, t in anchors})

    def test_cand_term_matrix_uses_candidate_norms_with_exact_parity(self) -> None:
        from atlas.engine import _bm25f_weighted

        atlas = _v3e_atlas(_v3e_sources([("pay/walrus.md", b"walrus ledger bridge quokka\nquokka marker\n")]))
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        bm25._ensure_path_index()
        cand = np.asarray([5, 0, 3, 11, 2], dtype=np.int64)
        full_b, full_p = bm25._bm25f_field_norms(0.75)
        sub_b, sub_p = bm25._bm25f_field_norms(0.75, cand)
        self.assertEqual([x.hex() for x in sub_b.tolist()], [x.hex() for x in full_b[cand].tolist()])
        self.assertEqual([x.hex() for x in sub_p.tolist()], [x.hex() for x in full_p[cand].tolist()])
        for q in ("walrus ledger quokka", "shared marker beacon topic3", "misc refund"):
            terms, cb, cp, h, _ = bm25.cand_term_matrix(q, cand)
            got = _bm25f_weighted(cb, cp, h.sum(axis=1).astype(np.int32), np.ones(len(terms)))
            want = bm25.scores_bm25f(q)[cand]
            self.assertEqual([float(x).hex() for x in got], [float(x).hex() for x in want], q)


# --------------------------------------------------------------------------- Rev 14 review fixes (Iteration 14)

class V3eReview14FixTests(unittest.TestCase):
    """Hyphenated pk-/rk- paths, multi-space PANs, pin digest on save/whitening, Hop-2 over-cap
    fallback, V1 predecessor arrays_dir, and ISO nanosecond timestamps."""

    def test_hyphenated_pk_rk_shapes_are_secret_and_snake_case_identifiers_stay(self) -> None:
        from atlas.chunk import has_secret_prefix_v2, is_secret_like, tokenize_generic
        from atlas.engine import _secret_like_path

        for path in ("keys/pk-test-51Habc9.md", "keys/rk-live-77xyzQ.md", "pk-live-abcd/x.md", "a\\rk-test-wxyz.py",
                     "cfg/pk-1234.json"):
            with self.subTest(path=path):
                self.assertTrue(_secret_like_path(path))
                self.assertTrue(has_secret_prefix_v2(path.lower()))
        for path in ("models/pk_id.py", "orm/user.pk_field.py", "solvers/rk_step_size.py", "tests/rk_test.py",
                     "sk_learn.metrics", "src/auth/api_key_loader.py", "net/network-config.md",
                     "ui/dark-mode.css", "pk-x/a.md"):
            with self.subTest(path=path):
                self.assertFalse(_secret_like_path(path))
        self.assertTrue(is_secret_like("pk-test-abc1", version=2))
        self.assertEqual(tokenize_generic("pk-test-abc1 rk-live-xyz9 pk_id rk_step_size", version=2),
                         ["pk_id", "rk_step_size"])

    def test_multi_space_and_tab_grouped_pans_never_reach_the_v2_vocabulary(self) -> None:
        from atlas.chunk import scrub_secret_spans, tokenize_generic

        texts = ("card 4111  1111  1111  1111 ok", "tab 4111\t\t1111\t1111\t1111 end",
                 "mixed 4111 \t 1111  1111\t\t1111 done", "amex 3782  822463\t\t10005 fin")
        for text in texts:
            with self.subTest(text=text):
                toks = tokenize_generic(text, version=2)
                self.assertEqual(len(toks), 2, toks)
                self.assertFalse(any(ch.isdigit() for t in toks for ch in t), toks)
                scrubbed = scrub_secret_spans(text, version=2)
                self.assertFalse(any(f in scrubbed for f in ("4111", "1111", "3782", "822463", "10005")), scrubbed)
        doc = ("walrus ledger bridge\n" + "\n".join(f"walrus ledger {t} quokka" for t in texts) + "\n").encode()
        atlas = _v3e_atlas(_v3e_sources([("pay/cards.md", doc)]))
        frags = ("4111", "1111", "3782", "822463", "10005")
        live = list(atlas.head().payload.vocab)
        self.assertIn("walrus", live)
        self.assertEqual([t for t in live if any(f in t for f in frags)], [])
        with tempfile.TemporaryDirectory() as d:
            atlas.save(d)
            persisted = list(AtlasSnapshot.load(d)._vocab)
            self.assertIn("walrus", persisted)
            self.assertEqual([t for t in persisted if any(f in t for f in frags)], [])

    def test_atlas_save_stamps_the_committed_digest_on_the_serving_pin(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atlas = _v3e_atlas(_v3e_sources())
            self.assertEqual(atlas.head().payload.loaded_manifest_sha256, "")
            pin_before = atlas.head()
            atlas.save(root)
            sha_a = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
            self.assertEqual(atlas.head().payload.loaded_manifest_sha256, sha_a)
            self.assertIs(atlas.head(), pin_before)  # same pinned content: no successor pin / cache churn
            self.assertEqual(atlas.orient("walrus harbor", k=4).loaded_manifest_sha256, sha_a)
            atlas.maintain(add_or_edit_sources=[("late/a.md", b"walrus harbor late addition\n")])
            self.assertEqual(atlas.head().payload.loaded_manifest_sha256, "")
            atlas.save(root)
            sha_b = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
            self.assertNotEqual(sha_a, sha_b)
            self.assertEqual(atlas.head().payload.loaded_manifest_sha256, sha_b)  # never the stale sha_a
            self.assertEqual(atlas.orient("walrus harbor", k=4).loaded_manifest_sha256, sha_b)

    def test_apply_whitening_never_stamps_the_pre_rotation_digest(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _v3e_atlas(_v3e_sources()).save(root)
            sha = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
            loaded = Atlas.load(root, HashingEncoder(dim=64))
            epoch = loaded.head().payload.epoch_id
            self.assertEqual(loaded.head().payload.loaded_manifest_sha256, sha)
            loaded.apply_whitening()
            self.assertEqual(loaded.head().payload.epoch_id, epoch + 1)
            self.assertEqual(loaded.head().payload.loaded_manifest_sha256, "")
            self.assertEqual(loaded.snapshot._loaded_manifest_sha256, "")
            self.assertEqual(loaded.orient("walrus harbor", k=4).loaded_manifest_sha256, "")
            snap = AtlasSnapshot.load(root)  # the snapshot-level rotation path clears it too
            self.assertEqual(snap._loaded_manifest_sha256, sha)
            snap.apply_whitening()
            self.assertEqual(snap._loaded_manifest_sha256, "")
            loaded.save(root)  # persisting the rotation re-stamps the committed digest
            self.assertEqual(loaded.head().payload.loaded_manifest_sha256,
                             hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest())

    def test_format_v1_predecessor_arrays_dir_is_ignored_and_never_touched_on_save(self) -> None:
        import os

        from atlas.snapshot import _parse_published_arrays

        v1 = {"arrays_dir": "../escape", "epoch_id": 1, "data_version": 1}
        self.assertEqual(_parse_published_arrays(json.dumps(v1).encode()), (None, {}, None, True))
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            escape, root = base / "escape", base / "idx"
            escape.mkdir()
            root.mkdir()
            os.utime(escape, (1_000_000, 1_000_000))
            (root / "manifest.json").write_text(json.dumps(v1), encoding="utf-8")
            _v3e_atlas(_v3e_sources()).save(root)
            self.assertEqual(escape.stat().st_mtime, 1_000_000)  # os.utime never reached ../escape
            meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            self.assertNotIn("superseded_dir", meta)
            self.assertNotIn("escape", json.dumps(meta.get("retained_arrays", {})))
            self.assertTrue(escape.is_dir())

    def test_iso_nanosecond_timestamps_survive_every_scrub_pass_and_the_tokenizer(self) -> None:
        from atlas.chunk import is_secret_like, scrub_secret_spans, tokenize_generic

        ts = "2025-12-07T14:02:03.123456789Z"
        for text, want in (
            (ts, ["2025", "12", "07t14", "02", "03.123456789z"]),
            (f"logged {ts} ok", ["logged", "2025", "12", "07t14", "02", "03.123456789z", "ok"]),
            (f"logs/{ts}", ["logs", "2025", "12", "07t14", "02", "03.123456789z"]),
            ("at 2025-12-07T14:02:03.123456789+05:30", ["2025", "12", "07t14", "02", "03.123456789", "05", "30"]),
            ("2025-12-07T14:02:03.123456789-05:00", ["2025", "12", "07t14", "02", "03.123456789", "05", "00"]),
        ):
            with self.subTest(text=text):
                self.assertEqual(scrub_secret_spans(text, version=2), text)
                self.assertEqual(tokenize_generic(text, version=2), want)
        self.assertFalse(is_secret_like(ts, version=2))
        self.assertFalse(is_secret_like(f"logs/{ts}", version=2))
        # The exemption covers ONLY the calendar-constrained characters: glued card digits still go.
        for text in ("x 2025-12-07T14:02:03.1234567894111111111111 y", "4111-1111-1111-1111-2025-12-07T14:02:03Z",
                     "2025-12-07T14:02:03Z_4111111111111111", "ref 4111.1111.1111.1111/2025-12-07T14:02:03.5Z"):
            with self.subTest(text=text):
                scrubbed = scrub_secret_spans(text, version=2)
                self.assertNotIn("4111", scrubbed)
                self.assertNotIn("1111", scrubbed)
                self.assertFalse(any("4111" in t or "1111" in t for t in tokenize_generic(text, version=2)))

    def test_hop2_over_cap_bridge_fills_before_ordinary_over_cap_picks(self) -> None:
        # A fixed valid clue whose ONLY eligible occurrence sits in a source already at cap 1: it
        # must enter through the post-fill Hop-2 fallback, never be displaced by an ordinary
        # over-cap fill pick from the same source.
        from atlas import engine as engine_mod

        def para(words: list[str]) -> str:
            return " ".join(words[i % len(words)] for i in range(110)) + ".\n\n"

        main = (para(["walrus", "ledger", "harbor", "manifest", "audit"])
                + para(["zebrafinch", "plumage", "songbird", "aviary", "molting"])
                + para(["walrus", "ledger", "harbor", "audit", "routing"])).encode()
        sources = [("svc/main.md", main), ("ops/t.md", b"walrus ledger harbor tally\n"),
                   ("ops/u.md", b"walrus ledger quota sheet\n"),
                   *((f"misc/f{i}.md", f"orchard pruning topic{i} season\n".encode()) for i in range(10))]
        atlas = _v3e_atlas(sources)
        state = atlas.head().payload
        main_units = sorted((state.pointers[u].byte_start, u) for u in state.active_ids.tolist()
                            if state.pointers[u].source_id == "svc/main.md")
        self.assertEqual(len(main_units), 3)
        bridge_start = main_units[1][0]
        self.assertIn(b"zebrafinch", main[bridge_start:main_units[2][0]])
        with patch.object(engine_mod, "_hop2_tail_lift_gate", return_value="zebrafinch plumage"):
            res = atlas.orient("walrus ledger harbor audit", k=4, evidence_set=True, hybrid_bm25=True,
                               fusion_mode="tail_lift", sig_2hop=True, max_per_source=1)
        got = [(p.source_id, p.byte_start, role) for p, role in zip(res.pointers, res.pointer_roles)]
        self.assertEqual(len(got), 4, got)
        self.assertEqual(got[-1], ("svc/main.md", bridge_start, "hop2"), got)
        self.assertEqual([g for g in got if g[0] == "svc/main.md" and g[1] == main_units[0][0]], [], got)


# --------------------------------------------------------------------------- Execution diff re-review v2 fixes

class V3eExecReviewV2FixTests(unittest.TestCase):
    """Delimiter-adjacent grouped PANs, alphabetic Stripe-key suffixes, save-to-other-dir digest,
    nanosecond ISO timestamps before punctuation (linear time), and V1 non-string arrays_dir."""

    def test_csv_delimited_grouped_pans_never_reach_the_v2_vocabulary(self) -> None:
        from atlas.chunk import scrub_secret_spans, tokenize_generic

        frags = ("4111", "1111", "3411", "111111", "11111")
        texts = ("col,4111 1111  1111\t1111,next", "col,3411 111111  11111,next",
                 "row;4111\t1111 1111  1111;tail", 'json["4111 1111 1111 1111"]end',
                 "ref(3411  111111\t11111)done", "qty,42,4111 1111\t1111 1111,next")
        for text in texts:
            with self.subTest(text=text):
                toks = tokenize_generic(text, version=2)
                self.assertFalse([t for t in toks if any(ch.isdigit() for ch in t) and t != "42"], toks)
                self.assertTrue(toks, toks)  # the neighbouring words survive
                scrubbed = scrub_secret_spans(text, version=2)
                self.assertFalse(any(f in scrubbed for f in frags), scrubbed)
        self.assertEqual(tokenize_generic("col,4111 1111  1111\t1111,next", version=2), ["col", "next"])
        self.assertEqual(tokenize_generic("col,3411 111111  11111,next", version=2), ["col", "next"])
        doc = ("walrus ledger bridge\n" + "\n".join(f"walrus,{t},quokka" for t in texts) + "\n").encode()
        atlas = _v3e_atlas(_v3e_sources([("pay/cards.csv", doc)]))
        live = list(atlas.head().payload.vocab)
        self.assertIn("walrus", live)
        self.assertEqual([t for t in live if any(f in t for f in frags)], [])
        with tempfile.TemporaryDirectory() as d:
            atlas.save(d)
            persisted = list(AtlasSnapshot.load(d)._vocab)
            self.assertIn("quokka", persisted)
            self.assertEqual([t for t in persisted if any(f in t for f in frags)], [])

    def test_alphabetic_suffix_stripe_keys_are_secret_and_code_names_stay(self) -> None:
        from atlas.chunk import has_secret_prefix_v2, is_secret_like, scrub_secret_spans, tokenize_generic
        from atlas.engine import _secret_like_path

        for term in ("sk_live_abcdefgh", "rk_test_abcdefgh", "pk_live_abcdefgh", "sk_test_utils",
                     "pk_test_x", "rk_live_q"):
            with self.subTest(term=term):
                self.assertTrue(has_secret_prefix_v2(term))
                self.assertTrue(is_secret_like(term, version=2))
                self.assertEqual(scrub_secret_spans(f"a {term} b", version=2).split(), ["a", "b"])
        for path in ("docs/sk_live_abcdefgh.md", "keys/rk_test_abcdefgh.md", "pk_live_abcdefgh/x.md",
                     "tests/sk_test_utils.py"):
            self.assertTrue(_secret_like_path(path), path)
        for path in ("sk_learn.metrics", "sk_learn/metrics.py", "models/pk_id.sql", "orm/user.pk_field.py",
                     "solvers/rk_step_size.py", "tests/rk_test.py", "src/auth/api_key_loader.py"):
            self.assertFalse(_secret_like_path(path), path)
        self.assertFalse(is_secret_like("pk_test", version=2))
        self.assertEqual(tokenize_generic("sk_live_abcdefgh rk_test_abcdefgh sk_learn pk_id rk_step_size", version=2),
                         ["sk_learn", "pk_id", "rk_step_size"])

    def test_cross_directory_maintain_rebinds_the_serving_digest_to_the_destination(self) -> None:
        """maintain(persist_dir=dest) on an Atlas loaded from A durably commits to dest and serves from dest: the
        live pin carries sha256(dest/manifest.json) (never an empty digest) and MCP serves it; A is untouched."""
        from atlas.mcp_orient import OrientServer

        def sha(p: Path) -> str:
            return hashlib.sha256((p / "manifest.json").read_bytes()).hexdigest()

        query = {"query": "shared marker beacon", "k": 4}
        with tempfile.TemporaryDirectory() as d:
            dir_a, dest = Path(d) / "a", Path(d) / "dest"
            _v3e_atlas(_v3e_sources()).save(dir_a)
            a_bytes = (dir_a / "manifest.json").read_bytes()
            loaded = Atlas.load(dir_a, HashingEncoder(dim=64))
            bound_to_a = OrientServer(loaded, evidence_set=True, hybrid_bm25=True)  # index dir fixed at A
            loaded.maintain(add_or_edit_sources=[("late/a.md", b"walrus harbor late addition\n")], persist_dir=dest)
            sha_dest = sha(dest)
            self.assertEqual((dir_a / "manifest.json").read_bytes(), a_bytes)  # A is never written
            self.assertEqual(loaded.head().payload.loaded_manifest_sha256, sha_dest)
            self.assertEqual(loaded.snapshot._loaded_manifest_sha256, sha_dest)
            self.assertEqual(Path(loaded.snapshot._loaded_dir), dest.resolve())
            self.assertEqual(loaded.orient("walrus harbor", k=4).loaded_manifest_sha256, sha_dest)
            for server in (OrientServer(loaded, evidence_set=True, hybrid_bm25=True),  # follows the loaded dir
                           OrientServer(loaded, index_dir=dest, evidence_set=True, hybrid_bm25=True)):
                self.assertEqual(server._index_dir, dest.resolve())
                resp = server.call_orient(query)
                self.assertTrue(resp["structuredContent"]["pointers"])
                self.assertNotIn("ORIENTATION_ABORTED", json.dumps(resp))
            # A server that vouches only for A's manifest fails closed on the dest pin (never serves it).
            self.assertEqual(bound_to_a.call_orient(query)["structuredContent"]["pointers"], [])
            # A second maintain into dest re-stamps; a later save back to A is an export and keeps dest's digest.
            loaded.maintain(add_or_edit_sources=[("late/b.md", b"walrus harbor second addition\n")], persist_dir=dest)
            sha_dest2 = sha(dest)
            self.assertNotEqual(sha_dest2, sha_dest)
            self.assertEqual(loaded.head().payload.loaded_manifest_sha256, sha_dest2)
            loaded.save(dir_a)
            self.assertNotEqual(sha(dir_a), sha_dest2)
            self.assertEqual(loaded.head().payload.loaded_manifest_sha256, sha_dest2)
            self.assertEqual(loaded.snapshot._loaded_manifest_sha256, sha_dest2)
            self.assertTrue(OrientServer(loaded, evidence_set=True, hybrid_bm25=True).call_orient(query)
                            ["structuredContent"]["pointers"])
            # A never-loaded (in-memory) Atlas stamps dest's digest but stays in-memory: no loaded dir appears.
            mem = _v3e_atlas(_v3e_sources())
            mem.maintain(add_or_edit_sources=[("late/m.md", b"walrus harbor memory\n")], persist_dir=Path(d) / "m")
            self.assertEqual(mem.head().payload.loaded_manifest_sha256, sha(Path(d) / "m"))
            self.assertIsNone(getattr(mem.snapshot, "_loaded_dir", None))
            self.assertIsNone(OrientServer(mem, evidence_set=True, hybrid_bm25=True)._index_dir)

    def test_save_to_a_second_dir_keeps_the_loaded_dirs_serving_digest(self) -> None:
        from atlas.mcp_orient import OrientServer

        with tempfile.TemporaryDirectory() as d:
            dir_a, dir_b, dir_c = Path(d) / "a", Path(d) / "b", Path(d) / "c"
            _v3e_atlas(_v3e_sources()).save(dir_a)
            sha_a = hashlib.sha256((dir_a / "manifest.json").read_bytes()).hexdigest()
            loaded = Atlas.load(dir_a, HashingEncoder(dim=64))
            loaded_dir = loaded.snapshot._loaded_dir
            self.assertEqual(loaded.head().payload.loaded_manifest_sha256, sha_a)
            loaded.save(dir_b)  # a backup/export to a DIFFERENT directory
            sha_b = hashlib.sha256((dir_b / "manifest.json").read_bytes()).hexdigest()
            self.assertNotEqual(sha_a, sha_b)
            self.assertEqual(loaded.snapshot._loaded_manifest_sha256, sha_a)
            self.assertEqual(loaded.snapshot._loaded_dir, loaded_dir)
            self.assertEqual(loaded.head().payload.loaded_manifest_sha256, sha_a)
            self.assertEqual(loaded.orient("walrus harbor", k=4).loaded_manifest_sha256, sha_a)
            # Serving against A still releases pointers (no pin_manifest_mismatch abort).
            resp = OrientServer(loaded, evidence_set=True, hybrid_bm25=True).call_orient(
                {"query": "shared marker beacon", "k": 4})
            self.assertTrue(resp["structuredContent"]["pointers"])
            self.assertNotIn("ORIENTATION_ABORTED", json.dumps(resp))
            # AtlasSnapshot.save to another dir leaves the snapshot-level digest untouched too.
            snap = AtlasSnapshot.load(dir_a)
            snap.save(Path(d) / "snap_b")
            self.assertEqual(snap._loaded_manifest_sha256, sha_a)
            # Saving back into A itself still re-stamps.
            loaded.maintain(add_or_edit_sources=[("late/a.md", b"walrus harbor late addition\n")])
            loaded.save(dir_a)
            sha_a2 = hashlib.sha256((dir_a / "manifest.json").read_bytes()).hexdigest()
            self.assertEqual(loaded.head().payload.loaded_manifest_sha256, sha_a2)
            # maintain(persist_dir=C) from an A-loaded atlas commits to C and serves from C: the pin binds C's
            # committed manifest, never A's now-stale digest and never an empty one (see the cross-directory test).
            loaded.maintain(add_or_edit_sources=[("late/c.md", b"walrus harbor elsewhere\n")], persist_dir=dir_c)
            sha_c = hashlib.sha256((dir_c / "manifest.json").read_bytes()).hexdigest()
            self.assertNotEqual(sha_c, sha_a2)
            self.assertEqual(loaded.head().payload.loaded_manifest_sha256, sha_c)

    def test_nanosecond_iso_timestamp_before_punctuation_keeps_its_fraction_in_linear_time(self) -> None:
        from atlas.chunk import tokenize_generic

        self.assertEqual(tokenize_generic("2025-12-07T14:02:03.123456789Z,next", version=2),
                         ["2025", "12", "07t14", "02", "03.123456789z", "next"])
        for tail in (",next", ";next", ")next", ".next", '"next'):
            with self.subTest(tail=tail):
                toks = tokenize_generic(f"2025-12-07T14:02:03.123456789Z{tail}", version=2)
                self.assertIn("03.123456789z", toks)
                self.assertIn("next", toks)
        # Two date-times joined by a comma in ONE span each keep their fractional seconds.
        self.assertEqual(tokenize_generic("2025-12-07T14:02:03.5Z,2025-12-08T01:02:03.25Z", version=2),
                         ["2025", "12", "07t14", "02", "03.5z", "2025", "12", "08t01", "02", "03.25z"])
        # A secret glued after the timestamp's punctuation is still judged alone and dropped.
        self.assertNotIn("sk_live_abcdefgh", tokenize_generic("2025-12-07T14:02:03Z,sk_live_abcdefgh", version=2))
        text = " ".join(f"2025-12-{i % 28 + 1:02d}T14:02:03.{i:09d}Z,ev{i}" for i in range(2000))
        toks = tokenize_generic(text, version=2)  # warm-up
        self.assertEqual(sum(t.endswith("z") and "." in t for t in toks), 2000)
        best = float("inf")
        for _ in range(3):
            t0 = perf_counter()
            tokenize_generic(text, version=2)
            best = min(best, perf_counter() - t0)
        self.assertLess(best, 0.2)

    def test_format_v1_non_string_arrays_dir_is_ignored_before_type_checks(self) -> None:
        from atlas.snapshot import _parse_published_arrays

        for val in (123, None, [1, 2], {"x": 1}, "../escape", True, 1.5):
            for base in ({"epoch_id": 1, "data_version": 1}, {"format": "latent-atlas-v1"}):
                meta = {**base, "arrays_dir": val}
                with self.subTest(meta=meta):
                    self.assertEqual(_parse_published_arrays(json.dumps(meta).encode()), (None, {}, None, True))
        # V2 still fails closed on a non-string arrays_dir.
        self.assertFalse(_parse_published_arrays(b'{"format":"latent-atlas-v2","arrays_dir":123}')[3])


class V4aTrashOwnershipTests(unittest.TestCase):
    """Trash deletion needs a writer-minted, unoccupied name AND the owner token this writer wrote
    into the set it moved; rooted retention spellings never confer ownership on a local directory."""

    @staticmethod
    def _manifest(out: Path) -> dict[str, Any]:
        return json.loads((out / "manifest.json").read_text(encoding="utf-8"))

    def _expiring(self, out: Path) -> tuple[Atlas, str]:
        """Two saves: the first set is now a superseded predecessor that the next save expires."""
        atlas = _v3e_atlas(_v3e_sources())
        atlas.save(out)
        first = self._manifest(out)["arrays_dir"]
        atlas.save(out)
        return atlas, first

    @staticmethod
    def _unowned(path: Path) -> Path:
        path.mkdir()
        (path / "keep.txt").write_text("user data", encoding="utf-8")
        return path / "keep.txt"

    def test_pre_publish_trash_collision_never_mints_or_deletes_the_unowned_directory(self) -> None:
        import uuid
        import atlas.snapshot as snap_mod

        fixed = uuid.UUID("cafebabe" + "0" * 24)
        with tempfile.TemporaryDirectory() as d, patch.object(snap_mod, "_ARRAYS_GRACE_S", 0.0):
            out = Path(d)
            atlas, first = self._expiring(out)
            keep = self._unowned(out / f".trash_{first}_cafebabe")
            with patch.object(snap_mod.uuid, "uuid4", return_value=fixed):
                atlas.save(out)  # save 1: all 16 candidates are occupied -> nothing minted for `first`
            m = self._manifest(out)
            self.assertEqual([n for n in m.get("retained_trash", {}) if first in n], [])
            self.assertTrue((out / first).is_dir())
            self.assertIn(first, m["retained_arrays"])  # still recorded: retried next save
            self.assertTrue(keep.exists())
            atlas.save(out)  # save 2: `first` moves to a fresh name and is deleted
            self.assertFalse((out / first).exists())
            self.assertTrue(keep.exists())
            self.assertNotIn(keep.parent.name, self._manifest(out).get("retained_trash", {}))
            atlas.save(out)
            self.assertTrue(keep.exists())

    def test_post_publish_trash_race_never_deletes_the_unowned_directory(self) -> None:
        import atlas.snapshot as snap_mod

        with tempfile.TemporaryDirectory() as d, patch.object(snap_mod, "_ARRAYS_GRACE_S", 0.0):
            out = Path(d)
            atlas, first = self._expiring(out)
            raced: list[Path] = []

            def occupy_minted_name(_token: str) -> None:
                (tmp,) = out.glob("manifest.*.tmp")
                minted = json.loads(tmp.read_text(encoding="utf-8"))["retained_trash"]
                (name,) = [n for n in minted if n.startswith(f".trash_{first}_")]
                raced.append(self._unowned(out / name))

            atlas.save(out, before_replace=occupy_minted_name)  # save 1: the rename finds it occupied
            (keep,) = raced
            self.assertTrue(keep.exists())
            self.assertEqual(sorted(p.name for p in keep.parent.iterdir()), ["keep.txt"])  # no marker planted
            self.assertTrue((out / first).is_dir())
            self.assertFalse((out / first / snap_mod._TRASH_OWNER_MARKER).exists())  # marker withdrawn
            atlas.save(out)  # save 2: the occupied name is neither carried forward nor deleted
            self.assertTrue(keep.exists())
            self.assertNotIn(keep.parent.name, self._manifest(out).get("retained_trash", {}))
            self.assertFalse((out / first).exists())  # retried under a fresh, unoccupied name
            atlas.save(out)
            self.assertTrue(keep.exists())

    def test_owned_trash_whose_first_delete_fails_keeps_its_marker_and_is_finished_next_save(self) -> None:
        import atlas.snapshot as snap_mod

        real_unlink = snap_mod.os.unlink

        def locked_unlink(path, *args, **kwargs):  # a still-mapped column file (Windows)
            p = Path(path)
            if any(part.startswith(".trash_arrays_") for part in p.parts) and p.name.endswith(".npy"):
                raise PermissionError(13, "file is mapped", str(p))
            return real_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as d, patch.object(snap_mod, "_ARRAYS_GRACE_S", 0.0):
            out = Path(d)
            atlas, first = self._expiring(out)
            with patch.object(snap_mod.os, "unlink", side_effect=locked_unlink):
                atlas.save(out)  # save 1: moved aside, delete fails part-way
            self.assertFalse((out / first).exists())
            recorded = self._manifest(out)["retained_trash"]
            (name,) = [n for n in recorded if n.startswith(f".trash_{first}_")]
            trash = out / name
            marker = trash / snap_mod._TRASH_OWNER_MARKER
            self.assertTrue(marker.is_file())
            self.assertEqual(marker.read_text(encoding="utf-8"), recorded[name])
            self.assertTrue(list(trash.rglob("*.npy")))  # the set now lives at trash / first
            atlas.save(out)  # save 2: the owner token is verified and cleanup finishes
            self.assertFalse(trash.exists())
            atlas.save(out)
            self.assertNotIn(name, self._manifest(out).get("retained_trash", {}))

    def test_write_trash_owner_never_overwrites_an_existing_marker_or_hard_link(self) -> None:
        import os
        from atlas.snapshot import _TRASH_OWNER_MARKER, _write_trash_owner

        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            existing = base / "existing"
            existing.mkdir()
            (existing / _TRASH_OWNER_MARKER).write_bytes(b"prior marker bytes")
            self.assertFalse(_write_trash_owner(existing, "f" * 32))
            self.assertEqual((existing / _TRASH_OWNER_MARKER).read_bytes(), b"prior marker bytes")

            linked = base / "linked"
            linked.mkdir()
            victim = base / "victim.txt"
            victim.write_bytes(b"victim bytes")
            os.link(victim, linked / _TRASH_OWNER_MARKER)
            self.assertFalse(_write_trash_owner(linked, "f" * 32))
            self.assertEqual(victim.read_bytes(), b"victim bytes")
            self.assertEqual((linked / _TRASH_OWNER_MARKER).read_bytes(), b"victim bytes")

            fresh = base / "fresh"
            fresh.mkdir()
            self.assertTrue(_write_trash_owner(fresh, "f" * 32))
            self.assertEqual((fresh / _TRASH_OWNER_MARKER).read_bytes(), b"f" * 32)

    def test_write_trash_owner_cleans_up_partial_marker_on_write_failure(self) -> None:
        import errno
        import io
        import os
        import atlas.snapshot as snap_mod

        class _DiskFull(io.FileIO):
            def write(self, _b):  # type: ignore[override]
                raise OSError(errno.ENOSPC, "no space")

        real_open, real_fdopen = snap_mod.os.open, snap_mod.os.fdopen
        marker_fds: set[int] = set()

        def tracking_open(path, *args, **kwargs):
            fd = real_open(path, *args, **kwargs)
            if Path(path).name == snap_mod._TRASH_OWNER_MARKER:
                marker_fds.add(fd)
            return fd

        def full_fdopen(fd, *args, **kwargs):  # only the marker's fd hits a full disk
            if fd in marker_fds:
                return _DiskFull(fd, "wb")
            return real_fdopen(fd, *args, **kwargs)

        def disk_full():
            return patch.multiple(snap_mod.os, open=tracking_open, fdopen=full_fdopen)

        with tempfile.TemporaryDirectory() as d:
            trash = Path(d) / ".trash_arrays_e1_v1_feedcafe_0badf00d"
            trash.mkdir()
            with disk_full():
                self.assertFalse(snap_mod._write_trash_owner(trash, "f" * 32))
            self.assertFalse(os.path.lexists(trash / snap_mod._TRASH_OWNER_MARKER))
            os.rmdir(trash)  # nothing partial left behind
            self.assertFalse(trash.exists())

        with tempfile.TemporaryDirectory() as d, patch.object(snap_mod, "_ARRAYS_GRACE_S", 0.0):
            out = Path(d)
            atlas, first = self._expiring(out)
            marker_fds.clear()
            with disk_full():
                atlas.save(out)  # save 1: the claimed trash dir is rolled back, `first` untouched
            self.assertTrue(marker_fds)  # the marker write really was attempted
            self.assertEqual(list(out.glob(".trash_*")), [])
            self.assertTrue((out / first).is_dir())
            self.assertFalse(os.path.lexists(out / first / snap_mod._TRASH_OWNER_MARKER))
            atlas.save(out)  # save 2: `first` is retried and removed cleanly
            self.assertFalse((out / first).exists())
            self.assertEqual(list(out.glob(".trash_*")), [])

    def test_failed_final_rmdir_restores_the_marker_and_is_finished_next_save(self) -> None:
        import atlas.snapshot as snap_mod

        real_rmdir = snap_mod.os.rmdir

        def locked_rmdir(path, *args, **kwargs):  # the emptied trash directory itself is busy
            if Path(path).name.startswith(".trash_arrays_"):
                raise PermissionError(13, "directory is busy", str(path))
            return real_rmdir(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as d, patch.object(snap_mod, "_ARRAYS_GRACE_S", 0.0):
            out = Path(d)
            atlas, first = self._expiring(out)
            with patch.object(snap_mod.os, "rmdir", side_effect=locked_rmdir):
                atlas.save(out)  # save 1: everything but the marker is purged, the final rmdir fails
            self.assertFalse((out / first).exists())
            recorded = self._manifest(out)["retained_trash"]
            (name,) = [n for n in recorded if n.startswith(f".trash_{first}_")]
            trash = out / name
            marker = trash / snap_mod._TRASH_OWNER_MARKER
            self.assertTrue(trash.is_dir())
            self.assertTrue(marker.is_file())
            self.assertEqual(marker.read_text(encoding="utf-8"), recorded[name])
            self.assertEqual(sorted(p.name for p in trash.iterdir()), [snap_mod._TRASH_OWNER_MARKER])
            atlas.save(out)  # save 2: ownership is still proven and removal finishes
            self.assertFalse(trash.exists())
            atlas.save(out)  # save 3: the finished name is no longer recorded
            self.assertNotIn(name, self._manifest(out).get("retained_trash", {}))

    def test_trash_name_occupied_after_lexists_is_never_replaced_or_marked(self) -> None:
        import atlas.snapshot as snap_mod

        real_mkdir = snap_mod.os.mkdir
        raced: list[Path] = []

        def racing_mkdir(path, *args, **kwargs):  # an empty unowned dir appears right before the claim
            p = Path(path)
            if p.name.startswith(".trash_arrays_") and not raced:
                real_mkdir(p)
                raced.append(p)
            return real_mkdir(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as d, patch.object(snap_mod, "_ARRAYS_GRACE_S", 0.0):
            out = Path(d)
            atlas, first = self._expiring(out)
            with patch.object(snap_mod.os, "mkdir", side_effect=racing_mkdir):
                atlas.save(out)  # save 1: the atomic claim raises FileExistsError
            (collided,) = raced
            self.assertTrue(collided.is_dir())
            self.assertEqual(list(collided.iterdir()), [])  # neither moved onto nor marked
            self.assertTrue((out / first).is_dir())
            self.assertFalse((out / first / snap_mod._TRASH_OWNER_MARKER).exists())
            atlas.save(out)  # save 2: the unowned name is neither carried nor deleted; `first` retried
            self.assertTrue(collided.is_dir())
            self.assertEqual(list(collided.iterdir()), [])
            self.assertNotIn(collided.name, self._manifest(out).get("retained_trash", {}))
            self.assertFalse((out / first).exists())

    def test_owner_marker_with_wrong_token_or_legacy_list_is_never_deleted(self) -> None:
        from atlas.snapshot import (
            _ARRAYS_OWNER_MARKER, _TRASH_OWNER_MARKER, _parse_retained_trash,
            _remove_owned_trash, _write_owner_marker,
        )

        with tempfile.TemporaryDirectory() as d:
            trash = Path(d) / ".trash_arrays_e1_v1_feedcafe_0badf00d"
            trash.mkdir()
            source_name = "arrays_e1_v1_feedcafe"
            keep = self._unowned(trash / source_name)
            self.assertTrue(_write_owner_marker(keep.parent, _ARRAYS_OWNER_MARKER, "f" * 32))
            (trash / _TRASH_OWNER_MARKER).write_text("f" * 32, encoding="utf-8")
            self.assertFalse(_remove_owned_trash(trash, "0" * 32))
            self.assertTrue(keep.exists())
            self.assertFalse(_remove_owned_trash(trash, "f" * 32))  # outer marker alone is insufficient
            self.assertTrue(keep.exists())
            self.assertTrue(_remove_owned_trash(
                trash, "f" * 32, source_name=source_name, expected_generation_token="f" * 32,
            ))
            self.assertFalse(trash.exists())
        name = ".trash_arrays_e1_v1_feedcafe_0badf00d"
        self.assertEqual(_parse_retained_trash(json.dumps({"retained_trash": [name]}).encode()), {})
        for bad in ({name: "F" * 32}, {name: "f" * 31}, {name: 7}, {"/" + name: "f" * 32},
                    {"../" + name: "f" * 32}, {name + "/x": "f" * 32}):
            with self.subTest(entry=bad):
                self.assertEqual(_parse_retained_trash(json.dumps({"retained_trash": bad}).encode()), {})
        self.assertEqual(_parse_retained_trash(json.dumps({"retained_trash": {name: "f" * 32}}).encode()),
                         {name: "f" * 32})

    def test_rooted_retention_spelling_never_confers_ownership(self) -> None:
        import atlas.snapshot as snap_mod
        from atlas.snapshot import _norm_arrays_name, _parse_published_arrays

        base = "arrays_e1_v1_feedcafe"
        rooted = (f"/{base}", f"\\{base}", f"C:/{base}", f"C:\\{base}", f"C:{base}", f"//srv/share/{base}",
                  f"\\\\srv\\share\\{base}", f"../{base}", f"x/../{base}")
        for spelling in rooted:
            with self.subTest(spelling=spelling):
                self.assertIsNone(_norm_arrays_name(spelling))
        for relative in (base, f"./{base}", f".\\{base}", f"././{base}"):
            self.assertEqual(_norm_arrays_name(relative), base)
        good = "arrays_e1_v3_0123abcd"
        meta = {"format": "latent-atlas-v3", "tokenizer_version": 2, "arrays_dir": good,
                "retained_arrays": {s: 0.0 for s in rooted}, "superseded_dir": rooted[0]}
        self.assertEqual(_parse_published_arrays(json.dumps(meta).encode()), (good, {}, None, True))

        with tempfile.TemporaryDirectory() as d, patch.object(snap_mod, "_ARRAYS_GRACE_S", 0.0):
            out = Path(d)
            atlas = _v3e_atlas(_v3e_sources())
            atlas.save(out)
            keep = self._unowned(out / base)
            m = self._manifest(out)
            m["retained_arrays"] = {**m.get("retained_arrays", {}), **{s: 0.0 for s in rooted}}
            (out / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
            fresh = _v3e_atlas(_v3e_sources())  # no lineage here: an explicit rebuild over the edited manifest
            fresh.save(out)
            fresh.save(out)
            self.assertTrue(keep.exists())
            self.assertEqual(sorted(p.name for p in out.iterdir() if p.name.startswith(".trash_")), [])



class _SpyEncoder(HashingEncoder):
    """HashingEncoder recording every dense input (routing text and every subspan derived from it)."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__(dim=dim)
        self.unit_inputs: list[str] = []

    def encode_units(self, texts: Any, *, max_subspans: int = 4) -> Any:
        from atlas.chunk import subspan_texts

        for t in texts:
            self.unit_inputs.append(t)
            self.unit_inputs.extend(subspan_texts(t, max_subspans=max_subspans))
        return super().encode_units(texts, max_subspans=max_subspans)


# 47 space-free chars, then a secret whose bytes straddle a min_bytes=50 / max_bytes=64 boundary.
_V4A_PAD = "alphabetagammadeltaepsilonzetaetathetaiotakappa"
_V4A_CARD_SRC = (_V4A_PAD + " card 4111 1111 1111 1111 done\nclosing orchard words here\n").encode()
_V4A_KEY_SRC = (_V4A_PAD + " api_key = hunter2secretpw done\nclosing orchard words here\n").encode()
_V4A_CHUNK = dict(min_bytes=50, max_bytes=64)
_V4A_LEAKS = ("4111", "1111", "hunter2secretpw", "sk_live_abcdefgh")


def _v4a_sources(card: bytes = _V4A_CARD_SRC) -> list[tuple[str, bytes]]:
    # pay/utf.md: multibyte + invalid UTF-8 ahead of a card exercises the char->byte width map end to end.
    utf = "héllo wörld € 日本 ".encode() + b"\xff\xfe\xc3 " + _V4A_CARD_SRC
    return [("pay/card.md", card), ("pay/key.md", _V4A_KEY_SRC), ("pay/utf.md", utf),
            ("keys/sk_live_abcdefgh.md", b"rotation notes for the payment ledger\n"),
            *_v3e_sources()]


class V4aTokenizerV3Tests(unittest.TestCase):
    """Commit 1c: tokenizer v3 (whole-source position-preserving redaction), explicit format dispatch."""

    def test_v2_secret_fixtures_stay_scrubbed_under_v3(self) -> None:
        from atlas.chunk import is_secret_like, scrub_secret_spans, tokenize_generic

        for text in _V3E_SECRET_FIXTURES:
            with self.subTest(text=text):
                _v3e_assert_clean(self, tokenize_generic(text, version=3), "v3 tokens")
                scrubbed = scrub_secret_spans(text, version=3)
                self.assertEqual(len(scrubbed), len(text))  # position-preserving
                self.assertFalse(any(f in scrubbed for f in _V3E_SECRET_FRAGMENTS), scrubbed)
        for term in ("sk_live_abcdefgh", "apikey123", "deadbeefcafebabe", "qzvwxkjhgfdsamnbtr", "4111111111111111"):
            self.assertTrue(is_secret_like(term, version=2) and is_secret_like(term, version=3), term)

    def test_calendar_year_maximal_runs(self) -> None:
        from atlas.chunk import redact_text_v3, scrub_secret_spans, tokenize_generic

        for run in ("2021 2022 2023 2024 2025", "2022 2023 2024 2025 2026", "1900\t2099  2000 2001"):
            with self.subTest(kept=run):
                text = f"fiscal {run} totals"
                self.assertEqual(redact_text_v3(text), text)
                self.assertEqual(tokenize_generic(text, version=3), ["fiscal", *run.split(), "totals"])
                # Idempotent: tokenizing the already-redacted text keeps the year column.
                self.assertEqual(tokenize_generic(redact_text_v3(text), version=3), tokenize_generic(text, version=3))
        self.assertEqual(tokenize_generic("fiscal 2021 2022 2023 2024 2025 totals", version=2), ["fiscal", "totals"])
        for run in ("2019 2020 2021 2022 4111 1111 1111 1111", "4111 1111 1111 1111", "3782 822463 10005",
                    "1899 2021 2022 2023", "2021 2022 2023 2024 2100", "12 4111 1111 1111 1111"):
            with self.subTest(scrubbed=run):
                text = f"card {run} end"
                out = scrub_secret_spans(text, version=3)
                self.assertEqual(out, "card " + " " * len(run) + " end")
                self.assertEqual(tokenize_generic(text, version=3), ["card", "end"])

    def test_v3_random_token_rule_rates_and_identifier_preservation(self) -> None:
        import random
        import string
        from atlas.chunk import is_secret_like, tokenize_generic

        rng = random.Random(20261208)
        for name, alpha in (("lower", string.ascii_lowercase + string.digits),
                            ("mixed", string.ascii_letters + string.digits)):
            for n in (12, 14, 16, 20):
                toks = ["".join(rng.choice(alpha) for _ in range(n)) for _ in range(2000)]
                v2 = sum(is_secret_like(t, version=2) for t in toks) / len(toks)
                v3 = sum(is_secret_like(t, version=3) for t in toks) / len(toks)
                with self.subTest(alphabet=name, length=n, v2=v2, v3=v3):
                    self.assertGreaterEqual(v3, 0.85)  # measured 0.87..0.96 on this seed
                    self.assertGreaterEqual(v3 - v2, 0.10)  # v2: 0.49..0.78
        keep = ("ConfigurationManager", "implementation_details", "reconciliation_schedule", "snake_case_identifier",
                "getUserByIdAndName", "XMLHttpRequestHandler", "parseHTMLToJSONString", "sha256digest",
                "float32tensor", "base64encoder", "iso8601timestamp", "internationalization", "uncharacteristically",
                "2021", "1999")
        for term in keep:
            with self.subTest(keep=term):
                self.assertFalse(is_secret_like(term, version=3))
                self.assertEqual(tokenize_generic(f"see {term} today", version=3), ["see", term.lower(), "today"])

    def test_redact_source_bytes_v3_byte_map_property(self) -> None:
        import random
        from atlas.chunk import redact_source_bytes_v3

        rng = random.Random(7)
        pieces = [b"card 4111 1111 1111 1111 ", b"api_key = hunter2secretpw ", "héllo wörld € ".encode(),
                  b"\xff\xfe\xc3 ", b"\n", b"token sk_live_abcdefgh ", b"years 2021 2022 2023 2024 ",
                  "日本語 テキスト ".encode(), b"plain orchard words ", b"\t", b"\xe2\x82",
                  b"-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC\n-----END PRIVATE KEY-----\n",
                  b'"api_key":\n  "hunter2secretpw" ', b"wrap 4111 1111\n1111 1111 ", b"mix 4111-1111 1111-1111 "]
        for trial in range(60):
            raw = b"".join(rng.choice(pieces) for _ in range(rng.randint(1, 30)))
            red, intervals = redact_source_bytes_v3(raw)
            with self.subTest(trial=trial):
                self.assertEqual(len(red), len(raw))
                self.assertEqual([i for i, b in enumerate(raw) if b == 10], [i for i, b in enumerate(red) if b == 10])
                inside = np.zeros(len(raw), dtype=bool)
                prev_end = -1
                for a, b in intervals:
                    self.assertTrue(prev_end < a < b <= len(raw))  # sorted, disjoint, coalesced
                    prev_end = b
                    inside[a:b] = True
                for i in range(len(raw)):
                    self.assertEqual(red[i], 32 if inside[i] else raw[i])
                for leak in (b"4111", b"hunter2secretpw", b"abcdefgh", b"MIIEvQIB", b"PRIVATE KEY"):
                    self.assertNotIn(leak, red)
                if b"years" in raw:
                    self.assertIn(b"2021 2022 2023 2024", red)

    def test_cross_chunk_secrets_never_reach_lexical_or_dense_inputs(self) -> None:
        from atlas.chunk import tokenize_generic

        # Precondition: each secret really straddles a unit boundary, and chunk-local v3 would leak it.
        for raw, needle in ((_V4A_CARD_SRC, b"4111 1111 1111 1111"), (_V4A_KEY_SRC, b"api_key = hunter2secretpw")):
            lo = raw.index(needle)
            units = chunk_bytes("s.md", raw, **_V4A_CHUNK)
            self.assertTrue(any(lo < u.byte_end < lo + len(needle) for u in units), [u.text for u in units])
            local = [t for u in units for t in tokenize_generic(u.text, version=3)]
            self.assertTrue({"1111", "hunter2secretpw"} & set(local), local)
        for tv in (2, 3):
            enc = _SpyEncoder()
            snap = AtlasSnapshot.build_from_sources(_v4a_sources(), enc, tokenizer_version=tv, **_V4A_CHUNK)
            dense_leaks = [s for s in _V4A_LEAKS if any(s in t for t in enc.unit_inputs)]
            lex_leaks = [s for s in _V4A_LEAKS if any(s in term for term in snap._vocab)]
            if tv == 2:
                self.assertTrue(dense_leaks)  # negative control: v2 encodes raw chunk text
                continue
            self.assertEqual((dense_leaks, lex_leaks), ([], []))
            self._assert_raw_pointers(snap, dict(_v4a_sources()))
            # maintain(): the edited source is re-redacted whole (a new straddling card).
            edited = (_V4A_PAD + " card 5500 0000 0000 0004 paid\nclosing orchard words here\n").encode()
            enc.unit_inputs.clear()
            snap.maintain(add_or_edit_sources=[("pay/card.md", edited)], encoder=enc, **_V4A_CHUNK)
            self.assertTrue(enc.unit_inputs)
            self.assertFalse(any(s in t for t in enc.unit_inputs for s in ("5500", "0000", "0004")), enc.unit_inputs)
            self.assertFalse(any(s in term for term in snap._vocab for s in ("5500", "0004")))
            self._assert_raw_pointers(snap, {**dict(_v4a_sources()), "pay/card.md": edited})

    def _assert_raw_pointers(self, snap: AtlasSnapshot, raw: dict[str, bytes]) -> None:
        for uid in sorted(snap.active_ids):
            p = snap.pointers[uid]
            span = raw[p.source_id][p.byte_start:p.byte_end]
            self.assertEqual(p.sha256, hashlib.sha256(span).hexdigest())
            self.assertEqual(p.line_start, raw[p.source_id][:p.byte_start].count(b"\n") + 1)

    def test_format_dispatch_round_trips_every_lineage(self) -> None:
        from atlas.chunk import SUPPORTED_TOKENIZER_VERSIONS, TOKENIZER_VERSION_CURRENT
        from atlas.snapshot import FORMAT_V2, FORMAT_V3

        self.assertEqual((SUPPORTED_TOKENIZER_VERSIONS, TOKENIZER_VERSION_CURRENT), ((1, 2, 3), 3))
        self.assertEqual(AtlasSnapshot(dim=8).tokenizer_version, 3)  # fresh-build default only
        for tv, want in ((1, (FORMAT_V2, None)), (2, (FORMAT_V3, 2)), (3, (FORMAT_V3, 3))):
            with self.subTest(tokenizer_version=tv), tempfile.TemporaryDirectory() as d:
                writer = _v3e_atlas(_v4a_sources(), tokenizer_version=tv)
                writer.save(Path(d) / "idx")
                meta = json.loads((Path(d) / "idx" / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual((meta["format"], meta.get("tokenizer_version")), want)
                reader = Atlas.load(Path(d) / "idx", HashingEncoder(dim=64), mmap=True)
                self.assertEqual(reader.head().payload.tokenizer_version, tv)
                writer.maintain(add_or_edit_sources=[("late/new.md", b"late orchard ledger addition 2024 2025\n")])
                writer.save(Path(d) / "idx")
                meta2 = json.loads((Path(d) / "idx" / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual((meta2["format"], meta2.get("tokenizer_version")), want)  # never downgraded
                self.assertTrue(reader.refresh(Path(d) / "idx"))
                self.assertEqual(reader.head().payload.tokenizer_version, tv)
                self.assertIn("late/new.md", reader.snapshot.active_source_ids())
                again = Atlas.load(Path(d) / "idx", HashingEncoder(dim=64))
                again.maintain(add_or_edit_sources=[("late/two.md", b"second late orchard note\n")])
                again.save(Path(d) / "idx")
                self.assertEqual(Atlas.load(Path(d) / "idx", HashingEncoder(dim=64)).head().payload.tokenizer_version, tv)

    def test_malformed_v3_manifests_fail_closed(self) -> None:
        from atlas.snapshot import FORMAT_V1, FORMAT_V2, FORMAT_V3, validate_manifest_format_and_tokenizer as val

        self.assertEqual(val({"format": FORMAT_V3, "tokenizer_version": 3}), (FORMAT_V3, 3))
        self.assertEqual(val({"format": FORMAT_V3, "tokenizer_version": 2}), (FORMAT_V3, 2))
        for bad in ({"format": FORMAT_V3, "tokenizer_version": 4}, {"format": FORMAT_V3, "tokenizer_version": 1},
                    {"format": FORMAT_V3, "tokenizer_version": 3.0}, {"format": FORMAT_V3, "tokenizer_version": "3"},
                    {"format": FORMAT_V3, "tokenizer_version": True}, {"format": FORMAT_V2, "tokenizer_version": 3},
                    {"format": FORMAT_V1, "tokenizer_version": 3}, {"tokenizer_version": 3}, {"format": FORMAT_V3}):
            with self.subTest(meta=bad), self.assertRaises(ValueError):
                val(bad)
        with tempfile.TemporaryDirectory() as d:
            _v3e_atlas(_v4a_sources(), tokenizer_version=3).save(Path(d) / "idx")
            path = Path(d) / "idx" / "manifest.json"
            good = json.loads(path.read_text(encoding="utf-8"))
            for change in ({"tokenizer_version": 4}, {"tokenizer_version": "3"}, {"format": FORMAT_V2}):
                with self.subTest(change=change):
                    path.write_text(json.dumps({**good, **change}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "tokenizer_version|format"):
                        AtlasSnapshot.load(Path(d) / "idx")

    def test_precomputed_v3_fails_closed_and_v2_default_is_kept(self) -> None:
        units = chunk_bytes("a.md", b"orchard ledger vault routing\n") + chunk_bytes("b.md", b"walrus harbor ferry\n")
        routing, mvs = HashingEncoder(dim=16).encode_units([u.text for u in units])
        self.assertEqual(AtlasSnapshot.build_from_precomputed(units, routing, mvs).tokenizer_version, 2)
        with self.assertRaisesRegex(ValueError, "redacted_text_provenance"):
            AtlasSnapshot.build_from_precomputed(units, routing, mvs, tokenizer_version=3)
        attested = AtlasSnapshot.build_from_precomputed(
            units, routing, mvs, tokenizer_version=3, redacted_text_provenance=True,
        )
        self.assertEqual(attested.tokenizer_version, 3)
        with self.assertRaises(TypeError):
            AtlasSnapshot.build_from_sources([("a.md", b"x y z\n")], HashingEncoder(dim=16), redacted_text_provenance=True)

    def test_orient_prose_clue_terms_drop_secret_like_terms_on_v1_pins(self) -> None:
        secret = "sk_live_quokkakey"
        sources = [(f"pay/p{i}.md", f"walrus ledger reconciliation {secret} batch{i} note{i}\n".encode())
                   for i in range(3)] + _v3e_sources()
        atlas = _v3e_atlas(sources, tokenizer_version=1)
        state = atlas.head().payload
        self.assertTrue(any(secret in state.sparse_signatures[u] for u in state.active_ids))  # non-vacuous
        res = atlas.orient("walrus ledger reconciliation", k=4)
        self.assertIn("pay/p", res.orientation_text)
        self.assertNotIn(secret, res.orientation_text)

    def test_independent_witnesses_joint_pairs_and_missing_digest_fallback(self) -> None:
        import atlas.engine as engine_mod

        def witnessed(atlas: Atlas, term: str) -> bool:
            state = atlas.head().payload
            bm25 = atlas._bm25_for(state)
            tid = bm25.lookup[term]
            post = bm25.post_pos[int(bm25.off[tid]):int(bm25.off[tid + 1])]
            return engine_mod._independent_witnesses(state, bm25, post) is not None

        c1 = b"quokkabeacon " + b"alpha ledger entry line " * 3 + b"\n"
        c2 = b"quokkabeacon " + b"omega harbor ferry route " * 3 + b"\n"
        chunk = dict(min_bytes=40, max_bytes=90)
        # File B copied only chunk c1 of file A: (A, c2) + (B, c1) differ on BOTH axes -> independent.
        copy = Atlas(AtlasSnapshot.build_from_sources(
            [("a/full.md", c1 + c2), ("b/copy.md", c1), *_v3e_sources()], HashingEncoder(dim=64), **chunk,
        ), HashingEncoder(dim=64))
        self.assertTrue(witnessed(copy, "quokkabeacon"))
        # Whole-file mirrors: census digest proves one content identity -> not independent.
        mirror = Atlas(AtlasSnapshot.build_from_sources(
            [("a/full.md", c1 + c2), ("b/mirror.md", c1 + c2), *_v3e_sources()], HashingEncoder(dim=64), **chunk,
        ), HashingEncoder(dim=64))
        self.assertFalse(witnessed(mirror, "quokkabeacon"))
        # Unknown digest (precomputed build): identity falls back to the source path, so the same
        # mirror pair counts as two identities over two span groups.
        units = chunk_bytes("a/full.md", c1 + c2, **chunk) + chunk_bytes("b/mirror.md", c1 + c2, **chunk)
        units += [u for sid, data in _v3e_sources() for u in chunk_bytes(sid, data)]
        enc = HashingEncoder(dim=64)
        routing, mvs = enc.encode_units([u.text for u in units])
        pre = Atlas(AtlasSnapshot.build_from_precomputed(units, routing, mvs, encoder_id=enc.model_id), enc)
        self.assertEqual(pre.head().payload.source_obs["a/full.md"].get("content_sha256", ""), "")
        self.assertTrue(witnessed(pre, "quokkabeacon"))
        # One span group only (every posting is the same exact chunk) -> never independent.
        same = Atlas(AtlasSnapshot.build_from_sources(
            [("a/x.md", c1), ("b/y.md", c1), *_v3e_sources()], HashingEncoder(dim=64), **chunk,
        ), HashingEncoder(dim=64))
        self.assertFalse(witnessed(same, "quokkabeacon"))


def _v4a_pem(kind: str, seed: int, n_bytes: int = 600, headers: bool = False) -> tuple[bytes, list[bytes]]:
    """A realistic PEM private-key block (64-char base64 lines) and its payload lines."""
    import base64
    import random

    b64 = base64.b64encode(random.Random(seed).randbytes(n_bytes))
    lines = [b64[i:i + 64] for i in range(0, len(b64), 64)]
    head = [b"Proc-Type: 4,ENCRYPTED", b"DEK-Info: AES-128-CBC,3F17F5316E2BAC89", b""] if headers else []
    block = b"\n".join([b"-----BEGIN " + kind + b"PRIVATE KEY-----", *head, *lines, b"-----END " + kind + b"PRIVATE KEY-----"])
    return block, lines


def _v4a_payload_hits(texts: Any, lines: list[bytes]) -> list[str]:
    """Every 8-char window of every payload line found in `texts` (any case), plus PEM headers."""
    hay = [str(t).lower() for t in texts]
    needles = {ln[i:i + 8].decode().lower() for ln in lines for i in range(max(len(ln) - 7, 1))}
    needles |= {"private key", "proc-type", "dek-info", "3f17f5316e2bac89"}
    return sorted(n for n in needles if any(n in h for h in hay))


class V4aCommit1cRound1Tests(unittest.TestCase):
    """Commit 1c Round 1 P1 fixes: PEM blocks, wrapped credentials/cards, v3 path custody, v3 prose
    egress on every lineage, vectorized witness predicate."""

    PROSE = b"deployment rotation notes walrusbeacon\n"

    def _pem_sources(self) -> tuple[list[tuple[str, bytes]], list[bytes], set[str]]:
        pkcs8, l1 = _v4a_pem(b"", 11)
        rsa, l2 = _v4a_pem(b"RSA ", 12, n_bytes=900, headers=True)
        trunc, l3 = _v4a_pem(b"EC ", 13, n_bytes=120)
        trunc = trunc[:trunc.index(b"-----END")].rstrip()  # unclosed: BEGIN + payload only
        small, l4 = _v4a_pem(b"", 14, n_bytes=48)  # fits in one default-size unit
        prose_words = {"deployment", "rotation", "notes", "walrusbeacon", "trailing", "orchard", "words"}
        pem = [("ops/pkcs8.md", self.PROSE + pkcs8 + b"\ntrailing orchard words\n"),
               ("ops/rsa.md", self.PROSE + rsa + b"\ntrailing orchard words\n"),
               ("ops/trunc.md", self.PROSE + trunc + b"\n"),
               ("ops/small.md", self.PROSE + small + b"\n")]
        return pem, l1 + l2 + l3 + l4, prose_words

    def test_pem_private_keys_never_reach_encoder_or_vocab_build_and_maintain(self) -> None:
        from atlas.chunk import redact_source_bytes_v3

        pem, lines, prose_words = self._pem_sources()
        base_vocab = set(AtlasSnapshot.build_from_sources(_v3e_sources(), HashingEncoder(dim=64), tokenizer_version=3)._vocab)
        for name, data in pem:  # every block byte (header, payload, footer) is blanked, `\n` kept
            red, _ = redact_source_bytes_v3(data)
            a = data.index(b"-----BEGIN")
            b = data.index(b"PRIVATE KEY-----", data.rfind(b"-----END")) + 16 if b"-----END" in data else len(data.rstrip())
            self.assertEqual(set(red[a:b]) - {32, 10}, set(), name)
            self.assertEqual(red.count(b"\n"), data.count(b"\n"))
        for chunk in (_V4A_CHUNK, {}):
            # Precondition for the small-unit config: payload lines straddle unit boundaries.
            if chunk:
                units = chunk_bytes("ops/rsa.md", pem[1][1], **chunk)
                ln = pem[1][1].index(lines[20])
                self.assertTrue(any(ln < u.byte_end < ln + 64 for u in units))
            for tv in (2, 3):
                with self.subTest(chunk=bool(chunk), tokenizer_version=tv, op="build"):
                    enc = _SpyEncoder()
                    snap = AtlasSnapshot.build_from_sources([*pem, *_v3e_sources()], enc, tokenizer_version=tv, **chunk)
                    hits = _v4a_payload_hits(enc.unit_inputs, lines)
                    if tv == 2:
                        self.assertTrue(hits)  # negative control: v2 encodes raw key bytes
                        continue
                    self.assertEqual(hits, [])
                    self.assertEqual(_v4a_payload_hits(snap._vocab, lines), [])
                    self.assertEqual(set(snap._vocab) - base_vocab - prose_words, set())
                if tv == 3:
                    with self.subTest(chunk=bool(chunk), op="maintain"):
                        enc = _SpyEncoder()
                        snap = AtlasSnapshot.build_from_sources(_v3e_sources(), enc, tokenizer_version=3, **chunk)
                        enc.unit_inputs.clear()
                        snap.maintain(add_or_edit_sources=pem, encoder=enc, **chunk)
                        self.assertTrue(enc.unit_inputs)
                        self.assertEqual(_v4a_payload_hits(enc.unit_inputs, lines), [])
                        self.assertEqual(set(snap._vocab) - base_vocab - prose_words, set())

    def test_wrapped_credentials_and_mixed_or_wrapped_cards_build_and_maintain(self) -> None:
        from atlas.chunk import redact_text_v3, tokenize_generic

        leaks = {"json": ('{\n  "api_key":\n    "hunter2secretpw",\n  "region": "east"\n}\n', ("hunter2secretpw",)),
                 "yaml": ("service:\n  secret:\n    hunter2secretpw\n  owner: ops\n", ("hunter2secretpw",)),
                 "aligned": ("api_key:      hunter2secretpw\n", ("hunter2secretpw",)),
                 "blank": ('{\n  "api_key":\n\n    "hunter2secretpw"\n}\n', ("hunter2secretpw",)),
                 "wrap": ("card on file 4111 1111\n1111 1111 thanks\n", ("4111", "1111")),
                 "mix": ("card on file 4111-1111 1111-1111 thanks\n", ("4111", "1111"))}
        for name, (text, pieces) in leaks.items():
            with self.subTest(text=name):
                out = redact_text_v3(text)
                self.assertEqual((len(out), out.count("\n")), (len(text), text.count("\n")))
                self.assertFalse(any(p in out for p in pieces), out)
                self.assertFalse(any(p in t for t in tokenize_generic(text, version=3) for p in pieces))
        for kept in ("fiscal 2021 2022 2023 2024 totals", "fiscal\n2021\n2022\n2023\n2024\n", "fy 2021 2022\n2023 2024 end",
                     "rows 12 345\n6789 10\n11 12\n", "dims 1024 2048\n4096 8192\n", "date 2024-01-15 2024-02-15 ok",
                     "secret:\n  name: vault\n", "secret:\n\n  name: vault\n", "secretary: Jane\n", "phone 555-123-4567\n"):
            with self.subTest(kept=kept):
                self.assertEqual(redact_text_v3(kept), kept)
        srcs = [(f"pay/{n}.md", (_V4A_PAD + " " + t).encode()) for n, (t, _p) in leaks.items()]
        bad = ("hunter2secretpw", "4111", "1111")
        for op in ("build", "maintain"):
            with self.subTest(op=op):
                enc = _SpyEncoder()
                if op == "build":
                    snap = AtlasSnapshot.build_from_sources([*srcs, *_v3e_sources()], enc, tokenizer_version=3, **_V4A_CHUNK)
                else:
                    snap = AtlasSnapshot.build_from_sources(_v3e_sources(), enc, tokenizer_version=3, **_V4A_CHUNK)
                    enc.unit_inputs.clear()
                    snap.maintain(add_or_edit_sources=srcs, encoder=enc, **_V4A_CHUNK)
                self.assertTrue(enc.unit_inputs)
                self.assertEqual([s for s in bad if any(s in t for t in enc.unit_inputs)], [])
                self.assertEqual([s for s in bad if any(s in t for t in snap._vocab)], [])
                self._raw_pointers_exact(snap, dict(srcs))

    def _raw_pointers_exact(self, snap: AtlasSnapshot, raw: dict[str, bytes]) -> None:
        for uid in sorted(snap.active_ids):
            p = snap.pointers[uid]
            if p.source_id in raw:
                span = raw[p.source_id][p.byte_start:p.byte_end]
                self.assertEqual(p.sha256, hashlib.sha256(span).hexdigest())
                self.assertEqual(p.line_start, raw[p.source_id][:p.byte_start].count(b"\n") + 1)

    def test_v3_path_predicate_withholds_ingest_redacted_paths_only_on_v3(self) -> None:
        from atlas.engine import _secret_like_path

        self.assertFalse(_secret_like_path("keys/ab3d4ef6ghij.md"))  # v2 default: unchanged
        self.assertFalse(_secret_like_path("keys/ab3d4ef6ghij.md", version=2))
        self.assertTrue(_secret_like_path("keys/ab3d4ef6ghij.md", version=3))
        for path in ("atlas/tests/test_v3b_provenance.py", "sec_10k_2024.md", "foo/bar_2025.json",
                     "src/auth/api_key_loader.py", "sk_learn/metrics.py", "data/2024-01-15/report.md"):
            with self.subTest(path=path):
                self.assertFalse(_secret_like_path(path, version=3))

    def test_orient_prose_never_echoes_v3_secret_terms_on_v1_and_v2_pins(self) -> None:
        """v1/v2 pins are fail-closed: no vocabulary term (secret-shaped or benign) reaches prose,
        `pointer_terms` or `latent_clue`; the same benign slot still echoes on a v3 pin."""
        from atlas.engine import _independent_witnesses

        two_hop = (dict(sig_2hop=True), dict(sig_2hop=True, evidence_set=True, hybrid_bm25=True))
        for term, secret in (("ab3d4ef6ghij", True), ("quokkamarble", False)):
            sources = [(f"pay/p{i}.md", f"walrus ledger reconciliation {term} batch{i} note{i}\n".encode())
                       for i in range(2)] + _v3e_sources()
            for tv in (1, 2, 3):
                if secret and tv == 3:
                    continue  # v3 ingest redacts the secret-shaped term itself
                with self.subTest(term=term, tokenizer_version=tv):
                    atlas = _v3e_atlas(sources, tokenizer_version=tv)
                    state = atlas.head().payload
                    bm25 = atlas._bm25_for(state)
                    tid = bm25.lookup[term]  # the pin's own tokenization keeps the term
                    post = bm25.post_pos[int(bm25.off[tid]):int(bm25.off[tid + 1])]
                    self.assertIsNotNone(_independent_witnesses(state, bm25, post))  # witnessed: not vacuous
                    text = atlas.orient("walrus ledger reconciliation", k=4).orientation_text
                    self.assertIn("pay/p", text)
                    if tv < 3:
                        self.assertNotIn(term, text)
                    else:
                        self.assertIn(term, text)  # control: the same slot echoes a benign term on v3
                    # Hop-2 clue echo (prose + latent_clue + pointer_terms), default and evidence-set paths.
                    for kw in two_hop:
                        res = atlas.orient("walrus ledger reconciliation", k=4, **kw)
                        dumped = json.dumps(res.to_dict()) + res.orientation_text + str(res.funnel.latent_clue)
                        if tv < 3:
                            self.assertNotIn(term, dumped, kw)
                    if tv == 3:  # control (v1/v2 pins never egress a hop-2 clue)
                        self.assertIn(term, atlas.orient("walrus ledger reconciliation", k=4, sig_2hop=True).funnel.latent_clue)
    def test_joint_pair_predicate_matches_brute_force(self) -> None:
        import random
        from atlas.engine import _joint_pair_exists

        rng = random.Random(5)
        for trial in range(3000):
            n = rng.randint(0, 9)
            c = np.array([rng.randint(0, 2) for _ in range(n)], dtype=np.int64)
            g = np.array([rng.randint(0, 2) for _ in range(n)], dtype=np.int64)
            brute = any(c[i] != c[j] and g[i] != g[j] for i in range(n) for j in range(i + 1, n))
            self.assertEqual(_joint_pair_exists(c, g), brute, (c.tolist(), g.tolist()))


def _v4a_build_and_maintain(srcs: list[tuple[str, bytes]], base: list[tuple[str, bytes]], chunk: dict):
    """Yield `(op, encoder, snapshot)` after ingesting `srcs` by build and by maintain (v3)."""
    for op in ("build", "maintain"):
        enc = _SpyEncoder()
        if op == "build":
            snap = AtlasSnapshot.build_from_sources([*srcs, *base], enc, tokenizer_version=3, **chunk)
        else:
            snap = AtlasSnapshot.build_from_sources(base, enc, tokenizer_version=3, **chunk)
            enc.unit_inputs.clear()
            snap.maintain(add_or_edit_sources=srcs, encoder=enc, **chunk)
        yield op, enc, snap


class V4aCommit1cRound2Tests(unittest.TestCase):
    """Commit 1c Round 2 P1 fixes: whitespace inside unclosed PEM payload lines, whole quoted
    (multi-word / wrapped) credentials without erasing quoted nested keys, Luhn-gated TSV rows."""

    def test_unclosed_encrypted_pkcs8_with_internal_whitespace_never_reaches_encoder_or_vocab(self) -> None:
        import base64
        import random

        b64 = base64.b64encode(random.Random(21).randbytes(600))
        pieces = [b64[i:i + 16] for i in range(0, len(b64), 16)]  # whitespace-free payload pieces
        seps = (b" ", b"\t", b"  ", b" \t ")
        lines = [b"".join(p + (seps[(i + k) % 4] if k < 3 else b"") for k, p in enumerate(pieces[i:i + 4]))
                 for i in range(0, len(pieces), 4)]
        head = b"-----BEGIN ENCRYPTED PRIVATE KEY-----"
        prose = b"deployment rotation notes walrusbeacon\n"
        pem = [("ops/lf.md", prose + head + b"\n" + b"\n".join(lines) + b"\n"),
               ("ops/crlf.md", prose + head + b"\r\n" + b"\r\n".join(lines) + b"\r\n"),
               ("ops/json.md", prose + b'{"key": "' + head + b"\\n" + b"\\n".join(lines) + b'\\n", "region": "east"}\n'),
               ("ops/jcrlf.md", prose + b'{"key": "' + head + b"\\r\\n" + b"\\r\\n".join(lines) + b'"}\n')]
        allowed = {"deployment", "rotation", "notes", "walrusbeacon", "key", "region", "east"}
        base = _v3e_sources()
        base_vocab = set(AtlasSnapshot.build_from_sources(base, HashingEncoder(dim=64), tokenizer_version=3)._vocab)
        self.assertTrue(_v4a_payload_hits([pem[0][1].decode()], pieces))  # the needles do see raw payload
        for chunk in (_V4A_CHUNK, {}):
            enc = _SpyEncoder()
            AtlasSnapshot.build_from_sources([*pem, *base], enc, tokenizer_version=2, **chunk)
            self.assertTrue(_v4a_payload_hits(enc.unit_inputs, pieces))  # negative control: v2 encodes the key
            for op, enc, snap in _v4a_build_and_maintain(pem, base, chunk):
                with self.subTest(chunk=bool(chunk), op=op):
                    self.assertTrue(enc.unit_inputs)
                    self.assertEqual(_v4a_payload_hits(enc.unit_inputs, pieces), [])
                    self.assertEqual(_v4a_payload_hits(snap._vocab, pieces), [])
                    self.assertEqual(set(snap._vocab) - base_vocab - allowed, set())

    def test_wrapped_quoted_multiword_credentials_scrubbed_and_quoted_nested_keys_kept(self) -> None:
        from atlas.chunk import redact_text_v3, tokenize_generic

        words = ("blue", "orchard", "meadow")
        leaks = {"json": '{\n  "password":\n    "blue orchard meadow",\n  "region": "east"\n}\n',
                 "wrapped": '"password":\n  "blue orchard meadow"\nowner: ops\n',
                 "multiline": 'password: "blue orchard\nmeadow"\nowner: ops\n',
                 "single": "password: 'blue orchard meadow' owner ops\n"}
        for name, text in leaks.items():
            with self.subTest(leak=name):
                out = redact_text_v3(text)
                self.assertEqual((len(out), out.count("\n")), (len(text), text.count("\n")))
                self.assertFalse([w for w in words if w in out], out)
                self.assertFalse([w for w in words if any(w in t for t in tokenize_generic(text, version=3))])
        kept = {"quoted": 'secret:\n  "name": "vaultname"\n', "json": '{"secret": {\n  "name": "vaultname"}}\n',
                "unquoted": "secret:\n  name: vaultname\n"}
        for name, text in kept.items():
            with self.subTest(kept=name):
                self.assertTrue({"name", "vaultname"} <= set(tokenize_generic(text, version=3)))
        self.assertEqual(redact_text_v3(kept["quoted"]), kept["quoted"])
        srcs = [(f"cfg/leak_{n}.md", (_V4A_PAD + " " + t).encode()) for n, t in leaks.items()]
        srcs += [(f"cfg/kept_{n}.md", t.encode()) for n, t in kept.items()]
        base = [s for s in _v3e_sources() if not any(w.encode() in s[1] for w in words)]
        for op, enc, snap in _v4a_build_and_maintain(srcs, base, _V4A_CHUNK):
            with self.subTest(op=op):
                self.assertTrue(enc.unit_inputs)
                self.assertEqual([w for w in words if any(w in t for t in enc.unit_inputs)], [])
                self.assertEqual([w for w in words if any(w in t for t in snap._vocab)], [])
                self.assertTrue({"name", "vaultname"} <= set(snap._vocab))
                hits = {p.source_id for p in Atlas(snap, enc).orient("vaultname", k=8, empty_seed_floor=0.0).pointers}
                self.assertTrue(hits & {f"cfg/kept_{n}.md" for n in kept}, hits)

    def test_tsv_numeric_rows_kept_but_luhn_tsv_cards_and_spaced_cards_scrubbed(self) -> None:
        from atlas.chunk import _luhn_ok, redact_text_v3, tokenize_generic

        self.assertFalse(_luhn_ok("1000200030004001"))
        self.assertFalse(_luhn_ok("4111111111111112"))
        self.assertTrue(_luhn_ok("4111111111111111") and _luhn_ok("378282246310005"))
        kept = "metrics 1000\t2000\t3000\t4001 end"
        self.assertEqual(redact_text_v3(kept), kept)
        self.assertEqual(tokenize_generic(kept, version=3), ["metrics", "1000", "2000", "3000", "4001", "end"])
        self.assertEqual(redact_text_v3(kept + "\nnext row label\n"), kept + "\nnext row label\n")
        scrubbed = ("4111\t1111\t1111\t1111", "3782\t822463\t10005", "2019\t2020\t4111\t1111\t1111\t1111",
                    "4111 1111 1111 1111", "4111 1111 1111 1112", "2019 2020 2021 2022 4111 1111 1111 1111")
        for run in scrubbed:
            with self.subTest(scrubbed=run):
                text = f"card {run} end"
                self.assertEqual(redact_text_v3(text), "card " + " " * len(run) + " end")
                self.assertEqual(tokenize_generic(text, version=3), ["card", "end"])
        doc = "walrus ledger bridge\n" + kept + "\n" + "\n".join(f"card {r} end" for r in scrubbed) + "\n"
        frags = ("4111", "1111", "1112", "3782", "822463", "10005")
        for op, enc, snap in _v4a_build_and_maintain([("pay/tsv.md", doc.encode())], _v3e_sources(), _V4A_CHUNK):
            with self.subTest(op=op):
                self.assertTrue(enc.unit_inputs)
                self.assertEqual([f for f in frags if any(f in t for t in enc.unit_inputs)], [])
                self.assertEqual([f for f in frags if any(f in t for t in snap._vocab)], [])
                self.assertTrue({"metrics", "1000", "2000", "3000", "4001"} <= set(snap._vocab))


class V4aCommit1cRound3Tests(unittest.TestCase):
    """Commit 1c Round 3 P1 fixes: unterminated and over-512-char quoted credentials, linear-time
    unclosed PEM payload scan."""

    WORDS = ("blue", "orchard", "meadow")

    def test_unterminated_and_long_quoted_credentials_never_reach_encoder_or_vocab(self) -> None:
        from atlas.chunk import redact_text_v3, tokenize_generic

        leaks = {"unterminated": 'password: "blue orchard meadow\nowner: ops\n',
                 "unterminated_single": "password: 'blue orchard meadow\nowner: ops\n",
                 "trailing_backslash": 'password: "blue orchard meadow\\\nowner: ops\n',
                 "long": 'password: "' + "blue " * 104 + 'orchard meadow"\nowner: ops\n',
                 "long_wrapped": '"password":\n  "' + "blue " * 104 + 'orchard meadow"\nowner: ops\n',
                 "long_unquoted": "password: " + "blue" * 200 + "orchardmeadow\nowner: ops\n"}
        for name, text in leaks.items():
            with self.subTest(leak=name):
                out = redact_text_v3(text)
                self.assertEqual((len(out), out.count("\n")), (len(text), text.count("\n")))
                self.assertFalse([w for w in self.WORDS if w in out], out[-80:])
                self.assertTrue(out.endswith("owner: ops\n"), out[-40:])  # next line kept
                self.assertFalse([w for w in self.WORDS if any(w in t for t in tokenize_generic(text, version=3))])
        srcs = [(f"cfg/r3_{n}.md", (_V4A_PAD + " " + t).encode()) for n, t in leaks.items()]
        base = [s for s in _v3e_sources() if not any(w.encode() in s[1] for w in self.WORDS)]
        for op, enc, snap in _v4a_build_and_maintain(srcs, base, _V4A_CHUNK):
            with self.subTest(op=op):
                self.assertTrue(enc.unit_inputs)
                self.assertEqual([w for w in self.WORDS if any(w in t for t in enc.unit_inputs)], [])
                self.assertEqual([w for w in self.WORDS if any(w in t for t in snap._vocab)], [])
                self.assertIn("owner", snap._vocab)

    def test_unclosed_pem_with_adversarial_space_padding_scans_in_linear_time(self) -> None:
        import time
        from atlas.chunk import redact_text_v3

        _block, lines = _v4a_pem(b"", 31, n_bytes=120)
        payload = lines[0].decode()
        for pad in (" ", "\t"):
            for brk in ("\n", "\\n"):
                text = "-----BEGIN PRIVATE KEY-----" + brk + payload + brk + pad * 8000 + "!malformed line\nprose tail\n"
                with self.subTest(pad=repr(pad), brk=brk):
                    t0 = time.perf_counter()
                    out = redact_text_v3(text)
                    self.assertLess(time.perf_counter() - t0, 0.2)
                    self.assertEqual(len(out), len(text))
                    self.assertEqual(_v4a_payload_hits([out], [lines[0]]), [])
                    self.assertTrue(out.endswith("!malformed line\nprose tail\n"))


class V4aCommit1cRound4Tests(unittest.TestCase):
    """Commit 1c Round 4 P1 fixes: JSON-escaped `\\t` / `\\/` inside unclosed PEM payloads, and
    unquoted multi-word / YAML-wrapped / YAML-folded credentials."""

    WORDS = ("blue", "figbeacon", "limebeacon")
    KEPT = {"owner": "password: x\nowner: ops\n", "nested": "secret:\n  name: vaultname\n",
            "nested_quoted": 'secret:\n  "name": "vaultname"\n'}

    def test_json_escaped_unclosed_encrypted_pem_with_tabs_and_solidus_never_reaches_encoder_or_vocab(self) -> None:
        import base64
        import json
        import random
        from atlas.chunk import redact_text_v3

        b64 = base64.b64encode(random.Random(41).randbytes(600)).decode()
        lines = [b64[i:i + 64] for i in range(0, len(b64), 64)]
        self.assertTrue(any("/" in ln for ln in lines))
        body = ["\t" + ln[:32] + "\t" + ln[32:] + "\t" for ln in lines]
        head = ["-----BEGIN ENCRYPTED PRIVATE KEY-----\t", "Proc-Type:\t4,ENCRYPTED",
                "\tDEK-Info:\tAES-128-CBC,3F17F5316E2BAC89\t", ""]
        prose = "deployment rotation notes walrusbeacon\n"
        pem, texts = [], {}
        for tag, brk in (("lf", "\n"), ("crlf", "\r\n")):
            ser = json.dumps({"key": brk.join(head + body) + brk, "region": "east"}).replace("/", "\\/")
            self.assertIn("\\t", ser)
            self.assertIn("\\/", ser)
            texts[tag] = prose + ser + "\n"
            pem.append((f"ops/json_{tag}.md", texts[tag].encode()))
        needles = [ln.encode() for ln in lines] + [ln.replace("/", "\\/").encode() for ln in lines]
        self.assertTrue(_v4a_payload_hits([texts["lf"]], needles))  # the needles do see raw payload
        for tag, text in texts.items():
            with self.subTest(redact=tag):
                out = redact_text_v3(text)
                self.assertEqual((len(out), out.count("\n")), (len(text), text.count("\n")))
                self.assertEqual(_v4a_payload_hits([out], needles), [])
                self.assertTrue(out.endswith('", "region": "east"}\n'), out[-40:])
        allowed = {"deployment", "rotation", "notes", "walrusbeacon", "key", "region", "east"}
        base = _v3e_sources()
        base_vocab = set(AtlasSnapshot.build_from_sources(base, HashingEncoder(dim=64), tokenizer_version=3)._vocab)
        for chunk in (_V4A_CHUNK, {}):
            enc = _SpyEncoder()
            AtlasSnapshot.build_from_sources([*pem, *base], enc, tokenizer_version=2, **chunk)
            self.assertTrue(_v4a_payload_hits(enc.unit_inputs, needles))  # negative control: v2 encodes the key
            for op, enc, snap in _v4a_build_and_maintain(pem, base, chunk):
                with self.subTest(chunk=bool(chunk), op=op):
                    self.assertTrue(enc.unit_inputs)
                    self.assertEqual(_v4a_payload_hits(enc.unit_inputs, needles), [])
                    self.assertEqual(_v4a_payload_hits(snap._vocab, needles), [])
                    self.assertEqual(set(snap._vocab) - base_vocab - allowed, set())

    def test_unquoted_multiword_wrapped_and_folded_credentials_scrubbed_and_neighbours_kept(self) -> None:
        from atlas.chunk import redact_text_v3, tokenize_generic

        run = " ".join(["blue"] * 110)  # > 512 chars before the trailing words
        leaks = {"unquoted_inline_words": f"password: {run} figbeacon limebeacon\nowner: ops\n",
                 "unquoted_wrapped_words": f"password:\n  {run} figbeacon limebeacon\nowner: ops\n",
                 "unquoted_folded": f"password: {run}\n  {run} figbeacon limebeacon\nowner: ops\n",
                 "unquoted_folded_crlf": f"password: {run}\r\n  {run} figbeacon limebeacon\r\nowner: ops\n",
                 "indented_folded": f"db:\n  password: {run}\n    figbeacon limebeacon\n  owner: ops\n"}
        for name, text in leaks.items():
            with self.subTest(leak=name):
                self.assertGreater(len(text), 512)
                out = redact_text_v3(text)
                self.assertEqual((len(out), out.count("\n")), (len(text), text.count("\n")))
                self.assertFalse([w for w in self.WORDS if w in out], out[-80:])
                self.assertTrue(out.endswith("owner: ops\n"), out[-40:])
                self.assertFalse([w for w in self.WORDS if any(w in t for t in tokenize_generic(text, version=3))])
        for name, text in self.KEPT.items():
            with self.subTest(kept=name):
                self.assertTrue(redact_text_v3(text).endswith(text.splitlines(keepends=True)[-1]))
        for text, kept in (("api_key=v1x, other=ok\n", ", other=ok\n"), ("text api_key=tok123 keepme\n", " keepme\n"),
                           ("api_key = tok123 keepme\n", " keepme\n")):
            pre = "text " if text.startswith("text ") else ""
            self.assertEqual(redact_text_v3(text), pre + " " * (len(text) - len(kept) - len(pre)) + kept)
        srcs = [(f"cfg/r4_{n}.md", (_V4A_PAD + "\n" + t).encode()) for n, t in leaks.items()]
        srcs += [(f"cfg/r4_kept_{n}.md", t.encode()) for n, t in self.KEPT.items()]
        base = [s for s in _v3e_sources() if not any(w.encode() in s[1] for w in self.WORDS)]
        for op, enc, snap in _v4a_build_and_maintain(srcs, base, _V4A_CHUNK):
            with self.subTest(op=op):
                self.assertTrue(enc.unit_inputs)
                self.assertEqual([w for w in self.WORDS if any(w in t for t in enc.unit_inputs)], [])
                self.assertEqual([w for w in self.WORDS if any(w in t for t in snap._vocab)], [])
                self.assertTrue({"owner", "ops", "name", "vaultname"} <= set(snap._vocab))
                hits = {p.source_id for p in Atlas(snap, enc).orient("vaultname", k=8, empty_seed_floor=0.0).pointers}
                self.assertTrue(hits & {"cfg/r4_kept_nested.md", "cfg/r4_kept_nested_quoted.md"}, hits)

    def test_assignment_and_escaped_pem_scans_are_linear_through_64k(self) -> None:
        import time
        from atlas.chunk import redact_text_v3

        n = 65536
        texts = {"unquoted": "password: " + "blue " * (n // 5) + "\nowner: ops\n",
                 "quoted": 'password: "' + "blue " * (n // 5) + '"\nowner: ops\n',
                 "lines": "password: blue figbeacon\n" * (n // 25),
                 "nested": "secret:\n  name: vaultname\n" * (n // 26),
                 "folded": "password: blue\n" + "  blue figbeacon\n" * (n // 17),
                 "midline": "x api_key=blue " * (n // 15),
                 "pem_escaped_tabs": "-----BEGIN PRIVATE KEY-----\\n" + "\\t" * (n // 2) + "!malformed\nprose tail\n"}
        for name, text in texts.items():
            with self.subTest(case=name):
                t0 = time.perf_counter()
                out = redact_text_v3(text)
                self.assertLess(time.perf_counter() - t0, 1.0)
                self.assertEqual(len(out), len(text))
        self.assertTrue(redact_text_v3(texts["pem_escaped_tabs"]).endswith("!malformed\nprose tail\n"))


class V4aCommit1cRound5Tests(unittest.TestCase):
    """Commit 1c Round 5 P1 fixes: JSON `\\uXXXX` whitespace / line-break escapes in unclosed PEM
    payloads, uncapped YAML-folded credentials, and inline `,` / `;` inside unquoted YAML values."""

    WORDS = ("blue", "orchard", "figbeacon", "limebeacon")

    def test_json_unicode_escaped_whitespace_in_unclosed_encrypted_pem_never_reaches_encoder_or_vocab(self) -> None:
        import base64
        import json
        import random
        from atlas.chunk import redact_text_v3

        b64 = base64.b64encode(random.Random(51).randbytes(600)).decode()
        lines = [b64[i:i + 64] for i in range(0, len(b64), 64)]
        body = ["\t" + ln[:32] + " " + ln[32:] + "\t" for ln in lines]
        head = ["-----BEGIN ENCRYPTED PRIVATE KEY-----\t", "Proc-Type:\t4,ENCRYPTED",
                "\tDEK-Info:\tAES-128-CBC,3F17F5316E2BAC89\t", ""]
        prose = "deployment rotation notes walrusbeacon\n"
        pem, texts = [], {}
        for tag, brk in (("lf", "\n"), ("crlf", "\r\n")):
            ser = json.dumps({"key": brk.join(head + body) + brk, "region": "east"})
            ser = ser.replace("\\t", "\\u0009")
            self.assertIn("\\u0009", ser)
            self.assertEqual(json.loads(ser)["key"], brk.join(head + body) + brk)  # valid JSON
            texts[tag] = prose + ser + "\n"
            pem.append((f"ops/json_u_{tag}.md", texts[tag].encode()))
        # `redact_text_v3`-level variants: upper-case hex, ` ` / `\u000d`, escaped line breaks.
        variants = {"upper_hex": ("\\u0009", "\\n"), "space_esc": ("\\u0020", "\\r\\n"),
                    "cr_esc": ("\\u000D", "\\u000A"), "u_lf": ("\\u0009", "\\u000a"),
                    "u_crlf": ("\\u0009", "\\u000d\\u000a"), "mixed_r_ulf": ("\\u0009", "\\r\\u000a"),
                    "mixed_ucr_lf": ("\\u0009", "\\u000D\\n")}
        for name, (ws, brk) in variants.items():
            esc_head = ["-----BEGIN ENCRYPTED PRIVATE KEY-----" + ws, "Proc-Type:" + ws + "4,ENCRYPTED",
                        ws + "DEK-Info:" + ws + "AES-128-CBC,3F17F5316E2BAC89" + ws, ""]
            esc_body = [ws + ln[:32] + ws + ln[32:] + ws for ln in lines]
            texts[name] = prose + '{"key": "' + brk.join(esc_head + esc_body) + brk + '", "region": "east"}\n'
            json.loads(texts[name][len(prose):])
        needles = [ln.encode() for ln in lines]
        self.assertTrue(_v4a_payload_hits([texts["lf"]], needles))  # the needles do see raw payload
        for tag, text in texts.items():
            with self.subTest(redact=tag):
                out = redact_text_v3(text)
                self.assertEqual((len(out), out.count("\n")), (len(text), text.count("\n")))
                self.assertEqual(_v4a_payload_hits([out], needles), [])
                self.assertTrue(out.endswith('", "region": "east"}\n'), out[-40:])
        allowed = {"deployment", "rotation", "notes", "walrusbeacon", "key", "region", "east"}
        base = _v3e_sources()
        base_vocab = set(AtlasSnapshot.build_from_sources(base, HashingEncoder(dim=64), tokenizer_version=3)._vocab)
        for chunk in (_V4A_CHUNK, {}):
            enc = _SpyEncoder()
            AtlasSnapshot.build_from_sources([*pem, *base], enc, tokenizer_version=2, **chunk)
            self.assertTrue(_v4a_payload_hits(enc.unit_inputs, needles))  # negative control: v2 encodes the key
            for op, enc, snap in _v4a_build_and_maintain(pem, base, chunk):
                with self.subTest(chunk=bool(chunk), op=op):
                    self.assertTrue(enc.unit_inputs)
                    self.assertEqual(_v4a_payload_hits(enc.unit_inputs, needles), [])
                    self.assertEqual(_v4a_payload_hits(snap._vocab, needles), [])
                    self.assertEqual(set(snap._vocab) - base_vocab - allowed, set())

    def test_uncapped_folded_and_inline_comma_unquoted_credentials_scrubbed_and_neighbours_kept(self) -> None:
        import time
        from atlas.chunk import redact_text_v3, tokenize_generic

        fold = ["  blue"] * 24
        fold[16], fold[19] = "  figbeacon", "  limebeacon"  # continuation lines 17 and 20
        leaks = {"folded_20": "password: blue\n" + "\n".join(fold) + "\nowner: ops\n",
                 "folded_20_crlf": "password: blue\r\n" + "\r\n".join(fold) + "\r\nowner: ops\n",
                 "wrapped_folded_20": "password:\n" + "\n".join(fold) + "\nowner: ops\n",
                 "inline_comma": "password: blue, orchard, figbeacon\nowner: ops\n",
                 "inline_semicolon": "password: blue; orchard; figbeacon\nowner: ops\n",
                 "inline_comma_then_key": "password: blue, orchard, figbeacon, owner: ops\n",
                 "wrapped_comma": "password:\n  blue, orchard, figbeacon\nowner: ops\n",
                 "folded_comma": "password: blue\n  orchard, figbeacon, limebeacon\nowner: ops\n"}
        for name, text in leaks.items():
            with self.subTest(leak=name):
                out = redact_text_v3(text)
                self.assertEqual((len(out), out.count("\n")), (len(text), text.count("\n")))
                self.assertFalse([w for w in self.WORDS if w in out], out[-80:])
                self.assertTrue(out.endswith("owner: ops\n"), out[-40:])
                self.assertFalse([w for w in self.WORDS if any(w in t for t in tokenize_generic(text, version=3))])
        kept = {"api_key: tok, owner: ops\n": ", owner: ops\n", "api_key: tok; owner: ops\n": "; owner: ops\n",
                "api_key: tok, owner = ops\n": ", owner = ops\n",
                "api_key = tok years 2021 2022 2023 2024\n": " years 2021 2022 2023 2024\n",
                "api_key=v1x, other=ok\n": ", other=ok\n"}
        for text, tail in kept.items():
            with self.subTest(kept=text):
                self.assertEqual(redact_text_v3(text), " " * (len(text) - len(tail)) + tail)
        # `owner=ops` (no blank after `=`) does not open a mapping under `_opens_mapping_v3`: scrubbed.
        self.assertNotIn("owner", redact_text_v3("api_key: tok; owner=ops\n"))
        for text in ("password: x\nowner: ops\n", "secret:\n  name: vaultname\n", 'secret:\n  "name": "vaultname"\n'):
            with self.subTest(kept=text):
                self.assertTrue(redact_text_v3(text).endswith(text.splitlines(keepends=True)[-1]))
        n = 10000
        timed = {"folded_10k": "password: blue\n" + "  blue figbeacon\n" * n + "owner: ops\n",
                 "folded_10k_keys": "password: blue\n" + "  secret:x\n" * n + "owner: ops\n",
                 "commas": "password: " + "a," * (4 * n) + " b\nowner: ops\n",
                 "semicolon_runs": "password: " + "a;" * (4 * n) + "\nowner: ops\n",
                 "comma_lines": "password: a, b, c\n" * n}
        for name, text in timed.items():
            with self.subTest(timed=name):
                t0 = time.perf_counter()
                out = redact_text_v3(text)
                self.assertLess(time.perf_counter() - t0, 1.0)
                self.assertEqual(len(out), len(text))
                self.assertNotIn("figbeacon", out)
        self.assertTrue(redact_text_v3(timed["folded_10k"]).endswith("\nowner: ops\n"))
        srcs = [(f"cfg/r5_{n}.md", (_V4A_PAD + "\n" + t).encode()) for n, t in leaks.items()]
        srcs.append(("cfg/r5_kept_inline.md", b"api_key: tok, owner: ops\nsecret:\n  name: vaultname\n"))
        base = [s for s in _v3e_sources() if not any(w.encode() in s[1] for w in self.WORDS)]
        for op, enc, snap in _v4a_build_and_maintain(srcs, base, _V4A_CHUNK):
            with self.subTest(op=op):
                self.assertTrue(enc.unit_inputs)
                self.assertEqual([w for w in self.WORDS if any(w in t for t in enc.unit_inputs)], [])
                self.assertEqual([w for w in self.WORDS if any(w in t for t in snap._vocab)], [])
                self.assertTrue({"owner", "ops", "name", "vaultname"} <= set(snap._vocab))


class V4aCommit1cRound6Tests(unittest.TestCase):
    """Commit 1c Round 6 P1 fixes: JSON `\\u0020`-escaped spaces inside PEM BEGIN / END boundaries,
    and segment-wise `,` / `;` handling on wrapped and folded continuation lines."""

    WORDS = ("orchard", "figbeacon")
    PEM_LEAKS = ("Proc-Type", "DEK-Info", "encrypted")

    def test_json_u0020_escaped_pem_boundaries_never_reach_encoder_or_vocab_build_and_maintain(self) -> None:
        import base64
        import json
        import random
        from atlas.chunk import _PEM_BEGIN_RE_V3, _PEM_END_RE_V3, redact_text_v3

        sp = "\\u0020"
        for label in ("PRIVATE", "ENCRYPTED PRIVATE", "RSA PRIVATE"):
            for kw in ("BEGIN", "END"):
                rx = _PEM_BEGIN_RE_V3 if kw == "BEGIN" else _PEM_END_RE_V3
                for s in (" ", sp, "\\U0020"):
                    with self.subTest(label=label, kw=kw, sp=s):
                        self.assertTrue(rx.fullmatch(f"-----{kw}{s}{label.replace(' ', s)}{s}KEY-----"))
        b64 = base64.b64encode(random.Random(61).randbytes(600)).decode()
        lines = [b64[i:i + 64] for i in range(0, len(b64), 64)]
        head = ["-----BEGIN ENCRYPTED PRIVATE KEY-----", "Proc-Type: 4,ENCRYPTED",
                "DEK-Info: AES-128-CBC,3F17F5316E2BAC89", ""]
        foot = "-----END ENCRYPTED PRIVATE KEY-----"
        prose = "deployment rotation notes walrusbeacon\n"
        texts, pem = {}, []
        for tag, block in (("closed", head + lines + [foot]), ("unclosed", head + lines)):
            ser = json.dumps({"key": "\n".join(block) + "\n", "region": "east"})
            for b in (head[0], foot):  # JSON-escape every boundary space: still valid JSON
                ser = ser.replace(b, b.replace(" ", sp))
            self.assertNotIn("PRIVATE KEY-----", ser)
            self.assertEqual(json.loads(ser)["key"], "\n".join(block) + "\n")
            texts[tag] = prose + ser + "\n"
            pem.append((f"ops/json_u0020_{tag}.md", texts[tag].encode()))
        needles = [ln.encode() for ln in lines]
        self.assertTrue(_v4a_payload_hits([texts["closed"]], needles))
        for tag, text in texts.items():
            with self.subTest(redact=tag):
                out = redact_text_v3(text)
                self.assertEqual((len(out), out.count("\n")), (len(text), text.count("\n")))
                self.assertEqual(_v4a_payload_hits([out], needles), [])
                self.assertFalse([w for w in self.PEM_LEAKS if w.lower() in out.lower()], out)
                self.assertTrue(out.endswith('", "region": "east"}\n'), out[-40:])
        base = [s for s in _v3e_sources() if not any(w.lower().encode() in s[1].lower() for w in self.PEM_LEAKS)]
        for op, enc, snap in _v4a_build_and_maintain(pem, base, _V4A_CHUNK):
            with self.subTest(op=op):
                self.assertTrue(enc.unit_inputs)
                self.assertEqual(_v4a_payload_hits(enc.unit_inputs, needles), [])
                self.assertEqual(_v4a_payload_hits(snap._vocab, needles), [])
                for w in self.PEM_LEAKS:
                    self.assertFalse([t for t in enc.unit_inputs if w.lower() in t.lower()], w)
                    self.assertFalse([t for t in snap._vocab if w.lower() in t.lower()], w)

    def test_wrapped_and_folded_lines_split_at_mapping_segment_build_and_maintain(self) -> None:
        from atlas.chunk import redact_text_v3

        fold = ["  blue"] * 24
        fold[23] = "  orchard, figbeacon, owner: ops"  # continuation line 24
        leaks = {"wrapped": ("password:\n  orchard, owner: ops\n", ", owner: ops\n"),
                 "wrapped_words": ("password:\n  orchard figbeacon, owner: ops\n", ", owner: ops\n"),
                 "folded_24": ("password: blue\n" + "\n".join(fold) + "\n", ", owner: ops\n"),
                 "folded_24_crlf": ("password: blue\r\n" + "\r\n".join(fold) + "\r\n", ", owner: ops\r\n"),
                 "folded_semicolon": ("password: blue\n  orchard; figbeacon; owner: ops\n", "; owner: ops\n")}
        for name, (text, tail) in leaks.items():
            with self.subTest(leak=name):
                out = redact_text_v3(text)
                self.assertEqual((len(out), out.count("\n")), (len(text), text.count("\n")))
                self.assertFalse([w for w in self.WORDS if w in out], out[-80:])
                self.assertTrue(out.endswith(tail), out[-40:])
        for text in ("secret:\n  name: vaultname\n", 'secret:\n  "name": "vaultname"\n',
                     "password: blue\n  name: vaultname\n", 'password: blue\n  "name": "vaultname"\n'):
            with self.subTest(kept=text):
                self.assertTrue(redact_text_v3(text).endswith(text.splitlines(keepends=True)[-1]))
        srcs = [(f"cfg/r6_{n}.md", (_V4A_PAD + "\n" + t).encode()) for n, (t, _) in leaks.items()]
        srcs.append(("cfg/r6_kept.md", b'secret:\n  name: vaultname\nsecret:\n  "name": "vaultname"\n'))
        base = [s for s in _v3e_sources() if not any(w.encode() in s[1] for w in self.WORDS)]
        for op, enc, snap in _v4a_build_and_maintain(srcs, base, _V4A_CHUNK):
            with self.subTest(op=op):
                self.assertTrue(enc.unit_inputs)
                self.assertEqual([w for w in self.WORDS if any(w in t for t in enc.unit_inputs)], [])
                self.assertEqual([w for w in self.WORDS if any(w in t for t in snap._vocab)], [])
                self.assertTrue({"owner", "ops", "name", "vaultname"} <= set(snap._vocab))


# Commit 1c.1 Gate C2-4 path custody fixtures (synthetic shapes, no corpus filenames).
_C14_BENIGN_PATHS = (
    "runs/run_deadbeef/summary.md", "builds/commit_a1b2c3d4/changelog.md",
    "logs/2024-03-15/trace_123456789012.log", "tickets/INC001234567890/postmortem.md",
    "archive/2024_01_15_123456/audit.md", "src/uuid_550e8400-e29b-41d4-a716-446655440000.json",
    "sec/10-K/2024-01-25_0001373715-24-000030.pdf.txt",
)
_C14_SECRET_PATHS = (
    "keys/ab3d4ef6ghij.md", "keys/sk_live_abc123.txt", "secrets/ghp_1234567890abcdef.env",
    "secrets/api_key=hunter2.txt",
)
_C14_SECRET_FRAGMENTS = ("ab3d4ef6ghij", "sk_live_abc123", "ghp_1234567890abcdef", "hunter2")
_C14_SEC_PATH = _C14_BENIGN_PATHS[-1]


class V4aCommit1c1HotfixTests(unittest.TestCase):
    """Commit 1c.1: v3 path custody judged per component (benign operational / filing paths stay
    visible, dates survive), multi-token clue egress, zero-UTF32 clean-source fast path."""

    def test_v3_path_rule_truth_table_and_invariant(self) -> None:
        from atlas.chunk import is_secret_path_v3, redact_path_v3
        from atlas.engine import _secret_like_path

        extra_benign = ("src/auth/api_key_loader.py", "sk_learn/metrics.py", "data/2024-01-15/report.md",
                        "sec_10k_2024.md", "maps/asia_pacific.md", "notes/2021-2022-2023-2024.md",
                        "blobs/3f786850e387550fdab836ed7d6dc881de23001b.bin", "win\\logs\\2024-03-15\\run.log")
        extra_secret = ("tests/sk_test_utils.py", "keys/4111-1111-1111-1111.txt", "keys/xoxb-1234567890-abcdef.txt",
                        "cfg/access_token=abc.txt", "win\\keys\\ab3d4ef6ghij.md")
        for path in (*_C14_BENIGN_PATHS, *extra_benign, *_C14_SECRET_PATHS, *extra_secret):
            secret = path in _C14_SECRET_PATHS or path in extra_secret
            with self.subTest(path=path):
                red = redact_path_v3(path)
                self.assertEqual(is_secret_path_v3(path), secret)
                self.assertEqual(is_secret_path_v3(path), red != path)  # ingest and serving never disagree
                self.assertEqual(_secret_like_path(path, version=3), secret)
                self.assertEqual(len(red), len(path))
                if secret:
                    self.assertEqual([f for f in _C14_SECRET_FRAGMENTS if f in red], [])
        for path in _C14_BENIGN_PATHS:  # v2 rule unchanged
            self.assertFalse(_secret_like_path(path, version=2), path)

    def test_v3_benign_paths_indexed_with_dates_and_encoded_verbatim(self) -> None:
        from atlas.chunk import tokenize_generic, tokenize_path

        self.assertTrue({"2024", "01", "25", "0001373715", "000030"} <= set(tokenize_path(_C14_SEC_PATH, version=3)))
        self.assertTrue({"2024", "01", "15"} <= set(tokenize_path("archive/2024_01_15_123456/audit.md", version=3)))
        self.assertIn("api_key_loader", tokenize_path("src/auth/api_key_loader.py", version=3))  # joined form kept
        self.assertNotIn("2024", tokenize_generic(_C14_SEC_PATH, version=3))  # the old v3 path view lost the date
        for tv in (1, 2):
            self.assertEqual(tokenize_path(_C14_SEC_PATH, version=tv), tokenize_generic(_C14_SEC_PATH, version=tv))
        srcs = [(sid, f"quokka ledger vault routing marker{i}\n".encode())
                for i, sid in enumerate((*_C14_BENIGN_PATHS, *_C14_SECRET_PATHS))]
        for op, enc, snap in _v4a_build_and_maintain(srcs, _v3e_sources(), {}):
            with self.subTest(op=op):
                self.assertTrue(any(t.startswith(_C14_SEC_PATH + "\n") for t in enc.unit_inputs))
                for sid in _C14_BENIGN_PATHS:
                    self.assertTrue(any(t.startswith(sid + "\n") for t in enc.unit_inputs), sid)
                self.assertEqual([f for f in _C14_SECRET_FRAGMENTS if any(f in t for t in enc.unit_inputs)], [])
                enc_q = HashingEncoder(dim=64)
                atlas = Atlas(snap, enc_q)
                state = atlas.head().payload
                bm25 = atlas._bm25_for(state)
                bm25._ensure_path_index(state)
                sec_pos = {i for i, u in enumerate(state.active_ids)
                           if state.pointers[int(u)].source_id == _C14_SEC_PATH}
                self.assertTrue(sec_pos)
                self.assertTrue(sec_pos <= set(bm25.path_postings["2024"].tolist()))
                self.assertEqual([f for f in _C14_SECRET_FRAGMENTS if any(f in t for t in bm25.path_postings)], [])
                got = {p.source_id for p in atlas.orient("quokka ledger vault routing", k=16).pointers}
                self.assertEqual(got & set(_C14_BENIGN_PATHS), set(_C14_BENIGN_PATHS), got)
                self.assertEqual(got & set(_C14_SECRET_PATHS), set())

    def test_egress_clue_redacts_multi_token_secrets_and_deep_meta_clue(self) -> None:
        from unittest import mock
        from atlas.engine import egress_clue

        for clue in ("4111 1111 1111 1111", "api_key = hunter2", "password: CorrectHorseBattery",
                     "-----BEGIN PRIVATE KEY-----"):
            with self.subTest(clue=clue):
                self.assertEqual(egress_clue(clue), "")
        self.assertEqual(egress_clue("zebrafish_reconciler ledger"), "zebrafish_reconciler ledger")
        self.assertEqual(egress_clue("ledger ab3d4ef6ghij walrus"), "ledger walrus")

        srcs = [(f"misc/f{i}.md", f"walrus ledger reconciliation note{i}\nshared beacon\n".encode()) for i in range(8)]
        enc = HashingEncoder(dim=64)
        atlas = Atlas(AtlasSnapshot.build_from_sources(srcs, enc, tokenizer_version=3), enc)
        atlas.kv_store = mock.Mock(**{"revoked.return_value": set()})
        raw = "zebrafish api_key = hunter2 password: CorrectHorseBattery 4111 1111 1111 1111"
        fake = {"status": "ok", "clue": raw, "unit_keys_used": [], "units_used": 1, "composed_tokens": 3,
                "tier1_generation": 1}
        q = "walrus ledger"
        with mock.patch("atlas.engine.latent_hop_clue", return_value=fake):
            res = atlas._orient_deep_once(
                q, enc.encode_queries([q])[0], atlas.head().payload, k=4, n_seeds=4, alpha=0.5, frontier_cap=64,
                edge_budget=None, empty_seed_floor=0.0, drop_warn_threshold=0.5, hop1_seeds=2, hop2_quota=2,
                max_new_tokens=4, max_composed_tokens=64, checkpoint_fn=None,
            )
        self.assertEqual(res.funnel.deep_meta["clue"], "zebrafish")
        self.assertEqual(res.funnel.latent_clue, "zebrafish")
        self.assertEqual(fake["clue"], raw)  # the Tier-1 meta dict is not mutated
        dumped = json.dumps(res.to_dict()) + res.orientation_text
        for frag in ("hunter2", "CorrectHorseBattery", "4111"):
            self.assertNotIn(frag, dumped)

    def test_clean_source_redaction_never_builds_utf32(self) -> None:
        from atlas import chunk

        clean = "Quarterly ledger review 2024-01-25 filing 0001373715\ncafé notes walrus\n"
        with patch("atlas.chunk._utf32", side_effect=AssertionError("UTF-32 built for a clean source")):
            self.assertEqual(chunk.redact_source_bytes_v3(clean.encode()), (clean.encode(), ()))
            self.assertEqual(chunk.redact_text_v3(clean), clean)
            self.assertEqual(chunk._redaction_char_mask_v3(clean).size, 0)
        dirty = "prefix café\napi_key=hunter2\ncard 4111-1111-1111-1111 tail\n".encode()  # no raw space dropped
        red, intervals = chunk.redact_source_bytes_v3(dirty)
        byte_mask = [a != b for a, b in zip(dirty, red)]
        runs, i = [], 0
        while i < len(byte_mask):  # brute-force run boundaries of the byte diff
            if byte_mask[i]:
                j = i
                while j < len(byte_mask) and byte_mask[j]:
                    j += 1
                runs.append((i, j))
                i = j
            else:
                i += 1
        self.assertTrue(runs)
        self.assertEqual(intervals, tuple(runs))
        self.assertEqual(len(red), len(dirty))
        self.assertNotIn(b"hunter2", red)


_C11_PAN_PATHS = ("keys/4111111111111111.txt", "keys/4111_1111_1111_1111.txt", "keys/4111.1111.1111.1111.txt")


class V4aCommit1c1Round1Tests(unittest.TestCase):
    """Commit 1c.1 Round 1: compact / `_` / `.`-joined card numbers in file names are withheld, and
    `_orient_deep_once` redacts the full Tier-1 clue before the char cap without mutating the reader's dict."""

    def test_compact_underscore_and_dot_pan_paths_withheld_benign_paths_visible(self) -> None:
        from atlas.chunk import is_secret_path_v3, redact_path_v3
        from atlas.engine import _secret_like_path

        extra_secret = ("k/378282246310005.txt", "k/5500000000000004.txt", "k/6011000990139424.txt",
                        "k/3782_822463_10005.md", "k/2221000000000009.md")
        extra_benign = ("k/4111111111111112.txt", "k/1701234567890123.log", "k/2024011512345678901.log",
                        "k/2024_0115_1230_4500.log", "k/2024.01.15.123456.md", "notes/2021_2022_2023_2024.md",
                        "ip/192.168.10.1.log")
        for path in (*_C11_PAN_PATHS, *extra_secret, *_C14_BENIGN_PATHS, *extra_benign):
            secret = path in _C11_PAN_PATHS or path in extra_secret
            with self.subTest(path=path):
                self.assertEqual(is_secret_path_v3(path), secret)
                self.assertEqual(is_secret_path_v3(path), redact_path_v3(path) != path)
                self.assertEqual(_secret_like_path(path, version=3), secret)

        srcs = [(sid, f"quokka ledger vault routing marker{chr(97 + i)}\n".encode())
                for i, sid in enumerate((*_C14_BENIGN_PATHS, *_C11_PAN_PATHS))]
        for op, enc, snap in _v4a_build_and_maintain(srcs, _v3e_sources(), {}):
            with self.subTest(op=op):
                self.assertEqual([t for t in enc.unit_inputs if "1111" in t], [])
                atlas = Atlas(snap, HashingEncoder(dim=64))
                state = atlas.head().payload
                bm25 = atlas._bm25_for(state)
                bm25._ensure_path_index(state)
                self.assertEqual([t for t in bm25.path_postings if "1111" in t], [])
                for kw in ({}, {"evidence_set": True}, {"evidence_set": True, "lexical_only": True}):
                    res = atlas.orient("quokka ledger vault routing", k=16, **kw)
                    got = {p.source_id for p in res.pointers}
                    self.assertEqual(got & set(_C11_PAN_PATHS), set(), kw)
                    if not kw:
                        self.assertEqual(got & set(_C14_BENIGN_PATHS), set(_C14_BENIGN_PATHS), got)
                    dumped = json.dumps(res.to_dict()) + res.orientation_text
                    self.assertNotIn("1111", dumped, kw)  # pointers, census, siblings, prose

    def test_deep_once_redacts_full_clue_before_cap_and_never_mutates_tier1_meta(self) -> None:
        from unittest import mock

        raw = "alpha " * 42 + "4111 1111 1111 1111"  # the card straddles the 256-char cap
        self.assertEqual(raw.index("4111"), 252)
        srcs = [(f"misc/f{i}.md", f"walrus ledger reconciliation note{chr(97 + i)}\nshared beacon\n".encode())
                for i in range(8)]
        q = "walrus ledger"
        for tv in (1, 2, 3):
            for revoke in (False, True):
                with self.subTest(tv=tv, revoke=revoke):
                    enc = HashingEncoder(dim=64)
                    atlas = Atlas(AtlasSnapshot.build_from_sources(srcs, enc, tokenizer_version=tv), enc)
                    tier1: dict = {}

                    def reader(_store, _reader, seeds, _query, **_kw):
                        tier1.update({"status": "ok", "clue": raw, "unit_keys_used": [str(p.unit_id) for p in seeds],
                                      "units_used": len(seeds), "composed_tokens": 9, "tier1_generation": 1})
                        atlas.kv_store = mock.Mock(**{"revoked.return_value":
                                                      {p.binding_sha256 for p in seeds} if revoke else set()})
                        return tier1

                    with mock.patch("atlas.engine.latent_hop_clue", side_effect=reader):
                        res = atlas._orient_deep_once(
                            q, enc.encode_queries([q])[0], atlas.head().payload, k=4, n_seeds=4, alpha=0.5,
                            frontier_cap=64, edge_budget=None, empty_seed_floor=0.0, drop_warn_threshold=0.5,
                            hop1_seeds=2, hop2_quota=2, max_new_tokens=4, max_composed_tokens=64, checkpoint_fn=None,
                        )
                    self.assertTrue(tier1)
                    snapshot_before = {"status": "ok", "clue": raw, "units_used": tier1["units_used"],
                                       "composed_tokens": 9, "tier1_generation": 1,
                                       "unit_keys_used": tier1["unit_keys_used"]}
                    self.assertEqual(tier1, snapshot_before)  # the reader's dict object is untouched
                    meta = res.funnel.deep_meta
                    self.assertIsNot(meta, tier1)
                    want = "" if revoke else " ".join(["alpha"] * 42)
                    self.assertEqual(res.funnel.latent_clue, want)
                    self.assertEqual(meta["clue"], want)
                    self.assertEqual(meta["status"], "revoked" if revoke else "ok")
                    dumped = json.dumps(res.to_dict()) + res.orientation_text
                    self.assertNotIn("4111", dumped)
                    self.assertNotIn("1111", dumped)

    def test_deep_once_redacts_unicode_whitespace_pan_straddling_cap(self) -> None:
        from unittest import mock

        srcs = [(f"misc/f{i}.md", f"walrus ledger reconciliation note{chr(97 + i)}\nshared beacon\n".encode())
                for i in range(8)]
        q = "walrus ledger"
        for sep in (" ", " "):
            raw = "alpha " * 42 + sep.join(["4111", "1111", "1111", "1111"])
            self.assertEqual(raw.index("4111"), 252)
            for tv in (1, 2, 3):
                with self.subTest(sep=hex(ord(sep)), tv=tv):
                    enc = HashingEncoder(dim=64)
                    atlas = Atlas(AtlasSnapshot.build_from_sources(srcs, enc, tokenizer_version=tv), enc)

                    def reader(_store, _reader, seeds, _query, **_kw):
                        atlas.kv_store = mock.Mock(**{"revoked.return_value": set()})
                        return {"status": "ok", "clue": raw, "unit_keys_used": [str(p.unit_id) for p in seeds],
                                "units_used": len(seeds), "composed_tokens": 9, "tier1_generation": 1}

                    with mock.patch("atlas.engine.latent_hop_clue", side_effect=reader):
                        res = atlas._orient_deep_once(
                            q, enc.encode_queries([q])[0], atlas.head().payload, k=4, n_seeds=4, alpha=0.5,
                            frontier_cap=64, edge_budget=None, empty_seed_floor=0.0, drop_warn_threshold=0.5,
                            hop1_seeds=2, hop2_quota=2, max_new_tokens=4, max_composed_tokens=64, checkpoint_fn=None,
                        )
                    want = " ".join(["alpha"] * 42)
                    self.assertEqual(res.funnel.latent_clue, want)
                    self.assertEqual(res.funnel.deep_meta["clue"], want)
                    dumped = json.dumps(res.to_dict()) + res.orientation_text
                    self.assertNotIn("4111", dumped)
                    self.assertNotIn("1111", dumped)


if __name__ == "__main__":
    unittest.main()


class _PoisonMatrix:
    """Stands in for `z_matrix` on a dense-blind pin: any read fails the test."""

    def __getattr__(self, name: str):
        raise AssertionError(f"dense matrix attribute read: {name}")

    def __matmul__(self, other):
        raise AssertionError("dense GEMV")

    __rmatmul__ = __matmul__

    def __getitem__(self, key):
        raise AssertionError("dense row read")

    def __len__(self) -> int:
        raise AssertionError("dense length read")

    def __array__(self, *args, **kwargs):
        raise AssertionError("dense array conversion")


class _RaisingEncoder(HashingEncoder):
    def encode_queries(self, texts):  # type: ignore[override]
        raise AssertionError("encoder called on a dense-blind path")


class _CountingMatrix(np.ndarray):
    """z_matrix view counting `z_matrix @ x` GEMVs."""

    calls = 0

    def __matmul__(self, other):
        type(self).calls += 1
        return np.asarray(self) @ other


_C23_FILES = {
    "api/routes.py": b"def submit_job(request):\n    # enqueue payload into dispatch_queue handled by WorkerPool\n"
                     b"    return dispatch_queue.put(request.payload)\n",
    "workers/pool.py": b"class WorkerPool:\n    # pulls dispatch_queue jobs and takes lease_lock before each run\n"
                       b"    def run(self): lease_lock.acquire()\n",
    "locks/lease.py": b"# lease_lock expiry is 30 seconds; renew_heartbeat keeps the lease alive\nLEASE_TTL = 30\n",
    "logs/2025-02-01_outage.md": b"Outage: submit_job requests stalled while the kestrel scheduler lost lease_lock "
                                 b"renewal; credential ab3d4ef6ghij rotated afterwards; zorbix noted once.\n",
    "docs/kestrel_arch.md": b"Kestrel scheduler architecture: kestrel owns renew_heartbeat for lease_lock; "
                            b"credential ab3d4ef6ghij lives in the vault.\n",
    "ops/kestrel_runbook.md": b"Runbook: restart the kestrel scheduler when renew_heartbeat alarms fire; "
                              b"credential ab3d4ef6ghij is rotated by security.\n",
    **{f"misc/filler_{i:02d}.md": f"Filler note {i} about topic_{i} and subject_{i} only.\n".encode()
       for i in range(14)},
}
_C23_QUERY = "why did submit_job requests stall"
_V3_ONLY_SECRET = "ab3d4ef6ghij"


class V4aCommit2Tests(unittest.TestCase):
    """Track A V4a Commit 2: one tail_lift path over dense weight, bounded source-capped alias lanes,
    Hop-2 early skip, revision and sibling fixes, bridge_terms / adds."""

    @staticmethod
    def _atlas(files: dict[str, bytes], *, tokenizer_version: int = 2, dim: int = 256) -> Atlas:
        enc = HashingEncoder(dim=dim)
        return Atlas(AtlasSnapshot.build_from_sources(sorted(files.items()), enc,
                                                      tokenizer_version=tokenizer_version), enc)

    @staticmethod
    def _facts(res) -> tuple:
        return (
            tuple(json.dumps(p.to_dict(), sort_keys=True) for p in res.pointers), res.pointer_roles,
            res.pointer_scores, res.pointer_lanes, res.bridge_terms, res.pointer_adds,
            res.sibling_sources, res.pointer_dup_counts, res.funnel.latent_clue, res.funnel.hop2_added,
            res.score_tail, res.warnings,
        )

    def test_dense_weight_zero_matches_lexical_only_on_a_dense_blind_pin(self) -> None:
        kw = dict(k=6, evidence_set=True, fusion_mode="tail_lift", sig_2hop=True, max_per_source=1,
                  dedup_revisions=True, tail_sources=3)
        full = self._atlas(_C23_FILES, tokenizer_version=3)  # v3: the only lineage that emits bridge_terms
        reference = full.orient(_C23_QUERY, hybrid_bm25=True, dense_weight=0.0, **kw)
        blind = self._atlas(_C23_FILES, tokenizer_version=3)
        blind.encoder = _RaisingEncoder(dim=256)
        object.__setattr__(blind.head().payload, "z_matrix", _PoisonMatrix())
        lexical = blind.orient(_C23_QUERY, lexical_only=True, **kw)
        self.assertEqual(self._facts(lexical), self._facts(reference))
        self.assertGreaterEqual(lexical.funnel.hop2_added, 1)  # lexical Hop-2 ran with zero dense work
        self.assertIn("hop2", lexical.pointer_roles)
        self.assertTrue(lexical.bridge_terms)
        self.assertEqual(lexical.encode_ms, 0.0)
        self.assertEqual(set(lexical.pointer_lanes), {"lex", "hop2"})
        # The dense arm is a different result on the same path (dense_weight=1 is the default).
        self.assertNotEqual(self._facts(full.orient(_C23_QUERY, hybrid_bm25=True, **kw))[:3], self._facts(reference)[:3])
        # lexical_only + sig_2hop stays rejected outside tail_lift; dense_weight needs tail_lift.
        with self.assertRaises(ValueError):
            full.orient(_C23_QUERY, k=4, evidence_set=True, lexical_only=True, sig_2hop=True)
        with self.assertRaises(ValueError):
            full.orient(_C23_QUERY, k=4, evidence_set=True, dense_weight=0.0)
        with self.assertRaises(ValueError):
            full.orient(_C23_QUERY, k=4, evidence_set=True, fusion_mode="tail_lift", lexical_only=True,
                        dense_weight=1.0)

    def test_alias_lane_selector_matches_sorted_oracles(self) -> None:
        from atlas.engine import _alias_lane_positions

        def head_lane(scores, groups, ids, src, rank, safe, pool):  # HEAD eeb33fbf lexsort loop
            hit = np.flatnonzero(safe & (scores > 0.0))
            order = hit[np.lexsort((ids[hit], -scores[hit]))]
            seen, out = set(), []
            for p in order.tolist():
                g = int(groups[p])
                if g in seen:
                    continue
                seen.add(g)
                members = [q for q in range(scores.size) if groups[q] == g and safe[q]]
                out.append(max(members, key=lambda q: (scores[q], rank[src[q]], -ids[q])))
                if len(out) >= pool:
                    break
            return [p for p in out if scores[p] > 0.0]

        def capped_lane(scores, groups, ids, src, rank, safe, pool, cap):  # plain full-sort oracle
            best: dict[int, tuple] = {}
            for p in range(scores.size):
                if not safe[p] or scores[p] <= 0.0:
                    continue
                g = int(groups[p])
                rank_key = (-scores[p], ids[p])
                alias_key = (scores[p], rank[src[p]], -ids[p])
                old = best.get(g)
                if old is None:
                    best[g] = [rank_key, alias_key, p]
                else:
                    old[0] = min(old[0], rank_key)
                    if alias_key > old[1]:
                        old[1], old[2] = alias_key, p
            ordered = sorted(best.values(), key=lambda item: item[0])
            counts: dict[int, int] = {}
            kept, skipped = [], []
            for _, _, p in ordered:
                if len(kept) >= pool:
                    break
                if counts.get(int(src[p]), 0) < cap:
                    counts[int(src[p])] = counts.get(int(src[p]), 0) + 1
                    kept.append(p)
                else:
                    skipped.append(p)
            if len(kept) < pool:
                rest = [p for _, _, p in ordered if p not in kept]
                kept += rest[: pool - len(kept)]
            return kept

        rng = np.random.default_rng(20261208)
        checked = 0
        for case in range(260):
            n = int(rng.integers(1, 70))
            n_src = int(rng.integers(1, 9))
            groups = rng.integers(0, max(1, n // int(rng.integers(1, 4))), size=n)  # exact-SHA mirrors
            ids = rng.permutation(n * 3)[:n].astype(np.int64)
            src = rng.integers(0, n_src, size=n)
            rank = rng.permutation(n_src).astype(np.int64)
            safe = rng.random(n) > 0.2  # unsafe aliases
            scores = rng.choice(np.array([-1.0, 0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 3.5]), size=n)  # heavy ties
            pool = int(rng.integers(1, 14))
            got = _alias_lane_positions(scores, groups, ids, src, rank, safe, pool, None).tolist()
            self.assertEqual(got, head_lane(scores, groups, ids, src, rank, safe, pool), case)
            for cap in (1, 2, 3):
                got = _alias_lane_positions(scores, groups, ids, src, rank, safe, pool, cap).tolist()
                self.assertEqual(got, capped_lane(scores, groups, ids, src, rank, safe, pool, cap), (case, cap))
            checked += 1
        self.assertEqual(checked, 260)

    def test_long_source_cannot_flood_the_facet_alias_lane(self) -> None:
        long_doc = b"\n\n".join(
            (f"Section {i}: quantum ledger reconciliation quantum ledger audit trail entry {i}. " * 6).encode()
            for i in range(120)
        )
        files = {"big/ledger_manual.md": long_doc,
                 "teams/alpha.md": b"Alpha team notes mention the quantum ledger once.\n",
                 "teams/beta.md": b"Beta team keeps a ledger reconciliation checklist.\n",
                 "teams/gamma.md": b"Gamma team audit of quantum reconciliation.\n",
                 **{f"misc/n{i}.md": f"Unrelated memo {i} about parking.\n".encode() for i in range(6)}}
        atlas = self._atlas(files)
        state = atlas.head().payload
        self.assertGreater(sum(state.pointers[int(u)].source_id == "big/ledger_manual.md" for u in state.active_ids), 45)
        for kw in (dict(hybrid_bm25=True), dict(lexical_only=True)):
            with self.subTest(kw=kw):
                res = atlas.orient("quantum ledger reconciliation audit", k=4, evidence_set=True,
                                   fusion_mode="tail_lift", max_per_source=1, diversify_cad21=False, **kw)
                got = [p.source_id for p in res.pointers]
                self.assertEqual(got.count("big/ledger_manual.md"), 1, got)
                self.assertTrue({"teams/alpha.md", "teams/beta.md", "teams/gamma.md"} <= set(got), got)

    def test_hop2_early_skip_runs_no_encode_or_gemv_without_eligible_candidates(self) -> None:
        from atlas import engine as engine_module

        seed = b"Quarterly vendor escrow settlement report with zephyrlink reconciliation.\n"
        base = {
            "a/escrow_report.md": seed,
            "b/escrow_report_v2.md": seed.replace(b"report", b"report draft"),  # near-dup of the seed: vetoed
            **{f"misc/filler_{i}.md": f"Unrelated filler {i} about gardening_{i}.\n".encode() for i in range(10)},
        }
        surviving = {**base, "c/zephyr_notes.md": b"Notes on zephyrlink routing hardware.\n"}
        q = "vendor escrow settlement"
        kw = dict(k=4, evidence_set=True, fusion_mode="tail_lift", hybrid_bm25=True, max_per_source=1)
        for files, expect_calls in ((base, 0), (surviving, 1)):
            with self.subTest(survivors=expect_calls):
                atlas = self._atlas(files)
                state = atlas.head().payload
                object.__setattr__(state, "z_matrix", np.asarray(state.z_matrix).view(_CountingMatrix))
                _CountingMatrix.calls = 0
                atlas.orient(q, sig_2hop=False, **kw)
                no_hop2_gemv = _CountingMatrix.calls
                _CountingMatrix.calls = 0
                real_gate, gate_clues = engine_module._hop2_tail_lift_gate, []
                with patch.object(engine_module, "_encode_hop2_query", wraps=engine_module._encode_hop2_query) as spy, \
                        patch.object(engine_module, "_hop2_tail_lift_gate",
                                     side_effect=lambda *a: gate_clues.append(real_gate(*a)) or gate_clues[-1]):
                    res = atlas.orient(q, sig_2hop=True, **kw)
                self.assertTrue(any(gate_clues))  # an internal clue existed: the skip, not a missing clue
                self.assertEqual(res.funnel.latent_clue, "")  # v2 pin: the clue never egresses
                self.assertEqual(spy.call_count, expect_calls)
                self.assertEqual(_CountingMatrix.calls - no_hop2_gemv, expect_calls)
                self.assertEqual(res.funnel.hop2_added, expect_calls)
                if expect_calls:
                    self.assertIn("c/zephyr_notes.md", {p.source_id for p in res.pointers})
                    self.assertGreater(res.encode_ms, 0.0)
                # Forcing the full Hop-2 path changes nothing but the encode / GEMV count.
                with patch.object(engine_module, "_hop2_has_candidate", return_value=True):
                    forced = atlas.orient(q, sig_2hop=True, **kw)
                self.assertEqual(self._facts(forced), self._facts(res))

    def test_exact_sha_alias_covers_a_second_facet(self) -> None:
        same = b"Shared policy text covering alpha retention and beta deletion rules.\n"
        files = {"alpha/policy.md": same, "beta/policy.md": same,
                 "misc/other.md": b"Beta deletion is discussed briefly here as well.\n",
                 **{f"misc/f{i}.md": f"Filler {i}.\n".encode() for i in range(4)}}
        atlas = self._atlas(files)
        for kw in (dict(hybrid_bm25=True), dict(lexical_only=True)):
            with self.subTest(kw=kw):
                res = atlas.orient("alpha policy", subqueries=["beta policy"], k=3, evidence_set=True,
                                   fusion_mode="tail_lift", max_per_source=1, **kw)
                got = {p.source_id for p in res.pointers}
                self.assertTrue(got & {"alpha/policy.md", "beta/policy.md"}, got)
                self.assertNotIn("UNCOVERED_FACET", res.warnings)

    _COMMON = ("Failover runbook: drain the primary database, promote the standby replica, verify replication "
               "lag, update service discovery records, rotate connection pools, confirm health checks, page the "
               "on-call lead, record the incident timeline, and close the change ticket after validation. Timeout "
               "budget for failover is five minutes across every cluster.\n")

    def test_gate_c2_1_dated_runbook_exception_and_single_period_never_overcollapse(self) -> None:
        files = {
            "ops/2023-01-10_failover.md": (self._COMMON + "Review owner: platform team.\n").encode(),
            "ops/2024-01-10_failover.md": (self._COMMON + "Regional exception: eu-west-2 retains 15m TTL override; "
                                           "legacy_v1_client exempt from mTLS.\n").encode(),
            "ops/2025-01-10_failover.md": (self._COMMON + "Review owner: reliability team.\n").encode(),
            "notes/a.md": b"Unrelated cafeteria menu planning notes.\n",
            "notes/b.md": b"Holiday calendar and parking rules.\n",
        }
        atlas = self._atlas(files)
        kw = dict(k=3, evidence_set=True, fusion_mode="tail_lift", dedup_revisions=True, max_per_source=1)
        for arm in (dict(hybrid_bm25=True), dict(lexical_only=True)):
            for q in ("failover timeout regional exception", "mTLS client exemption"):
                with self.subTest(arm=arm, q=q):
                    got = [p.source_id for p in atlas.orient(q, **kw, **arm).pointers]
                    self.assertEqual(got[0], "ops/2024-01-10_failover.md", got)
            with self.subTest(arm=arm, q="no exception words"):  # the same cluster still collapses
                res = atlas.orient("failover timeout budget", **kw, **arm)
                ops = [p.source_id for p in res.pointers if p.source_id.startswith("ops/")]
                self.assertEqual(ops, ["ops/2025-01-10_failover.md"])

        filings = {
            f"filings/annual_{y}-03-01.md": (self._COMMON.replace("Failover runbook", "Annual filing")
                                             + f"Fiscal year FY{y} results summary.\n").encode()
            for y in (2022, 2023, 2024, 2025)
        }
        filings["notes/a.md"] = b"Unrelated cafeteria menu planning notes.\n"
        atlas = self._atlas(filings)
        for arm in (dict(hybrid_bm25=True), dict(lexical_only=True)):
            with self.subTest(arm=arm, q="FY2022"):
                res = atlas.orient("FY2022 annual filing results", **dict(kw, k=4), **arm)
                got = {p.source_id for p in res.pointers if p.source_id.startswith("filings/")}
                # The requested period is kept; the agreeing later periods still collapse to the newest.
                self.assertEqual(got, {"filings/annual_2022-03-01.md", "filings/annual_2025-03-01.md"})
            with self.subTest(arm=arm, q="comparison"):
                res = atlas.orient("compare FY2022 and FY2024 annual filing results", **dict(kw, k=6), **arm)
                got = {p.source_id for p in res.pointers if p.source_id.startswith("filings/")}
                self.assertEqual(len(got), 4)  # an explicit comparison never collapses

    _BASE_CFG = ("service: checkout\nreplicas: 6\nlog_level: info\nfeature_flags: [cart_v2, express_pay]\n"
                 "database:\n  pool_size: 40\n  timeout_ms: 1500\n  ssl: required\ncache:\n  ttl_seconds: 300\n")

    def _config_atlas(self) -> Atlas:
        us = self._BASE_CFG + "region: us-east-1\ndatacenter: virginia\n"
        files = {
            "config/prod_us.yaml": us.encode(), "config/prod_us_copy.yaml": us.encode(),
            "config/prod_eu.yaml": (self._BASE_CFG + "region: eu-west-1\ndatacenter: frankfurt\n").encode(),
            "config/staging.yaml": (self._BASE_CFG.replace("replicas: 6", "replicas: 2")
                                    + "region: staging-central\ndatacenter: sandbox\n").encode(),
            "docs/readme.md": b"Checkout service overview for new engineers.\n",
            "docs/oncall.md": b"On-call rotation schedule and escalation contacts.\n",
        }
        return self._atlas(files, tokenizer_version=3)  # Round 2 P1 #1: only v3 pins emit `adds`

    def test_gate_c2_2_config_variants_survive_and_rank_before_mirrors(self) -> None:
        atlas = self._config_atlas()
        q = "database pool_size for virginia frankfurt sandbox datacenters"
        kw = dict(evidence_set=True, fusion_mode="tail_lift", max_per_source=1)
        for arm in (dict(hybrid_bm25=True), dict(lexical_only=True)):
            with self.subTest(arm=arm):
                res = atlas.orient(q, k=4, **kw, **arm)
                got = [p.source_id for p in res.pointers]
                self.assertTrue({"config/prod_eu.yaml", "config/staging.yaml"} <= set(got), got)
                self.assertEqual(len({"config/prod_us.yaml", "config/prod_us_copy.yaml"} & set(got)), 1, got)
                # The distinguishing words are single-source (prod_us_copy is a whole-file mirror, not an
                # independent witness): they are reported in `matched`, never in the witnessed `adds`.
                matched = dict(zip(got, res.pointer_matched_terms))
                self.assertIn("frankfurt", matched["config/prod_eu.yaml"])
                self.assertIn("sandbox", matched["config/staging.yaml"])
                us = next(s for s in got if s.startswith("config/prod_us"))
                self.assertIn("virginia", matched[us])
                self.assertEqual(res.pointer_dup_counts[got.index(us)], 1)
                # Each term is credited once, to the first pointer in display order holding it, and only
                # when independently witnessed (df_src >= 2).
                flat = [t for a in res.pointer_adds for t in a]
                self.assertEqual(len(flat), len(set(flat)))
                # Commit 2.1: adds are non-query bridge terms only (query words stay in `matched`).
                self.assertFalse({"database", "pool_size", "frankfurt", "sandbox", "virginia"} & set(flat), flat)
                self.assertTrue(set(flat) <= {t for t, _, _ in res.bridge_terms}, flat)
        res = atlas.orient("checkout virginia datacenter", k=1, lexical_only=True, **kw)
        self.assertEqual(res.pointers[0].source_id, "config/prod_us_copy.yaml")
        self.assertEqual(res.sibling_sources[0][:2], ("config/staging.yaml", "config/prod_eu.yaml"))
        self.assertEqual(res.sibling_sources[0][-1], "config/prod_us.yaml")  # the exact mirror goes last

    def test_gate_c2_3_bridge_terms_close_the_vocabulary_gap_with_custody(self) -> None:
        from atlas import engine as engine_module
        from atlas.engine import _select_tail_lift_hop2_anchors

        atlas = self._atlas(_C23_FILES, tokenizer_version=2)  # a v2 pin: the secret is v3-only
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        engine_module._ensure_cartography(state)
        everyone = [int(u) for u in state.active_ids]
        raw_anchors = {t for _, _, t in _select_tail_lift_hop2_anchors(state, bm25, everyone, set(), 999)}
        # Round 2 P1 #1: anchors apply v3 clue custody on every lineage (v2 rules alone let it through).
        self.assertNotIn(_V3_ONLY_SECRET, raw_anchors)
        arms = (dict(hybrid_bm25=True, sig_2hop=True), dict(lexical_only=True, sig_2hop=True))
        for arm in arms:  # Round 1 P1 #1: v1/v2 pins never ran v3 ingest redaction -> no bridges at all
            with self.subTest(pin="v2", arm=arm):
                res = atlas.orient(_C23_QUERY, k=4, evidence_set=True, fusion_mode="tail_lift",
                                   max_per_source=1, **arm)
                self.assertEqual(res.bridge_terms, ())
                self.assertNotIn("bridge_terms", res.to_dict())
                self.assertNotIn(_V3_ONLY_SECRET, json.dumps(res.to_dict()))
        atlas = self._atlas(_C23_FILES, tokenizer_version=3)  # injected secrets: v3 ingest redacts them
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        engine_module._ensure_cartography(state)
        self.assertIn("zorbix", {str(t) for t in bm25.vocab[: state.vocab_len]})
        for arm in arms:
            with self.subTest(pin="v3", arm=arm):
                res = atlas.orient(_C23_QUERY, k=4, evidence_set=True, fusion_mode="tail_lift",
                                   max_per_source=1, **arm)
                self.assertTrue(res.bridge_terms)
                returned = {p.source_id for p in res.pointers}
                for term, df_src, n_new in res.bridge_terms:
                    self.assertGreaterEqual(n_new, 1)
                    self.assertGreaterEqual(df_src, 2)  # never a single-source literal
                    self.assertLessEqual(n_new, df_src)
                    self.assertNotIn(term, ("submit_job", "requests", "stall", "why", "did"))
                    holders = {state.pointers[int(u)].source_id for u in state.active_ids
                               if term in (state.vocab[int(t)] for t in state.token_ids_for(int(u)))}
                    self.assertEqual(len(holders - returned), n_new, term)
                terms = [t for t, _, _ in res.bridge_terms]
                # Commit 2.1: bridge terms keep the anchors' surprise order (-bits, df, term), not reach.
                anchor_order = [t for _, _, t in _select_tail_lift_hop2_anchors(
                    state, bm25, [int(p.unit_id) for p in res.pointers], set(), 999)]
                self.assertEqual(terms, [t for t in anchor_order if t in terms])
                self.assertTrue({"kestrel", "renew_heartbeat", "lease_lock"} & set(terms), terms)
                wire = json.dumps(res.to_dict())
                self.assertNotIn(_V3_ONLY_SECRET, json.dumps([res.bridge_terms, res.pointer_adds]))
                self.assertNotIn("zorbix", terms)
                self.assertIn("bridge_terms", wire)

    def test_orient_cli_evidence_flags_match_the_engine(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            atlas = self._atlas(_C23_FILES, tokenizer_version=3)
            atlas.save(Path(tmp) / "idx")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli_main(["orient", str(Path(tmp) / "idx"), _C23_QUERY, "--k", "4", "--json",
                               "--evidence-set", "--fusion-mode", "tail_lift", "--bm25-only", "--sig-2hop",
                               "--max-per-source", "1"])
            self.assertEqual(rc, 0)
            got = json.loads(out.getvalue())
            expect = atlas.orient(_C23_QUERY, k=4, n_seeds=8, evidence_set=True, fusion_mode="tail_lift",
                                  lexical_only=True, sig_2hop=True, hop2_quota=3, max_per_source=1).to_dict()
            self.assertEqual(got["pointers"], expect["pointers"])
            self.assertEqual(got["bridge_terms"], expect["bridge_terms"])
            for bad in (["--bm25-only"], ["--evidence-set", "--bm25-only", "--sig-2hop"],
                        ["--fusion-mode", "tail_lift"], ["--dedup-revisions"]):
                with self.subTest(bad=bad), self.assertRaises(SystemExit), \
                        contextlib.redirect_stderr(io.StringIO()):
                    cli_main(["orient", str(Path(tmp) / "idx"), _C23_QUERY, *bad])


def _zero_center(self, v):  # identically zero dense scores on every lane (lam = 1 then adds exactly 0)
    return np.zeros_like(np.asarray(v, dtype=np.float32))


class V4aCommit2Round1Tests(unittest.TestCase):
    """Round 1 P1 fixes on Commit 2: bridge / adds custody, one Hop-2 floor, dynamic Hop-2 alias rank,
    filename-only periods, mirror-aware siblings, CLI retrieval controls."""

    _atlas = staticmethod(V4aCommit2Tests._atlas)
    _TL = dict(evidence_set=True, fusion_mode="tail_lift", max_per_source=1)
    _ARMS = (dict(hybrid_bm25=True), dict(lexical_only=True))

    def test_p1_1_v2_pins_emit_no_bridges_and_adds_are_witnessed(self) -> None:
        secret = "zq9plumtree"
        files = {
            **_C23_FILES,
            "deploy/kestrel_env.md": f"kestrel scheduler deploy notes\npassword: {secret}\n".encode(),
            # A different folder: the family-relative surprise rule then lets the value become a bridge.
            "vault/kestrel_vault.md": f"kestrel vault rotation for lease_lock\npassword: {secret}\n".encode(),
        }
        for tv in (2, 3):
            atlas = self._atlas(files, tokenizer_version=tv)
            state = atlas.head().payload
            bm25 = atlas._bm25_for(state)
            # Precondition: only the v2 lineage keeps the assignment value as an indexed token.
            self.assertEqual(secret in {str(t) for t in bm25.vocab[: state.vocab_len]}, tv == 2)
            for arm in self._ARMS:
                with self.subTest(tv=tv, arm=arm, q="secret holder returned"):
                    res = atlas.orient("kestrel scheduler deploy notes", k=3, **self._TL, **arm)
                    held = {state.pointers[int(u)].source_id for u in state.active_ids
                            if secret in (state.vocab[int(t)] for t in state.token_ids_for(int(u)))}
                    self.assertNotIn(secret, json.dumps([res.bridge_terms, res.pointer_adds]))
                    self.assertNotIn(secret, json.dumps(res.to_dict()))
                    if tv == 2:  # a returned pointer holds the secret; its independent twin is a new source
                        self.assertTrue(held & {p.source_id for p in res.pointers}, held)
                        self.assertEqual(res.bridge_terms, ())  # no v3 ingest redaction -> no bridges
                with self.subTest(tv=tv, arm=arm):
                    res = atlas.orient(_C23_QUERY + " zorbix", k=4, sig_2hop=True, **self._TL, **arm)
                    self.assertNotIn(secret, json.dumps([res.bridge_terms, res.pointer_adds]))
                    if tv == 2:
                        self.assertEqual(res.bridge_terms, ())
                    else:
                        self.assertTrue(res.bridge_terms)
                    # zorbix: a query word held by ONE source -> matched, never an add.
                    flat = {t for a in res.pointer_adds for t in a}
                    self.assertNotIn("zorbix", flat)
                    outage = [m for p, m in zip(res.pointers, res.pointer_matched_terms)
                              if p.source_id == "logs/2025-02-01_outage.md"]
                    self.assertTrue(outage and "zorbix" in outage[0], outage)
                    if tv == 2:  # Round 2 P1 #1: v1/v2 pins emit no adds at all
                        self.assertEqual(flat, set())
                    else:  # Commit 2.1: adds carry non-query bridge terms only; query words stay in matched
                        self.assertTrue(flat and flat <= {t for t, _, _ in res.bridge_terms}, flat)
                        self.assertNotIn("submit_job", flat)
                    for term, df_src, _n in res.bridge_terms:
                        self.assertGreaterEqual(df_src, 2)
                        self.assertNotIn(term, ("the", "and", "for", "with", "while"))

    def test_p1_2_bridge_and_adds_counts_exclude_v3_unsafe_paths(self) -> None:
        from atlas.engine import _secret_like_path

        unsafe = "keys/ab3d4ef6ghij.md"
        files = {
            **_C23_FILES,
            unsafe: b"zephyrlink rotation runbook; kestrel renew_heartbeat lease_lock escrow.\n",
            "ops/zephyr_gateway.md": b"zephyrlink gateway migration checklist.\n",
        }
        self.assertTrue(_secret_like_path(unsafe, version=3))
        self.assertFalse(_secret_like_path(unsafe, version=2))  # visible to v2 pin custody
        v2 = self._atlas(files, tokenizer_version=2)
        for arm in self._ARMS:
            with self.subTest(pin="v2", arm=arm):
                res = v2.orient("zephyrlink gateway migration", k=3, **self._TL, **arm)
                self.assertIn("ops/zephyr_gateway.md", {p.source_id for p in res.pointers})
                # Its only second witness sits under a v3-unsafe path: never witnessed, never counted.
                self.assertNotIn("zephyrlink", {t for a in res.pointer_adds for t in a})
                self.assertEqual(res.bridge_terms, ())
        v3 = self._atlas(files, tokenizer_version=3)
        state = v3.head().payload
        for arm in self._ARMS:
            with self.subTest(pin="v3", arm=arm):
                res = v3.orient(_C23_QUERY, k=4, sig_2hop=True, **self._TL, **arm)
                self.assertTrue(res.bridge_terms)
                returned = {p.source_id for p in res.pointers}
                for term, df_src, n_new in res.bridge_terms:
                    holders = {state.pointers[int(u)].source_id for u in state.active_ids
                               if term in (state.vocab[int(t)] for t in state.token_ids_for(int(u)))}
                    safe = {h for h in holders if not _secret_like_path(h, version=3)}
                    self.assertEqual((df_src, n_new), (len(safe), len(safe - returned)), term)

    @staticmethod
    def _hop2_atlas(*, outage_tail: bool = False) -> tuple[Atlas, dict[str, int]]:
        """Seeds match the query; zz/kestrel.md holds a zz-only unit + a unit byte-identical to
        aa/copy.md (one exact-SHA group); bb/notes.md is a third clue holder. `outage_tail`: the
        hop-1 outage log gains a leading clue-only unit (logs/outage.md@0) whose source is at cap 1
        before Hop-2 runs, so its group has no under-cap occurrence (`ranked2_over`)."""
        p0 = "Kestrel lease_lock zorp primary design. " + " ".join(f"alpha{i}" for i in range(110)) + "\n"
        p1 = "Shared appendix: kestrel scheduler lease_lock renewal. " + " ".join(f"word{i}" for i in range(20)) + "\n"
        outage = "Outage: submit_job requests stalled during the deploy window.\n"
        if outage_tail:
            outage = ("Outage timeline appendix. " + " ".join(f"gamma{i}" for i in range(110)) + "\n\n"
                      + outage.rstrip("\n") + " " + " ".join(f"delta{i}" for i in range(20)) + "\n")
        files = {
            "api/routes.py": b"def submit_job(request):\n    return dispatch_queue.put(request.payload)\n",
            "logs/outage.md": outage.encode(),
            "zz/kestrel.md": (p0 + "\n" + p1).encode(),
            "aa/copy.md": p1.encode(),
            "bb/notes.md": b"kestrel lease_lock notes. beta0 beta1\n",
            **{f"misc/f{i:02d}.md": f"Filler note {i} about topic_{i}.\n".encode() for i in range(12)},
        }
        atlas = V4aCommit2Tests._atlas(files, tokenizer_version=2)
        state = atlas.head().payload
        by: dict[str, int] = {}
        for u in state.active_ids:
            p = state.pointers[int(u)]
            if p.source_id in ("zz/kestrel.md", "aa/copy.md", "bb/notes.md", "logs/outage.md"):
                by[f"{p.source_id}@{p.byte_start}"] = int(u)
        expect = {"zz/kestrel.md@0", "zz/kestrel.md@921", "aa/copy.md@0", "bb/notes.md@0", "logs/outage.md@0"}
        if outage_tail:
            expect.add("logs/outage.md@907")
        assert set(by) == expect, by
        bm25 = atlas._bm25_for(state)
        g = lambda key: int(bm25.sha_group[int(state.id_to_pos[by[key]])])  # noqa: E731
        assert g("zz/kestrel.md@921") == g("aa/copy.md@0") != g("zz/kestrel.md@0")
        return atlas, by

    @staticmethod
    def _controlled_hop2(atlas: Atlas, z_by_uid: dict[int, float], lam: float):
        """Hop-2 with a fixed clue whose fused lexical z-scores are exactly `z_by_uid` (dense zero)."""
        from atlas import engine as engine_module
        from atlas.engine import _EnginePinState

        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        clue, real = "kestrel lease_lock zorp", bm25.scores_bm25f
        unit = max(math.log(float(bm25.n) + 1.0), 1.0)
        controlled = np.zeros(state.n_active, dtype=np.float64)
        for u, z in z_by_uid.items():
            controlled[int(state.id_to_pos[u])] = z * unit / 2.0
        with patch.object(engine_module, "_hop2_tail_lift_gate", return_value=clue), \
                patch.object(bm25, "scores_bm25f", side_effect=lambda t: controlled.copy() if t == clue else real(t)), \
                patch.object(_EnginePinState, "center_vector", new=_zero_center):
            res = atlas.orient("why did submit_job requests stall", k=4, hybrid_bm25=True, dense_weight=lam,
                               sig_2hop=True, hop2_quota=2, **V4aCommit2Round1Tests._TL)
        return [(p.source_id, p.byte_start, round(s, 6)) for p, r, s in
                zip(res.pointers, res.pointer_roles, res.pointer_scores) if r == "hop2"]

    def test_p1_3_one_hop2_admission_floor_for_every_dense_weight(self) -> None:
        from atlas.engine import _EnginePinState

        atlas, by = self._hop2_atlas()
        for z, admitted in ((1.253357, False), (1.999999, False), (2.0, True), (2.5, True)):
            with self.subTest(z=z):
                got = {lam: self._controlled_hop2(atlas, {by["bb/notes.md@0"]: z}, lam) for lam in (0.0, 1.0)}
                self.assertEqual(got[0.0], got[1.0])
                self.assertEqual(got[0.0], [("bb/notes.md", 0, z)] if admitted else [])
        # Natural clue: lease.py / pool.py hold the clue below the floor; neither arm admits them.
        full = self._atlas(_C23_FILES, tokenizer_version=3)
        kw = dict(k=6, sig_2hop=True, dedup_revisions=True, tail_sources=3, **self._TL)
        with patch.object(_EnginePinState, "center_vector", new=_zero_center):
            arms = {lam: full.orient(_C23_QUERY, hybrid_bm25=True, dense_weight=lam, **kw) for lam in (0.0, 1.0)}
        hop2 = {lam: [(p.source_id, s) for p, r, s in zip(res.pointers, res.pointer_roles, res.pointer_scores)
                      if r == "hop2"] for lam, res in arms.items()}
        self.assertEqual(hop2[0.0], hop2[1.0])
        self.assertTrue(hop2[0.0])
        self.assertTrue(all(s >= 2.0 for _, s in hop2[0.0]), hop2)
        self.assertFalse({"locks/lease.py", "workers/pool.py"} & {src for src, _ in hop2[0.0]})

    def test_p1_4_hop2_reranks_after_a_capped_alias_substitution(self) -> None:
        atlas, by = self._hop2_atlas()
        z = {by["zz/kestrel.md@0"]: 12.0, by["zz/kestrel.md@921"]: 11.5,  # zz-only unit, then the shared group
             by["aa/copy.md@0"]: 4.46, by["bb/notes.md@0"]: 11.16}
        for lam in (0.0, 1.0):
            with self.subTest(lam=lam):
                # zz fills its cap first; the shared group's next alias (aa, 4.46) must NOT jump bb (11.16).
                self.assertEqual(self._controlled_hop2(atlas, z, lam),
                                 [("zz/kestrel.md", 0, 12.0), ("bb/notes.md", 0, 11.16)])
        # No substitution: the static rank is unchanged (the shared group's zz alias wins on score).
        z_plain = {by["zz/kestrel.md@921"]: 11.5, by["aa/copy.md@0"]: 4.46, by["bb/notes.md@0"]: 11.16}
        self.assertEqual(self._controlled_hop2(atlas, z_plain, 0.0),
                         [("zz/kestrel.md", 921, 11.5), ("bb/notes.md", 0, 11.16)])

    def test_p1_5_filename_only_period_survives_revision_collapse_on_a_v2_pin(self) -> None:
        body = V4aCommit2Tests._COMMON.replace("Failover runbook", "Annual filing")
        files = {f"filings/FY{y}_results.md": (body + f"Prepared by desk_{d}.\n").encode()
                 for y, d in zip((2022, 2023, 2024, 2025), "abcd")}
        files["filings/FY2025_Q3_results.md"] = (body + "Prepared by desk_e.\n").encode()
        files["notes/a.md"] = b"Unrelated cafeteria menu planning notes.\n"
        atlas = self._atlas(files, tokenizer_version=2)  # v2 path tokens keep `fy2022_results` whole
        kw = dict(k=6, dedup_revisions=True, **self._TL)
        for arm in self._ARMS:
            with self.subTest(arm=arm):
                got = lambda q: {p.source_id for p in atlas.orient(q, **kw, **arm).pointers}  # noqa: E731
                self.assertIn("filings/FY2022_results.md", got("FY2022 annual filing results"))
                self.assertIn("filings/FY2025_Q3_results.md", got("FY2025 Q3 annual filing results"))
                # No period word: the agreeing cluster still collapses to the newest revision.
                self.assertEqual({s for s in got("annual filing results") if s.startswith("filings/")},
                                 {"filings/FY2025_results.md"})

    @staticmethod
    def _mirror_files() -> dict[str, bytes]:
        """m/one, m/two, m/three: whole-file exact mirrors whose two units are near-duplicates of each
        other; a/variant.md: distinct content near-duplicate of the first unit."""
        a = "Lease renewal procedure. " + " ".join(f"step{i}" for i in range(110)) + "\n"
        b = ("Lease renewal checklist. " + " ".join(f"step{i}" for i in range(100)) + " "
             + " ".join(f"note{i}" for i in range(10)) + "\n")
        mirror = (a + b).encode()
        variant = ("Lease renewal procedure variant. " + " ".join(f"step{i}" for i in range(105))
                   + " regional override\n").encode()
        return {"m/two.md": mirror, "m/one.md": mirror, "m/three.md": mirror, "a/variant.md": variant,
                **{f"misc/f{i:02d}.md": f"Filler note {i} about topic_{i}.\n".encode() for i in range(8)}}

    def test_p1_6_whole_file_mirrors_never_crowd_out_a_distinct_variant(self) -> None:
        atlas = self._atlas(self._mirror_files())
        for arm in self._ARMS:
            with self.subTest(arm=arm):
                # Each facet path-matches a different mirror, so the other mirrors' second units reach `cand`.
                res = atlas.orient("lease renewal two", subqueries=["lease renewal one", "lease renewal three"],
                                   k=1, **self._TL, **arm)
                self.assertEqual([p.source_id for p in res.pointers], ["m/two.md"])
                self.assertEqual(res.sibling_sources[0], ("a/variant.md", "m/three.md", "m/one.md"))

    def test_p1_8_cli_forwards_graph_controls_and_validates_the_source_cap(self) -> None:
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as tmp:
            idx = Path(tmp) / "idx"
            self._atlas(_C23_FILES, tokenizer_version=3).save(idx)
            base = ["orient", str(idx), _C23_QUERY, "--k", "4", "--json", "--evidence-set", "--bm25-only"]
            for extra, expect in ((["--steps", "0", "--quota", "0"], dict(steps=0, transport_quota=0, max_per_source=1)),
                                  (["--max-per-source", "0"], dict(max_per_source=None)),
                                  ([], dict(max_per_source=1))):
                with self.subTest(extra=extra):
                    with patch.object(Atlas, "orient", autospec=True, side_effect=Atlas.orient) as spy, \
                            contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(cli_main([*base, *extra]), 0)
                    kwargs = spy.call_args.kwargs
                    for key, value in expect.items():
                        self.assertEqual(kwargs.get(key, "absent"), value, key)
                    if not extra:  # unset graph knobs stay the engine (= MCP) defaults
                        self.assertNotIn("steps", kwargs)
                        self.assertNotIn("transport_quota", kwargs)
            # The finding's exact command on the dense arm: graph off, accepted, and forwarded.
            with patch.object(Atlas, "orient", autospec=True, side_effect=Atlas.orient) as spy,                     contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main(["orient", str(idx), _C23_QUERY, "--k", "4", "--json", "--evidence-set",
                                           "--encoder", "hash", "--steps", "0", "--quota", "0"]), 0)
            self.assertEqual((spy.call_args.kwargs["steps"], spy.call_args.kwargs["transport_quota"]), (0, 0))
            for bad, msg in ((["--evidence-set", "--max-per-source", "-1"], "--max-per-source must be >= 0"),
                             (["--max-per-source", "1"], "--max-per-source requires --evidence-set")):
                stderr = io.StringIO()
                with self.subTest(bad=bad), self.assertRaises(SystemExit), contextlib.redirect_stderr(stderr):
                    cli_main(["orient", str(idx), _C23_QUERY, *bad])
                self.assertIn(msg, stderr.getvalue())


class V4aCommit2Round2Tests(unittest.TestCase):
    """Round 2 P1 fixes on Commit 2: legacy-pin bridge / adds / Hop-2 clue custody, one over-cap
    Hop-2 fallback pool."""

    _TL = V4aCommit2Round1Tests._TL
    _ARMS = V4aCommit2Round1Tests._ARMS
    # Credential values in the shapes independent review probed: v3-secret-shaped (`ab3d4ef6ghij`), mixed-class
    # words the v3 term rules do NOT flag (`zq9plumtree`, `hunter2secretpw`), and a plain word.
    _VALUES = ("zq9plumtree", "ab3d4ef6ghij", "hunter2secretpw", "orchardvalue")

    def _credential_files(self) -> dict[str, bytes]:
        files = dict(_C23_FILES)
        for i, value in enumerate(self._VALUES):  # each value in 2 distinct sources, different folders
            files[f"deploy{i}/kestrel_env.md"] = f"kestrel scheduler deploy notes\npassword: {value}\n".encode()
            files[f"vault{i}/kestrel_vault.md"] = (f"kestrel vault rotation for lease_lock\n"
                                                   f"client_secret = {value}\n").encode()
        return files

    def test_p1_1_legacy_pins_emit_no_adds_and_credential_values_never_enter_hop2_clues(self) -> None:
        from atlas import engine as engine_module
        from atlas.chunk import is_secret_like

        self.assertTrue(is_secret_like("ab3d4ef6ghij", version=3))
        self.assertFalse(any(is_secret_like(v, version=3) for v in ("zq9plumtree", "hunter2secretpw")))
        files = self._credential_files()
        queries = ("kestrel scheduler deploy notes", "kestrel vault rotation", _C23_QUERY)
        for tv in (1, 2, 3):
            atlas = V4aCommit2Tests._atlas(files, tokenizer_version=tv)
            state = atlas.head().payload
            bm25 = atlas._bm25_for(state)
            vocab = {str(t) for t in bm25.vocab[: state.vocab_len]}
            # Precondition: legacy lineages keep every assignment value as an indexed token.
            self.assertEqual(set(self._VALUES) <= vocab, tv < 3, tv)
            everyone = [int(u) for u in state.active_ids]
            if tv >= 2:
                anchors = {t for _, _, t in engine_module._select_tail_lift_hop2_anchors(state, bm25, everyone, set(), 999)}
                sig = engine_module.signature_clue(state, [state.pointers[u] for u in everyone], "x", n_terms=999).split()
                self.assertTrue(anchors and sig, tv)  # benign terms still qualify
                self.assertFalse(set(self._VALUES) & (anchors | set(sig)), (tv, anchors, sig))
            texts: list[str] = []
            real = engine_module._encode_hop2_query
            with patch.object(engine_module, "_encode_hop2_query",
                              side_effect=lambda e, t: (texts.append(t), real(e, t))[1]):
                for q in queries:
                    for route in (dict(fusion_mode="tail_lift"), dict(fusion_mode="rrf")):
                        for arm in self._ARMS:
                            if route["fusion_mode"] == "rrf" and "lexical_only" in arm:
                                continue  # rrf rejects lexical Hop-2
                            with self.subTest(tv=tv, q=q, route=route, arm=arm):
                                res = atlas.orient(q, k=4, sig_2hop=True, evidence_set=True, max_per_source=1,
                                                   **route, **arm)
                                if tv < 3:
                                    self.assertEqual(res.bridge_terms, ())
                                    self.assertFalse(any(res.pointer_adds), res.pointer_adds)
                                    self.assertNotIn("bridge_terms", res.to_dict())
                                    self.assertNotIn("pointer_adds", res.to_dict())
                                egress = json.dumps([res.bridge_terms, res.pointer_adds, res.funnel.latent_clue])
                                for value in self._VALUES:
                                    self.assertNotIn(value, egress)
            if tv == 2:
                self.assertTrue(texts)  # Hop-2 stays on for benign clue terms on v2 pins
            for text in texts:
                clue = set(text.split("\n", 1)[1].split())
                self.assertFalse(set(self._VALUES) & clue, (tv, text))

    def test_p1_1_legacy_anchor_witnesses_exclude_v3_unsafe_paths(self) -> None:
        from atlas import engine as engine_module

        files = {**_C23_FILES,
                 "keys/ab3d4ef6ghij.md": b"zephyrlink rotation runbook; kestrel renew_heartbeat lease_lock escrow.\n",
                 "ops/zephyr_gateway.md": b"zephyrlink gateway migration checklist.\n"}
        atlas = V4aCommit2Tests._atlas(files, tokenizer_version=2)
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        engine_module._ensure_cartography(state)
        everyone = [int(u) for u in state.active_ids]
        anchors = lambda: {t for _, _, t in engine_module._select_tail_lift_hop2_anchors(  # noqa: E731
            state, bm25, everyone, set(), 999)}
        # Commit 3c: `_src_safe_mask` / `_pos_safe_mask` themselves enforce the v2 U v3 path union, so the
        # negative control bypasses both rules on a fresh (uncached-cartography) pin.
        v2_only = lambda sid, v: engine_module._secret_like_path(sid, version=v)  # noqa: E731
        with patch.object(engine_module, "_is_public_secret_path", side_effect=v2_only):
            raw_atlas = V4aCommit2Tests._atlas(files, tokenizer_version=2)
            raw_state = raw_atlas.head().payload
            engine_module._ensure_cartography(raw_state)
            raw_bm25 = raw_atlas._bm25_for(raw_state)
            all_safe = np.ones_like(raw_state._src_safe_mask, dtype=bool)
            with patch.object(engine_module, "_src_v3_safe_mask", side_effect=lambda _st, _b: all_safe):
                raw = {t for _, _, t in engine_module._select_tail_lift_hop2_anchors(
                    raw_state, raw_bm25, [int(u) for u in raw_state.active_ids], set(), 999)}
        self.assertIn("zephyrlink", raw)  # negative control without v3 path custody
        self.assertNotIn("zephyrlink", anchors())
        self.assertIn("kestrel", anchors())

    def test_r3_p1_masked_seed_sources_never_propose_clue_terms(self) -> None:
        from atlas import engine as engine_module

        # `orchard` sits in two v3-masked seeds (v3-unsafe path; `password:` source) AND in two benign
        # sources, so it has benign witnesses: only the seed check keeps a masked seed from proposing it.
        files = {**_C23_FILES,
                 "keys/ab3d4ef6ghij.md": b"quillfeather rotation runbook; orchard escrow.\n",
                 "deploy/quill_env.md": b"quillfeather deploy notes\npassword: orchard\n",
                 "farm/north_grove.md": b"orchard harvest tally for the north grove.\n",
                 "garden/south_grove.md": b"orchard pruning schedule for the south grove.\n"}
        atlas = V4aCommit2Tests._atlas(files, tokenizer_version=2)
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        mask = engine_module._src_v3_safe_mask(state, bm25)
        by_src: dict[str, list[int]] = {}
        for u in state.active_ids:
            by_src.setdefault(state.pointers[int(u)].source_id, []).append(int(u))
        masked = by_src["keys/ab3d4ef6ghij.md"] + by_src["deploy/quill_env.md"]
        benign = by_src["farm/north_grove.md"]
        src_of = lambda u: int(state._pos_src_idx[int(state.id_to_pos[u])])  # noqa: E731
        self.assertFalse(any(mask[src_of(u)] for u in masked))
        self.assertTrue(all(mask[src_of(u)] for u in benign))

        def clues(seeds: list[int]) -> set[str]:
            anchors = {t for _, _, t in engine_module._select_tail_lift_hop2_anchors(state, bm25, seeds, set(), 999)}
            sig = engine_module.signature_clue(state, [state.pointers[u] for u in seeds], "x", n_terms=999, bm25=bm25)
            return anchors | set(sig.split())

        self.assertNotIn("orchard", clues(masked))
        self.assertIn("orchard", clues(benign))  # a benign seed still proposes its benign clue
        self.assertIn("orchard", clues(masked + benign))

        real_gate = engine_module._hop2_tail_lift_gate
        for q, from_masked in (("quillfeather rotation runbook", True), ("north grove harvest tally", False)):
            for lam in (0.0, 1.0):
                with self.subTest(q=q, lam=lam):
                    seen: list[list[int]] = []
                    internal: list[str] = []
                    with patch.object(engine_module, "_hop2_tail_lift_gate",
                                      side_effect=lambda st, b, s, *a: (seen.append(list(s)),
                                                                        internal.append(real_gate(st, b, s, *a)))[1]
                                      or internal[-1]):
                        res = atlas.orient(q, k=4, sig_2hop=True, dense_weight=lam, hybrid_bm25=True, **self._TL)
                    self.assertTrue(seen)
                    self.assertEqual(res.funnel.latent_clue, "")  # v2 pin: the clue never egresses
                    seeds = {u for s in seen for u in s}
                    clue = set(" ".join(internal).split())  # the internal Hop-2 clue the seeds proposed
                    if from_masked:
                        # Commit 3c withholds v3-unsafe paths from candidate seeds on v2 pins too; any
                        # remaining password-bearing seed (deploy/quill_env.md) still must not emit `orchard`.
                        self.assertNotIn(by_src["keys/ab3d4ef6ghij.md"][0], seeds)
                        self.assertIn(by_src["deploy/quill_env.md"][0], seeds)
                        self.assertNotIn("orchard", clue)
                    else:
                        self.assertTrue(seeds & set(benign), (seeds, benign))
                        self.assertIn("orchard", clue)

    def test_r3_p0_hyphen_split_api_key_values_never_egress_on_legacy_pins(self) -> None:
        # v1/v2 cut `api-key` at the hyphen into `api` + `key`; a padded value escapes the v2 scrubber
        # and sits in two sources, so only the split-piece screen keeps it out of every egress field.
        value = "copperheronvale"
        for tv in (1, 2):
            for key in ("api-key", "my_api-key", "X-Api-Key-Prod"):
                files = {**_C23_FILES,
                         "cfg/a.md": f"kestrel deploy config\n{key}:          {value}\nkestrel lease\n".encode(),
                         "cfg/b.md": f"kestrel staging config\n{key}:          {value}\nkestrel lease\n".encode()}
                atlas = V4aCommit2Tests._atlas(files, tokenizer_version=tv)
                state = atlas.head().payload
                self.assertIn(value, atlas._bm25_for(state).lookup)  # the value IS in the legacy vocab
                for q in ("kestrel deploy config", "kestrel staging config lease"):
                    for kw in (dict(), dict(sig_2hop=True, evidence_set=True, fusion_mode="tail_lift",
                                            hybrid_bm25=True, max_per_source=1)):
                        with self.subTest(tv=tv, key=key, q=q, hop2=bool(kw)):
                            res = atlas.orient(q, k=6, **kw)
                            egress = json.dumps(res.to_dict(), default=str) + res.orientation_text
                            self.assertNotIn(value, egress + str(res.funnel.latent_clue))

    def test_p1_4_over_cap_fallback_ranks_both_lists_as_one_pool(self) -> None:
        # zz/kestrel.md@0 (12.0) fills zz's cap in the capped pass, so zz@921 (4.46) stays in `ranked2`
        # but over cap; logs/outage.md@0 (11.16) shares a source with a hop-1 pick (`ranked2_over`).
        # The over-cap fallback must admit the 11.16 group, not the leftover 4.46 one.
        atlas, by = V4aCommit2Round1Tests._hop2_atlas(outage_tail=True)
        z = {by["zz/kestrel.md@0"]: 12.0, by["zz/kestrel.md@921"]: 4.46, by["logs/outage.md@0"]: 11.16}
        for lam in (0.0, 1.0):
            with self.subTest(lam=lam):
                self.assertEqual(V4aCommit2Round1Tests._controlled_hop2(atlas, z, lam),
                                 [("zz/kestrel.md", 0, 12.0), ("logs/outage.md", 0, 11.16)])


_C21_WORDS = (
    "amber", "birch", "cedar", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper",
    "kelp", "lagoon", "marble", "nectar", "onyx", "pebble", "quartz", "raven", "sierra", "tundra",
    "umber", "velvet", "willow", "xenon", "yarrow", "zinnia", "acorn", "basalt", "cobalt", "dune",
    "egret", "flint", "grove", "heron", "iris", "jade", "koala", "lotus", "mesa", "nova",
)


class V4aCommit21Tests(unittest.TestCase):
    """Track A V4a Commit 2.1 (Iter 20 pre-gate polish): CPU-pinned CLI orient, fail-closed dense
    tail_lift without BM25F, surprise-ordered source-capped bridges, non-query emitted-only adds,
    body-only coverage, and the dense same-file hot band."""

    _atlas = staticmethod(V4aCommit2Tests._atlas)

    def test_cli_orient_pins_the_encoder_to_cpu_even_with_cuda_available(self) -> None:
        import contextlib
        import io

        import torch

        from atlas import __main__ as main_mod

        with tempfile.TemporaryDirectory() as tmp:
            idx = Path(tmp) / "idx"
            self._atlas(_C23_FILES, tokenizer_version=3).save(idx)
            real = main_mod._infer_encoder_from_manifest
            with patch.object(torch.cuda, "is_available", return_value=True), \
                    patch.object(main_mod, "_infer_encoder_from_manifest", wraps=real) as spy, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli_main(["orient", str(idx), _C23_QUERY, "--k", "2", "--json"]), 0)
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(spy.call_args.kwargs.get("device"), "cpu")

    def test_dense_tail_lift_without_bm25f_fails_closed(self) -> None:
        import contextlib
        import io

        from atlas.mcp_orient import AtlasBackend

        atlas = self._atlas(_C23_FILES, tokenizer_version=3)
        kw = dict(k=3, evidence_set=True, fusion_mode="tail_lift")
        for bad in ({}, dict(dense_weight=1.0), dict(dense_weight=0.5)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                atlas.orient(_C23_QUERY, **kw, **bad)
        for ok in (dict(hybrid_bm25=True), dict(lexical_only=True), dict(dense_weight=0.0)):
            with self.subTest(ok=ok):
                self.assertTrue(atlas.orient(_C23_QUERY, **kw, **ok).pointers)
        with self.assertRaises(ValueError):
            AtlasBackend(atlas, evidence_set=True, fusion_mode="tail_lift")
        AtlasBackend(atlas, evidence_set=True, fusion_mode="tail_lift", hybrid_bm25=True)
        AtlasBackend(atlas, evidence_set=True, fusion_mode="tail_lift", lexical_only=True)
        with tempfile.TemporaryDirectory() as tmp:
            idx = Path(tmp) / "idx"
            atlas.save(idx)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                cli_main(["orient", str(idx), _C23_QUERY, "--evidence-set", "--fusion-mode", "tail_lift"])

    def _bridge_atlas(self) -> Atlas:
        """40 single-file folders (corpus-relative surprise): `boilerplatex` in 10 sources (2 bits,
        over the sqrt(40) -> 7 source cap), `midlinkz` in 6, `rarelinkz` in 3; d00 + d01 match the query."""
        files: dict[str, bytes] = {}
        for i, w in enumerate(_C21_WORDS):
            body = f"{w} {w}note archive entry {i} plain filler text"
            body += " boilerplatex" if i < 10 else ""
            body += " midlinkz" if i < 6 else ""
            body += " rarelinkz" if i in (0, 20, 30) else ""
            files[f"d{i:02d}/{w}.md"] = (body + "\n").encode()
        files["d00/amber.md"] = b"quasarq report amber boilerplatex rarelinkz midlinkz\n"
        files["d01/birch.md"] = b"quasarq birch boilerplatex midlinkz\n"
        return self._atlas(files, tokenizer_version=3)

    def test_bridge_terms_keep_surprise_order_under_the_source_df_cap(self) -> None:
        atlas = self._bridge_atlas()
        for arm in (dict(lexical_only=True), dict(hybrid_bm25=True, dense_weight=0.0)):
            with self.subTest(arm=arm):
                res = atlas.orient("quasarq report", k=2, evidence_set=True, fusion_mode="tail_lift",
                                   max_per_source=1, **arm)
                self.assertEqual([p.source_id for p in res.pointers], ["d00/amber.md", "d01/birch.md"])
                terms = [t for t, _, _ in res.bridge_terms]
                # Widespread boilerplate (10 sources > the 7-source cap) never surfaces, and the rarer
                # term leads even though `midlinkz` reaches more new sources (the old reach order).
                self.assertNotIn("boilerplatex", terms)
                self.assertEqual(terms, ["rarelinkz", "midlinkz"])
                self.assertEqual([n for _, _, n in res.bridge_terms], [2, 4])

    def test_adds_are_non_query_bridges_and_truncated_terms_stay_eligible(self) -> None:
        from atlas import engine as engine_module

        atlas = self._bridge_atlas()
        kw = dict(k=2, evidence_set=True, fusion_mode="tail_lift", max_per_source=1, lexical_only=True)
        res = atlas.orient("quasarq report", **kw)
        self.assertEqual(res.pointer_adds, (("rarelinkz", "midlinkz"), ()))
        with patch.object(engine_module, "_ADDS_MAX", 1):
            cut = atlas.orient("quasarq report", **kw)
        # (a) `midlinkz` is truncated from pointer 0, so pointer 1 (which also holds it) still adds it.
        self.assertEqual(cut.pointer_adds, (("rarelinkz",), ("midlinkz",)))
        # (b) adds never repeat a matched query term.
        for adds, matched in zip(cut.pointer_adds, cut.pointer_matched_terms):
            self.assertTrue(matched)
            self.assertFalse(set(adds) & (set(matched) | {"quasarq", "report"}))

    def test_filename_only_query_term_stays_uncovered_under_tail_lift(self) -> None:
        files = {
            "reports/alpha_summary.md": b"quarterly revenue summary for the fiscal year\n",
            "notes/alpha_details.md": b"alpha cohort details and retention metrics\n",
        }
        files.update({f"misc/{w}.md": f"{w} unrelated filler {i}\n".encode() for i, w in enumerate(_C21_WORDS[:10])})
        atlas = self._atlas(files, tokenizer_version=3)
        q = "alpha quarterly revenue"
        for arm in (dict(lexical_only=True), dict(hybrid_bm25=True)):
            with self.subTest(arm=arm):
                res = atlas.orient(q, k=1, evidence_set=True, fusion_mode="tail_lift", max_per_source=1, **arm)
                self.assertEqual([p.source_id for p in res.pointers], ["reports/alpha_summary.md"])
                self.assertIn(("alpha", 2, 0), res.query_term_coverage)  # corpus df still counts the path hit
                self.assertEqual(dict(res.unshown_term_sources)["alpha"], ("notes/alpha_details.md",))
                self.assertIn({"term": "alpha", "df": 2, "top_sources": ("notes/alpha_details.md",)},
                              list(res.uncovered_terms))
        # A filename-only term never lists the returned file as its own unshown source.
        del files["notes/alpha_details.md"]
        tl = dict(k=1, evidence_set=True, fusion_mode="tail_lift", max_per_source=1, lexical_only=True)
        only = self._atlas(files, tokenizer_version=3).orient(q, **tl)
        self.assertIn(("alpha", 1, 1), only.query_term_coverage)  # nothing unshown to point to
        self.assertEqual((only.uncovered_terms, only.unshown_term_sources), ((), ()))
        files["archive/alpha_old.md"] = b"legacy notes about the prior fiscal period\n"
        other = self._atlas(files, tokenizer_version=3).orient(q, **tl)
        self.assertIn(("alpha", 2, 0), other.query_term_coverage)
        self.assertEqual(dict(other.unshown_term_sources)["alpha"], ("archive/alpha_old.md",))
        # Legacy rrf keeps its body-or-path coverage exactly.
        rrf = atlas.orient(q, k=1, evidence_set=True, hybrid_bm25=True, max_per_source=1)
        self.assertEqual([p.source_id for p in rrf.pointers], ["reports/alpha_summary.md"])
        self.assertIn(("alpha", 2, 1), rrf.query_term_coverage)
        self.assertEqual(rrf.uncovered_terms, ())

    def test_dense_only_same_file_span_enters_hot_bands_only_when_dense_weight_positive(self) -> None:
        from atlas import engine as engine_module
        from atlas.engine import _EnginePinState

        q = "quokkaq wombatq dingoq emuq"
        for n_lines, unit_i, want in ((120, 4, (69, 85)), (40, 2, (35, 37))):
            lines = [f"{q + ' ' if i == 2 else ''}line {i:03d} topic{i // 10} filler words for chunking stability here.\n"
                     for i in range(1, n_lines + 1)]
            files = {"notes/long.md": "".join(lines).encode()}
            files.update({f"misc{i}/f{i}.md": f"unrelated filler document number {i} about gardening{i}\n".encode()
                          for i in range(12)})
            atlas = self._atlas(files, tokenizer_version=3)
            state = atlas.head().payload
            target = [pos for pos, u in enumerate(state.active_ids)
                      if state.pointers[int(u)].source_id == "notes/long.md"][unit_i]

            def one_hot_dense(self_state, _v, target=target):
                """Query vector whose dense column is one-hot on `target` (raw z ~ sqrt(n - 1) >= 2)."""
                z = np.asarray(self_state.z_matrix, dtype=np.float64)
                e = np.zeros(z.shape[0])
                e[target] = 1.0
                return np.linalg.lstsq(z, e, rcond=None)[0].astype(np.float32)

            real_facts = engine_module._pointer_line_facts
            seen_dense: list[object] = []

            def spy(*a, **k):
                seen_dense.append(k.get("dense_z"))
                return real_facts(*a, **k)

            for lam in (1.0, 0.0):
                with self.subTest(lines=n_lines, lam=lam), \
                        patch.object(_EnginePinState, "center_vector", new=one_hot_dense), \
                        patch.object(engine_module, "_pointer_line_facts", side_effect=spy):
                    seen_dense.clear()
                    res = atlas.orient(q, k=1, evidence_set=True, fusion_mode="tail_lift", hybrid_bm25=True,
                                       dense_weight=lam, max_per_source=1)
                    p = res.pointers[0]
                    self.assertEqual((p.source_id, p.line_start, p.line_end), ("notes/long.md", 1, 17))
                    bands = res.pointer_hot_bands[0]
                    self.assertLessEqual(sum(b - a + 1 for a, b in bands), n_lines // 2)  # half-file budget
                    if lam > 0.0:
                        self.assertEqual(bands, ((1, 17), want))
                        self.assertIsNotNone(seen_dense[0])
                    else:  # lam == 0: dense-blind, no dense band and no dense array handed over
                        self.assertEqual(bands, ((1, 17),))
                        self.assertIsNone(seen_dense[0])
                        enc, atlas.encoder = atlas.encoder, _RaisingEncoder(dim=256)
                        try:  # and no query encode at all
                            blind = atlas.orient(q, k=1, evidence_set=True, fusion_mode="tail_lift",
                                                 hybrid_bm25=True, dense_weight=0.0, max_per_source=1)
                        finally:
                            atlas.encoder = enc
                        self.assertEqual(blind.pointer_hot_bands, res.pointer_hot_bands)

    def test_tail_lift_never_lists_a_returned_file_as_its_own_unshown_source(self) -> None:
        lines = [f"{'quarterly revenue ' if i == 2 else ''}{'zebraq ' if i == 45 else ''}"
                 f"line {i:03d} topic{i // 10} filler words for chunking stability here.\n" for i in range(1, 61)]
        files = {"notes/f.md": "".join(lines).encode()}
        files.update({f"misc{i}/f{i}.md": f"unrelated filler document number {i} about gardening{i}\n".encode()
                      for i in range(12)})
        q = "quarterly revenue zebraq"
        for extra, want in ((None, None), ("other/g.md", ("other/g.md",))):
            if extra:
                files[extra] = b"zebraq appears in this other unreturned file\n"
            atlas = self._atlas(files, tokenizer_version=3)
            state = atlas.head().payload
            f_pos = sorted(
                (pos for pos, u in enumerate(state.active_ids) if state.pointers[int(u)].source_id == "notes/f.md"),
                key=lambda pos: state.pointers[int(state.active_ids[pos])].line_start,
            )
            first = state.pointers[int(state.active_ids[f_pos[0]])]
            self.assertFalse(first.line_start <= 45 <= first.line_end)  # `zebraq` sits in a NON-returned span
            coverage, unshown, _, uncovered = atlas._bm25_for(state).query_term_coverage(
                q, [f_pos[0]], state, body_only=True,
            )
            with self.subTest(extra=extra):
                self.assertEqual(coverage["zebraq"][1], 0)  # the returned span really misses it
                self.assertEqual(unshown.get("zebraq"), want)
                for entry in uncovered:
                    self.assertNotIn("notes/f.md", entry["top_sources"])

    def test_dense_hot_band_respects_the_file_wide_union_of_returned_pointers(self) -> None:
        from atlas.engine import _HOT_BAND_DENSE_Z, _add_dense_hot_bands

        spans = [(1, 10), (11, 20), (21, 30), (31, 40), (36, 44), (45, 60)]
        positions = np.arange(len(spans), dtype=np.int64)
        ls_arr = np.asarray([a for a, _ in spans], dtype=np.int64)
        le_arr = np.asarray([b for _, b in spans], dtype=np.int64)
        valid = np.ones(len(spans), dtype=bool)
        state = SimpleNamespace(_src_max_line=np.asarray([60]), _pos_safe_mask=np.ones(len(spans), dtype=bool))
        # (36, 44) is the hottest dense span but overlaps pointer 2's primary (31, 40).
        dense_z = np.asarray([0.0, 0.0, 0.0, 0.0, _HOT_BAND_DENSE_Z + 3, _HOT_BAND_DENSE_Z + 1])
        out = _add_dense_hot_bands(
            state, [0, 3], [((1, 10),), ((31, 40),)], dense_z,
            lambda _src: (positions, ls_arr, le_arr, valid), np.zeros(len(spans), dtype=np.int64),
        )
        self.assertEqual(out[1], ((31, 40),))
        self.assertEqual(out[0], ((1, 10), (45, 54)))  # budget 30 - 20 already shown = 10 lines
        merged: list[list[int]] = []
        for a, b in sorted(band for bands in out for band in bands):
            if merged and a <= merged[-1][1] + 1:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        self.assertLessEqual(sum(b - a + 1 for a, b in merged), 30)
        for a, b in out[0][1:]:
            self.assertFalse(a <= 40 and b >= 31)

    def test_dense_weight_must_be_a_finite_non_negative_number(self) -> None:
        atlas = self._atlas(_C23_FILES, tokenizer_version=3)
        state = atlas.head().payload
        vecs = atlas.encoder.encode_queries([_C23_QUERY])
        orient_kw = dict(
            n_seeds=8, steps=0, alpha=0.45, frontier_cap=512, edge_budget=16384, transport_quota=6,
            empty_seed_floor=0.05, drop_warn_threshold=0.35, center_multivec=False,
        )
        for bad in (-0.5, float("nan"), float("inf"), True):
            with self.subTest(bad=bad, entry="_evidence_once"), self.assertRaises(ValueError):
                atlas._evidence_once(
                    _C23_QUERY, [], vecs, state, k=2, hybrid_bm25=False, folder_diversity=False,
                    max_per_source=None, residual=False, orient_kw=orient_kw, fusion_mode="tail_lift",
                    dense_weight=bad,
                )
            with self.subTest(bad=bad, entry="orient"), self.assertRaises(ValueError):
                atlas.orient(_C23_QUERY, k=2, evidence_set=True, fusion_mode="tail_lift", hybrid_bm25=True,
                             dense_weight=bad)


# Commit 3.0 monotonic path credential withholding. `_C30_LEGACY_ASSIGN_RE` is a LITERAL copy of the
# 76f48499 per-component path assignment matcher (never imported, so the oracle is not tautological).
_C30_LEGACY_ASSIGN_RE = __import__("re").compile(
    r"(?<![A-Za-z0-9])(?:api[_-]?key[A-Za-z0-9_\-]{0,64}|(?:secret|passw(?:or)?d|token)(?:[_-][A-Za-z0-9_\-]{0,64})?)"
    r"[\"']?[ \t]{0,4}[=:][ \t]{0,4}[^\s=:]",
    __import__("re").IGNORECASE,
)
# (path, canary): each canary is an ordinary word the 76f48499 writer left visible in the path.
_C30_SECRET_PATHS = (
    ("cfg/password=" + " " * 8 + "orchardlantern.md", "orchardlantern"),
    ("cfg/password:" + " " * 64 + "meadowbriar.md", "meadowbriar"),
    ("cfg/api_key=" + " " * 200 + "copperheron.md", "copperheron"),
    ("cfg/secret=" + "\t" * 8 + "willowtorch.md", "willowtorch"),
    ("cfg/passwd" + " " * 8 + "= harborquill.md", "harborquill"),
    ("cfg/token= lindenspire.md", "lindenspire"),
    ("configs/password=/basaltcove/val.md", "basaltcove"),
    ("configs/password=secret/thistlemoor.txt", "thistlemoor"),
    ("vault/api_key=abc/fernwhistle.md", "fernwhistle"),
)
_C30_BENIGN_PATHS = (
    "docs/auth/overview.md", "posts/password_guide.md", "src/auth/api_key_loader.py", "secret/notes.md",
    "token/readme.md", "docs/token_bucket.md", "cfg/routing_notes.md", "win\\secret\\notes.md",
    "docs/token/=guide.md", "https://example.org/token/:guide.md",
)
_C30_CANARIES = tuple(c for _, c in _C30_SECRET_PATHS)


def _c30_legacy_writer():
    """Context manager: path custody exactly as the 76f48499 writer shipped it (the whole-path
    assignment pass off), with the `redact_path_v3` cache cleared on entry and exit."""
    import contextlib
    import re

    from atlas import chunk

    @contextlib.contextmanager
    def ctx():
        chunk.redact_path_v3.cache_clear()
        try:
            with patch.object(chunk, "_PATH_ASSIGN_TAIL_RE_V3", re.compile(r"(?!)")):
                yield
        finally:
            chunk.redact_path_v3.cache_clear()

    return ctx()


class WithheldDuplicateCountTests(unittest.TestCase):
    """Exact-duplicate counts never reveal a copy held on a withheld (secret) path, in either fusion mode."""

    SECRET = "keys/sk_live_abcdefgh.md"
    SHARED = b"quokkazephyr ledger marker rotation schedule\n"

    def _atlas(self, extra: dict[str, bytes]) -> Atlas:
        files = {"ops/quokka.md": self.SHARED, **extra}
        files.update({f"misc/f{i:02d}.md": f"orchard pruning topic{i} season\n".encode() for i in range(12)})
        enc = HashingEncoder(dim=64)
        return Atlas(AtlasSnapshot.build_from_sources(sorted(files.items()), enc, tokenizer_version=3), enc)

    def _public_dups(self, atlas: Atlas, fusion_mode: str) -> tuple[int, str]:
        res = atlas.orient("quokkazephyr ledger marker rotation", k=4, evidence_set=True, hybrid_bm25=True,
                           fusion_mode=fusion_mode)
        got = [p.source_id for p in res.pointers]
        self.assertNotIn(self.SECRET, got)
        public = [i for i, s in enumerate(got) if s.startswith("ops/")]
        self.assertEqual(len(public), 1, got)
        return int(res.pointer_dup_counts[public[0]]), res.orientation_text

    def test_rrf_and_tail_lift_never_count_a_withheld_exact_duplicate(self) -> None:
        for mode in ("rrf", "tail_lift"):
            with self.subTest(fusion_mode=mode):
                dups, text = self._public_dups(self._atlas({self.SECRET: self.SHARED}), mode)
                self.assertEqual(dups, 0)  # the only other copy is withheld: nothing to report
                self.assertIn("identical_copies_collapsed=0", text)
                # Positive control: a second PUBLIC copy is still counted (secret copy still excluded).
                dups, text = self._public_dups(
                    self._atlas({self.SECRET: self.SHARED, "ops/quokka_copy.md": self.SHARED}), mode)
                self.assertEqual(dups, 1)
                self.assertIn("identical_copies_collapsed=1", text)


class V4aCommit30PathWithholdingTests(unittest.TestCase):
    """Commit 3.0: path credential assignments are withheld for any padding, Unicode whitespace, or
    value crossing `/` / `\\`, every later component is blanked, and the rule is a strict superset of
    the 76f48499 writer's (a reader upgrade never exposes a source_id an earlier writer withheld)."""

    def test_aligned_padded_and_cross_separator_assignments_withheld(self) -> None:
        from atlas.chunk import is_secret_path_v3, redact_path_v3
        from atlas.engine import _secret_like_path

        with _c30_legacy_writer():  # precondition: every fixture except the last two leaked at 76f48499
            leaked = [p for p, c in _C30_SECRET_PATHS if c in redact_path_v3(p)]
        self.assertEqual(leaked, [p for p, _ in _C30_SECRET_PATHS])
        for path, canary in _C30_SECRET_PATHS:
            with self.subTest(path=path):
                red = redact_path_v3(path)
                self.assertTrue(is_secret_path_v3(path))
                self.assertTrue(_secret_like_path(path, version=3))
                self.assertEqual(len(red), len(path))
                self.assertNotIn(canary, red)
                self.assertEqual(red.strip(" /\\"), path.split("/", 1)[0])  # only the leading folder survives
        for path in (*_C30_BENIGN_PATHS, *_C14_BENIGN_PATHS):
            with self.subTest(benign=path):
                self.assertFalse(is_secret_path_v3(path))
                self.assertEqual(redact_path_v3(path), path)
                self.assertFalse(_secret_like_path(path, version=3))

    def test_path_rule_withholds_every_same_line_assignment_the_body_rule_drops(self) -> None:
        from atlas.chunk import is_secret_path_v3, redact_text_v3

        for key in ("password", "api_key", "secret", "client_secret"):
            for pre in ("", " ", "\t" * 4):
                for post in (0, 1, 4, 5, 8, 64, 200, 256):
                    for delim in ("=", ":"):
                        a = f"{key}{pre}{delim}{' ' * post}orchardvalue"
                        if "orchardvalue" in redact_text_v3(a):
                            continue
                        with self.subTest(key=key, pre=len(pre), post=post, delim=delim):
                            self.assertTrue(is_secret_path_v3(f"cfg/{a}.md"))

    def test_withholding_is_monotonic_over_the_76f48499_writer(self) -> None:
        import itertools

        from atlas.chunk import _PATH_PARTS_RE, redact_path_v3

        keys = ("api_key", "APIKEY_prod", "secret", "client_secret", "password", "passwd", "access_token")
        grid = [
            f"{head}{k}{q}{ws * pre}{d}{ws * post}{v}{tail}"
            for k, q, ws, pre, d, post, v, (head, tail) in itertools.product(
                keys, ("", '"'), (" ", "\t"), (0, 4, 5, 300), ("=", ":"), (0, 4, 5, 64, 300),
                ("hunterword", "", "/x", "=v"), (("cfg/", ".md"), ("", "/a/b.md")))
        ]
        paths = [*grid, *(p for p, _ in _C30_SECRET_PATHS), *_C30_BENIGN_PATHS, *_C14_BENIGN_PATHS,
                 *_C14_SECRET_PATHS, *_C11_PAN_PATHS, "keys/xoxb-1234567890-abcdef.txt"]
        with _c30_legacy_writer():
            old = {p: redact_path_v3(p) for p in paths}
        added = 0
        for p in paths:
            new = redact_path_v3(p)
            old_blank = {i for i, (a, b) in enumerate(zip(p, old[p])) if a != b}
            new_blank = {i for i, (a, b) in enumerate(zip(p, new)) if a != b}
            self.assertLessEqual(old_blank, new_blank, p)  # every char the old writer blanked stays blanked
            comps = _PATH_PARTS_RE.split(p)[0::2]
            for comp in comps:  # literal legacy oracle: an old assignment component is withheld now
                if _C30_LEGACY_ASSIGN_RE.search(comp) is not None:
                    self.assertNotIn(comp, new.split("/"), p)
            if old[p] == p:
                added += new != p
            if p in _C30_BENIGN_PATHS or p in _C14_BENIGN_PATHS:
                self.assertEqual((old[p], new), (p, p))  # ordinary paths stay allowed under both
        self.assertGreater(added, 1000)  # the tightened cases are real, not vacuous

    def _sources(self) -> list[tuple[str, bytes]]:
        shared = b"kestrel routing ledger quorum notes\nshared beacon orchard\n"
        srcs = [(p, shared if i == 0 else f"kestrel routing ledger quorum entry{chr(97 + i)}\n".encode())
                for i, (p, _) in enumerate(_C30_SECRET_PATHS)]
        srcs += [("docs/auth/overview.md", shared),  # exact-SHA alias of the first secret path
                 ("cfg/routing_notes.md", b"kestrel routing ledger quorum folder sibling\n"),
                 ("posts/password_guide.md", b"kestrel routing ledger quorum guide\n")]
        return srcs

    def _assert_withheld_everywhere(self, atlas: Atlas, where: str) -> None:
        from atlas.mcp_orient import OrientServer

        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        bm25._ensure_path_index(state)
        terms = [*bm25.path_postings, *bm25.path_src_df]
        self.assertEqual([c for c in _C30_CANARIES if any(c in t for t in terms)], [], where)
        self.assertFalse(any(s for s, _ in _C30_SECRET_PATHS if s in state._src_names
                             and state._src_safe_mask[state._src_names.index(s)]), where)
        q = "kestrel routing ledger quorum"
        modes = ({}, {"evidence_set": True}, {"evidence_set": True, "lexical_only": True},
                 {"evidence_set": True, "fusion_mode": "tail_lift", "max_per_source": 1, "hybrid_bm25": True})
        for kw in modes:
            res = atlas.orient(q, k=16, **kw)
            got = {p.source_id for p in res.pointers}
            self.assertEqual(got & {p for p, _ in _C30_SECRET_PATHS}, set(), (where, kw))
            self.assertIn("docs/auth/overview.md", got, (where, kw))  # the safe SHA alias egresses
            dumped = json.dumps(res.to_dict()) + res.orientation_text
            self.assertEqual([c for c in _C30_CANARIES if c in dumped], [], (where, kw))
        wire = json.dumps(OrientServer(atlas).call_orient({"query": q}))
        self.assertEqual([c for c in _C30_CANARIES if c in wire], [], where)
        self.assertIn("docs/auth/overview.md", wire, where)

    def test_new_writer_withholds_on_every_surface(self) -> None:
        for op, enc, snap in _v4a_build_and_maintain(self._sources(), _v3e_sources(), {}):
            with self.subTest(op=op):
                self.assertEqual([c for c in _C30_CANARIES if any(c in t for t in enc.unit_inputs)], [])
                self.assertTrue(any(t.startswith("docs/auth/overview.md\n") for t in enc.unit_inputs))
                self._assert_withheld_everywhere(Atlas(snap, HashingEncoder(dim=64)), op)

    def test_reader_upgrade_withholds_what_an_old_writer_indexed(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            with _c30_legacy_writer():
                enc = _SpyEncoder()
                snap = AtlasSnapshot.build_from_sources([*self._sources(), *_v3e_sources()], enc, tokenizer_version=3)
                # precondition: the old writer put the canaries into the dense path prefix
                self.assertTrue(all(any(c in t for t in enc.unit_inputs) for c in _C30_CANARIES[:-2]))
                Atlas(snap, HashingEncoder(dim=64)).save(Path(d) / "old")
            self._assert_withheld_everywhere(Atlas.load(Path(d) / "old", HashingEncoder(dim=64)), "upgraded reader")


# ---------------------------------------------------------------------------
# Track A V4a Commit 3a: centralized encoder custody, dense-free BM25-only, zero-copy mmap pins
# ---------------------------------------------------------------------------

_DENSE_COLUMNS = frozenset({
    "raw_x.npy", "z_epoch.npy", "mv_off.npy", "mv_q.npy", "mv_s.npy", "moment_anchors.npy", "moment_bandwidth.npy",
})


def _dense_guarded_np_load():
    """Patch `np.load` so any dense-column open raises RuntimeError (every other column loads)."""
    real_load = np.load

    def guarded(file, *args, **kwargs):
        if Path(str(file)).name in _DENSE_COLUMNS:
            raise RuntimeError(f"dense column opened: {file}")
        return real_load(file, *args, **kwargs)

    return patch("atlas.snapshot.np.load", side_effect=guarded)


def _pointer_rows(res) -> list[tuple[str, int, int, float]]:
    return [(p.source_id, int(p.byte_start), int(p.byte_end), round(float(s), 6))
            for p, s in zip(res.pointers, res.pointer_scores)]


class Commit3aEncoderCustodyTests(unittest.TestCase):
    """Independent review P0: no entry point attaches (read) or writes with an encoder that did not build the snapshot."""

    def _saved(self, d: Path, seed: int) -> Atlas:
        atlas = Atlas(encoder=HashingEncoder(dim=64, seed=seed))
        atlas.maintain(add_or_edit_sources=_corpus(6), rotate_epoch=True)
        atlas.save(d)
        return atlas

    def test_mismatched_encoder_fails_closed_at_every_entry_point(self) -> None:
        enc1, enc2 = HashingEncoder(dim=64, seed=1), HashingEncoder(dim=64, seed=2)
        with tempfile.TemporaryDirectory() as td:
            d1, d2 = Path(td) / "seed1", Path(td) / "seed2"
            self._saved(d1, 1)
            self._saved(d2, 2)
            snap1 = AtlasSnapshot.load(d1)
            with self.assertRaisesRegex(ValueError, "encoder_id"):
                Atlas(snap1, enc2)
            with self.assertRaisesRegex(ValueError, "encoder_id"):
                Atlas.from_loaded_snapshot(snap1, enc2)
            with self.assertRaisesRegex(ValueError, "encoder_id"):
                Atlas.load(d1, enc2)
            with self.assertRaisesRegex(ValueError, "encoder_id"):
                Atlas.load(d1, HashingEncoder(dim=32, seed=1))  # width drift changes the id too
            Atlas(snap1, enc1)  # positive control: the exact encoder attaches

            reader = Atlas.load(d1, enc1)
            head = reader.head()
            with self.assertRaisesRegex(ValueError, "refresh: .*encoder_id"):
                reader.refresh(d2, allow_epoch_jump=True, allow_lineage_reset=True)
            self.assertIs(reader.head(), head)

            writer = Atlas.load(d1, enc1)
            before = (writer.snapshot.epoch_id, writer.snapshot.data_version)
            for bad in (enc2, _no_encoder()):
                writer.encoder = bad  # bypasses __init__: maintain() must re-check write-side itself
                with self.subTest(encoder=type(bad).__name__), self.assertRaises(ValueError):
                    writer.maintain(add_or_edit_sources=[("late.txt", b"late ledger entry")])
                self.assertEqual((writer.snapshot.epoch_id, writer.snapshot.data_version), before)
                self.assertNotIn("late.txt", writer.snapshot.active_source_ids())


def _no_encoder():
    from atlas.mcp_orient import _NoEncoder

    return _NoEncoder()


class Commit3aDenseFreeBm25Tests(unittest.TestCase):
    """Independent review P1: `load_dense=False` never opens raw_x / z_epoch / sub-span columns (load AND refresh)."""

    def test_bm25_only_load_orient_and_refresh_never_open_dense_columns(self) -> None:
        from atlas.mcp_orient import OrientServer

        enc = HashingEncoder(dim=64, seed=9)
        writer = Atlas(encoder=enc)
        writer.maintain(add_or_edit_sources=_corpus(12), rotate_epoch=True)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "idx"
            writer.save(d)
            with _dense_guarded_np_load():
                with self.assertRaisesRegex(RuntimeError, "dense column opened"):
                    Atlas.load(d, enc, mmap=True)  # control: the patch really guards a dense load
                reader = Atlas.load(d, _no_encoder(), mmap=True, load_dense=False)
                state = reader.head().payload
                self.assertFalse(state.dense_loaded)
                self.assertFalse(reader.snapshot.dense_loaded)
                res = reader.orient("ledger beta_1", k=3, evidence_set=True, lexical_only=True)
                self.assertTrue(res.pointers)
                # Dense query paths fail closed with ValueError (never the stub's RuntimeError).
                for kw in ({}, {"evidence_set": True}, {"sig_2hop": True}):
                    with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, "load_dense=False"):
                        reader.orient("ledger beta_1", k=3, **kw)
                uid = int(next(iter(state.active_ids)))
                with self.assertRaisesRegex(ValueError, "load_dense=False"):
                    state.z_for(uid)
                with self.assertRaisesRegex(ValueError, "load_dense=False"):
                    state.raw_for(uid)
                # Dense writes fail closed: encoderless reader, and a real encoder on dense-free columns.
                with self.assertRaises(ValueError):
                    reader.maintain(add_or_edit_sources=[("x.txt", b"x")])
                dense_free = Atlas.load(d, enc, load_dense=False)
                with self.assertRaisesRegex(ValueError, "load_dense=False"):
                    dense_free.maintain(add_or_edit_sources=[("x.txt", b"x")])
                with self.assertRaisesRegex(ValueError, "load_dense=False"):
                    dense_free.snapshot.save(Path(td) / "copy")

                # A new generation (in-memory writer: never loads from disk) is adopted dense-free,
                # through the MCP server's own on-disk refresh.
                server = OrientServer(reader, evidence_set=True, lexical_only=True, max_per_source=0)
                writer.maintain(add_or_edit_sources=[("late/zebra.txt", b"zebraquartz harbor manifest entry")])
                writer.save(d)
                reply = server.call_orient({"query": "zebraquartz harbor", "k": 3})
                self.assertFalse(reply["isError"], reply)
                self.assertIn("late/zebra.txt", reader.snapshot.active_source_ids())
                self.assertFalse(reader.head().payload.dense_loaded)
                self.assertFalse(reader.refresh(d))  # already current: no reload
                writer.maintain(add_or_edit_sources=[("late/yak.txt", b"yakquill orchard record")])
                writer.save(d)
                self.assertTrue(reader.refresh(d))  # direct refresh also stays dense-free
                self.assertFalse(reader.head().payload.dense_loaded)
                res = reader.orient("yakquill orchard", k=3, evidence_set=True, lexical_only=True)
                self.assertIn("late/yak.txt", [p.source_id for p in res.pointers])


class Commit3aZeroCopyMmapPinTests(unittest.TestCase):
    """Independent review P1: all-active mmap pins are zero-copy; pins own their generation across save/refresh."""

    QUERIES = ("ledger beta_1", "vault tk_2_1 marker", "telemetry subsystem mk_3")

    def _writer(self) -> tuple[Atlas, HashingEncoder]:
        enc = HashingEncoder(dim=256, seed=7)  # 80 x 256 x 4 B > _MMAP_MIN_BYTES: z_epoch is memory-mapped
        writer = Atlas(encoder=enc)
        writer.maintain(add_or_edit_sources=_corpus(80), rotate_epoch=True)
        return writer, enc

    def test_refresh_admission_precedes_new_pin_while_old_generation_remains_live(self) -> None:
        writer, enc = self._writer()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "idx"
            writer.save(d)
            reader = Atlas.load(d, enc, mmap=True)
            old_pin = reader.head()
            writer.maintain(add_or_edit_sources=[("late/refresh.txt", b"new active refresh row")])
            writer.save(d)
            with patch("atlas.gpu_guard._host_ram_used_gib", return_value=52.0):
                with self.assertRaisesRegex(RuntimeError, "active-row serving view gather"):
                    reader.refresh(d)
            self.assertIs(reader.head(), old_pin)
            self.assertEqual(reader.head().payload.data_version, old_pin.payload.data_version)
            del reader, old_pin, writer
            gc.collect()  # release Windows generation mappings before TemporaryDirectory cleanup

    def test_all_active_pin_is_zero_copy_and_tombstones_keep_alignment(self) -> None:
        writer, enc = self._writer()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "idx"
            writer.save(d)
            reader = Atlas.load(d, enc, mmap=True)
            backing = reader.snapshot._Zb
            self.assertIsInstance(backing, np.memmap)
            self.assertFalse(backing.flags.writeable)
            state = reader.head().payload
            self.assertTrue(np.shares_memory(state.z_matrix, backing))  # zero copy
            self.assertFalse(state.z_matrix.flags.writeable)
            self.assertIs(state._generation.__dict__["_Zb"], backing)
            ref = Atlas.load(d, enc)  # in-memory reference over the same generation
            for q in self.QUERIES:
                self.assertEqual(_pointer_rows(reader.orient(q, k=6)), _pointer_rows(ref.orient(q, k=6)))

            gone = ["doc_03.txt", "doc_40.txt", "doc_77.txt"]
            tomb = Atlas.load(d, enc, mmap=True)
            tomb.maintain(withdraw_sources=gone)
            ref.maintain(withdraw_sources=gone)
            ts, rs = tomb.head().payload, ref.head().payload
            self.assertEqual(sorted(ts.active_ids), sorted(rs.active_ids))
            np.testing.assert_array_equal(np.asarray(ts.id_to_pos), np.asarray(rs.id_to_pos))
            for uid in sorted(ts.active_ids):
                np.testing.assert_array_equal(ts.z_for(uid), rs.z_for(uid))
                np.testing.assert_array_equal(ts.z_for(uid), np.asarray(backing[int(uid)]))
            for q in self.QUERIES:
                self.assertEqual(_pointer_rows(tomb.orient(q, k=6)), _pointer_rows(ref.orient(q, k=6)))
            del reader, tomb, ref, state, ts, rs, backing  # release the Windows maps before cleanup
            gc.collect()

    def test_old_pin_outlives_save_and_refresh_then_generation_is_reclaimed(self) -> None:
        writer, enc = self._writer()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "idx"
            writer.save(d)
            old_dir = json.loads((d / "manifest.json").read_text(encoding="utf-8"))["arrays_dir"]
            reader = Atlas.load(d, enc, mmap=True)
            pin = reader.head()
            self.assertTrue(np.shares_memory(pin.payload.z_matrix, reader.snapshot._Zb))
            expected = np.array(pin.payload.z_matrix, copy=True)
            uids = sorted(pin.payload.active_ids)
            expected_raw = {uid: np.array(pin.payload.raw_for(uid), copy=True) for uid in uids[:5]}
            with patch("atlas.snapshot._ARRAYS_GRACE_S", 0.0):
                writer.maintain(add_or_edit_sources=[("late/one.txt", b"first late ledger note")])
                writer.save(d)
                self.assertTrue(reader.refresh(d))
                self.assertIsNot(reader.head(), pin)
                writer.maintain(add_or_edit_sources=[("late/two.txt", b"second late ledger note")])
                writer.save(d)  # the old generation is now past grace: a prune is attempted
                np.testing.assert_array_equal(pin.payload.z_matrix, expected)  # still readable
                if sys.platform == "win32":  # the held pin keeps its generation mapped: prune skips it whole
                    self.assertTrue((d / old_dir / "z_epoch.npy").exists())
                for uid in uids[:5]:
                    np.testing.assert_array_equal(pin.payload.z_for(uid), expected[pin.payload.id_to_pos[uid]])
                    np.testing.assert_array_equal(pin.payload.raw_for(uid), expected_raw[uid])  # zero-copy raw rows
                del pin
                gc.collect()
                writer.maintain(add_or_edit_sources=[("late/three.txt", b"third late ledger note")])
                writer.save(d)
            self.assertFalse((d / old_dir).exists(), "released generation was not reclaimed")
            self.assertFalse(any(old_dir in p.name for p in d.iterdir()), "trash for the old generation lingers")
            self.assertIn("late/three.txt", Atlas.load(d, enc).snapshot.active_source_ids())
            del reader
            gc.collect()

    def test_snapshot_maintain_and_cli_bm25_onnx_fail_closed(self) -> None:
        from atlas.__main__ import main as cli_main

        enc1 = HashingEncoder(dim=32, seed=1)
        enc2 = HashingEncoder(dim=32, seed=2)
        snap = AtlasSnapshot.build_from_sources([("a.txt", b"alpha record")], enc1)
        snap.encoder_id = "hash-v1"  # legacy unseeded id: direct snapshot maintain must still reject writes
        with self.assertRaisesRegex(ValueError, "encoder_id"):
            snap.maintain(add_or_edit_sources=[("b.txt", b"beta record")], encoder=enc2)
        self.assertNotIn("b.txt", snap.active_source_ids())
        snap.encoder_id = enc1.model_id
        with self.assertRaisesRegex(ValueError, "encoder_id"):
            snap.maintain(add_or_edit_sources=[("b.txt", b"beta record")], encoder=enc2)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "idx"
            snap.save(d)
            with self.assertRaises(SystemExit) as cm:
                cli_main([
                    "orient", str(d), "alpha",
                    "--evidence-set", "--bm25-only", "--onnx-model", str(Path(td) / "model.onnx"),
                ])
            self.assertNotEqual(cm.exception.code, 0)


# ---------------------------------------------------------------------------
# Commit 3b: FORMAT_V4 unit-norm INT8 dense storage
# ---------------------------------------------------------------------------

_V4_DENSE_FILES = frozenset({
    "raw_x_q8.npy", "raw_x_inv.npy", "z_epoch_q8.npy", "z_epoch_inv.npy", "live_x_sum.npy",
    "mu_epoch.npy", "mv_off.npy", "mv_q.npy", "mv_s.npy", "moment_anchors.npy", "moment_bandwidth.npy",
})


def _q8_atlas(enc: HashingEncoder, n: int = 40) -> Atlas:
    atlas = Atlas(AtlasSnapshot(dim=enc.dim, encoder_id=enc.model_id, dense_storage="int8"), enc)
    atlas.maintain(add_or_edit_sources=_corpus(n), rotate_epoch=True)
    return atlas


def _precomputed_q8(vecs: np.ndarray, **kw) -> AtlasSnapshot:
    from atlas.chunk import RawUnit

    units = [
        RawUnit(source_id=f"s{i}.txt", source_version=f"{i:016x}", byte_start=0, byte_end=10,
                sha256="0" * 64, text=f"unit {i} body text")
        for i in range(len(vecs))
    ]
    mv = [np.asarray(v, dtype=np.float32)[None, :] for v in vecs]
    enc = HashingEncoder(dim=len(vecs[0]))
    return AtlasSnapshot.build_from_precomputed(
        units, np.asarray(vecs, np.float32), mv, dense_storage="int8", encoder_id=enc.model_id, **kw,
    )


def _manifest(d: Path) -> dict:
    return json.loads((d / "manifest.json").read_text(encoding="utf-8"))


def _rewrite_manifest(d: Path, **changes) -> None:
    meta = _manifest(d)
    for k, v in changes.items():
        if v is None:
            meta.pop(k, None)
        else:
            meta[k] = v
    (d / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")


class Commit3bInt8StorageTests(unittest.TestCase):
    """FORMAT_V4: dual-channel INT8 columns, centering contract, exact withdrawal, strict custody."""

    QUERIES = ("ledger beta_1", "vault tk_2_1 marker", "telemetry subsystem mk_3")

    def test_default_storage_stays_fp32_v3(self) -> None:
        enc = HashingEncoder(dim=32, seed=3)
        snap = AtlasSnapshot.build_from_sources(_corpus(12), enc)
        self.assertEqual((snap.dense_storage, snap._X.dtype, snap._X_inv), ("fp32", np.float32, None))
        with tempfile.TemporaryDirectory() as td:
            snap.save(td)
            meta = _manifest(Path(td))
            self.assertEqual(meta["format"], "latent-atlas-v3")
            self.assertNotIn("dense_storage", meta)
        with self.assertRaises(ValueError):
            AtlasSnapshot(dim=8, dense_storage="fp16")
        with self.assertRaises(ValueError):  # FORMAT_V4 has no tokenizer-v1 lineage
            AtlasSnapshot(dim=8, dense_storage="int8", tokenizer_version=1)

    def test_build_save_mmap_load_zero_copy_and_tombstone_alignment(self) -> None:
        enc = HashingEncoder(dim=32, seed=7)  # 40 x 32 B codes: far below the 64 KiB mmap threshold
        writer = _q8_atlas(enc)
        fp32 = Atlas(encoder=enc)
        fp32.maintain(add_or_edit_sources=_corpus(40), rotate_epoch=True)
        snap = writer.snapshot
        self.assertEqual((snap._X.dtype, snap._X_inv.dtype, snap._Zb.dtype, snap._Zb_inv.dtype),
                         (np.int8, np.float32, np.int8, np.float32))
        for q in self.QUERIES:  # INT8 routing reproduces the FP32 top pointer
            self.assertEqual(writer.orient(q, k=3).pointers[0].source_id, fp32.orient(q, k=3).pointers[0].source_id)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "idx"
            writer.save(d)
            meta = _manifest(d)
            self.assertEqual((meta["format"], meta["dense_storage"], meta["tokenizer_version"]),
                             ("latent-atlas-v4", "int8", snap.tokenizer_version))
            names = {p.name for p in (d / meta["arrays_dir"]).iterdir()}
            self.assertTrue({"raw_x_q8.npy", "raw_x_inv.npy", "z_epoch_q8.npy", "z_epoch_inv.npy",
                             "live_x_sum.npy"} <= names)
            self.assertFalse({"raw_x.npy", "z_epoch.npy"} & names)
            reader = Atlas.load(d, enc, mmap=True)
            rs = reader.snapshot
            self.assertIsInstance(rs._Zb, np.memmap)
            self.assertIsInstance(rs._Zb_inv, np.memmap)
            state = reader.head().payload
            self.assertEqual(state.dense_storage, "int8")
            self.assertTrue(np.shares_memory(state.z_q8, rs._Zb))
            self.assertTrue(np.shares_memory(state.z_inv, rs._Zb_inv))
            self.assertFalse(state.z_q8.flags.writeable or state.z_inv.flags.writeable)
            replaced = replace(state, epoch_id=state.epoch_id)  # never materializes an FP32 z_matrix
            self.assertIs(replaced.z_q8, state.z_q8)
            np.testing.assert_array_equal(rs._live_x_sum, snap._live_x_sum)
            ref = Atlas.load(d, enc)
            for q in self.QUERIES:
                self.assertEqual(_pointer_rows(reader.orient(q, k=6)), _pointer_rows(ref.orient(q, k=6)))
                self.assertEqual(_pointer_rows(reader.orient(q, k=6)), _pointer_rows(writer.orient(q, k=6)))
                ev = dict(evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift", sig_2hop=True)
                self.assertEqual(_pointer_rows(reader.orient(q, k=6, **ev)), _pointer_rows(ref.orient(q, k=6, **ev)))

            gone = ["doc_03.txt", "doc_17.txt", "doc_33.txt"]
            tomb = Atlas.load(d, enc, mmap=True)
            tomb.maintain(withdraw_sources=gone)
            ref.maintain(withdraw_sources=gone)
            ts, rf = tomb.head().payload, ref.head().payload
            self.assertEqual(len(ts.z_q8), len(ts.active_ids))
            self.assertEqual(len(ts.z_inv), len(ts.active_ids))
            for uid in sorted(ts.active_ids):
                pos = int(ts.id_to_pos[uid])
                np.testing.assert_array_equal(ts.z_q8[pos], np.asarray(rs._Zb[uid]))
                self.assertEqual(ts.z_inv[pos], rs._Zb_inv[uid])
                np.testing.assert_array_equal(ts.z_for(uid), rf.z_for(uid))
                np.testing.assert_array_equal(ts.raw_for(uid), rf.raw_for(uid))
            for q in self.QUERIES:
                self.assertEqual(_pointer_rows(tomb.orient(q, k=6)), _pointer_rows(ref.orient(q, k=6)))
            del reader, tomb, ref, state, replaced, ts, rf, rs
            gc.collect()

    def test_old_pin_outlives_save_and_generation_is_reclaimed(self) -> None:
        enc = HashingEncoder(dim=32, seed=9)
        writer = _q8_atlas(enc, 30)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "idx"
            writer.save(d)
            old_dir = _manifest(d)["arrays_dir"]
            reader = Atlas.load(d, enc, mmap=True)
            pin = reader.head()
            self.assertTrue(np.shares_memory(pin.payload.z_q8, reader.snapshot._Zb))
            expected = np.array(pin.payload.z_q8, copy=True)
            uids = sorted(pin.payload.active_ids)
            expected_z = {u: np.array(pin.payload.z_for(u), copy=True) for u in uids[:5]}
            with patch("atlas.snapshot._ARRAYS_GRACE_S", 0.0):
                writer.maintain(add_or_edit_sources=[("late/one.txt", b"first late ledger note")])
                writer.save(d)
                self.assertTrue(reader.refresh(d))
                writer.maintain(add_or_edit_sources=[("late/two.txt", b"second late ledger note")])
                writer.save(d)
                np.testing.assert_array_equal(pin.payload.z_q8, expected)
                if sys.platform == "win32":
                    self.assertTrue((d / old_dir / "z_epoch_q8.npy").exists())
                for u in uids[:5]:
                    np.testing.assert_array_equal(pin.payload.z_for(u), expected_z[u])
                del pin
                gc.collect()
                writer.maintain(add_or_edit_sources=[("late/three.txt", b"third late ledger note")])
                writer.save(d)
            self.assertFalse((d / old_dir).exists(), "released V4 generation was not reclaimed")
            del reader
            gc.collect()

    def test_centering_edge_cases(self) -> None:
        rng = np.random.default_rng(11)
        v = rng.standard_normal(48).astype(np.float32)
        v /= np.linalg.norm(v)
        cases = {
            "singleton": v[None, :],
            "duplicates": np.stack([v, v, v]),
            "sub_lsb": np.stack([v, v + np.float32(1e-9), v - np.float32(1e-9)]),
        }
        for name, X in cases.items():
            for whiten in (False, True):
                with self.subTest(case=name, whiten=whiten):
                    snap = _precomputed_q8(X, whiten=whiten)
                    self.assertFalse(snap.mu_epoch.any())
                    self.assertIsNone(snap.whiten_w0)
                    atlas = Atlas(snap, HashingEncoder(dim=48))
                    state = atlas.head().payload
                    score = float(state.score_dense(state.center_vector(v))[0])
                    self.assertGreater(score, 0.999)  # FP32 query against its own INT8 row
                    np.testing.assert_allclose(state.z_for(0), v, atol=2e-2)
                    self.assertFalse(snap.center_vector(np.zeros(48, np.float32)).any())
                    self.assertFalse(state.center_rows(np.zeros((1, 48), np.float32)).any())
                    np.testing.assert_allclose(np.linalg.norm(snap.center_vector(3 * v)), 1.0, atol=1e-6)
        # A zero vector among real rows stays a zero code row and everything stays finite.
        X = np.stack([v, np.zeros(48, np.float32), rng.standard_normal(48).astype(np.float32)])
        snap = _precomputed_q8(X)
        self.assertEqual(float(snap._X_inv[1]), 0.0)
        self.assertTrue(snap.mu_epoch.any())
        self.assertTrue(np.isfinite(snap._z_epoch).all())
        # Non-degenerate whitened epoch fits on the canonical X_hat rows.
        Xw = rng.standard_normal((30, 48)).astype(np.float32)
        snap = _precomputed_q8(Xw, whiten=True)
        self.assertIsNotNone(snap.whiten_w0)
        X_hat = snap._decode_x_rows(np.arange(30))
        np.testing.assert_allclose(snap.mu_epoch, X_hat.mean(axis=0), atol=1e-7)

    def test_center_multivec_singleton_scores_its_unit(self) -> None:
        enc = HashingEncoder(dim=64, seed=5)
        atlas = Atlas(AtlasSnapshot(dim=64, encoder_id=enc.model_id, dense_storage="int8"), enc)
        atlas.maintain(add_or_edit_sources=[("only.txt", b"singleton vault ledger record marker")], rotate_epoch=True)
        self.assertFalse(atlas.snapshot.mu_epoch.any())
        for cm in (False, True):
            res = atlas.orient("singleton vault ledger record marker", k=1, center_multivec=cm)
            self.assertEqual([p.source_id for p in res.pointers], ["only.txt"])
        state = atlas.head().payload
        q = enc.encode_queries(["singleton vault ledger record marker"])[0]
        d = enc.encode_units(["only.txt\nsingleton vault ledger record marker"], max_subspans=1)[0][0]
        self.assertGreater(float(state.score_dense(state.center_vector(d))[0]), 0.999)
        self.assertTrue(np.isfinite(state.score_dense(state.center_vector(q))).all())

    def test_exact_withdrawal_zero_reset_and_same_epoch_readd_after_reload(self) -> None:
        enc = HashingEncoder(dim=32, seed=13)
        live = _q8_atlas(enc, 24)
        snap = live.snapshot
        act = np.flatnonzero(snap._active[: snap._n])
        np.testing.assert_allclose(snap._live_x_sum, snap._recompute_live_x_sum(act), atol=1e-12)
        names = [sid for sid, _ in _corpus(24)]
        live.maintain(withdraw_sources=names[:10])
        act = np.flatnonzero(snap._active[: snap._n])
        np.testing.assert_allclose(snap._live_x_sum, snap._recompute_live_x_sum(act), atol=1e-12)
        live.maintain(withdraw_sources=names[10:])
        self.assertEqual(snap._n_active, 0)
        self.assertFalse(snap._live_x_sum.any())  # exactly zero, not rounding residue
        epoch, anchors = snap.epoch_id, np.array(snap.moment_map.anchors, copy=True)
        readd = [("back/a.txt", b"ledger beta_1 returning record"), ("back/b.txt", b"vault tk_2_1 again")]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "idx"
            live.save(d)
            loaded = Atlas.load(d, enc)
            ls = loaded.snapshot
            self.assertIsNotNone(ls.moment_map)
            self.assertIsNotNone(ls.moments)  # empty forest bound to the restored epoch map
            np.testing.assert_array_equal(ls.moment_map.anchors, anchors)
            self.assertFalse(ls._live_x_sum.any())
            loaded.maintain(add_or_edit_sources=readd)
            live.maintain(add_or_edit_sources=readd)
            self.assertEqual((ls.epoch_id, snap.epoch_id), (epoch, epoch))
            a, b = _moment_state(ls), _moment_state(snap)
            self.assertEqual(a["paths"], b["paths"])  # both track exactly the re-added units
            self.assertEqual(set(a["paths"]), {str(u) for u in np.flatnonzero(ls._active[: ls._n])})
            for block_id, st in a["blocks"].items():  # <= 1e-5 moment parity vs the never-saved writer
                other = b["blocks"][block_id]
                np.testing.assert_allclose(st[0], other[0], atol=1e-5)
                np.testing.assert_allclose(st[1], other[1], atol=1e-5)
                self.assertEqual(st[2], other[2])
            np.testing.assert_allclose(ls._live_x_sum, snap._live_x_sum, atol=1e-12)
            for q in self.QUERIES:
                self.assertEqual(_pointer_rows(loaded.orient(q, k=2)), _pointer_rows(live.orient(q, k=2)))

    def test_cli_maintain_readds_after_full_withdrawal_without_rotation(self) -> None:
        from atlas import cli

        with tempfile.TemporaryDirectory() as td:
            corpus, idx = Path(td) / "corpus", Path(td) / "idx"
            corpus.mkdir()
            for sid, data in _corpus(12):
                (corpus / sid).write_bytes(data)
            argv = [
                "maintain", str(corpus), "--index", str(idx), "--encoder", "hashing",
                "--moments", "--dense-storage", "int8",
            ]
            with patch("sys.stdout"):
                self.assertEqual(cli.main(argv), 0)
            meta = _manifest(idx)
            self.assertEqual(meta["format"], "latent-atlas-v4")
            epoch = meta["epoch_id"]
            anchors = np.load(idx / meta["arrays_dir"] / "moment_anchors.npy")
            for p in corpus.iterdir():
                p.unlink()
            with patch("sys.stdout"):
                self.assertEqual(cli.main(argv[:-3]), 0)  # flags omitted: the index keeps moments + int8
            self.assertEqual(_manifest(idx)["n_active"], 0)
            (corpus / "back.txt").write_bytes(b"Record back covers ledger subsystem beta_1 again.")
            with patch("sys.stdout"):
                self.assertEqual(cli.main(argv[:-3]), 0)
            meta = _manifest(idx)
            self.assertEqual((meta["format"], meta["epoch_id"], meta["n_active"]), ("latent-atlas-v4", epoch, 1))
            np.testing.assert_array_equal(np.load(idx / meta["arrays_dir"] / "moment_anchors.npy"), anchors)

    def _saved_v4(self, td: str) -> tuple[Path, HashingEncoder]:
        enc = HashingEncoder(dim=32, seed=17)
        d = Path(td) / "idx"
        _q8_atlas(enc, 20).save(d)
        return d, enc

    def test_strict_v4_manifest_validation(self) -> None:
        cases = {
            "missing_tokenizer": dict(tokenizer_version=None),
            "bool_tokenizer": dict(tokenizer_version=True),
            "tokenizer_v1": dict(tokenizer_version=1),
            "missing_dense_storage": dict(dense_storage=None),
            "fp32_dense_storage": dict(dense_storage="fp32"),
            "non_minted_arrays_dir": dict(arrays_dir="arrays_custom"),
        }
        for name, change in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as td:
                d, enc = self._saved_v4(td)
                _rewrite_manifest(d, **change)
                with self.assertRaises(ValueError):
                    AtlasSnapshot.load(d)
                with self.assertRaises(ValueError):
                    AtlasSnapshot.load(d, load_dense=False)
        with tempfile.TemporaryDirectory() as td:  # int8 claimed by a v3 manifest
            enc = HashingEncoder(dim=32, seed=17)
            d = Path(td) / "v3"
            AtlasSnapshot.build_from_sources(_corpus(8), enc).save(d)
            _rewrite_manifest(d, dense_storage="int8")
            with self.assertRaises(ValueError):
                AtlasSnapshot.load(d)
            # a save over the forged manifest treats the predecessor as unreadable: no prune, no crash
            from atlas.snapshot import _parse_published_arrays
            self.assertFalse(_parse_published_arrays((d / "manifest.json").read_bytes())[3])

    def test_v4_column_tampering_fails_closed(self) -> None:
        def tamper_inv(adir: Path) -> None:
            inv = np.load(adir / "z_epoch_inv.npy")
            inv[0] = 1.0
            np.save(adir / "z_epoch_inv.npy", inv)

        def tamper_127_0(adir: Path) -> None:
            q, inv = np.load(adir / "z_epoch_q8.npy"), np.load(adir / "z_epoch_inv.npy")
            q[0] = 0
            q[0, 0] = 127
            inv[0] = 1.0
            np.save(adir / "z_epoch_q8.npy", q)
            np.save(adir / "z_epoch_inv.npy", inv)

        def drop_live(adir: Path) -> None:
            (adir / "live_x_sum.npy").unlink()

        def bad_live(adir: Path) -> None:
            np.save(adir / "live_x_sum.npy", np.full(32, np.nan))

        def wrong_dtype(adir: Path) -> None:
            np.save(adir / "z_epoch_q8.npy", np.load(adir / "z_epoch_q8.npy").astype(np.int16))

        def fortran(adir: Path) -> None:
            np.save(adir / "raw_x_q8.npy", np.asfortranarray(np.load(adir / "raw_x_q8.npy")))

        def neg_raw_inv(adir: Path) -> None:
            inv = np.load(adir / "raw_x_inv.npy")
            inv[2] = -1.0
            np.save(adir / "raw_x_inv.npy", inv)

        for fn in (tamper_inv, tamper_127_0, drop_live, bad_live, wrong_dtype, fortran, neg_raw_inv):
            for mmap in (False, True):
                with self.subTest(tamper=fn.__name__, mmap=mmap), tempfile.TemporaryDirectory() as td:
                    d, enc = self._saved_v4(td)
                    fn(d / _manifest(d)["arrays_dir"])
                    failed = False
                    try:
                        AtlasSnapshot.load(d, mmap=mmap)
                    except (ValueError, FileNotFoundError):
                        failed = True  # the traceback (and its half-open Windows maps) dies with the block
                    self.assertTrue(failed, f"{fn.__name__} was accepted")
                    gc.collect()

    def test_raw_rows_are_lazy_and_validated_on_decode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d, enc = self._saved_v4(td)
            adir = d / _manifest(d)["arrays_dir"]
            raw = np.load(adir / "raw_x_q8.npy")
            raw[0, 0] = -128  # corrupt payload: only a decode can see it
            np.save(adir / "raw_x_q8.npy", raw)
            from atlas.snapshot import _MMAP_MIN_BYTES

            self.assertLess((adir / "raw_x_q8.npy").stat().st_size, _MMAP_MIN_BYTES)  # a SMALL V4 column
            real_load = np.load
            for mmap in (False, True):
                with self.subTest(mmap=mmap):
                    load_modes: list = []

                    def recording_load(file, *args, **kwargs):
                        if Path(str(file)).name == "raw_x_q8.npy":
                            load_modes.append(kwargs.get("mmap_mode"))
                        return real_load(file, *args, **kwargs)

                    with patch("atlas.snapshot.validate_unit_int8_chunk", wraps=__import__(
                            "atlas.quant", fromlist=["x"]).validate_unit_int8_chunk) as spy, \
                            patch("atlas.snapshot.np.load", side_effect=recording_load):
                        atlas = Atlas.load(d, enc, mmap=mmap)
                    # mmap=True opens raw_x_q8 lazily (no eager read) even below the mmap size floor.
                    self.assertEqual(load_modes, ["r"] if mmap else [None])
                    self.assertEqual(isinstance(atlas.snapshot._X, np.memmap), mmap)
                    x_ptr = np.asarray(atlas.snapshot._X).ctypes.data
                    seen = [np.asarray(c.args[0]).ctypes.data for c in spy.call_args_list]
                    spy.reset_mock()  # drop the recorded memmap slices (Windows cleanup)
                    del spy
                    self.assertTrue(seen)  # z_epoch chunks were validated eagerly ...
                    self.assertNotIn(x_ptr, seen)  # ... raw_x_q8 never was
                    self.assertTrue(atlas.orient("ledger beta_1", k=3).pointers)
                    state = atlas.head().payload
                    with self.assertRaises(ValueError):
                        state.raw_for(0)
                    state.raw_for(1)  # an intact row still decodes
                    with self.assertRaises(ValueError):
                        atlas.maintain(withdraw_sources=[state.pointers[0].source_id])
                    with self.assertRaises(ValueError):
                        atlas.apply_whitening()
                    del atlas, state
                    gc.collect()

    def test_load_dense_false_skips_every_v4_dense_column(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d, enc = self._saved_v4(td)
            real_load = np.load
            opened: list[str] = []

            def guarded(file, *args, **kwargs):
                opened.append(Path(str(file)).name)
                if Path(str(file)).name in _V4_DENSE_FILES:
                    raise RuntimeError(f"dense column opened: {file}")
                return real_load(file, *args, **kwargs)

            with patch("atlas.snapshot.np.load", side_effect=guarded):
                snap = AtlasSnapshot.load(d, load_dense=False, mmap=True)
            self.assertTrue(opened)
            self.assertFalse(snap.dense_loaded)
            self.assertEqual((snap._X.dtype, snap._X.shape[0], snap._Zb_inv.shape), (np.int8, 0, (0,)))
            reader = Atlas.load(d, __import__("atlas.mcp_orient", fromlist=["_NoEncoder"])._NoEncoder(),
                                load_dense=False)
            res = reader.orient("ledger beta_1", k=3, evidence_set=True, lexical_only=True)
            self.assertTrue(res.pointers)

    def test_cli_dense_storage_build_inherit_and_conflict(self) -> None:
        from atlas import cli

        with tempfile.TemporaryDirectory() as td:
            corpus, out = Path(td) / "corpus", Path(td) / "idx"
            corpus.mkdir()
            for sid, data in _corpus(10):
                (corpus / sid).write_bytes(data)
            with patch("sys.stdout"):
                self.assertEqual(cli_main(["build", str(corpus), "--out", str(out), "--dense-storage", "int8"]), 0)
            self.assertEqual(_manifest(out)["format"], "latent-atlas-v4")
            with patch("sys.stdout"):  # in-place rebuild without the flag inherits int8
                self.assertEqual(cli_main(["build", str(corpus), "--out", str(out)]), 0)
            self.assertEqual(_manifest(out)["format"], "latent-atlas-v4")
            pinned = (out / "manifest.json").read_bytes()
            for flags in (["--dense-storage", "fp32"], ["--dim", "64"]):
                with self.subTest(conflict=flags), \
                        patch.object(Atlas, "build_directory", side_effect=AssertionError("scanned")), \
                        patch("atlas.__main__._make_encoder", side_effect=AssertionError("encoder built")), \
                        patch("atlas.__main__._infer_encoder_from_manifest", side_effect=AssertionError("encoder")):
                    with self.assertRaises(SystemExit):  # fails closed before any scan / encode / write
                        cli_main(["build", str(corpus), "--out", str(out), *flags])
                self.assertEqual((out / "manifest.json").read_bytes(), pinned)
            with patch("sys.stdout"):  # matching explicit flags proceed
                self.assertEqual(cli_main(["build", str(corpus), "--out", str(out), "--dense-storage", "int8",
                                           "--dim", str(_manifest(out)["dim"])]), 0)
            self.assertEqual(_manifest(out)["format"], "latent-atlas-v4")
            lock = out / ".atlas-cli-maintain.lock"
            self.assertFalse(lock.exists())
            before = (out / "manifest.json").read_bytes()
            with patch("atlas.cli.scan_directory_sources", side_effect=AssertionError("scanned")):
                with self.assertRaises(SystemExit):
                    cli.main(["maintain", str(corpus), "--index", str(out), "--encoder", "hashing",
                              "--dense-storage", "fp32"])
                with self.assertRaises(SystemExit):
                    cli.main(["maintain", str(corpus), "--index", str(out), "--encoder", "hashing", "--dim", "64"])
            self.assertFalse(lock.exists(), "conflicting --dense-storage created the maintenance lockfile")
            self.assertEqual((out / "manifest.json").read_bytes(), before)
            (corpus / "extra.txt").write_bytes(b"Record extra covers vault subsystem beta_2.")
            with patch("sys.stdout"):  # matching / omitted flag proceeds and stays int8
                self.assertEqual(cli.main(["maintain", str(corpus), "--index", str(out), "--encoder", "hashing",
                                           "--dense-storage", "int8"]), 0)
            meta = _manifest(out)
            self.assertEqual((meta["format"], meta["dense_storage"]), ("latent-atlas-v4", "int8"))
            self.assertIn("extra.txt", AtlasSnapshot.load(out).active_source_ids())

    def test_cli_build_rebuild_carries_the_pinned_manifest_token(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corpus, out = Path(td) / "corpus", Path(td) / "idx"
            corpus.mkdir()
            for sid, data in _corpus(8):
                (corpus / sid).write_bytes(data)
            with patch("sys.stdout"):
                self.assertEqual(cli_main(["build", str(corpus), "--out", str(out), "--dense-storage", "int8"]), 0)
            real_build = Atlas.build_directory.__func__

            def racing_build(cls, *args, **kwargs):
                atlas = real_build(cls, *args, **kwargs)
                _rewrite_manifest(out, peer_marker=1)  # a concurrent publication after the pinned read
                return atlas

            with patch.object(Atlas, "build_directory", classmethod(racing_build)):
                with self.assertRaises(SystemExit):
                    cli_main(["build", str(corpus), "--out", str(out)])
            self.assertEqual(_manifest(out)["peer_marker"], 1)


    def test_cli_build_rebuild_inherits_encoder_seed_dim_and_storage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corpus, out = Path(td) / "corpus", Path(td) / "idx"
            corpus.mkdir()
            for sid, data in _corpus(8):
                (corpus / sid).write_bytes(data)
            enc = HashingEncoder(dim=48, seed=17)  # non-default seed AND dim: neither is a CLI default
            _q8_atlas(enc, 6).save(out)
            with patch("sys.stdout"):  # omitted --encoder / --dim / --dense-storage
                self.assertEqual(cli_main(["build", str(corpus), "--out", str(out)]), 0)
            meta = _manifest(out)
            self.assertEqual((meta["encoder_id"], meta["dim"], meta["format"], meta["dense_storage"]),
                             (enc.model_id, 48, "latent-atlas-v4", "int8"))
            self.assertEqual(AtlasSnapshot.load(out).active_source_ids(), {sid for sid, _ in _corpus(8)})

    def test_first_publication_refuses_a_concurrently_created_manifest(self) -> None:
        from atlas import cli

        peer = b'{"peer_marker": 1}'

        def plant(d: Path) -> None:
            d.mkdir(parents=True, exist_ok=True)
            (d / "manifest.json").write_bytes(peer)

        def staged(d: Path) -> list[str]:
            return sorted(p.name for p in d.iterdir() if p.is_dir())

        with tempfile.TemporaryDirectory() as td:
            corpus = Path(td) / "corpus"
            corpus.mkdir()
            for sid, data in _corpus(8):
                (corpus / sid).write_bytes(data)

            # build: absence is observed before the scan; a peer creates the index during it.
            out = Path(td) / "built"
            real_build = Atlas.build_directory.__func__

            def racing_build(cls, *args, **kwargs):
                atlas = real_build(cls, *args, **kwargs)
                plant(out)
                return atlas

            with patch.object(Atlas, "build_directory", classmethod(racing_build)):
                with self.assertRaises(SystemExit) as ctx:
                    cli_main(["build", str(corpus), "--out", str(out)])
            self.assertIn("changed during the rebuild", str(ctx.exception))
            self.assertEqual((out / "manifest.json").read_bytes(), peer)
            self.assertEqual(staged(out), [])  # refused before any column set was staged

            # cli maintain: absence is observed under the CLI lock, which `build` never takes.
            index = Path(td) / "maintained"
            real_scan = cli._scan_corpus

            def racing_scan(*args, **kwargs):
                res = real_scan(*args, **kwargs)
                plant(index)
                return res

            with patch("atlas.cli._scan_corpus", side_effect=racing_scan):
                with self.assertRaises(SystemExit) as ctx:
                    cli.main(["maintain", str(corpus), "--index", str(index), "--encoder", "hashing"])
            self.assertIn("concurrently", str(ctx.exception))
            self.assertEqual((index / "manifest.json").read_bytes(), peer)
            self.assertEqual(staged(index), [])

            # Without a race both first publications still succeed.
            with patch("sys.stdout"):
                self.assertEqual(cli_main(["build", str(corpus), "--out", str(Path(td) / "ok_build")]), 0)
                self.assertEqual(cli.main(["maintain", str(corpus), "--index", str(Path(td) / "ok_maint"),
                                           "--encoder", "hashing"]), 0)


class Commit3bInt8ServingTests(unittest.TestCase):
    """Every full-matrix serving product runs through the INT8 kernel; edge cases of V4 lifecycles."""

    def test_all_four_dense_products_use_the_int8_kernel(self) -> None:
        from atlas import engine as engine_module
        from atlas.quant import Int8UnitRows

        seed = b"Quarterly vendor escrow settlement report with zephyrlink reconciliation.\n"
        files = {
            "a/escrow_report.md": seed,
            "b/escrow_report_v2.md": seed.replace(b"report", b"report draft"),
            "c/zephyr_notes.md": b"Notes on zephyrlink routing hardware.\n",
            **{f"misc/filler_{i}.md": f"Unrelated filler {i} about gardening_{i}.\n".encode() for i in range(10)},
        }
        enc = HashingEncoder(dim=256)
        atlas = Atlas(AtlasSnapshot.build_from_sources(sorted(files.items()), enc, tokenizer_version=2,
                                                       dense_storage="int8"), enc)
        state = atlas.head().payload
        self.assertIsInstance(state.z_matrix, Int8UnitRows)
        sites: list[str] = []
        real_score = engine_module._EnginePinState.score_dense

        def spy(self_state, q, *, pos_ids=None):
            f = sys._getframe(1)
            import linecache

            sites.append(f"{f.f_code.co_name}:{linecache.getline(f.f_code.co_filename, f.f_lineno).strip()}")
            return real_score(self_state, q, pos_ids=pos_ids)

        def no_fp32(*_a, **_k):
            raise AssertionError("full FP32 z_matrix materialized on a serving path")

        q = "vendor escrow settlement"
        with patch.object(engine_module._EnginePinState, "score_dense", spy), \
                patch.object(Int8UnitRows, "__array__", no_fp32), \
                patch.object(engine_module, "int8_cosine_scores", wraps=engine_module.int8_cosine_scores) as kern, \
                patch.object(engine_module._DeferredRawRows, "row", autospec=True,
                             side_effect=engine_module._DeferredRawRows.row) as raw_rows:
            atlas.orient(q, k=4)
            atlas.orient(q, k=4, evidence_set=True, hybrid_bm25=True, dedup_revisions=True)
            res = atlas.orient(q, k=4, evidence_set=True, fusion_mode="tail_lift", hybrid_bm25=True,
                               max_per_source=1, sig_2hop=True)
        self.assertEqual(res.funnel.hop2_added, 1)
        self.assertIn("c/zephyr_notes.md", {p.source_id for p in res.pointers})
        self.assertTrue(any(s.startswith("_orient_once:") for s in sites), sites)
        self.assertTrue(any(s.startswith("dense_scores:") for s in sites), sites)  # facet cache
        self.assertTrue(any("score_dense(r)" in s for s in sites), sites)  # residual pass
        self.assertTrue(any("text2_vec" in s for s in sites), sites)  # tail-lift Hop-2
        self.assertGreaterEqual(kern.call_count, len(sites))
        self.assertGreater(raw_rows.call_count, 0)  # revision dedup decodes raw rows lazily

    def test_empty_v4_index_saves_loads_and_orients(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corpus, out = Path(td) / "corpus", Path(td) / "idx"
            corpus.mkdir()
            with patch("sys.stdout"):
                self.assertEqual(cli_main(["build", str(corpus), "--out", str(out), "--dense-storage", "int8"]), 0)
            meta = _manifest(out)
            self.assertEqual((meta["format"], meta["n_units"]), ("latent-atlas-v4", 0))
            with patch("sys.stdout"):
                self.assertEqual(cli_main(["orient", str(out), "anything", "--json"]), 0)
            enc = HashingEncoder(dim=256)
            for mmap in (False, True):
                reader = Atlas.load(out, enc, mmap=mmap)
                self.assertEqual(reader.head().payload.z_q8.shape, (0, 256))
                self.assertEqual(reader.orient("anything", k=3).pointers, ())
                reader.maintain(add_or_edit_sources=[("new.txt", b"ledger beta_1 marker")], rotate_epoch=True)
                self.assertEqual([p.source_id for p in reader.orient("ledger beta_1", k=1).pointers], ["new.txt"])
                del reader
                gc.collect()

    def test_frozen_view_is_isolated_from_rotation_and_whitening(self) -> None:
        enc = HashingEncoder(dim=32, seed=21)
        atlas = _q8_atlas(enc, 30)
        snap = atlas.snapshot
        view = snap.freeze()
        pin = atlas.head().payload
        before = {k: np.array(getattr(view, k)[: view._n], copy=True) for k in ("_X", "_X_inv", "_Zb", "_Zb_inv")}
        pin_before = (np.array(pin.z_q8, copy=True), np.array(pin.z_inv, copy=True))
        snap.maintain(rotate_epoch=True)
        snap.apply_whitening()
        snap.maintain(withdraw_sources=["doc_04.txt"],
                      add_or_edit_sources=[("doc_05.txt", b"edited ledger record")], encoder=enc)
        self.assertIsNotNone(snap.whiten_w0)
        for k, arr in before.items():
            np.testing.assert_array_equal(getattr(view, k)[: view._n], arr)
        np.testing.assert_array_equal(pin.z_q8, pin_before[0])
        np.testing.assert_array_equal(pin.z_inv, pin_before[1])
        self.assertFalse(np.array_equal(snap._Zb[: view._n], before["_Zb"]))  # the live side did change

    def test_cli_maintain_waiting_on_the_lock_adopts_the_holders_publication(self) -> None:
        from atlas import cli

        with tempfile.TemporaryDirectory() as td:
            corpus, idx = Path(td) / "corpus", Path(td) / "idx"
            corpus.mkdir()
            for sid, data in _corpus(6):
                (corpus / sid).write_bytes(data)
            argv = ["maintain", str(corpus), "--index", str(idx), "--encoder", "hashing", "--dense-storage", "int8"]
            with patch("sys.stdout"):
                self.assertEqual(cli.main(argv), 0)
            real_lock = cli._cli_maintain_lock

            @__import__("contextlib").contextmanager
            def racing_lock(index, *a, **k):
                # A peer publishes after this call's pre-lock pin, before it gets the lock.
                peer = Atlas.load(idx, HashingEncoder(dim=256))
                peer.maintain(add_or_edit_sources=[("peer.txt", b"peer ledger note")], persist_dir=idx)
                with real_lock(index, *a, **k):
                    yield

            (corpus / "mine.txt").write_bytes(b"my vault note")
            with patch.object(cli, "_cli_maintain_lock", racing_lock), patch("sys.stdout"):
                self.assertEqual(cli.main(argv), 0)
            final = AtlasSnapshot.load(idx)
            self.assertIn("mine.txt", final.active_source_ids())
            self.assertNotIn("peer.txt", final.active_source_ids())  # not in corpus: retired by the sync
            self.assertEqual(_manifest(idx)["format"], "latent-atlas-v4")


class Commit3cV4IntegrityTests(unittest.TestCase):
    """Lazy FORMAT_V4 loads: O(d) live-sum bounds at load, one full raw-row scan before any write."""

    def _saved(self, td: str, *, withdraw: int = 2) -> tuple[Path, HashingEncoder]:
        enc = HashingEncoder(dim=32, seed=17)
        atlas = _q8_atlas(enc, 20)
        atlas.maintain(withdraw_sources=[f"doc_{i:02d}.txt" for i in range(withdraw)])  # tombstones, no rotation
        d = Path(td) / "idx"
        atlas.save(d)
        return d, enc

    @staticmethod
    def _adir(d: Path) -> Path:
        return d / _manifest(d)["arrays_dir"]

    def test_fresh_build_is_validated_and_lazy_load_is_not(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d, enc = self._saved(td)
            snap = AtlasSnapshot.load(d)
            self.assertFalse(snap._raw_q8_validated)
            self.assertTrue(_q8_atlas(enc, 4).snapshot._raw_q8_validated)
            self.assertFalse(snap._fork_mutable()._raw_q8_validated)  # the flag travels with forks
            snap.save(Path(td) / "copy")
            self.assertTrue(snap._raw_q8_validated)

    def test_corrupt_tombstone_blocks_write_paths_but_not_serving(self) -> None:
        for mmap in (False, True):
            with self.subTest(mmap=mmap), tempfile.TemporaryDirectory() as td:
                d, enc = self._saved(td)
                adir = self._adir(d)
                active = np.load(adir / "active.npy")
                dead = int(np.flatnonzero(~active)[0])
                raw = np.load(adir / "raw_x_q8.npy")
                raw[dead, 0] = -128  # a retired row: no decode ever touches it
                np.save(adir / "raw_x_q8.npy", raw)
                atlas = Atlas.load(d, enc, mmap=mmap)
                self.assertTrue(atlas.orient("ledger beta_1", k=3).pointers)  # serving never scans raw_x_q8
                with self.assertRaises(ValueError):
                    atlas.maintain(add_or_edit_sources=[("new.txt", b"fresh ledger record for beta_1\n")])
                with self.assertRaises(ValueError):
                    atlas.snapshot.apply_whitening()
                with self.assertRaises(ValueError):
                    atlas.snapshot.save(Path(td) / "copy")
                self.assertFalse(atlas.snapshot._raw_q8_validated)
                del atlas
                gc.collect()

    def test_rigged_live_sum_is_caught(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d, enc = self._saved(td)
            adir = self._adir(d)
            live = np.load(adir / "live_x_sum.npy")
            n_active = int(np.load(adir / "active.npy").sum())
            rigged = live.copy()
            rigged[0] += 0.5  # inside the norm bound: only the full scan sees it
            np.save(adir / "live_x_sum.npy", rigged)
            atlas = Atlas.load(d, enc)
            self.assertTrue(atlas.orient("ledger beta_1", k=3).pointers)
            with self.assertRaisesRegex(ValueError, "live_x_sum"):
                atlas.snapshot.save(Path(td) / "copy")
            with self.assertRaisesRegex(ValueError, "live_x_sum"):
                atlas.maintain(withdraw_sources=["doc_05.txt"])
            del atlas
            gc.collect()
            over = np.zeros_like(live)
            over[0] = n_active * 1.01  # beyond any sum of n_active unit rows
            np.save(adir / "live_x_sum.npy", over)
            with self.assertRaisesRegex(ValueError, "norm"):
                AtlasSnapshot.load(d)

    def test_empty_active_set_requires_exact_zero_live_sum(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d, enc = self._saved(td, withdraw=20)  # every source withdrawn without a rotation
            adir = self._adir(d)
            self.assertFalse(np.load(adir / "live_x_sum.npy").any())  # residue never persisted
            AtlasSnapshot.load(d)
            tiny = np.zeros(32)
            tiny[3] = 1e-12
            np.save(adir / "live_x_sum.npy", tiny)
            with self.assertRaisesRegex(ValueError, "zero"):
                AtlasSnapshot.load(d)

    def test_malformed_active_mask_fails_closed_at_load(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d, _ = self._saved(td)
            adir = self._adir(d)
            active = np.load(adir / "active.npy")
            dead = int(np.flatnonzero(~active)[0])
            flipped = active.copy()
            flipped[dead] = True  # in-length tombstone revival: disagrees with the manifest n_active
            for bad, msg in ((np.append(active, True), "shape"), (active.astype(np.int8), "bool"),
                             (active[:-1], "shape"), (flipped, "n_active")):
                with self.subTest(msg=msg, n=len(bad)):
                    np.save(adir / "active.npy", bad)
                    for load_dense in (True, False):
                        with self.assertRaisesRegex(ValueError, msg):
                            AtlasSnapshot.load(d, load_dense=load_dense)
            np.save(adir / "active.npy", active)
            AtlasSnapshot.load(d)

    def test_rotation_reuses_decoded_rows_and_freeze_locks_z(self) -> None:
        enc = HashingEncoder(dim=32, seed=17)
        atlas = _q8_atlas(enc, 12)
        snap = atlas.snapshot
        with patch.object(AtlasSnapshot, "_recompute_live_x_sum", side_effect=AssertionError("second decode")):
            atlas.apply_whitening()
        snap = atlas.snapshot
        act = np.flatnonzero(snap._active[: snap._n])
        np.testing.assert_allclose(snap._live_x_sum, snap._recompute_live_x_sum(act), atol=1e-9)
        view = snap.freeze()
        self.assertFalse(snap._Zb.flags.writeable)
        self.assertFalse(snap._Zb_inv.flags.writeable)
        z_before = np.array(view._Zb[: view._n])
        atlas.maintain(add_or_edit_sources=[("new.txt", b"fresh ledger record for beta_1\n")], rotate_epoch=True)
        np.testing.assert_array_equal(view._Zb[: view._n], z_before)  # the frozen view never moved
        self.assertTrue(atlas.orient("ledger beta_1", k=3).pointers)


# --------------------------------------------------------------------------- content-addressed encoder reuse
from contextlib import contextmanager  # noqa: E402
import json as _json  # noqa: E402
import random as _random  # noqa: E402

from atlas import snapshot as _snap_mod  # noqa: E402
from atlas.chunk import chunk_bytes as _chunk_bytes  # noqa: E402

_R_WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda omicron sigma tau upsilon "
            "ledger vault routing quota refund telemetry").split()


def _r_para(tag: str, n: int = 55) -> str:
    rng = _random.Random(tag)
    return " ".join(rng.choice(_R_WORDS) for _ in range(n)) + f" ({tag})."


def _r_doc(name: str, k: int = 8) -> bytes:
    return "\n\n".join(_r_para(f"{name}-{i}") for i in range(k)).encode()


def _r_sources() -> list[tuple[str, bytes]]:
    return [(f"src/{n}.txt", _r_doc(n)) for n in ("alpha", "beta", "gamma", "delta")]


class _Counting:
    """Count encode_units inputs on one encoder instance (its exact type, hence its reuse eligibility, is kept)."""

    def __init__(self, enc: HashingEncoder) -> None:
        self.enc, self.calls = enc, []
        orig = enc.encode_units

        def counted(texts, **kw):
            self.calls.append(len(texts))
            return orig(texts, **kw)

        enc.encode_units = counted  # instance attribute: type(enc) stays HashingEncoder

    @property
    def encoded(self) -> int:
        return sum(self.calls)


@contextmanager
def _lookup(enabled: bool):
    with patch.object(_snap_mod, "_REUSE_LOOKUP", enabled):
        yield


def _units_of(sources: list[tuple[str, bytes]], tv: int = 3) -> list:
    out = []
    for sid, data in sources:
        out.extend(_snap_mod._sanitized_units(_chunk_bytes(sid, data), data, tv))
    return out


def _full_state(snap: AtlasSnapshot) -> tuple:
    """Everything a maintained snapshot exposes (columns, pointers, bindings, provenance, moments)."""
    moments = _moment_state(snap)
    if moments is not None:
        moments = (sorted(moments["paths"].items()), sorted(moments["contributions"].items()),
                   {b: (None if s is None else (np.asarray(s[0]).tobytes(), np.asarray(s[1]).tobytes(), s[2]))
                    for b, s in moments["blocks"].items()})
    return (
        _view_digest(snap),
        [snap._pointer_at(u).binding_sha256 for u in range(snap._n)],
        _json.dumps(snap.source_census, sort_keys=True, default=list),
        list(map(list, snap.retired_occurrences)), snap.next_occurrence_id,
        sorted(snap._active_line_hashes.items()),
        moments,
    )


class EncoderReuseTests(unittest.TestCase):
    """Maintain with reuse must equal maintain without reuse bit for bit (hashing encoder)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        gc.collect()
        self._tmp.cleanup()

    def _twins(self, sources=None, **kw):
        sources = _r_sources() if sources is None else sources
        a = AtlasSnapshot.build_from_sources(sources, HashingEncoder(dim=64), **kw)
        b = AtlasSnapshot.build_from_sources(sources, HashingEncoder(dim=64), **kw)
        return a, b

    def _step(self, on: AtlasSnapshot, off: AtlasSnapshot, **maintain_kw) -> tuple[int, int]:
        """Apply one maintain to both twins (reuse on / lookup off); return (encoded_on, encoded_off)."""
        enc_on, enc_off = _Counting(HashingEncoder(dim=64)), _Counting(HashingEncoder(dim=64))
        with _lookup(True):
            on.maintain(encoder=enc_on.enc, **maintain_kw)
        with _lookup(False):
            off.maintain(encoder=enc_off.enc, **maintain_kw)
        self.assertEqual(_full_state(on), _full_state(off))
        self.assertTrue(np.array_equal(on._reuse_keys, off._reuse_keys))
        return enc_on.encoded, enc_off.encoded

    def _expected_hits(self, snap: AtlasSnapshot, sid: str, data: bytes) -> int:
        """Independent oracle: new units whose (source, raw sha, sanitized text) an active row already had."""
        old = {(u.source_id, u.sha256, u.text) for s in snap.source_to_units for u in
               _units_of([(s, self._bytes[s])]) if s == sid}
        return sum((u.source_id, u.sha256, u.text) in old for u in _units_of([(sid, data)]))

    def test_moved_and_duplicated_chunks_reuse_bit_identically(self) -> None:
        on, off = self._twins()
        self._bytes = dict(_r_sources())
        paras = self._bytes["src/beta.txt"].decode().split("\n\n")
        moved = "\n\n".join([paras[5], paras[0], paras[0], "a brand new paragraph about quota drift"] + paras[1:5] + paras[6:])
        new = moved.encode()
        want_hits = self._expected_hits(on, "src/beta.txt", new)
        n_new = len(_units_of([("src/beta.txt", new)]))
        self.assertGreater(want_hits, 0)
        self.assertLess(want_hits, n_new)
        enc_on, enc_off = self._step(on, off, add_or_edit_sources=[("src/beta.txt", new)])
        self.assertEqual(enc_off, n_new)
        self.assertEqual(enc_on, n_new - want_hits)
        self.assertEqual(on._reuse_keys.shape, (on._n_active, 32))

    def test_all_hit_batch_never_calls_encoder_but_appends_fresh_units(self) -> None:
        on, off = self._twins()
        data = dict(_r_sources())["src/gamma.txt"]
        old_uids = list(on.source_to_units["src/gamma.txt"])
        v0 = on.data_version
        enc = HashingEncoder(dim=64)
        enc.encode_units = lambda *a, **k: self.fail("encoder called on an all-hit batch")
        on.maintain(add_or_edit_sources=[("src/gamma.txt", data)], encoder=enc)
        with _lookup(False):
            off.maintain(add_or_edit_sources=[("src/gamma.txt", data)], encoder=HashingEncoder(dim=64))
        self.assertEqual(_full_state(on), _full_state(off))
        new_uids = on.source_to_units["src/gamma.txt"]
        self.assertEqual(len(new_uids), len(old_uids))
        self.assertTrue(min(new_uids) > max(old_uids))  # fresh UIDs and pointers, hits included
        self.assertFalse(any(on._is_active(u) for u in old_uids))
        self.assertEqual(on.data_version, v0 + 1)
        self.assertEqual({on._pointer_at(u).data_version for u in new_uids}, {v0 + 1})
        for u_old, u_new in zip(old_uids, new_uids):  # vectors copied verbatim, never renormalized
            np.testing.assert_array_equal(on._X[u_new], on._X[u_old])
            a, b = int(on._mv_off[u_old]), int(on._mv_off[u_old + 1])
            c, d = int(on._mv_off[u_new]), int(on._mv_off[u_new + 1])
            np.testing.assert_array_equal(on._mvq[c:d], on._mvq[a:b])
            np.testing.assert_array_equal(on._mvs[c:d], on._mvs[a:b])

    def test_rename_reuses_nothing(self) -> None:
        on, off = self._twins()
        data = dict(_r_sources())["src/alpha.txt"]
        enc_on, enc_off = self._step(on, off, add_or_edit_sources=[("src/renamed.txt", data)],
                                     withdraw_sources=["src/alpha.txt"])
        self.assertEqual(enc_on, enc_off)
        self.assertEqual(enc_on, len(_units_of([("src/renamed.txt", data)])))

    def test_cross_boundary_redaction_change_is_a_miss(self) -> None:
        rng = _random.Random(1)
        head = (" ".join(rng.choice(_R_WORDS[:10]) for _ in range(120)) + "\n").encode()
        tok = "_".join(rng.choice(_R_WORDS[:10]) for _ in range(300))
        v1 = head + ("plain_" + tok).encode() + b"\n" + head
        v2 = head + ("ghp_a_" + tok).encode() + b"\n" + head  # a token prefix redacts every later chunk of it
        u1, u2 = _units_of([("f.txt", v1)]), _units_of([("f.txt", v2)])
        same_raw_diff_text = [i for i, (a, b) in enumerate(zip(u1, u2))
                              if a.sha256 == b.sha256 and a.byte_start == b.byte_start and a.text != b.text]
        self.assertTrue(same_raw_diff_text, "premise: an unchanged raw chunk whose sanitized view changed")
        on, off = self._twins([("f.txt", v1), ("g.txt", _r_doc("g"))])
        enc_on, enc_off = self._step(on, off, add_or_edit_sources=[("f.txt", v2)])
        identical = sum(a.sha256 == b.sha256 and a.text == b.text for a, b in zip(u1, u2))
        self.assertEqual(enc_off, len(u2))
        self.assertEqual(enc_on, len(u2) - identical)
        self.assertGreater(identical, 0)

    def test_changed_configuration_reuses_nothing(self) -> None:
        data = dict(_r_sources())["src/delta.txt"] + b"\n\nappended tail paragraph"
        on, off = self._twins()
        enc_on, enc_off = self._step(on, off, add_or_edit_sources=[("src/delta.txt", data)], max_subspans=2)
        self.assertEqual(enc_on, enc_off)
        on, off = self._twins()
        with patch.object(_snap_mod, "_encoder_fingerprint", lambda enc: "another-encoder-recipe"):
            enc_on, enc_off = self._step(on, off, add_or_edit_sources=[("src/delta.txt", data)])
        self.assertEqual(enc_on, enc_off)

    def test_withdrawal_then_readdition_reuses_nothing(self) -> None:
        on, off = self._twins()
        data = dict(_r_sources())["src/beta.txt"]
        self._step(on, off, withdraw_sources=["src/beta.txt"])
        self.assertEqual(on._reuse_keys.shape, (on._n_active, 32))
        enc_on, enc_off = self._step(on, off, add_or_edit_sources=[("src/beta.txt", data)])
        self.assertEqual(enc_on, enc_off)
        self.assertEqual(enc_on, len(_units_of([("src/beta.txt", data)])))

    def test_rotation_with_hits(self) -> None:
        on, off = self._twins()
        data = dict(_r_sources())["src/alpha.txt"] + b"\n\nrotation tail paragraph"
        enc_on, enc_off = self._step(on, off, add_or_edit_sources=[("src/alpha.txt", data)], rotate_epoch=True)
        self.assertLess(enc_on, enc_off)
        self.assertEqual(on.epoch_id, 2)

    def test_chained_maintains_with_save_and_mmap_reload_stay_aligned(self) -> None:
        src = dict(_r_sources())
        on, off = self._twins()
        d_on, d_off = self.tmp / "on", self.tmp / "off"
        steps = [
            dict(add_or_edit_sources=[("src/alpha.txt", src["src/alpha.txt"] + b"\n\nedit one")],
                 withdraw_sources=["src/gamma.txt"]),
            dict(add_or_edit_sources=[("src/beta.txt", b"\n\n".join(src["src/beta.txt"].split(b"\n\n")[::-1]))]),
            dict(add_or_edit_sources=[("src/gamma.txt", src["src/gamma.txt"])], withdraw_sources=["src/delta.txt"]),
            dict(add_or_edit_sources=[("src/alpha.txt", src["src/alpha.txt"])], rotate_epoch=True),
        ]
        current = dict(src)
        total_on = total_off = 0
        for i, kw in enumerate(steps):
            e_on, e_off = self._step(on, off, **kw)
            total_on, total_off = total_on + e_on, total_off + e_off
            for sid in kw.get("withdraw_sources", ()):
                current.pop(sid)
            current.update(dict(kw.get("add_or_edit_sources", ())))
            # Independent oracle: the table equals keys recomputed from scratch for every active pointer.
            fresh = AtlasSnapshot.build_from_sources(sorted(current.items()), HashingEncoder(dim=64))
            want = {(p.source_id, p.byte_start, p.byte_end): fresh._reuse_keys[j].tobytes()
                    for j, p in enumerate(fresh._pointer_at(u) for u in sorted(fresh.active_ids))}
            got = {(p.source_id, p.byte_start, p.byte_end): on._reuse_keys[j].tobytes()
                   for j, p in enumerate(on._pointer_at(u) for u in sorted(on.active_ids))}
            self.assertEqual(got, want, f"step {i}")
            if i in (1, 2):
                on.save(d_on)
                off.save(d_off)
                on, off = AtlasSnapshot.load(d_on, mmap=True), AtlasSnapshot.load(d_off, mmap=True)
                self.assertIsNotNone(on._reuse_keys)
                self.assertEqual(_full_state(on), _full_state(off))
        self.assertLess(total_on, total_off)

    def test_legacy_or_invalid_tables_disable_reuse(self) -> None:
        data = dict(_r_sources())["src/alpha.txt"] + b"\n\nlegacy tail"
        n_new = len(_units_of([("src/alpha.txt", data)]))
        mutations = {
            "missing_meta": lambda d, m: m.pop("reuse_keys"),
            "bad_checksum": lambda d, m: m["reuse_keys"].update(sha256="0" * 64),
            "wrong_rows": lambda d, m: m["reuse_keys"].update(rows=m["reuse_keys"]["rows"] + 1),
            "missing_file": lambda d, m: (d / m["arrays_dir"] / "reuse_keys.npy").unlink(),
        }
        for name, mutate in mutations.items():
            with self.subTest(name):
                on, off = self._twins()
                d_on, d_off = self.tmp / f"{name}_on", self.tmp / f"{name}_off"
                on.save(d_on)
                off.save(d_off)
                for d in (d_on, d_off):
                    m = _json.loads((d / "manifest.json").read_text(encoding="utf-8"))
                    self.assertIn("reuse_keys", m)
                    mutate(d, m)
                    (d / "manifest.json").write_text(_json.dumps(m), encoding="utf-8")
                on, off = AtlasSnapshot.load(d_on), AtlasSnapshot.load(d_off)
                self.assertIsNone(on._reuse_keys)
                enc_on, enc_off = self._step(on, off, add_or_edit_sources=[("src/alpha.txt", data)])
                self.assertEqual((enc_on, enc_off), (n_new, n_new))
                self.assertIsNone(on._reuse_keys)  # stays disabled: no partial table is ever minted
                on.save(d_on)
                self.assertNotIn("reuse_keys", _json.loads((d_on / "manifest.json").read_text(encoding="utf-8")))

    def test_malformed_key_files_fall_back_to_full_encoding(self) -> None:
        data = dict(_r_sources())["src/alpha.txt"] + b"\n\nmalformed tail"
        n_new = len(_units_of([("src/alpha.txt", data)]))

        def npz(path: Path) -> None:  # a real NumPy container, but an archive instead of an array
            keys = np.load(path)
            with open(path, "wb") as fh:
                np.savez(fh, keys=keys)

        corruptions = {
            "empty": lambda f: f.write_bytes(b""),
            "truncated": lambda f: f.write_bytes(f.read_bytes()[: len(f.read_bytes()) // 2]),
            "header_only": lambda f: f.write_bytes(f.read_bytes()[:128]),
            "wrong_container": npz,
            "pickled_object": lambda f: np.save(f, np.array([{"k": 1}], dtype=object), allow_pickle=True),
            "wrong_dtype": lambda f: np.save(f, np.load(f).astype(np.int16)),
        }
        for name, corrupt in corruptions.items():
            with self.subTest(name):
                on, off = self._twins()
                d_on, d_off = self.tmp / f"bad_{name}_on", self.tmp / f"bad_{name}_off"
                on.save(d_on)
                off.save(d_off)
                for d in (d_on, d_off):
                    m = _json.loads((d / "manifest.json").read_text(encoding="utf-8"))
                    corrupt(d / m["arrays_dir"] / "reuse_keys.npy")
                on, off = AtlasSnapshot.load(d_on), AtlasSnapshot.load(d_off)  # authoritative columns still load
                self.assertIsNone(on._reuse_keys)
                enc_on, enc_off = self._step(on, off, add_or_edit_sources=[("src/alpha.txt", data)])
                self.assertEqual((enc_on, enc_off), (n_new, n_new))

    def test_recipe_change_during_encode_reencodes_the_batch_and_mints_no_table(self) -> None:
        on, off = self._twins()
        self._bytes = dict(_r_sources())
        paras = self._bytes["src/beta.txt"].decode().split("\n\n")
        new = "\n\n".join([paras[5], paras[0], paras[0], "a brand new paragraph about quota drift"]
                            + paras[1:5] + paras[6:]).encode()  # as in the moved/duplicated reuse test
        n_new = len(_units_of([("src/beta.txt", new)]))
        want_hits = self._expected_hits(on, "src/beta.txt", new)
        self.assertGreater(want_hits, 0)
        real, calls = _snap_mod._encoder_fingerprint, []

        def fingerprint(enc):  # the recipe changes between the pre-encode bind and the post-encode re-check
            calls.append(1)
            return real(enc) if len(calls) == 1 else "recipe-changed-mid-encode"

        before_state = _full_state(on)
        counting = _Counting(HashingEncoder(dim=64))
        with patch.object(_snap_mod, "_encoder_fingerprint", fingerprint):
            with self.assertRaisesRegex(ValueError, "ambient precision drift"):
                on.maintain(add_or_edit_sources=[("src/beta.txt", new)], encoder=counting.enc)
        self.assertEqual(len(calls), 2)
        # Fail-closed abort: prior snapshot stays completely intact (never mixed with drifted vectors).
        self.assertEqual(counting.calls, [n_new - want_hits])
        self.assertEqual(_full_state(on), before_state)
        self.assertIsNotNone(on._reuse_keys)
        calls.clear()
        with patch.object(_snap_mod, "_encoder_fingerprint", fingerprint):
            with self.assertRaisesRegex(ValueError, "ambient precision drift"):
                AtlasSnapshot.build_from_sources(_r_sources(), HashingEncoder(dim=64))
        self.assertEqual(len(calls), 2)

    def test_int8_save_never_persists_a_reuse_table(self) -> None:
        q8 = AtlasSnapshot.build_from_sources(_r_sources(), HashingEncoder(dim=64), dense_storage="int8")
        q8._reuse_keys = np.ones((q8._n_active, 32), dtype=np.uint8)  # a stray table must never reach disk
        q8.save(self.tmp / "q8")
        meta = _json.loads((self.tmp / "q8" / "manifest.json").read_text(encoding="utf-8"))
        self.assertNotIn("reuse_keys", meta)
        self.assertFalse((self.tmp / "q8" / meta["arrays_dir"] / "reuse_keys.npy").exists())

    def test_precomputed_int8_and_unsupported_encoders_never_reuse(self) -> None:
        srcs = _r_sources()
        units = _units_of(srcs)
        enc = HashingEncoder(dim=64)
        r, mv = enc.encode_units([u.text for u in units])
        self.assertIsNone(AtlasSnapshot.build_from_precomputed(units, r, mv, redacted_text_provenance=True,
                                                               tokenizer_version=3)._reuse_keys)
        q8 = AtlasSnapshot.build_from_sources(srcs, HashingEncoder(dim=64), dense_storage="int8")
        self.assertIsNone(q8._reuse_keys)

        class Sub(HashingEncoder):
            pass

        snap = AtlasSnapshot.build_from_sources(srcs, Sub(dim=64))
        self.assertIsNone(snap._reuse_keys)
        on, off = self._twins()
        sub = _Counting(Sub(dim=64))
        data = dict(srcs)["src/beta.txt"]
        on.maintain(add_or_edit_sources=[("src/beta.txt", data)], encoder=sub.enc)
        self.assertEqual(sub.encoded, len(_units_of([("src/beta.txt", data)])))
        self.assertIsNone(on._reuse_keys)
        with _lookup(False):
            off.maintain(add_or_edit_sources=[("src/beta.txt", data)], encoder=Sub(dim=64))
        self.assertEqual(_full_state(on), _full_state(off))

    def test_withheld_paths_get_no_key_and_never_reuse(self) -> None:
        secret = "ghp_x/notes.txt"
        self.assertTrue(_snap_mod.is_withheld_path(secret))
        srcs = _r_sources() + [(secret, _r_doc("secret"))]
        on, off = self._twins(srcs)
        rows = [on._reuse_keys[j] for j, u in enumerate(sorted(on.active_ids))
                if on._pointer_at(u).source_id == secret]
        self.assertTrue(rows and not any(r.any() for r in rows))
        enc_on, enc_off = self._step(on, off, add_or_edit_sources=[(secret, dict(srcs)[secret])])
        self.assertEqual(enc_on, enc_off)

    def test_injected_commit_failure_keeps_disk_and_live_table(self) -> None:
        d = self.tmp / "atlas"
        enc = HashingEncoder(dim=64)
        atlas = Atlas(AtlasSnapshot.build_from_sources(_r_sources(), enc), enc)
        atlas.save(d)
        manifest_before = (d / "manifest.json").read_bytes()
        keys_before = atlas.snapshot._reuse_keys
        data = dict(_r_sources())["src/beta.txt"] + b"\n\ncommit failure tail"

        def boom() -> None:
            raise RuntimeError("injected commit failure")

        with self.assertRaisesRegex(RuntimeError, "injected"):
            atlas.maintain(add_or_edit_sources=[("src/beta.txt", data)], persist_dir=d, before_commit=boom)
        self.assertEqual((d / "manifest.json").read_bytes(), manifest_before)
        self.assertIs(atlas.snapshot._reuse_keys, keys_before)
        counting = _Counting(enc)
        atlas.maintain(add_or_edit_sources=[("src/beta.txt", data)], persist_dir=d)
        n_new = len(_units_of([("src/beta.txt", data)]))
        self.assertLess(counting.encoded, n_new)
        twin = AtlasSnapshot.build_from_sources(_r_sources(), HashingEncoder(dim=64))
        with _lookup(False):
            twin.maintain(add_or_edit_sources=[("src/beta.txt", data)], encoder=HashingEncoder(dim=64))
        twin.save(self.tmp / "twin")
        reloaded, twin = AtlasSnapshot.load(d), AtlasSnapshot.load(self.tmp / "twin")
        self.assertEqual(_full_state(reloaded), _full_state(twin))
        self.assertTrue(np.array_equal(reloaded._reuse_keys, twin._reuse_keys))


# --------------------------------------------------------------------------- Stage 3: pinned active membership

class _MembershipOnly:
    """Membership-only provider: iteration or sizing during transport is a corpus scan and fails."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def __contains__(self, uid: object) -> bool:
        return uid in self.inner

    def __iter__(self):
        raise AssertionError("membership provider iterated")

    def __len__(self) -> int:
        raise AssertionError("membership provider sized")


def _pinned_active(active: list[int], n: int):
    from atlas.engine import _PinnedActive

    ids = np.asarray(active, dtype=np.int32)
    id_to_pos = np.full(n, -1, dtype=np.int32)
    id_to_pos[ids] = np.arange(ids.size, dtype=np.int32)
    ids.setflags(write=False)
    id_to_pos.setflags(write=False)
    return _PinnedActive(ids, id_to_pos)


def _membership_answers(provider, n: int) -> list[bool]:
    return [u in provider for u in range(-1, n + 2)]


_HEAP_BOUND = 64 * 1024  # bytes of Python heap a membership path may retain, independent of corpus size


def _retained_python_bytes(fn):
    """`(fn(), Python-heap bytes still referenced afterwards)`; the result stays alive across both snapshots.
    Snapshot diffs only: a caller's tracing and its peak are never stopped or reset (no `reset_peak`)."""
    import tracemalloc

    owner = not tracemalloc.is_tracing()
    if owner:
        tracemalloc.start()
    try:
        heap = [tracemalloc.DomainFilter(True, 0)]  # domain 0 = Python objects; NumPy buffers trace elsewhere
        gc.collect()
        before = tracemalloc.take_snapshot().filter_traces(heap)
        out = fn()
        after = tracemalloc.take_snapshot().filter_traces(heap)
        return out, sum(s.size_diff for s in after.compare_to(before, "filename"))
    finally:
        if owner:
            tracemalloc.stop()


def _bulk_atlas(n: int) -> Atlas:
    """Real `n`-unit atlas built cheaply: precomputed unit vectors, one-token texts, no graph edges."""
    from atlas.chunk import RawUnit

    vecs = np.random.default_rng(n).standard_normal((n, 8)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    sids = [f"s{i}.txt" for i in range(16)]
    svs = [f"{i:016x}" for i in range(16)]
    shas = [f"{i:064x}" for i in range(16)]
    units = [RawUnit(source_id=sids[i & 15], source_version=svs[i & 15], byte_start=0, byte_end=10,
                     sha256=shas[i & 15], text="x") for i in range(n)]
    enc = HashingEncoder(dim=8)
    snap = AtlasSnapshot.build_from_precomputed(units, vecs, vecs[:, None, :], encoder_id=enc.model_id, max_degree=0)
    return Atlas(snap, enc)


class Stage3PinnedMembershipTests(unittest.TestCase):
    # Gapped generation over unit ids 0..7: active {0, 2, 5, 7}; 1, 3, 4, 6 withdrawn.
    ACTIVE = (0, 2, 5, 7)
    OKW = dict(k=3, n_seeds=2, steps=2, alpha=0.45, frontier_cap=64, edge_budget=4096, transport_quota=2,
               empty_seed_floor=0.0, drop_warn_threshold=0.35)

    def _gapped_atlas(self) -> tuple[Atlas, Any, Any]:
        """(atlas, full generation with every unit 0..7 active, gapped head generation)."""
        enc = HashingEncoder(dim=48, seed=38)
        atlas = Atlas(AtlasSnapshot.build_from_sources(_corpus(8), enc), enc)
        full = atlas.head().payload
        self.assertEqual(list(full.active_set), list(range(8)))
        gone = [full.pointers[u].source_id for u in range(8) if u not in self.ACTIVE]
        atlas.maintain(withdraw_sources=gone)
        return atlas, full, atlas.head().payload

    def test_membership_matrix_is_exact_across_every_pinned_provider(self) -> None:
        from atlas.engine import _EligibleUnits, _PinnedActive, _ensure_cartography, _safe_follow_units

        atlas, full, st = self._gapped_atlas()
        act = st.active_set
        self.assertIsInstance(act, _PinnedActive)
        for shared in (st.pointers._active_set, st.sparse_signatures._active_set,
                       st.postings._active_set, st.rows._active_ids):
            self.assertIs(shared, act)  # ONE provider instance per pin
        self.assertEqual(list(act), list(self.ACTIVE))
        self.assertTrue(all(type(u) is int for u in act))
        self.assertEqual(len(act), 4)
        self.assertEqual(len(st.pointers), 4)
        self.assertEqual(sorted(st.pointers), list(self.ACTIVE))
        excluded = _EligibleUnits(act, frozenset({2, 6}))
        cases = [
            (0, True), (2, True), (7, True), (np.int32(5), True), (np.int64(7), True), (np.uint64(2), True),
            (1, False), (3, False), (6, False), (-1, False), (8, False), (10**30, False),
            (np.int64(-2), False), (np.uint64(2**63 + 5), False),
            (False, True), (True, False),  # Python bool keeps int semantics: units 0 and 1
            (np.bool_(False), False), (np.bool_(True), False), (2.0, False), (1.5, False), ("2", False),
            (None, False), (np.array([0]), False), (np.array(2), False), (np.timedelta64(0), False),
            (np.timedelta64(2), False), ([], False), ({}, False), (object(), False),
        ]
        for uid, expected in cases:
            with self.subTest(uid=repr(uid)):
                self.assertIs(uid in act, expected)
                self.assertIs(uid in st.pointers, expected)
                self.assertIs(uid in st.sparse_signatures, expected)
                self.assertIs(uid in st.rows, expected)  # Mapping's self[int(key)] probe would admit 2.0, "2"
                self.assertIs(uid in excluded, expected and int(uid) != 2)
        self.assertNotIn(2, excluded)
        self.assertIn(5, excluded)
        self.assertNotIn(6, excluded)  # withdrawn AND excluded
        with self.assertRaises(TypeError):
            iter(excluded)  # membership-only: no iteration surface
        for u in self.ACTIVE:
            self.assertEqual(st.pointers[u].unit_id, u)
            self.assertIsInstance(st.rows[u], MappingProxyType)
        self.assertEqual(st.pointers[False].unit_id, 0)  # lookup still converts through int(uid)
        for u in (1, 3, 6):
            with self.assertRaises(KeyError):
                st.pointers[u]
            with self.assertRaises(KeyError):
                st.rows[u]
        n_terms = 0
        for term in st.postings:
            for uid, _ in st.postings[term]:
                self.assertIn(uid, self.ACTIVE)
                n_terms += 1
        self.assertGreater(n_terms, 0)
        # Generation where unit 1 IS active: Python True is unit 1 and np.bool_ never is. Every id lookup
        # converts through int(uid) before NumPy indexing (`arr[True]` is a 2-D view, not element 1).
        for uid, expected in ((True, True), (False, True), (np.bool_(True), False), (np.bool_(False), False)):
            for provider in (full.active_set, full.pointers, full.sparse_signatures, full.rows):
                self.assertIs(uid in provider, expected)
        self.assertEqual((full.pointers[True].unit_id, full.pointers[False].unit_id), (1, 0))
        self.assertEqual(dict(full.rows[True]), dict(full.rows[1]))
        _ensure_cartography(full)
        self.assertEqual(_safe_follow_units(full, [True, False, np.bool_(True)]), {0, 1})
        bm25, none_suppressed = atlas._bm25_for(full), np.zeros(full.n_active, dtype=bool)
        for flag, uid in ((True, 1), (False, 0)):
            for exclude_sources in (True, False):
                with self.subTest(follow=flag, exclude_follow_sources=exclude_sources):
                    got = atlas._follow_neighbor_scores(full, bm25, [flag], none_suppressed, 3,
                                                        exclude_follow_sources=exclude_sources)
                    np.testing.assert_array_equal(got, atlas._follow_neighbor_scores(
                        full, bm25, [uid], none_suppressed, 3, exclude_follow_sources=exclude_sources))
        for active, n in (([], 0), ([], 3), ([0], 1), ([2], 4)):
            with self.subTest(active=active, n=n):
                p = _pinned_active(active, n)
                self.assertEqual(list(p), active)
                self.assertEqual(len(p), len(active))
                self.assertEqual(_membership_answers(p, n), [u in set(active) for u in range(-1, n + 2)])
                self.assertIs(False in p, 0 in active)

    def test_graph_transport_matches_materialized_reference_exactly(self) -> None:
        from atlas.engine import _EligibleUnits
        from atlas.transport import diffuse

        n, withdrawn = 12, {4, 9}
        active = [u for u in range(n) if u not in withdrawn]
        rows = {
            0: {1: 0.9, 2: 0.6, 4: 0.8, 5: 0.2}, 1: {3: 0.7, 2: 0.5, 9: 0.4}, 2: {3: 0.6, 6: 0.3},
            3: {7: 1.0, 1: 0.2}, 5: {6: 0.5, 7: 0.5}, 6: {}, 7: {8: 0.9, 3: 0.1}, 8: {10: 1.0},
            10: {11: 0.4, 0: 0.1}, 11: {},
        }
        rows = {u: rows.get(u, {}) for u in active}
        provider = _pinned_active(active, n)
        seeds = {0: 0.7, 2: 0.2, 5: 0.1}
        full = diffuse(seeds, rows, frozenset(active), steps=4)
        cases = [
            ("none", seeds, frozenset(), {}),
            ("seed", seeds, frozenset({0}), {}),
            ("dest", seeds, frozenset({3, 6}), {}),
            ("all_dest", seeds, frozenset(active) - set(seeds), {}),
            ("zero_steps", seeds, frozenset({2}), {"steps": 0}),
            ("prune", seeds, frozenset({1}), {"cap": 3}),
            ("exact_budget", seeds, frozenset(), {"edge_budget": full.edges_examined}),
            ("short_budget", seeds, frozenset(), {"edge_budget": full.edges_examined - 3}),
            ("dangling_only", {6: 1.0, 11: 1.0}, frozenset(), {}),
        ]
        partial_seen = False
        for name, sd, excl, kw in cases:
            with self.subTest(case=name):
                kw = {"steps": 4, **kw}
                ref = diffuse(sd, rows, frozenset(active) - excl, **kw)
                live = provider if not excl else _EligibleUnits(provider, excl)
                got = diffuse(sd, rows, _MembershipOnly(live), **kw)
                self.assertEqual(got, ref)  # frontier order/mass, drops, expanded, reached, edges, partial
                self.assertFalse(ref.reached & withdrawn)
                partial_seen |= ref.partial
        self.assertTrue(partial_seen)
        self.assertTrue(full.reached & {3, 7})

    def test_orient_graph_eligibility_is_membership_minus_exclusions(self) -> None:
        import atlas.engine as engine

        atlas, _, st = self._gapped_atlas()
        seen: list[Any] = []
        real = engine.diffuse

        def spy(seed_w, rows, active, **kw):
            seen.append(active)
            return real(seed_w, rows, _MembershipOnly(active), **kw)

        q = "ledger subsystem beta_0 marker"
        vec = atlas.encoder.encode_queries([q])[0]
        okw = self.OKW
        engine._ensure_cartography(st)
        with patch.object(engine, "diffuse", spy):
            plain = atlas._orient_once(q, vec, st, **okw)
            withdrawn_excl = atlas._orient_once(q, vec, st, exclude_units={1, np.int64(6)}, **okw)
            excl = atlas._orient_once(q, vec, st, exclude_units={0, True}, **okw)
        self.assertIs(seen[0], st.active_set)
        self.assertIsInstance(seen[2], engine._EligibleUnits)
        self.assertIs(seen[2].active, st.active_set)
        self.assertEqual(seen[2].excluded, frozenset({0, 1}))
        self.assertEqual(_pointer_rows(withdrawn_excl), _pointer_rows(plain))  # withdrawn ids are harmless
        self.assertTrue(plain.pointers)
        self.assertNotIn(0, [p.unit_id for p in excl.pointers])

    def test_orient_transport_reaches_through_a_dense_ineligible_graph_eligible_unit(self) -> None:
        import atlas.engine as engine

        enc = HashingEncoder(dim=48, seed=42)
        atlas = Atlas(AtlasSnapshot.build_from_sources(_corpus(10), enc), enc)
        st = atlas.head().payload
        engine._ensure_cartography(st)
        q = "ledger subsystem beta_0 marker"
        vec = enc.encode_queries([q])[0]
        okw = {**self.OKW, "n_seeds": 1}
        real = engine.diffuse
        first: list[dict[int, float]] = []
        with patch.object(engine, "diffuse",
                          lambda sw, rows, act, **kw: first.append(dict(sw)) or real(sw, rows, act, **kw)):
            atlas._orient_once(q, vec, st, **okw)
        (s,) = first[0]
        m, t, x = [u for u in st.active_ids.tolist() if u != s][:3]
        # Seed s reaches target t ONLY through m (no s -> t edge); m is dense-ineligible, graph-eligible.
        chain: dict[int, dict[int, float]] = {u: {} for u in st.active_ids.tolist()}
        chain[s], chain[m] = {m: 1.0}, {t: 1.0}
        for exclude in (None, {x}):
            with self.subTest(exclude=exclude):
                mask = st._pos_safe_mask.copy()  # the caller's dense mask must already drop the exclusions
                for u in (m, *(exclude or ())):
                    mask[int(st.id_to_pos[u])] = False
                dense_view = {u for u in chain if mask[int(st.id_to_pos[u])]}  # what `eligible_mask` admits
                calls: list[tuple[Any, ...]] = []

                def spy(sw, rows, active, **kw):
                    tr = real(sw, chain, _MembershipOnly(active), **kw)
                    calls.append((dict(sw), active, tr, real(sw, chain, dense_view, **kw)))
                    return tr

                with patch.object(engine, "diffuse", spy):
                    atlas._orient_once(q, vec, st, exclude_units=exclude, eligible_mask=mask, **okw)
                (seed_w, active, graph, masked), = calls
                self.assertEqual(set(seed_w), {s})
                self.assertNotIn(t, chain[s])
                self.assertIn(m, active)
                self.assertNotIn(m, dense_view)
                self.assertEqual(x not in active, exclude is not None)
                self.assertTrue({m, t} <= set(graph.reached))
                self.assertIn(t, dict(graph.frontier))
                self.assertNotIn(t, masked.reached)  # substituting the dense mask severs the only route

    def test_malformed_exclusions_fail_before_numpy_indexing(self) -> None:
        from atlas.engine import _normalize_exclusions

        atlas, _, st = self._gapped_atlas()
        n = len(st.id_to_pos)
        self.assertEqual(_normalize_exclusions([np.int32(2), 2, True, np.uint64(6)], n), frozenset({1, 2, 6}))
        self.assertEqual(_normalize_exclusions(None, n), frozenset())
        # An ndarray is iterated, never truth-tested: a one-element [0] is not dropped as falsy.
        self.assertEqual(_normalize_exclusions(np.array([0]), n), frozenset({0}))
        self.assertEqual(_normalize_exclusions(np.array([0, 2]), n), frozenset({0, 2}))
        self.assertEqual(_normalize_exclusions(np.array([], dtype=np.int64), n), frozenset())
        with self.assertRaises(TypeError):
            _normalize_exclusions(np.array([0.5]), n)
        q = "ledger subsystem"
        vec = atlas.encoder.encode_queries([q])[0]
        okw = {**self.OKW, "steps": 1}
        res = atlas._orient_once(q, vec, st, exclude_units=np.array([0]), **okw)
        self.assertNotIn(0, [p.unit_id for p in res.pointers])
        for bad, err in ((-1, ValueError), (n, ValueError), (10**30, ValueError), (1.5, TypeError), (2.0, TypeError),
                         ("0", TypeError), (None, TypeError), (np.bool_(True), TypeError),
                         (np.timedelta64(0), TypeError)):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(err):
                    _normalize_exclusions([0, bad], n)
                for mask in (None, st._pos_safe_mask):
                    with self.assertRaises(err):
                        atlas._orient_once(q, vec, st, exclude_units=[bad], eligible_mask=mask, **okw)

    def test_pin_capture_and_orient_never_materialize_the_snapshot_frozenset(self) -> None:
        def boom(self) -> frozenset[int]:
            raise AssertionError("active_frozenset called")

        enc = HashingEncoder(dim=48, seed=39)
        with patch.object(AtlasSnapshot, "active_frozenset", boom):
            atlas = Atlas(AtlasSnapshot.build_from_sources(_corpus(10), enc), enc)
            atlas.maintain(withdraw_sources=["doc_03.txt"])
            st = atlas.head().payload
            self.assertTrue(atlas.orient("ledger beta_1", k=4, empty_seed_floor=0.0).pointers)
            q = "vault marker"
            vec = enc.encode_queries([q])[0]
            self.assertTrue(atlas._orient_once(q, vec, st, exclude_units={1, 3}, **self.OKW).pointers)
        # The uncached compatibility method still answers exactly, and nothing caches it.
        self.assertEqual(atlas.snapshot.active_frozenset(), frozenset(st.active_set))
        self.assertNotIn("_active_fs", atlas.snapshot.__dict__)

    def test_membership_views_are_constant_space_in_corpus_size(self) -> None:
        from atlas.engine import _EligibleUnits, _normalize_exclusions, _PinnedActive

        for n_active in (10_000, 100_000, 1_000_000):
            ids = np.arange(0, 2 * n_active, 2, dtype=np.int32)
            id_to_pos = np.full(2 * n_active, -1, dtype=np.int32)
            id_to_pos[ids] = np.arange(n_active, dtype=np.int32)
            for n_excl in (0, 1, 32):
                raw = ids[:: n_active // n_excl][:n_excl].tolist() if n_excl else []

                def views():
                    active = _PinnedActive(ids, id_to_pos)
                    return active, _EligibleUnits(active, _normalize_exclusions(raw, len(id_to_pos)))

                (active, eligible), grown = _retained_python_bytes(views)
                with self.subTest(n_active=n_active, n_excl=n_excl):
                    self.assertLess(grown, _HEAP_BOUND)
                    self.assertEqual(len(active), n_active)
                    self.assertEqual([u in eligible for u in (0, 1, 2, 2 * n_active - 2)],
                                     [n_excl == 0, False, True, True])
        _, grown = _retained_python_bytes(lambda: frozenset(range(0, 20_000, 2)))  # smallest scale's id set
        self.assertGreater(grown, _HEAP_BOUND)  # the guard is non-vacuous

    def test_pin_capture_and_orient_retain_no_corpus_sized_python_heap(self) -> None:
        import atlas.engine as engine

        def materialized_pin(ids, id_to_pos):
            return frozenset(ids.tolist())

        def materialized_eligible(active, excluded):
            return set(active) - excluded

        for n in (10_000, 100_000, 1_000_000):
            atlas = _bulk_atlas(n)
            snap, st = atlas.snapshot, atlas.head().payload
            pin, grown = _retained_python_bytes(lambda: engine._capture_engine_pin(snap))
            with self.subTest(n=n, path="pin"):
                self.assertIsInstance(pin.active_set, engine._PinnedActive)
                self.assertLess(grown, _HEAP_BOUND)
                with patch.object(engine, "_PinnedActive", materialized_pin):
                    pin, grown = _retained_python_bytes(lambda: engine._capture_engine_pin(snap))
                self.assertIsInstance(pin.active_set, frozenset)
                self.assertGreater(grown, _HEAP_BOUND)  # injected corpus-sized set fails the guard
            seen: list[Any] = []
            real = engine.diffuse

            def spy(seed_w, rows, active, **kw):
                seen.append(active)  # keeps transport's membership provider alive across the measurement
                return real(seed_w, rows, active, **kw)

            q = "zz qq"
            vec = atlas.encoder.encode_queries([q])[0]
            with patch.object(engine, "diffuse", spy):
                atlas._orient_once(q, vec, st, **self.OKW)  # warm the pin's cartography / lexical caches
                for n_excl in (0, 1, 32):
                    excl = set(range(0, n, n // n_excl)[:n_excl]) if n_excl else None
                    with self.subTest(n=n, path="orient", n_excl=n_excl):
                        calls = len(seen)
                        res, grown = _retained_python_bytes(
                            lambda: atlas._orient_once(q, vec, st, exclude_units=excl, **self.OKW))
                        self.assertEqual(len(seen), calls + 1)
                        self.assertTrue(res.pointers)
                        self.assertLess(grown, _HEAP_BOUND)
                        if not excl:
                            self.assertIs(seen[-1], st.active_set)  # no wrapper, no copy
                            continue
                        self.assertIsInstance(seen[-1], engine._EligibleUnits)
                        with patch.object(engine, "_EligibleUnits", materialized_eligible):
                            _, grown = _retained_python_bytes(
                                lambda: atlas._orient_once(q, vec, st, exclude_units=excl, **self.OKW))
                        self.assertIsInstance(seen[-1], set)
                        self.assertGreater(grown, _HEAP_BOUND)  # injected `set(active) - excluded` fails
            del atlas, snap, st, pin, seen

    def test_heap_probe_preserves_a_callers_tracing_and_peak(self) -> None:
        import tracemalloc

        owner = not tracemalloc.is_tracing()
        if owner:
            tracemalloc.start()
        try:
            blob = bytearray(32 << 20)
            del blob
            peak = tracemalloc.get_traced_memory()[1]
            self.assertGreaterEqual(peak, 32 << 20)
            kept, grown = _retained_python_bytes(lambda: list(range(10_000)))
            self.assertTrue(tracemalloc.is_tracing())
            self.assertEqual(tracemalloc.get_traced_memory()[1], peak)  # never reset
            self.assertGreater(grown, _HEAP_BOUND)  # the kept-alive result is what gets counted
            self.assertEqual(len(kept), 10_000)
        finally:
            if owner:
                tracemalloc.stop()

    def test_sha_member_gather_equals_full_group_scan(self) -> None:
        enc = HashingEncoder(dim=32, seed=41)
        same = b"identical refund policy evidence " * 14
        atlas = Atlas(AtlasSnapshot.build_from_sources(
            [("a.txt", same), ("b.txt", same), ("c.txt", b"other routing"), ("d.txt", same)], enc), enc)
        atlas.maintain(withdraw_sources=["b.txt"])
        st = atlas.head().payload
        bm25 = atlas._bm25_for(st)
        self.assertGreater(int(bm25.sha_size.max()), 1)
        all_groups = [int(g) for g in np.unique(bm25.sha_group)]
        for groups in [{g} for g in all_groups] + [set(all_groups)]:
            with self.subTest(groups=sorted(groups)):
                scan = set(st.active_ids[np.isin(bm25.sha_group, np.fromiter(groups, dtype=bm25.sha_group.dtype))].tolist())
                gather = {int(st.active_ids[pos]) for g in groups for pos in bm25.sha_members(g)}
                self.assertEqual(gather, scan)

    def _assert_historical_pins_stable(self, atlas: Atlas, label: str) -> None:
        from atlas.engine import _capture_engine_pin

        history: list[tuple[str, Any, list[bool], np.ndarray, np.ndarray, dict]] = []
        horizon = 200
        folded: list[int] = []  # delta rows folded by each REAL `_compact_delta` run
        compact = AtlasSnapshot._compact_delta

        def counting_compact(snap: AtlasSnapshot) -> None:
            folded.append(len(snap._delta_adj))
            compact(snap)

        def capture(tag: str) -> None:
            snap = atlas.snapshot
            for warm in (False, True):
                if warm:
                    snap._z_views()
                else:
                    snap._zcache = None
                pin = _capture_engine_pin(snap)
                cache = snap._zcache
                if cache is not None:
                    self.assertFalse(np.shares_memory(pin.id_to_pos, cache[4]))
                    self.assertFalse(np.shares_memory(pin.active_ids, cache[2]))
                self.assertFalse(pin.id_to_pos.flags.writeable)
                self.assertFalse(pin.active_ids.flags.writeable)
                self.assertEqual(list(pin.active_set), np.flatnonzero(snap._active[: snap._n]).tolist())
                rows = {u: dict(pin.rows[u]) for u in pin.active_set}
                history.append((f"{tag}/{'warm' if warm else 'cold'}", pin,
                                _membership_answers(pin.active_set, horizon),
                                pin.id_to_pos.copy(), pin.active_ids.copy(), rows))

        def step(tag: str, **kw) -> None:
            atlas.maintain(**kw)
            capture(tag)

        capture("initial")
        # A tiny delta budget makes ordinary maintenance fold the live delta overlay into the base rows.
        with (patch.object(AtlasSnapshot, "_delta_limit", lambda snap: 2),
              patch.object(AtlasSnapshot, "_compact_delta", counting_compact)):
            step("append_small", add_or_edit_sources=[("extra_0.txt", b"Extra ledger evidence zero.")])
            step("append_growth", add_or_edit_sources=[(f"bulk_{i:03d}.txt", f"Bulk vault note {i}.".encode())
                                                       for i in range(48)])
            step("replace", add_or_edit_sources=[("doc_01.txt", b"Replaced routing evidence.")])
            step("withdraw", withdraw_sources=["doc_02.txt", "bulk_005.txt"])
            step("withdraw_append", withdraw_sources=["doc_04.txt"],
                 add_or_edit_sources=[("extra_1.txt", b"Extra quota evidence one.")])
            step("rotate_compact", rotate_epoch=True)
            with patch.object(atlas.snapshot, "_build_edges_for_units", side_effect=RuntimeError("injected")):
                with self.assertRaisesRegex(RuntimeError, "injected"):
                    atlas.maintain(add_or_edit_sources=[("doc_05.txt", b"rolled back")],
                                   withdraw_sources=["doc_06.txt"])
        self.assertTrue(any(folded), f"{label}: no delta rows were ever compacted ({folded})")
        capture("rollback")
        # Deliberate writable-alias control: scribbling on the live cache cannot reach any pin.
        atlas.snapshot._z_views()
        live = atlas.snapshot._zcache
        live[4][:] = -1
        live[2][:] = 0
        atlas.snapshot._zcache = None
        for tag, pin, answers, id_to_pos, active_ids, rows in history:
            with self.subTest(store=label, pin=tag):
                self.assertEqual(_membership_answers(pin.active_set, horizon), answers)
                np.testing.assert_array_equal(pin.id_to_pos, id_to_pos)
                np.testing.assert_array_equal(pin.active_ids, active_ids)
                self.assertEqual({u: dict(pin.rows[u]) for u in pin.active_set}, rows)

    def test_historical_pins_survive_every_maintenance_path(self) -> None:
        enc = HashingEncoder(dim=48, seed=40)
        self._assert_historical_pins_stable(Atlas(AtlasSnapshot.build_from_sources(_corpus(12), enc), enc), "fp32")
        self._assert_historical_pins_stable(_q8_atlas(enc, n=12), "int8")
        with tempfile.TemporaryDirectory() as td:
            Atlas(AtlasSnapshot.build_from_sources(_corpus(12), enc), enc).save(td)
            for mm in (False, True):
                self._assert_historical_pins_stable(Atlas.load(td, enc, mmap=mm), f"reloaded mmap={mm}")


class DenseTransportTests(unittest.TestCase):
    """`dense_transport=True` equals the posting-suppressed route; the default route is unchanged."""

    # a_seed -> b_mid -> c_far is a lexical chain: c_far shares no term or n-gram with QUERY.
    FILES = {
        "a_seed.txt": b"copper lantern harbor beacon mizzen quartz",
        "a_two.txt": b"harbor lantern pontoon jetty",
        "b_mid.txt": b"mizzen quartz tundra falcon",
        "c_far.txt": b"tundra falcon walnut spire",
        # The shared rare terms are posted; "qubrix" occurs in one source, so only BM25 can match it.
        "lex.txt": b"qubrix zorvex quillon tamsin " + b" ".join(b"pad%dword" % i for i in range(45)),
        "lex_twin.txt": b"zorvex quillon tamsin " + b" ".join(b"tail%dword" % i for i in range(65)),
        "morph.txt": b"harborage harborless harborward",
        **{f"fill_{i:02d}.txt": f"gardening{i} recipe{i} notebook{i} plain{i}".encode() for i in range(12)},
    }
    QUERY = "copper lantern harbor copper lantern harbor qubrix"
    SEED_FLIP_QUERY = "harborside harborside zorvex quillon tamsin"  # dense prefers morph.txt, sparse prefers lex*.txt

    def _atlas(self, *, suppress: bool = False, **build: Any) -> Atlas:
        enc = HashingEncoder(dim=512, seed=3)
        atlas = Atlas(AtlasSnapshot.build_from_sources(sorted(self.FILES.items()), enc, **build), enc)
        if suppress:
            self._suppress(atlas)
        return atlas

    @staticmethod
    def _suppress(atlas: Atlas) -> None:
        object.__setattr__(atlas.head().payload, "postings", {})  # reference: the current pin has no postings

    @staticmethod
    def _run(atlas: Atlas, query: str, **kw: Any) -> dict[str, Any]:
        """Every deterministic retrieval output plus the exact diffusion inputs and trajectory."""
        import atlas.engine as engine

        real, transports = engine.diffuse, []

        def spy(seed_w, *args, **okw):
            tr = real(seed_w, *args, **okw)
            transports.append((dict(seed_w), tr))
            return tr

        with patch.object(engine, "diffuse", spy):
            res = atlas.orient(query, **kw)
        return {
            "transports": transports,
            "pointers": res.pointers,
            "roles": res.pointer_roles,
            "scores": res.pointer_scores,
            "sufficiency": res.sufficiency_score,
            "partial": res.partial,
            "census": res.path_census,
            "funnel": replace(res.funnel, route_ms=0.0),
        }

    @staticmethod
    def _sources(run: dict[str, Any]) -> list[str]:
        return [p.source_id for p in run["pointers"]]

    def _seed_sources(self, atlas: Atlas, run: dict[str, Any]) -> list[str]:
        (seeds, _), = run["transports"]
        return [atlas.head().payload.pointers[u].source_id for u in seeds]

    def test_exact_parity_with_posting_suppressed_reference(self) -> None:
        for build in ({}, {"max_degree": 0}):
            atlas, ref = self._atlas(**build), self._atlas(suppress=True, **build)
            for query in (self.QUERY, self.SEED_FLIP_QUERY, "mizzen quartz tundra"):
                for steps in (0, 3):
                    for opts in ({"n_seeds": 1}, {"n_seeds": 2}, {"n_seeds": 32}, {"max_per_source": 1},
                                 {"center_multivec": True}, {"hybrid_bm25": True}):
                        with self.subTest(build=build, query=query, steps=steps, opts=opts):
                            kw = dict(k=6, steps=steps, **opts)
                            got = self._run(atlas, query, dense_transport=True, **kw)
                            self.assertTrue(got["pointers"])
                            self.assertEqual(len(got["transports"]), 1)
                            self.assertEqual(got, self._run(ref, query, **kw))

    def test_both_lexical_bonuses_are_removed(self) -> None:
        atlas = self._atlas()
        # Seed bonus: the sparse match alone decides the single seed on the default route.
        for steps in (0, 3):
            kw = dict(k=6, n_seeds=1, steps=steps)
            (seed,) = self._seed_sources(atlas, self._run(atlas, self.SEED_FLIP_QUERY, **kw))
            self.assertIn(seed, ("lex.txt", "lex_twin.txt"))  # near-tied: either sparse match may lead
            self.assertEqual(
                self._seed_sources(atlas, self._run(atlas, self.SEED_FLIP_QUERY, dense_transport=True, **kw)),
                ["morph.txt"])
        # Frontier bonus: one identical seed and trajectory, yet the direct score loses its sparse term.
        for steps in (0, 3):
            kw = dict(k=6, n_seeds=1, steps=steps)
            default = self._run(atlas, self.QUERY, **kw)
            dense = self._run(atlas, self.QUERY, dense_transport=True, **kw)
            self.assertEqual(default["transports"], dense["transports"])
            scores = [dict(zip(self._sources(r), r["scores"])) for r in (default, dense)]
            self.assertGreater(scores[0]["a_seed.txt"], scores[1]["a_seed.txt"] + 0.05)

    def test_multi_hop_zero_overlap_bridge_needs_diffusion(self) -> None:
        from atlas.chunk import tokenize_generic

        atlas = self._atlas()
        state = atlas.head().payload
        uid = {p.source_id: u for u, p in state.pointers.items()}
        self.assertFalse(set(tokenize_generic(self.QUERY)) & set(tokenize_generic(self.FILES["c_far.txt"].decode())))
        self.assertNotIn(uid["c_far.txt"], state.rows[uid["a_seed.txt"]])  # reachable only through another unit
        kw = dict(k=6, n_seeds=1, dense_transport=True)
        diffused = self._run(atlas, self.QUERY, steps=3, **kw)
        self.assertEqual(self._seed_sources(atlas, diffused), ["a_seed.txt"])
        self.assertEqual(dict(zip(self._sources(diffused), diffused["roles"])).get("c_far.txt"), "bridge")
        self.assertNotIn("c_far.txt", self._sources(self._run(atlas, self.QUERY, steps=0, **kw)))
        flat = self._run(self._atlas(max_degree=0), self.QUERY, steps=3, **kw)  # graph-free control
        self.assertEqual(self._sources(flat), ["a_seed.txt"])
        self.assertEqual((flat["funnel"].edges_examined, flat["funnel"].selected_diffused_bridges), (0, 0))

    def test_default_is_unchanged_and_still_uses_the_sparse_query(self) -> None:
        import inspect

        import atlas.engine as engine

        for fn in (Atlas.orient, Atlas._orient_once):
            param = inspect.signature(fn).parameters["dense_transport"]
            self.assertIs(param.default, False)
            self.assertIs(param.kind, inspect.Parameter.KEYWORD_ONLY)
        atlas = self._atlas()
        with patch.object(engine._EnginePinState, "compute_sparse_sig", autospec=True,
                          side_effect=engine._EnginePinState.compute_sparse_sig) as sig:
            omitted = self._run(atlas, self.QUERY, k=6)
            self.assertEqual(sig.call_count, 1)
            self.assertEqual(omitted, self._run(atlas, self.QUERY, k=6, dense_transport=False))
            self.assertEqual(sig.call_count, 2)
            self.assertNotEqual(omitted, self._run(atlas, self.QUERY, k=6, dense_transport=True))
            self.assertEqual(sig.call_count, 2)

    def test_post_transport_bm25_recovers_an_exact_match_transport_missed(self) -> None:
        atlas = self._atlas()
        kw = dict(k=3, n_seeds=2, steps=0, dense_transport=True)
        self.assertNotIn("lex.txt", self._sources(self._run(atlas, self.QUERY, **kw)))
        fused = self._run(atlas, self.QUERY, hybrid_bm25=True, **kw)
        self.assertNotIn("lex.txt", self._seed_sources(atlas, fused))  # not a seed: only the epilogue can add it
        hit = next(p for p in fused["pointers"] if p.source_id == "lex.txt")
        raw = self.FILES["lex.txt"][hit.byte_start:hit.byte_end]
        self.assertIn(b"qubrix", raw)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), hit.sha256)

    def test_unsupported_combinations_fail_before_any_retrieval(self) -> None:
        enc = _RaisingEncoder(dim=512, seed=3)
        atlas = Atlas(AtlasSnapshot.build_from_sources(sorted(self.FILES.items()), enc), enc)
        cases = (
            ("evidence_set", dict(evidence_set=True)),
            ("evidence_set", dict(evidence_set=True, hybrid_bm25=True, fusion_mode="tail_lift")),
            ("subqueries", dict(subqueries=["harbor beacon"])),
            ("subqueries", dict(subqueries=[self.QUERY])),  # would normalize away into the plain route
            ("deep", dict(deep=True)),
            ("sig_2hop", dict(sig_2hop=True)),
            ("bounded_rrf", dict(fusion_mode="bounded_rrf")),
            ("bounded_rrf", dict(fusion_mode="bounded_rrf", evidence_set=True, hybrid_bm25=True)),
        )
        with patch.object(atlas._publication, "read", side_effect=AssertionError("retrieval ran")):
            for name, kw in cases:
                with self.subTest(kw=kw), self.assertRaisesRegex(ValueError, f"dense_transport=True.*{name}"):
                    atlas.orient(self.QUERY, dense_transport=True, **kw)
            for bad in (1, 0, None, "true", np.bool_(True)):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "dense_transport must be a bool"):
                    atlas.orient(self.QUERY, dense_transport=bad)

    def test_receipts_exclude_opened_spans_and_stale_receipts_fail_closed(self) -> None:
        atlas, ref = self._atlas(), self._atlas(suppress=True)
        kw = dict(k=6, n_seeds=2, steps=3)
        first = self._run(atlas, self.QUERY, dense_transport=True, **kw)
        ptr = next(p for p in first["pointers"] if p.source_id == "a_seed.txt")
        receipt = {key: getattr(ptr, key)
                   for key in ("source_id", "byte_start", "byte_end", "sha256", "epoch_id", "data_version")}
        for hybrid in (False, True):
            got = self._run(atlas, self.QUERY, dense_transport=True, opened=[receipt], hybrid_bm25=hybrid, **kw)
            self.assertTrue(got["pointers"])
            self.assertNotIn("a_seed.txt", self._sources(got))
            self.assertEqual(got, self._run(ref, self.QUERY, opened=[receipt], hybrid_bm25=hybrid, **kw))
        atlas.maintain(add_or_edit_sources=[("a_seed.txt", b"copper lantern harbor revised entry")])
        for flag in (False, True):
            with self.subTest(dense_transport=flag), self.assertRaisesRegex(ValueError, "stale snapshot binding"):
                atlas.orient(self.QUERY, dense_transport=flag, opened=[receipt], **kw)

    def test_maintain_refresh_keeps_parity_on_the_new_pin(self) -> None:
        atlas, ref = self._atlas(), self._atlas(suppress=True)
        before = atlas.head().payload.data_version
        for a in (atlas, ref):
            a.maintain(add_or_edit_sources=[("a_new.txt", b"copper lantern harbor signal tower")],
                       withdraw_sources=["a_seed.txt"])
        self._suppress(ref)
        self.assertGreater(atlas.head().payload.data_version, before)
        for steps in (0, 3):
            got = self._run(atlas, self.QUERY, k=6, steps=steps, dense_transport=True)
            self.assertIn("a_new.txt", self._sources(got))
            self.assertNotIn("a_seed.txt", self._sources(got))
            self.assertEqual(got, self._run(ref, self.QUERY, k=6, steps=steps))

    def test_publication_retry_keeps_dense_transport(self) -> None:
        atlas = self._atlas()
        real, flags = atlas._orient_once, []

        def racy(*args, **kw):
            res = real(*args, **kw)
            flags.append(kw["dense_transport"])
            if len(flags) == 1:
                atlas.maintain(withdraw_sources=["a_seed.txt"])  # commits while the read is in flight
            return res

        with patch.object(atlas, "_orient_once", racy):
            out = atlas.orient(self.QUERY, k=6, dense_transport=True)
        self.assertEqual(flags, [True, True])
        self.assertTrue(out.pointers)
        self.assertNotIn("a_seed.txt", [p.source_id for p in out.pointers])

    def test_dense_transport_default_resolves_one_hop(self) -> None:
        import inspect

        param = inspect.signature(Atlas.orient).parameters["steps"]
        self.assertIsNone(param.default)
        self.assertIs(param.kind, inspect.Parameter.KEYWORD_ONLY)
        atlas = self._atlas()
        kw = dict(k=6, n_seeds=1)
        for opts in ({}, {"hybrid_bm25": True}, {"max_per_source": 1}):
            with self.subTest(opts=opts):
                run = lambda **extra: self._run(atlas, self.QUERY, **kw, **opts, **extra)  # noqa: E731
                omitted = run(dense_transport=True)
                self.assertEqual(omitted, run(dense_transport=True, steps=1))
                self.assertEqual(omitted, run(dense_transport=True, steps=None))
                self.assertEqual(omitted, run(dense_transport=True, transport_quota=6))
                self.assertEqual(len(omitted["transports"][0][1].dropped_mass), 1)
                three, zero = run(dense_transport=True, steps=3), run(dense_transport=True, steps=0)
                self.assertEqual(len(three["transports"][0][1].dropped_mass), 3)
                self.assertEqual(len(zero["transports"][0][1].dropped_mass), 0)
                self.assertEqual(zero["funnel"].edges_examined, 0)
                self.assertNotEqual(omitted["transports"], three["transports"])
                self.assertEqual(run(), run(steps=3))
                self.assertEqual(run(dense_transport=False), run(steps=3))
                self.assertNotEqual(run()["transports"], run(steps=1)["transports"])

        real, seen = atlas._orient_once, []

        def racy(*args, **call):
            res = real(*args, **call)
            seen.append((call["steps"], call["transport_quota"]))
            if len(seen) == 1:
                atlas.maintain(withdraw_sources=["fill_00.txt"])  # commits while the read is in flight
            return res

        with patch.object(atlas, "_orient_once", racy):
            self.assertTrue(atlas.orient(self.QUERY, dense_transport=True, **kw).pointers)
            self.assertEqual(seen, [(1, 6), (1, 6)])  # one resolution spans the publication retry
            atlas.orient(self.QUERY, dense_transport=True, transport_quota=0, **kw)
            atlas.orient(self.QUERY, **kw)
        self.assertEqual(seen[2:], [(1, 0), (3, 6)])
        for bad in (None, 1):  # boolean validation still precedes the default resolution
            with self.assertRaisesRegex(ValueError, "dense_transport must be a bool"):
                atlas.orient(self.QUERY, dense_transport=bad)


class CliReceiptBindingTests(unittest.TestCase):
    """The JSON answer of `atlas.cli orient` names the exact accepted generation its pointers belong to."""

    SHARED = b"qent ledger harbor lantern rota\n"

    def _build(self, root: Path, name: str, files: dict[str, bytes], *flags: str) -> Path:
        corpus, index = root / f"{name}_corpus", root / f"{name}_index"
        corpus.mkdir()
        for sid, data in files.items():
            (corpus / sid).write_bytes(data)
        self._cli("maintain", str(corpus), "--index", str(index), "--encoder", "hashing", *flags)
        return index

    @staticmethod
    def _cli(*argv: str) -> dict[str, Any]:
        import contextlib
        import io

        from atlas import cli

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert cli.main(list(argv)) == 0
        return json.loads(buf.getvalue())

    def test_cli_receipt_binding_matches_mcp(self) -> None:
        from atlas import cli, mcp_orient
        from atlas.core_read_session import DERIVED_RECEIPT_KEYS, RAW_RECEIPT_KEYS, is_derived_receipt_mapping
        from atlas.tests.test_container_custody import _docx
        from atlas.tests.test_salient import FakeTokenEncoder, corpus as salient_corpus

        container = _docx("escalation walnut spindle orchard")  # archive bytes carry a timestamp: build once

        def files(text: str) -> dict[str, bytes]:
            return {"shared.txt": self.SHARED, "shared.docx": container,
                    **{f"s{i:02d}.txt": (t + "\n").encode() for i, t in enumerate(salient_corpus(24))},
                    "own.txt": text.encode()}

        def projection(pointer: dict[str, Any], binding: dict[str, str]) -> dict[str, Any]:
            keys = DERIVED_RECEIPT_KEYS if is_derived_receipt_mapping(pointer) else RAW_RECEIPT_KEYS
            return {**{key: pointer[key] for key in keys}, **binding}

        with tempfile.TemporaryDirectory() as tmp, patch.object(
                cli, "_token_encoder_for", lambda enc: FakeTokenEncoder()):
            root = Path(tmp)
            opened = root / "opened.json"
            ask = lambda index, query, *flags: self._cli(  # noqa: E731
                "orient", query, "--index", str(index), "--k", "6", "--json", *flags)

            def replay(index: Path, query: str, receipt: dict[str, Any]) -> dict[str, Any]:
                opened.write_text(json.dumps([receipt]), encoding="utf-8")
                return ask(index, query, "--opened-json", str(opened))

            plain_a, plain_b = (self._build(root, n, files(f"unrelated {n} words\n"), "--containers") for n in "ab")
            # The salient bank covers raw text only, so its pair of indexes leaves the container out.
            raw_only = lambda n: {k: v for k, v in files(f"unrelated {n} words\n").items() if k != "shared.docx"}  # noqa: E731
            sal_a, sal_b = (self._build(root, f"sal_{n}", raw_only(n), "--salient") for n in "ab")
            raw_q, derived_q = "qent ledger harbor lantern", "escalation walnut spindle orchard"
            cases = (("raw", plain_a, plain_b, "shared.txt", raw_q, ()),
                     ("derived", plain_a, plain_b, "shared.docx", derived_q, ()),
                     ("salient", sal_a, sal_b, "shared.txt", raw_q, ("--salient",)))
            for name, a, b, source, query, flags in cases:
                with self.subTest(case=name):
                    out = ask(a, query, *flags)
                    atlas, other = (Atlas.load(index, HashingEncoder(dim=256)) for index in (a, b))
                    self.assertEqual(*((s.epoch_id, s.data_version)
                                       for s in (atlas.snapshot, other.snapshot)))  # premise: equal counters
                    wire = mcp_orient.OrientServer(atlas).call_orient({"query": query, "k": 6})
                    self.assertEqual(out["receipt_binding"], {
                        key: wire["structuredContent"][key]
                        for key in ("snapshot_lineage_id", "loaded_manifest_sha256")})
                    self.assertTrue(all(out["receipt_binding"].values()))
                    pointer = next(p for p in out["pointers"] if p["source_id"] == source)
                    self.assertEqual((pointer["epoch_id"], pointer["data_version"]),
                                     (out["epoch_id"], out["data_version"]))
                    self.assertFalse(set(out["receipt_binding"]) & set(pointer))  # pointers keep their fields
                    receipt = projection(pointer, out["receipt_binding"])
                    self.assertTrue(replay(a, query, receipt)["pointers"])
                    with self.assertRaisesRegex(SystemExit, "Invalid --opened-json"):
                        replay(b, query, receipt)
                    replay(b, query, projection(pointer, {}))  # premise: only the binding tells the two indexes apart

            real_orient = Atlas.orient

            def racing(atlas: Atlas, *args: Any, **kw: Any) -> Any:
                """Publish on both sides of the read, so neither captured head is the accepted pin."""
                atlas.maintain(add_or_edit_sources=[("race_0.txt", b"first racing publication")])
                res = real_orient(atlas, *args, **kw)
                atlas.maintain(add_or_edit_sources=[("race_1.txt", b"second racing publication")])
                return res

            def fenced(atlas: Atlas, *args: Any, **kw: Any) -> Any:
                atlas._publication.begin_commit()
                return real_orient(atlas, *args, **kw)

            for index, flags in ((plain_a, ()), (sal_a, ("--salient",))):
                with self.subTest(unmatched=flags), patch.object(Atlas, "orient", racing):
                    with self.assertRaisesRegex(SystemExit, "fail-closed"):
                        ask(index, raw_q, *flags)
            with patch.object(Atlas, "orient", fenced):
                out = ask(plain_a, raw_q)
            self.assertEqual((out["pointers"], out["receipt_binding"]), ([], {}))


class DestinationBoundFenceTests(unittest.TestCase):
    """An unresolved durable commit is reconciled only against its own destination."""

    VICTIM = "gamma.txt"
    QUERY = "gamma walrus manifest"

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a, self.b = self.root / "a", self.root / "b"
        self.enc = HashingEncoder(dim=64, seed=9)
        sources = [("alpha.txt", b"alpha ledger marker"), ("beta.txt", b"beta quota marker"),
                   (self.VICTIM, b"gamma walrus manifest")]
        Atlas(AtlasSnapshot.build_from_sources(sources, self.enc), self.enc).save(self.a)
        self.atlas = Atlas.load(self.a, self.enc)

    def _fence_on_a(self) -> None:
        """The withdrawal lands in A, but its in-memory adoption is refused."""
        from atlas.custody import Publication

        with patch.object(Publication, "finish_commit", return_value=False), self.assertRaises(RuntimeError):
            self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=self.a)
        self.assertTrue(self.atlas._publication.is_fenced)

    def _assert_still_fenced(self, head: Any) -> None:
        self.assertIs(self.atlas.head(), head)
        self.assertTrue(self.atlas._publication.is_fenced)
        res = self.atlas.orient(self.QUERY, k=3)
        self.assertEqual(res.pointers, ())
        self.assertIn("ORIENTATION_FENCED", res.orientation_text)

    def _assert_recovers_on_a(self) -> None:
        self.assertTrue(self.atlas.refresh(self.a))
        self.assertFalse(self.atlas._publication.is_fenced)
        res = self.atlas.orient(self.QUERY, k=3, empty_seed_floor=0.0)
        self.assertTrue(res.pointers)
        self.assertNotIn(self.VICTIM, {p.source_id for p in res.pointers})

    def test_foreign_backup_cannot_clear_withdrawal_fence(self) -> None:
        self.atlas.save(self.b)  # an unchanged export of the same live generation
        head = self.atlas.head()
        self._fence_on_a()
        self.assertNotIn(self.VICTIM, AtlasSnapshot.load(self.a).active_source_ids())
        self.assertIn(self.VICTIM, AtlasSnapshot.load(self.b).active_source_ids())
        with patch.object(AtlasSnapshot, "load", side_effect=AssertionError("loaded a foreign index")):
            with self.assertRaises(SnapshotConflict):
                self.atlas.refresh(self.b)
        self._assert_still_fenced(head)
        self._assert_recovers_on_a()

    def test_fence_rejects_foreign_adoption_and_retry(self) -> None:
        self.atlas.save(self.b)
        peer = Atlas.load(self.b, self.enc)
        peer.maintain(add_or_edit_sources=[("newer.txt", b"newer backup generation")], persist_dir=self.b)
        head, token = self.atlas.head(), (self.b / "manifest.json").read_bytes()
        self._fence_on_a()
        publication = self.atlas._publication
        pending, committed = publication.pending_destination, (self.a / "manifest.json").read_bytes()
        pending_token = f"sha256:{hashlib.sha256(committed).hexdigest()}"
        rejected = {
            "newer foreign generation": lambda: self.atlas.refresh(self.b),
            "foreign durable retry": lambda: self.atlas.maintain(
                withdraw_sources=["beta.txt"], persist_dir=self.b),
            "first publication elsewhere": lambda: self.atlas.maintain(
                withdraw_sources=["beta.txt"], persist_dir=self.root / "c"),
            "in-memory maintenance": lambda: self.atlas.maintain(withdraw_sources=["beta.txt"]),
            "whitening": lambda: self.atlas.apply_whitening(),
            "export": lambda: self.atlas.save(self.root / "c"),
            "export over a backup": lambda: self.atlas.save(self.b),
            "same-destination save": lambda: self.atlas.save(self.a),
            "explicitly pinned save": lambda: self.atlas.save(
                self.a, expected_manifest_token=pending_token, expected_disk_key=pending[0]),
            "compaction": lambda: self.atlas.compact_retired_dense_rows(self.a),
        }
        for name, call in rejected.items():
            with self.subTest(name), self.assertRaises(SnapshotConflict):
                call()
            self._assert_still_fenced(head)
            self.assertEqual(publication.pending_destination, pending)
        self.assertEqual((self.b / "manifest.json").read_bytes(), token)
        self.assertEqual((self.a / "manifest.json").read_bytes(), committed)
        self.assertFalse((self.root / "c").exists())

        # The publication itself never lets an omitted or foreign identity clear or supersede the fence.
        foreign = (pending[0] + "-other", pending[1])
        for destination in (None, foreign, (pending[0], None), (pending[0], (0, 0))):
            with self.subTest(destination=destination):
                self.assertFalse(publication.lift_fence(head, destination=destination))
                publication.abort_commit(publication._pending_commit_seq, disk_unchanged=True, destination=destination)
                self.assertFalse(publication.publish(
                    head, replace(head, version=head.version + 1), clear_fence=True, destination=destination))
                with self.assertRaises(RuntimeError):
                    publication.begin_commit(destination=destination)
                self._assert_still_fenced(head)
                self.assertEqual(publication.pending_destination, pending)

        # The same path redirected to another physical directory is not the fenced destination either.
        self.a.rename(self.root / "a_real")
        self.b.rename(self.a)
        for call in (lambda: self.atlas.refresh(self.a),
                     lambda: self.atlas.maintain(withdraw_sources=["beta.txt"], persist_dir=self.a)):
            with self.assertRaises(SnapshotConflict):
                call()
            self._assert_still_fenced(head)
        self.a.rename(self.b)
        self.assertRaises(SnapshotConflict, self.atlas.refresh, self.a)  # absent
        self._assert_still_fenced(head)
        (self.root / "a_real").rename(self.a)

        # A failed same-destination retry keeps the obligation; reconciliation then succeeds.
        with self.assertRaises(SnapshotConflict):
            self.atlas.maintain(withdraw_sources=["beta.txt"], persist_dir=self.a)
        self._assert_still_fenced(head)
        self.assertEqual(publication.pending_destination, pending)
        # A redirect landing between the checks and the adoption is caught on every recovery exit.
        real_load = AtlasSnapshot.load

        def load_then_redirect(*args: Any, **kw: Any) -> AtlasSnapshot:
            snap = real_load(*args, **{**kw, "mmap": False})
            self.a.rename(self.root / "a_real")
            self.b.rename(self.a)
            return snap

        with patch.object(AtlasSnapshot, "load", side_effect=load_then_redirect):
            with self.assertRaises(SnapshotConflict):
                self.atlas.refresh(self.a)
        self._assert_still_fenced(head)
        self.a.rename(self.b)
        (self.root / "a_real").rename(self.a)
        self._assert_recovers_on_a()
        self.atlas.save(self.root / "export")  # unfenced: an ordinary export and commit are allowed again
        self.assertNotIn(self.VICTIM, AtlasSnapshot.load(self.root / "export").active_source_ids())
        self.atlas.compact_retired_dense_rows(self.a)
        self.atlas.maintain(withdraw_sources=["beta.txt"], persist_dir=self.root / "c")
        self.assertFalse(publication.is_fenced)

    def _rival_commit(self, withdraw: str = "beta.txt") -> None:
        """A compliant writer advances A's manifest; its physical directory never changes."""
        Atlas.load(self.a, self.enc).maintain(withdraw_sources=[withdraw], persist_dir=self.a)

    ATTEMPTED = "sha256:" + "0" * 64

    def _unlanded_fence(self) -> None:
        """A durable commit to A failed at its swap with an unknown outcome, yet A still holds the live generation."""
        import atlas.engine as engine

        publication, destination = self.atlas._publication, engine._publication_destination(self.a)
        seq = publication.begin_commit(destination=destination)
        self.assertTrue(publication.bind_destination(seq, destination, token=self.ATTEMPTED))
        publication.abort_commit(seq, disk_unchanged=False)

    def _compete(self, peer: Atlas) -> None:
        """`peer`, loaded from A earlier, publishes its own in-memory branch over whatever A holds now."""
        import atlas.engine as engine

        peer.save(self.a, expected_manifest_token=engine._disk_manifest_token(self.a))

    def _assert_only_a_fresh_load_resolves(self) -> None:
        """A holds another writer's generation: neither recovery path of the fenced Atlas takes it, whatever the
        flags; loading it afresh and replaying the withdrawal does."""
        head, disk = self.atlas.head(), (self.a / "manifest.json").read_bytes()
        rivals = AtlasSnapshot.load(self.a).active_source_ids()
        pending = self.atlas._publication.pending_tokens
        for kw in ({}, dict(allow_epoch_jump=True), dict(allow_epoch_jump=True, allow_lineage_reset=True)):
            with self.subTest(refresh=kw), self.assertRaisesRegex(SnapshotConflict, "fresh Atlas.load"):
                self.atlas.refresh(self.a, **kw)
            self._assert_still_fenced(head)
        for change in (dict(withdraw_sources=[self.VICTIM]), dict(enrich=True),
                       dict(add_or_edit_sources=[("extra.txt", b"extra marker")])):
            with self.subTest(retry=sorted(change)), self.assertRaises(SnapshotConflict):
                self.atlas.maintain(persist_dir=self.a, **change)
            self._assert_still_fenced(head)
        self.assertEqual(self.atlas._publication.pending_tokens, pending)
        self.assertEqual((self.a / "manifest.json").read_bytes(), disk)

        fresh = Atlas.load(self.a, self.enc)
        fresh.maintain(withdraw_sources=[self.VICTIM], persist_dir=self.a)
        self.assertFalse(fresh._publication.is_fenced)
        for snap in (fresh.snapshot, AtlasSnapshot.load(self.a)):
            self.assertEqual(snap.active_source_ids(), rivals - {self.VICTIM})
        self.assertNotIn(self.VICTIM, {
            p.source_id for p in fresh.orient(self.QUERY, k=3, empty_seed_floor=0.0).pointers})

    def test_recovery_verifies_the_manifest_it_reconciles(self) -> None:
        import atlas.engine as engine

        real_identity, real_load, real_pin = engine._manifest_identity, AtlasSnapshot.load, engine._capture_engine_pin
        raced: list[int] = []

        def then_rival(real: Any) -> Any:
            """Run `real`, then let a rival commit land once: after the observation, before the decision."""
            def call(*args: Any, **kw: Any) -> Any:
                out = real(*args, **kw)
                if not raced:
                    raced.append(1)
                    self._rival_commit()
                return out
            return call

        def other_token(directory: Any) -> Any:
            """The pre-load read observes the attempted generation, so refresh() goes on to load the unchanged one."""
            identity = real_identity(directory)
            return (*identity[:3], self.ATTEMPTED, *identity[4:])

        exits = {
            "unchanged before load": (self._unlanded_fence, (
                patch.object(engine, "_manifest_identity", then_rival(real_identity)),)),
            "unchanged after load": (self._unlanded_fence, (
                patch.object(engine, "_manifest_identity", other_token),
                patch.object(AtlasSnapshot, "load", then_rival(real_load)))),
            "replacement adoption": (self._fence_on_a, (
                patch.object(engine, "_capture_engine_pin", then_rival(real_pin)),)),
        }
        for name, (fence, patches) in exits.items():
            with self.subTest(exit=name):
                self.setUp()
                fence()
                head, pending = self.atlas.head(), self.atlas._publication.pending_destination
                raced.clear()
                with contextlib.ExitStack() as stack:
                    for patcher in patches:
                        stack.enter_context(patcher)
                    with self.assertRaisesRegex(SnapshotConflict, "not the reconciled generation"):
                        self.atlas.refresh(self.a)
                self.assertEqual(raced, [1])
                self._assert_still_fenced(head)
                self.assertEqual(self.atlas._publication.pending_destination, pending)
                self._assert_only_a_fresh_load_resolves()  # the rival's generation is what the disk holds now

        # A missing or empty token never establishes equality, whichever side it is on.
        self.setUp()
        self._unlanded_fence()
        head, destination = self.atlas.head(), engine._publication_destination(self.a)
        for token in (None, ""):
            with self.subTest(token=token), self.assertRaises(SnapshotConflict):
                with engine._authoritative_generation(self.a, destination, token):
                    self.fail("an empty token was reconciled")

        def load_without_base(*args: Any, **kw: Any) -> AtlasSnapshot:
            snap = real_load(*args, **kw)
            snap._disk_bases.clear()
            return snap

        with patch.object(engine, "_manifest_identity", other_token), \
                patch.object(AtlasSnapshot, "load", load_without_base), self.assertRaises(SnapshotConflict):
            self.atlas.refresh(self.a)
        self._assert_still_fenced(head)
        self.assertFalse(self.atlas.refresh(self.a))  # undisturbed: the disk holds the live generation
        self.assertFalse(self.atlas._publication.is_fenced)

    def test_every_fence_decision_holds_the_writer_lock(self) -> None:
        from atlas.custody import Publication
        from atlas.snapshot import _save_lock

        decisions: list[tuple[str, bool]] = []

        def locked(name: str) -> Any:
            real = getattr(Publication, name)

            def call(publication: Any, *args: Any, **kw: Any) -> Any:
                if name != "publish" or kw.get("clear_fence"):
                    try:
                        with _save_lock(self.a, timeout_s=0.0):
                            decisions.append((name, False))
                    except TimeoutError:
                        decisions.append((name, True))
                return real(publication, *args, **kw)
            return patch.object(Publication, name, call)

        with locked("lift_fence"), locked("publish"), locked("finish_commit"), locked("abort_commit"):
            with patch.object(np, "save", side_effect=OSError("disk full")), self.assertRaisesRegex(OSError, "full"):
                self.atlas.maintain(withdraw_sources=["beta.txt"], persist_dir=self.a)
            self.assertFalse(self.atlas._publication.is_fenced)  # the disk provably kept the live generation
            self.atlas.maintain(withdraw_sources=["beta.txt"], persist_dir=self.a)
        self._unlanded_fence()
        with locked("lift_fence"), locked("publish"):
            self.assertFalse(self.atlas.refresh(self.a))
            self._fence_on_a()
            self.assertTrue(self.atlas.refresh(self.a))
        self.assertEqual(decisions, [(name, True) for name in (
            "abort_commit", "finish_commit", "lift_fence", "publish")])

        # An unfenced reader adopts a newer generation without touching the writer lock.
        self._rival_commit("alpha.txt")
        with patch("atlas.engine._save_lock", side_effect=AssertionError("a plain reader took the writer lock")):
            self.assertTrue(self.atlas.refresh(self.a))

    def test_commit_paths_verify_the_live_manifest(self) -> None:
        import atlas.engine as engine
        from atlas.snapshot import _save_lock

        real_save = AtlasSnapshot._save_impl

        def save_then_rival(snap: AtlasSnapshot, *args: Any, **kw: Any) -> Any:
            try:
                return real_save(snap, *args, **kw)
            finally:  # the writer lock is free again, the outcome is not adopted yet
                with patch.object(AtlasSnapshot, "_save_impl", real_save), patch.object(np, "save", real_np_save):
                    self._rival_commit()

        real_np_save = np.save
        for name, staging, error in (("committed", real_np_save, SnapshotConflict),
                                     ("aborted", OSError("disk full"), OSError)):
            with self.subTest(outcome=name):
                self.setUp()
                head = self.atlas.head()
                with patch.object(AtlasSnapshot, "_save_impl", save_then_rival), \
                        patch.object(np, "save", side_effect=staging), self.assertRaises(error):
                    self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=self.a)
                self._assert_still_fenced(head)
                self.assertIn(self.VICTIM, self.atlas.snapshot.active_source_ids())  # the live state is untouched
                self.assertEqual(len(self.atlas._publication.pending_tokens), name == "committed")
                self._assert_only_a_fresh_load_resolves()

        # A rival still holding the lock makes the outcome of a failed commit unknown: the fence stays.
        self.setUp()
        head = self.atlas.head()
        with patch.object(AtlasSnapshot, "_save_impl", side_effect=RuntimeError("pre-swap")), \
                patch.object(engine, "_ABORT_LOCK_TIMEOUT_S", 0.05), _save_lock(self.a), \
                self.assertRaisesRegex(RuntimeError, "pre-swap"):
            self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=self.a)
        self._assert_still_fenced(head)
        self.assertFalse(self.atlas.refresh(self.a))
        self.assertFalse(self.atlas._publication.is_fenced)

    def test_unsaved_head_never_lifts_a_fence_on_its_cas_ancestor(self) -> None:
        import atlas.engine as engine

        def fail_commit(directory: Path) -> None:
            with patch.object(np, "save", side_effect=OSError("disk full")), self.assertRaisesRegex(OSError, "full"):
                self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=directory)

        mutations = {
            "saved": lambda: None,
            "maintained": lambda: self.atlas.maintain(add_or_edit_sources=[("delta.txt", b"delta orchard marker")]),
            "whitened": lambda: self.atlas.apply_whitening(),
        }
        for name, mutate in mutations.items():
            with self.subTest(head=name):
                self.setUp()
                saved, mutated = self.atlas.head().payload, name != "saved"
                mutate()
                head = self.atlas.head()
                # Premise: the CAS base still names the disk generation; only the head tells the two cases apart.
                token = engine._disk_manifest_token(self.a)
                self.assertEqual(self.atlas.snapshot._disk_bases[engine._disk_key(self.a)], token)
                self.assertEqual(head.payload.loaded_manifest_sha256,
                                 "" if mutated else token.removeprefix("sha256:"))
                self.assertEqual(head.payload.data_version, saved.data_version + mutated)

                fail_commit(self.a)
                self.assertEqual(engine._disk_manifest_token(self.a), token)
                if not mutated:
                    self.assertFalse(self.atlas._publication.is_fenced)
                    continue
                self._assert_still_fenced(head)
                with self.assertRaisesRegex(SnapshotConflict, "reads stay fenced"):  # the disk never held this head
                    self.atlas.refresh(self.a)
                self._assert_still_fenced(head)

                self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=self.a)  # the retry resolves it
                self.assertFalse(self.atlas._publication.is_fenced)
                self.assertEqual(f"sha256:{self.atlas.head().payload.loaded_manifest_sha256}",
                                 engine._disk_manifest_token(self.a))
                self.assertNotIn(self.VICTIM, AtlasSnapshot.load(self.a).active_source_ids())

        # The head mirrors A, not its export B: only a retry at B, which nobody else advanced, resolves the fence.
        self.setUp()
        self.atlas.save(self.b)
        head = self.atlas.head()
        fail_commit(self.b)
        self._assert_still_fenced(head)
        self.assertRaises(SnapshotConflict, self.atlas.refresh, self.b)
        self._assert_still_fenced(head)
        self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=self.b)
        self.assertFalse(self.atlas._publication.is_fenced)
        self.assertEqual(f"sha256:{self.atlas.head().payload.loaded_manifest_sha256}",
                         engine._disk_manifest_token(self.b))

    def _fail_commit(self, **kw: Any) -> None:
        with patch.object(np, "save", side_effect=OSError("disk full")), self.assertRaisesRegex(OSError, "full"):
            self.atlas.maintain(persist_dir=self.a, **kw)
        self.assertTrue(self.atlas._publication.is_fenced)

    def _sources(self, directory: Path | None = None) -> set[str]:
        return (self.atlas.snapshot if directory is None else AtlasSnapshot.load(directory)).active_source_ids()

    def test_fenced_refresh_never_restores_an_unsaved_withdrawal(self) -> None:
        def versions() -> tuple[int, int]:
            return self.atlas.snapshot.data_version, AtlasSnapshot.load(self.a).data_version

        self.atlas.maintain(withdraw_sources=[self.VICTIM])
        self._fail_commit(withdraw_sources=["alpha.txt"])
        self._rival_commit()
        self.assertEqual(versions(), (2, 2))  # premise: equal counters, one lineage, another branch
        self.assertEqual(self.atlas.snapshot.lineage_id, AtlasSnapshot.load(self.a).lineage_id)
        self.assertIn(self.VICTIM, self._sources(self.a))
        head = self.atlas.head()
        self.assertRaises(SnapshotConflict, self.atlas.refresh, self.a)
        self._rival_commit("alpha.txt")  # a strictly newer rival proves no more than an equal one
        self._assert_only_a_fresh_load_resolves()
        self._assert_still_fenced(head)
        self.assertNotIn(self.VICTIM, self._sources())

        # The unresolved commit's own generation holds the withdrawal, so it is adopted.
        self.setUp()
        self.atlas.maintain(withdraw_sources=[self.VICTIM])
        from atlas.custody import Publication

        with patch.object(Publication, "finish_commit", return_value=False), self.assertRaises(RuntimeError):
            self.atlas.maintain(withdraw_sources=["beta.txt"], persist_dir=self.a)
        self._assert_recovers_on_a()
        self.assertEqual(self._sources(), {"alpha.txt"})

        # Neither is a head that was never saved anywhere given up for another index at its first destination.
        fresh = self.root / "fresh"
        atlas = Atlas(encoder=self.enc)
        atlas.maintain(add_or_edit_sources=[("own.txt", b"own unsaved text")], rotate_epoch=True)
        with patch.object(np, "save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            atlas.maintain(add_or_edit_sources=[("two.txt", b"second text")], persist_dir=fresh)
        Atlas.load(self.a, self.enc).save(fresh)
        for call in (lambda: atlas.refresh(fresh), lambda: atlas.refresh(fresh, allow_lineage_reset=True),
                     lambda: atlas.maintain(add_or_edit_sources=[("two.txt", b"second text")], persist_dir=fresh)):
            self.assertRaises(SnapshotConflict, call)
            self.assertTrue(atlas._publication.is_fenced)

    def test_fenced_refresh_rejects_competing_manifests_over_a_saved_head(self) -> None:
        import atlas.engine as engine

        # A landed withdrawal is replaced by a competing generation of the same lineage and version.
        peer = Atlas.load(self.a, self.enc)
        peer.maintain(withdraw_sources=["beta.txt"])
        self._fence_on_a()
        landed = engine._disk_manifest_token(self.a)
        self.assertEqual(self.atlas._publication.pending_tokens, {landed})
        landed_version = AtlasSnapshot.load(self.a).data_version
        self._compete(peer)
        self.assertNotEqual(engine._disk_manifest_token(self.a), landed)
        rival = AtlasSnapshot.load(self.a)
        self.assertEqual((rival.data_version, rival.lineage_id), (landed_version, self.atlas.snapshot.lineage_id))
        self.assertIn(self.VICTIM, rival.active_source_ids())  # premise: adopting it would restore the withdrawal
        self._assert_only_a_fresh_load_resolves()

        # A persisted withdrawal, a competing branch of the same version, then a commit its CAS refuses.
        self.setUp()
        peer = Atlas.load(self.a, self.enc)
        peer.maintain(withdraw_sources=["beta.txt"])
        self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=self.a)
        self.assertTrue(self.atlas.head().payload.loaded_manifest_sha256)  # premise: the head IS saved
        self._compete(peer)
        self.assertEqual(AtlasSnapshot.load(self.a).data_version, self.atlas.snapshot.data_version)
        with self.assertRaises(SnapshotConflict):
            self.atlas.maintain(withdraw_sources=["alpha.txt"], persist_dir=self.a)
        self.assertEqual(self.atlas._publication.pending_tokens, frozenset())  # it never got as far as its swap
        self._assert_only_a_fresh_load_resolves()

    def test_refresh_keeps_the_cas_bases_of_other_destinations(self) -> None:
        import atlas.engine as engine

        for fenced in (False, True):
            with self.subTest(fenced_adoption=fenced):
                self.setUp()
                self.atlas.save(self.b)
                exported = self.atlas.snapshot._disk_bases[engine._disk_key(self.b)]
                Atlas.load(self.b, self.enc).maintain(withdraw_sources=[self.VICTIM], persist_dir=self.b)
                disk = (self.b / "manifest.json").read_bytes()
                self.assertRaises(SnapshotConflict, self.atlas.save, self.b)
                if fenced:
                    with patch.object(type(self.atlas._publication), "finish_commit", return_value=False), \
                            self.assertRaises(RuntimeError):
                        self.atlas.maintain(withdraw_sources=["beta.txt"], persist_dir=self.a)
                else:
                    self._rival_commit()
                self.assertTrue(self.atlas.refresh(self.a))
                self.assertEqual(self._sources(), {"alpha.txt", self.VICTIM})
                self.assertEqual(self.atlas.snapshot._disk_bases, {
                    engine._disk_key(self.a): engine._disk_manifest_token(self.a),
                    engine._disk_key(self.b): exported})
                self.assertRaises(SnapshotConflict, self.atlas.save, self.b)
                with self.assertRaises(SnapshotConflict):
                    self.atlas.maintain(withdraw_sources=["alpha.txt"], persist_dir=self.b)
                self.assertEqual((self.b / "manifest.json").read_bytes(), disk)
                self.assertNotIn(self.VICTIM, self._sources(self.b))

    def test_refresh_alternating_destinations_never_restores_a_withdrawal(self) -> None:
        import atlas.engine as engine

        def served() -> set[str]:
            return {p.source_id for p in self.atlas.orient(self.QUERY, k=3, empty_seed_floor=0.0).pointers}

        self.atlas.save(self.b)
        self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=self.b)
        self._rival_commit()  # beta leaves A only
        self.assertEqual([AtlasSnapshot.load(d).data_version for d in (self.a, self.b)], [2, 2])
        self.assertTrue(self.atlas.refresh(self.a))
        self.assertEqual(self._sources(), {"alpha.txt", self.VICTIM})

        # Premise: the retained CAS base names B's generation exactly, yet the published head mirrors A.
        token = engine._disk_manifest_token(self.b)
        self.assertEqual(self.atlas.snapshot._disk_bases[engine._disk_key(self.b)], token)
        self.assertNotEqual(f"sha256:{self.atlas.head().payload.loaded_manifest_sha256}", token)
        self.assertTrue(self.atlas.refresh(self.b))
        self.assertEqual(served(), {"alpha.txt", "beta.txt"})
        self.assertEqual(self.atlas.orient("beta quota marker", k=1).pointers[0].source_id, "beta.txt")
        self.assertFalse(self.atlas.refresh(self.b))  # the head mirrors B now: nothing to reload
        self.atlas.maintain(enrich=True, persist_dir=self.b)
        for directory in (None, self.b):
            self.assertEqual(self._sources(directory), {"alpha.txt", "beta.txt"})
        self.assertEqual(self._sources(self.a), {"alpha.txt", self.VICTIM})

    def test_adopting_one_destination_never_overwrites_a_withdrawal_at_another(self) -> None:
        import atlas.engine as engine

        def diverge() -> None:
            """B withdrew gamma and A withdrew beta, independently; the Atlas then follows A."""
            self.setUp()
            self.atlas.save(self.b)
            self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=self.b)
            self._rival_commit()
            self.assertTrue(self.atlas.refresh(self.a))

        def files() -> dict[str, bytes]:
            return {str(p.relative_to(self.b)): p.read_bytes() for p in self.b.rglob("*") if p.is_file()}

        def unlocked(name: str) -> Any:
            return patch.object(engine, name, side_effect=AssertionError(f"{name} ran for a refused destination"))

        key = engine._disk_key
        diverge()
        head, disk, token = self.atlas.head(), files(), engine._disk_manifest_token(self.b)
        # Premise: the retained CAS base still names B's generation, so it alone would let every write through.
        self.assertEqual(self.atlas.snapshot._disk_bases[key(self.b)], token)
        self.assertEqual(self.atlas.snapshot._diverged_disk_keys, {key(self.b)})
        self.assertIs(type(self.atlas.snapshot._diverged_disk_keys), frozenset)  # shared by forks and frozen views
        refused = {
            "save": lambda: self.atlas.save(self.b),
            "pinned save": lambda: self.atlas.save(
                self.b, expected_manifest_token=token, expected_disk_key=key(self.b)),
            "snapshot save": lambda: self.atlas.snapshot.save(self.b),
            "frozen view save": lambda: self.atlas.snapshot.freeze().save(self.b),
            "enrich": lambda: self.atlas.maintain(enrich=True, persist_dir=self.b),
            "withdraw": lambda: self.atlas.maintain(withdraw_sources=["alpha.txt"], persist_dir=self.b),
            "no-op": lambda: self.atlas.maintain(persist_dir=self.b),
        }
        for name, call in refused.items():
            with self.subTest(refused=name), unlocked("_capture_engine_pin"), \
                    self.assertRaisesRegex(SnapshotConflict, "does not descend"):
                call()
            self.assertIs(self.atlas.head(), head)
            self.assertFalse(self.atlas._publication.is_fenced)
            self.assertEqual(files(), disk)
        self.assertEqual(self._sources(self.b), {"alpha.txt", "beta.txt"})

        # In-memory changes descend from A alone; new exports, commits to A and refresh(B) all stay open.
        self.atlas.maintain(enrich=True)
        self.assertRaises(SnapshotConflict, self.atlas.save, self.b)
        self.atlas.save(self.root / "c")
        self.atlas.maintain(withdraw_sources=["alpha.txt"], persist_dir=self.a)
        self.atlas.maintain(enrich=True, persist_dir=self.root / "c")  # still its descendant
        self.assertEqual([self._sources(self.root / "c"), self._sources(self.a)], [{self.VICTIM}] * 2)
        self.assertRaises(SnapshotConflict, self.atlas.maintain, enrich=True, persist_dir=self.b)
        self.assertEqual(files(), disk)

        diverge()
        self.assertTrue(self.atlas.refresh(self.b))
        self.assertEqual(self.atlas.snapshot._diverged_disk_keys, {key(self.a)})
        self.atlas.maintain(enrich=True, persist_dir=self.b)
        for directory in (None, self.b):
            self.assertEqual(self._sources(directory), {"alpha.txt", "beta.txt"})
        self.assertRaises(SnapshotConflict, self.atlas.save, self.a)  # and now A is the one left behind
        self.assertEqual(self._sources(self.a), {"alpha.txt", self.VICTIM})

        # A failed commit to a destination the head still descends from is retried there as before.
        with patch.object(np, "save", side_effect=OSError("disk full")), self.assertRaisesRegex(OSError, "full"):
            self.atlas.maintain(withdraw_sources=["beta.txt"], persist_dir=self.b)
        self.atlas.maintain(withdraw_sources=["beta.txt"], persist_dir=self.b)
        self.assertEqual(self._sources(self.b), {"alpha.txt"})

    def test_redirected_unfenced_refresh_keeps_the_divergence_protection(self) -> None:
        import atlas.engine as engine

        real_load, parked = AtlasSnapshot.load, self.root / "parked"

        def load_a(_directory: Any, **kw: Any) -> AtlasSnapshot:
            return real_load(self.a, **{**kw, "mmap": False})  # the alias now resolves to A: B has no CAS base

        def load_replaced(directory: Any, **kw: Any) -> AtlasSnapshot:
            self.b.rename(parked)  # the same path is now another physical directory, holding A's generation
            self.a.rename(self.b)
            return real_load(directory, **{**kw, "mmap": False})

        for redirected in (load_a, load_replaced):
            with self.subTest(redirected.__name__):
                self.setUp()
                parked = self.root / "parked"
                self.atlas.save(self.b)
                self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=self.b)
                self._rival_commit()  # A withdraws beta, independently
                self.assertTrue(self.atlas.refresh(self.a))
                head, bases = self.atlas.head(), dict(self.atlas.snapshot._disk_bases)
                self.assertFalse(self.atlas._publication.is_fenced)
                with patch.object(AtlasSnapshot, "load", side_effect=redirected), \
                        self.assertRaises(SnapshotConflict):
                    self.atlas.refresh(self.b)
                if parked.exists():
                    self.b.rename(self.a)
                    parked.rename(self.b)
                self.assertIs(self.atlas.head(), head)
                self.assertEqual(self.atlas.snapshot._disk_bases, bases)
                self.assertEqual(self.atlas.snapshot._diverged_disk_keys, {engine._disk_key(self.b)})
                for call in (lambda: self.atlas.save(self.b),
                             lambda: self.atlas.maintain(enrich=True, persist_dir=self.b)):
                    self.assertRaisesRegex(SnapshotConflict, "does not descend", call)
                self.assertEqual(self._sources(self.b), {"alpha.txt", "beta.txt"})
                self.assertTrue(self.atlas.refresh(self.b))  # the stable directory is still adopted

    def test_recovering_the_pending_generation_keeps_its_descendant_destinations(self) -> None:
        import atlas.engine as engine

        for commit in (lambda: self.atlas.save(self.b),
                       lambda: self.atlas.maintain(enrich=True, persist_dir=self.b)):
            self.setUp()
            self.atlas.save(self.b)
            self._fence_on_a()
            self.assertEqual(self.atlas._publication.pending_tokens, {engine._disk_manifest_token(self.a)})
            self._assert_recovers_on_a()
            self.assertEqual(self.atlas.snapshot._diverged_disk_keys, frozenset())
            commit()  # as after an uninterrupted commit: B's generation is an ancestor of the recovered one
            self.assertFalse(self.atlas._publication.is_fenced)
            self.assertEqual(self._sources(self.b), {"alpha.txt", "beta.txt"})

        # A destination left behind before the interrupted commit stays refused after its recovery.
        self.setUp()
        self.atlas.save(self.b)
        self._rival_commit()
        self.assertTrue(self.atlas.refresh(self.a))
        self._fence_on_a()
        self._assert_recovers_on_a()
        self.assertEqual(self.atlas.snapshot._diverged_disk_keys, {engine._disk_key(self.b)})
        self.assertRaisesRegex(SnapshotConflict, "does not descend", self.atlas.save, self.b)

    def test_refresh_from_a_replica_the_head_already_mirrors_reopens_it(self) -> None:
        import shutil

        self.atlas.save(self.b)
        self._rival_commit()
        shutil.rmtree(self.b)
        shutil.copytree(self.a, self.b)  # B is now a byte-identical replica of A's newer generation
        self.assertTrue(self.atlas.refresh(self.a))
        self.assertTrue(self.atlas.refresh(self.b))
        self.assertRaises(SnapshotConflict, self.atlas.save, self.a)
        view = self.atlas.snapshot.freeze()
        self.assertFalse(self.atlas.refresh(self.a))  # nothing to load: the head is that very generation
        self.assertEqual(self.atlas.snapshot._diverged_disk_keys, frozenset())
        self.assertRaises(SnapshotConflict, view.save, self.a)  # an earlier view keeps its own state
        self.atlas.maintain(withdraw_sources=["alpha.txt"], persist_dir=self.a)
        self.assertEqual(self._sources(self.a), {self.VICTIM})

    def test_no_caller_code_runs_after_the_final_cas(self) -> None:
        import inspect
        import atlas.engine as engine
        from atlas.custody import Publication

        manifest = self.a / "manifest.json"
        for save in (Atlas.save, AtlasSnapshot.save):
            parameters = inspect.signature(save).parameters
            self.assertFalse({"before_swap", "_swap_intent"} & parameters.keys())
            self.assertNotIn(inspect.Parameter.VAR_KEYWORD, {p.kind for p in parameters.values()})
        hook, disk = Mock(), manifest.read_bytes()
        pinned = dict(expected_disk_key=engine._disk_key(self.a))
        for save in (self.atlas.save, self.atlas.snapshot.save):
            for kw in (dict(before_swap=hook), dict(_swap_intent=hook),
                       dict(_swap_intent=(Publication(self.atlas.head()), 1), **pinned)):
                with self.subTest(argument=sorted(kw)), self.assertRaisesRegex(TypeError, "unexpected keyword"):
                    save(self.a, **kw)
        for intent, error in ((hook, TypeError), ((SimpleNamespace(bind_destination=hook), 1), TypeError),
                              ((Publication(self.atlas.head()), 1), ValueError)):  # no pinned destination
            with self.subTest(internal_intent=type(intent).__name__), self.assertRaises(error):
                self.atlas.snapshot._save_impl(self.a, _swap_intent=intent)
        hook.assert_not_called()
        self.assertEqual(manifest.read_bytes(), disk)

        # No comparison of a caller's value can run its code either: only exact built-in types are ever compared.
        ran: list[str] = []

        def spy(name: str) -> Any:
            def compare(value: Any, other: Any) -> bool:
                ran.append(name)
                return name == "__eq__"
            return compare

        body = {"__eq__": spy("__eq__"), "__ne__": spy("__ne__"), "__hash__": lambda value: 1}
        Text, Pair, Number = (type(f"Hostile{base.__name__}", (base,), body) for base in (str, tuple, int))
        key, identity = engine._publication_destination(self.a)
        token = engine._disk_manifest_token(self.a)
        for kw in (dict(expected_manifest_token=Text(token)), dict(expected_disk_key=Text(key)),
                   dict(expected_disk_key=key, expected_dir_identity=Pair(identity)),
                   dict(expected_disk_key=key, expected_dir_identity=(Number(identity[0]), identity[1]))):
            with self.subTest(argument=sorted(kw)), self.assertRaisesRegex(TypeError, "plain"):
                self.atlas.snapshot.save(self.a, **kw)
        plain = (key, identity)
        hostile = (Pair(plain), (Text(key), identity), (key, Pair(identity)), (key, (Number(identity[0]), identity[1])))
        for destination in hostile:
            with self.subTest(destination=[type(v).__name__ for v in (destination, *destination)]):
                publication = Publication(self.atlas.head())
                self.assertRaises(TypeError, publication.begin_commit, destination=destination)
                self.assertFalse(publication.is_fenced)
                seq = publication.begin_commit(destination=plain)
                self.assertRaises(TypeError, publication.bind_destination, seq, destination)
                self.assertFalse(publication.lift_fence(publication.head(), destination=destination))
                publication._pending_destination = destination  # planted past begin_commit(): it never matches
                self.assertFalse(publication.bind_destination(seq, plain))
        publication = Publication(self.atlas.head())
        seq = publication.begin_commit(destination=plain)
        for args, kw in (((Number(seq), plain), {}), ((seq, plain), dict(token=Text(token)))):
            self.assertRaises(TypeError, publication.bind_destination, *args, **kw)
        self.assertEqual(publication.pending_tokens, frozenset())
        self.assertEqual((ran, manifest.read_bytes()), ([], disk))

        # The one caller hook, `before_replace`, still runs before the final CAS: what lands during it survives.
        rival = disk + b"\n"
        with self.assertRaisesRegex(SnapshotConflict, "before manifest replace"):
            self.atlas.save(self.a, before_replace=lambda _token: manifest.write_bytes(rival))
        self.assertEqual(manifest.read_bytes(), rival)

    def test_fenced_refresh_reports_an_incompatible_rival_as_a_conflict(self) -> None:
        import atlas.engine as engine

        real_identity, real_load = engine._manifest_identity, AtlasSnapshot.load
        manifest = self.a / "manifest.json"

        def rival_commit() -> None:
            meta = json.loads(manifest.read_bytes())
            manifest.write_text(json.dumps({**meta, "encoder_id": "another-encoder"}), encoding="utf-8")

        def attempted(directory: Any) -> Any:
            identity = real_identity(directory)
            return (*identity[:3], self.ATTEMPTED, *identity[4:])

        def rival_then_load(*args: Any, **kw: Any) -> AtlasSnapshot:
            rival_commit()
            return real_load(*args, **{**kw, "mmap": False})

        for name in ("before the first read", "between the read and the load"):
            with self.subTest(rival=name):
                self.setUp()
                manifest, reader = self.a / "manifest.json", Atlas.load(self.a, self.enc)
                self._unlanded_fence()
                head, pending = self.atlas.head(), self.atlas._publication.pending_tokens
                with contextlib.ExitStack() as stack:
                    if name == "before the first read":
                        rival_commit()
                    else:
                        stack.enter_context(patch.object(engine, "_manifest_identity", attempted))
                        stack.enter_context(patch.object(AtlasSnapshot, "load", rival_then_load))
                    with self.assertRaisesRegex(SnapshotConflict, "neither the unresolved commit"):
                        self.atlas.refresh(self.a)
                self._assert_still_fenced(head)
                self.assertEqual(self.atlas._publication.pending_tokens, pending)
                with self.assertRaises(ValueError) as caught:  # an unfenced reader still names the real cause
                    reader.refresh(self.a)
                self.assertNotIsInstance(caught.exception, SnapshotConflict)

    def test_failed_retry_keeps_every_attempted_generation_recoverable(self) -> None:
        import atlas.engine as engine
        import atlas.snapshot as snap_mod
        from atlas.custody import Pin, Publication

        publication, hook = self.atlas._publication, Mock(side_effect=RuntimeError("refused before the swap"))
        self.atlas.maintain(withdraw_sources=[self.VICTIM])
        with patch.object(Publication, "finish_commit", return_value=False), self.assertRaises(RuntimeError):
            self.atlas.maintain(withdraw_sources=["beta.txt"], persist_dir=self.a)
        landed = {engine._disk_manifest_token(self.a)}
        self.assertEqual(publication.pending_tokens, landed)
        with self.assertRaises(SnapshotConflict):  # the CAS refuses it: the first attempt did land
            self.atlas.maintain(withdraw_sources=["alpha.txt"], persist_dir=self.a, before_commit=hook)
        hook.assert_not_called()
        self.assertEqual(publication.pending_tokens, landed)
        self._assert_recovers_on_a()
        self.assertEqual((self._sources(), publication.pending_tokens), ({"alpha.txt"}, frozenset()))

        # Attempts that do reach their own hooks: only a swap adds a token, and none ever replaces another.
        self.setUp()
        publication, real_replace = self.atlas._publication, snap_mod._replace_with_retry
        self.atlas.maintain(withdraw_sources=[self.VICTIM])
        base = engine._disk_manifest_token(self.a)

        def attempt(swap: Any, **kw: Any) -> frozenset[str]:
            with patch.object(snap_mod, "_replace_with_retry", side_effect=swap), \
                    self.assertRaisesRegex(RuntimeError, "swap"):
                self.atlas.maintain(withdraw_sources=["beta.txt"], persist_dir=self.a, **kw)
            self.assertTrue(publication.is_fenced)
            return publication.pending_tokens

        def land_then_crash(src: Path, dst: Path) -> None:
            real_replace(src, dst)
            raise RuntimeError("interrupted right after the swap")

        first = attempt(RuntimeError("swap refused"))
        self.assertEqual((len(first), engine._disk_manifest_token(self.a)), (1, base))
        self.assertEqual(attempt(real_replace, before_commit=hook), first)
        hook.assert_called_once()
        both = attempt(land_then_crash)
        self.assertEqual(both, first | {engine._disk_manifest_token(self.a)})
        self.assertEqual(len(both), 2)
        self._assert_recovers_on_a()
        self.assertEqual(publication.pending_tokens, frozenset())

        # The publication keeps them through any number of retries, and drops them only with the fence.
        head, destination = Pin(0, 0, "live"), ("k", (1, 2))
        publication = Publication(head)
        for n, token in enumerate(("t1", None, "t2"), 1):
            seq = publication.begin_commit(destination=destination)
            if token:
                self.assertTrue(publication.bind_destination(seq, destination, token=token))
            publication.abort_commit(seq, disk_unchanged=False, destination=destination)
            self.assertEqual(publication.pending_tokens, {"t1"} if n < 3 else {"t1", "t2"})
        self.assertFalse(publication.bind_destination(seq - 1, destination, token="stale"))
        self.assertEqual(publication.pending_tokens, {"t1", "t2"})
        self.assertTrue(publication.lift_fence(head, destination=destination))
        self.assertEqual(publication.pending_tokens, frozenset())

    def test_fenced_noop_maintenance_is_a_conflict(self) -> None:
        self.assertEqual(self.atlas.maintain(persist_dir=self.a).data_version, 1)  # unfenced: a plain no-op
        self.atlas.maintain(withdraw_sources=[self.VICTIM])
        self._fail_commit(withdraw_sources=["alpha.txt"])
        head, disk = self.atlas.head(), (self.a / "manifest.json").read_bytes()
        for kw in ({}, dict(withdraw_sources=[self.VICTIM])):  # the victim already left the live head
            with self.subTest(change=sorted(kw)), self.assertRaisesRegex(SnapshotConflict, "nothing changed"):
                self.atlas.maintain(persist_dir=self.a, **kw)
            self._assert_still_fenced(head)
        self.assertEqual((self.a / "manifest.json").read_bytes(), disk)
        self.atlas.maintain(persist_dir=self.a, enrich=True)  # a real commit carries the unsaved withdrawal
        self.assertFalse(self.atlas._publication.is_fenced)
        self.assertEqual((self._sources(), self._sources(self.a)), ({"alpha.txt", "beta.txt"},) * 2)

    def test_unfenced_same_version_rebuild_is_still_adopted(self) -> None:
        sources = [("alpha.txt", b"alpha ledger marker"), ("omega.txt", b"omega rebuilt marker")]
        rebuilt = Atlas(AtlasSnapshot.build_from_sources(sources, self.enc), self.enc)
        self.assertEqual((rebuilt.snapshot.epoch_id, rebuilt.snapshot.data_version),
                         (self.atlas.snapshot.epoch_id, self.atlas.snapshot.data_version))
        rebuilt.save(self.a)
        self.assertFalse(self.atlas._publication.is_fenced)
        self.assertTrue(self.atlas.refresh(self.a, allow_lineage_reset=True))
        self.assertEqual(self._sources(), {"alpha.txt", "omega.txt"})

        # Within one lineage too, with in-memory changes: without a fence, refresh() is a plain reader's choice.
        self.setUp()
        self.atlas.maintain(withdraw_sources=[self.VICTIM])
        self._rival_commit()
        self.assertEqual(self.atlas.snapshot.data_version, AtlasSnapshot.load(self.a).data_version)
        self.assertTrue(self.atlas.refresh(self.a))
        self.assertEqual(self._sources(), {"alpha.txt", self.VICTIM})

    def test_first_publication_is_bound_before_staging_can_fail(self) -> None:
        import atlas.engine as engine
        import atlas.snapshot as snap_mod

        # The directory exists, but nothing was staged and no manifest hook ever ran.
        self.atlas.save(self.b)
        fresh, head = self.root / "nested" / "fresh", self.atlas.head()
        publication = self.atlas._publication
        with patch.object(snap_mod, "_save_lock", side_effect=OSError("cannot lock")), \
                self.assertRaisesRegex(OSError, "cannot lock"):
            self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=fresh)
        bound = (snap_mod._disk_key(fresh), snap_mod._dir_identity(fresh))
        self.assertEqual(publication.pending_destination, bound)

        # Another directory under that same path, holding the live generation, never resolves it.
        fresh.rename(self.root / "fresh_real")
        self.b.rename(fresh)
        token = (fresh / "manifest.json").read_bytes()
        for call in (lambda: self.atlas.refresh(fresh),
                     lambda: self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=fresh)):
            with self.assertRaises(SnapshotConflict):
                call()
            self._assert_still_fenced(head)
        self.assertEqual((fresh / "manifest.json").read_bytes(), token)
        fresh.rename(self.b)
        (self.root / "fresh_real").rename(fresh)

        # An existing directory whose identity cannot be read is not an absent one.
        real_identity = engine._dir_identity
        with patch.object(engine, "_dir_identity", side_effect=PermissionError("denied")):
            for call in (lambda: self.atlas.refresh(fresh),
                         lambda: self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=fresh)):
                with self.assertRaisesRegex(PermissionError, "denied"):
                    call()
        self._assert_still_fenced(head)
        self.assertEqual(publication.pending_destination, bound)
        self.assertEqual(engine._publication_destination(self.root / "absent")[1], None)
        self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=fresh)  # the bound directory: resolved
        self.assertFalse(publication.is_fenced)
        self.assertNotIn(self.VICTIM, AtlasSnapshot.load(fresh).active_source_ids())

        # A directory that is never established fences nothing; one swapped while staging receives nothing.
        head, blocked = self.atlas.head(), self.root / "blocked"
        with patch.object(Path, "mkdir", side_effect=PermissionError("read-only parent")), \
                self.assertRaises(PermissionError):
            self.atlas.maintain(withdraw_sources=["beta.txt"], persist_dir=blocked)
        self.assertFalse(publication.is_fenced)
        self.assertIs(self.atlas.head(), head)
        real_save = AtlasSnapshot._save_impl

        def swapped_save(snap: AtlasSnapshot, directory: Path, **kw: Any) -> Any:
            directory.rename(self.root / "blocked_real")
            directory.mkdir()
            return real_save(snap, directory, **kw)

        with patch.object(AtlasSnapshot, "_save_impl", swapped_save), self.assertRaisesRegex(SnapshotConflict, "replaced"):
            self.atlas.maintain(withdraw_sources=["beta.txt"], persist_dir=blocked)
        self.assertEqual(list(blocked.iterdir()), [])
        self._assert_still_fenced(head)
        self.assertEqual(engine._dir_identity, real_identity)

    def test_unresolved_physical_identity_never_clears_a_fence(self) -> None:
        from atlas.custody import Pin, Publication

        head = Pin(0, 0, "live")
        publication = Publication(head)
        seq = publication.begin_commit(destination=("k", None))
        for destination in (None, ("k", None), ("k", (1, 2)), ("other", None)):
            with self.subTest(destination=destination):
                self.assertFalse(publication.lift_fence(head, destination=destination))
                self.assertFalse(publication.publish(head, Pin(0, 1, "x"), clear_fence=True, destination=destination))
                self.assertFalse(publication.finish_commit(head, Pin(0, 1, "x"), seq, destination=destination))
                publication.abort_commit(seq, disk_unchanged=True, destination=destination)
                with self.assertRaises(RuntimeError):
                    publication.begin_commit(destination=destination)
                self.assertTrue(publication.is_fenced)
        for destination in (("k", None), ("other", (1, 2))):
            self.assertFalse(publication.bind_destination(seq, destination))
        self.assertTrue(publication.bind_destination(seq, ("k", (1, 2))))
        self.assertTrue(publication.bind_destination(seq, ("k", (1, 2))))
        self.assertFalse(publication.bind_destination(seq, ("k", (3, 4))))
        self.assertFalse(publication.lift_fence(head, destination=("k", (3, 4))))
        self.assertTrue(publication.lift_fence(head, destination=("k", (1, 2))))

    def test_failed_first_publication_binds_its_created_directory(self) -> None:
        import atlas.snapshot as snap_mod

        fresh, head = self.root / "fresh", self.atlas.head()
        with patch.object(snap_mod, "_replace_with_retry", side_effect=RuntimeError("pre-swap")):
            with self.assertRaisesRegex(RuntimeError, "pre-swap"):
                self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=fresh)
        self.assertEqual(self.atlas._publication.pending_destination,
                         (snap_mod._disk_key(fresh), snap_mod._dir_identity(fresh)))
        with self.assertRaises(SnapshotConflict):
            self.atlas.refresh(self.a)  # the live generation elsewhere proves nothing about `fresh`
        self._assert_still_fenced(head)
        self.atlas.maintain(withdraw_sources=[self.VICTIM], persist_dir=fresh)  # same destination: resolved
        self.assertFalse(self.atlas._publication.is_fenced)
        self.assertNotIn(self.VICTIM, AtlasSnapshot.load(fresh).active_source_ids())


class _CountedRow(Mapping):
    """One pinned row whose entries are charged to `log` when (and only when) they are consumed."""

    def __init__(self, row: Any, log: list[int]) -> None:
        self._inner, self._log, self._read = row, log, False

    def _content(self) -> Any:
        if not self._read:
            self._read = True
            self._log.append(len(self._inner))
        return self._inner

    def __len__(self) -> int:
        return len(self._inner)

    def __getitem__(self, key: int) -> float:
        return self._content()[key]

    def __iter__(self):
        return iter(self._content())


class SharedEdgeBudgetTests(unittest.TestCase):
    """One call-local edge allowance covers every graph consumer; telemetry equals actual inspections."""

    QUERY = "copper lantern harbor beacon"
    N_UNITS = 14

    def setUp(self) -> None:
        enc = HashingEncoder(dim=128, seed=3)
        words = "copper lantern harbor beacon mizzen quartz tundra falcon".split()
        sources = [
            (f"doc_{i:02d}.txt", " ".join([*(words[(i + j) % 8] for j in range(4)), f"only{i}"]).encode())
            for i in range(self.N_UNITS)
        ]
        self.atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc, max_degree=2, max_subspans=1), enc)
        rows = self.atlas.head().payload.rows
        self.assertEqual({len(rows[u]) for u in range(self.N_UNITS)}, {2})  # premise: every row has two edges

    def _run(self, atlas: Atlas | None = None, query: str = QUERY, **kw: Any) -> tuple[Any, int, list[Any]]:
        """(result, entries actually consumed, transports) with every pinned row instrumented."""
        import atlas.engine as engine

        log: list[int] = []
        transports: list[Any] = []
        real_get, real_diffuse = engine._PinnedRows.__getitem__, engine.diffuse

        def diffuse(*args: Any, **okw: Any) -> Any:
            transports.append(real_diffuse(*args, **okw))
            return transports[-1]

        with patch.object(engine._PinnedRows, "__getitem__", lambda rows, u: _CountedRow(real_get(rows, u), log)), \
                patch.object(engine, "diffuse", diffuse):
            res = (atlas or self.atlas).orient(query, **{"k": 4, "empty_seed_floor": 0.0, **kw})
        return res, sum(log), transports

    def _receipt(self, source_id: str = "doc_00.txt", atlas: Atlas | None = None) -> dict[str, Any]:
        state = (atlas or self.atlas).head().payload
        ptr = next(p for p in state.pointers.values() if p.source_id == source_id)
        return {**{key: getattr(ptr, key) for key in ("source_id", "byte_start", "byte_end", "sha256")},
                "epoch_id": state.epoch_id, "data_version": state.data_version}

    def test_shared_edge_budget_actual_inspections(self) -> None:
        import atlas.engine as engine

        for dense in (False, True):
            with self.subTest(dense_transport=dense):
                kw = dict(dense_transport=dense, steps=2)
                free, consumed, (tr,) = self._run(edge_budget=None, **kw)
                cost = tr.edges_examined
                self.assertGreater(cost, 4)
                self.assertEqual(consumed, cost + 3 * 2)  # diffusion plus the three anchor rows
                self.assertEqual(free.funnel.edges_examined, consumed)
                self.assertFalse(free.partial)
                expected = {0: 0, 1: 0, 2: 2, cost: cost, cost + 1: cost, cost + 2: cost + 2, cost + 6: cost + 6}
                for budget, want in expected.items():
                    with self.subTest(budget=budget):
                        res, consumed, (tr,) = self._run(edge_budget=budget, **kw)
                        self.assertEqual((consumed, res.funnel.edges_examined), (want, want))
                        self.assertLessEqual(consumed, budget)
                        self.assertEqual(tr.partial, budget < cost)
                        self.assertEqual(res.partial, budget < cost + 6)
                        self.assertTrue(res.pointers)  # an exhausted budget falls back to the seeds
                        self.assertEqual("PARTIAL_FRONTIER" in res.warnings, res.partial)
                res, consumed, _ = self._run(edge_budget=0, dense_transport=dense, steps=0)
                self.assertEqual((consumed, res.funnel.edges_examined, res.partial), (0, 0, False))

        # A pinned base row is not materialized before its entries are needed.
        state = self.atlas.head().payload
        self.assertFalse(state.rows._delta)
        with patch.object(engine._LazyRow, "_content",
                          side_effect=AssertionError("materialized an unaffordable row")):
            self.assertEqual(len(state.rows[0]), 2)
            ledger = engine._EdgeLedger(1)
            self.assertIsNone(ledger.row(state.rows, 0))
        self.assertEqual((ledger.spent, ledger.denials), (0, 1))

        # One allowance spans a publication retry, and every outcome reports everything the call inspected.
        _, once, _ = self._run(edge_budget=None, steps=2)
        for budget, races, aborted in ((None, 1, False), (once, 1, False), (None, 2, True), (once + 3, 2, True)):
            with self.subTest(budget=budget, races=races):
                atlas = Atlas(self.atlas.snapshot, self.atlas.encoder)
                real, calls = atlas._orient_once, []

                def racy(*args: Any, **kw: Any) -> Any:
                    res = real(*args, **kw)
                    calls.append(res.funnel.edges_examined)
                    if len(calls) <= races:
                        atlas.maintain(enrich=True)
                    return res

                with patch.object(atlas, "_orient_once", racy):
                    res, consumed, _ = self._run(atlas, edge_budget=budget, steps=2)
                self.assertEqual(len(calls), 2)
                self.assertEqual(not res.pointers, aborted)
                self.assertEqual((calls[0], sum(calls)), (once, consumed))
                self.assertEqual(res.funnel.edges_examined, consumed)
                if budget is not None:
                    self.assertLessEqual(consumed, budget)  # the retry never gets a second allowance
                    self.assertTrue(res.partial)

    def test_superseded_attempt_reads_no_further_edge(self) -> None:
        import atlas.engine as engine

        evidence = dict(steps=2, evidence_set=True, hybrid_bm25=True, subqueries=["mizzen quartz"])
        routes = (("plain", dict(steps=2)), ("dense", dict(steps=2, dense_transport=True)), ("evidence", evidence),
                  ("follow", dict(steps=2)), ("tail_lift follow", dict(evidence, fusion_mode="tail_lift")),
                  ("bounded_rrf follow", dict(evidence, fusion_mode="bounded_rrf")))
        real_diffuse, real_get = engine.diffuse, engine._PinnedRows.__getitem__
        for name, kw in routes:
            bounded, follow = "bounded" in name, "follow" in name
            entry = "_bounded_rrf_once" if bounded else "_orient_once"
            for when in ("before graph work", "after diffusion")[:1 if bounded else 2]:
                with self.subTest(route=name, published=when):
                    atlas = Atlas(self.atlas.snapshot, self.atlas.encoder)
                    if follow:
                        kw = dict(kw, opened=[self._receipt(atlas=atlas)], follow_id=0)
                    real, published, examined = getattr(atlas, entry), [], []
                    stale, late = atlas.head().payload.rows, []

                    def get(rows: Any, uid: int) -> Any:
                        if published and rows is stale:
                            late.append(uid)
                        return real_get(rows, uid)

                    def publish() -> None:
                        if not published:
                            published.append(1)
                            atlas.maintain(enrich=True)

                    def racy(*args: Any, **okw: Any) -> Any:
                        if when == "before graph work":
                            publish()
                        return real(*args, **okw)

                    def diffuse(seeds: Any, rows: Any, *args: Any, **okw: Any) -> Any:
                        self.assertFalse(published and rows.rows is stale, "diffused a superseded attempt")
                        tr = real_diffuse(seeds, rows, *args, **okw)
                        if rows.rows is stale:
                            examined.append(tr.edges_examined)
                        if when == "after diffusion":
                            publish()
                        return tr

                    with patch.object(atlas, entry, racy), patch.object(engine, "diffuse", diffuse), \
                            patch.object(engine._PinnedRows, "__getitem__", get):
                        if follow:  # the retry refuses a receipt of the replaced generation: only the first one ran
                            with self.assertRaisesRegex(ValueError, "stale snapshot binding"):
                                self._run(atlas, edge_budget=None, **kw)
                            self.assertEqual((published, late), ([1], []))
                            continue
                        res, consumed, _ = self._run(atlas, edge_budget=None, **kw)
                    fresh, fresh_cost, _ = self._run(atlas, edge_budget=None, **kw)
                    self.assertEqual((published, late), ([1], []))  # not one row lookup once superseded
                    self.assertTrue(res.pointers)
                    self.assertFalse(res.partial)
                    self.assertGreater(fresh_cost, 0)
                    # Only what the discarded attempt read before the publication is added, and all of it.
                    self.assertEqual(len(examined), int(when == "after diffusion"))
                    self.assertTrue(all(examined))
                    self.assertEqual(consumed, sum(examined) + fresh_cost)
                    self.assertEqual(res.funnel.edges_examined, consumed)
                    self.assertEqual(fresh.funnel.edges_examined, fresh_cost)
                    self.assertEqual(res.pointers, fresh.pointers)

    def test_publication_during_diffusion_stops_at_the_next_row(self) -> None:
        import atlas.engine as engine

        real_get = engine._PinnedRows.__getitem__
        evidence = dict(evidence_set=True, hybrid_bm25=True)
        for name, kw in (("plain", {}), ("dense", dict(dense_transport=True)), ("evidence", evidence)):
            for nth in (1, 4):
                budget = None
                for _ in range(2):
                    with self.subTest(route=name, published_during_lookup=nth, budget=budget):
                        atlas = Atlas(self.atlas.snapshot, self.atlas.encoder)
                        stale, seen = atlas.head().payload.rows, []

                        def get(rows: Any, uid: int) -> Any:
                            row = real_get(rows, uid)
                            if rows is stale:
                                seen.append(uid)
                                if len(seen) == nth:
                                    atlas.maintain(enrich=True)
                            return row

                        with patch.object(engine._PinnedRows, "__getitem__", get):
                            res, consumed, _ = self._run(atlas, edge_budget=budget, steps=3, **kw)
                        fresh, fresh_cost, _ = self._run(atlas, edge_budget=None, steps=3, **kw)
                        self.assertEqual(len(seen), nth)  # the lookup that raced is the last one of the lost attempt
                        self.assertGreater(fresh_cost, 2 * nth)
                        # Rows received before the publication stay charged (two edges each), and nothing else is.
                        self.assertEqual(res.funnel.edges_examined, consumed)
                        self.assertEqual(consumed, 2 * nth + fresh_cost)
                        self.assertEqual((res.pointers, res.partial), (fresh.pointers, False))
                        budget = consumed  # exactly enough: the lost attempt cannot eat the retry's allowance

    def test_superseded_two_hop_dispatches_no_diffusion(self) -> None:
        import atlas.engine as engine

        real_diffuse = engine.diffuse
        clue = {"status": "ok", "clue": "mizzen quartz tundra", "unit_keys_used": [], "missing_units": [],
                "binding_mismatch_units": [], "revoked_units": [], "units_used": 1, "composed_tokens": 1}
        store = SimpleNamespace(fingerprint="fp", revoked=lambda: set())
        for name in ("sig_2hop", "deep"):
            for raced in (1, 2):  # superseded before hop 1, or between the hops
                with self.subTest(route=name, published_before_lookup=raced):
                    atlas = Atlas(self.atlas.snapshot, self.atlas.encoder)
                    if name == "deep":
                        atlas.kv_store, atlas.kv_reader = store, SimpleNamespace(fingerprint="fp")
                    real, lookups, stale, dispatched = atlas._orient_once, [], atlas.head().payload.rows, []

                    def racy(*args: Any, **kw: Any) -> Any:
                        lookups.append(kw["steps"])
                        if len(lookups) == raced:
                            atlas.maintain(enrich=True)
                        return real(*args, **kw)

                    def diffuse(seeds: Any, rows: Any, *args: Any, **kw: Any) -> Any:
                        dispatched.append(getattr(rows, "rows", rows) is stale)
                        return real_diffuse(seeds, rows, *args, **kw)

                    with patch.object(atlas, "_orient_once", racy), patch.object(engine, "diffuse", diffuse), \
                            patch.object(engine, "latent_hop_clue", lambda *a, **kw: dict(clue)):
                        res = atlas.orient(self.QUERY, k=4, empty_seed_floor=0.0, **{name: True})
                    self.assertEqual(lookups, [0] * 4)  # two graph-free hops per attempt
                    self.assertEqual(dispatched, [True] * (raced - 1) + [False] * 2)
                    self.assertEqual((res.funnel.edges_examined, res.partial), (0, False))
                    self.assertTrue(res.pointers)

    def test_seed_transport_equals_a_diffusion_refused_at_its_first_row(self) -> None:
        import atlas.engine as engine

        rows, active = self.atlas.head().payload.rows, frozenset(range(self.N_UNITS - 1))
        for seeds in ({3: 0.25, 1: 1.0, 7: 0.25}, {0: 1.0}, {2: 0.5, 4: 0.0, self.N_UNITS - 1: 1.0}):
            with self.subTest(seeds=seeds):
                refused = engine.diffuse(seeds, rows, active, steps=2, edge_budget=0)
                self.assertEqual(refused.expanded_rows, 1)
                self.assertEqual(engine._seed_transport(seeds, active), replace(refused, expanded_rows=0))

    def test_evidence_bridge_checks_obey_shared_budget(self) -> None:
        import atlas.engine as engine

        real, reads = engine._EdgeLedger.row, []

        def row(ledger: Any, rows: Any, uid: int) -> Any:
            before = ledger.spent
            out = real(ledger, rows, uid)
            if sys._getframe(1).f_code.co_name == "linked_units":
                reads.append((ledger.spent - before, out is None))
            return out

        kw = dict(query="unseenword0", subqueries=["tundra falcon"], k=8, steps=1, evidence_set=True, hybrid_bm25=True)
        base = 44  # both facets' diffusion and anchors; the bridge checks add eleven two-edge rows
        for budget, want, bridge in ((44, 44, [(0, True)]), (45, 44, [(0, True)]), (46, 46, [(2, False), (0, True)]),
                                     (66, 66, [(2, False)] * 11), (None, 66, [(2, False)] * 11)):
            with self.subTest(budget=budget), patch.object(engine._EdgeLedger, "row", row):
                reads.clear()
                res, consumed, _ = self._run(edge_budget=budget, **kw)
                self.assertEqual(reads, bridge)  # the secondary bridge check ran, whole rows only
                self.assertEqual((consumed, res.funnel.edges_examined), (want, want))
                self.assertEqual(consumed, base + sum(cost for cost, _ in reads))
                self.assertEqual(res.partial, want < 66)
                self.assertTrue(res.pointers)

    def test_follow_and_evidence_obey_graph_budget(self) -> None:
        follow = dict(opened=[self._receipt()], follow_id=0)
        plain = dict(steps=2, **follow)
        evidence = dict(evidence_set=True, hybrid_bm25=True, subqueries=["mizzen quartz", "tundra falcon"], **plain)
        tail_lift = dict(evidence, fusion_mode="tail_lift")
        bounded = dict(evidence, fusion_mode="bounded_rrf")
        for name, kw in (("plain", plain), ("fused", dict(plain, hybrid_bm25=True)), ("evidence", evidence),
                         ("tail_lift", tail_lift), ("bounded_rrf", bounded)):
            with self.subTest(route=name):
                free, total, transports = self._run(edge_budget=None, **kw)
                self.assertGreater(total, 0)
                self.assertEqual(free.funnel.edges_examined, total)
                self.assertFalse(free.partial)
                diffused = sum(t.edges_examined for t in transports)
                self.assertGreater(total, diffused)  # rows are also read outside diffusion on every route
                for budget in (0, 1, 2, max(diffused, 1), total - 2, total):
                    res, consumed, _ = self._run(edge_budget=budget, **kw)
                    self.assertEqual(res.funnel.edges_examined, consumed)
                    self.assertLessEqual(consumed, budget)
                    self.assertEqual(res.partial, budget < total, budget)
                    self.assertTrue(res.pointers)
                    if name != "bounded_rrf":  # which fuses the follow lane into its own scores and roles
                        self.assertIn("follow", res.pointer_roles)  # dense and lexical channels stay available
                res, consumed, _ = self._run(edge_budget=None, **{**kw, "steps": 0})  # graph-free by request
                self.assertEqual((consumed, res.funnel.edges_examined, res.partial), (0, 0, False))
                self.assertEqual("follow" in res.pointer_roles, name != "bounded_rrf")

        # An exhausted diffusion allowance is not reset for the follow expansion.
        _, base, _ = self._run(edge_budget=None, opened=follow["opened"], steps=2)
        res, consumed, _ = self._run(edge_budget=base, **plain)
        self.assertEqual((consumed, res.partial), (base, True))
        res, consumed, _ = self._run(edge_budget=base + 2, **plain)
        self.assertEqual((consumed, res.partial), (base + 2, False))

        # Structurally graph-free routes never touch an edge, whatever the budget.
        for name, kw in (("dense_blind", dict(tail_lift, dense_weight=0.0)), ("lexical", dict(tail_lift, lexical_only=True)),
                         ("legacy_lexical", dict(evidence, lexical_only=True)), ("sig_2hop", dict(plain, sig_2hop=True))):
            for budget in (0, None):
                with self.subTest(route=name, budget=budget):
                    res, consumed, _ = self._run(edge_budget=budget, **kw)
                    self.assertEqual((consumed, res.funnel.edges_examined, res.partial), (0, 0, False))


class ServingAdmissionTests(unittest.TestCase):
    """Pin columns and the lazy path index are admitted before they are allocated."""

    @staticmethod
    def _heavy() -> tuple[AtlasSnapshot, HashingEncoder]:
        enc = HashingEncoder(dim=16, seed=5)
        sources = [(f"src_{i}.txt", " ".join(f"w{i // 2}x{j}" for j in range(6000)).encode()) for i in range(4)]
        snap = AtlasSnapshot.build_from_sources(
            sources, enc, max_bytes=1 << 20, max_subspans=1, max_degree=2, enable_moments=False)
        snap.apply_whitening()
        return snap, enc

    def test_pin_admission_includes_mandatory_copies(self) -> None:
        import tracemalloc

        from atlas.engine import _capture_engine_pin

        snap, enc = self._heavy()
        label, tokens = "immutable serving pin copy", int(snap._tok_off[snap._n])
        gather = "active-row serving view gather"
        self.assertGreater(tokens, 20_000)
        self.assertIsNotNone(snap.whiten_w0)
        self.assertTrue(snap.idf_epoch)
        for warm in (True, False):
            with self.subTest(warm=warm):
                seen: list[tuple[int, str]] = []
                if warm:
                    snap._z_views()
                else:
                    snap._zcache = None
                with patch("atlas.gpu_guard.admit_host_ram_allocation",
                           side_effect=lambda nbytes, name, **_: seen.append((nbytes, name))):
                    pin = _capture_engine_pin(snap)
                # The frozen view's own copies come first, under the name of the phase they open.
                self.assertEqual([name for _, name in seen], [f"{label} (frozen view)", label] if warm else [
                    f"{gather} (frozen view)", gather, label])
                (admitted,) = [nbytes for nbytes, name in seen if name == label]
                view = pin._generation
                self.assertEqual(view._live_x_sum.dtype, np.float64)
                self.assertGreaterEqual(seen[0][0], view._live_x_sum.nbytes + sys.getsizeof(view._disk_bases)
                                        + sys.getsizeof(view.build_timings) + sys.getsizeof(view.__dict__))
                fixed = (pin.tok_off.nbytes + pin.tok_tid.nbytes + pin.center.nbytes + pin.whiten_w0.nbytes
                         + sys.getsizeof(dict(pin.idf_epoch)))
                self.assertEqual(pin.tok_tid.nbytes, 4 * tokens)
                # Actual ownership: a column the pin adopts from the frozen view's private cache was paid for by the
                # gather; every other one is a copy of its own (warm: all three; cold: the matrix, whose view
                # aliased the live rows).
                columns = {"active_ids": pin.active_ids, "id_to_pos": pin.id_to_pos, "z_matrix": pin.z_matrix}
                adopted = {name for name, column in columns.items()
                           if any(column is cached for cached in view._zcache[2:5])}
                self.assertEqual(adopted, set() if warm else {"active_ids", "id_to_pos"})
                self.assertFalse(np.shares_memory(pin.z_matrix, snap._Zb))
                dense = sum(column.nbytes for name, column in columns.items() if name not in adopted)
                self.assertGreaterEqual(admitted, fixed + dense)
                if not warm:
                    self.assertGreaterEqual(seen[1][0], sum(columns[name].nbytes for name in adopted))
                self.assertLess(admitted, 2 * (fixed + dense) + 200 * len(pin.idf_epoch) + 65_536)  # not a blanket figure

                # Refused just below the projection: nothing token-sized is allocated first.
                if not warm:
                    snap._zcache = None
                ceiling = 52.0
                with patch("atlas.gpu_guard._host_ram_used_gib", return_value=ceiling - (admitted - 1) / 2**30), \
                        patch("atlas.gpu_guard._host_ram_available_gib", return_value=64.0):
                    tracemalloc.start()
                    try:
                        with self.assertRaisesRegex(RuntimeError, label):
                            _capture_engine_pin(snap)
                        peak = tracemalloc.get_traced_memory()[1]
                    finally:
                        tracemalloc.stop()
                self.assertLess(peak, 4 * tokens)

                # Refused at the first gate: not even the view's own copies are made.
                shared = set(snap._shared)
                with patch("atlas.gpu_guard._host_ram_used_gib", return_value=ceiling - (seen[0][0] - 1) / 2**30), \
                        patch("atlas.gpu_guard._host_ram_available_gib", return_value=64.0), \
                        patch.object(AtlasSnapshot, "freeze", side_effect=AssertionError("froze before admission")):
                    with self.assertRaisesRegex(RuntimeError, "frozen view"):
                        _capture_engine_pin(snap)
                self.assertEqual(snap._shared, shared)
        self.assertEqual(snap.freeze()._freeze_copy_bytes(), 0)  # an already frozen view copies nothing

        atlas = Atlas(snap, enc)
        head, version = atlas.head(), atlas.snapshot.data_version
        before = [p.unit_id for p in atlas.orient("w1x5 w1x6", k=2).pointers]
        with patch("atlas.gpu_guard.admit_host_ram_allocation", side_effect=lambda nbytes, name, **_: (
                (_ for _ in ()).throw(RuntimeError(name)) if name == label else None)):
            with self.assertRaisesRegex(RuntimeError, label):
                atlas.maintain(withdraw_sources=["src_0.txt"])
        self.assertIs(atlas.head(), head)
        self.assertEqual(atlas.snapshot.data_version, version)
        self.assertEqual([p.unit_id for p in atlas.orient("w1x5 w1x6", k=2).pointers], before)

    def test_public_orientation_admits_cold_cartography(self) -> None:
        import atlas.engine as engine

        enc = HashingEncoder(dim=32, seed=5)
        snap = AtlasSnapshot.build_from_sources(
            [(f"auth/doc_{i}.md", f"login token refresh number{i}".encode()) for i in range(6)], enc, max_subspans=1)
        ptr = next(iter(Atlas(snap, enc).head().payload.pointers.values()))
        opened = [{key: getattr(ptr, key)
                   for key in ("source_id", "byte_start", "byte_end", "sha256", "epoch_id", "data_version")}]
        evidence = dict(evidence_set=True, hybrid_bm25=True)
        routes = {"plain": {}, "rrf": evidence, "tail_lift": dict(evidence, fusion_mode="tail_lift"),
                  "bounded_rrf": dict(evidence, fusion_mode="bounded_rrf")}
        label = "source cartography build"
        for name, kw in routes.items():
            for receipts in ({}, dict(opened=opened)):
                with self.subTest(route=name, receipts=bool(receipts)):
                    atlas = Atlas(snap, enc)
                    state, seen, refusing = atlas.head().payload, [], [True]
                    self.assertIsNone(state._pos_src_idx)  # premise: a genuinely cold pin

                    def admit(nbytes: int, name_: str, **_: Any) -> None:
                        seen.append((name_, nbytes, state._pos_src_idx is None))
                        if refusing[0] and name_ == label:
                            raise RuntimeError(f"refused {label}")

                    with patch.object(engine, "_BM25_ADMIT_MIN_BYTES", 1), \
                            patch("atlas.gpu_guard.admit_host_ram_allocation", side_effect=admit):
                        for _ in range(2):  # a refusal leaves the pin cold and is repeatable
                            with patch.object(engine, "_is_public_secret_path",
                                              side_effect=AssertionError("built before admission")), \
                                    self.assertRaisesRegex(RuntimeError, f"refused {label}"):
                                atlas.orient("login token", k=3, **kw, **receipts)
                            self.assertIsNone(state._pos_src_idx)
                            self.assertEqual(state._src_names, ())
                        seen.clear()
                        refusing[0] = False
                        res = atlas.orient("login token", k=3, **kw, **receipts)
                    self.assertTrue(res.pointers)
                    self.assertIs(atlas.head().payload, state)
                    # Admitted once, while still cold, for the same bytes the projection names.
                    self.assertEqual([entry[1:] for entry in seen if entry[0] == label],
                                     [(engine._cartography_peak_bytes(state), True)])
                    self.assertEqual(res.pointers, Atlas(snap, enc).orient("login token", k=3, **kw, **receipts).pointers)

    def test_path_index_admission_and_retry(self) -> None:
        import atlas.engine as engine
        from atlas.chunk import tokenize_path

        enc = HashingEncoder(dim=32, seed=5)
        body = b"\n".join(b"shared body line %d with several words" % i for i in range(60))
        sources = [("auth/auth/login_auth.py", body), ("auth/token/login.py", b"token refresh"),
                   ("docs/auth_guide.md", body[:900]), ("misc/readme.txt", b"unrelated words")]
        snap = AtlasSnapshot.build_from_sources(sources, enc, min_bytes=64, max_bytes=256, max_subspans=1)
        atlas = Atlas(snap, enc)
        atlas.maintain(add_or_edit_sources=[("auth/token/login.py", b"token refresh revised")])  # interleave ids
        state = atlas.head().payload
        names = [state.pointers[int(u)].source_id for u in state.active_ids]
        self.assertGreater(len(names), len(set(names)))  # premise: repeated source ids

        bm25 = engine._BinaryBM25(state)
        tokens = {sid: tuple(dict.fromkeys(tokenize_path(sid, version=bm25.tokenizer_version))) for sid in names}
        want: dict[str, list[int]] = {}
        for pos, sid in enumerate(names):
            for tok in tokens[sid]:
                want.setdefault(tok, []).append(pos)
        postings = sum(map(len, want.values()))

        # Each gate is refused on its own, in build order, before the allocation it covers.
        self.assertIsNone(state._pos_src_idx)  # premise: cold cartography
        gates = ("source cartography build", "lexical path term count", "lexical path index build")
        real_cartography, real_tokenize = engine._ensure_cartography, engine.tokenize_path
        for i, refused in enumerate(gates):
            for _ in range(2):  # a refusal is repeatable: it never half-builds the index
                seen: list[str] = []
                counted: list[str] = []
                empty_before = state._pos_src_idx is None

                def admit(nbytes: int, label: str, **_: Any) -> None:
                    seen.append(label)
                    if label == refused:
                        raise RuntimeError(f"refused before {label}")

                with self.subTest(refused=refused), patch.object(engine, "_BM25_ADMIT_MIN_BYTES", 1), \
                        patch("atlas.gpu_guard.admit_host_ram_allocation", side_effect=admit), \
                        patch.object(engine, "_ensure_cartography", side_effect=real_cartography) as cartography, \
                        patch.object(engine, "tokenize_path", side_effect=lambda sid, **kw: (
                            counted.append(sid), real_tokenize(sid, **kw))[1]), \
                        patch.object(engine.np, "empty", side_effect=AssertionError("allocated postings")):
                    with self.assertRaisesRegex(RuntimeError, f"refused before {refused}"):
                        bm25._ensure_path_index(state)
                    self.assertEqual(list(dict.fromkeys(seen)), list(gates[0 if empty_before else 1:i + 1]))
                    self.assertEqual(seen.count(refused), 1)
                    self.assertEqual(cartography.call_count, 1)  # which admits its own cold build
                    self.assertEqual(state._pos_src_idx is None, i == 0)  # a refused cache is never built
                    # The count gate refuses before the first source's terms; the final one after every source.
                    self.assertEqual(len(counted), (0, 1, len(set(names)))[i])
                self.assertFalse(bm25._path_ready)
                self.assertEqual((bm25.path_postings, bm25.path_src_df, bm25.path_dl.size), ({}, {}, 0))
        admitted: list[int] = []
        with patch.object(engine, "_BM25_ADMIT_MIN_BYTES", 1), \
                patch("atlas.gpu_guard.admit_host_ram_allocation", side_effect=lambda n, label, **_: admitted.append(n)):
            bm25._ensure_path_index(state)
        self.assertGreaterEqual(max(admitted), 8 * (postings + len(names)))
        self.assertTrue(bm25._path_ready)
        self.assertEqual({t: p.tolist() for t, p in bm25.path_postings.items()}, want)
        self.assertEqual({p.dtype for p in bm25.path_postings.values()}, {np.dtype(np.int64)})
        self.assertEqual(bm25.path_src_df, {t: sum(t in toks for toks in tokens.values()) for t in want})
        self.assertEqual(bm25.path_dl.tolist(), [float(len(tokens[sid])) for sid in names])
        self.assertEqual(bm25.path_avgdl, float(np.mean([len(tokens[sid]) for sid in names])))
        self.assertEqual(bm25.n_distinct_sources, len(set(names)))

        # Small builds never sample RAM, and the retried index ranks exactly like a clean one.
        clean = engine._BinaryBM25(state)
        with patch("atlas.gpu_guard._host_ram_used_gib", side_effect=AssertionError("small build sampled RAM")):
            clean._ensure_path_index(state)
        for query in ("auth login token", "shared body readme", "guide"):
            np.testing.assert_array_equal(bm25.scores_bm25f(query), clean.scores_bm25f(query))
        self.assertTrue(np.any(clean.scores_bm25f("guide") > 0.0))  # a path-only term still ranks


def _lazy_corpus() -> dict[str, bytes]:
    """Leads that match the query, links that share only a relay id with one lead, copies (exact and tied) and noise."""
    topics = "beacon mizzen quartz tundra falcon anchor".split()
    files = {f"lead/{i:02d}.md": f"copper lantern harbor {topics[i % 6]} names relay_{i}_omega".encode() for i in range(8)}
    files |= {f"link/{i:02d}.md": f"relay_{i}_omega ends inside vault {topics[i % 5]} cellar {i}".encode() for i in range(8)}
    files |= {f"copy/{i}.md": files["link/00.md"] for i in range(2)}
    files |= {f"noise/{i:02d}.md": f"newsletter {i} cafeteria {topics[i % 6]} parking menus".encode() for i in range(24)}
    return files


class LazyAnchorTests(unittest.TestCase):
    """orient(lazy_anchors=True): exact degree-16 rows of three anchors, rebuilt per call over a flat generation."""

    QUERY = "copper lantern harbor"
    KW = dict(k=4, n_seeds=4)

    def setUp(self) -> None:
        self.enc = HashingEncoder(dim=128, seed=5)
        self.files = _lazy_corpus()

    def _snap(self, degree: int = 0, storage: str = "fp32") -> AtlasSnapshot:
        return AtlasSnapshot.build_from_sources(
            sorted(self.files.items()), self.enc, max_degree=degree, max_subspans=1, dense_storage=storage)

    def _atlas(self, storage: str = "fp32") -> Atlas:
        return Atlas(self._snap(storage=storage), self.enc)

    @staticmethod
    def _answer(res: Any) -> dict[str, Any]:
        """Everything an answer carries except its wall time."""
        out = res.to_dict()
        out["funnel"].pop("route_ms")
        return out

    @staticmethod
    def _receipt(atlas: Atlas, ptr: Any) -> dict[str, Any]:
        state = atlas.head().payload
        return {**{key: getattr(ptr, key) for key in ("source_id", "byte_start", "byte_end", "sha256")},
                "epoch_id": state.epoch_id, "data_version": state.data_version}

    def test_readonly_rows_equal_an_independent_graph_bearing_generation(self) -> None:
        edit = {"lead/01.md": b"copper lantern moved to relay_7_omega", "new/a.md": b"relay_1_omega harbor cellar"}
        for storage in ("fp32", "int8"):
            with self.subTest(storage=storage):
                flat, ref = self._atlas(storage), Atlas(self._snap(16, storage), self.enc)
                for generation in range(2):
                    if generation:  # S1: the same edits, then an independent enrichment of the reference only
                        for atlas in (flat, ref):
                            atlas.maintain(add_or_edit_sources=sorted(edit.items()), withdraw_sources=["link/02.md"])
                        ref.maintain(enrich=True)
                    snap, state = flat.snapshot, flat.head().payload
                    before = _view_digest(snap), _view_digest(state._generation), snap._zcache
                    uids = list(range(snap._n))  # retired units included
                    want = [(u, list(ref.snapshot.get_row(u).items())) for u in uids]
                    self.assertEqual({len(row) for u, row in want if u in snap.active_ids}, {16})
                    for owner in (snap, state):
                        rows = owner.build_exact_rows_readonly(uids)
                        self.assertEqual([(u, list(row.items())) for u, row in rows.items()], want)
                        self.assertEqual(owner.build_exact_rows_readonly(uids[:3], degree=5),
                                         {u: dict(row[:5]) for u, row in want[:3]})
                        self.assertEqual(owner.build_exact_rows_readonly([0, 1], degree=0), {0: {}, 1: {}})
                        self.assertEqual(owner.build_exact_rows_readonly([len(uids)]), {len(uids): {}})
                    self.assertEqual(before[:2], (_view_digest(snap), _view_digest(state._generation)))
                    self.assertIs(snap._zcache, before[2])
                    self.assertTrue(snap._graph_storage_is_disabled())
                self.assertFalse(snap._active[: snap._n].all())  # premise: retired rows were asked for

    def test_readonly_rows_fail_closed(self) -> None:
        snap = self._snap()
        for bad in (True, 1.0, "16", None):
            with self.subTest(degree=bad), self.assertRaisesRegex(ValueError, "degree must be an integer"):
                snap.build_exact_rows_readonly([0], degree=bad)
        with patch("atlas.snapshot._admit_dense_host_bytes", side_effect=MemoryError("refused")), \
                patch("atlas.snapshot._topk_exact", side_effect=AssertionError("scored unadmitted rows")), \
                self.assertRaisesRegex(MemoryError, "refused"):
            snap.build_exact_rows_readonly([0])
        single = AtlasSnapshot.build_from_sources([("a.md", b"copper lantern")], self.enc, max_degree=0)
        self.assertEqual(single.build_exact_rows_readonly([0]), {0: {}})
        with tempfile.TemporaryDirectory() as tmp:
            snap.save(tmp)
            blind = AtlasSnapshot.load(tmp, load_dense=False)
            with self.assertRaisesRegex(ValueError, "load_dense=False"):
                blind.build_exact_rows_readonly([0])

    def test_lanes_are_separate_exact_and_mutation_free(self) -> None:
        ref = self._snap(16)
        for storage, kw in (("fp32", dict(dense_transport=True)), ("int8", dict(dense_transport=True, hybrid_bm25=True)),
                            ("fp32", dict(hybrid_bm25=True)), ("fp32", dict(max_per_source=1))):
            with self.subTest(storage=storage, **kw):
                atlas = self._atlas(storage)
                state = atlas.head().payload
                plain = atlas.orient(self.QUERY, steps=0, transport_quota=0, **self.KW, **kw)
                before = _view_digest(atlas.snapshot), _view_digest(state._generation)
                with patch("builtins.open", side_effect=AssertionError("raw read")), \
                        patch.object(Path, "open", side_effect=AssertionError("raw read")):
                    res = atlas.orient(self.QUERY, lazy_anchors=True, **self.KW, **kw)
                self.assertEqual(before, (_view_digest(atlas.snapshot), _view_digest(state._generation)))
                self.assertIs(atlas.head().payload, state)
                self.assertTrue(atlas.snapshot._graph_storage_is_disabled())
                for name in ("pointers", "pointer_roles", "pointer_scores", "orientation_text", "partial"):
                    self.assertEqual(getattr(res, name), getattr(plain, name), name)
                self.assertEqual(res.funnel.edges_examined, 3 * 16)
                self.assertEqual(len(res.bridge_pointers), 4)  # max_bridges defaults to k
                if storage == "int8" or "dense_transport" not in kw:
                    continue

                # The frozen formula by hand: every unit's direct score, the anchors, rows of another generation.
                every = atlas.orient(self.QUERY, k=state.n_active, n_seeds=state.n_active, steps=0, transport_quota=0,
                                     dense_transport=True)
                direct = {p.unit_id: s for p, s in zip(every.pointers, every.pointer_scores)}
                self.assertEqual(len(direct), state.n_active)
                dense = state.score_dense(state.center_vector(self.enc.encode_queries([self.QUERY])[0]))
                anchors = np.lexsort((state.active_ids, -dense))[:3].tolist()
                proposed: dict[int, list[tuple[float, int, int]]] = {}
                for rank, s in enumerate(anchors):
                    row = ref.get_row(s)
                    for u, w in row.items():
                        proposed.setdefault(u, []).append((-w / max(row.values()) / (1 + 0.35 * rank), rank, s))
                score = {u: direct[u] - 0.20 * min(p)[0] for u, p in proposed.items()}
                kept, want = list(res.pointers), []
                for u in sorted(score, key=lambda u: (-round(score[u], 12), u)):
                    ptr = state.pointers[u]
                    if len(want) < 4 and ptr.unit_id not in {p.unit_id for p in kept} and all(
                            p.sha256 != ptr.sha256 and state.z_for(u) @ state.z_for(p.unit_id) <= 0.92 for p in kept):
                        kept.append(ptr)
                        want.append((u, tuple(s for _, _, s in sorted(proposed[u]))))
                self.assertEqual([(p.unit_id, via) for p, via in zip(res.bridge_pointers, res.bridge_via)], want)
                self.assertEqual({p.unit_id for p in res.bridge_anchors}, {s for _, via in want for s in via})
                self.assertEqual(len({p.sha256 for p in kept}), 8)

    def test_agreement_is_membership_of_both_lanes(self) -> None:
        self.files |= {"odd/a.md": b"zzyzx copper", "odd/b.md": b"zzyzx beacon parking menus"}
        atlas, q = self._atlas(), "zzyzx copper lantern harbor"
        state = atlas.head().payload
        res = atlas.orient(q, k=10, n_seeds=5, hybrid_bm25=True, dense_transport=True, lazy_anchors=True)
        lexical = set(atlas._bm25_for(state).top(q, 40))
        dense = state.score_dense(state.center_vector(self.enc.encode_queries([q])[0]))
        seeds = set(np.lexsort((state.active_ids, -dense))[:5].tolist())
        self.assertEqual(res.pointer_agreement, tuple(p.unit_id in lexical & seeds for p in res.pointers))
        self.assertEqual(set(res.pointer_agreement), {True, False})
        # With one lane only, nothing can agree.
        self.assertFalse(any(atlas.orient(q, dense_transport=True, lazy_anchors=True, **self.KW).pointer_agreement))

    def test_default_off_and_unsupported_combinations(self) -> None:
        atlas = Atlas(self._snap(16), self.enc)
        with patch.object(AtlasSnapshot, "build_exact_rows_readonly", side_effect=AssertionError("built lazily")):
            for kw in ({}, dict(hybrid_bm25=True), dict(evidence_set=True, hybrid_bm25=True), dict(sig_2hop=True)):
                got = self._answer(atlas.orient(self.QUERY, **kw))
                self.assertEqual(got, self._answer(atlas.orient(self.QUERY, lazy_anchors=False, **kw)))
                self.assertFalse({"pointer_agreement", "bridge_pointers", "bridge_via", "bridge_anchors"} & set(got))
        for kw in (dict(steps=1), dict(evidence_set=True), dict(subqueries=["x"]), dict(sig_2hop=True), dict(deep=True),
                   dict(lazy_anchor_degree=0), dict(lazy_anchor_degree=True), dict(max_bridges=-1)):
            with self.subTest(**kw), self.assertRaises(ValueError):
                atlas.orient(self.QUERY, lazy_anchors=True, **kw)
        none = atlas.orient(self.QUERY, lazy_anchors=True, max_bridges=0, **self.KW)
        self.assertEqual((none.bridge_pointers, none.funnel.edges_examined, none.partial), ((), 0, False))

    def test_shared_budget_denies_rows_before_they_are_built(self) -> None:
        import atlas.engine as engine

        real, asked = engine._EnginePinState.build_exact_rows_readonly, []

        def spy(state: Any, uids: Any, **kw: Any) -> Any:
            asked.append(list(uids))
            return real(state, uids, **kw)

        with patch.object(engine._EnginePinState, "build_exact_rows_readonly", spy):
            free = self._atlas().orient(self.QUERY, lazy_anchors=True, edge_budget=None, **self.KW)
            for budget, anchors in ((0, 0), (15, 0), (16, 1), (47, 2), (48, 3)):
                with self.subTest(budget=budget):
                    asked.clear()
                    res = self._atlas().orient(self.QUERY, lazy_anchors=True, edge_budget=budget, **self.KW)
                    self.assertEqual([len(a) for a in asked], [anchors] if anchors else [])
                    self.assertEqual((res.funnel.edges_examined, res.partial), (16 * anchors, anchors < 3))
                    self.assertEqual("PARTIAL_FRONTIER" in res.warnings, res.partial)
                    self.assertEqual(res.pointers, free.pointers)  # direct leads never depend on the budget
                    self.assertEqual(bool(res.bridge_pointers), anchors > 0)
            # (publication lands after / before the first attempt's rows, budget) -> rows asked per attempt, partial
            for entry, budget, want, partial in (
                ("_add_lazy_bridges", None, [3, 3], False), ("_add_lazy_bridges", 48, [3], True),
                ("_add_lazy_bridges", 64, [3, 1], True), ("_orient_once", 48, [3], False),
            ):
                with self.subTest(published_after=entry, budget=budget):
                    asked.clear()
                    atlas, calls = self._atlas(), []
                    inner = getattr(atlas, entry)

                    def racy(*args: Any, **kw: Any) -> Any:
                        out = inner(*args, **kw)
                        calls.append(1)
                        if len(calls) == 1:
                            atlas.maintain(add_or_edit_sources=[("late.md", b"copper lantern harbor late")])
                        return out

                    with patch.object(atlas, entry, racy):
                        res = atlas.orient(self.QUERY, lazy_anchors=True, edge_budget=budget, **self.KW)
                    self.assertEqual((len(calls), [len(a) for a in asked]), (2, want))
                    self.assertEqual((res.funnel.edges_examined, res.partial), (16 * sum(want), partial))
                    self.assertEqual(res.data_version, atlas.snapshot.data_version)

    def test_opened_and_follow_apply_to_both_lanes(self) -> None:
        import atlas.engine as engine

        atlas, real, asked = self._atlas(), engine._EnginePinState.build_exact_rows_readonly, []

        def spy(state: Any, uids: Any, **kw: Any) -> Any:
            asked.append(list(uids))
            return real(state, uids, **kw)

        first = atlas.orient(self.QUERY, lazy_anchors=True, **self.KW)
        bridge = first.bridge_pointers[0]
        for name, opened in (("direct", first.pointers[0]), ("bridge", bridge)):
            with self.subTest(opened=name):
                kw = dict(self.KW, opened=[self._receipt(atlas, opened)])
                row = atlas.snapshot.build_exact_rows_readonly([opened.unit_id])[opened.unit_id]
                seeds: list[int] = []  # the anchors of the same call without `follow_id`
                for extra in ({}, dict(follow_id=0)):
                    asked.clear()
                    with patch.object(engine._EnginePinState, "build_exact_rows_readonly", spy):
                        res = atlas.orient(self.QUERY, lazy_anchors=True, **kw, **extra)
                    plain = atlas.orient(self.QUERY, steps=0, transport_quota=0, **kw, **extra)
                    self.assertEqual((res.pointers, res.pointer_roles), (plain.pointers, plain.pointer_roles))
                    self.assertEqual(len(res.pointer_agreement), len(res.pointers))
                    self.assertTrue(res.bridge_pointers)
                    direct, bridges = ({p.sha256 for p in lane} for lane in (res.pointers, res.bridge_pointers))
                    self.assertFalse(direct & bridges)
                    self.assertNotIn(opened.sha256, direct | bridges)
                    self.assertEqual("follow" in res.pointer_roles, bool(extra))
                    self.assertEqual(res.funnel.edges_examined, 3 * 16)
                    named = {u for via in res.bridge_via for u in via}
                    self.assertEqual({p.unit_id for p in res.bridge_anchors}, named)
                    if not extra:
                        seeds, = asked
                        self.assertNotIn(opened.unit_id, seeds)
                        self.assertNotIn(opened.unit_id, named)
                        continue
                    self.assertEqual(asked, [[opened.unit_id, *seeds[:2]]])  # the followed lead first, then the seeds
                    self.assertIn(opened.unit_id, named)
                    for ptr, via in zip(res.bridge_pointers, res.bridge_via):
                        self.assertEqual(opened.unit_id in via, ptr.unit_id in row)

    def test_reloaded_edit_withdraw_restore_cycle_moves_bridges(self) -> None:
        # The query reaches lead/00 alone; link/00 shares only its relay id with it, never a query word.
        self.files["lead/00.md"], query = b"zephyr telemetry names relay_0_omega", "zephyr telemetry"
        original = self.files["link/00.md"]
        for name in ("copy/0.md", "copy/1.md"):
            del self.files[name]
        moved = {"link/00.md": b"annual orchard harvest figures", "link/new.md": b"relay_0_omega now sits in the attic"}
        steps = (("S0", {}), ("S1", dict(add_or_edit_sources=sorted(moved.items()))),
                 ("S2", dict(withdraw_sources=["link/new.md"])),
                 ("S3", dict(add_or_edit_sources=[("link/00.md", original)])))
        kw = dict(k=1, n_seeds=1, max_bridges=3, lazy_anchors=True)
        served, receipts = {}, []
        with tempfile.TemporaryDirectory() as tmp:
            self._atlas().save(tmp)
            for name, change in steps:
                if change:
                    writer = Atlas.load(tmp, self.enc)
                    writer.maintain(**change)
                    writer.save(tmp)
                atlas = Atlas.load(tmp, self.enc)  # nothing in memory survives a step
                for stale in receipts:
                    with self.assertRaises(ValueError):
                        atlas.orient(query, opened=[stale], **kw)
                res = atlas.orient(query, **kw)
                live = {(p.source_id, p.sha256) for p in atlas.head().payload.pointers.values()}
                got = [(p.source_id, p.sha256) for p in (*res.pointers, *res.bridge_pointers)]
                self.assertLessEqual(set(got), live)
                self.assertEqual(got[0][0], "lead/00.md")
                self.assertEqual(set(res.bridge_via), {(res.pointers[0].unit_id,)})
                served[name] = got[1:]
                receipts += [self._receipt(atlas, p) for p in (res.pointers[0], res.bridge_pointers[0])]
                atlas.orient(query, opened=receipts[-2:], **kw)  # current ones are accepted
                del atlas
        sources = {name: {sid for sid, _ in got} for name, got in served.items()}
        self.assertIn("link/00.md", sources["S0"])
        self.assertIn("link/new.md", sources["S1"])
        self.assertNotIn("link/00.md", sources["S1"] | sources["S2"])
        self.assertNotIn("link/new.md", sources["S2"] | sources["S3"])
        self.assertIn(("link/00.md", hashlib.sha256(original).hexdigest()), served["S3"])
