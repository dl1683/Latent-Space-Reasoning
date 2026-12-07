"""Unit + Gate 2 Custody, Deletion Parity, Linearization, and CLI tests for Atlas M1."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import sys
import tempfile
import threading
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np

from atlas import (
    Atlas,
    AtlasSnapshot,
    HashingEncoder,
    chunk_bytes,
    mean_multivector_value,
)
from atlas.__main__ import main as cli_main
from atlas.moments import MomentForest
from atlas.snapshot import dequantize_multivec, effective_df_cap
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
        from atlas.gpu_guard import GpuTelemetry, GpuThermalGuard

        g = GpuThermalGuard(gpu_index=0, max_temp_c=74.0, soft_temp_c=70.0, resume_temp_c=65.0)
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
        with self.assertRaises(RuntimeError):
            g.pace(soft_temp_c=70.0, sleep_s=0.01, max_wait_s=0.02)
        g._trip_reason = "synthetic watchdog trip"
        with self.assertRaises(RuntimeError):
            g.checkpoint("final", force_poll=True)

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

    def test_pin_src_pos_is_lazy_and_tracks_active_sources_after_retirement(self) -> None:
        enc = HashingEncoder(dim=64, seed=11)
        atlas = Atlas(encoder=enc)
        files = {f"d{i}/f{i}.txt": f"ledger vault routing record {i} {_WORDS[i]}\n".encode() for i in range(8)}
        atlas.maintain(add_or_edit_sources=sorted(files.items()), withdraw_sources=[], rotate_epoch=True)
        atlas.maintain(add_or_edit_sources=[], withdraw_sources=["d3/f3.txt", "d5/f5.txt"])
        st = atlas.head().payload
        self.assertIsNone(st.src_pos)  # capture itself must not allocate p_src[active_ids]
        atlas.orient("ledger vault routing record", k=8, n_seeds=8, steps=0)
        self.assertIsNone(st.src_pos)  # uncapped queries keep it unallocated
        atlas.orient("ledger vault routing record", k=8, n_seeds=8, steps=0, max_per_source=1)
        src_pos = st.src_pos
        self.assertIsNotNone(src_pos)
        self.assertFalse(src_pos.flags.writeable)
        self.assertEqual(len(src_pos), st.n_active)
        for i, uid in enumerate(st.active_ids):
            self.assertEqual(st.src_names[int(src_pos[i])], st.pointers[int(uid)].source_id)
        for steps in (0, 3):
            res = atlas.orient("ledger vault routing record", k=8, n_seeds=8, steps=steps, max_per_source=1)
            self.assertIs(st.src_pos, src_pos)  # later capped calls reuse the cached array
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
                                     sha_group=bm25.sha_group, **okw)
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


if __name__ == "__main__":
    unittest.main()
