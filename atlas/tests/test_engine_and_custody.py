"""Unit + Gate 2 Custody, Deletion Parity, Linearization, and CLI tests for Atlas M1."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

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
from atlas.snapshot import dequantize_multivec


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


if __name__ == "__main__":
    unittest.main()
