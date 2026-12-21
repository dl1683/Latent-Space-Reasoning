"""Dogfood surface: line spans, boilerplate-free signature clues, ergonomic Atlas, lean CLI."""
from __future__ import annotations

import contextlib
from dataclasses import replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from atlas import Atlas, AtlasSnapshot, HashingEncoder, chunk_bytes
from atlas import chunk as chunk_mod
from atlas import cli as cli_mod
from atlas import shell as shell_mod
from atlas import snapshot as snap_mod
from atlas.cli import main as cli_main
from atlas.engine import signature_clue
from atlas.salient import SalientBank
from atlas.tests.test_salient import FakeTokenEncoder, corpus as salient_corpus

BOILER = ("def", "else", "json")
BRIDGE = ("zephyrlink", "quasarbridge")
_REAL_TOKEN_ENCODER_FOR = cli_mod._token_encoder_for  # captured before any test patches it


def _lines_text(n: int) -> bytes:
    return b"".join(b"line %d alpha beta gamma\n" % i for i in range(1, n + 1))


def _code_corpus(n: int = 30) -> list[tuple[str, bytes]]:
    """n one-unit files sharing boilerplate; only the last two share the rare bridge terms."""
    out = []
    for i in range(n):
        body = f"def handler_{i}(): else return json payload_{i}\n"
        if i >= n - 2:
            body += f"{BRIDGE[0]} {BRIDGE[1]} route_{i}\n"
        out.append((f"mod_{i:02d}.py", body.encode()))
    return out


def _write(root: Path, sources: list[tuple[str, bytes]]) -> None:
    for sid, data in sources:
        (root / sid).parent.mkdir(parents=True, exist_ok=True)
        (root / sid).write_bytes(data)


def _cli(*argv: str) -> dict:
    return json.loads(_cli_text(*argv))


def _cli_text(*argv: str) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert cli_main(list(argv)) == 0
    return buf.getvalue()


def _salient_cli(fn):
    """Fake token encoder (zero downloads) behind the real CLI; hashing stays the Tier-0 encoder."""
    return mock.patch("atlas.cli._token_encoder_for", lambda enc: FakeTokenEncoder())(fn)


def _salient_setup(tmp: str) -> tuple[Path, Path]:
    """24 one-unit files: s00 = qent + bridge word "ba", s01 = the "ba" bridge target (missed by plain orient at k=2)."""
    corpus, idx = Path(tmp) / "corpus", Path(tmp) / "idx"
    _write(corpus, [(f"s{i:02d}.txt", (t + "\n").encode()) for i, t in enumerate(salient_corpus(24))])
    rep = _cli("maintain", str(corpus), "--index", str(idx), "--encoder", "hashing", "--salient")
    assert rep["salient"]["saved"] and rep["salient"]["r_slots"] > 0, rep["salient"]
    return corpus, idx


def _live_bindings(idx: Path) -> dict[str, str]:
    st = Atlas.load(idx, cli_mod._encoder(idx, "auto")).head().payload
    return {st.pointers[int(u)].source_id: st.pointers[int(u)].binding_sha256 for u in st.active_ids}


class LineSpanTests(unittest.TestCase):
    def test_edge_cases(self) -> None:
        for data, span in (
            (b"x\ny\nz\n", (1, 3)), (b"x\ny\nz", (1, 3)), (b"single", (1, 1)),
            (b"\n", (1, 1)), (b"a\n\n", (1, 2)),
        ):
            (u,) = chunk_bytes("s", data)
            self.assertEqual((u.line_start, u.line_end), span, data)
        self.assertEqual(chunk_bytes("s", b""), [])

    def test_multi_chunk_spans_exact(self) -> None:
        data = _lines_text(200)
        for overlap in (0, 40):
            units = chunk_bytes("s", data, min_bytes=100, max_bytes=300, overlap_bytes=overlap)
            self.assertGreater(len(units), 5)
            for u in units:
                lines = data[u.byte_start : u.byte_end].decode().splitlines()
                self.assertEqual(u.line_start, data.count(b"\n", 0, u.byte_start) + 1)
                # Overlapping chunks may start or end mid-line: compare partial lines.
                self.assertTrue(f"line {u.line_start} alpha beta gamma".endswith(lines[0]))
                self.assertTrue(f"line {u.line_end} alpha beta gamma".startswith(lines[-1]))
            self.assertEqual(units[-1].line_end, 200)

    def test_snapshot_round_trip_and_binding_identity(self) -> None:
        enc = HashingEncoder(dim=64)
        sources = [("a.txt", _lines_text(120)), ("b.txt", b"one\ntwo\n")]
        snap = AtlasSnapshot.build_from_sources(sources, enc, max_bytes=400, min_bytes=100)
        expected = {
            (u.source_id, u.byte_start): (u.line_start, u.line_end)
            for sid, data in sources
            for u in chunk_bytes(sid, data, min_bytes=100, max_bytes=400)
        }
        with tempfile.TemporaryDirectory() as tmp:
            snap.save(tmp)
            loaded = AtlasSnapshot.load(tmp)
            for view in (snap, snap.freeze(), loaded):
                got = {(p.source_id, p.byte_start): (p.line_start, p.line_end) for p in view.pointers}
                self.assertEqual(got, expected)
            for p in loaded.pointers:
                legacy = hashlib.sha256(json.dumps(
                    ["atlas-pointer-binding-v1", p.unit_id, p.source_id, p.source_version,
                     p.byte_start, p.byte_end, p.sha256], separators=(",", ":"),
                ).encode("ascii")).hexdigest()
                self.assertEqual(p.binding_sha256, legacy)
                self.assertEqual(p.binding_sha256, replace(p, line_start=0, line_end=0).binding_sha256)
            # Older snapshots without line columns load with zeros.
            adir = Path(tmp) / json.loads((Path(tmp) / "manifest.json").read_text())["arrays_dir"]
            del loaded
            (adir / "p_lstart.npy").unlink()
            (adir / "p_lend.npy").unlink()
            old = AtlasSnapshot.load(tmp, mmap=False)
            self.assertTrue(all((p.line_start, p.line_end) == (0, 0) for p in old.pointers))


class SignatureClueTests(unittest.TestCase):
    def test_boilerplate_filtered_bridge_kept(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write(Path(tmp), _code_corpus(30))
            atlas = Atlas.from_directory(tmp, encoder=HashingEncoder(dim=64))
        state = atlas.head().payload
        self.assertGreaterEqual(state.n_active, 25)
        ptrs = {p.source_id: p for p in (state.pointers[int(u)] for u in state.active_ids)}
        raw = set(state.sparse_signatures[ptrs["mod_29.py"].unit_id])
        self.assertTrue(set(BOILER) <= raw, raw)  # non-vacuous: boilerplate is in the signature
        clue = signature_clue(state, [ptrs["mod_29.py"], ptrs["mod_03.py"]], "where is routing").split()
        self.assertTrue(set(BRIDGE) <= set(clue), clue)
        self.assertFalse(set(BOILER) & set(clue), clue)
        # Every candidate is boilerplate -> fall back to the unfiltered terms.
        fallback = signature_clue(state, [ptrs["mod_03.py"]], "anything").split()
        self.assertTrue(set(BOILER) <= set(fallback), fallback)

    def test_commit1b_mirrors_cannot_spoof_any_clue_surface(self) -> None:
        shared = b"seedanchor independentbridge mirrored evidence\n"
        positive_sources = [
            ("seed/a.txt", b"seedanchor independentbridge alpha evidence\n"),
            ("mirror/b.txt", b"independentbridge beta separate evidence\n"),
        ]
        for label, sources, independent in (
            ("whole-file mirrors", [("seed/a.txt", shared), ("mirror/b.txt", shared)], False),
            ("distinct witnesses", positive_sources, True),
        ):
            with self.subTest(case=label):
                enc = HashingEncoder(dim=64)
                decoys = [(f"noise/{i}.txt", f"unrelated archival filler {i}\n".encode()) for i in range(8)]
                atlas = Atlas(AtlasSnapshot.build_from_sources([*sources, *decoys], enc), enc)
                state = atlas.head().payload
                bm25 = atlas._bm25_for(state)
                seed = next(
                    state.pointers[int(u)] for u in state.active_ids
                    if state.pointers[int(u)].source_id == "seed/a.txt"
                )
                clue = signature_clue(state, [seed], "seedanchor")
                plain = atlas.orient("seedanchor", k=1, empty_seed_floor=0.0)
                import atlas.engine as engine_mod
                with mock.patch.object(engine_mod, "_encode_hop2_query", wraps=engine_mod._encode_hop2_query) as hop2_enc:
                    tail = atlas.orient(
                        "seedanchor", k=4, evidence_set=True, hybrid_bm25=True, sig_2hop=True,
                        fusion_mode="tail_lift", empty_seed_floor=0.0, steps=0,
                    )
                if not independent:  # a rejected clue never pays for a Hop-2 encode
                    self.assertEqual(tail.funnel.latent_clue or "", "")
                    hop2_enc.assert_not_called()
                pointer_terms = atlas._signature_terms(state, bm25, seed.unit_id)
                for surface in (clue, plain.orientation_text, tail.funnel.latent_clue or "", " ".join(pointer_terms)):
                    self.assertEqual("independentbridge" in surface, independent, surface)

    def test_commit1b_independent_witness_edge_cases_and_census_fallback(self) -> None:
        from atlas.engine import _independent_witnesses

        enc = HashingEncoder(dim=64)
        atlas = Atlas(AtlasSnapshot.build_from_sources([
            ("a.txt", b"seedanchor independentbridge alpha evidence\n"),
            ("b.txt", b"independentbridge beta separate evidence\n"),
        ], enc), enc)
        state = atlas.head().payload
        bm25 = atlas._bm25_for(state)
        tid = bm25.lookup["independentbridge"]
        postings = bm25.post_pos[int(bm25.off[tid]):int(bm25.off[tid + 1])]
        self.assertIsNotNone(_independent_witnesses(state, bm25, postings))
        self.assertIsNone(_independent_witnesses(state, bm25, postings[:1]))  # same-file-only
        without_census = replace(state, source_obs={})
        self.assertIsNotNone(_independent_witnesses(without_census, bm25, postings))

        # Byte-identical multi-chunk mirrors: the term sits in two DIFFERENT chunks of each copy, so
        # the span-hash check alone passes; only the census content identity rejects the mirror pair.
        filler = "".join(f"padding line {i} for chunk spread\n" for i in range(80))
        mirror = f"mirrorterm opening clause\n{filler}closing mirrorterm clause\n".encode()
        mirrored = Atlas(AtlasSnapshot.build_from_sources([
            ("seed/a.txt", mirror), ("copy/b.txt", mirror),
            *((f"noise/{i}.txt", f"unrelated archival filler {i}\n".encode()) for i in range(4)),
        ], enc), enc)
        m_state = mirrored.head().payload
        m_bm25 = mirrored._bm25_for(m_state)
        m_tid = m_bm25.lookup["mirrorterm"]
        m_post = m_bm25.post_pos[int(m_bm25.off[m_tid]):int(m_bm25.off[m_tid + 1])]
        self.assertGreaterEqual(len(set(int(g) for g in m_bm25.sha_group[m_post])), 2)  # span check passes
        self.assertIsNone(_independent_witnesses(m_state, m_bm25, m_post))
        self.assertIsNotNone(_independent_witnesses(replace(m_state, source_obs={}), m_bm25, m_post))

        original_group = int(bm25.sha_group[postings[1]])
        bm25.sha_group[postings[1]] = bm25.sha_group[postings[0]]
        self.assertIsNone(_independent_witnesses(state, bm25, postings))  # repeated identical span
        bm25.sha_group[postings[1]] = original_group

        for sources in (
            [("safe/a.txt", b"seedanchor pathwitness body\n"),
             ("private_sk-live/b.txt", b"pathwitness secret duplicate\n")],
            [("safe/a.txt", b"seedanchor pathwitness body\n"),
             ("safe/pathwitness.txt", b"unrelated body only\n")],
        ):
            other = Atlas(AtlasSnapshot.build_from_sources(sources, enc), enc)
            other_state = other.head().payload
            other_bm25 = other._bm25_for(other_state)
            term_id = other_bm25.lookup["pathwitness"]
            body = other_bm25.post_pos[int(other_bm25.off[term_id]):int(other_bm25.off[term_id + 1])]
            self.assertIsNone(_independent_witnesses(other_state, other_bm25, body))

    def test_small_corpus_unfiltered(self) -> None:
        enc = HashingEncoder(dim=64)
        atlas = Atlas(AtlasSnapshot.build_from_sources(_code_corpus(10), enc), enc)
        state = atlas.head().payload
        ptr = next(state.pointers[int(u)] for u in state.active_ids
                   if state.pointers[int(u)].source_id == "mod_09.py")
        self.assertTrue(set(BOILER) <= set(signature_clue(state, [ptr], "q").split()))

    def test_frozen_idf_epoch_across_withdrawal_and_rotation(self) -> None:
        enc = HashingEncoder(dim=64)
        atlas = Atlas(AtlasSnapshot.build_from_sources(_code_corpus(30), enc), enc)

        def clue_and_state():
            st = atlas.head().payload
            ptrs = {p.source_id: p for p in (st.pointers[int(u)] for u in st.active_ids)}
            return signature_clue(st, [ptrs["mod_29.py"], ptrs["mod_25.py"]], "where is routing").split(), st

        clue, st = clue_and_state()
        bridge_idf_30 = st.idf_epoch[BRIDGE[0]]
        self.assertEqual(clue, sorted(BRIDGE))  # 30 live units: boilerplate filtered
        # Withdraw 20 files (keeping the bridge pair) WITHOUT rotating: IDF stays frozen at the
        # 30-unit epoch while live postings shrink to 10 -> below the 20-unit filter threshold.
        atlas.maintain(withdraw_sources=[f"mod_{i:02d}.py" for i in range(20)])
        clue, st = clue_and_state()
        self.assertEqual((st.n_active, st.epoch_unit_count, atlas.snapshot.epoch_id), (10, 30, 1))
        self.assertEqual(st.idf_epoch[BRIDGE[0]], bridge_idf_30)
        self.assertEqual(clue[:2], sorted(BRIDGE))  # bridge still ranks first
        self.assertTrue(set(BOILER) <= set(clue), clue)  # small live corpus -> unfiltered
        # Rotation recomputes epoch statistics over the 10 survivors only.
        atlas.maintain(rotate_epoch=True)
        clue, st = clue_and_state()
        self.assertEqual((st.n_active, st.epoch_unit_count, atlas.snapshot.epoch_id), (10, 10, 2))
        self.assertAlmostEqual(st.idf_epoch[BRIDGE[0]], math.log(11 / 3) + 1.0)
        self.assertLess(st.idf_epoch[BRIDGE[0]], bridge_idf_30)
        self.assertEqual(clue[:2], sorted(BRIDGE))
        self.assertTrue(set(BOILER) <= set(clue), clue)

    def test_withdrawal_100_to_20_keeps_formerly_common_term(self) -> None:
        # "commonterm": epoch DF 20 of 100 (> 15 cap); after withdrawing 80 files, live DF 5 of 20 (<= 12 cap).
        has = lambda i: i % 5 == 0 and i < 75 or i >= 80 and i % 4 == 3  # noqa: E731
        sources = [(sid, data + b"commonterm\n" if has(i) else data) for i, (sid, data) in enumerate(_code_corpus(100))]
        enc = HashingEncoder(dim=64)
        atlas = Atlas(AtlasSnapshot.build_from_sources(sources, enc), enc)

        def clue() -> list[str]:
            st = atlas.head().payload
            ptr = next(st.pointers[int(u)] for u in st.active_ids if st.pointers[int(u)].source_id == "mod_99.py")
            return signature_clue(st, [ptr], "where is routing").split()

        self.assertNotIn("commonterm", clue())  # non-vacuous: common at 100 live units
        atlas.maintain(withdraw_sources=[f"mod_{i:02d}.py" for i in range(80)])
        st = atlas.head().payload
        self.assertEqual((st.n_active, st.epoch_unit_count), (20, 100))
        got = clue()
        self.assertIn("commonterm", got)  # live DF 5 <= 12: stale epoch IDF must not drop it
        self.assertTrue(set(BRIDGE) <= set(got) and not set(BOILER) & set(got), got)


class ErgonomicAtlasTests(unittest.TestCase):
    def test_encoder_only_constructor(self) -> None:
        atlas = Atlas(encoder=HashingEncoder(64))
        self.assertEqual(atlas.snapshot.dim, 64)
        self.assertEqual(atlas.snapshot.encoder_id, HashingEncoder(64).model_id)
        self.assertEqual(atlas.orient("anything").pointers, ())
        atlas.maintain(add_or_edit_sources=[("a.txt", b"ledger vault reconciliation\n"),
                                            ("b.txt", b"telemetry quota routing\n")],
                       rotate_epoch=True)
        self.assertEqual(atlas.orient("ledger vault", k=1).pointers[0].source_id, "a.txt")
        self.assertEqual(Atlas().encoder.dim, 256)
        with self.assertRaises(TypeError):
            Atlas(atlas.snapshot)

    def test_from_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, idx = Path(tmp) / "c", Path(tmp) / "idx"
            _write(root, [("a.py", b"def ledger_vault(): pass\n"), ("notes.md", b"vault notes\n"),
                          ("sub/b.py", _lines_text(80))])
            atlas = Atlas.from_directory(root, encoder=HashingEncoder(64), atlas_dir=idx,
                                         extensions=[".py"])
            self.assertEqual(set(atlas.snapshot.source_to_units), {"a.py", "sub/b.py"})
            self.assertEqual(atlas.snapshot.epoch_id, 1)
            self.assertTrue((idx / "manifest.json").exists())
            reloaded = Atlas.load(idx, HashingEncoder(64))
            self.assertEqual(reloaded.snapshot._n_active, atlas.snapshot._n_active)


class CliTests(unittest.TestCase):
    def test_maintain_streams_unchanged_census_files_before_loading_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus, idx = Path(tmp) / "corpus", Path(tmp) / "idx"
            large = b"streamed unchanged source with verified lexical content\n" * 1800
            _write(corpus, [("large.md", large), ("keep.md", b"small unchanged source\n")])
            _cli("maintain", str(corpus), "--index", str(idx), "--encoder", "hashing")

            order: list[str] = []
            scan_rows: list[tuple[dict[str, str] | None, object]] = []
            real_scan, real_load = cli_mod.scan_directory_sources, Atlas.load

            def scan(root: str, **kwargs):
                order.append("scan")
                result = real_scan(root, **kwargs)
                scan_rows.append((kwargs.get("skip_unchanged_sha256"), result))
                return result

            def load(*args, **kwargs):
                order.append("load")
                return real_load(*args, **kwargs)

            with mock.patch("atlas.cli.scan_directory_sources", side_effect=scan), \
                    mock.patch.object(cli_mod.Atlas, "load", side_effect=load):
                rep = _cli("maintain", str(corpus), "--index", str(idx))

            self.assertLess(order.index("scan"), order.index("load"))
            self.assertEqual(len(scan_rows), 1)
            skip, result = scan_rows[0]
            self.assertEqual(skip["large.md"], hashlib.sha256(large).hexdigest())
            self.assertEqual(set(result.unchanged), {"large.md", "keep.md"})
            self.assertNotIn("large.md", dict(result.sources))
            self.assertEqual((rep["sources_seen"], rep["sources_unchanged"],
                              rep["sources_added_or_edited"], rep["saved"]), (2, 2, 0, False))

    def test_fresh_maintain_defaults_moments_flags_and_bounded_rrf_parity(self) -> None:
        keys = ("max_subspans", "max_bytes", "enable_moments")
        with tempfile.TemporaryDirectory() as tmp:
            corpus, plain, legacy = Path(tmp) / "corpus", Path(tmp) / "plain", Path(tmp) / "legacy"
            sources = _code_corpus(12) + [("long.txt", _lines_text(150)), ("docs/ledger.md", (
                "Vault quota ledger refund policy and reconciliation notes. " * 30 + "\n").encode())]
            _write(corpus, sources)

            def meta(idx: Path) -> list:
                m = json.loads((idx / "manifest.json").read_text(encoding="utf-8"))
                return [m[k] for k in keys]

            real_units, seen = HashingEncoder.encode_units, []

            def spy(enc, texts, *, max_subspans=4):
                seen.append(max_subspans)
                return real_units(enc, texts, max_subspans=max_subspans)

            with mock.patch.object(HashingEncoder, "encode_units", spy):
                _cli("maintain", str(corpus), "--index", str(plain), "--encoder", "hashing")
                plain_calls = set(seen)
                seen.clear()
                _cli("maintain", str(corpus), "--index", str(legacy), "--encoder", "hashing",
                     "--max-subspans", "4", "--moments")
            # Premise: the two builds really differ (no sub-span encodes on the fresh default).
            self.assertEqual((plain_calls, set(seen)), ({1}, {4}))
            self.assertEqual(meta(plain), [1, 1024, False])  # fresh CLI default: no sub-spans, no moments
            self.assertEqual(meta(legacy), [4, 1024, True])  # the former default stays one flag pair away
            self.assertTrue(AtlasSnapshot.load(legacy).enable_moments)
            # Existing indexes inherit their persisted structure; a mismatching explicit flag fails pre-scan.
            _cli("maintain", str(corpus), "--index", str(plain))
            _cli("maintain", str(corpus), "--index", str(legacy))
            _cli("maintain", str(corpus), "--index", str(plain), "--no-moments")
            self.assertEqual((meta(plain), meta(legacy)), ([1, 1024, False], [4, 1024, True]))
            for idx, argv in ((plain, ("--moments",)), (legacy, ("--no-moments",)), (plain, ("--max-subspans", "4")),
                              (plain, ("--moments", "--no-moments")), (Path(tmp) / "never", ("--moments", "--no-moments"))):
                with self.subTest(idx=idx.name, argv=argv), contextlib.redirect_stderr(io.StringIO()), \
                        mock.patch.object(cli_mod, "_scan_corpus", side_effect=AssertionError("scanned")), \
                        self.assertRaises(SystemExit):
                    cli_main(["maintain", str(corpus), "--index", str(idx), *argv])
            self.assertFalse((Path(tmp) / "never").exists())
            # bounded_rrf retrieval parity: [1, False] and [4, True] serve identical pointers and scores.
            for q in ("vault quota ledger", "zephyrlink route", "line 120 alpha", "json payload_3 handler"):
                with self.subTest(query=q):
                    a, b = (_cli("orient", q, "--index", str(i), "--bounded-rrf", "--k", "5", "--json")
                            for i in (plain, legacy))
                    self.assertTrue(a["pointers"])
                    self.assertEqual((a["pointers"], a["pointer_scores"]), (b["pointers"], b["pointer_scores"]))
            # Legacy default retrieval: exactly the library build with the former defaults (sorted scan order).
            enc, differs = HashingEncoder(dim=256), []
            ref, fresh_ref = (Atlas(AtlasSnapshot.build_from_sources(sorted(sources), enc, max_subspans=n,
                                                                     enable_moments=m), enc)
                              for n, m in ((4, True), (1, False)))
            for q in ("vault quota ledger", "zephyrlink route", "line 120 alpha"):
                with self.subTest(legacy_query=q):
                    got = _cli("orient", q, "--index", str(legacy), "--json")
                    want, fresh = (r.orient(q, k=10, sig_2hop=False, hop2_quota=3, max_per_source=2).to_dict()
                                   for r in (ref, fresh_ref))
                    got, want, fresh = ((d["pointers"], d["pointer_scores"]) for d in (got, want, fresh))
                    self.assertTrue(got[0])
                    self.assertEqual(got, want)
                    differs.append(want != fresh)
            self.assertTrue(any(differs))  # premise: the reference really pins the legacy structure

    def test_maintain_settings_moments_resolution_and_legacy_namespace(self) -> None:
        settings = cli_mod._maintain_settings
        fresh = settings(SimpleNamespace(), None)
        self.assertEqual([fresh[k] for k in ("max_subspans", "max_bytes", "enable_moments")], [1, 1024, False])
        self.assertTrue(settings(SimpleNamespace(moments=True), None)["enable_moments"])
        self.assertFalse(settings(SimpleNamespace(no_moments=True), None)["enable_moments"])  # pre-flag callers
        self.assertEqual(settings(SimpleNamespace(max_subspans=3), None)["max_subspans"], 3)
        # Library defaults are untouched: a legacy manifest without explicit keys inherits 4 / moments on.
        chunk_defaults = snap_mod._CHUNK_CONFIG_DEFAULTS
        self.assertEqual(chunk_defaults["max_subspans"], 4)
        legacy = settings(SimpleNamespace(), {"dim": 64})
        self.assertEqual([legacy[k] for k in ("max_subspans", "max_bytes", "enable_moments")],
                         [4, chunk_defaults["max_bytes"], True])
        self.assertTrue(settings(SimpleNamespace(moments=True), {"dim": 64})["enable_moments"])
        for args, meta, needle in (
            (SimpleNamespace(no_moments=True), {"dim": 64}, "--no-moments"),
            (SimpleNamespace(moments=False), {"dim": 64, "enable_moments": True}, "enable_moments=True"),
            (SimpleNamespace(moments=True), {"dim": 64, "enable_moments": False}, "--moments"),
            (SimpleNamespace(fast_cpu=True, moments=True, onnx_model=Path("m.onnx")), None, "--moments"),
        ):
            with self.subTest(args=args, meta=meta), self.assertRaises(SystemExit) as cm:
                settings(args, meta)
            self.assertIn(needle, str(cm.exception.code))
            self.assertIn("fail-closed", str(cm.exception.code))

    def test_maintain_then_orient_without_corpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus, idx = Path(tmp) / "corpus", Path(tmp) / "idx"
            _write(corpus, _code_corpus(25) + [("long.txt", _lines_text(150))])
            rep = _cli("maintain", str(corpus), "--index", str(idx), "--encoder", "hashing")
            self.assertTrue(rep["saved"])
            self.assertEqual(rep["sources_added_or_edited"], 26)
            self.assertFalse(_cli("maintain", str(corpus), "--index", str(idx))["saved"])

            (corpus / "mod_00.py").unlink()
            (corpus / "mod_01.py").write_bytes(b"def edited(): else json zephyrlink\n")
            rep = _cli("maintain", str(corpus), "--index", str(idx))
            self.assertEqual((rep["sources_added_or_edited"], rep["sources_withdrawn"]), (1, 1))
            self.assertEqual(rep["report"]["retired_units"], 2)

            shutil.rmtree(corpus)  # orient must read only the snapshot
            out = _cli("orient", "line 120 alpha", "--index", str(idx), "--k", "5", "--json")
            self.assertTrue(out["pointers"])
            for p in out["pointers"]:
                self.assertNotEqual(p["source_id"], "mod_00.py")
                self.assertGreaterEqual(p["line_end"], p["line_start"])
                self.assertGreaterEqual(p["line_start"], 1)
            out = _cli("orient", "zephyrlink route", "--index", str(idx), "--k", "2",
                       "--sig-2hop", "--json")
            self.assertLessEqual(len(out["pointers"]), 2)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                cli_main(["orient", "line alpha", "--index", str(idx), "--k", "3"])
            lines = buf.getvalue().splitlines()
            self.assertRegex(lines[1], r"^\[(direct|bridge)\] \d\.\d{3} \S+:L\d+-L\d+ "
                                       r"bytes=\[\d+:\d+\] sha=[0-9a-f]{12}$")

    def test_oversized_replacement_withdrawn_and_data_local_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch("atlas.cli._MAX_FILE_BYTES", 256):
            corpus, idx = Path(tmp) / "corpus", Path(tmp) / "idx"
            _write(corpus, _code_corpus(5) + [
                ("big.txt", b"obsidianvault ledger reconciliation\n"),
                ("data_local/scratch.txt", b"benchmarkscratch artifact\n"),
            ])
            rep = _cli("maintain", str(corpus), "--index", str(idx), "--encoder", "hashing")
            self.assertEqual((rep["sources_added_or_edited"], rep["sources_skipped_oversized"]), (6, 0))

            def orient_ids(q: str) -> set[str]:
                out = _cli("orient", q, "--index", str(idx), "--k", "20", "--json")
                return {p["source_id"] for p in out["pointers"]}

            self.assertIn("big.txt", orient_ids("obsidianvault ledger"))  # non-vacuous
            self.assertFalse({s for s in orient_ids("benchmarkscratch artifact") if s.startswith("data_local/")})

            (corpus / "big.txt").write_bytes(b"obsidianvault " * 40)  # 560 bytes > 256
            rep = _cli("maintain", str(corpus), "--index", str(idx))
            self.assertEqual(rep["sources_withdrawn"], 1)
            self.assertEqual(rep["sources_skipped_oversized"], 1)
            self.assertTrue(rep["saved"])
            self.assertNotIn("big.txt", orient_ids("obsidianvault ledger"))

    def test_nested_dot_atlas_never_opened_any_case(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()  # macOS: /var/... is a symlink to /private/var/...
            corpus, idx = root / "corpus", root / "idx"
            # Different parents: `.atlas` and `.ATLAS` are one directory on case-insensitive filesystems.
            _write(corpus, _code_corpus(3) + [
                ("lower/.atlas/manifest.json", b'{"nestedatlasleak": 1}\n'),
                ("upper/.ATLAS/manifest.json", b'{"nestedatlasleak": 2}\n'),
                ("upper/control.txt", b"nestedcontrol visible\n"),
            ])
            real_open = chunk_mod._open_handle_bound
            opened: list[Path] = []

            def spy(path):
                opened.append(Path(path))
                return real_open(path)

            with mock.patch.object(chunk_mod, "_open_handle_bound", side_effect=spy):
                rep = _cli("maintain", str(corpus), "--index", str(idx), "--encoder", "hashing")
            self.assertIn(corpus / "upper" / "control.txt", opened)  # non-vacuous
            self.assertFalse([p for p in opened if ".atlas" in (part.lower() for part in p.parts)])
            self.assertEqual((rep["sources_seen"], rep["sources_excluded_total"]), (4, 0))

    def test_dot_atlas_pruned_even_with_empty_ignore_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, [("keep.txt", b"visiblecontrol\n"), (".AtLaS/manifest.json", b'{"leak": 1}\n'),
                          ("sub/.atlas/x.txt", b"nestedleak\n"), ("node_modules/lib.txt", b"vendored\n")])
            real_open = chunk_mod._open_handle_bound
            opened: list[Path] = []

            def spy(path):
                opened.append(Path(path))
                return real_open(path)

            with mock.patch.object(chunk_mod, "_open_handle_bound", side_effect=spy):
                scan = chunk_mod.scan_directory_sources(str(root), ignore_dirs=())
            ids = [sid for sid, _ in scan.sources]
            self.assertIn("keep.txt", ids)
            self.assertIn("node_modules/lib.txt", ids)  # the caller's empty ignore list is honored...
            self.assertFalse([sid for sid in ids if ".atlas" in sid.lower()])  # ...except `.atlas`
            self.assertFalse([p for p in opened if ".atlas" in (part.lower() for part in p.parts)])

    def test_honest_skip_breakdown_oversized_vs_binary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, mock.patch("atlas.cli._MAX_FILE_BYTES", 256):
            corpus, idx = Path(tmp) / "corpus", Path(tmp) / "idx"
            _write(corpus, _code_corpus(3) + [
                ("big.TXT", b"obsidianvault " * 40),  # 560 bytes > 256
                ("blob.bin", b"\x00\x01binary"),
                ("pic.PNG", b"\x89PNG\x00\x00"),
            ])
            rep = _cli("maintain", str(corpus), "--index", str(idx), "--encoder", "hashing")
            self.assertEqual(
                (rep["sources_skipped_oversized"], rep["sources_skipped_binary"], rep["sources_excluded_total"]),
                (1, 2, 3),
            )
            self.assertEqual(rep["sources_excluded_by_ext"], {".bin": 1, ".png": 1, ".txt": 1})

    def test_streaming_scan_stats_and_sentinels(self) -> None:
        self.assertIs(chunk_mod._stream_digest(io.BytesIO(b"a" * 300), 256), chunk_mod._OVERSIZED)
        self.assertIs(chunk_mod._stream_digest(io.BytesIO(b"ab\x00" + b"a" * 300), 256), chunk_mod._BINARY)
        self.assertEqual(chunk_mod._stream_digest(io.BytesIO(b"abc"), 256),
                         (hashlib.sha256(b"abc").hexdigest(), 3))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, [("keep.md", b"walrus keep\n"), ("blob.dat", b"\x00binary"), ("big.md", b"x" * 300)])
            expected = {sid: "0" * 64 for sid in ("keep.md", "blob.dat", "big.md")}
            stats: dict = {}
            streamed = []
            real_digest = chunk_mod._stream_digest

            def spy(stream, cap):
                streamed.append(cap)
                return real_digest(stream, cap)

            with mock.patch.object(chunk_mod, "_stream_digest", side_effect=spy):
                scan = chunk_mod.scan_directory_sources(
                    str(root), max_file_bytes=256, skip_unchanged_sha256=expected, scan_stats=stats)
            self.assertTrue(streamed)  # the streaming unchanged-file path ran
            self.assertEqual(scan.excluded, ["big.md", "blob.dat"])
            self.assertEqual(stats, {"oversized": 1, "binary": 1, "excluded_by_ext": {".dat": 1, ".md": 1}})
            plain: dict = {}
            same = chunk_mod.scan_directory_sources(str(root), max_file_bytes=256, scan_stats=plain)
            self.assertEqual((same.excluded, plain), (scan.excluded, stats))  # full-read path agrees
            self.assertEqual(chunk_mod.scan_directory_sources(str(root), max_file_bytes=256).excluded,
                             scan.excluded)  # stats are optional and change nothing

    def test_stray_nul_txt_indexed_with_raw_byte_custody(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus, idx = Path(tmp) / "corpus", Path(tmp) / "idx"
            body = bytearray(_lines_text(120))  # multi-unit; the stray NULs sit past the first unit
            mark = body.index(b"line 80 ")
            body[mark - 1] = 0  # the newline before line 80 becomes a stray NUL
            body[mark + 40] = 0
            body[mark:mark + 7] = b"nulvoxa"  # unique term inside the NUL-bearing unit
            raw = bytes(body)
            _write(corpus, _code_corpus(3) + [
                ("notes.txt", raw),
                ("wide.txt", ("utf16 text " * 40).encode("utf-16-le")),
                ("blob.md", b"text\x00" + b"x" * 400),
            ])
            rep = _cli("maintain", str(corpus), "--index", str(idx), "--encoder", "hashing")
            self.assertEqual((rep["sources_added_or_edited"], rep["sources_skipped_binary"]), (4, 2))
            self.assertEqual(rep["sources_excluded_by_ext"], {".md": 1, ".txt": 1})
            out = _cli("orient", "nulvoxa", "--index", str(idx), "--k", "5", "--json")
            ptrs = [p for p in out["pointers"] if p["source_id"] == "notes.txt"]
            self.assertTrue(ptrs)
            p = ptrs[0]
            span = (corpus / "notes.txt").read_bytes()[p["byte_start"]:p["byte_end"]]
            self.assertEqual((corpus / "notes.txt").read_bytes(), raw)  # never mutated on disk
            self.assertIn(b"\x00", span)  # the pointer covers the raw NUL...
            self.assertEqual(hashlib.sha256(span).hexdigest(), p["sha256"])  # ...and verifies on raw bytes
            self.assertEqual(p["source_version"], hashlib.sha256(raw).hexdigest()[:16])
            # The shell's own handle-bound verified read accepts the pointer and returns the raw bytes.
            state = SimpleNamespace(source_obs={"notes.txt": {"content_sha256": hashlib.sha256(raw).hexdigest()}})
            got = shell_mod._verified_bytes(state, Path(os.path.realpath(corpus)), (), SimpleNamespace(**p))
            self.assertEqual(got, span)
            again = _cli("maintain", str(corpus), "--index", str(idx))  # streamed path admits it too
            self.assertEqual((again["saved"], again["sources_withdrawn"]), (False, 0))

    def test_newly_excluded_dir_retired(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus, idx = Path(tmp) / "corpus", Path(tmp) / "idx"
            _write(corpus, _code_corpus(5) + [("vendor/lib.txt", b"vendoredquokka helper\n")])
            rep = _cli("maintain", str(corpus), "--index", str(idx), "--encoder", "hashing")
            self.assertEqual(rep["sources_added_or_edited"], 6)
            with mock.patch("atlas.cli._SKIP_DIRS", cli_mod._SKIP_DIRS | {"vendor"}):
                rep = _cli("maintain", str(corpus), "--index", str(idx))
            self.assertEqual((rep["sources_withdrawn"], rep["sources_added_or_edited"]), (1, 0))
            out = _cli("orient", "vendoredquokka helper", "--index", str(idx), "--k", "20", "--json")
            self.assertFalse({p["source_id"] for p in out["pointers"]} & {"vendor/lib.txt"})

    @_salient_cli
    def test_salient_maintain_orient_and_incremental_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus, idx = _salient_setup(tmp)
            bank = SalientBank.load(idx / cli_mod.SALIENT_FILE)
            self.assertEqual((len(bank), bank.r_slots), (24, 8))
            calls: list[object] = []
            spy = lambda enc: calls.append(enc) or FakeTokenEncoder()  # noqa: E731
            with mock.patch("atlas.cli._token_encoder_for", spy):
                rep = _cli("maintain", str(corpus), "--index", str(idx))  # no-op: salient kept in sync, not rewritten
            self.assertFalse(rep["saved"])
            self.assertEqual((rep["salient"]["saved"], rep["salient"]["sync"]), (False, None))
            self.assertEqual(len(calls), 0)  # a no-op maintain never loads the token-state transformer

            (corpus / "s05.txt").write_bytes(b"filler5 edited words here\n")
            (corpus / "s06.txt").unlink()
            rep = _cli("maintain", str(corpus), "--index", str(idx))  # WITHOUT --salient: auto-sync
            sync = rep["salient"]["sync"]
            self.assertTrue(rep["salient"]["saved"])
            self.assertEqual((sync["reused"], sync["encoded"], sync["dropped"], sync["rebuilt_epoch"]), (22, 1, 2, 0))
            bank = SalientBank.load(idx / cli_mod.SALIENT_FILE)
            live = _live_bindings(idx)
            self.assertNotIn("s06.txt", live)
            self.assertEqual(sorted(bank.bindings.tolist()), sorted(live.values()))  # edited s05 re-bound
            self.assertEqual(bank.r_slots, 8)  # G recompiled over the synced U
            self.assertFalse(_cli("orient", "x", "--index", str(idx), "--json").get("salient"))  # default untouched

            shutil.rmtree(corpus)  # orient --salient reads only the snapshot + salient.npz
            plain = _cli("orient", "qent", "--index", str(idx), "--k", "2", "--json")
            self.assertNotIn("s01.txt", {p["source_id"] for p in plain["pointers"]})  # non-vacuous
            out = _cli("orient", "qent", "--index", str(idx), "--k", "2", "--salient", "--json")
            got = list(zip((p["source_id"] for p in out["pointers"]), out["pointer_roles"]))
            self.assertEqual(got, [("s01.txt", "hop2"), ("s00.txt", "direct")])  # bridge reached in ONE pass via G
            self.assertTrue(all(s > 0 for s, r in zip(out["pointer_scores"], out["pointer_roles"]) if r == "hop2"))
            self.assertEqual({k: out["salient"][k] for k in ("r_slots", "g_fenced", "hop2_added", "n_excluded")},
                             {"r_slots": 8, "g_fenced": False, "hop2_added": 1, "n_excluded": 0})
            self.assertTrue(out["orientation_text"].endswith("[+1 salient G hop-2]"))
            lines = _cli_text("orient", "qent", "--index", str(idx), "--k", "2", "--salient").splitlines()
            self.assertTrue(lines[0].endswith("[+1 salient G hop-2]"))
            self.assertRegex(lines[1], r"^\[hop2\] \d\.\d{3} s01\.txt:L\d+-L\d+ bytes=\[\d+:\d+\] sha=[0-9a-f]{12}$")

    @_salient_cli
    def test_salient_rerank_clears_ordinal_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, idx = _salient_setup(tmp)
            real_load = cli_mod.Atlas.load

            def load_with_provenance(*args, **kwargs):
                atlas = real_load(*args, **kwargs)
                real_orient = atlas.orient

                def orient_with_provenance(*orient_args, **orient_kwargs):
                    res = real_orient(*orient_args, **orient_kwargs)
                    return replace(
                        res,
                        pointer_terms=(("qent",),) * len(res.pointers),
                        pointer_dup_counts=(1,) * len(res.pointers),
                    )

                atlas.orient = orient_with_provenance
                return atlas

            with mock.patch("atlas.cli.Atlas.load", side_effect=load_with_provenance):
                out = _cli("orient", "qent", "--index", str(idx), "--k", "2", "--salient", "--json")
            self.assertEqual([p["source_id"] for p in out["pointers"]], ["s01.txt", "s00.txt"])
            for field in (
                "pointer_terms", "pointer_dup_counts", "sibling_sources", "pointer_matched_terms",
                "pointer_other_spans", "pointer_hot_bands", "pointer_indexed_lines", "pointer_lanes",
                "pointer_q_overlap", "pointer_obs", "pointer_edited_lines", "pointer_delta_status", "pointer_adds",
            ):
                self.assertNotIn(field, out, field)

    @_salient_cli
    def test_salient_fail_closed_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus, idx = _salient_setup(tmp)
            orient = ["orient", "qent", "--index", str(idx), "--k", "2", "--json"]
            with self.assertRaises(SystemExit):
                cli_main(orient + ["--salient", "--sig-2hop"])
            with self.assertRaises(SystemExit):  # hashing has no token-state model
                _REAL_TOKEN_ENCODER_FOR(HashingEncoder(64))
            good = (idx / cli_mod.SALIENT_FILE).read_bytes()
            (idx / cli_mod.SALIENT_FILE).unlink()
            with self.assertRaises(SystemExit):
                cli_main(orient + ["--salient"])
            (idx / cli_mod.SALIENT_FILE).write_bytes(b"corrupted bank bytes")
            for argv in (orient + ["--salient"], ["maintain", str(corpus), "--index", str(idx)]):
                with self.assertRaises(SystemExit):
                    cli_main(argv)
            (idx / cli_mod.SALIENT_FILE).write_bytes(good)
            self.assertEqual(_cli(*orient, "--salient")["salient"]["hop2_added"], 1)  # non-vacuous baseline

            # Stale bank: a unit added to the snapshot behind salient.npz's back fences G entirely.
            atlas = Atlas.load(idx, cli_mod._encoder(idx, "auto"))
            atlas.maintain(add_or_edit_sources=[("new.txt", b"qent ba fresh unit\n")])
            atlas.save(idx)
            out = _cli(*orient, "--salient")
            self.assertEqual((out["salient"]["g_fenced"], out["salient"]["hop2_added"]), (True, 0))
            self.assertNotIn("hop2", out["pointer_roles"])
            self.assertTrue(out["pointers"])  # hop-1 still answers

    @_salient_cli
    def test_salient_serving_and_sync_shortcut_enforce_provenance(self) -> None:
        """P0: `orient --salient` fails closed on any live bank row without verified redaction provenance (a direct
        `build()` bank, blanked or stale census digests); maintain's `_sync_salient` never takes its no-op shortcut
        for such a bank, re-encoding it from census-verified bytes instead."""
        with tempfile.TemporaryDirectory() as tmp:
            corpus, idx = _salient_setup(tmp)
            path = idx / cli_mod.SALIENT_FILE
            orient = ["orient", "qent", "--index", str(idx), "--k", "2", "--salient", "--json"]
            self.assertEqual(_cli(*orient)["salient"]["hop2_added"], 1)  # verified bank serves (non-vacuous)
            good = SalientBank.load(path)
            good_bytes = path.read_bytes()

            def with_prov(span: list[str], src: list[str]) -> SalientBank:
                arrays = {k: getattr(good, k) for k in SalientBank._ARRAYS + SalientBank._G_ARRAYS}
                arrays.update(span_sha256=np.asarray(span, dtype="<U64"), source_sha256=np.asarray(src, dtype="<U64"))
                return SalientBank({k: v for k, v in good.metadata().items() if k != "format"}, arrays)

            n = len(good)
            st = Atlas.load(idx, cli_mod._encoder(idx, "auto")).head().payload
            ptrs = {int(u): st.pointers[int(u)] for u in st.active_ids}
            uids = sorted(ptrs)
            built = SalientBank.build(
                uids, [ptrs[u].binding_sha256 for u in uids],
                [(corpus / ptrs[u].source_id).read_bytes()[ptrs[u].byte_start:ptrs[u].byte_end].decode() for u in uids],
                FakeTokenEncoder(), source_ids=[ptrs[u].source_id for u in uids], k_slots=good.k_slots,
                epoch_id=good.epoch_id, df_max_frac=good.df_max_frac,
            ).compile_world_state(r_slots=8, local_window=24)
            src = good.source_sha256.tolist()
            for name, bad in (
                ("build", built),
                ("blank", with_prov([""] * n, [""] * n)),
                ("stale", with_prov(good.span_sha256.tolist(), ["0" * 64] + src[1:])),
            ):
                with self.subTest(bank=name):
                    bad.save(path)
                    with self.assertRaisesRegex(SystemExit, "provenance is unverified or stale"):
                        cli_main(orient)
            path.write_bytes(good_bytes)
            self.assertEqual(_cli(*orient)["salient"]["hop2_added"], 1)  # restored verified bank serves again

            # `_sync_salient` shortcut: identical model / epoch / bindings / compiled G; ONLY provenance is blanked.
            with_prov([""] * n, [""] * n).save(path)
            rep = _cli("maintain", str(corpus), "--index", str(idx))
            self.assertFalse(rep["saved"])  # the snapshot itself is unchanged
            self.assertTrue(rep["salient"]["saved"])
            self.assertEqual((rep["salient"]["sync"]["reused"], rep["salient"]["sync"]["encoded"]), (0, n))
            healed = SalientBank.load(path)
            self.assertEqual(healed.source_sha256.tolist(), src)
            self.assertEqual(_cli(*orient)["salient"]["hop2_added"], 1)

            # Integrity seal: a tampered sealed file fails closed on load; a seal-STRIPPED (unsealed) file is refused
            # by serving and fully re-encoded (never reused) by maintain, after which it serves again.
            with np.load(path) as z:
                arrays = {k: z[k] for k in z.files}
            meta = json.loads(str(arrays["metadata_json"]))
            self.assertRegex(meta.pop("content_sha256"), r"^[0-9a-f]{64}$")
            tampered = arrays["slots_q"].copy()
            tampered.flat[0] = tampered.flat[0] - 1 if tampered.flat[0] > -127 else tampered.flat[0] + 1
            np.savez(path, **{**arrays, "slots_q": tampered})
            with self.assertRaisesRegex(SystemExit, "content_sha256 mismatch"):
                cli_main(orient)
            np.savez(path, **{**arrays, "metadata_json": np.array(json.dumps(meta, sort_keys=True))})
            self.assertFalse(SalientBank.load(path).integrity_verified)
            with self.assertRaisesRegex(SystemExit, "provenance is unverified or stale"):
                cli_main(orient)
            rep = _cli("maintain", str(corpus), "--index", str(idx))
            self.assertTrue(rep["salient"]["saved"])
            self.assertEqual((rep["salient"]["sync"]["reused"], rep["salient"]["sync"]["encoded"]), (0, n))
            self.assertTrue(SalientBank.load(path).integrity_verified)
            self.assertEqual(_cli(*orient)["salient"]["hop2_added"], 1)

    @_salient_cli
    def test_salient_epoch_rotation_fences_g(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _, idx = _salient_setup(tmp)
            orient = ["orient", "qent", "--index", str(idx), "--k", "2", "--salient", "--json"]
            self.assertEqual(_cli(*orient)["salient"]["hop2_added"], 1)  # non-vacuous baseline
            atlas = Atlas.load(idx, cli_mod._encoder(idx, "auto"))
            before = _live_bindings(idx)
            atlas.maintain(rotate_epoch=True)  # epoch rotated behind salient.npz's back
            atlas.save(idx)
            self.assertEqual(_live_bindings(idx), before)  # bindings unchanged: only the epoch fence can fire
            out = _cli(*orient)
            self.assertEqual((out["salient"]["g_fenced"], out["salient"]["hop2_added"]), (True, 0))
            self.assertNotIn("hop2", out["pointer_roles"])
            self.assertTrue(out["pointers"])

    def test_cli_and_from_directory_fail_closed_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus"
            corpus.mkdir()
            # Reject --index == corpus_dir (prevents pruning real corpus files!)
            with self.assertRaises(SystemExit):
                cli_main(["maintain", str(corpus), "--index", str(corpus), "--encoder", "hashing"])
            # Reject --k <= 0
            idx = Path(tmp) / "idx"
            rep_empty = _cli("maintain", str(corpus), "--index", str(idx), "--encoder", "hashing")
            self.assertTrue(rep_empty["saved"])
            self.assertTrue((idx / "manifest.json").exists())
            with self.assertRaises(SystemExit):
                cli_main(["orient", "hello", "--index", str(idx), "--k", "0"])
            # Malformed manifest fails cleanly with SystemExit
            bad = Path(tmp) / "bad"
            bad.mkdir()
            (bad / "manifest.json").write_text("{not-json", encoding="utf-8")
            with self.assertRaises(SystemExit):
                cli_main(["orient", "hello", "--index", str(bad)])
            # from_directory refuses overwriting an existing index or overlapping root
            with self.assertRaises(FileExistsError):
                Atlas.from_directory(corpus, encoder=HashingEncoder(64), atlas_dir=idx)
            with self.assertRaises(ValueError):
                Atlas.from_directory(corpus, encoder=HashingEncoder(64), atlas_dir=corpus)

    def test_local_transformer_encoder_lazy_load(self) -> None:
        from atlas.embed import LocalTransformerEncoder

        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "models--BAAI--bge-small-en-v1.5" / "snapshots" / "abc123456789"
            snap.mkdir(parents=True)
            with mock.patch("transformers.AutoModel.from_pretrained", side_effect=AssertionError("eager load")):
                enc = LocalTransformerEncoder(snap, dim=256, device="cpu")
                self.assertEqual(enc.dim, 256)
                self.assertEqual(enc.model_id, "hf:BAAI--bge-small-en-v1.5@abc123456789:d=256:pool=cls")
                self.assertEqual(enc.encode_queries([]).shape, (0, 256))
                self.assertIsNone(enc._model)
            with self.assertRaises(FileNotFoundError):
                LocalTransformerEncoder(Path(tmp) / "missing_snap", dim=256, device="cpu")


if __name__ == "__main__":
    unittest.main()
