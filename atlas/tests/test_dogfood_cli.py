"""Dogfood surface: line spans, boilerplate-free signature clues, ergonomic Atlas, lean CLI."""
from __future__ import annotations

import contextlib
from dataclasses import replace
import hashlib
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from atlas import Atlas, AtlasSnapshot, HashingEncoder, chunk_bytes
from atlas import cli as cli_mod
from atlas.cli import main as cli_main
from atlas.engine import signature_clue

BOILER = ("def", "else", "json")
BRIDGE = ("zephyrlink", "quasarbridge")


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
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert cli_main(list(argv)) == 0
    return json.loads(buf.getvalue())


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


if __name__ == "__main__":
    unittest.main()
