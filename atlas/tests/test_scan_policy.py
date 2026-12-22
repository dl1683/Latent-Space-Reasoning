"""Scan exclusion policy (`.gitignore`, directory/credential defaults, `--exclude`) and the fail-closed
Tier-1 bank states, through the scanner and both command-line entry points."""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest import mock

from atlas import __main__ as main_mod
from atlas import chunk as chunk_mod
from atlas import cli as cli_mod
from atlas import engine as engine_mod
from atlas.chunk import IgnorePolicyError, compile_exclude_globs, parse_gitignore, scan_directory_sources
from atlas.embed import HashingEncoder
from atlas.engine import Atlas
from atlas.kv_reader import KvBankStore
from atlas.snapshot import AtlasSnapshot

FP = hashlib.sha256(b"fp").hexdigest()
MAIN, CLI = "main", "cli"


def _link_dir(link: Path, target: Path) -> bool:
    try:
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
        else:
            os.symlink(target, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        return False
    return True


class _Case(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.corpus = self.root / "corpus"
        self.corpus.mkdir()
        self.idx = self.root / "idx"
        self.kv = self.root / "idx.kv"

    def put(self, files: dict[str, str | bytes], base: Path | None = None) -> None:
        for rel, data in files.items():
            p = (base or self.corpus) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data if isinstance(data, bytes) else data.encode())

    def ids(self, **kw) -> set[str]:
        scan = scan_directory_sources(str(self.corpus), **kw)
        self.assertEqual((scan.errors, scan.excluded), ([], []))
        return {sid for sid, _ in scan.sources} | set(scan.empty)

    @contextlib.contextmanager
    def opened(self):
        """Every path the scanner or a direct --add opens, relative to the temporary root."""
        seen: list[str] = []
        real = chunk_mod._open_handle_bound

        def spy(path):
            seen.append(Path(path).relative_to(self.root).as_posix())
            return real(path)

        with mock.patch.object(chunk_mod, "_open_handle_bound", side_effect=spy):
            yield seen

    def run_cmd(self, entry, *argv) -> tuple[dict, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(entry([str(a) for a in argv]), 0)
        return json.loads(out.getvalue()), err.getvalue()

    def refuse(self, pattern: str, entry, *argv) -> None:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaisesRegex(SystemExit, pattern):
            entry([str(a) for a in argv])

    def build(self, *flags) -> None:
        self.run_cmd(main_mod.main, "build", self.corpus, "--out", self.idx, "--encoder", "hash", "--dim", "64", *flags)

    def update(self, via: str, *flags) -> tuple:
        """`(entry, *argv)` of one corpus sync through either entry point."""
        if via == MAIN:
            return (main_mod.main, "maintain", self.idx, "--sync", self.corpus, *flags)
        return (cli_mod.main, "maintain", self.corpus, "--index", self.idx, *flags)

    def active(self) -> set[str]:
        return AtlasSnapshot.load(self.idx).active_source_ids()

    def manifest(self) -> bytes:
        return (self.idx / "manifest.json").read_bytes()


class PatternTests(unittest.TestCase):
    def ignored(self, text: str, path: str, is_dir: bool = False) -> bool | None:
        for rule in reversed(parse_gitignore(text)):
            if rule.matches(tuple(path.split("/")), is_dir):
                return not rule.negated
        return None

    def test_gitignore_subset(self) -> None:
        yes, no = True, None
        for text, path, is_dir, want in (
            ("*.log", "a/b/x.log", False, yes), ("*.log", "x.logs", False, no), ("*.LOG", "x.log", False, no),
            ("/top.md", "top.md", False, yes), ("/top.md", "a/top.md", False, no),
            ("a/b", "a/b", False, yes), ("a/b", "x/a/b", False, no), ("a/*", "a/b/c", False, no),
            ("tmp/", "x/tmp", True, yes), ("tmp/", "tmp", False, no),
            ("a/**/z", "a/z", False, yes), ("a/**/z", "a/b/c/z", False, yes), ("a/**/z", "a/b/y", False, no),
            ("**/z", "z", False, yes), ("**/y/z", "a/b/y/z", False, yes),
            ("a/**", "a/b", False, yes), ("a/**", "a", True, no), ("a**b", "axxb", False, yes),
            ("a**/b", "a/x/b", False, no), ("?.md", "a.md", False, yes), ("?.md", ".md", False, no),
            ("[a-c]1", "b1", False, yes), ("[!a-c]1", "b1", False, no), ("[^a-c]1", "d1", False, yes),
            ("[]x]1", "]1", False, yes), ("[a-]1", "-1", False, yes), ("[\\]]1", "]1", False, yes),
            ("# note", "# note", False, no), ("\\#x", "#x", False, yes), ("\\!x", "!x", False, yes),
            ("x  ", "x", False, yes), ("x\\ ", "x ", False, yes), ("x\\ ", "x", False, no),
            ("\\*x", "*x", False, yes), ("\\*x", "ax", False, no), ("x\r\n\r\ny\r\n", "x", False, yes),
            ("\ufeffx", "x", False, yes), ("*.md\n!keep.md", "keep.md", False, False),
            ("!keep.md\n*.md", "keep.md", False, yes), ("/\n!\n", "x", False, no),
        ):
            with self.subTest(text=text, path=path, is_dir=is_dir):
                self.assertIs(self.ignored(text, path, is_dir), want)
        for bad in ("[ab", "x\\", "[z-a]", "[[:alpha:]]x", "a//b", "a\x00b", "# c\x00", "[a\\"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "line 2"):
                parse_gitignore("ok\n" + bad)

    def test_exclude_globs_match_ids_literally_on_every_platform(self) -> None:
        def hit(pat: str, path: str, is_dir: bool = False) -> bool:
            return compile_exclude_globs([pat])[0].matches(tuple(path.split("/")), is_dir)

        for pat, path, is_dir, want in (
            ("a\\b.txt", "x/a\\b.txt", False, True), ("a\\b.txt", "a/b.txt", False, False),  # POSIX file name
            ("a/b.txt", "a\\b.txt", False, False), ("a\\*", "a\\b", False, True),
            ("Data", "data", False, False), ("docs/*", "docs/a/b", False, False), ("docs/*", "x/docs/a", False, False),
            ("docs/**", "docs/a/b", False, True), ("docs/**", "docs", True, True), ("a/**/b", "a/b", False, True),
            ("priv/", "x/priv", True, True), ("priv/", "x/priv", False, False), ("[*]x", "*x", False, True),
            ("!x", "!x", False, True),
        ):
            with self.subTest(pat=pat, path=path, is_dir=is_dir):
                self.assertIs(hit(pat, path, is_dir), want)
        for bad in ("", "/", "[ab", "a//b", "../x", "./x", "a\x00"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compile_exclude_globs([bad])
        with self.assertRaises(ValueError):
            compile_exclude_globs("*.md")

    def test_hostile_patterns_stay_fast(self) -> None:
        start = time.perf_counter()
        self.assertIsNone(self.ignored("*a" * 60 + "b", "a" * 250))
        self.assertIsNone(self.ignored("**/a/" * 40 + "b", "/".join("a" * 200)))
        self.assertLess(time.perf_counter() - start, 5.0)


class ScannerPolicyTests(_Case):
    def test_defaults_gitignore_and_nested_rules(self) -> None:
        self.put({
            ".gitignore": "*.log\n/private/\n!.env\n!dist/\ngen/*\n!gen/keep.md\n",
            "a.md": "a\n", "x.log": "x\n", "private/p.md": "p\n", "sub/private/q.md": "q\n",
            "sub/.gitignore": "!keep.log\n/only.md\n", "sub/keep.log": "k\n", "sub/drop.log": "d\n",
            "sub/only.md": "o\n", "sub/deep/only.md": "o\n", "private/.gitignore": "!p.md\n",
            "gen/keep.md": "k\n", "gen/other.md": "o\n",
            "dist/bundle.js": "b\n", "Build/x.js": "b\n", "pkg/.next/s.js": "s\n", "target/t.rs": "t\n",
            ".env": "K=1\n", "cfg/.ENV.local": "K=1\n", ".env.example": "K=\n", "cfg/.env.defaults": "K=\n",
            ".env.example.bak": "K=1\n", "tls/Server.PEM": "k\n", "tls/a.key": "k\n", "tls/a.p12": "k\n",
            "tls/a.pfx": "k\n", "ssh/id_rsa": "k\n", "ssh/id_ed25519": "k\n", "ssh/id_rsa.pub": "k\n",
            ".git/config": "synthetic, not a repository\n",
        })
        base = {".gitignore", "a.md", "sub/.gitignore", "sub/private/q.md", "sub/keep.log", "sub/deep/only.md",
                "gen/keep.md", ".env.example", "cfg/.env.defaults", "ssh/id_rsa.pub"}
        secrets = {".env", "cfg/.ENV.local", ".env.example.bak", "tls/Server.PEM", "tls/a.key", "tls/a.p12",
                   "tls/a.pfx", "ssh/id_rsa", "ssh/id_ed25519"}
        with self.opened() as seen:
            self.assertEqual(self.ids(), base)
        self.assertEqual({p.removeprefix("corpus/") for p in seen}, base)  # nothing excluded was opened
        self.assertEqual(self.ids(ignore_secrets=False), base | secrets)
        self.assertEqual(self.ids(respect_gitignore=False), base | {
            "x.log", "private/p.md", "private/.gitignore", "sub/drop.log", "sub/only.md", "gen/other.md"})
        shutil.rmtree(self.corpus / ".git")  # an exported tree behaves identically
        self.assertEqual(self.ids(), base)

    def test_explicit_globs_beat_negation(self) -> None:
        self.put({".gitignore": "!secret.md\n!docs/\n", "secret.md": "s\n", "docs/a.md": "a\n", "b/docs/c.md": "c\n",
                  "keep.md": "k\n"})
        self.assertEqual(self.ids(exclude_globs=["secret.md", "/docs"]), {".gitignore", "b/docs/c.md", "keep.md"})
        self.assertEqual(self.ids(exclude_globs=["docs"]), {".gitignore", "secret.md", "keep.md"})
        with self.opened() as seen, self.assertRaises(ValueError):
            scan_directory_sources(str(self.corpus), exclude_globs=["[bad"])
        self.assertEqual(seen, [])

    def test_unusable_gitignore_aborts_the_scan(self) -> None:
        target = self.root / "elsewhere"
        self.put({"rules": "*.md\n"}, target)
        gi = self.corpus / "sub" / ".gitignore"
        cases = {"utf8": b"\xff\xfe*\n", "malformed": b"[ab\n", "nul_comment": b"# c\x00\n",
                 "oversized": b"#" * (chunk_mod.MAX_GITIGNORE_BYTES + 1),
                 "directory": None, "link": target, "file_link": target / "rules"}
        for name, body in cases.items():
            with self.subTest(case=name):
                shutil.rmtree(self.corpus)
                self.put({"sub/a.md": "a\n", "sub/deep/b.md": "b\n"})
                if body is None:
                    gi.mkdir()
                elif name == "link":
                    if not _link_dir(gi, body):
                        continue
                elif name == "file_link":
                    try:
                        os.symlink(body, gi)
                    except OSError:
                        continue
                else:
                    gi.write_bytes(body)
                with self.opened() as seen, self.assertRaises(IgnorePolicyError):
                    scan_directory_sources(str(self.corpus))
                self.assertFalse([p for p in seen if p.endswith(".md")])  # nothing beside or below it was read
                self.assertFalse([p for p in seen if p.startswith("elsewhere")])
                if name == "link":
                    os.unlink(gi) if os.name != "nt" else os.rmdir(gi)
        shutil.rmtree(self.corpus)
        self.put({".gitignore": "x\n", "a.md": "a\n"})
        with mock.patch.object(chunk_mod, "_open_handle_bound", side_effect=PermissionError("denied")), \
                self.assertRaises(IgnorePolicyError):
            scan_directory_sources(str(self.corpus))
        with mock.patch.object(chunk_mod, "_canonical_handle_path", return_value=target / "rules"), \
                self.assertRaises(IgnorePolicyError):  # the opened handle is some other file
            scan_directory_sources(str(self.corpus))

    def test_policy_root_applies_ancestor_rules_to_a_subtree(self) -> None:
        self.put({".gitignore": "/a/b/drop.md\n", "a/.gitignore": "*.tmp\n!b/keep.tmp\n", "a/b/drop.md": "d\n",
                  "a/b/x.tmp": "x\n", "a/b/keep.tmp": "k\n", "a/b/ok.md": "o\n", "a/build/z.md": "z\n"})

        def sub(rel: str, **kw) -> set[str]:
            scan = scan_directory_sources(str(self.corpus / rel), policy_root=self.corpus, **kw)
            return {sid for sid, _ in scan.sources}

        self.assertEqual(sub("a/b"), {"keep.tmp", "ok.md"})
        self.assertEqual(sub("a/b", exclude_globs=["a/b/ok.md"]), {"keep.tmp"})
        self.assertEqual(sub("a/build"), set())
        with self.assertRaisesRegex(ValueError, "outside its policy root"):
            scan_directory_sources(str(self.corpus), policy_root=self.corpus / "a")


class SyncPolicyTests(_Case):
    def test_flags_reach_every_entry_point(self) -> None:
        self.put({".gitignore": "ignored.md\n", "ignored.md": "i\n", "a.md": "a\n", "b/skip.md": "s\n", "c.tmp": "c\n",
                  ".env": "K=1\n"})
        base = {".gitignore", "a.md", "b/skip.md", "c.tmp"}
        flags = ("--exclude", "b/*.md", "--exclude", "*.tmp", "--no-gitignore", "--include-secrets")
        want = {".gitignore", "ignored.md", "a.md", ".env"}
        self.build()
        self.assertEqual(self.active(), base)
        for via in (MAIN, CLI):
            with self.subTest(via=via):
                self.run_cmd(*self.update(via, *flags))
                self.assertEqual(self.active(), want)
                self.run_cmd(*self.update(via))  # flags are per run: the defaults retire what they exclude
                self.assertEqual(self.active(), base)
        self.build(*flags)
        self.assertEqual(self.active(), want)
        before = self.manifest()
        for entry in (self.update(MAIN), self.update(CLI),
                      (main_mod.main, "build", self.corpus, "--out", self.idx)):
            self.refuse("--exclude", *entry, "--exclude", "[bad")
            if os.name == "nt":
                self.refuse("use '/'", *entry, "--exclude", "b\\skip.md")
        self.assertEqual(self.manifest(), before)

    def test_new_exclusions_retire_indexed_sources_unread(self) -> None:
        for via in (MAIN, CLI):
            with self.subTest(via=via):
                shutil.rmtree(self.corpus)
                shutil.rmtree(self.idx, ignore_errors=True)
                self.put({"keep.md": "keep\n", "same.md": "unchanged\n", "empty.md": "", "edited.md": "v1\n"})
                self.build()
                self.put({".gitignore": "same.md\nempty.md\nedited.md\n", "edited.md": "v2\n"})
                with self.opened() as seen:
                    self.run_cmd(*self.update(via))
                self.assertEqual(self.active(), {".gitignore", "keep.md"})
                self.assertFalse({"corpus/same.md", "corpus/empty.md", "corpus/edited.md"} & set(seen))

    def test_failed_policy_changes_nothing_and_read_errors_still_shield(self) -> None:
        self.put({"a.md": "a\n", "sub/b.md": "b\n", "gone.md": "g\n"})
        self.build()
        KvBankStore(self.kv, fingerprint=FP)
        before = self.manifest()
        (self.corpus / "gone.md").unlink()
        self.put({"sub/.gitignore": "[bad\n"})
        for cmd in (self.update(MAIN), self.update(CLI), (main_mod.main, "build", self.corpus, "--out", self.idx),
                    (main_mod.main, "maintain", self.idx, "--add", self.corpus / "sub"),
                    (*self.update(MAIN, "--no-gitignore"), "--add", self.corpus / "sub", "--exclude", "[bad")):
            with self.subTest(cmd=cmd[1]):
                self.refuse("ignore rules|--exclude", *cmd)
        self.assertEqual(self.manifest(), before)
        self.assertEqual(set(KvBankStore.open_existing(self.kv).revoked()), set())
        # Control: a transient read error on an admitted file protects it, while real deletions retire.
        self.put({"sub/.gitignore": "# fine\n"})
        real = chunk_mod._open_handle_bound

        def flaky(path):
            if Path(path).name == "b.md":
                raise PermissionError("transient")
            return real(path)

        with mock.patch.object(chunk_mod, "_open_handle_bound", side_effect=flaky):
            out, _ = self.run_cmd(*self.update(MAIN))
        self.assertEqual(out["read_errors"], ["sub/b.md"])
        self.assertEqual(self.active(), {"a.md", "sub/b.md", "sub/.gitignore"})

    def test_overlapping_add_inherits_the_sync_policy(self) -> None:
        self.put({"a.md": "a\n", "private/p.md": "p\n", "private/n/q.md": "q\n", "docs/d.md": "d\n",
                  "docs/drop.md": "x\n", "docs/.env": "K=1\n", "build/o.md": "o\n"})
        self.build()
        self.assertIn("private/p.md", self.active())
        self.put({".gitignore": "private/\n/docs/drop.md\n"})
        for target, note in (("private", True), ("private/n", True), ("private/p.md", True), ("docs/drop.md", True),
                             ("docs/.env", True), ("build", True), ("build/o.md", True), ("docs", False)):
            with self.subTest(target=target), self.opened() as seen:
                _, err = self.run_cmd(*self.update(MAIN, "--add", self.corpus / target))
                self.assertEqual("skipped" in err, note)
                self.assertFalse([p for p in seen if p.startswith(("corpus/private", "corpus/build"))
                                  or p.endswith(("drop.md", ".env"))])
                excluded = ("p.md", "q.md", "drop.md", "o.md", ".env")
                self.assertFalse({sid for sid in self.active() if sid.endswith(excluded)})
        # Root-relative --exclude, judged against the sync root for a directory and a file target.
        for target in ("docs", "docs/d.md"):
            with self.subTest(exclude=target), self.opened() as seen:
                self.run_cmd(*self.update(MAIN, "--add", self.corpus / target, "--exclude", "docs/d.md"))
                self.assertNotIn("corpus/docs/d.md", seen)
        # Opting out admits it again.
        self.run_cmd(*self.update(MAIN, "--add", self.corpus / "private", "--no-gitignore"))
        self.assertIn("p.md", self.active())

    def test_add_of_a_parent_never_rescans_the_synced_corpus(self) -> None:
        self.put({"a.md": "a\n", "docs/d.md": "d\n", "docs/k.md": "k\n", "drop.md": "x\n"})
        self.build()
        self.put({".gitignore": "/drop.md\n"})
        self.put({"side.md": "s\n", "other/docs/d.md": "o\n"}, self.root / "up")
        shutil.move(self.corpus, self.root / "up" / "corpus")
        self.corpus = self.root / "up" / "corpus"
        with self.opened() as seen:
            self.run_cmd(*self.update(MAIN, "--add", self.root / "up", "--exclude", "docs/d.md"))
        self.assertEqual(self.active(), {".gitignore", "a.md", "docs/k.md", "side.md", "other/docs/d.md"})
        self.assertFalse({"up/corpus/docs/d.md", "up/corpus/drop.md"} & set(seen))
        self.assertEqual(seen.count("up/corpus/a.md"), 1)

    def test_nul_in_an_ignore_comment_changes_nothing(self) -> None:
        self.put({"a.md": "a\n", "gone.md": "g\n"})
        self.build()
        KvBankStore(self.kv, fingerprint=FP)
        before = self.manifest()
        (self.corpus / "gone.md").unlink()
        self.put({".gitignore": b"# note\x00\n*.tmp\n"})
        for cmd in (self.update(MAIN), self.update(CLI), (main_mod.main, "build", self.corpus, "--out", self.idx)):
            with self.subTest(cmd=cmd[1]):
                self.refuse("line 1: NUL byte", *cmd)
        self.assertEqual(self.manifest(), before)
        self.assertEqual(set(KvBankStore.open_existing(self.kv).revoked()), set())

    def test_standalone_add_applies_secret_and_exclude_rules(self) -> None:
        self.put({"a.md": "a\n"})
        self.build()
        ext = self.root / "ext"
        self.put({".env": "K=1\n", "n.md": "n\n", ".gitignore": "g.md\n", "g.md": "g\n", "s/x.key": "k\n"}, ext)
        add = (main_mod.main, "maintain", self.idx, "--add")
        for args in ((ext / ".env",), (ext / "n.md", "--exclude", "n.md"),
                     (ext / "n.md", "--root", self.root, "--exclude", "ext/*.md")):
            with self.subTest(args=args), self.opened() as seen:
                self.assertIn("skipped", self.run_cmd(*add, *args)[1])
                self.assertEqual(seen, [])
                self.assertEqual(self.active(), {"a.md"})
        self.run_cmd(*add, ext)
        self.assertEqual(self.active(), {"a.md", "n.md", ".gitignore"})
        self.run_cmd(*add, ext / ".env", "--include-secrets")
        self.assertIn(".env", self.active())


class BankStateTests(_Case):
    def setUp(self) -> None:
        super().setUp()
        self.put({"a.md": "a\n", "b.md": "b\n"})
        self.build()
        self.custom = self.root / "custom"

    def attach(self, where: str) -> Path:
        bank = self.custom if where == "linked" else self.kv
        KvBankStore(bank, fingerprint=FP)
        if where == "linked":
            main_mod._link_kv_dir(self.idx, bank)
        return bank

    def test_missing_or_corrupt_head_is_refused_everywhere(self) -> None:
        link = self.idx / "tier1.json"
        commands = {
            "withdraw": (main_mod.main, "maintain", self.idx, "--withdraw", "b.md"),
            "sync": self.update(MAIN), "cli": self.update(CLI),
            "tier1": self.update(MAIN, "--kv-model", self.root / "model"),
            "rebuild": (main_mod.main, "build", self.corpus, "--out", self.idx),
            "tier1 rebuild": (main_mod.main, "build", self.corpus, "--out", self.idx, "--no-containers",
                              "--kv-model", self.root / "m"),
        }
        (self.corpus / "b.md").unlink()
        for where in ("linked", "default"):
            for fault in ("missing", "corrupt", "vanished"):
                if (where, fault) == ("default", "vanished"):
                    continue  # nothing records an unlinked bank: absent means there is none
                bank = self.attach(where)
                head = bank / "HEAD"
                if fault == "vanished":
                    shutil.rmtree(bank)
                elif fault == "missing":
                    head.unlink()
                else:
                    head.write_bytes(b"{not json")
                before, linked = self.manifest(), link.read_bytes() if link.exists() else None
                for name, cmd in commands.items():
                    with self.subTest(where=where, fault=fault, cmd=name), \
                            mock.patch.object(main_mod, "_make_kv_reader") as reader, self.opened() as seen:
                        self.refuse("Tier-1 KV bank at .* is unavailable", *cmd)
                        reader.assert_not_called()
                        self.assertEqual(seen, [])  # refused before the scan
                        self.assertEqual(self.manifest(), before)
                        self.assertEqual(link.read_bytes() if link.exists() else None, linked)
                        self.assertEqual(head.read_bytes() if head.exists() else None,
                                         b"{not json" if fault == "corrupt" else None)
                        self.assertFalse((bank / "revoked.jsonl").exists())
                shutil.rmtree(bank, ignore_errors=True)
                link.unlink(missing_ok=True)

    def test_explicit_absent_bank_needs_creation_intent(self) -> None:
        before = self.manifest()
        for cmd in ((main_mod.main, "maintain", self.idx, "--withdraw", "b.md"),
                    (main_mod.main, "build", self.corpus, "--out", self.idx)):
            self.refuse("needs --kv-model", *cmd, "--kv-dir", self.custom)
        self.assertEqual(self.manifest(), before)
        self.assertFalse(self.custom.exists())
        reader = mock.MagicMock(fingerprint=FP)
        with mock.patch.object(main_mod, "_make_kv_reader", return_value=reader), \
                mock.patch.object(main_mod, "sync_tier1", return_value={}):
            self.run_cmd(main_mod.main, "maintain", self.idx, "--withdraw", "b.md", "--kv-dir", self.custom,
                         "--kv-model", self.root / "m")  # first creation, then the fenced commit
        self.assertTrue((self.custom / "HEAD").exists())
        self.assertEqual(main_mod._linked_kv_dir(self.idx), self.custom)
        self.assertEqual(self.active(), {"a.md"})

    def test_explicit_bank_never_bypasses_an_unlinked_default_bank(self) -> None:
        before = self.manifest()
        (self.corpus / "b.md").unlink()
        for fault, pattern in (("missing", "unavailable"), ("corrupt", "unavailable"), (None, "unlinked default")):
            for custom_exists in (False, True):
                shutil.rmtree(self.kv, ignore_errors=True)
                shutil.rmtree(self.custom, ignore_errors=True)
                head = self.attach("default") / "HEAD"
                if fault == "missing":
                    head.unlink()
                elif fault == "corrupt":
                    head.write_bytes(b"{not json")
                if custom_exists:
                    KvBankStore(self.custom, fingerprint=FP)
                extra = ("--kv-dir", self.custom) + (() if custom_exists else ("--kv-model", self.root / "m"))
                for cmd in (self.update(MAIN),
                            (main_mod.main, "build", self.corpus, "--out", self.idx, "--no-containers")):
                    with self.subTest(fault=fault, custom_exists=custom_exists, cmd=cmd[1]), \
                            mock.patch.object(main_mod, "_make_kv_reader") as reader, self.opened() as seen:
                        self.refuse(pattern, *cmd, *extra)
                        reader.assert_not_called()
                        self.assertEqual(seen, [])
                        self.assertEqual(self.manifest(), before)
                        self.assertFalse((self.idx / "tier1.json").exists())
                        self.assertEqual(self.custom.exists(), custom_exists)
                        self.assertEqual(head.exists(), fault != "missing")
                        self.assertFalse(any((b / "revoked.jsonl").exists() for b in (self.kv, self.custom)))
        # A linked bank is the recorded attachment: a directory left at the default path is not in use.
        main_mod._link_kv_dir(self.idx, self.custom)
        self.run_cmd(*self.update(MAIN, "--kv-dir", self.custom))
        self.assertEqual(self.active(), {"a.md"})

    def test_default_bank_appearing_beside_an_explicit_one_aborts(self) -> None:
        KvBankStore(self.custom, fingerprint=FP)
        before = self.manifest()
        (self.corpus / "b.md").unlink()
        real = main_mod.scan_directory_sources

        def scan(root, **kw):
            out = real(root, **kw)
            KvBankStore(self.kv, fingerprint=FP)
            return out

        with mock.patch.object(main_mod, "scan_directory_sources", side_effect=scan):
            self.refuse("changed concurrently", *self.update(MAIN, "--kv-dir", self.custom))
        self.assertEqual(self.manifest(), before)

    def test_rebuild_keeps_the_pinned_bank_expectation_after_the_fence(self) -> None:
        other = hashlib.sha256(b"other").hexdigest()

        def vanish() -> None:
            shutil.rmtree(self.kv)

        def swap() -> None:
            shutil.rmtree(self.kv)
            KvBankStore(self.kv, fingerprint=other)

        def appear() -> None:
            KvBankStore(self.kv, fingerprint=FP)

        (self.corpus / "b.md").unlink()
        before, real = self.manifest(), main_mod.check_tier1_fence
        for attached, change in ((True, vanish), (True, swap), (False, appear)):
            with self.subTest(change=change.__name__):
                shutil.rmtree(self.kv, ignore_errors=True)
                if attached:
                    self.attach("default")

                def fence(*args, change=change, **kw):
                    real(*args, **kw)
                    change()

                with mock.patch.object(main_mod, "check_tier1_fence", side_effect=fence) as fenced:
                    self.refuse("unavailable|changed concurrently", main_mod.main, "build", self.corpus,
                                "--out", self.idx)
                fenced.assert_called_once()
                self.assertEqual(self.manifest(), before)
                self.assertEqual(self.kv.exists(), change is not vanish)  # never recreated
                self.assertFalse((self.kv / "revoked.jsonl").exists())

    def refuse_rebuild_after_fence(self, change, *flags) -> None:
        """`change()` runs right after the fence passed: the rebuild must neither revoke nor publish."""
        before, real = self.manifest(), main_mod.check_tier1_fence

        def fence(*args, **kw) -> None:
            real(*args, **kw)
            change()

        with mock.patch.object(main_mod, "check_tier1_fence", side_effect=fence) as fenced, \
                mock.patch.object(main_mod, "revoke_tier1", wraps=main_mod.revoke_tier1) as revoke:
            self.refuse("changed concurrently", main_mod.main, "build", self.corpus, "--out", self.idx, *flags)
        fenced.assert_called_once()
        revoke.assert_not_called()
        self.assertEqual(self.manifest(), before)
        self.assertFalse(any((b / "revoked.jsonl").exists() for b in (self.kv, self.custom)))

    def advance_bank(self) -> None:
        store = KvBankStore.open_existing(self.kv)
        store.publish(store.head(), data_version=store.head().data_version + 1)

    def replace_bank(self) -> None:
        shutil.rmtree(self.kv)
        KvBankStore(self.kv, fingerprint=FP)

    def attach_generation_one(self) -> None:
        shutil.rmtree(self.kv, ignore_errors=True)
        self.attach("default")
        self.advance_bank()
        self.assertEqual(KvBankStore.open_existing(self.kv).head().generation, 1)

    def assert_untouched_bank(self, generation: int) -> None:
        now = KvBankStore.open_existing(self.kv)
        self.assertEqual((now.fingerprint, now.head().generation), (FP, generation))
        self.assertFalse((self.kv / "revoked.jsonl").exists())

    def refuse_rebuild_during_old_load(self, change, *flags) -> None:
        """`change()` runs while the rebuild loads the snapshot it replaces, after the early checks."""
        before, real, fired = self.manifest(), AtlasSnapshot.load, []

        def load(*args, **kw):
            old = real(*args, **kw)
            if not fired:
                fired.append(True)
                change()
            return old

        with mock.patch.object(AtlasSnapshot, "load", side_effect=load), \
                mock.patch.object(main_mod, "revoke_tier1", wraps=main_mod.revoke_tier1) as revoke:
            self.refuse("changed concurrently", main_mod.main, "build", self.corpus, "--out", self.idx, *flags)
        self.assertTrue(fired)
        revoke.assert_not_called()
        self.assertEqual(self.manifest(), before)
        self.assertFalse(any((b / "revoked.jsonl").exists() for b in (self.kv, self.custom)))

    def test_rebuild_refuses_a_default_bank_appearing_during_the_old_snapshot_load(self) -> None:
        (self.corpus / "b.md").unlink()
        KvBankStore(self.custom, fingerprint=FP)
        self.refuse_rebuild_during_old_load(lambda: KvBankStore(self.kv, fingerprint=FP), "--kv-dir", self.custom)
        # Control: with no default bank the same command revokes in the explicit one and publishes.
        shutil.rmtree(self.kv)
        self.run_cmd(main_mod.main, "build", self.corpus, "--out", self.idx, "--kv-dir", self.custom)
        self.assertEqual(self.active(), {"a.md"})
        self.assertTrue(KvBankStore.open_existing(self.custom).revoked())

    def test_rebuild_refuses_a_bank_swapped_during_the_old_snapshot_load(self) -> None:
        (self.corpus / "b.md").unlink()
        for change, generation in ((self.replace_bank, 0), (self.advance_bank, 2)):
            with self.subTest(generation=generation):
                self.attach_generation_one()
                self.refuse_rebuild_during_old_load(change)
                self.assert_untouched_bank(generation)

    def test_maintain_refuses_a_swapped_bank_before_its_revocation(self) -> None:
        (self.corpus / "b.md").unlink()
        before = self.manifest()
        for via, mod in ((MAIN, main_mod), (CLI, cli_mod)):
            for change, generation in ((self.replace_bank, 0), (self.advance_bank, 2)):
                with self.subTest(via=via, generation=generation):
                    self.attach_generation_one()
                    real = mod.check_tier1_fence

                    def fence(*args, real=real, change=change, **kw) -> None:
                        change()  # the last moment before the writer-lock check
                        real(*args, **kw)

                    with mock.patch.object(mod, "check_tier1_fence", side_effect=fence) as fenced, \
                            mock.patch.object(engine_mod, "revoke_tier1", wraps=engine_mod.revoke_tier1) as revoke:
                        self.refuse("changed concurrently", *self.update(via))
                    fenced.assert_called_once()
                    revoke.assert_not_called()
                    self.assertEqual(self.manifest(), before)
                    self.assert_untouched_bank(generation)
        for via in (MAIN, CLI):  # control: the same bank, left alone, takes the revocation
            with self.subTest(control=via):
                self.put({"b.md": "b\n"})
                self.build()
                self.attach_generation_one()
                (self.corpus / "b.md").unlink()
                self.run_cmd(*self.update(via))
                self.assertEqual(self.active(), {"a.md"})
                self.assertTrue(KvBankStore.open_existing(self.kv).revoked())

    def test_automatic_rotation_accepts_only_the_generation_its_own_revocation_published(self) -> None:
        real_revoke, real_maintain = engine_mod.revoke_tier1, Atlas.maintain

        def revoke(store, pointers, *, reason):
            out = real_revoke(store, pointers, reason=reason)
            store.publish(store.head())  # as when the retired units had bank entries to remove
            return out

        for swapped in (False, True):
            with self.subTest(swapped=swapped):
                self.put({"b.md": "b\n"})
                self.build()
                self.attach_generation_one()
                (self.corpus / "b.md").unlink()
                rotations: list[bytes] = []

                def maintain(atlas, *args, **kw):
                    if kw.get("rotate_epoch"):
                        rotations.append(self.manifest())
                        if swapped:
                            self.replace_bank()
                        return real_maintain(atlas, *args, **kw)
                    return dataclasses.replace(real_maintain(atlas, *args, **kw), recommend_rotate=True)

                with mock.patch.object(engine_mod, "revoke_tier1", side_effect=revoke), \
                        mock.patch.object(Atlas, "maintain", maintain):
                    if swapped:
                        self.refuse("changed concurrently", *self.update(MAIN))
                    else:
                        self.run_cmd(*self.update(MAIN))
                self.assertEqual(len(rotations), 1)
                self.assertEqual(self.manifest() == rotations[0], swapped)
                self.assertEqual(self.active(), {"a.md"})
                if swapped:
                    self.assert_untouched_bank(0)
                else:
                    self.assertEqual(KvBankStore.open_existing(self.kv).head().generation, 2)

    def test_rebuild_refuses_a_default_bank_appearing_after_the_fence(self) -> None:
        (self.corpus / "b.md").unlink()
        for custom_exists in (True, False):
            with self.subTest(custom_exists=custom_exists):
                shutil.rmtree(self.kv, ignore_errors=True)
                shutil.rmtree(self.custom, ignore_errors=True)
                if custom_exists:
                    KvBankStore(self.custom, fingerprint=FP)
                extra = () if custom_exists else ("--no-containers", "--kv-model", self.root / "m")
                self.refuse_rebuild_after_fence(lambda: KvBankStore(self.kv, fingerprint=FP),
                                                "--kv-dir", self.custom, *extra)
                self.assertEqual(self.custom.exists(), custom_exists)

    def test_rebuild_refuses_a_replaced_bank_with_the_same_model_fingerprint(self) -> None:
        (self.corpus / "b.md").unlink()
        for change, generation in ((self.replace_bank, 0), (self.advance_bank, 2)):
            with self.subTest(generation=generation):
                self.attach_generation_one()
                self.refuse_rebuild_after_fence(change)
                self.assert_untouched_bank(generation)
        # Control: the same advanced bank, left alone, takes the revocation and the rebuild publishes.
        self.run_cmd(main_mod.main, "build", self.corpus, "--out", self.idx)
        self.assertEqual(self.active(), {"a.md"})
        self.assertTrue(KvBankStore.open_existing(self.kv).revoked())

    def test_bank_lost_or_appearing_during_the_run_aborts(self) -> None:
        def lose() -> None:
            (self.kv / "HEAD").unlink()

        def vanish() -> None:
            shutil.rmtree(self.kv)

        def appear() -> None:
            self.kv.mkdir()  # not even a HEAD: still not "no bank"

        for via, mod in ((MAIN, main_mod), (CLI, cli_mod), ("build", main_mod)):
            for attached, change in ((True, lose), (True, vanish), (False, appear)):
                with self.subTest(via=via, change=change.__name__):
                    shutil.rmtree(self.kv, ignore_errors=True)
                    if attached:
                        self.attach("default")
                    self.put({"new.md": f"{via} {change.__name__}\n"})
                    before = self.manifest()
                    # `build` with an extra flag scans through the same module-level name.
                    cmd = self.update(via) if via != "build" else (
                        main_mod.main, "build", self.corpus, "--out", self.idx, "--exclude", "zzz")
                    real = mod.scan_directory_sources

                    def scan(root, real=real, change=change, **kw):
                        out = real(root, **kw)
                        change()
                        return out

                    with mock.patch.object(mod, "scan_directory_sources", side_effect=scan):
                        self.refuse("unavailable|changed concurrently", *cmd)
                    self.assertEqual(self.manifest(), before)
                    self.assertFalse((self.kv / "HEAD").exists())  # never recreated

    def test_vanished_bank_is_not_forgotten_by_a_retry(self) -> None:
        self.attach("default")
        (self.corpus / "b.md").unlink()
        real, calls = main_mod.scan_directory_sources, []

        def scan(root, **kw):
            out = real(root, **kw)
            calls.append(root)
            shutil.rmtree(self.kv, ignore_errors=True)
            Atlas.load(self.idx, HashingEncoder(dim=64)).maintain(
                add_or_edit_sources=[("peer.md", b"peer\n")], persist_dir=self.idx)
            return out

        with mock.patch.object(main_mod, "scan_directory_sources", side_effect=scan):
            self.refuse("disappeared during", *self.update(MAIN))
        self.assertEqual(len(calls), 1)
        self.assertIn("b.md", self.active())

    def test_default_and_selected_bank_dirs_are_both_pruned(self) -> None:
        idx, default, custom = self.corpus / "idx", self.corpus / "idx.kv", self.corpus / "bank"
        self.idx = idx
        self.build()
        for bank in (default, custom):
            KvBankStore(bank, fingerprint=FP)
            (bank / "notes.md").write_bytes(b"bank text\n")
        main_mod._link_kv_dir(idx, custom)
        for cmd in (self.update(MAIN), self.update(CLI), (main_mod.main, "build", self.corpus, "--out", idx)):
            self.run_cmd(*cmd)
            self.assertEqual(self.active(), {"a.md", "b.md"})


class UniquePathTests(unittest.TestCase):
    def test_paths_differing_only_in_case_are_both_kept(self) -> None:
        a, b, c = Path("base/Bank"), Path("base/bank"), Path("base/idx")
        got = main_mod._unique_paths((a, b, c, Path("base/Bank"), c))
        self.assertEqual([str(p) for p in got], [str(a), str(b), str(c)])
        self.assertIs(cli_mod._unique_paths, main_mod._unique_paths)
        if os.name == "nt":  # one directory in its extended-length spelling is one entry
            self.assertEqual(len(main_mod._unique_paths((Path("C:\\x\\Bank"), Path("\\\\?\\C:\\x\\Bank")))), 1)


if __name__ == "__main__":
    unittest.main()
