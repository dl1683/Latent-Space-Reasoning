"""CPU-only shell integration tests with a real hashing snapshot."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from email.message import Message
from io import BytesIO, StringIO
import json
import os
import re
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from urllib.response import addinfourl
from uuid import uuid4

from atlas import shell
from atlas.core_read_session import bounded_receipts

LOCAL = {"details": {"family": "qwen3"}, "modelfile": "FROM local"}


def response_ok(data):
    response = addinfourl(BytesIO(data), Message(), "http://localhost", 200)
    response.msg = "OK"
    return response


class ShellTest(unittest.TestCase):
    def setUp(self):
        # Fail immediately on a denied scratch directory (mkdtemp retries on Windows).
        base = Path("data_local/_tmp").resolve() / ("shell-test-" + uuid4().hex)
        base.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, base)
        self.root, self.index = base / "sources", base / "index"
        self.root.mkdir()
        for name in ("apple", "pear", "plum"):
            (self.root / name).write_bytes(f"orchard harvest of {name}".encode())
        self.out = self.enterContext(redirect_stdout(StringIO()))
        self.err = self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(patch.dict(os.environ, ATLAS_INDEX=str(self.index), ATLAS_CORPUS=str(self.root)))
        shell.cli.main(["maintain", str(self.root), "--index", str(self.index), "--encoder", "hashing"])
        self.out.seek(0)
        self.out.truncate()
        self.http = self.enterContext(patch.object(shell.request.HTTPHandler, "http_open",
                                                   side_effect=AssertionError("unexpected HTTP")))

    def session(self):
        with patch.object(shell.Session, "orient", autospec=True) as run:
            self.assertEqual(shell.main(["test"]), 0, self.err.getvalue())
            return run.call_args.args[0]

    def test_one_shot_isolation(self):
        with patch.object(shell.Session, "execute") as execute, patch.object(shell.Session, "orient") as run:
            for args, text, chat in ((["--chat", "/maintain"], "/maintain", True),
                                     (["--chat", "/c q"], "/c q", True),
                                     (["/maintain"], "/maintain", False), (["/quit"], "/quit", False),
                                     (["/c   "], "/c   ", False), (["/chat   q "], "q", True)):
                self.assertEqual(shell.main(args), 0)
                run.assert_called_with(text, chat=chat)
            execute.assert_not_called()
        for args in ([""], ["--chat", "   "]):
            self.assertNotEqual(shell.main(args), 0)

    def test_repl_controls(self):
        with patch("builtins.input", side_effect=[KeyboardInterrupt, "/quit"]) as prompt:
            self.assertEqual(shell.main([]), 0)
            self.assertEqual(prompt.call_count, 2)
            self.assertEqual(self.out.getvalue(), "\n")
        s = self.session()
        for cmd in ("/k 1", "/model local", "orchard", "/open 1"):
            s.execute(cmd)
        self.assertEqual((len(s.last_pointers), s.args.model), (1, "local"))
        self.assertTrue(s.session_receipts)
        s.execute("/clear")
        self.assertFalse(s.question or s.last_pointers or s.session_receipts)

    def test_one_shot_env_and_fusion(self):
        orient = shell.Atlas.orient
        with patch.object(shell.chunk, "_read_scanned_file") as read, patch.object(
                shell.Atlas, "orient", autospec=True, side_effect=orient) as spy:
            for mode in ("bounded_rrf", "tail_lift", "rrf"):
                flags = [] if mode == "bounded_rrf" else ["--fusion-mode", mode, "--k", "9", "--max-per-source", "0"]
                self.assertEqual(shell.main(flags + ["orchard", "harvest"]), 0, self.err.getvalue())
                k, cap = (8, 2) if not flags else (9, None)  # default soft cap 2; 0 = uncapped
                extra = {} if mode == "rrf" else dict(evidence_set=True, hybrid_bm25=True, folder_diversity=True)
                self.assertEqual(spy.call_args.kwargs, dict(k=k, n_seeds=k, fusion_mode=mode, max_per_source=cap,
                                                          opened=None, follow_id=None, **extra))
            read.assert_not_called()
        self.assertIn("[1]", self.out.getvalue())
        self.assertNotIn("orchard harvest of", self.out.getvalue())
        self.http.assert_not_called()

    def test_source_cap_can_be_disabled_for_comparison(self):
        orient = shell.Atlas.orient
        with patch.object(shell.Atlas, "orient", autospec=True, side_effect=orient) as spy:
            self.assertEqual(shell.main(["--max-per-source", "0", "orchard"]), 0, self.err.getvalue())
        self.assertIsNone(spy.call_args.kwargs["max_per_source"])

    def test_repl_receipts(self):
        orient = shell.Atlas.orient
        commands = ["orchard", "/open 2", "/open 3", "/follow 1 more fruit", "harvest", "/quit"]
        with patch("builtins.input", side_effect=commands) as prompt, patch.object(
                shell.Atlas, "orient", autospec=True, side_effect=orient) as spy:
            self.assertEqual(shell.main([]), 0)
            prompt.assert_called_with("atlas> ")
        self.assertEqual(self.err.getvalue(), "")
        first, follow, ordinary = spy.call_args_list
        receipts = follow.kwargs["opened"]
        self.assertEqual(len(receipts), 3)
        self.assertEqual(follow.kwargs["follow_id"], 2)
        self.assertEqual(follow.args[1], "more fruit")
        self.assertEqual(ordinary.kwargs["opened"], receipts)
        self.assertIsNone(ordinary.kwargs["follow_id"])
        self.assertIsNone(first.kwargs["opened"])
        self.assertIn("orchard harvest of " + receipts[0]["source_id"], self.out.getvalue())

    def test_shell_reuses_one_read_budget_and_cached_bytes(self):
        s = self.session()
        s.args.read_calls = 1
        s.execute("orchard")
        first = s.last_pointers[0]
        text, = s.read([first])
        self.assertIsInstance(text, str)
        self.assertEqual(s._reader.calls, 1)
        self.assertEqual(s.read([first]), [text])
        self.assertEqual(s._reader.calls, 1)

        s.execute("/follow 1 orchard harvest")
        self.assertEqual(s._reader.calls, 1)
        unread = next(pointer for pointer in s.last_pointers if pointer.unit_id != first.unit_id)
        self.assertEqual(s.read([unread]), [None])
        self.assertEqual(s._reader.calls, 1)
        self.assertEqual(len(s.session_receipts), 1)

    def test_chat_reranks_verified_cache_without_resetting_budget(self):
        s = self.session()
        s.args.k = 1
        s.args.read_calls = 1
        with patch.object(s, "chat") as chat:
            s.execute("/chat orchard")
            first = s.last_pointers[0]
            first_prompt = chat.call_args
            s.execute("/chat orchard")
            self.assertEqual(chat.call_args, first_prompt)
            self.assertEqual(s.last_pointers[0], first)
            self.assertEqual(chat.call_count, 2)
            self.assertEqual(s._reader.calls, 1)
            self.assertEqual(s._reader.remaining_calls, 0)
            self.assertEqual(len(s.session_receipts), 1)
            self.assertIn("orchard harvest of", chat.call_args.args[1])
            s.execute("/follow 1 orchard")
            self.assertTrue(all(p.unit_id != first.unit_id for p in s.last_pointers))
            self.assertEqual(s._reader.calls, 1)
        with self.assertRaisesRegex(ValueError, "cannot follow"):
            s._reader.orient("orchard", follow_id=0, include_opened=True)

    def _session_for(self, files):
        """A shell Session over a fresh corpus of `files` (name -> bytes)."""
        base = self.root.parent / ("corpus-" + uuid4().hex)
        base.mkdir()
        for name, data in files.items():
            (base / name).write_bytes(data)
        index = base.parent / (base.name + "-index")
        shell.cli.main(["maintain", str(base), "--index", str(index), "--encoder", "hashing"])
        with patch.object(shell.Session, "orient", autospec=True) as run:
            self.assertEqual(shell.main(["-d", str(base), "--index", str(index), "test"]), 0, self.err.getvalue())
        self.out.seek(0)
        self.out.truncate()
        return run.call_args.args[0]

    def test_bounded_receipt_view(self):
        rows = list(range(20))
        self.assertEqual(bounded_receipts(rows[:3], 2), ([0, 1, 2], 2))
        self.assertEqual(bounded_receipts(rows), (rows[4:], None))
        self.assertEqual(bounded_receipts(rows, 19), (rows[4:], 15))
        self.assertEqual(bounded_receipts(rows, 4), (rows[4:], 0))
        self.assertEqual(bounded_receipts(rows, 1), ([1, *rows[5:]], 0))
        for bad in (-1, 20, True):
            with self.assertRaises(ValueError):
                bounded_receipts(rows, bad)

    def test_follow_beyond_sixteen_receipts_keeps_identity(self):
        s = self._session_for({f"fruit{i:02d}": f"orchard harvest of fruit{i:02d}".encode() for i in range(20)})
        s.args.k, s.args.read_calls, s.args.read_bytes, s.args.max_per_source = 20, 40, 1 << 20, 0
        s.execute("orchard harvest")
        pointers = list(s.last_pointers)
        self.assertGreaterEqual(len(pointers), 18)
        oldest = pointers[0]
        s.read([oldest])  # receipt 0: the one that later falls outside the newest-16 window
        s.read(pointers[1:18])
        self.assertEqual(len(s.session_receipts), 18)
        orient = shell.Atlas.orient
        with patch.object(shell.Atlas, "orient", autospec=True, side_effect=orient) as spy:
            s.execute("/follow 1 orchard")
        opened, follow_id = spy.call_args.kwargs["opened"], spy.call_args.kwargs["follow_id"]
        self.assertEqual(len(opened), 16)
        self.assertEqual(follow_id, 0)
        fields = ("source_id", "byte_start", "byte_end", "sha256", "epoch_id", "data_version")
        self.assertEqual(tuple(opened[follow_id][f] for f in fields), tuple(getattr(oldest, f) for f in fields))
        self.assertEqual(opened[1:], s.session_receipts[3:])  # the newest 15 after the followed one
        self.assertEqual(len(s.session_receipts), 18)  # full cumulative receipts stay in the session
        self.assertEqual(s._reader.calls, 18)

    def test_structural_projection_is_sanitized(self):
        s = self.session()
        s.args.max_per_source = 1
        orient = shell.Atlas.orient
        with patch.object(shell.Atlas, "orient", autospec=True, side_effect=orient) as spy:
            s.execute("orchard harvest")
        self.assertEqual(spy.call_args.kwargs["max_per_source"], 1)
        out = self.out.getvalue()
        self.assertIn("active_sources=3", out)
        self.assertRegex(out, r"\[1\] \S+ bytes=\[\d+:\d+\] sha256=\w+ epoch=\d+ version=\d+ L1-1")
        self.assertRegex(out, r"terms=(orchard|harvest)")
        self.assertNotIn("orchard harvest of", out)  # zero plaintext
        result = s.last_result
        p = result.pointers[0]
        secret = "sk-live-1234567890abcdefghijklmnop"
        fake = replace(result, pointers=(replace(p, line_start=0, line_end=0),),
                       pointer_hot_bands=(), pointer_matched_terms=(("orchard", secret, "orchard"),))
        safe = shell._safe_query_terms(f"orchard {secret}", s.atlas.head().payload.tokenizer_version)
        self.assertIn("orchard", safe)
        self.assertFalse(any("1234567890" in t for t in safe))
        self.assertEqual(shell._pointer_facts(fake, 0, safe), ["terms=orchard"])  # no L0-0, no bands
        banded = replace(fake, pointers=(replace(p, line_start=2, line_end=4),), pointer_hot_bands=(((3, 3),),))
        self.assertEqual(shell._pointer_facts(banded, 0, set()), ["L2-4", "hot=L3-3"])

    def test_follow_selectors_resolve_against_full_history(self):
        files = {f"fruit{i:02d}": f"orchard harvest of fruit{i:02d}".encode() for i in range(20)}
        s = self._session_for(files)
        s.args.k, s.args.read_calls, s.args.read_bytes, s.args.max_per_source = 20, 40, 1 << 20, 0
        s.execute("orchard harvest")
        pointers = list(s.last_pointers)
        self.assertGreaterEqual(len(pointers), 18)
        s.read(pointers[:18])  # 18 receipts: the oldest falls outside the newest-16 window
        oldest = pointers[0]
        fields = ("source_id", "byte_start", "byte_end", "sha256", "epoch_id", "data_version")
        orient = shell.Atlas.orient
        for selector in (oldest.source_id, oldest.sha256, tuple(getattr(oldest, f) for f in fields)):
            with self.subTest(selector=selector), patch.object(
                    shell.Atlas, "orient", autospec=True, side_effect=orient) as spy:
                s._reader.orient("orchard", k=4, follow_id=selector)
                opened, follow_id = spy.call_args.kwargs["opened"], spy.call_args.kwargs["follow_id"]
                self.assertEqual(len(opened), 16)
                self.assertIs(type(follow_id), int)  # only the slice-relative index is forwarded
                self.assertEqual(tuple(opened[follow_id][f] for f in fields),
                                 tuple(getattr(oldest, f) for f in fields))
        with patch.object(shell.Atlas, "orient", autospec=True) as spy:
            with self.assertRaisesRegex(ValueError, "does not match"):
                s._reader.orient("orchard", follow_id="fruit-missing")
            spy.assert_not_called()

    def test_follow_selector_ambiguity_judged_on_full_history(self):
        # One source split into two chunks: its source_id names two receipts, the older one outside
        # the newest-16 window. Resolving inside the window alone would silently pick the newer one.
        files = {f"fruit{i:02d}": f"orchard harvest of fruit{i:02d}".encode() for i in range(18)}
        files["twin"] = "".join(f"orchard twin line {i} harvest\n" for i in range(40)).encode()
        s = self._session_for(files)
        s.args.k, s.args.read_calls, s.args.read_bytes, s.args.max_per_source = 20, 40, 1 << 20, 0
        s.execute("orchard harvest twin")
        pointers = list(s.last_pointers)
        twins = [p for p in pointers if p.source_id == "twin"]
        others = [p for p in pointers if p.source_id != "twin"]
        self.assertEqual(len(twins), 2)
        self.assertGreaterEqual(len(others), 16)
        s.read([twins[0], *others[:16], twins[1]])
        self.assertEqual(len(s.session_receipts), 18)
        with patch.object(shell.Atlas, "orient", autospec=True) as spy:
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                s._reader.orient("orchard", follow_id="twin")
            spy.assert_not_called()
        orient = shell.Atlas.orient
        with patch.object(shell.Atlas, "orient", autospec=True, side_effect=orient) as spy:
            s._reader.orient("orchard", k=4, follow_id=twins[0].sha256)  # unique: the older chunk
        opened, follow_id = spy.call_args.kwargs["opened"], spy.call_args.kwargs["follow_id"]
        self.assertEqual((opened[follow_id]["byte_start"], opened[follow_id]["byte_end"]),
                         (twins[0].byte_start, twins[0].byte_end))

    def test_chat_excerpts_prebudgeted_before_read(self):
        s = self._session_for({"apple": b"orchard harvest of apple", "pear": b"orchard harvest of pear",
                               "zbig": b"orchard harvest " * 40})
        s.args.max_per_source = 0
        cap = 100
        with patch.object(shell.Session, "chat") as chat, patch.object(shell, "_CHAT_EXCERPT_CAP", cap):
            s.execute("/chat orchard harvest")
        sizes = [p.byte_end - p.byte_start for p in s.last_pointers]
        used, expected = 0, []
        for i, size in enumerate(sizes, 1):
            if used + 3 * size <= cap:  # worst-case U+FFFD expansion must fit BEFORE opening
                expected.append(i)
                used += size  # ASCII: the actual decoded size is charged, reclaiming the margin
        self.assertEqual(len(expected), 2)  # the second small span fits only via the reclaimed margin
        self.assertLess(len(expected), len(sizes))
        self.assertEqual(s._reader.calls, len(expected))  # spans over the cap were never read
        self.assertEqual(len(s.last_read_receipts), len(expected))
        evidence = chat.call_args.args[1]
        for i, p in enumerate(s.last_pointers, 1):
            label = f"[{i}] {p.source_id} bytes=[{p.byte_start}:{p.byte_end}]"
            self.assertEqual(label in evidence, i in expected)
        self.assertNotIn("orchard harvest orchard harvest", evidence)

    def test_chat_budget_charges_replacement_expansion(self):
        raw = b"orchard " + b"\xff" * 16
        decoded = len(raw.decode("utf-8", errors="replace").encode("utf-8"))
        self.assertLess(decoded, 3 * len(raw))
        s = self._session_for({"odd": raw})
        with patch.object(shell.Session, "chat") as chat, patch.object(shell, "_CHAT_EXCERPT_CAP", 3 * len(raw) - 1):
            with self.assertRaisesRegex(ValueError, "no verified span fits"):
                s.execute("/chat orchard")
        self.assertTrue(s._reader is None or s._reader.calls == 0)  # never opened, never charged
        chat.assert_not_called()
        with patch.object(shell.Session, "chat") as chat, patch.object(shell, "_CHAT_EXCERPT_CAP", 3 * len(raw)):
            s.execute("/chat orchard")
        self.assertEqual(s._reader.calls, 1)
        self.assertIn("[1] odd", chat.call_args.args[1])
        # A cached span is charged its exact decoded size (no 3x bound), and is not re-read.
        result = s.last_result
        with patch.object(shell.Session, "chat") as chat, patch.object(shell, "_CHAT_EXCERPT_CAP", decoded), \
                patch.object(shell.Atlas, "orient", return_value=result):
            s.execute("/chat orchard")
        self.assertEqual(s._reader.calls, 1)
        self.assertIn("[1] odd", chat.call_args.args[1])

    def test_chat(self):
        for args in (["--chat-backend", "ollama", "/chat orchard"],
                     ["--chat-backend", "ollama", "--chat", "orchard"],
                     ["--chat-backend", "ollama", "/c orchard"]):
            self.http.reset_mock()
            self.http.side_effect = [response_ok(json.dumps(LOCAL).encode()), response_ok(
                b'{"message":{"content":"ri"}}\n{"message":{"content":"pe"},"done":true}\n')]
            self.assertEqual(shell.main(args), 0, self.err.getvalue())
            show, chat = (c.args[0] for c in self.http.call_args_list)
            self.assertEqual(show.full_url, "http://127.0.0.1:11434/api/show")
            self.assertEqual(json.loads(show.data), {"model": "qwen3:8b"})
            self.assertEqual(chat.full_url, "http://127.0.0.1:11434/api/chat")
            body = json.loads(chat.data)
            self.assertEqual(body["options"], {"num_gpu": 0})
            self.assertIs(body["think"], False)
            self.assertIs(body["stream"], True)
            self.assertIn("orchard harvest of", body["messages"][-1]["content"])
            self.assertTrue(self.out.getvalue().endswith("ripe\n"))

    def test_pinned_root(self):
        for path in (self.root / "missing", self.root / "apple"):
            self.assertNotEqual(shell.main(["--corpus", str(path), "q"]), 0)
        s = self.session()
        s.execute("orchard")
        realpath = os.path.realpath
        def redirected(path, **kwargs):
            return str(self.index) if path == str(self.root) else realpath(path, **kwargs)
        with patch.object(os.path, "realpath", redirected), patch.object(shell.chunk, "_read_scanned_file") as read:
            with self.assertRaisesRegex(ValueError, "redirected"):
                s.execute("/open 1")
            read.assert_not_called()

    def test_custody(self):
        s = self.session()
        s.execute("orchard")
        p, second = s.last_pointers[:2]
        for bad in (replace(p, byte_start=-1), replace(p, byte_end=p.byte_end + 1),
                    replace(p, sha256="bad"), replace(p, source_id="../apple")):
            with self.assertRaises(ValueError):
                s.read([bad])
        with patch.object(shell.chunk, "_read_scanned_file", return_value=object()) as read:
            with self.assertRaises(ValueError):
                s.read([p])
            self.assertEqual(len(read.call_args.args), 4)
            self.assertFalse(read.call_args.kwargs)
        with (self.root / second.source_id).open("ab") as f:
            f.write(b"outside span")
        with self.assertRaisesRegex(ValueError, "stale file"):
            s.execute("/chat orchard")
        self.http.assert_not_called()
        self.assertNotIn("orchard harvest of", self.out.getvalue())

    def test_link_escape(self):
        s = self.session()
        s.execute("orchard")
        source = self.root / s.last_pointers[0].source_id
        outside = source.rename(self.root.parent / "outside")
        try:
            source.symlink_to(outside)
        except OSError:  # Windows may deny creating symlinks.
            with patch.object(Path, "lstat", return_value=unittest.mock.Mock(
                    st_mode=0, st_file_attributes=shell.stat.FILE_ATTRIBUTE_REPARSE_POINT)):
                with self.assertRaisesRegex(ValueError, "reparse"):
                    s.execute("/open 1")
        else:
            with self.assertRaisesRegex(ValueError, "link"):
                s.execute("/open 1")
        self.assertFalse(s.session_receipts)

    def test_loopback(self):
        for host in ("127.0.0.2:1", "[::1]:65535"):
            self.assertEqual(shell._loopback("http://" + host + "/"), "http://" + host)
        for host in ("[::1", "[:::1]", "::1", "[127.0.0.1]", "[::2]", "128.0.0.1",
                     "localhost:", "localhost:0", "localhost:65536", "localhost:x", "localhost?", "localhost#"):
            with self.subTest(host=host), self.assertRaises(ValueError):
                shell._loopback("http://" + host)
        headers = Message()
        headers["Location"] = "http://localhost/elsewhere"
        redirect = addinfourl(BytesIO(), headers, "http://localhost/api/chat", 302)
        redirect.msg = "redirect"
        self.http.side_effect = [response_ok(json.dumps(LOCAL).encode()), redirect]
        with patch.object(shell.request, "build_opener", wraps=shell.request.build_opener) as build:
            with self.assertRaisesRegex(ValueError, "redirect"):
                shell._chat("http://localhost:11434/", "a", "q", "text")
            self.assertEqual(build.call_args.args[0].proxies, {})
        self.assertEqual(self.http.call_args.args[0].full_url, "http://127.0.0.1:11434/api/chat")

    def test_bad_streams(self):
        for stream in (b'', b'bad', b'[]', b'{"message":null}', b'{"done":true}',
                       b'{"message":{"content":"ok"},"done":1}',
                       b'{"message":{"content":null},"done":true}',
                       b'{"message":{"content":42},"done":true}',
                       b'{"message":{"content":""},"done":true}'):
            self.http.side_effect = [response_ok(json.dumps(LOCAL).encode()), response_ok(stream)]
            with self.subTest(stream=stream), self.assertRaises(ValueError):
                shell._chat("http://localhost", "a", "q", "text")
        self.assertNotIn("None", self.out.getvalue())

    def test_locality(self):
        url = "http://[::1]:11434"
        for host, model in (("http://localhost@example.org", "a"), (url, "a:cloud")):
            with self.assertRaises(ValueError):
                shell._chat(host, model, "q", "text")
        self.http.assert_not_called()
        for field in LOCAL.keys() | {"remote_host", "remote_model"}:
            info = {**LOCAL, field: None if field in LOCAL else "x"}
            self.http.side_effect = [response_ok(json.dumps(info).encode())]
            with self.assertRaisesRegex(ValueError, "local"):
                shell._chat(url, "a", "q", "text")
        headers = Message()
        headers["Location"] = "http://localhost/elsewhere"
        response = addinfourl(BytesIO(), headers, url, 307)
        response.msg = "redirect"
        self.http.side_effect = [response]
        with self.assertRaisesRegex(ValueError, "redirect"):
            shell._chat(url, "a", "q", "text")

    def test_refresh(self):
        s = self.session()
        s.execute("orchard")
        s.execute("/open 1")
        s.args.onnx_model, s.args.fast_cpu = Path("local.onnx"), True
        with patch.object(shell.cli, "main", return_value=0) as maintain, patch.object(
                s.atlas, "refresh", side_effect=[ValueError("failed"), False, True, False]) as refresh:
            with self.assertRaisesRegex(ValueError, "failed"):
                s.execute("/maintain")
            maintain.assert_called_once_with(["maintain", str(self.root), "--index", str(self.index),
                                              "--encoder", "auto", "--onnx-model", "local.onnx", "--fast-cpu"])
            refresh.assert_called_once_with(self.index, allow_lineage_reset=True)
            for cmd in ("orchard", "/open 1", "/follow 1", "/chat orchard"):
                with self.assertRaisesRegex(ValueError, "invalidated"):
                    s.execute(cmd)
            s.execute("/maintain")
            self.assertTrue(s.session_receipts)
            with patch.object(shell, "verify_snapshot_encoder", side_effect=ValueError("mismatch")):
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    s.execute("/maintain")
            self.assertTrue(s.last_pointers)
            with self.assertRaisesRegex(ValueError, "invalidated"):
                s.execute("orchard")
            s.execute("/maintain")
            self.assertFalse(s.last_pointers or s.session_receipts)

    def test_maintain_recovery(self):
        s = self.session()
        s.execute("orchard")
        s.execute("/open 1")
        with patch.object(shell.cli, "main", side_effect=SystemExit("failed")):
            with self.assertRaises(SystemExit):
                s.execute("/maintain")
        with self.assertRaisesRegex(ValueError, "invalidated"):
            s.execute("orchard")
        (self.root / "apple").write_bytes(b"orchard cider")
        s.execute("/maintain")
        self.assertFalse(s.last_pointers or s.session_receipts)
        s.execute("cider")
        self.assertIn("orchard cider", s.read(s.last_pointers))

    def test_unchanged_pointer_prints_accepted_generation_after_maintain(self):
        s = self.session()
        (self.root / "apple").write_bytes(b"orchard cider")
        s.execute("/maintain")
        self.out.seek(0)
        self.out.truncate()
        s.execute("orchard harvest")
        result = s.last_result
        self.assertTrue(any(p.data_version != result.data_version for p in result.pointers))  # first-observed
        printed = re.findall(r" epoch=(\d+) version=(\d+)", self.out.getvalue())
        self.assertEqual(len(printed), len(result.pointers))
        self.assertEqual(set(printed), {(str(result.epoch_id), str(result.data_version))})

    def test_onnx_mismatch(self):
        with patch.object(shell.Atlas, "load") as load:
            self.assertNotEqual(shell.main(["--encoder", "hashing", "--onnx-model", "bad.onnx", "q"]), 0)
            load.assert_not_called()
        self.assertIn("BGE only", self.err.getvalue())

    def test_index_in_place_dot_atlas(self):
        proj = self.root.parent / "in_place_proj"
        proj.mkdir()
        (proj / "note.txt").write_bytes(b"in-place dot atlas orchard check")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ATLAS_INDEX", None)
            os.environ.pop("ATLAS_CORPUS", None)
            self.assertEqual(shell.main(["--encoder", "hashing", "index", str(proj)]), 0, self.err.getvalue())
            self.assertTrue((proj / ".atlas" / "manifest.json").is_file())
            self.out.seek(0)
            self.out.truncate()
            self.assertEqual(shell.main(["-d", str(proj), "orchard"]), 0, self.err.getvalue())
            self.assertIn("note.txt", self.out.getvalue())
            self.assertNotIn(".atlas/", self.out.getvalue())
