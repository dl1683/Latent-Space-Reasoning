"""CPU-only shell integration tests with a real hashing snapshot."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from email.message import Message
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from urllib.response import addinfourl
from uuid import uuid4

from atlas import shell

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
                flags = [] if mode == "bounded_rrf" else ["--fusion-mode", mode, "--k", "9"]
                self.assertEqual(shell.main(flags + ["orchard", "harvest"]), 0, self.err.getvalue())
                k = 8 if not flags else 9
                extra = {} if mode == "rrf" else dict(evidence_set=True, hybrid_bm25=True, folder_diversity=True)
                self.assertEqual(spy.call_args.kwargs, dict(k=k, n_seeds=k, fusion_mode=mode,
                                                          max_per_source=2, opened=None,
                                                          follow_id=None, **extra))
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
