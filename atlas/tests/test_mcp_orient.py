"""atlas.mcp_orient over stdio, with the raw corpus deleted before the server starts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import queue
import subprocess
import sys
import tempfile
import threading
import unittest

from atlas import Atlas, HashingEncoder

REPO_ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "alpha/policy.txt": b"Refund policy: customers may request a refund within thirty days of purchase.\n",
    "alpha/notes.txt": b"Quarterly notes: the zephyrlink gateway was migrated to the new datacenter.\n",
    "beta/code.py": b"def quasarbridge_route():\n    return 'handshake with zephyrlink gateway'\n",
}


class McpOrientTests(unittest.TestCase):
    def test_stdio_session_with_raw_corpus_deleted(self) -> None:
        if True:
            tmp = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, tmp, True)  # runs after the server-kill cleanup (LIFO)
            corpus, idx = Path(tmp) / "corpus", Path(tmp) / "idx"
            for sid, data in FILES.items():
                (corpus / sid).parent.mkdir(parents=True, exist_ok=True)
                (corpus / sid).write_bytes(data)
            atlas = Atlas(encoder=HashingEncoder(dim=64))
            atlas.maintain(add_or_edit_sources=sorted(FILES.items()), withdraw_sources=[], rotate_epoch=True)
            atlas.save(idx)
            shutil.rmtree(corpus)  # the server must never need raw bytes
            self.assertFalse(corpus.exists())

            proc = subprocess.Popen(
                [sys.executable, "-B", "-P", "-m", "atlas.mcp_orient", "--index", str(idx), "--encoder", "hash"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                cwd=REPO_ROOT, env={**__import__("os").environ, "PYTHONPATH": str(REPO_ROOT)},
                text=True, encoding="utf-8", bufsize=1,
            )
            self.addCleanup(lambda: (proc.kill(), proc.wait(), proc.stdin.close(), proc.stdout.close(), proc.stderr.close()))
            nid = [0]
            replies: queue.Queue = queue.Queue()
            threading.Thread(target=lambda: [replies.put(ln) for ln in proc.stdout], daemon=True).start()

            def send(method: str, params: dict | None = None, *, notify: bool = False) -> dict | None:
                msg: dict = {"jsonrpc": "2.0", "method": method}
                if params is not None:
                    msg["params"] = params
                if not notify:
                    nid[0] += 1
                    msg["id"] = nid[0]
                return raw_send(json.dumps(msg) + "\n", msg.get("id"), expect_reply=not notify)

            def raw_send(line: str, expect_id: object, expect_reply: bool = True) -> dict | None:
                proc.stdin.write(line)
                proc.stdin.flush()
                if expect_id is None and not expect_reply:
                    return None
                reply = json.loads(replies.get(timeout=10))  # bounded: a hung child fails, never hangs
                if expect_id is not None:
                    self.assertEqual(reply["id"], expect_id)
                return reply

            init = send("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                       "clientInfo": {"name": "t", "version": "0"}})
            self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
            self.assertEqual(init["result"]["capabilities"], {"tools": {"listChanged": False}})
            send("notifications/initialized", notify=True)  # must produce no reply
            self.assertEqual(send("ping")["result"], {})

            tools = send("tools/list")["result"]["tools"]
            self.assertEqual([t["name"] for t in tools], ["atlas_orient"])
            self.assertEqual(tools[0]["inputSchema"]["required"], ["query"])

            self.assertEqual(send("tools/call", {"name": "atlas_open", "arguments": {"source_id": "a"}})["error"]["code"],
                             -32601)
            for bad in ({"query": ""}, {"query": "   "}, {"query": "x", "k": 999}, {"query": "x", "k": True}, {}):
                self.assertEqual(send("tools/call", {"name": "atlas_orient", "arguments": bad})["error"]["code"],
                                 -32602, bad)

            snap = atlas.snapshot
            by_src = {sid: data for sid, data in FILES.items()}
            for query in ("refund policy thirty days", "zephyrlink gateway datacenter migration"):
                res = send("tools/call", {"name": "atlas_orient", "arguments": {"query": query, "k": 4}})["result"]
                self.assertFalse(res["isError"])
                sc = res["structuredContent"]
                self.assertEqual(sc["epoch_id"], snap.epoch_id)
                self.assertEqual(sc["data_version"], snap.data_version)
                self.assertEqual(sc["n_active_units"], snap._n_active)
                self.assertEqual(sc["folder_counts"], {"alpha": 2, "beta": 1})
                self.assertTrue(sc["pointers"])
                self.assertEqual(res["content"][0]["type"], "text")
                for p in sc["pointers"]:
                    raw = by_src[p["source_id"]][p["byte_start"]:p["byte_end"]]  # captured pre-deletion bytes
                    self.assertEqual(hashlib.sha256(raw).hexdigest(), p["sha256"])
                    self.assertEqual((p["epoch_id"], p["data_version"]), (snap.epoch_id, snap.data_version))
                    self.assertGreaterEqual(p["line_start"], 1)
            for bad_line in ('{"jsonrpc":"2.0","id":1.5,"method":"ping"}', '{"jsonrpc":"2.0","id":NaN,"method":"ping"}',
                             '{"jsonrpc":"1.0","id":7,"method":"ping"}', '{"jsonrpc":"2.0","id":true,"method":"ping"}'):
                r = raw_send(bad_line + "\n", None)
                self.assertEqual((r["error"]["code"], r["id"]), (-32600, None), bad_line)
            # lone surrogate in a query must not crash the server's UTF-8 output
            r = send("tools/call", {"name": "atlas_orient", "arguments": {"query": "refund \ud800 policy", "k": 2}})
            self.assertIn("result", r)
            self.assertEqual(send("ping")["result"], {})  # still alive after every error path
            self.assertIsNone(proc.poll())


if __name__ == "__main__":
    unittest.main()
