"""atlas.mcp_orient over stdio, with the raw corpus deleted before the server starts."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import shutil
import queue
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from atlas import Atlas, HashingEncoder, __main__ as atlas_main
from atlas import mcp_orient
from atlas.mcp_orient import AtlasBackend, OrientServer

REPO_ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "alpha/policy.txt": b"Refund policy: customers may request a refund within thirty days of purchase.\n",
    "alpha/notes.txt": b"Quarterly notes: the zephyrlink gateway was migrated to the new datacenter.\n",
    "beta/code.py": b"def quasarbridge_route():\n    return 'handshake with zephyrlink gateway'\n",
}


class _MockNativeReader:
    def __init__(self) -> None:
        self.calls = 0

    def read(self, query: str) -> None:
        self.calls += 1


class _MockTier1Backend:
    kind = "tier1"
    name = "mock_prerope"

    def __init__(self, atlas: Atlas, reader: _MockNativeReader) -> None:
        self.atlas, self.reader = atlas, reader
        self.calls = 0
        self.used_items = ["block-7"]
        self.raw_source_reads = 0
        self.fallback = False
        self.force_partial = False

    def orient(self, query: str, *, k: int, hop2_quota: int, max_per_source: int):
        self.calls += 1
        used = list(self.used_items)
        reader_invocations = 0
        if used:
            self.reader.read(query)
            reader_invocations = 1
        result = self.atlas.orient(query, k=k, max_per_source=max_per_source)
        if self.force_partial:
            result = replace(result, partial=True)
        return result, {
            "actual_backend": "mock_prerope",
            "source_manifest_id": "manifest-sha256:fixture",
            "pin_identity": f"epoch:{result.epoch_id}:data:{result.data_version}",
            "admitted_items": ["block-7"],
            "used_items": used,
            "reader_invocations": reader_invocations,
            "status": "ok",
            "fallback": self.fallback,
            "raw_source_reads": self.raw_source_reads,
            "latent_steps": 1 if used else 0,
            "memory_budget": {"blocks": 1},
        }


def mock_tier1_backend_factory(*, atlas: Atlas, index: Path, encoder: HashingEncoder):
    """Importable fixture for exercising the real MCP startup factory path in a subprocess."""
    del index, encoder
    return _MockTier1Backend(atlas, _MockNativeReader())


class McpOrientTests(unittest.TestCase):
    def _atlas(self) -> Atlas:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(FILES.items()), withdraw_sources=[], rotate_epoch=True)
        return atlas

    def test_tier1_backend_is_called_and_receipt_stays_out_of_tool_response(self) -> None:
        atlas = self._atlas()
        reader = _MockNativeReader()
        backend = _MockTier1Backend(atlas, reader)
        with tempfile.TemporaryDirectory() as tmp:
            receipt_path = Path(tmp) / "receipts.jsonl"
            server = OrientServer(atlas, backend=backend, receipt_path=receipt_path, run_id="question-17")

            first = server.call_orient({"query": "refund within thirty days", "k": 2})
            self.assertEqual((backend.calls, reader.calls), (1, 1))
            self.assertEqual(first["structuredContent"]["tier1_memory_status"], "ok")
            self.assertFalse(first["structuredContent"]["partial"])
            self.assertNotIn("source_manifest_id", first["structuredContent"])

            # A requested native call with no admitted/used item is an explicit no-memory result.
            backend.used_items = []
            second = server.call_orient({"query": "where is the migration note", "k": 2})
            self.assertEqual((backend.calls, reader.calls), (2, 1))
            self.assertEqual(second["structuredContent"]["tier1_memory_status"], "no_memory")
            self.assertTrue(second["structuredContent"]["partial"])

            # Raw-source access invalidates the Tier-1 success claim even when the adapter used memory.
            backend.used_items = ["block-7"]
            backend.raw_source_reads = 1
            third = server.call_orient({"query": "verify the source revision", "k": 2})
            self.assertEqual(third["structuredContent"]["tier1_memory_status"], "raw_source_read_violation")
            self.assertTrue(third["structuredContent"]["partial"])

            records = [json.loads(line) for line in receipt_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["call_index"] for r in records], [1, 2, 3])
            self.assertEqual([r["run_id"] for r in records], ["question-17"] * 3)
            self.assertEqual(records[0]["native_memory_success"], True)
            self.assertEqual(records[1]["native_memory_success"], False)
            self.assertEqual(records[1]["memory_status"], "no_memory")
            self.assertEqual(records[2]["native_memory_success"], False)
            self.assertEqual(records[2]["memory_status"], "raw_source_read_violation")
            self.assertEqual(records[2]["run_totals"]["calls"], 3)
            self.assertEqual(records[1]["run_totals"]["unique_used_items"], 1)
            self.assertEqual(records[1]["run_totals"]["no_memory_calls"], 1)
            self.assertEqual(records[2]["run_totals"]["raw_source_reads"], 1)
            self.assertNotIn("refund within thirty days", receipt_path.read_text(encoding="utf-8"))

            # A backend result marked partial cannot retain an `ok` memory status or success receipt.
            backend.raw_source_reads = 0
            backend.force_partial = True
            fourth = server.call_orient({"query": "summarize the policy", "k": 2})
            self.assertEqual(fourth["structuredContent"]["tier1_memory_status"], "partial_memory")
            self.assertTrue(fourth["structuredContent"]["partial"])
            record = json.loads(receipt_path.read_text(encoding="utf-8").splitlines()[-1])
            self.assertFalse(record["native_memory_success"])
            self.assertEqual(record["memory_status"], "partial_memory")

    def test_tier1_mode_requires_a_persistent_receipt(self) -> None:
        atlas = self._atlas()
        backend = _MockTier1Backend(atlas, _MockNativeReader())
        with self.assertRaisesRegex(ValueError, "receipt path and run_id"):
            OrientServer(atlas, backend=backend)

    def test_tier1_run_aggregate_resumes_after_server_restart(self) -> None:
        atlas = self._atlas()
        with tempfile.TemporaryDirectory() as tmp:
            receipt_path = Path(tmp) / "receipts.jsonl"
            first = OrientServer(
                atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),
                receipt_path=receipt_path, run_id="question-restart-1",
            )
            first.call_orient({"query": "refund policy", "k": 2})

            restarted = OrientServer(
                atlas, backend=_MockTier1Backend(atlas, _MockNativeReader()),
                receipt_path=receipt_path, run_id="question-restart-1",
            )
            restarted.call_orient({"query": "refund deadline", "k": 2})

            records = [json.loads(line) for line in receipt_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([record["call_index"] for record in records], [1, 2])
            self.assertEqual(records[-1]["run_totals"]["calls"], 2)
            self.assertEqual(records[-1]["run_totals"]["reader_invocations"], 2)
            self.assertEqual(records[-1]["run_totals"]["unique_used_items"], 1)

    def test_tier1_factory_starts_stdio_server_and_writes_out_of_prompt_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            idx, receipt_path = root / "idx", root / "receipts.jsonl"
            atlas = self._atlas()
            atlas.save(idx)
            proc = subprocess.Popen(
                [sys.executable, "-B", "-P", "-m", "atlas.mcp_orient", "--index", str(idx),
                 "--encoder", "hash", "--backend-factory", "atlas.tests.test_mcp_orient:mock_tier1_backend_factory",
                 "--receipt-log", str(receipt_path), "--run-id", "question-subprocess-1"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                cwd=REPO_ROOT, env={**__import__("os").environ, "PYTHONPATH": str(REPO_ROOT)},
                text=True, encoding="utf-8", bufsize=1,
            )
            self.addCleanup(lambda: (proc.kill(), proc.wait(), proc.stdin.close(), proc.stdout.close(), proc.stderr.close()))
            replies: queue.Queue = queue.Queue()
            threading.Thread(target=lambda: [replies.put(line) for line in proc.stdout], daemon=True).start()
            request = {
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "atlas_orient", "arguments": {"query": "refund within thirty days", "k": 2}},
            }
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
            response = json.loads(replies.get(timeout=10))
            self.assertEqual(response["id"], 1)
            result = response["result"]
            self.assertFalse(result["isError"])
            self.assertEqual(result["structuredContent"]["tier1_memory_status"], "ok")
            self.assertNotIn("source_manifest_id", result["structuredContent"])
            record = json.loads(receipt_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(record["run_id"], "question-subprocess-1")
            self.assertEqual(record["actual_backend"], "mock_prerope")
            self.assertTrue(record["native_memory_success"])
            self.assertEqual(record["raw_source_reads"], 0)

    def test_orient_ms_prefers_valid_route_ms_else_measured_elapsed(self) -> None:
        atlas = self._atlas()

        class FunnelBackend(AtlasBackend):
            route_ms: object = None
            has_route_ms = True

            def orient(self, query, **kwargs):
                res, receipt = super().orient(query, **kwargs)
                outer = self

                class Proxy:  # OrientationResult is frozen: delegate everything but to_dict
                    def __getattr__(self, name):
                        return getattr(res, name)

                    def to_dict(self):
                        d = res.to_dict()
                        d["funnel"] = dict(d.get("funnel") or {})
                        d["funnel"].pop("route_ms", None)
                        if outer.has_route_ms:
                            d["funnel"]["route_ms"] = outer.route_ms
                        return d

                return Proxy(), receipt

        backend = FunnelBackend(atlas)
        server = OrientServer(atlas, backend=backend)
        ticks = iter([100.0, 100.0125])  # measured elapsed = 12.5 ms
        with mock.patch("atlas.mcp_orient.time", SimpleNamespace(perf_counter=lambda: next(ticks))):
            backend.has_route_ms = False
            out = server.call_orient({"query": "refund policy", "k": 2})["structuredContent"]["orient_ms"]
        self.assertIsInstance(out, float)
        self.assertAlmostEqual(out, 12.5, places=6)
        for route, expected in ((0.0, 0.0), (7, 7.0), (3.5, 3.5)):
            backend.has_route_ms, backend.route_ms = True, route
            out = server.call_orient({"query": "refund policy", "k": 2})["structuredContent"]["orient_ms"]
            self.assertIsInstance(out, float)
            self.assertEqual(out, expected)
        for bad in (None, float("nan"), float("inf"), -1.0, True, "5"):
            backend.has_route_ms, backend.route_ms = True, bad
            ticks = iter([5.0, 5.002])
            with mock.patch("atlas.mcp_orient.time", SimpleNamespace(perf_counter=lambda: next(ticks))):
                out = server.call_orient({"query": "refund policy", "k": 2})["structuredContent"]["orient_ms"]
            self.assertIsInstance(out, float, bad)
            self.assertAlmostEqual(out, 2.0, places=6, msg=repr(bad))

    def test_builtin_tier0_does_not_enter_native_backend(self) -> None:
        atlas = self._atlas()

        class AtlasSpy:
            def __init__(self, inner: Atlas) -> None:
                self.inner = inner
                self.snapshot = inner.snapshot
                self.reader_calls = 0
                self.orient_kwargs: list[dict] = []

            def orient(self, query: str, **kwargs):
                self.orient_kwargs.append(kwargs)
                if kwargs.get("deep"):
                    self.reader_calls += 1
                return self.inner.orient(query, **kwargs)

        spy = AtlasSpy(atlas)
        response = OrientServer(spy).call_orient({"query": "refund policy", "k": 2})
        self.assertEqual(spy.reader_calls, 0)
        self.assertNotIn("deep", spy.orient_kwargs[0])
        self.assertEqual(response["structuredContent"]["tier1_memory_status"], "not_configured")

    def _orient_files(self, files: dict[str, bytes], query: str, k: int, **kw):
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(files.items()), withdraw_sources=[], rotate_epoch=True)
        # corpus exists only in memory: orient must work from the snapshot alone (no raw reads)
        return atlas, atlas.orient(query, k=k, max_per_source=2, **kw)

    def test_hybrid_bm25_folder_diversity_keeps_both_branches(self) -> None:
        files = {f"main/doc{i}.txt": f"zephyrlink gateway datacenter report number {i}\n".encode() for i in range(8)}
        files["other/target.txt"] = b"quasarbridge handshake protocol notes\n"
        atlas, res = self._orient_files(files, "zephyrlink gateway quasarbridge handshake", 3,
                                        hybrid_bm25=True, folder_diversity=True)
        srcs = {p.source_id for p in res.pointers}
        self.assertIn("other/target.txt", srcs)
        self.assertTrue(any(s.startswith("main/") for s in srcs))
        self.assertEqual((res.epoch_id, res.data_version), (atlas.snapshot.epoch_id, atlas.snapshot.data_version))
        self.assertIs(atlas._bm25_cache[1], atlas._bm25_for(atlas._publication.read(lambda p: p.payload).value))

    def test_folder_diversity_never_starves_single_or_dominant_folder(self) -> None:
        one = {f"main/doc{i}.txt": f"refund policy item {i}\n".encode() for i in range(10)}
        dom = {**one, "other/weak.txt": b"unrelated lunar weather\n"}
        for files in (one, dom):
            _, res = self._orient_files(files, "refund policy item", 6, hybrid_bm25=True, folder_diversity=True)
            self.assertEqual(len(res.pointers), 6)
            self.assertGreaterEqual(sum(p.source_id.startswith("main/") for p in res.pointers), 5)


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
                self.assertIsInstance(sc["orient_ms"], float)
                self.assertTrue(math.isfinite(sc["orient_ms"]) and sc["orient_ms"] >= 0.0)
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


class _FakeQwenHF:
    """Mocked transformers AutoTokenizer/AutoModel: deterministic bag-of-bytes states, zero real weights."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.model_paths: list[str] = []
        outer = self

        class Tok:
            padding_side, pad_token_id, eos_token_id, pad_token = "left", 0, 0, "<pad>"

            def __call__(self, batch, *, padding, truncation, max_length, return_tensors):
                import torch

                outer.texts.extend(batch)
                ids = [[b + 1 for b in t.encode("utf-8")][:max_length] for t in batch]
                width = max(len(i) for i in ids)
                tensor = torch.tensor([[0] * (width - len(i)) + i for i in ids])
                mask = torch.tensor([[0] * (width - len(i)) + [1] * len(i) for i in ids])

                class Batch(dict):
                    def to(self, _device):
                        return self

                return Batch(input_ids=tensor, attention_mask=mask)

        class Model:
            config = SimpleNamespace(hidden_size=1024, use_cache=False)

            def to(self, _device):
                return self

            def eval(self):
                return self

            def __call__(self, *, input_ids, attention_mask, use_cache=False):
                import torch

                hot = torch.nn.functional.one_hot(input_ids % 1024, 1024).float() * attention_mask[..., None]
                vec = hot.sum(dim=1) + 1e-3
                return SimpleNamespace(last_hidden_state=vec[:, None, :].expand(-1, input_ids.shape[1], -1))

        self._tok, self._model = Tok(), Model()

    def tok_from_pretrained(self, *_a, **_k):
        return self._tok

    def model_from_pretrained(self, path, **_k):
        self.model_paths.append(str(path))
        return self._model


class QwenProfileTests(unittest.TestCase):
    REV_A, REV_B = "a" * 40, "b" * 40

    def setUp(self) -> None:
        import transformers

        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.snaps = self.tmp / "hub" / "models--Qwen--Qwen3-Embedding-0.6B" / "snapshots"
        for rev in (self.REV_A, self.REV_B):
            (self.snaps / rev).mkdir(parents=True)
        self.hf = _FakeQwenHF()
        for patcher in (
            mock.patch.dict(os.environ, {}),
            mock.patch.object(transformers.AutoTokenizer, "from_pretrained", self.hf.tok_from_pretrained),
            mock.patch.object(transformers.AutoModel, "from_pretrained", self.hf.model_from_pretrained),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.corpus, self.idx = self.tmp / "corpus", self.tmp / "idx"
        for sid, data in FILES.items():
            (self.corpus / sid).parent.mkdir(parents=True, exist_ok=True)
            (self.corpus / sid).write_bytes(data)
        with mock.patch.object(atlas_main, "discover_default_qwen_embedding_snapshot",
                               return_value=self.snaps / self.REV_A), contextlib.redirect_stdout(io.StringIO()):
            atlas_main.main(["build", str(self.corpus), "--out", str(self.idx), "--encoder", "qwen", "--dim", "128"])
        shutil.rmtree(self.corpus)  # raw corpus gone: orient must never need it
        self.loads_after_build = len(self.hf.model_paths)
        self.manifest = json.loads((self.idx / "manifest.json").read_text(encoding="utf-8"))

    def _mcp(self, encoder: str, idx: Path | None = None) -> OrientServer:
        captured: list[OrientServer] = []
        fake_os = SimpleNamespace(dup=lambda fd: 3, dup2=lambda a, b: None, fdopen=lambda *a, **k: io.StringIO())
        with mock.patch.object(atlas_main, "discover_default_qwen_embedding_snapshot",
                               return_value=self.snaps / self.REV_B), \
                mock.patch.object(mcp_orient, "os", fake_os), \
                mock.patch.object(mcp_orient, "serve", lambda server, _in, _out: captured.append(server)), \
                mock.patch.object(sys, "stdout", sys.stdout), \
                mock.patch.object(sys, "stdin", SimpleNamespace(buffer=None)):
            mcp_orient.main(["--index", str(idx or self.idx), "--encoder", encoder])
        return captured[0]

    def test_build_id_pins_profile_revision_dim_pooling(self) -> None:
        self.assertEqual(self.manifest["dim"], 128)
        self.assertEqual(self.manifest["encoder_id"], f"qwen3-embedding-0.6b:v1:{self.REV_A}:d128:last_token")
        self.assertTrue(all(self.REV_A in p for p in self.hf.model_paths))

    def test_auto_and_qwen_reopen_manifest_revision_with_profile_prefix(self) -> None:
        for encoder in ("qwen", "auto"):
            with self.subTest(encoder=encoder):
                self.hf.texts.clear()
                server = self._mcp(encoder)
                self.assertEqual(server.atlas.snapshot.dim, 128)
                self.assertEqual(server.atlas.snapshot.encoder_id, self.manifest["encoder_id"])
                out = server.call_orient({"query": "refund within thirty days", "k": 3})["structuredContent"]
                self.assertTrue(self.hf.texts and all(t.startswith(atlas_main.QWEN_QUERY_PREFIX) for t in self.hf.texts))
                self.assertTrue(all(self.REV_A in p and self.REV_B not in p for p in self.hf.model_paths))
                self.assertTrue(out["pointers"])
                for p in out["pointers"]:
                    span = FILES[p["source_id"]][p["byte_start"]:p["byte_end"]]
                    self.assertEqual(hashlib.sha256(span).hexdigest(), p["sha256"])

    def _tampered(self, **changes) -> Path:
        idx = self.tmp / f"idx-{len(list(self.tmp.glob('idx-*')))}"
        shutil.copytree(self.idx, idx)
        meta = {**self.manifest, **changes}
        (idx / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
        return idx

    def test_fail_closed_before_model_load(self) -> None:
        good = self.manifest["encoder_id"]
        cases = {
            "unknown profile": self._tampered(encoder_id=good.replace(":v1:", ":v9:")),
            "unversioned": self._tampered(encoder_id=f"hf:Qwen--Qwen3-Embedding-0.6B@{self.REV_A[:12]}:d=128:pool=last_token"),
            "dim mismatch": self._tampered(dim=64),
            "missing revision": self._tampered(encoder_id=good.replace(self.REV_A, "c" * 40)),
        }
        for name, idx in cases.items():
            for encoder in ("qwen", "auto"):
                with self.subTest(case=name, encoder=encoder), self.assertRaises(SystemExit):
                    self._mcp(encoder, idx)
        self.assertEqual(len(self.hf.model_paths), self.loads_after_build)
        self.assertFalse(any(p for p in self.hf.model_paths if "c" * 40 in p))

    def test_strict_dim_tag_width_and_salient_refusal(self) -> None:
        import numpy as np
        from atlas import cli

        good = self.manifest["encoder_id"]
        for name, idx in {
            "float dim": self._tampered(dim=64.5),
            "bool dim": self._tampered(dim=True),
            "leading-zero tag": self._tampered(dim=64, encoder_id=good.replace(":d128:", ":d064:")),
        }.items():
            with self.subTest(case=name), self.assertRaises(SystemExit):
                self._mcp("qwen", idx)
        self.assertEqual(len(self.hf.model_paths), self.loads_after_build)
        enc = mock.Mock(model_id="m", dim=32)
        snap = SimpleNamespace(encoder_id="m", dim=32, _X=np.zeros((2, 64), dtype=np.float32))
        with self.assertRaises(ValueError):
            atlas_main.verify_snapshot_encoder(snap, enc)
        with mock.patch.object(atlas_main, "discover_default_qwen_embedding_snapshot",
                               return_value=self.snaps / self.REV_A), \
                self.assertRaises(SystemExit) as cm:
            cli.main(["orient", "refund", "--index", str(self.idx), "--salient"])
        self.assertIn("Qwen", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
