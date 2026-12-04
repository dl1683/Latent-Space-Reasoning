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
from typing import Any
import shutil
import queue
import socket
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


def _tok_sets(state) -> dict[int, set[int]]:
    return {int(u): {int(t) for t in state.tok_tid[int(state.tok_off[u]): int(state.tok_off[u + 1])]}
            for u in state.active_ids}


class EvidenceSetTests(unittest.TestCase):
    """Deleted-corpus CPU tests: everything below runs from the in-memory snapshot only."""

    def _atlas(self, files: dict[str, bytes]) -> Atlas:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(files.items()), withdraw_sources=[], rotate_epoch=True)
        return atlas

    def test_vectorized_bm25_matches_reference_and_excludes_tombstones(self) -> None:
        from atlas.chunk import tokenize_generic
        from atlas.engine import _BinaryBM25

        files = {f"d/doc{i}.txt": f"alpha{i % 3} shared beta{i} gamma{i % 2} common words here\n".encode()
                 for i in range(9)}
        atlas = self._atlas(files)
        atlas.maintain(add_or_edit_sources=[], withdraw_sources=["d/doc1.txt", "d/doc4.txt"])
        state = atlas.head().payload
        gone = {u for sid in ("d/doc1.txt", "d/doc4.txt") for u in range(9) if u not in set(state.active_ids.tolist())}
        bm = _BinaryBM25(state)
        self.assertEqual(bm.n, len(state.active_ids))
        self.assertEqual(len(state.active_ids), 7)
        toks, vocab = _tok_sets(state), {t: i for i, t in enumerate(state.vocab[: state.vocab_len])}
        uids = state.active_ids.tolist()
        dl = {u: len(toks[u]) for u in uids}
        avgdl = sum(dl.values()) / len(uids)
        for query in ("alpha1 shared beta3", "common words gamma0", "beta2 beta5 zzzunknown"):
            qt = {vocab[t] for t in tokenize_generic(query) if t in vocab}
            scores = {}
            for u in uids:
                sc = 0.0
                for t in qt:
                    if t in toks[u]:
                        df = sum(t in toks[v] for v in uids)
                        sc += math.log(1.0 + (len(uids) - df + 0.5) / (df + 0.5)) * 2.2 / (
                            1.0 + 1.2 * (0.25 + 0.75 * dl[u] / avgdl))
                if sc > 0.0:
                    scores[u] = sc
            ref = [u for u, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
            got = bm.top(query, 50)
            self.assertEqual(got, ref, query)
            self.assertTrue(set(got) <= set(uids))
        self.assertTrue(gone.isdisjoint(bm.top("shared common words", 50)))

    def test_bm25_cache_builds_once_under_concurrency(self) -> None:
        from atlas import engine

        atlas = self._atlas(FILES)
        state = atlas.head().payload
        builds = []
        real = engine._BinaryBM25

        def counting(st):
            builds.append(1)
            time_mod = __import__("time")
            time_mod.sleep(0.05)
            return real(st)

        with mock.patch.object(engine, "_BinaryBM25", counting):
            out: list = []
            threads = [threading.Thread(target=lambda: out.append(atlas._bm25_for(state))) for _ in range(6)]
            [t.start() for t in threads]
            [t.join() for t in threads]
        self.assertEqual(len(builds), 1)
        self.assertTrue(all(o is out[0] for o in out))

    def test_exact_sha_collapse_and_soft_near_duplicate_penalty(self) -> None:
        same = b"Refund policy: customers may request a refund within thirty days of purchase.\n"
        files = {f"copy{i}/policy.txt": same for i in range(5)}
        files["rev/policy.txt"] = b"Refund policy: customers may request a refund within forty five days of purchase.\n"
        files["other/notes.txt"] = b"Quarterly notes: the zephyrlink gateway was migrated to the new datacenter.\n"
        atlas = self._atlas(files)
        res = atlas.orient("refund policy thirty days", k=4, evidence_set=True)
        shas = [p.sha256 for p in res.pointers]
        self.assertEqual(len(shas), len(set(shas)))
        same_sha = hashlib.sha256(same).hexdigest()
        self.assertEqual(shas.count(same_sha), 1)
        self.assertEqual(res.pointer_dup_counts[shas.index(same_sha)], 4)
        self.assertIn("rev/policy.txt", {p.source_id for p in res.pointers})  # soft penalty, never dropped
        d = res.to_dict()
        self.assertEqual(len(d["pointer_terms"]), len(res.pointers))
        self.assertNotIn("pointer_terms", atlas.orient("refund policy", k=4).to_dict())  # backward compatible

    def test_subqueries_cover_facets_under_small_k_with_snapshot_only_terms(self) -> None:
        files = {f"main/refund{i}.txt": f"refund policy section {i} refund policy clause\n".encode() for i in range(8)}
        files["ops/gateway.txt"] = b"zephyrlink gateway migration\n"
        files["ops/rollback.txt"] = b"zephyrlink rollback window\n"  # df >= 2: eligible as a pointer term
        files["dev/handshake.txt"] = b"quasarbridge handshake protocol\n"
        files["dev/retry.txt"] = b"quasarbridge retry budget\n"
        atlas = self._atlas(files)  # no corpus on disk at all
        res = atlas.orient("refund policy", k=3, subqueries=["zephyrlink gateway migration",
                                                              "quasarbridge handshake protocol"])
        srcs = [p.source_id for p in res.pointers]
        self.assertEqual(len(srcs), 3)
        self.assertIn("ops/gateway.txt", srcs)
        self.assertIn("dev/handshake.txt", srcs)
        terms = dict(zip(srcs, res.pointer_terms))
        self.assertIn("zephyrlink", terms["ops/gateway.txt"])
        self.assertIn("quasarbridge", terms["dev/handshake.txt"])
        self.assertNotIn("migration", terms["ops/gateway.txt"])  # df == 1 literal never surfaces
        self.assertTrue(all(0 < len(t) <= 6 and len(set(t)) == len(t) for t in res.pointer_terms))
        # residual lane (no subqueries) must run and stay deterministic on one pin
        a = atlas.orient("refund policy zephyrlink", k=3, evidence_set=True)
        b = atlas.orient("refund policy zephyrlink", k=3, evidence_set=True)
        self.assertEqual([p.unit_id for p in a.pointers], [p.unit_id for p in b.pointers])

    def test_mcp_subqueries_schema_telemetry_and_text(self) -> None:
        files = {"main/refund.txt": b"refund policy thirty days\n", "ops/gateway.txt": b"zephyrlink gateway migration\n",
                 "ops/runbook.txt": b"zephyrlink gateway refund policy runbook\n"}
        atlas = self._atlas(files)
        server = OrientServer(atlas, evidence_set=True)
        props = mcp_orient.SCHEMA["properties"]["subqueries"]
        self.assertEqual((props["minItems"], props["maxItems"], props["items"]["maxLength"]), (1, 6, 400))
        for bad in ([], "x", [""], [1], ["x"] * 7, ["y" * 401]):
            with self.assertRaises(mcp_orient.RpcError) as cm:
                server.call_orient({"query": "refund", "subqueries": bad})
            self.assertEqual(cm.exception.code, -32602)
        out = server.call_orient({"query": "refund policy", "k": 2, "subqueries": ["zephyrlink gateway"]})
        sc = out["structuredContent"]
        self.assertTrue(sc["subqueries_applied"])
        self.assertGreaterEqual(sc["backend_wall_ms"], 0.0)
        self.assertIn("orient_ms", sc)
        self.assertTrue(sc["route_ms"] is None or sc["route_ms"] >= 0.0)
        self.assertIn("terms=[", out["content"][0]["text"])
        # Tier-1 4-kwarg contract: subqueries are accepted but never forwarded
        t1 = _MockTier1Backend(atlas, _MockNativeReader())
        with tempfile.TemporaryDirectory() as tmp:
            s1 = OrientServer(atlas, backend=t1, receipt_path=Path(tmp) / "r.jsonl", run_id="q")
            r = s1.call_orient({"query": "refund", "subqueries": ["gateway"]})["structuredContent"]
            self.assertFalse(r["subqueries_applied"])
            rec = json.loads((Path(tmp) / "r.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("backend_wall_ms", rec)
            self.assertIn("route_ms", rec)

    def test_signature_terms_never_leak_rare_or_secret_literals(self) -> None:
        from atlas.engine import _BinaryBM25

        files = {  # every secret-shaped literal has df >= 2, so only the shape/credential guard can stop it
            "cfg/prod.txt": b"deploy gateway sk_live_qzvwxkjhgfdsamnb qzvwxkjhgfdsamnbtr qawesirutyopldfghjcvbnzm rotate credentials\n",
            "cfg/stage.txt": b"deploy gateway credentials rotate apikey123 deadbeefcafebabe sk_live_qzvwxkjhgfdsamnb qawesirutyopldfghjcvbnzm\n",
            "cfg/dev.txt": b"deploy gateway rotate apikey123 deadbeefcafebabe qzvwxkjhgfdsamnbtr nightly\n",
        }
        atlas = self._atlas(files)
        state = atlas.head().payload
        bm = _BinaryBM25(state)
        res = atlas.orient("deploy gateway credentials rotate", k=3, evidence_set=True, hybrid_bm25=True)
        self.assertTrue(any(res.pointer_terms))
        for p, terms in zip(res.pointers, res.pointer_terms):
            self.assertTrue(set(terms) <= set(state.sparse_signatures[p.unit_id]), terms)
            for t in terms:
                self.assertGreaterEqual(int(bm.df[bm.lookup[t]]), 2, t)
        flat = {t for terms in res.pointer_terms for t in terms}
        self.assertTrue(flat.isdisjoint({"sk_live_qzvwxkjhgfdsamnb", "qzvwxkjhgfdsamnbtr", "apikey123",
                                         "deadbeefcafebabe", "nightly"}))
        self.assertIn("credentials", flat)  # ordinary df >= 2 words still surface
        # a withdrawal drops a persisted signature term to live df == 1: it must stop surfacing
        two = self._atlas({"cfg/a.txt": b"deploy gateway frobnicator\n", "cfg/b.txt": b"deploy gateway frobnicator rotate\n",
                           "cfg/c.txt": b"deploy gateway rotate\n"})
        two.maintain(add_or_edit_sources=[], withdraw_sources=["cfg/b.txt"])
        st2 = two.head().payload
        res2 = two.orient("deploy gateway frobnicator", k=2, evidence_set=True, hybrid_bm25=True)
        a_uid = next(int(u) for u in st2.active_ids if st2.pointers[int(u)].source_id == "cfg/a.txt")
        self.assertIn("frobnicator", st2.sparse_signatures[a_uid])
        self.assertNotIn("frobnicator", {t for terms in res2.pointer_terms for t in terms})

    def test_identical_copies_never_crowd_out_distinct_bm25_hits(self) -> None:
        filler = "lunar telemetry calibration offsets harbor crane maintenance schedule violin quartz meadow copper"
        files = {f"copy{i:03d}/notes.txt": b"zephyrlink quasarbridge rollout notes\n" for i in range(140)}
        files["ops/a.txt"] = f"zephyrlink quasarbridge {filler} glacier alpha\n".encode()
        files["ops/b.txt"] = f"zephyrlink quasarbridge {filler} glacier beta\n".encode()
        atlas = self._atlas(files)
        state = atlas.head().payload
        bm = atlas._bm25_for(state)
        src = lambda uids: [state.pointers[u].source_id for u in uids]  # noqa: E731
        self.assertTrue(all(s.startswith("copy") for s in src(bm.top("zephyrlink quasarbridge", 3))))  # crowded
        self.assertEqual(src(bm.top("zephyrlink quasarbridge", 3, distinct=True))[1:], ["ops/a.txt", "ops/b.txt"])
        # 140 identical copies outrank the distinct hits in the dense seed window, the diffusion frontier and
        # BM25: every lane must collapse sha256 groups BEFORE truncating, with or without BM25 / graph steps
        for kw in ({"hybrid_bm25": True, "steps": 0}, {"hybrid_bm25": False}, {"hybrid_bm25": False, "steps": 0}):
            res = atlas.orient("zephyrlink quasarbridge", k=3, evidence_set=True, max_per_source=2, **kw)
            srcs = [p.source_id for p in res.pointers]
            self.assertIn("ops/a.txt", srcs, kw)
            self.assertIn("ops/b.txt", srcs, kw)
            self.assertEqual(sum(s.startswith("copy") for s in srcs), 1)
            self.assertEqual(res.pointer_dup_counts[next(i for i, s in enumerate(srcs) if s.startswith("copy"))], 139)

    def test_empty_seed_floor_abstention_blocks_residual_lane(self) -> None:
        words = "lunar harbor crane river forest violin quartz meadow copper falcon glacier orchid canyon pixel".split()
        atlas = self._atlas({f"c/f{i}.txt": (" ".join(words[(i + j) % len(words)] for j in range(6))
                                             + f" note{i}\n").encode() for i in range(20)})
        # 0.25: the residual floor gate alone would admit a pointer, so only the abstention gate blocks it
        for query, floor in (("gamma ray burst", 0.25), ("refund policy thirty days", 0.99)):
            self.assertEqual(atlas.orient(query, k=3, empty_seed_floor=floor).pointers, ())  # primary abstains
            res = atlas.orient(query, k=3, evidence_set=True, empty_seed_floor=floor)
            self.assertEqual(res.pointers, (), query)
            self.assertEqual(res.sufficiency_score, 0.0)
            self.assertTrue(res.orientation_text.startswith("INSUFFICIENT_SIGNAL"))

    def test_folder_reservation_applies_near_duplicate_penalty(self) -> None:
        import inspect
        import numpy as np

        text = "refund policy thirty days purchase receipt window customers store"
        words = "lunar harbor crane river forest violin quartz meadow copper falcon glacier orchid canyon pixel".split()
        files = {"b/dup.txt": f"{text} desk\n".encode(), "a/twin.txt": f"{text}\n".encode(),
                 "a/other.txt": b"refund policy thirty days exceptions damaged goods\n"}
        for i in range(20):  # background so epoch centering keeps the twins near-identical
            files[f"c/f{i}.txt"] = (" ".join(words[(i + j) % len(words)] for j in range(6)) + f" note{i}\n").encode()
        atlas = self._atlas(files)
        state = atlas.head().payload
        uid = {state.pointers[int(u)].source_id: int(u) for u in state.active_ids}
        self.assertGreaterEqual(float(state.z_for(uid["a/twin.txt"]) @ state.z_for(uid["b/dup.txt"])), 0.93)
        params = inspect.signature(Atlas.orient).parameters
        kw = {n: params[n].default for n in ("n_seeds", "steps", "alpha", "frontier_cap", "edge_budget",
                                             "transport_quota", "empty_seed_floor", "drop_warn_threshold")}
        vecs = np.asarray(atlas.encoder.encode_queries([text]), dtype=np.float32)
        base = [p.source_id for p in atlas.orient(text, k=40).pointers]
        self.assertLess(base.index("a/twin.txt"), base.index("a/other.txt"))  # unpenalized scan takes the twin
        res = atlas._evidence_once(text, [], vecs, state, k=2, hybrid_bm25=False, folder_diversity=True,
                                   max_per_source=None, residual=False, orient_kw=kw)
        # facet slot takes b/dup; the folder-a slot is re-scored with the x0.72 near-duplicate penalty
        self.assertEqual([p.source_id for p in res.pointers], ["b/dup.txt", "a/other.txt"])

    def test_sig_2hop_omits_subqueries_from_schema_and_never_errors(self) -> None:
        atlas = self._atlas(FILES)
        listed = lambda srv: srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})[  # noqa: E731
            "result"]["tools"][0]["inputSchema"]["properties"]
        self.assertIn("subqueries", listed(OrientServer(atlas)))
        sig = OrientServer(atlas, sig_2hop=True)
        self.assertFalse(sig.backend.supports_subqueries)
        self.assertNotIn("subqueries", listed(sig))
        self.assertIn("subqueries", mcp_orient.SCHEMA["properties"])  # module schema never mutated
        reply = sig.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "atlas_orient", "arguments": {"query": "refund policy", "k": 2, "subqueries": ["zephyrlink"]}}})
        self.assertFalse(reply["result"]["isError"])
        self.assertFalse(reply["result"]["structuredContent"]["subqueries_applied"])


class Tier1TimingTests(unittest.TestCase):
    """Peer regression: inherited backend route_ms and the measured backend wall clock stay separate."""

    class _Backend(_MockTier1Backend):
        route_ms: object = 260.0
        has_route_ms = True

        def orient(self, query, **kwargs):
            res, receipt = super().orient(query, **kwargs)
            outer = self

            class Proxy:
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

    def test_backend_wall_ms_and_route_ms_reported_separately(self) -> None:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(FILES.items()), withdraw_sources=[], rotate_epoch=True)
        backend = self._Backend(atlas, _MockNativeReader())
        cases = [  # (label, setup, expected status, expected route_ms)
            ("success", {}, "ok", 260.0),
            ("partial", {"force_partial": True}, "partial_memory", 260.0),
            ("late_fallback", {"fallback": True}, "fallback", 260.0),
            ("zero_route", {"route_ms": 0.0}, "ok", 0.0),
            ("missing_route", {"has_route_ms": False}, "ok", None),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.jsonl"
            server = OrientServer(atlas, backend=backend, receipt_path=path, run_id="timing")
            for label, setup, status, route in cases:
                backend.force_partial, backend.fallback = False, False
                backend.route_ms, backend.has_route_ms = 260.0, True
                for name, val in setup.items():
                    setattr(backend, name, val)
                ticks = iter([10.0, 10.9])  # slower measured backend clock: 900 ms
                with mock.patch("atlas.mcp_orient.time", SimpleNamespace(perf_counter=lambda: next(ticks))):
                    sc = server.call_orient({"query": "refund policy", "k": 2})["structuredContent"]
                rec = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
                self.assertEqual(sc["tier1_memory_status"], status, label)
                self.assertAlmostEqual(sc["backend_wall_ms"], 900.0, places=6, msg=label)
                self.assertAlmostEqual(rec["backend_wall_ms"], 900.0, places=3, msg=label)
                self.assertEqual(sc["route_ms"], route, label)
                self.assertEqual(rec["route_ms"], route, label)
                self.assertAlmostEqual(sc["orient_ms"], 900.0 if route is None else route, places=6, msg=label)


def _proxy_result(res, **overrides):
    """OrientationResult stand-in whose to_dict() is patched (the result itself is frozen)."""

    class Proxy:
        def __getattr__(self, name):
            return getattr(res, name)

        def to_dict(self):
            return {**res.to_dict(), **overrides}

    return Proxy()


class CoverageHonestyTests(unittest.TestCase):
    """Planner-facing honesty: hash-pinned wording, absence clause, warnings, structural cartography."""

    CLAUSE = mcp_orient.ABSENCE_CLAUSE

    def _atlas(self, files: dict[str, bytes]) -> Atlas:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        if files:
            atlas.maintain(add_or_edit_sources=sorted(files.items()), withdraw_sources=[], rotate_epoch=True)
        return atlas

    def _text(self, out: dict) -> str:
        self.assertFalse(out["isError"])
        return out["content"][0]["text"]

    def test_clause_matches_engine_literal(self) -> None:
        from atlas import engine

        self.assertEqual(mcp_orient.ABSENCE_CLAUSE, engine.ABSENCE_CLAUSE)

    def test_every_orient_path_is_hash_pinned_and_ends_with_absence_clause(self) -> None:
        atlas = self._atlas(FILES)
        for kw in ({}, {"sig_2hop": True, "hop2_quota": 1}, {"hybrid_bm25": True, "folder_diversity": True},
                   {"evidence_set": True},
                   {"subqueries": ["zephyrlink gateway"]}):
            res = atlas.orient("refund policy thirty days", k=2, **kw)
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                self.assertTrue(res.orientation_text.endswith(self.CLAUSE), res.orientation_text)
                self.assertEqual(res.orientation_text.count(self.CLAUSE), 1)
                self.assertNotIn("sufficiency=", res.orientation_text)
                self.assertNotIn("verified span", res.orientation_text)
                self.assertIn("hash-pinned", res.orientation_text)
                self.assertGreaterEqual(res.sufficiency_score, 0.0)  # numeric field kept
                self.assertIn("sufficiency_score", res.to_dict())
        # LOW_CONFIDENCE / PARTIAL_FRONTIER are recomputed from the FINAL result
        weak = atlas.orient("refund policy", k=2)
        self.assertEqual("LOW_CONFIDENCE" in weak.warnings, weak.sufficiency_score < 0.25 or not weak.pointers)
        self.assertEqual("PARTIAL_FRONTIER" in weak.warnings,
                         weak.partial or weak.funnel.dropped_mass_total > 0.0)
        # empty corpus and publication churn: no pointers, still honest, no cartography
        empty = self._atlas({}).orient("anything at all", k=3)
        self.assertEqual(empty.pointers, ())
        self.assertIn("LOW_CONFIDENCE", empty.warnings)
        self.assertTrue(empty.orientation_text.endswith(self.CLAUSE))
        churn = SimpleNamespace(partial=True, value=None, pin=atlas.head())
        with mock.patch.object(atlas._publication, "read", return_value=churn):
            aborted = atlas.orient("refund policy", k=2)
        self.assertIn("ORIENTATION_ABORTED", aborted.orientation_text)
        self.assertTrue(aborted.orientation_text.endswith(self.CLAUSE))
        self.assertEqual(set(aborted.warnings), {"LOW_CONFIDENCE", "PARTIAL_FRONTIER"})
        self.assertEqual((aborted.path_census, aborted.unlisted_siblings), ((), ()))

    def test_mcp_text_on_tier0_empty_and_tier1(self) -> None:
        atlas = self._atlas(FILES)
        text = self._text(OrientServer(atlas).call_orient({"query": "refund policy thirty days", "k": 2}))
        self.assertIn("hash-pinned candidate span(s)", text)
        self.assertEqual(text.count(self.CLAUSE), 1)
        self.assertNotIn("sufficiency=", text)
        empty_atlas = self._atlas({})
        out = OrientServer(empty_atlas).call_orient({"query": "anything", "k": 2})
        text = self._text(out)
        self.assertIn("0 hash-pinned candidate span(s)", text)
        self.assertIn(self.CLAUSE, text)
        self.assertIn("LOW_CONFIDENCE", out["structuredContent"]["warnings"])
        self.assertIn("warnings=LOW_CONFIDENCE", text)

        class BareTier1(_MockTier1Backend):  # a Tier-1 result whose text carries no clause at all
            def orient(self, query, **kwargs):
                res, receipt = super().orient(query, **kwargs)
                return replace(res, orientation_text="tier1 custom orientation"), receipt

        with tempfile.TemporaryDirectory() as tmp:
            server = OrientServer(atlas, backend=BareTier1(atlas, _MockNativeReader()),
                                  receipt_path=Path(tmp) / "r.jsonl", run_id="honest")
            out = server.call_orient({"query": "refund policy", "k": 2})
        text = self._text(out)
        self.assertTrue(text.startswith("tier1 custom orientation"))
        self.assertIn("hash-pinned candidate span(s)", text)
        self.assertEqual(text.count(self.CLAUSE), 1)
        sc = out["structuredContent"]
        for key in ("pointer_scores", "backend_wall_ms", "route_ms", "tier1_memory_status", "orient_ms"):
            self.assertIn(key, sc)

    def test_evidence_min_sufficiency_and_uncovered_facet(self) -> None:
        files = {"main/refund.txt": b"refund policy thirty days purchase receipt\n",
                 "ops/gateway.txt": b"zephyrlink gateway migration datacenter cutover\n",
                 "dev/other.txt": b"quasarbridge handshake protocol retry budget\n"}
        atlas = self._atlas(files)
        seen: list[float] = []
        real = atlas._orient_once

        def spy(*a, **kw):
            res = real(*a, **kw)
            seen.append(res.sufficiency_score)
            return res

        atlas._orient_once = spy  # type: ignore[method-assign]
        one = atlas.orient("refund policy thirty days", k=1, subqueries=["zephyrlink gateway migration"])
        self.assertEqual(len(seen), 2)
        self.assertEqual(one.sufficiency_score, min(seen))
        self.assertEqual(len(one.pointers), 1)
        self.assertIn("UNCOVERED_FACET", one.warnings)  # one slot, two requested facets
        self.assertIn("UNCOVERED_FACET", one.orientation_text)
        seen.clear()
        both = atlas.orient("refund policy thirty days", k=3, subqueries=["zephyrlink gateway migration"])
        self.assertEqual(both.sufficiency_score, min(seen))
        self.assertNotIn("UNCOVERED_FACET", both.warnings)
        self.assertEqual({"main/refund.txt", "ops/gateway.txt"} - {p.source_id for p in both.pointers}, set())
        atlas._orient_once = real  # type: ignore[method-assign]
        # Source cap (MCP default 2) pushes the third facet's reserved slot off its best match.
        big = "\n\n".join([("refund policy thirty days purchase receipt. " * 20),
                           ("zephyrlink gateway migration datacenter cutover. " * 20),
                           ("quasarbridge handshake protocol retry budget. " * 20)]).encode()
        hb = self._atlas({"docs/handbook.txt": big, "misc/other.txt": b"lunar harbor crane forest\n"})
        facets = ["zephyrlink gateway migration", "quasarbridge handshake protocol"]
        capped = hb.orient("refund policy thirty days", k=3, max_per_source=2, subqueries=facets)
        self.assertEqual(sum(p.source_id == "docs/handbook.txt" for p in capped.pointers), 2)
        self.assertIn("UNCOVERED_FACET", capped.warnings)
        full = hb.orient("refund policy thirty days", k=4, max_per_source=2, subqueries=facets)
        self.assertEqual(sum(p.source_id == "docs/handbook.txt" for p in full.pointers), 3)
        self.assertNotIn("UNCOVERED_FACET", full.warnings)
        out = OrientServer(atlas, evidence_set=True).call_orient(
            {"query": "refund policy thirty days", "k": 1, "subqueries": ["zephyrlink gateway migration"]})
        self.assertIn("UNCOVERED_FACET", out["structuredContent"]["warnings"])
        self.assertIn("UNCOVERED_FACET", self._text(out))

    def test_cartography_census_unlisted_and_siblings_skip_retired_sources(self) -> None:
        same = b"Refund policy: customers may request a refund within thirty days of purchase.\n"
        files = {f"copy{i}/policy.txt": same for i in range(5)}
        files["rev/policy.txt"] = b"Refund policy: customers may request a refund within forty five days of purchase.\n"
        for year, day in ((2022, 21), (2023, 22), (2024, 20), (2025, 19), (2026, 18), (2027, 17)):
            files[f"acme/sec/10-K/{year}-02-{day}.txt"] = (
                f"acme annual report form 10-K revenue recognition refund reserves fiscal {year}\n").encode()
        files["acme/sec/8-K/2026-05-01.txt"] = b"acme current report refund reserves update\n"
        atlas = self._atlas(files)
        retired = {"copy4/policy.txt", "acme/sec/10-K/2027-02-17.txt"}
        atlas.maintain(add_or_edit_sources=[], withdraw_sources=sorted(retired))
        state = atlas.head().payload
        active = {state.pointers[int(u)].source_id for u in state.active_ids}
        self.assertTrue(retired.isdisjoint(active))

        for kw in ({}, {"hybrid_bm25": True}, {"evidence_set": True}):
            res = atlas.orient("acme annual report revenue recognition refund", k=2, **kw)
            listed = {p.source_id for p in res.pointers}
            census = dict(res.path_census)
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                self.assertGreaterEqual(census.get("acme/sec/10-K", 0), 2, res.path_census)
                self.assertEqual(list(res.path_census), sorted(res.path_census, key=lambda pc: (-pc[1], pc[0])))
                self.assertTrue(0 < len(res.unlisted_siblings) <= 6)
                self.assertEqual(len(set(res.unlisted_siblings)), len(res.unlisted_siblings))
                self.assertTrue(set(res.unlisted_siblings) <= active - listed)
                tenk = [s for s in res.unlisted_siblings if s.startswith("acme/sec/10-K/")]
                newest = max(s for s in active - listed if s.startswith("acme/sec/10-K/"))
                self.assertEqual(tenk[0], newest)  # newest unlisted dated filing surfaces first
                self.assertEqual(tenk, sorted(tenk, reverse=True))
                d = res.to_dict()
                self.assertEqual(d["unlisted_siblings"], list(res.unlisted_siblings))
                self.assertIn("path_census", d)

        # exact-sha siblings come from the FULL active group (lanes keep one canonical copy only)
        res = atlas.orient("refund policy thirty days purchase", k=2, evidence_set=True)
        srcs = [p.source_id for p in res.pointers]
        i = next(j for j, s in enumerate(srcs) if s.startswith("copy"))
        self.assertEqual(res.pointer_dup_counts[i], 3)
        expect = sorted({f"copy{j}/policy.txt" for j in range(4)} - {srcs[i]}, reverse=True)[:3]
        self.assertEqual(list(res.sibling_sources[i]), expect)
        for sibs in res.sibling_sources:
            self.assertTrue(retired.isdisjoint(sibs))
            self.assertLessEqual(len(sibs), 3)
        self.assertTrue(retired.isdisjoint(res.unlisted_siblings))
        out = OrientServer(atlas, evidence_set=True).call_orient({"query": "refund policy thirty days purchase", "k": 2})
        text = self._text(out)
        self.assertIn(f"siblings=[{', '.join(expect)}]", text)
        self.assertIn("unlisted_siblings (not opened above):", text)
        self.assertIn("path_census (distinct sources in top candidates):", text)
        self.assertEqual(out["structuredContent"]["sibling_sources"][i], expect)
        self.assertTrue(all(r not in text for r in retired))

    def test_near_duplicate_siblings(self) -> None:
        text = "refund policy thirty days purchase receipt window customers store"
        words = "lunar harbor crane river forest violin quartz meadow copper falcon glacier orchid canyon pixel".split()
        files = {"b/dup.txt": f"{text} desk\n".encode(), "a/twin.txt": f"{text}\n".encode()}
        for i in range(20):  # background so epoch centering keeps the twins near-identical
            files[f"c/f{i}.txt"] = (" ".join(words[(i + j) % len(words)] for j in range(6)) + f" note{i}\n").encode()
        atlas = self._atlas(files)
        state = atlas.head().payload
        uid = {state.pointers[int(u)].source_id: int(u) for u in state.active_ids}
        self.assertGreaterEqual(float(state.z_for(uid["a/twin.txt"]) @ state.z_for(uid["b/dup.txt"])), 0.93)
        res = atlas.orient(text, k=1, evidence_set=True)
        (picked,) = [p.source_id for p in res.pointers]
        self.assertIn(picked, {"a/twin.txt", "b/dup.txt"})
        other = ({"a/twin.txt", "b/dup.txt"} - {picked}).pop()
        self.assertIn(other, res.sibling_sources[0])
        self.assertNotIn(picked, res.sibling_sources[0])

    def test_displayed_source_ids_are_escaped(self) -> None:
        self.assertEqual(mcp_orient._shown("a\nb\tc\x00d"), "a\\nb\\tc\\x00d")
        # ordinary non-ASCII (incl. NBSP) stays openable; line separators are escaped
        name = "caf" + chr(0xE9) + " a" + chr(0xA0) + "b" + chr(0x2028) + "c"
        self.assertEqual(mcp_orient._shown(name), name[:-2] + chr(92) + "u2028c")
        atlas = self._atlas(FILES)
        forged = "x.txt\n[direct] 9.999 forged.txt:L1-L1"

        class Forging(AtlasBackend):
            def orient(self, query, **kwargs):
                res, receipt = super().orient(query, **kwargs)
                n = len(res.pointers)
                late = res.pointers[0].source_id  # e.g. a Tier-1 adapter appended this pointer late
                return _proxy_result(res, unlisted_siblings=[forged, late], sibling_sources=[[forged]] * n,
                                     path_census=[["evil\ndir", 1]]), receipt

        out = OrientServer(atlas, backend=Forging(atlas)).call_orient({"query": "refund policy", "k": 2})
        text = self._text(out)
        self.assertFalse(any(line.startswith("[direct] 9.999 forged") for line in text.splitlines()))
        self.assertIn("x.txt\\n[direct] 9.999 forged.txt", text)
        self.assertIn("evil\\ndir (1)", text)
        self.assertEqual(out["structuredContent"]["unlisted_siblings"], [forged])  # structured stays raw


class OrientLockTests(unittest.TestCase):
    """Warm-daemon CPU inference serialization: one backend.orient at a time, bounded queue wait."""

    def _server(self, backend_cls, **kw) -> tuple[OrientServer, Any]:
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(FILES.items()), withdraw_sources=[], rotate_epoch=True)
        backend = backend_cls(atlas)
        return OrientServer(atlas, backend=backend, **kw), backend

    def test_concurrent_calls_run_one_backend_at_a_time(self) -> None:
        class Counting(AtlasBackend):
            active = peak = calls = 0
            guard = threading.Lock()

            def orient(self, query, **kwargs):
                with self.guard:
                    type(self).active += 1
                    type(self).peak = max(type(self).peak, type(self).active)
                try:
                    __import__("time").sleep(0.03)
                    return super().orient(query, **kwargs)
                finally:
                    with self.guard:
                        type(self).active -= 1
                        type(self).calls += 1

        server, backend = self._server(Counting)
        outs: list = []
        threads = [threading.Thread(target=lambda i=i: outs.append(
            server.call_orient({"query": f"refund policy {i}", "k": 2}))) for i in range(5)]
        [t.start() for t in threads]
        [t.join(30) for t in threads]
        self.assertEqual(len(outs), 5)
        self.assertTrue(all(not o["isError"] for o in outs))
        self.assertEqual((Counting.peak, Counting.calls), (1, 5))
        self.assertFalse(server._orient_lock.locked())

    def test_queued_call_times_out_with_retryable_error(self) -> None:
        entered, release = threading.Event(), threading.Event()

        class Blocking(AtlasBackend):
            def orient(self, query, **kwargs):
                entered.set()
                release.wait(10)
                return super().orient(query, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            server, _ = self._server(Blocking, orient_wait_s=0.05, receipt_path=Path(tmp) / "r.jsonl", run_id="q")
            first: list = []
            t = threading.Thread(target=lambda: first.append(server.call_orient({"query": "refund policy", "k": 2})))
            t.start()
            self.assertTrue(entered.wait(10))
            busy = server.call_orient({"query": "zephyrlink gateway", "k": 2})
            self.assertEqual(busy, {"content": [{"type": "text", "text": mcp_orient.BUSY_TEXT}], "isError": True})
            self.assertEqual(server._call_index, 0)  # no receipt for the rejected call
            release.set()
            t.join(10)
            self.assertFalse(first[0]["isError"])
            self.assertEqual(server._call_index, 1)
            self.assertEqual(len((Path(tmp) / "r.jsonl").read_text(encoding="utf-8").splitlines()), 1)
            self.assertFalse(server.call_orient({"query": "refund policy", "k": 2})["isError"])
            reply = server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": "atlas_orient", "arguments": {"query": "refund", "k": 2}}})
            self.assertFalse(reply["result"]["isError"])

    def test_backend_exception_releases_lock(self) -> None:
        class Flaky(AtlasBackend):
            fail = True

            def orient(self, query, **kwargs):
                if type(self).fail:
                    type(self).fail = False
                    raise RuntimeError("backend exploded")
                return super().orient(query, **kwargs)

        server, _ = self._server(Flaky, orient_wait_s=0.05)
        reply = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "atlas_orient", "arguments": {"query": "refund policy", "k": 2}}})
        self.assertTrue(reply["result"]["isError"])
        self.assertIn("backend exploded", reply["result"]["content"][0]["text"])
        self.assertFalse(server._orient_lock.locked())
        self.assertFalse(server.call_orient({"query": "refund policy", "k": 2})["isError"])


class TcpDaemonTests(unittest.TestCase):
    TOKEN = "t0ken-" + "x" * 24

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        atlas = Atlas(encoder=HashingEncoder(dim=64))
        atlas.maintain(add_or_edit_sources=sorted(FILES.items()), withdraw_sources=[], rotate_epoch=True)
        atlas.save(self.tmp / "idx")
        self.env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "ATLAS_MCP_TOKEN": self.TOKEN}
        self.errlog = open(self.tmp / "daemon.err", "wb")
        self.daemon = subprocess.Popen(
            [sys.executable, "-B", "-P", "-m", "atlas.mcp_orient", "--index", str(self.tmp / "idx"), "--encoder", "hash",
             "--evidence-set", "--serve-tcp", "127.0.0.1:0"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errlog, cwd=REPO_ROOT, env=self.env,
            text=True, encoding="utf-8",
        )
        self.addCleanup(lambda: (self.daemon.kill(), self.daemon.wait(), self.daemon.stdin.close(),
                                 self.daemon.stdout.close(), self.errlog.close()))
        lines: queue.Queue = queue.Queue()
        threading.Thread(target=lambda: [lines.put(ln) for ln in self.daemon.stdout], daemon=True).start()
        ready = json.loads(lines.get(timeout=90))
        self.assertTrue(ready["ready"])
        self.assertEqual(ready["host"], "127.0.0.1")
        self.assertGreater(ready["warm_startup_ms"], 0)
        # generation binding: the daemon reports the in-memory digest of the exact snapshot it loaded
        self.assertEqual(ready["snapshot_sha256"], mcp_orient.snapshot_content_digest(atlas.snapshot))
        self.assertEqual((ready["epoch_id"], ready["data_version"]),
                         (atlas.snapshot.epoch_id, atlas.snapshot.data_version))
        self.port = ready["port"]

    def _proxy(self, token: str | None, wrapper: bool = False) -> subprocess.Popen:
        script = str(REPO_ROOT / "atlas" / "mcp_orient.py")
        env = {k: v for k, v in self.env.items() if k != "ATLAS_MCP_TOKEN"}
        if token is not None:
            env["ATLAS_MCP_TOKEN"] = token
        addr = f"127.0.0.1:{self.port}"
        if wrapper:  # runs the script by path, then reports which heavy modules got imported
            code = ("import runpy,sys\nscript,addr=sys.argv[1:3]\nsys.argv=[script,'--connect-tcp',addr]\n"
                    "try:\n runpy.run_path(script,run_name='__main__')\nexcept SystemExit:\n pass\n"
                    "sys.stderr.write('MODS:'+','.join(m for m in ('numpy','torch','atlas') if m in sys.modules)+'|')\n")
            cmd = [sys.executable, "-B", "-P", "-c", code, script, addr]
        else:
            cmd = [sys.executable, "-B", "-P", script, "--connect-tcp", addr]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=env, text=True, encoding="utf-8", cwd=self.tmp)
        self.addCleanup(lambda: (proc.kill(), proc.wait(), proc.stdin.close(), proc.stdout.close(), proc.stderr.close()))
        return proc

    def _session(self, proc: subprocess.Popen) -> tuple[dict, dict]:
        reqs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                    "name": "atlas_orient", "arguments": {"query": "refund within thirty days", "k": 2}}}]
        replies = []
        for r in reqs:
            proc.stdin.write(json.dumps(r) + "\n")
            proc.stdin.flush()
            replies.append(json.loads(proc.stdout.readline()))
        proc.stdin.close()  # clean EOF
        return replies[0], replies[1]

    def test_two_sessions_wrong_token_and_clean_eof(self) -> None:
        # wrong token: handshake refused and no RPC frame is ever served
        bad = socket.create_connection(("127.0.0.1", self.port), timeout=10)
        bad.sendall(b'{"auth":"nope"}\n{"jsonrpc":"2.0","id":9,"method":"ping"}\n')
        data = b""
        while chunk := bad.recv(4096):
            data += chunk
        bad.close()
        self.assertNotIn(b'"ok"', data)
        self.assertNotIn(b'"id":9', data)
        wrong = self._proxy("not-the-token")
        self.assertEqual(wrong.wait(timeout=20), 3)
        missing = self._proxy(None)
        self.assertEqual(missing.wait(timeout=20), 2)

        for _ in range(2):  # two sequential client sessions share one warm daemon
            proc = self._proxy(self.TOKEN)
            init, call = self._session(proc)
            self.assertEqual(init["result"]["protocolVersion"], "2025-06-18")
            self.assertFalse(call["result"]["isError"])
            sc = call["result"]["structuredContent"]
            self.assertTrue(sc["pointers"])
            self.assertIn("backend_wall_ms", sc)
            self.assertEqual(proc.wait(timeout=20), 0)
            self.assertIsNone(self.daemon.poll())
        # daemon shuts down cleanly when its stdin closes
        self.daemon.stdin.close()
        self.assertEqual(self.daemon.wait(timeout=20), 0)

    def _auth_ok(self) -> bool:
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as s:
            s.sendall(json.dumps({"auth": self.TOKEN}).encode() + b"\n")
            try:
                return s.recv(64).startswith(b'{"auth":"ok"}')
            except OSError:
                return False

    def test_connection_semaphore_rejects_saturation_cleanly(self) -> None:
        import time

        held = [socket.create_connection(("127.0.0.1", self.port), timeout=10)
                for _ in range(mcp_orient.MAX_CONNECTIONS)]  # unauthenticated: each pins one slot
        try:
            extra = socket.create_connection(("127.0.0.1", self.port), timeout=10)
            t0 = time.monotonic()
            try:
                data = extra.recv(64)  # closed at accept: EOF (or reset), never a handshake reply
            except ConnectionResetError:
                data = b""
            extra.close()
            self.assertEqual(data, b"")
            self.assertLess(time.monotonic() - t0, mcp_orient.AUTH_TIMEOUT_S - 1.0)
        finally:
            for s in held:
                s.close()
        deadline = time.monotonic() + 10
        while not self._auth_ok():  # slots are released once held connections end
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.1)
        self.assertIsNone(self.daemon.poll())

    def test_proxy_imports_no_numpy_or_torch(self) -> None:
        proc = self._proxy(self.TOKEN, wrapper=True)
        proc.stdin.write('{"jsonrpc":"2.0","id":1,"method":"ping"}\n')
        proc.stdin.flush()
        self.assertEqual(json.loads(proc.stdout.readline())["result"], {})
        proc.stdin.close()
        self.assertEqual(proc.wait(timeout=20), 0)
        self.assertIn("MODS:|", proc.stderr.read())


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
