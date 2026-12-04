"""Stdio MCP server exposing ONE tool, `atlas_orient`, over one trusted local Atlas snapshot.

  python -B -P -m atlas.mcp_orient --index <atlas_dir> [--encoder auto] [--default-k 10] [--sig-2hop]
      [--backend-factory module:callable --receipt-log <jsonl> --run-id <question-id>]

Stdlib-only JSON-RPC 2.0 over newline-delimited UTF-8. The protocol owns a private dup of the
original stdout; fd 1 / sys.stdout are pointed at stderr for the whole process so library
warnings can never corrupt the stream. Zero raw corpus reads, no open/read tool, snapshot is
never mutated: the calling harness opens raw files itself with its own tools.

A Tier-1 factory is trusted local code called once at startup as factory(atlas=..., index=..., encoder=...).
It returns an object with kind="tier1", name, and orient(query, *, k, hop2_quota, max_per_source), which
returns (OrientationResult, receipt). The receipt is persisted outside the prompt and requires exact
source-manifest/pin identities, admitted and actually used item IDs, reader invocations, status/fallback,
raw-source reads, latent steps, and the actual memory budget. The MCP tool arguments stay unchanged across arms.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
import hashlib
import importlib
import json
import os
from pathlib import Path
import math
import sys
import time
import uuid
from typing import Any

TOOL = "atlas_orient"
PROTOCOLS = ("2025-11-25", "2025-06-18")  # non-batching versions only
MAX_QUERY_CHARS, MAX_K, TOP_FOLDERS = 2000, 30, 16
SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": MAX_QUERY_CHARS,
                  "description": "Question or follow-up lead to orient over the corpus."},
        "k": {"type": "integer", "minimum": 1, "maximum": MAX_K, "description": "Number of pointers."},
    },
    "required": ["query"],
}
DESCRIPTION = (
    "Orient over the persistent latent snapshot of the corpus (no raw file reads): returns free-form "
    "orientation plus verified pointers (source_id, line/byte span, sha256, epoch_id, data_version). "
    "Open and verify the cited spans yourself with your own file tools."
)


class RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


class AtlasBackend:
    """The built-in Tier-0 Atlas path; Tier-1 adapters are selected at process startup."""

    kind = "tier0"

    def __init__(
        self, atlas: Any, *, sig_2hop: bool = False, hybrid_bm25: bool = False, folder_diversity: bool = False,
    ) -> None:
        self.atlas = atlas
        self.sig_2hop = sig_2hop
        self.hybrid_bm25 = hybrid_bm25
        self.folder_diversity = folder_diversity
        self.name = "tier0_signature" if sig_2hop else "tier0_structural"

    def orient(self, query: str, *, k: int, hop2_quota: int, max_per_source: int) -> tuple[Any, Mapping[str, Any]]:
        result = self.atlas.orient(
            query, k=k, sig_2hop=self.sig_2hop, hop2_quota=hop2_quota, max_per_source=max_per_source,
            hybrid_bm25=self.hybrid_bm25, folder_diversity=self.folder_diversity,
        )
        return result, {}


_TIER1_RECEIPT_FIELDS = {
    "actual_backend", "source_manifest_id", "pin_identity", "admitted_items", "used_items",
    "reader_invocations", "status", "fallback", "raw_source_reads", "latent_steps", "memory_budget",
}


def _validate_tier1_backend(backend: Any) -> None:
    if getattr(backend, "kind", None) != "tier1":
        raise ValueError("backend factory must return an object with kind='tier1'")
    if not isinstance(getattr(backend, "name", None), str) or not backend.name.strip():
        raise ValueError("Tier-1 backend must expose a non-empty name")
    if not callable(getattr(backend, "orient", None)):
        raise ValueError("Tier-1 backend must expose orient(query, *, k, hop2_quota, max_per_source)")


def _load_backend_factory(spec: str) -> Any:
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("backend factory must use module:callable syntax")
    factory = getattr(importlib.import_module(module_name), attribute, None)
    if not callable(factory):
        raise ValueError(f"backend factory {spec!r} is not callable")
    return factory


def folder_counts(source_ids: Any, top: int = TOP_FOLDERS) -> dict[str, int]:
    """Top-level folder -> file count, derived purely from persisted source_id strings."""
    c = Counter(s.split("/", 1)[0] if "/" in s else "." for s in source_ids)
    return dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:top])


def _orient_ms(funnel: Any, elapsed_ms: float) -> float:
    """Backend-reported route_ms when a finite non-negative number, else the measured wall time."""
    v = funnel.get("route_ms") if isinstance(funnel, Mapping) else None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        try:
            fv = float(v)
        except OverflowError:
            fv = float("nan")
        if math.isfinite(fv) and fv >= 0.0:
            return fv
    return float(elapsed_ms)


class OrientServer:
    def __init__(
        self,
        atlas: Any,
        default_k: int = 10,
        sig_2hop: bool = False,
        *,
        backend: Any | None = None,
        receipt_path: str | Path | None = None,
        run_id: str | None = None,
        hybrid_bm25: bool = False,
        folder_diversity: bool = False,
    ) -> None:
        self.atlas, self.default_k, self.sig_2hop = atlas, default_k, sig_2hop
        self.backend = backend if backend is not None else AtlasBackend(
            atlas, sig_2hop=sig_2hop, hybrid_bm25=hybrid_bm25, folder_diversity=folder_diversity,
        )
        self.receipt_path = Path(receipt_path) if receipt_path is not None else None
        self.run_id = run_id or (str(uuid.uuid4()) if self.receipt_path is not None else None)
        if getattr(self.backend, "kind", None) == "tier1":
            _validate_tier1_backend(self.backend)
            if self.receipt_path is None or not self.run_id:
                raise ValueError("Tier-1 mode requires an out-of-prompt receipt path and run_id")
        self._call_index = 0
        self._run_totals = {
            "calls": 0, "admitted_item_ids": set(), "used_item_ids": set(), "reader_invocations": 0,
            "partial_calls": 0, "no_memory_calls": 0, "fallback_calls": 0,
            "raw_source_reads": 0, "latent_steps": 0,
        }
        self._restore_run_receipts()
        snap = atlas.snapshot
        self.folders = folder_counts(sid for sid, u in snap.source_to_units.items() if u)

    def _restore_run_receipts(self) -> None:
        """Resume this question's aggregate after a server restart; reject a torn JSONL log."""
        if self.receipt_path is None or not self.receipt_path.exists() or not self.run_id:
            return
        with self.receipt_path.open("r", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid receipt JSON at {self.receipt_path}:{line_no}") from exc
                if not isinstance(record, dict) or record.get("run_id") != self.run_id:
                    continue
                if record.get("schema_version") != 1:
                    raise ValueError(f"unsupported receipt schema for run {self.run_id!r} at line {line_no}")
                index = record.get("call_index")
                if isinstance(index, bool) or not isinstance(index, int) or index < 1:
                    raise ValueError(f"invalid call_index for run {self.run_id!r} at line {line_no}")
                self._call_index = max(self._call_index, index)
                admitted = record.get("admitted_items", [])
                used = record.get("used_items", [])
                if (
                    not isinstance(admitted, list) or not isinstance(used, list)
                    or any(not isinstance(item, (str, int)) or isinstance(item, bool) for item in admitted + used)
                ):
                    raise ValueError(f"invalid item lists for run {self.run_id!r} at line {line_no}")
                for key in ("reader_invocations", "raw_source_reads", "latent_steps"):
                    value = record.get(key, 0)
                    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                        raise ValueError(f"invalid {key} for run {self.run_id!r} at line {line_no}")
                self._run_totals["calls"] += 1
                self._run_totals["admitted_item_ids"].update(admitted)
                self._run_totals["used_item_ids"].update(used)
                self._run_totals["reader_invocations"] += int(record.get("reader_invocations", 0))
                self._run_totals["partial_calls"] += int(bool(record.get("partial", False)))
                self._run_totals["no_memory_calls"] += int(record.get("memory_status") == "no_memory")
                self._run_totals["fallback_calls"] += int(bool(record.get("fallback", False)))
                self._run_totals["raw_source_reads"] += int(record.get("raw_source_reads", 0))
                self._run_totals["latent_steps"] += int(record.get("latent_steps", 0))

    def _tier1_receipt(self, value: Any) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise ValueError("Tier-1 backend did not return a receipt mapping")
        missing = sorted(_TIER1_RECEIPT_FIELDS - set(value))
        if missing:
            raise ValueError(f"Tier-1 receipt is missing fields: {', '.join(missing)}")
        receipt = {key: value[key] for key in _TIER1_RECEIPT_FIELDS}
        for key in ("actual_backend", "source_manifest_id", "pin_identity", "status"):
            if not isinstance(receipt[key], str) or not receipt[key].strip():
                raise ValueError(f"Tier-1 receipt {key} must be a non-empty string")
        for key in ("admitted_items", "used_items"):
            if not isinstance(receipt[key], (list, tuple)) or any(
                not isinstance(item, (str, int)) or isinstance(item, bool) for item in receipt[key]
            ):
                raise ValueError(f"Tier-1 receipt {key} must be a list of string/integer item IDs")
            receipt[key] = list(receipt[key])
        if not set(receipt["used_items"]).issubset(set(receipt["admitted_items"])):
            raise ValueError("Tier-1 receipt used_items must be a subset of admitted_items")
        for key in ("reader_invocations", "raw_source_reads", "latent_steps"):
            if isinstance(receipt[key], bool) or not isinstance(receipt[key], int) or receipt[key] < 0:
                raise ValueError(f"Tier-1 receipt {key} must be a non-negative integer")
        if not isinstance(receipt["fallback"], bool):
            raise ValueError("Tier-1 receipt fallback must be a boolean")
        try:
            if receipt["memory_budget"] is None:
                raise ValueError("missing budget")
            json.dumps(receipt["memory_budget"], allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Tier-1 receipt memory_budget must be JSON serializable and finite") from exc
        return receipt

    def _write_receipt(self, query: str, result: Any, *, memory_status: str, partial: bool,
                       tier1_receipt: Mapping[str, Any] | None, native_success: bool) -> None:
        self._call_index += 1
        if self.receipt_path is None:
            return
        admitted = list(tier1_receipt["admitted_items"]) if tier1_receipt else []
        used = list(tier1_receipt["used_items"]) if tier1_receipt else []
        self._run_totals["calls"] += 1
        self._run_totals["admitted_item_ids"].update(admitted)
        self._run_totals["used_item_ids"].update(used)
        self._run_totals["reader_invocations"] += int(tier1_receipt["reader_invocations"]) if tier1_receipt else 0
        self._run_totals["partial_calls"] += int(partial)
        self._run_totals["no_memory_calls"] += int(memory_status == "no_memory")
        self._run_totals["fallback_calls"] += int(bool(tier1_receipt and tier1_receipt["fallback"]))
        self._run_totals["raw_source_reads"] += int(tier1_receipt["raw_source_reads"]) if tier1_receipt else 0
        self._run_totals["latent_steps"] += int(tier1_receipt["latent_steps"]) if tier1_receipt else 0
        d = result.to_dict()
        record = {
            "schema_version": 1,
            "run_id": self.run_id,
            "call_index": self._call_index,
            "query_sha256": hashlib.sha256(query.encode("utf-8", "replace")).hexdigest(),
            "requested_backend": getattr(self.backend, "name", "tier0"),
            "actual_backend": tier1_receipt["actual_backend"]
                if tier1_receipt else getattr(self.backend, "name", "tier0"),
            "source_manifest_id": tier1_receipt.get("source_manifest_id") if tier1_receipt else None,
            "pin_identity": tier1_receipt.get("pin_identity") if tier1_receipt else
                f"epoch:{d['epoch_id']}:data:{d['data_version']}",
            "admitted_items": admitted,
            "used_items": used,
            "reader_invocations": tier1_receipt["reader_invocations"] if tier1_receipt else 0,
            "memory_status": memory_status,
            "native_memory_success": native_success,
            "partial": partial,
            "fallback": tier1_receipt["fallback"] if tier1_receipt else False,
            "raw_source_reads": tier1_receipt["raw_source_reads"] if tier1_receipt else 0,
            "latent_steps": tier1_receipt["latent_steps"] if tier1_receipt else 0,
            "memory_budget": tier1_receipt["memory_budget"] if tier1_receipt else None,
            "run_totals": {
                "calls": self._run_totals["calls"],
                "unique_admitted_items": len(self._run_totals["admitted_item_ids"]),
                "unique_used_items": len(self._run_totals["used_item_ids"]),
                "reader_invocations": self._run_totals["reader_invocations"],
                "partial_calls": self._run_totals["partial_calls"],
                "no_memory_calls": self._run_totals["no_memory_calls"],
                "fallback_calls": self._run_totals["fallback_calls"],
                "raw_source_reads": self._run_totals["raw_source_reads"],
                "latent_steps": self._run_totals["latent_steps"],
            },
        }
        self.receipt_path.parent.mkdir(parents=True, exist_ok=True)
        with self.receipt_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n")

    def call_orient(self, args: Any) -> dict[str, Any]:
        if not isinstance(args, dict):
            raise RpcError(-32602, "arguments must be an object")
        q, k = args.get("query"), args.get("k", self.default_k)
        if not isinstance(q, str) or not q.strip():
            raise RpcError(-32602, "query must be a non-empty string")
        q = q.strip()
        if len(q) > MAX_QUERY_CHARS:
            raise RpcError(-32602, f"query exceeds {MAX_QUERY_CHARS} chars")
        if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
            raise RpcError(-32602, f"k must be an integer in [1, {MAX_K}]")
        t0 = time.perf_counter()
        call = self.backend.orient(q, k=k, hop2_quota=min(3, k), max_per_source=2)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not isinstance(call, tuple) or len(call) != 2:
            raise ValueError("backend orient() must return (orientation_result, receipt_mapping)")
        res, raw_receipt = call
        d = res.to_dict()
        funnel = d.get("funnel") or {}
        result_partial = bool(d.get("partial", getattr(res, "partial", False)))
        is_tier1 = getattr(self.backend, "kind", None) == "tier1"
        tier1_receipt = self._tier1_receipt(raw_receipt) if is_tier1 else None
        tier1_memory_status = "not_configured"
        native_success = False
        if tier1_receipt is not None:
            tier1_memory_status = tier1_receipt["status"]
            if not tier1_receipt["used_items"] and tier1_memory_status == "ok":
                tier1_memory_status = "no_memory"
            elif tier1_receipt["used_items"] and tier1_receipt["reader_invocations"] == 0:
                tier1_memory_status = "reader_not_invoked"
            if result_partial and tier1_memory_status == "ok":
                tier1_memory_status = "partial_memory"
            if tier1_receipt["fallback"] and tier1_memory_status == "ok":
                tier1_memory_status = "fallback"
            if tier1_receipt["raw_source_reads"] > 0:
                tier1_memory_status = "raw_source_read_violation"
            native_success = bool(
                tier1_receipt["used_items"] and tier1_receipt["reader_invocations"] > 0
                and not tier1_receipt["fallback"] and tier1_receipt["raw_source_reads"] == 0
                and tier1_memory_status == "ok" and not result_partial
            )
        partial = result_partial or tier1_memory_status in (
            "partial_memory", "no_memory", "reader_not_invoked", "fallback", "unavailable", "error",
            "raw_source_read_violation",
        )
        self._write_receipt(q, res, memory_status=tier1_memory_status, partial=partial,
                            tier1_receipt=tier1_receipt, native_success=native_success)
        payload = {
            "orientation_text": d["orientation_text"], "epoch_id": d["epoch_id"],
            "data_version": d["data_version"], "n_active_units": int(self.atlas.snapshot._n_active),
            "folder_counts": self.folders, "pointers": d["pointers"], "pointer_roles": d["pointer_roles"],
            "pointer_scores": d["pointer_scores"], "orient_ms": _orient_ms(funnel, elapsed_ms),
            "partial": partial, "tier1_memory_status": tier1_memory_status,
        }
        lines = [d["orientation_text"], f"epoch={d['epoch_id']} data_version={d['data_version']} "
                 f"folders={json.dumps(self.folders)}"]
        for p, role, sc in zip(d["pointers"], d["pointer_roles"], d["pointer_scores"]):
            lines.append(f"[{role}] {sc:.3f} {p['source_id']}:L{p['line_start']}-L{p['line_end']} "
                         f"bytes=[{p['byte_start']}:{p['byte_end']}] sha256={p['sha256']}")
        lines.append(f"tier1_memory_status={tier1_memory_status} partial={str(partial).lower()}")
        return {"content": [{"type": "text", "text": "\n".join(lines)}], "structuredContent": payload,
                "isError": False}

    def handle(self, msg: Any) -> dict[str, Any] | None:
        invalid = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
        if (not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str)):
            return invalid
        if "id" not in msg:
            return None  # notification (e.g. notifications/initialized): never answered
        rid = msg["id"]
        if isinstance(rid, bool) or not isinstance(rid, (str, int)):
            return invalid
        mid, method, params = rid, msg["method"], msg.get("params") or {}
        try:
            if method == "initialize":
                want = params.get("protocolVersion") if isinstance(params, dict) else None
                result: dict[str, Any] = {
                    "protocolVersion": want if want in PROTOCOLS else PROTOCOLS[0],
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "atlas-orient", "version": "1.0"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": [{"name": TOOL, "description": DESCRIPTION, "inputSchema": SCHEMA}]}
            elif method == "tools/call":
                if not isinstance(params, dict) or params.get("name") != TOOL:
                    raise RpcError(-32601, f"Tool not found: {params.get('name') if isinstance(params, dict) else None}")
                try:
                    result = self.call_orient(params.get("arguments", {}))
                except RpcError:
                    raise
                except Exception as exc:  # tool-execution failure, not a protocol error
                    result = {"content": [{"type": "text", "text": f"atlas_orient failed: {exc}"}], "isError": True}
            else:
                raise RpcError(-32601, f"Method not found: {method}")
            return {"jsonrpc": "2.0", "id": mid, "result": result}
        except RpcError as e:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": e.code, "message": e.message}}


def serve(server: OrientServer, stdin: Any, out: Any) -> None:
    for raw in stdin:
        line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
        if not line:
            continue
        try:
            reply = server.handle(json.loads(line))
        except (json.JSONDecodeError, ValueError):
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        if reply is not None:
            try:
                text = json.dumps(reply, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
            except ValueError:  # NaN/inf in a result: report instead of crashing the server
                text = json.dumps({"jsonrpc": "2.0", "id": reply.get("id"), "error": {
                    "code": -32603, "message": "Internal error: non-finite value in result"}})
            out.write(text + "\n")
            out.flush()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m atlas.mcp_orient", description=__doc__)
    ap.add_argument("--index", required=True)
    ap.add_argument("--encoder", default="auto", choices=("auto", "bge", "nomic", "qwen", "hashing", "hash"))
    ap.add_argument("--default-k", type=int, default=10)
    ap.add_argument("--sig-2hop", action="store_true")
    ap.add_argument("--hybrid-bm25", action="store_true", help="RRF-fuse snapshot binary BM25 (Tier-0 only)")
    ap.add_argument("--folder-diversity", action="store_true", help="reserve one slot per top-level folder (Tier-0 only)")
    ap.add_argument("--backend-factory", help="trusted local Tier-1 adapter factory as module:callable")
    ap.add_argument("--receipt-log", help="out-of-prompt JSONL receipt path (required for Tier-1)")
    ap.add_argument("--run-id", help="question/run identifier used to aggregate multiple tool calls")
    args = ap.parse_args(argv)
    if not 1 <= args.default_k <= MAX_K:
        ap.error(f"--default-k must be in [1, {MAX_K}]")
    if args.backend_factory and args.sig_2hop:
        ap.error("--backend-factory and --sig-2hop select different startup backends")
    if args.backend_factory and (args.hybrid_bm25 or args.folder_diversity):
        ap.error("--hybrid-bm25/--folder-diversity apply to the built-in Tier-0 backend only")
    if bool(args.receipt_log) != bool(args.run_id):
        ap.error("--receipt-log and --run-id must be supplied together")
    if args.backend_factory and not args.receipt_log:
        ap.error("Tier-1 backend mode requires --receipt-log and --run-id")
    proto_fd = os.dup(1)  # private protocol channel; fd 1 / sys.stdout now belong to stderr
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    out = os.fdopen(proto_fd, "w", encoding="utf-8", newline="\n")
    from .__main__ import verify_snapshot_encoder
    from .cli import _encoder
    from .engine import Atlas

    index = Path(args.index).resolve()
    if not (index / "manifest.json").exists():
        raise SystemExit(f"No atlas at {index}")
    enc = _encoder(index, "hashing" if args.encoder == "hash" else args.encoder)
    atlas = Atlas.load(index, enc)
    try:
        verify_snapshot_encoder(atlas.snapshot, enc)
    except ValueError as exc:
        raise SystemExit(f"Encoder/snapshot mismatch: {exc} (fail-closed)") from exc
    backend = None
    receipt_path = Path(args.receipt_log).resolve() if args.receipt_log else None
    if receipt_path is not None and receipt_path.is_relative_to(index):
        ap.error("--receipt-log must be outside the Atlas snapshot directory")
    if args.backend_factory:
        try:
            factory = _load_backend_factory(args.backend_factory)
            backend = factory(atlas=atlas, index=index, encoder=enc)
            _validate_tier1_backend(backend)
        except Exception as exc:
            raise SystemExit(f"Could not initialize Tier-1 backend: {exc}") from exc
    server = OrientServer(
        atlas, args.default_k, args.sig_2hop, backend=backend,
        receipt_path=receipt_path, run_id=args.run_id,
        hybrid_bm25=args.hybrid_bm25, folder_diversity=args.folder_diversity,
    )
    serve(server, sys.stdin.buffer, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
