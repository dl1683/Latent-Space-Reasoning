"""Stdio MCP server exposing ONE tool, `atlas_orient`, over one trusted local Atlas snapshot.

  python -B -P -m atlas.mcp_orient --index <atlas_dir> [--encoder auto] [--default-k 10] [--sig-2hop]

Stdlib-only JSON-RPC 2.0 over newline-delimited UTF-8. The protocol owns a private dup of the
original stdout; fd 1 / sys.stdout are pointed at stderr for the whole process so library
warnings can never corrupt the stream. Zero raw corpus reads, no open/read tool, snapshot is
never mutated: the calling harness opens raw files itself with its own tools.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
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


def folder_counts(source_ids: Any, top: int = TOP_FOLDERS) -> dict[str, int]:
    """Top-level folder -> file count, derived purely from persisted source_id strings."""
    c = Counter(s.split("/", 1)[0] if "/" in s else "." for s in source_ids)
    return dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:top])


class OrientServer:
    def __init__(self, atlas: Any, default_k: int = 10, sig_2hop: bool = False) -> None:
        self.atlas, self.default_k, self.sig_2hop = atlas, default_k, sig_2hop
        snap = atlas.snapshot
        self.folders = folder_counts(sid for sid, u in snap.source_to_units.items() if u)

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
        res = self.atlas.orient(q, k=k, sig_2hop=self.sig_2hop, hop2_quota=min(3, k), max_per_source=2)
        d = res.to_dict()
        payload = {
            "orientation_text": d["orientation_text"], "epoch_id": d["epoch_id"],
            "data_version": d["data_version"], "n_active_units": int(self.atlas.snapshot._n_active),
            "folder_counts": self.folders, "pointers": d["pointers"], "pointer_roles": d["pointer_roles"],
            "pointer_scores": d["pointer_scores"], "orient_ms": d["funnel"].get("elapsed_ms"),
        }
        lines = [d["orientation_text"], f"epoch={d['epoch_id']} data_version={d['data_version']} "
                 f"folders={json.dumps(self.folders)}"]
        for p, role, sc in zip(d["pointers"], d["pointer_roles"], d["pointer_scores"]):
            lines.append(f"[{role}] {sc:.3f} {p['source_id']}:L{p['line_start']}-L{p['line_end']} "
                         f"bytes=[{p['byte_start']}:{p['byte_end']}] sha256={p['sha256']}")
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
    ap.add_argument("--encoder", default="auto", choices=("auto", "bge", "nomic", "hashing", "hash"))
    ap.add_argument("--default-k", type=int, default=10)
    ap.add_argument("--sig-2hop", action="store_true")
    args = ap.parse_args(argv)
    if not 1 <= args.default_k <= MAX_K:
        ap.error(f"--default-k must be in [1, {MAX_K}]")
    proto_fd = os.dup(1)  # private protocol channel; fd 1 / sys.stdout now belong to stderr
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    out = os.fdopen(proto_fd, "w", encoding="utf-8", newline="\n")
    from .cli import _encoder
    from .engine import Atlas

    index = Path(args.index).resolve()
    if not (index / "manifest.json").exists():
        raise SystemExit(f"No atlas at {index}")
    enc = _encoder(index, "hashing" if args.encoder == "hash" else args.encoder)
    server = OrientServer(Atlas.load(index, enc), args.default_k, args.sig_2hop)
    serve(server, sys.stdin.buffer, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
