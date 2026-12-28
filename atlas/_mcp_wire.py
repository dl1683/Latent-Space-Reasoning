"""The JSON-RPC line transport shared by the MCP servers: frames, loopback handshake, and the stdio pump.

Standard library only. It must never import `atlas` or a third-party package: the stdio proxies load it, and
`mcp_orient.py` loads it by path when it is run as a plain script.
"""
from __future__ import annotations

import contextlib
import hmac
import json
import os
import socket
import socketserver
import sys
import threading
import time
from typing import Any

PROTOCOLS = ("2025-11-25", "2025-06-18")  # non-batching versions only
AUTH_TIMEOUT_S, MAX_FRAME_BYTES = 5.0, 1 << 20
MAX_CONNECTIONS = 16  # warm daemon: concurrent connections (incl. pre-auth); excess are closed at accept


class RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def _encode_frame(reply: Any) -> str:
    """The one serialization of an outgoing JSON-RPC frame (ASCII, so its length is its UTF-8 byte count)."""
    return json.dumps(reply, allow_nan=False, ensure_ascii=True, separators=(",", ":"))


def _reply_text(server: Any, raw: Any) -> str | None:
    """One newline-delimited JSON-RPC frame -> serialized reply (None for blanks/notifications)."""
    line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
    if not line:
        return None
    try:
        reply = server.handle(json.loads(line))
    except (json.JSONDecodeError, ValueError):
        reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
    if reply is None:
        return None
    try:
        return _encode_frame(reply)
    except ValueError:  # NaN/inf in a result: report instead of crashing the server
        return json.dumps({"jsonrpc": "2.0", "id": reply.get("id"), "error": {
            "code": -32603, "message": "Internal error: non-finite value in result"}})


def _read_line(sock: socket.socket, limit: int, deadline: float) -> bytes | None:
    """Byte-wise bounded line read (never over-reads past the newline); None on EOF/overflow/timeout."""
    buf = bytearray()
    while len(buf) < limit:
        left = deadline - time.monotonic()
        if left <= 0:
            return None
        sock.settimeout(left)
        try:
            ch = sock.recv(1)
        except OSError:
            return None
        if not ch:
            return None
        if ch == b"\n":
            return bytes(buf)
        buf += ch
    return None


def read_hello(conn: socket.socket, token: bytes) -> dict[str, Any] | None:
    """A new connection's first line if it carries `token`. Otherwise the peer is told so, and no RPC frame is read."""
    line = _read_line(conn, 512, time.monotonic() + AUTH_TIMEOUT_S)
    try:
        hello = json.loads(line) if line is not None else None
        got = hello.get("auth")
    except (ValueError, AttributeError):
        got = None
    if isinstance(got, str) and hmac.compare_digest(got.encode("utf-8"), token):
        return hello
    with contextlib.suppress(OSError):
        conn.sendall(b'{"auth":"denied"}\n')
    return None


def serve_frames(conn: socket.socket, session: Any, gate: Any = contextlib.nullcontext()) -> None:
    """Answer newline-delimited frames, each under `gate`, until the peer closes, stalls or sends an oversized one."""
    with conn.makefile("rb") as rfile:
        while True:
            try:
                raw = rfile.readline(MAX_FRAME_BYTES + 1)
            except OSError:  # idle timeout / reset
                return
            if not raw or len(raw) > MAX_FRAME_BYTES:
                return
            with gate:
                text = _reply_text(session, raw)
                if text is not None:
                    try:
                        conn.sendall(text.encode("utf-8") + b"\n")
                    except OSError:
                        return


def pump_stdio(sock: socket.socket, out: Any) -> int:
    """Copy stdin to an authenticated connection and its replies to `out` until the server ends the session.
    End of stdin closes only this connection."""
    sock.settimeout(None)

    def pump_in() -> None:
        try:
            while True:
                chunk = os.read(0, 65536)
                if not chunk:
                    break
                sock.sendall(chunk)
        except OSError:
            pass
        try:
            sock.shutdown(socket.SHUT_WR)  # clean half-close: daemon drains and ends the session
        except OSError:
            pass

    threading.Thread(target=pump_in, daemon=True).start()
    try:
        while True:
            data = sock.recv(65536)
            if not data:
                break
            out.write(data)
            out.flush()
    except OSError:
        pass
    finally:
        sock.close()
    return 0


class LoopbackServer(socketserver.ThreadingTCPServer):
    """One thread per loopback connection, at most `MAX_CONNECTIONS` of them; bound to an exclusive port."""

    allow_reuse_address = False
    daemon_threads = True

    def __init__(self, port: int, handler: Any) -> None:
        super().__init__(("127.0.0.1", port), handler, bind_and_activate=False)
        self.slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows: no port sharing/hijack
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self.slots.acquire(blocking=False):  # saturated: close before any thread is spawned
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        print(f"connection error from {client_address}", file=sys.stderr)
