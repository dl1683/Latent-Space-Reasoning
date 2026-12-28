"""The shared MCP transport: one set of objects, standard library only, and safe at its edges."""
from __future__ import annotations

import contextlib, json, os, socket, socketserver, subprocess, sys, threading
from pathlib import Path

import pytest

from atlas import _mcp_wire, mcp_orient

HOME = Path(_mcp_wire.__file__).resolve().parent
SYMBOLS = ("PROTOCOLS AUTH_TIMEOUT_S MAX_FRAME_BYTES MAX_CONNECTIONS RpcError _encode_frame _reply_text _read_line "
           "read_hello serve_frames pump_stdio LoopbackServer").split()
PING = b'{"jsonrpc":"2.0","id":1,"method":"ping"}\n'


def run(*args, **kwargs):
    return subprocess.run([sys.executable, "-B", "-P", *map(str, args)], capture_output=True, timeout=60, **kwargs)


class Echo:
    def handle(self, msg):
        return {"jsonrpc": "2.0", "id": msg["id"], "result": {}}


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        if _mcp_wire.read_hello(self.request, b"secret") is not None:
            self.request.sendall(b'{"auth":"ok"}\n')
            _mcp_wire.serve_frames(self.request, Echo())


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(_mcp_wire, "MAX_CONNECTIONS", 1)
    with _mcp_wire.LoopbackServer(0, Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield server
        server.shutdown()


def test_old_names_are_the_same_objects():
    assert all(getattr(mcp_orient, name) is getattr(_mcp_wire, name) for name in SYMBOLS)


def test_wire_and_standalone_script_load_only_the_standard_library(tmp_path):
    for name in ("_mcp_wire.py", "mcp_orient.py"):
        code = ("import runpy, sys; before = set(sys.modules); runpy.run_path(sys.argv[1], run_name='wire'); "
                "print({m.split('.')[0] for m in set(sys.modules) - before} - sys.stdlib_module_names - {'_mcp_wire'})")
        done = run("-c", code, HOME / name, cwd=tmp_path)
        assert (done.returncode, done.stdout.strip()) == (0, b"set()"), done.stderr
    done = run(HOME / "mcp_orient.py", "--help", cwd=tmp_path)
    assert done.returncode == 0 and b"--index" in done.stdout, done.stderr


@pytest.mark.parametrize("sent, reply", [
    (b'{"auth":"wrong"}\n', b'{"auth":"denied"}\n'),
    (b'{"auth":"secret"}\n' + b"x" * (_mcp_wire.MAX_FRAME_BYTES + 1), b'{"auth":"ok"}\n')], ids=["token", "frame"])
def test_bad_token_and_oversized_frame_end_the_connection(server, sent, reply):
    with socket.create_connection(server.server_address, timeout=10) as conn, conn.makefile("rb") as replies:
        conn.sendall(sent)
        assert (replies.readline(), replies.readline()) == (reply, b"")


def test_saturation_then_stdio_half_close_through_the_standalone_proxy(server, tmp_path):
    with socket.create_connection(server.server_address, timeout=10) as held, held.makefile("rb") as replies:
        held.sendall(b'{"auth":"secret"}\n')
        assert replies.readline() == b'{"auth":"ok"}\n'
        with socket.create_connection(server.server_address, timeout=10) as extra, contextlib.suppress(ConnectionError):
            assert extra.recv(1) == b""  # closed at accept, without a handshake
        held.sendall(PING)
        assert json.loads(replies.readline())["id"] == 1
        held.shutdown(socket.SHUT_WR)
        assert replies.readline() == b""
    assert server.slots.acquire(timeout=10)  # the ended session gave its place back
    server.slots.release()
    address = f"127.0.0.1:{server.server_address[1]}"
    done = run(HOME / "mcp_orient.py", "--connect-tcp", address, input=PING, cwd=tmp_path,
               env={**os.environ, "ATLAS_MCP_TOKEN": "secret"})
    assert done.returncode == 0 and json.loads(done.stdout)["id"] == 1, done.stderr
