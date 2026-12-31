"""The living index as an agent meets it: real background processes, reached through the real `atlas mcp` proxy."""
import contextlib
import dataclasses
import gc
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import types

import fitz
import numpy as np
import pytest

from atlas import _mcp_wire, chunk, entrypoint, extract, mcp_living, snapshot
from atlas.daemon import Daemon
from atlas.embed import HashingEncoder
from atlas.engine import Atlas
from atlas.mcp_living import connect_daemon, parse_place, read_descriptor
from atlas.snapshot import AtlasSnapshot

REPO = Path(__file__).resolve().parents[2]
ENV = {**os.environ, "PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": "-1", "PYTHONUTF8": "1"}
LONG = "Quarterly retention review covers seven regions and nineteen vendors this year."  # over 60 characters
SECRET = "AKIAIOSFODNN7EXAMPLE"
PATIENCE_S = 60.0  # a loaded machine is slow, not wrong
QUICK = ("--poll-s", "0.2")
SHOP = {
    "README.md": "# Shop\n\nRefunds take five days.\n",
    "docs/policy.txt": "The office closes at six. Refunds take seven days.\n",
    "src/net.py": "def retry_backoff(attempt):\n    return 2 ** attempt\n",
}


def put(root, files):
    for rel, data in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode())


def atlas_cli(*args):
    return subprocess.run([sys.executable, "-B", "-m", "atlas.entrypoint", *map(str, args)], env=ENV, cwd=REPO,
                          capture_output=True, text=True, encoding="utf-8", timeout=180)


def until(check, what):
    deadline = time.monotonic() + PATIENCE_S
    while not (found := check()):
        assert time.monotonic() < deadline, f"timed out waiting until {what}"
        time.sleep(0.05)
    return found


def alive(pid):
    if os.name == "nt":
        shown = subprocess.run(["tasklist", "/fi", f"PID eq {pid}", "/nh"], capture_output=True, text=True).stdout
        return str(pid) in shown
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, 0)
        return True
    return False


class Agent:
    """An MCP client talking to `atlas mcp` over stdio. `transcript` keeps every byte it was ever shown."""

    def __init__(self, root):
        self.process = subprocess.Popen(
            [sys.executable, "-B", "-m", "atlas.entrypoint", "mcp", str(root)], env=ENV, cwd=REPO,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.lines, self.transcript, self.last_id = queue.Queue(), b"", 0
        threading.Thread(target=self._read, daemon=True).start()
        self.hello = self.request("initialize", protocolVersion="2025-06-18", capabilities={},
                                  clientInfo={"name": "test", "version": "0"})
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(b"")

    def send(self, message):
        self.process.stdin.write(json.dumps(message).encode() + b"\n")
        self.process.stdin.flush()

    def request(self, method, **params):
        self.last_id += 1
        self.send({"jsonrpc": "2.0", "id": self.last_id, "method": method, "params": params})
        line = self.lines.get(timeout=PATIENCE_S)
        assert line, f"the proxy ended: {self.process.stderr.read().decode()}"
        self.transcript += line
        self.last_frame, reply = line, json.loads(line)
        assert reply["id"] == self.last_id
        return reply["result"]

    def __call__(self, tool, **arguments):
        """The tool's JSON answer; `isError` must agree with whether that answer is an error."""
        result = self.request("tools/call", name=tool, arguments=arguments)
        answer = json.loads(result["content"][0]["text"])
        assert result["isError"] == ("error" in answer)
        return answer

    def map(self, query="", **more):
        """`atlas_map`, once the index is ready, holds still for one call and is not about to be replaced by the ONNX one."""
        passing = ("index_not_ready", "stale_generation")
        return until(lambda: (a := self("atlas_map", query=query, **more)).get("error") not in passing
                     and a.get("watch_state", {}).get("state") != "enriching" and a, "indexed")

    def pointer(self, source_id, query):
        """The ptr_id of the best span of one file, or None if the file is not found."""
        hits = {h["source_id"]: h for h in self.map(query, k=20)["hits"]}
        return hits[source_id]["spans"][0]["ptr_id"] if source_id in hits else None

    def next_generation(self, cursor):
        return until(lambda: (now := self.map()["gen_cursor"]) != cursor and now, "the daemon indexed the change")

    def close(self):
        self.process.stdin.close()
        return self.process.wait(30)


@pytest.fixture
def shop(tmp_path):
    root = tmp_path / "shop"
    put(root, SHOP)
    yield root
    stop_for_sure(root)


@pytest.fixture
def agent(shop):
    """An agent on a running shop whose files are checked five times a second."""
    assert atlas_cli("start", shop, *QUICK).returncode == 0
    client = Agent(shop)
    yield client
    client.close()


def stop_for_sure(root):
    descriptor = read_descriptor(root / ".atlas")
    atlas_cli("stop", root)
    if descriptor and descriptor["pid"] != os.getpid() and alive(descriptor["pid"]):  # `stop` had its chance; never end pytest itself
        with contextlib.suppress(OSError):
            os.kill(descriptor["pid"], signal.SIGTERM)


# ---------------------------------------------------------------------- the proxy and the process


def test_the_proxy_modules_import_only_the_standard_library():
    probe = ("import sys, atlas.entrypoint, atlas.mcp_living, atlas.daemon\n"
             "heavy = {'numpy', 'scipy', 'torch', 'fitz', 'onnxruntime', 'atlas.engine', 'atlas.snapshot', 'atlas.chunk'}\n"
             "print(sorted(heavy & sys.modules.keys()))")
    shown = subprocess.run([sys.executable, "-B", "-c", probe], env=ENV, cwd=REPO, capture_output=True, text=True)
    assert shown.stdout.strip() == "[]", shown.stderr


def test_two_simultaneous_starts_share_one_daemon(shop):
    command = [sys.executable, "-B", "-m", "atlas.entrypoint", "start", str(shop)]
    starts = [subprocess.Popen(command, env=ENV, cwd=REPO, stdout=subprocess.PIPE, text=True) for _ in range(2)]
    shown = [p.communicate(timeout=120)[0] for p in starts]
    assert [p.returncode for p in starts] == [0, 0]
    pid = read_descriptor(shop / ".atlas")["pid"]
    assert all(f"process {pid})" in text for text in shown)
    foreground = atlas_cli("daemon", "--dir", shop)  # a third one finds the lock held
    assert foreground.returncode == 3 and "already serves" in foreground.stderr


def test_an_agent_completes_the_whole_mcp_conversation(shop):
    agent = Agent(shop)  # nothing was started by hand
    assert agent.hello["protocolVersion"] == "2025-06-18" and agent.hello["instructions"]
    tools = agent.request("tools/list")["tools"]
    assert [t["name"] for t in tools] == ["atlas_map", "atlas_open", "atlas_changes", "atlas_trace"]
    assert not any(word in json.dumps(tools) for word in ("oneOf", "anyOf", "allOf", "$ref"))

    overview = agent.map()
    assert overview["files"] == 3 and overview["landmarks"][0]["locator"].startswith("README.md:")
    found = agent.map("how long do refunds take")
    assert {h["source_id"] for h in found["hits"][:2]} == {"README.md", "docs/policy.txt"}
    assert all(len(s.get("preview", "")) <= 108 for h in found["hits"] for s in h["spans"])  # bounded previews, never whole passages

    opened = agent("atlas_open", pointer=agent.pointer("docs/policy.txt", "office closes"))
    assert opened["text"] == SHOP["docs/policy.txt"] and opened["verified"]
    assert opened["span_sha256"] == hashlib.sha256(opened["text"].encode()).hexdigest()
    assert agent("atlas_open", pointer=opened["ptr_id"], max_chars=10)["text"] == "The office"

    both = [agent.pointer(s, "refunds take days") for s in ("README.md", "docs/policy.txt")]
    summary = "Five days in one place, seven in the other"
    recorded = agent("atlas_trace", kind="conflict", pointers=both, summary=summary)
    assert recorded["status"] == "recorded"
    [conflict] = agent.map(view="conflicts")["conflicts"]
    assert (conflict["id"], conflict["label"], conflict["summary"]) == (recorded["record_id"], "CANDIDATE", summary)
    agent("atlas_trace", kind="note", pointers=both[:1], summary="Start here")
    assert agent.map(view="notes")["notes"][0]["label"] == "agent_note"
    assert agent("atlas_changes")["history_status"] == "ok"
    assert agent("atlas_open", pointer="nonsense")["error"] == "invalid_pointer"
    assert agent("atlas_map", k="many")["error"] == "invalid_arguments"
    assert agent.close() == 0


def test_the_daemon_outlives_the_agent_and_stops_when_asked(agent, shop):
    index = shop / ".atlas"
    descriptor = read_descriptor(index)
    assert agent.close() == 0
    status = atlas_cli("status", shop)
    assert status.returncode == 0 and f"process {descriptor['pid']})" in status.stdout
    assert "stopped" in atlas_cli("stop", shop).stdout
    assert not (index / "daemon.json").exists() and (index / "daemon.lock").exists()
    until(lambda: not alive(descriptor["pid"]), "the process has ended")
    assert atlas_cli("status", shop).returncode == 1


def test_stopping_succeeds_while_a_client_is_reading_the_descriptor(shop):
    with daemon_here(shop) as daemon:
        until(lambda: daemon.state == "watching", "it is indexed")
        reader = open(shop / ".atlas" / "daemon.json", "rb")  # Windows will not delete an open file
        threading.Timer(0.5, reader.close).start()
    assert not list((shop / ".atlas").glob("daemon.json*"))


def test_only_the_owner_can_read_the_token(agent, shop):
    path = shop / ".atlas" / "daemon.json"
    descriptor = json.loads(path.read_bytes())
    assert descriptor["schema"] == "atlas.daemon.v1" and len(bytes.fromhex(descriptor["bearer_token"])) == 32
    if os.name == "nt":
        shown = subprocess.run(["icacls", str(path)], capture_output=True, text=True).stdout
        assert shown.count(":(") == 1 and "(I)" not in shown  # one entry, nothing inherited
    else:
        assert path.stat().st_mode & 0o777 == 0o600
    with socket.create_connection(("127.0.0.1", descriptor["port"]), timeout=10) as sock:
        sock.sendall(b'{"auth":"' + b"0" * 64 + b'","op":"stop"}\n')
        assert json.loads(sock.makefile().readline()) == {"auth": "denied"}
    assert agent.map()["files"] == 3


def test_a_dead_daemon_is_replaced_by_the_next_command(agent, shop):
    index = shop / ".atlas"
    before = read_descriptor(index)
    pointer = agent.pointer("docs/policy.txt", "office closes")
    os.kill(before["pid"], signal.SIGTERM)  # no clean-up: the descriptor stays behind
    until(lambda: not alive(before["pid"]), "the process has ended")
    assert read_descriptor(index) == before
    successor = Agent(shop)
    after = read_descriptor(index)
    assert after["pid"] != before["pid"] and after["instance_id"] != before["instance_id"]
    successor.map()
    assert successor("atlas_open", pointer=pointer)["text"] == SHOP["docs/policy.txt"]  # same generation, same pointers
    successor.close()

    os.kill(after["pid"], signal.SIGTERM)
    until(lambda: not alive(after["pid"]), "the process has ended")
    assert atlas_cli("start", shop).returncode == 0
    assert read_descriptor(index)["instance_id"] != after["instance_id"]


def test_another_program_on_the_old_port_is_not_trusted(shop):
    assert atlas_cli("start", shop).returncode == 0
    index = shop / ".atlas"
    descriptor = read_descriptor(index)
    assert atlas_cli("stop", shop).returncode == 0
    with socket.create_server(("127.0.0.1", 0)) as impostor:
        def answer():
            with contextlib.suppress(OSError):
                while True:
                    conn, _ = impostor.accept()
                    conn.recv(4096)
                    conn.sendall(json.dumps({"auth": "ok", "instance_id": "guess", "corpus_root": str(shop),
                                             "index_dir": str(index), "status": {}}).encode() + b"\n")
        threading.Thread(target=answer, daemon=True).start()
        forged = {**descriptor, "port": impostor.getsockname()[1], "pid": os.getpid()}  # a live process, but not ours
        (index / "daemon.json").write_text(json.dumps(forged))
        agent = Agent(shop)
        assert agent.map()["files"] == 3
        assert read_descriptor(index)["port"] != forged["port"]
        agent.close()


# ---------------------------------------------------------------------- `atlas stop --expected-pid`: stops one known process or nothing


@pytest.fixture
def served(shop, monkeypatch):
    """A daemon in this process, its descriptor, and every authenticated first line it got, without the token."""
    lines, read = [], _mcp_wire.read_hello

    def listen(conn, token):
        if hello := read(conn, token):
            lines.append({k: v for k, v in hello.items() if k != "auth"})
        return hello

    monkeypatch.setattr("atlas.daemon.read_hello", listen)
    with daemon_here(shop) as daemon:
        until(lambda: daemon.state == "watching", "it is indexed")
        yield types.SimpleNamespace(daemon=daemon, root=shop, path=shop / ".atlas" / "daemon.json", lines=lines,
                                    descriptor=read_descriptor(shop / ".atlas"))


@contextlib.contextmanager
def forged(served, **changes):
    """The descriptor says something else for a while. A failed assertion must not leave it so: the daemon would not remove it."""
    served.path.write_text(json.dumps({**served.descriptor, **changes}))
    try:
        yield
    finally:
        served.path.write_text(json.dumps(served.descriptor))


def refused(served, capsys, pid, says):
    capsys.readouterr()
    assert entrypoint.main(["stop", str(served.root), "--expected-pid", str(pid)]) == 1
    out, err = capsys.readouterr()
    assert out == "" and says in err
    still_serving(served)


def still_serving(served):
    assert not served.daemon.stopping.is_set()
    served.path.write_text(json.dumps(served.descriptor))
    assert connect_daemon(parse_place("status", [str(served.root)])[0], "status")


@pytest.mark.parametrize("pid", ["0", "-5", "abc", "1.5", "", "99999999999"])
def test_an_expected_pid_must_be_a_positive_whole_number(served, capsys, pid):
    with pytest.raises(SystemExit) as end:
        entrypoint.main(["stop", str(served.root), "--expected-pid", pid])
    assert end.value.code == 2 and "--expected-pid" in capsys.readouterr().err
    assert served.lines == []
    still_serving(served)


def test_only_stop_takes_an_expected_pid(shop):
    for command in ("status", "start", "daemon", "mcp"):
        with pytest.raises(SystemExit):
            parse_place(command, [str(shop), "--expected-pid", "5"], options=command != "status")


@pytest.mark.parametrize("recorded, expected", [(os.getpid(), os.getpid() + 1), (None, os.getpid()), (True, 1),
                                                (str(os.getpid()), os.getpid())])
def test_a_descriptor_without_the_expected_pid_is_refused_before_any_request(served, capsys, recorded, expected):
    with forged(served, pid=recorded):
        refused(served, capsys, expected, "not stopped")
    assert [line["op"] for line in served.lines] == ["status"]


def test_an_expected_pid_needs_a_running_daemon(shop, capsys):
    assert entrypoint.main(["stop", str(shop), "--expected-pid", "5"]) == 1
    assert "not stopped" in capsys.readouterr().err


def test_a_daemon_that_is_not_the_expected_process_refuses(served, capsys):
    with forged(served, pid=os.getpid() + 1):
        refused(served, capsys, os.getpid() + 1, "is not the expected process")
    assert served.lines[0]["op"] == "stop_if"


def test_a_daemon_that_replaced_the_described_one_refuses(served, capsys):
    with forged(served, instance_id="00000000-0000-4000-8000-000000000000"):
        refused(served, capsys, os.getpid(), "did not confirm")
    with forged(served, bearer_token="0" * 64):  # as a real successor: a token of its own
        refused(served, capsys, os.getpid(), "did not confirm")


@pytest.mark.parametrize("reused", [("port",), ("port", "bearer_token")])
def test_a_daemon_that_takes_over_before_the_request_is_not_stopped(shop, capsys, monkeypatch, reused):
    """Two real daemons, one after the other, with the same process id. The second answers a request meant for the first."""
    read, heard, successors = _mcp_wire.read_hello, [], []
    before, after = contextlib.ExitStack(), contextlib.ExitStack()

    def listen(*args):
        hello = read(*args)
        heard.append(hello and hello["op"])
        return hello

    def take_over(place, op, doc, **asked):  # the descriptor of the first has been read, nothing has been sent
        before.close()
        successors.append(after.enter_context(daemon_here(shop)))
        until(lambda: successors[0].state == "watching", "the second is ready")
        successor = read_descriptor(place.index)
        assert successor["pid"] == doc["pid"] and successor["instance_id"] != doc["instance_id"]
        return connect_daemon(place, op, {**doc, **{k: successor[k] for k in reused}}, **asked)

    monkeypatch.setattr("atlas.daemon.read_hello", listen)
    monkeypatch.setattr("atlas.daemon.connect_daemon", take_over)
    with before, after:
        first = before.enter_context(daemon_here(shop))
        until(lambda: first.state == "watching", "the first is ready")
        assert entrypoint.main(["stop", str(shop), "--expected-pid", str(os.getpid())]) == 1
        out, err = capsys.readouterr()
        assert out == "" and "did not confirm that it is stopping" in err
        assert until(lambda: heard, "the second was asked") == ["stop_if" if "bearer_token" in reused else None]
        [second] = successors
        _, hello = connect_daemon(parse_place("status", [str(shop)])[0], "status")
        assert hello["instance_id"] == second.instance_id != first.instance_id and not second.stopping.is_set()


def test_a_dropped_reply_is_not_taken_for_a_stop(served, capsys, monkeypatch):
    read = sys.modules["atlas.daemon"].read_hello  # the one that keeps `served.lines`
    monkeypatch.setattr("atlas.daemon.read_hello", lambda *a: (h := read(*a)) and (None if h["op"] == "stop_if" else h))
    refused(served, capsys, os.getpid(), "did not confirm that it is stopping")
    assert [line["op"] for line in served.lines] == ["stop_if", "status"]


def test_the_descriptor_is_read_once_to_decide_and_ask(served, monkeypatch):
    """After that, only an accepted stop reads it again, to see the process end."""
    load, read, reads, when_asked = Path.read_bytes, _mcp_wire.read_hello, [], []

    def counted(path):
        if path.name == "daemon.json":
            reads.append(path)
        return load(path)

    def listen(*args):
        when_asked.append(len(reads))
        return read(*args)

    def stop(pid):
        reads.clear()
        return entrypoint.main(["stop", str(served.root), "--expected-pid", str(pid)])

    monkeypatch.setattr(Path, "read_bytes", counted)
    monkeypatch.setattr("atlas.daemon.read_hello", listen)
    assert (stop(os.getpid() + 1), len(reads), when_asked) == (1, 1, [])  # refused here
    with forged(served, pid=os.getpid() + 1):
        assert (stop(os.getpid() + 1), len(reads), when_asked) == (1, 1, [1])  # refused by the daemon
    assert (stop(os.getpid()), when_asked) == (0, [1, 1])  # accepted


def test_the_daemon_itself_checks_pid_and_instance(served):
    pid, instance = os.getpid(), served.daemon.instance_id
    for more in ({}, {"expected_pid": pid}, {"expected_instance_id": instance},
                 *({"expected_pid": p, "expected_instance_id": instance} for p in (pid + 1, str(pid), float(pid), True, None, [pid])),
                 *({"expected_pid": pid, "expected_instance_id": i} for i in ("other", "", None, 0, [instance]))):
        with socket.create_connection(("127.0.0.1", served.descriptor["port"]), timeout=10) as sock:
            sock.sendall(json.dumps({"auth": served.descriptor["bearer_token"], "op": "stop_if", **more}).encode() + b"\n")
            answer = json.loads(sock.makefile().readline())
        assert (answer["stop_if"], answer["error"]) == ("refused", "identity_mismatch"), more
        still_serving(served)


def test_an_older_daemon_that_does_not_know_the_conditional_stop_keeps_running(served, capsys, monkeypatch):
    read = _mcp_wire.read_hello
    monkeypatch.setattr("atlas.daemon.read_hello", lambda *a: (h := read(*a)) and {**h, "op": h["op"].replace("stop_if", "unknown")})
    refused(served, capsys, os.getpid(), "older version")


def test_the_expected_process_stops_and_is_waited_for(shop):
    assert atlas_cli("start", shop, *QUICK).returncode == 0
    pid = read_descriptor(shop / ".atlas")["pid"]
    other = atlas_cli("stop", shop, "--expected-pid", pid + 1)
    assert other.returncode == 1 and f"is {pid}, not {pid + 1}" in other.stderr and alive(pid)
    stopped = atlas_cli("stop", shop, "--expected-pid", pid)
    assert stopped.returncode == 0 and "stopped." in stopped.stdout
    assert not (shop / ".atlas" / "daemon.json").exists()
    until(lambda: not alive(pid), "the process has ended")


def test_the_expected_process_may_take_longer_than_the_wait(served, capsys, monkeypatch):
    naps = []
    with monkeypatch.context() as patch:  # undone even if this fails: the fixture has to stop the daemon
        patch.setattr(served.daemon, "stop", lambda: None)
        patch.setattr("atlas.daemon.time", types.SimpleNamespace(**{**vars(time), "sleep": naps.append}))
        assert entrypoint.main(["stop", str(served.root), "--expected-pid", str(os.getpid())]) == 1
        assert "still finishing" in capsys.readouterr().out and naps.count(0.1) == 600


def test_stop_without_an_expected_pid_is_unchanged(served, capsys):
    served.path.write_text(json.dumps({**served.descriptor, "pid": None}))  # never looked at
    assert entrypoint.main(["stop", str(served.root)]) == 0
    assert "stopped." in capsys.readouterr().out and served.lines == [{"op": "stop"}]
    assert entrypoint.main(["stop", str(served.root)]) == 0
    assert "not running" in capsys.readouterr().out


# ---------------------------------------------------------------------- changing files


def test_an_edit_retires_every_old_pointer_and_the_notes_on_it(agent, shop):
    before = agent.map()["gen_cursor"]
    policy, readme = agent.pointer("docs/policy.txt", "refunds"), agent.pointer("README.md", "refunds")
    note = agent("atlas_trace", kind="note", pointers=[policy], summary="Checked with support")["record_id"]
    kept = agent("atlas_trace", kind="note", pointers=[readme], summary="Still true")["record_id"]
    put(shop, {"docs/policy.txt": "The office closes at nine. Refunds take thirty days.\n", "docs/new.txt": "Gift cards.\n"})
    after = agent.next_generation(before)
    for answer in (agent("atlas_open", pointer=policy), agent("atlas_open", pointer=readme),
                   agent("atlas_trace", kind="confirmed", pointers=[readme])):
        assert answer["error"] == "stale_generation" and answer["current_cursor"].split(":")[0] == after.split(":")[0]

    until(lambda: agent.pointer("docs/new.txt", "gift cards"), "both files were indexed")
    changes = agent("atlas_changes", since=before)
    assert changes["history_status"] == "ok" and changes["affected_notes"] == [note]
    assert changes["summary"]["added"] == ["docs/new.txt"]
    assert [m["source_id"] for m in changes["summary"]["modified"]] == ["docs/policy.txt"]
    assert "Checked with support" not in json.dumps(changes)
    assert [n["id"] for n in agent.map(view="notes")["notes"]] == [kept]
    assert next(h for h in agent.map("refunds thirty")["hits"] if h["source_id"] == "docs/policy.txt")["changed"]
    assert agent("atlas_changes", since="0" * 32 + ":1:1:" + "0" * 16)["history_status"] == "history_unavailable"


def same_size_rewrite(path, text):
    """Rewrite a file so that its size and modification time do not show it."""
    was = path.stat()
    assert len(text) == was.st_size
    path.write_bytes(text.encode())
    os.utime(path, ns=(was.st_atime_ns, was.st_mtime_ns))


def test_a_changed_file_is_never_quoted_even_before_the_watcher_sees_it(shop):
    assert atlas_cli("start", shop, *QUICK, "--reconcile-every", "100000").returncode == 0
    agent = Agent(shop)
    pointer, before = agent.pointer("docs/policy.txt", "office closes"), agent.map()["gen_cursor"]
    same_size_rewrite(shop / "docs/policy.txt", SHOP["docs/policy.txt"].replace("seven", "eight"))
    refused = agent("atlas_open", pointer=pointer)
    assert (refused["error"], refused["reason"]) == ("stale_source", "changed") and "retry atlas_map" in refused["hint"]
    assert "eight" not in json.dumps(refused)
    agent.next_generation(before)  # opening it was enough to have it read again
    assert "eight days" in agent("atlas_open", pointer=agent.pointer("docs/policy.txt", "office closes"))["text"]
    agent.close()


def test_a_full_check_finds_an_edit_that_size_and_time_do_not_show(shop):
    assert atlas_cli("start", shop, *QUICK, "--reconcile-every", "2").returncode == 0
    agent = Agent(shop)
    before = agent.map()["gen_cursor"]
    same_size_rewrite(shop / "docs/policy.txt", SHOP["docs/policy.txt"].replace("seven", "eight"))
    agent.next_generation(before)
    assert "eight days" in agent("atlas_open", pointer=agent.pointer("docs/policy.txt", "office closes"))["text"]
    agent.close()


def test_files_leave_and_return_with_deletion_and_gitignore(agent, shop):
    path, text = shop / "docs/policy.txt", SHOP["docs/policy.txt"]
    find = lambda: agent.pointer("docs/policy.txt", "office closes")
    first = until(find, "it is indexed")
    path.unlink()
    until(lambda: not find(), "the deleted file is gone")
    assert agent("atlas_open", pointer=first)["error"] == "stale_generation"
    put(shop, {"docs/policy.txt": text})
    second = until(find, "the restored file is back")
    assert second != first and agent("atlas_open", pointer=second)["text"] == text

    put(shop, {".gitignore": "docs/\n"})
    until(lambda: not find(), "the ignored file is gone")
    assert agent("atlas_open", pointer=second)["error"] == "stale_generation"
    assert agent("atlas_changes")["summary"]["removed"] == ["docs/policy.txt"]
    put(shop, {".gitignore": "nothing\n"})
    until(find, "it is allowed again")


def test_secrets_never_reach_the_agent(shop):
    put(shop, {".env": f"AWS_ACCESS_KEY_ID={SECRET}\n", "deploy.py": f'aws_access_key_id = "{SECRET}"\nregion = "eu-west-1"\n'})
    assert atlas_cli("start", shop, *QUICK).returncode == 0
    agent = Agent(shop)
    assert agent.map()["files"] >= 3 and agent.pointer(".env", "aws access key") is None
    refusals = set()
    for query in ("aws access key id", "deploy region eu-west-1"):
        for hit in agent.map(query, k=20, include_bridges=True)["hits"]:
            for span in hit["spans"]:
                opened = agent("atlas_open", pointer=span["ptr_id"], max_chars=16000)
                refusals |= {(hit["source_id"], opened.get("error"))}
    assert ("deploy.py", "secret_refused") in refusals and ("README.md", None) in refusals
    readme = agent.pointer("README.md", "refunds")
    refused = agent("atlas_trace", kind="note", pointers=[readme], summary=f"The key is {SECRET}")
    assert refused["error"] == "secret_refused" and agent.map(view="notes")["notes"] == []

    before = agent.map()["gen_cursor"]
    put(shop, {"README.md": f"# Shop\n\nRefunds take five days. Key {SECRET}\n"})
    agent.next_generation(before)
    agent("atlas_changes"), agent.map("refunds key")
    if pointer := agent.pointer("README.md", "refunds five days"):
        assert SECRET not in json.dumps(agent("atlas_open", pointer=pointer))
    assert SECRET.encode() not in agent.transcript
    kept = b"".join(p.read_bytes() for p in (shop / ".atlas").glob("*.v1.json"))
    assert SECRET.encode() not in kept
    agent.close()


# ---------------------------------------------------------------------- interruption, old indexes, documents


def test_traces_of_another_generation_or_a_damaged_file_are_not_shown(agent, shop):
    index = shop / ".atlas"
    traces = index / "traces.v1.json"
    before = agent.map()["gen_cursor"]
    agent("atlas_trace", kind="note", pointers=[agent.pointer("README.md", "refunds")], summary="From before the edit")
    old = traces.read_bytes()
    put(shop, {"docs/policy.txt": "Rewritten.\n"})
    agent.next_generation(before)
    agent.close()

    def restart_with(sidecar):
        assert atlas_cli("stop", shop).returncode == 0
        traces.write_bytes(sidecar)
        assert atlas_cli("start", shop, *QUICK).returncode == 0
        return Agent(shop)

    # As if the daemon had died between committing the index and writing the traces, then as if the disk had.
    for sidecar in (old, old[: len(old) // 2]):
        successor = restart_with(sidecar)
        assert successor.map(view="notes")["notes"] == []
        assert traces.read_bytes() != sidecar  # replaced by one that belongs to this generation
        pointer = successor.pointer("README.md", "refunds")
        assert successor("atlas_trace", kind="note", pointers=[pointer], summary="Fresh")["status"] == "recorded"
        successor.close()
    good = traces.read_bytes()
    survivor = restart_with(good)
    assert [n["summary"] for n in survivor.map(view="notes")["notes"]] == ["Fresh"]
    survivor.close()


@contextlib.contextmanager
def daemon_here(root):
    """The daemon inside this process, so that a test can make one of its steps fail."""
    place, options = parse_place("daemon", [str(root), *QUICK], options=True)
    daemon = Daemon(place, vars(options))
    thread = threading.Thread(target=daemon.run)
    thread.start()
    try:
        yield daemon
    finally:
        daemon.stop()
        thread.join(PATIENCE_S)
        assert not thread.is_alive()


def test_a_failed_attempt_is_explained_and_tried_again(shop, monkeypatch):
    build, broken = AtlasSnapshot.build_from_sources, threading.Event()

    def refuse_while_broken(*args, **more):
        if broken.is_set():
            raise RuntimeError("not enough free memory")
        return build(*args, **more)

    broken.set()
    monkeypatch.setattr(AtlasSnapshot, "build_from_sources", refuse_while_broken)
    with daemon_here(shop) as daemon:
        until(lambda: daemon.state == "failed", "the attempt has failed")
        assert daemon.watch_state()["detail"] == "not enough free memory" and daemon.bundle is None
        broken.clear()
        bundle = until(lambda: daemon.current_bundle(0.1), "a later attempt worked")
        assert sum(bundle.modalities.values()) == 3 and until(lambda: daemon.state == "watching", "it says so")


def test_a_file_that_moves_while_it_is_read_keeps_its_indexed_version(shop, monkeypatch):
    with daemon_here(shop) as daemon:
        indexed(daemon)
        policy, stat, moving = shop / "docs/policy.txt", daemon._stat, threading.Event()
        steps = iter(range(10**9))
        digest = lambda: daemon.bundle.pin.source_obs["docs/policy.txt"]["content_sha256"]
        first = digest()

        def restless(path):  # every look at this file finds another modification time
            seen = stat(path)
            return (next(steps), seen[1]) if moving.is_set() and str(path) == "docs/policy.txt" else seen

        monkeypatch.setattr(daemon, "_stat", restless)
        moving.set()
        put(shop, {"docs/policy.txt": "Half writ", "docs/other.txt": "Settled.\n"})
        until(lambda: "docs/other.txt" in daemon.bundle.pin.source_obs, "the settled file is indexed")
        assert digest() == first and until(lambda: daemon.bundle.coverage.get("unreadable_files") == 1, "it is reported")
        put(shop, {"docs/policy.txt": "Fully written.\n"})
        moving.clear()
        until(lambda: digest() == hashlib.sha256(policy.read_bytes()).hexdigest(), "the final version is indexed")
        until(lambda: "unreadable_files" not in daemon.bundle.coverage, "nothing is left to retry")


# ---------------------------------------------------------------------- one exact generation, a complete history


def ask(daemon, bundle, tool, **arguments):
    return mcp_living.HANDLERS[tool](daemon, bundle, mcp_living._args(arguments, tool), "session")


def indexed(daemon):
    """The bundle being served once it holds still: with a model, the index by words is soon replaced by the ONNX one."""
    return until(lambda: daemon.watch_state()["state"] == "watching" and daemon.current_bundle(0.1), "it is indexed")


def test_a_restored_index_answers_only_after_it_matches_the_folder(shop, monkeypatch):
    with daemon_here(shop) as daemon:
        before = indexed(daemon).cursor
    put(shop, {"docs/policy.txt": "Rewritten while nothing was running.\n"})
    (shop / "README.md").unlink()
    sync, reached, go = Daemon._sync, threading.Event(), threading.Event()

    def held(*args):
        reached.set()
        assert go.wait(PATIENCE_S)
        return sync(*args)

    monkeypatch.setattr(Daemon, "_sync", held)
    with daemon_here(shop) as daemon:
        assert reached.wait(PATIENCE_S) and daemon.current_bundle(0.2) is None
        go.set()
        bundle = indexed(daemon)
        assert sorted(bundle.pin.source_obs) == ["docs/policy.txt", "src/net.py"]
        found = ask(daemon, bundle, "atlas_changes", since=before)  # the old history continues
        assert found["history_status"] == "ok" and found["summary"]["removed"] == ["README.md"]


def test_no_tool_answers_from_a_generation_that_was_replaced_meanwhile(shop):
    with daemon_here(shop) as daemon:
        old = indexed(daemon)
        [pointer] = [e["ptr_id"] for e in ask(daemon, old, "atlas_map")["landmarks"] if e["locator"].startswith("README")]
        put(shop, {"docs/new.txt": "Gift cards.\n"})
        until(lambda: daemon.bundle.cursor != old.cursor, "the change is indexed")
        for tool, arguments in (("atlas_map", {}), ("atlas_map", {"query": "refunds"}), ("atlas_map", {"view": "notes"}),
                                ("atlas_changes", {}), ("atlas_open", {"pointer": pointer})):
            with pytest.raises(mcp_living.ToolError, match="stale_generation"):
                ask(daemon, old, tool, **arguments)


def test_no_answer_is_released_while_an_index_saved_by_another_process_is_being_checked(shop, monkeypatch):
    sync, reached, go = Daemon._sync, threading.Event(), threading.Event()

    def held(*args):
        reached.set()
        assert go.wait(PATIENCE_S)
        return sync(*args)

    with daemon_here(shop) as daemon:
        old = indexed(daemon)
        monkeypatch.setattr(Daemon, "_sync", held)
        try:
            Atlas.load(shop / ".atlas", daemon.encoder).maintain(
                add_or_edit_sources=[("docs/policy.txt", b"Not in the folder.\n")], persist_dir=shop / ".atlas")
            until(lambda: reached.is_set() and daemon.current_bundle(0) is None, "the other index is being checked")
            assert daemon.bundle.cursor == old.cursor  # nothing newer is published yet: the cursor alone looks current
            for tool in ("atlas_map", "atlas_changes"):
                with pytest.raises(mcp_living.ToolError, match="stale_generation"):
                    ask(daemon, old, tool)
        finally:
            go.set()


def test_an_edit_and_the_rotation_it_triggers_are_two_steps(shop, monkeypatch):
    maintain = Atlas.maintain
    monkeypatch.setattr(Atlas, "maintain", lambda self, **kw: dataclasses.replace(
        maintain(self, **kw), recommend_rotate=not kw.get("rotate_epoch")))
    with daemon_here(shop) as daemon:
        before = indexed(daemon).cursor
        put(shop, {"docs/new.txt": "Gift cards.\n"})
        after = until(lambda: daemon.bundle.cursor != before and daemon.bundle, "the change is indexed")
        found = after.journal.query_since(before)
        first, second = found["transitions"]
        assert found["history_status"] == "ok" and found["summary"]["added"] == ["docs/new.txt"]
        assert (first["from_cursor"], first["to_cursor"], second["to_cursor"]) == (before, second["from_cursor"], after.cursor)
        assert first["added"] == ["docs/new.txt"] and second["added"] == second["modified"] == second["removed"] == []


def test_commits_of_another_process_that_were_not_seen_make_the_history_unavailable(shop):
    with daemon_here(shop) as daemon:
        before, tick, still = indexed(daemon).cursor, daemon._tick, threading.Lock()

        def one_at_a_time(full):
            with still:
                return tick(full)

        daemon._tick = one_at_a_time
        time.sleep(0.5)  # a check that had already begun is over
        with still:
            other = Atlas.load(shop / ".atlas", daemon.encoder)
            for text in (b"Changed.\n", SHOP["docs/policy.txt"].encode()):  # and changed back
                other.maintain(add_or_edit_sources=[("docs/policy.txt", text)], persist_dir=shop / ".atlas")
        bundle = until(lambda: (b := daemon.current_bundle(0)) and b.cursor != before and b, "it is adopted")
        for since in (before, ""):
            assert ask(daemon, bundle, "atlas_changes", since=since)["history_status"] == "history_unavailable"


def test_retired_notes_are_listed_only_for_the_paths_that_were_asked_about(agent, shop):
    before = agent.map()["gen_cursor"]
    note = agent("atlas_trace", kind="note", pointers=[agent.pointer("docs/policy.txt", "refunds")], summary="Seven")
    put(shop, {"docs/policy.txt": "Refunds take thirty days.\n"})
    agent.next_generation(before)
    asked = lambda *paths: agent("atlas_changes", since=before, paths=list(paths))["affected_notes"]
    assert asked() == asked("docs") == [note["record_id"]] and asked("src") == asked("README.md") == []


def test_a_file_that_looks_binary_only_while_it_is_written_is_never_withdrawn(shop, monkeypatch):
    path, read, busy = shop / "docs/policy.txt", chunk._read_scanned_file, threading.Event()

    def binary_during_the_write(target, *args, **more):
        if not busy.is_set() or target != path:
            return read(target, *args, **more)
        was = path.stat()
        os.utime(path, ns=(was.st_atime_ns, was.st_mtime_ns + 1_000_000_000))
        return chunk._BINARY

    with daemon_here(shop) as daemon:
        digest = lambda: daemon.bundle.pin.source_obs["docs/policy.txt"]["content_sha256"]
        before = indexed(daemon).cursor
        first = digest()
        monkeypatch.setattr(chunk, "_read_scanned_file", binary_during_the_write)
        busy.set()
        put(shop, {"docs/policy.txt": "Fully written.\n", "docs/new.txt": "Settled.\n"})
        until(lambda: "docs/new.txt" in daemon.bundle.pin.source_obs, "the settled file is indexed")
        until(lambda: daemon.bundle.coverage.get("unreadable_files") == 1, "it is reported")
        assert digest() == first
        busy.clear()
        until(lambda: digest() == hashlib.sha256(path.read_bytes()).hexdigest(), "the final version is indexed")
        assert not any(step["removed"] for step in daemon.bundle.journal.query_since(before)["transitions"])
        put(shop, {"docs/policy.txt": b"\0\1\2 now really binary"})
        until(lambda: "docs/policy.txt" not in daemon.bundle.pin.source_obs, "a settled binary file is withdrawn")


def test_a_file_that_cannot_be_examined_stays_indexed_until_it_is_known_to_be_gone(shop, monkeypatch):
    with daemon_here(shop) as daemon:
        before, lstat = indexed(daemon).cursor, type(shop).lstat

        def examined(path):
            if path.name == "policy.txt" and path.exists():
                raise PermissionError(13, "in use", str(path))
            return lstat(path)

        monkeypatch.setattr(type(shop), "lstat", examined)
        until(lambda: daemon.bundle.coverage.get("unreadable_files") == 1, "it is reported")
        put(shop, {"docs/new.txt": "Gift cards.\n"})
        until(lambda: "docs/new.txt" in daemon.bundle.pin.source_obs, "other files are still followed")
        assert "docs/policy.txt" in daemon.bundle.pin.source_obs
        (shop / "docs/policy.txt").unlink()
        until(lambda: "docs/policy.txt" not in daemon.bundle.pin.source_obs, "its deletion is seen")
        assert daemon.bundle.journal.query_since(before)["summary"]["removed"] == ["docs/policy.txt"]


def test_a_document_that_moves_while_it_is_read_keeps_its_indexed_version(shop, monkeypatch):
    path, read, busy = shop / "docs/review.pdf", chunk._read_scanned_file, threading.Event()
    put(shop, {"docs/review.pdf": pdf(LONG)})

    def written_during_the_read(target, *args, **more):
        raw = read(target, *args, **more)
        if busy.is_set() and target == path and isinstance(raw, bytes):
            was = path.stat()
            os.utime(path, ns=(was.st_atime_ns, was.st_mtime_ns + 1_000_000_000))
        return raw

    with daemon_here(shop) as daemon:
        digest = lambda: daemon.bundle.pin.source_obs["docs/review.pdf"]["content_sha256"]
        first = indexed(daemon) and digest()
        monkeypatch.setattr(chunk, "_read_scanned_file", written_during_the_read)
        busy.set()
        put(shop, {"docs/review.pdf": pdf("Half written " + LONG), "docs/new.txt": "Settled.\n"})
        until(lambda: "docs/new.txt" in daemon.bundle.pin.source_obs, "the settled file is indexed")
        until(lambda: daemon.bundle.coverage.get("unreadable_files") == 1, "it is reported")
        assert digest() == first
        busy.clear()
        until(lambda: digest() == hashlib.sha256(path.read_bytes()).hexdigest(), "the final version is indexed")


# ---------------------------------------------------------------------- memory, threads and stopping


def test_every_generation_is_served_from_its_files(shop, monkeypatch):
    monkeypatch.setattr(snapshot, "_MMAP_MIN_BYTES", 0)  # map even this small index
    tables, load, held = ("_tsc_store", "_postings_store", "_lxs_store"), Atlas.load, []

    def loading(*args, **more):  # by now nothing may keep what the edit decoded, not even the bundle being served
        held.extend(o for o in gc.get_objects() if type(o) is AtlasSnapshot and o.__dict__.get("_tsc_store") is not None)
        return load(*args, **more)

    with daemon_here(shop) as daemon:
        indexed(daemon)
        gc.collect()  # indexes that other tests left behind
        monkeypatch.setattr(Atlas, "load", loading)
        for round_ in range(4):  # the first build, then edits of a mapped index
            pin = indexed(daemon).pin
            assert daemon.mapped and isinstance(daemon.atlas.snapshot._X, np.memmap)
            assert not [t for t in tables for s in (daemon.atlas.snapshot, pin._generation) if vars(s)[t] is not None]
            before = daemon.bundle.cursor
            put(shop, {"docs/new.txt": f"Gift cards, revision {round_}.\n"})
            until(lambda: daemon.bundle.cursor != before, "the edit is indexed")
        assert ask(daemon, daemon.bundle, "atlas_map", query="revision 3")["hits"][0]["source_id"] == "docs/new.txt"
        assert not held


def test_a_committed_index_that_cannot_be_reopened_is_opened_again_and_never_rebuilt(shop, monkeypatch):
    load, build, fail, builds = Atlas.load, AtlasSnapshot.build_from_sources, [True], []

    def failing(*args, **more):
        if fail and fail.pop():
            raise OSError("the file is in use")
        return load(*args, **more)

    monkeypatch.setattr(Atlas, "load", failing)
    monkeypatch.setattr(AtlasSnapshot, "build_from_sources", lambda *a, **k: builds.append(1) or build(*a, **k))
    with daemon_here(shop) as daemon:
        before = indexed(daemon).cursor
        assert not fail and len(builds) == (2 if daemon.encoder_mode == "onnx" else 1)  # by words first, then by meaning
        built = len(builds)
        fail.append(True)
        put(shop, {"docs/new.txt": "Gift cards.\n"})
        bundle = until(lambda: daemon.bundle.cursor != before and daemon.bundle, "the change is indexed")
        found = ask(daemon, bundle, "atlas_changes", since=before)
        assert not fail and len(builds) == built and daemon.mapped
        assert found["history_status"] == "ok" and found["summary"]["added"] == ["docs/new.txt"]


def test_a_commit_of_another_process_during_the_reopening_is_reconciled_before_it_is_served(shop, monkeypatch):
    load, armed, reached, go = Atlas.load, threading.Event(), threading.Event(), threading.Event()
    with daemon_here(shop) as daemon:
        before, tick = indexed(daemon).cursor, daemon._tick

        def overtaken(index, encoder, **more):
            if armed.is_set():
                armed.clear()
                load(index, encoder).maintain(add_or_edit_sources=[("docs/policy.txt", b"Not in the folder.\n")], persist_dir=index)
                daemon._tick = held
            return load(index, encoder, **more)

        def held(full):
            daemon._tick = tick
            reached.set()
            assert go.wait(PATIENCE_S)
            return tick(full)

        monkeypatch.setattr(Atlas, "load", overtaken)
        armed.set()
        put(shop, {"docs/new.txt": "Gift cards.\n"})
        assert reached.wait(PATIENCE_S) and daemon.current_bundle(0.2) is None
        go.set()
        bundle = until(lambda: daemon.current_bundle(0.2), "it is reconciled")
        digests = {s: e["content_sha256"] for s, e in bundle.pin.source_obs.items()}
        assert digests["docs/policy.txt"] == hashlib.sha256((shop / "docs/policy.txt").read_bytes()).hexdigest()
        found = ask(daemon, bundle, "atlas_changes", since=before)
        assert found["history_status"] == "ok" and found["summary"]["added"] == ["docs/new.txt"]


def test_all_pdf_work_happens_on_one_thread_of_its_own(shop, monkeypatch):
    put(shop, {"docs/review.pdf": pdf(LONG), "docs/second.pdf": pdf("Second. " + LONG)})
    opened, seen = extract._open_pdf, []
    monkeypatch.setattr(extract, "_open_pdf", lambda *a: seen.append(threading.current_thread().name) or opened(*a))
    with daemon_here(shop) as daemon:
        bundle = indexed(daemon)
        built = len(seen)
        [hit, *_] = ask(daemon, bundle, "atlas_map", query="retention vendors", modality="pdf")["hits"]
        assert ask(daemon, bundle, "atlas_open", pointer=hit["spans"][0]["ptr_id"])["verified"]
        assert built >= 2 and len(seen) > built and len(set(seen)) == 1 and seen[0].startswith("atlas-pdf")
    assert extract.pdf_worker is None and not [t for t in threading.enumerate() if t.name.startswith("atlas-pdf")]


def lock_is_free(root):
    fd = os.open(root / ".atlas" / "daemon.lock", os.O_RDWR)
    try:
        return snapshot._try_os_lock(fd)
    finally:
        os.close(fd)


def test_stopping_answers_the_request_under_way_and_refuses_the_next(shop, monkeypatch):
    answer, started, go = mcp_living.HANDLERS["atlas_map"], threading.Event(), threading.Event()

    def slow(*args):
        started.set()
        assert go.wait(PATIENCE_S)
        return answer(*args)

    with daemon_here(shop) as daemon:
        indexed(daemon)
        busy, idle = Agent(shop), Agent(shop)
        monkeypatch.setitem(mcp_living.HANDLERS, "atlas_map", slow)
        busy.send({"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "atlas_map", "arguments": {}}})
        assert started.wait(PATIENCE_S)
        daemon.stop()
        until(lambda: daemon.gate._closed, "no request is let in")
        idle.send({"jsonrpc": "2.0", "id": 99, "method": "ping"})
        assert idle.lines.get(timeout=PATIENCE_S) == b""  # disconnected without an answer
        assert not lock_is_free(shop)
        go.set()
        assert json.loads(busy.lines.get(timeout=PATIENCE_S))["result"]["isError"] is False
    assert lock_is_free(shop)
    busy.close(), idle.close()


def test_the_lock_is_held_until_the_writer_has_stopped(shop, monkeypatch):
    build, started, go = AtlasSnapshot.build_from_sources, threading.Event(), threading.Event()

    def slow(*args, **more):
        started.set()
        assert go.wait(PATIENCE_S)
        return build(*args, **more)

    monkeypatch.setattr(AtlasSnapshot, "build_from_sources", slow)
    with daemon_here(shop) as daemon:
        assert started.wait(PATIENCE_S)
        daemon.stop()
        time.sleep(3.0)  # longer than any grace period would be
        assert not lock_is_free(shop) and (shop / ".atlas" / "daemon.json").exists()
        go.set()
    assert lock_is_free(shop) and not (shop / ".atlas" / "daemon.json").exists()


def test_text_in_another_encoding_is_never_passed_off_as_exact(shop):
    put(shop, {"docs/menu.txt": "The caf\u00e9 opens at nine.\n".encode("latin-1")})
    with daemon_here(shop) as daemon:
        bundle = indexed(daemon)
        [hit] = [h for h in ask(daemon, bundle, "atlas_map", query="opens at nine")["hits"] if h["source_id"] == "docs/menu.txt"]
        with pytest.raises(mcp_living.ToolError, match="non_utf8_span"):
            ask(daemon, bundle, "atlas_open", pointer=hit["spans"][0]["ptr_id"])


def pdf(*pages):
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
        else:
            page.insert_image(fitz.Rect(72, 72, 300, 300), pixmap=fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 8, 8)))
    return doc.tobytes()


def test_a_pdf_is_opened_exactly_and_its_unread_pages_are_reported(agent, shop):
    before = agent.map()["gen_cursor"]
    put(shop, {"docs/review.pdf": pdf(LONG, ""), "docs/photo.png": b"\x89PNG\r\n\x1a\n\0\0"})
    agent.next_generation(before)
    found = until(lambda: agent.map("retention vendors", modality="pdf")["hits"] and agent.map(
        "retention vendors", modality="pdf"), "the PDF is indexed")
    assert [h["source_id"] for h in found["hits"]] == ["docs/review.pdf"]
    gaps = found["coverage_gaps"]
    assert (gaps["uncovered_pages"], gaps["ocr_candidates"], gaps["media_not_indexed"]) == (1, 1, {"image": 1})
    span = found["hits"][0]["spans"][0]
    assert span["locator"] == "docs/review.pdf#pdf:page=0"
    opened = agent("atlas_open", pointer=span["ptr_id"])
    assert opened["verified"] and opened["text"].strip() == LONG
    put(shop, {"docs/review.pdf": pdf("Rewritten " + LONG)})
    refused = agent("atlas_open", pointer=span["ptr_id"])
    assert refused["error"] in ("stale_source", "stale_generation")


def test_documents_can_be_switched_off_and_the_choice_is_remembered(shop):
    put(shop, {"docs/review.pdf": pdf(LONG)})
    assert atlas_cli("start", shop, "--no-containers").returncode == 0
    for _ in range(2):  # the second daemon is started by the agent, without options
        agent = Agent(shop)
        overview = agent.map()
        assert overview["coverage_gaps"]["legacy_containers_disabled"] == 1 and "pdf" not in overview["modality_counts"]
        agent.close()
        assert atlas_cli("stop", shop).returncode == 0


def test_an_older_text_only_index_keeps_its_policy_until_asked(shop):
    put(shop, {"docs/review.pdf": pdf(LONG)})
    encoder = HashingEncoder(dim=64)
    sources = [(s, d.encode()) for s, d in SHOP.items()]
    Atlas(AtlasSnapshot.build_from_sources(sources, encoder), encoder).save(shop / ".atlas")
    agent = Agent(shop)
    gaps = agent.map()["coverage_gaps"]
    assert gaps["legacy_containers_disabled"] == 1 and "--containers" in gaps["notices"][0]
    put(shop, {"docs/new.txt": "Gift cards.\n"})
    until(lambda: agent.pointer("docs/new.txt", "gift cards"), "the old index is kept current")
    agent.close()
    assert atlas_cli("stop", shop).returncode == 0 and atlas_cli("start", shop, "--containers").returncode == 0
    agent = Agent(shop)
    until(lambda: agent.map("retention vendors", modality="pdf")["hits"], "the PDF is indexed")
    assert agent.map()["coverage_gaps"]["legacy_containers_disabled"] == 0
    agent.close()


def test_an_index_with_another_encoder_is_served_unchanged(shop):
    class OtherEncoder(HashingEncoder):
        model_id = "hf:example/model"

    index, encoder = shop / ".atlas", OtherEncoder(dim=64)
    sources = [(s, d.encode()) for s, d in SHOP.items()]
    Atlas(AtlasSnapshot.build_from_sources(sources, encoder), encoder).save(index)
    manifest = (index / "manifest.json").read_bytes()
    assert atlas_cli("start", shop, *QUICK).returncode == 0
    agent = Agent(shop)
    found = agent.map("refunds take")
    assert found["watch_state"]["state"] == "read_only" and "older index" in found["coverage_gaps"]["notices"][0]
    assert agent("atlas_open", pointer=agent.pointer("README.md", "refunds"))["text"].startswith("# Shop")
    put(shop, {"README.md": "Changed.\n"})
    assert agent("atlas_open", pointer=agent.pointer("README.md", "refunds"))["error"] == "stale_source"
    until(lambda: "unreadable_files" not in agent.map()["coverage_gaps"], "the refused open leaves no false gap")
    assert (index / "manifest.json").read_bytes() == manifest
    agent.close()


def test_replies_stay_small_and_an_empty_folder_can_grow(tmp_path, request):
    root = tmp_path / "grows"
    root.mkdir()
    request.addfinalizer(lambda: stop_for_sure(root))  # also when the test fails
    assert atlas_cli(root, *QUICK).returncode == 0  # a folder alone means `start`
    agent = Agent(root)
    empty = agent.map()
    assert empty["files"] == 0 and agent.map("anything")["hits"] == []
    folder = "a-rather-long-folder-name-for-quarterly-reports/with-another-long-folder-inside-it"
    put(root, {f"{folder}/report-{i:03}-on-supplier-invoices.md": f"# Invoice {i}\n\nSupplier invoice {i} is due.\n"
               for i in range(120)})
    until(lambda: agent.map()["files"] == 120, "every file is indexed")
    for arguments in ({}, {"query": "supplier invoice due", "k": 20}, {"query": "invoice", "k": 20, "include_bridges": True}):
        answer = agent.map(**arguments)
        assert len(agent.last_frame) <= mcp_living.MAP_BUDGET and (answer.get("hits") or answer.get("landmarks"))
        assert not arguments.get("include_bridges") or answer["bridges"]  # asked for, so never the first thing cut
    before = agent.map()["gen_cursor"]
    shutil.rmtree(root / folder)
    agent.next_generation(before)
    until(lambda: agent.map()["files"] == 0, "every file is gone")
    agent("atlas_changes")
    assert len(agent.last_frame) <= 16000
    agent.close()


def test_paths_that_cannot_work_are_refused_before_anything_starts(shop, capsys):
    assert parse_place("start", [str(shop), "--onnx-model", "m.onnx"], options=True)[1].encoder == "onnx"
    for arguments in (["missing"], [str(shop), "--index", str(shop)], [str(shop), "--encoder", "onnx"],
                      [str(shop), "--encoder", "hash", "--onnx-model", "m.onnx"]):
        with pytest.raises(SystemExit):
            parse_place("start", arguments, options=True)
    assert "not a folder" in capsys.readouterr().err
