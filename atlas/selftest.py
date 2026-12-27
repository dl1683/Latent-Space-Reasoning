"""Exercise the installed Living Atlas MCP server on a tiny temporary corpus.

    atlas selftest
    python -m atlas.selftest

The check uses CPU-only hash-v2 indexing, reads none of your own files, and removes its
corpus and index afterwards. Its output is safe to paste into a public bug report.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import queue
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

PACKAGE_HOME = Path(__file__).resolve().parents[1]
ISSUES = "https://github.com/dl1683/Latent-Space-Reasoning/issues/new"
COMMAND_TIMEOUT_S = 10.0
RPC_TIMEOUT_S = 8.0
TOTAL_BUDGET_S = 15.0
TOOL_NAMES = ["atlas_map", "atlas_open", "atlas_changes", "atlas_trace"]
TOOL_PROPERTIES = {
    "atlas_map": {"query", "modality", "k", "view", "include_bridges"},
    "atlas_open": {"ptr_id", "max_chars", "scope", "max_pages", "render", "dpi", "verify_semantic", "allow_uninspected_visual"},
    "atlas_changes": {"since", "paths"},
    "atlas_trace": {"kind", "pointers", "summary"},
}
TOOL_REQUIRED = {"atlas_map": [], "atlas_open": ["ptr_id"], "atlas_changes": [],
                 "atlas_trace": ["kind", "pointers"]}
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
           HF_HUB_OFFLINE="1",
           PYTHONPATH=os.pathsep.join(p for p in (str(PACKAGE_HOME), os.environ.get("PYTHONPATH", "")) if p))

SAMPLES = {
    "energy.txt": "Rooftop solar log for March. The solar panels on the warehouse roof produced 412 kilowatt "
                  "hours this month. The inverter was replaced on 9 March after a fault.\n",
    "orders.txt": "Bakery order sheet. The Saturday order is 60 sourdough loaves and 24 rye loaves for the "
                  "farmers market. Flour is delivered every Tuesday morning.\n",
}
QUESTION = "How many kilowatt hours did the solar panels produce in March?"
EDIT = "Rooftop solar log for March. The solar panels on the warehouse roof produced 428 kilowatt hours this month. " \
       "The inverter was replaced on 9 March after a fault.\n"
SHA256 = re.compile(r"[0-9a-f]{64}")


class Failed(Exception):
    """A check failed with an actionable, human-readable reason."""


def command(*args: object, env: dict[str, str] | None = None) -> str:
    """Run one installed Atlas command and return stdout."""
    argv = [sys.executable, "-B", "-P", "-m", "atlas.entrypoint", *map(str, args)]
    try:
        done = subprocess.run(argv, env=env or ENV, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=COMMAND_TIMEOUT_S, cwd=PACKAGE_HOME.anchor)
    except subprocess.TimeoutExpired:
        raise Failed(f"`atlas {' '.join(map(str, args))}` did not finish within {COMMAND_TIMEOUT_S:g} seconds") from None
    if done.returncode != 0:
        detail = "\n".join((done.stderr or done.stdout).strip().splitlines()[-8:])
        raise Failed(f"`atlas {' '.join(map(str, args))}` exited with {done.returncode}:\n{detail}")
    return done.stdout


def verify_tools(listing: dict[str, Any]) -> list[str]:
    """Validate the exact static four-tool contract returned by tools/list."""
    tools = listing.get("tools")
    if not isinstance(tools, list):
        raise Failed("tools/list did not return a tools array")
    names = [tool.get("name") if isinstance(tool, dict) else None for tool in tools]
    if names != TOOL_NAMES:
        raise Failed(f"expected exactly {TOOL_NAMES}, got {names}")
    for tool in tools:
        name = tool["name"]
        schema = tool.get("inputSchema")
        if not isinstance(schema, dict) or schema.get("type") != "object":
            raise Failed(f"{name} does not expose a static object input schema")
        if set(schema.get("properties", {})) != TOOL_PROPERTIES[name]:
            raise Failed(f"{name} exposes unexpected schema properties: {sorted(schema.get('properties', {}))}")
        if schema.get("required", []) != TOOL_REQUIRED[name]:
            raise Failed(f"{name} has required={schema.get('required', [])}, expected {TOOL_REQUIRED[name]}")
        encoded = json.dumps(schema)
        if any(f'"{token}"' in encoded for token in ("$ref", "oneOf", "anyOf", "allOf")):
            raise Failed(f"{name} uses a composed or referenced schema instead of a static schema")
    return names


def ranked_pointer(answer: dict[str, Any], source_id: str) -> str:
    """Require a useful first-ranked hit and return its first pointer."""
    hits = answer.get("hits")
    if not isinstance(hits, list) or not hits:
        raise Failed(f"atlas_map returned no ranked hits: {answer}")
    first = hits[0]
    if first.get("source_id") != source_id or not first.get("spans"):
        raise Failed(f"expected {source_id} first with a pointer, got {first}")
    pointer = first["spans"][0].get("ptr_id")
    if not isinstance(pointer, str) or not pointer.startswith("p_"):
        raise Failed(f"the first-ranked span has no valid ptr_id: {first['spans'][0]}")
    return pointer


def verify_open(answer: dict[str, Any], pointer: str) -> None:
    """Check exact-span custody and a complete automatic scope."""
    if answer.get("verified") is not True or answer.get("ptr_id") != pointer:
        raise Failed(f"atlas_open did not verify the requested pointer: {answer}")
    for field in ("unit_span_sha256", "returned_span_sha256"):
        if not isinstance(answer.get(field), str) or not SHA256.fullmatch(answer[field]):
            raise Failed(f"atlas_open returned an invalid {field}: {answer.get(field)!r}")
    text = answer.get("text")
    if not isinstance(text, str) or hashlib.sha256(text.encode("utf-8")).hexdigest() != answer["returned_span_sha256"]:
        raise Failed("returned_span_sha256 does not match the exact returned UTF-8 text")
    if not isinstance(answer.get("scope"), dict) or answer["scope"].get("complete") is not True:
        raise Failed(f"automatic scope is not complete: {answer.get('scope')}")


def pid_alive(pid: int) -> bool:
    """Whether a process id still names a running process."""
    if os.name == "nt":
        done = subprocess.run(["tasklist", "/fi", f"PID eq {pid}", "/fo", "csv", "/nh"],
                              capture_output=True, text=True, timeout=3)
        return done.returncode == 0 and f'"{pid}"' in done.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_for_exit(pid: int, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.05)
    return not pid_alive(pid)


class Server:
    """A real `atlas mcp` child process using newline-delimited JSON-RPC over stdio."""

    def __init__(self, root: Path, env: dict[str, str]):
        self.errors = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        self.process = subprocess.Popen(
            [sys.executable, "-B", "-P", "-m", "atlas.entrypoint", "mcp", str(root)], env=env,
            cwd=root.anchor, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors,
            text=True, encoding="utf-8", errors="replace")
        self.replies: queue.Queue[str | None] = queue.Queue()
        self.last_id = 0
        self.closed = False
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.process.stdout:
            self.replies.put(line)
        self.replies.put(None)

    def _stderr_tail(self) -> str:
        self.errors.seek(0)
        return "\n".join(self.errors.read().strip().splitlines()[-8:])

    def send(self, method: str, params: dict[str, Any] | None = None, expect_reply: bool = True) -> dict[str, Any]:
        message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        if expect_reply:
            self.last_id += 1
            message["id"] = self.last_id
        try:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
        except OSError:
            raise Failed(f"atlas mcp is not running:\n{self._stderr_tail()}") from None
        if not expect_reply:
            return {}
        try:
            while True:
                try:
                    line = self.replies.get(timeout=RPC_TIMEOUT_S)
                except queue.Empty:
                    raise Failed(f"atlas mcp did not answer `{method}` within {RPC_TIMEOUT_S:g} seconds") from None
                if line is None:
                    raise Failed(f"atlas mcp stopped before answering `{method}`:\n{self._stderr_tail()}")
                try:
                    reply = json.loads(line)
                except ValueError:
                    continue
                if reply.get("id") != self.last_id:
                    continue
                if "error" in reply:
                    raise Failed(f"atlas mcp rejected `{method}`: {reply['error']}")
                return reply["result"]
        except (BrokenPipeError, OSError):
            raise Failed(f"atlas mcp disconnected during `{method}`:\n{self._stderr_tail()}") from None

    def start(self) -> list[str]:
        hello = self.send("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                        "clientInfo": {"name": "atlas-selftest", "version": "2"}})
        if hello.get("protocolVersion") != "2025-06-18":
            raise Failed(f"unexpected MCP protocol version: {hello.get('protocolVersion')!r}")
        self.send("notifications/initialized", expect_reply=False)
        listing = self.send("tools/list", {})
        names = verify_tools(listing)
        if self.send("tools/list", {}) != listing:
            raise Failed("tools/list changed between identical requests; schemas are not static")
        return names

    def call(self, tool: str, *, allow_error: bool = False, **arguments: Any) -> dict[str, Any]:
        result = self.send("tools/call", {"name": tool, "arguments": arguments})
        text = "".join(part.get("text", "") for part in result.get("content", []) if part.get("type") == "text")
        try:
            answer = json.loads(text)
        except ValueError:
            raise Failed(f"{tool} returned non-JSON content: {text[:500]!r}") from None
        if not isinstance(answer, dict):
            raise Failed(f"{tool} returned {type(answer).__name__}, expected an object")
        if result.get("isError") and not allow_error:
            raise Failed(f"{tool} failed: {answer}")
        if not allow_error and "error" in answer:
            raise Failed(f"{tool} returned an unmarked error: {answer}")
        return answer

    def map(self, query: str) -> dict[str, Any]:
        """Retry only transient index/generation states, never a substantive search failure."""
        deadline = time.monotonic() + RPC_TIMEOUT_S
        while True:
            answer = self.call("atlas_map", query=query, k=5, allow_error=True)
            if "error" not in answer:
                return answer
            if answer["error"] not in ("index_not_ready", "stale_generation", "stale_cursor"):
                raise Failed(f"atlas_map failed: {answer}")
            if time.monotonic() >= deadline:
                raise Failed(f"atlas_map was not ready within {RPC_TIMEOUT_S:g} seconds: {answer}")
            time.sleep(0.05)

    def close(self) -> int:
        if self.closed:
            return int(self.process.returncode or 0)
        self.closed = True
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            code = self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
            detail = self._stderr_tail()
            self.errors.close()
            raise Failed(f"atlas mcp did not stop cleanly after stdin closed:\n{detail}")
        self.errors.close()
        if code != 0:
            raise Failed(f"atlas mcp exited with {code} after stdin closed")
        return code


def header() -> None:
    try:
        commit = subprocess.run(["git", "-C", str(PACKAGE_HOME), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=2).stdout.strip() or "unknown"
    except (OSError, subprocess.TimeoutExpired):
        commit = "unknown"
    try:
        from importlib.metadata import version
        package = version("latent-atlas")
    except Exception:
        package = "not installed"
    print(f"Latent Atlas self-test   commit {commit}   package {package}   Python {platform.python_version()}   "
          f"{platform.platform()}")


def full_check() -> int:
    started = time.monotonic()
    work = tempfile.TemporaryDirectory(prefix="atlas-selftest-")
    root = Path(work.name) / "corpus"
    state: dict[str, Any] = {}
    env = dict(ENV, ATLAS_LOCK_DIR=str(Path(work.name) / "locks"),
               ATLAS_NLI_MODEL_DIR=str(Path(work.name) / "no-model"))

    def packages() -> str:
        if sys.version_info < (3, 11):
            raise Failed(f"Python {platform.python_version()} is too old; Atlas needs Python 3.11 or newer")
        try:
            import numpy
            import scipy
        except ImportError as error:
            raise Failed(f"{error}. Install Atlas with: {sys.executable} -m pip install latent-atlas") from None
        if ENV["CUDA_VISIBLE_DEVICES"] != "-1":
            raise Failed("CPU-only execution was not selected")
        return f"numpy {numpy.__version__}, scipy {scipy.__version__}, CPU only"

    def build() -> str:
        root.mkdir()
        for name, text in SAMPLES.items():
            (root / name).write_text(text, encoding="utf-8")
        command("start", root, "--encoder", "hash", "--poll-s", "0.1", "--no-containers", env=env)
        descriptor = json.loads((root / ".atlas" / "daemon.json").read_text(encoding="utf-8"))
        state["daemon_pid"] = int(descriptor["pid"])
        state["env"] = env
        return f"{len(SAMPLES)} files, explicit hash-v2 CPU indexing"

    def connect() -> str:
        state["server"] = Server(root, env)
        names = state["server"].start()
        return f"exact static schemas for {', '.join(names)}"

    def search() -> str:
        answer = state["server"].map(QUESTION)
        if answer.get("encoder_mode") != "hash":
            raise Failed(f"expected hash encoding, got {answer.get('encoder_mode')!r}")
        state["cursor"] = answer.get("gen_cursor")
        if not isinstance(state["cursor"], str) or ":" not in state["cursor"]:
            raise Failed(f"atlas_map returned no usable gen_cursor: {state['cursor']!r}")
        state["pointer"] = ranked_pointer(answer, "energy.txt")
        return f"energy.txt ranked first with {state['pointer']}"

    def open_pointer() -> str:
        answer = state["server"].call("atlas_open", ptr_id=state["pointer"], scope="auto")
        verify_open(answer, state["pointer"])
        return "verified exact unit/returned hashes; scope.complete=true"

    def edit() -> str:
        (root / "energy.txt").write_text(EDIT, encoding="utf-8")
        deadline = time.monotonic() + RPC_TIMEOUT_S
        while True:
            answer = state["server"].call("atlas_changes", since=state["cursor"], allow_error=True)
            modified = (answer.get("summary") or {}).get("modified") or []
            if any(item.get("source_id") == "energy.txt" for item in modified if isinstance(item, dict)):
                state["edit_cursor"] = answer.get("to_cursor")
                return "energy.txt modification detected in generation history"
            if answer.get("error") not in (None, "stale_generation", "stale_cursor"):
                raise Failed(f"atlas_changes failed: {answer}")
            if time.monotonic() >= deadline:
                raise Failed(f"the edit was not visible within {RPC_TIMEOUT_S:g} seconds: {answer}")
            time.sleep(0.05)

    def trace() -> str:
        # The edit retired the first pointer. Open its replacement before recording a confirmation.
        pointer = ranked_pointer(state["server"].map("428 kilowatt hours"), "energy.txt")
        verify_open(state["server"].call("atlas_open", ptr_id=pointer, scope="auto"), pointer)
        answer = state["server"].call("atlas_trace", kind="confirmed", pointers=[pointer])
        if answer.get("status") != "recorded" or answer.get("kind") != "confirmed":
            raise Failed(f"atlas_trace did not accept the opened pointer: {answer}")
        return "confirmation accepted with a recorded receipt"

    def teardown() -> str:
        proxy = state["server"].close()
        command("stop", root, env=env)
        daemon = state["daemon_pid"]
        if not wait_for_exit(daemon):
            raise Failed(f"background process {daemon} is still running after atlas stop")
        state["clean"] = True
        return f"MCP exit {proxy}; background process stopped; 0 leaked subprocesses"

    steps = [("Check Python and CPU packages", packages),
             ("Create a tiny corpus and start hash-v2 indexing", build),
             ("Start atlas mcp and verify tools/list", connect),
             ("Search with atlas_map", search),
             ("Open exact evidence with atlas_open", open_pointer),
             ("Detect an edit with atlas_changes", edit),
             ("Record a finding with atlas_trace", trace),
             ("Stop every spawned process", teardown)]
    failed = None
    try:
        for number, (title, step) in enumerate(steps, 1):
            try:
                print(f"  PASS  {number}. {title}: {step()}", flush=True)
            except Failed as problem:
                print(f"  FAIL  {number}. {title}\n        " + str(problem).replace("\n", "\n        "), flush=True)
                failed = number
                break
            except Exception as problem:
                print(f"  FAIL  {number}. {title}\n        unexpected {type(problem).__name__}: {problem}", flush=True)
                failed = number
                break
    finally:
        if (server := state.get("server")) is not None and not server.closed:
            try:
                server.close()
            except Exception:
                if server.process.poll() is None:
                    server.process.kill()
                    server.process.wait(timeout=2)
        if not state.get("clean"):
            pid = state.get("daemon_pid")
            if pid is None:
                try:
                    pid = int(json.loads((root / ".atlas" / "daemon.json").read_text(encoding="utf-8"))["pid"])
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            if pid is not None:
                try:
                    command("stop", root, env=env)
                except Exception:
                    pass
                if pid_alive(pid):
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except OSError:
                        pass
                    wait_for_exit(pid, 2)
        work.cleanup()
    elapsed = time.monotonic() - started
    if failed is None and elapsed >= TOTAL_BUDGET_S:
        print(f"  FAIL  time budget: {elapsed:.2f} s exceeds {TOTAL_BUDGET_S:g} s")
        failed = len(steps) + 1
    if failed:
        print(f"\nFAILED at check {failed} of {len(steps)} in {elapsed:.2f} s. Report details at {ISSUES}")
        return 1
    print(f"\nALL {len(steps)} CHECKS PASSED in {elapsed:.2f} s. Living Atlas MCP works on this machine.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        header()
        return full_check()
    if args in (["-h"], ["--help"]):
        print(__doc__)
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
