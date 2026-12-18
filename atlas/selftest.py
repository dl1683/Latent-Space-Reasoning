"""Check that Latent Atlas and its MCP server work on this machine.

    python -m atlas.selftest                       full check on built-in sample files
    python -m atlas.selftest INDEX "a question"    ask your own index through the MCP server

Run it with the Python you installed Atlas into (for example .venv/bin/python after `pip install -e .`).
The full check indexes four sample files, then adds a fifth to test updates. It works in a temporary
folder and reads none of your own files, so its output is safe to paste into a public bug report.
The second form prints file names from your index.
"""
from __future__ import annotations

import json
import os
import platform
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

# The checkout's top folder when run from a checkout; on PYTHONPATH so the child processes find atlas
# even when it is not installed.
REPO = Path(__file__).resolve().parents[1]
ISSUES = "https://github.com/dl1683/Latent-Space-Reasoning/issues/new"
TIMEOUT = 300  # seconds allowed for any single step
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
           PYTHONPATH=os.pathsep.join(p for p in (str(REPO), os.environ.get("PYTHONPATH", "")) if p))

SAMPLES = {
    "energy.txt": "Rooftop solar log for March. The solar panels on the warehouse roof produced 412 kilowatt "
                 "hours this month. The inverter was replaced on 9 March after a fault.\n",
    "orders.txt": "Bakery order sheet. The Saturday order is 60 sourdough loaves and 24 rye loaves for the "
                  "farmers market. Flour is delivered every Tuesday morning.\n",
    "transport.txt": "Ferry timetable notice. From 1 June the last ferry to the island leaves the harbour at 21:40 "
                 "instead of 20:15. Bicycles travel free on weekdays.\n",
    "minutes.txt": "Library committee minutes. The committee agreed to extend opening hours on Thursdays until "
                   "8 pm and to buy 150 new children's books with the spring grant.\n",
}
# File names deliberately share no words with the questions, so a hit proves the text itself was searched.
QUESTION, EXPECTED = "How many kilowatt hours did the solar panels produce in March?", "energy.txt"
# The later question also matches transport.txt a little ("harbour"), so the new file only comes first
# if its own text was indexed.
LATER_FILE = ("coast.txt", "Tide table note. High tide at the harbour pier on Friday is at 06:52 and low tide is "
                           "at 13:07. The slipway is closed while the lifeboat crew trains.\n")
LATER_QUESTION = "What time is high tide at the harbour pier on Friday?"


class Failed(Exception):
    """One check did not pass. The message says what happened and, where known, what to do."""


def atlas(*args: str) -> str:
    """Run one Atlas command and return what it printed. Raise Failed if it did not succeed."""
    try:
        done = subprocess.run([sys.executable, "-B", "-m", *args], env=ENV, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        raise Failed(f"`python -m {args[0]} {args[1]}` did not finish within {TIMEOUT} seconds") from None
    if done.returncode != 0:
        tail = "\n".join((done.stderr or done.stdout).strip().splitlines()[-6:])
        raise Failed(f"`python -m {args[0]} {args[1]}` stopped with exit code {done.returncode}:\n{tail}")
    return done.stdout


def top_file(text: str, candidates: list[str]) -> str:
    """Name of the first-ranked file in a search result (JSON pointers, or plain text as a fallback)."""
    try:
        pointers = json.loads(text).get("pointers") or []
        return pointers[0]["source_id"] if pointers else "(no results)"
    except (ValueError, AttributeError, KeyError, TypeError):
        seen = sorted((text.find(name), name) for name in candidates if name in text)
        return seen[0][1] if seen else "(no results)"


class Server:
    """The Atlas MCP server as an agent would run it: a child process spoken to over stdin/stdout."""

    def __init__(self, index: Path | str):
        self.errors = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
        self.process = subprocess.Popen(
            [sys.executable, "-B", "-m", "atlas.mcp_orient", "--index", str(index), "--bounded-rrf", "--lean-mcp"],
            env=ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors,
            text=True, encoding="utf-8", errors="replace")
        self.replies: queue.Queue = queue.Queue()
        self.last_id = 0
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.process.stdout:
            self.replies.put(line)
        self.replies.put(None)  # the server closed its output

    def _stderr_tail(self) -> str:
        self.errors.seek(0)
        return "\n".join(self.errors.read().strip().splitlines()[-6:])

    def send(self, method: str, params: dict | None = None, expect_reply: bool = True) -> dict:
        message: dict = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        if expect_reply:
            self.last_id += 1
            message["id"] = self.last_id
        try:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
        except OSError:
            raise Failed(f"the MCP server is not running:\n{self._stderr_tail()}") from None
        while expect_reply:
            try:
                line = self.replies.get(timeout=TIMEOUT)
            except queue.Empty:
                raise Failed(f"the MCP server did not answer `{method}` within {TIMEOUT} seconds") from None
            if line is None:
                raise Failed(f"the MCP server stopped before answering `{method}`:\n{self._stderr_tail()}")
            try:
                reply = json.loads(line)
            except ValueError:
                continue  # not a protocol message
            if reply.get("id") == self.last_id:
                if "error" in reply:
                    raise Failed(f"the MCP server rejected `{method}`: {reply['error']}")
                return reply["result"]
        return {}

    def start(self) -> list[str]:
        """Do the MCP handshake and return the names of the tools the server offers."""
        self.send("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "atlas-selftest", "version": "1"}})
        self.send("notifications/initialized", expect_reply=False)
        return [tool["name"] for tool in self.send("tools/list", {})["tools"]]

    def ask(self, question: str, k: int = 5) -> tuple[str, float]:
        """Call atlas_orient once. Return the text it sent back and how long it took."""
        started = time.time()
        result = self.send("tools/call", {"name": "atlas_orient", "arguments": {"query": question, "k": k}})
        text = "".join(part.get("text", "") for part in result.get("content", []))
        if result.get("isError"):
            raise Failed(f"atlas_orient reported an error:\n{text[:600]}\n{self._stderr_tail()}")
        return text, time.time() - started

    def stop(self) -> None:
        try:
            self.process.stdin.close()
            self.process.terminate()
            self.process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()
        self.errors.close()


def header() -> None:
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, timeout=20).stdout.strip() or "unknown"
    except (OSError, subprocess.TimeoutExpired):
        commit = "unknown"
    try:
        from importlib.metadata import version
        package = version("latent-atlas")
    except Exception:  # not installed with pip, or metadata unreadable
        package = "not installed"
    print(f"Latent Atlas self-test   commit {commit}   package {package}   Python {platform.python_version()}   "
          f"{platform.platform()}")


def full_check() -> int:
    work = tempfile.TemporaryDirectory(prefix="atlas-selftest-")
    docs, index = Path(work.name) / "docs", Path(work.name) / "index"
    names = [*SAMPLES, LATER_FILE[0]]
    state: dict = {}

    def packages() -> str:
        if sys.version_info < (3, 11):
            raise Failed(f"this is Python {platform.python_version()}; Atlas needs Python 3.11 or newer")
        try:
            import numpy
            import scipy
        except ImportError as error:
            raise Failed(f"{error}. In the Latent-Space-Reasoning folder, run: "
                         f"{sys.executable} -m pip install -e .") from None
        return f"numpy {numpy.__version__}, scipy {scipy.__version__}"

    def build() -> str:
        docs.mkdir()
        for name, text in SAMPLES.items():
            (docs / name).write_text(text, encoding="utf-8")
        started = time.time()
        summary = json.loads(atlas("atlas.cli", "maintain", str(docs), "--index", str(index), "--encoder", "hashing"))
        if summary.get("sources_seen") != len(SAMPLES) or not summary.get("saved"):
            raise Failed(f"expected {len(SAMPLES)} files indexed and saved, got: sources_seen="
                         f"{summary.get('sources_seen')} saved={summary.get('saved')}")
        return f"{len(SAMPLES)} files in {time.time() - started:.1f} s"

    def search() -> str:
        found = top_file(atlas("atlas.cli", "orient", QUESTION, "--index", str(index), "--bounded-rrf",
                               "--k", "3", "--json"), names)
        if found != EXPECTED:
            raise Failed(f"asked about solar panels and expected {EXPECTED} first, got {found}")
        return f"top result is {found}"

    def connect() -> str:
        state["server"] = Server(index)
        tools = state["server"].start()
        if tools != ["atlas_orient"]:
            raise Failed(f"expected exactly one tool named atlas_orient, the server offers {tools}")
        return "it offers one tool, atlas_orient"

    def call() -> str:
        text, seconds = state["server"].ask(QUESTION)
        found = top_file(text, names)
        if found != EXPECTED:
            raise Failed(f"expected {EXPECTED} first, got {found}")
        return f"top result is {found} ({seconds:.2f} s)"

    def update() -> str:
        (docs / LATER_FILE[0]).write_text(LATER_FILE[1], encoding="utf-8")
        summary = json.loads(atlas("atlas.cli", "maintain", str(docs), "--index", str(index), "--encoder", "hashing"))
        if summary.get("sources_added_or_edited") != 1:
            raise Failed(f"added one file, but the update reported {summary.get('sources_added_or_edited')} changed")
        found = top_file(state["server"].ask(LATER_QUESTION)[0], names)
        if found != LATER_FILE[0]:
            raise Failed(f"the server that was already running did not find the new file (got {found})")
        return f"the running server found the new file, {found}"

    steps = [("Python and packages", packages),
             ("Build an index of the sample files", build),
             ("Search it from the command line", search),
             ("Start the MCP server", connect),
             ("Ask a question through the MCP server", call),
             ("Add a file, update the index, ask again", update)]
    failed = None
    try:
        for number, (title, step) in enumerate(steps, 1):
            try:
                print(f"  PASS  {number}. {title}: {step()}")
            except Failed as problem:
                print(f"  FAIL  {number}. {title}\n        " + str(problem).replace("\n", "\n        "))
                failed = number
                break
            except Exception as problem:  # anything unexpected is still a failed check, never a silent pass
                print(f"  FAIL  {number}. {title}\n        unexpected {type(problem).__name__}: {problem}")
                failed = number
                break
    finally:
        if "server" in state:
            state["server"].stop()
        work.cleanup()
    if failed:
        print(f"\nFAILED at check {failed} of {len(steps)}. To report it, paste everything above into {ISSUES}")
        return 1
    print(f"\nALL {len(steps)} CHECKS PASSED. Atlas and its MCP server work on this machine.")
    return 0


def ask_own_index(index: str, question: str) -> int:
    ENV.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # encode the question on the CPU: avoids GPU driver problems
    server = Server(index)
    try:
        tools = server.start()
        text, seconds = server.ask(question, k=8)
    except Failed as problem:
        print(f"  FAIL  {problem}")
        return 1
    finally:
        server.stop()
    print(f"  The server offers: {', '.join(tools)}")
    print(f"  It answered in {seconds:.2f} s with {len(text):,} characters. Top results:")
    try:
        for rank, pointer in enumerate(json.loads(text).get("pointers") or [], 1):
            print(f"    {rank}. {pointer['source_id']}   lines {pointer.get('line_start')}-{pointer.get('line_end')}")
    except (ValueError, AttributeError, KeyError, TypeError):
        print(text[:2000])
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 1:
        header()
        sys.exit(full_check())
    if sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)
    if len(sys.argv) == 3 and not sys.argv[1].startswith("-"):
        header()
        sys.exit(ask_own_index(sys.argv[1], sys.argv[2]))
    sys.exit(__doc__)
