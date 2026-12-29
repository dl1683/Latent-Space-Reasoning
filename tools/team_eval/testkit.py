"""Fakes shared by the tests: a temporary ATLAS_TEAM_EVAL_HOME, a small task folder, and an agent that writes a
canned event stream instead of running. Nothing here starts an agent, Atlas or a network call."""
import argparse
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import team_eval as te  # noqa: E402


def claude_events(arm: str, subtype: str = "success", cost: float = 0.5) -> list[dict]:
    """A Claude Code session that called no tools: its start event, with the tools the arm should have, and its
    result."""
    atlas = arm != "without"
    return [{"type": "system", "subtype": "init", "model": "claude-sonnet-5",
             "tools": ["Read", "Grep", "Glob"] + (["mcp__atlas__atlas_map"] if atlas else []),
             "mcp_servers": [{"name": "atlas", "status": "connected"}] if atlas else []},
            {"type": "result", "subtype": subtype, "is_error": subtype != "success", "total_cost_usd": cost,
             "duration_ms": 1000, "usage": {"input_tokens": 1, "output_tokens": 1}}]


class Fakes(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.patch(te, "HOME", self.tmp / "home")
        self.repo = self.tmp / "repo"
        (self.repo / "src").mkdir(parents=True)
        (self.repo / "src" / "app.py").write_text("x = 1\n")
        (self.repo / "README.md").write_text("hello\n")
        self.run_dir = te.HOME / "runs" / "r1"
        self.run_dir.mkdir(parents=True)
        self.events: list[dict] = []  # what the fake agent writes to its event stream
        self.exit = 0
        self.sessions: list[dict] = []  # each session the fake agent "ran": its command, folder, env, ...
        self.patch(te, "run_watched", self.fake_run)
        self.patch(te, "start_index", lambda work, timeout=900: None)
        self.patch(te, "stop_index", lambda work: True)
        nothing = str(self.tmp / "not-installed")  # a real OpenCode or Claude Code must never run in a test
        self.patch(te, "opencode_bin", lambda: nothing)
        self.patch(te, "claude_bin", lambda: nothing)
        self.patch(te, "opencode_export", lambda sid, env: None)
        # OpenCode's resolved MCP servers: just the session's own settings file
        self.patch(te, "opencode_mcp", lambda work, env: json.loads(Path(env["OPENCODE_CONFIG"]).read_text()).get(
            "mcp", {}))

    def patch(self, obj, name, value):
        p = mock.patch.object(obj, name, value)
        p.start()
        self.addCleanup(p.stop)

    def fake_run(self, cmd, work, env, fo, fe, out, limit, stall, claude=False, **kw):
        """self.events: the events to write, or a function of the session's folder (named <task>-<arm>) that
        returns them."""
        self.sessions.append({"cmd": cmd, "work": work, "env": env, **kw})
        events = self.events(work) if callable(self.events) else self.events
        fo.write("".join(json.dumps(e) + "\n" for e in events))
        fo.flush()
        return self.exit

    def cycle(self, tasks: list[dict], agent: str = "claude", ids: str | None = None, atlas_state: dict | None = None,
              **cfg) -> dict:
        """One round of te.cycle over `tasks` (entries of a tasks file); returns the saved state."""
        atlas_state = atlas_state or {"pull_failed": False, "local_changes": False}
        te.HOME.mkdir(parents=True, exist_ok=True)
        tasks_file = self.tmp / "tasks.json"
        tasks_file.write_text(json.dumps(tasks))
        (te.HOME / "config.json").write_text(json.dumps({"tasks": str(tasks_file), "post": False, **cfg}))
        self.patch(te, "mac_can_sleep", lambda: None)
        self.patch(te, "claude_wait", lambda cfg, state, paced: None)
        self.patch(te, "update_atlas", lambda: ("abc1234", "Use Atlas.", atlas_state))
        self.patch(te.time, "sleep", lambda s: None)
        model = "opencode/big-pickle" if agent == "opencode" else None
        te.cycle(argparse.Namespace(agent=agent, model=model, tasks=None, ids=ids, post=False))
        return te.load_state()

    def task(self, kind="question", **kw) -> dict:
        body = "Fix the bug." if kind == "fix" else "Where is x set?"
        return {"kind": kind, "orig": self.repo, "star": ["src/app.py"], "difficulty": "easy", "wording": "plain",
                "body": body, **kw}

    def run_arm(self, arm="without", agent="opencode", task=None, attempt=1, pid="Q01", **cfg) -> dict:
        """One session; a task without a snapshot gets one first, as a round would take it."""
        task = task or self.task()
        if "snap" not in task:
            task["snap"] = te.take_snapshot(pid, task["orig"])
        model = "opencode/big-pickle" if agent == "opencode" else "sonnet"
        return te.run_arm(task, pid, arm, agent, model, self.run_dir, "abc1234", "Use Atlas.", {**te.DEFAULTS, **cfg},
                          attempt)
