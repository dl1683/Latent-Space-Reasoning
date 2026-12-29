"""Fakes shared by the tests: a temporary ATLAS_TEAM_EVAL_HOME, a small task folder, and an agent that writes a
canned event stream instead of running. Nothing here starts an agent, Atlas or a network call."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import team_eval as te  # noqa: E402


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
        self.sessions.append({"cmd": cmd, "work": work, "env": env, **kw})
        fo.write("".join(json.dumps(e) + "\n" for e in self.events))
        fo.flush()
        return self.exit

    def task(self, kind="question", **kw) -> dict:
        body = "Fix the bug." if kind == "fix" else "Where is x set?"
        return {"kind": kind, "orig": self.repo, "star": ["src/app.py"], "difficulty": "easy", "wording": "plain",
                "body": body, **kw}

    def run_arm(self, arm="without", agent="opencode", task=None, attempt=1, pid="Q01", **cfg) -> dict:
        model = "opencode/big-pickle" if agent == "opencode" else "sonnet"
        return te.run_arm(task or self.task(), pid, arm, agent, model, self.run_dir, "abc1234", "Use Atlas.",
                          {**te.DEFAULTS, **cfg}, attempt)
