"""Small portability fixes: the Atlas install marker belongs to one Python environment; a failed `git pull` or local
changes in the Atlas checkout are recorded and shown, so a round names exactly what it tested; on Windows OpenCode
runs as its own program, with the prompt on stdin. Run: python tools/team_eval/test_portability.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakcheck  # noqa: E402
import team_eval as te  # noqa: E402
from testkit import Fakes, claude_events  # noqa: E402

REAL_OPENCODE_BIN = te.opencode_bin  # Fakes replaces it in each test


class UpdateAtlas(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.checkout = self.tmp / "checkout"
        self.checkout.mkdir()
        self.pull, self.status, self.installs = 0, "", []
        for name, value in (("HOME", self.tmp / "home"), ("TOOL_REPO", self.checkout),
                            ("atlas_checkout", lambda: self.checkout), ("sh", self.sh)):
            p = mock.patch.object(te, name, value)
            p.start()
            self.addCleanup(p.stop)
        te.HOME.mkdir()

    def sh(self, cmd, timeout=600, **kw):
        cmd = [str(c) for c in cmd]
        if "pip" in cmd:
            self.installs.append(sys.prefix)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if "rev-parse" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "abc1234\n", "")
        if "pull" in cmd:
            return subprocess.CompletedProcess(cmd, self.pull, "", "fatal: Not possible to fast-forward")
        if "status" in cmd:
            return subprocess.CompletedProcess(cmd, 0, self.status, "")
        raise AssertionError(cmd)

    def test_each_python_environment_installs_atlas_for_itself(self):
        with mock.patch.object(sys, "prefix", str(self.tmp / "venv-a")):
            te.update_atlas()
            te.update_atlas()
        with mock.patch.object(sys, "prefix", str(self.tmp / "venv-b")):
            te.update_atlas()
        self.assertEqual(self.installs, [str(self.tmp / "venv-a"), str(self.tmp / "venv-b")])

    def test_a_clean_up_to_date_checkout_has_nothing_to_note(self):
        self.assertEqual(te.update_atlas()[2], {"pull_failed": False, "local_changes": False})

    def test_a_failed_pull_is_recorded(self):
        self.pull = 1
        self.assertEqual(te.update_atlas()[2], {"pull_failed": True, "local_changes": False})

    def test_local_changes_are_recorded(self):
        self.status = " M atlas/engine.py\n"
        self.assertEqual(te.update_atlas()[2], {"pull_failed": False, "local_changes": True})


class RoundHeader(Fakes):
    def test_the_round_names_local_changes_and_a_failed_update(self):
        self.events = lambda work: claude_events(work.name.split("-", 1)[1])
        state = self.cycle([{"folder": str(self.repo), "question": "Where?", "files": ["src/app.py"]}],
                           atlas_state={"pull_failed": True, "local_changes": True})
        self.assertEqual((state["cycles"][-1]["atlas_pull_failed"], state["cycles"][-1]["atlas_local_changes"]),
                         (True, True))
        post = (te.HOME / "posts" / state["cycles"][-1]["draft"]).read_text()
        self.assertIn("### Round · Atlas `abc1234` with local changes (update failed) · ", post)
        self.assertEqual(leakcheck.check(post, strip=te.model_strip(["sonnet", "claude-sonnet-5"]) + [te.OS_NAME]),
                         [])


class OpenCodeOnWindows(Fakes):
    def test_the_program_behind_the_npm_shim_is_used(self):
        shim = self.tmp / "npm" / "opencode.CMD"
        native = self.tmp / "npm" / "node_modules" / "opencode-ai" / "bin" / "opencode.exe"
        native.parent.mkdir(parents=True)
        shim.write_text("@echo off")
        native.write_text("")
        self.patch(te, "opencode_bin", REAL_OPENCODE_BIN)
        with mock.patch.object(te, "WINDOWS", True), mock.patch.object(te.shutil, "which", lambda name: str(shim)):
            self.assertEqual(te.opencode_bin(), str(native))
            native.unlink()
            self.assertEqual(te.opencode_bin(), str(shim))

    def test_the_prompt_goes_on_stdin_not_on_the_command_line(self):
        self.events = [{"type": "step_finish", "sessionID": "ses_x", "part": {"reason": "stop", "tokens": {}}}]
        self.run_arm()
        prompt = "Where is x set?" + te.SUFFIX_Q
        self.assertNotIn(prompt, self.sessions[0]["cmd"])
        self.assertFalse(any("Where is x set?" in str(c) for c in self.sessions[0]["cmd"]))
        self.assertEqual(self.sessions[0]["stdin_text"], prompt)


class TheAgentsStdin(unittest.TestCase):
    def test_a_multi_line_prompt_reaches_the_agent_whole(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        out = tmp / "s.jsonl"
        agent = [sys.executable, "-c", "import sys; sys.stdout.write(sys.stdin.read())"]
        with mock.patch.object(te, "WATCH_SECS", 0.1), open(out, "w") as fo, open(str(out) + ".err", "w") as fe:
            code = te.run_watched(agent, tmp, None, fo, fe, out, limit=60, stall=60, stdin_text="line one\n\n\"two\"")
        self.assertEqual((code, out.read_text()), (0, "line one\n\n\"two\""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
