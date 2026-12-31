"""Each way a task runs sees only the task's files and only its own tools: the copy never takes untracked or hidden
settings files, and the session without Atlas never has Atlas. Run: python tools/team_eval/test_isolation.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import team_eval as te  # noqa: E402
from testkit import Fakes  # noqa: E402


def files_under(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


class Folder(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.src = self.tmp / "src"
        for rel in ("app.py", "docs/a.md", ".opencode/opencode.json", ".claude/settings.json", ".atlas/index.bin"):
            (self.src / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.src / rel).write_text(rel)

    def test_a_plain_folder_is_copied_without_settings_or_index_folders(self):
        # on a Mac this was `cp -R` of everything, hidden folders included
        self.assertIn(".opencode/opencode.json", files_under(self.src))
        copied = te.copy_folder(self.src, self.tmp / "dst")
        self.assertEqual(sorted(copied), ["app.py", "docs/a.md"])
        self.assertEqual(files_under(self.tmp / "dst"), {"app.py", "docs/a.md"})

    def test_a_checkout_git_cannot_list_is_not_copied_at_all(self):
        (self.src / ".git").mkdir()
        (self.src / "secret.env").write_text("TOKEN=x")
        with mock.patch.object(te, "sh", return_value=subprocess.CompletedProcess([], 128, "", "fatal")):
            with self.assertRaises(te.FolderError):
                te.copy_folder(self.src, self.tmp / "dst")
        self.assertFalse((self.tmp / "dst" / "secret.env").exists())

    def test_a_checkout_without_git_installed_is_not_copied_at_all(self):
        (self.src / ".git").mkdir()
        with mock.patch.object(te, "sh", side_effect=FileNotFoundError("git")):
            with self.assertRaises(te.FolderError):
                te.folder_files(self.src)

    @unittest.skipIf(shutil.which("git") is None, "needs git")
    def test_tracked_settings_folders_are_left_out_of_a_checkout_too(self):
        subprocess.run(["git", "init", "-q", str(self.src)], check=True)
        (self.src / "untracked.env").write_text("TOKEN=x")
        subprocess.run(["git", "-C", str(self.src), "add", "app.py", "docs", ".opencode", ".claude"], check=True)
        self.assertEqual(sorted(te.folder_files(self.src)), ["app.py", "docs/a.md"])

    @unittest.skipIf(os.name == "nt", "symbolic links need extra rights on Windows")
    def test_a_link_to_a_file_outside_the_folder_is_left_out(self):
        (self.tmp / "private.key").write_text("KEY")
        (self.src / "key.txt").symlink_to(self.tmp / "private.key")
        (self.src / "inside.md").symlink_to(self.src / "docs" / "a.md")
        self.assertEqual(sorted(te.folder_files(self.src)), ["app.py", "docs/a.md", "inside.md"])


class Run(Fakes):
    def test_a_folder_that_cannot_be_listed_leaves_its_task_out_before_any_session(self):
        self.patch(te, "folder_files", mock.Mock(side_effect=te.FolderError("git could not list the files")))
        state = self.cycle([{"folder": str(self.repo), "question": "Where?", "files": ["src/app.py"]}])
        self.assertEqual(state["cycles"][-1]["complete"], [])
        self.assertEqual(self.sessions, [])


class OpenCodeSettings(Fakes):
    """OpenCode merges its user settings under the session's own settings file, and a project's opencode.json over
    it. The fake below resolves them the same way `opencode debug config` does."""

    def setUp(self):
        super().setUp()
        self.user = {}  # MCP servers in the user's own OpenCode settings
        self.project = {"projsrv": {"type": "local", "command": ["x"]}}  # an opencode.json in the copied repo
        self.patch(te, "opencode_mcp", self.resolve)
        self.events = [{"type": "step_finish", "sessionID": "ses_x", "part": {"reason": "stop", "tokens": {}}}]

    def resolve(self, work, env):
        if self.user is None:
            return None  # the settings could not be read
        conf = json.loads(Path(env["OPENCODE_CONFIG"]).read_text())
        mcp = {k: dict(v) for k, v in self.user.items()}
        for k, v in (conf.get("mcp") or {}).items():
            mcp[k] = {**mcp.get(k, {}), **v}
        if env.get("OPENCODE_DISABLE_PROJECT_CONFIG") != "1":
            mcp.update(self.project)
        return mcp

    def test_a_projects_own_settings_are_not_loaded(self):
        env = te.opencode_env(self.tmp, self.tmp / "c.json")
        self.assertEqual(env["OPENCODE_DISABLE_PROJECT_CONFIG"], "1")
        with mock.patch.dict(os.environ, {"OPENCODE_CONFIG_CONTENT": '{"mcp": {}}', "OPENCODE_CONFIG_DIR": "/x"}):
            env = te.opencode_env(self.tmp, self.tmp / "c.json")
        self.assertNotIn("OPENCODE_CONFIG_CONTENT", env)
        self.assertNotIn("OPENCODE_CONFIG_DIR", env)

    def test_atlas_from_the_users_own_settings_is_switched_off_without_atlas(self):
        self.user = {"atlas": {"type": "local", "command": ["python", "-m", "atlas.entrypoint", "mcp", "/repo"]}}
        self.assertTrue(self.run_arm("without")["ok"])
        conf = json.loads((self.run_dir / "Q01.without.opencode.json").read_text())
        self.assertEqual(conf["mcp"], {"atlas": {"enabled": False}})
        self.assertEqual(len(self.sessions), 1)

    def test_with_atlas_the_session_gets_this_folders_atlas_only(self):
        self.user = {"other": {"type": "local", "command": ["y"]}}
        self.assertTrue(self.run_arm("with")["ok"])
        conf = json.loads((self.run_dir / "Q01.with.opencode.json").read_text())
        self.assertEqual(conf["mcp"]["other"], {"enabled": False})
        self.assertIn(str(te.HOME / "work" / "Q01-with"), conf["mcp"]["atlas"]["command"])

    def test_no_session_starts_when_the_settings_cannot_be_checked(self):
        self.user = None
        meta = self.run_arm("without")
        self.assertFalse(meta["ok"])
        self.assertEqual(self.sessions, [])


class ClaudeTools(Fakes):
    """Claude Code's start event lists the session's tools and MCP servers."""

    def claude(self, arm, tools, servers, subtype="success"):
        self.events = [{"type": "system", "subtype": "init", "model": "claude-sonnet-5", "tools": tools,
                        "mcp_servers": servers},
                       {"type": "result", "subtype": subtype, "is_error": False, "total_cost_usd": 0.5}]
        return self.run_arm(arm, agent="claude")

    ATLAS_TOOLS = ["mcp__atlas__atlas_map", "mcp__atlas__atlas_open"]

    def test_a_session_without_atlas_that_had_atlas_tools_does_not_count(self):
        meta = self.claude("without", ["Read", "Grep", "Glob", *self.ATLAS_TOOLS],
                           [{"name": "atlas", "status": "connected"}])
        self.assertFalse(meta["ok"])
        self.assertIn("error", meta)

    def test_a_session_with_atlas_whose_atlas_did_not_connect_does_not_count(self):
        self.assertFalse(self.claude("with", ["Read", "Grep", "Glob"], [{"name": "atlas", "status": "failed"}])["ok"])

    def test_a_session_with_another_mcp_server_does_not_count(self):
        meta = self.claude("with", ["Read", *self.ATLAS_TOOLS, "mcp__other__x"],
                           [{"name": "atlas", "status": "connected"}, {"name": "other", "status": "connected"}])
        self.assertFalse(meta["ok"])

    def test_sessions_with_the_right_tools_count(self):
        self.assertTrue(self.claude("without", ["Read", "Grep", "Glob"], [])["ok"])
        self.assertTrue(self.claude("with", ["Read", "Grep", "Glob", *self.ATLAS_TOOLS],
                                    [{"name": "atlas", "status": "connected"}])["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
