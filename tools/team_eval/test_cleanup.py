"""Cleanup after a session: an index is deleted only once its Atlas daemon has exited, and an agent that is stopped
takes everything it started with it. Run: python tools/team_eval/test_cleanup.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import team_eval as te  # noqa: E402
from testkit import Fakes  # noqa: E402


def hold_lock(path: Path) -> int:
    """Lock a daemon.lock the way a running Atlas daemon does; closing the descriptor lets go."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


def gone(pid: int, wait: float = 10) -> bool:
    end = time.time() + wait
    while time.time() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


class TheDaemon(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        for name, value in (("HOME", self.tmp / "home"), ("DAEMON_EXIT_SECS", 0.3)):
            p = mock.patch.object(te, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.work = te.HOME / "work" / "Q01-with"
        self.work.mkdir(parents=True)
        self.idx = te.index_dir(self.work)
        self.idx.mkdir(parents=True)
        (self.idx / "index.bin").write_text("x")

    def daemon(self) -> int:
        fd = hold_lock(self.idx / "daemon.lock")
        self.addCleanup(lambda: self.end(fd))
        return fd

    @staticmethod
    def end(fd: int) -> None:
        try:
            os.close(fd)
        except OSError:  # already ended
            pass

    def test_the_index_is_kept_when_atlas_stop_times_out_and_the_daemon_still_runs(self):
        self.daemon()
        with mock.patch.object(te, "atlas", side_effect=subprocess.TimeoutExpired("atlas stop", 120)):
            self.assertFalse(te.stop_index(self.work))
        self.assertTrue((self.idx / "index.bin").exists())

    def test_the_index_is_kept_when_atlas_stop_fails_and_the_daemon_still_runs(self):
        self.daemon()
        with mock.patch.object(te, "atlas", return_value=subprocess.CompletedProcess([], 1, "", "")):
            self.assertFalse(te.stop_index(self.work))
        self.assertTrue((self.idx / "index.bin").exists())

    def test_the_index_is_deleted_once_the_daemon_has_exited(self):
        self.end(self.daemon())  # the daemon ends: the system lets go of its lock
        with mock.patch.object(te, "atlas", return_value=subprocess.CompletedProcess([], 0, "", "")):
            self.assertTrue(te.stop_index(self.work))
        self.assertFalse(self.idx.exists())

    def test_a_new_index_is_not_started_over_one_whose_daemon_still_runs(self):
        self.daemon()
        calls = []
        with mock.patch.object(te, "atlas", side_effect=lambda *a, **k: calls.append(a[0]) or
                               subprocess.CompletedProcess([], 0, "", "")):
            self.assertIsNotNone(te.start_index(self.work, timeout=1))
        self.assertNotIn("start", calls)
        self.assertTrue((self.idx / "index.bin").exists())


class TheWorkFolder(Fakes):
    def test_it_is_kept_while_atlas_still_runs_on_it(self):
        self.patch(te, "stop_index", lambda work: False)
        self.run_arm("with")
        self.assertTrue((te.HOME / "work" / "Q01-with").exists())

    def test_a_session_is_not_started_on_a_folder_atlas_still_runs_on(self):
        (te.HOME / "work" / "Q01-with").mkdir(parents=True)
        self.patch(te, "stop_index", lambda work: False)
        meta = self.run_arm("with")
        self.assertFalse(meta["ok"])
        self.assertEqual(self.sessions, [])

    def test_it_is_deleted_when_atlas_has_stopped(self):
        self.run_arm("with")
        self.assertFalse((te.HOME / "work" / "Q01-with").exists())


class TheAgent(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        p = mock.patch.object(te, "WATCH_SECS", 0.2)
        p.start()
        self.addCleanup(p.stop)

    @unittest.skipIf(os.name == "nt", "process groups are POSIX; Windows is checked with a fake below")
    def test_a_timeout_stops_the_agent_and_everything_it_started(self):
        pidfile = self.tmp / "child.pid"
        agent = [sys.executable, "-c", "import subprocess, sys, time\n"
                 "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
                 f"open({str(pidfile)!r}, 'w').write(str(c.pid))\ntime.sleep(600)\n"]
        out = self.tmp / "s.jsonl"
        with open(out, "w") as fo, open(str(out) + ".err", "w") as fe:
            self.assertEqual(te.run_watched(agent, self.tmp, None, fo, fe, out, limit=1, stall=600), "timeout")
        self.assertTrue(gone(int(pidfile.read_text())), "the agent's child process is still running")

    def test_on_windows_the_agent_starts_in_a_group_of_its_own(self):
        with mock.patch.object(te, "WINDOWS", True):
            self.assertEqual(te.group_kwargs(), {"creationflags": 0x200})  # CREATE_NEW_PROCESS_GROUP
        with mock.patch.object(te, "WINDOWS", False):
            self.assertEqual(te.group_kwargs(), {"start_new_session": True})

    def test_on_windows_the_whole_process_tree_is_stopped(self):
        class Running:
            pid, returncode = 4321, None
            poll = lambda self: self.returncode
            kill = lambda self: None
            wait = lambda self, timeout=None: 0

        calls = []
        with mock.patch.object(te, "WINDOWS", True), \
                mock.patch.object(te.subprocess, "run", side_effect=lambda cmd, **k: calls.append(cmd)):
            te.kill_tree(Running())
        self.assertEqual(calls, [["taskkill", "/T", "/F", "/PID", "4321"]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
