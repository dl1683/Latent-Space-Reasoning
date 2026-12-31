"""Each task is copied once, before its first session, into a frozen snapshot: every session and retry starts from a
copy of it that is checked against it, fix diffs compare with it, and the log counts its files, so an edit to the
task's folder during a round cannot reach some ways and not others. Run: python tools/team_eval/test_snapshot.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakcheck  # noqa: E402
import team_eval as te  # noqa: E402
from testkit import Fakes, claude_events  # noqa: E402


def files_under(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


class Capture(Fakes):
    def test_the_snapshot_holds_the_folders_files_and_their_digests(self):
        snap = te.take_snapshot("Q01", self.repo)
        self.assertEqual(sorted(snap["files"]), ["README.md", "src/app.py"])
        self.assertEqual(files_under(snap["dir"]), {"README.md", "src/app.py"})
        self.assertEqual(set(snap["digests"]), {"README.md", "src/app.py"})

    def test_a_folder_that_changes_during_the_copy_is_copied_again(self):
        real, calls = te.copy_folder, []

        def copy_while_edited(src, dst, files=None):
            calls.append(src)
            if len(calls) == 1:
                (self.repo / "src" / "app.py").write_text("x = 2\n")  # someone saves a file meanwhile
            return real(src, dst, files)

        self.patch(te, "copy_folder", copy_while_edited)
        snap = te.take_snapshot("Q01", self.repo)
        self.assertEqual(len(calls), 2)
        self.assertEqual((snap["dir"] / "src" / "app.py").read_text(), "x = 2\n")

    def test_a_file_added_during_the_copy_means_another_copy(self):
        real, calls = te.copy_folder, []

        def copy_while_added(src, dst, files=None):
            calls.append(src)
            if len(calls) == 1:
                (self.repo / "new.txt").write_text("new")
            return real(src, dst, files)

        self.patch(te, "copy_folder", copy_while_added)
        self.assertIn("new.txt", te.take_snapshot("Q01", self.repo)["files"])
        self.assertEqual(len(calls), 2)

    def test_a_folder_that_keeps_changing_leaves_its_task_out(self):
        real, n = te.copy_folder, [0]

        def copy_while_edited(src, dst, files=None):
            n[0] += 1
            (self.repo / "src" / "app.py").write_text(f"x = {n[0] + 10}\n")
            return real(src, dst, files)

        self.patch(te, "copy_folder", copy_while_edited)
        with self.assertRaises(te.FolderError):
            te.take_snapshot("Q01", self.repo)
        self.assertFalse((te.HOME / "snapshots" / "Q01").exists())


class Sessions(Fakes):
    def test_a_session_starts_from_the_snapshot_not_the_live_folder(self):
        task = self.task(snap=te.take_snapshot("Q01", self.repo))
        (self.repo / "src" / "app.py").write_text("edited after the snapshot\n")
        (self.repo / "late.txt").write_text("late")
        seen = []
        self.events = lambda work: seen.append(((work / "src" / "app.py").read_text(), files_under(work))) or []
        self.run_arm(task=task)
        self.assertEqual(seen, [("x = 1\n", {"README.md", "src/app.py"})])

    def test_a_no_op_fix_shows_no_edit_when_the_live_folder_changes_mid_session(self):
        task = self.task("fix", snap=te.take_snapshot("T01", self.repo))

        def edit_live_folder(work):
            (self.repo / "src" / "app.py").write_text("x = 3\n")
            return claude_events("without")

        self.events = edit_live_folder
        meta = self.run_arm(task=task, agent="claude", pid="T01")
        self.assertEqual((meta["diff"]["modified"], meta["diff"]["added"], meta["diff"]["deleted"]), (0, 0, 0))

    def test_a_copy_that_differs_from_the_snapshot_does_not_start(self):
        snap = te.take_snapshot("Q01", self.repo)
        (snap["dir"] / "src" / "app.py").write_text("tampered\n")
        meta = self.run_arm(task=self.task(snap=snap))
        self.assertEqual((meta["ok"], meta["parity"]), (False, False))
        self.assertEqual(self.sessions, [])

    def test_a_copy_that_matches_is_marked(self):
        self.events = [{"type": "step_finish", "sessionID": "ses_x", "part": {"reason": "stop", "tokens": {}}}]
        meta = self.run_arm(task=self.task(snap=te.take_snapshot("Q01", self.repo)))
        self.assertEqual((meta["ok"], meta["parity"]), (True, True))


class OneRound(Fakes):
    def setUp(self):
        super().setUp()
        self.seen = []

        def session(work):
            self.seen.append((work.name, (work / "src" / "app.py").read_text(), files_under(work)))
            (self.repo / "src" / "app.py").write_text(f"x = {len(self.seen) + 1}\n")  # the folder keeps changing
            (self.repo / f"extra{len(self.seen)}.txt").write_text("x")
            return claude_events(work.name.split("-", 1)[1])

        self.events = session
        self.state = self.cycle([{"folder": str(self.repo), "question": "Where?", "files": ["src/app.py"]}],
                                arms=["without", "with", "told"])
        self.post = (te.HOME / "posts" / self.state["cycles"][-1]["draft"]).read_text()

    def test_every_way_sees_the_same_files(self):
        self.assertEqual([w for w, _, _ in self.seen], ["Q01-without", "Q01-with", "Q01-told"])
        self.assertEqual({(c, frozenset(f)) for _, c, f in self.seen},
                         {("x = 1\n", frozenset({"README.md", "src/app.py"}))})

    def test_the_log_counts_the_snapshot_and_says_every_session_matched_it(self):
        self.assertEqual(self.state["cycles"][-1]["complete"], ["Q01"])
        self.assertIn("- Same frozen copy of the folder for every session: yes", self.post)
        self.assertEqual(leakcheck.check(self.post, strip=te.model_strip(["sonnet", "claude-sonnet-5"]) +
                                         [te.OS_NAME]), [])

    def test_the_snapshot_is_removed_after_its_task(self):
        self.assertFalse((te.HOME / "snapshots" / "Q01").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
