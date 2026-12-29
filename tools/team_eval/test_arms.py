"""Rounds run two ways by default, without Atlas and with Atlas (not told to use it); "told" (with the setup guide's
instruction) runs only when the config still names it. Every text that counts or lists the ways follows the ways a
round ran. Run: python tools/team_eval/test_arms.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakcheck  # noqa: E402
import team_eval as te  # noqa: E402
from testkit import Fakes, claude_events  # noqa: E402

HERE = Path(__file__).resolve().parent
TASK = {"question": "Where is x set?", "files": ["src/app.py"]}


class Round(Fakes):
    def round(self, fail: str = "", **cfg) -> str:
        """One round on one question; the session named `fail` (as "Q01-with") ends with an error."""
        self.events = lambda work: claude_events(work.name.split("-", 1)[1],
                                                 "error_during_execution" if work.name == fail else "success")
        self.state = self.cycle([{"folder": str(self.repo), **TASK}], **cfg)
        post = (te.HOME / "posts" / self.state["cycles"][-1]["draft"]).read_text()
        self.assertEqual(leakcheck.check(post, strip=te.model_strip(["sonnet", "claude-sonnet-5"]) + [te.OS_NAME]),
                         [])
        return post


class TwoWays(Round):
    def test_two_ways_are_the_default(self):
        self.assertEqual(te.DEFAULTS["arms"], ["without", "with"])

    def test_a_default_round_runs_each_task_two_ways_and_records_them(self):
        self.round()
        self.assertEqual([s["work"].name for s in self.sessions], ["Q01-without", "Q01-with"])
        self.assertEqual(self.state["cycles"][-1]["arms"], ["without", "with"])

    def test_the_header_names_the_two_ways(self):
        self.assertIn("1 question, each run two ways, each in a fresh copy of one frozen snapshot of its folder: "
                      "without Atlas; with Atlas, not told to use it. Cells read without / with. ", self.round())

    def test_the_summary_says_nothing_of_the_guides_instruction(self):
        post = self.round()
        self.assertIn("- Atlas called when not told to: 0 of 1 sessions (none).\n", post)
        self.assertIn("- Atlas errors when not told to use it: none.\n", post)
        self.assertNotIn("instruction", post)
        self.assertNotIn("told /", post)

    def test_a_task_left_out_needs_both_sessions(self):
        self.assertIn("a task counts only when both sessions finished on the same model.", self.round("Q01-with"))


class ThreeWays(Round):
    def test_told_still_runs_when_the_config_names_it(self):
        post = self.round(arms=["without", "with", "told"])
        self.assertEqual([s["work"].name for s in self.sessions], ["Q01-without", "Q01-with", "Q01-told"])
        self.assertIn("each run three ways, each in a fresh copy of one frozen snapshot of its folder: without Atlas; "
                      "with Atlas, not told to use it; with Atlas and the setup guide's instruction. Cells read "
                      "without / with / told. ", post)
        self.assertIn("(none). With the guide's instruction: 0 of 1 (none).", post)
        self.assertIn("- Atlas errors when not told to use it: none. With the guide's instruction: none.", post)

    def test_a_task_left_out_needs_all_three_sessions(self):
        self.assertIn("a task counts only when all three sessions finished on the same model.",
                      self.round("Q01-told", arms=["without", "with", "told"]))


class Guide(unittest.TestCase):
    def test_the_readme_describes_two_ways(self):
        text = (HERE / "README.md").read_text(encoding="utf-8")
        self.assertIn("two ways", text)
        for old in ("three ways", "all three", "setup guide's suggested instruction"):
            self.assertNotIn(old, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
