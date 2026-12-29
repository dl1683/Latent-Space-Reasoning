"""A Claude session that hits --max-budget-usd did not finish: it is kept apart from the finished ones, not retried,
and what it spent is still counted. Run: python tools/team_eval/test_budget.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakcheck  # noqa: E402
import team_eval as te  # noqa: E402
from testkit import Fakes, claude_events  # noqa: E402


class OneSession(Fakes):
    def test_a_session_that_hit_the_budget_did_not_finish_but_its_spend_is_kept(self):
        self.events, self.exit = claude_events("with", "error_max_budget_usd", 2.03), 1
        meta = self.run_arm("with", agent="claude")
        self.assertEqual((meta["ok"], meta["status"], meta["cost_usd"]), (False, "budget_exceeded", 2.03))

    def test_a_finished_session_is_completed(self):
        self.events = claude_events("with", "success", 0.4)
        meta = self.run_arm("with", agent="claude")
        self.assertEqual((meta["ok"], meta["status"], meta["cost_usd"]), (True, "completed", 0.4))

    def test_a_session_with_no_result_failed(self):
        self.events, self.exit = claude_events("with")[:1], "stalled"
        meta = self.run_arm("with", agent="claude")
        self.assertEqual((meta["ok"], meta["status"]), (False, "failed"))


class OneRound(Fakes):
    def setUp(self):
        super().setUp()
        self.events = lambda work: claude_events(work.name.split("-", 1)[1], *(
            ("error_max_budget_usd", 2.03) if work.name == "T01-with" else ("success", 0.5)))
        self.state = self.cycle([{"folder": str(self.repo), "report": "It breaks.", "files": ["src/app.py"]}],
                                arms=["without", "with", "told"])
        self.post = (te.HOME / "posts" / self.state["cycles"][-1]["draft"]).read_text()

    def test_a_session_that_hit_the_budget_is_not_retried_and_its_task_is_left_out(self):
        self.assertEqual([s["work"].name for s in self.sessions], ["T01-without", "T01-with"])
        self.assertEqual(self.state["cycles"][-1]["complete"], [])

    def test_the_round_keeps_the_spend_of_every_session(self):
        self.assertEqual(self.state["cycles"][-1]["spend_usd"], {"without": 0.5, "with": 2.03, "told": 0})
        self.assertEqual(self.state["cycles"][-1]["budget_exceeded"], ["T01 with"])
        self.assertEqual(self.state["runs"][-1]["spend_usd"], 2.53)

    def test_the_log_says_which_session_hit_the_cap_and_what_every_session_spent(self):
        self.assertIn("- Hit the budget cap: T01 with. A session that hits it is left out of the table, but its "
                      "spend is counted.", self.post)
        self.assertIn("- Spend, every session and retry included: $0.50 / $2.03 / $0.00.", self.post)
        self.assertEqual(leakcheck.check(self.post, strip=te.model_strip(["sonnet", "claude-sonnet-5"]) +
                                         [te.OS_NAME]), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
