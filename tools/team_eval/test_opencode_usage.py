"""OpenCode's json event stream has a step_finish for every turn that called tools but none for the final answer, so
tokens, requests and whether the session finished come from `opencode export` of the session, and from the stream only
when no export can be had. Run: python tools/team_eval/test_opencode_usage.py
"""
import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import behavior  # noqa: E402
import team_eval as te  # noqa: E402
from testkit import Fakes  # noqa: E402

WORK = Path("/nonexistent/work/Q01-without")
KNOWN = {"src/app.py", "README.md"}
TOOL_TURN = {"input": 100, "output": 10, "reasoning": 5, "cache": {"read": 50, "write": 0}}  # 165 tokens
ANSWER_TURN = {"input": 300, "output": 40, "reasoning": 0, "cache": {"read": 0, "write": 0}}  # 340 tokens


def events(tool_turns: int, final_step_finish: bool = False) -> list[dict]:
    """`opencode run --format json` events: tool_turns turns that read a file, then the answer; as OpenCode writes
    them, the answer turn has no step_finish."""
    ev = []
    for n in range(tool_turns):
        ev += [{"type": "step_start", "sessionID": "ses_abc", "part": {"messageID": f"msg_{n}"}},
               {"type": "tool_use", "sessionID": "ses_abc", "part": {"tool": "read", "messageID": f"msg_{n}", "state": {
                   "status": "completed", "input": {"filePath": str(WORK / "src/app.py")}, "output": "1: x = 1"}}},
               {"type": "step_finish", "sessionID": "ses_abc", "part": {"reason": "tool-calls", "tokens": TOOL_TURN}}]
    ev += [{"type": "step_start", "sessionID": "ses_abc", "part": {"messageID": "msg_a"}},
           {"type": "text", "sessionID": "ses_abc", "part": {"text": "x is set in one file."}}]
    if final_step_finish:
        ev.append({"type": "step_finish", "sessionID": "ses_abc", "part": {"reason": "stop", "tokens": ANSWER_TURN}})
    return ev


def export(*turns) -> dict:
    """`opencode export` JSON: turns = [(finish, tokens)], one per assistant message."""
    msgs = [{"info": {"role": "user", "id": "msg_u"}, "parts": []}]
    for n, (finish, tokens) in enumerate(turns):
        info = {"role": "assistant", "id": f"msg_{n}", "providerID": "opencode", "modelID": "big-pickle",
                "tokens": tokens}
        if finish:
            info["finish"] = finish
        msgs.append({"info": info, "parts": []})
    return {"info": {"id": "ses_abc"}, "messages": msgs}


EMPTY = {"input": 0, "output": 0, "reasoning": 0, "cache": {"read": 0, "write": 0}}


class FromTheExport(unittest.TestCase):
    def setUp(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        self.stream = tmp / "s.jsonl"

    def parse(self, ev, usage=None):
        self.stream.write_text("".join(json.dumps(e) + "\n" for e in ev))
        return behavior.parse_opencode(self.stream, WORK, KNOWN, behavior.Labels(set()), usage)

    def test_the_final_answer_turn_is_counted(self):
        usage = behavior.opencode_usage(export(("tool-calls", TOOL_TURN), ("stop", ANSWER_TURN)))
        r = self.parse(events(1), usage)
        self.assertEqual((r["requests"], r["tokens"], r["out_tokens"], r["ok"]), (2, 165 + 340, 55, True))

    def test_the_stream_alone_misses_it(self):
        r = self.parse(events(1))
        self.assertEqual((r["requests"], r["tokens"], r["ok"]), (1, 165, False))

    def test_a_session_that_only_answered_made_one_request_and_finished(self):
        usage = behavior.opencode_usage(export(("stop", ANSWER_TURN)))
        r = self.parse(events(0), usage)
        self.assertEqual((r["requests"], r["tokens"], r["ok"]), (1, 340, True))

    def test_the_final_model_and_status_come_from_the_last_turn(self):
        usage = behavior.opencode_usage(export(("tool-calls", TOOL_TURN), ("stop", ANSWER_TURN)))
        self.assertEqual((usage["model"], usage["finish"]), ("opencode/big-pickle", "stop"))

    def test_a_session_stopped_mid_turn_did_not_finish(self):
        # a stalled session leaves an empty last message, with no finish and no tokens
        usage = behavior.opencode_usage(export(("tool-calls", TOOL_TURN), (None, EMPTY)))
        self.assertEqual((usage["requests"], usage["tokens"], usage["finish"], usage["ok"]), (1, 165, None, False))

    def test_an_export_without_messages_is_no_export(self):
        self.assertIsNone(behavior.opencode_usage({"info": {}}))
        self.assertIsNone(behavior.opencode_usage(None))


class InTheRunner(Fakes):
    def test_a_session_that_only_answered_counts_as_finished(self):
        self.events = events(0)
        self.patch(te, "opencode_export", lambda sid, env: export(("stop", ANSWER_TURN)))
        meta = self.run_arm()
        self.assertEqual((meta["ok"], meta["finish"], meta["final_model"]), (True, "stop", "opencode/big-pickle"))

    def test_the_log_counts_the_final_turn(self):
        self.events = events(1)
        seen = []
        self.patch(te, "opencode_export", lambda sid, env: seen.append(sid) or export(("tool-calls", TOOL_TURN),
                                                                                     ("stop", ANSWER_TURN)))
        task = self.task()
        self.run_arm(task=task)
        self.assertEqual(seen, ["ses_abc"])
        text, sums = te.render_runs(self.run_dir, "opencode", "opencode/big-pickle", "abc1234", ["without"], ["Q01"],
                                    [], dt.datetime(2026, 12, 30, 1, 0), {"Q01": task})
        self.assertEqual(sums[0]["arms"]["without"]["tokens"], 165 + 340)
        self.assertIn("1 tool calls, 2 model requests, 505 tokens", text)

    def test_without_an_export_the_stream_still_decides(self):
        self.events = events(1)
        self.patch(te, "opencode_export", lambda sid, env: None)
        meta = self.run_arm()
        self.assertTrue(meta["ok"])
        self.assertNotIn("finish", meta)

    def test_a_retry_does_not_reuse_the_failed_attempt_export(self):
        self.events = events(1)
        self.patch(te, "opencode_export", lambda sid, env: export(("tool-calls", TOOL_TURN), (None, EMPTY)))
        self.assertFalse(self.run_arm()["ok"])
        self.patch(te, "opencode_export", lambda sid, env: None)
        self.run_arm(attempt=2)
        self.assertFalse((self.run_dir / "Q01.without.usage.json").exists())


@unittest.skipIf(os.name == "nt", "the fake OpenCode is a POSIX script")
class TheExportCommand(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def fake_cli(self, code: int, stdout: str) -> str:
        exe = self.tmp / "opencode"
        exe.write_text(f"#!{sys.executable}\nimport sys\nsys.stderr.write('Exporting session: ' + sys.argv[2] + '\\n')\n"
                       f"assert sys.argv[1] == 'export'\nprint({stdout!r})\nsys.exit({code})\n")
        exe.chmod(0o755)
        return str(exe)

    def test_it_reads_the_json_opencode_prints(self):
        cli = self.fake_cli(0, json.dumps(export(("stop", ANSWER_TURN))))
        with mock.patch.object(te, "opencode_bin", lambda: cli):
            self.assertEqual(te.opencode_export("ses_abc", dict(os.environ))["info"]["id"], "ses_abc")

    def test_a_failed_export_gives_none(self):
        cli = self.fake_cli(1, "Session not found")
        with mock.patch.object(te, "opencode_bin", lambda: cli):
            self.assertIsNone(te.opencode_export("ses_abc", dict(os.environ)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
