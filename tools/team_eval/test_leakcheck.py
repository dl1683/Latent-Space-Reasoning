"""Words the logs themselves write must pass the leak check, or a whole round is held back.
Run: python tools/team_eval/test_leakcheck.py
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import behavior  # noqa: E402
import leakcheck  # noqa: E402


class TemplateWords(unittest.TestCase):
    def test_invalid_tool_call_rows_pass(self):
        # an invalid call is logged as "tried <name>" for a name in behavior.KNOWN_TOOL_NAMES, else "tried an unknown name"
        for name in sorted(behavior.KNOWN_TOOL_NAMES) + ["an unknown name"]:
            row = f"| 20 | Invalid tool call |  | tried {name} | 23,127 |"
            self.assertEqual(leakcheck.check(row), [], name)

    def test_an_upper_case_file_extension_passes(self):
        # a question about Report.PDF is a pdf question; "PDF" in the header would hold the whole round back
        task = {"kind": "question", "star": ["mail/x/Report.PDF"], "difficulty": "medium", "wording": "plain"}
        md, summary = behavior.render_task("Q11", task, {}, {}, behavior.Labels(set(task["star"])), 700, "claude")
        self.assertEqual(summary["lang"], "pdf")
        self.assertEqual(leakcheck.check(md), [])


WORK = Path("/nonexistent/work/Q01-with")
ODD = ["(notes).md", "config.tenant123", "src/app.py"]  # a name in parentheses, a suffix that is a name of its own


def claude_stream(path: Path, calls) -> Path:
    """calls: [(tool name, input, reply)] -> a Claude Code stream-json file."""
    lines = []
    for n, (name, inp, out) in enumerate(calls, 1):
        lines.append({"type": "assistant", "message": {"id": f"m{n}", "usage": {"input_tokens": 10}, "content": [
            {"type": "tool_use", "id": f"t{n}", "name": name, "input": inp}]}})
        lines.append({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": f"t{n}", "content": out, "is_error": False}]}})
    lines.append({"type": "result", "subtype": "success", "total_cost_usd": 0.1, "usage": {}})
    path.write_text("\n".join(json.dumps(x) for x in lines))
    return path


class FileNames(unittest.TestCase):
    """A real file is always shown as F1, F2, ... with a known public extension, never by its own name or suffix."""

    def test_a_file_whose_name_starts_with_a_parenthesis_gets_a_label(self):
        self.assertEqual(behavior.Labels(set())("(notes).md"), "F1 (md)")

    def test_a_suffix_that_is_not_a_known_extension_is_not_shown(self):
        label = behavior.Labels({"config.tenant123"})
        self.assertEqual(label("config.tenant123"), "F1★ (other ext)")
        self.assertEqual(label("config.acme"), "F2 (other ext)")
        self.assertEqual(label("Makefile"), "F3 (no ext)")

    def test_the_tools_own_placeholders_still_read_as_words(self):
        label = behavior.Labels(set())
        self.assertEqual([label(p) for p in (behavior.OUTSIDE, behavior.SAVED, behavior.NEW)],
                         ["(file outside the task)", "(saved tool output)", "(new file)"])
        self.assertEqual(label.ids, {})

    def test_a_logged_session_on_such_files_shows_neither_names_nor_suffixes(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        task = {"kind": "fix", "star": ["config.tenant123"], "difficulty": "easy", "wording": "plain"}
        label = behavior.Labels(set(task["star"]))
        calls = [("Read", {"file_path": str(WORK / "(notes).md")}, "     1\tx"),
                 ("Grep", {"pattern": "x", "path": str(WORK)}, "(notes).md\nconfig.tenant123"),
                 ("Edit", {"file_path": str(WORK / "config.tenant123"), "old_string": "a", "new_string": "b"}, "ok"),
                 ("Read", {"file_path": "/elsewhere/(private).md"}, "     1\tx")]
        parsed = behavior.parse_claude(claude_stream(tmp / "s.jsonl", calls), WORK, set(ODD), label)
        md, summary = behavior.render_task("T01", task, {"with": parsed}, {"with": {}}, label, 3, "claude")
        for leak in ("notes", "tenant123", "private", ".md"):
            self.assertNotIn(leak, md)
        self.assertEqual(summary["lang"], "other")
        self.assertIn("(file outside the task)", md)
        self.assertEqual(leakcheck.check(md), [])

    def test_the_leak_check_flags_names_and_suffixes_that_get_through(self):
        for line in ("| 1 | Read | F1 (tenant123) | 3 lines | 5 |",   # a suffix dressed as a label
                     "| 1 | Read | F1 (acme) | 3 lines | 5 |",
                     "| T01 | bug fix, tenant123, easy, plain | 1 / 1 | 0 / 0 |",   # in the task type
                     "| T01 | bug fix, py/tenant123, easy, plain | 1 / 1 | 0 / 0 |",
                     "| 1 | Read | (notes).md | 3 lines | 5 |",   # a name made of allowed words
                     "| 1 | Read | notes.md | 3 lines | 5 |"):
            self.assertNotEqual(leakcheck.check(line), [], line)

    def test_known_extensions_still_pass(self):
        for line in ("| 1 | Read | F1★ (py), F2 (no ext), F3 (other ext), F4 (mp4) | 3 lines | 5 |",
                     "| T01 | bug fix, py/tsx, easy, plain | 1 / 1 | 0 / 0 |",
                     "| Q01 | question, other/pdf, unrated, plain | 1 / 1 | 0 / 0 |"):
            self.assertEqual(leakcheck.check(line), [], line)


if __name__ == "__main__":
    unittest.main()
