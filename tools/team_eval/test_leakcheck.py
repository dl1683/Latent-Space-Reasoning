"""Words the logs themselves write must pass the leak check, or a whole round is held back.
Run: python tools/team_eval/test_leakcheck.py
"""
import sys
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


if __name__ == "__main__":
    unittest.main()
