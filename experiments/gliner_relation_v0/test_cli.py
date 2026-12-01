"""The resident JSON-lines service must survive malformed client requests."""
from io import StringIO
import json
import unittest

from .cli import Harness, serve


class MinimalWorld:
    world_pin = "world"
    model_pin = "model"
    manifest = {"relations": ["relation"]}
    counters = {"encoder_attempts": 0, "tokenizer_attempts": 0}

    def read_exact(self, *_):
        raise AssertionError("A malformed locator must not reach the audit reader")


class ProtocolTests(unittest.TestCase):
    def test_invalid_locator_does_not_open_source_or_kill_service(self):
        source = StringIO('{"id":1,"op":"read","candidate":null}\n'
                          '{"id":2,"op":"status"}\n')
        output = StringIO()
        serve(Harness(MinimalWorld(), "/not-a-source-store"), source, output)
        failed, status = [json.loads(row) for row in output.getvalue().splitlines()]
        self.assertFalse(failed["ok"])
        self.assertIn("source locator object", failed["error"])
        self.assertEqual(failed["id"], 1)
        self.assertTrue(status["ok"])
        self.assertEqual(status["id"], 2)
        self.assertEqual(status["result"]["source_opens"], 0)

    def test_bad_json_and_non_object_do_not_kill_service(self):
        output = StringIO()
        serve(Harness(MinimalWorld()), StringIO('not-json\n[]\n{"op":"status"}\n'), output)
        replies = [json.loads(row) for row in output.getvalue().splitlines()]
        self.assertEqual([row["ok"] for row in replies], [False, False, True])


if __name__ == "__main__":
    unittest.main()
