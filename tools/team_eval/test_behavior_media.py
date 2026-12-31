"""Tests for how the behaviour logs show what Atlas returned for media (audio, video, images, PDF pages) and the
errors it gave. Run: python tools/team_eval/test_behavior_media.py
"""
import datetime as dt
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import behavior  # noqa: E402
import leakcheck  # noqa: E402
import team_eval as te  # noqa: E402

WORK = Path("/nonexistent/work/M01-with")
KNOWN = {"recordings/call.wav", "videos/clip.mp4", "docs/a.pdf", "notes/x.txt"}
STAR = {"videos/clip.mp4"}
TASK = {"kind": "question", "star": sorted(STAR), "difficulty": "easy", "wording": "plain"}

MAP = json.dumps({
    "hits": [{"source_id": "notes/x.txt", "spans": [{"ptr_id": "p1", "locator": "notes/x.txt:L1-L5"}]}],
    "media": {"found": [
        {"ptr_id": "mptr:aaa#video:t=4.000", "source_id": "videos/clip.mp4", "modality": "video", "kind": "frame",
         "locator": "videos/clip.mp4#video:t=4.000", "text": "SECRET FRAME TEXT"},
        {"ptr_id": "mptr:bbb#audio:t=0-100", "source_id": "recordings/call.wav", "modality": "audio",
         "kind": "transcript", "locator": "recordings/call.wav#audio:t=0-100", "text": "SECRET SPEECH"}],
        "media_rev": 2, "trust_tier": "derived_untrusted", "files": []}})
OPEN_ERR = json.dumps({"error": "visual_unsupported_type", "source_id": "videos/clip.mp4",
                       "hint": "render=true shows only PNG, JPEG and WebP images and PDF pages"})
OPEN_AUDIO = json.dumps({"ptr_id": "mptr:bbb#audio:t=0-100", "source_id": "recordings/call.wav", "modality": "audio",
                         "locator": "recordings/call.wav#audio:t=0-100", "verified": True,
                         "trust_tier": "derived_untrusted", "transcription": {"text": "SECRET SPEECH"},
                         "transcript_verified": False, "observations": [{"text": "SECRET"}, {"text": "MORE"}]})
OPEN_UNSEEN = json.dumps({"ptr_id": "mptr:ccc#video:t=8.000", "source_id": "videos/clip.mp4", "modality": "video",
                          "locator": "videos/clip.mp4#video:t=8.000", "verified": True,
                          "observations": [{"text": "SECRET"}]})
MEDIA_CALLS = [
    ("mcp__atlas__atlas_map", {"query": "what was said on the call"}, MAP, False),
    ("mcp__atlas__atlas_open", {"ptr_id": "mptr:aaa#video:t=4.000", "render": True}, OPEN_ERR, False),
    ("mcp__atlas__atlas_open", {"ptr_id": "mptr:bbb#audio:t=0-100"}, OPEN_AUDIO, False),
    ("mcp__atlas__atlas_open", {"ptr_id": "mptr:ccc#video:t=8.000"}, OPEN_UNSEEN, False)]


def stream(calls, path: Path) -> Path:
    """calls: [(tool name, input, reply text, is_error)] -> a Claude Code stream-json file."""
    lines = []
    for n, (name, inp, out, err) in enumerate(calls, 1):
        lines.append({"type": "assistant", "message": {"id": f"m{n}", "usage": {"input_tokens": 10 * n},
                                                       "content": [{"type": "tool_use", "id": f"t{n}", "name": name,
                                                                    "input": inp}]}})
        lines.append({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": f"t{n}", "content": out, "is_error": err}]}})
    lines.append({"type": "result", "subtype": "success", "total_cost_usd": 0.1, "duration_ms": 1000,
                  "usage": {"input_tokens": 1, "output_tokens": 1}})
    path.write_text("\n".join(json.dumps(x) for x in lines))
    return path


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def parse(self, calls, name="s"):
        return behavior.parse_claude(stream(calls, self.tmp / f"{name}.jsonl"), WORK, KNOWN, behavior.Labels(STAR))

    def render(self, calls, arm="with"):
        return behavior.render_task("M01", TASK, {arm: self.parse(calls)}, {arm: {}}, behavior.Labels(STAR), 700,
                                    "claude")


class MediaPointers(Base):
    def test_the_map_step_keeps_the_media_pointers_it_returned(self):
        steps = self.parse(MEDIA_CALLS)["steps"]
        self.assertEqual(steps[0]["media_pointers"], [("videos/clip.mp4", "video"), ("recordings/call.wav", "audio")])

    def test_an_open_of_a_media_pointer_from_the_map_names_its_file_kind_and_what_came_back(self):
        s = self.parse(MEDIA_CALLS)["steps"][2]
        self.assertEqual(s["files"], ["recordings/call.wav"])
        self.assertEqual(s["detail"], "audio pointer from a map; file verified; transcript, not verified; 2 observations")
        self.assertFalse(s["error"])

    def test_an_open_that_asked_for_an_image_keeps_atlas_error_code(self):
        s = self.parse(MEDIA_CALLS)["steps"][1]
        self.assertEqual(s["files"], ["videos/clip.mp4"])
        self.assertEqual(s["detail"], "video pointer from a map; asked for an image")
        self.assertEqual((s["error"], s["error_code"]), (True, "visual_unsupported_type"))

    def test_an_open_of_a_pointer_not_seen_takes_its_file_from_the_reply(self):
        s = self.parse(MEDIA_CALLS)["steps"][3]
        self.assertEqual(s["files"], ["videos/clip.mp4"])
        self.assertEqual(s["detail"], "video pointer not seen in this session; file verified; 1 observation")

    def test_an_image_pointer_without_a_fragment_gets_its_kind_from_the_map(self):
        img_map = json.dumps({"hits": [], "media": {"found": [
            {"ptr_id": "mptr:ddd", "source_id": "docs/a.pdf", "modality": "image", "locator": "image"}]}})
        steps = self.parse([("mcp__atlas__atlas_map", {"query": "a b"}, img_map, False),
                            ("mcp__atlas__atlas_open", {"ptr_id": "mptr:ddd"}, json.dumps(
                                {"ptr_id": "mptr:ddd", "source_id": "docs/a.pdf", "modality": "image",
                                 "verified": True}), False)])["steps"]
        self.assertEqual(steps[1]["detail"], "image pointer from a map; file verified")

    def test_text_pointers_still_show_their_lines(self):
        steps = self.parse([MEDIA_CALLS[0], ("mcp__atlas__atlas_open", {"ptr_id": "p1"}, json.dumps(
            {"source_id": "notes/x.txt", "text": "SECRET"}), False)])["steps"]
        self.assertEqual((steps[1]["files"], steps[1]["detail"]), (["notes/x.txt"], "lines 1-5"))


class Rendering(Base):
    def test_the_map_row_lists_the_media_pointers_and_the_star_file_rank(self):
        md, _ = self.render(MEDIA_CALLS)
        self.assertIn("media: 2 pointers in 2 files; first ★ file at rank 1; #1 F2★ (mp4) video (opened later); "
                      "#2 F3 (wav) audio (opened later)", md)

    def test_an_open_that_failed_does_not_count_as_opening_the_file(self):
        md, summary = self.render(MEDIA_CALLS)
        arm = summary["arms"]["with"]
        self.assertEqual((arm["first_fix_step"], arm["star_opened"]), (4, 1))
        self.assertIn("video pointer from a map; asked for an image (error visual_unsupported_type)", md)

    def test_a_read_that_failed_does_not_count_either(self):
        _, summary = self.render([("Read", {"file_path": str(WORK / "videos/clip.mp4")}, "File too large", True),
                                  ("Read", {"file_path": str(WORK / "notes/x.txt")}, "     1\tx", False)])
        arm = summary["arms"]["with"]
        self.assertEqual((arm["first_fix_step"], arm["star_opened"], arm["files_read"]), (None, 0, 1))

    def test_atlas_errors_are_counted_by_tool_and_code(self):
        _, summary = self.render(MEDIA_CALLS)
        self.assertEqual(summary["arms"]["with"]["atlas_errors"], {"open visual_unsupported_type": 1})

    def test_nothing_from_the_replies_is_shown_and_the_leak_check_passes(self):
        md, _ = self.render(MEDIA_CALLS)
        for leak in ("SECRET", "videos/", "recordings/", "mptr", "t=4", "derived_untrusted"):
            self.assertNotIn(leak, md)
        self.assertEqual(leakcheck.check(md), [])


class WhatStoodOut(Base):
    def comment(self, with_calls, told_calls):
        parsed = {"without": self.parse([("Read", {"file_path": str(WORK / "notes/x.txt")}, "     1\tx", False)],
                                        "a"),
                  "with": self.parse(with_calls, "b"), "told": self.parse(told_calls, "c")}
        metas = {a: {} for a in parsed}
        md, summary = behavior.render_task("M01", TASK, parsed, metas, behavior.Labels(STAR), 700, "claude")
        return te.build_log("claude", "claude-opus-5-6", "abc1234", list(parsed), [md], [summary], [],
                                dt.datetime(2026, 12, 30, 1, 0))

    def test_the_summary_counts_atlas_errors_for_each_way_with_atlas(self):
        text = self.comment(MEDIA_CALLS, MEDIA_CALLS[:1])
        self.assertIn("- Atlas errors when not told to use it: 1 (open visual_unsupported_type 1). "
                      "With the guide's instruction: none.", text)
        self.assertEqual(leakcheck.check(text, strip=["claude-opus-5-6", te.OS_NAME]), [])

    def test_every_error_code_atlas_can_return_passes_the_leak_check(self):
        for code in behavior.ATLAS_ERRORS:
            self.assertEqual(leakcheck.check(f"| 2 | Atlas open | F1 (pdf) | one passage (error {code}) | 5 |"), [],
                             code)

    def test_the_codes_seen_in_rounds_so_far_are_known(self):
        for code in ("visual_unsupported_type", "visual_uninspected_pixels", "invalid_pointer", "invalid_unit_count",
                     "invalid_arguments", "unverified", "stale_media_pointer", "media_changed"):
            self.assertIn(code, behavior.ATLAS_ERRORS)


if __name__ == "__main__":
    unittest.main(verbosity=2)
