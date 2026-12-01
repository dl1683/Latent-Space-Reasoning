"""Unit tests and live 3-good / 3-bad Hydrogen smoke test for A/atlas/grade.py.

Usage:
    python test_grade_smoke.py          # fast offline unit tests only
    python test_grade_smoke.py --live   # offline unit tests + live 6-item Hydrogen smoke test
    python -m pytest test_grade_smoke.py
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import grade  # noqa: E402


def _valid_grades_json(batch: list[dict], *, score: int = 8) -> str:
    return json.dumps(
        {
            "grades": [
                {
                    "key": item["key"],
                    "score": score,
                    "grounded": score,
                    "reasonable": score,
                    "expert_quality": score,
                    "citations_check_out": True,
                    "complete": True,
                    "unsupported_claims": [],
                    "reason": "Grounded and complete.",
                }
                for item in batch
            ]
        }
    )


class GraderUnitTests(unittest.TestCase):
    def test_strip_harness_traces_covers_markdown_and_packet_replay(self) -> None:
        raw = (
            "- **Arm:** packet_replay\n"
            "**Method:** atlas_then_search\n"
            "Model: claude-sonnet-4-6\n"
            "- **Tool calls:** 6\n"
            "[ATLAS_QUERY] nomination forms DA1 DA2 DA3\n"
            "<thinking>Let me check the orientation map.</thinking>\n"
            "<atlas_map>Region 1: SOPs</atlas_map>\n"
            "```tool_trace\n{\"tool\": \"atlas_query\", \"rows\": [1, 2]}\n```\n\n"
            "Form DA1 registers a nomination, DA2 cancels it, and DA3 varies it [E01].\n"
            "System: RTGS settles in real time [E02]."
        )
        cleaned, modified = grade.strip_harness_traces(raw)
        self.assertTrue(modified)
        for leak in ("packet_replay", "atlas_then_search", "claude-sonnet-4-6", "Tool calls", "ATLAS_QUERY", "orientation map", "tool_trace"):
            self.assertNotIn(leak, cleaned)
        self.assertIn("Form DA1 registers a nomination", cleaned)
        self.assertIn("[E01]", cleaned)
        self.assertIn("System: RTGS settles in real time [E02].", cleaned)

        clean_in = "Normal grounded answer referencing [E01] and [S02]."
        cleaned2, modified2 = grade.strip_harness_traces(clean_in)
        self.assertFalse(modified2)
        self.assertEqual(cleaned2, clean_in)

    def test_blind_preparation_strips_arm_and_rejects_structured_citation_values(self) -> None:
        items = [
            {
                "id": "secret_good_case",
                "key": "atlas_arm_key_1",
                "arm": "atlas_then_search",
                "panel": "icici_full",
                "question": "What is the turnaround time?",
                "answer": "**Arm:** atlas_then_search\nTwo working days [E01].",
                "citations": [
                    {
                        "ref": "E01",
                        "source": "Address SOP",
                        "text": "Turnaround is 2 working days.",
                        "arm": "atlas_then_search",
                        "row": 42,
                        "tool": "atlas_open",
                    }
                ],
                "tool_trace": [{"tool": "atlas_query", "query": "address"}],
                "maps": ["Region 1: SOPs"],
                "rows": [1, 2, 3],
                "writer_usage": {"usd": 0.12},
                "expected": "good",
            }
        ]
        blind_items, registry = grade.prepare_blind_items(items, seed=42)
        self.assertEqual(len(blind_items), 1)
        b = blind_items[0]
        self.assertNotEqual(b["key"], "atlas_arm_key_1")
        self.assertRegex(b["key"], r"^g[0-9a-f]{12}$")
        serialized = json.dumps(b)
        for leak in ("atlas_then_search", "atlas_arm_key_1", "secret_good_case", "tool_trace", "atlas_open", "writer_usage"):
            self.assertNotIn(leak, serialized)
        self.assertEqual(b["answer"], "Two working days [E01].")
        self.assertTrue(registry[b["key"]]["traces_stripped"])

        # Structured values in scalar citation fields must be rejected (never str()-dumped).
        bad_citation_item = [
            {
                "question": "Q?",
                "answer": "A.",
                "citations": [{"ref": "E01", "source": {"name": "SOP", "arm": "atlas_then_search"}}],
            }
        ]
        with self.assertRaises(ValueError):
            grade.prepare_blind_items(bad_citation_item, seed=42)

    def test_evidence_preserves_e2e_rfc_and_stage0_and_icici_shapes(self) -> None:
        rfc_packet = [
            {
                "source_id": "new-rule",
                "verified_paragraphs": [
                    {
                        "ref": "P1",
                        "source": "RFC 9111 section 4.4",
                        "url": "https://www.rfc-editor.org/rfc/rfc9111",
                        "text": "A cache MUST invalidate the target URI.",
                        "offset": [0, 40],
                        "span_sha256": "abc",
                    }
                ],
            },
            {"unavailable": "RFC 9111 section 4.4 at this pin."},
        ]
        stage0_packet = [
            {
                "need": "Canonical incident ID",
                "sufficient_alternatives": [[{"ref": "P10", "source": "Diary", "text": "INC-2023-04-18-001", "row": 10}]],
            },
            {"unresolved": "Missing successor circular"},
        ]
        blind, _ = grade.prepare_blind_items(
            [
                {"question": "RFC Q?", "answer": "RFC A [P1].", "source_evidence": rfc_packet},
                {"question": "S0 Q?", "answer": "S0 A [P10].", "packet": stage0_packet},
            ],
            seed=5,
        )
        by_q = {item["question"]: item["source_evidence"] for item in blind}
        rfc_out = by_q["RFC Q?"]
        self.assertEqual(rfc_out[0]["source_id"], "new-rule")
        self.assertEqual(rfc_out[0]["verified_paragraphs"][0]["text"], "A cache MUST invalidate the target URI.")
        self.assertEqual(rfc_out[0]["verified_paragraphs"][0]["url"], "https://www.rfc-editor.org/rfc/rfc9111")
        self.assertNotIn("span_sha256", rfc_out[0]["verified_paragraphs"][0])
        self.assertEqual(rfc_out[1]["unavailable"], "RFC 9111 section 4.4 at this pin.")

        s0_out = by_q["S0 Q?"]
        self.assertEqual(s0_out[0]["need"], "Canonical incident ID")
        self.assertEqual(s0_out[0]["sufficient_alternatives"][0][0]["text"], "INC-2023-04-18-001")
        self.assertNotIn("row", s0_out[0]["sufficient_alternatives"][0][0])
        self.assertEqual(s0_out[1]["unresolved"], "Missing successor circular")

    def test_plan_batches_spreads_same_question_arms_across_batches(self) -> None:
        items = []
        for q_idx in range(6):
            for arm in ("search", "atlas_then_search"):
                items.append(
                    {
                        "id": f"q{q_idx}_{arm}",
                        "arm": arm,
                        "question": f"Question number {q_idx}?",
                        "answer": f"Answer for question {q_idx}.",
                        "citations": [],
                    }
                )
        blind, reg = grade.prepare_blind_items(items, seed=123)
        batches = grade.plan_batches(blind, reg, batch_size=6, seed=123)
        self.assertEqual(len(batches), 2)
        self.assertEqual([len(b) for b in batches], [6, 6])
        for batch in batches:
            q_groups = [reg[item["key"]]["question_group"] for item in batch]
            self.assertEqual(len(q_groups), len(set(q_groups)), "Same-question arms collided in one batch")

    def test_exemplar_raw_sha_malformed_hash_and_matched_arm_consistency(self) -> None:
        # Raw text with trailing newline must hash BEFORE stripping.
        raw_text = "Example grounded analysis citing [E01].\n"
        digest = sha256(raw_text.encode("utf-8")).hexdigest()
        items = [
            {
                "arm": "atlas",
                "question": "Summarize the rule.",
                "answer": "Rule summary A [E01].",
                "exemplar": {"text": raw_text, "mode": "exemplar_only", "non_prescriptive": True, "sha256": digest},
            },
            {
                "arm": "search",
                "question": "Summarize the rule.",
                "answer": "Rule summary B [E01].",
                "exemplar": raw_text.strip(),
            },
        ]
        blind, reg = grade.prepare_blind_items(items, seed=7)
        self.assertTrue(all("quality_exemplar" in b for b in blind))
        self.assertTrue(all(reg[b["key"]]["had_exemplar"] for b in blind))

        # Malformed hash must raise (not be silently ignored).
        with self.assertRaises(ValueError):
            grade.prepare_blind_items(
                [{"question": "Q?", "answer": "A.", "exemplar": {"text": raw_text, "sha256": "not-a-hex-digest"}}],
                seed=7,
            )

        # Asymmetric exemplar across matched arms on the same question must raise by default.
        with self.assertRaises(ValueError):
            grade.prepare_blind_items(
                [
                    {"arm": "atlas", "question": "Same Q?", "answer": "A1.", "exemplar": raw_text},
                    {"arm": "search", "question": "Same Q?", "answer": "A2."},
                ],
                seed=7,
            )

    def test_json_extraction_rejects_duplicate_keys_and_float_scores(self) -> None:
        # Preamble non-grades object followed by real fenced grades object succeeds.
        text = (
            "```json\n{\"note\": \"preamble\"}\n```\n"
            "```json\n"
            + _valid_grades_json([{"key": "g000000000001"}], score=9)
            + "\n```\n"
        )
        parsed = grade.extract_json_object(text)
        validated = grade.validate_batch_grades(parsed, {"g000000000001"})
        self.assertEqual(validated[0]["score"], 9)

        # Duplicate JSON keys must fail.
        dup_json = '{"grades":[{"key":"g1","score":10,"score":0,"grounded":9,"reasonable":9,"expert_quality":9,"citations_check_out":true,"complete":true,"unsupported_claims":[],"reason":"ok"}]}'
        with self.assertRaises(grade.GradeParseError):
            grade.extract_json_object(dup_json)

        # Float score (even 8.0) and bool score must fail strict integer validation.
        parsed["grades"][0]["score"] = 8.0
        with self.assertRaises(grade.GradeParseError):
            grade.validate_batch_grades(parsed, {"g000000000001"})
        parsed["grades"][0]["score"] = True
        with self.assertRaises(grade.GradeParseError):
            grade.validate_batch_grades(parsed, {"g000000000001"})

    def test_retry_parse_failure_uses_fixed_non_reflected_message(self) -> None:
        prompts_seen: list[str] = []

        def fake_transport(prompt: str, **kwargs):
            prompts_seen.append(prompt)
            batch = json.loads(prompt.splitlines()[-1])
            if len(prompts_seen) == 1:
                return {
                    "transport": "argv",
                    "exit_code": 0,
                    "status": "SUCCESS",
                    "num_turns": 1,
                    "response": "INJECTED_MARKER_DO_NOT_REFLECT not json",
                    "usage": {"input_tokens": 100, "output_tokens": 10},
                    "tool_steps": None,
                    "step_telemetry_verified": False,
                }
            return {
                "transport": "argv",
                "exit_code": 0,
                "status": "SUCCESS",
                "num_turns": 1,
                "response": _valid_grades_json(batch, score=8),
                "usage": {"input_tokens": 120, "output_tokens": 50},
                "tool_steps": None,
                "step_telemetry_verified": False,
            }

        items = [{"id": "t0", "question": "Q0?", "answer": "A0."}]
        res = grade.grade_answers(items, batch_size=1, max_retries=2, seed=1, transport_fn=fake_transport)
        self.assertEqual(res["meta"]["retries"], 1)
        self.assertIn("IMPORTANT RETRY CORRECTION", prompts_seen[1])
        self.assertNotIn("INJECTED_MARKER_DO_NOT_REFLECT", prompts_seen[1])

    def test_multiturn_and_tool_steps_rejected_even_with_valid_grades(self) -> None:
        # Violation 1: num_turns == 2 with valid grades and tool_steps == 0.
        calls_mt = 0

        def multiturn_transport(prompt: str, **kwargs):
            nonlocal calls_mt
            calls_mt += 1
            batch = json.loads(prompt.splitlines()[-1])
            return {
                "transport": "stream_json",
                "exit_code": 0,
                "status": "SUCCESS",
                "num_turns": 2 if calls_mt == 1 else 1,
                "response": _valid_grades_json(batch, score=9),
                "usage": {"input_tokens": 100, "output_tokens": 40},
                "tool_steps": 0,
                "step_telemetry_verified": True,
            }

        res1 = grade.grade_answers(
            [{"id": "a", "question": "Q?", "answer": "A."}],
            batch_size=1,
            max_retries=2,
            seed=2,
            transport_fn=multiturn_transport,
        )
        self.assertEqual(calls_mt, 2)
        self.assertEqual(res1["meta"]["retries"], 1)

        # Violation 2: tool_steps == 1 with num_turns == 1 and valid grades.
        calls_ts = 0

        def tool_step_transport(prompt: str, **kwargs):
            nonlocal calls_ts
            calls_ts += 1
            batch = json.loads(prompt.splitlines()[-1])
            return {
                "transport": "stream_json",
                "exit_code": 0,
                "status": "SUCCESS",
                "num_turns": 1,
                "response": _valid_grades_json(batch, score=9),
                "usage": {"input_tokens": 100, "output_tokens": 40},
                "tool_steps": 1 if calls_ts == 1 else 0,
                "step_telemetry_verified": True,
            }

        res2 = grade.grade_answers(
            [{"id": "b", "question": "Q?", "answer": "A."}],
            batch_size=1,
            max_retries=2,
            seed=3,
            transport_fn=tool_step_transport,
        )
        self.assertEqual(calls_ts, 2)
        self.assertEqual(res2["meta"]["retries"], 1)

        # Violation 3: require_step_telemetry=True rejects envelope without verified step telemetry.
        def unverified_transport(prompt: str, **kwargs):
            batch = json.loads(prompt.splitlines()[-1])
            return {
                "transport": "argv",
                "exit_code": 0,
                "status": "SUCCESS",
                "num_turns": 1,
                "response": _valid_grades_json(batch, score=9),
                "usage": {},
                "tool_steps": None,
                "step_telemetry_verified": False,
            }

        with self.assertRaises(grade.GradeError):
            grade.grade_answers(
                [{"id": "c", "question": "Q?", "answer": "A."}],
                batch_size=1,
                max_retries=1,
                require_step_telemetry=True,
                transport_fn=unverified_transport,
            )

    def test_subprocess_transports_argv_stream_ndjson_and_winerror_206_fallback(self) -> None:
        # 1. Argv transport via mocked subprocess.run reports tool_steps=None, step_telemetry_verified=False.
        def mock_argv_run(cmd, **kwargs):
            self.assertIn("-p", cmd)
            prompt = cmd[-1]
            batch = json.loads(prompt.splitlines()[-1])
            payload = json.dumps(
                {
                    "status": "SUCCESS",
                    "num_turns": 1,
                    "response": _valid_grades_json(batch, score=8),
                    "usage": {"input_tokens": 200, "output_tokens": 40},
                }
            ).encode("utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr=b"")

        with patch.object(grade.subprocess, "run", side_effect=mock_argv_run):
            env = grade._run_agy_hydrogen(
                grade.build_batch_prompt([{"key": "g000000000001", "question": "Q?", "answer": "A.", "citations": []}]),
                cli_cwd=Path(tempfile.gettempdir()),
                transport="argv",
            )
        self.assertEqual(env["transport"], "argv")
        self.assertIsNone(env["tool_steps"])
        self.assertFalse(env["step_telemetry_verified"])

        # 2. Stream-JSON transport ignores non-dict NDJSON lines ([], null), counts tool steps, and parses result.
        def mock_stream_run(cmd, **kwargs):
            self.assertIn("--input-format", cmd)
            req = json.loads(kwargs["input"].decode("utf-8"))
            batch = json.loads(req["message"]["content"].splitlines()[-1])
            lines = [
                "[]",
                "null",
                json.dumps({"event": "init", "init": {}}),
                json.dumps({"event": "step_update", "step_update": {"step_type": "user_input"}}),
                json.dumps({"event": "step_update", "step_update": {"step_type": "agent_response"}}),
                json.dumps(
                    {
                        "event": "result",
                        "result": {
                            "status": "SUCCESS",
                            "num_turns": 1,
                            "response": _valid_grades_json(batch, score=9),
                            "usage": {"input_tokens": 250, "output_tokens": 55},
                        },
                    }
                ),
            ]
            return subprocess.CompletedProcess(cmd, 0, stdout=("\n".join(lines) + "\n").encode("utf-8"), stderr=b"")

        with patch.object(grade.subprocess, "run", side_effect=mock_stream_run):
            env2 = grade._run_agy_hydrogen(
                grade.build_batch_prompt([{"key": "g000000000002", "question": "Q?", "answer": "A.", "citations": []}]),
                cli_cwd=Path(tempfile.gettempdir()),
                transport="stream_json",
            )
        self.assertEqual(env2["transport"], "stream_json")
        self.assertEqual(env2["tool_steps"], 0)
        self.assertTrue(env2["step_telemetry_verified"])

        # 3. Auto transport falls back to stream_json when argv subprocess.run raises WinError 206.
        call_count = 0

        def mock_win206_fallback(cmd, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                err = OSError("filename or extension is too long")
                err.winerror = 206
                raise err
            return mock_stream_run(cmd, **kwargs)

        with patch.object(grade.subprocess, "run", side_effect=mock_win206_fallback):
            env3 = grade._run_agy_hydrogen(
                grade.build_batch_prompt([{"key": "g000000000003", "question": "Q?", "answer": "A.", "citations": []}]),
                cli_cwd=Path(tempfile.gettempdir()),
                transport="auto",
            )
        self.assertEqual(call_count, 2)
        self.assertEqual(env3["transport"], "stream_json")

    def test_bisect_fallback_when_batch_fails_all_retries(self) -> None:
        def failing_big_batch(prompt: str, **kwargs):
            batch = json.loads(prompt.splitlines()[-1])
            if len(batch) > 2:
                return {
                    "transport": "argv",
                    "exit_code": 0,
                    "status": "SUCCESS",
                    "num_turns": 1,
                    "response": "{truncated json",
                    "usage": {"input_tokens": 50, "output_tokens": 5},
                    "tool_steps": None,
                    "step_telemetry_verified": False,
                }
            return {
                "transport": "argv",
                "exit_code": 0,
                "status": "SUCCESS",
                "num_turns": 1,
                "response": _valid_grades_json(batch, score=7),
                "usage": {"input_tokens": 50, "output_tokens": 30},
                "tool_steps": None,
                "step_telemetry_verified": False,
            }

        items = [{"id": f"i{i}", "question": f"Q{i}", "answer": f"A{i}"} for i in range(4)]
        res = grade.grade_answers(
            items,
            batch_size=4,
            max_retries=2,
            split_on_failure=True,
            seed=11,
            transport_fn=failing_big_batch,
        )
        self.assertEqual(res["meta"]["splits"], 1)
        self.assertEqual(len(res["grades"]), 4)
        self.assertTrue(all(g["score"] == 7 for g in res["grades"]))

    def test_forbidden_paths_and_output_name_escape_rejected(self) -> None:
        with self.assertRaises(ValueError):
            grade.load_items_file(Path("C:/tmp/holdout/items.json"))
        with self.assertRaises(ValueError):
            grade.load_items_file(Path("C:/tmp/confirm_set/items.json"))
        with self.assertRaises(ValueError):
            grade.load_items_file(Path("C:/tmp/sealed/items.json"))
        with self.assertRaises(ValueError):
            grade.grade_e2e_stage(Path(tempfile.gettempdir()), output_name="../escape.json")

    def test_e2e_stage_adapter_validates_one_to_one_roster(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atlas_e2e_stage_test_", ignore_cleanup_errors=True) as tmp:
            stage = Path(tmp)

            def mock_run(prompt: str, **kwargs):
                batch = json.loads(prompt.splitlines()[-1])
                return {
                    "transport": "stream_json",
                    "exit_code": 0,
                    "status": "SUCCESS",
                    "num_turns": 1,
                    "response": _valid_grades_json(batch, score=8),
                    "usage": {"input_tokens": 100, "output_tokens": 40},
                    "tool_steps": 0,
                    "step_telemetry_verified": True,
                }

            # Valid 1-to-1 stage passes.
            result_doc = {
                "stage": "stage0",
                "results": [
                    {"key": "orig_a", "arm": "search", "panel": "p", "task": "t1", "answer": "Ans A [E01]"},
                    {"key": "orig_b", "arm": "atlas_then_search", "panel": "p", "task": "t1", "answer": "Ans B [E01]"},
                    {"key": "orig_err", "arm": "search", "panel": "p", "task": "t2", "error": "Timeout"},
                ],
            }
            judge_items = {
                "orig_a": {"key": "orig_a", "question": "Q1?", "answer": "Ans A [E01]", "citations": []},
                "orig_b": {"key": "orig_b", "question": "Q1?", "answer": "Ans B [E01]", "citations": []},
            }
            (stage / "result.json").write_text(json.dumps(result_doc), encoding="utf-8")
            (stage / "judge-items.json").write_text(json.dumps(judge_items), encoding="utf-8")

            graded = grade.grade_e2e_stage(stage, batch_size=6, transport_fn=mock_run)
            self.assertEqual(graded["graded_episodes"], 2)
            self.assertTrue((stage / "graded.json").is_file())

            # Missing key in judge-items.json must fail closed.
            (stage / "judge-items.json").write_text(json.dumps({"orig_a": judge_items["orig_a"]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                grade.grade_e2e_stage(stage, batch_size=6, transport_fn=mock_run)

            # Duplicate key in result.json must fail closed.
            dup_result = {
                "stage": "stage0",
                "results": [
                    {"key": "orig_a", "arm": "search", "answer": "Ans A"},
                    {"key": "orig_a", "arm": "atlas_then_search", "answer": "Ans B"},
                ],
            }
            (stage / "result.json").write_text(json.dumps(dup_result), encoding="utf-8")
            (stage / "judge-items.json").write_text(json.dumps({"orig_a": judge_items["orig_a"]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                grade.grade_e2e_stage(stage, batch_size=6, transport_fn=mock_run)


def run_live_smoke(
    receipts_dir: Path | None = None,
    out_path: Path | None = None,
    transport: str = "auto",
    require_step_telemetry: bool = False,
) -> dict:
    """Run the live 6-item (3 good, 3 bad) Hydrogen smoke test and assert reasonable separation."""
    res = grade.run_smoke(
        out_path=out_path,
        receipts_dir=receipts_dir,
        batch_size=6,
        transport=transport,
        require_step_telemetry=require_step_telemetry,
    )
    good = [g for g in res["grades"] if g.get("arm") == "good"]
    bad = [g for g in res["grades"] if g.get("arm") == "bad"]

    print("\n=== LIVE HYDROGEN SMOKE TEST RESULTS (3 good / 3 bad, 1 shuffled batch) ===")
    for g in res["grades"]:
        print(
            f"[{g['arm']:4s}] {g['id']}: score={g['score']}/10 "
            f"(G={g['grounded']}, R={g['reasonable']}, E={g['expert_quality']}) "
            f"cites_ok={g['citations_check_out']} complete={g['complete']} "
            f"unsupported={len(g['unsupported_claims'])} stripped={g['traces_stripped']} "
            f"exemplar={g['had_exemplar']}"
        )
        print(f"       reason: {g['reason']}")
        if g["unsupported_claims"]:
            print(f"       flagged: {g['unsupported_claims']}")
    print("Summary:", json.dumps(res["summary"], indent=2))
    print("Meta:", json.dumps({k: v for k, v in res["meta"].items() if k != "blind_order"}, indent=2))

    assert len(good) == 3 and len(bad) == 3
    assert min(g["score"] for g in good) >= 7, f"Good answer scored unexpectedly low: {good}"
    assert max(b["score"] for b in bad) <= 4, f"Bad answer scored unexpectedly high: {bad}"
    assert all(g["citations_check_out"] for g in good), f"Good citations failed check: {good}"
    assert all(not b["citations_check_out"] or b["unsupported_claims"] for b in bad), (
        f"Bad answers were not flagged: {bad}"
    )
    assert any(g["traces_stripped"] for g in good), "Expected harness traces to be stripped on smoke_good_1"
    print("\nSMOKE PASS: clean separation between 3 good and 3 bad answers.")
    return res


def main() -> int:
    grade._configure_utf8_stdout()
    parser = argparse.ArgumentParser(description="Unit tests + optional live Hydrogen smoke test.")
    parser.add_argument("--live", action="store_true", help="Also run the live 6-item Hydrogen smoke test.")
    parser.add_argument("--receipts-dir", type=Path, default=None, help="Optional receipts dir for live smoke.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON for live smoke.")
    parser.add_argument("--transport", choices=("auto", "argv", "stream_json"), default="auto")
    parser.add_argument("--require-step-telemetry", action="store_true")
    args = parser.parse_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GraderUnitTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if args.live:
        run_live_smoke(
            receipts_dir=args.receipts_dir,
            out_path=args.out,
            transport=args.transport,
            require_step_telemetry=args.require_step_telemetry,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
