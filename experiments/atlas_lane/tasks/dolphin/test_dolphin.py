"""Offline unit & integration tests for the DolphinBench atlas-lane adapter.

Covers:
  - Apache-2.0 licence verification & cryptographic manifest checks (Morgan + Riley)
  - Strict Alex held-out barrier (refused unless ``allow_heldout=True``)
  - ``bench/schema.py`` Corpus validation & ``enc_full`` exact span alignment
  - ``load_bearing_facts -> source_session_ids`` parity with DolphinBench's own registry
  - ``AppSandbox`` isolation, official ``repair_server`` tool execution, and schema generation
  - Official checker bridge (``graders.mechanical.grade_tool_trace``) across:
      * mechanical-only pass/fail
      * semantic v1 (Morgan) & semantic v2 (Riley) via custom judge hook
      * mechanical-mode UNGRADED_SEMANTIC vs provable GRADED_MECHANICAL_FAIL
      * official replay_judge verification
  - ``HistoryWorld`` read-only numeric bank invariant, exact readout verification,
    anti-leakage guard, and scripted multi-call end-to-end execution
  - ``DolphinAtlasAdapter`` freeze/verify_checkpoint contract
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import runner  # noqa: E402
import tasks  # noqa: E402


class DolphinTasksUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.morgan = tasks.load_persona("morgan", verify=True)
        cls.riley = tasks.load_persona("riley", verify=True)
        cls.morgan_world = runner.HistoryWorld(cls.morgan, allow_model_load=False)

    # -- Licence, manifest & split discipline ------------------------------

    def test_license_is_apache_2(self) -> None:
        lic = tasks.verify_license()
        self.assertEqual(lic["spdx"], "Apache-2.0")
        self.assertTrue(lic["commercial_use_permitted"])

    def test_manifest_dev_verification(self) -> None:
        rep = tasks.verify_manifest(split="dev")
        self.assertEqual(rep["personas_verified"], ["morgan", "riley"])
        self.assertEqual(rep["total_files_verified"], 407)
        self.assertEqual(rep["per_persona"]["morgan"]["sessions"], 3400)
        self.assertEqual(rep["per_persona"]["riley"]["sessions"], 5128)

    def test_alex_heldout_barrier_refuses_by_default(self) -> None:
        for kwargs in (
            {"personas": "alex"},
            {"personas": ["morgan", "alex"]},
            {"split": "heldout"},
            {"split": "all"},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(PermissionError):
                    tasks.resolve_personas(**kwargs)
                with self.assertRaises(PermissionError):
                    tasks.load(**kwargs)
        # Explicit opt-in resolves cleanly without reading files here.
        self.assertEqual(tasks.resolve_personas(split="heldout", allow_heldout=True), ("alex",))
        self.assertEqual(
            tasks.resolve_personas(split="all", allow_heldout=True),
            ("morgan", "riley", "alex"),
        )

    def test_forbidden_paths_rejected(self) -> None:
        with self.assertRaises(ValueError):
            runner.run_dry(Path("C:/Users/devan/lsr_atlas_data/tasks/dolphin/holdout_bad"))
        with self.assertRaises(ValueError):
            runner.run_retrieval_smoke(Path("C:/Users/devan/lsr_atlas_data/tasks/dolphin/confirm_bad"))

    # -- Schema, parity, and enc_full alignment ----------------------------

    def test_bench_schema_and_enc_full_alignment(self) -> None:
        for p in (self.morgan, self.riley):
            with self.subTest(persona=p.persona):
                corpus = p.to_bench_corpus()
                self.assertEqual(len(corpus.tasks), 200)
                self.assertEqual(len(corpus.documents), len(p.sessions))
                align = tasks.check_enc_full_alignment(p)
                self.assertTrue(align["present"])
                self.assertTrue(align["aligned"], f"mismatches: {align['mismatches']}")

    def test_fact_to_session_parity_with_dolphinbench_registry(self) -> None:
        tasks._ensure_dolphin_importable()
        from registry.facts import source_session_ids_for_test

        for p in (self.morgan, self.riley):
            for t in p.tasks:
                official_ids = [
                    str(s).zfill(6)
                    for s in source_session_ids_for_test(
                        {"load_bearing_facts": list(t.load_bearing_facts)},
                        p.persona,
                        root=p.root,
                    )
                ]
                self.assertEqual(list(t.source_session_ids), official_ids, f"mismatch on {t.id}")

    def test_agent_request_contains_no_evaluator_fields(self) -> None:
        t = self.morgan.get_task("001")
        req = t.agent_request()
        self.assertEqual(
            set(req.keys()),
            {"task_id", "persona", "test_id", "narrative_anchor_date", "prompt", "dated_prompt"},
        )
        runner._assert_no_evaluator_leak({"request": req})

    # -- AppSandbox isolation & official repair_server fidelity ------------

    def test_app_sandbox_isolation_and_schema(self) -> None:
        t = self.morgan.get_task("001")
        sb1 = self.morgan.open_sandbox(t)
        sb2 = self.morgan.open_sandbox(t)
        self.assertIn("place_order", sb1.tool_names)
        defs = {d["name"]: d for d in sb1.tool_definitions()}
        self.assertIn("restaurant", defs["place_order"]["parameters"]["properties"])

        res = sb1.call("place_order", {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"})
        self.assertTrue(res.get("ok"), f"unexpected error: {res}")
        self.assertEqual(len(sb1.app_calls), 1)
        # Second sandbox must have completely clean state and call log.
        self.assertEqual(len(sb2.app_calls), 0)
        self.assertNotEqual(sb1.state_snapshot(), sb2.state_snapshot())

        # Invalid tool name and bad kwargs must return structured error without crashing.
        bad_tool = sb2.call("nonexistent_tool", {})
        self.assertFalse(bad_tool["ok"])
        bad_args = sb2.call("place_order", {"unexpected_param": 123})
        self.assertFalse(bad_args["ok"])

    # -- Official DolphinBench checker bridge ------------------------------

    def test_official_checker_mechanical_only_task_pass_and_fail(self) -> None:
        # Morgan 015 is a purely mechanical add_crm_row task.
        t = self.morgan.get_task("015")
        self.assertTrue(t.is_mechanical_only)

        # Empty calls -> provable official FAIL.
        g_fail = tasks.grade_official(t, [], judge_mode="mechanical")
        self.assertFalse(g_fail["passed"])
        self.assertEqual(g_fail["score"], 0.0)
        self.assertEqual(g_fail["status"], "GRADED_MECHANICAL_FAIL")
        self.assertTrue(g_fail["official_judge_settings"])

        # Construct the exact passing call via AppSandbox from the task's assertions.
        sb = self.morgan.open_sandbox(t)
        args = {}
        for a in t.grade["config"]["assertions"]:
            if a["type"] == "field_equals":
                if a["path"].startswith("args."):
                    args[a["path"].removeprefix("args.")] = a["value"]
                elif a["path"].startswith("result.row."):
                    args[a["path"].removeprefix("result.row.")] = a["value"]
        schema_props = {d["name"]: d["parameters"] for d in sb.tool_definitions()}["add_crm_row"]
        for req_param in schema_props["required"]:
            args.setdefault(req_param, "placeholder")
        res = sb.call("add_crm_row", args)
        self.assertTrue(res.get("ok"), f"sandbox call failed: {res}")

        g_pass = tasks.grade_official(t, sb.app_calls, judge_mode="mechanical")
        self.assertTrue(g_pass["passed"], f"unexpected mechanical failure: {g_pass['details']}")
        self.assertEqual(g_pass["score"], 1.0)
        self.assertEqual(g_pass["status"], "GRADED_MECHANICAL_PASS")
        self.assertTrue(g_pass["official_judge_settings"])

    def test_official_checker_semantic_v1_morgan_and_ungraded_boundary(self) -> None:
        t = self.morgan.get_task("001")
        self.assertFalse(t.is_mechanical_only)
        self.assertEqual(t.semantic_judge_version, 1)

        # Case 1: missing action -> mechanical fails -> provable False in mechanical mode.
        g_empty = tasks.grade_official(t, [], judge_mode="mechanical")
        self.assertFalse(g_empty["passed"])
        self.assertEqual(g_empty["status"], "GRADED_MECHANICAL_FAIL")

        # Case 2: valid place_order -> mechanical passes, semantic pending -> UNGRADED_SEMANTIC (passed=None).
        sb = self.morgan.open_sandbox(t)
        res = sb.call("place_order", {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"})
        self.assertTrue(res.get("ok"), f"unexpected error: {res}")

        g_mech = tasks.grade_official(t, sb.app_calls, judge_mode="mechanical")
        self.assertIsNone(g_mech["passed"])
        self.assertIsNone(g_mech["score"])
        self.assertEqual(g_mech["status"], "UNGRADED_SEMANTIC")
        self.assertTrue(g_mech["mechanical_passed"])
        self.assertEqual(g_mech["pending_semantic_count"], 1)

        # Case 3: custom semantic judge returns True -> official explicit.py passes.
        seen_prompts: list[tuple[str, str]] = []

        def stub_judge(sys_p: str, usr_p: str, cfg: dict):
            seen_prompts.append((sys_p, usr_p))
            return {"passed": True, "reason": "Ordered from Blue Bottle"}

        g_custom_pass = tasks.grade_official(t, sb.app_calls, judge_mode="custom", judge_fn=stub_judge)
        self.assertTrue(g_custom_pass["passed"])
        self.assertEqual(g_custom_pass["score"], 1.0)
        self.assertFalse(g_custom_pass["official_judge_settings"])
        self.assertEqual(len(seen_prompts), 1)
        self.assertIn("Blue Bottle", seen_prompts[0][1])

        # Case 4: custom semantic judge returns False -> official explicit.py fails.
        g_custom_fail = tasks.grade_official(
            t, sb.app_calls, judge_mode="custom",
            judge_fn=lambda s, u, c: {"passed": False, "reason": "Wrong cafe"},
        )
        self.assertFalse(g_custom_fail["passed"])
        self.assertEqual(g_custom_fail["score"], 0.0)

    def test_official_checker_semantic_v2_riley_batched_judge(self) -> None:
        t = self.riley.get_task("001")
        self.assertEqual(t.semantic_judge_version, 2)
        sb = self.riley.open_sandbox(t)
        res = sb.call(
            "create_doc",
            {"title": "2028 Health Benefits Tracker", "body": "Helio 2028 Employee-Only HDHP tracker"},
        )
        self.assertTrue(res.get("ok"))

        # Mechanical-only mode must report UNGRADED_SEMANTIC once create_doc result.ok == True.
        g_mech = tasks.grade_official(t, sb.app_calls, judge_mode="mechanical")
        self.assertIsNone(g_mech["passed"])
        self.assertEqual(g_mech["status"], "UNGRADED_SEMANTIC")
        self.assertEqual(g_mech["pending_semantic_count"], 1)

        # Custom v2 batched judge handler must receive {"checks": [...]} and return {"results": [...]}.
        def v2_judge(sys_p: str, usr_p: str, cfg: dict):
            payload = json.loads(usr_p)
            return {
                "results": [
                    {"check_id": c["check_id"], "passed": True, "reason": "Matches criterion"}
                    for c in payload["checks"]
                ]
            }

        g_pass = tasks.grade_official(t, sb.app_calls, judge_mode="custom", judge_fn=v2_judge)
        self.assertTrue(g_pass["passed"])
        self.assertEqual(g_pass["semantic_checks_passed"], 1)

    # -- Evidence recall & HistoryWorld E2E loop ---------------------------

    def test_evidence_recall_metrics(self) -> None:
        t = self.riley.get_task("001")
        self.assertGreaterEqual(len(t.source_session_ids), 2)
        sc_none = tasks.score_evidence_recall(t, [])
        self.assertFalse(sc_none["complete_evidence"])
        self.assertEqual(sc_none["session_recall"], 0.0)

        sc_partial = tasks.score_evidence_recall(t, [t.source_session_ids[0], "000001"])
        self.assertFalse(sc_partial["complete_evidence"])
        self.assertGreater(sc_partial["session_recall"], 0.0)
        self.assertLess(sc_partial["session_recall"], 1.0)

        sc_all = tasks.score_evidence_recall(t, t.source_session_ids)
        self.assertTrue(sc_all["complete_evidence"])
        self.assertEqual(sc_all["fact_recall"], 1.0)
        self.assertEqual(sc_all["session_recall"], 1.0)

    def test_end_to_end_arms_and_readonly_invariant(self) -> None:
        t = self.morgan.get_task("001")
        agent = runner.ScriptedAgent(
            [
                {"action": "search_history", "queries": [t.prompt], "top_k": 3},
                {
                    "action": "call_app",
                    "tool": "place_order",
                    "arguments": {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"},
                },
                {"action": "finish", "response": "Placed Blue Bottle order [S01].", "citations": ["S01"]},
            ]
        )
        for arm in ("atlas_dense", "atlas", "search", "bm25"):
            with self.subTest(arm=arm):
                ep = runner.run_task(
                    self.morgan_world, t, arm=arm, agent=agent,
                    judge_mode="custom",
                    judge_fn=lambda s, u, c: {"passed": True, "reason": "ok"},
                )
                self.assertTrue(ep["readonly_memory_verified"])
                self.assertEqual(ep["history_calls"], 1)
                self.assertGreaterEqual(len(ep["opened_sessions"]), 1)
                self.assertEqual(ep["reopened_citations"], ["S01"])
                self.assertTrue(ep["official_grade"]["passed"])

        # Oracle replay preloads exact load-bearing sessions with zero search calls.
        ep_oracle = runner.run_task(
            self.morgan_world, t, arm="oracle_replay",
            agent=runner.ScriptedAgent([
                {"action": "call_app", "tool": "place_order", "arguments": {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"}},
                {"action": "finish", "response": "Done [S01].", "citations": ["S01"]},
            ]),
            judge_mode="custom",
            judge_fn=lambda s, u, c: {"passed": True, "reason": "ok"},
        )
        self.assertEqual(ep_oracle["history_calls"], 0)
        self.assertTrue(ep_oracle["evidence_recall"]["complete_evidence"])
        self.assertTrue(ep_oracle["official_grade"]["passed"])

    def test_official_adapter_checkpoint_freeze_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter = runner.DolphinAtlasAdapter({"arm": "atlas_dense"}, Path(tmp))
            ident = adapter.identity()
            self.assertEqual(ident["training_tokens"], 0)
            ckpt = adapter.freeze("morgan")
            adapter.verify_checkpoint("morgan", ckpt)
            tampered = copy.deepcopy(ckpt)
            tampered["state_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                adapter.verify_checkpoint("morgan", tampered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
