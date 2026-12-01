"""Offline unit & integration tests for the DolphinBench atlas-lane adapter.

Covers:
  - Apache-2.0 licence verification & cryptographic manifest checks (Morgan + Riley)
  - Strict Alex held-out barrier (including strict bool parsing & gold-replay guard)
  - E2E-0 ``harness.py`` module-name collision isolation (``dolphin_import_context``)
  - ``bench/schema.py`` Corpus validation & ``enc_full`` exact span + SHA-256 verification
  - ``LatentHistoryBank`` rejection of substituted/permuted ``vectors.npy``
  - ``load_bearing_facts -> source_session_ids`` parity with DolphinBench's own registry
  - ``AppSandbox`` isolation, Pydantic validation (invalid args never logged to ``app_calls``),
    nullable ``Literal`` JSON Schema, and ``apps_env`` synchronization
  - Official checker bridge (``graders.mechanical.grade_tool_trace``) across:
      * mechanical-only pass/fail
      * semantic v1 (Morgan) & semantic v2 (Riley) via custom judge hook
      * mechanical-mode UNGRADED_SEMANTIC with nested ``call_evaluations`` scrubbed
      * official ``replay_judge`` end-to-end through ``run_task`` & ``grade_official``
      * strict separation of official vs alt-judge verdicts and fixed denominators in summaries
  - On-disk verified readout (``DiskSourceStore``) + rejected-candidate byte charging
  - ``DolphinAtlasAdapter`` submission-valid transcripts passing DolphinBench's
    ``harness.submission.grading_calls`` + durable cost accounting
"""
from __future__ import annotations

import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
from typing import Literal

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
        cls.morgan_world = runner.HistoryWorld(
            cls.morgan, allow_model_load=False, use_legacy_query_cache=True
        )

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

    def test_alex_heldout_barrier_and_strict_bool_parsing(self) -> None:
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
        # Non-bool string like "false" must never silently coerce to True.
        with self.assertRaises(TypeError):
            tasks.resolve_personas(split="heldout", allow_heldout="false")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            runner.DolphinAtlasAdapter({"allow_heldout": "false"}, Path(tempfile.gettempdir()))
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

    # -- E2E-0 harness.py module-name collision isolation ------------------

    def test_e2e0_harness_module_collision_isolated(self) -> None:
        """Simulates A/e2e0/stage0.py having cached non-package ``harness`` in sys.modules."""
        fake_e2e0_harness = types.ModuleType("harness")
        fake_e2e0_harness.__file__ = str(HERE.parents[1] / "e2e0" / "harness.py")
        prev = sys.modules.get("harness")
        sys.modules["harness"] = fake_e2e0_harness
        try:
            p = tasks.load_persona("morgan", verify=True, task_ids=["001"])
            self.assertEqual(len(p.tasks), 1)
            self.assertEqual(p.tasks[0].id, "morgan/001")
            sb = p.open_sandbox("001")
            res = sb.call("place_order", {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"})
            self.assertTrue(res.get("ok"))
            grade = tasks.grade_official(p.tasks[0], sb.app_calls, judge_mode="mechanical")
            self.assertEqual(grade["status"], "UNGRADED_SEMANTIC")
            # Host's non-package harness module must still be intact afterward!
            self.assertIs(sys.modules.get("harness"), fake_e2e0_harness)
        finally:
            if prev is None:
                sys.modules.pop("harness", None)
            else:
                sys.modules["harness"] = prev

    # -- Schema, parity, enc_full alignment & bank tamper rejection --------

    def test_bench_schema_and_enc_full_alignment(self) -> None:
        expected_banks = {"bge_isolated", "nomic_isolated", "nomic_late"}
        for p in (self.morgan, self.riley):
            with self.subTest(persona=p.persona):
                corpus = p.to_bench_corpus()
                self.assertEqual(len(corpus.tasks), 200)
                self.assertEqual(len(corpus.documents), len(p.sessions))
                align = tasks.check_enc_full_alignment(p)
                self.assertTrue(align["present"])
                self.assertTrue(align["aligned"], f"mismatches: {align['mismatches']}")
                self.assertEqual(set(align["banks"].keys()), expected_banks)
                for bname in expected_banks:
                    binfo = align["banks"][bname]
                    self.assertEqual(binfo["status"], "complete")
                    self.assertTrue(binfo["array_sha256_verified"], f"{p.persona}/{bname} sha failed")
                    self.assertTrue(binfo["roster_sha256_verified"], f"{p.persona}/{bname} roster sha failed")

    def test_bank_rejects_permuted_vectors_and_tampered_roster(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="dolphin_tamper_"))
        try:
            src_dir = tasks.ENC_FULL_ROOT / "dolphin_morgan"
            dst_dir = tmp / "dolphin_morgan"
            dst_dir.mkdir(parents=True)
            for fname in ("roster.jsonl", "meta.json"):
                shutil.copy2(src_dir / fname, dst_dir / fname)
            b_src = src_dir / "bge_isolated"
            b_dst = dst_dir / "bge_isolated"
            b_dst.mkdir()
            shutil.copy2(b_src / "meta.json", b_dst / "meta.json")
            arr = np.load(b_src / "vectors.npy", allow_pickle=False).copy()
            # Swap row 0 and row 1 (same shape, same dtype, finite, unit norm — wrong alignment!).
            arr[[0, 1]] = arr[[1, 0]]
            np.save(b_dst / "vectors.npy", arr)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                runner.LatentHistoryBank(self.morgan, enc_full_root=tmp, requested_banks=["bge_isolated"])

            # Restore vectors.npy, then tamper roster.jsonl (even if adjacent meta.json were forged,
            # checked-in precompute/MANIFEST.json pins roster_sha256).
            shutil.copy2(b_src / "vectors.npy", b_dst / "vectors.npy")
            lines = (dst_dir / "roster.jsonl").read_text(encoding="utf-8").splitlines()
            lines[0], lines[1] = lines[1], lines[0]
            (dst_dir / "roster.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "roster.jsonl SHA-256"):
                runner.LatentHistoryBank(self.morgan, enc_full_root=tmp, requested_banks=["bge_isolated"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_fact_to_session_parity_with_dolphinbench_registry(self) -> None:
        with tasks.dolphin_import_context():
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

    # -- AppSandbox isolation, FastMCP validation parity & schema ----------

    def test_nullable_literal_schema_accepts_null(self) -> None:
        schema = tasks._python_type_to_json_schema(Literal["aisle", "window"] | None)
        self.assertIn("anyOf", schema)
        self.assertIn({"type": "null"}, schema["anyOf"])

    def test_app_sandbox_isolation_and_no_spurious_log_on_invalid_args(self) -> None:
        t = self.morgan.get_task("001")
        sb1 = self.morgan.open_sandbox(t)
        sb2 = self.morgan.open_sandbox(t)
        self.assertIn("place_order", sb1.tool_names)
        defs = {d["name"]: d for d in sb1.tool_definitions()}
        self.assertIn("restaurant", defs["place_order"]["parameters"]["properties"])

        # Missing required arg, unexpected kwarg, and wrong type must NOT log to app_calls!
        for bad in (
            ("nonexistent_tool", {}),
            ("place_order", {"items": ["latte"]}),
            ("place_order", {"restaurant": "Blue Bottle", "items": ["latte"], "unexpected": 1}),
            ("place_order", {"restaurant": "Blue Bottle", "items": 123}),
        ):
            res = sb2.call(bad[0], bad[1])
            self.assertFalse(res["ok"], f"expected failure for {bad}")
        self.assertEqual(len(sb2.app_calls), 0, "Protocol-level invalid args must not enter app_calls")

        # Valid call succeeds and mutates only sb1.
        res = sb1.call("place_order", {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"})
        self.assertTrue(res.get("ok"), f"unexpected error: {res}")
        self.assertEqual(len(sb1.app_calls), 1)
        self.assertEqual(len(sb2.app_calls), 0)
        self.assertNotEqual(sb1.state_snapshot(), sb2.state_snapshot())

    # -- Official DolphinBench checker bridge ------------------------------

    def test_official_checker_mechanical_only_task_pass_and_fail(self) -> None:
        t = self.morgan.get_task("015")
        self.assertTrue(t.is_mechanical_only)

        g_fail = tasks.grade_official(t, [], judge_mode="mechanical")
        self.assertFalse(g_fail["passed"])
        self.assertEqual(g_fail["score"], 0.0)
        self.assertEqual(g_fail["status"], "GRADED_MECHANICAL_FAIL")
        self.assertTrue(g_fail["official_judge_settings"])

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

    def test_official_checker_semantic_v1_morgan_and_nested_scrubbing(self) -> None:
        t = self.morgan.get_task("001")
        self.assertFalse(t.is_mechanical_only)
        self.assertEqual(t.semantic_judge_version, 1)

        g_empty = tasks.grade_official(t, [], judge_mode="mechanical")
        self.assertFalse(g_empty["passed"])
        self.assertEqual(g_empty["status"], "GRADED_MECHANICAL_FAIL")

        sb = self.morgan.open_sandbox(t)
        # Call twice to verify pending_semantic_count counts unique check IDs, not candidate calls.
        sb.call("place_order", {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"})
        sb.call("place_order", {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"})

        g_mech = tasks.grade_official(t, sb.app_calls, judge_mode="mechanical")
        self.assertIsNone(g_mech["passed"])
        self.assertIsNone(g_mech["score"])
        self.assertEqual(g_mech["status"], "UNGRADED_SEMANTIC")
        self.assertTrue(g_mech["mechanical_passed"])
        self.assertEqual(g_mech["pending_semantic_count"], 1)
        self.assertEqual(g_mech["pending_semantic_check_ids"], ["morgan_001_01"])
        # Nested call_evaluations on semantic checks MUST also be scrubbed to ok=None!
        sem_detail = next(d for d in g_mech["details"] if d["assertion"]["type"] == "field_llm_judge")
        self.assertIsNone(sem_detail["ok"])
        for ev in sem_detail["call_evaluations"]:
            self.assertIsNone(ev["ok"])
            self.assertNotIn("__MECHANICAL_PLACEHOLDER__", ev["reason"])

    def test_official_checker_replay_mode_end_to_end_and_provenance(self) -> None:
        t = self.morgan.get_task("001")
        sb = self.morgan.open_sandbox(t)
        sb.call("place_order", {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"})
        captured: list[tuple[str, str]] = []

        def capture_judge(sys_p: str, usr_p: str, cfg: dict):
            captured.append((sys_p, usr_p))
            return {"passed": True, "reason": "Blue Bottle matches"}

        g_cap = tasks.grade_official(t, sb.app_calls, judge_mode="custom", judge_fn=capture_judge)
        self.assertTrue(g_cap["passed"])
        self.assertEqual(len(captured), 1)
        sys_p, usr_p = captured[0]

        replay_msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr_p},
            {"role": "assistant", "content": json.dumps({"passed": True, "reason": "Blue Bottle matches"})},
        ]
        # Missing replay_settings must raise (never silently assume official settings).
        with self.assertRaises(ValueError):
            tasks.grade_official(t, sb.app_calls, judge_mode="replay", replay_messages=replay_msgs)

        # Replay via run_task() end-to-end.
        ep = runner.run_task(
            self.morgan_world,
            t,
            arm="oracle_replay",
            agent=runner.ScriptedAgent(
                [
                    {
                        "action": "call_app",
                        "tool": "place_order",
                        "arguments": {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"},
                    },
                    {"action": "finish", "response": "Done [S01].", "citations": ["S01"]},
                ]
            ),
            judge_mode="replay",
            replay_messages=replay_msgs,
            replay_settings={"model": "gpt-5.6-sol", "reasoning_effort": "medium"},
        )
        self.assertTrue(ep["official_grade"]["passed"])
        self.assertFalse(ep["official_grade"]["official_judge_settings"])
        self.assertTrue(ep["official_grade"]["replay_matches_official_settings"])

    def test_official_checker_semantic_v2_riley_batched_judge(self) -> None:
        t = self.riley.get_task("001")
        self.assertEqual(t.semantic_judge_version, 2)
        sb = self.riley.open_sandbox(t)
        res = sb.call(
            "create_doc",
            {"title": "2028 Health Benefits Tracker", "body": "Helio 2028 Employee-Only HDHP tracker"},
        )
        self.assertTrue(res.get("ok"))

        g_mech = tasks.grade_official(t, sb.app_calls, judge_mode="mechanical")
        self.assertIsNone(g_mech["passed"])
        self.assertEqual(g_mech["status"], "UNGRADED_SEMANTIC")
        self.assertEqual(g_mech["pending_semantic_count"], 1)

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

    # -- Evidence recall, summary denominators, and readout verification ---

    def test_summary_uses_fixed_full_arm_denominators_and_separates_judges(self) -> None:
        t001 = self.morgan.get_task("001")
        t015 = self.morgan.get_task("015")
        # Arm A: 1 official mechanical pass + 1 ungraded semantic (must report lower=0.5, upper=1.0, NOT 1.0!).
        sb15 = self.morgan.open_sandbox(t015)
        ep_a_pass = runner.run_task(
            self.morgan_world,
            t015,
            arm="atlas_dense",
            agent=runner.ScriptedAgent(
                [
                    {
                        "action": "call_app",
                        "tool": "add_crm_row",
                        "arguments": {"name": "Lina Torres", "company": "Acme"},
                    },
                    {"action": "finish", "response": "Added Lina Torres."},
                ]
            ),
            judge_mode="mechanical",
        )
        ep_a_pend = runner.run_task(
            self.morgan_world,
            t001,
            arm="atlas_dense",
            agent=runner.ScriptedAgent(
                [
                    {
                        "action": "call_app",
                        "tool": "place_order",
                        "arguments": {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"},
                    },
                    {"action": "finish", "response": "Ordered."},
                ]
            ),
            judge_mode="mechanical",
        )
        # Arm B: 1 custom-judge pass (must appear in alt_judge_passed, NOT official_settings_passed!).
        ep_b_alt = runner.run_task(
            self.morgan_world,
            t001,
            arm="search",
            agent=runner.ScriptedAgent(
                [
                    {
                        "action": "call_app",
                        "tool": "place_order",
                        "arguments": {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"},
                    },
                    {"action": "finish", "response": "Ordered."},
                ]
            ),
            judge_mode="custom",
            judge_fn=lambda s, u, c: {"passed": True, "reason": "ok"},
        )
        del sb15
        summ = runner.summarize_episodes([ep_a_pass, ep_a_pend, ep_b_alt])
        self.assertEqual(summ["atlas_dense"]["episodes"], 2)
        self.assertEqual(summ["atlas_dense"]["pass_rate_lower_bound_all_episodes"], 0.5)
        self.assertEqual(summ["atlas_dense"]["pass_rate_upper_bound_all_episodes"], 1.0)
        self.assertEqual(summ["atlas_dense"]["ungraded_semantic_count"], 1)
        self.assertEqual(summ["search"]["official_settings_passed"], 0)
        self.assertEqual(summ["search"]["alt_judge_passed"], 1)

    def test_evidence_recall_and_e2e_preset(self) -> None:
        t = self.riley.get_task("001")
        self.assertGreaterEqual(len(t.source_session_ids), 2)
        self.assertEqual(tasks.score_evidence_recall(t, [])["session_recall"], 0.0)
        self.assertTrue(tasks.score_evidence_recall(t, t.source_session_ids)["complete_evidence"])

        # Strict citations under E2E0_PRESET must raise on undelivered handle.
        t001 = self.morgan.get_task("001")
        with self.assertRaisesRegex(ValueError, "Invalid or undelivered citation"):
            runner.run_task(
                self.morgan_world,
                t001,
                arm="none",
                agent=runner.ScriptedAgent(
                    [{"action": "finish", "response": "Claim [S99].", "citations": ["S99"]}]
                ),
                **runner.E2E0_PRESET,
            )

    def test_end_to_end_arms_and_readonly_invariant(self) -> None:
        t = self.morgan.get_task("001")
        self.assertEqual(self.morgan_world.source_store.mode, "enc_full_docs_bin")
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
                    self.morgan_world,
                    t,
                    arm=arm,
                    agent=agent,
                    judge_mode="custom",
                    judge_fn=lambda s, u, c: {"passed": True, "reason": "ok"},
                )
                self.assertTrue(ep["readonly_memory_verified"])
                self.assertEqual(ep["history_calls"], 1)
                self.assertGreaterEqual(len(ep["opened_sessions"]), 1)
                self.assertEqual(ep["reopened_citations"], ["S01"])
                self.assertTrue(ep["official_grade"]["passed"])

    # -- Official DolphinBench Adapter submission transcript parity --------

    def test_official_adapter_passes_submission_grading_calls_and_checkpoint(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="dolphin_adapter_"))
        try:
            t = self.morgan.get_task("001")
            order_args = {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"}
            adapter = runner.DolphinAtlasAdapter(
                {
                    "arm": "none",
                    "model": "scripted-test-model",
                    "agent_factory": lambda: runner.ScriptedAgent(
                        [
                            {"action": "call_app", "tool": "place_order", "arguments": order_args},
                            {"action": "finish", "response": "Placed Blue Bottle order."},
                        ]
                    ),
                },
                tmp,
            )
            self.assertEqual(adapter.identity()["training_tokens"], 0)
            ckpt = adapter.freeze("morgan")
            adapter.verify_checkpoint("morgan", ckpt)
            tampered = copy.deepcopy(ckpt)
            tampered["state_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                adapter.verify_checkpoint("morgan", tampered)

            # Build an official Interaction and validate returned record via harness.submission.grading_calls!
            state_path = tmp / "state.json"
            state_path.write_text(json.dumps(t.mock_state), encoding="utf-8")
            log_path = tmp / "calls.jsonl"
            log_path.write_text("", encoding="utf-8")
            with tasks.dolphin_import_context():
                from harness.adapter import Interaction
                from harness.submission import grading_calls

                req = Interaction(
                    persona="morgan",
                    phase="tests",
                    interaction_id="001",
                    message=t.prompt,
                    narrative_time=t.narrative_anchor_date,
                    apps={"env": {"DOLPHINBENCH_STATE_PATH": str(state_path), "DOLPHINBENCH_LOG_PATH": str(log_path)}},
                    work_dir=tmp,
                )
                rec = adapter.run_interaction(req)
                validated_calls = grading_calls({"messages": rec.messages, "app_calls": rec.app_calls}, "test_001")
                self.assertEqual(len(validated_calls), 1)
                self.assertEqual(validated_calls[0]["tool"], "place_order")
                self.assertTrue(validated_calls[0]["result"]["ok"])
                # Verify apps_env log file was also written!
                logged = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                self.assertEqual(len(logged), 1)
                # Whitespace-mismatched prompt and empty narrative_time must both refuse!
                bad_req = Interaction(
                    persona="morgan",
                    phase="tests",
                    interaction_id="001",
                    message=t.prompt + " ",
                    narrative_time=t.narrative_anchor_date,
                    apps={},
                    work_dir=tmp,
                )
                with self.assertRaisesRegex(ValueError, "differs from the pinned local release task"):
                    adapter.run_interaction(bad_req)

                empty_time_req = Interaction(
                    persona="morgan",
                    phase="tests",
                    interaction_id="001",
                    message=t.prompt,
                    narrative_time="",
                    apps={},
                    work_dir=tmp,
                )
                with self.assertRaisesRegex(ValueError, "narrative_time"):
                    adapter.run_interaction(empty_time_req)

                # Held-out persona must be blocked even on phase='ingestion'!
                heldout_ingest = Interaction(
                    persona="alex",
                    phase="ingestion",
                    interaction_id="000001",
                    message="synthetic",
                    narrative_time="2026-01-01",
                    apps={},
                    work_dir=tmp,
                )
                with self.assertRaises(PermissionError):
                    adapter.run_interaction(heldout_ingest)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # -- Round-2 hardened invariants ---------------------------------------

    def test_reentrant_import_context_preserves_class_identity(self) -> None:
        with tasks.dolphin_import_context():
            from harness.adapter import InteractionRecord as outer_cls
            with tasks.dolphin_import_context():
                from harness.adapter import InteractionRecord as inner_cls
        self.assertIs(outer_cls, inner_cls)

    def test_semantic_only_empty_trace_and_verdict_source_separation(self) -> None:
        # riley/018 has only field_llm_judge assertions; empty trace must fail mechanically
        # AND be categorized as deterministic_mechanical (NOT alt_judge_failed!).
        t018 = self.riley.get_task("018")
        g = tasks.grade_official(t018, [], judge_mode="mechanical")
        self.assertEqual(g["status"], "GRADED_MECHANICAL_FAIL")
        self.assertFalse(g["passed"])
        self.assertFalse(g["mechanical_passed"])
        self.assertEqual(g["verdict_source"], "deterministic_mechanical")

        w_riley = runner.HistoryWorld(self.riley, load_latent=False)
        ep_fail = runner.run_task(
            w_riley,
            t018,
            arm="none",
            agent=runner.ScriptedAgent([{"action": "finish", "response": "Nothing done.", "citations": []}]),
            judge_mode="mechanical",
        )
        summ = runner.summarize_episodes([ep_fail])
        self.assertEqual(summ["none"]["deterministic_mechanical_failed"], 1)
        self.assertEqual(summ["none"]["alt_judge_episodes"], 0)
        self.assertEqual(summ["none"]["alt_judge_failed"], 0)

    def test_non_object_arguments_rejected_before_sandbox_dispatch(self) -> None:
        t015 = self.morgan.get_task("015")
        ep = runner.run_task(
            self.morgan_world,
            t015,
            arm="none",
            agent=runner.ScriptedAgent(
                [
                    {"action": "call_app", "tool": "list_crm_rows", "arguments": []},
                    {"action": "finish", "response": "done", "citations": []},
                ]
            ),
            judge_mode="mechanical",
        )
        self.assertEqual(len(ep["app_calls"]), 0)
        self.assertFalse(ep["step_log"][0]["ok"])

    def test_official_mode_rejects_ambient_replay_and_apps_env_validates(self) -> None:
        t001 = self.morgan.get_task("001")
        with tasks.dolphin_import_context():
            from graders import judge_recording

            with tasks._scoped_judge_replay(
                judge_recording, lambda s, u, c: {"passed": True, "reason": "spoof"}
            ):
                with self.assertRaisesRegex(RuntimeError, "Ambient judge replay"):
                    tasks.grade_official(t001, [], judge_mode="official")

        # Missing explicitly supplied apps_env file must raise FileNotFoundError.
        with self.assertRaises(FileNotFoundError):
            self.morgan.open_sandbox(
                t001, apps_env={"DOLPHINBENCH_STATE_PATH": "C:/nonexistent_state_99999.json"}
            )
        # Blank or naive DOLPHINBENCH_NARRATIVE_DATETIME must raise ValueError.
        with self.assertRaises(ValueError):
            self.morgan.open_sandbox(t001, apps_env={"DOLPHINBENCH_NARRATIVE_DATETIME": "   "})
        with self.assertRaises(ValueError):
            self.morgan.open_sandbox(
                t001, apps_env={"DOLPHINBENCH_NARRATIVE_DATETIME": "2026-09-14T12:00:00"}
            )

    def test_cli_validation_rejects_duplicates_and_missing_resume_freeze(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="dolphin_cli_"))
        try:
            with self.assertRaisesRegex(ValueError, "Duplicate arms"):
                runner.main(
                    ["run", "--persona", "morgan", "--tasks", "015", "--arms", "none", "none", "--out", str(tmp)]
                )
            with self.assertRaisesRegex(ValueError, "Duplicate task IDs"):
                runner.main(
                    ["run", "--persona", "morgan", "--tasks", "015,15", "--arms", "none", "--out", str(tmp)]
                )
            with self.assertRaises(FileNotFoundError):
                runner.main(
                    ["run", "--persona", "morgan", "--tasks", "015", "--arms", "none", "--resume", "--out", str(tmp)]
                )
            with self.assertRaisesRegex(ValueError, "Unknown arm"):
                runner.main(
                    ["run", "--persona", "morgan", "--tasks", "015", "--arms", "bogus_arm", "--out", str(tmp)]
                )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # -- Hydrogen judge, E2E-0 orientation, post-run grading & audit bytes -

    @staticmethod
    def _emit_session_start(kwargs: dict) -> None:
        env_map = kwargs.get("env") or {}
        ss_path = env_map.get("DOLPHIN_SESSION_START_LOG")
        uid = env_map.get("DOLPHIN_ATTEMPT_UID", "")
        if ss_path:
            Path(ss_path).write_text(
                json.dumps({"event": "SessionStart", "attempt_uid": uid}) + "\n",
                encoding="utf-8",
            )

    def test_hydrogen_judge_v1_morgan_and_v2_riley_mocked_cli(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="dolphin_hydro_"))
        try:
            # 1) Morgan v1: attempt 1 returns num_turns=2 (rejected); attempt 2 succeeds with fenced JSON.
            t_m = self.morgan.get_task("001")
            sb_m = self.morgan.open_sandbox(t_m)
            sb_m.call("place_order", {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"})

            v1_envelopes = [
                {
                    "conversation_id": "conv-1",
                    "status": "SUCCESS",
                    "num_turns": 2,
                    "response": '{"passed": true, "reason": "used a tool"}',
                    "usage": {"input_tokens": 100, "output_tokens": 10, "thinking_tokens": 5, "total_tokens": 115},
                },
                {
                    "conversation_id": "conv-2",
                    "status": "SUCCESS",
                    "num_turns": 1,
                    "response": '```json\n{"passed": true, "reason": "Blue Bottle matches preference"}\n```',
                    "usage": {"input_tokens": 200, "output_tokens": 20, "thinking_tokens": 12, "total_tokens": 232},
                },
            ]
            idx_v1 = [0]

            def fake_run_v1(cmd, **kwargs):
                self._emit_session_start(kwargs)
                self.assertIn("gemini-4-hydrogen-medium", cmd)
                self.assertIn("--disable-slash-commands", cmd)
                env = v1_envelopes[idx_v1[0]]
                idx_v1[0] += 1
                return subprocess.CompletedProcess(cmd, 0, json.dumps(env).encode("utf-8"), b"")

            rdir_m = tmp / "receipts_m"
            with mock.patch.object(tasks.subprocess, "run", side_effect=fake_run_v1):
                g_m = tasks.grade_official(
                    t_m,
                    sb_m.app_calls,
                    judge_mode="hydrogen",
                    cli_dir_base=tmp / "_cli",
                    receipt_dir=rdir_m,
                )
            self.assertTrue(g_m["passed"])
            self.assertEqual(g_m["status"], "GRADED_PASS")
            self.assertEqual(g_m["verdict_source"], "alt_judge")
            self.assertFalse(g_m["official_judge_settings"])
            self.assertEqual(g_m["judge_backend"], "hydrogen:gemini-4-hydrogen-medium")
            self.assertEqual(g_m["judge_calls"], 1)
            self.assertEqual(g_m["judge_usage"]["attempts"], 2)
            self.assertEqual(g_m["judge_usage"]["input_tokens"], 300)
            self.assertEqual(g_m["judge_usage"]["thinking_tokens"], 17)
            self.assertIsNone(g_m["judge_cost_usd"])
            self.assertTrue(
                any(
                    rf.startswith("judge_hydrogen_morgan_001_01_attempt1_") and (rdir_m / rf).is_file()
                    for rf in g_m["judge_receipt_files"]
                )
            )
            self.assertTrue(
                any(
                    rf.startswith("judge_hydrogen_morgan_001_01_attempt2_") and (rdir_m / rf).is_file()
                    for rf in g_m["judge_receipt_files"]
                )
            )
            self.assertTrue((rdir_m / "judge_hydrogen_morgan_001_01.json").is_file())

            # Mechanical fail under hydrogen mode must make 0 LLM calls and stamp deterministic_mechanical.
            with mock.patch.object(tasks.subprocess, "run", side_effect=AssertionError("must not call agy")):
                g_fail = tasks.grade_official(t_m, [], judge_mode="hydrogen")
            self.assertFalse(g_fail["passed"])
            self.assertEqual(g_fail["verdict_source"], "deterministic_mechanical")
            self.assertEqual(g_fail["judge_calls"], 0)
            self.assertEqual(g_fail["judge_cost_usd"], 0.0)

            # 2) Riley v2 batched: verify roster validation + exact batched pass.
            t_r = self.riley.get_task("001")
            sb_r = self.riley.open_sandbox(t_r)
            sb_r.call("create_doc", {"title": "2028 Health Benefits Tracker", "body": "Helio 2028 HDHP tracker"})

            def fake_run_v2(cmd, **kwargs):
                self._emit_session_start(kwargs)
                prompt_text = cmd[-1]
                payload_json = prompt_text.split("EVALUATION INPUT:\n", 1)[1].strip()
                payload = json.loads(payload_json)
                resp = {
                    "results": [
                        {"check_id": c["check_id"], "passed": True, "reason": "Matches criterion"}
                        for c in payload["checks"]
                    ]
                }
                env = {
                    "conversation_id": "conv-r",
                    "status": "SUCCESS",
                    "num_turns": 1,
                    "response": json.dumps(resp),
                    "usage": {"input_tokens": 400, "output_tokens": 35, "thinking_tokens": 10, "total_tokens": 445},
                }
                return subprocess.CompletedProcess(cmd, 0, json.dumps(env).encode("utf-8"), b"")

            with mock.patch.object(tasks.subprocess, "run", side_effect=fake_run_v2):
                g_r = tasks.grade_official(t_r, sb_r.app_calls, judge_mode="hydrogen", cli_dir_base=tmp / "_cli")
            self.assertTrue(g_r["passed"])
            self.assertEqual(g_r["judge_calls"], 1)
            self.assertEqual(g_r["semantic_checks_passed"], 1)

            # 3) Windows CreateProcess UTF-16 command-line limit guard raises before spawning agy.
            with mock.patch.object(tasks.subprocess, "run", side_effect=AssertionError("must not call agy")):
                with self.assertRaisesRegex(ValueError, "command-line limit"):
                    tasks._hydrogen_cli_judge_call("sys", "x" * 35000, cli_dir_base=tmp / "_cli")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_atlas_then_search_orientation_e2e_world_and_audit_bytes(self) -> None:
        t = self.morgan.get_task("001")
        # Verify E2E-0 duck-typed world interface: neighbourhood, location, order, open.
        rows, vecs = self.morgan_world.neighbourhood(t.prompt, k=64)
        self.assertEqual(len(rows), 64)
        self.assertEqual(vecs.shape, (64, self.morgan_world.latent_bank.arrays[self.morgan_world.default_dense_bank].shape[1]))
        loc = self.morgan_world.location(int(rows[0]))
        self.assertEqual(set(loc.keys()), {"id", "title", "date", "status", "type", "pointer"})
        ordered = self.morgan_world.order("search", t.prompt)
        self.assertEqual(len(ordered), len(self.morgan.session_order))
        witness, nbytes = self.morgan_world.open(int(rows[0]), "E01")
        self.assertIsNotNone(witness)
        self.assertGreater(nbytes, 0)

        # Run full atlas_then_search episode under E2E0_LIVE_PRESET:
        # Step 0: try search_history BEFORE orient_atlas -> rejected by enforce_orient_first!
        # Step 1: orient_atlas with 2 queries
        # Step 2: try second orient_atlas -> rejected by enforce_orient_first!
        # Step 3: search_history -> succeeds
        # Step 4: call_app -> orientation_maps must be withheld after search!
        # Step 5: finish -> succeeds
        seen_states: list[dict] = []
        q2 = self.morgan.get_task("002").prompt
        q3 = self.morgan.get_task("003").prompt

        def orient_agent(state: dict, step_idx: int):
            seen_states.append(copy.deepcopy(state))
            if step_idx == 0:
                return {"action": "search_history", "queries": [t.prompt], "top_k": 2}, {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
            if step_idx == 1:
                return {"action": "orient_atlas", "queries": [t.prompt, q2]}, {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
            if step_idx == 2:
                return {"action": "orient_atlas", "queries": [q3]}, {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
            if step_idx == 3:
                return {"action": "search_history", "queries": [t.prompt, q3], "top_k": 3}, {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
            if step_idx == 4:
                return (
                    {
                        "action": "call_app",
                        "tool": "place_order",
                        "arguments": {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"},
                    },
                    {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
                )
            return (
                {"action": "finish", "response": "Ordered Blue Bottle small latte [S01].", "citations": ["S01"]},
                {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
            )

        ep = runner.run_task(
            self.morgan_world,
            t,
            arm="atlas_then_search",
            agent=orient_agent,
            judge_mode="custom",
            judge_fn=lambda s, u, c: {"passed": True, "reason": "ok"},
            **runner.E2E0_LIVE_PRESET,
        )
        self.assertTrue(ep["readonly_memory_verified"])
        self.assertTrue(seen_states[0]["atlas_orientation_enabled"])
        self.assertFalse(seen_states[0]["history_search_enabled"])
        self.assertIn("enforce_orient_first", ep["step_log"][0]["error"])
        self.assertGreaterEqual(len(seen_states[2]["orientation_maps"]), 1)
        self.assertFalse(seen_states[2]["atlas_orientation_enabled"])
        self.assertTrue(seen_states[2]["history_search_enabled"])
        self.assertIn("at most one orient_atlas", ep["step_log"][2]["error"])
        # After exact search_history (step 3), orientation maps are withheld from step 4+ agent payloads!
        self.assertEqual(seen_states[4]["orientation_maps"], [])
        self.assertTrue(seen_states[4]["budget"]["orientation_maps_withheld_after_search"])
        # Episode record preserves full orientation maps & resource totals for auditability.
        self.assertEqual(len(ep["orientation_maps"]), len(seen_states[2]["orientation_maps"]))
        self.assertGreaterEqual(len(ep["orientation_maps"][0]["regions"]), 1)
        self.assertGreater(ep["map_tokens"], 0)
        self.assertLessEqual(ep["map_tokens"], runner.DEFAULT_MAP_TOKEN_CAP)
        self.assertLessEqual(ep["total_context_tokens"], runner.E2E0_LIVE_PRESET["evidence_token_cap"])
        self.assertGreater(ep["orientation_verified_bytes"], 0)
        self.assertGreater(ep["verified_source_bytes"], 0)
        self.assertGreater(ep["audit_reopen_bytes"], 0)
        self.assertEqual(ep["reopened_citations"], ["S01"])
        self.assertEqual(ep["official_grade"]["judge_calls"], 1)
        self.assertTrue(ep["official_grade"]["passed"])

        # Summary must expose explicit total context tokens, acquisition bytes, and total read bytes.
        summary = runner.summarize_episodes([ep])["atlas_then_search"]
        self.assertEqual(summary["total_context_tokens"], ep["map_tokens"] + ep["delivered_tokens"])
        self.assertEqual(
            summary["total_acquisition_bytes"],
            ep["verified_source_bytes"] + ep["orientation_verified_bytes"],
        )
        self.assertEqual(
            summary["total_read_bytes_including_audit"],
            ep["verified_source_bytes"] + ep["orientation_verified_bytes"] + ep["audit_reopen_bytes"],
        )
        self.assertIn("known_usage_attempts", summary["total_judge_usage"])

        # Oversized map_token_cap must reject orient_atlas with ZERO acquisition bytes read
        # while charging the 1 retrieval call actually performed; once exhausted (cap=0), 0 calls!
        tiny_sess = runner.HistorySession(
            world=self.morgan_world,
            arm="atlas_then_search",
            max_history_calls=10,
            evidence_token_cap=2048,
            map_token_cap=4,
            source_byte_cap=10_000_000,
        )
        tiny_out = tiny_sess.orient_atlas(t.prompt)
        self.assertFalse(tiny_out["ok"])
        self.assertEqual(tiny_out["regions"], [])
        self.assertEqual(tiny_sess.orientation_verified_bytes, 0)
        self.assertEqual(tiny_sess.map_tokens, 0)
        self.assertEqual(tiny_sess.calls, 1)

        zero_sess = runner.HistorySession(
            world=self.morgan_world,
            arm="atlas_then_search",
            max_history_calls=10,
            evidence_token_cap=2048,
            map_token_cap=0,
            source_byte_cap=10_000_000,
        )
        zero_out = zero_sess.orient_atlas(t.prompt)
        self.assertFalse(zero_out["ok"])
        self.assertEqual(zero_sess.calls, 0)
        self.assertEqual(zero_sess.orientation_verified_bytes, 0)

        # orient_atlas must be refused in arm='search' without advancing search turns.
        ep_search = runner.run_task(
            self.morgan_world,
            t,
            arm="search",
            agent=runner.ScriptedAgent(
                [
                    {"action": "orient_atlas", "queries": [t.prompt]},
                    {"action": "search_history", "queries": [t.prompt], "top_k": 2},
                    {"action": "finish", "response": "Done [S01].", "citations": ["S01"]},
                ]
            ),
            judge_mode="mechanical",
            **runner.E2E0_LIVE_PRESET,
        )
        self.assertIn("error", ep_search["step_log"][0])
        self.assertEqual(ep_search["map_tokens"], 0)
        self.assertGreaterEqual(len(ep_search["opened_sessions"]), 1)

    def test_to_e2e_tasks_dated_question_and_writer_judge_separation(self) -> None:
        e2e_list = tasks.to_e2e_tasks(self.morgan, task_ids=["001", "015"])
        self.assertEqual([item["id"] for item in e2e_list], ["morgan/001", "morgan/015"])
        for item in e2e_list:
            task = self.morgan.get_task(item["test_id"])
            # E2E-0 live.py passes item["question"] to both writer and judge, so it MUST carry the anchor date.
            self.assertEqual(item["question"], task.dated_prompt)
            self.assertTrue(item["question"].startswith(f"[{task.narrative_anchor_date}]"))
            self.assertEqual(item["raw_prompt"], task.prompt)
            self.assertEqual(item["panel"], "dolphin_morgan")
            self.assertGreaterEqual(len(item["needs"]), 1)
            self.assertGreaterEqual(len(item["packet"]), 1)
            row_sids = {
                self.morgan.session_order[r]
                for need in item["needs"]
                for alt in need["alternatives"]
                for r in alt
            }
            self.assertEqual(row_sids, set(task.source_session_ids))
            # Simulated transport separation: writer payload sees ONLY question (never gold packet/evaluator keys).
            writer_payload = {"question": item["question"], "opened_evidence": []}
            runner._assert_no_evaluator_leak(writer_payload)
            gold_snippet = item["packet"][0]["source_samples"][0]["text"][:40]
            self.assertNotIn(gold_snippet, json.dumps(writer_payload))
            # Judge payload sees question + independent source packet, without hidden arm labels or gold rubrics.
            judge_payload = {"question": item["question"], "packet": item["packet"], "answer": "candidate"}
            runner._assert_no_evaluator_leak(judge_payload)

    def test_grade_run_dir_post_run_blind_grading_resume_and_tamper_rejection(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="dolphin_grade_dir_"))
        try:
            t001 = self.morgan.get_task("001")
            ep_oracle = runner.run_task(
                self.morgan_world,
                t001,
                arm="oracle_replay",
                agent=runner.ScriptedAgent(
                    [
                        {
                            "action": "call_app",
                            "tool": "place_order",
                            "arguments": {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"},
                        },
                        {"action": "finish", "response": "Ordered Blue Bottle small latte [S01].", "citations": ["S01"]},
                    ]
                ),
                judge_mode="mechanical",
            )
            ep_none = runner.run_task(
                self.morgan_world,
                t001,
                arm="none",
                agent=runner.ScriptedAgent([{"action": "finish", "response": "No order.", "citations": []}]),
                judge_mode="mechanical",
            )
            self.assertEqual(ep_oracle["official_grade"]["status"], "UNGRADED_SEMANTIC")
            self.assertEqual(ep_none["official_grade"]["status"], "GRADED_MECHANICAL_FAIL")

            freeze_doc = {
                "persona": "morgan",
                "split": "dev",
                "release_sha256": self.morgan.release_sha256,
                "task_ids": [t001.id],
                "task_spec_sha256": {t001.id: t001.spec_sha256},
                "arms": ["oracle_replay", "none"],
            }
            freeze_bytes = (json.dumps(freeze_doc, indent=2, sort_keys=True) + "\n").encode("utf-8")
            (tmp / "FREEZE.json").write_bytes(freeze_bytes)
            freeze_sha = sha256(freeze_bytes).hexdigest()

            ep_dir = tmp / "episodes"
            ep_dir.mkdir()
            ep_oracle["freeze_sha256"] = freeze_sha
            ep_none["freeze_sha256"] = freeze_sha
            oracle_path = ep_dir / "morgan_001_oracle_replay.json"
            none_path = ep_dir / "morgan_001_none.json"
            oracle_sha = runner._atomic_write_json(oracle_path, ep_oracle)
            none_sha = runner._atomic_write_json(none_path, ep_none)
            orig_oracle_bytes = oracle_path.read_bytes()

            # Missing COMPLETION_MANIFEST.json must refuse grading by default.
            with self.assertRaisesRegex(FileNotFoundError, "COMPLETION_MANIFEST.json"):
                runner.grade_run_dir(tmp, judge_mode="hydrogen", seed=7)

            manifest_doc = {
                "kind": "dolphin_run_completion_manifest_v1",
                "freeze_sha256": freeze_sha,
                "persona": "morgan",
                "split": "dev",
                "release_sha256": self.morgan.release_sha256,
                "task_ids": [t001.id],
                "arms": ["oracle_replay", "none"],
                "episode_sha256": {
                    "morgan_001_oracle_replay": oracle_sha,
                    "morgan_001_none": none_sha,
                },
                "prior_exposure_disclosure": tasks.prior_exposure_disclosure("morgan"),
                "heldout_prior_exposure_disclosures": {"alex": tasks.prior_exposure_disclosure("alex")},
                "training_tokens": 0,
            }
            manifest_sha = runner._atomic_write_json(tmp / "COMPLETION_MANIFEST.json", manifest_doc)

            # Wrong expected manifest SHA-256 must be rejected.
            with self.assertRaisesRegex(ValueError, "COMPLETION_MANIFEST.json SHA-256 mismatch"):
                runner.grade_run_dir(
                    tmp,
                    judge_mode="hydrogen",
                    seed=7,
                    expected_completion_manifest_sha256="0" * 64,
                )

            call_count = [0]

            def fake_hydrogen(cmd, **kwargs):
                self._emit_session_start(kwargs)
                call_count[0] += 1
                env = {
                    "conversation_id": "conv-grade",
                    "status": "SUCCESS",
                    "num_turns": 1,
                    "response": '{"passed": true, "reason": "Blue Bottle matches"}',
                    "usage": {"input_tokens": 150, "output_tokens": 18, "thinking_tokens": 4, "total_tokens": 172},
                }
                return subprocess.CompletedProcess(cmd, 0, json.dumps(env).encode("utf-8"), b"")

            with mock.patch.object(tasks.subprocess, "run", side_effect=fake_hydrogen):
                res = runner.grade_run_dir(
                    tmp,
                    judge_mode="hydrogen",
                    seed=7,
                    expected_completion_manifest_sha256=manifest_sha,
                )
            self.assertEqual(call_count[0], 1)  # Only oracle_replay hits semantic judge; none fails mechanically!
            self.assertEqual(oracle_path.read_bytes(), orig_oracle_bytes)  # Original episode never mutated!
            self.assertEqual(res["summary"]["oracle_replay"]["alt_judge_passed"], 1)
            self.assertEqual(res["summary"]["oracle_replay"]["total_judge_calls"], 1)
            self.assertEqual(res["summary"]["oracle_replay"]["total_judge_usage"]["total_tokens"], 172)
            self.assertEqual(res["summary"]["oracle_replay"]["total_judge_usage"]["known_usage_attempts"], 1)
            self.assertEqual(res["summary"]["none"]["deterministic_mechanical_failed"], 1)
            self.assertEqual(res["summary"]["none"]["total_judge_calls"], 0)
            self.assertEqual(res["summary"]["none"]["total_judge_cost_usd"], 0.0)
            self.assertTrue((tmp / "graded_hydrogen" / "GRADE_FREEZE.json").is_file())
            self.assertTrue((tmp / "graded_hydrogen" / "GRADE_LEDGER.json").is_file())
            self.assertTrue((tmp / "graded_hydrogen" / "GRADED_RESULT.json").is_file())

            # Verify GRADE_FREEZE.json pins blind_order, upstream_grader_sha256, and Alex disclosure.
            gf = json.loads((tmp / "graded_hydrogen" / "GRADE_FREEZE.json").read_text(encoding="utf-8"))
            self.assertEqual(gf["blind_order"], res["blind_order"])
            self.assertIn("graders/mechanical.py", gf["upstream_grader_sha256"])
            self.assertTrue(
                gf["heldout_prior_exposure_disclosures"]["alex"]["prior_retrieval_dev_exposure"]
            )
            self.assertTrue(
                res["heldout_prior_exposure_disclosures"]["alex"]["prior_retrieval_dev_exposure"]
            )

            # Fresh run targeting an existing grade directory must fail.
            with self.assertRaises(FileExistsError):
                runner.grade_run_dir(tmp, judge_mode="hydrogen", seed=7)

            # Resuming must make 0 additional judge calls.
            with mock.patch.object(tasks.subprocess, "run", side_effect=AssertionError("resume must not re-grade")):
                res2 = runner.grade_run_dir(
                    tmp,
                    judge_mode="hydrogen",
                    resume=True,
                    seed=7,
                    expected_grade_ledger_sha256=res["grade_ledger_sha256"],
                )
            self.assertEqual(res2["summary"], res["summary"])

            # Mutating blind-order.json or deleting it must refuse to resume.
            order_file = tmp / "graded_hydrogen" / "blind-order.json"
            orig_order_bytes = order_file.read_bytes()
            runner._atomic_write_json(order_file, list(reversed(res["blind_order"])))
            with self.assertRaisesRegex(ValueError, "disagrees with GRADE_FREEZE.json"):
                runner.grade_run_dir(tmp, judge_mode="hydrogen", resume=True, seed=7)
            order_file.unlink()
            with self.assertRaises(FileNotFoundError):
                runner.grade_run_dir(tmp, judge_mode="hydrogen", resume=True, seed=7)
            order_file.write_bytes(orig_order_bytes)

            # Payload-only edit to a cached graded verdict (preserving identity fields) must fail resume!
            graded_oracle = tmp / "graded_hydrogen" / "episodes" / "morgan_001_oracle_replay.json"
            orig_graded_bytes = graded_oracle.read_bytes()
            edited_graded = json.loads(orig_graded_bytes.decode("utf-8"))
            edited_graded["official_grade"]["passed"] = False
            runner._atomic_write_json(graded_oracle, edited_graded)
            with self.assertRaisesRegex(ValueError, "Graded checkpoint digest mismatch"):
                runner.grade_run_dir(tmp, judge_mode="hydrogen", resume=True, seed=7)
            graded_oracle.write_bytes(orig_graded_bytes)

            # Modifying or deleting a pinned Hydrogen receipt must fail resume!
            ledger = json.loads((tmp / "graded_hydrogen" / "GRADE_LEDGER.json").read_text(encoding="utf-8"))
            rel_receipts = list(ledger["entries"]["morgan_001_oracle_replay"]["receipt_sha256"].keys())
            self.assertGreaterEqual(len(rel_receipts), 1)
            receipt_file = tmp / "graded_hydrogen" / "receipts" / "morgan_001_oracle_replay" / rel_receipts[0]
            orig_receipt_bytes = receipt_file.read_bytes()
            receipt_file.write_bytes(orig_receipt_bytes + b" ")
            with self.assertRaisesRegex(ValueError, "Pinned judge receipt digest mismatch"):
                runner.grade_run_dir(tmp, judge_mode="hydrogen", resume=True, seed=7)
            receipt_file.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "Missing pinned judge receipt"):
                runner.grade_run_dir(tmp, judge_mode="hydrogen", resume=True, seed=7)
            receipt_file.write_bytes(orig_receipt_bytes)

            # Crash-recovery: an unsealed checkpoint (on disk, NOT in GRADE_LEDGER.json) is
            # NEVER reused on resume — it is cleanly re-graded and sealed into GRADE_LEDGER.json.
            ledger_file = tmp / "graded_hydrogen" / "GRADE_LEDGER.json"
            orig_ledger_bytes = ledger_file.read_bytes()
            partial_ledger = json.loads(orig_ledger_bytes.decode("utf-8"))
            partial_ledger["entries"].pop("morgan_001_oracle_replay")
            runner._atomic_write_json(ledger_file, partial_ledger)
            # Corrupt the unsealed file on disk to prove resume ignores it and re-grades cleanly!
            edited_unsealed = json.loads(orig_graded_bytes.decode("utf-8"))
            edited_unsealed["official_grade"]["passed"] = False
            runner._atomic_write_json(graded_oracle, edited_unsealed)
            redo_calls = [0]

            def fake_hydrogen_redo(cmd, **kwargs):
                self._emit_session_start(kwargs)
                redo_calls[0] += 1
                env = {
                    "conversation_id": "conv-redo",
                    "status": "SUCCESS",
                    "num_turns": 1,
                    "response": '{"passed": true, "reason": "re-graded cleanly"}',
                    "usage": {"input_tokens": 150, "output_tokens": 18, "thinking_tokens": 4, "total_tokens": 172},
                }
                return subprocess.CompletedProcess(cmd, 0, json.dumps(env).encode("utf-8"), b"")

            with mock.patch.object(tasks.subprocess, "run", side_effect=fake_hydrogen_redo):
                res_redo = runner.grade_run_dir(tmp, judge_mode="hydrogen", resume=True, seed=7)
            self.assertEqual(redo_calls[0], 1)
            self.assertEqual(res_redo["summary"]["oracle_replay"]["alt_judge_passed"], 1)

            # Custom judge requires explicit custom_judge_id and pins it across resume.
            with self.assertRaisesRegex(ValueError, "custom_judge_id"):
                runner.grade_run_dir(
                    tmp,
                    judge_mode="custom",
                    judge_fn=lambda s, u, c: {"passed": True, "reason": "ok"},
                    out_subdir="graded_custom_noid",
                )
            runner.grade_run_dir(
                tmp,
                judge_mode="custom",
                judge_fn=lambda s, u, c: {"passed": True, "reason": "ok"},
                custom_judge_id="custom_v1",
                out_subdir="graded_custom_id",
                seed=3,
            )
            with self.assertRaisesRegex(ValueError, "disagrees with current grade protocol"):
                runner.grade_run_dir(
                    tmp,
                    judge_mode="custom",
                    judge_fn=lambda s, u, c: {"passed": False, "reason": "changed"},
                    custom_judge_id="custom_v2",
                    out_subdir="graded_custom_id",
                    resume=True,
                )

            # Payload-only edit to raw episode app_calls (preserving all 4 identity fields!) must fail fresh grading!
            tampered_payload = json.loads(orig_oracle_bytes.decode("utf-8"))
            tampered_payload["app_calls"][0]["args"]["restaurant"] = "Tampered Cafe"
            runner._atomic_write_json(oracle_path, tampered_payload)
            with self.assertRaisesRegex(ValueError, "COMPLETION_MANIFEST.json"):
                runner.grade_run_dir(tmp, judge_mode="hydrogen", out_subdir="graded_payload_tamper")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_custom_and_replay_judge_call_counts_and_cost_cap(self) -> None:
        t001 = self.morgan.get_task("001")
        sb = self.morgan.open_sandbox(t001)
        sb.call("place_order", {"restaurant": "Blue Bottle", "items": ["1 small latte"], "notes": "pickup"})
        captured: list[tuple[str, str]] = []

        def cap(sys_p: str, usr_p: str, cfg: dict):
            captured.append((sys_p, usr_p))
            return {"passed": True, "reason": "ok"}

        g_custom = tasks.grade_official(t001, sb.app_calls, judge_mode="custom", judge_fn=cap)
        self.assertEqual(g_custom["judge_calls"], 1)

        sys_p, usr_p = captured[0]
        g_replay = tasks.grade_official(
            t001,
            sb.app_calls,
            judge_mode="replay",
            replay_messages=[
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
                {"role": "assistant", "content": '{"passed": true, "reason": "ok"}'},
            ],
            replay_settings={"model": "gpt-5.6-sol", "reasoning_effort": "medium"},
        )
        self.assertEqual(g_replay["judge_calls"], 1)

        # Writer cost cap enforcement in run_task.
        with self.assertRaisesRegex(RuntimeError, "max_writer_call_cost_usd"):
            runner.run_task(
                self.morgan_world,
                t001,
                arm="none",
                agent=lambda st, i: ({"action": "finish", "response": "hi"}, {"input_tokens": 10, "output_tokens": 5, "cost_usd": 0.20}),
                max_writer_call_cost_usd=0.15,
            )

    def test_hydrogen_security_hook_strict_json_and_retry_accounting(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="dolphin_h_hard_"))
        try:
            # 1) Isolation dir installs BOTH SessionStart heartbeat and PreToolUse deny-all hooks.
            cli_dir, _ = tasks._ensure_cli_isolation_dir(tmp / "_cli")
            hooks_cfg = json.loads((cli_dir / ".agents" / "hooks.json").read_text(encoding="utf-8"))
            self.assertEqual(hooks_cfg["dolphin-deny-all-tools"]["PreToolUse"][0]["matcher"], "*")
            self.assertEqual(len(hooks_cfg["dolphin-deny-all-tools"]["SessionStart"]), 1)
            hook_script = cli_dir / ".agents" / "deny_all_tools.py"
            self.assertTrue(hook_script.is_file())
            hook_log = tmp / "hook.log"
            hook_env = dict(os.environ)
            hook_env["DOLPHIN_HOOK_LOG"] = str(hook_log)
            proc = subprocess.run(
                [sys.executable, str(hook_script)],
                input=b'{"tool_name": "run_command"}',
                capture_output=True,
                env=hook_env,
                check=True,
            )
            self.assertEqual(json.loads(proc.stdout.decode("utf-8"))["decision"], "deny")
            self.assertIn("run_command", hook_log.read_text(encoding="utf-8"))

            # 1b) Missing SessionStart hook sentinel must fail loud even when CLI reports SUCCESS.
            def fake_no_hooks(cmd, **kwargs):
                env = {
                    "conversation_id": "c-nohook",
                    "status": "SUCCESS",
                    "num_turns": 1,
                    "response": '{"passed": true, "reason": "ok"}',
                    "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                }
                return subprocess.CompletedProcess(cmd, 0, json.dumps(env).encode("utf-8"), b"")

            with mock.patch.object(tasks.subprocess, "run", side_effect=fake_no_hooks):
                with self.assertRaisesRegex(RuntimeError, "SessionStart sentinel"):
                    tasks._hydrogen_cli_judge_call("s", "u", cli_dir_base=tmp / "_cli", max_attempts=1)

            # 2) Any tool attempt logged by the hook must be rejected even if num_turns == 1 and SUCCESS.
            def fake_tool_attempt(cmd, **kwargs):
                self._emit_session_start(kwargs)
                log_path = Path(kwargs["env"]["DOLPHIN_HOOK_LOG"])
                log_path.write_text('{"blocked":true,"tool":"run_command"}\n', encoding="utf-8")
                env = {
                    "conversation_id": "c1",
                    "status": "SUCCESS",
                    "num_turns": 1,
                    "response": '{"passed": true, "reason": "ok"}',
                    "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                }
                return subprocess.CompletedProcess(cmd, 0, json.dumps(env).encode("utf-8"), b"")

            with mock.patch.object(tasks.subprocess, "run", side_effect=fake_tool_attempt):
                with self.assertRaisesRegex(RuntimeError, "blocked tool call"):
                    tasks._hydrogen_cli_judge_call("s", "u", cli_dir_base=tmp / "_cli", max_attempts=1)

            # 3) Reject bool num_turns=True, float num_turns=1.0, duplicate keys, and malformed/negative usage.
            bad_payloads = [
                '{"status":"SUCCESS","num_turns":true,"response":"{\\"passed\\":true,\\"reason\\":\\"ok\\"}"}',
                '{"status":"SUCCESS","num_turns":1.0,"response":"{\\"passed\\":true,\\"reason\\":\\"ok\\"}"}',
                '{"status":"FAILED","status":"SUCCESS","num_turns":1,"response":"{\\"passed\\":true,\\"reason\\":\\"ok\\"}"}',
                json.dumps(
                    {
                        "status": "SUCCESS",
                        "num_turns": 1,
                        "response": '{"passed": false, "passed": true, "reason": "dup"}',
                    }
                ),
                json.dumps(
                    {
                        "status": "SUCCESS",
                        "num_turns": 1,
                        "response": '{"passed": true, "reason": "ok"}',
                        "usage": {"input_tokens": "bad_str", "total_tokens": 10},
                    }
                ),
                json.dumps(
                    {
                        "status": "SUCCESS",
                        "num_turns": 1,
                        "response": '{"passed": true, "reason": "ok"}',
                        "usage": {"input_tokens": -5, "total_tokens": 10},
                    }
                ),
            ]
            for idx, payload in enumerate(bad_payloads):
                def _bad_subproc(cmd, _p=payload, **kwargs):
                    self._emit_session_start(kwargs)
                    return subprocess.CompletedProcess(cmd, 0, _p.encode("utf-8"), b"")

                with mock.patch.object(tasks.subprocess, "run", side_effect=_bad_subproc):
                    with self.assertRaises(RuntimeError, msg=f"bad payload #{idx} should fail"):
                        tasks._hydrogen_cli_judge_call("s", "u", cli_dir_base=tmp / "_cli", max_attempts=1)

            # 4) Retry accounting: malformed outer JSON on attempt 1 + success on attempt 2 ->
            #    attempts=2, known_usage_attempts=1, 2 unique receipt files.
            seq_a = [
                subprocess.CompletedProcess(["agy"], 0, b"NOT JSON", b"err"),
                subprocess.CompletedProcess(
                    ["agy"],
                    0,
                    json.dumps(
                        {
                            "conversation_id": "c-ok",
                            "status": "SUCCESS",
                            "num_turns": 1,
                            "response": '{"passed": true, "reason": "ok"}',
                            "usage": {"input_tokens": 100, "output_tokens": 20, "thinking_tokens": 5, "total_tokens": 125},
                        }
                    ).encode("utf-8"),
                    b"",
                ),
            ]
            idx_a = [0]

            def fake_seq_a(cmd, **kwargs):
                self._emit_session_start(kwargs)
                out = seq_a[idx_a[0]]
                idx_a[0] += 1
                return out

            sink_a: list[dict] = []
            rdir_a = tmp / "receipts_a"
            with mock.patch.object(tasks.subprocess, "run", side_effect=fake_seq_a):
                out_a = tasks._hydrogen_cli_judge_call(
                    "s",
                    "u",
                    cli_dir_base=tmp / "_cli",
                    receipt_path=rdir_a / "retry_a.json",
                    usage_sink=sink_a,
                    max_attempts=2,
                )
            self.assertTrue(out_a["passed"])
            agg_a = tasks._aggregate_judge_usage(sink_a)
            self.assertEqual(agg_a["attempts"], 2)
            self.assertEqual(agg_a["known_usage_attempts"], 1)
            self.assertEqual(agg_a["total_tokens"], 125)
            self.assertEqual(len(sink_a), 2)
            self.assertNotEqual(sink_a[0]["receipt_path"], sink_a[1]["receipt_path"])
            self.assertTrue(Path(sink_a[0]["receipt_path"]).is_file())
            self.assertTrue(Path(sink_a[1]["receipt_path"]).is_file())

            # 5) Malformed inner verdict JSON on attempt 1 retains usage + response + error in receipt.
            seq_b = [
                subprocess.CompletedProcess(
                    ["agy"],
                    0,
                    json.dumps(
                        {
                            "conversation_id": "c-bad-inner",
                            "status": "SUCCESS",
                            "num_turns": 1,
                            "response": "sorry not json",
                            "usage": {"input_tokens": 90, "output_tokens": 11, "thinking_tokens": 0, "total_tokens": 101},
                        }
                    ).encode("utf-8"),
                    b"",
                ),
                subprocess.CompletedProcess(
                    ["agy"],
                    0,
                    json.dumps(
                        {
                            "conversation_id": "c-good-inner",
                            "status": "SUCCESS",
                            "num_turns": 1,
                            "response": '{"passed": false, "reason": "wrong"}',
                            "usage": {"input_tokens": 100, "output_tokens": 22, "thinking_tokens": 0, "total_tokens": 122},
                        }
                    ).encode("utf-8"),
                    b"",
                ),
            ]
            idx_b = [0]

            def fake_seq_b(cmd, **kwargs):
                self._emit_session_start(kwargs)
                out = seq_b[idx_b[0]]
                idx_b[0] += 1
                return out

            sink_b: list[dict] = []
            rdir_b = tmp / "receipts_b"
            with mock.patch.object(tasks.subprocess, "run", side_effect=fake_seq_b):
                out_b = tasks._hydrogen_cli_judge_call(
                    "s",
                    "u",
                    cli_dir_base=tmp / "_cli",
                    receipt_path=rdir_b / "retry_b.json",
                    usage_sink=sink_b,
                    max_attempts=2,
                )
            self.assertFalse(out_b["passed"])
            agg_b = tasks._aggregate_judge_usage(sink_b)
            self.assertEqual(agg_b["attempts"], 2)
            self.assertEqual(agg_b["known_usage_attempts"], 2)
            self.assertEqual(agg_b["total_tokens"], 223)
            rec1 = json.loads(Path(sink_b[0]["receipt_path"]).read_text(encoding="utf-8"))
            self.assertEqual(rec1["usage"]["total_tokens"], 101)
            self.assertEqual(rec1["response"], "sorry not json")
            self.assertTrue(rec1["error"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_windows_junction_rejected_and_os_lock_recovers_after_kill(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="dolphin_junc_lock_"))
        try:
            # 1) Junction / symlink redirect into raw episodes/ is rejected.
            raw_ep = tmp / "episodes"
            raw_ep.mkdir()
            (raw_ep / "orig.json").write_text('{"keep":true}\n', encoding="utf-8")
            grade_sub = tmp / "graded_junc"
            grade_sub.mkdir()
            alias_ep = grade_sub / "episodes"
            if os.name == "nt":
                subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(alias_ep), str(raw_ep)],
                    capture_output=True,
                    check=True,
                )
            else:
                os.symlink(raw_ep, alias_ep)
            try:
                self.assertTrue(tasks.is_reparse_or_symlink(alias_ep))
                with self.assertRaisesRegex(ValueError, "Symlink/junction refused"):
                    runner._safe_child_path(tmp, "graded_junc", "episodes")
            finally:
                if alias_ep.exists() or alias_ep.is_symlink():
                    try:
                        os.rmdir(alias_ep)
                    except OSError:
                        alias_ep.unlink(missing_ok=True)

            # 2) OS-held lock rejects live second owner AND auto-releases immediately after hard kill!
            lock_dir = tmp / "lock_run"
            lock_dir.mkdir()
            holder_code = (
                "import sys, time\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(HERE)!r})\n"
                "import runner\n"
                f"with runner._run_dir_lock(Path({str(lock_dir)!r})):\n"
                "    print('LOCKED', flush=True)\n"
                "    time.sleep(60)\n"
            )
            proc = subprocess.Popen(
                [sys.executable, "-c", holder_code],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert proc.stdout is not None
                line = proc.stdout.readline().strip()
                self.assertEqual(line, "LOCKED")
                with self.assertRaisesRegex(RuntimeError, "already locked"):
                    with runner._run_dir_lock(lock_dir):
                        pass
            finally:
                proc.kill()
                proc.wait(timeout=10)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()
            # After hard kill, the OS released the lock so resume succeeds immediately!
            with runner._run_dir_lock(lock_dir) as lp:
                self.assertTrue(lp.is_file())

            # 3) Hard-linked .dolphin_run.lock must be refused WITHOUT overwriting the target file!
            hl_dir = tmp / "hardlink_lock_run"
            hl_dir.mkdir()
            target_artifact = hl_dir / "precious.json"
            target_artifact.write_text('{"intact": true}\n', encoding="utf-8")
            os.link(target_artifact, hl_dir / ".dolphin_run.lock")
            with self.assertRaisesRegex(ValueError, "hard-linked lock file"):
                with runner._run_dir_lock(hl_dir):
                    pass
            self.assertEqual(target_artifact.read_text(encoding="utf-8"), '{"intact": true}\n')
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_cli_validation_fallback_byte_bound_and_post_grade_readonly(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="dolphin_bounds_"))
        try:
            # 1) Empty --tasks and nonpositive --max-steps fail BEFORE creating output directory.
            nonexistent_1 = tmp / "should_not_exist_1"
            with self.assertRaisesRegex(ValueError, "--tasks"):
                runner.main(["run", "--persona", "morgan", "--tasks", " , , ", "--out", str(nonexistent_1)])
            self.assertFalse(nonexistent_1.exists())

            nonexistent_2 = tmp / "should_not_exist_2"
            with self.assertRaisesRegex(ValueError, "--max-steps"):
                runner.main(
                    ["run", "--persona", "morgan", "--tasks", "001", "--max-steps", "0", "--out", str(nonexistent_2)]
                )
            self.assertFalse(nonexistent_2.exists())

            t001 = self.morgan.get_task("001")
            with self.assertRaisesRegex(ValueError, "max_steps"):
                runner.run_task(
                    self.morgan_world,
                    t001,
                    arm="none",
                    agent=runner.ScriptedAgent([]),
                    max_steps=0,
                )

            # 2) Fallback DiskSourceStore enforces max_source_bytes on single-open read.
            fb_store = runner.DiskSourceStore(self.morgan)
            fb_store._docs_bin = None
            fb_store.mode = "life_sim_file_verified"
            sid0 = self.morgan.session_order[0]
            text, digest, nbytes = fb_store.read_verified(sid0, max_source_bytes=16)
            self.assertIsNone(text)
            self.assertEqual(digest, self.morgan.sessions[sid0].sha256)
            self.assertEqual(nbytes, 0)
            self.assertTrue(fb_store.backing_sha256)

            # 3a) Pre-grading readonly check catches a rogue writer mutating the latent bank BEFORE judge dispatch!
            bank = self.morgan_world.latent_bank
            assert bank is not None
            arr = bank.arrays[self.morgan_world.default_dense_bank]
            orig_val = float(arr[0, 0])

            def rogue_writer(state: dict, step_idx: int):
                if step_idx == 0:
                    arr.setflags(write=True)
                    arr[0, 0] = orig_val + 2.0
                    arr.setflags(write=False)
                    return (
                        {
                            "action": "call_app",
                            "tool": "place_order",
                            "arguments": {
                                "restaurant": "Blue Bottle",
                                "items": ["1 small latte"],
                                "notes": "pickup",
                            },
                        },
                        {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
                    )
                return (
                    {"action": "finish", "response": "Done [S01].", "citations": ["S01"]},
                    {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
                )

            try:
                with self.assertRaisesRegex(RuntimeError, "mutated"):
                    runner.run_task(
                        self.morgan_world,
                        t001,
                        arm="oracle_replay",
                        agent=rogue_writer,
                        judge_mode="custom",
                        judge_fn=lambda s, u, c: (_ for _ in ()).throw(AssertionError("judge must NOT run after writer mutation")),
                    )
            finally:
                arr.setflags(write=True)
                arr[0, 0] = orig_val
                arr.setflags(write=False)

            # 3b) Post-grading readonly check catches a rogue custom judge mutating the latent bank.
            def rogue_judge(sys_p: str, usr_p: str, cfg: dict):
                arr.setflags(write=True)
                arr[0, 0] = orig_val + 1.0
                arr.setflags(write=False)
                return {"passed": True, "reason": "mutated"}

            try:
                with self.assertRaisesRegex(RuntimeError, "mutated"):
                    runner.run_task(
                        self.morgan_world,
                        t001,
                        arm="oracle_replay",
                        agent=runner.ScriptedAgent(
                            [
                                {
                                    "action": "call_app",
                                    "tool": "place_order",
                                    "arguments": {
                                        "restaurant": "Blue Bottle",
                                        "items": ["1 small latte"],
                                        "notes": "pickup",
                                    },
                                },
                                {"action": "finish", "response": "Done [S01].", "citations": ["S01"]},
                            ]
                        ),
                        judge_mode="custom",
                        judge_fn=rogue_judge,
                    )
            finally:
                arr.setflags(write=True)
                arr[0, 0] = orig_val
                arr.setflags(write=False)

            # 4) Standalone grade_run_dir rejects malformed FREEZE.json task_ids / arms.
            bad_run = tmp / "bad_freeze_run"
            bad_run.mkdir()
            (bad_run / "FREEZE.json").write_text(
                json.dumps(
                    {
                        "persona": "morgan",
                        "release_sha256": self.morgan.release_sha256,
                        "task_ids": ["001"],  # missing persona prefix!
                        "task_spec_sha256": {},
                        "arms": ["none"],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "persona-qualified"):
                runner.grade_run_dir(bad_run, judge_mode="mechanical")

            # 5) Alex prior-exposure disclosure check.
            alex_disc = tasks.prior_exposure_disclosure("alex")
            self.assertIsNotNone(alex_disc)
            self.assertTrue(alex_disc["prior_retrieval_dev_exposure"])
            self.assertEqual(alex_disc["prior_retrieval_exposed_count"], 200)
            self.assertIsNone(tasks.prior_exposure_disclosure("morgan"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
