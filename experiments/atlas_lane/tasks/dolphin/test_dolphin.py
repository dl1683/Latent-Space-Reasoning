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
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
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
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
