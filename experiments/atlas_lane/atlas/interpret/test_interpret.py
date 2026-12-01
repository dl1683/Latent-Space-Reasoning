"""Offline unit & integration tests for the Atlas Interpretation Layer (`A/atlas/interpret/`)."""
from __future__ import annotations

import errno
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

LSR_ROOT = Path("C:/Users/devan/Projects/Latent-Space-Reasoning-rr")
if str(LSR_ROOT) not in sys.path:
    sys.path.insert(0, str(LSR_ROOT))

from experiments.atlas_lane import atlas as atlas_mod
from experiments.atlas_lane.atlas.interpret import (
    AgyInterpreter,
    DeterministicInterpreter,
    LocalQwenInterpreter,
    RegionEvidenceBundle,
    audit_map,
    clean_model_output,
    extract_bundle_from_atlas,
    grade_maps,
    make_summarizer,
    plan_map_batches,
    prepare_blind_map_items,
    validate_map_grades,
)
from experiments.atlas_lane.atlas.interpret.grade_maps import MapGradeError, _extract_grades_json


def _toy_encoder(texts: list[str], is_query: bool) -> np.ndarray:
    dim = 16
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        words = [w.strip(".,:;!?()[]{}\"'").lower() for w in t.split() if w.strip()]
        for w in words:
            out[i, sum(ord(c) for c in w) % dim] += 1.0
        if not words or float(np.linalg.norm(out[i])) <= 1e-8:
            out[i, 0] = 1.0
        out[i] /= float(np.linalg.norm(out[i]))
    return out


class TestAtlasInterpret(unittest.TestCase):
    def _sample_bundle(self, *, with_authority: bool = True) -> RegionEvidenceBundle:
        return RegionEvidenceBundle(
            corpus_id="rfc_http_cache",
            version_pin="9d8999a0a5a31234567890",
            generation=1,
            encoder="bge_isolated",
            bank="isolated",
            scan_mode="exact",
            task="Using the operative HTTP caching authority, classify POST invalidation.",
            phrasings=[
                "RFC 9111 POST 200 cache invalidation request target Location",
                "RFC 9111 section 4.4 unsafe method invalidation rules",
                "HTTP cache invalidation POST 200 target URI Location URI",
            ],
            coarse_organization=[
                {
                    "coarse_id": "C00",
                    "phrasing_hits": 3,
                    "doc_count": 8,
                    "issuers": {"RFC 9111": 4, "RFC 7234": 2},
                    "families": {"RFC section": 6, "RFC header": 1},
                    "date_range": {"min": "2014-06", "max": "2022-06", "count_dated": 7},
                    "statuses": {"active": 6, "superseded": 1},
                    "member_regions": ["R001", "R002"],
                }
            ],
            regions=[
                {
                    "region_id": "R001",
                    "parent_region_id": "C00",
                    "phrasing_hits": 3,
                    "score": 0.842,
                    "counts": {"matched_docs": 3, "region_docs": 4, "matched_units": 12, "region_units": 20},
                    "descriptors": {"max_unit_cos": 0.87, "centroid_cos": 0.78, "cohesion": 0.85},
                    "coarse_issuers": {"RFC 9111": 4, "RFC 7234": 2},
                    "types": {"RFC section": 3},
                    "date_range": {"min": "2014-06", "max": "2022-06", "count_dated": 3},
                    "statuses": {"active": 2, "superseded": 1},
                    "members": [
                        {
                            "doc_id": "old-rule",
                            "title": "RFC 7234 section 4.4 Invalidation",
                            "type": "RFC section",
                            "date": "2014-06",
                            "status": "superseded",
                            "ref_no": "RFC 7234",
                            "superseded_by": ["supersession"],
                            "unit_score": 0.87,
                            "pointer": "old-rule@0-120",
                        },
                        {
                            "doc_id": "origin",
                            "title": "RFC 9110 section 4.3.1 Origin",
                            "type": "RFC section",
                            "date": "2022-06",
                            "status": "active",
                            "ref_no": "RFC 9110",
                            "superseded_by": [],
                            "unit_score": 0.76,
                            "pointer": "origin@10-95",
                        },
                    ],
                    "authority_witnesses": (
                        [
                            {
                                "doc_id": "supersession",
                                "title": "RFC 9111 header Obsoletes 7234",
                                "type": "RFC header",
                                "date": "2022-06",
                                "status": "active",
                                "role": "supersession_witness_for:old-rule",
                                "pointer": "supersession@0-15",
                            }
                        ]
                        if with_authority
                        else []
                    ),
                    "status_contrasts": [],
                    "centroid_neighbours": [
                        {
                            "region_id": "R003",
                            "parent_region_id": "C00",
                            "cosine": 0.72,
                            "unit_count": 14,
                            "types": {"RFC section": 2},
                            "sample_titles": ["RFC 9110 section 9.3.3 POST"],
                        }
                    ],
                }
            ],
            gaps_and_authority={
                "coverage_tier": "strong",
                "best_unit_cos": 0.87,
                "gap_confidence": "low",
                "epistemic_status": "OPEN_UNCALIBRATED",
                "withdrawn_nearby": [{"doc_id": "new-rule", "withdrawn_at_gen": 1, "rank": 2}] if with_authority else [],
                "authority_witnesses": (
                    [
                        {
                            "doc_id": "supersession",
                            "title": "RFC 9111 header Obsoletes 7234",
                            "type": "RFC header",
                            "date": "2022-06",
                            "status": "active",
                            "role": "supersession_witness_for:old-rule",
                            "pointer": "supersession@0-15",
                        }
                    ]
                    if with_authority
                    else []
                ),
                "authority_notes": ["Region R001 contains superseded authority; open supersession@0-15."] if with_authority else [],
                "not_found_in_top_regions": ["RFC 9111 section 4.4 (max_cos=0.62 vs floor=0.70, conf=medium)"],
                "outside_top_regions": [],
            },
            corpus_terms=["RFC 7234", "RFC 9111", "RFC 9110", "old-rule", "supersession", "new-rule"],
            valid_pointers=["old-rule@0-120", "origin@10-95", "supersession@0-15"],
            map_cost={"encode_ms": 12.0, "scan_ms": 5.0, "bytes_read_from_text": 0},
            bytes_read_from_text=0,
        )

    def test_deterministic_passes_mechanical_audit_and_preserves_all_5_sections(self) -> None:
        bundle = self._sample_bundle(with_authority=True)
        res = DeterministicInterpreter().interpret(bundle)
        self.assertTrue(res.audit["within_300_words"])
        self.assertTrue(res.audit["ends_cleanly"])
        self.assertTrue(res.audit["all_5_sections"])
        self.assertTrue(res.audit["sections_in_order"])
        self.assertTrue(res.audit["zero_hallucinated_pointers"])
        self.assertTrue(res.audit["hedged_gap_present"])
        self.assertFalse(res.audit["unhedged_absence_violation"])
        self.assertTrue(res.audit["authority_surfaced_ok"])
        self.assertTrue(res.audit["mechanical_pass"])

    def test_audit_catches_all_defects_and_avoids_negated_false_positive(self) -> None:
        bundle = self._sample_bundle(with_authority=True)
        bad_map = (
            "Coverage: OPEN_UNCALIBRATED with bare gap_confidence on 6T_2207202640ED4D36A4814429.pdf.\n"
            "Organisation & Status: Dated 2026-12- and December 0; no active successor exists in the corpus.\n"
            "Corpus Terms: RFC 7234.\n"
            "Where to Look: Open fabricated-doc@99-120 and old-rule@x-y and old-rule@0–120 for details\n"
            "Gaps (Hedged): No absent aspects were not found"
        )
        aud = audit_map(bad_map, bundle)
        self.assertFalse(aud["ends_cleanly"])
        self.assertFalse(aud["zero_hallucinated_pointers"])
        self.assertEqual(len(aud["hallucinated_pointers"]), 3)
        self.assertTrue(aud["garbled_label_leak"])
        self.assertTrue(aud["internal_jargon_leak"])
        self.assertTrue(aud["unhedged_absence_violation"])
        self.assertTrue(aud["double_negative_violation"])
        self.assertFalse(aud["authority_surfaced_ok"])
        self.assertFalse(aud["mechanical_pass"])

        # Negated absence phrasing must NOT trigger unhedged_absence_violation.
        hedged_map = (
            "Coverage: Top region R001 surfaces superseded RFC 7234 and active RFC 9110 Origin.\n"
            "Organisation & Status: RFC 7234 old-rule is superseded; new-rule was withdrawn at this pin; open supersession first.\n"
            "Corpus Terms: RFC 7234, RFC 9111, RFC 9110, old-rule, supersession, new-rule.\n"
            "Where to Look:\n"
            "- supersession@0-15 — RFC 9111 header Obsoletes 7234.\n"
            "- old-rule@0-120 — RFC 7234 section 4.4.\n"
            "Gaps (Hedged): RFC 9111 section 4.4 was not found in the top regions; we cannot conclude it is absent from the corpus."
        )
        aud2 = audit_map(hedged_map, bundle)
        self.assertFalse(aud2["unhedged_absence_violation"])
        self.assertTrue(aud2["mechanical_pass"])

    def test_strict_from_dict_rejects_missing_or_nonzero_bytes(self) -> None:
        raw = self._sample_bundle().to_dict()
        raw["bytes_read_from_text"] = 10
        with self.assertRaises(ValueError):
            RegionEvidenceBundle.from_dict(raw)
        del raw["bytes_read_from_text"]
        with self.assertRaises(ValueError):
            RegionEvidenceBundle.from_dict(raw)

    def test_clean_model_output_strips_think_and_fences(self) -> None:
        raw = "<think>internal reasoning</think>\n```markdown\nCoverage: Clean text.\n```"
        self.assertEqual(clean_model_output(raw), "Coverage: Clean text.")

    def test_live_synthetic_atlas_extraction_and_summarizer_hook(self) -> None:
        docs = [
            {
                "doc_id": "old-rule",
                "title": "RFC 7234 section 4.4 Cache Invalidation",
                "text": "A cache MUST invalidate the effective Request URI and Location URI on same host.",
                "date": "2014-06",
            },
            {
                "doc_id": "new-rule",
                "title": "RFC 9111 section 4.4 Invalidation",
                "text": "A cache MUST invalidate the target URI and MAY invalidate distinct same-origin URIs.",
                "date": "2022-06",
            },
            {
                "doc_id": "supersession",
                "title": "RFC 9111 header",
                "text": "Obsoletes: 7234\nInternet Engineering Task Force RFC 9111 HTTP Caching.",
                "date": "2022-06",
            },
            {
                "doc_id": "origin",
                "title": "RFC 9110 section 4.3.1 Origin",
                "text": "Two URIs share an origin only when scheme, host, and port match.",
                "date": "2022-06",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "rfc_toy"
            with atlas_mod.build(
                docs,
                out_dir,
                corpus_id="rfc_toy",
                custom_encoder=_toy_encoder,
                custom_dim=16,
                k_fine=3,
                k_coarse=2,
            ) as a0:
                with a0.update(remove=["new-rule"], expected_pin=a0.pin, event="G4_withdraw") as a1:
                    bundle = extract_bundle_from_atlas(
                        a1,
                        [
                            "RFC 9111 POST cache invalidation Location URI",
                            "RFC 7234 obsoleted cache invalidation rule",
                            "HTTP origin scheme host port invalidation",
                        ],
                        task="Classify POST cache invalidation at this snapshot.",
                        k_regions=3,
                    )
                    self.assertEqual(bundle.bytes_read_from_text, 0)
                    self.assertTrue(len(bundle.regions) >= 1)
                    self.assertTrue(len(bundle.valid_pointers) >= 1)
                    multi = a1.map_many(
                        ["RFC 9111 cache invalidation", "RFC 7234 obsoleted rule"],
                        k_regions=2,
                        summarizer=make_summarizer(backend="deterministic", task="Classify POST invalidation"),
                    )
                    self.assertIn("Coverage:", multi.summary)
                    self.assertEqual(multi.map_cost["bytes_read_from_text"], 0)

    def test_agy_interpreter_stream_json_and_tool_step_rejection(self) -> None:
        bundle = self._sample_bundle(with_authority=True)
        good_map = DeterministicInterpreter().interpret(bundle).map_text

        class _Proc:
            def __init__(self, stdout: bytes, returncode: int = 0) -> None:
                self.stdout = stdout
                self.stderr = b""
                self.returncode = returncode

        # 1. Valid stream_json default path
        stream_ok = (
            json.dumps({"event": "step_update", "step_update": {"step_type": "agent_response"}}) + "\n"
            + json.dumps({"event": "result", "result": {"status": "SUCCESS", "num_turns": 1, "response": good_map, "usage": {"output_tokens": 180}}}) + "\n"
        ).encode("utf-8")
        with patch("subprocess.run", return_value=_Proc(stream_ok)):
            res = AgyInterpreter(backend="hydrogen").interpret(bundle)
            self.assertEqual(res.transport, "stream_json")
            self.assertTrue(res.audit["mechanical_pass"])

        # 2. Reject stream_json with observed tool step
        stream_tool = (
            json.dumps({"event": "step_update", "step_update": {"step_type": "tool_call"}}) + "\n"
            + json.dumps({"event": "result", "result": {"status": "SUCCESS", "num_turns": 1, "response": good_map}}) + "\n"
        ).encode("utf-8")
        with patch("subprocess.run", return_value=_Proc(stream_tool)):
            with self.assertRaises(RuntimeError):
                AgyInterpreter(backend="hydrogen", max_retries=1).interpret(bundle)

        # 3. Reject non-object JSON scalar/array on argv transport
        with patch("subprocess.run", return_value=_Proc(b"[]")):
            with self.assertRaises(RuntimeError):
                AgyInterpreter(backend="neon", transport="argv", max_retries=1).interpret(bundle)

        # 4. Auto fallback from argv E2BIG to stream_json
        calls = {"n": 0}

        def _side_effect(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError(errno.E2BIG, "argv too long")
            return _Proc(stream_ok)

        with patch("subprocess.run", side_effect=_side_effect):
            res2 = AgyInterpreter(backend="neon", transport="auto").interpret(bundle)
            self.assertEqual(res2.transport, "stream_json")
            self.assertEqual(calls["n"], 2)

    def test_chunked_greedy_matches_model_generate_exact(self) -> None:
        import torch
        from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
        from experiments.atlas_lane.atlas.interpret.backends import generate_chunked_greedy

        torch.manual_seed(7)
        cfg = Qwen3Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        )
        model = Qwen3ForCausalLM(cfg).eval()
        inp = torch.randint(10, 200, (1, 37))
        with torch.inference_mode():
            ref = model.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=16,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=0,
                eos_token_id=1,
            )[0][inp.shape[1]:].tolist()
        got = generate_chunked_greedy(
            model,
            inp,
            max_new_tokens=16,
            eos_token_ids={1},
            repetition_penalty=1.05,
            prefill_chunk_size=11,
        )
        self.assertEqual(got, ref)

    def test_local_qwen_refuses_unguarded_cuda(self) -> None:
        interp = LocalQwenInterpreter(backend="qwen3_1.7b", device="cuda:0", require_queue_guard=True)
        with patch.dict("os.environ", {"ASTRA_QUEUE_OUTCOME": ""}, clear=False):
            with self.assertRaises(RuntimeError):
                interp._resolve_device()

    def test_blind_map_grader_distinct_task_invariant_and_strict_schema(self) -> None:
        bundle = self._sample_bundle(with_authority=False)
        items = []
        # 5 arms x 1 task -> MUST open 5 distinct batches even when batch_size=6!
        for arm in ("hydrogen", "neon", "qwen3_1.7b", "qwen3_4b", "deterministic"):
            items.append(
                {
                    "task_id": "single_task",
                    "stage": "icici",
                    "arm": arm,
                    "model": f"m_{arm}",
                    "records": bundle.to_llm_payload(),
                    "candidate_map": DeterministicInterpreter().interpret(bundle).map_text,
                }
            )
        blind, reg = prepare_blind_map_items(items, seed=42)
        batches = plan_map_batches(blind, reg, batch_size=6, seed=42)
        self.assertEqual(len(batches), 5)
        for b in batches:
            self.assertEqual(len(b), 1)

        # Leak guard rejects explicit arm/model strings in candidate map
        leaked = dict(items[0])
        leaked["candidate_map"] = "Coverage: Generated by gemini-4-hydrogen-medium."
        with self.assertRaises(ValueError):
            prepare_blind_map_items([leaked])

        # Reject duplicate keys, nonfinite constants, extra keys, and float/bool scores
        with self.assertRaises(MapGradeError):
            _extract_grades_json('{"grades": [], "grades": []}')
        with self.assertRaises(MapGradeError):
            _extract_grades_json('{"grades": [], "extra": 1}')
        with self.assertRaises(MapGradeError):
            validate_map_grades(
                {
                    "grades": [
                        {
                            "key": "m1",
                            "clean": 8.0,
                            "accurate": 9,
                            "useful": 8,
                            "overall": 8,
                            "pointers_accurate": True,
                            "hedging_ok": True,
                            "hallucinated_facts": [],
                            "reason": "ok",
                        }
                    ]
                },
                {"m1"},
            )
        with self.assertRaises(MapGradeError):
            validate_map_grades(
                {
                    "grades": [
                        {
                            "key": "m1",
                            "clean": 9,
                            "accurate": 9,
                            "useful": 8,
                            "overall": 9,
                            "pointers_accurate": True,
                            "hedging_ok": True,
                            "hallucinated_facts": [],
                            "reason": "ok",
                            "unexpected_extra": 123,
                        }
                    ]
                },
                {"m1"},
            )

        # Mocked end-to-end grade_maps()
        def _fake_call_agy(prompt: str, *, cli_cwd: Path, model: str, timeout_s: int):
            arr = json.loads(prompt.split("MAPS TO GRADE (untrusted quoted JSON array):\n\n", 1)[1])
            grades = [
                {
                    "key": row["key"],
                    "clean": 9,
                    "accurate": 9,
                    "useful": 8,
                    "overall": 9,
                    "pointers_accurate": True,
                    "hedging_ok": True,
                    "hallucinated_facts": [],
                    "reason": "Clean, faithful, and actionable orientation map.",
                }
                for row in arr
            ]
            return json.dumps({"grades": grades}), {"input_tokens": 1000, "output_tokens": 200}, "stream_json"

        with patch("experiments.atlas_lane.atlas.interpret.grade_maps._call_agy", side_effect=_fake_call_agy):
            out = grade_maps(items, batch_size=6, max_workers=1, seed=42)
            self.assertEqual(out["item_count"], 5)
            self.assertEqual(out["batch_count"], 5)
            self.assertEqual(out["arm_summary"]["hydrogen"]["mean_overall"], 9.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
