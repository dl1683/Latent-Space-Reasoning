"""CPU-only tests for the blind judge. Run: python -m unittest test_blind_judge -v (from this folder)."""
from pathlib import Path
import json
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blind_judge as bj  # noqa: E402
import calibration as cal  # noqa: E402

# The E2E-0 arm roster plus distinctive sentinels; none may reach a judged payload.
E2E0_ARMS = ("search", "atlas", "atlas_dense", "none", "packet_replay")
SENTINEL_ARMS = ("arm_ZQX_late", "arm_KPW_flat")


def world():
    store = bj.SourceStore({("doc", "v1"): b"Alpha rule: the limit is 60. Beta rule: the limit is 45."},
                           {("doc", "v1"): "Policy v1"})
    return store, bj.store_reopener(store)


def candidate(store, arm, task="t1", answer=None):
    return {"task_id": task, "arm": arm, "question": "What is the limit?",
            "answer": answer or "The limit is 60 [E07].",
            "citations": [store.citation("E07", "doc", "v1", "the limit is 60.")],
            "packet": [{"need": "limit", "status": "resolved"}]}


def leaky_answers():
    return [
        "Using atlas_dense I found the limit is 60 [E07].",
        "Per packet_replay the limit is 60 [E07].",
        'Trace: {"tool": "search", "query": "limit", "candidate_rows": [1, 2]}\nThe limit is 60 [E07].',
        "Tool: search(limit)\nThe atlas search returned that the limit is 60 [E07]. BM25 and RRF agree.",
        "arm=none. The limit is 60 [E07] per the opened evidence.",
        "As arm_ZQX_late, the late-bank tool_trace shows the limit is 60 [E07].",
    ]


class ArmBlindness(unittest.TestCase):
    def test_no_arm_name_in_any_judged_payload(self):
        """Fails if an arm name appears in any judged payload, including the exact prompt text."""
        store, reopen = world()
        arms = E2E0_ARMS + SENTINEL_ARMS
        cands = [candidate(store, arm, f"t{i}", answer)
                 for i, answer in enumerate(leaky_answers()) for arm in arms]
        blinded = bj.blind_batch(cands, seed=7, reopener=reopen, arm_names=arms)
        self.assertEqual(len(blinded.payloads), len(cands))
        for p in blinded.payloads:
            text = bj.build_prompt(p)
            for arm in ("atlas_dense", "packet_replay", "tool_trace", "candidate_rows", "bm25",
                        "arm_zqx_late", "arm_kpw_flat", "late-bank", "arm=none", '"tool"'):
                self.assertNotIn(arm, text.casefold(), (arm, p["answer"]))
            bj.assert_blind(p, arms)
            self.assertEqual(set(p), {"key", "question", "answer", "citations", "packet", "need_labels"})

    def test_assert_blind_catches_injected_arm(self):
        store, reopen = world()
        p = bj.blind_batch([candidate(store, "atlas_dense")], seed=1, reopener=reopen).payloads[0]
        for bad in ("atlas_dense", "packet replay", "arm: none", '"search"'):
            with self.assertRaises(bj.ArmLeak, msg=bad):
                bj.assert_blind(dict(p, answer=p["answer"] + " " + bad), E2E0_ARMS)
        with self.assertRaises(bj.ArmLeak):
            bj.assert_blind(dict(p, question="x arm_ZQX_late"), SENTINEL_ARMS)

    def test_common_words_survive_in_prose(self):
        store, reopen = world()
        c = candidate(store, "none", answer="None of the sources contradict this; the limit is 60 [E07].")
        p = bj.blind_batch([c], seed=1, reopener=reopen, arm_names=E2E0_ARMS).payloads[0]
        self.assertTrue(p["answer"].startswith("None of the sources"))

    def test_opaque_keys_and_seeded_shuffle(self):
        store, reopen = world()
        cands = [candidate(store, arm, f"task{t}") for t in range(8) for arm in E2E0_ARMS]
        a = bj.blind_batch(cands, seed=11, reopener=reopen)
        b = bj.blind_batch(cands, seed=11, reopener=reopen)
        c = bj.blind_batch(cands, seed=12, reopener=reopen)
        self.assertEqual([p["key"] for p in a.payloads], [p["key"] for p in b.payloads])
        self.assertNotEqual({p["key"] for p in a.payloads}, {p["key"] for p in c.payloads})
        order = [a.key_map[p["key"]]["arm"] for p in a.payloads]
        self.assertNotEqual(order, sorted(order))
        self.assertNotEqual(order, [x["arm"] for x in cands])
        for key in a.key_map:
            self.assertRegex(key, r"^c[0-9a-f]{12}$")
            self.assertNotIn("task", key)

    def test_handles_renumbered(self):
        store, reopen = world()
        p = bj.blind_batch([candidate(store, "search")], seed=3, reopener=reopen).payloads[0]
        self.assertIn("[S1]", p["answer"])
        self.assertNotIn("E07", bj.encode(p))
        self.assertEqual(p["citations"][0]["ref"], "S1")


class Reopening(unittest.TestCase):
    def test_tampered_bytes_fail_closed(self):
        store, reopen = world()
        c = candidate(store, "search")
        store._docs[("doc", "v1")] = store._docs[("doc", "v1")].replace(b"60", b"61")
        with self.assertRaises(bj.CitationError):
            bj.blind_batch([c], seed=1, reopener=reopen)

    def test_span_and_text_mismatch(self):
        store, reopen = world()
        c = candidate(store, "search")
        c["citations"][0]["pointer"] = dict(c["citations"][0]["pointer"], end_byte=c["citations"][0]["pointer"]["end_byte"] - 1)
        with self.assertRaises(bj.CitationError):
            bj.blind_batch([c], seed=1, reopener=reopen)
        c = candidate(store, "search")
        c["citations"][0]["text"] = "the limit is 61."
        with self.assertRaises(bj.CitationError):
            bj.blind_batch([c], seed=1, reopener=reopen)

    def test_undelivered_and_malformed_handles(self):
        store, reopen = world()
        with self.assertRaises(bj.CitationError):
            bj.blind_batch([candidate(store, "x", answer="Limit 60 [E09].")], seed=1, reopener=reopen)
        with self.assertRaises(bj.CitationError):
            bj.blind_batch([candidate(store, "x", answer="Limit 60 [E07, E08].")], seed=1, reopener=reopen)

    def test_record_mode_drops_failed_item(self):
        store, reopen = world()
        good, bad = candidate(store, "a", "t1"), candidate(store, "b", "t2", answer="Limit [E09].")
        blinded = bj.blind_batch([good, bad], seed=1, reopener=reopen, on_citation_failure="record")
        self.assertEqual(len(blinded.payloads), 1)
        self.assertEqual(blinded.citation_failures[0]["arm"], "b")


class Scoring(unittest.TestCase):
    def test_kappa_and_correlations(self):
        self.assertAlmostEqual(bj.cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]), 1.0)
        self.assertAlmostEqual(bj.cohen_kappa([1, 0, 1, 0], [1, 1, 0, 0]), 0.0)
        self.assertAlmostEqual(bj.spearman([1, 2, 3], [10, 20, 30]), 1.0)

    def test_derive_matches_e2e0_formula(self):
        raw = {"key": "k", "claims": [{"claim": "a", "status": "entailed"}, {"claim": "b", "status": "unsupported"}],
               "needs": [{"need": "n", "status": "answered"}], "false_closure": False, "usefulness": 7, "reason": ""}
        d = bj.derive(raw)
        self.assertEqual(d["grounded"], 8.0)
        self.assertFalse(d["complete"])

    def test_validate_rejects_wrong_needs(self):
        item = {"key": "k", "need_labels": ["n"]}
        raw = {"key": "k", "claims": [], "needs": [{"need": "other", "status": "answered"}],
               "false_closure": False, "usefulness": 5, "reason": ""}
        with self.assertRaises(bj.JudgeError):
            bj.validate_grade(raw, item)

    def test_opencode_event_parse_and_extract(self):
        events = "\n".join(json.dumps(e) for e in [
            {"type": "step_start", "part": {}},
            {"type": "text", "part": {"text": 'Here: {"key":"k","claims":[],"needs":[],"false_closure":false,'
                                              '"usefulness":3,"reason":"r"}'}},
            {"type": "step_finish", "part": {"tokens": {"input": 10, "output": 5}, "cost": 0}}])
        text, tokens, cost = bj.parse_opencode_events(events)
        self.assertEqual(bj.extract_json(text, bj.GRADE_SCHEMA["required"])["usefulness"], 3)
        self.assertEqual(tokens, {"input": 10, "output": 5})

    def test_grade_batch_end_to_end_with_scripted_judges(self):
        store, candidates, labels, _ = cal.build()

        def oracle(item, flip=False):
            # Scripted judges may not see labels; they key off answer text only, as a plumbing test.
            ok = "[S1]" in item["answer"] and not flip
            return {"key": item["key"], "claims": [], "false_closure": False, "usefulness": 5, "reason": "",
                    "needs": [{"need": n, "status": "answered" if ok else "missed"} for n in item["need_labels"]]}

        judges = [cal.ScriptedJudge("opencode", oracle), cal.ScriptedJudge("haiku", oracle)]
        with tempfile.TemporaryDirectory() as d:
            report = bj.grade_batch(candidates, judges=judges, seed=5, out_dir=Path(d) / "r",
                                    reopener=bj.store_reopener(store), arm_names=(),
                                    extra_markers=cal.LEAK_MARKERS, secondary_fraction=0.25)
            payloads = (Path(d) / "r" / "payloads.jsonl").read_text(encoding="utf-8")
            self.assertTrue((Path(d) / "r" / "key_map.json").exists())
        for marker in cal.LEAK_MARKERS + tuple(cal.STRATA):
            if "_" in marker or marker.endswith("-"):
                self.assertNotIn(marker, payloads)
        self.assertEqual(report["items"], 72)
        self.assertEqual(len(report["secondary_sample"]), 18)
        self.assertEqual(report["agreement"]["opencode~haiku"]["pairs"], 18)
        self.assertAlmostEqual(report["agreement"]["opencode~haiku"]["kappa_complete"], 1.0)


class CalibrationSet(unittest.TestCase):
    def test_integrity(self):
        store, candidates, labels, _ = cal.build()
        self.assertEqual(len(candidates), 8 * 9)
        self.assertEqual(sum(s in cal.GOOD for s in labels.values()), 24)
        blinded = bj.blind_batch(candidates, seed=1, reopener=bj.store_reopener(store),
                                 extra_markers=cal.LEAK_MARKERS)
        self.assertEqual(len(blinded.payloads), 72)
        for p in blinded.payloads:
            stratum = labels[blinded.key_map[p["key"]]["task_id"]]
            if stratum in cal.UNRESOLVED_WORLD:
                self.assertEqual(p["packet"][-1]["status"], "unresolved")
            if stratum in ("uncited", "avoidable_abstention"):
                self.assertEqual(p["citations"], [])


if __name__ == "__main__":
    unittest.main()
