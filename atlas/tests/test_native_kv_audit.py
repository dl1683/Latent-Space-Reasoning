import unittest
from atlas.benchmarks.native_kv_audit import audit_arm, compare_memory_answers

ANSWERS = [(' Lisbon', ' Nairobi'), (' Rust', ' Python')]


def rows(a, b, c, d):
    return {
        '0': [{'case': 0, 'gen': a, 'gen_correct': True}, {'case': 1, 'gen': b, 'gen_correct': True}],
        '1': [{'case': 0, 'gen': c, 'gen_correct': True}, {'case': 1, 'gen': d, 'gen_correct': True}],
    }


class MemoryComparisonTest(unittest.TestCase):
    def setUp(self):
        self.manifest = [
            {"case": case, "version": version, "target": target}
            for case, answers in zip(("city", "language"), ANSWERS)
            for version, target in zip(("before", "after"), answers)
        ]
        self.good = [dict(case=r["case"], version=r["version"], status="generated",
                          gen=r["target"].upper() + ".") for r in self.manifest]

    def test_paired_changes_ignore_order(self):
        off = self.good[:3] + [dict(self.good[3], gen="Python or Rust")]
        on = [dict(self.good[0], gen="Not Lisbon")] + self.good[1:]
        result = compare_memory_answers(self.manifest, memory_off=off, memory_on=on)
        self.assertEqual(result, compare_memory_answers(reversed(self.manifest),
                                                       memory_off=off[2:] + off[:2], memory_on=reversed(on)))
        self.assertEqual(result["answers"], dict(assigned=4, off_correct=3, on_correct=3,
                                                  repairs=1, regressions=1))
        self.assertEqual(result["pairs"], dict(assigned=2, off_correct=1, on_correct=1,
                                                repairs=1, regressions=1))
        self.assertEqual(result["pair_transitions"], [[0, 0, 0], [0, 0, 1], [0, 1, 0]])

    def test_do_not_credit_exact_cache_as_slot_only_success(self):
        bare = [dict(row, prefix_attached=False) for row in self.good]
        cached = [dict(row, prefix_attached=True) for row in self.good]
        for other in (cached, self.good):
            with self.assertRaisesRegex(ValueError, "prefix condition"):
                compare_memory_answers(self.manifest, memory_off=bare, memory_on=bare, swapped=other)
        report = compare_memory_answers(self.manifest, memory_off=bare, memory_on=bare, swapped=bare)
        self.assertIs(report["prefix_attached"], False)
        with self.assertRaisesRegex(ValueError, "cache length"):
            compare_memory_answers(self.manifest, memory_off=bare, memory_on=[dict(bare[0], memory_tokens=325)])

    def test_content_gain_vs_swap_damage_and_missing_outputs(self):
        wrong = [dict(row, gen="wrong") for row in self.good]
        result = compare_memory_answers(self.manifest, memory_off=[wrong[0], *self.good[1:]],
                                        memory_on=self.good, swapped=reversed(wrong[:3]))
        joint = result["off_matched_swapped"]
        self.assertEqual(joint["answers"]["010"], 1)
        self.assertEqual(joint["answers"]["110"], 3)
        self.assertEqual(joint["all_generated"]["answers"]["110"], 2)
        self.assertEqual(joint["pairs"]["010"], 1)
        self.assertEqual(joint["pairs"]["110"], 1)
        self.assertEqual(joint["all_generated"]["pairs"]["110"], 0)
        self.assertEqual(sum(joint["all_generated"]["pairs"].values()), 1)
        self.assertEqual(result["swapped_status"]["missing"], 1)
        empty = compare_memory_answers(self.manifest, memory_off=[], memory_on=self.good, swapped=[])
        self.assertEqual(empty["off_matched_swapped"]["answers"]["010"], 4)
        self.assertEqual(empty["off_matched_swapped"]["all_generated"]["answers"]["010"], 0)

    def test_one_correct_version_can_switch_sides(self):
        result = compare_memory_answers(self.manifest, memory_off=self.good[:1], memory_on=self.good[1:2])
        self.assertEqual(result["pair_transitions"], [[1, 0, 0], [0, 1, 0], [0, 0, 0]])
        self.assertEqual(result["answers"]["repairs"], 1)
        self.assertEqual(result["answers"]["regressions"], 1)
        self.assertEqual(result["pairs"]["repairs"], 0)

    def test_non_generation_never_earns_credit(self):
        on = [dict(r, status=s) for r, s in zip(self.good, ("fallback", "abstained", "aborted"))]
        result = compare_memory_answers(self.manifest, memory_off=self.good, memory_on=on)
        self.assertEqual(result["on_status"], dict(fallback=1, abstained=1, aborted=1, missing=1))
        self.assertEqual(result["answers"]["regressions"], 4)
        self.assertEqual(result["pairs"]["regressions"], 2)
        self.assertEqual(result["both_generated"]["answers"]["regressions"], 0)
        self.assertEqual(result["both_generated"]["pairs"]["assigned"], 0)

    def test_missing_control_does_not_count_as_a_generated_answer_repair(self):
        off = [dict(self.good[0], gen="wrong"), self.good[1], self.good[2]]
        result = compare_memory_answers(self.manifest, memory_off=off, memory_on=self.good)
        self.assertEqual(result["answers"]["repairs"], 2)
        self.assertEqual(result["pairs"]["repairs"], 2)
        matched = result["both_generated"]
        self.assertEqual(matched["answers"]["assigned"], 3)
        self.assertEqual(matched["answers"]["repairs"], 1)
        self.assertEqual(matched["pairs"]["assigned"], 1)
        self.assertEqual(matched["pairs"]["repairs"], 1)

    def test_native_stop_counts_and_legacy_rows(self):
        on = [dict(case=row["case"], version=row["version"], status="generated",
                   text=row["target"], stop_reason=reason)
              for row, reason in zip(self.manifest, ("token_limit", "stop_id", "stop_id", "newline"))]
        on[2]["status"] = "fallback"
        result = compare_memory_answers(self.manifest, memory_off=self.good, memory_on=on)
        self.assertEqual(result["off_stops"], {"unrecorded": 4})
        self.assertEqual(result["on_stops"], {"token_limit": 1, "stop_id": 1, "newline": 1})
        self.assertEqual(result["answers"]["on_correct"], 3)
        self.assertEqual(result["pairs"]["on_correct"], 1)
        for invalid in (dict(on[0], gen="other"), dict(on[0], stop_reason="other")):
            with self.assertRaises(ValueError):
                compare_memory_answers(self.manifest, memory_off=[], memory_on=[invalid])

    def test_ambiguous_targets_and_invalid_rows(self):
        for manifest in ([], self.manifest[:-1], self.manifest * 2,
                         [self.manifest[0], dict(self.manifest[1], target="Lisbon!")]):
            with self.assertRaises(ValueError):
                compare_memory_answers(manifest, memory_off=[], memory_on=[])
        for outputs in (self.good * 2, [dict(self.good[0], version="unknown")],
                        [dict(self.good[0], status="score_only")], [dict(self.good[0], gen=None)]):
            with self.assertRaises(ValueError):
                compare_memory_answers(self.manifest, memory_off=[], memory_on=outputs)


class NativeKvAuditTest(unittest.TestCase):
    def test_correct(self):
        r = audit_arm(rows(' LISBON. ', 'Python!', 'Nairobi', 'Rust'), ANSWERS)
        self.assertEqual((r['strict_correct'], r['strict_both_variants_correct'], r['changed_generation_pairs']), (4, 2, 2))

    def test_negation_and_both(self):
        r = audit_arm(rows('Not Lisbon.', 'Python or Rust', 'Nairobi', 'Rust'), ANSWERS)
        self.assertEqual(r['strict_correct'], 2)
        self.assertEqual(r['strict_both_variants_correct'], 0)
        self.assertEqual(r['substring_only_cases'], [(0, 0), (0, 1)])

    def test_invariant(self):
        r = audit_arm(rows('Lisbon', 'Python', 'Lisbon', 'Python'), ANSWERS)
        self.assertEqual((r['strict_correct'], r['strict_both_variants_correct'], r['changed_generation_pairs']), (2, 0, 0))

    def test_missing(self):
        r = rows('Lisbon', 'Python', 'Nairobi', 'Rust')
        r['1'].pop()
        self.assertRaises(ValueError, audit_arm, r, ANSWERS)

    def test_score_only(self):
        r = rows('Lisbon', 'Python', 'Nairobi', 'Rust')
        r['1'][0]['gen_correct'] = None
        self.assertRaises(ValueError, audit_arm, r, ANSWERS)

    def test_duplicate(self):
        r = rows('Lisbon', 'Python', 'Nairobi', 'Rust')
        r['1'][0]['case'] = 1
        self.assertRaises(ValueError, audit_arm, r, ANSWERS)
