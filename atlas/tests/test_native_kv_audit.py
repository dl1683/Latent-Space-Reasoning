import unittest
from atlas.benchmarks.native_kv_audit import audit_arm

ANSWERS = [(' Lisbon', ' Nairobi'), (' Rust', ' Python')]


def rows(a, b, c, d):
    return {
        '0': [{'case': 0, 'gen': a, 'gen_correct': True}, {'case': 1, 'gen': b, 'gen_correct': True}],
        '1': [{'case': 0, 'gen': c, 'gen_correct': True}, {'case': 1, 'gen': d, 'gen_correct': True}],
    }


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
