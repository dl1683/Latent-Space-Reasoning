"""CPU engineering tests. No optimizer step, GPU allocation or scored experiment."""
from __future__ import annotations

import io
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch
from transformers import ModernBertConfig, ModernBertModel

import r2_contract as c
from r2_model import Affines, supervision, weighted_loss
import r2_cohort as cohort
import round2_data as data
import score_round2 as ev
import smoke
import train
from wsp_round2_retry import core as w


class ReaderContractTest(TestCase):
    def test_zero_bm25_votes_and_permutation(self):
        dense = np.array([0.2, 0.1, 0.3, 0.1])
        keys = np.array(["c", "b", "a", "d"])
        lexical = np.zeros(4)
        rows = ev.flat_orders(dense, lexical, keys)
        np.testing.assert_array_equal(rows["bm25"], [2, 1, 0, 3])
        for arm in ("dense_bm25_rrf", "dense_bm25_union"):
            np.testing.assert_array_equal(rows[arm], rows["flat_dense"])
        lexical[1] = 5.
        rows = ev.flat_orders(dense, lexical, keys)
        np.testing.assert_array_equal(rows["dense_bm25_union"], [2, 1, 0, 3])
        p = np.array([1,3,0,2])
        for arm, order in ev.flat_orders(dense[p], lexical[p], keys[p]).items():
            np.testing.assert_array_equal(rows[arm], p[order])

    def test_unit_lift_can_open_two_regions_without_expanding_the_first(self):
        dense = np.array([.8, .7, .9, .1])
        assign = np.array([0,0,1,1])
        keys = np.array(["a","b","c","d"])
        scores = np.array([1., .95])
        np.testing.assert_array_equal(ev.unit_order(scores, assign, dense, keys, 0), [2,0,1,3])
        self.assertEqual(set(ev.unit_order(scores, assign, dense, keys)[:2]), {0,2})

    def test_sufficient_set_and_unresolved_penalty(self):
        panel = dict(units=[{} for _ in range(4)], sources={})
        with patch.object(smoke, "source_tool"):
            evaluator = ev.EvidenceEvaluator(panel, None)
        evaluator.cost = lambda _: (800, 20, 550)
        entry = dict(id="example", needs=[dict(label="two spans", authority=False,
            zero_overlap=False, alternatives=[[0,1],[3]]),
            dict(label="unresolved", authority=True, zero_overlap=False, alternatives=[])])
        row = evaluator.rank_cases(np.array([0,2,1,3]), entry)
        self.assertEqual(row["needs"][0]["rank"], 3)
        self.assertEqual(row["budgets"]["equal_tokens"]["opened_units"], 3)
        self.assertEqual(ev.outcome(row, "equal_tokens"), {"two spans"})
        self.assertFalse(ev.complete(row, "100"))

    def test_family_and_unknown_label_guards(self):
        index = data.NearIndex(["Mina left. The capital was reopened by the new council on Friday morning."])
        self.assertEqual(index.match("Mina left! The capital was reopened by the new council on Friday morning")[0], "exact")
        self.assertEqual(index.match("Mina left. The capital was reopened by the new council on Friday morning yesterday.")[0], "shingle")
        self.assertIsNone(index.match("The adjacent city voted later."))
        self.assertEqual(data.article_family("  FLOOD Act (Revision 6) "), "flood act")
        self.assertEqual(data.task_family("2hop__23_42"), {"23","42"})
        task = dict(needs=[dict(unit_id="p")], explicit_distractors=["n"])
        pos, neg = supervision(task, {"p":0,"n":1,"unknown":2}, np.array([0,1,2]), [0,1,2])
        logits = torch.tensor([.2,.7,100.], requires_grad=True)
        weighted_loss(logits,pos,neg).backward()
        self.assertEqual(logits.grad[2], 0.)
        self.assertIsNone(supervision(task, {"p":0,"n":1}, np.array([0,0]), [0]))

    def test_real_backend_canary_and_residual_gradient_without_update(self):
        torch.manual_seed(c.SEED)
        config = ModernBertConfig(hidden_size=16, intermediate_size=32, num_attention_heads=4,
                                  num_hidden_layers=14, vocab_size=64, max_position_embeddings=512,
                                  local_attention=4, attn_implementation="sdpa", pad_token_id=0, cls_token_id=1,
                                  bos_token_id=1, sep_token_id=2, eos_token_id=2)
        encoder = ModernBertModel(config).eval().requires_grad_(False)
        unchanged = train.backbone_sha(encoder)
        prefix, suffix = (torch.randn(n,16) for n in (5,1))
        fr = prefix, suffix
        model = Affines(16, "cpu")
        ct, wi = (torch.nn.functional.normalize(torch.randn(12,768)) for _ in range(2))
        def direct(a, b, independent):
            return model.score(encoder, fr, c.bind(a,b), independent=independent, recompute=True)
        for witness in (None, wi):
            stats = c.canary(encoder, *fr, direct, ct, witness, tolerance=2e-6)
            self.assertGreater(stats["remote_max"], 2e-6)
            self.assertEqual(stats["layers_observed"], 14)
        for independent in (False, True):
            model.zero_grad(set_to_none=True)
            scored = direct(ct,wi,independent)
            weighted_loss(scored, np.array([0,2]), np.array([1,3])).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in model.parameters()))
            self.assertTrue(all(p.grad is None for p in encoder.parameters()))
            with torch.no_grad():
                parity = model.score(encoder,fr,c.bind(ct,wi),independent=independent)
                self.assertTrue(torch.equal(scored, parity))
            storage = io.BytesIO()
            torch.save(model.state_dict(),storage)
            storage.seek(0)
            reloaded = Affines(16,"cpu")
            reloaded.load_state_dict(torch.load(storage,weights_only=True))
            self.assertTrue(torch.equal(reloaded.score(encoder,fr,c.bind(ct,wi),independent=independent), scored))
        self.assertEqual(train.backbone_sha(encoder), unchanged)

    def test_fidelity_rope_and_bf16_collision_key(self):
        prefix, text, background, suffix = (torch.zeros(n, 16) for n in (3, 4, 2, 1))
        mixed, rope, end = w.expanded_text_frame(prefix, text, background, suffix)
        self.assertEqual(mixed.shape, (1, 10, 16))
        self.assertEqual(end, 7)
        self.assertEqual(rope.tolist(), [[0,1,2,3,4,5,6,7,7,8]])
        options = torch.tensor([[1.,1.],[1.,1.0005]])
        self.assertTrue(torch.equal(options[0].bfloat16(), options[1].bfloat16()))
        self.assertTrue(torch.equal(options[c.reader.canonical_order(options)],
                                    options.flip(0)[c.reader.canonical_order(options.flip(0))]))

    def test_fixed_focal_intervention_returns_unit_ranks(self):
        class MockScore:
            def score(self, encoder, frame, numeric, independent):
                first = numeric[:,0]
                return first if independent else first + numeric[:,1].sum()*numeric[:,2]
        torch.manual_seed(123)
        ct, wi = (torch.nn.functional.normalize(torch.randn(4,768)) for _ in range(2))
        models = {arm: MockScore() for arm in ("joint","independent")}
        entry = dict(id="paired", needs=[dict(alternatives=[[0]]), dict(alternatives=[[1]])])
        indices = np.arange(4)
        outcome = w.partner_probe(None, None, models, ct, wi, indices, entry, indices,
                                  np.array([.9,.8,.7,.6]), np.array(["a","b","c","d"]))
        self.assertEqual(outcome["focal_key"], "a")
        self.assertEqual(outcome["partner_key"], "b")
        self.assertEqual(outcome["independent"]["partner_delta"], 0.)
        for k in ("clean_rank","wrong_rank","unrelated_rank"):
            self.assertIn(outcome["joint"][k], range(1,5))

    def test_coefficient_export_and_strict_import(self):
        a = Affines(16,"cpu")
        b = Affines(16,"cpu")
        arrays = a.export("joint")
        b.use(arrays, "joint")
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(x,y))
        arrays["joint_mid.bias"] = arrays["joint_mid.bias"].astype(np.float64)
        with self.assertRaisesRegex(ValueError, "FP32"):
            b.use(arrays, "joint")

    def test_common_checkpoint_selection_and_queue_refusal(self):
        roster = {arm: dict(arm=arm, passed=True, checkpoints=[
            dict(step=step, dev_loss=value) for step,value in zip(train.STEPS, [3.,1.,1.,2.])])
                  for arm in train.ARMS}
        selected, report = cohort.choose_checkpoints(roster)
        self.assertEqual(selected, 64)
        self.assertEqual(set(report), set(train.ARMS))
        with self.assertRaises(ValueError):
            cohort.choose_checkpoints({k:v for k,v in roster.items() if k != "random_independent"})
        with patch.dict("os.environ", {}, clear=True), self.assertRaises(PermissionError):
            train.approved("wsp_joint", "unapproved")

    def test_recursive_freeze_rejects_runtime_or_child_drift(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent, child, payload = (root / name for name in ("p.json","c.json","content.txt"))
            payload.write_bytes(b"lf\n")
            c.freeze(parent, (payload,), stage="parent")
            c.freeze(child, (), parents=(parent,), stage="child")
            pin = smoke.digest(child)
            self.assertEqual(c.verify(child,pin)["stage"], "child")
            payload.write_bytes(b"crlf\r\n")
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                c.verify(child,pin)


if __name__ == "__main__":
    import sys
    smoke.cpu_guard(lambda: main(module="__main__", argv=sys.argv, exit=True), allow_gpu_overlap=True)

