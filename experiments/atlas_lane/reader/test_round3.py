"""Round 3 CPU engineering tests. No GPU allocation, no queued job, no scored read."""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch
from transformers import ModernBertConfig, ModernBertModel

import r2_contract as c
import r3_data as data
import r3_model as m
import r3_run as run
import r3_train as t
import score_round2 as ev


def tiny_encoder():
    torch.manual_seed(c.SEED)
    config = ModernBertConfig(hidden_size=16, intermediate_size=32, num_attention_heads=4, num_hidden_layers=3,
                              vocab_size=64, max_position_embeddings=512, local_attention=4,
                              attn_implementation="sdpa", pad_token_id=0, cls_token_id=1, bos_token_id=1,
                              sep_token_id=2, eos_token_id=2)
    return ModernBertModel(config).eval().requires_grad_(False)


def tiny_atlas(regions=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    ct = torch.nn.functional.normalize(torch.randn(regions, 768, generator=g), dim=-1)
    wi = torch.nn.functional.normalize(torch.randn(regions, 768, generator=g), dim=-1)
    return ct, wi, torch.randn(regions, 16, generator=g)


def frame(encoder, n=3):
    emb = encoder.get_input_embeddings()
    return emb(torch.arange(1, n + 1)), emb(torch.tensor([2]))


class DataScreens(TestCase):
    def test_cross_owner_near_duplicate_behind_same_owner_exact(self):
        # The round-2 reproducer: a same-owner exact hit hid a different-owner 0.8 shingle match.
        base = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron"
        index = data.AllNearIndex()
        index.add(base, "train-0")
        index.add(base + " pi", "dev-0")
        self.assertTrue(index.other_owner(base, "train-0"))
        legacy = data.r2.NearIndex([base, base + " pi"])
        self.assertEqual(legacy.match(base)[0], "exact")   # first-match stops here

    def test_world_window_matches_smoke_region_count(self):
        for slots in data.WORLD_SLOTS:
            lo, hi = data.window(slots)
            self.assertEqual({math.ceil(n / 16) for n in (lo, hi)}, {slots})

    def test_unit_dedupe_within_one_paragraph(self):
        w = data.World("x", "train", 314)
        rows = w.unit_rows(dict(id="p", text="Gen. Lee won. Gen. Grant lost.", origin="o", title="t"))
        self.assertEqual(len({data.r2.canonical(r["text"]) for r in rows}), len(rows))


class ReaderMath(TestCase):
    def test_codes_are_ordered_and_bias_starts_at_zero(self):
        ct, wi, _ = tiny_atlas()
        self.assertFalse(torch.equal(m.codes(ct, wi), m.codes(wi, ct)))
        p = m.Projector(16)
        self.assertEqual(float(p.proj.bias.abs().sum()), 0.0)
        with self.assertRaises(ValueError):
            m.ridge_init(np.zeros((10, 1536)), np.zeros((10, 16)))

    def test_identity_loss_and_identification(self):
        targets = torch.randn(8, 16)
        good = m.identification(targets + 0.01 * torch.randn(8, 16), targets)
        self.assertEqual(good["top1"], 1.0)
        self.assertLess(float(m.identity_loss(targets, targets)), float(m.identity_loss(targets.roll(1, 0), targets)))
        with self.assertRaises(FloatingPointError):
            m.identity_loss(torch.full((4, 16), float("nan")), targets[:4])

    def test_deadline_never_extends_past_reservation(self):
        end, feasible = t.deadlines(1000.0, 200, 900.0)
        self.assertEqual((end, feasible), (1000.0, 1000.0))          # round-2 bug gave 1160
        self.assertEqual(t.deadlines(1000.0, 900, 200.0), (1000.0, 460.0))
        with self.assertRaises(PermissionError):
            t.deadlines(1000.0, 900, 50.0)                              # before the queue start
        with self.assertRaises(PermissionError):
            t.deadlines(1000.0, 1800, 900.0)                            # over the per-arm cap

    def test_selection_prefers_dev_top1_and_earliest_tie(self):
        rows = [dict(step=s, dev=dict(top1=v)) for s, v in ((0, .2), (32, .5), (64, .5), (96, .4))]
        self.assertEqual(t.select(rows)["step"], 32)
        self.assertEqual(t.select([dict(step=0, dev=dict(top1=.3)), dict(step=32, dev=dict(top1=.3))])["step"], 0)


class ProductionPath(TestCase):
    def test_full_atlas_canary_and_nan_guard(self):
        encoder = tiny_encoder()
        proj = m.Projector(16)
        ct, wi, _ = tiny_atlas(40)
        stats = m.canary(encoder, frame(encoder), proj, ct, wi)
        self.assertEqual(stats["regions"], 40)
        self.assertEqual(stats["independent_remote_max"], 0)
        self.assertFalse(m.finite(float("nan")))

    def test_update_moves_both_tensors_and_resume_is_exact(self):
        encoder = tiny_encoder()
        fr = frame(encoder)
        atlases = [tiny_atlas(6, s) for s in range(4)]

        def fresh():
            torch.manual_seed(1)
            p = m.Projector(16)
            return p, t.make_optimizer(p, dict(weight=1e-3, bias=1e-3))

        def steps(p, opt, items, first):
            for j, (ct, wi, target) in enumerate(items):
                _, grads, delta = t.update(p, opt, encoder, fr, m.codes(ct, wi), target, independent=False,
                                           first=first and j == 0)
                if delta is not None:
                    self.assertTrue(all(v > 0 for v in delta.values()))
        p1, o1 = fresh()
        steps(p1, o1, atlases, True)
        p2, o2 = fresh()
        steps(p2, o2, atlases[:2], True)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "step.pt"
            t.write_checkpoint(path, dict(model=p2.state_dict(), optimizer=o2.state_dict()))
            state = torch.load(path, weights_only=True)
        p3, o3 = fresh()
        p3.load_state_dict(state["model"])
        o3.load_state_dict(state["optimizer"])
        steps(p3, o3, atlases[2:], False)
        for a, b in zip(p1.parameters(), p3.parameters()):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))

    def test_independent_scope_isolated_after_training_path(self):
        encoder = tiny_encoder()
        proj = m.Projector(16)
        ct, wi, _ = tiny_atlas(5)
        fr = frame(encoder)
        with torch.no_grad():
            a = m.slot_states(encoder, fr, m.codes(ct, wi), proj, independent=True)
            changed = ct.clone(); changed[0].neg_()
            b = m.slot_states(encoder, fr, m.codes(changed, wi), proj, independent=True)
        self.assertTrue(torch.equal(a[1:], b[1:]))


class Gates(TestCase):
    def test_partner_rank_is_frozen_when_focal_logit_is_unchanged(self):
        assign = np.array([0, 0, 1, 1, 2, 3])
        dense = np.array([.9, .1, .8, .2, .3, .05])
        keys = np.array(list("abcdef"))
        witness = np.array([0, 2, 4, 5])
        entry = dict(needs=[dict(alternatives=[[1]]), dict(alternatives=[[2]])])
        base = np.array([1., 2., 3., 4.])

        def score(extra):      # foreign edits move non-focal regions only: focal logit fixed
            out = base.copy()
            out[1:] += float(extra.sum())
            return out
        probe = run.partner_probe(score, torch.arange(4.), witness, entry, assign, dense, keys)
        self.assertEqual(probe["partner_delta"], 0.0)
        self.assertEqual(probe["clean_rank"], probe["wrong_rank"])
        self.assertEqual(probe["clean_rank"], probe["unrelated_rank"])

    def test_k1_bar_and_k2_requires_beating_every_control(self):
        rows = [dict(corpus=p, scored_slot_cos=.9, wrong_slot_cos=.8, top1=True) for p in ev.smoke.PANELS for _ in range(32)]
        self.assertTrue(run.k1_verdict(rows)["passed"])
        for r in rows[:9]:
            r["scored_slot_cos"] = .7      # 23/32 Dolphin still passes, 77/96 global? 87/96 yes
        self.assertTrue(run.k1_verdict(rows)["passed"])
        rows[9]["scored_slot_cos"] = .7    # Dolphin 22/32 fails
        self.assertFalse(run.k1_verdict(rows)["passed"])

        def arm(complete, eq, zero=6):
            return {p: dict(summary={"100": dict(complete=complete[i], zero_overlap=zero if i == 0 else 0),
                                     "equal_tokens": dict(complete=eq[i])}, per_task=[])
                    for i, p in enumerate(ev.smoke.PANELS)}
        controls = {p: {k: dict(summary={"100": dict(complete=c_, zero_overlap=2 if i == 0 else 0),
                                         "equal_tokens": dict(complete=8)}, per_task=[])
                        for k in run.CONTROLS}
                    for i, (p, c_) in enumerate(zip(ev.smoke.PANELS, (19, 13, 6)))}
        # 31/72: three above zero-SGD WSP but seven below flat dense. Round 2 would have promoted it.
        self.assertFalse(run.k2_absolute(arm((13, 12, 6), (9, 9, 9)), controls)["passed"])
        self.assertTrue(run.k2_absolute(arm((20, 14, 8), (9, 9, 9)), controls)["passed"])
        self.assertFalse(run.k2_absolute(arm((22, 11, 8), (9, 9, 9)), controls)["passed"])   # MuSiQue -2


class Launch(TestCase):
    def test_manifest_passes_the_real_budget_verifier(self):
        from astra.tools import training_budget as tb
        with TemporaryDirectory() as tmp:
            repo = Path(tmp)
            for d in ("astra/dictator", "astra/reviews", "astra/tools/venv_triton/Scripts"):
                (repo / d).mkdir(parents=True)
            interpreter = repo / "astra/tools/venv_triton/Scripts/python.exe"
            interpreter.write_bytes(b"fixture")
            trainer = Path(run.HERE / "r3_train.py")
            argv = [str(interpreter), "-B", str(trainer), "--manifest", "M", "--freeze-sha", "S", "--arm", "joint"]
            files = dict(trainer=(trainer,), data=(Path(run.HERE / "r3_data.py"),), eval=(Path(run.HERE / "r3_run.py"),),
                         export=(trainer,))
            spec = run.build_spec("r3-joint", 1, 900, argv, 1234, files, "joint", "S", "aof (2026-12-01)", interpreter)
            plan = repo / "astra/dictator/plan.md"
            manifest = plan.with_suffix(".manifest.json")
            manifest.write_text(json.dumps(spec), encoding="utf-8")
            msha = tb._sha256(manifest)
            plan.write_text(f"TRAINING_APPROVED_MANIFEST_SHA256: {msha}\n", encoding="utf-8")
            review = repo / "astra/reviews/review.md"
            review.write_text(f"TRAINING_READY: YES\nTRAINING_REVIEWED_MANIFEST_SHA256: {msha}\n"
                              f"TRAINING_REVIEWED_PLAN_SHA256: {tb._sha256(plan)}\n", encoding="utf-8")
            approval = tb._run_manifest("astra/dictator/plan.md", "astra/reviews/review.md", tb._sha256(review),
                                        "r3-joint", 1, subprocess.list2cmdline(argv), 900, repo)
            self.assertEqual(approval["target_tokens"], 1234)
        with self.assertRaises(ValueError):
            run.build_spec("r", 1, 900, argv, 1, files, "joint", "S", "", interpreter)

    def test_trainer_refuses_unreserved_entry_and_retired_paths_refuse(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(PermissionError):
                t.approved("joint", "S")
        for script in ("train.py", "r2_cohort.py"):
            done = subprocess.run([__import__("sys").executable, "-B", str(run.HERE / script), "--help"],
                                  capture_output=True, text=True, cwd=run.HERE)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("superseded by round 3", done.stderr + done.stdout)


if __name__ == "__main__":
    main()
