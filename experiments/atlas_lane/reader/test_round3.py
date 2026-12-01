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

    def test_k1_bar(self):
        rows = [dict(corpus=p, task=f"{p}{j}", unit=j, scored_slot_cos=.9, wrong_slot_cos=.8, top1=True, top1_margin=.1)
                for p in ev.smoke.PANELS for j in range(32)]
        self.assertTrue(run.k1_verdict(rows)["passed"])
        for r in rows[:9]:
            r["scored_slot_cos"] = .7      # Dolphin 23/32 still passes; 87/96 overall
        self.assertTrue(run.k1_verdict(rows)["passed"])
        rows[9]["scored_slot_cos"] = .7    # Dolphin 22/32 fails
        self.assertFalse(run.k1_verdict(rows)["passed"])

    def test_k1_top1_counts_only_strict_margins(self):
        rows = [dict(corpus=p, task=f"{p}{j}", unit=j, scored_slot_cos=.9, wrong_slot_cos=.8, top1=True, top1_margin=0.0)
                for p in ev.smoke.PANELS for j in range(32)]
        self.assertEqual(run.k1_verdict(rows)["top1"], 0)       # a stored tie is never a hit


def need(label, rank, authority=False, zero=False):
    return dict(label=label, rank=rank, authority=authority, zero_overlap=zero)


def task_row(tid, u100, eq):
    """One SMOKE row: complete at U=100 iff u100, inside the 2,048-token prefix iff eq."""
    rank = 5 if eq else (50 if u100 else 400)
    return dict(id=tid, needs=[need("a", 1), need("b", rank)],
                budgets={"100": dict(opened_units=100, delivered_tokens=9000),
                         "equal_tokens": dict(opened_units=10, delivered_tokens=2040)})


def rows_with(total, eq_total, panel_index, prefix="t"):
    """24 rows for one panel; the first `total` complete at U=100, the first `eq_total` at equal tokens."""
    return [task_row(f"{prefix}{panel_index}-{j}", j < total, j < eq_total) for j in range(24)]


def pooled_arm(totals, eqs, prefix="t"):
    return {p: rows_with(totals[i], eqs[i], i, prefix) for i, p in enumerate(ev.smoke.PANELS)}


def control_pack(late=(19, 13, 10), late_eq=(9, 7, 4), rest=(19, 13, 6), rest_eq=(10, 9, 6)):
    out = {}
    for i, p in enumerate(ev.smoke.PANELS):
        out[p] = {k: rows_with(rest[i], rest_eq[i], i) for k in run.CONTROLS}
        out[p]["p10_nomic_late"] = rows_with(late[i], late_eq[i], i)
    return out


class CompleteFlatControls(TestCase):
    """opus B1 / codex R3-1: the bar is max(ALL flat controls) + 3 at both budgets."""

    def test_late_chunked_bank_is_a_control(self):
        self.assertIn("p10_nomic_late", run.CONTROLS)
        self.assertEqual(len(run.CONTROLS), 8 + 14)

    def test_bar_is_45_at_u100_and_28_at_2048_tokens(self):
        controls = control_pack()               # late = 42/72 at U=100, best equal-token control = 25/72
        k = run.k2_absolute(pooled_arm((19, 13, 10), (11, 9, 8)), control_pack())
        self.assertEqual((k["bar_u100"], k["bar_equal_tokens"], k["best_control_name"]), (45, 28, "p10_nomic_late"))
        self.assertFalse(k["gates"]["complete"])                                     # 42 fails
        k = run.k2_absolute(pooled_arm((20, 14, 11), (10, 9, 8)), control_pack())   # 45 but 27 at 2,048
        self.assertTrue(k["gates"]["complete"])
        self.assertFalse(k["gates"]["equal_tokens"])
        self.assertFalse(k["passed"])
        k = run.k2_absolute(pooled_arm((20, 14, 11), (11, 9, 8)), controls)          # 45 and 28
        self.assertTrue(k["passed"], k["gates"])

    def test_old_31_still_fails_and_family_floor_holds(self):
        self.assertFalse(run.k2_absolute(pooled_arm((13, 12, 6), (9, 9, 9)), control_pack())["passed"])
        k = run.k2_absolute(pooled_arm((23, 11, 11), (11, 9, 8)), control_pack())   # 45 but MuSiQue -2
        self.assertFalse(k["gates"]["family"])

    def test_rows_join_by_task_id_not_position(self):
        arm = pooled_arm((20, 14, 11), (11, 9, 8))
        shuffled = {p: list(reversed(rows)) for p, rows in arm.items()}
        self.assertEqual(run.k2_absolute(arm, control_pack())["gates"], run.k2_absolute(shuffled, control_pack())["gates"])
        arm[ev.smoke.PANELS[0]][0] = dict(arm[ev.smoke.PANELS[0]][0], id="foreign")
        with self.assertRaises(ValueError):
            run.k2_absolute(arm, control_pack())

    def test_p10_join_is_verified_against_s1(self):
        controls = run.load_controls()           # real pinned receipts, CPU only
        late = sum(run.tally(controls[n]["p10_nomic_late"], "100")["complete"] for n in ev.smoke.PANELS)
        best_eq = max(sum(run.tally(controls[n][k], "equal_tokens")["complete"] for n in ev.smoke.PANELS)
                      for k in run.CONTROLS)
        self.assertEqual((late, best_eq), (42, 25))


class IdentityGate(TestCase):
    def test_constant_projector_is_not_a_top1_hit(self):
        slots = torch.ones(40, 16)
        hit, margin = m.top1_hit(slots, 3, [3, *range(4, 35)], torch.ones(32, 16))
        self.assertFalse(hit)
        self.assertEqual(margin, 0.0)
        with self.assertRaises(ValueError):
            m.top1_hit(slots, 3, [4, 3, *range(5, 35)], torch.ones(32, 16))     # focal must lead

    def test_frozen_k1_roster_is_exact(self):
        keys = run.k1_rows()
        self.assertEqual((len(keys), len(set(keys))), (96, 96))

    def test_sgd_repair_needs_a_paired_gain_over_step0(self):
        base = [dict(corpus=p, task=f"{p}{j}", unit=j, scored_slot_cos=.9, wrong_slot_cos=.8, top1=True, top1_margin=.1)
                for p in ev.smoke.PANELS for j in range(32)]
        self.assertEqual(run.k1_attribution(base, base, 64)["label"], "zero_sgd_bridge")   # step 0 already passes
        start = [dict(r, scored_slot_cos=.7, top1_margin=-.1) for r in base]
        self.assertEqual(run.k1_attribution(base, start, 64)["label"], "sgd_repair")
        self.assertEqual(run.k1_attribution(base, start, 0)["label"], "zero_sgd_bridge")
        start = [dict(r, scored_slot_cos=.82) for r in base]       # start fails K1 on the margin only
        self.assertEqual(run.k1_attribution(base, start, 64)["label"], "pass_without_material_sgd_gain")

    def test_partner_probe_survives_constant_logits(self):
        assign = np.array([0, 0, 1, 1, 2, 3])
        dense = np.array([.9, .1, .8, .2, .3, .05])
        keys = np.array(list("abcdef"))
        entry = dict(needs=[dict(alternatives=[[1]]), dict(alternatives=[[2]])])
        probe = run.partner_probe(lambda extra: np.zeros(4), torch.arange(4.), np.array([0, 2, 4, 5]),
                                  entry, assign, dense, keys)
        self.assertTrue(probe["degenerate"])


class StudyLedger(TestCase):
    """codex R3-7 / agy B4.3: one coordinator ledger charges every r3 GPU job, legacy rows included."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        root = Path(self.tmp.name)
        self.ledger, self.done = root / "ledger.json", root / "queue.done"
        rows = [dict(cmd='python "x\\\\reader\\\\r3_run.py" encode --data-sha e0', rc=0, s=562.8, active_gpu_s=295.0),
                dict(cmd='python "x\\\\reader\\\\r3_qualify.py" --study-sha a', rc=0, s=45.6, active_gpu_s=45.6),
                dict(cmd="python other.py", rc=0, s=999.0, active_gpu_s=999.0)]
        self.done.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        self.lock = patch.object(run, "LOCK", root / "lock")
        self.lock.start()

    def tearDown(self):
        self.lock.stop()
        self.tmp.cleanup()

    def reserve(self, job, kind, seconds):
        return run.reserve_job(job, kind, seconds, self.ledger, self.done)

    def test_legacy_rows_including_qualify_are_charged(self):
        state = run.ledger_state(self.ledger, self.done)
        self.assertAlmostEqual(state["spent"], 340.6)      # v2 spent_active() missed the 45.6 s qualification

    def test_reservations_are_charged_until_settled_and_cap_is_enforced(self):
        self.reserve("enc-1", "encode", 360)
        self.reserve("a-1", "train", 600)
        self.assertAlmostEqual(run.ledger_state(self.ledger, self.done)["spent"], 1300.6)
        with self.assertRaises(ValueError):
            self.reserve("a-1", "train", 10)                  # a retry needs a new job id
        with self.assertRaises(run.Infeasible):
            self.reserve("big", "evaluate", 2400)
        with self.done.open("a", encoding="utf-8") as f:     # the encode settles at its ACTIVE seconds
            f.write(json.dumps(dict(cmd='py reader/r3_run.py encode --study-job enc-1', rc=0, s=300.0,
                                    active_gpu_s=150.0)) + "\n")
        state = run.ledger_state(self.ledger, self.done)
        self.assertAlmostEqual(state["spent"], 340.6 + 150.0 + 600)
        self.assertEqual(run.settled_job("enc-1", "encode", self.ledger, self.done)["charge"], 150.0)
        with self.assertRaises(PermissionError):
            run.reservation("enc-1", "encode", self.ledger, self.done)     # settled: cannot run again
        self.assertEqual(run.reservation("a-1", "train", self.ledger, self.done)["seconds"], 600)
        with self.assertRaises(PermissionError):
            run.reservation("a-1", "evaluate", self.ledger, self.done)     # wrong kind

    def test_unknown_active_time_is_charged_as_wall(self):
        with self.done.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(cmd="py reader/r3_train.py --study-job x", rc=1, s=80.0, active_gpu_s=None)) + "\n")
        self.assertAlmostEqual(run.ledger_state(self.ledger, self.done)["spent"], 420.6)


class Custody(TestCase):
    """codex R3-5 / agy B2, B4.2: only settled, exposure-matched, hash-verified attempts are admitted."""

    def make_attempt(self, root, *, tokens=100, arm="joint", steps=(0, 32, 64, 96, 128)):
        rows = []
        for s in steps:
            path = root / f"step-{s:03d}.pt"
            dev = dict(top1=s / 1000)
            t.write_checkpoint(path, dict(arm=arm, study="S", encoder="PIN", schedule="SCH", step=s, model={}, dev=dev))
            rows.append(dict(step=s, path=str(path), sha256=c.smoke.digest(path), dev=dev))
        manifest = root / "m.json"
        manifest.write_text(json.dumps(dict(arm="joint", study_sha256="S", study_job="r-1", target_tokens=100)))
        report = dict(arm="joint", study_sha256="S", backbone_sha256="PIN", run_id="r", attempt=1, study_job="r-1",
                      manifest_sha256=c.smoke.digest(manifest), passed=True, training_tokens=tokens,
                      optimizer_steps=128, k3_passed=True, checkpoints=rows, selected=t.select(rows))
        result = root / "result.json"
        result.write_text(json.dumps(report))
        ledger = dict(reservations={"r#1": dict(status="settled", manifest_sha256=report["manifest_sha256"],
                                                manifest=str(manifest), rc=0, exposure_met=True, hard_stopped=False,
                                                tokens=100)})
        return result, ledger

    def check(self, result, ledger):
        from astra.tools import training_budget as tb
        with patch.object(tb, "_load", return_value=ledger), patch.object(run, "settled_job", return_value={}):
            return run.verified_training(result, c.smoke.digest(result), "joint", "S", dict(schedule_sha256="SCH"), "PIN")

    def test_good_attempt_is_admitted(self):
        with TemporaryDirectory() as tmp:
            report, states = self.check(*self.make_attempt(Path(tmp)))
            self.assertEqual(sorted(states), [0, 32, 64, 96, 128])

    def test_failed_exposure_is_rejected(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                self.check(*self.make_attempt(Path(tmp), tokens=99))

    def test_wrong_checkpoint_metadata_is_rejected(self):
        with TemporaryDirectory() as tmp:
            result, ledger = self.make_attempt(Path(tmp))
            report = json.loads(result.read_text())
            bad = Path(tmp) / "other.pt"
            t.write_checkpoint(bad, dict(arm="independent", study="S", encoder="PIN", schedule="SCH", step=64, model={},
                                         dev=report["checkpoints"][2]["dev"]))
            report["checkpoints"][2].update(path=str(bad), sha256=c.smoke.digest(bad))
            result.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                self.check(result, ledger)

    def test_edited_checkpoint_bytes_are_rejected(self):
        with TemporaryDirectory() as tmp:
            result, ledger = self.make_attempt(Path(tmp))
            path = Path(json.loads(result.read_text())["checkpoints"][1]["path"])
            path.write_bytes(path.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                self.check(result, ledger)

    def test_resume_keeps_the_resumed_step_and_checks_hash_before_load(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            zero = root / "step-000.pt"
            t.write_checkpoint(zero, dict(dev=dict(top1=.1)))
            r0 = dict(step=0, path=str(zero), sha256=c.smoke.digest(zero), dev=dict(top1=.1))
            ck = root / "step-032.pt"
            t.write_checkpoint(ck, dict(arm="joint", study="S", encoder="PIN", schedule="SCH", step=32, model={},
                                        optimizer={}, dev=dict(top1=.85), checkpoints=[r0]))
            args = type("A", (), dict(resume=ck, resume_sha=c.smoke.digest(ck), arm="joint", freeze_sha="S"))
            first, history, _ = t.resume_state(args, "PIN", "SCH")
            self.assertEqual((first, [r["step"] for r in history]), (32, [0, 32]))
            later = history + [dict(step=s, dev=dict(top1=.7)) for s in (64, 96, 128)]
            self.assertEqual(t.select(later)["step"], 32)        # v2 dropped step 32 and selected 64
            args.resume_sha = "0" * 64
            with patch.object(torch, "load", side_effect=AssertionError("loaded before hash check")):
                with self.assertRaises(ValueError):
                    t.resume_state(args, "PIN", "SCH")

    def test_changed_eval_rows_and_fp32_path_are_rejected(self):
        import copy
        rows = rows_with(10, 5, 0)
        for r in rows:
            r["budgets"].update({k: r["budgets"]["100"] for k in ("20", "50", "250", "500")})
        good = dict(arm="joint", study_sha256="S", passed=True, study_job="e", smoke_read=True,
                    precision=dict(scored_path="bf16", qualified=True),
                    by_corpus={"dolphin_alex": dict(per_task=rows, summary=ev.summarize(rows))})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.json"

            def check(rec):
                path.write_text(json.dumps(rec))
                return run.verified_eval(path, c.smoke.digest(path), "joint", "S")
            with patch.object(run, "settled_job", return_value={}):
                check(good)
                edited = copy.deepcopy(good)
                edited["by_corpus"]["dolphin_alex"]["per_task"][0]["needs"][1]["rank"] = 9999   # label/rank edit
                with self.assertRaises(ValueError):
                    check(edited)
                fp32 = copy.deepcopy(good)
                fp32["precision"]["scored_path"] = "fp32"
                with self.assertRaises(ValueError):
                    check(fp32)


class Decision(TestCase):
    """The reproduced contradiction (K1 fail + failed independent receipt -> k2_passed=True) is impossible."""

    def run_decide(self, k1_pass, independent):
        rows = [dict(corpus=p, task=f"{p}{j}", unit=j, scored_slot_cos=.9 if k1_pass else .1, wrong_slot_cos=.5,
                     top1=k1_pass, top1_margin=.1 if k1_pass else -.1) for p in ev.smoke.PANELS for j in range(32)]
        joint = dict(arm="joint", k1=run.k1_verdict(rows), k1_rows=dict(selected=rows, start=rows),
                     selected=dict(step=64), smoke_read=False, stopped="K1 failed")
        ind = dict(arm="independent", passed=False)
        evals = {"J": joint, "I": ind}
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "decision.json"
            args = type("A", (), dict(study_sha="S", joint_eval="J", joint_eval_sha="j", out=out,
                                      independent_eval="I" if independent else None, independent_eval_sha="i"))
            with patch.object(run.c, "verify", return_value=dict(steps=[32, 64, 96, 128], lr_scale=.01)), \
                    patch.object(run, "load_controls", return_value={}), \
                    patch.object(run, "verified_eval", side_effect=lambda p, *a: evals[p]):
                run.decide(args)
                return json.loads(out.read_text())

    def test_k1_failure_closes_only_the_recipe(self):
        d = self.run_decide(False, False)
        self.assertTrue(d["reader_closed"])
        self.assertFalse(d["stage_b_authorised"] or d["k2_passed"])
        self.assertIn("not evidence of a general representation ceiling", d["closed_scope"])

    def test_independent_receipt_without_authorisation_is_refused(self):
        with self.assertRaises(ValueError):
            self.run_decide(False, True)


class DataContracts(TestCase):
    def world(self):
        shared = "The tower was built in 1889 by Gustave Eiffel."
        support = dict(id="P1", family="eiffel", title="Eiffel", text=f"{shared} It is in Paris.",
                       origin="m#2hop__1_2/paragraphs/0", byte_sha256="", paragraph_index=0)
        distract = dict(id="P2", family="other", title="Other", text=f"Rome is old. {shared}",
                        origin="m#2hop__1_2/paragraphs/1", byte_sha256="", paragraph_index=1)
        units = [dict(id="u0", paragraph="P1", text=shared), dict(id="u1", paragraph="P1", text="It is in Paris."),
                 dict(id="u2", paragraph="P2", text="Rome is old.")]      # the shared sentence was de-duplicated
        task = dict(id="2hop__1_2", needs=[dict(paragraph="P1", answer="Paris", units=["u0", "u1"], answer_units=["u1"]),
                                           dict(paragraph="P1", answer="1889", units=["u0", "u1"], answer_units=["u0"])],
                    distractor_units=["u2"])
        return dict(units=units, paragraphs=[support, distract]), task

    def test_alias_sentence_is_never_a_negative(self):
        w, task = self.world()
        pos, neg, unknown = data.head_labels(w, task, np.array([0, 1, 2]))
        self.assertEqual((pos, neg, unknown), ({0, 1}, {2}, set()))
        pos, neg, unknown = data.head_labels(w, task, np.array([0, 1, 0]))    # distractor co-clustered with support
        self.assertNotIn(0, neg)
        self.assertIn(0, pos)                                                  # positive-over-distractor policy

    def test_answer_mention_outside_support_is_unknown(self):
        w, task = self.world()
        w["units"][2] = dict(id="u2", paragraph="P2", text="Rome is not Paris.")
        w["paragraphs"][1]["text"] = "Rome is not Paris. " + w["paragraphs"][1]["text"].split(". ", 1)[1]
        pos, neg, unknown = data.head_labels(w, task, np.array([0, 1, 2]))
        self.assertEqual((neg, unknown), (set(), {2}))

    def test_prior_family_and_alias_are_screened(self):
        prior = data.PriorScreen.__new__(data.PriorScreen)
        prior.units, prior.frags, prior.titles, prior.prompts = (data.r2.NearIndex() for _ in range(4))
        prior.families, prior.origins, prior.tasks = {"gustave eiffel"}, set(), set()
        rec = dict(text="A wholly new paragraph about something.", family="gustave eiffel", title="Gustave Eiffel (rev 2)",
                   origin="o")
        self.assertTrue(prior.passage(rec, []))
        rec.update(family="x", title="Gustave Eiffel [edition 3]")     # revision alias normalises to the family
        self.assertTrue(prior.passage(rec, []))
        rec.update(family="x", title="Unrelated")
        self.assertFalse(prior.passage(rec, []))

    def test_live_v3_dev_has_no_prior_family(self):
        blob = c.smoke.read_json(data.SPLIT)
        prior = data.PriorScreen()
        for w in blob["worlds"]:
            if w["split"] == "dev":
                for p in w["paragraphs"]:
                    self.assertFalse(prior.passage(p, data.fragments(p["id"], p["text"], p["origin"], p["title"])))

    def test_schedule_is_scale_balanced(self):
        blob = c.smoke.read_json(data.SPLIT)
        order = t.schedule(blob)
        regions = {w["name"]: w["regions"] for w in blob["worlds"]}
        from collections import Counter
        self.assertEqual(Counter(regions[n] for n, _ in order), {314: 43, 336: 43, 1275: 42})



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
                t.approved("joint", "S", "job")
        for script in ("train.py", "r2_cohort.py"):
            done = subprocess.run([__import__("sys").executable, "-B", str(run.HERE / script), "--help"],
                                  capture_output=True, text=True, cwd=run.HERE)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("superseded by round 3", done.stderr + done.stdout)


if __name__ == "__main__":
    main()
