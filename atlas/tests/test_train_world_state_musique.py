import argparse
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

import atlas.benchmarks.train_world_state_musique as twm
from atlas.benchmarks.train_world_state_musique import (
    _compile_factorized,
    _factorized_grouped_step_gradients,
)
from atlas.world_state import SetWitnessRouter, WorldStateCompiler


def _arch_args(**kw):
    base = dict(seed=20261204, n_slots=8, link_budget=2, n_heads=4, budget=4, epochs=1, lr=3e-4,
                weight_decay=0.01, grad_clip=1.0, chunk_size=16)
    base.update(kw)
    return argparse.Namespace(**base)


def _synth_records(prefix, n_per_hop):
    """MuSiQue-shaped records with unique titles/bodies/questions; hops >= 2 share no tokens with the question."""
    recs = []
    for hops, n in n_per_hop.items():
        for i in range(n):
            u = f"{prefix}{hops}x{i}"
            paras, decomp = [], []
            for j in range(hops):
                title = f"Title {u} hop 0" if j == 0 else f"Node n{u}h{j}"
                body = f"{u} anchor fact" if j == 0 else f"bridge{u}h{j} linkterm{u}k{j} relay{j}"
                paras.append({"idx": j, "title": title, "paragraph_text": body, "is_supporting": True})
                decomp.append({"question": f"entity of {u}" if j == 0 else f"what links #{j} to relay{j}",
                               "paragraph_support_idx": j})
            for k in range(2):
                paras.append({"idx": hops + k, "title": f"Distract {u} {k}",
                              "paragraph_text": f"noise{u}d{k} filler{k}", "is_supporting": False})
            recs.append({"id": f"{hops}hop_{u}", "question": f"Which thing concerns {u} anchor?",
                         "question_decomposition": decomp, "paragraphs": paras})
    return recs


def _write_synth_musique(root: Path):
    paths = []
    for split in ("train", "dev"):
        p = root / f"musique_ans_v1.0_{split}.jsonl"
        recs = _synth_records(split[0], {2: 10, 3: 5, 4: 5})
        p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
        paths.append(p)
    return tuple(paths)


class FactorizedWorldStateTests(unittest.TestCase):
    def test_source_postings_are_local_and_global_slots_are_fixed_mean(self):
        torch.manual_seed(11)
        compiler = WorldStateCompiler(dim=16, n_slots=8, link_budget=3, n_heads=4).eval()
        D = torch.randn(8, 16)
        source_rows = [
            torch.tensor([0, 3]),
            torch.tensor([1, 5, 7]),
            torch.tensor([2, 4, 6]),
        ]

        compiled, parts, order, lengths, weights = _compile_factorized(compiler, D, source_rows, 3)
        expected_G = sum(
            (part.G * weight for part, weight in zip(parts, weights)),
            torch.zeros_like(parts[0].G),
        )
        expected_P_idx = torch.cat([part.P_idx for part in parts]).index_select(0, order)
        expected_P_val = torch.cat([part.P_val for part in parts]).index_select(0, order)
        self.assertEqual(lengths, [2, 3, 3])
        torch.testing.assert_close(compiled.G, expected_G)
        torch.testing.assert_close(compiled.P_idx, expected_P_idx)
        torch.testing.assert_close(compiled.P_val, expected_P_val)

        edited = D.clone()
        edited[source_rows[1]] += 0.25
        changed, *_ = _compile_factorized(compiler, edited, source_rows, 3)
        local_rows = source_rows[0]
        torch.testing.assert_close(compiled.P_idx[local_rows], changed.P_idx[local_rows])
        torch.testing.assert_close(compiled.P_val[local_rows], changed.P_val[local_rows])
        self.assertFalse(torch.allclose(compiled.G, changed.G))

    def test_factorized_grouped_objective_backpropagates_to_compiler_and_reader(self):
        torch.manual_seed(17)
        compiler = WorldStateCompiler(dim=16, n_slots=8, link_budget=3, n_heads=4).double()
        router = SetWitnessRouter(dim=16, n_witness=4, n_heads=4).double()
        D = torch.randn(8, 16, dtype=torch.float64)
        source_rows = [
            torch.tensor([0, 3]),
            torch.tensor([1, 5, 7]),
            torch.tensor([2, 4, 6]),
        ]
        questions = [
            (torch.randn(16, dtype=torch.float64), [[0], [1]]),
            (torch.randn(16, dtype=torch.float64), [[6], [7]]),
        ]

        losses = _factorized_grouped_step_gradients(
            compiler, router, D, source_rows, questions, chunk_size=3
        )
        gradients = [
            parameter.grad
            for parameter in list(compiler.parameters()) + list(router.parameters())
            if parameter.grad is not None
        ]
        self.assertEqual(len(losses), len(questions))
        self.assertTrue(all(torch.isfinite(torch.tensor(loss)) for loss in losses))
        self.assertTrue(gradients)
        self.assertTrue(all(bool(torch.isfinite(gradient).all()) for gradient in gradients))
        self.assertGreater(sum(float(gradient.abs().sum()) for gradient in gradients), 0.0)


class LatentDArmTests(unittest.TestCase):
    dim = 16

    def _arms(self, **kw):
        return twm._init_latent_d_arms(self.dim, _arch_args(**kw), twm._default_res_scale(self.dim))

    def test_cloned_init_parity_across_latent_d_arms(self):
        arms = self._arms()
        self.assertEqual(tuple(arms), twm.LATENT_D_ARMS)
        comp, router = arms["latent_d_with_G"]
        pooled_c, pooled_r = arms["latent_d_pooled_G"]
        no_g_c, no_g_r = arms["latent_d_no_G"]
        self.assertIsNone(no_g_c)
        self.assertTrue(comp.slot_interact)
        self.assertFalse(pooled_c.slot_interact)
        self.assertTrue(router.use_G and pooled_r.use_G)
        self.assertFalse(no_g_r.use_G)
        self.assertIsNone(no_g_r.cross)
        self.assertAlmostEqual(float(router.res_scale.detach()), 0.05 / math.sqrt(self.dim), places=7)

        ref_r = router.state_dict()
        no_g_state = no_g_r.state_dict()
        self.assertEqual({k.split(".")[0] for k in no_g_state}, set(twm.LATENT_D_SHARED_TRUNK))
        for k, v in no_g_state.items():
            self.assertTrue(torch.equal(v, ref_r[k]), f"latent_d_no_G trunk tensor {k} differs")
        g_only = {k for k in ref_r if k not in no_g_state}
        self.assertTrue(g_only)
        self.assertTrue(all(k.startswith(twm.LATENT_D_G_ONLY_PREFIXES) for k in g_only))
        for k, v in pooled_r.state_dict().items():
            self.assertTrue(torch.equal(v, ref_r[k]), f"latent_d_pooled_G router tensor {k} differs")
        ref_c = comp.state_dict()
        pooled_state = pooled_c.state_dict()
        self.assertEqual(set(pooled_state), {k for k in ref_c if not k.startswith("mixer.")})
        for k, v in pooled_state.items():
            self.assertTrue(torch.equal(v, ref_c[k]), f"latent_d_pooled_G compiler tensor {k} differs")
        # clones are independent tensors, not aliases
        self.assertNotEqual(pooled_r.seeds.data_ptr(), router.seeds.data_ptr())
        self.assertNotEqual(no_g_r.seeds.data_ptr(), router.seeds.data_ptr())

    @staticmethod
    def _pool(N, n_q):
        return twm.Pool("p0", [f"doc {i}" for i in range(N)], [(f"t{i}", f"b{i}") for i in range(N)],
                        [f"q{i}" for i in range(n_q)], [f"query {i}" for i in range(n_q)], [2] * n_q,
                        [[0, 1]] * n_q, [[1, 2]] * n_q, [[False, True]] * n_q, N)

    def _assert_zero_res_parity(self, cases, B):
        """At res_scale = 0 with nulls disabled, both native latent_d arms return exactly latent_d flat_dense's top-B."""
        arms = self._arms(budget=B)
        comp = arms["latent_d_with_G"][0].eval()
        routers = [arms[n][1].eval() for n in ("latent_d_with_G", "latent_d_no_G")]
        for router in routers:
            with torch.no_grad():
                router.res_scale.zero_()
        for ci, (D, qs) in enumerate(cases):
            D_norm = F.normalize(D, dim=-1, eps=1e-8)
            dense = twm._baseline_retrieval([self._pool(D.shape[0], len(qs))], [(D, qs, None)], set(), B,
                                            dense_norm=[D_norm])[0]["flat_dense"][0]
            with torch.no_grad():
                G = comp.compile(D, 16).G
            for router in routers:
                for qi, q in enumerate(qs):
                    rows, _, _ = twm._route_latent(router, q, G if router.use_G else None, D_norm, B)
                    self.assertEqual(set(rows.tolist()), dense[qi],
                                     f"use_G={router.use_G} case {ci} query {qi} differs from flat_dense")

    def test_zero_res_scale_matches_flat_dense_top_b_exactly(self):
        B, N, n_q = 4, 40, 12
        g = torch.Generator().manual_seed(5)
        D = torch.randn(N, self.dim, generator=g)
        self._assert_zero_res_parity([(D, [torch.randn(self.dim, generator=g) for _ in range(n_q)])], B)

    def test_zero_res_scale_matches_flat_dense_on_near_ties_at_top_b_cutoff(self):
        """Regression: exact ties and <= 2-ulp gaps straddle the top-B cutoff at cosine ~0.9, where FP32 x scale merges
        neighbours and re-normalizing q_unit flips bits; parity must still be exact (ascending-row tie-break)."""
        B, n_cases = 4, 64
        g = torch.Generator().manual_seed(17)
        cases, exact_ties, renorm_flips = [], 0, 0
        for _ in range(n_cases):
            q = torch.randn(self.dim, generator=g)
            q_unit = F.normalize(q, dim=-1, eps=1e-8)
            o = torch.randn(self.dim, generator=g)
            o = F.normalize(o - (o @ q_unit) * q_unit, dim=-1, eps=1e-8)
            base = 0.9 * q_unit + math.sqrt(1 - 0.9 ** 2) * o
            rows = ([0.97 * q_unit + math.sqrt(1 - 0.97 ** 2) * o for _ in range(B - 2)]  # clear (tied) leaders
                    + [base + 1e-7 * torch.randn(self.dim, generator=g) for _ in range(8)]  # ~1-ulp cosine spread
                    + [base.clone(), base.clone()]  # exact duplicates
                    + [0.1 * torch.randn(self.dim, generator=g) - q_unit for _ in range(6)])  # far below cutoff
            D = torch.stack([rows[i] for i in torch.randperm(len(rows), generator=g)])
            cases.append((D, [q]))
            # preconditions: the fixture really sits on a near-tie at the cutoff
            s = np.sort(twm._cosine_rank_scores(twm._zero_residual_witnesses(q, B), F.normalize(D, dim=-1, eps=1e-8))[0])
            s = s[::-1]
            self.assertLessEqual(s[B - 1] - s[B], 2 * np.spacing(s[B]), "fixture lost its near-tie at the cutoff")
            exact_ties += int(s[B - 1] == s[B])
            renorm_flips += int(not torch.equal(F.normalize(q_unit[None], dim=-1, eps=1e-8)[0], q_unit))
        self.assertGreater(exact_ties, 0)
        self.assertGreater(renorm_flips, 0)
        self._assert_zero_res_parity(cases, B)

    def _tiny_train_data(self, n_pools=2, N=20, n_q=3):
        g = torch.Generator().manual_seed(9)
        data = []
        for _ in range(n_pools):
            D = torch.randn(N, self.dim, generator=g)
            questions = [(torch.randn(self.dim, generator=g), [[3 * j], [3 * j + 1]]) for j in range(n_q)]
            data.append((D, questions, None))
        return data

    def test_latent_d_with_g_trains_compiler_with_finite_nonzero_preclip_grads(self):
        args = _arch_args(epochs=2)
        arms = self._arms()
        data = self._tiny_train_data()
        comp, router = arms["latent_d_with_G"]
        real_clip = torch.nn.utils.clip_grad_norm_
        snaps = []

        def spy(params, max_norm, *a, **k):
            snaps.append({n: (None if p.grad is None else p.grad.detach().clone()) for n, p in comp.named_parameters()})
            return real_clip(params, max_norm, *a, **k)

        before = {k: v.clone() for k, v in comp.state_dict().items()}
        with mock.patch.object(torch.nn.utils, "clip_grad_norm_", spy):
            curve, stats = twm._train_latent_d(comp, router, data, args)
        self.assertEqual(len(snaps), args.epochs * len(data))
        for snap in snaps:
            missing = [n for n, gr in snap.items() if gr is None]
            self.assertFalse(missing, f"compiler params without grad: {missing}")
            self.assertTrue(all(bool(torch.isfinite(gr).all()) for gr in snap.values()))
            self.assertGreater(sum(float(gr.abs().sum()) for gr in snap.values()), 0.0)
        pre_clip = math.sqrt(sum(float(gr.pow(2).sum()) for gr in snaps[0].values()))
        self.assertGreater(pre_clip, 0.0)
        self.assertGreater(stats["compiler_grad_norm_preclip_min"], 0.0)
        self.assertTrue(any(not torch.equal(v, before[k]) for k, v in comp.state_dict().items()))
        self.assertEqual(len(curve), args.epochs)
        self.assertEqual(stats["total_steps"], args.epochs * len(data))
        self.assertEqual(stats["active_param_count"],
                         sum(p.numel() for p in comp.parameters()) + sum(p.numel() for p in router.parameters()))
        self.assertEqual(stats["clipped_steps"], round(stats["clip_fraction"] * stats["total_steps"]))

        no_g_comp, no_g_router = arms["latent_d_no_G"]
        self.assertIsNone(no_g_comp)
        _, no_g_stats = twm._train_latent_d(no_g_comp, no_g_router, data, args)
        self.assertEqual(no_g_stats["compiler_param_count"], 0)
        self.assertIsNone(no_g_stats["compiler_grad_norm_preclip_mean"])
        self.assertEqual(no_g_stats["total_steps"], stats["total_steps"])
        self.assertEqual(no_g_stats["active_param_count"], sum(p.numel() for p in no_g_router.parameters()))


class RunSmokeTests(unittest.TestCase):
    """End-to-end run() on synthetic MuSiQue-shaped JSONL with the hash encoder (CPU, no dataset cache)."""

    def _run(self, *extra):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        paths = _write_synth_musique(root)
        argv = ["--encoder", "hash", "--dim", "32", "--n-train-pools", "2", "--n-dev-pools", "2", "--epochs", "1",
                "--n-slots", "8", "--link-budget", "2", "--n-heads", "4", "--budget", "4", "--chunk-size", "16",
                "--threads", str(torch.get_num_threads()), "--out", str(root / "out" / "receipt.json"), *extra]
        args = twm.build_parser().parse_args(argv)
        with mock.patch.object(twm, "discover_musique", lambda: paths):
            r = twm.run(args)
        on_disk = json.loads((root / "out" / "receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(on_disk, r)
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            twm._print_report(r)
        self.assertIn("VERDICT:", buf.getvalue())
        return r

    def test_latent_d_end_to_end_receipt_schema(self):
        r = self._run("--router-mode", "latent_d")
        self.assertEqual(r["router_mode"], "latent_d")
        self.assertEqual(r["args"]["router_mode"], "latent_d")
        self.assertEqual(set(r["arms"]), {*twm.LATENT_D_ARMS, "flat_dense", "bm25"})
        self.assertNotIn("independent_source", r["arms"])
        self.assertNotIn("activated_slot_rule", r["protocol"])
        self.assertIn("latent_d", r["protocol"])
        self.assertEqual(r["dataset"]["overlap_audit"]["dev_vs_dev_title_or_body_overlap"], 0)

        res = 0.05 / math.sqrt(32)
        self.assertAlmostEqual(r["training"]["init_res_scale"], res)
        self.assertEqual(r["training"]["notes"], [twm.LATENT_D_NULL_GRAD_NOTE])
        self.assertIn("null_head", twm.LATENT_D_NULL_GRAD_NOTE)
        for name in twm.LATENT_D_ARMS:
            st = r["training"]["per_arm"][name]
            self.assertGreater(st["active_param_count"], 0)
            self.assertEqual(st["total_steps"], r["training"]["steps_per_arm"])
            self.assertTrue(0.0 <= st["clip_fraction"] <= 1.0)
            self.assertGreater(st["grad_norm"], 0.0)
            self.assertEqual(st["optimizer"], r["training"]["per_arm"]["latent_d_with_G"]["optimizer"])
        per_arm = r["training"]["per_arm"]
        self.assertGreater(per_arm["latent_d_with_G"]["active_param_count"], per_arm["latent_d_pooled_G"]["active_param_count"])
        self.assertGreater(per_arm["latent_d_pooled_G"]["active_param_count"], per_arm["latent_d_no_G"]["active_param_count"])
        self.assertEqual(per_arm["latent_d_no_G"]["compiler_param_count"], 0)

        s0 = r["step0"]
        self.assertAlmostEqual(s0["init_res_scale"], res)
        self.assertIn("all_support_hit_at_B", s0["step0_metrics"])
        self.assertGreater(s0["perturbation_norm"]["mean"], 0.0)
        self.assertLess(s0["perturbation_norm"]["max"], 0.5)  # << ||q_unit|| = 1
        self.assertTrue(0.0 <= s0["flat_dense_top_B_overlap_mean"] <= 1.0)

        self.assertEqual(set(r["native_abstention"]), set(twm.LATENT_D_NATIVE_ARMS))
        ctrl = r["controls"]
        self.assertEqual(set(ctrl["metrics"]), set(twm.LATENT_D_CONTROLS))
        self.assertEqual(ctrl["zeroed_G"]["label"], "zero_input_control")
        self.assertEqual([d["donor_pool_id"] for d in ctrl["swapped_G"]["donors"]], ["dev-001", "dev-000"])
        sh = ctrl["shuffled_pool"]
        self.assertTrue(0.0 <= sh["handle_overlap_mean"] <= 1.0)
        self.assertLess(sh["max_abs_logit_diff"], 1e-3)  # compiler is row-order invariant up to reassociation
        fp = ctrl["fp16_bank"]
        for k in ("max_abs_logit_diff", "mean_abs_logit_diff", "top_B_overlap_mean_vs_fp32"):
            self.assertIn(k, fp)
        self.assertTrue(0.0 <= fp["top_B_overlap_mean_vs_fp32"] <= 1.0)
        self.assertGreaterEqual(fp["max_abs_logit_diff"], fp["mean_abs_logit_diff"])
        self.assertEqual(set(ctrl["paired_bootstrap_latent_d_with_G_minus"]), {"zeroed_G", "shuffled_pool", "fp16_bank"})

        cis = r["paired_bootstrap_latent_d_with_G_minus"]
        self.assertEqual(tuple(cis), twm.LATENT_D_CI_ARMS)
        self.assertIn("swapped_G", cis)
        for c in cis.values():
            self.assertIn("ci95", c["all_support_hit_at_B"])
        v = r["verdict"]
        self.assertIn(v["verdict"], ("ADVANCE", "KILL/DIAGNOSE", "INCONCLUSIVE"))
        self.assertIn("swapped_G", v["rule"])
        self.assertIn(str(twm.LATENT_D_ADVANCE_MARGIN), v["rule"])
        if v["verdict"] != "ADVANCE":
            self.assertTrue(v["failed_conditions"])

    def test_latent_d_verdict_gates_on_swapped_g(self):
        ok = {"delta": 0.2, "ci95": [0.1, 0.3], "valid_resamples": 10}
        cis = {c: {"all_support_hit_at_B": dict(ok), "bridge_intersection_recall": dict(ok)} for c in twm.LATENT_D_CI_ARMS}
        self.assertEqual(twm._verdict_latent_d(cis, twm.MIN_BRIDGE_POOLS)["verdict"], "ADVANCE")
        self.assertNotEqual(twm._verdict_latent_d(cis, twm.MIN_BRIDGE_POOLS - 1)["verdict"], "ADVANCE")
        # the latent_d margin is 0.03 (p_only keeps ADVANCE_MARGIN = 0.05)
        self.assertEqual((twm.LATENT_D_ADVANCE_MARGIN, twm.ADVANCE_MARGIN), (0.03, 0.05))
        for c in twm.LATENT_D_COMPARATORS:
            cis[c]["all_support_hit_at_B"] = {"delta": 0.04, "ci95": [0.01, 0.07], "valid_resamples": 10}
        self.assertEqual(twm._verdict_latent_d(cis, twm.MIN_BRIDGE_POOLS)["verdict"], "ADVANCE")
        cis["latent_d_pooled_G"]["all_support_hit_at_B"] = {"delta": 0.02, "ci95": [0.01, 0.03], "valid_resamples": 10}
        self.assertEqual(twm._verdict_latent_d(cis, twm.MIN_BRIDGE_POOLS)["verdict"], "INCONCLUSIVE")
        cis["latent_d_pooled_G"]["all_support_hit_at_B"] = dict(ok)
        cis["swapped_G"]["bridge_intersection_recall"] = {"delta": 0.0, "ci95": [-0.1, 0.1], "valid_resamples": 10}
        out = twm._verdict_latent_d(cis, twm.MIN_BRIDGE_POOLS)
        self.assertEqual(out["verdict"], "INCONCLUSIVE")
        self.assertTrue(any("swapped_G" in reason for reason in out["failed_conditions"]))
        cis["latent_d_no_G"]["all_support_hit_at_B"] = {"delta": -0.2, "ci95": [-0.3, -0.1], "valid_resamples": 10}
        self.assertEqual(twm._verdict_latent_d(cis, twm.MIN_BRIDGE_POOLS)["verdict"], "KILL/DIAGNOSE")

    def test_p_only_default_receipt_unchanged_shape(self):
        r = self._run()
        # exact legacy (HEAD d362b45b) p_only args schema: no router_mode / init_res_scale
        self.assertEqual(set(r["args"]), {
            "encoder", "device", "dim", "encode_batch", "cache_npz", "n_train_pools", "n_dev_pools", "n_slots",
            "link_budget", "n_heads", "budget", "epochs", "lr", "weight_decay", "grad_clip", "chunk_size", "threads",
            "seed", "out"})
        self.assertNotIn("router_mode", r)
        self.assertNotIn("notes", r["training"])
        self.assertEqual(set(r["arms"]), {*twm.LEARNED, "flat_dense", "bm25"})
        self.assertEqual(tuple(r["paired_bootstrap_joint_set_minus"]), twm.COMPARATORS)
        self.assertIn("independent_source_control", r["protocol"])
        self.assertIn("activated_slot_rule", r["protocol"])
        self.assertIn("p_reach_rule", r["protocol"])
        self.assertIn("fp16_artifact", r["controls"])

    def test_init_res_scale_rejected_outside_latent_d(self):
        args = twm.build_parser().parse_args(["--init-res-scale", "0.01"])
        with self.assertRaises(ValueError):
            twm.run(args)


if __name__ == "__main__":
    unittest.main()
