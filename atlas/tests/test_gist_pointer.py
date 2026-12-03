"""CPU unit + dry-run tests for `atlas.benchmarks.train_gist_pointer`."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from atlas.benchmarks import train_gist_pointer as P
from atlas.tests.test_gist import _ByteTokenizer, _tiny_model


class MultiQueryWorldTests(unittest.TestCase):
    def test_world_structure_disjoint_chains_and_sufficiency_labels(self) -> None:
        w_tr = P.make_multi_query_world("train", 0, n_units=16, n_chains=3)
        w_ho = P.make_multi_query_world("heldout", 0, n_units=16, n_chains=3)
        self.assertEqual(len(w_tr.units), 16)
        self.assertEqual(len(w_tr.queries), 5)  # 3 answerable + 1 partial + 1 dead_end
        kinds = [q.kind for q in w_tr.queries]
        self.assertEqual(kinds, ["answerable", "answerable", "answerable", "partial", "dead_end"])
        ans_qs = w_tr.queries[:3]
        self.assertTrue(all(q.frontier_sufficient and len(q.fact_groups) == 2 for q in ans_qs))
        used_slots = [idx for q in ans_qs for g in q.fact_groups for idx in g]
        self.assertEqual(len(set(used_slots)), 6)  # 3 independent chains -> 6 distinct unit slots
        part = w_tr.queries[3]
        self.assertFalse(part.frontier_sufficient)
        self.assertEqual(len(part.fact_groups), 1)
        dead = w_tr.queries[4]
        self.assertFalse(dead.frontier_sufficient)
        self.assertEqual(dead.fact_groups, ())
        self.assertNotEqual(w_tr.units[0], w_ho.units[0])
        with self.assertRaises(ValueError):
            P.make_multi_query_world("train", 0, n_units=8, n_chains=3)


class MetricsAndWspReadoutTests(unittest.TestCase):
    def test_auroc_ranking_and_wsp_ridge_readout(self) -> None:
        self.assertEqual(P.auroc([1, 1, 0, 0], [0.9, 0.7, 0.2, 0.1]), 1.0)
        self.assertEqual(P.auroc([1, 0], [0.1, 0.9]), 0.0)
        self.assertEqual(P.auroc([1, 1], [0.5, 0.9]), 0.5)
        m = P.score_ranking([0.1, 0.9, 0.2, 0.8], [[1], [3]], ks=(2, 4), hop2_idx=3, frontier_sufficient=True)
        self.assertEqual((m["complete@2"], m["complete@4"], m["hop2@2"], m["mrr"]), (1.0, 1.0, 1.0, 1.0))
        m_part = P.score_ranking([0.1, 0.9, 0.2, 0.8], [[1]], ks=(2,), frontier_sufficient=False)
        self.assertEqual((m_part["group_recall@2"], m_part["complete@2"]), (1.0, 0.0))
        # Closed-form WSP ridge recovers planted unit-query affinity with 0 backprop
        rng = np.random.default_rng(7)
        train_pairs = []
        for _ in range(16):
            q = rng.normal(size=(12,)).astype(np.float32)
            u = rng.normal(size=(8, 12)).astype(np.float32)
            u[0] = q + 0.05 * rng.normal(size=(12,))
            y = np.array([1.0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
            train_pairs.append((u, q, y))
        w, b = P.fit_wsp_ridge_readout(train_pairs, ridge=0.1)
        q_te = rng.normal(size=(12,)).astype(np.float32)
        u_te = rng.normal(size=(8, 12)).astype(np.float32)
        u_te[5] = q_te + 0.05 * rng.normal(size=(12,))
        scores = P.apply_wsp_ridge_readout(u_te, q_te, w, b)
        self.assertEqual(int(np.argmax(scores)), 5)
        with self.assertRaises(ValueError):
            P.fit_wsp_ridge_readout([], ridge=1.0)
        with self.assertRaises(ValueError):
            P.fit_wsp_ridge_readout(train_pairs, ridge=0.0)


class PointerDryRunTests(unittest.TestCase):
    def test_cpu_dry_run_and_resume(self) -> None:
        import transformers

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            argv = [
                "--mode", "synthetic", "--device", "cpu", "--run-name", "dry_ptr",
                "--steps", "2", "--accum-steps", "1", "--eval-worlds", "2",
                "--frontier-k", "10", "--prefix-k", "4", "--n-slots", "16", "--pointer-rank", "16",
                "--steps-per-burst", "2", "--save-every", "2", "--cooldown-s", "0.0",
                "--layer-pace-every", "0", "--layer-pace-ms", "0.0",
                "--encode-item-sleep-ms", "0.0", "--eval-item-sleep-ms", "0.0",
            ]
            # Use 2 chains in tiny 10-unit dry run by patching n_chains default via wrapper
            orig_make = P.make_multi_query_world

            def _small_world(split, idx, **kw):
                kw["n_chains"] = 2
                kw["count_tokens"] = P.approx_token_count
                return orig_make(split, idx, **kw)

            with mock.patch.object(P, "PTR_RUNS_DIR", tmp), \
                    mock.patch.object(P, "make_multi_query_world", _small_world), \
                    mock.patch("atlas.benchmarks.wsp_checkpoint_joint_pilot.resolve_snapshot", return_value=tmp), \
                    mock.patch("atlas.kv_reader.model_fingerprint", return_value="dry-fp-0123456789abcdef"), \
                    mock.patch.object(transformers.AutoTokenizer, "from_pretrained", return_value=_ByteTokenizer()), \
                    mock.patch.object(transformers.AutoModelForCausalLM, "from_pretrained",
                                      side_effect=lambda *_a, **_k: _tiny_model(11)):
                res = P.run_synthetic_pointer(P.build_parser().parse_args(argv))
                self.assertEqual(res["train"]["steps"], 2)
                self.assertFalse(res["train"]["nonfinite"])
                self.assertGreater(res["wsp_warm_start"]["cos_after"], res["wsp_warm_start"]["cos_before"])
                self.assertEqual(set(res["arms"]), {
                    "bm25_frontier", "wsp_ridge_readout", "gist_ptr_untrained",
                    "gist_ptr_trained", "gist_ptr_reversed", "gist_ptr_shuffled",
                })
                self.assertTrue((tmp / "dry_ptr" / "ptr_ckpt.safetensors").exists())
                self.assertEqual(res["bridge_intervention"]["n_worlds"], 2)
                self.assertIn("signed_delta_ci95", res["bridge_intervention"])
                # Resuming from completed step-2 checkpoint reproduces identical adapter sha
                again = P.run_synthetic_pointer(P.build_parser().parse_args(argv))
                self.assertEqual(again["adapter_sha256"], res["adapter_sha256"])

    def test_tasks_code_cpu_dry_run_with_verified_opens(self) -> None:
        import transformers
        from atlas.benchmarks.gate4b_latent_2hop_panel import TASKS_CODE_DIR

        if not (TASKS_CODE_DIR / "MANIFEST.json").exists():
            self.skipTest("data_local/tasks_code not present")
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            argv = [
                "--mode", "tasks_code", "--device", "cpu", "--run-name", "dry_code",
                "--no-full-corpus-bank",
                "--tier0-encoder", "hashing", "--max-train-tasks", "2", "--max-dev-tasks", "2",
                "--steps", "1", "--accum-steps", "1", "--frontier-k", "6", "--open-k", "3",
                "--prefix-k", "4", "--n-slots", "16", "--pointer-rank", "16",
                "--steps-per-burst", "1", "--save-every", "1", "--cooldown-s", "0.0",
                "--layer-pace-every", "0", "--layer-pace-ms", "0.0",
                "--encode-item-sleep-ms", "0.0", "--eval-item-sleep-ms", "0.0",
            ]
            with mock.patch.object(P, "PTR_RUNS_DIR", tmp), \
                    mock.patch("atlas.benchmarks.wsp_checkpoint_joint_pilot.resolve_snapshot", return_value=tmp), \
                    mock.patch("atlas.kv_reader.model_fingerprint", return_value="dry-fp-code-0123456789"), \
                    mock.patch.object(transformers.AutoTokenizer, "from_pretrained", return_value=_ByteTokenizer()), \
                    mock.patch.object(transformers.AutoModelForCausalLM, "from_pretrained",
                                      side_effect=lambda *_a, **_k: _tiny_model(13)):
                res = P.run_tasks_code_pointer(P.build_parser().parse_args(argv))
                self.assertEqual(res["mode"], "tasks_code")
                self.assertEqual(res["train"]["steps"], 1)
                self.assertFalse(res["train"]["nonfinite"])
                self.assertEqual(set(res["arms"]), {
                    "tier0_sig_2hop", "wsp_ridge_rerank", "gist_ptr_untrained",
                    "gist_ptr_trained", "gist_ptr_residual", "gist_ptr_reversed", "gist_ptr_shuffled",
                })
                self.assertIn("bank_health", res)
                self.assertLess(res["bank_health"]["trained"]["offdiag_cos"], 0.99)
                for a, m in res["arms"].items():
                    self.assertEqual(m["sha_failures"], 0, a)
                # Mid-run interrupt/resume determinism: 2 uninterrupted steps (accum=2) == 1 step + resume to step 2
                argv2 = [x if x != "dry_code" else "dry_code_unint" for x in argv]
                argv2[argv2.index("--steps") + 1] = "2"
                argv2[argv2.index("--accum-steps") + 1] = "2"
                unint = P.run_tasks_code_pointer(P.build_parser().parse_args(argv2))
                argv_r = [x if x != "dry_code" else "dry_code_res" for x in argv]
                argv_r[argv_r.index("--steps") + 1] = "2"
                argv_r[argv_r.index("--accum-steps") + 1] = "2"
                real_save = P.save_checkpoint

                def _stop_at_1(stem, params, opt, meta):
                    real_save(stem, params, opt, meta)
                    if meta["step"] == 1:
                        raise RuntimeError("simulated interrupt at step 1")

                with mock.patch.object(P, "save_checkpoint", side_effect=_stop_at_1):
                    with self.assertRaisesRegex(RuntimeError, "simulated interrupt"):
                        P.run_tasks_code_pointer(P.build_parser().parse_args(argv_r))
                resumed = P.run_tasks_code_pointer(P.build_parser().parse_args(argv_r))
                self.assertEqual(resumed["adapter_sha256"], unint["adapter_sha256"])
                from safetensors import safe_open
                from safetensors.torch import load_file

                p_res = tmp / "dry_code_res" / "adapter_final.safetensors"
                p_uni = tmp / "dry_code_unint" / "adapter_final.safetensors"
                with safe_open(str(p_res), framework="pt") as fr, safe_open(str(p_uni), framework="pt") as fu:
                    self.assertEqual(fr.metadata()["adapter_sha256"], fu.metadata()["adapter_sha256"])
                t_res, t_uni = load_file(str(p_res)), load_file(str(p_uni))
                self.assertEqual(set(t_res), set(t_uni))
                for k in t_uni:
                    self.assertTrue(torch.equal(t_res[k], t_uni[k]), k)
                self.assertEqual(resumed["train"]["loss_last_window"], unint["train"]["loss_last_window"])
                for bad in (["--prefix-k", "65"], ["--frontier-k", "49"], ["--open-k", "17", "--frontier-k", "16"],
                            ["--n-slots", "2"]):
                    with self.assertRaises(ValueError):
                        P._validate_args(P.build_parser().parse_args(bad))


if __name__ == "__main__":
    unittest.main()
