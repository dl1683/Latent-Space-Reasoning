"""Comprehensive CPU unit tests (Stage 0 gate) for the NEXT-NEED component."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parents[1]
REPO = HERE.parents[3]
sys.path[:0] = [str(REPO), str(ATLAS / "reader"), str(ATLAS / "bench"), str(ATLAS / "probes/space")]

from experiments.atlas_lane.components.next_need import (
    BM25Index,
    CorpusBank,
    LATENT_MODES,
    NextNeedEngine,
    NextNeedQuery,
    NextNeedResult,
    ReadUnit,
    next_needs,
    paired_comparison,
    random_perspective_directions,
    run_retrieval_loop,
    score_open_ledger_round2,
    score_open_ledger_smoke,
    tie_ranks_from_keys,
    token_schedule,
    unit_schedule,
)


def _make_synthetic_bank(n: int = 80, d: int = 32, seed: int = 7) -> tuple[CorpusBank, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    vecs = rng.standard_normal((n, d)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    late = rng.standard_normal((n, d)).astype(np.float32)
    late /= np.linalg.norm(late, axis=1, keepdims=True)
    keys = np.array([f"k{i:04d}" for i in range(n)])
    q = rng.standard_normal(d).astype(np.float32)
    q /= np.linalg.norm(q)
    return CorpusBank(vectors=vecs, tie_rank=tie_ranks_from_keys(keys), late_vectors=late), keys, q


class NextNeedUnitTests(unittest.TestCase):
    def test_zero_text_purity_all_latent_modes(self):
        bank, _, q = _make_synthetic_bank()
        persp = random_perspective_directions(q.shape[0], count=4, seed=11)
        reads = [
            ReadUnit(index=i, vector=bank.vectors[i], late_vector=bank.late_vectors[i], text=None, source=None, step=1)
            for i in range(6)
        ]
        for mode in sorted(LATENT_MODES):
            res = next_needs(
                "",
                reads,
                mode=mode,
                task_vector=q,
                max_queries=5,
                corpus_mean=bank.corpus_mean,
                perspective_vectors=persp,
                step=2,
            )
            self.assertFalse(res.meta["used_text"], f"{mode} must not access text")
            self.assertEqual(res.meta["llm_calls"], 0)
            self.assertGreaterEqual(len(res.queries), 1)
            self.assertLessEqual(len(res.queries), 5)
            for item in res.queries:
                self.assertIsNone(item.query_text)
                self.assertIsNotNone(item.vector)
                self.assertAlmostEqual(float(np.linalg.norm(item.vector)), 1.0, places=4)
                self.assertTrue(np.isfinite(item.vector).all())

    def test_empty_reads_and_near_zero_residual_fallback(self):
        bank, _, q = _make_synthetic_bank()
        for mode in ("latent_residual", "latent_bridge", "latent_orth_bridge", "latent_anchor_only", "latent_dual_bank"):
            res = next_needs("", [], mode=mode, task_vector=q, max_queries=5, corpus_mean=bank.corpus_mean)
            self.assertGreaterEqual(len(res.queries), 1)
            self.assertTrue(np.isfinite(res.queries[0].vector).all())

        # Exact collinearity: read_unit == q with alpha=1.0 produces zero residual -> must fall back cleanly.
        collinear = [ReadUnit(index=0, vector=q.copy(), step=1)]
        res = next_needs("", collinear, mode="latent_residual", task_vector=q, config={"alpha": 1.0, "k_cover": 1})
        self.assertTrue(res.meta["residual_fallbacks"] >= 1)
        self.assertAlmostEqual(float(np.dot(res.queries[0].vector, q)), 1.0, places=5)

    def test_wrong_dimension_and_missing_vector_refused(self):
        bank, _, q = _make_synthetic_bank(d=32)
        bad_dim = [ReadUnit(index=0, vector=np.ones(16, dtype=np.float32))]
        with self.assertRaises(ValueError):
            next_needs("", bad_dim, mode="latent_bridge", task_vector=q)
        missing = [ReadUnit(index=0, vector=None)]
        with self.assertRaises(ValueError):
            next_needs("", missing, mode="latent_bridge", task_vector=q)

    def test_row_permutation_invariance(self):
        bank, keys, q = _make_synthetic_bank(n=60, d=24, seed=19)
        perm = np.random.default_rng(99).permutation(len(keys))
        inv = np.argsort(perm)
        bank_p = CorpusBank(
            vectors=bank.vectors[perm],
            tie_rank=tie_ranks_from_keys(keys[perm]),
            late_vectors=bank.late_vectors[perm],
        )

        def run_one(b: CorpusBank) -> list[int]:
            def step_fn(step, reads, prev):
                if step == 1:
                    return next_needs("", [], mode="flat", task_vector=q)
                return next_needs("", reads, mode="latent_bridge", task_vector=q, max_queries=5, step=step)

            led = run_retrieval_loop(
                bank=b,
                step_fn=step_fn,
                read_unit_factory=lambda u, s: ReadUnit(
                    index=u, vector=b.vectors[u], step=s, tie_key=int(b.tie_rank[u])
                ),
                budget_units=20,
                steps=3,
            )
            return led.opened

        orig = run_one(bank)
        reordered = [int(perm[u]) for u in run_one(bank_p)]
        self.assertEqual(orig, reordered)
        self.assertEqual(len(orig), 20)
        self.assertEqual(len(set(orig)), 20)

        # Tied cosine scores must also break identically under row permutation via tie_key.
        v_same = bank.vectors[0].copy()
        ru_a = [
            ReadUnit(index=0, vector=v_same, step=1, tie_key=50),
            ReadUnit(index=1, vector=v_same, step=1, tie_key=10),
        ]
        ru_b = [
            ReadUnit(index=1, vector=v_same, step=1, tie_key=10),
            ReadUnit(index=0, vector=v_same, step=1, tie_key=50),
        ]
        ra = next_needs("", ru_a, mode="latent_bridge", task_vector=q, max_queries=5)
        rb = next_needs("", ru_b, mode="latent_bridge", task_vector=q, max_queries=5)
        self.assertEqual(ra.queries[2].anchor_indices, rb.queries[2].anchor_indices)
        # Strict dedup_cos: identical vectors should emit only 1 bridge anchor, not duplicate backfill.
        bridges = [x for x in ra.queries if x.kind == "latent_bridge"]
        self.assertEqual(len(bridges), 1)

    def test_split_flat_equals_one_shot_flat_units_and_tokens(self):
        bank, _, q = _make_synthetic_bank(n=60, d=24, seed=31)
        rng = np.random.default_rng(5)
        toks = rng.integers(80, 260, size=60)
        cost_fn = lambda u: (int(toks[u] * 4), int(toks[u] * 4), int(toks[u]))
        step_flat = lambda step, reads, prev: next_needs("", [], mode="flat", task_vector=q)
        factory = lambda u, s: ReadUnit(index=u, vector=bank.vectors[u], step=s)

        l1 = run_retrieval_loop(bank=bank, step_fn=step_flat, read_unit_factory=factory, budget_units=20, steps=1, cost_fn=cost_fn)
        l2 = run_retrieval_loop(bank=bank, step_fn=step_flat, read_unit_factory=factory, budget_units=20, steps=2, cost_fn=cost_fn)
        l3 = run_retrieval_loop(bank=bank, step_fn=step_flat, read_unit_factory=factory, budget_units=20, steps=3, cost_fn=cost_fn)
        self.assertEqual(l1.opened, l2.opened)
        self.assertEqual(l1.opened, l3.opened)
        self.assertEqual(l1.delivered_tokens, l2.delivered_tokens)

        # Token-budgeted split flat with carryover also matches 1-shot stop-at-cap prefix
        # up to exact carryover semantics (never exceeds 2048 tokens).
        t1 = run_retrieval_loop(bank=bank, step_fn=step_flat, read_unit_factory=factory, budget_units=None, budget_tokens=2048, steps=1, cost_fn=cost_fn)
        t2 = run_retrieval_loop(bank=bank, step_fn=step_flat, read_unit_factory=factory, budget_units=None, budget_tokens=2048, steps=2, cost_fn=cost_fn)
        self.assertLessEqual(t1.delivered_tokens, 2048)
        self.assertLessEqual(t2.delivered_tokens, 2048)
        self.assertEqual(t1.opened, t2.opened)

    def test_open_ledger_scores_only_opened_units(self):
        bank, _, q = _make_synthetic_bank(n=40, d=16, seed=3)
        step_flat = lambda step, reads, prev: next_needs("", [], mode="flat", task_vector=q)
        led = run_retrieval_loop(
            bank=bank,
            step_fn=step_flat,
            read_unit_factory=lambda u, s: ReadUnit(index=u, vector=bank.vectors[u], step=s),
            budget_units=6,
            steps=2,
        )
        unopened = next(i for i in range(40) if i not in set(led.opened))
        entry = {
            "id": "t1",
            "needs": [
                {"label": "found_need", "alternatives": [[led.opened[0], led.opened[3]]], "authority": False, "zero_overlap": False},
                {"label": "missed_need", "alternatives": [[led.opened[0], unopened]], "authority": True, "zero_overlap": True},
                {"label": "empty_alt_guard", "alternatives": [[]], "authority": False, "zero_overlap": False},
            ],
        }
        sc = score_open_ledger_round2(led, entry)
        self.assertFalse(sc["complete"])
        self.assertEqual(sc["hits"], 1)
        self.assertEqual(sc["step_new_hits"], [0, 1])  # led.opened[3] arrived in step 2!

    def test_step3_witness_recency_and_simple_modes(self):
        bank, _, q = _make_synthetic_bank(n=40, d=16, seed=9)
        prompts: list[str] = []

        def mock_llm(prompt: str, schema: dict) -> dict:
            prompts.append(prompt)
            return {
                "structured_output": {
                    "queries": [{"query": "bridging circular 2025", "need_type": "bridge_hop", "rationale": "hop"}]
                },
                "usage": {"input_tokens": 80, "output_tokens": 20},
                "live_cost_usd": 0.0005,
                "replayed_cost_usd": 0.0,
                "cached": False,
            }

        # 15 step-1 units + 15 step-2 units, max_witnesses=10 -> must include 5 step-1 + 5 step-2!
        reads = [ReadUnit(index=i, vector=bank.vectors[i], text=f"S1_TEXT_{i}", step=1) for i in range(15)] + [
            ReadUnit(index=15 + i, vector=bank.vectors[15 + i], text=f"S2_TEXT_{i}", step=2) for i in range(15)
        ]
        res = next_needs(
            "task",
            reads,
            mode="llm_followup_simple",
            task_vector=q,
            max_queries=1,
            llm_fn=mock_llm,
            step=3,
            config={"max_witnesses": 10},
        )
        self.assertEqual(len(res.queries), 1)
        self.assertEqual(res.meta["witnesses_shown"], 10)
        self.assertIn("S2_TEXT_0", prompts[-1])
        self.assertIn("S2_TEXT_4", prompts[-1])
        self.assertIn("S1_TEXT_0", prompts[-1])
        self.assertNotIn("S1_TEXT_5", prompts[-1])
        self.assertEqual(len(res.meta["witness_indices"]), 10)
        self.assertIn(15, res.meta["witness_indices"])

        # Matched no-witness control hides all excerpts
        res_nw = next_needs(
            "task",
            reads,
            mode="llm_followup_no_witness",
            task_vector=q,
            max_queries=1,
            llm_fn=mock_llm,
            step=2,
        )
        self.assertFalse(res_nw.meta["used_text"])
        self.assertEqual(res_nw.meta["witnesses_shown"], 0)
        self.assertNotIn("S1_TEXT_0", prompts[-1])
        self.assertNotIn("opened_excerpts", prompts[-1])

    def test_llm_mock_dedup_and_truncation(self):
        bank, _, q = _make_synthetic_bank(n=20, d=16, seed=5)
        seen_prompts = []

        def mock_llm(prompt: str, schema: dict) -> dict:
            seen_prompts.append(prompt)
            return {
                "structured_output": {
                    "queries": [
                        {"query": "original task", "need_type": "direct", "rationale": "dup should be filtered"},
                        {"query": "Orion Pictures founder", "need_type": "bridge_hop", "rationale": "hop 2"},
                        {"query": "Orion Pictures founder", "need_type": "bridge_hop", "rationale": "dup"},
                        {"query": "RBI withdrawal notice", "need_type": "authority_status", "rationale": "check status"},
                    ]
                },
                "usage": {"input_tokens": 100, "output_tokens": 40},
                "total_cost_usd": 0.001,
                "cached": False,
            }

        def mock_embed(texts):
            rng = np.random.default_rng(12)
            out = rng.standard_normal((len(texts), 16)).astype(np.float32)
            return out / np.linalg.norm(out, axis=1, keepdims=True)

        reads = [ReadUnit(index=i, vector=bank.vectors[i], text="A" * 1000, source=f"doc-{i}", step=1) for i in range(15)]
        res = next_needs(
            "original task",
            reads,
            mode="llm_followup",
            task_vector=q,
            max_queries=4,
            previous_queries=("original task",),
            embed_fn=mock_embed,
            llm_fn=mock_llm,
            step=2,
            config={"max_witnesses": 10, "max_chars_per_unit": 200},
        )
        self.assertTrue(res.meta["used_text"])
        self.assertEqual(res.meta["witnesses_shown"], 10)
        self.assertEqual(len(res.queries), 3)  # original + 2 unique non-duplicate follow-ups
        self.assertNotIn("W11", seen_prompts[0])
        self.assertIn("W10", seen_prompts[0])

    def test_e2e0_adapter_dispatch(self):
        bank, keys, q = _make_synthetic_bank(n=30, d=16, seed=13)

        class DummyLatentBank:
            rows = bank.vectors
            late = bank.late_vectors
            keys = np.arange(30)

        engine = NextNeedEngine.from_latent_bank(DummyLatentBank())
        res = engine.propose("test task", [0, 1, 2], mode="latent_bridge", task_vector=q, max_queries=5)
        cands = engine.rank_candidates(res.queries, exclude={0, 1, 2}, limit=5)
        self.assertEqual(len(cands), 5)
        self.assertTrue(set(cands).isdisjoint({0, 1, 2}))

        # Step >= 3 without step_by_index must fail loudly instead of defaulting to step 1.
        with self.assertRaises(ValueError):
            engine.propose("test task", [0, 1, 2], mode="latent_bridge", task_vector=q, step=3)

        # BM25-only dispatch works with embed_fn=None.
        from lexical import TOKEN, words

        bm25 = BM25Index([f"document text alpha token{i}" for i in range(30)], TOKEN, words)
        eng_lex = NextNeedEngine.from_latent_bank(DummyLatentBank(), bm25=bm25)
        q_lex = [NextNeedQuery(1, "bm25_q", "alpha token7", None)]
        lex_cands = eng_lex.rank_candidates(q_lex, exclude={0}, limit=5, retrieval_mode="bm25")
        self.assertEqual(len(lex_cands), 5)
        self.assertEqual(lex_cands[0], 7)

    def test_smoke_s1_flat_dense_exact_parity(self):
        """Verify our OpenLedger scorer reproduces published Round-2 S1 flat_dense to the integer."""
        import smoke
        import score_round2 as r2
        import reader as reader_mod

        smoke.np = np
        s1_path = Path("C:/Users/devan/lsr_atlas_data/reader/round2/s1-6b57d7ad3b24ab8867936415d55b2bc763f518337a983f740d323fcc130a013b.json")
        if not s1_path.exists():
            self.skipTest("S1 reference receipt absent")
        s1 = smoke.read_json(s1_path)
        tokenizer = reader_mod.load_tokenizer()
        for name in smoke.PANELS:
            panel, vectors, queries, _, _, entries, keys = r2.load_panel(name)
            ev = r2.EvidenceEvaluator(panel, tokenizer)
            bank = CorpusBank(vectors=vectors, tie_rank=tie_ranks_from_keys(keys))
            rows_20, rows_tok = [], []
            for entry in entries:
                q = queries[entry["index"]]
                sf = lambda s, r, p, q=q: next_needs("", [], mode="flat", task_vector=q)
                fac = lambda u, s: ReadUnit(index=u, vector=vectors[u], step=s)
                led20 = run_retrieval_loop(bank=bank, step_fn=sf, read_unit_factory=fac, budget_units=20, steps=1, cost_fn=ev.cost)
                led_tok = run_retrieval_loop(bank=bank, step_fn=sf, read_unit_factory=fac, budget_units=None, budget_tokens=2048, steps=1, cost_fn=ev.cost)
                rows_20.append(score_open_ledger_round2(led20, entry))
                rows_tok.append(score_open_ledger_round2(led_tok, entry))
            s1_20 = s1["by_corpus"][name]["flat_dense"]["summary"]["20"]
            s1_tok = s1["by_corpus"][name]["flat_dense"]["summary"]["equal_tokens"]
            self.assertEqual(sum(r["complete"] for r in rows_20), s1_20["complete"], f"{name} @20 complete mismatch")
            self.assertEqual(sum(r["hits"] for r in rows_20), s1_20["hits"], f"{name} @20 hits mismatch")
            self.assertEqual(sum(r["delivered_tokens"] for r in rows_20), s1_20["delivered_tokens"], f"{name} @20 tokens mismatch")
            self.assertEqual(sum(r["complete"] for r in rows_tok), s1_tok["complete"], f"{name} @2048tok complete mismatch")
            self.assertEqual(sum(r["hits"] for r in rows_tok), s1_tok["hits"], f"{name} @2048tok hits mismatch")
            self.assertEqual(sum(r["delivered_tokens"] for r in rows_tok), s1_tok["delivered_tokens"], f"{name} @2048tok tokens mismatch")


if __name__ == "__main__":
    unittest.main()
