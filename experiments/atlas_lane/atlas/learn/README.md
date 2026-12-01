# `A/atlas/learn/` — Atlas Map-Improvement Engine

**Result first (Arm 1 — zero SGD, `0.0 GPU-h`, `0` training tokens, `0` raw text bytes read):**
Fitting closed-form Weight-Space Programming (WSP) components over strictly loop-logged supervision from Iteration 1 (`43` canonical tasks, `33` supervised across `icici`, `rfc`, `musique`, `dolphin`; zero-leakage verified across `task_fold`, `doc_cluster_fold`, and cross-family `loco_fold`) yields:
- **Arm 1(a) Query-to-Region Projection (`contrastive_ridge`, `bge_isolated`, `n=29`):** improves full-Atlas fine-centroid `MRR` from **`0.6819 -> 0.7825` (`+0.1005`)** on `task_fold`, **`0.6819 -> 0.6943` (`+0.0124`, `R@5 +0.0057`)** on unseen document clusters (`doc_cluster_fold` with strict `doc_cluster_id` inner CV), and **`0.6819 -> 0.7196` (`+0.0377`, `R@3 +0.0489`, `R@5 +0.0115`)** on unseen corpus families (`loco_fold`), beating `identity`, `random_orthogonal`, `shuffled_procrustes`, and `shuffled_ridge`.
- **Arm 1(b) Region Usefulness Scorer (`shrinkage_lda` / `within_task_ridge` stacked with OOF Arm 1a, `n=33`):** improves candidate region ranking from Atlas baseline **`R@3=0.5846 / R@5=0.6680 / MRR=0.8371 / NDCG@5=0.6973 / Hard-Neg Beat=0.742`** to **`R@3=0.6225–0.6326 / R@5=0.7195–0.7339 / MRR=0.9141 (+0.0770, p=0.0156) / NDCG@5=0.7559 (+0.0585) / Hard-Neg Beat=0.871 (+0.129)`** with **`0` paired `R@3` losses (`4/29/0`–`5/28/0`)**, beats baseline on `doc_cluster_fold` (`MRR: 0.8371 -> 0.8914`, `NDCG@5: 0.6973 -> 0.7505`; `shrinkage_lda` `p=0.0129`), and beats baseline on every metric on unseen-family `loco_fold` (`NDCG@5: 0.6973 -> 0.7174`). Shuffled-label (`MRR=0.3914`) and random-weight (`MRR=0.2005`) controls collapse.
- **Arm 1(c) Corpus-Native Term Selector (`lda_mmr` / `ridge_mmr`, `n=30/33`, unigram-free, exact MMR serving path):** raises `"search with these terms"` quality from heuristic baseline **`P@8=0.2708 / NDCG@8=0.4208 / Novel P@8=0.2672 / Follow-up Query R@8=0.5800`** to **`lda_mmr`: `P@8=0.4458 / NDCG@8=0.6496 (+0.2288, p=0.0009) / Novel P@8=0.4009 / Follow-up Query R@8=0.7847` (`W/T/L=23/2/5`)**, generalizing across both `doc_cluster_fold` (`ridge_mmr` `+0.1880`, `p=0.0081`, `22/1/7`) and unseen corpus families `loco_fold` (`lda_mmr` `+0.0692`, `ridge_pure` `+0.1095`, `p=0.0241`).
- **Runtime overhead & verification:** `2.3 ms` on `rfc_g0` and `32.7 ms` on `dolphin_alex` (5,011 docs), strictly `bytes_read_from_text == 0`, preserving all `authority_witnesses`, `withdrawn_nearby`, and `version_pin` custody guarantees. Current promoted weights: `weights_sha256=7638329a94a42365` (`FREEZE.json` `sha256=ed2dfc7e5bec8732`).

**Arm 2 (Training):** PLAN AND CODE ONLY (`0.0 GPU-h` spent). See [`TRAIN_PLAN.md`](TRAIN_PLAN.md) and [`READY_FOR_REVIEW`](READY_FOR_REVIEW).

---

## Files in `A/atlas/learn/`

| File | Purpose |
|---|---|
| `features.py` | Strictly zero-raw-text-read region features (39-d), corpus-wide envelope IDF + latent term prototypes `v_lat(term)` (25-d), and unigram-free candidate term extraction. |
| `dataset.py` | Loop supervision builder for both Iteration-1 (`e2e0/live.py`) and Iteration-2+ (`e2e0/iteration2.py`) logs; exact pinpoint unit-to-region alignment; punctuation-twin merging; verified zero-leakage `task_fold`, `doc_cluster_fold`, `loco_fold`. |
| `wsp.py` | Arm 1 closed-form solvers (exact subspace-reduced Regularized Orthogonal Procrustes, Woodbury Residual/Contrastive Ridge, within-task centered Ridge, Shrinkage LDA, MMR dedup) + strict non-tie ranking metrics + controls. |
| `eval_offline.py` | Frozen offline evaluator (`prepare` writes `FREEZE.json` with SHA-256 hashes; `run` verifies freeze and scores Arms 1a/1b/1c + controls across all splits). |
| `apply.py` | Drop-in `MapImprover` runtime interface for the integrator (`A/e2e0/` & `A/atlas/interpret/`), SHA-256 weight verification, snapshot pin checks, `bytes_read_from_text == 0` guard, safe identity fallback for unseen encoders. |
| `loop.py` | Continuous after-every-iteration refit loop: ingests newest logs, runs zero-leakage CV auto-gating, refits promoted WSP weights, atomically writes `.npz` + `map_config.json` + appends `history.jsonl`. |
| `map_config.json` | Current promoted Arm 1 WSP config ready for integrator handoff. |
| `FREEZE.json` | SHA-256 freeze receipt for the scored Arm 1 offline evaluation. |
| `train_common.py`, `train_distill_selector.py`, `train_encoder_adapter.py` | Arm 2 training code (PLAN & CODE ONLY — gated behind `--confirm-approved-by-review`, `PriorScreen` leakage guard, `StudyBudgetLedger` <= 1.0 GPU-h cap, `thermal_pace`, atomic SHA-256 checkpoints, step-0 WSP parity check). |
| `TRAIN_PLAN.md`, `READY_FOR_REVIEW` | Arm 2 training specification (coordinated against `A/atlas/interpret/` text rendering) and review readiness gate. |
| `REPORT.md` | Full Arm 1 offline results, controls, per-family breakdowns, honest limits, and integrator handoff notes. |
| `test_learn.py` | CPU-only unit & integration test suite (`0.0 GPU-h`). |
| `BOARD_CANDIDATES.json` | Curated blackboard evidence candidates for scout ingestion (never calls write MCP tools directly). |

Large datasets, model weight packs, offline result JSONs, and loop history live under `C:/Users/devan/lsr_atlas_data/atlas_learn/`.

---

## Integrator Drop-In Usage (`A/e2e0/` / `A/atlas/interpret/`)

```python
from experiments.atlas_lane.atlas.interpret.records import extract_bundle_from_multi
from experiments.atlas_lane.atlas.learn.apply import MapImprover

improver = MapImprover.from_config(
    "experiments/atlas_lane/atlas/learn/map_config.json"
)

# 1. Request wider candidate pool from Atlas (0 raw text reads) and rerank with Arm 1(a)+1(b):
raw_multi = atlas.map_many(phrasings, k_regions=16, summarizer="none")
multi = improver.improve_multi(atlas, raw_multi, task=question, k_regions=6, max_terms=8)

# 2. Build clean interpreter RegionEvidenceBundle and apply Arm 1(c) corpus-native terms:
bundle = extract_bundle_from_multi(multi, task=question, atlas=atlas, max_regions=5)
bundle = improver.improve_bundle(atlas, bundle, multi=multi, max_terms=8)
```

---

## Continuous Loop Command (Run After Every Iteration)

```powershell
$env:PYTHONPATH="C:\Users\devan\Projects\Latent-Space-Reasoning-rr"
$env:OMP_NUM_THREADS="4"; $env:MKL_NUM_THREADS="4"
$env:OPENBLAS_NUM_THREADS="4"; $env:NUMEXPR_NUM_THREADS="4"

# Ingest newest e2e0 logs, CV-gate Arm 1 WSP components, refit & emit map_config.json:
python -m experiments.atlas_lane.atlas.learn.loop `
  --log-roots C:\Users\devan\lsr_atlas_data\e2e0 `
  --out-config C:\Users\devan\Projects\Latent-Space-Reasoning-rr\experiments\atlas_lane\atlas\learn\map_config.json

# Frozen offline benchmark (prepare -> run):
python -m experiments.atlas_lane.atlas.learn.eval_offline prepare --dataset-dir C:\Users\devan\lsr_atlas_data\atlas_learn\datasets\v2
python -m experiments.atlas_lane.atlas.learn.eval_offline run --out C:\Users\devan\lsr_atlas_data\atlas_learn\eval_offline_result_v2.json

# CPU-only unit & synthetic Arm 2 tests (0.0 GPU-h):
pytest -v --rootdir=C:\Users\devan\Projects\Latent-Space-Reasoning-rr `
  C:\Users\devan\Projects\Latent-Space-Reasoning-rr\experiments\atlas_lane\atlas\learn\test_learn.py
```
