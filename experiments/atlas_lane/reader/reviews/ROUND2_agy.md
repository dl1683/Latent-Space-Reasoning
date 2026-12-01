# Adversarial Training Review — Round 2 (`agy`) — Atlas Reader

**Reviewer:** Antigravity (`agy`)  
**Target worktree:** `C:/Users/devan/Projects/Latent-Space-Reasoning-rr` (`research-review` at `HEAD e14c7fb49460033e943b38af7fb53f546f064a43`, including uncommitted Round 2 Atlas Reader code, manifests, label files, and receipts in `experiments/atlas_lane/reader/` and `C:/Users/devan/lsr_atlas_data/reader/round2/`)  
**Peer & prior evidence consumed:** `git log origin/research-review --since="3 days ago"` through `e14c7fb4` (including `1eabba69` mid-layer relation attribution review and `e22fbf77` frozen-byte restoration), GitHub issue #6 comments through `2026-12-01T10:11:45Z`, `DESIGN_PROGRAM.md`, `OWNER_IDEAS.md`, `PEERS.md`, `READER_DECISION_REVIEW.md`, `RELATION_BINDING_BEFORE_PROPAGATION.md`, `GOAL.md`, `docs/LATENT_WORLD_SYSTEM_DESIGN.md`, `docs/LATENT_COVERAGE_CERTIFICATES.md`, `docs/FAILURES.md`, `docs/RESULTS.md`, `joint_corpus_v0`, `joint_prose_v1`, Sutra `f2_hybrid_memory` & `f3_pretrained_codec` reports, and curated Sutra blackboard `42f4aec6` (queried read-only via `bb_list`, `bb_search`, `bb_synthesis`).  
**Scope & custody:** Strictly read-only code, data, freeze, gradient, and receipt audit. Only this review file (`experiments/atlas_lane/reader/reviews/ROUND2_agy.md`) was written. Zero other files modified, zero commits, zero GPU runs launched, zero `confirm`/`holdout`/`sealed` paths opened. Training budget ledger (`astra/training/budget.json` and `experiments/atlas_lane/training/LEDGER.md`) independently verified at **0.0 s / 0.0 GPU-h charged (14,400 s remaining, 0 attempts)**.

---

## 0. Executive Verdict (Result First)

**`VERDICT: BLOCKED` — Do NOT authorize SGD training on the current Round 2 Atlas Reader (`0.0 GPU-h` spent; `READY_FOR_REVIEW` itself reports `TRAINING_READY: NO`).**

Fix Round 2 made real engineering progress — it closed **3 of 8** Round 1 Antigravity blockers completely (witness binding `B1`, residual L14 gradient flow `B3`, zero-BM25 tie pollution `B5`, and aligned fidelity measurement `B6` — 4 of 8 if counting `B1` and `B6` cleanly), stabilized Windows freeze verification across all four Round 2 manifests (`S0`, `S1`, `WSP`, `WSP retry` all verified `OK`), replaced literal proxy labels with source-byte-verified OR-of-sufficient-sets, and executed the zero-SGD S0/S1/WSP pipeline cleanly.

**Crucially, fixing the Round 1 instrumentation exposed why this architecture fails:**
- **Zero-SGD WSP failed `0/7` frozen gates (`wsp-44e4f72a...json`):** `WSP joint` scored **`28/72`** complete tasks at `U = 100` (**`0W / 10L`, net `−10`** vs `flat_dense 38/72`; **`−9`** vs `dense_bm25_rrf 37/72`; **`−3`** vs `centroid 31/72`; **`−2`** vs norm-matched `random 30/72`; **`+1` (`4W/3L`)** vs matched `independent 27/72`), rescued **`0`** needs outside the control union while losing **`37`**, lost **`9` distinct authority needs** (`31` total arm-need losses), and failed `BF16/FP32` precision (`top100_overlap = 93 / 93 / 95`, `max_logit_delta = 1.37`). At `2,048` delivered tokens, `WSP joint` and `WSP independent` tied at **`17/72`** vs `dense_bm25_rrf 24/72` and `unit_max_witness 25/72`.
- **Identity-loss diagnosis confirmed & traced to root math:** On **`58/96` (`60.4%`)** sampled regions (`24/32 = 75.0%` on ICICI), a **wrong witness** gets higher final-slot cosine to the true text than the **true witness** (median `0.8698 vs 0.8736` Dolphin, `0.8682 vs 0.8669` MuSiQue, `0.9291 vs 0.9313` ICICI). Direct inspection of `wsp-coefficients-52d8dbb7....npz` shows why: underdetermined closed-form ridge fits (`512 < 768` for bridges; `324 < 1,024` for heads) produce **bias-dominated collapses** (`carrier`: `||Wx|| = 0.428` vs `||b|| = 0.720`, off-diagonal pairwise cos **`0.863`**; `mid`: `||Wx|| = 86.25` vs `||b|| = 150.35`, pairwise cos **`0.822`** vs raw Nomic `0.495`).
- **Seven BLOCKING issues** now bar any SGD launch — led by a **newly uncovered optimizer-scale trap (`B1`)** showing that `train.py`'s `AdamW(lr=3e-4, 128 steps)` can change `mid.weight` (`||W||_F = 2,432.1`, `RMS = 2.7425`, `max = 165.33`) by **at most `1.40%`** and `mid.bias` (`||b|| = 150.35`, `RMS = 4.6984`) by **at most `0.82%`** — mathematically preventing `wsp_joint` from repairing the identity-collapsed L14 bridge while permanently trapping `random_joint`/`random_independent` inside norm-`~86` un-unlearnable Gaussian noise (contaminated with copied WSP biases!). Combined with the **`r2_cohort.py:286-288` guaranteed `FileNotFoundError` crash (`B3`)**, severe **`atlas()` Voronoi & `64%` witness-invisibility mismatch (`B2`)**, **flat-control-blind SGD promotion gates (`B4`)**, **live `partner_probe` rank sign-inversion bug (`B5`)**, **`NearIndex` screening hole (`B6`)**, and **cohort/resume/deadline custody bugs (`B7`)**, the proposed 4-arm SGD run is neither runnable nor scientifically informative.

---

## 1. Question (a): Round 1 Blocker Disposition Audit

### 1.1 Antigravity Round 1 Blockers (`ROUND1_agy.md` B1–B8)

| R1 ID | Original Blocker | Claimed (`FIX_ROUND2.md`) | Verified R2 Status | Direct Audit Evidence |
|---|---|---|---|---|
| **B1** | Joint witnesses mathematically unbound ($S_R \times S_R$ symmetry, `0.0` derangement delta in BF16) | Closed | **CLOSED** *(minor NaN guard gap → NB2)* | `r2_contract.py:110-116` binds `normalize(0.5*c + 0.5*w)` into 1 slot before attention. `s0-4384d332...json` verified `witness_derangement_max = 2.8672` (`1.30–1.57` on fitted WSP), `perm_max = 0.0`, `independent_remote_max = 0.0`, `28/28` traced SDPA layers with `attention_mask=None`. |
| **B2** | No SGD executable exists; D2-v4 S0/S1/WSP unrun | Closed | **PARTIALLY CLOSED → STILL BLOCKING (`B3`, `B2`)** | S0 (`4384d332`, PASS), S1 (`6b57d7ad`, PASS), and WSP (`44e4f72a`, **FAIL 0/7 gates**) ran, and `train.py`/`r2_cohort.py` were authored. However: (i) `r2_cohort.py:286-288` crashes with `FileNotFoundError` on all three freeze commands; (ii) `wsp_round2.py:227` remains broken (`NameError: unit_order`, only monkey-patched in `wsp_round2_retry.py:25`) while `train.py:20` imports `wsp_round2`; (iii) WSP failed, TRAIN has `50 < 60` tasks, and fresh dev is unadjudicated. |
| **B3** | L14 overwrite severs direct `B_in` gradients (`72,000×` attenuation) | Closed | **CLOSED** *(replaced by new 200× scale-trap → `B1`)* | `r2_contract.py:153-160` injects `hidden + residual`; `wsp_round2.py:73` fits `mid` to `contextual - baseline`. Directly verified `max_grad_diff = 0.000e+00` between `recompute=True` and `recompute=False` in FP32 and BF16 (`joint` & `independent`), with finite `carrier` grad norm `11.3–12.1` vs `mid` `0.33–0.39`. |
| **B4** | `region_order` + skewed K-means imposes `-11/72` ceiling handicap | Closed | **PARTIALLY CLOSED → STILL BLOCKING (`B2`, `B4`)** | `score_round2.py:61-68` moved to `unit_order` (`dense + 0.05 * clip(z, -3, 3)`), verified `alpha=0` replays `flat_dense`, lifting `unit_max_witness` from `31/72` to `36/72`. Still broken because: (i) `±0.15` z-score swing is `2.5×–3.5×` Nomic's `r1–r100` spread (`0.085` Dolphin, `0.119` ICICI), turning noisy logits into `-10/72` damage; (ii) `oracle_region` caps at `54/72` (`alpha=0.05`) / `56/72` (`alpha=1.0`, 6 ICICI tasks spanning `162–736` units); (iii) `64.0%` (`110/172`) of SMOKE needs are never region witnesses. |
| **B5** | Zero-BM25 tie pollution in `bm25`, `union`, `rrf` | Closed | **CLOSED** | `score_round2.py:28-50` hashes unit IDs (`sha256`), filters `lexical[b] > 0` before `union` and `rrf`, and runs reverse-row permutation replay on all 72 tasks in S1 (`score_round2.py:219-221`). |
| **B6** | `fidelity()` reads unscored slot with colliding RoPE and 128-token cap | Closed | **CLOSED** | `wsp_round2.py:126-183, 346-365` measures the exact scored slot, places background options/SEP at non-colliding RoPE (`expanded_text_frame`), aligns `max_length=254` (+2 special), and samples 32 full-atlas regions/corpus (`96` total, `48` positive) with wrong-witness control. Fixing B6 directly exposed the `58/96` identity collapse. |
| **B7** | Train overfitting, broken attribution, missing val split, budget & non-sharp kill criteria | Closed | **OPEN → STILL BLOCKING (`B1`, `B2`, `B4`, `B5`)** | Added 4th `independent` SGD arm, `weight_decay=0.01`, `1,800 s × 4` budget, and sharper WSP gates. Still critically open: (i) TRAIN shrank to `50` MuSiQue-only tasks (`324` labeled rows vs `1.58M` params, `{0,1}` MSE, `< 60` floor) with Voronoi distortion (`B2`); (ii) `norm_matched` leaks WSP biases and freezes `random_*` inside norm-2432 noise (`B1`); (iii) `choose_checkpoints` averages 4 heterogeneous arms, and `smoke_decision`/`dev_decision` omit ALL flat controls (`B4`); (iv) `partner_probe` rank gate has a live sign-inversion bug (`B5`); (v) fresh dev is unadjudicated (`B2`). |
| **B8** | WSP freeze omits `reader.py` and never verifies `S0_FREEZE` | Closed | **PARTIALLY CLOSED → RE-OPENED IN `r2_cohort.py` (`B7`)** | S0→S1→WSP recursive verification (`r2_contract.py:57-81`) works cleanly (all 4 Round 2 manifests verified `OK` on checkout). However, `r2_cohort.py:25-27, 73` (`closure()`) omits `wsp_round2.py` and `wsp_round2_retry.py` despite importing `wsp_round2_retry`, and `cohort` omits `dev["bank_sha256"]` and `steps`. |

### 1.2 Cross-Check of Codex (B1–B9) & Opus (B1–B6) Round 1 Blockers

- **Closed:** Codex B1 (Windows CRLF freeze integrity for S0/S1/WSP — `.gitattributes` `* -text`, all 4 Round 2 freezes pass `c.verify`), Codex B5 (zero-BM25 ties + permutation replay), Codex B6 (SDPA/RoPE trace on production path + FP32 numeric canonicalization + BF16/FP32 check), Opus B2/B3 (matched unit-lift controls + 4th `independent` SGD arm added).
- **Still open or regressed:**
  - **Codex B2 / Opus B1 (reviewable executable):** `train.py` + `r2_cohort.py` exist, but `r2_cohort.py:286-288` crashes before creating any manifest (`B3`), `train.py:230` has a Windows resume-path key bug (`B7`), and `train.py` has unmeasured full-scale backward/resume parity.
  - **Codex B3 / Opus B5 (near-duplicate audit):** Exhaustive independent `FixedNearIndex` check verified **`0` actual cross-world or SMOKE near-duplicate leaks** in `family_train_v2.json` and `family_dev_candidate_v2.json` (`512/512` unique fit pairs). However, `NearIndex.match()` (`round2_data.py:61-76`) has a reproduced early-return bug (`B6`) that fails whenever an intra-owner match sorts before a cross-split match.
  - **Codex B4 (label correctness):** Much improved (adjudicated OR-of-sufficient-sets over 72 SMOKE tasks, 182 needs, 261 byte-verified spans; 96 TRAIN candidates audited), but Dolphin `alex/057` erased standing `fact 299` (leaving `0/55` Dolphin zero-overlap needs, `NB1`), `10/72` SMOKE tasks (`6/24` MuSiQue) are uncompletable (`oracle = 62/72`), and `r2_cohort.py:200` drops OR-of-sufficient-sets on fresh dev (`B4`).
  - **Codex B7/B9 / Opus B4 (causal attribution & sharp kill criteria):** `partner_probe` rank bug (`B5`), `smoke_decision`/`dev_decision` omitting flat controls (`B4`), 4-arm average checkpoint selector (`B4`), and 6-control union gate (`B4`).
  - **Codex B8 (executable budget enforcement):** `train.py:43-89` refuses unreserved direct entry before CUDA, but still has the `< 360 s` feasibility-past-deadline bug (`train.py:88, 256`), hardcoded `c.EPOCH = "aof (2026-11-30)"` (`r2_contract.py:18`), and missing Atlas approval/JobObject adapter in `training_budget.py:165-180` / `gpu_queue.py:730-734, 762` (`B7`).
  - **Opus B6 (atlas scale match):** Region counts match nominally (`314 / 336 / 1,275`), but `r2_model.py:58-65` achieves them via 1-step insertion-order Voronoi over tiny `2.0`-median-unit clusters of full paragraphs (`94.1%` pos-is-witness vs `36.0%` on SMOKE, `B2`).

---

## 2. Detailed Issue Inventory (Round 2: BLOCKING vs NON-BLOCKING)

### B1 · BLOCKING · Optimizer scale trap (`mid` RMS `2.74–4.70` vs `lr = 3e-4`) + WSP bias leakage into `random_*` + bias-dominated ridge identity collapse

- **Locations:** `wsp_round2.py:41-50, 63-74, 120-123`; `train.py:219-224`; `wsp-coefficients-52d8dbb7....npz`.
- **Direct quantitative verification on saved Round 2 coefficients & `train-0_units`:**

| Tensor (`joint` WSP init) | Shape | Frobenius / L2 Norm | Entry RMS | Max `\|val\|` | Max 128-step AdamW move (`128 × 3e-4 = 0.0384`) / RMS |
|---|---|---:|---:|---:|---:|
| `carrier.weight` | `(1024, 768)` | `11.994` | `0.0135` | `0.170` | **`283.92%`** |
| `carrier.bias` | `(1024,)` | `0.720` | `0.0225` | `0.252` | **`170.65%`** |
| **`mid.weight`** | **`(1024, 768)`** | **`2,432.088`** | **`2.7425`** | **`165.334`** | **`1.40%` (FROZEN!)** |
| **`mid.bias`** | **`(1024,)`** | **`150.349`** | **`4.6984`** | **`91.148`** | **`0.82%` (FROZEN!)** |
| `head.weight` | `(1, 1024)` | `1.712` | `0.0535` | `0.183` | `71.78%` |
| `head.bias` | `(1,)` | `1.153` | `1.1527` | `1.153` | `3.33%` |

- **Four verified consequences:**
  1. **Why WSP collapsed on identity (`58/96` wrong > right; `24/32` on ICICI):** Fitting `768 → 1024` bridges on `512` passages (`N < D`) and `1024 → 1` heads on `324` labeled rows (`98` pos + `226` neg across 50 tasks, `N << D`) with `RIDGE = 0.1` creates bias-dominated outputs (`carrier`: `||Wx|| = 0.4276` vs `||b|| = 0.7201`, ratio `0.594`; `mid`: `||Wx|| = 86.25` vs `||b|| = 150.35`, ratio `0.574`), collapsing off-diagonal pairwise cosines from `0.4953` (raw Nomic) to **`0.8632` (`carrier`)** and **`0.8215` (`mid`)**.
  2. **Why `wsp_joint` SGD cannot fix identity loss in `train.py`:** Under `AdamW(lr = 3e-4, weight_decay = 0.01)` for `128` steps, `mid.weight` can move by at most **`1.40%`** of its RMS and `mid.bias` by at most **`0.82%`**. The Layer-14 residual (`||mid(u)|| ~ 170`) is effectively frozen in its collapsed ridge solution for the entire run, swamping any updates learned in `carrier`!
  3. **Why `random_joint` and `random_independent` are simultaneously contaminated AND sabotaged (`wsp_round2.py:48-49`, `train.py:223`):** Verified `random_carrier.bias == joint_carrier.bias` (`True`) and `random_mid.bias == joint_mid.bias` (`True`) — `norm_matched` copies WSP's fitted biases verbatim (leaking the WSP mean + supervised head intercept into the "random" arm!) while initializing `random`'s `mid.weight` to a random Gaussian matrix of Frobenius norm **`2,432.1`** (`RMS = 2.7425`), injecting `||Wx|| ~ 86` of random noise straight into Layer 14 that `AdamW(lr=3e-4)` can reduce by at most `1.40%` in 128 steps! This breaks the WSP-vs-random attribution completely.
  4. **BF16 precision instability:** Injecting `max = 165.3` / `L2 ~ 170` residuals at Layer 14 in BF16 (7 mantissa bits → `~1.3` ULP at magnitude `165`) explains the failed precision gate (`top100_overlap = 93 / 93 / 95`, `max_logit_delta = 1.37` on MuSiQue).
- **Exact fix:**
  - Remove the unnormalized norm-2432 Layer-14 residual `mid` (test a single Layer-0 projector first — e.g. `concat([centroid, witness]) ∈ R^1536 → R^1024` MLP/linear scaled to Laya's input-embedding RMS `~0.02`, or if keeping an L14 adapter, zero-initialize its output projection behind a `LayerNorm` with per-parameter-group learning rates matched to parameter RMS).
  - Never copy WSP biases into random-init arms: initialize `random_*` biases to `0` and weights to standard Xavier/embedding-RMS scale independent of WSP coefficients.
  - For any closed-form bridge fit, require `N >= 4 * D` (`>= 3,072` passages for `D = 768`), cross-validated ridge penalty on a held-out lexical/L14 split, and separate non-degenerate head supervision (`N >> 1,024` or low-rank/bottleneck head).

### B2 · BLOCKING · Severe TRAIN/DEV vs SMOKE structural & witness-visibility mismatch (`atlas()` Voronoi anchor artifact + 64% witness invisibility + under-sized MuSiQue-only TRAIN + unadjudicated dev)

- **Locations:** `r2_model.py:58-75`; `round2_data.py:124-232`; `train.py:96-102`; `READY_FOR_REVIEW:3, 15-16`.
- **Direct quantitative verification:**

| Split / World | Units | Regions | Cluster Size (med / max) | Words / Unit (med) | Positive is Voronoi Seed | Distractor is Voronoi Seed | Positive is Region Witness |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train-0` (MuSiQue, 16 tasks) | 942 | 314 | `2.0 / 31` | `61.0` | `20/32` (`62.5%`) | `56/92` (`60.9%`) | `29/32` (`90.6%`) |
| `train-1` (MuSiQue, 18/19 tasks) | 1,025 | 336 | `2.0 / 34` | `59.0` | `27/38` (`71.1%`) | `79/104` (`76.0%`) | `36/38` (`94.7%`) |
| `train-2` (MuSiQue, 16 tasks) | 3,831 | 1,275 | `2.0 / 44` | `58.0` | **`32/32` (`100.0%`)** | **`87/87` (`100.0%`)** | **`31/32` (`96.9%`)** |
| `dev-2` (MuSiQue, 32 tasks) | 3,840 | 1,275 | `~2.0` | `~58` | **`64/64` (`100.0%`)** | **`479/479` (`100.0%`)** | — |
| **SMOKE `dolphin_alex`** | **5,011** | **314** | **`12.0 / 81`** | **`72.0`** | K-means | K-means | **`17/52` (`32.7%`)** |
| **SMOKE `musique_eval80`** | **5,374** | **336** | **`6.0 / 114`** | **`19.0`** | K-means | K-means | **`23/42` (`54.8%`)** |
| **SMOKE `icici_rehearsal`** | **20,391** | **1,275** | **`6.0 / 342`** | **`4.0`** | K-means | K-means | **`22/78` (`28.2%`)** |

- **Verified defects:**
  1. `r2_model.py:62` (`assign = np.concatenate((np.arange(slots), (vectors[slots:] @ vectors[:slots].T).argmax(1)))`) does **not** run K-means — it pins the first `slots` units in insertion order as dedicated 1-step Voronoi anchors. Because `round2_data.py:208-227` inserts all 32 labeled tasks' paragraphs first, **`100%` of `train-2` and `dev-2` positives and distractors are their own Voronoi anchors** in `2.0`-median-unit regions of `58–61`-word full Wikipedia paragraphs, and **`94.1%` (`96/102`)** of TRAIN positives ARE their region's max-dense witness.
  2. On SMOKE, **`64.0%` (`110/172`)** of localizable needs (`71.8%` ICICI, `67.3%` Dolphin) are **NOT** selected as their region's max-dense witness — they are buried inside `6–342`-unit K-means clusters of short sentences (`4.0` median words on ICICI — **`15×` shorter** than TRAIN!). Thus TRAIN never trains the Reader on the actual SMOKE problem, AND the single-witness region abstraction literally hides `64%` of SMOKE's target evidence from the witness slot.
  3. **Hard prerequisite blocks already unmet:** Only **`50`** usable TRAIN tasks survive `supervision()` (`16/18/16`; `2hop__131206_54954` dropped on `train-1` because none of its distractors won a region witness), failing `train.py:97`'s own `>= 60` floor; TRAIN is MuSiQue-only (zero dialogue/policy examples); and **no independently adjudicated fresh-dev JSON exists** (`train.py:99-102`).
- **Exact fix:**
  - Replace `r2_model.py:58-65` (`atlas()`) with the **exact same `MiniBatchKMeans` sentence-level clustering** (`~16` units/region, shuffled unit order before clustering) over full-size (`5k–20k`-unit) multi-domain TRAIN and fresh-dev worlds (`>= 128` audited TRAIN tasks and `>= 36` independently double-adjudicated fresh-dev tasks across dialogue, multi-hop QA, and regulatory/document-policy text), OR change the Reader's input contract from single-witness K-means regions to **unit-level candidate scoring (top-`K` flat units + macro context)** so the `64%` non-witness SMOKE needs are actually visible to the Reader.

### B3 · BLOCKING · Guaranteed `FileNotFoundError` on all three `r2_cohort.py` freeze commands + unfixed `NameError` in `wsp_round2.py`

- **Locations:** `r2_cohort.py:286-288`; `bench/schema.py:32-38`; `wsp_round2.py:227`; `train.py:20`.
- **Verified bugs:**
  1. `r2_cohort.py:286-288` calls `checked(args.manifest)` before dispatching to `freeze-dev`, `freeze-train`, or `freeze-comparison`. `schema.checked()` calls `path.resolve(strict=True)` (`schema.py:35`), which **unconditionally raises `FileNotFoundError`** when `args.manifest` is the new output file to be created with `"x"` (reproduced directly in-memory). None of the three SGD cohort freeze commands can execute!
  2. `wsp_round2.py:227` calls unqualified `unit_order(...)` instead of `ev.unit_order(...)`, which crashed WSP attempt 1 after `153.6 s` (`NameError: name 'unit_order' is not defined`). Only `wsp_round2_retry.py:25` monkey-patches `core.unit_order = ev.unit_order`; `wsp_round2.py` itself remains broken if imported directly (as `train.py:20` still does).
- **Exact fix:**
  - In `r2_cohort.py:286-288`, for output manifests on `freeze-*` stages check `allowed(path)` and `checked(path.parent)` (not `checked(path)` with `strict=True`); call `checked(path)` only on existing input files (`args.parent`, `args.input`, and `args.manifest` on `encode-dev`/`compare`).
  - In any new non-frozen Round 3 reader module (preserving frozen `wsp_round2.py` bytes intact), qualify `ev.unit_order(...)` directly instead of relying on import-time monkey-patching, and add a CLI subprocess smoke test covering all `r2_cohort.py` subcommands in `test_round2.py`.

### B4 · BLOCKING · Broken SGD selection & promotion gates: `smoke_decision` and `dev_decision` omit ALL flat controls, `choose_checkpoints` averages 4 heterogeneous arms, `alpha=0.05` overwhelms `flat_dense`, and `oracle_region` caps ICICI

- **Locations:** `r2_cohort.py:89-100, 154-239`; `score_round2.py:61-68`; `wsp_round2.py:247-256`.
- **Verified defects (five combined):**
  1. **`smoke_decision` (`r2_cohort.py:172-175`) NEVER checks ANY flat control, `zero_overlap`, or flat authority:** It requires only `wsp_joint - wsp_independent >= 2`, `wsp_joint - wsp_zero_sgd >= 3`, `wsp_joint - random_joint >= 2`, `min_corpus(wsp_joint - wsp_zero_sgd) >= -1`, and no authority lost vs `wsp_zero_sgd` (which only hit `10/30` authority needs vs `flat_dense`'s `18/30`!). Because `wsp_zero_sgd` is `28/72`, a trained `wsp_joint` scoring **`31/72`** (**`−7` below `flat_dense 38/72`** and losing 8 authority needs to `flat_dense`!) would **PASS `smoke_decision`**!
  2. **`dev_decision` (`r2_cohort.py:180-239`) omits ALL flat controls and `random_joint`, drops OR-of-sufficient-sets, and has a vacuous token-cost gate:** Line 200 hardcodes singletons `positive = {idx[n["unit_id"]] for n in task["needs"]}` (dropping OR-of-sufficient-sets and unresolved-need semantics); line 229 compares ONLY `wsp_joint` vs `wsp_independent` (never against `flat_dense`, `bm25`, `rrf`, or `random_joint` on fresh dev); and lines 215–218 cap every arm at the exact same `2,048` delivered-token ceiling before line 237 checks `costs[joint] <= 1.05 * costs[independent]`, making the token-cost bar nearly vacuous.
  3. **`choose_checkpoints` (`r2_cohort.py:99`) averages `dev_loss` across 4 heterogeneous arms over 12 Voronoi tasks:** Averaging MSE across `random_joint`, `random_independent`, `wsp_joint`, and `wsp_independent` lets the high-loss `random_*` arms dictate the stopping step for `wsp_*` (or vice versa), preventing each arm from being evaluated at its own dev-optimal checkpoint.
  4. **Hardcoded `alpha = 0.05` (`score_round2.py:25, 68`) simultaneously destroys `flat_dense` AND caps `oracle_region`:** Measured Nomic dense cosine spread `(rank_1 - rank_100)` is only **`0.0847`** on Dolphin (`r20 - r100 = 0.0440`) and **`0.1190`** on ICICI (`r20 - r100 = 0.0389`). Adding `±0.15` (`0.30` total swing — **`2.5×–3.5×` the top-100 spread**) lets noisy WSP logits overwrite `flat_dense` (`38/72 → 28/72`, `0W/10L`), yet an **omniscient `oracle_region`** still caps at **`54/72`** (`15/24` ICICI, `35/72` `eq2k`) at `alpha = 0.05` and **`56/72`** (`17/24` ICICI) even at `alpha = 1.0` because 6 ICICI tasks (`Q1, Q6, Q7, Q9, Q16, Q28`) have positive regions containing **`162` to `736` units** (`> U = 100`).
  5. **Unfair 6-control union gate (`wsp_round2.py:247-256`):** `rescues - lost_to_union >= 5` compares one single `U = 100` arm against the union of 6 distinct rankers (~300+ unique units).
- **Exact fix:**
  - Require both `smoke_decision` and `dev_decision` to strictly beat the **best single flat & unit-lift control** (`max(flat_dense, bm25, dense_bm25_union, dense_bm25_rrf, unit_max_witness, unit_centroid_cosine)`) by the predeclared margin (`>= +3/72` SMOKE, `>= +2/24` fresh dev), beat matched `independent`, preserve every flat-hit authority need and `zero_overlap` floor, and support full OR-of-sufficient-sets + unresolved denominators on fresh dev.
  - Replace the 6-control union gate with paired net gains vs each single control at equal `U` and equal `2,048` delivered tokens.
  - Select checkpoints per arm (or per initialization pair) on an adequately powered (`>= 24`-task) multi-domain dev split using ranking/complete-set metrics rather than 4-arm mean MSE, and tune `alpha` (or score unit candidates directly) on dev only.

### B5 · BLOCKING · Live causal-gate sign-inversion bug in `partner_probe`

- **Locations:** `wsp_round2.py:224-229, 273-278`; `r2_cohort.py:231-236`; `score_round2.py:61-68`.
- **Verified live reproduction in `wsp-44e4f72a...json`:**
  - `partner_probe` verifies `independent` focal logit is byte-identical under foreign edits (`clean[region] == wrong[region] == edited[region]`, `partner_delta = 0.0000`, `unrelated_delta = 0.0000`).
  - Yet line 227 ranks focal units via `unit_order(x, assign, dense, keys)`, which z-scores `x` across **all regions globally** (`(x - x.mean()) / x.std()`). Editing a foreign region shifts the global mean/std and the foreign region's own rank, shifting the `independent` focal unit's rank on **`7 of 12` live WSP probes** despite **`0.0000` logit change**:
    - `dolphin_alex alex/101`: `ind` `77 → 60` (`wrong`)
    - `dolphin_alex alex/173`: `ind` `239 → 243` (`wrong`), `239 → 235` (`unrelated`)
    - `musique_eval80 2hop__549146_223121`: `ind` `19 → 9` (`wrong`)
    - `icici_rehearsal 27`: `ind` `1470 → 1497` (`wrong`)
    - `icici_rehearsal 10`: `ind` `51 → 50` (`wrong`), inflating `net_p` from `+1` to `+2`
    - `icici_rehearsal 20`: `ind` `5460 → 5462` (`wrong` & `unrelated`)
    - `icici_rehearsal 7`: `ind` `5231 → 5247` (`wrong`), `5231 → 5230` (`unrelated`), fabricating `net_p = -2, net_u = +2`
  - Subtracting `sign(ind_wrong - ind_clean)` can award a **completely zero-effect joint model** spurious `+1` causal credit!
- **Exact fix:** Gate causal sensitivity on **raw focal logit delta** (`wrong_logit - clean_logit` vs `unrelated_logit - clean_logit`, where `independent` is identically `0.0`) AND/OR compute focal rank by holding all non-focal region logits fixed at `clean` (substituting only `focal` logit from the intervened pass) or using un-normalized / pre-intervention `(mean_clean, std_clean)` parameters when ranking!

### B6 · BLOCKING · Cross-split near-duplicate screening hole in `NearIndex.match()`

- **Locations:** `round2_data.py:61-76, 178-189, 288`.
- **Verified leakage audit & bug reproduction:**
  - **Current splits (`family_train_v2.json`, `family_dev_candidate_v2.json`):** Independent audit using an exhaustive `FixedNearIndex` (returning *all* matching candidates and their owner sets) verified **`0` cross-world document, title, prompt, or exact constituent-fragment overlaps** across `train-0..2` and `dev-0..2`, **`0` matches against all 3 SMOKE panels**, and **`512/512` unique canonical fit pairs**.
  - **Reproduced code bug blocking any future split rebuild (needed for `>= 60` TRAIN tasks):** `NearIndex.match()` (`round2_data.py:70-75`) returns immediately on the **first** candidate in `sorted(candidate_digests)` with Jaccard `>= 0.8`. Whenever the current `owner` already stores a near-duplicate whose SHA-256 sorts lexicographically before a different split's near-duplicate, `represented[prior[1]] != owner` (lines 179, 185–186) evaluates `False` and **silently admits the cross-split near-duplicate** (reproduced in-memory with 3 12-word texts). `verify_train` (`round2_data.py:274-306`) checks exact article-family/task-family hashes only and cannot detect it.
- **Exact fix:** Return **all** matching candidate digests from `NearIndex.matches(text)` (or track `owners[digest] -> set[str]` and check `any(o != owner for m in matches for o in owners[m])`), and add a full cross-split `FixedNearIndex` check inside `verify_train()`.

### B7 · BLOCKING · Cohort custody, resume-path, early-deadline, unguarded canary VRAM, and budget-adapter bugs in `train.py` & `r2_cohort.py`

- **Locations:** `r2_cohort.py:25-27, 70, 73, 112`; `r2_contract.py:18`; `train.py:59-60, 67, 88, 230, 254, 256`; `astra/tools/training_budget.py:165-180`; `astra/tools/gpu_queue.py:730-734, 762`.
- **Verified defects:**
  1. **Cohort custody holes (`r2_cohort.py:25-27, 73, 112`):** `closure()` omits both `wsp_round2.py` and `wsp_round2_retry.py` (even though `r2_cohort.py:19` imports `wsp_round2_retry` and `train.py:20` imports `wsp_round2`), and `cohort` omits `dev["bank_sha256"]` and `train.STEPS` while `freeze_comparison` accepts cross-manifest receipts by `cohort` equality alone.
  2. **Windows resume `KeyError` (`train.py:230` vs `r2_cohort.py:70`):** `train.py:230` looks up `str(args.resume.resolve())` (backslashes on Windows) against unnormalized JSON keys stored verbatim by `r2_cohort.py:70`.
  3. **Feasibility deadline exceeds reservation for short resumes (`train.py:59-60, 88, 256`):** `feasibility = end - marker["seconds"] + 360` lands *after* `end` whenever `marker["seconds"] < 360`, and steps `updates < 8` check `feasibility` only.
  4. **Unguarded `c.canary` autograd spike (`train.py:254`):** Runs `c.canary` (6 forward passes including 16 chunked `independent` calls with `recompute=True`) **without `torch.no_grad()`** inside the `5.4 GB` VRAM cap before step 1.
  5. **Queue/budget adapter gap & date-pinned epoch (`r2_contract.py:18`, `train.py:67, 78-80`, `training_budget.py:165-180`, `gpu_queue.py:730-734, 762`):** `training_budget.py` and `gpu_queue.py` only enforce `batch_epoch`, custom manifest fields (`arm`, `study_sha256`, `vram_gb`, `ram_gb`), and the Windows JobObject `training_ram_gb` cap for `renderer_lora/train.py`. Meanwhile `c.EPOCH = "aof (2026-11-30)"` is hardcoded to a single date (valid today only because `queue.txt` still uses `aof (2026-11-30)`, brittle across epoch rollovers).
- **Exact fix:** Add `wsp_round2*.py` (and `r2_contract.py`) to `closure()` and include `dev["bank_sha256"]` and `train.STEPS` in `cohort`; canonicalize resume paths with `str(Path(file).resolve())` in `r2_cohort.py:70`; set `feasibility = min(end, end - marker["seconds"] + FEASIBILITY)`; wrap `c.canary` in `torch.no_grad()` (or verify a separate lightweight backward canary on 1 step); and have the coordinator register an Atlas resource class in `training_budget.py` / `gpu_queue.py` (with explicit non-hardcoded active batch epoch) before any future launch.

---

### Non-Blocking Issues

- **NB1 · NON-BLOCKING (High) · Label audit regressions & ceilings (`round2_dolphin_labels.json`, `round2_musique_labels.json`, `FIX_ROUND2.md:68-70`):** Dropping `fact 299` (`004992`, Alex's standing email signature) from Dolphin `alex/057` leaves **`0/55` zero-overlap needs across all 24 Dolphin tasks**, quietly removing the exact standing-rule failure mode P1 exposed (`0/3` recall). Separately, `10/72` SMOKE tasks (`6/24 = 25%` of MuSiQue, `3/24` Dolphin, `1/24` ICICI Q24) contain unresolved needs (`10/182`), capping the completable ceiling at `62/72` (`18/24` MuSiQue). *Fix:* Restore standing-rule cases (such as `alex/057` `fact 299` or a dedicated standing-rule stratum) and report both `complete_all / 72` and `complete_completable / 62` explicitly.
- **NB2 · NON-BLOCKING · NaN bypass in `c.canary` (`r2_contract.py:216-228`):** `verify_scores` checks `joint` and `independent`, but `paired_error` and `witness_delta` are not checked with `np.isfinite`; a `NaN` makes `paired_error > tolerance` and `witness_delta <= tolerance` evaluate `False`. *Fix:* Add `math.isfinite(paired_error)` and `(witness_delta is None or math.isfinite(witness_delta))` to line 225.
- **NB3 · NON-BLOCKING · Suboptimal S1 `oracle_order` at `eq2048` (`score_round2.py:199-202, 236`):** Picks the smallest alternative per need independently without set-cover sharing or token minimization, causing ICICI `Q28` (`11` needs, `29` units picked vs `22` fitting in `2,048` tokens) to drop from `62/72` (`U100`) to `61/72` (`eq2048`). *Fix:* Use greedy minimum-token set cover over alternatives in `oracle_order`.
- **NB4 · NON-BLOCKING · Tautological `version` check & `100×` repeat `logical_source_bytes` accounting (`score_round2.py:128, 156`):** `open_unit` passes `version=source["version"]` from `panel["sources"]` (the exact dict used by `source_tool`), so `STALE` can never trigger on real panel opens; and `logical_source_bytes@100` sums repeated full-file verifications to **`123.43 MB`** on ICICI whose entire 118-document corpus is only **`1.24 MB`** (`100×` inflation). *Fix:* Persist ingest-time `version` on each unit pointer and report unique source bytes opened alongside repeat-verification bytes.
- **NB5 · NON-BLOCKING · Watchdog `os._exit(86)` strands exclusive `"xb"` files (`wsp_round2.py:87, 387, 412`; `wsp_round2_retry.py:59`):** Hard exit skips `finally` receipt writes after `"xb"` NPZ artifacts are created, blocking replay under the same digest. *Fix:* Write NPZs via atomic `.tmp` + rename or rely on the queue watchdog and cooperative `check_time`.
- **NB6 · NON-BLOCKING · Python 3.12 crash & minor hygiene (`round2_data.py:105`, `r2_contract.py:24, 88-96`, `r2_cohort.py:39, 264`):** `Path.read_text(newline="")` requires Python 3.13 (breaking repo's `Python 3.11+` requirement); `SLOTS_AT_SMOKE = (314, 386, 1275)` has a `386` vs `336` typo; `r2_cohort.py:39` trusts distinct strings inside one `reviewers` list rather than two independent signed files; and `r2_cohort.py:264` loads all 96 dev worlds' vectors onto CUDA just to collect 12 task IDs.
- **NB7 · NON-BLOCKING (Mission / Anti-drift) · Still zero end-to-end harness, reference-free grading, document envelopes, or query-blind revision tests (`GOAL.md`, `DESIGN_PROGRAM.md`):** Consistent with Sutra `f2_hybrid_memory` (centroid/fast-weight averaging erases minority polarity; exact rows beat compressed summaries), `f3_pretrained_codec` (closed-form linear ridge collapses toward the mean), blackboard `42f4aec6` (`e5–e7`, `e186`, `e251`, `e471`, `e520`), and peer work (`joint_corpus_v0`, `joint_prose_v1`, `RELATION_BINDING_BEFORE_PROPAGATION.md`, `MID_LAYER_RELATION_ATTRIBUTION_REVIEW.md`), static top-100 reranking over context-stripped naked sentences (`4.0` median words on ICICI) leaves the mission's core capabilities untested. Note that `queue.txt` already queued a zero-SGD P10 document-envelope probe — its outcome directly bears on ICICI's `6/24` floor before any Reader SGD.

---

## 3. Question (b): Given the WSP Failure, Is the Proposed SGD Run Still the Right Next Experiment?

### 3.1 Short Answer: **NO.**

Launching the proposed 4-arm `train.py` run right now is **not** the right next experiment and **cannot** even test whether training fixes WSP's identity-loss failure:

1. **It cannot fix the L14 identity collapse (`B1`):** Because `mid.weight` has `RMS = 2.7425` (`||W||_F = 2,432.1`) and `mid.bias` has `RMS = 4.6984` (`||b|| = 150.35`), `128` steps of `AdamW(lr = 3e-4)` can alter `mid` by at most **`1.40%` / `0.82%`**. Meanwhile `random_*` inherits copied WSP biases plus un-unlearnable norm-`~86` random L14 noise.
2. **It trains on the wrong geometry (`B2`):** `94.1%` of TRAIN positives (`100%` of `train-2` / `dev-2`) are their own `2.0`-unit Voronoi anchors of `58–61`-word paragraphs, whereas `64.0%` of SMOKE needs (`71.8%` ICICI) are buried non-witness sentences (`4.0` median words on ICICI) invisible to the witness slot.
3. **WSP-vs-random init attribution is no longer the decision-changing question:** WSP already failed `0/7` gates (`28/72`, losing `0W/10L` to `flat_dense`, losing `-2` to `random 30/72`, and losing `58/96` on wrong-witness fidelity). Spending `2.0 GPU-h` across 4 arms to compare a failed closed-form initialization against a sabotaged random initialization cannot answer *"does reading the whole latent atlas jointly find evidence that flat scoring misses?"*
4. **Higher-leverage zero-SGD work comes first (`0.0 GPU-h`):** On ICICI, even an omniscient region oracle caps at `15/24` (`alpha=0.05`) / `17/24` (`alpha=1.0`) because context-stripped 4-word sentences lose circular IDs, editions, and withdrawal headers. Measuring document-enveloped encoding (already queued as P10) and bound directed endpoints (`RELATION_BINDING_BEFORE_PROPAGATION.md`) costs `0.0 GPU-h` of the training cap and attacks the actual measured miss classes directly.

### 3.2 Which Arm and Kill Bar WOULD Answer Whether Training Fixes Identity Loss Within `<= 1.0 GPU-h`?

If the lane still wants a decisive, bounded test of whether **SGD training** can fix the soft-token Reader's identity-loss failure and recover evidence flat scoring misses — **after fixing `B1–B7` and finishing zero-SGD envelope checks** — replace the 4-arm `WSP-vs-random` cohort with a **staged 2-arm test (`<= 0.75 GPU-h` total, strictly `<= 1.0 GPU-h`)**:

- **Required architecture & data repairs before launch (0 training spend):**
  1. **Remove the norm-2432 Layer-14 residual** (use a **Layer-0-only** 2-layer MLP projector `concat([centroid, witness]) ∈ R^1536 → R^1024` initialized to Laya's token-embedding RMS `~0.02`, zero biases — or a zero-init `LayerNorm`-gated residual adapter — eliminating the 200× scale trap and BF16 overflow).
  2. **Match TRAIN/DEV to SMOKE:** Build multi-domain sentence-level K-means worlds (`~16` units/region, `>= 128` audited TRAIN tasks across MuSiQue + dialogue/policy + `>= 36` independently adjudicated fresh-dev tasks), OR feed the top-`K` flat unit vectors + macro region summaries directly so the `64%` non-witness SMOKE needs are actually visible.
  3. **Use listwise / `BCEWithLogits` ranking loss + an explicit contrastive identity-alignment loss** (aligning each soft slot's L28 state to its true text-path hidden state against in-atlas wrong-witness negatives), with `alpha` fitted on dev only and checkpoint selection per arm on fresh dev.
- **Stage A — Single `joint` Identity-Repair Arm (`<= 0.25 GPU-h` / `900 s` reservation):**
  - **Kill Bar A (must clear ALL three before spending another GPU-second):**
    1. **Identity preservation (direct test of the `58/96` failure):** On the frozen 96-region SMOKE fidelity suite, `scored_slot_cos > wrong_slot_cos` on **`>= 80%` (`>= 77/96`)** globally and **`>= 70%` (`>= 23/32`)** per corpus (vs WSP's `38/96 = 39.6%` and ICICI `8/32 = 25.0%`), with median `(scored_slot_cos - wrong_slot_cos) >= +0.03`.
    2. **Routing value over flat controls:** On SMOKE at `U = 100`, strictly beat the best single flat/unit-lift control (`flat_dense 38/72`, `rrf 37/72`, `unit_centroid 37/72`, `unit_max_witness 36/72`) by **`>= +3/72` (`>= 41/72`)**, with **zero** corpus regressing by `> 1` complete task vs `flat_dense`, **zero** authority losses vs `flat_dense` (`>= 18/30`), `zero_overlap >= 6/24`, and `BF16/FP32 top100_overlap >= 95/100` on all 3 corpora.
    3. **Equal-token non-regression:** At `2,048` delivered tokens, match or beat `unit_max_witness`/`unit_centroid` (`>= 25/72`).
  - **If Stage A fails Kill Bar A → KILL & CLOSE the frozen-Laya soft-token Reader line** (`<= 0.25 GPU-h` spent, preserving `>= 3.75 GPU-h` of the lane cap).
- **Stage B — Matched `independent` SGD Control (`<= 0.50 GPU-h` / `1,800 s`, ONLY launched if Stage A passes):**
  - Identical architecture, init, data, loss, optimizer, and independent fresh-dev checkpoint selection with `independent=True`.
  - **Kill Bar B (Joint Attribution Gate):** Stage A (`joint`) must beat Stage B (`independent`) by **`>= +2/72` complete tasks on SMOKE** AND **`>= +2/24` on independently adjudicated fresh dev** (while also beating flat controls on fresh dev), AND pass a **logit-based** (fixed `B5`) fixed-focal partner causal intervention (`partner_delta < 0` net positive with `|partner_delta| > |unrelated_delta|` and exact `0.0` independent logit shift).
  - Only if Stage A + Stage B both pass does a `WSP-init` vs `random-init` attribution arm earn budget from the remaining `>= 3.25 GPU-h`.

---

## 4. Value & Control Fairness Summary

- **Control fairness at equal opened units (`S1`):** Repaired and fair. `flat_dense` (`38/72`), `bm25` (`33/72`), `dense_bm25_union` (`33/72`), `dense_bm25_rrf` (`37/72`), `unit_centroid_cosine` (`37/72`), and `unit_max_witness` (`36/72`) all operate on identical pinned unit IDs, hash-stabilized ties, positive-only BM25 fusion, and equal opened units + equal `2,048` delivered tokens (including source envelopes). The unfairness now sits in the **gates** (`wsp_round2.py` 6-control union; `r2_cohort.py` omitting flat controls altogether) and the **alpha/Voronoi mismatch** (`B2`, `B4`).
- **Can the current Round 2 SGD runs answer *"does reading the whole latent atlas jointly find evidence that flat scoring misses"*?** **No.** Between the frozen norm-2432 L14 scale trap (`B1`), the 94%-vs-36% Voronoi/witness-invisibility mismatch (`B2`), the `r2_cohort.py` crash (`B3`), flat-control-blind SGD promotion gates (`B4`), and the `partner_probe` rank sign-inversion bug (`B5`), running `train.py` as submitted would consume GPU budget without distinguishing representation collapse, optimizer freeze, cluster mismatch, or joint computation.

---

**Plain-words summary:** Keep training blocked (`0.0 GPU-h` spent). Fix Round 2 closed Round 1 blockers `B1` (witness binding), `B3` (residual L14 gradient path), `B5` (zero-BM25 ties), and `B6` (aligned fidelity) cleanly, and proved that zero-SGD WSP fails all `0/7` gates (`28/72` vs `38/72` `flat_dense`, `30/72` `random`, and `58/96` regions where a wrong witness beats the true witness in final hidden-state cosine). Seven blocking issues remain — including a newly verified 200× scale trap (`||mid.weight|| = 2,432`, `1.40%` max 128-step AdamW movement) that freezes `mid` and sabotages `random_*`, Voronoi/witness-invisibility mismatch (`94.1%` TRAIN vs `36.0%` SMOKE), a guaranteed `FileNotFoundError` in `r2_cohort.py:286-288`, flat-control-blind SGD gates, `partner_probe` rank sign-inversion (`7/12` live probes), and the `NearIndex` early-return bug. Do not launch the 4-arm SGD run; finish zero-SGD envelope/binding diagnostics first, and if revisiting the Reader, repair `B1–B7` and run a `<= 0.25 GPU-h` single-arm identity-repair gate before budgeting a matched independent SGD control.

VERDICT: BLOCKED
