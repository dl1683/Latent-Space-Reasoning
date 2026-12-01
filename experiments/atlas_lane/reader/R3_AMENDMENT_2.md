# Round 3 amendment 2 (freeze v3): complete controls, clean DEV, executable custody and cap

This amendment overrides `R3_PROTOCOL.md` and `R3_AMENDMENT_1.md` only where it says so. It answers the round-3 reviews (`reviews/ROUND3_{codex,agy,opus}.md`). Every rule below is enforced in code and has a CPU test; see `FIX_ROUND4.md` for the file:line map.

**State when frozen:** 0 training runs, 0 optimizer steps, 0 s charged to the training ledger. 340.6 s of active GPU time spent on round 3 (encode 295.0 s and qualification 45.6 s).

## 1. K2 bars: every flat control, both budgets (opus B1, codex R3-1, agy B1)

- **Controls.** The 8 S1 rows plus all 14 zero-SGD P10 rows: Nomic and BGE × {isolated, envelope, late, isolated span mean, BM25, union, RRF}. That makes 22 controls in all (`CONTROLS`).
  - P10 is pinned by `SCORES.json` `4b8ef3dc…` and its freeze `8675c302…`.
  - Its freeze must pin the same SMOKE manifest, adjudicated labels, evaluator, `smoke.py`, `reader.py` and `r2_contract.py` as this study.
  - Its Nomic isolated, BM25, union and RRF rows must equal S1's rows task for task (id, need ranks, authority and zero-overlap flags, opened units and delivered tokens at U = 100 and at the token cap). Otherwise loading fails.
- **U = 100:** complete ≥ max(45, best control + 3). On these receipts the best control is P10 Nomic late at 42/72, so the bar is **45/72**.
- **2,048 delivered tokens:** complete ≥ best control + 3. The best control is 25/72, so the bar is **28/72**. Late is included at both budgets.
- **Bank-matched gates are kept** against `flat_dense` (the reader's isolated input bank):
  - family floor −1;
  - zero authority losses;
  - zero-overlap ≥ flat dense.
- **Reported, not gated:**
  - paired gains and losses against every control at both budgets;
  - rescues over the union of all flat-control hits;
  - zero-overlap and authority against Nomic late (18 and 24).
  - If the reader passes but trails late on reach, the write-up must say "complete-set gain without reach gain".
- **Rows are joined by task id**, never by position.
- **Wording correction.** Late chunking's 42 vs 38 at U = 100 is +7/−3 (p = .17), comes entirely from ICICI, and reverses at U = 20 and at 2,048 tokens. It is a control, not a result.

## 2. DEV v3: prior-family-disjoint (codex R3-2, agy NB1)

- **TRAIN** is kept byte-for-byte from v2 (`r3_split.json` `b4c9534a…`). TRAIN worlds were never screened against prior banks and need not be.
- **DEV is rebuilt** (`r3_data.prepare_dev_v3`) after pre-claiming every TRAIN paragraph, family, prompt and row.
- **The new `PriorScreen` excludes, for whole tasks and filler paragraphs alike,** anything that matches round-2 TRAIN, the inspected round-2 DEV candidate or the legacy WSP worlds (Dolphin Morgan/Riley and MuSiQue) on any of:
  - canonical article family, exact or as a near title alias, through the same `article_family` normaliser the candidates use;
  - MuSiQue origin;
  - whole paragraph text;
  - every constituent span of ≥ 8 words;
  - prompt;
  - task or hop family.
- **Verification.** `verify()` rebuilds this screen independently and also rebinds, for every task:
  - question and family;
  - hop questions and answers;
  - support flags;
  - need paragraphs, memberships and answer units;
  - distractors, which must come from the row's non-support paragraphs.
- **Short exact repeats** (< 8 words) are audited separately and reported: 82 between TRAIN and DEV, 7 between DEV and prior banks, all ≤ 7 words.
- **Result:** the v2 DEV worlds contained 151/115/259 prior families, and the v3 DEV worlds contain 0. The structure gate and K-means are unchanged.
- **The 24-query selection roster** (`dev_roster`) is pinned in the study freeze with task ids.

## 3. K2 head labels: alias-aware, positive over distractor (codex R3-3, agy NB4)

- **Memberships.** Every evidence unit of a task paragraph is mapped through its canonical text to the retained world row, so a sentence that was de-duplicated still belongs to its paragraph.
- **Positive:** the region holds a supporting-paragraph row that contains that hop's answer. Co-clustered distractors do not demote it. The verified support is sufficient at region level, which matches how SMOKE credits a region.
- **Negative:** the region holds a distractor row of the task, and **every** row in it is clear of all support rows (aliases included) and of any literal hop-answer mention.
- **Unknown, and excluded:** everything else that touches support or an answer mention. This replaces the "mixed regions are unknown" sentence of §4.
- **Head roster.** It takes the first 64 *usable* tasks per scale in hash order. It is frozen by the `head-audit` receipt, and labels are recomputed and checked at use.
- **CPU preview** on the unchanged TRAIN atlas:
  - 192 tasks (64/64/64), with 391 positive and 2,434 negative rows;
  - v2 had 389 positive and 3,020 negative rows;
  - the floors hold.

## 4. K1 (codex R3-4, opus NB-A, NB-C, agy B3.4)

- **Top-1 needs a strict, finite margin.** A tie is a miss, so a constant projector scores 0, not 96.
- **The roster must be exactly** the 96 unique frozen keys, 32 per corpus.
- **Strict wins, ties and losses** and the standalone-target top-1 margin are reported.
- **Attribution label:**
  - `sgd_repair` requires a selected step > 0, a step 0 that fails K1, and a paired gain of ≥ +10/96 on both true > wrong and top-1;
  - a step-0 pass is `zero_sgd_bridge`;
  - otherwise the label is `pass_without_material_sgd_gain`.
- **A K1 miss closes only the tested recipe:**
  - Layer-0 affine;
  - MuSiQue TRAIN;
  - 128 InfoNCE updates at lr 0.01 × RMS;
  - frozen BF16 Laya.
  - The record names the failed gates. If the margin alone fails, it reads "identity repaired, margin bar not met". In neither case is it a representation ceiling.
- **Stage B does not run K1.**

## 5. Order and custody of evaluation and decision (codex R3-5, agy B3.1, B3.3, B4.1–B4.2)

- **Evaluation order.** Evaluation verifies the training custody first, then K1 runs. On a K1 failure it writes a K1-only receipt and stops: no head fit and no labelled SMOKE read.
- **Custody admits only an attempt that has all of the following:**
  - a hash-pinned result;
  - a training-ledger row that is `settled` under its reviewed manifest, with rc 0, `exposure_met`, not hard-stopped, and tokens equal to the manifest target;
  - a settled, successful study-ledger job;
  - `optimizer_steps` equal to 128 minus the resume step;
  - K3 passed;
  - a complete checkpoint history {0, 32, 64, 96, 128}, every file hash-checked, and metadata (arm, study, live backbone hash, schedule, step, DEV value) equal to its receipt;
  - a selection that replays the frozen rule;
  - a recursively verified resume history.
- **Decision.** The decision verifies the study chain, including protocol v3, the S1 freeze parent and the P10 pins. It takes evaluation receipts by path **and sha256** from settled jobs, and recomputes every summary from the per-task rows. It authorises Stage B only on a K1 pass, a K2-absolute pass and a precision pass, pinned to the joint evaluation's hash. It refuses an independent receipt without that authorisation. The final K2 requires K1, K2-absolute and joint − independent ≥ 2 at U = 100. A claim at both budgets also needs ≥ 2 at 2,048 tokens. Contradictory states raise.
- **Protocol freeze closure.** Protocol v3 pins all r3 code (including `r3_qualify.py`), `s0_round2.py`, the bench, space and memory modules, the queue, budget, thermal and GPU-guard adapters, the WSP and S1 receipts and the P10 files. Its parent is `S1_D2_V4_R2_FREEZE.json`, which transitively pins:
  - S0;
  - SMOKE;
  - the labels;
  - the panels;
  - the Nomic banks;
  - the SMOKE atlases;
  - Laya's weights and tokenizer;
  - the interpreter;
  - the transformers sources.
- **Study freeze** checks the receipt lineage: encode → data freeze, atlas → encode receipt hash, and init and head audit → atlas hash.

## 6. One scoring precision (codex R3-6, agy B3.5)

- **BF16 is frozen** as the only scored path for both arms, for K1 and for K2. It is the training precision. The FP32 switch is removed.
- **Precision qualification, before any SMOKE read.**
  - It runs on 12 TRAIN engineering tasks (4 per scale), which lie outside the head roster.
  - It compares the scored BF16 path against FP32 arithmetic over weights loaded **directly** from the FP16 safetensors (`r3_model.load_laya_fp32`). It does this twice: with the scored head, and with precision-specific heads refit on 16 roster tasks per scale in each precision.
  - Stability requires top-100 overlap ≥ 95 and identical official-support needs found at U = 100 and in the 2,048-token prefix.
  - On failure the evaluation stops with `precision_qualified = false`. It does not switch path.
- **Decide** rejects any scored path other than BF16 and any independent arm that is not precision-matched.

## 7. The 3,600 s study cap, enforced at execution (codex R3-7, agy B4.3)

- **The coordinator ledger** is `lsr_atlas_data/reader/round3/r3_study_gpu_ledger.json`.
  - Spend = every settled round-3 queue row (any `reader/r3_*.py`; its active GPU seconds, or wall seconds when active time is unknown), plus the full reserved seconds of every job not yet settled.
  - The two existing rows give 340.6 s.
- **Every GPU job** (encode, qualify, train, evaluate) must hold an unsettled reservation of its kind, created atomically under a lock before it is queued. Its hard stop is min(stage ceiling, reserved seconds).
  - `launch-manifest` reserves the train job itself and binds `--study-job` into the reviewed argv.
  - The trainer refuses unless the reservation equals the queue's wall seconds.
  - A reservation that does not fit raises `Infeasible`, and the result is recorded as unevaluated.
- **Upper-bound schedule** (wall reservations, so active time ≤ wall time):

  | Job | Reservation |
  |---|---:|
  | Already spent | 340.6 |
  | DEV-only encode | 360 |
  | Stage A train | 600 |
  | Stage A eval | 600 |
  | Stage B train | 900 |
  | Stage B eval | 780 |
  | **Total** | **3,580.6 ≤ 3,600** |

  Settled jobs are charged their actual active seconds.
- **Evaluation receipts** are named by study job id, and a failed attempt keeps its stub.

## 8. Attribution of usefulness (codex R3-8, opus NB-B)

- **Stage A also scores the zero-SGD step-0 pipeline** on SMOKE, with the same closed-form head recipe.
  - "Training-attributable" usefulness needs selected − step 0 ≥ +3 complete at U = 100.
  - Otherwise it is labelled `pipeline_only_not_attributable_to_sgd`.
- **Named in advance:** a K1 pass with joint − independent < 2 is the expected signature of an identity objective that makes slots context-blind. It argues for a hop-conditioned or relation objective, not against joint reading in general.
- **A K2 pass on SMOKE is a development result.** SMOKE has been read by WSP, S1, P10 and the envelope probes.

## 9. Smaller changes

- **Resume (agy B2).**
  - The checkpoint hash is verified before loading.
  - The resumed step re-enters the selection history.
  - Every prior checkpoint hash is re-verified.
  - Resume provenance is recorded and the resume file is part of the manifest closure.
- **Schedule (agy NB2).** The schedule is scale-balanced at 43/43/42 updates over the 314/336/1,275-region TRAIN worlds; v2 drew 15/18/95.
- **Partner diagnostic (codex N1, agy B3.6).** It falls back to flat order on constant logits.
- **Atomic writes and pacing.**
  - Atlas, init and encode arrays are published atomically.
  - Encode and evaluate write failure stubs.
  - `thermal_pace(82)` runs between evaluation phases.
  - The trainer skips pacing after the last update.
