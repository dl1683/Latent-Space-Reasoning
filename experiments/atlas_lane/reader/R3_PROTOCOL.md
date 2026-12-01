# Atlas Reader round 3: staged identity repair (frozen protocol)

**Question.** In round 2, on 58 of the 96 frozen SMOKE regions, a wrong witness gave the scored slot a higher cosine to the true text than the true witness did. Is that identity loss an *optimization deficit* (a better bridge fixes it) or a *representation ceiling* (one 768-d code read as one soft token by frozen Laya cannot carry witness identity among 300–1,275 neighbours)? Stage A answers that directly. Stage B, and the SMOKE read, follow only if the identity question resolves favourably.

This protocol replaces the round-2 four-arm WSP-vs-random SGD plan, as all three round-2 reviews required (Opus §(b), Antigravity §3.2, Codex §(b)). That plan is retired. `train.py` and `r2_cohort.py` refuse to run.

## 1. Network and weight graft

- **Backbone:** frozen Laya ModernBERT-large, 28 layers, BF16, eval mode, SDPA, all-visible masks. The joint scope puts all options at the shared option RoPE position. Gradients flow through the encoder, but its weights receive none.
- **Region code:** the ordered concatenation `[centroid_r, witness_r]` ∈ R^1536 (Nomic v1.5 unit vectors; witness = the unit with the highest query cosine in the region). This replaces the round-2 symmetric `normalize(0.5c + 0.5w)`, which collapsed role and identity.
- **Projector:** one affine layer, 1536 → 1024, at Layer 0. The soft token passes through ModernBERT's own embedding LayerNorm (`ModernBertEmbeddings.forward` normalizes `inputs_embeds`). **No Layer-14 residual exists,** so no fitted tensor can dominate the residual stream. This removes the round-2 trap: `||mid.W|| = 2,432`, ≤1.4% movable in 128 Adam steps.
- **WSP initialization:** a closed-form, intercept-free ridge (relative ridge 0.1) from codes to each unit's mean Laya input-embedding row. It is fitted on 8,192 hash-selected TRAIN units, which is ≥ 4 × 1,536 rows, so the fit is not underdetermined. The bias starts at zero.
- **Trainable tensors:** the projector weight and bias, both FP32. Nothing else is trainable.

## 2. Data, built with the SMOKE procedure at SMOKE sizes

- **Source:** MuSiQue official TRAIN `2hop__` rows, ordered by `sha256("r3-split", id)`.
- **Worlds:** three DEV worlds, built first, then three TRAIN worlds, at 314, 336 and 1,275 regions.
- **Units:** the SMOKE unitizer, `bench/schema.evidence_units`, which is the splitter `build_panels.split_docs` uses for the MuSiQue SMOKE panel. Exact duplicates (after canonical normalization) are dropped within each world.
- **Size:** each world holds 16(slots − 1) + 1 to 16·slots units, so `ceil(units/16) = slots`. Whole task rows are added first. Screened single paragraphs then fill the world to its window.
- **Regions:** `smoke.build_one`'s exact `MiniBatchKMeans` call (seed 371, `n_init` 1, batch 1,024, `max_iter` 5, `max_no_improvement` None, `reassignment_ratio` 0). The stage fails unless every requested region is non-empty.
- **Screening (fixes codex R2-3, agy B6, opus NB-3):**
  - Every paragraph, every constituent span of at least 8 words, every title family and every prompt is checked with an index that returns all exact and Jaccard ≥ 0.8 shingle candidates, so a hit owned by any other world is a conflict.
  - Article families and task families each have exactly one owner.
  - Against SMOKE, the evaluation units, bodies, titles, prompts, task IDs and origins are all excluded.
  - DEV also excludes everything fitted or inspected in round 2: `family_train_v2`, `family_dev_candidate_v2` and the legacy WSP fit worlds.
- **Verification:** `r3_data.verify` trusts no state from `prepare`. It rebuilds every cross-owner index from the output and rebinds every paragraph byte-for-byte to its official row and index. It also rechecks unit spans, the windows, the query floors (64 TRAIN and 16 DEV per world), and the ownership maps against the audit.
- **Structure gate (opus NB-5, agy B2):** on TRAIN head-eligible tasks, at least 50% of labelled positive regions must have a witness that is *not* a positive unit. This gate is measured on CPU before any training. SMOKE's pooled rate is 64%. If the gate fails, the study stops; the data is not tuned until it passes.

## 3. Stage A: the joint identity-repair arm

- **Objective (label-free):** for each TRAIN atlas `(world, query)`:
  - `s_r` is the final-layer state at region r's scored slot.
  - `t_r` is the frozen standalone Laya state of r's witness text: `[CLS] text [SEP]`, mean over content tokens.
  - Loss = cross-entropy over `cos(centre(s_r), centre(t_k)) / 0.05`, with k ranging over all regions of the same atlas. Each region's own target is the positive; the others are the in-atlas negatives. Centring subtracts the atlas mean, which removes ModernBERT's shared anisotropic direction (opus N3).
  - No task label enters the loss. A listwise ranking term is deliberately omitted, so that any K1 change is attributable to identity alone.
- **Schedule:**
  - 128 updates; each update is one atlas drawn from a seeded (371) permutation of all TRAIN `(world, query)` pairs, so no atlas repeats.
  - AdamW, weight decay 0, gradient-norm clip 1.0.
  - Per-tensor learning rate = 0.01 × a reference RMS: the initial weight RMS for the weight, and Laya's token-embedding RMS for the bias.
  - The forward pass uses non-reentrant checkpointing.
- **Selection, on fresh DEV only:**
  - Checkpoints are taken at updates 0 (the frozen start), 32, 64, 96 and 128.
  - The DEV metric is mean centred top-1 identification over 8 hash-chosen queries per DEV world (24 atlases, all regions each).
  - Selection picks the highest value, with ties going to the earliest step. Step 0 can win, in which case K1 is judged on the WSP initialization itself.
  - SMOKE is never read by the trainer.
- **Budget:**
  - Queue reservation ≤ 900 s wall per arm, inside the authoritative 14,400 s ledger.
  - Feasibility (K3): `min(queue_deadline, queue_start + 360)`.
  - 6 GB VRAM declared, 8 GB host RAM, the 57.5 GB self guard, and `thermal_pace(82)` after every update.
- **Integrity checks before update 1:**
  - The full-atlas canary runs under no-grad. It checks per-layer masks and RoPE, joint remote sensitivity, exact independent isolation, canonical-order permutation equivariance and witness binding, and rejects any non-finite value.
- **Integrity checks on every update:**
  - The loss, gradients and parameters are finite.
  - The encoder receives no gradient.
  - On the first update, both tensors must have a nonzero gradient and a nonzero FP32 delta.
- **Integrity checks after the run:** the backbone hash is unchanged and the delivered exposure equals the manifest's target.

## 4. Kill bars (frozen)

**K1, identity.** K1 is judged on the selected Stage A checkpoint using the 96 regions frozen in the round-2 WSP receipt `wsp-44e4f72a…` (32 per corpus, 48 marked-positive).

- **Clean versus wrong:**
  - The "true" cosine compares the clean scored slot with the in-frame text target: the witness's text placed at the focal option, with the other regions as soft tokens.
  - The "wrong" cosine replaces the focal witness with the next region's witness. This is the frozen round-2 definition.
- **Pass requires all of the following:**
  - true > wrong on **≥ 77/96** regions overall, and **≥ 23/32** in each corpus;
  - the median of (true − wrong) is **≥ +0.03**;
  - centred top-1 identification is **≥ 48/96**. The candidate set is the focal region plus 31 other regions chosen by hash order. Slot states are centred by the atlas mean and the 32 standalone targets by their own mean.
- **Reporting:** the same numbers are reported at step 0 as the frozen-start comparator.

**K2, task value.** Scored once, on SMOKE at U = 100, with the frozen α = 0.05 unit lift.

- **The head is closed-form, with zero SGD:**
  - It is a weighted ridge with intercept, fit on the trained projector's slot states for TRAIN head-eligible tasks, with every eligible task included.
  - Positives are regions that contain a sentence of an official supporting paragraph holding the hop answer.
  - Negatives are regions that contain a same-task distractor sentence and no unit from the task's supporting paragraphs.
  - Mixed regions are unknown and are excluded. The head-eligible floor is 60 tasks, with at least 16 per scale.
- **Pass requires all of the following:**
  - **≥ 41/72** complete;
  - **≥ best single control + 3**, where the best is taken over all eight non-oracle S1 controls (flat dense, BM25, deduplicated union, RRF, region centroid, region max-witness, unit max-witness and unit centroid). That best is currently 38;
  - **≥ trained matched independent + 2**, decided after Stage B;
  - no corpus more than 1 complete task below flat dense;
  - zero authority needs lost against flat dense;
  - zero-overlap needs ≥ flat dense;
  - at 2,048 delivered tokens, complete ≥ max(25, the best control at equal tokens).
- **Precision:** BF16 and FP32 top-100 overlap is checked on the first task of each corpus. If any corpus is below 95, the scored path becomes FP32 for the whole SMOKE read, with the head refit on FP32 features (codex R2-6). This is predeclared and reported with its cost.

**K3, feasibility.** The first 8 updates must finish within 360 s of the queue start, and each arm must finish inside its reservation. Otherwise the arm stops and its partial receipts are kept.

**Outcomes:**

- **K1 fails:** close the frozen-Laya single-soft-token reader as a representation ceiling. Record the next options: multi-slot region codes, and hop-conditioned reading. Stage B is not run. This is an informative negative, not a bug.
- **K1 passes but the absolute K2 parts fail:** Stage B is not run, because K2 cannot pass. The finding is that identity was repaired but task value was not.
- **K1 passes and the absolute K2 parts pass:** run Stage B, then make the final K2 decision.

## 5. Stage B: the matched independent arm

Stage B is identical to Stage A except for `independent=True`: each region is read in its own `[question, slot, SEP]` sequence. It has the same initialization, data, schedule, objective, selection rule and reservation cap. Its launch manifest must pin the Stage A decision receipt with `stage_b_authorised = true` on the same study hash. The K2 margin is joint minus independent, in complete tasks at U = 100. The fixed-focal partner intervention is reported as a diagnostic: the raw focal logit delta, plus the rank with all other regions and the z statistics frozen at the clean pass. It is not a gate, because adjudicated dependency pairs do not exist (codex R2-4).

## 6. Total resource bound

The cap is ≤ 1 GPU-h in total:

| Step | Wall cap |
|---|---|
| Encode (zero SGD) | ≤ 600 s |
| Stage A train | ≤ 900 s |
| Stage A eval | ≤ 600 s |
| Stage B train | ≤ 900 s |
| Stage B eval | ≤ 600 s |
| **Total** | **3,600 s** |

Only the two training reservations are charged to the training ledger.

## 7. Custody

- **Stage order:** `freeze-protocol → freeze-data → encode → atlas → init → freeze-study → launch-manifest → (coordinator: plan decision, review, queue) → r3_train → evaluate → decide`. Every stage verifies its parent manifest recursively, including the runtime.
- **Freeze files:** they are versioned (`R3_*_FREEZE_v{N}.json`). Any change after a freeze gets a new version, and frozen bytes are never edited.
- **Receipts:** each stage writes a stub before any hard exit. Artifacts are published by an atomic rename.
- **Resume:** it uses a cadence checkpoint that is bound to the arm, the study, the backbone and the schedule. Each resume is a new attempt with its own manifest, its own argv and its own target exposure.

## 8. What this does not test

- Answer quality.
- Revision.
- Late-chunked banks: P10 is a separate, later step (FIX_ROUND3.md §5), not a confound inside the identity test.
- Generalization beyond MuSiQue-trained identity. TRAIN is MuSiQue-only, while K1 is measured on Dolphin, MuSiQue and ICICI.
