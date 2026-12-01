# Atlas Reader training plan (round 3, canonical)

**This plan supersedes the round-2 four-arm WSP-vs-random SGD plan.** All three round-2 reviews blocked that plan, and `train.py` and `r2_cohort.py` now refuse to run. The frozen protocol is [R3_PROTOCOL.md](R3_PROTOCOL.md), and the blocker map is [FIX_ROUND3.md](FIX_ROUND3.md).

| Item | Round 3 |
|---|---|
| **Question** | Is the round-2 identity loss (58/96 wrong > true) an optimization deficit or a representation ceiling? |
| **Arms** | Stage A: one joint arm. Stage B: a matched independent arm, run only after K1 passes and the absolute parts of K2 pass. |
| **Trainable** | One Layer-0 affine, `[centroid, witness]` (1536) → 1024, initialized by an intercept-free closed-form ridge with zero bias. The backbone is frozen Laya, and there is no L14 residual. |
| **Objective** | Label-free centred InfoNCE between each region's final slot state and its witness's standalone Laya text state, with in-atlas negatives at τ = 0.05. |
| **Data and splits** | MuSiQue official TRAIN rows, unitized and clustered exactly like SMOKE at 314/336/1,275 regions. There are three TRAIN worlds and three DEV worlds. DEV excludes every round-2 fitted or inspected source. |
| **Leakage guard** | All-match screening of paragraphs, fragments, titles and prompts. Exact families have a single owner. SMOKE and prior-split exclusions apply. `verify()` rebuilds the audit from scratch, with 0 conflicts. |
| **Held-out evaluation** | Selection uses fresh DEV identification only. K1 is measured on the frozen 96 SMOKE regions. K2 is a single read of SMOKE at U = 100 and at 2,048 tokens. |
| **Kill criteria** | K1, K2 and K3 as frozen in R3_PROTOCOL.md §4. |
| **Budget** | 128 updates per arm. Each training reservation is ≤ 900 s, charged to the shared 14,400 s ledger. The whole experiment, including encoding and evaluation, is ≤ 3,600 s. |
| **Launch** | `r3_run.py launch-manifest` writes the `training_budget` manifest and the exact queue line. The coordinator supplies the plan decision and the clean review. Only the main worker launches it, under the manifest's batch epoch. |
