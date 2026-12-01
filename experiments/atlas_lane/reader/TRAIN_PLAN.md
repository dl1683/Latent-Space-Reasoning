# Atlas Reader training comparison

**Status.** Zero-SGD fix round. Both SGD arms require a passing frozen D2-v4 SMOKE result and fresh independent adversarial review of the data, training executable and plan. Use the lane ledger and the coordinator's approval process.

## Arms and data

Use the admitted source-disjoint MuSiQue official train, Dolphin Morgan and Dolphin Riley worlds from the canonical [WSP protocol](wsp/PROTOCOL_D2_V4.md). Pin the train artifact, raw origins, official snapshot, Nomic geometry, Laya weights and tokenizer, code, seed and every runtime setting. Keep Alex/MuSiQue/ICICI D2-v4 SMOKE as evaluation development data. After SMOKE only, use fresh dev families outside the training and SMOKE source pools. Freeze those before comparing checkpoints. Group by article family, persona/source provenance and revision. Audit normalized text, paragraphs, task prompts, origin locators and near-duplicate shingles. A missing or unresolved family audit blocks use of that fresh split.

| Arm | Trainable parameters and initialization | Individual GPU cap |
|---|---|---:|
| WSP | Closed-form affine lexical carrier, affine contextual layer-14 map, and affine final score head. Frozen pretrained encoder. | 1 hour, zero SGD |
| Random-init SGD | Same three affine tensors. Initialize each projector with a seeded norm-matched random map and the relevance head with a seeded norm-matched vector. Frozen encoder. | 1 hour |
| WSP-init SGD | The exact same three affine tensors from the canonical joint-witness WSP fit. Frozen encoder. | 1 hour |

Use identical examples, order, batch, objective, weights, injection and task/region layout for both SGD arms. Use BF16 backbone operations, FP32 trainables and fresh AdamW state, learning rate 3e-4, no weight decay, gradient clipping at 1.0, seed 371 and batch one task. Backpropagate through the frozen encoder without updating it. Use class-balanced per-task squared error on the same localized positive region targets as WSP. If resource qualification requires activation checkpointing, apply it to both arms with the same recompute settings. Report per-path trainable gradient norms, backbone integrity and completion at the largest common update count.

## Review and staged gates

1. **Before launch.** Require the independent reviews specified in the [design program](../DESIGN_PROGRAM.md). Freeze one clean executable, data/source receipts, timings, budget cutoffs and the exact parameter roster. Log any authorized job with active wall/GPU times, GPU-hours, tokens and numeric positions. No run may exceed one GPU-hour. The lane's aggregate cap still applies.
2. **Feasibility.** First eight updates or six minutes inside each arm's cap. Require finite activations, parameters, gradients in both bridges and the head, a frozen backbone, and correct loss/accounting on a tiny train subset. Resume the same arm only if all checks pass. Use the same 352-update ceiling and wall limiter within each GPU-hour for the remaining run.
3. **SMOKE.** Apply the exact D2-v4 U=100 gate from the [SMOKE protocol](PROTOCOL_D2_V4.md), with all five unit budgets reported. Pool complete deduplicated localized sets, zero-overlap hits and ICICI authority/withdrawal hits. Carry all-label unresolved counts, paired gains/losses and verified read charges. Compare flat dense, BM25, their alternating union and RRF separately. Compare joint versus a matched fitted independent-pair arm before attributing a gain to jointly conditioned regions. Any separately fitted diagnostic uses the same review and lane budget.
4. **Development only for qualifiers.** Run source-disjoint fresh tasks with independently adjudicated sufficient spans, wrong-role and unrelated-edit interventions, and repeat verified source opening under each revision. Compare equal-information text retrieval and iterative RAG in a shared harness at matched source limits. Score reference-free answers separately from proxy recall, and measure calls, exact input and output tokens, source bytes, latency and construction cost.
