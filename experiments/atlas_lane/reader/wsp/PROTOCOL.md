# Atlas Reader WSP arm (zero SGD), relaunch with sentinel item 9 fixes

**Question.** Can a closed-form bridge from Nomic atlas codes into Laya's (ModernBERT-large, `convaiinnovations/laya@44240c3b`) computation, together with a closed-form head fitted on source-disjoint TRAIN tasks, rank atlas regions so that complete evidence sets open at a smaller budget than the zero-fit controls? Fit receipts and costs are reported. Zero SGD is used. No base weight changes.

**What gets programmed (donor tensor → component → transformation).**
- *Laya encoder, all 28 layers + embeddings:* copied verbatim (strict key match, same loader as `reader.py`).
- *Input bridge `B_in` (768→1024 affine):* closed-form ridge or whitened Procrustes from normalized Nomic unit vectors to the mean of Laya's raw input word embeddings of the same unit text (content tokens only). This is the lexical target. It is kept as a control because the peer comment on issue #6 shows that it only measures lexical alignment.
- *Contextual bridges `B_L` (768→1024 affine, L ∈ {7, 14, 21}):* closed-form ridge or whitened Procrustes from the same Nomic vectors to the mean **contextual hidden state** of the unit text at the residual stream entering layer L (the output of `layers[L-1]`, content tokens, `[CLS] text [SEP]` frame). At inference, each region's soft position enters the input as `B_in(code)`. At layer L, its residual state is overwritten by `B_L(code)`. This injects mid-stack, a new graph edge: the atlas token enters the residual stream where the passage representation lives.
- *Ridge strength* is chosen from {1e-3, 1e-2, 1e-1, 1} × the mean Gram eigenvalue on a document-disjoint validation slice of the fit units, by mean target cosine. Labels are never used.
- *Region head `H` (1024→1 affine):* weighted ridge (binary least squares ≡ Fisher LDA direction) on Laya final hidden states at region positions. Per-task positive and negative weight is 0.5 each. Strength is chosen by leave-one-world-out recall of positive regions at 5% of regions, over TRAIN worlds only.
- *Zero-fit head:* cosine between the mean final hidden of the task tokens and each region's final hidden.
- *Native head graft:* Laya's own 2-layer refinement, type embedding and option scorer, copied verbatim and applied to region positions. This is out of distribution, because there are no option markers and no calibration transfer.
- *Controls:* raw Nomic cosine and whitened cosine (S1), plus a seeded random affine bridge with matched centered RMS and bias. The random bridge is applied at the input (`rand_in`), and at L14 with the same `B_in` placeholder (`rand_L14`). It gets its own fitted ridge head.

**TRAIN split (sentinel item 9).** The split is source-disjoint from SMOKE and from all D2 panels:
- *Dolphin morgan and riley:* other personas, with no Alex sessions. 96 hash-selected tasks per persona. Localized labels follow D2's fact-turn lexical proxy.
- *MuSiQue dev:* 2-hop rows after the first 100 2-hop rows, dropping any row that shares a paragraph title, paragraph text or question with that pool. 128 hash-selected rows are split into four 32-task worlds. Localized labels are the D2 hop-answer literal proxy, falling back to the whole support paragraph.
- *ICICI:* the 31-question bank has rules for exactly the rehearsal 28. The 3 remaining questions have no labels, so **0 ICICI TRAIN tasks** are used and ICICI is a pure transfer test.
- Train units whose normalized text equals any D2 panel unit are dropped. Tasks whose question equals any D2 question are dropped. Tasks with an identical gold-source set are deduplicated.
- Projector fit units are label-free, drawn from TRAIN world units plus hash-sampled ICICI documents outside the rehearsal slice.

**Evaluation (development only).**
- *SMOKE:* the frozen 72 tasks and atlases (`../SMOKE.json`, `../FREEZE.json`), with complete-set recall for source / localized / zero-overlap at 1, 3, 5, 10% of regions (via `smoke.rank_cases` / `smoke.summarize`).
- *P8 frame:* P8's 64-unit regions (`run1/p8_*.npz`) and its eval split (task-hash split 1). Fixed-rank region skip from 0.05 to 0.95 is measured against localized labels. **Bar:** P8 dense sphere, 25% region skip at 100% localized recall (Dolphin 50% is 179/181). The bar is beaten only if an arm keeps 100% localized recall at a strictly larger skip on every panel it has.
- *Fidelity:* 32 hash-chosen units per SMOKE corpus (label-free).
  - Target-space cosine of the projected vector to the true target.
  - Final-hidden cosine of the soft token in `[CLS] soft [SEP]` against the text path's mean final hidden, with a cyclic-swap identity control.
  - An oracle (the true target injected) as the one-token compression ceiling.
  - Decision-output fidelity: a single-region frame comparing `[CLS] task [SEP] region-text` with `[CLS] task [SEP] soft`, giving hidden cosine and Pearson/Spearman of the ridge-head score, over 4 tasks × 16 regions per corpus.

**Stop rule.** Any WSP arm that fails to beat raw cosine on SMOKE at 5% is a failed checkpoint. Its fidelity and P8 numbers are still reported as diagnosis.
