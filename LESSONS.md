# Empirical Lessons Carried Forward (2026-12-01)

Distilled from the archived work on `archive/pre-reset-20261201`. Keep these constraints in mind when designing the clean Latent Atlas from scratch—they separate real bottlenecks from dead ends.

## What Actually Helped

1. **End-to-end Atlas-then-Search can help when search budget survives.** On public code tasks where follow-up budget remained available, atlas-guided search beat blind search (`12–0–5` overall, `+45%` exact cited-span recall).
2. **Contextual/late encoding improves hard-evidence reach.** Encoding units in document context lifted zero-word-overlap reach (`6 → 18/24`) and regulatory authority reach (`4 → 11/16`) at `U=100`, though complete-set gains were not yet statistically significant.
3. **Exact source pointers remain non-negotiable for verbatim facts.** Approximations/gists blur exact numbers, clauses, and edge cases; exact facts must stay behind verified raw `open(pointer)` reads. *The Atlas approximates structure and orients; raw source verifies.*
4. **Persistence mechanics work cleanly on CPU.** Pretrained bi-encoder span persistence (`gliner_resident_v0`: `0.0` cold/warm logit diff after restart) and spectral whole-corpus recurrence (`joint_corpus_v0`: `648/648` exact walk parity) proved the persistence/custody seam itself is solvable—the real bottleneck is **semantic representation and reader competence**.

## Dead Ends and Structural Ceilings (Do Not Repeat)

1. **Rigid domain-engineered pipelines do not generalize.** Hardcoding RBI/RFC regexes, fixed 4-channel edge taxonomies, 6-dim authority heads, and rigid 5-section map templates produced massive brittle code that still failed to beat blind search.
2. **Shallow independent-chunk approximations fail globally:**
   - Frozen rank-128 PCA lost `-12.7 pp` @20 against full dense retrieval on the 19k-passage MuSiQue global union; fixed dense+PCA RRF also regressed at every cutoff.
   - Spherical k-means over frozen chunk embeddings lacked cross-document structure and did not beat blind search in Atlas Iterations 1–3 (`15–40–32` in Iter 2; `11–29–10` placebo in Iter 3).
   - Naive pooling/projection collapsed passage identity (zero-SGD soft-token reader lost to dense `28/72` vs `38/72`; wrong witnesses outscored true ones on `58/96` regions; Co-Evolution V1 failed the 80% identity bar on ICICI).
3. **Residual-norm stopping and "sound" skip bounds are false closure.** Both `atlas_transport_kernel` (`126/426` stops at `tau=0.25` missed required links) and low-rank probes proved small projection residual does **not** certify coverage or absence. Always treat gaps as hedged/uncalibrated unless an explicit universe is exhaustively checked.
4. **Weak readers invalidate downstream persistence claims.** Off-the-shelf zero-shot relation heads (`gliner_relation_v0`) scored `0/13` even on full text, and local `Qwen3-0.6B` scored `0/18` on composed multi-hop screens. Verify reader competence on the task *before* attributing failure or success to memory.
5. **Planner vs. writer map exposure matters.** Showing noisy map excerpts directly to the final writer hurt groundedness (`-0.74` when `[M01]` was cited in Iter 2; HotpotQA F1 dropped `0.607 → 0.233`, with `-0.440` from worse opened evidence plus writer distraction). Exact opened spans must ground final claims.
6. **Single-panel compression breaks under compositional revisions.** Compressing a world state strictly to its current single-query/single-factor response subspace destroys nullspace distinctions needed when a second factor changes later.
7. **Always test against honest, simple controls:** blind search at equal full budget (map first, never leftover slots), full-rank random bases (which tied neural `joint_prose_v1` `256/256`), and document-cluster-disjoint splits (where closed-form log-fitted map scorers failed to beat shuffled/identity controls).

## Process Lessons

- **One folder, one branch, one source of truth.** Never scatter worktrees, cross-repo imports (`moonshot-sutra`), external junctions, or conflicting rulebooks.
- **No autonomous review/spec loops churning without object progress.** Keep code small, self-contained, and directly tied to proving whether the free-flowing Latent Atlas makes a harness measurably better.
