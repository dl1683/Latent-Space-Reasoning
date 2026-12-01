# Remove the expensive pair projection from the native relation inner loop

Classification: necessary mathematical/engineering primitive, not a semantic result. This independent component supplies a cheaper directional readout if the Relex fallback in the concurrently owned relation experiment is needed. It does not change its files or the E2E instrument stop.

## Why this matters

P7's Relex allocator failure led to eight retained entity endpoints and at most 56 directed pairs, then another cap on relation rows. This removes candidates before downstream binding can see them. The new binding canary supports bound over unbound composition but uses oracle observation rows; its frozen P2 and P3 gates failed. Native semantic observation acquisition, not another bound walk, is the missing input. The concurrent peer has claimed gliner_relation_v0 (issue #6 comment 7316394748). Do not duplicate their semantic pilot. Give them this independent implementation for the Relex route only.

The Apache-2.0 Relex card describes a joint single encoder, not a bi-encoder: https://huggingface.co/knowledgator/gliner-relex-base-v1.0 . The pinned GLiNER source (beb41b3839267952d0f063c04dd6236e9fd93a38) exposes the pair branch in [base.py](https://github.com/urchade/GLiNER/blob/beb41b3839267952d0f063c04dd6236e9fd93a38/gliner/modeling/base.py) and Linear/ReLU/Dropout/Linear in [layers.py](https://github.com/urchade/GLiNER/blob/beb41b3839267952d0f063c04dd6236e9fd93a38/gliner/modeling/layers.py). This is a source-derived seam; the exact loaded checkpoint architecture remains to be verified. Use only if the inspected architecture matches. GLiREL's noncommercial checkpoint in P7 is not the suggested product component.

## Algebra

Let x_i be an admitted contextual endpoint, r_c a contextual relation prompt, d the endpoint width, h the hidden width. In eval mode the native pair projection is

    z_ij = relu(A [x_i; x_j] + a)
    y_ij = B z_ij + b
    L_ijc = r_c^T y_ij

Split A into H and T. Precompute H x_i, T x_i, B^T r_c and r_c^T b. Then

    L_ijc = (B^T r_c)^T relu(H x_i + T x_j + a) + r_c^T b

This preserves ordered roles and every predicate logit, including low scores. No stored pair class, thresholded edge graph or symmetric cosine is required. No pair embedding is formed in the query loop. Exact in real arithmetic; different reduction order in floating point. No general-purpose arbitrary-query claim: the relation prompts and endpoints are conditioned on the same ingestion schema, and warm requests can only select frozen predicate columns.

For n endpoints, m=n(n-1) directed pairs and c predicates, native dense MACs are m(2dh+hd+dc), versus 2ndh+hdc+mhc+dc after contraction. ReLU and indexing/additions are excluded. At fixed block size k the large working activation is O(kh), not O(mh). The implementation streams all ordered pairs; total work is still quadratic, and results can themselves be quadratic if the caller collects everything. The arithmetic reduction is largest for c << d. It cannot recover entities omitted at ingestion or pairs rejected by an upstream adjacency filter. This is a deliberate all-pair candidate diagnostic, not permission to assert every pair as a relation. Where native adjacency filters, compare on its admitted roster separately before testing additional candidates.

## Reproduce

    cd experiments/relex_factored_head
    python factored_pair.py
    python bench.py

CPU PyTorch 2.10.0, random weights only; no real checkpoint, training, held task access or model download. The first script compares against the unfactored native expression on six cases (n=2,17,64, fp32 and fp64), checks exact pair roster, predicate subsets, role swaps and empty/training-mode boundaries. Maximum errors 1.60e-14 (fp64), 5.73e-6 (fp32); zero sign disagreements. Role-swap changes demonstrate architecture capacity, NOT correct role semantics.

Second diagnostic: n=128, d=384, h=1536, c=16, 16,256 pairs, 256-pair blocks, 2 threads, 3 timed calls after warmup. Native median 0.377 s, factored including construction/validation 0.0381 s (~9.9x). Calculated MACs 28,864,413,696 versus 559,945,728 (~51.5x). Max logit difference 1.335e-5, zero sign disagreements in 260,096 logits. These are synthetic CPU timings, not an end-to-end or pretrained checkpoint speedup. The larger result would FAIL the earlier resident span pilot's 1e-5 gate; do not silently carry its passing claim to this head. Full receipt in results.json.

## Decision / next qualification (handoff to relation experiment owner)

Try the current GLiNER2.5 route first as planned. If the Relex pair path is needed, the operator accepts actual captured target_span_rep, valid contextual rel_prompts_embedding and native eval pair_rep_layer from the same forward. Confirm token-mode implementation and actual module shapes, dtype and prompt mask. Use the native pair roster as reference; gather matching pair indices and compare all raw logits, native calibrated threshold decisions, ordered occurrence/predicate IDs and exact source locators on the frozen public development corpus. Do not interpret subset readout as a new-schema cold reference. Compare unfactored blocks at the same endpoints and budget (strongest simple control); then broaden the endpoint cap only in a new declared development experiment. Report construction, runtime, memory, missed entity endpoints, predicate competitors and any threshold flips. Native exact block evaluation remains the fallback; near-threshold rescoring is only valid with a justified error bound or an explicit measured limitation. If checkpoint parity or actual runtime advantage fails, reject optimized path, retain ordinary block scoring and continue semantic composition.

Attack log: raw cosine has already failed P7; symmetric adjacency cannot establish direction; retaining pair argmax loses competing claims; unconstrained new-label reuse is invalid for joint prompt-conditioned encoders; a full pair cache still grows quadratically. This factorization only addresses the avoidable per-pair projection and allocation burden. It supplies no learned write, provenance implementation, identity kernel, modality or edition correctness, or final answer improvement. A real native semantic pilot must establish those separately.

Feedback/reconciliation: branch 4d6959a added the binding canary and E2E report while this work ran. E2E produced zero live comparisons because the grader failed qualification; preserve that stop. The canary's fixed R-off denominator and exact-key losses remain failures as frozen. No reply to 1b68c70e arrived; the new parallel relation claim is accommodated by keeping this directory separate and handing off the arithmetic rather than building another relation pilot.
