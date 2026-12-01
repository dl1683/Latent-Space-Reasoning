# Mid-layer entity relation: attribution review and next decision (2026-12-01)

Classification: necessary component / experimental attribution. Source and published-receipt review; no frozen experiment execution, training, or D5 build. Reviewed head e22fbf779026c8996c0d9bb9f2713bbafaa7bb17 (four commits after cf00d565); line-ending restoration and training review are upstream, so leave all frozen files byte-identical.

## What is established

The [paired MuSiQue receipt](https://github.com/dl1683/Latent-Space-Reasoning/blob/e22fbf779026c8996c0d9bb9f2713bbafaa7bb17/experiments/atlas_lane/probes/ops/results/paired_a8_v3-musique_eval80_bge-small.json) gives these exact counts (recomputed from test_R20 times n_test_groups):

| Arm | Localized groups @20 (160) | Complete tasks @20 (80) |
|---|---:|---:|
| T off | 103 | 29 |
| exact key | 130 | 56 |
| iso @ .999 | 130 | 56 |
| ctx3 @ .7 | 129 | 55 |
| ctx3 @ .7 shuffled | 104 | 30 |

The ctx3 arm keeps 26/27 = 96.30% of the exact graph's *incremental* group hits over T off. The paired complete-task outcomes against exact key are 50 both correct, 5 ctx3-only, 6 key-only, 19 neither. The oracle choosing the successful arm per task would complete 61/80 (not a realizable equal-budget union result). The paired sign p=1.0 does not establish noninferiority/equivalence. These are localized answer-proxy groups, not adjudicated semantic paths or answers. Eight fit tasks and one development panel limit generalization. No new model result is claimed.

## Three material distinctions in the actual source

Pinned [ops_probe.py](https://github.com/dl1683/Latent-Space-Reasoning/blob/e22fbf779026c8996c0d9bb9f2713bbafaa7bb17/experiments/atlas_lane/probes/ops/ops_probe.py):

1. Lines 703–715, 770–782: key_spans creates one row per (unit, normalized surface key), pooling token states across all occurrences of that key within the unit. That is not a distinct occurrence or role binding. Lines 854–860 project matched span pairs into unit adjacency, then top-k and symmetrize. Lines 994–1007 propagate unit scores. Consequently the reported ctx3 result is **latent-key-induced routing**, not the same-binding composition test already assigned to ops3. The prior counterexample remains applicable. Mid-layer identity information is promising, but neither direction nor relation predicate is recovered here.
2. Lines 741–745, 779–790: the development span cache actually saves integer key IDs, an isolated vector table indexed by key, and keys.json (normalized strings). The contextual graph scorer does not compare strings (lines 812–822, 834–860), but "no strings are kept" is not true of the complete persisted development artifact. For a latent-only production arm, export only admitted occurrence codes, numeric state/locators allowed by the audit contract, and any necessary operator state; verify reload with the debug key inventory absent. Keep the key table in a separate evaluation-only artifact for the diagnostic below. Do not treat an integer-coded surface dictionary as learned identity.
3. Lines 844–856: the threshold-neighbor population determines eligibility (df, udf, and saturation) and weights *before* edges are projected to units. Different-surface matches can alter a same-key edge's weight/eligibility even when the different-key edge is later deleted. Therefore a single post-hoc edge mask is not enough to attribute semantic gain. Also similarity between different surface forms is not identity (P7 CPU diagnostic reports examples such as different years and places). Same surface forms can be homonyms. Treat both as noisy audit strata, never as semantic ground truth.

## Highest-leverage next discrimination (proposed, not executed)

Use the already cached contextual vectors and existing development split. No neural forward pass or SGD is needed. Freeze this as a separate diagnostic or an amendment through its owner; do not edit existing frozen runners/results.

For each directed candidate pair (i,j) BEFORE unit projection, preserve its numeric endpoint IDs, similarity, same-normalized-key audit flag, same-doc flag and eligibility/weight. Define H as the complete existing threshold-neighbor candidate list (including its existing top-64 saturation handling), Hs as same-key candidates, Hd as different-key candidates. Self matches count as in the original eligibility computation but are not cross-document edges. Evaluate two distinct interventions:

- **Edge-only attribution:** calculate eligibility/weights once on H, then select Hs or Hd edges at the pre-projection stage. Keep threshold, beta, decay, normalization recipe and read budget fixed from fit-selected full arm; build and top-k each masked graph separately. Include both full and off. This measures the effect of delivered edge classes conditional on full eligibility. Re-normalization/top-k interactions mean scores are not additive; do not interpret differences as unique independent causal contributions.
- **Eligibility attribution:** additionally rebuild the Hs-only population, eligibility, weighting and graph before selection. If comparing to exact key, calculate Hs with an exact within-key count (no approximate top-64 prefix) or explicitly label the restricted top-64 version; report the original saturation rule separately. This measures whether different-key neighbors changed filtering or weights, rather than actually supplied bridges. Keep full model configuration fixed. An Hd-only population needs an explicit self-match convention and is optional; do not silently change df semantics.

Measure complete-group/task counts, paired gains/losses versus exact key, and zero-overlap groups at identical opened-token budgets (and @20 units for historical comparability). Count edge overlap, weights, degree and candidate saturation per stratum. For a gained task, trace the added support to at least one specific candidate span pair; adjudicate whether the link is true identity/alias, a useful nonidentity association, accidental lexical similarity, or unresolved. This audit can use source text off the query path. For the learned arm use existing fit/test boundaries; do not choose a better layer on the 80 test tasks. A union/RRF control uses a shared deduplicated total budget, not one budget per arm. The 61/80 oracle number above is only motivation, not a prediction.

**Decision:** if same-key-only matches full contextual performance and the different-key arm supplies no verified unique support, retain the efficient exact/iso identity control and redirect effort to occurrence-sensitive relation extraction and binding. If different-key matches rescue verified support, investigate a learned compatibility channel with hard negative entities (same types, dates, homonyms), retain it as a routing channel until predicate-level tests qualify it. A single threshold should not be promoted to an identity relation: similarity is not generally transitive and co-occurrence is not predicate entailment. Directed role-pair composition must independently pass the existing canonical join, same-unit ambiguity, role swap, source removal/restoration and matched-budget controls. Query-blind writes remain proposals until validated against pinned sources and downstream tasks.

## Coordination / rolling feedback

- Issue #6 7306031758 accepts the packed-bank seam as narrow, corrects the provenance boundary (caller-supplied pins do not authenticate bytes), and requests real process-restart/native parity after the assigned binding pilot. Agree; do not duplicate that pilot or promote synthetic reload tests.
- PEERS.md confirms the binding counterexample was adopted; latest ops report shows mid-layer unit routing but does not implement the directed role-pair comparison. The attribution diagnostic above complements that assigned work rather than replacing it.
- Four upstream commits restore frozen bytes, add review notes, and extend review polling. Open issue #6 only; open PR list empty at review. No comments on cf00d565 or current head returned by commit-comment endpoints. Closed historic PRs not reopened by this review.
- Source/version/locator audit-only sidecar versus literal all-persistent-state-is-latent remains an unresolved scope distinction. No new claims on actual GLiNER restart parity, relation extraction, cross-document answer quality, or full-world maintenance. No training gate changed.
