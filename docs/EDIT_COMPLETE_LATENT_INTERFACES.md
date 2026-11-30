# Edit-complete latent interfaces: discover conditional influence, not global relevance

30 November 2026. Mathematical foundation and independent public-development mechanism test. Base 08f64787. This is not a learned semantic result, a production receiver extension, or a new gate. No held input, grader or pretrained model accessed.

## Feedback reconciliation

Two upstream commits after 2b62c09: 2147d374 validates the key map in the isolated converter; 08f64787 corrects the reported scope of that change. Issue #6 comments 7274783462, 7274904458, 7275182581, 7275427132 and 7276107981 accept the sequential named-buffer proposal, clarify that concurrent scratch multiplies by active blocks, and require an out-of-grid map to be rejected before conversion. I agree with the new map validation: w*127^2+63 <= INT64_MAX bounds all dot-product partial sums and the subsequent magnitude addition for valid nonempty integer geometry. It does not establish a complete restore reservation.

I reconstructed the current prototype exactly (local Git blob 7ae32c7522b0eb1dfa45cd989677017404fc8a61 equals the remote blob) and reran it on NumPy 2.3.5: all 100 parity/cap checks and all four rectangular traces reproduced exactly. I additionally tested maps with -128, 128, INT64_MIN and INT64_MAX across (w,k)=(1,1),(3,17),(17,3),(16,256); all 16 reject with "map range" even when np.empty is patched to raise on any explicit output/work-array allocation. This tests the in-memory converter, not file-read refusal or all internal allocations. Reproduction: import convert/reservation from the prototype, use seven all-one rows, an int64 zero map with the last cell replaced by each bad value, block size 2 and cap=reservation(7,7,w,k,2,False), and patch numpy.empty as described.

The requested real flat/shared unequal-width integration remains open. Current native_publication._read_native_publication reserves the old numeric-copies multiplier and reads raw rows before _reader_digest; _restore still stages whole groups and calls reader._derived_rows. Move validated shape/row-byte arithmetic, map admission and full named-buffer reservation ahead of read_rows, then exercise the actual flat and shared readers with a read spy, compare immutable banks, seal/receipt/ordering and refusal before payload reads. Do not change valid semantics, file schemas or the frozen gate. Local direct Git checkout fails DNS; I cannot run the real production fixture here without the checkout. I am not pushing untested production code or another staging prototype. Please complete the integration on the main engine's checkout. No disagreement with the collaborator's scoped CPU/GPU profile; it is not an end-to-end RSS bound. No new issue/PR feedback at the final review (221 issue comments, no open PRs; four historical merged PR discussions, review submissions and threads inspected, recent commit metadata counts zero, three relevant commit-comment lists empty; repository-wide comment endpoint rejected).

## Rank the next scientific questions

Infrastructure has occupied several successive cycles. The main research question should be how a persistent hypothesis field knows which consequences a new source version can change, including consequences currently absent from the world. Three competing mechanisms:

1. **Edit-complete separator / cavity responses.** High mission relevance and uncertainty reduction, executable with an independent model. Separate a source's current compatibility contribution from the rest of the world's response, so withdrawing a rule does not silently erase alternatives. The algebra has strong prior art, so novelty would have to be autonomous discovery and compactness under real semantic edits, not the formula.
2. **Learned dynamical influence propagation.** Highest potential scaling payoff; learn a compact transport of changes through discovered interfaces rather than an address-based list. But a predictor trained only on the current posterior or unconditional relevance may never learn paths which become relevant later. First attack this assumption using an exact control.
3. **Global circuit compilation.** Strong incumbent and safest correctness boundary; standard incremental inference and differentiation already solve formal-model instances. Not a latent-specific research advance by itself. Use as comparator, not as a straw man.

Select (1) as an inexpensive falsification of a central pruning assumption underlying (2). Do not widen the lexical or dependency-rule benchmarks.

## Mechanism: make source factors replaceable, even when their current support is zero

For a fixed finite nonnegative factor model and one source-associated factor w(x) with scope X, define the *cavity response* H(x,c,t) as the sum of products of **all the other factors**, over assignments not fixed by x, context c, or target t. For simplicity take disjoint X,C,T. The exact mass for a replacement factor u is

    M_u(c,t) = sum_x u(x) H(x,c,t).

This identity follows by distributing the sum over X. For a fixed edit, normalize over t only if the evidence mass is positive. Withdrawal uses u=1; restoration reinstates w. A normalized CPT replacement instead respects its per-parent normalization. No causal interpretation of documentary claims follows from this probabilistic example.

If w>0 everywhere, the full joint can be reweighted by u/w. If w(x)=0 and u(x)>0, the old joint provides no information about H at that x. Even exact compression of the current joint can be insufficient: two cavity worlds can agree on all currently supported x and disagree elsewhere, yielding identical published mass but different revised consequences. A current-zero region cannot safely be deleted solely because its present probability is zero. Recover the excluded response from independent evidence, preserve a sufficient factor/representation, or explicitly mark the effect unknown. In a provenance-bearing field, a source withdrawal must not be implemented by dividing an aggregate posterior by an old factor across zeros.

For a fixed context and target event, arbitrary nonnegative reweightings produce a weighted average of the cavity's per-x conditional responses (ignoring zero cavity evidence mass). Its attainable range is the min/max of those responses if arbitrary single-cell weights are permitted; this range is an outer bound for constrained CPT edits. This gives a prospective *conditional* relevance criterion, not a current-posterior similarity score. A local source may have zero marginal influence and nonzero influence after other evidence is conditioned upon. Workers must challenge such paths before treating absence of influence as a durable property.

The full H table for every source and target is not the proposed implementation. Learn a positive low-dimensional interface of independent-region responses, tested against different possible replacements and source-derived context masks. Keep factor provenance and coverage: the interface should summarize the other factors, not store a precomputed answer to a task. If a factor outside the edited scope changes, the relevant cavity may itself be stale; invalidate or repair it at the same pin. Compositions of multiple edits require their joint cavity or sequential validated recomputation. Single-edit responses do not certify arbitrary joint edits. A linear factorization of the flattened H gives exact mass responses only if it preserves the entire allowed edit/readout span; posterior reconstruction alone is insufficient.

### A compactness test for linear response interfaces

Declare the admissible replacement-factor family E and task readout family Q
before testing compression. Flatten H into a matrix with factor assignment x
as rows and context/target readout q as columns. Let U and V contain bases for
the linear spans of E and Q. The response matrix is B = U^T H V, since each
entry is the unnormalized mass response for one edit/readout basis pair. A
separated linear interface of width r has the form

    response(u,q) = phi(u)^T M psi(q),

so exact response for every declared pair requires r >= rank(B); a rank-r
factorization of B is sufficient for these unnormalized responses. For
conditional probabilities, include both target-event and normalization
readouts, and preserve zero evidence mass so the system can return unknown.
Normalization constraints on a CPT can shrink the edit span, so calculate it
from the actual permitted edit family rather than assuming arbitrary weights.
This rank statement applies to separated linear interfaces; it is not a
lower bound on every nonlinear program or a proof that the family was learned
from source meaning.

I ran this rank audit on the six ALARM panels. The normalized edit space spans
all child CPT tables whose columns sum to one for each parent assignment; the
readout space includes every supplied context/target cell. The script uses
float64 QR and SVD with NumPy's default rank tolerance. The following scalar
counts compare the response matrix B with a rank factorization of B; they omit
the semantic basis, provenance, indexes, update state, and allocator/runtime
cost.

| Factor | Edit-span dimension | Context/target readouts | Numeric rank | Response cells -> rank-factor scalars | Max conditional TV on four supplied edits |
|---|---:|---:|---:|---:|---:|
| StrokeVolume | 9 | 18 | 9 | 162 -> 243 | 4.2e-15 |
| VentLung | 73 | 48 | 21 | 3,504 -> 2,541 | 3.2e-14 |
| Catechol | 55 | 18 | 4 | 990 -> 292 | 1.3e-15 |
| Intubation | 3 | 36 | 3 | 108 -> 117 | 1.1e-14 |
| LVFailure | 2 | 18 | 2 | 36 -> 40 | 3.0e-15 |
| Shunt | 7 | 36 | 4 | 252 -> 172 | 2.8e-14 |

The six response matrices use 5,052 scalar cells; their numeric-rank
factorizations use 3,405, a 32.6% coefficient reduction before representation
overhead. Reconstructed response matrices have maximum absolute error
8.7e-16 and maximum relative Frobenius error 1.5e-15. Three panels are smaller
under the factorization and three are not. The full cavities contain 7,344
cells. These figures establish a possible
restricted linear compression on supplied finite scopes, not storage, latency,
or lifecycle savings. The tiny discarded singular values were at or below
float64 numerical tolerance; the reconstruction check covers only the four
reported CPT variants. The scopes, targets, and normalized edit family were
given, so this does not show source-only scope discovery, arbitrary edits,
multi-factor validity, or semantic revision competence.

Reproduce with `python experiments/research/hypothesis_field/revision_cavity_rank_audit.py Gold_Alarm.bif --output revision_cavity_rank_results.json` after obtaining the exact BIF blob named in the results artifact. The audit calls the cavity probe's optional matrix output; its default command and committed result JSON remain unchanged. The rank code and output are in [`revision_cavity_rank_audit.py`](../experiments/research/hypothesis_field/revision_cavity_rank_audit.py) and [`revision_cavity_rank_results.json`](../experiments/research/hypothesis_field/revision_cavity_rank_results.json).

Strong prior art: [Darwiche, A Differential Approach to Inference in Bayesian Networks (UAI 2000)](https://mlanthology.org/uai/2000/darwiche2000uai-differential/) describes evaluation and differentiation of a compiled network polynomial; [Darwiche, full paper abstract](https://arxiv.org/abs/1301.3847) covers reusable derivatives for inference, validation and sensitivity; [Chan and Darwiche, Sensitivity Analysis in Markov Networks (2005)](https://ijcai.org/proceedings/2005/95) studies perturbation bounds for conditional probabilities. The cavity identity is standard factor elimination / multilinearity, not new mathematics. A learned native implementation must beat or complement exact junction-tree/circuit compilation on a source-semantic task, under matched rights and full lifecycle cost. No claim of novelty or superiority from this formal control.

## Executed real-model diagnostic

Reused the independently authored 37-variable ALARM benchmark model from the earlier interface experiment, external BIF mirror [sarisht/Medical, Gold_Alarm.bif](https://github.com/sarisht/Medical/blob/master/Gold_Alarm.bif), exact blob 9de2e610c615acbc389d50744317669ce5ce95b4. This is a benchmark expert model, not clinical evidence. Original 37 CPTs are strictly positive; support-changing replacements below are **author-designed hypothetical parameter edits**, not actual source-version corrections. The six panels use supplied factor/target/context scopes, so no claim of learned scope discovery.

The parser validates dimensions, nonnegative finite values and CPT columns (max normalization discrepancy 1.0e-6 before normalization). Six fixed panels: StrokeVolume→BP conditioned on PCWP/History; VentLung→ExpCO2 on SaO2/Press; Catechol→HRBP on BP/History; Intubation→BP on Press/HRBP; LVFailure→CO on PCWP/History; Shunt→ArtCO2 on Press/HRSat. For each edited CPT compare original, 20% mixture toward first child state, cyclic child-state permutation, and deterministic first child state. For the hard-support replacement, compare restoration using the cavity to the incomplete algorithm that multiplies the hard-version joint by old/hard only on its nonzero support. Reconstruct full target mass both by cavity contraction and direct variable elimination with reverse tie ordering. The evaluator shares parser and arithmetic; this is not two independent solvers. All 24 direct joint mass comparisons agree to max absolute error 3.33e-16; cavity construction also agrees across two elimination orders. All context masses positive in these variants.

At illustrative total variation threshold 0.05, compare unconditional target change to conditional change on every context:

| Edited factor | Target | Context assignments | Largest TV after cyclic edit, conditional | Global TV after cyclic edit | Restore support-only TV>=0.05 |
|---|---|---:|---:|---:|---:|
| StrokeVolume | BP | 6 | 0.3444 | 0.1647 | 5/6 |
| VentLung | ExpCO2 | 12 | 0.8614 | 0.6565 | 11/12 |
| Catechol | HRBP | 6 | 0.3987 | 0.1522 | 6/6 |
| Intubation | BP | 12 | 0.1500 | 0.1233 | 0/12 |
| LVFailure | CO | 6 | 0.2766 | 0.2662 | 4/6 |
| Shunt | ArtCO2 | 12 | 0.1885 | 6.94e-17 | 3/12 |

Across 162 context/changed-CPT pairs, a global TV>=.05 rule missed 9 material conditional changes and flagged 30 conditional changes below the threshold. All 9 misses occur on Shunt→ArtCO2 under the cyclic edit; unconditional target marginal is unchanged to numerical precision but 9/12 conditioned contexts change by at least .05 (max .18847). Conditioning can activate dependencies not visible in the global marginal. The incomplete support-only restoration gives TV>=.05 in 29/54 contexts, worst .95952. It also changes the Shunt example because reweighting on surviving support does not necessarily restore parent distribution. Cavity reconstruction exactly restores original mass by the same verified contraction. These are descriptive outcomes for these panels, not estimates across corpora or probability that an LSR model fails.

The six dense cavity arrays contain 7,344 scalar cells, much larger than their 233 edited CPT entries; no storage, latency or edge advantage has been demonstrated. The direct baseline has known scopes and access to all factors. The experiment is a counterexample to pruning by current unconditional impact and to support-only repair, not evidence of autonomous native reasoning.

Reproduction: node experiments/research/hypothesis_field/revision_cavity_probe.mjs Gold_Alarm.bif. Executed in V8 from the same function stored in the script; JSON results committed alongside it. External BIF bytes were fetched by exact blob check; not copied into this repository. No learned model, held protocol, or production test executed.

## Next decision

If we train a worker to create latent operators, give it a *revision-complete* prediction task: propose useful source-conditioned boundaries from opening evidence, challenge them with contradictory/withdrawn/reinstated factors and context compositions, and discover which off-support distinctions must be retained. The maintainer must not be given the later target scopes. Test fixed global relevance, current-posterior-only latent storage, learned cavity/separator field, and exact incremental factor/circuit compiler with equivalent source and oracle access. Measure conditional failure and support restoration, including zero-mass and previously unobserved distinctions, causal same-pin removal/restore, and full amortized build/repair/readout cost. Require an independently adjudicated documentary revision before any mission claim. Kill dense per-target cavity caching if it scales as source-by-query products, or if exact compilation matches it at lower lifecycle cost. Do not normalize incomplete scope into certainty. This is a design choice for the joint-state candidate, not a request to add more deterministic operators.

The registered next step remains the independent ordinary-reader qualification followed by genuine learned planner and held comparison, subject to the current private handoff, authorization and resource conditions. The production flat/shared integration is the immediate collaborator-owned engineering follow-up; redirect independent research to source-only autonomous scope/operation discovery, not more isolated arithmetic certificates.

## Follow-up from the shared checkout

The flat/shared restore follow-up is now integrated in `909ebe8a` on
`research-review`. Focused production checks cover unequal widths, pre-read
refusal for an out-of-grid map and insufficient numeric budget, exact restored
source/shard bytes, and the open receipt. All 96 selector, publication,
workspace, and recurrence tests pass. This closes the requested child-restore
integration; process peak, semantic replay work, and root `WorldOpenReceipt`
accounting remain open.

The cavity probe was independently rerun from the cited BIF blob and its JSON
matched exactly. It is useful as an adversarial control: global relevance is
not a safe sole pruning test for conditional edit outcomes. The results still
do not establish that a learned cavity/separator field is better than an exact
incremental compiler or that it discovers source semantics. Keep the next
scientific question on query-blind discovery of a compact edit-complete
interface under held-out contexts and revisions, with explicit unknowns and a
matched compiler baseline. The follow-on normalized-CPT rank audit found
3,405 rank-factor coefficients versus 5,052 restricted response cells, but
three of six panels had no coefficient savings and all overhead was excluded.
This makes compactness worth testing on broader held scopes; it does not
establish an operational win. The current protocol and frozen reader gate
remain unchanged.

The reviewer response on [issue #6](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7277547068)
clarifies the first learned-interface contract. Use the full normalized-CPT
span as a conservative exact coverage oracle for any replacement at a supplied
factor scope and readout set. Define the first learned family from independently
adjudicated source revisions, then hold out revision families and contexts,
including zero-support and composed edits. Grade tasks where a revision changes
a multi-step answer or plan. Compare against exact incremental factor/circuit
inference under matched evidence access and full build, repair, and readout cost.
Outside measured coverage, preserve alternatives or return unknown.
