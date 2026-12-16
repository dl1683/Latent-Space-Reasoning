# Empirical Lessons Carried Forward (2026-12-01, updated 2026-12-16)

Distilled from archived work and the December 2026 sandbox experiments. These lessons separate measured bottlenecks from proposed mechanisms. Current protocols and numerical results live in [`experiments/EXPERIMENTS.md`](experiments/EXPERIMENTS.md).

## Update, 2026-12-16: core unlock, scoring fix, and representation boundary

**Separate ranking from discovery.** In the [reported coding probes](experiments/EXPERIMENTS.md), convex IDF plus coordination favored common words and prose. Ordinary IDF with `bounded_rrf` (`c=8, coord=0.0`) raised anchored hunk recall at eight from 0.264 to 0.542 on 12 tasks. The [8B replay](atlas/benchmarks/embedding_engine_fusion.md) gained 132 complete sets on 720 questions at nominal caps. Without identifiers, all 15 arms missed complete coverage on all 12 coding tasks with frozen 33M `bge-small`. Test 0.6B–8B encoders for missing candidates and listwise local readers for candidates already reached.

**Measure the whole edit cycle.** After a read, pass verified `opened` receipts to suppress spans already inspected and use `follow_id` to follow a relevant lead. After an edit, refresh the snapshot and reverify receipts before continuing. Measure any savings over the full task. Wave-1C limits stale edit terms and checks collateral invalidation of `doc_hist` (`833e6a0b`).

## Assumptions ledger

Statuses apply only to the stated scope. **New** rows capture assumptions required by the next decision.

| Assumption | Status and evidence | What would falsify it |
|---|---|---|
| INT8 ONNX vectors can be reused across batches. | **Rejected in the reported probe.** `DynamicQuantizeLinear` drift was 0.019–0.027 at batch sizes above one versus 0.0 for `singleton_bs1`. | Recheck artifact-bound singleton parity after each model change. |
| 2048 B fits the 512-token window. | **Rejected.** Reported truncation fell from 69.0% to 0.089% at 1024 B. Separately, [560 frozen plans](atlas/benchmarks/portable_directory.md) retained 481 → 481 complete sets by eight serial calls (`f478e105`). | Check truncation and early evidence on each corpus. |
| More candidates resolve most ranking disagreements. | **Unsupported.** In 104/106 matched disagreements the losing pool contained all labeled sources. Compare [search interleaving](atlas/benchmarks/portable_search_session.md) and [Strict replanning](atlas/benchmarks/embedding_engine_fusion.md) (`289dbf2c`, `2bbec0a8`). | Compare pool growth against reordering at identical read caps. |
| One persistent, query-blind snapshot can serve many late text queries locally. | **SUPPORTED for navigation.** [G4] and [M-DRIFT] reused snapshots across tasks. | A supported orientation request needs raw-source access, remote inference or a query-specific rebuild. |
| Parser-free segmentation and indexing generalize across domains. | **WEAKENED as a quality claim.** Earlier code and prose results differed; [G4] covers one prose corpus. | A source-family-disjoint domain repeatedly needs domain-specific parsing to match simple controls. |
| Global compression needs source-addressable fine state to preserve arbitrary distinctions. | **SUPPORTED as a design constraint.** Pooling and projection lost identity; [H1-lite] further bounds the tested frozen representation. | At matched bytes, a global-only representation preserves arbitrary rare distinctions under identity swaps and late queries. |
| Contextual encoding can help surface low-overlap evidence. | **SUPPORTED in earlier bounded probes.** [G4] weakens transfer to a full Atlas advantage. | The gain vanishes against matched flat contextual dense search on new source families, including low-overlap evidence. |
| Additive moments and sparse graph transport should lead candidate routing. | **WEAKENED.** Centroids beat the tested moment route, selection discarded candidates recovered by diffusion, and [G4] failed its headline target. | A matched graph-off or centroid arm ties or wins after final selection, or shuffled topology retains the claimed bridge gain. |
| Frozen Atlas buys a material zero-overlap advantage over iterative hybrid. | **REFUTED for the [G4] +5 pp target.** Direction against both controls remains inconclusive. | A fresh positive claim requires a preregistered family-disjoint comparison that clears the margin and ordinary guardrail. |
| Atlas front-loading improves grounded live answers or reliably saves downstream work. | **WEAKENED.** Earlier efficiency results coexist with answer-score regressions; [G4] measured scripted retrieval, and the live pilot remains paused. | Paired live results show lower grounded correctness, or equivalent correctness with heavier downstream work, under matched tool exposure. |
| A pointer identifies verifiable bytes in one indexed generation, and approximate diagnostics have limited coverage. | **SUPPORTED within the tested custody boundary.** [M-DRIFT], [M-CHURN] and engine pin tests support it. | A wrong source or digest verifies, a mixed-generation result is accepted, or declared coverage misses a known witness in its stated universe. |
| Planner prose should guide inspection; exact claims should come from opened spans. | **SUPPORTED as grounding policy.** Prior writer exposure hurt groundedness. The marginal value of current planner prose is **UNTESTED**; [G4] did not isolate it. | With identical opened evidence, a blinded writer study finds a reliable groundedness gain from direct map exposure. |
| A small co-evolved local reader can supply grounded free-form guidance and abstain on missing evidence. | **UNTESTED at the capability gate.** The oracle ladder was eight cases, and the V0 prototype has binding and generation weaknesses; [H1-lite] does not settle reader competence. | A competent raw oracle succeeds while the latent reader repeatedly fails fixed-pointer content swaps, absent-evidence cases or revision controls. |
| The pointer ranker must win before any reader experiment is informative. | **WEAKENED as a sequencing assumption.** [G4] scores evidence discovery and leaves evidence use unresolved. | A fixed-pointer clue arm improves grounded live answers despite flat pointer recall. |
| Weight-space programming is a viable adaptation route, and simple closed-form recipes should transfer. | **WEAKENED as a default.** [H1-lite] trailed selected text feedback by 14.7 pp, [H1q] missed its midpoint by 2.6 pp, and [C-ORIENT] lost 16.7 pp at matched time. | A candidate loses to unedited, shuffled or training-free controls, or a local gain degrades global paraphrase, revision or retrieval behavior. |
| Read-free seed feedback offers an Atlas-specific improvement. | **WEAKENED.** [R1v] improved Atlas over itself at matched opens, missed the hybrid target and lost the time-capped replay; [H1q] also showed seed dependence. | Matched hybrid gets the same gain, or the gain disappears when serving time is charged. |
| Static privacy memoization materially reduces orientation latency. | **REFUTED for the tested wrapper.** [Latency A/B] passed output identity on 744 pairs but ran 28.8 ms slower. Ingest-time precomputation is **UNTESTED**. | A future ingest approach fails output identity or its registered savings bar with query-specific scrubbing intact. |
| Changed-source indexing is local, with only nearby encoding windows invalidated. | **PARTIALLY ADDRESSED (rechunking stays whole-file; unit-vector reuse shipped).** [M-DRIFT] predated `c73aaa13`; `c73aaa13` now reuses unchanged unit vectors by content address on the fixed CPU FP32 recipe ([Reuse]), while an ambient reduced-precision guard remains unmerged and local-window invalidation remains a proposal. | A proposed windowed implementation diverges from full-source re-encoding outside its invalidation boundary, or reuse keys collide across precision modes. |
| Fixed-epoch updates preserve final rebuild recall and exclude withdrawn sources. | **SUPPORTED on scored slices and accepted generations.** [M-DRIFT] and [M-CHURN] held final recall and custody; exact ranking equality is **REFUTED**. | A stale pointer is accepted, or a paired recall interval crosses the preregistered degradation margin at a measured checkpoint. |
| Incremental work stays a small fraction of rebuild, and retained storage stays close to rebuild. | **REFUTED for heavy-churn hurdles.** [M-DRIFT] supports a small-batch benefit; [M-CHURN] missed the quarter-rebuild hurdle and retained about 13× the disk. | A bounded-retention policy publishes within disk and cumulative-time limits across repeated cycles while preserving recall and reader handoff. |
| **New:** A drift warning identifies consequential retrieval degradation, and rotation restores it. | **WEAKENED as a quality trigger.** [M-CHURN] recommended rotation at recall parity; restoration remains untested. | Warnings repeatedly fire at parity, degradation arrives without warning, or rotation fails to restore a predeclared loss. |
| **New:** The paused live pilot can attribute an answer gain to orientation. | **UNTESTED.** [G4] is scripted; the live protocol still needs uncontaminated controls, balanced position, substantive answer text preserved during redaction, and strict citation grading. | The hybrid adapter changes planner-facing descriptions or performs Atlas routing, arm position predicts scores, redaction removes substantive answer text, or the parser accepts claims as citations. |
| **New:** Miss traces can distinguish candidate reach, selection, opening and evidence use. | **UNTESTED end to end.** Earlier graph receipts motivate the distinction; [G4] did not join every stage. | The trace cannot reliably join candidate span, verified open, cited span and claim across arms. |
| A model-native pin can support optional memory, repeated latent reasoning, safe writes and multimodal evidence. | **UNTESTED at end-goal scale.** V0 and native-state mechanism receipts provide controls, while [H1-lite] bounds only one fixed representation. | With matched compute and a competent oracle, a shared pin fails memory-off and content-swap controls, repeated writes lose unrelated facts, or cross-modal pointers fail region/time verification. |
| **New (2026-12-12 reflection):** A snapshot built from the same statistics as hybrid search can beat it on anchored evidence retrieval. | **WEAKENED.** In [G4], Atlas trailed iterative hybrid by 0.7 pp in zero-overlap witness recall (95% CI [−5.9, +4.3]); the registered +5 pp gain was ruled out. In a separate 20-question live pilot, prompt-matched lexical search won 11 paired judgments to Atlas's 9. | A preregistered comparison on fresh source families excludes a practically useful gain at equal opens. |
| **New:** The current evaluation panels measure the capability that distinguishes the Atlas. | **WEAKENED.** The reflection's question audit reports a panel of anchored questions. Performance on unanchored discovery remains unmeasured. | A natural discovery panel ranks systems the same way the anchored panels do. |
| **New:** Index-side keys written offline by a local model (context, answerable questions) add complete-evidence recall over strong hybrid search. | **UNTESTED.** Encode-time context improved hard-evidence reach in bounded probes. Generated index keys need a controlled comparison against strong hybrid search. | A precise interval excludes a useful gain, or shuffled or paraphrased keys of matched length reproduce it. |
| **New:** Independent top-k selection loses evidence that is only useful jointly. | **SUPPORTED as a mechanism.** On the public multi-hop router pilot the candidate frontier reached 62.5% of zero-overlap supports and the final top 10 kept 7.6%. Whether pair selection recovers it is **UNTESTED**. | A within-union oracle shows no complete-set headroom at the same open budget. |
| **New:** A one-shot orientation can anticipate the agent's second hop. | **WEAKENED.** Post-read searches use terms learned by reading, and agents made no second orientation call in 40 live runs. | A static first response matches an evidence-conditioned second response on second-witness recovery. |
| **New:** Closed-form maps on frozen pooled vectors fail because the needed information is absent. | **UNTESTED as stated.** The seed-conditioned map beat the question-only map by 10.1 pp and trailed text re-encoding by 14.7 pp, so representation loss, weak readout and wrong seeds are not yet separated. Closures cover the tested configurations, not the mechanism class. | A richer readout on the same vectors closes the gap to re-encoding. |
| **New:** Small-sample judged live A/Bs can steer design decisions. | **WEAKENED for small judged live comparisons.** Comparing the same version produced both wins and losses, and two judges agreed on 21 of 36 paired outcomes in a separate comparison. Use gold or deterministic metrics, paired and clustered analysis, and planned power. | Repeated same-version runs show a noise floor well below the effects being claimed. |
| **New:** Orientation latency of a fraction of a second matters for live agents. | **WEAKENED.** Live agent turns take seconds; scripted time-capped replays overweight serving milliseconds. | Live paired runs show answer or cost differences that track orientation latency. |

## What the 2026-12 sandbox experiments established

- **G4:** At eight opens, zero-overlap witness recall was 24.5% Atlas, 25.2% hybrid and 18.0% blind lexical; the +5 pp hybrid target was ruled out, and Atlas took 2.11× hybrid's wall time. [G4]
- **H1-lite:** The selected ridge operator scored 26.7% recall@10, 14.7 pp below selected text feedback, despite beating query-only and shuffled fitted controls. [H1-lite]
- **R1v:** Read-free feedback gained 7.7 pp over Atlas at eight opens and 3.1 pp over matched hybrid, but trailed that hybrid by 20.0 pp in the time-capped replay. [R1v]
- **H1q:** The fixed query-side recipe scored 31.0% recall@10 versus 31.6% for the stored-vector mean and missed the registered midpoint by 2.6 pp. [H1q]
- **Orientation latency and memo A/B:** Mean orientation was 182.2 ms versus 23.7 ms for one hybrid call; runtime memoization preserved 744 outputs but was 28.8 ms slower, leaving ingest-time precomputation untested. [Latency A/B]
- **M-DRIFT:** Three change batches matched rebuild recall at 66.5% complete-set and 40.8% zero-overlap; warm maintenance took 16.5 s versus 164.8 s for rebuild, with different pointer rankings. [M-DRIFT]
- **C-ORIENT:** The change-aware ridge adapter trailed change-aware hybrid by 16.7 pp at matched time and by an inconclusive 1.7 pp at equal opens. [C-ORIENT]
- **M-CHURN:** After 30 batches, maintained recall was 171/248 complete sets versus 170/248 rebuilt with tied 40.8% zero-overlap recall; cumulative time was 0.57× rebuild and retained disk was 138 MB versus 11 MB. [M-CHURN]
- **Orientation payloads:** On a fixed twelve-candidate menu over code development tasks, compact release-diff flags and the ordinary orientation reply each localized the changed function on 30 of 52 tasks within two opens, the flags at 36% of the input tokens. Only 31 menus contained a correct function, so candidate contents bound any presentation gain. [Payloads]
- **Routing configuration:** On one code panel, default routing surfaced 35 of 52 targets within twelve pointers, against 30 for flat dense retrieval and 23 for the configuration documented as recommended. Validate routing per domain. [Routing]
- **Coverage envelopes:** On a weak scripted docs menu, lexical coverage envelopes recovered five more target sources overall but increased opens by at least 26%; their strict stopping condition never fired. They behaved as a recall signal, not a stopping signal. [Envelopes]
- **Maintenance reuse:** One release transition reused 3,576 of 5,892 otherwise re-encoded units and cut maintenance wall time by 61%, with identical pointers. Scaling across churn regimes is unmeasured. [Reuse]
- **Stopping economics:** On a scripted 248-task evidence-completion replay at eight opens, perfect hindsight stopping at the first strict completion would save 22% of opens (446 of 1,984) but only 12% of input tokens, because later rounds carry less text. A stopping mechanism that keeps even a 10% token saving there can spend about 38 harness tokens per task. Bound an intervention's overhead against its token ceiling, not its open-count ceiling. [Stopping ceiling]
- **Selection over the frozen map is near exhaustion:** On spent code development tasks, no layer over the frozen snapshot beat its competent control or replicated across both panels. That covered choosing among reached files from what the harness had opened, deciding sufficiency from opened text with a small local reader, and short generated descriptions of candidate passages. Generated descriptions gained on one panel, but lost on the other to the original and to plainly embedded excerpts. [File choice] [Sufficiency] [Descriptions]
- **Citation frequency is not evidential support:** In one synthetic two-task trajectory, repeated co-citation reinforced an association both investigators had explicitly questioned. Keep qualifications separate from frequency and freshness. This shows a failure mode, not its prevalence.

## Reflection, 2026-12-12: what the record says

Encode-time context improved evidence reach in bounded probes. Structural cues and native memory showed signals in separate pilots. Several frozen-vector rerankers and fitted maps missed their strongest controls. Test whether offline enrichment or maintained cross-source relationships improve unanchored discovery against matched search. The current harness receives text and pointers. Model-native memory requires a reader that can consume the saved state. A source-local layer with a dependency-tracked cross-source layer remains a design hypothesis.

## Status, 2026-12-14: paused

The sandbox program is paused. Every test so far replayed saved runs or frozen panels. No live harness has yet been run with and without the map on cost to completion, the project's single objective. The trainable native reader has not been trained.

An outside strategic review of the full record named four causes, roughly in this order:

- **Process.** Confirmatory audit standards and repair caps were applied to exploratory prototypes. Reflection on a fixed timer then filled the waiting time with small replays on spent tasks.
- **Representation.** Every recent test reworked one frozen small-encoder chunk index, which is at information parity with hybrid search.
- **Evaluation.** Anchored, non-recurring questions, already-saturated file reach and scripted replays cannot show the value of a persistent map.
- **Decomposition.** The design made frozen pointer recall a gate before reader training, and the harness reaches the map only through text pointers.

The outside review is a hypothesis to test, not a result.

Next steps, in order of expected information:

1. A few supervised live harness runs with and without the map, read by hand, to measure where real cost goes: discovery or verification.
2. Native-reader training with fixed-pointer content swaps, matched answer termination and a competent full-text reference. The execution card is on the collaboration issue.
3. A benchmark of recurring investigations across real revisions, scoring reuse of verified derivations against conservative invalidation.

## What Actually Helped

1. **Earlier Atlas-guided search improved cited-span recall in a public code pilot with follow-up search available.** The paired record was `12–0–5`, with `+45%` exact cited-span recall. [G4] later ruled out the targeted zero-overlap gain over iterative hybrid on its scripted panel.
2. **Contextual and late encoding improved hard-evidence reach in bounded probes.** Zero-word-overlap reach rose from `6` to `18/24`, and regulatory-authority reach from `4` to `11/16`, though complete-set gains were not statistically significant.
3. **Exact source pointers remain non-negotiable for verbatim facts.** Approximations blur numbers, clauses and edge cases. The harness opens and verifies source spans through its native tools; the Atlas approximates structure and orients.
4. **Persistence and final rebuild parity are established on measured slices.** Restart and recurrence controls exercised persistence mechanics, while [M-DRIFT] and [M-CHURN] measured maintained-versus-rebuilt retrieval. Representation quality, evidence use, retained storage and cumulative update time have distinct gates.
5. **Keep a verified lead.** On [560 questions](atlas/benchmarks/portable_search_session.md), following the lead gained 62 complete sets for the directory and 63 for the graph. `follow_id` lets the host retain that lead across reads (`cc7fa8bf`, `5910366b`). `ReadSession` resumes verified ranges within budget (`98cfd746`).
6. **Separate storage from refresh cost.** [Fixed directory + `block4`](atlas/benchmarks/portable_subspace.md) used 15.70 MB plus manifest for 585/720 versus 589/720 FP32. In a separate [cached-vector growth run](atlas/benchmarks/portable_directory.md), two `Directory.extend` steps totaled 0.089 s versus 3.67 s for a refit.

## Dead Ends and Structural Ceilings (Do Not Repeat)

1. **Rigid domain-engineered pipelines do not generalize.** Hardcoded document regexes, fixed edge taxonomies, authority heads and rigid map templates produced brittle code that still failed to beat blind search.
2. **Shallow independent-chunk approximations fail globally:**
   - Frozen rank-128 PCA lost `12.7 pp` at 20 against full dense retrieval on a 19k-passage multi-hop union; fixed dense-plus-PCA fusion regressed at every cutoff.
   - Spherical k-means over frozen chunk embeddings lacked cross-document structure and did not beat blind search in the first three Atlas iterations.
   - Naive pooling and projection collapsed passage identity: a zero-gradient soft-token reader scored `28/72` against dense retrieval's `38/72`, wrong witnesses outscored true ones on `58/96` regions, and the first co-evolution prototype failed its 80% identity bar.
3. **Residual-norm stopping and skip bounds are false closure.** One transport kernel missed required links on `126/426` stops at `tau=0.25`; low-rank probes also showed that small projection residual does not certify coverage or absence. Treat gaps as uncalibrated unless an explicit universe is exhaustively checked.
4. **Weak readers invalidate downstream persistence claims.** Off-the-shelf relation heads scored `0/13` on full text, and a small local reader scored `0/18` on composed multi-hop screens. Verify reader competence before attributing outcomes to memory.
5. **Planner and writer map exposure are different interventions.** Noisy map excerpts shown directly to the final writer hurt groundedness and reduced one public multi-hop F1 from `0.607` to `0.233`. Exact opened spans must ground final claims.
6. **Single-panel compression breaks under compositional revisions.** Compressing state only to its current single-query response subspace destroys distinctions needed when another factor changes later.
7. **Always test honest simple controls.** Use blind search at equal full budget, full-rank random bases and document-cluster-disjoint splits. One full-rank random control tied the tested neural operator on `256/256` cases; closed-form fitted map scorers failed to beat shuffled or identity controls on disjoint splits.
8. **Avoid unconditional neighbor promotion.** [Corpus-adjusted promotion](atlas/benchmarks/portable_search_session.md) reduced complete sets from 439 to 432 of 560 (`51895395`).
9. **Do not refresh vectors alone.** [Current links recovered 58/64 changed assignments versus 0/64 stale](atlas/benchmarks/portable_subspace.md) (`9dfc9966`). Inspect old and new phrase counts before filtering. Crossing a frequency cutoff changes edges between untouched documents (`634301e5`).

## Process Lessons

- **One folder, one branch, one source of truth.** Avoid scattered worktrees, cross-repo imports, external junctions and conflicting rulebooks.
- **Tie review and implementation to object-level progress.** Keep code small and self-contained, and test whether the Atlas measurably improves a harness against strong controls.
- **Freeze engineering and scientific acceptance criteria separately, before coding.** Passing implementation checks only establishes readiness to test a hypothesis: the coverage-envelope probe passed all of its implementation checks and failed its scientific gate.
- **Bound the opportunity before building.** On the envelope probe's saved paired rows, a perfect hindsight choice between the two policies would have saved 3 of 331 opens. Compute such ceilings from existing trajectories before investing an engineering cycle.
- **Make trial runs check the instrument, not just the code.** One stopping probe ran in full while the reader gave the same answer on every prompt: the two scored answers together held under 0.05% of its next-token probability, and the trial run had already shown constant outputs. Trial runs now block the full run on such validity checks. [Instrument]
- **Scale governance to the stage of the work.** Keep hard, fail-closed gates for sealed data, hardware and billing safety. For exploratory probes, require one validity check, log edge cases as caveats, and run. A review cadence must not generate experiments just because compute or time is idle.
- **Run the live diagnostic before optimizing proxies for it.** Several cycles tuned offline replay metrics whose link to live cost was never measured.
- **Before spending a fresh panel, measure lexical overlap and the cheapest competent control.** Report how much each question shares with its target after projection, and require headroom over plain lexical search on the same candidates before crediting a learned or latent component.
- **Bind derived-state custody to pre-tokenization redaction, never post-hoc output scrubbing.** Any offline writer or latent derivation must read the exact sanitized serialization pinned to the snapshot's redaction-policy version, model/tokenizer, and authorization scope; a redaction-policy change invalidates derived state and forces rebuild from surviving sanitized inputs ([Descriptions]).

[File choice]: experiments/EXPERIMENTS.md#2026-12-13--picking-the-right-reached-file-from-what-the-harness-opened-dev-gate-fails
[Sufficiency]: experiments/EXPERIMENTS.md#2026-12-13--reading-the-opened-text-to-decide-when-to-stop-repaired-run-fails
[Descriptions]: experiments/EXPERIMENTS.md#2026-12-14--contextual-descriptions-for-choosing-among-reached-files-no-go
[G4]: experiments/EXPERIMENTS.md#2026-12-10--g4-atlas-first-vs-blind-lexical-vs-hybrid-search-on-multi-hop-qa-confirmatory
[H1-lite]: experiments/EXPERIMENTS.md#2026-12-10--h1-lite-a-closed-form-multi-hop-operator-in-frozen-embedding-space
[R1v]: experiments/EXPERIMENTS.md#2026-12-10--read-free-second-pointer-slot-mean-feedback-in-the-atlas-dev-screen
[H1q]: experiments/EXPERIMENTS.md#2026-12-10--h1q-query-side-seed-vectors-stored-at-ingest-train-panel-diagnostic
[Latency A/B]: experiments/EXPERIMENTS.md#2026-12-10--orient-latency-profile-and-static-term-privacy-precompute-ab
[M-DRIFT]: experiments/EXPERIMENTS.md#2026-12-11--maintain-incrementally-maintained-vs-freshly-rebuilt-snapshot
[C-ORIENT]: experiments/EXPERIMENTS.md#2026-12-11--change-aware-orient-adapter-beforeafter-change-features
[M-CHURN]: experiments/EXPERIMENTS.md#2026-12-12--maintain-under-heavy-churn-30-batches-topic-shift-epoch-rotation
[Payloads]: experiments/EXPERIMENTS.md#2026-12-13--orientation-payload-formats-on-a-fixed-menu-exploratory
[Routing]: experiments/EXPERIMENTS.md#2026-12-13--routing-configuration-preflight-on-code
[Envelopes]: experiments/EXPERIMENTS.md#2026-12-13--coverage-envelopes-do-not-help-a-scripted-search-stop-sooner
[Reuse]: experiments/EXPERIMENTS.md#2026-12-13--cheaper-upkeep-reuse-unchanged-vectors-in-maintain
[Stopping ceiling]: experiments/EXPERIMENTS.md#2026-12-12--cost-to-completion-against-a-stronger-harness-exploratory
[Instrument]: experiments/EXPERIMENTS.md#2026-12-13--reading-the-opened-text-to-decide-when-to-stop-invalid-measurement
