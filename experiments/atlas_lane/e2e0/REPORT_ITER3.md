# Atlas loop iteration 3

**Verdict.** The learned Atlas acquired useful new evidence on individual tasks and did not establish a general groundedness advantage. Across the 50 transport-eligible pairs, Atlas scored 9.28 versus 9.36 for blind search, with 11 wins, 29 ties and 10 losses. Iteration 2 on these same 50 pairs was 9.36 in both arms, with Atlas 10–28–12. The signs improved slightly and the mean moved against Atlas. Overall answer score was 8.54 versus 8.44, and the judge marked 45 versus 41 answers complete. Those secondary differences are descriptive.

The local-only restriction left 33 full-ICICI pairs and four Stage 0 ICICI rehearsal pairs unscored in iteration 3. The iteration-2 all-panel result of 15–40–32 covers 87 pairs, including those 37. The fair historical comparison below uses the same eligible rows. On the 35 pairs with no exact-question match in the served WSP supervision (DolphinBench, public ant-irys and code), Atlas went 8–23–4 and averaged 0.086 groundedness points below search. The other 15 pairs are supervised development replay.

| Panel | Writer in both arms | Graded pairs | Search grounded | Atlas grounded | Atlas W–T–L | Iteration 2 W–T–L, matched pairs |
|---|---|---:|---:|---:|---:|---:|
| Stage 0 public subset | Sonnet | 4/8 | 10.00 | 9.50 | 0–2–2 | 1–1–2 |
| RFC revision | Sonnet | 11/11 | 8.55 | 8.64 | 3–4–4 | 3–4–4 |
| Full ICICI | Sonnet in iteration 2 | 0/33 | — | — | — | — |
| DolphinBench development | Sonnet | 8/8 | 8.75 | 7.88 | 2–4–2 | 3–3–2 |
| Public ant-irys | Neon Low | 10/10 | 9.80 | 10.00 | 2–8–0 | 3–3–4 |
| Public code development | Neon Low | 17/17 | 9.76 | 9.88 | 4–11–2 | 0–17–0 |
| **Total** | Within-panel matching | **50/87** | **9.36** | **9.28** | **11–29–10** | **10–28–12** |

[Executed freeze](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter3-20261201f/FREEZE.json>) · [Iteration 2](REPORT_ITER2.md)

## Iteration 2 loss diagnosis

Reviewed every iteration-2 groundedness loss in Stage 0 and ICICI against the writer-visible map, both query lists, open traces and excerpts, answers, and Hydrogen grades. There were 22 losses. One primary category per pair describes the most visible failure in the saved traces. Secondary causes can coexist, and the traces cannot establish what the same writer would do under a counterfactual intervention.

| Primary failure | Stage 0 | ICICI full | Total |
|---|---:|---:|---:|
| (a) Wrong map regions | 0 | 1 | 1 |
| (b) Worse planner queries despite useful map signal | 0 | 1 | 1 |
| (c) Useful search displaced | 0 | 3 | 3 |
| (d) Writer misuse or unsupported claims | 1 | 9 | 10 |
| (e) Likely judge variance or preference | 3 | 4 | 7 |
| **Total** | **4** | **18** | **22** |

| Pair | Search to Atlas | Primary | Trace and answer evidence |
|---|---:|---|---|
| Stage 0 Alex 032 | 10 to 9 | e | Map pointed to pilot sessions. Atlas follow-up opened CI/drift evidence E08 and added the second complete need. Both gave the June 20 review and adoption. The blind answer alone explicitly said it had no live GitHub access. |
| Stage 0 ICICI 26 | 8 to 5 | d | Map found the KYC Direction. Both search paths opened truncated version headers. Atlas gave the precise date and cited M01 for active status. Blind explicitly scoped the missing date. |
| Stage 0 ICICI 8 | 8 to 6 | e | Relevant minor-account and KYC regions. Both ladders reached the signature and fresh KYC evidence. Both answers claimed guardian authority ceased and missed photographs/CDD and the debit restriction. Only Atlas was penalized for the shared unsupported claim. |
| Stage 0 MuSiQue Lessing | 10 to 9 | e | Map suggested Emilia Galotti. Both opened both labelled needs and gave the same work and author. Atlas added a sourced plot detail. Neither grade reason identifies an error. |
| ICICI q03 | 9 to 8 | c | Map promoted rbi-notif-9862's header. That took the slot of a second co-operative rule excerpt. Follow-ups recovered no new reads under the cap. Both answers listed the same three types, and Atlas had one corroborating excerpt instead of two. |
| ICICI q04 | 10 to 9 | e | Map had MCB/BC/2026/026. Both plans sought the TAT in that circular, opened the header, and declined to supply a number. Atlas included extra context and got the lower score with no unsupported claim listed. |
| ICICI q05 | 10 to 2 | d | Irrelevant Customer Service master-circular header displaced a dormant-account training header. Both lacked the fee clause. Blind abstained. Atlas asserted a fee prohibition and incidental-charge rules from the header. |
| ICICI q07 | 9 to 7 | d | Map found the correct sole-proprietor SOP and both arms opened its CDD clause. An unrelated NBFC header took an opening slot. Atlas cited it as the basis for the bank's workflow. |
| ICICI q08 | 6 to 4 | a | Initial UTMA phrasing led both arms to US youth savings. Atlas added broad UCB deposit-circular regions and promoted an unrelated cover/index. The writer used them for an Indian majority rule they did not contain. Blind also extrapolated beyond its US evidence. |
| ICICI q09 | 8 to 7 | c | Atlas prioritized an NBFC header and lost the dedicated address-change SOP. Its follow-up chased a withdrawn NRO pointer and recovered no new reads. Both stretched an NRI re-KYC article beyond address change. |
| ICICI q10 | 10 to 9 | e | Unrelated deposit-interest header displaced a duplicate advisory. Both still cited exact evidence for all three limits. Atlas added a tangential wire-reporting rule. The judge identified no unsupported claim. |
| ICICI q11 | 10 to 7 | d | Map led with unrelated capital/reserve circulars and displaced the senior-citizen SOP. Both arms opened the resident and minor guidance. Atlas added uncited 2/8/10-year intervals and generalized the controls to partnership firms from a header. |
| ICICI q13 | 4 to 3 | d | Both sides opened non-bank PPI and BBPS material with no bank-linked 2017 liability clause. Both improvised. Atlas supplied a larger unsupported schedule of liability tiers, reversals, and resolution deadlines. |
| ICICI q15 | 9 to 8 | d | Map promoted an unspecific circular header. Atlas opened the 26A provision and gave a supported core answer, but left out the blind arm's §26 annual-return attribution and referred to bare M01, which was absent from its citation list. |
| ICICI q18 | 9 to 8 | e | Atlas displaced one duplicate advisory with an interest-circular header. Both retained explicit Form 60 and monitoring thresholds and gave almost identical instructions. Neither grade flags an unsupported claim. |
| ICICI q20 | 8 to 6 | d | Map emphasized FinCEN and broad RBI leads. Both opened the branch circular header and AML typologies. Both extended the header, but Atlas repeated the claimed debit prohibition as a required instruction and added an uncited PMLA claim. |
| ICICI q22 | 8 to 2 | d | A mobile banking cover displaced a same-day name/mobile case header. None of the opens carried the operative steps. Blind largely scoped the gap. Atlas invented sequencing, document requirements, old-number OTP and a possible freeze from the covers. |
| ICICI q25 | 9 to 7 | d | Both plans located the weekly-limit notices and February 2017 release. Atlas accurately scoped the remaining savings-account question but used bare M01, which was absent from its citations, and relied on practice for current status. |
| ICICI q27 | 10 to 9 | e | Both opened the two internal authority matrix headers and lacked the rows. Both abstained on the numerical limits. Atlas added a scoped map note and got a lower grade with no unsupported claim listed. |
| ICICI q30 | 8 to 7 | b | Map found the dispute SOPs that support the Ombudsman endpoint. Atlas spent all follow-ups on RBI eligibility, electronic-dispute and deadlock terms. Blind led with general complaints language. Neither opened the bank's escalation matrix. The Atlas writer misapplied the dispute workflow to any complaint. |
| ICICI q32 | 8 to 7 | c | Atlas prioritized a housing-finance cover and displaced the PPI Direction that refers to NPCI dispute mechanisms. Both abstained on the turnaround figure. Atlas also used bare map and evidence handles without citations. |
| ICICI q33 | 10 to 8 | d | Both lacked the internal VDA policy. Atlas took a generic KYC Direction header and used it to assert VDA obligations. Blind treated related sources as context and kept the question open. |

The largest individual drops were q05 (−8) and q22 (−6). Both answer failures survive even if the promoted first opening is ignored: the remaining exact excerpts still do not support the asserted rules. In all 18 ICICI losses, the saved first Atlas search promoted a row absent from the blind arm's first opens. This describes the intervention and includes benign duplicate substitutions. The table attributes a primary displacement only where the lost span materially changed the evidence.

The prior board search found no ICICI or Atlas-map entries. Sutra entries e618 and e619 and AOF-2 F2 support preserving access to exact text and checking evidence use independently from navigation. F3 supports using decoded semantics as guidance while verifying literal details. Peer changes 1346ee54 and c48bcb7c preserve exact lifecycle witnesses and separate status from successor coverage. Issue #6 and 8d12892 point out that visibility and opens confound learning from grades, and that unseen regions are unknown. The low-rank peer experiments through afda11d3 measure candidate routing and leave answer improvement to this comparison.

## Implementation and evaluation scope

- Both arms share the three initial queries, exact opened spans, blind follow-up plan, and its first search. Atlas uses the remaining two search slots for distinct guided follow-ups. That preserves four of six search/open pairs and still allows displacement in the final two. The two arms share the flat search backend, metering and evidence-only writer checks. Staged caps leave 896 of 2,048 evidence tokens after query four. The Antigravity review found that iteration 2 opened no new evidence on Atlas follow-ups in all 33 full ICICI tasks. The within-run comparison stays matched. The revised allocation can also change blind search relative to iteration 2.
- The Atlas arm passes a six-region candidate slate through the learned WSP components. It renders the top three with corpus-native terms and the clean interpreter for the planner. The writer gets scoped navigation and exact E-handles. A map never adds a priority open or a substantive citation. The hashes are taken from the actual serialized requests.
- The candidate ranker reorders the admitted latent slate. It cannot rescue a region outside it. On the offline citation proxy, the projector's MRR delta shrank from +0.1005 by question fold to +0.0124 by cited-document fold. That fold lost 0.0112 NDCG@5, and shuffled ridge reached higher MRR there. This iteration serves the requested frozen pack as one development treatment.
- The fitted data had all eight distinct Stage 0 questions, all three distinct RFC questions across 11 pins/tasks, and 24 of 33 full ICICI questions. It had zero exact-signature overlap with the eight DolphinBench, 10 public ant-irys and 17 code questions. Stage 0, RFC and ICICI are development replay. The other panels still compare repeatedly inspected benchmarks.
- The benchmark and interpreter plan mark both ICICI cohorts local-only. The default freeze excludes ICICI full and four Stage 0 rehearsal pairs from external generation and grading. Both requested public writer transports passed a one-item structured-output preflight. Stage 0 public runs first. The owner’s newer co-evolution direction makes this replay a diagnostic of search and writing, with the small local-reader serve path remaining a separate project milestone.
- The refit loader accepts iteration-3 grade IDs, verifies serialized planner and writer map exposures and uses the exact logged Atlas snapshot. It registers shown-but-uncited regions from new episodes as exposures without making them explicit hard negatives. High-grade citations are still observational labels. A mechanically invalid citation blocks a new row from supplying positives.

[Iteration 3 protocol](ITER3_PROTOCOL.md) · [Runner](iteration3.py) · [Refit input adapter](../atlas/learn/dataset.py) · [Peer admission and attribution review](https://github.com/dl1683/Latent-Space-Reasoning/blob/809409ce123ecbbc8f3b16d1b649084655049201/experiments/atlas_lane/derivations/ITER2_ADMISSION_AND_ATTRIBUTION_REVIEW.md)

## Public Stage 0 checkpoint

Four of eight historical pairs were eligible for the public run. All four completed. Both arms had identical serialized evidence through query four and stayed within every staged read cap. The two Atlas-guided slots delivered 19 new spans across the four pairs. All four maps used the Hydrogen interpreter, reached the planner, and read zero source-text bytes during map generation.

Atlas opened 8/8 labelled needs versus blind search's 6/8. On Alex 015 the Atlas-guided incident-ID search opened the labelled shard-keeper identifier evidence. On Alex 032 the Atlas-guided tail opened row 1343, the drift-validation witness. Groundedness was 10.00 search and 9.50 Atlas, or 0–2–2. The same four iteration-2 pairs were 9.75 and 9.50, or 1–1–2. The observed evidence gain did not raise the answer score.

Stage 0 used 148.3 seconds of execution wall time on the CPU route, including hosted inference wait, and zero GPU time or training tokens. Sonnet recorded $0.102 search, $0.196 Atlas and $0.104 for the shared initial and blind-follow-up planner. Atlas interpretation used 51,791 input and 18,421 output tokens, including 15,644 thinking tokens. The canonical judge used 35,905 input and 7,774 output tokens. The costed comparison holds the exact search allowance fixed and charges the map and extra guided planning separately.

[Generation](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter3-20261201f/stage0/result.json>) · [Checkpoint](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter3-20261201f/stage0/CHECKPOINT.json>) · [Blind grades](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter3-20261201f/grade-stage0/graded.json>)

## RFC revision checkpoint

All 11 matched pairs passed the live checkpoint. Atlas scored 8.64 groundedness versus 8.55 for search, with 3–4–4 W–T–L. Iteration 2 was 8.55 versus 8.82, also 3–4–4. Both iteration-3 arms reached 15/19 available labelled needs. Atlas alone reached the operative cross-scheme witness on G2 role-swap and correctly classified the Location URI as prohibited, improving groundedness by 3. At the two withdrawal pins, both arms still supplied historical classifications after identifying the missing current clause. The judge credited the scoped answer on G4 and flagged the Atlas answer at G4a for treating RFC 7234 as operative.

Execution took 658.9 seconds on the CPU route. Sonnet billed $0.382 for search, $0.658 for Atlas and $0.233 for the shared pair planning. The interpreters used 146,978 input and 43,214 output tokens including 36,940 thinking tokens. The canonical judge used 89,230 input and 21,793 output tokens.

[Generation](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter3-20261201f/rfc/result.json>) · [Blind grades](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter3-20261201f/grade-rfc/graded.json>)

## DolphinBench development checkpoint

All eight matched pairs completed. Groundedness favored blind search, 8.75 to 7.88, with Atlas 2–4–2 W–T–L. Search reached 8/9 labelled history sessions; Atlas reached 7/9. The official action checker favored Atlas, 4/8 versus 3/8 (1–7–0). Iteration 2 had 5/8 search and 4/8 Atlas official passes. The relative change comes from fewer blind passes. On Riley 022 both arms opened the required history and both passed the official action, but Atlas returned no exact evidence citations and lost seven points on prose grounding. The canonical prose grader received reopened citations without a separate Dolphin evidence packet, as in iteration 2. The official action checker is the benchmark's direct task measure.

Execution took 345.8 seconds on CPU including hosted wait. Sonnet billed $0.376 search, $0.571 Atlas and $0.210 shared. Interpreters used 97,811 input and 34,250 output tokens including 29,181 thinking tokens. The canonical prose judge used 47,187 input and 16,223 output tokens.

[Generation and official checker](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter3-20261201f/dolphin/result.json>) · [Blind prose grades](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter3-20261201f/grade-dolphin/graded.json>)

## Public ant-irys checkpoint

All ten pairs completed with Neon Low in both arms. Groundedness was 9.80 search and 10.00 Atlas (2–8–0). Iteration 2 was 9.60 each (3–3–4). Overall score was 8.40 and 9.10, and the judge marked 6/10 search answers and 9/10 Atlas answers complete. Atlas opened and cited 10/40 labelled document groups versus 9/40 for search. Atlas also reached 10/40 in iteration 2, where search reached 11/40.

Execution took 491.5 seconds. Neon logged 31,715 input and 20,304 output tokens for search, 63,917 input and 31,432 output for Atlas, and 48,921 input and 13,242 output for shared planning. Those counts exclude separately listed cache-read tokens. Interpretation used 124,688 input and 47,436 output tokens. The judge used 171,634 input and 29,010 output tokens.

[Generation](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter3-20261201f/irys/result.json>) · [Blind grades](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter3-20261201f/grade-irys/graded.json>)

## Code development checkpoint

All 17 pairs completed on the public LSR snapshot. Atlas averaged 9.88 groundedness versus 9.76 for search (4–11–2). Both arms averaged 8.47 overall and both had 17/17 answers marked complete. Strict exact cited-group recall was 6.92% Atlas versus 4.23% search. Iteration 2 retained a stronger absolute 11.83% and 8.15%, respectively. Neither arm completely covered any task's exact citation set in either iteration. The near-ceiling answer grades should be read alongside those coverage figures.

Execution took 676.5 seconds. Neon logged 59,261 input and 27,830 output tokens for search, 89,804 input and 45,159 output for Atlas, and 88,254 input and 19,654 output for shared planning. Interpretation used 220,208 input and 59,941 output tokens. The judge used 186,047 input and 35,764 output tokens.

[Generation](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter3-20261201f/code/result.json>) · [Blind grades](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter3-20261201f/grade-code/graded.json>)

## Budget and inference verification

All 100 episodes respected 12 tool calls and the staged caps, including a maximum of 2,047 exact evidence tokens and 31,633,349 verified source bytes. Both arms used identical search traces through query four in every pair. All 50 Atlas episodes opened at least one further span in a guided slot, for 171 total Atlas-guided opens. All 50 interpreted maps were visible to the guided planner, zero fell back, and no map generation read raw source bytes. The usefulness reranker ran on all maps and the BGE projector on 27. Nomic used its configured identity projection fallback. The mean final writer map was 213 serialized tokens. Mean planner-plus-writer map replay was 1,085 tokens.

The five generation panels took 2,321.0 seconds of execution wall time on CPU, including hosted inference. They reused pinned indexes and the RFC paragraph vectors. The local CPU route was chosen while the GPU was occupied. Its FP32 query encoders use the same model revisions, pooling and prefixes as the prior lane. Exact CPU-to-CUDA rank and timing parity are unverified. All current local work used zero active GPU seconds and zero training tokens. Sonnet recorded $2.28 for arm-specific calls and $0.55 for shared planning. Gemini usage was metered in tokens. The 50 interpretation calls used 641,476 input and 203,262 output tokens including 173,229 thinking tokens. The 21 canonical grader calls used 530,003 input and 110,564 output tokens. These counts are incremental to the already-built corpus representations. There were 37 passing regression checks before the budget fix and six focused checks after it. The full CPU path was exercised on the frozen public run.

## Peer reconciliation and next question

The latest Hotpot peer replay held source sequences fixed and found that replacing search evidence with Atlas-opened evidence lowered mean string F1 by 0.440 in the no-map cells. Orientation-only had mixed effects across the same ten inspected tasks. The separate co-evolution SMOKE completed 20/72 evidence sets at 2,048 delivered tokens versus RRF's 24/72, and its wrong-binding control tied or beat WSP. These results and the current Stage 0/RFC traces make exact acquisition and warranted authority use separate requirements.

Use a fresh approved slice and tie any map gain to a verified decisive passage. For authority, freeze current-rule, scope, withdrawal and replacement spans. Compare a planner-only map against identical search with a writer that can assert current status only from the exact authority witness. The existing Hotpot replay motivates that control and does not identify a general writer or map effect.

[Hotpot peer analysis](https://github.com/dl1683/Latent-Space-Reasoning/blob/9c74590e/experiments/joint_corpus_v1/README.md) · [Local co-evolution SMOKE](../coevolve/REPORT.md)

## Closed-form refit

Ran the canonical map-improvement loop after all five eligible panels were graded. It ingested 378 episodes from the three iterations. All 100 new episodes mapped to their recorded Atlas pins. Twenty historical ant-irys episodes lacked a mapping under the legacy receipt resolver. The fit had 96 supervised task-and-pin records out of 137. The script reported zero overlaps under its exact question, cited-document and corpus-family checks. The checks cover exact recorded identifiers. Paraphrase, source lineage and pretraining exposure remain unresolved.

The CPU refit took 472.19 seconds and used zero active GPU time and zero SGD tokens. The script produced a candidate with BGE regularized Procrustes, Nomic contrastive ridge, a shrinkage-LDA region usefulness scorer, and ridge/MMR for terms. The BGE task-fold composite was 0.7264 versus shuffled 0.7256. Nomic's cited-document-fold composite was 0.8156 versus identity 0.8183. The script's gate passes are weak grounds for serving the projectors. This candidate is separate from the pack used for iteration 3. All refit input hashes and the exported weight hash verified.

[Refit configuration](<C:/Users/devan/lsr_atlas_data/atlas_learn/iter3-20261201f/map_config.json>) · [Refit input receipt](<C:/Users/devan/lsr_atlas_data/atlas_learn/iter3-20261201f/REFIT_FREEZE.json>) · [Run log](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter3-20261201f/refit.log>)
