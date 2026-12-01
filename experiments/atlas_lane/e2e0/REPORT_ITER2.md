# Atlas loop iteration 2

**Atlas showed no general advantage at the same search allowance.** All 87 pairs across six development panels were graded. Atlas had 15 groundedness wins, 40 ties and 32 losses. It lost most clearly on full ICICI. DolphinBench prose improved while the official checker passed fewer actions. Code gained on overall answer quality and exact cited-span recall, while both arms hit the groundedness score ceiling. Public ant-irys tied. Each Atlas episode used an additional map and interpreter call.

Sonnet wrote both arms of the first four panels. Neon Low wrote both arms of public ant-irys and code after Sonnet billing rejected those panels before generation. The W–T–L total is descriptive across the six panels. Interpret effects within each matched writer and task set.

| Panel | Writer | Pairs graded | Search grounded | Atlas grounded | Atlas W–T–L |
|---|---|---:|---:|---:|---:|
| Stage 0 | Sonnet | 8/8 | 7.38 | 6.62 | 1–3–4 |
| RFC revision | Sonnet | 11/11 | 8.82 | 8.55 | 3–4–4 |
| Full ICICI | Sonnet | 33/33 | 8.03 | 7.24 | 5–10–18 |
| DolphinBench dev | Sonnet | 8/8 | 8.25 | 8.75 | 3–3–2 |
| Golden ant-irys public | Neon Low | 10/10 | 9.60 | 9.60 | 3–3–4 |
| Code dev | Neon Low | 17/17 | 10.00 | 10.00 | 0–17–0 |

## Iteration 1 budget audit

The old answers are a historical null comparison confounded by writer-visible evidence. The previous Atlas writer could see search evidence only. Recomputing every saved episode gives the following exact-evidence token means, with the hidden map and search leads removed.

| Development panel | Pairs | Search writer-visible tokens | Atlas writer-visible tokens | Atlas shortfall |
|---|---:|---:|---:|---:|
| Stage 0 | 8 | 1,845 | 1,215 | 34% |
| RFC revision | 11 | 1,887 | 1,306 | 31% |
| Full ICICI | 33 | 1,901 | 1,238 | 35% |

All 104 answers and their independent packets passed canonical grader input validation. Iteration 1 and the completed iteration-2 episodes will enter one blind Hydrogen pool at the same scale. Four ICICI questions also appear in Stage 0 on its rehearsal corpus. Stage 0 was used to develop the loop.

## Iteration 2 configuration

- One `Atlas.map_many()` call over three shared phrasings. The `atlas/interpret` Hydrogen backend receives latent-derived region records. The planner and final writer receive the same `[M01]` record. Scoped maps support coverage statements and pointers to verify. Reopened `[E…]` spans support substantive claims.
- Both search arms use the same tool, three initial queries at depth two, three follow-ups at depth three, 2,048 serialized evidence tokens and 32 MiB verified source bytes. The map has a separate 900-token cap. A lifecycle check consumes an ordinary open slot.
- Stage 0 and RFC preserve their prior source worlds. Full ICICI uses its existing pinned BGE bank and the canonical ICICI atlas. DolphinBench uses two development personas and its official checker with Hydrogen for semantic checks. The code panel is a stratified development sample from the public LSR package snapshot. Golden ant-irys uses the transport-approved public Datadog and ServiceNow balanced30 questions. The animations, Gemini CLI, Latent Space and MapU golden slices require local-only transport under the benchmark manifest.
- The main GPU queue runs inference only. The freeze declares four threads, 6 GB VRAM and 8 GB additional host memory. The panel and corpus build receipts retain source and version pins. Token savings or corpus-wide coverage require separate evidence. The comparison measures the map's incremental value at the same search allowance.

[Protocol](ITER2_PROTOCOL.md) · [Runner](iteration2.py) · [Panel adapters](iteration2_worlds.py) · [Sentinel budget audit](../sentinel/SENTINEL_20261201T1936Z.md)

## Peer evidence used

The upstream authority fix `1346ee54` routes verified witness pointers when lifecycle cues surface and avoids inferring replacement availability. The mixed-status and witness-only regression cases are in `c48bcb7c`. The active checkout included these commits when the queued experiment was frozen. The peer's low-rank routing sweep retained 98.9% of dense top-ten candidates at rank 128, but positive-qrel recall there was 26.3% and the pooled set concentrates in NFCorpus. That result does not substitute for final grounded answers on this panel. The exact dependency and prose worlds show how recurrence or propagation can be tested with an intervention. If a map helps, compare it against flat orientation with the same extra budget and then remove and restore the maintained region structure.

[Peer discussion](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7323595359) · [Paired rank sweep](../../joint_corpus_v1/README.md) · [Dependency world](../../joint_corpus_v0/README.md) · [Prose world](../../joint_prose_v1/README.md)

## Stage 0 pilot and correction

The first live checkpoint generated 14 of 16 answers in 219.2 seconds of queue wall time. Both missing answers were Dolphin Atlas episodes. The cap check correctly rejected the final maps after the earlier estimate omitted the escapes added when wrapping the map in the `M01` citation record. The corrected packer meters the exact serialized record on every addition. The companion regression holds the witness pointer and a complete paragraph inside the cap even when the rest of the map contains heavily escaped content.

On RTGS Stage 0 q23, both arms opened row 8211, the circular title. The independently labelled withdrawal notice was row 8214, at bytes 100–240 of the same source. Neither arm opened that span. The Atlas answer used its visible map to identify the circular as withdrawn and also asserted continued operational status beyond the opened support. The new lookup points the ordinary metered open at the explicit lifecycle line. The exact row preflight returned 8214. The revised interpreter prompt also limits the input to three regions and two representatives per region. The repaired run has a fresh freeze. No pilot scores enter the iteration-2 claim.

The controlled budget and authority regressions and canonical grader suite passed 14/14. The official Dolphin checker also executed its deterministic no-action control and rejected both persona fixtures as expected.

[Pilot receipts](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201d/stage0/result.json>) · [Corrected freeze](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201g/FREEZE.json>) · [Regression tests](test_iteration2.py)

A peer edit to the interpreter arrived after the first repair freeze. The scored run uses an isolated, hash-checked source copy so subsequent work on the shared branch does not change its behavior. The historical implementation remains available at its Git revision and in the pinned source copy. The live entry point and orientation module now route to iteration 2 and the canonical Atlas.

## Stage 0 answer and retrieval audit

Hydrogen graded the 16 iteration-1 and 16 iteration-2 answers together using the shared answer rubric. The historical Stage 0 regrade was 8.00 search versus 6.62 Atlas, with Atlas 2–2–4 W–T–L. The historical score remains confounded by map invisibility and an evidence shortfall. This regrade aligns the scale.

Both current arms made 12 search and open calls per episode. Mean writer-visible exact evidence was 1,955 tokens for search and 1,933 for Atlas. The additional Atlas map averaged 875 serialized tokens. Hydrogen interpreted all eight maps in one call per episode with no fallback. The median interpretation took 19.4 seconds, using 106,118 input and 32,388 output tokens total, including 27,452 thinking tokens. Writer spend was $0.34 search and $0.44 Atlas, plus one shared $0.02 planning bill and eight interpreter calls. The generator queue used 249.6 seconds of wall time and 249.6 seconds of thermal-adjusted queue active time. That measure includes waits for hosted inference. Training tokens were zero.

- **alex/032.** The map grouped 128 matched diary entries into three regions and highlighted issue 184, the Android generation path, and drift. Atlas asked for the “canonical package source Android generation drift check” and opened row 1343 as E08. The blind follow-up was “issue 184 comment token workflow canonical package formal review June 2024.” Atlas alone reached the complete publication-blocking need, yet scored 9 against blind search's 10.
- **ICICI rehearsal q24.** The map located a three-document region on perpetual Certificates of Authorisation and raised a lifecycle cue. The authority check spent a regular open on row 11677, the withdrawal notice. Atlas follow-up named the circular ID and replacement scope. Blind follow-up sought the old rule's conditions. Atlas alone opened the withdrawal, but both answers scored 2.
- **ICICI rehearsal q23.** Both arms opened the exact withdrawal line at row 8214 as E01. Search followed up on the October 2024 replacement. Atlas followed two newer RBI identifiers. Both answers inferred ongoing authority without a verified operative instrument, and both scored 2. The exact-open repair fixed acquisition. The remaining failure is deciding what dated evidence establishes.

[Live generation receipts](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201g/stage0/result.json>) · [Blind grades](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201g/grade-stage0/graded.json>)

## RFC revision audit

Atlas found 17 of 19 labelled needs versus 15 for search. On the role-swap task G2, grounding moved from 4 to 9. At both withdrawal pins, each arm opened the RFC 9111 publication header at supersession@0-15. Both maps carried the scoped gap for RFC 9111 §4.4. Atlas still returned an affirmative current classification from superseded RFC 7234 at G4 and G4a and scored 4 at both pins. Search also used the old classifications while identifying their historical scope, scoring 9 and 7. Inspect this explicit authority behavior alongside the judge scores. G5 restoration reached both witnesses in both arms and scored 10/10 in both.

The iteration-1 RFC answers regraded in the same blinded pool scored 8.18 search versus 6.73 Atlas, with Atlas 1–4–6 W–T–L. Current exact evidence averaged 1,893 tokens search and 1,880 Atlas. The 11 maps averaged 876 tokens and took a median 16.4 seconds, with 148,587 input and 41,342 output interpreter tokens. Writer cost was $0.63 search plus $0.74 Atlas and a shared $0.055 planner bill. These prices omit Hydrogen, for which token usage is recorded in the receipts.

[Generation receipts](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201g/rfc/result.json>) · [Blind grades](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201g/grade-rfc/graded.json>)

## Full ICICI acquisition and cost

All 33 pairs generated on the precomputed BGE bank and canonical Atlas pin. The admitted roster held 17,158 documents and 4,730,606 units. Search reached 9 of the 49 labelled document groups. Atlas reached 7, all also reached by search. An opened document may still miss the relevant clause, so this document-level measure is a coverage diagnostic.

The exact-evidence means were 1,923 tokens search and 1,905 Atlas. Atlas added a mean 880 map tokens. The 33 maps used 486,045 input and 153,729 output interpreter tokens, with a median latency of 20.3 seconds and no fallbacks. Writer spend was $1.58 search and $2.00 Atlas, with $0.296 for shared initial queries. Generation used 1,046.2 seconds of queue wall and thermal-adjusted active time, with no thermal pauses or training tokens. The prior BGE bank construction cost 67,435,828 attended encoder tokens and 1,094.1 seconds of queue wall and active time. It was reused.

[ICICI generation receipts](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201g/icici/result.json>)

The full ICICI blind grade found 8.03 search versus 7.24 Atlas, with 24 versus 16 complete answers and Atlas 5–10–18 W–T–L. Three prominent Atlas changes were q23 from 2 to 6, q14 from 6 to 9, and q05 from 10 to 2. Across the saved iteration-1 answers in the same blind pool, search scored 7.30 and Atlas 6.61, with Atlas 11–5–17. Comparing the two iterations directly conflates the repaired protocol with new generation samples.

[ICICI blind grades](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201g/grade-icici/graded.json>)

## DolphinBench execution

On eight Morgan and Riley development pairs, Atlas raised Hydrogen answer groundedness from 8.25 to 8.75. The official checker passed search 5/8 and Atlas 4/8, with Atlas 0–7–1 W–T–L. The deterministic branch passed 1/3 in each arm. The five remaining tasks per arm used Hydrogen on DolphinBench's semantic checks, with 4/5 search and 3/5 Atlas passes. Both arms found 6 of 9 labelled history sessions. The Riley 040 change was a checker loss at equal evidence recall of 0/1. On Morgan 022 both arms opened the labelled history and both failed to execute the required action. The harness supplied candidate mock calls in one batch and did not let the writer react to tool results, which bounds the action result.

Maps averaged 875 tokens, with a median 15.8 seconds and 106,234 input and 30,963 output interpreter tokens over eight calls. Writer spend excluding the shared planner was $0.56 search and $0.61 Atlas. DolphinBench generation took 282.5 seconds of queue wall and active time, with zero pauses or training tokens.

[DolphinBench checker and generation receipts](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201g/dolphin/result.json>) · [Canonical answer grades](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201g/grade-dolphin/graded.json>)

## Late-panel adapter correction

The first public ant-irys and code commands stopped before any episode because their shared flat-search adapter used a nonexistent active-unit field. The repair reads active row indices from the canonical hierarchy's fine-region assignment. A production-path preflight reopened E01 against the pinned Datadog atlas with all 14,520 rows and against the 6,159-row code atlas. Code citations now include verified file and line ranges in both arms. The retry reuses both existing pinned builds and freezes the two adapter changes before generation. The four completed panels retain their original freeze.

[Late-panel freeze](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201i/FREEZE.json>)

The adapter repair then reached all 27 shared planning calls for public ant-irys and code. Sonnet returned a billing-related HTTP 403 on every call, so those commands generated zero answers. The transport check for Gemini 4 Neon Low then returned valid planning and writing JSON in isolated no-tool calls. A new freeze uses Neon symmetrically for both late-panel arms and keeps Hydrogen for map interpretation and answer grading. The late panels reuse all three existing pinned indexes and must be read as a different writer cohort. The four completed panels retain Sonnet.

[Rejected transport receipts](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201i>) · [Neon writer freeze](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201j/FREEZE.json>)

## Golden ant-irys public development sample

The ten transport-approved balanced30 tasks tied at 9.60 groundedness and 7.80 overall. Datadog went from 9.40 to 9.60 across five pairs and ServiceNow from 9.80 to 9.60 across five pairs. Search found 11 of 40 labelled document groups and Atlas found 10. Mean exact evidence was 1,915 search versus 1,923 Atlas, with 12 calls in every episode. Hydrogen marked 8/10 search answers complete versus 6/10 Atlas.

Neon writer usage was 101,939 input and 27,225 output tokens for search versus 111,518 input and 31,853 output for Atlas, excluding the shared planning call per pair. The ten maps averaged 880 delivery tokens and had a 19.6-second median interpreter latency. Hydrogen used 133,514 input and 42,971 output interpreter tokens. No dollar rate was available for either Gemini model.

[Public ant-irys generation receipts](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201j/irys/result.json>) · [Blind grades](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201j/grade-irys/graded.json>)


## Code development sample

The code adapter admitted the entire pinned public LSR snapshot of 87 files and selected up to two tasks per family from the development split. All 17 pairs had verified file and line ranges in their E citations. Hydrogen assigned 10/10 groundedness to every answer, so that metric could not discriminate. Overall score was 7.76 search and 8.35 Atlas, with Atlas 12–0–5 W–T–L. Hydrogen marked 13/17 search answers and 16/17 Atlas answers complete. The code benchmark's strict exact-span scorer measured mean cited-group recall of 8.15% search and 11.83% Atlas. Neither arm had full exact citation coverage on any of the 17 tasks.

On request_control importers, the map highlighted the region around imports of that module. Atlas followed up with “from experiments.request_control import CURRENT_REQUEST checkpoint” while search used “experiments.request_control.” Atlas earned two more overall points, although both arms received the same grounding score. The complete paths, line ranges and coverage limits are in the receipts.

Exact evidence averaged 1,985 tokens for search and 1,972 for Atlas. Neon used 122,415 input and 40,061 output tokens for search versus 143,212 input and 46,525 output for Atlas, excluding shared planning. The 17 maps averaged 879 tokens, took a median 18.2 seconds and cost 219,175 input plus 64,006 output interpreter tokens.

[Code generation receipts](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201j/code/result.json>) · [Blind grades](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201j/grade-code/graded.json>)


## End-to-end cost and budget verification

Hydrogen graded all 174 current answers and regraded 104 saved iteration-1 answers alongside their corresponding current panels. All 174 completed episodes made exactly 12 search and open calls and stayed within the fixed exact-evidence and source-byte caps. Every Atlas episode had a final-writer map digest and stayed within the separate 900-token map cap. No search-only episode had a map digest. The 87 maps used 1,199,673 interpreter input and 365,399 output tokens, including 310,153 thinking tokens. The sum of individual interpreter latencies was 1,694.1 seconds. This is aggregate call time across overlapping episodes.

| Panel | Main queue wall seconds | Queue active seconds | Paused seconds |
|---|---:|---:|---:|
| Stage 0 | 249.6 | 249.6 | 0 |
| RFC revision | 563.5 | 563.5 | 0 |
| Full ICICI | 1,046.2 | 1,046.2 | 0 |
| DolphinBench | 282.5 | 282.5 | 0 |
| Public ant-irys | 416.6 | 416.6 | 0 |
| Code | 601.1 | 601.1 | 0 |
| Total successful jobs | 3,159.5 | 3,159.5 | 0 |

Queue active time excludes thermal pauses and includes hosted-model waiting. The totals above cover the successful generation jobs. Earlier failed attempts added 404.3 seconds of wall and active queue time. Separate Hydrogen grading and the original precomputed index construction are outside those totals. The initial failed ant-irys job built Datadog in a 31.5-second queue slot. The failed Sonnet retry reused it and built ServiceNow during a 98.8-second queue slot. The initial code job built its reusable atlas in a 20.5-second queue slot. All runs used zero training tokens. Fifteen regression and grader tests passed. A production preflight verified the pinned source hashes of all 429 Datadog and 87 code source objects.

## What to change in iteration 3

1. Replay the same exact evidence packets through both final writers with an explicit decision for each authority-dependent obligation. Require an exact current source for a current-rule classification. When the superseding text is absent, preserve the supersession and return a scoped gap for that obligation. Include new development cases alongside q23, G4, G4a and G5. Inspect stale classifications directly in addition to Hydrogen scores.
2. Measure what each map field contributes. The model found two additional labelled needs on Stage 0 and on RFC, but the final answers still lost points. A missed or uncited region is an unknown label for training. The peer's one-slot intervention gives a way to measure incremental routing value while holding writer exposure, the source pin, authority evidence and budgets fixed. Use that only after the writer-side authority check works. [Peer proposal and receipt adapter](https://github.com/dl1683/Latent-Space-Reasoning/blob/8d12892a/experiments/atlas_lane/derivations/MAP_LEARNING_CREDIT.md)
3. Compare a short structured readout against the verbose interpreter before fitting another region scorer. On the Sonnet panels, the delivered maps averaged about 875–880 tokens, but the interpreter consumed roughly 13,000–15,000 input tokens per map. Charge prompt reuse and interpreter calls, and give an equal-total-cost flat orientation control the same additional budget.
4. On DolphinBench, let the writer see mock lookup and action results before its final response. Give both arms the same app-call allowance and judge the resulting action trace with the official checker. The one-shot action result and prose grade diverged on the current panel.

The curated board initially had no Atlas-loop orientation entries. Its related evidence-custody lesson is consistent with the observed gap between opening a decisive source and using it correctly. Candidate measurements are recorded locally for the scout. The latest peer update also closes further PCA tuning pending task-level gains. [Peer discussion](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7326918036)

## Reproduction

The live entry point is live.py. The run commands used the main Astra GPU queue and the immutable source copies listed in the generation freezes. Grading may run independently using the frozen generation path and the appropriate panel. The source digests for the inputs and grader are in the corresponding grade-panel FREEZE.json.

[Sonnet generation freeze](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201g/FREEZE.json>) · [Neon generation freeze](<C:/Users/devan/lsr_atlas_data/e2e0/atlas-iter2-20261201j/FREEZE.json>) · [Regression tests](test_iteration2.py)
