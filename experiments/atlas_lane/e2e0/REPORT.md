# E2E-0 live run

**Queued on the main worker.** The comparison has eight matched development tasks and expects 16 Stage 0 grades. The RFC checkpoint follows a completed Stage 0. The hosted OpenCode provider returned HTTP 429 on the grading transport check. An isolated OpenCode 1.19.3 client delivered one full synthetic attachment to the configured loopback endpoint with no tools and parsed the stub response. The first local plan reserved 14 GB for Phi-4 and could not pass host admission. The replacement freezes cached Gemma 3 4B and an 8 GB host reservation, and checks actual inference and CPU residency before evaluating a task.

Both arms share the expanded BM25 and isolated-cosine search tool, three writer calls, 12 host tool calls and a 2,048-token evidence cap. The atlas arm spends three tool pairs on latent orientation and three on flat search. The search-only arm spends all six pairs on flat search. See [live protocol](LIVE_PROTOCOL.md), [frozen run](</C:/Users/devan/lsr_atlas_data/e2e0/owner-scored-gemma-20261201/FREEZE.json>) and [main queue log](</C:/Users/devan/Projects/AI Moonshots/moonshot-sutra/astra/lm/baseline/queue.log>).

---

# Historical instrument attempt (superseded)

**Instrument stop at Stage 0.** The adaptive harness and the RFC publication fixture ran as engineering checks. The reference-free grader failed both substantive qualifications, so the run produced **0 of 32 live comparison episodes**, **0 of 8 live packet replays**, and **0 RFC answer episodes**. There is no per-arm answer quality result.

## Grader qualification

| Frozen attempt | Valid cases | Haiku–Opus agreement | Mean absolute score gap | Outcome |
|---|---:|---:|---:|---|
| Draft JSON transport | — | — | — | Haiku returned a Boolean in an integer score field |
| Typed direct JSON, multiple cases per request | 24 | 18/24 on completeness | 2.292/10 | Failed |
| Isolated claim-level JSON, one case per request | 24 | 19/24 at G ≥ 5 | 1.375/10 | Failed |

The isolated claim-level gate required **21/24** agreement, **4/6** in each stratum, **5/6** detections of each planted error type, and a score gap of **≤1.0/10**. The judges agreed on all six warranted abstentions after case isolation. Agreement on unsupported additions was **2/6**. Haiku detected **6/6** wrong-edition and **6/6** unsupported plants. Evidence from other items and appeals to public knowledge appeared in the first typed audit's reasons. In the isolated audit, the remaining substantive difference was the credit given to a supported core answer when it included a separate unsupported assertion. Agreement on valid cases was **5/6**. The 24 labels were checked independently of judge output.

The isolated attempt used SHA-256 freeze `1fcf1faa2c21763e07d534737bdf089a77befe4bc4d8504863be095e98e819ea`. The qualification receipt is `b5a0c4fd4009118ef3948980e29bbd844041838154444c5742729893d6142645`. The production judge path uses direct structured JSON and does not pass evidence through the `grade.sh` mechanical score caps. The additional independent OpenAI-family calibration and 25% answer audit remain unqualified. [Isolated receipt](</C:/Users/devan/lsr_atlas_data/e2e0/claim-audit-20261201T145817Z/calibration.json>) · [Typed receipt](</C:/Users/devan/lsr_atlas_data/e2e0/stage0-calibration-typed-20261201T145236Z/calibration.json>)

## Harness and source custody

The four comparison arms use one host-driven loop. It asks for three interpretations, opens source bytes, asks for two evidence-dependent follow-ups and takes the final answer with citations. The host enforces 12 tool calls, 2,048 delivered evidence tokens and 32 MiB of source-byte acquisition per episode. The writer receives the task and verified openings. The assessor packet is a separate input. The writer transport, GPU query encoding and answer quality remain unqualified on real model episodes.

| Arm | Live answers | Dry calls | Dry evidence tokens | Dry source bytes |
|---|---:|---:|---:|---:|
| Flat expanded BM25 + isolated dense RRF | 0/8 | 10 | 1,942 | 10,478 |
| Atlas with isolated + late RRF | 0/8 | 10 | 1,993 | 10,390 |
| Dense-only atlas, the default raw isolated route | 0/8 | 10 | 1,993 | 10,390 |
| No corpus | 0/8 | 0 | 0 | 0 |
| Independent packet replay | 0/8 | 0 | 284 | 619 |

The dry run used one real development question, a scripted transport, and a fixed cached query vector. The answers were receipt strings. It exercised the tool loop, source openings, metering, blind-payload construction and refusals for three malformed or unavailable citations. It provides no comparison of adaptive retrieval quality. The exact evidence packet reopens covered **27 distinct spans**, **15 needs**, and one unresolved need on **ICICI 24**. All **8/8** numeric restarts reproduced top-100 orders from persisted arrays with Python file opens restricted to the bank. The restart check runs after module loading inside a fresh process. Cache tokenization clips **74/30,776** isolated rows, including one optional witness for `alex/032`. Its full bytes reopen. Coverage remains `OPEN_UNCALIBRATED`.

The prepared roster is ICICI 8, 23, 24, 26. MuSiQue cases are `2hop__776377_857193` and `2hop__647996_551681`. Dolphin cases are `alex/015` and `alex/032`. Four comparison arms retain the requested 32 episodes. The eight extra packet replays apply the round-two review's evidence-use control. The flat arm's written-answer path fixes RRF. Separate BM25, dense and dedup-union ordering functions are present. No standalone rank comparison was scored. V1's uncompressed routing control pattern is represented by isolated cosine. The peer V1 PCA route has no measured comparison in this run. [Protocol](PROTOCOL.md) · [Preparation](</C:/Users/devan/lsr_atlas_data/e2e0/stage0-20261201T150509Z/prepare.json>) · [Dry checks](</C:/Users/devan/lsr_atlas_data/e2e0/stage0-dry-20261201T150509Z/CHECKS.json>)

## RFC 7234 → 9111 lifecycle

**17/17 lifecycle checks passed across 10 immutable publication pins, with 547 verified paragraph reopens.** The source-only child published the revision stream before receiving any task inputs. It built an exact paragraph-roster control following V0 full rebuild semantics. A NativeWorkspace-style expected-head check committed one of two concurrent proposals and rejected the other as stale. A precommit exit rolled back and a postcommit exit retained the new head.

- **G4 and G4a:** the complete RFC 9111 operative paragraph set was unavailable after withdrawal and after a later unrelated edit. The RFC 9111 supersession witness remained live and the RFC 7234 historical bytes remained available under their historical pin.
- **G5:** restoring the exact RFC 9111 bytes created a new pin. The fixture reopened identical bytes and rejected a source handle from a different pin.
- **G6 and G7:** withdrawal of obsolete or unrelated material preserved operative current-rule access. The collateral source was byte-identical across the tested edit.
- The test establishes source eligibility and version custody. There is no observed agent abstention or restoration answer. The directional latent R writer, A2, history-aware answering, and matched R off/sham/restore are untested here.

The event corpus used the complete cache invalidation sections, the separate supersession witness, the origin definition and distractors. Appendix B was excluded. The public rules differ in role, modality and host versus origin scope, which makes withdrawal and legacy fallback consequential for the future answer test. [RFC 7234 §4.4](https://www.rfc-editor.org/rfc/rfc7234.html#section-4.4), [RFC 9111 §4.4](https://www.rfc-editor.org/rfc/rfc9111.html#section-4.4), [RFC 9110 §4.3.1](https://www.rfc-editor.org/rfc/rfc9110.html#section-4.3.1), [lifecycle receipt](</C:/Users/devan/lsr_atlas_data/e2e0/rfc-stage1a-20261201T145600Z/LIFECYCLE_CHECKS.json>)

## Cost and provenance

- **E2E-0 preparation:** 30,776 rows at 768 dimensions in two numerical views, **189,336,178 retained bytes**, **4.294 s** successful build wall and **1.953 s parent CPU**. The initial restart attempt hit a Windows ZIP-codec lazy import blocked by the audit hook. A fresh preparation after preloading that codec passed all eight restart checks. We reused the isolated and late inference caches. New GPU queue time and training tokens were zero.
- **Inherited construction cost:** the P1 Nomic isolated build reports **329.259 s** executor wall for the four-corpus cache run, including Loong. The three reused Nomic late variants report **123.079 s** summed encoder elapsed time and **1,070,714 attended input tokens**. These cached-run figures exclude other P10 arms and are not an estimate of this turn's active GPU time.
- **RFC fixture:** **1.023 s** download-plus-build wall, **0.215 s** publication wall, **0.078 s** publication CPU, **147,456 bytes** for the retained workspace. Lifecycle checks took **1.775 s** wall and **0.391 s** parent CPU. GPU use and training tokens were zero.
- **Judge and writer:** the 52 calibration calls used **129,325 input tokens** including **18,896 cached/creation tokens**, plus **69,870 output tokens**. CLI reported cost was **$0.9863**. Live writer input and output were both zero. There is no per-arm model usage or answer score.

Consumed `origin/research-review` through `22e5e938339eb58af3e19b5bfef3db7b8000f363` and issue #6 through the 14:50Z owner addendum. Peer round-two evidence removed cap-3 fusion, kept raw isolated as the default, and kept unqualified O and R outside Stage 0. The persisted ranker and assessor code are pinned with the concurrent Design Revision 2 file and sentinel fixes in the [build freeze](FREEZE.json). The curated board's evidence on source custody and evaluation failures informed exact reopen and separate instrument gates. This build does not rely on a learned Atlas Reader or an assumed coverage certificate. [Issue #6](https://github.com/dl1683/Latent-Space-Reasoning/issues/6)

**Next decision:** qualify the assessor on a fresh, independently labelled calibration that gives judges an identical atomic claim and need contract for mixed answers, including the required diverse backend. Proceed to the 32 live episodes plus packet replays only after that gate passes. The first RFC answer comparison should then test current-rule abstention at G4 and G4a and recovery at G5 against the history-aware flat arm.

