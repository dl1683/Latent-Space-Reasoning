# Native relation investigation and feedback record

Date: December 1, 2026. Live branch: `research-review`.
Classification: **mission-directed component progress**, with an independently
qualified numerical optimization contributed by a collaborator.

## Upstream reconciliation

The run began from `1b68c70e`, the prior resident bi-edge span reader. Its existing
11 tests still pass and its files are unchanged. Issue #6, current architecture,
results and failed lines were read before the native relation implementation was
chosen. The new work was claimed in
[issue #6 comment 7316394748](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7316394748)
under this separate directory. No changes were made in the active E2E or reader
training directories.

Upstream changes pulled while the implementation ran:

| Upstream item | Accepted evidence or request | Action in this contribution |
|---|---|---|
| `4d6959a`: E2E build/report | Grader qualification stopped the run; 0/32 live comparisons, no answer-quality result | Preserve the instrument stop and existing ownership. Do not substitute this development panel for the E2E result. |
| `4d6959a`: binding canary | P1/P4 pass; P2/P3 fail as frozen. The canary uses synthetic oracle observation rows. | Test pretrained acquisition of directed semantic rows from real prose; do not rerun another supplied-row composition certificate as the research result. |
| `4d6959a`: reader fix round 4/design review | No new training run until its qualification conditions are met; architecture review still requests revision | Use authorized CPU inference only, without changing gates, training state or the main design. |
| `0f536055` and [comment 7316467625](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7316467625) | A factored Relex head was supplied, with a request for actual-checkpoint comparison and explicit concern about the 1e-5 tolerance | Added `qualify_factored.py`, compared all 780 actual native logits and threshold decisions, and measured both reconstruction and factor reuse. Kept serving unchanged. |
| `6525d6c`: Atlas resume point and live protocol | E2E remains first, with OpenCode-only grading and SEARCH-ONLY versus ATLAS-THEN-SEARCH. Round-4 reader reviews disagree: Opus is clean; Codex and Antigravity retain blockers. | Pulled before publication. Preserve the all-reviewers-clean training gate and main-loop ownership. This commit touches none of this experiment's files; no contribution was overwritten. |
| [Comment 7317394253](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7317394253), arriving at the final push check | Correctly limits the earlier span result to persistence, requests actual native two-hop evidence, and asks for per-need BM25/dense/union/RRF/explicit-key/unbound controls plus lifecycle, uncertainty and cost | Paused publication and reconciled. This contribution supplies two actual pretrained readouts, bound two-hop execution, exact audits, failed quality results and actual factorization qualification. Broader evidence-retrieval and lifecycle comparisons remain outstanding; no advantage over them is claimed. |

No new substantive reply to the previous `1b68c70e` contribution was found at
the opening check. The final-check review above did address it. The factored-head request arrived during this run and changed
the work: the synthetic algebra now has actual pinned-checkpoint qualification,
including an initially slower reconstruction path and the separately measured
benefit from reuse. Silence on the earlier component was not treated as approval.

## Competing mechanisms and tests

The [protocol](PROTOCOL.md) ranked native GLiNER2.5 first and the distinct native
Relex head as its declared fallback. The frozen fixture was authored by an agent
who had not seen its model predictions. Five relation labels, the two-hop paths,
the 10/13 competence floor and all source/task hashes were fixed before inference.

| Question attacked | Observation | Decision |
|---|---|---|
| Can the small GLiNER2.5 native directional head answer the frozen cross-document panel from a joint world? | 0/13 full-text and retained answers; only 3/18 gold directed pairs admitted | Fail the semantic gate. Preserve receipt; execute the declared fallback. |
| Is joint-context crowding alone sufficient to explain that failure? | Each source independently also yields no public-decoder relations; 0/18 gold triples | No rescue observed. Do not spend the run on a source-local joint-head variant whose prerequisite did not hold. |
| Can the materially different Relex head succeed on the unchanged panel? | 0/13 answers; 12/18 gold pairs admitted, 4 correct and 6 false direct relations at 0.5 | Fail this semantic route too. Trace missing mission occurrences and role confusion; keep both failed results. |
| Does persistence itself change the native computations? | Both readers have 0.0 cold/warm logit difference, all answer sets unchanged, no source or encoder attempts after restart | The fixed-schema retained-head interface works mechanically. It cannot establish useful-answer parity against a weak cold reader. |
| Can the entire word-level contextual state be retained without changing the established Relex readout? | All 337 word rows retained; 780 raw logits and all 16 outputs unchanged after restart | Publish an explicit full-anchor format. Keep legacy archives readable. The extra word rows are not yet used by the serving head. |
| Does the peer's factored implementation agree with the actual checkpoint? | Maximum raw error 8.58306885e-6; 0 threshold flips across 780 logits | Pass this world's numerical gate. This is not a general fp32 bound. |
| Does factorization help a resident workload rather than only arithmetic counts? | 14.105 ms native; 26.556 ms with reconstruction; 1.018 ms reused, after 27.222 ms construction | Reuse has a measured head-level benefit. Preserve the slower measurement and do not claim an E2E gain. |

Rejected or deferred paths: the closed P7 pair-cosine propagation line, another
bi-edge cache optimization, arbitrary corpus-vector/query compatibility, gold
alias/endpoint injection, threshold or label tuning on this panel, and treating
empty-answer agreement as parity. No admission-cap broadening was applied to the
frozen result. Relex's missing endpoints result from native confidence gates,
not a reached 128-entity refusal limit or first-mention deduplication.

## Corrections and independent review

Original `cpu_gliner2.json` and `cpu_relex.json` are preserved. Later changes
resolve mechanics without changing the fixture, predictions or acceptance rule:

1. Answer parity now compares complete selected identity/occurrence sets, with
   raw logit tolerance tested separately. It does not depend on output ranking
   or bitwise probability equality. Original predictions were empty and raw
   logits identical, so neither score changes.
2. Relex's new anchor format retains full contextual words, projected entity
   prompts and masks. `anchor_receipt.json` compares it with the original
   endpoint-only archive and a source-denied fresh worker. All 780 raw logits
   and 16 query outputs are unchanged.
3. Independent review found that a corrupt offset on a word outside admitted
   endpoints escaped validation. Every retained word and source range is now
   checked. Four portable Relex archive regressions cover this gap, masks,
   malformed arrays and legacy compatibility.
4. Independent review found that a JSON-lines `read` request with a null locator
   killed the service. Validation now rejects it before opening sources and
   continues with the next request. Two CLI recovery tests cover that behavior.
5. The original Relex receipt's field
   `independent_ordinary_native_max_abs_error` compared the captured native forward
   with head replay; the ordinary public decoder output was recorded separately.
   The final adapter additionally hooks the independent public pipeline and
   compares its raw logits and candidate roster. The additive validation receipt
   distinguishes these checks instead of rewriting the original result. On the
   unchanged frozen source/schema input, all 780 public-forward logits match
   with maximum error 0.0; there is no answer regrading or semantic claim change.

Final focused suite: **17 tests pass** (11 original, four Relex archive checks,
two CLI recovery checks). The unchanged earlier resident span suite contributes
another **11 passing tests**. These are software checks. The pretrained findings
come from the separately committed CPU receipts. The actual subprocess CLI demo
shows a recovered one-hop Apollo pilot relation and the failed two-hop request;
it is explicitly a post-benchmark interface example, not a new quality panel.

## Remaining uncertainty and next decision

The current evidence rejects **these zero-shot fixed-schema configurations** for
the 13-task cross-document milestone. It does not show that the complete latent
word states lack the relevant information. Relex already separates some roles,
but loses required mission occurrences and predicts extra role assignments.
The relation label `piloted by` does not encode the annotation's explicit
assigned-role definition. Both candidate recall and conditional semantic
discrimination need testing; repairing just one does not justify a pass.

The next high-value question is whether a small pretrained readout with explicit
role definitions and complete occurrence admission can recover those facts from
the retained contextual anchor. Use a new, independently frozen development
panel and qualify the ordinary text reader before its resident version. Do not
modify the existing 13 answers, lower thresholds until they pass, or confuse
additional stored rows with a learned write. If training is necessary, obtain
the existing run authorization rather than extending a closed line.

Outstanding collaborator request: actual-checkpoint factorization is answered
by the two receipts; production integration is deliberately unperformed because
semantic qualification failed. The final review's broader comparator and
lifecycle request remains open. The present continuous/discrete and native
full-text controls suffice to reject these readers against the frozen competence
floor; they do not establish gains over BM25, dense, union, RRF, explicit-key or
unbound evidence search. Those comparisons need a qualified semantic reader or
the separately owned answer loop, with an explicit new protocol rather than
post-hoc tuning of this panel. There is no disagreement over that evidence
requirement. Main E2E grader qualification and reader authorization remain
with their current owners. Useful cross-document answers, learned transitions,
query-blind maintenance and the full persistent-world goal remain open.

The main reader review disagreement remains explicit: one clean review does not
override the two blocking verdicts in `6525d6c`. This experiment neither resolves
nor circumvents those findings. The new Atlas live protocol is a planned run
path, not evidence that the earlier stopped comparison completed.

Prepublication feedback recheck (16:17:39 UTC): issue #6's body and all newly
updated repository issue comments were checked. A subsequent immediate
prepublication check caught comment `7317394253` (16:18:49 UTC), stopped the
publication operation and added the response above. Only #6 is open, with no open PRs. PRs #2–5
have no new conversation comments, inline review threads or review submissions.
The prior `1b68c70e` commit has no commit comments. The repository-wide commit
comment collection is unsupported by the available fetch endpoint, so no claim
of repository-wide absence is made. The live head was reconciled to `6525d6c`;
publication uses a compare-and-swap against the rechecked parent to protect
concurrent changes.
