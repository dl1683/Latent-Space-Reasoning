# Resident native relations: frozen CPU development protocol

Classification: **mission-directed component experiment**. This tests a missing
primitive for a persistent world: a pretrained neural reader that preserves
directed relations from ordinary prose and supports cross-document answers
after the source encoder has been removed from the query path.

The main atlas E2E owner retains the search-only versus atlas-then-search
comparison. This isolated experiment changes neither its tasks nor the blocked
reader training. No training, private evaluation, or paid backend is used.

## Decision and competing mechanisms

1. **First:** GLiNER2.5-small's native directional relation scorer over one
   jointly encoded corpus and a fixed schema. It is CPU feasible and does not
   need a newly trained projection. Its uncertain part is relation binding and
   completeness, rather than the ability to store an array.
2. **Fallback if the first reader fails the useful-answer gate:** the distinct
   GLiNER-Relex-base native relation head, on the same source/task freeze and
   acceptance rule. Record both results; do not silently select the better
   checkpoint or tune the questions after seeing predictions.
3. **Rejected for this run:** more bi-edge entity-cache optimization, P7's
   failed pair-cosine diffusion, and a corpus-only T5 encoder cache treated as
   an automatically compatible new-question interface. None resolves the
   specified native relation question without another untested mechanism.

GLiNER2.5 and Relex jointly condition on schema and text. New relation labels
require rebuilding the state. No label independence is claimed. Source changes
also rebuild the small corpus in one joint context.

## Independent fixture freeze

An agent who does not inspect model predictions selects public NASA prose and
writes `corpus.json`, `tasks.json`, and `PROVENANCE.md`. The selected paragraphs
are the complete corpus for this experiment; they are not complete NASA pages.
They supply mission crew and vehicle facts in different source documents.
Record their exact byte hashes before any model execution on those sources.

The planned panel has **16 structured two-hop questions**, including reverse or
unsupported requests. Each task carries a human-readable question, an explicit
seed entity and ordered relation path, its complete expected answer set, and
source witnesses. The explicit path is supplied by a harness. This does not
test unrestricted natural-language parsing, broad QA, or entity alias learning.
Repeated questions sharing facts are reported as such, not independent trials.

## Ingestion, readout, and composition

- Join all selected source text in one actual encoder input. Check untruncated
  tokenizer coverage and source offsets; reject overflow instead of chunking.
- Preserve contextual text/schema states and the native admitted candidate
  inventory. Inventory selection can impose entity, boundary, and pair caps.
  Report those caps and endpoint/pair survival. “Pre-threshold” refers to the
  **relation-class** decision, conditional on native candidate admission.
- Rerun the pretrained directional scorer on retained numerical state after
  restart. Disable both the actual corpus encoder and corpus tokenizer. No
  source text or token IDs may be loaded by the warm query worker.
- A direct relation requires both endpoint spans in one source document.
  Cross-document composition joins exact normalized mention surface hashes.
  This lexical identity rule is explicit scaffolding. Source co-location alone
  never permits a join. Preserve separate occurrence IDs and all admitted
  relation classes; no per-pair winning-label collapse.
- Execute two ordered max-product numerical updates, with exact-identity
  transport between them. Retain the winning source-bound chain for each final
  identity. Return every answer with final score **at least 0.25**. Do not choose
  output top-k from the gold set. The probabilities and relation features come
  from pretrained neural weights; the composition program is supplied, not
  learned recurrent dynamics.
- Open source text only as an explicitly metered audit after numerical answer
  selection. Verify full source hashes and exact endpoint slices. A valid slice
  proves its text, not the truth of a predicted relation. The frozen witnesses
  separately score relation and answer semantics.

## Comparators and diagnostics

All readers get identical source bytes, schema, identity rule, query paths,
candidate policy, and answer contract.

| Arm | Computation |
|---|---|
| Native full-text | Ordinary joint encoder and native relation head, followed by the same continuous composition |
| Retained native state | Fresh-process native relation head on persisted contextual state, followed by the same composition |
| Discrete graph | Same native candidate/score inventory; retain edges at probability >=0.5 and compose binary edges |
| One update | Stop the numerical path after its first update; report incomplete execution and no completed answers |
| Targeted relation intervention | Suppress a decisive retained relation row, recompute both updates, then restore; also suppress an unrelated row |

The full-text arm is a matched native reader, not a claim to match a large
general-purpose language-model harness. No arbitrary vector-to-relation cosine
is promoted as a competent dense reader. Dense search and the main answer-level
search comparison remain in their already owned E2E experiment.

## Acceptance and failure

**Mechanical qualification:** complete joint input; finite native scores; maximum
valid cold/warm logit difference <=1e-5; identical admitted candidate identities
and relation scores within that tolerance; identical complete predicted answer
sets on all 16 tasks. Require zero warm corpus-encoder/tokenizer attempts,
source-file reads, and text fallbacks. Check the ordinary public native decoder
separately at its documented threshold rather than validating only our adapter.

**Useful-answer gate:** the retained continuous arm and its full-text reference
must each get **at least 10/13 exact complete answer sets on the answerable
tasks**, with **zero paired regressions** for persistence. The three abstention
controls are reported separately and cannot satisfy this competence floor.
Report all wrong, extra, and missing answers,
unsupported controls, single-hop relation quality, endpoint/pair survival, and
quality by task family. If this fails, retain the result as a failed development
attempt and execute the declared alternative. Equal but poor readers fail.

**Dependence:** identify correctly answered positive tasks and intervene on their
actual decisive numerical relation rows; affected answers must change, restore
must restore, and unrelated tasks must be measured too. A no-op intervention is
not success. The one-update control tests execution of the supplied composition
program, not discovery of a useful reasoning algorithm.

No threshold, relation wording, corpus paragraph, expected answer, or output
limit changes after first execution on the panel. Any necessary implementation
correction retains the failed receipt and explains why it changes mechanics
without adapting the scoring rule. Report exact denominators and paired
regressions; this small dependent panel does not establish statistical
equivalence, generality, or novelty.

Measure model load, joint construction, native head execution, composition,
source audit, numerical artifact bytes, and process memory. Cost superiority is
not a gate. No learned shared write, autonomous maintenance, or edge economics
is established by a passing relation reader.
