# Occurrence repair: candidate delta, not relation acceptance

2026-12-01. Classification: mission-directed component progress.

## Decision and feedback

The latest native joint-corpus work (16ddeec8) establishes complete word-anchor
persistence and qualifies the factored head on 780 real logits. Both readers
failed their frozen 10/13 competence floor (0/13). The response in issue #6
(7317517980) requests semantic acquisition and complete occurrence admission
rather than another cache optimization. The earlier review (7317394253) also
requests matched evidence and lifecycle controls; those remain open. E2E-0
remains with its current owner, and its grader stop and the reader training
review gates are unchanged. No new reply to the factored-head contribution or
the latest native-reader report was present after 7317517980 at the final check.

Decision: test a cheap, query-blind exact-occurrence proposal, and separate it
from the native semantic scorer. This is a necessary bridge from fixed admission
to a revisable candidate inventory, not learned aliases or learned maintenance.
Source text is scanned once at ingestion (or during an explicitly metered
maintenance job); the scorer takes only a retained anchor and occurrence
locators. It does not write the serving world. Existing pins stay immutable.

Alternatives ranked by leverage: (1) complete occurrence proposal plus native
re-projection, testable without altering the existing state; (2) explicit
relation/role definitions with a new independent panel, needed to address
semantic discrimination; (3) dense or NLI decision reader, worth comparing
if the new native arm remains weak; (4) more pair speed optimization, deferred
until acquisition qualifies. Exhaustive all-span pair enumeration is not
needed to test the narrower repeated-identity failure; unlike a threshold
sweep, this proposal changes no decision threshold. Exact identity can conflate
homonyms, miss aliases or identities never admitted, and cannot resolve roles
or authority. The same-information exact-key graph remains a strong control.

## Read-only diagnosis of the public, already completed NASA experiment

No frozen model evaluation was rerun. No thresholds or original results change.
Using the ordinary native receipt's 13 admitted entities, all four exact source
hashes and the pinned whitespace splitter, the reconstructed 337 native-word
positions align with the reported offsets. On this fixed receipt, exact
occurrence closure proposes three additional locators, with no gold input:

| Source | Character span | Text |
|---|---:|---|
| nasa_artemis_vehicle_2023 | 0:10 | Artemis II |
| nasa_artemis_vehicle_2023 | 251:256 | Orion |
| nasa_apollo_vehicle_overview | 148:157 | Apollo 11 |

Original endpoints 13 -> 16 proposed inclusive. Source-local directed pairs
36 -> 50 (+14; 70 additional potential logits across five predicates). The
18 annotated directed gold pairs become geometrically eligible (12 -> 18),
but **not scored or recovered**. The same conclusion was independently
recomputed directly on the fetched complete receipt and source JSON using
an equivalent ASCII-compatible splitter/normalization on this fixture.

A decisive second diagnostic: even if all six missing gold relations had
probability 1 and every false path were deleted, holding admitted true scores
fixed yields only 8/13 complete answer sets at the existing product threshold
0.25 (q01–04, q08, q11–13). Three Apollo crew-member edges score 0.038–0.096,
and the Apollo commander edge scores 0.101. This is a deliberately optimistic
gold-only path calculation, not a model result or an unrestricted upper bound
on arbitrary spurious answer-producing paths. It rejects endpoint repair alone
as sufficient for the 10/13 floor under unchanged true scores. The old 0/13
result stands. Do not tune on this panel.

## Implementation and checks

occurrence_proposals.py generates deterministic pinned locators from verified
source bytes and native offsets, then exposes a separate numerical proposal
scorer. The pinned upstream GLiNER source (Apache-2.0, commit
beb41b3839267952d0f063c04dd6236e9fd93a38), gliner/modeling/base.py
TokenRelex represent_spans and pair scoring and gliner/modeling/span_rep.py
TokenMarker, supply the exact interface: span_rep_layer(contextual_words,
inclusive_span_indices), followed by ordered concatenation, pair MLP and
relation-prompt dot product. No copy of upstream implementation is required.

The scorer checks the world/model pins, reproduces old endpoint vectors to
1e-5 and verifies all native pair inputs against ordered concatenation before
attempting a new pair. New incident pairs are scored in blocks; old scores
are not rewritten and all predicate competitors are returned. The caller
must use the verified full-anchor loader and trusted proposal builder; this
is not a public untrusted-input API or a transaction/publish API. Calibration
and independent semantic admission still need qualification.

Run from this folder:

    python -m unittest -v test_occurrence_proposals

Eight tests passed on a local copy of the source text (all four hashes
verified) and the necessary public receipt/task fields transcribed from the
repository; separate direct JSON checks corroborate the candidate and
optimistic-path calculations. Pair/endpoint projection tests use a small
fake Torch head and test both corrupt old input and corrupt endpoint refusal.
No actual new checkpoint scoring was run: pinned GLiNER package and weights
are absent in this environment, and network access from the execution
container is unavailable. The tests do not demonstrate semantic quality,
native numerical compatibility on newly proposed rows, or production writes.

## Handoff: smallest discriminating authorized development experiment

Request a checkpoint-capable collaborator to qualify the seam, using the
existing Relex pinned runtime and a separate declared public development
fixture with independently frozen roles, source locators and answer sets.
Do not use the frozen NASA answers for tuning or reopen the registered
scientific evaluation. The prior receipt may only be used to validate
unchanged endpoint projection mechanics.

1. Use the actual verified full-anchor loader; make a proposal once during
   ingestion; block encoder/tokenizer and source access when scoring.
   Compare old span vectors and every old pair against the native path,
   require <=1e-5 maximum error and zero calibrated decision changes;
   reject on mismatch. Preserve all new directed predicate logits and
   source locators. Measure source scan, projection, block scoring and bytes.
2. On a new real small joint corpus, predeclare two independent factors:
   ordinary candidate admission versus exact occurrence proposals, and
   short labels versus explicit role/predicate definitions. Rebuild the
   whole corpus jointly for schema changes. Freeze the panel before model
   predictions and obtain the required separate-pilot authorization.
   Use the same underlying model, two numerical updates and an independently
   competent ordinary text comparator. Include homonyms and roles that
   cannot be inferred merely from repeated names.
3. Report exact complete answers, per-need evidence, false positives,
   missing endpoints and decisive relation interventions/restoration.
   Use the existing explicit-key, unbound and BM25/dense/union/RRF controls
   where applicable, at matched evidence-opening budget; report lifecycle
   costs and pins. Compare unchanged and expanded inventories without
   assuming new pairs are relations. Kill the route if the ordinary reader
   remains below the independently declared competence floor; do not hide
   fallback answers. If it passes, validate a candidate write independently
   against source evidence and publish through the existing expected-head
   transaction path with rollback. Until then no shared write is accepted.

This separates candidate discovery from fact admission. The failed frozen
reader is unchanged, and the independently owned answer loop remains intact.
