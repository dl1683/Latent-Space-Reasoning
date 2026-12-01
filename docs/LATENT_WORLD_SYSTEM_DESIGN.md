# Persistent Latent World: System Design Proposal

**Status:** design synthesis, not an implementation claim.
Core dated 27 November 2026; hypothesis-field addendum dated 30 November 2026.

This document turns the repository goal, owner direction, existing architecture
proposals, results, and failure ledger into one system design. It is meant to
guide the next implementation and evaluation decisions. It does not replace
[GOAL.md](../GOAL.md), authorize a model run, or claim that the proposed system
already exists. It reconciles the [branch assessment](ARCHITECTURE.md#persistent-latent-world-branch-assessment),
[whole-world evaluation protocol](WHOLE_WORLD_EVALUATION.md), and current
[results](RESULTS.md) and [failure ledger](FAILURES.md); links below identify
the specific evidence behind decision gates.

## Recommendation in one page

Build a task-time planner over one persistent, source-grounded world that is
maintained without seeing future tasks. Treat a “large planning model” as the
planner policy over this world; a larger prompt window alone is a baseline, not
the design. Compare recurrence, joint-state revision, an action-conditioned
predictive-state candidate, and a hypothesis-field candidate under the same
interfaces and costs. The predictive-state candidate asks whether the world
can discover and preserve distinctions that become important under later
source or rule edits. Its evidence remains mathematical only. The hypothesis-
field pilots are narrow supervised component results, not a learned
whole-world demonstration.

One new exact ALARM diagnostic shows that unconditional target relevance can
miss context-specific effects of a factor edit. The scopes and edits were
supplied and synthetic; it falsifies one pruning shortcut, not the larger
learned-world hypothesis.

The next work already in the registered path remains reader qualification,
planner calibration, integration preflight, and then the held comparison. The
new rule-edit study is a separate future proposal and must not alter that
protocol. Today the four-case input packet is still in independent custody, the
eight-task planner is unqualified, the registered 10-point superiority gate
remains active, and the system lacks learned task-to-world addressing.

## 1. Product contract

Given a changing corpus, a task, and an optional memory attachment, one
reasoning service should identify the task's material evidence needs, explore
the relevant persistent world, evaluate direct and indirect evidence, and
return findings with source lineage, uncertainty, conflicts, and consequential
unknowns. A maintenance process should update that same world as sources
change, before it knows the future task. Routine reasoning should operate on
the retained world and reopen original sources selectively for grounding,
ambiguity, or recovery.

The central object is a **versioned computational world**, not a compressed
document, vector index, or catalogue of preselected answers. The service may
contain specialized encoders, transitions, and workers internally, but these
share one world, one source history, and one task-facing contract. A caller
can attach or omit the world while sending the same task to the same reasoning
service.

The phrase **large planning model** describes the task-time role, not a claim
that a longer-context language model alone solves the problem. That planner
receives a task, one pinned world view, and an access budget; it infers evidence
obligations, chooses bounded inspections or computations, revises its plan as
evidence arrives, and returns grounded findings or explicit unknowns. Feeding a
larger raw corpus into a prompt can be a control, but it does not provide
persistent revision, task-directed coverage, or evidence accounting. The
research target is the complete planner-plus-world system. The planner may
initially use a conventional language model; no custom foundation model is
required to test the system contract.

### Required behavior

1. Infer obligations from broad task language. An obligation describes the
   entity or event, relation, role, time and version scope, what would support
   or defeat it, relevant alternatives, and what remains unresolved.
2. Address useful information even when its source wording does not repeat the
   task wording. Similarity can suggest candidates; it cannot certify the
   relation or its scope.
3. Preserve multiple supported, contrary, historical, and hypothetical
   possibilities instead of averaging them into a false singleton.
4. Track what was observed, derived, simulated, withheld, unexamined, and
   withdrawn. An exhausted search or missing coverage is unknown, not proof of
   absence.
5. Revise the current world when evidence changes while retaining historical
   pins and unaffected dependencies.
6. Return findings whose citations reopen to exact source versions and spans.
   Derived claims also identify the retained computation and its dependencies.
7. Provide the same reasoning behavior with memory omitted, so the memory's
   contribution can be tested directly.
8. Account for encoding, maintenance, storage, verification, task inference,
   evidence reads, fallbacks, and recovery across the whole lifecycle.
9. Preserve or explicitly flag distinctions that become material under
   plausible later changes to the rules interpreting the evidence.

## 2. System at a glance

    Multimodal sources, source revisions, and rule revisions
                 |
         source adapters and encoders ---- exact source locators
                 |                              |
                 +----------> immutable evidence and revision log
                                  |
                     shared versioned latent world
                    /                             \
       query-blind maintenance             task-time planner
       propose / challenge / repair        infer needs / explore
                    \                             /
                     verifier and evidence bridge
                                  |
              grounded findings, conflicts, or unknowns
                                  |
                 independent evaluation and cost ledger

The exact evidence log and latent world are complementary. The world carries
reusable internal organization and computation. The evidence log supplies
identity, history, audit, and a selective fallback. The system earns its
purpose only if repeated queries can use the world without repeatedly
re-encoding or decoding the corpus while preserving task-level completeness
and grounding.

## 3. Logical state and contracts

These are logical records. They can be packed or stored differently as long as
their behavior and accounting remain inspectable.

### 3.1 Source event

Each source version is immutable and identified by a source ID, content hash,
origin, modality, ingestion time, effective time when known, authority role
when known, and a parent revision event. Source locations are modality-native:
byte spans for text, page and crop for documents or images, and time/frame
intervals for audio and video. Corrections, additions, withdrawals, and
restorations append events; they never silently rewrite a prior pin.

Changes to evidence and changes to rules that interpret evidence are distinct
event types. A `RuleEvent` records the rule or policy generation, semantic
scope, effective interval, authority and witnesses, and parent generation. It
may follow new source evidence or a corrected rule. A hypothetical rule edit
uses a disposable `RuleScenario` branch and never advances the persistent rule
generation. A rule edit can change which facts matter without changing any
fact, so invalidating only source-dependent items is insufficient.

The source register is the authority for what bytes were available. A matching
hash proves identity only; it does not prove truth, authority, relevance, or
complete corpus coverage.

### 3.2 Latent observation

An encoder maps a source span or multimodal region to a latent observation and
stores the encoder/model version, modality, source pointer, alignment, and
uncertainty or residual information needed to interpret it. Multiple source
observations may share a latent neighborhood without sharing identity or
origin. Exact source spans remain recoverable for citations and challenge.

Provenance has three distinct levels: source-revision identity, occurrence
identity (a particular span, node, or time interval within that revision), and
the binding from a derived semantic role to one or more occurrences. Two
occurrences can currently produce the same latent output without becoming the
same occurrence. Every derived role must retain an occurrence locator, a
recoverable source-linked residual, or an explicit unresolved state, together
with the transform and applicability versions. A bag of source IDs does not
preserve which occurrence filled which role when a later correction splits
previously equivalent outputs. On correction, retain the old pinned binding,
create a new version, and invalidate affected dependencies. If a role cannot
be rebound from the allowed source archive, propagate `unknown` rather than
reusing an old aggregate. An external locator or archive is a valid exact
fallback, but its storage, reads, recovery, and repair work count against the
same lifecycle budget.

The world must not turn an unmeasured coordinate into a verified zero. If the
retained observation underdetermines a downstream consequence, carry a sound
interval or alternative set, request a discriminating observation, or abstain.

The representation target is **future-relevant predictive sufficiency** over
an explicit family of task actions and source/rule edits. If two source worlds
collapse to the same retained state but a valid later edit makes their
independently verified consequences differ, the representation has lost a
material distinction for that edit family. The maintenance worker must split
the state, preserve a source-specific residual, or mark the consequence
unresolved. It need not preserve every byte inside latent state: the exact
source archive remains the recovery path, and every fallback is charged. No
finite probe family proves sufficiency for arbitrary future questions.

### 3.3 Relation and computation

A world item can represent a relation hypothesis, conflict, gap, or reusable
computation. It records:

- its semantic roles, entity/event identities, time and version scope;
- supporting and contrary source origins and exact witness locations;
- the computation's input domain, output meaning, calibration evidence, and
  held-out predictions;
- dependency IDs and source or rule events that can invalidate it;
- uncertainty, coverage limits, alternative hypotheses, and publication state;
- creation, challenge, revision, withdrawal, and restoration costs.

An operation's key or latent address is an implementation detail. It cannot
stand in for its semantic contract, evidence, or applicability limits.

Hypothesis generation and derivation support have separate semantics. A
query-blind worker may retain cyclic candidate links as hypotheses, but a
cycle cannot ground its own conclusion. A supported finding needs finite
source/rule witnesses, or explicitly declared monotone least-fixed-point
semantics over grounded source/rule seeds. On withdrawal, recompute affected
regions from surviving anchors; mutually supporting links with no remaining
anchor provide no support. Do not extend this reachability result to negation
or probabilistic latent dynamics without separate semantics. Recursive Datalog
and exact grounded closure are controls, not evidence of learned link
discovery; see [the grouped-withdrawal diagnostic](RECURSIVE_GROUNDED_SUPPORT.md).

### 3.4 World version and task finding

A world version pins the source revision, rule/operator generation, encoder
and transition versions, active and challenged relations, dependency index,
coverage state, and a content-addressed snapshot. A late task reads one pinned
version; it cannot silently mix current and historical evidence.

A task finding has a stable need ID; normalized target and relation; scope;
status (`supported`, `defeated`, `conflicted`, or `unknown`); exact source and
derived evidence; provenance path; uncertainty; and any unresolved condition.
A finding also marks each statement as `observed`, `derived`, `simulated under
the pinned rules`, or `counterfactual under a named source/rule edit`, binds it
to the world and source/rule pins, and records the next discriminating evidence
request or follow-up question for consequential unknowns. The evaluator scores
these types separately; a simulated or counterfactual consequence must never
be presented as an observed fact. A negative claim is permitted only with a
declared eligible-source universe and a complete, non-exhausted coverage
receipt for that universe.

### 3.5 One shared WorldPin and WorldView

The runtime needs one atomic **WorldPin** that identifies the verified source
epoch, corpus journal head, active latent publications, encoder and model
fingerprints, active rule/operator generation, dependency/invalidation state,
uncertainty/coverage state, and the historical parent. These parts must be
committed together. A text reader
and a latent reader cannot independently select pins and then claim to have
read the same world.

A read-only **WorldView** is opened over that pin for task-time use. Its common
operations include need-linked search, exact source open, relation or coverage
probe, bounded composition, hypothesis branch, history lookup, and explicit
refusal. Each receipt binds the task need, WorldPin, source/version witnesses,
latent operation and dependencies where applicable, coverage status, exact
bytes opened, and charged work. Stable operation IDs and coordinates remain
internal; the planner chooses a task-relevant candidate from returned,
need-linked opaque handles. It cannot submit an internal ID, coordinate, or
caller-chosen readout.

Opening the view also returns a `WorldOpenReceipt`, before any task action.
It binds the requested `WorldPin` and records the source head, checkpoint and
lineage replayed, source epochs and bytes verified, the exact corpus
empty-frame configuration digest, journal revision and digest, journal events
and payload bytes replayed, native publication and numeric-row bytes verified,
cache state, resource limits/reservations/spent totals, and measured setup
work. `open` takes one aggregate, vector-valued budget with hard caps for each
declared deterministic resource category; reaching any cap returns an
incomplete/refusal status without silently opening a partial or mixed world.

Keep source membership distinct from coverage validity at the future
address/apply seam. A host-only `CoverageValidityCertificate` binds the
immutable intent/derivation, operation semantics, scoped task obligation,
eligibility-rule version, and complete coverage/delta frontier to this same
`WorldPin`. It establishes whether a result or substitution remains valid
under that pinned eligible universe; it grants no source-byte access. Separately,
`WorldMembership`, issued only after the `WorldOpenReceipt` validates the full
pin and lineage, establishes which exact source versions belong to the world
and may be opened. Membership does not establish complete eligibility or
uniqueness, and a coverage certificate does not authorize a witness read. The
existing apply receipt can reference both records internally while preserving
the current planner-facing schema; do not expose the candidate universe or
certificate internals. An eligible addition, withdrawal, replacement, rule
change, or incomplete delta requires coverage revalidation even when old
positive witnesses are unchanged. If the obligation's value stays constant
while its support changes, preserve it only after refreshing and verifying its
provenance. This is a target contract, not an implemented receipt.

Macro certificates are obligation-relative. A pre-task manifest binds a
world-invariant typed projection grammar over the macro's declared outputs
(including value, provenance granularity, and coverage/completeness), together
with proof rules and counterfactual scope schemas. The grammar may be
compositional, but its inventory, schema shape, and ordering must be identical
across paired worlds; it must not expose outcome-dependent branches, witness
identities, certificate widths, or projection availability before selection.
The planner selects the registered projection from the task need before seeing
the operation result. Its scope is anchored to that need, WorldPin, and
intervention view; neither planner nor host may narrow it after observing a
branch or substitute a weaker projection.

For a finite, sound, coverage-complete scope X, a certificate for projection F
must distinguish the actual world from every feasible world with a different
F outcome, retaining joint constraints. Thus exact provenance can require more
observations than value alone, while an invariant F outcome can be certified
without identifying a unique branch. A sound outer approximation may provide
a conservative certificate. If coverage or a bounded proof search cannot
establish sufficiency, return unknown/refusal. This certificate proves only
the declared projection under the registered computation; it does not prove
that the projection captures the user's natural-language intent or that the
computation models the source semantics faithfully.

See the [adaptive-depth analysis](LATENT_ADAPTIVE_ROUND_DEPTH.md) and
[obligation-certificate note](LATENT_MACRO_OBLIGATION_CERTIFICATES.md) for the
finite scheduling and marker diagnostics behind this contract. They do not
establish learned planner or latent-world performance.

Mark physical page I/O, peak process memory, and elapsed CPU as measured or
unavailable unless the opener enforces them. Charge setup cost to the task and
report cold and amortized cost over later tasks. A warm cache may change the
measured cost, but not the pin or receipt's verified artifact identities.

This is a required interface contract, not a guarantee of the current child
APIs. `JournaledCorpusWorkspace.__init__` eagerly reads and replays the full
suffix before `snapshot_at` can enforce its historical limits. The new,
not-yet-regression-tested `open_snapshot_at` path preflights event count and
payload size before it materializes and replays only the requested prefix.
That preflight is not yet complete: it calls `_read_root` first, which selects
the `corpus_root` BLOBs before checking their fixed lengths, and the opener has
no argument for the root manifest's expected selected journal digest. Require
root-row type/length preflight and an expected-digest comparison against the
selected revision metadata before fetching prefix payloads; still replay the
entire chain and compare the final digest again. The existing writer
constructor remains unchanged. `NativeWorkspace.attach_bounded`
now offers the matching child-level refusal path: one budget follows publication
manifests, flat or shared numeric rows, reader fingerprinting, and the history
replays needed for operator and operand-observation validation. Its receipt
reports cumulative file count and bytes, reserved numeric bytes and logical
rows, shared-row reference entries and history rows, and replay units. Budget
exhaustion returns no memory object. These are deterministic accounting
categories, not a demonstrated peak-memory or CPU bound. The child native
restore now reserves named numeric buffers from validated row counts and the
reader's actual dimensions, with different backing allowances for flat and
shared rows. Focused selector, publication, workspace, and recurrence tests
cover unequal widths, both storage layouts, and refusal before row reads. This
does not measure total process memory or bound Python allocator and NumPy
internal scratch. Generic replay units also do not express the arithmetic cost
of source-exclusion validation. A root opener still has to compose source
lineage, corpus journal, and native work under one receipt before it can claim
complete open limits. See the
[bounded child-open analysis](WORLD_OPEN_REPLAY_BOUNDARY.md).

#### Root-open limits are a resource vector

One scalar `replay_units` total is not a CPU limit, and serialized-byte
multipliers are not a peak-memory limit. The coordinator should carry named
limits, reservations, and observed totals for each resource category. At a
minimum, distinguish source epochs and bytes; corpus logical rows and payload
bytes; native file reads, row bytes, shared references, and history rows;
restore scratch bytes; projection dot-product work; and bounded selection or
sort work. Keep physical SQLite page I/O, measured peak process memory, and
elapsed CPU time labeled as observed or unavailable unless the opener actually
measures and enforces them. Do not merge unlike quantities into one score.

| Category | Reserve before work | Report as |
| --- | --- | --- |
| Metadata | Root/child manifest bytes and bounded decoded-schema scratch | Bytes and fields parsed; reject oversized or malformed roots before opening children |
| Source lineage | Epoch count, delta/checkpoint bytes, and replay records | Reserved and processed epochs/bytes; verified parent and head digests |
| Corpus journal | Prefix event count and payload bytes, using SQL preflight before fetching BLOBs | Logical rows and payload bytes replayed; expected and verified journal digests |
| Native store | File count/bytes, logical rows, shared references, history records, and simultaneous row buffers | Per-kind reads, processed rows, and peak overlapping buffers; never infer SQLite page I/O from row counts |
| Restore memory | Final output bytes plus maximum block scratch from validated `D`, `w`, `k`, dtype, and algorithm | Reserved peak for this algorithm; measured process peak only when available |
| Deterministic work | Projection multiply-accumulates, source-exclusion dot products, and a named selection/sort bound | Reserved and executed work by operation; not elapsed CPU time |
| Runtime telemetry | No deterministic cap by default; declare any OS-enforced deadline or resource ceiling separately | Cold/warm elapsed time, process memory, CPU time, and page I/O when measured |

The proposed receipt shape is `requested_pin`, `status`, exact child pins and
artifact digests, `limits`, `reserved`, `spent`, `observed`, cache state, and an
optional refusal category. Keep all four resource maps separate. A refused
open records the resources reserved or spent before refusal, but carries no
view or usable child handle. Caches may lower observed I/O or time; they never
change the verified artifact set, skip semantic validation, or raise a limit.

Before materializing source deltas, journal payloads, or numeric rows, parse a
size-bounded root manifest, validate field types and fixed digest lengths, and
resolve the exact child pins. Bound decoded manifest scratch as well as file
bytes. For the corpus root row, check `typeof` and `length` for `frame` and
`stream` before selecting their BLOB values; the current format requires 32
and 16 bytes respectively. Check the root's expected source and selected
journal digests before reading their payloads. For a corpus prefix, that
digest check only rejects a mismatched pin: the opener must still replay and
verify the complete parent chain and final digest before release. Reserve the
aggregate resource vector before each costly read or allocation, then record
both the reservation and actual bytes or rows processed. If any child refuses
or any pin, digest, schema, or semantic check fails, return no `WorldView`.

Native restore scratch is preflighted from validated row counts and the
reader's actual dimensions and dtypes. Let `D` be retained continuations, `w`
the hidden width, and `k` the key width. The quantized projection still uses
`D*w*k` integer multiply-accumulate work. The production child restore now
consumes derived address/value rows through bounded generators, processes
source-value quantization in 256-row blocks, and validates serialized groups
with a reusable block mask. `RetainedSelector.shard` preallocates the final
int8 key/value outputs, retains source identity order, and uses reusable
quantization, projection, magnitude, and mask buffers. Before reading rows, the
opener validates the actual key map and reserves from
`R = S(8w + k) + 16Dw`, `O = Sw + D(w + k)`, and the maximum block scratch;
the row backing factor is one for flat storage and two for the shared block
list plus joined payload. Focused tests exercise unequal `w` and `k`, both
layouts, and cap refusal before the payload read.

This is a named-buffer reservation for the native child restore, not a bound
on process RSS, Python object allocation, allocator behavior, or all
NumPy-internal scratch. The shared reader still overlaps verified block
strings with the joined payload. Source-exclusion semantic replay needs a
separate charge for eligible dot products and selection/sort work; current
replay units do not describe that cost. These deterministic work counts are
resource proxies, not promised wall-clock bounds. A root opener still must
aggregate source lineage, corpus journal, native storage, and semantic work
under the proposed `WorldOpenReceipt` before the complete world has resource
limits.

The planner-facing protocol separates model actions, execution receipts, and
verification receipts:

- **TaskNeed**: need ID; entity/event and relation sought; time/source scope;
  materiality; support and defeat tests; alternatives; unresolved condition;
  and one or more registered obligation projections selected from the task
  before operation output is visible. Keep each requested projection
  independently trackable. Each child need carries its direct parent need ID;
  preserve these links when needs are decomposed or extended.
- **NeedDiscoveryReceipt**: parent task-need ID; each newly added child need ID
  explicitly bound to that parent; the exact prior receipt IDs that exposed
  the subneed; and a concise rationale. Discovery is additive: the parent
  need, its scope, and its requested projections remain unchanged. Finalization
  accounts for the parent and every child separately.
- **NeedRevisionReceipt**: prior and resulting need IDs; an exact prior-to-new
  value mapping for every changed need field and projection; the child needs
  and projections that remain unchanged; and immutable task-span IDs/digests
  or explicit clarification-span IDs that prompted the correction. Corrections
  are append-only. A supersession mapping must cite a task-text span that
  directly corrects the earlier reading or unambiguously resolves its scope;
  any delegated authority must be named and scoped by that text. A merely
  related sentence is insufficient. Source authority and operation outcomes
  may change a finding's status or reveal new needs through a
  NeedDiscoveryReceipt, but cannot rewrite the requested obligation. An
  inconvenient result, missing witness, or expensive route is not authority
  to weaken it. If task text leaves multiple readings, retain the alternatives
  or report unknown. Finalization accounts for every original material need
  and child projection as supported, defeated, conflicted, unknown, or
  justified-superseded.
- **WorldAction**: a tagged action for address, select/apply, exact read,
  hypothesis branch, need declaration/discovery/revision, or finish. Every
  action names its need and prior receipt.
  Select/apply references one handle returned for that need and one registered
  projection. The host executes that selected handle exactly and cannot
  substitute a semantic alternative. Exact read names a source locator from a
  prior receipt. Finish names a typed finding and verified-read IDs from this
  episode. Each action carries only bounded source, call, token, and compute
  allowances.
- **AddressReceipt**: ephemeral receipt ID; need ID; full WorldPin and
  intervention-view digests; projection-schema digest; randomized, need- and
  pin-bound candidate handles; task-relevant generic descriptions; and
  bounded, non-outcome scope and cost metadata. Stable operation IDs remain
  host-side. Empty or incomplete addressing is unresolved, never proof of
  absence.
- **OperationReceipt**: address-receipt ID, selected handle, projection ID,
  WorldPin, operation-manifest digest, result hypotheses, exact source
  locators, support circuit, coverage state, invalidation footprint, and
  measured work. It distinguishes unverified locators from verified reads.
  For a conditional macro, it references a checked guard certificate or a
  proof that the requested projection is invariant across unresolved feasible
  branches; a trace alone is insufficient. The task model sees only the
  task-authorized result and evidence leads, not stable operation identity.
- **VerificationReceipt**: exact source artifact/version and span, verifier
  and policy identity, status, ordinary verified-read ID when verification
  succeeds, and measured source bytes/work. Every cited read passes through
  the same pinned verifier. A manifest-declared mandatory witness group may
  be verified automatically after selected apply and co-returned in the same
  outward response, but apply and verification remain separate internal
  events and costs. Any individually successful read may retain its ordinary
  verified-read ID, but a missing, stale, partial, or over-budget group cannot
  certify the requested projection or settle a negative.
- **ActionReceipt**: the public transition envelope linking the preceding
  action to its address, operation, and verification receipts, with need,
  WorldPin, coverage/uncertainty, and aggregate budget status.
- **HostAuditLedger**: stable operation and source identities, complete branch
  and certificate traces, exact prompts/schemas/masks, each internal
  verifier/executor call, and all costs. It supports independent attribution;
  fields that reveal answer-conditioned branches or witnesses are not exposed
  to the planner before selection.

The action grammar and every constrained-decoding mask are part of the
planner's evidence. Derive legal fields and candidates only from the frozen
generic action schema, the planner-visible task, the pinned `WorldView`, prior
receipts, and declared budget. Never use evaluator gold, adjudicated need
sets, answer labels, task-specific target routes, or gold-selected operation
IDs to construct them. Record each exact model-visible frame, schema, and
allowed action/token set for audit; keep refusal or unknown legal at every
phase. Parsing a valid action, or choosing from a gold-filtered singleton
mask, is not evidence of planning competence.

Every action must be a legal transition from the immediately preceding receipt
and remain within the task's declared budget. Count external model rounds
separately from every internal operation and verification call; co-returning
mandatory verification may save a round only when the complete group fits the
declared limits. The task is read-only: a counterfactual creates a disposable
branch, while only the maintenance publication protocol can create a new
persistent pin. This is a target schema; the registered model-facing wire
currently exposes search/read only.

The repository currently mixes durable child artifacts with process-local
objects, so those must not be treated as interchangeable pins:

- `SourceDelta` and its descriptor form a parent-linked lineage artifact.
  `TaskWorld.from_source_epoch` needs the previous feed state to replay a
  delta, so the root must name a checkpoint plus its exact suffix or preserve
  the full lineage.
- The corpus journal persists event rows and a frame digest, but not the empty
  `CorpusBindingMemory` configuration used to reconstruct that frame. A
  `CorpusRevision` also carries a process-local workspace owner; it is an
  opened value, not a serializable world pin.
- `NativeWorkspacePin` is an exact durable child identity: workspace ID,
  revision, source seal, and publication seal. `NativeSourceMemory` is the
  validated in-memory result of opening that child.
- `TaskWorld` and `RecurrentWorldMemory` are derived runtime views. The latter
  retains its exact `CorpusRevision`; neither object replaces a root manifest.

The root manifest must resolve these separate child identities into one
atomic handle. This is a substantive integration task, not an existing
guarantee. A worker drafts against one opening pin. The publisher rechecks the
source and world heads, replays the declared acceptance probes, and atomically
advances the pin only if the opening head is still current; a stale draft is
replayed or refused. A revision either publishes a new complete WorldPin or
leaves the prior pin unchanged. This transaction contract is not guaranteed
by the current separate APIs; see the
[repository branch assessment](ARCHITECTURE.md#persistent-latent-world-branch-assessment).

### 3.6 Crash-consistent root publication (proposed first cut)

The first coordinator should use a private child-store generation for each
candidate `WorldPin`. A root compare-and-swap over the existing shared child
heads is insufficient: `NativeWorkspace._commit` advances its publication
history, while `JournaledCorpusWorkspace.publish` appends to a separate event
log. A crash or stale root writer after either child commit could leave the
children ahead of the visible world.

Each committed root manifest should bind the source head seal and a recoverable
immutable source lineage (or a verified materialized checkpoint plus its
parent-linked suffix), corpus generation plus the exact empty-frame
configuration artifact/digest and journal revision/digest, native generation
plus `NativeWorkspacePin`, encoder/model and operator generations,
dependency, coverage and uncertainty digests, and parent `WorldPin`.
`write_source_delta` stores changes, not a full corpus snapshot, and
`TaskWorld.from_source_epoch` needs the preceding task world to apply them. The
corpus journal stores only the empty-frame digest, so the pinned root must also
retain or resolve the exact configuration artifact needed to reconstruct that
frame. A root pin therefore cannot retain only the latest delta:
`open(WorldPin)` must replay its exact source lineage or open an exactly pinned
materialized checkpoint, and charge the replay/setup work. Store source epochs
as immutable content-addressed objects referenced by the root; unchanged
source bytes need not be recopied into every child generation. Generation IDs
and artifact references must be immutable identities, not mutable directory heads or
ambient paths. Store enough information to verify every child pin and
manifest digest when opening history.

The source-lineage child must use a versioned canonical receipt, not a bare
lineage seal. Bind an immutable root-publication ID/generation and parent
`WorldPin` (or a separately defined acyclic root-context commitment), plus the
source-artifact identity, version, and content digest, to a checkpoint identity,
version, artifact digest, and state seal, followed by the ordered suffix entries
with their artifact identities, versions, content digests, parent seals, and
result seals. Artifact identities must be immutable IDs unique within a declared
store namespace; generation and content hashes alone do not distinguish
equal-content lineages. The chain must end at the declared source head. If the
final root manifest commits to this receipt, do not put that final manifest's
digest inside the receipt; the final manifest and `WorldOpenReceipt` bind the
receipt to the complete child-publication set. Domain-separate the canonical
receipt digest and never infer lineage from equal content hashes. Separate
two process-local records. `VerifiedBytesCapability` proves that immutable
bytes for one artifact ID/version and content digest passed a particular
verifier, UTF-8 policy, and offset-index schema. Its key includes all of those
identities, never the content digest alone. It retains the bytes but grants no
read access. For every root open, verify that the source-lineage receipt names
that exact artifact and issue a distinct `WorldMembership` scoped to the full
`WorldPin` and `WorldOpenReceipt`; only that membership may expose bytes
through `WorldView`. Reuse verified bytes across roots only when artifact
identity, version, digest, and verification policy all match, and charge
per-root lineage and membership work separately. The lineage receipt's
checkpoint and suffix are source artifacts, not latent-model checkpoints or
task-selected operations. The final manifest includes the lineage-receipt
digest, and `WorldOpenReceipt` binds it to the final `WorldPin` and complete
child-publication set. A latent operation or apply receipt separately binds
its action, operation version, task need, and witnesses to the full
`WorldPin`; neither source record grants operation authority. See the
[source-capability contract](CROSSOVER_INFORMATION_FLOW_AND_UTF8_CAPABILITY.md).

The proposed publication sequence is:

1. Read parent pin `P` and verify that every child artifact resolves to the
   exact generation and revision recorded by `P`.
2. Create unique private copies of those child generations. Write any new
   source epoch as an immutable content-addressed object, then perform corpus
   journal, latent publication and maintenance writes only inside the private
   child candidate. The source object becomes part of a visible world only
   when the root manifest references it.
3. Validate the complete candidate and freeze its child generations. Keep each
   child's own compare-and-swap and append-only journal checks enabled.
   After all child commits, sidecar cleanup, object finalization, and namespace
   changes, perform the qualified pre-root durability barrier. Reopen and
   validate the exact finalized artifacts; read-only validation alone is not
   a durability proof. If the barrier fails, do not execute the root CAS.
4. In one root-store transaction, insert the complete manifest `Q` and advance
   the root head only if it still equals `P`. The root CAS is the sole logical
   publication record; child current heads never define a `WorldPin`. On
   Windows, a successful SQL `COMMIT` is not yet permission to expose `Q` if
   its qualified durability barrier has not returned.
5. Keep all readers, writers, retries, successors, and GC behind one
   coordinator gate while the qualified post-root barrier runs. Expose `Q`
   and acknowledge it only after that barrier succeeds. If the barrier fails
   or the coordinator stops before it returns, treat the result as
   indeterminate: do not roll back the committed SQL transaction, expose `Q`,
   start a successor, or collect anything. Require exclusive recovery to
   reconcile the request record, root manifest, and exact artifacts before
   reopening the gate. All clients must use the coordinator; direct database
   opens bypass the visibility guarantee.
6. Open `WorldPin(Q)` by resolving its manifest, source head and lineage,
   generation IDs, exact child pins and digests. Historical opens follow the
   same path through the coordinator and never consult a child's current head.

Gate 2a must qualify the actual SQLite owner, not a sidecar probe. Before
untrusted work, capture the expected built-in VFS object from the same pinned
SQLite instance that opens the protected handles. The initial owner must not
register or unregister VFSes, load extensions, or expose arbitrary FFI/plugin
execution. Validate a service-generated absolute local path and volume before
open, reject URI filenames even if URI processing is disabled, open with the
explicit allowlisted VFS, and compare the live handle's `VFS_POINTER`
immediately after open. Initially prohibit `ATTACH`, raw SQL, and caller-
selected PRAGMAs/file controls; verify actual read-only, journal, synchronous,
locking, and mmap settings on every protected handle, plus actual file/volume
identity. Pointer equality identifies the top-level VFS only; it does not
establish file identity, configuration, or durability.

For strong same-machine client isolation, the coordinator must run under a
distinct trusted service identity; protect ownership and ACLs for its stores,
parent directories, binaries, and configuration; and open stores as the
service, with no client-held file handles. Authenticate the expected service
over local IPC. Named-pipe client rights must be explicitly limited to data
read/write and the client must authenticate the server; generic write can
grant pipe-instance creation, and a first-instance check alone does not
authenticate the server. If the distinct trusted identity is unavailable,
refuse the strong-isolation profile.

Admission starts closed on every coordinator restart. Before accepting any
IPC, retry, historical read, successor, or GC request, exclusively recover
the root, verify required manifests and historical closure within limits, and
establish a fresh qualified barrier for recovered state. Prior process
readiness or a cached reply is not reusable. Recovery or barrier failure keeps
the service closed.

The [Gate 2a VFS and service-boundary review](GATE2A_VFS_AND_SERVICE_BOUNDARY_REVIEW.md)
records the portable negative controls, threat assumptions, and qualification
limits behind these requirements.

Before step 4, a crash leaves `P` visible and the candidate is unreachable.
Garbage collection may remove an unreachable generation only after checking
both committed manifests and active candidate transactions. If a request's
commit or acknowledgement is uncertain, a database read-back alone does not
prove that publication is durable; resolve the durable request ID only after
recovery has reconciled the root and artifacts. If two candidates start from
`P`, one root CAS wins; the loser remains invisible and must be recomputed
from the winning pin rather than rebased by changing its parent pointer.

#### Windows power-loss durability is unresolved

The current development host is Windows, so Gate 2a must define and qualify a
Windows storage envelope before claiming power-loss durability. Microsoft
documents `FlushFileBuffers` as flushing buffered information for a specified
open file. Its `MoveFileEx(MOVEFILE_WRITE_THROUGH)` contract waits for the move
and explicitly promises a flush for a copy-and-delete move; those descriptions
do not by themselves establish that a same-volume rename has made its parent
directory entry durable. When cross-volume moves are enabled, Windows may
simulate them with copy and delete. Staging and final artifact paths must be
on the same supported volume; otherwise publication must refuse.

The root transaction also cannot inherit an assumed SQLite default. SQLite's
documented durability matrix distinguishes rollback-journal and WAL modes:
`EXTRA` adds a directory sync after rollback-journal unlink, while `FULL` in
WAL mode synchronizes the WAL on each commit. `FULL` in rollback mode may not
preserve the last commit across power loss, depending on the filesystem. The
existing native and corpus child writers require `journal_mode=DELETE` and
set `synchronous=FULL` ([native_workspace.py](../experiments/memory/native_workspace.py);
[corpus_binding_journal.py](../experiments/memory/corpus_binding_journal.py)).
That configuration is not evidence that their latest child commits, or a new
root commit, survive power loss on the target Windows volume. Pin and read back
the SQLite runtime/version, VFS, journal mode, and synchronous setting for the
root and every child generation. Qualify the separate immutable-object file
contents and namespace operations as well; syncing the root database cannot
make external child artifacts durable.

There is a Windows-specific SQLite VFS caveat. The inspected upstream Win32
VFS source snapshot marks `syncDir` unused in `winDelete`, so the generic
`EXTRA` description does not establish a parent-directory flush on that VFS.
This source finding does not identify the SQLite library bundled with the
current Python runtime. Pin and inspect the effective SQLite source ID, build,
and VFS before relying on any journal setting. The detailed
[Windows root durability review](WINDOWS_ROOT_DURABILITY_REVIEW.md) records
this audit and a candidate envelope using a dedicated local NTFS volume and a
narrow privileged volume-flush broker; neither is implemented or qualified.
If that envelope is unavailable, a single-transaction chunk store is an
alternative to evaluate, not an assumed solution.

Gate 2a must identify the VFS on each actual protected database handle. A
version/source-ID probe alone is insufficient: the Python binding passes a
null VFS name, which selects the process default, while registration can
change that default. The coordinator should open through the pinned SQLite
owner with an explicit allowlisted VFS and compare the live handle's
`SQLITE_FCNTL_VFS_POINTER` with the expected object. A separate probe linked
to another SQLite copy cannot certify the protected handle. If VFS shims are
allowed, the owner must also capture and validate the full VFS stack, failing
closed if the diagnostic is unavailable. This identity check still does not
qualify durability; see the
[runtime VFS contract](WINDOWS_ROOT_DURABILITY_REVIEW.md#gate-2a-runtime-vfs-identity-requirement).

Use [Microsoft's FlushFileBuffers contract](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-flushfilebuffers),
[MoveFileEx flags](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-movefileexa),
and [SQLite's synchronous matrix](https://www.sqlite.org/pragma.html#pragma_synchronous)
to state the supported implementation precisely. A process-kill test proves
application-crash recovery only. Gate 2a must distinguish that from OS-crash
and power-loss evidence, identify the supported Windows/filesystem/storage
configurations, and inject faults after artifact writes and flushes, generation
finalization, child commits, root commit, and before acknowledgement. After
recovery every open must resolve to the complete old pin or complete new pin,
never a mixed world; do not claim power-loss durability beyond the tested
envelope. Keep collection disabled wherever that durability contract is
unqualified.

For any Windows design that uses a post-root barrier, the coordinator gate in
step 5 is part of the correctness protocol, not merely an operational
optimization: SQLite may make a committed row visible before the separate
barrier succeeds. Process-local locking is insufficient if any other process
can open the root store directly. The fault matrix must pause between SQL
`COMMIT` and barrier completion and demonstrate that concurrent readers,
successors, retries, and GC cannot observe or act on the candidate.

The enforcement boundary is not implemented. The repository has no root
coordinator or composed `WorldOpenReceipt`; `NativeTaskWorldPin` is a narrower
child-level binding. A process-local lock coordinates only code paths that
honor it. If the supported Windows claim must exclude other processes running
as the same user, a candidate boundary is a separate owner service whose
service SID alone can read the root and child stores, with clients using an
explicitly ACLed IPC endpoint and receiving no database paths or raw handles.
Windows supports service-SID access control for service-owned objects and
security descriptors for named pipes, but the default named-pipe DACL grants
read access to Everyone and anonymous users; the endpoint needs a deliberate
DACL. See [service SID documentation](https://learn.microsoft.com/en-us/windows/win32/api/winsvc/ns-winsvc-service_sid_info)
and [named-pipe security](https://learn.microsoft.com/en-us/windows/win32/ipc/named-pipe-security-and-access-rights).
Use a local-only endpoint: Microsoft notes named pipes may be remotely
accessible when the Server service is running, and recommends denying the
`NETWORK` SID or using local RPC. Keep the endpoint closed during startup
recovery and expose it only after the root and all referenced artifacts are
reconciled. Run the coordinator with a least-privilege service token; isolate
the privileged volume-flush capability in a broker restricted to the
configured volume. This role split and startup gate are also candidates, not
implemented behavior.
This service/ACL boundary is only a candidate and may require privileged
installation; it is not present or qualified. Treat any no-bypass guarantee
as unmet until the owner boundary and its ACLs are implemented and tested.
Administrators remain within the trusted machine-management boundary.

The retry contract must survive a later successor, not only an immediate
read-back. Give each publication request a durable unique ID bound to its exact
parent pin and candidate-manifest digest, and record it in the same durable
transaction as the root manifest and head CAS. On retry, resolve that ID before
checking the current head: return the original committed pin even if a later
publication has advanced the head, and reject reuse of the ID with a different
parent or manifest. Retain the binding for the advertised retry horizon. Each
private child copy also needs a manifest-bound physical generation ID distinct
from copied child identities such as `workspace_id` or corpus stream ID; those
logical identities and revision numbers can be shared by sibling copies.

Candidate reservations, committed references, historical-reader leases when
history retention is finite, and GC tombstones must share one durable registry.
Retained manifests protect history when history is not collected. Reserve every
generation before a builder can adopt it; the root CAS atomically converts
those reservations into committed reachability. GC may durably tombstone a
generation only when it has neither committed references nor active
reservations or leases, and a tombstoned ID cannot be adopted or resurrected.
Unlink only after the tombstone commits, with recovery completing pending
unlinks. Until this registry exists, disable GC and charge retained storage.
These are requirements inferred from protocol diagnostics, not implemented or
crash-tested guarantees.

This leaves the child-store invariants strict and moves the atomicity boundary
to a new root manifest. Full child-generation copies are a correctness
baseline only when the parent is quiescent, no child writer or hot SQLite
rollback journal is active, and every copied file and parent directory is
durable before root CAS. Both existing child constructors open SQLite in
`rw` mode, so a read-only filesystem mount is not automatically compatible;
do not hard-link mutable SQLite files. Bounded child paths now exist for both
the corpus prefix (`open_snapshot_at`) and native state
(`NativeWorkspace.attach_bounded`). Neither has regression evidence or a root
`WorldOpenReceipt` composition yet, and the current native fixed-factor scratch
allowance and generic replay-unit counter do not bound rectangular projection
memory or its arithmetic work. The root coordinator must reserve a
dimension-aware resource vector before materialization, open exact child pins
under one receipt, and refuse the whole view when any child refuses. Full-copy
time, bytes written, storage amplification and recovery cost are unknown.
Immutable content-addressed payloads may later be shared only when writes
cannot mutate them. Crash-point and competing-writer fault injection must
show that every open resolves wholly to `P` or `Q`, historical reads remain
exact, and collection preserves every referenced artifact. This is a protocol
proposal, not an implemented coordinator or evidence of latent-world reasoning
competence. Add lost-acknowledgement-after-successor, mismatched request-ID
reuse, and GC racing generation reservation, root publication, crash recovery,
and historical-reader lease cases to that fault matrix.

## 4. Runtime components

### 4.1 Ingestion and shared representation

Modality adapters create source-aligned latent observations and keep locators
back to original evidence. Text is the first implementation slice; image,
audio, video, and structured data must fit the same source/version/provenance
contract. Do not call the design multimodal until a task depends on evidence
that the text-only arm cannot supply and the system returns a grounded answer
from that modality.

Build cost includes both the base model and per-corpus encoding. Store the
model, tokenizer, projection, and adapter identities with every observation.
Unchanged source versions reuse their encodings. A source edit produces a new
observation only for changed regions, plus explicit work to repair affected
relations and latent state. Rule and operator edits advance their own
generation and trigger probes for computations whose meaning or applicability
may have changed, even when all source bytes are identical.

### 4.2 Persistent latent world

Use a hybrid, multiscale state rather than choosing between a raw vector bank
and a symbolic graph:

1. **Observation layer:** source-conditioned latent rows and modality
   alignments.
2. **Relational layer:** learned links, roles, temporal scopes, contradictions,
   alternatives, and open questions.
3. **Dynamics layer:** reusable transformations and joint state transitions
   that compose observations into later consequences under pinned rules.
4. **Coverage layer:** what has been examined, what remains possible, and which
   absences are or are not justified.
5. **Active workspace:** a bounded task-specific view over the persistent
   world, with branch state and receipts; it is not the world itself.
6. **Predictive probe surface:** action-conditioned predictions for declared
   task operations and candidate source/rule edits, tied to domains, witness
   paths, uncertainty, and recoverable source-specific residuals.

The world supports append, challenge, revise, retract, restore, branch,
compose, query, and historical-read operations. Every accepted edit is
transactional: publish a new pin only after source identity, dependencies,
uncertainty, protected behaviors, and resource limits are checked. Failed or
deferred work remains visible in the ledger.

### 4.3 Query-blind maintenance

Maintenance receives source and rule revisions and the prior world, but not
future task text, task seeds, target answers, evaluator labels, or chosen task
routes.
Workers can have different proposals, but they publish into one versioned
world through a common admission protocol:

1. Detect changed, newly connected, contradictory, weakly covered, or
   prediction-disagreeing regions, including edits to the rules that interpret
   unchanged evidence.
2. Propose a scoped relation, alternative, gap, probe family, or reusable
   computation with exact source/rule dependencies and an explicit domain.
3. Predict consequences on withheld source-derived probes and future revision
   controls. Generate candidate probe semantics from the world; do not hand the
   learned arm the important feature axes, destination, or answer label. If two
   cases that share a retained state diverge under a verified edit, preserve a
   distinguishing residual, revise the representation, or mark that result
   unknown. Check this at occurrence-to-role granularity: matching source IDs
   or current aggregate statistics do not prove that a corrected occurrence
   still fills the same computational role. Preserve incompatible hypotheses
   when evidence cannot choose one.
4. Challenge the proposal against contrary origins, similar decoys,
   same-origin duplicates, scope swaps, and protected historical/unrelated
   reads.
5. Publish, defer, or refuse with a reason, uncertainty bound, cost, and
   invalidation rule. No worker can convert a failed search into exhaustive
   absence.
6. On a source change, follow dependency links, selectively recompute affected
   state, replay protected behaviors, and retain the old pin for history.

Admission replays every affected protected trajectory, not just the source
path that motivated the edit. A new computation can intercept or damage an
unrelated route even when its own witnesses remain valid. Preserve skipped
regions and truncated scans in coverage state so the planner knows when the
world is incomplete.

Workers may use self-supervised prediction or disagreement to generate
candidates. Such scores prioritize review; they do not establish evidence or
admit an answer. Candidate selection, verification, rejected proposals,
replay, and repair are all charged to maintenance.

### 4.4 Task-time planner and reasoner

The planner sees the task and a read-only world pin. It constructs and revises
typed needs before committing to an answer. It may discover new relevant
regions through latent addressing, follow relations across multiple hops, ask
for exact source evidence, compare competing hypotheses, or simulate a
declared counterfactual in a separate branch.

Each action is linked to a need. A returned latent path is a lead until its
source support and scope are verified. If the world cannot determine a
downstream fact, the planner must identify the missing distinction and either
retrieve evidence or report an unknown. Finalization checks each critical
need, citations, current/historical pin, conflicts, and unresolved questions.

The central learned interface is a versioned need-resolution protocol over
one pinned WorldView, not a passage-return API. An ordinary task and typed
need start a pre-read address stage; the planner inspects its receipt and
selects a candidate; a retained world operation is then applied; and an
evidence bridge selectively reopens exact source spans. Keep these stages
separate so a successful address cannot be mistaken for reasoning and a
computed answer cannot be mistaken for source support.

The address stage receives the typed need, task context, WorldPin, and budget.
It returns bounded opaque handles for candidate regions, relations, or
maintained operations, with their applicable scope, source/rule pins,
coverage, uncertainty, dependencies, and cost. It receives no source seed,
evaluator route, endpoint, answer label, or numeric readout direction. The
planner may select a returned candidate, refuse it, or refine the need. An
empty candidate list is an unresolved address result, not evidence of
absence. Stable operation identities remain internal; returned handles are
randomized, need- and pin-bound capabilities that expire with the view. The
planner sees the generic projection grammar and task-relevant scope classes,
but not branch labels, outcome values, witness identities, certificate widths,
or outcome-conditioned projection availability before it chooses an obligation
and handle. Candidate counts, ordering, empty/error responses, and timing are
also possible side channels: the public paired-world preflight must match
these channels or measure their predictive leakage. Random aliases alone do
not close them.

The apply stage consumes a selected handle from that address receipt and the
same WorldPin. It runs the query-blindly maintained relation or computation
over retained state and returns the resulting finding hypotheses, competing
outcomes, uncertainty, operation/version, input witnesses, coverage state,
exact source locator references, and measured cost. Keep four records distinct:
the execution trace of what actually ran; an AND/OR support circuit for jointly
required and alternative verified derivations; the invalidation footprint for
source, operator, and coverage changes that require rechecking; and the cost
receipt for execution and any replacement work. A flat dependency union cannot
substitute for the support circuit, and neither proves that an operation was
actually executed. The planner chooses any task-dependent or decisive evidence
spans through ordinary source reads. For a selected operation whose pre-task
manifest declares a mandatory witness group for the requested projection, the
host may reopen that group automatically and co-return its verification
receipts with the apply result. This is one outward response but two separately
attributed internal events: model-selected operation execution and mechanical
source verification. The latter uses the same pinned verifier and byte
accounting as an ordinary read, and only its ordinary verified-read IDs may be
cited; a macro result or candidate locator is never itself a verified citation.
If witness choice is semantic, it remains a separate planner action. The
verifier establishes bytes, pins, and declared coverage conditions, not that
the computation entails a natural-language finding. A stale pin, missing
witness, incomplete coverage, or failed read keeps the finding provisional or
unknown. Hypothetical edits run on disposable branches; they do not mutate the
published world.

This protocol is the target contract, not current implementation. The
registered whole-world planner schemas expose search/read only. The
conditional `TaskEpisode` `world_read` operation starts from a verified source
read and mention ordinal, and `RecurrentTaskBridge` uses trusted construction-
time readout direction and thresholds; it is a within-seed primitive, not
global need resolution. The native p2 pilot performs a one-shot task-to-memory
read and emits source selections only as an audit record after generating an
answer; it missed one critical source and applied no derived step. Neither
path supplies the staged address/select/apply/verify loop above. Fixed
directions or other caller configuration remain test fixtures until task-
derived selection is demonstrated.

The bounded reasoning loop is: (1) draft and prioritize typed needs; (2) choose
the next need-resolution stage by expected value of resolving material
uncertainty under the remaining budget; (3) inspect its address/apply receipt
and check source scope, origin independence, contradictions, revision pins,
and coverage; (4) refine needs or branch on alternatives and continue; and
(5) selectively verify cited spans and finalize supported findings while
leaving uncovered or underdetermined needs unknown. A learned priority score
may order work, but cannot certify truth or permit false closure. Stop when all
critical needs meet their evidence condition or when the budget is exhausted;
report the remaining needs and the most useful next evidence request. Keep the
initial implementation interpretable enough to compare this policy with fixed
priority and exact incremental controls.

The same planner and answer policy run with the world attached and omitted.
Task text, tool rights, model/tokenizer, output framing, and budgets stay
matched. Text/RAG and exact controls receive the same eligible evidence and
source revisions.

#### Attribute planning before latent-state benefit

The smallest model-based system candidate is a learned task-time policy
`pi(needs, actions | task, WorldView, receipts, budget)` over a query-blind,
exact incremental world. It must infer typed needs from an ordinary task,
choose bounded semantic actions, revise its plan from receipts, and return
grounded findings or explicit unknowns. The exact world and source-facing
observations are shared across arms; the compiler must not receive evaluator
scopes, operation IDs, or answer labels. Passing this stage qualifies planning
over a maintained world, not a latent-state advantage.

Freeze that policy before comparing learned state transitions. If it fails,
localize the failure to need decomposition, action/address selection, source
observation, state sufficiency, or output/verification. Introduce predictive
state `U(z,e)`/`P(z,q)` or another learned state mechanism only when evidence
shows that the exact incremental representation loses a future-relevant
distinction or exceeds the declared resource budget. Jointly training the task
policy and state is a separate factorial comparison; do not attribute its
result to either component alone.

### 4.5 Evidence bridge and independent evaluator

The evidence bridge maps every observation and computation back to immutable
source locations, reopens exact evidence when needed, and emits a receipt for
each applied operation. Receipts establish what the system read and applied;
they do not establish that the task need was material or that the text entails
the finding.

An evaluator isolated from workers and planners holds acceptable need
decompositions, source verdicts, support/defeat spans, origin independence,
revision rules, and unresolved conditions. Two annotators label the task
worlds before runs; disagreements are adjudicated. The evaluator grades
proposed findings before any verifier can repair or suppress them.

## 5. Reasoning mechanisms to compare

Keep one service and state contract while comparing distinct transitions:

- **Reused-block recurrence:** feed the evolving latent state through a frozen
  pretrained block repeatedly, with a bounded active state and explicit
  source-conditioned inputs.
- **Continuous or joint-state revision:** update a structured shared latent
  state whose components can represent alternatives and dependencies across
  regions, with explicit synchronization to new source and rule generations.
- **Action-conditioned predictive state:** learn a transition `U(z, e)` over
  retained state `z` and a source or rule event `e`, plus a probe `P(z, q)` that
  predicts outcomes of a semantic task action or candidate edit `q`. Its
  hypothesis is that contrastive future outcomes teach the world to retain
  distinctions that today's answers alone would discard. This is a proposal
  from the [revision-conditioned predictive-state note](REVISION_CONDITIONED_PREDICTIVE_STATE.md),
  not a learned or held result.
- **Positive compositional hypothesis field:** retain competing coherent
  interpretations as a versioned field of nonnegative compatibility factors.
  A late task or hypothetical edit conditions this field; a source correction
  revises only its dependent factors. Region scopes and factor structure must
  be learned from source-grounded co-observations rather than supplied by the
  task or evaluator. This is a design candidate informed by narrow pilots, not
  an established latent-world mechanism; see section 11.
- **Exact incremental relation control:** maintain origin-aware joins over the
  same predicted observations and revisions. This is a strong conventional
  control, not a latent implementation.
- **Worker-off iterative text/RAG:** same task model and evidence rights, but
  without maintained latent computations.

The first three are research candidates, not predetermined winners. Compare
them on the same frozen source and rule streams, task family, evidence
observations, revision horizon, and total model-work allowance. The exact join
should get the same caching, factoring, updates, and opportunities to abstain.
If it matches the late result, do not describe that result as a latent-specific
advantage. After planner qualification, hold the task-time policy fixed across
state-mechanism arms. If a candidate requires policy-specific training, cross
policy and state in a separate factorial design and report their interaction.

### Candidate training objective (proposed; not run)

Train on chronological source and rule-version sequences from multiple
development corpora. An encoder `E` creates occurrence-scoped observations;
the world transition `U(z, e)` updates retained state on a versioned event; a
probe head `P(z, q)` forecasts an answer or evidence need under a semantic task
action or hypothetical edit. Compare the updated predictions with an
independently encoded final version and evaluator-witnessed consequences. The
independent encoding is a training/checking teacher, not runtime work credited
to the latent arm.

Training cases must include pairs that agree on current facts or aggregate
answers but diverge after a held source or rule edit. Supervise prediction of
the changed outcomes, preservation of genuinely unaffected outcomes,
withdrawal/restoration and historical behavior, calibrated uncertainty when
the required distinction was never observed, and exact locator/provenance
recovery. Text reconstruction can be measured as an auxiliary signal but is
not a pass criterion. Learn probe families from source semantics; do not hand
the model rule axes, endpoints, or target labels on the held test. Prefer
cross-corpus training so any claimed generality is not a per-corpus fitted
lookup. Charge all adaptation and independent evaluator work.

If a worker extracts an explicit symbolic rule and a conventional executor
computes every consequence, measure and name that rule-compiler system as its
own arm. It may be useful, but it is not evidence that the latent transition
performed the reasoning.

The present code offers pieces of this design: **NativeLatentModel** reuses a
causal backbone and retains source-derived state; **NativeOperatorInventoryModel**
adds addressed operations and witnesses; **RecurrentWorld** and related
feedback modules explore other dynamics; **TaskWorld**, **CorpusRevision**,
**NativeWorkspace**, **TaskInvestigator**, **RecurrentTaskBridge**, and
**run_episode** provide source pins, journaled updates, policy hooks, and
task/tool receipts. They do not yet share one atomic WorldPin or one
autonomous policy. Current task policies are caller-supplied or scripted in
the software controls, and natural-language task-to-world addressing remains
unqualified.

## 6. Evaluation and success criteria

### Outcomes

Report, at minimum:

- precision/recall and overreach for material evidence needs;
- critical-need recall and complete critical-task success;
- entity, role, scope, time, version, authority, and origin errors;
- valid support and opposition chains, citation correctness, and unsupported
  claims;
- conflict and unknown calibration, false-closure rate, and coverage gaps;
- change under same-pin computation removal/restoration, source
  withdrawal/restoration, historical reads, and unrelated edits;
- occurrence-to-role binding recovery, version-correct invalidation, and
  unknown calibration when a binding is unavailable;
- composition errors when individually tested source or rule edits are
  combined, including dependencies whose current marginal response is zero;
- complete lifecycle cost and task latency.

Passage recall and vector similarity are diagnostics only.

### Controls and fairness

For every task arm, match source bytes and versions, eligible read rights,
model identity for model-mediated decisions, input/output tokens, tool-call
and source-byte ceilings, and output policy. Require the text/RAG arm to solve
the direct-support calibration cases; a weak one-shot baseline is not a
competent control. Give the incremental join the same source mentions, scopes,
origin labels, uncertainty, revision stream, caching opportunity, and update
horizon. Include same-model no-world and fixed-operation arms. The registered
stream, pin, receipt, intervention, and scoring details remain in the
[whole-world evaluation protocol](WHOLE_WORLD_EVALUATION.md).

Keep tasks and gold out of maintenance. Freeze source streams and task
generation before running. Use at least the currently registered 24
independent world/revision streams, each with opening, discovery,
correction/withdrawal, and restoration pins (96 primary task-pin episodes).
Treat the stream—not each pin—as the independent statistical unit. The
registered 8-task calibration is separate from the four-case reader gate.

### Two claims, two thresholds

The repository currently has two success formulations that need reconciliation
before the held study is frozen:

1. The [owner success criterion](ARCHITECTURE.md#success-criterion-owner-2026-10-17)
   allows parity with plain text if the latent
   system preserves the same answers, provenance, completeness, and
   not-in-memory behavior while avoiding repeated corpus encoding/decoding.
   Beating text is a bonus.
2. The [current whole-world protocol](WHOLE_WORLD_EVALUATION.md) asks for at
   least a 10 percentage-point
   paired improvement over both worker-off RAG and the equal-information join,
   with a 95% interval clustered by world stream above zero.

**Recommended resolution:** make the primary mission claim *matched-quality
utility*: predeclare a noninferiority margin against competent text/RAG on
complete task outcomes and coverage, require no loss in provenance or
unknown behavior, and show a material full-lifecycle cost advantage at a
specified query/revision workload. Treat the 10-point rule as a separate,
stronger *latent-specific quality superiority* claim. A quality tie with a
verified cost win may satisfy the owner's parity criterion; it does not
establish superior reasoning. A tie with the exact join is not a latent
quality advantage. This resolution is a recommendation, not an adopted
protocol change: until the owner approves a revision and the evaluation protocol is
updated, the currently registered requirement of at least 10 percentage points
over both RAG and the exact join remains the active gate. If the parity route is
approved, freeze its numerical noninferiority margin, completeness and coverage
requirements, unknown-behavior limits, workload, and cost threshold before any
held outcome is unsealed. In either route, report whether a result demonstrates
system utility, a latent-specific quality advantage, both, or neither.

For either claim, false closure, wrong-version citations, failed causal
interventions, or an incompetent control stops the relevant mechanism claim.
A retrieval-only or compression-only gain does not pass.

## 7. Research sequence and decision gates

### Gate 0 — Freeze the contracts

Keep the system design, logical records, evaluator boundaries, controls, and
success claim fixed before new model work. Reconcile the parity-versus-10-point
criteria. Preserve the separate Rank 1 pause and the sealed independent grader.

### Gate 1 — Qualify the ordinary reader

Obtain explicit one-time owner authorization and the frozen input-only packet
through its custodian. Resolve the earlier controller profile against the
owner's current model policy before launching. On the actual execution host,
verify the compliant model and tokenizer pins, digest, and at least 12 GiB
of free RAM before loading. If the host fails that floor, record `NOT_RUN`
and preserve the packet. Run once with the authorized CPU generation contract
and an external hard watchdog covering loading and blocked model calls. See
the [controller contract](CONTEXT_TOOL.md#running-the-four-case-ordinary-calibration). The
packet tests two direct and two composed tasks, including source revision and
lookup keys absent from task wording. Grade after first answers are sealed;
do not retry or tune against the grader. Require 4/4 complete, grounded
answers, including the right unresolved premise. Failure stops this held
operation trial; a pass qualifies only this small reader panel. The published
4.6 GiB/no-checkpoint observation was from an earlier environment, while later
host readings differ; remeasure the host that will actually run the gate.

### Gate 2 — Qualify the task planner and wire budget

Separately qualify the registered 8-task typed-need planner with all plans,
actions, and final findings inside its real per-call and episode limits. The
registered envelope is at most seven calls, 512 generated tokens per call,
1,792 aggregate output tokens, and 8,192 aggregate input/context tokens. The
archived v7 five-need preflight fit 0/22 paths under those limits. A later
compact-wire-v2 scripted control fit one six-source route, but did not cover
the calibration matrix or use model-generated plans. The 8-task model planner
gate remains unqualified. Require every legal calibration path to fit before
inference; if one does not, revise the wire or the budget identically across
all comparison arms.
For a fresh software preflight, pass `--output` with a new summary path to the
[planner preflight runner](../experiments/memory/whole_world_planner_preflight.py).
Require parseable termination, no missing critical needs, correct citations,
and justified unknowns. Do not count scripted calls as model competence.

### Gate 2a — Qualify the atomic root WorldPin

Before full world-operation integration, qualify one bounded root opener and
publisher over public fixtures. The root manifest must bind the exact source
head and recoverable lineage, corpus frame configuration and journal
revision/digest, native generation and publication pin, encoder/model and
operator generations, dependencies, coverage, uncertainty, and parent pin.
Validate the bounded manifest and fixed lengths before reading child payloads;
check expected digests, replay the complete source/journal chain, and return
one `WorldView` plus `WorldOpenReceipt` or no usable view. The receipt records
reserved/spent resource work and measured or explicitly unavailable telemetry.

Publication must have one durable root visibility point. A stale writer or
crash before root commit leaves the parent visible; a committed revision
reopens its exact children at historical pins after later updates. Exercise
missing or mismatched children, bad digests, budget refusal, stale writers,
interrupted publication, and historical opens. A child-level `NativeTaskWorldPin`
already binds one `TaskWorld` to one sealed `NativeSourceMemory` over matching
source bytes; it is useful for task-level checks, but it does not replace the
root manifest or pass this gate. The root `WorldOpenReceipt` composition and
cross-child publication transaction remain unimplemented; see [section
3.5](#35-one-shared-worldpin-and-worldview) and [the root publication
protocol](#36-crash-consistent-root-publication-proposed-first-cut).

For every SQLite root or child database named by the published pin, record
the exact loaded SQLite build and the VFS stack captured from that live
connection. The owner must choose an explicit allowlisted VFS and fail closed
if runtime inspection differs; a sidecar probe or an unchanged-default
assumption is not enough. Use the core-handled live `VFS_POINTER` check; if
shims are admitted, require a successful full-stack diagnostic as well. The
[Windows durability review](WINDOWS_ROOT_DURABILITY_REVIEW.md#gate-2a-runtime-vfs-identity-requirement)
defines the candidate check and its limits.

Gate 2a must also exercise the owner, service, and restart boundaries in
section 3.6 with public data: URI/VFS override and `ATTACH` attempts, actual
per-handle settings and file identity, unauthorized direct store access,
wrong or over-privileged IPC endpoints, and a restart after root `COMMIT` but
before the barrier. Admission must remain closed until fresh recovery and a
new barrier succeed. Portable SQLite API probes are diagnostic only; they do
not qualify this Windows boundary or physical crash durability.

### Frozen-root development prototype (not gate evidence)

The complete Gate 2a owner, publisher, and Windows service may take longer to
qualify than the task-facing planner interface. A small in-process development
harness now composes a journaled corpus revision, exact `NativeWorkspacePin`,
current source-version map, task span catalogue, runtime identity, and explicit
read limits from a fresh public fixture. It opens the named child histories,
checks their source identity and task binding, and returns a view only when the
whole set agrees. `NativeWorkspace(pinned_only=True)` skips latest-head lookup
and permits only read-only database connections; the corpus opener checks its
database page budget on the connected SQLite snapshot. Source limits reserve a
bounded disk load, one native binding verification per source, and one task-text
verification per span. In the current native path, `TaskWorld` also hashes each
complete immutable source for every task span, and `NativeTaskWorldPin.bind`
hashes each complete source again. The receipt separates stored bytes loaded
from aggregate bytes verified in memory, but does not yet separate physical
reads, full-source hash inputs, span-hash inputs, UTF-8 decoding, or index
construction. See the [verification-once cost review](FROZEN_ROOT_VERIFY_ONCE_COST_REVIEW.md)
and [trusted capability boundary analysis](CROSSOVER_INFORMATION_FLOW_AND_UTF8_CAPABILITY.md).
Refusal tests cover absent and mismatched pins, digest and budget refusal,
changed source size, no head lookup, and unchanged child files. Freeze the
fixture before task exposure and exclude concurrent child writes.

This manifest does not yet record a recoverable source lineage, separate root
generation, or explicit operator, dependency, coverage, and uncertainty
catalogues. It is not an atomic root publication, durable service, or shared
world pin. The corpus child API compares the manifest's expected selected
journal digest with the final event metadata before fetching payloads, then
replays the prefix, checks the chain, and compares the replayed tip digest again
before returning a snapshot. Its limits are deterministic byte/row
reservations, not a measured bound on process memory, CPU time, SQLite page
I/O, or elapsed time.
Treat all outcomes as exploratory interface development, not Gate 2a, 2b, or 3
evidence and not a latent-benefit claim.

This prototype can help iterate on the broad task-to-world route—task text to
inferred need, model-selected opaque handle, maintained-operation application,
and exact source-span verification—using fresh public development tasks. Keep
the route, seed, direction, and operation ID out of the model's inputs. Treat
all outcomes as exploratory interface development: they do not pass Gate 2a,
2b, or 3; qualify bounded opening, atomic publication, service isolation,
historical durability, concurrent consistency, causal removal/restoration, or
latent benefit; or authorize any held-input access. Do not tune a held task
from these outcomes. The qualified Gate 2a still requires the root publisher,
owner/service boundary, restart recovery, and durable visibility point before
any durable shared-world claim. Gate 2b and Gate 3 retain their existing order
and evidence requirements.

The prototype is still restricted to small public fixtures. The corpus reader
now checks SQLite `typeof`/`length` metadata for the fixed-size frame and stream
before selecting either BLOB, within the same read transaction. It compares the
expected journal digest with the selected metadata before payload selection and
again with the replayed tip before returning a snapshot. This closes those two
preflight checks only; page/file reservations are not measured process-memory
or I/O bounds. The manifest has no root publication record and the prototype
excludes concurrent writers. These limitations are design constraints, not
reasons to silently widen its evidence label.

### Gate 2b — Static world-operation integration preflight

#### Current code seam and smallest development proof

The code audit at `57419e21` found that the registered task wire exposes only
search and read. `compact_task_planner_wire_v2` rejects recurrent/probe actions;
`NativeOperatorInventoryModel` derives an address and applies the matching
operator inside `_InventorySelector._read`, so the planner cannot select an
opaque operation handle as a distinct action. `NativeTaskWorldPin.bind` seals
source and derived span catalogues, but `TaskEpisode._Tools._read` cannot reopen
an operation receipt's witness spans as ordinary cited reads. `TaskWorld` also
builds its BM25 index eagerly. These are separate missing seams: expose a
task-selected address/apply boundary, bridge its exact witnesses to verified
read IDs, and avoid building the text index on the native arm. The text/RAG
control should build and pay for its own index from the same pinned source
generation.

The smallest public development proof is one freshly authored task with two
query-blind installed operations, one applicable and one plausible alternative.
The planner declares a typed need, receives per-episode opaque handles with
non-sensitive scope summaries. Randomize handle aliases and candidate order
independently per episode; aliases must reveal no operator identity, latent
coordinate, popularity, or installation order and expire with the pin. The
planner chooses one, applies it through the host, then reopens and cites its
exact witness spans through the ordinary verifier. Keep seeds, directions,
operator IDs/hashes, and selector coordinates in the host ledger. Compare
active, operation-removed, and restored views at the same source pin against
an equally informed exact-join control. Do not construct a BM25 index on the
native arm. This establishes only that the staged route can
be executed and its provenance checked. It does not qualify autonomous
operation discovery, broad task competence, Gate 2a/2b/3, or latent benefit.
Reject the route if handle choice requires exposing internal coordinates, if
operation witnesses cannot become exact verified reads, or if removal and
restoration fail to change the predicted result.

#### Adaptive-depth and projection-certificate extension

After this one-operation wiring check, add a public two-step case whose second
address is genuinely contingent on the first result. Include value-only and
provenance-required projections, a same-value/different-provenance branch, a
stale or missing guard, and a jointly constrained outcome invariant across
unresolved branches. Require a certificate for the requested projection over
the complete feasible scope; a value certificate must not discharge a
provenance obligation. Compare explicit apply-then-verify with co-returned
mandatory verification only when the full witness group fits every action,
page, read, and byte limit. Record the external rounds and every internal
branch, verifier call, source byte, and certificate-search cost. Missing or
over-budget proof means unknown/refusal.

Keep the existing five-round envelope. A three-step serial route that cannot
fit must refuse unless a prepublished conditional macro genuinely shortens
external deliberation; charge its full internal execution, maintenance, and
fallback. Give an equally informed exact conditional compiler and iterative
text control the same source access and resource rights. This is a development
preflight, not a new registered gate or authority to change held protocols.

Add a paired need-discovery control: one verified source receipt reveals a
truly task-material subneed, while a superficially related source must not add
one. The positive case requires an additive NeedDiscoveryReceipt that binds
the child to the parent task need and exact exposing receipt; preserve the
parent's fields and projections byte-for-byte, and resolve or leave the child
unknown independently. Repeat both cases with operation outcomes swapped and
blind-grade that discovery follows the task-material relation, not the
convenient result.

Add a need-supersession control: one immutable task span explicitly corrects
the earlier interpretation, while a superficially related span does not. The
first may supersede only the corrected fields; the second must retain both
readings or report unknown. Repeat the pair across differing operation
outcomes and check that the need/projection revision follows the task span,
not the convenient result. Keep the earlier need and its exact span links in
both ledgers. Blind-grade the prior-to-new field mappings and require all
unmapped material fields and child projections to remain identical when the
operation outcome is swapped.

#### Adversarial extension to the registered mission gates

Passing this route check is interface feasibility only. Gate 3 below must
first qualify the actual model-facing planner on its registered task matrix;
this one-task fixture cannot replace that calibration. Keep any latent-world
claim on Gate 4's held revision-to-task comparison, with its registered stream
count, endpoints, and controls. A development result alone does not pass the
held gate. A Gate 4 pass supports only its registered text/revision
distribution; broad task coverage, corpus-scale maintenance, and edge
deployment remain separate claims for later qualification.

The most important wrapper attack is a twin-world crossover: preserve task
wording and structural template, independently randomize source IDs, and vary
the source-derived operation mapping so the correct operation and outcome
flip between twins. Maintenance may inspect the source evidence, but it must
not receive gold mappings, task-family labels, or operation identities; the
late task remains hidden until publication. This catches lookup by familiar
IDs or task family and tests whether the system follows evidence when its
mapping changes. The existing Gate 3 fixed-operation arm should use a
predeclared rule inventory with the same task-time planner, evidence, caching,
and cost rights, isolating query-blind discovery from task parsing over a
supplied rule bank. The [whole-world evaluation](WHOLE_WORLD_EVALUATION.md)
already specifies ID/order randomization, a hidden run-specific task-to-label
mapping, and the [task-blind acquisition contrast](GATE3_TASK_CONTRAST_REDTEAM.md#one-decisive-negative-control).
Treat the twin-world crossover
as a strengthening of that design: the existing placebo tests false closure,
while the crossover tests whether a correct answer flips with the source
mapping in two intact, answerable worlds.

Factor the task template, surface rendering, and mapping direction across
independently authored source families so no one-to-one association predicts
the answer. Randomize chronology, record order, metadata, candidate order, and
per-episode handle aliases independently. Before task disclosure, classify
every model-visible field as semantic evidence `E`, nuisance `N`, or host-only.
A source-derived summary that conveys a relation or outcome belongs to `E`;
preserve its provenance, charge its production, and give equivalent evidence
to controls. Only declared mapping-invariant fields belong to `N`. Enforce
these labels at each producer boundary: freeze a schema per producer/version,
assign every serialized field exactly one class, reject unknown or mixed-class
fields, bind evidence to its source and transform provenance/cost, and record
auditable dependencies for nuisance fields. Split a mixed value into separate
audited `E` and `N` fields where possible; if it cannot be split, classify the
whole value as `E` and mark nuisance-channel completeness inconclusive.
Archive the exact model-visible
inputs and action channels, including allowed-action masks, candidate counts,
errors, truncations, retries, aliases, and cache-visible effects, before
unblinding. See the
[information-flow audit](CROSSOVER_INFORMATION_FLOW_AND_UTF8_CAPABILITY.md)
for the paired counterfactual contract. Under a fixed legal probe tape, flip
the mapping with a shared nuisance seed and require the serialized `N` channel
to remain identical; for stochastic producers, compare distributions. Freeze
the generic operation set
before assigning mappings and use the same planner, evidence/cache rights,
and budgets in the fixed-rule arm, with no gold mapping or answer-filtered
candidates.

Fit a preregistered nuisance-only predictor on development families using the
task and only fields declared `N`; exclude all semantic evidence, including
informative summaries and source-witness content. Measure mapping prediction
on independently held-out source families against the balanced chance
baseline. For stochastic nuisance channels, compare paired same-seed
counterfactual transcripts and report distributional checks as specified in
the audit.
In the full-evidence arm, require the selected operation, supported finding,
and exact citations to follow source-mapping flips while remaining invariant
under nuisance swaps. A cue-only success or a failure to flip with verified
evidence blocks the crossover claim. This bounds measured leakage on the
tested families; it cannot prove that every shortcut is absent. Passing still
does not establish reusable latent organization or broad task competence.

Treat the twin-world crossover as a proposed robustness extension, not a
silent change to the registered held panel. If accepted, freeze its sampling,
randomization, controls, and scoring in a preregistered addendum before any
held outcomes are accessed. Otherwise run it only on a separate development
set and leave the registered Gate 4 protocol unchanged. Gate 3/4 controls,
same-pin removal/restoration, revision withdrawal, history checks, and
full-lifecycle accounting remain binding either way. Count each twin pair as
one paired robustness case within its world stream, never as additional
independent Gate 4 samples or an expanded denominator.

After Gate 2a, run the cheapest deterministic preflight through the actual
registered planner schema and tokenizer, opening one root-pinned `WorldView`.
Exercise the staged `resolve_need` path: typed need to pre-read address receipt,
planner selection of a returned opaque handle, application of the maintained
operation, then selective exact-span verification. Every stage receipt binds
the same root pin. The address receipt records its typed need, searched scope,
candidates, coverage, uncertainty, alternatives, dependencies, and resource
cost. The apply receipt records the operation/version, source scope and
versions, input witnesses, execution trace, support circuit, invalidation
footprint, coverage, uncertainty, and measured cost. Its support circuit must
distinguish jointly required evidence from alternative derivations, while
grouping repeated occurrences by source origin for withdrawal checks. The
verification receipt binds each reopened span, source version, scope, and
result to the apply receipt. The planner cannot receive evaluator routes,
endpoints, operation IDs, evaluator-authored proof circuits, or numeric
directions as task-time inputs.

Check a composed finding with two alternative paths and a shared-origin
control; remove and restore a used operation, withdraw one source while another
path survives, then jointly withdraw all known support. If coverage is
incomplete after the last known support disappears, require unknown rather
than defeated. Also include a cyclic relation with two independent external
anchors and a repeated-origin control: withdraw one anchor, then both, restore
one, and verify the grounded least fixed point at each pin. A remaining cycle
cannot preserve support after both anchors disappear; if coverage is
incomplete, return unknown. Check a historical pin, an unrelated region,
independent origins, a composed relation, and failed or truncated scans. See
the [support-redundancy diagnostic](ROUTE_REDUNDANCY_AND_CAUSAL_ATTRIBUTION.md)
and [grouped-withdrawal diagnostic](RECURSIVE_GROUNDED_SUPPORT.md) for the
bounded graph controls and their limitations. This is schema, reachability,
receipt, and budget evidence; it cannot establish learned planning or semantic
support. A check using only `NativeTaskWorldPin` may establish child-level
binding but cannot pass the root WorldPin integration gate. The compact-wire-v2
six-source script is not this preflight and is not a planner result.

### Gate 3 — Small end-to-end addressing pilot

On fresh public development worlds, let maintenance see only source changes
and the existing world. Hide tasks, endpoint labels, seeds, operation IDs,
and query history until after publication. The late task must make the model
infer a need, select a useful relation/operation, bind a new input, and return
a cited finding or correct unknown. Include a direct case, a composed
nonlexical bridge, a scope/conflict case, and a missing-premise case, plus an
unrelated side finding. Compare maintained, worker-off RAG, exact join,
fixed-operation, and no-world arms.

Exercise the two-layer source capability inside this late-task pilot, not only
in the Gate 2a preflight. Replay at least one task across active,
contribution-removed, and restored root pins that share the same immutable
source artifact but differ in latent publication. Each open must verify its
own source-lineage receipt and mint a fresh `WorldMembership` for that complete
`WorldPin`/`WorldOpenReceipt`; it may reuse `VerifiedBytesCapability` only for
the exact same artifact ID/version, digest, and verification policy. The byte
capability alone must expose no bytes, citation, or operation. Include a
corrected source artifact to ensure a stale byte capability is refused and
reverification is charged. Report answer quality, citation support,
uncertainty, and full lifecycle cost for every arm, separating one-time byte
verification from per-root lineage/membership work and planner, maintenance,
read, and finalization costs. Require the worker-off RAG and exact-join
controls to receive matched source information and resource budgets. This
public development result does not change Gate 4's protocol or denominator.

Before interpreting a model miss, distinguish a short supported route known to
the evaluator (a certificate) from whether any sound observation-contingent
policy can discover the answer using the planner's legal observations and full
resource budget. For public development tasks, use the
[planner-policy feasibility diagnostic](PLANNER_POLICY_FEASIBILITY.md) to
audit finite observation/receipt trees and report certificate feasibility,
policy feasibility, and learned-policy performance separately. Keep evaluator
routes out of planner and maintenance inputs. If no supported-finding policy
fits the declared interface and budget, classify that as an interface/budget
limitation and revise resources equally across arms before attributing a model
failure. This is an attribution diagnostic, not a registered-gate change or
authorization to access held inputs.

For attribution, the first model-generated planner arm runs over the exact
incremental world; scripted routes remain wire preflights only. This isolates
task-need inference and semantic action selection from learned state dynamics.
Run alternate latent-state mechanisms with the same qualified planner policy.
A pass for the exact-world planner is a necessary planning capability result,
not evidence of latent-specific benefit. A latent-state claim requires an
additional causal or full-lifecycle advantage under the matched controls.

At the same source pin, remove only the proposed maintenance contribution and
repeat the finding; then restore it. Also withdraw and restore a necessary
source, read a historical pin, and check an unrelated region. Freeze predicted
findings before any evaluator checker responds. Any supplied route, task
leakage, false closure, unsupported citation, or no effect under removal
rejects the mechanism claim. This pilot can choose whether a mechanism
deserves a held study; it cannot establish corpus-scale success.

The preregistered single-removal/restoration criterion remains binding: a null
answer change on that intervention does not pass the causal gate. Record the
execution trace, whether a different verified support circuit preserved the
answer, and the replacement cost so a null answer is not mislabeled as proof of
unused computation. This accounting does not rescue a failed causal result.
Conditional multi-removal interventions belong only in a separately
preregistered future development panel, with contingencies fixed in advance
and matched controls; never select them after viewing held outcomes.

### Gate 4 — Held revision-to-task comparison

After reader and instrument qualification, run the registered held panel of
at least 24 independent revision streams and four pins each. Independent
world streams are randomized and gold remains evaluator-only. Use clustered
intervals by stream and report every task and failure in the denominator.
The restoration pin is the primary late-task endpoint; all pins are retained to
measure discovery and revision behavior. Precompute power from independent
development streams using the registered effect threshold. If the planned
sample cannot resolve that threshold, the result is inconclusive; do not
relabel pins as independent samples or lower the gate after observing outcomes.
No repair or query-specific tuning is allowed on held outcomes.

### Proposed later study — Predictive state under unseen rule edits

This is outside the currently registered comparison and has not been run or
authorized as an experiment. After the ordinary reader, task planner, and
instrument qualify, design a separate held study that distinguishes source
changes from changes to the rules interpreting unchanged sources. Train only on
development corpora with public chronological versions. Hold out both worlds
and semantic edit families; include at least one held change to a predicate or
role, not only a numeric threshold. Keep the future task and endpoint hidden
from query-blind maintenance.

Compare reused-block recurrence, joint-state revision, and
action-conditioned predictive state with an exact incremental rule/join
compiler and a competent cached reader. Give each the same initial source and
rule pins, revision stream, budgets, and fallback rights. Measure changed-task
accuracy and critical-need completeness, preservation of unaffected outcomes,
withdrawal/restoration, history, provenance, unknown calibration, and all
build/maintenance/query/verification costs. Intervene on the same pin by
removing and restoring only the proposed computation. Score any benefit that
requires no source reopen separately from accuracy recovered after a charged
source reopen. Use the planner policy qualified at Gate 3 across these state
arms; if policy and state are trained jointly, preregister a crossed policy by
state comparison so planner gains are not mislabeled as latent-state gains.

Do not hand the learned arm the target axes, operation ID, or held answer. Stop
the latent-specific claim if the worker cannot discover a useful probe family,
if a collapsed state misses verified future distinctions as often as an equal
budget control, or if the exact compiler matches quality at lower cost. Use a
tiny synthetic probe only to check equations and instrumentation; it cannot
stand in for the held task study. The [predictive-state note](REVISION_CONDITIONED_PREDICTIVE_STATE.md)
contains a finite exact example: 3,876 synthetic cohorts share the same old
total but have distinct cap-probe signatures, with a 12-bit self-contained
lower bound for that finite probe family. This establishes an information-loss
example, not learned performance, general world sufficiency, or an economic
advantage.

### Gate 5 — Multimodal, scale, and edge qualification

Only after a text-based whole-world loop passes, introduce tasks whose decisive
evidence requires image, audio, video, or structured data. Preserve native
source locators and cross-modal identity; pin each modality encoder and model
version and keep model identities matched across relevant controls. Increase
corpus size and revision volume while measuring incremental encoding,
state/index growth, repair, query latency, recovery, and exact fallback. Test
consumer hardware only against a declared device envelope for available RAM,
storage, latency, update cadence, and energy after the workload and cost
advantage are established; the 0.6B preference is a current experimental
constraint, not evidence of edge suitability.

## 8. Cost and resource model

For each arm, record and charge:

- original-source acquisition and storage;
- per-version encoding and changed-region re-encoding;
- latent observations, relation state, index, provenance, uncertainty, and
  historical-version bytes;
- every maintenance worker call, proposal, refusal, challenge, replay, repair,
  queue wait, and publication check;
- planner/reader model load, actual input and output tokens, tool calls,
  hidden-state transitions, and branch/simulation work;
- task/world annotation, adjudication, manual curation, training or adaptation,
  and evaluation work needed to create and maintain each arm;
- exact evidence opens, complete source verification, bytes delivered,
  evidence validation, fallback, and recovery;
- CPU/GPU/accelerator time, peak memory, storage IO, wall latency, and energy
  where measurable.

Include the evaluator's annotation and adjudication process in each arm's
setup accounting. Report human hours separately from machine costs so a claimed
per-query saving does not hide expensive manual curation.

Report cold setup, each revision, repeated query costs, and amortized totals at
several query volumes. If maintenance has fixed cost F and saves delta per
query, break-even is Q > F / delta; if delta is nonpositive, there is no query
volume at which that workload amortizes. Report quality-versus-cost frontiers,
not just one favored reuse count.

## 9. Open decisions before implementation

1. **Success threshold:** reconcile parity plus savings with the existing
   10-point superiority gate, as described above.
2. **Shared latent state format:** choose the narrowest interface supporting
   observations, relations, dynamics, uncertainty, and modality locations;
   do not pick a vector, graph, or tensor as the goal.
3. **Task addressing:** decide how a planner converts typed needs into latent
   addresses without exposing operation IDs or numeric directions to the
   task. This is a central learned capability, not a caller contract.
4. **Uncertainty:** define how partial observations propagate through
   compositions; never treat a zero-filled completion as a witness.
5. **Maintenance admission:** set independent predictive checks and
   invalidation rules for a learned relation or reusable computation.
6. **Training:** start with the pinned 0.6B backbone and freeze its identity
   for the reader gate. Any later adaptation must be charged and applied
   comparably to model-based controls. Do not increase model scale to rescue a
   failed protocol.
7. **Multimodal staging:** retain modality-native locators from the beginning,
   but introduce learned multimodal components only with a task where that
   modality is necessary.
8. **Predictive edit scope:** declare which source/rule edit families the
   learned probe surface is expected to cover and what counts as a material
   future-outcome difference. No finite pilot can certify arbitrary edits.

## 10. Current evidence boundary

The strongest current components include versioned source and memory
publication, exact byte/span provenance, bounded latent transitions, operator
challenge and revision, partial-evidence scalar bounds, and task receipts for
composed operations. Their results are predominantly software controls on
synthetic or supplied coordinates and policies. They do not show learned
task-to-world addressing, complete task-level evidence reasoning, general
absence, corpus-scale continual maintenance, multimodal task success, or an
economic advantage over competent conventional controls.

| Area | Current repository component | Established boundary | Missing for the proposed system |
|---|---|---|---|
| Source identity and revisions | `TaskWorld`, `CorpusRevision`, `NativeWorkspace`, journaled workspaces | Source pins, version checks, historical reads and byte/span receipts in software controls | One atomic pin joining source epoch, journal head, active latent publications, dependencies, and uncertainty/coverage state |
| Latent encoding and recurrence | `NativeLatentModel`, `NativeSourceMemory`, `NativeOperandModel` | A pretrained causal backbone can encode source rows and execute bounded latent steps in fixtures | Corpus-scale encoding once, robust semantic retention, and late task results without supplied directions |
| Maintained computation | `NativeOperatorInventoryModel`, binding maintenance and recurrent-world workers | Supplied or constrained relations can be proposed, challenged, revised, removed, and restored in synthetic controls | Query-blind discovery of useful relations with held-out predictions and cross-route regression checks |
| Task planning | `TaskInvestigator`, typed-need modes, `run_episode`, `NativeTaskEpisodeBackend` | Bounded actions, pins, and receipts; scripts can execute declared plans | A model that infers material needs and selects the right world operation from natural-language task language |
| Comparative evidence | Iterative text, exact joins, and held-task protocols | Controls and cost contracts are designed; some scripted path checks exist | Competent text/RAG reader, qualified planner, independently graded held comparisons, and full lifecycle results |
| Future source/rule edits | Proposed action-conditioned predictive state (`U`/`P`) | A finite exact cap-probe example shows why current aggregates can erase distinctions needed by later rules; no learned system was tested | Discover useful probe families from unstructured sources, preserve distinctions across unseen semantic edits, and beat matched exact/text controls on quality or full cost |
| Modalities and deployment | Text and selected image/source fixtures | Source identity and some same-pin interventions in narrow controls | A task whose decisive evidence requires non-text modality, native-location citations, and consumer-device cost measurements |

The finite cap-probe result is a mathematical and synthetic construction only:
all 3,876 four-person cohorts in the specified wage grid share the old total,
while the complete probe signatures distinguish them and imply a 12-bit
self-contained lower bound for that finite family. It shows a specific lossy
summary cannot answer every later cap edit. It does not show learned semantic
edit discovery, realistic corpus performance, or an LSR cost or accuracy gain;
see the [full derivation and boundary](REVISION_CONDITIONED_PREDICTIVE_STATE.md).

The latest 0.6B reader screen returned 0/18 complete grounded answers. This
does not establish a general model ceiling, but it blocks a valid latent-memory
comparison until an appropriate fresh text/iterative-RAG reader gate passes.

The ordinary-reader gate is prepared but has not run because its frozen
input-only packet remains with its custodian. The external watchdog is part of
the execution contract. The separate grader must stay out of the runner and
model. A successful gate would enable the next planner calibration; it would
not complete this design or establish a latent-world advantage. See the
[independent gate and scalar boundary](INDEPENDENT_ORDINARY_GATE_AND_SCALAR_BOUNDARY.md),
[runner contract](CONTEXT_TOOL.md#running-the-four-case-ordinary-calibration),
and [latest reader result](RESULTS.md#fresh-06b-reader-competence-screen-27-november-2026).

The planner's current five-need wire preflight is also still failing its
registered budget. Details are in the [failure ledger](FAILURES.md#five-need-planner-budget-failure)
and [schema/token preflight](RESULTS.md#five-need-whole-world-schema-and-token-preflight).
These are engineering and competence prerequisites; neither yet supplies the
missing learned task-to-world addressing evidence.

## 11. Hypothesis-field and positive-interface candidate

This addendum incorporates two narrow component studies without changing the
registered reader gate or claiming whole-world progress. The [hypothesis-field
pilot](HYPOTHESIS_FIELD_LEARNING.md) found that choosing among coherent
whole-group interpretations beat pair-trained partition MAP on one held-out
package split (145/190 versus 130/190 groups), but not on the first split after
joint consistency was enforced (52/77 for both). Joint conditional training
did not improve the first split. The external candidate hypotheses were
hand-designed, covered 189/190 groups in hindsight, and the exact compiler
remains a stronger semantic solution. The evidence supports testing globally
coherent alternatives; it does not show autonomous hypothesis invention.

The [positive-interface pilot](LEARNED_HYPOTHESIS_INTERFACES.md) found one
exact rank-four interface for a supplied ALARM-network panel, including its
tested observation withdrawals. A first-stable-pivot control also succeeded;
the supplied target has four configurations and explains the useful separator.
The learner received region and target scopes, and the exact network was
available to the evaluator. It acquired 572-582 joint cells for 504 nominal
retained factor scalars. Other panels had many invalid distributions and
frequent withdrawal failures. These were observation-mask changes inside a
fixed probabilistic model, not source corrections or learned scope discovery.
The result is a conditional structural clue, not an efficiency or revision
result.

The [edit-complete interface diagnostic](EDIT_COMPLETE_LATENT_INTERFACES.md)
adds an exact counterexample to unconditional relevance pruning. On six
supplied ALARM panels and 162 context/edit comparisons, a global target-TV
threshold of .05 missed 9 conditional changes and overflagged 30. All nine
misses came from one Shunt-to-ArtCO2 edit whose global marginal was unchanged
to numerical precision while 9 of 12 contexts changed by at least .05 (maximum
.1885). Support-only reweighting after a hard restriction also failed in 29 of
54 restoration contexts, with maximum TV .9595. I reproduced the committed
JSON exactly from the cited BIF blob; the evaluator and cavity calculation
share code, so this checks reproducibility, not solver independence. The edits
and six scopes are author-supplied hypothetical controls, not documentary
revisions or learned discovery. Dense cavities contain 7,344 cells for 233
edited-CPT cells. A follow-up restricted to normalized CPT edits found
response ranks 9/9, 21/73, 4/55, 3/3, 2/2, and 4/7 across the six panels. A
rank factorization used 3,405 scalars versus 5,052 response scalars (32.6%
fewer before basis/provenance overhead), while three panels grew. This is a
numerical compactness signal on supplied scopes; storage, latency, and lifecycle
advantage remain unmeasured.

Use the cavity response as an exact small-model oracle and adversarial test,
not as the proposed world representation. A persistent world should not use
unconditional impact alone to discard a distinction; query-blind maintenance
needs to preserve conditional responses over declared source/rule edit and
context families, or mark uncovered cases unknown. The research target is a
compact, provenance-bearing interface that discovers those families without
being given future target scopes. Compare it with exact incremental factor or
circuit inference, and invalidate cached responses when any contributing
factor changes. Do not infer that a full cavity table is economical or that a
learned separator field has been demonstrated.

For any linear separator candidate, measure the rank of the response matrix
restricted to its declared edit and readout families before calling the
interface compact. Preserve the unnormalized numerator, normalization mass,
and zero-mass unknown case. The [edit-complete note](EDIT_COMPLETE_LATENT_INTERFACES.md)
defines this rank test; it applies only to linear interfaces and supplied
families, not to learned source-scope discovery.

Revision closure is stronger than parity on the current readout. For a linear
response `L_b x`, retaining only the response at a base context `b0` supports
a later context `b1` only if every distinction erased by `L_b0` is also erased
by `L_b1` (`ker L_b0` is contained in `ker L_b1`). For a declared family,
measure the stacked response rank. Two simultaneous factor edits also create
a mixed interaction term, so passing each edit separately does not establish
compositional validity. The exact supplied-scope diagnostic in
[REVISION_CLOSED_SEPARATOR_INTERFACES.md](REVISION_CLOSED_SEPARATOR_INTERFACES.md)
is an adversarial oracle for this boundary, not evidence that a learned
separator discovers its scope or wins on held revisions.

Occurrence binding is also separate from source identity and latent
equivalence. The supplied Unicode correction diagnostic in
[REVISION_SAFE_ORIGIN_BINDING.md](REVISION_SAFE_ORIGIN_BINDING.md) shows why
old normalized text plus a source-ID multiset may not recover the affected
occurrences. It motivates an ablation, not a learned-model result. Evaluate
source-bag-only, exact occurrence-indexed, and learned versioned-binding
systems under matched source rights; charge exact archive/index recovery and
all learned binding, invalidation, and repair work.

The [RFC 5545 EID 4271 recurrence case](RFC_ERRATA_REPAIR_DEVELOPMENT.md) is a
promising public development candidate: the local recurrence occurrence stays
identifiable while its membership and mapping to an instant depend on a
corrected interpretation. The original text is contradictory, so its old-pin
finding must remain conflicted or unknown; it is not a clean binary old/new
label. Use it to exercise the representation and repair path, and promote it
to a held case only after an independent adjudicator freezes the consequence
and the full RFC family is kept within one split.

### Representation hypothesis

Treat a hypothesis field as a pinned collection of source-versioned factors
over competing interpretations, rather than a single pooled vector, a
forced maximum-scoring graph, or a fixed inventory of supplied operators. A
candidate factorization can be written as
`W_v(h) = product_j psi_j(h[S_j]; e_j)`, where `h` is a joint interpretation,
`S_j` is a region scope, `e_j` is a provenance-bearing evidence/version event,
and each compatibility factor `psi_j` is nonnegative. For a late query or
hypothetical operation `q`, a reasoner combines the factors to compare
consequences across supported interpretations, returning witnesses and
unresolved alternatives.

Nonnegative compatibility is a useful structural constraint because signed
approximations can yield invalid mass. It is not, by itself, calibrated
probability, semantic truth, or coverage. Normalize to a posterior only when
the hypothesis space and factor semantics justify that interpretation and
calibration is measured. If coverage is incomplete, retain an explicit
uncovered/unknown possibility; never normalize a known subset and treat its
silence as evidence of absence. A source correction creates a new factor
version and invalidates its dependent computations. Removing an observation
mask from a fixed model is a different operation and cannot substitute for
revision, rollback, restoration, or historical reads.

The field and operator bank address different layers. A factor/separator
structure describes how regions preserve and exchange constraints; operators
propose or apply transformations to that structure. Keep both composable
candidates. Prefer discovered positive separators over merely growing a flat
operator inventory as the *world-structure hypothesis*, but retain exact
incremental inference as the incumbent. A conventional compiler that finds
the same structure or answers at lower full-lifecycle cost wins that case.
Configuration spaces can still grow exponentially, and an approximate
interface earns no credit from nominal factor size alone.

### Minimum research sequence

The [scope-discovery comparison contract](HYPOTHESIS_FIELD_SCOPE_DISCOVERY.md#review-follow-up-oracle-comparison-contract)
is paired with the [revision-oracle audit and blinded adjudication proposal](REVISION_ORACLE_ADJUDICATION.md).
Use the [paired-oracle robustness and crossed-replay design](PAIRED_ORACLE_ROBUSTNESS.md)
to bound residual label ambiguity and separate acquisition from inference when
both procedures can replay the same raw evidence bundles.
The evaluation target is a documentary consequence at a pinned source world;
the protocol preserves adjudicator disagreement and unknown coverage and keeps
held labels out of query-blind maintenance. All three documents are design only;
they create no held packet or execution authority.

The revision audit is a formal-source diagnostic, not the held unstructured
study. It shows why the oracle must include identical old/new operands and a
separate denominator for newly introduced rule regions: a perfect score on the
intersection can hide a real semantic revision. Keep missing prior-version
labels uncovered rather than counting them as preserved behavior.

1. **Scope discovery:** use independently authored, versioned source histories.
   Freeze source-family splits and adjudication before model-specific
   exploration. Hide region, target, and operation identities from the learned proposer.
   Query-blind maintenance must infer candidate scopes from source-grounded
   co-observations and counterexamples, preserve conflicting alternatives, and
   record the evidence supporting each factor. The evaluator may know the
   answer; the learner cannot receive task seeds, destinations, or target labels.
2. **Late composition:** after maintenance is frozen, reveal held-out queries
   and edits that combine at least three discovered regions, including a rare
   incompatible outcome. Require a witness-bearing consequence or explicit
   uncertainty. Add source correction, withdrawal, restoration, and serialized
   restart at fixed world pins; test historical reads and unrelated predictions.
3. **Occurrence-binding and revision-closure ablation:** on independently
   adjudicated, whole-semantic-family and source-lineage holdouts, compare an
   origin-bag-only control, an exact occurrence-indexed baseline, and a learned
   versioned binder. Hide family labels while preserving equal access to
   naturally arriving source revisions. Include chronological maintenance,
   correction, and a late multi-step answer/plan task. Report role-binding and
   dependency-repair precision/recall, unknown behavior, and full storage,
   binding, recovery, invalidation, and update cost. Keep new contexts, novel
   compositions, and genuinely unseen families as separate strata. The
   Unicode and supplied-scope ALARM diagnostics define stress cases only; they
   do not substitute for the independent documentary family.
4. **Matched comparison:** give the positive field, a flat learned-operator
   bank, an exact incremental relation/factor/circuit compiler, and a competent
   text/context system the same source bytes, labels/oracle rights, revision
   schedule, cache and factoring opportunities, model work, memory, and
   abstention rights. Keep the ordinary-reader qualification and held gate
   separate; this addendum does not authorize either.
5. **Full accounting and stop rule:** report discovered-scope recall before
   queries, late-consequence accuracy and selective coverage, invalid mass,
   low-probability failures, provenance, revision locality, regression rate,
   rollback/restart fidelity, and setup/acquisition/update/query/storage costs.
   Do not promote if the gain depends on supplied scopes or hand-authored
   hypotheses, fails on source revision, disappears against the exact
   incremental control, or costs more over the measured workload. If discovery
   is promising but exact inference is cheaper, retain the learned proposer as
   a research component and credit the compiler for reasoning.

The main unresolved design question is now concrete: can source-only learning
discover a compact positive separator structure and retain the distinctions
needed for unseen compositions and source revisions, with a measurable
quality or lifecycle advantage over strong incremental inference? Until that
is answered, this remains a candidate architecture for the larger persistent
latent world, not its implementation.
