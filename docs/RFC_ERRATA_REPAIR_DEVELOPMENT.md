# Independently maintained technical errata as semantic repair development data

29 November 2026. Classification: mission-directed evaluation component. Base c5065857. Public read-only source audit and local executable comparison, not a learned run or a change to any registered evaluation. This follows the FOLIO audit in [semantic repair distillation](SEMANTIC_REPAIR_DISTILLATION.md).

## Decision

Prefer real technical standards with independently reviewed interpretation corrections to adding more small formal story fixtures. RFC errata are a promising additional development source, not a replacement for the independently controlled late-task study. The important difference from atomic fact edits such as [WikiFactDiff](https://arxiv.org/abs/2403.14364) or contrastive evidence changes such as [VitaminC](https://arxiv.org/abs/2103.08541) is that standards can contain contradictory rules governing *unchanged operands*. An implementation is an independent observation of how a rule is executed, not an infallible source of its intended meaning.

The [IETF publication policy](https://www.ietf.org/process/rfcs/) says published RFCs are archival, and verified errata remain linked rather than silently overwriting original text. The [RFC Editor errata policy](https://www.rfc-editor.org/series/rfc-errata/) distinguishes verified, reported, rejected and held-for-update reports; [verification instructions](https://www.rfc-editor.org/series/errata/how-to-verify/) identify old text, corrected text, section and rationale. These naturally support an immutable evidence pin plus separate interpretation/rule-generation pins. Do not equate a later verification with the report having been authoritative earlier, and do not treat a verified erratum as a newly published normative RFC. Preserve the original report, verification event, authority, superseding RFCs, scope and historical interpretations separately. The [process draft](https://www.ietf.org/archive/id/draft-rpc-errata-process-05.html) points to the public errata JSON endpoint; no full feed was acquired or counted in this run.

## Public source screening

Read the original [RFC 5545](https://www.rfc-editor.org/rfc/rfc5545.html) and the RFC Editor's [informative errata rendering](https://www.rfc-editor.org/rfc/inline-errata/rfc5545.html) (accessed 29 November 2026). Individual erratum endpoints redirected to an unavailable host, so use the original plus the identified errata excerpts in the informative rendering for this preliminary audit; independently fetch and pin the actual records before a dataset acquisition. The rendering lists 21 incorporated IDs, not 21 independent edits. Selected examples, not an exhaustive classification:

| Erratum | Meaning and scope | Development role |
| --- | --- | --- |
| 4414, section 3.3.10 | Removes a leftover blanket UTC requirement that conflicts with floating local recurrence termination. | Rule-conflict repair; test floating versus UTC boundaries. |
| 1913 and 3779, section 3.3.10 | Correct overlapping ordinal weekday scope language; 3779 removes the conflicting week-number condition while the prohibition on numeric BYDAY with BYWEEKNO remains. | One lineage group, not two independent edits. |
| 4271, sections 3.3.10 and 3.3.5 | Invalid calendar dates remain excluded, but nonexistent local times follow explicit local-time interpretation, including the pre-gap UTC offset. | Cross-section repair; compare unchanged recurrence operands under distinct interpretations. |
| 6109, sections 3.6.1 and 3.8.2.2 | Clarifies that an all-day event covering multiple dates must have an exclusive end at least two days later. | Existing invariant clarifies explanatory prose; do not treat as a change to every event's validity. |
| 2527, section 3.8.5.2 | Fixes missing separator in an example. | Syntax/example control, not a new recurrence operator. |

A second [RFC 3339 erratum 4110](https://www.rfc-editor.org/errata/eid4110) explicitly notes that the underlying RFC grammar already behaved correctly even though its explanation of ISO 8601 was wrong. This is a positive interpretation correction and a negative control for changing computational behavior. These examples illustrate why selecting only verified technical status, or counting edits by text distance, is insufficient.

## Executed public diagnostic: implementation agreement is scope-dependent

Local Python 3.13.5, python-dateutil 2.9.0.post0, installed system time-zone data; no network or model. See [reproducer](../experiments/memory/audit_rfc_errata_recurrence.py). It tests author-derived *development* probes, not independent held questions. The published corrections and the installed library were independently authored; the finite test design and expected results were authored here. No claim of broad implementation conformance.

**Versioned reproduction follow-up, 30 November 2026:** a pinned CPython
3.13.14 environment with python-dateutil 2.9.0.post0 and tzdata 2026.6
reproduces the result below: `zoneinfo` maps all 20 gap occurrences with the
pre-transition offset, while dateutil 2.9.0.post0 maps all 20 with the
post-transition offset. Separate environments with python-dateutil 3.0.0 and
4.0.0 map all 20 dateutil gap occurrences to the same instants as `zoneinfo`;
running the old strict expectation failed on both newer versions until the
reproducer was made version-aware. The dateutil 3.0.0
[changelog](https://dateutil.readthedocs.io/en/latest/changelog.html#version-3-0-0)
records a `tz.tzfile` rewrite that changed gap offsets to follow PEP 495
(`fold=0` uses the pre-transition offset). Thus the implementation divergence
is specific to the tested 2.9.0 behavior and is absent in the tested 3.0.0 and
4.0.0 releases. The pinned discrepancy remains a valid historical
software-version observation, not independent normative evidence or a general
conformance result.

For 4414, check daily recurrences beginning January 1 at 09:00, with an inclusive January 3 termination, across 2007–2026. All 20 floating and all 20 UTC schedules produce the three expected occurrences. Both directions of mismatched aware/naive termination are rejected, 40/40. The original paragraph contains conflicting clauses, so do not label the entire old rule as a single determinate function. These are probes of the corrected clause and negative controls.

For 4271, check three daily occurrences starting the day before each March New York DST transition for 2007–2026, at 01:30, 02:30, and 03:30. Confirm the before/after offsets and existence of wall times; compare the middle recurrence's UTC instant to the explicit section 3.3.5 interpretation. Both adapters use the same dateutil recurrence algorithm, but different tzinfo implementations (not two independent full calendar engines).

| Cases per adapter | ZoneInfo | dateutil.tz.gettz |
| --- | ---: | ---: |
| Ordinary hours (40) | 40/40 | 40/40 |
| Nonexistent hour (20) | 20/20 | 0/20 |

Both produce a middle wall time of 02:30 and include it in the count. The zoneinfo-backed result maps it to 07:30 UTC using the old offset; the dateutil.tz-backed result maps to 06:30 UTC using the new offset. Thus the same recurrence algorithm and same wall-clock outputs can disagree on the actual event instant. The RFC's explicit local-time rule selects the former instant under the tested historical offset facts. A local old-clause-only interpretation that skips the nonexistent time would omit that middle wall-time instance instead; the *whole original RFC* contains a contradiction and has no unique old answer from this clause alone. The experiment does not establish what all calendar products actually do, what an installed engine did before verification, or a complete RFC conformance result.

## Concrete occurrence-binding task sketch (development only)

Use a small public-rule plus event instance:

```text
DTSTART;TZID=America/New_York:20070310T023000
RRULE:FREQ=DAILY;COUNT=3
```

Ask whether the second occurrence conflicts with a separately supplied
`[2007-03-11T07:00Z, 2007-03-11T08:00Z)` reservation, and request the UTC
instant of the third occurrence. Under EID 4271, the nominal March 11 02:30
local occurrence is interpreted by the pre-gap UTC-05:00 offset, yielding
07:30Z (03:30 EDT) and therefore a conflict. It still counts, making the
third occurrence March 12 02:30 EDT, or 06:30Z. If the old “ignore and do not
count” sentence in §3.3.10 is followed, the second and third counted
occurrences instead become March 12 and March 13. Because the old document
also points to the §3.3.5 interpretation and repeats that behavior later, the
old pin is conflicted, not a clean “no occurrence” label.

This gives each recurrence candidate an explicit role: recurrence ordinal,
nominal local time, TZID, interpretation version, and resolved UTC instant.
The source-bag control retains only event/spec source IDs; the exact
occurrence-indexed control keeps recoverable per-ordinal bindings; the learned
variant must infer and version those bindings from the same source history.
The exact recurrence compiler and time-zone data are the strong control and
must receive the same rights. The reservation and task wording above are
constructed fixtures around a real published rule correction. This is a
development case for exercising the interface, not an independent held task;
an external calendar expert must adjudicate and freeze any held version.

## Why this is a better development target

A worker maintaining encoded calendar documents or a more general technical/legal corpus should be able to notice that a contradiction has downstream implications outside the paragraph. It should separate the recurring wall-time relation from the instant mapping, propagate the correction into event counts, ordering, conflict and duration reasoning, preserve the source and prior interpretations, and abstain if a time-zone rule or authoritative interpretation is absent. An answer that merely repeats the corrected text is not this capability.

Proposed use within the existing crossed-repair learner, after the registered qualification path:

- Public development: select corrections by scope and authority, group overlapping reports and common RFC ancestry, separate source events, interpretation repairs and actual standard changes. Retain genuine competing interpretations for contradictory old clauses. Independently review text-to-executable probe semantics and verify licences before acquiring/training on the material. Do not ship an RFC or extracted code in this repository.
- Train and compare under matched source/correction inputs. Hold out complete standard families, not just RFC IDs or erratum IDs; prevent dateutil behavior, probe code, report locations and future questions from entering learned state as evaluator side channels. Compare a competent text reader, retained exact compiler and implementation oracle; the latter only answers declared executable questions and is not a semantic authority.
- Query-blind maintenance should publish a reusable repaired relation before late probes exist. Independently adjudicate a new calendar conflict/ordering task involving several sources and an unaffected branch. Remove and restore the contribution at the same pin, include memory omitted, withdraw and restore a rule witness, test history, and charge all teacher/verification/reopen/storage costs. Public examples in this note are development only; none should be held evaluation material.
- Reject this corpus if independently adjudicated downstream consequences remain mostly example formatting, cannot be made unambiguous, or if the incremental exact control is as useful and cheaper. Reject a learned result that only finds the erratum or matches wall-time strings while silently corrupting UTC instants. This is not a new gate or a proposal to rerun synthetic certificates.

No changes to the frozen ordinary-reader or planner evaluation. Local checkout access still failed DNS; cgroup limit is 4 GiB, below 12 GiB required. Explicit launch authorization, qualified backend and independent input-only handoff are still outstanding.
