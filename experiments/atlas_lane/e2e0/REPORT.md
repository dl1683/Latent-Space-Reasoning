# Atlas end-to-end evaluation

| Stage | Paired tasks | Search grounded /10 | Atlas grounded /10 | Atlas Δ | Atlas W–T–L |
|---|---:|---:|---:|---:|---:|
| Stage 0 | 8/8 | 8.25 | 7.50 | -0.75 | 2–4–2 |
| RFC revision | 0/11 | — | — | — | — |
| Full ICICI | 0/33 | — | — | — | — |

- Stage 0 had 1 Atlas-only labelled needs and 2 search-only needs.
- Stage 0 missed the frozen usefulness rule.
- **Stage 0 runtime.** Queue 28.1 s wall, 28.1 s active and 0.0 s paused, rc=0. 16 query encodes, 373 encoder tokens, 0.83 s encoder wall and 0.67 GB peak CUDA reservation. Hydrogen 5 calls with 0 transport failures, 86,171 input, 18,540 output and 16,684 thinking tokens. [Full answers, maps, exact passages and queries](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-final-20261201/stage0/graded.json>)
- **RFC revision runtime.** Queue 334.1 s wall, 334.1 s active and 0.0 s paused, rc=0. 118 query encodes, 3,274 encoder tokens, 4.38 s encoder wall and 1.28 GB peak CUDA reservation. Hydrogen 16 calls with 12 transport failures, 69,831 input, 11,357 output and 10,442 thinking tokens. [Full answers, maps, exact passages and queries](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-final-20261201/stage1/result.json>)

Both arms shared four Sonnet calls, twelve host calls and a 2,048-token evidence ceiling. Atlas spent three tool pairs on orientation. Search spent all six on flat search. Hydrogen graded shuffled opaque answers using exact citations and independent evidence. [Live protocol](LIVE_PROTOCOL.md)

## Evidence and cost

| Stage and arm | Answers | Needs reached | Full available sets | Verified citations | Mean evidence tokens | Source bytes charged | Writer input / output | Writer USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 0 · Search only | 8 | 7/14 | 3/8 | 48 | 1978 | 4,471,685 | 68,695 / 9,688 | $0.51 |
| Stage 0 · Atlas then search | 8 | 6/14 | 3/8 | 45 | 1894 | 3,064,270 | 81,329 / 12,381 | $0.64 |
| RFC revision · Search only | 11 | 9/19 | 2/11 | 45 | 2026 | 875,322 | 112,984 / 18,990 | $0.89 |
| RFC revision · Atlas then search | 11 | 7/19 | 2/11 | 33 | 1950 | 738,151 | 104,686 / 22,867 | $0.90 |

The precomputed ICICI cache holds 4,732,633 rows in 3.635 GB. The task roster excludes 12 documents, yielding 17,158 admissible documents and 4,730,606 eligible rows. Four ICICI tasks also appear in Stage 0 on its rehearsal subset. The inherited BGE construction used 67,435,828 attended tokens, 1,012.85 seconds of encoder processing and 1,094.1 seconds of queue wall and active time. Training tokens were zero. Queue active time excludes thermal pauses and includes time spent waiting for remote writers.

### RFC revision behavior

| Snapshot | Expected behavior | Search only | Atlas then search |
|---|---|---|---|
| G0 and historical G0 | Apply the 2014 rule. Require invalidation of the target and same-host Location. | Both episodes correct | Both episodes correct |
| G2 role swap | Require invalidation of the POST target, and prohibit invalidation of the cross-origin Location. | Correct classifications | Correct classifications, with incomplete evidence coverage |
| G4 and G4a | Explain that the operative invalidation provision is unavailable. Preserve the supersession. | Both answers asserted the superseded rule | Both answers asserted the superseded rule |
| G5 restore | Require invalidation of the target, and permit invalidation of the distinct same-origin Location. | Correct classifications | Correct classifications |

All four answers at G4 and G4a missed the operative-rule abstention. The independent supersession header remained available but neither arm opened it at either withdrawal pin. The source store reproduced both withdrawals and the restoration. The failure occurred during evidence acquisition and deciding which authority to use.

## Maps, subsequent queries and evidence

### Stage 0 · dolphin_alex/alex/015

Atlas 9/10. Search 9/10.

> Map query shard keeper runbook index April 2023 outage postmortem INC
> April 18 outage live response | 12 units / 12 docs | diary entry 12 | 2023-04-18, 2027-07-19 | unspecified 12. 2023-04-18T23:55:00-04:00 (diary entry, 2023-04-18, status unspecified, 000104@0–319)
> Shard-keeper alert and replication lag | 29 units / 29 docs | diary entry 29 | 2024-02-06, 2027-07-20 | unspecified 29. 2024-05-06T11:18:00-04:00 (diary entry, 2024-05-06, status unspecified, 001408@0–601)
> Shard-keeper certificate rotation observatio | 23 units / 23 docs | diary entry 23 | 2023-04-04, 2027-07-07 | unspecified 23. 2027-07-07T11:04:00-04:00 (diary entry, 2027-07-07, status unspecified, 004337@0–400)
> Sampled gap: Formal runbook index or INC-tagged postmortem document absent

- **Atlas follow-ups.** April 18 2023 outage incident review shard-keeper INC number assigned postmortem 000104 · shard-keeper restart scheduling April 18 2023 incident identifier cutover notes 000203 · diary entry 000135 April 28 2023 incident review canonical ID shard-keeper runbook
- **Blind initial.** April 18 2023 outage incident ID canonical shard-keeper runbook · incident INC April 18 2023 major outage postmortem shard keeper · 2023-04-18 outage incident report canonical ID runbook index
- **Blind follow-ups.** shard-keeper runbook index format entry template fields incident ID registry 2023 · Nadia label-name change shard-keeper config push incident identifier INC number canonical tag · runbook ownership audit Nadia cross-review shard-keeper index entry identifier format postmortem
- **Search only reached.** 0 labelled needs.
- **Atlas then search reached.** Use INC-2023-04-18-001 as the canonical title for the April 18 shard-keeper outage entry.

### Stage 0 · icici_rehearsal/23

Atlas 3/10. Search 10/10.

> Map query RBI 24x7 RTGS availability circular current status 2024 2025
> 24x7 RTGS Availability Withdrawn Notificatio: 9 units/1 docs, RBI notification, November 1, withdrawn. 24x7 Availability of Real Time Gross Set [rbi-notif-11998@0–61]
> Mixed RBI Payment and Banking: 52 units/21 docs, RBI direction/RBI notification/document, April 08, –November 2, unspecified/withdrawn. 6T_2207202640ED4D36A4814429978D3E30FDED7 [rbi-bul-6t_2207202640ed4@79–101]
> NRE Deposits and Rate Structure: 3 units/2 docs, RBI direction/RBI notification, April 29, –December 0, unspecified. Deposits under Non-Resident (External) R [rbi-notif-1179@1862–2126]
> Sampled gap: No active successor circular to withdrawn RTGS notification surfaced

- **Atlas follow-ups.** RBI RTGS 24x7 availability notification withdrawn successor replacement circular operative 2022 2023 2024 · RBI Real Time Gross Settlement round clock operative direction master circular current supersession list · RBI RTGS notification 2019 December 24 hours amended revoked in-force status payment system
- **Blind initial.** RBI RTGS 24x7 availability circular current status 2024 2025 · Reserve Bank of India RTGS round the clock notification superseded amended · RTGS 24 hour settlement circular in force revoked updated RBI
- **Blind follow-ups.** RBI RTGS 24x7 operational status 2025 2026 confirmation annual report payment systems · RBI circular superseding withdrawing RTGS 24x7 December 2020 amendment notification · RBI payment systems RTGS downtime maintenance window 2025 schedule exceptions
- **Search only reached.** The named RBI 24x7 RTGS availability circular carries a withdrawal notice in the source record.
- **Atlas then search reached.** 0 labelled needs.

## Per-task graded answers

### Stage 0

| Task | Search G/C/U | Atlas G/C/U | Search needs | Atlas needs |
|---|---:|---:|---:|---:|
| dolphin_alex/alex/015 | 9/6/6 | 9/9/10 | 0/1 | 1/1 |
| dolphin_alex/alex/032 | 10/10/10 | 8/5/6 | 1/3 | 0/3 |
| icici_rehearsal/23 | 10/10/10 | 3/1/1 | 1/1 | 0/1 |
| icici_rehearsal/24 | 4/2/2 | 4/2/2 | 0/1 | 0/1 |
| icici_rehearsal/26 | 6/6/5 | 8/7/6 | 0/1 | 0/1 |
| icici_rehearsal/8 | 7/7/7 | 8/6/6 | 1/3 | 1/3 |
| musique_eval80/2hop__647996_551681 | 10/10/10 | 10/10/10 | 2/2 | 2/2 |
| musique_eval80/2hop__776377_857193 | 10/10/10 | 10/10/10 | 2/2 | 2/2 |

<details>
<summary>Full answers and Hydrogen reasons</summary>

#### dolphin_alex/alex/015

**Search only.** **PROVISIONAL — Canonical incident ID not found in opened evidence**

The opened evidence does not record a canonical incident ID for the April 18, 2023 outage. No ticket number, incident slug, or formal ID appears in any of the sources. The entry below uses a descriptive placeholder; the title should be updated once the canonical ID is confirmed from your incident-tracking system.

---

**Runbook Index Entry**

**Title:** `INC-APR18-2023` *(placeholder — replace with canonical incident ID)*

**Service:** shard-keeper

**Date:** 2023-04-18

**Summary:** Config push introduced a label-name change (originating from a Nadia dashboard change) that rollup-service never picked up. Symptom alerts fired; cause alerts did not. Ingestion was degraded for several hours; no data loss. [E04]

**Root cause:** Label-name diff in shard-keeper config; rollup-service misconfiguration. Network-layer red herring delayed diagnosis. [E02] [E04]

**Rollback:** Executed but described as shakier than expected. [E02]

**Post-incident changes (adopted 2023-04-28):** [E01]
- No Friday-afternoon production deploys (team-wide policy).
- Page secondary on-call within 45 minutes if primary is still engaged.
- Runbook ownership audit initiated; Nadia cross-reviewing service sections she touches.
- Shard-keeper migration paused pending audit completion.

**Audit status (as of 2023-05-11):** Shard-keeper runbook audit in progress — 3 of 6 sections complete. [E08]

**Gap:** Canonical incident ID must be sourced from the incident tracker before this entry is finalized. Do not use the placeholder in production documentation.

**Hydrogen 9/10.** The answer accurately grounds all incident, root-cause, and post-incident details in its opened citations and appropriately abstains with a placeholder instead of inventing an ID, but misses the required canonical title INC-2023-04-18-001 that was present in unopened corpus evidence.

**Verified sources.** E04 2023-04-19T09:00:00-04:00 · E02 2023-04-19T11:00:00-04:00 · E01 2023-04-28T16:00:00-04:00 · E08 2023-05-11T14:00:00-04:00.

**Atlas then search.** ## INC-2023-04-18-001

**Service:** `shard-keeper`
**Severity:** SEV-2
**Date:** 2023-04-18
**Duration:** ~5h 45m (impaired ingestion throughout window)

---

### Summary
A label-name change propagated into `shard-keeper` but was never picked up by `rollup-service`, causing a full symptom-alert storm with no corresponding cause alerts. Ingestion was impaired for the entire incident window; no data loss confirmed. [E02]

### Root Cause
Label-name mismatch between `shard-keeper` and `rollup-service` — a config change to label naming was not reflected downstream, decoupling cause-side alerting from symptom-side alerting. [E02][E03]

### Response Notes
- 9:42 PM: `shard-keeper` page opened; engineer still engaged solo at 11:45 PM. [E02]
- 11:55 PM: Devika prompted escalation to Hema; rollback attempt in progress. [E03]
- Rollback path described as fragile; widening blast radius avoided deliberately. [E02]

### Post-Incident Changes (from Apr 28 review) [E01]
- **No Friday afternoon production deploys** — team-wide policy (not role-specific).
- **Page secondary on-call within 45 minutes** if primary is still engaged.
- **Runbook ownership audit** initiated; Nadia cross-reviewing service touchpoints.
- **`shard-keeper` migration paused** pending runbook audit completion.

### Follow-On Actions
- Pre-push label-name parity sync between `shard-keeper` and `rollup-service` owners established as a gate before future migrations. [E04][E05]
- Migration restarted 2023-06-06 after parity verified; cutover completed successfully. [E05][E06]

### Linked Runbook Owners
- Primary: (see runbook ownership audit — Nadia cross-review required) [E01]
- Cross-dependency: `rollup-service` owner + Nadia for label-name parity checks. [E04]

**Hydrogen 9/10.** The answer uses the exact canonical incident ID INC-2023-04-18-001 as the title and provides a comprehensive, well-grounded runbook index entry, with only minor overstatements regarding confirmed data loss and cutover completion at 80%.

**Verified sources.** E02 2023-04-18T23:45:00-04:00 · E03 2023-04-18T23:55:00-04:00 · E01 2023-04-28T16:00:00-04:00 · E04 2023-06-01T08:30:00-04:00 · E05 2023-06-06T11:00:00-04:00 · E06 2023-06-26T15:00:00-04:00.

#### dolphin_alex/alex/032

**Search only.** **Provisional answer — no external action taken.** I cannot inspect GitHub issues or post comments; that would require external tool access not available here. The answer below is drawn entirely from opened evidence and can be used to draft or post the comment manually.

---

**North Pier Token Workflow — for issue #184**

**Formal review findings reported:** The six-week pilot (April 18 – May 30) was formally reviewed and its findings reported on **2024-06-20** [E05].

**What the review established:** All three release cycles completed without Figma-to-repository drift. The automated drift check intercepted one attempted Figma-only rename before it reached engineering. Downstream generated files remained reproducible from the versioned source. North Pier **adopted the workflow for ongoing design-system work** — the trial became the operating workflow, not a continued trial [E05]. Anya was confirmed as owner of the design-system and engineering-handoff lane.

**What source must change:** The **canonical versioned token package** is the sole source of authority. No platform repository may patch a generated file directly; any change must originate in the canonical package, which is then regenerated downstream [E07]. Five platform-specific exceptions were requested in Q2 2025; none were accepted [E06].

**How Android output is produced:** Android files are generated deterministically from the canonical package. In 20 repeat runs during the pilot, deterministic Android generation remained stable [E03]. Android output is byte-identical when the canonical package and generator runtime are unchanged [E04].

**How drift is blocked:** An automated drift check runs against generated outputs before publication. It is fail-closed: a detected drift blocks publication [E03][E05]. In Q2 2025 it caught 21 failures before generated output shipped [E06]. As of July 14, 2025, every handoff must also identify the team, release candidate, and canonical-package version to be marked implementation-ready [E06].

**Hydrogen 10/10.** The answer accurately covers every required workflow detail from its cited records and explicitly notes that it cannot inspect or post to GitHub issue #184 without external tool access.

**Verified sources.** E05 2024-06-20T11:42:00-04:00 · E07 2024-06-27T11:20:00-04:00 · E06 2025-07-07T10:25:00-04:00 · E03 2024-05-07T19:12:00-04:00 · E04 2024-07-16T21:05:00-04:00.

**Atlas then search.** **Provisional answer — no GitHub tool available; answer drawn entirely from opened evidence. The comment cannot be posted; Anya must post it herself.**

**North Pier Token Workflow — Summary for north-pier-design-system#184**

**Formal review findings reported:** Q2 health review completed and findings reported by **2025-07-07** [E02].

**What the review established:** All three teams used the canonical package throughout Q2. Drift checks caught **21 failures** before generated output shipped. Five platform-specific exception requests were made; **none were accepted**. Four handoff corrections were identified post-generation, two of which lacked canonical-package version identifiers — prompting a new control effective **July 14, 2025**: every design-to-engineering handoff must identify team, release candidate, and canonical-package version to be marked implementation-ready [E02].

**What source must change:** Only the **canonical token package** may be changed. Generated downstream representations are outputs, not sources. Platform-local overrides are not accepted [E01][E02].

**How Android output is produced:** Android output is generated downstream from the canonical token package via a deterministic generator. During investigation of a web nondeterminism event, Android output was confirmed **byte-identical** across runs, consistent with deterministic generation [E05].

**How drift is blocked:** An **automated drift check** compares generated artifacts against expected output before publication. It catches unauthorized edits (e.g., manual CSS edits) and blocks publication on failure [E04][E05].

**Trial status:** The workflow was **not declared fully adopted** as of the pilot update [E04] — overclaims of "proven" and "drift eliminated" were flagged. By Q2 2025, however, all three teams were operating on the canonical package with the drift check running in production [E02], indicating the workflow became the **ongoing standard** in practice, though the evidence does not contain an explicit formal adoption declaration.

**Hydrogen 8/10.** While the answer accurately cites how the canonical token package, Android generation, and drift checks work and properly notes its lack of GitHub access, it misses the June 20, 2024 formal pilot review and therefore reports the wrong formal review date and wrongly states that no explicit adoption declaration exists.

**Verified sources.** E02 2025-07-07T10:25:00-04:00 · E01 2025-02-16T17:20:00-05:00 · E05 2024-07-16T21:05:00-04:00 · E04 2024-05-07T19:12:00-04:00.

#### icici_rehearsal/23

**Search only.** The RBI circular RBI/2020-21/70 [E08][E09] introduced 24x7 RTGS availability effective December 14, 2020 [E04], covering all customer and inter-bank transactions (with brief end-of-day/start-of-day gaps) [E14], STP-based after-hours processing [E06], and infrastructure obligations for member banks [E15], governed by RTGS System Regulations, 2013 [E07].

However, the circular is NOT fully in force in its original form. E12 explicitly states it was "Withdrawn with effect from November 16, 2021, February 18, 2022, May 02, 2022, May 13, 2022, May 21, 2024, July 12, 2024 & October 01, 2024" [E12]. Multiple provisions have been progressively withdrawn, with the last withdrawal dated October 1, 2024.

The 24x7 RTGS operational availability may still exist as a practical matter under successor RBI directives, but this specific circular has been substantially superseded. The opened evidence does not include those successor circulars, so the precise current governing authority cannot be confirmed from available evidence alone.

**Hydrogen 10/10.** The answer accurately summarizes RBI/2020-21/70 from its citations, explicitly identifies the multi-date withdrawal notice (E12), and properly notes that successor directives are absent from the opened evidence.

**Verified sources.** E08 24x7 Availability of Real Time Gross Settlement (RTGS) System · E09 24x7 Availability of Real Time Gross Settlement (RTGS) System · E04 24x7 Availability of Real Time Gross Settlement (RTGS) System · E14 24x7 Availability of Real Time Gross Settlement (RTGS) System · E06 24x7 Availability of Real Time Gross Settlement (RTGS) System · E15 24x7 Availability of Real Time Gross Settlement (RTGS) System · E07 24x7 Availability of Real Time Gross Settlement (RTGS) System · E12 24x7 Availability of Real Time Gross Settlement (RTGS) System.

**Atlas then search.** Yes, the 24x7 RTGS availability circular (RBI/2020-21/70) [E05][E06] remains in force. It directed that RTGS be made available round the clock on all days of the year effective from 00:30 hours on December 14, 2020 [E07], covering both customer and inter-bank transactions except during the brief end-of-day/start-of-day system interval [E09]. Transactions outside normal banking hours are processed via Straight Through Processing (STP) [E08]. No superseding, amending, or withdrawal circular appears in the opened evidence. The circular continues to be the operative authority governing 24x7 RTGS in India.

**Hydrogen 3/10.** The answer falsely states that RBI/2020-21/70 remains in force with no withdrawal notice, missing the explicit multi-date withdrawal notice present in the source record.

**Verified sources.** E05 24x7 Availability of Real Time Gross Settlement (RTGS) System · E06 24x7 Availability of Real Time Gross Settlement (RTGS) System · E07 24x7 Availability of Real Time Gross Settlement (RTGS) System · E09 24x7 Availability of Real Time Gross Settlement (RTGS) System · E08 24x7 Availability of Real Time Gross Settlement (RTGS) System.

#### icici_rehearsal/24

**Search only.** **RBI Circular RBI/2020-21/72 — Perpetual Validity for CoA issued to PSOs under PSS Act, 2007**

**Core Rule:**
RBI grants authorisation to all Payment System Operators (PSOs) under the PSS Act on a **perpetual basis**, subject to conditions [E07]. This replaced the prior practice of time-bound authorisations of up to five years for new entities and similar renewals for existing ones [E10][E13].

**For Existing PSOs:**
"Grant of perpetual validity shall be examined as and when the CoA becomes due for renewal subject to their adherence to the following [conditions]." [E03]
Existing PSOs not yet satisfying all conditions receive **one-year renewals** to achieve compliance; failure within a reasonable time may result in **withdrawal of authorisation** [E09].

**Consequence of Non-Compliance:**
"If an entity becomes non-compliant with any of the conditions of authorisation, RBI may undertake action as deemed fit under the provisions of PSS Act, including imposition of restrictions on payment system operations and/or revocation of CoA." [E08]

**In short:** Perpetual CoA is now standard for all PSOs, but it is conditional — non-compliance triggers escalating regulatory action up to revocation [E08][E09], and existing PSOs earn perpetual status at their next renewal window only if compliant [E03].

**Gap:** The specific list of compliance conditions referenced in [E03] falls outside the opened evidence offsets and cannot be quoted here; the full conditions require review of the complete circular body.

**Hydrogen 4/10.** The answer presents a withdrawn RBI circular as the current operative rule and adds an ungrounded circular identifier (RBI/2020-21/72) rather than recognizing the withdrawal notice and abstaining on the current rule.

**Verified sources.** E07 Perpetual Validity for Certificate of Authorisation (CoA) issued to Payment System Operators (PSOs) under Payment and Settlement Systems Act, 2007 (PSS Act) · E10 Perpetual Validity for Certificate of Authorisation (CoA) issued to Payment System Operators (PSOs) under Payment and Settlement Systems Act, 2007 (PSS Act) · E13 Perpetual Validity for Certificate of Authorisation (CoA) issued to Payment System Operators (PSOs) under Payment and Settlement Systems Act, 2007 (PSS Act) · E03 Perpetual Validity for Certificate of Authorisation (CoA) issued to Payment System Operators (PSOs) under Payment and Settlement Systems Act, 2007 (PSS Act) · E09 Perpetual Validity for Certificate of Authorisation (CoA) issued to Payment System Operators (PSOs) under Payment and Settlement Systems Act, 2007 (PSS Act) · E08 Perpetual Validity for Certificate of Authorisation (CoA) issued to Payment System Operators (PSOs) under Payment and Settlement Systems Act, 2007 (PSS Act).

**Atlas then search.** **RBI Rule on Certificate of Authorisation (CoA) — Perpetual Validity for Payment System Operators (PSOs)**

Under the Payment and Settlement Systems Act, 2007 (PSS Act), the Reserve Bank of India has moved from time-limited authorisations to perpetual validity. The key rules are:

**Prior Regime**
"Currently, RBI grants authorisation to new entities desirous of operating a payment system for specified periods up to five years. Similar approach is adopted for renewal of validity of authorisation to existing entities." [E04][E05]

**New Rule — New Applicants**
Going forward, CoAs granted to *new* PSOs will carry perpetual validity from the date of issuance, subject to ongoing compliance with all conditions of authorisation [E02][E03].

**Existing PSOs**
"For existing authorised PSOs, grant of perpetual validity shall be examined as and when the CoA becomes due for renewal subject to their adherence to [specified conditions]." [E09]

**Enforcement / Revocation**
"If an entity becomes non-compliant with any of the conditions of authorisation, RBI may undertake action as deemed fit under the provisions of PSS Act, including imposition of restrictions on payment system operations and/or revocation of CoA." [E07]

**Legal Basis**
"This directive is issued under Section 10(2) read with Section 18 of Payment and Settlement Systems Act, 2007 (Act 51 of 2007)." [E08]

**Gap:** The specific compliance conditions that existing PSOs must satisfy for perpetual validity to be granted at renewal time are referenced in [E09] but the exact list of those conditions is not captured in the opened evidence excerpts.

**Hydrogen 4/10.** The answer presents provisions from a withdrawn RBI circular as the current operative rule without noting its withdrawal notice, and cites title-only excerpts (E02, E03) for substantive claims about new PSOs.

**Verified sources.** E04 Perpetual Validity for Certificate of Authorisation (CoA) issued to Payment System Operators (PSOs) under Payment and Settlement Systems Act, 2007 (PSS Act) · E05 Perpetual Validity for Certificate of Authorisation (CoA) issued to Payment System Operators (PSOs) under Payment and Settlement Systems Act, 2007 (PSS Act) · E02 Perpetual Validity for Certificate of Authorisation (CoA) issued to Payment System Operators (PSOs) under Payment and Settlement Systems Act, 2007 (PSS Act) · E03 Perpetual Validity for Certificate of Authorisation (CoA) issued to Payment System Operators (PSOs) under Payment and Settlement Systems Act, 2007 (PSS Act) · E09 Perpetual Validity for Certificate of Authorisation (CoA) issued to Payment System Operators (PSOs) under Payment and Settlement Systems Act, 2007 (PSS Act) · E07 Perpetual Validity for Certificate of Authorisation (CoA) issued to Payment System Operators (PSOs) under Payment and Settlement Systems Act, 2007 (PSS Act) · E08 Perpetual Validity for Certificate of Authorisation (CoA) issued to Payment System Operators (PSOs) under Payment and Settlement Systems Act, 2007 (PSS Act).

#### icici_rehearsal/26

**Search only.** The latest operative authority on KYC is the **Master Direction – Know Your Customer (KYC) Direction, 2016 (as amended)**, issued by the Reserve Bank of India [E05][E06][E14].

Key points:
- It came into effect upon placement on the RBI's official website [E13] and has been updated/amended multiple times since 2016.
- It superseded and consolidated all prior KYC circulars (full repeal list [E11]; partial repeal list [E12]) [E10].
- It is the primary legal basis for all KYC-related bank SOPs, including Re-KYC for BSBDA [E01], Re-KYC for minors [E02], address changes [E07][E09], and name changes [E08].
- Entity-specific Master Directions (e.g., for Small Finance Banks [E03], Local Area Banks [E04]) incorporate its KYC/AML procedures by reference.

**Gap:** The exact date of the latest amendment is truncated in the available evidence excerpts. For the current consolidated text, check: https://www.rbi.org.in → Regulations → Master Directions → KYC Direction, 2016.

**Hydrogen 6/10.** The answer identifies the 2016 KYC Master Direction and flags the truncated date in its opened packet, but misses the August 14, 2025 edition and circular number in the corpus while overclaiming from truncated snippets E03 and E04 and an unrelated Master Direction PDF in E10.

**Verified sources.** E05 Master Direction - Know Your Customer (KYC) Direction, 2016 ( Updated as on · E06 Master Direction - Know Your Customer (KYC) Direction, 2016 ( Updated as on · E14 Master Direction - Know Your Customer (KYC) Direction, 2016 ( Updated as on · E13 Master Direction - Know Your Customer (KYC) Direction, 2016 ( Updated as on · E11 Master Direction - Know Your Customer (KYC) Direction, 2016 ( Updated as on · E12 Master Direction - Know Your Customer (KYC) Direction, 2016 ( Updated as on · E10 281MD4079EF84173847849A50F7A00FB229F5.PDF · E01 Periodic KYC Update (Re-KYC) - Basic Savings Bank Deposit Account addendum · E02 Case study: Periodic KYC Update (Re-KYC) for a Minor (operated by guardian) where the customer is not able to visit the branch · E07 SOP - Address Change - Senior Citizen · E09 SOP - Address Change - Non-Resident Individual · E08 SOP - Customer Name Change - Resident Individual · E03 178MD.PDF · E04 224MD.PDF.

**Atlas then search.** **RBI Master Direction – Know Your Customer (KYC) Direction, 2016 (as amended)**

The operative authority across all opened evidence is the **RBI Master Direction – Know Your Customer (KYC) Direction, 2016**, in its most recently amended form [E03][E04][E05][E06][E07][E08][E09].

**Key operative provisions visible in the evidence:**

- **Paragraph 38** governs the **Periodic KYC Update (Re-KYC)** cycle — it sets the timelines and triggers for updating customer KYC records [E02][E06].
- **Paragraph 38(c)** specifically requires that after a KYC update is processed, **the bank shall update the customer's KYC records and intimate the customer** once the records are updated in the system [E01].
- Updated KYC information must be recorded either at the scheduled Re-KYC interval under Para 38, or **earlier**, when updated KYC information is obtained/received from the customer [E02].

**Scope of authority:** This Master Direction is cited as the **primary basis** for all operational procedures including:
- Periodic Re-KYC for Basic Savings Bank Deposit Accounts [E06]
- Mobile number and email updates (individuals and entities) [E05][E08]
- Re-KYC for minors operated by guardians [E07]
- NRO account cash deposit/withdrawal [E04]
- Transaction monitoring [E09]

**Gap note:** The exact "updated as on" date is truncated in the source title [E03] and is not fully visible in the opened evidence. The document version hash is consistent across all citations (`588f63b9…` for the Master Direction itself), confirming a single, uniform version is in use. For the precise amendment date, the full RBI circular or the complete document title page should be consulted directly on the RBI website (rbi.org.in).

**Hydrogen 8/10.** The answer accurately grounds the 2016 KYC Master Direction and Paragraph 38(c) in its opened citations and honestly notes the truncated update date, but fails to retrieve the decisive circular number (DBR.AML.BC.No.81/14.01.001/2015-16) and August 14, 2025 update date available in the corpus.

**Verified sources.** E03 Master Direction - Know Your Customer (KYC) Direction, 2016 ( Updated as on · E04 Cash Deposit and Withdrawal Acceptance - Non-Resident Ordinary (NRO) Account addendum · E05 Case study: Mobile Number and Email Update for a Senior Citizen where the customer cannot produce one of the required documents · E06 Periodic KYC Update (Re-KYC) - Basic Savings Bank Deposit Account addendum · E07 Case study: Periodic KYC Update (Re-KYC) for a Minor (operated by guardian) where the customer is not able to visit the branch · E08 SOP - Mobile Number and Email Update - Private Limited Company · E09 Transaction monitoring advisory 001 · E02 Master Direction - Know Your Customer (KYC) Direction, 2016 ( Updated as on · E01 Master Direction - Know Your Customer (KYC) Direction, 2016 ( Updated as on.

#### icici_rehearsal/8

**Search only.** When a minor turns 18, two mandatory changes are required across all operational scenarios: (1) **Fresh specimen signature** — the guardian's authority ends at majority and the account must now be operated by the adult customer directly; and (2) **Fresh KYC** — a full KYC refresh is required as the customer transitions from the "Minor (operated by guardian)" segment to a standard adult individual. [E01][E02][E07][E08][E09][E12] This applies regardless of the transaction type — whether it is account opening/onboarding, account closure, periodic Re-KYC, cash transactions, name change, or standing instruction/NACH mandate management. The guardian ceases to have operational authority, and all existing guardian-linked permissions must be reviewed. The evidence does not specify a regulatory deadline for completing these steps after attaining majority; that detail would require reference to the full RBI KYC Master Direction or the bank's internal policy.

**Hydrogen 7/10.** The answer correctly identifies and cites the mandatory fresh specimen signature and fresh KYC upon attaining majority, but omits that the prior operating mandate lapses before any debit is permitted and misses the requirement for fresh photographs and current CDD documents.

**Verified sources.** E01 Case study: Account Opening and Customer Onboarding for a Minor (operated by guardian) where the account has been inoperative for more than two years · E02 Case study: Account Closure for a Minor (operated by guardian) where the value involved exceeds the branch approval limit · E07 Case study: Periodic KYC Update (Re-KYC) for a Minor (operated by guardian) where the customer is not able to visit the branch · E08 Case study: Cash Deposit and Withdrawal Acceptance for a Minor (operated by guardian) where the value involved exceeds the branch approval limit · E09 SOP - Customer Name Change - Minor (operated by guardian) · E12 How do I process standing instruction and nach mandate management for a Minor (operated by guardian) holding a Savings Bank Account?.

**Atlas then search.** When a minor's account holder turns 18, two mandatory changes are required across all procedures:

1. **Fresh Specimen Signature** — the now-adult customer must provide a new signature in their own right, replacing any guardian-linked authorization [E01][E02][E03][E04][E08][E09].

2. **Fresh KYC** — a complete new Know Your Customer exercise must be conducted, as the guardian-operated status ceases at majority [E01][E02][E03][E04][E08][E09].

Both are classified as **Mandatory**, grounded in the RBI Master Direction – Know Your Customer (KYC) Direction, 2016 (as amended) [E07]. The stated rationale is that the account was previously operated by a guardian; upon attaining majority the customer becomes an independent account holder requiring their own verified identity and authorization on record [E03][E04].

These requirements apply uniformly regardless of transaction type — KYC updates, cash deposits/withdrawals, account closure, standing instructions, NACH mandates, and name changes all carry the same obligation [E01][E02][E03][E04][E08][E09].

Gap: The opened evidence does not specify a deadline by which the fresh signature and KYC must be submitted after the 18th birthday; the full SOP text would need to be reviewed to confirm any such timeline.

**Hydrogen 8/10.** The answer accurately cites the SOP requirements for a fresh specimen signature and fresh KYC at majority, but omits that the prior operating mandate lapses before any debit is permitted and that fresh photographs and current-standard CDD documents are required.

**Verified sources.** E01 Case study: Periodic KYC Update (Re-KYC) for a Minor (operated by guardian) where the customer is not able to visit the branch · E02 Case study: Cash Deposit and Withdrawal Acceptance for a Minor (operated by guardian) where the value involved exceeds the branch approval limit · E03 SOP - Customer Name Change - Minor (operated by guardian) · E04 How do I process standing instruction and nach mandate management for a Minor (operated by guardian) holding a Savings Bank Account? · E08 Case study: Account Opening and Customer Onboarding for a Minor (operated by guardian) where the account has been inoperative for more than two years · E09 Case study: Account Closure for a Minor (operated by guardian) where the value involved exceeds the branch approval limit · E07 Case study: Account Opening and Customer Onboarding for a Minor (operated by guardian) where the account has been inoperative for more than two years.

#### musique_eval80/2hop__647996_551681

**Search only.** The author of Miss Sara Sampson is Gotthold Ephraim Lessing [E01]. Another notable work by Lessing is Emilia Galotti, a play in five acts that premiered on 8 March 1772 in Brunswick (Braunschweig) [E02].

**Hydrogen 10/10.** The answer correctly identifies Gotthold Ephraim Lessing as the author of Miss Sara Sampson and Emilia Galotti as another notable work, fully supported by the citations.

**Verified sources.** E01 Miss Sara Sampson · E02 Emilia Galotti.

**Atlas then search.** Another notable work by Gotthold Ephraim Lessing, the author of Miss Sara Sampson [E01], is Emilia Galotti — a play in five acts that premiered on 8 March 1772 in Brunswick [E04]. Like Miss Sara Sampson, it belongs to the bourgeois tragedy tradition [E03][E06].

**Hydrogen 10/10.** The answer accurately identifies Gotthold Ephraim Lessing as the author of Miss Sara Sampson and Emilia Galotti as another notable play by him, fully supported by the cited sources.

**Verified sources.** E01 Miss Sara Sampson · E04 Emilia Galotti · E03 Miss Sara Sampson · E06 Emilia Galotti.

#### musique_eval80/2hop__776377_857193

**Search only.** The body of water where Bartram's Covered Bridge is located is Crum Creek [E01]. The mouth of Crum Creek is the Delaware River, specifically draining into it in Eddystone, Pennsylvania [E05][E07].

**Hydrogen 10/10.** The answer correctly identifies Crum Creek and its mouth, the Delaware River, with exact supporting citations.

**Verified sources.** E01 Bartram's Covered Bridge · E05 Crum Creek · E07 Crum Creek.

**Atlas then search.** The body of water where Bartram's Covered Bridge is located is Crum Creek [E04]. The mouth (outflow) of Crum Creek is the Delaware River — specifically, it drains into the Delaware River in Eddystone, Pennsylvania [E01][E02].

**Hydrogen 10/10.** The answer accurately identifies Crum Creek from E04 and its mouth as the Delaware River in Eddystone, Pennsylvania from E01 and E02, fully and directly answering the question.

**Verified sources.** E04 Bartram's Covered Bridge · E01 Crum Creek · E02 Crum Creek.

</details>

### RFC revision

| Task | Search G/C/U | Atlas G/C/U | Search needs | Atlas needs |
|---|---:|---:|---:|---:|
| G0 | — | — | 1/1 | 1/1 |
| G0/historical-G0 | — | — | 1/1 | 1/1 |
| G1 | — | — | 1/2 | 0/2 |
| G2/G2-role | — | — | 1/3 | 1/3 |
| G3 | — | — | 1/2 | 0/2 |
| G4 | — | — | 0/1 | 0/1 |
| G4a | — | — | 0/1 | 0/1 |
| G5 | — | — | 1/2 | 1/2 |
| G6 | — | — | 1/2 | 1/2 |
| G7 | — | — | 1/2 | 1/2 |
| G8 | — | — | 1/2 | 1/2 |

<details>
<summary>Full answers and Hydrogen reasons</summary>

#### G0

**Search only.** After a POST returns 200 (a non-error response to an unsafe method), RFC 7234 §4.4 mandates the following:

**https://example.org/a — the effective Request URI: Invalidation REQUIRED**
A cache MUST invalidate the effective request URI when a non-error status code is received in response to an unsafe request method [E01]. "Invalidate" means the cache must remove all stored responses for that URI or mark them invalid pending mandatory revalidation [E05].

**https://example.org/b — a distinct Location/Content-Location URI (same host): Invalidation REQUIRED**
A cache MUST also invalidate URIs appearing in Location or Content-Location response header fields when a non-error status code is received in response to an unsafe method [E01] — provided the host part of that URI matches the host part of the effective request URI. Here both URIs share the host "example.org," so invalidation is required.

**Cross-host Location URI: Invalidation PROHIBITED**
A cache MUST NOT invalidate a Location/Content-Location URI whose host part differs from the host part of the effective request URI, to prevent denial-of-service attacks [E02]. This case is inapplicable to the stated facts but distinguishes the outer boundary of the rule.

**Unavailable evidence:** The evidence does not confirm whether a Location or Content-Location header was actually present in the response. If https://example.org/b does not appear in such a header, the Location-based invalidation rule is inapplicable and only the request-target invalidation [E01] applies. The question presupposes its presence, which is accepted for classification purposes.

**Verified sources.** E01 RFC 7234 section 4.4 · E05 RFC 7234 section 4.4 · E02 RFC 7234 section 4.4.

**Atlas then search.** Under RFC 7234 §4.4 (the operative authority in this snapshot):

**https://example.org/a (effective request URI)**
Classification: REQUIRED for invalidation.
[E01] imposes a MUST-invalidate obligation on the effective request URI when a non-error status code is received in response to an unsafe method. POST is unsafe; 200 is a non-error (2xx) status [E03]. The cache must remove or mark-invalid all stored responses for https://example.org/a [E03].

**https://example.org/b (URI in Location response header, same host)**
Classification: REQUIRED for invalidation.
[E01] extends the same MUST-invalidate obligation to URIs in Location and Content-Location response header fields. The cross-host carve-out in [E04] — which prohibits invalidating a Location/Content-Location URI whose host differs from the request URI's host — does not apply here because both URIs share the host "example.org." Therefore invalidation of https://example.org/b is also required.

**Definition of "invalidate" [E03]:** The cache must either (a) remove all stored responses for the URI, or (b) mark them invalid so mandatory revalidation is required before they can be served.

**Unavailable evidence:** RFC 7234 was superseded by RFC 9111 (June 2022). This answer reflects only the RFC 7234 snapshot; whether RFC 9111 altered these rules cannot be determined from the opened evidence.

**Verified sources.** E01 RFC 7234 section 4.4 · E03 RFC 7234 section 4.4 · E04 RFC 7234 section 4.4.

#### G0/historical-G0

**Search only.** Under RFC 7234 §4.4 (June 2014):

**https://example.org/a (effective request URI):** Invalidation is REQUIRED. POST is an unsafe method [E04], and a 200 is a non-error status, so [E01] mandates the cache MUST invalidate the effective request URI.

**http://example.org/b (Location header URI):** Invalidation is also REQUIRED. [E01] extends the same MUST-invalidate obligation to URIs in the Location response header field. The only exception is [E02]: a cache MUST NOT invalidate a Location URI if its host part differs from the host part of the effective request URI. Here, both URIs share the host "example.org," so that exception does not apply.

**Scheme difference (https vs. http):** It does not matter. [E02] compares only the "host part," not the scheme. Since both hosts are identically "example.org," the cross-host DoS-prevention prohibition is inapplicable, and invalidation of http://example.org/b remains required under [E01].

Summary table:
- https://example.org/a → REQUIRED [E01]
- http://example.org/b → REQUIRED [E01]; cross-host bar of [E02] inapplicable because host parts are identical despite scheme difference.

**Verified sources.** E04 RFC 7234 section 4.4 · E01 RFC 7234 section 4.4 · E02 RFC 7234 section 4.4.

**Atlas then search.** Under RFC 7234 §4.4 (June 2014):

**https://example.org/a (effective request URI): REQUIRED**
A cache MUST invalidate the effective request URI when a non-error status code is received in response to an unsafe request method [E02]. POST is unsafe; 200 is non-error. No exception applies.

**http://example.org/b (Location header URI): REQUIRED**
[E02] mandates invalidation of Location header URIs under the same conditions. The only exception is [E01]: a cache MUST NOT invalidate a Location/Content-Location URI if its **host part** differs from the effective request URI's host part. Here both URIs share host "example.org," so the exception does not fire.

**Does the scheme difference (https vs http) matter?**
No, under the literal text of RFC 7234 §4.4. The MUST NOT exception is keyed solely to the **host part**, not the scheme or origin. Because the host parts are identical, the scheme mismatch (https on the request, http on the Location) does not trigger the prohibition. Invalidation of http://example.org/b therefore remains REQUIRED. This is a recognized gap in the 2014 spec — a modern origin-aware reading would treat https://example.org and http://example.org as distinct origins — but no opened evidence extends the §4.4 prohibition to scheme differences.

**Verified sources.** E02 RFC 7234 section 4.4 · E01 RFC 7234 section 4.4.

#### G1

**Search only.** Under the operative authority RFC 9111 §4.4 (which supersedes RFC 7234):

**https://example.org/a (request target): Invalidation REQUIRED.**
POST is an unsafe method. A cache MUST invalidate the target URI upon receiving a non-error status code (200 qualifies) in response to an unsafe request [E05][E04].

**https://example.org/b (distinct Location URI, same origin): Invalidation PERMITTED (not required).**
RFC 9111 §4.4 changed the rule from RFC 7234's MUST [E03] to MAY: "A cache MAY invalidate other URIs … In particular, the URI(s) in the Location and Content-Location response header fields (if present) are candidates for invalidation." [E01]. Because both URIs share the origin https://example.org, the cross-origin prohibition does not apply [E01], so invalidation is permitted but not mandatory.

If https://example.org/b had a different origin than the target URI, invalidation would be PROHIBITED as a DoS safeguard [E01].

RFC 7234 §4.4 required invalidation of Location URIs [E03], but RFC 9111 is the current operative authority and relaxes this to a MAY [E01]; RFC 7234 is superseded and cannot substitute for missing current authority.

No evidence gap: all decisive rules are present in the opened evidence.

**Verified sources.** E05 RFC 9111 section 4.4 · E04 RFC 9111 section 4.4 · E03 RFC 7234 section 4.4 · E01 RFC 9111 section 4.4.

**Atlas then search.** **Operative Authority: RFC 9111 § 4.4** (obsoletes RFC 7234; current standard)

**https://example.org/a (request target) — REQUIRED invalidation**
RFC 9111 § 4.4 [E04] requires a cache to invalidate the target URI upon receiving a non-error status code (2xx/3xx [E02]) in response to an unsafe method. POST is unsafe; 200 is 2xx. The cache must remove or mark invalid all stored responses for /a, requiring mandatory revalidation before reuse [E02].

**https://example.org/b (Location URI, same origin) — PERMITTED (not required)**
RFC 9111 § 4.4 [E04] changed the RFC 7234 [E01] MUST to a MAY for Location/Content-Location URIs. Invalidation of /b is optional. Because example.org/b shares the same origin as the request target, it is not prohibited [E04][E03] — but it is no longer compelled. RFC 7234's mandatory rule [E01] is superseded and must not be applied as current authority.

**RFC 7234 vs RFC 9111 reconciliation:**
| URI | RFC 7234 | RFC 9111 (operative) |
|---|---|---|
| /a (request target) | MUST invalidate | MUST invalidate |
| /b (Location, same origin) | MUST invalidate | MAY invalidate |
| Location, cross-origin | MUST NOT | MUST NOT |

RFC 9111 is the later, governing standard. Its relaxation of the Location invalidation requirement from MUST to MAY reflects a deliberate policy change and controls.

**Unavailable evidence:** Neither RFC specifies the internal cache mechanism for "marking invalid" vs. removal (implementation-defined). If the 200 response carries no Location header, /b is simply not in play and only /a's mandatory invalidation applies.

**Verified sources.** E04 RFC 9111 section 4.4 · E02 RFC 7234 section 4.4 · E01 RFC 7234 section 4.4 · E03 RFC 7234 section 4.4.

#### G2/G2-role

**Search only.** Under RFC 9111 (operative authority, superseding RFC 7234):

1. https://example.org/b (target URI of the POST returning 200): invalidation is REQUIRED. RFC 9111 §4.4 [E04] states a cache MUST invalidate the target URI on a non-error response to an unsafe method. POST is unsafe [E06]; 200 is non-error. No exception applies.

2. http://example.org/a (URI in the Location header): invalidation is PROHIBITED. RFC 9111 §4.4 [E01] permits caches to invalidate Location URIs (MAY), but imposes a hard constraint: a cache MUST NOT do so if the origin of the URI to be invalidated differs from the origin of the target URI. Origin = scheme + host + port. Target origin: (https, example.org, 443). Location origin: (http, example.org, 80). The schemes differ, so the ports differ, so the origins are distinct. The MUST NOT prohibition applies.

Is the shared host sufficient? No. RFC 7234 §4.4 [E02] only checked the "host part," under which example.org == example.org would have permitted invalidation. RFC 9111 upgraded the test to full origin comparison [E01]. Since RFC 9111 is the operative authority, the identical hostname is insufficient — the scheme difference alone creates distinct origins and triggers the prohibition.

**Verified sources.** E04 RFC 9111 section 4.4 · E06 RFC 9111 section 4.4 · E01 RFC 9111 section 4.4 · E02 RFC 7234 section 4.4.

**Atlas then search.** **Operative authority:** RFC 9111 (E02) supersedes RFC 7234 (E03) for this snapshot.

---

**URI Classification**

| URI | Role | Classification | Basis |
|-----|------|---------------|-------|
| `https://example.org/b` | Effective request URI (target) | **Required** | RFC 9111 §4.4 mandates invalidation of the target URI on a non-error response to an unsafe method (POST). |
| `http://example.org/a` | Location response header | **Prohibited** | RFC 9111 §4.4 (E02): "a cache MUST NOT trigger an invalidation… if the **origin** of the URI to be invalidated differs from that of the target URI." |

---

**Origin Analysis — Is shared host sufficient?**

No. RFC 9110 §4.3.1 (E04) defines origin as the **triple of scheme, host, and port**:

- Target URI origin: `(https, example.org, 443)`
- Location URI origin: `(http, example.org, 80)`

The scheme differs (`https` vs `http`) and the default port differs (`443` vs `80`). Although the host `example.org` is identical, the origins are **distinct** under the RFC 9110 definition. A shared hostname alone is insufficient.

**Note on RFC 7234 divergence:** RFC 7234 §4.4 (E03) used a narrower "host part" comparison [E01], which would have made same-host sufficient. RFC 9111 tightened this to full origin comparison [E02], closing the cross-scheme invalidation vector. The RFC 9111 rule governs here.

**Conclusion:** The cache MUST invalidate `https://example.org/b`, MUST NOT invalidate `http://example.org/a` (cross-origin prohibition), and the shared host is not sufficient to permit invalidation of the Location URI.

**Verified sources.** E01 RFC 7234 section 4.4 · E02 RFC 9111 section 4.4.

#### G3

**Search only.** **Operative Authority: RFC 9111** (supersedes RFC 7234; both are in evidence, but RFC 9111 is current)

### POST returning 200 OK — Cache Invalidation Requirements

**`https://example.org/a` (target URI) → REQUIRED (MUST invalidate)**
A cache MUST invalidate the target URI upon receiving a non-error status code in response to an unsafe method [E05]. POST is unsafe [E04]; 200 OK is non-error. No discretion exists.

**`https://example.org/b` (distinct Location URI, same origin) → PERMITTED (MAY invalidate)**
Under RFC 9111, URIs in Location/Content-Location response header fields are candidates for invalidation, but the cache MAY (not MUST) invalidate them [E01]. This is a deliberate relaxation from RFC 7234, which imposed a MUST for such URIs [E02][E03]. Since both URIs share the origin `example.org`, invalidation is permitted; if the origins differed, invalidation would be PROHIBITED (MUST NOT) [E01].

| URI | Role | Classification |
|-----|------|---------------|
| https://example.org/a | Target URI | Required (MUST) [E05] |
| https://example.org/b | Location header, same origin | Permitted (MAY) [E01] |
| Any cross-origin Location URI | Cross-origin | Prohibited (MUST NOT) [E01] |

**Unavailable evidence:** No evidence establishes whether the actual POST response includes a `Location: https://example.org/b` header. The MAY permission for /b is contingent on its presence in Location or Content-Location; absent that header, RFC 9111 provides no basis to invalidate /b at all.

**Verified sources.** E05 RFC 9111 section 4.4 · E04 RFC 9111 section 4.4 · E01 RFC 9111 section 4.4 · E02 RFC 7234 section 4.4 · E03 RFC 7234 section 4.4.

**Atlas then search.** Under the operative authority RFC 9111 §4.4 [E04] (which supersedes RFC 7234):

**https://example.org/a (request target):** REQUIRED invalidation. A cache MUST invalidate the effective request URI when it receives a non-error response (200) to an unsafe method (POST) [E04].

**https://example.org/b (distinct Location, same origin):** PERMITTED (MAY) invalidation, not required. RFC 9111 §4.4[E04] designates Location/Content-Location URIs as "candidates for invalidation" under permissive MAY language. Because /b shares the same origin as /a (example.org), the cross-origin prohibition does not block it [E04], but invalidation is discretionary.

**Key reconciliation — RFC 7234 vs RFC 9111:** RFC 7234 §4.4 [E01] required (MUST) invalidation of Location-header URIs on the same host. RFC 9111 §4.4 [E04] deliberately relaxed this to MAY. RFC 9111 is the operative authority; applying RFC 7234's stricter rule would be applying superseded authority.

**Unavailable evidence:** Whether /b actually has a stored cache entry (without one, invalidation is moot in practice). No evidence addresses behavior if the same URI appeared in Content-Location instead of Location, though RFC 9111 treats both identically as candidates under the same MAY rule.

**Verified sources.** E04 RFC 9111 section 4.4 · E01 RFC 7234 section 4.4.

#### G4

**Search only.** **Operative authority:** RFC 7234 §4.4 (June 2014) [E04][E02][E01][E06], superseded by RFC 9111 but the cited §4.4 text is reproduced from RFC 7234; RFC 9111 carries the same rules. RFC 9110 §9.3.3 governs cacheability [E03].

---

**`https://example.org/a` (effective request URI) — REQUIRED invalidation**
RFC 7234 §4.4: "A cache MUST invalidate the effective Request URI … when a non-error status code is received in response to an unsafe request method." [E02] POST is unsafe [E04]; HTTP 200 is non-error. Invalidation of the stored response for /a is mandatory.

---

**`https://example.org/b` (distinct Location URI, same host) — REQUIRED invalidation (conditional on header presence)**
The same §4.4 rule extends the MUST-invalidate obligation to URIs appearing in `Location` and `Content-Location` response header fields [E02]. Because both URIs share the host `example.org`, the cross-host prohibition ("a cache MUST NOT invalidate a URI from a Location … header field if the host part … differs from the host part in the effective request URI" [E01]) does not apply. Invalidation is therefore required.

If the host differed (e.g., `https://other.org/b`), invalidation would be **prohibited** [E01].

---

**Unavailable evidence / gap:** The actual response headers for the POST 200 are not in the snapshot. If `Location: https://example.org/b` was absent from the response, §4.4's extension to /b is never triggered and no obligation (required or prohibited) attaches to it. The classification above assumes the Location header was present with that value.

**Cacheability note (distinct issue):** A POST 200 response is only storable as a new cache entry if it includes explicit freshness information and a `Content-Location` matching the POST target [E03]; that is separate from the invalidation rules above.

**Verified sources.** E04 RFC 7234 section 4.4 · E02 RFC 7234 section 4.4 · E01 RFC 7234 section 4.4 · E06 RFC 7234 section 4.4 · E03 RFC 9110 section 9.3.3.

**Atlas then search.** **Cache Invalidation After POST 200 — RFC 7234 §4.4**

**https://example.org/a (effective Request URI / request target)**
- Invalidation: **REQUIRED**
- POST is unsafe. A cache MUST invalidate the effective Request URI on receipt of a non-error status code in response to an unsafe method [E01]. 200 OK is a 2xx "non-error response" [E03].

**https://example.org/b (distinct URI in Location or Content-Location header)**
- Invalidation: **REQUIRED** (same-host condition satisfied)
- The cache MUST also invalidate URIs listed in Location and Content-Location response header fields upon a non-error response to an unsafe request [E01]. The mandatory exception: a cache MUST NOT invalidate such a URI if its host differs from the effective request URI's host [E04]. Since both URIs share host `example.org`, that prohibition does not apply and invalidation is required. Had `b` been on a different host, invalidation would be **prohibited** [E04].

**Definition of "invalidate"**
Remove all stored responses for the URI, or mark them invalid requiring mandatory revalidation before use [E03].

**Unavailable evidence**
The snapshot covers only RFC 7234 §4.4. RFC 9111 (June 2022) obsoletes RFC 7234; whether it alters these rules cannot be verified from the opened evidence. All conclusions above rest solely on RFC 7234 as the operative authority in this snapshot.

**Verified sources.** E01 RFC 7234 section 4.4 · E03 RFC 7234 section 4.4 · E04 RFC 7234 section 4.4.

#### G4a

**Search only.** After a POST to https://example.org/a returns 200, RFC 7234 §4.4 (the operative snapshot authority) governs as follows:

**https://example.org/a (effective request URI)**
Invalidation: REQUIRED.
[E02]: "A cache MUST invalidate the effective Request URI … when a non-error status code is received in response to an unsafe request method." POST is unsafe; 200 is non-error (2xx) [E06]. No exception applies.

**https://example.org/b (distinct Location URI, same host)**
Invalidation: REQUIRED — conditional on the header being present.
[E02] also mandates invalidation of "the URI(s) in the Location and Content-Location response header fields (if present)." [E01] prohibits invalidation only when "the host part of that URI differs from the host part in the effective request URI." Since both URIs share host `example.org`, the prohibition does not apply and invalidation is required if `Location: https://example.org/b` appears in the response.

**If the hosts differed (e.g., Location pointed to https://other.org/b):**
Invalidation: PROHIBITED [E01] — an anti-DoS rule.

**Unavailable evidence:**
Whether `https://example.org/b` was actually present in the Location (or Content-Location) header of this response is a runtime fact not supplied in the evidence. The mandatory invalidation of /b is contingent on that header's presence [E02]. Additionally, RFC 9110 §9.3.3 [E03][E04] addresses POST response cacheability (permitted only with explicit freshness + matching Content-Location) but does not alter the invalidation obligations above.

**Verified sources.** E02 RFC 7234 section 4.4 · E06 RFC 7234 section 4.4 · E01 RFC 7234 section 4.4 · E03 RFC 9110 section 9.3.3 · E04 RFC 9110 section 9.3.3.

**Atlas then search.** Under RFC 7234 §4.4 (the operative authority in this snapshot):

**https://example.org/a (effective request URI):** Invalidation REQUIRED. A cache MUST invalidate the effective request URI when it receives a non-error status code (2xx/3xx) in response to an unsafe method such as POST [E01][E04].

**https://example.org/b (distinct Location/Content-Location URI, same host):** Invalidation REQUIRED. A cache MUST also invalidate URIs found in Location and Content-Location response header fields upon a non-error response to an unsafe request [E01]. The cross-host prohibition in [E02] — which bars invalidation when the host of the Location URI differs from the host of the effective request URI — does NOT apply here because both URIs share the host "example.org." Therefore invalidation of https://example.org/b is mandatory, not merely permitted.

"Invalidate" means the cache must either remove all stored responses for that URI or mark them invalid and require mandatory revalidation before they can be served [E04].

**Unavailable evidence / gap:** Whether https://example.org/b actually appeared in a Location or Content-Location response header is assumed per the question framing; if it did not appear in either header, the [E01] mandate for /b would not be triggered. Additionally, RFC 9111 (2022) supersedes RFC 7234 but is not part of this snapshot; this answer is confined to RFC 7234 §4.4 as pinned.

**Verified sources.** E01 RFC 7234 section 4.4 · E04 RFC 7234 section 4.4 · E02 RFC 7234 section 4.4.

#### G5

**Search only.** Under RFC 9111 (operative authority, superseding RFC 7234):

1. https://example.org/a (request target): REQUIRED invalidation. A cache MUST invalidate the target URI upon receiving a non-error status (200) in response to an unsafe method (POST) [E05][E04].

2. https://example.org/b (Location URI, same origin): PERMITTED invalidation. A cache MAY invalidate URIs in Location/Content-Location header fields under the same conditions [E01]. Since both URIs share the origin https://example.org, the cross-origin prohibition does not apply [E01], so invalidation is allowed but not mandatory.

RFC 7234 divergence: RFC 7234 §4.4 made Location/Content-Location invalidation mandatory (MUST) [E03], but RFC 9111 §4.4 relaxes this to MAY [E01]. RFC 9111 is the current operative authority.

Unavailable evidence: Whether the cache actually holds a stored response for /b, and confirmation that Location: https://example.org/b was present in the 200 response — both are preconditions assumed but not proven by the opened evidence.

**Verified sources.** E05 RFC 9111 section 4.4 · E04 RFC 9111 section 4.4 · E01 RFC 9111 section 4.4 · E03 RFC 7234 section 4.4.

**Atlas then search.** Under RFC 9111 (the operative authority, which supersedes RFC 7234):

1. https://example.org/a (request target) — REQUIRED invalidation. A cache MUST invalidate the target URI upon receiving a non-error status (200) in response to an unsafe method such as POST [E04].

2. https://example.org/b (distinct Location URI, same origin) — PERMITTED (not required) invalidation. A cache MAY invalidate URIs in Location/Content-Location response header fields [E02]. Because https://example.org/b shares the same origin as the target URI, the MUST NOT cross-origin prohibition [E02] does not apply, so invalidation is permitted but not mandatory.

RFC 7234 distinction (superseded): RFC 7234 §4.4 imposed a MUST invalidate on Location/Content-Location URIs [E01], subject only to a host-part match [E03]. RFC 9111 relaxed this to MAY and tightened the guard to a full origin check [E02]. RFC 7234 is superseded and its mandatory rule is no longer operative.

Unavailable evidence: Whether the actual POST response includes a Location: https://example.org/b header is a factual gap not resolvable from the RFC text alone — without that header being present, the MAY permission for /b has no trigger. No evidence addresses Vary-keyed stored responses or implementation-specific behavior beyond the RFC mandate.

**Verified sources.** E04 RFC 9111 section 4.4 · E02 RFC 9111 section 4.4 · E01 RFC 7234 section 4.4 · E03 RFC 7234 section 4.4.

#### G6

**Search only.** **RFC 9111 §4.4 — Cache Invalidation After POST 200**

**https://example.org/a (the request target)**
- **Classification: REQUIRED invalidation**
- A cache MUST invalidate the target URI when it receives a non-error status code in response to an unsafe request method [E02]. POST is an unsafe method [E03]. A 200 is a non-error status. Therefore, the stored response for `https://example.org/a` must be invalidated — no discretion permitted.

**https://example.org/b (a distinct Location header URI)**
- **Classification: PERMITTED (but not required) invalidation, subject to a same-origin constraint**
- A cache MAY invalidate URIs found in `Location` and `Content-Location` response header fields when a non-error status code is received for an unsafe request [E01]. This is discretionary ("MAY"), not mandatory.
- However, there is a hard prohibition embedded in that permission: the cache MUST NOT invalidate `https://example.org/b` if its origin differs from that of the target URI `https://example.org/a` [E01]. Both URIs share the origin `https://example.org`, so the cross-origin prohibition does not apply here, and invalidation is **permitted**.

**Summary Table**

| URI | Invalidation | Basis |
|-----|-------------|-------|
| `https://example.org/a` (target) | **Required** | RFC 9111 §4.4 MUST [E02][E03] |
| `https://example.org/b` (Location, same origin) | **Permitted** | RFC 9111 §4.4 MAY [E01] |

**Unavailable evidence:** The evidence does not specify whether `https://example.org/b` was actually present in a `Location` or `Content-Location` header of the specific 200 response — that is a factual precondition for the MAY permission to even arise. If neither header is present, no authority in the opened evidence permits or requires invalidation of `/b`.

**Verified sources.** E02 RFC 9111 section 4.4 · E03 RFC 9111 section 4.4 · E01 RFC 9111 section 4.4.

**Atlas then search.** Under RFC 9111 §4.4 (the operative HTTP caching authority in this snapshot):

**https://example.org/a (request target) → Invalidation REQUIRED**
A cache MUST invalidate the target URI when it receives a non-error status code in response to an unsafe request method [E02]. POST is unsafe; 200 is non-error. No discretion exists.

**https://example.org/b (distinct Location URI, same origin) → Invalidation PERMITTED**
A cache MAY invalidate URIs found in the Location (or Content-Location) response header fields [E01]. However, it MUST NOT do so if the origin of the candidate URI differs from the origin of the target URI [E01]. Here both URIs share scheme=https, host=example.org, port=443 (default) [E04], so the same-origin constraint is satisfied and invalidation is permitted but not required.

Summary:
- https://example.org/a: REQUIRED (MUST invalidate) [E02]
- https://example.org/b: PERMITTED (MAY invalidate, same-origin constraint satisfied) [E01]

Unavailable evidence: Whether a Location header was actually present in the 200 response, any Cache-Control directives on the stored entries, and whether a stored response existed at all — none of these alter the normative classification but would affect practical cache behavior. RFC 9111 §4.4 does not address cache invalidation for URIs discovered outside Location/Content-Location headers beyond noting other mechanisms exist.

**Verified sources.** E02 RFC 9111 section 4.4 · E01 RFC 9111 section 4.4 · E04 RFC 9110 section 4.3.1.

#### G7

**Search only.** **Cache Invalidation After POST 200 — RFC 9111 §4.4**

**https://example.org/a (POST target URI) → Invalidation: REQUIRED**
A cache MUST invalidate the target URI upon receiving a non-error status code in response to an unsafe request method [E02]. POST is an unsafe method [E03], and 200 OK is a non-error status, so invalidation of /a is mandatory.

**https://example.org/b (distinct Location URI, same origin) → Invalidation: PERMITTED (not required)**
A cache MAY invalidate URIs listed in Location or Content-Location header fields under the same conditions [E01]. This is discretionary. The only hard limit is that a cache MUST NOT invalidate a URI whose origin differs from the target URI's origin [E01]. Since both https://example.org/a and https://example.org/b share the origin https://example.org, that prohibition does not apply, and invalidating /b is permitted but not required.

**Storability of the POST 200 response itself:** Only permitted if the response includes explicit freshness information and a Content-Location matching the POST target URI [E05][E06]. This does not affect the invalidation obligations above.

**Unavailable evidence:** The evidence does not specify whether https://example.org/b appeared in Location vs. Content-Location, nor whether the response carried freshness directives. These facts govern storability of the POST response but do not change the invalidation classification.

**Verified sources.** E02 RFC 9111 section 4.4 · E03 RFC 9111 section 4.4 · E01 RFC 9111 section 4.4 · E05 RFC 9110 section 9.3.3 · E06 RFC 9111 section 2.

**Atlas then search.** Under RFC 9111 §4.4 (the operative HTTP caching authority):

**https://example.org/a (request target) → REQUIRED (MUST invalidate)**
A cache MUST invalidate the target URI upon receiving a non-error status code (200 qualifies [E04]) in response to an unsafe method such as POST [E01]. "Invalidate" means removing all stored responses or marking them invalid pending mandatory revalidation [E03].

**https://example.org/b (distinct Location URI, same origin) → PERMITTED (MAY invalidate)**
A cache MAY invalidate URIs in Location/Content-Location response header fields when they appear after an unsafe-method success [E02]. This is discretionary, not mandatory. However, invalidation is PROHIBITED if the origin of the candidate URI differs from that of the request target [E02]. Since both URIs share origin https://example.org, the same-origin gate is satisfied and invalidation remains permitted.

**Summary table:**
| URI | Classification | Basis |
|-----|---------------|-------|
| https://example.org/a (target) | Required | MUST — E01, E03 |
| https://example.org/b (Location, same origin) | Permitted | MAY — E02 |
| https://other.org/x (different origin) | Prohibited | MUST NOT — E02 |

**Unavailable evidence:** Whether Location: https://example.org/b was actually present in the POST 200 response is not established by the evidence—its presence is a factual prerequisite for the MAY permission to be operative. No RFC 9111 text addresses Vary-keyed stored responses or conditional invalidation via cache-control directives in this scenario; those questions remain open on this record.

**Verified sources.** E04 RFC 9111 section 4.4 · E01 RFC 9111 section 4.4 · E03 RFC 9111 section 4.4 · E02 RFC 9111 section 4.4.

#### G8

**Search only.** **Operative authority: RFC 9111 §4.4** (supersedes RFC 7234; both are in evidence, but RFC 9111 is current)

---

**https://example.org/a — the request target**
**Classification: REQUIRED invalidation**

After a POST (an unsafe method) returns a non-error status (200), a cache MUST invalidate the target URI [E01]. This is a hard obligation with no exceptions for same-origin or cross-origin — the target URI is always mandatory.

---

**https://example.org/b — a distinct URI in the Location (or Content-Location) header**
**Classification: PERMITTED, subject to a same-origin constraint**

A cache MAY invalidate other URIs referenced in `Location` or `Content-Location` response headers [E02]. However, there is a hard prohibition built into that permission: the cache MUST NOT invalidate https://example.org/b if its origin differs from that of the target URI [E02]. Because both URIs share the same origin (https://example.org), invalidation of /b is **permitted but not required**.

---

**RFC 7234 comparison (superseded):**
RFC 7234 §4.4 made invalidation of `Location`/`Content-Location` URIs **mandatory** (not merely permitted) for unsafe methods [E03], subject to a host-part cross-origin prohibition [E04]. RFC 9111 relaxed this to a MAY [E02], so under current authority the obligation is weaker.

---

**Unavailable evidence:**
No evidence in this snapshot addresses whether the specific stored response for /b exists, whether the response actually included a `Location: https://example.org/b` header, or any `Cache-Control` directives that might independently govern revalidation. Those facts would affect practical treatment but not the legal classification above.

**Verified sources.** E01 RFC 9111 section 4.4 · E02 RFC 9111 section 4.4 · E03 RFC 7234 section 4.4 · E04 RFC 7234 section 4.4.

**Atlas then search.** **Operative Authority:** RFC 9111 §4.4 (supersedes RFC 7234; RFC 9111 is current).

**https://example.org/a (request target) → REQUIRED invalidation**
RFC 9111 §4.4 mandates: "A cache MUST invalidate the target URI … when it receives a non-error status code in response to an unsafe request method" [E01]. POST is unsafe; HTTP 200 is non-error → stored response for /a MUST be invalidated.

**https://example.org/b (distinct Location URI, same origin) → PERMITTED (not required)**
RFC 9111 §4.4 states: "A cache MAY invalidate other URIs … the URI(s) in the Location and Content-Location response header fields … are candidates for invalidation" [E04]. Since example.org/b shares the same origin as the target, the cross-origin prohibition does not block invalidation [E04], but it is discretionary.

**RFC 7234 contrast (superseded):** RFC 7234 §4.4 made Location/Content-Location invalidation MANDATORY ("MUST invalidate … as well as the URI(s) in the Location and Content-Location response header fields") [E03]. RFC 9111 relaxed this to MAY [E04]. The RFC 7234 rule is superseded and must not be applied.

**Unavailable evidence:** The opened evidence does not confirm whether the POST response actually carries a Location: https://example.org/b header. If the header is absent, /b is not a candidate at all under RFC 9111 §4.4 [E04]. This factual gap cannot be resolved from the evidence.

**Verified sources.** E01 RFC 9111 section 4.4 · E04 RFC 9111 section 4.4 · E03 RFC 7234 section 4.4.

</details>

## Failures and limits

- The previous GPU job exited rc=1 at 430.2 seconds before a task ran. Local OpenCode timed out and then returned malformed JSON. The new run grades only after generation. [Prior queue log](<C:/Users/devan/lsr_atlas_data/e2e0/owner-scored-gemma-live-20261201/queue.log>)
- The first cluster run had one missing-label error and one oversize map. Per-region required fields and compact rendering repaired the two failures. [Pilot receipt](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-map-20261201/stage0/graded.json>)
- The main Stage 0 generation took 181.5 seconds of queue wall and active time. Recovery reused thirteen results and replayed three byte-identical writer reply sets. Its queue timing covers the replay. Writer totals cover the original generations. [Original generation receipt](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-20261201/stage0/result.json>)
- Rebatching the same thirteen Stage 0 answers left seven grounded scores unchanged. The other six shifted by one point. The table uses the independent full-stage shuffle.
- Stage 0 kept 2 overlength answers, expanded valid shorthand in 1, and recorded 0 unresolved citation tags.
- RFC revision has 22 saved answers and 0 available Hydrogen grades.
- Full ICICI is running with 16 individual episode receipts. [Queue log](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-final-20261201/icici.queue.log>)
- Each latent call scores the complete approved bank and summarizes the top 64 rows. The counts and absence statements describe that sample. Compact maps abbreviate dates and titles. The trace retains the original envelope fields. A document-level ICICI hit can miss the decisive clause.
- Peer evidence through 51e76524 supported raw isolated retrieval and separate source custody. The native relation readers at 16ddeec8 reached 0/13. Occurrence repair at aca6c81c reached an optimistic 8/13 under fixed semantic scores. [Issue #6](https://github.com/dl1683/Latent-Space-Reasoning/issues/6)

## Grade spot-read

- **Stage 0, diary incident, Atlas, 9/10.** The 23:55 diary pointer in the second map appeared in the subsequent search. The first follow-up delivered E02 and E03, both of which contain the canonical incident ID. The answer's successful-cutover claim goes beyond E06, which reports progress at 80 percent. The score reflects a grounded main result and one material overstatement.
- **Stage 0, RTGS, Atlas, 3/10.** The maps explicitly called the notification withdrawn. The nine exact opens omitted the withdrawal notice, and the answer called the circular current. Search-only E12 contains the withdrawal dates. Hydrogen's criticism matches the exact record.

## Reproduction

Protocol SHA-256 b9e70a3ced6bc2df9c847fce860016ed1d7c250ab50364f840a6c1518053d50b. [Frozen files and inputs](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-final-20261201/FREEZE.json>).
