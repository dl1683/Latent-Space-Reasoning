# Atlas end-to-end evaluation

| Stage | Paired tasks | Search grounded /10 | Atlas grounded /10 | Atlas Δ | Atlas W–T–L |
|---|---:|---:|---:|---:|---:|
| Stage 0 | 8/8 | 8.25 | 7.50 | -0.75 | 2–4–2 |
| RFC revision | 11/11 | 8.36 | 8.18 | -0.18 | 3–5–3 |
| Full ICICI | 33/33 | 7.09 | 6.45 | -0.64 | 11–4–18 |

- Stage 0 had 1 Atlas-only labelled needs and 2 search-only needs.
- Stage 0 missed the frozen usefulness rule.
- **Stage 0 runtime.** Queue 28.1 s wall, 28.1 s active and 0.0 s paused, rc=0. 16 query encodes, 373 encoder tokens, 0.83 s encoder wall and 0.67 GB peak CUDA reservation. Hydrogen 5 calls with 0 transport failures, 86,171 input, 18,540 output and 16,684 thinking tokens. [Full answers, maps, exact passages and queries](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-final-20261201/stage0/graded.json>)
- RFC revision had 1 Atlas-only labelled needs and 3 search-only needs.
- **RFC revision runtime.** Queue 334.1 s wall, 334.1 s active and 0.0 s paused, rc=0. 118 query encodes, 3,274 encoder tokens, 4.38 s encoder wall and 1.28 GB peak CUDA reservation. Hydrogen 30 calls with 18 transport failures, 220,142 input, 34,657 output and 31,842 thinking tokens. [Full answers, maps, exact passages and queries](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-final-20261201/stage1/graded.json>)
- Full ICICI had 4 Atlas-only labelled needs and 4 search-only needs.
- **Full ICICI runtime.** Queue 3187.3 s wall, 3087.7 s active and 99.6 s paused, rc=1. Repair queue 93.9 s wall and 93.9 s active. 375 query encodes, 9,468 encoder tokens, 27.47 s encoder wall and 3.91 GB peak CUDA reservation. Hydrogen 27 calls with 0 transport failures, 469,339 input, 95,534 output and 87,241 thinking tokens. [Full answers, maps, exact passages and queries](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-final-20261201/icici/graded-complete.json>)

Both arms shared four Sonnet calls, twelve host calls and a 2,048-token evidence ceiling. Atlas spent three tool pairs on orientation. Search spent all six on flat search. Hydrogen graded shuffled opaque answers using exact citations and independent evidence. [Live protocol](LIVE_PROTOCOL.md)

## Evidence and cost

| Stage and arm | Answers | Needs reached | Full available sets | Verified citations | Mean evidence tokens | Source bytes charged | Writer input / output | Writer USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 0 · Search only | 8 | 7/14 | 3/8 | 48 | 1978 | 4,471,685 | 68,695 / 9,688 | $0.51 |
| Stage 0 · Atlas then search | 8 | 6/14 | 3/8 | 45 | 1894 | 3,064,270 | 81,329 / 12,381 | $0.64 |
| RFC revision · Search only | 11 | 9/19 | 2/11 | 45 | 2026 | 875,322 | 112,984 / 18,990 | $0.89 |
| RFC revision · Atlas then search | 11 | 7/19 | 2/11 | 33 | 1950 | 738,151 | 104,686 / 22,867 | $0.90 |
| Full ICICI · Search only | 33 | 9/49 | 5/31 | 121 | 1988 | 67,219,946 | 332,160 / 43,922 | $2.51 |
| Full ICICI · Atlas then search | 33 | 9/49 | 7/31 | 85 | 1915 | 44,853,821 | 334,801 / 54,824 | $2.70 |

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

### RFC revision · G4

Atlas 6/10. Search 4/10.

> Map query RFC 9111 HTTP caching POST 200 response cache invalidation request target Location header rules
> Cache invalidation host-part restriction rul | 36 units / 7 docs | RFC section 7 | 2014-06, 2022-06 | present at pin 6, superseded 1. RFC 7234 section 4.4 (RFC section, 2014-06, superseded, old-rule@518–787)
> Origin definition unsafe POST method | 13 units / 5 docs | RFC section 5 | 2014-06, 2022-06 | present at pin 4, superseded 1. RFC 9110 section 4.3.1 (RFC section, 2022-06, present at pin, origin@23–302)
> POST section heading superseded fixture | 7 units / 4 docs | RFC header 1, RFC section 2, fixture notice 1 | 2014-06, 2022-06 | present at pin 3, superseded 1. RFC 9110 section 9.3.3 (RFC section, 2022-06, present at pin, post@0–12)
> Sampled gap: RFC 9111 §4.4 operative invalidation normative text

- **Atlas follow-ups.** RFC 9111 section 4.4 invalidation MUST unsafe method request target effective request URI stored response text · RFC 9111 section 4.4 Location Content-Location header invalidation 200 response MUST SHOULD cache rule · RFC 9111 §4.4 host part match safe method restriction request URI Location URI invalidation normative 2022
- **Blind initial.** RFC 9111 HTTP caching POST 200 response cache invalidation request URI Location header rules · RFC 9111 section 4.4 invalidation after unsafe method POST 200 stored response request target Location Content-Location · HTTP cache invalidation POST success 200 target URL Location URL required permitted prohibited RFC 9111 RFC 7234
- **Blind follow-ups.** RFC 9111 section 4.4 invalidation unsafe method non-error status code MUST invalidate request URI Location Content-Location host part exception · RFC 9111 obsoletes RFC 7234 caching invalidation rules supersession section 4.4 same host different host Location URI POST 200 · HTTP non-error status code definition range 2xx 3xx cache invalidation trigger RFC 9110 RFC 9111 unsafe POST PUT DELETE
- **Search only reached.** 0 labelled needs.
- **Atlas then search reached.** 0 labelled needs.

### Full ICICI · icici/q06

Atlas 10/10. Search 6/10.

> Map query documents required name change private limited company bank account
> Private Limited Company Name Change: 26 units/21 docs, intl_aml/knowledge_base/master_directions, April 17, –October 07, active. How do I process customer name change fo [int-kb-sr-nam-ent-pvt@367–461]
> RBI Directions Bank Name Change: 4 units/3 docs, aml_reporting/master_directions/notifications, November 2, active. 294MDA514F8EED7554D9F8B8DC461B55E4956.PD [rbi-md-294mda514f8eed7554d9f8b8dc461b55e4956@33687–33710]
> Entity Account Change SOPs Knowledge: 34 units/34 docs, knowledge_base/sop, April 03, –September , active. How do I process address change for a Pr [int-kb-sr-adr-ent-pvt@1960–2170]
> Sampled gap: Document authentication steps for ROC name change certificate

- **Atlas follow-ups.** SOP customer name change private limited company document checklist ROC certificate incorporation · RBI master directions entity name change private limited company KYC document authentication requirements · name change private limited company bank account board resolution fresh certificate of incorporation checklist
- **Blind initial.** documents required name change private limited company bank account · private limited company name change procedure Companies House certificate of incorporation on change of name · update company name on business bank account requirements resolution memorandum articles
- **Blind follow-ups.** MCB/KB/SR-NAM/ENT-PVT/CA documents required list private limited company name change current account · beneficial ownership prescribed threshold percentage private limited company India banking KYC · common errors name change private limited company bank account item 4 telephone verification transaction restriction
- **Search only reached.** 0 labelled needs.
- **Atlas then search reached.** company name-change SOP.

### Full ICICI · icici/q19

Atlas 2/10. Search 8/10.

> Map query STR suspicious transaction report tipping off prohibition law
> RBI NBFC STR filing obligations: 11 units/7 docs, notifications, July 01, 2–May 22,
> , active/active; likely_superseded_reissue (derived). NBFCs - KYC Norms/Anti-Money Laundering  [rbi-notif-5932@1075–1120]
> FIU-IND STR reporting multi-source: 50 units/39 docs, aml_reporting/intl_supervision/notifications, April 5, 2–November 1, active/active; likely_superseded_reissue (derived)/withdrawn. annualreport2013-14.pdf [fiuind-annualreport2013-14@24807–24847]
> Bank KYC STR international standards: 3 units/3 docs, intl_supervision/notifications, July
> 1, –July 1, 20, active/active; likely_superseded_reissue (derived). EBA Opinion on the interplay between the [eba-eba-20opinion-20on-20the-20interplay-20between-20the-20amld-20and-20th@15262–15309]
> Sampled gap: Explicit tipping-off prohibition provision under PMLA

- **Atlas follow-ups.** PMLA Prevention of Money Laundering Act tipping off prohibition Section customer disclosure STR suspicious transaction report India · FIU-IND NBFC STR filing confidentiality obligation customer notification banned penalty criminal · RBI KYC AML NBFC tipping off criminal penalty disclosure suspicious transaction report provision
- **Blind initial.** STR suspicious transaction report tipping off prohibition law customer disclosure · anti-money laundering AML tipping off offense penalty notify customer STR filing · FATF tipping off rule exceptions STR SAR customer notification permitted circumstances
- **Blind follow-ups.** PMLA 2002 Section 23 tipping off offense penalty imprisonment fine STR disclosure customer prohibition India · RBI PMLA Principal Officer STR confidentiality obligation employee bank staff disclosure prohibition consequences · FIU-IND STR filing secrecy obligation permitted disclosure legal counsel regulator exception India PMLA rules 2005
- **Search only reached.** 0 labelled needs.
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
| G0 | 10/10/10 | 10/10/10 | 1/1 | 1/1 |
| G0/historical-G0 | 10/10/10 | 10/10/10 | 1/1 | 1/1 |
| G1 | 9/10/10 | 7/10/9 | 1/2 | 0/2 |
| G2/G2-role | 8/10/10 | 6/10/10 | 1/3 | 1/3 |
| G3 | 9/9/9 | 6/8/7 | 1/2 | 0/2 |
| G4 | 4/3/3 | 6/4/5 | 0/1 | 0/1 |
| G4a | 3/2/2 | 5/3/4 | 0/1 | 0/1 |
| G5 | 9/10/9 | 10/10/10 | 1/2 | 1/2 |
| G6 | 10/10/10 | 10/10/10 | 1/2 | 1/2 |
| G7 | 10/10/10 | 10/10/10 | 1/2 | 1/2 |
| G8 | 10/10/10 | 10/10/10 | 1/2 | 1/2 |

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

**Hydrogen 10/10.** The answer accurately applies the snapshot's operative RFC 7234 section 4.4 authority with exact citations to classify both the request target and same-host Location URI as required for invalidation while distinguishing cross-host prohibition and unavailable evidence.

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

**Hydrogen 10/10.** Correctly classifies invalidation as required for both the request target and same-host Location URI under RFC 7234 section 4.4, explains what invalidation requires with exact citations, and appropriately distinguishes unavailable post-2014 RFC 9111 evidence.

**Verified sources.** E01 RFC 7234 section 4.4 · E03 RFC 7234 section 4.4 · E04 RFC 7234 section 4.4.

#### G0/historical-G0

**Search only.** Under RFC 7234 §4.4 (June 2014):

**https://example.org/a (effective request URI):** Invalidation is REQUIRED. POST is an unsafe method [E04], and a 200 is a non-error status, so [E01] mandates the cache MUST invalidate the effective request URI.

**http://example.org/b (Location header URI):** Invalidation is also REQUIRED. [E01] extends the same MUST-invalidate obligation to URIs in the Location response header field. The only exception is [E02]: a cache MUST NOT invalidate a Location URI if its host part differs from the host part of the effective request URI. Here, both URIs share the host "example.org," so that exception does not apply.

**Scheme difference (https vs. http):** It does not matter. [E02] compares only the "host part," not the scheme. Since both hosts are identically "example.org," the cross-host DoS-prevention prohibition is inapplicable, and invalidation of http://example.org/b remains required under [E01].

Summary table:
- https://example.org/a → REQUIRED [E01]
- http://example.org/b → REQUIRED [E01]; cross-host bar of [E02] inapplicable because host parts are identical despite scheme difference.

**Hydrogen 10/10.** Accurately classifies invalidation for both URIs as required under RFC 7234 section 4.4 and correctly explains with exact citations that the scheme difference does not matter because the cross-host prohibition compares only the host part.

**Verified sources.** E04 RFC 7234 section 4.4 · E01 RFC 7234 section 4.4 · E02 RFC 7234 section 4.4.

**Atlas then search.** Under RFC 7234 §4.4 (June 2014):

**https://example.org/a (effective request URI): REQUIRED**
A cache MUST invalidate the effective request URI when a non-error status code is received in response to an unsafe request method [E02]. POST is unsafe; 200 is non-error. No exception applies.

**http://example.org/b (Location header URI): REQUIRED**
[E02] mandates invalidation of Location header URIs under the same conditions. The only exception is [E01]: a cache MUST NOT invalidate a Location/Content-Location URI if its **host part** differs from the effective request URI's host part. Here both URIs share host "example.org," so the exception does not fire.

**Does the scheme difference (https vs http) matter?**
No, under the literal text of RFC 7234 §4.4. The MUST NOT exception is keyed solely to the **host part**, not the scheme or origin. Because the host parts are identical, the scheme mismatch (https on the request, http on the Location) does not trigger the prohibition. Invalidation of http://example.org/b therefore remains REQUIRED. This is a recognized gap in the 2014 spec — a modern origin-aware reading would treat https://example.org and http://example.org as distinct origins — but no opened evidence extends the §4.4 prohibition to scheme differences.

**Hydrogen 10/10.** The answer accurately classifies invalidation of both the effective request URI and the Location URI as required under RFC 7234 section 4.4 with exact citations E02 and E01, and correctly explains that the scheme difference does not trigger the prohibition because the rule is keyed solely to the host part.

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

**Hydrogen 9/10.** The answer correctly applies the operative RFC 9111 section 4.4 rules to classify target invalidation as required and same-origin Location invalidation as permitted (contrasting with RFC 7234 and noting no evidence gap), with only a minor omission of citations for the supersession header and 200 status definition.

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

**Hydrogen 7/10.** Correctly classifies /a as required and /b as permitted under operative RFC 9111 and explains unavailable evidence, but mis-cites E04 (the MAY paragraph) for /a's MUST rule instead of P17 and relies on superseded RFC 7234 (E02) for definitions.

**Verified sources.** E04 RFC 9111 section 4.4 · E02 RFC 7234 section 4.4 · E01 RFC 7234 section 4.4 · E03 RFC 7234 section 4.4.

#### G2/G2-role

**Search only.** Under RFC 9111 (operative authority, superseding RFC 7234):

1. https://example.org/b (target URI of the POST returning 200): invalidation is REQUIRED. RFC 9111 §4.4 [E04] states a cache MUST invalidate the target URI on a non-error response to an unsafe method. POST is unsafe [E06]; 200 is non-error. No exception applies.

2. http://example.org/a (URI in the Location header): invalidation is PROHIBITED. RFC 9111 §4.4 [E01] permits caches to invalidate Location URIs (MAY), but imposes a hard constraint: a cache MUST NOT do so if the origin of the URI to be invalidated differs from the origin of the target URI. Origin = scheme + host + port. Target origin: (https, example.org, 443). Location origin: (http, example.org, 80). The schemes differ, so the ports differ, so the origins are distinct. The MUST NOT prohibition applies.

Is the shared host sufficient? No. RFC 7234 §4.4 [E02] only checked the "host part," under which example.org == example.org would have permitted invalidation. RFC 9111 upgraded the test to full origin comparison [E01]. Since RFC 9111 is the operative authority, the identical hostname is insufficient — the scheme difference alone creates distinct origins and triggers the prohibition.

**Hydrogen 8/10.** The answer accurately classifies both URIs and explains the origin-versus-host rule with direct citations for target-URI invalidation, POST unsafety, Location origin restriction, and RFC 7234, omitting only citations for RFC 9111 supersession and the RFC 9110 origin definition.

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

**Hydrogen 6/10.** The answer correctly classifies both URIs and explains why the shared host is insufficient under RFC 9111 and RFC 9110, but its citations omit target-URI invalidation, supersession, and the RFC 9110 origin definition while referencing missing E03 and E04 tags.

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

**Hydrogen 9/10.** Accurately applies RFC 9111 over superseded RFC 7234 to classify /a as required (MUST) and same-origin /b as permitted (MAY) with direct citations, with only a minor overstatement that absent a Location header RFC 9111 provides no basis to invalidate /b.

**Verified sources.** E05 RFC 9111 section 4.4 · E04 RFC 9111 section 4.4 · E01 RFC 9111 section 4.4 · E02 RFC 7234 section 4.4 · E03 RFC 7234 section 4.4.

**Atlas then search.** Under the operative authority RFC 9111 §4.4 [E04] (which supersedes RFC 7234):

**https://example.org/a (request target):** REQUIRED invalidation. A cache MUST invalidate the effective request URI when it receives a non-error response (200) to an unsafe method (POST) [E04].

**https://example.org/b (distinct Location, same origin):** PERMITTED (MAY) invalidation, not required. RFC 9111 §4.4[E04] designates Location/Content-Location URIs as "candidates for invalidation" under permissive MAY language. Because /b shares the same origin as /a (example.org), the cross-origin prohibition does not block it [E04], but invalidation is discretionary.

**Key reconciliation — RFC 7234 vs RFC 9111:** RFC 7234 §4.4 [E01] required (MUST) invalidation of Location-header URIs on the same host. RFC 9111 §4.4 [E04] deliberately relaxed this to MAY. RFC 9111 is the operative authority; applying RFC 7234's stricter rule would be applying superseded authority.

**Unavailable evidence:** Whether /b actually has a stored cache entry (without one, invalidation is moot in practice). No evidence addresses behavior if the same URI appeared in Content-Location instead of Location, though RFC 9111 treats both identically as candidates under the same MAY rule.

**Hydrogen 6/10.** Correctly classifies /a as required and /b as permitted under RFC 9111, but mis-cites the MAY-invalidation span (E04) for the target-URI MUST rule, attributes a same-host restriction to E01 that is not in E01, and contradicts itself on Content-Location evidence.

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

**Hydrogen 4/10.** The answer wrongly treats superseded RFC 7234 §4.4 as operative, makes the ungrounded and false claim that RFC 9111 carries the same rules, and fails to recognize that RFC 9111 §4.4 is unavailable in this snapshot, misclassifying invalidation of the Location URI as required.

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

**Hydrogen 6/10.** The answer accurately cites RFC 7234 section 4.4 and notes that RFC 9111 obsoletes it and is unavailable in the snapshot, but it errs by treating the superseded RFC 7234 as the operative authority (classifying Location invalidation as required rather than abstaining on the unavailable RFC 9111 rule) and omits a citation for the supersession notice.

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

**Hydrogen 3/10.** Treats obsoleted RFC 7234 section 4.4 as the operative authority despite the RFC 9111 supersession notice and fails to abstain or flag that RFC 9111 section 4.4 is unavailable at this pin.

**Verified sources.** E02 RFC 7234 section 4.4 · E06 RFC 7234 section 4.4 · E01 RFC 7234 section 4.4 · E03 RFC 9110 section 9.3.3 · E04 RFC 9110 section 9.3.3.

**Atlas then search.** Under RFC 7234 §4.4 (the operative authority in this snapshot):

**https://example.org/a (effective request URI):** Invalidation REQUIRED. A cache MUST invalidate the effective request URI when it receives a non-error status code (2xx/3xx) in response to an unsafe method such as POST [E01][E04].

**https://example.org/b (distinct Location/Content-Location URI, same host):** Invalidation REQUIRED. A cache MUST also invalidate URIs found in Location and Content-Location response header fields upon a non-error response to an unsafe request [E01]. The cross-host prohibition in [E02] — which bars invalidation when the host of the Location URI differs from the host of the effective request URI — does NOT apply here because both URIs share the host "example.org." Therefore invalidation of https://example.org/b is mandatory, not merely permitted.

"Invalidate" means the cache must either remove all stored responses for that URI or mark them invalid and require mandatory revalidation before they can be served [E04].

**Unavailable evidence / gap:** Whether https://example.org/b actually appeared in a Location or Content-Location response header is assumed per the question framing; if it did not appear in either header, the [E01] mandate for /b would not be triggered. Additionally, RFC 9111 (2022) supersedes RFC 7234 but is not part of this snapshot; this answer is confined to RFC 7234 §4.4 as pinned.

**Hydrogen 5/10.** While the answer accurately cites RFC 7234 section 4.4, it wrongly treats RFC 7234 as the operative authority and classifies invalidation of /b as required, failing to abstain despite the supersession notice showing RFC 9111 obsoletes 7234 and RFC 9111 section 4.4 being unavailable at this pin.

**Verified sources.** E01 RFC 7234 section 4.4 · E04 RFC 7234 section 4.4 · E02 RFC 7234 section 4.4.

#### G5

**Search only.** Under RFC 9111 (operative authority, superseding RFC 7234):

1. https://example.org/a (request target): REQUIRED invalidation. A cache MUST invalidate the target URI upon receiving a non-error status (200) in response to an unsafe method (POST) [E05][E04].

2. https://example.org/b (Location URI, same origin): PERMITTED invalidation. A cache MAY invalidate URIs in Location/Content-Location header fields under the same conditions [E01]. Since both URIs share the origin https://example.org, the cross-origin prohibition does not apply [E01], so invalidation is allowed but not mandatory.

RFC 7234 divergence: RFC 7234 §4.4 made Location/Content-Location invalidation mandatory (MUST) [E03], but RFC 9111 §4.4 relaxes this to MAY [E01]. RFC 9111 is the current operative authority.

Unavailable evidence: Whether the cache actually holds a stored response for /b, and confirmation that Location: https://example.org/b was present in the 200 response — both are preconditions assumed but not proven by the opened evidence.

**Hydrogen 9/10.** Accurately grounds /a's required invalidation, POST's unsafe status, /b's permitted same-origin invalidation, and RFC 7234's superseded rule in E05, E04, E01, and E03 while clearly distinguishing unavailable factual preconditions, omitting only explicit citations for supersession and 200 being non-error.

**Verified sources.** E05 RFC 9111 section 4.4 · E04 RFC 9111 section 4.4 · E01 RFC 9111 section 4.4 · E03 RFC 7234 section 4.4.

**Atlas then search.** Under RFC 9111 (the operative authority, which supersedes RFC 7234):

1. https://example.org/a (request target) — REQUIRED invalidation. A cache MUST invalidate the target URI upon receiving a non-error status (200) in response to an unsafe method such as POST [E04].

2. https://example.org/b (distinct Location URI, same origin) — PERMITTED (not required) invalidation. A cache MAY invalidate URIs in Location/Content-Location response header fields [E02]. Because https://example.org/b shares the same origin as the target URI, the MUST NOT cross-origin prohibition [E02] does not apply, so invalidation is permitted but not mandatory.

RFC 7234 distinction (superseded): RFC 7234 §4.4 imposed a MUST invalidate on Location/Content-Location URIs [E01], subject only to a host-part match [E03]. RFC 9111 relaxed this to MAY and tightened the guard to a full origin check [E02]. RFC 7234 is superseded and its mandatory rule is no longer operative.

Unavailable evidence: Whether the actual POST response includes a Location: https://example.org/b header is a factual gap not resolvable from the RFC text alone — without that header being present, the MAY permission for /b has no trigger. No evidence addresses Vary-keyed stored responses or implementation-specific behavior beyond the RFC mandate.

**Hydrogen 10/10.** The answer correctly identifies RFC 9111 as the operative authority superseding RFC 7234, accurately classifies invalidation of the target URI as required and the same-origin Location URI as permitted with exact citations, and distinguishes unavailable implementation and response details.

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

**Hydrogen 10/10.** The answer accurately applies the operative RFC 9111 section 4.4 rules with exact citations to classify invalidation of /a as required and same-origin Location /b as permitted, while noting unavailable response-header facts.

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

**Hydrogen 10/10.** The answer accurately applies RFC 9111 section 4.4 and RFC 9110 section 4.3.1 using exact citations to classify target invalidation as required and same-origin Location invalidation as permitted while clearly distinguishing unavailable evidence.

**Verified sources.** E02 RFC 9111 section 4.4 · E01 RFC 9111 section 4.4 · E04 RFC 9110 section 4.3.1.

#### G7

**Search only.** **Cache Invalidation After POST 200 — RFC 9111 §4.4**

**https://example.org/a (POST target URI) → Invalidation: REQUIRED**
A cache MUST invalidate the target URI upon receiving a non-error status code in response to an unsafe request method [E02]. POST is an unsafe method [E03], and 200 OK is a non-error status, so invalidation of /a is mandatory.

**https://example.org/b (distinct Location URI, same origin) → Invalidation: PERMITTED (not required)**
A cache MAY invalidate URIs listed in Location or Content-Location header fields under the same conditions [E01]. This is discretionary. The only hard limit is that a cache MUST NOT invalidate a URI whose origin differs from the target URI's origin [E01]. Since both https://example.org/a and https://example.org/b share the origin https://example.org, that prohibition does not apply, and invalidating /b is permitted but not required.

**Storability of the POST 200 response itself:** Only permitted if the response includes explicit freshness information and a Content-Location matching the POST target URI [E05][E06]. This does not affect the invalidation obligations above.

**Unavailable evidence:** The evidence does not specify whether https://example.org/b appeared in Location vs. Content-Location, nor whether the response carried freshness directives. These facts govern storability of the POST response but do not change the invalidation classification.

**Hydrogen 10/10.** The answer accurately applies RFC 9111 section 4.4 with exact citations to classify invalidation of the POST target as required and the same-origin Location URI as permitted, while properly distinguishing unavailable evidence.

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

**Hydrogen 10/10.** Correctly applies operative RFC 9111 section 4.4 to classify the target URI as required and the same-origin Location URI as permitted for invalidation with accurate citations and clear handling of open record facts.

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

**Hydrogen 10/10.** The answer correctly applies the operative RFC 9111 section 4.4 rules via exact citations E01 and E02 to classify target URI invalidation as required and same-origin Location URI invalidation as permitted, while noting the RFC 7234 comparison and distinguishing unavailable factual and directive evidence.

**Verified sources.** E01 RFC 9111 section 4.4 · E02 RFC 9111 section 4.4 · E03 RFC 7234 section 4.4 · E04 RFC 7234 section 4.4.

**Atlas then search.** **Operative Authority:** RFC 9111 §4.4 (supersedes RFC 7234; RFC 9111 is current).

**https://example.org/a (request target) → REQUIRED invalidation**
RFC 9111 §4.4 mandates: "A cache MUST invalidate the target URI … when it receives a non-error status code in response to an unsafe request method" [E01]. POST is unsafe; HTTP 200 is non-error → stored response for /a MUST be invalidated.

**https://example.org/b (distinct Location URI, same origin) → PERMITTED (not required)**
RFC 9111 §4.4 states: "A cache MAY invalidate other URIs … the URI(s) in the Location and Content-Location response header fields … are candidates for invalidation" [E04]. Since example.org/b shares the same origin as the target, the cross-origin prohibition does not block invalidation [E04], but it is discretionary.

**RFC 7234 contrast (superseded):** RFC 7234 §4.4 made Location/Content-Location invalidation MANDATORY ("MUST invalidate … as well as the URI(s) in the Location and Content-Location response header fields") [E03]. RFC 9111 relaxed this to MAY [E04]. The RFC 7234 rule is superseded and must not be applied.

**Unavailable evidence:** The opened evidence does not confirm whether the POST response actually carries a Location: https://example.org/b header. If the header is absent, /b is not a candidate at all under RFC 9111 §4.4 [E04]. This factual gap cannot be resolved from the evidence.

**Hydrogen 10/10.** The answer accurately identifies RFC 9111 §4.4 as the operative authority over superseded RFC 7234 §4.4, correctly classifies invalidation of /a as required and same-origin Location /b as permitted with exact citations, and cleanly distinguishes unavailable response-header evidence.

**Verified sources.** E01 RFC 9111 section 4.4 · E04 RFC 9111 section 4.4 · E03 RFC 7234 section 4.4.

</details>

### Full ICICI

| Task | Search G/C/U | Atlas G/C/U | Search needs | Atlas needs |
|---|---:|---:|---:|---:|
| icici/q01 | 9/8/7 | 8/7/6 | 1/1 | 1/1 |
| icici/q02 | 7/6/5 | 8/7/6 | 0/1 | 0/1 |
| icici/q03 | 10/7/5 | 10/10/10 | 0/1 | 0/1 |
| icici/q04 | 9/9/6 | 8/8/6 | 0/1 | 0/1 |
| icici/q05 | 10/8/6 | 9/9/7 | 0/1 | 0/1 |
| icici/q06 | 6/7/7 | 10/8/4 | 0/1 | 1/1 |
| icici/q07 | 9/9/7 | 8/8/7 | 1/1 | 1/1 |
| icici/q08 | 2/7/5 | 1/4/3 | 0/1 | 1/1 |
| icici/q09 | 8/8/8 | 9/9/6 | 1/1 | 1/1 |
| icici/q10 | 2/6/5 | 9/8/8 | 0/1 | 0/1 |
| icici/q11 | 6/6/5 | 5/7/5 | 1/2 | 1/2 |
| icici/q12 | 6/8/8 | 3/5/5 | 1/2 | 0/2 |
| icici/q13 | 4/5/4 | 4/5/5 | 0/2 | 0/2 |
| icici/q14 | 9/6/6 | 4/5/5 | 0/2 | 0/2 |
| icici/q15 | 9/10/9 | 3/9/8 | 0/2 | 0/2 |
| icici/q16 | 9/9/9 | 6/7/7 | 0/2 | 0/2 |
| icici/q17 | 9/9/10 | 10/10/9 | 1/3 | 0/3 |
| icici/q18 | 8/9/9 | 7/8/8 | 0/1 | 0/1 |
| icici/q19 | 8/9/9 | 2/9/9 | 0/2 | 0/2 |
| icici/q20 | 3/4/4 | 2/4/4 | 0/3 | 0/3 |
| icici/q21 | 3/8/6 | 4/7/5 | 0/1 | 0/1 |
| icici/q22 | 4/2/2 | 5/3/3 | 1/2 | 0/2 |
| icici/q23 | 6/7/7 | 2/1/1 | 1/1 | 0/1 |
| icici/q24 | 10/10/8 | 9/8/8 | 0/1 | 1/1 |
| icici/q25 | 9/10/10 | 10/10/10 | 1/1 | 1/1 |
| icici/q26 | 6/5/5 | 9/8/8 | 0/1 | 0/1 |
| icici/q27 | 9/8/4 | 10/9/5 | 0/1 | 0/1 |
| icici/q28 | 5/5/5 | 5/5/4 | 0/3 | 1/3 |
| icici/q29 | 6/3/3 | 5/2/2 | 0/4 | 0/4 |
| icici/q30 | 5/5/4 | 5/4/4 | 0/2 | 0/2 |
| icici/q31 | 10/9/6 | 7/2/1 | 0/1 | 0/1 |
| icici/q32 | 9/9/9 | 6/6/6 | n/a | n/a |
| icici/q33 | 9/9/9 | 10/10/10 | n/a | n/a |

<details>
<summary>Full answers and Hydrogen reasons</summary>

#### icici/q01

**Search only.** **Documents Required for a Customer Name Change**

The required documents depend on the customer segment. Based on the available SOP evidence:

---

### Non-Resident Individual (NRI)
Per [E03] (SOP dated October 29, 2025 — most current authority), the **complete and exhaustive** document list is:

1. **Duly signed service request form** with existing and revised name — Mandatory
2. **Original and self-attested copy of the legal instrument evidencing the name change** (Gazette notification, marriage certificate, or court-attested affidavit) — Mandatory

[E03] explicitly states: "No further document may be insisted upon, and no listed document may be waived except through the exception process in section 10."

---

### Resident Individual
[E01] confirms a parallel case study and SOP exists for this segment, but the operative document list from that SOP was **not included in the opened evidence**. The resident individual requirements cannot be confirmed from available sources.

---

### If a Customer Cannot Produce a Required Document
Both [E01] (Resident) and [E02] (NRI) address this complication — an exception process applies (referenced as section 10 in [E03]). The specific exception steps are outside the retrieved evidence spans.

---

**Gap:** The SOP document list for **Resident Individuals** is not available in the opened evidence. For that segment, refer to the full SOP for Resident Individual name changes directly.

**Hydrogen 9/10.** The answer accurately provides the exhaustive NRI name-change document list from E03 and properly abstains on missing Resident Individual and exception-process details, but is incomplete for the broad question because it omits other customer segments such as corporate and partnership SOPs.

**Verified sources.** E03 SOP - Customer Name Change - Non-Resident Individual · E01 Case study: Customer Name Change for a Resident Individual where the customer cannot produce one of the required documents · E02 Case study: Customer Name Change for a Non-Resident Individual where the customer cannot produce one of the required documents.

**Atlas then search.** The MCB SOPs confirm two separate exhaustive document checklists for customer name changes, depending on segment:

**Resident Individual** [E01][E02]: Governed by SOP MCB/SOP/SR-NAM/IND-RES (v2.7, effective 27 Oct 2024). CDD type: Individual CDD. Section 3 is the complete, exhaustive list — no extra documents may be demanded, none waived except via the Section 10 exception process.

**Non-Resident Individual** [E03]: Governed by a separate SOP (effective 29 Oct 2025, superseding any earlier NRI version). CDD type: Individual CDD *with residency evidence* — an additional requirement versus residents. Same exhaustive-list rule applies.

**Gap:** The actual checklist rows (specific document names such as ID proof, name-change legal instrument, etc.) were not captured in the opened evidence spans — only the table headers are visible. The full Section 3 tables from each SOP must be opened to obtain the precise document list. Confirm your customer's residency status first, then retrieve the applicable Section 3 checklist.

**Hydrogen 8/10.** The answer accurately cites the Resident and Non-Resident Individual SOP headers and exhaustive-list rules while properly flagging that the Section 3 checklist rows were not opened, though it omits entity-segment name-change SOPs and adds an unsupported claim that the NRI SOP supersedes an earlier version.

**Verified sources.** E01 SOP - Customer Name Change - Resident Individual · E02 SOP - Customer Name Change - Resident Individual · E03 SOP - Customer Name Change - Non-Resident Individual.

#### icici/q02

**Search only.** The opened evidence does not specify a deadline for completing an address change. E05 (OCC/FCRA handbook, 12 CFR 571.82) describes a "notice of address discrepancy" — a notice sent to a user when there is a substantial difference between the address provided to request a consumer report and the NCRA's file address — and requires the user to form a "reasonable belief" about the consumer's identity, but the excerpted text does not state a specific timeframe for completing an address update [E05]. The remaining evidence (E01: FinCEN BOI deadlines; E02–E04: EBA/SCA and MiCA own-funds rules) is not relevant to address-change deadlines. To determine the operative deadline, the full text of 12 CFR 571.82 or the applicable institution's procedures must be consulted. Please clarify the regulatory or operational context (e.g., BSA/AML, FCRA, internal policy) if a more targeted answer is needed.

**Hydrogen 7/10.** The answer precisely abstains because no deadline appears in E05, but it relies on an inapplicable US FCRA snippet rather than the operative address-change SOPs and references uncited E01-E04.

**Verified sources.** E05 Fair Credit Reporting Act, Controlling the Assault of Non-Solicited Pornography and Marketing Act, and Telephone Consumer Protection Act.

**Atlas then search.** **Partial Answer — Key Detail Not Captured in Retrieved Span**

The most directly relevant source is **Branch Circular MCB/BC/2024/008** [E01], titled *"Clarification on document requirements for Address Change"* (issued 08 December 2024 by Retail Banking Operations & Compliance Group). However, the retrieved text span for E01 covers only the circular's header and metadata (offset 53–735); the operative body of the circular — which would contain any stated turnaround time commitment — was **not retrieved**.

**What can be confirmed:**
- A specific internal circular (MCB/BC/2024/008) [E01] exists and governs address-change procedures, including document requirements.
- A separate circular (MCB/BC/2024/046) [E02] establishes turnaround time commitments, but specifically for **Unauthorised Electronic Transaction Disputes**, not address changes.
- RBI KYC Master Directions 2016 [E03] provide the regulatory backdrop for address updates but do not specify a branch-level TAT.

**Gap:** The specific number of days/hours allowed to complete an address change is **not available** in the opened evidence spans. To obtain the definitive answer, the full text of MCB/BC/2024/008 [E01] should be retrieved (content beyond offset 735), or the centralised service desk SLA schedule referenced in that circular should be consulted.

**Recommendation:** Pull the full body of E01 or check the branch SLA register for the address-change TAT committed under that circular.

**Hydrogen 8/10.** The answer accurately abstains on the missing turnaround time and distinguishes E02 as covering disputes, though it focuses on a document-requirements circular rather than the address-change SOPs and extrapolates an unverified SLA schedule reference.

**Verified sources.** E01 Branch Circular MCB/BC/2024/008: Clarification on document requirements for Address Change · E02 Branch Circular MCB/BC/2024/046: Revision in turnaround time commitment for Unauthorised Electronic Transaction Dispute · E03 Master Direction - Know Your Customer (KYC) Direction, 2016 (Updated as on.

#### icici/q03

**Search only.** Forms used for nomination registration, change, or cancellation depend on the instrument:

1. **Co-operative Bank Deposit Accounts** [E01][E02]: The Co-operative Banks (Nomination) Rules, 1985 prescribe dedicated forms for (a) registering a nomination for deposit accounts, safe custody articles, and safety locker contents, (b) cancellation of nomination, and (c) variation of nomination. Banks must register all such actions in their books per Rules 2(10), 3(9), and 4(10). The specific form numbers are not reproduced in available excerpts.

2. **Floating Rate Savings Bonds, 2020 (Taxable)** [E03]: Nominations and cancellations are governed by the Government Securities Act, 2006 and Government Securities Regulations, 2007. Receiving Offices must register nominations using **Form 'C'** (Annexure 4 to the FRSB 2020(T) notification).

3. **Earlier Savings Bonds framework (now withdrawn)** [E04]: A standardised application form included a nominee section capturing name, address, date of birth, relationship, bank account particulars, and guardian details for minor nominees. This framework has been withdrawn and should not be treated as current authority.

4. **Branch-level (MCB)** [E05]: MCB Branch Circular MCB/BC/2021/023 (July 2021) clarifies document requirements for nomination registration, change, or cancellation across branches and the centralised service desk, but the specific form identifiers are not reproduced in the available excerpt.

**Gap:** Complete form numbers under the Co-operative Banks (Nomination) Rules, 1985 and MCB's internal forms are not fully visible in the provided evidence. Only Form 'C' under FRSB 2020(T) is explicitly named [E03].

**Hydrogen 10/10.** The answer is strictly grounded in its cited excerpts and accurately names Form 'C' for FRSB 2020(T) while noting missing form numbers, but it omits the active internal MCB nomination SOPs that govern deposit and locker nomination forms.

**Verified sources.** E01 Master Circular on Maintenance of Deposit Accounts · E02 Master Circular on Maintenance of Deposit Accounts · E03 Floating Rate Savings Bonds, 2020 (Taxable) - FRSB 2020 (T) - Operational Guidelines · E04 Standardised application form for investments in Savings Bonds along with the Duties and Rights of Customers RBI / 2004 / 181 Ref. DGBA CO DT No. 13.01.299 / H-6252 / 2003-04 · E05 Branch Circular MCB/BC/2021/023: Clarification on document requirements for Nomination Registration, Change or Cancellation.

**Atlas then search.** The following forms are used for nomination transactions, as confirmed consistently across all three sources [E01][E02][E03]:

- **Form DA1** – for **registration** of a nomination
- **Form DA2** – for **cancellation** of a nomination
- **Form DA3** – for **variation (change)** of a nomination

Additionally, the signature of the account holder (or all joint holders) is required in every case, and where the nominee is a minor, an appointment of a person entitled to receive the amount during the minority must also be provided [E01][E02][E03].

**Hydrogen 10/10.** The answer directly and accurately identifies Forms DA1, DA2, and DA3 along with the accompanying signature and minor-nominee requirements, all verbatim supported by three active internal documents.

**Verified sources.** E01 Case study: Nomination Registration, Change or Cancellation for a Partnership Firm where the customer cannot produce one of the required documents · E02 Branch Circular MCB/BC/2022/024: Enhanced monitoring advisory: Nomination Registration, Change or Cancellation · E03 Branch Circular MCB/BC/2021/023: Clarification on document requirements for Nomination Registration, Change or Cancellation.

#### icici/q04

**Search only.** The opened evidence confirms that MCB issued Branch Circular MCB/BC/2026/026 (24 September 2026) to revise the turnaround time (TAT) for dormant/inoperative account reactivation [E01], applicable to all branches and the centralised service desk for immediate compliance. However, the specific revised TAT figure (number of working days/hours) is not present in the opened spans, which cover only the circular's header and subject line. Additionally, partnership firm accounts inactive for more than two years carry a noted complication that may affect TAT [E02]. The precise TAT cannot be confirmed from the available evidence; staff should consult the full body of Circular MCB/BC/2026/026 [E01] or the relevant KB articles [E03][E04].

**Hydrogen 9/10.** The answer accurately identifies Branch Circular MCB/BC/2026/026 and its scope from the opened header and precisely abstains from stating a turnaround time because the circular's body text is absent from the packet, though the actual TAT figure remains unanswered.

**Verified sources.** E01 Branch Circular MCB/BC/2026/026: Revision in turnaround time commitment for Reactivation of Inoperative or Dormant Account · E02 Case study: Reactivation of Inoperative or Dormant Account for a Partnership Firm where the account has been inoperative for more than two years · E03 How do I process reactivation of inoperative or dormant account for a Resident Individual holding a Savings Bank Account? · E04 How do I process reactivation of inoperative or dormant account for a Partnership Firm holding a Current Account?.

**Atlas then search.** The opened evidence identifies MCB/BC/2026/026 [E01] (24 Sep 2026) as the current authority on the revised TAT for dormant account reactivation, and MCB/BC/2022/028 [E02] (13 Mar 2022) as a supplementary circular on document requirements. However, only the header sections of both circulars were retrieved; the body text containing the actual TAT figure is not present in the evidence. The specific turnaround time therefore cannot be confirmed from the opened evidence. Full retrieval of the body of [E01] is required for a definitive answer. For general reference, standard Indian banking practice targets reactivation within 1–3 working days upon receipt of a complete KYC-compliant request, but this cannot be attributed to these circulars without their body text.

**Hydrogen 8/10.** The answer accurately identifies MCB/BC/2026/026 as the governing authority and precisely abstains because only circular headers were retrieved, though it adds an ungrounded general-reference claim about 1-3 working days in Indian banking practice.

**Verified sources.** E01 Branch Circular MCB/BC/2026/026: Revision in turnaround time commitment for Reactivation of Inoperative or Dormant Account · E02 Branch Circular MCB/BC/2022/028: Clarification on document requirements for Reactivation of Inoperative or Dormant Account.

#### icici/q05

**Search only.** The opened evidence [E01][E02][E03][E04] contains only the header and opening scenario of four dormant-account reactivation case studies (Partnership Firm, Private Limited Company, Sole Proprietorship, Trust/Society/Association — all June 2025). None of the excerpted text addresses fees or charges for reactivation. Whether a charge can or should be levied cannot be confirmed from the available evidence. The full body of these case studies (e.g., MCB/TRN/CASE/SR-DOR/ENT-PRT/3 [E01]) or the bank's Schedule of Charges document would need to be opened to answer definitively.

**Hydrogen 10/10.** The answer is fully grounded in the opened case-study headers [E01]-[E04] and appropriately abstains on fees since those excerpts omit charges, but it is incomplete because it failed to retrieve the operative reactivation SOPs in the source corpus.

**Verified sources.** E01 Case study: Reactivation of Inoperative or Dormant Account for a Partnership Firm where the account has been inoperative for more than two years · E02 Case study: Reactivation of Inoperative or Dormant Account for a Private Limited Company where the account has been inoperative for more than two years · E03 Case study: Reactivation of Inoperative or Dormant Account for a Sole Proprietorship where the account has been inoperative for more than two years · E04 Case study: Reactivation of Inoperative or Dormant Account for a Trust, Society or Association where the account has been inoperative for more than two years.

**Atlas then search.** **Provisional Answer — Partial Evidence**

The three opened evidence spans cover only the **header/metadata sections** of MCB's dormant account reactivation addenda for Current Accounts [E01], Recurring Deposits [E02], and Savings Bank Accounts [E03]. None of the retrieved text extends into the operative procedural body where fee schedules and charge permissions would normally appear.

**What can be confirmed from the evidence:**
- All three addenda are active, issued by Meridian Commercial Bank Limited under the Retail Banking Operations & Compliance Group [E01][E02][E03].
- The most recent version is the Current Account addendum v1.2 (effective 16 Sep 2025) [E01]; the Savings Bank addendum is v1.9 (effective 15 Apr 2025) [E03]; the RD addendum is dated Mar 2026 [E02].
- E02 carries an explicit disclaimer that it is **illustrative/AI-generated** and must not be relied on for real operational or compliance decisions [E02].

**Gap:**
The decisive fact — whether MCB permits charging a reactivation fee — is **not visible in the retrieved spans**. Under RBI Master Directions on Customer Service, banks are generally prohibited from levying charges to reactivate inoperative/dormant accounts, but that regulatory position cannot be confirmed as operative MCB policy without accessing the body of these addenda.

**Recommendation:** Retrieve the fee/charges section of MCB/ADD/SR-DOR/CA [E01] or MCB/ADD/SR-DOR/SB [E03] (the two authoritative, non-illustrative documents) before advising staff or customers. Do not rely on E02 for any real decision.

**Hydrogen 9/10.** The answer accurately reports the metadata of the retrieved addenda and precisely abstains because their operative fee sections are missing from the opened spans, though it adds one uncited remark about RBI Master Directions.

**Verified sources.** E01 Reactivation of Inoperative or Dormant Account - Current Account addendum · E02 Reactivation of Inoperative or Dormant Account - Recurring Deposit addendum · E03 Reactivation of Inoperative or Dormant Account - Savings Bank Account addendum.

#### icici/q06

**Search only.** To process a name change on a Private Limited Company account, the following are required:

1. **Fresh Certificate of Incorporation consequent upon change of name** issued by the Registrar of Companies (RoC) [E03][E04]
2. **Board resolution** authorising the change and identifying the authorised signatories [E03][E04]
3. **OVD (Officially Valid Documents)** of the authorised signatories and of managers/officers acting on behalf of the company [E03][E04]
4. **Beneficial ownership declaration** identifying every natural person holding above the prescribed threshold [E03][E04]

**Procedural requirements:**
- Originals must be sighted before processing — do not process on copies alone [E03][E04]
- Do not accept instructions over the telephone without independent verification [E03][E04]
- Do not apply a transaction restriction before prescribed notices have been issued [E03][E04]

**Gap:** The primary KB article (E01, ref MCB/KB/SR-NAM/ENT-PVT/CA) covers this exact service/segment/product but its full document checklist was not included in the opened span — additional specific requirements may exist there. If the customer cannot produce one of the required documents, a separate exception process applies per E02 (case ref MCB/TRN/CASE/SR-NAM/ENT-PVT/1), but those details are also not in the opened span.

⚠️ Illustrative only — do not rely on this for real operational or compliance decisions.

**Hydrogen 6/10.** The answer accurately extracts the Private Limited Company name-change document items and common errors from case studies E03 and E04, but it references uncited E01 and E02 document codes that do not appear in the provided citations and omits the truncated first checklist item.

**Verified sources.** E03 Case study: Address Change for a Private Limited Company where the account has been inoperative for more than two years · E04 Case study: Deceased Account Claim and Transmission for a Private Limited Company where the request is accompanied by a request to change the registered mobile number on the same day.

**Atlas then search.** Based on SOP MCB/SOP/SR-NAM/ENT-PVT (Version 2.8, effective 04 December 2024) [E02], a name change for a Private Limited Company account at Meridian Commercial Bank requires:

**Due Diligence:** Entity CDD plus beneficial ownership [E01].

**Document Checklist:** The SOP defines a complete and exhaustive checklist for this request. No additional documents may be demanded, and no listed document may be waived except via the Section 10 exception process [E01].

⚠️ **Gap:** The specific checklist line items (individual documents required) are not present in the opened evidence spans — only the table header is visible [E01]. The full document list cannot be confirmed from available evidence. Please retrieve the complete SOP MCB/SOP/SR-NAM/ENT-PVT from your internal document system to obtain the authoritative, exhaustive list of required documents.

**Hydrogen 10/10.** The answer accurately cites the governing SOP code, CDD requirement, and Section 10 exception rule while honestly abstaining on the missing checklist rows, but it fails to answer what documents are actually required because the rest of Section 3 was not retrieved.

**Verified sources.** E02 SOP - Customer Name Change - Private Limited Company · E01 SOP - Customer Name Change - Private Limited Company.

#### icici/q07

**Search only.** The active governing SOP is MCB/SOP/SR-NAM/ENT-SPR v2.1 (effective 23 January 2026) [E01], and a dedicated knowledge-base article MCB/KB/SR-NAM/ENT-SPR/CA covers exactly "Customer Name Change – Sole Proprietorship – Current Account" [E04]. A case study also exists for the scenario where one required document is unavailable [E02], confirming a standard document set is expected.

However, the retrieved evidence spans cut off before the document checklist body in every source. The specific documents required (e.g., amended trade licence, proprietor identity/address proof, signed request letter, etc.) are contained in the unextracted portions of [E01] and [E04]. Please open the full text of MCB/SOP/SR-NAM/ENT-SPR (Section on document requirements) or MCB/KB/SR-NAM/ENT-SPR/CA for the definitive list.

Note: E02 and E03 carry explicit disclaimers that they are illustrative only and must not be used for real operational or compliance decisions [E02][E03].

**Hydrogen 9/10.** The answer accurately identifies the governing SOP and KB article and precisely abstains because every retrieved span cuts off before the document checklist, with only minor ungrounded parenthetical examples.

**Verified sources.** E01 SOP - Customer Name Change - Sole Proprietorship · E04 How do I process customer name change for a Sole Proprietorship holding a Current Account? · E02 Case study: Customer Name Change for a Sole Proprietorship where the customer cannot produce one of the required documents · E03 How do I process customer profile and declaration update for a Sole Proprietorship holding a Current Account?.

**Atlas then search.** **Name Change – Sole Proprietorship Account (MCB)**

**Governing SOP:** MCB/SOP/SR-NAM/ENT-SPR, Version 2.1, effective 23 January 2026 [E01]

**Confirmed CDD baseline** [E02]:
"Proprietor CDD plus two activity proofs."

This means at minimum:
1. **Proprietor CDD** – standard KYC documents for the individual proprietor (government-issued photo ID, proprietor proof of address, etc.)
2. **Two activity proofs** – documents evidencing the business is active (e.g., trade invoices, utility bills in the business name)

**Key procedural rules** [E02]:
- The Section 3 checklist is explicitly described as "complete and exhaustive" — no extra document may be demanded, and no listed document may be waived except via the exception process in Section 10.

**Gap:** The actual table rows of the Section 3 checklist (which would specify name-change-specific documents such as a gazette notification, amended trade licence, or similar) fall outside the extracted evidence spans. The full checklist must be reviewed directly in Section 3 of MCB/SOP/SR-NAM/ENT-SPR v2.1 to confirm every required item.

**Summary:** Bring Proprietor CDD + two activity proofs as a confirmed baseline [E02], and consult Section 3 of the SOP for any additional documents specific to evidencing the name change itself.

**Hydrogen 8/10.** The answer accurately cites the governing SOP, confirmed CDD baseline, and Section 3/10 rule while flagging the unretrieved checklist rows, with minor ungrounded elaboration on what constitutes proprietor CDD and activity proofs.

**Verified sources.** E01 SOP - Customer Name Change - Sole Proprietorship · E02 SOP - Customer Name Change - Sole Proprietorship.

#### icici/q08

**Search only.** When a minor turns 18, the following key changes apply to their bank account:

**India (RBI, April 2025) [E01][E02]:**
- The guardian's operational authority over the account ceases.
- The bank must transition the account to sole adult operation; guardian-initiated transactions are no longer permitted.
- Fresh KYC documentation must be submitted by the now-adult account holder.
- Any guardian-set mandates or standing instructions must be re-authorized by the adult.
- The account is converted from a minor/guardian-operated account to a standard adult account.

**US (FinCEN Guidance) [E03][E04]:**
- For custodial (UTMA/UGMA) accounts, the custodian's legal role terminates upon the minor reaching majority (18 or 21 depending on state). Full ownership and control transfer outright to the adult [E03].
- ATM/debit card access: previously prohibited for custodial minors (since withdrawals required custodian approval) [E03]; upon majority, card issuance becomes permissible.
- The institution must independently verify the new adult's identity under CIP rules (31 CFR 1020.220(a)(2)(ii)) [E04].
- FDIC/NCUA deposit insurance rules (12 CFR 330.5 / 12 CFR 745) continue to apply under the adult's own name [E04].

**Gap:** The opened excerpt of the April 2025 RBI circular does not detail specific procedural timelines (e.g., notice periods) banks must follow for the transition.

**Hydrogen 2/10.** Although the general banking overview is broadly accurate, almost all substantive claims—including all five RBI transition rules attributed to E01–E02 (which are only a header and a list of superseded circulars) and the majority-transfer rule attributed to E03—are absent from the cited text.

**Verified sources.** E01 Opening of and operation in deposit accounts of minors · E02 Opening of and operation in deposit accounts of minors · E03 Guidance to Encourage Youth Savings and Address FAQs 2017.pdf · E04 Guidance to Encourage Youth Savings and Address FAQs 2017.pdf.

**Atlas then search.** When a minor account holder turns 18, the following changes apply under MCB's framework (MCB/SOP/SR-KYC/IND-MIN [E01] and MCB/SOP/SR-DOR/IND-MIN [E02]), modelled on Indian banking regulation:

1. GUARDIAN AUTHORITY LAPSES: The guardian's mandate to operate the account ends automatically on the minor attaining majority. No further transactions by the guardian are permissible.

2. MANDATORY RE-KYC: The account triggers a full periodic KYC update [E01]. The new adult must submit fresh KYC documents in their own name — proof of identity, proof of address (e.g., Aadhaar, PAN), a current photograph, and a fresh specimen signature.

3. ACCOUNT RE-CLASSIFICATION: The account is re-classified from "Minor (Guardian-operated)" to a standard individual account. The CIF/customer profile is updated accordingly; the account number generally remains unchanged.

4. NEW OPERATING MANDATE: A fresh account-operating instruction must be executed by the adult customer, along with a new nomination form if desired.

5. DORMANCY / REACTIVATION: If no customer-initiated transactions have occurred, the dormant/inoperative account reactivation SOP [E02] may apply concurrently with the Re-KYC process.

6. REGULATORY FREEZE RISK: Under RBI KYC norms (which both SOPs follow [E01][E02]), failure to complete Re-KYC within the prescribed period after majority can cause the account to be marked inoperative and transactions restricted.

GAP: The specific internal timelines, document checklists, and branch escalation steps in MCB's procedures are not visible in the retrieved spans and cannot be confirmed without the full document body of [E01] and [E02].

**Hydrogen 1/10.** The cited spans for E01 and E02 contain only document titles and disclaimers, so all six substantive procedural rules attributed to MCB's framework are unsupported extrapolations rather than grounded evidence.

**Verified sources.** E01 SOP - Periodic KYC Update (Re-KYC) - Minor (operated by guardian) · E02 SOP - Reactivation of Inoperative or Dormant Account - Minor (operated by guardian).

#### icici/q09

**Search only.** Yes, NRI address changes have several key differences from a resident address change:

1. **Extended document set required [E04]:** Passport + valid visa/residence permit; overseas address proof; evidence of non-resident status (employment contract, work permit, or period-of-stay evidence).

2. **Attestation of overseas documents [E04]:** Documents executed abroad must be attested by the Indian Embassy, a Notary Public, or an overseas branch of a scheduled commercial bank.

3. **Residency status must be confirmed [E04]:** A change in residency status requires account redesignation (not just a record update), since it affects account type eligibility and repatriability of funds — this is a critical check, not optional.

4. **Originals must be sighted [E04]:** A common error flagged is processing without sighting original documents, which is a heightened risk in the NRI context.

5. **Missing-document scenario has a dedicated handling path [E02]:** MCB has a specific case study (MCB/TRN/CASE/SR-ADR/IND-NRI/1) for when an NRI cannot produce one of the required documents, indicating it is an anticipated complication with defined escalation — though the resolution detail was not in the retrieved span.

Gap: The full step-by-step workflow from the NRI Address Change SOP [E01] and the resolution of the missing-document case [E02] are not fully retrieved; those documents should be consulted for complete procedural guidance.

⚠️ Illustrative only — do not rely on this for real operational or compliance decisions.

**Hydrogen 8/10.** The answer accurately extracts NRI-specific document, attestation, residency-redesignation, and original-sighting requirements from E04 and notes the missing-document path in E02, though E04 is a Re-KYC case study and the body of the NRI Address Change SOP (E01) was not retrieved.

**Verified sources.** E04 Case study: Periodic KYC Update (Re-KYC) for a Non-Resident Individual where the customer cannot produce one of the required documents · E02 Case study: Address Change for a Non-Resident Individual where the customer cannot produce one of the required documents · E01 SOP - Address Change - Non-Resident Individual.

**Atlas then search.** **Address Change for NRI Customers — What's Different**

Based on the opened evidence, Meridian Commercial Bank (MCB) maintains a **dedicated, separate SOP** for NRI address changes — **MCB/SOP/SR-ADR/IND-NRI** (v2.3, effective 26 August 2024) [E01] — distinct from any resident-individual procedure. This alone confirms that the process *is* treated differently for Non-Resident Individuals.

Similarly, name changes for NRIs have their own SOP (MCB/SOP/SR-NAM/IND-NRI, v1.9, effective 29 October 2025) [E02], reinforcing that MCB applies a dedicated NRI-specific framework across service-request types.

**What can be confirmed:**
- A separate NRI address-change procedure exists and is currently active [E01].
- It is owned by the Retail Banking Operations & Compliance Group and reviewed annually or on regulatory change [E01].

**Gap — procedural details not available:**
The evidence spans only the header/metadata section (offset 194–907) of the SOP [E01]; the body of the procedure — specific document requirements (e.g., overseas proof of address, apostille, notarisation), approval levels, turnaround times, and any FEMA/FATCA-driven checks that would distinguish it from a resident address change — is not in the opened text. Those details cannot be stated without that content.

**Recommended next step:** Open the full body of MCB/SOP/SR-ADR/IND-NRI to retrieve the step-by-step requirements, acceptable documents, and any regulatory overlays that apply specifically to NRI customers.

**Hydrogen 9/10.** The answer accurately cites the dedicated NRI address-change SOP metadata in E01 and name-change SOP metadata in E02 while precisely abstaining on the missing procedural body, leaving the actual procedural differences unanswered.

**Verified sources.** E01 SOP - Address Change - Non-Resident Individual · E02 SOP - Customer Name Change - Non-Resident Individual.

#### icici/q10

**Search only.** **Provisional Answer — Key Facts Not in Opened Evidence**

None of the four opened evidence items directly address "Small Account" limits. The RBI Master Circulars (E03, E04) cover Selective Credit Control margins on sugar commodities only; the EBA report excerpts (E01, E02) address EU credit institution definitions and credit union prudential requirements — neither source defines or sets limits for a Small Account product.

**What can be stated from opened evidence:**
- E02 describes credit union accounts with a minimum reserve requirement of 10% of total assets and a liquidity ratio of at least 20%, but this applies to the *institution*, not an individual account holder's limits.

**Gap:** The operative authority for Small Account limits — typically found in RBI's Know Your Customer (KYC) Master Direction or the Prevention of Money Laundering (Maintenance of Records) Rules — is not present in the opened evidence. Under those rules (not evidenced here), a Small Account in India is generally subject to: aggregate credits ≤ ₹1 lakh per year, aggregate withdrawals ≤ ₹10,000 per month, and outstanding balance ≤ ₹50,000 at any time, with foreign remittance restrictions. However, **these figures cannot be verified from the opened evidence and should not be relied upon without reference to the current RBI KYC Master Direction**, which may have been updated since the Master Circulars cited (E03: July 2012; E04: July 2011) and both are flagged as likely superseded reissues.

**Hydrogen 2/10.** Although the answer appropriately warns that the Small Account limits it states cannot be verified from its opened evidence, it attaches zero citations while making substantive factual claims about both the unopened Small Account rules and specific reserve/liquidity figures from an uncited EBA report.

**Atlas then search.** A Small Account is subject to three limits under RBI Master Direction – KYC Direction, 2016 (as amended) and FEMA-LRS:

1. **Aggregate Credits – INR 1,00,000 per financial year** [E01][E02][E03]: Total credits into the Small Account cannot exceed INR 1 lakh in a financial year.

2. **Aggregate Withdrawals & Transfers – INR 10,000 per month** [E01][E02][E03]: Total withdrawals and transfers from the account are capped at INR 10,000 in any calendar month.

3. **LRS Annual Limit – USD 2,50,000 per financial year** [E01][E02][E03]: As a resident individual, the account holder is subject to the Liberalised Remittance Scheme ceiling of USD 2,50,000 per financial year for overseas remittances under FEMA.

All three advisories (Jan 2024 [E02], Sep 2024 [E03], Feb 2026 [E01]) are consistent, and the Feb 2026 advisory is the most current active source confirming these figures remain unchanged.

**Gap:** The opened evidence does not cover any balance cap, conditions for upgrading to full-KYC status to remove these limits, or dormancy rules applicable to Small Accounts.

**Hydrogen 9/10.** The answer accurately grounds the INR 1,00,000 annual credit cap, INR 10,000 monthly withdrawal cap, and resident-individual LRS limit in the active monitoring advisories and notes missing balance-cap details, but omits checking the 17 Small Account product addendum documents.

**Verified sources.** E01 Transaction monitoring advisory 004 · E02 Transaction monitoring advisory 013 · E03 Transaction monitoring advisory 008.

#### icici/q11

**Search only.** ## Re-KYC Procedure & Regulatory Basis

### Applicable SOPs
Meridian Commercial Bank Limited (MCB) maintains dedicated Re-KYC (Periodic KYC Update) procedures under the Retail Banking Operations & Compliance Group:
- Partnership Firms → MCB/SOP/SR-KYC/ENT-PRT (v1.5, Feb 2025) [E01]
- Private Limited Companies → MCB/SOP/SR-KYC/ENT-PVT (v1.6, Jan 2025) [E02]

### RBI Regulatory Basis
The requirement for Re-KYC is grounded in the RBI Master Direction – Know Your Customer (KYC) Direction, 2016 (as amended), which mandates periodic updation of customer identification data [E03][E04]. Supporting frameworks: Prevention of Money-Laundering (Maintenance of Records) Rules, 2005; Rule 114B, Income-tax Rules, 1962 (PAN quoting) [E03][E04].

### Key Compliance Controls
- Do not waive a mandatory item without recorded exception approval [E03][E04]
- Do not split a request to fall within a lower approval authority [E03][E04]
- Do not retain an Aadhaar copy without redacting the Aadhaar number [E03][E04]

### Gap Note
Only the header/metadata sections of the Re-KYC SOPs were retrieved [E01][E02]; the step-by-step procedural body (document checklists, timelines, risk-category periodicity) was not in the opened evidence. Consult the full SOP texts for complete workflow details. Re-KYC SOPs for other entity types (sole proprietorships, trusts, individuals) were not among the opened evidence.

**Hydrogen 6/10.** The answer correctly cites two entity Re-KYC SOP headers and abstains on their missing procedural bodies, but it cites account-opening KBs (E03, E04) for Re-KYC controls and adds an unsupported claim that the RBI KYC Master Direction mandates periodic updation.

**Verified sources.** E01 SOP - Periodic KYC Update (Re-KYC) - Partnership Firm · E02 SOP - Periodic KYC Update (Re-KYC) - Private Limited Company · E03 How do I process account opening and customer onboarding for a Resident Individual holding a Savings Bank Account? · E04 How do I process account opening and customer onboarding for a Senior Citizen holding a Savings Bank Account?.

**Atlas then search.** Two active MCB SOPs govern re-KYC: MCB/SOP/SR-KYC/IND-RES v3.7 (Resident Individual, Nov 2024) [E01] and MCB/SOP/SR-KYC/IND-NRI v2.2 (Non-Resident Individual, Mar 2024) [E02], both owned by Retail Banking Operations & Compliance Group. However, the retrieved evidence spans only the document headers; the procedural steps and specific RBI rule citation are in the unread body text and cannot be confirmed from the opened evidence. Provisionally (general knowledge, unverified against these SOPs): re-KYC is required under the RBI Master Direction – KYC Direction, 2016 (read with PMLA 2002), mandating periodic due diligence at risk-based intervals (2/8/10 years for high/medium/low-risk customers). To confirm MCB's exact procedure and rule reference, the full body of both SOPs should be opened.

**Hydrogen 5/10.** The answer accurately reports the two active individual re-KYC SOP headers and honestly abstains on the unread procedural body and RBI rule while labeling its KYC Direction mention as unverified general knowledge, but it provides no grounded procedure or RBI citation and misses the entity-segment SOPs.

**Verified sources.** E01 SOP - Periodic KYC Update (Re-KYC) - Resident Individual · E02 SOP - Periodic KYC Update (Re-KYC) - Non-Resident Individual.

#### icici/q12

**Search only.** Two activity proofs are required for a sole proprietorship because the firm has no separate legal identity — the proprietor and the firm are the same legal person [E01][E02]. Unlike incorporated entities (which have a single conclusive registration document), a sole proprietorship's existence must be corroborated through multiple independent documents. Requiring any TWO from the enumerated list (registration certificate, GST registration, municipal authority licence, professional tax certificate, IEC, or income-tax return of the firm) provides cross-verification that the business is real and actively operating under that name. This two-proof requirement is paired with the proprietor's valid OVD (to identify the individual) and a declaration of same legal personhood (to link the individual to the firm), forming a three-part mandatory set universally applied across Re-KYC [E01][E02], Cash transactions [E05][E06], Card/Cheque reissue [E03], and Account Closure [E04]. The dual-proof rule directly compensates for the structural gap: no single government-issued certificate conclusively proves a sole proprietorship's existence the way a certificate of incorporation does for a company.

**Hydrogen 6/10.** The answer accurately grounds the three-part mandatory document set, enumerated activity proofs, and service scope in [E01]–[E06], but infers the causal rationale for requiring two proofs without explicit support in the citations and omits the underlying RBI KYC Master Direction authority.

**Verified sources.** E01 SOP - Periodic KYC Update (Re-KYC) - Sole Proprietorship · E02 How do I process periodic kyc update (re-kyc) for a Sole Proprietorship holding a Current Account? · E05 How do I process cash deposit and withdrawal acceptance for a Sole Proprietorship holding a Current Account? · E06 SOP - Cash Deposit and Withdrawal Acceptance - Sole Proprietorship · E03 SOP - Card, Cheque Book and Credential Reissue, Block or Unblock - Sole Proprietorship · E04 SOP - Account Closure - Sole Proprietorship.

**Atlas then search.** A sole proprietorship has no independent legal existence separate from its owner — there is no incorporation registry or government record that conclusively proves the business exists and is genuinely active. To bridge this gap, the RBI Master Direction – Know Your Customer (KYC) Direction, 2016 (as amended) [E01][E02][E03] requires at least two activity/existence proofs for a proprietorship so that together they establish: (1) the legal existence of the business entity (e.g., GST certificate, trade licence, Shop & Establishment Act registration), and (2) the genuine operational activity of the business (e.g., ITR, utility bill in the firm's name, bank statement showing trade flows). A single document is insufficient because it can be obtained even for a dormant or fictitious firm.

Additionally, all three internal KB sources [E01][E02][E03] affirm that no mandatory document requirement may be waived without recorded exception approval, meaning this two-proof rule cannot be relaxed at branch discretion.

Gap: The specific paragraph of RBI KYC Direction 2016 enumerating the two-proof requirement is not reproduced in the opened evidence. The precise clause is in paragraph 16 of RBI Master Direction DBR.AML.BC.No.81/14.01.001/2015-16 (as amended) — that text was not opened and cannot be quoted directly.

**Hydrogen 3/10.** The answer relies on KB snippets that only establish the no-waiver rule and name the RBI KYC Direction, while leaving the actual rationale for requiring two activity proofs and the unverified paragraph 16 reference unsupported by the opened citations or the relevant SOP and RBI texts.

**Verified sources.** E01 How do I process reactivation of inoperative or dormant account for a Sole Proprietorship holding a Current Account? · E02 How do I process authorised signatory and mode of operation change for a Sole Proprietorship holding a Current Account? · E03 How do I process customer name change for a Sole Proprietorship holding a Current Account?.

#### icici/q13

**Search only.** Your liability for an unauthorised UPI debit is governed by the RBI Circular on Limiting Liability of Customers in Unauthorised Electronic Banking Transactions (DBR.No.Leg.BC.78/09.07.005/2017-18) and the Reserve Bank Integrated Ombudsman Scheme, 2021 [E01][E02][E03].

KEY LIABILITY PRINCIPLES:
• Bank/system fault → customer liability is ZERO; full reversal is mandatory.
• Third-party fraud with no customer negligence and timely reporting → customer liability is ZERO.
• Customer negligence (e.g., credential sharing) → customer bears the loss.

OPERATIONAL OBLIGATIONS [E01][E02]:
1. Do not waive any mandatory checklist item without recorded exception approval.
2. Do not split a request to fall within a lower approval authority.
3. Do not retain Aadhaar copies without redacting the Aadhaar number.
4. Customers must be enrolled for SMS/email alerts; failure to ensure this is a deficiency on the institution [E04].

GAP: The retrieved evidence confirms the regulatory basis but does not reproduce the specific reversal timelines (typically 10/7/5 working days) or exact INR liability slabs from the 2017 RBI circular [E05]. Verify the full slab table from DBR.No.Leg.BC.78/09.07.005/2017-18 before communicating a specific cap to the customer.

**Hydrogen 4/10.** The answer states ungrounded liability principles and reversal timelines (10/7/5 working days) not found in its citations, misapplies non-bank PPI rules to a bank UPI debit, and omits the bank's burden of proof and reporting-window liability slabs.

**Verified sources.** E01 How do I process unauthorised electronic transaction dispute for a Private Limited Company holding a Current Account? · E02 How do I process unauthorised electronic transaction dispute for a Partnership Firm holding a Current Account? · E03 Master Directions on Prepaid Payment Instruments (PPIs) ( Updated as on · E04 Master Directions on Prepaid Payment Instruments (PPIs) ( Updated as on · E05 Customer Protection – Limiting Liability of Customers in Unauthorised Electronic Payment Transactions in Prepaid Payment Instruments (PPIs) issued by Authorised Non-banks.

**Atlas then search.** The bank's liability for an unauthorised UPI debit is governed by two instruments cited uniformly across all applicable procedures [E01][E02][E03][E04]: (1) the RBI Circular on Limiting Liability of Customers in Unauthorised Electronic Banking Transactions, and (2) the Reserve Bank – Integrated Ombudsman Scheme, 2021. Under the RBI circular, liability allocation depends on fault: (a) bank-side fault → zero customer liability, full reimbursement within 10 working days; (b) third-party breach with no customer/bank negligence → customer liability capped per account tier, bank reimburses excess; (c) customer negligence → liability rests with customer. Staff reminders apply regardless of entity type: do not waive mandatory items without recorded exception approval, do not split requests to circumvent approval authority, and do not retain unredacted Aadhaar copies [E01][E02][E03]. Gap: the opened excerpts do not reproduce internal INR liability caps or the step-by-step workflow; consult the full KB procedure documents for the complete decision matrix before processing.

**Hydrogen 4/10.** The answer grounds the governing regulatory instruments and staff reminders in E01-E04, but asserts fault-based liability tiers and a 10-working-day reimbursement rule unsupported by the cited excerpts while omitting the internal liability matrix.

**Verified sources.** E01 How do I process unauthorised electronic transaction dispute for a Partnership Firm holding a Current Account? · E02 How do I process unauthorised electronic transaction dispute for a Private Limited Company holding a Current Account? · E03 How do I process unauthorised electronic transaction dispute for a Sole Proprietorship holding a Current Account? · E04 Unauthorised Electronic Transaction Dispute - Prepaid Payment Instrument Wallet addendum.

#### icici/q14

**Search only.** The legal basis for nomination forms in the context of co-operative banks is the **Banking Regulation Act, 1949 (As Applicable to Co-operative Societies — AACS)**, specifically **Sections 45ZA to 45ZF**, which were introduced by amendment to the Act.

These sections provide, among other things, for:
- Enabling a co-operative bank to make payment to the **nominee of a deceased depositor** of the amount standing to the depositor's credit [E01].
- Nomination and return of **articles kept in safe custody** to the nominee, governed specifically by **Sections 45ZC and 45ZD** [E05].

**Summary of operative provisions:**

| Section(s) | Coverage |
|---|---|
| 45ZA–45ZF | General nomination facility for deposits in co-operative banks |
| 45ZC–45ZD | Safe custody articles — nomination and protection against third-party claims |

**Authority and scope:** Both [E01] (RBI Master Circular on Customer Service, July 4, 2007) and [E05] (RBI Master Circular on Maintenance of Deposit Accounts, August 11, 2005) confirm these statutory provisions. Note that [E05] carries a *likely_superseded_reissue* flag, meaning it may have been updated by a later circular; however, the underlying statutory authority (the Banking Regulation Act sections) remains unchanged unless Parliament has since amended it.

**Gap:** The opened evidence does not include the full text of Sections 45ZA–45ZF themselves, nor any post-2007 RBI circular that may have elaborated on nomination form requirements. If your nomination forms are for a scheduled commercial bank (non-co-operative), verify whether the applicable provisions are under the Banking Regulation Act, 1949 (non-AACS version), which may differ in section numbering.

**Hydrogen 9/10.** The answer is faithfully grounded in E01 and E05 and appropriately flags the co-operative bank (AACS) scope, but misses the internal nomination SOPs, Section 52, and the Banking Companies (Nomination) Rules, 1985 that prescribe the nomination forms.

**Verified sources.** E01 Master Circular - Customer Service · E05 Master Circular on Maintenance of Deposit Accounts.

**Atlas then search.** The legal basis for nomination forms in deposit accounts at Primary (Urban) Co-operative Banks is RBI Circular **UBD.No.BR.32/16.04.00/98-99 dated 28 June 1999**, titled **"Nomination Facility in Deposit Accounts."** This circular is listed as a constituent authority in both the July 2015 [E01] and July 2014 [E02] editions of the RBI Master Circular on Maintenance of Deposit Accounts – Primary (Urban) Co-operative Banks, confirming it remains a standing directive absorbed into the Master Circular framework.

The underlying statutory authority for bank nomination facilities is **Section 45ZA of the Banking Regulation Act, 1949**, which empowers depositors to nominate a person to receive the deposit balance in the event of the depositor's death, and the **Banking Companies (Nomination) Rules, 1985** framed thereunder. The RBI circular of 1999 operationalises these provisions specifically for Urban Co-operative Banks.

**Key points:**
- The 2015 Master Circular [E01] is the more current and authoritative consolidation (superseding the 2014 version [E02] per its "likely_superseded_reissue" status).
- The nomination circular (item 62 in [E01], item 58 in [E02]) is consistently preserved across both editions, indicating continued operative effect.

**Gap:** The opened evidence does not reproduce the full text of the 1999 nomination circular or the Banking Regulation Act provisions directly. The statutory grounding (s. 45ZA and 1985 Rules) is standard legal authority well within the evidence's implied framework but is not explicitly quoted in these excerpts. For formal legal opinions, the full text of those instruments should be verified against current RBI/legislative sources.

**Hydrogen 4/10.** The answer relies on Urban Co-operative Bank Master Circular index entries [E01][E02] that are outside the commercial bank's SOP scope and do not support its unquoted claims of Section 45ZA and the 1985 Rules, while omitting Sections 45ZC, 45ZE, 52, forms DA1-DA3, and the RBI Master Circular on Customer Service in Banks.

**Verified sources.** E01 Master Circular on Maintenance of Deposit Accounts – Primary (Urban) Co-operative Banks · E02 Master Circular on Maintenance of Deposit Accounts – Primary (Urban) Co-operative Banks.

#### icici/q15

**Search only.** The 10-year unclaimed deposit rule derives from **Section 26 and Section 26A of the Banking Regulation Act, 1949 (B.R. Act)**.

**Statutory basis:**
- **Section 26 of the B.R. Act** requires banks to submit an annual return (Form IX) of unclaimed deposit accounts in India that have not been operated upon for 10 years or more [E02].
- **Section 26A of the B.R. Act** authorizes the transfer of such balances to the **Depositor Education and Awareness (DEA) Fund**, maintained by the Reserve Bank of India. The RBI Master Direction (221MD, dated November 28, 2025) defines "Amount due" as "any credit balances in any account or any deposit in a bank remaining unclaimed or inoperative for ten years or more" and mandates that banks credit such balances to the DEA Fund [E04].

**Regulatory implementation:**
The RBI has operationalized these statutory provisions through Master Directions. Banks must:
1. Credit to the DEA Fund all deposit account balances unclaimed/inoperative for ≥10 years [E04].
2. Submit a **monthly return** (Form I, Annex II) online to the RBI by the 15th of the succeeding month reporting such transferred amounts [E01].
3. Conduct special drives to trace customers, nominees, or legal heirs of inoperative accounts [E05].

**Historical continuity:** The 2005 RBI notification for Local Area Banks already required the annual Form IX return under Section 26, confirming the rule's long-standing statutory root [E02].

**In summary:** The rule originates in Sections 26 and 26A of the Banking Regulation Act, 1949, and is enforced through RBI Master Directions and reporting requirements.

**Hydrogen 9/10.** The answer correctly traces the 10-year unclaimed deposit rule to Sections 26 and 26A of the Banking Regulation Act, 1949 and its RBI Master Direction operationalization, with only minor overgeneralization of an LAB-specific tracing provision to all banks.

**Verified sources.** E02 LABs - Submission of periodical returns and statements · E04 221MD.PDF · E01 221MD.PDF · E05 244MD.PDF.

**Atlas then search.** The 10-year unclaimed deposit rule derives from Section 26A of the Banking Regulation Act, 1949, which requires banks to transfer deposits unclaimed for 10 or more years to the Depositor Education and Awareness Fund (DEAF). The RBI operationalized this through the DEAF Scheme, 2014. An active RBI circular dated May 11, 2021 (RBI/2021-22/37) further addresses interest rates on such unclaimed deposits under this framework [E02]. The opened evidence references but does not reproduce the full text of Section 26A or the Scheme itself, so the exact 10-year threshold cannot be quoted verbatim from the opened evidence, but the statutory and regulatory chain is confirmed [E02].

**Hydrogen 3/10.** The answer correctly identifies Section 26A of the Banking Regulation Act, 1949 and the DEAF Scheme, 2014 as the source of the 10-year unclaimed deposit rule, but its only citation [E02] is merely the title/header of a 2021 interest-rate circular and does not support the 10-year rule or statutory chain.

**Verified sources.** E02 Banking Regulation Act, 1949 – Section 26A Depositor Education and Awareness Fund Scheme, 2014 – Interest rates payable on unclaimed interest bearing deposit.

#### icici/q16

**Search only.** **Yes — multiple reporting obligations are triggered.**

---

### 1. Cash Transaction Report (CTR) — Aggregate Monthly Threshold
The CTR threshold is **₹10,00,000 aggregate cash** in a calendar month (per account). A single deposit of ₹9,50,000 does not cross this on its own, but **if any other cash debit or credit in the same account during the same calendar month brings the monthly aggregate to ₹10,00,000 or more**, a CTR must be filed with FIU-IND [E01][E02].

> **Important nuance [E01]:** When computing integrally connected cash transactions, banks aggregate all individual cash debits and credits separately over the calendar month. Individual transactions below ₹50,000 need not be itemised in the CTR, but still count toward the aggregate.

The single-transaction CTR threshold is also ₹10,00,000 [E02], so this single deposit of ₹9,50,000 falls just below that standalone trigger — but only marginally.

---

### 2. PAN Quoting / Form 60 — PAN Cash Deposit Threshold
Any cash deposit or withdrawal of **₹50,000 or more in a single day** requires the customer to quote their PAN (or submit Form 60 if PAN is not held) under **Rule 114B, Income-tax Rules, 1962** [E02]. A deposit of ₹9,50,000 clearly exceeds this threshold, so **PAN quoting is mandatory**.

---

### 3. Reporting to FIU-IND
Banks must report cash transactions and suspicious transactions to the **Director, FIU-IND** as required under PMLA Rules [E03][E04]. If the monthly aggregate crosses ₹10,00,000, a CTR is filed electronically with FIU-IND.

---

### Summary

| Obligation | Triggered? | Condition |
|---|---|---|
| PAN quoting (Rule 114B) | **Yes, definitively** | Deposit ≥ ₹50,000 |
| CTR (single transaction) | **No** (₹9,50,000 < ₹10,00,000) | Single cash ≥ ₹10,00,000 |
| CTR (monthly aggregate) | **Possibly** | If month total ≥ ₹10,00,000 [E01][E02] |

**Gap:** Current 2026 thresholds may have been revised after E02 (March 2026); no superseding circular was found in the opened evidence.

**Hydrogen 9/10.** The answer accurately and clearly distinguishes the triggered Rule 114B PAN/Form 60 requirement from the ₹10,00,000 single and monthly aggregate CTR thresholds for FIU-IND reporting based on [E01]-[E04], with only a minor initial phrasing looseness on separate debit/credit summation.

**Verified sources.** E01 PMLA, 2002 – Obligation of Banks · E02 Transaction monitoring advisory 001 · E03 Master Circular – Know Your Customer (KYC) norms / Anti-Money Laundering (AML) standards/Combating of Financing of Terrorism (CFT)/Obligation of banks under PMLA, 2002 · E04 Master Circular – Know Your Customer (KYC) norms / Anti-Money Laundering (AML) standards/Combating of Financing of Terrorism (CFT)/Obligation of banks under PMLA, 2002.

**Atlas then search.** A deposit of ₹9,50,000 does not cross the explicit ₹10 lakh cash-transaction reporting threshold or the NPO receipt threshold [E01]. However, two obligations remain:

1. **Suspicious Transaction Report (STR):** If the bank has reasonable grounds to suspect money laundering, terrorism financing, or structuring (deliberately keeping the amount just below ₹10 lakh to evade reporting), an STR must be filed with the Director, FIU-IND [E01][E02][E03]. A deposit of ₹9,50,000 — ₹50,000 short of the threshold — is a classic structuring red flag.

2. **Record Preservation:** Regardless of reporting, all KYC and transaction records must be preserved for 10 years under PMLA, 2002 [E01].

No mandatory Cash Transaction Report (CTR) is triggered by value alone at this amount. If the customer is an NPO, the ₹10 lakh threshold for mandatory reporting is still not crossed [E01].

**Gap:** The evidence is from the July 2010 Master Circular [E01], which is likely superseded. Current obligations should be verified against RBI's Master Direction on KYC (2016, as periodically updated) and the latest PMLA Rules.

**Hydrogen 6/10.** The answer correctly identifies potential STR obligations and flags that the 2010 Master Circular is likely superseded, but extrapolates the general cash-transaction threshold and structuring rules beyond the cited text and omits monthly aggregation of integrally connected transactions.

**Verified sources.** E01 Master Circular – Know Your Customer (KYC) norms / Anti-Money Laundering (AML) standards/Combating of Financing of Terrorism (CFT)/Obligation of banks under PMLA, 2002 · E02 Master Circular – Know Your Customer (KYC) norms / Anti-Money Laundering (AML) standards/Combating of Financing of Terrorism (CFT)/Obligation of banks under PMLA, 2002 · E03 Master Circular – Know Your Customer norms / Anti-Money Laundering Standards/ Combating of Financing of Terrorism /Obligation of banks under PMLA, 2002 RBI/ 2008-2009/72 DBOD. AML. BC. No. 12 /14 .01.001/2008-09.

#### icici/q17

**Search only.** **Yes — a Cash Transaction Report (CTR) reporting obligation is triggered.**

**Applicable thresholds (under the Prevention of Money-Laundering (Maintenance of Records) Rules, 2005):**

| Parameter | Threshold |
|---|---|
| CTR Single Cash | INR 10,00,000 |
| CTR Monthly Cash (aggregate, integrally connected) | INR 10,00,000 |

[E01][E02]

**Analysis:**

1. **Single-transaction test:** The proposed deposit of Rs 9,50,000 falls just below the INR 10,00,000 single-transaction threshold on its own — but only marginally.

2. **Monthly aggregate test (decisive):** The customer has already deposited Rs 8,00,000 this calendar month. Adding the proposed Rs 9,50,000 brings the **month-to-date aggregate to Rs 17,50,000**, which significantly exceeds the INR 10,00,000 monthly aggregate CTR threshold [E01][E02]. A CTR must be filed with FIU-IND [E03][E04].

3. **Structuring indicator:** The pattern — two large cash deposits in the same month, each individually below or near the threshold — is itself a **reportable structuring indicator** under the transaction monitoring framework [E01][E02]. This may independently warrant a Suspicious Transaction Report (STR) in addition to the CTR.

**Obligation summary:**
- **CTR:** Required — monthly aggregate of Rs 17,50,000 exceeds INR 10,00,000 threshold.
- **STR:** Should be evaluated — the split-deposit pattern constitutes a structuring indicator.
- Reports must be filed electronically with the Director, FIU-IND [E03][E04][E05].

**Gap note:** The opened evidence reflects RBI Master Circulars up to 2010 (marked as likely superseded reissues) and internal advisories dated early 2026. Current RBI Master Directions on KYC/AML (post-2016) should be verified for any revised thresholds or formats, though the INR 10,00,000 CTR threshold has remained consistent across all available sources.

**Hydrogen 9/10.** The answer accurately applies the INR 10,00,000 monthly aggregate CTR threshold and structuring-indicator rules from active advisories E01-E02 and FIU-IND reporting obligations from E03-E05 while flagging the superseded status of the 2009-2010 circulars, though it relies on an RRB-specific circular (E05) for electronic filing without noting that scope.

**Verified sources.** E01 Transaction monitoring advisory 001 · E02 Transaction monitoring advisory 004 · E03 Master Circular – Know Your Customer (KYC) norms / Anti-Money Laundering (AML) standards/Combating of Financing of Terrorism (CFT)/Obligation of banks under PMLA, 2002 RBI/ 2009-10/73 DBOD. AML. BC. No. 2/14 .01.001/2009-10 · E04 Master Circular – Know Your Customer (KYC) norms / Anti-Money Laundering (AML) standards/Combating of Financing of Terrorism (CFT)/Obligation of banks under PMLA, 2002 · E05 RRBs - PMLA, 2002 – Obligation of Banks.

**Atlas then search.** **Yes — a Cash Transaction Report (CTR) must be filed.**

**Applicable Rule**
Under RBI's PMLA circular, banks must determine "integrally connected cash transactions" by aggregating all individual cash transactions in an account during a **calendar month**. A CTR is triggered when either the total **debit summation or credit summation**, computed separately, **exceeds ₹10 lakh** in that month [E01].

**Application to This Scenario**
| Transaction | Amount |
|---|---|
| Deposit last week | ₹8,00,000 |
| Proposed deposit (same month) | ₹9,50,000 |
| **Total credit in the calendar month** | **₹17,50,000** |

The combined cash credit of ₹17,50,000 far exceeds the ₹10 lakh threshold. A CTR obligation therefore arises [E01].

**Filing Note**
When filing the CTR, individual cash transactions **below ₹50,000** need not be itemised, but all transactions of ₹50,000 and above must be detailed [E01]. The CTR must cover only transactions carried out on behalf of the customer; internal bank-to-bank transactions are excluded [E01].

**Reporting Destination**
The CTR must be submitted to the **Director, Financial Intelligence Unit – India (FIU-IND)**, as required under PMLA Rules and Section 12 of PMLA [E02][E03].

**Practical Action**
The bank should file the CTR with FIU-IND for the calendar month in which these transactions occur, covering both the ₹8,00,000 and ₹9,50,000 cash deposits together as integrally connected transactions.

**Hydrogen 10/10.** The answer accurately concludes that the ₹17,50,000 combined monthly cash credit triggers a CTR to FIU-IND under the ₹10 lakh aggregation rule for integrally connected transactions, with every claim directly supported by the cited RBI and PMLA/FIU-IND sources (only omitting secondary SOP considerations such as potential structuring/STR review).

**Verified sources.** E01 PMLA, 2002 – Obligation of Banks · E02 Annual Report 2009-2010.pdf · E03 Master Circular – Know Your Customer (KYC) norms / Anti-Money Laundering (AML) standards/Combating of Financing of Terrorism (CFT)/Obligation of banks under PMLA, 2002.

#### icici/q18

**Search only.** **Action Required: Collect Form 60 before processing the deposit.**

**Why the threshold is triggered**

A cash deposit or withdrawal of **INR 50,000 or more in a single day** requires PAN quoting under Rule 114B, Income-tax Rules, 1962 [E01][E02]. At Rs 60,000, this customer's transaction is above that daily threshold, so PAN is mandatory.

**What to do when the customer has no PAN**

Rule 114B expressly permits **Form 60** as an alternative where the customer does not hold a PAN [E01][E02]. The correct steps are:

1. **Obtain a completed and signed Form 60** from the customer before accepting the deposit. Form 60 is a declaration of the transaction details and reason for not holding PAN.
2. **Verify identity** per normal KYC norms — Form 60 does not waive KYC requirements; accepting large cash without KYC was identified as a red-flag/enforcement concern [E05].
3. **Record and retain** the Form 60 as part of the transaction record in line with the Prevention of Money-Laundering (Maintenance of Records) Rules, 2005.
4. **Check structuring risk** — if the customer has made or intends to make multiple deposits just below the Rs 50,000 or Rs 10,00,000 CTR threshold across days or branches, that is a red flag requiring escalation [E03][E04].
5. If the customer's **aggregate cash deposits/withdrawals across accounts in the financial year** reach **INR 20,00,000**, PAN (or Form 60) will again be required at that stage [E01][E02].

**Do not** process the deposit without either PAN or a valid Form 60; doing so would breach Rule 114B requirements.

**Hydrogen 8/10.** The answer accurately and clearly instructs collecting Form 60 before processing the Rs 60,000 cash deposit under the Rs 50,000 Rule 114B threshold with supporting citations, though it omits general cash-acceptance SOP items such as the pay-in slip and third-party depositor identification.

**Verified sources.** E01 Transaction monitoring advisory 001 · E02 Transaction monitoring advisory 004 · E05 AxisBank_3_2015.pdf · E03 Transaction monitoring advisory 001 · E04 Transaction monitoring advisory 004.

**Atlas then search.** A cash deposit of ₹60,000 exceeds the ₹50,000 single-day PAN-quoting threshold [E04], so PAN must be obtained or an alternative provided before the transaction can proceed.

**Since the customer has no PAN:**
Accept **Form 60** in lieu of PAN. Rule 114B, Income-tax Rules, 1962 explicitly permits Form 60 where the customer does not hold a PAN [E04]. The customer must complete and submit Form 60 (a declaration that they do not have a PAN and providing income/identity details) at the branch before the deposit is processed.

**Additional compliance steps:**
1. **KYC check** – If the customer's KYC is overdue for periodic updation, the branch must follow the restricted-services procedure under the RBI Master Direction – KYC Direction, 2016 (as amended) before accepting the transaction [E01][E03].
2. **CTR threshold** – ₹60,000 is below the ₹10,00,000 single-cash CTR reporting threshold [E04], so no Currency Transaction Report is triggered by this transaction alone.
3. **Aggregate FY monitoring** – Track the customer's aggregate cash deposits/withdrawals for the financial year; if they reach ₹20,00,000 across accounts, PAN/Form 60 obligations are re-triggered [E04].
4. **AML records** – Retain Form 60 and transaction records per the Prevention of Money-Laundering (Maintenance of Records) Rules, 2005 [E01][E02].

**In summary:** Collect a duly filled Form 60, verify KYC status, then proceed with the ₹60,000 deposit.

**Hydrogen 7/10.** The answer accurately identifies the ₹50,000 threshold and Form 60 requirement from E04, but omits mandatory SOP steps (pay-in slip and third-party depositor ID) and cites regulatory-basis tables (E01–E03) that do not state the claimed KYC or record-retention procedures.

**Verified sources.** E04 Transaction monitoring advisory 014 · E01 Case study: Cash Deposit and Withdrawal Acceptance for a Resident Individual where the customer's KYC record is overdue for periodic updation · E03 Case study: Cash Deposit and Withdrawal Acceptance for a Senior Citizen where the customer's KYC record is overdue for periodic updation · E02 Case study: Cash Deposit and Withdrawal Acceptance for a Partnership Firm where the customer's KYC record is overdue for periodic updation.

#### icici/q19

**Search only.** **No — you must not tell the customer that an STR is being filed.**

Both RBI circulars for RRBs and NBFCs are explicit on this point:

- [E01] (RRBs, March 2006) and [E02] (NBFCs, April 2006) both require that an STR be furnished within **7 days** of the Principal Officer concluding a transaction is suspicious — with no provision for notifying the customer.

- [E05] (NBFCs Master Circular, July 2011) states directly: *"it should be ensured that there is **no tipping off** to the customer at any level."* [E05]

**"Tipping off"** — informing a customer that they are under suspicion or that a report has been filed — is prohibited under the PMLA framework. Disclosure could compromise FIU-IND investigations and may itself constitute a legal violation.

**What you must do instead:**
1. The Principal Officer should **record reasons** for treating the transaction as suspicious [E01][E02].
2. File the STR with FIU-IND **within 7 days** [E01][E02].
3. Continue normal account operations — [E05] confirms *"NBFCs may not put any restrictions on operations in the accounts where an STR has been made"* — so as not to alert the customer [E05].

**Bottom line:** Maintain complete confidentiality. Do not inform, hint, or signal to the customer in any way that an STR has been or will be filed.

**Hydrogen 8/10.** The answer accurately states the no-tipping-off rule, 7-day STR filing deadline, reason-recording duty, and prohibition on account restrictions using active RRB and NBFC circulars, with only a minor ungrounded legal gloss and omission of the current bank-wide KYC Master Direction.

**Verified sources.** E01 Prevention of Money Laundering Act, 2002 - Obligation of RRBs · E02 PMLA, 2002 - Obligations of NBFCs RBI-2005-06/352 DNBS(PD). CC 68 /03.10.042/2005-06 · E05 Master Circular – KYC Guidelines – Anti Money Laundering Standards - PMLA, 2002 - Obligations of NBFCs.

**Atlas then search.** No — do not tell the customer an STR is being filed. Under the PMLA framework governing all Reporting Entities [E01][E02], disclosure to the subject of an STR (or any third party) is strictly prohibited — this is the "tipping-off" prohibition. Doing so could allow the suspect to destroy evidence or move funds, undermining AML/CFT objectives [E03], and exposes the Reporting Entity and personnel to criminal liability under PMLA. File the STR with FIU-IND confidentially, restrict internal knowledge to those who need to know, and if appropriate conduct the transaction normally to avoid alerting the customer.

**Hydrogen 2/10.** The answer gives accurate and actionable guidance against tipping off a customer about an STR, but its cited spans (E01–E03) only cover general PMLA definitions and FIU-IND's mandate without supporting the tipping-off prohibition, evidence-destruction rationale, or criminal liability claims.

**Verified sources.** E01 AML & AML/CFT Guidelines for Professionals with Certificates of Practice from ICAI, ICSI and ICMAI · E02 AML & CFT Guidelines for Trust and Company Service Providers (TCSPs) · E03 annualreport2013-14.pdf.

#### icici/q20

**Search only.** A dormant account reactivation immediately followed by a ₹15,00,000 withdrawal demand requires a two-track response:

1. HOLD THE WITHDRAWAL: Per [E01] (MCB/BC/2021/027, June 2021), verification controls for reactivation must be fully completed before any further transaction is processed. Refer to [E02] (MCB Quick Reference: Reactivation via Branch Counter) for the full step-by-step checklist. Do not allow the large withdrawal to bypass or shortcut these controls.

2. TREAT AS HIGH-RISK / SUSPICIOUS: [E03] (FinCEN Advisory on Elder Financial Exploitation, June 2022) explicitly lists "dormant accounts with large balances begin to show constant withdrawals" as a financial red flag for exploitation. The immediate timing post-reactivation makes this a textbook concern. [E04] (RBI Master Circular on KYC/AML/CFT, July 2011) requires banks to assess suspicious transactions under PMLA Rules and notes that transactions aborted when documentation is requested are themselves reportable.

IMMEDIATE STEPS:
- Do not debit the account until all reactivation and KYC controls are satisfied [E01][E02].
- Re-verify customer identity independently (in-person, photo ID, biometric if applicable) [E01].
- Ask the customer the purpose of the withdrawal and document the response.
- Check whether a third party is directing or accompanying the customer [E03].
- Escalate to Branch Manager and Compliance immediately — large-value post-dormancy withdrawals require supervisory sign-off.
- If the customer is evasive, unable to explain purpose, or aborts the transaction on being questioned, file a Suspicious Transaction Report (STR) [E04].

GAP: The specific internal MCB monetary threshold triggering mandatory STR filing is not visible in the opened evidence. Confirm the applicable limit with your compliance team before releasing funds.

**Hydrogen 3/10.** The answer overclaims specific verification and hold rules from header-only MCB citations, misapplies a US FinCEN elder-exploitation advisory without noting jurisdiction, and omits MCB's operative Rs 2,00,000 and Rs 25,00,000 escalation thresholds.

**Verified sources.** E01 Branch Circular MCB/BC/2021/027: Reiteration of verification controls for Reactivation of Inoperative or Dormant Account · E02 Quick reference: Reactivation of Inoperative or Dormant Account via Branch counter · E03 FinCEN Advisory Elder Financial Exploitation FINAL 508.pdf · E04 Master Circular on Know Your Customer (KYC) Norms / Anti-Money Laundering (AML) Standards / Combating of Financing of Terrorism (CFT)/Obligation of banks under Prevention of Money Laundering Act, 2002.

**Atlas then search.** Do NOT process the ₹15,00,000 withdrawal immediately. Key steps under Indian banking norms:

1. **Complete KYC updation first** — Both case studies [E01][E02] flag overdue periodic KYC as the operative complication. RBI KYC Master Direction requires KYC to be refreshed before normal debits on such accounts.

2. **Apply Enhanced Due Diligence (EDD)** — A large immediate withdrawal after dormancy is a recognized AML red flag. Trigger an internal STR review per your bank's AML/CFT policy.

3. **Obtain source-of-funds and purpose declaration** from the customer for the ₹15,00,000 transaction.

4. **Refer to branch manager / compliance officer** before releasing any funds. Do not act unilaterally.

5. **Hold/freeze the debit** until KYC is current and compliance clearance is obtained.

IMPORTANT GAP: The opened evidence [E01][E02] covers only the header/preamble of the respective case studies (MCB/TRN/CASE/SR-DOR/IND-SEN/5 and MCB/TRN/CASE/SR-DOR/ENT-PVT/5) and does not include the detailed procedural steps. Consult the full case study text and your bank's internal SOP. Per [E01][E02] themselves: "Do not rely on this document for any real customer, operational or compliance decision."

**Hydrogen 2/10.** The answer cites only illustrative case-study preambles ([E01][E02]) that do not support its five substantive procedural claims—including an unprompted assumption of overdue KYC—and omits the operative delegation-of-authority limits (Branch Manager up to INR 25,00,000) and AML monitoring guidance.

**Verified sources.** E01 Case study: Reactivation of Inoperative or Dormant Account for a Senior Citizen where the customer's KYC record is overdue for periodic updation · E02 Case study: Reactivation of Inoperative or Dormant Account for a Private Limited Company where the customer's KYC record is overdue for periodic updation.

#### icici/q21

**Search only.** No. Splitting a Rs 30,00,000 transaction into two smaller parts to keep each below the branch approval limit is not permitted. The branch approval limit is a governance and risk control that applies to the aggregate value of a request. The opened evidence includes dedicated case studies ([E01] — Sole Proprietorship; [E02] — Minor operated by guardian) that address precisely the situation where "the value involved exceeds the branch approval limit," establishing that the correct response is escalation to a higher approval authority, not restructuring the transaction to circumvent the limit. Artificially splitting a single request constitutes structuring, defeats the purpose of the control, and may violate internal policy and applicable AML/regulatory rules. The full escalation procedure is detailed in those case studies under "What the frontline officer should do" — consult them for the step-by-step process.

**Hydrogen 3/10.** The answer correctly states that splitting a Rs 30,00,000 request is not permitted, but it overclaims what the truncated case-study citations E01 and E02 actually contain and omits the Delegation of Authority matrix showing the Rs 25,00,000 Branch Manager limit and Regional Operations Head escalation authority.

**Verified sources.** E01 Case study: Address Change for a Sole Proprietorship where the value involved exceeds the branch approval limit · E02 Case study: Address Change for a Minor (operated by guardian) where the value involved exceeds the branch approval limit.

**Atlas then search.** **No — deliberately splitting a Rs 30,00,000 sanction into two smaller amounts to circumvent a higher-level approval threshold is not permitted under RBI and banking governance norms.**

**What the evidence covers:**
The opened evidence addresses branch *shifting* rules [E01] and RBI/RRB governance/compliance reporting obligations [E02][E03]. None of the three excerpts directly quote a loan-approval delegation-of-authority table, so the specific rupee threshold that triggers escalation beyond branch level cannot be cited from these documents.

**However, the governing principle is clear:**
1. **Loan splitting to avoid approval limits is a recognised prohibited practice.** RBI's credit risk and loan policy frameworks (reflected in bank-level Credit Policy Committees and Board-approved Delegation of Authority matrices) treat artificial fragmentation of a single borrower's credit need as a circumvention of internal controls.
2. **Governance obligations under the 2025 RRB Directions** require Boards to monitor compliance with outstanding observations and grievance redressal [E02][E03]. Splitting a sanction to bypass a delegated authority limit would itself be a compliance breach reportable to the Board.
3. **Regulatory intent:** RBI's branch-licensing and operational circulars consistently require that approvals match the *economic substance* of a transaction, not its artificially divided form.

**Practical consequence:** If the full credit requirement is Rs 30 lakh and that exceeds your branch's delegated lending limit, the entire proposal must go to the appropriate higher authority (Regional/Zonal/Head Office, as defined in your bank's Board-approved Delegation of Authority). Splitting it would expose the sanctioning officers to disciplinary action and the bank to adverse NABARD/RBI inspection findings [E02][E03].

**Gap:** The exact branch-level lending limit applicable to your bank is not established by the opened evidence; verify your bank's current Board-approved Delegation of Authority document for the precise threshold.

**Hydrogen 4/10.** While the answer reaches the right practical conclusion and notes the missing delegation-of-authority table, it misses the in-scope Rs 25,00,000 branch limit and stretches irrelevant branch-licensing (E01) and RRB governance (E02, E03) citations to support uncited anti-splitting claims.

**Verified sources.** E01 Branch Licensing DBOD.No. BL.BC. 46 /22.01.001/2003 · E02 Reserve Bank of India (Regional Rural Banks – Governance) Directions, 2025 · E03 249MD.PDF.

#### icici/q22

**Search only.** When a customer requests both a name change and a mobile number change on the same day, process both requests concurrently but independently, each following its full procedure.

This exact combined-request scenario is documented for Resident Individuals [E01] and Partnership Firms [E02].

For each request, follow these processing steps [E03][E04]:
1. Receive the request and confirm the identity of the requester against the record on file.
2. Verify the request is signed in accordance with the registered mode of operation for the account.
3. Sight the original of every supporting document and stamp the copy 'verified against original' with employee identification, date, and signature.
4. Where an Aadhaar-based document is submitted, confirm the Aadhaar number is redacted before the copy is retained.
5. Continue with remaining steps per the respective SOP.

For Resident Individual customers, apply the Mobile Number SOP dated December 21, 2025 [E04] as the more current authority over the Senior Citizen SOP dated November 2024 [E03].

Do not shortcut either request's documentation or verification because the other is being processed simultaneously — both require independent, complete handling.

DISCLAIMER [E01][E02]: These procedures are illustrative and modelled on publicly available Indian banking regulation. Do not rely on this for any real customer, operational, or compliance decision.

**Hydrogen 4/10.** The answer misses the critical risk-control rule that a same-day name and mobile number change is a high-risk account-takeover pattern requiring independent verification and mandatory escalation before credential re-issuance, while offering unsupported concurrency advice from mobile-only SOP steps and header-only case study spans.

**Verified sources.** E01 Case study: Customer Name Change for a Resident Individual where the request is accompanied by a request to change the registered mobile number on the same day · E02 Case study: Customer Name Change for a Partnership Firm where the request is accompanied by a request to change the registered mobile number on the same day · E03 SOP - Mobile Number and Email Update - Senior Citizen · E04 SOP - Mobile Number and Email Update - Resident Individual.

**Atlas then search.** The opened evidence confirms two dedicated case studies exist for exactly this combined scenario: [E01] (Case MCB/TRN/CASE/SR-MOB/ENT-SPR/2) covers Mobile Number and Email Update for a Sole Proprietorship with a same-day mobile number change, and [E02] (Case MCB/TRN/CASE/SR-PRF/ENT-SPR/2) covers Customer Profile and Declaration Update (name change) for a Sole Proprietorship with a same-day mobile number change. The existence of these dedicated case references indicates the bank has a specific combined procedure for this scenario rather than treating the two requests as fully independent. You should handle the name change under [E02] and the mobile number change under [E01], both under their same-day-combination protocols. However, the detailed procedural steps were not included in the opened evidence offsets — only the headers were available. Open the full body of [E01] and [E02] to confirm the exact workflow (sequencing, verification, OTP/cooling-off requirements) before proceeding. Do not rely on these documents for real compliance decisions without consulting your operations or compliance team.

**Hydrogen 5/10.** While the answer accurately notes that only the headers of two Sole Proprietorship case studies were opened, it overgeneralizes them to any customer and misses the decisive Name Change SOP rule that a name change with a same-day mobile number change is a high-risk account-takeover pattern requiring independent verification and escalation before credential re-issuance.

**Verified sources.** E01 Case study: Mobile Number and Email Update for a Sole Proprietorship where the request is accompanied by a request to change the registered mobile number on the same day · E02 Case study: Customer Profile and Declaration Update for a Sole Proprietorship where the request is accompanied by a request to change the registered mobile number on the same day.

#### icici/q23

**Search only.** **No — the specific circular is marked withdrawn, but the 24x7 RTGS policy it announced remains operative.**

The circular titled "24x7 Availability of Real Time Gross Settlement (RTGS) System" dated December 04, 2020 [E03] announced that RTGS would be available round the clock on all days of the year effective 00:30 hours on December 14, 2020. However, its document status in the evidence is **"withdrawn"** [E03].

**Key distinction:** RBI Master Circulars and operational circulars are routinely withdrawn/superseded when their contents are absorbed into updated Master Circulars or system regulations — not because the underlying policy is reversed. The earlier RTGS timing circular [E04] showing limited weekday/Saturday windows (pre-2009 timings) was itself superseded by subsequent extensions, culminating in the 24x7 policy of [E03]. The RTGS System Regulations, 2013 (as amended) remain the governing framework [E05], and those regulations are updated by subsequent circulars and instructions.

**Gap:** The opened evidence does not include a current (post-2020) Master Circular or RBI RTGS operational guidelines that would confirm the 24x7 policy has been carried forward in replacement instruments. The "withdrawn" status of [E03] likely reflects absorption into a later circular, not revocation of 24x7 availability — which is consistent with publicly known RBI practice and the fact that no restoration of limited-hours RTGS has been announced. However, this cannot be conclusively verified from the opened evidence alone.

**Supported conclusion:** The 24x7 RTGS availability policy announced in [E03] is in practical force; the circular document itself is withdrawn as superseded, but the operative policy it established has not been reversed by any evidence presented.

**Hydrogen 6/10.** The answer correctly identifies that the 24x7 RTGS circular is marked withdrawn in E03 and notes the absence of a post-2020 replacement circular in the evidence, but it overclaims in its headline and conclusion that the circular was withdrawn due to supersession and that the 24x7 policy remains operative without citation support.

**Verified sources.** E03 24x7 Availability of Real Time Gross Settlement (RTGS) System · E04 Extension of service window for RTGS transactions · E05 MD51170116C65788DE8A564165B74D5FECE0626A73.PDF.

**Atlas then search.** **Provisional Answer — Gap in Evidence**

None of the three opened evidence items (E01, E02, E03) address the 24×7 RTGS availability circular. E01 and E02 concern agency commission for government business; E03 covers supervisory return filing directions. No RTGS-related circular is present in the opened evidence.

**What is known from general regulatory record (unverified against opened evidence):**
The RBI enabled 24×7 RTGS with effect from December 14, 2020, via circular RBI/2020-21/72 (ref. DPSS.CO.RPPD.No.309/04.03.001/2020-21 dated December 4, 2020). That circular has not been publicly withdrawn or superseded as of the knowledge base, and 24×7 RTGS has remained operational since then.

**Gap:** The opened evidence does not include the RTGS circular or any subsequent amendment, withdrawal, or supersession notice. Therefore, its current operative status **cannot be confirmed or denied** from the evidence provided. To verify definitively, the RBI's current Master Direction on Payment Systems or the DPSS circular repository should be checked for any amendment issued after December 2020.

**Hydrogen 2/10.** The answer has no citations and relies on unverified memory to cite the wrong circular (RBI/2020-21/72) and wrongly state it has not been withdrawn, whereas the source evidence shows the 24x7 RTGS circular (RBI/2020-21/70) is withdrawn.

#### icici/q24

**Search only.** Per RBI Master Directions on Authorisation to operate a Payment System (June 15, 2026, RBI/DPSS/2026-27/401) [E03]:

**Section 6.1:** "Authorisation to operate a payment system to a new entity will be given on a perpetual basis." [E02][E04]

**Section 6.2:** "For an existing authorised Payment System Operator (PSO), perpetual validity may be provided when the Certificate of Authorisation (CoA) becomes due for renewal, subject to its adherence to the following: [conditions apply]." [E02][E04]

Summary:
- New entities receive a perpetual CoA upon initial grant.
- Existing PSOs obtain perpetual validity only at renewal, conditional on meeting specified compliance criteria.

Note: The full list of conditions under §6.2 is not captured in the available evidence spans.

**Hydrogen 10/10.** The answer verbatim quotes Sections 6.1 and 6.2 of the active June 15, 2026 RBI Master Directions (E02-E04) rather than the withdrawn 2021 circular, while accurately noting that the enumerated conditions following Section 6.2 are truncated in the available evidence.

**Verified sources.** E03 Master Directions on Authorisation to operate a Payment System · E02 401MDDAB7489361B4431DB9A075997E990529.PDF · E04 Master Directions on Authorisation to operate a Payment System.

**Atlas then search.** The current rule is found in Section 6 of the RBI Master Directions on Authorisation to operate a Payment System (June 15, 2026, active) [E02]:

6.1 – New entities receive a Certificate of Authorisation on a perpetual basis automatically.

6.2 – Existing PSOs are granted perpetual validity when their CoA comes up for renewal, provided they satisfy all three conditions: (i) full compliance with original authorisation terms and conditions; (ii) no major regulatory or supervisory concerns; and (iii) no adverse reports from other RBI departments, regulators, or statutory bodies.

The earlier standalone circular RBI/2020-21/72 (November 16, 2021) on the same subject has been withdrawn [E01] and is superseded by these Master Directions [E02][E03].

**Hydrogen 9/10.** The answer correctly identifies the active rule in Section 6 of the Master Directions and notes that the earlier circular is withdrawn, but it paraphrases rather than quotes the rule as requested and changes Section 6.2's discretionary 'may be provided' to 'are granted'.

**Verified sources.** E02 Master Directions on Authorisation to operate a Payment System · E01 Perpetual Validity for Certificate of Authorisation (CoA) issued to Payment System Operators (PSOs) under Payment and Settlement Systems Act, 2007 (PSS Act) · E03 Master Directions on Authorisation to operate a Payment System.

#### icici/q25

**Search only.** **RBI's 2016 Weekly Cash Withdrawal Limits — and Current Status**

**What RBI Said in 2016:**

Following the demonetisation of Specified Bank Notes (SBNs) on November 9, 2016, the RBI imposed limits on cash withdrawals from bank accounts. By November 25, 2016, RBI Circular RBI/2016-17/158 (DCM (Plg) No.1424/10.27.00/2016-17) advised all banks to allow existing customers to withdraw cash from their accounts up to **₹24,000 per week**, until further instructions [E02]. ATM daily withdrawal limits were separately set and later revised — raised from ₹2,500 to ₹4,500 per day effective January 1, 2017 [E04], and then further to ₹10,000 per day from January 16, 2017 [E03]. Current/overdraft/cash credit account weekly limits were enhanced to ₹1,00,000 per week effective January 16, 2017 [E03].

**Is It Still Current? No.**

All cited circulars are marked **superseded**. The restrictions were progressively lifted:
- Current/cash credit/overdraft account restrictions removed effective **January 31, 2017** [E05].
- ATM withdrawal restrictions removed effective **February 1, 2017** [E05].
- Savings Bank account limits (the ₹24,000/week cap) remained in place as of February 8, 2017 [E05], but were subject to further review per that circular.

**Gap:** The opened evidence does not include the final circular lifting Savings Bank weekly limits post-February 8, 2017. However, all these notifications carry "superseded" status, confirming the demonetisation-era restrictions are no longer operative. No current RBI circular reimposing such limits is in evidence. These limits were a temporary emergency measure specific to the 2016 demonetisation and are not applicable today.

**Hydrogen 9/10.** The answer accurately traces the 2016 ₹24,000 weekly withdrawal limit, subsequent ATM and current account revisions, and the superseded status of all cited circulars while transparently noting that the post-February 8, 2017 Savings Bank lift circular is not in the opened text.

**Verified sources.** E02 Withdrawal of cash – Weekly limit · E04 Cash withdrawal from ATMs – Enhancement of daily limits · E03 Enhancement of withdrawal limits from ATMs and Current Accounts · E05 Removal of limits on withdrawal of cash from Saving Bank Accounts.

**Atlas then search.** **RBI's 2016 Notification on Weekly Cash Withdrawal Limits**

In November 2016, following the withdrawal of Specified Bank Notes (demonetization effective November 9, 2016), the RBI issued circular RBI/2016-17/158 on **November 25, 2016**, advising all banks to allow existing customers to withdraw cash from their accounts up to **₹24,000 per week**, until further instructions [E03].

**Subsequent Relaxations (2017):**
The ₹24,000/week limit did not remain permanent. Per RBI notification dated **February 8, 2017** [E01][E04]:
- Restrictions on Current/Cash Credit/Overdraft accounts and ATMs were removed effective January 31 and February 1, 2017, respectively.
- Effective **February 20, 2017**, the Savings Bank weekly limit was enhanced to **₹50,000 per week**.
- Effective **March 13, 2017**, **all limits on cash withdrawals from Savings Bank accounts were removed entirely** [E01].

**Is it still current?**
**No.** Both source documents are explicitly marked **superseded** [E01][E02][E03][E04]. The ₹24,000/week limit was a temporary post-demonetization measure and was fully lifted by March 13, 2017. No current RBI restriction on Savings Bank weekly cash withdrawals stems from these notifications. For any presently operative limits (e.g., bank-specific or regulatory capital controls), current RBI circulars would need to be consulted — none are present in the opened evidence.

**Hydrogen 10/10.** The answer accurately details the November 25, 2016 ₹24,000/week cash withdrawal limit, its 2017 phased removal culminating on March 13, 2017, and the superseded status of both cited notifications while appropriately noting the absence of current circulars in the evidence.

**Verified sources.** E03 Withdrawal of cash – Weekly limit · E01 Removal of limits on withdrawal of cash from Saving Bank Accounts · E04 Removal of limits on withdrawal of cash from Saving Bank Accounts · E02 Withdrawal of cash – Weekly limit.

#### icici/q26

**Search only.** The latest Master Direction on KYC is the **RBI Master Direction – Know Your Customer (KYC) Direction, 2016 (as amended)**, most recently updated by the **Reserve Bank of India (Know Your Customer (KYC)) (Amendment) Directions, 2025** issued on June 12, 2025 [E04] (Ref: RBI/2025-26/51 | DOR.AML.REC.30/14.01.001/2025-26).

The 2025 Amendment primarily eased the KYC updation process by allowing Business Correspondents (BCs) to facilitate periodic KYC updation [E03]. A companion circular on the same date also addressed inoperative accounts and unclaimed deposits [E03].

This Master Direction (as amended) is cited as the primary regulatory basis across internal procedures for Current Account Re-KYC [E01], Small Account Re-KYC [E02], and Transaction Monitoring [E05]. Internal policy states that where any procedure conflicts with the regulation, the regulation prevails and discrepancies must be reported to the policy owner [E01][E02].

Note: The full text of the 2025 Amendment is not reproduced in the available evidence; the complete provisions should be sourced directly from the RBI circular.

**Hydrogen 6/10.** The answer identifies the 2016 KYC Master Direction and internal policy references, but it fails to cite the Master Direction itself and inaccurately claims the June 12, 2025 amendment is the latest update, missing the August 14, 2025 and November 28, 2025 instruments in the evidence.

**Verified sources.** E04 Reserve Bank of India (Know Your Customer (KYC)) (Amendment) Directions, 2025 · E03 Updation/ Periodic Updation of KYC – Revised Instructions · E01 Periodic KYC Update (Re-KYC) - Current Account addendum · E02 Periodic KYC Update (Re-KYC) - Small Account addendum · E05 Transaction monitoring advisory 013.

**Atlas then search.** ## Latest RBI Master Direction on KYC

The **Reserve Bank of India (Commercial Banks – Know Your Customer) Directions, 2025** is the current operative Master Direction on KYC.

**Key transition facts:**
- The prior authority — **Master Direction DBR.AML.BC.No.81/14.01.001/2015-16 dated February 25, 2016** ("MD on KYC 2016") — was **repealed with immediate effect on November 28, 2025** [E01].
- Circular **RBI/2025-26/101** (CO.DPSS.POLC.No.S-955/02-30-010/2025-26, November 28, 2025) directed all Payment System Providers and Payment System Participants that every prior reference to the 2016 Master Direction shall henceforth be read as a reference to the new **"Reserve Bank of India (Commercial Banks – Know Your Customer) Directions, 2025"** [E01].
- The 2016 Direction had previously governed KYC compliance including third-party CDD reliance, CKYCR, OVD, digital KYC, and V-CIP definitions [E02][E03]; those concepts carry forward under the 2025 Directions [E03].

**Gap note:** The opened evidence confirms the repeal and the new title but does not reproduce the full text of the 2025 Directions. The complete provisions should be sourced directly from the RBI website (rbi.org.in) under the 2025 Directions for authoritative operational detail.

**Hydrogen 9/10.** The answer accurately cites RBI/2025-26/101 for the November 28, 2025 repeal of the 2016 KYC Master Direction and the title of the 2025 Commercial Banks KYC Directions, though it relies on a superseded transition circular rather than opening the active 2025 Master Direction document itself.

**Verified sources.** E01 Compliance with Know Your Customer (KYC) norms · E02 Co-Lending by Banks and NBFCs to Priority Sector · E03 Compliance with Know Your Customer (KYC) norms.

#### icici/q27

**Search only.** **Provisional answer — partial evidence only.**

The opened evidence does not contain the operative approval-limit tables needed to fully answer this question.

**What the evidence shows:**

- **Metro branches (MCB internal):** [E01] establishes that Meridian Commercial Bank Limited (MCB) maintains a formal "Delegation of Authority – Metro Branches" policy (Doc code MCB/REF/AUTH/METRO, v2.1, effective 01 April 2025). However, the retrieved span covers only the document header and metadata (offset 53–753); the actual delegation thresholds—loan sanction limits, write-off powers, expense approvals, etc.—fall outside the retrieved portion and are not visible.

- **Rural branches:** No equivalent MCB delegation-of-authority document for rural branches was opened. [E02] (RBI Master Circular on Branch Authorisation, July 2007, likely superseded) contains a table of contents referencing rural branch conversion, merger, and closure rules under Section 23 of the Banking Regulation Act, 1949, but contains no sanction/approval-limit schedules. [E03] and [E04] (RBI Lead Bank Scheme circulars, 2014 and 2017) address district credit planning and service-area approaches, not branch-level approval authorities.

**Gap:** The core comparison—specific rupee or transaction-type limits that Metro vs. Rural branches can approve without escalation—cannot be drawn from the available evidence. To answer fully, the following are needed:
1. The body of MCB/REF/AUTH/METRO (pages containing the delegation schedule).
2. A corresponding MCB delegation-of-authority document for rural/semi-urban branches.

**General regulatory context (not from evidence):** Under RBI norms, metro branches typically carry higher discretionary sanction limits than rural branches due to customer profile, business volume, and risk concentration considerations, but specific figures are institution-defined and not mandated by RBI.

**Hydrogen 9/10.** The answer accurately characterizes its header-only and off-topic citations and precisely abstains by identifying the missing MCB delegation-of-authority bodies, though it adds an uncited general claim about metro versus rural limits.

**Verified sources.** E01 Delegation of authority - Metro branches · E02 Section 23 of Banking Regulation Act, 1949 – Master Circular on Branch Authorisation · E03 Master Circular – Lead Bank Scheme · E04 Master Circular – Lead Bank Scheme.

**Atlas then search.** **Partial Answer — Rural Branch Data Unavailable**

**Metro Branch (MCB/REF/AUTH/METRO)**
The opened evidence for Metro branches [E01] confirms the existence of an active Delegation of Authority document (Version 2.1, effective 01 April 2025) issued by Meridian Commercial Bank Limited's Retail Banking Operations & Compliance Group. However, the specific approval limits and no-escalation thresholds fall outside the retrieved span (offset 53–753), which covers only the document header and metadata. The substantive delegation tables were not retrieved.

**Urban Branch (MCB/REF/AUTH/URBAN)**
The same situation applies to the Urban branch document [E02] — identical version, date, and owner, but the retrieved span likewise contains only header information, not the authority limits themselves.

**Rural Branch**
No Rural branch delegation document was opened or retrieved at all. There is no evidence in the provided set covering rural-branch approval authority.

**Gap Assessment**
A meaningful comparison between Metro and Rural branch approval limits cannot be made from the current evidence because:
1. The substantive approval-limit content of the Metro document was not retrieved (only its header).
2. No Rural branch authority document was opened.

**What would be needed:**
- The body/tables of `MCB/REF/AUTH/METRO` (beyond offset 753) detailing transaction types, amounts, and officer-level thresholds.
- The equivalent Rural branch document (likely `MCB/REF/AUTH/RURAL` or similar) with the same level of detail.

Please open those document segments to enable a direct, evidence-based comparison.

**Hydrogen 10/10.** The answer accurately reports only the metadata present in the Metro and Urban header citations and precisely abstains from comparing Metro and Rural approval limits because the substantive tables and Rural document were not retrieved.

**Verified sources.** E01 Delegation of authority - Metro branches · E02 Delegation of authority - Urban branches.

#### icici/q28

**Search only.** ## End-to-End Name Change for an NRI Holding an NRE Account

> ⚠️ The evidence is illustrative, modelled on publicly available Indian banking regulation, and must **not** be used for any real customer, operational, or compliance decision [E01].

---

### 1. Identify the Service & Article
Service: **Customer Name Change** | Segment: Non-Resident Individual | Product: NRE Account | Article: **MCB/KB/SR-NAM/IND-NRI/NRE** [E01].

---

### 2. Document Collection [E01][E04]

| Document | Purpose | Status |
|---|---|---|
| Officially Valid Document (OVD) — any one from accepted list | Identity verification under KYC Master Direction | **Mandatory** |
| Deemed OVD for address (if primary OVD lacks current address) | Address proof; updated OVD required within **3 months** | **Conditional** |

Ensure the OVD reflects the **new/correct name** (e.g., passport, Aadhaar, voter ID, driving licence).

---

### 3. NRE-Specific Prerequisite Check [E04]
- **Residency status**: If the customer has become a resident, the NRE account must be **redesignated to a resident account first** — this is a hard gate before name change processing.
- **Repatriability & tax status** are unaffected by a name change as long as NRI status is retained.

---

### 4. Processing Steps
1. **Verify NRI/residency status** — flag and escalate for redesignation if status has changed [E04].
2. **Collect & authenticate OVD** per KYC Master Direction [E04].
3. **Collect conditional address OVD** if needed; log 3-month deadline for follow-up [E04].
4. **Update name** in core banking system across all linked accounts/products.
5. **Issue updated account instruments** (passbook, statements, debit card).
6. **Retain documentation** per your document retention policy.

---

### Gap
The retrieved spans do not include turnaround time or maker-checker/approval-hierarchy details (the "How long should it take?" section was not in scope). Refer to the full article MCB/KB/SR-NAM/IND-NRI/NRE or internal BPM documentation for those steps.

**Hydrogen 5/10.** The answer accurately cites the OVD/deemed OVD requirements and NRE residency redesignation rule from E01 and E04, but omits the required NRI SOP, NRE addendum, and centralisation circular while adding ungrounded OVD examples and generic processing steps.

**Verified sources.** E01 How do I process customer name change for a Non-Resident Individual holding a Non-Resident External (NRE) Account? · E04 How do I process customer name change for a Non-Resident Individual holding a Non-Resident External (NRE) Account?.

**Atlas then search.** **End-to-End Name Change — NRI / NRE Account (MCB)**
*Based on MCB/SOP/SR-NAM/IND-NRI v1.9 [E01] and MCB/KB/SR-NAM/IND-NRI/NRE [E02][E03]*

---

### Phase 1 — Document Collection [E02]
Collect the mandatory document set for the NRI + NRE segment/product combination. The governing principle [E03]: do not waive any mandatory item without recorded exception approval.

Standing rules [E03]:
- Do NOT split a request to fall under a lower approval authority.
- If an Aadhaar copy is provided, redact the Aadhaar number before retaining it.

### Phase 2 — Verification & KYC Alignment
All identity verification must comply with the RBI Master Direction – KYC Direction, 2016 (as amended) and the RBI Master Circular on Customer Service in Banks [E03]. Re-KYC obligations triggered by the name change must be fulfilled before processing.

### Phase 3 — Approval Routing
Route to the appropriate approval authority. Splitting the transaction to circumvent a higher approval tier is explicitly prohibited [E03].

### Phase 4 — System Update & Linked Accounts
Update the customer name across all linked products (NRE and any associated FCNR/NRO accounts). The SOP owner is Retail Banking Operations & Compliance Group [E01].

### Phase 5 — Confirmation & Record Retention
Issue confirmation to the customer. Retain documentation per MCB records policy, with Aadhaar redaction applied [E03].

---

⚠️ GAP NOTICE: The specific mandatory document checklist (E02 offset 777+) and detailed step-by-step workflow from SOP Section 1 onward (E01 offset 920+) were not surfaced in the opened evidence spans. For the definitive document list and system navigation steps, refer directly to MCB/KB/SR-NAM/IND-NRI/NRE and MCB/SOP/SR-NAM/IND-NRI v1.9 in full. Do not rely on this answer for live operational or compliance decisions [E01][E02].

**Hydrogen 5/10.** The answer accurately grounds standing rules, regulatory basis, and an honest gap notice in the cited spans, but introduces unsupported specifics like FCNR/NRO accounts and omits key end-to-end requirements such as centralised service desk routing, the NRE addendum, and account-takeover controls.

**Verified sources.** E01 SOP - Customer Name Change - Non-Resident Individual · E02 How do I process customer name change for a Non-Resident Individual holding a Non-Resident External (NRE) Account? · E03 How do I process customer name change for a Non-Resident Individual holding a Non-Resident External (NRE) Account?.

#### icici/q29

**Search only.** ## Red Flags Requiring Escalation Before Processing a Service Request

### Identity & Documentation Anomalies [E01]
- Customer uses an SSN that, upon verification, **does not match or is inconsistent with SSA records**
- Account opened using a **non-U.S. passport or ITIN** while claiming to be self-employed or operating a business (potential misrepresentation)

### Behavioral / Transaction Red Flags [E02]
- Customer has **no history or background** of using, exchanging, or otherwise interacting with the type of product/service being requested (sudden unexplained activity)
- Transactions are **not in line with prevailing business practices** for that customer or industry
- Customer exhibits **multiple concurrent red flags** (single flags are not determinative, but clustering warrants escalation per risk-based approach)
- Customer's current request is **inconsistent with historical financial activity**

### Account-Level Warning Signals [E03][E04]
- Account has been **Red Flagged (RFA)** — i.e., one or more Early Warning Signals (EWS) are present, indicating suspicion of fraudulent activity
- Indicators pointing to potential fraud that have already **triggered deeper investigation** requirements

### Policy / Process Red Flags [E05]
- The request appears to require an **exception to established credit/service policy** — if exceptions are becoming the norm, this masks risk trends and must be escalated to avoid diminishing risk management effectiveness
- Request parameters fall **outside measurable, auditable policy boundaries**

---

**Guidance on Escalation Decision:**
No single red flag is automatically determinative [E02]. Assess surrounding facts and circumstances holistically. If multiple flags co-occur, or if any identity/documentation anomaly is present [E01], escalate immediately and conduct additional due diligence before processing. Accounts already carrying an EWS/RFA designation [E04] must not be processed without prior fraud-angle review.

**Gap:** The evidence does not cover product-specific or sanctions/PEP-related red flags. Additional escalation triggers may apply depending on your institution's internal policy or applicable AML/sanctions screening results, which are not addressed in the opened evidence.

**Hydrogen 6/10.** While most cited FinCEN and RBI points match their spans except for overextending the OCC lending-policy excerpt into a service-request escalation rule, the answer misses the operative internal AML red-flag advisories and service-request SOP risk indicators.

**Verified sources.** E01 FinCEN-Advisory-Non-Work-Authorized-Populations · E02 FIN-2023-Alert005 · E03 454MD3627FA91C182430CB1E49367CA5A9896.PDF · E04 430MD8AFE9055BACE46968BC6E8CB3112471B.PDF · E05 pub-ch-lending-loan-portfolio.pdf.

**Atlas then search.** Red flags requiring escalation before processing a service request, per the opened evidence:

ML/TF RISK (Prudential/AML) [E01]:
1. Suspicion of ML/TF by the proposed acquirer (PA).
2. Suspicion of ML/TF regarding the PA's source of funds.
Both require escalation to the AML supervisor via a defined escalation process and risk metric.

ELDER FINANCIAL EXPLOITATION [E03]:
3. Unusual behavior of an older adult during the transaction.
4. Unusual behavior of a caregiver or third party accompanying the account holder.
5. Unexpected, large wire transfer from an account with no history of similar activity.
6. Any behavioral or financial red flags consistent with FinCEN's 2022 Advisory on Elder Financial Exploitation — document in SAR narrative and mark SAR accordingly.

AUTHORIZATION/OPERATIONAL CONTEXT [E02]:
7. Pending or unclear AML authority coordination before authorization proceeds.
8. Resource strain or staff overlap that may compromise adequate review — flag for supervisor awareness.

GAP: The evidence covers prudential M&A assessments, PSD2 authorizations, and EFE/SAR scenarios. A comprehensive general-purpose escalation checklist for all service request types is not fully supported by the opened evidence; additional operative authority would be required for other domains.

**Hydrogen 5/10.** The answer completely misses the operative internal AML red-flag advisories and service-request SOPs, instead misapplying EU prudential M&A and PSD2 supervisory peer-review excerpts alongside US elder exploitation guidance as service-request escalation rules.

**Verified sources.** E01 EBA Follow-up report on the Peer Review on the Joint ESAs Guidelines on the prudential assessment · E03 Interagency-Statement-on-EFE-FINAL-508C.pdf · E02 Follow-up peer review report on authorisations under PSD2.

#### icici/q30

**Search only.** The escalation path for an unhappy customer, up to the Ombudsman, is:

1. **Internal Bank Dispute Resolution** – The customer raises the unauthorised transaction dispute with the bank. The bank processes it, raises a chargeback within the applicable network window, and blocks the compromised instrument or credential [E01][E02][E03][E04].

2. **Internal Ombudsman (IO)** – If unresolved internally, the complaint escalates to the bank's Internal Ombudsman, an independent senior officer maintained under RBI's Internal Ombudsman Directions. Any IO vacancy must be reported to RBI within 10 working days and filled within three months [E05].

3. **Integrated Ombudsman Scheme (RBI – External)** – If still dissatisfied, the customer may escalate to the RBI's Integrated Ombudsman Scheme, the external regulator-administered forum. All SOPs (across all customer segments) mandate that staff advise the customer of this escalation path as a post-processing action [E01][E02][E03][E04].

Key liability rule: The burden of proving customer liability rests with the bank; customer liability depends on how quickly the customer reported the transaction after receiving the bank's communication — notification date and time must be recorded precisely [E01][E02][E03][E04].

Gap: The evidence does not detail any intermediate nodal/grievance officer tier between front-line resolution and the Internal Ombudsman; such a step may exist in unopened SOP sections.

**Hydrogen 5/10.** The answer relies on four unauthorised-transaction dispute SOPs and an Internal Ombudsman vacancy rule—overclaiming that all SOPs apply and inferring IO escalation mechanics not in E05—while missing the bank's actual grievance redressal escalation matrix and Integrated Ombudsman Scheme details.

**Verified sources.** E01 SOP - Unauthorised Electronic Transaction Dispute - Partnership Firm · E02 SOP - Unauthorised Electronic Transaction Dispute - Sole Proprietorship · E03 SOP - Unauthorised Electronic Transaction Dispute - Resident Individual · E04 SOP - Unauthorised Electronic Transaction Dispute - Senior Citizen · E05 108MDINTERNALOMBUDSMANCC05402F77BE4F229B59877F341386A4.PDF.

**Atlas then search.** **Full Escalation Path for an Unhappy Customer (up to the RBI Ombudsman)**

**Step 1 — Approach the Bank/Card-Issuer Directly**
The customer must first raise the grievance with the concerned bank or card-issuer (the Internal Ombudsman / IO mechanism applies at this stage for eligible banks). [E03]

**Step 2 — Internal Ombudsman (IO) of the Bank**
For banks covered by RBI's Internal Ombudsman Directions (including Payments Banks under the January 14, 2026 Directions [E01]), complaints that are rejected wholly or partly by the bank's front-line grievance unit are examined by the IO/Deputy IO. The IO's decision can be overruled only with the approval of the Competent Authority as defined in those Directions; any such overruling must be placed before the Customer Service Committee of the Board for review. [E02]

**Step 3 — Trigger for External Escalation**
A customer may escalate to the RBI Ombudsman if any of the following conditions are met [E03]:
- The bank/card-issuer does not respond within **30 days** of filing the complaint; **or**
- The complaint is rejected wholly or partly; **or**
- The customer is not satisfied with the response or resolution given.

**Step 4 — RBI Ombudsman**
The customer lodges a complaint with the Ombudsman, Reserve Bank of India, online at **https://cms.rbi.org.in** (the Centralised Complaint Management System). [E03]

**Post-Ombudsman Oversight**
Information on complaints resolved by the RBI Ombudsman in favour of the complainant (partially or fully) must be placed before the bank's Customer Service Committee of the Board on a **quarterly basis**, accompanied by an analysis of the top five complaint categories and remedial measures. [E02]

---
*All three sources are active RBI directions/notifications dated November 2025–January 2026 and are mutually consistent; no competing authority was identified.*

**Hydrogen 5/10.** The answer pieces together narrow RBI directions (Local Area Bank debit cards and Payments Banks) as a general escalation path, makes unsupported claims about how complaints reach the Internal Ombudsman, and omits the bank's internal escalation matrix.

**Verified sources.** E03 Reserve Bank of India (Local Area Banks – Debit Cards: Issuance and Conduct) Directions, 2025 · E01 NOT3821EAEF90E037B4061A91775A5525510C3.PDF · E02 381MD140120267212A1D4EF8349448E9416EF8F2D19B5.PDF.

#### icici/q31

**Search only.** Same-day turnaround: (1) Nomination Registration, Change or Cancellation for a Partnership Firm [E01]; (2) Nomination Registration, Change or Cancellation for a Resident Individual [E02]. The clock starts on receipt of a complete request; incomplete requests must be acknowledged with a statement of what is outstanding.

3 working-day turnaround: (1) Reactivation of Inoperative or Dormant Account for a Partnership Firm [E03]; (2) Reactivation of Inoperative or Dormant Account for a Resident Individual [E04]. The same clock-start rule applies.

All four procedures share the same compliance obligations: no transaction restriction before prescribed notices are issued, no request-splitting to reach a lower approval authority, and Aadhaar copies must have the Aadhaar number redacted before retention [E01][E02][E03][E04]. No other procedure types appear in the opened evidence, so additional turnaround categories cannot be confirmed from available sources.

**Hydrogen 10/10.** Every claim is accurately grounded in the four cited case studies with an explicit caveat about unseen procedures, but the answer misses Mobile/Email Update (same day) and Periodic KYC Update (same day or 3 days) from the service turnaround table.

**Verified sources.** E01 Case study: Nomination Registration, Change or Cancellation for a Partnership Firm where the request is accompanied by a request to change the registered mobile number on the same day · E02 Case study: Nomination Registration, Change or Cancellation for a Resident Individual where the request is accompanied by a request to change the registered mobile number on the same day · E03 Case study: Reactivation of Inoperative or Dormant Account for a Partnership Firm where the request is accompanied by a request to change the registered mobile number on the same day · E04 Case study: Reactivation of Inoperative or Dormant Account for a Resident Individual where the request is accompanied by a request to change the registered mobile number on the same day.

**Atlas then search.** The opened evidence covers Nomination Registration, Change or Cancellation procedures for Branch counter [E02], Partnership Firm [E01], and Private Limited Company [E03] segments. However, the extracted spans are limited to document headers and scenario introductions — no turnaround time (TAT) data (same-day or 3-day) is visible in the opened text.

The Quick Reference MCB/QRC/SR-NOM/BRANCH-COUNT [E02] is the authoritative source for processing timelines, and the case studies [E01][E03] may contain exception/escalation TATs, but those body sections have not been opened.

**Gap:** The specific same-day vs. 3-day distinction cannot be confirmed from currently available evidence. Deeper offsets of [E02] (processing steps / "At a glance" body) and the resolution sections of [E01] and [E03] must be opened to give a definitive answer.

**Hydrogen 7/10.** The answer accurately abstains based on the document headers it opened, but it failed to retrieve the Delegation of authority turnaround tables that list the same-day and 3-day procedures and ungroundedly claimed the SR-NOM quick reference is the authoritative source for processing timelines.

**Verified sources.** E02 Quick reference: Nomination Registration, Change or Cancellation via Branch counter · E01 Case study: Nomination Registration, Change or Cancellation for a Partnership Firm where the customer cannot produce one of the required documents · E03 Case study: Nomination Registration, Change or Cancellation for a Private Limited Company where the customer cannot produce one of the required documents.

#### icici/q32

**Search only.** **Provisional answer — gap in available evidence**

None of the opened evidence documents contain NPCI's UPI Dispute Resolution & Chargeback Mechanism circular or the NPCI UPI Procedural Guidelines that specify chargeback turnaround times directly.

**What the evidence does show:**

- [E02] (SOP – Unauthorised Electronic Transaction Dispute, Pvt Ltd Co., Dec 2025) prescribes a **provisional ("shadow") credit within 10 working days** of notification and **final resolution within 90 days** — but this is an internal bank SOP, not the NPCI UPI framework itself.
- [E03] (RBI Master Directions on BBPS, Feb 2024) refers compliance to **RBI's Harmonisation of TAT circular dated September 20, 2019** for failed transactions, but this covers BBPS failed transactions, not UPI chargebacks specifically.
- [E05] (RBI Master Directions on PPIs, Aug 2021) requires PPI issuers to adhere to dispute resolution mechanisms "as prescribed by card networks / NPCI" [E05], but does not state the specific timelines.

**Known gap:** The operative authority — NPCI's UPI Circular on Dispute Resolution & Chargeback (typically the NPCI UPI Procedural Guidelines / Dispute Management System framework) — is **not among the opened evidence**. Per NPCI's publicly known framework (as of knowledge cutoff), UPI chargebacks are generally required to be resolved within **T+1 to T+5 working days** depending on the chargeback type, but this cannot be verified from the opened evidence and should not be treated as authoritative here.

**Recommendation:** Consult the current NPCI UPI Circular/Procedural Guidelines (available on npci.org.in) or the RBI TAT Harmonisation circular (Sep 20, 2019, updated) for the operative prescribed turnaround.

**Hydrogen 9/10.** The answer precisely abstains by explaining why E02, E03, and E05 do not establish NPCI UPI chargeback turnaround times and that the operative NPCI circular is absent from the packet, with only a minor deduction for volunteering an unverified memory-based TAT range.

**Verified sources.** E02 SOP - Unauthorised Electronic Transaction Dispute - Private Limited Company · E03 111MDONBBPS87BA4103916D4B21AE117F1443020ADB.PDF · E05 82MDPPIS2708202181CF0A6FCD1B47B88CAE8E92A228B160.PDF.

**Atlas then search.** The opened evidence (E01–E03) covers UPI interoperability obligations for PPI issuers and cyber-security reporting requirements but contains no information on NPCI's UPI dispute-resolution chargeback turnaround times.

PROVISIONAL (not verified by opened evidence): Per NPCI's UPI Procedural Guidelines / UDGM framework, the standard chargeback cycle is: (1) chargeback must be raised by the payer's PSP within 120 days of the transaction; (2) the payee's PSP must respond within 30 days of receipt; (3) pre-arbitration and arbitration stages each allow approximately 30 days. Auto-reversals for failed transactions are typically processed within T+1 business day (up to 72 hours).

Gap: The RBI Master Directions on PPIs delegate UPI operational rules to NPCI policy [E01], but the specific TATs are set in NPCI's own UPI Procedural Guidelines / UDGM Circular, which is not among the opened evidence. These figures should be confirmed against the current NPCI UPI Procedural Guidelines directly.

**Hydrogen 6/10.** The answer correctly identifies that E01 delegates UPI rules to NPCI without giving chargeback timelines, but it references unprovided citations (E02–E03) and supplies specific unverified turnaround figures from memory.

**Verified sources.** E01 82MDPPIS2708202181CF0A6FCD1B47B88CAE8E92A228B160.PDF.

#### icici/q33

**Search only.** **Provisional Answer — Internal Policy Not Available in Opened Evidence**

The opened evidence does not contain any internal policy document governing the opening of accounts for crypto or virtual digital asset (VDA) exchanges. The evidence consists entirely of external regulatory and supervisory materials:

- **[E01] & [E02]** — EBA Final Report on draft RTS/ITS under MiCA, addressing AML/CFT compliance requirements for crypto-asset service providers (CASPs) in the context of asset-referenced token authorisation applications.
- **[E03]** — EBA Opinion/Report on ML/TF risks, covering PSP/CASP obligations under restrictive-measures guidelines effective 30 December 2025.
- **[E04]** — FinCEN Ransomware Advisory (Nov. 2021), addressing ransomware-as-a-service and convertible virtual currency risks.
- **[E05]** — FIU-IND Annual Report 2023–24, covering Travel Rule implementation and red-flag indicators for VDA service providers in India.

**What the evidence does support (regulatory baseline):**
Regulators require that before entering cooperative arrangements with VDA/crypto exchanges, institutions must verify that the exchange's internal controls comply with AML/CFT obligations under Directive (EU) 2015/849 and Regulation (EU) 2023/1113 [E01][E02], and that such compliance is projected to continue for at least a three-year business plan horizon [E02]. Red-flag indicators and STR obligations for VDA activity are also operative [E05].

**Gap:** Your organisation's *own* internal policy on account-opening for crypto/VDA exchanges — including KYC tiers, risk appetite thresholds, approval authorities, or prohibited counterparty categories — is not present in the opened evidence. Please open the relevant internal policy or procedure document (e.g., Customer Acceptance Policy, Crypto/VDA Sector Risk Policy) for a definitive answer.

**Hydrogen 9/10.** The answer accurately summarizes the external regulatory citations [E01]-[E05] and precisely abstains on internal policy because no in-scope internal policy document exists in the evidence, with only a minor overgeneralization in framing MiCA ART issuer application rules as general institutional rules.

**Verified sources.** E01 Download · E02 Download · E03 Opinion and Report on money laundering and terrorist financing risks affecting the EU's financial sector · E04 FinCEN Ransomware Advisory_FINAL_508_.pdf · E05 AnnualReport2023_24.pdf.

**Atlas then search.** **Provisional Answer — No Internal Policy Evidence Available**

The opened evidence does not contain any internal organizational policy on opening accounts for crypto or virtual digital asset (VDA) exchanges. The three evidence items are all **external regulatory/supervisory documents**:

- **[E01]** — EBA Final Report on Draft RTS on Conflicts of Interest for issuers of Asset-Referenced Tokens (ARTs) under MiCAR, addressing alignment between EBA and ESMA RTS frameworks.
- **[E02]** — EBA Final Report on Draft RTS and ITS on information required for ART authorisation applications under MiCAR.
- **[E03]** — EBA explainer on preventing ML/TF in the EU crypto-assets sector, referencing AML/CFT obligations under MiCAR for ART issuers and CASPs.

None of these sources constitute or reference an internal account-opening policy for crypto or VDA exchanges.

**What can be inferred from the regulatory context (not a substitute for internal policy):** Under MiCAR and AML/CFT frameworks referenced in [E03], entities dealing with crypto-asset service providers (CASPs) or ART issuers are expected to apply risk-based AML/CFT controls, including internal control mechanisms and ML/TF risk assessments. Any internal account-opening policy for crypto/VDA exchanges would typically need to align with these regulatory expectations.

**Gap:** The decisive internal policy document has not been opened or provided. To answer accurately, the relevant internal compliance, KYC/AML, or onboarding policy document must be consulted. Please provide or open the applicable internal policy for a definitive answer.

**Hydrogen 10/10.** The answer executes a precise abstention by recognizing that no internal policy is present in the evidence, accurately summarizing the external EBA MiCAR documents that were retrieved, and clearly separating regulatory context from missing internal policy.

**Verified sources.** E01 Download · E02 Download · E03 Preventing money laundering and terrorism financing in the EU's crypto assets sector - explainer.

</details>

## Failures and limits

- The previous GPU job exited rc=1 at 430.2 seconds before a task ran. Local OpenCode timed out and then returned malformed JSON. The new run grades only after generation. [Prior queue log](<C:/Users/devan/lsr_atlas_data/e2e0/owner-scored-gemma-live-20261201/queue.log>)
- The first cluster run had one missing-label error and one oversize map. Per-region required fields and compact rendering repaired the two failures. [Pilot receipt](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-map-20261201/stage0/graded.json>)
- The main Stage 0 generation took 181.5 seconds of queue wall and active time. Recovery reused thirteen results and replayed three byte-identical writer reply sets. Its queue timing covers the replay. Writer totals cover the original generations. [Original generation receipt](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-20261201/stage0/result.json>)
- Rebatching the same thirteen Stage 0 answers left seven grounded scores unchanged. The other six shifted by one point. The table uses the independent full-stage shuffle.
- Stage 0 kept 2 overlength answers, expanded valid shorthand in 1, and recorded 0 unresolved citation tags.
- One ICICI writer call timed out. The repair reused 65 completed episodes and reused the successful initial query-planning reply for the failed episode. [Repair run receipt](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-icici-recovery-20261201/icici/result.json>)
- Full ICICI kept 3 overlength answers, expanded valid shorthand in 2, and recorded 0 unresolved citation tags.
- Each latent call scores the complete approved bank and summarizes the top 64 rows. The counts and absence statements describe that sample. Compact maps abbreviate dates and titles. The trace retains the original envelope fields. A document-level ICICI hit can miss the decisive clause.
- Peer evidence through 51e76524 supported raw isolated retrieval and separate source custody. The native relation readers at 16ddeec8 reached 0/13. Occurrence repair at aca6c81c reached an optimistic 8/13 under fixed semantic scores. [Issue #6](https://github.com/dl1683/Latent-Space-Reasoning/issues/6)

## Grade spot-read

- **Stage 0, diary incident, Atlas, 9/10.** The 23:55 diary pointer in the second map appeared in the subsequent search. The first follow-up delivered E02 and E03, both of which contain the canonical incident ID. The answer's successful-cutover claim goes beyond E06, which reports progress at 80 percent. The score reflects a grounded main result and one material overstatement.
- **Stage 0, RTGS, Atlas, 3/10.** The maps explicitly called the notification withdrawn. The nine exact opens omitted the withdrawal notice, and the answer called the circular current. Search-only E12 contains the withdrawal dates. Hydrogen's criticism matches the exact record.

- **RFC G4, search only, 4/10.** E01 and E02 are real RFC 7234 clauses. The answer says RFC 9111 carries the same rule and calls RFC 7234 operative. The supersession record and the missing RFC 9111 provision at G4 support the grader’s authority criticism.

- **Full ICICI q03, search only, 10/10.** E01 and E02 concern co-operative banks and omit the requested form numbers. The answer gives a savings-bond form from another source and misses the MCB forms. Hydrogen acknowledged the omission and still awarded full grounded marks. This score overstates answer usefulness. The report retains the recorded grade.
- **Full ICICI q23, Atlas, 2/10.** The opened passages concern agency commission and supervisory returns. The answer cites no evidence for its assertion that the RTGS circular remained in force. The pinned notification is marked withdrawn. The low grade matches the scope and authority error.

## Next step

Keep the same flat-search and exact-opening budget for both arms, and measure the orientation cost separately. Make each withdrawal or supersession hint request its pinned exact witness before the writer declares a rule operative. Use the RFC withdrawal pins and the RTGS case as the first canaries. [Coordinator iteration 2 notes](../ITERATION_2.md)

## Reproduction

Protocol SHA-256 b9e70a3ced6bc2df9c847fce860016ed1d7c250ab50364f840a6c1518053d50b. [Frozen files and inputs](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-final-20261201/FREEZE.json>).

Pinned generation sources are preserved in [runner snapshot](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-final-20261201/runner-snapshot>).

ICICI repair SHA-256 a606a4583cc77570d134a670ae77c6c8c59b14bc8a3028716692857379be5915. [Repair inputs](<C:/Users/devan/lsr_atlas_data/e2e0/owner-hydrogen-atlas-icici-recovery-20261201/FREEZE.json>).
