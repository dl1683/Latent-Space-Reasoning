# Source conflicts as a real test of revisable latent semantics

29 November 2026. Base db39e9f0. Classification: mission-directed evaluation component; public source and executable arithmetic audit only. No new receiver, learned execution, private evaluation access, or gate changes.

## Decision

The Axiom Foundation/PolicyEngine shared source-conflict register is a better development resource than treating bug fixes or errata as uniformly resolved corrections. It explicitly separates source disagreement, an adopted interpretation, alternatives, model implementation, and abstention. In particular, "ruled" does not mean "computed", and implementation behavior can differ from the recorded reading. A worker that collapses these states into a single fact can confidently propagate an unsupported result even while its code and tests pass.

Use the register to develop the existing semantic repair proposal's authority, scoped contradiction, multi-step consequence and refusal diagnostics. Do not treat it as an independent held corpus, a large training set, or official legal adjudication. PolicyEngine and Axiom share the register and its tests; the authors' adopted reading is not an independent judicial or agency decision. The RFC errata and FOLIO sources remain useful cross-domain development controls.

## Pinned source audit

Read [known-source-conflicts.yaml at commit 475bff3308d583be03062c924f75e1f0bae01281](https://github.com/TheAxiomFoundation/rulespec-us/blob/475bff3308d583be03062c924f75e1f0bae01281/known-source-conflicts.yaml), Git blob 7ee33bcfb8b04797f2cc7940d85bd3f4099c8eb9 (102,886 UTF-16 code units as fetched; not a byte count). Repository metadata reports CC BY 4.0. The registry header describes verbatim excerpt checks and pinned test execution; those checks were not run here. Read only the public register and two test files and one implementation file at pinned commits. No external dataset copied.

All 25 entries have unique jurisdiction-qualified IDs; IDs alone are not unique. There are 10 Social Security, 13 income-tax, one old-age pension, and one Minnesota supplemental-aid entries.

| Register status | Computed | Refused | Total |
|---|---:|---:|---:|
| Ruled | 4 | 6 | 10 |
| Open | 15 | 0 | 15 |
| Total | 19 | 6 | 25 |

All ten ruled entries are Social Security entries and refer to the **same** Axiom Foundation ruling record, PR 1710 comment 6126429754 dated 12 October 2026. Thus ten ruled rows are not ten independent decisions. The 22 entries listing tests have 41 named test references (not necessarily distinct or passing tests). Only seven entries list both the main reading and at least one alternative among their test pins; just three of these seven have outcome computed. Eight entries have a money-case field. Three open entries have proposed implementations but no pinned tests in this snapshot. A test pin is a declaration, not proof of both readings' independently validated consequences.

Do not train a binary correct/incorrect objective using the status or implementation fields as ground truth. The 15 open-computed entries are executable interpretations that remain open, and six ruled-refused cases explicitly preserve lack of computational support. Use separate fields for source authority and version, adjudication status, interpretation generation, executable applicability, alternative consequences and uncertainty. Withhold the ruling, interpretation and implementation labels from the opening-world proposer when testing discovery. Group by ruling record, provision lineage and program, not random rows; the register is too small and concentrated to establish generalization.

## Two source-derived failures worth incorporating

Both examples are from the same ruling batch. Their existing published tests and source implementation were inspected at [microcosm-dynamics commit 6967142aada78870fdf9c414b371d5e2b7d63352](https://github.com/PolicyEngine/microcosm-dynamics/tree/6967142aada78870fdf9c414b371d5e2b7d63352); the actual package tests were not run.

### A circular entitlement dependency cannot be resolved by repeated sweeps

Register ID us:oasdi-parent-entitlement-count-interval links SSA POMS RS 00209.001 and .015. For two potential parents, one with an own retirement benefit B and the other eligible under either count, the simplified thresholds in the published example are 75% and 82.5% of PIA. The first parent is excluded when B meets or exceeds the applicable threshold. At PIA $1,000 and B=$780, assuming one parent gives a threshold of $825, which admits both; assuming two gives $750, which excludes one. The two update orders therefore yield different payment candidates for the other parent ($750 or $825), neither of which is a consistent fixed point of the simplified simultaneous rule.

The published [parent tests, including test_parent_entitlement_count_counterfactual_changes_payment_by_75](https://github.com/PolicyEngine/microcosm-dynamics/blob/6967142aada78870fdf9c414b371d5e2b7d63352/tests/test_track_b_gross_benefits_parents_ieds.py#L245-L300) assert a named refusal and exhibit both orders. The [implementation](https://github.com/PolicyEngine/microcosm-dynamics/blob/6967142aada78870fdf9c414b371d5e2b7d63352/src/populace_dynamics/track_b/gross_benefits.py#L3236) explicitly rejects this circular entitlement count. This is a model-scope refusal, not a conclusion that no real-world legal remedy exists.

Independent integer-dollar arithmetic in V8: at the fixed $1,000 PIA, for each B from $0 through $1,000 inclusive, define F(n)=1+1[B<threshold(n)], threshold(1)=825 and threshold(2)=750. Enumerate both possible counts. All 75 cases B in [750,825) cycle 1->2->1 and have no fixed point; all other 926 cases have exactly one fixed point. This checks the simplified dependency, not the full benefit engine, policy interpretation or an LSR experiment. The source test already exposes the cycle; we claim no novelty.

**Worker requirement:** preserve the conflicting dependencies and generate the counterfactual that exposes the cycle. Do not count settling after a fixed iteration limit or choosing one ordering as resolution. A later adjudication of the rule should invalidate dependent conclusions without re-encoding unchanged household facts. Exact control: a dependency-graph engine with SCC detection and finite-domain fixed-point enumeration; a text agent has the same two provisions and evidence budget.

### A later recovery does not erase a history-dependent refusal

Register ID us:oasdi-family-maximum-saving-clause records an operational reading that computes, but the pinned implementation actually follows its literal alternative. The [published savings-clause test](https://github.com/PolicyEngine/microcosm-dynamics/blob/6967142aada78870fdf9c414b371d5e2b7d63352/tests/test_track_b_gross_benefits.py#L1428-L1478) has four monthly totals: $1,500.00, $1,537.40, $1,477.60, $1,537.40. The protected total arises earlier; the January shortfall is $22.40 (verified in integer cents). The alternative implementation refuses January and February even though February exceeds the protected amount, because it cannot compute the governed raised payment once the clause takes effect. Its test explicitly retains both refusals in the denominator. The [implementation](https://github.com/PolicyEngine/microcosm-dynamics/blob/6967142aada78870fdf9c414b371d5e2b7d63352/src/populace_dynamics/track_b/gross_benefits.py#L4252) tracks refusal and unknown history separately.

**Worker requirement:** keep the provenance of the protected state and unresolved event, distinguish a numeric candidate from a supported payment, and retain the history-conditioned applicability of the operation. A same-current-total control with different earlier events must not force equal outputs. A changed authority choice should create an interpretation revision, not rewrite earlier source bytes or pretend the alternative implementation executed the selected reading. Exact control: a finite-state reference tracking protected total, effective event, unknown periods and refusal.

## What to do with this

Add these two *public development* cases to the design of the existing crossed repair experiment only after its separate authorization. Use source-only opening worlds with the relevant provisions embedded among distractors; ask query-blind workers to discover the dependency, competing interpretations and discriminating probes before the later task. Withhold the registry's own explanation, example, names and tests from the proposer. A separate adjudicator prepares fresh examples, including ordinary invariant cases, cycle cases, same-ending/different-history cases, and interpretation removal/restoration at the same evidence pin. Compare direct exact compilation and a competent text reader; charge source reopening, adjudication, installation, invalidation, and false closures. Do not claim independent held performance on examples already public.

The central architectural value is the distinction between **a persistent candidate computation and its authority/applicability state**. Recurrent propagation that silently picks a fixed point or forgets unresolved history is not useful latent-world maintenance. This is more informative than collecting additional corrected labels with no adverse consequences or open alternatives.

## Reproducibility and limits

Executed V8 register audit used the pinned blob, split only on unindented entry markers and inspected fields at their documented indentation. This is a format-specific count, not a general YAML parser. The header and all 25 entry IDs/statuses/outcomes/test declarations were inspected. Core counting logic:

```js
const es = source.split(/(?=^- id: )/m).slice(1);
const field = (e,k) => e.match(new RegExp("^  "+k+": *(.*)$","m"))?.[1];
const block = (e,k) => e.match(new RegExp("^  "+k+":.*(?:\\n(?: {3,}.*|  - .*|$))*","m"))?.[0] ?? "";
const rows = es.map(e => {
  const pins = new Set([...block(e,"tests").matchAll(/^    - (.*)/gm)].map(m=>m[1]));
  return {
    id: field(e,"jurisdiction")+":"+e.match(/^- id: (.*)/)[1],
    status: field(e,"status"), outcome: field(e,"outcome"),
    paired: pins.has("reading") && [...pins].some(p=>p!=="reading"),
    nTests: [...block(e,"tests").matchAll(/^    name: /gm)].length,
    ruling: block(e,"ruling").match(/^    record: (.*)/m)?.[1]
  };
});
```

Expected: 25 qualified IDs, status/outcome cross-tab above, 22 test-bearing entries, 41 name references, 7 paired entries (3 computed), 1 unique ruling record. The count of 75 cycling and 926 fixed cases follows the explicit two-count enumeration above.

No full source corpus or official ruling review, independent legal validation, pinned package test execution, model inference, new held material or frozen evaluation change. Direct checkout DNS failed and cgroup RAM cap is 4 GiB, below the registered 12 GiB floor. Backend requalification, independent input-only handoff and explicit launch authorization remain outstanding. The four-case reader remains the immediate registered prerequisite; this public development work does not bypass it.
