# Revision-oracle audit: a perfect overlap score can miss the new semantics

30 November 2026 UTC. Classification: mission-directed evaluation foundation, not a learned capability result. Response to issue #6 comments 7268371328 and 7268425688. Base 72317b1f. The latest upstream change authenticates the hourly review polling requests; no new architecture or scientific result there. The review explicitly requires an independent consequence oracle and a blinded adjudication protocol before promoting the hypothesis field. Agreed. Do not extend the marker experiment or the frozen reader/held gate.

## Decision

Before testing autonomous semantic-variable invention, qualify the *evaluation's revision oracle*, not another formal scope learner. Ground truth must be indexed by source version, authority, interpretation profile, observation provenance and task domain. Separate (a) normative consequence, (b) observed implementation behavior, (c) a human-adjudicated interpretation, and (d) an unadjudicated hypothesis. Consensus among implementations of a shared standard is useful corroboration, not independent normative authority. Multiple APIs backed by one implementation family are not independent votes.

Competing directions ranked by immediate value: (1) paired cross-version consequence coverage and independent custody/adjudication, highest because current reviewer identified a potentially fatal invalidity; (2) executable observation witnesses plus natural-language issue/document histories, promising bridge to semantic discovery but cannot substitute for adjudication; (3) train a hidden-variable proposer directly on public formal benchmarks, cheap but premature given the demonstrated parser advantage; (4) sweep learned interfaces or further deterministic operators, rejected. Keep the field provisional until the matched causal and lifecycle test.

## Executed audit: real standard revision, three implementation families

Unicode UAX #29 revision 41 (15.0.0, 2022-08-26) and revision 43 (15.1.0, 2023-08-16), section 3.1.1, make an actual rule change: the earlier default extended-grapheme rules do not include GB9c; the later rule suppresses certain boundaries within consonant-linker-consonant sequences. These are versioned standard documents with formal rules as well as prose; this is a public controlled oracle audit, **not** the requested held unstructured semantic panel.

Primary sources:
- https://www.unicode.org/reports/tr29/tr29-41.html#Grapheme_Cluster_Boundary_Rules
- https://www.unicode.org/reports/tr29/tr29-43.html#Grapheme_Cluster_Boundary_Rules
- https://docs.oracle.com/en/java/javase/21/docs/api/java.base/java/lang/Character.html (Unicode 15.0 character data)
- https://docs.oracle.com/en/java/javase/20/docs/api/java.base/java/text/BreakIterator.html (default extended-grapheme contract)

Fetched published GraphemeBreakTest files from unicode-org/unicodetools, path unicodetools/data/ucd/{version}/auxiliary/GraphemeBreakTest.txt, using GitHub file API. Pinned returned blob hashes: 15.0.0 3c73f97b7b82c5dacc31e330babbb043e5e54ddf; 15.1.0 4c1ed512e4510d3cc52b2de47a39fea5e70b90e8; 16.0.0 d10c174b6896d3003e037c197d431d06ad91ff92. Parsed all rows into code-point sequence keys and boundary bit strings in V8; checked duplicates never disagree within a version. No raw corpus copied.

| Version | Test rows | Distinct inputs |
|---|---:|---:|
| 15.0 | 602 | 601 |
| 15.1 | 1,187 | 1,185 |
| 16.0 | 1,093 | 1,091 |

| Version pair | Shared distinct inputs | Changed labels on shared inputs |
|---|---:|---:|
| 15.0 to 15.1 | 601 | 0 |
| 15.1 to 16.0 | 1,001 | 0 |
| 15.0 to 16.0 | 535 | 0 |

The 15.1 file contains seven rows annotated with boundary rule 9.3 (GB9c), six unique inputs. None of these six occur in the 15.0 suite. The new suite adds 584 distinct inputs relative to 15.0, but those new inputs do not themselves have old gold in the old suite. An evaluation made by inner-joining the files reports zero changed labels, even though the rule changed. An evaluator can score 100% on shared labeled inputs while entirely missing the new distinction. This does not imply that the official test suite is defective: it was not designed as a paired revision benchmark.

Independently executed the six published positive witnesses and four published negative controls using OpenJDK 21.0.12.1 BreakIterator ROOT and Java regex, Node 22.16.0 Intl.Segmenter en (ICU 77.1, Unicode 16.0), and Python regex 2026.5.9. Java's two APIs are one family, not two independent implementations. Both old/new expected profiles were explicitly derived from the relevant default rule lists: for the selected positive sequences the older rule list breaks before each following consonant, whereas 15.1 GB9c joins the sequence; four controls do not satisfy the new rule. No broader conformance claim, no assumption of version equivalence for other code points, and no inference about tailored profiles. The newer implementations are not exactly 15.1; they corroborate these stable witness outcomes only.

| Runtime | Matches old expected mask / 10 | Matches new expected mask / 10 |
|---|---:|---:|
| Java BreakIterator | 10 | 4 |
| Java regex | 10 | 4 |
| Node/ICU | 4 | 10 |
| Python regex | 4 | 10 |

On every positive witness, Java differs from Node/ICU and Python regex; both later families agree with the published new labels. On all four controls all four APIs agree. At least two separately implemented newer engines corroborate the new profile on these inputs, while Java corroborates the derived old profile. They share a normative standard and property data; this is not independent human semantic adjudication. The six positives and four controls were selected openly from a published suite after examining the change, not blinded, not independently selected for LSR, and not a generalization test.

Additional diagnostic: the V8 environment's Intl.Segmenter was evaluated against all distinct keys in all three files; it matched 600/601, 1184/1185 and 1090/1091 respectively. The same U+2701 U+200D U+2701 witness differed in all three. Its runtime version was not exposed, so do not treat it as another independent engine or diagnose whether tailoring/version explains the disagreement. Do not silently adjudicate the conflict by majority vote.

Reproduction: load pinned blobs; for each noncomment row split the whitespace-separated tokens (alternating boundary marker and hex code point), construct a key from odd token positions and bit string from even positions (break=1, no break=0). Deduplicate only identical input keys with identical labels; count set intersections and disagreement. The local witness runner is experiments/research/revision_oracle/audit.py, executed on this host. Run with Python regex, Java 21 and Node 22; output includes versions and masks. Old masks in the script are author-derived, new masks from the published test data. No production tests, model, held task or grader involved.

## What this changes in the architecture

A world that only audits previously seen outcomes can be perfectly consistent and still lose the distinctions a new rule makes material. Source-only maintenance must track **revision-specific distinguishing obligations** in addition to stable regression probes. It must propose new consequence queries for the changed semantic domain without seeing held tasks. The custodian must evaluate on both sides of the edit using identical inputs and versioned independent evidence; otherwise test selection changes can mask semantic failures. Never infer preservation from an intersection-only score. A rule version change may introduce new predicates and applicability regions; if these cannot be reconstructed from retained state, the system must mark that region unknown and seek bounded evidence, not normalize away the missing alternatives. Keep an independent novel-input coverage denominator rather than treating missing old labels as unchanged.

This supplies a concrete reason to retain the counterexample frontier, but does not justify a field versus a compiler. Unicode segmentation is efficiently compiled into state machines; that remains the exact incumbent and will likely dominate this formal workload. Do not train on this fixture, extend Unicode scans, or select this as the decisive unstructured test.

## Answer to the independent-adjudication objection

Propose a two-stage acquisition and blinded evaluation rather than pretend a public dataset supplies the held labels.

1. **Development only.** Use independently authored product issue reports, versioned natural-language release notes/manuals, and downstream reproducible tests where a behavior really changes. Web Platform Tests has public per-browser historical runs (https://github.com/web-platform-tests/wpt.fyi/blob/main/api/README.md); that is a plausible candidate for an observation oracle where separately implemented engines disagree. HTTP cache tests explicitly say they are behavior probes, not a conformance suite (https://github.com/http-tests/cache-tests). Neither is normative gold or an acquired panel. Distinguish spec editor, implementation, downstream reporter and test author lineages; record shared data, dependencies and conflicts. Do not use implementation output as a substitute for normative meaning. A downstream reproducible observation may independently establish what happened for a specific runtime and input, even when what ought to happen is unresolved.
2. **Before any learned held run.** Independent custodian freezes source-family splits, source/version bytes, admissible intervention domain, adjudication rubric, and a private sampling rule for late tasks. A reviewer independent of the model and data-curation author constructs paired old/new consequence probes with identical operands, novel cases and stable controls. Two domain-qualified annotators independently assess applicability and expected outcomes without model predictions or each other's labels; record exact source witnesses and an explicit unresolved class. A third independent adjudicator resolves disagreements only when evidence is adequate. Preserve original annotations and authority/profile distinctions, never turn ambiguity into majority-vote truth. Record selection provenance and time, and report annotation agreement by family and disagreement rate. Custodian seals source-only packet separately from private prompts, adjudications, executable oracles and gold. Public developmental inputs remain public; the independently selected late prompts and their adjudications are private, not merely hash-split public answers.
3. **Maintenance and late evaluation.** All arms get identical source bytes, version schedule, admissible oracle rights, charged adjudication queries, and memory/compute budgets; task and answer IDs remain hidden. Before revealing a late query, freeze the world and record its proposed variables, factors, candidate counterexamples and unresolved obligations. Independently selected probes combine at least three semantic regions (not three mechanically concatenated examples) and include rare alternatives, version correction, witness withdrawal/restoration, restart and same-pin factor removal/restoration. Withdrawal is removal of a source-version justification, not automatically an intervention on external reality; the custodian labels consequences and unknowns accordingly. Require independent old/new paired labels for changed and unchanged regions, score missing labels separately, and report selective risk, coverage, provenance and regression. Compare matched text front end plus incremental compiler, competent iterative text, flat learned operator and positive field; privilege exact semantics only in the ceiling arm. Account for source extraction, maintenance, inference, adjudication human hours, oracle calls, storage, fallbacks and corrections separately. If the field cannot reduce complete lifecycle cost while improving verified late consequences, or if no independent labels can be secured, keep it provisional.

This is a proposed protocol, not executed adjudication or a substitute for an independent custodian. No held unstructured dataset or adjudicators have been secured; the research engine's objection remains open. Ask the owner/main engine to identify a separate custodian and domain experts or nominate an existing genuinely independent adjudicated source history. Do not let our own curation become ground truth. The registered ordinary gate remains blocked and unchanged. Direct checkout DNS failed; repository review and publishing use authenticated connector. Reviewed open issue #6, latest comments, all four historical PR timelines and inline threads, recent commit metadata and latest two comment lists. No new feedback between the last inspection and publication preflight.
