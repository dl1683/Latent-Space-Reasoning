# Experiments

Sandbox experiments on the Latent Atlas, newest first. Each entry states the capability tested, the
simplest control it had to beat, the pre-registered gate, the result, and what we learned. Machine-readable
records are in [`ledger.jsonl`](ledger.jsonl). Experiments run outside the core package (`atlas/` is not
modified by them); a result changes the core only through a separate reviewed commit.

Conventions: held-out panels are never used for tuning; statistics are paired, source-family-clustered
bootstrap (B = 2000, 95% CI); "pass" means the CI excludes zero in the pre-registered direction. Private
corpora are reported as anonymized aggregates only.

---

## 2026-12-10 — G4: Atlas-first vs blind lexical vs hybrid search on multi-hop QA (confirmatory)

**Question.** At matched native-search and file-open caps, does Atlas-first retrieval improve recall of zero-overlap
supporting paragraphs compared with blind lexical or hybrid lexical-plus-dense retrieval? A task is zero-overlap if at least
one supporting paragraph's title and text share no normalized content tokens with the question.

**Setup.**
- Corpus: MuSiQue answerable dev, 21,100 content-hashed paragraph files.
- Tasks: 2,417 questions grouped into 528 families (union-find over shared hops, paragraphs and near-duplicates), capped at
  2 tasks per family, split family-disjoint into a dev panel (248 tasks, recipe selection only) and a held-out panel
  (573 tasks: 434 ordinary, 139 zero-overlap in 113 families).
- All arms used the same scripted search policy. At the confirmatory budget, each arm could make up to 4 native search calls
  and 8 opens under a shared byte cap. Atlas also had one `orient()` call. In practice, Atlas used that call and 3 native
  calls per task, while each control used 4 native calls. All arms used 8 opens per task. Atlas and hybrid used the same
  encoder.
- On the dev panel, a recipe was eligible if its ordinary complete-set recall was at least hybrid's minus 2 pp and its warm
  round-0 p95 latency was at most 2x hybrid's. Of 28 recipes, 16 met the recall guardrail and 3 met the latency cap. None met
  both. The pre-registered fallback recipe was frozen and its hash recorded in the freeze log.

**Pre-registered rule.** The confirmatory metric at 8 opens is ZO-recall, the mean per-task fraction of zero-overlap
supporting paragraphs hit. A paragraph counts as hit when the opened byte ranges cover at least 50% of its labeled span.
Direction is `NEGATIVE` if either primary 95% CI has an upper bound below 0. Otherwise it is `POSITIVE` if both lower bounds
are above 0, and `INCONCLUSIVE` otherwise. The +5 pp target uses the Atlas−hybrid CI only. It is `MET` if the lower bound is
at least +5 pp, `RULED_OUT` if the upper bound is below +5 pp, and `UNRESOLVED` otherwise. The ordinary complete-set recall
guardrail `HOLDS` if the Atlas−hybrid lower bound is at least −2 pp and `FAILS` otherwise. The claim is `DESCRIPTIVE_ONLY`
if the panel misses the confirmatory count gate. On a confirmatory panel it is `SUPPORTS` only when direction is `POSITIVE`
and the guardrail `HOLDS`, and `DOES_NOT_SUPPORT` otherwise.

**Result (held-out, family-clustered bootstrap, B = 2000, 95% CI).**

| Contrast (8 opens) | Estimate | 95% CI |
|---|---|---|
| Atlas − blind lexical (ZO-recall) | +6.5 pp | [−0.8, +14.1] |
| Atlas − hybrid (ZO-recall) | −0.7 pp | [−5.9, +4.3] |
| Ordinary guardrail: Atlas − hybrid (complete-set recall) | +1.6 pp | [−0.7, +4.1] |

Direction `INCONCLUSIVE`. The +5 pp target versus hybrid is `RULED_OUT`. The ordinary guardrail `HOLDS`. Overall claim
`DOES_NOT_SUPPORT`.

ZO-recall at 8 opens: Atlas 0.245, hybrid 0.252, blind 0.180. Complete-set recall by budget (zero-overlap / ordinary),
descriptive:

| Opens | Atlas | Hybrid | Blind |
|---|---|---|---|
| 4 | 0.151 / 0.366 | 0.180 / 0.366 | 0.108 / 0.253 |
| 8 | 0.216 / 0.507 | 0.237 / 0.491 | 0.173 / 0.366 |
| 12 | 0.259 / 0.562 | 0.273 / 0.546 | 0.194 / 0.399 |

At 8 opens, total wall time across the held-out panel was 223.36 s for Atlas and 105.82 s for hybrid, a ratio of 2.11x.
Round-0 p95 latency was 0.298 s for Atlas and 0.051 s for hybrid.

**What we learned.** At 8 opens, the ZO-recall estimates were +6.5 pp versus blind lexical and −0.7 pp versus hybrid. Both
confidence intervals crossed zero. Atlas had lower zero-overlap complete-set recall than hybrid at each of the three tested
budgets. At 12 opens, their ZO-recall point estimates were equal, and their zero-overlap complete-set recalls were 0.259 and
0.273, respectively. This result covers one corpus, the frozen fallback recipe, and a scripted CPU searcher.
