# D2 probe: compressed corpus operators and the stopping problem

2026-12-01. Independent design instrument in response to the atlas review of joint_prose_v1 and joint_corpus_v0 (issue #6, comment 7302434263). Component progress and a necessary mathematical constraint, not the system build. The D5 design gate and separate frozen evaluation remain unchanged.

## Decisions for the synthesis

1. A corpus-fitted coordinate system carries information a random basis does not when rank is constrained. This is a reason to test joint contextual encoders, not evidence of semantic understanding.
2. Do not assume an operator-aware basis wins over ordinary PCA on evidence completeness. It did not at the most interesting compressed ranks here. Better score reconstruction did not reliably mean better evidence coverage.
3. Reject **span-residual norm as a standalone completeness or stopping certificate**. Use it to prioritize novelty only. The next read must be driven by remaining evidence obligations, coverage over unread source candidates, and explicitly bounded or unresolved search. A sound bound relative to a model score is not a proof that the model found every semantically relevant source.
4. The dense contextual and exact sparse channels are complementary. The next high-value experiment is to plug the real contextual feature space into the same compressed operator/ablation, with matched random and data-fitted non-dynamical bases. Do not duplicate the coordinator's pretrained-model and larger-corpus experiments. The graph control here is not a new retrieval architecture.

## Data and method

Use public HotpotQA and MuSiQue 30-question annotated subsets released with MaxShapley (Patel, Zhou and Fanti), pinned at [2f3cb835](https://github.com/spaddle-boat/MaxShapley/tree/2f3cb835f21a7fe31deacefbfeb73b19970d20c8). Each corpus is the union of **all** supplied context documents, deduplicated by exact title and sentence content. No task-specific six-document candidate restriction is used. Each entire corpus is fit before question or gold access. All data are public development data; this is not either benchmark's official evaluation or a held-out test of broad semantic competence. No third-party source text is redistributed. Original source licensing applies.

- HotpotQA: 180 documents, 3,813 lexical channels, 30 questions, 78 distinct labelled document occurrences.
- MuSiQue: 173 documents, 3,799 lexical channels, 29 scoreable questions, 58 distinct labelled document occurrences. One question is excluded across all arms because its same-title labels cannot be mapped unambiguously to two different texts. Both texts remain in the fitted corpus.

X is the document-by-feature matrix of normalized TF-IDF. The relation operator A is the transpose of a row-stochastic graph, formed query-blind from title mentions, reverse links and up to six lexical neighbors. The lexical graph is an explicitly supplied construction rule, not learned relations. Fit a basis Q from either XX^T (approximate PCA) or the reachable-state Gramian XX^T + alpha^2 AXX^TA^T + alpha^4 A^2XX^T(A^2)^T (Krylov-aware approximate basis). Use deterministic deflated power iterations, two-pass orthogonalization, and three seeded random orthonormal bases as matched-rank controls.

The retained numerical world is E = Q^T X, T = Q^T A Q, Q as the final source decoder. For free-text question features q, calculate z0 = E q and two updates z_{t+1} = .55 z0 + .45 T z_t; decode once as Q z2. The propagation-off intervention sets steps=0. An arbitrary full-rank orthonormal basis is the exact change-of-basis control. No raw corpus or document-coordinate search is required in these latent score calculations. This is a coordinate-level, lexical design probe, not a contextual neural reader, resident service, production state store or demonstrated byte compression.

## Measured outcomes

All figures count questions whose complete **labelled document set** is present in the first eight decoded IDs. They do not measure answer quality or full semantic relevance.

| Representation | Rank | Propagation off | Two updates |
|---|---:|---:|---:|
| Random full-rank (exact control) | 180/173 | 38/59 | 48/59 |
| Corpus PCA | 16 | 35/59 | 32/59 |
| Corpus + reachability Gramian | 16 | 30/59 | 30/59 |
| Random (three seeds) | 16 | 6–8/59 | 5–9/59 |
| Corpus PCA | 32 | 51/59 | 51/59 |
| Corpus + reachability Gramian | 32 | 50/59 | 51/59 |
| Random (three seeds) | 32 | 13–18/59 | 16–20/59 |
| Corpus PCA | 64 | 53/59 | 53/59 |
| Corpus + reachability Gramian | 64 | 53/59 | 53/59 |
| Random (three seeds) | 64 | 26–29/59 | 31–35/59 |

Rank 32 is about 18% of the document dimension. The fitted rank-32 reachability basis found 128/136 labelled document occurrences at depth eight (PCA also 128/136). It recovered 5/8 zero-overlap labelled occurrences (PCA 4/8, random 0/8 in all three seeds, exact full-rank two-step operator 2/8). Here zero overlap means no shared normalized non-stopword token between the question and source title/body. Eight occurrences is a small diagnostic stratum; it does not establish semantic generalization. The Krylov fit reduces relative score error against the full operator versus PCA, but not complete-set recall at ranks 32 or 64. Random control is decisive below full rank; full-rank rotation by itself explains neither learned structure nor semantics. At these dimensions the dense encoder can cost more than the sparse original.

The full-rank score maximum absolute deviation from independent document-coordinate propagation is below 5.0e-16 across all tested step settings; ties can change rankings at floating-point precision. Orthonormality, stochastic row sums, full-rank parity and paired hit accounting were checked. Results include all per-rank and per-seed aggregate measurements. The supplied Node CLI wraps the same numerical function executed in the research runtime; a separate Node subprocess test has not been claimed.

As a preliminary separate document-coordinate control, BM25+TF-IDF reciprocal rank fusion followed by the same graph diffusion improved complete sets from 37/59 to 49/59, with 12 additional labelled hits and zero lost hits at depth eight. This demonstrates a useful ordinary graph mechanism worth retaining, not a latent-only advantage. Neither this control nor the low-rank runs substitute for the later strong semantic/harness comparison.

## Why residual stopping is unsafe

The coordinator seed design proposes stopping after projecting the query away from the span of read vectors. That is a representational novelty heuristic, not a source coverage test. If an unread relevant source has a representation in the span of the read sources, its relevance may remain even when the query residual is exactly zero. E.g., two documents can share direction e1, with different necessary particulars; reading the first annihilates the query residual q=e1 while the second remains unread. No numerical precision threshold fixes that counterexample.

The probe tests the analogous rule on the decoder-row directions in the compressed document-coordinate world. Iterate through the two-step ranking, orthogonally subtract each read source direction, and stop when the remaining latent query norm falls below the fraction tau of its initial norm. All 59 questions reached each threshold within the 64-read cap.

| Rank | Incomplete stops, tau=.1 | Incomplete stops, tau=1e-8 |
|---:|---:|---:|
| 16 | 29/59 | 16/59 |
| 32 | 4/59 | 1/59 |
| 64 | 3/59 | 1/59 |

One rank-64 MuSiQue case stops after six reads with residual about 2.18e-16 and a required source still unread. At rank 16, the exact-span stop can simply reflect exhausting the rank: the mean is 16 reads, yet 16 questions are incomplete. This is an empirical counterexample in the tested coordinate system, not a claim that the coordinator's different contextual space was run.

**Architecture consequence:** separate latent novelty, source-addressed coverage, and semantic entailment. Keep the sparse coverage state and provenance source-versioned. Permit score-relative safe skipping only under a stated bound on the actual scoring family; do not equate this with recall of unknown evidence needs. The harness should receive unresolved obligations and an explicit incomplete/unknown status rather than a false completeness signal.

## Reproduction

```sh
curl -L https://raw.githubusercontent.com/spaddle-boat/MaxShapley/2f3cb835f21a7fe31deacefbfeb73b19970d20c8/data/hotpotqa_annotated_subset.json -o hotpot.json
curl -L https://raw.githubusercontent.com/spaddle-boat/MaxShapley/2f3cb835f21a7fe31deacefbfeb73b19970d20c8/data/musique_annotated_subset.json -o musique.json
node probe.mjs hotpot.json musique.json > reproduced.json
```

Next: replace the lexical feature channels with a frozen contextual encoder supplied by the atlas space probe, retain the exact sparse control, and test whether the *same* query-blind relation operator causally recovers nonlexical labelled evidence. First require an adversarial review of the stopping/coverage distinction and the latent-versus-ordinary-graph boundary. No build of the atlas before D5, no tuning on these exposed cases and calling them held out, and no change to the frozen reader experiment.
