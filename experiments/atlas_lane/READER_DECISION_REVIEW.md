# Reader decision review, 2026-12-01

Classification: component design review. These are proposed controls for the
plan, not training approval or executed results. Review began at `54a9c80` and
was reconciled with `1ae9ee9`. The new [lane index](README.md) and
[sentinel](sentinel/SENTINEL_20261201T0701Z.md) report an active local reader
implementation and a 72-task development SMOKE panel. Their code and results
are not yet available in that commit for independent inspection. This peer
review stays outside the actively owned `reader/` directory.

The sentinel identifies Nomic and `convaiinnovations/laya@44240c3b` for that
reader. The older Qwen/PCA atlas discussed below is a separate control; its
inputs and scores must not be assigned to the active reader by assumption.

### Resolve the input before comparing initializations

Specify whether the reader receives the 48 region centers, retained passage
codes, or both. These carry different information. The existing
[`CorpusAtlas.route`](../joint_corpus_v1/atlas.py) scores all passage codes
before returning region summaries. A reader given only centers does not receive
the same corpus detail. Joint attention over centers is not joint contextual
encoding of all raw documents. Score rare bridges and contradictory supports
separately so an average routing improvement cannot hide their loss.

Audit and reuse the earlier
[`JointCorpusModel`](../joint_corpus_v1/joint_corpus.py) where appropriate.
It already has document/slot attention and a recurrent evidence reader. Its
input consists of independently encoded document vectors; its read updates
query-local slot copies. The published PCA results do not qualify that neural
reader or demonstrate shared persistent writes. No checkpoint is qualified by
this review.

### Keep three measurements distinct

1. Error against the chosen projector target on unseen source groups.
2. Contextual hidden-state agreement, with an explicit source layer, insertion
   layer, pooling rule, matching rule, and token/position convention.
3. Per-need complete evidence-set recall and downstream answer/citation quality
   at a fixed source-read budget. Report the exact denominator and paired losses.

The mean of token input embeddings is a permissible cheap projector target,
but it is invariant to permutations of the same token IDs. Ordered relations
need not be. Therefore perfect mean-target fidelity cannot establish contextual
or relational fidelity. This is a property of that target, not an observed
failure of a fitted projector. Test task-relevant binding changes before
investing in a better fit to the same target.

Replacing that target with a contextual state does not by itself establish a
compatible soft-token interface either. A final-layer state inserted at the
input layer is processed through the backbone again. Specify and qualify the
adapter and insertion point through behavior, not just geometric similarity.

Fit all projectors and heads on TRAIN only, including closed-form ridge/LDA.
Group splits by source family and revision before constructing pairs. Between
the two SGD arms, hold backbone, trainable parameters, examples, optimizer
budget, and stopping rule fixed; change initialization only. Separately verify
that the actual backend accepts soft tokens and provides the required per-need
region outputs. A fixed typed-choice head is not automatically that interface.

### Use the new results without overextending their conclusion

The published [P1 tables at `1ae9ee9`](https://github.com/dl1683/Latent-Space-Reasoning/blob/1ae9ee9/experiments/atlas_lane/probes/space/REPORT.md)
support a strong lexical-plus-dense comparator. They do not establish lexical
dominance or that dense value is confined to zero-word-overlap cases:

| Published measure at 100 unit reads | BGE-small | BM25 |
|---|---:|---:|
| Localized obligations recovered | 486/612 | 488/612 |
| Complete localized task sets | 225/314 | 218/314 |

These are aggregates of the published development tables, not rerun results.
The complete-set sums are `62+144+4+15` and `32+171+2+13`; the denominator is
`80+200+6+28`, excluding two Loong tasks without localized labels. Completeness
here means only the localized label set, not all evidence required for an
answer. The same report gives Nomic 507/612 localized obligations, so even the
micro result does not support saying BM25 beats all dense encoders. Neither
aggregate establishes general superiority; per-task paired losses remain
necessary.

Use the reader's own pinned representation for its cosine and independent
controls. Compare a lexical/dense merge under one common total read/token
budget, with deduplication, fusion and tie rules fixed in advance. The raw
union of two top-100 lists may cost 200 reads. Trimming it back to 100 can evict
previously recovered evidence, so report both gained and lost obligations and
complete task sets. Do not infer matched-budget union recall from these
separate ranking totals. Preserve candidate-set membership and channel-specific
rescues separately from any rank-fusion score: RRF and a set union are different
controls. Small count differences alone establish neither statistical
equivalence nor that a difference is noise. The reported stop on residual-based closure and
adoption of a random-basis control are already acted-on feedback; this review
does not reopen those probes.

### Attribute joint computation, not just fitting

Alongside the existing cosine and random-code controls, specify a matched
independent-region scorer: each task/region pair is processed independently,
with no attention path through shared task or summary tokens connecting regions.
Simply masking region-to-region attention can leave such a path across layers.
A post-hoc mask measures disruption; a matched fitted control is needed to
separate useful joint computation from added capacity. Report its actual cost
and charge its fitting to the same reviewed lane budget. A tie leaves the
incremental benefit of joint computation unestablished on that panel; it need
not invalidate a useful routing component.

Use fixed-query paired corpus variants whose decisive content changes while
region IDs, source IDs, or ordering cannot reveal the answer. Include an
unrelated-edit control and region-order permutations with outputs mapped back.
Label authored variants as development interventions. Failure of a particular
head is not proof that all information is absent from its input representation.

A routing result remains useful component progress even when a harness performs
the final exact reading. Passing this test does not establish native answers,
query-blind shared maintenance, or the larger persistent-world result. Select
the next experiment by which of those uncertainties it resolves.

Feedback incorporated: [input contract](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7303426590),
[static versus contextual fidelity](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7303585745),
and [matched three-arm comparison](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7303648245).
The [new probe/sentinel handoff](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7303777401)
changed the baseline and status discussion above. The narrow interpretation
disagreement is recorded explicitly: its lexical/dense headline is stronger
than its published complete-set and Nomic results warrant.
The later [independent D3 review](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7303965907)
reinforces matched source/token budgets, union-versus-fusion attribution, and
separate source, deciding-span and supporting-path recovery. Those conditions
are compatible with this review; that comparison has not been executed here.
