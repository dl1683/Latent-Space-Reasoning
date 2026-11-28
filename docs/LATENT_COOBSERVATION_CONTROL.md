# Cross-source co-observation: a test of the persistent latent library

28 November 2026. Mission-directed architecture/literature review, not a new receiver, learned result, or authorization. Based on `3b0913b9`. The frozen ordinary gate, independent custody, and reader-first sequence are unchanged.

## Decision

The [local library proposal](COUNTEREXAMPLE_DRIVEN_LATENT_LIBRARY.md) needs one more discriminating comparison: whether individually preserved source representations can actually be **jointly used to invent a new representation** when an independent source arrives. Exact retention of earlier learned modules is not enough to establish this. The design should allow bounded, query-blind joint computation over retained observations from different source regions, not just sequential module fitting or distillation of previous answers. This is a hypothesis to test, not a claim that raw replay is unnecessary.

## External evidence and its boundary

Hess, Jha, van de Ven and Tuytelaars, [Forgetting, plasticity, and co-observation: a third facet of continual learning](https://arxiv.org/abs/2608.18803), 19 August 2026, study randomly partitioned vision datasets. Their diagnostic preserves a copy of each sequential checkpoint and uses a downstream linear probe over concatenated features (also with PCA dimension matching). Cumulative joint training instead samples from the accumulated data. The last-chunk means in Appendix F give the following descriptive differences, computed in percentage points:

| Setup | Cumulative joint minus checkpoint ensemble | Cumulative joint minus PCA ensemble | Offline joint minus cumulative joint |
|---|---:|---:|---:|
| Supervised CIFAR-100 | 3.90 | 4.04 | 0.89 |
| Supervised ImageNet-100 | 2.20 | 2.18 | 0.93 |
| Barlow Twins ImageNet-100 | 2.25 | 1.97 | 2.92 |
| I-JEPA ImageNet-100 | 2.82 | 3.81 | 6.71 |

Thus all four reported means favor cumulative joint training over both checkpoint-retention variants; this is not a significance test or independent replication. The source paper's Appendix C explicitly acknowledges that frozen sequential checkpoints do not reproduce the transfer dynamics of an ideal continual learner. Its distillation-enhanced checkpoint ablation does not eliminate the observed gap, but it does not prove an impossibility for other learners, a causal decomposition of every error, or transfer to language. Linear probing is a restrictive downstream readout, not a capable joint latent reasoner. The ensemble is a diagnostic, not an edge-economic comparator. A stronger nonlinear fusion of its retained states could behave differently. No claim about provenance, source corrections or late corpus reasoning follows from the paper.

Arithmetic check (integer hundredths of a percentage point, in order naive, ensemble, PCA ensemble, cumulative joint, offline joint):

```js
const rows = [[6464,7039,7025,7429,7518],
              [7827,8055,8057,8275,8368],
              [6925,7125,7153,7350,7642],
              [5383,5982,5883,6264,6935]];
const expected = [[390,404,89],[220,218,93],[225,197,292],[282,381,671]];
rows.forEach(([n,e,p,j,o],i)=>{
  const d=[j-e,j-p,o-j];
  if(d.some((x,k)=>x!==expected[i][k]||x<=0)) throw Error("table");
  if((e-n)+(j-e)+(o-j)!==o-n) throw Error("partition");
});
```

## Architecture implication: selective latent joint learning

Retain stable source-associated observations as proposed in [feature migration](LATENT_FEATURE_MIGRATION_BOUNDARY.md), plus separately revisable learned computation. When a source or rule changes, a learned worker may propose a cross-region co-observation batch: a set of old and new latent observations that might jointly identify a new semantic distinction or reusable operation. A joint-state transition or local module can then learn from this batch without updating the global encoder. The resulting module needs independently scoped evidence, a version and an applicability policy. A separate challenger searches for a discriminating source or counterexample, including alternative alignments and role bindings. The old pin remains inspectable; unsupported new connections are unresolved, not facts.

This is different from replaying the prior module's output: a new distinction may not have been identifiable from that output. It is also different from revisiting every document. With N old regions and M new ones, naive all-pairs proposal enumeration alone has N*M candidates; no sublinear scheduling claim is justified. Use a bounded learned proposal policy with ordinary lexical/semantic sampling and exact relation candidates as strong baselines. Measure the omitted consequential links, not just hits among the selected pairs.

The new design question is whether frozen, source-associated observations preserve enough information for joint learning *across* regions. If not, the exact source fallback must be counted, and the one-time-encoding claim loses scope. A joint update on already retained latent observations is permitted internal maintenance, but not free: count every latent row visit, intermediate activation, training step, verification, stored alternative, and source recovery.

## A later comparison, not an added mandatory gate

After the registered reader/planner qualification and independent operation comparison, consider a separately authorized acquisition study with independently authored source histories and late tasks. Include histories where individually plausible interpretations become incompatible or informative only when a second source arrives. Do not supply the relevant pair, operation ID, semantic axis, or task to maintenance. Preserve irrelevant and misleading neighbors and at least one source correction that reverses the consequential bridge. Compare, under the same source pin, readout, and lifecycle budget:

1. Frozen local modules with the same retained observations and a strong joint task-time readout, but no query-blind cross-region learning.
2. The same inventor with bounded query-blind joint latent observation batches and a local revisable operation. Give it a randomized/ordinary matching scheduler control to isolate whether learned batch selection matters.
3. The same inventor with charged selective raw-source joint training or textual reasoning before tasks; an unrestricted joint raw replay is an explicitly expensive diagnostic, not the claimed production baseline.
4. Warm exact/symbolic and competent text controls with equivalent evidence and fallback rights. Include the same inventor operating on demand, per [offline recurrence comparator](OFFLINE_RECURRENCE_COMPARATOR.md).

Hold architecture/parameters and training steps matched for arms 1 and 2 as far as their different access regimes permit; report remaining differences rather than pretending a perfect isolation. Freeze all maintenance before releasing tasks. Independently score complete grounded late answers, useful cross-source operations applied on two independently chosen operands, missed critical needs, contradictions, provenance, and withdrawal/restoration. Remove only the acquired cross-region operation at the same pin and restore it; add a shuffled or wrong-revision control. A local retention check is separate from late task performance. Include zero-query revisions and actual memory/energy/latency measurements.

Falsification: if strong late fusion matches the maintained module, query-blind cross-region learning has not earned its cost on that workload. If only raw joint access works, the frozen latent observation substrate is insufficient for the tested new distinctions. If both succeed, compare cost and paired losses; do not conclude a latent advantage from a weak separate-checkpoint probe. If the warm exact/text controls dominate, keep the technique as a supporting component only. No additional experiments are authorized here.

This directly addresses the risk that an evolving library of individually sound modules remains a set of isolated memories rather than a world that discovers global structure. Reader qualification is still the immediate blocker.
