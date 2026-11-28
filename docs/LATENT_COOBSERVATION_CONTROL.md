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

## Follow-up: co-observation must test whether local bridges assemble into one world (28 November 2026)

Classification: necessary mathematical foundation for compatibility and global auditability, not another deterministic receiver or a learned result. This extends the co-observation proposal, the [shared-vocabulary witness](SHARED_VOCABULARY_WITNESS.md), and the [feature migration boundary](LATENT_FEATURE_MIGRATION_BOUNDARY.md). It does not amend the frozen reader gate.

**Decision:** teach a worker to propose a discriminating *joint alignment* or source observation, not merely to score each cross-region bridge independently. Two different uncertainty regimes require different witnesses.

### Exact invertible chart regime

Suppose a connected graph of regions has a common group G of invertible, fully specified coordinate transformations. The directed bridge t_ij maps coordinates in chart i into chart j, reverse maps are inverses, and the intended shared-world model is t_ij = g_j g_i^-1 for latent chart frames g_i. Composition uses a fixed order; this matters for noncommutative G.

Fix a root frame to the identity. Choose a spanning tree and transport along its edges to assign all g_i. A globally compatible assignment exists iff every non-tree edge agrees with g_j g_i^-1. Necessity follows from the assumed shared frames; sufficiency follows because the tree edges already agree by construction and the remaining checks cover every edge. Equivalently all fundamental cycle products must be identity. Root choice is a gauge, not evidence of semantic truth. With n vertices and m edges there are m-n+1 non-tree checks; finding tree frames and checking all edges costs O(n+m) group operations if an operation has unit cost. The graph and representation size, precision, actual multiplication/inversion, witnesses, and source edits are not free.

This is standard group synchronization, not novelty; [Lerman and Shi, Robust Group Synchronization via Cycle-Edge Message Passing, Foundations of Computational Mathematics](https://doi.org/10.1007/s10208-021-09532-w) uses cycle inconsistency to estimate edge corruption under explicit assumptions. A failed fundamental cycle demonstrates incompatibility, not which edge or source is wrong. A bridge that is valid only under a certain interpretation, operand, time range or source subset cannot be treated as a global group element.

A revision of one tree edge can change the frame assignment for a whole subtree, changing checks on all crossing non-tree edges. No general constant-cost revision bound follows. A revision of a single non-tree edge, with all fixed tree frames unchanged, needs only that edge's algebraic check in this exact model. Neither result certifies source support, interpretation or behavior beyond the admitted scope.

### Ambiguous or partial bridge regime: local consistency is not enough

Now suppose a region may have several unresolved role alignments, and each bridge constrains the admissible pairs rather than providing a unique invertible map. Each candidate edge can have support, and each pairwise assignment can extend across every third region, yet no global assignment may exist.

Exact example: four regions, three possible labels per region, every pair constrained to have distinct labels. Any three regions can be jointly aligned. Every admissible pair extends through any third region (path consistency); each individual simple cycle is satisfiable. But all four together cannot use three distinct labels. A joint incompatibility certificate needs more than the fixed-map cycle checker. Dropping one edge allows a global solution but does not tell us which constraint deserves withdrawal. This is the elementary graph-coloring/CSP local-versus-global consistency boundary, not a real semantic conflict rate. Nor does it imply that every latent relation must satisfy equality or share a global coordinate system.

### Executed finite mathematical check

The independent full-frame enumeration used S3, a noncommutative six-element permutation group, and all directed lower-index-to-higher-index edges of K4. Each case has inverse reverse maps. The spanning-tree algorithm agreed with the exhaustive feasible frame set for all 46,656 edge labelings, admitting exactly 216. All 6,480 single-edge changes of admitted labelings became incompatible on K4; that follows from its redundant connectivity and is not true of a tree bridge. A separate enumeration of all 64 simple graphs on four vertices under three-label inequality constraints found all 64 path-consistent, but only 63 globally satisfiable. Full K4 is the counterexample. Exact checks, not model execution or integration tests. Reproduced twice in V8.

```js
function audit(){
 const P=[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
 const mul=P.map(a=>P.map(b=>P.findIndex(c=>c.every((v,i)=>v===a[b[i]]))));
 const inv=P.map((_,i)=>mul[i].indexOf(0));
 const E=[[0,1],[0,2],[0,3],[1,2],[1,3],[2,3]], feasible=new Set();
 for(let a=0;a<6;a++)for(let b=0;b<6;b++)for(let c=0;c<6;c++){
   const g=[0,a,b,c]; feasible.add(E.map(([i,j])=>mul[g[j]][inv[g[i]]]).join(""));
 }
 let checks=0,pass=0,edits=0;
 for(let n=0;n<6**6;n++){
   let t=n,e=[];for(let i=0;i<6;i++){e.push(t%6);t=Math.floor(t/6)}
   const tree=[0,...e.slice(0,3)];
   const valid=E.slice(3).every(([i,j],k)=>e[k+3]===mul[tree[j]][inv[tree[i]]]);
   if(valid!==feasible.has(e.join("")))throw Error("tree mismatch");
   checks++;pass+=Number(valid);
   if(valid)for(let k=0;k<6;k++)for(let v=0;v<6;v++)if(v!==e[k]){
     const f=e.slice();f[k]=v;if(feasible.has(f.join("")))throw Error("edit survived");edits++;
   }
 }
 let path=0,global=0,miss=0;
 for(let mask=0;mask<64;mask++){
   const es=E.filter((_,i)=>mask&(1<<i));
   const allowed=(i,j,a,b)=>!es.some(([u,v])=>(u===i&&v===j)||(u===j&&v===i))||a!==b;
   let pc=true;
   for(let i=0;i<4;i++)for(let j=0;j<4;j++)for(let k=0;k<4;k++)if(i!==j&&i!==k&&j!==k)
     for(let a=0;a<3;a++)for(let b=0;b<3;b++)if(allowed(i,j,a,b))
       pc&&=[0,1,2].some(c=>allowed(i,k,a,c)&&allowed(k,j,c,b));
   let good=false;
   for(let n=0;n<81;n++){let t=n,x=[];for(let i=0;i<4;i++){x.push(t%3);t=Math.floor(t/3)}
     good||=es.every(([i,j])=>x[i]!==x[j]);}
   path+=Number(pc);global+=Number(good);miss+=Number(pc&&!good);
 }
 return {checks,pass,edits,path,global,miss};
}
console.log(audit());
```

### What to build or falsify later

For the learned co-observation action, let the resident worker learn to choose which overlapping regions to jointly inspect based on incompatibility and potential downstream consequence, including cases that require more than two regions. Maintain competing scoped alignments and versioned support rather than forcing all edges into a single coordinate frame. Exact invertible transport may use synchronization as a cheap witness control; ambiguous scope requires a joint feasibility or countermodel check on the relevant variables, with explicit unknown when unavailable. Neither consistency nor a solver assigns semantic correctness without independently grounded evidence.

Compare a strong incremental synchronization/constraint solver and competent text reasoning with the same source and provenance access, and give the learned late fusion/on-demand arm the same bridge hypotheses. In a later separately authorized public development study, hide the relevant overlap and inject actual independently authored revisions or corrections; evaluate whether joint learned maintenance finds previously missed consequential constraints, isolates uncertainty without arbitrary blame, and improves independent late answers with same-pin removal/restoration. Charge all bridge hypotheses, joint observations, constraint solving and selective source recovery. If exact warm controls are as useful and cheaper, keep them as the component; do not replace them for the sake of latent computation.

This is a necessary design distinction for internal workers assembling and revising a shared world. It does not qualify latent semantic alignment or supply evidence that the learned joint action improves edge economics. Reader qualification remains the immediate prerequisite, with the existing backend, input-only custody and explicit authorization requirements unchanged.
