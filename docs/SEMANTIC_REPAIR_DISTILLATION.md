# Learn to repair meaning, not merely fit the next answer

27 November 2026. Classification: mission-directed architecture / learning design, with an independently authored public semantic correction and exact local mathematical audit. Base a67277de. No pretrained execution, private packet access, change of launch authority, or new deterministic receiver. This proposal does not replace the registered competence gate.

## Decision

The negative codec and retained-readout results show that cheaply rediscoverable structure and supplied operation masks do not justify a persistent world. The next bottleneck is *semantic compilation*: learning which meaning is wrong, which links must change, and how a correction generalizes to other entities and questions before those questions exist.

I propose cross-world **repair distillation**, not per-question CoT compression. An expensive semantic teacher and independent checker run during development/construction; the small resident world learns latent operations that perform the correction and propagate its consequences. A teacher may explain or formalize, but its text and executable formulas are not resident student state or an inference-time execution path. Ordinary text-to-program compilation and an incrementally repaired symbolic world are strong competitors, not strawmen.

Distinguish three events in WorldPin: new source evidence; a real rule change; and a *corrected interpretation of unchanged evidence*. The third advances the interpretation/operator generation, not the underlying source version. A corrected parse is not a change in the law or in the historical fact.

## An independently authored revision corpus, with a warning

The original [FOLIO paper (EMNLP 2024)](https://aclanthology.org/2024.emnlp-main.1229/) pairs human-authored natural-language reasoning problems with FOL annotations and an inference engine. More useful for this experiment is [Fixing FOLIO and MALLS, revised 3 September 2026, Table 1 and Appendices D–G](https://arxiv.org/html/2606.02837v2). The authors audited 275 FOLIO validation instances: 117 had erroneous formalizations (including 88 semantic and 29 syntactic errors), 49 were ambiguous, and 37 belonged to both categories. They also report 8.4% incorrect NLI labels. These are the audit's reported counts on that split, not a measured LSR error rate or an estimate for all corpora. Do not combine denominators from different FOLIO releases.

The released [curation repository](https://github.com/dslab-uniud/Fixing-FOLIO-and-MALLS) is a candidate *public development* resource. Appendix D describes old/new formulas, original-correctness flags, ambiguity tags, correction explanations, old/new conclusion labels, solver-derived labels and extra background assumptions. This is the rare setting in which the source words can remain fixed while a human corrects their computational interpretation. It is not an independently hidden test; public benchmark contamination is possible. Pin data version, inspect licence/data terms and independently check annotations before any acquisition or model run. No dataset was downloaded or used for training here.

Crucial constraint: a solver certifies consequences of a formalization, not faithfulness to natural language. A curated preferred reading of an ambiguous sentence does not make alternatives false. Distinguish human semantics, formal truth, ambiguity, unsupported background assumptions and solver timeout; charge both adjudication and execution. Treat formula changes marked originally correct as ontology normalization, not necessarily semantic errors.

From Table 1, the disjoint groups are 80 incorrect/unambiguous, 37 incorrect/ambiguous, 12 correct/ambiguous, 146 correct/unambiguous, totaling 275. Thus even removing every ambiguous item leaves 80/226 with an incorrect original formalization. These are counts of audited records, not independent stories or a claim about training-set size. This is a reason to prioritize verified correction supervision over mass self-generated chain-of-thought.

## Exact public worked correction: two links must be repaired together

Appendix E gives a real human correction in story_380: a chaperone predicate used the singular dance identifier in one premise and a plural variant in the other, and a student predicate had a spelling error. The authors also repaired several other problems and flagged ambiguity. The published example conclusion stays uncertain in both annotation versions. A conclusion-label-only reward therefore cannot diagnose all these corrections.

Isolate just the two affected implications; do not claim to execute the entire malformed original story or its repaired FOL. For a hypothetical named individual satisfying the stated club membership/inactivity/disinterest/community conditions, the first rule forces the chaperone fact. Define Boolean atoms c_old and c for the two dance identifiers, s_old and s for the two student predicates, and a for school attendance. In this local theory:

- old: c_old and not(c and s_old and a);
- link-only repair: c and not(c and s_old and a);
- student-only repair: c_old and not(c and s and a);
- both repairs: c and not(c and s and a).

Ask a new local probe q = s and a, not the paper's supplied conclusion. Exact enumeration of all 32 assignments in each of four theories:

| Repair | Satisfying assignments | q true | q false |
|---|---:|---:|---:|
| Neither | 14 | 3 | 11 |
| Student only | 14 | 2 | 12 |
| Dance link only | 12 | 2 | 10 |
| Both | 12 | 0 | 12 |

Both repairs are needed for the local theory to entail not-q. Before both, q and not-q are each possible. These are exact Boolean assignments in a deliberately isolated one-individual instance with the stated antecedent fixed; they are not probabilities, actual people, an end-to-end FOLIO run or measured learned accuracy. The identifiers and corrections are independently authored; the probe and antecedent are our public diagnostic. This shows why supervision solely at the final supplied question can miss meaningful internal corrections, and why link repair must test combined consequences rather than independently accepting a spelling match.

Executed in V8; reproducible check:

```js
const rows = [];
for (const link of [false,true]) for (const student of [false,true]) {
  let n=0, positive=0, negative=0;
  for(let m=0;m<32;m++) {
    const [oldDance,dance,oldStudent,s,attend]=
      Array.from({length:5},(_,i)=>Boolean(m&(1<<i)));
    if (!(link?dance:oldDance)) continue;
    if (dance&&(student?s:oldStudent)&&attend) continue;
    n++;
    if(s&&attend) positive++; else negative++;
  }
  rows.push([n,positive,negative]);
}
if(JSON.stringify(rows)!==JSON.stringify([
  [14,3,11],[14,2,12],[12,2,10],[12,0,12]
])) throw Error("countermodel audit failed");
console.log(rows);
```

## Proposed learned mechanism

Prior work sets the floor. [CODI](https://arxiv.org/abs/2502.21074) distills explicit reasoning into continuous thoughts; a [2026 mechanistic study](https://arxiv.org/abs/2602.00449) reports partial shortcut paths on longer sequential tasks. [Interchange intervention training](https://proceedings.mlr.press/v162/geiger22a.html) trains network interventions to match an aligned causal model. [CLRS](https://arxiv.org/abs/2205.15659) provides execution trajectories for algorithmic reasoning. These do not establish our persistent-corpus contract, but latent distillation, intermediate supervision and causal interventions are not novel by themselves. We should adapt them rather than treat endpoint accuracy or a latent probe as proof of computation.

Proposed architecture:
- Frozen semantic backbone reused at ingestion; a small trainable world processor with source-associated slots, a learned router, and locally generated transition modules. Keep provenance and exact evidence separate. Learn role selection, not a fixed registry of predicate names.
- Teacher prepares paired versions of a semantic interpretation (possibly multiple acceptable readings), countermodels and checked consequences in training only. Compile these into teacher *targets*, not code for the student to execute. During ordinary world construction, student receives source text; a confirmed correction event contains only the same evidence/correction description available to the text competitor. The autonomous-discovery arm does not receive an edit location, corrected formula, ontology names, or future task.
- Learn a repair policy R(z,e) over world state z and maintenance event e. At training, teacher outcomes supervise a family of probes p on both old and repaired pins. Include probes where the output must remain unchanged, where exactly a scope/link changes, and where an unchanged earlier answer masks a changed downstream consequence.
- Use crossed *operator* transplant: create a module on donor world A; transport it to independent receiver world B with compatible role semantics but different fact values. Freeze B's other slots; compare predicted consequences to the independently checked revision of B, not donor outcomes. The module must compute on B's operands; no donor facts, answer labels, source IDs or teacher traces may travel with it except the explicit module version/role contract. Learned routing/coordinate alignment is part of the tested system. A source-specific fact patch is a different intervention and must not masquerade as a reusable operator.
- Train with endpoint loss, pre/post-repair consequence loss, stable-probe loss and crossed-intervention loss. Match outputs or outcome distributions rather than numerical latent vectors across independently encoded worlds; arbitrary latent coordinate changes need not change semantics. A teacher-certified transfer target is an experimental intervention, not an asserted equivalence over all future tasks. Penalize false closure, unauthorized cross-origin binding, routing collisions and unnecessary reopening. Record the whole cost of proposing, witnessing, rejecting, revising and storing modules.

For a finite development family of receiver worlds B, edit types e, independently checked probes p and reference outcome Y(B,e,p), an intervention loss can be written

    L_swap = mean ell(P(Transport(M(A,e), z_B), p), Y(B,e,p))

where M(A,e) is the donor's learned operator; no task p is available at module construction. Transport changes only the designated operation slot and declared adaptation map; receiver evidence remains B. Pair this with a no-edit identity loss and matched direct local repair. The essential control is donor-varying, receiver-fixed: a transported module's output should depend on receiver evidence, not donor answers. Conversely, receiver-varying with donor-fixed should change consequential results. Both are necessary diagnostics, not proof of universal causal abstraction. A bypass can still recompute from all receiver evidence; ablate the module and compare actual model work, restrict and charge text/evidence access, and test same-pin remove/restore before making a causal reuse claim.

## Minimum decision-changing evaluation (not authorized or run)

1. **Separate discovery from repair.** Public development: verify old/new annotation pairs and group by entire story and correction family, not by individual conclusion. Audit all semantic labels, preserve ambiguity and any added axioms explicitly. A second independently authored corpus (for example the proposed PolicyEngine text/rule study) must eventually establish cross-domain applicability. FOLIO alone consists of small constructed reasoning problems, not a corpus-scale real deployment.
2. **Freeze the shared learner.** An evaluator independently authors fresh story families, entities, contradictory/insufficient cases and late probes after the public development split is fixed. Hold out correction families, not merely names. Include an unseen combination of two corrections and unaffected probes. Verify each probe on old/new theory with an independent checker; distinguish unsat theory, true, false, both models possible, and solver unknown/timeout. For natural text, independent semantic review is necessary. Do not treat a classical inconsistent theory as proving all conclusions.
3. **Same inputs and budgets.** Compare full text/reasoning, competent text-to-FOL with solver, warm symbolic repair with dependency invalidation, static latent predictor, endpoint-only distilled recurrence, same architecture without intervention supervision, and full crossed-repair learning. Symbolic compilation must be allowed to retain and repair its discovered operators too; equal source access, comparable supervision, charge teacher/expert and tool work. An exact precompiled theory supplied by the evaluator is a separately labeled privileged ceiling, not the learned semantic comparator.
4. **Measure autonomous discovery and retained computation separately.** Before giving any correction hint, score the worker's proposed semantic defect and evidence. After a permitted correction event, measure changes in unseen probes and preservation of unrelated/historical pins. Test donor/receiver crossing, same-pin module removal, restoration and mismatched-role controls. Ensure the removed module is not silently regenerated during the scored run. Test multiple successive source/interpretation edits. Report pre-fallback and final accuracy, false closure, provenance fidelity, acquisition/adjudication cost, actual model calls, RAM/bytes, latency and energy where measurable. No claimed edge benefit from a small module in isolation.
5. **Kill decision.** If a competent symbolic/text baseline repairs the semantics and answers fresh probes at equal quality and lower total cost, do not scale the latent implementation. If endpoint-only distillation matches intervention-trained transfer, the added supervision is not justified. If donor transplant fails on different operands or does not causally improve matched inference, we have not demonstrated reusable computation. Only after held semantic competence, causal transfer and lifecycle economics succeed is a larger corpus/edge pilot warranted.

Practical path: first implement an evaluator-only paired-annotation importer and ambiguity-aware probe generator on an authorized public development subset. Independently verify formula parser, source spans, solver status and licence. Then choose a small frozen backbone and adapter with a separately approved resource preflight; no model run or threshold change is authorized by this design. The four-case ordinary-reader gate and independent custody remain untouched. The high-value work is now learning semantic repair and transfer, not another exact cache optimizer or codec experiment.

## Follow-up: identify the cause of a failed latent edit before changing the architecture (28 November 2026)

Classification: mission-directed architecture research with an exact mathematical check and primary-source numerical audit. No model, new receiver, held data, or gate change. Base 9524b902. The [native contextual composition result](NATIVE_CONTEXTUAL_COMPOSITION.md) exposes missing distinctions, but does not identify whether a learned semantic failure is caused by the retained representation, the operation objective, or binding the operation to the wrong evidence. Another exact interpreter demonstration would not resolve this. The immediate registered prerequisite remains ordinary-reader qualification.

### External evidence: a good probe is not a good operation

[Tan et al., What Can Latent World Models Know? v4, 26 September 2026](https://arxiv.org/html/2607.27017v4), section 5 and Appendix E, compare latent prediction with supervised physical-effect prediction on frozen robot-model trunks. Their Table 14 evaluates 1,788 mass-push starts; both heads receive current object/finger state and a specified action sequence. The alpha=0 arm adds no parameter information beyond the trunk and these shared inputs; alpha=1 also supplies actual physical parameters. Head training is matched, with three trunk seeds and a fixed head-training seed. The reported normalized squared effect errors (E) and effect slope ratios (S; ideal 1) are:

| Frozen trunk, parameter access | E: latent target | E: effect target | S: latent target | S: effect target |
|---|---:|---:|---:|---:|
| Coordinate, alpha=0 | .34 | .19 | .18 | .60 |
| Baseline, alpha=0 | .33 | .19 | .01 | .06 |
| Coordinate, alpha=1 | .33 | .15 | .45 | 1.16 |
| Baseline, alpha=1 | .31 | .14 | .38 | 1.17 |

Reanalysis of the rounded means: at alpha=0, effect training reduces E by 44.1% and 42.4% respectively. Both trunks reach E=.19, yet their mass sensitivity differs tenfold (.60 versus .06). Even providing true parameters does little to reduce E under the latent-target objective. This is evidence from a physical simulator, not an LSR result, replication, or proof about language models. Equal rounded errors are not statistical equivalence. The shared explicit state and action inputs make this a test of the head and its inputs together, not a demonstration that the latent trunk alone is sufficient. The raw-observation recovery reference is empirical, not an information-theoretic ceiling.

A second relevant boundary: [Nam et al., Latent Actions from Factorized Transition Effects under Agent Ambiguity, v2, 31 July 2026](https://arxiv.org/html/2606.30544v2), Appendix A, distinguish observational transition effects from their unobserved causes; many-to-one dynamics need not identify the actual action. Their proposed factorized effect vocabulary is a useful starting mechanism, but does not itself supply semantic role or source authority. In a corpus, a new payee and a contemporaneous change of notice address may co-occur without the same amendment causing both. Do not learn that correlation as an unconditional edit.

### Why the paired objective needs two separate tests

Let y0,y1 be independently witnessed consequences of no edit and a specified edit in the same source world. Let predictions have errors e0,e1. For real scalars, or Euclidean vectors with a fixed norm,

    ||e0||^2 + ||e1||^2
      = 2 ||(e0+e1)/2||^2 + (1/2)||e1-e0||^2.

Thus the ordinary squared endpoint objective already includes an effect component, but does not privilege it relative to the common error. Optimizing only the effect can ignore any common offset. Training and scoring both are essential; the relative weighting is a design choice, not a new identity or claim of automatic improvement. For categorical semantic outcomes, use separate independently checked endpoint and change/no-change labels or a suitable proper scoring rule rather than subtracting arbitrary class IDs.

Even an accurate effect predictor can be wrong about what determines the effect. Consider four receiver contexts with factor x=(-1,1,-1,1), true effect y=10+x, and independent nuisance pattern n=(-1,-1,1,1). Predictor A always returns 10. Predictor B returns y+n. Each has squared error 4, normalized error 4/404, but the regression slope of predictions on x is zero for A and one for B (true slope one). B is an oracle-constructed counterexample, not a trained model. Global accuracy cannot establish the use of an important distinction. A near-perfect pooled score can conceal complete failure to adapt to it. The converse also matters: correct sensitivity alone can conceal offset or nuisance errors.

Verification in V8: 14,641 exact integer endpoint quadruples satisfy the doubled squared-loss identity, and the constructed effect example has exactly equal errors and distinct slopes. Arithmetic checked against Table 14 above; rounded reported means are the only external numbers used in the derived reductions. Reproduction (JavaScript):

```js
for (const [l,e,expected] of [[34,19,44.1],[33,19,42.4]]) {
  if (Math.round(1000*(l-e)/l)/10!==expected) throw Error("table audit");
}
let count=0;
for(let a=-5;a<=5;a++)for(let b=-5;b<=5;b++)
for(let p=-5;p<=5;p++)for(let q=-5;q<=5;q++){
  const u=p-a,v=q-b;
  if(2*(u*u+v*v)!==(u+v)**2+(v-u)**2)throw Error("identity");
  count++;
}
if(count!==14641)throw Error("count");
const x=[-1,1,-1,1],n=[-1,-1,1,1],y=x.map(t=>10+t);
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const res=[x.map(()=>10),y.map((t,i)=>t+n[i])].map(p=>{
  const err=p.map((v,i)=>v-y[i]);
  return [dot(err,err),dot(x,p)/dot(x,y),dot(y,y)];
});
if(JSON.stringify(res)!=="[[4,0,404],[4,1,404]]")throw Error("witness");
console.log(count,res);
```

### Decision-changing design for the later semantic study (proposal only)

Do not select a new encoder merely because an edit fails. Use a crossed diagnostic in the existing repair-distillation and latent-library proposals:

1. **Independent source reference.** For each independently authored development family, establish which distinctions can actually be recovered from the permitted source evidence. Record source conflicts, insufficient evidence and authority scope rather than invent a target. Distinguish observed source revision, interpretation repair and hypothetical intervention. A competent text reader/semantic adjudicator is the recovery reference; a weak raw-text reader cannot establish absence. A privileged typed fact or verified binding is a labeled diagnostic ceiling, never ordinary deployment input.
2. **Freeze the representation and vary the learning objective.** On identical paired examples with matched capacity, training steps, source access and inputs, compare future-latent prediction, endpoint consequences, and endpoint-plus-effect supervision. Train a separate controlled probe of the material distinction; if a stronger head on exactly the same frozen input repairs the failure, do not pay to rebuild the whole substrate. If even a privileged fact/binding does not help, challenge the objective or capacity first. If it does help, investigate missing state, routing and accessibility separately; a failed probe alone does not prove information loss.
3. **Disentangle source causes from co-occurrence.** At a fixed source pin use independently checked single-role amendments, irrelevant contemporaneous changes, and both together. Cross donor and receiver as above, varying only material role/time/authority factors in the receiver and varying nuisances independently. Include three-source masked/unmasked effects motivated by the contextual composition diagnostic. The teacher may specify interventions in development; for the actual discovery test withhold edit location and role labels. Require the learner to identify reusable operations and distinguish them from source-specific patches. Never turn a hypothetical outcome into source evidence.
4. **Score applicability and factor response, not just pooled answers.** Independently grade absolute consequences, change/no-change, protected unrelated and historical facts, wrong-role/wrong-version interventions and conditional effect accuracy across each predeclared material factor. For continuous effects with a nonzero reference slope, report response slope and error; for discrete roles use stratified paired correctness and false-change rates. Include composition depth, unsupported conclusions, exact source provenance, and same-pin removal/restoration of the learned operation. No-memory and matched task-time-inventor controls are still mandatory.
5. **Decision and economics.** If matched effect training improves a frozen representation, prioritize local operation learning and avoid encoder churn. If raw evidence supports the distinction but the latent-only system persistently needs privileged information, treat the substrate as unqualified for that scope and test selective evidence recovery. If text-to-rule, warm exact or the same inventor on demand performs equally well at lower full cost, do not scale the learned line. Charge teacher and witness work, paired probe generation, latent backing, fallback and all maintenance.

This modifies the proposed *diagnostic* of learned semantic repairs, not the registered protocol or a production architecture. It adds a way to separate the failure modes instead of interpreting another high aggregate score as progress. The same source-only learner still has to invent the operation before later tasks and demonstrate causally useful reuse. Local host cgroup cap is 4 GiB; direct Git checkout failed DNS; no 12 GiB/backend qualification, input-only handoff or explicit launch authorization in this run. Frozen reader and held comparisons remain untouched.


## Follow-up: verify whether the public correction corpus can support repair transfer (29 November 2026)

Classification: component progress on the mission's semantic-repair evaluation, not a new receiver, learned result, or change to any gate. The previous relational-supervision notes identify an empirical bottleneck; another synthetic certificate does not resolve it. Before choosing a learning objective, determine whether the already proposed independently authored corpus contains enough observable repair effects.

### Executed public-resource audit

Read-only, in-memory schema and metadata audit of the authors' [GitHub release at `bac88aa1ca01c4b2fcf7ca05dad0a2c5623b2588`](https://github.com/dslab-uniud/Fixing-FOLIO-and-MALLS/tree/bac88aa1ca01c4b2fcf7ca05dad0a2c5623b2588/core/dataset/datasets/folio/). Three retrieved blobs were `dataset_rawpairs.jsonl` (e5428ca9a4efbe9460bc8a833d9e5f01ff3d92d9), `signature.jsonl` (994f63fc0e5f3cfdef3c408fc4dd8a7970453878), and `signature_old.jsonl` (f6c96f855fdb04b10eafc1f2297f24d9ba2f13f4). The [separate Hugging Face archive](https://huggingface.co/datasets/DSAVlab-UNIUD/FOLIO_validation-curated/tree/a0d4f5b3c5d0e5f8620d43037d6dd1db89ba3697) declares CC BY 4.0; its card describes different filenames and field types from the actual GitHub files. Do not assume archive equivalence or that a license for one release covers every file elsewhere. Before any training or redistribution, verify the chosen release's applicable terms and source provenance. No corpus records, model weights, or external implementation code were copied into LSR. No independent solver or semantic adjudication was run.

The pinned GitHub file has **275 records, but only 73 distinct story groups** (73 premise bundles plus 202 conclusions). Every conclusion joins exactly one premise bundle; the old and new ontology files both cover precisely the same 73 story IDs. The old ontology is a stream of pretty-printed JSON objects, not one object per line and not one JSON array. A naive JSONL or whole-file JSON parser fails; a bounded object-stream parser succeeds. The actual correction flag is a string, not a Boolean. Of the 275 records, 15 are flagged corrected despite being marked originally correct; 27 are flagged not corrected although their formula strings differ; three marked originally wrong have identical formula strings. These are possible ontology, notation, or annotation differences, not proven errors in the curation. Do not learn edit identity from that flag alone.

The following are counts of the authors' **reported** old/new solver status fields, not independently verified logical consequences. Require both statuses to be among True, False, Uncertain. Do not interpret an unparsable old formula as an unknown proposition. There are 39 such old-status conclusions; one conclusion lacks a valid original gold label. Six conclusions in five stories explicitly carry a background-assumption field.

| Cumulative filter | Conclusion rows | Distinct stories | Changed reported status | Stories with a change |
|---|---:|---:|---:|---:|
| Both reported solver statuses valid | 163 | 60 | 35 | 23 |
| Also identical old/new conclusion formula string | 107 | 50 | 14 | 13 |
| Also exclude any story with an explicit background-assumption field on a conclusion, flagged ambiguity on the selected conclusion or premise bundle, require originally wrong and textually changed premise formula | 35 | 16 | 4 | 4 |

The last filter retains 31 unchanged-status rows and only four changed-status rows. It is a conservative *candidate selection*, not a certified set of isolated premise-repair interventions: an unchanged query formula string may change meaning with its ontology, multiple premise edits can coexist, and unflagged assumptions or ambiguity may remain. The old/new labels themselves may be wrong. Conversely, unchanged status does not mean the premise repair is useless; it may change an unseen proposition. The four changed cases are suitable starting points for manual inspection only, not an upper bound on the number of meaningful latent repairs.

### Decision

Use the public curation for parser and semantic-repair development, not as the decisive transfer benchmark. A random split over 275 rows leaks shared premise worlds; even 35 apparent old/new effects include changes in the question formalization and possible assumption changes. Under the stricter screen there are four candidate positive families, far too few to substantiate cross-family transfer, and not independently hidden. The important next move is to create independent late probes on authorized development stories and find a larger independently authored source of versioned interpretation corrections (not simply query paraphrases). For each probe, bind old/new source pin, old/new interpretation and signature, an unchanged query meaning, and any extra assumptions separately; replay each old/new theory with an independent parser/solver and semantic checker. Cases that require a new background axiom belong in a separate evidence-acquisition condition. No story, signature, correction explanation, or generated sibling from the same revision lineage may cross the development split. The actual worker receives permitted source evidence, never the evaluator-only formalization or the later query during maintenance.

This directly informs the proposed crossed repair study and avoids investing in training on a deceptively large collection of correlated labels. The registered independent ordinary reader, planner, and held comparison remain untouched. The local host remains below the 12 GiB free-RAM floor (4 GiB cgroup cap, ~3.50 GiB headroom at check); direct Git DNS failed. Qualified backend, explicit authorization, and input-only handoff remain outstanding.

### Reproduction

The V8 audit ran twice with separate grouping/selection implementations and matched the counts above. The core check below accepts the exact text of the three pinned blobs; it uses no source content from the held evaluator, no model, and no third-party parser. Assert the expected output when reproducing. The parser validates object framing and story joins but does not validate first-order semantics.

```js
function audit(raw, newSig, oldSig) {
  const jsonl = s => s.trim().split("\n").map(JSON.parse);
  // The old signature is a stream of pretty-printed JSON objects.
  function objects(s) {
    let start=-1, depth=0, quoted=false, escaped=false, out=[];
    for(let i=0;i<s.length;i++){
      const ch=s[i];
      if(quoted){
        if(escaped) escaped=false;
        else if(ch==="\\") escaped=true;
        else if(ch==='"') quoted=false;
        continue;
      }
      if(ch==='"'){ if(!depth) throw Error("quote outside object"); quoted=true; }
      else if(ch==="{"){ if(depth++===0) start=i; }
      else if(ch==="}"){
        if(--depth<0) throw Error("unbalanced");
        if(!depth) out.push(JSON.parse(s.slice(start,i+1)));
      } else if(!depth&&!/\s/.test(ch)) throw Error("nonspace outside object");
    }
    if(depth||quoted) throw Error("unfinished");
    return out;
  }
  const rows=jsonl(raw);
  if(new Set(rows.map(x=>x.id)).size!==rows.length) throw Error("duplicate id");
  function id(x){
    const m=/^(story|concl)_(\d+)(?:_(\d+))?$/.exec(x.id);
    if(!m) throw Error("unknown id");
    return Number(m[2]);
  }
  const stories=rows.filter(x=>x.id.startsWith("story_"));
  const premise=new Map(stories.map(x=>[id(x),x]));
  const conclusions=rows.filter(x=>x.id.startsWith("concl_"));
  if(premise.size!==stories.length||conclusions.some(x=>!premise.has(id(x)))) throw Error("story join");
  const expected=[...premise.keys()].sort((a,b)=>a-b).join(",");
  for(const sig of [jsonl(newSig),objects(oldSig)]){
    if(sig.map(x=>x.story_id).sort((a,b)=>a-b).join(",")!==expected) throw Error("signature join");
  }
  const valid=new Set(["True","False","Uncertain"]);
  const usable=conclusions.filter(x=>valid.has(x.label_old_z3)&&valid.has(x.label_z3));
  const same=usable.filter(x=>x.FOL_sentence_old===x.FOL_sentence_new);
  const background=new Set(conclusions.filter(x=>x.NLI_requires_more_info).map(id));
  const strict=same.filter(x=>{
    const p=premise.get(id(x));
    return !background.has(id(x))&&x.ambiguity!==true&&p.ambiguity!==true
      &&p.is_original_correct==="no"&&p.FOL_sentence_old!==p.FOL_sentence_new;
  });
  const summary=xs=>{
    const changed=xs.filter(x=>x.label_old_z3!==x.label_z3);
    return [xs.length,new Set(xs.map(id)).size,changed.length,new Set(changed.map(id)).size];
  };
  const result={
    records:rows.length,stories:stories.length,conclusions:conclusions.length,
    oldUnparsable:conclusions.filter(x=>x.label_old_z3==="not_parsable").length,
    oldGoldMissing:conclusions.filter(x=>!valid.has(x.label_old)).length,
    backgroundRows:conclusions.filter(x=>x.NLI_requires_more_info).length,
    backgroundStories:background.size,
    usable:summary(usable),same:summary(same),strict:summary(strict),
    originalCorrectButCorrected:rows.filter(x=>x.corrected==="yes"&&x.is_original_correct==="yes").length,
    notCorrectedDifferent:rows.filter(x=>x.corrected==="no"&&x.FOL_sentence_old!==x.FOL_sentence_new).length,
    originalWrongSame:rows.filter(x=>x.is_original_correct==="no"&&x.FOL_sentence_old===x.FOL_sentence_new).length
  };
  return result;
}

// audit(rawpairsText, newSignatureText, oldSignatureText)
```

Expected result: `{"records":275,"stories":73,"conclusions":202,"oldUnparsable":39,"oldGoldMissing":1,"backgroundRows":6,"backgroundStories":5,"usable":[163,60,35,23],"same":[107,50,14,13],"strict":[35,16,4,4],"originalCorrectButCorrected":15,"notCorrectedDifferent":27,"originalWrongSame":3}`.
