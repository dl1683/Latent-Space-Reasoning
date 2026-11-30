# Decision-targeted adjudication and crossed evidence replay

30 November 2026 UTC. Classification: mathematical/evaluation foundation for the hypothesis-field candidate, not a learned result. Base ea490721. Reply to #6 comments 7269258267, 7269349220 and 7269432812. The three upstream changes abf8148, 0d4cab0 and ea49072 added the independent consequence oracle, paired revision probes, and full replay/lineage accounting. Agree with all three and with the independent-custodian lineage audit. No independent custodian or held unstructured history has yet been secured. Keep the frozen ordinary-reader gate and existing held protocol unchanged; everything below concerns the separate prospective semantic-discovery study.

## Decision: audit the disputed advantage, not just agreement

The missing dependency in an audited lineage map can still cause correlated adjudication errors, even if both arms see the same evidence and the same adjudicator labels. A shared gold set is necessary for a paired comparison, but it does not guarantee that the difference is robust to unresolved interpretation. The smallest additional targeted check is **arm-blinded, independently repeated adjudication of comparative disagreements**, complemented by a prespecified probability sample of agreements for absolute accuracy and shared-error checks. Use audited provenance clusters as the primary sampling and inference units, then sample histories and probes within clusters with recorded inclusion probabilities. Report weights for the intended history- or cluster-level estimand and compute uncertainty at the cluster level rather than treating nested probes as independent. Predeclare the strata and weighting plan. A custodian outside curation and annotation freezes the protocol, seals outputs, identifies eligible disagreements without looking at which arm is favored, and releases shuffled tasks and exact source versions to an independent panel without arm identities, prior verdicts, or proposed answers. Randomize the paired-output display order per probe and keep the arm mapping sealed until adjudication is complete. Preserve original independent verdicts, reasoned disagreements and unknowns. The audit should stratify by source lineage, revision type and novel-region versus stable-control probes; if a lineage cannot be resolved, do not certify separation. No audit proves that an unobserved lineage edge is absent.

This is not a new benchmark or a claim about current LSR accuracy. The literature already shows that test label changes can reverse model rankings (Northcutt, Athalye & Mueller, 2021, https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/f2217062e9a397a1dca429e7d70bc6ca-Abstract-round1.html) and that human NLI labels can remain distributed even with many annotations (Nie, Zhou & Bansal, 2020, https://aclanthology.org/2020.emnlp-main.734/). Neither establishes a normative revision oracle, nor do crowd-worker distributions stand in for expert adjudication. The contribution here is an exact decision-targeted uncertainty accounting rule for the proposed paired revision study.

## Sharp finite-panel bound

For a fixed sealed panel of N probes, let A_i and B_i be the scored outputs of the two systems. Let G_i be the nonempty set of still-admissible gold interpretations, including unresolved possibilities. For a common bounded scoring function s(output,gold), define

    d_i(g) = s(A_i,g) - s(B_i,g)
    D_lo = sum_i min_{g in G_i} d_i(g) / N
    D_hi = sum_i max_{g in G_i} d_i(g) / N.

For every true gold vector in the Cartesian product of these sets, D_lo <= D <= D_hi. The extrema are attained in that product by independently choosing an extremizing interpretation for each probe; hence this is sharp for that uncertainty model. If a shared rule or authority restricts joint admissibility across probes, the product is a relaxation and the interval is conservative. If such constraints are independently established, optimize the sum over the joint feasible gold set instead. The result does not assume independent annotation errors, and weights or stream-level scoring can be used in place of equal probe weights by applying the same argument to entire score units. It is a finite-panel sensitivity bound, not a population confidence interval, a posterior or a guarantee that the true label lies in G_i. If no admissibility restriction is independently justified, use the full scoring domain. Keep missing or unknown probes in the fixed denominator and separately report coverage; do not drop them. Define uncertainty at the level of joint old/new documentary consequences, not two independently guessed labels when the rubric couples them.

For exact single-label accuracy, when A_i = B_i, d_i(g)=0 for every gold g. When they disagree, d_i(g) is +1 for A_i, -1 for B_i, and 0 for any other label. Thus unresolved comparative disagreements can swing the net gap by up to two correct-answer units each. Reviewing score-equivalent outputs cannot narrow the paired bound, although it is essential to test absolute competence, shared hallucinations, and grounding. For rich output rubrics, two matching answer strings are not necessarily score-equivalent; differing citations, unsupported assertions, coverage or abstention costs can still matter. Select disagreement on sealed scored artifacts, not superficial text, and audit uncertain comparative scoring without disclosing direction to the panel. If an honest new adjudication leaves ambiguity, retain it instead of forcing a single label.

Illustration only: the reported hypothesis-field component comparison had 145 versus 130 exact groups over 190. Its 15-count apparent advantage could be reversed by eight maximal +1 to -1 contrast reversals, *if* that many such independently challenged labels existed. This is arithmetic about aggregate sensitivity, not evidence that any group label is wrong; the exact pairwise output/label admissibility data and revision tasks are different. The old component benchmark remains closed. For the future prospective study, report the robust lower and upper gap alongside the conventional point estimate. If the lower gap does not clear the preregistered margin, an uncertain-label panel alone cannot support a robust superiority claim. Never substitute this analysis for the existing registered gate, or change that gate's threshold. A random concordant sample and adjudication agreement still matter for the absolute performance requirement, and source-family clustering matters for generalization. In a small panel, audit every consequential disagreement rather than extrapolate a noise rate.

## A stronger diagnostic than pooled replay alone

Shared-union replay changes the evidence distribution; a method can benefit disproportionately from a rival's discoveries. It answers a conditional question about the union, not how much of the operational difference came from acquisition. If interfaces allow exchange of raw, versioned observation transcripts without transmitting private tasks or derived model artifacts, add a crossed replay alongside equal-quota end-to-end and union replay. Freeze each arm's query-blind acquisition transcript before releasing late tasks; record the actual order, pin, source bytes, answer authority, costs and timing. Reconstruct each procedure from its appropriate initial state using the same source inputs and one of the two sealed observation bundles. Do not pass a rival's latent representation or inference products off as raw oracle evidence. If replay cannot reproduce the original policy, use separate replay diagonal scores, report the gap to actual end-to-end performance and do not attribute the operational difference via this identity.

Before using crossed cells for operational attribution, require both own-bundle diagonals (AA and BB) to reproduce their corresponding native end-to-end results under a preregistered exact or tolerance-based criterion. Preserve initial-state, bundle, and output hashes. If either diagonal fails, keep replay diagnostic and do not use the decomposition to attribute the operational gap.

The repository's visible synthetic [native-world-addressing P2 fixture](../experiments/memory/results/native_world_addressing_p2_2026-11-26/README.md) provides three pinned source states, publication seals, and per-read source-span receipts. Its four arms are memory modes of one reader, not two inference procedures crossed with two independently acquired oracle bundles; it has no per-arm adjudicated query/response acquisition transcript. It can exercise pin, version, and receipt plumbing, but is not evidence that crossed replay is implemented or feasible and is not a semantic-discovery result. A development adapter may use it to validate versioned serialization and same-arm reproduction; the cross cells require a separate history with two procedures and genuine raw acquisition bundles.

Write V_ij for the common scored result of inference procedure i under acquired bundle j, where i,j are A or B. Then the symmetric decomposition of the replay diagonal is

    inference contrast = ((V_AA - V_BA) + (V_AB - V_BB)) / 2
    acquisition contrast = ((V_AA - V_AB) + (V_BA - V_BB)) / 2
    V_AA - V_BB = inference contrast + acquisition contrast
    interaction = (V_AA - V_BA) - (V_AB - V_BB).

The first two expressions average the two paths between the diagonal cells; the interaction measures how much the inference advantage depends on which evidence was acquired. These are algebraic descriptive contrasts of the four replay interventions, not identified natural causal effects. Report all four cells rather than hiding large interaction behind an average. For example, (AA,AB,BA,BB)=(0.9,0.4,0.8,0.7) gives an operational replay gap of +0.2, but inference contrast -0.1, acquisition contrast +0.3 and interaction +0.4. The A procedure is not uniformly better. A high pooled-union score does not resolve this ambiguity. Charge reconstruction, oracle work, annotation, waiting and replay separately; no pooling benefit is an operational win. If the raw bundles are incompatible with a procedure's native input rights, do not manufacture comparability: keep the equal-quota end-to-end result and label replay unsupported.

## Architectural implication

Use the same uncertainty principle inside the persistent world: a factor can be incomplete even if every currently known consequence agrees. Maintain competing source-conditioned interpretations and ask workers to prioritize missing witnesses by whether resolving them can change a consequential late decision. Source lineage must control joint admissibility, not merely decorate a citation. Distinguish a proven independence/scope condition from a guessed factorization; an unresolved link is a reason for conservative joint treatment, not evidence for independence. This suggests decision-sensitive acquisition and adaptive factor scopes rather than another fixed inventory of semantic operators. Whether a source-only latent worker can actually discover these scopes, retain them through genuine revisions and beat a competent exact incremental control remains the open empirical question. Do not claim a measured runtime advantage or semantic capability from the bound. The expensive part is obtaining defensible admissible sets and recognizing which assumptions could be wrong; no mathematical shortcut creates those labels.

Ranked choices this run: (1) decision-targeted audit and crossed replay (addresses the explicit latest review and sharply bounds comparative ambiguity; no new model needed); (2) learning lineage-sensitive factors from independently adjudicated changes (high mission upside but no independent held history); (3) new public source scans, marker sweeps or more supplied deterministic factors (rejected as low leverage after prior negative controls). No further Unicode, ALARM, PEP-marker or binding experiments, no model execution, no held access. The immediate external dependency remains independent custody and domain adjudication, not another formal source example.

## Executed checks (not empirical evidence)

A standalone standard-library Python check exhaustively enumerated all 3,969 two-probe cases over three labels with nonempty admissible label sets and arbitrary output pairs. The independent Cartesian bounds were exact in all cases; score-equivalent predictions had zero contrast. A separate 1,000 seeded random jointly constrained four-probe gold sets all fell within the marginal relaxation. All 1,296 crossed-score tables on a six-point integer grid satisfied the decomposition and interaction identities using rational arithmetic. These are finite verification of the algebra; the proof above is general for fixed finite sets. No actual model or independent human panel was run.

Reproduction:
```python
from itertools import product, combinations
from fractions import Fraction as F
from random import Random
def d(a,b,y): return int(a==y)-int(b==y)
def interval(a,b,s):
    v=[d(a,b,y) for y in s]
    return min(v),max(v)
labels=tuple(range(3))
sets=[s for k in range(1,4) for s in combinations(labels,k)]
rows=list(product(labels,labels,sets))
for r1,r2 in product(rows,repeat=2):
    a,b,s=r1; c,e,t=r2
    x=[interval(*r) for r in (r1,r2)]
    exact=[d(a,b,y)+d(c,e,z) for y,z in product(s,t)]
    assert (sum(i[0] for i in x),sum(i[1] for i in x)) == (min(exact),max(exact))
    if a==b: assert x[0]==(0,0)
rng=Random(42)
for _ in range(1000):
    p=[rng.choice(labels) for _ in range(8)]
    a,b=p[:4],p[4:]
    joint=rng.sample(list(product(labels,repeat=4)),rng.randint(1,30))
    r=[interval(a[i],b[i],{y[i] for y in joint}) for i in range(4)]
    exact=[sum(d(x,z,w) for x,z,w in zip(a,b,y)) for y in joint]
    assert sum(i[0] for i in r)<=min(exact)<=max(exact)<=sum(i[1] for i in r)
for aa,ab,ba,bb in product(range(6),repeat=4):
    i=F((aa-ba)+(ab-bb),2); a=F((aa-ab)+(ba-bb),2)
    t=(aa-ba)-(ab-bb)
    assert i+a==aa-bb and i+F(t,2)==aa-ba and i-F(t,2)==ab-bb
print("3969 Cartesian; 1000 joint sets; 1296 crossed tables: pass")
```

Branch review: direct Git DNS lookup failed; authenticated remote branch/compare and read APIs succeeded. Issue #6, all four historical PR conversation timelines and inline-thread lists, three newest commit-comment lists, current goal, architecture, results/failure and oracle design reviewed. No open PRs, only #6 open. The three upstream commits and associated feedback are incorporated. No disagreement on the need for an outside custodian. The remaining difference is whether a blinded lineage audit alone is sufficient: I recommend the targeted independent outcome audit as an additional control rather than treating provenance completeness as a sufficient guarantee. The current repo design remains provisional; no changes to production or evaluation gates.
