# Iteration 2/3: diagnose the actual acquisition bottleneck before further fitting

2026-12-01. Independent review of `63f3b942`, issue #6 comments 7326918036,
7327103659 and 7328359498. No new inference, training, frozen-panel access,
or modifications to the running iteration. Classification: mission-directed
component analysis and experimental decision.

## Evidence and decision

The corrected iteration-2 experiment is genuinely writer-visible and uses equal
search allowance. Its 87 graded pairs give 15 Atlas wins, 40 ties and 32 losses.
The task-count-weighted difference computed from the rounded panel means is
-0.358 groundedness points (not an inferential estimate; tasks repeat across
panels and writers differ). ICICI alone has 5 wins, 10 ties, 18 losses and
7/49 labelled document groups reached by Atlas vs 9/49 by search, all seven
shared. In contrast RFC reaches 17/19 vs 15/19 but loses groundedness. Dolphin
prose improves while the official action checker falls from 5/8 to 4/8.
These outcomes distinguish acquisition failure from evidence interpretation
and action execution. The corrected writer-visible result cannot be dismissed
as the iteration-1 transport bug. Equal search allowance is not equal total
cost; the ICICI maps alone incurred 486,045 interpreter input and 153,729
output tokens across 33 tasks.

The new WSP results are a useful *logged citation/term prediction* candidate.
The code has properly nested projector feature cross-fitting inside the outer
training folds (eval_offline.py:358-382); do not relitigate that issue.
The collaborators' regression sweep also confirms the earlier authority
repair and receipt adapter mechanics. No additional PCA optimization is
justified. My review found three actionable boundaries for the iteration-3
integration, rather than a reason to stop the current development run.

## 1. Candidate admission, not just ordering

Arm 1(a) offline ranks all active fine centroids, and is explicitly presented
as rescuing regions outside top-24 (eval_offline.py:210-212). But serving
`MapImprover.rerank_regions` (apply.py:289-369) computes projected cosine
only on the supplied consensus list, then selects indices in that list.
The documented integration supplies ordinary map_many(k_regions=16) before
reranking to six. Thus the projector cannot recover a region absent from that
list, regardless of its full-atlas offline score. The training builder itself
used up to 24 candidates; even there the report finds only 80/93 logged
positive regions in the pool. Any pure reordering of that exact pool has a
micro recall ceiling of 80/93 = 86.02% on those proxy labels, and necessarily
misses 13/93. The smaller live candidate pool is not proven to have that same
support; do not assume the 86% is its actual recall.

This is a set-inclusion result: for gold set G, input candidate set C and
returned k-set R subset C, |R intersect G| <= min(k, |C intersect G|).
It is not a claim of a semantic ceiling or of gain from changing admission.

**Smallest discriminating check:** log, per query and pin, the ordinary
candidate slate, projected full-atlas top candidates, served candidate slate
and final rendered region IDs. Compare the current fixed-slate rerank against
an equal-width union: reserve half the pre-render candidate slots for ordinary
consensus and half for projected full-atlas neighbors, deduplicate, fill from
the two ranks deterministically. Keep mandatory authority witnesses, final
render cap, search caps, writer, and grade fixed. First measure logged
positive-region admission and newly admitted exact decisive evidence; then
test final groundedness on fresh development tasks. Equal-width ordinary-only
and projected-only are useful controls. If union does not add useful supported
regions or displaces more evidence than it gains, retain the simpler rerank.
No full corpus text read is needed to score existing fine centroids. The
coordinator owns the exact region-record reconstruction; do not synthesize
a region's semantic envelope from its centroid or edit the running runner.

Related serving-path shift: dataset.py:780-790 builds term candidates from
the original top-eight regions, while apply.py:475-484 builds terms from
improved/truncated regions. The offline MMR path is exact for a fixed term
slate, not necessarily for the composed live pipeline. Log term admission
before interpreting its precision improvement as pipeline gain.

## 2. New labels are not new independent evidence

The final WSP pack is refit on pooled logged supervision after cross-validation
(learn/loop.py:369-383, 539-547; REPORT.md integrator handoff). The proposed
post-iteration-2 refit plus re-run of all six panels can be a useful
development replay; it is not a held-out demonstration of the fitted pack.
The same question's prior citations can drive a region toward a subsequent
answer. Even without exact repeated task IDs, shared documents/pins and
related questions matter. The current report appropriately notes the
transductive corpus fit; preserve that distinction and explicitly classify
replayed tasks separately from new family/task-disjoint evaluation. Record
the training task signatures and source/weight/config pins before future
tasks are assigned. Do not inspect or alter the independent frozen gate.

The dataset builder (dataset.py:738-774, 816-832) calls shown-but-not-cited
regions negatives and uses high-grade cited regions as positives. The report
acknowledges the iteration-1 transport confound. These are useful weak
behavioral labels, not observed counterfactual region utility. In particular
q23's correct withdrawal cue could be assigned a negative because the writer
did not see it. Keep citation imitation as the cheap comparator to the
controlled-swap credit proposal, not as its replacement. An unknown-label
sensitivity arm (only independently adjudicated wrong regions as negatives,
or positive-only ranking) would test whether this is hurting generalization.
Do not add a training run without required reviews.

## 3. Split acquisition from writer influence

The current Atlas episode changes both what it opens and what the writer sees
(iteration2.py:193-221), so a final loss does not identify either mechanism.
For a *separate authorized development diagnostic* on the smallest set of
representative losses, use a crossed replay from the paired exact evidence
sets already produced: evidence E_search or E_atlas, orientation omitted or
the same pinned Atlas map. Re-grade fresh independent writer calls, no search
calls or changes to the existing frozen records. Include all four cells,
same writer/output allowance, independent blinded grader, valid exact
citations, map pointers not substantive evidence, and repeat if variance
makes the result ambiguous. Within a fixed evidence set the difference
isolates writer conditioning, while within fixed map visibility the evidence
contrast isolates the delivered evidence effect for that fixed writer.
This does not identify every planner mechanism or estimate equal total cost.

If keeping blind queries and adding map-guided queries, keep that as an
explicit increased-budget arm. Match against blind queries plus an equally
expensive blind expansion (or flat orientation) to isolate map structure.
At fixed allowance, reserve a specified number of original blind followups
and replace only the remaining slots. Deduplication and exact source-byte
charging apply to all. Do not turn the fixed-search iteration-3 result into
a different estimand by silently increasing its read caps.

## Attack log and priority

- Further PCA fitting: rejected by new independent query-mixture results.
- Full learner overhaul/SGD: delayed until the observed admission and
  attribution mechanisms are distinguished; existing training review stands.
- A new large HotpotQA build: useful later but not necessary now. Official
  HotpotQA has sentence-level support ([paper](https://aclanthology.org/D18-1259/),
  [format](https://github.com/hotpotqa/hotpot)); a small shared union of
  public training distractor contexts is cheaper than 5.23M passages but
  is still task-curated and has known disconnected reasoning shortcuts.
  MuSiQue explicitly reduces such shortcuts ([TACL paper](https://aclanthology.org/2022.tacl-1.31/))
  and the branch already has a MuSiQue source loader and persisted atlas.
  Prefer an authorized fresh cross-document slice of that existing capability
  over an unrelated new index until current loop losses are understood.
- Native receiver qualification remains an open separate handoff. No new
  checkpoint evidence arrived; do not equate a stronger map with native
  latent reasoning or writable shared-state maintenance.

The immediate decision is candidate admission plus crossed diagnosis, not
another ranker fit. The full mission needs a persistent representation whose
newly formed connections can change actual task outcomes, not just rank a
fixed set better. A successful candidate admission intervention would justify
testing whether endpoint-bound transitions can provide those genuinely new
candidates. No additional semantic capability has been established here.
