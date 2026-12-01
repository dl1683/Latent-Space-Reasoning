# Atlas latent transport — resident evidence-discovery component

The atlas lane can fit one small transition operator to any jointly encoded corpus and use it to expand a task's evidence needs without reopening documents during computation. This component is independent of the encoder and is intended to complement the GPU-backed atlas lane in `../atlas_lane/PLAN.md`, not replace its semantic encoder, full agent loop, or benchmark program.

## Use

Python 3.11+ and NumPy. The host supplies one encoded matrix in a common coordinate system, unique source IDs, and the exact world pin. The host must guarantee that task vectors come from the same encoder/projection generation. The pin is caller-provided identity, not a qualified lineage or security mechanism.

```python
from latent_operator import AtlasTransport
world = AtlasTransport.fit(source_ids, corpus_codes, pin, neighbors=12)
world.save('atlas_transport.npz')
world = AtlasTransport.load('atlas_transport.npz')
result = world.query(need_codes, budget=20, pin=pin,
                     seen=already_read_ids, next_need=0)
# result['reads'] are candidate source IDs, not verified evidence.
# Reopen those sources with the host's exact-source store.
# Pass the same need list, updated seen IDs and result['next_need'] next round.
```

`need_codes` is an m-by-d matrix, with one vector per evidence need (not one average of the entire task). The caller supplies needs; no learned need selection is claimed. An empty/zero need refuses; the host should explicitly rephrase it or mark it unresolved. `propagate=False` selects the same resident codes, scheduler and budget with the learned transition removed. `save` is write-once. Refit on a new corpus/encoder pin; a selective revision algorithm is not implemented. A changed need list requires a fresh cursor. The exact source store is separate scaffolding; only the host opens and verifies candidate documents.

## Mechanism

For normalized corpus codes Z, construct positive cosine-weighted neighbor barycenters Y in blocks, excluding the source itself. Fit K by ridge regression, minimizing ||ZK-Y||_F^2/n + lambda||K||_F^2. The world retains the document codes and K, not neighbor lists, source text, or labels. This is ordinary corpus-conditioned linear operator fitting, not a novelty claim. The neighbor graph is a build-time teacher, not a query-time traversal mechanism.

For each normalized need q, compute a=normalize(qK) and b=normalize(aK) (fall back to the preceding direction if a step is numerically zero). Read out scores from (0.6q+0.3a+0.1b)Z^T. Both transitions occur in latent coordinates before a final document readout. Deduplicated round-robin need scheduling spends the exact candidate budget and carries a cursor over calls. Every proposal still requires exact source verification. Neither high score nor exhausted budget proves completeness. The anchored mixture limits but does not eliminate drift; retain the direct operator-off arm.

Fit is quadratic in the number of documents and uses blockwise exact neighbors: O(n^2 d) work (plus sorting and d-dimensional solve), O(block*n+block*neighbors*d+n*d+d^2) working storage. The resident world is O(nd+d^2). Query scoring is O(md^2+ mnd), plus ranking. At atlas-scale, the GPU lane should replace exact fit neighbors with a measured approximate neighbor construction and keep the learned latent transition. No efficiency or full-corpus scale advantage is claimed.

## Reproduction and component diagnostic

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python test_operator.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python evaluate.py
```

The recorded environment: Python 3.13.5, NumPy 2.3.5, scikit-learn 1.8.0, NetworkX 3.6.1, SciPy 1.17.0, pandas 2.2.3, Matplotlib 3.10.8. `scan.py` captures public top-level function/class docstrings from the installed package source (excluding private names, test directories, and docstrings under 20 words). It removes parsed NumPy-style See Also sections from input, resolves short reference names only when unique within the captured package, and uses the author's references as incomplete related-document labels. The world comprises all captured texts for each package separately, not the entire installed source tree. Other source mentions may still disclose a relationship, and short-name resolution may be imperfect. This is a source-authored link-recovery diagnostic, not an independent semantic-need adjudication or comprehensive evidence label. The query is the first paragraph, at most 600 characters, of the referring document; the source itself is excluded from the output. Zero-vector queries count as failures. No author-link labels enter the operator fit. The CPU lexical TF-IDF/SVD encoder is a stand-in for the atlas lane's pretrained contextual encoder, not a new semantic model. Exact corpus digests and counts are in `results.json`; source files are not redistributed. The anchored mixture was selected on NetworkX; SciPy and scikit-learn were inspected in the follow-up, and the final diagnostic additionally includes pandas and Matplotlib. These are development results, not a preregistered held benchmark or independent adjudication.

| Package | Docs | Query/link labels | Direct @20 | Transport @20 | Gains/losses at @20 |
|---|---:|---:|---:|---:|---:|
| NetworkX | 998 | 710 | 602 | 617 | 20/5 |
| SciPy | 1645 | 1445 | 1147 | 1158 | 24/13 |
| scikit-learn | 798 | 979 | 739 | 757 | 23/5 |
| pandas | 657 | 92 | 60 | 65 | 5/0 |
| Matplotlib | 475 | 48 | 38 | 38 | 0/0 |
| Total | 4573 | 3274 | 2586 | 2635 | 72/23 |

At the 5-read budget, SciPy loses 7 net labels (651→644). At 10 reads, SciPy has unchanged aggregate recall but fewer completely covered query sets. Do not enable transport unconditionally based only on the aggregate gain. A separate compound diagnostic deterministically pairs referring documents within each package before scoring, excludes the two source IDs, and seeks the union of the author labels. With exactly ten candidate reads across both needs, 637 compound tasks have 3,229 labels. Pooling need vectors recovers 1,590, separate direct states recover 1,636, and separate propagated states recover 1,667. Fully covered compound tasks: 95, 103 and 109 respectively. The need-wise direct baseline is essential: the scheduling benefit alone is not a latent-transition benefit. The compound panel is constructed from real source-authored links; it does not demonstrate planning from natural-language complex tasks.

Executed model-free checks: 64 split-budget/reload parity cases, two exhaustive reload comparisons, five malformed-input refusals, block-fit numerical equivalence, and orthogonal latent-coordinate equivariance. A loaded world remains queryable after deleting its state file. No private or frozen evaluation accessed; the registered reader gate is unchanged.

## Integration decision

Keep this as an optional resident latent operator/ablation in the atlas lane. Give the GPU encoder identical document/task vectors and compare direct, anchored transport, and need-wise scheduling on its existing labelled corpora, with fixed read budgets, distinct gained/lost evidence, per-task full evidence coverage, and actual answer quality. The most important measure is whether *all* critical evidence is found, not merely aggregate recall. If the transition harms any task family, diagnose it before defaulting it on. Use genuine task-derived needs from the full agent loop and exact source reopening. This component does not require a second storage framework or changes to the frozen reader protocol.

## Adversarial check of the proposed residual-coverage stopping rule

The Atlas coordinator's seed derivation proposes stopping when `||q - P_span(Z_read) q||` falls below a threshold. This measures geometric approximation, not evidence completeness. Even an exactly zero residual is insufficient: take two independent source observations with identical latent codes aligned with q, both bearing on the task (e.g. two independent witnesses with opposite outcomes lost by the encoder). Reading the first puts q in the read span and makes the residual zero while the second source remains unread. A region bound that is sound relative to a latent score likewise does not certify task relevance unless the relevance-to-score assumption has been independently established. An exhaustive sparse key inventory can justify absence only for the declared key language and extraction/alias scope.

`coverage_probe.py` checks this failure on the same five public documentation sets using the fixed anchored-transport ranking, up to 40 distinct candidate reads, and incremental orthogonal projection of the original normalized query onto the span of the read codes. The 2 zero-vector queries are explicitly unresolved, leaving 1,275 queries. Thresholds were not selected for good results. These are incomplete author-link labels: a missed labelled link refutes full label coverage, but no missed labels do not establish complete semantic evidence. This probe tests the stopping signal on a fixed acquisition path, not a full dynamic residual-reranking agent.

| Residual threshold | Stopped within 40 reads | Stops missing at least one author link | Missing labels at stop |
|---|---:|---:|---:|
| 0.10 | 18 | 0 | 0 |
| 0.25 | 426 | 126 | 194 |
| 0.50 | 1236 | 681 | 1480 |

The 0.10 threshold scarcely stops at all; the other two produce substantial false closure on this diagnostic. Keep residual directions as **exploration priorities**, not completeness certificates. Use independently tracked evidence obligations, unresolved source families, and explicit coverage/uncertainty in the planner, preserving multiple active need directions. Test an actual residual policy on the GPU lane's labelled evidence sets; never interpret residual-norm exhaustion as semantic absence. The full system remains design-gated; this is a standalone CPU D2 instrument and not a merge into the atlas production path.

Reproduce: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python coverage_probe.py`; exact counts in `coverage_results.json`.
