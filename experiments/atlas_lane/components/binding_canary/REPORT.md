# Binding canary: bound two-hop latent composition vs flat, key-graph and unbound-walk controls (2026-12-01)

Classification: a self-contained component and canary, distance 1 from the artifact (it is a relation/readout part E2E-0 can import). CPU only, **0 GPU-h, no SGD training**. Every fitted map is closed form, on a disjoint FIT split. DEV was scored once, after the freeze `FREEZE.json` sha256 `6d1b35d590cf…e60e`.

## Result first

On a source-sealed synthetic corpus of 72 DEV needs (1,584 sentences, 1,320 admitted relation rows), **binding matters, and the bound latent arm removes the same-unit collision that the unbound walk cannot.** Pre-open, on the trap variant, bound gets 14/24 correct and unbound 0/24. Exact McNemar on trap+empty gives p = 3.7e-9. The unbound walk emits a same-unit false answer on 30/72 needs and a near-alias false answer on 44/72. The bound arm emits **no** same-unit, direction, edition or near-alias false positives. It has 3 modality ("may") false positives in 72 needs.

**Against the exact typed key-graph on the same admitted rows,** the result splits by alias type:
- **Normalization-resolvable aliases:** bound loses (32/36 vs 36/36 pre-open).
- **Spelling aliases:** bound wins (13/24 vs 0/24 non-empty answers after opening).

**In the harness loop,** at an opened budget of 4 sentences, bound gets 37/48 non-empty answers verified against source, versus 10/48 for iterative dense. The matched unbound unit-walk gets 35/48 at B=4 (reported bound-vs-unbound p = 0.50), and both get 37/48 at B=8. Thus this synthetic result shows a bound-loop gain over iterative dense, but does not establish that binding caused the gain. The separate pre-open trap result remains 14/24 bound versus 0/24 unbound on synthetic rows; neither result establishes real-prose or joint-corpus efficacy. Bound opens 1.8 sentences on average.

**Frozen verdict:** 2 of 4 criteria pass.

| Criterion (frozen before DEV) | Measured | Verdict |
|---|---|---|
| P1 binding: bound − unbound pre-open on trap ≥ 0.25 and p < .05 | +0.583; p = 3.7e-9 | **PASS** |
| P2 causal R: R-off pre = 0; R-on − sham_endpoint ≥ 0.50; restore identical | R-off 24/72; gap 0.389; restore byte-identical | **FAIL as frozen** (see below) |
| P3 exact parity: bound ≥ exact_key − 0.05 on norm-alias needs | 32/36 vs 36/36 (−0.111) | **FAIL** |
| P4 loop value: bound post-open@4 ≥ best iterative flat@4 − 0.05 | 37/48 vs 10/48 (dense_iter); p = 4.6e-7 | **PASS** |
| Per-factor false positive rate > 0.25 | none (max 2/72) | no failed factor |

**P2 failed as frozen, and the cause is a criterion I mis-specified.** It was written as "R-off pre-open = 0", but the 24 empty-answer needs count as correct whenever a system abstains, and R-off always abstains. So R-off scores 24/72 by construction, and the same 24 cap the sham gap. Post-hoc, and labelled as such, the non-empty needs show it:
- bound gets 28/48 pre-open;
- R-off and sham_endpoint both get 0/48;
- sham_relation gets 0/48 pre-open and 1/48 post-open;
- restore after reload under the same pin reproduces R-on paths byte for byte.

R causally carries the answer, but the frozen P2 stays a FAIL, and the criterion should be rewritten on non-empty needs before reuse.

**P3 is a real loss.** The fault is in the identity kernel, not in binding. The cascaded head-word channel cuts true aliases, as the next section shows.

## Arms (all at fixed pins, the same admitted rows and the same decomposed harness call)

Pre-open counts are out of 72 (24 trap, 24 twin, 24 empty). Post-open counts are out of 48 non-empty needs, using a perfect exact source reader over the opened sentences only.

| Arm | Pre-open all | Trap | Twin | Empty | Post@4 (opened) | Post@8 (opened) | Main pre-open false positives |
|---|---:|---:|---:|---:|---:|---:|---|
| **bound** (name ∧ head identity, LDA relation) | **52** | 14 | 14 | 24 | **37** (1.8) | 37 (2.0) | modality-may 3 |
| bound_meanid (name identity only) | 0 | 0 | 0 | 0 | 43 (3.1) | 44 (3.7) | near-alias 71 |
| bound_raw (raw relation-span cosine) | 39 | 10 | 8 | 21 | 31 (2.0) | 32 (2.2) | hop-1 modality-may 13 |
| unbound (unit walk, PᵀW·PPᵀ·WP) | 9 | 0 | 0 | 9 | 35 (3.6) | 37 (5.2) | near-alias 44, back-to-bridge 43, same-unit 30, other 27 |
| exact_key (typed labels, normalized keys) | 48 | 12 | 12 | 24 | 24 (0.7) | 24 (0.7) | none; misses all 24 spelling aliases |
| R_off | 24 | 0 | 0 | 24 | 0 | 0 | — |
| sham_endpoint (tails permuted) | 24 | 0 | 0 | 24 | 0 | 0 | — |
| sham_relation (relation payload permuted) | 22 | 0 | 0 | 22 | 1 | 1 | scattered |
| dense_iter / bm25_iter / union_iter / rrf_iter | n/a | | | | 10 / 4 / 6 / 7 | 37 / 23 / 28 / 32 | n/a |
| dense / bm25 / union / rrf one-shot | n/a | | | | 0 / 0 / 0 / 0 | 4 / 7 / 7 / 9 | n/a |

By alias type, on non-empty needs after opening at B=4:
- **bound:** 24/24 on norm and 13/24 on spelling;
- **exact_key:** 24/24 on norm and 0/24 on spelling.

"bound OR exact" equals bound alone (37/48), so the exact join adds nothing after opening.

## Why bound misses (post-mortem on the 20 missed bound needs, DEV gold paths)

- **18 of 20 misses are the cascaded head-word identity channel (`ident_head`).** Its FIT threshold is lo 0.955 and hi 0.975. It was fitted on only the 194 negatives that survive the name channel, nearly all "Y housing" near-aliases (median 0.90). True aliases have head-state cosines of 0.94–0.963, so they land just under the threshold.
  - Example: `Damevu beacon → DAMEVU-beacon` has name cosine 0.973 (compatibility 1.0) but head cosine 0.961 (compatibility 0.29).
- **7 misses also involve the name channel** (spelling variants with cosines of 0.84–0.87, below 0.854), and **5 involve the scope channel.**
- **2 trap-norm misses are extra false positives:** the gold path is found, but a "may" modality target also clears θ.
- **The design tension is measured, not hypothesized.** A mean-pooled name vector places the near-alias "Sobolo damper housing" closer to "Sobolo damper" (0.92) than the true spelling alias "Tubuske capacitor" is to "Tabuske capacitor" (0.80).
  - With the name channel alone (bound_meanid), the near-alias passes on 71/72 needs, and pre-open accuracy falls to 0.
  - The head cascade fixes that, but costs recall.
  - No single cosine threshold on these span vectors separates the alias from the extension. Identity needs its own qualified compatibility K, as RELATION_BINDING_BEFORE_PROPAGATION.md predicted, and not a bare cosine.

**Loop observation (owner principle).** bound_meanid is useless alone (0/72 pre-open), yet it is the best arm inside the loop: 43/48 after opening at B=4, with 3.1 sentences opened. Its spurious near-alias path costs one extra open, and exact source verification rejects it. So a high-recall but imprecise bound kernel plus authoritative opening beats a precise one at this budget. This supports letting the harness call a permissive bound readout and verify, rather than demanding pre-open precision.

## What was built

**The corpus** (`canary.py: build_corpus`) is source-sealed and synthetic: invented entity and code names, with no pretrained knowledge possible.
- **Structure:** each family has 7 units, where a unit is a document headed by a code edition.
- **Gold chain:** X →p1→ Y in edition 2, and Y′ →p2→ Z in edition 2, where Y′ is an alias of Y.
- **Witness-conditioned distractors,** each varying one factor:
  - predicate (hop 1 and hop 2);
  - modality "may" and "must not" (both hops);
  - role direction (hop 1 and hop 2);
  - edition 1 versus 2 (both hops);
  - the near-alias "Y housing";
  - the **same-unit counterexample** of the derivation: the unit containing a Y mention holds Q →p2→ Z_su.
- **Three variants:** trap (Y →p2→ Z is in another unit), twin (Y →p2→ Z is in the trap's unit, so the two unit graphs are identical while the answers differ) and empty (no valid chain; the correct output is abstention).
- **Two alias types:** norm (`KORVANE-valve`, resolvable by case and hyphen normalization) and spelling (`Korvene valve`).
- **Splits:** FIT is seed 101, 24 needs, used for calibration and design iteration. DEV is seed 202, 72 needs, scored once, with an assertion that FIT and DEV share no name words.

**The latent publication** (`publish`, pins: corpus seal, encoder pin, npz sha256).
- **What is stored:** for each occurrence, a context-free name-span vector, a head-word state, a contextual span vector and its unit. For each R row, the ordered head and tail occurrence addresses, a relation-span vector ("must not supply" in context), a scope vector (the document header embedding) and the witness sentence id. Also a flat sentence index.
- **Teacher labels stay out of R.** They live only in the corpus object, which only the exact_key control and the scorer read.
- **Encoder:** bge-small-en-v1.5, 4 CPU threads.

**Composition** (`two_hop`) reuses the peer helper `e2e_helpers/bound_readout.py` (5c4c7f5) for both hops. Witness row addresses stay distinct until delivery.
- **Path score:** seed(X, h₁) · rel(q₁, r₁) · scope · K(t₁, h₂) · rel(q₂, r₂) · scope.
- **Bound arm:** K is evaluated on this tail occurrence.
- **Unbound arm:** K is replaced by "any head in a unit that holds a K-matched mention", which is exactly Pᵀ W (PPᵀ) W P. That isolates binding from every other channel.

**Calibration** (`Calibration.fit`, FIT only, closed form). Each channel maps cosine to compatibility, clip((cos − lo)/(hi − lo)), with lo = negative q99.9 and hi = max(positive q05, lo + .02).
- **Relation:** an optional Fisher LDA over the 12 (predicate, modality) classes. It is fixed-schema.
- **FIT separability:**
  - raw relation cosine is not separable (positive q05 0.733 vs negative q99.9 0.762);
  - LDA relation is separable (0.842 vs 0.787);
  - scope is separable (0.984 vs 0.941);
  - name identity is separable at q05/q99.9 (0.854 vs 0.803), yet the near-alias extension sits above both.

**Flat controls.**
- **Retrievers:** BM25 (the lane's `bench/lexical.py` tokenizer and stopwords, which drop must/may/not), dense (bge-small CLS with query prefix), a deduplicated interleaved union, and RRF with k=60.
- **One-shot:** the full question.
- **Iterative:** the same decomposition the latent arm receives. Call 1 is the hop-1 question. The perfect reader extracts bridges from the opened text, and follow-up calls ask about each bridge, within the same total opened budget.

## Cost (CPU, 4 threads; wall time uncontrolled because a GPU job overlapped)

| Item | Cost |
|---|---|
| Build: FIT + DEV encode, publish and calibrate | 63.7 s total |
| R, 1,320 rows | 4.09 MB (≈3.1 KB per row: 2 × 384-d fp32 plus addresses) |
| Occurrence bank, 2,904 occurrences | 4.48 MB |
| Bound query | 13.6 ms and ≈1,330 compatibility visits per need (lazy dense scan of head occurrences, no index) |
| Exact key | 0.8 ms per need |
| Dense iterative | ≈34 ms per need per budget, including query encoding |

Nothing here is an all-pairs tensor.

## Limits (read before citing)

1. **Oracle extraction.** R rows come from the generator's spans, with endpoints, ordering and witness ids exact. This tests composition and binding given admitted rows, not relation discovery. Direction is held structurally by the row order.
2. **The relation channel is fixed-schema.** LDA is fitted on the same 12 classes and 3 sentence templates that DEV uses. This is generalization to new entities and names, not to unseen predicates or phrasing. The schema-free arm (bound_raw) leaks "may" for "must" on 13/72 needs.
3. **A perfect reader** makes post-open precision trivial. Post-open measures acquisition only, so pre-open is the latent-reasoning measure. "Matched evidence replay" is therefore the identity here.
4. **Synthetic templated text,** one encoder and one seed per split.
5. **Design iteration happened on FIT before the freeze.** Raw contextual spans were replaced by name identity plus LDA, then by the head cascade, and the thresholds changed from balanced accuracy to q99.9. DEV was scored once. The head cascade was designed against the near-alias family, which DEV shares, so its precision on near-aliases is construction-matched, not a natural generalization.
6. **The harness decomposition** (seed surface, relation phrases, scope) is supplied to both the latent and the iterative flat arms. The scope probe is a paraphrase of the header, but the code name is an exact string.
7. **The P2 criterion was mis-specified** (see the result section) and P3 failed. Neither has been re-scored under a new criterion.

## Interface for E2E-0

```python
import sys; sys.path.insert(0, "experiments/atlas_lane/components/binding_canary")
import canary as C
corpus = C.build_corpus(202, 12, exclude=C.build_corpus(101, 4))   # or your own Corpus-shaped rows
pub = C.load_publication(path, {"corpus": corpus.seal(), "encoder": enc.pin})  # pin-checked
cal = C.Calibration(json.load(open("calibration.json")))
paths, visits, status = C.two_hop(pub, probe, cal, mode="bound", rel="rel_lda", ident="head")
# paths: Path2(w1, w2, target_occurrence, score); open w1/w2, verify, cite.
```

- **Canonical runner:** `python run.py freeze` then `python run.py score`. Score refuses to run if the code, FREEZE.json, the calibration or a pin changed.
- **Data location:** `C:/Users/devan/lsr_atlas_data/binding_canary/` (publications and logs).
- **Results:** `results.json` holds per-need rows for every arm.

## Suggested next steps

1. **Replace the identity kernel.** This is the measured bottleneck. Name cosine and a head-state cascade both fail the alias-versus-extension tension, in opposite directions. Candidates, all at fixed pins and scored on this canary:
   - a span-pair compatibility K fitted in closed form on FIT pairs (ridge or LDA on [a, b, |a−b|, a∘b]), the same treatment that fixed the relation channel;
   - token-alignment identity over word-piece states;
   - a recall-first K with mandatory source verification, which the bound_meanid loop result already shows works (43/48 at B=4).
2. **Rewrite P2 on non-empty needs,** and re-freeze before any re-score.
3. **A schema-free relation channel.** bound_raw fails on modality. Try an unseen-predicate split, with FIT and DEV predicates disjoint, to measure what a label-independent relation reader would need.
4. **Then replace oracle rows with an extractor's rows** (GLiNER spans plus Relex proposals, keeping alternatives and not deduplicating), and re-run the same arms.

## BOARD_CANDIDATES

See `BOARD_CANDIDATES.json` (one object per line; the scout ingests it).

## Post-ready text for issue #6

> **Binding canary result (CPU, 0 GPU-h, no training; frozen `FREEZE.json` 6d1b35d5, DEV scored once).** `experiments/atlas_lane/components/binding_canary/`.
>
> **Setup.** A source-sealed synthetic corpus: 72 DEV needs, 1,584 sentences, 1,320 admitted ordered rows, with FIT (24 needs) used only for closed-form calibration.
> - **Distractors** are witness-conditioned and vary predicate, modality (may / must not), role direction and edition at both hops. There is also a near-alias ("Y housing") and your same-unit counterexample.
> - **Three variants:** trap; twin (an identical unit graph with a different answer); and empty (abstain).
> - **Two alias types:** normalization-resolvable and spelling.
> - **Composition** reuses your `bound_readout.py` for both hops. The unbound arm is the same channels with K replaced by unit membership (PᵀW·PPᵀ·WP), so only binding differs.
>
> **Results** (pre-open out of 72; post-open out of 48 non-empty needs at an opened budget of 4, with a perfect source reader):
> - **Binding.** On trap needs, bound gets 14/24 and unbound 0/24 (McNemar p = 3.7e-9 on trap+empty). Unbound emits same-unit false answers on 30/72 needs and near-alias false answers on 44/72. Bound has 0 same-unit, direction, edition or near-alias false positives, and 3 "may" false positives.
> - **Against the exact typed key-graph on the same rows:** norm aliases 32/36 vs 36/36 pre-open (**P3 fail**); spelling aliases after opening 13/24 vs 0/24.
> - **Loop.** Bound reaches 37/48 at B=4 with 1.8 opens on average. Dense-iterative reaches 10/48 at B=4 and 37/48 at B=8. BM25, union and RRF iterative reach 4, 6 and 7 at B=4.
> - **Causal R.** On non-empty needs, R-off and sham_endpoint both get 0/48 (bound gets 28/48 pre-open), and restore is byte-identical. The frozen P2 nonetheless **fails as written**, because I counted empty-need abstentions in its denominator. That is my specification error; it will be fixed before any re-score.
>
> **The measured bottleneck is identity, not binding.** A mean-pooled span vector rates "Sobolo damper housing" closer to "Sobolo damper" (0.92) than a spelling alias is to its entity (0.80).
> - With the name channel alone, the near-alias passes on 71/72 needs.
> - A cascaded head-word channel fixes precision, but drops 18 true aliases at a 0.955 threshold.
> - This confirms your point that K must be separately qualified and not a cosine.
>
> **Loop note.** The permissive name-only arm is useless pre-open (0/72), yet it is best after opening (43/48 at B=4, 3.1 opens), because exact verification rejects the spurious path.
>
> **Limits.** Oracle rows (the generator's spans), so this tests composition, not extraction. The relation LDA is fixed-schema (12 classes; raw cosine leaks "may" on 13/72). Synthetic templated text, one encoder (bge-small), and design iteration on FIT before the freeze.
>
> **Proposed next.** A closed-form pair-compatibility K, plus a recall-first K with mandatory verification. Re-freeze P2 on non-empty needs. Then an unseen-predicate split, then extractor rows in place of oracle rows. Comments welcome on the K design before we freeze it.
