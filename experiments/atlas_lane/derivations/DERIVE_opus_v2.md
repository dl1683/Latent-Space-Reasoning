# DERIVE_opus v2: recall safety inside a fully latent corpus world (atlas lane, phase D1)

Author: Opus 5.5, 2026-12-01. This is design only. No code was edited, no probe was run and nothing was committed. Numbers are either cited from reports in this repo or Sutra, or labelled **estimate**.

This revises v1 (`DERIVE_opus.md`), which built symbolic key inventories plus a typed graph. That design breaks the owner's rule that everything persistent must live in the latent representation, so v2 rebuilds it under that rule.

---

## 0. Result first

1. **Recall safety can survive inside a latent representation, in three exact forms and no more:**
   - **(a) Score-sound skipping.** Skipping a unit never loses anything the latent score would have found. At this lane's scale (≤ about 2–3M units), exhaustive latent scoring is cheap: about 3 ms on the GPU and about 0.1 s on the CPU per query (estimate). So soundness comes from not skipping the *scoring* at all. It does not need region bounds.
   - **(b) Deterministic recall for particulars.** Every unit containing an exactly expressible key (an ID, a number, a name) is found. This holds if the latent state carries an **exact lexical subspace**, a coordinate block whose entries are nonzero iff the key is present. It is v1's inventory guarantee, carried in vector form and composed by the same algebra.
   - **(c) Statistical recall for everything else.** The guarantee is of the form "expected recall ≥ 1−α", via conformal risk control on per-channel thresholds. It holds only under exchangeability between calibration and use.

   **What no design can give** (v1 §1.3, still true): a sound guarantee relative to *true* relevance for open queries. Whatever the representation, the recall risk lives in the **scorer's calibration** and the **union of channels**, not in skipping geometry.

2. **Steelman verdict on the coordinator's Latent Corpus Field.** It is the right skeleton: a per-unit latent field, a whole-corpus metric, relation operators, coverage and pointers-only text. Four parts need to change:
   - **Region subspace bounds** do not belong on the critical path. They are sound only relative to the latent score, which exhaustive scoring already gives for free, and in about 1000-dimensional embedding space they will barely prune. The sphere hierarchy here opened **1,814/1,814** rows. Keep regions only as the harness's *overview*.
   - **Residual-need coverage, `q ← q − P_span(Z_U) q`,** measures *need* coverage, not *evidence recall*. It declares "covered" after reading one of ten paraphrased or duplicate relevant units. On the all-documents-required tasks (Loong, ICICI Q27–31) it will stop early by construction. Replace it with two meters: an **instance meter**, the exact count of unread units above the calibrated threshold, and a **facet meter**, the residual per need.
   - **A low-rank relation operator T acting on vectors** cannot hold specific links. joint_corpus_v0 at rank 8 gave 267/648 with 482 false positives and 960 false negatives. Split the relation into **relation laws** W_ρ: small d×d closed-form maps that are persistent, latent and generalize to unseen queries. A **sparse link cache** derived from the laws plus Z is labelled as a recomputable index.
   - **A hashed sparse channel** is a Bloom filter with a new name: it composes, but it does not generalize. Replace it with **exact lexical subspace ∪ learned expansion** (bge-m3 sparse or SPLADE-style). The union matters because learned-sparse heads can assign zero weight to present tokens. Probe P5 measures this.

3. **My fully latent design, the Latent Evidence Field (LEF), is §3.** Its distinctive mechanism is the **self-supervised relation law**:
   - explicit links found by the exact subspace (circular A cites circular B; a session refers back to an earlier one) supply training pairs;
   - a closed-form ridge map W_ρ is fitted on them, with no SGD;
   - the law is then applied to units **with no explicit link and no shared words** (an SOP paragraph to the RBI master-direction clause it implements).

   This is the latent route to "finding what brute force misses". It is falsifiable in one probe, P6.

4. **Headline instrument for every probe: the reads-to-recall curve.** For each query, count the reads the harness needs to reach recall 0.90, 0.95 and 1.0 of the labelled evidence, split into lexical-overlap and zero-overlap evidence. A "safe" design is one whose reads at 0.95 stay inside the harness budget.

---

## 1. What "latent" must mean, so the rule cannot be gamed

The owner's rule: persistent structure lives in the latent representation, "otherwise it's just a context map". Read literally, any array is "latent": a hashed Bloom vector is an array, and so is an adjacency matrix. Read too strictly, nothing is admissible, because source pointers are needed for exact readout. The operational definition I propose, and ask D3 and D4 to adopt:

A persistent component is **latent** iff all four hold:
1. **Shared space.** Its state is numeric and lives in, or acts on, the same space the query encoder writes to.
2. **Algebraic use.** It is used by algebra (inner products, maps, propagation), not by string lookup.
3. **Generalization.** It gives graded, non-trivial answers for inputs never enumerated at build time: an unseen paraphrase, alias or relation instance.
4. **Ablation bites.** Removing it costs labelled-evidence recall that the remaining channels do not recover. This is the joint_corpus_v0 test, where recall fell to 381/648 with recurrence off.

Components failing condition 3 but needed for exactness are allowed, **labelled as exact subspaces, never counted as "map-only" wins**: the lexical subspace, source pointers, the text store, the link cache. The latent claim stands or falls on the conditions-1–4 components. If BM25 plus the exact subspace carries all the measured recall, the latent claim has failed, and the report must say so.

---

## 2. Steelman, then attack, of the coordinator's Latent Corpus Field

### 2.1 Steelman

The strongest form of the coordinator's argument:
- **"Latent" ≠ "gist".** A per-unit field Z keeps every unit individually addressable, so the 0/18 gist collapse (Sutra F2) does not apply. Nothing is averaged away unless an operator chooses to average.
- **Whole-corpus fitting is the latent analogue of IDF.** The metric M and the relation operator T are fitted on the whole corpus, so every unit's effective representation depends on the corpus. That is something a per-chunk index lacks.
- **Coverage expressed as a vector** is something a search engine cannot give.
- **One algebra.** Everything is linear algebra on one space, so revision means updating matrices, and later latent reasoning (GOAL.md) can act on the same state.

All of this I accept.

### 2.2 Attack, claim by claim

| Coordinator claim | Holds? | Mechanism of failure | v2 replacement |
|---|---|---|---|
| Hashed sparse channel = "exact membership in vector form" | Partly | A count-sketch inner product finds co-occurrence of *identical* keys, and collisions add false positives. It meets definition conditions 1–2 but not 3: it never finds an alias it was not told about. | An exact lexical subspace (normalized keys; condition 3 is waived and the subspace is labelled) **∪** a learned-expansion sparse channel (meets condition 3) |
| Whole-corpus metric M (whitening) raises recall | Unknown | Whitening helps anisotropic, unsupervised encoders (Su et al. 2021, "Whitening Sentence Representations", arXiv 2103.15316; Mu & Viswanath 2018, "All-but-the-Top"). Contrastively trained retrievers are already near-isotropic, so gains may be nil or negative. | Keep M, but as a probed option (P2). Also consider **corpus-conditioned encoding** (Contextual Document Embeddings, Morris & Rush 2024, arXiv 2410.02525), which is the trained version of the same idea |
| Low-rank T acting on vectors reaches multi-hop evidence | No, for specific links | Specific links have rank about the number of links. Truncation smooths needles, as at joint_corpus_v0 rank 8 (482 FP / 960 FN). A low-rank map can hold only *laws*: regularities shared by many pairs. | Relation laws W_ρ (d×d, closed form) for regularities, plus a derived sparse cache for instances (§3.2) |
| Subspace region bounds give sound skipping | Sound but useless | (i) Sound only with respect to the score s(q,u). Exhaustive scoring already gives the same soundness in about 3 ms (estimate: 2.2M × 1024 fp16 is 4.5 GB read at about 1.5 TB/s). (ii) Slack is ‖P⊥q‖·ε_r. With per-region rank 32 in d=1024, the residual norm of real sentence embeddings is plausibly 0.4–0.7 (estimate), against a threshold margin of about 0.1–0.2 cosine, so most regions cannot be excluded. That repeats the 1,814/1,814 sphere result. (iii) Skipping *scoring* is not what the owner asked for. Skipping *harness reads* is, and that is a calibration question. | Regions survive only as the overview (labels, distinctive vocabulary, sizes). Probe P3 measures the pruning anyway, with a frozen prediction, so the claim dies on data |
| Residual coverage `q − P_span(Z_U)q` gives a recall stopping rule | No, for "find everything" | It measures whether the *need direction* is spanned. One unit at cosine 0.8 removes 64% of ‖q‖². Nine paraphrased duplicates, or nine of the ten Loong documents, then count as "covered". It also saturates as soon as the read set spans q, whatever their relevance. agy's seen-deflated novelty compass (Design 4) has the same flaw. | **Instance meter:** count and mass of unread units with s_c ≥ τ_c in any channel; exact with respect to the scores. **Facet meter:** residual per *need*, used for answer-type tasks and for read *ordering* (deduplication), never as the exhaustive-task stop |
| "Text appears only at readout" | Yes | — | Kept. The harness's need expansion enters as text and is encoded immediately |

### 2.3 What is lost and what is gained by going fully latent (relative to v1)

**Lost:**
1. **Crisp, explainable typed edges.** A latent law gives a score, not a reason. *Mitigation:* a post-hoc witness. As in joint_corpus_v0's `witness` command, exact text is opened after the answer to show why. That is scaffolding.
2. **Deterministic alias normalization.** Latent aliasing is soft, which brings false merges (FAILURES F-013 and F-048–051: global alias unions merge unrelated entities) and false splits. *Mitigation:* aliases are never *merged* in the state. They are only *scored* jointly, so a false merge costs reads, not recall.
3. **Crisp supersession.** "Same entity and slot, later date" is exact in a symbolic table; a latent conflict direction is fuzzy. *Mitigation:* the document envelope (date, status, circular ID) goes into the exact subspace, so supersession candidates come from a dense match plus an exact-subspace mismatch on the dated ID. P8 checks this against ICICI's `supersession.jsonl`.
4. **Simple debugging.** Latent failures are harder to read. *Mitigation:* the channel attribution of every hit (§3.4) and the miss anatomy (§5).

**Gained:**
1. **Generalization to unseen phrasing.** Need terms that are not literal corpus keys still land: channel S, and channel N without rules.
2. **Relation laws learned from the corpus.** They reach links the corpus never states, and nothing in v1 could do that.
3. **One algebra.** Exhaustive scoring, propagation, coverage and revision are all matrix operations, with no index rebuild when M changes.
4. **The substrate GOAL.md asks for.** Later latent reasoning and maintenance act on this same state.

---

## 3. The Latent Evidence Field (LEF)

### 3.1 State (all persistent; latent unless marked [S] for scaffolding or [X] for exact subspace)

**Units.** A unit is a sentence or turn, up to about 64 tokens. Each carries a **document envelope**: title, path, date, status and section path. The F1 lesson is that context-stripped chunks lose binding: independent chunks scored COMP 41.7% against SEQ 87.5%.

**Per unit u:**
- **e_u ∈ R^{d_e}, the contextual dense channel.**
  - Produced by **late chunking** (Günther et al. 2024, arXiv 2409.04701): the whole document, up to 8K tokens, plus its envelope goes through a long-context embedder, and token states are pooled per unit.
  - P1 picks the encoder from bge-m3, Qwen3-Embedding-0.6B, cde-small-v2 (corpus-conditioned), nomic-v1.5 and SONAR.
  - Stored as int8 with a per-row scale.
- **k_u ∈ R^{H×d_h}, the head-key channel.**
  - Pre-RoPE keys from H=4–8 query-focused retrieval heads (selection as in QRHead, arXiv 2506.09944) of a small LM.
  - Keys are computed while prefilling 4K-token windows prefixed with the envelope, then mean- and max-pooled per unit.
  - At query time, keys are rotated to a **fixed synthetic relative offset Δ**, so that score = qᵀR(Δ)k. That removes the position dependence while keeping the head's trained geometry.
  - P1b qualifies the channel or kills it. It is the only channel in either repo with measured zero-overlap recall: 10/10 against BM25's 1/10.
- **x_u, the sparse channel, has two blocks:**
  - **[X] exact lexical subspace:** normalized keys (IDs, numbers, dates, named entities, rare terms) hashed into 2^22 dimensions, with collisions resolved against a key table [S]. It is binary, and nonzero iff the key is present.
  - **the learned expansion block:** bge-m3 or SPLADE sparse weights over the encoder vocabulary, including expansion terms not present in the text.
- **ptr_u [S]:** document ID, byte span and version pin.

**Whole-corpus objects:**
- **The corpus metric M.** Per channel, either identity, ZCA, or all-but-top-D, chosen by P2. For the sparse block it is IDF, computed over the whole corpus.
- **Relation laws {W_ρ}.** One d_e×d_e matrix per relation family ρ, possibly a mixture of K local laws per region, each fitted in closed form (§3.2). Candidate families:
  - ρ_cite: an explicit citation or ID mention;
  - ρ_cont: conversation continuation, the same thread across DolphinBench sessions;
  - ρ_sup: supersession (a later amendment of the same slot);
  - ρ_impl: implementation, policy or SOP to regulation, discovered from ρ_cite pairs crossing document types.
- **The sparse link cache A_ρ [S, recomputable].** The top-m law neighbours, kNN(W_ρ e_u), plus exact-subspace co-mention of rare keys (document frequency between 2 and K). Co-mention is computed as the thresholded sparse product X_rare X_rareᵀ. It is cached because laws cost a matmul per unit. It carries no information beyond (Z, W, X), and P9 confirms that by rebuilding it.
- **The region tree, for the overview only.**
  - Built by k-means on M·e at two to three tiers.
  - Each region holds a **medoid sentence** label (never a decoded centroid; Sutra F3 decoded shrunk-norm vectors to garbage), its size, its date span, its document types, and its **distinctive vocabulary**: the top dimensions of the region mean of x weighted by IDF.
  - This is v1's table of contents, now computed as a latent readout.
- **Calibration thresholds τ_c(α).** Set per channel and per corpus family by conformal risk control (§3.4).

### 3.2 Operators

1. **Score:** s_c(q,u) = ⟨M_c φ_c(q), M_c z_{c,u}⟩ for c ∈ {dense, head, sparse-exact, sparse-learned}. Scoring is exhaustive, as a GPU or CPU matvec.
2. **Relation law fit, closed form with no SGD.** Given pairs P_ρ = {(u→v)}:
   - G = Σ e_u e_uᵀ + λI and C = Σ e_v e_uᵀ, so W_ρ = C G⁻¹;
   - λ is chosen by leave-pair-out generalized cross-validation;
   - adding or removing a pair is a rank-1 update to G and C (Sherman–Morrison on G⁻¹), so revision is exact;
   - **training pairs come from the exact subspace:** circulars that cite IDs, sessions that name earlier ones, and Loong papers that cite each other. They are **never taken from evaluation labels**.
3. **Propagate:** the law field is f_ρ = Z·M·W_ρ·q̂, generalizing to queries. The instance field is g = Σ_{k≤2} β_k A^k s₀, with degree normalization so that boilerplate hubs do not dominate (agy's hub risk; FAILURES F-014–016 warn about unpruned PPR expansion).
4. **Conflict:** pairs that are close in M·e but differ in exact-subspace dimensions of type {number, date, polarity, ID version}. A natural-language-inference direction is a v2 addition, under P8.
5. **Need expansion grounded in the corpus,** in latent form (Rocchio 1971; RM3):
   - take the top-r units of s₀;
   - read their learned-expansion and IDF-weighted exact dimensions;
   - return them to the harness as **corpus vocabulary suggestions**.

   This is v1's "use the corpus's own words", now produced by latent algebra rather than a key table.

### 3.3 Query computation

1. **Encode.** The harness passes the task and, optionally, need statements n₁…n_k (it is a harness; it should state needs). Each is encoded in every channel.
2. **Fields.** For each query q ∈ {task, n_i}, compute the per-channel fields s_c, the law fields f_ρ and the instance propagation g. These are exhaustive, all in milliseconds (estimate).
3. **Candidate set as a union, not a sum.** F = ∪_c {u : s_c ≥ τ_c(α)} ∪ ∪_ρ {u : f_ρ ≥ τ_ρ(α)} ∪ {u : g ≥ τ_g(α)}. A weighted sum dilutes a single-channel hit, which is exactly the zero-overlap evidence the owner cares about. Each hit keeps its **channel attribution**.
4. **Ordering inside the budget.** Read units in an order that interleaves channels, with redundancy removal by facet residual: maximal-marginal-relevance-like ordering using `q − P_span` per need. The residual is used **only for ordering**.
5. **Readout.** Pointers return exact spans [S]. The harness reads text; the map never paraphrases.

### 3.4 Coverage and stopping

- **The instance meter** reports, at confidence α, the number and score mass of **unread** units in F, with the regions they fall in. It is exact with respect to the scores. A zero meter means everything any calibrated channel deems relevant has been read.
- **The facet meter** reports, for each need n_i, the residual ‖n_i − P_span(read) n_i‖. It is useful for answer-type tasks ("do I know enough?"), never for the exhaustive stop.
- **Calibration** uses conformal risk control (Angelopoulos, Bates, Fisch, Lei and Schuster 2022, arXiv 2208.02814): choose τ_c so that the expected miss-rate on calibration queries is ≤ α. Calibration comes from **development labels in the same corpus family**. For unlabeled corpora, use **planted self-probes**: hold out a unit, write a need for it with a local LM, and check whether the fields recover it. Whether planted probes transfer to real tasks is an open question (P7).
- **The honest cost of safety.** At small α, τ drops and |F| grows. If |F| exceeds the read budget, the system says so ("recall-safe reading needs about N reads") rather than quietly truncating. That number is a primary output.

### 3.5 Revision

- **Add a unit or document:** encode it (late chunking for that document only), append rows to Z, X and the pointers, update G and C if its exact links create law pairs, refresh only its cache rows, and update the region statistics incrementally.
- **Metric:** covariance updates are rank-1. Because scoring is exhaustive, a metric change needs **no index rebuild**.
- **Retract or supersede:** set the version pin so the unit is excluded from the current view. Historical pins stay readable, following WorldPin in LATENT_WORLD_SYSTEM_DESIGN §3.5. Law pairs that involve the unit are downdated with rank-1 updates.
- **Laws drift as the corpus changes:** refit with generalized cross-validation on a schedule. That is query-blind maintenance, a GOAL.md function.

### 3.6 Harness API (tools)

| Tool | Returns |
|---|---|
| `lef_overview(depth)` | region tree: medoid labels, sizes, date spans, distinctive vocabulary |
| `lef_field(task, needs[], alpha)` | ranked candidate units with channel attribution (dense, head, exact, learned, law ρ, instance), a recall-safe read estimate, and vocabulary suggestions |
| `lef_coverage(read_ids)` | instance meter (unread count, mass and regions) and per-need facet meter |
| `lef_neighbors(unit, rho, hops)` | law and instance neighbours with scores |
| `lef_conflicts(unit)` | candidate conflicts and supersession, with their exact-subspace mismatch |
| `lef_read(unit)` [S] | exact text with envelope and version pin |
| `lef_witness(unit_a, unit_b)` [S] | post-hoc exact explanation of a link |

### 3.7 Costs on this laptop (estimates unless cited)

| Corpus | Units (≈64 tokens) | Dense int8 | Head keys (6×96 int8 ×2 pools) | Sparse | Build (GPU) | Exhaustive score per query |
|---|---|---|---|---|---|---|
| DolphinBench persona (500K tokens) | ~8K | 8 MB | 9 MB | <20 MB | ~1–2 min | <1 ms |
| Loong pooled (108.6 MB of text, ~25M tokens) | ~0.4M | 0.4 GB | 0.45 GB | ~0.3 GB | ~10–20 min | ~1 ms GPU, ~30 ms CPU |
| ICICI (255.5 MB, ~55M tokens) | ~0.86M | 0.9 GB | 1 GB | ~0.6 GB | ~25–45 min (late chunking plus prefill) | ~2 ms GPU, ~60 ms CPU |

- **Law fit:** a d×d solve per family, under a second.
- **Link cache:** one matmul pass per law, about minutes on the GPU at ICICI scale.
- **RAM:** under 8 GB at ICICI scale, far inside the 50 GB admission.
- All GPU work goes through gpu_queue, batch tag `aof`.

### 3.8 Failure modes, named in advance

1. **The threshold-explosion trade-off.** Zero-overlap evidence may need τ so low that reads at 0.95 exceed any budget. This is the real limit, and the reads-to-recall curve exposes it.
2. **Head-key position.** Pooled or offset-rotated keys may lose the in-context behaviour (P1b).
3. **Law averaging.** One W_ρ may average heterogeneous relations, which is gist collapse moved into the relation. A local law mixture per region is the first fix; if mixtures don't help either, the law idea fails for that relation.
4. **Law training-pair leakage.** If law pairs overlap evaluation evidence chains, a law could score well by memorizing them. Pairs must be built query-blind from the exact subspace, and any evaluation-chain pair must be excluded and audited.
5. **Calibration transfer** fails across corpora (P7). Then α is a claim per corpus only.
6. **Learned-sparse drops present particulars,** for example a fragmented circular ID. This is why the exact subspace stays (P5).
7. **Hubs.** Boilerplate (bank templates, legal headers) dominates propagation without degree normalization.
8. **The latent claim fails the definition.** If ablation shows that the exact subspace plus BM25 carries all the recall (§1, condition 4), the honest outcome is "a good lexical router with latent trimmings". Report that.
9. **Cost of union reads.** Union candidate sets raise input tokens. The token bonus has to come from fewer re-plan cycles, so output tokens must be measured, not assumed.

### 3.9 Prior art and what differs

- **HippoRAG 2** (arXiv 2502.14802) uses an LLM-OpenIE graph plus PPR. LEF needs no LLM at build time, and its relations are *laws*, which generalize, rather than extracted triples.
- **Search-Adaptor** (Yoon et al. 2023, arXiv 2310.08750) and other linear embedding adapters are trained on query–document labels. LEF laws are trained on *corpus-internal* explicit links, with no labels, and applied to implicit links.
- **CDE** (arXiv 2410.02525) conditions embeddings on the corpus. LEF can use it as the dense channel.
- **Late chunking** (arXiv 2409.04701) supplies the contextual units.
- **QRHead** (arXiv 2506.09944) scores in context; LEF moves its heads offline at corpus scale (P1b).
- **Conformal risk control** (arXiv 2208.02814) supplies the guarantee form.

The **combination**, recall-calibrated union fields plus self-supervised relation laws plus an instance meter behind a harness API, is, as far as I found, not published. Each piece is.

---

## 4. Changes from v1, and why

| v1 | v2 | Reason |
|---|---|---|
| Bloom inventories per region for sound skipping | Exhaustive latent scoring and an exact lexical subspace | Skipping scoring is not the bottleneck at ≤3M units. The exact guarantee survives as a subspace |
| Typed symbolic graph built by named-entity recognition and rules | Relation laws W_ρ plus a derived link cache | The latent rule, plus generalization to unstated links |
| Table of contents as a key table | Region distinctive vocabulary as a latent readout | Same function, latent source |
| Head keys as a later upgrade (design C) | A primary candidate channel, qualified first | It is the only measured zero-overlap signal, and it is latent by nature |
| Coverage over key inventories | Instance meter plus facet meter with conformal thresholds | It keeps the stopping signal, and states its guarantee honestly |

---

## 5. Probes that settle the open questions (phase D2)

**Common protocol for every probe:**
- Development splits only.
- FREEZE.json with sha256 written before any scored run.
- **Data:** DolphinBench (load_bearing_facts mapped to messages), ICICI development questions with named documents, a Loong subset (every document required), and MuSiQue EVAL80.
- **Primary metric:** the reads-to-recall curve, meaning reads to reach 0.90, 0.95 and 1.0 recall, split into lexical-overlap and zero-content-word-overlap evidence.
- **Miss anatomy:** v1's N, C and S labels.

Each probe below states its question, setup, frozen prediction and decision rule.

**P1, space and channel union.**
- **Setup:** dense candidates (bge-m3, Qwen3-Emb-0.6B, cde-small-v2, nomic-v1.5, SONAR) × {plain, envelope prefix, late chunking}, plus bge-m3 learned sparse, plus BM25 as a reference row.
- **Prediction:** late chunking or the envelope reduces reads at 0.95 by ≥15% over plain on ICICI, and SONAR is the worst dense retriever.
- **Decision:** the primary dense channel is the lowest reads at 0.95. Keep the union of channels only if it cuts reads at 0.95 by ≥15% against the best single channel.

**P1b, head-key parity** (Phi-3.5, using DEV30 only, since TEST30 has been inspected and is now development data).
- **Setup:** offline pooled keys at offsets Δ ∈ {0, 512, 2K}, mean against max pooling, compared with in-context attention.
- **Kill:** recall@3 below 24/30 at the best Δ.
- **If it passes,** add it to P1 at corpus scale on the zero-overlap split.

**P2, corpus metric.**
- **Setup:** on the P1 winner, compare raw, ZCA, all-but-top-{1,3,8} and CDE.
- **Prediction:** at most a 5% gain for contrastive encoders.
- **Decision:** adopt M only if reads at 0.95 fall by ≥5%. Otherwise M is identity.

**P3, sound skipping** (run to retire the claim, or to save it on data).
- **Setup:** subspace (k=16/32/64) plus box bounds at τ₀.₉₅ over a two-tier tree, measuring the fraction soundly pruned and the time of exhaustive scoring at ICICI scale.
- **Prediction:** under 20% pruned; exhaustive scoring under 5 ms GPU and 100 ms CPU.
- **Decision:** if pruning is under 30% or exhaustive scoring is under 50 ms on CPU, bounds leave the design (the overview stays).

**P4, coverage meters.**
- **Setup:** simulate the harness reading in LEF order, and record recall at the moment each meter says stop.
- **Prediction:** on Loong and ICICI Q27–31, the residual or facet meter stops below 0.6 recall, while the instance meter at τ₀.₉₅ stops at ≥0.9.
- **Decision:** the instance meter is the exhaustive stop. The facet meter is kept only for ordering and answer tasks, unless the data contradict the prediction.

**P5, the sparse channel.**
- **Setup:** among labelled evidence that contains an exact query identifier or number, measure the fraction that learned-sparse alone ranks outside the top 1000, against exact ∪ learned.
- **Prediction:** ≥5% drop for learned alone.
- **Decision:** if the drop is under 1% across all four sets, the exact subspace can go (one fewer scaffolding block).

**P6, self-supervised relation laws (the distinctive bet).**
- **Setup:**
  - Build query-blind training pairs from the exact subspace: ICICI circulars citing IDs, Loong papers citing papers, and DolphinBench sessions referencing earlier events.
  - Fit W_ρ by ridge regression with generalized cross-validation.
  - **(a) Generalization:** held-out pairs, R@50 for W_ρ e_u against identity e_u.
  - **(b) Implicit links:** on evidence pairs *without* an explicit link (ICICI Q11–15, SOP to RBI regulation), check whether the law field adds labelled evidence not in the s₀ top-B.
  - **(c) Mixtures:** global law against per-region laws.
- **Prediction:** (a) holds (≥1.5× identity R@50); (b) is uncertain, which is why this probe exists.
- **Kill:** if map-only labelled evidence from laws is ≤2% of the labels at equal reads. Diagnose before dropping: law averaging, pair noise or hubs.

**P7, calibration transfer.**
- **Setup:** fit τ_c(α=0.05) on half A of the DolphinBench development set and test on half B. Then test cross-corpus (calibrate on DolphinBench, test on ICICI), and test planted self-probe calibration.
- **Decision:** a guarantee is claimed only where realized recall is within 0.03 of target. Elsewhere the system reports "uncalibrated".

**P8, supersession and conflict.**
- **Setup:** ICICI `supersession.jsonl` as truth, using the development subset, never Q-labelled answers. Measure recall of a dense match plus an exact-ID or date mismatch against a dense match only.

**P9, the latent-ablation table (the owner's proof).**
- **Setup:** the full LEF against −dense, −head, −laws, −instance propagation, −exact subspace and −learned sparse. Rebuild the link cache from (Z, W, X) and confirm identical outputs.
- **Report:** "map-only" recall, meaning recall from latent channels only, defined by §1.

**P10, scale and revision.**
- **Setup:** ICICI full build (time, peak RAM, storage); add 1,000 documents incrementally, then compare against a full refit (laws within 1e-6, scores identical); a retraction round trip.

**Sequencing.**
- P1, P1b and P5 can run the same day: one encoding pass, cached at `C:/Users/devan/lsr_atlas_data/enc/`.
- P2, P3 and P4 run on those encodings on the CPU.
- P6 then follows, then P7–P10.

P6 and P4 are the ones most likely to change D3.

---

## 6. Open uncertainties I could not settle by thought

1. Whether **any** channel makes zero-overlap evidence affordable, meaning reads at 0.95 inside about 40K tokens. If none does, the owner's "finds what brute force misses" needs the harness's need statements to do most of the work, and the map's job shrinks to coverage accounting.
2. Whether relation laws learned from explicit links transfer to implicit ones. Implicit links might be different in kind: implementation rather than citation.
3. Whether conformal α survives corpus shift.
4. Whether head-key geometry survives being taken out of context.

---

## Process notes

- **Blackboard.** `bb_list` was run. The curated board 42f4aec6 was searched, and found no new atlas-relevant entries beyond those v1 already cites. `bb_synthesis` was **not** run, because its output is about 95 KB, as v1 also noted. No board writes.
- **No BOARD_CANDIDATES.json.** No experiment was run.

## Summary

- **Verdict:**
  - Recall safety survives in a fully latent design only as score-soundness (by exhaustive scoring), deterministic recall for exactly expressible keys (through an exact lexical subspace) and conformal statistical recall. It never survives relative to true relevance.
  - The coordinator's Latent Corpus Field skeleton is right. Its subspace skip bounds are needless at this scale, its residual coverage measures need rather than recall, its low-rank T loses specific links, and its hashed sparse channel is a relabelled inventory.
  - My design, the Latent Evidence Field, keeps per-unit contextual fields (dense, head-key, exact ∪ learned sparse), adds closed-form self-supervised relation laws, and puts the union of calibrated channels behind an instance-meter coverage API.
- **Key numbers relied on:**
  - sphere hierarchy opened 1,814/1,814 rows;
  - joint_corpus_v0 at rank 8: 267/648 (482 FP / 960 FN); without recurrence: 381/648;
  - head keys on zero-overlap evidence 10/10, against BM25 1/10;
  - F1 COMP 41.7% against SEQ 87.5%;
  - gist memory 0/18.
  - Cost estimate at ICICI scale: about 2.5 GB state, about 30–45 min GPU build, about 2 ms GPU or about 60 ms CPU per exhaustive query.
- **Files written:** `experiments/atlas_lane/derivations/DERIVE_opus_v2.md` only.
- **Suggested next step:** freeze and run P1, P1b and P5 from one shared encoding pass (via gpu_queue), then P3 and P4 on the CPU. P4 (the coverage meters) and P6 (relation laws) are the probes most likely to change the D3 synthesis.
