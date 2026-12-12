# Latent Atlas Design — End-to-End Architecture

> **Status:** Historical design proposal. The implementation is frozen. See `ARCHITECTURE.md` for implemented behavior and `experiments/EXPERIMENTS.md` for measured results. The milestones below record the original research hypotheses.
> **Mission:** Build a free-flowing, domain-agnostic **Latent Atlas** — an epoch-frozen, incrementally maintained whole-corpus latent snapshot + sparse structural operator + dumb SHA-256 verified pointers + co-evolved local reader — running **100% locally at serve time** (zero cloud map calls).

---

## 1. Design Principles & Non-Negotiable Constraints

1. **Free-flowing, zero domain schemas:** No hardcoded regex parsers, domain ASTs, fixed edge taxonomies, or rigid output templates. The same snapshot math operates on prose, code, logs, filings, and (once cross-modally aligned) non-text modalities.
2. **Whole-corpus snapshot + addressable fine memory:** A single global low-rank summary cannot carry arbitrary rare distinctions ($\Omega(N)$ information boundary), and naive pooling collapses passage identity. Every active unit stays individually addressable behind its own fine codes and verified pointer while additive hierarchical moments expose whole-corpus and regional structure at once.
3. **Strict latent-only boundary — Orient & Maintain only (`GOAL.md`):**
   - The Atlas has **two jobs only**: **`orient()`** (read the latent snapshot to orient any agent harness) and **`maintain()`** (`update` / `enrich` / `withdraw` — continuously growing, refreshing, and improving the persistent snapshot as data changes).
   - **No `atlas.open()` inside the Atlas:** The calling agent harness already has its own file/tool readers. `orient()` returns dumb, verified pointers `(source_id, byte_span, sha256, epoch_id, data_version)` so the agent opens raw sources directly with its own tools when exact verification is needed.
   - Orientation prose is **planner-facing only** (hypotheses, navigation clues, conflict flags); final user-facing claims are grounded exclusively in raw spans the harness opens itself.
4. **Pointers strictly outside text generation:** The local reader never generates file IDs, byte offsets, or hashes in prose. A separate multi-label pointer head scores live candidate indices and the host resolves them directly from the active pointer table.
5. **Weight-Space Programming (WSP) as a first-class training & adaptation tool:** Actively load, inspect, analytically solve, graft, and surgically tweak weights directly (not just slow blind SGD/LoRA), while still gating every weight modification against held-out controls and falsification tests.
6. **Separate navigation from evidence use:** The original router-first gate remains a research decision. A fixed-pointer reader ablation can test evidence use independently, without waiting for a pointer-recall advantage.

---

## 2. Empirical Baseline Grounding (Local Cached Probes)

Four earlier probes on cached public prose, code and anonymized log corpora, plus two local reader sizes, constrained this proposal. These are historical observations, not evidence that the frozen engine beats strong search end to end:

| Probe | Setup (Zero Domain Parsers) | Headline Result | Design Consequence |
|---|---|---|---|
| **1A — Multi-Hop Structure** | 48 two-hop public multi-hop questions, 4,096-document pool, equal $K=20$ budget | `bm25`: 17/48 complete (0/18 zero-overlap) · `flat_dense_iso`: 15/48 · `flat_dense_late`: 28/48 (4/18) · `flat_dense_cent`: 31/48 (6/18) · `cosine_knn_2hop`: 24/48 · `shuffled_graph_2hop`: 21/48 (2/18) · **`ppr_hybrid` (centered dense + rare-IDF sparse)**: **36/48 complete (75.0%), 9/18 (50.0%) zero-overlap** · Oracle hop-1→hop-2 @16: `hybrid` **75.0%** vs. `cosine` 64.6% vs. `shuffled` 2.1% | Contextual encoding, corpus centering and domain-agnostic sparse bridges outperformed flat dense and pure similarity graphs in this bounded probe. |
| **1B — WSP Ridge Readout** | Closed-form ridge from 1,024 disjoint training documents to a 2,048-term corpus vocabulary | Hit@5 **80.2%** (vs. 36.5% shuffled), Hit@10 **90.6%** (vs. 50.0% shuffled); decoded terms were coarse thematic words, not exact entities or numbers | Linear latent maps recovered coarse domain orientation, not exact literals. The harness must open and verify source spans for exact claims. |
| **2 — Oracle-Reader Ladder** | Smaller and larger local readers (bf16, no-think, ≤64 tokens, pointers outside text) on 8 cases covering complete two-hop evidence, missing-hop abstention, revision conflict and interacting factors | Smaller reader: **2.0/8**, with failures on interacting conditional logic and missing-hop abstention. Larger reader: **6.5/8 zero-shot**, with one parametric guess on a missing hop. | The oracle ladder screened eight cases. Qualify any reader against task-specific raw-evidence controls; do not treat the larger result as a general reader floor. |
| **3A/3B/4 — Cross-Domain & Algebraic Deletion** | Same zero-parser operator on a 692-file code corpus with 120 import bridges and a 5,011-record anonymized log corpus, plus incremental withdrawal of 100/692 code documents | Code bridge @16: **`hybrid` 75.0%**, **`rare_lex` 80.0%** vs. `cosine` 56.7%, `shuffled` 6.7% · Log distant-thread @16: `rare_lex` 55.6%, `hybrid` 44.4% vs. `cosine` 22.2%, `shuffled` 0.0% · Additive moment $(T_B, u_B)$ deletion: **0.148 ms/doc**, max abs diff vs. full rebuild **`1.4e-9`** (min cosine `0.99999994`) | The parser-free operator transferred across these prose, code and log probes. Epoch-pinned additive moments supported exact real-arithmetic incremental deletion. |

---

## 3. Persistent Mathematical Object: Epoch-Versioned Latent Atlas

An immutable snapshot $\mathcal{A}_{e,v}$ separates **representation epoch $e$** from **data version $v$**:

$$\mathcal{A}_{e,v} = \big(\Theta_e,\; \mathcal{E}_{e,v},\; \mathcal{H}_{e,v},\; \mathcal{G}_{e,v},\; \mathcal{I}_v\big)$$

- **Epoch parameters $\Theta_e$ (frozen for the lifetime of epoch $e$):** encoder checkpoint, corpus center $\mu_e \in \mathbb{R}^d$, strictly positive kernel maps $\phi_{Q,e}, \phi_{K,e}: \mathbb{R}^d \to \mathbb{R}_{>0}^r$, moment value map $f_{V,e}$, quantization rules, block assignment policy, and pinned term IDF table $\operatorname{idf}_e$.
- **Data version $v$:** increments atomically on every add, edit, or withdrawal within epoch $e$, publishing tombstones, moments, adjacency deltas, ANN/posting indexes, and pointers together in one atomic manifest `(epoch_id, data_version)`.

### 3.1 Parser-Free Segmentation & Fine Multivector Store $\mathcal{E}_{e,v}$
- **Content-defined / anchored chunking:** Segment raw bytes using domain-agnostic stable boundaries (rolling-hash / whitespace-paragraph anchors within `[min_bytes, max_bytes]`, ~128–256 tokens/unit) inside bounded overlapping encoding windows (e.g., 2,048 tokens). Local-window invalidation is a proposed optimization. The current engine rechunks and re-encodes changed sources in full.
- **Stored endpoint-local unit state (never globally diffused state):** For each active unit $i$:
  - Fine compressed multivector codes $E_i \in \mathbb{R}^{m_i \times d}$ ($m_i \in \{2,4\}$, $d=256$, int8 + per-code fp16 scale) from contextual late-chunked encoding;
  - Endpoint-local unit routing vector $x_i \in \mathbb{R}^d$ and epoch-centered routing key:
    $$z_i^{(e)} = \frac{x_i - \mu_e}{\max(\|x_i - \mu_e\|, \eta)}, \qquad k_i^{(e)} = \phi_{K,e}(z_i^{(e)}) \in \mathbb{R}_{>0}^r, \qquad v_i^{(e)} = f_{V,e}(E_i) \in \mathbb{R}^d$$
  - For lexical modalities (text/code/logs): sparse corpus-native signature $s_i^{(e)}$ (top-$L \le 32$ high-$\operatorname{idf}_e$ subword/token weights, uint32 ID + fp16 weight), plus a corpus-independent term posting list capped per source to prevent boilerplate/ID-flood hijacking.

### 3.2 Additive Multiscale Whole-Corpus Snapshot $\mathcal{H}_{e,v}$
- Partition active units into a balanced hierarchy of **disjoint blocks** $B$ (leaf size 512, branching factor 16; depth 3–4 at 5M units).
- Every block $B$ stores exact additive kernel routing moments built from the same deterministically derived contributions $(k_i^{(e)}, v_i^{(e)})$ computed from frozen $\Theta_e$ and stored $(z_i^{(e)}, E_i)$ (so build and deletion use identical bit-for-bit inputs with zero extra per-unit moment storage):
  $$T_{B,v} = \sum_{i \in B \cap \text{active}(v)} k_i^{(e)} v_i^{(e)\top} \in \mathbb{R}^{r \times d}, \qquad u_{B,v} = \sum_{i \in B \cap \text{active}(v)} k_i^{(e)} \in \mathbb{R}_{\ge 0}^r \qquad (r=64)$$
- For any query $q$, define $\kappa(q,i) = \phi_{Q,e}(q)^\top k_i^{(e)} > 0$ and block mass $m_B(q) = \phi_{Q,e}(q)^\top u_{B,v}$. When $m_B(q) \ge \varepsilon_{\text{mass}}$, the query-conditioned multiscale summary lies in the convex hull of active (nonzero-mass) prototypes:
  $$a_B(q) = \frac{\phi_{Q,e}(q)^\top T_{B,v}}{m_B(q)} \in \operatorname{conv}\!\left\{\frac{T_{B,\ell:}}{u_{B,\ell}} \;:\; u_{B,\ell} > 0\right\}$$
  When $m_B(q) < \varepsilon_{\text{mass}}$ (e.g., empty block), block $B$ explicitly emits a **negligible-mass abstain flag** rather than distorting the normalized average via denominator clamping.
- **Role (updated after peer MTEB ablation `315545d`):** Fixed query-blind RBF moments underperformed simple hierarchical centroids as a single-hop candidate router (`-0.0068` Recall@10, 14× slower on 17,490 joint MTEB docs). Therefore in Milestone 1, fast centroid/ANN + sparse bridge diffusion handle candidate routing while additive moments remain available for whole-corpus aggregation/orientation and WSP/learned query-sensitive routing in Milestone 2. Deliberately lossy — never certifies corpus-wide completeness.

### 3.3 Decoupled Sparse Structural Operator $\mathcal{G}_{e,v}$ (No Low-Rank Washout)
Under comparable dense/sparse weight scales and $\Theta(N)$ dense row mass (e.g., unit-weight low-rank entries), combining dense low-rank and sparse edges inside one unnormalized matrix $QK^\top + S$ reduces sparse-bridge transition mass to $O(k/N) \approx 3\times 10^{-6}$ at 5M units. Therefore we **decouple** multiscale routing from sparse diffusion:

1. **Candidate Union $\mathcal{C}_i$ (Zero Domain Parsers):** For each unit $i$, form $\mathcal{C}_i$ as the bounded union of: (a) top-$c_1$ epoch-centered dense ANN neighbors of $z_i^{(e)}$, (b) top-$c_2$ rare-subword posting neighbors via $s_i^{(e)}$ (when lexical features exist, with per-source fan-out cap), and (c) adjacent window neighbors in the same source. Log gold bridge reach separately at $\mathcal{C}_i \to S \to \text{query frontier} \to \text{opened spans}$.
2. **Sparse Directed Co-Inspection Operator $S$ ($k \le 16$ outgoing edges/unit):**
   $$S_{ij} = \operatorname{TopK}_{j \in \mathcal{C}_i}^{(k)}\!\Big(\operatorname{softplus}\big(g_\theta(E_i, E_j, \langle s_i^{(e)}, s_j^{(e)}\rangle)\big)\Big)$$
   - In Milestone 1 (fixed baseline), $g_\theta$ is the calibrated centered-dense + rare-IDF score from Probes 1A/3A. In Milestone 1b/2, $g_\theta$ is a lightweight trained co-inspection utility scorer (zero enumerated relation types).
   - $S_{ij}$ means *"useful to inspect together"*, never truth, agreement, or supersession.
   - Row-normalize active outgoing edges to $P_S = D_S^{-1} S$ (dangling rows teleport to seed distribution $p_0$).
3. **Query-Time Hierarchical Routing Followed by Truncated Sparse Diffusion:**
   - **Step 1 (Seed & Orient):** Score query $q$ through $\mathcal{H}_{e,v}$ (root + top-$V$ blocks), bounded dense ANN on $z_i^{(e)}$, and capped sparse posting match (if lexical), producing multiscale summaries $\{a_B(q)\}$ and normalized seed distribution $p_0$ over top-$M_0$ active seeds. If no active seed clears the empty-seed floor $\tau_{\text{seed}}$, short-circuit and return empty pointers with `sufficiency_score = 0.0` and an explicit abstain signal.
   - **Step 2 (Truncated Frontier-Bounded Diffusion):** Run $t \in \{2,3,4\}$ steps of:
     $$\tilde{p}_{t+1} = \alpha p_0 + (1-\alpha) P_S^\top p_t \qquad (\alpha \in [0.35, 0.55])$$
     At each step, deterministically retain the top-$F_{\max}$ active nodes ($F_{\max}=512$, tie-broken by ascending `unit_id`), record the discarded tail mass $m_{\text{drop},t} = 1 - \sum_{i \in F} \tilde{p}_{t+1,i}$ in telemetry (`partial_flag=True` if cumulative dropped mass exceeds $\tau_{\text{drop}}$), and **renormalize** $p_{t+1} = \tilde{p}_{t+1}|_F / (1 - m_{\text{drop},t})$. Explicitly treat this as *truncated frontier-bounded sparse diffusion* (unpruned truncation bound $\|p_t - p_*\|_1 \le 2(1-\alpha)^t$), NOT exact full-graph PPR.
   - **Step 3 (Fine Re-Score):** Re-rank top frontier units by multivector MaxSim against $E_i$ to form the active candidate set $J_{\text{active}}$ ($|J_{\text{active}}| \le 24$).

### 3.4 Dumb Verified Pointer Table $\mathcal{I}_v$
For every unit $i$:
$$I_i = (\text{unit\_id},\; \text{source\_id},\; \text{source\_version},\; \text{byte\_start},\; \text{byte\_end},\; \text{sha256},\; \text{active\_flag},\; \text{epoch\_id},\; \text{data\_version})$$
(For future non-text modalities, `byte_span` generalizes to verified `(byte_span | region_box | time_span)` + content `sha256`.)

### 3.5 Exact Epoch Incremental Updates & Custody Semantics
Within a fixed representation epoch $e$, given retired unit set $R$ and added unit set $A$ ($v \to v+1$):
1. **Algebraically exact moment update (over real arithmetic):**
   $$T_{B,v+1} = T_{B,v} - \sum_{i \in R \cap B} k_i^{(e)} v_i^{(e)\top} + \sum_{i \in A \cap B} k_i^{(e)} v_i^{(e)\top}, \qquad u_{B,v+1} = u_{B,v} - \sum_{i \in R \cap B} k_i^{(e)} + \sum_{i \in A \cap B} k_i^{(e)}$$
   Derive add/delete contributions deterministically from frozen $\Theta_e$ and stored $(z_i^{(e)}, E_i)$; handle block migration as delete-from-old + insert-into-new; periodically recompute touched leaves and their ancestor chain using fp64 accumulation to enforce explicit parity tolerances $\|T^{\text{inc}} - T^{\text{ref}}\|_\infty \le 10^{-5}$ and $\|a^{\text{inc}}(q) - a^{\text{ref}}(q)\|_2 \le 10^{-5}$ against $\operatorname{Build}_e(C')$ under repeated updates.
2. **Immutable-base + Tombstone + Bounded-Delta Adjacency:** Mark retired units inactive in an atomic tombstone bitmask; store outgoing edges for new units and refilled rows of affected neighbors in a bounded delta CSR overlay. Local repair guarantees **exact exclusion of retired units** and maintains **approximate fresh-top-$k$ topology** (measured against sampled rebuilds; exact fresh top-$k$ cannot be maintained with $O(1)$ local work when a new hub arrives).
3. **Drift Monitoring & Epoch Publication:** Track live active mean $\mu_{\text{live}}$ (via $O(d)$ additive sum), live `df_v(t)`, and sampled neighbor/recall churn. When drift exceeds threshold, build epoch $e+1$ offline and flip the active manifest `(epoch_id, data_version)` atomically.
4. **Atomic Linearization & Honest Custody Invariant:**
   - All components (tombstones, moments, adjacency deltas, ANN/posting indexes, pointer table) publish together in one atomic manifest `(epoch_id, data_version)`.
   - **Whole-pin linearization rule:** `orient()` executes over one immutable publication pin containing every provider it reads (active IDs, centered vectors, sparse signatures/postings, graph rows, multivectors, and pointers). Any publication-head change retries the whole orientation once, even if every returned pointer remains live; a second change returns no pointers and marks the result partial. Session updates and reader refinement run only after the pin is accepted. A caller opening a pointer verifies `sha256` against the raw source and checks current source version/liveness when that is required.
   - This rule describes the in-process pin. See `ARCHITECTURE.md` §5 for the implemented disk-publication and writer-serialization contract; a digest authenticates bytes but does not prove that a source version is still active.
   - **Scoped deletion guarantee:** Guarantees active-source exclusion and epoch-fixed moment parity $\operatorname{Incremental}_e(C \to C') \approx \operatorname{Build}_e(C')$. Explicitly discloses that pinned epoch-level summary statistics ($\mu_e, \operatorname{idf}_e$) persist until epoch rotation, frozen LLM pretraining knowledge is external, and caller conversation history lives outside the Atlas.
   - Deleting an amendment never auto-reactivates a withdrawn predecessor.

### 3.6 Honest Memory Footprint (Decimal Units, Steady-State + Publication Overhead)
Assuming $d=256$, $m_i=4$ int8 codes + fp16 scales, fp16 routing vectors $z_i^{(e)}$, $L \le 32$ sparse weights, $r=64$ fp32 moments (leaf=512, branching factor 16 → ~209 blocks at 100k, ~10,417 blocks at 5M; contributions deterministically reconstructed from frozen $\Theta_e$ + stored $(z_i^{(e)}, E_i)$), $k=16$ directed edges + reverse/delta, 64B pointer records:

| Component | 100k units | 5M units | Notes |
|---|---:|---:|---|
| Fine multivector codes $\mathcal{E}$ | 103 MB | 5.16 GB | 4 × 256 int8 + scales |
| Routing vectors $z_i^{(e)}$ (fp16) | 51 MB | 2.56 GB | Required for fast ANN, rerank & deterministic moment updates |
| Sparse signatures $s_i^{(e)}$ ($L \le 32$) | 19 MB | 0.96 GB | uint32 id + fp16 weight (lexical units only) |
| Additive hierarchical moments $\mathcal{H}$ | 13.8 MB | 0.69 GB | fp32 $(T_B, u_B)$, leaf=512, fan-out=16 |
| Sparse operator $\mathcal{G}$ (base + rev + delta) | ~20 MB | ~1.00 GB | Immutable CSR + tombstone + bounded delta |
| Verified pointer table $\mathcal{I}$ | 6.4 MB | 0.32 GB | 64B/unit including `(epoch_id, data_version)` |
| ANN index + inverted postings (est.) | ~45–90 MB | ~2.0–4.5 GB | HNSW/IVF + capped postings |
| **Steady-state mmap footprint** | **~258–303 MB** | **~12.7–15.2 GB** | Peak RAM depends on active pages; epoch swap requires disk space for old+new manifests |

The M1 Python engine currently materializes a detached immutable orientation pin
for each published generation. In a small synthetic CPU microbenchmark
(`atlas/benchmarks/atlas_custody_pin_microbench.py`, 2,900 units, 128d
HashingEncoder), capture took 8.6 ms, one withdrawal plus republish took 11.9
ms, and 20 warm orientations had p50 1.25 ms / p95 1.55 ms. Pin arrays used
2,458,720 bytes; that excludes Python dictionary, mapping, and pointer-object
overhead. This fixture does not prove 100k or multimillion-unit update cost.
The per-generation copies are a known memory/update cost to measure at larger
corpora before making a scale claim.

---

## 4. Local Reader, Pointer Head & Harness Contract

### 4.1 Two-Primitive Free-Form Harness Interface (Orient + Maintain Only)
Any external harness (local or cloud) interacts with the Atlas through **two local primitives**—the harness opens raw files directly with its own tools using the verified pointers returned by `orient()`:

1. **`atlas.orient(query, session_id=None, mode="fast"|"deep") -> {orientation_text, pointers[], sufficiency_score, partial_flag, atlas_version}`**
   - Accepts **any free-form natural-language query or multi-turn follow-up**.
   - Executes **100% locally** over $\mathcal{A}_{e,v}$ (zero cloud calls, zero raw source reads).
   - **Fast path (Milestone 1 default — target p95 ≤ 250 ms warm):** Bounded query encode + fast dense/centroid & sparse seeding + truncated sparse diffusion (`atlas.transport.diffuse`) + ranked live host-resolved pointers `(source_id, byte_span, sha256, epoch_id, data_version)` + lightweight structural/coverage summary. If time/expansion cap triggers, sets `partial_flag = True`.
   - **Co-evolved latent-reader path (Milestone 2 — benchmarked end-to-end before claiming `<1s`):** A resident quantized local reader with higher-precision quality control, no-think decoding and a 16–24 token default clue budget reads multiscale global slots + separately addressable unit slots and outputs free-form navigation clues / conflict hypotheses / missing-evidence leads alongside host-resolved pointers.
   - **Per-session working state (optional):** A lightweight session-scoped fast-weight / KV scratchpad $W_{\text{session}}$ tracks queries/pointers already explored in the current conversation and is discarded on session end or `atlas_version` change (never mixed with persistent corpus state).
2. **`atlas.maintain(ops) -> {epoch_id, data_version, drift_stats}`**
   - Continuously grows, updates, enriches, and prunes the persistent snapshot (`add`, `edit`, `withdraw`, `enrich`, `compact/rotate_epoch`), publishing every mutation atomically into a new manifest `(epoch_id, data_version)`.
   - **Planner vs. Writer Separation:** `orient()` informs planning/navigation only. The calling agent opens verified pointers with its own file tools and grounds every factual claim strictly in raw opened evidence.

### 4.2 Latent Bridge & Multi-Label Pointer Head (Milestone 2)
When the local reader runs over the latent snapshot:
- **Separately Addressable Unit Slots (no blended soup):**
  $$M_{\text{global}} = \operatorname{Bridge}_{\text{global}}\big(q, \{a_B(q)\}_{B \in \mathcal{V}}\big) \in \mathbb{R}^{K_g \times h_{\text{LM}}} \quad (K_g=8)$$
  $$M_{\text{unit}, j} = \operatorname{Bridge}_{\text{unit}}\big(q, E_j, \text{graph\_feat}_j\big) \in \mathbb{R}^{K_u \times h_{\text{LM}}} \quad (K_u=2,\; j \in J_{\text{active}})$$
  Address identity is preserved by distinct unit slot tags; semantic preservation of exact literals/negations is constrained by data processing $I(Y;\hat{Y}\mid q) \le I(Y;Z\mid q)$ and verified empirically via causal swap interventions (not assumed).
- **Multi-Label Pointer Head + Separate Sufficiency Head (Strictly Outside Prose):**
  $$p_{\text{use}}(j \mid h_{\text{read}}, q, \mathcal{A}) = \sigma\big(s_\theta(h_{\text{read}}, E_j)\big), \qquad p_{\text{insuff}}(q, J_{\text{active}}) = \sigma\big(s_\bot(h_{\text{read}}, \{a_B(q)\})\big)$$
  Independent sigmoids prevent required multi-hop witnesses from competing in a single categorical softmax; $p_{\text{insuff}}$ scores candidate-set insufficiency under the stated budget (never certifying corpus-wide absence). Host resolves selected indices from $\mathcal{I}_v$; LM prose never emits raw IDs, offsets, or hashes.

---

## 5. Weight-Space Programming (WSP), Stage-Gated Adaptation & Multimodality

Use **Weight-Space Programming (WSP)** as our primary fast iteration lever across Milestones 1–3: directly load checkpoints, inspect activations/heads/subspaces, solve closed-form projections/updates, graft or surgically edit targeted weights, and verify every edit against held-out controls (avoiding speculative 5-way joint backprop through hard top-$k$ selection and avoiding long unthrottled GPU training bursts on this laptop).

### Milestone 1 — Router-First Pilot (CPU-First, Frozen Local Reader)
- Build the epoch-frozen snapshot ($\mathcal{E}, \mathcal{H}, \mathcal{G}, \mathcal{I}$) using the proven fixed centered-dense + rare-IDF operator and bounded `atlas.transport.diffuse` (logging funnel losses from frontier → final selection so MaxSim reranking does not silently drop low-overlap bridges).
- **Milestone 1b (WSP & CPU-first edge/routing scorer):** Freeze candidates $\mathcal{C}_i$ and fit a compact co-inspection utility scorer $g_\theta(E_i, E_j, \langle s_i, s_j\rangle)$ using closed-form WSP/ridge solutions and lightweight refinement on public/synthetic multi-hop & contradiction pairs grouped and split strictly by source family and revision/duplicate cluster **before** generation.
- Benchmark the calling harness opening returned pointers directly, with a frozen local reader when a planner or reader is tested, to establish the clean navigation baseline.

### Milestone 2 — WSP-First Co-Evolved Latent Bridge & Reader Adaptation (Original Sequencing Hypothesis)
1. **WSP Closed-Form & Surgical Weight Adaptation First:** Directly load reader and encoder weights, inspect attention/MLP subspaces, solve layer-matched closed-form ridge/Procrustes/low-rank projections for $\operatorname{Bridge}_{\text{unit}}, \operatorname{Bridge}_{\text{global}}$, and surgically adjust targeted heads/gates (e.g., attention routing to unit slots, suppressing parametric leakage on missing hops, fixing looping). Always compare every WSP edit against a size-matched random/unedited control on the causal swap ladder—keep only edits that win cleanly on held-out cases.
2. **Query-Sensitive Hierarchical Routing Supervision (Prevents Root & Block Collapse):** Using strictly positive maps $\phi_Q, \phi_K : \mathbb{R}^d \to \mathbb{R}_{>0}^r$ (so every non-empty block denominator and positive-label probability is strictly $>0$; empty blocks excluded), adapt/train on distinct queries over the **same corpus** with disjoint required evidence, near-duplicate distractors, and a query-swap sensitivity gate (requiring distinct-query root summaries to satisfy $\cos(a_{\text{root}}(q_1), a_{\text{root}}(q_2)) < 0.85$ and top-block routing accuracy to exceed the constant-query baseline by $\ge +15\text{ pp}$), supervising **both sibling-block routing** (at each internal node $P$ with active children $\mathcal{B}_P$) **and leaf/unit ranking**:
   $$\mathcal{L}_{\text{block}} = -\sum_{B \in \mathcal{B}_P} y_{q,B} \log \frac{\phi_Q(q)^\top u_B}{\sum_{B' \in \mathcal{B}_P} \phi_Q(q)^\top u_{B'}}, \qquad \mathcal{L}_{\text{leaf}} = -\sum_{i \in B} y_{q,i} \log \frac{\phi_Q(q)^\top \phi_K(z_i)}{\sum_{j \in B} \phi_Q(q)^\top \phi_K(z_j)}$$
   Freeze adapted $(\phi_Q, \phi_K)$ into a serving epoch before bridge evaluation.
3. **Offline Self-Study Distillation & Short Checkpointed Refinement (When WSP Alone Plateaus):** Group corpora by **source family and revision/duplicate cluster and assign train/val/test splits BEFORE teacher generation** so zero split leakage occurs. Generate free-form orientation targets, contradiction warnings, and **recoverable missing-hop clues** (where the next search clue is entailed by the surviving hop). Refine Bridge + multi-label pointer/insufficiency head via short 60–120s thermal-logged bursts:
   $$\mathcal{L} = \mathcal{L}_{\text{distill}} + \lambda_{\text{ptr}} \mathcal{L}_{\text{BCE-ptr}} + \lambda_{\text{insuff}} \mathcal{L}_{\text{BCE-insuff}} + \lambda_{\text{pair}} \mathcal{L}_{\text{minimal-pair}}$$
   where $\mathcal{L}_{\text{distill}} = \mathbb{E}_{x,q}\, D_{\text{KL}}\!\big(p_{\text{teacher}}(\cdot \mid x,q) \,\|\, p_{\text{reader}}(\cdot \mid B(E(x)), q)\big)$.

### Milestone 3 — Multimodal Expansion & Continuous Enrichment
- **Multimodal Expansion:** First gate is text/code/logs. Admit images/audio/video only after explicit cross-modal contrastive/WSP alignment $\mathcal{L}_{\text{align}}$ (never assuming shared dimension implies shared geometry), disabling lexical scoring on non-lexical units, calibrating cross-modal dense scores, and emitting verified region/time pointers.
- **Continuous Atlas Enrichment:** `atlas.maintain()` continuously refines sparse co-inspection edges, prunes dead/noisy links, and rotates epochs cleanly as corpus statistics drift.

---

## 6. Honest, Falsifiable Evaluation Gates

Every milestone passes a strict falsification gate before advancing:

1. **Gate 1 — Multi-Domain Bridge Reach & Routing (Before Bridge Training):**
   - Domains: MuSiQue multi-hop prose, Python codebase cross-file dependencies, personal logs / filings (document-family disjoint).
   - Controls at equal evidence budget $K$: Blind BM25, flat contextual dense, dense+BM25 RRF, iterative hybrid reseeding, degree-matched shuffled graph, random-basis projection control, root-moments-only vs. sparse-diffusion-only vs. combined ablations, and oracle hop-1 seed.
   - Log bridge reach at every funnel stage: $\mathcal{C}_i \to S \to \text{query frontier} \to \text{top-}K$. Must beat flat dense, iterative reseeding, and shuffled controls on **complete supporting-set recall** and **zero-word-overlap bridge recall**.
2. **Gate 2 — Custody, Deletion & Revision Invariants:**
   - Compare $\operatorname{Incremental}_e(C \to C')$ vs. $\operatorname{Build}_e(C')$ across repeated adds, edits, withdrawals, near-duplicate contradictions, interacting revisions, process restarts, and query paraphrases.
   - Bars: **0 retired pointers emitted** (including in-flight linearization checks); $\|T^{\text{inc}} - T^{\text{ref}}\|_\infty \le 10^{-5}$ and $\|a^{\text{inc}}(q) - a^{\text{ref}}(q)\|_2 \le 10^{-5}$ within epoch; sampled graph bridge recall logged against fresh epoch rebuild; zero stale-only claims in incremental state.
3. **Gate 3 — Causal Content-Swap Latent Ladder (Milestone 2 Gate):**
   - Pin candidate unit set, slot order, metadata, and query; swap ONLY source content (randomized names, code symbols, number-role swaps `14 vs 30`, negation flips, and withdrawn decisive units) and re-encode.
   - Compare: query-only, swapped-latent, oracle raw text, oracle latents, and routed latents, plus query-swap sensitivity on root moments over the same corpus. Latent prose must causally follow the swapped content and drop on unit withdrawal (ruling out parametric guessing).
4. **Gate 4 — Paired Budgeted End-to-End Navigation Test (Headline Metric):**
   - Same planner, reader, writer, corpus, and tool suite across four arms:
     1. **Blind Search**
     2. **Flat Dense/BM25 + Iterative Hybrid Reseeding**
     3. **Atlas Pointers Only** (`orient()` fast path → harness opens returned pointers with its own tools) — **Gate 4a**
     4. **Atlas Pointers + Co-Evolved Latent Prose** — **Gate 4b**
   - **Dual budget reporting (eliminating ambiguity):**
     - **Primary comparison (per `GOAL.md` & `LESSONS.md`):** Equal **full downstream search budget** across all arms, with Atlas routing and local reader wall time/compute reported transparently alongside.
     - **Secondary comparison (cost-parity & open-parity):** Equal **total end-to-end budget** (charging routing, local reader, searches, harness file reads, and retrieved bytes/tokens to one shared cap) plus a **matched-open-count table** isolating evidence-selection quality from serving latency.
   - **Pre-registered win criteria:** Report paired 95% uncertainty by task family across blind reference-free expert answer quality, independent citation-support audit, and hidden-evidence recall on complete supporting sets and decisive zero-overlap bridges. **Gate 4a** requires Atlas Pointers to beat both Blind Search and Iterative Hybrid Reseeding by a pre-registered positive paired margin ($\ge +5\text{ pp}$ complete-set / zero-overlap recall with non-inferior or higher blind answer score, 95% CI lower bound $>0$); **Gate 4b** requires Atlas Pointers + Latent Prose to beat Atlas Pointers alone by a pre-registered effect-size margin ($\ge +3\text{ pp}$ complete-set / zero-overlap recall or $\ge +0.3$ points on a 10-point blind expert score with non-inferior recall, 95% CI lower bound $>0$).

## 7. Research Program After the 2026-12-12 Reflection

The core engine stays frozen; items 1–3 run as sandbox experiments, and items 4–6 need an owner decision. Ranking reflects expected information per unit of work.

| Rank | Bet | Cheapest decisive experiment | Falsifier |
|---|---|---|---|
| 1 | Offline index-side enrichment helps strong retrieval find decisive evidence it misses. | Cross enrichment on/off with hybrid/Atlas on a frozen multi-hop slice and a fresh second corpus. Enrich every unit in a scope fixed before evaluation; keep the exact lexical lane; controls are structural prefixes, matched-length paraphrase and shuffled keys. Score complete sets and the base hybrid's misses, and count baseline successes lost. | A precise interval excludes a useful gain, or controls reproduce it. If enriched hybrid captures the gain, it becomes the new baseline. |
| 1b | A stronger off-the-shelf retrieval encoder is a cheaper use of offline compute than generated keys. | Compare plain strong-encoder hybrid with the frozen base under the same lexical lane, search policy and open budget, charging build, update and query-encoding cost; if competitive, test whether cached keys still add value in a separately frozen comparison. | The donor gives no gain over the base, or an equally effective cheaper donor becomes the new baseline. |
| 2 | A maintained corpus representation improves unanchored discovery on natural events. | Sample public release windows before running any system; pair unanchored and anchored questions; give all arms the same exported trees without history; references are a direct tree diff, a history-available stock agent and an exhaustive-scan agent; include null windows. | A cheap diff or ledger matches the Atlas (the gain is version access), or budgeted iterative search finds as many verified items. |
| 3 | Selecting evidence for joint usefulness recovers bridges that independent ranking drops. | Replay after a verified first read on a fixed candidate union and budget: independent ranking, simple pair selection, shuffled partners, and iterative hybrid given the same clue; measure the within-union oracle first, and score conditional-surprisal links only if headroom remains. Recorded agent traces can supply post-read clues for held-out replay; train on them only if headroom remains beyond plain feedback. | No oracle headroom (invest in candidate generation), or plain hybrid with the same clue captures the gain. |
| 4 | Native memory transfers to real data with source binding, edits and withdrawal. | Qualify the raw-text oracle, then reuse one saved bank across late questions with real distractors, competing mentions and both source orders; compare routed text, exact prefix and memory off. | A competent oracle with failed binding or withdrawal sends work to the representation; a failed oracle changes the reader test first. |
| 5 | Live attribution against an equally convenient tool. | The live pilot remains paused pending owner approval. Before smoke, use a graph-free, single-query hybrid adapter with identical tool descriptions, balance execution and judge positions independently, preserve substantive answer text during redaction, and require complete citation lines. | A precise null against hybrid moves the anchored product case to cost and quality non-inferiority. |
| 6 | Delivery form changes what the agent opens. | Hold pointers fixed; compare a flat list, concise paired cues and a neutral condition across correct and near-miss evidence sets, with repeat controls. Also compare a compact map read up front with pull-only access at matched payload, including misleading maps, and score all assigned runs including non-adopters. | No gain in decisive opens, or gains offset by more anchored errors. |

Paused until these resolve: fusion and ranking sweeps over frozen pooled vectors, closed-form heads on them, payload wording judged on small live samples, and further churn or latency micro-benchmarks.

