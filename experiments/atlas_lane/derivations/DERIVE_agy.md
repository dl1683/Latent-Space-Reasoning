# First-Principles Derivation: The Simplest Useful Whole-Corpus Latent Map (Atlas Lane)

**Author:** Antigravity (`agy`) · **Date:** 2026-12-01 · **Target:** `experiments/atlas_lane/PLAN.md` · **Scope:** Architecture derivation only (no code edits, no commits)

---

## Executive Summary (Verdict First)

**Core thesis:** A whole-corpus latent map cannot replace exact source reading, and a single fixed-size latent vector cannot address arbitrary evidence subsets in a large corpus. Conversely, flat per-chunk vector search fails structurally because it sets cross-unit mutual information to zero: it cannot see what *bridges*, *supersedes*, *contradicts*, or *contrasts with* a retrieved passage, nor can it tell a harness how much relevant territory remains unexplored.

**What to build FIRST:** **`ATLAS-v0` (a lean implementation of Design 2: Contextualized Proposition-Space Topological Atlas, augmented with zero-LLM exact-identifier bridges and a 2-step seen-deflated sparse walk).**

1. **Why it is the simplest design that can actually pass the headline bar (recall of nearly everything relevant):**
   - **Zero LLM calls and zero SGD at index time:** runs entirely locally on this laptop's RTX 5090 (24 GB VRAM) + 64 GB RAM in **~2–10 minutes** for DolphinBench (1.5M tokens) and **~15–35 minutes** for the entire 18,270-document ICICI corpus (255.5 MB, ~55M tokens), occupying **~0.5–2.5 GB RAM**.
   - **Directly attacks all five corpus-internal recall failure modes** that defeat BM25 + dense chunk retrieval: (1) zero-shared-word conceptual/policy links (via cross-community proposition bridges), (2) multi-hop coupling (via 2-hop dual-channel propagation), (3) supersession/temporal amendment traps (via asymmetric override alerts attached directly to reads), (4) near-duplicate sibling confusion (via within-cluster contrastive residuals $\Delta e_i = e_i - \mu_c$), and (5) exhaustive-recall stopping blindness (via explicit region cardinality and seen-deflated novelty).
   - **Respects every measured Sutra & LSR boundary:** stores **topology, verbatim medoids, typed edges, and exact byte pointers** — never decoding synthetic centroids (avoiding F3's `0/30` off-manifold loop failure) and never compressing exact particulars into low-rank fast weights (avoiding Exp C / F2's `0/216` exact-fact collapse).
   - **Includes a head-to-head Day-1 encoder A/B (`nomic-embed-text-v1.5` vs `SONAR 1.3B`)** on the exact same topological machinery, so we measure — rather than assume — whether SONAR's verified role fidelity (`7/8` strict crossed roles in F3) justifies its ~15× encoding cost and `CC-BY-NC-4.0` license.
   - **Clean diagnostic upgrade path:** Every miss on the Day-1 kill test cleanly separates into whether we next need richer symbol/AST typing (**Design 3**), multi-scale spectral/Krylov navigation (**Design 4**), or a learned multi-aspect latent query router (**Design 5**) for zero-bridge deductive leaps.

---

## 0. Grounding: Benchmark Failure Taxonomy, Local Evidence, and 2025–2026 Prior Art

### 0.1 What the Benchmark Suite Actually Demands (Verified Corpus Scale on Disk)

Before deriving any representation, we map the exact failure modes embedded in the six benchmark families specified in `PLAN.md`:

| Benchmark | Verified Local Scale | Evidence Label & Grading | Dominant Failure Modes of Strong BM25 + Dense Chunk Search |
|---|---|---|---|
| **DolphinBench** (`benchmarks/dolphinbench`) | 3 personas (`alex`, `morgan`, `riley`); **500K tokens each** (`500,109 / 500,100 / 500,056` `o200k_base`, ~1.5M total); **600 tests** | Exact `load_bearing_facts` mapped to dated messages; executable app-action + semantic grading | Multi-session fact scatter (`001` needs 6 facts across Oct–Dec; `002` needs 3 facts across medical/HSA/brokerage sessions); paraphrased user requests; temporal updates overriding earlier messages |
| **Loong** (`agent-bench/benchmarks/data/loong`) | **2,684 doc files** (`108.59 MB`); ~1,600 tasks (`paper` L3–4: 1,853 refs; `legal` L1–4: 10,030 refs; `financial` L1–4: 4,397 refs) | Gold answers; **every document in a task set is required** | Citation chains & cross-document clustering/comparison where missing 1 of 10–30 docs breaks global aggregation or multi-hop chains |
| **ICICI Demo Corpus** (`C:/corpus-data/icici-demo`, `icici-demo-corpus`) | **18,270 text files** (`255.54 MB`, ~55M tokens); `manifest.jsonl` (`15.8 MB`); `supersession.jsonl` (`313 KB`); **31 questions** | Named required docs across 6 stress tiers (Q1–Q31) | **Q6–10:** near-duplicate segment traps (`IND-RES` vs `ENT-PVT`/`ENT-SPR`/`IND-MIN`/`IND-NRI`/`SMALL`); **Q11–15:** internal SOP → RBI regulation (zero shared query words); **Q16–22:** interacting compliance thresholds (CTR + structuring + tipping-off); **Q23–26:** withdrawn/superseded circulars; **Q27–31:** exhaustive corpus-wide synthesis |
| **ant-irys ad-hoc 30** (`ant-irys/results/smoke_v3/ad_hoc`) | 30 tasks across 6 domains (Datadog, ServiceNow, Gemini CLI, Latent Space, MapU, Animations) | 3 repo `gold_standard.md` + reference-free expert grading | Architectural invariants spanning config, docs, and implementation files with mismatched terminology |
| **Codebases (3–4 repos)** | Whole repositories | Exact truth from definitions, callers, imports, dependencies | Transitive call/import/config chains; symbol shadowing; dead vs active paths |
| **Planted Long-Context Chains** | Synthesized over the above corpora | Exact known multi-hop & zero-lexical-overlap chains | Controlled separation of direct search vs indirect map-only recall |

### 0.2 Hard Empirical Constraints from Sutra and LSR

Any atlas design that ignores our own measured failure boundaries will burn weeks repeating dead ends:

1. **Pretrained sentence codecs preserve proposition meaning and roles at zero SGD, but are lossy on literal particulars and collapse off-manifold (`Sutra AOF-2 F3`, `f3_pretrained_codec/REPORT.md`, curated board `e1214–e1218`):**
   - Meta's **SONAR 1.3B** (`mtmlt/sonar-nllb-200-1.3B`, cached locally at `astra/scratch_archive/sonar-nllb-200-1.3B/`, 5.52 GB FP32 / ~2.74 GB BF16, `d = 1024`, **CC-BY-NC-4.0**) achieves **0.9542** blind Haiku fidelity (`0.9819` BGE cosine) on S1D's 24 sentences and **7/8 strict 10/10** (`0.9750` Haiku, `0.9966` BGE, **8/8 role directions intact**) on crossed-role counterfactuals (`Arin → Bex` vs `Bex → Arin`) with zero name-pointer side channel.
   - **Measured throughput on this exact RTX 5090:** 30,635 book sentences encoded in `174.43 s` = **175.6 sentences/sec** (~4,000 tokens/sec) under `4.87 GB` peak VRAM.
   - **Two critical limits:** (a) Even at cosine `0.968–0.997`, SONAR occasionally mutates literal details (`"brass valve"` → `"copper valve"` in `s07`, singular→plural in `s12`, inverted reflexive pronouns in 43-word `b062` at SONAR cos `0.981`); (b) decoding *averaged / off-manifold* vectors (ridge predictions shrinking norm to `0.320→0.294×` training median) caused severe repetition/Unicode garble in `24/30–30/30` windows (`0/30` 4-step rollouts).
   - **Design law:** Use sentence-level embeddings for **geometry, role-sensitive matching, and bridge discovery**, NEVER to reconstruct exact text from synthetic centroids. Always label regions with **verbatim medoids** and serve **exact source bytes**.

2. **Gist compresses; exact particulars and minority stances do NOT (`Sutra Exp C` + `AOF-2 F2`, `f2_hybrid_memory/REPORT.md`, `f2_evidence_custody/REPORT.md`, `e1172–e1174`, `e1212`, `e1237`):**
   - Standalone zero-SGD fast weights (rank-16 Stein, MoG, exemplars) scored **0/18** in all 4 model×length cells (**0/216 pooled**) on planted exact facts (vs **18/18** full KV). Hybrid KV+FW passed **0/24** cells and rescued **0/58** zero-coverage misses.
   - On paired opposite-stance dossiers (pro vs con Bob Dylan / Hoover Dam), global low-rank moments (`eff_rank = 2.6–5.7`) recovered coarse dominant topics (`"Hoover Dam"`, `"Bob Dylan"`) but **erased or flipped minority polarity** (`opposes` → `supports`), averaging 90% encyclopedic background over 10% opposing notes.
   - Conversely, approximately byte-matched **query-routed exact spans + uniformly stratified exact anchor spans (`exact_s1e_strat`)** beat every fast-weight hybrid in **10/12** gist cells and all `16k` continuation KLs.
   - **Design law:** Never average conflicting or minority statements into a single pooled summary vector. Preserve **explicit conflict/amendment edges** and pair query-targeted reads with **stratified structural coverage**.

3. **Context-stripped chunks lose binding (`Sutra AOF-2 F1` & `S1E`, `f1_parallel_reading/REPORT.md`, `native_ssm_hybrid/REPORT.md`):**
   - In S1E, relevance-selected exact reads (784 positions) matched full KV (`2/10` exact, `6/10` byte-identical, `16/18` at 16k on Granite, flat latency to 32k), while Mamba-2's constant `27.91 MiB` state got `0/10` (`0/18` in F2).
   - In F1, chunks encoded independently from a fresh document-start state collapsed (`COMP = 41.7%` vs `SEQ = 87.5%`), whereas anchoring chunks to same-document state (`GP2048 = 83.3%`) recovered almost all recall. Matching `icici-demo-corpus/README.md` (*"Most RAG pipelines chunk documents and drop file-level metadata and directory context"*): every indexed unit MUST carry its **document provenance envelope** (title, path, date, status, section hierarchy) into its embedding.

4. **Exact global linear algebra does not compress below relational rank, and unpruned graph expansion destroys workflow economics (`LSR joint_corpus_v0`, `joint_prose_v1`, `FAILURES.md`, `SHARED_VOCABULARY_WITNESS.md`):**
   - `joint_corpus_v0` (81 packages, 138 edges): SVD `A ≈ L R` achieved `648/648` exact multi-hop parity only at full exact rank `34` (`53,312 B` > dense `52,488 B`; `0.0205 ms` vs BFS `0.00111 ms`); rank `8` collapsed to `267/648` (`482 FP, 960 FN`). Disabling multi-hop recurrence dropped to `381/648` (`1,446 FN`).
   - `joint_prose_v1` (24 docstrings, 7,625 features, 291 bridge terms): Full-rank basis `r = 24 = N_docs` + $O(r^3)$ meet tensor got `256/256`, tied by a random full-rank calibrated basis (`256/256`); disabling cross-document propagation `K` collapsed TP from `265 → 4` (`261 FN`).
   - `FAILURES.md` lessons that bind every Atlas design:
     - **Workflow overhead kills gains (`F-001–032`):** Blind multi-turn search/polling inflated input tokens by `+18% to +66%`; compact planners exhausted an 8,192-token budget before answering. An Atlas must *reduce* exploratory loops by returning a complete structured orientation upfront.
     - **Scope & alias discipline (`F-013, F-018, F-048–051`):** Global alias unions merge unrelated entities; entity, relation, value, source, and version must stay distinct.
     - **No unpruned PPR explosion (`F-014–016, F-067–079`):** Naive branching/PPR cost `8–80×` expansion without delivered-pack gain.
     - **Content-defined cuts beat fixed windows (`FAILURES.md` 2026-11-26):** A single PEP edit invalidated `93/95` fixed-512 chunks vs only `14/137` content-defined chunks.
     - **Bridge discovery $\neq$ decisive verification (`SHARED_VOCABULARY_WITNESS.md`):** `30/37` MALLS/FOLIO pairs lacked a decisive shared-only witness without explicit predicate/scope alignment. The Atlas proposes **grounded candidate bridges**; the harness verifies exact evidence in text.

### 0.3 2025–2026 Prior Art Landscape (Demonstrated vs Hype)

| Line of Work | Key 2024–2026 Papers | What Is Demonstrated | Real Bottleneck / What Fails |
|---|---|---|---|
| **Theoretical Limits of Dense Embeddings** | **Weller, Boratko, Naim & Lee** (Google DeepMind, Aug 2025, `arXiv:2508.21038`, *LIMIT*); **Su et al.** (*BRIGHT*, 2024/2025) | Single-vector retrieval is bounded by **sign-rank** even with test-set-optimized free embeddings; SOTA embeddings drop from `~59` (MTEB) to `~18 nDCG@10` on reasoning-indirect retrieval (BRIGHT) | Scaling single-vector encoders alone cannot fix combinatorial or reasoning-indirect recall |
| **Graph-Based RAG** | **Microsoft GraphRAG** (2024), **LightRAG** (2024/2025), **HippoRAG** (NeurIPS 2024, `2405.14831`), **HippoRAG 2** (Feb 2025, `2502.14802`), **GraphRAG-Bench** (ICLR 2026) | Dual phrase+passage KGs + PPR (**HippoRAG 2**) beat dense RAG across factual, sense-making, and multi-hop associative memory (~+7% associative over top embeddings) without hurting single-hop QA | Massive LLM indexing cost (GraphRAG/LightRAG); brittle LLM extraction misses subtle coreferences; prompt expansion floods smaller models; fails when no shared entity exists |
| **Low-Cost Graph & Hypergraph RAG** | **LazyGraphRAG** (Microsoft, 2025), **KET-RAG** (2025), **LinearRAG** (ICLR 2026), **HyperGraphRAG** (2025) | **LazyGraphRAG** cuts indexing cost ~99.9% via query-time iterative deepening; **KET-RAG** cuts >10× via PageRank skeleton + bipartite keyword graph; **LinearRAG** eliminates noisy LLM relation extraction via a relation-free Tri-Graph (-77% cost) | LazyGraphRAG pays higher query-time work and lacks precomputed supersession/conflict maps; entity-only Tri-Graphs still miss entity-less conceptual leaps |
| **Hierarchical Trees & Document Maps** | **RAPTOR** (ICLR 2024), **PageIndex** (2025/2026), **TreeRAG** (2025), **DeepRead** (Feb 2026) | Hierarchical coarse-to-fine navigation beats flat chunk dumps on long structured documents and global QFS | RAPTOR requires expensive recursive LLM summarization; PageIndex is per-document (not cross-corpus) and lacks cross-doc bridges/conflicts |
| **Temporal & Agent Memory** | **Zep / Graphiti** (Jan 2025, `2501.13956`), **A-MEM** (2025), **Hindsight** (2025), **MemAgent** (ICLR 2026 Oral) | Bitemporal graphs (**Graphiti**: event time vs ingestion time) solve contradiction/update traps; Zettelkasten dynamic linking (**A-MEM**) and retain/recall/reflect (**Hindsight**) separate facts, experiences, and evolving beliefs | Heavy LLM-per-message ingestion cost on 55M-token corpora; MemAgent requires sequential RL scanning (costly at 55M tokens) |
| **Multi-Vector & Contextual Retrieval** | **ColBERTv2 / PLAID**, **MUVERA** (NeurIPS 2024/2025), **LEMUR** (ICML 2026), **Late Chunking** (2024), **Contextual Retrieval** (2024) | Multi-vector token/proposition representations break the single-vector sign-rank wall; **MUVERA** & **LEMUR** approximate MaxSim inside fast MIPS; late chunking & contextual headers preserve document scope | Still 0-hop matchers (no corpus-wide bridges, supersession edges, or global coverage accounting) |
| **Agentic & Latent Search** | **Recursive Language Models (RLMs)** (Zhang, Kraska & Khattab, MIT CSAIL, Dec 2025 / May 2026, `2512.24601`), **RISE** (June 2026), **LatentRAG** (May 2026), **SoK: Agentic RAG** (Mar 2026) | Treating the corpus as an external programmable environment (**RLMs**) or bounded **Interaction Space** (**RISE**) avoids context rot; **LatentRAG** emits continuous latent subqueries in one pass instead of verbose text thoughts | RLMs without a corpus map still burn many turns/output tokens exploring blind over 18K docs; LatentRAG requires end-to-end training |

---

## 1. First-Principles Derivation: What a Corpus Map Must Encode & Information-Theoretic Limits

### 1.1 Formal Setup

Let a corpus $\mathcal{C} = \{d_1, \dots, d_N\}$ be segmented into $M$ content-defined atomic units (propositions/clauses or contextualized paragraphs) $U = \{u_1, \dots, u_M\}$, each carrying an immutable source span pointer $\text{ptr}(u_i) = (d(u_i), \text{byte\_start}, \text{byte\_end}, \text{pin}, t_i)$. For our target benchmarks:
- DolphinBench: $N \approx 3\text{ personas}$ ($\sim 1.5\text{M}$ tokens), $M_{\text{sent}} \approx 7.5\times 10^4$.
- Loong: $N = 2{,}684$ docs ($108.6\text{ MB}$), $M_{\text{para}} \approx 2.0\times 10^5$, $M_{\text{sent}} \approx 1.0\times 10^6$.
- ICICI: $N = 18{,}270$ docs ($255.5\text{ MB}$, $\sim 55\text{M}$ tokens), $M_{\text{para}} \approx 3.5\times 10^5$, $M_{\text{sent}} \approx 2.2\times 10^6$.

A user/agent task $q \in \mathcal{Q}$ induces a true load-bearing evidence subset $R(q) \subseteq U$ of size $k = |R(q)|$ (typically $k \in [1, 30]$, up to $k \sim 200$ for exhaustive synthesis). A harness $\mathcal{H}$ with read budget $B \ll M$ (e.g., reading $B \le 20\text{–}60$ spans rather than $M = 5\times 10^5$) queries a pre-built map $\mathcal{M}(\mathcal{C})$ to choose a read set $\hat{R}(q) \subseteq U$ with $|\hat{R}(q)| \le B$.

The owner's objective is:
$$\max_{\mathcal{M}} \; \mathbb{E}_{q \sim \mathcal{Q}}\!\left[\frac{|R(q) \cap \hat{R}(q)|}{|R(q)|}\right] \quad \text{subject to } |\hat{R}(q)| \le B \ll M, \; \text{Mem}(\mathcal{M}) \ll 64\text{ GB}, \; \text{low } \mathcal{H} \text{ output tokens.}$$

### 1.2 Information-Theoretic Limits: One Global Map vs. Per-Chunk Embeddings vs. Topological Atlas

We compare three storage/representation regimes:

#### Regime 1: One Fixed-Size Global Latent Map $Z \in \mathbb{R}^D$ ($O(1)$ Memory Independent of $M$)
- **Shannon / Fano addressing bound:** Even to *name* an arbitrary evidence subset $R(q)$ of size $k$ among $M$ units requires $\log_2 \binom{M}{k} \approx k \log_2(eM/k)$ bits of conditional information per query. Across a task distribution $\mathcal{Q}$ whose binary relevance matrix $A \in \{0,1\}^{|\mathcal{Q}| \times M}$ contains arbitrary factual particulars (exact thresholds, dates, circular IDs, code symbols), the map must retain $I(Z; \mathcal{C}) \ge H(A) = \Omega(M \cdot h_{\text{part}})$ bits — **strictly linear in $M$**, impossible in $O(1)$ bytes.
- **Sign-rank & superposition walls:**
  - By **Weller et al. (2025, `arXiv:2508.21038`)**, any single-vector inner-product scoring in $\mathbb{R}^D$ can realize $A$ only if $D \ge \text{sign-rank}(A) - 1$. Combinatorial conjunctions (e.g., *"minor + turned 18 + operating mandate"* or *"Oct 1–Dec 10 + asynchronous exception intake"*) drive $\text{sign-rank}(A)$ far above any feasible fixed $D$.
  - By the **Welch bound**, packing $M$ nearly orthogonal facts into $\mathbb{R}^D$ induces minimum pairwise interference $\ge \sqrt{\frac{M - D}{D(M-1)}} \approx 1/\sqrt{D}$. For $M = 5\times 10^5, D = 1024$, crosstalk is $\sim 22\times$ larger than a single unit's signal.
- **Empirical confirmation:** Sutra Exp C / F2 (`0/216` planted facts in fixed-size fast weights; minority stance erasure on 16k dossiers); Sutra S1E (`0/10` buried facts in `27.91 MiB` Mamba-2 state); LSR `joint_corpus_v0` & `joint_prose_v1` (exact global factorization required full rank $r = \text{rank}(A)$).
- **Conclusion for Regime 1:** A single $O(1)$ global vector **cannot** hold exact facts or address arbitrary rare evidence. It can only hold **macro-topology** (corpus themes, priors, coarse coordinates).

#### Regime 2: Independent Per-Chunk Embeddings $\{e_1, \dots, e_M\} \subset \mathbb{R}^d$ ($O(Md)$ Memory, Zero Cross-Unit Structure)
- **What it resolves:** Capacity grows as $\Theta(Md)$ (for $M = 5\times 10^5, d = 768\text{–}1024$ in `int8`, only **384–512 MB** — trivially resident in RAM!), solving single-hop, query-similar local recall.
- **Four structural limits it CANNOT resolve regardless of encoder quality:**
  1. **Zero cross-unit mutual information ($I_{\mathcal{M}}(u_i; u_j) = 0$):** Because $e_i = f(u_i)$ is computed independently per chunk, the index is **blind to every corpus-internal relation** — it cannot know that $u_j$ supersedes $u_i$, cites $u_i$, contradicts $u_i$, or implements the parent rule invoked by $u_i$.
  2. **Within-chunk dilution & single-vector sign-rank:** Averaging a 500-token chunk into one $d$-vector washes out single-sentence exceptions, buried cross-references, and role bindings (matching Sutra F2's minority-dilution finding).
  3. **Centroid dominance over sibling discriminators:** Near-duplicate documents (e.g., ICICI's 6 segment SOPs `IND-RES, ENT-PVT, ENT-SPR, IND-MIN, IND-NRI, SMALL`) share ~85–90% of their text, so $\langle e_i, e_j \rangle \approx 0.90\text{–}0.96$. The discriminating 10% (`ENT-PVT` vs `IND-RES`) sits in a tiny residual norm and gets swamped by query phrasing noise.
  4. **No global boundary or stopping signal:** Flat top-$k$ retrieval returns an unordered slice with no denominator. A harness asked *"List every escalation red flag"* or *"Close out the Oct–Dec sample"* cannot see which clusters exist, which sibling variants were skipped, or when recall is saturated — forcing expensive blind retry loops (`LSR FAILURES.md` F-001–032).

#### Regime 3: The Atlas Principle — Factorized Multi-Resolution Topology + Typed Relational Overlay + Exact Pointers

Combining Regimes 1 & 2 with Sutra's three empirical laws yields the exact minimal representation a whole-corpus map **must** encode. Instead of compressing text into $O(1)$ vectors or storing isolated chunk vectors, the map factors into **five orthogonal layers**, totaling **$O(M d_{\text{quant}} + |E|)$ bytes (~0.5–2.5 GB for 55M tokens, vs ~5.5 TB for full LLM KV cache — a $>2{,}000\times$ reduction)**:

| Atlas Layer | Mathematical Object | Recall Failure Mode It Breaks | Storage for ICICI ($M=5\times 10^5$) |
|---|---|---|---|
| **1. Multi-Resolution Region Cartography** | 2–3 level hierarchical partition $\mathcal{T}$ (Macro-Domains → Meso-Regions → Units) with **verbatim medoids**, c-TF-IDF terms, and exact cardinalities $|C|$ | **Skipping irrelevant 95%** + **Exhaustive coverage & stopping signal** (ICICI Q27–31, Loong, DolphinBench multi-fact sets) | ~20 MB (regions + medoid pointers + summaries) |
| **2. Contrastive Sibling Geometry** | Within-cluster residual vectors $\Delta e_i = \text{norm}(e_i - \mu_{C(i)})$ + discriminating metadata/facet table (`segment`, `date`, `path`, `status`, rare distinguishing terms) | **Near-duplicate scope confusion** (ICICI Q6–10; repeated weekly DolphinBench logs; sibling code modules) | ~150 MB (`int8` residuals + facet index) |
| **3. Dual-Channel Cross-Region Bridges** | Sparse graph $E_{\text{bridge}} = E_{\text{sem}} \cup E_{\text{struct}}$: (a) **cross-community proposition kNN** (high proposition cosine despite low doc-centroid cosine); (b) **zero-LLM exact identifier/citation/AST postings** (circular IDs, statutes, code symbols, filenames, rare proper nouns) | **Zero-shared-word & multi-hop links** (ICICI Q11–15 SOP→RBI; Loong citation/legal/fin chains; code call graphs; DolphinBench cross-session links) | ~120 MB (~10M sparse CSR edges, 12 B/edge) |
| **4. Asymmetric Supersession, Temporal & Conflict Overlay** | Directed edge set $E_{\text{dir}} = E_{\text{sup}} \cup E_{\text{conf}}$ with provenance & timestamps: `B supersedes/amends A` ($t_B > t_A$) and `B tensions/contradicts A` (high entity/topic similarity + NLI/polarity/numeric conflict) | **Stale/withdrawn traps & minority overrides** (ICICI Q23–26; DolphinBench fact updates; Sutra F2 opposite-stance failure) | ~15 MB (sparse directed alert table attached to nodes) |
| **5. Contextualized Exact-Pointer Substrate** | Content-defined units prefixed with doc provenance (`title \| path \| date \| status \| section`) + quantized dense vectors (`int8`/`fp16`) + BM25 inverted index + exact `(doc_id, byte_start, byte_end, pin)` pointers | **Exact particular fidelity** (Sutra F2 `0/216` & F3 `brass→copper` guard) + **Incremental edit stability** (LSR `FAILURES.md` content-defined cuts) | ~400–600 MB (`int8` embeddings + BM25 + span table) |

**Total resident RAM for 18,270 docs / 255.5 MB / ~55M tokens:** **~0.7–1.0 GB** at paragraph/claim level (~2.5 GB at full 2.2M sentence level) — **< 4% of 64 GB RAM**.

### 1.3 The Hard Information-Theoretic Boundary: What Even a Perfect Corpus Map Cannot Do Alone

Honesty requires drawing a bright line between two fundamentally different kinds of "zero-shared-word" evidence:

1. **Corpus-Bridged Indirect Relevance (SOLVABLE by an unsupervised corpus map):** Document $B$ shares no words with query $q$, *but* $B$ is connected inside the corpus to an intermediate document $A$ (or region) that *does* connect to $q$ via a citation, entity, code call, supersession, or proposition-level bridge ($q \to A \xrightarrow{\text{corpus bridge}} B$). Examples: ICICI Q11–15, Q23–26; Loong citations; code call chains; DolphinBench entity/project updates.
2. **Zero-Bridge Deductive Relevance (THE BRIGHT / COMPLIANCE WALL):** Query $q$ describes a **concrete instance** (*"Customer deposits ₹9,50,000 cash after depositing ₹8,00,000 last week"*) while the relevant rule $B$ states an **abstract threshold or prohibition** (*"CTR aggregates integrally connected cash transactions $\ge$ ₹10,00,000 in a calendar month; tipping off regarding STR is prohibited"*), and no document in the corpus connects `"₹9,50,000"` to `"CTR"`.
   - **Why a pure unsupervised corpus map helps partially, not completely, here:** Region Cartography (Layer 1) STILL helps massively — by showing the harness the corpus's top-level territory map (`[AML/Cash Reporting & CTR/STR, KYC/Onboarding, Dormant Accounts, Authority Matrix, ...]`), the harness immediately *sees* that an `AML / Cash Reporting` territory exists and probes it directly instead of guessing blind keywords!
   - **Where full automation requires more:** Eliminating even the harness's cognitive leap requires either (a) **the harness's own reasoning over the Atlas top-level map** (which already works at low cost when the top-level map fits in ~2K tokens!) or (b) a **learned asymmetric Query-to-Region Router (Design 5)** trained to map concrete situations to abstract rule regions.

---

## 2. Five Candidate Designs (Ordered from Simplest to Most Ambitious)

### Design 1: `CORPUS-SKETCH` — Hierarchical Corpus Fingerprints + Contrastive Sibling Tree

#### Mechanism
The absolute simplest whole-corpus map beyond flat retrieval — **strictly a tree (no cross-branch graph), zero LLM calls at index time, zero SGD**:
1. **Content-defined contextual chunking:** Split each document at structural/paragraph boundaries (max ~300 tokens, preserving incremental edit stability per `FAILURES.md`), prepending a deterministic provenance header `[title | path | date | status | section]`.
2. **Single-pass dense encoding:** Embed all $M$ chunks using a fast local long-context encoder (`nomic-embed-text-v1.5`, 137M params, `d = 768`, Apache-2.0, already cached locally) plus a standard BM25 inverted index.
3. **3-level spherical clustering tree:** Run GPU mini-batch spherical k-means / hierarchical Ward clustering into Macro-Domains ($K_1 \approx \sqrt{N}/2$, e.g., 30–100) → Meso-Regions ($K_2 \approx 500\text{–}2{,}000$) → Documents/Chunks.
4. **Corpus Fingerprint Card per node:** For every tree node, compute deterministically:
   - **Verbatim medoid(s):** the 1–3 real corpus sentences closest to the cluster centroid (never synthetic decoded text);
   - **Distinctive c-TF-IDF terms & rare codes:** top-15 terms separating this cluster from the corpus;
   - **Contrastive Sibling Table (leaf clusters):** project out the cluster mean $\Delta e_i = \text{norm}(e_i - \mu_c)$ and list the top discriminating metadata/terms separating each sibling document from its cluster mates (e.g., `ENT-PVT` vs `IND-RES` vs `IND-NRI`);
   - **Exact counts & date/status envelope:** doc count, span count, date min/max, status distribution.

#### Cost on This Laptop (RTX 5090 24 GB VRAM, 64 GB RAM)
- **Build time:** `nomic-embed-text-v1.5` in BF16 on RTX 5090 encodes ~3,000–5,000 chunks/sec.
  - DolphinBench (~10K chunks): **< 15 seconds** total build.
  - Loong (~200K chunks): **~2 minutes** total build.
  - ICICI (~350K chunks, 18,270 docs): **~4–6 minutes** total build (encode + GPU spherical k-means + c-TF-IDF + BM25).
- **Memory / Disk:** `350K × 768 × 1 B (int8)` = **269 MB** vectors + ~100 MB tree/BM25/residuals = **~370 MB RAM** (< 1% of 64 GB).
- **Query latency:** **< 5 ms** (top-level map lookup + tree zoom + in-region BM25/dense search).

#### How a Harness Uses It
- **Turn 1:** The harness receives the **Top-Level Corpus Sketch** (30–80 macro-domains with medoids, distinctive keywords, and doc counts — ~1,500–3,000 tokens total) alongside the top-5 query-matched meso-regions. It immediately skips the irrelevant 90%+ of the corpus and spots abstract rule territories (e.g., `AML / Cash Thresholds`) even without shared words.
- **Turn 2+:** Calls `sketch.zoom(region_id)` (revealing sub-regions + sibling contrast tables), `sketch.search_region(region_id, query)` (re-ranked by both global cosine and contrastive sibling residual $\Delta e_i$), and `sketch.read_exact(span_ids)`. Tracks `read / total` per relevant region for exhaustive questions.

#### Strongest Prior Art and How It Differs
- **RAPTOR** (Sarthi et al., ICLR 2024), **PageIndex** (2025/2026), **TreeRAG** (2025), **DeepRead** (Feb 2026).
- **Differences:** (1) **Zero LLM indexing cost** (RAPTOR requires recursive LLM summarization over every cluster, costing hours and hundreds of millions of tokens on ICICI while risking summary hallucination); (2) **Whole-corpus multi-document scope** (PageIndex builds single-document ToC trees); (3) **Explicit within-cluster contrastive sibling deltas** ($\Delta e_i = e_i - \mu_c$), absent in RAPTOR/TreeRAG.
- **Structural limit:** Purely hierarchical — **blind to cross-branch bridges** (SOP → RBI circular in another territory, code caller → distant callee) and **blind to directed supersession/conflict edges**.

#### One-Day Kill Test (Benchmark Suite from `PLAN.md`)
- **Slice:** ICICI all 31 questions (18,270 docs) + DolphinBench Alex Valdez (50 stratified tasks, 500K tokens).
- **Controls:** Same harness + identical read/token budget with (a) BM25 + dense `nomic-embed` flat search, and (b) iterative RAG.
- **Frozen Pass/Kill Rule:**
  - **PASS** if `CORPUS-SKETCH` lifts evidence recall by **$\ge +15$ percentage points** on ICICI Section 2 (near-duplicate segments) + Section 6 (exhaustive synthesis) AND matches or beats flat search on DolphinBench with **$\le 0.85\times$** harness output tokens.
  - **DIAGNOSTIC EXPECTATION (Why it is a stepping stone, not the final answer):** Predict it passes Sections 2 & 6 but **fails Sections 3 (SOP→RBI) and 5 (supersession traps)** — isolating exactly the recall gap that cross-region bridges and supersession edges must close.

---

### Design 2: `SONAR-ATLAS` — Proposition-Space Topological Atlas (Themes, Bridges, Conflicts, Neighbours)

#### Mechanism
Upgrades from a chunk-level tree to a **whole-corpus proposition-space topological manifold** with **zero LLM calls at index time**, directly instantiating all five layers of Section 1.2:
1. **Contextualized Proposition / Sentence-Window Encoding:**
   - Segment documents into content-defined **propositions / 1–3 sentence semantic units** (so buried cross-references, single-line exceptions, and fact updates are NEVER drowned out by 500-token chunk averaging), prefixed with `[doc_id | title | date | status | section]`.
   - Encode into a high-fidelity semantic space — testing **SONAR 1.3B** (`d = 1024`, role-faithful per F3) head-to-head against fast Apache-2.0 **`nomic-embed-text-v1.5`** (`d = 768`).
   - Store quantized `int8` embeddings (with per-vector norm preserved) + exact byte-span pointers + BM25 inverted index.
2. **Whole-Corpus Region Cartography (Leiden Communities + Contrastive Siblings):**
   - Build a GPU mutual-kNN cosine graph ($k = 15$) via tiled BF16 GEMM / `faiss-gpu` on RTX 5090.
   - Run 2-level **Leiden community detection** (macro domains → meso regions), labeling every region with **verbatim medoid propositions + c-TF-IDF terms + cardinality + date span**.
   - Inside each leaf community, compute **contrastive sibling residuals** $\Delta e_i = \text{norm}(e_i - \mu_c)$ and automatic facet discriminators (segment/path/date/entity differences).
3. **Dual-Channel Cross-Region Bridges ($E_{\text{bridge}} = E_{\text{sem}} \cup E_{\text{struct}}$):**
   - **Latent semantic bridges ($E_{\text{sem}}$):** For every proposition $u$ in community $C_A$, retain its top cross-community neighbors $v \in C_B$ ($B \neq A$) where **proposition similarity is high** ($\cos(e_u, e_v) > \tau_{\text{prop}}$) *even when* document-centroid similarity is low ($\cos(\mu_{d(u)}, \mu_{d(v)}) < \tau_{\text{doc}}$). These high-surprise edges pinpoint exactly where an SOP invokes a regulation, a session updates an old project, or a design doc discusses an implementation module!
   - **Zero-LLM exact structural bridges ($E_{\text{struct}}$):** Deterministic extraction of high-IDF identifiers (circular/statute numbers, section citations, URLs, file paths, code AST `import`/`call`/`def` via `tree-sitter`, rare multi-word proper nouns with $2 \le \text{df} \le 25$, matching `joint_prose_v1`'s exact bridge-DF lesson without its $O(N^3)$ tensor!). Links documents sharing rare anchors across communities with **explicit bridge labels** (e.g., `cites: RBI/DOR/2025-26/308`).
4. **Asymmetric Supersession, Update & Conflict Overlay ($E_{\text{dir}} = E_{\text{sup}} \cup E_{\text{conf}}$):**
   - **Supersession / amendment edges ($E_{\text{sup}}$):** Directed edge $d_{\text{new}} \xrightarrow{\text{supersedes/amends}} d_{\text{old}}$ whenever $t_{\text{new}} > t_{\text{old}}$ AND either (a) $d_{\text{new}}$ references $d_{\text{old}}$'s ID/title within a withdrawal/amendment window (`supersede`, `withdraw`, `amend`, `in lieu of`, `revised`, `updated`, `no longer`, `replaced by`), OR (b) a later document/session has very high topic cosine ($\cos > 0.85$) with an earlier document plus explicit status/reissue markers or updated numeric/date values.
   - **Semantic tension / conflict edges ($E_{\text{conf}}$):** Run a tiny local NLI / contradiction cross-encoder (e.g., `ModernBERT`/DeBERTa-NLI or lightweight numeric/negation polarity check) **strictly on the sparse top-0.1% cross-document proposition near-duplicates** ($\cos > 0.80$, different docs — only ~$50\text{K}$ pairs on ICICI, taking < 2 min on RTX 5090!). Flags pairs that discuss the same subject with conflicting obligations, numbers, or polarities (`prohibited` vs `allowed`, `₹50,000` vs `₹1,00,000`, `opposes` vs `supports`).
5. **Lightweight 2-Step Seen-Deflated Query Propagation:**
   - Given a task $q$, seed activation $p_0$ combines BM25 + proposition dense similarity. One sparse matrix-vector multiply $p_1 = P_{\text{bridge}} p_0$ (plus forced propagation along $E_{\text{sup}}$ and $E_{\text{conf}}$) immediately surfaces **1-hop and 2-hop bridged regions and override alerts** in < 10 ms. Subtracting already-inspected regions gives a live **unexplored-mass frontier**.

#### Cost on This Laptop (RTX 5090 24 GB VRAM, 64 GB RAM)
Using our **measured RTX 5090 SONAR throughput (`175.6 sents/s`, `4.87 GB` VRAM in F3)** and standard `nomic-embed-text-v1.5` (`~3,500 units/s`, `~1.5 GB` VRAM):

| Benchmark Corpus | Units Indexed | Build Time (`nomic` arm) | Build Time (`SONAR 1.3B` arm) | Graph + Leiden + Bridges + NLI | Resident RAM (`int8` + CSR) | Query Latency |
|---|---:|---:|---:|---:|---:|---:|
| **DolphinBench** (3×500K tok) | ~75K sentences | **~25 s** | **~7 min** | ~45 s | **~180 MB** | < 5 ms |
| **Loong** (108.6 MB) | ~250K prop-windows | **~1.5 min** | **~24 min** | ~3 min | **~550 MB** | < 10 ms |
| **ICICI** (255.5 MB, 18.3K docs) | ~380K prop-windows* | **~2.5 min** | **~36 min** | ~5 min | **~850 MB** | < 15 ms |
| **Local Codebase** (500–2K files) | ~25K AST blocks/docs | **~10 s** | **~2.5 min** | ~20 s | **~70 MB** | < 5 ms |

*\*Note: For ICICI full sentence-level (2.2M sentences), `nomic` takes ~10 min (`~2.0 GB` RAM) whereas full SONAR takes ~3.5 hours; a practical 2-tier option encodes all 2.2M sentences with `nomic` and re-encodes only high-centrality/rule/conflict-candidate units (~350K) with SONAR in ~35 min. Also note SONAR's `CC-BY-NC-4.0` license restricts commercial use, making the Apache-2.0 `nomic` A/B arm doubly valuable.*

#### How a Harness Uses It
Only **three clean tools** (preventing the tool-call thrashing logged in `LSR FAILURES.md` F-001–032):
1. **`atlas.orient(task, budget_regions=8)`** → Returns one compact (~1,200-token) **Navigation Packet**:
   - **Direct Regions:** Top relevant regions with medoid sentences, doc counts, and **contrastive sibling axes** (*"6 segment variants: IND-RES, ENT-PVT, ..."*).
   - **Bridged Regions (Indirect / Zero-Shared-Words):** Top regions reached via $E_{\text{sem}} \cup E_{\text{struct}}$ with the **explicit bridge witness** explaining *why* they connect (*"linked via `RBI/DOR/2025-26/308` / proposition bridge on `customer liability`"*).
   - **Supersession & Conflict Alerts:** Any matched document with an incoming `supersedes`, `amends`, or `conflicts_with` edge is flagged immediately with the overriding document's ID, date, and medoid.
   - **Global Territory Roster:** One-line index of remaining macro-territories (so the harness can jump to abstract domains like `AML/CTR` on reasoning tasks!).
2. **`atlas.expand(node_ids, seen_ids, edge_types=['bridge','sibling','supersedes','conflict','unexplored'])`** → Follows typed edges or returns the highest-relevance **unseen** spans/regions orthogonal to `seen_ids` (giving an explicit saturation/stopping criterion).
3. **`atlas.read_exact(span_ids)`** → Returns verbatim source text with full document provenance header AND any attached incoming supersession/conflict banners (making it virtually impossible for the harness to cite a withdrawn circular as live!).

#### Strongest Prior Art and How It Differs
- **Microsoft GraphRAG** (2024), **LazyGraphRAG** (2025), **LightRAG** (2024/2025), **HippoRAG 2** (2025), **Zep/Graphiti** (2025), **RISE** (June 2026).
- **Differences:**
  1. **Zero LLM calls at index time** (orders of magnitude cheaper than GraphRAG / LightRAG / Graphiti, and immune to LLM triple-extraction omissions).
  2. **Proposition-level geometry + dual-channel bridges** capture *both* entity-less conceptual links (where HippoRAG 2 / LinearRAG fail) AND exact identifier/citation/AST links (where pure dense retrieval fails).
  3. **First-class asymmetric supersession/conflict alerts & within-cluster sibling contrasts** — neither GraphRAG, RAPTOR, nor HippoRAG 2 separates superseded traps or exposes contrastive sibling axes to an agent harness.

#### One-Day Kill Test (Benchmark Suite from `PLAN.md`)
- **Slice:** (1) **ICICI** all 31 questions over all 18,270 docs; (2) **DolphinBench** 100 stratified tests (50 Alex + 50 Morgan, 1M tokens total); (3) **20 planted zero-shared-word + supersession chains** over Loong/ICICI.
- **Baselines:** Identical harness & read budget with (a) strong BM25 + `nomic-embed` dense RRF search, (b) iterative RAG agent, and (c) Design 1 (`CORPUS-SKETCH` ablation with bridges & supersession edges turned OFF).
- **Frozen Pass/Kill Rule:**
  - **PASS** if `SONAR-ATLAS` (on at least one encoder arm) achieves:
    1. **$\ge +15$ percentage points** higher labelled-evidence recall than BM25+dense on the **indirect/bridged/supersession subset** (ICICI Sec 3+5, planted chains, multi-session DolphinBench), with **$\ge 85\%$ overall evidence recall** on ICICI 31 and **0% uncaught withdrawn-circular traps** on ICICI Q23–26;
    2. Strictly beats Design 1 (`CORPUS-SKETCH`) on cross-branch & supersession recall (proving bridges + override edges carry causal value);
    3. Equal or higher reference-free answer quality and **$\le 0.80\times$** harness output tokens vs iterative RAG.
  - **KILL / DIAGNOSE** if map-only recall gain over BM25+dense is $< +5$ pp: inspect every miss to separate **missing bridge edges** (→ Design 3 / Design 4) from **zero-bridge deductive gaps** (→ Design 5).

---

### Design 3: `SKELETON-KG` — Relation-Free Entity-Symbol-Citation Tri-Graph + Typed Witness PPR

#### Mechanism
Inspired by **LinearRAG** (ICLR 2026), **KET-RAG** (2025), **HippoRAG 2** (2025), and **Graphiti** (2025), prioritizes **discrete symbolic precision** over continuous geometry — specifically avoiding noisy LLM relation-triple extraction:
1. **Deterministic Multi-Domain Anchor Extraction (Zero Frontier LLM):**
   - For prose/regulations/logs: fast local NER (`ModernBERT`/spaCy/GLiNER) + deterministic regex extractors for dates, amounts, statutory/circular IDs (`RBI/...`, `Section 45ZA`), form codes (`DA1/DA2`, `Form 60`), emails, and high-IDF noun phrases.
   - For codebases: `tree-sitter` AST extraction of `module`, `class`, `function`, `config_key`, `imports`, `calls`, `inherits`, `reads/writes`.
2. **Scoped Tri-Partite Graph (Preventing `FAILURES.md` F-013 Alias Collapse):**
   - **Node types:** (a) **Scoped Anchor Nodes** `(canonical_label, entity_type, scope)` — aliases are linked via *soft semantic-equivalence edges* weighted by cosine similarity, NEVER irreversibly collapsed into a global union! (b) **Bitemporal Document/Section Nodes** carrying `[event_date, ingest_version, status]`; (c) **Passage Nodes** with exact byte pointers.
   - **Typed, Degree-Capped Edges:** `mentions` (IDF-weighted to prevent hub flooding), `cites / imports / calls` (directed), `supersedes / amends` (directed temporal), and `semantic_alias` (phrase-vector cosine $> 0.85$ across distinct mentions).
3. **Optional KET-RAG Skeleton Enrichment:** Compute PageRank over the passage kNN graph; optionally run a tiny local model (`Qwen3-1.7B`/`4B`) *only* on the top-10% structural hub passages (e.g., Master Directions, core architecture READMEs) to extract high-value rule links.
4. **Typed Personalized PageRank (PPR) with Explicit Shortest-Witness Paths:**
   - Given task entities + dense-matched seed passages, run **sparse PPR** (20 power iterations, < 10 ms) with edge-type weighting, returning both top-ranked passages AND the **exact human-readable 2–3 hop witness chain** connecting query seed to target document.

#### Cost on This Laptop (RTX 5090 24 GB VRAM, 64 GB RAM)
- **Build time:**
  - Zero-LLM mode (NER + regex + AST + phrase embedding): DolphinBench **~2 min**, Loong **~8 min**, ICICI (18.3K docs) **~15–20 min**, Codebases **< 30 s**.
  - With optional local `Qwen3-1.7B` on top-10% KET-RAG hubs (ICICI ~1,800 docs): adds **~45–90 min** GPU.
- **Memory / Disk:** Sparse CSR Tri-Graph + scoped anchor table + phrase vectors = **~300–900 MB RAM** on ICICI.
- **Query latency:** **5–25 ms** per typed PPR + shortest-path witness query.

#### How a Harness Uses It
- Calls `skeleton.query(task, max_hops=3)` → receives ranked target documents + **exact structured witness trails** (e.g., `["name change", "private limited"] → MCB/SOP/SR-NAM/ENT-PVT → cites → RBI/KYC/MD-2025`), plus explicit code dependency/caller closures (generalizing `joint_corpus_v0` to real repos!) and bitemporal status tags (`ACTIVE` vs `SUPERSEDED BY X`).
- Harness reads exact spans along the verified witness chains.

#### Strongest Prior Art and How It Differs
- **HippoRAG 2** (`arXiv:2502.14802`, Feb 2025), **LinearRAG** (ICLR 2026), **KET-RAG** (2025), **Zep / Graphiti** (`arXiv:2501.13956`, Jan 2025).
- **Differences:** Combines LinearRAG's zero-LLM relation-free Tri-Graph with code-AST extraction, bitemporal supersession edges (from Graphiti), and **LSR's scoped-alias rule** (soft alias edges instead of destructive global entity merging) + degree-capped IDF pruning (preventing `FAILURES.md` F-014–016's 8–80× PPR explosion).
- **Weakness:** Structurally **weak when relevant evidence shares NO entities, symbols, or rare phrases** (e.g., abstract compliance patterns like ICICI Q16/Q20/Q22, conceptual paraphrases in DolphinBench, or cross-domain narrative themes in Loong).

#### One-Day Kill Test (Benchmark Suite from `PLAN.md`)
- **Slice:** 3 local codebases (`ant-irys/ad_hoc` tasks with `gold_standard.md`) + ICICI Sections 3 & 5 (policy→RBI chains & supersession traps) + Loong `paper` citation tasks (50 tasks).
- **Controls:** BM25 + dense search; Design 2 (`SONAR-ATLAS`) without AST/NER typing.
- **Frozen Pass/Kill Rule:**
  - **PASS** if `SKELETON-KG` achieves **$\ge 90\%$ evidence recall** on codebase dependency/caller tasks and Loong paper citations, AND beats `SONAR-ATLAS` by **$\ge +10$ pp** on structured multi-hop chains;
  - **KILL as standalone primary** (demote to a plug-in structural bridge extractor inside Design 2!) if it loses by **$> 10$ pp** to `SONAR-ATLAS` on entity-less/paraphrased tasks (DolphinBench + ICICI Q16–22).

---

### Design 4: `LATENT-WALK` — Multi-Scale Spectral Diffusion + Asymmetric Directed Walk + Seen-Deflated Novelty Compass

#### Mechanism
Directly generalizes LSR's own spectral-recurrence lineage (`joint_corpus_v0` $z \leftarrow zT$ and `joint_prose_v1` $K, T$) by **fixing the two exact mathematical reasons they failed to scale** (full-rank requirement for integer counts, and $O(N^3)$ bilinear tensor):
1. **Multi-View Sparse Corpus Transition Operator:**
   - Over $M$ contextualized units, construct a normalized sparse multi-view Markov/transition operator:
     $$P = w_{\text{sem}} P_{\text{kNN}} + w_{\text{struct}} P_{\text{cite/AST}} + w_{\text{temp}} P_{\text{sup/seq}}$$
   - Split cleanly into a **symmetrized diffusion manifold** $P_{\text{sym}} = \frac{1}{2}(P_{\text{kNN}} + P_{\text{kNN}}^\top)$ (capturing multi-hop thematic/semantic proximity) and an **exact sparse asymmetric operator** $P_{\text{dir}}$ (preserving directed `cites`, `calls`, `supersedes`, `amends` without symmetrizing away direction!).
2. **Truncated Multi-Scale Spectral Diffusion + Exact Sparse Residual:**
   - Compute top-$r$ eigenpairs $(\Phi_r, \Lambda_r)$ of $P_{\text{sym}}$ ($r = 256\text{–}512$, via sparse randomized Lanczos / `scipy.sparse.linalg.eigsh` or CuPy on GPU).
   - **Key insight from `joint_corpus_v0`:** Low-rank spectral truncation smooths localized 1-edge needles (`rank 8` failed `482 FP / 960 FN` in `v0`). Therefore, `LATENT-WALK` uses **spectral diffusion $\Phi_r \Lambda_r^t \Phi_r^\top$ for multi-hop macro-basin flow ($t = 2, 4, 8$)** AND **exact sparse SpMV $P_{\text{dir}}^h s_0$ ($h = 1, 2, 3$) for sharp localized pointers** — combining global smooth navigation with zero-smoothing exact hops!
3. **Two First-Principles Exploration Operators for a Harness:**
   - **Indirect-Only Differential Filter ($\Delta_{\text{indirect}}$):**
     $$\Delta_{\text{indirect}}(q) = \underbrace{\bigl(\Phi_r \Lambda_r^{t} \Phi_r^\top s_0 + P_{\text{dir}}^2 s_0\bigr)}_{\text{multi-hop reachable mass}} - \alpha \underbrace{s_0}_{\text{1-hop direct search}}$$
     Explicitly surfaces the **hidden 2–4 hop basins** that direct similarity buries below rank 100!
   - **Seen-Deflated Orthogonal Novelty Walk (Solving Exhaustive Recall & Stopping):**
     Once the harness has read unit set $S_{\text{seen}}$, form the orthonormal basis $Q_{\text{seen}} = \text{orth}(\Phi_r[S_{\text{seen}}]^\top)$ in spectral diffusion coordinates, and project out what has already been covered:
     $$z_{\text{rem}} = (I - Q_{\text{seen}} Q_{\text{seen}}^\top)\, z_{\text{diffused}}(q).$$
     - If $\|z_{\text{rem}}\| / \|z_{\text{diffused}}\| < \epsilon_{\text{stop}}$: **quantified stopping certificate** (*"you have covered $>90\%$ of the relevant diffusion mass"*).
     - Otherwise, decoding $\Phi_r z_{\text{rem}}$ points the harness straight to the **most structurally distinct relevant region not yet read** — eliminating redundant reads and query loops!

#### Cost on This Laptop (RTX 5090 24 GB VRAM, 64 GB RAM)
- **Build time:** Base unit encoding (same as Design 2: 2–35 min) + sparse graph assembly (~2 min) + sparse Lanczos top-$r=256$ eigensolve on 380K nodes (~3–6 min on RTX 5090 / multi-core CPU).
- **Memory / Disk:** $\Phi_{256} \in \mathbb{R}^{380\text{K} \times 256}$ (`fp16`) = **195 MB** + sparse CSR $P_{\text{dir}}$ (~100 MB) + quantized embeddings (~300 MB) = **~600 MB RAM**.
- **Query latency:** **< 5–15 ms** for multi-scale diffusion + exact 3-hop sparse walk + Gram-Schmidt seen-deflation!

#### How a Harness Uses It
- Calls `walk.step(task, seen_doc_ids, horizon=3)` → gets back:
  1. `direct_top_k` ($h=0$);
  2. `indirect_bridges` ($\Delta_{\text{indirect}}$, guaranteed distinct from direct hits);
  3. `unexplored_frontier` (top unseen regions maximizing residual diffusion norm $\|z_{\text{rem}}\|$);
  4. `coverage_ratio = 1 - ||z_rem|| / ||z_diff||` (explicit progress/stopping gauge for exhaustive tasks like Loong & ICICI Q27–31!).

#### Strongest Prior Art and How It Differs
- **Diffusion Maps** (Coifman & Lafon, 2006), **HippoRAG 2 PPR** (`2502.14802`), **LSR `joint_corpus_v0`/`v1`**, **G-Retriever** (2024).
- **Differences:** (1) Unlike `v0`/`v1`, drops the unscalable exact-integer walk-count requirement and $O(r^3)$ tensor while fixing low-rank needle smoothing via the split $(P_{\text{sym}}\text{ spectral} + P_{\text{dir}}\text{ exact sparse})$; (2) Unlike HippoRAG 2 PPR (which returns one static ranked list and re-surfaces already-covered clusters), introduces **$\Delta_{\text{indirect}}$** and **spectral seen-deflation** with a numeric coverage ratio, turning the map into a stateful exploration compass.
- **Risk:** Diffusion eigenmodes can bleed across high-conductance hubs (generic boilerplate shared across all bank circulars or legal templates), requiring careful **mutual-kNN / IDF degree normalization** so generic hubs don't hijack $z_{\text{diffused}}$.

#### One-Day Kill Test (Benchmark Suite from `PLAN.md`)
- **Slice:** **Loong** (60 multi-doc tasks across `financial`, `legal`, `paper`, levels 2–4 where *every* doc is required) + **ICICI Section 6** (Q27–31 exhaustive synthesis) + **20 planted 3-hop chains**.
- **Controls:** Design 2 (`SONAR-ATLAS` with 1-hop bridge lookup only) + BM25/dense iterative RAG.
- **Frozen Pass/Kill Rule:**
  - **PASS** if `LATENT-WALK`'s $\Delta_{\text{indirect}}$ + seen-deflation lifts **full-set recall** (fraction of tasks recovering $\ge 90\%$ of required docs) by **$\ge +12$ percentage points** over 1-hop `SONAR-ATLAS` at equal read budget, AND its `coverage_ratio` correlates with true recall ($r \ge 0.6$).
  - **KILL** if 2-hop sparse propagation on Design 2 already captures $\ge 95\%$ of `LATENT-WALK`'s recall gain without needing the spectral eigensolve (simpler wins!).

---

### Design 5: `LATENT-ROUTER` — Corpus-Conditioned Multi-Aspect Query-to-Region Latent Router

#### Mechanism
Attacks the **single hardest failure mode that NO unsupervised corpus map can fully solve alone**: **zero-bridge deductive relevance** (BRIGHT benchmark; ICICI Q16–22 *"₹9.5L cash deposit → CTR aggregation + structuring + tipping-off"*; DolphinBench implicit prerequisite lookups), while also breaking **Weller et al.'s (2025) single-vector sign-rank wall** at **zero harness output-token cost**:
1. **Non-Parametric External Region Bank (Preserving Dynamic Corpus Attachment):**
   - Takes the built `ATLAS-v0` region prototypes $\{r_1, \dots, r_K\}$ ($K \approx 500\text{–}2{,}000$ meso-regions, each represented by its dense embedding + medoid tokens + facet signature) as an **external, swappable memory bank** — NOT memorized in weights (unlike DSI, so arbitrary changing corpora attach cleanly in seconds!).
2. **Multi-Aspect Latent Evidence-Need Projector ($L = 6\text{–}8$ Probes in One Pass):**
   - A small local model (`Qwen3-1.7B` or `ModernBERT-base` + lightweight cross-attention/projection head, trained offline with LoRA in **1–3 GPU-hours** on RTX 5090, staying well inside the `<= 8 GiB` VRAM and 4-GPU-hour discipline) takes the raw task $q$ (optionally plus the compressed top-level corpus domain summary) and in **one single forward pass** emits **$L = 8$ diverse, orthogonally-regularized latent probe vectors** $\{u_1(q), \dots, u_8(q)\}$ corresponding to distinct evidence roles:
     - *direct topic / target*, *governing rule / policy / law*, *exceptions / thresholds / edge cases*, *temporal updates / supersession*, *upstream/downstream dependencies*, *counter-evidence / red flags*.
   - **Why this breaks the sign-rank wall:** Scoring each region by $\max_{\ell \in 1..L} \langle u_\ell(q), r_j \rangle$ (a **learned multi-vector query over corpus regions**, analogous to MUVERA/ColBERT on the query side and Sutra's Lantern top-$K$ selector) increases effective expressivity by $L\times$ and enables **disjunctive / multi-aspect union recall** that no single query embedding can represent!
3. **Training Signal (Zero Leakage, Broad Generalization):**
   - **Offline general pre-training (reusable across unseen corpora):** Public reasoning-indirect retrieval datasets (BRIGHT-style / multi-hop QA / code-to-doc / policy-scenario → rule pairs synthesized via teacher trajectories on disjoint public docs, strictly disjoint from all 6 `PLAN.md` eval benchmarks!).
   - **Optional per-corpus self-supervised adaptation (5–15 min LoRA on a new corpus):** Automatically harvest corpus-internal `(symptom/child/earlier-version → cause/parent-rule/later-override)` pairs from citations, hyperlinks, AST call edges, and `supersedes` pairs inside the corpus itself — teaching the router the corpus's own domain idiom without seeing any test tasks!

#### Cost on This Laptop (RTX 5090 24 GB VRAM, 64 GB RAM)
- **One-time offline router training:** ~1–3 GPU-hours on RTX 5090 (`Qwen3-1.7B` LoRA, BF16, `< 8 GB` VRAM).
- **Per-corpus build:** Base `ATLAS-v0` build (5–35 min) + optional self-supervised adaptation (~5–15 min GPU; 0 min in zero-shot cross-corpus mode).
- **Memory / Disk:** Router weights (`~1.0–3.4 GB` Q4/BF16) + `ATLAS-v0` bank (`~0.8 GB`) = **~2–4 GB**.
- **Query latency:** **~20–50 ms** on RTX 5090 (1 forward pass, **0 generated output tokens**!).

#### How a Harness Uses It
- On Turn 1, the harness calls `router.docket(task)` → receives a **typed multi-aspect evidence docket** of 6–8 orthogonal region recommendations with calibrated scores (e.g., `[Procedure: Cash Deposit SOP, Compliance: CTR ₹10L Aggregation, Risk: Structuring & STR Tipping-Off, Authority: Branch Limits]`), **without the frontier harness spending 500–1,500 output tokens brainstorming sub-queries**.
- **Graceful degradation rule (from LSR `FAILURES.md`):** Router probes are ALWAYS fused via Reciprocal Rank Fusion (RRF) with `ATLAS-v0`'s deterministic geometric/bridge retrieval — a misrouted probe can cost precision slightly but **can never hide a deterministic hit**.

#### Strongest Prior Art and How It Differs
- **LatentRAG** (May 2026), **LEMUR** (ICML 2026), **MUVERA** (NeurIPS 2024/2025), **ReasonIR / BRIGHT CoT query expansion** (2024–2025), **DSI / Generative Retrieval** (2022–2025).
- **Differences:** Unlike DSI, routes over a **swappable non-parametric region bank** (works on fresh/mutating corpora); unlike BRIGHT CoT expansion, produces $L=8$ latent probes in **30 ms with zero output tokens**; unlike `LatentRAG` (which tightly couples the generator LLM to the retriever via end-to-end RL), `LATENT-ROUTER` is a **harness-agnostic local accelerator** pluggable behind any frontier agent (Claude, Codex, Gemini, local models).
- **Highest risk (why NOT to build this first!):** Generalization to unseen domains is unproven (cf. LSR `FAILURES.md` F-068/F-094: learned heads collapsing on fresh worlds!). Building a router before validating the underlying region bank and measuring how much recall the harness + `ATLAS-v0` *already* gets would confound map failures with router training bugs.

#### One-Day Kill Test (Benchmark Suite from `PLAN.md`, Run *After* `ATLAS-v0` Baseline Exists)
- **Slice:** Specifically the **zero-bridge failure residual** left behind by `ATLAS-v0`: ICICI Section 4 (Q16–22 compliance threshold judgement) + DolphinBench implicit-action tasks where `ATLAS-v0` missed $\ge 1$ load-bearing fact + held-out BRIGHT-style coding/doc tasks (`ant-irys/ad_hoc`).
- **Controls:** (a) Unaugmented `ATLAS-v0` + harness; (b) `ATLAS-v0` + explicit LLM CoT query expansion (matched compute/token comparison!).
- **Frozen Pass/Kill Rule:**
  - **PASS** if `LATENT-ROUTER` (trained strictly on disjoint corpora — zero benchmark overlap!) recovers **$\ge 40\%$ of `ATLAS-v0`'s zero-bridge misses** on held-out corpora AND cuts harness planning output tokens by **$\ge 30\%$** vs CoT-expansion control at equal or better recall.
  - **KILL** if zero-shot cross-corpus transfer improves recall by $< +5$ pp over simply showing the harness `ATLAS-v0`'s 2K-token top-level territory map (meaning the harness LLM's own reasoning over the top-level map already beats a small learned router!).

---

### 2.6 Side-by-Side Comparison Matrix of All Five Designs

| Dimension | 1. `CORPUS-SKETCH` | 2. `SONAR-ATLAS` *(Recommended Base)* | 3. `SKELETON-KG` | 4. `LATENT-WALK` | 5. `LATENT-ROUTER` |
|---|---|---|---|---|---|
| **Index-time LLM / SGD** | 0 LLM, 0 SGD | **0 LLM, 0 SGD** | 0 LLM (or 10% local hub) | 0 LLM, 0 SGD | 1–3 GPU-hr offline train |
| **Build Time (ICICI 18.3K docs, 255 MB)** | ~5 min | **~8 min (`nomic`) / ~40 min (`SONAR`)** | ~15–20 min | ~15–45 min | +5–15 min adapt |
| **Resident RAM (ICICI)** | ~370 MB | **~850 MB** | ~300–900 MB | ~600 MB | ~2–4 GB |
| **Zero-Shared-Words (Bridged)** | Weak (tree only) | **Strong (dual bridges)** | Strong if entity shared; weak if not | **Strong (multi-hop $\Delta_{\text{ind}}$)** | Strong |
| **Zero-Bridge Deductive (BRIGHT / Q16–22)** | Partial (top-level ToC) | **Partial (top-level ToC + harness)** | Weak | Weak | **Strongest (if generalizes)** |
| **Near-Duplicate Siblings (ICICI Q6–10)** | **Strong ($\Delta e_i$)** | **Strong ($\Delta e_i$)** | Moderate | Moderate | Strong |
| **Supersession / Conflicts (ICICI Q23–26)** | None | **Strong (forced alerts)** | **Strong (bitemporal)** | Strong (via $P_{\text{dir}}$) | Moderate |
| **Exhaustive Coverage (ICICI Q27–31, Loong)** | Good (counts) | **Strong (counts + seen-expand)** | Moderate | **Strongest (spectral $z_{\text{rem}}$)** | Partial |
| **Codebases / Exact Citations** | Weak | **Strong (via $E_{\text{struct}}$)** | **Strongest (AST+PPR)** | Strong (via $P_{\text{dir}}$) | Moderate |
| **Build & OOD Risk** | Very Low | **Low** | Moderate (NER noise) | Moderate (hub bleed) | **High (OOD collapse)** |

---

## 3. What to Build FIRST — And Why

### 3.1 The Unambiguous Pick: **`ATLAS-v0`** (Lean Design 2 Core + Exact-ID Bridges + 2-Step Seen-Deflated Sparse Walk)

We build **`ATLAS-v0`** first: the minimal, zero-LLM, zero-SGD whole-corpus topological atlas combining **Design 2's core four structures** (contextualized proposition regions with medoids + contrastive sibling residuals + latent cross-community bridges + asymmetric supersession/conflict alerts), **Design 3's cheapest high-ROI deterministic channel** (30-line regex/AST/high-IDF identifier bridges — zero brittle NER!), and **Design 4's simplest zero-eigensolve exploration operator** (exact 2-step sparse propagation separating direct vs indirect hits, plus seen-filtered frontier expansion).

**Why `ATLAS-v0` dominates every alternative as Build #1:**

1. **Why NOT Design 1 (`CORPUS-SKETCH`) first?**
   Building a pure tree takes ~half a day, and we *already know from first principles* that a tree cannot cross branches to connect an SOP to an RBI regulation or catch a later circular that withdraws an earlier one. Even worse, **`CORPUS-SKETCH` is literally a free ablation arm of `ATLAS-v0`** (just disable `E_bridge` and `E_dir`!). Building `ATLAS-v0` gives us *both* Design 1 and Design 2 in the exact same codebase and kill-test run.
2. **Why NOT Design 3 (`SKELETON-KG`) first?**
   Pure entity/symbol graphs require domain-tuned NER/entity resolution (high engineering friction) and fail silently on paraphrased or entity-less relevance (DolphinBench personal logs, ICICI compliance traps). Its highest-leverage 80/20 piece — deterministic regex/AST/rare-ID links (`RBI/...`, `Section 45ZA`, `import/def/call`, `supersedes`) — drops cleanly into `ATLAS-v0`'s $E_{\text{struct}}$ channel in < 100 lines of Python!
3. **Why NOT Design 4 (`LATENT-WALK`) first?**
   Full sparse Lanczos eigendecomposition and spectral hub-normalization add complexity before we know whether **exact 2-step sparse propagation** over `ATLAS-v0`'s dual-channel graph already saturates multi-hop recall. If Day-1 failure diagnosis shows 3+ hop chains or exhaustive coverage failures on Loong/ICICI Q27–31, `LATENT-WALK` plugs directly onto `ATLAS-v0`'s exact same sparse adjacency matrix $P$ with zero re-indexing!
4. **Why NOT Design 5 (`LATENT-ROUTER`) first?**
   Training a learned query router before validating the underlying corpus map violates every scientific discipline rule in Sutra and LSR: you cannot diagnose whether a failure came from a bad map, a bad harness, or an overfit router. Worse, **showing the harness `ATLAS-v0`'s compact 1.5K-token top-level territory map may already solve most zero-bridge tasks** using the frontier harness's existing reasoning — a hypothesis we MUST measure before spending GPU-hours training a router!

### 3.2 Concrete `ATLAS-v0` Build Specification (~400–500 Lines, Zero New Heavy Dependencies)

All components run cleanly on this laptop (RTX 5090 24 GB VRAM, 64 GB RAM) using **models already cached locally**:

1. **Module 1 — Content-Defined Contextual Segmenter (`segment.py`):**
   - Splits arbitrary text/markdown/code into content-defined units (~1–3 sentences / ~80–150 tokens for prose; AST functions/classes/blocks for code; individual dated turns/messages for chat logs like DolphinBench).
   - Prepends deterministic document provenance envelope: `[DOC: <id> | TITLE: <title> | DATE: <date> | STATUS: <status> | PATH/SECTION: <header>]`.
   - Emits exact immutable byte-span pointers `(doc_id, byte_start, byte_end, sha256_pin)` so every downstream answer reads verbatim text.

2. **Module 2 — Dual-Encoder A/B Embedder (`encode.py`):**
   - Runs the exact same pipeline under two local encoders to test the SONAR hypothesis directly:
     - **Arm A (Fast Permissive Baseline):** `nomic-ai/nomic-embed-text-v1.5` (`d = 768`, Apache-2.0, BF16, ~3,500 units/s on RTX 5090).
     - **Arm B (Role-Faithful Concept Space):** `mtmlt/sonar-nllb-200-1.3B` encoder only (`d = 1024`, BF16, measured ~175 sents/s on RTX 5090; evaluated first on DolphinBench 500K-tok persona in ~2.5 min and ICICI policy/rule slice in ~15–35 min).
   - Quantizes stored unit vectors to `int8` + float32 norms; builds a lightweight BM25 inverted index (`rank_bm25` / SQLite FTS5) in parallel.

3. **Module 3 — Whole-Corpus Topology, Bridges & Alert Builder (`build_atlas.py`):**
   - **GPU Mutual-kNN ($k = 15$)** via tiled PyTorch BF16 matrix multiplication (zero FAISS installation headaches; 380K × 380K tiled on RTX 5090 takes ~30–60 s in < 6 GB VRAM!).
   - **2-Level Leiden Community Detection** (`igraph`/`leidenalg`, ~20 s on 380K nodes) → Macro-Territories (~40–80) and Meso-Regions (~400–1,500).
   - **Verbatim Medoid + c-TF-IDF + Contrastive Sibling Builder:**
     - Region label = top-2 real medoid units + top-12 c-TF-IDF keywords + exact doc/unit count + date range.
     - Within each leaf region, compute residual vector $\Delta e_i = \text{norm}(e_i - \mu_c)$ and extract the top-5 terms/metadata distinguishing each doc from its cluster siblings.
   - **Dual-Channel Bridges:**
     - `E_sem`: cross-community edges $(u \in C_A, v \in C_B)$ where $\cos(e_u, e_v) \ge \tau_{\text{prop}}$ AND doc-centroid $\cos(\mu_{d(u)}, \mu_{d(v)}) \le \tau_{\text{doc}}$ (capped at top-5 per unit, IDF-damped to prevent hub flooding).
     - `E_struct`: exact high-IDF identifier postings (`2 <= df <= 25`) for regex-matched document codes/statutes/forms/URLs/paths, plus `tree-sitter` `import`/`call` links for codebases.
   - **Asymmetric Supersession & Conflict Alerts (`E_dir`):**
     - `E_sup`: directed edges from explicit withdrawal/amendment patterns + ref match or high-cosine newer-date match ($t_{\text{new}} > t_{\text{old}}$), plus metadata status banners when present.
     - `E_conf`: top cross-doc near-duplicate proposition pairs ($\cos > 0.80$, different active docs, capped at 50K pairs) scored in < 2 min on RTX 5090 by a small local NLI/contradiction classifier + numeric/negation mismatch filter (flagged as `TENSION` if contradiction probability $> 0.75$ or opposing modal/numeric commitment).

4. **Module 4 — 3-Tool Harness Adapter (`atlas_tool.py`):**
   - Exposes `atlas.orient(task)`, `atlas.expand(node_ids, seen_ids, edge_types)`, and `atlas.read_exact(span_ids)` with automatic supersession/conflict banner injection on every read and a live `coverage_meter` per active region.

### 3.3 Day-1 Execution Plan, Frozen Pass/Kill Gates, and Failure-to-Fix Decision Tree

**Day-1 Pilot Slice (fast, decisive, covers ALL 6 failure modes in < 4 hours wall time):**
1. **ICICI Full Corpus** (`18,270 docs`, `255.5 MB`, all **31 questions**) — tests near-duplicate siblings (Q6–10), zero-shared-word SOP→RBI chains (Q11–15), compliance judgement (Q16–22), supersession traps (Q23–26), and global synthesis (Q27–31).
2. **DolphinBench Alex Valdez** (`500K tokens`, first **50 stratified tests** with exact `load_bearing_facts`) — tests paraphrased personal memory, multi-session scatter, and temporal fact updates.
3. **1 Local Codebase from `ant-irys/ad_hoc`** (`gold_standard.md` tasks) + **20 Planted Zero-Shared-Word Multi-Hop Chains** over Loong/ICICI.

**Matched Baselines (same harness, same model, same read budget):**
- `Control 1`: Strong hybrid **BM25 + dense `nomic-embed` (RRF)** flat chunk search.
- `Control 2`: **Iterative RAG agent** (multi-turn search + read).
- `Ablation 1`: **`ATLAS-v0` with `E_bridge` & `E_dir` disabled** (= Design 1 `CORPUS-SKETCH`, testing causal value of bridges and override alerts).
- `Ablation 2`: **`nomic-embed-text-v1.5` vs `SONAR 1.3B`** on DolphinBench Alex (50 tests) + ICICI policy slice (isolating whether SONAR's role geometry lifts real harness recall).

**Frozen Day-1 Pass/Kill Gate:**
- **CLEAR PASS (scale to full 6-benchmark suite):**
  1. **Headline Recall:** $\ge 85\%$ labelled-evidence recall on ICICI 31 (with **4/4 = 100%** supersession traps caught on Q23–26 and **$\ge +15$ pp** over BM25+dense on ICICI Sec 3+5 + planted chains), AND **$\ge +10$ pp** `load_bearing_facts` recall over BM25+dense on DolphinBench Alex 50.
  2. **Map-Only Attribution:** At least **$\ge 50\%$** of the recall gain comes from evidence **missed by top-$K$ BM25+dense** (`found_only_through_map`).
  3. **Quality & Cost Floor:** Reference-free answer quality strictly beats BM25+dense and matches/beats iterative RAG while cutting harness **output tokens by $\ge 20\%$**.
- **DIAGNOSE & FIX DECISION TREE (for EVERY single missed evidence item on Day 1, per `PLAN.md` Step 4):**

| Measured Day-1 Miss Category | Root Cause Confirmed | Immediate Next Fix (Exact Upgrade) |
|---|---|---|
| **Type A:** Target doc was in the right region, but harness opened the wrong sibling (`IND-RES` instead of `ENT-PVT`) | Weak contrastive sibling signal or noisy cluster boundaries | Sharpen within-cluster residual re-ranking + explicit facet table in `orient` |
| **Type B:** Target doc was 2–4 hops away along valid edges, or exhaustive query stopped early (e.g., Loong / ICICI Q27–31) | 2-step greedy expansion missed deeper basin mass or lacked stopping signal | Upgrade propagation to **Design 4 (`LATENT-WALK`: spectral diffusion + $\Delta_{\text{indirect}}$ + spectral seen-deflation)** |
| **Type C:** Missing structural/entity link in codebases, legal citations, or noisy circular references | Regex/IDF bridge missed typed symbols or coreferent entities | Plug **Design 3 (`SKELETON-KG`: AST + scoped NER + typed witness PPR)** into `E_struct` |
| **Type D:** Zero corpus-internal bridge AND harness failed to guess the abstract rule territory (e.g., ICICI Q16–22 compliance thresholds) | Pure **BRIGHT / zero-bridge deductive gap** | Build **Design 5 (`LATENT-ROUTER`: multi-aspect latent probe projector)** over `ATLAS-v0`'s validated region bank |
| **Type E:** Evidence was retrieved into the harness's reads, yet the final answer was still wrong | **Harness synthesis / writer failure**, not a map recall failure | Separate retrieval score from harness score; fix evidence presentation/banners before touching the map |

---

### 3.4 Anti-Drift Check (Per `GOAL.md`) & Honest Limits

Answering all four required questions from `Latent-Space-Reasoning-rr/GOAL.md`:
1. **Task-level capability addressed:** Finding **all** load-bearing evidence across an arbitrary multi-million-token corpus — specifically indirect/zero-shared-word links, multi-hop chains, near-duplicate segment discriminators, temporal/regulatory overrides, and exhaustive sets — while letting a harness skip the irrelevant 95%.
2. **Observable proof of improvement:** Exact recall of labelled `load_bearing_facts` / required documents, explicitly split into **`found_by_search_too`** vs **`found_only_through_map`**, paired with reference-free answer quality, harness input/output tokens, and full local build compute.
3. **Strong controls it must beat under fair budget:** Identical harness and read budget equipped with (a) hybrid BM25 + dense RRF search and (b) iterative RAG, plus the bridges-off `CORPUS-SKETCH` ablation.
4. **What would falsify the idea:** If `ATLAS-v0` adds $< +5$ pp recall over BM25+dense on indirect/supersession/multi-session tasks, OR if its `orient`/`expand` tool traffic consumes more total tokens than iterative RAG without lifting recall, then a static unsupervised topological map is insufficient and we must diagnose whether the bottleneck is symbolic extraction (Design 3), multi-hop diffusion (Design 4), or learned reasoning-to-region routing (Design 5).

**Honest limits stated upfront:**
- **No magic compression of exact facts:** Storage scales linearly as $\Theta(M)$ (~0.7–2.5 GB for 55M tokens), not $O(1)$. This is an information-theoretic necessity, not a bug.
- **License boundary on SONAR:** `mtmlt/sonar-nllb-200-1.3B` is `CC-BY-NC-4.0`. If the Day-1 A/B shows SONAR beats `nomic-embed-text-v1.5` (Apache-2.0) on recall, any commercial/production version will need a permissively licensed proposition-role encoder.
- **Zero-bridge deductive ceiling:** An unsupervised corpus map exposes top-level domain territories so a strong harness can spot abstract rules, but cannot by itself replace deductive inference when zero lexical, entity, or proposition bridge exists in the corpus (explicitly reserved for Design 5 if Day-1 misses show Type D dominance).
- **Dynamic corpus mutation:** Content-defined chunking + write-once pinned shards localize edits, while global Leiden communities and cross-community bridge indexes require periodic background maintenance (incremental edge update + periodic re-clustering) on rapidly mutating corpora.
