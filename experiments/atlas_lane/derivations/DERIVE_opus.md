# DERIVE_opus — the simplest USEFUL whole-corpus map (atlas lane, design sprint)

Author: Opus 5.5 (independent derivation, 2026-12-01). No code was edited and nothing was run. The numbers below come from cited reports or are labelled as estimates.

**Short answer.** A map that guarantees recall cannot be a compressed summary of the corpus, because summaries lose exactly the minority particulars that recall depends on. It has to be a **recall-safe cover**: every region carries an exhaustive inventory of normalized keys, so skipping a region is provably safe. On top of that, it needs a **sparse corpus relation graph**, the bridges, which is the only information a per-chunk index cannot hold. Third, it needs a **table of contents** that grounds the harness's need-expansion in the vocabulary the corpus actually uses. Build that first (design A+B below), with a miss-anatomy instrument. Then add the one latent signal with measured beyond-lexical power, LM retrieval-head keys (design C), as soon as the instrument shows that the misses which remain are semantic rather than bridge or vocabulary misses.

---

## 0. Evidence this derivation stands on (and what it rules out)

| Source | Measured | Consequence for the map |
|---|---|---|
| Sutra exp_c / F2 hybrid memory (`moonshot-sutra/astra/aof2/experiments/f2_hybrid_memory/REPORT.md`) | Fast-weight gist memories recalled **0/18** planted facts in every cell (0/216 pooled); exact rows were required | The map cannot *hold* particulars. It holds pointers, and the harness reads exact text |
| Sutra F2 evidence custody (`.../f2_evidence_custody/REPORT.md`) | **0/58** zero-coverage instances recovered the fact with any approximate addition; **20/20** fully retained instances succeed | If the exact span is not read, nothing approximate rescues the answer. **Recall of exact spans is the bottleneck**, so recall is the right headline metric |
| Sutra AOF relevance reads (`astra/aof/ARCHITECTURE_OF_THE_FUTURE.md`) | Relevance-selected exact reads match full memory (2/10 vs 2/10) at flat cost to 32k | If the selected set is complete, reading only it loses nothing. This supports the owner's whole bet |
| Sutra F3 SONAR (`.../f3_pretrained_codec/REPORT.md`) | Round trip at 0.95–0.97 fidelity with 7/8 crossed roles. **Linear dynamics in SONAR space 0/30**; shrunk-norm vectors decode to garbage | SONAR is a faithful *codec*, not a proven *relevance* space. Decoded centroids are risky (norm shrinkage), so use medoids |
| LSR MuSiQue EVAL80 (`docs/RESULTS.md` §Local measurements) | Complete support sets: flat BM25/dense/fusion **16/31/26** of 80; equal-access title walk **41/47/45** | Corpus bridges are the largest measured recall lever in this repo. It still missed a support on 33/80 questions |
| LSR sphere hierarchy | Opened **all 1,814 rows** per query, so it did not prune | Bounding volumes in embedding space do not prune in high dimensions. **What is different here:** design A bounds with *discrete key inventories* (zone maps or Bloom filters), not spheres |
| LSR Phi-3.5 attention diagnostic | Target-block recall@3 **28/30** attention vs BM25 **21/30** vs MiniLM **8/30**. On the zero-content-word-overlap tier: **10/10 vs 1/10 vs 5/10** | This is the only measured signal in either repo that finds evidence *without shared words*. It motivates design C. Caveat: n=30, one template family, no causal answer path |
| LSR CPU cue-index smoke | Cue index 66.7% vs BM25 70.8% cited-document recall | A key index used as a *ranker* does not beat BM25. In design A, inventories are for **skipping and coverage accounting**, not for ranking |
| joint_corpus_v0 / joint_prose_v1 | Exact whole-corpus relation operator: 648/648 walk sets. The factors take **more bytes than the sparse graph**, and a random full-rank basis matches the trained one (256/256) | Whole-corpus *relations* are representable and useful to a harness. At this stage, factorizing them buys nothing, so keep the graph sparse and exact |

**Prior art (web, checked 2026-12-01):**
- **HippoRAG 2** (Gutiérrez et al., arXiv 2502.14802, 2025) uses LLM OpenIE, a passage-plus-phrase graph and Personalized PageRank. It is the strongest published multi-hop recall: Recall@5 MuSiQue 74.7, 2Wiki 90.4, HotpotQA 96.3 with Llama-3.3-70B, against RAPTOR's 57.8, 66.2 and 86.9 (as reprinted in [arXiv 2610.35412](https://arxiv.org/pdf/2610.35412)).
- **RAPTOR** (Sarthi et al., 2024) builds a recursive summary tree. Independent reports say it degrades from summary noise, and with a reranker it underperforms plain DPR on 5 of 6 datasets ([Hierarchical Abstract Tree, arXiv 2605.00529](https://arxiv.org/pdf/2605.00529)).
- **GraphRAG and LazyGraphRAG** (Microsoft, [blog](https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/)) use LLM community summaries. LazyGraphRAG defers summarization to query time, with indexing at about 0.1% of GraphRAG's cost.
- **LightRAG** reports entity and topic recognition errors that hurt it on multi-hop ([ArchRAG, arXiv 2502.09891](https://arxiv.org/pdf/2502.09891)).
- **GraphRAG-Bench** ([arXiv 2506.05690](https://arxiv.org/pdf/2506.05690), ICLR 2026) studies when graphs help at all.
- **Embedding limits:** Weller, Boratko, Naim and Lee, "On the Theoretical Limitations of Embedding-Based Retrieval" ([arXiv 2508.21038](https://arxiv.org/abs/2508.21038), ICLR 2026), show that the dimension d bounds the number of realizable top-k sets, and build the LIMIT benchmark. The critique in [arXiv 2603.29519](https://arxiv.org/html/2603.29519) notes that sign-rank alone does not explain LIMIT.
- **Attention as retriever:** QRHead (Zhang et al., EMNLP 2025, [arXiv 2506.09944](https://arxiv.org/abs/2506.09944)) selects query-focused retrieval heads with a handful of examples and beats dense retrievers on LongMemEval and CLIPPER. Follow-ups are Re³Rank ([2611.02550](https://arxiv.org/pdf/2611.02550)) and [2602.12192](https://arxiv.org/pdf/2602.12192).
- **Agents:** SAGE ([arXiv 2602.05975](https://arxiv.org/abs/2602.05975), 2026) reports that with deep-research agents **BM25 beats LLM-based retrievers by about 30%**, and that *corpus-side* metadata or keyword augmentation helps. So the baseline here must be a strong lexical agent, and query-agnostic corpus-side enrichment is a validated direction.
- **Older relevant work:** Differentiable Search Index (Tay et al., 2022; corpus in weights), corpus-graph adaptive reranking (GAR, MacAvaney et al., 2022), and database zone maps and Bloom-filter page skipping (the classical exact-skip mechanism).

I could not read the full synthesis of the curated Sutra board (42f4aec6) because it is about 95 KB; I grepped it for retrieval, relevance, custody and gist entries. Its SONAR entries (e1214–e1218) agree with the F3 report as summarized above.

---

## 1. What a corpus map must encode

### 1.1 The relevance decomposition

Let the corpus be evidence units u (sentences or turns, grouped into documents and sessions), and let a task be q. The harness has to read R(q) = {u : u bears on q}. A unit is relevant through one of four channels:

1. **Direct (D):** u shares words or close meaning with q. BM25 and dense search already handle this. A map adds nothing here except a cheaper skip.
2. **Need-mediated (N):** q *implies* evidence needs n₁…n_k, and u matches a need but not q. Example: "prepare a defense" implies the needs alibi, prior statements, timeline and witness credibility. This requires *world or task knowledge*. The harness LLM has it, but it expands into *its own* words, not the corpus's.
3. **Corpus-mediated (C):** u is relevant because the *corpus* links it to something relevant: an alias of the same entity, a later document that supersedes an earlier one, a step in a multi-hop chain, a contradiction, or a follow-up session. This is a property of the corpus. It is computable **before the question is known**, and it is exactly the information a per-chunk index throws away.
4. **Latent-semantic (S):** u matches a need in meaning with no shared surface form and no corpus link: paraphrase, implication, a domain synonym.

The map's unique job is channel **C**, plus making **N** land, plus a sound **skip**. Channel S is where a learned or latent encoder has to earn its place.

### 1.2 Skipping must be an over-approximation, not a gist

A harness may skip region r only if, for every unit u in r, relevant(q,u) implies match(q, desc(r)).

- A *summary* (RAPTOR, GraphRAG community reports, SONAR centroids) is a lossy average. It drops minority particulars, which is the 0/18 gist result again. So skipping on summaries silently loses recall, and the loss can't be detected from inside.
- A zero-false-negative skip is possible only relative to a declared **key language L**: normalized entities, identifiers, dates, numbers, concept IDs and document types. Each region then stores the *exhaustive* set keys(r). This is what database zone maps do, and why they prune when bounding spheres don't. The sphere-hierarchy failure in this repo is the embedding-space version of the wrong choice.
- **Size bound:** a Bloom filter with false-positive rate ε costs about 1.44·log₂(1/ε) bits per (region, key) pair. Estimate for one DolphinBench persona (about 500K tokens): assume about 200K distinct (unit, key) pairs, which is an estimate and not yet measured. At ε=1% that is about 240 KB, so the skip layer costs almost nothing.
- **The consequence that matters:** with an exhaustive inventory, *every* recall loss from skipping is a failure to express the need in L, which is a vocabulary failure (channels N and S). The design pushes all the risk into one measurable place.

### 1.3 Information-theoretic limits: one map versus per-chunk embeddings

- **Arbitrary queries cannot be compressed.** If the query space is open, a map that decides relevance exactly for every query must preserve every distinction any query could draw, which in the worst case is the text itself. So a map that promises "directs to everything relevant" **cannot be a compression of meaning**. It has to be a **router whose errors are false positives, paid in reads, never false negatives paid in recall**. The trade-off is map bits against read budget, not map bits against recall.
- **Per-chunk single vectors have a combinatorial ceiling.** Weller et al. show that a d-dimensional dot-product space realizes only a bounded family of top-k sets. More fundamentally for this task, corpus-mediated relevance is a *two-unit* function, r(q,u) = maxᵥ s(q,v)·A(v,u). A per-chunk embedding of u can represent it only by absorbing the content of every v linked to u. For a high-degree bridge that averages away, and it cannot express chains (A²). Something has to store A explicitly. A is sparse (nnz ≈ the number of rare-key co-occurrences), so it is cheap. **A is the information content of "whole-corpus" that no per-chunk index has.**
- **Coverage is also only available from a map.** A search engine cannot say what you *haven't* seen. A cover can: "regions r₇, r₁₂ and r₃₀ contain key K and you have read none of them." That gives the harness a **stopping criterion for recall**, which is the main source of the owner's output-token bonus (fewer re-plan, re-search and summarize cycles).

So the map must encode four things: **(i)** a hierarchical cover with exhaustive key inventories, for skipping and coverage; **(ii)** a sparse typed relation graph A, for channel C; **(iii)** a corpus vocabulary or table of contents, so the harness's need-expansion lands on keys that exist (channel N); **(iv)** pointers to exact spans. Gist, if present at all, is a *label* for humans and harnesses and is never used to decide a skip.

---

## 2. Candidate designs, simplest first

Shared harness benchmark for every kill test: the PLAN.md suite, development splits only.
- DolphinBench `load_bearing_facts` mapped to source sessions.
- ICICI questions naming the required documents, including supersession traps.
- Loong pooled into one corpus of about 1,340 documents, with each question's document set as the labels.
- MuSiQue EVAL80, already wired in this repo.

**Metric:** Recall@B, the fraction of labelled evidence units that the harness actually *reads*, under a fixed budget B (for example 40K input tokens or 30 unit reads). Each found unit is tagged as **found by strong search too** or **map-only**. Input and output tokens are counted separately, along with build compute.

**Baselines,** with the same harness, model and budget:
- (b1) BM25 plus a dense hybrid, using bge-m3 or e5 with reciprocal rank fusion;
- (b2) an iterative RAG agent, three search rounds with query rewriting.

**The miss-anatomy instrument (all designs).** Every labelled unit that b2 misses is classified automatically:
- **N-miss:** it contains a key that a need-expanded query would name. Need-expansion means asking a strong LLM, once, offline, which kinds of evidence would bear on the task, and mapping its terms to L. This is a diagnostic only.
- **C-miss:** it is reachable within two hops in A from a unit that b2 did find.
- **S-miss:** neither of the above.

This costs about half a day, and it decides which design deserves the next week.

### A. Inventory atlas: a recall-safe cover plus a table of contents

**Mechanism:**
- **Key extraction, CPU, no LLM:** spaCy NER and noun chunks, regexes for identifiers, dates, amounts and section numbers, and document metadata.
- **Alias normalization:** cluster surface forms with a small encoder (bge-small) plus string rules, giving concept IDs.
- **The cover:** a region tree from clustering document or session embeddings, roughly 30–100 leaves per tier. Each node stores a Bloom filter or bitmap of its keys, key counts, time span, document types and a **medoid sentence** as its label. The label is a real sentence, so no centroid decoding is needed, because of the SONAR norm-shrink lesson.

**Harness tools:**
- `atlas_overview(depth)` returns the tree with labels, sizes, top distinctive keys and key *types* present.
- `atlas_probe(keys|concepts)` returns the exact set of regions and units containing them.
- `atlas_expand(region)` opens a region.
- `atlas_coverage()` returns the regions that are *unread* and still contain any key the harness has probed.

**How the harness uses it:** read the overview, which shows the corpus's own vocabulary, *then* expand the task into needs using that vocabulary. Probe, read, exclude whole regions with no probed key, and stop when coverage is empty.

**Cost:**
- extraction at about 5–10K tokens/s/thread: one DolphinBench persona in about 1–2 minutes on 4 threads, and ICICI (estimated 30–60M tokens) in about 1–3 hours CPU;
- alias clustering takes minutes on the GPU;
- RAM under 8 GB, map under 1% of corpus bytes.

**Prior art and the difference:**
- *RAPTOR and GraphRAG* summarize. A *bounds*, and its skips cannot lose an expressible need.
- *SAGE* corpus-side enrichment is per-document. A is a whole-corpus cover with coverage accounting.
- *Zone maps* are the classical mechanism, so this is not novel as a mechanism. What is new is using one as an agent's recall instrument.

**One-day kill test.** Run b2 against b2 with atlas tools on DolphinBench (3 personas, development tasks) and ICICI. Kill if:
- Recall@B gains less than 3 points over b2, **and** the N-miss fraction recovered is under 25%; or
- safe-skip (the fraction of corpus bytes excluded, minus any labelled unit inside an excluded region) is under 50% at 0 lost labels.

Also report how many units were lost to "need not expressible in L". That is the S residue.

### B. Bridge skeleton: a sparse typed relation graph plus closure

**Mechanism:** over A's inventories, build A = typed edges between units:
- **co-mention** of a *rare* concept, with document frequency between 2 and K;
- **alias** (same concept ID, different surface form);
- **succession** (same entity and slot, later date, the same document family; this is supersession, which matters for ICICI);
- **reference** (an explicit citation or ID mention, as in Loong papers and ICICI circulars);
- **conversation continuity** (the same thread or topic across DolphinBench sessions).

**Query:** seed with the units b1 finds, run Personalized PageRank or bounded typed walks (k ≤ 2), and return the ranked units *with the edge path that explains why*. Contradiction edges are left out of v0: an NLI pass over same-slot pairs costs GPU hours and is a v1 item.

**Harness tool:** `atlas_neighbors(unit_or_concept, types, hops)`. It also feeds `atlas_coverage()`, the "frontier": units reachable from what was read and not yet read.

**Cost:** graph build takes minutes on CPU after A's extraction. PPR on a sparse graph with about 10⁶ edges takes milliseconds per query. Edges stay exact; joint_corpus_v0 showed that factorization only adds bytes.

**Prior art and the difference:**
- *HippoRAG 2* is the closest. It uses LLM OpenIE, which costs a lot of tokens per corpus, has untyped synonym edges, and has no supersession or coverage. B is LLM-free at build, typed (succession is first-class) and harness-facing.
- *GAR* uses similarity edges, not key edges.
- The LSR title walk is a special case of B (title keys only). It reached 41–47/80 against flat 16–31/80, which is the measured lower bound on B's value.

**One-day kill test:** the same suite plus MuSiQue EVAL80 (the comparison with the title walk) and pooled Loong (reference edges). Kill if:
- the gain in complete support sets over the title-walk control is under 5 of 80 on MuSiQue; **and**
- Recall@B gains under 3 points over b2 on DolphinBench and ICICI; **or**
- the C-miss fraction of b2's misses is under 15%, which would mean bridges are not what is missing.

### C. Head-key relevance field: latent, the beyond-lexical channel

**Mechanism:**
- Select 4–8 query-focused retrieval heads in a small LM (Phi-3.5-mini or Qwen3-1.7B) on about 30 development examples, following QRHead.
- Prefill the corpus *once*, in windows of about 4K tokens with a corpus-ToC prefix so that the keys see global context, and store **pooled pre-RoPE keys** of those heads per sentence: mean and max of the keys, fp16 or int8.
- At query time, run the task, or each need, through the same heads, score against the store with a FAISS inner product, and aggregate per unit.

This is "ingest the whole corpus once" in latent form. It is the only signal measured in this repo at 10/10 on zero-word-overlap targets.

**Harness tool:** `atlas_semantic(need_text)` returns units and regions. Its hits also become extra seeds for B.

**Cost:**
- prefill at about 20–40K tokens/s on the 5090 (estimate): a persona in under a minute, ICICI in roughly 0.5–1 GPU-hour, through gpu_queue;
- store: 6 heads × 96 dims × 2 bytes per sentence. For an estimated 2M ICICI sentences that is about 2.3 GB, and about 30 MB per persona.

**Risks, named in advance:**
- **(1) Position.** RoPE scores depend on relative position. Stripping rotation, or pooling, may destroy the head's behaviour. The fallback is NoPE layers (Granite-4.0-h has NoPE attention layers) or scoring at a fixed synthetic offset.
- **(2) Small-sample evidence.** The prior 28/30 came from n=30 within a single template family.
- **(3) Pooling.** Pooling to sentences may wash out the signal.

**Prior art and the difference:** QRHead, ICR and Re³Rank score passages that are *in context*, at the scale of a long-context window. C turns those heads into an **offline, corpus-scale index** and composes it with A and B. As far as I found, nobody has qualified that at 10⁶ sentences.

**One-day kill test:** first, a parity check, comparing pooled offline keys against in-context attention scores on the 30-item Phi diagnostic. Kill if recall@3 falls below 24/30. Then run S-misses only, the units b2 *and* A+B miss. Kill if C recovers under 20% of them within a budget of 10 extra reads, or if it does not beat dense (bge-m3) on the S-miss set.

### D. SONAR concept atlas

**Mechanism:**
- SONAR-encode every sentence (1024 dimensions).
- Build a cross-document kNN graph: bridges are neighbours in *different* documents above a threshold.
- Themes are clusters, and conflict candidates are close pairs with different numbers or polarity.
- Region labels are medoids. Decoding through SONAR is optional and only usable for medoids.

**Harness tool:** the same overview, neighbours and probe surface as A and B, with similarity edges.

**Cost:** encoding an estimated 2M sentences takes about 15–40 minutes on the GPU; storage is about 4 GB fp16; the FAISS kNN graph takes minutes.

**An honest assessment:** Sutra measured SONAR's *codec* fidelity, not its *retrieval* quality. SONAR is not retrieval-trained and will probably lose to bge or e5 as a direct ranker, and its decodability adds little when medoid labels are free. Its distinctive value is the downstream LSR goal: a decodable, language-agnostic latent in which later *latent reasoning* over the map could be done. That justifies it as the **substrate for v2**, not the first build.

**Prior art:** GAR corpus graphs and dense kNN graphs. LCM (arXiv 2412.08821) uses SONAR for generation, not for corpus maps.

**One-day kill test:** cross-document SONAR kNN edges against B's key edges, at equal edge budget, on C-miss recovery, and SONAR against bge-m3 as seed retriever. Kill SONAR as the primary map space if it loses both comparisons. Keep it only as the decoding codec.

### E. Learned query-to-region router (DSI-style corpus fingerprint)

**Mechanism:** generate about 5–10 synthetic needs per region with a local LLM (doc2query), then train a small router that maps need text to region IDs. This is the "corpus in the weights" variant.

**Cost:** generation for ICICI's 18K documents takes several GPU-hours with a 7B model, plus training. That is SGD, and it needs whatever training gate LSR applies.

**Prior art:** DSI and NCI, which are known to struggle with corpus growth, forgetting and recall at scale.

**One-day kill test:** compare the router's recall of regions holding the labelled evidence at 5 regions against A's probe plus overview, on DolphinBench. Kill if it does not beat A by at least 5 points.

**Verdict:** it is the most "latent" design, but the most expensive and least recall-safe, because errors are silent false negatives. It is a refinement for later, once A to C define the region vocabulary and supply hard negatives.

---

## 3. Pick: build A+B first, as one artifact, with the miss-anatomy instrument; C is the first latent upgrade

**Why A+B first:**
1. **It attacks recall where it is measurably lost.**
   - Bridges are the largest recall lever on record here: MuSiQue complete sets went from 16–31 to 41–47 of 80.
   - Inventory skipping is the only recall-*safe* way to "skip the irrelevant". Summaries are not; the 0/18 and 0/58 results show what they lose.
2. **It is the smallest thing that can fail the central bet.** It needs one CPU day, no LLM at build, and no training. If a recall-safe cover plus exact bridges plus a ToC cannot beat an iterative RAG agent's Recall@B, the whole "map" premise is in trouble, and we learn that before spending GPU hours on latents.
3. **It makes the next step evidence-driven.** The miss-anatomy instrument splits the residual misses into N, C and S. If S dominates, C (head keys) is the funded next step. Its prior evidence (10/10 zero-overlap) is exactly about S. If N dominates, the ToC and need-expansion protocol is the lever. If C dominates, deepen B (contradiction edges, longer typed chains).
4. **It is the harness interface the latent versions will plug into.** C, D and E all reuse A and B's tools (`overview`, `probe`, `neighbors`, `coverage`, plus `semantic`). The latent work then improves one channel inside a working loop instead of becoming a measurement apparatus with no artifact (the 2.7 rule).

**What would falsify the pick:**
- A+B's map-only recall is under 3 points over b2 on DolphinBench and ICICI, **and** the coverage stopping rule saves under 20% of harness output tokens.
- In that case the map is only a retrieval nicety. Then go straight to C on the S-miss set, because a whole-corpus map has to earn its keep in meaning, not keys.

**Anti-drift note (GOAL.md):** graph edges and inventories are not progress by themselves. The headline is labelled-evidence recall at an equal budget against b2, the split "found by strong search too" against "map only", and then the graded answer quality of the downstream harness. Report build compute and every token.

**Suggested day plan:**
1. Morning: extraction, the cover and the ToC on one DolphinBench persona plus ICICI, and freeze the protocol hash.
2. Midday: run b1 and b2 and the miss anatomy.
3. Afternoon: run A+B and the kill decisions.
4. Next: run the C parity check on the 30-item Phi diagnostic, through gpu_queue, in parallel with A+B.

---

## Summary

- **Verdict:** a useful whole-corpus map must be a recall-safe router, not a compressor. It needs:
  1. exhaustive key inventories on a region cover, so skipping is safe and coverage can be checked;
  2. a sparse typed bridge graph, the whole-corpus information no per-chunk embedding can hold;
  3. a corpus table of contents, so the harness's need-expansion uses the words the corpus contains;
  4. exact pointers.

  Build **A+B (inventory atlas plus bridge skeleton)** first, with a miss-anatomy instrument. Add **C (offline retrieval-head keys)** as the first latent channel. **D (SONAR)** is the v2 substrate, and **E (a trained router)** comes later.
- **Key numbers relied on:**
  - bridges: MuSiQue complete sets 41–47/80 against flat 16–31/80;
  - beyond-lexical: attention heads 10/10 against BM25 1/10 against MiniLM 5/10 on zero-overlap targets (n=10, one template family);
  - particulars: gist memory 0/18 and approximate rescue 0/58;
  - SONAR: codec 0.97 fidelity, but 0/30 dynamics;
  - external: HippoRAG 2 Recall@5 MuSiQue 74.7 against RAPTOR 57.8, and BM25 beats LLM retrievers by about 30% in agents (SAGE).
- **Files written:** this file only. No experiments were run, so there is no BOARD_CANDIDATES.json. No code was edited, and nothing was committed.
- **Next step:** freeze the A+B kill protocol and the miss-anatomy classifier on development splits, then run them against b1 and b2 on DolphinBench and ICICI within one CPU day. Run the head-key parity check for C on the GPU in parallel.
