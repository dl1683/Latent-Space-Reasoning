# The coordinator's derivation: a Latent Corpus Field (Claude, 2026-12-01)

Written after reading DERIVE_opus.md (v1). It reconciles that derivation's recall argument with the owner's latent requirement.

## 1. The tension we have to resolve
Opus v1 argues, correctly, that a lossy GIST cannot guarantee recall. Summaries and centroids drop minority particulars (Sutra measured this at 0/18 and 0/58). Its fix is an exhaustive key inventory plus a typed graph. But that is a symbolic context map, which the owner rejects.

**The resolution: "latent" does not have to mean "lossy gist".** A latent state can be:
- **exact where it must be:** a sparse high-dimensional latent channel over hashed or learned keys behaves like a Bloom-filter inventory, but it is a VECTOR, and it composes with the rest of the state;
- **approximate where it may be:** a dense semantic channel.

Structure becomes OPERATORS on that latent space instead of tables over passage IDs. Queries become latent computations. Text appears only at readout.

## 2. The candidate: a Latent Corpus Field (LCF)

**The persistent state, all of it latent.**

1. **Z = [Z_dense ; Z_sparse]: one latent per evidence unit** (a sentence or turn), with source pointers.
   - Z_dense comes from a pretrained encoder. Probe P1 picks it, from bge, e5 or Qwen3-embedding, nomic, SONAR, or LM retrieval-head keys.
   - Z_sparse is a hashed or learned-sparse key channel: entities, IDs, numbers, dates and rare terms, alias-normalized. It is exact membership in vector form.
2. **A corpus metric M: a whole-corpus whitening or contrastive basis fitted on Z.** It removes common directions so DISTINCTIVE content dominates, the latent analogue of IDF. This is the first place where "the whole corpus jointly" changes every unit's representation.
3. **A relation operator T over the field, built jointly over the whole corpus.**
   - **Built from:** kNN diffusion in metric M; co-reference through shared sparse keys; cross-document succession and continuity; and LM attention-key affinity. T^k gives multi-hop reach.
   - **Stored as:** a low-rank latent operator plus a sparse residual, so it acts on latent VECTORS, not only on IDs. That supports "query latent → latent of what tends to be linked to it" for queries never seen before.
4. **Region codes: a multi-scale hierarchy.** Each region is a SUBSPACE plus a residual-norm bound, not a centroid.
   - This gives a SOUND upper bound on any unit's score inside the region.
   - So skipping is provably safe relative to the latent score: an over-approximation. That meets Opus's requirement inside the latent space.
5. **Conflict and supersession directions:** pairs that are close in M but differ in their sparse numeric or polarity keys. Version 2 adds an NLI-calibrated direction.

**A query is a latent computation.**
1. **Encode:** q0 = encode(task) in both channels, plus an optional need expansion by the harness, also encoded.
2. **Propagate:** r = sum_k alpha_k T^k q0, so relevance flows across bridges.
3. **Region pass:** compute the region bounds and prune only regions whose bound is below a threshold calibrated for recall near 1.
4. **Coverage as a latent subtraction.**
   - After the harness reads the units U, the residual need is q <- q - P_span(Z_U) q, in both channels, and next_to_read ranks by the residual.
   - The map therefore says what is NOT yet covered, as a vector. That gives a recall-driven stopping rule: stop when the residual norm falls below tau.
5. **Readout:** exact passages through source pointers. This is the only text.

**Revision:** add or remove units, then update incrementally:
- M, with a rank-one covariance update;
- T, with local edges plus a low-rank refresh;
- the region bounds.

Every change is versioned.

**Scaffolding, explicitly not the map:** the exact-text store used for readout, and the source-pointer table.

## 3. Why this could beat a per-chunk index: the falsifiable claims
- **The whole-corpus metric M:** weighting distinctive content raises recall over raw encoder cosine.
- **The operator T:** corpus-mediated evidence (multi-hop chains, aliases, supersession) becomes reachable. Ablating T must cost recall, the way V0 fell to 381/648 with recurrence off.
- **The sparse channel:** exact particulars are not lost. This answers the 0/18 result.
- **Residual coverage:** finding "everything" needs a stop signal that a search engine cannot give.
- **The head-key or semantic channel:** reaches evidence with zero lexical overlap. The prior LSR diagnostic scored 10/10, against BM25's 1/10.

## 4. Open design questions, settled by probes (D2)
- **P1, the space.** Which dense latent gives the best recall of labelled evidence: bge, e5 or Qwen3-embedding, nomic, SONAR, or Phi or Qwen retrieval-head keys pooled offline?
  - Split the result by channel: evidence that shares words with the query, against evidence with zero overlap.
  - Data: DolphinBench (fact to session), MuSiQue EVAL80, Loong and ICICI.
- **P2, the operators.**
  - Does M (whitening or contrastive) beat raw cosine?
  - Does T-propagation recover evidence that single-shot similarity misses, and which T components matter?
  - Is a low-rank T acting on vectors as good as a sparse T over IDs?
- **P3, sound latent skipping.** With subspace region bounds, what fraction of the corpus can be skipped at 100% (and 99%) labelled-evidence recall, compared with centroid and sphere bounds? This directly tests the claim that latent skipping loses recall.
- **P4, residual coverage.**
  - Does a residual-need stopping rule stop late enough that nothing is missed, and early enough to save reads?
  - Also measure the miss anatomy: Opus v1's N, C and S channels, with a simple dense retriever as the probe reference. It is a design instrument, not a baseline comparison.
- **P5, the sparse channel.** Does hashed or learned-sparse key recall match exact-inventory recall at a small false-positive rate?
- **P6, scale.** Build time, RAM and storage at ICICI scale (about 18K documents), and whether incremental updates are safe.

## 5. My uncertainty
- A low-rank T may lose specific links. P2 decides whether T must stay sparse, which would still be latent-indexed.
- Pooling head keys may destroy the positional signal (Opus's risk 1).
- Subspace bounds may not prune enough in high dimensions (P3).
- The residual stopping rule needs calibration for each corpus.
