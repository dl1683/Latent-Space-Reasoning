# Atlas lane: what we learned (distilled 2026-12-01; the detailed history is in git)

## What works
- **The whole-corpus latent atlas runs end to end.** It is persistent, versioned and hash-pinned, and maps are computed in latent space without reading document text. The harness asks for 3–4 phrasings, gets a map, searches, and answers with verified citations.
- **Answers have the shape of valuable answers.** About 3 in 4 atlas-arm answers score 7/10 or better, graded blind and reference-free.
- **When the map actually gets search budget, it helps.** On code tasks with surviving follow-up budget, atlas-then-search beat blind search 12–0–5, with +45% cited-evidence recall.
- **Late chunking raises reach on hard evidence.** Encoding a unit in its document's context lifts zero-overlap needs from 6 to 18 of 24 and ICICI authority needs from 4 to 11 of 16. Complete-set gains, though, were not significant.
- **A corpus-level exact-key join helps multi-hop.** On MuSiQue it took complete sets from 29 to 56 of 80. The "latent" contextual version only reproduced that exact join.

## What does not work, or is not shown
- **There is no general advantage over blind search yet.** Iteration 2 went 15–40–32; iteration 3 went 11–29–10 (9.28 against 9.36), and iteration 3 was a placebo because the map got only leftover search slots.
- **The latent layer is shallow.** Spherical k-means over frozen pretrained embeddings plus document envelopes. Review found a structural ceiling: this state cannot beat frozen dense retrieval.
- **These failed against their own controls:**
  - low-rank latent relation operators;
  - "sound" region-skip bounds;
  - residual-norm stopping;
  - off-the-shelf extractor latents (GLiNER and Relex last layer, equal to dense);
  - the zero-SGD soft-token reader (28/72 against dense 38/72). Its projector lost passage identity: the wrong witness scored higher than the true one on 58 of 96 regions.
- **Closed-form map scorers fitted on loop logs** gain on task folds but not on the folds with zero document overlap. Deploy only what beats shuffled and zero-parameter controls on leakage-free folds.
- **The weak spot is "which rule currently applies"** (withdrawn versus active) on ICICI. Work around it: flag it as *verify*.

## Design rules learned the hard way
- **Map FIRST, then the FULL search budget,** against blind search on the same budget. The writer must see the map. Charge map tokens separately.
- **No cloud model may read or write the map at serve time.** Render it locally from the latent state.
- **The next real step is co-evolution:** a learned latent state (preserving passage identity, learnable relation and authority structure, scalable memory) trained together with a small local reader. Use WSP for the initialisation, then SGD after clean reviews.
- **Grade answers blind and reference-free,** and spot-read the results. Do not block runs on judge-agreement statistics.

## Operational lessons
- **Freeze files hash exact bytes.** This lane sets `.gitattributes` to `* -text`, and frozen files must never be edited after freezing; write amendments instead.
- **A non-timing job holding the CPU-timing lock blocks every GPU launch.**
- **Rebasing with autostash while agents edit live files causes conflicts.** Resolve in favour of the live files.
- **Keep ONE checkout and ONE data folder** (`data_local/`, git-excluded). See /SCATTER_AUDIT.md.
