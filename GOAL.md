# Goal

## End Goal

Build **one multimodal model that reasons in a persistent latent space over everything you have**, instead of searching blind and re-reading text from scratch on every query.

- Encode an entire changing corpus **once** into a persistent latent representation.
- Attach that memory as an **optional parameter of the same call** (the model reasons in latent space with or without memory).
- Reason, explore, connect, and update inside latent space without decoding to text at every step.
- Leave latent space only when exact verbatim details, citations, or external tools are needed.

The question flips from *"did I happen to search for the right words?"* to *"everything is already in—what matters, how does it fit together, what changed or conflicts, and what is missing?"*

## Immediate Focus: A Free-Flowing Latent Atlas

Before building the full standalone model, the immediate concrete target is a **Latent Atlas** that works with any agent harness:

1. **One whole-corpus latent snapshot (domain-agnostic):** An approximation—low-rank for global shape, higher-rank or multiscale where fine detail matters—of the **entire structure of the data at once**. No hardcoded domain schemas, regex parsers, fixed edge taxonomies, or rigid templates. It must adapt naturally to any input (code, regulatory docs, contracts, personal logs, research papers, and eventually multimodal data).
2. **Dumb, verified source pointers:** Exact raw files stay behind simple, domain-agnostic pointers `(source_id, span, hash)` so anything referenced can be opened verbatim when exact facts or citations are needed. *The Atlas orients; the source verifies.*
3. **Free-flowing local interaction with a harness:** A capable local reader (8B+ target; no tiny standalone reader) co-evolved with the latent state reads the snapshot directly (zero raw corpus text reads, zero cloud model calls reading or writing the map at serve time) and responds in free-form natural language plus pointers to whatever the harness asks, across as many turns or phrasings as needed.
4. **How we judge success:** Same harness, same search budget—**Blind Search** vs. **Atlas-then-Search**—graded blind and reference-free on grounded, expert-quality answers and whether the Atlas helps the harness find relevant evidence blind search misses (especially evidence sharing zero words with the query). Token savings are a bonus.
5. **Multimodal end-goal gate:** A text-only result validates only the text Atlas milestone. The full goal requires one shared latent state and capable reader to answer held-out questions that combine image, audio, and video information not recoverable from captions or transcripts alone, then verify exact frame or time-span pointers against the raw media.
6. **First decision gate (text-only milestone):** Build one corpus snapshot before the test questions are revealed and reuse it across held-out questions. With the same capable 8B+ reader and harness, compare jointly composed state against matched independent source embeddings with query-time fusion, cached and uncached memory baselines, and blind-search/full-text controls. Score each latent-only answer before opening sources, then score verified answers separately. For stateful reasoning, save and reload `W_t` in a fresh process without prior transcript text; compare with reset-state and matched transcript controls, requiring dependent later answers to change and unrelated answers to remain stable. Pointer-ranking gains alone do not pass this gate.

## Operating Rules

- **Keep it simple and unified:** One clean architecture in one folder. No side subprojects, no speculative frameworks, no multi-thousand-line spec/counterexample bloat.
- **No cloud model at serve time for the Atlas:** The Atlas snapshot and its reader run locally. Cloud models may be used only as offline teachers or for authorized public grading.
- **Honest science:** Every change states the capability it targets, the simplest control it must beat (blind search / dense / BM25), and what would falsify it. Never mistake approximation, similarity, or metadata for proof of truth or completeness.
- **Hardware and custody discipline:** Keep private data (`data_local/`, `internal/`, `assets/`, sealed evaluators) out of Git. Respect laptop thermal/RAM safety on GPU runs. Small fast pilots may bound questions or corpus size, but must use the capable target reader; results from tiny models do not validate the target system.
