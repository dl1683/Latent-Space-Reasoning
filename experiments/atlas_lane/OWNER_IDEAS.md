# Owner ideas: design inputs every derivation, probe and design review must consider

## 2026-12-01: cheap open-weight extractors and decision models to build the latent world, and to read it

1. **Building relations from raw text, with no hand-written parser: GLiNER-family models.** This answers the open question of where relations come from when no parser exists.
   - **Models:** GLiNER (zero-shot named-entity recognition), GLiREL (zero-shot relation classification, NAACL 2025, arXiv 2501.03172), and GLiNER-Relex (joint entity and relation extraction, arXiv 2605.10108).
   - **Why they fit:** they are cheap encoders that run fast on a GPU over a whole corpus.
   - **Latent-rule reading:** use their entity-span and relation EMBEDDINGS as the latent relation operator and as the sparse key channel. Do not use their string labels as a symbolic graph.
2. **Open-weight decision models such as Laya** (ConvAI Innovations, September 2026, Apache 2.0; ModernBERT-large 421M, 512 context; a multilingual 322M and a typed-decisions 421M variant with 1k context).
   - **What they do:** return calibrated probabilities for typed choices in about 33 ms each.
   - **The owner's idea:** use one as the fast "should I evaluate this?" decider over the map. Ideally the decider ingests the latent index itself and decides which regions or units a task needs.
   - **Caveat on its own model card:** "a fast base to specialise, not a zero-shot decision engine". Its context is 512–1k tokens, so a whole index cannot fit as text. The latent-native version would need the index in as soft tokens (xRAG-style projected embeddings), which needs training and is GATED.
   - **A calibrated decider** might also give recall-safe skipping, via conformal thresholds over region decisions.
