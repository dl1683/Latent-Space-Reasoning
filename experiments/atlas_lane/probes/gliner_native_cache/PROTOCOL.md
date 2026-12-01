# GLiNER native span-cache qualification

## Question and scope

Can the pinned GLiNER bi-encoder produce complete contextual span states once, then answer several entity-type schemas by encoding only the labels and scoring them against retained spans? This qualifies a reusable extraction component for a joint-corpus index. It does not test cross-document identity resolution, relation extraction, multi-hop reasoning, answer accuracy, or a latent-world advantage.

The run is inference-only. It uses a small synthetic two-source context plus a within-limit tail canary. Model files and raw inputs stay outside the repository; `result.json` stores hashes, lengths, tensor checks, timings, memory, and predicted spans only. No model training, held evaluation, or private corpus is used.

## Frozen setup

- Checkpoint: `knowledgator/gliner-bi-edge-v2.0`, revision `3a401e4902d93df04971c795fb1f42f37801aced`, local-only load.
- Text backbone and labels tokenizer are the exact local checkpoint dependencies. The runner records loaded tokenizer and backbone limits, checkpoint SHA-256, software versions, GPU name, and dtype.
- One joined context contains two source records separated by a visible boundary marker. Attention remains joint across the marker. The same-source candidate mask is applied to both cold and warm logits so entity spans cannot cross source records.
- Schemas: the base labels, a different label vocabulary, a permutation of the base labels, and unrelated labels. The schema names are controls for cache reuse, not a semantic generalization set.

## Completeness gate before inference

Before collation or model forward, record the full word-splitter output, full untruncated text-tokenizer IDs, label-tokenizer IDs, tokenizer `word_ids`, source character offsets, and actual loaded limits. Refuse an input if the word, text subword, backbone-position, or label-token limit is exceeded. After collation, require exact equality between full and runtime attended token IDs, a complete one-to-one word map, all text words represented in the declared word mask, and `text_lengths` equal to the untruncated word count. The runner includes deliberate word-limit, text-subword-limit, and label-limit refusal probes; none may reach the model forward.

The within-limit tail canary places `SARS-CoV-2` at the end of a long context. Record whether the cold model predicts the exact tail span and whether its character offsets reopen to the source string. This is a usability canary, not an accuracy estimate.

## Cold and warm paths

For each schema, the cold path runs ordinary model inference and returns span and word vectors. The span-cache warm path uses a fresh label encoding and the model's prompt projection, then scores `S[i] dot P[j]`. The word-cache path retains contextual word vectors, recomputes the configured span head from the saved span indices, then applies the same label scorer. A forward hook counts calls to the text encoder during both warm paths; the required count is zero.

Compare valid masked logits with maximum absolute error at most `1e-5`, identical decoded spans at a fixed threshold, and exact source-text round trips. Also report borderline scores, valid and excluded source-boundary candidates, cold/warm time, peak CUDA allocation, and bytes for span vectors, word vectors, masks, indices, and source locators. The span-grid size is measured; no compression benefit is assumed.

## Decision

The component qualifies only if every admitted input passes the completeness gate, all three over-limit probes refuse before text-model forward, all schema arms pass cold/warm parity and decoded-span equality, the warm text-encoder call count is zero, and the tail canary returns a source-round-tripping prediction. Any failure blocks reuse claims until localized. Passing qualifies only this pinned model, processor, dtype, and context shape; it does not establish relation or joint-corpus quality.

## Run

Use the isolated environment and checkpoint under `%LOCALAPPDATA%\LatentSpaceResearchReview\gliner_pilot`:

```powershell
& "$env:LOCALAPPDATA\LatentSpaceResearchReview\gliner_pilot\venv\Scripts\python.exe" experiments/atlas_lane/probes/gliner_native_cache/run_pilot.py
```
