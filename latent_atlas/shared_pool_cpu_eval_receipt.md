# Shared-pool CPU retrieval controls

**Run date:** 2026-12-02 (America/New_York)

**Status:** exploratory baseline only; no Atlas quality result.

## Protocol

- 2Wiki validation rows: the first six row IDs in the stored Qwen3-1.7B full-text baseline JSONL. This is a model-selected subset, not a fresh holdout.
- Shared pool: 60 deduplicated sources, 5,769 Qwen-tokenizer corpus tokens, 382 exact 16-token detail windows.
- Opening budget: eight unique, byte-verified detail windows per query.
- CPU controls: BM25, BM25 plus sparse-signature two-hop search, cached BGE small plain/instructed window ranking, BGE full-source scoring with round-robin local windows, and BGE question-plus-opened-context iteration. BGE ran locally on CPU with two Torch threads; no GPU, Atlas backbone, training, or network model download was used.
- Geometry: exact minimum number of valid openable windows needed to cover each annotated supporting span and each query's complete support set. This is an oracle ceiling, not a retrieval method.
- The machine-readable report stores aggregate/per-query metrics and opaque row/question hashes. It contains no source text or question text, and includes SHA-256 hashes of the validation file, baseline file, and runner code.

## Results

| Control | Macro gold-byte coverage | Complete support spans | Queries with every support span |
| --- | ---: | ---: | ---: |
| BM25 over exact windows | 9.105% | 0/14 | 0/6 |
| BM25 + sparse-signature two-hop | 20.736% | 1/14 | 0/6 |
| BGE plain direct windows | 21.891% | 1/14 | 0/6 |
| BGE instructed direct windows | 28.651% | 1/14 | 0/6 |
| BGE full-source routing + local round-robin | 10.515% | 0/14 | 0/6 |
| BGE iterative opened-context retrieval | 31.011% | 0/14 | 0/6 |

The exact joint minimum opens were `[5, 6, 13, 6, 4, 6]`. Five of six queries are geometrically coverable at budget eight; all 14 individual support spans are coverable, and no span is unreachable due to tokenizer-offset gaps. The one infeasible query needs 13 windows. Thus geometry explains one case, while the five feasible cases expose a ranking problem in these controls.

## Interpretation and limit

The result supports indexing openable windows directly as a strong baseline: instructed BGE retrieval substantially exceeds BM25 and document-first routing in byte coverage. Iterative context has the highest byte coverage here, but it still completes zero spans. Sparse clues improve on BM25 but do not outperform direct BGE windows. These observations say nothing yet about the joint latent pin, whose shared-pool quality run did not produce a result after the earlier host crash.

The sample is tiny and selected using a prior model-ranked file, so these numbers are for debugging and comparator design only. Do not use them as a general retrieval claim. The next discriminating step is a fresh predeclared query sample and an actual same-pin Atlas arm compared at identical window/open budgets against direct BGE and iterative retrieval.

## Reproduction

From the repository root, substitute local cache paths and run:

```powershell
python -m latent_atlas.shared_pool_cpu_eval `
  --data <validation.parquet> `
  --baseline-jsonl <fulltext-baseline.jsonl> `
  --qwen-tokenizer-path <local-Qwen3-1.7B-snapshot> `
  --bge-model-path <local-bge-small-en-v1.5-snapshot> `
  --output <report.json> `
  --queries 6 --open-budget 8 --detail-tokens 16 `
  --threads 2 --batch-size 12
```

Use `--skip-bge` to reproduce the BM25, sparse-signature, and geometry controls without loading the BGE model.
