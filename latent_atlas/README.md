# Latent Atlas V0

**Status: separate research prototype.** It tests saved latent pins and optional memory on a text reader. The larger Atlas goal is not demonstrated. The frozen corpus-navigation engine under `atlas/` is a separate implementation.

## Implemented boundary

- `ICAEAtlas.encode_corpus(..., mode="joint")` appends 128 learned memory tokens after the full input corpus in one causal pass and pools token states into 16-token detail windows. The base checkpoint is frozen; learned memory queries, reader adapter and pointer heads train in float32.
- The optional reader consumes a saved pin plus a question, or runs with `snapshot=None`. Its text is a hypothesis. Ranked opaque source IDs and span handles are returned separately.
- A pin stores float16 latent vectors, source content hashes, checkpoint metadata and byte-span references. Its content ID covers the ordered source manifest, ordered detail references and latent bytes. Loading checks the corpus digest, vector/reference counts, shapes and pointer handles. It stores no source text or source key.
- **Source edits require a new pin.** Experimental refresh can propose new global slots for an unchanged source manifest, with external validation before save; it is not incremental source maintenance.
- `open_pointer` is a harness-side byte verifier. The harness resolves the expected source ID and supplies current raw bytes; the helper verifies source identity and SHA-256 before returning the referenced byte span.
- `mode="independent"` is a control: documents are encoded separately in a padded batch, then their same-budget global slots are averaged. Local detail vectors remain source-addressed. Reader, training data, optimizer, slot count and detail width match the joint arm.
- The public multi-hop runner trains source ranking and supporting-sentence selection from human-provided evidence labels. Its generation target names expected supporting sources and uses no remote teacher.

This is a text-only prototype. It does not provide reliable free-form reasoning, verified answers, incremental source updates, multimodal inputs or a demonstrated lifecycle advantage.

## Run the prototype

Use an isolated Python environment with the local scientific, checkpoint and parquet dependencies. Run package tests from the repository root:

```powershell
python -m pytest -q latent_atlas/tests
```

Use generic local checkpoint and public dataset arguments:

```powershell
python -m latent_atlas.preflight_2wiki `
  --data <validation.parquet> `
  --model-id <checkpoint-id> `
  --model-path <local-checkpoint> `
  --n 64 --seed 20261201 --top-k 5 `
  --output <run-dir>/fulltext.jsonl

python -m latent_atlas.train_2wiki `
  --train-data <directory-containing-train-parquet-shards> `
  --validation-data <validation.parquet> `
  --heldout-baseline <run-dir>/fulltext.jsonl `
  --model-id <checkpoint-id> `
  --model-path <local-checkpoint> `
  --model-revision <checkpoint-revision> `
  --output-dir <run-dir>/joint `
  --train-n 64 --eval-limit 64 --epochs 1 `
  --memory-tokens 128 --detail-tokens 16 `
  --encoder-mode joint
```

Repeat training with `--encoder-mode independent` and a different output directory for the matched control. Keep weights, datasets, raw outputs and logs outside the repository.

The harness-facing API is small. Save the learned adapter separately from each corpus pin. A pin records the reader revision and rejects use with another adapter.

```python
from latent_atlas import AtlasSnapshot, Source, load_pretrained_atlas, open_pointer

atlas = load_pretrained_atlas(
    "<checkpoint-id>",
    pretrained_path="<local-checkpoint>",
    model_revision="<checkpoint-revision>",
    local_files_only=True,
)
atlas.load_adapter("<run-dir>/atlas_adapter.safetensors")
snapshot = AtlasSnapshot.load("<run-dir>/pin")
result = atlas.orient("Where should I look for evidence?", snapshot)

# The harness supplies raw_source_bytes for the candidate's source_id and verifies the span.
candidate = result["candidates"][0]
pointer = next(ref for ref in snapshot.detail_refs if ref.handle == candidate["handle"])
span = open_pointer(raw_source_bytes, pointer, source_id=candidate["source_id"])

sources = [Source(key="source-A", text="..."), Source(key="source-B", text="...")]
snapshot = atlas.encode_corpus(sources, mode="joint")
atlas.save_adapter("<run-dir>/atlas_adapter.safetensors")
snapshot.save("<pin-directory>")
```

For a memory constrained run with a larger backbone, the loader accepts a
Transformers quantization config and `projection_rank` to factor the three
4096-by-4096 trainable reader projections. The default remains full rank for
compatibility with existing adapters. This reduces reader parameter and
optimizer memory; it does not establish that the factorized reader retains
answer or evidence quality.

```python
import torch
from transformers import BitsAndBytesConfig

atlas = load_pretrained_atlas(
    "Qwen/Qwen3-8B",
    pretrained_path="<local-checkpoint>",
    model_revision="<checkpoint-revision>",
    dtype=torch.bfloat16,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    ),
    projection_rank=16,
    local_files_only=True,
)
```

The task runners use the same Qwen3-8B NF4 and rank-16 settings by default.
This sequence creates a matched 8B full-text baseline, trains the joint reader,
then evaluates one reused shared corpus pin. Keep the dataset, checkpoint,
adapter and run outputs outside the repository. A baseline and adapter must use
the same checkpoint revision and tokenizer.

```powershell
python -m latent_atlas.preflight_2wiki `
  --data <validation.parquet> `
  --model-id Qwen/Qwen3-8B `
  --model-path <local-qwen3-8b-checkpoint> `
  --device cpu --num-threads 12 --cpu-cooldown-seconds 3 `
  --n 64 --seed 20261201 --max-prompt-tokens 8192 `
  --max-new-tokens 16 --top-k 5 `
  --output <run-dir>/fulltext_8b.jsonl

python -m latent_atlas.train_2wiki `
  --train-data <train.parquet> `
  --validation-data <validation.parquet> `
  --heldout-baseline <run-dir>/fulltext_8b.jsonl `
  --model-id Qwen/Qwen3-8B `
  --model-path <local-qwen3-8b-checkpoint> `
  --model-revision b968826d9c46dd6066d109eabc6255188de91218 `
  --output-dir <run-dir>/joint_8b_rank16 `
  --train-n 64 --eval-limit 64 --epochs 1 --encoder-mode joint `
  --projection-rank 16 --load-in-4bit --max-temperature-c 74 `
  --resume-temperature-c 63

python -m latent_atlas.shared_pool_eval `
  --data <validation.parquet> `
  --baseline-jsonl <run-dir>/fulltext_8b.jsonl `
  --adapter <run-dir>/joint_8b_rank16/atlas_adapter.safetensors `
  --model-id Qwen/Qwen3-8B `
  --model-path <local-qwen3-8b-checkpoint> `
  --model-revision b968826d9c46dd6066d109eabc6255188de91218 `
  --output-dir <run-dir>/shared_pool_8b_rank16 `
  --queries 6 --orders canonical,permuted `
  --projection-rank 16 --load-in-4bit
```

This is the intended model scale for new runs. The existing smaller-checkpoint
tables below are historical pilot results and do not validate the 8B path.

## First 64-question pilot

The pilot used a fixed 64-question validation sample from a public multi-hop dataset and 64 disjoint training episodes. Joint and independent arms used separate readers with the same initialization, architecture, examples, seed, 128 global slots, 16-token detail windows, optimizer and five-source output budget.

An earlier full-text screening compared two checkpoint sizes. The larger checkpoint had better MRR and exact source-set recovery, so it was used for the reader run.

| Full-text checkpoint | Recall@5 | Precision@5 | MRR@5 | Exact support-set rate |
| --- | ---: | ---: | ---: | ---: |
| Smaller | 0.672 | 0.331 | 0.533 | 0.063 |
| Larger | 0.691 | 0.334 | 0.837 | 0.234 |

| Condition | Recall@5 | Precision@5 | MRR@5 | Exact support-set rate |
| --- | ---: | ---: | ---: | ---: |
| Full text, same checkpoint | 0.691 | 0.334 | **0.837** | **0.234** |
| Joint latent pin | **0.727** | **0.363** | 0.645 | 0.188 |
| Independently encoded documents | 0.680 | 0.341 | 0.579 | 0.094 |
| Joint pin, vectors zeroed (legacy source-order tie; type prefix retained) | 0.508 | 0.256 | 0.417 | 0.016 |
| Joint pin, details shuffled against references | 0.734 | 0.366 | 0.656 | 0.156 |

Paired bootstrap intervals resampled the same 64 questions 10,000 times and do not include training-seed variation.

- Joint versus independent exact-set delta was `+0.094` (95% CI `[+0.016, +0.188]`). Recall and MRR intervals included zero. This is a preliminary signal: the modes also produce different local detail vectors, so the comparison does not isolate global slots.
- Joint versus full text had MRR delta `-0.192` (`[-0.284, -0.099]`) and exact-set delta `-0.047` (`[-0.172, +0.078]`). Full-text ranking remained stronger by MRR.
- Joint versus shuffled details had recall delta `-0.008` (`[-0.047, +0.027]`) and MRR delta `-0.011` (`[-0.032, +0.006]`). Shuffling detail bindings preserved recall within uncertainty; this run does not establish that correct detail-to-source binding drives ranking.
- The legacy zero-vector control retained learned slot-type tokens and tied all pointer scores at zero, making stable source order decisive. It was not a query-only retriever or pure global-slot comparison.

The full paired table is in [`paired_summary.json`](paired_summary.json). A candidate span passed source-ID and content-hash verification, proving the storage and resolver path rather than span relevance. Earlier schema-v1 pins must be rebuilt for the current loader.

Generated prose is not safe orientation: outputs sometimes stated an answer or invented facts despite instructions. Exact source opening remains mandatory. The 64-question, single-seed pilot measured no end-to-end token or compute saving, and each query had its own candidate corpus, so it did not test shared-pin reuse.

## Shared-pool evaluation and open test

The shared-pool runner implements joint, position-matched independent, no-global, no-memory and lexical controls over one query-blind pin. It also includes a strict `no_corpus_content` control that bypasses corpus vectors and slot-type embeddings while retaining candidate handles for scoring.

The first pilot established only a joint-versus-independent exact-set signal. Shared-pin answer quality remains an open test. A decisive study must reuse one saved pin across held-out queries with distractors, keep source-local detail packets byte-identical across arms, match raw-span opening budgets, and measure grounded answer accuracy, irrelevant opens, latency and update behavior across seeds. Clue or content swaps must show that answers causally depend on the saved state.

The committed aggregate receipt and schema checks are historical evidence for this prototype. Original run inputs and outputs remain outside the repository; the audited pre-cleanup state is recoverable at commit `a1a4e8d3`.
