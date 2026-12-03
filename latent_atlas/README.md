# Latent Atlas V0

**Status: working research prototype; the larger Atlas goal is not demonstrated yet.** This first slice tests whether a frozen local language model can orient over a reusable latent corpus pin and return source-addressed handles for exact verification.

## What is implemented

- `ICAEAtlas.encode_corpus(..., mode="joint")` applies an [ICAE-style learned memory-token approach](https://arxiv.org/abs/2307.06945): it appends 128 learned memory tokens after the full input corpus in one causal pass. It also pools token states into 16-token detail windows. The default base model is frozen; the learned memory queries, reader adapter, and pointer heads train in float32.
- The optional reader consumes a saved pin plus a question, or runs with `snapshot=None`. Its text output is only a hypothesis. The harness receives ranked opaque source IDs and span handles separately.
- A pin stores float16 latent vectors, source content hashes, model metadata, and byte-span references. Its content ID covers the ordered source manifest, ordered detail references, and latent bytes; load checks the corpus digest, vector/reference count, shapes, and pointer handles. It stores no source text or source key. Source edits require a full rebuild in V0.
- `open_pointer` requires the harness to resolve the expected source ID and provide the current raw bytes. It verifies source identity and SHA-256 before returning the referenced byte span.
- `mode="independent"` is a control: documents are encoded separately in a padded batch, then their same-budget global slots are averaged. Local detail vectors remain source-addressed. It uses the same reader, training data, optimizer, number of slots, and detail width as the joint arm.
- The 2Wiki runner trains source ranking and supporting-sentence span selection from the dataset's human-provided evidence labels. Its generation target names the expected supporting sources; it does not use a remote teacher.

This is a text-only prototype. It does not yet provide reliable free-form reasoning, verified answers, incremental updates, multimodal inputs, or a demonstrated full-lifecycle cost advantage.

## Run the prototype

The implementation was exercised with Python 3.13, PyTorch 2.12.0+cu130, Transformers 5.12.1, safetensors 0.8.0, PyArrow 26.0.0, and pytest 9.2.0. Use a separate environment rather than a shared project environment.

Run the local tests from the repository root:

```powershell
python -m pytest -q latent_atlas/tests
```

For a local model snapshot and 2Wiki parquet files, the commands are:

```powershell
python -m latent_atlas.preflight_2wiki `
  --data <validation.parquet> `
  --model-id Qwen/Qwen3-1.7B `
  --model-path <local-Qwen3-1.7B-snapshot> `
  --n 64 --seed 20261201 --top-k 5 `
  --output <run-dir>/fulltext.jsonl

python -m latent_atlas.train_2wiki `
  --train-data <train-00000-of-00002.parquet> `
  --validation-data <validation.parquet> `
  --heldout-baseline <run-dir>/fulltext.jsonl `
  --model-id Qwen/Qwen3-1.7B `
  --model-path <local-Qwen3-1.7B-snapshot> `
  --model-revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e `
  --output-dir <run-dir>/joint `
  --train-n 64 --eval-limit 64 --epochs 1 `
  --memory-tokens 128 --detail-tokens 16 `
  --encoder-mode joint
```

Repeat the training command with `--encoder-mode independent` and a different `--output-dir` for the matched control. The runner records per-step losses, GPU temperature and memory, model/data hashes, held-out metrics, zeroed-memory and shuffled-detail controls, and a persisted first-example pin. It pauses after hot GPU steps and resumes after cooldown. Model weights, input datasets, raw outputs, and run logs belong outside the repository.

The harness-facing API is small. Save the learned Atlas adapter separately from each corpus pin; a pin records the reader revision and rejects use with another adapter. The reader adapter and pin must both be retained for future orientation:

```python
from latent_atlas import AtlasSnapshot, Source, load_pretrained_atlas, open_pointer

atlas = load_pretrained_atlas(
    "Qwen/Qwen3-1.7B",
    pretrained_path="<local-model-snapshot>",
    local_files_only=True,
)
atlas.load_adapter("<run-dir>/atlas_adapter.safetensors")
snapshot = AtlasSnapshot.load("<run-dir>/pin")
result = atlas.orient("Where should I look for evidence?", snapshot)

# To build a new pin, save the Atlas adapter and the pin separately.
sources = [Source(key="source-A", text="..."), Source(key="source-B", text="...")]
snapshot = atlas.encode_corpus(sources, mode="joint")
atlas.save_adapter("<run-dir>/atlas_adapter.safetensors")
snapshot.save("<pin-directory>")
snapshot = AtlasSnapshot.load("<pin-directory>")
result = atlas.orient("Where should I look for evidence?", snapshot)

# The harness maps source_id to its own raw source store, then verifies a span.
candidate = result["candidates"][0]
pointer = next(ref for ref in snapshot.detail_refs if ref.handle == candidate["handle"])
span = open_pointer(raw_source_bytes, pointer, source_id=candidate["source_id"])
```

## First 2Wiki pilot

The source data is the [2WikiMultiHopQA dataset](https://github.com/Alab-NII/2wikimultihop), re-packaged as parquet by [framolfese/2WikiMultihopQA](https://huggingface.co/datasets/framolfese/2WikiMultihopQA). The repackage identifies the original COLING 2020 dataset and preserves its train/validation split. This pilot uses the first training shard and a fixed 64-question validation sample. The official project describes the dataset as Apache-2.0.

Model selection used the same full-text source-orientation prompt for 64 held-out rows. Qwen3-1.7B had better ranking and exact source-set recovery than Qwen3-0.6B, despite similar top-five recall, so it was selected for the first reader run:

| Full-text model | Recall@5 | Precision@5 | MRR@5 | Exact support-set rate |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 0.672 | 0.331 | 0.533 | 0.063 |
| Qwen3-1.7B | 0.691 | 0.334 | 0.837 | 0.234 |

The 1.7B model was trained for one epoch on 64 episodes from the train split. Training source titles were disjoint from all 544 titles in the 64-question held-out set. The joint and independent arms used separate readers with the same initialization, architecture, examples, seed, 128 global slots, 16-token detail windows, optimizer, and five-source output budget.

| Condition | Recall@5 | Precision@5 | MRR@5 | Exact support-set rate |
| --- | ---: | ---: | ---: | ---: |
| Full text, same 1.7B model | 0.691 | 0.334 | **0.837** | **0.234** |
| Joint latent pin | **0.727** | **0.363** | 0.645 | 0.188 |
| Independently encoded documents | 0.680 | 0.341 | 0.579 | 0.094 |
| Joint pin, vectors zeroed (legacy source-order tie; type prefix retained) | 0.508 | 0.256 | 0.417 | 0.016 |
| Joint pin, details shuffled against references | 0.734 | 0.366 | 0.656 | 0.156 |

Paired bootstrap intervals below resample the same 64 questions 10,000 times. They do not include variation across training seeds.

- Joint vs full text: Recall@5 delta `+0.035` (95% CI `[-0.074, +0.141]`); MRR@5 delta `-0.192` (`[-0.284, -0.099]`); exact-set delta `-0.047` (`[-0.172, +0.078]`). Joint memory has not matched full-text ranking quality.
- Joint vs independent: exact-set delta `+0.094` (`[+0.016, +0.188]`); recall and MRR intervals include zero. This is a preliminary signal only: joint and independent modes also produce different local detail vectors, so the comparison does not isolate the global slots.
- The legacy zero-vector control still added learned slot-type tokens to the text prefix, while its bias-free pointer keys were all zero. Every source therefore tied at score zero and stable input order determined the ranking. The `+0.219` recall lift is over this source-order baseline; it is not a query-only retriever or a pure global-slot comparison. `paired_summary.json` preserves that historical result.
- Joint vs shuffled details: Recall@5 delta `-0.008` (`[-0.047, +0.027]`) and MRR delta `-0.011` (`[-0.032, +0.006]`). The current experiment does **not** show that correct detail-to-source binding matters. The ranking may rely mostly on global slots or other shared cues; that is an inference requiring a more diagnostic control.

The full paired table is in [`paired_summary.json`](paired_summary.json). The first persisted 1.7B pin contained 128 global vectors and 48 detail vectors (721,064-byte safetensors file); its manifest had hashes and opaque spans but no text. A candidate span passed source-ID and content-hash verification. This proves the storage/resolver path works, not that the selected span was relevant. That pilot pin predates reader-adapter fingerprint enforcement and the schema-v2 metadata checks. Current pins record the reader revision and bind the ordered source-to-detail mapping into their content ID. Earlier schema-v1 pins must be rebuilt before use with the current loader.

The generated prose is not safe to treat as orientation yet: outputs sometimes state an answer or invent facts despite the system instruction. Exact source opening remains mandatory, and the current ranker still has much worse MRR than full text. The 64-question, single-seed result is a pilot only. No end-to-end token or compute savings were measured; each query had its own candidate corpus, so this run cannot establish shared-pin reuse or amortized economics.

## Reproduction record

- Hugging Face dataset revision: `73ef86d097d97c56bf2fc96db34d5abfc6156cef`.
- Training shard SHA-256: `954842f2fade23d31438483304b298626adee4767bb467c2ae78cc5ce313d613`.
- Validation parquet SHA-256: `408e2dbb28edc6c8b9ca3ba0c94d4fc7bf17ffb923766593a3a7f546ab4cba59`.
- Model: `Qwen/Qwen3-1.7B`, local snapshot revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, BF16.
- Sample/order seed: `20261201`; 64 train episodes, one epoch; learning rate `2e-4`; pointer-loss weight `1.0`.
- Hardware: NVIDIA GeForce RTX 5070 Laptop GPU, 8 GiB; gradient checkpointing enabled. The 256-question full-text screening attempt was stopped at 87°C after 56 rows and excluded from the reported baseline. The completed runs used thermal cooldown pauses.
- Run artifacts and data were kept under the local temp directory and Hugging Face cache; they are not committed. The aggregate metrics and exact run manifest are committed here.

## Next test

Next, build one query-blind pin over a fixed pool of documents, then reuse that exact saved pin for held-out queries with many distractors. Keep source-local detail packets byte-identical across arms. Compare joint global slots, same-budget independent per-source slots, a no-global control, and blind BM25. Every arm must receive the same raw-span opening budget; primary success is opening and verifying both gold supports within that budget. Also report grounded answer accuracy, irrelevant opens, pin bytes, build cost amortized across queries, and latency. Repeat across training seeds and paired query samples before making a general-utility claim.

The evaluation runner now includes a strict `no_corpus_content` control. It keeps candidate handles for scoring but bypasses all corpus vectors and slot-type embeddings in the reader and zeros the pointer keys. It should produce the same source-order tie ranking as the legacy control; its purpose is to verify that the reader itself receives no corpus prefix. Its first 2Wiki run still needs to be recorded.

## Shared-pool CPU retrieval controls

The exploratory CPU comparator in [`shared_pool_cpu_eval.py`](shared_pool_cpu_eval.py) reconstructs the exact 16-token openable windows used by the shared-pool runner, then compares BM25, BM25 plus a sparse-signature second hop, cached BGE direct-window ranking, full-source routing, iterative BGE context, and the exact span-cover geometry ceiling. It writes hashes and metrics only. See the [2026-12-02 receipt](shared_pool_cpu_eval_receipt.md) and its [machine-readable report](shared_pool_cpu_eval_receipt.json) for the protocol and results.

This is a retrieval-control baseline on six rows selected from the prior model-ranked validation file. It is not a fresh holdout, does not run Atlas, and is not evidence of joint-latent utility. The actionable result is that the five geometrically feasible cases remain difficult for the tested retrieval orders under eight opens; the next model claim must compare Atlas against these same-budget controls on a fresh, predeclared query sample.
