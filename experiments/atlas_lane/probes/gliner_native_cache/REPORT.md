# GLiNER native span-cache pilot

## Result

**Qualified as a narrow cache/readout component.** On the pinned GLiNER bi-encoder, a joined two-source input was encoded once. Four label-schema calls then matched ordinary cold inference using either retained span vectors or retained word vectors with the span head recomputed. This is an inference-mechanics result; it says nothing about relation identity, alias resolution, or multi-hop evidence quality.

| Check | Result |
|---|---:|
| Checkpoint / source | `knowledgator/gliner-bi-edge-v2.0` at `3a401e4902d93df04971c795fb1f42f37801aced`; GLiNER source `beb41b3839267952d0f063c04dd6236e9fd93a38` |
| Loaded limits | 2,048 words; 7,999 text-backbone positions (tokenizer: 8,192); 512 label positions; span width 12 |
| Schema arms | Base, alternate vocabulary, label permutation, unrelated labels: 4/4 complete |
| Maximum cold/warm logit error | `2.87e-6` for both span-cache and word-cache paths (gate: `1e-5`) |
| Maximum cold/warm prompt error | `1.20e-7` |
| Maximum decoded score delta | `1.20e-7`; decoded span/label/source sets matched in all arms |
| Label permutation control | `0.0` logit error after restoring the base label order |
| Text-encoder calls | 1 cold call per schema; 0 across all warm label/readout paths |
| Refusal probes | Word count 2,056; 24,002 text tokens; and 534 label tokens were refused against limits 2,048, 7,999, and 512. No text-encoder calls occurred. |
| Long-tail canary | Exact `SARS-CoV-2` prediction and source round trip at word 1,802 in a 1,806-word input |
| Main joined context | 22 words, 2 source records; 102 valid same-source span candidates, 162 masked or invalid candidates |
| Cache tensor bytes | Full span grid 405,504; word bank 33,792; span indices 4,224; span/boundary masks 528; word mask 328; locators 333 |
| Peak CUDA memory | 668,561,920 allocated; 805,306,368 reserved bytes |
| Timed schema and tail phase | 0.470 s after checkpoint load and refusal-tokenization probes; no training |

The schema and tail texts are synthetic. The span grid is 12 times the word-vector bytes on this small input, before locators and masks; this is a measured shape comparison, not a general compression claim. The complete per-arm measurements, token checks, hashes, predictions, and threshold margins are in [`result.json`](result.json) (SHA-256 `856ca1ea631c6cf2993815aabc9b944e4bebc0f8f174301de56199678889d598`). The runner is [`run_pilot.py`](run_pilot.py), and the predeclared checks are in [`PROTOCOL.md`](PROTOCOL.md).

## Interpretation

This removes one component uncertainty: for this checkpoint and processor, a joint text context can keep contextual word or span states while new label vectors are encoded and scored without replaying the text encoder. The processor limits are not interchangeable: the text tokenizer advertises 8,192 positions, while the loaded text backbone admits 7,999; the pilot checks the lower bound and exact runtime token IDs. The three refused inputs never reached model forward, and the within-limit tail mention remained usable.

The cache does not recover an entity identity or relation. GLiNER only proposes typed spans; this run does not link mentions across source records. It also has no natural held-out corpus, no reader task, and no exact-answer metric. A compatible next experiment is the binding-preserving relation comparison in [`RELATION_BINDING_BEFORE_PROPAGATION.md`](../../derivations/RELATION_BINDING_BEFORE_PROPAGATION.md): exact canonical-binding join, the unit-level route control, and lazy latent endpoint compatibility, with source-pinned witnesses and matched evidence-token budgets. Preserve the distinction between span-cache qualification and a joint-corpus relation gain.

The tokenizer emitted length warnings while producing full IDs for the deliberately over-limit refusal probes. Those inputs were stopped before collation and model forward; the text-encoder counter remained at zero during all refusals.

## Reproduction

The run used Python 3.13.14, PyTorch 2.11.0+cu128, Transformers 4.57.0, GLiNER 0.2.30, and an NVIDIA GeForce RTX 5070 Laptop GPU. Checkpoint files and the isolated environment remain outside the repository. The input texts are defined in the runner; it uses `local_files_only=True` and records no raw source corpus or model weights.
