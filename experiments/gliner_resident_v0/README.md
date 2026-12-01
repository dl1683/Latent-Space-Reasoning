# Resident GLiNER: joint document ingestion, persistent native span queries

**Working CPU component:** encode a small complete corpus together once, save
all valid native span vectors, restart, query new label descriptions, and open
exact source locations separately. A JSON-lines service keeps the reader
resident across harness calls. No source text or token IDs are needed for warm
candidate selection.

On the frozen NASA development fixture, the resident reader exactly matches
ordinary full-text GLiNER execution in all three schema calls. Maximum native
logit difference is **0.0**, including after process restart. It uses **one**
joint corpus encoder call at build and **zero** during warm queries.

## Run it

From the repository root, in a separate Python 3.12 environment:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/gliner_resident_v0/requirements.txt
python -m experiments.gliner_resident_v0.runtime --download-to /tmp/lsr-model
python -m experiments.gliner_resident_v0.cli build \
  --model /tmp/lsr-model --world /tmp/lsr-world \
  --sources experiments/gliner_resident_v0/corpus.json
python -m experiments.gliner_resident_v0.demo \
  --model /tmp/lsr-model --world /tmp/lsr-world \
  --sources experiments/gliner_resident_v0/corpus.json
```

`demo` makes two distinct label queries through the actual resident subprocess,
opens their selected evidence, and returns a typed inventory with source
offsets, hashes and call accounting. Its outputs retain the model's mistakes.

For an agent harness, launch the service once:

```bash
python -m experiments.gliner_resident_v0.cli serve \
  --model /tmp/lsr-model --world /tmp/lsr-world \
  --sources experiments/gliner_resident_v0/corpus.json
```

Send one JSON object per input line; receive one response per output line:

```json
{"id":"people","op":"query","labels":["person"],"threshold":0.5}
{"id":"vehicles","op":"query","labels":["space mission","spacecraft","rocket","date"],"threshold":0.5}
{"op":"status"}
```

`query` returns numerical candidates, labels, scores and pinned locators.
Send `{"op":"read","candidate":...}` with a returned candidate to open its
exact surface from the separately supplied source store. Only this operation
and `orient` open that store; query remains available without `--sources`. Source hashes
are checked on every read, and failed reads still count source-file openings.
The host harness chooses alternative label descriptions and reconciles the
returned evidence. There is no separate interpretation generator.

For a small natural-language orientation map, use:

```json
{"op":"orient","labels":["person","space mission"],"max_candidates":12}
```

It selects candidates numerically, then explicitly audits the selected source
surfaces and returns a readable list of corpus terms, types and locations.
The host can use those terms with its ordinary search tools. Source reads are
charged and truncation is explicit. This endpoint takes natural-language type
descriptions, not arbitrary questions, and describes candidate evidence rather
than asserting that every predicted type is correct. It is a component for the
owner's atlas-then-search arm; final grounded answer comparison remains in E2E-0.

Python integration:

```python
from experiments.gliner_resident_v0.runtime import MODEL_PIN, load_model
from experiments.gliner_resident_v0.native import ResidentWorld

world = ResidentWorld.load(load_model("/tmp/lsr-model"), "/tmp/lsr-world",
                           expected_model_pin=MODEL_PIN)
result = world.query(["person"], threshold=0.5)
# world.read_exact(candidate, source_id_to_text) is a separate audit operation.
```

Supply `expected_world_pin` from build output when a caller requires a specific
publication. Loading takes ownership of the model's text path and permanently
disables it. Use a fresh model for a different resident world. Source changes
require a full build into a new directory; existing generations are immutable.

## Measured result

The complete selected corpus consists of four NASA prose paragraphs from two
public 2023 sources: 210 whitespace words, 249 model words, 291 text tokens.
Source URLs, paragraph locators, public-domain provenance and normalization
are recorded in [corpus.json](corpus.json). These are selected sections, not
the full NASA pages. [tasks.json](tasks.json) freezes the labels and annotations
before execution. [PROTOCOL.md](PROTOCOL.md) fixes the acceptance criteria.

| Distinct schema | Exact true positives | Extra predictions | Missed gold | Cold/resident decoded parity |
|---|---:|---:|---:|---|
| People | 5/8 | 0 | 3 | Exact |
| Mission, vehicle, date | 7/11 | 5 | 4 | Exact |
| Total | **12/19** | **5** | **7** | **No regressions** |

The third schema reverses the four labels. Its logits and decoded identities
match after restoring label order; its 11 annotations are not counted again.
Overall precision is 12/17, recall 12/19 and F1 24/36. This is exact parity on a
small development fixture, not statistical equivalence or generalization.

All four `Artemis II` mentions across both sources are recovered as missions.
The model misses three surname-only person mentions. Vehicle errors include
classifying the rocket as a spacecraft and selecting names together with the
generic word `spacecraft`; it also emits `Monday` outside the frozen calendar-
date policy. Exact boundary errors remain FP/FN, with no post-hoc annotation fix.

**Causal memory check:** zeroing the retained numerical bank while keeping the
same candidates, labels and reader yields 0/19 correct spans and no predictions
at threshold 0.5. Restoring the bank restores the original output. This shows
dependence on stored vectors; it does not establish useful recurrence.

**Restart/audit:** the warm worker receives model files, bank/metadata and label
requests only. It denies source/task fixture opens and disables both the corpus
encoder and corpus tokenizer. All warm attempts remain zero. Every predicted
surface round-trips through its pinned source; edited and missing sources
refuse. The query never falls back to ordinary text inference.

| Cost on this CPU run, two Torch threads | Observed value |
|---|---:|
| Joint build, excluding model load | 0.284 s |
| Warm reader model load | 1.531 s |
| Three warm query totals, including label preprocessing and decoding | 13.6 / 16.6 / 14.3 ms |
| Three full-text reference totals, excluding model load | 227.1 / 249.4 / 216.6 ms |
| Valid pre-threshold span rows | 2,820 |
| Span vectors + positions | 4,354,080 bytes |
| Numeric archive | 4,356,350 bytes |
| Downloaded model + tokenizers | 247,577,444 bytes |

These are individual observations, not a latency benchmark or an edge-cost
claim. The full model remains loaded although warm queries use only its label
encoder/projector and decoder. The bank expands the source rather than
compressing it. Audit metadata and model memory are additional costs.

## Reproduce and inspect

```bash
python -m unittest experiments.gliner_resident_v0.test_native -v
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 \
  python -m experiments.gliner_resident_v0.smoke \
  --model /tmp/lsr-model --world /tmp/lsr-world-check --output /tmp/lsr-receipt
```

Use fresh world/output directories. The smoke executes real inference in a
separate warm process; the 11 unit tests use small numerical fixtures with the
real native decoder to check interface boundaries.

- [CPU receipt](results/cpu_result.json): all metrics, per-schema predictions,
  misses, costs and complete-ingestion checks.
- [Initial failed receipt](results/initial_numpy_attempt.json): identical
  predictions but max logit error 1.526e-5, exceeding the fixed 1e-5 gate.
  Cached vectors were exact; NumPy and native Torch fp32 reductions differed.
  Switching to the native Torch contraction on packed rows produced zero error
  under the unchanged corpus, labels, threshold and gate.
- [Harness demo output](results/demo.json): repeated queries and explicit reads.
- [Three-call orientation example](results/orientation_demo.json): readable
  source terms and pointers, with 21 metered source openings. This is an
  interface exercise, not a new final-answer quality evaluation.
- [Runtime lock](model.lock.json): all 10 model/tokenizer file hashes and a
  normalized digest of the 64 GLiNER Python files at the pinned source revision.
  GLiNER code, checkpoint and label tokenizer are Apache-2.0; model weights are
  downloaded outside Git. A same-version, different-source install refuses.

## Scope and integration decision

This is a reusable **typed-span reader**, not a free-form question answerer.
It closes the actual-model restart/decoding gap identified in issue #6
[7305958593](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7305958593)
and [7306031758](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7306031758).
It reuses the qualified cache pilot and packed-bank implementation unchanged.
There is no training, learned shared write, query-blind maintenance or relation
binding result here. The ordinary model's quality is the limiting factor on
this fixture, rather than persistence or source-free execution.

The active E2E-0 harness can call this component repeatedly when typed mentions
help evidence collection. Its natural-language answer loop, common budget,
directional relation mechanism and independent final-answer grading remain
with that implementation. Owner updates through `0646989` were pulled before
publication: E2E-0 compares search-only with atlas-then-search using the same
tools/budget, and drops its no-corpus arm. The zero-bank check above is a local
numerical dependency diagnostic, not a proposed E2E competitor. `orient` exposes
the corpus's terms and locations for that workflow. No running
E2E/reader/probe files were changed. This
contribution adds a working native interface rather than another static ranking
experiment or another review gate.
