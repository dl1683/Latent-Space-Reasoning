# Resident native relation readers on a complete small corpus

**Runnable CPU component:** jointly encode ordinary document paragraphs, save
native contextual arrays, restart with the corpus encoder and tokenizer blocked,
execute the pretrained relation head, compose two numerical updates, and audit
selected endpoints separately. Two different pretrained readers and a JSON-lines
harness are implemented here.

**Semantic result: both readers fail the frozen cross-document gate, 0/13.**
The full-text native controls also score 0/13. Exact persistence of a weak reader
does not meet the required competence floor of 10/13. These results localize the
next problem to semantic acquisition and readout rather than cache compatibility.

Classification: **mission-directed component progress**. This advances the native
ingestion/readout interface and its failure diagnosis. It does not qualify the
whole persistent-world milestone or the separately owned Atlas E2E comparison.

## Run the harness

From the repository root, using Python 3.12 and CPU PyTorch:

```bash
python -m venv .venv-relation
. .venv-relation/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/gliner_relation_v0/requirements.txt

python -m experiments.gliner_relation_v0.relex_runtime --download-to /tmp/relex-model
HF_HUB_OFFLINE=1 python -m experiments.gliner_relation_v0.cli build \
  --backend relex --model /tmp/relex-model --world /tmp/relation-world \
  --sources experiments/gliner_relation_v0/corpus.json \
  --schema experiments/gliner_relation_v0/tasks.json

HF_HUB_OFFLINE=1 python -m experiments.gliner_relation_v0.cli serve \
  --backend relex --model /tmp/relex-model --world /tmp/relation-world \
  --sources experiments/gliner_relation_v0/corpus.json
```

Send one JSON object per line:

```json
{"id":1,"op":"query","seed":"Apollo 11","path":["piloted by"],"minimum_score":0.5}
{"id":2,"op":"query","seed":"Columbia","path":["spacecraft used by","piloted by"]}
{"id":3,"op":"status"}
{"id":4,"op":"answer","seed":"Apollo 11","path":["piloted by"],"minimum_score":0.5}
```

`query` returns numerical answer IDs, scores, update traces and witness relation
IDs. It does not open source text. `answer` runs the same numerical path, then
opens the source-store file, verifies source hashes and exact endpoint slices,
and renders their text. This explicit audit is charged separately and cannot
alter the numerical answer. Omit `--sources` for a numeric-only service.
`relations`, `read` and `status` expose the native readout, a pinned exact locator,
and counters respectively. Model/checkpoint/source pins are validated at load;
`serve --world-pin PIN` additionally requires a particular published world.

The observed one-hop answer is `Edwin E. Aldrin Jr.; Michael Collins`. The
two-hop Columbia request executes both updates but produces no supported answer.
The one-hop example was selected after the frozen benchmark to demonstrate the
interface; it is not a new success denominator or a passing cross-document test.

This exact interaction is executable in a fresh subprocess:

```bash
HF_HUB_OFFLINE=1 python -m experiments.gliner_relation_v0.demo \
  --model /tmp/relex-model --world /tmp/relation-world \
  --output /tmp/relation-cli-demo.json
```

The committed [CLI receipt](results/cli_demo.json) records two numeric requests
with zero source opens, identical answers and update traces after audit, and
zero corpus encoder/tokenizer attempts. Source auditing reads the JSON source
store in full, then extracts verified spans; those bytes are never fed back into
the neural reader. No ordinary text-answer fallback is implemented.

For GLiNER2.5, download with `runtime --download-to /tmp/gliner2-model` and select
`--backend gliner2`. Both backends use the same harness and composition contract.
The requirements pin source revisions because published package versions alone
do not identify these interfaces. The runtimes hash checkpoint files and package
source before loading. Downloads are explicit; inference is local and offline.

## What is retained and computed

All four selected documents enter **one joint encoder input**, with the five
fixed relation labels. Untruncated token IDs are checked against the actual
input. A conservative 512-token limit refuses overflow; there is no independent
chunk encoding. The separate manifest contains source/version hashes, offsets
and occurrence identities, not source prose or token IDs.

| Backend | Retained state | Native warm operation |
|---|---|---|
| GLiNER2.5-small | Joint contextual word states, relation states and native admitted directional pair inventory | Native boundary/content directional relation scorer |
| GLiNER-Relex | Joint contextual word anchor, projected entity prompts, admitted endpoint vectors, native pair inputs, contextual relation prompts and masks | Native pair projection, directional prompt contraction and calibrated sigmoid |

The current Relex scorer consumes the retained **pair inputs and relation
prompts**. The complete word anchor preserves all 337 contextual rows for future
readout work; merely saving those additional rows does not cause current answers
to improve. Original endpoint-only archives remain readable and explicitly
identify themselves as legacy. New builds use the full-anchor format.

“Pre-threshold” means before the **relation-class** decision, after the native
endpoint/proposal admission. GLiNER2 uses its native head/tail caps of 32 per
relation, pair cap of 64 and argument threshold of 0.2. Relex uses token-level
start/end/inside entity confidence at 0.5, keeps all native ordered pairs, and
refuses worlds with more than 128 selected endpoints before pair allocation.
Only 13 endpoints were selected here; that refusal cap did not cause the loss.
Neither adapter collapses each pair to its winning predicate.

Direct relation endpoints must occur in one source document. Cross-document
composition transfers a real-valued occurrence state between exactly normalized
surface identities, then applies the next directed relation operator in the
max-product semiring. Two updates are real numerical operations. The relation
path and exact-identity rule are supplied by the harness; no learned recurrence,
alias discovery or natural-language query parser is claimed.

Both models jointly condition on the ingestion schema. New labels and source
changes require rebuilding this small joint world. Neither is treated as a
label-independent bi-encoder. The earlier
[bi-edge resident span reader](../gliner_resident_v0/README.md) remains a separate
runnable regression baseline.

## Frozen public corpus and answer results

The [provenance record](PROVENANCE.md) and [protocol](PROTOCOL.md) define 286 prose
words: five complete paragraphs from four public NASA documents. Crew/role facts
and spacecraft facts are in different documents. The corpus is the selected
paragraphs, not the full web pages. An independent agent froze the sources,
questions, complete answer sets and thresholds before any model predictions on
this fixture.

There are 13 answerable structured two-hop tasks and three separately counted
abstention controls. They share two mission hubs and 18 annotated direct edges.
The panel is small and dependent; it supplies no statistical equivalence claim.

| Measurement | GLiNER2.5-small | GLiNER-Relex |
|---|---:|---:|
| Complete joint input tokens | 471 | 398 |
| Full-text native exact answers | 0/13 | 0/13 |
| Restarted resident exact answers | 0/13 | 0/13 |
| Discrete graph exact answers | 0/13 | 0/13 |
| Abstention controls | 3/3 | 3/3 |
| Paired persistence regressions | 0/13 | 0/13 |
| Cold/warm maximum raw logit difference | 0.0 | 0.0 |
| Gold directed pairs admitted | 3/18 | 12/18 |
| Gold direct triples recovered at 0.5 | 0/18 | 4/18 |
| False source-local triples at 0.5 | 0 | 6 |
| Mechanical qualification | Pass | Pass |
| Useful-answer gate, minimum 10/13 | **Fail** | **Fail** |

Full results, including every task and missing/extra answer, are in
[cpu_gliner2.json](results/cpu_gliner2.json) and
[cpu_relex.json](results/cpu_relex.json). The benchmark sends only IDs, seeds and
relation paths into a fresh worker. File audit hooks deny both corpus and gold
files; actual encoder and tokenizer entry points are disabled. Both runs recorded
zero forbidden attempts, source reads and text fallbacks.

The full-text reference is the ordinary joint native reader with the same schema,
admission policy and supplied composition program. It reuses one cold relation
inventory for the panel; this is not a per-query replay cost benchmark or a
comparison with a competent general LLM/search harness. The absolute quality
floor prevents weak full-text parity from being accepted.

The evaluator gives 13/13 on the evaluation-only annotated graph and 0/13 on an
empty graph. These checks establish software/fixture consistency, not neural
capability. Zero-state corruption, role reversal and restoration were executed.
Targeted decisive-row suppression/restoration is implemented but could not show
useful-answer causality: there were no correctly answered positive questions.
The one-update control tests the supplied composition program, not learned
reasoning. The same-inventory binary graph arm also fails. No dense retrieval
reader or maintenance-off result is claimed here.

### Failure localization and decision

**GLiNER2:** only three gold directed pairs survive proposal admission; their
relation scores are approximately 0.098–0.123. The ordinary public decoder emits
no relations at the frozen 0.5 threshold. A subsequent
[isolated-source diagnostic](results/locality_probe.json) also gives 0/18 gold
relations and no predicted relations. Removing joint-context crowding alone did
not rescue this configuration. The conditional source-local scoring experiment
was therefore not executed.

**Relex:** twelve gold directed pairs are admitted, but the mission occurrence
is missing in **both spacecraft documents**. All six spacecraft/inverse gold
pairs disappear before relation scoring, blocking every two-hop answer. This
is native confidence admission, not equal-string deduplication or a reached cap.
The reader also confuses roles: it calls all four Artemis crew members pilots
and three non-commanders commanders. Recovering missing occurrences alone would
not establish the required quality. The short label `piloted by` is broader than
the annotation's explicit assigned-pilot role; its definition was not supplied
to the model. The result is scoped to these exact checkpoints, schema and
admission policies, not to all GLiNER models or information in every latent state.

**Decision:** keep this as an executable compatibility and failure baseline.
Do not integrate the relation answers as a qualified semantic atlas, retune this
panel, or run another cache-only study. The next semantic experiment must test
whether a readout with explicit role definitions and complete occurrence
admission can recover the missing evidence on a separately frozen development
panel. Compare its ordinary text reader first; if that is weak, its retained
version cannot satisfy parity. The complete contextual anchor makes that reader
investigation possible without redesigning persistence. Any training remains
subject to its existing authorization gates.

## Costs and actual-checkpoint feedback

Measured CPU costs, two Torch threads; these are failed-reader/component timings:

| Measurement | GLiNER2.5-small | Relex initial / full-anchor build |
|---|---:|---:|
| Joint construction | 0.406 s | 1.461 s / 1.317 s |
| Median resident native head | 2.00 ms | 19.28 ms / 18.49 ms single anchor check |
| Persisted numerical archive | 501,029 B | 515,862 B / 1,501,365 B |
| Restart worker peak RSS | 1.124 GB | 2.284 GB for initial world |

Weights and model load are additional: the inspected models contain 73,881,879
and 225,086,211 parameters respectively. The archives are not model sizes or a
compression/edge-efficiency result. Keep cold-reference timing separate: the
independent check runs an instrumented forward and an ordinary public forward.

During this work, collaborator commit
[0f536055](https://github.com/dl1683/Latent-Space-Reasoning/commit/0f536055c09ac4bc6bee4b533815241dbf15da87)
supplied a [factored directional head](../relex_factored_head/README.md) and
requested real-checkpoint qualification. `qualify_factored.py` now tests the
unchanged implementation against the actual native Relex head on all 156 ordered
pairs and five predicates, **780 logits**:

- Maximum absolute error **8.58306885e-6**, within the existing 1e-5 gate.
- **Zero** calibrated 0.5-threshold flips; full native pair roster preserved.
- Matched native blocks: **14.105 ms** median.
- Factored head including reconstruction: **26.556 ms** median, slower.
- Reusing constructed factors: **1.018 ms** median, approximately **13.85x** for
  this measured head call. Factor construction took **27.222 ms**; resident
  factor tensors total **393,236 bytes**.

The [initial receipt](results/actual_factored_head.json) and
[reuse receipt](results/actual_factored_reuse.json) are both preserved. This
qualifies a separately measured optimization on this world, not a universal
floating-point bound or an end-to-end speedup. The serving head is unchanged;
making a failed semantic reader faster does not fix its answer quality.

## Reproduce the frozen check and review the record

Use new output/world paths; scripts refuse to overwrite prior receipts:

```bash
HF_HUB_OFFLINE=1 python -m experiments.gliner_relation_v0.smoke \
  --backend relex --model /tmp/relex-model --world /tmp/relation-check \
  --output /tmp/relation-check.json
HF_HUB_OFFLINE=1 python -m experiments.gliner_relation_v0.qualify_factored \
  --model /tmp/relex-model --world /tmp/relation-check \
  --output /tmp/factored-check.json
python -m unittest experiments.gliner_relation_v0.test_native \
  experiments.gliner_relation_v0.test_cli -q
python -m unittest experiments.gliner_resident_v0.test_native -q
```

Select `--backend gliner2` and its model path for the declared first route.
`locality_probe.py` records the post-failure source-isolation diagnostic.
`anchor_check.py` verifies complete word retention, equality to the original
legacy world and a source-denied restart. See the
[anchor receipt](results/anchor_receipt.json),
[final structural/public-forward check](results/anchor_validation_receipt.json),
[feedback and attack log](RESEARCH_LOG.md), and the frozen protocol for the exact
scope of later mechanical corrections. The original failed CPU receipts remain
unaltered. Model/world artifacts are generated outside Git.

The inspected source and checkpoint pins are:

| Component | Revision | Declared license |
|---|---|---|
| [GLiNER2 source](https://github.com/fastino-ai/GLiNER2/tree/5be80525b648a2fb20246958421b885ae9e49fbb) | `5be80525b648a2fb20246958421b885ae9e49fbb` | Apache-2.0 |
| [GLiNER2.5-small checkpoint](https://huggingface.co/fastino/gliner2.5-small-v1/tree/b5d42bf7dc7d01c40304ae4ed43c2f13c325a75b) | `b5d42bf7dc7d01c40304ae4ed43c2f13c325a75b` | Apache-2.0 |
| [GLiNER source](https://github.com/urchade/GLiNER/tree/beb41b3839267952d0f063c04dd6236e9fd93a38) | `beb41b3839267952d0f063c04dd6236e9fd93a38` | Apache-2.0 |
| [Relex checkpoint](https://huggingface.co/knowledgator/gliner-relex-base-v1.0/tree/e6a880049a19c5cc222a7a479c32e84b0d8cdd9a) | `e6a880049a19c5cc222a7a479c32e84b0d8cdd9a` | Apache-2.0 |

No training, paid inference, private grader access or registered scientific
evaluation was used. Shared learned writes, query-blind maintenance and useful
whole-corpus answer quality remain unestablished by this component.
