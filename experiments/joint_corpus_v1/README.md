# Joint corpus atlas prototype

This lane builds a compact, source-linked latent index that a separate harness
can inspect and use to focus its reading. It is not an answer generator or a
replacement for exact retrieval. The persistent atlas holds one low-rank code
per passage, a shared corpus map, corpus-wide latent areas, and source
locators. Source text stays outside the atlas and is fetched only when the
harness asks to inspect a citation.

## What the atlas does

1. A frozen Qwen3-Embedding-0.6B encoder creates normalized passage vectors.
2. A shared rank-128 map, fit across multiple corpora, projects each vector to
   a 128-number code. In this pilot the map is PCA fitted without relevance
   labels.
3. Spherical clustering builds a set of latent areas over the joined corpus.
   Each area has support counts and representative source pointers.
4. A query is projected into the same space. The atlas returns nearby areas,
   a coarse candidate list, collection routing counts, and an uncalibrated
   coverage signal for the host harness.

The learned set encoder and recurrent reader in `joint_corpus.py` are a
separate earlier pilot. The PCA atlas results below do not depend on that
model's checkpoint or establish that its learned dynamics improve retrieval.

When a task has multiple evidence needs, pass each need separately through
`CorpusAtlas.route_needs()`. It interleaves source candidates by within-need
rank instead of averaging the need vectors. Every route reports evidence
coverage as unresolved; only the host can close a source obligation after
exact readout.

The persistent generation contains latent codes, the projection, slot centers,
source assignments, and a locator sidecar with source IDs/URIs/revisions/spans.
It does not store passage text or previews. The locator sidecar is host-facing
provenance metadata outside the semantic latent state. Under a literal
all-persistent-state-must-be-latent rule, this atlas is a routing control, not a
compliant latent world. CLI previews are resolved transiently from
`--source-jsonl`; they are convenience snippets, not verified evidence.

The query result is designed as a handoff: use the latent areas to get a rough
map of what the corpus contains, then pass locator candidates to the host's
pinned source reader and exact reasoning step. This prototype does not verify
that a locator still resolves to the recorded source revision; the host must
reopen exact pinned bytes before treating a passage as evidence. A weak atlas
match is not proof that the corpus lacks an answer; this version has no
calibrated absence detector.

This prototype has no task-to-need planner or next-action policy. An open-weight
typed decision model could choose which area or candidate to inspect from a
compact route summary, with the host still responsible for exact reads. Its
confidence must not close a need or certify that the corpus has no more
evidence. The atlas currently passes no latent tensor directly into a decision
model.

## Reproduce the public-corpus probe

The probe uses cached SciFact, NFCorpus, NanoHotpotQA, and ArguAna data. It fits
the map on passage vectors from the first three corpora, then builds one joined
atlas over all four. If embedding caches are absent, it creates them under the
system temporary directory with a GPU temperature guard. No network fetch is
performed by the data loader.

~~~powershell
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.atlas_eval --device cuda
~~~

This writes a reusable map and manifest to
`artifacts/joint_corpus_map_v1.safetensors` and
`artifacts/joint_corpus_map_v1.json`. The joined evaluation atlas lives under
the system temporary directory; aggregate measurements are written to
`results/joint_corpus_atlas_v1.json`.

## Pilot result

The evaluation contains 22,580 passages and 2,034 held-out queries. The
rank-128 map explains 67.6% of passage-vector variance. The semantic payload is
about 6.37 MB versus 92.49 MB for independent float32 passage vectors, or
14.5× smaller. Each passage code is 256 bytes versus a 4,096-byte float32
vector. Of the latent payload, about 0.53 MB is the shared map. The source-
locator table adds an estimated 6.73 MB and is needed by either index; counting
it on both sides gives about 13.10 MB for the latent atlas versus 99.22 MB for
dense vectors with the same locators (about 7.6× smaller end to end).

The PCA map keeps **98.9%** of the dense Qwen search's top-10 passages in its
top 100 across the joined corpus (96.8% at 50 and 90.3% at 24). This is
candidate retention against dense Qwen search, not labelled-evidence recall.
The tail matters: the 95th percentile of the worst-ranked dense top-10 passage
is rank 132 in the atlas, the 99th percentile is 366, and the maximum is
1,778. A fixed shortlist cannot guarantee full coverage.

There are 14,094 labelled support rows in the held-out retrieval queries. At
100 candidates, PCA retrieves 26.3% of those support rows; dense Qwen retrieves
27.8%. Among the 7,617 support rows with no exact token overlap with their
query, atlas recall is 5.9%, versus 6.6% for dense Qwen. A same-rank random
orthogonal map reaches 21.8% and 2.8%, respectively. So fitting the subspace
to the joined corpus beats a random low-rank control, but it does not beat the
pretrained dense search or establish discovery of evidence that search misses.
That negative boundary is central to interpreting this prototype.

## Build and use an atlas for a corpus

Provide one JSONL object per source, with an `id` and `text`; `source_uri` and
`revision` are optional. Long sources are token-chunked with exact character
spans. Use the fitted map and the same Qwen embedding snapshot used for its
training:

~~~powershell
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.atlas_cli build `
  --corpus .\corpus.jsonl `
  --map-model .\experiments\joint_corpus_v1\artifacts\joint_corpus_map_v1.safetensors `
  --atlas-root .\my-atlas `
  --embedder C:\path\to\Qwen3-Embedding-0.6B
~~~

Show the high-level corpus map:

~~~powershell
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.atlas_cli overview `
  --atlas-root .\my-atlas `
  --source-jsonl .\corpus.jsonl
~~~

Ask a question and hand the result to a harness:

~~~powershell
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.atlas_cli query `
  --atlas-root .\my-atlas `
  --embedder C:\path\to\Qwen3-Embedding-0.6B `
  --source-jsonl .\corpus.jsonl `
  --query "Which sources connect the policy change to the reported outcome?" `
  --candidates 100
~~~

Repeat `--query` once for each separately derived need. The CLI will preserve
those directions independently and return per-need areas plus an interleaved
source list.

`query` returns latent-area matches, up to 100 source pointers, and transient
previews for only the five highest-ranked candidates plus area exemplars. A
host application can call `CorpusAtlas.route()` directly and fetch sources
through its own reader instead of passing a JSONL file.

Building a revised corpus into the same `--atlas-root` publishes a new
immutable generation and moves `CURRENT` only after the new index is written.
Older versions remain queryable with `--generation-id`. List them with:

~~~powershell
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.atlas_cli history `
  --atlas-root .\my-atlas
~~~

## What remains unproven

- The pilot map compresses pretrained Qwen vectors; it does not yet learn
  cross-document relations that improve evidence recall beyond dense search.
- The zero-token-overlap evaluation is low for both systems; PCA is better than
  random projection but slightly below dense Qwen.
- Latent areas have IDs, not generated topic names. A harness infers their
  topic from source pointers and exact readout.
- The coverage score is not calibrated. It can flag a weak match, not certify
  absence or that all relevant evidence has been found.
- The latest low-rank and resident-transport probes falsified residual-norm
  exhaustion as a completeness certificate, including examples at essentially
  zero residual. Keep novelty residuals as exploration signals; preserve
  explicit per-need source obligations and unresolved status instead.
- The index has not been measured on the labeled long-context and indirect
  evidence suites owned by the benchmark lane.

The atlas should remain the compact semantic-routing control. The useful
integration test is to connect its need-linked locator candidates to a pinned
host reader, then evaluate any joint-corpus operator on the same corpus pin,
held-out evidence labels, and total exact-read budget. The operator earns a
place only if it recovers additional labeled evidence beyond the direct dense
and atlas routes, especially on the zero-token-overlap stratum. Coverage stays
unresolved until the host verifies each need's required sources.
