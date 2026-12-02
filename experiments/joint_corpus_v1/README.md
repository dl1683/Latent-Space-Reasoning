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

## Multi-call harness session

`harness_loop.py` wraps one explicit saved atlas generation in a session for a
host harness. It reopens the exact cached dataset revisions and file hashes
recorded in that generation, seals the derived source bytes, and refuses a
candidate whose collection, revision, identity, or span does not resolve. It
does not read `CURRENT` implicitly.

The current cached-evaluation adapter is deliberately scoped to its one
full-document row per source. It checks every atlas locator against the pinned
dataset row, including URI and offsets. Chunked atlases require a full original
source snapshot and a complete chunk-to-source locator table; this adapter
rejects partial chunks instead of treating a passage as a whole source.

Older `atlas_eval` generations may have a query-instruction fingerprint that
does not match the encoder's actual instruction. The session checks this and
refuses mismatches. New atlas evaluations now store the instruction directly
from `Qwen3TextEmbedder.query_text`; publish a fresh generation after this fix
rather than editing an old immutable generation in place.

Each `route_view` call represents one interpretation, rewrite, or
post-read follow-up. A rewrite points to the same frozen `obligation_id`;
it does not create a new coverage item. A genuinely new follow-up uses
`relation="new_need"`, an `unscored_need_id`, and its parent route view. Later
views of that follow-up keep the same unscored ID. The ID is never added to the
frozen denominator. Candidate routes always remain unresolved. `read_exact`
matches the returned locator to its indexed row, verifies source and span
hashes, charges every delivery against the evidence-token cap (including
citation metadata), and returns text with `BYTE_IDENTITY_ONLY` provenance.
Route responses also preserve the Atlas orientation: likely collections,
matching latent areas, and pinned representative-source handles. The handles
open only through `read_exact`, so any map passage used by the harness is
verified and charged as evidence. The concise orientation text describes these
areas as unlabeled routing hints, not topics or a coverage certificate. This
adapter supplies orientation and exact reads; the host still runs its ordinary
search tool after seeing the map and decides whether evidence supports the
answer. Re-reading charges again.
`route_view` is map-only by default (`candidate_count=0`); set a positive count
only when the harness also wants direct coarse candidates. Representative spans
already offered by earlier views are omitted from later maps, while their
previous handles remain valid in the episode. This keeps repeated paraphrases
from spending evidence budget on the same map examples. The default map is
three latent areas with one representative pointer per area; a harness can ask
for a wider map when its shared context budget allows it.

The denominator is a pre-run `FrozenObligationManifest`; its digest and exact
obligation IDs are copied into the run receipt. Support alternatives are
OR-of-AND sets of source-span IDs. A required obligation with an empty
`alternatives` list is frozen without support annotations; the included demo
manifest uses this mode because it has no curated gold support labels. Every
annotated span ID must resolve to a `chunk_id` in the pinned atlas before a
session can start. The receipt distinguishes annotations from their successful
resolution; neither status claims that a source supports an answer. The host
evaluator still adjudicates semantic support.

Example library use by an agent harness:

~~~python
from experiments.joint_corpus_v1.harness_loop import (
    EpisodeBudget, FrozenObligationManifest, JointCorpusSession,
    fingerprint_tokenizer, load_pinned_cached_sources,
)
from experiments.joint_corpus_v1.atlas import CorpusAtlas

atlas = CorpusAtlas.load(atlas_root, generation_id=pinned_generation, device="cpu")
sources = load_pinned_cached_sources(atlas)
manifest = FrozenObligationManifest.from_file(task_manifest_path)
tokenizer_id = fingerprint_tokenizer(host_tokenizer)
budget = EpisodeBudget(
    max_total_calls=12,
    max_tool_calls=12,
    max_evidence_tokens=2048,
    max_total_model_tokens=8192,
    tokenizer_fingerprint=tokenizer_id,
    _token_count=host_token_counter,
)
session = JointCorpusSession(
    atlas, sources, qwen_embedder,
    obligation_manifest=manifest,
    token_count=host_token_counter,
    tokenizer_fingerprint=tokenizer_id,
    budget=budget,
)
first = session.route_view(
    query="Which evidence links the policy change to the reported outcome?",
    view_id="v1", relation="rewrite", obligation_id="policy-outcome",
)
# Or open a representative source from the map before choosing search terms:
map_reference = first["orientation"]["latent_areas"][0]["representative_sources"][0]
map_evidence = session.read_exact(map_reference["handle"])
# Use the opened evidence to form an adaptive query, then call route_view again
# with the same session and the same remaining episode budget.
# Before each harness model call, reserve its exact prompt and maximum output.
session.reserve_model_call(
    input_tokens=prompt_token_count, max_output_tokens=1024,
)
# After the call, record exact provider usage (which includes tool messages).
session.record_model_usage(input_tokens=prompt_tokens, output_tokens=completion_tokens)
~~~

Use a fresh `EpisodeBudget` for each comparison arm with identical limits.
The total-call limit includes tool calls and harness model generations, while
`max_tool_calls` also provides a tool-only ceiling. Reserve the prompt and
maximum completion before every generation, then report the provider's actual
input/output counts. The model and tokenizer fingerprints, atlas manifest,
source snapshot and obligation manifest are included in the receipt. The
session uses one token counter for evidence and tool-payload diagnostics; its
fingerprint must be the same across arms. Provider usage includes tool
messages, so tool-payload counts are diagnostic and are not charged twice.
`source_bytes_hashed_in_memory` is the sum of the verifier's reported
`source_bytes_read` across read attempts; it is not a measurement of total hash
work. The adapter pins bytes in memory, so this count does not imply disk I/O.
This session enforces calls and exact-evidence delivery. The host must use
the reservation API for every model generation; overruns invalidate the
episode. Custom local route backends must provide a frozen fingerprint and
cost profile declaring zero remote model calls/tokens; route compute time is
recorded. Tool exceptions are retained as failed receipt events and invalidate
the episode. A matched comparison rejects invalid or unsettled episodes,
requires a finite total model-token cap, and matches source, query-encoder,
tokenizer, task and budget pins. Provider-call accounting still depends on the
host instrumenting every model call; a custom-backend zero-cost profile is an
operator assertion, not an independent measurement. The
CLI below makes no answer-model calls, so it demonstrates orientation, routing
and source custody, not final-answer quality or a fair multi-arm comparison.

After running `atlas_eval` with the corrected query-instruction metadata, copy
its generation ID and pass that immutable generation to the route-and-read
replay. Repeat `--query` for each view. The command uses the pinned Qwen
tokenizer for its evidence cap, not an answer model's tokenizer:

~~~powershell
python -m experiments.joint_corpus_v1.harness_loop `
  --atlas-root $env:TEMP\lsr_joint_corpus_atlas_v1 `
  --generation-id YOUR_PINNED_GENERATION_ID `
  --obligation-manifest experiments\joint_corpus_v1\examples\demo_obligation_manifest.json `
  --query "Which evidence connects the policy to the reported result?" `
  --query "What alternative explanation or conflicting finding is present?"
~~~

This replay demonstrates multi-view routing and pinned readout. It does not
generate or grade an answer, and its retrieval scores remain diagnostics.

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

New embedding caches use a separate `v2` filename namespace. Their execution
manifest binds model-file and tokenizer hashes, ordered source/query IDs,
instructions, tokenization and pooling, batch/shard sizes, dtype, device and
numerical-library settings. This identifies the execution recipe; parity
checks still measure numeric behavior because hardware kernels need not be
bitwise identical. Each new Atlas generation records every cache key and
SHA-256. Older generations have no builder manifest; reopening their cache
requires the explicit `--legacy-v1-cache` option and keeps the historical
builder batch size unknown.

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
  --map-model .\experiments\joint_corpus_v1\artifacts\joint_corpus_map_v2.safetensors `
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

## Orientation screen: deterministic retrieval-controller diagnostic

`orientation_screen.py` compares a flat-search harness with a harness that
first receives three unlabeled Atlas areas for each of three fixed query
templates (`original`, `evidence`, and `limits`). It selects the first offered
representative pointer per view and attempts one exact read; the evidence cap
can prevent a read from being delivered. Flat search instead selects one seed
candidate per view. Both arms then use the same deterministic top-IDF unigram
expansion from their own seed text before ordinary dense-Qwen plus BM25 search.
The views are fixed templates, not harness-generated rewrites. The area map is
not interpreted by a language model, and no answer model is called. This
isolates one example-to-lexical-feedback controller, not natural-language map
reasoning, task planning, evidence synthesis, or final-answer quality.

The complete run used 22,580 pinned source rows and 2,034 test queries, with
three task-only views per query. Each arm had a 12-tool-call ceiling, a 2,048
exact-delivery evidence-token cap, and a 32 MiB verified-source-byte cap.
Returned tool-payload tokens were measured but not hard-capped, so this is not
an equal-total-context comparison. The same test-family qrels had appeared in
earlier aggregate retrieval reporting; this is not a fresh confirmatory holdout.

| Collection | Queries | Flat search macro qrel recall | Atlas then search | Atlas minus search |
| --- | ---: | ---: | ---: | ---: |
| ArguAna | 1,401 | 68.2% | 31.4% | -36.8 pp |
| NanoHotpotQA | 10 | 90.0% | 50.0% | -40.0 pp |
| NFCorpus | 323 | 9.8% | 1.6% | -8.2 pp |
| SciFact | 300 | 70.5% | 30.5% | -39.9 pp |
| **All queries (query-weighted)** | **2,034** | **59.4%** | **26.6%** | **-32.8 pp** |

For the paired per-query macro difference, a collection-stratified bootstrap
gave a 95% percentile interval of [-34.8, -30.8] percentage points. Flat
search opened 979 query–source qrel pairs that the Atlas arm did not; Atlas
opened 35 pairs that flat search did not. ArguAna supplies 1,401 of the 2,034 queries, so the
per-collection rows matter alongside the pooled result. The tiny NanoHotpotQA
stratum is especially uncertain.

Across all 14,094 positive qrel pairs, micro recall was 11.0% for flat search
and 4.3% for Atlas then search.

This is a negative result for the tested deterministic controller: seeding
search from Atlas-selected examples reduced judged-source recall substantially
on these tasks. It does not show that an actual natural-language map/planner
would fail. Cross-collection opened sources are unjudged because each
benchmark's qrel roster is collection-local; they should not be described as
irrelevant. Mean Qwen-tokenizer-counted tool-payload tokens were 14,009 for
flat search and 11,553 for Atlas then search; these diagnostics were uncapped
and are not answer-model input usage. The Atlas arm's lower payload count does
not rescue its retrieval result or establish a total-context cost comparison.

Reproduce against the immutable generation and pinned local corpus caches:

~~~powershell
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.orientation_screen `
  --atlas-root "$env:TEMP\lsr_joint_corpus_harness_1796139628751557900" `
  --generation-id 1796139628752211000-71a746bce6f5 `
  --device cuda
~~~

## Full-row cache and Atlas-code audit

`verify_document_cache.py` re-encodes every source in the same pinned Qwen
snapshot and re-applies the stored Atlas projection in exact atlas-row order.
The audit binds the result to the orientation receipt, four live cache-file
hashes, dataset revisions and source hashes, full model-file fingerprint, Atlas
generation and Atlas manifest. The persisted Atlas manifest does not contain
the historical cache-file hashes or document encoder batch size, so the audit
binds those live cache files to the scored orientation receipt but cannot
recover the original build-time execution settings.

The full batch-4 run checked all 22,580 document vectors against explicit
tolerances: cosine >= 0.9995, unit-norm deviation <= 1e-4, row L2 error <=
0.04, and component absolute error <= 0.005. It passed with zero failed rows;
minimum cosine was 0.999680, maximum row L2 error 0.025300, maximum component
error 0.004358, and maximum norm deviation 1.19e-7. This is a tolerance-based
match, not bitwise vector identity. Reprojecting the cached vectors reproduced
all 22,580 persisted Atlas codes within one directional FP16 ULP per value:
18,515 rows were exact after quantization, 4,065 had at least one one-ULP
delta, and no code value exceeded one ULP. Maximum pre-quantization code error
was 0.000206.

The batch-16 diagnostic is retained at
`results/joint_corpus_document_cache_parity_batch16_diagnostic.json`. It failed
the component-error limit on 11/22,580 rows (maximum 0.006102); its cosine,
norm, and row-L2 checks passed, and Atlas code parity remained within one ULP.
The legacy v1 document-cache key omits batch size and numerical execution
settings, so this difference exposes a cache-identity defect as well as the
missing historical batch metadata. The batch-4 setting matches the current
`atlas_eval` default and passes the full tolerance audit, but the old Atlas
receipt cannot prove that was the original generation setting. New builds now
use v2 cache keys and record the execution manifest plus each cache SHA in the
Atlas generation; the legacy path keeps the builder batch size unknown.

`query_encoder.attended_query_token_positions` in the orientation JSON also
includes the 12 document vectors used by its spot check; read it as a combined
encoder-workload count, not a query-only count. The cache verifier now
normalizes FastTokenizer's mutable per-call padding/truncation fields before
fingerprinting, preserving the pinned tokenizer hash across encode calls.
The earlier batch-16 diagnostic predates that metadata fix; its numerical
metrics are unaffected.

Reproduce the full-row check using the same local generation, source caches,
and model snapshot:

~~~powershell
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.verify_document_cache `
  --atlas-root "$env:TEMP\lsr_joint_corpus_harness_1796139628751557900" `
  --generation-id 1796139628752211000-71a746bce6f5 `
  --cache-dir "$env:TEMP\lsr_joint_corpus_v1" `
  --orientation-result experiments\joint_corpus_v1\results\joint_corpus_orientation_screen_v1.json `
  --embed-batch-size 4 --batch-rows 256 --device cuda `
  --legacy-v1-cache `
  --output experiments\joint_corpus_v1\results\joint_corpus_document_cache_parity_v1.json
~~~

## Fresh v2 build and rank sensitivity

A fresh cache-aware build used the pinned Qwen3-Embedding-0.6B snapshot with
batch size 4, shard size 128, max length 384, bfloat16 model weights and
float32 output on an RTX 5070 Laptop GPU. The rank-128 map was fitted without
qrels on SciFact, NFCorpus and NanoHotpotQA, then evaluated over the joined
22,580-passage corpus including ArguAna. Its reusable weights and exact data,
encoder and cache manifests are in `artifacts/joint_corpus_map_v2.safetensors`
and `artifacts/joint_corpus_map_v2.json`. Cache arrays remain local; their
content hashes and execution recipes are recorded in the sidecar.

The new document caches load through the v2 pinned-dataset path without the
legacy flag. A direct comparison against the old v1 caches checked ordered
document and query IDs first. All 22,580 document vectors pass the recorded
cosine, row-L2, component and norm tolerances: minimum cosine 0.999680,
maximum row-L2 error 0.025300 and maximum component error 0.004358. Across the
5,802 query-cache rows, minimum cosine is 0.999517 and maximum row-L2 error is
0.031095. Three NFCorpus queries exceed the document-specific 0.005 component
limit; that limit was not established as a query-cache acceptance rule. The
old cache has no builder manifest, so its batch size remains unknown. These
are tolerance comparisons, not bitwise identity or proof that both generations
used the same recipe. See `results/joint_corpus_v2_cache_compatibility.json`.

At rank 128, the fresh generation retained the same 98.91% of dense Qwen's
top-10 candidates in its top 100. Its held-out micro qrel recall was 26.29%
versus 27.83% for dense Qwen; on the 7,617 zero-overlap positive rows it was
5.88% versus 6.58%. These are essentially the earlier generation's retrieval
measurements. The v2 cache format improves provenance and safe reuse, not
retrieval quality.

The rank sweep varies code width while holding the four v2 caches, fit
corpora, 48 latent areas and held-out queries fixed. Each fitted PCA map has a
same-rank mean-centered random orthogonal control. The table reports total
compression including the shared map, dense top-10 candidate retention at a
100-source shortlist, positive-qrel micro recall, and qrel recall on sources
with zero exact query-token overlap:

| Rank | Total compression | PCA variance | Dense top-10 retained | PCA qrel recall@100 | PCA zero-overlap@100 | Random qrel recall@100 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 56.8× | 36.5% | 62.4% | 19.1% | 5.0% | 11.9% |
| 64 | 28.8× | 51.0% | 91.2% | 24.6% | 5.7% | 19.0% |
| 128 | 14.5× | 67.6% | 98.9% | 26.3% | 5.9% | 21.8% |
| 256 | 7.3× | 83.5% | 99.9% | 26.7% | 5.7% | 24.4% |
| 512 | 3.7× | 95.4% | 99.9% | 26.7% | 5.4% | 25.8% |

Dense Qwen scores 27.8% qrel recall and 6.6% zero-overlap recall at 100. The
fitted subspace clearly beats random at rank 32, but the gap narrows at high
rank: rank 512's random control gets 25.8% qrel recall versus 26.7% for PCA.
Increasing rank from 128 to 256 nearly doubles the payload for a 0.38
percentage-point qrel-recall gain. A paired, collection-stratified bootstrap
(10,000 query-cluster replicates) gives a conditional 95% interval of
0.08–0.66 points for that gain; the dense top-10 retention gain is 0.97 points
(0.81–1.14), while the zero-overlap change is −0.21 points (−0.54–0.10).
Rank 512 gains 0.36 qrel-recall points over rank 128 (0.01–0.71), while
zero-overlap recall falls by 0.43 points (−0.91–−0.02). These intervals
condition on the fixed embeddings and fitted maps, one random projection per
rank, and the four collections; they do not account for rank selection or
multiple comparisons. NanoHotpotQA has only 10 held-out queries, so treat the
intervals as descriptive rather than confirmatory. The sweep measures index
retrieval and does not score latent reasoning or answers. Full per-collection
counts and both arms are in `results/joint_corpus_atlas_rank_sweep_v2.json`;
bootstrap estimates and artifact hashes are in
`results/joint_corpus_atlas_rank_sweep_v2_bootstrap.json`.

To check whether the single seed-31 random control drives the PCA gap, I
evaluated 100 independent random maps per rank on the same fixed queries and
qrels. Every random map had lower pooled-micro positive-qrel recall than PCA
at every rank; the support is dominated by NFCorpus, as shown below. The table gives
the across-seed mean, population SD and 5th–95th percentile range; these are
random-map seed distributions, not confidence intervals.
The `Seeds ≥ PCA` column is a count among these 100 maps, not a p-value or an
estimated tail probability.

| Rank | PCA qrel recall@100 | Random mean ± SD | Random seed 5–95% | Seeds ≥ PCA |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 19.1% | 12.50 ± 0.58% | 11.67–13.51% | 0/100 |
| 64 | 24.6% | 18.07 ± 0.62% | 17.14–19.18% | 0/100 |
| 128 | 26.3% | 21.95 ± 0.47% | 21.19–22.65% | 0/100 |
| 256 | 26.7% | 24.40 ± 0.33% | 23.88–24.94% | 0/100 |
| 512 | 26.7% | 25.86 ± 0.22% | 25.49–26.22% | 0/100 |

For zero-overlap qrel recall, 3/100 random rank-512 maps reached or exceeded
PCA in the pooled micro metric; none did at lower ranks. The qrel support is
12,334 NFCorpus rows (87.5%), 1,401 ArguAna (9.9%), 339 SciFact (2.4%), and
20 NanoHotpotQA (0.1%). Zero-overlap support is concentrated even more:
7,615/7,617 rows are NFCorpus. So the pooled result primarily measures
NFCorpus. At rank 32 the source-level pattern reverses on ArguAna: PCA recalls
64.1% versus a 70.2% mean over random seeds, and 97/100 random maps match or
beat PCA there; on NFCorpus the corresponding figures are 12.2% versus 4.7%.
Full per-collection seed distributions, seed-31 reproduction checks and every
per-seed map hash are in
`results/joint_corpus_atlas_random_projection_seed_sensitivity_v1.json`.

As a companion to pooled micro recall, the paired query bootstrap also reports
the **mean collection micro qrel recall**: compute each collection's micro
recall, then give each of the four collections 25% weight. NanoHotpotQA thus
has substantial leverage despite only 10 queries and 20 positive rows. The
100-map seed distribution for this mean is:

| Rank | PCA mean collection micro | Random mean ± SD | Random seeds ≥ PCA |
| ---: | ---: | ---: | ---: |
| 32 | 59.56% | 47.20 ± 2.87% | 0/100 |
| 64 | 73.16% | 65.42 ± 1.91% | 0/100 |
| 128 | 77.13% | 73.13 ± 0.98% | 0/100 |
| 256 | 77.40% | 76.03 ± 0.35% | 0/100 |
| 512 | 77.45% | 77.10 ± 0.18% | 1/100 |

On the fixed seed-31 comparison, the paired query bootstrap estimates PCA's
mean-collection advantage over random at rank 128 as +5.48 percentage points
(95% interval +2.68 to +9.04); at rank 512 it is +0.41 points (−0.01 to
+0.84), including zero. The rank-256 versus rank-128 gain on this estimand is
only +0.27 points (+0.002 to +0.57). These intervals condition on the fitted
maps and fixed collections. An equal-collection mean for zero-overlap recall
is omitted: ArguAna and NanoHotpotQA have no such rows, and SciFact has only
two. These results show that PCA's margin depends on rank and collection; they
do not demonstrate general corpus coverage, answer quality, or a persistent
latent world.

### Does equal-weight fitting help across collections?

The pooled-qrel result is dominated by NFCorpus, so I tested a different
unsupervised fit objective while keeping the embedding caches, documents,
queries, qrels, shortlist size, slot count, and evaluation procedure fixed.
The baseline is passage-weighted PCA over SciFact, NFCorpus, and
NanoHotpotQA. The companion chooses one of those three fit collections
uniformly, then a passage uniformly within it; its covariance includes both
within-collection variation and shifts between collection means. No query or
relevance labels enter either fit. Each of the four evaluated collections
receives 25% in the equal-collection metric, including NanoHotpotQA's 10
queries.

This is query/qrel holdout, not corpus holdout. All SciFact, NFCorpus and
NanoHotpotQA corpus documents participate in the unsupervised fit and joined
index; their test queries are used for evaluation. ArguAna's documents are in
the joined index but excluded from PCA fitting, and its MTEB test queries are
evaluated. NanoHotpotQA has no official held-out split here: its 10 evaluation
queries were selected deterministically by
`SHA256(query_id).digest()[0] mod 5 == 0`. This run does not measure
generalization to an unseen collection.

The equal-weight fit did **not** improve the tested retrieval measures. Deltas
below are equal-weight PCA minus passage-weighted PCA at the same rank; the
intervals are paired, collection-stratified query-cluster bootstrap intervals
(10,000 replicates), conditional on these fixed maps and collections.

| Rank | Pooled qrel micro, Δ pp (95% interval) | Mean collection qrel micro, Δ pp (95% interval) | Query-weighted dense top-10 retention in joined top-100, Δ pp (95% interval) |
| ---: | ---: | ---: | ---: |
| 128 | −0.09 (−0.23, +0.06) | −0.04 (−0.12, +0.03) | −0.02 (−0.09, +0.04) |
| 256 | −0.28 (−0.41, −0.15) | −0.15 (−0.32, −0.05) | −0.03 (−0.05, −0.01) |

Per-collection positive-qrel micro recall@100 (point estimates):

| Rank | Collection | Passage-weighted PCA | Equal-collection PCA | Δ pp |
| ---: | --- | ---: | ---: | ---: |
| 128 | ArguAna | 98.93% | 98.86% | −0.07 |
| 128 | NanoHotpotQA | 100.00% | 100.00% | 0.00 |
| 128 | NFCorpus | 16.08% | 15.99% | −0.09 |
| 128 | SciFact | 93.51% | 93.51% | 0.00 |
| 256 | ArguAna | 99.36% | 99.36% | 0.00 |
| 256 | NanoHotpotQA | 100.00% | 100.00% | 0.00 |
| 256 | NFCorpus | 16.45% | 16.14% | −0.31 |
| 256 | SciFact | 93.81% | 93.51% | −0.29 |

This is evidence against this particular covariance reweighting as a fix for
the observed collection imbalance: it does not improve ArguAna or raise the
four-collection qrel mean at these ranks. It does
not rule out task-conditioned fitting, other corpus weights, or learned
operators. The run measures low-rank candidate routing only; it does not test
whether an Atlas map improves final answers or supports persistent latent
reasoning. Full fit receipts, generation hashes, per-collection values and
paired bootstrap draws are in
`results/joint_corpus_atlas_collection_balanced_fit_v1.json`.

### Does adding training-query covariance help the joint map?

I tested whether the query side of the shared map should reflect the observed
query workload by row count or give each fit collection equal influence. The
document covariance, total query mass, ranks, source universe, Atlas settings,
and held-out evaluation rows stay fixed. The query mixture weight grid is
0.1%, 1%, 2.5%, 5%, 7.5%, 10%, 25% and 50%; the document distribution
receives the remaining weight. Queries are
selected by training ID only; relevance values do not enter the fitter. Train
and test query IDs are asserted disjoint and both lists are hashed in the
receipt.

The fit pools documents by row count in both modes. Only the query component
changes: the pooled mode gives each row equal probability, while the other
gives SciFact, NFCorpus and NanoHotpotQA one third each. Their training-query
counts are 809, 2,590 and 40, so equal collection weighting upweights Nano's
share by about 28.7 times. ArguAna contributes neither fit documents nor fit
queries, but remains in the joined candidate index and evaluation. The query
covariance includes both within-collection covariance and between-collection
mean shifts.

The pooled-by-row query component generally lowers mean collection qrel recall
as its covariance mass grows. At 5% mass the change versus document-only PCA
is -0.063 percentage points at rank 128 (95% interval -0.105 to -0.023) and
-0.042 points at rank 256 (-0.077 to -0.009). At 50%, dense top-10 candidate
retention also falls for the pooled-query fit. Equal collection weighting
changes some of these deltas, but does not give a consistent improvement over
document-only PCA: its rank-256 mean-collection deltas at 25% and 50% query
mass are +0.069 points (interval -0.034 to +0.240) and +0.077 points
(-0.029 to +0.249), respectively.

The direct equal-query minus pooled-query contrast is:

| Query mass | Rank 128 mean-collection qrel delta, pp (95% interval) | Rank 256 mean-collection qrel delta, pp (95% interval) |
| ---: | ---: | ---: |
| 0.1% | -0.002 (-0.007, 0.000) | -0.002 (-0.007, 0.000) |
| 1% | +0.014 (0.000, +0.032) | +0.014 (+0.004, +0.027) |
| 2.5% | +0.010 (-0.012, +0.033) | +0.032 (+0.014, +0.052) |
| 5% | -0.057 (-0.232, +0.049) | +0.022 (-0.002, +0.045) |
| 7.5% | +0.009 (-0.042, +0.053) | +0.016 (-0.016, +0.047) |
| 10% | +0.054 (-0.080, +0.237) | +0.036 (+0.004, +0.067) |
| 25% | -0.102 (-0.415, +0.182) | +0.164 (+0.058, +0.337) |
| 50% | +0.150 (-0.090, +0.410) | +0.135 (+0.082, +0.191) |

These are exploratory, unadjusted intervals across 32 fitted variants and 16
direct contrasts; they are conditional on the fixed embeddings, documents,
query populations and maps. The 4-collection mean gives NanoHotpotQA 25%
weight despite only 10 held-out queries, selected by the deterministic
SHA-256 query-ID split rather than an official test split. The dataset
documents participate in fitting, so this is query/qrel holdout, not
corpus-level generalization. Candidate-retention and per-collection results,
paired intervals, query-ID hashes, map receipts and runtime details are in
`results/joint_corpus_atlas_query_augmented_fit_v2.json`.

This is a bounded low-rank retrieval result. It does not show better final
answers, cross-unit multi-hop evidence, or latent-world reasoning. The mixed
query-weight effects are not a reason to continue tuning PCA on this test
family. The next task-level discriminator is a pinned real-text multi-hop
corpus with bound composition, exact source reads and matched retrieval and
explicit-key controls.

Reproduce the two query distributions, eight query masses and paired
10,000-query-cluster bootstrap on the pinned caches and temporary rank maps:

~~~powershell
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.query_augmented_fit `
  --cache-dir "$env:TEMP\lsr_joint_corpus_v2_cache" `
  --work-dir "$env:TEMP\lsr_joint_corpus_rank_sweep_v2" `
  --ranks 128 256 `
  --query-masses 0.001 0.01 0.025 0.05 0.075 0.10 0.25 0.50 `
  --query-distribution-modes pooled_by_query_row equal_weight_by_fit_collection `
  --device cuda --replicates 10000 --seed 20261201
~~~

Reproduce the sweep from the pinned v2 caches:

~~~powershell
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.rank_sweep `
  --cache-dir "$env:TEMP\lsr_joint_corpus_v2_cache" `
  --output experiments\joint_corpus_v1\results\joint_corpus_atlas_rank_sweep_v2.json
~~~

Then reproduce the paired bootstrap against the saved temporary rank maps:

~~~powershell
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.rank_sweep_bootstrap `
  --replicates 10000
~~~

Measure random-control seed sensitivity on the same caches and queries:

~~~powershell
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.random_projection_sensitivity `
  --seed-count 100
~~~

Compare passage-weighted PCA with the equal-collection covariance fit using
the saved rank maps and the same pinned caches:

~~~powershell
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.collection_balanced_fit `
  --cache-dir "$env:TEMP\lsr_joint_corpus_v2_cache" `
  --work-dir "$env:TEMP\lsr_joint_corpus_rank_sweep_v2" `
  --ranks 128 256 --replicates 10000
~~~

`rank_sweep.py` writes intermediate rank-specific maps and Atlas generations
under the system temporary directory. Both the bootstrap and random-seed
scripts reload those pinned generations for their PCA baselines. Generate the
v2 caches first with
`atlas_eval.run(embed_batch_size=4, embed_shard_size=128, ...)`; its
`result_path` argument lets the caller keep that receipt separate from the
historical rank-128 result.

A multi-call smoke against the fresh rank-128 generation routed two query
views and reopened one pinned representative span for each. It used four tool
calls and 1,236 evidence tokens, made no answer-model calls, and kept coverage
unresolved. Both reads passed byte-identity verification. This confirms the
v2 map/cache/source-reader handoff, not that the two excerpts answer the demo
task; the receipt is `results/joint_corpus_atlas_v2_harness_smoke.json`.

A separate `atlas_cli build` smoke used the checked-in map on four new source
records, then routed a query and returned all four source locators. This
confirms the map loads for a new corpus. Its shared 528 KB map dwarfs the tiny
corpus: the estimated latent payload is 530 KB versus 16 KB for dense vectors.
Small corpora are therefore a format-compatibility check here, not a storage
win. See `results/joint_corpus_atlas_v2_general_build_smoke.json`.

## Fixed-search HotpotQA task-level pilot

On 2026-12-01, I ran the frozen rank-128 joint Atlas through a small answer
harness comparison. This is a task-level integration probe, not a new Atlas fit
or evidence of persistent latent-world reasoning. The ten NanoHotpotQA test IDs
come from the existing deterministic SHA-256 split and have appeared in earlier
retrieval diagnostics. They are joined by ID to answer and support labels in
the [official HotpotQA dev file](https://github.com/hotpotqa/hotpot); the local
file is pinned by SHA-256
`4e9ecb5c8d3b719f624d66b60f8d56bf227f03914f5f0753d6fa1b359d7104ea` and its
expected format is described on the [dataset mirror page](https://huggingface.co/datasets/RAGLAB/data/blob/main/eval_datasets/HotPotQA/hotpot_dev_distractor_v1.json).
All 20 NanoHotpotQA qrel passages were checked against the corresponding two
official supporting paragraphs. No qrel labels or answer text were exposed to
the planner or route backend.

Both arms use the same local Qwen3-0.6B planner and answerer, frozen Atlas,
Qwen dense plus BM25 reciprocal-rank fusion, three search routes, and a maximum
of seven exact search reads. The Atlas arm additionally reads up to three map
references and sends the orientation plus those passages to both planner and
answerer. Its map calls are additional cost; this holds the search allowance
fixed rather than total calls. The full runner records actual prompt hashes,
source spans and returned-text hashes, per-lane evidence costs, and model/tool
tokens. All 166 source-span hashes matched the returned text hashes. The
answerer used deterministic decoding with a 1,024-token cap; an unfinished
`<think>` generation is scored as an empty answer, not as a partial reasoning
trace.

| Measure | Search only | Atlas to planner and writer |
| --- | ---: | ---: |
| Mean Hotpot token F1 | 0.607 | 0.233 |
| Exact matches | 5/10 | 2/10 |
| Mean support-qrel recall among opened sources | 0.70 | 0.45 |
| Complete answers | 9/10 | 9/10 |
| Mean tool calls | 9.9 | 13.7 |
| Mean input plus output model tokens | 1,615 | 2,979 |

Atlas had zero support-qrel passages among its 30 representative map reads.
The map arm's search component opened 9 of the 20 annotated support passages,
compared with 14/20 for search only. Per-task Atlas F1 wins/ties/losses were
0/5/5. The map context added a mean 547 standalone tokenizer tokens; its exact
map reads averaged 1,367 evidence-meter tokens. These costs overlap in the
final prompts and should not be added as if disjoint. This ten-query family is
small and previously used, so these are descriptive development results, not
a confirmatory estimate. Since the Atlas arm also changes generated queries,
the retrieval difference does not isolate map geometry by itself: the
map-conditioned planner changed its three-query list on 8/10 tasks. Both arms
produced a parseable plan on only 6/10 tasks, with deterministic fallback
queries used otherwise. Support-qrel recall fell on 4 tasks, rose on 1 and was
unchanged on 5. The scores use answer-string exact match/token F1; no
independent blind grader was run.

A post-hoc split of the five F1 losses helps locate the observed failure modes.
In three, Atlas opened fewer source IDs matching the frozen support qrels. In
one, it opened the same two qrel sources as search only, but changed a partially
correct answer (`Doug Liman`) to an unrelated person named in its map examples;
the selected writer-hidden replay restored the search-only prompt and answer.
In the remaining loss, Atlas opened more qrel support (0.0 to 0.5 recall), but
both answers remained incorrect. A fourth task had lower qrel recall under
Atlas but tied at zero F1, so its retrieval loss did not change the measured
answer score. This is a small descriptive attribution using support labels as
retrieval diagnostics, not semantic proof that the opened sources were
sufficient or causal evidence that the map caused each answer change.

A selected one-task writer-hidden counterfactual is in
`results/joint_corpus_hotpot_writer_hidden_counterfactual_v1.json`. On that
task, the blind and Atlas planners produced identical queries, and both search
arms opened the same six passages. Hiding all Atlas material from the final
writer reproduced the search-only writer prompt SHA-256 and answer exactly;
including the three map passages changed the answer to an unrelated person
named by those passages. This is a useful transport warning for that case; it
removes both the orientation and map-reference text, so it is not the same
intervention as the orientation-only factorial below. Keep exact search reads
authoritative and do not treat representative map passages as answer evidence
without query-local support.

## Writer-only fixed-evidence factorial

To separate the opened passage set from orientation conditioning, I replayed
the same ten saved tasks without planner calls or dense/BM25 search. Each of
the four cells uses an exact saved read sequence and crosses it with no map or
an orientation-only map (orientation text and latent-area counts, with no
representative passage text). The search-evidence sequence is the saved
search-only writer input. The Atlas-evidence sequence is the saved Atlas map
references plus its search reads. A fifth historical anchor reuses the
original full map-plus-examples result. Both historical prompt hashes and all
ten reconstructed full map-context hashes matched their saved receipts before
new generation; the three new cells per task use the same deterministic local
Qwen3-0.6B writer. The search-evidence/no-map cell and original full-map anchor
reuse saved outputs, so only 30 new generations were needed. No labels or
answers were exposed to the writer.

| Writer condition | Mean token F1 | Exact matches | Complete answers |
| --- | ---: | ---: | ---: |
| Search evidence, no map | 0.607 | 5/10 | 9/10 |
| Search evidence, orientation only | 0.540 | 5/10 | 9/10 |
| Atlas-opened evidence, no map | 0.167 | 1/10 | 8/10 |
| Atlas-opened evidence, orientation only | 0.178 | 1/10 | 9/10 |
| Original full Atlas map plus examples (historical) | 0.233 | 2/10 | 9/10 |

With the map absent, swapping in the Atlas-opened passages lowered F1 by 0.440
on average (0 wins, 5 ties, 5 losses). Orientation-only context barely changed
the Atlas-evidence result (+0.011 mean F1; 1 win, 8 ties, 1 loss). With search
evidence held fixed, orientation lowered F1 by 0.067; that is one task change
and nine ties. The original full map context was mixed: it rescued one answer
that the Atlas-evidence/no-map writer missed, while on the selected comparison
task the map examples again redirected the writer away from `Doug Liman`.
These distinctions indicate that this pilot's main measured gap is the
answer-visible evidence sequence; map context has sparse, task-specific
effects. The result does not establish semantic evidence sufficiency or a
general causal map effect.

This is still exploratory, not confirmatory: it reuses the same ten queries
from prior diagnostics, uses answer-string EM/token F1 rather than an
independent semantic grader, and inherits the Atlas evidence-selection
confound. The run made 30 new writer generations in 341 seconds (40,048 input
and 14,253 output tokens), with a 3.16 GB CUDA peak; it made zero dense/BM25
search calls. It did reconstruct ten local Atlas orientations and verify 30
map-reference reads. Per-cell evidence and model-token caps were enforced.
Full prompt, source-span, model, dataset, and compute receipts are in
`results/joint_corpus_hotpot_writer_only_factorial_v1.json`.

Reproduce with the same local pinned artifacts and the answer JSON at its
default temporary path:

~~~powershell
.\.venv\Scripts\python.exe -B -m experiments.joint_corpus_v1.writer_only_hotpot_factorial `
  --device cuda `
  --output experiments\joint_corpus_v1\results\joint_corpus_hotpot_writer_only_factorial_v1.json
~~~

Reproduce the regression checks and ten-task run after placing the verified
HotpotQA dev JSON at
`$env:TEMP\lsr_joint_corpus_hotpot_eval\hotpot_dev_distractor_v1.json`:

~~~powershell
.\.venv\Scripts\python.exe -B -m unittest experiments.joint_corpus_v1.test_task_level_hotpot_pilot -v
.\.venv\Scripts\python.exe -B -m experiments.joint_corpus_v1.task_level_hotpot_pilot `
  --output experiments\joint_corpus_v1\results\joint_corpus_hotpot_task_level_fixed_search_v1.json
.\.venv\Scripts\python.exe -B -m experiments.joint_corpus_v1.task_level_hotpot_pilot `
  --limit 1 --hide-map-from-writer `
  --output experiments\joint_corpus_v1\results\joint_corpus_hotpot_writer_hidden_counterfactual_v1.json
~~~

The runner refuses an answer file with a different checksum and verifies the
frozen Atlas generation, source snapshot, model snapshot, and embedding caches
before use. The task-level test is weaker than a cross-document discriminator.
The frozen-map MuSiQue transfer diagnostic below now tests candidate-pool
reranking on a larger public dev slice, but it does not test corpus-wide
retrieval or answer generation. See the [MuSiQue paper](https://aclanthology.org/2022.tacl-1.31/)
and the independent admission/attribution review in
`experiments/atlas_lane/derivations/ITER2_ADMISSION_AND_ATTRIBUTION_REVIEW.md`.

~~~powershell
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.harness_loop `
  --atlas-root "$env:TEMP\lsr_joint_corpus_atlas_v2" `
  --generation-id 1796153342441053800-2ee12c40c1fe `
  --obligation-manifest experiments\joint_corpus_v1\examples\demo_obligation_manifest.json `
  --query "Which evidence links the policy change to the reported outcome?" `
  --query "What alternative explanation or conflicting finding is present?" `
  --read-orientation-per-view 1 --device cuda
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

## Frozen-map MuSiQue transfer diagnostic

This experiment applies the already-fitted rank-128 joint map to MuSiQue
without refitting it. The map was fit by unsupervised reconstruction of
SciFact, NFCorpus, and NanoHotpotQA passage embeddings. The MuSiQue dev file is
pinned to Hugging Face dataset revision
[`763b65f844118a148e92bb88e7de5cb191b4c5dc`](https://huggingface.co/datasets/dgslibisey/MuSiQue/blob/763b65f844118a148e92bb88e7de5cb191b4c5dc/musique_ans_v1.0_dev.jsonl)
with SHA-256
`15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b`.
The first 150 file-order rows are excluded because the earlier repository
preparation path defaulted to that prefix. The remaining 2,267 public
development tasks contain 45,316 candidate-paragraph occurrences, about 20
per task, and 19,544 unique passages.

The encoder and ranker receive only each question and its supplied paragraphs;
the candidate set is never searched beyond that per-question pool. Gold
support labels are attached only after dense, frozen-map, and random-projection
rankings have been computed. We compare normalized dense Qwen3 dot products
with the frozen rank-128 codes (stored fp16 and promoted to fp32 for scoring),
plus 100 same-mean, same-rank random orthogonal projections. The live encoder
configuration is checked against the map's frozen embedding recipe. No answer
generation or relevance-guided fitting occurs.

We flag a task if any candidate passage matches a map-fit passage by normalized
text, an exact title-to-fit-text-first-line proxy, or five-word-shingle Jaccard
at least 0.80. This screen marks 40/2,267 tasks; the primary source-disjoint
slice contains 2,227 tasks and 6,015 support passages. Four tasks have a
support passage flagged by the same screen. The title match is only a text
prefix proxy, not authoritative page identity. This remains a reused public
dev benchmark, and exposure during Qwen pretraining cannot be ruled out.

| Cutoff | Dense support recall | Rank-128 recall | Dense complete-support rate | Rank-128 complete-support rate | Dense top-k items retained |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.6088 | 0.5807 | 0.2726 | 0.2434 | 0.7803 |
| 8 | 0.7737 | 0.7689 | 0.5195 | 0.5182 | 0.8329 |
| 16 | 0.9430 | 0.9441 | 0.8545 | 0.8621 | 0.9330 |

At four passages the projected map loses 2.81 points of support-row recall
and 2.92 points of complete-support tasks. A paired bootstrap over connected
components of shared support-page titles gives query-macro recall change
−0.0286 (95% interval −0.0391 to −0.0109) and complete-support change −0.0292
(−0.0468 to −0.0034). At eight passages the corresponding query-macro change
is −0.0053 (−0.0177 to 0.0144) and complete-support change is −0.0013
(−0.0297 to 0.0428), both intervals including zero. The largest support-title
component contains 673 of the 2,227 tasks, so these are conditional
cluster-bootstrap intervals, not independent-task guarantees. The k=16 values
are point estimates only; they show slight measured gains while retaining
93.3% of dense top-16 items.

On the source-disjoint slice, the frozen PCA map exceeds all 100 random maps
for support recall and dense-top-k retention at k=4 and k=8. For example, at
k=8 PCA support recall is 0.7689 versus random-map mean 0.7322 (2.5th–97.5th
percentiles 0.7194–0.7477), and PCA retains 0.8329 of dense top-8 items versus
random mean 0.7499 (0.7429–0.7569). These percentiles describe this finite
projection-control set; they are not task-level significance tests.

The result supports a narrow conclusion: this frozen learned subspace carries
more useful signal than these same-rank random subspaces on this supplied-pool
reranking test, but it does not beat dense Qwen when only four or eight items
can be kept. At sixteen it is close to dense and still discards about 6.7% of
dense top-16 items. This diagnostic does not establish Atlas routing, improved
answers, or clean held-out generalization. The separate global-union test
below measures candidate discovery directly and finds a substantial gap to
dense Qwen.

The original embedding pass processed 2.446 million token positions in 565
seconds on an RTX 5070 Laptop GPU; total experiment time was 581 seconds.
After fixing a filtered-group bootstrap point-estimate bug, cached-embedding
replay reproduced every dense/PCA metric and random-map receipt, while the
corrected k=4 bootstrap point estimates now agree with their filtered groups.
The saved JSON includes task-level metrics, overlap counts, random-map hashes,
embedding/runtime receipts, and the current implementation hash.

To reproduce, download the pinned data and verify its checksum before running.
The local pinned Qwen3 model, fit corpora, map manifest, and Python environment
must also be available to the runner:

~~~powershell
$datasetPath = Join-Path $env:TEMP 'musique_ans_v1.0_dev.jsonl'
$resultPath = Join-Path $env:TEMP ("joint_corpus_musique_transfer_reproduced_{0}.json" -f [guid]::NewGuid().ToString('N'))
$expectedDatasetSha = '15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b'
Invoke-WebRequest `
  -Uri 'https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/763b65f844118a148e92bb88e7de5cb191b4c5dc/musique_ans_v1.0_dev.jsonl' `
  -OutFile $datasetPath
if ((Get-FileHash $datasetPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedDatasetSha) { throw 'MuSiQue checksum mismatch' }
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.musique_transfer_eval `
  --dataset $datasetPath `
  --output $resultPath `
  --random-maps 100 --device cuda
~~~

## Global MuSiQue candidate-union search

To test candidate discovery beyond the reranking result above, I froze the same
map and scored each clean MuSiQue question against one shared union of all
paragraphs contributed by the source-disjoint tasks. The screen uses the same
exact-text, title-prefix proxy, and five-word-shingle rules as the reranking
assay. It leaves 2,227 queries, 44,516 paragraph occurrences, and 19,122
unique global documents. The 6,015 labeled support passages are included in
that union. Here, "source-disjoint" means passing this text-overlap screen; it
does not verify authoritative source lineage or rule out unobserved
duplicates. This is a joint index over MuSiQue's supplied development
paragraphs, not the full Wikipedia corpus.

The dense baseline and rank-128 arm search the same entire union with each
query. Dense uses full-precision normalized Qwen inner products; the frozen
map uses the same centered rank-128 projection, fp16 document codes, and raw
inner-product score as the joint-corpus retrieval path. There is no map refit,
query-specific candidate restriction, answer generation, or label input to
ranking. Cutoff 20 is primary because it matches the original pool size;
cutoff 100 is secondary.

| Global cutoff | Dense known-support recall | Rank-128 known-support recall | Dense complete-known-support rate | Rank-128 complete-known-support rate | Rank-128 overlap with dense top-k |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 0.6362 | 0.5091 | 0.3305 | 0.2088 | 0.5403 |
| 100 | 0.7754 | 0.6775 | 0.5366 | 0.4095 | 0.5783 |

At k=20 the map loses 12.72 percentage points of support-row recall and
12.17 points of query-macro recall. The paired support-title-cluster bootstrap
for query-macro change is −0.1215 (95% interval −0.1350 to −0.0965); the
complete-support change is −0.1217 (−0.1455 to −0.0873). At k=100 the
query-macro change is −0.0890 (−0.1014 to −0.0663), and complete-support
change is −0.1271 (−0.1526 to −0.0887). Both intervals exclude zero. The
bootstrap has 315 connected components; the largest contains 673 of 2,227
queries, so the uncertainty is conditional on this support-title clustering.

The map's top-20 contains only 54.0% of dense Qwen's top-20 items; at top-100
the overlap is 57.8%. Thus this frozen projection does not qualify as a
stand-alone global source-ranking or candidate-pruning operator at either
cutoff, even though the previous per-question reranking test was near dense at
k=8. This is consistent with the map preserving broad corpus variance better
than random projections while losing query-local discrimination needed to
find the right documents.

This is not the owner's full product loop. The direction on `research-review`
is to render a local map first and then give map-first and blind arms the same
full search budget; cloud models may not read the map at serving time. This
retrieval-only diagnostic does not measure whether locally rendered map
context helps the harness formulate better searches or ground its final
answer. It says the frozen PCA score alone should not be the candidate gate.

Interpret the metric as **known-support recall**. MuSiQue labels mark supports
inside each task's original pool; passages contributed by other tasks are
unjudged, not confirmed negatives. The result therefore cannot support
precision, absence, or answer-quality claims. It is also a reused public dev
benchmark with unknown Qwen pretraining exposure. It establishes only that,
on this bounded union, the frozen map trails full dense Qwen in finding the
annotated supports. The result JSON retains per-task support hits at the
bootstrapped cutoffs, all aggregate cutoffs, paired intervals, ID hashes, and
runtime/cache receipts.

The cached embeddings were reused, so this global ranking pass took 1.25
seconds after audit/model setup and stayed at 57 C peak GPU temperature. To
reproduce the global-union run with the same pinned inputs:

~~~powershell
$datasetPath = Join-Path $env:TEMP 'musique_ans_v1.0_dev.jsonl'
$resultPath = Join-Path $env:TEMP ("joint_corpus_musique_global_{0}.json" -f [guid]::NewGuid().ToString('N'))
$expectedDatasetSha = '15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b'
if ((Get-FileHash $datasetPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedDatasetSha) { throw 'MuSiQue checksum mismatch' }
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.musique_global_union_eval `
  --dataset $datasetPath `
  --output $resultPath `
  --device cuda
~~~

## Fixed dense-plus-map rank fusion

The global-union run above shows that rank-128 PCA alone is a weaker global
ranker. This exploratory follow-up tests one conventional way it might still
help: combine the dense-Qwen and frozen-map rankings with unweighted
reciprocal-rank fusion (RRF), with the constant fixed at 60 before evaluating
this fusion run. The MuSiQue qrels had already been examined in the preceding
experiment, so this is not a blind confirmation or untouched holdout. The map
is an additional vote; dense search remains available.

For each question, both arms rank the same entire 19,122-passage union and
return their top 512 IDs. Truncated-list RRF uses 1/(60 + one-based rank) for
items in those lists and assigns zero score outside their union. The reported
top 100 is exact for this specified truncated-list score: at least 512
passages have positive scores. This is not ordinary full-list RRF, which
would retain nonzero contributions from ranks beyond 512. Ties are broken by
global document ID. Support labels are mapped only after all rankings are
frozen. There is no learned fusion weight, query-specific candidate
restriction, or answer generation.

| Cutoff | Dense known-support recall, micro | Dense+map RRF recall, micro | Dense query-macro recall | RRF query-macro recall | Dense complete-known-support rate | RRF complete-known-support rate | RRF overlap with dense top-k |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.4530 | 0.3902 | 0.4832 | 0.4221 | 0.1293 | 0.0921 | 0.7153 |
| 8 | 0.5415 | 0.4776 | 0.5726 | 0.5107 | 0.2173 | 0.1693 | 0.7272 |
| 16 | 0.6158 | 0.5616 | 0.6446 | 0.5930 | 0.3044 | 0.2524 | 0.7373 |
| 20 | 0.6362 | 0.5882 | 0.6643 | 0.6178 | 0.3305 | 0.2806 | 0.7410 |
| 100 | 0.7754 | 0.7495 | 0.7928 | 0.7710 | 0.5366 | 0.5007 | 0.7833 |

The nominal, pointwise paired support-title-cluster bootstrap estimates query-macro support
recall changes of -0.0611 at k=4 (95% interval -0.0748 to -0.0518), -0.0619
at k=8 (-0.0743 to -0.0489), -0.0516 at k=16 (-0.0602 to -0.0421),
-0.0465 at k=20 (-0.0564 to -0.0380), and -0.0218 at k=100 (-0.0269 to
-0.0118). At k=20, complete-known-support
changes by -0.0498 (-0.0657 to -0.0368); at k=100 it changes by -0.0359
(-0.0472 to -0.0162). These conditional intervals use 315 connected support
title components, the largest containing 673 of the 2,227 tasks. These are
pointwise intervals, not simultaneous intervals across cutoffs and outcomes.

This fixed equal-vote truncated-list fusion is a negative result: it harms known-support
retrieval at every tested cutoff. The map's lower-quality ranks displace too
many dense-ranked passages. It does not rule out using a locally rendered
map to orient search before the harness uses its full search budget; it only
shows that this rank-level fusion does not add useful retrieval signal in
this test. Cross-task passages remain unjudged, so these figures do not
measure precision or answer quality. The preceding section's development-set,
pretraining-exposure, and text-only source-screen qualifications apply here.

The run reused the pinned embedding cache and took 13.3 seconds including
setup, with 1.19 GB peak CUDA allocation and 57 C maximum GPU temperature.
To reproduce the fusion result, use the same pinned data and local model/map
artifacts as above:

~~~powershell
$datasetPath = Join-Path $env:TEMP 'lsr_joint_corpus_musique_transfer_v1\musique_ans_v1.0_dev.jsonl'
$resultPath = Join-Path $env:TEMP ("joint_corpus_musique_global_fusion_{0}.json" -f [guid]::NewGuid().ToString('N'))
$expectedDatasetSha = '15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b'
if ((Get-FileHash $datasetPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedDatasetSha) { throw 'MuSiQue checksum mismatch' }
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.musique_global_union_fusion_eval `
  --dataset $datasetPath `
  --output $resultPath `
  --device cuda
~~~

### Full-list RRF check

Review correctly distinguished truncated-list fusion from ordinary RRF over
every item. I reran the evaluator with all 19,122 document ranks per arm; the
separate receipt is
`results/joint_corpus_musique_global_union_full_rrf_v1.json`. This is ordinary
unweighted full-list RRF with constant 60. At k=20 it produces the same
results as the top-512-truncated variant: 0.5882 micro support recall versus
0.6362 for dense, and complete-known-support 0.2806 versus 0.3305. At k=100,
full-list RRF reaches 0.7511 micro recall versus 0.7754 dense; query-macro
delta is -0.0203 (nominal pointwise 95% interval -0.0254 to -0.0108).
Complete-known-support is 0.5038 versus 0.5366, a delta of -0.0328
(-0.0437 to -0.0141). Full-list RRF overlaps 78.4% of dense top-100 items.
Thus accounting for the rank tails changes little and does not reverse the
result. The same-qrel exploratory and unjudged-cross-task qualifications
above apply.

The full-list run took 23.7 seconds total, including 10.4 seconds for ranking,
reused cached embeddings, peaked at 1.19 GB of CUDA allocation, and reached
57 C. Reproduce it by setting the rank depth to the pinned union size:

~~~powershell
$datasetPath = Join-Path $env:TEMP 'lsr_joint_corpus_musique_transfer_v1\musique_ans_v1.0_dev.jsonl'
$resultPath = Join-Path $env:TEMP ("joint_corpus_musique_global_full_rrf_{0}.json" -f [guid]::NewGuid().ToString('N'))
$expectedDatasetSha = '15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b'
if ((Get-FileHash $datasetPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedDatasetSha) { throw 'MuSiQue checksum mismatch' }
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.musique_global_union_fusion_eval `
  --dataset $datasetPath `
  --output $resultPath `
  --rank-depth 19122 `
  --device cuda
~~~

## Corpus-fitted rank-128 PCA control

The frozen map was fit on other corpora. To separate transfer mismatch from a
rank-128 dot-product limitation, this exploratory control refits the same PCA
map on the 19,122 indexed MuSiQue passage embeddings. Fit input is restricted
to those document vectors: no MuSiQue question vector, support annotation, or
qrel enters mean/covariance/eigenvector fitting. The fit uses the same target
documents the index would store, so this is a transductive index-build
diagnostic, not an independent held-out test. The support labels were already
examined in the preceding experiments; the comparison is exploratory.

| Cutoff | Dense known-support recall, micro | Frozen cross-corpus PCA | Target-corpus PCA | Dense query-macro recall | Target-corpus query-macro recall | Dense complete-known-support rate | Target-corpus complete-known-support rate | Target PCA overlap with dense top-k |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 0.6362 | 0.5091 | 0.5508 | 0.6643 | 0.5842 | 0.3305 | 0.2618 | 0.6664 |
| 100 | 0.7754 | 0.6775 | 0.7293 | 0.7928 | 0.7518 | 0.5366 | 0.4899 | 0.7074 |

Fitting on the indexed corpus improves on the frozen PCA map: target-minus-
frozen query-macro recall is +0.0413 at k=20 (nominal pointwise 95% interval
+0.0257 to +0.0531) and +0.0480 at k=100 (+0.0328 to +0.0604). Complete-support
rates improve by +0.0530 at k=20 (+0.0295 to +0.0679) and +0.0804 at k=100
(+0.0520 to +0.1131). Yet target-fitted PCA still trails dense: target-minus-
dense query-macro recall is -0.0802 at k=20 (-0.0918 to -0.0618) and -0.0410
at k=100 (-0.0500 to -0.0265); complete-support changes are -0.0687
(-0.0842 to -0.0477) and -0.0467 (-0.0629 to -0.0211). Intervals use the
same 315 connected support-title components (largest: 673 tasks), are
conditional on this slice, and are pointwise rather than simultaneous.

The target fit explains 65.44% of variance in the indexed document embeddings
and takes 0.31 seconds. This suggests corpus-specific fitting recovers some
of the lost retrieval signal, but variance-preserving rank-128 PCA still does
not preserve enough query-local discrimination to match dense retrieval on
this diagnostic. It does not show the best possible learned joint embedding,
test Atlas orientation, or answer quality. The cross-task-unjudged and public
development-set limitations above still apply.

The run reused the cached embeddings, took 13.6 seconds total, peaked at 1.19
GB CUDA allocation, and reached 52 C. Its result receipt includes the target
map's document-ID hash, task-level outcomes, bootstrap contrasts, and
implementation hash. To reproduce:

~~~powershell
$datasetPath = Join-Path $env:TEMP 'lsr_joint_corpus_musique_transfer_v1\musique_ans_v1.0_dev.jsonl'
$resultPath = Join-Path $env:TEMP ("joint_corpus_musique_global_target_pca_{0}.json" -f [guid]::NewGuid().ToString('N'))
$expectedDatasetSha = '15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b'
if ((Get-FileHash $datasetPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedDatasetSha) { throw 'MuSiQue checksum mismatch' }
.\.venv\Scripts\python.exe -m experiments.joint_corpus_v1.musique_global_union_target_pca_eval `
  --dataset $datasetPath `
  --output $resultPath `
  --device cuda
~~~
