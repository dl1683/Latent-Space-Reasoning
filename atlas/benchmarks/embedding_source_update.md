# Updating the resident source map

Use [SourceMapUpdater](embedding_source_update.py) to avoid sending unchanged
documents through the encoder after additions. Construct it **before** the
first change. It retains a private copy of the binary codes, center and
rotation, plus a digest layout for the current and center-setting sources.
The default constructor discards dense vectors. The optional
[`centered` writer](#recenter-from-retained-source-vectors) keeps one per
source so edits and withdrawals can update the mean from changed files alone.

```python
from atlas.benchmarks.embedding_source_update import SourceMapUpdater

writer = SourceMapUpdater(bank, encode_documents)
atlas.maintain(add_or_edit_sources=new_items, persist_dir=directory)
bank, work = writer.refresh(atlas, all_current_sources)
pairs = bank.read(fresh_ledger, question, encode_query(question))
```

Use the same authorization and encoder as the [initial build](embedding_source_map.py).
By default the full corpus is verified and scanned for heading links at each refresh.
An added or edited source is encoded in full. Editing or removing an original
contributor forces a full refit. Pass `refit=True` to reset the center
explicitly. Export and restore the returned bank as usual. After restart a
new updater conservatively considers all restored sources contributors.
The caller must retire old private artifacts and replace the writer on any
authorization or encoder change. A failed refresh does not roll back Atlas.

## Recenter from retained source vectors

Use this path for frequent changes to the original corpus when there is
room for private writer state. Build once from the same verified input
as the serving map. Keep the writer cache separate from serving artifacts.

```python
from atlas.benchmarks.embedding_source_map import prepare
from atlas.benchmarks.embedding_source_update import SourceMapUpdater

prepared = prepare(atlas, directory, initial_sources, encode_documents)
bank, writer = SourceMapUpdater.centered(prepared, encode_documents,
                                         index_sources=initial_sources)
del prepared
blob, proof = writer.export_cache(runtime_sha256=runtime)
```

On restart, restore against the same persisted Atlas generation before
applying the next edit. Keep the receipt and runtime SHA-256 independently
trusted. Bind the runtime to the exact encoder, preprocessing, tokenization,
pooling and numeric settings. Rebuild on a change in authorization or recipe.

```python
from atlas.engine import Atlas

atlas = Atlas.load(directory, atlas_encoder)
bank, writer = SourceMapUpdater.restore_cache(
    atlas, directory, encode_documents, blob, receipt=proof, runtime_sha256=runtime)
atlas.maintain(add_or_edit_sources=list(changes.items()),
               withdraw_sources=withdrawals, persist_dir=directory)
bank, work = writer.refresh_delta(atlas, changes)
new_blob, new_proof = writer.export_cache(runtime_sha256=runtime)
```

Supply only the complete bytes of added and edited sources. For withdrawals
alone pass `{}`. Unchanged sources keep their normalized float32 rows.
The writer recomputes the mean, signs and heading links across the new
census. `work.refit` is true and `work.reused_sources` counts retained
source vectors. The refreshed binary codes can change even for those
sources. The work still scales with corpus size. Use `refresh(..., refit=True)`
with all current bytes for a full re-encode.

The private cache holds 16384 vector bytes per source plus heading and
body token fingerprints and framing. Retire earlier copies after changes.
It stores neither original file bytes nor a lexical search companion.
For [hybrid updates](embedding_map_session.md#refresh-hybrid-plans-from-changed-files)
retain the separate search statistics checkpoint and call its refresh
method with the new map and the same changed files.
Atlas maintenance, checkpoint publication and retirement are separate
operations. If refresh fails, retry against the active generation with
the same in-memory writer. An earlier cache cannot restore against a newer
manifest.

### Refit replay after restart

Begin with the 6606-source TRAIN snapshot from
[training_inputs](embedding_hybrid_controls.py) and cached
Qwen3-VL-Embedding-8B NF4 span vectors. Export the writer, reload Atlas
and restore the writer before **each** operation below. Check equality
of the re-exported writer and serving artifacts before maintenance.
Withdraw all 512 CosQA sources. Next, replace the first remaining source
in sorted ID order with the second source's bytes under the first ID.
Finally add back the first 32 entries in sorted CosQA source order.
Compare each new map with a fresh centered build on the same generation.

| Change | Reused source vectors | Span rows requested vs full | Unchanged sources with new codes | Refresh vs full seconds |
|---|---:|---:|---:|---:|
| Withdraw 512 | 6094 | 0 / 6507 | 6094 | 1.35 / 9.61 |
| Replace one | 6093 | 2 / 6508 | 1708 | 1.29 / 11.01 |
| Add 32 | 6094 | 32 / 6540 | 6053 | 1.34 / 9.22 |

All three binary map exports and receipts matched fresh builds exactly.
The initial writer artifact was 112521305 bytes, including 108232704
vector bytes. Recovery from the in-memory blob took 1.65 seconds with
zero document encoder calls. These observations exclude Atlas maintenance,
checkpoint I/O and search rebuilding. Both refresh and full rebuild used
cached vectors. The times do not measure GPU inference. Numeric equality
depends on reproducing the same encoder rows. A changed code means at
least one bit differed. It does not imply a ranking or answer change.

## Changed-source-only refresh

For a frequently growing corpus, build optional private writer postings
while the initial sources are available.

```python
writer = SourceMapUpdater(bank, encode_documents, index_sources=initial_sources)
atlas.maintain(add_or_edit_sources=list(changes.items()),
               withdraw_sources=withdrawals, persist_dir=directory)
bank, work = writer.refresh_delta(atlas, changes)
```

Supply exactly the source IDs with new or changed span layouts and their
complete bytes. Omit withdrawals, which are inferred from the active census.
For a no-op supply an empty dictionary. The updater checks unchanged
manifest digests and span layouts, then verifies only the changed bytes.
If a center contributor changed or was withdrawn, use the ordinary
`writer.refresh(atlas, all_current_sources)` to rebuild the center. A
restart requires rebuilding the optional writer postings to resume delta
updates. Serving from the exported binary map remains independent of them.

The [posting index](embedding_heading_postings.py) stores truncated SHA-256
token fingerprints and positions. Sorted 64-bit prefixes locate occurrences
of the first heading token. The full token sequence is compared using
128-bit fingerprints within a single body. A fingerprint collision could
produce a false link. The serving ledger still verifies source bytes.
Treat the fingerprints as sensitive derived data. The writer discards
removed sources, compacts after 16 blocks, and resolves all headings
against the live blocks so a new ambiguity can invalidate an old link.
This still walks metadata, rebuilds sparse links and copies codes.
It avoids reading or tokenizing unchanged source text during map refresh.
Atlas maintenance itself is a separate operation.

On the same two additions below, initializing the postings took 4.61 s.
Refresh took 1.42 and 2.96 s with cached vectors, excluding Atlas maintenance
and the separate full-scan checks. The optional postings payload grew from
3,389,804 to 4,223,404 to 5,908,032 bytes, excluding Python containers and
IDs. The serving arrays stayed at 2,772,644 bytes on the final corpus.
Process peak working set was 1,177,346,048 bytes during the validation run.
All 861 and then 1,021 directed links and weights matched full scans. All
480 final question read intervals matched the earlier fixed-center run.
Timings are single-run observations with concurrent workstation activity.

## Editing original sources

Build with `SourceMap(prepare(atlas, directory, data, docs), mode="live")`
when source replacement or withdrawal must work on any nonempty snapshot
without a global refit. Use the same writer and delta calls above. Live
mode quantizes each normalized source vector without subtracting a shared
center. The sparse links are still corpus-wide. The new export header
preserves this choice through restart. Existing centered artifacts retain
their original behavior. Converting them requires a fresh live build.

In the combined public TRAIN corpus, sort the source IDs, replace the
first document with the third document's bytes, and withdraw the second.
Then revert both changes. This deliberately introduces and resolves a
duplicate title. Each step reused 5,292 rows. The two updates requested
one and three cached 8B span vectors respectively. Both serialized maps
matched independent live builds byte for byte. The revert recovered the
original binary blob. No retrieval quality during the temporary edit was
measured. The measurements below follow the revert and restart.

| Mode | 2Wiki sentences /400 | MuSiQue paragraphs /80 | Float discoveries retained |
|---|---:|---:|---:|
| Default centered binary | 317 | 52 | 61/61 and 24/25 |
| Live binary | 315 | 50 | 60/61 and 23/25 |
| Live with estimated query offset | 314 | 47 | 60/61 and 22/25 |

The experimental offset used the inverse rotation of the signed column
means scaled by sqrt(pi / (2 * 4096)). This approximation did not justify
its added state. The live reader gained nine complete questions and lost
eleven against centered binary on 2Wiki, and gained one and lost three on
MuSiQue. Against the fixed lexical baseline below it gained 75 and lost
37 on 2Wiki, gained 17 and lost five on MuSiQue. The live map spent
3,040 calls / 1,016,183 bytes and 565 calls / 225,399 bytes respectively.
Its serving arrays use the same 2,772,644 bytes as centered binary.
Use the default for read-mostly corpora. These comparisons use the same
previously examined development questions, not a new evaluation set.

## Measured additions

On the existing public TRAIN replay, start with the pooled 3,200 sources,
append the fifth 800 and then the 1,294 MuSiQue sources. The two updates
requested 863 and 1,342 span encodings, reusing 3,200 and 4,000 source rows.
The callbacks loaded cached Qwen3-VL-Embedding-8B outputs. They did not run
a fresh model. A second run took 4.72 and 7.03 s for refresh alone,
excluding Atlas maintenance. Peak Windows process working set through
building, updating and verifying was 1,176,981,504 bytes, including the
Python runtime, dataset loading, writer, Atlas and transient buffers. This
excludes the encoder. Serving vectors, center, rotation and sparse links
alone cost 2,772,644 bytes. The two sizes answer different questions.

For the same final generation a fresh fit changed 1.44% of code bits.
Link arrays matched. The incremental bank changed verified interval sets
on 102/400 2Wiki and 17/80 MuSiQue cases vs refit, with no change to
which questions had complete evidence. This is one growth order and
two additions. Edit and withdrawal behavior was tested on fixtures.

## Matched discovery audit

Use the 5,294-source replay, input order and labels in
[embedding_source_map](embedding_source_map.py). Collect the per-question
intervals from the incremental reader under `fixed` and a new fit under
`refit`. Call `embedding_map_audit.controls(data, cases)` on the same
merged corpus and `compare(labels, changed, baseline, maps, updates)` on
each dataset slice, with maps from the original replay. Every arm is
capped at eight verified opens and 3,072 bytes. The ordinary lexical
two-pass baseline and additional lexical + heading control were
[fixed before the control run](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7737201822).
Earlier aggregate scores were known. These are exploratory data.

[Reviewer audit](discovery_audit.py) counts a novel pair when even combining
both lexical arms' verified bytes cannot cover that question's labeled
intervals for the source. This union is retrospective. Retained counts
the same question-source identities as the full-precision discoveries.
All map arms include heading expansion. W/L is vs ordinary search.

| Data | Map | Complete | W/L | Novel pairs | Retained from float | Off-support bytes |
|---|---|---:|---:|---:|---:|---:|
| 2Wiki | Float | 320/400 | 75/32 | 61 | 61/61 | 652778 |
| 2Wiki | Rank 512 | 307/400 | 72/42 | 58 | 58/61 | 663655 |
| 2Wiki | Binary refit | 317/400 | 74/34 | 61 | 61/61 | 659875 |
| 2Wiki | Binary incremental | 317/400 | 74/34 | 61 | 61/61 | 661010 |
| MuSiQue | Float | 50/80 | 16/4 | 25 | 25/25 | 167846 |
| MuSiQue | Rank 512 | 48/80 | 15/5 | 23 | 23/25 | 168613 |
| MuSiQue | Binary refit | 52/80 | 18/4 | 26 | 24/25 | 167147 |
| MuSiQue | Binary incremental | 52/80 | 18/4 | 26 | 24/25 | 167326 |

Ordinary search completed 277 sentence sets on 2Wiki and 38 paragraph
sets on MuSiQue. Where it already covered one support but missed another,
the incremental map completed 70/115 and 16/33. It recovered 109 and 30
previously unopened supports, finished 4 and 0 partial ones, and lost
48 and 6 previously covered supports. Of its novel pairs, 57 and 26 were
untouched by both lexical controls. It spent 3,008 calls / 1,042,578 bytes
and 548 calls / 228,699 bytes respectively. Ordinary off-support byte
counts were 681,220 and 171,687. These controls do not isolate implicit
reasoning from dense matching or explicit links. No answer generation
was graded.
