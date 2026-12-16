# Qwen3-8B recurrent memory on CPU

The [private reader](native_nf4.py) streams the frozen Qwen3-8B
`b968826d9c46dd6066d109eabc6255188de91218` snapshot one tensor at a time.
All 252 attention and MLP linear projections use double-quantized NF4
with BF16 compute. Embeddings, head and norms stay BF16. Decoder rotary
buffers stay FP32. The reader refuses to claim a dense KV fingerprint.
Use only trusted local files and a fresh dedicated process. This loader
has no GPU path.

The original additive adapter cast activations to the storage dtype of
the key weights. For packed codes this produced unsigned bytes and lost
the writer gradient. The output projection also tried to use the packed
codes as a dense matrix. Use the floating compute dtype and the bias-free
output module on the packed path. The ordinary dense path continues to
omit the donor bias, which the base attention already applied.

## Measured checks

On Windows CPU with torch 2.12.0+cu130, transformers 5.12.1,
bitsandbytes 0.50.1, accelerate 1.15.0 and safetensors 0.8.0:

* At donor layer 17, the packed and explicitly unpacked BF16 versions
  of the same NF4 weights gave identical memory K/V, output, and
  gradients for query, slots, bridge weight and bias, roles and gates.
  Set ATLAS_QWEN3_8B to the snapshot folder for test_native_nf4.py.
  This only checks the quantized implementation against its own decoded
  weights. It does not estimate quantization error vs the original model.
* A standard quantized loader crossed the 14 GiB process budget and the
  watchdog terminated it. With the streaming loader, the full 36-layer
  public_inputs check took 141.6 seconds including load and peaked at
  8.39 GiB. Write the 325-token prefix once, then use answer_loss on the
  first case with no corpus prefix, the chat sink plus question suffix,
  and eight 1,024-dimensional slots. Loss was 11.44218. Max absolute
  gradients were 0.625 for seeds, 6.26966 for projection and 59.61108 for
  the transition. All four gate and bridge weight gradients were nonzero.
  This is a connectivity check, not a full gradient parity test.
* One paired AdamW step on 40 whole passages took 565.1 seconds including
  load and peaked at 9,865,236,480 bytes. Six recurrent writes covered
  2,956 tokens including repeated headers. Backward reused all six frozen
  prefills (435,879,936 bytes). Both arms updated. Gradient norms before
  clipping were 18.5531 with memory and 14.3721 for the independent
  reader. Pre-update pooled losses were 2.156512 and 2.087172 respectively.
* The private 218,470,968-byte safetensors file contains the writer,
  four adapters and independent transition. No donor weights or training
  text. All 23 tensors changed, were round-tripped at save time and
  restored exactly in a separate process. The file excludes optimizer
  state and cannot reproduce a resumed Adam trajectory.

## Reproduction

Use the same pinned MuSiQue TRAIN file as [the continuation
panel](native_shared_lead.py). Training uses only indices 48 and 118
of the existing 120-record development fit. These are the two shortest
eligible two-hop records under framed token length. Sort their combined
inventory by SHA-256 filename. Verify the annotated first passage and
append its full bytes to the question. The remaining positive competes
against that record's own 18 distractors in the pooled contrastive loss.
Serving must rank all 39 unopened candidates. The other question's
inventory remains unjudged at training time. No swap panel labels enter
the fit.

Use a two-thread CPU environment with CUDA hidden, local files only,
tokenizer parallelism disabled and a separate watchdog. This run checked
AC power, at least 14 GiB system memory available, process RSS at most
14 GiB and a 30-minute deadline every 400 ms. The functions below rely
on caller admission. Guard both model load and execution.

```python
import torch
from atlas.benchmarks.native_nf4 import NativeNF4Reader
from atlas.benchmarks.native_nf4_fit import components, training_inputs, step, restore, qualify

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.manual_seed(712)
reader = NativeNF4Reader(snapshot, device="cpu")
inputs = training_inputs(musique_path)
fit = components(reader)
receipt = step(fit, inputs, new_private_folder)
```

In a new process repeat setup through reader construction. Supply the
trusted digest returned by the original run separately from the files.

```python
fit = components(reader)
restore(fit, private_folder, expected_sha256=trusted_digest)
rows = qualify(fit, musique_path, before=admit_rank)
```

The local run had input SHA-256
`8e59616302a9558260a26c10e3c76b384fcf30b8aeb9dd4b0f901a4a7f014b2c`
and weights SHA-256
`f934aae061cb637cd582d568de13e2dba31a3dce7b28ac604c01655a8362be89`.
The weights digest identifies this specific artifact. File serialization
and CPU kernels may differ across runs.

## Fresh-process replay on the two training cases

**Stop before the 39-bank swap sweep.** Even on its training examples
the pooled memory reader missed both second passages within the
two-open budget. One update demonstrates a trainable path, with no
evidence of better navigation. The two observations are insufficient
to compare algorithms or reject a longer fit.

The [replay](native_nf4_fit.csv) rebuilt all six windows and reused the
same span table across five arms. Each got the verified starting passage
and one more open, capped at 4,096 bytes together. All three views paid
independently. Only pooled retrieval matches the supervised objective.
Loss is the mean recomputed contrastive loss against the 18 judged
distractors. Ranks count all 39 unopened candidates, starting at one.

| Reader | Mean loss | Pooled ranks | Pooled hits | First hits | Second hits | Pooled bytes |
|---|---:|---|---:|---:|---:|---:|
| Matched slots | 1.792394 | 8, 7 | 0 | 0 | 0 | 1,722 |
| Same transition without slots | 1.950876 | 8, 9 | 0 | 0 | 0 | 1,677 |
| Independently fitted without slots | 1.911604 | 7, 9 | 0 | 0 | 0 | 1,677 |
| Fixed pause with slots | 1.983966 | 9, 2 | 0 | 1 | 0 | 1,406 |
| Fixed pause without slots | 2.058987 | 3, 1 | 1 | 0 | 1 | 1,047 |

The fixed pause repeats the last prompt embedding at both positions.
Slot-free arms still use the corpus value table. Replay took 583.4 s
including donor load, with peak RSS 9,007,009,792 bytes. Before scaling,
measure where the better judged loss fails to improve the open decision.
In particular, distinguish outranking by the same record's distractors
from outranking by unjudged passages in the other record.

## Does including all 39 choices in the training cutoff fix the misses?

**Neither target reached the first position.** Keeping the pooled
readout, seed, fit records, initial recipe and one-step budget fixed,
we ran a fresh fit with `training_inputs(musique_path, one_read=True)`.
Both fitted arms retained their 18 labeled distractors. The existing
ValueIndex read-limit term adds the positive part of the gap between
the best competitor and target, divided by 0.07. Exclude the verified
lead. Detach the competitor score so only the positive receives this
extra gradient. The identity of the top competitor still affects which
updates are active. All possible second reads fit the byte cap.

| Pooled decision | Baseline ranks | Cutoff ranks | Baseline mean judged loss | Cutoff mean judged loss |
|---|---|---|---:|---:|
| Matched slots | 8, 7 | 7, 7 | 1.792394 | 1.770598 |
| Same transition without slots | 8, 9 | 7, 9 | 1.950876 | 1.941411 |
| Independent transition without slots | 7, 9 | 7, 9 | 1.911604 | 1.917232 |
| Fixed pause with slots | 9, 2 | 6, 2 | 1.983966 | 1.981583 |
| Fixed pause without slots | 3, 1 | 3, 1 | 2.058987 | 2.058987 |

The [paired rows](native_nf4_cutoff.csv) report post-update judged
loss on the same scale for both fits. Margin is the target cosine
minus the highest other unopened cosine. On question 0 the matched
margin moved from −0.03286 to −0.01619. One judged distractor and six
unjudged passages initially outranked the target. The cutoff removed
one unjudged passage from that count. The same rank gain occurred
without slots. On question 1 all six passages ahead of the target
were judged distractors under both fits. Its margin barely moved
(−0.04984 to −0.04891). Neither learned arm had any individual step
hits. Two training cases cannot establish generalization.

For scale, BM25 over the same 40 whole documents with stable filename
ties and the same verified lead and one further open ranked the targets
4/4 for question alone, 1/11 for lead alone and 1/9 for follow_prompt.
Only the latter two recovered question 0. These lexical references
cannot substitute for a strong text re-encoder.

The CPU run used an in-process cache of the six frozen prefills keyed
by exact token IDs. PairedReader implements this for the exclusive
single-corpus experiment. Use it in place of NativeNF4Reader above.
After step, qualify the new fit, remove the gated reader hooks, then
create fresh components on the same donor, restore the baseline and
qualify again. Recompute all learned writes and readouts. Dispose of
the reader after both passes. Cache usage was 435,879,936 bytes with
12 hits. All ten baseline rows reproduced every previously recorded
field exactly. End-to-end time was 996 s, peak RSS 10,464,247,808 bytes.
The cutoff artifact SHA-256 was
`eff62513fe02e05d2ffaaf9c3df04a58047e8e3bade5a2859e966bf73340190b`.

## Text re-encoding control and blind harness replay

On the same two exploratory fit questions, a frozen independent text
encoder found the correct first passage for both without any supplied
lead. After reading it, re-encoding the question with that passage found
both remaining targets. Reusing the question vector missed both. This
establishes a useful control on these two examples. It cannot establish
transfer, answer accuracy or a benefit from learned corpus memory.

| Question | First rank of lead | Remaining rank, question | Remaining rank, refined | Refined margin | Total verified bytes, static / refined |
|---|---:|---:|---:|---:|---:|
| 0 | 1 | 4 | 1 | +0.06139 | 590 / 1,172 |
| 1 | 1 | 3 | 1 | +0.05537 | 384 / 457 |

Both refined rankings placed the already opened source above the target
before exclusion. Each second request now passes the verified receipt
in `opened`. The portable reader checks ID, size and digest against the
map before spending the remaining budget. The harness owns real I/O and
verification. A matching request alone cannot prove a read took place.

Use [native_text_control.py](native_text_control.py) on the same local
MuSiQue file. The CPU run loaded only the language trunk from
Qwen3-VL-Embedding-8B revision `2c4565515e0f265c6511776e7193b22c0968ddc7`
using double NF4, BF16 SDPA, left padding, checked untruncated chat frames
and normalized terminal vectors. The three instructions follow
embedding_2wiki. The initial evaluation used 40 documents, two questions
and two verified follow-ups, taking 427.1 s including load and peaking
at 7,131,095,040 bytes. The blind replay reused those exact embeddings
by input text and role. No follow-up was used before the first open.
The 663,191-byte private map contained no passage text. Both Python and
NumPy readers agreed on the next choices. The blind replay used the
dependency-free JSON-lines subprocess with Python -I -S.

```python
from atlas.benchmarks.native_text_control import text_encoder, export_text_map, read_two
from atlas.benchmarks.portable_joint_map import Reader
from atlas.benchmarks.verified_opens import OpenLedger

encode = text_encoder(snapshot, admit_batch)  # receives batch size and padded width
blob, digest = export_text_map(data, encode, runtime=runtime)
reader = Reader(blob, digest=digest, runtime=runtime)
opened = read_two(reader.plan, question, encode, OpenLedger(paths, 2, 4096))
```

Here data maps source IDs to UTF-8 bytes and paths maps the same IDs
to local files. Bind runtime to the encoder revision, prompts and compute
recipe. Pass refine=False for the static control. For an external harness
send vector, opened, limit, kind and remaining max_bytes as one JSON line
per call. Each prior receipt includes id, bytes and sha256.

### Audit of the recurrent reader's misses

For [the review request](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7754546234)
audit_matched reconstructs the four top choices from the frozen public
inventory. Subtracting the lead size from the pooled two-open receipt
left exactly one possible passage each time. Reject ambiguity. On the
Ankara question, the prior matched model selected a Missouri district
(603 bytes) and the cutoff model a South Carolina election (558 bytes).
Both were unjudged and neither supports the question. On question 1 the
choices were United States Congress (641 bytes) and the Missouri district,
both judged distractors. This audit says nothing about the unrecorded
identities of lower-ranked unjudged passages.

### Paired interpretation: positive interaction is not a recovered read

Independent audit of the 20 rows in [native_nf4_cutoff.csv](native_nf4_cutoff.csv).
For each objective and question compare the same fitted memory reader's
feedback and pause arms with their respective slots-off arms. Define the
slot effect as on minus off, and the interaction as feedback slot effect
minus pause slot effect. The separately trained off reader is not part of
this factorial contrast.

| Objective | Question | Feedback margin effect | Pause margin effect | Margin interaction | Complete-set interaction |
|---|---:|---:|---:|---:|---:|
| Judged | 0 | +0.008313 | +0.007629 | +0.000685 | 0 |
| Judged | 1 | +0.013231 | -0.002113 | +0.015344 | +1 |
| Cutoff | 0 | +0.022385 | +0.006809 | +0.015576 | 0 |
| Cutoff | 1 | +0.011252 | -0.002124 | +0.013376 | +1 |

Both apparent positive complete-set interactions are entirely due to
losing the one correct off-pause read when slots are enabled; none of
the feedback arms succeeds. They are not two independent observations
of a recurrent benefit: the same two training cases are reused.
The positive margin interactions do not cross the one-open boundary.
The independent 8B text re-encoder already completes both cases.

The fit uses six position-reset writer windows and eight 1,024-wide
slots, not a single retained exact joint corpus prefill. The per-source
value table pools frozen within-window values. The slot-only result
cannot distinguish compression loss, reader/readout failure and
insufficient training. Before longer fitting, an independently admitted
development diagnostic could use the existing exact-bank NativeSession
(default, without slot_only_max_corpus_tokens), with the same donor,
source bytes, frozen checkpoint and query budget. Compare exact C with
slots off/on and feedback/pause; score ordinary same-donor full-context
answers as well as actual verified continuation choices. If correct
answers are available but pointers are not, repair the readout rather
than training a larger writer. If the exact reader also cannot answer,
do not attribute the result to compression alone. Exact-prefix reuse
is a comparator, not evidence of writable memory. Reuse the current
guarded CPU recipe; no request to reopen a closed line or use the
39-bank panel. The recorded 435,879,936 bytes across six windows
correspond to 2,956 BF16 KV positions (147,456 bytes per position).
A single exact bank should need no more positions than that sum, but
its peak process memory is not bounded by its KV payload; preflight
actual framing and independently admit the longer forward.

For the broader [280-question text frontier](embedding_verified_frontier.md),
the next meaningful target is an early proposal beyond text plus title
links. Of the 74 original text misses, 66 were affordable after the
fixed lead, and early title promotion repaired eight with no losses.
Therefore 58 remaining misses are budget-feasible in hindsight under
the ORIGINAL text call/byte caps (45 of 53 in 2Wiki, 13 of 13 in MuSiQue).
This is an optimistic ceiling, not attainable recall or evidence that
a latent reader can identify those cases. The lead, corpus and original
caps must remain fixed, and the 214 title-assisted successes must
remain in the denominator to measure regressions. The number without
direct title shortcuts is not reported and cannot be inferred from
these aggregates. Do not tune on the cached evaluation subset.

## Exact versus isolated prefill on the two fit cases

The earlier six-window writer placed **both** verified leads in different
windows from their targets. A target's frozen within-window value could
never attend to its lead. A recurrent slot could carry information across
the boundary, and the follow-up prompt also contained the verified lead.
The six-window outcome therefore leaves the full-context question open.

CPU preflight used the pinned Qwen3-8B tokenizer and configuration, the
one-read training inventory and the session's sorted source order. Both
local fit files matched their published SHA-256 digests. No donor weights
loaded or forward executed. Token ranges are zero-based and half-open.

| Case | Lead range | Target range | Original windows, one-based | Follow-up suffix |
|---|---|---|---|---:|
| 0 | [917, 990) | [1575, 1791) | 2 → 4 | 103 |
| 1 | [2325, 2374) | [2817, 2861) | 5 → 6 | 81 |

The canonical prefix is 2,941 tokens, including the three-token header
once. Its little-endian int64 token SHA-256 is
`ff3920e875208bf446f23e2fe56b0c927a62220890526bdca50b4aff7ff68077`.
All 40 pointer spans fall inside their own frames. Repeating the header
per document would cost 3,058 tokens. After removing duplicate headers
the isolated frames concatenate to exactly the canonical IDs.
The old window lengths were 504 × 5 and 436, with 15 repeated header
positions. The exact BF16 KV payload is 433,668,096 bytes. The longer
follow-up plus two private steps and 32 answer tokens fits 3,078 positions.
Neither figure bounds peak process memory.

```python
from atlas.benchmarks.native_nf4_fit import exact_preflight, prefill_visibility

receipt = exact_preflight(musique_path, snapshot)
mask = prefill_visibility(receipt["header"], receipt["frame_lengths"], isolate=True)
```

Use identical absolute positions and one header for both conditions.
Full causal prefill allows 4,326,211 token pairs. Isolation allows
139,448, retaining causal attention to the header and the current
document's whole frame. Both boolean masks survived the installed
Transformers causal mask builder unchanged. This checks mask construction
only. The stock reader still passes no explicit mask during prefill.

For independent review before any model run, apply the masks only to
corpus prefill in separate sessions. Never share the ID-only PairedReader
cache across masks. Confirm visibility at every layer, unchanged header
and first-frame K/V, and an effect on later rows. Keep all corpus rows
visible to the subsequent writer and query. Use the frozen cutoff fit,
compare slots on/off crossed with feedback/pause, and grade the same
two verified opens separately from ordinary donor answers. Isolation
still permits integration at query time. Any difference measures the
additional effect of cross-document prefill on these two fit cases.
This preflight grants no launch or extension to other inventories.

### Visibility wiring for review

`FitVisibilityReader` adds a one-use prefill path for the 2,941 pinned
IDs and the exact 40 frame lengths. It inherits directly from the CPU
NF4 reader. Temporary hooks supply the explicit mask to the decoder and
check the mask at each attention module in order. They are removed before
the writer, prompt and private steps. A failed prefill consumes the reader.

The offline test traces both conditions through the pinned Qwen3-8B
architecture using PyTorch meta tensors. At the scaled dot-product
attention call it checks the actual CPU mask, the causal flag and Q/K/V
shapes, then substitutes a shape-only result. Both masks reached all
36 calls. Removing the mask at layer 17 stopped the trace and left no
prefill hooks. The test computes no attention values and loads no weights.

After separate admission use a fresh FitVisibilityReader per condition
with the preflight receipt and isolate flag. Use components, restore with
expected_sha256=CUTOFF, then qualify under the caller's watchdog. This
selects one exact write and four matched arms per question. The separate
trained_off transition only applies to the old prefix-free query path.
Here off removes global slots while keeping the exact bank accessible.

Compare the private stable and later digests before interpreting paired
outcomes. Stable covers all first-layer keys and values plus the header
and first frame in every subsequent layer. It must agree across arms.
Later covers the remaining rows and must differ to demonstrate any
effect on stored state. Neither digest establishes useful retrieval.
Keep numerical parity checks, ordinary donor answer evaluation and
measured memory use separate from this wiring result.

### Ordinary answers and a conflicting accepted alias

Before generating any answers, audited the pinned TRAIN references against
the 40 actual source texts. After the existing MuSiQue answer normalization,
each accepted answer occurs as a contiguous token sequence in just one
passage, the target. None occurs in the verified lead. Yet a string hit
can be misleading even in the right passage.

* Question 0 asks who was in charge of the birth city. The Ankara
  passage identifies Melih Gökçek as mayor and Mansur Yavaş as his
  challenger in the election described there. The record accepts both
  names. A Yavaş prediction alone gets dataset exact match while
  misidentifying the officeholder described by that passage.
* Question 1 has only the reference 4. The Kansas passage states the
  district count directly. A correct number could still come from
  prior knowledge or chance.

For these two fit cases freeze two views of the same predictions. Report
normalized F1 and exact match against all references and separately
against the primary answer. Flag alias-only exact matches. Primary exact
match is a conservative string check and can miss valid paraphrases.
Inspect the private outputs against the source for any grounding claim.
Never use the references to choose a prompt, lead or model setting.

For separately admitted answer runs only, supply a fresh private list
as `answer_log` to `qualify`. The default still ranks only. Each visibility
condition adds eight greedy generations with no adapters active, no
private latent steps and no answer options. Cross original question vs
question plus one verified lead with absent vs retained bank. Append
`Give only the short answer.` on a new line before the chat tail. Stop at
newline, model stop or 32 tokens. Each call uses a fresh cache fork.
The supplied lead is an oracle intervention. The bank-absent arm with
the lead still has passage text. Compare both bank-absent outputs across
visibility runs as a reproducibility check.

The tokenizer-only replay verified that all four prefix-plus-suffix
sequences equal monolithic tokenization exactly. Suffix lengths in case
order are 31, 109, 33 and 87. The longest answer path needs at most
3,082 positions (2,941 + 109 + 32). Use `grade_answers(path, answer_log)`
after collection. Only aggregate scores should leave the private run.
No generated answer, quality result or model admission is implied.

### Separating the passage table from the query

Changing prefill visibility affects both sides of the final similarity
score. The 40 passage vectors and their mean can change. The two query
value rows can also change because the reader sees a different bank and,
when enabled, different slots. A win from changing both together leaves
the useful component ambiguous.

For each separately admitted exact run, pass a fresh private dictionary
as `readout_trace` to `qualify`. An observer on the final value projection
captures the two private positions. Replaying them must reproduce the
complete live ranking and scores exactly. This adds no donor forwards.
The trace retains the centered table, mean, pointers and eight pairs of
query rows. Keep those tensors private and discard after comparison.

After releasing the readers, call `crossed_reads(path, joint, isolated)`
with the two traces. For each question and each slot/feedback setting,
score both queries against both tables. The table supplies its own mean
for centering the unmodified query. Every combination uses a new ledger
and verifies the same lead and one continuation within 4,096 bytes.
The prompt hash must match the verified lead. Report all four cells.

| Hold fixed | Vary | What the contrast tests |
|---|---|---|
| Final query values | Passage table and its mean | Whether contextualizing the stored index changes the selected evidence |
| Passage table and its mean | Final query values | Whether the reader's response to context changes the selection |

The two matched cells repeat existing observations. The two swaps are
offline interventions. A change only when both sides move together
could indicate compatibility between representations. Score verified
hits separately from rank and margin. The controlled-value test uses
the real 40 source files and deliberately exchanges two coordinates
to test the four cells. It supplies no model quality estimate.

### Check live read identity and separate query centering

Keep the original four cells as the primary comparison. For separately
admitted runs retain both returned qualify lists and their private traces.
Each new trace also records the ordered pair of source IDs actually
opened for each pooled read. Keep those IDs and the value tensors private.

```python
live = joint_results + isolated_results
primary = crossed_reads(path, joint_trace, isolated_trace, live=live)
```

The 16 original conditions must each occur once, with the same checkpoint,
one write and matching bank digests. Each matched replay must reproduce
both source IDs in order, verified bytes, target hit, rank, judged and
unjudged competitors ahead, boundary type and margin. Equal cost or
equal hit status alone could conceal a different missed source. Older
traces without identities can still run the original unchecked comparison.

An optional diagnostic uses the same private captures. With
`split_center=True`, crossed_reads returns 64 rows. The first 32 retain
the original table and its query center together. The extra 32 keep the
stored, normalized passage rows unchanged and subtract the *other*
bank's mean from the captured query before normalization. Compare
isolated_center values at fixed question, arm, isolated_table and
isolated_query. A changed hit in this contrast can arise solely from
the query offset. Conversely, change isolated_table at a fixed center
and query to compare the stored rows, including their original centering.
The off-diagonal combinations are offline interventions and require no
additional donor calls. They do not add independent questions.

The offline controlled-value test on the 40 pinned passages changes
one coordinate of one query center. At least one verified hit changes,
while every replay using the untouched center stays identical. The test
also rejects a changed pooled source ID or margin. This demonstrates
the distinction in the scoring implementation only. It supplies no
measurement of an 8B model effect or new launch authorization.

### Replay after both model processes exit

Use [native_fit_capture.py](native_fit_capture.py) to hand off the private
readout from each separately admitted process. After qualify returns,
call the following once in that process with its own new private path.

```python
from atlas.benchmarks.native_fit_capture import write_capture

pin = write_capture(private_path, readout_trace, results)
```

Keep the returned SHA-256 pin independently with the condition's run
record. The file contains 40 normalized passage rows, the query center,
eight pairs of private value vectors, pointer metadata, prompt hashes,
bank digests and pooled read measurements. It omits model weights,
attention caches, answer text and passage bodies. Retain the original
qualification results separately for step diagnostics and losses.
Treat the captures as sensitive model state. Keep them out of Git.

After both processes exit, replay on CPU using the original pinned
MuSiQue TRAIN file and the two independently recorded pins.

```python
from atlas.benchmarks.native_fit_capture import replay_captures

primary = replay_captures(train_path, (joint_path, joint_pin),
                          (isolated_path, isolated_pin))
```

The reader rejects changed file bytes or reversed visibility conditions.
It restores already normalized rows without another normalization pass.
The default compares all four table/query cells and checks the original
pooled reads. Pass split_center=True for the optional eight-cell replay.
The offline test wrote two controlled captures on the real 40-passage
inventory and reproduced all 64 results exactly in a fresh Python
process. This tests transport and scoring only. No donor was loaded.

### Independent review: qualification versus discovery

Reviewed the exact/isolated prefill path at `93c5671a`, including
`FitVisibilityReader`, `bank_checks`, `qualify` and `crossed_reads`.
The two masks preserve token IDs and positions; the latter replay
correctly crosses the query values with the whole table and its center.
The frozen cutoff is appropriate for an **in-sample mechanism check**
without choosing a new checkpoint. The exact writer now writes once
over the whole bank rather than six recurrent window writes; do not
compare exact versus old windowed loss as a pure prefill intervention.
Within exact mode the two visibility arms do match that writer schedule.
The ordinary 8B FOLLOW control already recovers both targets (2/2).
Thus even perfect exact joint ranking cannot improve two-open complete
coverage on these examples. The qualification can diagnose competence,
not discovery advantage or transfer. Retain the agreed custody, memory
and launch gates. Do not add a new model run to this receipt.

Recomputed the 1,120 rows of [the pair audit](portable_pair_audit.csv)
and 560 rows of [the two-anchor replay](portable_follow_pair.csv), using
only the published development results. Of the 82 two-read gains of
complementary versus dense ordering, 70 were already complete by eight
dense reads. Of the 27 gains at matched two-read cost, 21 were already
complete by eight dense reads. Acceleration is useful but different
from finding evidence the ordinary reader misses. The respective
remaining 12 and six are gross new early completions, not net gains.

| Fixed reference | All 560 | Last 160 |
|---|---:|---:|
| Two-read dense | 229 | 60 |
| Two-read complementary | 292 | 68 |
| Two-read cost-matched complementary | 246 | 62 |
| Eight-read complementary | 445 | 119 |
| Eight-read two-anchor links | 457 | 120 |
| Eight-read cost-matched two-anchor links | 449 | 119 |

The 103 questions needing >2 sources cannot complete at two opens.
Among the 457 two-source cases, 423 had a gold ranked lead; 112 of those
still missed at two reads under both dense and unrestricted complementary
ordering. This is a descriptive candidate diagnostic, not an oracle
feasibility guarantee (the remaining source might not fit or be in the
pool). Reproduction: filter pair rows to missing=0; count dense_2=0
and joint_2=1 (or matched_2=1), then split by dense_8. For the two-anchor
matched comparison, select linked8_full only when linked8_calls and
linked8_bytes are each no greater than the original8 counterparts.
Do not use the observed labels to select a policy.

**Next decision.** Complete only the separately admitted exact
qualification first. If the donor is competent but the reader fails,
the priority is a native readout that locates evidence, not another
independent-vector covariance/projection sweep. In a fresh authorized
development comparison preserve the natural lead, common candidates,
verified receipts and per-case read budgets; include FOLLOW, pair and
two-anchor links as relevant strong controls. Report early savings
separately from full-budget new discoveries, regressions, and wrong-lead
cases. No oracle lead in the headline. An identical reader with isolated
prefill, slots off and feedback paused must establish the joint-state
contribution, not just similarity.

For a later mechanism-specific test, if the exact comparison merits
one, consider cutting only the verified lead's outgoing prefill
connections to other documents while keeping every source visible at
query time. In a causal decoder with token-local non-attention layers,
removing every cross-document attention edge from lead keys to outside
query rows makes outside corpus rows independent of lead content by
layer induction (given fixed positions, lengths, and all other inputs).
Cutting only the lead-to-target edges does not suffice: intermediate
documents can carry the lead signal. The proposed cut isolates prefill
transport from query-time access; the writer can still combine sources
after prefill. This is a conditional architectural argument, not a
measurement or authorization to extend the current fit. No new model
execution or evaluation occurred in this review.


### Independent review: plan selection versus joint representation (2026-12-16 UTC)

Reconciled [the seed-choice question in #7](https://github.com/dl1683/Latent-Space-Reasoning/issues/7#issuecomment-7758356994) and the paired candidate request in [#6](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7758188101). At `b8e36b9d`, joined all 560 `portable_neighbors.csv` and `portable_conditioned.csv` rows by panel/ordinal and checked identical original completion, calls and bytes. The former varies seeds after four protected reads; the latter varies pair selection after two. Their union is a diagnostic across two different legal policy families, **not** a single fixed-prefix selector or an achieved result.

| Hindsight analysis | All 560 | 78 original misses |
|---|---:|---:|
| Original delayed FOLLOW | 482 | 0 |
| Any of 12 deterministic phrase seed plans | 492 | 10 |
| Any of 12 deterministic mixed-dense seed plans | 493 | 11 |
| Any of 12 deterministic mixed-joint seed plans | 492 | 11 |
| Union of those three plus original | 493 | 11 |
| Arbitrary legal pointer choices, any phrase seeds | 517 | 35 |
| Arbitrary legal pointer choices, any mixed-joint seeds | 519 | 37 |
| Two-protected-read true-question fusion | 476 | 5 |
| Two-protected-read shifted-question fusion | 457 | 6 |

No deterministic mixed-joint seed plan uniquely solves an original miss beyond the other two deterministic seed families. Its two uniquely reachable arbitrary-choice cases have wrong initial leads. The "joint" neighbor compiler is explicit graph message passing over independently encoded 8B embeddings, not model-native joint prefill.

The shifted-question intervention preserves the actual question's prefix, candidate branches, eligibility and byte/call limits. True versus shifted fusion has 28 gains and nine losses overall. On the 482 original successes it has 24 gains and four losses; on the 78 original misses it has **four gains and five losses**. Thus its aggregate question-specific effect is concentrated on retention of known successes, not new discovery. True fusion loses 11 original successes and gains five. Of those five, two are also solved by the phrase seed union. The union of original, all three deterministic seed families and true fusion reaches 496/560 in hindsight (14 original misses). This leaves 23 original misses reachable by arbitrary phrase pointers but unsolved by either deterministic phrase seed switching or true fusion. On the last 160 cases, true fusion has one gain and two losses against original. No fitted selector is established by these data.

Reproduce using the pinned CSVs: join keys and verify base_full/base_calls/base_bytes against base8_full/base8_calls/base8_bytes. For each base8_full=0 count raw_seed_switch, mix_dense_seed_switch, mix_joint_seed_switch, raw_seed_bound, mix_joint_seed_bound and matched_fused_full/matched_wrong_fused_full; count pairwise gains as true=1 and shifted=0, losses vice versa. The 23 count additionally requires raw_seed_bound=1, raw_seed_switch=0 and matched_fused_full=0. All 560 joins passed. No private corpus, labels beyond the released outcome flags, donor weights or new evaluation were used.

**Decision.** Do not build a selector around graph similarity or shifted-query fusion based on these development results. Seed-only switching can add at most ten complete sets on the original graph even with perfect hindsight; arbitrary choices offer 35. The much stronger intervention is joint selection of destinations and seeds using a question-conditioned model-native state. Candidate coverage and early decisions remain separate comparisons; the four-read prefix itself excludes feasible discoveries. Keep delayed FOLLOW, AA/AB, and the independent 8B reader as controls. The current exact qualification remains unchanged and is a prerequisite, not a discovery trial.

For a separately authorized, fresh family-disjoint development pilot, use the same naturally opened prefix and verified source receipts for each arm, same ordered candidate plans and same costs. Prefer one retained joint 8B bank and two private query updates, then a **plan-level readout** that sees both proposed destinations and the observed evidence together (a learned conditional utility head, or a constrained native donor choosing a plan ID). Use the identical head/donor on the isolated bank, with feedback paused and slots off. A simple comparator should score the same candidate plans from the question and already verified source text, without additional source opens. A second cheap control uses both private value rows separately rather than pooled means: best injective assignment of the two rows to distinct proposed destinations, versus pooled cosine. This is a testable scoring comparator, not evidence that private steps represent separate subgoals. Include the no-expansion/original plan as an option. Score actual verified evidence and grounded final answers, charge latent computation/vector traffic separately, and do not count the cached full-text donor as a writable-latent win. Do not select the policy using these 560 rows.

A related strong prior is [Multi-hop Dense Retrieval](https://arxiv.org/abs/2009.12756), which conditions later retrieval on previously retrieved evidence without explicit hyperlinks; [Contextual Document Embeddings](https://arxiv.org/abs/2410.02525) learns corpus-conditioned retrieval representations. These set ordinary retrieval/contextualization comparators, not evidence for persistent latent revision. A plan scorer trained solely on independent embeddings would still be a retrieval component. A joint-state contribution requires matched visibility, causal controls and useful verified answers. Kill this route if a competent text/isolated reader matches or beats it under the agreed scoped parity and intervention tests, or if apparent wins depend on oracle seeds, a larger candidate pool or extra reads. Then prioritize direct native decoding from the retained bank with a learned source-grounding interface over further fixed-graph scoring. No new model execution or admission requested here; the runtime collaborator already requested the bounded rank-only qualification in #7757585033.
