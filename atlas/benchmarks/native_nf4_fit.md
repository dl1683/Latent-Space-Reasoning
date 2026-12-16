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
