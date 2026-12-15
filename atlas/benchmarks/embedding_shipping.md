# Native contextual rows on four shipping networks

[Protocol frozen before capture](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7734042244).
The merged destination change fails the criterion. It gets 33 complete
evidence sets compared with 35 after shuffling destination changes.
Do not promote this route rule. These are controlled synthetic development
cases with four networks and repeated templates, not 64 independent samples.

## Evidence under a common budget

Each row uses all 64 questions, one shared query embedding per question,
eight verified opens per question (512 total), and an 8192-byte ceiling
per question. Each source fits one span. Direct methods fuse with lexical
search before two-pass selection. Route methods keep the first four
centered fusion results and let the first two vote for two insertions.

| Method | Complete / 64 | Three sources / 32 | Supports / 160 | Bytes |
|---|---:|---:|---:|---:|
| Centered | 32 | 0 | 128 | 26126 |
| Forward | 32 | 0 | 128 | 26155 |
| Reverse | 32 | 0 | 128 | 26156 |
| Merged | 32 | 0 | 128 | 26159 |
| Weighted phrase routes | 32 | 0 | 128 | 26127 |
| Centered neighbors | 32 | 0 | 128 | 26149 |
| Native change | 33 | 1 | 129 | 25822 |
| Shuffled change | 35 | 3 | 131 | 25933 |

All methods found all 32 two-source sets. Relative to centered fusion,
native gained one support, shuffled gained three and no arm displaced a
support. No gain was outside the initial centered + lexical candidate
pool. The native gain was distinct from all three shuffled gains. The
small candidate space and the ceiling on two-source questions limit what
can be learned about discovery.

## Capture and cost

Use the four SHA256 digests in embedding_shipping.py. For each seed,
pass the pinned Qwen3-VL-Embedding-8B model from embedding_2wiki.py to
embedding_shipping_capture.capture. No query or label enters the document
forward. Concatenate complete chat records with their own generation
prompts. No truncation, extra separators, or KV cache. Use batches of
eight for independent documents and queries. Check first and last
independent records separately without padding. Compare them also
against the first causal endpoint of the corresponding order. Minimum
independent cosine was 0.999696 and minimum causal cosine was 0.999679.
Both exceeded 0.995. Complete forwards had 806, 806, 806 and 830 tokens.

Across worlds, independent encoding took 2.609 s, the two contextual
passes together took 4.998 s and the queries took 1.975 s. These are
synchronized timings including input movement and independent pooling,
excluding cooldown, separate parity checks, model loading, tokenization
and contextual endpoint extraction. Both document views together cost
119 ms per question amortized over 64 queries. The replay also spent
0.876 s building all experimental views, temporary files, index and tables
together. Peak PyTorch allocated GPU memory was 5224 MiB during capture.
The five-slot route arrays add 720 bytes per 24-span world per method.
Each packed 4096-wide document matrix alone costs 98304 bytes in codes
plus scales. Native routing uses two matrices plus their shared center.
The five-slot size does not include the model, indexes, or these rows.

## Order and score diagnostics

Pass each capture dict to embedding_shipping_replay.replay and concatenate
the returned traces before calling grade. Mean L2 drift from independent
unit embeddings over successive position quartiles in processing order
was 0.499, 0.687, 0.727, 0.741. Across the four networks, forward and
reverse routes shared 227 of 480 possible top-five slots by destination
membership, excluding empty slots. These diagnostics alone cannot
separate causal context from position and formatting.

After scoring, edge_ranks restricted each destination to the eight
records of the correct type. This is a label-assisted diagnostic, not
a change to retrieval. Among 64 direct edges (manifest to berth, berth
to dispatch), centered similarity ranked the correct destination first
64 times. Centered lead versus merged destination did so 48 times and
the native change score did so zero times. For the indirect manifest to
dispatch connection the corresponding counts were 6, 2 and 3 out of 32.
The change score subtracts the already strong independent match. Its
poor ranking cannot by itself show that the native rows lost the link.

For answers use messages(question, verified_passages) in read order with
Qwen3-8B b968826d, NF4 double quantization, BF16 SDPA, thinking disabled,
greedy decoding, 24 new tokens maximum. Deduplicate only byte-identical
message lists (439 prompts). Sort by length, at most three per batch
and 1050 padded input tokens. Pass predictions keyed like inputs to grade.

## Answer results

All exact answers also had complete evidence. Exact match uses
embedding_selective.normalize. Of 64 questions per arm, the counts were

| Method | Exact with full support | Two sources | Three sources |
|---|---:|---:|---:|
| Centered | 26 | 26 | 0 |
| Forward | 30 | 30 | 0 |
| Reverse | 27 | 27 | 0 |
| Merged | 32 | 32 | 0 |
| Weighted phrase routes | 26 | 26 | 0 |
| Centered neighbors | 30 | 30 | 0 |
| Native change | 28 | 28 | 0 |
| Shuffled change | 25 | 23 | 2 |

The merged direct view recovered six answers missed by centered search
and lost none. The two views retrieved the same required evidence on
every question. On the six gains their eight-passage sets shared five
passages four times and seven twice. The two required passages occupied
the same positions in five of those cases. The remaining passages and
their order can affect the reader. This observation does not isolate a
causal effect of any one distractor or show new evidence discovery.
The reader frequently returned a depot when asked for a city. It never
returned UNKNOWN despite the instruction, so exact answer evaluation
must remain separate from evidence coverage.

The 439 distinct prompts used 97013 unpadded input tokens. Summed
batch times including tokenization, generation and decoding were
85.27 seconds. The generation loop took approximately 936 seconds
including thermal checks and cooldown. Peak allocated GPU memory was
6096 MiB. No inference speed advantage is claimed.
