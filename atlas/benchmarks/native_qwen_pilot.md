# Can a retained 8B corpus prefix suggest missing evidence?

[Protocol before capture](https://github.com/dl1683/Latent-Space-Reasoning/issues/6#issuecomment-7735785009).
This directly tests the [reviewer's proposed readout](native_source_influence.py)
on a causal model's actual final attention layer. The bank stays in memory.
Each question appends private keys and values, reads the state, and rolls
back the append before the next question. A source edit requires rebuilding
the bank. It has no persistent writes or learned query policy.

## Reproduction

Use only the public TRAIN inputs and the local eval-mode
Qwen3-VL-Embedding-8B checkpoint from [embedding_2wiki](embedding_2wiki.py)
with its exact NF4 double quantization, BF16 compute and SDPA recipe.
Use a left-padding tokenizer. Here `model` is the text-capable AutoModel,
`tok` is its tokenizer and `before` is a resource guard called before each
forward. The pilot ran one GPU process with two CPU threads, a 1.7 s
pause before each forward and additional cooling until at most 54 °C.
The numbers below include that wait. They are not serving benchmarks.

```python
import torch
from atlas.benchmarks.native_qwen_pilot import panels, evaluate

def prompt(text, query):
    instruction = ("Given a question, retrieve relevant passages that answer the question."
                   if query else "Represent the user's input.")
    messages = [{"role": role, "content": [{"type": "text", "text": value}]}
                for role, value in [("system", instruction), ("user", text)]]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

def encode(text, query=False):
    return tok(prompt(text, query))["input_ids"]

@torch.inference_mode()
def independent(texts, query):
    rows = []
    for i in range(0, len(texts), 2):
        before()
        batch = [prompt(t, query) for t in texts[i:i+2]]
        x = tok(batch, padding=True, return_tensors="pt",
                return_token_type_ids=False).to("cuda")
        h = model(input_ids=x.input_ids, attention_mask=x.attention_mask,
                  use_cache=False).last_hidden_state[:, -1].float()
        rows.append(torch.nn.functional.normalize(h, dim=1).cpu())
    return torch.cat(rows).numpy()

for data, cases in panels(wiki, musique_train, encode):
    stats, report = evaluate(data, cases, model.language_model, encode, independent, before)
```

The four input digests in `panels` pin consecutive eligible pairs of
questions after 400 prior records. Each bank holds 20 single-span sources,
including distractors, ordered by source ID. At least one support title is
absent as a normalized substring of the question. This filter does not
guarantee a difficult question. Only the panel builder and grader see labels.

Each complete chat record owns all its slots. There is no separate sink.
The 384-token prefill blocks retain all previous keys and values. Explicit
causal masks let the joint prefill see earlier documents. For the separate
control the mask is further restricted to the same document at identical
positions. Each private question attends across the entire bank and its
own causal history. The terminal question slot is the only readout.
We reconstruct the post-RoPE query, use the last layer's cached keys and
values, and include private slots in every softmax denominator.
We check the full output against the live input to the output projection.
For every source we also compare the FP64 delta against explicitly masking
that source in the captured logits. We cast that delta to BF16 and apply
the actual bias-free NF4 output projection, taking its L2 norm. This is a
local attention change. Earlier slots may carry information from other
records. Masking a group cannot erase that information.

Base uses centered full-width independent int8 rows fused with lexical
seeds for two-pass search. Weighted uses the existing phrase route table.
Both weighted and the bank arms keep four base leads and propose up to
two more pointers before resuming base and the fused pool. Shuffle
permutes joint scores with NumPy default_rng(27) once per bank.
Each arm has its own verified ledger capped at lexical search's actual
calls and bytes (maximum eight calls and 8192 bytes). The diagnostic
top two counts support IDs in the raw ranking before protecting leads.

## Results on the eight development questions

| Method | Complete / 8 | Supports / 16 | Opens | Bytes | Raw top two hits / 16 |
|---|---:|---:|---:|---:|---:|
| Base | 8 | 16 | 64 | 16041 | — |
| Weighted | 8 | 16 | 64 | 16050 | — |
| Joint projected change | 7 | 15 | 61 | 15734 | 2 |
| Joint mean attention | 7 | 15 | 61 | 15734 | 2 |
| Shuffled joint change | 8 | 16 | 61 | 15818 | 1 |
| Separate projected change | 7 | 15 | 60 | 15873 | 3 |
| Separate mean attention | 7 | 15 | 61 | 15836 | 2 |

All arms completed questions 1–7. On question 8 both attention measures
in both banks recovered one of the two sources. Base, weighted and shuffle
recovered both. Joint change therefore had zero wins and one loss vs
each of those three, and zero wins or losses vs mass or separate change.
No arm recovered a support outside the fused pool. Raw joint top-two
support counts by question were 0,1,0,0,0,1,0,0. Separate change also hit
one support on question 4. No raw arm got both supports on any question.

| Bank | Tokens | KV bytes per version | Joint build s | Separate build s |
|---|---:|---:|---:|---:|
| 1 | 2048 | 301989888 | 11.50 | 11.70 |
| 2 | 1667 | 245809152 | 9.61 | 9.73 |
| 3 | 1235 | 182108160 | 7.69 | 7.83 |
| 4 | 2067 | 304791552 | 11.68 | 11.66 |

Mean score time was 1.987 s joint and 1.988 s separate, including the
guard, CPU checks and rollback. Times exclude independent baseline
embedding and file verification. Cache storage alone was 147456 bytes
per token. Peak PyTorch GPU allocation was 5355.14 MiB or less. Across
16 query forwards, maximum relative L2 discrepancy before projection
was 0.001789 or less. All 320 explicit removals agreed with the FP64
formula to within 2.14e-14 maximum absolute coordinate error.

Stop using this last-layer score for expansion. The baseline saturated
the pilot so there was no opportunity to measure incremental discovery.
The raw ranking and the lost set still argue against deploying it.
These results apply to this readout and task. A future candidate test
should check in advance that a fixed control misses evidence on some
development questions, then retain a separate unselected comparison.
