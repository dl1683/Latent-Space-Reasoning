# Where can joint navigation still help after an 8B text follow-up?

This is a retrospective navigation diagnostic on public TRAIN data. Each
hit means all annotated sources were opened and verified. It does not
measure answers or require reading only the relevant sentences.

Use Qwen3-VL-Embedding-8B NF4 cached rows. Pool normalized spans into one
unit vector per source. Take the highest question cosine that fits. After
opening that entire source, look up the exact follow_prompt in the frozen
follow-up cache. Skip missing prompts without substituting another lead.
The five pooled 2Wiki groups supplied 70, 72, 0, 67 and 0 of 80 prompts
each (4,000 sources). MuSiQue development supplied 71/80 (1,294 sources).
The lead was a support in 200/209 and 59/71 respectively. Cache coverage
can favor easy leads. These familiar subsets cannot establish transfer.

Text ranks remaining sources by the sum of question and follow-up cosine.
Question and follow alone also have eight calls and 4,096 bytes each.
Every neighborhood policy is further capped by the text plan's actual
calls and bytes **per question**. Early promotes one affordable neighbor
of the lead then resumes text. Late preserves every text read except the
last, then tries one neighbor of any preserved source. Choose neighbors
by text rank, falling back to text. Titles uses undirected title mentions.
Latent uses eight nearest neighbors in corpus-mean-centered unit rows.
Shuffle permutes latent destinations once per corpus with seed 27.

| Policy | 2Wiki full | Wins/losses vs text | Calls / bytes | MuSiQue full | Wins/losses vs text | Calls / bytes |
|---|---:|---:|---:|---:|---:|---:|
| Question | 130 | 2/23 | 1658 / 575927 | 50 | 2/7 | 550 / 236285 |
| Follow | 149 | 6/8 | 1651 / 597974 | 52 | 4/7 | 543 / 233953 |
| Text | 151 | — | 1649 / 574684 | 55 | — | 546 / 236685 |
| Early titles | 156 | 5/0 | 1630 / 570700 | 58 | 3/0 | 546 / 235701 |
| Early latent | 151 | 0/0 | 1649 / 573092 | 55 | 0/0 | 546 / 236685 |
| Early shuffle | 145 | 0/6 | 1628 / 544847 | 53 | 0/2 | 543 / 226393 |
| Late titles | 154 | 3/0 | 1649 / 564753 | 58 | 3/0 | 546 / 235026 |
| Late latent | 149 | 0/2 | 1649 / 567935 | 54 | 0/1 | 546 / 234841 |
| Late shuffle | 148 | 0/3 | 1649 / 549666 | 53 | 0/2 | 546 / 227499 |

On 58 and 16 text misses, the lead plus all required sources fit the
actual cost on 50 and 16. Once only the final slot remained, just 6 and
5 misses could be repaired even with perfect knowledge. Early latent
changed only 14 and 0 selected sets. It mostly duplicates text. Early
titles changed 20 and 7 sets and reduced bytes outside annotated sources
from 379130 to 366852 and 178708 to 176551. Unannotated can still be useful.
The early comparison was added after seeing the late ceiling.

For a learned joint index the useful target is early recovery beyond
text plus explicit links. Measure paired losses as well as wins. A late
reranker here has little room even if it can identify the right source.

## Replay

Use embedding_anchor_navigation.prepare_corpus on the union of the first
five embedding_2wiki._training_panels groups (offsets 0 through 320 by 80,
candidate_count=4096) and separately on native_musique_navigation._panel
with offset 0 and development=True. Use the matching frozen document and
question encoders. For each bank and its ordered cases, pass the role-f
cache as a mapping from SHA-256 hex to local numpy file paths.

```python
from hashlib import sha256
import numpy as np
from atlas.benchmarks.embedding_verified_frontier import replay

def lookup(prompt):
    path = paths.get(sha256(("f" + prompt).encode()).hexdigest())
    return np.load(path) if path else None

records = [r for r in replay(bank, [q for q, _ in cases], lookup) if r]
for arm in ("question", "follow", "text", "early_titles", "early_latent",
            "early_shuffled", "titles", "latent", "shuffled"):
    print(arm, *(sum(r[arm][k] for r in records) for k in ("full", "calls", "spent")),
          sum(r[arm]["full"] and not r["text"]["full"] for r in records),
          sum(r["text"]["full"] and not r[arm]["full"] for r in records))
```

Private caches are excluded. An encoder with complete coverage will
evaluate a different population. Ledger costs exclude offline indexing,
embedding inference and cached vector access.

## Early proposals beyond title links

Following [the independent audit](native_nf4_fit.md), keep the exact lead,
original per-question **text** caps and all 214 early-title successes.
Preserve the early title promotion wherever one exists. Give one remaining
read to the highest affordable proposal and resume fused text. With
`residual=True`, `replay` grades four alternatives. No tuning or extra
inference. This is an exploratory comparison on the same cached records.

Let s be the sum of question and follow-up cosines and a the cosine to
the lead. Direct subtracts s[lead] times a from s, removing the lead
direction from the combined query. Corpus subtracts beta times a, with
beta = cov(s, a) / var(a) over all other sources. This asks whether the
corpus distribution improves the estimate of redundant evidence. The two
other controls promote by question or follow-up cosine alone.

| First priority after link | 2Wiki full (gain/loss) | MuSiQue full (gain/loss) | Total calls | Total verified bytes |
|---|---:|---:|---:|---:|
| Fused text | 156 | 58 | 2176 | 806401 |
| Question | 157 (1/0) | 58 (0/0) | 2176 | 806366 |
| Follow-up | 156 (0/0) | 58 (0/0) | 2176 | 804361 |
| Direct | 161 (6/1) | 58 (3/3) | 2132 | 799388 |
| Corpus | 161 (6/1) | 56 (2/4) | 2124 | 797512 |

Of the 53 and 13 early-title misses, 45 and 13 fit the original caps
with just the lead and gold sources. Of these, **41 and 13** had no edge
from the lead to any still-missing source in the symmetrized title graph.
This narrower definition permits indirect links and undetected aliases.
The ceiling ignores the cost of any irrelevant protected title choice.
All direct and corpus recoveries were in this subset. On 2Wiki the two
methods gave identical full-hit decisions. On MuSiQue, direct alone
succeeded twice and corpus alone never succeeded. Repeating with the
stricter actual title spend (`linked_cap=True`) gave the same paired
totals against early titles. Keep direct as a control. Neither method
shows a consistent gain across corpora.

The [paired CSV](embedding_verified_frontier.csv) uses zero-based public
panel ordinals, preserving gaps for absent prompts. Generate rows with
`audit_rows(panel, replay(bank, questions, lookup, residual=True))` for
fit400 and mu80. `fits_budget` is the hindsight ceiling above.
`missing_link` flags any missing source linked directly to the lead.
Rank columns are populated only for affordable early-title misses. They
give the worst rank of any missing source among proposals outside the
early-title set, filtering only by individual affordability after the lead.
`early_titles_rank` uses fused text. These are candidate diagnostics, with
no extra reads. On the 54 cases without a detected direct shortcut, both
direct and corpus placed all missing evidence in the first eight proposals
on the same 14/41 and 4/13 cases. Fused text reached 8/41 and 8/13.
The remaining challenge includes finding genuinely different candidates,
especially on MuSiQue where suppressing lead similarity lost coverage.
