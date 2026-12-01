# Atlas Reader progress

## S0 · In progress

The Hugging Face Laya revision 44240c3b specifies a 28-layer ModernBERT-large encoder, 1,024 hidden dimensions and 8,192 encoder positions. Its released decision wrapper accepts input IDs and limits the English decision prompt to 512 tokens. The S0 path takes the exact checkpoint backbone, replaces the released decision wrapper with a per-region logit head, and tests the backbone with mixed embeddings. The 842,609,210-byte checkpoint matched its published SHA-256. Source [checkpoint and configuration](https://huggingface.co/convaiinnovations/laya/tree/44240c3b14f06c5559c20adeb61eb6aa89fa2007).

SMOKE reuses the existing Alex, MuSiQue EVAL80 and ICICI rehearsal panels and Nomic cache. CPU construction is waiting for the CPU lock while the main GPU worker is serving another active probe. The 72-task panel will be pinned before the GPU run.

The Sutra board 42f4aec6 had 1,237 entries and 62 open signals at read time. No hits for Atlas Reader, soft token or whitening. The main relevant findings are e5–e7 and e618–619, where coarse/centroid routing dropped exact evidence and exact source isolation mattered. Peer joint_corpus_v0 and joint_prose_v1 show runnable calibrated latent readouts. Their exact and random-basis controls bound the semantic interpretation. joint_corpus_v1 reported 98.9% dense top-10 retention but only 26.3% labelled recall at 100 and 5.9% zero-overlap recall. Both the transport and low-rank probes observed missed labels with low residual. Accordingly the SMOKE evaluation follows labelled source obligations and reports strictly localized support, zero overlap and complete-set counts. Region scores nominate candidates. The evidence budget includes every exact source unit opened.

## S0 · PASS, zero SGD

The pinned Laya checkpoint loaded its 394,781,696-parameter ModernBERT encoder with strict key matching. Identical word embeddings matched the native input-ID path exactly (max absolute hidden error 0). A matched-length task token intervention and a one-atlas-vector intervention changed region logits by up to 3.15625 and 2.984375. All 72 tasks returned one finite score per region and opened a nonempty exact-text span set from the pinned source fixture. A forced hierarchy routed 8 parents to 18 of 48 children through two forwards.

| Soft atlas tokens | Combined positions | Median synchronized forward | Soft tokens/s | Torch peak allocated / reserved, GB |
|---:|---:|---:|---:|---:|
| 512 | 525 | 48.6 ms | 10,542 | 0.862 / 0.948 |
| 1,024 | 1,037 | 52.1 ms | 19,649 | 0.878 / 0.969 |
| 4,096 | 4,109 | 150.5 ms | 27,215 | 1.132 / 1.227 |
| 8,000 | 8,013 | 487.0 ms | 16,428 | 1.912 / 2.026 |
| 8,179 | 8,192 | 611.9 ms | 13,367 | 1.958 / 2.072 |

All lengths used the same 13-token synthetic task prefix. Timings are five warmed wall-time samples on the main worker with four host threads. Samples at 8,000 and 8,179 included 2.44 s and 4.69 s outliers during a thermally paced run. See the raw receipt. These are inference-forward latencies for feasibility, including scheduling noise and excluding tokenization, explicit between-batch pacing, indexing and text readout.

| SMOKE corpus | Source units | Atlas tokens | Max task tokens | Median forward |
|---|---:|---:|---:|---:|
| DolphinBench Alex | 5,011 | 314 | 79 | 44.8 ms |
| MuSiQue EVAL80 pool | 5,374 | 336 | 26 | 42.5 ms |
| ICICI rehearsal | 20,391 | 1,275 | 44 | 60.9 ms |

With 128 positions reserved, 8,064 atlas tokens fit, equivalent to 8,064/4,032/2,688/2,016 regions at 1/2/3/4 codes per region. All three cached pools fit even at four per occupied region. The full ICICI snapshot has 4,732,633 eligible sentence units per P1, requiring a projected 295,790 regions at this granularity, so it would need hierarchy or substantially coarser grouping. Actual full ICICI region count and hierarchical recall remain unmeasured.

SMOKE freeze e9f871a59956e11fc4de473d9f01b262186f21930216d97bb0a7ef37d4ff5752. S0 freeze 0bed47c830ade57906a0eb377b3590a4e3514dd071b9f45f48e8b442e5d20891. Atlas construction 23.19 s of CPU wall time with cached encodings. Queued S0 ran 80.4 s wall, 68.9 s queue-active, and used 0 training tokens. The released 512-token English wrapper remains a different, typed-decision interface. Evidence relevance remains unmeasured by S0.

S1 begins with the same frozen atlas. The WSP delegate already owns the overlapping multi-variant evaluation in reader/wsp. The root-level wsp.py is a staged official-MuSiQue-train-only alternative. It has no run or claimed result.

## S1 · PASS, both zero-SGD controls measured

| Regions opened | Plain complete source / localized tasks | Whitened complete source / localized tasks | Plain / whitened zero-overlap obligations |
|---:|---:|---:|---:|
| 1% | 51 / 36 of 72 | 53 / 36 of 72 | 8 / 6 of 27 |
| 3% | 64 / 52 of 72 | 58 / 45 of 72 | 13 / 12 of 27 |
| 5% | 68 / 60 of 72 | 62 / 51 of 72 | 19 / 14 of 27 |
| 10% | 69 / 65 of 72 | 63 / 55 of 72 | 22 / 18 of 27 |
| 100% | 72 / 72 of 72 | 72 / 72 of 72 | 27 / 27 of 27 |

At 5%, plain cosine recovered 133/137 source obligations and 124/137 localized obligations. Whitening recovered 124/137 and 108/137. At the same region count, plain opened on average 8.6%/13.2%/10.1% of exact units on Alex/MuSiQue/ICICI. Whitening opened 5.0%/5.3%/3.3%. Region sizes range from 1 to 401. Equal region budgets can therefore reflect very different exact-read costs. Raw cosine is the prespecified 5% comparator; whitening remains a read-cost control.

On ICICI, both controls open a unit in every labelled document for 24/24 tasks already at 1%, while plain cosine recovers all localized anchors for only 12/24 at that budget. Exact labelled anchors are therefore important even with a high source coverage number.

S1 performed 1.05 s of scored CPU work, 0 GPU seconds and 0 training tokens. The original exclusive CPU waiter yielded to the long full-corpus GPU encode. The unchanged arithmetic ran with the actual CPU lock, four numeric threads, below-normal own process priority, and no timing comparison. The resource-only wrapper was separately frozen at c17a65ba714a3b438965eb9ee1f4f3b30d4e33de611991634ab2d447ff88579b. The raw result includes per-task k for complete sets and exact unit counts.

## S2 · Plan ready for adversarial review

TRAIN_PLAN.md and READY_FOR_REVIEW record the matched WSP, random-initialized SGD and WSP-initialized SGD arms, source-object leakage exclusions, the same-atlas recall control and the pre-SMOKE budget. The latest owner policy requires full adversarial review before even the smoke training. The separate WSP delegate owns its measured outcome. The root-level WSP alternative is pinned at d189188bed827c057333f4c3b59a86b06c157e35333241083f3ba2b0622584f9 and remains unrun. Stop at this handoff. S3 training and development evaluation await approval and the pending inputs listed in the review receipt.
