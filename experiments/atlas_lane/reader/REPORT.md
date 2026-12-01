# Atlas Reader fast-track report

**S0 passed, S1 controls are measured, and S2 is ready for plan review.** The real Laya ModernBERT encoder takes a task and all the numeric region codes for each of three SMOKE corpora in one forward pass. At the measured ceiling, 8,179 soft tokens plus 13 task tokens took 612 ms median and 2.07 GB peak PyTorch reserved memory. On the frozen 72 tasks, plain centroid cosine already finds every labelled source on 68/72 at 5% of regions opened, and every localized support on 60/72. The S0 head was untrained. Reader recall remains to be established.

## S0 · Feasibility

Strict loading used 394,781,696 encoder parameters from the Laya checkpoint. Native input IDs and their identical embeddings gave exactly equal hidden states. Changing one task token or one atlas vector changed the region logits. Every task returned one finite score per region and yielded exact text from the fixture after top-region selection. The released Laya wrapper uses a 512-token typed decision interface. S0 uses only its encoder, with a separate projector and per-region head. [Pinned Laya checkpoint](https://huggingface.co/convaiinnovations/laya/tree/44240c3b14f06c5559c20adeb61eb6aa89fa2007)

| Soft tokens | Median forward | Soft tokens/s | Peak allocated / reserved GB |
|---:|---:|---:|---:|
| 512 | 48.6 ms | 10,542 | 0.862 / 0.948 |
| 1,024 | 52.1 ms | 19,649 | 0.878 / 0.969 |
| 4,096 | 150.5 ms | 27,215 | 1.132 / 1.227 |
| 8,000 | 487.0 ms | 16,428 | 1.912 / 2.026 |
| 8,179 | 611.9 ms | 13,367 | 1.958 / 2.072 |

All rows add the same 13-token prefix. Five synchronized warm trials per row. Wall timings capture scheduling noise and exclude explicit between-batch pacing, tokenization, projection fit and evidence readout. The longest cells included individual trials of 2.44 s and 4.69 s. The queue recorded 80.4 s wall and 68.9 s active, with zero training tokens. These are adequacy measurements on one RTX 5090 laptop. [Raw S0 results](s0_results.json) · [GPU freeze](S0_FREEZE.json)

The Alex, MuSiQue and ICICI rehearsal atlases contain 314, 336 and 1,275 region tokens. Their median forwards were 44.8, 42.5 and 60.9 ms. Reserving 128 task positions leaves 8,064 soft positions, or 8,064/4,032/2,688/2,016 regions at one/two/three/four codes per region. All three cached corpora fit even at four. S0 also exercised two-pass routing with 8 synthetic parents and 48 possible children, scoring 18 shortlisted children. Full ICICI projects to approximately 295,790 regions at the pilot's 16-unit target. Its hierarchy and recall remain untested. [SMOKE manifest](SMOKE.json) · [ICICI scale evidence](../probes/space/REPORT.md)

## S1 · Matched zero-SGD reference points

Complete-set counts are out of 72 tasks. Source and localized counts track different obligations. Zero overlap counts are out of 27 labelled groups under the D2 content-token definition.

| Regions opened | Plain source groups | Plain / white complete source sets | Plain / white complete localized sets | Plain / white zero-overlap groups |
|---:|---:|---:|---:|---:|
| 1% | 106/137 | 51 / 53 | 36 / 36 | 8 / 6 |
| 3% | 129/137 | 64 / 58 | 52 / 45 | 13 / 12 |
| 5% | 133/137 | 68 / 62 | 60 / 51 | 19 / 14 |
| 10% | 134/137 | 69 / 63 | 65 / 55 | 22 / 18 |
| 100% | 137/137 | 72 / 72 | 72 / 72 | 27 / 27 |

Source/anchor divergence matters on ICICI. At only 1% of regions both methods touch all required documents on 24/24 tasks, but complete localized evidence is 12/24 plain and 10/24 white. Worst-case complete localized read ranks for plain cosine are 235/314 on Alex, 39/336 on MuSiQue and 286/1,275 on ICICI. Whitening lowers the unit-read burden at 5%. Mean exact-unit fractions for Alex, MuSiQue and ICICI are 8.6%, 13.2% and 10.1% plain, versus 5.0%, 5.3% and 3.3% white. Compare both region and unit budgets in the next experiment. [Per-task results and complete ranks](s1_results.json) · [Scoring protocol](PROTOCOL.md)

The panel selection reused the frozen bench-loader and Nomic receipts, with 24 deterministic development tasks per corpus and the eight MuSiQue head-fit questions excluded. Fitting geometry was unsupervised. Counts cover the selected labels, including localized proxies and a small zero-overlap slice. The ICICI rehearsal corpus is a 118-document slice. The results create a development bar for the reader and provide no broader coverage guarantee. [SMOKE freeze](FREEZE.json)

## S2 · Review handoff

The plan compares closed-form WSP, random-initialized SGD and WSP-initialized SGD with the same trainable tensors and matched data across the SGD arms. The kill bar is strictly above 68 complete source sets on the frozen 72 tasks at 5% of regions, with localized coverage and read burden independently reported. No SGD ran and there is no ledger charge. The WSP delegate already owns the overlapping scored experiment. The official-MuSiQue-train-only alternative is staged and frozen for a matched split, with no scored claim. Complete executable training code, admitted/disjoint splits, and full adversarial review remain prerequisites to any training. [Training plan](TRAIN_PLAN.md) · [WSP owner update](WSP_ADDENDUM.md) · [Staged WSP protocol](WSP_PROTOCOL.md)

Upstream read through 0d8fb067. Its reader review adds a matched independent-region scorer for cross-region attribution and decisive versus unrelated edit controls. The review plan records these diagnostics separately from its SMOKE gate. The compact-atlas peer result separated dense top-10 retention from labelled recall, and two independent peers found missed evidence after near-zero residual. Those results motivate the source-versus-anchor and full-budget controls here. They also keep evidence closure at the source reader. [Peer work](../PEERS.md) · [Issue 6 discussion](https://github.com/dl1683/Latent-Space-Reasoning/issues/6)
