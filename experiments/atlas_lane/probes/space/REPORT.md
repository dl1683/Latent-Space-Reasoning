# Atlas D2 · P1 and P5

**Treat BGE-small as one dense proposal candidate beside lexical retrieval, not as the demonstrated overall winner.** It recovered **28/65 (43.1%)** zero-content-word-overlap obligations at 100 reads; BGE, BGE + Qwen3-Embedding RRF and Nomic recovered 28, 27 and 25 respectively, which does not rank them without paired outcomes. BGE's 28 hits came from 47 MuSiQue obligations; it recovered none of the other 18. Its localized recall at 100 was **486/612 (79.4%)**, versus **488/612** for BM25 and **507/612** for both Nomic and BGE + Qwen3-Embedding RRF. BGE completed **225/314** localized task sets versus **218/314** for BM25, so the micro totals and complete-set totals point in different directions; neither is an all-evidence answer metric. BGE encoded **3,513 units/s** on the ICICI slice, implying **22 minutes** and **3.63 GB** of FP16 vectors for the full 4.73-million-unit text snapshot. P5 preserved **289/289** gold units that shared an extracted key. D3 should compare dense and lexical routes together while testing whether a latent relation operator adds evidence beyond them.

## P1 · Dense choice

- **BGE-small is a candidate, not a general winner.** Its 28 zero-overlap hits came from 47 MuSiQue obligations; it recovered zero of the other 18 across DolphinBench, Loong, and ICICI. At 100, its localized total (486/612) is close to BM25 (488/612), while Nomic and BGE + Qwen3-Embedding RRF each reach 507/612. Complete localized sets favor BGE over BM25, 225/314 to 218/314, while the micro totals differ by two in the other direction. The dense zero-overlap counts (BGE 28/65, RRF 27/65, Nomic 25/65) are insufficient on their own to rank encoders; per-task paired gains and losses are needed. BGE remains a plausible low-cost channel: its MuSiQue localized complete-set rate at 100 was 62/80. Snowflake was faster on the one ICICI timing and picked up five more localized ICICI anchors at 100, but recovered only 20/65 zero-overlap obligations overall.
- **Keep richer encoders as development comparators.** Nomic and BGE + Qwen3-Embedding RRF each reached 507/612 localized obligations at 100. They recovered 25/65 and 27/65 zero-overlap obligations. The RRF gained 13 complete localized sets over BGE overall and required both banks. Its encoding projection is 7.00 hours and 13.33 GB of FP16 vectors for ICICI. Qwen3-Embedding led at five reads overall with 290/612 and recovered two of 13 ICICI zero-overlap obligations. BGE recovered zero of 13 there. The gains justify a targeted control on short read budgets or document-specific needs.
- **Stop carrying the tested isolated-unit head keys into D3.** On the same 612 localized obligations, pre-RoPE keys recovered 54 at 100 and the +128 variant recovered 35. Their zero-overlap hits were 5/65 and 4/65. Fitting evaluated 448 query heads on eight queries and retained eight heads backed by seven distinct KV groups. BGE + pre-RoPE RRF fell to 416/612 from BGE's 486/612. Earlier in-context Phi attention recovered 10/10 zero-overlap target blocks on a different panel. The offline encoding here omits the query-conditioned source context used by that diagnostic. Consider contextual head views only if a paired test shows the gap comes from isolated encoding. [QRHead](https://aclanthology.org/2025.emnlp-main.1214/) · [LSR prior results](../../../docs/RESULTS.md)
- **The ICICI failure is at span resolution.** BGE-small reached a labelled source by read 100 for 50/50 obligations and found only 29/50 localized obligations. For Q23 and Q24 it found the instrument title at ranks 1 and 2, and the explicit withdrawal lines at 1,575 and 3,713. The Q26 pinned-edition line ranked 1,964. Contextual source and authority views are a sharper next test than increasing the flat retrieval budget.

Percent triples give micro recall at **5 / 20 / 100** reads. `k100` is the first rank at which a task has every labelled obligation in the indicated stratum. The report gives its median and nearest-rank p90 on tasks with that stratum. The [per-task P1 artifact](<C:/Users/devan/lsr_atlas_data/probes/space/d2-v3/p1-results.json>) gives the exact `k100`, counts and evidence-group ranks for every task.

### MuSiQue EVAL80

80 tasks, 5,374 units. Obligations for localized/overlap/zero/source scoring are 160/120/47/160.

| Encoder | Localized | Overlap | Zero overlap | Localized k100 p50/p90 | Zero k100 p50/p90 | Complete localized @100 | Source @100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BGE-small CLS | 51.9/64.4/87.5 | 66.7/75.8/94.2 | 6.4/25.5/59.6 | 40.5/325 | 86/913 | 62/80 | 89.4 |
| Snowflake Arctic Embed S CLS | 54.4/65.0/81.2 | 71.7/79.2/93.3 | 2.1/21.3/42.6 | 38/1359 | 160/2596 | 50/80 | 89.4 |
| Nomic Embed Text v1.5 mean | 56.2/73.8/83.8 | 70.8/85.8/92.5 | 12.8/36.2/53.2 | 19.5/625 | 66.5/1001 | 56/80 | 88.8 |
| SONAR mean | 22.5/33.8/52.5 | 30.0/44.2/66.7 | 0.0/2.1/10.6 | 600.5/3258 | 1497.5/3469 | 21/80 | 64.4 |
| Qwen3-0.6B last | 1.9/5.6/20.6 | 2.5/7.5/23.3 | 0.0/0.0/10.6 | 1056/3727 | 985.5/3792 | 5/80 | 40.0 |
| Qwen3-0.6B mean | 11.9/19.4/34.4 | 14.2/23.3/39.2 | 4.3/6.4/17.0 | 603/3496 | 557.5/4437 | 15/80 | 45.6 |
| Qwen3-1.7B last | 0.0/4.4/9.4 | 0.0/5.0/10.0 | 0.0/2.1/10.6 | 3889/4888 | 3133.5/4663 | 1/80 | 33.1 |
| Qwen3-1.7B mean | 7.5/11.9/24.4 | 9.2/12.5/27.5 | 2.1/8.5/12.8 | 2526/5036 | 2536/5105 | 7/80 | 40.0 |
| Qwen3-Embedding-0.6B last | 53.1/65.6/80.6 | 67.5/79.2/90.8 | 8.5/23.4/46.8 | 41/669 | 110/946 | 50/80 | 84.4 |
| Qwen3-1.7B head keys pre-RoPE | 4.4/10.6/26.9 | 5.0/13.3/31.7 | 2.1/2.1/10.6 | 979/3246 | 1185/3994 | 5/80 | 33.1 |
| Qwen3-1.7B head keys +128 | 0.6/1.9/18.8 | 0.8/2.5/22.5 | 0.0/0.0/8.5 | 1068.5/3326 | 1299.5/3756 | 3/80 | 25.0 |
| BGE + Qwen3-Embedding RRF | 53.8/67.5/88.1 | 69.2/80.8/97.5 | 6.4/25.5/55.3 | 28/233 | 45/647 | 61/80 | 90.6 |
| BGE + pre-RoPE RRF | 23.1/58.1/79.4 | 26.7/72.5/91.7 | 10.6/12.8/38.3 | 48.5/604 | 175.5/1239 | 50/80 | 84.4 |
| BM25 reference | 41.9/53.8/66.9 | 55.8/71.7/89.2 | 0.0/0.0/0.0 | 269/4732 | 3596/4995 | 32/80 | 76.2 |
| BGE + BM25 RRF (post-freeze) | 49.4/59.4/83.8 | 65.8/79.2/98.3 | 0.0/0.0/34.0 | 48.5/421 | 191/1576 | 55/80 | 88.1 |

### DolphinBench Alex

200 tasks, 5,011 units. Obligations for localized/overlap/zero/source scoring are 393/390/3/393.

| Encoder | Localized | Overlap | Zero overlap | Localized k100 p50/p90 | Zero k100 p50/p90 | Complete localized @100 | Source @100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BGE-small CLS | 26.7/49.6/78.9 | 26.9/50.0/79.5 | 0.0/0.0/0.0 | 32.5/459 | 2363/2368 | 144/200 | 78.9 |
| Snowflake Arctic Embed S CLS | 38.9/60.8/78.6 | 39.2/61.3/79.2 | 0.0/0.0/0.0 | 16/319 | 3238/3655 | 149/200 | 78.6 |
| Nomic Embed Text v1.5 mean | 41.0/62.3/84.7 | 41.3/62.8/85.4 | 0.0/0.0/0.0 | 13/357 | 4228/4307 | 163/200 | 84.7 |
| SONAR mean | 12.2/23.2/44.8 | 12.3/23.3/45.1 | 0.0/0.0/0.0 | 155/1386 | 2826/2944 | 87/200 | 44.8 |
| Qwen3-0.6B last | 0.3/0.8/5.3 | 0.3/0.8/5.4 | 0.0/0.0/0.0 | 2832.5/4872 | 4789/4795 | 8/200 | 5.3 |
| Qwen3-0.6B mean | 3.8/5.9/14.2 | 3.8/5.9/14.4 | 0.0/0.0/0.0 | 980/2806 | 1464/1542 | 28/200 | 14.2 |
| Qwen3-1.7B last | 0.3/1.3/4.1 | 0.3/1.3/4.1 | 0.0/0.0/0.0 | 2359/4878 | 4564/4615 | 5/200 | 4.1 |
| Qwen3-1.7B mean | 3.8/5.1/11.2 | 3.8/5.1/11.3 | 0.0/0.0/0.0 | 997.5/3219 | 1138/1202 | 19/200 | 11.2 |
| Qwen3-Embedding-0.6B last | 47.3/63.9/82.4 | 47.7/64.4/83.1 | 0.0/0.0/0.0 | 13/270 | 2693/4270 | 157/200 | 82.4 |
| Qwen3-1.7B head keys pre-RoPE | 0.0/0.8/2.0 | 0.0/0.8/2.1 | 0.0/0.0/0.0 | 2097.5/4337 | 2617/3197 | 4/200 | 2.0 |
| Qwen3-1.7B head keys +128 | 0.0/0.3/1.3 | 0.0/0.3/1.3 | 0.0/0.0/0.0 | 2679.5/4506 | 2799/3218 | 3/200 | 1.3 |
| BGE + Qwen3-Embedding RRF | 41.7/64.9/83.7 | 42.1/65.4/84.4 | 0.0/0.0/0.0 | 14.5/250 | 2638/3150 | 160/200 | 83.7 |
| BGE + pre-RoPE RRF | 7.9/30.8/65.4 | 7.9/31.0/65.9 | 0.0/0.0/0.0 | 69/756 | 3100/3287 | 114/200 | 65.4 |
| BM25 reference | 44.0/64.4/88.5 | 44.4/64.9/89.2 | 0.0/0.0/0.0 | 10.5/163 | 5000/5003 | 171/200 | 88.5 |
| BGE + BM25 RRF (post-freeze) | 40.7/66.2/89.3 | 41.0/66.7/90.0 | 0.0/0.0/0.0 | 12/172 | 3632/3661 | 167/200 | 89.3 |

### Loong paper development slice

8 tasks, 12,120 units. Obligations for localized/overlap/zero/source scoring are 9/7/2/40.

| Encoder | Localized | Overlap | Zero overlap | Localized k100 p50/p90 | Zero k100 p50/p90 | Complete localized @100 | Source @100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BGE-small CLS | 44.4/55.6/77.8 | 57.1/71.4/100.0 | 0.0/0.0/0.0 | 81.5/2623 | 2577.5/2623 | 4/6 | 97.5 |
| Snowflake Arctic Embed S CLS | 44.4/44.4/66.7 | 57.1/57.1/85.7 | 0.0/0.0/0.0 | 313.5/2201 | 1619.5/2201 | 3/6 | 100.0 |
| Nomic Embed Text v1.5 mean | 55.6/55.6/55.6 | 71.4/71.4/71.4 | 0.0/0.0/0.0 | 258/3511 | 1909.5/3511 | 2/6 | 100.0 |
| SONAR mean | 0.0/11.1/44.4 | 0.0/14.3/57.1 | 0.0/0.0/0.0 | 2691.5/7210 | 5904.5/7210 | 1/6 | 97.5 |
| Qwen3-0.6B last | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 5310.5/11450 | 5566/7081 | 0/6 | 92.5 |
| Qwen3-0.6B mean | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 3435/8718 | 8597/8718 | 0/6 | 95.0 |
| Qwen3-1.7B last | 0.0/0.0/11.1 | 0.0/0.0/14.3 | 0.0/0.0/0.0 | 6565.5/12086 | 3164.5/5425 | 0/6 | 92.5 |
| Qwen3-1.7B mean | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 4422.5/9321 | 8038.5/9321 | 0/6 | 95.0 |
| Qwen3-Embedding-0.6B last | 33.3/44.4/55.6 | 42.9/57.1/71.4 | 0.0/0.0/0.0 | 266/3695 | 3111.5/3695 | 2/6 | 100.0 |
| Qwen3-1.7B head keys pre-RoPE | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 6221.5/10747 | 9351.5/10747 | 0/6 | 100.0 |
| Qwen3-1.7B head keys +128 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 5917/10341 | 8745/10341 | 0/6 | 95.0 |
| BGE + Qwen3-Embedding RRF | 33.3/55.6/55.6 | 42.9/71.4/71.4 | 0.0/0.0/0.0 | 118/3240 | 2957/3240 | 2/6 | 100.0 |
| BGE + pre-RoPE RRF | 0.0/33.3/55.6 | 0.0/42.9/71.4 | 0.0/0.0/0.0 | 197/4948 | 4749/4948 | 2/6 | 100.0 |
| BM25 reference | 44.4/55.6/55.6 | 57.1/71.4/71.4 | 0.0/0.0/0.0 | 361.5/9583 | 6076/9583 | 2/6 | 100.0 |
| BGE + BM25 RRF (post-freeze) | 44.4/55.6/66.7 | 57.1/71.4/85.7 | 0.0/0.0/0.0 | 120/4553 | 3760.5/4553 | 3/6 | 95.0 |

### ICICI rehearsal

28 tasks, 20,391 units. Obligations for localized/overlap/zero/source scoring are 50/42/13/50.

| Encoder | Localized | Overlap | Zero overlap | Localized k100 p50/p90 | Zero k100 p50/p90 | Complete localized @100 | Source @100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BGE-small CLS | 14.0/44.0/58.0 | 16.7/52.4/69.0 | 0.0/0.0/0.0 | 80.5/3713 | 4820.5/12600 | 15/28 | 100.0 |
| Snowflake Arctic Embed S CLS | 32.0/52.0/68.0 | 38.1/61.9/81.0 | 0.0/0.0/0.0 | 80/4638 | 1979.5/13323 | 15/28 | 100.0 |
| Nomic Embed Text v1.5 mean | 36.0/44.0/70.0 | 42.9/52.4/83.3 | 0.0/0.0/0.0 | 80.5/1585 | 1498/8854 | 16/28 | 100.0 |
| SONAR mean | 12.0/18.0/30.0 | 14.3/21.4/35.7 | 0.0/0.0/0.0 | 1275.5/17525 | 10249.5/18033 | 5/28 | 92.0 |
| Qwen3-0.6B last | 0.0/2.0/10.0 | 0.0/2.4/4.8 | 0.0/0.0/23.1 | 3460.5/16218 | 3867.5/13409 | 2/28 | 52.0 |
| Qwen3-0.6B mean | 0.0/4.0/22.0 | 0.0/4.8/26.2 | 0.0/0.0/0.0 | 2442.5/9090 | 8582/10536 | 4/28 | 82.0 |
| Qwen3-1.7B last | 0.0/0.0/4.0 | 0.0/0.0/4.8 | 0.0/0.0/0.0 | 2566/15455 | 2423.5/11337 | 0/28 | 26.0 |
| Qwen3-1.7B mean | 2.0/4.0/12.0 | 2.4/4.8/11.9 | 0.0/0.0/7.7 | 4295.5/9578 | 5487.5/9915 | 2/28 | 74.0 |
| Qwen3-Embedding-0.6B last | 32.0/50.0/66.0 | 35.7/57.1/76.2 | 7.7/7.7/15.4 | 79/2023 | 1990.5/5124 | 15/28 | 100.0 |
| Qwen3-1.7B head keys pre-RoPE | 0.0/4.0/6.0 | 0.0/4.8/7.1 | 0.0/0.0/0.0 | 5501.5/20269 | 18000/20380 | 1/28 | 58.0 |
| Qwen3-1.7B head keys +128 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 0.0/0.0/0.0 | 9853.5/20211 | 18030.5/20376 | 0/28 | 28.0 |
| BGE + Qwen3-Embedding RRF | 26.0/50.0/64.0 | 31.0/59.5/73.8 | 0.0/0.0/7.7 | 57/2317 | 2607.5/7645 | 15/28 | 100.0 |
| BGE + pre-RoPE RRF | 6.0/24.0/54.0 | 7.1/28.6/64.3 | 0.0/0.0/0.0 | 144.5/7994 | 6030.5/16952 | 13/28 | 100.0 |
| BM25 reference | 20.0/32.0/56.0 | 23.8/38.1/66.7 | 0.0/0.0/0.0 | 117/2416 | 2023/5368 | 13/28 | 100.0 |
| BGE + BM25 RRF (post-freeze) | 20.0/40.0/64.0 | 23.8/47.6/76.2 | 0.0/0.0/0.0 | 81.5/3286 | 3162/4645 | 14/28 | 100.0 |

## Encoding cost

| Encoder | Units/s MuSiQue / Dolphin / Loong / ICICI | Peak alloc/reserve GB | FP16 GB/M units | Full ICICI hours | 256-token units |
|---|---:|---:|---:|---:|---:|
| BGE-small CLS | 3604 / 2251 / 5145 / 3513 | 0.34/0.52 | 0.768 | 0.37 | 78 |
| Snowflake Arctic Embed S CLS | 3274 / 2123 / 4603 / 5469 | 0.34/0.52 | 0.768 | 0.24 | 78 |
| Nomic Embed Text v1.5 mean | 209 / 56 / 122 / 220 | 1.64/5.47 | 1.536 | 5.97 | 82 |
| SONAR mean | 303 / 59 / 190 / 338 | 2.31/5.37 | 2.048 | 3.89 | 150 |
| Qwen3-0.6B last | 221 / 51 / 144 / 238 | 1.71/2.88 | 2.048 | 5.52 | 71 |
| Qwen3-0.6B mean | 221 / 51 / 144 / 238 | 1.71/2.88 | 2.048 | 5.52 | 71 |
| Qwen3-1.7B last | 101 / 23 / 66 / 113 | 4.19/5.47 | 4.096 | 11.59 | 71 |
| Qwen3-1.7B mean | 101 / 23 / 66 / 113 | 4.19/5.47 | 4.096 | 11.59 | 71 |
| Qwen3-Embedding-0.6B last | 372 / 73 / 116 / 198 | 1.71/2.81 | 2.048 | 6.63 | 72 |
| Qwen3-1.7B head keys pre-RoPE | 68 / 17 / 60 / 118 | 4.18/4.97 | 1.792 | 11.10 | 71 |
| Qwen3-1.7B head keys +128 | 68 / 17 / 60 / 118 | 4.18/4.97 | 1.792 | 11.10 | 71 |

Batches ran on the Astra main GPU queue with the 6 GB declaration, four host numeric threads and thermal pacing at 82 °C. Rates measure synchronized document batches, including tokenization, transfers and thermal pauses. Peak GB are Torch allocated and reserved during these batches. The token-limit column includes exact-length rows as well as truncated ones. The projected hours multiply the ICICI slice rate by the counted full snapshot. Numeric storage uses two bytes per coordinate, with no index, pointer or weight overhead. Each Qwen model's last and mean pooling share a forward pass, and the two head-offset scores share one bank.

Eight queue receipts total **2,790.4 wall seconds, 1,524.6 active-GPU seconds as accounted by the queue, and zero training tokens**. The head job includes the 72.0-second calibration pass, which reserved 5.47 GB peak. The selected seven KV groups occupy 1.792 GB/million units in FP16. Qwen3-4B was outside the BF16 evaluation envelope, so the generic LM comparisons use 0.6B and 1.7B.

The single download was `Qwen/Qwen3-Embedding-0.6B` revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, **1,207,469,240 bytes** in **100.17 seconds**, completed 2026-12-01 06:02:56 UTC. The public retrieval results warranted the direct comparison at 0.6B. [Qwen3 Embedding technical report](https://arxiv.org/abs/2506.05176)

## P5 · Sparse choice

Hashing preserved **289/289** labelled task–unit pairs with an extracted exact query key. The extractor found a shared key in **289/543 (53.2%)** of all labelled task–unit pairs. The single 18-bit map added **296** candidates across **2,013,299** exact-negative task–unit decisions (**0.0147%**). Candidate volume is driven more by actual shared keys on this panel. DolphinBench averaged about 419 exact candidates per prompt and about one additional collision.

Keep typed entity, number, ID, and rare-term features as binary sparse coordinates. Route by OR over the hashed query bins and keep the source pointer for exact readout. An exact shared key necessarily sets a common bin. A common bin may contain distinct keys. Confirm the deciding string at the pinned source span when an answer depends on it. A missing candidate leaves semantic and relational evidence open. Keep the exact inventory as an audit comparator, and cap reading separately from proposal accounting so legitimate key matches remain visible. On correction, replace the affected unit row rather than clearing a shared aggregate bit.

The ICICI slice implies about **64.5 MB** of row-oriented sparse codes for the full text-bearing corpus and **103 seconds** for the measured regex/index pass at the slice rate. The pass includes both comparison inventories and starts after rarity counting. Full ingest also includes that counting, source I/O, and persistence. Recheck hash candidate fan-out using the full-corpus key distribution before treating those projections as a budget.

| Panel | Gold with exact key / labelled | Hash recovered | Unit FPR | Key FPR | Exact → hash proposals | Sparse MB/M | Units/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| MuSiQue EVAL80 | 62/182 | 62/62 | 41/429,318 (0.0096%) | 41/2,654,067 (0.0015%) | 602 → 643 | 29.48 | 21,856 |
| DolphinBench Alex | 175/245 | 175/175 | 246/918,368 (0.0268%) | 258/17,942,502 (0.0014%) | 83,832 → 84,078 | 39.48 | 8,925 |
| Loong paper development slice | 4/9 | 4/4 | 5/96,254 (0.0052%) | 5/1,429,394 (0.0003%) | 706 → 711 | 20.32 | 41,563 |
| ICICI rehearsal | 48/107 | 48/48 | 4/569,359 (0.0007%) | 4/3,546,292 (0.0001%) | 1,589 → 1,593 | 13.62 | 45,911 |

P5 measures collision increments against exact typed key membership. Exact membership had zero collision positives by definition. The per-key FPR is measured over exact-negative key–unit decisions. The proposal totals combine exact and colliding pairs, including units that have a key but lack a supporting label. Sparse bytes use 32-bit column IDs and row offsets. The corresponding uncompressed ICICI exact inventory illustration occupies 45.12 MB/million units for repeated UTF-8 keys plus row and entry offsets. An interned dictionary would change that comparison. [Per-task P5 artifact](<C:/Users/devan/lsr_atlas_data/probes/space/d2-v3/p5-results.json>)

## Scope, evidence, and handoff

The four matched ranking pools contained **42,896 units and 316 scored tasks**. P1 also encoded eight separate MuSiQue head-fit queries. Each ranking searched all units in its pool. The source attachment, half-open Unicode span, labelled alternative IDs and task prompt are retained in the local panel files, and the encoder receives only the span text or prompt. The frozen protocol and exact input digests are in [PROTOCOL.md](PROTOCOL.md) and [FREEZE.json](FREEZE.json).

- **DolphinBench Alex.** All 200 tasks, 5,011 sessions and 393 fact/session obligations. All 299 distinct fact/session pairs map to the session's sole turn, so the P1 session and localized outcomes coincide. A read-only ten-pair sample found support for all ten facts. Two also needed the session date to resolve the calendar detail.
- **MuSiQue.** The historical EVAL80 roster was reproduced exactly. The pool reuses all 1,619 unique title/body paragraphs from the first 100 source rows. The eight head-fit rows came from historical DEV20 and share zero labelled support objects or titles with EVAL80. Localized labels are hop-answer occurrences inside the official support paragraphs. The encoded input uses the raw sentence; historical paragraph-budget results are contextual evidence. [Archived pool note](https://github.com/dl1683/Latent-Space-Reasoning/blob/9165fa5b/experiments/results/local/routing_map_20261017/NOTE.md)
- **Loong.** The matched screen used eight Set 1 English citation tasks and all 24 papers supplied to them. Gold citation relations had nine localizable literal title occurrences out of 16; the document score preserves the coarser obligations. The full English paper-domain bank is staged separately at 698 papers and 521,802 units, with all nine localized development spans present. The tables measure the 12,120-unit slice.
- **ICICI.** The rehearsal panel uses 28 prompts and 118 documents, including 96 hash-sampled distractors. It contains 50 localized obligations, including explicit status lines and the pinned KYC edition date. Prompts 7 and 17 have their antecedents expanded. Q25 names no particular rule, and the broad inventories in Q29 and Q31 lack complete unit labels in this probe. Anchor coverage for the included questions is partial. For the full snapshot, the same splitter counted 4,732,633 units in 17,170 text-bearing documents out of 17,237 manifest records.

The owner’s coverage goal requires a separate adequacy test against independently adjudicated evidence sets. Here a label group can have several eligible spans, and a group counts once at the earliest qualifying rank. Groups with alternatives in both lexical strata contribute to both denominators. Source recall counts the first unit from the labelled source, including sources with no localized span. Exact tables use task prompts against isolated spans. Unit boundaries, missing document context, token clipping, and proxy labels can all change the outcome. The fixed tie order can produce incidental BM25 hits on zero-score items.

The curated Sutra board `42f4aec6` was listed, searched for coverage, codecs and retrieval heads, and synthesized read-only. Its codec and coverage evidence points to retaining exact source pointers. Astra F2's 0/58 fully uncovered exact-span recoveries and F3's mixed sentence reconstruction motivate accounting for dropped particulars. LSR joint-corpus v0's rise from 381/648 with recurrence removed to 648/648 with it present establishes a bounded structured precedent for testing an operator separately from a readout space. [Joint corpus V0](../../joint_corpus_v0/README.md) · [Coverage certificates](../../../docs/LATENT_COVERAGE_CERTIFICATES.md)

**Next D3 test.** Use the missed ICICI status/edition spans and MuSiQue zero-overlap hops as development cases; freeze a disjoint evaluation set before tuning the relation walk. Compare BM25, BGE, a deduplicated and deterministically interleaved BM25 ∪ BGE candidate list, and BM25 + BGE RRF as distinct proposal baselines; set a common total opened-evidence-token budget as primary and report opened units, duplicate/parent context, and both gains and losses against each single-channel arm. Then compare the strongest flat proposal and a bounded source envelope against three separate relation controls: the existing unit walk as a routing arm, an exact same-information binding join, and lazy latent endpoint compatibility that retains mention/binding identity through composition. A walk that collapses mentions to units cannot claim a same-entity two-hop result; the counterexample and algebra are in [the binding derivation](../../derivations/RELATION_BINDING_BEFORE_PROPAGATION.md). For an edge `head → tail`, the latent join should compare the first edge's `tail` with the second edge's `head` (`K(t₁,h₂)`) and retain source witnesses. Require endpoint survival, exact deciding-span and valid supporting-path recovery separately from source reach. Include role swaps and ambiguous same-unit mentions, and check that a supersession changes the current result while the old source pin remains reproducible. Charge setup, update, repair, query and fallback work to each arm.

**D3 scoring and lifecycle acceptance.** Score each evidence need separately, including gains, losses, and unresolved coverage; report latent confidence as uncalibrated unless calibration is measured, and do not let a weak route certify absence. Only exact reads of pinned source spans can close a need. Keep the exact same-information binding join explicit as the key-graph control, distinct from both the collapsed unit walk and lazy latent endpoint compatibility. Under a fixed corpus/source pin, remove and restore a relation contribution, then apply a source revision, removal, and restoration; require current results to follow the active revision while prior pins remain reproducible. Charge initialization/ingest, update, repair, query, and fallback work to every arm.

**Post-freeze addendum (sentinel 2026-12-01T07:01Z, item 2).** The BGE + BM25 RRF rows were not in the frozen arm list. They come from a separate driver, `C:/Users/devan/lsr_atlas_data/probes/space/d2-v3/addendum/rrf_bge_bm25.py`, which checks this freeze and every pinned input digest, then imports `score.py`'s unchanged `matrices`, `bm25`, `ranks` and `p1_metrics`. It applies the same RRF constant of 60 used for the other fused rows and the same calibration exclusion. The driver reproduced the published BGE and BM25 rows exactly on all four panels. It ran on the CPU with 4 threads at below-normal priority, without the CPU timing lock, because the lock refuses while the GPU queue is busy and the rescore reports no timings. Output `addendum/p1-rrf-bge-bm25.json`, SHA-256 `37239cf2411fbc3557ae0e253aead6bb4d7e015cbce34df805327d8ee19e24b3`. Treat the row as development evidence chosen after seeing the frozen results.


Run receipts and the labelled corpus JSONs are under `C:/Users/devan/lsr_atlas_data/probes/space/d2-v3`. Encodings are under `C:/Users/devan/lsr_atlas_data/enc`. The [table renderer](result_tables.py) regenerates all tables from the measured artifacts. Freeze SHA-256 `0ad84a458c1b30a53aa084d04be6185a1ced6c36763d42dcb60cd8e3e5065cd2`. P1 result SHA-256 `4741e7b2fdb933729cd19c2a2f3ef55aa6b4c60ba7af126ec3d333da53fdd680`. P5 result SHA-256 `f9fcce949da5b4dc5e6ab9851da7b81a49ddf1a0c9eb95f645d680e264680015`.
