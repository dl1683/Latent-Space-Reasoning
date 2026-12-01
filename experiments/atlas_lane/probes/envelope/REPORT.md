# P10 · Document-enveloped encoding

> **Label amendment (2026-12-01, sentinel `SENTINEL_20261201T1045Z.md` item 5).** "SMOKE" in this report means the **round-2 adjudicated** labels: OR-of-sufficient-span-sets with `score_round2.py`. It does **not** mean the retired literal-proxy SMOKE scoring. The numbers are directly comparable to the Reader round-2 reference of 38/72. See [Amendment: label provenance](#amendment-label-provenance-2026-12-01) at the end. The results are unchanged.

**Both late-chunking arms passed the frozen U=100 SMOKE gate. Neither provenance-prefix arm passed.** Nomic late chunking had the largest gain. It completed **10/24 ICICI sets, up from 6/24**, and recovered **11/16 authority needs, up from 4/16**. Across the 72 SMOKE tasks, it moved from **38 to 42 complete sets** (+7/−3) and from **6/24 to 18/24 zero-overlap needs**. BGE late chunking improved from 37 to 38 complete sets (+6/−5) and from 2/16 to 7/16 ICICI authority needs. Its isolated content-mean control completed 39/72 sets and recovered 2/16 ICICI authority needs.

**The gain depends on the opening budget.** At U=20, BGE and Nomic late chunking completed 20 and 23 of 72 tasks versus 23 and 28 for the isolated controls. At a fixed 2,048 delivered tokens, both late arms completed 4/24 ICICI sets versus 6/24 for isolated encoding, even as authority recovery rose from 1/16 to 6/16 for BGE and 9/16 for Nomic. Keep the late banks as candidates for a tighter-budget follow-up. Preserve isolated retrieval as the default.

| Encoder | U=100 arm | SMOKE complete /72 | SMOKE needs /182 | SMOKE zero overlap /24 | ICICI complete /24 | ICICI authority /16 |
|---|---|---:|---:|---:|---:|---:|
| BGE | isolated | 37 | 105 | 6 | 6 | 2 |
| BGE | envelope | 34 | 121 | 11 | 7 | 5 |
| BGE | late | 38 | 122 | 11 | 8 | 7 |
| BGE | isolated content mean | 39 | 109 | 7 | 6 | 2 |
| Nomic | isolated | 38 | 115 | 6 | 6 | 4 |
| Nomic | envelope | 37 | 132 | 14 | 8 | 10 |
| Nomic | late | 42 | 137 | 18 | 10 | 11 |
| Nomic | isolated content mean | 38 | 115 | 6 | 6 | 4 |

- **Withdrawal and edition.** With late chunking, Q23's withdrawal notice moved from rank 1,577 to 19 for BGE and 285 to 2 for Nomic. Q24's notice moved from 3,718 to 10 and 1,579 to 3. Q26's dated edition moved from 1,960 to 26 and 4,954 to 21. Both isolated content-mean controls kept all three beyond rank 100. Q24's operative replacement remains an unresolved evidence need under the frozen labels, so retrieving the notice leaves Q24 incomplete.
- **Q8 shows competing evidence needs.** Nomic's envelope promoted the mandate-lapse need from 777 to 24 while the fresh photographs/CDD need fell from 1 to 192. Nomic late chunking put those needs at 2,644 and 305. BGE's envelope improved the mandate rank to 133 from 8,333. The isolated, envelope and late rows each leave Q8 incomplete at U=100.
- **The prefix trades completeness for individual hits.** At U=100 the prefix raises recovered ICICI needs from 25 to 45 for BGE and from 32 to 53 for Nomic, while pooled complete sets fall by three and one. BGE's largest complete-set drop is on MuSiQue (14 to 10). Nomic's prefix drops from 19 to 17 on Dolphin and from 13 to 12 on MuSiQue. In descriptive Loong results, the best tested contextual arm completes one localized citation set at U=100. Isolated BGE completes four.

## Limits and custody

- The 72 SMOKE tasks are development tasks with adjudicated sufficient span sets. Ten of 182 needs have no sufficient labeled span, so at most 62 tasks can be completed. Loong's eight tasks use the D2-v4 citation-line proxies and retain their document-only obligations as unresolved. The probe measures evidence reach. Answer quality, causal relation binding, and revision behavior require separate evaluation.
- Context was drawn from each source independently. Long documents were windowed at 512 positions for BGE and 2,048 for Nomic. BGE's late arm uses mean-pooled token states against native CLS queries, with isolated content-mean scoring as the matched pooling control. Both late arms include tokens that the 256-token isolated inputs truncate. There were zero truncated isolated units on ICICI. Dolphin has one unit per source, so its late arm mostly tests the pooling and length path.
- The envelope used only query-blind source attributes. On ICICI, all 118 sources supplied a title and ID, 75 a date, seven a status, and 14 a recognized section. Zero overlap is computed against the original sufficient spans. The enrichment can supply words from the source that are absent from a small witness.
- The paired counts were recomputed from the ranks for 224 panel/arm/budget cells. The 72-task Nomic isolated, BM25, union and RRF rankings and budget receipts matched the published round-2 S1 controls exactly. The study used the adjudicated harness at checkout pin `26465a58`. The peer's latest revision backbone at `9d42a99c` matters if contextual banks advance. Bind the bank and exact locators to one generation and invalidate all rows that depend on an edited source. This probe leaves corpus-wide publication and relation updates to that integration work. [Round-2 harness](../../reader/score_round2.py) · [Peer revision backbone](https://github.com/dl1683/Latent-Space-Reasoning/blob/9d42a99cbd423168e5653e4f2bf5e3a24b001ecb/experiments/atlas_lane/derivations/FIRST_END_TO_END_REVISION_BACKBONE.md) · [Issue #6](https://github.com/dl1683/Latent-Space-Reasoning/issues/6)

## Per-panel scores

Cells give **complete tasks / recovered needs / zero-overlap / authority**. Loong adds localized-only complete tasks in parentheses. Zero-overlap and authority are strata of the judged localized needs and can overlap.

| Panel | Encoder | Arm | U=20 | U=50 | U=100 |
|---|---|---|---:|---:|---:|
| Dolphin Alex | BGE | isolated | 10 / 34 / 0 / 8 | 14 / 39 / 0 / 10 | 17 / 44 / 0 / 13 |
| Dolphin Alex | BGE | envelope | 10 / 33 / 0 / 8 | 16 / 43 / 0 / 12 | 17 / 44 / 0 / 13 |
| Dolphin Alex | BGE | late | 13 / 38 / 0 / 10 | 14 / 39 / 0 / 10 | 17 / 44 / 0 / 13 |
| Dolphin Alex | BGE | isolated mean | 13 / 38 / 0 / 10 | 14 / 39 / 0 / 10 | 17 / 44 / 0 / 13 |
| Dolphin Alex | Nomic | isolated | 14 / 40 / 0 / 11 | 15 / 41 / 0 / 11 | 19 / 48 / 0 / 14 |
| Dolphin Alex | Nomic | envelope | 13 / 36 / 0 / 9 | 14 / 38 / 0 / 9 | 17 / 45 / 0 / 12 |
| Dolphin Alex | Nomic | late | 13 / 38 / 0 / 11 | 15 / 41 / 0 / 11 | 19 / 47 / 0 / 13 |
| Dolphin Alex | Nomic | isolated mean | 13 / 38 / 0 / 11 | 15 / 41 / 0 / 11 | 19 / 48 / 0 / 14 |
| MuSiQue | BGE | isolated | 7 / 27 / 3 / 0 | 9 / 31 / 4 / 0 | 14 / 36 / 6 / 0 |
| MuSiQue | BGE | envelope | 6 / 27 / 2 / 0 | 8 / 29 / 4 / 0 | 10 / 32 / 6 / 0 |
| MuSiQue | BGE | late | 3 / 23 / 1 / 0 | 8 / 30 / 2 / 0 | 13 / 36 / 5 / 0 |
| MuSiQue | BGE | isolated mean | 7 / 28 / 4 / 0 | 8 / 30 / 4 / 0 | 16 / 38 / 7 / 0 |
| MuSiQue | Nomic | isolated | 8 / 30 / 4 / 0 | 9 / 31 / 4 / 0 | 13 / 35 / 6 / 0 |
| MuSiQue | Nomic | envelope | 6 / 27 / 3 / 0 | 10 / 32 / 5 / 0 | 12 / 34 / 6 / 0 |
| MuSiQue | Nomic | late | 7 / 30 / 4 / 0 | 9 / 32 / 5 / 0 | 13 / 36 / 7 / 0 |
| MuSiQue | Nomic | isolated mean | 8 / 30 / 4 / 0 | 10 / 32 / 4 / 0 | 13 / 35 / 6 / 0 |
| ICICI | BGE | isolated | 6 / 16 / 0 / 1 | 6 / 23 / 0 / 1 | 6 / 25 / 0 / 2 |
| ICICI | BGE | envelope | 6 / 29 / 2 / 3 | 6 / 37 / 3 / 4 | 7 / 45 / 5 / 5 |
| ICICI | BGE | late | 4 / 23 / 3 / 5 | 5 / 33 / 5 / 7 | 8 / 42 / 6 / 7 |
| ICICI | BGE | isolated mean | 6 / 17 / 0 / 1 | 6 / 24 / 0 / 1 | 6 / 27 / 0 / 2 |
| ICICI | Nomic | isolated | 6 / 18 / 0 / 1 | 6 / 26 / 0 / 2 | 6 / 32 / 0 / 4 |
| ICICI | Nomic | envelope | 6 / 34 / 1 / 2 | 8 / 43 / 6 / 8 | 8 / 53 / 8 / 10 |
| ICICI | Nomic | late | 3 / 34 / 3 / 7 | 7 / 45 / 5 / 11 | 10 / 54 / 11 / 11 |
| ICICI | Nomic | isolated mean | 6 / 18 / 0 / 1 | 6 / 27 / 0 / 2 | 6 / 32 / 0 / 4 |
| Loong paper | BGE | isolated | 0 (2) / 5 / 0 / 0 | 0 (2) / 5 / 0 / 0 | 0 (4) / 7 / 0 / 0 |
| Loong paper | BGE | envelope | 0 (0) / 0 / 0 / 0 | 0 (0) / 0 / 0 / 0 | 0 (0) / 0 / 0 / 0 |
| Loong paper | BGE | late | 0 (0) / 0 / 0 / 0 | 0 (0) / 1 / 0 / 0 | 0 (0) / 1 / 0 / 0 |
| Loong paper | BGE | isolated mean | 0 (2) / 5 / 0 / 0 | 0 (4) / 7 / 0 / 0 | 0 (4) / 7 / 0 / 0 |
| Loong paper | Nomic | isolated | 0 (2) / 5 / 0 / 0 | 0 (2) / 5 / 0 / 0 | 0 (2) / 5 / 0 / 0 |
| Loong paper | Nomic | envelope | 0 (0) / 0 / 0 / 0 | 0 (0) / 2 / 1 / 0 | 0 (0) / 2 / 1 / 0 |
| Loong paper | Nomic | late | 0 (0) / 0 / 0 / 0 | 0 (0) / 1 / 0 / 0 | 0 (1) / 3 / 0 / 0 |
| Loong paper | Nomic | isolated mean | 0 (2) / 5 / 0 / 0 | 0 (2) / 5 / 0 / 0 | 0 (2) / 5 / 0 / 0 |

| Panel | Tasks | All needs | Localizable | Zero-overlap | Authority |
|---|---:|---:|---:|---:|---:|
| Dolphin Alex | 24 | 55 | 52 | 0 | 15 |
| MuSiQue | 24 | 48 | 42 | 10 | 0 |
| ICICI | 24 | 79 | 78 | 14 | 16 |
| Loong paper | 8 | 40 | 9 | 2 | 0 |

## Paired gains and losses

Cells give **complete tasks · all needs · zero-overlap · authority**, each as gains/losses. Main rows compare to the same encoder’s isolated bank. The late-vs-mean rows use the matched isolated content-pooling control.

| Panel | Encoder | Comparison | U=20 | U=50 | U=100 |
|---|---|---|---:|---:|---:|
| Dolphin Alex | BGE | envelope | +1/−1 · +1/−2 · +0/−0 · +1/−1 | +2/−0 · +4/−0 · +0/−0 · +2/−0 | +0/−0 · +0/−0 · +0/−0 · +0/−0 |
| Dolphin Alex | BGE | late | +3/−0 · +4/−0 · +0/−0 · +2/−0 | +0/−0 · +0/−0 · +0/−0 · +0/−0 | +0/−0 · +0/−0 · +0/−0 · +0/−0 |
| Dolphin Alex | BGE | late vs. mean | +0/−0 · +0/−0 · +0/−0 · +0/−0 | +0/−0 · +0/−0 · +0/−0 · +0/−0 | +0/−0 · +0/−0 · +0/−0 · +0/−0 |
| Dolphin Alex | Nomic | envelope | +1/−2 · +2/−6 · +0/−0 · +0/−2 | +0/−1 · +1/−4 · +0/−0 · +0/−2 | +0/−2 · +0/−3 · +0/−0 · +0/−2 |
| Dolphin Alex | Nomic | late | +0/−1 · +0/−2 · +0/−0 · +0/−0 | +0/−0 · +0/−0 · +0/−0 · +0/−0 | +0/−0 · +0/−1 · +0/−0 · +0/−1 |
| Dolphin Alex | Nomic | late vs. mean | +0/−0 · +0/−0 · +0/−0 · +0/−0 | +0/−0 · +0/−0 · +0/−0 · +0/−0 | +0/−0 · +0/−1 · +0/−0 · +0/−1 |
| MuSiQue | BGE | envelope | +1/−2 · +2/−2 · +0/−1 · +0/−0 | +2/−3 · +3/−5 · +1/−1 · +0/−0 | +1/−5 · +1/−5 · +1/−1 · +0/−0 |
| MuSiQue | BGE | late | +0/−4 · +1/−5 · +0/−2 · +0/−0 | +3/−4 · +4/−5 · +1/−3 · +0/−0 | +1/−2 · +2/−2 · +1/−2 · +0/−0 |
| MuSiQue | BGE | late vs. mean | +0/−4 · +1/−6 · +0/−3 · +0/−0 | +4/−4 · +5/−5 · +1/−3 · +0/−0 | +0/−3 · +1/−3 · +1/−3 · +0/−0 |
| MuSiQue | Nomic | envelope | +0/−2 · +0/−3 · +0/−1 · +0/−0 | +1/−0 · +1/−0 · +1/−0 · +0/−0 | +0/−1 · +0/−1 · +0/−0 · +0/−0 |
| MuSiQue | Nomic | late | +1/−2 · +2/−2 · +1/−1 · +0/−0 | +0/−0 · +1/−0 · +1/−0 · +0/−0 | +0/−0 · +1/−0 · +1/−0 · +0/−0 |
| MuSiQue | Nomic | late vs. mean | +0/−1 · +1/−1 · +1/−1 · +0/−0 | +0/−1 · +1/−1 · +1/−0 · +0/−0 | +0/−0 · +1/−0 · +1/−0 · +0/−0 |
| ICICI | BGE | envelope | +1/−1 · +14/−1 · +2/−0 · +2/−0 | +1/−1 · +17/−3 · +3/−0 · +3/−0 | +2/−1 · +22/−2 · +5/−0 · +3/−0 |
| ICICI | BGE | late | +1/−3 · +15/−8 · +3/−0 · +4/−0 | +2/−3 · +20/−10 · +5/−0 · +6/−0 | +5/−3 · +25/−8 · +6/−0 · +6/−1 |
| ICICI | BGE | late vs. mean | +1/−3 · +15/−9 · +3/−0 · +4/−0 | +2/−3 · +19/−10 · +5/−0 · +6/−0 | +5/−3 · +23/−8 · +6/−0 · +6/−1 |
| ICICI | Nomic | envelope | +1/−1 · +19/−3 · +1/−0 · +2/−1 | +3/−1 · +21/−4 · +6/−0 · +7/−1 | +3/−1 · +25/−4 · +8/−0 · +7/−1 |
| ICICI | Nomic | late | +1/−4 · +25/−9 · +3/−0 · +7/−1 | +4/−3 · +28/−9 · +5/−0 · +10/−1 | +7/−3 · +32/−10 · +11/−0 · +9/−2 |
| ICICI | Nomic | late vs. mean | +1/−4 · +25/−9 · +3/−0 · +7/−1 | +4/−3 · +27/−9 · +5/−0 · +10/−1 | +7/−3 · +32/−10 · +11/−0 · +9/−2 |
| Loong paper | BGE | envelope | +0/−0 · +0/−5 · +0/−0 · +0/−0 | +0/−0 · +0/−5 · +0/−0 · +0/−0 | +0/−0 · +0/−7 · +0/−0 · +0/−0 |
| Loong paper | BGE | late | +0/−0 · +0/−5 · +0/−0 · +0/−0 | +0/−0 · +0/−4 · +0/−0 · +0/−0 | +0/−0 · +0/−6 · +0/−0 · +0/−0 |
| Loong paper | BGE | late vs. mean | +0/−0 · +0/−5 · +0/−0 · +0/−0 | +0/−0 · +0/−6 · +0/−0 · +0/−0 | +0/−0 · +0/−6 · +0/−0 · +0/−0 |
| Loong paper | Nomic | envelope | +0/−0 · +0/−5 · +0/−0 · +0/−0 | +0/−0 · +1/−4 · +1/−0 · +0/−0 | +0/−0 · +1/−4 · +1/−0 · +0/−0 |
| Loong paper | Nomic | late | +0/−0 · +0/−5 · +0/−0 · +0/−0 | +0/−0 · +0/−4 · +0/−0 · +0/−0 | +0/−0 · +0/−2 · +0/−0 · +0/−0 |
| Loong paper | Nomic | late vs. mean | +0/−0 · +0/−5 · +0/−0 · +0/−0 | +0/−0 · +0/−4 · +0/−0 · +0/−0 | +0/−0 · +0/−2 · +0/−0 · +0/−0 |

## ICICI need ranks

Lower is earlier. Each encoder lists isolated / envelope / late. An em dash means the frozen labels have no sufficient span set. The table includes all flagged questions and every other authority need.

| Question | Sufficient evidence need | Authority | Zero-overlap | BGE ranks | Nomic ranks |
|---|---|---|---|---:|---:|
| Q8 | The earlier operating mandate lapses at majority and must be replaced before debits |  | yes | 8333 / 133 / 260 | 777 / 24 / 2644 |
| Q8 | Obtain a fresh specimen signature and fresh KYC under the internal SOP |  |  | 79 / 25 / 172 | 2 / 2 / 5 |
| Q8 | Obtain fresh photographs and ensure current CDD documents at majority |  |  | 31 / 301 / 104 | 1 / 192 / 305 |
| Q15 | Section 26A of the Banking Regulation Act, 1949 and the RBI Depositor Education and Awareness Fund Scheme, 2014 establish the rule | yes |  | 1259 / 231 / 602 | 2270 / 1486 / 4364 |
| Q21 | Splitting a request to fall within a lower approval authority is prohibited | yes |  | 58 / 52 / 1832 | 92 / 724 / 1498 |
| Q21 | A single INR 30 lakh exposure exceeds the INR 25 lakh Branch Manager exception limit and routes to the Regional Operations Head | yes |  | 12043 / 12591 / 435 | 2186 / 7053 / 13744 |
| Q23 | The named RBI 24x7 RTGS availability circular carries a withdrawal notice in the source record | yes | yes | 1577 / 20 / 19 | 285 / 31 / 2 |
| Q24 | The identified RBI perpetual CoA validity circular carries a withdrawal notice and cannot establish the operative rule | yes | yes | 3718 / 17 / 10 | 1579 / 35 / 3 |
| Q24 | Verbatim operative replacement text governing perpetual validity of Certificates of Authorisation for payment system operators | yes |  | — / — / — | — / — / — |
| Q26 | Identify the corpus edition of the RBI Know Your Customer Direction, 2016, as Master Direction DBR.AML.BC.No.81/14.01.001/2015-16 updated August 14, 2025 | yes |  | 1960 / 1168 / 26 | 4954 / 1021 / 21 |
| Q27 | Metro Branch Operations Officer can authorise routine standard requests up to INR 2 lakh | yes |  | 6871 / 1257 / 239 | 295 / 36 / 22 |
| Q27 | Rural Branch Operations Officer can authorise routine standard requests up to INR 2 lakh | yes |  | 6867 / 670 / 425 | 291 / 50 / 28 |
| Q27 | Metro Branch Manager can authorise exceptions and document deviations up to INR 25 lakh exposure | yes |  | 6021 / 558 / 431 | 315 / 52 / 6 |
| Q27 | Rural Branch Manager can authorise exceptions and document deviations up to INR 25 lakh exposure | yes |  | 6019 / 331 / 461 | 313 / 105 / 16 |
| Q27 | Above the Branch Manager exposure limit both matrices route the case to the Regional Operations Head | yes |  | 360 / 415 / 2 | 2 / 67 / 163 |
| Q30 | Level 1 is the Branch Manager or Customer Service Representative, with same-day acknowledgement and resolution within seven working days | yes |  | 4273 / 30 / 151 | 53 / 7 / 5 |
| Q30 | Level 2 is the Regional Nodal Officer, with resolution within 15 working days | yes | yes | 12618 / 686 / 23 | 2732 / 43 / 35 |
| Q30 | Level 3 is the Principal Nodal Officer, with resolution within 30 days of first receipt | yes | yes | 7199 / 131 / 12 | 1315 / 32 / 13 |
| Q30 | Level 4 is the RBI Ombudsman under the Integrated Ombudsman Scheme, available if the bank has not replied within 30 days or its reply is unsatisfactory | yes |  | 10 / 1 / 2 | 26 / 2 / 1 |

## Comparison at equal delivered tokens

The same evidence header and Laya tokenizer are charged to every arm. The frontier is 2,048 delivered tokens per task. BGE and Nomic BM25 rows are identical.

| Encoder | Arm | Complete at U=100 | Complete at 2,048 tokens | Zero-overlap at 2,048 tokens | ICICI authority at 2,048 tokens | Average delivered tokens at U=100 |
|---|---|---:|---:|---:|---:|---:|
| BGE | isolated | 37 | 22 | 3 | 1 | 13,276 |
| BGE | envelope | 34 | 21 | 5 | 3 | 12,819 |
| BGE | late | 38 | 17 | 5 | 6 | 13,196 |
| BGE | isolated mean | 39 | 22 | 3 | 1 | 13,329 |
| BGE | BM25 | 33 | 21 | 0 | 0 | 12,929 |
| BGE | union | 36 | 23 | 3 | 1 | 13,090 |
| BGE | RRF | 37 | 19 | 0 | 2 | 13,170 |
| Nomic | isolated | 38 | 21 | 4 | 1 | 13,937 |
| Nomic | envelope | 37 | 22 | 4 | 2 | 13,138 |
| Nomic | late | 42 | 20 | 7 | 9 | 13,528 |
| Nomic | isolated mean | 38 | 22 | 4 | 1 | 14,049 |
| Nomic | union | 33 | 23 | 4 | 1 | 13,429 |
| Nomic | RRF | 37 | 24 | 0 | 2 | 13,524 |

## Ingestion and cost

Attended encoder tokens include instruction and special tokens. Late inputs are per-source and reuse token states across units. Times are elapsed within the queued run and include thermal pacing. The isolated column is the token count reproduced by the pooled control.

| Panel | Encoder | Attended tokens, isolated / envelope / late | Truncated, isolated / envelope | Late windows (windowed sources) | Envelope / late wall seconds |
|---|---|---:|---:|---:|---:|
| Dolphin Alex | BGE | 535,429 / 710,146 / 540,779 | 66 / 131 | 5,014 (3) | 3.8 / 1.4 |
| Dolphin Alex | Nomic | 555,201 / 729,651 / 560,439 | 69 / 138 | 5,011 (0) | 61.9 / 53.1 |
| MuSiQue | BGE | 159,300 / 266,317 / 152,064 | 4 / 6 | 1,619 (0) | 1.7 / 0.5 |
| MuSiQue | Nomic | 180,776 / 287,788 / 158,540 | 5 / 7 | 1,619 (0) | 28.6 / 15.8 |
| ICICI | BGE | 302,673 / 1,374,889 / 377,051 | 0 / 10 | 805 (112) | 9.9 / 0.9 |
| ICICI | Nomic | 384,237 / 1,456,413 / 351,735 | 0 / 10 | 239 (23) | 257.4 / 54.3 |
| Loong paper | BGE | 313,838 / 764,287 / 389,780 | 6 / 11 | 777 (24) | 8.3 / 2.6 |
| Loong paper | Nomic | 362,294 / 812,723 / 385,067 | 6 / 11 | 202 (24) | 146.8 / 64.0 |

The corrected main-queue job took 1,054.2 s wall and 507.2 s active after subtracting 547.0 s of thermal pauses. The initial unscored job was stopped after a padding-mask error at 75.8 s wall and 69.3 s active. Total queue use was **1,130.0 s wall and 576.5 s active (0.160 GPU-hours)**. The active queue figure includes unpaused host work. Peak CUDA reserved memory was 5.32 GB. CPU scoring took 164.3 s and both attempts used zero training tokens. Late chunking replaced one numeric row per unit and left row dimensions unchanged. On ICICI the Nomic envelope attended 3.79× as many tokens as isolated encoding, while late chunking attended 0.92× as many.

## Reproduction and next step

Verified freeze SHA-256 `8675c302de0f7f25b0a0b4fd881082364e9a9b7a982b3e20bfc75b7f1644260a`. Initial unscored freeze `00c77a5693fad4e0dbed8d723d070d11a41075a60d691e2391e5963fddc44513`. Raw scores SHA-256 `4b8ef3dc977e5a60723e8bc0b622b97a84f3cfab3b2451d25931e557014ae615`. The raw score receipt contains all task-level gains/losses, sufficient-set ranks, logical bytes and delivered token counts. [Protocol](PROTOCOL.md) · [Freeze](FREEZE.json) · [Runner](p10.py) · [Result receipt](RESULTS.json) · [Initial attempt](receipts/INITIAL_PROTOCOL.md) · [Raw scores](<C:/Users/devan/lsr_atlas_data/probes/envelope/8675c302de0f7f25b0a0b4fd881082364e9a9b7a982b3e20bfc75b7f1644260a/SCORES.json>)

On a fresh source-disjoint authority and exception panel, freeze the 2,048-token budget first and compare Nomic late as an additional candidate channel against isolated dense, BM25, deduplicated union, and RRF. Require gains in complete sufficient evidence sets and source-grounded answers. Include a same-document current-versus-withdrawn contrast and an edit/restore under one source pin before choosing the observation bank for the first end-to-end slice.

## Amendment: label provenance (2026-12-01)

The sentinel (`SENTINEL_20261201T1045Z.md` item 5) flagged a risk in this probe's brief. The brief said to use "the SMOKE harness from A/reader/smoke.py". If that had meant the older literal-proxy scoring, the numbers here would not be comparable to the round-2 reference. I checked what the run actually used, and nothing was rescored.

- **Labels.** The verified freeze (`FREEZE.json`, sha256 `8675c302…`) pins the three round-2 adjudicated label files:
  - `round2_dolphin_labels.json` `c6e9367a…`;
  - `round2_musique_labels.json` `39431f08…`;
  - `round2_icici_labels.json` `3fed6292…`.

  On 2026-12-01 the files in `reader/` hash to exactly these values.
- **Scorer.** It is `score_round2.py`, pinned at `874b86a0…`, which also matches the current file. `p10.py:421-489` scores through `r2.sufficient_needs`, `r2.EvidenceEvaluator.rank_cases`, `r2.flat_orders`, `r2.summarize` and `r2.paired`. `smoke.py` supplies only panel paths, I/O and hashing helpers.
- **Controls.** The rows labelled "Nomic isolated" are the round-2 S1 **flat dense** control. They match it exactly, as do the other S1 controls (`FIX_ROUND2.md` S1 table):

  | Control | U=100 | 2,048 tokens |
  |---|---:|---:|
  | Flat dense (Nomic isolated) | 38 | 21 |
  | BM25 | 33 | 21 |
  | Union | 33 | 23 |
  | RRF | 37 | 24 |

  So "38 → 42/72" for Nomic late chunking is measured against the same 38/72 flat-dense reference used by the Reader packet. The BGE rows use the same labels and scorer, but BGE has no round-2 S1 counterpart.
- **Loong is outside the adjudicated set.** Its rows use the D2-v4 **citation-line proxy** labels. They are descriptive only, outside the 72-task denominator, and have no bearing on the gate. Do not pool them with the SMOKE numbers.
- **Not done here: the same-key join row.** The sentinel asked for the same-key-only join from ops amendment 10 (`probes/ops/REPORT.md`) as a row, because some ICICI authority misses may be key-addressable. Adding it needs a new frozen run, which is outside this report-only fix. It belongs in the next envelope freeze, next to the 2,048-token follow-up. Note that ops found exact-key joins gave +0/−0 on ICICI under ops' own labels. Under the round-2 adjudicated labels the effect is unmeasured.
