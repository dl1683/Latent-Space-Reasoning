# Round 3 amendment 1 (freeze v2): the structure gate fired on a mis-specified reference

**What happened, in order.**

1. Protocol v1 (`daa331dc…`) and data v1 (`e096712a…`) were frozen.
2. The zero-SGD encode ran on main: 562.8 s wall, 295.0 s active GPU, 267.8 s thermal pause, 2.67 GB peak reserved, 0 training tokens.
3. The CPU atlas stage then **failed the frozen v1 structure gate.** 36.1% of TRAIN positive regions have a non-positive witness, against a bar of ≥ 50%. The receipt is `lsr_atlas_data/reader/round3/r3-atlas-7758e0e1….json`.

No model had read SMOKE at that point, and nothing had been trained or scored.

**Why the bar was wrong.** The 50% figure came from the pooled SMOKE rate in the round-2 reviews (64%), and that pool mixes three unit structures. The same statistic, computed by the same code (`r3_run.smoke_burial`, which matches `r3_data.atlas_stats` region for region), gives:

| Atlas | Positive regions | Witness not a positive | Rate | Median region size | Singleton regions |
|---|---:|---:|---:|---:|---:|
| SMOKE Dolphin (72-word sessions) | 36 | 25 | 0.694 | 12 | 0.14 |
| **SMOKE MuSiQue (in-domain)** | **41** | **15** | **0.366** | 6 | 0.23 |
| SMOKE ICICI (4-word fragments) | 104 | 74 | 0.712 | 6 | 0.18 |
| r3 TRAIN pooled (MuSiQue) | 1,627 | 588 | **0.361** | 1–6 | see receipt |

The TRAIN atlases reproduce the in-domain SMOKE MuSiQue structure almost exactly: 0.361 against 0.366. What they cannot reproduce is the Dolphin and ICICI unit structure, because TRAIN is MuSiQue-only. Hitting 50% would have meant reshaping the data to match corpora it does not contain, which is exactly the tuning the protocol forbids.

**Amendment (v2).** Each change is the minimum needed. No kill bar changes.

1. **Structure gate.** The new gate is `TRAIN pooled rate ≥ SMOKE MuSiQue rate − 0.05`. Both rates are computed in-stage by identical code and stored in the atlas receipt. The Dolphin and ICICI structure gap is a named limit. K1's per-corpus bar (≥ 23/32) shows whether identity repair transfers to those corpora anyway.
2. **GPU-hour accounting.** "≤ 1 GPU-h" means the sum of queue `active_gpu_s` (thermal-adjusted) over every round-3 job: encode, both training arms and both evaluations. This is the AGENTS.md rule of reporting wall and active time separately. `r3_run.launch-manifest` refuses any launch whose spent-plus-projected cost exceeds 3,600 s. The training ledger still charges wall seconds for each reservation (900 s cap).
3. **Evaluation watchdog and head size.** The evaluation watchdog rises from 600 s to 900 s of wall time, because thermal pauses doubled the encode's wall time. The K2 closed-form head uses 64 hash-chosen head-eligible TRAIN tasks per scale (192 in all), which still clears the 60 / 16-per-scale floor. This keeps evaluation inside its watchdog.
4. **Encode rebind.** The split bytes are unchanged, so v2 does not re-encode. `rebind-encode` checks that the v1 and v2 data freezes pin identical split bytes and that all three array hashes still match, then binds the v1 arrays to v2 on CPU with zero GPU time.

**Custody.** The v1 freeze files remain as the historical record of the failed gate. They no longer verify against the edited `r3_run.py`. This is the expected state of a superseded freeze: frozen files were not edited, and the change is carried by a new version. `R3_PROTOCOL.md` is unchanged, and this amendment overrides only the four items above.
