# Empirical Lessons & Decision Table (Updated 2026-12-18)

Durable empirical findings from archived work, December 2026 benchmarks ([EXPERIMENTS.md](experiments/EXPERIMENTS.md), [RESULTS.md](atlas/benchmarks/RESULTS.md)), and private reflection receipts. Statuses apply strictly to the stated scope.

**Active priorities** (details in [DESIGN.md §5](DESIGN.md)):

- **Phase 1 (banked baseline, frozen).** The CPU-only Tier-0 plan of pointers to distinct sources cut total tokens on a 518-document PDF/DOCX library, mostly in cached input. It also cut tokens on the unfamiliar multi-crate Rust repository `ripgrep`. Software results overall were mixed.
- **Arm E (rejected).** Pre-baking excerpts into the first turn led agents to stop early and dropped answer completeness.
- **Flat-chunk ceiling.** On `pytest`, reference documentation and the changelog crowded implementation code out of the flat index. On the familiar `httpx`, there was no gain.
- **Phase 2 (active direction).** A self-maintaining predictive world state $W_t = (D_t, Z_t, R_t)$ over sparse conditional transitions, preserving positive, negative and environmental dependencies ($D^+ \cup D^- \cup D^{env}$). Learned action-conditioned latent dynamics come only after that predictive signal is established.
- **R30 reader qualification.** Parked. Its falsifications below stand.

## 1. Decision table

### Established within scope

| Mechanism / Finding | Strongest Control | Measured Result | Scope & Reopening Condition |
|---|---|---|---|
| `bounded_rrf` (`c=8, coord=0.0`, ordinary RSJ IDF) on anchored code | Legacy convex IDF + coordination | `H_recall@8` `0.264 -> 0.542`, complete sets `0/12 -> 4/12` | 12 anchored coding tasks; verify on fresh unseen repo families |
| Bounded fusion + heading links on 8B replay | Ordinary RRF (`359/720`); matched-cap hybrid (`526/720`) | Unrestricted complete sets `359 -> 491 -> 561 / 720`; matched-cap `359 -> 467 -> 526` (tied hybrid at `526`); `104/106` matched disagreements already had complete pools | Offline 720-question replay, not live answer generation |
| Fixed directory + `block4` subspace compression | FP32 refinement (`589/720`) | `585/720` in `15.70 MB` payload + manifest; `Directory.extend` `0.089 s` vs `3.67 s` refit | 720-question replay; must be verified under heavy churn & live opens |
| Incremental maintenance recall & custody | Full rebuild | 248-question churn recall parity (`171/248` vs `170/248`), `0` retired pointers; separate pytest release transition cut wall time `61%` via unit-vector reuse (`c73aaa13`) | Ambient precision guard merged (`atlas/embed.py`); heavy-churn disk/time still open |
| ONNX `singleton_bs1` + `1024 B` `--fast-cpu` | Batch > 1 INT8 (`0.019–0.027` drift) & `2048 B` (`69.0%` truncation) | `0.0` drift, `99.1%` reuse, truncation `69.0% -> 0.089%` | Recheck singleton parity on every new ONNX export |
| Verified lead retention (`follow_id`) & `CoreReadSession` | Portable no-follow two-search control | Portable two-search replay gained `+62` (directory) / `+63` (graph) complete sets on 560 questions; production `CoreReadSession` live gain remains open | Requires real harness adoption across multi-turn sessions |
| Exact-content twin suppression in `orient()` (`d99b46f1`) | Same blind `k=8` Airflow policy without twin dedup | Duplicate opens `9/48 -> 0/48` (`8,801 -> 0 B` dup), `gate_until_none` completion Turn `4 -> 3`, `0` custody failures, occurrence-sensitive `CoreReadSession` version comparison preserved (`unit 66` rank `1 -> 1`) | Overall Airflow completion stayed `2/12`; solves duplicate slot waste, not rank dominance |

### Rejected within scope (do not repeat)

| Mechanism | Strongest Control | Measured Result | Scope & Reopening Condition |
|---|---|---|---|
| Frozen full-depth isolated & fixed-reference KV shortcuts (`G, L, N, LN, JL, LJ`) | Raw & joint KV (`16/16`, `+19.44/+19.13` nats) | R25 (`80783cde197b`, official verdict **`MIXED_OR_UNRESOLVED`**): `LJ00=+12.86 (7/8)`, `LJ01=-6.61 (1/8)`, `LJ10=-1.96 (3/8)`, `LJ11=+14.80 (7/8)`, `LN=5/8 (+0.157)`; order contrast `kappa=+9.06` > content `mu=+4.77` | Engineering retirement of tested frozen 8B full-depth shortcuts; reopen only with reconstructed interactions |
| Rank-1 closed-form direction edit (R16) | Unedited, reversed & shuffled controls | `72/103` training fixes, `89/192` transfer across all four arms (oracle `98/192`) | Frozen MuSiQue 1-direction edit; reopen only with family-disjoint multi-rank transfer |
| Scoring-only tweaks on identifier-free code (33M compact local encoder) | 15 frozen scoring arms | **0/12** complete hunk sets (`H_recall@8 <= 0.083`) | Frozen 33M encoder; reopen only with stronger encoders or offline enrichment |
| Forced no-think (`<think>\n\n</think>`) greedy 8B local reader on multi-span code/revision counterfactuals | Raw qualification gate (R26, R27, R28 Stage-1) | R28 Stage-1 (`a4a3cd37`, `COMPLETE`, `instrument_valid=true`, `15.89 s` active execution, `57.8–59.5 ms/fwd` via explicit `repeat_kv` + `EFFICIENT_ATTENTION`): `0/4` grounded Dispatch (identical output across `east=False/True`), `0/2` abstention, `0/2` Revision (`"They match."` on both) -> `RAW_EXTRACTION_DEFICIT` | Retired for Gate 1/3 alongside the native-thinking 8B local reader below |
| Native-thinking 8B local reader (`enable_thinking=True`, model-card sampling, `max_new_tokens=1024`) on Gate 1 | Raw qualification gate (R29 Stage-1, `ee6482f8`) | Distributional parity passed (`full_tv <= 3.64e-7`, `KL = 0.0`, `32/32` paired seeds); `3/3` completed Dispatch flips answered (`269–540` tok), then `dispatch_T_ne` exhausted all `1,024` tokens looping inside `<think>` (`0` answer tokens, `643 s` row wall, `~144 MiB` decode KV) -> `THINKING_BUDGET_DEFICIT` | Both no-think and native-think 8B local reader modes retired from Gate 1/3; pivot to a dense non-thinking compact local reader |
| Monotone rank accumulation (`best_rank`, `cumulative RRF`) for multi-turn Airflow discovery | Initial `top-4` (`4/12`) & blind `k=8` iterative `orient()` (`2/12`) | Offline replay across all `1,024` returned spans stayed `2/12` under both `best_rank` and `cumulative RRF`, while `initial top-4` reached `4/12` (iterative reorientation demoted the needed fixture on the compact-encoder `gate_until_none` run) | Monotone rank accumulation cannot fix rank-dominated follow loops; test complementary-operand signals from existing snapshot state |
| Fixed `max_per_source` (`1..8`) on `HashingEncoder` + `bounded_rrf` for Airflow discovery | Uncapped `HashingEncoder` + `bounded_rrf` | Gate runtime rank `14`, Dispatch ranks `32/51`; every fixed source cap `1..8` recovered `0/2` complete pairs (trading one missing operand for another) | Missing candidate reach cannot be repaired by diversity caps alone; evaluate semantic encoders & blind `follow_id` |
| Heavy-churn maintenance cost hurdles (30 batches) | Fresh rebuild | Cumulative time `0.57x` (missed `0.25x` hurdle), disk `138 MB` vs `11 MB` | Unbounded retention; reopen only with bounded-retention compaction |
| Frozen Atlas `+5 pp` zero-overlap claim over iterative hybrid (G4) | Iterative hybrid (`25.2%`) & blind lexical (`18.0%`) | Atlas `24.5%` (`-0.7 pp`, 95% CI `[-5.9, +4.3]`), `2.11x` wall time | One frozen recipe on one prose corpus; reopen on fresh family-disjoint benchmark |
| Universal tokenwise BF16 residual persistence at 5M scale | Exact prefix reuse & nominal text (`1.28–2.56 GB`) | `8,192 B/tok` = **5.24–10.49 TB** at 5M $\times$ 128–256 tok units; derived tail KV `73,728 B/tok` at $k=18$ | Arithmetic bound; use compact universal state + selective rich retention |
| Static runtime privacy memoization & rigid domain parsers | Direct unmemoized orientation & parser-free baselines | `+28.8 ms` slower across 744 identical pairs; rigid pipelines failed blind search | Reopen memoization only at ingest time with query-specific scrubbing intact |
| Unconditional neighbor promotion, naive pooling/PCA, direct writer map exposure | Plain search / opened raw spans | Hurt complete sets (`439 -> 432/560`), lost `12.7 pp`, dropped grounded F1 `0.607 -> 0.233` | Never expose unverified map prose directly to the final claim writer |
| Persistent conditional state $R_t$ as a predictor of unseen real consequences (R44) | Strongest simple predictor over the same independently retained observations | `-2.41 pp` on `249` interacting outcomes | Learned action-conditioned latent dynamics stay gated; reopen only with a representation that beats the simple predictor on held-out interacting outcomes |
| Consequence-bank acquisition on source-only `pytest` backports (R45 Stage 3A, single official shot) | Strict per-arm success criterion, arms `A1–A5` | **`REJECT_ACQUISITION`**: `0` strict successes across `A1–A5`; post-freeze census saw `0` outcome changes (bank blind to every backport) | Binding limit is acquisition breadth / observable resolution, not ranking; official shot locked, do not rerun |
| Speculative offline 8B prose pre-reading (joint or independent compressed notes) (R46) | Raw verified spans, blind-graded | **`REJECT_READER`**: `4/7` raw vs `0/7` joint and `0/7` independent compressed, at `107.5 s` / `1.96 kJ` per pair joint (`127.4 s` / `2.26 kJ` independent) | Retired; compressed prose never substitutes for opened raw spans |
| Blind cross-doc change-sensitive discovery, arms `A3`/`A4`, 4 corpora (R47 Stage 1B-0 CPU preflight) | Preflight gates before any live harness spend | **`PASS: false`**: `481,062` units indexed, `425/425` single-chunk spans verified, `6/8` infrastructure/custody/stability gates pass; discovery-opportunity and mechanism gates fail (`0/8` complete episodes for both `A3` and `A4`, `1` newly recovered unit in `1` group, `0` natural rectangles). Incremental `v2` `maintain()` ran `7.0x` / `45.4x` faster than `v1` initial build on two corpora (not a separate `v2` rebuild comparison); `A3` reached `100%` document-level source recall on `7/12` episodes | Live 48-session harness run cancelled before spending tokens; document-level reach is not span-complete discovery (and `G1` is an operational backfill transition, not a strict prospective time split). Reopen only with a mechanism that completes blind cross-doc episodes offline |

### Invalid or inconclusive (kept for instrument hygiene)

| Record | Official Status | Key Lesson |
|---|---|---|
| R32 exploratory signature-to-body selector | Exploratory diagnostic (do not ship) | Reached `6/12` complete Airflow sets (physically verified on BM25, replayed on the compact local encoder) and survived moving `loop_ti` to EOF, but failed a behavior-preserving keyword rewrite (`BaseOperator(**{"task_" "id":"terminal"})`) under identical 101-unit geometry and rankings; removing `task_id` erased both gains. Same-version callback+predicate custody also tightens attainable follow completions from `6/6` to `4/6` |
| R21 (`r21_joint_kv_receipt.json`) | `INVALID_CACHE` | Validate exact cache geometry & isolation before interpreting deltas |
| R23 v4 & R24 (`r23_neutral_prep_v4.json`, `r24_abc_factorial.json`) | `INVALID_CONTROL` | Mechanical/control invariants gate scientific conclusions strictly |
| Historical small-panel live harness pilots & `gate4a_harness` | Exploratory / asymmetric verification | Earlier token drops coexisted with score regressions; not product proof |
| `embedding_binding_probe` (`1/32` pairs) & `native_nf4_fit` | Scoped diagnostic failure | Single paired AdamW update connected gradients but missed both second-hop navigation replays |

### Open — decisive next tests

| Open Question | Decisive Test |
|---|---|
| Can persistent conditional state $R_t$ predict unseen real consequences more accurately or economically than the same independently retained observations? | R44 answered **no** within scope (`-2.41 pp` vs the strongest simple predictor; see Rejected). Next decisive test: a representation that beats that predictor on held-out interacting outcomes; only an established predictive signal admits learned action-conditioned latent dynamics |
| *(Parked — superseded as the active priority by Phase 2.)* Does the compact local reader (`enable_thinking=False`, greedy `max_new_tokens=64`) qualify on the 20-case 3-stage factorial (`8 -> 4 -> 8`: 16 equal-byte 4-factor ownership worlds including 8 equal-value `FF`/`TT` controls + 4 variable-length abstention and revision controls)? | R30 Gate-1 raw qualification (24-producer cache parity + strict thermal envelope) |
| Conditional on Gate 1: does byte-identical compositional reuse from 6 independently acquired observation variants across all 16 Dispatch worlds preserve crossed causal behavior under `Released` vs `Source-local` vs `Compact` (plus `Explicit` sink/position diagnostic, logical RoPE end parity, and zero per-layer-input leakage)? | Gate-3 6-observation -> 16-world compositional reuse test; advance the simplest causally sufficient representation (including `Source-local`) to maintenance, and keep WSP frozen unless Gate 3 localizes a transferable ownership/invariance failure |
| Which independently acquired representation preserves computational relationships across behavior-preserving edits (relocation, equivalent spelling) while staying sensitive to genuine operand changes? | Invariance-vs-sensitivity diagnostic over existing representations & blind `k=8` `CoreReadSession` verification across edits and withdrawals |
| Does persistent `orient()`/`maintain()` cut real harness cost per grounded completion across recurring revisions? | Paired equal-full-budget live harness runs after restart & single-source edits; gated on an offline preflight that passes discovery and mechanism (R47 Stage 1B-0 did not) |

## 2. Eight enduring engineering laws

1. **Separate discovery, selection, verified opening, and evidence use.** Never collapse funnel losses into one score.
2. **Preserve source identity and revision provenance.** Derived state must bind to pre-tokenization sanitized inputs, model/tokenizer digests, and generation pins; deleting an amendment never resurrects a withdrawn predecessor.
3. **Qualify the raw reference first.** Never attribute memory failures before proving the uncached raw reader passes the task.
4. **Test causal binding with fixed-pointer content swaps.** Keep slot positions, metadata, and queries fixed while swapping only operand content.
5. **Reconstruct interactions whose operands changed.** Persist source-local state; never reuse cross-source KV across modified inputs.
6. **Charge the full lifecycle.** Count writes, storage, transfers, derived working memory, maintenance, verification, and fallback — and compare against exact prefix reuse and blind search.
7. **Gate every weight edit against honest controls.** Require unedited, shuffled, random, family-disjoint, and memory-off parity before promotion.
8. **Separate instrument validity from scientific verdicts.** Never overwrite immutable receipts; block promotion whenever mechanical or adjudication checks fail.
