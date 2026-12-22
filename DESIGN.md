# Latent Atlas Design — Active Research Architecture & Decision Boundaries

> **Role:** Active research architecture and falsification boundaries toward [GOAL.md](GOAL.md). For exact shipped behavior and custody rules see [ARCHITECTURE.md](ARCHITECTURE.md); for verified wins and retired dead ends see [LESSONS.md](LESSONS.md).

## 1. The core problem

Every agent and system repeatedly pays to rediscover and recompute unchanged context across tasks and edits. Our objective is to lower **lifecycle cost per correct, useful outcome over a changing corpus**, charging writes, persistent storage, reads, maintenance, verification, and fallback together.

The fundamental technical tension is **preserving useful computation across changing evidence without preserving obsolete cross-document interactions**:
- Independent per-source encodings survive edits cleanly, but our R22–R25 experiments showed that frozen full-depth isolated KV and fixed-reference preparation shortcuts fail or invert under source reordering.
- Jointly encoded contextual prefixes solve multi-document reasoning cleanly, but editing an early source invalidates every downstream cached token.

## 2. Three kinds of state

Persistent working state $W_t$ has one definition throughout this document: three distinct layers rather than one monolithic cache.

$$W_t = \big(D_t,\; Z_t,\; R_t\big), \qquad Z_t = \{Z_i\}_{i \in \mathcal{A}_t}$$

1. **Custody ($D_t$, shipped):** immutable generation manifests `(epoch_id, data_version)`, raw/derived tagged pointers, and withdrawal/revocation ledgers.
2. **Per-source latent state ($Z_t$, shipped):** compact, independently maintained latent state $Z_i$ for every active observation in the corpus (currently shipped as centered dense vectors, fine compressed multivectors, and sparse lexical signatures).
3. **Sparse predictive state ($R_t$, Phase 2 research, §5):** verified observations and their conditional consequences.

**Optional, later extensions (not part of $W_t$):**

- **Selectively retained rich state ($\{H_i^k\}_{i \in \mathcal{H}_t}$, $\mathcal{H}_t \subseteq \mathcal{A}_t$, research):**
   - Higher-cost per-source intermediate representations retained *only* for observations whose measured reuse earns their storage, write, and invalidation cost — never materialized universally for every chunk.
   - Temporary cross-source interactions are reconstructed dynamically at query time from *current* operands (never persisted as stale cross-source KV).
   - Absent rich state must never cause an implicit raw file read inside `orient()`; the harness remains the sole owner of raw opens.
- **Reusable learned operations ($\theta_t$, including Weight-Space Programming):**
   - Shared reader, addressing, and cross-observation reconstruction operators adapted via analytical closed-form / WSP solves or targeted edits — strictly gated against unedited, shuffled, random, and family-disjoint controls (including memory-off parity).

## 3. Implemented vs. proposed components

| Component | Status | Reference |
|---|---|---|
| Immutable generation pins, raw/derived pointers, `CoreReadSession`, logical withdrawal | **Shipped** | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Parser-free chunking, centered dense + BM25F + `bounded_rrf`, exact-content twin suppression, content-addressed unit reuse | **Shipped** | `atlas/engine.py`, `atlas/snapshot.py` |
| ONNX singleton CPU path, lean MCP, `opened` receipts & `follow_id`, container extraction, canonical GPU guard | **Shipped** | `atlas/cli.py`, `atlas/mcp_orient.py`, `atlas/extract.py`, `atlas/gpu_guard.py` |
| Packed pre-RoPE / checkpoint KV primitives & content-addressed `KvBankStore` | **Experimental (frozen; R26 sweep suspended)** | `atlas/kv_reader.py` |
| Phase 1 banked baseline: CPU-only Tier-0 distinct-source pointer plan | **Banked (measured wins; see §5)** | `atlas/engine.py`, `atlas/cli.py` |
| Phase 2 self-maintaining predictive world state $W_t = (D_t, Z_t, R_t)$ | **Active research direction (proposed)** | §5 below |
| Reader qualification (compact local reader), compositional reuse (`6 -> 16` worlds) & incremental L0 statistics | **Parked (R30–R32 sequence; R50–R51 Gate-1 `KILL_READER_QUAL` on 4B/8B non-thinking readers retired synthetic Airflow counterfactual prompt-template tuning, and its `542`-token worlds (`8.64%`/`10.99%` prefill share in Runs 3/4) are too short for latent maintenance to pay; future latent-composition tests target natural, family-disjoint multi-document changing corpora where prefill/maintenance dominates decode; falsifications kept in §6 and [LESSONS.md](LESSONS.md))** | §4, §6 below |
| Multimodal cross-modal alignment & region/time pointers | **Deferred until text/code gates pass** | [GOAL.md](GOAL.md) |

Production note: eligible disk-backed snapshots use mapped views (`atlas/engine.py`, `atlas/snapshot.py`) rather than unconditional full per-generation copies, and all shipped CLI/Python interfaces follow `atlas/engine.py`, `atlas/cli.py`, and `atlas/__main__.py` (no separate `mode="fast"|"deep"` or `maintain(ops)` DSL).

## 4. Economic boundary — why universal rich checkpoints fail

For an 8B 36-layer transformer ($d = 4{,}096$, BF16) with per-source checkpoint depth $k$:

$$B_{\text{residual}} = 4096 \times 2 = 8{,}192\text{ B/token}, \qquad B_{\text{current}}(k) = 8{,}192 + 2{,}080 k + 4\text{ B/token}$$

$$B_{\text{tail}}(k) = 4{,}096 (36 - k)\text{ B/token} \quad (\text{temporary derived upper-layer BF16 source KV})$$

| Representation ($k = 18$) | Bytes / token | 5M units $\times$ 128–256 tokens |
|---|---:|---:|
| Nominal 2-byte compressed text | ~2 | 1.28–2.56 GB |
| Delayed residual $H^k$ alone | 8,192 | **5.24–10.49 TB** |
| Existing packed checkpoint ($r = 0$) | 45,636 | 29.21–58.41 TB |
| Temporary derived tail KV (serving working set) | 73,728 | Per active working set only |

Universal tokenwise BF16 residuals exceed practical storage budgets by orders of magnitude, and delayed reading still materializes a substantial temporary upper-layer KV working set at query time.

**Exact reusable prefix competitor:** Let $u$ be the fraction of source-local checkpoint computation reusable after edits, and $p$ be the fraction of source tokens covered by an ordinary exact causal prefix cache. Under simplified linear source-layer accounting ($F_{\text{checkpoint}} \approx (36 - u k) N f$ vs $F_{\text{prefix}} \approx 36 (1 - p) N f$), checkpoint recomposition beats exact prefix reuse only when:

$$p < \frac{u k}{36}$$

At $k = 18, u = 1$, a 50% shared exact prefix already matches the idealized source-layer savings (before charging write cost $W$, transfer, maintenance $M$, or kernel differences). Checkpoints therefore only have an economic lane on workloads with frequent early edits or changing source combinations over mostly unchanged observations — and only when warm read latency $T_k < T_0$ amortizes $W + M$ within realistic reuse counts $R_{\min} = \lceil (W + M) / (T_0 - T_k) \rceil$.

## 5. Active priorities

**Phase 1 — banked baseline (frozen).** In the measured Phase 1 evaluation configuration, the Tier-0 path ran on CPU only, used bounded fusion and returned pointers to distinct sources. The shipped CLI does not yet default to that configuration: `python -m atlas.cli orient` uses a soft per-source cap (`--max-per-source 2`, exceeded to fill `k`) until the distinct-source preset is promoted. Savings depended on the workload:

- **518-document PDF/DOCX library.** Total tokens fell 30.8–38.0% across two coding-agent harnesses, and most of that reduction was cached input.
- **`ripgrep`, an unfamiliar multi-crate Rust repository.** Tokens also fell, with accuracy tied or slightly higher.
- **Arm E (rejected).** This variant pre-baked verified excerpts into the first turn. Agents stopped early and answer completeness dropped, so plans stay pointer-only and the harness opens raw spans itself.
- **Harness-instruction caveat (Review #34).** The historical Phase-1 harness driver gave Atlas-arm sessions extra parallel-reading and follow-up-search prompt guidance not identically matched in Blind Search, so the Phase-1 token drops above require matched-instruction confirmation in any future live test.
- **Flat-chunk ceiling.** On `pytest`, reference documentation and the changelog made up 24.5% of the flat index and crowded out implementation code. On the small, familiar `httpx`, the Atlas gave no gain.
- **R49 paired adaptive-agent pilot (`VERDICT: FAIL`).** Across `24` isolated live sessions and three symmetric arms, `Atlas_A3` tied `Blind` at `8/8` strict completions but missed grounded-quality parity (`99.00` vs `99.50/100`), used `+4.87%` tokens, and cost `+0.44%` provisionally (`+0.75%` under same-regime zero-cross-session-cache sensitivity), failing the aggregate, per-strict, and group-reduction gates. `Hybrid_A2` used `+14.83%` tokens and `+5.82%` provisional cost. `Atlas_A3` saved `-12.5%` tokens / `-4.7%` cost on lexical tasks but regressed `+16.0%` / `+4.5%` on latent tasks. Trace recount across all 24 verified receipts showed `Atlas_A3` saved `9` `Grep` calls (`42 -> 33`, `-21.4%`) but issued more `Read` calls (`39 -> 51` total; `24 -> 35` derivative reads, `16 -> 27` windowed vs `8 -> 8` unwindowed, returning `311,025` vs `316,287` bytes); `69,601` of `69,913` excess tokens were cached-input multi-turn replay (`G3_T2` alone added `+186,419` tokens; excluding it yields `-12.0%` tokens yet `+0.74%` cost), leaving `3.88` CPU-hours initial build + `13.54` min maintain + `3.87` GiB storage unamortized.

**Retired economic boundary.** Static un-previewed pointer-list `orient()` is retired as an economic accelerator for frontier adaptive agents over pre-extracted searchable text corpora (`93–2,628` docs). Do not hill-climb pointer-ranker heuristics. Pivot to work plain `Grep`+`Read` cannot match: verified persistent state/synthesis that eliminates repeated raw-file reads, un-greppable/multimodal or much larger corpora, and direct persistent latent-space reading aligned with [GOAL.md](GOAL.md).

**Phase 2 — active direction: a self-maintaining predictive world state.** The state is the $W_t = (D_t, Z_t, R_t)$ of §2:

- $D_t$ is the custody layer.
- $Z_t$ is the per-source latent state.
- $R_t$ is new: a sparse predictive state over verified observations and their conditional consequences.

Selective rich state $\{H_i^k\}$ and learned operations $\theta_t$ remain the optional, later extensions of §2, outside $W_t$.

Execution traces propose hypotheses. Support is established only by controlled operations and independently checked evidence. The target Phase-2 contract (not yet shipped) is that custody preserves exact positive ($D^+$), negative ($D^-$) and environmental ($D^{env}$) dependencies, and `maintain()` invalidates the derivations those changes affect, publishing through the existing custody machinery. Today the shipped `atlas/snapshot.py` reconciles changed source files and their vectors; relationship-level conditional invalidation does not exist yet.

The decisive question is whether persistent conditional state predicts unseen real consequences more accurately or more economically than the same independently retained observations. Learned, action-conditioned latent dynamics are admitted only after that predictive signal is established.

**R52/R52b RBI circular pilots (both `INCONCLUSIVE_INSTRUMENT`) and R53 Stage 0 consequence-revision qualification (`KILL_D0_R53`).** On authentic local RBI circular worlds (`4,112–4,899` tokens across R52/R52b), prefill dominated decode (`77.26%` aggregate share in R52 and `77.10%` in R52b vs R51's `10.99%` at `688` tokens), consistent with the pivot toward natural multi-document corpora. Unchunked 8B BF16 prefill hit a hard `90.0°C` thermal abort in World 4 (R52, under external host GPU load), and non-thinking 2-hop citation accuracy was `0/3` in both R52 and R52b, retiring the header-citation formulation without reruns. Round 53 Stage 0 then tested natural multi-document consequence revision under amendment and withdrawal (`6` authentic RBI worlds `A0..A3, B0..B1`, `28` decisions × `2` exact reverse orderings) with `1,024`-token chunked prefill, verified `DynamicCache.crop()` question rollback, and single-token A–E choice scoring (`IDs 32–36`). On CPU before GPU execution, a citation+date-indexed RBI parser scored `28/28` (vs `11/28` lexical, `22/28` unscoped, `26/28` scope-aware), bounding Stage 0 strictly as an engineering/reader-qualification check (`engineering_smoke_only=true`, `model_necessity_evidence=false`). On GPU (`14/14` instrument checks PASS, `93.28 s` total wall time, `1` world entered / `1` decision evaluated, `69.0°C` whole-run peak across `56` samples, `17,200 MiB` peak VRAM, `2.12 GiB` peak RSS, `4/4` exact greedy parity vs FP32 eager, `1.216 s` for `4,479`-token chunked body prefill + sync over `3` cached sink tokens, `0.128 s` for the `165`-token question-suffix forward + sync followed by verified exact rollback), non-thinking `Qwen3-8B` cleanly produced single-token choice output (`unrestricted_top_id = 34`, `"C"`) yet failed Decision #1 (`A0/early/A-Q1`, truth **`A`**, picking co-operative-bank distractor **`C`** by `+9.50` logits, `47.25` vs `37.75`), halting immediately at `KILL_D0_R53` with zero `I36`/`J28` spend ([LESSONS.md](LESSONS.md)). Non-thinking `Qwen3-8B` direct 1-token `D0` is retired for this RBI consequence-revision setup.

**R54 / R54b identical-multiset ownership & currency collision (`INCONCLUSIVE_INSTRUMENT` -> `T64` retired; `KILL_D0_R54B`).** Four counterbalanced MultiNLI worlds (`W00..W11`, `9` cases = `36` decisions, `1,128` body tokens / `1,131` cached prefix, `0` body-token and body-embedding multiset difference across all `6` pairs; body-only `WorldStateCompiler` max diff `2.235e-8` vs role-tagged `9.55e-5..3.47e-4` FP32 pre-persistence) survived all `6` CPU controls (`8/10/12/8/24/28` total, `0/6/8/4/16/20` crossed; strongest `c6_bge_contrast` `28/36`, failing `0/4` on Case 1 and Case 9). In Run 1 (`300.87 s`, `INCONCLUSIVE_INSTRUMENT`), `D0` passed `W00/Case 1` (`0.288 s`, `47.75` vs `46.75`) while `T64` (`<= 64`-draw budget-forced thinking) burned `135.96 s` (`121.55 s` in `pace()` waits, with `8` cooldown pauses run-wide and a `75.0°C` peak) on prompt-rephrasing filler and flipped `"A"` to `"B"` (`43.5` vs `44.25`), retiring `T64`. In clean `D0`-only R54b (`122.11 s`, `18/18` instrument checks PASS, `71.0°C` peak across `54` samples, `0` pauses, `16,708 MiB` peak VRAM, `2.21 GiB` peak RSS, `0 B` KV residue, `648` Efficient + `180` reference calls), `D0` passed `W00/Case 1` (`47.75` vs `46.75`, `0.235 s`) and `W00/Case 2` (`40.0` vs `47.0`, `0.151 s`) but failed **`W00/Case 3` (`C3_passive` active-to-passive voice reversal)** by `+5.25` logits (`48.5` vs `43.25`, `0.152 s`), halting at `KILL_D0_R54B` with zero `J28`/`WSP` spend ([LESSONS.md](LESSONS.md)). Both `D0` and `T64` on frozen `Qwen3-8B` are retired for this panel.

**R55 / R56 multimodal persistent-feature probes on `Gemma-4-E4B-it` (both `INCONCLUSIVE_INSTRUMENT`, 2026-12-21).** On Flickr30k image albums, a 2-pass digest-verified streaming load (`2,130` tensors, `15.99 GB`; R55: `26.15–27.72 s`, `<= 2.98 GiB` peak RSS, `<= 15,864 MiB` VRAM; R56: `35.09–36.19 s`, `<= 15,984 MiB` VRAM) and Efficient SDPA (`0` fallbacks) gave a clean systems path. The banked result, reproduced in both R56 runs: pre-projector vision features persisted at matched vision batch size (`4`) reload `sha256-exact` and reinject with `0.0` logit difference over the full `262,144`-entry vocabulary, while changing only the vision batch size (`1` vs `4`) moves features by `512.0` and logits by `0.875`. Persistent visual state is therefore exact only when its encoding geometry is pinned. Two reader findings bound the next build: BF16 softcapped logits tie on sub-`0.5` raw margins, so choice scoring reads pre-softcap FP32 logits; and the model perceives single photos well (`19/20`) yet resolves 3–4-image single-token counterfactual cells at only `10/16`, below a `12/16` attribute-equality rule over its own single-photo answers (an observation from two families in an inconclusive run, not a localized cause). The R55 preflight speedup for reloaded features (`123.0 ms` vs `173.4` Prefix / `216.1` Raw) comes from one item all arms answered wrongly and is not a lifecycle saving ([LESSONS.md](LESSONS.md)). R56 tuning is frozen.

**R57 — pivot to bounded shared-corpus demand and Atlas economics.** A persistent mechanism pays only where real workloads repeatedly reuse the same documents or relations, so demand is measured before another mechanism probe. Re-inspection of all `24` R49 session traces found `0` document pairs recurring between the two tasks of any corpus/arm combination across `96` successful document reads (out of `143` successful `Read` calls; `Grep` exposures excluded). The zero-model Stage 0 audit (`1.04 s` CPU) found `3` shared `dev` corpora with `>= 5` distinct task families (`firm-knowledge/dms` `43`, `mini_dog` `8`, `servicenow` `5`) but `0` admissible traces, so it returned `INCONCLUSIVE_INSTRUMENT`. The decisive evidence is attested `dev` traces that separate discovery (`CH1`), independent document reuse (`CH2a`) and relational joint reuse (`CH2b`), charged at full lifecycle cost per correct completion.

**R57 Stage 0.5 Wave A — first attested live traces (`Mini Dog`, 2026-12-22; frozen Stage 0 audit `INCONCLUSIVE_INSTRUMENT`).** `8/8` preregistered `dev` families × `3` matched arms (`blind_search` over a frozen BM25 + exact-phrase index, `latent_atlas`, `iterative_hybrid`) gave `24` admitted sessions (`0` rejected, `0` custody defects) over `66` SEC filings (`3,218` pages, `4,798` windows). Against `blind_search`, `latent_atlas` used `-9.7%` parent tokens, `-11.5%` thinking tokens, `-18.8%` searches and `-1.4%` cloud spend (`99.5%` of the saved tokens were cached input; cache writes barely moved) at a tied blinded score (`0.5000` per arm) with `0/8` strict completions in every arm, so strict cost per complete is undefined. Its `508.6 s` CPU build (`13,744` units, small CPU sentence encoder) on top of `47.5 s` shared prep means no lifecycle win at this size; `iterative_hybrid` cost `+12.4%` spend and `+19.7%` tokens with `0` reseeds. Measured demand is physical container reuse, not exact repeated delivery: re-opened PDF containers (`CH2a`) carried `61.3%` of opened container bytes, but exact delivered-window recurrence was only `12/71` opens = `18.0%` of delivered text bytes on `blind_search` (`16.0%` `latent_atlas`, `13.4%` `iterative_hybrid`); pre-open discovery (`CH1`) was `21.7%` of tool calls, with co-access at `125,880,872 / 211,139,702 B` (`59.6%`) but `0` co-access events beyond `CH2a`, and comparison invoked in `0/24` sessions; relational reuse (`CH2b`) remains unmeasured, not zero. Next: the scale regime (`firm-knowledge/dms`) and cheaper, denser orientation that removes repeated reads ([LESSONS.md](LESSONS.md), receipts there).

**R58 Stage 1 Wave A — compact structural orientation (`Mini Dog`, 2026-12-22; promotion blocked, fail-closed on `G2`/`G3`/`G4`).** The same `8` `dev` families × `3` matched arms (`blind_search`, `compact_lexical_orient` `lambda=0`, `compact_latent_orient` `lambda=1` with SVD `k=128`; `<= 2,048 B` wire payload, identical instructions, equal 25-call budget) gave `24` admitted sessions.

- **Build and maintenance are now cheap.** Cold build took `1.70 s` (`4.92 MB`) lexical and `3.62 s` (`11.06 MB`) latent vs `508.6 s` for the R57 Atlas, and `4/4` edit/withdraw updates were byte-identical to fresh rebuilds.
- **Economics failed the `> 20%` spend and wall gates.** Against blind, lexical cost `+5.1%` cloud spend and `+11.1%` session wall (`360.16` vs `324.22 s`); latent cost `-1.2%` and `+8.1%` (`350.36 s`). Full lifecycle wall, charging common prep (`47.51 s`), cold build, maintenance and every per-arm verification interval, across both collection launches (imported Gate A session admissions counted once), was `372.34 s` blind, `427.19 s` lexical (`+14.7%`) and `437.00 s` latent (`+17.4%`); a further `78.09 s` of shared collector verification (`22.14 s` + `25.01 s` prelaunch, `30.93 s` Gate A import) is reported separately. Modeled cache sensitivity: repricing first-turn cache reads as fresh 1-hour writes flips latent spend from `-1.23%` to `+0.69%` vs blind.
- **Quality is an exploratory signal, not a promotion.** Blinded sole preferences went `8/8` to the two orientation arms combined (`5` lexical, `3` latent, `0` blind), which does not establish either arm individually. Mean score was `0.6250` lexical / `0.5938` latent vs `0.5625`, and pre-frozen subquestions passed were `32/55` / `29/55` vs `25/55` at `$0.0782` / `$0.0811` vs `$0.0952` each. On `4` families with matched open counts, lexical passed `14` vs blind's `10` at lower spend. All three arms had `0/8` useful and `0/8` strict completions, so cost per completion is undefined.
- **Three mechanisms explain the gap.** (a) Agents reinvested freed discovery calls under the equal budget: `74` / `72` vs `69` opens and `+18.6%` / `+7.0%` delivered evidence bytes. (b) At `66` PDFs the ceiling is low: all blind cache writes were `63.2%` of spend, but writes on requests following any document open (mixed turns included) only `39.6%`. (c) Per-session cold orient load totalled `10.5–10.8 s` over `8` runs per arm, yet removing it still leaves lexical `+7.9%` and latent `+4.7%` slower.
- **SVD is unproven here.** `lambda=1` spent `-6.0%` vs `lambda=0` but `+3.7%` more per passed subquestion. Across all `24` traces, agents opened only `7` lexical / `6` latent delivered orient pointers, and in each arm `0/9` arm-unique delivered pointers were opened that blind missed.

**Next decisive test — Round 59, independent scale confirmation on `firm-knowledge/dms`** (`9,288` heterogeneous DOCX/EML/XLSX/PPTX files, `10/43` frozen `dev` families). R58's representation stays frozen (`k=128`, `<= 2,048 B` wire payload, identical instructions, 25-call budget), served persistently with session isolation. If both orientation arms fail economics at `~140x` the file count, retire standalone compact orientation as an economic accelerator and pivot to measured evidence-delivery compression ([LESSONS.md](LESSONS.md), receipts there).

## 6. Parked reader-qualification sequence (R30–R32; superseded as the active priority)

Retained as the record of the R26–R32 decisions. The R26 delayed-checkpoint sweep stays suspended, and new production reader backends stay frozen, until a candidate mechanism clears this five-gate sequence in order:

| Gate | Required evidence | Failure action |
|---|---|---|
| **1. Raw competence** | Qualified frozen reader passes the 20-case 3-stage factorial (`8 -> 4 -> 8`: 16 equal-byte 4-factor ownership worlds `(x1, x2, r, p) in {0,1}^4` including 8 equal-value `FF`/`TT` ownership controls that close complement shortcuts, plus 4 variable-length missing-evidence abstention and revision controls; R26–R29 retired both the forced no-think 8B local reader via `RAW_EXTRACTION_DEFICIT` and the native-thinking 8B local reader via `THINKING_BUDGET_DEFICIT`; parked Gate-1 candidate: a compact local reader under greedy `enable_thinking=False`) | Change reader contract before any memory comparison |
| **2. Evidence acquisition** | Blind `k=8` policies (`BM25`, compact local encoder + `bounded_rrf` with verified-open + exact-content twin suppression, and `follow_id`) recover exact byte-span witnesses without oracle lead selection (twin dedup cut duplicate opens `9/48 -> 0/48` and sped `gate_until_none` completion Turn `4 -> 3`, while monotone rank accumulation stays `2/12` vs `4/12` initial top-4; exploratory R32 signature-to-body matching reached `6/12` and survived fixture relocation but failed a behavior-preserving keyword rewrite, isolating representation-dependent selection fragility) | Improve Tier-0 discovery & representation invariance |
| **3. Compositional reuse & sparse sufficiency** | Conditional on Gate 1: independently acquire 6 observation variants (4 owner-value fixture variants + 2 implementation variants), freeze bytes/hashes, and compose all 16 worlds comparing `Released` vs `Source-local` vs `Compact` (plus `Explicit` sink/position diagnostic, strict `key_logical_pos <= query_logical_pos`, preserved logical RoPE end parity, and zero leakage through the compact reader's per-layer token inputs); beats compact active-only and fails cleanly under negative controls | Localize ownership/information loss or prefer independent `Source-local` acquisition |
| **4. Maintenance** | Advance the simplest representation passing Gate 3's causal controls to maintenance (requiring additional acquisition complexity to earn incremental value before retention); require reconstruction parity, semantic stability under behavior-preserving edits, and causal responsiveness under operand changes (earlier `+2.03 MiB` FP32 Layer-0 sufficient-statistics bound and `5.96e-8` max discrepancy apply strictly to the measured 8B-reader 7-edit fixed-position geometry, not the compact reader without recalculation) | Recompute affected suffix or simplify representation |
| **5. Lifecycle economics** | Beats blind search, iterative hybrid, and exact causal prefix reuse on full lifecycle cost per correct, useful completion (charging build, maintenance, storage, orientation, reasoning/thinking tokens, verification, and fallback) | Retire the mechanism cleanly |

## 7. End-goal acceptance gates (working state & multimodality)

Any candidate architecture promoted toward [GOAL.md](GOAL.md) must independently clear:
1. **Fresh-process persistent working state:** After process restart and a single-source edit or withdrawal, dependent answers change causally to match the revised bytes while unrelated answers remain invariant and zero retired pointers surface.
2. **Matched-budget harness completion:** Beat blind search and iterative hybrid reseeding on grounded completion quality and total lifecycle cost under equal full downstream search budget (plus cost-parity and matched-open-count tables).
3. **Multimodal parity (post-text gate):** Admit non-text modalities only after explicit cross-modal alignment with verified region/time pointers and calibrated scores.
4. **Retirement rule:** Any mechanism that fails its preregistered control or loses end-to-end lifecycle economics is retired cleanly rather than carried forward as parallel production debt.
