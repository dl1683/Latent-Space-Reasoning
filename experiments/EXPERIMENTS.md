# Experiments

Sandbox experiments on the Latent Atlas, newest first. Each entry states the capability tested, the
simplest control it had to beat, the pre-registered gate, the result, and what we learned. Machine-readable
records are in [`ledger.jsonl`](ledger.jsonl). Experiments run outside the core package (`atlas/` is not
modified by them); a result changes the core only through a separate reviewed commit.

Conventions: held-out panels are never used for tuning; statistics are paired, source-family-clustered
bootstrap (B = 2000, 95% CI); "pass" means the CI excludes zero in the pre-registered direction. Private
corpora are reported as anonymized aggregates only.

---

## 2026-12-20 - Guarded expired-generation collection after synthetic churn (storage/custody)

**Question.** After deterministic 30-batch append-only churn, does collection reclaim superseded generation files only after the 120-second reader grace while preserving active byte-span custody?

**Setup.** A synthetic 1,536-source corpus used `HashingEncoder` (256 dimensions), 30 maintained batches, 708 replacements, 30 same-ID edits, and 30 byte-identical renames. One CPU worker and one BLAS thread were used; the runner waited 121.69 real seconds before the grace collection. No private G4 corpus, QA panel, model, or GPU was used. The full harness and receipt are pinned in [the receipt](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/results/heavy_churn_compaction_2026-12-20.json).

**Result.** The immediate collection retained its predecessor and removed no generation. After grace, collection removed all 30 expired generation directories (960 files, 480,853,729 bytes), with zero failed deletes or source-identity mismatches. The active pointer multiset, all raw pointer spans, current generation, source integrity, and manifest bytes remained unchanged; a repeat collection was idempotent. Total index bytes fell from 500,921,894 before collection to 20,068,165 afterward. The current generation still held 2,304 retired rows: its 19,454,032 array bytes were unchanged by collection, versus 13,143,526 array bytes in a fresh rebuild.

The 30 maintain-and-save calls took 14.16 s; grace collection took 0.45 s. A fresh final build plus save took 3.03 s, so the synthetic maintain-plus-collection path was 4.82x slower. This result is not directly comparable to the historical G4 0.57x timing because the encoder, source loading, corpus, and harness differ.

**What we learned.** Post-grace generation collection reclaims superseded disk copies without changing active pointer custody. It does not compact retired rows out of the current generation or reduce work already spent on foreground updates. This is a bounded storage result, not a speedup or retrieval-quality result; the G4 lifecycle-time hurdle remains open.


## 2026-12-16 — Phase 2A.0 15-arm scoring and 1024 B `--fast-cpu` ablation on 12 paired coding tasks

**Question.** Can a scoring change locate edits from behavior alone? Can shorter chunks reduce truncation without losing verified evidence?

**Setup.** Compare 15 scoring arms on the same 12 tasks with identifiers and with all identifiers removed. Freeze 33M `bge-small` and return eight pointers. The coding, vocabulary and ONNX figures below are reported development observations. The implementation commits (`a707b3c3`, `affdd8db`, `1ff6881d`, `cec60550`, `833e6a0b`) do not supply paired task rows or full timing and truncation sample counts.

**Result.**

- **Anchored.** Switching from convex IDF plus coordination to `bounded_rrf` (`c=8, coord=0.0`) raised `H_recall@8` from 0.264 to 0.542 and `H_all@8` from 0/12 to 4/12. `NearHunk_any` reached 12/12. The vocabulary guardrail passed 15/15.
- **Unanchored.** Every arm scored 0/12 on `H_all@8`, with `H_recall@8 ≤ 0.083`. Proximity on anchored tasks does not imply complete localization.
- **Maintenance.** At the 512-token limit, truncation fell from 69.0% at 2048 B to 0.089% at 1024 B. INT8 ONNX drift fell from 0.019–0.027 with larger batches to 0.0 with `singleton_bs1`. One three-file update reused 99.1% in 6.50 s.
- **Independent read control.** On [560 frozen 8B prose plans](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_directory.md) (`f478e105`), serial 2048 B and 1024 B reads both completed 481 sets by eight calls. Total calls rose from 4,098 to 4,232 ([portable_read_boundaries.csv](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_read_boundaries.csv)). This isolates read boundaries with rankings fixed.

**What we learned.** Bounded votes reduced the pull of common prose on anchored tasks. The identifier-free results expose a representation limit for the tested scorer family. Compare stronger encoders on candidate recall before testing local readers on fixed pools.

---

## 2026-12-16 — Portable 8B directory, block4 serving, bounded_rrf replay, stale-link revision, and read-policy selection (`21d24506..0a46900d`)

**Question.** Which misses require new candidates, which require better read order, and what must change after an edit?

**Setup.** Replay cached 8B vectors on 720 previously examined training questions (560 prose, 160 code). Count complete verified evidence sets. Growth and neighbor controls use the prose panel. The edit control uses synthetic assignments. These are separate development comparisons with different budgets.

**Result.**

- [Engine fusion](../atlas/benchmarks/embedding_engine_fusion.md) at `cec60550` reached **359 → 491 → 561/720** for RRF, bounded RRF and bounded plus heading links. Bounded gained 132 but read 157,806 more bytes ([embedding_engine_fusion.csv](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/embedding_engine_fusion.csv)). At per-query RRF caps the sequence was 359 → 467 → 526 ([embedding_engine_matched.csv](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/embedding_engine_matched.csv)).
- Linked bounded and hybrid tied at 526. In 104/106 disagreements the losing pool already held all gold sources. On the same 128 hybrid candidates, `replan` (Strict) reached **551/720**, reducing calls from 4,948 to 4,855 and bytes from 1,571,562 to 1,510,807 ([embedding_engine_costs.csv](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/embedding_engine_costs.csv)). Ranking costs are excluded.
- [Fixed linked directory + `block4`](../atlas/benchmarks/portable_subspace.md) reached **585/720** versus 589/720 FP32 with 15.70 MB of resident payload plus manifest, without a dense serving bank ([portable_residual.csv](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_residual.csv)). In one [directory growth run](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_directory.md), two extensions took 0.038 + 0.051 = **0.089 s** versus 3.668 s for refitting, including serialization but excluding encoding and publication. Extension recovered 434/560 versus 435/560 after refitting ([portable_growth.csv](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_growth.csv)).
- With revised vectors, current links recovered **58/64** changed assignments versus **0/64** with stale links ([portable_revision.csv](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_revision.csv)). Refreshing affected phrase links rescored 913 surviving rows as well as the 64 replacements.
- [Verified lead follow-up](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_search_session.md) improved directory recovery from 373 to 435 and graph recovery from 377 to 440 of 560 ([portable_search_session.csv](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_search_session.csv)). Separately, unconditional corpus-adjusted neighbor promotion fell from **439 to 432/560** ([portable_association.csv](https://github.com/dl1683/Latent-Space-Reasoning/blob/46d8d678/atlas/benchmarks/portable_association.csv)).

**What we learned.** Test read order under both cost caps when the pool is complete. Refresh cross-document links when phrase eligibility changes. Measure live answer quality and total work separately before promoting the portable reader.

---

## 2026-12-14 — Gemma-4 3-unique-global-layer KV cartridge probe: architectural audit verified, underpowered oracle / negative global-only signal

**Question.** On a hybrid sliding/global KV-sharing model (`google/gemma-4-E2B-it`, 35 layers where only 3 unique global KV layers `[4, 9, 14]` feed all 7 global layers `[4, 9, 14, 19, 24, 29, 34]`), does storing only those 3 unique global KV layers (`786,432 B` BF16 / `384 KB` INT8 for 128 tokens, 3.0x smaller than all 15 unique layers) retain counterfactual swap accuracy, and does question-independent incoming-attention top-k pruning beat byte-matched random slots?

**Setup.** Frozen `google/gemma-4-E2B-it` (`4adf1574...`, BF16, eager attention, zero hooks), 12 calibration and 36 held-out counterfactual pairs (18 single-hop + 18 two-hop with symmetric decoy bridges, disjoint entity vocabularies, 128 memory tokens per world). Nine arms: `text_oracle`, `memory_none`, `kv_all_unique` (15 unique layers, `2,359,296 B`), `kv_global_only` (3 unique global layers, `786,432 B`), `kv_global_topk32/16` (`196 KB`/`98 KB`), byte-matched `kv_global_random_k32/16`, and paired wrong-world `kv_global_shuffled`. Parity was gated bit-exact (`0.0`) against HuggingFace's own stock 2-step `DynamicCache` continuation on both splits (`memory_none` and `kv_all_unique_vs_hf_stock_2step` both `0.0`).

**Result (architectural audit verified; underpowered oracle / negative global-only signal).**
- **Exact byte & cache parity verified:** `kv_global_only` stored exactly `786,432 B` (`3.0x` vs `kv_all_unique` `2,359,296 B`, `7.0x` vs logical 35-layer `5,505,024 B`), with bit-exact `0.0` native 2-step cache parity on both splits.
- **Underpowered oracle ceiling:** Feeding raw unformatted text plus ~80 `" note"` filler tokens without the `-it` chat turn template yielded only **13.9%** held-out `text_oracle` counterfactual pair-flip (`0.0%` single-hop, `27.8%` two-hop; `kv_all_unique` `16.7%` overall / `33.3%` two-hop).
- **Global-only lost significant signal within the sliding window:** `kv_global_only` fell to **5.6%** overall (`11.1%` two-hop), trailing `kv_all_unique` by **-11.1 pp** (95% paired bootstrap CI `[-22.2, -2.8]`), because 128-token worlds sit entirely inside Gemma-4's 512-token sliding window where local layers still read the memory directly.
- **Incoming-attention top-k did not beat random slots:** `kv_global_topk16` (`2.8%`) trailed byte-matched `kv_global_random_k16` (`11.1%`, CI `[-19.4, 0.0]`), and `kv_global_topk32` tied `kv_global_random_k32` (`5.6%` vs `5.6%`). Wrong-world `kv_global_shuffled` and `memory_none` both scored `0.0%` pair-flip.

**What we learned.** Native KV sharing on Gemma-4 cuts stored global cartridge bytes 3x-7x cleanly, and incoming-attention salience avoids the constant-norm degeneracy of Gemma-4's unscaled `v_norm` on V. However, this probe does not show global-only sufficiency: any future Gemma-4 cartridge test must first pass an oracle solvability gate (`text_oracle >= 80%`) using proper chat-template framing without filler padding, and test memory placement beyond the 512-token sliding window where global layers are the only native path.

---

## 2026-12-14 — Zero-training attention-refractory latent handoff on frozen Qwen3-1.7B: passes scientific gate

**Question.** During 2-hop soft-latent reasoning over a persistent KV memory, does Hop 2 fail because attention re-locks onto the Hop-1 memory slots (attentional aliasing / echo), and can a zero-training, zero-new-parameter refractory bias (`-gamma * peak_norm(hop1_attn_mass)`) added to Hop-2 memory-slot attention logits fix it without hurting clean pairs?

**Setup.** Frozen `Qwen/Qwen3-1.7B` (`70d244cc...`, BF16, post-`k_norm` pre-RoPE K with negative-offset RoPE, `gamma=0` SDPA parity `max_logit_diff = 0.0`). Disjoint entity vocabularies (`120` calibration vs `360` held-out); calibration (`16` aliasing + `8` clean pairs) selected `gamma* = 2.0` from `{1, 2, 5, 10, 20}` under a pre-registered `<= 5 pp` clean-drop rule; held-out (`48` aliasing + `24` clean counterfactual pairs = `144` versions) was evaluated once. Controls: `memory_none`, `latent_2step_baseline` (`gamma = 0`), `latent_2step_shuffled_bias` (exact L1/L2-norm-matched bias randomly permuted across slots with seeded non-identity `randperm`), and `text_2step_oracle`.

**Result (pass — all pre-registered gates cleared).**
- **Held-out aliasing (`n = 48` pairs / 96 versions):** `latent_2step_refractory` (`gamma* = 2.0`) doubled counterfactual pair-flip from **29.2%** (`latent_2step_baseline`, 56.3% acc) to **60.4%** (78.1% acc): **+31.3 pp** (95% paired bootstrap CI `[+18.8, +43.8]`, 10,000 resamples).
- **Causal specificity vs norm-matched control:** `latent_2step_shuffled_bias` stayed at **31.3%** (56.3% acc), so refractory handoff beat the exact same penalty magnitude on permuted slots by **+29.2 pp** (95% CI `[+16.7, +41.7]`). `text_2step_oracle` scored **79.2%** (89.6% acc); `memory_none` scored **0.0%**.
- **Held-out clean (`n = 24` pairs / 48 versions):** improved from **66.7%** (`baseline`) and **70.8%** (`shuffled_bias`) to **83.3%** (`refractory`, 91.7% acc), exceeding `text_2step_oracle` (**79.2%**, 89.6% acc) with zero clean degradation (`-16.7 pp` drop = `+16.7 pp` gain).
- **Mechanistic check:** mean Hop-2 peak-slot attention mass on Hop-1's top-4 slots dropped from `0.437 -> 0.297` (aliasing) and `0.456 -> 0.306` (clean) under refractory bias while remaining flat under shuffled bias (`0.437` / `0.455`).

**What we learned.** Multi-hop latent handoff over frozen KV memory suffers strongly from Hop-1 attention echo on both aliasing and clean 2-hop chains. Suppressing the exact memory slots consumed in Hop 1 via a zero-training refractory bias closes over 60% of the aliasing gap to full-text oracle and surpasses full-text 2-step oracle on clean pairs with zero trained weights. Scope: synthetic 2-hop closed-set counterfactual worlds on one frozen donor; real-corpus multi-hop generation and interaction with trained writable-reader gates remain to be tested.

---

## 2026-12-14 — Contextual descriptions for choosing among reached files: no-go

**Question.** Can short descriptions of each reached file's top candidate passage, written once from the passage and a sample of
its file and embedded in place of that passage's vector, fix choosing the right reached file?

**Setup.** A small local model wrote the descriptions, never seeing the questions or labels. Only the top candidate per file
was replaced; everything else in the replay was unchanged. Controls: a paraphrase without file context, descriptions shuffled across
files, neighbouring-passage descriptions, lexical search over the descriptions, and directly embedded excerpts. The design,
checks and decision tree were frozen before generation, and outputs were frozen before scoring. The same 17 spent development cases:
mechanism diagnosis only.

**Result (valid with caveats).** No-go. On one panel the descriptions met the thresholds: the right file in 5 of 10 cases, against
2 for the original and 4 for the paraphrase control. On the other they missed both: 1 of 7, against 2 for the original, and directly
embedded excerpts picked 3 of 7. The build took about 8 CPU-hours for 196 passages, and any edit to a file invalidates its
descriptions. The context was shorter than planned, the shuffle control kept file paths, and two descriptions reproduced text the
snapshot masks.

**What we learned.** The gain did not replicate across panels, so generated descriptions are not yet a reliable fix for choosing
among reached files. As registered, the fresh panel stays unspent.

---

## 2026-12-13 — Picking the right reached file from what the harness opened: dev gate fails

**Question.** Given the pointers a harness has already opened and verified, can the map pick which reached file matters and
return the missed evidence inside it?

**Setup.** An orient extension in an isolated copy that ranks the reached files using the snapshot's existing scores for the
question and the opened spans, then returns up to four new spans from the winning file. Its engineering checks were frozen before
coding and all pass. A go/no-go line and a decision tree were registered before any output. It ran on 17 previously used cases
where the default reached a relevant file but missed the evidence: mechanism diagnosis only.

**Result (valid with caveats).** No-go. The extension picked the right file in 2 of 10 and 2 of 7 cases (needed 5 and 4), and
recovered the evidence in 2 of 10 and 1 of 7 (needed 4 and 3). A plain lexical search over the same reached files, using the
question and the opened text, picked 1 of 10 and 0 of 7 and recovered none. Knowing the right file in hindsight recovers 7 of 10
and 5 of 7.

**What we learned.** Choosing among reached files is the binding failure: neither the current representation nor lexical
search on the opened text identifies the right one. This diagnostic does not establish a general retrieval advantage or measure
whole-corpus discovery. As registered, the fresh panel stays unspent and the next step is a saved-data ceiling for reusing
verified evidence across revisions.

---

## 2026-12-13 — Reading the opened text to decide when to stop: repaired run fails

**Question.** With the answer interface repaired, can a small local reader of the opened code spans recognise when the default's
first pointers already contain the target?

**Setup.** A fresh frozen protocol that changed only the answer format and added a blocking instrument-validity gate in the trial
run. The menus, swapped-content control, panels, accounting and pass rule were unchanged, as was the decision tree registered before any
result. Outputs were frozen before truth was read. Two reused development panels: diagnosis and replication only.

**Result (valid with caveats).** The instrument gate passed: the two answers carried at least 86% of the reader's next-token
probability on every prompt. The reader still answered yes on 323 of 328 real-evidence prompts. It stopped before reaching 27 of 35
available target hits on one panel and 17 of 21 on the other, and accepted every menu that lacked a target. Balanced accuracy
at twelve pointers showed no clear advantage over swapped content (0.529 vs 0.471 and 0.500 vs 0.476; neither cleared the registered
test). A threshold fitted on one panel did worse with real than with swapped content on the other (0.389 vs 0.492).

**What we learned.** This bounds this reader and stopping rule on these panels only. The planned stronger-reader follow-up is
deferred, recorded as a deviation after the result: the map-side ceilings showed practical stopping upside is small when the harness
chooses its own order. Stronger readers and latent-reader feasibility remain open.

---

## 2026-12-13 — Bounding map-side changes from saved runs

**Question.** Before building anything new, how much could three changes help, judged only from saved runs? (1) A stopping signal
when the harness chooses its own open order. (2) Extra spans from files the default already reached. (3) A relation layer built
from earlier version history (files that change together, shared names).

**Setup.** No model inference. The definitions were frozen and hashed before computing, and inherited labels were spot-checked
against their sources. Spent code development tasks and a scripted 248-task replay; diagnosis only, hindsight upper bounds.

**Result (valid with caveats).**
- **Stopping:** when the harness picked the order it usually hit on its first open, so a perfect stopper would save 26 opens:
  11% of the saving available under strict rank order, below the 25% bar set in advance.
- **Truthless menus:** these cost 40% of fixed-12 opens. The harness abstained on 5 of 21 of them and never on a menu that
  contained the target.
- **Within reached files:** a plain lexical search inside the right file recovered 7 of 10 and 5 of 7 right-file misses at four
  spans. Without knowing which reached file was right, this fell to 1 of 10 and 1 of 7.
- **Relation layer:** the best of 22 variants reached 3 to 5 of 10 wrong-file misses at 1.5 to 4.5 extra files per task, and none
  on the second corpus.

**What we learned.** The open-count stopping ceiling was mostly an artifact of scanning in rank order. The stronger map-side
opportunity is identifying which already-reached file matters; recognising menus that lack the target comes second. Unmasked
release text may inflate within-file recovery. The relation layer is parked until fresh cross-corpus evidence beats matched
popularity controls.

---

## 2026-12-13 — Reading the opened text to decide when to stop: invalid measurement

**Question.** Can a small local reader of the opened span text recognise when the default's first pointers already contain the code
target, so a harness could stop early without losing hits?

**Setup.** A frozen design and a decision tree registered before any result, in which an engineering failure overrides every outcome.
The reader judged the default's first 1, 2, 6 and 12 spans on 52 spent and 30 second-domain code development tasks, against a
swapped-content control. Outputs were frozen and hashed before truth was read.

**Result.** Invalid, because of an answer-token mismatch. The reader answered yes on every prompt: the two scored answers were tokens it
did not expect at that position (together at most 0.044% of its next-token probability), so the rule compared two near-zero
probabilities. The trial run had already shown constant outputs. The frozen scores are preserved for audit but say nothing about
content-based stopping.

**What we learned.** Trial runs must check that the instrument works, not just that the code runs, and block the full run when it does
not. A fresh protocol changes only the answer format and adds that gate.

---

## 2026-12-13 — The plain dense tail does not transfer to fresh code tasks

**Question.** Does the exploratory lead (a tail of four plain dense pointers adds code recall) hold on fresh tasks from another public
repository, and is it explained by extra addresses inside files the default already reached?

**Setup.** A frozen screen with a predeclared second stage under the same rules: 36 fresh code development tasks across two release
windows, one per independent target-file cluster, each qualified by a test that passes with the fix and fails without it. Four
sixteen-pointer arms were frozen before scoring: the native default at sixteen, and the default twelve plus four flat, four fusion or four
within-file flat picks.

**Result.** The lead did not reproduce. The default twelve and the native default sixteen each hit 26 targets, the flat and within-file
tails 27, and the fusion tail 28. The flat tail went 1-0 against the native default and 1-2 against the fusion tail, and the within-file
tail recovered the flat tail's only same-source rescue. The frozen planning criterion was unmet, and the effect size remains uncertain. One
candidate was deferred and excluded when a missing optional dependency blocked collection. A leakage assertion was narrowed after scoring
to resolve substring false positives; independent inspection found no truth identifiers in the unchanged frozen menus. The second stage
used a newer core build with matching map settings.

**What we learned.** The default already reached the target file on 33 of 36 tasks. Once the file is reached, more pointers inside it are
likely a weak proxy for completion cost, since an agent that opens the file can see its neighbours; this is untested. The measurement that
matters is what the agent reads and how quickly it recognises sufficient evidence.

---

## 2026-12-13 — A plain dense tail adds code recall to default routing (exploratory)

**Question.** After three offline negatives, a scan of simple sixteen-pointer menus suggested that plain flat dense retrieval finds
targets the default route misses. Does that lead survive the default's own sixteen-pointer menu as a control?

**Setup.** Same queries and pinned snapshots as the routing preflight, 52 code development tasks. Three sixteen-pointer arms: the native
default at sixteen, the default twelve plus four fusion picks, and the default twelve plus the first four new pointers from flat dense
retrieval. Menus were frozen and hashed before scoring with the preflight's own scorer.

**Result.** The twelve-pointer default hit 35 targets. At sixteen pointers, the native default and the fusion append each hit 36, and the
flat append hit 40 (20 of 24 and 20 of 28 across the two windows). Against each sixteen-pointer control the flat append had five wins, one
loss and 46 ties (one-sided exact sign test p = 0.109; target-file cluster sign test p = 0.188). Requesting sixteen pointers widens the
default's candidate generation, and its top twelve matched the twelve-pointer menu exactly on 26 tasks.

**What we learned.** Flat dense retrieval is weaker alone but complementary to default routing, and a small tail from it may add recall at
equal budget. The selector was chosen after comparing alternatives on these same tasks, so the lead is exploratory. A confirmation needs
fresh tasks, sized from a fixed transfer screen first.

---

## 2026-12-13 — Route agreement does not tell a harness when to stop

**Question.** With hindsight, stopping at the first default checkpoint (1, 2, 6 or 12 pointers) that contains the evidence would keep all
35 successful code development tasks at 396 opens instead of 624. Can a signal the map already has, computed before any content is
opened, capture part of that saving without losing a success?

**Setup.** Design and seven engineering acceptance tests were frozen before coding. Five deduplicated route rankings per task; the
signal was the largest number of routes whose top-k contains the same default pointer. A label-free rule stopped early only at
checkpoints where maximal agreement occurred on at most 10% of tasks; otherwise all twelve pointers were opened. Thresholds and decisions
were frozen and hashed before scoring, and changing or removing the labels left them identical. Misses were charged all twelve opens.

**Result.** Failed. Maximal five-route agreement was common (7, 19 and 34 of 52 tasks at checkpoints 1, 2 and 6), so no early stop was
enabled and the rule tied always-twelve at 624 opens with no hits lost. The design's estimated ceilings were wrong: the implementer could
not reproduce them, and an independent reconciliation found that the estimate had used a minimum where a maximum was needed and had not
enforced zero lost hits. Corrected lossless hindsight ceilings are 624 opens for exact and source agreement, source concentration and rank
stability, and 604 for the fusion-score margin.

**What we learned.** On this panel, route agreement offers no lossless stopping signal: every agreement level that contains an early hit
also contains a success that stopping would lose. The 36.5% hindsight opportunity is real, but recognising sufficient evidence appears
to need the content itself. Opportunity ceilings must be reproduced independently before they fund a build.

---

## 2026-12-13 — Expanding from the first pointer does not improve code candidate recall

**Question.** An audit of saved trajectories ranked candidate recall as the largest opportunity: on many failed tasks no tested route
ever surfaced the required evidence. Can language-agnostic expansion from the first default pointer recover it at the same budget?

**Setup.** Design and eight engineering acceptance tests were frozen before coding, separately from the scientific gate. Offline replay
of the saved route menus on the 52 code development tasks, scored only from saved prefix labels, with unlabelled pointers given no
credit. Expansion promoted up to four pointers (same-source byte proximity, then cross-source rank proximity, each admitted only if its
fused score beat the default pointer it displaced), keeping the default's first two. A matched pooled-fusion control promoted the same
number.

**Result.** Stopped at the gate. Default certified 35 hits, anchor expansion 29 and matched fusion 28, for conservative paired
differences of -6 against default and +1 against matched fusion. Expansion caused two certified losses through tail displacement and one
certified recovery; seven of its menus remained unresolved. Even if all seven were hits, it would beat default by one task, below the
required three. A first run was invalid because an engineering check was stricter than the design; the fix came after scores were
visible and left ranking and scoring unchanged.

**What we learned.** At a fixed twelve-pointer budget, replacing the default tail costs certified evidence about as often as nearby
expansion finds new evidence. Recall headroom remains: the union of saved routes reaches 43 tasks against default's 35. An additive
variant that keeps the default tail needs an equal-budget comparator.

---

## 2026-12-13 — Coverage envelopes do not help a scripted search stop sooner

**Question.** If orientation also reports how much of the corpus carries each query term (spans, distinct contents, sources, revisions,
and how many lie outside the menu), can a search stop earlier without losing evidence?

**Setup.** The design and its 12 acceptance cases were frozen before coding. A new panel of 29 two-heading queries was built from 59
sections of the project's public design documents, with headings removed from the indexed text. One fixed scripted trajectory used a
top-eight menu and a 16-open budget, comparing the existing diagnostics with envelope policies. The menu came from a hashing encoder and
held 20 of the 58 gold sources.

**Result.** Failed the frozen gate. The existing diagnostics used 331 opens, missed 31 of 58 gold sources and made 221 opens after the last
newly found gold source. Both envelope policies used at least 417 opens (13 runs hit the cap), missed 26 and made 263 such opens, and each
lost a gold hit the baseline found on two queries. The strict exhaustion rule never stopped the script within the initial menu, and adding
the envelope increased the diagnostic payload by 47%.

**What we learned.** In this setup envelopes acted as a recall signal, not a stopping signal: continued opening recovered more gold at a
higher cost. The scripted policy also used internal posting membership beyond the counts in the payload. This measures scripted
opportunity on a weak menu; live-agent savings, semantic completeness and transfer to a stronger menu are untested.

---

## 2026-12-13 — Cheaper upkeep: reuse unchanged vectors in maintain

**Question.** Most of a new release is unchanged. Can maintain() skip re-encoding those units without changing what the map returns?

**Setup.** Each unit's vector is keyed by a hash of its exact encoder input and a fingerprint of the encoder (checkpoint file digests,
recipe, padding side). On a release transition, units whose key is already stored reuse their vector; only new or changed units are
encoded. Reuse is limited to one fixed CPU encoder recipe, and older snapshots without a key table fall back to full encoding. We measured
reuse off versus on, on one pytest release transition (8.2.2 to 8.3.3), in an isolated copy of the core on the same machine.

**Result.** Maintain wall time fell from 1,846 s to 726 s (-61%), and CPU time by 63%. 2,316 units were encoded instead of 5,892 (3,576
reused). Outputs matched: routing vectors agreed to an L2 distance of 6e-7, all six pointer lists were identical, and one int8 rounding
flip explained a 0.003 sub-span score difference. After the reviewed patch was applied, the core suite gave 1,147 passed and 1 failure,
a threading test that fails the same way on the code before the change.

**What we learned.** On this release transition, reusing unchanged vectors cut maintenance wall time by 61%. Encoder work now depends
on reuse misses among edited sources, while other maintenance steps still depend on snapshot size. The saving across corpus sizes and
churn rates is unmeasured; this is one transition timed once. A review after merge found that the reuse key did not capture ambient
reduced-precision settings in a caller's process; a fail-closed fix remains unmerged while work is paused.

---

## 2026-12-13 — Routing configuration preflight on code

**Question.** Earlier code probes ran the map with its default routing, not the configuration its documentation recommends. Does the
recommended configuration change the picture, and how do both compare with commodity flat dense and keyword search?

**Setup.** The 52 pytest development tasks and existing snapshots. Five routes produced twelve-pointer menus with a common source cap:
the recommended configuration, the default, flat cosine over the same stored vectors and queries, keyword search over the same
sanitized units, and a dense-plus-keyword fusion. Rankings were frozen before scoring, and the default reproduced the earlier ranking
exactly.

**Result.** All routes placed the changed function in the top two on 14 to 16 tasks. In the top twelve, the default reached it on 35
tasks, flat dense on 30, the recommended configuration on 23 and keyword search on 21. Against the default, the recommended
configuration lost 9 to 1 on unanchored tasks and 4 to 0 on anchored ones (-23 points, clustered 95% CI -36 to -13), and ran about 3.5
times slower.

**What we learned.** On code, the default route is the map's best configuration, and a configuration tuned for documents hurt. Earlier
code results therefore stand. The default already reaches a correct file on 45 of 52 tasks, and most of its misses are within that file,
so code structure is the next lever, not fusion tuning. Which recommended component hurts is untested.

---

## 2026-12-13 — Orientation payload formats on a fixed menu (exploratory)

**Question.** With the candidate menu held fixed, does the way orientation is presented change an agent's choice of what to open
next? Does a compact account of what is represented and what remains unresolved help, and does misleading guidance get over-trusted?

**Setup.** The 52 pytest development tasks. One orientation reply per task from the default routing configuration, frozen, giving the
same ordered menu of twelve candidates to four payloads: the ordinary reply; a structured account of represented regions, unresolved
items with observable reasons, and steer suggestions; the same with one deliberately false steer; and compact release-diff flags only.
A tool-free consumer chose a candidate, saw it, then chose a second. 404 decisions, balanced randomized order.

**Result.** Within two opens, the ordinary reply and the release-diff flags each localized the changed function on 30 tasks, the
structured account on 28, and the misleading variant on 26 of 46. The flags used 36% as many input tokens as the ordinary reply. The
false steer was followed on the same three tasks as the honest one, changing no outcome. Only 31 menus contained a correct function.

**What we learned.** On a fixed menu, presentation barely moved decisions; what the menu contains bounds success. The structured
account did not earn its place, so it was not advanced. Compact numbered pointers lose nothing here and cut input tokens by about
two thirds, so later agent runs use them. Robustness to over-trust and the value of guidance during free search remain open.

---

## 2026-12-12 — From entry point to verifying test (exploratory)

**Question.** After the map finds a likely entry point, which policy best reaches a test that verifies it, and how does that compare
with searching the tests directly from the task text?

**Setup.** The 52 development tasks and snapshots from the replication probe (pytest, two release windows), clean and with added
comments masked. Each run opens two entries, then up to four tests from one of four policies: a stale coverage table, current-test
search, their union, or the union plus static references. An entry-free arm searches the tests from the task text alone, with up to
six opens. Entry histories and open sequences were hashed before scoring. The map arm used the default routing configuration, not the
recommended one.

**Result.** Current-test search was the best follow-up. Over 24 unanchored tasks, needing both the correct entry and a reached test, the
map route succeeded 7 times against 4 for hybrid search (discordant 4-1, p = 0.375, clustered 95% CI -4.5 to +33.3 points); masked, 4
against 1. Perfect entry selection would reach 14. Searching tests directly located a target test on 19 of 24 tasks, but it needs no
correct implementation; with matched budgets and joint grading, its advantage largely disappears (7 for the map route against 5).

**What we learned.** The step from entry to test is repaired well enough to keep, but the map's edge remains thin and was measured
with a non-recommended configuration. Test-first navigation is a strong locator, so agents should be free to choose either
direction. The next opportunity is routing from tests to implementation through reusable structural links.

---

## 2026-12-12 — Entry-point replication with a comment-mask control (exploratory)

**Question.** Does the map's advantage at finding changed code from a behaviour description hold on a second release window, and
does it survive removing the code comments that each change added?

**Setup.** Public pytest repository, windows 8.0.2 to 8.2.2 (fresh) and 8.2.2 to 8.3.3. Tasks were frozen before any map was built
or masked, and rankings were hashed before truth was read. A broader identifier rule defined unanchored tasks. Masked copies of the
snapshots and source removed comments and docstrings introduced by each task's commit, for both search and the map. Candidate pools
were equal. Statistics are file-clustered and paired.

**Result.** Over 24 unanchored tasks, the map's first pointer was the changed function 7 times against 3 for hybrid search
(discordant 4-0; +16.7 points, clustered 95% CI +3.7 to +36.8; exact McNemar p = 0.125). With added comments masked it was 3 against
0 (+12.5 points, CI 0 to +29.4). The advantage was largest where the description shared no identifier with the code. Counting only
tasks with both the correct entry and a reached test, the map led 5 to 2 clean and 1 to 0 masked.

**What we learned.** The entry-point advantage passed its preregistered exploratory threshold, but it is thin: four discordant
pairs, mostly from the window already examined. It does not yet lower the cost of finishing a task, because a stale coverage table
rarely leads from the right function to a test that verifies the behaviour. The next step repairs that hop before any wider
replication or live-agent run.

---

## 2026-12-12 — Finding the entry point from a behaviour description (exploratory)

**Question.** When a task describes a behaviour change in plain language rather than naming code, which method finds the function
that changed?

**Setup.** Public pytest repository. Tasks are the 24 changelog fragments added between releases 8.2.2 and 8.3.3 whose commits change
one to six functions; truth is the functions those commits changed. Release notes, announcements and changelog files were withdrawn
from every arm's corpus. All arms rank the same 1,712 source functions and each open reveals one function. Tasks were frozen before
any arm ran.

**Result.** On the 17 fragments that share no identifier with their target, the map's first pointer was the changed function 6
times, against once for hybrid search and twice for symbol search (paired discordance 5-0 at the first open, exact p = 0.06). Within
two opens the map solved 7 and hybrid 5, but the map missed one task hybrid solved, so the frozen gate failed. On the 7 anchored
fragments hybrid and the map were level.

**What we learned.** This is the first result today in which the map itself did better than search, and it is on the case the
program predicts: finding where to start from a behaviour description. Two caveats limit it. The map-only wins coincide with code
comments added by the same commit, so this is navigation after a change rather than discovery without textual clues; and the
sample is one window. Replication on further windows, with a comment-masked control, is the next step.

---

## 2026-12-12 — A structural table across a release change (exploratory)

**Question.** Does a statement-level coverage table recorded on one release still point a harness to the right evidence after the
next release, what does keeping it current cost, and does it lower the cost of reaching that evidence over repeated tasks?

**Setup.** Public pytest repository, releases 8.0.2 and 8.2.2. Twenty-one tasks (sixteen changed and five new functions) were frozen
from 8.0.2 data only, and every ranking was logged before truth from 8.2.2 execution was read. Arms: hybrid search with the diff,
symbol search, their interleaved union, the table maintained to 8.2.2, the stale 8.0.2 table, and the table re-ranked by the map.
Each open reveals one test.

**Result.** The stale table, never refreshed, solved 19 of 21 tasks at the first open, including all sixteen changed functions,
against 10 for hybrid search and 7 for symbol search. Against a freshly recorded table it kept precision 0.996 and recall 0.904.
Refreshing it cost 77% of a full re-recording, because most tests had to run again. Re-ranking by the map demoted correct table
candidates. The frozen gate failed on refresh cost and break-even.

**What we learned.** Recorded execution structure survives a release almost intact and saves most of the opens that search needs
(modelled totals: 29 opens for the stale table versus 47 to 62 for the search arms). The frozen break-even rule compared machine
seconds of upkeep with machine seconds of search and left out reading and agent turns, which is what cost to completion is about,
so the economics stay open: at plausible prices per saved open the one-off recording pays back after tens of tasks on a stable
workload. On tasks that name the changed function, a simple combination of the stale table and search leaves little headroom; the
open question is finding the right entry point when the task does not name it.

---

## 2026-12-12 — Offline test coverage as a shortcut after a release change (exploratory)

**Question.** Does structure compiled offline from execution (which tests run which code, recorded on an earlier release) let a
harness reach the right evidence after a release change more cheaply than hybrid search, symbol search or the map?

**Setup.** Public pytest repository, releases 8.2.2 and 8.3.3. Per-test coverage was recorded on 8.2.2 over a bounded test subset.
Changed functions were frozen from the source diff before any coverage was read, and truth came from running the same tests on
8.3.3. The task: name the tests that exercise a changed function. A first run on six targets was underpowered (three targets are
executed by roughly half of all tests). One bounded replay used ten historically rare targets, counted only tests that execute the
changed statements, and gave every arm one test per open.

**Result.** In the replay the coverage table recorded on the earlier release solved all ten targets at its first open; hybrid search
with the diff solved seven within two opens, symbol search five, the map three, and the map re-ranked by coverage four. Every
historical target-test pair at the changed statements survived into the new release (62 of 62). The frozen rule still said no
expansion, because hybrid and symbol search together solved nine, so the table was never uniquely necessary.

**What we learned.** On this question type a cheap explicit table, refreshed in about eight minutes per release, is the strongest
single tool, and its statement-level edges transferred across the release almost intact; function-level coverage alone did much
worse. The embedding snapshot was the weakest arm. If persistent offline work is to lower the cost of finishing tasks here, explicit
structure maintained over releases is the more promising form; whether it survives more churn and repays its upkeep over repeated
use is the next question.

---

## 2026-12-12 — Map lifecycle on a real code repository (feasibility)

**Question.** Can the map build and incrementally maintain a snapshot over a changing public code repository, and what does each
step cost? Repeated-use cost tests have to charge these steps.

**Setup.** The public pytest repository at release tags 8.2.2 and 8.3.3 (source, tests, docs, changelog, config). Canonical map CLI,
small encoder on CPU, core unchanged. Build at 8.2.2, maintain to 8.3.3, then one orientation call.

**Result.** The build took 1,960 s for 6,493 units (1.7 GiB peak). Maintenance took 1,646 s and its unit changes reconciled exactly
with the diff between the tags. The orientation call returned ten pointers, all verified by hash and span against 8.3.3, in the
relevant code, tests and docs; of its 94.5 s, routing took 260 ms and the rest was loading.

**What we learned.** The map works on code and stays consistent across a release, but its upkeep is coarse: edited files are
re-encoded whole, so updates cost in proportion to changed bytes (86% of bytes changed, 84% of a build), and the snapshot keeps the
previous generation (41 MB to 114 MB). Encoding dominates lifecycle cost, and a resident process would remove most of the
orientation latency. These are the amortization costs a map has to recover over repeated sessions.

---

## 2026-12-12 — Cost to completion against a stronger harness (exploratory)

**Question.** Once the no-map harness forms each follow-up lookup from the first opened document, and the map's pointers are used
in the map's own order, does adding the map as a second route lower the cost of completing tasks?

**Setup.** G4 Corpus P dev slice, 248 two-hop tasks, the same scripted cost harness and decision rule as the first cost test. Arms:
the earlier pooled-reseed harness; the stronger harness; the stronger harness plus a second hybrid route; and the stronger harness
plus the map in raw order with selective admission (at most one map pointer per round, only if new and within the map's top two).
Caps of two, four and six rounds, both task orders; timing was valid in this run.

**Result.** The stronger harness alone completed 106 of 248 strict evidence sets at four rounds versus 82 for the pooled harness
(−9.7 points for the pooled harness, 95% CI −15.1 to −4.2; −15.4 on zero-overlap tasks), while reading about a third fewer tokens.
Neither second route added anything on top of it: the map route rescued no task and lost one, and the second hybrid route rescued
one and lost one. Every decision rule failed for both. Even granting the map's top two pointers as free extra reads would rescue
only one of the stronger harness's misses.

**What we learned.** On this anchored dev panel, the largest cost reduction today came from how the harness forms follow-up
lookups, not from the map; against that competent harness the map has almost no incremental evidence to contribute, consistent
with the map and hybrid search drawing on the same statistics for questions that name their anchors. Where persistent corpus
knowledge could change that (unanchored discovery questions, repeated sessions, learned edits) is the next test.

---

## 2026-12-12 — How the next lookup is formed: post-read routing (exploratory)

**Question.** After the first round of a multi-hop search, does the second witness depend on what was already read, or on how the
next lookup is formed? And why did the map-guided arm lose on tasks whose questions share no terms with their evidence?

**Setup.** G4 Corpus P dev slice, 200 two-witness tasks (56 zero-overlap). The first-round reads of the hybrid and map-guided arms
from the cost test were frozen (replay parity 100%). Each was crossed with seven ways of forming the next lookup, for one more
result page and two more opens: the pooled reseed from all opened text (control), hybrid with the opened text, the map with reseed
terms, the map with the opened text, stored nearest neighbours of the first opened unit, a reseed from the first opened document
only, and a separate reseed per opened document. Statistics are family-clustered paired bootstrap.

**Result.** Forming the next lookup from the first opened document only completed 60 of 183 incomplete tasks versus 37 for the pooled
reseed (+12.6 points, 95% CI +6.0 to +19.3; +14.3 on zero-overlap tasks) at about equal reading. A separate reseed per document gave
+11.5 points (CI +5.9 to +17.3). Starting from the map-guided arm's reads, the gains were about half as large. On zero-overlap tasks
the map routes surfaced the missing witness as often as hybrid did, but the scripted pointer selector almost never opened it. A
replay from the saved pages, opening the map's pointers in the map's own order, raised map-route completions on those 56 tasks from
1 to 11–12, against 9 for the pooled hybrid reseed.

**What we learned.** Pooling everything already read into the next query hurts; keeping documents separate helps. The map's
zero-overlap loss in the cost test came largely from the harness's own pointer-selection heuristic rather than from the map's
ordering. Caveats: dev panel; scripted harness; the raw-order figure is a replay, not a fresh run; per-document reseeding makes
twice the retrieval calls; and a real agent may already keep documents separate, so the pooled reseed may be a weak baseline. The
next cost test uses the stronger reseed as its baseline and tests the map in its own order with selective admission.

---

## 2026-12-12 — Cost to completion with and without the map: first scripted test (exploratory)

**Question.** Over repeated rounds, does a search harness finish multi-hop evidence tasks at lower total cost with the map than
without it, counting map setup and the cost of the harness writing back what it learns?

**Setup.** G4 Corpus P dev slice, 248 two-hop tasks (159 families), frozen hybrid recipe and frozen map snapshot, CPU only. Five
scripted arms with equal search-call, open and byte ceilings: hybrid search alone; the map consulted every round; the map consulted
only when search stalls; the map plus a source-grounded write-back notebook of co-occurring terms; and hybrid plus the same notebook.
Caps of two, four and six rounds; tasks ordered one per family first, and repeated in reverse order with fresh state. Gold labels
were used only for offline scoring. Pre-registered rule: at least 10% lower time or reading at matched completion, without the
other getting worse, in both orders.

**Result.** Fail. No map arm reached the hybrid's strict completion (82/248) at lower reading cost. At four rounds, consulting the
map every round completed 75 sets (−2.8 points, 95% CI −9.3 to +3.3) while reading about 2.75× the tokens: each consultation
returned about 1,970 tokens and replaced search pages costing far less. Consulting only on stalls completed 71 (−4.4 points, CI
−8.2 to −0.8). The notebook showed no net benefit with or without the map; the map-plus-notebook result reversed with task order.
Timing is unverified, so no wall-time claim is made.

**What we learned.** In a scripted loop, the map must cost under about 550 tokens per consultation just to break even on reading,
and even then it did not complete more sets. The map arm does take different routes: it completed 25 sets that hybrid missed and
missed 32 that hybrid completed, so the two are complementary rather than redundant. The main caveat is that the scripted
controller uses only pointers and terms from each response while paying for all of it. Whether an agent reading the free-form
orientation finishes faster is untested; the next step is a natural discovery workload where search cannot stand in for the map.

**Addendum (reviewed): where the map arm loses.** Split by whether the question shares any normalized terms with its evidence, the
map arm tied hybrid on ordinary tasks (70 vs 70 at four rounds) but lost on the 65 zero-overlap tasks (5 vs 12; −10.8 points,
95% CI −22.2 to 0; at six rounds −13.8, CI −26.1 to −2.9). In every zero-overlap task that hybrid completed and the map arm did
not, both arms had opened the same first witness; hybrid's follow-up search, seeded from that witness's text, then reached the
second witness, and the map arm did not. The current map is a weaker route for the post-read hop on this panel; carrying what was
just read into the next lookup is the specific capability to build.

---

## 2026-12-12 — Where multi-hop evidence is lost: one-witness intervention (exploratory)

**Question.** When the frozen eight-open hybrid search fails to find a complete evidence set, is the missing witness never
retrieved, or retrieved but not opened? And does finding one witness early unlock the rest of the set downstream?

**Setup.** G4 Corpus P dev slice, 248 two-hop tasks (159 families), frozen G4 hybrid recipe, CPU only. The baseline reproduced
the frozen dev receipt (93/248 complete sets; aggregate parity on all fields). On the 155 incomplete tasks, one non-support open
was replaced by one verified missing witness, early or late. The decisive control used the same witness in the same slot, but its
text was excluded from later reseeding. A trace mode recorded every candidate page the policy saw. Gold labels were used only to
choose the injected witness and to score. Statistics are family-clustered paired bootstrap.

**Result.** 116 of the 155 incomplete tasks were exactly one witness short. For those 116 missing witnesses, 79 (68%) never
appeared in any candidate page the search saw; 37 (32%) appeared at ranks 3–12 but were not opened (the policy opens the top two
per page). Across all incomplete tasks, 72% of missing witnesses never surfaced. An early witness that fed reseeding unlocked
further evidence only on tasks missing two or more witnesses: complete sets +15.4 points (95% CI +4.3 to +29.7; 39 tasks,
28 families). On one-short tasks the gain was direct credit only (0.0, CI −2.6 to +2.5).

**What we learned.** Most of the remaining headroom on this panel is getting the second witness into any result page at all, a
retrieval or follow-up-query gap. Choosing better among results already shown can address about a third of it. Caveats: dev panel
only; the injected witness was chosen by unit id, so its role as a bridge is unverified; and "never surfaced" does not say whether a
stronger encoder or better follow-up queries would recover more. Those are separate tests.

---

## 2026-12-12 — maintain() under heavy churn: 30 batches, topic shift, epoch rotation

**Question.** Does `maintain()` stay at rebuild parity over many batches with heavy churn and a topic shift, and does an
epoch rotation restore parity if it drifts?

**Setup.** G4 Corpus P dev slice (1,536 files), frozen G4 recipe, CPU only. Thirty persisted fixed-epoch `maintain()` batches
changed 768 source identities (708 replacements from a frozen topic-shift pool, raising one topic's share from 8% to 54%,
plus 30 edits and 30 renames), never touching gold files, so all 248 tasks (159 families) were kept. At the end, a rotation
branch and an independent fresh rebuild were compared with the maintained snapshot using real `orient()` calls under the
frozen G4 eight-open policy. Pre-registered rule: degradation only if the upper 95% bound of maintained minus rebuilt is below
−2 points; restoration tested only after degradation. Core code was not modified.

**Result.** Non-inferior. Maintained 171/248 complete evidence sets versus 170/248 rebuilt (+0.4 points, 95% CI 0 to +1.2;
one discordant task); zero-overlap recall tied at 40.8%. The rotation ran correctly but restoration did not apply, since no
degradation occurred; at the end the snapshot itself recommended rotation (mean drift 0.119). All 30 deletion and 30 rename
probes passed with no stale pointers. Warm `orient()` p95 and resident memory matched the rebuild (1.01× and 1.00×).
Operationally, the 30 maintenance calls took 101 s versus 176 s for one rebuild (0.57×, missing the 0.25× hurdle), and the
maintained index retained 138 MB on disk versus 11 MB for a rebuild, because superseded arrays are only pruned on later saves
and retired rows are not compacted.

**What we learned.** Retrieval quality from `maintain()` holds even after half the corpus changes. The costs that grow are
disk retention and cumulative update time, so periodic compaction or rebuilds remain an operational need. Not shown:
recall at intermediate checkpoints, recovery from real degradation, physical erasure, long-run disk bounds, or behaviour on
the full corpus.

---

## 2026-12-11 — Change-aware orient adapter (before/after change features)

**Question.** After files change, does a change-aware orient adapter, a small ridge head fitted on before/after embedding-change
features, find the decisive post-edit evidence better than change-aware hybrid search?

**Setup.** A frozen panel built from public multi-hop QA training data (24 fit families, 60 independent test cases) using
mechanical year swaps, with material distractor edits, cosmetic edits, an addition and a withdrawal per case, applied through
`maintain()`. Arms: RIDGE (adapter), HYB-CHG (change-aware hybrid search), FIX-DELTA (fixed change bonus), AFTER-ONLY
(current similarity only), SHUF (shuffled-label control). Each arm got one query encode, two verified opens and a 2 KiB span cap,
scored at equal opens and under a matched wall-time replay. Gate: RIDGE must beat HYB-CHG by at least 5 points with a lower
95% bound above zero at both budgets. Core code was not modified.

**Result.** Target gain ruled out. Under matched wall time RIDGE found the decisive span in 36/60 cases versus 46/60 for
HYB-CHG (−16.7 points, 95% CI −31.7 to −1.7); at equal opens the difference was −1.7 points (CI −13.3 to +10.0). No custody
failures. Descriptively, the current-similarity-only control was best (51/60 at equal opens).

**What we learned.** These before/after change features do not help orientation on this panel; the fitted head picked
different evidence and lost hits. The result is bounded to this scorer, panel and replay: other change representations,
organic edits, whole-corpus search and live answer quality were not tested.

---

## 2026-12-11 — maintain(): incrementally maintained vs freshly rebuilt snapshot

**Question.** Does `maintain()` keep a snapshot as useful as a full rebuild while files are added, edited, deleted and
renamed, at a fraction of the rebuild cost?

**Setup.** G4 Corpus P dev slice (1,536 files), frozen G4 recipe, CPU only. Three fixed-epoch change batches (16 adds, 16
edits, 16 deletes, 4 renames each) were applied with persisted `maintain()` calls. An independent snapshot was rebuilt from
the same final corpus. Each arm ran 245 real `orient()` calls on its own snapshot and was scored under the frozen G4
eight-open policy with shared downstream search. Gates: maintained minus rebuilt recall non-inferior (lower 95% bound > −0.03)
and cumulative maintenance time ≤ 0.5× rebuild. Core code was not modified.

**Result.** PASS. Both arms reached 66.5% complete-set recall (245 tasks) and 40.8% zero-overlap recall (65 tasks); both
contrasts were 0.0 with 95% CI [0, 0]. Pointer rankings were not identical (top-12 order differed on 14 tasks; mean pointer-set
Jaccard 0.991), but recall was the same. All pointer custody checks passed, including three deletion probes. With the encoder
warm, three maintenance calls took 16.5 s in total, 10% of the 164.8 s rebuild (20% if logged delta preparation, reader
refresh and inventory checks are charged to each side). Peak memory was similar (~1.5 GB).

**What we learned.** On this slice, incremental maintenance is as good as rebuilding and about 5–10× cheaper. Not shown:
live `orient()` latency, end-to-end speedup, long-run drift and epoch rotation, full-corpus scaling, or any gain over blind
or hybrid search.

---

## 2026-12-10 — orient() latency: profile and static-term privacy precompute A/B

**Question.** Why is `orient()` slower than a single hybrid search call, and would reusing the privacy checks applied to
static snapshot terms (work `maintain()` could do once at ingest) remove a material share of that cost without changing output?

**Setup.** G4 Corpus P dev panel (248 questions), frozen G4 recipe, CPU only with six pinned threads on a quiet host.
An uninstrumented pass timed `orient()` stages; a separate profiled pass attributed time by function. The A/B compared the
unchanged engine (BASE) against a runtime wrapper that memoized seven pure privacy functions with a cache prefilled from
the snapshot vocabulary (MEMO-WARM), three counterbalanced repeats per question. Query, subquery and assembled-clue
scrubbing ran normally. A hard identity gate compared full unrounded results, excluding only timing fields. Rule: MATERIAL
iff mean saving >= 40 ms with lower 95% bound > 25 ms after identity passes. Core code was not modified.

**Result.** Uninstrumented `orient()` averaged 182.2 ms (p95 221.3; encode 33.1, route 79.5) versus 23.7 ms for a hybrid
call, with two encoder passes per `orient()` call. Identity passed on 744 pairs. MEMO-WARM was 28.8 ms slower (95% CI
27.2–30.4 ms). MATERIAL=False.

**What we learned.** The A/B estimates net wrapper performance. The ingest-time effect remains unmeasured. Replay of the
eight most frequent terms suggests ~19 ms/orient for the sampled egress chain, below the 40 ms bar. BASE averaged 186.1 ms
with a 162.2 ms descriptive hybrid gap. The overlap in profiled timings prevents a quantitative attribution of that gap.

---

## 2026-12-10 — H1q: query-side seed vectors stored at ingest, train-panel diagnostic

**Question.** On H1-lite's dev panel, CONCAT had the highest observed last-hop recall@10. Can QSUM, using a query-side seed
vector precomputed by `maintain()`, recover at least half of a meaningful MEAN-to-CONCAT gap on the frozen train panel? At
serve time, `orient()` combines the question vector with the stored seed vector without reading source text. The decision
applies to the fixed equal-weight QSUM recipe on this panel.

**Setup.** H1-lite's frozen train selection subsample: 3,000 two-hop questions in 565 families, its fold pools, dense top-1
seeds, seed mask, exact-body targets and scorer. The replay of H1-lite's frozen CONCAT score (1,065 of 3,000 and all five
fold recalls) passed before any new arm was computed. All arms are training-free: SINGLE (the question), MEAN
(question + stored document vector of the seed), QSUM (question + a query-side encoding of the seed's title and text),
QBRIDGE (descriptive: question + a query-side encoding of the seed title and up to 16 distinct non-stopword body terms
selected by lowest document frequency in the frozen train record index) and CONCAT (question and
seed text encoded together). No dev questions or labels were read. Rule: G = R_CONCAT − R_MEAN and
D = R_QSUM − (R_CONCAT + R_MEAN)/2 at recall@10, 2,000 paired family-bootstrap draws. PASS iff lower95(G) >= 2 pp and
lower95(D) > 0; FAIL iff lower95(G) >= 2 pp and upper95(D) < 0; otherwise INCONCLUSIVE. CONCAT and QSUM each truncated
seed text on 2 of 3,000 questions.

**Result: FAIL.** G = +3.9 pp [+2.2, +5.6] (the reference-gap gate was met); D = −2.6 pp [−3.5, −1.6].

| Arm | recall@10 | recall@1 |
|---|---|---|
| SINGLE | 0.357 | 0.112 |
| CONCAT | 0.355 | 0.095 |
| QBRIDGE (descriptive) | 0.325 | 0.075 |
| MEAN | 0.316 | 0.073 |
| QSUM | 0.310 | 0.071 |

**What we learned.** On the frozen train panel, QSUM scored 0.7 pp below MEAN and missed the MEAN–CONCAT midpoint by
2.6 pp at recall@10. CONCAT scored 35.5% versus SINGLE's 35.7% (−0.2 pp). On H1-lite's dev panel, CONCAT scored 45.7% versus
SINGLE's 31.3% (+14.4 pp). Both comparisons are descriptive. CONCAT led SINGLE by 4.1 pp on the 1,925 questions whose seed
matched the first-hop support body and trailed by 7.9 pp on the other 1,075. The seed matched the last-hop body on 309
questions. Two had another eligible record with that body, and 307 had none.

## 2026-12-10 — Read-free second pointer slot (MEAN feedback) in the Atlas, dev screen

**Question.** Can the Atlas surface a zero-overlap bridge before any source is opened, using only stored snapshot vectors,
by filling its second first-round pointer slot with a dense lookup on normalize(q + v), where q is the question embedding
and v the stored vector of its first pointer? Is any gain specific to the Atlas, or does flat hybrid search get the same
gain from the same one-slot change?

**Setup.** Same corpus, snapshot, frozen Atlas recipe, search policy and B = 8 budget as the G4 entry below. Arms: the
unchanged Atlas-first searcher (ATLAS), ATLAS with the feedback slot (ATLAS+M), the unchanged iterative hybrid searcher
(HYB), and HYB with the identical slot seeded from its own top result (HYB+M). The feedback pass reads no source text,
makes no extra encoder call and uses no native call. The oracle diagnostic seeded feedback with the eligible snapshot unit
most similar to the question by cosine similarity. An eligible unit covered at least 50% of a labeled support span with
nonzero normalized word overlap. The diagnostic was excluded from the screen decision.

This screen reused the 248-task G4 development panel, including 65 zero-overlap tasks in 49 families. A full recall change
on one zero-overlap task moves the panel mean by 1.54 pp. ZO-recall@8 averages each task's fraction of zero-overlap
witnesses hit at 50% or greater byte coverage. Intervals use 2,000 paired family-bootstrap draws. PROMISING requires
observed gains of at least +5 pp over HYB+M and greater than 0 over ATLAS, an ordinary complete-set difference of at least
−2 pp versus HYB+M, and a positive time-capped replay difference. STOP requires nonpositive gains versus HYB+M under both
budgets. All other outcomes are INCONCLUSIVE.

**Result: INCONCLUSIVE.**

| Arm | ZO-recall@8 | ZO complete-set recall | Mean opens |
|---|---|---|---|
| ATLAS | 0.154 | 0.154 | 8.00 |
| ATLAS+M | 0.231 | 0.231 | 8.00 |
| HYB | 0.200 | 0.185 | 8.00 |
| HYB+M | 0.200 | 0.200 | 8.00 |

| Contrast (ZO-recall@8) | Estimate | 95% CI |
|---|---|---|
| ATLAS+M − ATLAS | +7.7 pp | [+1.5, +15.4] |
| ATLAS+M − HYB+M | +3.1 pp | [0.0, +7.6] |
| ATLAS+M − HYB | +3.1 pp | [−6.2, +12.5] |
| ATLAS − HYB+M | −4.6 pp | [−11.1, +1.6] |
| ATLAS − HYB | −4.6 pp | [−11.6, +1.5] |
| HYB+M − HYB | 0.0 pp | [−7.4, +7.4] |
| Interaction (ATLAS+M − ATLAS) − (HYB+M − HYB) | +7.7 pp | [+1.6, +14.5] |

At eight opens, ATLAS+M gained +7.7 pp over ATLAS and +3.1 pp over HYB+M. The ordinary complete-set difference met the
−2 pp guardrail at +1.6 pp (95% CI [−1.1, +4.5]). In the time-capped replay, each task used HYB+M's measured step-time sum
as its cap. ATLAS+M retained 0.39 opens per task and scored 0.000 ZO-recall. HYB+M retained 8.00 opens per task and scored
0.200. The difference was −20.0 pp (95% CI [−31.0, −10.4]). Warm round-zero p95 was 368.1 ms for ATLAS+M and 74.5 ms for
HYB+M. Full uncapped wall time across the panel was 111.24 s and 53.11 s, respectively. The matched-budget gain missed +5 pp
and the replay difference was negative, so the screen was INCONCLUSIVE.

**What we learned.** After round-zero opens, each feedback arm gained five zero-overlap witness hits and lost zero versus
its own base. One early gain per arm remained a difference at eight opens. ATLAS+M finished with five gains and zero losses
across five tasks. HYB+M finished with three gains and three losses, leaving its aggregate ZO-recall at 0.200. The feedback
candidate was already second on 57 Atlas tasks and 59 hybrid tasks. Each arm opened it on all 248 tasks, with zero
byte-cap skips or verification failures. Seed-hit and seed-miss counts were 186/62 for ATLAS+M and 181/67 for HYB+M,
including 54/11 and 50/15 zero-overlap tasks, respectively.

The oracle seed matched the Atlas first pointer on 53 of 65 eligible zero-overlap tasks. With both seed units masked, the
two rankings selected different second candidates on nine tasks and produced the same mean second-candidate zero-overlap
coverage.

## 2026-12-10 — H1-lite: a closed-form multi-hop operator in frozen embedding space

**Question.** Given a question and its dense top-1 seed paragraph, can a closed-form map of their frozen embeddings retrieve
the second-hop paragraph better than training-free methods that re-encode the seed text with the question? No gradient
training, no language model.

**Setup.**
- Fit used 11,531 eligible two-hop questions from MuSiQue answerable train. The frozen exclusion rule drops a train question if
  any support matches any dev paragraph by exact normalized-body hash or word 5-gram containment of at least 0.85 in either
  direction. Passages shorter than five normalized tokens use exact normalized token-sequence equality. Matched train
  non-supports are removed from all fit inputs.
- Evaluation covered 1,252 MuSiQue dev two-hop questions in 477 families, with 21,100 candidate paragraphs, using the same
  encoder as the Atlas. All arms masked the same dense top-1 seed from the second-hop ranking. Seed-conditioned arms used
  that seed.
- Arms: the question alone (SINGLE); the normalized sum of question and seed vectors (MEAN); the question re-encoded together
  with the seed's text (CONCAT); a weighted fusion of the question and CONCAT vectors (QFUSE); a learned ridge map from the
  question alone (QONLY); the selected ridge operator on [question; seed] (H*); and H* refitted on shuffled targets (SHUF*).
- Five-fold family-grouped cross-validation selected the recipes on train: the operator candidates were scored on all 11,531
  training questions, and the two C1 candidates (CONCAT, QFUSE) on one fixed 3,000-question training subsample, as the frozen
  design specifies. The selection hash was recorded before dev questions or labels were read.

**Pre-registered rule.** Metric: last-hop recall@10. POSITIVE iff H* − C1 >= +5 pp with a 95% lower bound above 0, and the
lower bounds of H* − QONLY and H* − SHUF* are above 0. NEGATIVE iff the upper bound of H* − C1 is below 0. Otherwise UNRESOLVED.
Paired family bootstrap, B = 2000, the same draws for every contrast.

**Result.** Selected: H* = ridge on [question; seed] to the unit target embedding, at the smallest ridge strength in the grid;
C1 = QFUSE.

| Contrast | Estimate | 95% CI |
|---|---|---|
| H* − QFUSE (C1) | −14.7 pp | [−18.1, −11.2] |
| H* − QONLY | +10.1 pp | [+7.3, +13.1] |
| H* − SHUF* | +26.7 pp | [+23.0, +30.5] |

**Verdict — NEGATIVE.** The upper 95% bound for H* − C1 was −11.2 pp.

| Arm | recall@10 |
|---|---|
| CONCAT | 0.457 |
| QFUSE | 0.414 |
| MEAN | 0.381 |
| SINGLE | 0.313 |
| H* | 0.267 |
| QONLY | 0.165 |
| SHUF* | 0.000 |

**What we learned.** On this panel, H* exceeded QONLY by 10.1 pp at recall@10. Both fitted maps scored below SINGLE. CONCAT had
the highest observed recall@10, 14.4 pp above SINGLE. The selected H* used the smallest ridge penalty in the grid.

## 2026-12-10 — G4: Atlas-first vs blind lexical vs hybrid search on multi-hop QA (confirmatory)

**Question.** At matched native-search and file-open caps, does Atlas-first retrieval improve recall of zero-overlap
supporting paragraphs compared with blind lexical or hybrid lexical-plus-dense retrieval? A task is zero-overlap if at least
one supporting paragraph's title and text share no normalized content tokens with the question.

**Setup.**
- Corpus: MuSiQue answerable dev, 21,100 content-hashed paragraph files.
- Tasks: 2,417 questions grouped into 528 families (union-find over shared hops, paragraphs and near-duplicates), capped at
  2 tasks per family, split family-disjoint into a dev panel (248 tasks, recipe selection only) and a held-out panel
  (573 tasks: 434 ordinary, 139 zero-overlap in 113 families).
- All arms used the same scripted search policy. At the confirmatory budget, each arm could make up to 4 native search calls
  and 8 opens under a shared byte cap. Atlas also had one `orient()` call. In practice, Atlas used that call and 3 native
  calls per task, while each control used 4 native calls. All arms used 8 opens per task. Atlas and hybrid used the same
  encoder.
- On the dev panel, a recipe was eligible if its ordinary complete-set recall was at least hybrid's minus 2 pp and its warm
  round-0 p95 latency was at most 2x hybrid's. Of 28 recipes, 16 met the recall guardrail and 3 met the latency cap. None met
  both. The pre-registered fallback recipe was frozen and its hash recorded in the freeze log.

**Pre-registered rule.** The confirmatory metric at 8 opens is ZO-recall, the mean per-task fraction of zero-overlap
supporting paragraphs hit. A paragraph counts as hit when the opened byte ranges cover at least 50% of its labeled span.
Direction is `NEGATIVE` if either primary 95% CI has an upper bound below 0. Otherwise it is `POSITIVE` if both lower bounds
are above 0, and `INCONCLUSIVE` otherwise. The +5 pp target uses the Atlas−hybrid CI only. It is `MET` if the lower bound is
at least +5 pp, `RULED_OUT` if the upper bound is below +5 pp, and `UNRESOLVED` otherwise. The ordinary complete-set recall
guardrail `HOLDS` if the Atlas−hybrid lower bound is at least −2 pp and `FAILS` otherwise. The claim is `DESCRIPTIVE_ONLY`
if the panel misses the confirmatory count gate. On a confirmatory panel it is `SUPPORTS` only when direction is `POSITIVE`
and the guardrail `HOLDS`, and `DOES_NOT_SUPPORT` otherwise.

**Result (held-out, family-clustered bootstrap, B = 2000, 95% CI).**

| Contrast (8 opens) | Estimate | 95% CI |
|---|---|---|
| Atlas − blind lexical (ZO-recall) | +6.5 pp | [−0.8, +14.1] |
| Atlas − hybrid (ZO-recall) | −0.7 pp | [−5.9, +4.3] |
| Ordinary guardrail: Atlas − hybrid (complete-set recall) | +1.6 pp | [−0.7, +4.1] |

Direction `INCONCLUSIVE`. The +5 pp target versus hybrid is `RULED_OUT`. The ordinary guardrail `HOLDS`. Overall claim
`DOES_NOT_SUPPORT`.

ZO-recall at 8 opens: Atlas 0.245, hybrid 0.252, blind 0.180. Complete-set recall by budget (zero-overlap / ordinary),
descriptive:

| Opens | Atlas | Hybrid | Blind |
|---|---|---|---|
| 4 | 0.151 / 0.366 | 0.180 / 0.366 | 0.108 / 0.253 |
| 8 | 0.216 / 0.507 | 0.237 / 0.491 | 0.173 / 0.366 |
| 12 | 0.259 / 0.562 | 0.273 / 0.546 | 0.194 / 0.399 |

At 8 opens, total wall time across the held-out panel was 223.36 s for Atlas and 105.82 s for hybrid, a ratio of 2.11x.
Round-0 p95 latency was 0.298 s for Atlas and 0.051 s for hybrid.

**What we learned.** At 8 opens, the ZO-recall estimates were +6.5 pp versus blind lexical and −0.7 pp versus hybrid. Both
confidence intervals crossed zero. Atlas had lower zero-overlap complete-set recall than hybrid at each of the three tested
budgets. At 12 opens, their ZO-recall point estimates were equal, and their zero-overlap complete-set recalls were 0.259 and
0.273, respectively. This result covers one corpus, the frozen fallback recipe, and a scripted CPU searcher.
