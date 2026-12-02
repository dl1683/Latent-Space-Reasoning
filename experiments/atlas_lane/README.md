# Atlas lane: what we are trying to build, and where it stands (2026-12-01)

All work in this lane is STOPPED. No agents, GPU jobs or recurring jobs are running. This file is the handoff.

## The goal, stated simply

**A latent atlas of the whole corpus.**
1. Ingest the entire corpus once, into a persistent latent representation. Everything persistent lives in the latent state; otherwise it is only a context map.
2. A harness (an agent) asks the atlas a question, in 3–4 phrasings, and gets back a natural-language map: what knowledge exists, how it is organized (themes, document families, editions, current versus withdrawn), the corpus's own terms, where to look, and what seems absent.
3. The harness then searches knowing what to look for, instead of searching blind, and answers with exact citations.

**Success:** the harness grounds better and finds the relevant evidence, including evidence that shares no words with the question. The bar is "the shape of a valuable answer". Token savings are a bonus.

## Owner rules (chronological, binding)
- **Everything is the atlas.** No side components that do not contribute to it. Build it whole, evaluate it all together, iterate.
- **No cloud model reads the map at serve time.** The map is produced locally from the latent state: deterministic rendering, or a small local model. A cloud model may only be an offline teacher.
- **Co-evolve** a learned latent corpus state and a small local reader that consumes it directly, trained together offline. Use weight-space programming (closed-form or grafted weights) first, then training.
- **Map first, then the full search budget.** The comparison is search-only (blind) against atlas-then-search at the same budget. There is no no-corpus arm.
- **The harness may query the atlas several times.** The map does not need to be perfect in one shot.
- **Accept weaknesses and work around them.** For example, flag "which rule currently applies" as *verify* instead of forcing a fix.
- **Grading is blind and reference-free:** grounded, reasonable, expert-quality. Answers need not match a gold answer.
- **Keep it simple.** Do not over-build.
- **Training needs clean adversarial review rounds first.** Each run is at most 1 GPU-hour, with 4 GPU-hours in total. **Used: 0.**

## What exists (read these)

**Latent atlas library:** `atlas/` (README.md)
- builds a 3-level latent region hierarchy over pretrained unit embeddings, with document envelopes (title, type, date, status);
- versioned, hash-pinned snapshots with safe publishing;
- map_many(phrasings), computed in latent space, plus verified open(pointer);
- 17/17 tests passing.

**Other components:**

| Component | Where | What it does |
|---|---|---|
| Closed-form map scorers | `atlas/learn/` | Region ranker, usefulness scorer and term selector, refit from loop logs. Some do NOT generalize on the leakage-free folds; see `reviews/agy_review_20261201T2248Z.md`. |
| Map interpreter | `atlas/interpret/` | Cloud backends are now forbidden at serve time (OWNER_RULE.md). The local backend OOMed. |
| Co-evolution | `coevolve/` | Design, WSP-init (37/72 against flat dense 38/72) and training plan. Review round 1 was BLOCKED: the latent state has a structural ceiling against frozen dense. A redesign was in progress when work stopped. |
| Harness and evaluation | `e2e0/` | REPORT.md (iteration 1), REPORT_ITER2.md and REPORT_ITER3.md. |
| Grader | `atlas/grade.py` | |
| Task sets | `tasks/` | icici (local-only), irys (golden questions), code and dolphin, plus the Stage 0 and RFC revision panels in `e2e0/`. |
| Precomputed encodings | `precompute/MANIFEST.json` | The data lives outside git. |

**History:** older plans, reviews, sentinel checks and design rounds were deleted at the owner's request (2026-12-01). They remain in git history. Lessons: INSIGHTS.md.

## Results so far

| Iteration | Change | Atlas against blind search (W–T–L) |
|---|---|---|
| 1 | First run. Bug: the writer never saw the map. | Invalid |
| 2 | Writer sees the map; all six panels | 15–40–32 |
| 3 | Learned scorers and a cleaner map. But the map got only leftover search slots (a placebo, per review). | 11–29–10 (9.28 against 9.36) |
| 4 | Map first, full budget, locally rendered map | Not run (stopped) |

**What the results say:**
- **The answers are useful.** About 3 in 4 atlas-arm answers score 7/10 or better.
- **Strongest real signal:** on code, where map-guided search actually had budget, atlas beat search 12–0–5, with +45% cited-evidence recall.
- **Weak spots:** ICICI current-versus-withdrawn authority, and DolphinBench.

## The honest gap
The pipeline works end to end, and its answers have the shape of valuable answers. But the latent layer is shallow (clustering of off-the-shelf embeddings), and the atlas does not yet beat blind search. The next step was a **properly map-first evaluation** (iteration 4) and a **co-evolved latent state plus local reader** that carries what frozen embeddings cannot: passage identity, relation and authority links, and scalable memory.

## Related work in the Sutra project (moonshot-sutra repository)
- **SONAR pretrained codec:** round trip at 0.97 semantic fidelity. Exact facts need exact storage: gist memory recalled 0/18 planted facts. `astra/aof2/experiments/f3_pretrained_codec/REPORT.md` and `f2_hybrid_memory/REPORT.md`.
- **Weight-space programming method and history:** `astra/lm/wsp/README.md`.
- **Orchestration tooling:** the delegate runner, GPU queue, thermal guard and clock-cap setup are in `astra/tools/`. The full operating handoff, including the recurring jobs, is in that repository (`astra/LSR_ATLAS_HANDOFF.md`).
