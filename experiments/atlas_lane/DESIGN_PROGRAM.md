# Atlas lane design program: design fully, review hard, THEN build (owner, 2026-12-01)

**The owner's instruction:** "First just plan it out: what it would look like, how it would operate. Spend more time designing and thinking and really reviewing every aspect, making sure it's not flawed. Once we are fully confident, we build. Otherwise we're just building half-hearted things. Run experiments if needed. All compute is available."

**Status:** NO system build until the D5 gate passes. The earlier build tasks (lsr_bench, lsr_build) were stopped. The partial bench/ loaders are kept for the probes.

## Non-negotiables (owner)
1. **Persistent structure lives in the LATENT representation.** Otherwise it is only a context map.
2. **Directional usefulness:** skip the irrelevant AND find the relevant that brute force misses, including evidence with no shared words.
3. **The headline proof is that it finds (nearly) EVERYTHING relevant.** Token savings, especially output tokens, are a bonus.
4. **It works WITH a harness.** It does not need to answer by itself.
5. **Text only, on arbitrary corpora.**
6. **Imprecise tasks are graded reference-free** for grounded, expert-quality answers.

## Phases
- **D1, independent derivations:**
  - derivations/DERIVE_opus.md (v1 proposes a non-latent A+B; a v2 under the latent rule is required);
  - DERIVE_agy.md, then its v2;
  - DERIVE_codex.md;
  - COORDINATOR.md.
- **D2, design probes:** GPU and CPU experiments that settle the empirical design questions in COORDINATOR.md §4. Results go to probes/*/REPORT.md. These are design instruments, not baselines or claims.
- **D3, the synthesis:** design/DESIGN.md, written by Codex (senior architect) from all derivations and probe reports. This is the full system: the latent state, operators, ingestion, query computation, coverage, revision, the harness interface, explicit scaffolding, failure modes, and scaling and refinement paths. Every design decision cites a derivation or probe.
- **D4, the adversarial design review loop:** Codex, Antigravity and Opus each attack DESIGN.md, looking for:
  - flaws;
  - hidden non-latent shortcuts;
  - recall holes;
  - cost blow-ups;
  - prior-art duplication;
  - untestable claims.

  Codex revises DESIGN.md in response, and the loop repeats until NO reviewer reports a fatal or major flaw. Three consecutive rounds that leave the same major flaw open are a stop condition, and the issue goes to the owner.
- **D5, the build gate:**
  - every major design question is answered by a derivation or a probe;
  - the reviewers are won over;
  - the owner is shown DESIGN.md.

  Then build.

## Roles (owner, 2026-12-01)
- Codex, Antigravity and Opus subagents write the derivations, probes, synthesis and reviews.
- The coordinator (Claude) only runs operations: it launches the right agent, keeps work flowing, checks outputs and failures, commits, and syncs issue #6. It writes no designs. COORDINATOR.md is a seed note only.
- Droid is out of quota until about 2026-12-02 and joins as a reviewer once it returns.

## Fast track and evaluation policy (owner, 2026-12-01, later)
- **Fast track.** The Atlas Reader (OWNER_IDEAS.md) starts NOW as the smallest thing that can fail. It runs in parallel with the design program, and its results feed DESIGN.md.
- **The relaxed training gate**, replacing the full Antigravity agreement plus a full-codebase review:
  - each run is at most 1 GPU-hour;
  - a TRAIN_PLAN.md states the data, the splits and a leakage guard, the held-out evaluation and the kill criteria;
  - BEFORE ANY TRAINING (owner, 2026-12-01): full ADVERSARIAL REVIEW ROUNDS of the plan, code and data. Codex and Antigravity (plus Opus, and Droid once it is back) each attack the plan and code independently, and every issue is fixed. Rounds repeat until every reviewer reports no blocking issue. Three rounds that leave the same blocker open are a stop, and the issue goes to the owner. The relaxation covers only run size and paperwork, not review;
  - every run is logged in experiments/atlas_lane/training/LEDGER.md.
  - The initial lane cap is 4 GPU-hours. Raising it needs the owner.
- **Proactive evaluation, continuous rather than only at the end.**
  - Every component must pass a fixed small SMOKE evaluation as soon as it exists. SMOKE is about 50–100 development tasks from DolphinBench, MuSiQue and ICICI with labelled evidence.
  - Every run has staged checkpoints (feasibility, smoke, development), and a run is killed at the first checkpoint it fails.
  - Every hour an independent eval sentinel re-runs or recomputes the newest claimed numbers, checks for leakage and wasted effort, and flags anything not worth continuing.
  - Internal controls are not deferred baselines; they are required to know a part works. Examples are the same atlas scored by plain cosine, and a random-projection reader.

## Owner decision, 2026-12-01 ~08:50 EST
The reader training review hit the 3-round stop: rounds 1–3 all came back BLOCKED. The owner chose: **do both in parallel.**
- **E2E-0:** build and run the first end-to-end slice now (lsr_e2e0), without waiting for D5.
- **Reader:** one authorized 4th fix-and-review round (lsr_fix_round4). Training happens only if every reviewer is clean.
