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
