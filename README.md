# Latent Space Reasoning

> **Status (2026-12-03): Design rethink; code hold on prior lanes.**

The previous repository state accumulated 11 disconnected experimental subprojects, ~190,000 lines of Python, and 170+ markdown documents across overlapping lanes, contradictory rules, and rigid domain-specific pipelines. Everything from that history has been preserved intact on the archive branch:

- **Full pre-reset archive:** `archive/pre-reset-20261201` (at commit `f968a3b7`, including all prior `atlas_lane`, `memory`, `joint_corpus_v0/v1`, `joint_prose_v1`, `gliner_*`, `research`, and `docs/` material).

## What We Are Doing Now

We are defining **one simple, free-flowing Latent Atlas** before opening implementation work:

- A **whole-corpus latent snapshot** (low-rank or multiscale/high-rank approximation of the entire structure of the data at once) that adapts freely to any kind of input—no hardcoded domain parsers, regexes, or rigid templates.
- A **small local reader** co-evolved with that latent state, answering free-form orientation questions for any agent harness with zero cloud LLM calls at serve time and dumb SHA-256 pointers back to raw sources for exact verification.

Read [GOAL.md](GOAL.md) for the mission, [LESSONS.md](LESSONS.md) for the empirical lessons, and [issue #6](https://github.com/dl1683/Latent-Space-Reasoning/issues/6) for the current owner direction and design discussion. [DESIGN.md](DESIGN.md) is a historical router-first proposal; it is superseded for implementation while the rethink is open.

## Before Opening New Code or Experiments

Do not revive archived pipelines, rigid templates, standalone PCA/counterexample loops, or the superseded router-first milestones. Issue #6 currently calls for a design rethink and code hold. Use that issue for concise, first-principles proposals; do not start implementation on an old lane until an updated architecture is approved.
