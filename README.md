# Latent Space Reasoning

> **Status (2026-12-01): Clean-slate reset — rethinking the Latent Atlas from first principles.**

The previous repository state accumulated 11 disconnected experimental subprojects, ~190,000 lines of Python, and 170+ markdown documents across overlapping lanes, contradictory rules, and rigid domain-specific pipelines. Everything from that history has been preserved intact on the archive branch:

- **Full pre-reset archive:** `archive/pre-reset-20261201` (at commit `f968a3b7`, including all prior `atlas_lane`, `memory`, `joint_corpus_v0/v1`, `joint_prose_v1`, `gliner_*`, `research`, and `docs/` material).

## What We Are Doing Now

We are resetting `research-review` to a clean slate so we can rethink and build **one simple, free-flowing Latent Atlas**:

- A **whole-corpus latent snapshot** (low-rank or multiscale/high-rank approximation of the entire structure of the data at once) that adapts freely to any kind of input—no hardcoded domain parsers, regexes, or rigid templates.
- A **small local reader** co-evolved with that latent state, answering free-form orientation questions for any agent harness with zero cloud LLM calls at serve time and dumb SHA-256 pointers back to raw sources for exact verification.

Read [GOAL.md](GOAL.md) for the mission, [LESSONS.md](LESSONS.md) for the empirical lessons we are carrying forward so we do not repeat past dead ends, and [DESIGN.md](DESIGN.md) for the stress-tested end-to-end Latent Atlas architecture and falsification gates.

## Before Opening New Code or Experiments

Do not revive the archived pipelines, rigid templates, or standalone PCA/counterexample loops. Build strictly against the staged milestones and falsification gates in [DESIGN.md](DESIGN.md) (Milestone 1 router-first pilot and Gate 1/2/4a before training a latent-to-reader bridge).
