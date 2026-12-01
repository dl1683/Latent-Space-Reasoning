# Addendum for the Atlas Reader task (owner, 2026-12-01)

Before writing TRAIN_PLAN.md, add a **weight-space-programming arm**, with zero SGD:
1. a closed-form projector, a ridge or Procrustes fit from atlas vectors to the encoder's input-embedding space, fitted so that soft tokens reproduce the encoder's representation of the passage text;
2. Laya's own decision head, or a closed-form ridge or LDA head on hidden states, fitted on the TRAIN split only.

Run it on SMOKE against the cosine control, and report two things:
- **fidelity:** soft-token against text-token hidden-state agreement;
- **recall.**

UPDATE (owner): run BOTH. TRAIN_PLAN.md includes the SGD arm as well as the WSP arm, plus a WSP-initialized SGD arm. Compare all of them on SMOKE. Training still needs the full adversarial review rounds. See OWNER_IDEAS.md (WSP section).
