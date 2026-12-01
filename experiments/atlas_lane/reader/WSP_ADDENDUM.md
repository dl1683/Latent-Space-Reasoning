# Addendum for the Atlas Reader task (owner, 2026-12-01)

Before writing TRAIN_PLAN.md, add a **weight-space-programming arm**, with zero SGD:
1. a closed-form projector, a ridge or Procrustes fit from atlas vectors to the encoder's input-embedding space, fitted so that soft tokens reproduce the encoder's representation of the passage text;
2. Laya's own decision head, or a closed-form ridge or LDA head on hidden states, fitted on the TRAIN split only.

Run it on SMOKE against the cosine control, and report two things:
- **fidelity:** soft-token against text-token hidden-state agreement;
- **recall.**

Propose SGD in TRAIN_PLAN.md only for the parts where WSP measurably fails, and diagnose why. See OWNER_IDEAS.md (WSP section).
