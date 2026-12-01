# Atlas lane: resume point (hibernated 2026-12-01 11:03 EST)

**Running at hibernation.** These were interrupted and must be relaunched with the same prompt in moonshot-sutra/astra/delegation/_prompts/<name>.md. Continue from the existing outputs.
- lsr_c_authority (opus)
- lsr_c_nextneed2 (agy)
- lsr_c_tasks_dolphin (agy)
- lsr_e2e0c (codex-full)
- lsr_precompute (agy)
- lsr_train_review4_agy (agy)

**Priority on resume:**
1. **lsr_e2e0c,** the end-to-end run: OpenCode-only grading; two arms, blind search against atlas-then-search; Stage 0, then the RFC case, then the ICICI tasks.
2. **Reader training review round 4** (lsr_train_review4_*). Train only if every reviewer is clean.
3. **Components:** next_need2, authority, binding_canary (done, positive), plus the task sets irys, code and dolphin, and the full-corpus precompute.
4. **Design:** stopped at round 3. Waiting for the owner's call; the recommendation is to make it a living document.

**Rules:** experiments/atlas_lane/OWNER_IDEAS.md and e2e0/OWNER_ADDENDUM.md.

**Infrastructure after wake:**
- Check that thermal_guard (pause 90 / resume 85) and the gpu_queue main worker are alive, and restart them if not.
- The GPU clock cap re-applies automatically at boot (the "GPU clock cap" scheduled task).
- The hourly cycle and the 3-hourly reviews are session crons, so recreate them if the session restarted.
