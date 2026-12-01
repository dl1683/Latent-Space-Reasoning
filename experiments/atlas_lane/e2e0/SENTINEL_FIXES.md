# Required before the FIRST scored E2E-0 episode (sentinel 2026-12-01T14:5xZ, item 4; coordinator routing)

1. **Judge diversity.** Add OpenCode (`opencode run`, through grade.sh's transport but without its gate) as the second judge on the calibration set and on a frozen 25% sample at minimum. Report the agreement between OpenCode and Haiku. The writer and both current judges are one model family.
2. **Arm-blindness.**
   - Use opaque item keys.
   - Shuffle the arms within each batch with a seed.
   - Strip harness traces and tool names from the answers.
   - Add a test that fails if an arm name appears in any judged payload.
3. **A fair flat arm.**
   - The flat arm includes BM25 over the same document envelope (title, date, status, section) that the late bank sees.
   - The call, token and opened-byte budgets are equal across arms, enforced in the tool server.
4. **The default routing** is raw isolated, with late as a separately scored arm. Do NOT use DESIGN.md's cap-3-per-document round-robin fusion; it fails its own D-2 kill.
   - Freeze the E2E-0 protocol (FREEZE.json) with an explicit DESIGN.md pin.
   - **Ownership:** A/e2e0/ owns the Stage-0 protocol, grader and harness, and DESIGN.md cites it.
