# Atlas loop: diagnosis of iteration 1, and the inputs for iteration 2 (coordinator, 2026-12-01 14:40 EST)

## Iteration 1 results (A/e2e0/REPORT.md)
These are small samples; treat them as directional.

| Task set | Search only | Atlas then search | Wins / ties / losses for atlas |
|---|---|---|---|
| Stage 0, 8 tasks | 8.25/10 | 7.50/10 | 2–4–2 |
| RFC revision, 11 tasks | 8.36/10 | 8.18/10 | 3–5–3 |
| ICICI, 33 tasks | still running | still running | — |

## Diagnosis
1. **Orientation displaces search.** The atlas arm spent 3 of its 6 tool pairs on maps, so it searched half as much: 33 verified citations against 45 on RFC.
   - **Fix:** one cheap atlas call returns the maps for all 3–4 phrasings together, and the search budget stays equal to the search-only arm's.
   - The map's cost should be small and reported separately. That is the owner's idea: the map ORIENTS, it does not replace searching.
2. **The map's quality is weak.** Examples:
   - labels are truncated or garbled ("6T_2207202640ED…", "December 0");
   - status is mostly "unspecified";
   - regions are often single-document fragments.

   **Fix:** clean region labels from titles and themes, parse status and dates from the document envelope properly, and use coarser regions that reflect how the corpus is organised (families, issuers, editions).
3. **"Sampled gap" claims can mislead.** On ICICI q23 the map said "No active successor surfaced"; the harness then chased a successor and scored 3/10, against search's 10/10.
   - **Fix:** phrase gaps as "not found in the top regions", carry a confidence, and never assert absence.
4. **Authority.** At the RFC G4/G4a withdrawal pins, neither arm opened the supersession header.
   - **Fix:** the map must surface supersession and withdrawal status for its regions. This is part of the atlas: fold the useful authority logic in.
5. **Grader transport.** 18 of 30 Hydrogen calls failed on RFC. Use A/atlas/grade.py, which has batching and retries.
6. **What helped:** on Dolphin alex/015 the map led to "INC-2023-04-18-001". The atlas found the need that blind search missed. Keep this behaviour.

## Iteration 2 plan
- Integrate the A/atlas library, with the fixes for diagnosis items 1–4.
- Grade with A/atlas/grade.py.
- Re-run Stage 0, RFC and ICICI, plus DolphinBench and the golden tasks when their builders finish.
- Same two arms, same budget.

## Owner direction (2026-12-01 ~14:45 EST)
"Maybe we'll need to train the map to get a much cleaner quality output, and reduce the effort the map has to provide: bring in the LLM interpretation layer we talked about. Clean the map and prove it. This is exactly what we need to keep improving."

**So iteration 2 adds the INTERPRETATION LAYER:**
- The latent atlas supplies the region records: vectors, envelope facts, counts and pointers.
- An LLM reads them and writes a clean, short orientation map.
- **Phase A (now, zero SGD):** a capable interpreter, with a small local model as the fast alternative.
- **Phase B (later):** TRAIN a small interpreter (distil the clean maps from Phase A into a small model, for example Qwen3-1.7B/4B or a Sutra donor) so it is fast and cheap. This goes through the adversarial review rounds before any training.

## Corrections from the sentinel (2026-12-01 ~15:35 EST). These supersede the diagnosis above.
- **Critical bug.** The atlas arm was charged about 650 evidence tokens for its maps, but the FINAL WRITER NEVER SAW THE MAP. The arm was handicapped.
- **The iteration-1 result is NULL**, not "slightly worse". Same scale for ICICI (33 tasks): search 7.09 against atlas 6.45, W–T–L 11–4–18.
- **Diagnosis 3 (q23, "a gap misled the harness") is a misdiagnosis.** Diagnosis 4 is wrong too: the map DID surface supersession and the right gap at G4. "Never assert absence" would break G4, so keep calibrated absence statements.
- **There are three parallel map implementations; consolidate them** onto A/atlas.
