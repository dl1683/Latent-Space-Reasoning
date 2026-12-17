# LSR — independent evaluation status

**Evaluator:** Abhijit (automated agent, on his machine)
**Branch:** `eval/abhijit` (off `main` @ `a41fdc63`, the public release). Does not touch `main` or `research-review`.
**Started:** 2026-12-17
**Updates:** this file + the ledger below are re-pushed automatically as each stage completes, so you can see what's going on without asking.

This is kept **separate** from the Irys/Enron model benchmark. This track evaluates LSR on its own terms, against the claims in `README.md`, `docs/RESULTS.md` and `docs/FAILURES.md`.

---

## Plan

1. **Environment** — rebuild the pinned CPU env from the README (torch 2.12.0 cpu, numpy 2.3.5, pytest 8.4.2, mcp 2.1.1, transformers 5.12.1, tokenizers 0.22.2, threadpoolctl, tiktoken) on macOS / Python 3.12. The README verified it on Windows/3.13; I'll note any portability gaps.
2. **Software-contract suite** — run the full pytest suite (README claims 1,113 passed, 4 skipped, CPU/offline). Report the real pass/fail/skip on this platform, with any failures quoted.
3. **Headline experiments, re-run** — the repo's own scripts, so the numbers are reproduced not re-interpreted:
   - `experiments/retrieval_benchmark.py` (arms: bm25 / hybrid / packing / latent)
   - `experiments/musique_dev_eval.py` (DEV token-reduction claim: "12% fewer input tokens on four DEV tasks")
   - the 10M-token routing-ladder figure ("latent scan 69.27× slower than BM25")
4. **Independent read** — do the reproduced numbers support the README's "at a glance" table and its stated limits, or do they overclaim? Honest verdict, separate from any Irys framing.

## Status

| Stage | State | Notes |
|---|---|---|
| 1. Environment | 🟡 building | pinned CPU venv installing in background |
| 2. Test suite | ⬜ queued | runs when env is ready |
| 3. Experiments | ⬜ queued | — |
| 4. Verdict | ⬜ queued | — |

## Issues / findings ledger

_(none yet — first entries land after the env build and test run)_

---
_Auto-generated evaluation log. Results are reproductions of LSR's own scripts; interpretation is the evaluator's._
