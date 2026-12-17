# LSR — independent evaluation status

**Evaluator:** Abhijit (automated agent, on his machine, macOS / Python 3.12)
**Branch:** `eval/abhijit` (off `main` @ `a41fdc63`, the public release). Does not touch `main` or `research-review`.
**Started:** 2026-12-17 · **Last update:** 2026-12-17
**Delivery:** live PR to the repo; this file + the ledger update as each stage completes.

Kept **separate** from the Irys/Enron model benchmark. Evaluates LSR on its own terms, against `README.md`, `docs/RESULTS.md`, `docs/FAILURES.md`.

---

## Status

| Stage | State | Result |
|---|---|---|
| 1. Environment | ✅ done | Pinned CPU env rebuilt on macOS/3.12 (torch 2.12.0 cpu, transformers 5.12.1, mcp 2.1.1, …), clean `pip check`, tiktoken `o200k_base` cached. No install-portability gaps. |
| 2. Test suite | ✅ done | **1,112 passed · 2 skipped · 3 failed** (with RAM floor set to 12 GiB; see F1). README reference: 1,113 passed / 4 skipped on Windows/3.13. |
| 3. Experiments | 🟡 running | `retrieval_benchmark.py`, `musique_dev_eval.py`, routing-ladder |
| 4. Verdict | ⬜ queued | — |

## Findings ledger

### F1 — 20 GiB free-RAM floor fails the suite closed below threshold _(environment, by design)_
Out of the box, **27 of the suite fail** on a machine with < 20 GiB free RAM — every test that constructs a tool hits `ram_guard()` / `Limits.check()` and raises `MemoryError`/`RuntimeError`. This machine had ~14.8 GiB free. The guard is intentional (fail-closed resource policy), not a code defect. Setting the documented opt-in `LSR_CPU_RAM_FLOOR_GIB=12` clears **24 of 27**. Worth a one-line note in the README's test section that the pinned run assumes ≥ 20 GiB free, with the override for smaller machines.

### F2 — `corpus_size_ladder.Limits` ignores the `LSR_CPU_RAM_FLOOR_GIB` override _(minor, consistency)_
`experiments/memory/corpus_size_ladder.py` (`Limits.__init__` → `check`) hardcodes the 20 GiB free + 3 GiB RSS limits and does **not** read `LSR_CPU_RAM_FLOOR_GIB`, unlike `latent_mcp.ram_guard` / `dogfood`. So its 2 tests (`test_final_cleanup_failure_never_admits_dense`, `test_shape_preserving_vector_modification_is_rejected`) still fail on a sub-20 GiB machine even with the override set. Low impact; just an inconsistency in how the floor is applied across modules.

### F3 — `expand` strategy did not raise on a corrupted source row _(potential bug — needs your confirmation)_
`experiments/test_context_costs.py::test_actual_rows_opens_hashes_and_failed_work[True-True-expand]` expects a corrupted source row to raise `ValueError(match="changed|verification")`. On macOS/py3.12 it **DID NOT RAISE** — byte-verification did not fire on this one path. Other corrupt parametrizations in the same test **do** raise, so tamper-detection works in general; this is scoped to the `expand` strategy with those params. **Root cause unconfirmed** — could be platform-specific (`Path.open` monkeypatch behavior), a real gap in the expand path's verification, or an over-strict test expectation. Flagging for you since byte-verified evidence is a core LSR guarantee. Reproduced deterministically (fails in 0.27s on a single-test run).

---
_Auto-generated evaluation log. Results are reproductions of LSR's own scripts; interpretation is the evaluator's. Findings are reported as reproduced, with root cause stated honestly where unconfirmed._
