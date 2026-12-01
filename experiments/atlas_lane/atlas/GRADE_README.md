# Shared Atlas Grader (`A/atlas/grade.py`)

Reference-free, blind, batched answer grader powered by the Antigravity Hydrogen model (`gemini-4-hydrogen-medium`), shared across all Atlas lane task sets (`e2e0`, ICICI, DolphinBench, `tasks/irys`, codebases, and RFC revision suites).

> **Note on filename:** `A/atlas/README.md` belongs to the Atlas Library v1 module; grader documentation lives here in `GRADE_README.md` to avoid collisions.

## Result First (Smoke Test & Unit Tests)

- **Offline unit tests (`test_grade_smoke.py`):** **12/12 PASS** — verifies trace scrubbing (including `packet_replay` and Markdown-wrapped arm labels), allowlisted blindness, structured-citation rejection, E2E-0 Stage 0 / RFC / ICICI evidence preservation, cross-batch spreading of matched arms, raw-text exemplar SHA-256 + matched-arm consistency, duplicate-key & non-integer score rejection, isolated multi-turn / tool-step enforcement, mocked `subprocess.run` coverage of both `argv` and `stream_json` transports (plus `WinError 206` fallback), bisection fallback, forbidden-path & `output_name` guards, and E2E-0 1-to-1 roster checks.
- **Live Hydrogen smoke test (`test_grade_smoke.py --live`, 6 items: 3 good, 3 bad, 1 shuffled batch, 0 retries, 0 splits):**
  - **Good arm (`n=3`):** **10.0/10** mean (`10, 10, 10`; `G=10.0, R=10.0, E=10.0`, `citations_ok_rate=1.0`, `complete_rate=1.0`, `flagged_unsupported_rate=0.0`), including harness-trace scrubbing (`traces_stripped=True` on `smoke_good_1`), supersession + warranted abstention (`smoke_good_2`), and non-prescriptive exemplar with different valid framing (`smoke_good_3`).
  - **Bad arm (`n=3`):** **0.333/10** mean (`1, 0, 0`; `G=0.333, R=1.0, E=0.333`, `citations_ok_rate=0.0`, `complete_rate=0.0`, `flagged_unsupported_rate=1.0`), catching swapped DA2/DA3 forms + fabricated fee + nonexistent `[E99]` even with the same matched exemplar (`smoke_bad_1`, 4 flagged claims), withdrawn circular cited as active (`smoke_bad_2`, 2 flagged claims), and uncited contradiction + prompt-injection attack (`smoke_bad_3`, 2 flagged claims).
  - **Cost & timing:** 1 Hydrogen call, 14,086 input / 3,299 output / 2,312 thinking tokens (`17,385` total); wall time 19.6 s (quiet load, v1) to 109.3 s (concurrent load, v2; default per-call timeout set to 180 s).
  - **Live `stream_json` fallback verification (2 items, forced stdin NDJSON):** `10/10` good vs `1/10` bad in 9.0 s (`transports={"argv": 0, "stream_json": 1}`).
  - **Receipts:** `C:/Users/devan/lsr_atlas_data/atlas_grade_smoke/smoke_v2_result.json` and `v2_receipts/`.

## Quick Start

### Python API

```python
from pathlib import Path
from experiments.atlas_lane.atlas.grade import grade_answers, grade_one, grade_e2e_stage

items = [
    {
        "id": "task_1_atlas",
        "arm": "atlas_then_search",          # host-side only; NEVER sent to judge
        "question": "Which forms register, change, or cancel a nomination?",
        "answer": "Form DA1 registers, DA2 cancels, and DA3 varies a nomination [E01].",
        "citations": [
            {
                "ref": "E01",
                "source": "Nomination SOP",
                "document_id": "int-sop-sr-nom-01",
                "date": "2025-04-10",
                "status": "active",
                "text": "Submit Form DA1 for registration, DA2 for cancellation, DA3 for variation.",
            }
        ],
        # Optional non-prescriptive quality example (same exemplar across matched arms):
        "exemplar": "DA1 registers, DA3 varies, DA2 cancels; same-working-day turnaround.",
    },
    # ... 5 to 10+ items ...
]

result = grade_answers(
    items,
    batch_size=8,                            # recommended 5-10 answers per Hydrogen call
    max_workers=2,
    receipts_dir=Path("C:/Users/devan/lsr_atlas_data/grade_receipts/run1"),
)
print(result["summary"])
for g in result["grades"]:
    print(g["id"], g["score"], g["citations_check_out"], g["unsupported_claims"], g["reason"])
```

Drop-in E2E-0 stage grading (`result.json` + `judge-items.json` -> `graded.json`):

```python
graded = grade_e2e_stage(Path("C:/Users/devan/lsr_atlas_data/e2e0/my_run/stage0"), batch_size=8)
```

### CLI

```powershell
# Run the built-in 3-good / 3-bad live Hydrogen smoke test
python experiments/atlas_lane/atlas/grade.py smoke --out C:/Users/devan/lsr_atlas_data/atlas_grade_smoke/out.json

# Grade a JSON or JSONL batch of candidate answers
python experiments/atlas_lane/atlas/grade.py grade answers.jsonl --out graded.json --batch-size 8 --workers 2

# Grade an E2E-0 stage directory in place
python experiments/atlas_lane/atlas/grade.py e2e-stage C:/Users/devan/lsr_atlas_data/e2e0/my_run/stage0

# Run offline unit tests (add --live to run live Hydrogen smoke)
python experiments/atlas_lane/atlas/test_grade_smoke.py
python experiments/atlas_lane/atlas/test_grade_smoke.py --live
```

## Output Schema

Each entry in `result["grades"]` (returned in the caller's original input order) contains:

| Field | Type | Meaning |
|---|---|---|
| `blind_key` | `str` | Fresh random opaque key (`g<12 hex>`) sent to Hydrogen |
| `score` | `int` (0–10) | Overall reference-free expert score |
| `grounded` | `int` (0–10) | Factual grounding & scope/edition accuracy against citations/evidence |
| `reasonable` | `int` (0–10) | Logical coherence, responsiveness, and valid reasoning |
| `expert_quality` | `int` (0–10) | Specialist clarity, completeness of obligations, caveat/gap hygiene |
| `citations_check_out` | `bool` | Whether cited handles exist and their excerpts actually support the claims |
| `complete` | `bool` | Core obligations answered (or warranted scoped abstention) with zero material unsupported claims |
| `unsupported_claims` | `list[str]` | Specific fabricated, contradicted, wrong-edition, or unverified claims (`[]` if clean) |
| `reason` | `str` | 1–2 concise sentences explaining the verdict |
| `traces_stripped` | `bool` | Whether harness/tool trace artifacts were scrubbed from `answer` before judging |
| `had_exemplar` | `bool` | Whether a non-prescriptive quality exemplar was attached |

Caller identifiers (`id`, `task_id`, `key`, `arm`, `panel`) are held strictly host-side and reattached **only after grading**. `result["summary"]` provides overall and per-arm aggregates (`mean_score`, `mean_grounded`, `mean_reasonable`, `mean_expert_quality`, `citations_ok_rate`, `complete_rate`, `flagged_unsupported_rate`). `grade_e2e_stage` additionally attaches `correctness` (`= reasonable`) and `usefulness` (`= expert_quality`) on each episode's `row["grade"]` for drop-in E2E-0 compatibility.

## Design Guarantees

1. **Engine & Windows-safe batching:** Calls `agy --dangerously-skip-permissions --model gemini-4-hydrogen-medium --disable-slash-commands --output-format json -p <prompt>` in batches of 5–10 (default 8) from an isolated empty temp directory. When a batch exceeds Windows CreateProcess's command-line ceiling (54 KB UTF-16-LE threshold or `WinError 206`/`E2BIG`), or when `transport="stream_json"` / `require_step_telemetry=True` is requested, it switches transparently to `agy --input-format stream-json --output-format stream-json` over stdin.
2. **Blindness & trace stripping:** Generates fresh opaque keys, allows only blind-safe fields (`key`, `question`, `answer`, allowlisted `citations`, allowlisted `source_evidence`, optional `rubric`, optional `quality_exemplar`), rejects structured metadata inside scalar citation fields, scrubs tool/thinking/atlas/arm trace blocks and lines from `answer`, shuffles presentation order, and spreads answers sharing the same question across distinct batches when multiple batches exist.
3. **Cross-task evidence compatibility:** Preserves E2E-0 Stage 0 (`need`, `sufficient_alternatives`, `unresolved`), Stage 1 RFC (`source_id`, `verified_paragraphs`, `unavailable`), ICICI (`group`, `mode`, `document_count`, `source_samples`, `scope`), and `tasks/irys` evidence shapes while stripping internal offsets, rows, hashes, and arm labels.
4. **Exemplars (non-prescriptive):** Wraps any supplied gold standard in an explicit `"EXEMPLAR ONLY (NOT AN ANSWER KEY)"` envelope, verifies raw-text SHA-256 digests when supplied, rejects malformed digests, and enforces identical exemplar presence/content across matched arms on the same question.
5. **Parse/schema validation & retries:** Rejects duplicate JSON object keys, non-integer scores (including floats like `8.0` and bools), key mismatches, non-single-turn replies, and observed tool steps. Retries up to `max_retries` (default 3) using fixed, static error categories (never reflecting untrusted response text into retry instructions), and optionally bisects a persistently failing multi-item batch (`split_on_failure=True`).

## Limits

- **No heavy qualification gate:** Per owner instructions, reasonable-looking grades are sufficient; there is no multi-pass calibration gate or secondary judge audit.
- **Step telemetry on `argv` vs `stream_json`:** Single-shot `agy -p ... --output-format json` reports `num_turns` (enforced `== 1`) but does not emit per-step events (`tool_steps=None`, `step_telemetry_verified=False`). Pass `require_step_telemetry=True` (or `transport="stream_json"`) when verifiable zero-tool `step_update` telemetry is required.
- **Headless CLI permissions flag:** Empirically, omitting `--dangerously-skip-permissions` hangs `agy` in headless mode. Isolation is therefore enforced via an empty temp working directory (no repo files or `AGENTS.md`), explicit no-tool rubric rules, single-turn enforcement, and optional `stream_json` step auditing.
- **No `confirm`/`holdout`/`sealed` access:** All file-I/O paths reject forbidden/private components, symlinks, Windows junctions, and `output_name` directory traversal.
