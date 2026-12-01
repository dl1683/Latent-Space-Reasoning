# Atlas Interpretation Layer (`A/atlas/interpret/`)

## Result First (Phase A, Zero SGD — 20 Tasks Across Stage 0, RFC, ICICI)

> **Status:** `[PHASE-A-PENDING: populate final 5-arm blind Hydrogen grades, latencies, VRAM, and mechanical grounding table immediately after local_gpu.py + benchmark.py grade complete.]`

Full evidence, per-stage breakdown, latency/VRAM accounting, mechanical grounding audit, verbatim side-by-side maps, and honest limits are in [REPORT.md](REPORT.md). The gated Phase B distillation plan (plan only — zero SGD executed) is in [TRAIN_PLAN.md](TRAIN_PLAN.md).

---

## What This Package Does

`A/atlas/interpret/` turns strictly latent-derived region records from `A/atlas/` (`MultiOrientationMap` / `Atlas` for the 3–4 phrasings of one task, with **`bytes_read_from_text == 0`**) into **ONE clean, short natural-language orientation map (`<= 300 words`)** so the downstream search harness knows what the corpus contains and what to search for next without displacing its search/evidence budget.

Every orientation map follows a fixed 5-block contract:
1. **`Coverage:`** what the top latent regions contain bearing on the task (topics, approximate counts, alignment strength);
2. **`Organisation & Status:`** issuers, document families, editions, date spans, active vs superseded vs withdrawn status, explicit authority/supersession witnesses, and every withdrawn-at-pin doc ID;
3. **`Corpus Terms:`** corpus-native terms, document codes, issuers, and ref numbers from surfaced envelopes (replacing outside jargon);
4. **`Where to Look:`** 2–4 crisp verbatim pointers (`doc_id@start-end`, character-for-character from the bundle) with authority witnesses first and adjacent centroid-neighbour regions;
5. **`Gaps (Hedged):`** what was **"not found in the top regions"** with calibrated confidence, never claiming corpus-wide absence or fabricating an unretrieved successor.

---

## Architecture & Invariants

| Module | Role |
|---|---|
| [records.py](records.py) | `RegionEvidenceBundle`, `extract_bundle_from_atlas`, `extract_bundle_from_multi`, `extract_bundle_from_single`. Enforces explicit `bytes_read_from_text == 0` on aggregate + all constituent maps, exact `(corpus_id, pin, generation)` match for centroid-neighbour title enrichment, recursive typed allowlist sanitization, and compact deduplicated `to_llm_payload()`. |
| [prompts.py](prompts.py) | Fixed system + user prompt templates (`build_interpret_messages`, `build_interpret_flat_prompt`) with prompt-injection data isolation and strict `<= 300`-word / 5-section / verbatim-pointer / hedged-gap rules. |
| [render.py](render.py) | `deterministic_interpret` (zero-LLM control), `clean_model_output` (strips `<think>` blocks and markdown code fences), and `audit_map` (mechanical grounding audit: word count, section order, verbatim pointer check against visible `valid_pointers`, token-boundary withdrawn/witness coverage, negated-absence-aware hedging check, internal jargon / garbled-label / double-negative checks). |
| [backends.py](backends.py) | `DeterministicInterpreter`, `AgyInterpreter` (`hydrogen` = `gemini-4-hydrogen-medium`, `neon` = `gemini-4-neon-low`, verified via `agy --output-format stream-json` with zero tool steps), `LocalQwenInterpreter` (`qwen3_1.7b` bf16 / `qwen3_4b` 4-bit NF4, `enable_thinking=False`, queue + `gpu_guard` enforcement on CUDA, refuses silent prompt truncation), and `make_summarizer()` drop-in hook for `Atlas.map_many()`. |
| [local_gpu.py](local_gpu.py) | `gpu_queue.py` (`main` worker) runner with single-read verified `FREEZE.json` + `bundles.json` hashing, RAM admission preflight, per-arm `gpu_guard` scopes (`<= 6.0 GB` eval VRAM), and `thermal_pace(target_c=82)` after load/warmup, every 4 tasks, and in `finally`. |
| [grade_maps.py](grade_maps.py) | Strictly blind Hydrogen map grader (`clean`, `accurate`, `useful`, `overall` 0–10 integers): `secrets`-generated opaque keys, arm/model leak rejection, strictly distinct `task_id` per batch (no cross-arm anchoring), strict single-object exact-key JSON parser, rubric-cap consistency audit, and bisection fallback. |
| [benchmark.py](benchmark.py) | Canonical 20-task Phase-A runner (`prepare`, `run-cloud`, `grade`) spanning Stage 0 (5 tasks), RFC lifecycle G0/hist-G0/G2-role/G4/G5 (5 tasks), and ICICI (10 tasks). |
| [test_interpret.py](test_interpret.py) | Unit and synthetic-Atlas integration tests (0 GPU, 0 network). |
| [FREEZE.json](FREEZE.json) | SHA-256 frozen manifest of the 20-task Phase-A protocol, source scripts, and `bundles.json`. |

---

## Quick Start & Drop-In Integration with `A/atlas/`

### 1. Drop-In `summarizer` Hook for Iteration-2 Harness (`A/e2e0/ITER2_PROTOCOL.md`) & `A/atlas/learn/` WSP Composing
```python
from experiments.atlas_lane.atlas import Atlas
from experiments.atlas_lane.atlas.interpret import (
    extract_bundle_from_multi,
    interpret_bundle,
    make_summarizer,
)
from experiments.atlas_lane.atlas.learn.apply import MapImprover

atlas = Atlas.open("C:/Users/devan/lsr_atlas_data/atlas_v1/icici_full")

# Option A: Direct callable summarizer hook for Atlas.map_many (ITER2_PROTOCOL.md interface)
multi = atlas.map_many(phrasings, summarizer=make_summarizer("deterministic"))
# Or cloud / local GPU backends:
# multi = atlas.map_many(phrasings, summarizer=make_summarizer("hydrogen", fallback_on_error=True))
# multi = atlas.map_many(phrasings, summarizer=make_summarizer("qwen3_4b"))

# Option B: Compose with A/atlas/learn/ Arm-1 WSP region & corpus-term scorer (0 SGD, 2-33 ms)
improver = MapImprover.from_config("experiments/atlas_lane/atlas/learn/map_config.json")
raw_multi = atlas.map_many(phrasings, k_regions=16, summarizer="none")
improved_multi = improver.improve_multi(atlas, raw_multi, task=question, k_regions=6, max_terms=8)
bundle = extract_bundle_from_multi(improved_multi, task=question, atlas=atlas, max_regions=5)
bundle = improver.improve_bundle(atlas, bundle, multi=improved_multi, max_terms=8)
result = interpret_bundle(bundle, backend="neon")
print(result.map_text)  # Clean <=300-word orientation map
```

### 2. Direct Bundle Extraction & Interpretation
```python
from experiments.atlas_lane.atlas.interpret import (
    extract_bundle_from_atlas,
    interpret_bundle,
    audit_map,
)

bundle = extract_bundle_from_atlas(atlas, phrasings, task=question, k_regions=4, max_representatives=3)
assert bundle.bytes_read_from_text == 0

result = interpret_bundle(bundle, backend="neon")
print(result.map_text)
print(result.audit)
```

### 3. Reproducing Phase A & Tests
```powershell
# Unit + synthetic Atlas tests (0 GPU, ~2s)
astra\tools\venv_triton\Scripts\python.exe -B -u "C:\Users\devan\Projects\Latent-Space-Reasoning-rr\experiments\atlas_lane\atlas\interpret\test_interpret.py"

# Regression check on A/atlas/
astra\tools\venv_triton\Scripts\python.exe -B -u "C:\Users\devan\Projects\Latent-Space-Reasoning-rr\experiments\atlas_lane\atlas\test_atlas.py"

# Phase A CLI (prepare -> run-cloud -> gpu_queue local_gpu.py -> grade)
astra\tools\venv_triton\Scripts\python.exe -B -u "...\atlas\interpret\benchmark.py" prepare
astra\tools\venv_triton\Scripts\python.exe -B -u "...\atlas\interpret\benchmark.py" run-cloud --arms deterministic hydrogen neon --workers 2
# (local_gpu.py is launched strictly via astra/lm/baseline/queue.txt on main worker)
astra\tools\venv_triton\Scripts\python.exe -B -u "...\atlas\interpret\benchmark.py" grade --arms deterministic hydrogen neon qwen3_1.7b qwen3_4b --batch-size 5 --workers 2
```

Large intermediate bundles, per-arm runs, and grading receipts live outside git under `C:/Users/devan/lsr_atlas_data/atlas_interpret_v1/`.
