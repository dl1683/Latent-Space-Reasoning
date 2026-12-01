# Stage-2 `ant-irys` Expert Task Set

Pinned, SHA-256-verified Stage-2 end-to-end task set built from the owner's `ant-irys` golden evaluation banks across **6 corpora** (`datadog`, `servicenow`, `gemini-cli`, `latent-space`, `mapu`, `animations`).

## Measured Build & Verification Summary

- **Corpora:** `6` (`1,337` admissible documents; `61` OCR-recovered PDFs; `27,214` PDF pages across the 3 PDF corpora; `1,668,367,653` raw source bytes [`1.67 GB`]; `83,448,824` extracted text characters).
- **Tasks:** `126` admitted tasks (`449` evidence groups: `340` public `all`, `30` public `any`, `79` private local-only), `3` excluded tasks (`latent-space/q7`, `latent-space/q17`, `latent-space/q24`), and `21` reserve questions across the `150` source question-bank items (`25` per corpus).
- **Subsets:** `smoke_manifest` (`29` admitted tasks from `ant-irys/results/smoke_v3/ad_hoc/manifest.json`, SHA-256 `7aa585dd78a6...fbd51`, minus excluded `latent-space/q24`) and `balanced30` (`30` admitted tasks, `5` per corpus, deterministically substituting `latent-space/q12` for excluded `latent-space/q24`).
- **Build & verification cost:** `0` GPU seconds, `0` training tokens. Full cold staging (`tasks.py stage --workers 4`) completed in `1,434.9 s` on 4 CPU workers (`RapidOCR` single-threaded ONNX Runtime per worker). `tasks.py verify` passes `6/6 ok: true` in `~9 s`; `test_tasks.py` passes `22/22` live + synthetic tests in `~42–46 s`.
- **Storage split:** Git holds ONLY paths, counts, rubrics, and SHA-256 pins (`manifest.json` + 5 public `pins/*.json`; **no** `pins/animations.json`). Extracted text (`documents.jsonl`), local `file_manifest.json`, private `task_evidence.json`, and `_ocr_cache/` live outside git under immutable content-addressed generations in `C:/Users/devan/lsr_atlas_data/tasks/irys/`.

## Corpora, Sizes, Licences & Pins

| Source | `corpus_id` | Docs (OCR) | PDF Pages | Raw Size | Extracted Chars | Tasks (Adm / Excl / Res) | Evidence Groups | Gold Exemplar | Verified Licence | `external_judge_ok` | `publish_file_list_in_git` | `snapshot_sha256` / `staged_generation` |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| `datadog` | `irys/datadog` | 429 (0) | 6,202 | 230.4 MB | 17,807,925 | 20 / 0 / 5 | 71 (59 all, 12 any) | None | Public SEC EDGAR & Datadog IR | `True` | `True` | `a872cf5c6771` / `b4972e755297` |
| `servicenow` | `irys/servicenow` | 426 (35) | 16,470 | 992.0 MB | 57,435,368 | 21 / 0 / 4 | 142 (124 all, 18 any) | None | Public SEC EDGAR & ServiceNow IR | `True` | `True` | `9c8d3a790448` / `ecf885b5a5b8` |
| `gemini-cli` | `irys/gemini-cli` | 11 (0) | — | 106.5 KB | 106,427 | 24 / 0 / 1 | 50 (50 all) | Yes (25 secs, `8733a575`) | Apache-2.0 (`google-gemini/gemini-cli`) | `False` | `True` | `356ed344cb78` / `13d736990200` |
| `latent-space` | `irys/latent-space` | 7 (0) | — | 300.4 KB | 300,398 | 16 / 3 / 6 | 39 (39 all) | Yes (25 secs, `af5b68e8`) | MIT (`dl1683/Latent-Space-Reasoning`) | `False` | `True` | `43b3aca7869b` / `1bb241e2b1d8` |
| `mapu` | `irys/mapu` | 10 (0) | — | 172.0 KB | 172,008 | 22 / 0 / 3 | 68 (68 all) | Yes (25 secs, `6bf61ab7`) | AGPL-3.0-only (`dl1683/MapU`) | `False` | `True` | `c901db0b2d38` / `41a107647bfb` |
| `animations` | `irys/animations` | 454 (26) | 4,542 | 445.3 MB | 7,626,698 | 23 / 0 / 2 | 79 (private local) | None | All rights reserved (private owner archive) | `False` | `False` | `2e231f61be47` / `e85d0345d1f4` |
| **Total** | **6 corpora** | **1,337 (61)** | **27,214** | **1,668.4 MB** | **83,448,824** | **126 / 3 / 21** | **449** | **3 repo banks** | — | **2 True / 4 False** | **5 True / 1 False** | — |

### Task-Type & Difficulty Mix (126 Admitted Tasks)

- **Types:** `extraction` (39), `cross-document` (25), `cross-domain` (19), `analysis` (17), `gap-identification` (13), `recommendation` (13).
- **Difficulties:** `standard` (39), `analytical` (52), `expert` (35).

## Exclusions, Privacy & Licence Separation

- **`latent-space` path guard:** `1` file matching the forbidden holdout/sealed/confirm path filter is excluded wholesale (never opened or named in git), along with the `3` tasks requiring it (`latent-space/q7`, `latent-space/q17`, `latent-space/q24`). `balanced30` deterministically replaces `latent-space/q24` with `latent-space/q12`.
- **`datadog` temp lock:** `1` Office temporary lock file is excluded.
- **`animations` private archive (`publish_file_list_in_git=False`, `external_judge_ok=False`):** Private owner-authored essays and unpublished drafts (`1` excluded file under `forbidden_or_temp_or_link`). No `pins/animations.json` is written; neither PDF filenames, document text, question text, evidence labels, nor free-text cross-domain angles are written to git. Git records only `snapshot_sha256`, `file_manifest_sha256`, `task_evidence_sha256`, `staged_generation`, numeric `question_id`, and enum metadata. **Must use local writer and local judge transports only.**
- **Repo snapshots (`gemini-cli`, `latent-space`, `mapu`):** Curated `ant-irys/results/ad_hoc_repo_eval/tasks/*/source_documents/` snapshots are referenced strictly by path and SHA-256 (never copied into git, preserving clean `AGPL-3.0-only` separation for `mapu`). All three use the conservative `external_judge_ok=False` policy (matching `A/bench/loaders.py`, as `.txt` wrappers also contain a local `SOURCE_PATH` header).
- **Public filings (`datadog`, `servicenow`):** Public SEC EDGAR filings (validated against `filings/index.csv` accession, filing date, and exact `sec/<form>/<file>` directory) and public IR documents; `external_judge_ok=True` (eligible for external Antigravity Hydrogen `gemini-4-hydrogen-medium` and Claude claim adjudication).

## Per-Page PDF OCR Recovery

A full audit across all `1,309` PDFs found `0` image-dominated pages in `datadog`, `35` PDFs requiring per-page OCR in `servicenow` (`511` empty+image pages and `15` low-text `<40`-char pages with `>=25%` image area—recovering the 204-page `servicenow-financial-analyst-day-2025.pdf` required by `q6, q12, q13, q14, q19, q22`, 2019–2024 Financial Analyst Day decks, 2016–2019 Annual Reports, and the 172-page `Q1-2018-10-Q.pdf`), and `26` PDFs requiring per-page OCR in `animations`.

`tasks.py` runs `rapidocr_onnxruntime` at `100 DPI` per affected page while wrapping `SessionOptions` to force `intra_op_num_threads=1`, `inter_op_num_threads=1`, `ORT_SEQUENTIAL` inside each worker (preventing ONNX Runtime from spawning 24 threads × 4 workers = 96 threads). Warm OCR cache entries under `_ocr_cache/` are trusted ONLY when their assembled text digest matches a verified prior manifest pin (`prior_ocr_digests`), preventing unpinned cache poisoning.

## Reference-Free Grading & Antigravity Hydrogen Integration

Following the owner's reference-free principle:

1. **No answer-key matching:** Answers need not match any reference wording, ordering, or conclusion. Graders evaluate groundedness in reopened citations, exactness on corpus-committed facts (figures, dates, units, identifiers, formulas, flags, scope/edition boundaries), obligation coverage, expert usefulness, and epistemic hygiene (penalizing false closure; crediting warranted abstention when decisive evidence is marked `unresolved`).
2. **Non-prescriptive exemplars (`gold_standard.md`):** Available for `gemini-cli`, `latent-space`, and `mapu` (`25` sections each). Exposed strictly with `mode="exemplar_only"`, `non_prescriptive=True`, and `EXEMPLAR_DISCLAIMER`, cryptographically bound to `(task_id, corpus_snapshot_sha256, staged_generation, section, sha256)`. Exemplar text is **never** included in blind writer specs (`to_e2e_agent_spec`), blind claim cases (`to_e2e_claim_case`), or blind Hydrogen items (`to_hydrogen_item`).
3. **Antigravity Hydrogen (`gemini-4-hydrogen-medium`) guard:** `rubrics.grade_hydrogen_guarded` enforces canonical source-derived `external_judge_ok` (never trusting caller-escalated flags), screens all outbound text for `KEY_MATERIAL`, reconstructs nested `citations` and `packet` structures from strict typed allowlists, progressively compacts `source_evidence` (keeping **all 126 tasks** below `58,000` UTF-16 bytes in `A/e2e0/hydrogen.command([item])`—worst case `49,448` bytes on 40-group `servicenow/q21`, and `48,552` bytes with 4,000-char answer + 2,000-char citations on `servicenow/q14`), splits multi-item calls into Windows `CreateProcess`-safe batches via `hydrogen_batches`, enforces the citation-free cap (`grounded <= 3` unless **every** need is `unresolved`) and `false_closure` cap (`grounded <= 4`), and writes `validated_grades.json`.
4. **Claim adjudication compatibility:** `to_e2e_claim_case`, `score_claims_guarded`, and `enforce_claim_adjudication` match `A/e2e0/e2e_grade.py`'s `prepare_item` / `score_claims` interface, keeping `dimension_scores["expert_reasoning_and_usefulness"] = None` when the claim-only schema does not score usefulness directly.

## Python Interface

`tasks.py` re-exports the exact `A/bench/schema.py` classes (`Corpus`, `Document`, `Evidence`, `Task`, `Unit`, `evidence_units`) with identity preserved (`is`) across bare (`schema`) and qualified (`bench.schema`) import orders.

```python
import sys
from pathlib import Path

sys.path.insert(0, "experiments/atlas_lane/tasks/irys")
import tasks

# 1. Load pinned staged corpora (fast; SHA-256 verified against manifest & pins)
corpus = tasks.load_corpus("servicenow", subset="balanced30")  # bench.schema.Corpus
all_corpora = tasks.load_all(subset="smoke_manifest")          # dict[str, Corpus]
task = tasks.load_task("datadog/qddog-q001")                   # bench.schema.Task
units = list(tasks.iter_units(corpus))                         # bench.schema.Unit

# 2. Verify all 6 pinned corpora (manifest, pins, staged cache, live files, gold standards)
report = tasks.verify_all()

# 3. Blind writer export vs grader export (enforces source transport privacy)
agent_spec = tasks.to_e2e_agent_spec(corpus, external_transport=True)
grader_spec = tasks.to_e2e_grader_spec(corpus, external_transport=True)

# 4. Optional non-prescriptive exemplar (repo sources only; never passed to Hydrogen/claim scorer)
exemplar = tasks.load_exemplar("gemini-cli/q1")

# 5. Guarded reference-free Hydrogen grading (gemini-4-hydrogen-medium)
payload = tasks.build_judge_payload(
    key="blind-001",
    task_id=task.id,
    corpus_snapshot_sha256=grader_spec["corpus_snapshot_sha256"],
    staged_generation=grader_spec["staged_generation"],
    question=task.question,
    answer=candidate_answer,
    citations=reopened_citations,
    packet=tasks.build_independent_packet(corpus, task),
    rubric=task.rubric,
    external_judge_ok=True,
    external_transport=True,
)
# Dispatch through A/e2e0/hydrogen.assess with batch budgeting, policy checks, and cap enforcement:
grades = tasks.grade_hydrogen_guarded([payload], Path("out_dir"), assess_fn=hydrogen.assess, external_transport=True)
```

### CLI Commands

```powershell
# Re-stage all 6 corpora (or a subset via --sources datadog servicenow) into lsr_atlas_data
python -B experiments/atlas_lane/tasks/irys/tasks.py stage --workers 4

# Verify manifest, pins, staged caches, live files, and gold standards
python -B experiments/atlas_lane/tasks/irys/tasks.py verify

# Print compact JSON summary of counts and pins
python -B experiments/atlas_lane/tasks/irys/tasks.py summary

# Run full 22-test live + synthetic security/contract suite
python -B experiments/atlas_lane/tasks/irys/test_tasks.py
```

## Provenance & Independent Reviews

- **Upstream state consumed:** `origin/research-review` at `bfddfa1f` (*Diagnose the first atlas end-to-end iteration and set the inputs for the second*), GitHub issue `#6` (latest 15 comments), sibling task adapters (`tasks/code`, `tasks/icici`, `tasks/dolphin`), and curated blackboard `42f4aec6`.
- **Adversarial review rounds:** Three independent read-only Codex CLI (`gpt-6.2-sol`, high reasoning) reviews (`C:/Users/devan/lsr_atlas_data/tasks/irys/review/codex_review_r1.md`, `codex_review_r2.md`, `codex_review_r3.md`) drove hardening across path/junction/device-alias validation, OCR cache pin binding, SEC accession/date/directory validation, source-derived external transport policy, recursive `KEY_MATERIAL` screening, typed allowlists for nested citations/packets, Hydrogen UTF-16 compaction and multi-item batch splitting, canonical `bench.schema` import identity, and partial-manifest verification.

## Honest Limits

1. **Task set, not a capability result:** No live harness or atlas answers have been generated or graded against these 126 Stage-2 tasks yet.
2. **External `A/e2e0/` modules are read-only here:** `A/e2e0/hydrogen.py` and `A/e2e0/e2e_grade.py` belong to parallel workstreams and were not modified. Calling them directly on raw dicts bypasses Stage-2 source-privacy and batch-budget guards; Stage-2 runners must route grading through `tasks.grade_hydrogen_guarded` / `tasks.score_claims_guarded` (or add native `external_judge_ok` checks inside `A/e2e0/`).
3. **Windows Python pathname TOCTOU boundary:** Python on Windows does not expose POSIX `openat(dir_fd, ..., O_NOFOLLOW)` / `renameat` directory-handle primitives. `tasks.py` combines ancestor link/junction walks, `lstat`/`fstat` `(st_ino, st_dev)` parity checks, and atomic `os.replace`, which catches static symlinks/junctions and tampering but cannot close an OS-level race where a concurrent local process swaps a parent directory between check and open.
4. **Per-page OCR heuristic:** RapidOCR runs on empty pages with images and low-text pages (`<40` native chars and `>=25%` image area). Slide pages with `>=40` native characters plus unextracted chart/diagram text are not OCR'd.
5. **Broad thematic IR groups (`mode="any"`):** Exact SEC filings and curated repo snapshots use `mode="all"`, while `30` broad thematic IR bundles (such as multi-release AWS competency or 2026 AI partnership buckets) retain `mode="any"` matching `ant-irys`'s `task.json` descriptions; stricter per-announcement recall would require splitting individual press releases in a future manifest version.
6. **Document-level evidence & prefix packets:** Evidence pins are document-level (no character spans). `build_independent_packet` opens bounded document prefixes (including every document in `mode="all"` groups and explicitly listing `omitted_document_ids` / `missing_document_ids`), rather than query-targeted span extraction.
7. **Private archive locality:** `animations` lives in the owner's local private archive and requires local staging, a local writer, and a local judge; it cannot run in remote or external-judge pipelines.
