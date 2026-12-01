# Atlas lane hygiene pass (2026-12-01, about 07:10 UTC)

Scope: `experiments/atlas_lane/` only. The lane holds 1.4 MB and about 90 files. Ownership was checked against `moonshot-sutra/astra/delegation/lsr_*/status`. Authorship was checked with `git log`.

At the time of the pass these tasks were RUNNING: lsr_atlas_reader (`reader/`), lsr_reader_wsp (`reader/wsp/`), lsr_probe_ops (`probes/ops/`), lsr_probe_extract_decide (`probes/extract_decide/`) and lsr_sentinel (`sentinel/`). lsr_probe_space had just finished. lsr_bench and lsr_build had STOPPED.

## Applied (safe)

1. **Removed the empty `system/` directory.** lsr_build created it and was stopped before writing anything. It held no files, so git saw no change.
2. **Added `experiments/atlas_lane/.gitignore`.** It covers data and index formats that the root `.gitignore` misses: pkl, parquet, arrow, feather, h5, bin, faiss, index, hnsw, mmap, onnx and archives, plus `logs/`. No existing lane file matches these patterns, so nothing that is currently visible becomes hidden.
3. **Added `README.md`,** the canonical lane index.

## Not touched, by rule

- **`bench/`:** do not delete it. The lsr_bench task that started it has stopped, but its loaders are live shared code. `probes/space`, `probes/ops`, `probes/extract_decide` and `reader/smoke.py` import them. `loaders.py` and `schema.py` contain about 100 lines of uncommitted edits from the running probes (turn spans, `loong(select, limit, question_only)` and persona selection). Commit them with the probe outputs. The coordinator should commit bench and the probes together, or the committed probes will not run.
- **Peer work:** `probes/low_rank_operator_and_stopping/` and `GLINER_NATIVE_INGESTION_REVIEW.md` were authored by dl1683 and are left as they are.
- **RUNNING folders:** `reader/`, `probes/ops/`, `probes/extract_decide/` and `sentinel/`.

## Proposed, for the coordinator after the owning tasks finish

| # | Item | Proposal | Why |
|---|---|---|---|
| 1 | `reader/wsp.py`, `reader/WSP_PROTOCOL.md` | Leave them where they are | They were last written at 02:05, before lsr_reader_wsp started at 02:06:44, so the main lsr_atlas_reader task wrote them. That makes them part of its folder, not a WSP-task boundary violation. The WSP task's own output goes to `reader/wsp/` |
| 2 | `probes/extract_decide/FREEZE_V1.json` | Keep | REPORT.md cites it as the pre-score freeze for the standalone dense P8 reference. It is provenance, not a duplicate |
| 3 | Per-probe loader helpers (`ops_probe.py::load_corpus`/`load_enc`, `space/encode.py::load`, `space/score.py::load`, `extract_decide/common.py::load`) | Leave them for now; when D3 starts, consolidate only the encoding-cache readers into `bench/` | These functions load cached encodings and panels; they do not reparse the corpora. Corpus parsing already goes through `bench/loaders.py` everywhere (only `build_panels.py` reads facts.yaml directly, through `yaml_file`). The overlap is small, and merging it now would edit RUNNING folders |
| 4 | `probes/ops/results/*.json` (about 300 KB) and `reader/SMOKE.json` (107 KB) | Keep in git | They are small, and reports cite them. Per-task bulk is already in `lsr_atlas_data` |
| 5 | `__pycache__/` and `probes/ops/logs/` | Nothing to do | Both are already ignored |
| 6 | `PLAN.md` | Add a one-line note at the top: "sequencing superseded by DESIGN_PROGRAM.md" | Its "build end to end first" order conflicts with the live design-first program |
| 7 | `reviews/` (empty) | Keep it as the D4 review destination, or remove it if D4 writes elsewhere | Git does not track empty directories, so it costs nothing |
| 8 | `design/` | Created by D3 | The sentinel prompt already reads `A/design` |

## Large-artifact check

No file in the lane exceeds 110 KB. The largest are `reader/SMOKE.json` (107 KB), `derivations/DERIVE_agy_v2.md` (83 KB) and `derivations/DERIVE_agy.md` (71 KB). Encodings, the Laya checkpoint and the per-task probe data are already in `C:/Users/devan/lsr_atlas_data/`: `enc/`, `hf/`, `probes/`, `ops/` and `reader/`. Nothing needs to move.

## .gitignore check

The root file ignores `__pycache__`, `*.py[cod]`, `*.log`, `*.pt/.pth/.ckpt/.safetensors/.gguf`, `*.npy/.npz`, `*.sqlite*`, `*.db`, `models/`, `checkpoints/`, `experiments/results/` and all dotfiles except `.gitignore`. The gaps it left (pickle, parquet, arrow, faiss and similar index files, bin, onnx and archives) are now covered at lane level. JSON and JSONL are deliberately left trackable, because the reports cite small result JSON files.
