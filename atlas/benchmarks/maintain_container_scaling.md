# Atlas mixed-container maintenance scaling screen

Run on `research-review`, based on `aebf13cef35ef903610b96627d67c7d7d960581b`, on 2026-12-16. The measurements include the local manifest-backed SHA streaming change described below. The reproducible runner is [maintain_container_scaling.py](maintain_container_scaling.py).

## Method

- One fresh index per corpus size: 50, 250, and 1,000 files, evenly distributed across generated `.py`, `.md`, `.pdf`, and `.docx` fixtures.
- Use the non-neural `hashing` encoder, one CPU thread, `--containers`, and the current `python -m atlas.cli maintain <corpus> --index <index>` interface. `maintain` performs the sync; this CLI has no separate `--sync` option.
- For an existing index, derive safe skip digests from the pinned source census and stream-hash matching files before `Atlas.load`; retain their IDs in the live-source set. Container skips require the active extractor spec to match. Disable skipping when container policy changes or salient state needs the source bytes.
- Time fresh-index build, a no-op sync, then a one-file PDF edit, DOCX add, and `.py` withdrawal, each followed by `maintain`. Record index bytes after the three changes. The no-op must report all original files as streamed unchanged and leave the index untouched.
- Measure warm in-process `Atlas.orient()` on one loaded snapshot after five warmups; 25 calls per size. Load and CLI process startup are excluded.
- After each change, compare the active source and pointer set with the expected corpus state. Confirm pre-edit PDF units are inactive, removed-source pointers/census entries are absent, and cryptographically re-verify the active spans for the edited PDF and added DOCX.

## Results

Single run per size; times are wall-clock seconds unless marked milliseconds. Container counts are included in total file counts.

| Initial files | Fresh build (s) | No-op sync (s) | PDF edit sync (s) | DOCX add sync (s) | `.py` withdraw sync (s) | Index bytes after changes | Warm orient median / p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 1.001 | 0.333 | 0.407 | 0.420 | 0.380 | 1,905,808 | 3.834 / 4.259 |
| 250 | 3.132 | 0.407 | 0.566 | 0.612 | 0.594 | 7,725,417 | 6.976 / 7.953 |
| 1,000 | 10.874 | 0.826 | 1.033 | 1.007 | 0.981 | 27,082,157 | 7.164 / 8.235 |

All original sources were reported `sources_unchanged` on the no-op sync (50/50, 250/250, 1,000/1,000); the index was not rewritten. The three mutation checks passed at every size. At 1,000 files the post-change snapshot held 1,000 active sources and 1,750 active units; the edited PDF's old unit was retired, the added DOCX's current derived spans verified, and the withdrawn `.py` source was absent.

## Limits and interpretation

These deterministic synthetic fixtures measure container extraction, indexing, persistence, scanning, and in-memory orientation overhead. They do **not** measure semantic retrieval or answer quality: no neural encoder or reader was loaded. This is one run per size on one Windows 11 host (Python 3.13.14, 24 logical CPUs) with the CPU thread limit set to one; OS file-cache state was not controlled. Treat the numbers as an initial engineering baseline, not a general performance claim. No controlled before/after speed claim is made. The warm `orient()` numbers exclude snapshot load and subprocess startup. The index sizes include manifests and persisted index files, not the source corpus. Peak resident memory was not measured; the unchanged counts confirm the streaming path was exercised, but do not quantify its RAM savings.

Reproduce from the repository root with an explicit fresh or empty private work directory:

```powershell
python -m atlas.benchmarks.maintain_container_scaling --work-dir data_local/_tmp/maintain_container_scaling --sizes 50 250 1000 --orient-reps 25 --warmups 5
```

If `--work-dir` is omitted, the script writes deterministic fixtures, indexes, and `results.json` under a new system temporary directory. It requires the repository's normal NumPy/SciPy dependencies and PyMuPDF for PDF extraction.
