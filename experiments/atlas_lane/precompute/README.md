# Full-Corpus Precompute (`enc_full`)

## Verdict & Headline Result

All **21 / 21** full-corpus encoder banks (`7` full corpora × `3` pinned P1/P10 encoders) are **complete, verified, and manifest-indexed** under `C:/Users/devan/lsr_atlas_data/enc_full/` with **zero SGD (`training_tokens = 0`)** and **32 / 32 `gpu_queue main` jobs exiting `rc=0`**.

- **Scale:** `52,559` documents (`296.78 MB` UTF-8 text), `5,119,974` unique evidence units, **`15,359,922` encoded unit vectors** (`258,136,543` attended tokens).
- **Storage:** `19.66 GB` of FP16 `.npy` vector arrays (`21.76 GB` total under `enc_full/`, including immutable `docs.bin`, `docs.jsonl`, `roster.jsonl`, `unit_index.npz`, `meta.json`, and queue logs).
- **Integrity:** Every vector across all 21 banks is finite and unit-normalized (BGE norms `[0.999682, 1.000320]`; Nomic norms `[0.999834, 1.000164]`), zero Nomic offset-alignment errors (`empty=0, cross_l=0, cross_r=0`) across all 7 corpora, and zero leftover `.part` / `progress.json` files.
- **P1/P10 Numerical Parity (`dolphin_alex`, 5,011 units):**
  - `bge_isolated` vs P1: `min_cos = 1.0`, `mean_cos = 1.0`, `max_abs_diff = 0.0` (bit-exact)
  - `nomic_isolated` vs P1: `min_cos = 1.0`, `mean_cos = 1.0`, `max_abs_diff = 6.1e-5` (1 FP16 ULP)
  - `nomic_late` vs P10: `min_cos = 1.0`, `mean_cos = 1.0`, `max_abs_diff = 0.0` (bit-exact)
- **Total Compute Cost:**
  - CPU staging: `115.98 s` wall across all 7 corpora (`0` GPU s).
  - GPU queue (`32` jobs, `<= 5.5 GB` VRAM cap, `thermal_pace(target_c=82)`): **`20,197.7 s` (`5.61 h`) raw queue wall / `18,877.9 s` (`5.24 h`) raw `active_gpu_s`**.
  - **Host-sleep adjustment:** subtracting the single `3,573 s` laptop sleep during `pre_04_code_lsr_nomic_iso_1` (`thermal_guard.log`: `blind 3573s`, 11:08–12:07 EST) gives **`16,624.7 s` (`4.62 h`) awake queue wall / `15,304.9 s` (`4.25 h`) awake `active_gpu_s`**, and `0` training tokens.

---

## Limits & Caveats

1. **Host sleep inflated one bank's raw timer:** `code_lsr_experiments/nomic_isolated` records `4,317.7 s` raw encode wall (`63.5 u/s`) because chunk 1 (`pre_04_code_lsr_nomic_iso_1`, 25,000 units) spanned a `3,573 s` host sleep (`3,645.7 s` logged). Actual awake encode time across the 3 chunks was `~745 s` (`~368 u/s`: chunk 2 ran `291.3 u/s`, chunk 3 ran `930.0 u/s`).
2. **Frozen git snapshots for codebases:** `code_lsr_experiments` (`HEAD=22e5e938339e`, `692` git-tracked files, 2 `sealed_*` paths excluded via `schema.allowed`) and `code_sutra_tools` (`HEAD=ec6c682844c9`, `58` git-tracked files) are immutable snapshots frozen in `docs.bin` + `roster.jsonl` so all three encoder banks share identical `roster_sha256` despite concurrent edits to `experiments/atlas_lane/`. Re-stage to refresh against a newer commit.
3. **No scoring or retrieval evaluation:** This run performs precomputation and parity/integrity checks only; downstream retrieval, atlas construction, and co-evolution benchmarks consume `MANIFEST.json` separately.
4. **Local GPU runner dependencies:** `precompute.py` calls `astra/tools/gpu_queue.py` and `thermal_guard.py` for local RTX 5090 execution; downstream readers only need `MANIFEST.json`, `vectors.npy`, `roster.jsonl`, and `docs.bin` (pure Python/NumPy, zero Sutra imports).

---

## Staged Corpora (Full, Not Dev Subsets)

All corpora were staged into `C:/Users/devan/lsr_atlas_data/enc_full/<corpus>/` with exact UTF-8 byte spans verified in `O(N)` against `docs.bin`, using `schema.allowed`/`checked` (excluding confirm/holdout/sealed paths and key material).

| Corpus | Source | Unitizer | Docs | Units | Raw Text (MB) | Stage Wall (s) | Git HEAD | `roster_sha256` (12) |
|---|---|---|---:|---:|---:|---:|---|---|
| `dolphin_alex` | `benchmarks/dolphinbench` | `turn=True` | 5,011 | 5,011 | 2.49 | 1.35 | n/a | `b66ceadf9b80` |
| `dolphin_morgan` | `benchmarks/dolphinbench` | `turn=True` | 3,400 | 3,400 | 2.39 | 0.83 | n/a | `4760fdd31cd3` |
| `dolphin_riley` | `benchmarks/dolphinbench` | `turn=True` | 5,128 | 5,128 | 2.48 | 1.46 | n/a | `9db7943d63c3` |
| `musique_dev_full` | HF `voidful/MuSiQue` dev (`2,417` rows deduped) | `turn=False` | 21,100 | 76,620 | 10.03 | 6.06 | n/a | `8f722c96ae00` |
| `code_sutra_tools` | `moonshot-sutra/astra/tools` (git-tracked) | `turn=False` | 58 | 22,999 | 1.29 | 0.41 | `ec6c682844c9` | `a322fbec66ff` |
| `code_lsr_experiments` | `Latent-Space-Reasoning-rr/experiments` (git-tracked) | `turn=False` | 692 | 274,183 | 13.34 | 4.78 | `22e5e938339e` | `5d8237e8f7a4` |
| `icici_full` | `C:/corpus-data/icici-demo` (full) | `turn=False` | 17,170 | 4,732,633 | 264.77 | 101.08 | n/a | `04b9c3e18af7` |
| **Total** | | | **52,559** | **5,119,974** | **296.78** | **115.98** | | |

---

## Pinned Encoder Settings (P1 & P10 Exact Match)

- **`bge_isolated`**: `BAAI/bge-small-en-v1.5` rev `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, `bfloat16`, `doc_prefix=""`, `query_prefix="Represent this sentence for searching relevant passages: "`, `max_length=256`, CLS pooling, L2 normalize in `fp32`, stored as `float16 (N, 384)`. Dynamic length-packed batches: `max_batch_size=256`, `max_batch_tokens=16384`.
- **`nomic_isolated`**: `nomic-ai/nomic-embed-text-v1.5` rev `e9b6763023c676ca8431644204f50c2b100d9aab` (`code_revision=7710840340a098cfb869c4f65e87cf2b1b70caca`), `bfloat16`, `doc_prefix="search_document: "`, `query_prefix="search_query: "`, `max_length=256`, masked mean pooling, L2 normalize in `fp32`, stored as `float16 (N, 768)`. Dynamic length-packed batches: `max_batch_size=256`, `max_batch_tokens=8192`.
- **`nomic_late`**: Same pinned Nomic model & prefixes, `max_positions=2048`, `usable=2042`, `halo=255` (`1/8`), `core=1532`, exact P10 `span_windows` + token-offset alignment and owning-core span mean pooling, L2 normalize in `fp32`, stored as `float16 (N, 768)`. Dynamic window batches: `max_batch_windows=32`, `max_batch_tokens=8192`.

---

## Achieved Throughput & Resource Profile (All 21 Banks)

| Corpus | Encoder | Units | Dim | Size (MB) | Encode Wall (s) | Units/s | Tokens/s | Peak Alloc / Res (GB) | Chunks | Late Windows | Array SHA-256 (12) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| `dolphin_alex` | `bge_isolated` | 5,011 | 384 | 3.85 | 2.69 | 1,863.0 | 199,067 | 0.26 / 0.54 | 1 | 0 | `9fe8c33579fc` |
| `dolphin_alex` | `nomic_isolated` | 5,011 | 768 | 7.70 | 29.85 | 167.9 | 18,599 | 1.12 / 1.38 | 1 | 0 | `11ba10db0a7d` |
| `dolphin_alex` | `nomic_late` | 5,011 | 768 | 7.70 | 44.25 | 113.2 | 12,664 | 1.14 / 5.47 | 1 | 5,011 | `cc00c6549f23` |
| `dolphin_morgan` | `bge_isolated` | 3,400 | 384 | 2.61 | 2.37 | 1,434.8 | 163,542 | 0.26 / 0.54 | 1 | 0 | `1d0684765854` |
| `dolphin_morgan` | `nomic_isolated` | 3,400 | 768 | 5.22 | 35.92 | 94.6 | 11,117 | 1.12 / 1.38 | 1 | 0 | `e1a7dece6a93` |
| `dolphin_morgan` | `nomic_late` | 3,400 | 768 | 5.22 | 86.80 | 39.2 | 6,462 | 1.14 / 3.66 | 1 | 3,410 | `cfd9dc60d9e3` |
| `dolphin_riley` | `bge_isolated` | 5,128 | 384 | 3.94 | 2.52 | 2,035.4 | 211,026 | 0.26 / 0.54 | 1 | 0 | `257529635cdd` |
| `dolphin_riley` | `nomic_isolated` | 5,128 | 768 | 7.88 | 58.66 | 87.4 | 9,409 | 1.12 / 1.38 | 1 | 0 | `bdeb73491eec` |
| `dolphin_riley` | `nomic_late` | 5,128 | 768 | 7.88 | 105.95 | 48.4 | 5,241 | 1.14 / 3.66 | 1 | 5,128 | `56ae36cb7427` |
| `musique_dev_full` | `bge_isolated` | 76,620 | 384 | 58.84 | 15.27 | 5,018.3 | 151,516 | 0.26 / 0.54 | 1 | 0 | `fd786b4ee7ef` |
| `musique_dev_full` | `nomic_isolated` | 76,620 | 768 | 117.69 | 327.48 | 234.0 | 7,999 | 1.12 / 1.39 | 1 | 0 | `d836e4aba151` |
| `musique_dev_full` | `nomic_late` | 76,620 | 768 | 117.69 | 329.46 | 232.6 | 6,953 | 1.14 / 3.67 | 2 | 21,100 | `1479c637a7a8` |
| `code_sutra_tools` | `bge_isolated` | 22,999 | 384 | 17.66 | 3.65 | 6,298.5 | 141,216 | 0.25 / 0.54 | 1 | 0 | `d70e8eced604` |
| `code_sutra_tools` | `nomic_isolated` | 22,999 | 768 | 35.33 | 64.76 | 355.2 | 9,383 | 1.12 / 1.38 | 1 | 0 | `3cd5270a196a` |
| `code_sutra_tools` | `nomic_late` | 22,999 | 768 | 35.33 | 87.03 | 264.3 | 7,216 | 1.14 / 3.67 | 1 | 341 | `698da9b41559` |
| `code_lsr_experiments` | `bge_isolated` | 274,183 | 384 | 210.57 | 42.73 | 6,415.9 | 113,169 | 0.26 / 0.54 | 1 | 0 | `84afb2b83ada` |
| `code_lsr_experiments` | `nomic_isolated` | 274,183 | 768 | 421.15 | 4,317.72* | 63.5* | 1,374* | 1.12 / 5.48 | 3 | 0 | `de23d29f0115` |
| `code_lsr_experiments` | `nomic_late` | 274,183 | 768 | 421.15 | 387.17 | 708.2 | 14,615 | 1.14 / 1.65 | 1 | 3,171 | `948a5109a762` |
| `icici_full` | `bge_isolated` | 4,732,633 | 384 | 3,634.66 | 1,012.85 | 4,672.6 | 66,580 | 0.26 / 0.44 | 2 | 0 | `0e2fb4abc9b5` |
| `icici_full` | `nomic_isolated` | 4,732,633 | 768 | 7,269.32 | 6,892.26 | 686.7 | 12,531 | 1.12 / 5.45 | 11 | 0 | `8a8c2f18f68b` |
| `icici_full` | `nomic_late` | 4,732,633 | 768 | 7,269.32 | 5,507.58 | **859.3** | 13,490 | 1.14 / 2.23 | 9 | 47,336 | `4223b4145b94` |

*\*Includes `3,573 s` laptop sleep during chunk 1 (`pre_04_code_lsr_nomic_iso_1`); awake encode wall was `~745 s` (`~368 u/s`).*

### Key Empirical Throughput Observations

1. **Dynamic exact-length batching preserves parity and speeds up encoding 1.3–3.1× vs P1:** Packing length-sorted batches to exact token budgets (`16,384` BGE / `8,192` Nomic) lifted ICICI throughput from P1's `3,513 u/s` to **`4,672.6 u/s`** on `bge_isolated` and from `220 u/s` to **`686.7 u/s`** on `nomic_isolated`, while maintaining `min_cos = 1.0` (`max_abs_diff <= 6.1e-5`).
2. **Late chunking is *faster* than isolated encoding on dense multi-unit documents:** On `icici_full` (~276 units/doc), `nomic_late` ran **1.25× faster** than `nomic_isolated` (`859.3 u/s` / `5,507.6 s` vs `686.7 u/s` / `6,892.3 s`), and on `code_lsr_experiments` (~396 units/file) `nomic_late` ran **1.9× faster** (`708.2 u/s` / `387.2 s` vs `~368 u/s` awake). Packing ~100 units into one 2048-token window eliminates per-unit `search_document: ` prefix + `[CLS]`/`[SEP]` overhead (`74.29M` attended tokens in `nomic_late` vs `86.37M` in `nomic_isolated` on ICICI). Conversely, on 1-unit-per-doc Dolphin diaries, `nomic_late` is slower because long turns are not truncated at 256 tokens.
3. **Coordinator note (`COORDINATOR_NOTE.md`) resolved:**
   - `pre_04_code_lsr_nomic_iso_1` was parked during Stage 0/1/ICICI/Iteration 2–3; its apparent `7 u/s` rate was caused by the `3,573 s` host sleep. Once full ICICI completed and the queue was idle, the remaining tail (`74,183` isolated + `274,183` late units) finished in a single `482.9 s` GPU chunk.
   - `run_encode_job` was patched to check `--max-seconds` every `8,192` units inside isolated slices and to cap late slices to `<= 250` windows. Every subsequent full chunk (`pre_06`–`pre_09`) finished cleanly in `666–689 s` wall against `--max-seconds 660`.

---

## Loading Banks Downstream

`MANIFEST.json` is the canonical index. Every bank row carries `corpus`, `encoder`, `status`, `roster_sha256`, `roster_path`, `array_path`, `array_sha256`, `array_shape`, `array_dtype`, `settings`, and `throughput`.

```python
import json, numpy as np
from pathlib import Path

manifest = json.loads(Path("experiments/atlas_lane/precompute/MANIFEST.json").read_text())
entry = next(b for b in manifest["banks"]
             if b["corpus"] == "icici_full" and b["encoder"] == "nomic_late")
vecs = np.load(entry["array_path"], mmap_mode="r")  # shape (4732633, 768), float16
# Row i of vecs aligns 1:1 with line i of entry["roster_path"] (exact UTF-8 byte spans into docs.bin).
```

## Files Written

- `experiments/atlas_lane/precompute/precompute.py` — canonical resumable staging, encoding, queueing, manifest, and parity runner.
- `experiments/atlas_lane/precompute/MANIFEST.json` — full manifest for all 7 corpora and 21 completed banks.
- `experiments/atlas_lane/precompute/README.md` — this summary.
- `experiments/atlas_lane/precompute/BOARD_CANDIDATES.json` — JSONL findings for the scout to ingest into curated board `42f4aec6`.
- `C:/Users/devan/lsr_atlas_data/enc_full/` — immutable staged corpora, 21 FP16 `.npy` banks, per-bank `meta.json`, and 32 queue logs.
