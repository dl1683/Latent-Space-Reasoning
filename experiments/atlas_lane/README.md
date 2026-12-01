# Atlas lane: canonical index

The atlas lane designs a whole-corpus latent map that guides a harness. Its headline proof is that the map leads the harness to (nearly) everything relevant. The lane is **design-first**: no system is built until the D5 gate in [DESIGN_PROGRAM.md](DESIGN_PROGRAM.md) passes. Large data, encodings and indexes live outside git in `C:/Users/devan/lsr_atlas_data/`. The shared encodings cache is `enc/CORPUS/ENCODER/`.

Status as of 2026-12-01, about 07:10 UTC. RUNNING means a delegated task currently owns the folder. Do not edit a RUNNING folder.

## Control documents

| Item | Purpose | Status | Results |
|---|---|---|---|
| [PLAN.md](PLAN.md) | Owner framing, lessons from Sutra, benchmark suite, process | Framing is current. Its build-first ordering is superseded by DESIGN_PROGRAM | — |
| [DESIGN_PROGRAM.md](DESIGN_PROGRAM.md) | **Authoritative process**: non-negotiables, phases D1–D5, roles, fast track and evaluation policy | Live; currently in phase D2 | — |
| [OWNER_IDEAS.md](OWNER_IDEAS.md) | Owner design inputs that every derivation, probe and review must consider: GLiNER-family extractors, Laya decision models, WSP | Live | — |
| [PEERS.md](PEERS.md) | Log of what the other agents on this branch have shipped (issue #6) | Live, updated hourly by the coordinator | Pointers to `experiments/joint_*` |
| [GLINER_NATIVE_INGESTION_REVIEW.md](GLINER_NATIVE_INGESTION_REVIEW.md) | Peer contribution (dl1683): GLiNER span-readout seam and a proposed cache test | Source review only, not executed | In the file |

## Phase D1: derivations ([derivations/](derivations/))

| File | Author | Status |
|---|---|---|
| DERIVE_opus.md | Opus v1 | DONE |
| DERIVE_agy.md | Antigravity v1 | DONE |
| COORDINATOR.md | Coordinator: Latent Corpus Field. §4 lists the empirical questions the D2 probes answer | DONE |
| DERIVE_codex.md | Codex (senior architect) | DONE |
| DERIVE_opus_v2.md | Opus v2, fully latent revision | DONE |
| DERIVE_agy_v2.md | Antigravity v2 | DONE, untracked |

## Phase D2: design probes ([probes/](probes/))

| Folder | Questions | Status | Results |
|---|---|---|---|
| [probes/space/](probes/space/) | P1 dense proposal space; P5 hashed key channel | DONE | [REPORT.md](probes/space/REPORT.md). BGE-small found 28/65 zero-overlap obligations and 486/612 localized obligations at 100 reads; P5 kept 289/289. Per-task data is in `lsr_atlas_data/probes/space/` |
| [probes/ops/](probes/ops/) | P2, P3, P4, P6 latent operators | RUNNING (lsr_probe_ops) | `results/*.json`; no REPORT.md yet |
| [probes/extract_decide/](probes/extract_decide/) | P7 extractors, P8 decider, P9 proposal | RUNNING (lsr_probe_extract_decide) | [REPORT.md](probes/extract_decide/REPORT.md), `p7_*.json`, `p8_*.json` |
| [probes/low_rank_operator_and_stopping/](probes/low_rank_operator_and_stopping/) | Peer probe (dl1683): compressed operators; falsifies the span-residual stopping certificate | DONE (peer) | [REPORT.md](probes/low_rank_operator_and_stopping/REPORT.md), results.json |

## Fast track: the Atlas Reader ([reader/](reader/))

| Item | Purpose | Status | Results |
|---|---|---|---|
| reader.py, smoke.py, PROTOCOL.md, FREEZE.json, S0_FREEZE.json, SMOKE.json | Laya/ModernBERT backbone reading atlas soft tokens, with a per-region decision head; SMOKE panel (72 tasks) | RUNNING (lsr_atlas_reader) | [PROGRESS.md](reader/PROGRESS.md) |
| WSP_ADDENDUM.md (owner), WSP_PROTOCOL.md and wsp.py (written by lsr_atlas_reader), `wsp/` (lsr_reader_wsp) | Zero-SGD weight-space-programming arm, and the SGD and WSP-initialized arms | RUNNING (both tasks) | `reader/wsp/REPORT.md` when written |

## Support

| Item | Purpose | Status |
|---|---|---|
| [bench/](bench/) | Shared corpus loaders (`loaders.py`, `schema.py`) for DolphinBench, Loong, filings, MuSiQue EVAL80 and ICICI. space, ops, extract_decide and reader import them | Kept for the probes. The original build task (lsr_bench) stopped; the running probes have uncommitted edits in it |
| [training/LEDGER.md](training/LEDGER.md) | Training budget: 4 GPU-h cap, at most 1 GPU-h per run, full adversarial review first | 0.0 GPU-h used |
| `sentinel/` | Hourly eval sentinel reports, `SENTINEL_<UTC>.md` | RUNNING (lsr_sentinel); the folder is created on the first report |
| `reviews/` | D4 adversarial design reviews | Empty; reserved |
| `design/` | D3 synthesis `design/DESIGN.md` | Not started |

Hygiene notes and proposed moves: [HYGIENE.md](HYGIENE.md).
