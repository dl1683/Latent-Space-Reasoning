# Sentinel fixes for P7/P8 (for this probe's owner)

Source: [SENTINEL_20261201T0701Z.md](../../sentinel/SENTINEL_20261201T0701Z.md), items 1 and 4. This file was written by a separate task while another job was still running here, so no other file in this folder was edited. Apply these fixes to `REPORT.md`, the freezes and `common.py` when that job finishes. Every number below was read from the saved JSONs on 2026-12-01.

## Item 1 · Freeze pins on `../ops/ops_probe.py`

**Status as found.** The P7 retry freeze (`FREEZE.json:105`) already removes the P8-only ops dependency, and `p7_*.json` exist, so the urgent part of item 1 is resolved. Two residual problems remain:

- `FREEZE_P8.json:17` and `FREEZE_V1.json:17` still pin `ops_probe.py` at `726bca21…`. The file has since moved twice: to `f5da10c9…` (sentinel) and now to **`19043263e15e7a05c5223fc431baa98143ca6a6e44dd45e0d1e0cddf77976455`**. Any P8 rerun or restart switch will refuse at `verify`.
- `p8.py:26` still imports `kmeans` and `region_bounds` from the live ops runner, and `common.py:22` still puts `../ops` on `sys.path`. The next ops edit will break P8 again.

**Fix.**
1. Vendor `kmeans` and `region_bounds` byte-for-byte from the `726bca21…` version of `ops_probe.py` into `common.py`, then change `p8.py:26` to import them from `common`. Retrieve that version with `git show <commit>:experiments/atlas_lane/probes/ops/ops_probe.py` and check its sha256 before copying.
2. Drop `../ops` from `common.py:22`'s path list once nothing imports from it.
3. Write a P8 freeze amendment that pins `common.py` and `p8.py` instead of `ops_probe.py`. Add a note: "imported functions vendored from ops_probe.py@726bca21; byte-identical; no metric change." Confirm by recomputing one panel's memberships and medoids. The report says this recomputation already matched all four panels after the first ops edit.
4. Add one sentence to `REPORT.md:5` recording that `FREEZE_P8` and `FREEZE_V1` are historical pins and cannot be re-verified against the current ops file.

## Item 4 · P8 dense reference table (`REPORT.md:42-51`)

**Loong row: show the all-labels column.** `p8_dense_loong_paper.json` gives `complete_localized 5/5` but `complete_all_labels 0/5` with `missing_eval_localizations: 18`. The five evaluation tasks carry 25 evidence groups, and only 7 have a localizable span. The "7/7" figures count only those 7. Add a column "Complete tasks, all labels (incl. unlocalized)" to the dense table, with these values from the `conformal_99` arm:

| Panel | Complete localized | Complete all labels | Missing eval localizations |
|---|---:|---:|---:|
| MuSiQue | 45/45 | 45/45 | 0 |
| ICICI | 21/21 | 21/21 | 0 |
| Dolphin Alex | 89/92 | 89/92 | 0 |
| Loong paper | 5/5 | **0/5** | **18** |

**Loong task count: say why 2 of 8 tasks are missing.** The P1 panel (`d2-v3/loong_paper.json`) has 8 tasks with 5 groups each. Two tasks, `d7adf528…` and `949f3450…`, have **zero** groups with a localized span. P8's target is a complete localized evidence set, and that target is undefined for them, so they fall out, leaving 1 calibration and 5 evaluation tasks. Suggested sentence: "Two of the eight Loong tasks have no localizable literal span in any of their five citation groups, so they have no localized target and are excluded from P8. The 1 + 5 split covers the remaining six."

**Dolphin .99 row: call it a coverage violation.** From `p8_dense_dolphin_alex.json`, `sphere.conformal_99`:

- threshold 0.4142, 176/181 groups (97.2%), complete localized sets **89/92 tasks (96.7%)**, 45.2% regions and 40.7% units skipped;
- 108 calibration tasks (finite-sample resolution 1/109 ≈ 0.92%) and 34/92 evaluation tasks sharing a gold source with calibration.

The nominal per-task miss rate is ≤1%, but the observed rate is 3/92 = **3.3%**. Source sharing with calibration should bias this toward optimism, so the excess counts against exchangeability. Replace "The only finite dense threshold misses 5 labelled Dolphin groups across 3 tasks" (`REPORT.md:51`) with:

> "The only finite dense threshold (Dolphin, .99) is a **coverage violation**: 3/92 evaluation tasks (3.3%) lose a localized group, against a ≤1% nominal miss rate and a 1/109 resolution, despite 34/92 tasks sharing gold sources with calibration. This is evidence of non-exchangeable task clusters, not a sampling fluctuation, and voids the .99 guarantee on this panel."

**Context line: name the real bar.** For MuSiQue, ICICI and Loong, the .99 rows are keep-all (`threshold: null`, 0% skip) and carry no information. Add:

> "The informative dense result is the fixed-rank column: about 25% region skip holds 100% localized recall on all four panels (90/90, 41/41, 181/181, 7/7). Any P8 Laya or successor arm must beat that bar at matched skip (`PROTOCOL.md:17`), not the keep-all .99 rows."

(The P8 Laya table at `REPORT.md:22-27` already shows Laya below this bar on every panel, so the verdict does not change.)
