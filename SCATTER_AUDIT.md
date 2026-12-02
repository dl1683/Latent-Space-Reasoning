# Where the Latent Space Reasoning work got scattered, and how it is being consolidated (2026-12-01)

Written by the coordinator session that ran the atlas lane today, BEFORE any cleanup, at the owner's request.

**What went wrong.** Over one day I spread this project's work across several folders, a 35 GB data directory, another repository, three memory folders, a GPU queue and two system-level changes. There was never one place to look. This file lists every location, so nothing is lost and the cleanup can be checked.

## 1. Git checkouts of this one repository (git worktrees)
All four folders are the SAME repository (`git worktree list`). They are separate checkouts of different branches.

| Folder | Branch | Who made it | State before the cleanup |
|---|---|---|---|
| `Projects/Latent-Space-Reasoning` (this folder) | `private-history` | the original checkout | clean; last commit 2026-10-22 |
| `Projects/Latent-Space-Reasoning-grouped-decoder` | `research-review` | an earlier session (2026-11-29) | 11 commits never pushed; the branch has since moved 146 commits ahead |
| `Projects/Latent-Space-Reasoning-review` | detached HEAD | an earlier review session (2026-11-26) | 9 uncommitted files |
| `Projects/Latent-Space-Reasoning-rr` | `rr-coordinator`, pushing to `research-review` | **me, today** | clean; everything pushed (head `f58fbaa5`) |

**Why I created a fourth one.** Git will not check out `research-review` in two places, and grouped-decoder already had it, with unpushed commits that were not mine. I added a new worktree instead of resolving that. All of today's work is under `experiments/atlas_lane/` on `research-review`, and its index is `experiments/atlas_lane/HANDOFF.md`.

**Shared git stash.** The repository's stash list holds 8 entries ("Preserve … during sync" and similar) from earlier sessions' worktrees. They are not from today. The cleanup keeps them.

## 2. Data outside git: `C:/Users/devan/lsr_atlas_data` (35 GB, made today)

| Subfolder | Size | Contents |
|---|---|---|
| `enc_full/` | 21 GB | full-corpus encodings for ICICI, DolphinBench, MuSiQue and the codebases; `MANIFEST.json` is in `experiments/atlas_lane/precompute/` |
| `probes/` | 5.4 GB | outputs of the design probes |
| `authority/` | 3.2 GB | the paused authority component |
| `reader/` | 1.6 GB | Atlas Reader runs and the Laya weights copy |
| `enc/` | 1.4 GB | development-panel encoding caches |
| `ops/` | 1.3 GB | ops probe caches |
| `e2e0/` | 1.1 GB | end-to-end iterations 1–3: episodes, maps, grades |
| `atlas_icici/` | 276 MB | the full ICICI atlas build |
| smaller folders | | atlas_v1, atlas_learn, atlas_interpret_v1, coevolve, judge, tasks*, sentinel_*, hf, potion-base-32M, and the memory backups `mem_backup_*` and `mem_cleanup_*.md` |

## 3. Files in the OTHER repository (moonshot-sutra, private)
- **Delegation folders:** `astra/delegation/lsr_*` and `ops_*`, 88 folders of delegate status and logs.
- **Prompts:** `astra/delegation/_prompts/lsr_*` and `ops_*`, 101 files. The shared brief is `lsr_common.md`.
- **Tools:**
  - `astra/tools/lsr_review.sh` (the 3-hourly review runner);
  - `astra/tools/gpu_clock_cap_setup.ps1`;
  - `astra/tools/thermal_guard.py`, whose thresholds I changed to 90/85/88/95.
- **Handoff:** `astra/LSR_ATLAS_HANDOFF.md`, the private operating handoff with the recurring jobs.
- **GPU queue:** `astra/lm/baseline/queue.txt` has 109 lines that reference `Latent-Space-Reasoning-rr`, and `queue.done` holds their receipts.

## 4. Claude memory folders (outside both repositories)
- `~/.claude/projects/C--Users-devan-Projects-AI-Moonshots-moonshot-sutra/memory/`: `lsr-atlas-lane.md` holds all of the owner's rules for this lane, and `grading-opencode-only.md` holds the grading rule.
- `~/.claude/projects/C--Users-devan-OneDrive-Desktop-Projects-Latent-Space-Reasoning/memory/`: the old memory from the OneDrive location.
- `~/.claude/projects/C--Users-devan-Projects-Latent-Space-Reasoning/memory/`: a short index that today's cleanup agent created.
- `~/.claude/projects/C--Users-devan-Projects-Latent-Space-Reasoning-rr/`: created automatically because a session ran in the `-rr` folder.

## 5. System-level changes (machine-wide, not project files)
- **Scheduled task "GPU clock cap".** It runs as SYSTEM at boot and executes `nvidia-smi -lgc 300,1900`. Its log is `C:/Users/Public/gpu_clock_cap_setup.log`. To undo: `schtasks /delete /tn "GPU clock cap" /f`, then `nvidia-smi -rgc`.
- **Hugging Face cache downloads used by this lane** (in `~/.cache/huggingface/hub`): Qwen3-Embedding-0.6B, ModernBERT-base, nomic-bert-2048 and nomic-embed-text-v1.5. Laya and the GLiNER-family weights went into `lsr_atlas_data/hf` and `lsr_atlas_data/reader/`.
- **Ollama.** The end-to-end builder briefly used the local Ollama server (phi4, gemma3) as a judge. That has been removed: grading moved off local models. Ollama and its models are the owner's own install.

## 6. Consolidation plan (carried out after this file was written)
1. **Back up first, delete nothing unrecoverable:**
   - push grouped-decoder's 11 unpushed commits to the backup branch `backup/grouped-decoder-20261201`;
   - commit the review worktree's 9 files to `backup/review-worktree-20261201` and push it.
2. **One working folder:** this folder, `Projects/Latent-Space-Reasoning`, is switched to `research-review`, at today's pushed head or later.
3. **Remove the extra worktrees** (`-grouped-decoder`, `-review`, `-rr`) with `git worktree remove`, once their work is safely on GitHub.
4. **Move the data inside the project:** `C:/Users/devan/lsr_atlas_data` becomes `Projects/Latent-Space-Reasoning/data_local/`, which is git-ignored, and the scripts' default path is updated.
5. Afterwards, add a "Cleanup result" section below recording exactly what moved where.

## Cleanup result (done 2026-12-01, the same day)
- **Backups pushed to GitHub before anything was removed:**
  - `backup/grouped-decoder-20261201` (a55cbff9), holding the 11 unpushed commits;
  - `backup/review-worktree-20261201` (a5a5bb16), holding the 9 uncommitted files.
- **Removed worktrees:** `-grouped-decoder`, `-review` and `-rr`. The local branch `rr-coordinator` was deleted; it was fully merged into `research-review`.
- **Saved first** to `data_local/_from_worktrees/`: the grouped-decoder's ignored `AGENTS.md` (it differs from this folder's copy) and the ops probe logs.
- **ONE working folder now:** `Projects/Latent-Space-Reasoning`, on branch `research-review`, tracking origin.
- **Data moved inside the project:** `Projects/Latent-Space-Reasoning/data_local/` (35 GB), excluded from git through `.git/info/exclude`.
  - `C:/Users/devan/lsr_atlas_data` is now a directory JUNCTION pointing there, so every existing script, freeze manifest and receipt that pins the old path keeps working.
  - Remove the junction only after those paths are rewritten.
- **Left as is, on purpose:**
  - the 8 older git stashes;
  - `assets/`, untracked here and left over from the `private-history` checkout;
  - the moonshot-sutra-side files in section 3 (private repository history);
  - the system changes in section 5;
  - the Claude memory folders in section 4, which were updated to point at the one folder.

## Second cleanup (2026-12-01, owner: "move everything you can into the LSR project, delete everything else")
- **The atlas lane is trimmed to the working system** (`experiments/atlas_lane/`):
  - kept: atlas, e2e0, coevolve, tasks, precompute, plus the bench, reader, probes/space and probes/envelope folders, which the kept code imports;
  - kept: the peers' files (two reviews, e2e_helpers, four peer probes, four peer derivations);
  - added: README.md (the handoff) and INSIGHTS.md (the distilled lessons).
  - **Deleted:** components, design, sentinel, reviews, the reader review rounds, atlas_icici, training, our own derivations and probes, and the old plan and log docs. They remain in git history.
- **`data_local/` trimmed from 35 GB:**
  - deleted: authority, ops, ops_debug, judge, sentinel_*, atlas_grade_smoke, potion-base-32M, atlas_icici, components, binding_canary, the memory backups, and probes other than envelope and space;
  - kept: enc_full, enc, e2e0, reader, the atlas builds, coevolve, tasks and hf.
- **moonshot-sutra is clean of this project:**
  - the 110 delegation entries, the 101 prompts, `lsr_review.sh` and the handoff were removed from that repository;
  - copies of the prompts, `lsr_review.sh` and the handoff (renamed OPERATIONS.md) are in `data_local/_ops/`;
  - 109 queue lines were removed.
- **Claude memory:**
  - ONE memory folder for this project: `~/.claude/projects/C--Users-devan-Projects-Latent-Space-Reasoning/memory/`, now also holding the atlas lane rules and the grading rule;
  - the duplicate OneDrive-path folder and the `-rr` session folder were deleted;
  - the Sutra memory keeps only a one-line pointer.
- **What is still outside this folder, and why:**
  - `C:/Users/devan/lsr_atlas_data` is only a junction into `data_local/`, because frozen receipts pin that path;
  - the boot-time "GPU clock cap" task is a machine setting;
  - the shared tools thermal_guard and gpu_queue live in moonshot-sutra and are used by both projects;
  - the Hugging Face model cache.
