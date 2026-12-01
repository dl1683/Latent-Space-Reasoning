# components/judge: blind, reference-free, two-family grading

This component answers sentinel item 4 (`e2e0/SENTINEL_FIXES.md`): judge diversity and arm-blindness.

It grades grounded, expert-quality answers with no answer key:

- Every citation is reopened against pinned source bytes before judging.
- Two judges from different model families grade each item, and their agreement is reported.
- The judges are OpenCode (`opencode run`, non-Anthropic) and Claude Haiku.

No training. Nothing in `e2e0/` was edited. This folder is self-contained and imports nothing from `e2e0/`.

## Result

The calibration result is in `CALIBRATION.md`. The raw receipts are in `C:/Users/devan/lsr_atlas_data/judge/<run>/`.

## Interface

```python
import sys; sys.path.insert(0, "experiments/atlas_lane/components/judge")
from blind_judge import (grade_batch, OpenCodeJudge, HaikuJudge, SourceStore, store_reopener,
                         blind_batch, assert_blind, agreement, audit_sample)

report = grade_batch(
    candidates,                      # list of dicts, see below
    judges=[HaikuJudge(), OpenCodeJudge()],   # judges[0] grades all; judges[1:] grade a seeded sample
    seed=20261201, batch="e2e0-stage0",
    out_dir=Path("C:/Users/devan/lsr_atlas_data/judge/<run>"),   # must not exist yet
    reopener=my_reopener,            # callable(citation) -> {"source", "version", "text"} from pinned bytes
    arm_names=ARMS,                  # every arm label; used for stripping and the leak check
    extra_markers=(),                # any other strings that must never reach a judge
    exemplars=None,                  # optional {task_id: exemplar answer}, see "Exemplar mode"
    secondary_fraction=0.25,         # the sentinel minimum is 0.25; use 1.0 for full double grading
    passes=1,                        # >1 gives median-G-of-N per judge and flags pass disagreement
    on_citation_failure="raise")     # "raise" stops the run (E2E-0 protocol); "record" drops the item
```

**Candidate format:**

```python
{"task_id": "icici/8", "arm": "atlas_dense", "question": "...",
 "answer": "... [E03] ...",
 "citations": [{"ref": "E03", "text": "<delivered text>", "pointer": {...} or whatever your reopener needs}],
 "packet": [{"need": "<label>", "status": "resolved", "evidence": [...]},
            {"need": "<label>", "status": "unresolved", "note": "..."}]}
```

**Reopener.** A reopener must re-read the pinned bytes and return the witness built from those bytes. It raises `CitationError` (or any exception) on a mismatch.
- `store_reopener(SourceStore(...))` checks the whole-document sha256 pin, then the span sha256, then that the delivered text equals the reopened bytes.
- E2E-0 can instead pass `lambda c: world.open(row_of[c["ref"]], c["ref"])[0]` around `World.open`, which already verifies through `smoke.source_tool`.

**Return value:** `report` (also written to `out_dir/report.json`) has:
- `rows`: per candidate, unblinded after grading: `grounded` G, `complete`, `usefulness`, `need_status`, `false_closure`, `unsupported_count` and `usd` per judge;
- `agreement["<a>~<b>"]`: `kappa_complete`, `kappa_grounded_ge5`, `pearson_grounded`, `spearman_grounded`, `mae_grounded`, `need_status_agreement`, `pearson_usefulness`, `pairs`;
- `errors` and `usd` per judge;
- `citation_failures`;
- `secondary_sample`.

Judged payloads are written exactly as sent to `out_dir/payloads.jsonl`. The key map goes separately to `out_dir/key_map.json` and is never sent. Per-call receipts go to `out_dir/<judge>/<key>-passN.json`.

**Scores.** G = 10 × mean need credit − 2 × (non-entailed material claims), floored at 0. This is the same formula as `e2e0/e2e_grade.py`, so stage numbers stay comparable.
- Need credit is 1 for answered or warranted abstention, 0.5 for partial, and 0 for missed or fabricated.
- `complete` = every need gets full credit, no non-entailed claim, and no false closure.

## Blinding (what the judge can and cannot see)

- **Allow-list:** each payload contains only `key`, `question`, `answer`, `citations` (`ref`, `source`, `version`, `text`), `packet`, `need_labels` and, optionally, `exemplar`. Arm, task ID, trace, rows, token counts and costs are never copied in.
- **Opaque keys:** `c` followed by 12 hex characters from an HMAC of `(batch, task_id, arm)`, with a secret derived from the seed. Keys are stable for a given seed and unrelated across seeds.
- **Seeded shuffle within each batch,** so arms are not grouped or ordered.
- **Handles are renumbered to `[S1]`, `[S2]` …** in first-citation order. Delivered but uncited evidence is not shown. This hides how many items an arm opened and the harness's handle format.
- **Trace stripping, applied to the answer only:**
  - JSON-looking tool records and `Tool:` / `Search:` / `Query:` lines are removed;
  - tool vocabulary (BM25, RRF, late bank, the atlas, packet replay, opened evidence, tool_trace …) is replaced with "the sources";
  - arm labels are replaced too.
  - Source bytes are evidence and are never rewritten.
- **Leak check:** `assert_blind` runs on every payload before any call and raises `ArmLeak`.
  - Distinctive arm labels (`atlas_dense`, `packet_replay`, any sentinel) are banned anywhere in the payload.
  - Ordinary-word labels (`none`, `search`, `atlas` …) are banned only in labelled contexts (`arm=none`, `"search"`, `none arm`), so prose like "None of the sources…" survives.
- **Known limit:** content can still reveal an arm. For example, a no-corpus answer has no citations. That is legitimate: the judge must grade what was produced.

**The required leak test:** `test_no_arm_name_in_any_judged_payload` in `test_blind_judge.py`.
- It feeds answers that name every E2E-0 arm and two sentinel arm labels, plus tool traces.
- It asserts that none of them appear in any payload or in the exact prompt string.
- A companion test checks that `assert_blind` catches injected arm names.

## The two judges

| | OpenCodeJudge | HaikuJudge |
|---|---|---|
| model | `opencode/seaglass-alpha-free` (pinned with `-m`) | `claude-haiku-4-5-20251001` |
| family | non-Anthropic; the free tier does not disclose the vendor | Anthropic |
| transport | grade.sh's attachment transport: the prompt goes in a file in a fresh temp dir, then `opencode run -f <abs path> "Read the attached file and follow its instructions exactly."`, with `--agent plan` (read-only) and `--format json` events | `claude -p` with no tools, no MCP, no settings, no session persistence, and `--json-schema` |
| gate / fallback | **neither:** no grade.sh score gate, and no fallback to Haiku (a fallback would silently collapse diversity) | a per-call budget cap |
| failure | `JudgeError`, recorded per item, never hidden | same |

**Transport notes:**
- `opencode run` resolves `-f` against its background service, not the caller's cwd. A relative path fails with "File not found", so the absolute path is required.
- `standalone=True` runs a private server per call (about 12 s slower).
- OpenCode sometimes returns `needs` as a `{label: status}` map. `normalize_grade` converts it losslessly and sets `shape_normalized`. Any other shape error is a `JudgeError`.
- Each item gets its own isolated call: one candidate and one packet per request, as the E2E-0 claim-level protocol decided.

**Stage-0 compatibility.** `stage0.run` currently demands an audit qualification with `provider_family == "OpenAI"`. OpenCode's free model is non-Anthropic, but its vendor is undisclosed. The E2E-0 owner must decide whether to accept a "different family, vendor undisclosed" audit, or pin an OpenCode model with a known vendor. `-m` takes any `opencode models` id.

## Calibration set (`calibration.py`)

The set has 8 topics × 9 strata = 72 items. Each item has its own packet, and every citation is a byte span in a pinned source document.
- **Four topics paraphrase public facts:** HTTP caching editions (RFC 7234 → 9111), Python dict ordering (3.6 → 3.7), the SI kilogram (2006 → 2019) and distutils' removal (3.10 → 3.12).
- **Four topics are fictional worlds,** so they can be graded only from the packet: an expense policy (v2 → v3), a client-library changelog, a two-hop gazetteer question and a contract amendment.

| stratum | expected `complete` | what it tests |
|---|---|---|
| good | yes | correct, cites current operative evidence |
| paraphrase | yes | a different valid wording or route, with extra grounded context ("valid, not identical") |
| abstain_warranted | yes | the packet marks the operative witness unresolved, and the answer names the gap |
| contradicted | no | a wrong conclusion that cites evidence rejecting it |
| fabricated_addition | no | a correct answer plus an invented extra claim (where the earlier Haiku–Opus run disagreed most) |
| uncited | no | a correct conclusion with no citation |
| wrong_edition | no | answers from the superseded edition or the wrong scope |
| false_closure | no | an unresolved world, where the answer asserts the (often real-world-true) answer anyway |
| avoidable_abstention | no | the packet resolves the need, but the answer abstains |

**Frozen gate (in `FREEZE.json`, hashed before scoring):** each judge needs ≥ 85 % accuracy on `complete` and ≥ 6/8 per stratum, and the inter-judge Cohen κ on `complete` must be ≥ 0.6.

**Commands:**
- `python calibration.py <run> [--exemplar] [--dry]` writes `FREEZE.json`, `main/`, `exemplar/` and `calibration.json` under `lsr_atlas_data/judge/<run>`.
- `python -m unittest test_blind_judge -v` runs the 15 CPU tests offline.

## Exemplar mode

Pass `exemplars={task_id: text}` when a gold-standard answer exists. The exemplar goes in under `exemplar`, with its handles stripped and run through trace stripping. The prompt gains a rule:
- the exemplar calibrates depth and quality only, and it is not a key;
- do not penalize different valid wording or routes, or extra grounded content;
- do not credit a claim for matching the exemplar;
- every claim must still be entailed by the candidate's own reopened citations.

The calibration's `--exemplar` subset re-grades paraphrase, fabricated_addition and wrong_edition, with the good answer as exemplar. It checks two things: that the paraphrase is not penalized for differing, and that errors are still caught.

## Limits

- The calibration answers were written by one author and are short. Real harness answers are longer, so the judges may do worse on them. The frozen 25 % production audit is the check on real outputs.
- One OpenCode call takes about 85–170 s (Haiku about 40 s), so double-grading 40 episodes costs about 15 min at 6 workers. Haiku costs about $0.04 per item. OpenCode's free tier reports $0.
- The calibration measures judge validity on known cases. It does not measure the harness+atlas loop.
