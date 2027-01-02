# Set up the Living Atlas MCP server

Living Atlas gives any MCP-compatible client four tools for navigating a changing local folder: `atlas_map`, `atlas_open`, `atlas_changes`, and `atlas_trace`.

Living Atlas V3.1, as it is now on `research-review`, indexes text, code, PDF, DOCX, and XLSX files on a local CPU, maintains unified text/media findings across sessions, opens verified code scopes, sections, pages, paragraphs, row blocks, and media, and optionally adds cached Tree-sitter structure. It requires no PyTorch at serving time. See [Current limits](#current-limits).

## Privacy

Atlas indexes and serves locally. It makes no cloud model calls and does not silently download an encoder.

Your agent is separate. A hosted model provider receives the queries, Atlas results, and source passages that the agent sends it, just as it receives files the agent reads without Atlas. Check that this is permitted before connecting private files. Keep `.atlas/` out of Git.

## 1. Install

Requires Python 3.11 or newer. From a source checkout:

```bash
git clone --branch research-review https://github.com/dl1683/Latent-Space-Reasoning.git
cd Latent-Space-Reasoning
python -m pip install -e .
```

A virtual environment is recommended. On macOS or Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
```

Run `atlas selftest` to check the installation end to end on a small temporary folder. It reads none of your files.

Optional extras: `pip install -e ".[vision]"` adds text recognition for images and scanned pages. `".[vision,audio]"` also decodes and recognizes text in video keyframes. `".[code]"` adds focused scopes and candidate caller/definition leads for Python, JavaScript, TypeScript, TSX, Rust, and Kotlin.

Code grammars are provisioned explicitly, once, while online. Serving only looks in the local cache and never downloads them:

```bash
pip install -e ".[code]"
python -c "from tree_sitter_language_pack import Pack; p=Pack.default(); [p.language(x) for x in ('python','javascript','typescript','tsx','rust','kotlin')]"
```

Without an installed, cached, compatible grammar, Atlas keeps its ordinary search and safe context-opening behavior.

Speech in WAV files is transcribed on the CPU if a small model (55 MB) is on this computer. Atlas never downloads it. To add it, run this once while online (needs `pip install huggingface-hub`):

```bash
hf download onnx-community/moonshine-tiny-ONNX onnx/encoder_model.onnx onnx/decoder_model_merged_uint8.onnx tokenizer.json config.json --revision a6da1241cd305dcd64eab1edbd615f2bb9aabb95
```

Atlas looks in the folder named by `ATLAS_MOONSHINE_DIR` or `ATLAS_STT_MODEL_DIR`, else in `~/.cache/latent-atlas/moonshine-tiny-hybrid` and then in the Hugging Face cache, and uses only files with the expected SHA-256. The folder must be on this computer: network paths, and links that lead out of it, are refused. `ATLAS_STT=off` switches transcription off.

Use the same Python environment for every later command. If `atlas` is not on `PATH`, use its full path, such as `.venv/bin/atlas` or `.venv\Scripts\atlas.exe`.

## 2. Start the living index

From the folder your agent will work in:

```bash
cd /path/to/your/folder
atlas .
atlas status
```

`atlas .` is shorthand for `atlas start .`. It creates `.atlas/`, builds the index, and starts one background daemon. The daemon watches for edits and keeps the published generation current. The first build of a large folder can take time; `atlas status` reports readiness and failures.

Useful lifecycle commands:

```bash
atlas status /path/to/your/folder
atlas stop /path/to/your/folder
atlas start /path/to/your/folder
atlas start /path/to/your/folder --no-containers
atlas start /path/to/your/folder --nli
```

`atlas stop /path/to/your/folder --expected-pid PID` checks before it stops anything: PID must be the process ID on record for the folder, and the running daemon must confirm that it has that process ID and is the same instance as the one on record. If a check fails, the daemon is left running and the command fails.

This makes it less likely that a script stops a daemon that has replaced the one it knew. It does not prove ownership: operating systems reuse process IDs, so if a newer daemon for the folder already has PID when the command reads the record, that daemon is stopped. The command also fails if the daemon's answer is lost or stopping takes over a minute; `atlas status` then shows whether it still runs.

`--no-containers` excludes PDF, DOCX, and XLSX extraction. `--nli` switches on [conflict scoring by a local model](#optional-conflict-scoring). `--index PATH` keeps the index somewhere other than `.atlas/`; pass the same path to `start`, `status`, `stop`, and `connect`.

## 3. Connect your MCP client

The recommended setup is:

```bash
cd /path/to/your/folder
atlas connect
```

`atlas connect` automatically configures supported project settings already present in the folder. It preserves unrelated servers and settings. Repeating an identical connection is a no-op. A different existing `atlas` entry, an unsafe path, or a file that cannot be rewritten without losing comments is left untouched; Atlas prints a snippet for manual merging.

A per-target file lock serializes cooperating Atlas writers across the read, merge, and atomic replacement sequence. This protects concurrent `atlas connect` calls, not arbitrary editors that ignore the lock. On Windows, another program holding the settings file without delete sharing can still block replacement; close that program and retry.

The generated entry contains the full Python and folder paths. It is machine-specific, so do not commit it blindly to a shared repository.

### Keeping the index outside the folder

If your client searches hidden and ignored files, it may also scan `.atlas/` and fail on the index's long lines. Use an index path outside the folder:

```bash
atlas start . --index /outside/path
atlas connect --index /outside/path
```

If you already ran `atlas .` here, move the index instead of deleting it. It holds your notes, conflict trails, change history, and the record of which files were withheld as secret, and a rebuild does not bring those back. The destination must not exist yet:

```bash
atlas stop .
mv .atlas /path/to/external-index
atlas start . --index /path/to/external-index
atlas connect --index /path/to/external-index
```

Remove any old `atlas` entry with the previous index path before reconnecting. Give each folder its own index path.

## 4. The actual server command

`atlas connect` configures this stdio server for you:

```bash
atlas mcp /path/to/your/folder
```

The lightweight proxy finds or starts the folder's daemon. Closing an agent ends only that agent's proxy connection; it does not stop the daemon.

**There is no separate `atlas serve` command.** Use `atlas mcp` for manual MCP configuration and `atlas start` for daemon lifecycle management.

### Manual stdio configuration

Prefer `atlas connect`. For a client that needs a command pasted manually, use the same Python command and arguments. Replace the Python and folder paths, and merge the entry without replacing unrelated settings:

```json
{
  "mcpServers": {
    "atlas": {
      "command": "/home/you/Latent-Space-Reasoning/.venv/bin/python",
      "args": ["-B", "-P", "-m", "atlas.entrypoint", "mcp", "/path/to/your/folder"]
    }
  }
}
```

On Windows, use the full path to `.venv\Scripts\python.exe`. If the index is external, add `"--index", "/outside/path"` before the folder argument.

The built-in `2,982`-character tool declarations and server instructions describe uncertainty-triggered use directly. No external prompt coaching is required.

## 5. Use the four tools

| Tool | Typical call | What it returns |
|---|---|---|
| `atlas_map` | `atlas_map(query="refresh token handling")` | Ranked pointers, compact previews, and a `gen_cursor`. |
| `atlas_open` | `atlas_open(ptr_id="...")` | Verified exact text: by default (`scope="auto"`) the supported code declaration, prose section, PDF page, DOCX paragraph group, or XLSX row block; with `scope="unit"` only the indexed passage. |
| `atlas_open` | `atlas_open(ptr_id="...", max_pages=3)` | A PDF page and the pages after it that fit. |
| `atlas_open` | `atlas_open(ptr_id="...", render=True)` | A picture of a PDF page or a PNG, JPEG, or WebP image. |
| `atlas_changes` | `atlas_changes(since="<earlier gen_cursor>")` | Added, modified, and removed sources with available locators, current pointers, and text line counts. Checks the folder first. |
| `atlas_trace` | `atlas_trace(kind="note", pointers=[...], summary="...")` | A generation-bound finding for later sessions. |

Other useful calls and behavior:

- `atlas_map()` returns a corpus overview.
- `atlas_map(view="conflicts")` lists witnessed tensions and clearly labeled candidates. Query normalization removes words that merely request conflicts: `find contradictions` becomes unfiltered, while `contradictions in liability cap` searches for the subject `liability cap`. Quoted phrases, lone conflict nouns such as `conflict`, and names such as `conflicts.py` stay literal.
- `atlas_map(view="notes")` lists agent-authored notes. Notes are not evidence until their sources are opened. A query also ranks a note higher when it cites a file that a search for that query finds, so you can find a note that uses other words.
- Every note and recorded conflict has an `origin_gen_cursor`. A note is dropped when a file it cites changes, but not when a new file contradicts it. `atlas_changes(since="<origin_gen_cursor>")` tracks text-generation changes; media-only `.png`/`.wav`/`.mp4` additions do not advance that generation, so run a fresh media search too. It is `null` for records saved before this field existed.
- `atlas_map(query="...", modality="image")` searches one kind of file: `text`, `code`, `config`, `pdf`, `image`, `audio`, or `video`. `code` spreads results over folders. `config` covers YAML, JSON, JSONC, TOML, INI, CFG, and XML. Recognized media observations are listed under `media` and remain untrusted until inspected.
- An opened PDF page includes `page_nav` with the page count and neighboring page pointers. Page numbers count from 0.
- `max_pages` (1 to 5, default 1) adds `following_pages` that fit whole into `max_chars` together. It stops at the first blank, withheld, or oversized page and never skips one. It cannot be combined with `render`, `verify_semantic`, or `scope="unit"`.
- An opened DOCX pointer includes up to 12 verified paragraphs within the `65,536`-byte reply budget. `following_paragraphs` stops at the first blank, protected, unverifiable, or non-fitting paragraph. `para_nav` can name neighboring paragraph pointers; merely naming one does not give it confirmation credit. The text is the document with its tracked changes accepted, so moved text is given at its new place only, and where Word stores one thing for several versions of itself, such as a text box, only the version that current Word shows is given; `track_changes` lists what was `inserted`, `deleted`, `moved_here`, or `moved_from_here`.
- XLSX extraction (`xlsx_xml_v1`) reads stored cell values only. Numbers retain their exact digits, date serials stay numeric, cached formula results are labeled `cached:`, formulas are neither evaluated nor exposed, and a formula without a cached value is `uncalculated`. Rows are packed whole into blocks of at most 50 rows or `3,840` bytes; one oversized row remains whole in its own block. Locators have the form `xlsx:sheet=S;rows=A-B`, and `sheet_nav` names neighboring row blocks.
- When no whole function or section is known, `atlas_open` returns context up to `max_chars`, with `scope.kind="context"` and `scope.complete=false`. If only neighboring context contains a credential, Atlas can return the independently verified clean unit with `scope.complete=false` (preserving the underlying fallback reason such as `no_enclosing_scope` or `size_limit`). A protected passage is refused unless the guarded PDF/XLSX recovery below applies.
- For an oversized code declaration, the primary `text` and `returned_span` stay contiguous around the indexed passage. A disjoint `scope.header` can add up to three exact declaration-header lines, with its own byte range and SHA-256. Omitted bytes make `scope.complete=false`. If a credential appears in a surrounding or omitted gap of the declaration, Atlas withholds the surrounding scope (`scope.complete=false`, `fallback_reason="withheld_neighbor"`) and can still return the independently verified clean indexed unit; if the indexed unit itself contains a credential, the open is refused.
- A code search can add `scope: Lstart-Lend` and up to two `possible_caller` or `possible_definition` relations. These are unverified candidates with exact witness ranges, computed only from bounded certified bytes published with the current generation.
- `similar_omitted` counts files left out because they resemble a result. Two files alike only to each other are not dropped for that reason; with three or more near-identical files, even a one-word amendment can be omitted. Naming a rare identifier helps within the bounded reserve. For an oversized reply, a workbook's `sheets` outline is shed before `similar_omitted` counts. A missing count is not proof that nothing was omitted.
- `media_omitted` counts recognized media that matched but did not fit. Ask again with `modality="audio"`, `"image"`, `"pdf"`, or `"video"`.
- `atlas_changes` and `atlas_trace` are optional. `atlas_changes` reports what changed since an earlier `gen_cursor`; it is unnecessary for edits you made yourself.
- `atlas_changes(since="...")` waits up to two seconds for a folder check. If the check is unfinished or a file cannot be read, it returns `refresh_incomplete` with a `reason`, never an empty list in its place. Keep the same cursor and retry. The check uses size and modification time; a same-size, same-time edit is found by the periodic full rehash.
- `pointers_omitted` on a note counts pointers left out to keep the reply short.
- An eligible protected PDF page or XLSX row block opened with `scope="auto"` can return `status="redacted_preview"` with protected cells or numeric sequences masked and useful surrounding content retained. This partial result has `verified=false`, gives no open or confirmation credit, and never includes following pages. `scope="unit"` remains a strict refusal.
- `atlas_open(ptr_id="...", verify_semantic=True)` returns a PDF page's notes and links, checked against the file. For DOCX it returns ordinary verified document text with `semantic_verified=false`; PDF annotation verification does not apply to DOCX.
- Rendering is available for PDF pages, supported images and parts of videos, `mptr:...#video:t=<start_ms>..<end_ms>`, as `atlas_map` names them. A part of at most 15 seconds is shown as up to nine frames, each with its time to the millisecond (`0:42.041`); `render` tells `layout`, `frame_ms`, `width`, `height`, `png_sha256`, `quantized` and `pixels`. A longer one is refused; open the same pointer without `render` for the measured `subwindow_ptr_ids` to show instead. `visual_decode_limit` means that too much of the file would have to be decoded to reach that part; open it without `render`. `redacted_tiles` lists the times of those frames in which text that could not be read surely was blacked out. A single keyframe opens as one picture if all of it was read and it is clean; `atlas_map` marks such a match with `open_hint: "render=true"`. Audio, whole videos and any other moment return `visual_unsupported_type` with a same-pointer ordinary-open retry.
- Opening a part of a video without `render` returns `start_ms`, `end_ms`, `signals`, `baseline_ms` (what the signals are compared with), `coverage` (the share of its seconds with nothing missing) and `observations`. Every video open without `render` also returns `transcript_verified=false` and `transcript_complete`, which is about the whole video and true only if all of its sound was gone through and nothing was left out. If something was, up to eight `transcript_gaps`, each `[start_ms, end_ms, reason]`, and `transcript_gap_count` say so.
- A PDF-filtered search with no PDF or media match can report that matching extracted `.pdf.txt` files exist and recommend `modality="text"`. It does not change the requested modality or expose alternate source names.
- `atlas_trace(kind="confirmed" | "dead_end" | "note" | "conflict", ...)` records different findings. A conflict trace is a candidate, not an adjudicated contradiction.
- `atlas_trace` takes 1 to 20 exact ids copied from an Atlas reply (at least 2 for a conflict), never paths, line ranges, or locator objects: `p_...` for text, including PDF/DOCX/XLSX-derived text, and `mptr:...` for media. Every pointer is checked first; one failure refuses the whole record.
- Media locators without a current matching observation cannot be traced yet. A source-level media pointer without an observation requires a verified open first. A PDF pointer must name a page. A media-citing record is dropped when its file or observation changes or a credential is found there. Records citing unverified media stay hidden until Atlas checks the files again.
- A duplicate note or conflict over the same places returns `status: "duplicate"` and the retained `record_id`. A dropped record can be recorded again.

Previews are cut short, so read the source before citing one or relying on a conflict lead. `kind="confirmed"` requires opening every pointer with `atlas_open` first, without `render=True` for `p_...` text pointers, in the same session and generation. A redacted preview does not count. Opening another passage of the same file does not count; a page returned in `following_pages` does. Stale generations and changed sources return an error and retry hint rather than silently serving new bytes under an old pointer.

## 6. Local encoder and resource selection

Fresh indexes use a valid locally cached `bge_small_int8` ONNX model when available and deterministic hashing otherwise. Existing indexes retain their manifest-recorded encoder. Atlas never silently downloads a model during startup.

To choose an encoder explicitly:

```bash
atlas stop /path/to/your/folder
atlas start /path/to/your/folder --encoder hash
```

Or provide a local ONNX export:

```bash
atlas start /path/to/your/folder --encoder onnx --onnx-model /path/to/model.onnx
```

The model must be on this computer. Network paths, and links that lead to one, are refused before anything looks at them; this also holds for `ATLAS_BGE_ONNX`, `HF_HOME`, and `HF_HUB_CACHE`. When an existing ONNX index is opened again, its model loads in the background if enough memory is free.

Adaptive RAM admission samples current host availability before heavy allocations. Work is refused if its projected footprint would cross the configured host ceiling or leave less than the host reserve. A refusal does not displace the last valid generation; background work backs off and lexical serving can continue. These are admission checks, not guarantees against unrelated processes consuming memory.

If an existing index's ONNX artifacts are unavailable, Atlas can serve read-only lexical results with an explicit notice rather than silently changing the index's encoder or dimensions.

### Optional conflict scoring

A local NLI model can look for passages that may contradict each other. It is off by default, even when a model is cached or `ATLAS_NLI_MODEL_DIR` is set. To use it, start with `--nli` or set `ATLAS_ENABLE_NLI=1` (only `1` counts). Command-line `--nli` and `--no-nli` take precedence. The choice holds for one daemon run and is not saved with the index.

The model runs in a short-lived CPU subprocess. Its output is a candidate lead, not a verified contradiction. Leads saved by an earlier run stay in the index but are hidden while scoring is off. Witnessed tensions, media observations, and speech do not depend on it.

## Current limits

- **Scope:** Python declarations have built-in support. Cached grammars add compatible declarations in `.py`, `.js`, `.jsx`, `.mjs`, `.cjs`, `.ts`, `.tsx`, `.rs`, `.kt`, and `.kts`. Other code returns bounded context. `scope.complete` and `continuation` identify omissions; a carve-out elsewhere in a document can still lie outside the returned scope.
- **Spreadsheets:** XLSX support covers stored worksheet values, not formula evaluation, recalculation, formatting semantics, charts, macros, or other spreadsheet formats.
- **Media:** Text in images and scanned pages needs the `vision` extra; video keyframe decoding and recognition need `vision` and `audio`. Besides keyframe text and speech, movement, color, cuts and sound of a video are measured second by second and can be searched, as far as that was done yet and the file can be decoded; objects, people, actions and feelings are not recognized. Speech requires the local WAV model and can mishear names and numbers. Parts not transcribed are listed as gaps. Charts and pictures without readable text are found by file name only. Unchecked pixels are withheld unless `allow_uninspected_visual=True` is explicitly passed.
- **Quality and cost:** Mechanical tests do not prove better answers or lower total cost. Current matched evidence is scoped to the workloads summarized in [README.md](../README.md#matched-live-evidence); code and two-session memory economics remain open.
- **Platform coverage:** Connection and behavior must be evaluated separately in each client and model.

## 7. Run a fair comparison

Test whether Atlas helps on your own work rather than assuming it does. Use a strictly unguided paired comparison: the same bare task prompt in both arms, with no Atlas announcement, tool-use coaching, or command hints in project instructions or the system prompt. Rely only on the MCP server's built-in tool declarations.

1. Choose at least five real questions and write down what a correct, grounded answer must contain.
2. Run each question in a fresh session without Atlas.
3. Run the same questions with the same model, bare instructions, order balancing, and budget with Atlas connected.
4. Record grounded correctness, tokens or dollars, wall time, tool calls, and every failure.
5. Include index build, maintenance, disk, and local CPU costs when claiming a lifecycle win.
6. Inspect traces. Fewer searches can mean premature closure rather than better navigation.

Report `atlas_map`, `atlas_open`, `atlas_changes`, and `atlas_trace` use separately. A token reduction is not a win if answer quality falls.

You can share sanitized results in a [new issue](https://github.com/dl1683/Latent-Space-Reasoning/issues/new). Remove private filenames, queries, source text, and local paths first.

## Troubleshooting

| Symptom | What to do |
|---|---|
| `atlas` is not found | Use the executable in the installation environment, or activate that environment first. |
| `No module named 'atlas'` | Run `python -m pip install -e .` with the same Python used for the MCP entry. |
| Python is rejected | Install Python 3.11 or newer and recreate the virtual environment. |
| The client has no `atlas` server | Run `atlas connect` from the target folder, then inspect the preserved project settings and server logs. |
| `atlas_map` says the index is warming or not ready | Run `atlas status`; retry when indexing completes. Read files directly if the status reports a failure. |
| `atlas_open` returns `stale_generation` | Call `atlas_map` again and use a pointer from the new reply. |
| A tool returns `invalid_pointer` | Copy `ptr_id` unchanged from a recent `atlas_map` reply. Paths and line ranges are not pointers. |
| `atlas_changes` returns `refresh_incomplete` | Retry with the same `since`, or compare the files yourself. Check `reason` and `atlas status` if it persists. |
| `atlas_open` returns `stale_source` | Wait for maintenance, call `atlas_map` again, and open the new pointer. |
| `atlas_open` returns `verification_failed` | Do not cite that pointer. Re-run `atlas_map`; use ordinary file tools if the problem persists. |
| `atlas_trace` returns `unverified` | Open every pointer into each file listed by `unopened` in the same session, then submit the trace again. Refresh pointers if the generation changed. |
| `atlas_trace` returns `stale_media_pointer` or `media_changed` | Call `atlas_map` again and use the current pointer. |
| `atlas connect` refuses to modify a file | Preserve the file and manually merge the printed entry. Close an editor that holds it on Windows. |
| A client fails while scanning `.atlas/` | [Move the index outside the folder](#keeping-the-index-outside-the-folder). |
| A semantic index is read-only lexical | Restore its local ONNX model and tokenizer, or keep using the explicit lexical fallback. |

## Legacy compatibility

The older `atlas.mcp_orient` module and its single `atlas_orient` tool remain for existing integrations. They are not the primary onboarding path and do not provide the Living Atlas change, trace, and verified-open workflow. New configurations should use `atlas mcp` and the four tools documented above.

For exact custody and serving behavior, see [DESIGN.md](../DESIGN.md). For current measurements and evaluation status, see [README.md](../README.md#honest-status).
