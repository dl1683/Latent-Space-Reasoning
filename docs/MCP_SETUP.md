# Set up the Living Atlas MCP server

Living Atlas gives your MCP client four tools for navigating a changing local folder: `atlas_map`, `atlas_open`, `atlas_changes`, and `atlas_trace`. Claude Code, OpenCode, Codex, Cursor, and other stdio MCP clients use the same server.

Living Atlas V3.1 (`9a430ec9`) indexes text, code, PDFs, and DOCX files on a local CPU, maintains unified text/media findings across sessions, opens verified code scopes, sections, pages, and media, and optionally adds cached Tree-sitter structure for the Slice A languages. It requires no PyTorch at serving time. See [Current limits](#current-limits).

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

A virtual environment is recommended. On macOS or Linux, one complete setup is:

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

Optional extras: `pip install -e ".[vision]"` adds text recognition for images and scanned pages. `".[vision,audio]"` also reads text in video keyframes. `".[code]"` adds focused scopes and candidate caller/definition leads for Python, JavaScript, TypeScript, TSX, Rust, and Kotlin.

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

Atlas looks in the folder named by `ATLAS_STT_MODEL_DIR` if that is set, else in `~/.cache/latent-atlas/moonshine-tiny-hybrid` and then in the Hugging Face cache, and uses only files with the expected SHA-256. The folder must be on this computer: network paths, and links that lead out of it, are refused. `ATLAS_STT=off` switches transcription off.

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

`--no-containers` excludes PDF and DOCX extraction. `--nli` switches on [conflict scoring by a local model](#optional-conflict-scoring). `--index PATH` keeps the index somewhere other than `.atlas/`; pass the same path to `start`, `status`, `stop`, and `connect`.

## 3. Connect your MCP client

The recommended setup is:

```bash
cd /path/to/your/folder
atlas connect
```

With no `--harness` option, `connect` configures every supported client that already has project settings in the folder, or Claude Code when none are detected. Choose one explicitly with:

```bash
atlas connect --harness claude
atlas connect --harness opencode
atlas connect --harness codex
atlas connect --harness cursor
```

| Client | Project settings file | Next step |
|---|---|---|
| Claude Code | `.mcp.json` | Start Claude Code in the folder and approve the `atlas` server. |
| OpenCode | `opencode.json`, or existing `opencode.jsonc` | Run `opencode mcp list`. If it initially lists nothing, retry after startup. |
| Codex | `.codex/config.toml` | Mark the folder as trusted so Codex reads its project configuration. |
| Cursor | `.cursor/mcp.json` | Enable `atlas` in Cursor's MCP settings if necessary. |

`atlas connect` preserves unrelated servers and settings. Repeating an identical connection is a no-op. A different existing `atlas` entry, an unsafe path, or a file that cannot be rewritten without losing comments is left untouched; Atlas prints a snippet for manual merging.

A per-target file lock serializes cooperating Atlas writers across the read, merge, and atomic replacement sequence. This protects concurrent `atlas connect` calls, not arbitrary editors that ignore the lock. On Windows, another program holding the settings file without delete sharing can still block replacement; close that program and retry.

The generated entry contains the full Python and folder paths. It is machine-specific, so do not commit it blindly to a shared repository.

### OpenCode: keep the index outside the folder

OpenCode's built-in search runs ripgrep over hidden and ignored files, so it also scans `.atlas/` and can fail on the index's long lines. `.gitignore` does not prevent this. Use an index path outside the folder:

```bash
atlas start . --index /outside/path
atlas connect --harness opencode --index /outside/path
```

If you already ran `atlas .` here, move the index instead of deleting it. It holds your notes, conflict trails, change history, and the record of which files were withheld as secret, and a rebuild does not bring those back. The destination must not exist yet:

```bash
atlas stop .
mv .atlas /path/to/external-index
atlas start . --index /path/to/external-index
atlas connect --harness opencode --index /path/to/external-index
```

Remove the old `atlas` entry from the OpenCode settings before `atlas connect`. Give each folder its own index path.

OpenCode puts the server name before each tool name, so its agent sees `atlas_atlas_map`, `atlas_atlas_open`, `atlas_atlas_changes`, and `atlas_atlas_trace`. Use those names in OpenCode project instructions.

### Tell your agent how to use Atlas

`atlas connect --print-guide` prints a short block to paste into your agent's project instructions, such as `AGENTS.md`. It writes no file and changes no setting:

```bash
atlas connect --print-guide generic
atlas connect --print-guide script
atlas connect --print-guide opencode
```

| Guide | For |
|---|---|
| `generic` | Any client: when to use Atlas, when to search directly, and how to verify. |
| `script` | Clients that call tools from a script and list them by name until they are loaded. Says how to load them in one script and use them in the next. |
| `opencode` | OpenCode, where the tool catalog can appear late and Code Mode calls `tools.atlas.atlas_map(...)`. |

## 4. The actual server command

`atlas connect` configures this stdio server for you:

```bash
atlas mcp /path/to/your/folder
```

The lightweight proxy finds or starts the folder's daemon. Closing an agent ends only that agent's proxy connection; it does not stop the daemon.

**There is no separate `atlas serve` command.** Use `atlas mcp` for manual MCP configuration and `atlas start` for daemon lifecycle management.

### Manual client setup

Prefer `atlas connect`. These examples are for clients that need a command pasted manually. Replace the Python path and folder path. The examples use the source-install layout from step 1.

**Claude Code**

```bash
claude mcp add atlas -- "$HOME/Latent-Space-Reasoning/.venv/bin/python" -B -P -m atlas.entrypoint mcp "/path/to/your/folder"
claude mcp get atlas
```

**OpenCode**

```bash
cd /path/to/your/folder
opencode mcp add atlas -- "$HOME/Latent-Space-Reasoning/.venv/bin/python" -B -P -m atlas.entrypoint mcp --index "/outside/path" "/path/to/your/folder"
opencode mcp list
```

**Codex**

```bash
codex mcp add atlas -- "$HOME/Latent-Space-Reasoning/.venv/bin/python" -B -P -m atlas.entrypoint mcp "/path/to/your/folder"
codex mcp list
```

**Cursor**

Merge this entry into `.cursor/mcp.json` in the target folder, preserving existing servers:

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

For any other stdio MCP client, configure the same Python command and arguments. On Windows, use the full path to `.venv\Scripts\python.exe`.

## 5. Use the four tools

| Tool | Typical call | What it returns |
|---|---|---|
| `atlas_map` | `atlas_map(query="refresh token handling")` | Ranked pointers, compact previews, and a `gen_cursor`. |
| `atlas_open` | `atlas_open(ptr_id="...")` | Verified exact text: by default (`scope="auto"`) the whole supported code declaration, prose section, PDF page, or DOCX paragraph; with `scope="unit"` only the indexed passage. |
| `atlas_open` | `atlas_open(ptr_id="...", max_pages=3)` | A PDF page and the pages after it that fit. |
| `atlas_open` | `atlas_open(ptr_id="...", render=True)` | A picture of a PDF page or a PNG, JPEG, or WebP image. |
| `atlas_changes` | `atlas_changes(since="<earlier gen_cursor>")` | Added, modified, and removed sources with available locators, the pointers that are current, and the line counts of text files. Checks the folder first. |
| `atlas_trace` | `atlas_trace(kind="note", pointers=[...], summary="...")` | A generation-bound finding for later sessions. |

Other useful calls:

- `atlas_map()` returns a corpus overview.
- `atlas_map(view="conflicts")` lists witnessed tensions and clearly labeled candidates. When a `query` is given, it filters by lexical word overlap; omit `query` to remove the lexical filter.
- `atlas_map(view="notes")` lists agent-authored notes. Notes are not evidence until their sources are opened. `atlas_map(view="notes", query="...")` also ranks a note higher when it cites a file that a search for the query finds, so you can find a note that uses other words.
- Every note and recorded conflict has an `origin_gen_cursor`: the state of the folder in which it was recorded. A note is dropped when a file it cites changes, but not when a new file contradicts it. To see what is new since then, call `atlas_changes(since="<origin_gen_cursor>")`. That tracks text-generation changes: media-only `.png`/`.wav`/`.mp4` additions do not advance the text generation, so run a fresh `atlas_map` media search to check for new media overrides. It is `null` for records saved before this field existed.
- `atlas_map(query="...", modality="image")` searches one kind of file: `text`, `code`, `config`, `pdf`, `image`, `audio`, or `video`. `code` spreads its results over folders. `config` means files ending in `.yaml`, `.yml`, `.json`, `.jsonc`, `.toml`, `.ini`, `.cfg`, or `.xml`. What was recognized in images, sound, video, and PDF pages is listed under `media` and is untrusted until you look at it.
- An opened PDF page includes `page_nav` with the page count and the pointers of the pages before and after it. Page numbers count from 0.
- `max_pages` (1 to 5, default 1) adds `following_pages` to an opened PDF page: the next pages, each with its own `ptr_id` and digest, as long as they fit whole into `max_chars` together. It stops at the first page that is blank, withheld, or too long, and never skips one. It cannot be combined with `render`, `verify_semantic`, or `scope="unit"`.
- When no whole function or section is known, as in minified HTML or a language without a cached grammar, `atlas_open` returns the text around the passage up to `max_chars`: `scope.kind` is `context` and `scope.complete` is false. If something nearby is withheld, it returns the passage alone.
- For an oversized code declaration, the primary `text` and `returned_span` stay contiguous around the indexed passage. A disjoint `scope.header` can add up to three exact declaration-header lines, with its own byte range and SHA-256. The two text fields together respect `max_chars`; omitted bytes make `scope.complete` false. A secret anywhere in the selected declaration, including an omitted gap, refuses the auto-open.
- A code search can add `scope: Lstart-Lend` to a span cue and up to two `possible_caller` or `possible_definition` relations. These are unverified candidates with exact witness line ranges, not confirmed call-graph edges. They are computed only from bounded, certified bytes already published with the current generation; a cold restart simply has fewer leads until quiet-time refill.
- `similar_omitted` on a search result counts files that were left out because they say nearly the same as that result. To see them, ask with a larger `k` (up to 20) or with words that only they have. Two files that are alike only to each other are never left out for that reason, because they may contradict each other in a single word. Once three or more files are near-identical, this no longer holds: of two agreeing copies and an amendment that differs in one word, the amendment can be the one that is left out and counted here. Naming a rare identifier that is in it helps, but at most the last two places of a reply are held for files with such identifiers, so name one or two at a time. So when a count matters to the answer, look at what it stands for. A missing count is no promise: it is dropped first when a reply is too long, and not given when passages that are not certified free of credentials kept too many others out of sight or brought in a file that would have been counted.
- `media_omitted` counts recognized media that matched but did not fit into the reply. Ask again with `modality="audio"`, `"image"`, or `"pdf"`.
- `atlas_changes` and `atlas_trace` are optional. You need neither for edits you made yourself. `atlas_changes` is for what changed since an earlier `gen_cursor`, for example by someone else.
- `atlas_changes(since="...")` waits up to two seconds for a check of the folder. If that check is not over by then, or a file could not be read, it returns `refresh_incomplete` with a `reason`, and never an empty list in its place. Keep the same cursor and retry, or compare the files yourself, such as with `git diff`. The check goes by size and time of change, so an edit that alters neither is found only by the periodic full check.
- `pointers_omitted` on a note counts pointers that were left out to keep the reply short.
- `atlas_open(ptr_id="...", verify_semantic=True)` returns a PDF page's notes and links, checked against the file.
- `atlas_trace(kind="confirmed" | "dead_end" | "note" | "conflict", ...)` records different findings. A conflict trace is a candidate, not an adjudicated contradiction.
- `atlas_trace` takes an array of 1 to 20 exact ids copied from an Atlas reply (at least 2 for a conflict), never paths, line ranges, or locator objects: `p_...` for text, including text extracted from PDF and DOCX files, and `mptr:...` for images, audio, video, and PDF pages. One finding can cite both kinds. Every pointer is checked against its file first; if one fails, the call is refused whole and nothing is recorded.
- Media locators without a current matching observation cannot be traced yet. A source-level media pointer without an observation requires a verified open first. A locator is the part after `#`, such as `#pdf:page=3`. A PDF pointer always has to name a page, as for `atlas_open`. A record that cites media is dropped when the file changes, when the observation it cites is replaced or no longer kept, or when a credential is found there. After a restart, while an index is read-only, or when an image, audio, or video file looks different, records that cite unverified media (including PDF pages in read-only mode) are not shown until Atlas has checked the files again.
- A note or conflict that says the same of the same places as one that is still kept is not stored twice: the reply has `status: "duplicate"` and the `record_id` of the one that is kept. One that was dropped can be recorded again.

Previews are cut short, so read the source before citing one or relying on a conflict lead. Agents with a local `Read` tool should use it for code and text files, and use `atlas_open` for PDFs, DOCX files, and images. Without a file reader, use `atlas_open` for everything. `atlas_trace` records findings; `kind="confirmed"` requires opening every one of its pointers with `atlas_open` first (without `render=True` for `p_...` text pointers), in the same session and while the same `gen_cursor` is current. Opening another passage of the same file does not count; a page returned in `following_pages` does. Of the other kinds, only those that cite a media source nothing was read of yet need an open. Stale generations and changed sources return an error and a retry hint rather than silently serving new bytes under an old pointer.

A useful project instruction is:

> Atlas is optional. Use `atlas_map` when you are unsure where evidence lives, or across unfamiliar, multimodal, or changing files, and `atlas_map(view="conflicts")` for tensions. If you already know the exact file or symbol, search or read it directly. Previews are cut short: before citing, read code and text files with your local `Read`, and PDFs, DOCX files, and images (or anything, without a file reader) with `atlas_open`. Read around the lines a pointer names, `:Lstart-Lend`, and more only if needed. If `scope.complete` is false, read further. Optional: `atlas_changes` lists what changed since an earlier `gen_cursor`, and `atlas_trace` records a finding for later sessions.

## 6. Local encoder selection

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

The model must be on this computer. Network paths, and links that lead to one, are refused before anything looks at them; this also holds for `ATLAS_BGE_ONNX`, `HF_HOME`, and `HF_HUB_CACHE`. When an existing ONNX index is opened again, its model is loaded in the background if there is enough free memory, so that the first question need not wait for it.

If an existing index's ONNX artifacts are unavailable, Atlas can serve read-only lexical results with an explicit notice rather than silently changing the index's encoder or dimensions.

### Optional conflict scoring

A local NLI model can look for passages that may contradict each other. It is off by default, also when the model is in the cache or `ATLAS_NLI_MODEL_DIR` is set. To use it, start the daemon with `--nli`, or set `ATLAS_ENABLE_NLI=1` (only the value `1` counts). `--nli` and `--no-nli` go before the variable. The choice holds for one run of the daemon and is not saved with the index; `atlas mcp` takes the same options for a daemon it starts.

The model runs in a short-lived CPU subprocess. Its output is a candidate lead, not a verified contradiction. Leads saved by an earlier run stay in the index but are not shown while scoring is off. Witnessed tensions, reading of media, and speech do not depend on it.

## Current limits

- **Scope:** `scope="auto"` finds enclosing functions and classes only in Python. Other code returns the text around the passage, up to `max_chars`. `scope.complete` and `continuation` say when something is left out, and a carve-out elsewhere in the document can still be outside the returned scope.
- **Media:** Text in images and scanned pages is found only with the `vision` extra, and in video keyframes only with `vision` and `audio`. Speech in WAV files is found only with the speech model of step 1; without it they report when there is sound. A transcript is a guess of a small model: names and numbers may be wrong, and parts it could not transcribe are listed as gaps. Charts and pictures without readable text are found by file name only. Pixels not yet checked for credentials are withheld unless you pass `allow_uninspected_visual=True`.
- **Quality and cost:** Mechanical tests do not prove better answers or lower total cost. An earlier 235-question live test found token savings together with flat or regressed accuracy. Paired real-user evaluation on OpenCode and Claude Code is still running, so V2f makes no quality or cost claim yet.
- **Platform coverage:** Project configuration supports all four named clients, but behavior and adoption must be evaluated separately in each client and model.

## 7. Run a fair comparison

Test whether Atlas helps on your own work rather than assuming it does.

1. Choose at least five real questions and write down what a correct, grounded answer must contain.
2. Run each question in a fresh session without Atlas.
3. Run the same questions with the same model, instructions, order balancing, and budget with Atlas connected.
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
| The client has no `atlas` server | Run `atlas connect` from the target folder and check the client-specific next step in the table above. |
| `atlas_map` says the index is warming or not ready | Run `atlas status`; retry when indexing completes. Read files directly if the status reports a failure. |
| `atlas_open` returns `stale_generation` | Call `atlas_map` again and use a pointer from the new reply. |
| A tool returns `invalid_pointer` | Copy `ptr_id` unchanged from a recent `atlas_map` reply. Paths and line ranges are not pointers. If `atlas_trace` returns it for an `mptr:` pointer, follow its hint: open the media source first, or retry once the place it names has been read. |
| `atlas_changes` returns `refresh_incomplete` | Nobody knows yet what changed. Retry with the same `since`, or compare the files yourself. If it stays, a file may be unreadable or the index read-only: see `reason` and `atlas status`. |
| `atlas_open` returns `stale_source` | The file changed after indexing. Wait for maintenance, call `atlas_map` again, and open the new pointer. |
| `atlas_open` returns `verification_failed` | Do not cite that pointer. Re-run `atlas_map`; use the agent's ordinary file tools if the problem persists. |
| `atlas_trace` returns `unverified` | `unopened` lists the files. Open every pointer of the trace into them in the same session, then submit the same trace again. If the index changed meanwhile, get new pointers first. |
| `atlas_trace` returns `stale_media_pointer` or `media_changed` | The media file, or what was read of it, changed. Call `atlas_map` again and use the current pointer. |
| `atlas connect` refuses to modify a file | Preserve the file and manually merge the printed entry. Close an editor that holds it on Windows. |
| OpenCode search fails with `Ripgrep JSON record exceeded 65536 bytes` | It is scanning `.atlas/`. [Move the index outside the folder](#opencode-keep-the-index-outside-the-folder). |
| A semantic index is read-only lexical | Restore its local ONNX model and tokenizer, or keep using the explicit lexical fallback. |

## Legacy compatibility

The older `atlas.mcp_orient` module and its single `atlas_orient` tool remain for existing integrations. They are not the primary onboarding path and do not provide the Living Atlas change, trace, and verified-open workflow. New configurations should use `atlas mcp` and the four tools documented above.

For exact custody and serving behavior, see [ARCHITECTURE.md](../ARCHITECTURE.md). For current measurements and evaluation status, see [RESULTS.md](../atlas/benchmarks/RESULTS.md).
