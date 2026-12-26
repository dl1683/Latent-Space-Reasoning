# Set up the Living Atlas MCP server

Living Atlas gives your MCP client four tools for navigating a changing local folder: `atlas_map`, `atlas_open`, `atlas_changes`, and `atlas_trace`. Claude Code, OpenCode, Codex, Cursor, and other stdio MCP clients use the same server.

V2a indexes text, code, PDFs, and DOCX files on a local CPU. It does not require PyTorch. Visual/media MCP integration and scope-coherent opening are not shipped in V2a; see [Current limits](#current-limits).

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
```

`--no-containers` excludes PDF and DOCX extraction. Images, audio, and video are not searchable through V2a MCP.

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

## 4. The actual server command

`atlas connect` configures this stdio server for you:

```bash
atlas mcp /path/to/your/folder
```

The lightweight proxy finds or starts the folder's daemon. Closing an agent ends only that agent's proxy connection; it does not stop the daemon.

**V2a does not have a separate `atlas serve` command.** Use `atlas mcp` for manual MCP configuration and `atlas start` for daemon lifecycle management.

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
opencode mcp add atlas -- "$HOME/Latent-Space-Reasoning/.venv/bin/python" -B -P -m atlas.entrypoint mcp "/path/to/your/folder"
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
| `atlas_open` | `atlas_open(ptr_id="...")` | The verified exact passage behind a current pointer. |
| `atlas_changes` | `atlas_changes(since="<earlier gen_cursor>")` | Added, modified, and removed sources with available locators. |
| `atlas_trace` | `atlas_trace(kind="note", pointers=[...], summary="...")` | A generation-bound finding for later sessions. |

Other useful calls:

- `atlas_map()` returns a corpus overview.
- `atlas_map(view="conflicts")` lists witnessed tensions and clearly labeled candidates.
- `atlas_map(view="notes")` lists agent-authored notes. Notes are not evidence until their sources are opened.
- `atlas_trace(kind="confirmed" | "dead_end" | "note" | "conflict", ...)` records different findings. A conflict trace is a candidate, not an adjudicated contradiction.

Always call `atlas_open` before citing a preview or relying on a conflict lead. Stale generations and changed sources return an error and a retry hint rather than silently serving new bytes under an old pointer.

A useful project instruction is:

> Call `atlas_map` before broad search. Call `atlas_open` on each pointer before citing it. After edits, call `atlas_changes` with an earlier `gen_cursor`. Use `atlas_trace` for verified findings. A returned chunk is not necessarily the whole function or section; read more when its scope is incomplete.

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

If an existing index's ONNX artifacts are unavailable, Atlas can serve read-only lexical results with an explicit notice rather than silently changing the index's encoder or dimensions.

Optional NLI enrichment likewise uses a locally cached model in a short-lived CPU subprocess. NLI output is a candidate lead, not a verified contradiction.

## Current limits

- **Scope:** V2a `atlas_open` verifies one indexed unit. That unit can contain only part of a function or document section, and a downstream exception or carve-out can be outside it. Scope-coherent opening is active V2b work.
- **Media:** V2a does not search or open image regions, scanned-page pixels, audio, or video through MCP. The visual/media sidecar is next.
- **Quality and cost:** Mechanical tests do not prove better answers or lower total cost. An earlier 235-question live test found token savings together with flat or regressed accuracy. Full paired real-user behavioral traces are actively running.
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
| `atlas_open` returns `stale_source` | The file changed after indexing. Wait for maintenance, call `atlas_map` again, and open the new pointer. |
| `atlas_open` returns `verification_failed` | Do not cite that pointer. Re-run `atlas_map`; use the agent's ordinary file tools if the problem persists. |
| `atlas_trace` returns `unverified` | Open every listed pointer in the same session, then submit the same trace again. |
| `atlas connect` refuses to modify a file | Preserve the file and manually merge the printed entry. Close an editor that holds it on Windows. |
| A semantic index is read-only lexical | Restore its local ONNX model and tokenizer, or keep using the explicit lexical fallback. |

## Legacy compatibility

The older `atlas.mcp_orient` module and its single `atlas_orient` tool remain for existing integrations. They are not the primary onboarding path and do not provide the Living Atlas change, trace, and verified-open workflow. New configurations should use `atlas mcp` and the four tools documented above.

For exact custody and serving behavior, see [ARCHITECTURE.md](../ARCHITECTURE.md). For current measurements and evaluation status, see [RESULTS.md](../atlas/benchmarks/RESULTS.md).
