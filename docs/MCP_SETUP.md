# Try Atlas search with your AI agent, and measure whether it pays off

Atlas builds a search index of a folder of text files on your computer. Your AI agent (Claude Code, Codex,
Cursor, OpenCode) can then ask it "where is this discussed?" and get back a short list of files and line numbers to open,
instead of searching the whole folder itself.

Atlas itself runs on your machine and sends nothing over the internet. Your agent is a separate matter: if it
uses a hosted model, the model's provider receives your questions, Atlas's results and any file text the agent
opens, just as it does when the agent reads files without Atlas. Check that this is allowed before you connect
a folder of private files.

## Quick start: one folder, kept up to date

> **Status:** this works, and has been run on Windows 11 only so far. "What was checked" at the end has the details. If
> `atlas .` says it "is not available in this version of Atlas", update Atlas or use the manual setup below.

Install Atlas once (step 1 below). Then, using the Python environment you installed it into:

```bash
cd /path/to/your/folder
atlas .          # index this folder and keep the index current in the background
atlas connect    # add Atlas to your agent's settings for this folder
```

If your shell cannot find `atlas`, use its full path, `~/Latent-Space-Reasoning/.venv/bin/atlas`, or
`.venv\Scripts\atlas.exe` inside the install folder on Windows. `atlas status` shows how the index is doing and
`atlas stop` stops the background process. The index is saved in `.atlas/` inside your folder. Add `.atlas/` to your
`.gitignore`; `atlas connect` warns you if git would commit it.

**What `atlas connect` changes.** It writes only to settings files inside your folder:

| Agent | File | Before it works |
|---|---|---|
| Claude Code | `.mcp.json` | Start Claude Code in the folder and approve the server. |
| Codex CLI | `.codex/config.toml` | Codex reads this file only in folders you have marked as trusted. |
| Cursor | `.cursor/mcp.json` | Switch `atlas` on in Cursor's MCP settings if it is off. |
| OpenCode | `opencode.json` (or your existing `opencode.jsonc`) | Nothing. Run `opencode mcp list` to check it. If it lists nothing the first time, run it again. |

With no options it connects every agent that already has settings in the folder, or Claude Code if there are none. To
choose one, add `--harness claude`, `codex`, `cursor` or `opencode`. Your other servers and settings are kept, and
running it again changes nothing. If a different `atlas` entry is already there, or the file has comments that
rewriting would lose, it leaves the file alone and prints the lines to paste in.

The entry contains the full path of your Python and your folder, so it works only on your computer. Think twice before
you commit these files to a shared repository.

**What stays running.** One background process per folder checks for changes every few seconds while files are changing
and once a minute when nothing is. Your agent starts it when needed, and it keeps running after the agent closes. The first index of a large folder
can take minutes; `atlas status` shows how far it is. PDF and Word files are included. To leave them out, run
`atlas stop`, then `atlas start --no-containers`. Scanned pages, images, audio and video are counted but not read.

**The four tools.** The living server gives your agent:

| Tool | What it is for |
|---|---|
| `atlas_map` | Search the folder, or get an overview of it. Returns pointers, not text. |
| `atlas_open` | Read the exact passage behind a pointer, after checking that the file has not changed. |
| `atlas_changes` | See what was added, edited or removed since an earlier point. |
| `atlas_trace` | Record a confirmation, a dead end, a note or a possible conflict for later sessions. |

The rest of this guide sets up the search-only server (`atlas_orient`) by hand, then shows how to measure whether
Atlas pays off.

## Manual setup and comparison

The question to answer is simple: **does Atlas give you higher intelligence per dollar?** There are two ways to win:

- **Stronger, more complete grounded answers at equal or comparable spend**, including solving things your agent
  misses without Atlas.
- **Matched grounded quality at lower cost and wall time.**

Steps 1 to 5 set it up. Steps 6 and 7 are the test itself and how to report it. Every command is copy and
paste. The only things you change are `/path/to/your/folder` and the example questions.

**You need:** a Mac or Linux terminal, `git`, Python 3.11 or newer (check with `python3 --version`), and a
folder of text files to search, such as code, notes, Markdown or emails saved as text.

**No paid agent?** OpenCode offers free models, so you can do everything here, including the comparison, for $0. See
[OpenCode in step 3](#3-connect-your-agent).

## 1. Get the code and check it works

```bash
cd ~
git clone --depth 1 --branch research-review https://github.com/dl1683/Latent-Space-Reasoning.git
cd ~/Latent-Space-Reasoning
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/python -m atlas.selftest
```

This puts the code in `~/Latent-Space-Reasoning`, on the project's `research-review` branch, and installs it
into its own Python environment in `.venv`.

The last command is the self-test. It indexes four small sample files, searches them, starts the server your
agent will talk to and asks it a question, then adds a fifth file and checks that the server finds it. You
should see six `PASS` lines and then:

```
ALL 6 CHECKS PASSED. Atlas and its MCP server work on this machine.
```

If a line says `FAIL`, the text under it says why. See [If something goes wrong](#if-something-goes-wrong).

## 2. Index your folder

Replace `/path/to/your/folder` with the folder you want to search. If the path contains spaces, put it in
quotes.

```bash
cd ~/Latent-Space-Reasoning
.venv/bin/python -m atlas.cli maintain /path/to/your/folder --index ~/atlas-index --encoder hashing
```

It saves the index in `~/atlas-index` and prints a summary. Near the top, `"sources_seen"` is the number of
files it read.

Now try a search from the terminal:

```bash
cd ~/Latent-Space-Reasoning
.venv/bin/python -m atlas.cli orient "a few words about something in your folder" --index ~/atlas-index --bounded-rrf
```

Each result line names a file and the lines to read, like `[rrf] 0.709 notes/meeting.txt:L45-L48`. Atlas always
returns a list, even when nothing really matches, so check that the first few files make sense.

Good to know:

- **Start with a small folder.** 175 files took 3 seconds and 6,000 files (31 MB) took 44 seconds, but 68,000
  files (392 MB) took 79 minutes, used 13 GB of memory and produced a 2 GB index.
- On a big index the first search of a session is slow. It took 17 seconds on that 68,000-file index, and
  about a second for each search after that.
- Files that are not text, and files over 2 MB, are skipped. The summary counts them.
- PDF and Word files are included in a new index. The package PDFs need (`pymupdf`) is now installed with Atlas. The
  checks at the end of this guide did not cover them.

## 3. Connect your agent

Pick your agent. In each case the agent starts Atlas for you. You do not need to keep anything running.

**Claude Code**

```bash
cd /path/to/your/folder
claude mcp add atlas -- "$HOME/Latent-Space-Reasoning/.venv/bin/python" -B -m atlas.mcp_orient --index "$HOME/atlas-index" --bounded-rrf --lean-mcp
claude mcp get atlas
```

The second command should show `Status: ✔ Connected`.

**Codex CLI**

```bash
codex mcp add atlas -- "$HOME/Latent-Space-Reasoning/.venv/bin/python" -B -m atlas.mcp_orient --index "$HOME/atlas-index" --bounded-rrf --lean-mcp
codex mcp list
```

The second command should list `atlas` as `enabled`.

**Cursor**

This writes the file `.cursor/mcp.json` inside your folder. If your folder already has that file, add the
`atlas` entry to it by hand instead, because the command below replaces the file.

```bash
cd /path/to/your/folder
mkdir -p .cursor
cat > .cursor/mcp.json <<EOF
{
  "mcpServers": {
    "atlas": {
      "command": "$HOME/Latent-Space-Reasoning/.venv/bin/python",
      "args": ["-B", "-m", "atlas.mcp_orient", "--index", "$HOME/atlas-index", "--bounded-rrf", "--lean-mcp"]
    }
  }
}
EOF
```

Then open your folder in Cursor and go to Cursor Settings, then **Tools & MCPs**. `atlas` should be listed under
Installed MCP Servers with one tool. Switch it on if it is off.

**OpenCode**

```bash
cd /path/to/your/folder
opencode mcp add atlas -- "$HOME/Latent-Space-Reasoning/.venv/bin/python" -B -m atlas.mcp_orient --index "$HOME/atlas-index" --bounded-rrf --lean-mcp
opencode mcp list
```

The first `opencode` command saves the server in `opencode.json` inside your folder. The second should show `atlas` as
`connected`. If it says `pending`, wait a few seconds and run it again.

To see the free models, run `opencode models` and look for names ending in `-free`, such as
`opencode/deepseek-v4.1-flash-free` or `opencode/nemotron-3.5-lightning-free`. To ask one a question in a new session,
run `opencode run -m opencode/deepseek-v4.1-flash-free "your question"`. The list changes, because free models are
offered for a limited time. Some of their providers keep your prompts or use them to improve their models, so read the
[model terms](https://opencode.ai/docs/zen/) before you use private files.

**Any other agent** that supports MCP servers over stdio: give it the same command and arguments as in the
Cursor file above.

## 4. Check that your agent uses it

Start your agent **inside your folder**. Atlas gives file paths relative to that folder, so an agent started
somewhere else will not find the files.

Ask it something you already know the answer to:

> Use the atlas_orient tool to find where [something in your files] is discussed. Then open the top result and
> tell me what it says.

The agent should call `atlas_orient` (it may ask your permission first), get back a list of files, and open one.
If the answer comes from the right file, it works.

Agents do not always think to use a new tool. To make it a habit, put this in the folder's instruction file
(`CLAUDE.md` for Claude Code, `AGENTS.md` for Codex and OpenCode, a rule for Cursor):

> A tool named atlas_orient is available. It searches a prebuilt index of exactly these documents and returns
> ranked pointers (file path plus line span) instead of text. Call it first to find the relevant files, then
> read the spans it points to, and use Grep only for anything it does not cover. The paths it returns are
> relative to the current working directory.

## 5. Keep everything up to date

**The code and this guide.** Before each session, run this. It gets the latest fixes and updates, then runs the
self-test to check that Atlas still works on your machine:

`cd ~/Latent-Space-Reasoning && git pull && .venv/bin/python -m atlas.selftest`

If the self-test fails, see [If something goes wrong](#if-something-goes-wrong).

**Your index.** When your files change, run the first command from step 2 again. It still hashes every file
(SHA-256) to detect edits, but skips chunking and embedding for unchanged content. Your agent sees the update
without a restart. Adding one file to a 6,000-file folder took 3.7 seconds.

## 6. Run the comparison

This is the point of the exercise. You ask the same questions with and without Atlas and see what changes. It
is a quick pilot: it shows whether Atlas looks worth it for your kind of work, but it is not a controlled
benchmark.

1. **Pick five questions.** Choose things you would really ask your agent about this folder. Word two of them
   differently from how the files put it. Before you run anything, **write down what a right answer must
   contain**, so you judge both rounds the same way.
2. **Round one, without Atlas.** Atlas must not be connected. Do this round before step 3, or disconnect it
   first (`claude mcp remove atlas -s local`, `codex mcp remove atlas`, switch it off in Cursor, or delete the
   `atlas` entry from `opencode.json` for OpenCode), and leave out the instruction text from step 4. Ask each question in a new session.
3. **Round two, with Atlas.** Connect it (step 3) and add the instruction text (step 4). Ask the same five
   questions, worded exactly the same, each in a new session, with the same model as round one. This round
   measures Atlas and the instruction together, which is how you would use them.
4. **After every session, write down:** what it cost, how long it took, and whether the answer was right. In round two, also note
   whether the agent called `atlas_orient`.

What it cost: in Claude Code, type `/cost` before you close the session and copy the cost and token figures. In
other agents, use whatever cost or token figure the session shows. If yours shows none, write "not measured".
You can also note how many tool calls the agent made, but that is not a measure of cost.

**Run it for $0, and test a bigger question.** With a free OpenCode model, both rounds cost nothing, so compare answer
quality, tokens and time instead of dollars. If you also have a frontier model, run the same five questions with and
without Atlas on both. That shows whether Atlas lifts weaker, free models more than frontier ones, which we do not know
yet. Do the step 4 check with each model first, because some free models struggle to call tools.

Good to know:

- Judge by the total over all your questions. The same question can cost very different amounts from one run to
  the next.
- If several of you are testing, have about half do round two first, so the order evens out.
- Atlas has a cost of its own: its tool description and search results add tokens to the session. It pays off
  in either of two ways: it saves more searching or spend than that overhead at the same answer quality, or it
  gives measurably better or more complete answers at comparable spend.
- Building the index costs time and disk space on your machine, not tokens. Report those separately (the
  template has a line for them).
- Either index will do to start. The semantic index (below) is the project's own baseline, so repeat round two
  with it if you have time, and say which index you used.

## 7. Report your results

Fill in this template and send it to whoever asked you to test, or share it with the maintainers in a
[new issue](https://github.com/dl1683/Latent-Space-Reasoning/issues/new). Results from your own folder contain
your file names and words from your documents, so remove anything private first.
See [CONTRIBUTING.md](../CONTRIBUTING.md) for what feedback is most useful and how to contribute changes.

```
Atlas comparison (pilot)
Self-test line: (the first line python -m atlas.selftest prints)
Agent and model:
Folder: (what it is, roughly how many files)
Index: keyword or semantic | build time: | size (du -sh ~/atlas-index):
Order: without Atlas first / with Atlas first

Q1: (the question in a few words)
  without Atlas: cost or tokens, or "not measured" | answer right / partly / wrong
  with Atlas:    cost or tokens, or "not measured" | answer right / partly / wrong | called atlas_orient yes / no
Q2:
Q3:
Q4:
Q5:

Totals: without ____ | with ____
Wall time: without ____ | with ____ (all five sessions added up, or "not measured")
Verdict: cheaper / about the same / dearer, and quality same / better / worse
Higher intelligence per dollar? stronger answers at similar spend / same quality for less / neither
Problems or surprises:
```

## If something goes wrong

Problems people have hit so far, and what fixed them. This list grows as reports come in.

| What you see | What it means | What to do |
|---|---|---|
| `No module named 'atlas'` | This Python does not have Atlas installed. | Use the Python in `~/Latent-Space-Reasoning/.venv/bin/`, as the commands in this guide do. If that one fails too, run step 1 again from its `cd ~/Latent-Space-Reasoning` line. |
| `No module named` another package, such as `numpy` | A package Atlas needs is missing. This can happen after an update. | Run `cd ~/Latent-Space-Reasoning && .venv/bin/pip install -e .` |
| `requires a different Python`, `Directory cannot be installed in editable mode`, `dataclass() got an unexpected keyword argument 'slots'`, or "Atlas needs Python 3.11 or newer" | Your Python is too old. | Install Python 3.11 or newer, delete the `.venv` folder, and run step 1 again from its `cd ~/Latent-Space-Reasoning` line. |
| `No atlas at ...` | There is no index at that path. | Run step 2, or correct the path after `--index`. |
| `destination path 'Latent-Space-Reasoning' already exists` | Your home folder already has a folder with that name. | Rename the old folder, then run step 1 again. |
| The agent does not show `atlas`, or it is not connected. | Either Atlas or the agent setup is broken. | Run `cd ~/Latent-Space-Reasoning && .venv/bin/python -m atlas.selftest ~/atlas-index "a question"`. If that prints results, Atlas is fine: redo step 3 from inside your folder. |
| The agent tries to open a file that "does not exist". | It misread a path from Atlas. Since commit `04c38b9` the tool tells the agent that its paths are relative to the indexed folder, so this should now be rare. | Start the agent inside the folder you indexed, and add the instruction text from step 4. |
| `atlas_orient failed: internal error` | We saw this when a semantic index was used without its extra packages. | Run the install lines from the semantic section below. |

## Report a bug

First look at the [open issues](https://github.com/dl1683/Latent-Space-Reasoning/issues). Someone may have
reported it already, and the answer may be there.

If it is new:

1. Run `cd ~/Latent-Space-Reasoning && .venv/bin/python -m atlas.selftest` and copy what it prints.
2. Open a new issue at <https://github.com/dl1683/Latent-Space-Reasoning/issues/new>. If it offers an "Atlas MCP
   setup problem" form, use it.
3. Say what you were doing, what you expected, and what happened instead. Paste the exact message you saw.
4. Add which agent you use and its version, then paste the self-test output.

Issues are public. The self-test output is safe to share because it uses only its own sample files. Anything
from your own folder contains your file names and words from your documents, so remove what is private first.

If this guide itself is wrong or unclear, open an issue about that as well.

## Optional: the semantic index

The index from step 2 matches words. The semantic index also matches meaning, which is meant to help when your
question uses different words from the document. The project's owner describes it as their current baseline,
so use it if you want to judge search quality. It costs more to set up: about 900 MB of extra packages, a
140 MB model download, and a much slower build (7 minutes 48 seconds for the 6,000-file folder that took 44
seconds above).

```bash
cd ~/Latent-Space-Reasoning
.venv/bin/pip install -e ".[semantic]"
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-small-en-v1.5', allow_patterns=['*.json', '*.txt', 'model.safetensors'])"
.venv/bin/python -m atlas.cli maintain /path/to/your/folder --index ~/atlas-index-semantic --encoder bge
```

Then do step 3 again with `atlas-index-semantic` in place of `atlas-index`. If you already connected the first
index, remove it first: `claude mcp remove atlas -s local` for Claude Code, `codex mcp remove atlas` for Codex.
For Cursor, running the step 3 command again replaces the file. For OpenCode, delete the `atlas` entry from
`opencode.json`.

## What was checked

The quick start was checked on 25 December 2026, on Windows 11 only. Atlas was installed with `pip` into a separate
Python environment that reused packages already on the computer. `atlas .` and `atlas connect` were run in small folders.
OpenCode 2.1.1 then listed the server as connected, and Claude Code listed it as waiting for your approval. No agent has
answered a question through the four tools yet; they were tested by sending the same MCP messages an agent sends. Codex
CLI 0.180.0 loaded a settings file of the same form earlier. Cursor was not checked.

On a real 1.5 GB folder (1,057 files, 453 of them PDFs), the first index took about 7 minutes and up to 770 MB of
memory. After that, a search took 0.4 to 0.5 seconds. Opening a passage took up to 1.7 seconds the first time a large
file was opened. The default install in step 1 has also grown since then (`onnxruntime`,
`tokenizers`, `pymupdf` and `pillow`), and the larger install has not been repeated on macOS.

The manual setup was last checked on 22 December 2026 against the project's commit `29548aa`. OpenCode was checked separately, on
Windows, and the semantic section was last run at commit `04c38b9`.

| Setup | What was run |
|---|---|
| macOS 26.3.2 on Apple Silicon, Python 3.14.2 | Every terminal command in steps 1 to 5 except OpenCode's, and in the troubleshooting table, as written, in a fresh home folder. The self-test was also run with Python 3.12.9. |
| Claude Code 2.1.353 | Step 3, the connection check, and a real question answered through the tool. |
| Codex CLI 0.171.0 | Step 3, and a real question answered through the tool. |
| Cursor 3.0.16 | The file from step 3 matches the format the app expects, and it started the server correctly when another agent used it. **Not yet run inside Cursor.** |
| OpenCode 2.1.1 | On Windows 11 in Git Bash, with a one-file sample folder and a system Python instead of `.venv`: `mcp add` worked and `mcp list` reached `connected`. In one run each, `deepseek-v4.1-flash-free` answered a question through the tool, but `nemotron-3.5-lightning-free` failed to call it. **Not yet run on macOS.** |
| Linux, and the rest of this guide on Windows | Not tested. |

The timings for the 6,000-file and 68,000-file folders were measured at an earlier commit (`31fd05c`). `/cost`
is typed inside Claude Code and was not part of these checks.
