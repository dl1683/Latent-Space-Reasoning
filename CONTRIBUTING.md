# Contributing to Latent Atlas

Three things are expected of every contributor: know the current state of the project, use Atlas for real work, and
keep changes focused.

## 1. Load the full project state first

Before you design a feature or open a pull request, read these in order:

1. [GOAL.md](GOAL.md): the mission and how success is judged.
2. [README.md](README.md): what works today and the measured results.
3. [ARCHITECTURE.md](ARCHITECTURE.md): the shipped implementation and the custody contract.
4. [DESIGN.md](DESIGN.md): active priorities, economic boundaries and decision gates.
5. [LESSONS.md](LESSONS.md): established findings, retired dead ends and what would reopen them.
6. [docs/MCP_SETUP.md](docs/MCP_SETUP.md): how to connect Atlas to an agent and measure it.

This way everyone works from the same empirical boundary, retired dead ends and active gates.
If your idea resembles something `LESSONS.md` rejects, say in the pull request which reopening condition it meets.

## 2. Run real end-to-end MCP tests (mandatory dogfooding)

Unit tests alone are not enough. Attach `atlas.mcp_orient` to a real coding agent (Claude Code, Codex CLI, Cursor,
OpenCode or any other MCP client) on a real repository or document collection, and do work you actually care about.

Follow [docs/MCP_SETUP.md](docs/MCP_SETUP.md): steps 1 to 5 set it up, step 6 is the matched comparison, and step 7 has
the report template. Run the same tasks with and without Atlas, using the same agent, model and question wording.
Write down what a correct answer must contain before you start.

No budget for this? OpenCode offers free models, so you can run the whole comparison for $0. Running the same questions
on a free model and a frontier model also helps answer an open question: does Atlas lift weaker models more?

The test is whether Atlas gives **higher intelligence per dollar**. There are two ways to win, so report on **both**:

- **Stronger answers at equal or comparable spend.** Are grounded answers more complete? Does the agent answer more
  subquestions, find evidence it misses without Atlas, or solve cross-corpus tasks it otherwise fails?
- **Matched grounded quality at lower cost and wall time.** Does the agent reach the same quality with fewer tokens,
  lower spend and less waiting?

Neither is settled, so ties and losses are as useful as wins. Report every run, not just the best one.

Include practical feedback too:

- **Setup:** where installation or connection was confusing or failed.
- **Latency:** index build, first search and later searches.
- **Token overhead:** what the tool definition and results add to each session.
- **Errors:** the exact message, and whether it told you what to do next.
- **Platform:** your operating system and Python version. The full setup guide has been checked only on macOS, so
  Linux and Windows reports are especially useful.

Share results in a [new issue](https://github.com/dl1683/Latent-Space-Reasoning/issues/new), and link it from any
related pull request. Issues are public: remove private file names, questions and document text first.

## 3. Branch and pull request hygiene

- **Target `research-review`,** the active branch. `main` is held clean for curated public releases.
- **One idea per pull request.** Say what changes, why, and what result would show it is wrong. Update the relevant
  docs in the same pull request when behavior changes.
- **List the exact verification commands you ran and their results.** From the repository root, in the Python
  environment where you installed Atlas, run the self-test and the tests for the code you touched. For example, for an
  MCP server change:

  ```bash
  python -m pip install pytest
  python -m atlas.selftest
  python -m pytest atlas/tests/test_mcp_orient.py -q
  ```

- **Never commit** local scratch data, generated indexes, model weights, credentials or private corpora. Stage files
  by name and check the diff before you push.
