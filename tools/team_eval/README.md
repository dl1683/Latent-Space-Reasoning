# Team eval: keep testing Atlas on your own work

This runs your own questions about a repo you know, again and again, each one three ways:

1. without Atlas;
2. with Atlas connected, but not mentioned;
3. with Atlas and the setup guide's suggested instruction.

Every round first updates Atlas, with `git pull` and a reinstall, so it always tests the latest version. It writes a
step-by-step log of what the agent did in each of the three ways, and when posting is on, it posts the logs to your
own GitHub issue, at most once an hour. The logs never show file paths, code, search terms, your questions or the
answers: files become F1, F2, …, and a leak check refuses to post anything else. By default it uses OpenCode's free
models, so it costs nothing.

## Before you start

- Atlas set up as in step 1 of [the setup guide](../../docs/MCP_SETUP.md), in `~/Latent-Space-Reasoning` with a
  `.venv`.
- OpenCode: `npm install -g opencode-ai`. Check it with `opencode --version`. The free models need no account.
- GitHub CLI, for posting: install it from https://cli.github.com, then run `gh auth login`.

## Steps

**1. Get the script.** If `~/Latent-Space-Reasoning/tools/team_eval` exists after a `git pull`, you already have
it. If not, it isn't merged yet, so clone its branch next to your Atlas folder:

```bash
git clone --depth 1 --branch tools/team-eval https://github.com/dl1683/Latent-Space-Reasoning.git ~/atlas-team-eval-tool
```

Then tell your terminal where the script and the Atlas Python are. On Mac or Linux:

```bash
PY=~/Latent-Space-Reasoning/.venv/bin/python
TOOL=~/Latent-Space-Reasoning/tools/team_eval/team_eval.py        # before the merge: ~/atlas-team-eval-tool/tools/team_eval/team_eval.py
```

On Windows, in PowerShell:

```powershell
$PY = "$HOME\Latent-Space-Reasoning\.venv\Scripts\python.exe"
$TOOL = "$HOME\Latent-Space-Reasoning\tools\team_eval\team_eval.py"   # before the merge: $HOME\atlas-team-eval-tool\tools\team_eval\team_eval.py
```

The script updates and tests the Atlas that `$PY` runs. If you cloned it separately, it updates that copy too.

**2. Open your issue.** Open a [new issue](https://github.com/dl1683/Latent-Space-Reasoning/issues/new) called
`Eval log: <your GitHub name>`, and note its number.

**3. Write your tasks.** Copy `tasks.example.json` from the script's folder to a file of your own, and write at
least five real questions about a repo you know. For each question, list the files a right answer needs: the log
marks them ★, so you can see whether and when each of the three ways found them. On a Mac, keep the tasks file and
the repo outside Documents, Desktop and Downloads, because macOS blocks background jobs there.

To test bug fixes too, add an entry with `"report"` (a bug report that doesn't give away the fix) instead of
`"question"`. Point its `"folder"` at a copy of the repo from just before the fix. For example, to copy it from
before commit `abc1234`, run `git worktree add ../before-fix abc1234^`.

**4. Save your settings.** Use your own issue number and tasks file:

```bash
$PY $TOOL setup --issue 123 --tasks ~/my-atlas-tasks.json
```

On Windows, put `&` at the start: `& $PY $TOOL setup --issue 123 --tasks $HOME\my-atlas-tasks.json`.

**5. Run one round without posting, and look at the log.**

```bash
$PY $TOOL cycle --no-post
```

A round takes about 5 to 30 minutes. The log is saved in `~/.atlas-team-eval/posts/`. Open it and check that nothing
private is in it.

**6. Turn posting on.**

```bash
$PY $TOOL setup --post on
```

**7. Run it automatically.** A new round starts every 10 minutes, unless one is still running. On a Mac, nothing runs
while the Mac is asleep, its lid is closed, or the battery is under 20%.

Mac:

```bash
mkdir -p ~/.atlas-team-eval/logs
cat > ~/Library/LaunchAgents/local.atlas-team-eval.plist <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>local.atlas-team-eval</string>
  <key>ProgramArguments</key><array><string>$PY</string><string>$TOOL</string><string>cycle</string></array>
  <key>StartInterval</key><integer>600</integer>
  <key>RunAtLoad</key><true/>
  <key>EnvironmentVariables</key><dict><key>PATH</key><string>$PATH</string></dict>
  <key>StandardOutPath</key><string>$HOME/.atlas-team-eval/logs/launchd.log</string>
  <key>StandardErrorPath</key><string>$HOME/.atlas-team-eval/logs/launchd.log</string>
</dict></plist>
EOF
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.atlas-team-eval.plist
```

Linux: run `echo "*/10 * * * * $PY $TOOL cycle >> $HOME/.atlas-team-eval/logs/cron.log 2>&1"` to print the line,
then add it with `crontab -e`.

Windows, in the same PowerShell window:

```powershell
schtasks /Create /SC MINUTE /MO 10 /TN AtlasTeamEval /TR "`"$PY`" `"$TOOL`" cycle"
```

**To stop:** on a Mac, run `launchctl bootout gui/$(id -u)/local.atlas-team-eval`. On Linux, remove the line with
`crontab -e`. On Windows, run `schtasks /Delete /TN AtlasTeamEval /F`.

## Good to know

- **Progress:** run `$PY $TOOL status` to list recent rounds. The full history is in
  `~/.atlas-team-eval/logs/rounds.log`.
- **Free models:** the free models are sometimes slow or unavailable. A session that stalls is retried once. A task is
  only counted when all three of its sessions finish on the same model.
- **Daily limit:** OpenCode's free models have a daily request limit, so a few rounds a day is normal. When the limit
  is reached, the script says so in `rounds.log`, tries again every hour, and carries on once the limit resets.
- **Other models:** to use another OpenCode model, add `--model provider/model` to `cycle`. For example, OpenRouter's
  free models work once you have run `opencode auth login` with an OpenRouter key. They allow 50 requests a day, or
  1,000 a day once you have bought $10 of OpenRouter credit.
- **Claude subscription:** if Claude Code is signed in with a Claude plan (check with `claude auth status`), run
  `$PY $TOOL setup --agent auto`. Each hour it then runs a round on Claude Code (Sonnet by default), and uses the
  free OpenCode models in between. It uses your plan's included usage, never an API key. Before each Claude round it
  checks your usage. It waits while your 5-hour usage is over 60% or your weekly usage is over 50%, so you keep the
  rest for your own work. It stops a session at once if extra paid usage would start. To change these limits, edit
  `claude_max_5h` and `claude_max_7d` in `~/.atlas-team-eval/config.json`.
- **Windows and Linux:** this has so far been tested only on macOS. Please say in your issue how it goes.
