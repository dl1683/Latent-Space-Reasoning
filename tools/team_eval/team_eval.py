"""Team eval: run your own Atlas comparison again and again, and post path-free behaviour logs to your GitHub issue.

Each round:

1. (macOS) skips unless the Mac is fully awake with the lid open and enough battery;
2. pulls this checkout (`git pull --ff-only`) and reinstalls Atlas when the commit changed, so every round tests the
   latest version;
3. with OpenCode, picks the first free model that answers;
4. runs a few of your tasks two ways, each in a fresh copy of one frozen snapshot of the task's folder, taken before
   its first session: without Atlas, and with Atlas connected but not mentioned ("arms": ["without", "with"]; a
   config that still names "told" also runs a third way, with the setup guide's suggested instruction). Atlas runs
   as its documented daemon with its index kept outside the copy, and the agent gets `atlas mcp` as its MCP server;
5. writes a path-free log (files become F1, F2, ...; no paths, code, search terms, questions or answers), checks it
   for leaks and saves it. When posting is on, it posts the rounds as one comment on your issue at most once per
   `update_minutes`.

Tasks (a JSON list in the tasks file, which never leaves your machine):
  {"folder": "/path/to/repo", "question": "...", "files": ["src/answer.ts"]}       a question (read-only)
  {"folder": "/path/to/snapshot", "report": "bug report ...", "files": ["src/bug.py"]}   a bug fix (may edit)
"files" (optional) are the files a right answer or fix needs; logs mark them ★. Optional "difficulty"
(easy/medium/hard) and "wording" (plain/code-terms) are shown in the log.

Agents: "opencode" (free OpenCode models; the default), "claude" (Claude Code on the Claude subscription it is signed
in with; never an API key unless "claude_auth" is "api"), or "auto" (Claude when a round is due, one every
"claude_every_minutes", and the subscription's usage allows it; OpenCode otherwise). Before each Claude round a
one-word call reads the subscription's usage: rounds wait while the 5-hour window is above "claude_max_5h" or the
weekly window above "claude_max_7d", and a session is stopped at once if paid extra usage would start.

usage (with the Python that has Atlas installed):
  python tools/team_eval/team_eval.py setup --issue 123 --tasks ~/my-tasks.json [--post on|off] [--agent auto]
  python tools/team_eval/team_eval.py cycle [--agent auto|opencode|claude] [--model M] [--ids Q01,T02] [--post|--no-post]
  python tools/team_eval/team_eval.py status
Everything it writes is under ~/.atlas-team-eval (override with ATLAS_TEAM_EVAL_HOME).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import difflib
import filecmp
import hashlib
import itertools
import json
import os
import platform
import random
import re
import shutil
import signal
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import behavior  # noqa: E402
import leakcheck  # noqa: E402

TOOL_REPO = Path(__file__).resolve().parents[2]  # the checkout or clone this script lives in
HOME = Path(os.environ.get("ATLAS_TEAM_EVAL_HOME", Path.home() / ".atlas-team-eval"))
PY = sys.executable
MAC, WINDOWS = sys.platform == "darwin", os.name == "nt"
SUFFIX_FIX = ("\n\nFix this bug by editing the code in the current folder. You can read, search and edit files, but "
              "you cannot run the code or its tests, and you don't need to add tests. When you are done, say in two or "
              "three sentences what you changed and why.")
SUFFIX_Q = "\n\nAnswer concisely and list the files that support your answer."
FALLBACK_INSTRUCTION = ("Call `atlas_map` before broad search. Call `atlas_open` on each pointer before citing it. "
                        "After edits, call `atlas_changes` with an earlier `gen_cursor`. Use `atlas_trace` for verified "
                        "findings. A returned chunk is not necessarily the whole function or section; read more when "
                        "its scope is incomplete.")
IGNORED_DIRS = {".git", ".claude", ".atlas", ".opencode"}
FREE_LIMIT = "Free usage limit reached"  # OpenCode's reply once the free models' daily request limit is used up
DEFAULTS = {"repo": "dl1683/Latent-Space-Reasoning", "issue": None, "tasks": None, "post": False,
            "update_minutes": 55, "limit_backoff_minutes": 60, "agent": "opencode", "tasks_per_round": 2, "claude_model": "sonnet",
            "claude_budget_usd": "2", "arms": ["without", "with"], "claude_auth": "subscription",
            "claude_every_minutes": 60, "claude_max_5h": 0.6, "claude_max_7d": 0.5,
            "opencode_models": ["nemotron-3.5-lightning-free", "big-pickle", "deepseek-v4.1-flash-free",
                                "mimo-v2.6-flash-free", "glm-5.3-flash-free", "hy4-flash-free", "longcat-2.5-free",
                                "beam-free"]}
HARD_STOP = 0.9  # a session is stopped once any usage window passes this, so the subscription never runs out mid-task
WATCH_SECS = 5  # how often run_watched looks at a running agent
DAEMON_EXIT_SECS = 60  # how long stop_index waits for an Atlas daemon to exit after `atlas stop`
KIND_TITLES = {"fix": "bug fix", "question": "question"}
OS_NAME = {"Darwin": "macOS"}.get(platform.system(), platform.system())


def now() -> dt.datetime:
    return dt.datetime.now().astimezone()


def log(msg: str) -> None:
    line = f"{now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    (HOME / "logs").mkdir(parents=True, exist_ok=True)
    with open(HOME / "logs" / "rounds.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def config() -> dict:
    p = HOME / "config.json"
    return {**DEFAULTS, **(json.loads(p.read_text()) if p.exists() else {})}


def save_config(cfg: dict) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    (HOME / "config.json").write_text(json.dumps({k: v for k, v in cfg.items() if DEFAULTS.get(k) != v or k in
                                                  ("issue", "tasks", "post")}, indent=1))


def load_state() -> dict:
    p = HOME / "state.json"
    return json.loads(p.read_text()) if p.exists() else {"cycles": [], "runs": []}


def save_state(s: dict) -> None:
    tmp = HOME / "state.json.tmp"
    tmp.write_text(json.dumps(s, indent=1))
    tmp.replace(HOME / "state.json")


def sh(cmd: list, timeout: int = 600, **kw) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, **kw)


def lock_or_skip():
    """One round at a time. Returns an open lock file, or None when another round holds it."""
    HOME.mkdir(parents=True, exist_ok=True)
    f = open(HOME / ".round.lock", "a+")
    try:
        if WINDOWS:
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()
        return None


def mac_can_sleep() -> str | None:
    if not MAC:
        return None
    if "Graphics" not in sh(["pmset", "-g", "systemstate"]).stdout:
        return "Mac asleep (dark wake)"
    io = sh(["ioreg", "-r", "-k", "AppleClamshellState", "-d", "4"]).stdout
    if '"AppleClamshellState" = Yes' in io and '"AppleClamshellCausesSleep" = No' not in io:
        return "lid closed"
    ps = sh(["pmset", "-g", "ps"]).stdout
    m = re.search(r"(\d+)%", ps)
    if "Battery Power" in ps and m and int(m.group(1)) < 20:
        return f"battery {m.group(1)}%"
    return None


# ---------------------------------------------------------------- tasks

def load_tasks(cfg: dict) -> dict[str, dict]:
    """Public id -> task: questions are Q01, Q02, ... and bug fixes T01, T02, ... in file order."""
    if not cfg.get("tasks"):
        raise SystemExit("No tasks file yet. Run: team_eval.py setup --tasks /path/to/tasks.json --issue N")
    items = json.loads(Path(cfg["tasks"]).expanduser().read_text())
    out, nq, nf = {}, 0, 0
    for t in items:
        fix = "report" in t
        if fix:
            nf += 1
            pid = f"T{nf:02d}"
        else:
            nq += 1
            pid = f"Q{nq:02d}"
        diff = t.get("difficulty") if t.get("difficulty") in ("easy", "medium", "hard") else "unrated"
        wording = t.get("wording") if t.get("wording") in ("plain", "code-terms") else "unrated"
        out[pid] = {"kind": "fix" if fix else "question", "orig": Path(t["folder"]).expanduser(),
                    "star": [str(f).replace("\\", "/") for f in t.get("files") or []], "difficulty": diff,
                    "wording": wording, "body": t["report"] if fix else t["question"]}
    return out


def pick_tasks(state: dict, agent: str, n: int, ids: list[str] | None, tasks: dict) -> list[str]:
    """The least-run tasks for this agent, so every task gets its turn; ties follow a fixed shuffled order."""
    if ids:
        return [t for t in ids if t in tasks]
    mine = [r for r in state["runs"] if r["agent"] == agent]
    pool = sorted(tasks)
    random.Random("tasks").shuffle(pool)
    done = {t: sum(1 for r in mine if r["task"] == t and r["complete"]) for t in pool}
    tried = {t: sum(1 for r in mine if r["task"] == t) for t in pool}
    return sorted(pool, key=lambda t: (done[t], tried[t]))[:n]


class FolderError(RuntimeError):
    """A task's folder cannot be listed or copied exactly; its sessions do not start."""


def folder_files(root: Path) -> list[str]:
    """The files a session sees: a git checkout's tracked files (without build output or installed packages), or
    every file of any other folder; in both, nothing in IGNORED_DIRS and no link to a file outside the folder.
    Relative paths with forward slashes. When git cannot list a checkout, this raises FolderError rather than copy
    untracked files."""
    if (root / ".git").exists():
        try:
            r = sh(["git", "-C", root, "ls-files", "-z"], timeout=300)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise FolderError("git could not list the folder's files") from e
        if r.returncode != 0:
            raise FolderError("git could not list the folder's files")
        rels = [x for x in r.stdout.split("\0") if x]
    else:
        rels = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
            rels += [os.path.relpath(Path(dirpath) / f, root).replace("\\", "/") for f in filenames]
    inside = os.path.realpath(root) + os.sep
    return [x for x in rels if not IGNORED_DIRS.intersection(x.split("/")[:-1]) and (root / x).is_file()
            and os.path.realpath(root / x).startswith(inside)]


_clonefile = None


def clone_file(src: Path, dst: Path) -> bool:
    """An APFS clone of one file on a Mac: instant, and no extra space. False where none can be made (another
    volume, another file system), and the caller copies instead."""
    global _clonefile
    if not MAC:
        return False
    try:
        if _clonefile is None:
            import ctypes
            _clonefile = ctypes.CDLL(None, use_errno=True).clonefile
        return _clonefile(os.fsencode(src), os.fsencode(dst), 0) == 0
    except (OSError, AttributeError):
        return False


def copy_folder(src: Path, dst: Path, files: list[str] | None = None) -> list[str]:
    """A fresh copy of exactly `files` (by default folder_files(src)), on every system; returns the files copied."""
    files = folder_files(src) if files is None else files
    dst.mkdir(parents=True, exist_ok=True)
    for rel in files:
        d = dst / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        if not clone_file(src / rel, d):
            shutil.copy2(src / rel, d)
    return files


def walk_files(root: Path) -> list[str]:
    """Every file under root outside IGNORED_DIRS, as relative paths with forward slashes."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in IGNORED_DIRS]
        out += [os.path.relpath(Path(dirpath) / f, root).replace("\\", "/") for f in filenames]
    return out


def digests(root: Path, files: list[str]) -> dict[str, str]:
    """The SHA-256 of each of `files` under root."""
    out = {}
    for rel in files:
        h = hashlib.sha256()
        with open(root / rel, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        out[rel] = h.hexdigest()
    return out


SNAPSHOT_TRIES = 3


def take_snapshot(pid: str, orig: Path) -> dict:
    """One frozen copy of a task's folder, taken before its first session: every session and retry is copied from
    it, fix diffs compare with it, and the log counts its files. The folder's files are listed and hashed before the
    copy, and the copy must hash the same and the folder list the same files after it; a folder that changed
    meanwhile is copied again, and after SNAPSHOT_TRIES tries its task is left out (FolderError). Returns {"dir",
    "files", "digests"}; nothing of it is posted."""
    snap = HOME / "snapshots" / pid
    for _ in range(SNAPSHOT_TRIES):
        shutil.rmtree(snap, ignore_errors=True)
        files = folder_files(orig)
        try:
            before = digests(orig, files)
            copy_folder(orig, snap, files)
            if folder_files(orig) == files and digests(snap, files) == before:
                return {"dir": snap, "files": files, "digests": before}
        except OSError:  # a file went away while it was read
            pass
        time.sleep(2)
    shutil.rmtree(snap, ignore_errors=True)
    raise FolderError("the folder kept changing while it was copied")


# ---------------------------------------------------------------- Atlas

def atlas(*args, timeout: int = 180) -> subprocess.CompletedProcess:
    return sh([PY, "-m", "atlas.entrypoint", *args], timeout=timeout)


def atlas_checkout() -> Path:
    """The git checkout this Python's Atlas is installed from (the setup guide makes an editable install)."""
    import importlib.util
    spec = importlib.util.find_spec("atlas")
    if not spec or not spec.origin:
        raise SystemExit("Run this with the Python that has Atlas installed, "
                         "for example ~/Latent-Space-Reasoning/.venv/bin/python")
    root = Path(spec.origin).resolve().parents[1]
    if not (root / ".git").exists():
        raise SystemExit("This Python's Atlas is not installed from a git checkout; follow step 1 of the setup guide")
    return root


def update_atlas() -> tuple[str, str, dict]:
    """Pull the Atlas checkout and reinstall it into this Python when the commit changed. Returns the commit, the
    setup guide's instruction, and {"pull_failed", "local_changes"}: when either is true, the commit alone does not
    say exactly what a round tested."""
    checkout = atlas_checkout()
    if TOOL_REPO != checkout and (TOOL_REPO / ".git").exists():  # a separate clone of this script: update it too
        if sh(["git", "-C", TOOL_REPO, "pull", "-q", "--ff-only"], timeout=300).returncode != 0:
            log("git pull of this script's clone failed; running the copy already here")
    before = sh(["git", "-C", checkout, "rev-parse", "--short", "HEAD"]).stdout.strip()
    r = sh(["git", "-C", checkout, "pull", "-q", "--ff-only"], timeout=300)
    if r.returncode != 0:
        log("git pull failed (local changes or another branch?); testing the commit already here")
    commit = sh(["git", "-C", checkout, "rev-parse", "--short", "HEAD"]).stdout.strip()
    status = sh(["git", "-C", checkout, "status", "--porcelain", "--untracked-files=no"])
    state = {"pull_failed": r.returncode != 0, "local_changes": status.returncode != 0 or bool(status.stdout.strip())}
    if state["local_changes"]:
        log(f"the Atlas checkout has local changes: rounds test {commit} with them")
    env = hashlib.sha256(os.path.realpath(sys.prefix).encode()).hexdigest()[:12]  # this Python environment
    marker = HOME / f".installed-{env}-{commit}"
    if not marker.exists():
        log(f"installing Atlas {commit} (was {before})")
        r = sh([PY, "-m", "pip", "install", "-q", "-e", checkout], timeout=1200)
        if r.returncode != 0:
            raise RuntimeError("pip install of the latest commit failed")
        for old in HOME.glob(f".installed-{env}-*"):
            old.unlink()
        marker.touch()
    guide = checkout / "docs" / "MCP_SETUP.md"
    text = guide.read_text(errors="replace") if guide.exists() else ""
    m = re.search(r"useful project instruction is:\s*\n\s*\n((?:> .*\n?)+)", text)
    return commit, " ".join(x[2:].strip() for x in m.group(1).splitlines()) if m else FALLBACK_INSTRUCTION, state


def index_dir(work: Path) -> Path:
    """Kept outside the agent's folder: inside it (the default DIR/.atlas), OpenCode's search, which reads hidden
    folders and ignores .gitignore, fails on the index files' long lines."""
    return HOME / "indexes" / work.name


def start_index(work: Path, timeout: int = 900) -> str | None:
    idx = index_dir(work)
    if not stop_index(work):  # never delete an index under a daemon that still runs on it
        return "an earlier Atlas daemon for this folder is still running"
    idx.parent.mkdir(parents=True, exist_ok=True)
    if atlas("start", work, "--index", idx).returncode != 0:
        return "atlas start failed"
    t0 = time.time()
    while time.time() - t0 < timeout:
        out = atlas("status", work, "--index", idx, timeout=120).stdout
        if re.search(r":\s*watching\b", out):
            return None
        if time.time() - t0 > 20 and re.search(r"\b(failed|stopped|not running)\b", out, re.I):
            return "atlas status reported a failure"
        time.sleep(3)
    return f"index not ready after {timeout // 60} min"


def daemon_running(idx: Path) -> bool:
    """Whether an Atlas daemon still runs on this index. A daemon holds an operating-system lock on
    <index>/daemon.lock for its whole life, and the system lets go of the lock only when the process has ended."""
    lock = idx / "daemon.lock"
    if not lock.exists():
        return False
    try:
        fd = os.open(lock, os.O_RDWR)
    except OSError:
        return True  # cannot tell, so the index stays
    try:
        if WINDOWS:
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


def stop_index(work: Path) -> bool:
    """Stop the folder's Atlas daemon and delete its index once the daemon has exited. Returns False, keeping the
    index, while the daemon still runs (`atlas stop` failed or timed out); a later round tries again."""
    idx = index_dir(work)
    if not idx.exists():
        return True
    try:
        atlas("stop", work, "--index", idx, timeout=120)
    except subprocess.TimeoutExpired:
        log(f"atlas stop timed out for {work.name}")
    t0 = time.time()
    while daemon_running(idx):
        if time.time() - t0 > DAEMON_EXIT_SECS:
            log(f"Atlas is still running for {work.name}; its index and folder are kept until it stops")
            return False
        time.sleep(0.5)
    shutil.rmtree(idx, ignore_errors=True)
    return True


# ---------------------------------------------------------------- agents

def opencode_bin() -> str:
    """OpenCode's own program. On Windows npm puts it behind an opencode.cmd shim, which cuts a multi-line argument
    at its first line break and, when stopped, leaves OpenCode running; the program the shim starts is used instead
    when it is there."""
    exe = shutil.which("opencode")
    if not exe:
        raise SystemExit("OpenCode is not installed or not on PATH: see tools/team_eval/README.md")
    native = Path(exe).parent / "node_modules" / "opencode-ai" / "bin" / "opencode.exe"
    if WINDOWS and Path(exe).suffix.lower() in (".cmd", ".bat", ".ps1") and native.is_file():
        return str(native)
    return exe


def opencode_env(work: Path, conf: Path) -> dict:
    """OpenCode's environment for a session: its settings from `conf`, with no opencode.json, .opencode folder or
    AGENTS.md of the copied project or its parents (OpenCode would merge a project's MCP servers over the session's
    own), and no settings from the environment this runs in."""
    keep = {k: v for k, v in os.environ.items() if k not in ("OPENCODE_CONFIG_CONTENT", "OPENCODE_CONFIG_DIR")}
    return {**keep, "PWD": str(work), "OPENCODE_CONFIG": str(conf), "OPENCODE_DISABLE_CLAUDE_CODE": "1",
            "OPENCODE_DISABLE_AUTOUPDATE": "1", "OPENCODE_DISABLE_PROJECT_CONFIG": "1"}


def opencode_mcp(work: Path, env: dict) -> dict | None:
    """The MCP servers OpenCode would give a session in this folder, from `opencode debug config` (the settings it
    resolved, the user's own included), or None when they cannot be read."""
    try:
        r = subprocess.run([opencode_bin(), "debug", "config"], cwd=work, env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, encoding="utf-8", errors="replace", timeout=60)
        conf = json.JSONDecoder().raw_decode(r.stdout, r.stdout.index("{"))[0] if r.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    if not isinstance(conf, dict):
        return None
    return conf.get("mcp") if isinstance(conf.get("mcp"), dict) else {}


def enabled_servers(mcp: dict) -> set[str]:
    return {k for k, v in mcp.items() if isinstance(v, dict) and v.get("enabled", True) is not False}


def opencode_isolate(work: Path, env: dict, conf: dict, conf_file: Path) -> str | None:
    """Make sure an OpenCode session gets exactly its own MCP servers: Atlas for this folder when `conf` has it, else
    none. Servers from the user's own OpenCode settings are switched off in `conf`. Returns why the session must not
    start, or None."""
    mcp = opencode_mcp(work, env)
    want = set(conf.get("mcp") or {})
    extra = enabled_servers(mcp) - want if mcp is not None else set()
    if extra:
        conf["mcp"] = {**{k: {"enabled": False} for k in sorted(extra)}, **(conf.get("mcp") or {})}
        conf_file.write_text(json.dumps(conf, indent=1))
        mcp = opencode_mcp(work, env)
    if mcp is None:
        return "OpenCode's settings could not be checked"
    if enabled_servers(mcp) != want or any(mcp[k].get("command") != conf["mcp"][k]["command"] for k in want):
        return "OpenCode would not give the session exactly its own MCP servers"
    return None


def opencode_export(sid: str, env: dict) -> dict | None:
    """`opencode export` of one session: every model turn with its tokens, the final answer's included. None when it
    cannot be had (an older OpenCode, or the export failed)."""
    try:
        r = subprocess.run([opencode_bin(), "export", sid], env=env, stdin=subprocess.DEVNULL, capture_output=True,
                           encoding="utf-8", errors="replace", timeout=120)
        return json.loads(r.stdout) if r.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def opencode_usage(out: Path, env: dict) -> dict | None:
    """Requests, tokens, the final model and how the session ended, from the export of the session in this event
    stream (behavior.opencode_usage), or None when there is no export to count from."""
    sid = None
    with open(out, errors="replace", encoding="utf-8") as f:
        for line in f:
            try:
                sid = json.loads(line).get("sessionID")
            except (json.JSONDecodeError, AttributeError):
                continue
            if sid:
                break
    export = opencode_export(sid, env) if isinstance(sid, str) and re.fullmatch(r"[\w-]{1,200}", sid) else None
    return behavior.opencode_usage(export) if export else None


def free_models(cfg: dict) -> list[str]:
    """The free OpenCode models on offer now (the list changes often): the configured order first, then new ones."""
    try:
        r = sh([opencode_bin(), "models", "opencode"], timeout=60)
        listed = [x.strip().split("/", 1)[1] for x in r.stdout.splitlines() if x.strip().startswith("opencode/")
                  and (x.strip().endswith("-free") or x.strip().endswith("big-pickle"))]
    except subprocess.TimeoutExpired:
        listed = []
    if not listed:
        return cfg["opencode_models"]
    return [m for m in cfg["opencode_models"] if m in listed] + [m for m in listed if m not in cfg["opencode_models"]]


def health(model: str) -> str:
    """"ok", "limit" (the free models' daily request limit is used up) or "down"."""
    d = HOME / "health"
    d.mkdir(parents=True, exist_ok=True)
    conf = d / "conf.json"
    conf.write_text(json.dumps({"$schema": "https://opencode.ai/config.json", "permission":
                                {"bash": "deny", "webfetch": "deny", "edit": "deny", "external_directory": "deny"}}))
    try:
        r = subprocess.run([opencode_bin(), "run", "--dir", str(d), "-m", f"opencode/{model}", "--format", "json",
                            "--print-logs", "--log-level", "ERROR", "Reply with the single word: hi"], cwd=d,
                           env=opencode_env(d, conf), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=40)
        out, err = r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        dec = lambda b: b.decode(errors="replace") if isinstance(b, bytes) else (b or "")
        out, err, r = dec(e.stdout), dec(e.stderr), None
    if FREE_LIMIT in err:
        return "limit"
    return "ok" if r is not None and r.returncode == 0 and '"type":"text"' in out.replace(" ", "") else "down"


def pick_model(cfg: dict, state: dict) -> tuple[str | None, str]:
    """The first free model that answers, trying the last one that worked first. One at a time, so the checks spend
    few of the day's free requests. Returns (model, "ok"), or (None, "limit" or "down")."""
    models = free_models(cfg)
    last = state.get("last_model")
    for m in ([last] if last in models else []) + [m for m in models if m != last]:
        h = health(m)
        if h == "ok":
            log(f"free model answering: {m}")
            state["last_model"] = m
            return f"opencode/{m}", "ok"
        if h == "limit":
            log("OpenCode's free daily request limit is used up; rounds resume when it resets")
            return None, "limit"
    log("no free model answered; trying again next round")
    return None, "down"


# ---------------------------------------------------------------- Claude subscription: usage checks

def fmt_epoch(x: float) -> str:
    return dt.datetime.fromtimestamp(x).astimezone().strftime("%d %b %H:%M")


def claude_bin() -> str:
    return shutil.which("claude") or "claude"


def claude_env(cfg: dict) -> dict:
    """The agent's environment: none of a calling Claude Code session's variables; no auto-memory, so nothing one
    session writes down reaches the next; and on a subscription no API key, so a run can never bill the API."""
    keep = {"CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CONFIG_DIR"}
    drop = lambda k: k.startswith("CLAUDE") or (k.startswith("ANTHROPIC_") and cfg["claude_auth"] == "subscription")
    env = {k: v for k, v in os.environ.items() if k in keep or not drop(k)}
    env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    return env


def stream_events(path: Path, kind: str):
    """The events of one type in a Claude event stream."""
    if not path.exists():
        return
    for line in open(path, errors="replace", encoding="utf-8"):
        if f'"{kind}"' in line:
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("type") == kind:
                yield e


def usage_of(path: Path) -> dict | None:
    """The subscription usage reported by the last rate_limit_event in a Claude event stream."""
    info = None
    for e in stream_events(path, "rate_limit_event"):
        info = e.get("rate_limit_info") or info
    return info


def windows(info: dict | None) -> dict[str, dict]:
    """Usage window -> {"utilization": 0..1, "resetsAt": epoch seconds}, e.g. five_hour and seven_day."""
    if not info:
        return {}
    w = info.get("unifiedWindows")
    if isinstance(w, dict) and w:
        return {k: v for k, v in w.items() if isinstance(v, dict)}
    if info.get("rateLimitType") and info.get("utilization") is not None:
        return {info["rateLimitType"]: {"utilization": info["utilization"], "resetsAt": info.get("resetsAt")}}
    return {}


def usage_text(info: dict | None) -> str:
    names = {"five_hour": "5-hour window", "seven_day": "weekly window"}
    return ", ".join(f"{names.get(k, k.replace('_', ' '))} {v['utilization']:.0%}" for k, v in windows(info).items()
                     if v.get("utilization") is not None) or "usage not reported"


def hard_limit(info: dict | None) -> bool:
    """True once the subscription is out of included usage, or nearly so: the running session must stop."""
    if not info:
        return False
    if info.get("isUsingOverage") or info.get("status") == "rejected":
        return True
    return any((v.get("utilization") or 0) >= HARD_STOP or v.get("status") == "rejected"
               for v in windows(info).values())


def usage_block(cfg: dict, info: dict | None) -> tuple[str, float] | None:
    """Why Claude rounds must wait and until when (epoch seconds), or None when one may start."""
    if not info:
        return None  # no usage figures: the in-session checks still apply
    w = windows(info)
    resets = [v["resetsAt"] for v in w.values() if v.get("resetsAt")] + ([info["resetsAt"]] if info.get("resetsAt")
                                                                       else [])
    if info.get("isUsingOverage") or info.get("status") == "rejected":  # wait for the full window(s) to reset
        full = [v["resetsAt"] for v in w.values()
                if v.get("resetsAt") and ((v.get("utilization") or 0) >= 1 or v.get("status") == "rejected")]
        until = max(full) if full else info.get("resetsAt") or max(resets, default=time.time() + 3600)
        return "the subscription's included usage is used up", until
    for k, v in w.items():
        cap = cfg["claude_max_5h"] if k.startswith("five_hour") else cfg["claude_max_7d"]
        if v.get("utilization") is not None and v["utilization"] >= cap:
            return (f"{usage_text({'unifiedWindows': {k: v}})} used, and testing stops at {cap:.0%}",
                    v.get("resetsAt") or time.time() + 3600)
    return None


def claude_probe(cfg: dict) -> tuple[str | None, dict | None, str]:
    """A one-word call on the smallest model: how Claude Code is signed in (its key source) and the subscription's
    usage. Returns (key source, usage, problem); problem is "" when the call worked."""
    d = HOME / "work" / "probe"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    out = d / "probe.jsonl"
    try:
        with open(out, "w", encoding="utf-8") as fo:
            r = subprocess.run([claude_bin(), "-p", "Reply with the single word ok.", "--model", "haiku",
                                "--output-format", "stream-json", "--verbose", "--restricted", "--strict-mcp-config",
                                "--tools", "Read", "--no-session-persistence", "--max-budget-usd", "0.2"], cwd=d,
                               env=claude_env(cfg), stdin=subprocess.DEVNULL, stdout=fo, stderr=subprocess.PIPE,
                               text=True, timeout=180)
        init = next((e for e in stream_events(out, "system") if e.get("subtype") == "init"), None)
        res = None
        for res in stream_events(out, "result"):
            pass
        problem = ""
        if r.returncode != 0 or not res:
            problem = f"exit {r.returncode}"
        elif res.get("is_error"):
            problem = "the call returned an error"
        return (init or {}).get("apiKeySource"), usage_of(out), problem
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, None, type(e).__name__
    finally:
        shutil.rmtree(d, ignore_errors=True)


def claude_wait(cfg: dict, state: dict, paced: bool) -> str | None:
    """None when a Claude round may start now, else why not: "paused" (usage or sign-in; the reason is in the state)
    or "not due" (with --agent auto, rounds start at most once per claude_every_minutes)."""
    if time.time() < (state.get("claude_paused_until") or 0):
        return "paused"
    last = state.get("claude_last_start")
    if paced and last and now() - dt.datetime.fromisoformat(last) < dt.timedelta(minutes=cfg["claude_every_minutes"]):
        return "not due"
    source, info, problem = claude_probe(cfg)
    subscription = source == "none" or "oauth" in (source or "").lower()
    if cfg["claude_auth"] == "subscription" and not subscription:
        block = (("Claude Code would bill an API key, not a subscription" if source else
                  f"the Claude check call failed ({problem or 'no reply'}); is Claude Code installed and signed in?"),
                 time.time() + 3600)
    else:
        block = usage_block(cfg, info) or ((f"the Claude check call failed ({problem})", time.time() + 1800)
                                           if problem else None)
    if block:
        state["claude_paused_why"], state["claude_paused_until"] = block
        log(f"Claude: {block[0]}; next try after {fmt_epoch(block[1])}")
        return "paused"
    state["claude_usage_before"] = info
    return None


def claude_model_id(run_dir: Path) -> str | None:
    """The model the round's Claude sessions ran on, from their start events (an alias such as "sonnet" moves on)."""
    ids = []
    for f in run_dir.glob("*.jsonl"):
        if ".attempt" not in f.name:
            e = next((e for e in stream_events(f, "system") if e.get("subtype") == "init"), None)
            if e and e.get("model"):
                ids.append(e["model"])
    return max(set(ids), key=ids.count) if ids else None


def tree_diff(orig: Path, copied: list[str], work: Path) -> dict:
    """What the session changed, comparing its copy with the files it started from (the task's snapshot)."""
    a = {rel: orig / rel for rel in copied}
    b = {rel: work / rel for rel in walk_files(work)}
    stats = {"modified": 0, "added": 0, "deleted": 0, "plus": 0, "minus": 0}
    for rel in sorted(set(a) | set(b)):
        pa, pb = a.get(rel), b.get(rel)
        if pa and pb and filecmp.cmp(pa, pb, shallow=False):
            continue
        stats["modified" if pa and pb else "added" if pb else "deleted"] += 1
        try:
            ta = pa.read_text().splitlines() if pa else []
            tb = pb.read_text().splitlines() if pb else []
        except (UnicodeDecodeError, OSError):
            continue
        for line in difflib.unified_diff(ta, tb, lineterm=""):
            stats["plus"] += line.startswith("+") and not line.startswith("+++")
            stats["minus"] += line.startswith("-") and not line.startswith("---")
    return stats


def group_kwargs() -> dict:
    """Popen arguments that start a process in a group of its own, so kill_tree can stop it with all it started."""
    return ({"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)} if WINDOWS else
            {"start_new_session": True})


def kill_tree(p: subprocess.Popen, grace: float = 20) -> None:
    """Stop an agent and everything it started (its MCP servers, language servers and searches): its process group
    on macOS and Linux, first politely and after `grace` seconds by force; its process tree on Windows."""
    if WINDOWS:
        if p.poll() is None:
            try:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, timeout=60)
            except (OSError, subprocess.TimeoutExpired):
                pass
    else:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
            except OSError:  # nothing is left of the group
                break
            if sig == signal.SIGTERM:
                try:
                    p.wait(grace)
                except subprocess.TimeoutExpired:
                    pass
    if p.poll() is None:
        p.kill()
    try:
        p.wait(10)
    except subprocess.TimeoutExpired:
        pass


def run_watched(cmd: list, work: Path, env, fo, fe, out: Path, limit: int, stall: int, claude: bool = False,
                stdin_text: str | None = None):
    """Stop the agent if its event stream stays silent for `stall` seconds (the free tier sometimes hangs), it runs
    past `limit`, OpenCode reports the free daily limit, or (Claude) the subscription is out of included usage or
    nearly so. The agent runs in a process group of its own, and whatever it leaves running is stopped with it.
    stdin_text, when given, is the agent's whole stdin. Returns the exit code, "stalled", "timeout" or "limit"."""
    fin = tempfile.TemporaryFile() if stdin_text is not None else None
    try:
        if fin:
            fin.write(stdin_text.encode("utf-8"))
            fin.seek(0)
        p = subprocess.Popen(cmd, cwd=work, stdin=fin or subprocess.DEVNULL, stdout=fo, stderr=fe, env=env,
                             **group_kwargs())
    finally:
        if fin:
            fin.close()  # the agent has its own handle on it
    err = Path(str(out) + ".err")
    try:
        t0 = last = time.time()
        size, pos, buf = 0, 0, b""
        while p.poll() is None:
            time.sleep(WATCH_SECS)
            cur = out.stat().st_size if out.exists() else 0
            if cur != size:
                size, last = cur, time.time()
            stop = err.exists() and FREE_LIMIT in err.read_text(errors="replace")
            if claude and cur > pos:  # read only the new events
                with open(out, "rb") as f:
                    f.seek(pos)
                    buf += f.read()
                    pos = f.tell()
                *lines, buf = buf.split(b"\n")
                for line in lines:
                    if b"rate_limit_event" in line:
                        try:
                            stop = stop or hard_limit(json.loads(line).get("rate_limit_info"))
                        except (json.JSONDecodeError, AttributeError):
                            pass
            if stop:
                kill_tree(p)
                return "limit"
            if time.time() - last > stall or time.time() - t0 > limit:
                why = "stalled" if time.time() - t0 <= limit else "timeout"
                kill_tree(p)
                return why
        return p.returncode
    finally:
        kill_tree(p)  # what a finished agent left running, or the agent itself after an error here


def claude_tools_problem(path: Path, arm: str) -> str | None:
    """Why a Claude session's tools break the comparison, from the tools and MCP servers its start event lists: the
    session without Atlas must have no MCP server or tool, one with Atlas exactly Atlas, connected, and its tools."""
    init = next((e for e in stream_events(path, "system") if e.get("subtype") == "init"), None)
    if not init:
        return "the session did not report its tools"
    servers = {s.get("name"): s.get("status") for s in init.get("mcp_servers") or [] if isinstance(s, dict)}
    mcp_tools = [t for t in init.get("tools") or [] if str(t).startswith("mcp__")]
    if arm == "without":
        return "the session without Atlas had MCP tools" if servers or mcp_tools else None
    if servers != {"atlas": "connected"} or not mcp_tools or not all(t.startswith("mcp__atlas__") for t in mcp_tools):
        return "the session's MCP tools were not exactly Atlas's"
    return None


def claude_result(path: Path) -> dict | None:
    res = None
    for line in open(path, errors="replace", encoding="utf-8"):
        if '"type":"result"' in line.replace(" ", ""):
            try:
                res = json.loads(line)
            except json.JSONDecodeError:
                pass
    return res


def run_arm(task: dict, pid: str, arm: str, agent: str, model: str, run_dir: Path, commit: str, instr: str,
            cfg: dict, attempt: int) -> dict:
    """One session of one task one way, in a fresh copy of the task's snapshot (task["snap"], from take_snapshot)."""
    snap, fix = task["snap"], task["kind"] == "fix"
    work = HOME / "work" / f"{pid}-{arm}"
    out = run_dir / f"{pid}.{arm}.jsonl"
    if out.exists():  # keep the failed attempt's events for debugging
        out.rename(out.with_suffix(f".attempt{attempt - 1}.jsonl"))
    out.with_suffix(".usage.json").unlink(missing_ok=True)  # the failed attempt's counts are not this one's
    meta = {"task": pid, "kind": task["kind"], "arm": arm, "agent": agent, "model": model, "atlas": commit,
            "attempt": attempt}
    if work.exists() and not stop_index(work):  # never copy over a folder an Atlas daemon still watches
        meta.update(ok=False, error="an earlier Atlas daemon for this folder is still running")
        return meta
    shutil.rmtree(work, ignore_errors=True)
    work.parent.mkdir(parents=True, exist_ok=True)
    copied = copy_folder(snap["dir"], work, snap["files"])
    meta["parity"] = sorted(walk_files(work)) == sorted(copied) and digests(work, copied) == snap["digests"]
    if not meta["parity"]:  # every way must start from the very same files
        meta.update(ok=False, error="the session's copy differs from the task's snapshot")
        return meta
    servers, stopped = {}, True
    try:
        if arm != "without":
            err = start_index(work)
            if err:
                meta.update(ok=False, error=err)
                return meta
            servers = {"atlas": {"command": PY, "args": ["-B", "-P", "-m", "atlas.entrypoint", "mcp", "--index",
                                                         str(index_dir(work)), str(work)]}}
        prompt = (instr + "\n\n" if arm == "told" else "") + task["body"] + (SUFFIX_FIX if fix else SUFFIX_Q)
        env = None
        if agent == "opencode":
            # no sub-agents (their steps are invisible), web, skills, to-dos or shell; questions are read-only
            off = ["task", "todowrite", "todoread", "websearch", "webfetch", "skill", "bash", "codesearch", "question"]
            off += [] if fix else ["edit", "write", "patch"]
            conf = {"$schema": "https://opencode.ai/config.json",
                    "permission": {"bash": "deny", "webfetch": "deny", "edit": "allow" if fix else "deny",
                                   "external_directory": "deny"},
                    "tools": {t: False for t in off}}
            if servers:
                a = servers["atlas"]
                conf["mcp"] = {"atlas": {"type": "local", "enabled": True, "command": [a["command"], *a["args"]]}}
            conf_file = out.with_suffix(".opencode.json")
            conf_file.write_text(json.dumps(conf, indent=1))
            env = opencode_env(work, conf_file)
            err = opencode_isolate(work, env, conf, conf_file)
            if err:
                meta.update(ok=False, error=err)
                return meta
            # the prompt goes on stdin, which `opencode run` reads as the message when no message argument is given
            cmd = [opencode_bin(), "run", "--dir", str(work), "-m", model, "--format", "json", "--auto",
                   "--print-logs", "--log-level", "ERROR"]
            stdin_text, limit, stall = prompt, 900, 300
        else:
            cmd = [claude_bin(), "-p", prompt, "--model", model, "--output-format", "stream-json", "--verbose",
                   "--restricted", "--strict-mcp-config", "--mcp-config", json.dumps({"mcpServers": servers}),
                   "--tools", "Read,Grep,Glob,Edit,Write" if fix else "Read,Grep,Glob",
                   "--no-session-persistence", "--max-budget-usd", str(cfg["claude_budget_usd"])]
            cmd += ["--permission-mode", "acceptEdits"] if fix else []
            if servers:
                cmd += ["--allowedTools", "mcp__atlas"]
            env = claude_env(cfg)
            stdin_text, limit, stall = None, 2400, 900
        t0 = time.time()
        with open(out, "w", encoding="utf-8") as fo, open(str(out) + ".err", "w", encoding="utf-8") as fe:
            meta["exit"] = run_watched(cmd, work, env, fo, fe, out, limit, stall, claude=agent == "claude",
                                       stdin_text=stdin_text)
        meta["wall_secs"] = round(time.time() - t0, 1)
        if agent == "claude" and hard_limit(usage_of(out)):
            meta["exit"] = "limit"
    finally:
        if arm != "without":
            stopped = stop_index(work)
    meta["diff"] = tree_diff(snap["dir"], copied, work) if fix else {}
    usage = opencode_usage(out, env) if agent == "opencode" else None
    if usage:  # the export has every model turn; the stream has no step_finish for the final answer
        out.with_suffix(".usage.json").write_text(json.dumps(usage))
        meta.update(final_model=usage["model"], finish=usage["finish"])
        meta["ok"] = meta["exit"] == 0 and usage["ok"]
    elif agent == "opencode":
        steps = sum('"type":"step_finish"' in l.replace(" ", "") for l in open(out, errors="replace", encoding="utf-8"))
        meta["ok"] = meta["exit"] == 0 and steps > 0
    else:
        res = claude_result(out) or {}
        meta["cost_usd"] = res.get("total_cost_usd")  # what it spent counts whether or not it finished
        meta["status"] = ("completed" if res.get("subtype") == "success" and not res.get("is_error") else
                          "budget_exceeded" if res.get("subtype") == "error_max_budget_usd" else "failed")
        problem = claude_tools_problem(out, arm)
        if problem:  # the session without Atlas had MCP tools, or the one with Atlas lacked them
            meta.update(status="failed", error=problem)
        meta["ok"] = meta["status"] == "completed"
    meta.setdefault("status", "completed" if meta["ok"] else "failed")
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    if stopped:  # else the folder stays for the daemon still watching it, and a later round cleans up
        shutil.rmtree(work, ignore_errors=True)
    return meta


# ---------------------------------------------------------------- logs

def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def fnum(x, money=False):
    if x is None:
        return "-"
    if money:
        return f"${x:.2f}"
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:g}"


def plural(n: int, word: str, many: str | None = None) -> str:
    return f"{n} {word if n == 1 else many or word + 's'}"


def count_word(n: int) -> str:
    """'two', 'three': how many ways a round ran, in words."""
    return {1: "one", 2: "two", 3: "three"}.get(n, str(n))


def build_log(agent: str, model: str, commit: str, arms: list[str], blocks: list[str], sums: list[dict],
              dropped: list[str], when: dt.datetime, spend: dict | None = None, over: list[str] | None = None,
              atlas_note: str = "") -> str:
    """spend: what each way spent over the round, failed sessions and retries included (Claude); over: the sessions
    that hit the budget cap, as "T02 with"; atlas_note: " with local changes" and/or " (update failed)" after the
    commit, when the commit alone does not say what was tested."""
    who = f"OpenCode with {model.split('/', 1)[1]}" if agent == "opencode" else f"Claude Code with {model}"
    n = len(sums)
    nf = sum(1 for s in sums if s["kind"] == "fix")
    what = " and ".join(x for x in (plural(nf, "bug fix", "bug fixes") if nf else "",
                                    plural(n - nf, "question") if n - nf else "") if x) or "No tasks finished"
    lines = [f"### Round · Atlas `{commit}`{atlas_note} · {who} · {OS_NAME} · {when:%d %b %H:%M}\n",
             f"{what}, each run {count_word(len(arms))} way{'s' if len(arms) != 1 else ''}, each in a fresh copy of "
             f"one frozen snapshot of its folder: {'; '.join(behavior.ARM_TITLES[x] for x in arms)}. Cells read "
             f"{' / '.join(arms)}. Atlas keeps its index outside the folder the agent works in.\n"]
    told = "told" in arms  # the setup guide's instruction: only in rounds whose config still names it
    if n:
        money = agent == "claude"
        lines.append("| task | type | tool calls | Grep, Glob and List calls | Atlas calls | first ★ step | ★ files | "
                     + ("cold-start cost" if money else "tokens") + " |\n|---|---|---|---|---|---|---|---|")
        for s in sums:
            a = s["arms"]
            cell = lambda f: " / ".join(f(a[x]) for x in arms)
            star = ((lambda r: "edited" if r["edited_fix"] else "not edited") if s["kind"] == "fix" else
                    (lambda r: f"opened {r['star_opened']} of {s['stars']}"))
            lines.append(f"| {s['id']} | {KIND_TITLES[s['kind']]}, {s['lang'] or '?'}, {s['difficulty']}, "
                         f"{s['wording']} | {cell(lambda r: str(r['calls']))} | {cell(lambda r: str(r['searches']))} "
                         f"| {cell(lambda r: str(sum(r['atlas'].values())))} "
                         f"| {cell(lambda r: str(r['first_fix_step'] or '-'))} | {cell(star)} "
                         f"| {cell(lambda r: fnum(r['cost'], True) if money else fnum(r['tokens']))} |")
        called = {x: sum(1 for s in sums if sum(s["arms"][x]["atlas"].values()) > 0) for x in arms if x != "without"}
        tools = {x: {} for x in arms if x != "without"}
        for s in sums:
            for x in tools:
                for k, v in s["arms"][x]["atlas"].items():
                    tools[x][k] = tools[x].get(k, 0) + v
        m = lambda key: " / ".join(fnum(med([s["arms"][x][key] for s in sums]), key == "cost") for x in arms)
        lines.append("\nWhat stood out:\n")
        lines.append(f"- Atlas called when not told to: {called.get('with', 0)} of {n} sessions "
                     f"({behavior.fmt_atlas(tools.get('with', {}))})." +
                     (f" With the guide's instruction: {called.get('told', 0)} of {n} "
                      f"({behavior.fmt_atlas(tools.get('told', {}))})." if told else ""))
        errs = {x: {} for x in arms if x != "without"}  # Atlas's error codes, by tool, over the round
        for s in sums:
            for x in errs:
                for k, v in s["arms"][x].get("atlas_errors", {}).items():
                    errs[x][k] = errs[x].get(k, 0) + v
        fe = lambda x: (f"{sum(errs[x].values())} ({', '.join(f'{k} {v}' for k, v in sorted(errs[x].items()))})"
                        if errs.get(x) else "none")
        lines.append(f"- Atlas errors when not told to use it: {fe('with')}." +
                     (f" With the guide's instruction: {fe('told')}." if told else ""))
        lines.append(f"- Median Grep, Glob and List calls per session: {m('searches')}. Median tool calls: {m('calls')}.")
        lines.append(f"- Median step of the first ★ file opened: {m('first_fix_step')}.")
        lines.append(f"- Median {'cold-start cost' if money else 'tokens'} per session: {m('cost' if money else 'tokens')}.")
    if dropped:
        every = "both" if len(arms) == 2 else f"all {count_word(len(arms))}"
        lines.append(f"- Left out: {plural(len(dropped), 'task')} where a session failed ({', '.join(dropped)}); a task "
                     f"counts only when {every} sessions finished on the same model.")
    if over:
        lines.append(f"- Hit the budget cap: {', '.join(over)}. A session that hits it is left out of the table, but "
                     "its spend is counted.")
    if spend:
        lines.append(f"- Spend, every session and retry included: {' / '.join(fnum(spend[x], True) for x in arms)}.")
    lines.append("\nFiles are labelled F1, F2, … per task; ★ = a file the right answer or fix needs. No paths, code, "
                 "search terms, questions or answers are shown. Click a task for its step tables.\n")
    return "\n".join(lines) + "\n" + "\n".join(blocks)


def render_runs(run_dir: Path, agent: str, model: str, commit: str, arms: list[str], pids: list[str],
                dropped: list[str], when: dt.datetime, tasks: dict, spend: dict | None = None,
                over: list[str] | None = None, atlas_note: str = "") -> tuple[str, list[dict]]:
    blocks, sums = [], []
    for pid in pids:
        task = tasks[pid]
        known = set(task["snap"]["files"])  # the files of the snapshot the sessions ran on, not the live folder
        label = behavior.Labels(set(task["star"]))
        parsed, metas = {}, {}
        for arm in arms:
            work = HOME / "work" / f"{pid}-{arm}"
            stream = run_dir / f"{pid}.{arm}.jsonl"
            metas[arm] = json.loads((run_dir / f"{pid}.{arm}.meta.json").read_text())
            usage = run_dir / f"{pid}.{arm}.usage.json"
            parsed[arm] = (behavior.parse_opencode(stream, work, known, label, json.loads(usage.read_text()) if
                                                   usage.exists() else None) if agent == "opencode" else
                           behavior.parse_claude(stream, work, known, label, 0.5 if "sonnet" in model else 1.0))
        block, summ = behavior.render_task(pid, task, parsed, metas, label, len(known), agent)
        blocks.append(block)
        sums.append(summ)
    return build_log(agent, model, commit, arms, blocks, sums, dropped, when, spend, over, atlas_note), sums


def model_strip(models) -> list[str]:
    return [x for m in models if m for x in (m, m.split("/", 1)[-1])]


def post_update(cfg: dict, state: dict) -> None:
    """Post the rounds not yet posted as one comment on your issue, at most once per update_minutes."""
    pending = [c for c in state["cycles"] if c.get("pending_post")]
    if not pending or not cfg.get("issue"):
        return
    last = state.get("last_update")
    if last and now() - dt.datetime.fromisoformat(last) < dt.timedelta(minutes=cfg["update_minutes"]):
        log(f"{plural(len(pending), 'round')} waiting for the next update comment")
        return
    parts = [(c, (HOME / "posts" / c["draft"]).read_text(encoding="utf-8")) for c in pending]
    head = f"## Update · {now():%d %b %H:%M} · {plural(len(parts), 'round')} since the last update\n"
    body = head + "\n" + "\n".join(t for _, t in parts)
    if len(body) > 60_000:  # keep the summaries, drop the step tables
        body = head + "\n" + "\n".join(t.split("\n<details>", 1)[0] for _, t in parts)
    if len(body) > 64_000:
        body = body[:64_000].rsplit("\n", 1)[0] + "\n\n(Cut to fit one comment.)\n"
    name = f"update-{now():%Y%m%d-%H%M}"
    draft = HOME / "posts" / f"{name}.md"
    draft.write_text(body, encoding="utf-8")
    flagged = leakcheck.check(body, strip=model_strip(c["model"] for c, _ in parts) + [OS_NAME])
    if flagged:
        (HOME / "posts" / f"{name}.flagged.txt").write_text("\n".join(flagged), encoding="utf-8")
        log(f"update comment: leak check flagged {len(flagged)} lines; not posting (see posts/{name}.flagged.txt)")
        return
    gh = shutil.which("gh")
    if not gh:
        log("GitHub CLI (gh) not found; the update is saved but not posted")
        return
    r = sh([gh, "issue", "comment", str(cfg["issue"]), "--repo", cfg["repo"], "--body-file", draft], timeout=120)
    if r.returncode != 0:
        log(f"update comment failed: {r.stderr[:200]}")
        return
    for c, _ in parts:
        c["pending_post"], c["posted"] = False, r.stdout.strip()
    state["last_update"] = now().isoformat(timespec="seconds")
    log(f"posted {r.stdout.strip()} ({plural(len(parts), 'round')})")


# ---------------------------------------------------------------- commands

def cycle(a: argparse.Namespace) -> int:
    cfg = config()
    lock = lock_or_skip()
    if lock is None:
        log("another round is running; skipping")
        return 0
    why = mac_can_sleep()
    if why:
        log(f"skipped ({why})")
        return 0
    for left in (HOME / "work").glob("*") if (HOME / "work").exists() else []:  # from a round that was killed
        if stop_index(left):
            shutil.rmtree(left, ignore_errors=True)
    shutil.rmtree(HOME / "snapshots", ignore_errors=True)
    agent = a.agent or cfg["agent"]
    post = cfg["post"] if a.post is None else a.post
    tasks = load_tasks(cfg)
    state = load_state()
    if agent in ("auto", "claude"):  # Claude when a round is due and the subscription's usage allows it
        why = claude_wait(cfg, state, paced=agent == "auto")
        save_state(state)
        if why is None:
            agent = "claude"
        elif agent == "claude":
            log(f"skipped: {state.get('claude_paused_why') if why == 'paused' else why}")
            return 0
        else:
            agent = "opencode"
    hit = state.get("free_limit_at")
    if agent == "opencode" and not a.model and hit and \
            now() - dt.datetime.fromisoformat(hit) < dt.timedelta(minutes=cfg["limit_backoff_minutes"]):
        log(f"skipped: OpenCode's free daily limit was reached at {hit[11:16]}; trying again "
            f"{cfg['limit_backoff_minutes']} min after that")
        return 0
    when = now()
    try:
        commit, instr, atlas_state = update_atlas()
    except Exception as e:  # no raw text: it can hold local paths
        log(f"Atlas update failed: {type(e).__name__}")
        return 1
    model = a.model or (cfg["claude_model"] if agent == "claude" else None)
    usage_before = usage_now = state.get("claude_usage_before")
    if agent == "claude":
        state["claude_last_start"] = when.isoformat(timespec="seconds")
    if agent == "opencode" and not model:
        model, why = pick_model(cfg, state)
        if not model:
            if why == "limit":
                state["free_limit_at"] = now().isoformat(timespec="seconds")
            save_state(state)
            return 0
    picked = pick_tasks(state, agent, a.tasks or cfg["tasks_per_round"], a.ids.split(",") if a.ids else None, tasks)
    round_id = f"{when:%Y%m%d-%H%M}-{agent}"
    run_dir = HOME / "runs" / round_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log(f"{round_id}: Atlas {commit}, {model}, tasks {', '.join(picked)}")
    done, dropped, arms = [], [], cfg["arms"]
    shown = model  # Claude: the model id the sessions report, not the alias
    spend, over = {x: 0.0 for x in arms}, []  # Claude: what each way spent, every attempt included; budget hits
    for i, pid in enumerate(picked):
        block = usage_block(cfg, usage_now) if agent == "claude" and i else None
        if block:  # finish whole tasks only: check the usage before starting the next one
            state["claude_paused_why"], state["claude_paused_until"] = block
            log(f"{round_id}: {block[0]}; ending this round, next Claude round after {fmt_epoch(block[1])}")
            break
        try:  # one frozen copy of the folder for all of this task's sessions and retries
            tasks[pid] = {**tasks[pid], "snap": take_snapshot(pid, tasks[pid]["orig"])}
        except FolderError as e:
            log(f"{round_id}: {pid} left out: {e}")
            state["runs"].append({"round": round_id, "agent": agent, "model": shown, "atlas": commit, "task": pid,
                                  "complete": False, "spend_usd": 0.0})
            dropped.append(pid)
            continue
        k = (len(state["cycles"]) + i) % len(arms)
        ok, task_spend = True, 0.0
        for arm in arms[k:] + arms[:k]:
            meta = {}
            for attempt in (1, 2):
                if mac_can_sleep():
                    log(f"{round_id}: Mac going to sleep; stopping")
                    break
                meta = run_arm(tasks[pid], pid, arm, agent, model, run_dir, commit, instr, cfg, attempt)
                spend[arm] += meta.get("cost_usd") or 0
                task_spend += meta.get("cost_usd") or 0
                log(f"{round_id}: {pid} {arm} attempt {attempt}: ok={meta['ok']} {meta.get('status', 'failed')} "
                    f"exit={meta.get('exit')} {meta.get('wall_secs', 0):.0f} s"
                    f"{' ' + meta['error'] if meta.get('error') else ''}")
                if agent == "claude":
                    usage_now = usage_of(run_dir / f"{pid}.{arm}.jsonl") or usage_now
                if meta.get("status") == "budget_exceeded":  # a retry would spend the budget again
                    over.append(f"{pid} {arm}")
                    break
                if meta["ok"] or meta.get("exit") == "limit":
                    break
                time.sleep(30)
            if not meta.get("ok"):
                ok = False
                break
        shutil.rmtree(tasks[pid]["snap"]["dir"], ignore_errors=True)  # its file list stays, for the log
        if agent == "claude":
            shown = claude_model_id(run_dir) or model
        state["runs"].append({"round": round_id, "agent": agent, "model": shown, "atlas": commit, "task": pid,
                              "complete": ok, "spend_usd": round(task_spend, 4)})
        (done if ok else dropped).append(pid)
        if meta.get("exit") == "limit":
            if agent == "opencode":
                log(f"{round_id}: OpenCode's free daily request limit is used up; ending this round")
                state["free_limit_at"] = now().isoformat(timespec="seconds")
            else:
                block = usage_block(cfg, usage_now) or ("the subscription is nearly out of included usage",
                                                        time.time() + 3600)
                state["claude_paused_why"], state["claude_paused_until"] = block
                log(f"{round_id}: {block[0]}; session stopped, next Claude round after {fmt_epoch(block[1])}")
            break
    if agent == "claude":
        log(f"{round_id}: Claude subscription usage before the round: {usage_text(usage_before)}; after: "
            f"{usage_text(usage_now)}")
    note = (" with local changes" if atlas_state["local_changes"] else "") + \
        (" (update failed)" if atlas_state["pull_failed"] else "")  # so the header names exactly what was tested
    text, sums = render_runs(run_dir, agent, shown, commit, arms, done, dropped, when, tasks,
                             spend if agent == "claude" else None, over, note)
    (HOME / "posts").mkdir(exist_ok=True)
    draft = HOME / "posts" / f"{round_id}.md"
    draft.write_text(text, encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(sums, indent=1))
    flagged = leakcheck.check(text, strip=model_strip([model, shown]) + [OS_NAME])
    if flagged:
        (HOME / "posts" / f"{round_id}.flagged.txt").write_text("\n".join(flagged), encoding="utf-8")
        log(f"{round_id}: leak check flagged {len(flagged)} lines; it will not be posted")
    state["cycles"].append({"when": when.isoformat(timespec="seconds"), "agent": agent, "model": shown,
                            "atlas": commit, "tasks": picked, "complete": done, "draft": draft.name,
                            "pending_post": bool(post and sums and not flagged), "arms": arms,
                            "spend_usd": {x: round(v, 4) for x, v in spend.items()}, "budget_exceeded": over,
                            "atlas_pull_failed": atlas_state["pull_failed"],
                            "atlas_local_changes": atlas_state["local_changes"]})
    save_state(state)
    if post:
        post_update(cfg, state)
        save_state(state)
    log(f"{round_id}: log saved to {draft}" + ("" if post else " (posting is off)"))
    return 0


def setup(a: argparse.Namespace) -> int:
    cfg = config()
    if a.issue is not None:
        cfg["issue"] = a.issue
    if a.tasks:
        cfg["tasks"] = str(Path(a.tasks).expanduser().resolve())
    if a.post:
        cfg["post"] = a.post == "on"
    if a.agent:
        cfg["agent"] = a.agent
    save_config(cfg)
    tasks = load_tasks(cfg) if cfg.get("tasks") else {}
    missing = [p for p, t in tasks.items() if not t["orig"].is_dir()]
    print(f"Settings saved in {HOME / 'config.json'}")
    print(f"  issue: {cfg.get('issue') or '(not set)'}   posting: {'on' if cfg['post'] else 'off'}   "
          f"agent: {cfg['agent']}")
    print(f"  tasks: {len(tasks)} ({sum(t['kind'] == 'question' for t in tasks.values())} questions, "
          f"{sum(t['kind'] == 'fix' for t in tasks.values())} bug fixes)")
    if missing:
        print(f"  folders not found for: {', '.join(missing)}")
    return 1 if missing else 0


def status(_a) -> int:
    s = load_state()
    for c in s["cycles"][-15:]:
        print(c["when"], c["agent"], c["atlas"], c["model"], "finished:", ", ".join(c["complete"]) or "none",
              "| posted" if c.get("posted") else "| waiting" if c.get("pending_post") else "| not posted")
    print("last update comment:", s.get("last_update") or "none")
    if time.time() < (s.get("claude_paused_until") or 0):
        print(f"Claude rounds paused until {fmt_epoch(s['claude_paused_until'])}: {s.get('claude_paused_why')}")
    return 0


def main() -> int:
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    ap = argparse.ArgumentParser(description="Run your Atlas comparison again and again; post path-free logs.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup", help="save your issue number, tasks file and posting choice")
    s.add_argument("--issue", type=int)
    s.add_argument("--tasks")
    s.add_argument("--post", choices=["on", "off"])
    s.add_argument("--agent", choices=["auto", "opencode", "claude"],
                   help="auto: Claude on your subscription when its usage allows, free OpenCode models otherwise")
    c = sub.add_parser("cycle", help="run one round")
    c.add_argument("--agent", choices=["auto", "opencode", "claude"])
    c.add_argument("--model", help="e.g. opencode/big-pickle, or a Claude model such as sonnet")
    c.add_argument("--tasks", type=int, help="tasks this round")
    c.add_argument("--ids", help="run exactly these tasks, e.g. Q01,T02")
    c.add_argument("--post", dest="post", action="store_true", default=None)
    c.add_argument("--no-post", dest="post", action="store_false")
    sub.add_parser("status", help="list recent rounds")
    a = ap.parse_args()
    return {"setup": setup, "cycle": cycle, "status": status}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
