"""`atlas connect`: add Atlas to an agent's project settings without disturbing what is there.

Only files inside the project folder are written. An entry that already matches is left alone. A
different `atlas` entry, or a file that cannot be rewritten without losing something, is refused:
the file stays as it was and the snippet to paste is printed instead.

Concurrent runs take turns through a small lock file in the user's own cache folder, so none is left in the project.
Programs that do not know about it are noticed by comparing the file just before it is replaced. On Windows a
program that opened the settings without sharing delete access can still block the replacement: that is retried
for about a second, then refused.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
import uuid
from pathlib import Path
from typing import Any

from ._filelock import FileLockTimeout, exclusive_file_lock

HARNESSES = ("claude", "codex", "opencode", "cursor")
LABELS = {"claude": "Claude Code", "codex": "Codex CLI", "opencode": "OpenCode", "cursor": "Cursor"}
NEXT_STEP = {
    "claude": "start Claude Code in this folder and approve the atlas server",
    "codex": "Codex reads this file only in folders you have marked as trusted",
    "opencode": "run `opencode mcp list` in this folder to check it",
    "cursor": "switch atlas on in Cursor's MCP settings if it is off",
}
AGENT_HINT = """\
Tip: add these lines to CLAUDE.md or AGENTS.md so that your agent uses Atlas well:
  1. Optional: use `atlas_map` when unsure where evidence lives, or across unfamiliar, multimodal or changing files, and `atlas_map(view="conflicts")` for tensions. If you know the exact file or symbol, search or read it directly.
  2. Previews are cut short: before you cite or answer, read code and text files with your own Read, PDF and DOCX (or anything, if you have no file reader) with `atlas_open(ptr_id=...)`, and images and charts with `render=True` added.
  3. Optional, not needed for your own edits: `atlas_changes(since=<gen_cursor of an earlier reply>)` lists what changed since; `atlas_trace` leaves a finding for later sessions."""
_GUIDE = """\
Atlas keeps a current index of this folder. It is optional: use it when unsure where evidence lives, or across unfamiliar,
multimodal or changing files. If you already know the exact symbol or file, search for it or read it directly.
- atlas_map finds passages, and with view="conflicts" tensions between files. Its previews are cut short: never answer or cite from them.
- Verify first: read code and text files yourself; open PDF, DOCX, images, or anything else with atlas_open(ptr_id=...).
  If scope.complete is false, follow `continuation`; a separate scope.header is exact disjoint code context. For long PDF passages, max_pages (1 to 5) adds the next pages.
- Optional, not needed for your own edits: atlas_changes(since=<earlier gen_cursor>) lists what changed since."""
GUIDES = {  # what `--print-guide` prints, by how an agent reaches the tools
    "generic": _GUIDE,
    "script": f"""\
{_GUIDE}
The tools may be listed late or by name only. Load them once, in a script of their own.
Turn 1: run this and finish the Script:
  await tools.ToolSearch({{ query: "select:tools.mcp.atlas.atlas_map,tools.mcp.atlas.atlas_open,tools.mcp.atlas.atlas_changes" }})
Turn 2: in a new Script, call the tools. A call in the Script that loaded them can abort it:
  await tools.mcp.atlas.atlas_map({{ query: "..." }})""",
    "opencode": f"""\
{_GUIDE}
The tool catalog can be empty for a moment after startup: if the atlas tools are missing, look again before you go on without.
In Code Mode call them as members of `tools.atlas`: await tools.atlas.atlas_map({{ query: "..." }})
Listed as plain tools, they carry the server's name: atlas_atlas_map, atlas_atlas_open, atlas_atlas_changes.""",
}
OPENCODE_TIP = """\
  Tip: OpenCode's ripgrep also searches the index in `.atlas/`, whatever .gitignore says, and can fail on it. Keep the index
  outside the folder: `atlas connect --harness opencode --index PATH`."""
OPENCODE_NAMES = "  Note: OpenCode puts the server's name before each tool: `atlas_atlas_map`, `atlas_atlas_open` and so on."
# Where `uvx`, `uv run --with` and `pipx run` keep environments that a cache cleanup deletes.
_EPHEMERAL = re.compile(r"/(?:archive|environments|builds)-v\d+/|/pipx/(?:pipx/)?\.?cache/|/\.?caches?/pipx/", re.I)
LOCK_TIMEOUT_S = 5.0
_WINDOWS = os.name == "nt"


class ConnectRefused(Exception):
    """The settings file was left untouched; the message says why."""


def server_command(root: Path, python: str | None = None, index: Path | None = None) -> list[str]:
    """Run this interpreter by full path, so the agent needs neither PATH nor an activated venv. `-P` keeps a
    folder named `atlas` in the project from being imported in place of the installed package. `index`: where the index is
    kept, if not in `.atlas/`."""
    executable = python or sys.executable
    if not executable:
        raise ConnectRefused("cannot tell which Python is running; pass --python PATH")
    where = [] if index is None else ["--index", str(index)]
    return [executable, "-B", "-P", "-m", "atlas.entrypoint", "mcp", *where, str(root)]


def is_ephemeral(python: str) -> bool:
    """True for an interpreter in the cache of a run-once tool: settings that name it break when the cache is cleaned."""
    return _EPHEMERAL.search(python.replace("\\", "/")) is not None


def config_path(root: Path, harness: str) -> Path:
    """Project settings file for `harness` under `root` (`opencode.jsonc` only when it exists without `opencode.json`)."""
    if harness == "opencode":
        jsonc = root / "opencode.jsonc"
        return jsonc if jsonc.exists() and not (root / "opencode.json").exists() else root / "opencode.json"
    return root / {"claude": ".mcp.json", "cursor": ".cursor/mcp.json", "codex": ".codex/config.toml"}[harness]


def detect(root: Path) -> list[str]:
    """Agents that already have project settings here."""
    markers = {"claude": (".mcp.json",), "codex": (".codex",), "opencode": ("opencode.json", "opencode.jsonc"),
               "cursor": (".cursor",)}
    return [h for h in HARNESSES if any((root / name).exists() for name in markers[h])]


def _entry(harness: str, command: list[str]) -> dict[str, Any]:
    if harness == "opencode":
        return {"type": "local", "command": command}
    return {"command": command[0], "args": command[1:]}


def snippet(harness: str, command: list[str]) -> str:
    """TOML (Codex) or JSON configuration snippet registering `command` as the `atlas` server for `harness`."""
    entry = _entry(harness, command)
    if harness == "codex":  # a JSON string or list of strings is also valid TOML
        return "[mcp_servers.atlas]\n" + "".join(
            f"{key} = {json.dumps(value, ensure_ascii=False)}\n" for key, value in entry.items())
    servers = {"atlas": entry}
    return json.dumps({"mcp": {"servers": servers}} if harness == "opencode" else {"mcpServers": servers},
                      indent=2, ensure_ascii=False) + "\n"


def _child(table: dict[str, Any], key: str) -> dict[str, Any]:
    value = table.setdefault(key, {})
    if not isinstance(value, dict):
        raise ConnectRefused(f"its {key!r} value is not a table of servers")
    return value


def _already_there(servers: dict[str, Any], entry: dict[str, Any]) -> bool:
    if "atlas" not in servers:
        return False
    if servers["atlas"] != entry:
        raise ConnectRefused("it already has a different 'atlas' entry; remove that entry first to replace it")
    return True


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("a key appears twice in the same object")
    return dict(pairs)


def _merge_json(raw: bytes | None, harness: str, command: list[str]) -> bytes | None:
    """New file bytes, or None when the entry is already there."""
    if raw is None:
        return snippet(harness, command).encode("utf-8")
    try:
        text = raw.decode("utf-8")
        config = json.loads(text, object_pairs_hook=_unique_keys)
    except ValueError as exc:
        raise ConnectRefused(f"it is not plain JSON, so rewriting it could lose comments or content ({exc})") from exc
    if not isinstance(config, dict):
        raise ConnectRefused("its top level is not a JSON object")
    entry = _entry(harness, command)
    servers = _child(config, "mcp" if harness == "opencode" else "mcpServers")
    if harness == "opencode":
        # OpenCode 2 groups servers under `mcp.servers`. Before, they stood in `mcp` itself, each with an `enabled` key.
        # A file that already has some keeps its layout; the two are never mixed.
        grouped = servers.get("servers", {} if not servers else None)
        if isinstance(grouped, dict) and "type" not in grouped and "atlas" not in servers:
            servers = _child(servers, "servers")
        else:
            entry["enabled"] = True
    if _already_there(servers, entry):
        return None
    servers["atlas"] = entry
    indent = re.search(r'^([ \t]+)"', text, re.MULTILINE)
    merged = json.dumps(config, indent=indent.group(1) if indent else 2, ensure_ascii=text.isascii())
    if text.endswith("\n"):
        merged += "\n"
    return (merged.replace("\n", "\r\n") if "\r\n" in text else merged).encode("utf-8")


def _merge_toml(raw: bytes | None, harness: str, command: list[str]) -> bytes | None:
    """Existing bytes plus one appended table, or None when the entry is already there."""
    raw = raw or b""
    try:
        config = tomllib.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise ConnectRefused(f"it is not valid TOML ({exc})") from exc
    entry = _entry(harness, command)
    servers = _child(config, "mcp_servers")
    if _already_there(servers, entry):
        return None
    newline = b"\r\n" if b"\r\n" in raw else b"\n"
    gap = b"" if not raw else newline if raw.endswith(b"\n") else newline * 2
    merged = raw + gap + snippet(harness, command).encode("utf-8").replace(b"\n", newline)
    servers["atlas"] = entry
    try:  # e.g. an inline `mcp_servers = {...}` table cannot be extended by appending
        intact = tomllib.loads(merged.decode("utf-8")) == config
    except ValueError:
        intact = False
    if not intact:
        raise ConnectRefused("its 'mcp_servers' value is written in a form that cannot be added to safely")
    return merged


def _read(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _write_atomic(path: Path, data: bytes, before: bytes | None) -> None:
    temp, created = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp"), False
    try:
        with open(temp, "xb") as fh:
            created = True
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if before is not None:
            shutil.copymode(path, temp)
        for attempts_left in reversed(range(50)):
            try:
                if _read(path) != before:
                    raise ConnectRefused("it changed while Atlas was updating it; run the command again")
                os.replace(temp, path)
                break
            except PermissionError:  # Windows refuses while an editor or virus scanner has the file open
                if not _WINDOWS or not attempts_left:
                    raise
                time.sleep(0.02)
    finally:
        if created:
            temp.unlink(missing_ok=True)


def lock_path(path: Path) -> Path:
    """The lock of one settings file, the same however the file is spelled. It is never deleted."""
    folder = Path(os.environ.get("ATLAS_LOCK_DIR") or Path.home() / ".cache" / "atlas" / "locks")
    return folder / f"{hashlib.sha256(os.path.normcase(os.path.realpath(path)).encode()).hexdigest()[:24]}.lock"


def _refuse_links(path: Path) -> None:
    if any(p.is_symlink() for p in (path, path.parent)) or path.resolve() != path:
        raise ConnectRefused("it is a link to another location")  # `resolve` also finds junctions


def connect(root: Path, harness: str, command: list[str]) -> str:
    """Wire one agent. Returns "connected" or "already connected"; raises ConnectRefused."""
    root = root.resolve()  # `root` may be relative, a link, or a short 8.3 Windows name
    path = config_path(root, harness)
    _refuse_links(path)  # before anything is created through a link
    path.parent.mkdir(exist_ok=True)
    lock = lock_path(path)
    try:
        lock.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as exc:
        raise ConnectRefused(f"the lock folder {lock.parent} cannot be created; set ATLAS_LOCK_DIR to one that can ({exc})") from exc
    try:
        with exclusive_file_lock(lock, LOCK_TIMEOUT_S):
            _refuse_links(path)  # again: it may have changed during the wait
            if config_path(root, harness) != path:
                raise ConnectRefused("another settings file appeared beside it; run the command again")
            before = _read(path)
            after = (_merge_toml if harness == "codex" else _merge_json)(before, harness, command)
            if after is None:
                return "already connected"
            _write_atomic(path, after, before)
            return "connected"
    except FileLockTimeout as exc:
        raise ConnectRefused(f"another `atlas connect` was still updating it after {LOCK_TIMEOUT_S:g} s; "
                             "run the command again") from exc
    except PermissionError as exc:
        if not _WINDOWS:
            raise
        raise ConnectRefused("Windows denied access: it is read-only, or another program (an editor, sync tool or "
                             f"virus scanner) has it open; close that program and run the command again ({exc})") from exc


def index_not_ignored(root: Path, name: str = ".atlas/") -> bool:
    """True when `root` is in a git repository that would let the index folder `name` in it be committed."""
    try:
        done = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", name], stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 1  # 0: ignored, 128: not a repository


def can_start(root: Path, command: list[str]) -> bool:
    """True when the configured Python finds Atlas from inside `root`, where the agent will start it."""
    try:
        return subprocess.run([command[0], "-B", "-P", "-c", "import atlas.entrypoint"], cwd=root, timeout=30,
                              stdin=subprocess.DEVNULL, capture_output=True).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def cmd_connect(argv: list[str]) -> int:
    """Entry point for `atlas connect`: parse `argv`, wire matching agent settings, and return an exit code."""
    parser = argparse.ArgumentParser(prog="atlas connect",
                                     description="Add Atlas to your agent's settings for one folder.")
    parser.add_argument("dir", nargs="?", default=".", help="project folder (default: the current one)")
    parser.add_argument("--harness", choices=("auto", *HARNESSES), default="auto",
                        help="auto: every agent with settings in the folder, or Claude Code if there are none")
    parser.add_argument("--python", metavar="PATH", help="Python that has Atlas installed (default: this one)")
    parser.add_argument("--index", metavar="PATH", help="where the index is kept (default: DIR/.atlas); for OpenCode, outside DIR")
    parser.add_argument("--force", action="store_true", help="connect even a Python in a temporary uvx or pipx cache")
    parser.add_argument("--print-guide", choices=("script", "opencode", "generic"),
                        help="only print instructions to paste into your agent's project file; nothing is written")
    args = parser.parse_args(argv)
    if args.print_guide:
        print(GUIDES[args.print_guide])
        return 0
    root = Path(args.dir).resolve()
    if not root.is_dir():
        parser.error(f"not a folder: {args.dir}")
    index = Path(args.index).resolve() if args.index else None
    if index and root.is_relative_to(index):  # the server refuses to start with it
        parser.error("--index must not be the folder itself or contain it")
    inside = index is None or index.is_relative_to(root)
    try:
        command = server_command(root, args.python, index)
    except ConnectRefused as exc:
        parser.error(str(exc))
    if is_ephemeral(command[0]):  # said before anything is written, so that nobody is left with settings that will break
        print(f"{'Warning' if args.force else 'Nothing was changed'}: {command[0]} is in a temporary uvx or pipx cache, so this "
              "connection would break when the cache is cleaned. Install Atlas for good with `uv tool install latent-atlas` or "
              "`pipx install latent-atlas` and run `atlas connect` again" + ("." if args.force else ", or pass --force to connect "
              "it all the same."), file=sys.stderr)
        if not args.force:
            return 1
    failed = False
    for harness in (detect(root) or ["claude"]) if args.harness == "auto" else [args.harness]:
        path = config_path(root, harness)
        try:
            print(f"{LABELS[harness]}: {connect(root, harness, command)} ({path})\n  Next: {NEXT_STEP[harness]}")
        except (ConnectRefused, OSError) as exc:
            failed = True
            print(f"{LABELS[harness]}: {path} was not changed: {exc}.\n  To connect by hand, add this to it:\n\n"
                  f"{snippet(harness, command)}", file=sys.stderr)
        if harness == "opencode":
            print(*[OPENCODE_TIP] * inside, OPENCODE_NAMES, sep="\n", file=sys.stderr)
    if not failed:
        print(AGENT_HINT)
    if not can_start(root, command):
        print(f"Warning: {command[0]} cannot import Atlas from this folder, so the agent will not be able to start "
              "it. Install Atlas into that Python.", file=sys.stderr)
    name = f"{index.relative_to(root).as_posix()}/" if index and inside else ".atlas/"
    if inside and index_not_ignored(root, name):
        print(f"Warning: git does not ignore {name} here. Add `{name}` to .gitignore so the index is not committed.",
              file=sys.stderr)
    return int(failed)
