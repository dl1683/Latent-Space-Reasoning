"""`atlas connect`: add Atlas to an agent's project settings without disturbing what is there.

Only files inside the project folder are written. An entry that already matches is left alone. A
different `atlas` entry, or a file that cannot be rewritten without losing something, is refused:
the file stays as it was and the snippet to paste is printed instead.
"""

import argparse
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

HARNESSES = ("claude", "codex", "opencode", "cursor")
LABELS = {"claude": "Claude Code", "codex": "Codex CLI", "opencode": "OpenCode", "cursor": "Cursor"}
NEXT_STEP = {
    "claude": "start Claude Code in this folder and approve the atlas server",
    "codex": "Codex reads this file only in folders you have marked as trusted",
    "opencode": "run `opencode mcp list` in this folder to check it",
    "cursor": "switch atlas on in Cursor's MCP settings if it is off",
}


class ConnectRefused(Exception):
    """The settings file was left untouched; the message says why."""


def server_command(root: Path, python: str | None = None) -> list[str]:
    """Run this interpreter by full path, so the agent needs neither PATH nor an activated venv. `-P` keeps a
    folder named `atlas` in the project from being imported in place of the installed package."""
    executable = python or sys.executable
    if not executable:
        raise ConnectRefused("cannot tell which Python is running; pass --python PATH")
    return [executable, "-B", "-P", "-m", "atlas.entrypoint", "mcp", str(root)]


def config_path(root: Path, harness: str) -> Path:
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
        return {"type": "local", "command": command, "enabled": True}
    return {"command": command[0], "args": command[1:]}


def snippet(harness: str, command: list[str]) -> str:
    entry = _entry(harness, command)
    if harness == "codex":  # a JSON string or list of strings is also valid TOML
        return "[mcp_servers.atlas]\n" + "".join(
            f"{key} = {json.dumps(value, ensure_ascii=False)}\n" for key, value in entry.items())
    return json.dumps({"mcp" if harness == "opencode" else "mcpServers": {"atlas": entry}},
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
    grouped = servers.get("servers") if harness == "opencode" else None
    if isinstance(grouped, dict) and "type" not in grouped and "atlas" not in servers:
        # OpenCode 2 groups servers under `mcp.servers` and has no `enabled` key; do not mix the two layouts.
        servers = grouped
        del entry["enabled"]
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
    path.parent.mkdir(exist_ok=True)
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
            if _read(path) != before:
                raise ConnectRefused("it changed while Atlas was updating it; run the command again")
            try:
                os.replace(temp, path)
                break
            except PermissionError:  # Windows refuses while an editor or virus scanner has the file open
                if os.name != "nt" or not attempts_left:
                    raise
                time.sleep(0.02)
    finally:
        if created:
            temp.unlink(missing_ok=True)


def connect(root: Path, harness: str, command: list[str]) -> str:
    """Wire one agent. Returns "connected" or "already connected"; raises ConnectRefused."""
    path = config_path(root.resolve(), harness)  # `root` may be relative, a link, or a short 8.3 Windows name
    if path.is_symlink() or path.parent.is_symlink() or path.resolve() != path:  # the last one finds junctions
        raise ConnectRefused("it is a link to another location")
    before = _read(path)
    after = (_merge_toml if harness == "codex" else _merge_json)(before, harness, command)
    if after is None:
        return "already connected"
    _write_atomic(path, after, before)
    return "connected"


def index_not_ignored(root: Path) -> bool:
    """True when `root` is in a git repository that would let `.atlas/` be committed."""
    try:
        done = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", ".atlas/"], stdin=subprocess.DEVNULL,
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
    parser = argparse.ArgumentParser(prog="atlas connect",
                                     description="Add Atlas to your agent's settings for one folder.")
    parser.add_argument("dir", nargs="?", default=".", help="project folder (default: the current one)")
    parser.add_argument("--harness", choices=("auto", *HARNESSES), default="auto",
                        help="auto: every agent with settings in the folder, or Claude Code if there are none")
    parser.add_argument("--python", metavar="PATH", help="Python that has Atlas installed (default: this one)")
    args = parser.parse_args(argv)
    root = Path(args.dir).resolve()
    if not root.is_dir():
        parser.error(f"not a folder: {args.dir}")
    try:
        command = server_command(root, args.python)
    except ConnectRefused as exc:
        parser.error(str(exc))
    failed = False
    for harness in (detect(root) or ["claude"]) if args.harness == "auto" else [args.harness]:
        path = config_path(root, harness)
        try:
            print(f"{LABELS[harness]}: {connect(root, harness, command)} ({path})\n  Next: {NEXT_STEP[harness]}")
        except (ConnectRefused, OSError) as exc:
            failed = True
            print(f"{LABELS[harness]}: {path} was not changed: {exc}.\n  To connect by hand, add this to it:\n\n"
                  f"{snippet(harness, command)}", file=sys.stderr)
    if not can_start(root, command):
        print(f"Warning: {command[0]} cannot import Atlas from this folder, so the agent will not be able to start "
              "it. Install Atlas into that Python.", file=sys.stderr)
    if index_not_ignored(root):
        print("Warning: git does not ignore .atlas/ here. Add `.atlas/` to .gitignore so the index is not committed.",
              file=sys.stderr)
    return int(failed)
