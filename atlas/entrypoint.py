"""The `atlas` command: a dispatcher that imports only the standard library until a command runs.

`atlas mcp` is started by an agent for every session, so nothing here may import NumPy, an encoder
or the engine. Each command's module is imported when that command is chosen, and its handler gets
the arguments that follow the command name: `atlas start docs --no-containers` calls
`atlas.daemon.cmd_start(["docs", "--no-containers"])`. Handlers return an exit code (None means 0).
"""

import os
import sys
from importlib import import_module

USAGE = """\
usage: atlas <command> [options]

Living index (stays up to date in the background):
  atlas .                       same as `atlas start .`; any existing folder works
  atlas start [DIR] [--containers | --no-containers] [--encoder hash|onnx|bge] [--onnx-model PATH]
                                index a folder and keep the index current
  atlas status [DIR]            show the state of the folder's index
  atlas stop [DIR] [--expected-pid PID]
                                stop the background process (only if it is process PID)
  atlas connect [DIR] [--harness auto|claude|codex|opencode|cursor] [--index PATH]
                                add Atlas to your agent's settings for this folder
  atlas connect --print-guide script|opencode|generic
                                print instructions for your agent to paste; writes nothing
  atlas mcp [DIR]               MCP server over stdio (your agent runs this)
  atlas daemon --dir DIR        run the background process in the foreground
  atlas selftest                verify Living Atlas MCP end-to-end on this machine

Standard index commands (`atlas <command> --help` for options):
  atlas build CORPUS --out INDEX
  atlas orient INDEX "question"
  atlas maintain INDEX [--sync CORPUS] [--add PATH ...] [--withdraw ID ...]
  atlas info INDEX
"""

# command -> (module, handler)
COMMANDS = {
    "start": ("atlas.daemon", "cmd_start"),
    "status": ("atlas.daemon", "cmd_status"),
    "stop": ("atlas.daemon", "cmd_stop"),
    "daemon": ("atlas.daemon", "cmd_daemon"),
    "mcp": ("atlas.mcp_living", "cmd_mcp"),
    "connect": ("atlas.connect", "cmd_connect"),
    "selftest": ("atlas.selftest", "main"),
}
STANDARD_COMMANDS = ("build", "orient", "maintain", "info")


def _fail(message: str, code: int) -> int:
    print(f"atlas: {message}", file=sys.stderr)  # stdout belongs to the MCP protocol
    return code


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(USAGE, end="", file=sys.stderr)
        return 2
    command, rest = args[0], args[1:]
    if command in ("-h", "--help", "help"):
        print(USAGE, end="")
        return 0
    if command in STANDARD_COMMANDS:
        return int(import_module("atlas.__main__").main(args) or 0)
    # A command name wins over a folder of the same name; `atlas ./status` reaches the folder.
    if command not in COMMANDS and os.path.isdir(command):
        command, rest = "start", args
    if command not in COMMANDS:
        return _fail(f"{command!r} is not a command or an existing folder. Run `atlas --help`.", 2)
    module_name, handler = COMMANDS[command]
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:  # a missing dependency is a different problem: show it as is
            raise
        return _fail(f"`atlas {command}` is not available in this version of Atlas. Update Atlas, or use "
                     "`atlas build` and `atlas orient`.", 1)
    return int(getattr(module, handler)(rest) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
